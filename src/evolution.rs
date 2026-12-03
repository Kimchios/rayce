//! The genetic algorithm: selection, crossover, mutation, elitism, fresh blood, and an
//! adaptive mutation boost when progress stalls.

use crate::brain::Brain;
use crate::config::{Config, Crossover, Selection};
use crate::math::{Vec2, gauss};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

#[derive(Clone, Debug)]
pub struct GenStats {
    pub generation: usize,
    pub best: f32,
    pub avg: f32,
    /// Fastest finishing time this generation, if any car finished.
    pub best_time: Option<f32>,
    pub finished: usize,
    pub crashed: usize,
}

/// Best car seen so far on the current track.
#[derive(Clone)]
pub struct Champion {
    pub brain: Brain,
    pub fitness: f32,
    pub lap_time: Option<f32>,
    pub generation: usize,
    /// Positions sampled every `TRAIL_DT` seconds; replayed as the ghost / racing line.
    pub trail: Vec<Vec2>,
}

/// How much a lineage's step size grows after an improvement and shrinks after a failure.
/// These two are balanced so the step size settles where about one attempt in five succeeds
/// (the classic 1/5 success rule).
const SIGMA_GROW: f32 = 1.22;
const SIGMA_SHRINK: f32 = 0.95;
const SIGMA_MIN: f32 = 0.01;
const SIGMA_MAX: f32 = 1.5;

/// One car's private training state in continuous mode: its best brain so far, and how far it
/// should step away from it on the next attempt.
#[derive(Clone)]
pub struct Lineage {
    pub best: Brain,
    /// Fitness of `best`. Negative infinity until `best` has been driven once.
    pub best_fitness: f32,
    pub best_time: Option<f32>,
    /// This car's own mutation strength, adapted by the success rule above.
    pub sigma: f32,
    pub attempts: u32,
    pub accepted: u32,
    /// Attempts since the last improvement. A long dry spell means this driver is stuck.
    pub dry: u32,
}

impl Lineage {
    pub fn fresh(brain: Brain, sigma: f32) -> Lineage {
        Lineage {
            best: brain,
            best_fitness: f32::NEG_INFINITY,
            best_time: None,
            sigma,
            attempts: 0,
            accepted: 0,
            dry: 0,
        }
    }

    pub fn evaluated(&self) -> bool {
        self.best_fitness.is_finite()
    }

    /// Forget how good `best` was (the track changed) but keep the brain and its step size.
    pub fn invalidate(&mut self) {
        self.best_fitness = f32::NEG_INFINITY;
        self.best_time = None;
        self.attempts = 0;
        self.accepted = 0;
        self.dry = 0;
    }

    /// Record one finished attempt. Only a strictly better one replaces the best brain.
    pub fn report(&mut self, brain: &Brain, fitness: f32, finish_time: Option<f32>) -> bool {
        self.attempts += 1;
        if fitness > self.best_fitness {
            self.best = brain.clone();
            self.best_fitness = fitness;
            self.best_time = finish_time;
            self.accepted += 1;
            self.dry = 0;
            self.sigma = (self.sigma * SIGMA_GROW).min(SIGMA_MAX);
            true
        } else {
            self.dry = self.dry.saturating_add(1);
            self.sigma = (self.sigma * SIGMA_SHRINK).max(SIGMA_MIN);
            false
        }
    }

    pub fn success_rate(&self) -> f32 {
        if self.attempts == 0 {
            0.0
        } else {
            self.accepted as f32 / self.attempts as f32
        }
    }
}

pub struct Evolution {
    pub generation: usize,
    pub history: Vec<GenStats>,
    pub best_ever: Option<Champion>,
    /// Multiplier applied to mutation strength by the adaptive schedule.
    pub strength_mult: f32,
    stagnant_gens: usize,
    prev_best: f32,
    rng: StdRng,
}

impl Evolution {
    pub fn new(seed: u64) -> Evolution {
        Evolution {
            generation: 0,
            history: Vec::new(),
            best_ever: None,
            strength_mult: 1.0,
            stagnant_gens: 0,
            prev_best: 0.0,
            rng: StdRng::seed_from_u64(seed),
        }
    }

    pub fn random_population(&mut self, layers: &[usize], n: usize) -> Vec<Brain> {
        (0..n)
            .map(|_| Brain::random(layers, &mut self.rng))
            .collect()
    }

    /// One exact copy of `seed_brain` followed by mutated variants of it.
    pub fn population_from(&mut self, seed_brain: &Brain, n: usize, cfg: &Config) -> Vec<Brain> {
        let mut pop = vec![seed_brain.clone()];
        while pop.len() < n {
            let mut b = seed_brain.clone();
            b.mutate(
                cfg.evo.mutation_rate.max(0.05),
                cfg.evo.mutation_strength,
                &mut self.rng,
            );
            pop.push(b);
        }
        pop
    }

    /// A random brain with the same shape, activation and sensor layout as `model`.
    pub fn random_like(&mut self, model: &Brain) -> Brain {
        Brain {
            activation: model.activation,
            layout: model.layout.clone(),
            ..Brain::random(&model.layers, &mut self.rng)
        }
    }

    /// The brain a lineage drives next: its best brain nudged by its own step size. A lineage whose
    /// best has never been driven just drives that brain as it is.
    pub fn next_attempt(&mut self, lineage: &Lineage, cfg: &Config) -> Brain {
        if lineage.evaluated() {
            self.tweak(&lineage.best, lineage.sigma, cfg)
        } else {
            lineage.best.clone()
        }
    }

    /// A copy of `brain` with a handful of weights nudged by about `sigma`.
    fn tweak(&mut self, brain: &Brain, sigma: f32, cfg: &Config) -> Brain {
        let rate = if cfg.evo.multiscale {
            self.tweak_rate(brain.weights.len(), cfg.evo.mutation_rate)
        } else {
            cfg.evo.mutation_rate
        };
        let mut copy = brain.clone();
        copy.mutate(rate, sigma, &mut self.rng);
        copy
    }

    /// How many weights one attempt touches, as a share of all weights. Log-uniform between "about
    /// two weights" and `max_rate`: most attempts are small tweaks that keep a tuned driver
    /// driving, a few are big jumps that can escape a rut.
    fn tweak_rate(&mut self, weights: usize, max_rate: f32) -> f32 {
        let min_rate = (2.0 / weights.max(1) as f32).min(max_rate);
        let u: f32 = self.rng.gen_range(0.0..1.0);
        min_rate * (max_rate / min_rate).powf(u)
    }

    /// Replace the weakest evaluated lineages with children of the strongest. Returns the indices
    /// that were replaced so the caller can restart those cars.
    pub fn cull(&mut self, lineages: &mut [Lineage], cfg: &Config) -> Vec<usize> {
        let mut ranked: Vec<usize> = (0..lineages.len())
            .filter(|&i| lineages[i].evaluated())
            .collect();
        ranked.sort_by(|&a, &b| {
            lineages[b]
                .best_fitness
                .partial_cmp(&lineages[a].best_fitness)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        // Always keep at least one parent to breed from.
        let victims_n = ((ranked.len() as f32 * cfg.evo.cull_fraction).round() as usize)
            .min(ranked.len().saturating_sub(1));
        if ranked.len() < 4 || victims_n == 0 {
            return Vec::new();
        }
        let keep = ranked.len() - victims_n;
        let fitness: Vec<f32> = lineages.iter().map(|l| l.best_fitness).collect();
        let model = lineages[ranked[0]].best.clone();
        let e = &cfg.evo;
        // Only drivers that are both near the bottom and stuck get replaced. With
        // `dry_attempts` at 0 every bottom driver goes, stuck or not.
        let victims: Vec<usize> = ranked[keep..]
            .iter()
            .copied()
            .filter(|&v| lineages[v].dry >= e.dry_attempts)
            .collect();
        for &v in &victims {
            let child = if self.rng.gen_range(0.0..1.0) < e.fresh_blood {
                self.random_like(&model)
            } else {
                let a = self.select(&ranked[..keep], &fitness, cfg);
                let mut child = if e.crossover != Crossover::None
                    && self.rng.gen_range(0.0..1.0) < e.crossover_rate
                {
                    let b = self.select(&ranked[..keep], &fitness, cfg);
                    Brain::crossover(
                        &lineages[a].best,
                        &lineages[b].best,
                        e.crossover,
                        &mut self.rng,
                    )
                } else {
                    lineages[a].best.clone()
                };
                if e.gentle_children {
                    // a near-copy of a good driver: it starts out able to finish
                    let sigma = lineages[a].sigma.min(e.mutation_strength);
                    child = self.tweak(&child, sigma, cfg);
                } else {
                    child.mutate(e.mutation_rate, e.mutation_strength, &mut self.rng);
                }
                child
            };
            lineages[v] = Lineage::fresh(child, e.mutation_strength);
        }
        victims
    }

    pub fn clear_progress(&mut self) {
        self.generation = 0;
        self.history.clear();
        self.best_ever = None;
        self.strength_mult = 1.0;
        self.stagnant_gens = 0;
        self.prev_best = 0.0;
    }

    pub fn record(&mut self, stats: GenStats, cfg: &Config) {
        if stats.best > self.prev_best * 1.001 + 1e-3 {
            self.prev_best = stats.best;
            self.stagnant_gens = 0;
            self.strength_mult = 1.0;
        } else {
            self.stagnant_gens += 1;
            if cfg.evo.adaptive && self.stagnant_gens >= 5 {
                self.strength_mult = (self.strength_mult * 1.2).min(4.0);
            }
        }
        if !cfg.evo.adaptive {
            self.strength_mult = 1.0;
        }
        self.history.push(stats);
        self.generation += 1;
    }

    pub fn next_population(
        &mut self,
        brains: &[Brain],
        fitness: &[f32],
        cfg: &Config,
    ) -> Vec<Brain> {
        let e = &cfg.evo;
        let n = cfg.race.population.max(2);
        let mut order: Vec<usize> = (0..brains.len()).collect();
        order.sort_by(|&a, &b| {
            fitness[b]
                .partial_cmp(&fitness[a])
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut next = Vec::with_capacity(n);
        let elites = e.elitism.min(n).min(brains.len());
        for &i in order.iter().take(elites) {
            next.push(brains[i].clone());
        }
        let fresh = (((n as f32) * e.fresh_blood).round() as usize).min(n - next.len());
        let children = n - next.len() - fresh;
        let strength = e.mutation_strength * self.strength_mult;
        for _ in 0..children {
            let a = self.select(&order, fitness, cfg);
            let mut child = if e.crossover != Crossover::None
                && self.rng.gen_range(0.0..1.0) < e.crossover_rate
            {
                let b = self.select(&order, fitness, cfg);
                Brain::crossover(&brains[a], &brains[b], e.crossover, &mut self.rng)
            } else {
                brains[a].clone()
            };
            let scale = if e.mutation_spread > 0.0 {
                (gauss(&mut self.rng) * e.mutation_spread)
                    .exp()
                    .clamp(0.1, 6.0)
            } else {
                1.0
            };
            child.mutate(e.mutation_rate, strength * scale, &mut self.rng);
            next.push(child);
        }
        for _ in 0..fresh {
            next.push(self.random_like(&brains[0]));
        }
        next
    }

    /// Pick a parent index into `brains`. `order` is indices sorted by fitness, best first.
    fn select(&mut self, order: &[usize], fitness: &[f32], cfg: &Config) -> usize {
        let len = order.len();
        match cfg.evo.selection {
            Selection::Tournament => {
                let k = cfg.evo.tournament_size.max(1);
                let mut best = order[self.rng.gen_range(0..len)];
                for _ in 1..k {
                    let c = order[self.rng.gen_range(0..len)];
                    if fitness[c] > fitness[best] {
                        best = c;
                    }
                }
                best
            }
            Selection::Truncation => {
                let top = ((len as f32 * cfg.evo.truncation_frac).round() as usize)
                    .clamp(2.min(len), len);
                order[self.rng.gen_range(0..top)]
            }
            Selection::RankRoulette => {
                let total = len * (len + 1) / 2;
                let mut r = self.rng.gen_range(0..total);
                for (rank, &i) in order.iter().enumerate() {
                    let w = len - rank;
                    if r < w {
                        return i;
                    }
                    r -= w;
                }
                order[0]
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn next_population_has_requested_size_and_keeps_elites() {
        let mut cfg = Config::default();
        cfg.race.population = 40;
        cfg.evo.elitism = 3;
        let mut evo = Evolution::new(5);
        let pop = evo.random_population(&cfg.layers(), 40);
        let fitness: Vec<f32> = (0..40).map(|i| i as f32).collect();
        for sel in Selection::ALL {
            cfg.evo.selection = sel;
            let next = evo.next_population(&pop, &fitness, &cfg);
            assert_eq!(next.len(), 40);
            assert_eq!(next[0], pop[39]);
            assert_eq!(next[1], pop[38]);
            assert_eq!(next[2], pop[37]);
        }
    }

    fn evaluated_lineages(evo: &mut Evolution, cfg: &Config, n: usize) -> Vec<Lineage> {
        let brains = evo.random_population(&cfg.layers(), n);
        brains
            .into_iter()
            .enumerate()
            .map(|(i, b)| {
                let mut l = Lineage::fresh(b.clone(), 0.3);
                l.report(&b, 100.0 + i as f32, None);
                l
            })
            .collect()
    }

    #[test]
    fn only_weak_and_stuck_drivers_are_replaced() {
        let mut cfg = Config::default();
        cfg.evo.cull_fraction = 0.3; // bottom 3 of 10 are candidates
        cfg.evo.dry_attempts = 20;
        let mut evo = Evolution::new(1);
        let mut lineages = evaluated_lineages(&mut evo, &cfg, 10);
        // lineages 0, 1, 2 are the weakest. 0 and 1 are stuck, 2 is still improving.
        lineages[0].dry = 50;
        lineages[1].dry = 20;
        lineages[2].dry = 3;
        lineages[9].dry = 500; // best driver, long dry spell: must never be replaced
        let before: Vec<Brain> = lineages.iter().map(|l| l.best.clone()).collect();
        let mut replaced = evo.cull(&mut lineages, &cfg);
        replaced.sort();
        assert_eq!(replaced, vec![0, 1]);
        for i in 2..10 {
            assert_eq!(
                lineages[i].best, before[i],
                "driver {i} should be untouched"
            );
        }
        assert!(
            !lineages[0].evaluated(),
            "a replaced driver starts unevaluated"
        );
    }

    #[test]
    fn with_dry_attempts_off_every_bottom_driver_is_replaced() {
        let mut cfg = Config::default();
        cfg.evo.cull_fraction = 0.3;
        cfg.evo.dry_attempts = 0;
        let mut evo = Evolution::new(2);
        let mut lineages = evaluated_lineages(&mut evo, &cfg, 10);
        assert_eq!(evo.cull(&mut lineages, &cfg).len(), 3);
    }

    #[test]
    fn multiscale_tweaks_are_mostly_small_and_sometimes_large() {
        let mut cfg = Config::default();
        let mut evo = Evolution::new(3);
        let brain = evo.random_population(&cfg.layers(), 1).remove(0);
        let mut lineage = Lineage::fresh(brain.clone(), 0.3);
        lineage.report(&brain, 10.0, None);
        let changed = |evo: &mut Evolution, cfg: &Config| {
            let b = evo.next_attempt(&lineage, cfg);
            b.weights
                .iter()
                .zip(&brain.weights)
                .filter(|(a, b)| a != b)
                .count()
        };
        cfg.evo.multiscale = true;
        let counts: Vec<usize> = (0..400).map(|_| changed(&mut evo, &cfg)).collect();
        let small = counts.iter().filter(|&&c| c <= 6).count();
        assert!(small > 100, "expected many tiny tweaks, got {small}/400");
        // 12% of 206 weights is about 25, so the largest jumps should get well past a dozen
        assert!(
            counts.iter().any(|&c| c > 12),
            "expected some big jumps too"
        );
        cfg.evo.multiscale = false;
        let flat: Vec<usize> = (0..200).map(|_| changed(&mut evo, &cfg)).collect();
        assert!(
            flat.iter().filter(|&&c| c <= 6).count() < 10,
            "without multiscale tweaks are uniformly big"
        );
    }

    #[test]
    fn population_size_can_change_between_generations() {
        let mut cfg = Config::default();
        cfg.race.population = 20;
        let mut evo = Evolution::new(6);
        let pop = evo.random_population(&cfg.layers(), 20);
        let fitness = vec![1.0; 20];
        cfg.race.population = 55;
        assert_eq!(evo.next_population(&pop, &fitness, &cfg).len(), 55);
        cfg.race.population = 8;
        assert_eq!(evo.next_population(&pop, &fitness, &cfg).len(), 8);
    }
}
