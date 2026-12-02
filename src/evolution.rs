//! The genetic algorithm: selection, crossover, mutation, elitism, fresh blood, and an
//! adaptive mutation boost when progress stalls.

use crate::brain::Brain;
use crate::config::{Config, Crossover, Selection};
use crate::math::Vec2;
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
            child.mutate(e.mutation_rate, strength, &mut self.rng);
            next.push(child);
        }
        let layers = brains[0].layers.clone();
        for _ in 0..fresh {
            next.push(Brain::random(&layers, &mut self.rng));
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
                let top = ((len as f32 * cfg.evo.truncation_frac).round() as usize).clamp(2, len);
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
