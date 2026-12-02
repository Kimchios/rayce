//! The world: a track, a population of cars, and the training loop around them.
//!
//! Two training modes share one world:
//! - **Generational**: everyone races, dead cars wait, then the whole population is replaced.
//! - **Continuous**: every car is its own driver (a [`Lineage`]). The moment it dies it respawns
//!   with a nudged copy of its own best brain, and keeps the nudge only if it did better.

use crate::brain::Brain;
use crate::car::{Car, CarState, DT, TRAIL_DT};
use crate::config::{Config, TrackKind, TrainingMode};
use crate::evolution::{Champion, Evolution, GenStats, Lineage};
use crate::math::*;
use crate::track::Track;
use rayon::prelude::*;

/// Result of one finished attempt, kept to build per-epoch statistics in continuous mode.
struct Outcome {
    fitness: f32,
    finish_time: Option<f32>,
    crashed: bool,
}

pub struct World {
    pub track: Track,
    pub cars: Vec<Car>,
    /// Seconds into the current generation (generational) or total simulated time (continuous).
    pub time: f32,
    pub evo: Evolution,
    /// Total fixed steps simulated since creation.
    pub steps: u64,
    /// Number of rays the current brains were built for.
    pub rays: usize,
    /// Set for one step whenever a generation (or continuous epoch) just ended.
    pub generation_ended: bool,
    /// Fastest single lap any car has driven on this track, updated the moment a lap ends.
    pub best_lap: Option<f32>,
    /// Fastest single lap in the current epoch (or generation).
    pub epoch_best_lap: Option<f32>,
    pub mode: TrainingMode,
    /// Continuous mode only: one private training state per car, same index as `cars`.
    pub lineages: Vec<Lineage>,
    /// Continuous mode only: total attempts finished since the last reset.
    pub episodes: u64,
    window: Vec<Outcome>,
}

pub fn build_track(cfg: &Config) -> Result<Track, String> {
    let w = cfg.track.width;
    match &cfg.track.kind {
        TrackKind::Preset(p) => {
            Track::build(p.label(), p.control_points(), w).map_err(|e| e.to_string())
        }
        TrackKind::Random { seed, complexity } => Ok(Track::random(*seed, *complexity, w)),
        TrackKind::Custom(pts) => Track::build("custom", pts.clone(), w).map_err(|e| e.to_string()),
    }
}

impl World {
    pub fn new(cfg: &Config, track: Track) -> World {
        let mut evo = Evolution::new(cfg.race.seed);
        let brains = evo.random_population(&cfg.layers(), cfg.race.population);
        let mut world = World {
            track,
            cars: Vec::new(),
            time: 0.0,
            evo,
            steps: 0,
            rays: cfg.sensors.rays,
            generation_ended: false,
            best_lap: None,
            epoch_best_lap: None,
            mode: cfg.race.mode,
            lineages: Vec::new(),
            episodes: 0,
            window: Vec::new(),
        };
        world.install(brains, cfg);
        world
    }

    /// Start over with these brains: fresh cars, and fresh lineages when in continuous mode.
    fn install(&mut self, brains: Vec<Brain>, cfg: &Config) {
        self.lineages = match self.mode {
            TrainingMode::Continuous => brains
                .iter()
                .map(|b| Lineage::fresh(b.clone(), cfg.evo.mutation_strength))
                .collect(),
            TrainingMode::Generational => Vec::new(),
        };
        self.cars = spawn(&brains, &self.track, self.rays);
        self.time = 0.0;
        self.window.clear();
    }

    /// The brains the population is currently made of.
    fn current_brains(&self) -> Vec<Brain> {
        match self.mode {
            TrainingMode::Continuous if !self.lineages.is_empty() => {
                self.lineages.iter().map(|l| l.best.clone()).collect()
            }
            _ => self.cars.iter().map(|c| c.brain.clone()).collect(),
        }
    }

    /// Advance one fixed timestep.
    pub fn step(&mut self, cfg: &Config) {
        self.generation_ended = false;
        if self.mode != cfg.race.mode {
            let brains = self.current_brains();
            self.mode = cfg.race.mode;
            self.install(brains, cfg);
        }
        if self.mode == TrainingMode::Continuous {
            self.sync_population(cfg);
        }

        let track = &self.track;
        if self.cars.len() >= 24 {
            self.cars.par_iter_mut().for_each(|c| c.step(track, cfg));
        } else {
            self.cars.iter_mut().for_each(|c| c.step(track, cfg));
        }
        self.time += DT;
        self.steps += 1;
        self.collect_laps();

        match self.mode {
            TrainingMode::Generational => {
                if !self.cars.iter().any(|c| c.is_alive()) || self.time >= cfg.race.generation_time
                {
                    self.end_generation(cfg);
                }
            }
            TrainingMode::Continuous => self.settle_episodes(cfg),
        }
    }

    // ---------- generational ----------

    pub fn end_generation(&mut self, cfg: &Config) {
        for c in self.cars.iter_mut() {
            if c.is_alive() {
                c.state = CarState::TimedOut;
            }
        }
        let fitness: Vec<f32> = self
            .cars
            .iter()
            .map(|c| c.fitness(&self.track, cfg))
            .collect();
        let best_i = (0..self.cars.len())
            .max_by(|&a, &b| {
                fitness[a]
                    .partial_cmp(&fitness[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        let finished: Vec<f32> = self.cars.iter().filter_map(|c| c.finish_time).collect();
        let stats = GenStats {
            generation: self.evo.generation,
            best: fitness[best_i],
            avg: fitness.iter().sum::<f32>() / fitness.len() as f32,
            best_time: self.epoch_best_lap.take(),
            finished: finished.len(),
            crashed: self
                .cars
                .iter()
                .filter(|c| c.state == CarState::Crashed)
                .count(),
        };
        self.consider_champion(best_i, fitness[best_i]);

        let brains: Vec<Brain> = self.cars.iter().map(|c| c.brain.clone()).collect();
        self.evo.record(stats, cfg);
        let next = self.evo.next_population(&brains, &fitness, cfg);
        self.cars = spawn(&next, &self.track, self.rays);
        self.time = 0.0;
        self.generation_ended = true;
    }

    // ---------- continuous ----------

    /// Keep the number of drivers in line with the population setting.
    fn sync_population(&mut self, cfg: &Config) {
        let want = cfg.race.population.max(2);
        if self.lineages.len() == want || self.lineages.is_empty() {
            return;
        }
        if want < self.lineages.len() {
            self.lineages.truncate(want);
            self.cars.truncate(want);
            return;
        }
        let layers = self.lineages[0].best.layers.clone();
        while self.lineages.len() < want {
            let brain = self.evo.random_brain(&layers);
            self.cars.push(Car::new(
                self.cars.len(),
                brain.clone(),
                &self.track,
                self.rays,
            ));
            self.lineages
                .push(Lineage::fresh(brain, cfg.evo.mutation_strength));
        }
    }

    /// Finish the attempt of every car that just died or ran out of time, and respawn it.
    fn settle_episodes(&mut self, cfg: &Config) {
        for i in 0..self.cars.len() {
            let car = &mut self.cars[i];
            if car.is_alive() {
                if car.age < cfg.race.generation_time {
                    continue;
                }
                car.state = CarState::TimedOut;
            }
            self.finish_episode(i, cfg);
        }
        if self.window.len() >= self.cars.len() {
            self.end_epoch(cfg);
        }
    }

    fn finish_episode(&mut self, i: usize, cfg: &Config) {
        let fitness = self.cars[i].fitness(&self.track, cfg);
        self.consider_champion(i, fitness);
        let car = &self.cars[i];
        self.window.push(Outcome {
            fitness,
            finish_time: car.finish_time,
            crashed: car.state == CarState::Crashed,
        });
        self.episodes += 1;
        self.lineages[i].report(&car.brain, fitness, car.finish_time);
        let brain = self.evo.next_attempt(&self.lineages[i], cfg);
        self.cars[i] = Car::new(i, brain, &self.track, self.rays);
    }

    /// An epoch is as many finished attempts as there are cars. It gets one line in the plots and
    /// one round of replacing the weakest drivers.
    fn end_epoch(&mut self, cfg: &Config) {
        let window = std::mem::take(&mut self.window);
        let n = window.len().max(1) as f32;
        let stats = GenStats {
            generation: self.evo.generation,
            best: window
                .iter()
                .map(|o| o.fitness)
                .fold(f32::NEG_INFINITY, f32::max),
            avg: window.iter().map(|o| o.fitness).sum::<f32>() / n,
            best_time: self.epoch_best_lap.take(),
            finished: window.iter().filter(|o| o.finish_time.is_some()).count(),
            crashed: window.iter().filter(|o| o.crashed).count(),
        };
        self.evo.record(stats, cfg);
        for i in self.evo.cull(&mut self.lineages, cfg) {
            self.cars[i] = Car::new(i, self.lineages[i].best.clone(), &self.track, self.rays);
        }
        self.generation_ended = true;
    }

    /// Fold laps completed this step into the track and epoch records.
    fn collect_laps(&mut self) {
        for lap in self.cars.iter().filter_map(|c| c.laps.event) {
            self.best_lap = Some(self.best_lap.map_or(lap, |b| b.min(lap)));
            self.epoch_best_lap = Some(self.epoch_best_lap.map_or(lap, |b| b.min(lap)));
        }
    }

    /// The scoring rules changed (laps, bonuses, time limit, car physics, ...). Scores from before
    /// are no longer comparable with new ones, so every record and every car's own best is
    /// dropped. The brains are kept.
    pub fn rules_changed(&mut self) {
        self.clear_records();
        self.window.clear();
        self.lineages.iter_mut().for_each(Lineage::invalidate);
    }

    /// Forget all progress on the current track.
    fn clear_records(&mut self) {
        self.evo.clear_progress();
        self.best_lap = None;
        self.epoch_best_lap = None;
    }

    pub fn lineage(&self, car: usize) -> Option<&Lineage> {
        self.lineages.get(car)
    }

    // ---------- shared ----------

    /// Remember car `i` as the best-ever run if `fitness` beats the current record.
    fn consider_champion(&mut self, i: usize, fitness: f32) {
        if self
            .evo
            .best_ever
            .as_ref()
            .is_none_or(|b| fitness > b.fitness)
        {
            let car = &self.cars[i];
            self.evo.best_ever = Some(Champion {
                brain: car.brain.clone(),
                fitness,
                lap_time: car.finish_time,
                generation: self.evo.generation,
                trail: car.trail.clone(),
            });
        }
    }

    /// Throw the current attempts away and start every car again.
    pub fn restart_generation(&mut self, cfg: &Config) {
        match self.mode {
            TrainingMode::Generational => {
                let brains: Vec<Brain> = self.cars.iter().map(|c| c.brain.clone()).collect();
                self.cars = spawn(&brains, &self.track, self.rays);
            }
            TrainingMode::Continuous => {
                for i in 0..self.cars.len() {
                    let brain = self.evo.next_attempt(&self.lineages[i], cfg);
                    self.cars[i] = Car::new(i, brain, &self.track, self.rays);
                }
            }
        }
        self.time = 0.0;
    }

    /// Brand new random population; forget all progress.
    pub fn reset_population(&mut self, cfg: &Config) {
        self.mode = cfg.race.mode;
        self.clear_records();
        self.episodes = 0;
        self.rays = cfg.sensors.rays;
        let brains = self
            .evo
            .random_population(&cfg.layers(), cfg.race.population);
        self.install(brains, cfg);
    }

    /// Replace the population with `brain` and mutated variants of it.
    pub fn seed_with(&mut self, brain: &Brain, cfg: &Config) {
        self.mode = cfg.race.mode;
        self.clear_records();
        self.episodes = 0;
        self.rays = brain.layers[0].saturating_sub(crate::config::INPUT_EXTRA);
        let brains = self.evo.population_from(brain, cfg.race.population, cfg);
        self.install(brains, cfg);
    }

    /// Swap the track but keep the evolved brains. Progress stats restart because fitness
    /// values on a different track are not comparable.
    pub fn set_track(&mut self, track: Track) {
        let brains = self.current_brains();
        self.track = track;
        self.clear_records();
        self.episodes = 0;
        self.window.clear();
        self.lineages.iter_mut().for_each(Lineage::invalidate);
        self.cars = spawn(&brains, &self.track, self.rays);
        self.time = 0.0;
    }

    /// Index of the car to follow by default: furthest alive car, else the best of everyone.
    pub fn leader(&self) -> Option<usize> {
        let pick = |alive_only: bool| {
            self.cars
                .iter()
                .enumerate()
                .filter(|(_, c)| !alive_only || c.is_alive())
                .max_by(|(_, a), (_, b)| {
                    a.best_progress
                        .partial_cmp(&b.best_progress)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|(i, _)| i)
        };
        pick(true).or_else(|| pick(false))
    }

    pub fn alive_count(&self) -> usize {
        self.cars.iter().filter(|c| c.is_alive()).count()
    }

    /// Where the ghost of the best-ever run is at time `t`. It loops, with a short pause at the end.
    pub fn ghost_at(&self, t: f32) -> Option<(Vec2, f32)> {
        let trail = &self.evo.best_ever.as_ref()?.trail;
        if trail.len() < 2 {
            return None;
        }
        let duration = trail.len() as f32 * TRAIL_DT;
        let f = (t % (duration + 1.0)) / TRAIL_DT;
        let i = f.floor() as usize;
        if i + 1 >= trail.len() {
            let n = trail.len();
            return Some((trail[n - 1], (trail[n - 1] - trail[n - 2]).angle()));
        }
        Some((
            trail[i].lerp(trail[i + 1], f - i as f32),
            (trail[i + 1] - trail[i]).angle(),
        ))
    }
}

fn spawn(brains: &[Brain], track: &Track, rays: usize) -> Vec<Car> {
    brains
        .iter()
        .enumerate()
        .map(|(i, b)| Car::new(i, b.clone(), track, rays))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(mode: TrainingMode, population: usize) -> Config {
        let mut cfg = Config::default();
        cfg.race.mode = mode;
        cfg.race.population = population;
        cfg.race.generation_time = 5.0;
        cfg
    }

    fn world(cfg: &Config) -> World {
        World::new(cfg, build_track(cfg).unwrap())
    }

    #[test]
    fn generation_rolls_over_and_population_stays_constant() {
        let cfg = config(TrainingMode::Generational, 30);
        let mut w = world(&cfg);
        let mut ended = 0;
        for _ in 0..60 * 30 {
            w.step(&cfg);
            if w.generation_ended {
                ended += 1;
                assert_eq!(w.cars.len(), 30);
            }
        }
        assert!(ended >= 2, "expected several generations, got {ended}");
        assert_eq!(w.evo.history.len(), ended);
    }

    #[test]
    fn continuous_cars_respawn_the_moment_they_die() {
        let cfg = config(TrainingMode::Continuous, 40);
        let mut w = world(&cfg);
        for _ in 0..60 * 20 {
            w.step(&cfg);
            // nobody ever sits dead: a dead car is settled and replaced within the same step
            assert!(
                w.cars.iter().all(|c| c.is_alive()),
                "a dead car was left waiting"
            );
            assert_eq!(w.cars.len(), 40);
            assert_eq!(w.lineages.len(), 40);
        }
        assert!(
            w.episodes > 40,
            "cars should have died and respawned many times, got {}",
            w.episodes
        );
    }

    #[test]
    fn a_lineage_only_keeps_changes_that_beat_its_best() {
        let cfg = config(TrainingMode::Continuous, 30);
        let mut w = world(&cfg);
        let mut last = [f32::NEG_INFINITY; 30];
        for _ in 0..60 * 40 {
            w.step(&cfg);
            for (i, l) in w.lineages.iter().enumerate() {
                if l.attempts > 0 && last[i].is_finite() {
                    assert!(l.best_fitness >= last[i], "lineage {i} got worse");
                }
                last[i] = l.best_fitness;
            }
        }
        let accepted: u32 = w.lineages.iter().map(|l| l.accepted).sum();
        assert!(
            accepted > 30,
            "lineages should keep improving, accepted only {accepted}"
        );
        assert!(w.evo.best_ever.as_ref().is_some_and(|c| c.fitness > 100.0));
    }

    #[test]
    fn epochs_are_recorded_and_weak_lineages_are_replaced() {
        let cfg = config(TrainingMode::Continuous, 40);
        let mut w = world(&cfg);
        let mut epochs = 0;
        for _ in 0..60 * 60 {
            w.step(&cfg);
            epochs += usize::from(w.generation_ended);
        }
        assert!(epochs >= 2, "got {epochs} epochs");
        assert_eq!(w.evo.history.len(), epochs);
    }

    #[test]
    fn switching_modes_keeps_the_brains_and_the_head_count() {
        let mut cfg = config(TrainingMode::Continuous, 36);
        let mut w = world(&cfg);
        for _ in 0..600 {
            w.step(&cfg);
        }
        cfg.race.mode = TrainingMode::Generational;
        w.step(&cfg);
        assert_eq!(
            (w.mode, w.cars.len(), w.lineages.len()),
            (TrainingMode::Generational, 36, 0)
        );
        cfg.race.mode = TrainingMode::Continuous;
        w.step(&cfg);
        assert_eq!(
            (w.mode, w.cars.len(), w.lineages.len()),
            (TrainingMode::Continuous, 36, 36)
        );
    }

    #[test]
    fn population_size_follows_the_setting_in_continuous_mode() {
        let mut cfg = config(TrainingMode::Continuous, 30);
        let mut w = world(&cfg);
        cfg.race.population = 55;
        w.step(&cfg);
        assert_eq!((w.cars.len(), w.lineages.len()), (55, 55));
        cfg.race.population = 12;
        w.step(&cfg);
        assert_eq!((w.cars.len(), w.lineages.len()), (12, 12));
    }

    #[test]
    fn set_track_keeps_brains_in_both_modes() {
        for mode in TrainingMode::ALL {
            let cfg = config(mode, 20);
            let mut w = world(&cfg);
            let before = w.current_brains();
            w.set_track(Track::random(3, 1.0, cfg.track.width));
            assert_eq!(before[0], w.cars[0].brain);
            assert_eq!(w.evo.generation, 0);
        }
    }

    #[test]
    fn ghost_loops_instead_of_freezing() {
        let cfg = config(TrainingMode::Generational, 30);
        let mut w = world(&cfg);
        while w.evo.best_ever.is_none() {
            w.step(&cfg);
        }
        let dur = w.evo.best_ever.as_ref().unwrap().trail.len() as f32 * TRAIL_DT;
        let start = w.ghost_at(0.0).unwrap().0;
        let again = w.ghost_at(dur + 1.0).unwrap().0;
        assert!(
            start.dist(again) < 1.0,
            "ghost should restart after one loop"
        );
    }

    #[test]
    fn lap_records_update_the_moment_a_lap_ends() {
        let cfg = config(TrainingMode::Continuous, 30);
        let mut w = world(&cfg);
        let len = w.track.length;
        w.cars[0].laps.update(len + 1.0, len, 9.0);
        w.collect_laps();
        assert_eq!((w.best_lap, w.epoch_best_lap), (Some(9.0), Some(9.0)));
        w.cars[1].laps.update(len + 1.0, len, 7.5);
        w.collect_laps();
        assert_eq!(w.best_lap, Some(7.5));
        w.cars[2].laps.update(len + 1.0, len, 8.5);
        w.collect_laps();
        assert_eq!(
            w.best_lap,
            Some(7.5),
            "a slower lap must not replace the record"
        );
    }

    #[test]
    fn epoch_stats_use_the_fastest_lap_and_the_epoch_record_resets() {
        let cfg = config(TrainingMode::Continuous, 30);
        let mut w = world(&cfg);
        let len = w.track.length;
        w.cars[0].laps.update(len + 1.0, len, 7.5);
        w.collect_laps();
        w.end_epoch(&cfg);
        assert_eq!(w.evo.history.last().unwrap().best_time, Some(7.5));
        assert_eq!(w.epoch_best_lap, None, "the next epoch starts fresh");
        assert_eq!(w.best_lap, Some(7.5), "the all-time record stays");
        w.set_track(Track::random(5, 1.0, cfg.track.width));
        assert_eq!(w.best_lap, None, "a new track has no record yet");
    }

    #[test]
    fn a_multi_lap_race_reports_single_laps_not_the_whole_race() {
        let mut cfg = config(TrainingMode::Continuous, 60);
        cfg.race.laps = 3;
        cfg.race.generation_time = 120.0;
        let mut w = world(&cfg);
        for _ in 0..60 * 400 {
            w.step(&cfg);
            if let (Some(lap), Some(race)) = (
                w.best_lap,
                w.evo.best_ever.as_ref().and_then(|c| c.lap_time),
            ) {
                assert!(
                    lap <= race / 3.0 + 0.05,
                    "fastest lap {lap} can't be slower than the average lap {}",
                    race / 3.0
                );
                return;
            }
        }
        panic!("nobody finished a 3-lap race in the time given");
    }

    #[test]
    fn changing_the_rules_drops_stale_records_but_keeps_the_brains() {
        let cfg = config(TrainingMode::Continuous, 40);
        let mut w = world(&cfg);
        while w.evo.best_ever.is_none() || w.lineages.iter().all(|l| !l.evaluated()) {
            w.step(&cfg);
        }
        let brains: Vec<Brain> = w.lineages.iter().map(|l| l.best.clone()).collect();
        w.best_lap = Some(1.0);
        w.rules_changed();
        assert!(
            w.evo.best_ever.is_none(),
            "an old champion is unbeatable under new rules"
        );
        assert_eq!(w.best_lap, None);
        assert!(
            w.lineages.iter().all(|l| !l.evaluated()),
            "every car must be allowed to set a new best"
        );
        let after: Vec<Brain> = w.lineages.iter().map(|l| l.best.clone()).collect();
        assert_eq!(brains, after);
    }
}
