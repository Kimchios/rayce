//! The world: a track, a population of cars, and the generation loop around them.

use crate::brain::Brain;
use crate::car::{Car, CarState, DT, TRAIL_DT};
use crate::config::{Config, TrackKind};
use crate::evolution::{Champion, Evolution, GenStats};
use crate::math::*;
use crate::track::Track;
use rayon::prelude::*;

pub struct World {
    pub track: Track,
    pub cars: Vec<Car>,
    /// Seconds into the current generation.
    pub time: f32,
    pub evo: Evolution,
    /// Total fixed steps simulated since creation.
    pub steps: u64,
    /// Number of rays the current brains were built for.
    pub rays: usize,
    /// Set for one step whenever a generation just ended (the UI can react to it).
    pub generation_ended: bool,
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
        let rays = cfg.sensors.rays;
        let cars = spawn(&brains, &track, rays);
        World {
            track,
            cars,
            time: 0.0,
            evo,
            steps: 0,
            rays,
            generation_ended: false,
        }
    }

    /// Advance one fixed timestep, ending the generation if everyone is done or time ran out.
    pub fn step(&mut self, cfg: &Config) {
        self.generation_ended = false;
        let track = &self.track;
        if self.cars.len() >= 24 {
            self.cars.par_iter_mut().for_each(|c| c.step(track, cfg));
        } else {
            self.cars.iter_mut().for_each(|c| c.step(track, cfg));
        }
        self.time += DT;
        self.steps += 1;
        let any_alive = self.cars.iter().any(|c| c.is_alive());
        if !any_alive || self.time >= cfg.race.generation_time {
            self.end_generation(cfg);
        }
    }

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
            best_time: finished
                .iter()
                .cloned()
                .fold(None, |m: Option<f32>, t| Some(m.map_or(t, |x| x.min(t)))),
            finished: finished.len(),
            crashed: self
                .cars
                .iter()
                .filter(|c| c.state == CarState::Crashed)
                .count(),
        };

        let better = self
            .evo
            .best_ever
            .as_ref()
            .is_none_or(|b| fitness[best_i] > b.fitness);
        if better {
            let car = &self.cars[best_i];
            self.evo.best_ever = Some(Champion {
                brain: car.brain.clone(),
                fitness: fitness[best_i],
                lap_time: car.finish_time,
                generation: self.evo.generation,
                trail: car.trail.clone(),
            });
        }

        let brains: Vec<Brain> = self.cars.iter().map(|c| c.brain.clone()).collect();
        self.evo.record(stats, cfg);
        let next = self.evo.next_population(&brains, &fitness, cfg);
        self.cars = spawn(&next, &self.track, self.rays);
        self.time = 0.0;
        self.generation_ended = true;
    }

    /// Throw the current generation away and respawn the same brains.
    pub fn restart_generation(&mut self) {
        let brains: Vec<Brain> = self.cars.iter().map(|c| c.brain.clone()).collect();
        self.cars = spawn(&brains, &self.track, self.rays);
        self.time = 0.0;
    }

    /// Brand new random population; forget all progress.
    pub fn reset_population(&mut self, cfg: &Config) {
        self.evo.clear_progress();
        self.rays = cfg.sensors.rays;
        let brains = self
            .evo
            .random_population(&cfg.layers(), cfg.race.population);
        self.cars = spawn(&brains, &self.track, self.rays);
        self.time = 0.0;
    }

    /// Replace the population with `brain` and mutated variants of it.
    pub fn seed_with(&mut self, brain: &Brain, cfg: &Config) {
        self.evo.clear_progress();
        self.rays = brain.layers[0].saturating_sub(crate::config::INPUT_EXTRA);
        let brains = self.evo.population_from(brain, cfg.race.population, cfg);
        self.cars = spawn(&brains, &self.track, self.rays);
        self.time = 0.0;
    }

    /// Swap the track but keep the evolved brains. Progress stats restart because fitness
    /// values on a different track are not comparable.
    pub fn set_track(&mut self, track: Track) {
        let brains: Vec<Brain> = self.cars.iter().map(|c| c.brain.clone()).collect();
        self.track = track;
        self.evo.clear_progress();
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

    /// Where the ghost of the best-ever run is at generation time `t`.
    pub fn ghost_at(&self, t: f32) -> Option<(Vec2, f32)> {
        let trail = &self.evo.best_ever.as_ref()?.trail;
        if trail.len() < 2 {
            return None;
        }
        let f = t / TRAIL_DT;
        let i = f.floor() as usize;
        if i + 1 >= trail.len() {
            let n = trail.len();
            return Some((trail[n - 1], (trail[n - 1] - trail[n - 2]).angle()));
        }
        let frac = f - i as f32;
        let p = trail[i].lerp(trail[i + 1], frac);
        Some((p, (trail[i + 1] - trail[i]).angle()))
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

    #[test]
    fn generation_rolls_over_and_population_stays_constant() {
        let mut cfg = Config::default();
        cfg.race.population = 30;
        cfg.race.generation_time = 5.0;
        let track = build_track(&cfg).unwrap();
        let mut w = World::new(&cfg, track);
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
    fn set_track_keeps_brains() {
        let cfg = Config::default();
        let track = build_track(&cfg).unwrap();
        let mut w = World::new(&cfg, track);
        let before: Vec<Brain> = w.cars.iter().map(|c| c.brain.clone()).collect();
        let other = Track::random(3, 1.0, cfg.track.width);
        w.set_track(other);
        assert_eq!(before[0], w.cars[0].brain);
        assert_eq!(w.evo.generation, 0);
    }
}
