//! Every knob in Rayce lives here. The whole struct is serde-serializable, so a config file
//! is just this struct as JSON. Missing fields fall back to defaults.

use crate::math::Vec2;
use crate::track::Preset;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum TrackKind {
    Preset(Preset),
    Random { seed: u64, complexity: f32 },
    Custom(Vec<Vec2>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Selection {
    Tournament,
    Truncation,
    RankRoulette,
}

impl Selection {
    pub const ALL: [Selection; 3] = [
        Selection::Tournament,
        Selection::Truncation,
        Selection::RankRoulette,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Selection::Tournament => "Tournament",
            Selection::Truncation => "Truncation (top slice)",
            Selection::RankRoulette => "Rank roulette",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Crossover {
    None,
    Uniform,
    SinglePoint,
    Blend,
}

impl Crossover {
    pub const ALL: [Crossover; 4] = [
        Crossover::None,
        Crossover::Uniform,
        Crossover::SinglePoint,
        Crossover::Blend,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Crossover::None => "None (clone + mutate)",
            Crossover::Uniform => "Uniform",
            Crossover::SinglePoint => "Single point",
            Crossover::Blend => "Blend (average)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TrainingMode {
    /// The whole population races, then is replaced at once.
    Generational,
    /// Every car is its own driver: it respawns the moment it dies and keeps trying to beat its own best.
    Continuous,
}

impl TrainingMode {
    pub const ALL: [TrainingMode; 2] = [TrainingMode::Continuous, TrainingMode::Generational];
    pub fn label(self) -> &'static str {
        match self {
            TrainingMode::Generational => "Generational",
            TrainingMode::Continuous => "Continuous",
        }
    }
    pub fn blurb(self) -> &'static str {
        match self {
            TrainingMode::Generational => {
                "Everyone races, dead cars wait, then the whole population is replaced by the next generation."
            }
            TrainingMode::Continuous => {
                "Every car has its own brain and trains itself. It respawns the moment it dies and only keeps a change if it beat its own best. The weakest drivers get replaced by children of the best."
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RaceCfg {
    pub mode: TrainingMode,
    /// When the cars have mastered the track, move them to a harder random one.
    pub endless: bool,
    /// Epochs without a meaningfully faster lap before a track counts as mastered.
    pub endless_patience: u32,
    pub population: usize,
    pub seed: u64,
    /// Seconds of simulated time before a generation is cut off.
    pub generation_time: f32,
    /// A car that makes no progress for this many seconds is stalled out. 0 disables.
    pub stagnation_time: f32,
    pub laps: u32,
    /// Fitness bonus for finishing, as a multiple of track length.
    pub finish_bonus: f32,
    /// Extra bonus for finishing early, as a multiple of track length (scaled by time left).
    pub speed_bonus: f32,
}

impl Default for RaceCfg {
    fn default() -> Self {
        Self {
            mode: TrainingMode::Continuous,
            endless: true,
            endless_patience: 25,
            population: 150,
            seed: 7,
            generation_time: 45.0,
            stagnation_time: 5.0,
            laps: 1,
            finish_bonus: 0.5,
            speed_bonus: 2.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CarCfg {
    /// Terminal speed in world units / second.
    pub max_speed: f32,
    pub accel: f32,
    pub brake: f32,
    /// Max yaw rate at full steering lock (rad/s).
    pub turn_rate: f32,
    /// How fast sideways velocity is killed (1/s). Low = drifty, high = on rails.
    pub grip: f32,
    /// How quickly steering/throttle follow the brain's output (1/s).
    pub response: f32,
    pub length: f32,
    pub width: f32,
}

impl Default for CarCfg {
    fn default() -> Self {
        Self {
            max_speed: 380.0,
            accel: 260.0,
            brake: 520.0,
            turn_rate: 2.6,
            grip: 7.0,
            response: 12.0,
            length: 26.0,
            width: 13.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SensorCfg {
    /// Number of distance rays. Changing this changes the network shape (restart).
    pub rays: usize,
    pub fov_deg: f32,
    pub range: f32,
}

impl Default for SensorCfg {
    fn default() -> Self {
        Self {
            rays: 31,
            fov_deg: 180.0,
            range: 260.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvoCfg {
    /// Hidden layer sizes. Changing these changes the network shape (restart).
    pub hidden: Vec<usize>,
    pub elitism: usize,
    pub mutation_rate: f32,
    pub mutation_strength: f32,
    pub selection: Selection,
    pub tournament_size: usize,
    /// Fraction of the survivors pool used by Truncation selection.
    pub truncation_frac: f32,
    pub crossover: Crossover,
    pub crossover_rate: f32,
    /// Fraction of each new generation replaced by brand new random brains.
    pub fresh_blood: f32,
    /// Boost mutation when the best fitness stalls for several generations.
    pub adaptive: bool,
    /// Generational: how widely mutation strength varies between children. Each child's strength is
    /// the base times a log-normal factor, so some children polish the line and some jump far.
    pub mutation_spread: f32,
    /// Continuous: fraction of the weakest drivers replaced by children of the best, once per epoch.
    pub cull_fraction: f32,
    /// Continuous: vary how many weights each attempt changes, so most attempts are small tweaks.
    pub multiscale: bool,
    /// Continuous: replacement drivers start as near-copies of a good driver instead of heavy
    /// mutants, so they can finish from their first attempt.
    pub gentle_children: bool,
    /// Continuous: a driver in the weak group is only replaced after this many attempts in a row
    /// without improving. 0 replaces the weak group every epoch regardless.
    pub dry_attempts: u32,
}

impl Default for EvoCfg {
    fn default() -> Self {
        Self {
            hidden: vec![10, 8],
            elitism: 4,
            mutation_rate: 0.12,
            mutation_strength: 0.35,
            selection: Selection::Tournament,
            tournament_size: 5,
            truncation_frac: 0.2,
            crossover: Crossover::Uniform,
            crossover_rate: 0.7,
            fresh_blood: 0.03,
            adaptive: true,
            mutation_spread: 0.6,
            cull_fraction: 0.3,
            multiscale: true,
            gentle_children: true,
            dry_attempts: 8,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TrackCfg {
    pub kind: TrackKind,
    pub width: f32,
}

impl Default for TrackCfg {
    fn default() -> Self {
        Self {
            kind: TrackKind::Preset(Preset::Speedway),
            width: 96.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    pub race: RaceCfg,
    pub car: CarCfg,
    pub sensors: SensorCfg,
    pub evo: EvoCfg,
    pub track: TrackCfg,
}

/// Everything that changes what a given brain scores. When any of it changes, old records and
/// per-car bests no longer mean anything and have to be thrown away.
#[derive(Clone, Debug, PartialEq)]
pub struct Rules {
    track: TrackCfg,
    car: CarCfg,
    fov_deg: f32,
    range: f32,
    laps: u32,
    generation_time: f32,
    stagnation_time: f32,
    finish_bonus: f32,
    speed_bonus: f32,
}

impl Config {
    /// The settings that decide how a run is scored. Changing the network or the evolution
    /// settings does not change them.
    pub fn rules(&self) -> Rules {
        Rules {
            track: self.track.clone(),
            car: self.car.clone(),
            fov_deg: self.sensors.fov_deg,
            range: self.sensors.range,
            laps: self.race.laps,
            generation_time: self.race.generation_time,
            stagnation_time: self.race.stagnation_time,
            finish_bonus: self.race.finish_bonus,
            speed_bonus: self.race.speed_bonus,
        }
    }

    /// Network layer sizes implied by this config: rays + speed + slip -> hidden -> steer, throttle.
    pub fn layers(&self) -> Vec<usize> {
        let mut l = vec![self.sensors.rays + INPUT_EXTRA];
        l.extend(self.evo.hidden.iter().copied().filter(|&h| h > 0));
        l.push(OUTPUTS);
        l
    }

    pub fn load(path: &str) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut cfg: Config = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        cfg.sanitize();
        Ok(cfg)
    }

    /// Clamp every setting to a range where the simulation still works. The UI lets you type
    /// values far past the sliders, so this is the one place that decides what is too much.
    pub fn sanitize(&mut self) {
        let r = &mut self.race;
        r.population = r.population.clamp(2, limits::MAX_CARS);
        r.generation_time = r.generation_time.clamp(1.0, 36_000.0);
        r.stagnation_time = r.stagnation_time.clamp(0.0, 3_600.0);
        r.laps = r.laps.clamp(1, 1_000);
        r.finish_bonus = r.finish_bonus.clamp(0.0, 100.0);
        r.speed_bonus = r.speed_bonus.clamp(0.0, 100.0);
        r.endless_patience = r.endless_patience.clamp(1, 100_000);

        let c = &mut self.car;
        c.max_speed = c.max_speed.clamp(1.0, 20_000.0);
        c.accel = c.accel.clamp(1.0, 100_000.0);
        c.brake = c.brake.clamp(1.0, 100_000.0);
        c.turn_rate = c.turn_rate.clamp(0.01, 100.0);
        c.grip = c.grip.clamp(0.01, 1_000.0);
        c.response = c.response.clamp(0.1, 1_000.0);
        c.length = c.length.clamp(2.0, 500.0);
        c.width = c.width.clamp(1.0, 500.0);

        let s = &mut self.sensors;
        s.rays = s.rays.clamp(1, limits::MAX_RAYS);
        s.fov_deg = s.fov_deg.clamp(1.0, 360.0);
        s.range = s.range.clamp(10.0, 20_000.0);

        let e = &mut self.evo;
        e.hidden.truncate(limits::MAX_HIDDEN_LAYERS);
        e.hidden
            .iter_mut()
            .for_each(|h| *h = (*h).clamp(1, limits::MAX_NEURONS));
        e.elitism = e.elitism.min(limits::MAX_CARS);
        e.mutation_rate = e.mutation_rate.clamp(0.0, 1.0);
        e.mutation_strength = e.mutation_strength.clamp(0.0, 10.0);
        e.tournament_size = e.tournament_size.clamp(1, 1_000);
        e.truncation_frac = e.truncation_frac.clamp(0.01, 1.0);
        e.crossover_rate = e.crossover_rate.clamp(0.0, 1.0);
        e.fresh_blood = e.fresh_blood.clamp(0.0, 1.0);
        e.mutation_spread = e.mutation_spread.clamp(0.0, 5.0);
        e.cull_fraction = e.cull_fraction.clamp(0.0, 1.0);
        e.dry_attempts = e.dry_attempts.min(100_000);

        self.track.width = self.track.width.clamp(20.0, 2_000.0);
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))
    }
}

/// Hard upper limits. Sliders let you type past their range, but never past these.
pub mod limits {
    pub const MAX_CARS: usize = 20_000;
    pub const MAX_RAYS: usize = 1_000;
    pub const MAX_NEURONS: usize = 1_024;
    pub const MAX_HIDDEN_LAYERS: usize = 16;
}

/// Non-ray inputs: forward speed and sideways slip.
pub const INPUT_EXTRA: usize = 2;
/// Network outputs, both tanh so always in [-1, 1]:
/// - `out[0]` steering: -1 is full lock toward decreasing heading angle, +1 toward increasing.
/// - `out[1]` throttle: positive accelerates, negative brakes (the car never reverses), 0 coasts.
pub const OUTPUTS: usize = 2;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_keeps_wild_values_in_range() {
        let mut cfg = Config::default();
        cfg.sensors.rays = 0;
        cfg.race.population = 10_000_000;
        cfg.evo.hidden = vec![0, 5_000_000];
        cfg.car.max_speed = -5.0;
        cfg.evo.mutation_rate = 9.0;
        cfg.sanitize();
        assert_eq!(cfg.sensors.rays, 1);
        assert_eq!(cfg.race.population, limits::MAX_CARS);
        assert_eq!(cfg.evo.hidden, vec![1, limits::MAX_NEURONS]);
        assert_eq!(cfg.car.max_speed, 1.0);
        assert_eq!(cfg.evo.mutation_rate, 1.0);
    }

    #[test]
    fn values_past_the_old_caps_are_allowed() {
        let mut cfg = Config::default();
        cfg.sensors.rays = 120;
        cfg.evo.hidden = vec![256, 128, 64];
        cfg.race.population = 4_000;
        cfg.sanitize();
        assert_eq!(cfg.sensors.rays, 120);
        assert_eq!(cfg.evo.hidden, vec![256, 128, 64]);
        assert_eq!(cfg.race.population, 4_000);
        assert_eq!(cfg.layers(), vec![122, 256, 128, 64, 2]);
    }

    #[test]
    fn a_config_file_missing_fields_falls_back_to_defaults() {
        let cfg: Config = serde_json::from_str(r#"{"race":{"population":777}}"#).unwrap();
        assert_eq!(cfg.race.population, 777);
        assert_eq!(cfg.car, CarCfg::default());
    }

    #[test]
    fn rules_change_with_anything_that_affects_scoring_and_nothing_else() {
        let base = Config::default();
        let changed = |f: fn(&mut Config)| {
            let mut c = base.clone();
            f(&mut c);
            c.rules() != base.rules()
        };
        assert!(changed(|c| c.race.laps = 9));
        assert!(changed(|c| c.race.speed_bonus = 7.0));
        assert!(changed(|c| c.race.generation_time = 99.0));
        assert!(changed(|c| c.car.max_speed = 999.0));
        assert!(changed(|c| c.sensors.range = 500.0));
        assert!(changed(|c| c.track.width = 70.0));
        assert!(!changed(|c| c.evo.mutation_rate = 0.5));
        assert!(!changed(|c| c.evo.hidden = vec![64]));
        assert!(!changed(|c| c.race.population = 900));
        assert!(!changed(|c| c.sensors.rays = 61));
    }
}
