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
            rays: 7,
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
            cull_fraction: 0.15,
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

impl Config {
    /// Network layer sizes implied by this config: rays + speed + slip -> hidden -> steer, throttle.
    pub fn layers(&self) -> Vec<usize> {
        let mut l = vec![self.sensors.rays + INPUT_EXTRA];
        l.extend(self.evo.hidden.iter().copied().filter(|&h| h > 0));
        l.push(OUTPUTS);
        l
    }

    pub fn load(path: &str) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))
    }
}

/// Non-ray inputs: forward speed and sideways slip.
pub const INPUT_EXTRA: usize = 2;
/// Network outputs, both tanh so always in [-1, 1]:
/// - `out[0]` steering: -1 is full lock toward decreasing heading angle, +1 toward increasing.
/// - `out[1]` throttle: positive accelerates, negative brakes (the car never reverses), 0 coasts.
pub const OUTPUTS: usize = 2;
