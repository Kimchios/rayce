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

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Walls {
    /// Touching a wall ends the attempt.
    Crash,
    /// Walls are solid: the car bounces and scrapes along them and keeps going.
    Bounce,
    /// No wall at the road edge: kerbs, then grass with little grip, then a barrier that ends the
    /// attempt.
    Runoff,
}

impl Walls {
    pub const ALL: [Walls; 3] = [Walls::Crash, Walls::Bounce, Walls::Runoff];
    pub fn label(self) -> &'static str {
        match self {
            Walls::Crash => "Crash",
            Walls::Bounce => "Bounce",
            Walls::Runoff => "Runoff",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Differential {
    /// Splits torque evenly; the wheel with less grip spins up and limits both.
    Open,
    /// Clutch-type limited slip: sends torque to the slower wheel, up to preload plus a share of
    /// the input torque.
    Limited,
    /// Both wheels turn at the same speed.
    Locked,
}

impl Differential {
    pub const ALL: [Differential; 3] = [
        Differential::Open,
        Differential::Limited,
        Differential::Locked,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Differential::Open => "Open",
            Differential::Limited => "Limited slip",
            Differential::Locked => "Locked (spool)",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhysicsModel {
    /// Simple and forgiving: speed, turn rate and a grip factor.
    Arcade,
    /// Real vehicle dynamics: tires, weight transfer, aerodynamics, engine power.
    Realistic,
}

impl PhysicsModel {
    pub const ALL: [PhysicsModel; 2] = [PhysicsModel::Realistic, PhysicsModel::Arcade];
    pub fn label(self) -> &'static str {
        match self {
            PhysicsModel::Arcade => "Arcade",
            PhysicsModel::Realistic => "Realistic",
        }
    }
    pub fn blurb(self) -> &'static str {
        match self {
            PhysicsModel::Arcade => {
                "Simple and forgiving: a top speed, a turn rate and a grip factor."
            }
            PhysicsModel::Realistic => {
                "A real car: engine power, brakes, four tires with load-dependent grip, weight transfer through the suspension, drag and downforce. Brains trained in one model need to retrain in the other."
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Drive {
    Rear,
    Front,
    All,
}

impl Drive {
    pub const ALL: [Drive; 3] = [Drive::Rear, Drive::Front, Drive::All];
    pub fn label(self) -> &'static str {
        match self {
            Drive::Rear => "Rear-wheel drive",
            Drive::Front => "Front-wheel drive",
            Drive::All => "All-wheel drive",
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
    pub walls: Walls,
    /// Bounce mode: share of the speed into the wall that comes back out (0 = dead stop, 1 = rubber).
    pub wall_restitution: f32,
    /// Bounce mode: friction coefficient between car and wall. Scraping along a wall costs speed in
    /// proportion to how hard the car is pressed into it.
    pub wall_friction: f32,
    /// Runoff mode: width of the kerb-and-grass strip between the road edge and the barrier.
    pub runoff_width: f32,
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
            walls: Walls::Crash,
            wall_restitution: 0.25,
            wall_friction: 0.5,
            runoff_width: 40.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct CarCfg {
    pub physics: PhysicsModel,
    /// Settings of the realistic model, in real units.
    pub real: RealCarCfg,
    /// Arcade: terminal speed in world units / second.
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
            physics: PhysicsModel::Realistic,
            real: RealCarCfg::default(),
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

/// The realistic model's car, in SI units (kg, N m, rpm, metres, seconds). The body size comes from
/// the car's length and width at `physics::METERS_PER_UNIT`. Defaults are roughly a GT3 race car.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RealCarCfg {
    /// Car without fuel.
    pub mass: f32,
    /// Fuel on board at the start (kg); burned according to engine output.
    pub fuel: f32,
    /// Brake-specific fuel consumption (grams per kWh produced).
    pub fuel_use: f32,

    // engine
    pub idle_rpm: f32,
    pub peak_torque: f32,
    pub peak_torque_rpm: f32,
    pub redline_rpm: f32,
    /// Torque at idle and at the redline, as shares of peak torque (the curve's shape).
    pub torque_at_idle: f32,
    pub torque_at_redline: f32,
    /// Drag torque of a closed throttle at the redline (N m); less at lower revs.
    pub engine_braking: f32,
    pub engine_inertia: f32,

    // drivetrain
    pub gears: Vec<f32>,
    pub final_drive: f32,
    /// Engine speed the gearbox shifts up at; it shifts down when the lower gear has room.
    pub shift_rpm: f32,
    /// Time without drive while a shift happens (s).
    pub shift_time: f32,
    pub drivetrain_efficiency: f32,
    pub drive: Drive,
    /// All-wheel drive: share of torque sent to the front axle.
    pub awd_front: f32,
    pub differential: Differential,
    /// Limited slip: locking torque at zero input (N m) and extra locking per N m of input.
    pub lsd_preload: f32,
    pub lsd_ramp: f32,

    // brakes and driver aids
    /// Strongest braking the brakes can ask for, in g. The tires decide how much of it happens.
    pub max_brake_g: f32,
    /// Anti-lock brakes: ease off a wheel's brake as soon as it starts to lock.
    pub abs: bool,
    /// Traction control: cut engine torque when the driven wheels start to spin.
    pub traction_control: bool,
    /// Share of the braking done by the front wheels.
    pub brake_front: f32,
    /// Brake temperature (C) above which the pads start to lose bite, and how much they lose
    /// per 100 C past it (share of braking force).
    pub brake_fade_temp: f32,
    pub brake_fade: f32,

    // tires
    pub tire_radius: f32,
    pub wheel_inertia: f32,
    /// Distance a tire rolls before its cornering force catches up with a new slip angle (m).
    pub relaxation_length: f32,
    /// Peak tire friction coefficient at nominal load.
    pub tire_grip: f32,
    /// How much grip per newton drops as a tire is loaded more (0 = none).
    pub load_sensitivity: f32,
    /// Pacejka B, C and E for cornering (slip angle): how sharply grip builds with slip, the
    /// curve's shape, and how it falls off past the peak. Defaults follow published MF-Tyre fits
    /// (C about 1.35 lateral, 1.65 longitudinal).
    pub tire_stiffness: f32,
    pub tire_shape: f32,
    pub tire_curvature: f32,
    /// Pacejka B, C and E for driving and braking (slip ratio).
    pub long_stiffness: f32,
    pub long_shape: f32,
    pub long_curvature: f32,
    /// Tire temperature at the start, where grip peaks, and how far from it grip holds up (C).
    pub tire_start_temp: f32,
    pub tire_optimal_temp: f32,
    pub tire_temp_window: f32,
    /// How quickly tires heat up from sliding and rolling (1 = normal).
    pub tire_heating: f32,
    /// How quickly tires wear from sliding (1 = normal, 0 = never).
    pub tire_wear: f32,
    /// Pressure set cold, at the air temperature (kPa); it rises as the tire heats up.
    pub tire_pressure: f32,
    /// Hot pressure the tire grips best at (kPa), and how much grip it loses away from it.
    pub tire_pressure_optimal: f32,
    pub pressure_sensitivity: f32,
    /// Static camber, front and rear (degrees, negative = top of the wheel leans in).
    pub camber_front: f32,
    pub camber_rear: f32,
    /// Share of body roll the suspension geometry cancels out of the camber (0 = none).
    pub camber_recovery: f32,
    /// How much grip falls away from the best camber (the MF-Tyre PDY3 term, per rad^2), and
    /// the camber that grips best (degrees, negative).
    pub camber_sensitivity: f32,
    pub camber_optimal: f32,
    /// Sideways force from leaning the wheel (camber thrust), per rad, as a share of the load.
    pub camber_stiffness: f32,

    // aerodynamics
    /// Drag coefficient times frontal area (m^2).
    pub cd_a: f32,
    /// Lift coefficient times area (m^2); positive pushes the car down.
    pub cl_a: f32,
    /// Share of the downforce on the front axle.
    pub aero_front: f32,
    /// How far the aero balance moves forward per degree of nose-down pitch (share of the
    /// downforce): diving under braking lowers the nose and pulls the balance forward.
    pub aero_pitch_shift: f32,
    pub rolling_resistance: f32,

    // chassis
    /// Front wheel angle at full steering lock (degrees).
    pub max_steer_deg: f32,
    /// How much the inside front wheel turns tighter than the outside one (0 = parallel, 1 = full
    /// Ackermann geometry).
    pub ackermann: f32,
    /// Share of the car's weight on the front axle at rest.
    pub weight_front: f32,
    pub cg_height: f32,
    /// Body roll per g of cornering and pitch per g of braking (degrees): sets the stiffness of
    /// springs plus anti-roll bars.
    pub roll_gradient: f32,
    pub pitch_gradient: f32,
    /// Height of the roll centres (m). Load moving through them reaches the tires at once; the
    /// rest goes through the springs and dampers.
    pub roll_center_height: f32,
    /// Damping ratio of roll and pitch: below 1 the body overshoots and settles.
    pub suspension_damping: f32,
    /// Share of the side-to-side weight shift taken by the front axle (anti-roll balance).
    pub roll_front: f32,
}

impl Default for RealCarCfg {
    fn default() -> Self {
        Self {
            mass: 1250.0,
            fuel: 40.0,
            fuel_use: 260.0,
            idle_rpm: 1500.0,
            peak_torque: 470.0,
            peak_torque_rpm: 6250.0,
            redline_rpm: 8500.0,
            torque_at_idle: 0.6,
            torque_at_redline: 0.82,
            engine_braking: 70.0,
            engine_inertia: 0.25,
            gears: vec![3.15, 2.19, 1.71, 1.39, 1.16, 0.97],
            final_drive: 3.44,
            shift_rpm: 8200.0,
            shift_time: 0.06,
            drivetrain_efficiency: 0.9,
            drive: Drive::Rear,
            awd_front: 0.4,
            differential: Differential::Limited,
            lsd_preload: 80.0,
            lsd_ramp: 0.4,
            max_brake_g: 1.6,
            abs: true,
            traction_control: true,
            brake_front: 0.62,
            brake_fade_temp: 650.0,
            brake_fade: 0.15,
            tire_radius: 0.34,
            wheel_inertia: 1.2,
            relaxation_length: 0.4,
            tire_grip: 1.45,
            load_sensitivity: 0.15,
            tire_stiffness: 11.0,
            tire_shape: 1.35,
            tire_curvature: 0.0,
            long_stiffness: 13.0,
            long_shape: 1.65,
            long_curvature: 0.46,
            tire_start_temp: 75.0,
            tire_optimal_temp: 90.0,
            tire_temp_window: 40.0,
            tire_heating: 1.0,
            tire_wear: 1.0,
            tire_pressure: 155.0,
            tire_pressure_optimal: 190.0,
            pressure_sensitivity: 1.5,
            camber_front: -3.5,
            camber_rear: -2.5,
            camber_recovery: 0.5,
            camber_sensitivity: 8.0,
            camber_optimal: -1.0,
            camber_stiffness: 0.8,
            cd_a: 0.75,
            cl_a: 1.2,
            aero_front: 0.45,
            aero_pitch_shift: 0.04,
            rolling_resistance: 0.013,
            max_steer_deg: 28.0,
            ackermann: 0.5,
            weight_front: 0.47,
            cg_height: 0.45,
            roll_gradient: 1.5,
            pitch_gradient: 0.8,
            roll_center_height: 0.08,
            suspension_damping: 0.7,
            roll_front: 0.55,
        }
    }
}

impl RealCarCfg {
    /// Engine torque (N m) at `rpm` with the throttle wide open, before the rev limiter.
    pub fn torque_at(&self, rpm: f32) -> f32 {
        let rpm = rpm.max(self.idle_rpm);
        let share = if rpm <= self.peak_torque_rpm {
            let x = (self.peak_torque_rpm - rpm) / (self.peak_torque_rpm - self.idle_rpm).max(1.0);
            1.0 - (1.0 - self.torque_at_idle) * x * x
        } else {
            let x =
                (rpm - self.peak_torque_rpm) / (self.redline_rpm - self.peak_torque_rpm).max(1.0);
            1.0 - (1.0 - self.torque_at_redline) * x * x
        };
        self.peak_torque * share.max(0.0)
    }

    /// Highest power the engine makes (W), and the rpm it makes it at.
    pub fn peak_power(&self) -> (f32, f32) {
        (0..=64)
            .map(|i| {
                let rpm = self.idle_rpm + (self.redline_rpm - self.idle_rpm) * i as f32 / 64.0;
                (
                    self.torque_at(rpm) * rpm * std::f32::consts::TAU / 60.0,
                    rpm,
                )
            })
            .fold((0.0, 0.0), |a, b| if b.0 > a.0 { b } else { a })
    }

    /// Fastest the car can go in top gear at the redline (m/s).
    pub fn geared_top_speed(&self) -> f32 {
        let top = self.gears.last().copied().unwrap_or(1.0) * self.final_drive;
        self.redline_rpm * std::f32::consts::TAU / 60.0 / top.max(1e-3) * self.tire_radius
    }

    /// Flat-out top speed (m/s): where peak power at the wheels equals drag plus rolling
    /// resistance, or the gearing's limit if that comes first.
    pub fn top_speed(&self) -> f32 {
        let (rho, g) = (crate::physics::AIR_DENSITY, crate::physics::GRAVITY);
        let power = self.peak_power().0 * self.drivetrain_efficiency;
        let drag = 0.5 * rho * self.cd_a;
        let roll = self.rolling_resistance * (self.mass + self.fuel) * g;
        // Newton's method on drag v^3 + roll v - power = 0, which has one positive root
        let mut v = (power / drag.max(1e-3)).cbrt().min(power / roll.max(1e-3));
        for _ in 0..8 {
            let f = drag * v * v * v + roll * v - power;
            let df = 3.0 * drag * v * v + roll;
            v = (v - f / df.max(1e-6)).max(1.0);
        }
        v.min(self.geared_top_speed())
    }
}

/// The world the cars drive in. All of it changes how a brain scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EnvCfg {
    /// Air and track temperature (C); tires cool toward it.
    pub ambient_temp: f32,
    /// 0 = dry, 1 = soaking wet. Takes up to 40% of the grip and cools the tires faster.
    pub wetness: f32,
    /// Overall grip of the surface (rubbered-in racing line > 1 > dusty, green track).
    pub track_grip: f32,
    /// Wind speed (m/s) and the direction it blows toward (degrees, 0 = +x).
    pub wind_speed: f32,
    pub wind_dir_deg: f32,
}

impl Default for EnvCfg {
    fn default() -> Self {
        Self {
            ambient_temp: 22.0,
            wetness: 0.0,
            track_grip: 1.0,
            wind_speed: 0.0,
            wind_dir_deg: 0.0,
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
    // Extra inputs and outputs (see `sensors::Layout`). Each changes the network shape.
    pub speed: bool,
    pub slip: bool,
    pub yaw_rate: bool,
    pub g_forces: bool,
    pub lookahead: usize,
    /// Distance between lookahead points, in world units.
    pub lookahead_spacing: f32,
    pub track_position: bool,
    pub tire_grip: bool,
    pub drivetrain: bool,
    pub contact: bool,
    pub memory: usize,
    pub separate_brake: bool,
}

impl Default for SensorCfg {
    fn default() -> Self {
        Self {
            rays: 31,
            fov_deg: 180.0,
            range: 260.0,
            speed: true,
            slip: true,
            yaw_rate: true,
            g_forces: true,
            lookahead: 3,
            lookahead_spacing: 120.0,
            track_position: false,
            tire_grip: true,
            drivetrain: false,
            contact: false,
            memory: 0,
            separate_brake: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EvoCfg {
    /// Hidden layer sizes. Changing these changes the network shape (restart).
    pub hidden: Vec<usize>,
    /// Activation of the hidden neurons (outputs are always tanh). Changing it needs a restart.
    pub activation: crate::brain::Activation,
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
            activation: crate::brain::Activation::Tanh,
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
    /// Height of the hills around the lap (metres from the lowest to the highest point).
    pub hills: f32,
    /// Banking in the tightest corners (degrees); gentler bends get proportionally less.
    pub banking: f32,
}

impl Default for TrackCfg {
    fn default() -> Self {
        Self {
            kind: TrackKind::Preset(Preset::Speedway),
            width: 96.0,
            hills: 6.0,
            banking: 0.0,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Config {
    pub race: RaceCfg,
    pub car: CarCfg,
    pub env: EnvCfg,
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
    env: EnvCfg,
    runoff_width: f32,
    fov_deg: f32,
    range: f32,
    laps: u32,
    generation_time: f32,
    stagnation_time: f32,
    finish_bonus: f32,
    speed_bonus: f32,
    walls: Walls,
    wall_restitution: f32,
    wall_friction: f32,
}

impl Config {
    /// The settings that decide how a run is scored. Changing the network or the evolution
    /// settings does not change them.
    pub fn rules(&self) -> Rules {
        Rules {
            track: self.track.clone(),
            car: self.car.clone(),
            env: self.env.clone(),
            runoff_width: self.race.runoff_width,
            fov_deg: self.sensors.fov_deg,
            range: self.sensors.range,
            laps: self.race.laps,
            generation_time: self.race.generation_time,
            stagnation_time: self.race.stagnation_time,
            finish_bonus: self.race.finish_bonus,
            speed_bonus: self.race.speed_bonus,
            walls: self.race.walls,
            wall_restitution: self.race.wall_restitution,
            wall_friction: self.race.wall_friction,
        }
    }

    /// Network layer sizes implied by this config: rays + speed + slip -> hidden -> steer, throttle.
    pub fn layers(&self) -> Vec<usize> {
        let io = self.layout();
        let mut l = vec![io.inputs()];
        l.extend(self.evo.hidden.iter().copied().filter(|&h| h > 0));
        l.push(io.outputs());
        l
    }

    /// The inputs and outputs a brain built from these settings has.
    pub fn layout(&self) -> crate::sensors::Layout {
        crate::sensors::Layout::from(&self.sensors)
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
        r.wall_restitution = r.wall_restitution.clamp(0.0, 1.0);
        r.wall_friction = r.wall_friction.clamp(0.0, 5.0);

        let c = &mut self.car;
        c.max_speed = c.max_speed.clamp(1.0, 20_000.0);
        c.accel = c.accel.clamp(1.0, 100_000.0);
        c.brake = c.brake.clamp(1.0, 100_000.0);
        c.turn_rate = c.turn_rate.clamp(0.01, 100.0);
        c.grip = c.grip.clamp(0.01, 1_000.0);
        c.response = c.response.clamp(0.1, 1_000.0);
        c.length = c.length.clamp(2.0, 500.0);
        c.width = c.width.clamp(1.0, 500.0);
        let p = &mut c.real;
        p.mass = p.mass.clamp(50.0, 100_000.0);
        p.fuel = p.fuel.clamp(0.0, 10_000.0);
        p.fuel_use = p.fuel_use.clamp(0.0, 2_000.0);
        p.idle_rpm = p.idle_rpm.clamp(100.0, 20_000.0);
        p.peak_torque_rpm = p.peak_torque_rpm.clamp(p.idle_rpm + 1.0, 40_000.0);
        p.redline_rpm = p.redline_rpm.clamp(p.peak_torque_rpm + 1.0, 50_000.0);
        p.peak_torque = p.peak_torque.clamp(1.0, 100_000.0);
        p.torque_at_idle = p.torque_at_idle.clamp(0.0, 1.0);
        p.torque_at_redline = p.torque_at_redline.clamp(0.0, 1.0);
        p.engine_braking = p.engine_braking.clamp(0.0, 10_000.0);
        p.engine_inertia = p.engine_inertia.clamp(0.01, 10.0);
        p.gears.truncate(12);
        if p.gears.is_empty() {
            p.gears.push(1.0);
        }
        p.gears.iter_mut().for_each(|g| *g = g.clamp(0.1, 20.0));
        p.final_drive = p.final_drive.clamp(0.5, 20.0);
        p.shift_rpm = p.shift_rpm.clamp(p.idle_rpm * 1.5, p.redline_rpm);
        p.shift_time = p.shift_time.clamp(0.0, 2.0);
        p.drivetrain_efficiency = p.drivetrain_efficiency.clamp(0.3, 1.0);
        p.awd_front = p.awd_front.clamp(0.0, 1.0);
        p.lsd_preload = p.lsd_preload.clamp(0.0, 10_000.0);
        p.lsd_ramp = p.lsd_ramp.clamp(0.0, 1.0);
        p.max_brake_g = p.max_brake_g.clamp(0.05, 20.0);
        p.brake_front = p.brake_front.clamp(0.0, 1.0);
        p.tire_radius = p.tire_radius.clamp(0.1, 1.5);
        p.wheel_inertia = p.wheel_inertia.clamp(0.1, 50.0);
        p.relaxation_length = p.relaxation_length.clamp(0.0, 3.0);
        p.brake_fade_temp = p.brake_fade_temp.clamp(100.0, 2_000.0);
        p.brake_fade = p.brake_fade.clamp(0.0, 1.0);
        p.tire_grip = p.tire_grip.clamp(0.05, 5.0);
        p.load_sensitivity = p.load_sensitivity.clamp(0.0, 0.9);
        p.tire_stiffness = p.tire_stiffness.clamp(1.0, 50.0);
        p.tire_shape = p.tire_shape.clamp(1.0, 2.5);
        p.tire_curvature = p.tire_curvature.clamp(-5.0, 1.0);
        p.long_stiffness = p.long_stiffness.clamp(1.0, 50.0);
        p.long_shape = p.long_shape.clamp(1.0, 2.5);
        p.long_curvature = p.long_curvature.clamp(-5.0, 1.0);
        p.tire_start_temp = p.tire_start_temp.clamp(-30.0, 200.0);
        p.tire_optimal_temp = p.tire_optimal_temp.clamp(0.0, 200.0);
        p.tire_temp_window = p.tire_temp_window.clamp(5.0, 200.0);
        p.tire_heating = p.tire_heating.clamp(0.0, 20.0);
        p.tire_wear = p.tire_wear.clamp(0.0, 100.0);
        p.cd_a = p.cd_a.clamp(0.0, 20.0);
        p.cl_a = p.cl_a.clamp(-5.0, 50.0);
        p.aero_front = p.aero_front.clamp(0.0, 1.0);
        p.aero_pitch_shift = p.aero_pitch_shift.clamp(0.0, 0.5);
        p.rolling_resistance = p.rolling_resistance.clamp(0.0, 0.5);
        p.max_steer_deg = p.max_steer_deg.clamp(1.0, 60.0);
        p.ackermann = p.ackermann.clamp(0.0, 1.0);
        p.weight_front = p.weight_front.clamp(0.05, 0.95);
        p.cg_height = p.cg_height.clamp(0.05, 3.0);
        p.roll_gradient = p.roll_gradient.clamp(0.05, 15.0);
        p.pitch_gradient = p.pitch_gradient.clamp(0.05, 15.0);
        p.roll_center_height = p.roll_center_height.clamp(0.0, p.cg_height * 0.9);
        p.tire_pressure = p.tire_pressure.clamp(40.0, 600.0);
        p.tire_pressure_optimal = p.tire_pressure_optimal.clamp(40.0, 700.0);
        p.pressure_sensitivity = p.pressure_sensitivity.clamp(0.0, 10.0);
        p.camber_front = p.camber_front.clamp(-15.0, 15.0);
        p.camber_rear = p.camber_rear.clamp(-15.0, 15.0);
        p.camber_recovery = p.camber_recovery.clamp(0.0, 1.0);
        p.camber_sensitivity = p.camber_sensitivity.clamp(0.0, 100.0);
        p.camber_optimal = p.camber_optimal.clamp(-15.0, 15.0);
        p.camber_stiffness = p.camber_stiffness.clamp(0.0, 5.0);
        p.suspension_damping = p.suspension_damping.clamp(0.05, 3.0);
        p.roll_front = p.roll_front.clamp(0.0, 1.0);

        let v = &mut self.env;
        v.ambient_temp = v.ambient_temp.clamp(-30.0, 60.0);
        v.wetness = v.wetness.clamp(0.0, 1.0);
        v.track_grip = v.track_grip.clamp(0.1, 3.0);
        v.wind_speed = v.wind_speed.clamp(0.0, 100.0);
        v.wind_dir_deg = v.wind_dir_deg.clamp(-3600.0, 3600.0);
        self.race.runoff_width = self.race.runoff_width.clamp(5.0, 1_000.0);

        let s = &mut self.sensors;
        s.rays = s.rays.clamp(1, limits::MAX_RAYS);
        s.lookahead = s.lookahead.min(limits::MAX_LOOKAHEAD);
        s.lookahead_spacing = s.lookahead_spacing.clamp(5.0, 5_000.0);
        s.memory = s.memory.min(limits::MAX_MEMORY);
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
        self.track.hills = self.track.hills.clamp(0.0, 200.0);
        self.track.banking = self.track.banking.clamp(-45.0, 45.0);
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
    pub const MAX_LOOKAHEAD: usize = 32;
    pub const MAX_MEMORY: usize = 64;
}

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
        let io = cfg.layout();
        assert_eq!(cfg.layers(), vec![io.inputs(), 256, 128, 64, io.outputs()]);
        assert_eq!(io.inputs(), 120 + cfg.layout().inputs() - 120);
    }

    #[test]
    fn realistic_engine_and_top_speed_look_like_a_gt3_car() {
        let p = RealCarCfg::default();
        let (power, at) = p.peak_power();
        assert!(
            (330e3..420e3).contains(&power),
            "about 500 hp, got {power} W at {at} rpm"
        );
        assert!(at > p.peak_torque_rpm && at <= p.redline_rpm);
        assert!(p.torque_at(p.peak_torque_rpm) == p.peak_torque);
        let v = p.top_speed();
        assert!(
            (70.0..100.0).contains(&v),
            "tops out near 300 km/h, got {} km/h",
            v * 3.6
        );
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
        assert!(changed(|c| c.race.walls = Walls::Bounce));
        assert!(changed(|c| c.race.wall_friction = 1.5));
        assert!(changed(|c| c.car.physics = PhysicsModel::Arcade));
        assert!(changed(|c| c.car.real.tire_grip = 1.1));
        assert!(changed(|c| c.env.wetness = 0.5));
        assert!(changed(|c| c.race.runoff_width = 80.0));
        assert!(!changed(|c| c.evo.mutation_rate = 0.5));
        assert!(!changed(|c| c.evo.hidden = vec![64]));
        assert!(!changed(|c| c.race.population = 900));
        assert!(!changed(|c| c.sensors.rays = 61));
    }
}
