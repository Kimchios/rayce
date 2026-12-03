//! Vehicle dynamics for the realistic model, and solid walls for both models.
//!
//! The realistic car is a rigid body on four independently spinning wheels, integrated at
//! `SUBSTEPS` times the simulation rate:
//! - **Engine**: a torque curve between idle and redline, a rev limiter, engine braking on a
//!   closed throttle, and the engine's inertia felt through the gears.
//! - **Drivetrain**: gearbox with automatic shifting (and a moment without drive per shift),
//!   final drive, losses, rear/front/all-wheel drive, and open, limited-slip or locked
//!   differentials.
//! - **Tires**: each wheel spins at its own speed. Drive and brake force come from the slip ratio
//!   and cornering force from the slip angle, both through Pacejka "magic formula" curves,
//!   combined in a friction ellipse. So wheels spin up under too much power, lock under too much
//!   brake (and a locked front wheel doesn't steer), and grip falls off as a tire is loaded harder.
//!   Tires heat up from sliding and rolling, cool in the airflow, grip best in a temperature
//!   window, and wear.
//! - **Suspension**: weight shifts front/rear and side to side through springs and dampers.
//! - **Aerodynamics**: drag and downforce from the airflow (including wind), rolling resistance.
//! - **Fuel** burns with engine output, so the car gets lighter.
//! - **Surfaces**: kerbs and grass under each wheel have their own grip and rolling resistance.
//!
//! Positions and velocities stay in world units like the rest of the sim; the physics converts to
//! metres at `METERS_PER_UNIT`.

use crate::config::{Config, Differential, Drive, EnvCfg, RealCarCfg};
use crate::math::*;
use crate::track::Track;
use std::f32::consts::TAU;

/// World units to metres. The default car (26 x 13 units) is then 4.55 m x 2.3 m, and the default
/// road (96 units) is 16.8 m wide.
pub const METERS_PER_UNIT: f32 = 0.175;
pub const GRAVITY: f32 = 9.81;
pub const AIR_DENSITY: f32 = 1.225;
/// Physics steps per simulation step (60 Hz -> 120 Hz).
const SUBSTEPS: u32 = 2;
/// Slip angles and ratios are computed as if the wheel were rolling at least this fast (m/s), so
/// they stay finite and calm when the car is (nearly) stopped.
const SLIP_SPEED_FLOOR: f32 = 0.5;
const SLIP_RATIO_FLOOR: f32 = 2.0;
/// Heat capacity of a tire's working surface layer (J/K), and the sliding energy that wears a
/// tire out completely (J).
const TIRE_HEAT_CAPACITY: f32 = 6_000.0;
const WEAR_ENERGY: f32 = 2.5e7;
/// Brake discs start at this temperature (C); their heat capacity (J/K) per wheel.
const AMBIENT_BRAKE: f32 = 150.0;
const BRAKE_HEAT_CAPACITY: f32 = 5_000.0;
/// Slip ratios where ABS and traction control step in (a little past the tire's peak grip).
const ABS_SLIP: f32 = 0.15;
const TC_SLIP: f32 = 0.12;
/// Kerb strip width as a share of the road width (matches what is drawn).
pub const KERB_SHARE: f32 = 0.07;

/// What a tire is rolling on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Surface {
    #[default]
    Asphalt,
    Kerb,
    Grass,
}

impl Surface {
    fn grip(self) -> f32 {
        match self {
            Surface::Asphalt => 1.0,
            Surface::Kerb => 0.9,
            Surface::Grass => 0.5,
        }
    }
    /// Rolling resistance on top of the tire's own.
    fn drag(self) -> f32 {
        match self {
            Surface::Asphalt => 0.0,
            Surface::Kerb => 0.01,
            Surface::Grass => 0.09,
        }
    }
    pub fn label(self) -> &'static str {
        match self {
            Surface::Asphalt => "asphalt",
            Surface::Kerb => "kerb",
            Surface::Grass => "grass",
        }
    }
}

/// The road under the car: its slope, how it curves over crests and dips, and its banking.
#[derive(Clone, Copy, Debug)]
pub struct Ground {
    /// Direction of the road (unit vector in the plane) and its left side.
    pub along: Vec2,
    /// Rise per metre along `along`.
    pub grade: f32,
    /// Vertical curvature (1/m): positive in a dip (presses the car down), negative over a crest.
    pub vertical_curve: f32,
    /// Banking (rad): positive when the road's left (+perp) edge is the low side.
    pub bank: f32,
}

impl Ground {
    #[cfg(test)]
    pub const FLAT: Ground = Ground {
        along: v2(1.0, 0.0),
        grade: 0.0,
        vertical_curve: 0.0,
        bank: 0.0,
    };
}

/// Where a car is and how it moves, in world units (velocity in units/s, yaw rate in rad/s).
#[derive(Clone, Copy, Debug, Default)]
pub struct Body {
    pub pos: Vec2,
    pub heading: f32,
    pub vel: Vec2,
    pub yaw_rate: f32,
}

/// What one tire is doing right now.
#[derive(Clone, Copy, Debug, Default)]
pub struct Tire {
    /// Vertical load (N).
    pub load: f32,
    /// Share of the available grip in use, 1.0 = at the limit.
    pub usage: f32,
    /// Slip angle (rad) and slip ratio (positive = spinning faster than the road, -1 = locked).
    pub slip: f32,
    pub slip_ratio: f32,
    /// Wheel spin (rad/s).
    pub omega: f32,
    /// Surface temperature (C) and wear (0 = new, 1 = gone).
    pub temp: f32,
    pub wear: f32,
    /// Brake disc temperature (C).
    pub brake_temp: f32,
    /// Pressure now (kPa), up from the cold setting as the tire heats.
    pub pressure: f32,
    /// Camber against the road right now (degrees, negative = top leaning in).
    pub camber: f32,
    /// Cornering force the tire has built up so far (N): it lags the slip angle.
    lateral: f32,
    pub surface: Surface,
}

/// Everything the realistic model remembers between steps besides the body: tires, gearbox,
/// fuel, and the suspension's state. Tires are front-left, front-right, rear-left, rear-right
/// (left being the +perp side).
#[derive(Clone, Debug, Default)]
pub struct Chassis {
    pub tires: [Tire; 4],
    /// Gear index (0 = first) and engine speed.
    pub gear: usize,
    pub rpm: f32,
    /// Engine torque being produced (N m), negative while engine braking.
    pub engine_torque: f32,
    /// Share of engine torque traction control lets through, and of each wheel's brake ABS lets
    /// through (1 = no intervention).
    pub tc: f32,
    pub abs: [f32; 4],
    pub fuel: f32,
    shift_timer: f32,
    /// Forward and sideways acceleration of the body (m/s^2), as an accelerometer reads it.
    pub ax: f32,
    pub ay: f32,
    /// Body roll (rad, positive = leaning toward the right-hand side, as in a left turn) and
    /// pitch (rad, positive = nose down), with their rates.
    pub roll: f32,
    pub pitch: f32,
    roll_rate: f32,
    pitch_rate: f32,
    ready: bool,
}

impl Chassis {
    /// Tires at their start temperature, a full tank, first gear.
    fn start(&mut self, p: &RealCarCfg) {
        *self = Chassis {
            fuel: p.fuel,
            rpm: p.idle_rpm,
            tc: 1.0,
            abs: [1.0; 4],
            ready: true,
            ..Chassis::default()
        };
        for t in &mut self.tires {
            t.temp = p.tire_start_temp;
            t.brake_temp = AMBIENT_BRAKE;
        }
    }
}

/// Everything about the car and the world that the settings decide, worked out once per
/// simulation step and shared by every car.
pub struct Vehicle<'a> {
    p: &'a RealCarCfg,
    env: &'a EnvCfg,
    len_m: f32,
    wid_m: f32,
    wheelbase: f32,
    /// Centre of gravity to front and rear axle (m).
    to_front: f32,
    to_rear: f32,
    track_width: f32,
    /// Wheel positions in the body frame (forward, left), metres.
    wheels: [(f32, f32); 4],
    /// Share of drive torque and of brake force per wheel.
    drive_share: [f32; 4],
    brake_share: [f32; 4],
    /// Grip of the surface itself: track grip and wetness.
    surface_grip: f32,
    /// Wind velocity (m/s).
    wind: Vec2,
    /// Top speed in world units / s, used to scale the speed sensor.
    pub speed_scale: f32,
    /// Roll and pitch: inertia (kg m^2), stiffness of springs plus bars (N m/rad), damping.
    roll_inertia: f32,
    roll_stiffness: f32,
    roll_damping: f32,
    pitch_inertia: f32,
    pitch_stiffness: f32,
    pitch_damping: f32,
}

impl<'a> Vehicle<'a> {
    pub fn new(cfg: &'a Config) -> Vehicle<'a> {
        let p = &cfg.car.real;
        let (len_m, wid_m) = (
            cfg.car.length * METERS_PER_UNIT,
            cfg.car.width * METERS_PER_UNIT,
        );
        let wheelbase = len_m * 0.6;
        let track_width = wid_m * 0.85;
        // static front load share = to_rear / wheelbase
        let to_rear = wheelbase * p.weight_front;
        let to_front = wheelbase - to_rear;
        let half = track_width * 0.5;
        let drive_share = match p.drive {
            Drive::Rear => [0.0, 0.0, 0.5, 0.5],
            Drive::Front => [0.5, 0.5, 0.0, 0.0],
            Drive::All => {
                let f = p.awd_front * 0.5;
                [f, f, 0.5 - f, 0.5 - f]
            }
        };
        let bf = p.brake_front * 0.5;
        // springs and anti-roll bars stiff enough for the asked roll and pitch per g
        let mass = p.mass + p.fuel;
        let arm = (p.cg_height - p.roll_center_height).max(0.01);
        let roll_stiffness = mass * arm / (p.roll_gradient.to_radians() / GRAVITY);
        let pitch_stiffness = mass * p.cg_height / (p.pitch_gradient.to_radians() / GRAVITY);
        let h2 = (2.0 * p.cg_height).powi(2);
        let roll_inertia = mass * (wid_m * wid_m + h2) / 12.0;
        let pitch_inertia = mass * (len_m * len_m + h2) / 12.0;
        let damp = |k: f32, i: f32| 2.0 * p.suspension_damping * (k * i).sqrt();
        Vehicle {
            p,
            env: &cfg.env,
            len_m,
            wid_m,
            wheelbase,
            to_front,
            to_rear,
            track_width,
            wheels: [
                (to_front, half),
                (to_front, -half),
                (-to_rear, half),
                (-to_rear, -half),
            ],
            drive_share,
            brake_share: [bf, bf, 0.5 - bf, 0.5 - bf],
            surface_grip: cfg.env.track_grip * (1.0 - 0.4 * cfg.env.wetness),
            wind: Vec2::from_angle(cfg.env.wind_dir_deg.to_radians()) * cfg.env.wind_speed,
            speed_scale: p.top_speed() / METERS_PER_UNIT,
            roll_inertia,
            roll_stiffness,
            roll_damping: damp(roll_stiffness, roll_inertia),
            pitch_inertia,
            pitch_stiffness,
            pitch_damping: damp(pitch_stiffness, pitch_inertia),
        }
    }

    /// Tire size in world units: (diameter, width).
    pub fn tire_size(&self) -> (f32, f32) {
        (
            2.0 * self.p.tire_radius / METERS_PER_UNIT,
            0.3 / METERS_PER_UNIT,
        )
    }

    /// Where wheel `k` is in the world (world units).
    pub fn wheel_pos(&self, body: &Body, k: usize) -> Vec2 {
        let fwd = Vec2::from_angle(body.heading);
        let (x, y) = self.wheels[k];
        body.pos + (fwd * x + fwd.perp() * y) * (1.0 / METERS_PER_UNIT)
    }

    /// Front wheel angles (left, right) for a steering input, with Ackermann geometry: the
    /// inside wheel turns tighter because it runs on a smaller circle.
    pub fn steer_angles(&self, steer: f32) -> (f32, f32) {
        let delta = steer * self.p.max_steer_deg.to_radians();
        if delta.abs() < 1e-4 || self.p.ackermann == 0.0 {
            return (delta, delta);
        }
        let radius = self.wheelbase / delta.tan();
        let half = self.track_width * 0.5;
        let left = (self.wheelbase / (radius - half)).atan();
        let right = (self.wheelbase / (radius + half)).atan();
        let a = self.p.ackermann;
        (delta + (left - delta) * a, delta + (right - delta) * a)
    }
}

/// Radius of gyration squared, in world units squared: yaw inertia / mass. Wall impulses use it to
/// turn an off-centre hit into spin.
pub fn gyration_sq(length: f32, width: f32) -> f32 {
    (length * length + width * width) / 12.0
}

/// Pacejka magic formula, normalised: peak 1 at the curve's optimum slip.
#[inline]
fn magic(slip: f32, b: f32, c: f32, e: f32) -> f32 {
    let bx = b * slip;
    fast_sin(c * fast_atan2(bx - e * (bx - fast_atan2(bx, 1.0)), 1.0))
}

/// Sine for |x| <= 3 pi / 2 (all the magic formula ever asks for, since C <= 2.5), to about 1e-4.
#[inline]
fn fast_sin(x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    // fold onto [-pi/2, pi/2], where sin is symmetric about the peak
    let x = if x > FRAC_PI_2 {
        PI - x
    } else if x < -FRAC_PI_2 {
        -PI - x
    } else {
        x
    };
    let x2 = x * x;
    x * (1.0 + x2 * (-0.166_666_67 + x2 * (0.008_333_31 + x2 * -0.000_198_409)))
}

/// Work out which surface each tire is on. With `runoff` the road edge has kerbs, then grass;
/// otherwise every tire is on asphalt (walls keep the car on the road).
pub fn update_surfaces(
    chassis: &mut Chassis,
    body: &Body,
    veh: &Vehicle,
    track: &Track,
    idx: usize,
    runoff: bool,
) {
    for k in 0..4 {
        chassis.tires[k].surface = if runoff {
            let at = veh.wheel_pos(body, k);
            let i = track.nearest_local(at, idx, 4);
            let off = track.centerline_distance(at, i) - track.width * 0.5;
            if off <= 0.0 {
                Surface::Asphalt
            } else if off <= track.width * KERB_SHARE {
                Surface::Kerb
            } else {
                Surface::Grass
            }
        } else {
            Surface::Asphalt
        };
    }
}

/// Advance the realistic model by `dt` seconds. `steer` is in [-1, 1], `gas` and `brake` in
/// [0, 1] (both at once is allowed). The engine only ever drives forward, but the car can slide
/// and spin any way.
#[allow(clippy::too_many_arguments)]
pub fn step_realistic(
    body: &mut Body,
    chassis: &mut Chassis,
    steer: f32,
    gas: f32,
    brake: f32,
    veh: &Vehicle,
    ground: &Ground,
    dt: f32,
) {
    let p = veh.p;
    if !chassis.ready {
        chassis.start(p);
    }
    let h = dt / SUBSTEPS as f32;
    // steering is fixed for the whole step: work out the wheel angles once
    let (left, right) = veh.steer_angles(steer);
    let wheel_angles = [left.sin_cos(), right.sin_cos(), (0.0, 1.0), (0.0, 1.0)];
    for _ in 0..SUBSTEPS {
        substep(body, chassis, &wheel_angles, gas, brake, veh, ground, h);
    }
    // automatic gearbox: up at the shift point, down once the lower gear has room again. Like a
    // real gearbox controller it goes by road speed, so wheelspin doesn't trigger upshifts.
    if chassis.shift_timer <= 0.0 {
        let g = chassis.gear.min(p.gears.len() - 1);
        let road = body.vel.dot(Vec2::from_angle(body.heading)) * METERS_PER_UNIT;
        let rpm_at = |gear: usize| {
            road.max(0.0) / p.tire_radius * p.gears[gear] * p.final_drive * 60.0 / TAU
        };
        if rpm_at(g) > p.shift_rpm && g + 1 < p.gears.len() {
            chassis.gear = g + 1;
            chassis.shift_timer = p.shift_time;
        } else if g > 0 && rpm_at(g - 1) < p.shift_rpm * 0.72 {
            chassis.gear = g - 1;
            chassis.shift_timer = p.shift_time;
        }
    }
}

/// One physics step. `wheel_angles` holds (sin, cos) of each wheel's steering angle.
#[allow(clippy::too_many_arguments)]
fn substep(
    body: &mut Body,
    ch: &mut Chassis,
    wheel_angles: &[(f32, f32); 4],
    gas: f32,
    brake: f32,
    veh: &Vehicle,
    ground: &Ground,
    h: f32,
) {
    let p = veh.p;
    let mass = p.mass + ch.fuel;
    let inertia = mass * (veh.len_m * veh.len_m + veh.wid_m * veh.wid_m) / 12.0;
    let fwd = Vec2::from_angle(body.heading);
    let left = fwd.perp();
    let v = body.vel * METERS_PER_UNIT;
    let (u, w) = (v.dot(fwd), v.dot(left));
    let r = body.yaw_rate;
    let air = v - veh.wind;
    let (air_u, air_w) = (air.dot(fwd), air.dot(left));

    // --- the road: hills and banking change how hard gravity presses the car down ---
    let track_left = ground.along.perp();
    let slope = ground.grade.atan();
    let along_speed = v.dot(ground.along);
    let felt = fwd * ch.ax + left * ch.ay; // the body's acceleration in the world
    let press = slope.cos() * ground.bank.cos()
        + along_speed * along_speed * ground.vertical_curve / GRAVITY
        + felt.dot(track_left) * ground.bank.sin() / GRAVITY;
    let weight = mass * GRAVITY * press.max(0.0);

    // --- tire loads: weight, downforce, and weight transfer ---
    // Front/rear: the pitch springs and dampers carry it.
    // Side to side: part goes straight through the roll centres, the rest through the roll
    // springs, anti-roll bars and dampers. Cornering toward +left loads the right-hand tires.
    let downforce = 0.5 * AIR_DENSITY * p.cl_a * air_u * air_u;
    // nose down (braking) moves the aero balance forward, nose up moves it back
    let aero_front = (p.aero_front + p.aero_pitch_shift * ch.pitch.to_degrees()).clamp(0.0, 1.0);
    let pitch_transfer =
        (veh.pitch_stiffness * ch.pitch + veh.pitch_damping * ch.pitch_rate) / veh.wheelbase;
    let front = weight * veh.to_rear / veh.wheelbase + downforce * aero_front + pitch_transfer;
    let rear =
        weight * veh.to_front / veh.wheelbase + downforce * (1.0 - aero_front) - pitch_transfer;
    let elastic =
        (veh.roll_stiffness * ch.roll + veh.roll_damping * ch.roll_rate) / veh.track_width;
    let through_centres = mass * ch.ay * p.roll_center_height / veh.track_width;
    let front_share = veh.to_rear / veh.wheelbase;
    let roll_f = elastic * p.roll_front + through_centres * front_share;
    let roll_r = elastic * (1.0 - p.roll_front) + through_centres * (1.0 - front_share);
    let loads = [
        front * 0.5 - roll_f,
        front * 0.5 + roll_f,
        rear * 0.5 - roll_r,
        rear * 0.5 + roll_r,
    ]
    .map(|f| f.max(0.0));
    let nominal = mass * GRAVITY * 0.25;

    // --- engine and gearbox ---
    let ratio = p.gears[ch.gear.min(p.gears.len() - 1)] * p.final_drive;
    let driven_spin: f32 = (0..4)
        .map(|k| veh.drive_share[k] * ch.tires[k].omega)
        .sum::<f32>();
    let wheel_rpm = driven_spin * ratio * 60.0 / TAU;
    // pulling away, the clutch slips and the engine runs where the throttle takes it, up to its
    // torque peak at full throttle, until the wheels catch up
    let gas = gas.clamp(0.0, 1.0);
    let launch = p.idle_rpm + (p.peak_torque_rpm - p.idle_rpm) * gas;
    ch.rpm = wheel_rpm.max(launch);
    let mut torque = 0.0;
    if ch.shift_timer > 0.0 {
        ch.shift_timer -= h;
    } else if ch.fuel > 0.0 && ch.rpm < p.redline_rpm {
        torque = gas * p.torque_at(ch.rpm) * ch.tc;
    }
    if wheel_rpm > p.idle_rpm * 1.05 {
        torque -= (1.0 - gas) * p.engine_braking * (ch.rpm / p.redline_rpm);
    }
    ch.engine_torque = torque;
    let engine_power = torque.max(0.0) * ch.rpm * TAU / 60.0;
    ch.fuel = (ch.fuel - p.fuel_use / 3.6e9 * engine_power * h).max(0.0);
    let efficiency = if torque > 0.0 {
        p.drivetrain_efficiency
    } else {
        1.0
    };
    let wheel_torque = torque * ratio * efficiency;
    // the engine's own inertia, felt at the driven wheels through the gearing
    let engine_inertia = p.engine_inertia * ratio * ratio;

    let mut drive = veh.drive_share.map(|s| wheel_torque * s);
    let spin_inertia = |k: usize| p.wheel_inertia + engine_inertia * veh.drive_share[k];
    // differentials: move torque from the faster wheel to the slower one, up to the lock limit,
    // never so much that they swap places within a step
    for (a, b) in [(0, 1), (2, 3)] {
        if veh.drive_share[a] == 0.0 {
            continue;
        }
        let input = drive[a] + drive[b];
        let capacity = match p.differential {
            Differential::Open => 0.0,
            Differential::Limited => p.lsd_preload + p.lsd_ramp * input.abs(),
            Differential::Locked => f32::INFINITY,
        };
        let gap = ch.tires[a].omega - ch.tires[b].omega;
        let even_out = spin_inertia(a) * gap.abs() * 0.5 / h;
        let moved = capacity.min(even_out) * gap.signum();
        drive[a] -= moved;
        drive[b] += moved;
    }

    // --- tires ---
    let brake_force = brake.clamp(0.0, 1.0) * p.max_brake_g * mass * GRAVITY;
    let quarter = mass * 0.25;
    let speed = v.length();
    let wet = veh.env.wetness;
    let radius = p.tire_radius;
    let (mut fx_body, mut fy_body, mut yaw_moment) = (0.0, 0.0, 0.0);
    for k in 0..4 {
        let (x, y) = veh.wheels[k];
        let (s, c) = wheel_angles[k];
        // the wheel's velocity in its own frame (rolling direction, sideways)
        let (vbx, vby) = (u - r * y, w + r * x);
        let vx = vbx * c + vby * s;
        let vy = -vbx * s + vby * c;
        let abs_k = ch.abs[k];
        let tire = &mut ch.tires[k];

        let load = loads[k];
        let load_factor = (1.0 - p.load_sensitivity * (load / nominal - 1.0)).clamp(0.2, 2.0);
        // pressure follows the tire's temperature (set cold, at the air temperature)
        let pressure = p.tire_pressure * (tire.temp + 273.15) / (veh.env.ambient_temp + 273.15);
        let off_pressure = (pressure - p.tire_pressure_optimal) / p.tire_pressure_optimal;
        let pressure_factor = (1.0 - p.pressure_sensitivity * off_pressure * off_pressure).max(0.6);
        let softness = (p.tire_pressure_optimal / pressure).max(0.1);
        // camber: static, plus however much body roll the geometry doesn't cancel. `lean` is the
        // wheel's tilt toward +left; `negative` the camber as an engineer reads it.
        let static_camber = if k < 2 { p.camber_front } else { p.camber_rear }.to_radians();
        let lean = if y > 0.0 {
            static_camber
        } else {
            -static_camber
        } - ch.roll * (1.0 - p.camber_recovery);
        let negative = if y > 0.0 { lean } else { -lean };
        let off_camber = negative - p.camber_optimal.to_radians();
        let camber_factor = (1.0 - p.camber_sensitivity * off_camber * off_camber).max(0.6);
        tire.pressure = pressure;
        tire.camber = negative.to_degrees();
        let off_temp = (tire.temp - p.tire_optimal_temp) / p.tire_temp_window;
        let temp_factor = (1.0 - 0.25 * off_temp * off_temp).clamp(0.6, 1.0);
        let grip = p.tire_grip
            * load_factor
            * pressure_factor
            * camber_factor
            * temp_factor
            * (1.0 - 0.3 * tire.wear)
            * tire.surface.grip()
            * veh.surface_grip;
        let limit = grip * load;

        // wheel spin: drive torque against the road's reaction, solved implicitly because the
        // tire's force reacts to wheel speed far faster than one step
        let inertia_k = spin_inertia(k);
        let rolling = vx.abs().max(SLIP_RATIO_FLOOR);
        let ratio_now = (tire.omega * radius - vx) / rolling;
        let fx_now = limit * magic(ratio_now, p.long_stiffness, p.long_shape, p.long_curvature);
        let stiffness = limit * p.long_stiffness * p.long_shape * radius / rolling;
        // brakes: hot pads fade. They act inside the same implicit solve, so the tire can only
        // pass on as much braking as the brake really holds; they stop the wheel but never spin
        // it backwards.
        let fade =
            (1.0 - p.brake_fade * (tire.brake_temp - p.brake_fade_temp).max(0.0) / 100.0).max(0.2);
        let brake_torque = brake_force * veh.brake_share[k] * abs_k * fade * radius;
        let effective = inertia_k + h * radius * stiffness;
        let free = tire.omega + h * (drive[k] - radius * fx_now) / effective;
        // the most spin the brake can take out of the wheel this step
        let grab = h * brake_torque / effective;
        let omega = if free.abs() <= grab {
            0.0
        } else {
            free - grab * free.signum()
        };
        // the brake turns the wheel's energy into heat; the airflow cools it
        let braking_power = brake_torque * (omega.abs() + tire.omega.abs()) * 0.5;
        tire.brake_temp += h
            * (braking_power - (6.0 + 3.0 * speed) * (tire.brake_temp - veh.env.ambient_temp))
            / BRAKE_HEAT_CAPACITY;
        tire.omega = omega;
        let slip_ratio = (omega * radius - vx) / rolling;
        let fx0 = limit * magic(slip_ratio, p.long_stiffness, p.long_shape, p.long_curvature);

        // cornering: magic formula on the slip angle, built up over the relaxation length, and
        // no more than it takes to stop the slide
        let slip = fast_atan2(vy, vx.abs().max(SLIP_SPEED_FLOOR));
        // softer (lower pressure) tires are a little stiffer in cornering; leaning wheels push
        // toward the side they lean (camber thrust)
        let stiffness_y = p.tire_stiffness * softness.powf(0.25);
        let target = -limit * magic(slip, stiffness_y, p.tire_shape, p.tire_curvature)
            + p.camber_stiffness * load * lean;
        let follow = if p.relaxation_length > 0.0 {
            (vx.abs().max(SLIP_SPEED_FLOOR) * h / p.relaxation_length).min(1.0)
        } else {
            1.0
        };
        tire.lateral += (target - tire.lateral) * follow;
        let stop_y = quarter * vy.abs() / h;
        let fy0 = tire.lateral.clamp(-stop_y, stop_y);

        // friction ellipse: drive/brake force uses up grip that cornering can't have
        let used = (fx0 * fx0 + fy0 * fy0).sqrt();
        let scale = if used > limit && used > 0.0 {
            limit / used
        } else {
            1.0
        };
        let (mut fx, fy) = (fx0 * scale, fy0 * scale);
        // rolling resistance (more on kerbs and grass), never pushing the car backwards
        let resist = (p.rolling_resistance * softness.sqrt() + tire.surface.drag()) * load;
        fx -= vx.signum() * resist.min(quarter * vx.abs() / h);

        // heat from sliding and flexing, cooled by the airflow (and water); sliding wears
        let slide_power = (fx0 * (omega * radius - vx)).abs() + (fy * vy).abs();
        // flexing (hysteresis) heats a tire about as much as its rolling resistance costs
        let heating = p.tire_heating * (0.55 * slide_power + resist * vx.abs());
        let cooling = (5.0 + 1.6 * speed) * (1.0 + 2.0 * wet) * (tire.temp - veh.env.ambient_temp);
        tire.temp += h * (heating - cooling) / TIRE_HEAT_CAPACITY;
        tire.wear = (tire.wear + h * p.tire_wear * slide_power / WEAR_ENERGY).min(1.0);
        tire.load = load;
        tire.usage = (fx * fx + fy * fy).sqrt() / limit.max(1e-3);
        tire.slip = slip;
        tire.slip_ratio = slip_ratio;
        // ABS: ease off a wheel as it slips past the target, build the pressure back up once it
        // rolls again, holding it near its best braking slip
        if p.abs {
            ch.abs[k] = if slip_ratio < -ABS_SLIP && vx.abs() > 2.0 {
                (abs_k * 0.85).max(0.1)
            } else {
                (abs_k + 0.03).min(1.0)
            };
        }

        // back to the body frame
        let (bx, by) = (fx * c - fy * s, fx * s + fy * c);
        fx_body += bx;
        fy_body += by;
        yaw_moment += x * by - y * bx;
    }

    // traction control: trim engine torque while a driven wheel spins, restore it after
    if p.traction_control {
        let spin = (0..4)
            .filter(|&k| veh.drive_share[k] > 0.0)
            .map(|k| ch.tires[k].slip_ratio)
            .fold(0.0f32, f32::max);
        ch.tc = if spin > TC_SLIP {
            (ch.tc * 0.8).max(0.05)
        } else {
            (ch.tc + 0.04).min(1.0)
        };
    } else {
        ch.tc = 1.0;
    }

    // --- aerodynamic drag, against the airflow ---
    let drag = 0.5 * AIR_DENSITY * p.cd_a * air.length();
    fx_body -= drag * air_u;
    fy_body -= drag * air_w;

    // --- body roll and pitch on the springs, bars and dampers ---
    let (ax, ay) = (fx_body / mass, fy_body / mass);
    ch.ax = ax;
    ch.ay = ay;
    let arm = (p.cg_height - p.roll_center_height).max(0.01);
    let sway = |angle: &mut f32, rate: &mut f32, moment: f32, k: f32, c: f32, i: f32| {
        if (k / i).sqrt() * h > 1.0 {
            // stiffer than the step can follow: just sit at the balance point
            *angle = moment / k;
            *rate = 0.0;
        } else {
            *rate += h * (moment - k * *angle - c * *rate) / i;
            *angle += h * *rate;
        }
    };
    sway(
        &mut ch.roll,
        &mut ch.roll_rate,
        mass * ay * arm,
        veh.roll_stiffness,
        veh.roll_damping,
        veh.roll_inertia,
    );
    sway(
        &mut ch.pitch,
        &mut ch.pitch_rate,
        -mass * ax * p.cg_height,
        veh.pitch_stiffness,
        veh.pitch_damping,
        veh.pitch_inertia,
    );

    // --- integrate (semi-implicit Euler), with gravity down slopes and banking ---
    let gravity =
        ground.along * (-GRAVITY * slope.sin()) + track_left * (GRAVITY * ground.bank.sin());
    let accel = (fwd * ax + left * ay + gravity) * (1.0 / METERS_PER_UNIT);
    body.vel += accel * h;
    body.yaw_rate += yaw_moment / inertia * h;
    body.heading = wrap_angle(body.heading + body.yaw_rate * h);
    body.pos += body.vel * h;
}

/// The car's four corners as offsets from its centre, in world units.
fn corners(heading: f32, length: f32, width: f32) -> [Vec2; 4] {
    let fwd = Vec2::from_angle(heading);
    let (f, l) = (fwd * (length * 0.5), fwd.perp() * (width * 0.5));
    [f + l, f - l, -f + l, -f - l]
}

/// How far `point` is past `half` from the centerline, and the outward direction, if it is.
fn past_edge(track: &Track, point: Vec2, idx: usize, half: f32) -> Option<(f32, Vec2)> {
    let i = track.nearest_local(point, idx, 4);
    let off = point - track.closest_on_centerline(point, i);
    let dist = off.length();
    let depth = dist - half;
    (depth > 0.0 && dist > 1e-6).then(|| (depth, off * (1.0 / dist)))
}

/// True if any corner of the car is more than `half` from the centerline.
pub fn off_road(
    track: &Track,
    body: &Body,
    idx: usize,
    length: f32,
    width: f32,
    half: f32,
) -> bool {
    corners(body.heading, length, width)
        .iter()
        .any(|&r| past_edge(track, body.pos + r, idx, half).is_some())
}

/// Extra push past the edge when resolving a wall contact, so rounding can't leave a corner a hair
/// inside the wall (world units).
const WALL_SLOP: f32 = 0.01;

/// Treat the road edges as solid walls. Corners of the car that went past an edge are pushed back,
/// and if the car was moving into the wall it bounces off with `restitution` while Coulomb
/// friction (`friction` times the bounce impulse) slows its slide along the wall.
///
/// Corners touching at the same time act as one contact at their depth-weighted middle, so a
/// square hit with the whole nose doesn't spin the car while a hit on one corner does (through
/// `gyration_sq`; pass `None` to keep the heading, as the arcade model has no spin). Returns
/// whether the car touched a wall.
#[allow(clippy::too_many_arguments)]
pub fn resolve_walls(
    body: &mut Body,
    track: &Track,
    idx: usize,
    length: f32,
    width: f32,
    restitution: f32,
    friction: f32,
    gyration_sq: Option<f32>,
) -> bool {
    let half = track.width * 0.5;
    // where and how deep the car is in the wall: weighted middle of the touching corners
    let contact = |body: &Body| {
        let (mut at, mut normal, mut weight, mut deepest) = (Vec2::ZERO, Vec2::ZERO, 0.0, 0.0f32);
        for r in corners(body.heading, length, width) {
            if let Some((depth, n)) = past_edge(track, body.pos + r, idx, half) {
                at += r * depth;
                normal += n * depth;
                weight += depth;
                deepest = deepest.max(depth);
            }
        }
        (weight > 0.0).then(|| (at * (1.0 / weight), normal.normalized(), deepest))
    };
    let Some((r, n, depth)) = contact(body) else {
        return false;
    };

    // bounce and scrape, at the contact point
    let vc = body.vel + r.perp() * body.yaw_rate;
    let vn = vc.dot(n);
    if vn > 0.0 {
        // effective mass along a direction, relative to the car's mass: 1 + (r x d)^2 / k^2
        let reach = |d: Vec2| 1.0 + gyration_sq.map_or(0.0, |g| r.cross(d).powi(2) / g);
        let jn = (1.0 + restitution) * vn / reach(n);
        let mut impulse = n * -jn;
        let slide = vc - n * vn;
        let vt = slide.length();
        if vt > 1e-6 {
            let t = slide * (1.0 / vt);
            // friction can at most stop the slide, never reverse it
            impulse -= t * (friction * jn).min(vt / reach(t));
        }
        body.vel += impulse;
        if let Some(g) = gyration_sq {
            body.yaw_rate += r.cross(impulse) / g;
        }
    }

    // push the car out; a corner on another stretch of wall may need a second look
    body.pos -= n * (depth + WALL_SLOP);
    for _ in 0..2 {
        match contact(body) {
            Some((_, n, depth)) => body.pos -= n * (depth + WALL_SLOP),
            None => break,
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Preset;

    const DT: f32 = 1.0 / 60.0;

    fn run_with(cfg: &Config, b: &mut Body, c: &mut Chassis, steer: f32, thr: f32, secs: f32) {
        let veh = Vehicle::new(cfg);
        for _ in 0..(secs * 60.0) as usize {
            step_realistic(
                b,
                c,
                steer,
                thr.max(0.0),
                (-thr).max(0.0),
                &veh,
                &Ground::FLAT,
                DT,
            );
        }
    }

    fn run(b: &mut Body, c: &mut Chassis, steer: f32, thr: f32, secs: f32) {
        run_with(&Config::default(), b, c, steer, thr, secs);
    }

    fn speed_ms(b: &Body) -> f32 {
        b.vel.length() * METERS_PER_UNIT
    }

    /// A car already rolling at `v` m/s, wheels turning with the road.
    fn rolling_at(cfg: &Config, v: f32) -> (Body, Chassis) {
        let mut b = Body::default();
        let mut c = Chassis::default();
        b.vel = v2(v / METERS_PER_UNIT, 0.0);
        c.start(&cfg.car.real);
        let spin = v / cfg.car.real.tire_radius;
        c.tires.iter_mut().for_each(|t| t.omega = spin);
        (b, c)
    }

    #[test]
    fn accelerates_like_a_gt3_car_and_tops_out_where_power_meets_drag() {
        let (mut b, mut c) = (Body::default(), Chassis::default());
        run(&mut b, &mut c, 0.0, 1.0, 4.0);
        let after = speed_ms(&b) * 3.6;
        assert!(
            after > 100.0,
            "0-100 km/h in about 3.5 s, at {after:.0} km/h after 4 s"
        );
        assert!(
            c.gear >= 1,
            "it shifted up on the way, in gear {}",
            c.gear + 1
        );
        run(&mut b, &mut c, 0.0, 1.0, 90.0);
        let top = Config::default().car.real.top_speed();
        assert!(
            (speed_ms(&b) - top).abs() < 3.0,
            "{} vs {top}",
            speed_ms(&b)
        );
        assert!(
            b.heading.abs() < 1e-3 && b.yaw_rate.abs() < 1e-3,
            "straight stays straight"
        );
        assert!(c.fuel < Config::default().car.real.fuel, "burned fuel");
    }

    #[test]
    fn launching_too_hard_spins_the_driven_wheels() {
        let (mut b, mut c) = (Body::default(), Chassis::default());
        run(&mut b, &mut c, 0.0, 1.0, 0.3);
        let (front, rear) = (c.tires[0].slip_ratio, c.tires[2].slip_ratio);
        assert!(
            rear > 0.05,
            "rear-wheel drive: the rears slip under power ({rear})"
        );
        assert!(front.abs() < 0.02, "the fronts just roll ({front})");
    }

    #[test]
    fn braking_is_limited_by_tire_grip_and_locked_wheels_slide() {
        let cfg = Config::default();
        let (mut b, mut c) = rolling_at(&cfg, 40.0);
        run(&mut b, &mut c, 0.0, -1.0, 1.0);
        let decel = 40.0 - speed_ms(&b);
        assert!(
            (10.0..19.0).contains(&decel),
            "decelerated {decel} m/s in 1 s"
        );
        run(&mut b, &mut c, 0.0, -1.0, 10.0);
        assert!(speed_ms(&b) < 0.05, "should stop, at {}", speed_ms(&b));
        assert!(
            b.vel.dot(Vec2::from_angle(b.heading)) >= -0.01,
            "never reverses"
        );
        // with far too much brake the wheels lock, unless ABS catches them
        let stop = |abs: bool| {
            let mut cfg = Config::default();
            cfg.car.real.max_brake_g = 6.0;
            cfg.car.real.abs = abs;
            let (mut b, mut c) = rolling_at(&cfg, 40.0);
            run_with(&cfg, &mut b, &mut c, 0.0, -1.0, 0.3);
            let locked = c.tires[0].slip_ratio;
            run_with(&cfg, &mut b, &mut c, 0.0, -1.0, 8.0);
            (locked, b.pos.x * METERS_PER_UNIT)
        };
        let ((locked, skid), (held, abs_stop)) = (stop(false), stop(true));
        assert!(locked < -0.5, "without ABS the fronts lock: {locked}");
        assert!(held > -0.4, "ABS keeps them turning: {held}");
        assert!(
            abs_stop < skid,
            "ABS stops shorter: {abs_stop:.1} m vs {skid:.1} m"
        );
    }

    #[test]
    fn cornering_grip_is_about_what_the_tires_and_downforce_allow() {
        let cfg = Config::default();
        let (mut b, mut c) = rolling_at(&cfg, 25.0);
        let veh = Vehicle::new(&cfg);
        for _ in 0..600 {
            let thr = if speed_ms(&b) < 25.0 { 0.3 } else { 0.0 };
            step_realistic(&mut b, &mut c, 0.15, thr, 0.0, &veh, &Ground::FLAT, DT);
        }
        let lateral_g = c.ay.abs() / GRAVITY;
        assert!(
            (0.5..2.0).contains(&lateral_g),
            "steady cornering at {lateral_g} g"
        );
        assert!(c.ay > 0.0, "steering left pulls toward +perp");
    }

    #[test]
    fn weight_moves_to_the_rear_when_accelerating_and_outside_when_cornering() {
        let (mut b, mut c) = (Body::default(), Chassis::default());
        run(&mut b, &mut c, 0.0, 1.0, 1.0);
        let t = c.tires;
        assert!(
            t[2].load + t[3].load > t[0].load + t[1].load,
            "rear loaded under power"
        );
        run(&mut b, &mut c, 0.3, 0.2, 1.5);
        let t = c.tires;
        assert!(
            t[1].load + t[3].load > t[0].load + t[2].load,
            "outside (right) tires loaded"
        );
    }

    #[test]
    fn hard_driving_heats_and_wears_the_tires_and_a_wet_track_has_less_grip() {
        let mut cfg = Config::default();
        (cfg.car.real.abs, cfg.car.real.traction_control) = (false, false);
        let (mut b, mut c) = rolling_at(&cfg, 30.0);
        let start = c.tires[2].temp;
        for _ in 0..4 {
            run_with(&cfg, &mut b, &mut c, 0.6, 1.0, 1.0);
            run_with(&cfg, &mut b, &mut c, -0.6, -0.5, 1.0);
        }
        assert!(
            c.tires[2].temp > start + 3.0,
            "{} -> {}",
            start,
            c.tires[2].temp
        );
        assert!(c.tires.iter().all(|t| t.wear > 0.0));
        // stopping distance from 30 m/s grows on a wet track
        let stop = |wetness: f32| {
            let mut cfg = Config::default();
            cfg.env.wetness = wetness;
            let (mut b, mut c) = rolling_at(&cfg, 30.0);
            run_with(&cfg, &mut b, &mut c, 0.0, -1.0, 8.0);
            b.pos.x * METERS_PER_UNIT
        };
        let (dry, wet) = (stop(0.0), stop(1.0));
        assert!(wet > dry * 1.3, "dry {dry:.1} m, wet {wet:.1} m");
    }

    #[test]
    fn traction_control_tames_wheelspin() {
        let spin = |tc: bool| {
            let mut cfg = Config::default();
            cfg.car.real.traction_control = tc;
            cfg.car.real.peak_torque = 1000.0; // far more than the rear tires can take
            let (mut b, mut c) = (Body::default(), Chassis::default());
            run_with(&cfg, &mut b, &mut c, 0.0, 1.0, 0.6);
            (c.tires[2].slip_ratio, speed_ms(&b))
        };
        let ((wild, slow), (tame, fast)) = (spin(false), spin(true));
        assert!(tame < wild, "slip {tame} with TC vs {wild} without");
        assert!(
            fast >= slow - 0.2,
            "and it doesn't launch worse: {fast} vs {slow}"
        );
    }

    #[test]
    fn hard_braking_heats_the_brakes_and_hot_brakes_fade() {
        let cfg = Config::default();
        let (mut b, mut c) = rolling_at(&cfg, 60.0);
        let cold = c.tires[0].brake_temp;
        run(&mut b, &mut c, 0.0, -1.0, 3.0);
        assert!(
            c.tires[0].brake_temp > cold + 100.0,
            "{cold} -> {}",
            c.tires[0].brake_temp
        );
        // the same stop with glowing brakes takes longer
        let stop = |temp: f32| {
            let (mut b, mut c) = rolling_at(&cfg, 40.0);
            c.tires.iter_mut().for_each(|t| t.brake_temp = temp);
            let mut cfg = cfg.clone();
            cfg.car.real.abs = false;
            run_with(&cfg, &mut b, &mut c, 0.0, -0.6, 6.0);
            b.pos.x
        };
        assert!(stop(1100.0) > stop(300.0) * 1.1);
    }

    #[test]
    fn cornering_force_builds_up_over_the_relaxation_length() {
        // a sudden steering input: right after it, a relaxing tire has built up less force
        let first_step = |length: f32| {
            let mut cfg = Config::default();
            cfg.car.real.relaxation_length = length;
            let (mut b, mut c) = rolling_at(&cfg, 15.0);
            let veh = Vehicle::new(&cfg);
            step_realistic(&mut b, &mut c, 0.3, 0.0, 0.0, &veh, &Ground::FLAT, DT);
            c.tires[0].lateral.abs()
        };
        let (relaxed, instant) = (first_step(1.0), first_step(0.0));
        assert!(relaxed < instant * 0.9, "{relaxed} vs {instant}");
    }

    #[test]
    fn a_headwind_lowers_the_top_speed() {
        let top = |wind: f32| {
            let mut cfg = Config::default();
            cfg.env.wind_speed = wind;
            cfg.env.wind_dir_deg = 180.0; // blowing toward -x, into the car's face
            let (mut b, mut c) = (Body::default(), Chassis::default());
            run_with(&cfg, &mut b, &mut c, 0.0, 1.0, 60.0);
            speed_ms(&b)
        };
        assert!(top(15.0) < top(0.0) - 5.0);
    }

    #[test]
    fn differentials_behave() {
        // one driven wheel on grass: a locked diff keeps both wheels together, an open one doesn't
        let gap = |diff: Differential| {
            let mut cfg = Config::default();
            cfg.car.real.differential = diff;
            let (mut b, mut c) = (Body::default(), Chassis::default());
            c.start(&cfg.car.real);
            c.tires[2].surface = Surface::Grass;
            run_with(&cfg, &mut b, &mut c, 0.0, 1.0, 0.5);
            (c.tires[2].omega - c.tires[3].omega).abs()
        };
        let (open, lsd, locked) = (
            gap(Differential::Open),
            gap(Differential::Limited),
            gap(Differential::Locked),
        );
        assert!(
            open > lsd && lsd >= locked,
            "open {open}, lsd {lsd}, locked {locked}"
        );
        assert!(locked < 0.5);
    }

    #[test]
    fn nothing_blows_up_under_abuse() {
        let (mut b, mut c) = (Body::default(), Chassis::default());
        for (steer, thr) in [
            (1.0, 1.0),
            (-1.0, -1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (0.0, 0.0),
        ] {
            run(&mut b, &mut c, steer, thr, 3.0);
            assert!(b.vel.length().is_finite() && b.yaw_rate.is_finite() && b.pos.x.is_finite());
            assert!(b.yaw_rate.abs() < 30.0, "spinning at {} rad/s", b.yaw_rate);
            assert!(
                c.tires
                    .iter()
                    .all(|t| t.omega.is_finite() && t.temp.is_finite())
            );
        }
        // standing still with full lock and no throttle stays still
        let (mut b, mut c) = (Body::default(), Chassis::default());
        run(&mut b, &mut c, 1.0, 0.0, 2.0);
        assert!(b.vel.length() < 1e-3 && b.yaw_rate.abs() < 1e-3);
    }

    fn oval() -> Track {
        Track::build("o", Preset::Oval.control_points(), 96.0).unwrap()
    }

    #[test]
    fn a_car_driven_into_a_wall_bounces_back_onto_the_road() {
        let t = oval();
        let side = t.dir[0].perp();
        let mut b = Body {
            pos: t.center[0] + side * 44.0, // corner already past the edge
            heading: side.angle(),
            vel: side * 200.0,
            yaw_rate: 0.0,
        };
        let half = t.width * 0.5;
        assert!(off_road(&t, &b, 0, 26.0, 13.0, half));
        let g = Some(gyration_sq(26.0, 13.0));
        let touched = resolve_walls(&mut b, &t, 0, 26.0, 13.0, 0.5, 0.5, g);
        assert!(touched && !off_road(&t, &b, 0, 26.0, 13.0, half));
        let back = b.vel.dot(side);
        assert!(
            (-110.0..-90.0).contains(&back),
            "half the speed comes back, got {back}"
        );
        assert!(
            b.yaw_rate.abs() < 0.5,
            "a square hit doesn't spin the car: {}",
            b.yaw_rate
        );
    }

    #[test]
    fn scraping_along_a_wall_costs_speed_through_friction() {
        let t = oval();
        let (along, side) = (t.dir[0], t.dir[0].perp());
        let scrape = |friction: f32| {
            let mut b = Body {
                pos: t.center[0] + side * 42.0,
                heading: along.angle() + 0.3, // nose turned into the wall
                vel: along * 300.0 + side * 60.0,
                yaw_rate: 0.0,
            };
            let g = Some(gyration_sq(26.0, 13.0));
            resolve_walls(&mut b, &t, 0, 26.0, 13.0, 0.0, friction, g);
            b
        };
        let smooth = scrape(0.0);
        let rough = scrape(1.0);
        assert!(
            smooth.vel.dot(along) > rough.vel.dot(along) + 5.0,
            "friction slows the slide"
        );
        assert!(
            rough.vel.dot(along) > 250.0,
            "but a glancing scrape keeps most of the speed"
        );
        assert!(
            rough.yaw_rate.abs() > 0.1,
            "a hit on one corner spins the car"
        );
    }

    #[test]
    fn fast_sin_is_close_enough() {
        let worst = (0..=4000)
            .map(|i| {
                let x = -4.7 + 9.4 * i as f32 / 4000.0;
                (fast_sin(x) - x.sin()).abs()
            })
            .fold(0.0, f32::max);
        assert!(worst < 2e-4, "worst {worst}");
    }

    /// Peak sideways g a car manages in a steady circle at `v` m/s with steering `steer`.
    fn cornering_g(cfg: &Config, v: f32, steer: f32) -> f32 {
        let (mut b, mut c) = rolling_at(cfg, v);
        let veh = Vehicle::new(cfg);
        let mut best = 0.0f32;
        for _ in 0..240 {
            let thr = if speed_ms(&b) < v { 0.5 } else { 0.0 };
            step_realistic(&mut b, &mut c, steer, thr, 0.0, &veh, &Ground::FLAT, DT);
            best = best.max(c.ay.abs());
        }
        best / GRAVITY
    }

    #[test]
    fn the_body_rolls_about_its_roll_gradient() {
        let cfg = Config::default();
        let (mut b, mut c) = rolling_at(&cfg, 20.0);
        let veh = Vehicle::new(&cfg);
        for _ in 0..240 {
            let thr = if speed_ms(&b) < 20.0 { 0.4 } else { 0.0 };
            step_realistic(&mut b, &mut c, 0.12, thr, 0.0, &veh, &Ground::FLAT, DT);
        }
        let per_g = c.roll.to_degrees() / (c.ay / GRAVITY);
        let want = cfg.car.real.roll_gradient;
        assert!(
            (per_g - want).abs() < want * 0.25,
            "{per_g:.2} deg/g, set {want}"
        );
        assert!(c.roll > 0.0, "turning left leans the body right");
    }

    #[test]
    fn a_tall_soft_car_lifts_its_inside_wheels() {
        let mut cfg = Config::default();
        cfg.car.real.cg_height = 1.2;
        cfg.car.real.roll_gradient = 6.0;
        let (mut b, mut c) = rolling_at(&cfg, 18.0);
        run_with(&cfg, &mut b, &mut c, 0.5, 0.3, 1.0);
        let inside = c.tires[0].load.min(c.tires[2].load);
        assert!(inside < 200.0, "inside tire still carries {inside} N");
    }

    #[test]
    fn negative_camber_grips_better_than_positive() {
        let with = |camber: f32| {
            let mut cfg = Config::default();
            cfg.car.real.camber_front = camber;
            cfg.car.real.camber_rear = camber;
            cornering_g(&cfg, 20.0, 0.4)
        };
        let (negative, positive) = (with(-3.0), with(3.0));
        assert!(negative > positive, "{negative} g vs {positive} g");
    }

    #[test]
    fn pressure_rises_with_heat_and_the_wrong_pressure_costs_grip() {
        let cfg = Config::default();
        let (mut b, mut c) = rolling_at(&cfg, 20.0);
        run(&mut b, &mut c, 0.0, 0.5, 0.2);
        let t = c.tires[0];
        let want = cfg.car.real.tire_pressure * (t.temp + 273.15) / (cfg.env.ambient_temp + 273.15);
        assert!((t.pressure - want).abs() < 0.5);
        assert!(
            t.pressure > cfg.car.real.tire_pressure,
            "warm tires run above the cold pressure"
        );
        let mut pumped = cfg.clone();
        pumped.car.real.tire_pressure = 320.0;
        assert!(cornering_g(&cfg, 20.0, 0.4) > cornering_g(&pumped, 20.0, 0.4));
    }

    #[test]
    fn hills_slow_climbs_crests_unload_and_banking_pulls_inward() {
        let cfg = Config::default();
        let veh = Vehicle::new(&cfg);
        let drive = |ground: Ground, secs: f32| {
            let (mut b, mut c) = rolling_at(&cfg, 30.0);
            for _ in 0..(secs * 60.0) as usize {
                step_realistic(&mut b, &mut c, 0.0, 1.0, 0.0, &veh, &ground, DT);
            }
            (b, c)
        };
        let flat = drive(Ground::FLAT, 3.0).0;
        let climb = drive(
            Ground {
                grade: 0.12,
                ..Ground::FLAT
            },
            3.0,
        )
        .0;
        assert!(
            speed_ms(&climb) < speed_ms(&flat) - 2.0,
            "a 12% climb costs speed"
        );
        let load = |c: &Chassis| c.tires.iter().map(|t| t.load).sum::<f32>();
        let crest = drive(
            Ground {
                vertical_curve: -0.004,
                ..Ground::FLAT
            },
            0.2,
        )
        .1;
        let level = drive(Ground::FLAT, 0.2).1;
        assert!(
            load(&crest) < load(&level) * 0.9,
            "a crest lightens the car"
        );
        // on a road banked toward +perp, a car going straight drifts toward +perp
        let banked = drive(
            Ground {
                bank: 0.2,
                ..Ground::FLAT
            },
            1.0,
        )
        .0;
        assert!(banked.vel.y > 0.5, "drift {}", banked.vel.y);
    }

    #[test]
    fn braking_dives_the_nose_and_pulls_the_aero_balance_forward() {
        let front_share = |shift: f32| {
            let mut cfg = Config::default();
            cfg.car.real.aero_pitch_shift = shift;
            let (mut b, mut c) = rolling_at(&cfg, 60.0);
            run_with(&cfg, &mut b, &mut c, 0.0, -1.0, 0.4);
            assert!(c.pitch > 0.0, "braking pitches the nose down");
            (c.tires[0].load + c.tires[1].load) / c.tires.iter().map(|t| t.load).sum::<f32>()
        };
        assert!(front_share(0.1) > front_share(0.0));
    }

    #[test]
    fn ackermann_turns_the_inside_wheel_tighter() {
        let cfg = Config::default();
        let veh = Vehicle::new(&cfg);
        let (l, r) = veh.steer_angles(0.5);
        assert!(l > r && r > 0.0, "turning left: left {l}, right {r}");
        let (l, r) = veh.steer_angles(-0.5);
        assert!(r < l && l < 0.0, "turning right: right {r} is the inside");
    }
}
