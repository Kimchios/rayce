//! Ready-made cars for the realistic model. The numbers are in the right range for each kind of
//! car (masses, torque curves, gearing, tire grip, aero), not copies of any one model.

use crate::config::{Differential, Drive, RealCarCfg};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarPreset {
    Gt3,
    Formula,
    HotHatch,
    Drift,
    Rally,
    Kart,
    Muscle,
}

/// A preset car: its settings and its body size in world units.
pub struct PresetCar {
    pub real: RealCarCfg,
    pub length: f32,
    pub width: f32,
}

impl CarPreset {
    pub const ALL: [CarPreset; 7] = [
        CarPreset::Gt3,
        CarPreset::Formula,
        CarPreset::HotHatch,
        CarPreset::Drift,
        CarPreset::Rally,
        CarPreset::Kart,
        CarPreset::Muscle,
    ];

    pub fn label(self) -> &'static str {
        match self {
            CarPreset::Gt3 => "GT3 race car",
            CarPreset::Formula => "Formula (open wheeler)",
            CarPreset::HotHatch => "Hot hatch (FWD road car)",
            CarPreset::Drift => "Drift car",
            CarPreset::Rally => "Rally car (AWD)",
            CarPreset::Kart => "Racing kart",
            CarPreset::Muscle => "Muscle car",
        }
    }

    /// Short name for the command line.
    pub fn key(self) -> &'static str {
        match self {
            CarPreset::Gt3 => "gt3",
            CarPreset::Formula => "formula",
            CarPreset::HotHatch => "hothatch",
            CarPreset::Drift => "drift",
            CarPreset::Rally => "rally",
            CarPreset::Kart => "kart",
            CarPreset::Muscle => "muscle",
        }
    }

    pub fn build(self) -> PresetCar {
        let base = RealCarCfg::default();
        let (real, length, width) = match self {
            CarPreset::Gt3 => (base, 26.0, 13.0),
            CarPreset::Formula => (
                RealCarCfg {
                    mass: 798.0,
                    fuel: 30.0,
                    fuel_use: 230.0,
                    idle_rpm: 4000.0,
                    peak_torque: 560.0,
                    peak_torque_rpm: 10_500.0,
                    redline_rpm: 15_000.0,
                    torque_at_idle: 0.45,
                    torque_at_redline: 0.82,
                    engine_braking: 90.0,
                    engine_inertia: 0.08,
                    gears: vec![3.0, 2.4, 1.95, 1.65, 1.42, 1.25, 1.12, 1.0],
                    final_drive: 4.6,
                    shift_rpm: 14_500.0,
                    shift_time: 0.02,
                    differential: Differential::Limited,
                    lsd_preload: 40.0,
                    lsd_ramp: 0.3,
                    max_brake_g: 5.0,
                    abs: false,
                    traction_control: false,
                    brake_front: 0.57,
                    tire_radius: 0.33,
                    wheel_inertia: 0.8,
                    tire_grip: 1.75,
                    load_sensitivity: 0.18,
                    tire_start_temp: 95.0,
                    tire_optimal_temp: 100.0,
                    tire_temp_window: 30.0,
                    cd_a: 1.3,
                    cl_a: 4.5,
                    aero_front: 0.42,
                    max_steer_deg: 20.0,
                    ackermann: 0.2,
                    weight_front: 0.45,
                    cg_height: 0.28,
                    roll_gradient: 0.5,
                    pitch_gradient: 0.25,
                    roll_center_height: 0.04,
                    camber_front: -3.0,
                    camber_rear: -1.5,
                    tire_pressure: 150.0,
                    tire_pressure_optimal: 175.0,
                    suspension_damping: 0.9,
                    ..base
                },
                32.0,
                11.5,
            ),
            CarPreset::HotHatch => (
                RealCarCfg {
                    mass: 1300.0,
                    idle_rpm: 900.0,
                    peak_torque: 400.0,
                    peak_torque_rpm: 3000.0,
                    redline_rpm: 6800.0,
                    torque_at_idle: 0.55,
                    torque_at_redline: 0.7,
                    engine_braking: 50.0,
                    gears: vec![3.45, 2.0, 1.4, 1.1, 0.9, 0.75],
                    final_drive: 3.9,
                    shift_rpm: 6500.0,
                    shift_time: 0.25,
                    drive: Drive::Front,
                    differential: Differential::Open,
                    max_brake_g: 1.1,
                    brake_front: 0.7,
                    tire_radius: 0.32,
                    tire_grip: 1.05,
                    tire_start_temp: 30.0,
                    tire_optimal_temp: 60.0,
                    tire_temp_window: 50.0,
                    cd_a: 0.7,
                    cl_a: 0.05,
                    aero_front: 0.5,
                    max_steer_deg: 33.0,
                    weight_front: 0.62,
                    cg_height: 0.55,
                    roll_gradient: 3.5,
                    pitch_gradient: 1.6,
                    roll_center_height: 0.1,
                    camber_front: -1.0,
                    camber_rear: -1.2,
                    camber_optimal: -0.5,
                    tire_pressure: 230.0,
                    tire_pressure_optimal: 250.0,
                    pressure_sensitivity: 0.8,
                    suspension_damping: 0.5,
                    ..base
                },
                24.0,
                10.5,
            ),
            CarPreset::Drift => (
                RealCarCfg {
                    mass: 1250.0,
                    idle_rpm: 900.0,
                    peak_torque: 450.0,
                    peak_torque_rpm: 4500.0,
                    redline_rpm: 7500.0,
                    torque_at_idle: 0.5,
                    torque_at_redline: 0.75,
                    gears: vec![3.3, 1.9, 1.3, 1.0, 0.8, 0.65],
                    final_drive: 4.1,
                    shift_rpm: 7200.0,
                    shift_time: 0.15,
                    differential: Differential::Locked,
                    max_brake_g: 1.1,
                    abs: false,
                    traction_control: false,
                    tire_grip: 1.0,
                    load_sensitivity: 0.1,
                    tire_start_temp: 40.0,
                    tire_optimal_temp: 70.0,
                    tire_temp_window: 50.0,
                    cd_a: 0.7,
                    cl_a: 0.1,
                    max_steer_deg: 50.0,
                    ackermann: 0.0,
                    weight_front: 0.52,
                    cg_height: 0.5,
                    roll_gradient: 2.0,
                    pitch_gradient: 1.0,
                    camber_front: -4.0,
                    camber_rear: -1.0,
                    tire_pressure: 200.0,
                    tire_pressure_optimal: 230.0,
                    suspension_damping: 0.6,
                    ..base
                },
                25.0,
                10.5,
            ),
            CarPreset::Rally => (
                RealCarCfg {
                    mass: 1350.0,
                    idle_rpm: 1000.0,
                    peak_torque: 450.0,
                    peak_torque_rpm: 4000.0,
                    redline_rpm: 7000.0,
                    torque_at_idle: 0.55,
                    torque_at_redline: 0.75,
                    gears: vec![3.0, 2.1, 1.6, 1.3, 1.1, 0.95],
                    final_drive: 4.4,
                    shift_rpm: 6800.0,
                    shift_time: 0.08,
                    drive: Drive::All,
                    awd_front: 0.45,
                    differential: Differential::Limited,
                    lsd_preload: 150.0,
                    lsd_ramp: 0.5,
                    max_brake_g: 1.3,
                    abs: false,
                    traction_control: false,
                    brake_front: 0.6,
                    tire_grip: 1.15,
                    tire_start_temp: 50.0,
                    tire_optimal_temp: 75.0,
                    tire_temp_window: 50.0,
                    cd_a: 0.8,
                    cl_a: 0.3,
                    max_steer_deg: 32.0,
                    weight_front: 0.55,
                    cg_height: 0.5,
                    roll_gradient: 3.0,
                    pitch_gradient: 1.5,
                    roll_center_height: 0.12,
                    camber_front: -1.5,
                    camber_rear: -1.0,
                    tire_pressure: 190.0,
                    tire_pressure_optimal: 215.0,
                    suspension_damping: 0.5,
                    ..base
                },
                24.0,
                10.8,
            ),
            CarPreset::Kart => (
                RealCarCfg {
                    // kart plus driver
                    mass: 165.0,
                    fuel: 5.0,
                    fuel_use: 350.0,
                    idle_rpm: 3000.0,
                    peak_torque: 25.0,
                    peak_torque_rpm: 11_000.0,
                    redline_rpm: 15_000.0,
                    torque_at_idle: 0.4,
                    torque_at_redline: 0.85,
                    engine_braking: 3.0,
                    engine_inertia: 0.01,
                    // direct drive: one fixed sprocket ratio
                    gears: vec![1.0],
                    final_drive: 7.0,
                    shift_rpm: 15_000.0,
                    shift_time: 0.0,
                    drivetrain_efficiency: 0.95,
                    // a solid rear axle, rear brakes only
                    differential: Differential::Locked,
                    max_brake_g: 1.4,
                    abs: false,
                    traction_control: false,
                    brake_front: 0.0,
                    tire_radius: 0.14,
                    wheel_inertia: 0.1,
                    tire_grip: 1.6,
                    load_sensitivity: 0.12,
                    tire_start_temp: 35.0,
                    tire_optimal_temp: 50.0,
                    tire_temp_window: 25.0,
                    cd_a: 0.6,
                    cl_a: 0.0,
                    rolling_resistance: 0.02,
                    max_steer_deg: 30.0,
                    ackermann: 1.0,
                    weight_front: 0.42,
                    cg_height: 0.25,
                    // no springs: the chassis flexes a little
                    roll_gradient: 0.4,
                    pitch_gradient: 0.3,
                    roll_center_height: 0.05,
                    camber_front: -0.5,
                    camber_rear: 0.0,
                    camber_optimal: 0.0,
                    camber_recovery: 0.0,
                    tire_pressure: 75.0,
                    tire_pressure_optimal: 90.0,
                    suspension_damping: 0.3,
                    ..base
                },
                10.5,
                7.5,
            ),
            CarPreset::Muscle => (
                RealCarCfg {
                    mass: 1700.0,
                    fuel: 50.0,
                    idle_rpm: 700.0,
                    peak_torque: 750.0,
                    peak_torque_rpm: 4400.0,
                    redline_rpm: 6500.0,
                    torque_at_idle: 0.65,
                    torque_at_redline: 0.75,
                    engine_braking: 80.0,
                    engine_inertia: 0.35,
                    gears: vec![2.66, 1.78, 1.3, 1.0, 0.74, 0.5],
                    final_drive: 3.73,
                    shift_rpm: 6200.0,
                    shift_time: 0.2,
                    lsd_preload: 50.0,
                    max_brake_g: 1.0,
                    abs: false,
                    brake_front: 0.65,
                    tire_grip: 1.0,
                    tire_start_temp: 30.0,
                    tire_optimal_temp: 60.0,
                    tire_temp_window: 50.0,
                    cd_a: 0.9,
                    cl_a: -0.1,
                    max_steer_deg: 30.0,
                    weight_front: 0.55,
                    cg_height: 0.55,
                    roll_gradient: 3.5,
                    pitch_gradient: 1.8,
                    roll_center_height: 0.15,
                    camber_front: -0.8,
                    camber_rear: 0.0,
                    camber_optimal: -0.5,
                    tire_pressure: 230.0,
                    tire_pressure_optimal: 250.0,
                    pressure_sensitivity: 0.8,
                    suspension_damping: 0.45,
                    ..base
                },
                27.0,
                11.0,
            ),
        };
        PresetCar {
            real,
            length,
            width,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::physics::{self, Body, Chassis, METERS_PER_UNIT, Vehicle};

    /// 0-100 km/h time and top speed (km/h) of a preset, on the flat.
    fn performance(p: CarPreset) -> (f32, f32) {
        let mut cfg = Config::default();
        let car = p.build();
        cfg.car.real = car.real;
        cfg.car.length = car.length;
        cfg.car.width = car.width;
        cfg.sanitize();
        let veh = Vehicle::new(&cfg);
        let (mut b, mut c) = (Body::default(), Chassis::default());
        let mut to_100 = f32::INFINITY;
        // a driver who feeds in the throttle to keep wheelspin near the tires' best slip, as
        // published acceleration figures are driven
        let mut gas = 1.0f32;
        for i in 0..60 * 120 {
            let spin = c.tires.iter().map(|t| t.slip_ratio).fold(0.0f32, f32::max);
            gas = if spin > 0.12 { gas - 0.25 } else { gas + 0.05 }.clamp(0.0, 1.0);
            physics::step_realistic(
                &mut b,
                &mut c,
                0.0,
                gas,
                0.0,
                &veh,
                &physics::Ground::FLAT,
                1.0 / 60.0,
            );
            if to_100.is_infinite() && b.vel.length() * METERS_PER_UNIT * 3.6 >= 100.0 {
                to_100 = i as f32 / 60.0;
            }
        }
        (to_100, b.vel.length() * METERS_PER_UNIT * 3.6)
    }

    #[test]
    fn presets_perform_like_their_kind_of_car() {
        for p in CarPreset::ALL {
            let (to_100, top) = performance(p);
            let (accel, speed) = match p {
                CarPreset::Formula => (1.5..3.5, 280.0..380.0),
                CarPreset::Gt3 => (2.5..4.5, 260.0..340.0),
                CarPreset::HotHatch => (5.0..9.0, 200.0..270.0),
                CarPreset::Drift => (3.5..7.0, 210.0..290.0),
                CarPreset::Rally => (3.0..6.0, 190.0..260.0),
                CarPreset::Kart => (3.0..9.0, 90.0..140.0),
                CarPreset::Muscle => (3.5..7.0, 230.0..300.0),
            };
            assert!(accel.contains(&to_100), "{p:?}: 0-100 in {to_100:.1} s");
            assert!(speed.contains(&top), "{p:?}: top speed {top:.0} km/h");
        }
    }
}
