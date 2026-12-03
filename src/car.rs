//! A single car: physics (arcade or realistic), ray sensors, a brain, and race bookkeeping.

use crate::brain::Brain;
use crate::config::{CarCfg, Config, PhysicsModel, Walls};
use crate::math::*;
use crate::physics::{self, Body, Chassis, GRAVITY, METERS_PER_UNIT, Surface, Vehicle};
use crate::sensors::Layout;
use crate::track::Track;

/// Fixed simulation timestep.
pub const DT: f32 = 1.0 / 60.0;
/// A trail point is recorded every this many steps.
pub const TRAIL_EVERY: u32 = 3;
/// Seconds between trail points (used to replay ghosts).
pub const TRAIL_DT: f32 = DT * TRAIL_EVERY as f32;
/// Progress units a car must gain to count as "still making progress".
const STALL_GAIN: f32 = 15.0;
/// A car that has not made its first `STALL_GAIN` of progress after this many seconds never got
/// going. It is stalled out early instead of blocking the grid for the whole stall timeout.
const START_GRACE: f32 = 1.5;

/// Times every lap a car completes, so lap records can update the moment a lap ends rather than
/// only when a whole race is finished.
#[derive(Clone, Debug, Default)]
pub struct LapTimer {
    pub done: u32,
    started: f32,
    pub last: Option<f32>,
    pub best: Option<f32>,
    /// The lap time, on the one step a lap was completed. Cleared on the next update.
    pub event: Option<f32>,
}

impl LapTimer {
    /// Time on the lap in progress.
    pub fn current(&self, age: f32) -> f32 {
        age - self.started
    }

    /// `furthest` is the furthest progress reached so far (it never goes down, so wobbling over the
    /// line can't count twice), `lap_length` the track length, `age` the car's time on the clock.
    pub fn update(&mut self, furthest: f32, lap_length: f32, age: f32) {
        self.event = None;
        let laps = (furthest.max(0.0) / lap_length) as u32;
        while self.done < laps {
            let t = age - self.started;
            self.started = age;
            self.last = Some(t);
            self.best = Some(self.best.map_or(t, |b| b.min(t)));
            self.event = Some(t);
            self.done += 1;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarState {
    Alive,
    Crashed,
    Finished,
    Stalled,
    TimedOut,
}

#[derive(Clone)]
pub struct Car {
    pub id: usize,
    pub brain: Brain,
    /// Activations per layer; `acts[0]` is the input vector. Kept for the network visualizer.
    pub acts: Vec<Vec<f32>>,
    pub state: CarState,

    pub pos: Vec2,
    pub heading: f32,
    pub vel: Vec2,
    /// Realistic model only (rad/s); the arcade model turns without inertia.
    pub yaw_rate: f32,
    /// Realistic model only: suspension and tire state.
    pub chassis: Chassis,
    /// Bounce walls: times the car hit a wall, and whether it is touching one now.
    pub wall_hits: u32,
    on_wall: bool,
    /// Where each tire's current skid mark started, while it is sliding.
    pub skid_from: [Option<Vec2>; 4],
    /// Smoothed steering [-1, 1], gas pedal and brake pedal [0, 1] actually applied.
    pub steer: f32,
    pub gas: f32,
    pub brake: f32,
    /// Forward and sideways speed (updated each step).
    pub v_fwd: f32,
    pub v_lat: f32,

    pub idx: usize,
    pub unwrapped: i64,
    pub progress: f32,
    pub best_progress: f32,
    pub age: f32,
    pub steps: u32,
    /// Time to finish the whole race (all laps), if it did.
    pub finish_time: Option<f32>,
    pub laps: LapTimer,
    gain_ref: f32,
    last_gain_age: f32,

    /// Normalized ray distances (1.0 = nothing within range).
    pub sensors: Vec<f32>,
    /// Where the car stood and faced when `sensors` were measured. The car moves on after
    /// sensing, so rays must be drawn from here to line up with what they hit.
    pub sense_pos: Vec2,
    pub sense_heading: f32,
    /// Scratch buffer for this step's ray directions, kept to avoid allocating every step.
    ray_dirs: Vec<Vec2>,
    pub trail: Vec<Vec2>,
}

impl Car {
    pub fn new(id: usize, brain: Brain, track: &Track, rays: usize) -> Car {
        let acts = brain.new_acts();
        Car {
            id,
            brain,
            acts,
            state: CarState::Alive,
            pos: track.start_pos(),
            heading: track.start_heading(),
            vel: Vec2::ZERO,
            yaw_rate: 0.0,
            chassis: Chassis::default(),
            wall_hits: 0,
            on_wall: false,
            skid_from: [None; 4],
            steer: 0.0,
            gas: 0.0,
            brake: 0.0,
            v_fwd: 0.0,
            v_lat: 0.0,
            idx: 0,
            unwrapped: 0,
            progress: 0.0,
            best_progress: 0.0,
            age: 0.0,
            steps: 0,
            finish_time: None,
            laps: LapTimer::default(),
            gain_ref: 0.0,
            last_gain_age: 0.0,
            sensors: vec![1.0; rays],
            sense_pos: track.start_pos(),
            sense_heading: track.start_heading(),
            ray_dirs: vec![Vec2::ZERO; rays],
            trail: Vec::new(),
        }
    }

    /// World-space unit directions of `n` rays spread evenly over `fov_deg`, left to right.
    /// One ray points straight ahead. Uses one rotation per ray instead of a sin/cos each.
    pub fn ray_dirs(heading: f32, n: usize, fov_deg: f32) -> impl Iterator<Item = Vec2> {
        let (first, step) = if n <= 1 {
            (heading, 0.0)
        } else {
            let fov = fov_deg.to_radians();
            (heading - fov * 0.5, fov / (n - 1) as f32)
        };
        let rot = Vec2::from_angle(step);
        std::iter::successors(Some(Vec2::from_angle(first)), move |d| Some(d.rotate(rot))).take(n)
    }

    pub fn speed(&self) -> f32 {
        self.vel.length()
    }

    pub fn is_alive(&self) -> bool {
        self.state == CarState::Alive
    }

    /// False until the first step: a freshly spawned car has no ray readings yet, only the
    /// "nothing in range" placeholder.
    pub fn has_sensed(&self) -> bool {
        self.steps > 0
    }

    /// Advance one fixed timestep: sense, think, drive, collide, score.
    #[cfg(test)]
    pub fn step(&mut self, track: &Track, cfg: &Config) {
        let veh = (cfg.car.physics == PhysicsModel::Realistic).then(|| Vehicle::new(cfg));
        let io = self.brain.io();
        self.step_with(track, cfg, veh.as_ref(), &io);
    }

    /// [`Car::step`] with the realistic model's [`Vehicle`] worked out once by the caller, so a
    /// whole population can share it. `io` says what the brain's inputs and outputs mean.
    pub fn step_with(&mut self, track: &Track, cfg: &Config, veh: Option<&Vehicle>, io: &Layout) {
        self.advance(track, cfg, veh, io, None);
    }

    /// Step with a human at the wheel: `controls` are steering [-1, 1], gas and brake [0, 1].
    pub fn step_manual(
        &mut self,
        track: &Track,
        cfg: &Config,
        veh: Option<&Vehicle>,
        controls: [f32; 3],
    ) {
        let io = Layout::legacy(self.sensors.len());
        self.advance(track, cfg, veh, &io, Some(controls));
    }

    fn advance(
        &mut self,
        track: &Track,
        cfg: &Config,
        veh: Option<&Vehicle>,
        io: &Layout,
        manual: Option<[f32; 3]>,
    ) {
        if self.state != CarState::Alive {
            return;
        }
        let cc = &cfg.car;
        let sc = &cfg.sensors;

        // --- sense ---
        let n = self.sensors.len();
        (self.sense_pos, self.sense_heading) = (self.pos, self.heading);
        for (slot, d) in self
            .ray_dirs
            .iter_mut()
            .zip(Self::ray_dirs(self.heading, n, sc.fov_deg))
        {
            *slot = d;
        }
        track.cast_fan(
            self.pos,
            self.heading,
            sc.fov_deg.to_radians(),
            &self.ray_dirs,
            sc.range,
            self.idx,
            &mut self.sensors,
        );
        let inv_range = 1.0 / sc.range;
        self.sensors.iter_mut().for_each(|s| *s *= inv_range);

        // --- think ---
        let fwd = Vec2::from_angle(self.heading);
        let right = fwd.perp();
        let v_f = self.vel.dot(fwd);
        let v_l = self.vel.dot(right);
        self.v_fwd = v_f;
        self.v_lat = v_l;
        let (steer_cmd, gas_cmd, brake_cmd) = match manual {
            Some([steer, gas, brake]) => (steer, gas, brake),
            None => {
                let scale = veh.map_or(cc.max_speed, |v| v.speed_scale);
                self.fill_inputs(io, cfg, track, scale);
                self.brain.forward(&mut self.acts);
                let out = self.acts.last().expect("brain has an output layer");
                if io.separate_brake {
                    (out[0], out[1].max(0.0), out[2].max(0.0))
                } else {
                    (out[0], out[1].max(0.0), (-out[1]).max(0.0))
                }
            }
        };

        // --- drive ---
        let k = (cc.response * DT).min(1.0);
        self.steer += (steer_cmd - self.steer) * k;
        self.gas += (gas_cmd - self.gas) * k;
        self.brake += (brake_cmd - self.brake) * k;

        let on_grass = cfg.race.walls == Walls::Runoff
            && track.centerline_distance(self.pos, self.idx) > track.width * 0.5;
        match (cc.physics, veh) {
            (PhysicsModel::Realistic, Some(veh)) => {
                let mut body = self.body();
                physics::step_realistic(
                    &mut body,
                    &mut self.chassis,
                    self.steer,
                    self.gas,
                    self.brake,
                    veh,
                    &track.ground(self.idx),
                    DT,
                );
                self.set_body(body);
            }
            _ => self.drive_arcade(cc, v_f, v_l, on_grass),
        }

        // --- locate on track / walls ---
        let new_idx = track.nearest_local(self.pos, self.idx, 5);
        let mut d = new_idx as i64 - self.idx as i64;
        let nn = track.n() as i64;
        if d > nn / 2 {
            d -= nn;
        } else if d < -nn / 2 {
            d += nn;
        }
        self.unwrapped += d;
        self.idx = new_idx;
        match cfg.race.walls {
            Walls::Bounce => self.bounce_off_walls(track, cfg),
            Walls::Runoff => {
                if let Some(veh) = veh {
                    let body = self.body();
                    physics::update_surfaces(&mut self.chassis, &body, veh, track, self.idx, true);
                }
            }
            _ => {}
        }
        self.progress = self.unwrapped as f32 * track.step + track.along_offset(self.pos, self.idx);
        self.best_progress = self.best_progress.max(self.progress);

        self.age += DT;
        self.steps += 1;
        self.laps.update(self.best_progress, track.length, self.age);
        if self.steps.is_multiple_of(TRAIL_EVERY) {
            self.trail.push(self.pos);
        }

        if cfg.race.walls != Walls::Bounce && self.hit_wall(track, cfg) {
            self.state = CarState::Crashed;
            return;
        }

        // --- finish / stall ---
        let goal = cfg.race.laps as f32 * track.length;
        if self.progress >= goal {
            self.state = CarState::Finished;
            self.finish_time = Some(self.age);
            return;
        }
        if self.progress > self.gain_ref + STALL_GAIN {
            self.gain_ref = self.progress;
            self.last_gain_age = self.age;
        }
        let stall = cfg.race.stagnation_time;
        let limit = if self.gain_ref == 0.0 {
            stall.min(START_GRACE)
        } else {
            stall
        };
        if stall > 0.0 && self.age - self.last_gain_age > limit {
            self.state = CarState::Stalled;
        }
    }

    pub fn body(&self) -> Body {
        Body {
            pos: self.pos,
            heading: self.heading,
            vel: self.vel,
            yaw_rate: self.yaw_rate,
        }
    }

    fn set_body(&mut self, b: Body) {
        (self.pos, self.heading, self.vel, self.yaw_rate) = (b.pos, b.heading, b.vel, b.yaw_rate);
    }

    /// Write the network's inputs for this step into `acts[0]`, in the order `io` lists them.
    /// Everything is scaled to roughly [-1, 1].
    fn fill_inputs(&mut self, io: &Layout, cfg: &Config, track: &Track, speed_scale: f32) {
        let (input, rest) = self
            .acts
            .split_first_mut()
            .expect("brain has an input layer");
        let outputs = rest.last().map(Vec::as_slice).unwrap_or(&[]);
        let n = self.sensors.len();
        input[..n].copy_from_slice(&self.sensors);
        let mut i = n;
        let mut put = |v: f32| {
            if let Some(slot) = input.get_mut(i) {
                *slot = v.clamp(-1.0, 1.0);
            }
            i += 1;
        };
        if io.speed {
            put(self.v_fwd / speed_scale);
        }
        if io.slip {
            put(self.v_lat / speed_scale * 4.0);
        }
        if io.yaw_rate {
            put(self.yaw_rate / 4.0);
        }
        if io.g_forces {
            put(self.chassis.ax / (2.0 * GRAVITY));
            put(self.chassis.ay / (2.0 * GRAVITY));
        }
        let spacing = (cfg.sensors.lookahead_spacing / track.step)
            .round()
            .max(1.0) as usize;
        for k in 1..=io.lookahead {
            let j = (self.idx + k * spacing) % track.n();
            put(wrap_angle(track.dir_angle[j] - self.heading) / std::f32::consts::PI);
        }
        if io.track_position {
            put(track.lateral_offset(self.pos, self.idx) / (track.width * 0.5));
            put(wrap_angle(track.dir_angle[self.idx] - self.heading) / std::f32::consts::PI);
        }
        if io.tire_grip {
            let t = &self.chassis.tires;
            put((t[0].usage + t[1].usage) * 0.5);
            put((t[2].usage + t[3].usage) * 0.5);
        }
        if io.drivetrain {
            let p = &cfg.car.real;
            put(self.chassis.rpm / p.redline_rpm);
            put(self.chassis.gear as f32 / (p.gears.len().max(2) - 1) as f32);
        }
        if io.contact {
            let grass = self
                .chassis
                .tires
                .iter()
                .filter(|t| t.surface == Surface::Grass);
            put(if self.on_wall || grass.count() > 0 {
                1.0
            } else {
                0.0
            });
        }
        // memory: what the brain wrote to its memory outputs last step
        let start = io.memory_start();
        for k in 0..io.memory {
            put(outputs.get(start + k).copied().unwrap_or(0.0));
        }
    }

    /// The arcade model: speed, a speed-dependent turn rate, and sideways grip. Grass slows the
    /// car and halves its grip.
    fn drive_arcade(&mut self, cc: &CarCfg, mut v_f: f32, mut v_l: f32, on_grass: bool) {
        let fwd = Vec2::from_angle(self.heading);
        let right = fwd.perp();
        let (v_f0, v_l0, heading0) = (v_f, v_l, self.heading);
        v_f += self.gas * cc.accel * DT;
        v_f = (v_f - self.brake * cc.brake * DT).max(0.0);
        // quadratic drag tuned so full throttle tops out at max_speed
        let drag = cc.accel / (cc.max_speed * cc.max_speed);
        v_f -= drag * v_f.abs() * v_f * DT;
        v_f = v_f.max(0.0);
        let grip = if on_grass {
            v_f *= (-1.5 * DT).exp();
            cc.grip * 0.5
        } else {
            cc.grip
        };
        v_l *= (-grip * DT).exp();

        let authority = (v_f / 40.0).clamp(0.0, 1.0) / (1.0 + 0.8 * (v_f / cc.max_speed).powi(2));
        self.heading = wrap_angle(self.heading + self.steer * cc.turn_rate * authority * DT);
        self.vel = fwd * v_f + right * v_l;
        self.pos += self.vel * DT;
        // what a driver would feel, for the sensors (no suspension in this model)
        self.yaw_rate = wrap_angle(self.heading - heading0) / DT;
        self.chassis.ax = (v_f - v_f0) / DT * METERS_PER_UNIT;
        self.chassis.ay = ((v_l - v_l0) / DT + v_f * self.yaw_rate) * METERS_PER_UNIT;
    }

    /// Whether the car hit something that ends the attempt: the road edge with crash walls, the
    /// barrier past the runoff otherwise. The arcade model uses a circle of 30% of the car length
    /// (as it always has), the realistic one the car's actual corners.
    fn hit_wall(&self, track: &Track, cfg: &Config) -> bool {
        let cc = &cfg.car;
        let mut half = track.width * 0.5;
        if cfg.race.walls == Walls::Runoff {
            half += cfg.race.runoff_width;
        }
        match cc.physics {
            PhysicsModel::Arcade => {
                track.centerline_distance(self.pos, self.idx) > half - cc.length * 0.3
            }
            PhysicsModel::Realistic => {
                physics::off_road(track, &self.body(), self.idx, cc.length, cc.width, half)
            }
        }
    }

    /// Bounce walls: push the car back onto the road, bounce and scrape it along the wall.
    fn bounce_off_walls(&mut self, track: &Track, cfg: &Config) {
        let cc = &cfg.car;
        let spin = (cc.physics == PhysicsModel::Realistic)
            .then(|| physics::gyration_sq(cc.length, cc.width));
        let mut body = self.body();
        let touched = physics::resolve_walls(
            &mut body,
            track,
            self.idx,
            cc.length,
            cc.width,
            cfg.race.wall_restitution,
            cfg.race.wall_friction,
            spin,
        );
        self.set_body(body);
        if touched && !self.on_wall {
            self.wall_hits += 1;
        }
        self.on_wall = touched;
    }

    pub fn fitness(&self, track: &Track, cfg: &Config) -> f32 {
        let goal = cfg.race.laps as f32 * track.length;
        let mut f = self.best_progress.clamp(0.0, goal);
        if let Some(t) = self.finish_time {
            let left = ((cfg.race.generation_time - t) / cfg.race.generation_time).clamp(0.0, 1.0);
            f += goal * (cfg.race.finish_bonus + cfg.race.speed_bonus * left);
        }
        f
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Preset;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    fn setup() -> (Track, Config) {
        let cfg = Config::default();
        let track = Track::build("t", Preset::Oval.control_points(), cfg.track.width).unwrap();
        (track, cfg)
    }

    #[test]
    fn full_throttle_straight_accelerates_to_cap() {
        let (track, cfg) = setup();
        let mut rng = StdRng::seed_from_u64(1);
        let mut brain = Brain::random(&cfg.layers(), &mut rng);
        brain.weights.iter_mut().for_each(|w| *w = 0.0);
        let mut car = Car::new(0, brain, &track, cfg.sensors.rays);
        // zero brain => outputs 0 => car should just sit still (until the start grace runs out)
        for _ in 0..60 {
            car.step(&track, &cfg);
        }
        assert!(car.speed() < 1.0);
        assert!(car.is_alive());
    }

    #[test]
    fn driving_straight_off_the_road_crashes() {
        let (track, cfg) = setup();
        let mut rng = StdRng::seed_from_u64(1);
        let mut brain = Brain::random(&cfg.layers(), &mut rng);
        brain.weights.iter_mut().for_each(|w| *w = 0.0);
        // force throttle output bias high, steering zero
        let last = brain.weights.len() - 1;
        brain.weights[last] = 3.0;
        let mut car = Car::new(0, brain, &track, cfg.sensors.rays);
        for _ in 0..60 * 20 {
            car.step(&track, &cfg);
            if !car.is_alive() {
                break;
            }
        }
        assert_eq!(car.state, CarState::Crashed);
    }

    #[test]
    fn progress_is_monotonic_when_moving_forward() {
        let (track, cfg) = setup();
        let mut rng = StdRng::seed_from_u64(1);
        let mut brain = Brain::random(&cfg.layers(), &mut rng);
        brain.weights.iter_mut().for_each(|w| *w = 0.0);
        let last = brain.weights.len() - 1;
        brain.weights[last] = 3.0;
        let mut car = Car::new(0, brain, &track, cfg.sensors.rays);
        let mut prev = 0.0;
        for _ in 0..60 {
            car.step(&track, &cfg);
            assert!(car.progress >= prev - 0.5);
            prev = car.progress;
        }
        assert!(car.progress > 10.0);
    }

    #[test]
    fn a_new_car_has_no_readings_until_its_first_step() {
        let (track, cfg) = setup();
        let mut rng = StdRng::seed_from_u64(1);
        let mut car = Car::new(0, Brain::random(&cfg.layers(), &mut rng), &track, 31);
        assert!(!car.has_sensed());
        car.step(&track, &cfg);
        assert!(car.has_sensed());
        assert!(
            car.sensors.iter().any(|&d| d < 1.0),
            "the road edges are within range"
        );
    }

    #[test]
    fn a_car_that_never_gets_going_stalls_out_early() {
        let (track, cfg) = setup();
        let mut rng = StdRng::seed_from_u64(1);
        let mut brain = Brain::random(&cfg.layers(), &mut rng);
        brain.weights.iter_mut().for_each(|w| *w = 0.0);
        let mut car = Car::new(0, brain, &track, cfg.sensors.rays);
        while car.is_alive() {
            car.step(&track, &cfg);
        }
        assert_eq!(car.state, CarState::Stalled);
        assert!(
            car.age < START_GRACE + 0.1,
            "stalled only after {}s",
            car.age
        );
    }

    #[test]
    fn ray_fan_points_ahead_and_spans_the_field_of_view() {
        let dirs: Vec<Vec2> = Car::ray_dirs(0.3, 5, 180.0).collect();
        assert_eq!(dirs.len(), 5);
        assert!(
            (dirs[2].angle() - 0.3).abs() < 1e-5,
            "middle ray points ahead"
        );
        let half = std::f32::consts::FRAC_PI_2;
        assert!((dirs[0].angle() - (0.3 - half)).abs() < 1e-5);
        assert!((dirs[4].angle() - (0.3 + half)).abs() < 1e-5);
        assert_eq!(
            Car::ray_dirs(1.0, 1, 90.0).next().map(|d| d.angle()),
            Some(1.0)
        );
    }

    #[test]
    fn lap_timer_times_each_lap_and_remembers_the_best() {
        let mut t = LapTimer::default();
        let len = 1000.0;
        t.update(400.0, len, 4.0);
        assert_eq!((t.done, t.last, t.event), (0, None, None));
        t.update(1005.0, len, 10.0); // first lap took 10 s
        assert_eq!(
            (t.done, t.last, t.best, t.event),
            (1, Some(10.0), Some(10.0), Some(10.0))
        );
        t.update(1500.0, len, 14.0);
        assert_eq!(
            t.event, None,
            "the event only lasts for the step the lap ended"
        );
        t.update(2001.0, len, 18.0); // second lap took 8 s
        assert_eq!((t.done, t.last, t.best), (2, Some(8.0), Some(8.0)));
        t.update(3001.0, len, 30.0); // third lap took 12 s, best stays 8
        assert_eq!((t.last, t.best), (Some(12.0), Some(8.0)));
    }

    #[test]
    fn lap_timer_ignores_progress_that_never_reached_the_line() {
        let mut t = LapTimer::default();
        t.update(-50.0, 1000.0, 1.0);
        t.update(999.0, 1000.0, 9.0);
        assert_eq!((t.done, t.best), (0, None));
    }
}
