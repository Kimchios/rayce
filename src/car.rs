//! A single car: simple drift-capable physics, ray sensors, a brain, and race bookkeeping.

use crate::brain::Brain;
use crate::config::Config;
use crate::math::*;
use crate::track::Track;

/// Fixed simulation timestep.
pub const DT: f32 = 1.0 / 60.0;
/// A trail point is recorded every this many steps.
pub const TRAIL_EVERY: u32 = 3;
/// Seconds between trail points (used to replay ghosts).
pub const TRAIL_DT: f32 = DT * TRAIL_EVERY as f32;
/// Progress units a car must gain to count as "still making progress".
const STALL_GAIN: f32 = 15.0;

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
    /// Smoothed steering [-1, 1] and throttle [-1, 1] actually applied.
    pub steer: f32,
    pub throttle: f32,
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
            steer: 0.0,
            throttle: 0.0,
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
            trail: Vec::new(),
        }
    }

    /// World-space angle of ray `i` for a car with `n` rays.
    pub fn ray_angle(heading: f32, i: usize, n: usize, fov_deg: f32) -> f32 {
        if n <= 1 {
            return heading;
        }
        let fov = fov_deg.to_radians();
        heading - fov * 0.5 + fov * i as f32 / (n - 1) as f32
    }

    pub fn speed(&self) -> f32 {
        self.vel.length()
    }

    pub fn is_alive(&self) -> bool {
        self.state == CarState::Alive
    }

    /// Advance one fixed timestep: sense, think, drive, collide, score.
    pub fn step(&mut self, track: &Track, cfg: &Config) {
        if self.state != CarState::Alive {
            return;
        }
        let cc = &cfg.car;
        let sc = &cfg.sensors;

        // --- sense ---
        let n = self.sensors.len();
        for i in 0..n {
            let a = Self::ray_angle(self.heading, i, n, sc.fov_deg);
            let d = track.cast_ray(self.pos, Vec2::from_angle(a), sc.range, self.idx);
            self.sensors[i] = d / sc.range;
        }

        // --- think ---
        let fwd = Vec2::from_angle(self.heading);
        let right = fwd.perp();
        let mut v_f = self.vel.dot(fwd);
        let mut v_l = self.vel.dot(right);
        self.v_fwd = v_f;
        self.v_lat = v_l;
        {
            let input = &mut self.acts[0];
            input[..n].copy_from_slice(&self.sensors);
            input[n] = (v_f / cc.max_speed).clamp(-1.0, 1.0);
            input[n + 1] = (v_l / cc.max_speed * 4.0).clamp(-1.0, 1.0);
        }
        self.brain.forward(&mut self.acts);
        let out = self.acts.last().expect("brain has an output layer");
        let (steer_cmd, throttle_cmd) = (out[0], out[1]);

        // --- drive ---
        let k = (cc.response * DT).min(1.0);
        self.steer += (steer_cmd - self.steer) * k;
        self.throttle += (throttle_cmd - self.throttle) * k;

        if self.throttle >= 0.0 {
            v_f += self.throttle * cc.accel * DT;
        } else {
            v_f = (v_f + self.throttle * cc.brake * DT).max(0.0);
        }
        // quadratic drag tuned so full throttle tops out at max_speed
        let drag = cc.accel / (cc.max_speed * cc.max_speed);
        v_f -= drag * v_f.abs() * v_f * DT;
        v_f = v_f.max(0.0);
        v_l *= (-cc.grip * DT).exp();

        let authority = (v_f / 40.0).clamp(0.0, 1.0) / (1.0 + 0.8 * (v_f / cc.max_speed).powi(2));
        self.heading = wrap_angle(self.heading + self.steer * cc.turn_rate * authority * DT);
        self.vel = fwd * v_f + right * v_l;
        self.pos += self.vel * DT;

        // --- locate on track / collide ---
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
        self.progress = self.unwrapped as f32 * track.step + track.along_offset(self.pos, self.idx);
        self.best_progress = self.best_progress.max(self.progress);

        self.age += DT;
        self.steps += 1;
        self.laps.update(self.best_progress, track.length, self.age);
        if self.steps.is_multiple_of(TRAIL_EVERY) {
            self.trail.push(self.pos);
        }

        let radius = cc.length * 0.3;
        if track.centerline_distance(self.pos, self.idx) > track.width * 0.5 - radius {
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
        if cfg.race.stagnation_time > 0.0
            && self.age - self.last_gain_age > cfg.race.stagnation_time
        {
            self.state = CarState::Stalled;
        }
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
        // zero brain => outputs 0 => car should just sit still
        for _ in 0..120 {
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
