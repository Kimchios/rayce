//! Tracks: a closed Catmull-Rom spline through control points, resampled to evenly spaced
//! centerline points, with left/right road edges derived from it.
//!
//! The world uses screen-style coordinates (y grows downward). "Left" and "right" below are
//! only names for the +perp / -perp edges.

use crate::math::*;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use serde::{Deserialize, Serialize};

/// Distance between resampled centerline points.
const RESAMPLE_STEP: f32 = 10.0;
const SPLINE_SAMPLES: usize = 24;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Preset {
    Oval,
    Speedway,
    Clover,
    Bean,
    Serpentine,
    GrandPrix,
}

impl Preset {
    pub const ALL: [Preset; 6] = [
        Preset::Oval,
        Preset::Speedway,
        Preset::Clover,
        Preset::Bean,
        Preset::Serpentine,
        Preset::GrandPrix,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Preset::Oval => "Oval",
            Preset::Speedway => "Speedway",
            Preset::Clover => "Clover",
            Preset::Bean => "Bean",
            Preset::Serpentine => "Serpentine",
            Preset::GrandPrix => "Grand Prix",
        }
    }

    pub fn control_points(self) -> Vec<Vec2> {
        match self {
            Preset::Oval => polar(12, v2(1000.0, 600.0), v2(900.0, 480.0), |_| 1.0),
            Preset::Speedway => (0..20)
                .map(|i| {
                    let t = i as f32 / 20.0 * std::f32::consts::TAU;
                    let (c, s) = (t.cos(), t.sin());
                    v2(
                        1000.0 + 950.0 * c.signum() * c.abs().powf(0.45),
                        600.0 + 520.0 * s.signum() * s.abs().powf(0.45),
                    )
                })
                .collect(),
            Preset::Clover => polar(30, v2(1000.0, 1000.0), v2(700.0, 700.0), |t| {
                1.0 + 0.3 * (3.0 * t).cos()
            }),
            Preset::Bean => polar(28, v2(1000.0, 650.0), v2(1000.0, 620.0), |t| {
                1.0 + 0.20 * t.cos() + 0.15 * (2.0 * t + 0.6).cos() + 0.08 * (3.0 * t).sin()
            }),
            Preset::Serpentine => pts(&[
                (300.0, 200.0),
                (900.0, 200.0),
                (1500.0, 200.0),
                (1750.0, 200.0),
                (1828.0, 232.0),
                (1860.0, 310.0),
                (1828.0, 388.0),
                (1750.0, 420.0),
                (1500.0, 420.0),
                (900.0, 420.0),
                (450.0, 420.0),
                (358.0, 458.0),
                (320.0, 550.0),
                (358.0, 642.0),
                (450.0, 680.0),
                (900.0, 680.0),
                (1500.0, 680.0),
                (1700.0, 680.0),
                (1795.0, 720.0),
                (1835.0, 815.0),
                (1795.0, 910.0),
                (1700.0, 950.0),
                (1500.0, 950.0),
                (900.0, 950.0),
                (300.0, 950.0),
                (120.0, 900.0),
                (40.0, 780.0),
                (40.0, 400.0),
                (60.0, 260.0),
                (150.0, 205.0),
            ]),
            Preset::GrandPrix => pts(&[
                (300.0, 950.0),
                (800.0, 980.0),
                (1400.0, 960.0),
                (1900.0, 900.0),
                (2150.0, 700.0),
                (2050.0, 450.0),
                (1750.0, 350.0),
                (1450.0, 430.0),
                (1250.0, 610.0),
                (1050.0, 660.0),
                (860.0, 620.0),
                (760.0, 480.0),
                (800.0, 300.0),
                (680.0, 170.0),
                (350.0, 170.0),
                (150.0, 350.0),
                (120.0, 650.0),
            ]),
        }
    }
}

fn pts(p: &[(f32, f32)]) -> Vec<Vec2> {
    p.iter().map(|&(x, y)| v2(x, y)).collect()
}

fn polar(n: usize, center: Vec2, scale: Vec2, r: impl Fn(f32) -> f32) -> Vec<Vec2> {
    (0..n)
        .map(|i| {
            let t = i as f32 / n as f32 * std::f32::consts::TAU;
            let rr = r(t);
            v2(
                center.x + scale.x * rr * t.cos(),
                center.y + scale.y * rr * t.sin(),
            )
        })
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub enum TrackError {
    TooFewPoints,
    /// The road is wider than the curve radius allows (inner edge folds over itself).
    TooTight(Vec2),
    /// Two distant parts of the road overlap.
    SelfTouch(Vec2),
}

impl std::fmt::Display for TrackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TrackError::TooFewPoints => write!(f, "need at least 3 control points"),
            TrackError::TooTight(p) => write!(
                f,
                "curve too tight for this road width near ({:.0}, {:.0})",
                p.x, p.y
            ),
            TrackError::SelfTouch(p) => {
                write!(f, "road overlaps itself near ({:.0}, {:.0})", p.x, p.y)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct Track {
    pub name: String,
    pub control: Vec<Vec2>,
    pub center: Vec<Vec2>,
    pub left: Vec<Vec2>,
    pub right: Vec<Vec2>,
    pub dir: Vec<Vec2>,
    /// `dir` as angles, for sensors that compare the road's direction with a car's heading.
    pub dir_angle: Vec<f32>,
    /// Terrain at each centerline point: height (m), slope (rise per metre), vertical curvature
    /// (1/m, positive in dips) and banking (rad, positive when the left edge is the low side).
    pub height: Vec<f32>,
    pub grade: Vec<f32>,
    pub vertical_curve: Vec<f32>,
    pub bank: Vec<f32>,
    pub length: f32,
    /// Actual spacing between centerline points (close to RESAMPLE_STEP).
    pub step: f32,
    pub width: f32,
    pub min: Vec2,
    pub max: Vec2,
}

impl Track {
    pub fn build(name: &str, control: Vec<Vec2>, width: f32) -> Result<Track, TrackError> {
        if control.len() < 3 {
            return Err(TrackError::TooFewPoints);
        }
        let n = control.len();
        // 1. dense spline
        let mut dense = Vec::with_capacity(n * SPLINE_SAMPLES);
        for i in 0..n {
            let p0 = control[(i + n - 1) % n];
            let p1 = control[i];
            let p2 = control[(i + 1) % n];
            let p3 = control[(i + 2) % n];
            for k in 0..SPLINE_SAMPLES {
                let t = k as f32 / SPLINE_SAMPLES as f32;
                dense.push(catmull_rom(p0, p1, p2, p3, t));
            }
        }
        // 2. arc length + resample
        let m = dense.len();
        let mut cum = Vec::with_capacity(m + 1);
        cum.push(0.0);
        for i in 0..m {
            let l = dense[i].dist(dense[(i + 1) % m]);
            cum.push(cum[i] + l);
        }
        let total = cum[m];
        let count = ((total / RESAMPLE_STEP).round() as usize).max(24);
        let step = total / count as f32;
        let mut center = Vec::with_capacity(count);
        let mut j = 0;
        for k in 0..count {
            let target = k as f32 * step;
            while j + 1 < m && cum[j + 1] < target {
                j += 1;
            }
            let seg = (cum[j + 1] - cum[j]).max(1e-6);
            let t = ((target - cum[j]) / seg).clamp(0.0, 1.0);
            center.push(dense[j].lerp(dense[(j + 1) % m], t));
        }
        let nc = center.len();
        // 3. tangents
        let dir: Vec<Vec2> = (0..nc)
            .map(|k| (center[(k + 1) % nc] - center[(k + nc - 1) % nc]).normalized())
            .collect();
        // 4. validity: curvature vs half width
        let half = width * 0.5;
        for k in 0..nc {
            let a = dir[k];
            let b = dir[(k + 1) % nc];
            let ang = a.cross(b).atan2(a.dot(b)).abs();
            if ang / step * half > 0.92 {
                return Err(TrackError::TooTight(center[k]));
            }
        }
        // 5. validity: distant parts of the road must not touch
        let min_gap = width * 1.15;
        let gap_steps = (width * 1.6 / step).ceil() as usize;
        for i in 0..nc {
            for j in i + 1..nc {
                let gap = (j - i).min(nc - (j - i));
                if gap > gap_steps && center[i].dist_sq(center[j]) < min_gap * min_gap {
                    return Err(TrackError::SelfTouch(center[i]));
                }
            }
        }
        // 6. edges + bounds
        let left: Vec<Vec2> = (0..nc).map(|k| center[k] + dir[k].perp() * half).collect();
        let right: Vec<Vec2> = (0..nc).map(|k| center[k] - dir[k].perp() * half).collect();
        let mut min = v2(f32::MAX, f32::MAX);
        let mut max = v2(f32::MIN, f32::MIN);
        for p in left.iter().chain(right.iter()) {
            min = v2(min.x.min(p.x), min.y.min(p.y));
            max = v2(max.x.max(p.x), max.y.max(p.y));
        }
        Ok(Track {
            name: name.to_string(),
            control,
            center,
            left,
            right,
            dir_angle: dir.iter().map(|d| d.angle()).collect(),
            height: vec![0.0; nc],
            grade: vec![0.0; nc],
            vertical_curve: vec![0.0; nc],
            bank: vec![0.0; nc],
            dir,
            length: step * nc as f32,
            step,
            width,
            min,
            max,
        })
    }

    /// Random closed track from a seed. Retries with derived seeds until one is valid, then falls
    /// back to the oval. Only a road too wide for even the oval fails.
    pub fn random(seed: u64, complexity: f32, width: f32) -> Result<Track, TrackError> {
        for attempt in 0..300u64 {
            let s = seed.wrapping_add(attempt.wrapping_mul(7919));
            let control = random_control(s, complexity);
            if let Ok(t) = Track::build(&format!("random-{seed}"), control, width) {
                return Ok(t);
            }
        }
        Track::build("random-fallback", Preset::Oval.control_points(), width)
    }

    pub fn n(&self) -> usize {
        self.center.len()
    }

    /// Give the track hills (`hills` metres from lowest to highest point) and banking (`banking`
    /// degrees in the tightest corners, less in gentler ones, the inside always lower). The hill
    /// profile is a few smooth waves around the lap, the same every time for the same track.
    pub fn with_terrain(mut self, hills: f32, banking: f32) -> Track {
        let n = self.n();
        let step_m = self.step * crate::physics::METERS_PER_UNIT;
        // waves that close on themselves over one lap; phases from the track's own shape
        let seed = (self.length * 7.31 + self.control.len() as f32 * 13.7).fract();
        let waves = [
            (1.0, 1.0, seed * std::f32::consts::TAU),
            (2.0, 0.55, seed * 17.0),
            (3.0, 0.3, seed * 29.0),
        ];
        let mut h: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / n as f32 * std::f32::consts::TAU;
                waves.iter().map(|&(k, a, ph)| a * (k * t + ph).sin()).sum()
            })
            .collect();
        let (lo, hi) = h
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        let scale = if hi > lo { hills / (hi - lo) } else { 0.0 };
        h.iter_mut().for_each(|x| *x = (*x - lo) * scale);
        let at = |i: isize| h[i.rem_euclid(n as isize) as usize];
        self.grade = (0..n as isize)
            .map(|i| (at(i + 1) - at(i - 1)) / (2.0 * step_m))
            .collect();
        self.vertical_curve = (0..n as isize)
            .map(|i| (at(i + 1) - 2.0 * at(i) + at(i - 1)) / (step_m * step_m))
            .collect();
        self.height = h;
        // banking follows the (smoothed) curvature: turning toward +perp banks the left edge low
        let curve: Vec<f32> = (0..n)
            .map(|i| {
                (-3..=3)
                    .map(|o| {
                        let a = self.wrap(i as isize + o);
                        self.dir[a].cross(self.dir[self.wrap(a as isize + 1)])
                    })
                    .sum::<f32>()
            })
            .collect();
        let tightest = curve.iter().fold(0.0f32, |m, c| m.max(c.abs())).max(1e-6);
        self.bank = curve
            .iter()
            .map(|c| banking.to_radians() * c / tightest)
            .collect();
        self
    }

    pub fn wrap(&self, i: isize) -> usize {
        i.rem_euclid(self.n() as isize) as usize
    }

    /// The road at centerline point `idx`, for the physics.
    pub fn ground(&self, idx: usize) -> crate::physics::Ground {
        crate::physics::Ground {
            along: self.dir[idx],
            grade: self.grade[idx],
            vertical_curve: self.vertical_curve[idx],
            bank: self.bank[idx],
        }
    }

    pub fn start_pos(&self) -> Vec2 {
        self.center[0]
    }

    pub fn start_heading(&self) -> f32 {
        self.dir[0].angle()
    }

    /// Index of the centerline point closest to `pos`, searching `radius` points around `hint`.
    pub fn nearest_local(&self, pos: Vec2, hint: usize, radius: isize) -> usize {
        let n = self.n();
        let mut i = self.wrap(hint as isize - radius);
        let (mut best, mut best_d) = (hint, f32::MAX);
        for _ in 0..=2 * radius {
            let d = self.center[i].dist_sq(pos);
            if d < best_d {
                best_d = d;
                best = i;
            }
            i = if i + 1 == n { 0 } else { i + 1 };
        }
        best
    }

    fn prev(&self, i: usize) -> usize {
        if i == 0 { self.n() - 1 } else { i - 1 }
    }

    fn next(&self, i: usize) -> usize {
        if i + 1 == self.n() { 0 } else { i + 1 }
    }

    /// Distance from `pos` to the centerline polyline near `idx`.
    pub fn centerline_distance(&self, pos: Vec2, idx: usize) -> f32 {
        let a = self.center[self.prev(idx)];
        let b = self.center[idx];
        let c = self.center[self.next(idx)];
        point_seg_dist(pos, a, b).min(point_seg_dist(pos, b, c))
    }

    /// Closest point to `pos` on the centerline polyline near `idx`.
    pub fn closest_on_centerline(&self, pos: Vec2, idx: usize) -> Vec2 {
        let b = self.center[idx];
        let p = closest_on_segment(pos, self.center[self.prev(idx)], b);
        let q = closest_on_segment(pos, b, self.center[self.next(idx)]);
        if p.dist_sq(pos) <= q.dist_sq(pos) {
            p
        } else {
            q
        }
    }

    /// Signed lateral offset of `pos` from the centerline at `idx` (positive toward `left`).
    pub fn lateral_offset(&self, pos: Vec2, idx: usize) -> f32 {
        (pos - self.center[idx]).dot(self.dir[idx].perp())
    }

    /// Distance along the track direction from the centerline point `idx` to `pos`'s projection.
    pub fn along_offset(&self, pos: Vec2, idx: usize) -> f32 {
        (pos - self.center[idx])
            .dot(self.dir[idx])
            .clamp(-self.step, self.step)
    }

    /// Cast one ray against the road edges near `hint`; returns the hit distance or `range`.
    #[cfg(test)]
    pub fn cast_ray(&self, origin: Vec2, dir: Vec2, range: f32, hint: usize) -> f32 {
        let mut out = [range];
        self.cast_fan(origin, dir.angle(), 0.0, &[dir], range, hint, &mut out);
        out[0]
    }

    /// Cast a fan of rays from `origin` against the road edges near `hint`.
    ///
    /// The fan is `dirs.len()` unit rays spread evenly over `fov` radians, centred on `heading`,
    /// listed from `heading - fov / 2` upwards (exactly what [`crate::car::Car::ray_dirs`] makes).
    /// `out[k]` gets the hit distance along `dirs[k]`, or `range` if nothing is hit.
    ///
    /// Instead of testing every ray against every nearby segment, each segment works out which
    /// rays point into the angle it covers as seen from `origin` and tests only those, usually one
    /// to three. The angle uses a fast approximation, padded by a safety margin, and the final
    /// hit test is exact, so the result is the same as testing every pair.
    #[allow(clippy::too_many_arguments)]
    pub fn cast_fan(
        &self,
        origin: Vec2,
        heading: f32,
        fov: f32,
        dirs: &[Vec2],
        range: f32,
        hint: usize,
        out: &mut [f32],
    ) {
        debug_assert_eq!(dirs.len(), out.len());
        out.fill(range);
        let rays = dirs.len();
        if rays == 0 {
            return;
        }
        let n = self.n();
        let w = ((range / self.step).ceil() as usize + 3).min(n / 2);
        // An edge segment is at most ~2 steps long (outer edge of the tightest allowed curve), so
        // a segment whose endpoints are both farther than this can't be hit within `range`.
        let reach = range + 2.0 * self.step;
        let reach_sq = reach * reach;
        let fan = FanIndex::new(fov, rays);
        // With a field of view up to 180 degrees no ray points backwards, so a segment entirely
        // behind the origin can't be hit. The small negative margin keeps a ray at exactly 90
        // degrees seeing a segment it grazes.
        let heading = wrap_angle(heading); // keeps the angle differences below within one turn
        let fwd = Vec2::from_angle(heading);
        let cull_behind = fov <= std::f32::consts::PI;
        let behind = -1e-4 * reach;
        let angle_of = |rel: Vec2| wrap_pi(fast_atan2(rel.y, rel.x) - heading);
        let first = (hint + n - w) % n;
        for edge in [&self.left, &self.right] {
            let mut i = first;
            let mut a = edge[i];
            let mut ao = a - origin;
            // each vertex's angle is worked out at most once, and only when a segment needs it
            let mut a_angle = None;
            for _ in 0..=2 * w {
                i = self.next(i);
                let b = edge[i];
                let bo = b - origin;
                let mut b_angle = None;
                let in_reach = ao.length_sq() <= reach_sq || bo.length_sq() <= reach_sq;
                if in_reach && !(cull_behind && ao.dot(fwd) < behind && bo.dot(fwd) < behind) {
                    let pa = *a_angle.get_or_insert_with(|| angle_of(ao));
                    let pb = *b_angle.get_or_insert_with(|| angle_of(bo));
                    let e = b - a;
                    let num = ao.cross(e);
                    let mut hit = |k: usize| {
                        let d = dirs[k];
                        let denom = d.cross(e);
                        if denom.abs() < 1e-8 {
                            return;
                        }
                        // `0 <= c / denom <= 1` without dividing: same sign and |c| <= |denom|
                        // (division rounds correctly, so this is exactly equivalent)
                        let c = ao.cross(d);
                        if (c != 0.0 && (c < 0.0) != (denom < 0.0)) || c.abs() > denom.abs() {
                            return;
                        }
                        let t = num / denom;
                        if t >= 0.0 && t < out[k] {
                            out[k] = t;
                        }
                    };
                    let sweep = wrap_pi(pb - pa);
                    if sweep.abs() > 3.0 {
                        // the segment passes (almost) through the origin: be thorough
                        (0..rays).for_each(&mut hit);
                    } else {
                        let (lo, hi) = if sweep >= 0.0 {
                            (pa, pa + sweep)
                        } else {
                            (pa + sweep, pa)
                        };
                        fan.each_in(lo, hi, &mut hit);
                        // the covered angle may wrap around behind the car
                        if lo < -std::f32::consts::PI {
                            fan.each_in(lo + TAU, hi + TAU, &mut hit);
                        } else if hi > std::f32::consts::PI {
                            fan.each_in(lo - TAU, hi - TAU, &mut hit);
                        }
                    }
                }
                (a, ao, a_angle) = (b, bo, b_angle);
            }
        }
    }
}

/// Wrap an angle in (-3pi, 3pi) into (-pi, pi] with a couple of branches, no division.
fn wrap_pi(a: f32) -> f32 {
    use std::f32::consts::PI;
    if a > PI {
        a - TAU
    } else if a <= -PI {
        a + TAU
    } else {
        a
    }
}

/// Maps an angle (relative to the fan's centre) to the indices of the fan's rays around it.
struct FanIndex {
    half: f32,
    /// Rays per radian; 0 for a single ray, which then covers every angle.
    per_rad: f32,
    last: usize,
}

impl FanIndex {
    /// Angular slack around the covered angle. It covers the approximate arctangent (about 1e-5
    /// rad off) and drift in the incrementally rotated ray directions (well under 1e-4 rad even
    /// with a thousand rays) many times over.
    const SLACK: f32 = 1e-3;

    fn new(fov: f32, rays: usize) -> FanIndex {
        let per_rad = if rays > 1 && fov > 0.0 {
            (rays - 1) as f32 / fov
        } else {
            0.0
        };
        FanIndex {
            half: fov * 0.5,
            per_rad,
            last: rays - 1,
        }
    }

    /// Call `f` for every ray whose angle could fall in `[lo, hi]`.
    fn each_in(&self, lo: f32, hi: f32, f: &mut impl FnMut(usize)) {
        if self.per_rad == 0.0 {
            f(0);
            return;
        }
        let a = ((lo - Self::SLACK + self.half) * self.per_rad).ceil();
        let b = ((hi + Self::SLACK + self.half) * self.per_rad).floor();
        if b < a || b < 0.0 || a > self.last as f32 {
            return;
        }
        let (a, b) = (a.max(0.0) as usize, (b as usize).min(self.last));
        (a..=b).for_each(f);
    }
}

const TAU: f32 = std::f32::consts::TAU;

/// Centripetal Catmull-Rom (Barry-Goldman form): no loops or overshoot on unevenly spaced points.
fn catmull_rom(p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, t: f32) -> Vec2 {
    let knot = |a: Vec2, b: Vec2| a.dist(b).sqrt().max(1e-3);
    let t0 = 0.0;
    let t1 = t0 + knot(p0, p1);
    let t2 = t1 + knot(p1, p2);
    let t3 = t2 + knot(p2, p3);
    let tt = t1 + (t2 - t1) * t;
    let a1 = p0 * ((t1 - tt) / (t1 - t0)) + p1 * ((tt - t0) / (t1 - t0));
    let a2 = p1 * ((t2 - tt) / (t2 - t1)) + p2 * ((tt - t1) / (t2 - t1));
    let a3 = p2 * ((t3 - tt) / (t3 - t2)) + p3 * ((tt - t2) / (t3 - t2));
    let b1 = a1 * ((t2 - tt) / (t2 - t0)) + a2 * ((tt - t0) / (t2 - t0));
    let b2 = a2 * ((t3 - tt) / (t3 - t1)) + a3 * ((tt - t1) / (t3 - t1));
    b1 * ((t2 - tt) / (t2 - t1)) + b2 * ((tt - t1) / (t2 - t1))
}

fn random_control(seed: u64, complexity: f32) -> Vec<Vec2> {
    let mut rng = StdRng::seed_from_u64(seed);
    let complexity = complexity.clamp(0.1, 3.0);
    let n = 22 + (complexity * 8.0) as usize;
    let aspect: f32 = rng.gen_range(1.2..1.9);
    let harmonics: Vec<(f32, f32, f32)> = (2..=7)
        .map(|k| {
            let amp = rng.gen_range(0.0..1.0f32) * 0.22 * complexity / (k as f32 * 0.55);
            (k as f32, amp, rng.gen_range(0.0..std::f32::consts::TAU))
        })
        .collect();
    polar(n, v2(1100.0, 700.0), v2(750.0 * aspect, 750.0), |t| {
        let r = 1.0
            + harmonics
                .iter()
                .map(|&(k, a, p)| a * (k * t + p).cos())
                .sum::<f32>();
        r.max(0.35)
    })
}

pub fn closest_on_segment(p: Vec2, a: Vec2, b: Vec2) -> Vec2 {
    let ab = b - a;
    let l2 = ab.length_sq();
    if l2 < 1e-9 {
        return a;
    }
    a + ab * ((p - a).dot(ab) / l2).clamp(0.0, 1.0)
}

pub fn point_seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_sq();
    if l2 < 1e-9 {
        return p.dist(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.dist(a + ab * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_preset_builds_at_default_and_wide_width() {
        for p in Preset::ALL {
            for w in [96.0, 120.0] {
                let r = Track::build(p.label(), p.control_points(), w);
                assert!(r.is_ok(), "{} at width {w}: {:?}", p.label(), r.err());
            }
        }
    }

    #[test]
    fn random_tracks_are_valid_and_deterministic() {
        for seed in 0..25 {
            let a = Track::random(seed, 1.0, 96.0).unwrap();
            let b = Track::random(seed, 1.0, 96.0).unwrap();
            assert_eq!(a.center.len(), b.center.len());
            assert!(a.length > 2000.0);
        }
    }

    #[test]
    fn ray_hits_road_edge() {
        let t = Track::build("oval", Preset::Oval.control_points(), 100.0).unwrap();
        let o = t.start_pos();
        let side = t.dir[0].perp();
        let d = t.cast_ray(o, side, 500.0, 0);
        assert!((d - 50.0).abs() < 2.0, "expected ~50, got {d}");
        let d2 = t.cast_ray(o, t.dir[0], 100.0, 0);
        assert!(
            (d2 - 100.0).abs() < 1e-3,
            "straight ahead should be clear, got {d2}"
        );
    }

    #[test]
    fn fast_atan2_is_close_to_the_real_one() {
        let worst = (0..20_000)
            .map(|i| {
                let a = i as f32 * 0.000_317 * TAU;
                let (y, x) = (a.sin() * (1.0 + i as f32), a.cos() * (1.0 + i as f32));
                wrap_angle(fast_atan2(y, x) - y.atan2(x)).abs()
            })
            .fold(0.0, f32::max);
        assert!(worst < 2e-5, "worst error {worst}");
        assert_eq!(fast_atan2(0.0, 0.0), 0.0);
    }

    /// The angular shortcut must give exactly what testing every ray against every segment gives.
    #[test]
    fn fan_matches_brute_force_everywhere() {
        // every ray against every segment in the same window of road around `hint`
        let brute = |t: &Track, o: Vec2, d: Vec2, range: f32, hint: usize| {
            let n = t.n();
            let w = ((range / t.step).ceil() as usize + 3).min(n / 2);
            let mut best = range;
            for edge in [&t.left, &t.right] {
                for o_i in 0..=2 * w {
                    let i = (hint + n - w + o_i) % n;
                    let (a, b) = (edge[i], edge[(i + 1) % n]);
                    let (ao, e) = (a - o, b - a);
                    let denom = d.cross(e);
                    if denom.abs() < 1e-8 {
                        continue;
                    }
                    let (tt, u) = (ao.cross(e) / denom, ao.cross(d) / denom);
                    if tt >= 0.0 && (0.0..=1.0).contains(&u) {
                        best = best.min(tt);
                    }
                }
            }
            best
        };
        for preset in [Preset::GrandPrix, Preset::Clover, Preset::Serpentine] {
            let t = Track::build("t", preset.control_points(), 96.0).unwrap();
            for (rays, fov_deg) in [(1, 90.0), (5, 60.0), (31, 180.0), (64, 270.0), (200, 360.0)] {
                let mut out = vec![0.0; rays];
                for k in (0..t.n()).step_by(7) {
                    for (lat, turn) in [(0.0, 0.0), (30.0, 0.7), (-38.0, -1.3), (12.0, 3.0)] {
                        let o = t.center[k] + t.dir[k].perp() * lat;
                        let heading = t.dir[k].angle() + turn;
                        let dirs: Vec<Vec2> =
                            crate::car::Car::ray_dirs(heading, rays, fov_deg).collect();
                        t.cast_fan(
                            o,
                            heading,
                            f32::to_radians(fov_deg),
                            &dirs,
                            260.0,
                            k,
                            &mut out,
                        );
                        for (r, (&d, &got)) in dirs.iter().zip(&out).enumerate() {
                            let want = brute(&t, o, d, 260.0, k);
                            assert_eq!(
                                got, want,
                                "{preset:?} rays {rays} fov {fov_deg} k {k} ray {r}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn a_random_track_too_wide_for_any_layout_is_an_error_not_a_crash() {
        let started = std::time::Instant::now();
        for width in [600.0, 1200.0, 2000.0] {
            assert!(Track::random(7926, 0.95, width).is_err(), "width {width}");
        }
        assert!(
            started.elapsed().as_secs() < 10,
            "took {:?}",
            started.elapsed()
        );
    }

    #[test]
    fn too_wide_road_is_rejected() {
        let r = Track::build("tight", Preset::Serpentine.control_points(), 400.0);
        assert!(r.is_err());
    }

    #[test]
    fn terrain_has_the_asked_hills_and_banks_the_inside_of_corners() {
        let t = Track::build("o", Preset::Oval.control_points(), 100.0)
            .unwrap()
            .with_terrain(8.0, 10.0);
        let (lo, hi) = t
            .height
            .iter()
            .fold((f32::MAX, f32::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!((hi - lo - 8.0).abs() < 1e-3);
        // the oval turns toward +perp all the way round, so its left edge is always the low side
        assert!(t.bank.iter().all(|&b| b >= -1e-6));
        let max = t.bank.iter().fold(0.0f32, |m, &b| m.max(b));
        assert!((max - 10f32.to_radians()).abs() < 1e-4);
        // slopes add up to nothing over a lap
        let climb: f32 = t.grade.iter().sum::<f32>() * t.step * crate::physics::METERS_PER_UNIT;
        assert!(climb.abs() < 0.5, "net climb {climb}");
    }

    #[test]
    fn nearest_local_follows_wraparound() {
        let t = Track::build("oval", Preset::Oval.control_points(), 100.0).unwrap();
        let last = t.n() - 1;
        let i = t.nearest_local(t.center[0], last, 4);
        assert_eq!(i, 0);
    }
}
