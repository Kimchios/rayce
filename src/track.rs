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
            dir,
            length: step * nc as f32,
            step,
            width,
            min,
            max,
        })
    }

    /// Random closed track from a seed. Retries with derived seeds until one is valid.
    pub fn random(seed: u64, complexity: f32, width: f32) -> Track {
        for attempt in 0..300u64 {
            let s = seed.wrapping_add(attempt.wrapping_mul(7919));
            let control = random_control(s, complexity);
            if let Ok(t) = Track::build(&format!("random-{seed}"), control, width) {
                return t;
            }
        }
        Track::build("random-fallback", Preset::Oval.control_points(), width)
            .expect("oval is always valid")
    }

    pub fn n(&self) -> usize {
        self.center.len()
    }

    pub fn wrap(&self, i: isize) -> usize {
        i.rem_euclid(self.n() as isize) as usize
    }

    pub fn start_pos(&self) -> Vec2 {
        self.center[0]
    }

    pub fn start_heading(&self) -> f32 {
        self.dir[0].angle()
    }

    /// Index of the centerline point closest to `pos`, searching `radius` points around `hint`.
    pub fn nearest_local(&self, pos: Vec2, hint: usize, radius: isize) -> usize {
        let mut best = hint;
        let mut best_d = f32::MAX;
        for o in -radius..=radius {
            let i = self.wrap(hint as isize + o);
            let d = self.center[i].dist_sq(pos);
            if d < best_d {
                best_d = d;
                best = i;
            }
        }
        best
    }

    /// Distance from `pos` to the centerline polyline near `idx`.
    pub fn centerline_distance(&self, pos: Vec2, idx: usize) -> f32 {
        let a = self.center[self.wrap(idx as isize - 1)];
        let b = self.center[idx];
        let c = self.center[self.wrap(idx as isize + 1)];
        point_seg_dist(pos, a, b).min(point_seg_dist(pos, b, c))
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

    /// Cast a ray against the road edges near `hint`; returns the hit distance or `range`.
    pub fn cast_ray(&self, origin: Vec2, dir: Vec2, range: f32, hint: usize) -> f32 {
        let w = ((range / self.step).ceil() as isize + 3).min(self.n() as isize / 2);
        let mut best = range;
        for o in -w..=w {
            let i = self.wrap(hint as isize + o);
            let j = self.wrap(hint as isize + o + 1);
            if let Some(t) = ray_segment(origin, dir, self.left[i], self.left[j]) {
                best = best.min(t);
            }
            if let Some(t) = ray_segment(origin, dir, self.right[i], self.right[j]) {
                best = best.min(t);
            }
        }
        best
    }
}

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

pub fn point_seg_dist(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let l2 = ab.length_sq();
    if l2 < 1e-9 {
        return p.dist(a);
    }
    let t = ((p - a).dot(ab) / l2).clamp(0.0, 1.0);
    p.dist(a + ab * t)
}

/// Ray (origin `o`, unit direction `d`) against segment `a`-`b`. Returns distance along the ray.
pub fn ray_segment(o: Vec2, d: Vec2, a: Vec2, b: Vec2) -> Option<f32> {
    let e = b - a;
    let denom = d.cross(e);
    if denom.abs() < 1e-8 {
        return None;
    }
    let ao = a - o;
    let t = ao.cross(e) / denom;
    let u = ao.cross(d) / denom;
    if t >= 0.0 && (0.0..=1.0).contains(&u) {
        Some(t)
    } else {
        None
    }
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
            let a = Track::random(seed, 1.0, 96.0);
            let b = Track::random(seed, 1.0, 96.0);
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
    fn too_wide_road_is_rejected() {
        let r = Track::build("tight", Preset::Serpentine.control_points(), 400.0);
        assert!(r.is_err());
    }

    #[test]
    fn nearest_local_follows_wraparound() {
        let t = Track::build("oval", Preset::Oval.control_points(), 100.0).unwrap();
        let last = t.n() - 1;
        let i = t.nearest_local(t.center[0], last, 4);
        assert_eq!(i, 0);
    }
}
