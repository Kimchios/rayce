//! Endless mode: when the cars have mastered a track, give them a harder one.
//!
//! A track is "mastered" once the best lap has stopped getting meaningfully faster for a while
//! and a fair share of the cars finish. The next track is random, with more bends each level and
//! a slightly narrower road. The brains carry over, so the cars have to generalise.

use crate::config::TrackKind;

/// A lap must beat the baseline by this much to count as real progress.
const MIN_GAIN: f32 = 0.0025;
/// At least this share of cars must finish in the latest epoch for the track to count as mastered.
const MIN_FINISH_SHARE: usize = 20; // 1 in 20 = 5%
const WIDTH_STEP: f32 = 3.0;
const MIN_WIDTH: f32 = 64.0;
const MAX_COMPLEXITY: f32 = 2.4;

#[derive(Clone, Debug)]
pub struct Ladder {
    pub level: u32,
    base_width: f32,
    /// Best lap at the last real improvement.
    baseline: Option<f32>,
    stale: u32,
}

impl Ladder {
    pub fn new(base_width: f32) -> Ladder {
        Ladder {
            level: 0,
            base_width,
            baseline: None,
            stale: 0,
        }
    }

    /// Epochs since the last real improvement.
    pub fn stale(&self) -> u32 {
        self.stale
    }

    /// Follow the road width the user set, until the first advance changes it.
    pub fn track_base_width(&mut self, width: f32) {
        if self.level == 0 {
            self.base_width = width;
        }
    }

    pub fn reset_progress(&mut self) {
        self.baseline = None;
        self.stale = 0;
    }

    /// Call once per finished epoch or generation. `record` is the best lap on this track so far,
    /// `finished` how many cars finished in the latest epoch. Returns true once the track is mastered.
    pub fn epoch(
        &mut self,
        record: Option<f32>,
        finished: usize,
        population: usize,
        patience: u32,
    ) -> bool {
        let Some(record) = record else {
            self.stale = 0;
            return false;
        };
        match self.baseline {
            Some(base) if record >= base * (1.0 - MIN_GAIN) => self.stale += 1,
            _ => {
                self.baseline = Some(record);
                self.stale = 0;
            }
        }
        self.stale >= patience && finished * MIN_FINISH_SHARE >= population
    }

    /// Move up a level. Returns the new track and road width, and restarts the progress tracking.
    pub fn next_track(&mut self) -> (TrackKind, f32) {
        self.level += 1;
        self.reset_progress();
        let complexity = (0.7 + 0.25 * self.level as f32).min(MAX_COMPLEXITY);
        let width = (self.base_width - WIDTH_STEP * self.level as f32)
            .clamp(MIN_WIDTH.min(self.base_width), self.base_width);
        let seed = u64::from(self.level) * 7919 + 13;
        (TrackKind::Random { seed, complexity }, width)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Track;

    #[test]
    fn mastered_only_after_patience_without_real_gains() {
        let mut l = Ladder::new(96.0);
        assert!(!l.epoch(Some(16.0), 100, 150, 3));
        assert!(!l.epoch(Some(16.0), 100, 150, 3));
        assert!(!l.epoch(Some(16.0), 100, 150, 3));
        assert!(
            l.epoch(Some(16.0), 100, 150, 3),
            "4th epoch with no gain should master it"
        );
    }

    #[test]
    fn a_real_improvement_resets_the_clock() {
        let mut l = Ladder::new(96.0);
        l.epoch(Some(16.0), 100, 150, 3);
        l.epoch(Some(16.0), 100, 150, 3);
        l.epoch(Some(16.0), 100, 150, 3);
        assert!(
            !l.epoch(Some(15.5), 100, 150, 3),
            "a 3% faster lap is real progress"
        );
        assert_eq!(l.stale(), 0);
    }

    #[test]
    fn tiny_gains_do_not_count_as_progress() {
        let mut l = Ladder::new(96.0);
        l.epoch(Some(16.0), 100, 150, 2);
        l.epoch(Some(15.99), 100, 150, 2);
        assert!(
            l.epoch(Some(15.98), 100, 150, 2),
            "0.1% gains are noise, not progress"
        );
    }

    #[test]
    fn nobody_finishing_never_counts_as_mastered() {
        let mut l = Ladder::new(96.0);
        for _ in 0..20 {
            assert!(!l.epoch(None, 0, 150, 3));
        }
        l.epoch(Some(16.0), 1, 150, 1);
        assert!(
            !l.epoch(Some(16.0), 1, 150, 1),
            "one lucky finisher out of 150 is not mastery"
        );
    }

    #[test]
    fn levels_get_harder_but_stay_drivable() {
        let mut l = Ladder::new(96.0);
        let mut last_width = 96.0;
        for level in 1..=30 {
            let (kind, width) = l.next_track();
            assert_eq!(l.level, level);
            assert!(
                width <= last_width && width >= 64.0,
                "width {width} at level {level}"
            );
            last_width = width;
            let TrackKind::Random { seed, complexity } = kind else {
                panic!("endless tracks are random")
            };
            let t = Track::random(seed, complexity, width).unwrap();
            assert!(
                !t.name.contains("fallback"),
                "level {level} could not build a valid track"
            );
        }
    }

    #[test]
    fn a_narrow_base_width_is_never_widened() {
        let mut l = Ladder::new(50.0);
        assert!(l.next_track().1 <= 50.0);
    }
}
