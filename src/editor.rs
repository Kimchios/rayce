//! Track editor state: drag control points around a closed loop and watch the road rebuild live.

use crate::math::*;
use crate::track::{Track, point_seg_dist};
use crate::view::Camera;
use egui::{Pos2, Rect};

const HANDLE_RADIUS_PX: f32 = 14.0;
pub const TRACK_DIR: &str = "tracks";

#[derive(Default)]
pub struct Editor {
    pub active: bool,
    pub points: Vec<Vec2>,
    pub drag: Option<usize>,
    pub hovered: Option<usize>,
    /// Last successfully built road for the current points.
    pub preview: Option<Track>,
    pub error: Option<String>,
    pub file_name: String,
}

impl Editor {
    pub fn open(&mut self, points: Vec<Vec2>, width: f32) {
        self.active = true;
        self.points = points;
        self.drag = None;
        self.hovered = None;
        if self.file_name.is_empty() {
            self.file_name = "my-track".to_string();
        }
        self.revalidate(width);
    }

    pub fn close(&mut self) {
        self.active = false;
        self.drag = None;
        self.preview = None;
    }

    /// Rebuild the preview road. On failure the previous good preview stays and `error` explains.
    pub fn revalidate(&mut self, width: f32) {
        match Track::build("editor", self.points.clone(), width) {
            Ok(t) => {
                self.preview = Some(t);
                self.error = None;
            }
            Err(e) => self.error = Some(e.to_string()),
        }
    }

    pub fn handle_at(&self, cam: &Camera, rect: Rect, screen: Pos2) -> Option<usize> {
        self.points
            .iter()
            .enumerate()
            .map(|(i, &p)| (i, cam.to_screen(rect, p).distance(screen)))
            .filter(|&(_, d)| d <= HANDLE_RADIUS_PX)
            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
    }

    /// Insert a point on the loop edge closest to `world`.
    pub fn insert_near(&mut self, world: Vec2) {
        let n = self.points.len();
        if n < 2 {
            self.points.push(world);
            return;
        }
        let edge = (0..n)
            .min_by(|&a, &b| {
                let da = point_seg_dist(world, self.points[a], self.points[(a + 1) % n]);
                let db = point_seg_dist(world, self.points[b], self.points[(b + 1) % n]);
                da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(0);
        self.points.insert(edge + 1, world);
    }

    pub fn remove(&mut self, i: usize) {
        if self.points.len() > 3 {
            self.points.remove(i);
        }
    }

    pub fn reverse(&mut self) {
        self.points.reverse();
    }

    pub fn mirror_x(&mut self) {
        let (lo, hi) = self
            .points
            .iter()
            .fold((f32::MAX, f32::MIN), |(lo, hi), p| {
                (lo.min(p.x), hi.max(p.x))
            });
        for p in self.points.iter_mut() {
            p.x = lo + hi - p.x;
        }
        self.points.reverse(); // keep the travel direction consistent after mirroring
    }

    pub fn save(&self) -> Result<String, String> {
        std::fs::create_dir_all(TRACK_DIR).map_err(|e| e.to_string())?;
        let name: String = self
            .file_name
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_')
            .collect();
        if name.is_empty() {
            return Err("give the track a name first".into());
        }
        let path = format!("{TRACK_DIR}/{name}.json");
        let text = serde_json::to_string_pretty(&self.points).map_err(|e| e.to_string())?;
        std::fs::write(&path, text).map_err(|e| format!("{path}: {e}"))?;
        Ok(path)
    }

    pub fn load(path: &str) -> Result<Vec<Vec2>, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))
    }
}

/// Names of `*.json` files in `dir`, sorted. Missing directory means no files.
pub fn list_json(dir: &str) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .map(|e| e.path().to_string_lossy().into_owned())
        .collect();
    v.sort();
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::track::Preset;

    #[test]
    fn insert_goes_between_the_nearest_pair() {
        let mut e = Editor {
            points: vec![
                v2(0.0, 0.0),
                v2(100.0, 0.0),
                v2(100.0, 100.0),
                v2(0.0, 100.0),
            ],
            ..Default::default()
        };
        e.insert_near(v2(50.0, -5.0));
        assert_eq!(e.points[1], v2(50.0, -5.0));
        assert_eq!(e.points.len(), 5);
    }

    #[test]
    fn cannot_delete_below_three_points() {
        let mut e = Editor {
            points: vec![v2(0.0, 0.0), v2(1.0, 0.0), v2(0.0, 1.0)],
            ..Default::default()
        };
        e.remove(0);
        assert_eq!(e.points.len(), 3);
    }

    #[test]
    fn revalidate_reports_bad_tracks_and_keeps_last_good_preview() {
        let mut e = Editor::default();
        e.open(Preset::Oval.control_points(), 96.0);
        assert!(e.preview.is_some() && e.error.is_none());
        e.points = vec![v2(0.0, 0.0), v2(10.0, 0.0), v2(5.0, 10.0)];
        e.revalidate(96.0);
        assert!(e.error.is_some());
        assert!(e.preview.is_some());
    }

    #[test]
    fn mirror_keeps_a_valid_track() {
        let mut e = Editor::default();
        e.open(Preset::GrandPrix.control_points(), 96.0);
        e.mirror_x();
        e.revalidate(96.0);
        assert!(e.error.is_none(), "{:?}", e.error);
    }
}
