//! Camera and display options. Nothing here touches the simulation.

use crate::math::{Vec2, v2};
use crate::track::Track;
use egui::{Pos2, Rect, pos2};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CamMode {
    /// Whole track always in view.
    Fit,
    /// Glide after the selected car.
    Follow,
    /// Pan with drag, zoom with scroll.
    Free,
}

impl CamMode {
    pub const ALL: [CamMode; 3] = [CamMode::Fit, CamMode::Follow, CamMode::Free];
    pub fn label(self) -> &'static str {
        match self {
            CamMode::Fit => "Fit track",
            CamMode::Follow => "Follow car",
            CamMode::Free => "Free",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub center: Vec2,
    pub zoom: f32,
    pub mode: CamMode,
}

impl Default for Camera {
    fn default() -> Self {
        Camera {
            center: Vec2::ZERO,
            zoom: 0.5,
            mode: CamMode::Fit,
        }
    }
}

impl Camera {
    pub const MIN_ZOOM: f32 = 0.05;
    pub const MAX_ZOOM: f32 = 6.0;

    pub fn to_screen(self, rect: Rect, p: Vec2) -> Pos2 {
        let c = rect.center();
        pos2(
            c.x + (p.x - self.center.x) * self.zoom,
            c.y + (p.y - self.center.y) * self.zoom,
        )
    }

    pub fn to_world(self, rect: Rect, s: Pos2) -> Vec2 {
        let c = rect.center();
        v2(
            self.center.x + (s.x - c.x) / self.zoom,
            self.center.y + (s.y - c.y) / self.zoom,
        )
    }

    /// Per-frame camera update: fit the track, or glide toward `follow`.
    pub fn update(&mut self, rect: Rect, track: &Track, follow: Option<Vec2>, dt: f32) {
        match self.mode {
            CamMode::Fit => {
                let size = track.max - track.min;
                let margin = 1.08;
                self.center = (track.min + track.max) * 0.5;
                self.zoom = (rect.width() / (size.x * margin).max(1.0))
                    .min(rect.height() / (size.y * margin).max(1.0))
                    .clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
            }
            CamMode::Follow => {
                if let Some(p) = follow {
                    let k = 1.0 - (-6.0 * dt).exp();
                    self.center = self.center.lerp(p, k);
                }
            }
            CamMode::Free => {}
        }
    }

    /// Zoom keeping the world point under `cursor` fixed. Leaves Fit mode.
    pub fn zoom_at(&mut self, rect: Rect, cursor: Pos2, factor: f32) {
        let before = self.to_world(rect, cursor);
        self.zoom = (self.zoom * factor).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        let after = self.to_world(rect, cursor);
        self.center += before - after;
        if self.mode == CamMode::Fit {
            self.mode = CamMode::Free;
        }
    }

    pub fn pan(&mut self, delta_screen: egui::Vec2) {
        self.center -= v2(delta_screen.x, delta_screen.y) * (1.0 / self.zoom);
        if self.mode != CamMode::Free {
            self.mode = CamMode::Free;
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorView {
    Off,
    Selected,
    Top10,
    All,
}

impl SensorView {
    pub const ALL: [SensorView; 4] = [
        SensorView::Off,
        SensorView::Selected,
        SensorView::Top10,
        SensorView::All,
    ];
    pub fn label(self) -> &'static str {
        match self {
            SensorView::Off => "Off",
            SensorView::Selected => "Selected car",
            SensorView::Top10 => "Top 10 cars",
            SensorView::All => "All cars",
        }
    }
}

#[derive(Clone, Debug)]
pub struct ViewOpts {
    pub sensors: SensorView,
    /// Translucent field-of-view wedge on the selected car.
    pub wedge: bool,
    /// Dots where rays hit the road edge.
    pub hits: bool,
    pub show_dead: bool,
    /// Best-ever lap drawn as a speed-coloured line.
    pub racing_line: bool,
    pub ghost: bool,
    pub trail: bool,
    pub centerline: bool,
    pub checkpoints: bool,
    pub vectors: bool,
    pub collision: bool,
    pub labels: bool,
    pub hud: bool,
    pub plots: bool,
    /// Gauges for the selected car: speed, gear, revs, pedals, g-forces, tires.
    pub dashboard: bool,
    /// The selected car's wheels, steered and coloured by how much grip they use.
    pub wheels: bool,
    /// Marks left where tires slide.
    pub skids: bool,
}

impl Default for ViewOpts {
    fn default() -> Self {
        ViewOpts {
            sensors: SensorView::Top10,
            wedge: true,
            hits: true,
            show_dead: true,
            racing_line: true,
            ghost: true,
            trail: false,
            centerline: false,
            checkpoints: false,
            vectors: true,
            collision: true,
            labels: false,
            hud: true,
            plots: true,
            dashboard: true,
            wheels: true,
            skids: true,
        }
    }
}
