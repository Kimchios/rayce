//! The eframe application: frame loop, input handling and the central world view.

use crate::brain::Brain;
use crate::config::{Config, Rules, TrackCfg, TrackKind, TrainingMode};
use crate::editor::Editor;
use crate::ladder::Ladder;
use crate::render::{self, Scene};
use crate::sim::{World, build_track};
use crate::view::{CamMode, Camera, ViewOpts};
use egui::{CentralPanel, Key, PointerButton, Sense};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Wall-clock budget for simulation steps inside one UI frame, so the window stays responsive.
const FRAME_BUDGET: Duration = Duration::from_millis(12);
const MAX_SPEED: f32 = 1024.0;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tab {
    Race,
    Car,
    Sensors,
    Evolution,
    Track,
    View,
}

impl Tab {
    pub const ALL: [Tab; 6] = [
        Tab::Race,
        Tab::Car,
        Tab::Sensors,
        Tab::Evolution,
        Tab::Track,
        Tab::View,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Tab::Race => "Race",
            Tab::Car => "Car",
            Tab::Sensors => "Sensors",
            Tab::Evolution => "Evolution",
            Tab::Track => "Track",
            Tab::View => "View",
        }
    }
}

pub struct Run {
    pub paused: bool,
    /// Simulated seconds per real second.
    pub speed: f32,
    /// Ignore `speed` and simulate as fast as the frame budget allows.
    pub turbo: bool,
    pub accum: f32,
    pub step_once: bool,
    /// Smoothed fixed steps per real second.
    pub sps: f32,
}

pub struct Shot {
    pub path: String,
    pub after: Duration,
    pub requested: bool,
}

pub struct LaunchOpts {
    pub dev: bool,
    pub editor: bool,
    pub speed: f32,
    pub turbo: bool,
    pub shot: Option<(String, f32)>,
}

/// A rolling record of the selected car, for the inspector's plots.
#[derive(Default)]
pub struct Telemetry {
    car: Option<usize>,
    last_age: f32,
    /// (car age s, speed km/h, forward g, sideways g, gas, brake, steer)
    pub samples: std::collections::VecDeque<[f32; 7]>,
}

impl Telemetry {
    /// Seconds of history kept.
    const SPAN: f32 = 20.0;

    /// Add the car's current state; starts over when the selection changes or the car respawns.
    pub fn record(&mut self, car: Option<&crate::car::Car>) {
        let Some(car) = car else {
            self.samples.clear();
            self.car = None;
            return;
        };
        if self.car != Some(car.id) || car.age < self.last_age {
            self.samples.clear();
            self.car = Some(car.id);
        }
        if car.age == self.last_age && !self.samples.is_empty() {
            return;
        }
        self.last_age = car.age;
        let g = crate::physics::GRAVITY;
        self.samples.push_back([
            car.age,
            car.speed() * crate::physics::METERS_PER_UNIT * 3.6,
            car.chassis.ax / g,
            car.chassis.ay / g,
            car.gas,
            car.brake,
            car.steer,
        ]);
        while self
            .samples
            .front()
            .is_some_and(|s| car.age - s[0] > Self::SPAN)
        {
            self.samples.pop_front();
        }
    }
}

/// A car driven from the keyboard, racing on the same track and physics as the population.
pub struct Player {
    pub car: crate::car::Car,
    /// Steering, gas and brake from the keys, eased in so a tap isn't a jolt.
    pub controls: [f32; 3],
    /// Seconds the car has been out (crashed, stalled or finished) before it respawns.
    pub out_for: f32,
    pub best_lap: Option<f32>,
}

impl Player {
    fn new(world: &World) -> Player {
        let brain = Brain::new(vec![1, 2], vec![0.0; 4]); // never used: the keys drive
        Player {
            car: crate::car::Car::new(usize::MAX, brain, &world.track, world.io.rays),
            controls: [0.0; 3],
            out_for: 0.0,
            best_lap: None,
        }
    }
}

pub struct App {
    pub cfg: Config,
    pub world: World,
    /// Track settings the running world was built from; differs while the user is mid-edit.
    pub applied_track: TrackCfg,
    /// Scoring rules the current records were set under.
    applied_rules: Rules,
    pub track_error: Option<String>,
    pub view: ViewOpts,
    pub cam: Camera,
    pub run: Run,
    pub selected: Option<usize>,
    pub follow_leader: bool,
    pub dev: bool,
    pub tab: Tab,
    pub editor: Editor,
    pub ladder: Ladder,
    pub toast: Option<(String, Instant)>,
    pub brain_files: Vec<String>,
    pub config_files: Vec<String>,
    pub track_files: Vec<String>,
    pub frame_ms: f32,
    pub telemetry: Telemetry,
    pub player: Option<Player>,
    fit_once: bool,
    started: Instant,
    shot: Option<Shot>,
}

pub fn run_gui(cfg: Config, world: World, opts: LaunchOpts) -> Result<(), String> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Rayce")
            .with_inner_size([1600.0, 950.0])
            .with_min_inner_size([960.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native(
        "Rayce",
        options,
        Box::new(move |cc| Ok(Box::new(App::new(cc, cfg, world, opts)))),
    )
    .map_err(|e| e.to_string())
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>, cfg: Config, world: World, opts: LaunchOpts) -> App {
        cc.egui_ctx.set_visuals(egui::Visuals::dark());
        cc.egui_ctx.global_style_mut(|s| {
            s.spacing.slider_width = 150.0;
            s.spacing.item_spacing = egui::vec2(8.0, 6.0);
        });
        let ladder = Ladder::new(cfg.track.width);
        let mut app = App {
            applied_track: cfg.track.clone(),
            applied_rules: cfg.rules(),
            cfg,
            world,
            track_error: None,
            view: ViewOpts::default(),
            cam: Camera::default(),
            run: Run {
                paused: false,
                speed: opts.speed.clamp(0.1, MAX_SPEED),
                turbo: opts.turbo,
                accum: 0.0,
                step_once: false,
                sps: 0.0,
            },
            selected: None,
            follow_leader: true,
            dev: opts.dev,
            tab: Tab::Race,
            editor: Editor::default(),
            ladder,
            toast: None,
            brain_files: crate::editor::list_json("brains"),
            config_files: crate::editor::list_json("configs"),
            track_files: crate::editor::list_json(crate::editor::TRACK_DIR),
            frame_ms: 16.0,
            telemetry: Telemetry::default(),
            player: None,
            fit_once: false,
            started: Instant::now(),
            shot: opts.shot.map(|(path, secs)| Shot {
                path,
                after: Duration::from_secs_f32(secs),
                requested: false,
            }),
        };
        if opts.editor {
            app.open_editor();
        }
        app
    }

    pub fn toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
    }

    /// The car the camera, dashboard and inspector look at: yours while you drive.
    pub fn selected_car(&self) -> Option<&crate::car::Car> {
        match &self.player {
            Some(p) => Some(&p.car),
            None => self.selected.and_then(|i| self.world.cars.get(i)),
        }
    }

    pub fn toggle_player(&mut self) {
        self.player = match self.player {
            Some(_) => None,
            None => {
                self.cam.mode = CamMode::Follow;
                self.run.turbo = false;
                self.run.speed = 1.0;
                self.toast("You're driving: arrows or WASD. P to stop.");
                Some(Player::new(&self.world))
            }
        };
    }

    /// Read the keys into the player's controls.
    fn player_keys(&mut self, ctx: &egui::Context, dt: f32) {
        let Some(p) = self.player.as_mut() else {
            return;
        };
        let held = |keys: [Key; 2]| ctx.input(|i| keys.iter().any(|&k| i.key_down(k)));
        let typing = ctx.egui_wants_keyboard_input();
        let on = |keys| if !typing && held(keys) { 1.0 } else { 0.0 };
        // screen y grows downward, so a growing heading turns right
        let steer = on([Key::ArrowRight, Key::D]) - on([Key::ArrowLeft, Key::A]);
        let target = [
            steer,
            on([Key::ArrowUp, Key::W]),
            on([Key::ArrowDown, Key::S]),
        ];
        for (c, t) in p.controls.iter_mut().zip(target) {
            *c += (t - *c) * (dt * 8.0).min(1.0);
        }
    }

    /// True when the network the cars run no longer matches the sensor and network settings.
    pub fn shape_dirty(&self) -> bool {
        self.world.io != self.cfg.layout()
            || self.world.cars.first().is_some_and(|c| {
                c.brain.layers != self.cfg.layers() || c.brain.activation != self.cfg.evo.activation
            })
    }

    /// Replace all settings from a file. A different network shape starts a fresh population.
    pub fn load_config_file(&mut self, path: &str) {
        match Config::load(path) {
            Ok(cfg) => {
                self.cfg = cfg;
                if self.shape_dirty() {
                    self.world.reset_population(&self.cfg);
                }
                self.toast(format!("loaded {path}"));
            }
            Err(e) => self.toast(e),
        }
    }

    pub fn load_brain(&mut self, path: &str) {
        match Brain::load(path) {
            Ok(b) => {
                b.io().apply_to(&mut self.cfg.sensors);
                self.cfg.evo.hidden = b.layers[1..b.layers.len() - 1].to_vec();
                self.cfg.evo.activation = b.activation;
                self.world.seed_with(&b, &self.cfg);
                self.toast(format!("loaded {path}"));
            }
            Err(e) => self.toast(format!("could not load brain: {e}")),
        }
    }

    pub fn save_brain(&mut self, brain: &Brain, tag: &str) {
        let _ = std::fs::create_dir_all("brains");
        let name: String = self
            .world
            .track
            .name
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        let path = format!("brains/{name}-{tag}-g{}.json", self.world.evo.generation);
        // always save what the inputs and outputs mean, so the brain loads into the right setup
        let brain = Brain {
            layout: Some(brain.io()),
            ..brain.clone()
        };
        match brain.save(&path) {
            Ok(()) => {
                self.brain_files = crate::editor::list_json("brains");
                self.toast(format!("saved {path}"));
            }
            Err(e) => self.toast(e),
        }
    }

    fn advance(&mut self, dt: f32) {
        let started = Instant::now();
        let mut steps = 0u32;
        if self.editor.active {
            // the road is being edited; the world is frozen until the user is done
        } else if self.run.paused {
            if std::mem::take(&mut self.run.step_once) {
                self.step_world();
                steps = 1;
            }
        } else if self.run.turbo {
            while started.elapsed() < FRAME_BUDGET {
                self.step_world();
                steps += 1;
            }
        } else {
            self.run.accum += dt * 60.0 * self.run.speed;
            let want = self.run.accum.floor();
            self.run.accum -= want;
            for _ in 0..want as u32 {
                self.step_world();
                steps += 1;
                if started.elapsed() > FRAME_BUDGET {
                    self.run.accum = 0.0; // can't keep up; drop the backlog instead of spiralling
                    break;
                }
            }
        }
        self.run.sps += (steps as f32 / dt.max(1e-3) - self.run.sps) * 0.1;
    }

    fn step_world(&mut self) {
        self.world.step(&self.cfg);
        if let Some(p) = self.player.as_mut() {
            let realistic = self.cfg.car.physics == crate::config::PhysicsModel::Realistic;
            let veh = realistic.then(|| crate::physics::Vehicle::new(&self.cfg));
            p.car
                .step_manual(&self.world.track, &self.cfg, veh.as_ref(), p.controls);
            if let Some(lap) = p.car.laps.event {
                p.best_lap = Some(p.best_lap.map_or(lap, |b: f32| b.min(lap)));
            }
            if !p.car.is_alive() {
                p.out_for += crate::car::DT;
                if p.out_for > 1.5 {
                    let best = p.best_lap;
                    *p = Player::new(&self.world);
                    p.best_lap = best;
                }
            }
        }
        if self.world.generation_ended && self.cfg.race.endless {
            self.ladder_epoch();
        }
    }

    /// Called at the end of every epoch in endless mode.
    fn ladder_epoch(&mut self) {
        self.ladder.track_base_width(self.cfg.track.width);
        let finished = self.world.evo.history.last().map_or(0, |s| s.finished);
        let record = self.world.best_lap;
        let mastered = self.ladder.epoch(
            record,
            finished,
            self.world.cars.len(),
            self.cfg.race.endless_patience,
        );
        if mastered {
            self.advance_track();
        }
    }

    /// Move to the next, harder random track. The brains come along.
    pub fn advance_track(&mut self) {
        let record = self.world.best_lap;
        let (kind, width) = self.ladder.next_track();
        let detail = match &kind {
            TrackKind::Random { complexity, .. } => {
                format!("complexity {complexity:.2}, width {width:.0}")
            }
            _ => String::new(),
        };
        self.cfg.track.kind = kind;
        self.cfg.track.width = width;
        let mastered = record.map_or(String::new(), |t| {
            format!("Track mastered, best lap {t:.2}s. ")
        });
        self.toast(format!(
            "{mastered}Level {}: new track ({detail})",
            self.ladder.level
        ));
        self.rebuild_track();
    }

    /// Rebuild the track once the user has let go of the mouse after changing track settings.
    fn sync_track(&mut self, ctx: &egui::Context) {
        if self.cfg.track == self.applied_track || ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        self.rebuild_track();
    }

    /// Once the user lets go of the mouse, drop records and per-car bests that were set under
    /// different scoring rules, so they can't block every new result.
    fn sync_rules(&mut self, ctx: &egui::Context) {
        let rules = self.cfg.rules();
        if rules == self.applied_rules || ctx.input(|i| i.pointer.any_down()) {
            return;
        }
        self.applied_rules = rules;
        self.world.rules_changed();
        self.toast("Race settings changed: records reset, brains kept");
    }

    /// Build the track from the current settings and drop the cars onto it.
    fn rebuild_track(&mut self) {
        self.applied_rules = self.cfg.rules();
        self.applied_track = self.cfg.track.clone();
        self.ladder.reset_progress();
        match build_track(&self.cfg) {
            Ok(track) => {
                self.world.set_track(track);
                self.track_error = None;
            }
            Err(e) => self.track_error = Some(e),
        }
    }

    fn shortcuts(&mut self, ctx: &egui::Context) {
        if ctx.egui_wants_keyboard_input() {
            return;
        }
        let (space, f1, restart, turbo, fit, step, drive) = ctx.input(|i| {
            (
                i.key_pressed(Key::Space),
                i.key_pressed(Key::F1),
                i.key_pressed(Key::R),
                i.key_pressed(Key::T),
                i.key_pressed(Key::F),
                i.key_pressed(Key::Period),
                i.key_pressed(Key::P),
            )
        });
        if drive {
            self.toggle_player();
        }
        if space {
            self.run.paused = !self.run.paused;
        }
        if f1 {
            self.dev = !self.dev;
        }
        if restart {
            self.world.restart_generation(&self.cfg);
        }
        if turbo {
            self.run.turbo = !self.run.turbo;
        }
        if fit {
            self.cam.mode = CamMode::Fit;
        }
        if step && self.run.paused {
            self.run.step_once = true;
        }
    }

    fn screenshot_tick(&mut self, ctx: &egui::Context) {
        let Some(shot) = self.shot.as_mut() else {
            return;
        };
        if shot.requested || self.started.elapsed() < shot.after {
            return;
        }
        shot.requested = true;
        let path = shot.path.clone();
        println!(
            "frame {:.1} ms ({:.0} fps), {:.0} sim steps/s, turbo {}",
            self.frame_ms,
            1000.0 / self.frame_ms,
            self.run.sps,
            self.run.turbo
        );
        ctx.request_screenshot(move |img: Arc<egui::ColorImage>| {
            let [w, h] = img.resolution();
            let bytes: Vec<u8> = img.pixels().iter().flat_map(|p| p.to_array()).collect();
            match image::save_buffer(&path, &bytes, w as u32, h as u32, image::ColorType::Rgba8) {
                Ok(()) => println!("saved screenshot to {path}"),
                Err(e) => eprintln!("screenshot failed: {e}"),
            }
            std::process::exit(0);
        });
    }

    pub fn open_editor(&mut self) {
        let points = match &self.cfg.track.kind {
            crate::config::TrackKind::Custom(p) => p.clone(),
            _ => self.world.track.control.clone(),
        };
        self.editor.open(points, self.cfg.track.width);
        self.tab = Tab::Track;
        self.fit_once = true;
    }

    fn world_input(&mut self, resp: &egui::Response, rect: egui::Rect) {
        if let (true, Some(hover)) = (resp.hovered(), resp.hover_pos()) {
            let scroll = resp.ctx.input(|i| i.smooth_scroll_delta.y);
            if scroll != 0.0 {
                self.cam.zoom_at(rect, hover, (scroll * 0.0022).exp());
            }
        }
        let panning = resp.dragged_by(PointerButton::Middle);

        if self.editor.active {
            let cam = self.cam;
            self.editor.hovered = resp
                .hover_pos()
                .and_then(|p| self.editor.handle_at(&cam, rect, p));
            if resp.drag_started_by(PointerButton::Primary) {
                self.editor.drag = resp
                    .interact_pointer_pos()
                    .and_then(|p| self.editor.handle_at(&cam, rect, p));
            }
            match (self.editor.drag, resp.interact_pointer_pos()) {
                (Some(i), Some(p)) if resp.dragged() => {
                    self.editor.points[i] = cam.to_world(rect, p);
                    self.editor.revalidate(self.cfg.track.width);
                }
                (None, _) if panning || resp.dragged_by(PointerButton::Primary) => {
                    self.cam.pan(resp.drag_delta())
                }
                _ => {}
            }
            if resp.drag_stopped() {
                self.editor.drag = None;
            }
            if let (true, None, Some(p)) = (
                resp.clicked_by(PointerButton::Primary),
                self.editor.hovered,
                resp.interact_pointer_pos(),
            ) {
                self.editor.insert_near(cam.to_world(rect, p));
                self.editor.revalidate(self.cfg.track.width);
            }
            if let (true, Some(i)) = (resp.secondary_clicked(), self.editor.hovered) {
                self.editor.remove(i);
                self.editor.revalidate(self.cfg.track.width);
            }
            return;
        }

        if panning || resp.dragged_by(PointerButton::Primary) {
            self.cam.pan(resp.drag_delta());
        }
        if let (true, Some(p)) = (resp.clicked(), resp.interact_pointer_pos()) {
            let cam = self.cam;
            let nearest = self
                .world
                .cars
                .iter()
                .map(|c| (c.id, cam.to_screen(rect, c.pos).distance(p)))
                .filter(|&(_, d)| d < 20.0)
                .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
            if let Some((id, _)) = nearest {
                self.selected = Some(id);
                self.follow_leader = false;
            }
        }
    }

    fn world_view(&mut self, ui: &mut egui::Ui, dt: f32) {
        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = resp.rect;
        let painter = painter.with_clip_rect(rect);
        self.world_input(&resp, rect);

        if self.follow_leader && !self.editor.active && self.player.is_none() {
            self.selected = self.world.leader();
        }
        // lowering the population removes cars; don't keep pointing at one that is gone
        if self.selected.is_some_and(|i| i >= self.world.cars.len()) {
            self.selected = None;
        }
        let follow = self.selected_car().map(|c| c.pos);
        let selected = self.selected.and_then(|i| self.world.cars.get(i));
        self.telemetry.record(selected);
        let track = match (&self.editor.preview, self.editor.active) {
            (Some(t), true) => t,
            _ => &self.world.track,
        };
        if std::mem::take(&mut self.fit_once) {
            let mode = self.cam.mode;
            self.cam.mode = CamMode::Fit;
            self.cam.update(rect, track, None, dt);
            self.cam.mode = if mode == CamMode::Follow {
                CamMode::Follow
            } else {
                CamMode::Free
            };
        } else {
            self.cam.update(rect, track, follow, dt);
        }

        let scene = Scene {
            painter: &painter,
            rect,
            cam: self.cam,
        };
        render::draw_background(&scene, self.dev);
        if self.cfg.race.walls == crate::config::Walls::Runoff && !self.editor.active {
            render::draw_runoff(&scene, track, self.cfg.race.runoff_width);
        }
        render::draw_track(&scene, track, &self.view);
        let realistic = self.cfg.car.physics == crate::config::PhysicsModel::Realistic;
        self.world.record_skids = self.view.skids && realistic;
        if self.view.skids && !self.editor.active {
            let width = 0.3 / crate::physics::METERS_PER_UNIT;
            render::draw_skids(&scene, self.world.skids.iter(), width);
        }

        if self.editor.active {
            render::draw_editor_points(
                &scene,
                &self.editor.points,
                self.editor.hovered,
                self.editor.error.is_some(),
            );
            let mut lines = vec![
                "TRACK EDITOR".to_string(),
                "click: add point   drag: move   right-click: delete".to_string(),
            ];
            if let Some(e) = &self.editor.error {
                lines.push(format!("invalid: {e}"));
            }
            render::draw_hud(&scene, &lines);
            return;
        }

        if self.view.racing_line {
            render::draw_racing_line(&scene, &self.world, &self.cfg);
        }
        if self.view.ghost {
            render::draw_ghost(&scene, &self.world, &self.cfg);
        }
        if self.view.trail
            && let Some(car) = self.selected_car()
        {
            render::draw_trail(&scene, car);
        }
        render::draw_cars(&scene, &self.world, &self.cfg, &self.view, self.selected);
        if let Some(p) = &self.player {
            render::draw_player(&scene, &p.car, &self.cfg);
        }
        if self.view.wheels
            && realistic
            && let Some(car) = self.selected_car()
        {
            let veh = crate::physics::Vehicle::new(&self.cfg);
            render::draw_wheels(&scene, car, &veh);
        }
        render::draw_sensors(&scene, &self.world, &self.cfg, &self.view, self.selected);
        if self.view.labels {
            render::draw_labels(&scene, &self.world);
        }
        if self.dev
            && let Some(car) = self.selected_car().filter(|c| c.is_alive())
        {
            render::draw_dev_overlay(&scene, &self.world, &self.cfg, &self.view, car);
        }
        if self.view.hud {
            render::draw_hud(&scene, &self.hud_lines());
        }
        if self.view.dashboard
            && let Some(car) = self.selected_car()
        {
            render::draw_dashboard(&scene, car, &self.cfg);
        }
    }

    fn hud_lines(&self) -> Vec<String> {
        let w = &self.world;
        let lap = |t: Option<f32>| t.map_or("-".to_string(), |t| format!("{t:.2}s"));
        let laps = format!(
            "fastest lap {} | this epoch {} | last epoch {}",
            lap(w.best_lap),
            lap(w.epoch_best_lap),
            lap(w.evo.history.last().and_then(|s| s.best_time))
        );
        let best = w.evo.best_ever.as_ref().map_or("-".to_string(), |c| {
            let run = c.lap_time.map_or("not finished".to_string(), |t| {
                format!("finished the race in {t:.2}s")
            });
            format!("{:.0} ({run}, epoch {})", c.fitness, c.generation)
        });
        let status = match w.mode {
            TrainingMode::Generational => format!(
                "generation {}   t {:.1}/{:.0}s   alive {}/{}",
                w.evo.generation,
                w.time,
                self.cfg.race.generation_time,
                w.alive_count(),
                w.cars.len()
            ),
            TrainingMode::Continuous => format!(
                "epoch {}   attempts {}   cars {}",
                w.evo.generation,
                w.episodes,
                w.cars.len()
            ),
        };
        let mut lines = vec![status, laps, format!("best run {best}")];
        if let Some(p) = &self.player {
            lines.push(format!(
                "YOU: lap {:.2}s | best {} | AI record {}",
                p.car.laps.current(p.car.age),
                lap(p.best_lap),
                lap(w.best_lap)
            ));
        }
        if self.cfg.race.endless {
            lines.push(format!(
                "endless level {} | {}/{} epochs without a faster lap",
                self.ladder.level,
                self.ladder.stale(),
                self.cfg.race.endless_patience
            ));
        }
        lines.push(format!(
            "{} | {:.0}u | {} rays | {:.0} steps/s{}",
            w.track.name,
            w.track.length,
            w.io.rays,
            self.run.sps,
            if self.run.paused { " | PAUSED" } else { "" }
        ));
        lines
    }
}

impl eframe::App for App {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        let dt = ctx.input(|i| i.stable_dt).clamp(1.0 / 240.0, 0.1);
        self.frame_ms += (dt * 1000.0 - self.frame_ms) * 0.05;

        self.cfg.sanitize();
        self.shortcuts(&ctx);
        self.player_keys(&ctx, dt);
        self.advance(dt);
        self.sync_track(&ctx);
        self.sync_rules(&ctx);

        self.top_bar(ui);
        if self.view.plots {
            self.bottom_panel(ui);
        }
        self.left_panel(ui);
        if self.dev {
            self.right_panel(ui);
        }
        CentralPanel::no_frame().show(ui, |ui| self.world_view(ui, dt));

        self.screenshot_tick(&ctx);
        ctx.request_repaint();
    }
}
