//! Side panels, top bar, plots and the network diagram.

use crate::app::{App, Tab};
use crate::car::Car;
use crate::config::*;
use crate::editor::{Editor, TRACK_DIR, list_json};
use crate::track::Preset;
use crate::view::{CamMode, SensorView};
use egui::{
    Align2, Button, Color32, ComboBox, DragValue, FontId, Panel, Pos2, RichText, ScrollArea, Sense,
    Slider, Stroke, Ui, vec2,
};
use egui_plot::{Legend, Line, Plot};
use std::time::Duration;

const ORANGE: Color32 = Color32::from_rgb(255, 160, 60);
const BLUE: Color32 = Color32::from_rgb(80, 150, 255);
const NODE_OFF: Color32 = Color32::from_rgb(50, 54, 64);

/// A slider whose number box accepts any value, not just ones inside the slider's range.
/// `Config::sanitize` is what actually bounds the settings.
fn free_slider<N: egui::emath::Numeric>(
    value: &mut N,
    range: std::ops::RangeInclusive<N>,
) -> Slider<'_> {
    Slider::new(value, range).clamping(egui::SliderClamping::Never)
}

fn heading(ui: &mut Ui, text: &str) {
    ui.add_space(4.0);
    ui.label(RichText::new(text).strong());
}

fn note(ui: &mut Ui, text: &str) {
    ui.label(RichText::new(text).small().weak());
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let l = |x: u8, y: u8| (x as f32 + (y as f32 - x as f32) * t.clamp(0.0, 1.0)) as u8;
    Color32::from_rgb(l(a.r(), b.r()), l(a.g(), b.g()), l(a.b(), b.b()))
}

fn activation_color(a: f32) -> Color32 {
    lerp_color(NODE_OFF, if a >= 0.0 { ORANGE } else { BLUE }, a.abs())
}

impl App {
    pub fn top_bar(&mut self, ui: &mut Ui) {
        Panel::top("top").show(ui, |ui| {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("RAYCE").strong().size(16.0));
                ui.separator();
                if ui
                    .button(if self.run.paused { "Play" } else { "Pause" })
                    .on_hover_text("Space")
                    .clicked()
                {
                    self.run.paused = !self.run.paused;
                }
                if ui
                    .add_enabled(self.run.paused, Button::new("Step"))
                    .on_hover_text("'.' while paused")
                    .clicked()
                {
                    self.run.step_once = true;
                }
                ui.separator();
                ui.add_enabled(
                    !self.run.turbo,
                    free_slider(&mut self.run.speed, 0.1..=256.0)
                        .logarithmic(true)
                        .text("speed")
                        .suffix("x"),
                );
                ui.checkbox(&mut self.run.turbo, "Turbo")
                    .on_hover_text("Simulate as fast as the frame budget allows (T)");
                ui.separator();
                let restart = if self.cfg.race.mode == TrainingMode::Continuous {
                    "Restart cars"
                } else {
                    "Restart generation"
                };
                if ui.button(restart).on_hover_text("R").clicked() {
                    self.world.restart_generation(&self.cfg);
                }
                if ui
                    .button("New population")
                    .on_hover_text("Forget everything and start from random brains")
                    .clicked()
                {
                    self.world.reset_population(&self.cfg);
                }
                if self.shape_dirty() {
                    let apply =
                        Button::new(RichText::new("Apply network change").color(Color32::BLACK))
                            .fill(ORANGE);
                    if ui
                        .add(apply)
                        .on_hover_text(
                            "Ray count or hidden layers changed: needs a fresh population",
                        )
                        .clicked()
                    {
                        self.world.reset_population(&self.cfg);
                    }
                }
                ui.separator();
                ui.checkbox(&mut self.dev, "Developer mode")
                    .on_hover_text("F1");
                if let Some((msg, at)) = &self.toast
                    && at.elapsed() < Duration::from_secs(5)
                {
                    ui.separator();
                    ui.label(RichText::new(msg).color(ORANGE));
                }
            });
        });
    }

    pub fn left_panel(&mut self, ui: &mut Ui) {
        Panel::left("left")
            .default_size(340.0)
            .size_range(280.0..=560.0)
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for t in Tab::ALL {
                        ui.selectable_value(&mut self.tab, t, t.label());
                    }
                });
                ui.separator();
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| match self.tab {
                        Tab::Race => self.tab_race(ui),
                        Tab::Car => self.tab_car(ui),
                        Tab::Sensors => self.tab_sensors(ui),
                        Tab::Evolution => self.tab_evolution(ui),
                        Tab::Track => self.tab_track(ui),
                        Tab::View => self.tab_view(ui),
                    });
            });
    }

    fn tab_race(&mut self, ui: &mut Ui) {
        heading(ui, "Training");
        ui.horizontal(|ui| {
            for m in TrainingMode::ALL {
                ui.selectable_value(&mut self.cfg.race.mode, m, m.label());
            }
        });
        note(ui, self.cfg.race.mode.blurb());
        let continuous = self.cfg.race.mode == TrainingMode::Continuous;

        heading(ui, "Endless mode");
        ui.checkbox(
            &mut self.cfg.race.endless,
            "Move to a harder track once this one is mastered",
        )
        .on_hover_text(
            "When the best lap stops getting meaningfully faster, the cars get a new random track with more bends and a narrower road. Their brains carry over, so they have to get smarter.",
        );
        ui.add_enabled(
            self.cfg.race.endless,
            free_slider(&mut self.cfg.race.endless_patience, 5..=1000)
                .text("epochs without a faster lap"),
        );
        note(
            ui,
            &format!(
                "level {}   {}/{} epochs without a faster lap",
                self.ladder.level,
                self.ladder.stale(),
                self.cfg.race.endless_patience
            ),
        );
        if ui.button("Next track now").clicked() {
            self.advance_track();
        }

        let r = &mut self.cfg.race;
        heading(ui, "Population");
        ui.add(
            free_slider(&mut r.population, 2..=5000)
                .logarithmic(true)
                .text("cars"),
        );
        note(
            ui,
            if continuous {
                "Cars are added or removed right away."
            } else {
                "Takes effect at the next generation."
            },
        );
        ui.add(
            free_slider(&mut r.generation_time, 5.0..=600.0)
                .suffix(" s")
                .text(if continuous {
                    "time limit per attempt"
                } else {
                    "generation time"
                }),
        );
        ui.add(
            free_slider(&mut r.stagnation_time, 0.0..=60.0)
                .suffix(" s")
                .text("stall timeout"),
        )
        .on_hover_text("Cars that stop making progress for this long are removed. 0 disables.");
        ui.add(free_slider(&mut r.laps, 1..=20).text("laps to finish"));
        let mut reseed = false;
        ui.horizontal(|ui| {
            ui.label("seed");
            ui.add(DragValue::new(&mut r.seed));
            reseed = ui.button("New population").clicked();
        });
        if reseed {
            self.world.evo = crate::evolution::Evolution::new(self.cfg.race.seed);
            self.world.reset_population(&self.cfg);
        }

        heading(ui, "Fitness");
        let r = &mut self.cfg.race;
        ui.add(free_slider(&mut r.finish_bonus, 0.0..=10.0).text("finish bonus"))
            .on_hover_text("Added once a car completes the race, as a multiple of track length.");
        ui.add(free_slider(&mut r.speed_bonus, 0.0..=20.0).text("speed bonus"))
            .on_hover_text("Extra reward for finishing earlier: scales with the time left. Higher = fastest line wins harder.");

        heading(ui, "Files");
        ui.horizontal(|ui| {
            if ui.button("Save config").clicked() {
                match self.cfg.save("rayce.json") {
                    Ok(()) => self.toast("saved rayce.json"),
                    Err(e) => self.toast(e),
                }
            }
            if ui.button("Load config").clicked() {
                self.load_config_file("rayce.json");
            }
        });
        let mut preset = None;
        ComboBox::from_id_salt("load_preset")
            .selected_text("Load preset config...")
            .show_ui(ui, |ui| {
                for f in &self.config_files {
                    if ui.selectable_label(false, f).clicked() {
                        preset = Some(f.clone());
                    }
                }
            });
        if let Some(f) = preset {
            self.load_config_file(&f);
        }
        let champ = self.world.evo.best_ever.as_ref().map(|c| c.brain.clone());
        ui.horizontal(|ui| {
            if ui
                .add_enabled(champ.is_some(), Button::new("Save best brain"))
                .clicked()
                && let Some(b) = &champ
            {
                self.save_brain(b, "best");
            }
            if ui.button("Refresh lists").clicked() {
                self.brain_files = list_json("brains");
                self.config_files = list_json("configs");
            }
        });
        let mut pick = None;
        ComboBox::from_id_salt("load_brain")
            .selected_text("Load brain...")
            .show_ui(ui, |ui| {
                for f in &self.brain_files {
                    if ui.selectable_label(false, f).clicked() {
                        pick = Some(f.clone());
                    }
                }
            });
        if let Some(f) = pick {
            self.load_brain(&f);
        }
    }

    fn tab_car(&mut self, ui: &mut Ui) {
        let c = &mut self.cfg.car;
        heading(ui, "Performance");
        ui.add(free_slider(&mut c.max_speed, 80.0..=2000.0).text("top speed"));
        ui.add(free_slider(&mut c.accel, 40.0..=2000.0).text("acceleration"));
        ui.add(free_slider(&mut c.brake, 40.0..=4000.0).text("braking"));
        heading(ui, "Handling");
        ui.add(free_slider(&mut c.turn_rate, 0.4..=12.0).text("turn rate"));
        ui.add(
            free_slider(&mut c.grip, 0.5..=100.0)
                .logarithmic(true)
                .text("grip"),
        )
        .on_hover_text("How fast sideways velocity is killed. Low = drifty, high = on rails.");
        ui.add(free_slider(&mut c.response, 2.0..=100.0).text("input response"))
            .on_hover_text("How quickly steering and throttle follow the network's output.");
        heading(ui, "Body");
        ui.add(free_slider(&mut c.length, 12.0..=120.0).text("length"));
        ui.add(free_slider(&mut c.width, 6.0..=60.0).text("width"));
        note(ui, "Collision uses a circle of 30% of the car length.");
        ui.add_space(6.0);
        if ui.button("Reset to defaults").clicked() {
            self.cfg.car = CarCfg::default();
        }
    }

    fn tab_sensors(&mut self, ui: &mut Ui) {
        let s = &mut self.cfg.sensors;
        heading(ui, "Ray sensors");
        ui.add(free_slider(&mut s.rays, 1..=200).text("rays"));
        if self.shape_dirty() {
            ui.label(
                RichText::new(
                    "Network shape changed: click 'Apply network change' in the top bar.",
                )
                .color(ORANGE),
            );
        }
        let s = &mut self.cfg.sensors;
        ui.add(
            free_slider(&mut s.fov_deg, 20.0..=360.0)
                .suffix(" deg")
                .text("field of view"),
        );
        ui.add(free_slider(&mut s.range, 60.0..=2000.0).text("range"));
        note(
            ui,
            "Inputs to the network: one distance per ray, plus forward speed and sideways slip.",
        );
        ui.add_space(6.0);
        if ui.button("Reset sensors").clicked() {
            self.cfg.sensors = SensorCfg::default();
        }
    }

    fn tab_evolution(&mut self, ui: &mut Ui) {
        heading(ui, "Brain");
        let mut remove = None;
        for (i, h) in self.cfg.evo.hidden.iter_mut().enumerate() {
            ui.horizontal(|ui| {
                ui.label(format!("hidden layer {}", i + 1));
                ui.add(
                    DragValue::new(h)
                        .range(1..=crate::config::limits::MAX_NEURONS)
                        .suffix(" neurons"),
                );
                if ui.small_button("remove").clicked() {
                    remove = Some(i);
                }
            });
        }
        if let Some(i) = remove {
            self.cfg.evo.hidden.remove(i);
        }
        if ui
            .add_enabled(
                self.cfg.evo.hidden.len() < crate::config::limits::MAX_HIDDEN_LAYERS,
                Button::new("Add hidden layer"),
            )
            .clicked()
        {
            self.cfg.evo.hidden.push(8);
        }
        let layers = self.cfg.layers();
        note(
            ui,
            &format!(
                "network {:?}  ({} parameters)",
                layers,
                crate::brain::Brain::param_count(&layers)
            ),
        );
        if self.shape_dirty() {
            ui.label(
                RichText::new(
                    "Network shape changed: click 'Apply network change' in the top bar.",
                )
                .color(ORANGE),
            );
        }

        let continuous = self.cfg.race.mode == TrainingMode::Continuous;
        if continuous {
            note(
                ui,
                "Continuous: selection and crossover are used when the weakest drivers get replaced. Strength is each car's starting step size; every car then adapts its own.",
            );
        }
        let e = &mut self.cfg.evo;
        heading(ui, "Selection");
        ComboBox::from_id_salt("selection")
            .selected_text(e.selection.label())
            .show_ui(ui, |ui| {
                for s in Selection::ALL {
                    ui.selectable_value(&mut e.selection, s, s.label());
                }
            });
        match e.selection {
            Selection::Tournament => {
                ui.add(free_slider(&mut e.tournament_size, 1..=100).text("tournament size"));
            }
            Selection::Truncation => {
                ui.add(free_slider(&mut e.truncation_frac, 0.02..=1.0).text("top fraction"));
            }
            Selection::RankRoulette => {}
        }
        ui.add_enabled(
            !continuous,
            free_slider(&mut e.elitism, 0..=200).text("elites kept"),
        );
        ui.add(free_slider(&mut e.fresh_blood, 0.0..=1.0).text("fresh random brains"));

        heading(ui, "Crossover");
        ComboBox::from_id_salt("crossover")
            .selected_text(e.crossover.label())
            .show_ui(ui, |ui| {
                for c in Crossover::ALL {
                    ui.selectable_value(&mut e.crossover, c, c.label());
                }
            });
        ui.add_enabled(
            e.crossover != Crossover::None,
            free_slider(&mut e.crossover_rate, 0.0..=1.0).text("crossover rate"),
        );

        heading(ui, "Mutation");
        ui.add(free_slider(&mut e.mutation_rate, 0.0..=1.0).text("rate"))
            .on_hover_text("Chance each weight is perturbed.");
        ui.add(free_slider(&mut e.mutation_strength, 0.0..=5.0).text("strength"))
            .on_hover_text("Standard deviation of the perturbation.");
        ui.add_enabled(
            !continuous,
            free_slider(&mut e.mutation_spread, 0.0..=1.5).text("strength spread"),
        )
        .on_hover_text("Generational: each child gets the base strength times a random factor, so some children polish the line and some jump far.");
        ui.add_enabled(
            !continuous,
            egui::Checkbox::new(
                &mut e.adaptive,
                "Adaptive: boost mutation when progress stalls",
            ),
        );
        if continuous {
            ui.checkbox(&mut e.multiscale, "Mostly tiny tweaks, sometimes big jumps")
                .on_hover_text("Each attempt changes a random number of weights, from about two up to the mutation rate. Tiny tweaks keep a tuned driver driving; big ones escape ruts.");
            ui.checkbox(
                &mut e.gentle_children,
                "Replacements start as near-copies of good drivers",
            )
            .on_hover_text(
                "Off: replacements are heavy mutants of good drivers and mostly crash at first.",
            );
            ui.add(
                free_slider(&mut e.dry_attempts, 0..=1000).text("attempts stuck before replacing"),
            )
            .on_hover_text("A weak driver is only replaced after this many attempts in a row without improving. 0 replaces the weak group every epoch.");
            ui.add(free_slider(&mut e.cull_fraction, 0.0..=1.0).text("weak group size"))
                .on_hover_text("Once per epoch this share of the worst drivers is replaced by children of the best.");
        } else {
            note(
                ui,
                &format!(
                    "current strength multiplier: x{:.2}",
                    self.world.evo.strength_mult
                ),
            );
        }
        ui.add_space(6.0);
        if ui.button("Reset evolution settings").clicked() {
            self.cfg.evo = EvoCfg::default();
        }
    }

    fn tab_track(&mut self, ui: &mut Ui) {
        heading(ui, "Track");
        let kind = self.cfg.track.kind.clone();
        let (is_preset, is_random) = (
            matches!(kind, TrackKind::Preset(_)),
            matches!(kind, TrackKind::Random { .. }),
        );
        ui.horizontal(|ui| {
            if ui.selectable_label(is_preset, "Preset").clicked() && !is_preset {
                self.cfg.track.kind = TrackKind::Preset(Preset::Speedway);
            }
            if ui.selectable_label(is_random, "Random").clicked() && !is_random {
                self.cfg.track.kind = TrackKind::Random {
                    seed: 1,
                    complexity: 1.0,
                };
            }
            if ui.selectable_label(self.editor.active, "Editor").clicked() && !self.editor.active {
                self.open_editor();
            }
        });
        match &mut self.cfg.track.kind {
            TrackKind::Preset(p) => {
                ComboBox::from_id_salt("preset")
                    .selected_text(p.label())
                    .show_ui(ui, |ui| {
                        for q in Preset::ALL {
                            ui.selectable_value(p, q, q.label());
                        }
                    });
            }
            TrackKind::Random { seed, complexity } => {
                ui.horizontal(|ui| {
                    ui.label("seed");
                    ui.add(DragValue::new(seed));
                    if ui.button("Reroll").clicked() {
                        *seed = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(1, |d| u64::from(d.subsec_nanos()));
                    }
                });
                ui.add(free_slider(complexity, 0.2..=3.0).text("complexity"));
            }
            TrackKind::Custom(pts) => {
                note(ui, &format!("custom track, {} control points", pts.len()))
            }
        }
        ui.add(free_slider(&mut self.cfg.track.width, 50.0..=600.0).text("road width"));
        note(
            ui,
            "Track changes apply when you release the mouse. Evolved brains are kept.",
        );
        if let Some(e) = &self.track_error {
            ui.label(RichText::new(format!("Track not applied: {e}")).color(Color32::LIGHT_RED));
        }

        if self.editor.active {
            self.editor_controls(ui);
        }
    }

    fn editor_controls(&mut self, ui: &mut Ui) {
        ui.separator();
        heading(ui, "Track editor");
        note(
            ui,
            "Click the road loop to add a point, drag points to reshape, right-click a point to delete. Middle-drag or drag empty space to pan; scroll to zoom.",
        );
        ui.horizontal(|ui| {
            if ui.button("Reverse direction").clicked() {
                self.editor.reverse();
                self.editor.revalidate(self.cfg.track.width);
            }
            if ui.button("Mirror").clicked() {
                self.editor.mirror_x();
                self.editor.revalidate(self.cfg.track.width);
            }
        });
        let mut copy = None;
        ComboBox::from_id_salt("editor_preset")
            .selected_text("Start from preset...")
            .show_ui(ui, |ui| {
                for p in Preset::ALL {
                    if ui.selectable_label(false, p.label()).clicked() {
                        copy = Some(p);
                    }
                }
            });
        if let Some(p) = copy {
            self.editor.points = p.control_points();
            self.editor.revalidate(self.cfg.track.width);
        }
        ui.label(format!("{} control points", self.editor.points.len()));
        if let Some(e) = &self.editor.error {
            ui.label(RichText::new(format!("Invalid: {e}")).color(Color32::LIGHT_RED));
        }
        ui.horizontal(|ui| {
            let valid = self.editor.error.is_none();
            if ui
                .add_enabled(valid, Button::new("Use this track"))
                .clicked()
            {
                self.cfg.track.kind = TrackKind::Custom(self.editor.points.clone());
                self.editor.close();
            }
            if ui.button("Cancel").clicked() {
                self.editor.close();
            }
        });
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.editor.file_name).desired_width(120.0));
            if ui.button("Save").clicked() {
                match self.editor.save() {
                    Ok(p) => {
                        self.track_files = list_json(TRACK_DIR);
                        self.toast(format!("saved {p}"));
                    }
                    Err(e) => self.toast(e),
                }
            }
        });
        let mut pick = None;
        ComboBox::from_id_salt("load_track")
            .selected_text("Load saved track...")
            .show_ui(ui, |ui| {
                for f in &self.track_files {
                    if ui.selectable_label(false, f).clicked() {
                        pick = Some(f.clone());
                    }
                }
            });
        if let Some(f) = pick {
            match Editor::load(&f) {
                Ok(p) => {
                    self.editor.points = p;
                    self.editor.revalidate(self.cfg.track.width);
                }
                Err(e) => self.toast(e),
            }
        }
    }

    fn tab_view(&mut self, ui: &mut Ui) {
        heading(ui, "Camera");
        ui.horizontal(|ui| {
            for m in CamMode::ALL {
                ui.selectable_value(&mut self.cam.mode, m, m.label());
            }
        });
        note(
            ui,
            "Drag to pan, scroll to zoom, F to fit. Click a car to select it.",
        );
        if ui.button("Follow the leader").clicked() {
            self.follow_leader = true;
        }

        let v = &mut self.view;
        heading(ui, "Sensors");
        ComboBox::from_id_salt("sensor_view")
            .selected_text(v.sensors.label())
            .show_ui(ui, |ui| {
                for s in SensorView::ALL {
                    ui.selectable_value(&mut v.sensors, s, s.label());
                }
            });
        ui.checkbox(&mut v.wedge, "Field-of-view cone on the selected car");
        ui.checkbox(&mut v.hits, "Hit points");

        heading(ui, "Cars and track");
        ui.checkbox(&mut v.show_dead, "Show crashed cars");
        ui.checkbox(
            &mut v.racing_line,
            "Best lap racing line (coloured by speed)",
        );
        ui.checkbox(&mut v.ghost, "Ghost of the best lap");
        ui.checkbox(&mut v.trail, "Selected car trail");
        ui.checkbox(&mut v.labels, "Rank labels on the top 5");

        heading(ui, "Developer overlays");
        ui.checkbox(&mut v.vectors, "Velocity and heading vectors");
        ui.checkbox(&mut v.collision, "Collision circle and centerline link");
        ui.checkbox(&mut v.centerline, "Track centerline");
        ui.checkbox(&mut v.checkpoints, "Progress checkpoints");

        heading(ui, "Interface");
        ui.checkbox(&mut v.hud, "Heads-up text");
        ui.checkbox(&mut v.plots, "Fitness and lap-time plots");
    }

    pub fn right_panel(&mut self, ui: &mut Ui) {
        Panel::right("inspector")
            .default_size(320.0)
            .size_range(260.0..=520.0)
            .show(ui, |ui| {
                ui.label(RichText::new("Inspector").strong().size(15.0));
                ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        let Some(car) = self.selected_car().cloned() else {
                            note(ui, "Click a car to inspect it.");
                            return;
                        };
                        self.inspector(ui, &car);
                    });
            });
    }

    fn inspector(&mut self, ui: &mut Ui, car: &Car) {
        let cfg = &self.cfg;
        let track = &self.world.track;
        let goal = cfg.race.laps as f32 * track.length;
        let (mut follow, mut save) = (false, false);
        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Car #{}", car.id)).strong());
            ui.label(format!("{:?}", car.state));
            follow = ui.small_button("Follow leader").clicked();
            save = ui.small_button("Save brain").clicked();
        });
        heading(ui, "Telemetry");
        egui::Grid::new("telemetry")
            .num_columns(2)
            .spacing([14.0, 3.0])
            .show(ui, |ui| {
                let mut row = |k: &str, v: String| {
                    ui.label(RichText::new(k).weak());
                    ui.monospace(v);
                    ui.end_row();
                };
                row("speed", format!("{:.0} u/s", car.speed()));
                row(
                    "forward / sideways",
                    format!("{:.0} / {:+.0}", car.v_fwd, car.v_lat),
                );
                row("heading", format!("{:.0} deg", car.heading.to_degrees()));
                row(
                    "steer / throttle",
                    format!("{:+.2} / {:+.2}", car.steer, car.throttle),
                );
                row(
                    "progress",
                    format!(
                        "{:.1}%  ({:.0} / {:.0})",
                        car.progress / goal * 100.0,
                        car.progress,
                        goal
                    ),
                );
                row("track index", format!("{} / {}", car.idx, track.n()));
                row(
                    "lateral offset",
                    format!("{:+.1}", track.lateral_offset(car.pos, car.idx)),
                );
                row("age", format!("{:.2} s", car.age));
                row("fitness", format!("{:.0}", car.fitness(track, cfg)));
                row(
                    "laps done",
                    format!("{} / {}", car.laps.done, cfg.race.laps),
                );
                let lap = |t: Option<f32>| t.map_or("-".to_string(), |t| format!("{t:.2} s"));
                row("last lap", lap(car.laps.last));
                row("best lap", lap(car.laps.best));
                if let Some(t) = car.finish_time {
                    row("race time", format!("{t:.2} s"));
                }
            });

        if let Some(l) = self.world.lineage(car.id) {
            heading(ui, "Training (this car)");
            egui::Grid::new("lineage")
                .num_columns(2)
                .spacing([14.0, 3.0])
                .show(ui, |ui| {
                    let mut row = |k: &str, v: String| {
                        ui.label(RichText::new(k).weak());
                        ui.monospace(v);
                        ui.end_row();
                    };
                    row("attempts", format!("{}", l.attempts));
                    row(
                        "kept",
                        format!("{} ({:.0}%)", l.accepted, l.success_rate() * 100.0),
                    );
                    row("step size", format!("{:.3}", l.sigma));
                    row(
                        "best fitness",
                        if l.evaluated() {
                            format!("{:.0}", l.best_fitness)
                        } else {
                            "-".into()
                        },
                    );
                    row(
                        "best race time",
                        l.best_time.map_or("-".into(), |t| format!("{t:.2} s")),
                    );
                });
        }
        heading(ui, "Sensors");
        for (i, &d) in car.sensors.iter().enumerate() {
            bar(
                ui,
                &format!("ray {i}"),
                d,
                false,
                crate::render::proximity_color(d, 255),
            );
        }
        heading(ui, "Outputs");
        if let Some(out) = car.acts.last() {
            bar(ui, "steer", out[0], true, ORANGE);
            bar(ui, "throttle", out[1], true, ORANGE);
        }
        heading(ui, "Network");
        network_diagram(ui, car, cfg.sensors.rays);

        heading(ui, "Performance");
        egui::Grid::new("perf")
            .num_columns(2)
            .spacing([14.0, 3.0])
            .show(ui, |ui| {
                let mut row = |k: &str, v: String| {
                    ui.label(RichText::new(k).weak());
                    ui.monospace(v);
                    ui.end_row();
                };
                row(
                    "frame",
                    format!(
                        "{:.1} ms ({:.0} fps)",
                        self.frame_ms,
                        1000.0 / self.frame_ms
                    ),
                );
                row("sim steps/s", format!("{:.0}", self.run.sps));
                row(
                    "cars alive",
                    format!("{} / {}", self.world.alive_count(), self.world.cars.len()),
                );
                row(
                    "rays per step",
                    format!("{}", self.world.alive_count() * self.world.rays),
                );
                row("track points", format!("{}", track.n()));
            });

        if follow {
            self.follow_leader = true;
        }
        if save {
            self.save_brain(&car.brain, &format!("car{}", car.id));
        }
    }

    pub fn bottom_panel(&mut self, ui: &mut Ui) {
        Panel::bottom("plots")
            .resizable(true)
            .default_size(190.0)
            .size_range(90.0..=420.0)
            .show(ui, |ui| {
                let hist = &self.world.evo.history;
                let best: Vec<[f64; 2]> = hist
                    .iter()
                    .map(|s| [s.generation as f64, s.best as f64])
                    .collect();
                let avg: Vec<[f64; 2]> = hist
                    .iter()
                    .map(|s| [s.generation as f64, s.avg as f64])
                    .collect();
                let laps: Vec<[f64; 2]> = hist
                    .iter()
                    .filter_map(|s| s.best_time.map(|t| [s.generation as f64, t as f64]))
                    .collect();
                let finished: Vec<[f64; 2]> = hist
                    .iter()
                    .map(|s| [s.generation as f64, s.finished as f64])
                    .collect();
                let crashed: Vec<[f64; 2]> = hist
                    .iter()
                    .map(|s| [s.generation as f64, s.crashed as f64])
                    .collect();
                let unit = if self.cfg.race.mode == TrainingMode::Continuous {
                    "epoch"
                } else {
                    "generation"
                };
                let h = (ui.available_height() - 24.0).max(60.0);
                ui.columns(3, |cols| {
                    cols[0].label(RichText::new(format!("Fitness per {unit}")).small());
                    Plot::new("fitness")
                        .height(h)
                        .legend(Legend::default())
                        .show(&mut cols[0], |p| {
                            p.line(Line::new("best", best).color(ORANGE));
                            p.line(Line::new("average", avg).color(BLUE));
                        });
                    cols[1].label(RichText::new(format!("Fastest lap per {unit} (s)")).small());
                    Plot::new("laps").height(h).show(&mut cols[1], |p| {
                        p.line(Line::new("fastest lap", laps).color(Color32::LIGHT_GREEN));
                    });
                    cols[2].label(RichText::new(format!("Finished vs crashed per {unit}")).small());
                    Plot::new("outcomes")
                        .height(h)
                        .legend(Legend::default())
                        .show(&mut cols[2], |p| {
                            p.line(Line::new("finished", finished).color(Color32::GOLD));
                            p.line(Line::new("crashed", crashed).color(Color32::LIGHT_RED));
                        });
                });
            });
    }
}

/// Horizontal bar for a value in [0, 1] (or [-1, 1] when `signed`).
fn bar(ui: &mut Ui, label: &str, v: f32, signed: bool, color: Color32) {
    ui.horizontal(|ui| {
        ui.add_sized(
            [58.0, 14.0],
            egui::Label::new(RichText::new(label).monospace().small()),
        );
        let (rect, _) = ui.allocate_exact_size(
            vec2(ui.available_width().clamp(60.0, 170.0), 10.0),
            Sense::hover(),
        );
        let p = ui.painter();
        p.rect_filled(rect, 3.0, Color32::from_rgb(34, 37, 45));
        let (a, b) = if signed {
            let mid = rect.center().x;
            let x = mid + v.clamp(-1.0, 1.0) * rect.width() * 0.5;
            (mid.min(x), mid.max(x))
        } else {
            (rect.left(), rect.left() + v.clamp(0.0, 1.0) * rect.width())
        };
        p.rect_filled(
            egui::Rect::from_min_max(Pos2::new(a, rect.top()), Pos2::new(b, rect.bottom())),
            3.0,
            color,
        );
        if signed {
            p.line_segment(
                [
                    Pos2::new(rect.center().x, rect.top()),
                    Pos2::new(rect.center().x, rect.bottom()),
                ],
                Stroke::new(1.0, Color32::GRAY),
            );
        }
        ui.monospace(format!("{v:+.2}"));
    });
}

/// Layered diagram of the selected car's brain: node colour is activation, edge colour and
/// thickness are weight sign and size.
fn network_diagram(ui: &mut Ui, car: &Car, rays: usize) {
    let layers = &car.brain.layers;
    let (resp, painter) = ui.allocate_painter(vec2(ui.available_width(), 250.0), Sense::hover());
    let rect = resp
        .rect
        .shrink2(vec2(40.0, 12.0))
        .translate(vec2(-2.0, 0.0));
    let cols = layers.len();
    let node = |l: usize, i: usize| -> Pos2 {
        let x = rect.left() + rect.width() * l as f32 / (cols - 1).max(1) as f32;
        let y = rect.top() + rect.height() * (i as f32 + 0.5) / layers[l] as f32;
        Pos2::new(x, y)
    };

    let edges: usize = layers.windows(2).map(|w| w[0] * w[1]).sum();
    let min_alpha = if edges > 600 { 0.12 } else { 0.0 };
    let mut off = 0;
    for l in 0..cols - 1 {
        let (inputs, outputs) = (layers[l], layers[l + 1]);
        let stride = inputs + 1;
        for o in 0..outputs {
            for i in 0..inputs {
                let w = car.brain.weights[off + o * stride + i];
                let strength = (w.abs() / 2.0).clamp(0.0, 1.0);
                if strength < min_alpha {
                    continue;
                }
                let base = if w >= 0.0 { ORANGE } else { BLUE };
                painter.line_segment(
                    [node(l, i), node(l + 1, o)],
                    Stroke::new(
                        0.4 + 1.4 * strength,
                        base.gamma_multiply(0.12 + 0.75 * strength),
                    ),
                );
            }
        }
        off += outputs * stride;
    }

    let max_layer = layers.iter().copied().max().unwrap_or(1) as f32;
    let radius = (rect.height() / max_layer * 0.42).clamp(2.5, 9.0);
    for (l, acts) in car.acts.iter().enumerate() {
        for (i, &a) in acts.iter().enumerate() {
            let p = node(l, i);
            painter.circle_filled(p, radius, activation_color(a));
            painter.circle_stroke(p, radius, Stroke::new(1.0, Color32::from_gray(150)));
        }
    }
    let font = FontId::monospace(9.5);
    for i in 0..layers[0] {
        let name = if i < rays {
            format!("r{i}")
        } else if i == rays {
            "spd".to_string()
        } else {
            "slip".to_string()
        };
        painter.text(
            node(0, i) - vec2(radius + 4.0, 0.0),
            Align2::RIGHT_CENTER,
            name,
            font.clone(),
            Color32::GRAY,
        );
    }
    for (i, name) in ["steer", "thr"].iter().enumerate() {
        painter.text(
            node(cols - 1, i) + vec2(radius + 4.0, 0.0),
            Align2::LEFT_CENTER,
            *name,
            font.clone(),
            Color32::GRAY,
        );
    }
}
