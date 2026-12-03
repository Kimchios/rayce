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
                let drive = if self.player.is_some() {
                    "Stop driving"
                } else {
                    "Drive yourself"
                };
                if ui
                    .button(drive)
                    .on_hover_text("P. Race the AI on the same physics: arrows or WASD.")
                    .clicked()
                {
                    self.toggle_player();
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

        heading(ui, "Walls");
        ui.horizontal(|ui| {
            for w in Walls::ALL {
                ui.selectable_value(&mut r.walls, w, w.label());
            }
        });
        note(
            ui,
            match r.walls {
                Walls::Crash => "Touching a wall ends the attempt.",
                Walls::Bounce => {
                    "Walls are solid: cars bounce and scrape along them and keep going. They may learn to use a wall to get round a corner faster than grip alone allows."
                }
                Walls::Runoff => {
                    "No wall at the road edge: kerbs, then grass with half the grip and lots of drag, then a barrier that ends the attempt. Realistic cars feel the surface under each wheel."
                }
            },
        );
        ui.add_enabled(
            r.walls == Walls::Runoff,
            free_slider(&mut r.runoff_width, 10.0..=200.0).text("runoff width"),
        );
        let bounce = r.walls == Walls::Bounce;
        ui.add_enabled(
            bounce,
            free_slider(&mut r.wall_restitution, 0.0..=1.0).text("bounciness"),
        )
        .on_hover_text(
            "Share of the speed into the wall that comes back out. 0 = dead stop, 1 = rubber.",
        );
        ui.add_enabled(
            bounce,
            free_slider(&mut r.wall_friction, 0.0..=2.0).text("wall friction"),
        )
        .on_hover_text("Friction between car and wall. Scraping costs speed in proportion to how hard the car is pressed into the wall.");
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
        heading(ui, "Physics");
        ui.horizontal(|ui| {
            for m in PhysicsModel::ALL {
                ui.selectable_value(&mut c.physics, m, m.label());
            }
        });
        note(ui, c.physics.blurb());
        if c.physics == PhysicsModel::Realistic {
            ComboBox::from_id_salt("car_preset")
                .selected_text("Load a car...")
                .show_ui(ui, |ui| {
                    for p in crate::presets::CarPreset::ALL {
                        if ui.selectable_label(false, p.label()).clicked() {
                            let car = p.build();
                            c.real = car.real;
                            c.length = car.length;
                            c.width = car.width;
                        }
                    }
                });
        }
        match c.physics {
            PhysicsModel::Arcade => arcade_settings(ui, c),
            PhysicsModel::Realistic => realistic_settings(ui, &mut c.real),
        }
        heading(ui, "Body");
        ui.add(free_slider(&mut c.length, 12.0..=120.0).text("length"));
        ui.add(free_slider(&mut c.width, 6.0..=60.0).text("width"));
        let m = crate::physics::METERS_PER_UNIT;
        note(
            ui,
            &format!(
                "{:.2} m x {:.2} m. {}",
                c.length * m,
                c.width * m,
                match c.physics {
                    PhysicsModel::Arcade => "Collision uses a circle of 30% of the car length.",
                    PhysicsModel::Realistic => "Collision uses the car's four corners.",
                }
            ),
        );
        ui.add(free_slider(&mut c.response, 2.0..=100.0).text("input response"))
            .on_hover_text("How quickly steering and throttle follow the network's output.");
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

        heading(ui, "Body sense");
        ui.checkbox(&mut s.speed, "forward speed");
        ui.checkbox(&mut s.slip, "sideways slide");
        ui.checkbox(&mut s.yaw_rate, "rotation rate (yaw)");
        ui.checkbox(&mut s.g_forces, "g-forces (forward, sideways)");
        ui.checkbox(&mut s.tire_grip, "tire grip in use (front, rear)")
            .on_hover_text("How close the tires are to sliding. Realistic model only.");
        ui.checkbox(&mut s.drivetrain, "engine speed and gear")
            .on_hover_text("Realistic model only.");
        ui.checkbox(&mut s.contact, "wall or grass contact");

        heading(ui, "Road sense");
        ui.add(free_slider(&mut s.lookahead, 0..=12).text("lookahead points"))
            .on_hover_text("The direction of the road at points ahead, relative to the car. Lets the network see corners coming beyond its rays.");
        ui.add_enabled(
            s.lookahead > 0,
            free_slider(&mut s.lookahead_spacing, 20.0..=600.0).text("lookahead spacing"),
        );
        ui.checkbox(
            &mut s.track_position,
            "position on the road (offset, angle)",
        );

        heading(ui, "Brain outputs");
        ui.checkbox(&mut s.separate_brake, "separate gas and brake pedals")
            .on_hover_text("Lets the car brake and accelerate at once (trail braking, left-foot braking) instead of one signed throttle.");
        ui.add(free_slider(&mut s.memory, 0..=16).text("memory cells"))
            .on_hover_text("Extra outputs fed back as inputs on the next step: the network can remember things, like being mid-corner.");

        let io = self.cfg.layout();
        note(
            ui,
            &format!(
                "The network reads {} inputs and drives {} outputs.",
                io.inputs(),
                io.outputs()
            ),
        );
        note(
            ui,
            "Every change here changes the network's shape and needs a fresh population.",
        );
        ui.add_space(6.0);
        if ui.button("Reset sensors").clicked() {
            self.cfg.sensors = SensorCfg::default();
        }
    }

    fn tab_evolution(&mut self, ui: &mut Ui) {
        heading(ui, "Brain");
        ComboBox::from_label("hidden activation")
            .selected_text(self.cfg.evo.activation.label())
            .show_ui(ui, |ui| {
                for a in crate::brain::Activation::ALL {
                    ui.selectable_value(&mut self.cfg.evo.activation, a, a.label());
                }
            });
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

        ui.add(free_slider(&mut self.cfg.track.hills, 0.0..=40.0).suffix(" m").text("hills"))
            .on_hover_text("Height from the lowest to the highest point. Climbs slow the cars, crests unload the tires.");
        ui.add(
            free_slider(&mut self.cfg.track.banking, -5.0..=30.0)
                .suffix(" deg")
                .text("banking"),
        )
        .on_hover_text(
            "Banking in the tightest corners, less in gentle ones, inside always lower.",
        );

        heading(ui, "Conditions");
        let v = &mut self.cfg.env;
        ui.add(free_slider(&mut v.wetness, 0.0..=1.0).text("wetness"))
            .on_hover_text(
                "0 = dry, 1 = soaking. Takes up to 40% of the grip and cools the tires faster.",
            );
        ui.add(free_slider(&mut v.track_grip, 0.5..=1.5).text("track grip"))
            .on_hover_text("Dusty green track below 1, rubbered-in racing line above.");
        ui.add(
            free_slider(&mut v.ambient_temp, -10.0..=45.0)
                .suffix(" C")
                .text("air temperature"),
        );
        ui.add(
            free_slider(&mut v.wind_speed, 0.0..=30.0)
                .suffix(" m/s")
                .text("wind"),
        );
        ui.add(
            free_slider(&mut v.wind_dir_deg, -180.0..=180.0)
                .suffix(" deg")
                .text("wind direction"),
        );
        note(ui, "Conditions apply to the realistic model.");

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
        ui.checkbox(&mut v.dashboard, "Dashboard for the selected car");
        ui.checkbox(&mut v.wheels, "Selected car's wheels (grip in use)");
        ui.checkbox(&mut v.skids, "Skid marks");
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
        ui.checkbox(&mut v.collision, "Collision shape and centerline link");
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
                    "steer / gas / brake",
                    format!("{:+.2} / {:.2} / {:.2}", car.steer, car.gas, car.brake),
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
                if cfg.car.physics == PhysicsModel::Realistic {
                    let g = crate::physics::GRAVITY;
                    row(
                        "g-force (fwd / side)",
                        format!("{:+.2} / {:+.2}", car.chassis.ax / g, car.chassis.ay / g),
                    );
                    row(
                        "yaw rate",
                        format!("{:+.0} deg/s", car.yaw_rate.to_degrees()),
                    );
                    let km_h = car.speed() * crate::physics::METERS_PER_UNIT * 3.6;
                    row("speed (real)", format!("{km_h:.0} km/h"));
                    let ch = &car.chassis;
                    row(
                        "gear / engine",
                        format!(
                            "{}  {:.0} rpm  {:+.0} Nm",
                            ch.gear + 1,
                            ch.rpm,
                            ch.engine_torque
                        ),
                    );
                    row("fuel", format!("{:.2} kg", ch.fuel));
                    row(
                        "roll / pitch",
                        format!(
                            "{:+.2} / {:+.2} deg",
                            ch.roll.to_degrees(),
                            ch.pitch.to_degrees()
                        ),
                    );
                    row(
                        "road slope / bank",
                        format!(
                            "{:+.1}% / {:+.1} deg  at {:.1} m",
                            track.grade[car.idx] * 100.0,
                            track.bank[car.idx].to_degrees(),
                            track.height[car.idx]
                        ),
                    );
                }
                if cfg.race.walls == Walls::Bounce {
                    row("wall hits", format!("{}", car.wall_hits));
                }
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
        if cfg.car.physics == PhysicsModel::Realistic {
            heading(ui, "Tires");
            egui::Grid::new("tires")
                .num_columns(2)
                .spacing([14.0, 3.0])
                .show(ui, |ui| {
                    for (k, name) in ["front left", "front right", "rear left", "rear right"]
                        .iter()
                        .enumerate()
                    {
                        let t = car.chassis.tires[k];
                        ui.label(RichText::new(*name).weak());
                        ui.monospace(format!(
                            "{:>4.1} kN  grip {:>3.0}%  {:>3.0} C  wear {:>2.0}%",
                            t.load / 1000.0,
                            t.usage * 100.0,
                            t.temp,
                            t.wear * 100.0
                        ));
                        ui.end_row();
                        ui.label("");
                        ui.monospace(format!(
                            "slip {:+5.1} deg  ratio {:+.2}  brake {:.0} C  {}",
                            t.slip.to_degrees(),
                            t.slip_ratio,
                            t.brake_temp,
                            t.surface.label()
                        ));
                        ui.end_row();
                        ui.label("");
                        ui.monospace(format!(
                            "{:.0} kPa  camber {:+.1} deg",
                            t.pressure, t.camber
                        ));
                        ui.end_row();
                    }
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
        heading(ui, "Telemetry");
        self.telemetry_plots(ui);
        heading(ui, "Outputs");
        let io = car.brain.io();
        if let Some(out) = car.acts.last() {
            for (name, &v) in io.output_names().iter().zip(out) {
                bar(ui, name, v, true, ORANGE);
            }
        }
        heading(ui, "Network");
        network_diagram(ui, car, &io);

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
                    format!("{}", self.world.alive_count() * self.world.io.rays),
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

    /// Speed and pedals over the last seconds, and every g-force the car pulled (its friction
    /// circle, as far as the driver has explored it).
    fn telemetry_plots(&self, ui: &mut Ui) {
        let s = &self.telemetry.samples;
        if s.len() < 2 {
            note(ui, "Collecting...");
            return;
        }
        let pick = |i: usize, scale: f64| -> Vec<[f64; 2]> {
            s.iter()
                .map(|v| [v[0] as f64, v[i] as f64 * scale])
                .collect()
        };
        Plot::new("speed_trace")
            .height(90.0)
            .allow_scroll(false)
            .show_x(false)
            .show(ui, |p| {
                p.line(Line::new("km/h", pick(1, 1.0)).color(ORANGE));
            });
        Plot::new("pedal_trace")
            .height(70.0)
            .allow_scroll(false)
            .include_y(-1.0)
            .include_y(1.0)
            .legend(Legend::default())
            .show(ui, |p| {
                p.line(Line::new("gas", pick(4, 1.0)).color(Color32::LIGHT_GREEN));
                p.line(Line::new("brake", pick(5, -1.0)).color(Color32::LIGHT_RED));
                p.line(Line::new("steer", pick(6, 1.0)).color(BLUE));
            });
        let gg: Vec<[f64; 2]> = s.iter().map(|v| [-v[3] as f64, v[2] as f64]).collect();
        Plot::new("gg")
            .height(160.0)
            .data_aspect(1.0)
            .allow_scroll(false)
            .include_x(-2.0)
            .include_x(2.0)
            .include_y(-2.0)
            .include_y(2.0)
            .show(ui, |p| {
                p.points(egui_plot::Points::new("g", gg).radius(1.5).color(ORANGE));
            });
        note(
            ui,
            "g-g: sideways (x) against forward (y). The edge of the cloud is the car's grip.",
        );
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

fn arcade_settings(ui: &mut Ui, c: &mut CarCfg) {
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
}

fn realistic_settings(ui: &mut Ui, p: &mut RealCarCfg) {
    let (power, at) = p.peak_power();
    note(
        ui,
        &format!(
            "{:.0} hp at {:.0} rpm, top speed {:.0} km/h, {:.0} hp per tonne",
            power / 745.7,
            at,
            p.top_speed() * 3.6,
            power / 745.7 / (p.mass + p.fuel) * 1000.0
        ),
    );
    ui.collapsing("Engine", |ui| {
        ui.add(free_slider(&mut p.peak_torque, 50.0..=1500.0).suffix(" Nm").text("peak torque"));
        ui.add(free_slider(&mut p.peak_torque_rpm, 1000.0..=15000.0).text("at rpm"));
        ui.add(free_slider(&mut p.redline_rpm, 3000.0..=20000.0).text("redline rpm"));
        ui.add(free_slider(&mut p.idle_rpm, 500.0..=3000.0).text("idle rpm"));
        ui.add(free_slider(&mut p.torque_at_idle, 0.1..=1.0).text("torque at idle (share)"));
        ui.add(free_slider(&mut p.torque_at_redline, 0.1..=1.0).text("torque at redline (share)"));
        ui.add(free_slider(&mut p.engine_braking, 0.0..=300.0).suffix(" Nm").text("engine braking"))
            .on_hover_text("Drag of a closed throttle. Lifting mid-corner shifts weight forward and can rotate the car.");
        ui.add(free_slider(&mut p.engine_inertia, 0.05..=1.0).text("engine inertia"));
    });
    ui.collapsing("Gearbox and drivetrain", |ui| {
        ui.horizontal(|ui| {
            ui.label("gears");
            let mut n = p.gears.len();
            if ui.add(DragValue::new(&mut n).range(1..=12)).changed() {
                let last = p.gears.last().copied().unwrap_or(1.0);
                p.gears.resize(n, last * 0.85);
            }
        });
        for (i, g) in p.gears.iter_mut().enumerate() {
            ui.add(free_slider(g, 0.4..=5.0).text(format!("gear {}", i + 1)));
        }
        ui.add(free_slider(&mut p.final_drive, 1.5..=8.0).text("final drive"));
        ui.add(free_slider(&mut p.shift_rpm, 2000.0..=20000.0).text("shift up at rpm"));
        ui.add(
            free_slider(&mut p.shift_time, 0.0..=0.5)
                .suffix(" s")
                .text("shift time"),
        );
        ui.add(free_slider(&mut p.drivetrain_efficiency, 0.6..=1.0).text("efficiency"));
        ComboBox::from_id_salt("drive")
            .selected_text(p.drive.label())
            .show_ui(ui, |ui| {
                for d in Drive::ALL {
                    ui.selectable_value(&mut p.drive, d, d.label());
                }
            });
        ui.add_enabled(
            p.drive == Drive::All,
            free_slider(&mut p.awd_front, 0.0..=1.0).text("torque to front"),
        );
        ComboBox::from_id_salt("diff")
            .selected_text(p.differential.label())
            .show_ui(ui, |ui| {
                for d in Differential::ALL {
                    ui.selectable_value(&mut p.differential, d, d.label());
                }
            });
        let lsd = p.differential == Differential::Limited;
        ui.add_enabled(
            lsd,
            free_slider(&mut p.lsd_preload, 0.0..=500.0)
                .suffix(" Nm")
                .text("LSD preload"),
        );
        ui.add_enabled(
            lsd,
            free_slider(&mut p.lsd_ramp, 0.0..=1.0).text("LSD ramp"),
        );
    });
    ui.collapsing("Mass, fuel and brakes", |ui| {
        ui.add(free_slider(&mut p.mass, 300.0..=3000.0).suffix(" kg").text("mass (no fuel)"));
        ui.add(free_slider(&mut p.fuel, 0.0..=150.0).suffix(" kg").text("fuel at start"));
        ui.add(free_slider(&mut p.fuel_use, 150.0..=500.0).suffix(" g/kWh").text("fuel use"));
        ui.add(free_slider(&mut p.max_brake_g, 0.3..=5.0).suffix(" g").text("brake force"));
        ui.checkbox(&mut p.abs, "ABS (anti-lock brakes)");
        ui.checkbox(&mut p.traction_control, "traction control");
        ui.add(free_slider(&mut p.brake_fade_temp, 300.0..=1200.0).suffix(" C").text("brake fade from"))
            .on_hover_text("Brakes heat up with every stop and cool in the airflow. Past this they lose bite.");
        ui.add(free_slider(&mut p.brake_fade, 0.0..=0.5).text("fade per 100 C"));
        ui.add(free_slider(&mut p.brake_front, 0.0..=1.0).text("brake bias (front)"))
            .on_hover_text("Too far forward locks the fronts (no steering), too far back spins the car under braking.");
    });
    ui.collapsing("Tires", |ui| {
        ui.add(free_slider(&mut p.tire_grip, 0.3..=3.0).text("grip (friction)"))
            .on_hover_text("Peak friction coefficient. Road tires ~1.0, racing slicks ~1.5.");
        ui.add(free_slider(&mut p.load_sensitivity, 0.0..=0.5).text("load sensitivity"))
            .on_hover_text("How much grip per kilo drops as a tire is pressed harder. Makes weight transfer cost grip.");
        ui.add(free_slider(&mut p.tire_stiffness, 4.0..=20.0).text("cornering stiffness (B)"));
        ui.add(free_slider(&mut p.tire_shape, 1.1..=2.2).text("cornering shape (C)"));
        ui.add(free_slider(&mut p.tire_curvature, -2.0..=1.0).text("cornering falloff (E)"));
        ui.add(free_slider(&mut p.long_stiffness, 4.0..=25.0).text("traction stiffness (B)"));
        ui.add(free_slider(&mut p.long_shape, 1.1..=2.2).text("traction shape (C)"));
        ui.add(free_slider(&mut p.long_curvature, -2.0..=1.0).text("traction falloff (E)"));
        ui.add(free_slider(&mut p.tire_radius, 0.2..=0.6).suffix(" m").text("radius"));
        ui.add(free_slider(&mut p.wheel_inertia, 0.3..=5.0).text("wheel inertia"));
        ui.add(free_slider(&mut p.relaxation_length, 0.0..=1.5).suffix(" m").text("relaxation length"))
            .on_hover_text("How far a tire rolls before its cornering force catches up with a new slip angle.");
        ui.add(free_slider(&mut p.tire_start_temp, 0.0..=120.0).suffix(" C").text("start temperature"))
            .on_hover_text("Cold tires have less grip until they warm up. Tire warmers start them near optimal.");
        ui.add(free_slider(&mut p.tire_optimal_temp, 40.0..=130.0).suffix(" C").text("optimal temperature"));
        ui.add(free_slider(&mut p.tire_temp_window, 10.0..=100.0).suffix(" C").text("temperature window"));
        ui.add(free_slider(&mut p.tire_heating, 0.0..=5.0).text("heating rate"));
        ui.add(free_slider(&mut p.tire_pressure, 50.0..=350.0).suffix(" kPa").text("cold pressure"))
            .on_hover_text("Set cold at the air temperature; it rises as the tire heats (gas law).");
        ui.add(free_slider(&mut p.tire_pressure_optimal, 50.0..=400.0).suffix(" kPa").text("best hot pressure"));
        ui.add(free_slider(&mut p.pressure_sensitivity, 0.0..=5.0).text("pressure sensitivity"));
        ui.add(free_slider(&mut p.camber_front, -8.0..=3.0).suffix(" deg").text("camber front"))
            .on_hover_text("Negative = top of the wheel leans in. Body roll eats into it, so race cars run a lot.");
        ui.add(free_slider(&mut p.camber_rear, -8.0..=3.0).suffix(" deg").text("camber rear"));
        ui.add(free_slider(&mut p.camber_recovery, 0.0..=1.0).text("camber recovery"))
            .on_hover_text("Share of body roll the suspension geometry cancels out of the camber.");
        ui.add(free_slider(&mut p.camber_optimal, -5.0..=1.0).suffix(" deg").text("best camber"));
        ui.add(free_slider(&mut p.camber_sensitivity, 0.0..=30.0).text("camber sensitivity"));
        ui.add(free_slider(&mut p.camber_stiffness, 0.0..=2.0).text("camber thrust"));
        ui.add(free_slider(&mut p.tire_wear, 0.0..=20.0).text("wear rate"));
    });
    ui.collapsing("Aerodynamics", |ui| {
        ui.add(
            free_slider(&mut p.cd_a, 0.2..=2.0)
                .suffix(" m2")
                .text("drag (CdA)"),
        );
        ui.add(
            free_slider(&mut p.cl_a, -1.0..=6.0)
                .suffix(" m2")
                .text("downforce (ClA)"),
        )
        .on_hover_text(
            "Grip that grows with speed squared: fast corners get easier, slow ones don't.",
        );
        ui.add(free_slider(&mut p.aero_front, 0.0..=1.0).text("aero balance (front)"));
        ui.add(free_slider(&mut p.aero_pitch_shift, 0.0..=0.2).text("balance shift per deg pitch"))
            .on_hover_text("Nose-down pitch under braking pulls the downforce forward.");
        ui.add(free_slider(&mut p.rolling_resistance, 0.0..=0.05).text("rolling resistance"));
    });
    ui.collapsing("Chassis, steering and suspension", |ui| {
        ui.add(free_slider(&mut p.max_steer_deg, 5.0..=45.0).suffix(" deg").text("steering lock"));
        ui.add(free_slider(&mut p.ackermann, 0.0..=1.0).text("Ackermann"))
            .on_hover_text("How much tighter the inside front wheel turns. 0 = parallel steer.");
        ui.add(free_slider(&mut p.weight_front, 0.2..=0.8).text("weight on front"));
        ui.add(free_slider(&mut p.cg_height, 0.1..=1.5).suffix(" m").text("centre of gravity height"))
            .on_hover_text("Higher = more weight transfer under braking, acceleration and cornering.");
        ui.add(free_slider(&mut p.roll_gradient, 0.2..=6.0).suffix(" deg/g").text("roll per g"))
            .on_hover_text("Body roll per g of cornering: sets the springs and anti-roll bars. Race cars ~1.5, road cars 3-4.");
        ui.add(free_slider(&mut p.pitch_gradient, 0.1..=4.0).suffix(" deg/g").text("pitch per g"));
        ui.add(free_slider(&mut p.roll_center_height, 0.0..=0.4).suffix(" m").text("roll centre height"))
            .on_hover_text("Load through the roll centres reaches the tires at once; the rest goes through springs and dampers.");
        ui.add(free_slider(&mut p.suspension_damping, 0.1..=2.0).text("damping ratio"))
            .on_hover_text("Below 1 the body overshoots and settles, above 1 it's slow and calm.");
        ui.add(free_slider(&mut p.roll_front, 0.0..=1.0).text("roll stiffness (front)"))
            .on_hover_text("Share of cornering weight transfer on the front axle. More front = more understeer.");
    });
    if ui.button("GT3 defaults").clicked() {
        *p = RealCarCfg::default();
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
fn network_diagram(ui: &mut Ui, car: &Car, io: &crate::sensors::Layout) {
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
    for (i, name) in io.input_names().into_iter().enumerate().take(layers[0]) {
        painter.text(
            node(0, i) - vec2(radius + 4.0, 0.0),
            Align2::RIGHT_CENTER,
            name,
            font.clone(),
            Color32::GRAY,
        );
    }
    for (i, name) in io.output_names().iter().enumerate() {
        painter.text(
            node(cols - 1, i) + vec2(radius + 4.0, 0.0),
            Align2::LEFT_CENTER,
            name,
            font.clone(),
            Color32::GRAY,
        );
    }
}
