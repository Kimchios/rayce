//! All drawing of the world: road, cars, sensors, overlays. Pure functions of simulation state.
//!
//! Cars and the road are batched into single meshes (no per-car allocations), which is what lets
//! a few thousand cars stay smooth.

use crate::car::{Car, CarState, TRAIL_DT};
use crate::config::{Config, PhysicsModel};
use crate::math::*;
use crate::physics::{GRAVITY, METERS_PER_UNIT, Surface, Vehicle};
use crate::sim::Skid;
use crate::sim::World;
use crate::track::Track;
use crate::view::{Camera, SensorView, ViewOpts};
use egui::{Align2, Color32, FontId, Mesh, Painter, Pos2, Rect, Shape, Stroke, pos2};

const GRASS: Color32 = Color32::from_rgb(22, 34, 27);
const GRID: Color32 = Color32::from_rgba_premultiplied(5, 6, 6, 6);
const ASPHALT: Color32 = Color32::from_rgb(47, 49, 57);
const KERB_RED: Color32 = Color32::from_rgb(196, 42, 48);
const KERB_WHITE: Color32 = Color32::from_rgb(232, 232, 232);
const EDGE_LINE: Color32 = Color32::from_rgb(226, 226, 226);
const CENTER_DASH: Color32 = Color32::from_rgba_premultiplied(120, 100, 40, 120);
const TEXT: Color32 = Color32::from_rgb(220, 224, 232);
const ORANGE_TEXT: Color32 = Color32::from_rgb(255, 170, 70);
const RUNOFF: Color32 = Color32::from_rgb(44, 58, 40);

pub struct Scene<'a> {
    pub painter: &'a Painter,
    pub rect: Rect,
    pub cam: Camera,
}

impl Scene<'_> {
    pub fn p(&self, v: Vec2) -> Pos2 {
        self.cam.to_screen(self.rect, v)
    }
    /// World length -> screen pixels.
    pub fn px(&self, world: f32) -> f32 {
        world * self.cam.zoom
    }
}

fn rgba(r: u8, g: u8, b: u8, a: u8) -> Color32 {
    Color32::from_rgba_unmultiplied(r, g, b, a)
}

/// Red (close) -> yellow -> green (far), `t` in [0, 1].
pub fn proximity_color(t: f32, alpha: u8) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    let (r, g) = if t < 0.5 {
        (255.0, 255.0 * t * 2.0)
    } else {
        (255.0 * (1.0 - t) * 2.0, 255.0)
    };
    rgba(r as u8, g as u8, 70, alpha)
}

fn car_color(id: usize) -> Color32 {
    let h = (id as f32 * 0.618_034).fract();
    let (s, v) = (0.62, 0.95);
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    let (r, g, b) = match i as i32 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    rgba((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255)
}

fn quad(mesh: &mut Mesh, p: [Pos2; 4], color: Color32) {
    let base = mesh.vertices.len() as u32;
    for q in p {
        mesh.colored_vertex(q, color);
    }
    mesh.add_triangle(base, base + 1, base + 2);
    mesh.add_triangle(base, base + 2, base + 3);
}

pub fn draw_background(s: &Scene, grid: bool) {
    s.painter.rect_filled(s.rect, 0.0, GRASS);
    if !grid {
        return;
    }
    let spacing = 100.0;
    let tl = s.cam.to_world(s.rect, s.rect.min);
    let br = s.cam.to_world(s.rect, s.rect.max);
    if s.px(spacing) < 8.0 {
        return;
    }
    let mut x = (tl.x / spacing).floor() * spacing;
    while x < br.x {
        let a = s.p(v2(x, tl.y)).x;
        s.painter.line_segment(
            [pos2(a, s.rect.top()), pos2(a, s.rect.bottom())],
            Stroke::new(1.0, GRID),
        );
        x += spacing;
    }
    let mut y = (tl.y / spacing).floor() * spacing;
    while y < br.y {
        let b = s.p(v2(tl.x, y)).y;
        s.painter.line_segment(
            [pos2(s.rect.left(), b), pos2(s.rect.right(), b)],
            Stroke::new(1.0, GRID),
        );
        y += spacing;
    }
}

pub fn draw_track(s: &Scene, t: &Track, opts: &ViewOpts) {
    let n = t.n();
    // asphalt: one triangle strip around the loop
    let mut road = Mesh::default();
    road.reserve_vertices(n * 2);
    road.reserve_triangles(n * 2);
    // shade by height so hills show: higher is lighter
    let (lo, hi) = t
        .height
        .iter()
        .fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)));
    let span = (hi - lo).max(1e-3);
    for i in 0..n {
        let up = if hi > lo {
            (t.height[i] - lo) / span
        } else {
            0.5
        };
        let shade = |c: u8| (c as f32 * (0.8 + 0.45 * up)).min(255.0) as u8;
        let color = Color32::from_rgb(shade(ASPHALT.r()), shade(ASPHALT.g()), shade(ASPHALT.b()));
        road.colored_vertex(s.p(t.left[i]), color);
        road.colored_vertex(s.p(t.right[i]), color);
    }
    for i in 0..n {
        let a = (2 * i) as u32;
        let b = (2 * ((i + 1) % n)) as u32;
        road.add_triangle(a, a + 1, b);
        road.add_triangle(a + 1, b + 1, b);
    }
    s.painter.add(Shape::mesh(road));

    // alternating kerbs just outside both edges
    const KERB_STEPS: usize = 3;
    let kerb_w = t.width * 0.07;
    let mut kerb = Mesh::default();
    for (g, i) in (0..n).step_by(KERB_STEPS).enumerate() {
        let j = (i + KERB_STEPS) % n;
        let color = if g % 2 == 0 { KERB_RED } else { KERB_WHITE };
        for (edge, sign) in [(&t.left, 1.0), (&t.right, -1.0)] {
            let oi = edge[i] + t.dir[i].perp() * (kerb_w * sign);
            let oj = edge[j] + t.dir[j].perp() * (kerb_w * sign);
            quad(
                &mut kerb,
                [s.p(edge[i]), s.p(edge[j]), s.p(oj), s.p(oi)],
                color,
            );
        }
    }
    s.painter.add(Shape::mesh(kerb));

    let line_w = s.px(2.0).clamp(1.0, 3.0);
    for edge in [&t.left, &t.right] {
        s.painter.add(Shape::closed_line(
            edge.iter().map(|&p| s.p(p)).collect(),
            Stroke::new(line_w, EDGE_LINE),
        ));
    }
    for i in (0..n).step_by(8) {
        let j = (i + 3) % n;
        s.painter.line_segment(
            [s.p(t.center[i]), s.p(t.center[j])],
            Stroke::new(line_w, CENTER_DASH),
        );
    }

    draw_start_line(s, t);

    if opts.centerline {
        s.painter.add(Shape::closed_line(
            t.center.iter().map(|&p| s.p(p)).collect(),
            Stroke::new(1.0, rgba(80, 200, 255, 120)),
        ));
    }
    if opts.checkpoints {
        for i in (0..n).step_by(20) {
            s.painter.line_segment(
                [s.p(t.left[i]), s.p(t.right[i])],
                Stroke::new(1.0, rgba(255, 255, 255, 50)),
            );
        }
    }
}

fn draw_start_line(s: &Scene, t: &Track) {
    const COLS: usize = 12;
    let cell = t.width / COLS as f32;
    let (along, across, c) = (t.dir[0], t.dir[0].perp(), t.center[0]);
    let mut mesh = Mesh::default();
    for row in 0..2 {
        for col in 0..COLS {
            let x0 = -t.width * 0.5 + col as f32 * cell;
            let a0 = (row as f32 - 1.0) * cell;
            let at = |x: f32, a: f32| s.p(c + across * x + along * a);
            let color = if (row + col) % 2 == 0 {
                Color32::WHITE
            } else {
                Color32::BLACK
            };
            quad(
                &mut mesh,
                [
                    at(x0, a0),
                    at(x0 + cell, a0),
                    at(x0 + cell, a0 + cell),
                    at(x0, a0 + cell),
                ],
                color,
            );
        }
    }
    s.painter.add(Shape::mesh(mesh));
}

/// Best-ever lap as a polyline coloured by speed (slow red -> fast green).
pub fn draw_racing_line(s: &Scene, world: &World, cfg: &Config) {
    let Some(champ) = world.evo.best_ever.as_ref() else {
        return;
    };
    let w = s.px(3.0).clamp(1.5, 4.0);
    for pair in champ.trail.windows(2) {
        let speed = pair[0].dist(pair[1]) / TRAIL_DT;
        let t = (speed / cfg.car.max_speed).clamp(0.0, 1.0);
        s.painter.line_segment(
            [s.p(pair[0]), s.p(pair[1])],
            Stroke::new(w, proximity_color(t, 170)),
        );
    }
}

/// Pose and size of a car-shaped quad cluster.
struct Pose {
    pos: Vec2,
    heading: f32,
    len: f32,
    wid: f32,
}

fn push_vehicle(mesh: &mut Mesh, s: &Scene, v: &Pose, body: Color32, braking: bool) {
    let Pose {
        pos,
        heading,
        len,
        wid,
    } = *v;
    let fwd = Vec2::from_angle(heading);
    let side = fwd.perp();
    // never let cars shrink below a few pixels when zoomed out
    let grow = (6.0 / s.px(wid)).max(1.0);
    let (l, w) = (len * 0.5 * grow, wid * 0.5 * grow);
    let at = |a: f32, b: f32| s.p(pos + fwd * (l * a) + side * (w * b));
    quad(
        mesh,
        [at(1.0, 1.0), at(1.0, -1.0), at(-1.0, -1.0), at(-1.0, 1.0)],
        body,
    );
    if s.px(wid) > 5.0 {
        quad(
            mesh,
            [at(0.5, 0.72), at(0.5, -0.72), at(0.05, -0.8), at(0.05, 0.8)],
            rgba(18, 22, 30, 230),
        );
        let tail = if braking {
            rgba(255, 40, 40, 255)
        } else {
            rgba(110, 24, 24, 255)
        };
        quad(
            mesh,
            [
                at(-0.82, 0.85),
                at(-0.82, -0.85),
                at(-1.0, -0.85),
                at(-1.0, 0.85),
            ],
            tail,
        );
    }
}

/// Which cars get sensor rays drawn, per the current view mode.
fn sensor_targets(world: &World, selected: Option<usize>, mode: SensorView) -> Vec<usize> {
    // The selection can outlive a car: lowering the population removes cars from the end.
    let selected = selected.filter(|&i| i < world.cars.len());
    match mode {
        SensorView::Off => Vec::new(),
        SensorView::Selected => selected.into_iter().collect(),
        SensorView::All => (0..world.cars.len())
            .filter(|&i| world.cars[i].is_alive())
            .collect(),
        SensorView::Top10 => {
            let mut alive: Vec<usize> = (0..world.cars.len())
                .filter(|&i| world.cars[i].is_alive())
                .collect();
            // partial select is O(n): only the top 10 matter, not their full order
            let further = |&a: &usize, &b: &usize| {
                world.cars[b]
                    .best_progress
                    .total_cmp(&world.cars[a].best_progress)
            };
            if alive.len() > 10 {
                alive.select_nth_unstable_by(9, further);
                alive.truncate(10);
            }
            alive.extend(selected.filter(|i| !alive.contains(i) && world.cars[*i].is_alive()));
            alive
        }
    }
}

pub fn draw_cars(s: &Scene, world: &World, cfg: &Config, opts: &ViewOpts, selected: Option<usize>) {
    let leader = world.leader();
    let mut mesh = Mesh::default();
    mesh.reserve_vertices(world.cars.len() * 12);
    mesh.reserve_triangles(world.cars.len() * 6);
    let c = &cfg.car;
    // anything whose centre is this far outside the view can't reach into it
    let visible = s.rect.expand(s.px(c.length.max(c.width)).max(8.0) + 4.0);
    for alive_pass in [false, true] {
        for car in &world.cars {
            if car.is_alive() != alive_pass
                || (!alive_pass && !opts.show_dead)
                || !visible.contains(s.p(car.pos))
            {
                continue;
            }
            let body = match car.state {
                CarState::Alive => car_color(car.id),
                CarState::Finished => rgba(250, 214, 80, 255),
                _ => rgba(120, 124, 134, 90),
            };
            let pose = Pose {
                pos: car.pos,
                heading: car.heading,
                len: c.length,
                wid: c.width,
            };
            push_vehicle(&mut mesh, s, &pose, body, car.brake > 0.05);
        }
    }
    s.painter.add(Shape::mesh(mesh));

    // outline the leader (gold) and the selected car (white)
    for (idx, color) in [
        (leader, rgba(255, 210, 60, 255)),
        (selected, Color32::WHITE),
    ] {
        if let Some(car) = idx.and_then(|i| world.cars.get(i)) {
            let r = s.px(c.length * 0.8).max(7.0);
            s.painter
                .circle_stroke(s.p(car.pos), r, Stroke::new(1.5, color));
        }
    }
}

pub fn draw_ghost(s: &Scene, world: &World, cfg: &Config) {
    if let Some((pos, heading)) = world.ghost_at(world.time) {
        let mut mesh = Mesh::default();
        let pose = Pose {
            pos,
            heading,
            len: cfg.car.length,
            wid: cfg.car.width,
        };
        push_vehicle(&mut mesh, s, &pose, rgba(120, 220, 255, 110), false);
        s.painter.add(Shape::mesh(mesh));
    }
}

pub fn draw_sensors(
    s: &Scene,
    world: &World,
    cfg: &Config,
    opts: &ViewOpts,
    selected: Option<usize>,
) {
    let targets = sensor_targets(world, selected, opts.sensors);
    let many = targets.len() > 12;
    for &i in &targets {
        let strong = Some(i) == selected;
        let alpha = if strong {
            235
        } else if many {
            40
        } else {
            110
        };
        draw_car_rays(s, &world.cars[i], cfg, alpha, opts.hits && !many);
    }
    if opts.wedge
        && let Some(car) = selected
            .and_then(|i| world.cars.get(i))
            .filter(|c| c.is_alive())
    {
        draw_fov_wedge(s, &world.track, car, cfg);
    }
}

fn draw_car_rays(s: &Scene, car: &Car, cfg: &Config, alpha: u8, hits: bool) {
    if !car.has_sensed() {
        return; // just spawned: nothing measured yet, so nothing true to draw
    }
    let width = s.px(1.6).clamp(1.0, 2.5);
    let dirs = Car::ray_dirs(car.sense_heading, car.sensors.len(), cfg.sensors.fov_deg);
    let origin = car.sense_pos;
    for (&d, dir) in car.sensors.iter().zip(dirs) {
        let end = origin + dir * (d * cfg.sensors.range);
        let color = proximity_color(d, alpha);
        s.painter
            .line_segment([s.p(origin), s.p(end)], Stroke::new(width, color));
        if hits && d < 0.999 {
            s.painter.circle_filled(s.p(end), 3.0, color);
        }
    }
}

/// Translucent camera-style cone showing the sensor field of view. Its edge follows the road
/// edges (it is cut off wherever a ray would hit one), so it never spills onto the grass.
fn draw_fov_wedge(s: &Scene, track: &Track, car: &Car, cfg: &Config) {
    const SEGS: usize = 128;
    let range = cfg.sensors.range;
    // same pose the rays are drawn from, so the cone and the rays line up
    let (origin, heading) = (car.sense_pos, car.sense_heading);
    let dirs: Vec<Vec2> = Car::ray_dirs(heading, SEGS + 1, cfg.sensors.fov_deg).collect();
    let mut dists = [0.0; SEGS + 1];
    track.cast_fan(
        origin,
        heading,
        cfg.sensors.fov_deg.to_radians(),
        &dirs,
        range,
        car.idx,
        &mut dists,
    );
    let mut mesh = Mesh::default();
    mesh.colored_vertex(s.p(origin), rgba(90, 170, 255, 80));
    for (&dir, &dist) in dirs.iter().zip(&dists) {
        let fade = 1.0 - 0.75 * (dist / range);
        mesh.colored_vertex(
            s.p(origin + dir * dist),
            rgba(90, 170, 255, (34.0 * fade) as u8),
        );
    }
    for k in 0..SEGS as u32 {
        mesh.add_triangle(0, k + 1, k + 2);
    }
    s.painter.add(Shape::mesh(mesh));
}

fn text_box(painter: &Painter, pos: Pos2, text: String, color: Color32) {
    let galley = painter.layout_no_wrap(text, FontId::monospace(11.0), color);
    let rect = Align2::LEFT_TOP.anchor_size(pos, galley.size());
    painter.rect_filled(
        rect.expand(4.0),
        4.0,
        Color32::from_rgba_unmultiplied(8, 10, 14, 200),
    );
    painter.galley(rect.min, galley, color);
}

/// Developer-mode overlay for one car: collision circle, velocity, centerline link, label.
pub fn draw_dev_overlay(s: &Scene, world: &World, cfg: &Config, opts: &ViewOpts, car: &Car) {
    let p = s.p(car.pos);
    if opts.collision {
        let stroke = Stroke::new(1.0, rgba(255, 90, 90, 220));
        if cfg.car.physics == PhysicsModel::Realistic {
            // the realistic model collides with the body's four corners
            let fwd = Vec2::from_angle(car.heading);
            let (f, l) = (
                fwd * (cfg.car.length * 0.5),
                fwd.perp() * (cfg.car.width * 0.5),
            );
            let outline = [f + l, f - l, -f - l, -f + l]
                .map(|c| s.p(car.pos + c))
                .to_vec();
            s.painter.add(Shape::closed_line(outline, stroke));
        } else {
            let r = s.px(cfg.car.length * 0.3);
            s.painter.circle_stroke(p, r.max(3.0), stroke);
        }
        let c = world.track.center[car.idx];
        s.painter
            .line_segment([p, s.p(c)], Stroke::new(1.0, rgba(255, 120, 255, 180)));
        s.painter
            .circle_filled(s.p(c), 3.0, rgba(255, 120, 255, 220));
    }
    if opts.vectors {
        s.painter.line_segment(
            [p, s.p(car.pos + car.vel * 0.3)],
            Stroke::new(2.0, rgba(255, 220, 60, 240)),
        );
        let h = Vec2::from_angle(car.heading) * (cfg.car.length * 1.3);
        s.painter.line_segment(
            [p, s.p(car.pos + h)],
            Stroke::new(1.5, rgba(255, 255, 255, 200)),
        );
    }
    let lateral = world.track.lateral_offset(car.pos, car.idx);
    let label = format!(
        "#{}  {:>3.0} u/s\nslip {:+.0}  lat {:+.0}\nprog {:.0}%",
        car.id,
        car.speed(),
        car.v_lat,
        lateral,
        car.progress / (cfg.race.laps as f32 * world.track.length) * 100.0
    );
    text_box(s.painter, p + egui::vec2(16.0, -34.0), label, TEXT);
}

pub fn draw_labels(s: &Scene, world: &World) {
    let mut alive: Vec<&Car> = world.cars.iter().filter(|c| c.is_alive()).collect();
    alive.sort_unstable_by(|a, b| {
        b.best_progress
            .partial_cmp(&a.best_progress)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for (rank, car) in alive.iter().take(5).enumerate() {
        s.painter.text(
            s.p(car.pos) + egui::vec2(8.0, -8.0),
            Align2::LEFT_BOTTOM,
            format!("{}", rank + 1),
            FontId::monospace(12.0),
            TEXT,
        );
    }
}

pub fn draw_trail(s: &Scene, car: &Car) {
    let pts: Vec<Pos2> = car.trail.iter().map(|&p| s.p(p)).collect();
    if pts.len() > 1 {
        s.painter
            .add(Shape::line(pts, Stroke::new(1.5, rgba(255, 255, 255, 120))));
    }
}

pub fn draw_hud(s: &Scene, lines: &[String]) {
    text_box(
        s.painter,
        s.rect.min + egui::vec2(12.0, 12.0),
        lines.join("\n"),
        TEXT,
    );
}

/// Control-point handles for the track editor.
pub fn draw_editor_points(s: &Scene, points: &[Vec2], hovered: Option<usize>, error: bool) {
    let line = if error {
        rgba(255, 90, 90, 220)
    } else {
        rgba(255, 255, 255, 90)
    };
    if points.len() > 1 {
        s.painter.add(Shape::closed_line(
            points.iter().map(|&p| s.p(p)).collect(),
            Stroke::new(1.0, line),
        ));
    }
    for (i, &p) in points.iter().enumerate() {
        let hot = Some(i) == hovered;
        let center = s.p(p);
        s.painter.circle_filled(
            center,
            if hot { 8.0 } else { 6.0 },
            if i == 0 {
                rgba(90, 220, 120, 255)
            } else {
                rgba(255, 200, 70, 255)
            },
        );
        s.painter.circle_stroke(
            center,
            if hot { 8.0 } else { 6.0 },
            Stroke::new(1.5, Color32::BLACK),
        );
    }
}

/// The human-driven car: white, with a ring so it stands out from the population.
pub fn draw_player(s: &Scene, car: &Car, cfg: &Config) {
    let mut mesh = Mesh::default();
    let pose = Pose {
        pos: car.pos,
        heading: car.heading,
        len: cfg.car.length,
        wid: cfg.car.width,
    };
    push_vehicle(&mut mesh, s, &pose, Color32::WHITE, car.brake > 0.05);
    s.painter.add(Shape::mesh(mesh));
    let r = s.px(cfg.car.length * 0.9).max(9.0);
    s.painter
        .circle_stroke(s.p(car.pos), r, Stroke::new(2.0, rgba(120, 220, 255, 230)));
}

/// Grass and gravel past the road edge, and the barrier at its far side (runoff walls).
pub fn draw_runoff(s: &Scene, t: &Track, runoff: f32) {
    let n = t.n();
    let half = t.width * 0.5;
    let mut mesh = Mesh::default();
    for (sign, edge) in [(1.0, &t.left), (-1.0, &t.right)] {
        let base = mesh.vertices.len() as u32;
        for (i, &e) in edge.iter().enumerate() {
            let out = t.center[i] + t.dir[i].perp() * (sign * (half + runoff));
            mesh.colored_vertex(s.p(e), RUNOFF);
            mesh.colored_vertex(s.p(out), RUNOFF);
        }
        for i in 0..n as u32 {
            let (a, b) = (base + 2 * i, base + 2 * ((i + 1) % n as u32));
            mesh.add_triangle(a, a + 1, b);
            mesh.add_triangle(a + 1, b + 1, b);
        }
    }
    s.painter.add(Shape::mesh(mesh));
    for sign in [1.0, -1.0] {
        let barrier: Vec<Pos2> = (0..n)
            .map(|i| s.p(t.center[i] + t.dir[i].perp() * (sign * (half + runoff))))
            .collect();
        s.painter.add(Shape::closed_line(
            barrier,
            Stroke::new(s.px(3.0).clamp(1.0, 4.0), rgba(200, 200, 210, 220)),
        ));
    }
}

/// Skid marks: one dark quad per stretch, fainter for lighter slides.
pub fn draw_skids<'a>(s: &Scene, skids: impl Iterator<Item = &'a Skid>, width: f32) {
    let half = width * 0.5;
    let mut mesh = Mesh::default();
    for k in skids {
        let along = k.to - k.from;
        if along.length_sq() < 1e-6 {
            continue;
        }
        let side = along.normalized().perp() * half;
        let color = Color32::from_rgba_premultiplied(0, 0, 0, (k.strength * 110.0) as u8);
        quad(
            &mut mesh,
            [
                s.p(k.from + side),
                s.p(k.to + side),
                s.p(k.to - side),
                s.p(k.from - side),
            ],
            color,
        );
    }
    s.painter.add(Shape::mesh(mesh));
}

/// Usage of a tire's grip as a colour: grey well inside the limit, amber near it, red past it.
fn grip_color(usage: f32, alpha: u8) -> Color32 {
    if usage < 0.8 {
        rgba(150, 156, 168, alpha)
    } else if usage < 0.98 {
        rgba(255, 190, 60, alpha)
    } else {
        rgba(255, 60, 50, alpha)
    }
}

/// Tire temperature as a colour: blue cold, green in the window, red hot.
fn temp_color(temp: f32, optimal: f32, window: f32) -> Color32 {
    let t = ((temp - optimal) / window).clamp(-1.0, 1.0);
    if t < 0.0 {
        let k = -t;
        rgba(
            (60.0 + 20.0 * (1.0 - k)) as u8,
            (200.0 - 90.0 * k) as u8,
            (90.0 + 160.0 * k) as u8,
            255,
        )
    } else {
        rgba(
            (80.0 + 175.0 * t) as u8,
            (200.0 - 150.0 * t) as u8,
            (90.0 - 50.0 * t) as u8,
            255,
        )
    }
}

/// The selected car's four wheels, steered, coloured by how much of their grip they use.
pub fn draw_wheels(s: &Scene, car: &Car, veh: &Vehicle) {
    let body = car.body();
    let (steer_l, steer_r) = veh.steer_angles(car.steer);
    let (dia, wid) = veh.tire_size();
    for k in 0..4 {
        let angle = body.heading
            + match k {
                0 => steer_l,
                1 => steer_r,
                _ => 0.0,
            };
        let at = veh.wheel_pos(&body, k);
        let (f, l) = (
            Vec2::from_angle(angle) * (dia * 0.5),
            Vec2::from_angle(angle).perp() * (wid * 0.5),
        );
        let corners = [at + f + l, at + f - l, at - f - l, at - f + l];
        let mut mesh = Mesh::default();
        let t = car.chassis.tires[k];
        quad(&mut mesh, corners.map(|c| s.p(c)), grip_color(t.usage, 235));
        s.painter.add(Shape::mesh(mesh));
    }
}

/// Gauges for one car in the corner of the view: speed and gear, revs, pedals and steering, a
/// g-g circle, and (realistic model) each tire's temperature and grip use.
pub fn draw_dashboard(s: &Scene, car: &Car, cfg: &Config) {
    let realistic = cfg.car.physics == PhysicsModel::Realistic;
    let size = egui::vec2(if realistic { 430.0 } else { 300.0 }, 128.0);
    let rect = Rect::from_min_size(s.rect.max - size - egui::vec2(12.0, 12.0), size);
    let p = s.painter;
    p.rect_filled(rect, 8.0, Color32::from_rgba_unmultiplied(8, 10, 14, 215));
    let font = |size: f32| FontId::monospace(size);
    let at = |x: f32, y: f32| rect.min + egui::vec2(x, y);

    // speed, gear, revs
    let kmh = car.speed() * METERS_PER_UNIT * 3.6;
    p.text(
        at(14.0, 10.0),
        Align2::LEFT_TOP,
        format!("{kmh:>3.0}"),
        font(34.0),
        TEXT,
    );
    p.text(
        at(92.0, 32.0),
        Align2::LEFT_TOP,
        "km/h",
        font(11.0),
        Color32::GRAY,
    );
    if realistic {
        let ch = &car.chassis;
        let r = &cfg.car.real;
        p.text(
            at(130.0, 10.0),
            Align2::LEFT_TOP,
            format!("{}", ch.gear + 1),
            font(34.0),
            ORANGE_TEXT,
        );
        let bar = Rect::from_min_size(at(14.0, 56.0), egui::vec2(140.0, 9.0));
        p.rect_filled(bar, 2.0, rgba(40, 44, 54, 255));
        let share = (ch.rpm / r.redline_rpm).clamp(0.0, 1.0);
        let color = if ch.rpm >= r.shift_rpm {
            rgba(255, 70, 60, 255)
        } else if share > 0.75 {
            rgba(255, 200, 60, 255)
        } else {
            rgba(90, 220, 120, 255)
        };
        p.rect_filled(
            Rect::from_min_size(bar.min, egui::vec2(bar.width() * share, bar.height())),
            2.0,
            color,
        );
        let shift = bar.left() + bar.width() * (r.shift_rpm / r.redline_rpm).clamp(0.0, 1.0);
        p.line_segment(
            [
                pos2(shift, bar.top() - 2.0),
                pos2(shift, bar.bottom() + 2.0),
            ],
            Stroke::new(1.5, Color32::WHITE),
        );
        p.text(
            at(14.0, 68.0),
            Align2::LEFT_TOP,
            format!("{:>5.0} rpm  fuel {:.1} kg", ch.rpm, ch.fuel),
            font(10.0),
            Color32::GRAY,
        );
        let mut aids = Vec::new();
        if ch.tc < 0.99 {
            aids.push("TC");
        }
        if ch.abs.iter().any(|&a| a < 0.99) {
            aids.push("ABS");
        }
        if !aids.is_empty() {
            p.text(
                at(110.0, 10.0),
                Align2::RIGHT_TOP,
                aids.join(" "),
                font(10.0),
                rgba(255, 200, 60, 255),
            );
        }
    }

    // pedals and steering
    let pedal = |x: f32, v: f32, color: Color32| {
        let r = Rect::from_min_size(at(x, 84.0), egui::vec2(10.0, 34.0));
        p.rect_filled(r, 2.0, rgba(40, 44, 54, 255));
        let h = r.height() * v.clamp(0.0, 1.0);
        p.rect_filled(
            Rect::from_min_max(pos2(r.left(), r.bottom() - h), r.max),
            2.0,
            color,
        );
    };
    pedal(14.0, car.brake, rgba(255, 70, 60, 255));
    pedal(28.0, car.gas, rgba(90, 220, 120, 255));
    let wheel = Rect::from_min_size(at(48.0, 96.0), egui::vec2(106.0, 8.0));
    p.rect_filled(wheel, 2.0, rgba(40, 44, 54, 255));
    let x = wheel.center().x + car.steer.clamp(-1.0, 1.0) * wheel.width() * 0.5;
    p.line_segment(
        [
            pos2(wheel.center().x, wheel.top()),
            pos2(wheel.center().x, wheel.bottom()),
        ],
        Stroke::new(1.0, Color32::GRAY),
    );
    p.circle_filled(pos2(x, wheel.center().y), 5.0, ORANGE_TEXT);

    // g-g circle: rings at 1 g and 2 g, braking at the bottom
    let c = at(215.0, 64.0);
    let radius = 50.0;
    for (g, a) in [(1.0, 90), (2.0, 160)] {
        p.circle_stroke(
            c,
            radius * g / 2.0,
            Stroke::new(1.0, rgba(120, 130, 150, a)),
        );
    }
    p.line_segment(
        [c - egui::vec2(radius, 0.0), c + egui::vec2(radius, 0.0)],
        Stroke::new(0.5, rgba(120, 130, 150, 90)),
    );
    p.line_segment(
        [c - egui::vec2(0.0, radius), c + egui::vec2(0.0, radius)],
        Stroke::new(0.5, rgba(120, 130, 150, 90)),
    );
    let (gx, gy) = (car.chassis.ay / GRAVITY, car.chassis.ax / GRAVITY);
    let dot = c + egui::vec2(-gx, -gy).clamp(egui::vec2(-2.2, -2.2), egui::vec2(2.2, 2.2))
        * (radius / 2.0);
    p.circle_filled(dot, 4.5, ORANGE_TEXT);
    p.text(
        c + egui::vec2(radius + 2.0, -radius),
        Align2::LEFT_TOP,
        format!("{:.1} g", (gx * gx + gy * gy).sqrt()),
        font(10.0),
        Color32::GRAY,
    );

    // tires, laid out like the car seen from above
    if realistic {
        let r = &cfg.car.real;
        for k in 0..4 {
            let t = car.chassis.tires[k];
            let (col, row) = (
                if k % 2 == 0 { 0.0 } else { 1.0 },
                if k < 2 { 0.0 } else { 1.0 },
            );
            let tr = Rect::from_min_size(
                at(300.0 + col * 62.0, 12.0 + row * 58.0),
                egui::vec2(52.0, 50.0),
            );
            p.rect_filled(
                tr,
                5.0,
                temp_color(t.temp, r.tire_optimal_temp, r.tire_temp_window),
            );
            p.rect_stroke(
                tr,
                5.0,
                Stroke::new(2.5, grip_color(t.usage, 255)),
                egui::StrokeKind::Inside,
            );
            p.text(
                tr.center() - egui::vec2(0.0, 8.0),
                Align2::CENTER_CENTER,
                format!("{:.0}C", t.temp),
                font(12.0),
                Color32::BLACK,
            );
            let wear = format!("{:.0}%", (1.0 - t.wear) * 100.0);
            let surf = match t.surface {
                Surface::Asphalt => wear,
                other => other.label().to_string(),
            };
            p.text(
                tr.center() + egui::vec2(0.0, 9.0),
                Align2::CENTER_CENTER,
                surf,
                font(10.0),
                Color32::BLACK,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::build_track;

    #[test]
    fn a_stale_selection_never_indexes_past_the_cars() {
        let mut cfg = Config::default();
        cfg.race.population = 18;
        let world = World::new(&cfg, build_track(&cfg).unwrap());
        for mode in SensorView::ALL {
            for selected in [None, Some(0), Some(17), Some(18), Some(5000)] {
                let targets = sensor_targets(&world, selected, mode);
                assert!(
                    targets.iter().all(|&i| i < world.cars.len()),
                    "{mode:?} with selection {selected:?} gave {targets:?}"
                );
            }
        }
    }
}
