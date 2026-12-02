//! All drawing of the world: road, cars, sensors, overlays. Pure functions of simulation state.
//!
//! Cars and the road are batched into single meshes (no per-car allocations), which is what lets
//! a few thousand cars stay smooth.

use crate::car::{Car, CarState, TRAIL_DT};
use crate::config::Config;
use crate::math::*;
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
    for i in 0..n {
        road.colored_vertex(s.p(t.left[i]), ASPHALT);
        road.colored_vertex(s.p(t.right[i]), ASPHALT);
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
struct Vehicle {
    pos: Vec2,
    heading: f32,
    len: f32,
    wid: f32,
}

fn push_vehicle(mesh: &mut Mesh, s: &Scene, v: &Vehicle, body: Color32, braking: bool) {
    let Vehicle {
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
            alive.sort_unstable_by(|&a, &b| {
                world.cars[b]
                    .best_progress
                    .partial_cmp(&world.cars[a].best_progress)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            alive.truncate(10);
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
    for alive_pass in [false, true] {
        for car in &world.cars {
            if car.is_alive() != alive_pass || (!alive_pass && !opts.show_dead) {
                continue;
            }
            let body = match car.state {
                CarState::Alive => car_color(car.id),
                CarState::Finished => rgba(250, 214, 80, 255),
                _ => rgba(120, 124, 134, 90),
            };
            let pose = Vehicle {
                pos: car.pos,
                heading: car.heading,
                len: c.length,
                wid: c.width,
            };
            push_vehicle(&mut mesh, s, &pose, body, car.throttle < -0.05);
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
        let pose = Vehicle {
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
    let n = car.sensors.len();
    let width = s.px(1.6).clamp(1.0, 2.5);
    for (i, &d) in car.sensors.iter().enumerate() {
        let dir = Vec2::from_angle(Car::ray_angle(car.heading, i, n, cfg.sensors.fov_deg));
        let end = car.pos + dir * (d * cfg.sensors.range);
        let color = proximity_color(d, alpha);
        s.painter
            .line_segment([s.p(car.pos), s.p(end)], Stroke::new(width, color));
        if hits && d < 0.999 {
            s.painter.circle_filled(s.p(end), 3.0, color);
        }
    }
}

/// Translucent camera-style cone showing the sensor field of view. Its edge follows the road
/// edges (it is cut off wherever a ray would hit one), so it never spills onto the grass.
fn draw_fov_wedge(s: &Scene, track: &Track, car: &Car, cfg: &Config) {
    let segs = 128;
    let range = cfg.sensors.range;
    let mut mesh = Mesh::default();
    mesh.colored_vertex(s.p(car.pos), rgba(90, 170, 255, 80));
    for k in 0..=segs {
        let dir = Vec2::from_angle(Car::ray_angle(
            car.heading,
            k,
            segs + 1,
            cfg.sensors.fov_deg,
        ));
        let dist = track.cast_ray(car.pos, dir, range, car.idx);
        let fade = 1.0 - 0.75 * (dist / range);
        mesh.colored_vertex(
            s.p(car.pos + dir * dist),
            rgba(90, 170, 255, (34.0 * fade) as u8),
        );
    }
    for k in 0..segs as u32 {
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
        let r = s.px(cfg.car.length * 0.3);
        s.painter
            .circle_stroke(p, r.max(3.0), Stroke::new(1.0, rgba(255, 90, 90, 220)));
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
