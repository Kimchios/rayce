<div align="center">

# rayce

**cars that teach themselves to drive. you just watch.**

[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f?style=flat-square)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024_edition-f74c00?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org)
[![egui](https://img.shields.io/badge/ui-egui-4a90e2?style=flat-square)](https://github.com/emilk/egui)
[![Tested on macOS](https://img.shields.io/badge/tested_on-macOS-999999?style=flat-square&logo=apple&logoColor=white)](#limits)
[![CI](https://img.shields.io/github/actions/workflow/status/Kimchios/rayce/ci.yml?branch=main&label=ci&style=flat-square)](https://github.com/Kimchios/rayce/actions)
[![Stars](https://img.shields.io/github/stars/Kimchios/rayce?style=flat-square&color=f5c518)](https://github.com/Kimchios/rayce/stargazers)

<img src="docs/dev-mode.png" alt="Rayce in developer mode on the Grand Prix track" width="100%">

</div>

Rayce is a racing sandbox where nobody tells the cars how to drive. Every car has ray sensors and a tiny neural network. They start out knowing nothing and crash a lot. The ones that got furthest breed the next generation, and after a few dozen generations they lap the track, then start hunting for the fastest line.

Everything is live. Car physics, sensors, network shape, the genetic algorithm, the track, the fitness rules. Developer mode shows what each car sees and what its brain is doing.

## Run it

You need a recent stable Rust toolchain.

```bash
cargo run --release
```

To skip the first generations of cars driving into walls, pre-train before the window opens:

```bash
cargo run --release -- --track grandprix --warmup 25 --dev
```

## What you can change

All of it is in the left panel and applies live, except where noted.

| Tab | What's in it |
| --- | --- |
| **Race** | training mode, endless mode, cars, time limit, stall timeout, laps, finish and speed bonus, seed, save/load config and brains |
| **Car** | top speed, acceleration, braking, turn rate, grip (drifty to on rails), input response, size |
| **Sensors** | ray count, field of view (up to 360 deg), range |
| **Evolution** | hidden layers, selection, elitism, crossover, mutation rate, strength and spread, fresh random brains, adaptive mutation, how many weak drivers get replaced |
| **Track** | six presets, seeded random tracks, road width, the editor |
| **View** | camera, which cars show rays, FOV cone, ghost, racing line, trails, overlays |

Ray count and hidden layers change the shape of the network, so they need a fresh population (a button shows up in the top bar). Changing the track keeps your evolved brains and drops them on the new road. Speed goes from 0.1x to 64x, and turbo runs as fast as each frame allows.

Sliders take typed values past their range. The hard limits are 20,000 cars, 1,000 rays, 1,024 neurons per layer and 16 hidden layers.

### Presets

`configs/hyper.json` is the "lots of cars, tuned" setup: 2,500 cars, 31 rays, a `33 -> 32 -> 16 -> 2` network, and the replacement rules below. Load it from the Race tab (*Load preset config*), or start with it:

```bash
cargo run --release -- --config configs/hyper.json
```

Save your own with *Save config*, or print the current settings with `--dump-config`.

### What actually matters

I ran about 200 short training runs on three tracks to see which settings change anything. The short version:

| Setting | Result |
| --- | --- |
| **Ray count** | the big one. 31 rays got within 1% of the best lap seen, 7 rays were 3% to 11% off depending on the other settings |
| **Network size** | barely matters. `[256, 128]` was no better than the tiny `[10, 8]`. Every neuron adds weights to tune, so bigger just learns slower |
| **Field of view, range** | wider and longer is worse. 240 degrees and 450 range both did clearly worse than 180 and 260 |
| **Speed and finish bonus** | no effect in continuous mode. A car only keeps a change if it scores higher, so only the order of scores counts, never their size |
| **Replacing stuck drivers** | this is what brings the crash rate down. With 31 rays, 25% of attempts crash instead of 38% |

More cars doesn't make turbo learn faster (the machine does the same number of car-steps a second), but it explores more at once and learns faster at normal speed.

### Training modes

| Mode | What happens |
| --- | --- |
| **Continuous** (default) | every car has its own brain and trains itself. The moment it dies it respawns with a small tweak of its own best brain, and it only keeps the tweak if it did better. Each car adapts its own step size, and most tweaks only touch a few weights so a tuned driver keeps driving. Once per epoch (as many attempts as there are cars), drivers that are in the weak group and stuck for 8 attempts in a row are replaced by near-copies of the best |
| **Generational** | everyone races, dead cars wait, then the whole population is replaced at once |

Same number of attempts gets the same result. On Speedway every run, in both modes, ends at a 15.0 s lap. Continuous gets there with about a third of the simulated time (89 to 110 minutes against 307 to 343 for 600 attempts per car, two seeds), because nobody sits around dead waiting for the others.

### Endless mode

Cars hit the limit of a track fast, and after that there's nothing left to learn on it. So when the best lap hasn't gotten meaningfully faster (0.25%) for 25 epochs, and at least 5% of the cars finish, they get a new random track. Every level has more bends and a slightly narrower road, down to 64 wide. Their brains come along, so they have to get smarter, not just faster.

It's on by default. Turn it off in the Race tab, change the patience there, or hit *Next track now* to skip ahead.

### Tracks

| Track | What it is |
| --- | --- |
| Oval | the warm-up lap |
| Speedway | wide rounded rectangle, the default, easy to finish |
| Clover | three lobes with tight turns in between |
| Bean | one lumpy curve |
| Serpentine | long straights joined by 180 degree hairpins |
| Grand Prix | loops back on itself, mixed corners, the one that makes them work |
| Random | any seed, with a complexity slider |

## Developer mode

`F1`, or tick *Developer mode*.

| You get | |
| --- | --- |
| **Sensors** | translucent FOV cone that stops at the road edges, rays coloured red (close) to green (far), hit points |
| **Car** | collision circle, velocity and heading vectors, link to the nearest centerline point |
| **Inspector** | live telemetry, per-ray distances, steering and throttle bars |
| **Network diagram** | node colour is activation, edge colour and thickness are weight sign and size |
| **Performance** | frame time, sim steps per second, rays cast per step |

Click any car to inspect it. The racing line of the best lap is drawn on the road, coloured by speed.

## Track editor

<div align="center">
<img src="docs/editor.png" alt="The track editor" width="100%">
</div>

Click the loop to add a point, drag to reshape, right-click a point to delete it. The road rebuilds while you drag and tells you when a curve is too tight for the road width or the road runs into itself. Tracks save to `tracks/*.json`.

## Controls

| Key | Does |
| --- | --- |
| `Space` | pause / play |
| `.` | step once (while paused) |
| `R` | restart the generation |
| `T` | turbo |
| `F` | fit the track in view |
| `F1` | developer mode |

Drag to pan, scroll to zoom, click a car to select it. In the editor: click adds a point, drag moves it, right-click deletes it, middle-drag pans.

## How it works

| Stage | What happens |
| --- | --- |
| **Sense** | each car casts a fan of rays at the road edges. The network gets one normalised distance per ray, plus forward speed and sideways slip |
| **Think** | a small tanh network, `rays + 2 -> 10 -> 8 -> 2` by default (31 rays). Outputs are steering and throttle in [-1, 1]. Negative throttle brakes, cars never reverse |
| **Drive** | 60 Hz fixed step. Drag is tuned so full throttle hits your top speed. Sideways speed decays at the grip rate, so low grip really drifts |
| **Score** | fitness is distance along the centerline. Cars that finish get a bonus that grows the earlier they finish, which is what pushes them from "can finish" to "finishes fast" |
| **Evolve** | continuous: each car keeps its best brain and tweaks it, with a step size that grows when a tweak works and shrinks when it doesn't. Generational: the top cars survive unchanged and the rest are bred with selection, crossover and Gaussian mutation, plus a few fresh random brains |
| **Tracks** | a closed centripetal Catmull-Rom spline resampled into evenly spaced points. Anything that folds over itself gets rejected |

Same seed and same settings give the exact same run.

### Numbers

Measured on an M3 Pro. Headless, 1,000 cars all driving with 31 rays: about 775 simulation steps a second, roughly 0.8 million car-steps a second. The window holds 120 fps (my display's limit) at normal speed with 5,000 cars on screen. Cars update in parallel with `rayon`, and the road and every car are drawn as one mesh each.

<details>
<summary><b>Command line</b></summary>

<br>

| Flag | Does |
| --- | --- |
| `--headless` | no window, one line per generation |
| `--gens <N>` | generations to run headless (default 40) |
| `--config <file>` | load settings from JSON |
| `--track <name>` | `oval`, `speedway`, `clover`, `bean`, `serpentine`, `grandprix`, or `random:<seed>` |
| `--mode <name>` | `continuous` (default) or `generational` |
| `--pop <N>` | population size |
| `--dump-config` | print the effective settings as JSON and exit |
| `--seed <N>` | RNG seed |
| `--load <file>` | start from a saved brain |
| `--save-brain <file>` | headless: save the best brain at the end |
| `--warmup <N>` | GUI: evolve N generations before the window opens |
| `--dev` / `--editor` | GUI: start in developer mode / the track editor |
| `--speed <X>` / `--turbo` | GUI: starting speed |
| `--screenshot <file>` | GUI: save a PNG of the window and quit (`--after <s>` sets the delay) |

Headless is the quick way to check that a settings change actually helps:

```bash
cargo run --release -- --headless --track random:42 --pop 500 --gens 60 --save-brain brains/mine.json
```

</details>

<details>
<summary><b>Project layout</b></summary>

<br>

| File | Does |
| --- | --- |
| `main.rs` | CLI and startup |
| `config.rs` | every setting, serde-serializable |
| `brain.rs` | the network, mutation, crossover, save/load |
| `car.rs` | physics, sensors, race bookkeeping |
| `track.rs` | spline tracks, validation, presets, raycasts |
| `evolution.rs` | selection, breeding, per-car lineages, culling |
| `ladder.rs` | endless mode: when a track counts as mastered, and the next one |
| `sim.rs` | the world and the generation loop |
| `headless.rs` | windowless runner |
| `app.rs` | eframe app, frame loop, input |
| `panels.rs` | settings, inspector, plots, network diagram |
| `render.rs` | road, cars, sensors, overlays |
| `view.rs` | camera and display options |
| `editor.rs` | track editor |

Checks:

```bash
cargo fmt --check && cargo clippy --all-targets -- -D warnings && cargo test
```

</details>

## Limits

- Lap times plateau. On Speedway every run lands on about 15.0 s, which is as fast as this track and these car settings allow. To go faster, change the car (top speed, acceleration, grip) and they re-adapt. Endless mode is there for the rest.
- Cars don't see or hit each other. They race the clock, not each other.
- I've only run it on macOS. It's built on eframe so Linux and Windows should work, but I haven't tried.
- A saved brain only fits a network of the same shape. Loading one changes your ray and layer settings to match.

## License

MIT. See [LICENSE](LICENSE).
