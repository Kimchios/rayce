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
| **Race** | training mode, endless mode, cars, time limit, stall timeout, laps, walls (crash, bounce with bounciness and wall friction, or runoff with kerbs, grass and a barrier), finish and speed bonus, seed, save/load config and brains |
| **Car** | physics model (realistic or arcade), seven car presets, and every realistic setting: engine torque curve, gearbox and shift points, drive layout and differential, mass and fuel, brakes, ABS, traction control, tires (grip, Pacejka curves, temperature window, heating, wear), aerodynamics, steering lock and Ackermann, weight distribution, centre of gravity, suspension frequency and damping, roll balance. Arcade: top speed, acceleration, braking, turn rate, grip |
| **Sensors** | ray count, field of view (up to 360 deg), range, and extra inputs: speed, slide, yaw rate, g-forces, road direction at points ahead, position on the road, tire grip in use, engine speed and gear, wall or grass contact. Outputs: separate gas and brake pedals, memory cells |
| **Evolution** | hidden layers and their activation (tanh, ReLU, leaky ReLU, softsign), selection, elitism, crossover, mutation rate, strength and spread, fresh random brains, adaptive mutation, how many weak drivers get replaced |
| **Track** | six presets, seeded random tracks, road width, hills, banking, the editor, conditions (wetness, track grip, air temperature, wind) |
| **View** | camera, which cars show rays, FOV cone, dashboard, wheels, skid marks, ghost, racing line, trails, overlays |

Sensors, outputs, hidden layers and the activation change the shape of the network, so they need a fresh population (a button shows up in the top bar). Changing the track keeps your evolved brains and drops them on the new road. Speed goes from 0.1x to 64x, and turbo runs as fast as each frame allows.

Sliders take typed values past their range. The hard limits are 20,000 cars, 1,000 rays, 1,024 neurons per layer and 16 hidden layers.

### Car physics

The realistic model (the default) is a rigid body on four wheels that each spin on their own, stepped at 120 Hz:

| Part | What it does |
| --- | --- |
| **Engine** | torque curve from idle through its peak to the redline, rev limiter, engine braking on a closed throttle, clutch slip when pulling away, fuel burned by output (the car gets lighter) |
| **Drivetrain** | gearbox that shifts on road speed (with a moment of no drive per shift), final drive, losses, rear/front/all-wheel drive, open, limited-slip or locked differentials |
| **Tires** | slip ratio and slip angle through Pacejka magic-formula curves, combined in a friction ellipse: too much power spins the wheels, too much brake locks them and a locked front stops steering. Cornering force builds up over the tire's relaxation length. Grip drops with load, peaks in a temperature window, and fades as the tire wears. Tires heat from sliding and flexing and cool in the airflow. Pressure is set cold and rises with temperature (gas law); away from its best hot pressure the tire loses grip, and softer tires corner stiffer and roll heavier. Camber (static per axle, changed by body roll, partly recovered by the geometry) shifts grip through the MF-Tyre PDY3 term and adds camber thrust. Curve shapes follow published MF-Tyre fits |
| **Brakes** | front/rear bias, discs that heat with every stop, cool in the airflow, and fade when they get too hot |
| **Driver aids** | ABS backs off a wheel that starts to lock, traction control trims torque while the driven wheels spin |
| **Chassis** | the body rolls and pitches on springs, anti-roll bars and dampers (stiffness from the roll and pitch per g you set, inertia from the car's size). Load reaches the tires partly through the roll centres at once and partly through the springs, split front/rear by the roll balance; an inside wheel can lift. Ackermann steering |
| **Air and track** | drag and downforce growing with speed squared (the balance moves forward as the nose dives under braking), wind, rolling resistance, wetness, track grip, ambient temperature; kerbs and grass under each wheel in runoff mode. Tracks have hills (gravity slows climbs and speeds descents, crests lighten the car, dips press it down) and banked corners (gravity pulls toward the inside, cornering presses the car into the banking) |

A world unit is 0.175 m, so the default car is 4.55 m long and the default road 16.8 m wide. Presets: GT3 race car, Formula (open wheeler), hot hatch, drift car, rally car, racing kart, muscle car. They do 0-100 km/h and top speed about like the real thing (a test checks it).

Walls can crash the car (default), bounce it (impulses with restitution, Coulomb friction while scraping, spin from off-centre hits), or give way to runoff: kerbs, then grass with half the grip and lots of drag, then a barrier. With bouncing walls the cars find the wall-ride trick on their own: on Speedway they lap in about 25 s against 35 s with crash walls.

### Drive it yourself

Press `P` (or *Drive yourself*) to put a car of your own on the track, on the same physics as everyone else. Arrows or WASD. The dashboard and inspector follow your car, and your best lap shows next to the AI's record.

### Presets

Example setups live in `configs/`. Load one from the Race tab (*Load preset config*), or start with it:

```bash
cargo run --release -- --config configs/wall-ride.json
```

| File | What it is |
| --- | --- |
| `wall-ride.json` | GT3 cars with bouncing walls: watch them learn to lean on the wall through corners |
| `formula-wet.json` | Formula cars on wet-weather tires, on a wet Grand Prix track with kerbs, grass and a barrier |
| `karts.json` | racing karts on Clover, runoff walls |
| `drift.json` | drift cars on Serpentine with bouncing walls |
| `arcade.json` | the original arcade physics, 1,000 cars |

Save your own with *Save config*, or print the current settings with `--dump-config` (combine with `--car`, `--walls`, `--wet` to make new ones).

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
| **Car** | wheels coloured by grip use, collision circle, velocity and heading vectors, link to the nearest centerline point |
| **Dashboard** | speed, gear and revs, pedals and steering, a g-g circle, the four tires' temperature and grip, ABS and TC lights |
| **Inspector** | live telemetry (speed, g-forces, gear, revs, fuel, each tire's load, grip use, temperature, wear, slip and surface), speed, pedal and g-g plots, per-ray distances, every output |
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
| `P` | drive a car yourself (arrows or WASD), racing the AI on the same physics |
| `F` | fit the track in view |
| `F1` | developer mode |

Drag to pan, scroll to zoom, click a car to select it. In the editor: click adds a point, drag moves it, right-click deletes it, middle-drag pans.

## How it works

| Stage | What happens |
| --- | --- |
| **Sense** | each car casts a fan of rays at the road edges. The network gets one normalised distance per ray, plus whichever extra inputs are on (by default speed, slide, yaw rate, g-forces, the road's direction at three points ahead, and tire grip in use) |
| **Think** | a small network, `41 -> 10 -> 8 -> 2` by default (31 rays plus 10 other inputs). Hidden neurons use tanh, ReLU, leaky ReLU or softsign; outputs are tanh. Outputs are steering and throttle (negative brakes), or separate gas and brake pedals, plus optional memory cells fed back next step. Cars never reverse |
| **Drive** | 60 Hz fixed step. **Realistic** (default): the full vehicle model described under [Car physics](#car-physics), at 120 Hz. **Arcade**: drag tuned so full throttle hits your top speed, sideways speed decays at the grip rate |
| **Walls** | crash: touching a wall ends the attempt. Bounce: walls are solid. The car's corners are pushed back onto the road, it bounces with your restitution, and Coulomb friction makes scraping cost speed in proportion to how hard it's pressed into the wall. Hits on one corner spin the car. Cars can learn to lean on a wall through a corner, like Ross Chastain's last-lap wall ride at Martinsville in 2022 |
| **Score** | fitness is distance along the centerline. Cars that finish get a bonus that grows the earlier they finish, which is what pushes them from "can finish" to "finishes fast" |
| **Evolve** | continuous: each car keeps its best brain and tweaks it, with a step size that grows when a tweak works and shrinks when it doesn't. Generational: the top cars survive unchanged and the rest are bred with selection, crossover and Gaussian mutation, plus a few fresh random brains |
| **Tracks** | a closed centripetal Catmull-Rom spline resampled into evenly spaced points. Anything that folds over itself gets rejected |

Same seed and same settings give the exact same run.

### Numbers

Measured on an M3 Pro. 2,000 cars all driving with 31 rays and the realistic model: about 1,500 simulation steps a second, roughly 3 million car-steps a second (arcade physics is a little faster). One car step costs about 2.6 µs on one core: 1.0 µs for the rays, 1.1 µs for the vehicle model, 0.25 µs for the brain. Each car casts its whole ray fan in one pass over the nearby road edges, and each edge is only tested against the one to three rays pointing at it. The window holds 120 fps (my display's limit) at normal speed with 5,000 cars on screen. Cars update in parallel with `rayon`, and the road and every car are drawn as one mesh each. `cargo test --release bench -- --ignored --nocapture` prints the benchmarks.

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
| `--car <name>` | realistic car preset: `gt3`, `formula`, `hothatch`, `drift`, `rally`, `kart`, `muscle` |
| `--physics <name>` | `realistic` (default) or `arcade` |
| `--walls <name>` | `crash` (default), `bounce` or `runoff` |
| `--wet <0..1>` | track wetness |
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
| `brain.rs` | the network, activations, mutation, crossover, save/load |
| `sensors.rs` | which inputs and outputs a brain is wired to |
| `physics.rs` | the realistic vehicle model, surfaces, walls |
| `presets.rs` | ready-made cars |
| `car.rs` | arcade physics, sensing, inputs, race bookkeeping |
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

- Lap times plateau. On Speedway arcade cars land on about 15.0 s and realistic GT3 cars somewhere past 30 s, as fast as the track and the car allow. To go faster, change the car and they re-adapt. Endless mode is there for the rest.
- Cars don't see or hit each other. They race the clock, not each other.
- I've only run it on macOS. It's built on eframe so Linux and Windows should work, but I haven't tried.
- A saved brain only fits a network of the same shape. Loading one switches your sensors, layers and activation to match it (brains carry their sensor layout).
- No simulation is reality. What the realistic model still simplifies: roll and pitch are modelled but not heave (the car never leaves the ground), aero follows pitch but not ride height, a tire's force builds up with one relaxation length rather than a full carcass model, and cars drive on the track surface's slope and banking rather than a full 3D world.

## References

Where the realistic model's numbers come from:

- Tire curves: Pacejka "Magic Formula" ([racer.nl overview](http://www.racer.nl/reference/pacejka.htm)), PAC2002 example coefficients for a 235/60R16 tire ([PacTire .tir file](https://github.com/jcmadsen/PacTire_Matlab/blob/master/pac2002_235_60R16.tir)), a measured fit in [Sensors 18(3) 896](https://www.mdpi.com/1424-8220/18/3/896), shape factors in [arXiv 2504.20863](https://arxiv.org/pdf/2504.20863)
- Camber and pressure: [Intrax on camber](https://www.intraxracing.nl/en/knowledgebase/what-is-camber-and-why-does-it-matter-for-handling/), [iRacing setup guide](https://ir-core-sites.iracing.com/members/pdfs/iRacing_Car_Setup_Guide_20100910.pdf), [cornering stiffness against temperature and pressure (arXiv 2604.02892)](https://arxiv.org/pdf/2604.02892)
- GT3 gearing and engine: [Porsche 911 GT3 R](https://www.theracersgroup.com/racecars/porsche-911-gt3-r-991/), [911 GT3](https://www.supercars.net/blog/2000-porsche-911-gt3/)
- Roll gradient and ride frequency rules of thumb: [suspension design journal](https://sites.google.com/view/designjournal2022/suspension/shock-absorbing-system/calculation)
- The wall ride: Ross Chastain's "Hail Melon" at Martinsville, 2022 ([NASCAR](https://www.nascar.com/news-media/2023/10/24/a-year-later-ross-chastain-grasps-the-impact-of-the-hail-melon/?amp=1))

## License

MIT. See [LICENSE](LICENSE).
