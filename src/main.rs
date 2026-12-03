//! Rayce: watch a population of cars with ray sensors and tiny neural networks evolve to
//! race a track as fast as possible.

mod app;
mod brain;
mod car;
mod config;
mod editor;
mod evolution;
mod headless;
mod ladder;
mod math;
mod panels;
mod physics;
mod presets;
mod render;
mod sensors;
mod sim;
mod track;
mod view;

use config::{Config, TrackKind};
use sim::{World, build_track};
use track::Preset;

const HELP: &str = "\
rayce - neuroevolution racing sandbox

USAGE:
    rayce [OPTIONS]

OPTIONS:
    --headless             run evolution without a window, one line per generation
    --gens <N>             generations to run in headless mode (default 40)
    --config <file>        load settings from a JSON file
    --track <name>         preset name (oval, speedway, clover, bean, serpentine, grandprix)
                           or random:<seed>
    --mode <name>          generational or continuous (default continuous)
    --car <name>           realistic car preset: gt3, formula, hothatch, drift, rally, kart, muscle
    --physics <name>       realistic (default) or arcade
    --walls <name>         crash (default), bounce or runoff
    --wet <0..1>           track wetness
    --pop <N>              population size
    --seed <N>             RNG seed
    --load <file>          seed the population from a saved brain
    --save-brain <file>    headless: save the best brain when done
    --dump-config          print the effective settings as JSON and exit
    --warmup <N>           GUI: evolve N generations before the window opens
    --dev                  GUI: start in developer mode
    --editor               GUI: start in the track editor
    --speed <X>            GUI: initial simulation speed multiplier
    --turbo                GUI: start in turbo mode
    --screenshot <file>    GUI: save a PNG of the window and quit (see --after)
    --after <seconds>      GUI: seconds to wait before the screenshot (default 3)
    -h, --help             show this help

KEYS:
    P drive a car yourself (arrows or WASD)
    Space pause   . step   R restart generation   T turbo   F fit camera   F1 developer mode
";

struct Args {
    headless: bool,
    dump_config: bool,
    gens: usize,
    warmup: usize,
    load: Option<String>,
    save: Option<String>,
    dev: bool,
    editor: bool,
    turbo: bool,
    speed: f32,
    screenshot: Option<String>,
    after: f32,
    cfg: Config,
}

fn parse_args() -> Result<Args, String> {
    let mut it = std::env::args().skip(1);
    let mut a = Args {
        headless: false,
        dump_config: false,
        gens: 40,
        warmup: 0,
        load: None,
        save: None,
        dev: false,
        editor: false,
        turbo: false,
        speed: 1.0,
        screenshot: None,
        after: 3.0,
        cfg: Config::default(),
    };
    let (mut track, mut pop, mut seed) = (None::<String>, None::<usize>, None::<u64>);
    let (mut car, mut physics, mut walls, mut wet) = (None, None, None, None::<f32>);
    while let Some(arg) = it.next() {
        let mut val = |name: &str| it.next().ok_or_else(|| format!("{name} needs a value"));
        let num = |name: &str, s: String| {
            s.parse::<f64>()
                .map_err(|_| format!("{name} needs a number"))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                std::process::exit(0);
            }
            "--headless" => a.headless = true,
            "--dump-config" => a.dump_config = true,
            "--dev" => a.dev = true,
            "--editor" => a.editor = true,
            "--turbo" => a.turbo = true,
            "--gens" => a.gens = num("--gens", val("--gens")?)? as usize,
            "--warmup" => a.warmup = num("--warmup", val("--warmup")?)? as usize,
            "--speed" => a.speed = num("--speed", val("--speed")?)? as f32,
            "--after" => a.after = num("--after", val("--after")?)? as f32,
            "--mode" => {
                a.cfg.race.mode = match val("--mode")?.to_lowercase().as_str() {
                    "continuous" => config::TrainingMode::Continuous,
                    "generational" => config::TrainingMode::Generational,
                    other => {
                        return Err(format!(
                            "unknown mode {other:?} (generational or continuous)"
                        ));
                    }
                }
            }
            "--pop" => pop = Some(num("--pop", val("--pop")?)? as usize),
            "--car" => {
                let name = val("--car")?.to_lowercase();
                let found = presets::CarPreset::ALL
                    .into_iter()
                    .find(|p| p.key() == name);
                car = Some(found.ok_or_else(|| {
                    let names: Vec<&str> =
                        presets::CarPreset::ALL.iter().map(|p| p.key()).collect();
                    format!("unknown car {name:?} ({})", names.join(", "))
                })?);
            }
            "--physics" => {
                physics = Some(match val("--physics")?.to_lowercase().as_str() {
                    "realistic" => config::PhysicsModel::Realistic,
                    "arcade" => config::PhysicsModel::Arcade,
                    other => {
                        return Err(format!("unknown physics {other:?} (realistic or arcade)"));
                    }
                })
            }
            "--walls" => {
                walls = Some(match val("--walls")?.to_lowercase().as_str() {
                    "crash" => config::Walls::Crash,
                    "bounce" => config::Walls::Bounce,
                    "runoff" => config::Walls::Runoff,
                    other => {
                        return Err(format!("unknown walls {other:?} (crash, bounce or runoff)"));
                    }
                })
            }
            "--wet" => wet = Some(num("--wet", val("--wet")?)? as f32),
            "--seed" => seed = Some(num("--seed", val("--seed")?)? as u64),
            "--config" => a.cfg = Config::load(&val("--config")?)?,
            "--track" => track = Some(val("--track")?),
            "--load" => a.load = Some(val("--load")?),
            "--save-brain" => a.save = Some(val("--save-brain")?),
            "--screenshot" => a.screenshot = Some(val("--screenshot")?),
            other => return Err(format!("unknown option {other} (try --help)")),
        }
    }
    if let Some(t) = track {
        a.cfg.track.kind = parse_track(&t)?;
    }
    if let Some(p) = pop {
        a.cfg.race.population = p.clamp(2, 5000);
    }
    if let Some(s) = seed {
        a.cfg.race.seed = s;
    }
    if let Some(p) = car {
        let c = p.build();
        (a.cfg.car.real, a.cfg.car.length, a.cfg.car.width) = (c.real, c.length, c.width);
        a.cfg.car.physics = config::PhysicsModel::Realistic;
    }
    if let Some(p) = physics {
        a.cfg.car.physics = p;
    }
    if let Some(w) = walls {
        a.cfg.race.walls = w;
    }
    if let Some(w) = wet {
        a.cfg.env.wetness = w;
    }
    a.cfg.sanitize();
    Ok(a)
}

fn parse_track(s: &str) -> Result<TrackKind, String> {
    if let Some(seed) = s.strip_prefix("random:") {
        let seed = seed.parse().map_err(|_| "random:<seed> needs a number")?;
        return Ok(TrackKind::Random {
            seed,
            complexity: 1.0,
        });
    }
    let key = s.to_lowercase().replace(['-', '_', ' '], "");
    Preset::ALL
        .iter()
        .find(|p| p.label().to_lowercase().replace(' ', "") == key)
        .map(|p| TrackKind::Preset(*p))
        .ok_or_else(|| format!("unknown track {s:?}"))
}

fn launch_gui(a: Args) -> Result<(), String> {
    let track = build_track(&a.cfg)?;
    let mut world = World::new(&a.cfg, track);
    if let Some(path) = &a.load {
        world.seed_with(&brain::Brain::load(path)?, &a.cfg);
    }
    if a.warmup > 0 {
        eprintln!("warming up for {} generations...", a.warmup);
        let mut done = 0;
        while done < a.warmup {
            world.step(&a.cfg);
            done += usize::from(world.generation_ended);
        }
    }
    let opts = app::LaunchOpts {
        dev: a.dev,
        editor: a.editor,
        speed: a.speed,
        turbo: a.turbo,
        shot: a.screenshot.map(|p| (p, a.after)),
    };
    app::run_gui(a.cfg, world, opts)
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    if args.dump_config {
        match serde_json::to_string_pretty(&args.cfg) {
            Ok(text) => println!("{text}"),
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    let result = if args.headless {
        headless::run(args.cfg, args.gens, args.load, args.save)
    } else {
        launch_gui(args)
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
