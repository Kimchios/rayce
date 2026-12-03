//! Run evolution with no window and print one line per generation.

use crate::brain::Brain;
use crate::config::Config;
use crate::sim::{World, build_track};

pub fn run(
    cfg: Config,
    generations: usize,
    load: Option<String>,
    save: Option<String>,
) -> Result<(), String> {
    let track = build_track(&cfg)?;
    println!(
        "track {:?}: {:.0} units long, {} cars, network {:?}",
        track.name,
        track.length,
        cfg.race.population,
        cfg.layers()
    );
    let car = match cfg.car.physics {
        crate::config::PhysicsModel::Arcade => "arcade physics".to_string(),
        crate::config::PhysicsModel::Realistic => {
            let (power, _) = cfg.car.real.peak_power();
            format!(
                "realistic physics, {:.0} kg, {:.0} hp, top {:.0} km/h",
                cfg.car.real.mass,
                power / 745.7,
                cfg.car.real.top_speed() * 3.6
            )
        }
    };
    println!(
        "{car}, {} walls, wetness {:.1}",
        cfg.race.walls.label().to_lowercase(),
        cfg.env.wetness
    );
    let mut world = World::new(&cfg, track);
    if let Some(path) = load {
        let brain = Brain::load(&path)?;
        world.seed_with(&brain, &cfg);
        println!("seeded population from {path}");
    }
    let goal = cfg.race.laps as f32 * world.track.length;
    println!(
        "{:>5} {:>9} {:>9} {:>8} {:>9} {:>7} {:>7}",
        "gen", "best", "avg", "lap%", "best lap", "finish", "crash"
    );
    let started = std::time::Instant::now();
    let mut done = 0;
    while done < generations {
        world.step(&cfg);
        if world.generation_ended {
            let s = world.evo.history.last().expect("a generation just ended");
            let pct = (s.best.min(goal) / goal * 100.0).min(100.0);
            let time = s.best_time.map_or("-".to_string(), |t| format!("{t:.2}s"));
            println!(
                "{:>5} {:>9.0} {:>9.0} {:>7.1}% {:>9} {:>7} {:>7}",
                s.generation, s.best, s.avg, pct, time, s.finished, s.crashed
            );
            done += 1;
        }
    }
    let secs = started.elapsed().as_secs_f32();
    println!(
        "{} steps in {:.1}s ({:.0} steps/s)",
        world.steps,
        secs,
        world.steps as f32 / secs
    );
    if let (Some(path), Some(champ)) = (save, world.evo.best_ever.as_ref()) {
        champ.brain.save(&path)?;
        println!("saved best brain (fitness {:.0}) to {path}", champ.fitness);
    }
    Ok(())
}
