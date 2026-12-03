//! What a brain is wired to: which inputs it reads and which outputs it drives.
//!
//! The layout decides the network's shape, so it is stored with every saved brain. A brain saved
//! before layouts existed reads rays, speed and slip, and drives steering and throttle.

use crate::config::SensorCfg;
use serde::{Deserialize, Serialize};

/// The inputs and outputs a network is built for.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Layout {
    pub rays: usize,
    /// Forward speed.
    pub speed: bool,
    /// Sideways slide speed.
    pub slip: bool,
    /// How fast the car is rotating.
    pub yaw_rate: bool,
    /// Forward and sideways acceleration, as the driver feels it.
    pub g_forces: bool,
    /// Direction of the road this many points ahead, relative to the car's heading.
    pub lookahead: usize,
    /// Distance from the centerline and angle to the road's direction.
    pub track_position: bool,
    /// How much of the front and rear tires' grip is in use (realistic model).
    pub tire_grip: bool,
    /// Engine speed and gear (realistic model).
    pub drivetrain: bool,
    /// Touching a wall, or wheels on the grass.
    pub contact: bool,
    /// Extra outputs fed back as inputs on the next step: a short memory.
    pub memory: usize,
    /// Separate throttle and brake pedals instead of one signed throttle, so the car can brake
    /// and accelerate at once (trail braking, left-foot braking).
    pub separate_brake: bool,
}

impl Default for Layout {
    fn default() -> Self {
        Layout::from(&SensorCfg::default())
    }
}

impl From<&SensorCfg> for Layout {
    fn from(s: &SensorCfg) -> Layout {
        Layout {
            rays: s.rays,
            speed: s.speed,
            slip: s.slip,
            yaw_rate: s.yaw_rate,
            g_forces: s.g_forces,
            lookahead: s.lookahead,
            track_position: s.track_position,
            tire_grip: s.tire_grip,
            drivetrain: s.drivetrain,
            contact: s.contact,
            memory: s.memory,
            separate_brake: s.separate_brake,
        }
    }
}

impl Layout {
    /// The layout every brain had before layouts were saved with it.
    pub fn legacy(rays: usize) -> Layout {
        Layout {
            rays,
            speed: true,
            slip: true,
            yaw_rate: false,
            g_forces: false,
            lookahead: 0,
            track_position: false,
            tire_grip: false,
            drivetrain: false,
            contact: false,
            memory: 0,
            separate_brake: false,
        }
    }

    /// Copy this layout's choices into the sensor settings (range and field of view stay).
    pub fn apply_to(&self, s: &mut SensorCfg) {
        s.rays = self.rays;
        s.speed = self.speed;
        s.slip = self.slip;
        s.yaw_rate = self.yaw_rate;
        s.g_forces = self.g_forces;
        s.lookahead = self.lookahead;
        s.track_position = self.track_position;
        s.tire_grip = self.tire_grip;
        s.drivetrain = self.drivetrain;
        s.contact = self.contact;
        s.memory = self.memory;
        s.separate_brake = self.separate_brake;
    }

    /// Input names in the order the network reads them.
    pub fn input_names(&self) -> Vec<String> {
        let mut n: Vec<String> = (0..self.rays).map(|i| format!("r{i}")).collect();
        let mut add = |on: bool, names: &[&str]| {
            if on {
                n.extend(names.iter().map(|s| s.to_string()));
            }
        };
        add(self.speed, &["spd"]);
        add(self.slip, &["slip"]);
        add(self.yaw_rate, &["yaw"]);
        add(self.g_forces, &["g fwd", "g side"]);
        n.extend((0..self.lookahead).map(|i| format!("ahead{}", i + 1)));
        let mut add = |on: bool, names: &[&str]| {
            if on {
                n.extend(names.iter().map(|s| s.to_string()));
            }
        };
        add(self.track_position, &["offset", "angle"]);
        add(self.tire_grip, &["grip F", "grip R"]);
        add(self.drivetrain, &["rpm", "gear"]);
        add(self.contact, &["contact"]);
        n.extend((0..self.memory).map(|i| format!("mem{i}")));
        n
    }

    /// Output names in the order the network writes them.
    pub fn output_names(&self) -> Vec<String> {
        let mut n = vec!["steer".to_string()];
        if self.separate_brake {
            n.push("gas".into());
            n.push("brake".into());
        } else {
            n.push("throttle".into());
        }
        n.extend((0..self.memory).map(|i| format!("mem{i}")));
        n
    }

    pub fn inputs(&self) -> usize {
        self.input_names().len()
    }

    pub fn outputs(&self) -> usize {
        2 + usize::from(self.separate_brake) + self.memory
    }

    /// Index of the first memory output.
    pub fn memory_start(&self) -> usize {
        2 + usize::from(self.separate_brake)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_counts_agree() {
        let mut l = Layout::legacy(31);
        assert_eq!((l.inputs(), l.outputs()), (33, 2));
        l.g_forces = true;
        l.lookahead = 3;
        l.memory = 2;
        l.separate_brake = true;
        assert_eq!(l.inputs(), 31 + 2 + 2 + 3 + 2);
        assert_eq!(l.output_names(), ["steer", "gas", "brake", "mem0", "mem1"]);
        assert_eq!(l.outputs(), 5);
        assert_eq!(l.memory_start(), 3);
    }

    #[test]
    fn a_layout_round_trips_through_the_settings() {
        let mut s = SensorCfg::default();
        let mut l = Layout::from(&s);
        l.memory = 4;
        l.tire_grip = !l.tire_grip;
        l.apply_to(&mut s);
        assert_eq!(Layout::from(&s), l);
    }
}
