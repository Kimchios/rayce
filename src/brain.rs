//! A small fully-connected neural network (tanh everywhere) stored as one flat weight vector,
//! which makes mutation and crossover trivial.
//!
//! Layout: layers are stored in order, and within a layer each *neuron* is contiguous:
//! `[w_0 .. w_{in-1}, bias]`, `in + 1` floats per neuron. Keeping a neuron's incoming weights and
//! bias together means a crossover cut on a neuron boundary swaps whole neurons, never half of one.

use crate::config::Crossover;
use crate::math::gauss;
use rand::Rng;
use serde::{Deserialize, Serialize};

/// Bump when the weight layout or activation function changes, so old saves are rejected
/// instead of silently loading as garbage.
pub const FORMAT_VERSION: u32 = 1;

/// Mutation can't push a weight past this magnitude. It only stops unbounded drift over very long
/// runs; a single weight at the limit does not saturate a neuron by itself since inputs are in [-1, 1].
const WEIGHT_LIMIT: f32 = 6.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Brain {
    pub version: u32,
    pub layers: Vec<usize>,
    pub weights: Vec<f32>,
}

impl Brain {
    pub fn param_count(layers: &[usize]) -> usize {
        layers.windows(2).map(|w| w[1] * (w[0] + 1)).sum()
    }

    pub fn new(layers: Vec<usize>, weights: Vec<f32>) -> Brain {
        debug_assert_eq!(weights.len(), Self::param_count(&layers));
        Brain {
            version: FORMAT_VERSION,
            layers,
            weights,
        }
    }

    pub fn random<R: Rng + ?Sized>(layers: &[usize], rng: &mut R) -> Brain {
        let mut weights = Vec::with_capacity(Self::param_count(layers));
        for w in layers.windows(2) {
            let (inputs, outputs) = (w[0], w[1]);
            let limit = (6.0 / (inputs + outputs) as f32).sqrt();
            for _ in 0..outputs {
                weights.extend((0..inputs).map(|_| rng.gen_range(-limit..limit)));
                weights.push(0.0);
            }
        }
        Brain::new(layers.to_vec(), weights)
    }

    /// Allocate activation buffers shaped for this network (index 0 is the input layer).
    pub fn new_acts(&self) -> Vec<Vec<f32>> {
        self.layers.iter().map(|&n| vec![0.0; n]).collect()
    }

    /// Run the network. `acts[0]` must already hold the inputs; later layers get overwritten.
    ///
    /// Output mapping (used by the car): `acts.last()[0]` is steering in [-1, 1] and
    /// `acts.last()[1]` is throttle in [-1, 1].
    pub fn forward(&self, acts: &mut [Vec<f32>]) {
        debug_assert_eq!(
            acts.len(),
            self.layers.len(),
            "acts must have one buffer per layer"
        );
        debug_assert!(
            acts.iter().zip(&self.layers).all(|(a, &n)| a.len() == n),
            "activation buffer size mismatch"
        );
        let mut off = 0;
        for (l, w) in self.layers.windows(2).enumerate() {
            let (inputs, outputs) = (w[0], w[1]);
            let stride = inputs + 1;
            let (head, tail) = acts.split_at_mut(l + 1);
            let (input, out) = (&head[l], &mut tail[0]);
            let block = &self.weights[off..off + outputs * stride];
            for (neuron, o) in block.chunks_exact(stride).zip(out.iter_mut()) {
                let (w, bias) = neuron.split_at(inputs);
                let dot: f32 = w.iter().zip(input.iter()).map(|(w, x)| w * x).sum();
                *o = (bias[0] + dot).tanh();
            }
            off += outputs * stride;
        }
    }

    pub fn mutate<R: Rng + ?Sized>(&mut self, rate: f32, strength: f32, rng: &mut R) {
        for w in self.weights.iter_mut() {
            if rng.gen_range(0.0..1.0) < rate {
                *w = (*w + gauss(rng) * strength).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
            }
        }
    }

    /// Offset into `weights` where non-input neuron `k` starts (`k == total` gives the end).
    fn neuron_start(layers: &[usize], mut k: usize) -> usize {
        let mut off = 0;
        for w in layers.windows(2) {
            let (inputs, outputs) = (w[0], w[1]);
            if k < outputs {
                return off + k * (inputs + 1);
            }
            k -= outputs;
            off += outputs * (inputs + 1);
        }
        off
    }

    pub fn crossover<R: Rng + ?Sized>(a: &Brain, b: &Brain, kind: Crossover, rng: &mut R) -> Brain {
        debug_assert_eq!(a.layers, b.layers);
        let n = a.weights.len();
        let weights = match kind {
            Crossover::None => a.weights.clone(),
            Crossover::Uniform => a
                .weights
                .iter()
                .zip(&b.weights)
                .map(|(&x, &y)| if rng.gen_bool(0.5) { x } else { y })
                .collect(),
            Crossover::SinglePoint => {
                // Cut on a neuron boundary, strictly inside, so the child always mixes both parents.
                let neurons: usize = a.layers[1..].iter().sum();
                let cut = Self::neuron_start(&a.layers, rng.gen_range(1..neurons));
                a.weights[..cut]
                    .iter()
                    .chain(&b.weights[cut..n])
                    .copied()
                    .collect()
            }
            Crossover::Blend => a
                .weights
                .iter()
                .zip(&b.weights)
                .map(|(&x, &y)| 0.5 * (x + y))
                .collect(),
        };
        Brain::new(a.layers.clone(), weights)
    }

    pub fn save(&self, path: &str) -> Result<(), String> {
        let text = serde_json::to_string(self).map_err(|e| e.to_string())?;
        std::fs::write(path, text).map_err(|e| format!("{path}: {e}"))
    }

    pub fn load(path: &str) -> Result<Brain, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let b: Brain = serde_json::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        if b.version != FORMAT_VERSION {
            return Err(format!(
                "{path}: brain format v{} is not supported (expected v{FORMAT_VERSION})",
                b.version
            ));
        }
        if b.layers.len() < 2 || b.weights.len() != Self::param_count(&b.layers) {
            return Err(format!("{path}: weight count does not match layers"));
        }
        Ok(b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand::rngs::StdRng;

    #[test]
    fn forward_matches_hand_computed_2_2_1() {
        // Layer 1: neuron0 = [w00 w01 b0], neuron1 = [w10 w11 b1]. Layer 2: [w00 w01 b0].
        let b = Brain::new(
            vec![2, 2, 1],
            vec![1.0, 2.0, 0.5, -1.0, 0.5, -0.5, 1.0, -2.0, 0.25],
        );
        let mut acts = b.new_acts();
        acts[0].copy_from_slice(&[0.3, -0.7]);
        b.forward(&mut acts);
        let h0 = (1.0 * 0.3 + 2.0 * -0.7 + 0.5f32).tanh();
        let h1 = (-0.3 + 0.5 * -0.7 - 0.5f32).tanh();
        let expected = (1.0 * h0 - 2.0 * h1 + 0.25f32).tanh();
        assert!((acts[1][0] - h0).abs() < 1e-6);
        assert!((acts[1][1] - h1).abs() < 1e-6);
        assert!((acts[2][0] - expected).abs() < 1e-6);
    }

    #[test]
    fn param_count_and_random_init_follow_the_layout() {
        let mut rng = StdRng::seed_from_u64(1);
        let b = Brain::random(&[9, 6, 2], &mut rng);
        assert_eq!(b.weights.len(), 6 * (9 + 1) + 2 * (6 + 1));
        // biases start at zero: last entry of every neuron block
        assert!((0..6).all(|n| b.weights[n * 10 + 9] == 0.0));
    }

    #[test]
    fn mutation_changes_weights_but_zero_rate_does_not() {
        let mut rng = StdRng::seed_from_u64(2);
        let b = Brain::random(&[5, 4, 2], &mut rng);
        let mut same = b.clone();
        same.mutate(0.0, 1.0, &mut rng);
        assert_eq!(same, b);
        let mut diff = b.clone();
        diff.mutate(1.0, 0.5, &mut rng);
        assert_ne!(diff, b);
    }

    #[test]
    fn mutation_respects_weight_limit() {
        let mut rng = StdRng::seed_from_u64(9);
        let mut b = Brain::random(&[3, 3, 2], &mut rng);
        for _ in 0..200 {
            b.mutate(1.0, 5.0, &mut rng);
        }
        assert!(b.weights.iter().all(|w| w.abs() <= WEIGHT_LIMIT));
    }

    #[test]
    fn neuron_boundaries_are_where_we_expect() {
        // [2,2,1]: two neurons of 3 floats, then one of 3 floats.
        assert_eq!(Brain::neuron_start(&[2, 2, 1], 0), 0);
        assert_eq!(Brain::neuron_start(&[2, 2, 1], 1), 3);
        assert_eq!(Brain::neuron_start(&[2, 2, 1], 2), 6);
        assert_eq!(Brain::neuron_start(&[2, 2, 1], 3), 9);
    }

    #[test]
    fn single_point_crossover_mixes_strictly_on_neuron_boundaries() {
        let mut rng = StdRng::seed_from_u64(3);
        let a = Brain::random(&[2, 2, 1], &mut rng);
        let mut b = Brain::random(&[2, 2, 1], &mut rng);
        b.weights.iter_mut().for_each(|w| *w += 10.0); // guarantee no accidental equal entries
        for _ in 0..200 {
            let c = Brain::crossover(&a, &b, Crossover::SinglePoint, &mut rng);
            let cut = c
                .weights
                .iter()
                .zip(&a.weights)
                .take_while(|(x, y)| x == y)
                .count();
            assert!(cut == 3 || cut == 6, "cut at {cut}");
            assert_eq!(&c.weights[cut..], &b.weights[cut..]);
        }
    }

    #[test]
    fn every_crossover_keeps_shape() {
        let mut rng = StdRng::seed_from_u64(4);
        let a = Brain::random(&[5, 4, 2], &mut rng);
        let b = Brain::random(&[5, 4, 2], &mut rng);
        for k in Crossover::ALL {
            let c = Brain::crossover(&a, &b, k, &mut rng);
            assert_eq!(c.weights.len(), a.weights.len());
            assert_eq!(c.layers, a.layers);
        }
    }

    #[test]
    fn load_rejects_wrong_version_and_bad_shapes() {
        let dir = std::env::temp_dir();
        let mut rng = StdRng::seed_from_u64(5);
        let mut b = Brain::random(&[3, 2, 2], &mut rng);
        let path = dir.join("rayce-test-brain.json");
        let path = path.to_str().unwrap();
        b.save(path).unwrap();
        assert_eq!(Brain::load(path).unwrap(), b);
        b.version = 99;
        b.save(path).unwrap();
        assert!(Brain::load(path).unwrap_err().contains("not supported"));
        b.version = FORMAT_VERSION;
        b.weights.pop();
        b.save(path).unwrap();
        assert!(Brain::load(path).unwrap_err().contains("weight count"));
        let _ = std::fs::remove_file(path);
    }
}
