//! A small fully-connected neural network stored as one flat weight vector, which makes mutation
//! and crossover trivial. Hidden neurons use a selectable activation; outputs are always tanh.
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

/// Starting bias of the throttle output. With a zero bias about half of all random brains never
/// press the throttle and just sit on the grid until they stall out; a positive bias makes nearly
/// every fresh brain drive off, and evolution can still learn to brake.
const THROTTLE_BIAS: f32 = 1.0;

/// What a hidden neuron does with its weighted sum.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Activation {
    /// Smooth, bounded to [-1, 1].
    #[default]
    Tanh,
    /// Zero below zero, straight line above. Cheap, unbounded.
    Relu,
    /// Like ReLU, but a small slope below zero so neurons never go fully silent.
    LeakyRelu,
    /// x / (1 + |x|): bounded like tanh, softer, no exponential.
    Softsign,
}

impl Activation {
    pub const ALL: [Activation; 4] = [
        Activation::Tanh,
        Activation::Relu,
        Activation::LeakyRelu,
        Activation::Softsign,
    ];
    pub fn label(self) -> &'static str {
        match self {
            Activation::Tanh => "tanh",
            Activation::Relu => "ReLU",
            Activation::LeakyRelu => "leaky ReLU",
            Activation::Softsign => "softsign",
        }
    }
    #[inline]
    fn apply(self, x: f32) -> f32 {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::Relu => x.max(0.0),
            Activation::LeakyRelu => {
                if x > 0.0 {
                    x
                } else {
                    0.01 * x
                }
            }
            Activation::Softsign => x / (1.0 + x.abs()),
        }
    }
}

/// Dot product with 16 independent running sums, which the compiler turns into SIMD (four
/// 4-wide vectors on NEON) instead of one long chain where every add waits for the previous one.
#[inline]
fn dot(w: &[f32], x: &[f32]) -> f32 {
    const LANES: usize = 16;
    let n = w.len().min(x.len());
    let (w, x) = (&w[..n], &x[..n]);
    let (wc, wr) = w.as_chunks::<LANES>();
    let (xc, xr) = x.as_chunks::<LANES>();
    let mut acc = [0.0f32; LANES];
    for (a, b) in wc.iter().zip(xc) {
        for k in 0..LANES {
            acc[k] += a[k] * b[k];
        }
    }
    // fold the lanes pairwise so the reduction is short too
    let mut width = LANES;
    while width > 1 {
        width /= 2;
        for k in 0..width {
            acc[k] += acc[k + width];
        }
    }
    acc[0] + wr.iter().zip(xr).map(|(a, b)| a * b).sum::<f32>()
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Brain {
    pub version: u32,
    pub layers: Vec<usize>,
    pub weights: Vec<f32>,
    #[serde(default)]
    pub activation: Activation,
    /// What the inputs and outputs mean. Brains saved before this existed have none and use
    /// [`Layout::legacy`].
    #[serde(default)]
    pub layout: Option<crate::sensors::Layout>,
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
            activation: Activation::Tanh,
            layout: None,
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
        // output 1 is the throttle (or gas pedal): start it pressed
        if let [.., inputs, outputs] = *layers
            && outputs >= 2
        {
            // neuron j's bias closes its block; the last layer's blocks end the weights
            let throttle = weights.len() - 1 - (outputs - 2) * (inputs + 1);
            weights[throttle] = THROTTLE_BIAS;
        }
        Brain::new(layers.to_vec(), weights)
    }

    /// Allocate activation buffers shaped for this network (index 0 is the input layer).
    pub fn new_acts(&self) -> Vec<Vec<f32>> {
        self.layers.iter().map(|&n| vec![0.0; n]).collect()
    }

    /// Run the network. `acts[0]` must already hold the inputs; later layers get overwritten.
    ///
    /// What the outputs mean is up to the brain's layout; for the car, `acts.last()[0]` is always
    /// steering in [-1, 1].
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
        let last = self.layers.len() - 2;
        for (l, w) in self.layers.windows(2).enumerate() {
            let (inputs, outputs) = (w[0], w[1]);
            let stride = inputs + 1;
            let (head, tail) = acts.split_at_mut(l + 1);
            let (input, out) = (&head[l], &mut tail[0]);
            let block = &self.weights[off..off + outputs * stride];
            let act = if l == last {
                Activation::Tanh
            } else {
                self.activation
            };
            for (neuron, o) in block.chunks_exact(stride).zip(out.iter_mut()) {
                let (w, bias) = neuron.split_at(inputs);
                *o = act.apply(bias[0] + dot(w, input));
            }
            off += outputs * stride;
        }
    }

    /// Nudge each weight with probability `rate` by a normal sample of size `strength`.
    ///
    /// Instead of rolling a die per weight, it jumps straight from one changed weight to the next
    /// with geometrically distributed gaps. That picks weights with exactly the same odds, but the
    /// cost follows how many weights change rather than how many there are, which matters for
    /// big networks where a typical tweak touches a handful out of thousands.
    pub fn mutate<R: Rng + ?Sized>(&mut self, rate: f32, strength: f32, rng: &mut R) {
        if rate <= 0.0 {
            return;
        }
        let nudge = |w: &mut f32, rng: &mut R| {
            *w = (*w + gauss(rng) * strength).clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
        };
        if rate >= 1.0 {
            self.weights.iter_mut().for_each(|w| nudge(w, rng));
            return;
        }
        let log_keep = (1.0 - rate as f64).ln();
        let mut i = 0usize;
        loop {
            // number of untouched weights before the next changed one
            let u: f64 = rng.gen_range(f64::MIN_POSITIVE..1.0);
            let skip = (u.ln() / log_keep).floor();
            if skip >= (self.weights.len() - i) as f64 {
                return;
            }
            i += skip as usize;
            nudge(&mut self.weights[i], rng);
            i += 1;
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
        Brain {
            activation: a.activation,
            layout: a.layout.clone(),
            ..Brain::new(a.layers.clone(), weights)
        }
    }

    /// What this brain's inputs and outputs mean.
    pub fn io(&self) -> crate::sensors::Layout {
        self.layout
            .clone()
            .unwrap_or_else(|| crate::sensors::Layout::legacy(self.layers[0].saturating_sub(2)))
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
        if b.layers.len() < 2 || b.layers.contains(&0) || b.layers[b.layers.len() - 1] < 2 {
            return Err(format!(
                "{path}: layers {:?} are not a driving network (needs steering and throttle outputs)",
                b.layers
            ));
        }
        let io = b.io();
        if io.inputs() != b.layers[0] || io.outputs() != b.layers[b.layers.len() - 1] {
            return Err(format!(
                "{path}: its sensor layout ({} inputs, {} outputs) does not match its layers {:?}",
                io.inputs(),
                io.outputs(),
                b.layers
            ));
        }
        if b.weights.len() != Self::param_count(&b.layers) {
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
    fn simd_dot_matches_a_plain_dot_product() {
        for n in [0, 1, 7, 16, 17, 33, 128, 300] {
            let w: Vec<f32> = (0..n).map(|i| (i as f32 * 0.7).sin()).collect();
            let x: Vec<f32> = (0..n).map(|i| (i as f32 * 1.3).cos()).collect();
            let plain: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
            assert!((dot(&w, &x) - plain).abs() < 1e-4, "n {n}");
        }
    }

    #[test]
    fn only_the_throttle_starts_pressed() {
        let mut rng = StdRng::seed_from_u64(7);
        for outputs in [2, 3, 6] {
            let b = Brain::random(&[4, 3, outputs], &mut rng);
            let biases: Vec<f32> = (0..outputs)
                .map(|j| b.weights[b.weights.len() - 1 - (outputs - 1 - j) * 4])
                .collect();
            let mut want = vec![0.0; outputs];
            want[1] = THROTTLE_BIAS;
            assert_eq!(biases, want, "{outputs} outputs");
        }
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
    fn mutation_changes_about_rate_of_the_weights() {
        let mut rng = StdRng::seed_from_u64(8);
        let b = Brain::random(&[100, 50, 2], &mut rng); // 5152 weights
        for rate in [0.001, 0.05, 0.3, 0.9] {
            let mut total = 0;
            for _ in 0..40 {
                let mut m = b.clone();
                m.mutate(rate, 0.5, &mut rng);
                total += m
                    .weights
                    .iter()
                    .zip(&b.weights)
                    .filter(|(x, y)| x != y)
                    .count();
            }
            let share = total as f32 / (40 * b.weights.len()) as f32;
            assert!(
                (share - rate).abs() < rate * 0.1 + 0.002,
                "rate {rate} changed {share}"
            );
        }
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
