//! One LSTM layer: gates from `W·[x; h] + b`, then the standard cell update.
//!
//! `W` is the combined `(4H) × (input_size + H)` matrix in NAM `export_weights`
//! order, row-major, gate order **i, f, g, o** (PyTorch). The exporter pre-sums
//! `bias_ih + bias_hh`, so there is a single bias vector of length `4H`.
//!
//! Gates and state are padded to a multiple of [`LANES`]: the padding has zero
//! weights and its state never feeds into the real units, so loops run in whole
//! vectors and the output is unchanged.

use crate::simd::Madd;
use crate::wavenet::{sigmoid, tanh};

/// `f32` lanes in one vector register: 4 in NEON, 8 in AVX2.
#[cfg(target_arch = "aarch64")]
const LANES: usize = 4;
#[cfg(not(target_arch = "aarch64"))]
const LANES: usize = 8;

/// Gates per register-held block of the matrix product: four vectors.
///
/// The tail is handled separately, so this does not have to divide `4 * padded`.
/// On aarch64 it is eight NEON registers; on x86-64, four AVX2 registers.
const TILE: usize = 32;

// A tile is a whole number of vectors.
const _: () = assert!(TILE % LANES == 0);
// `4 * padded` is a multiple of 16 (four lanes) or 32 (eight lanes), and TILE is
// 32, so the tail after whole tiles is 0 or 16.
const _: () = assert!(LANES == 4 || LANES == 8);

/// One `N`-gate tile of `W · xh + b`, written to `out`.
///
/// The accumulators stay in registers across every column, and each gate keeps
/// its order of operations, so the tile width does not change the bits.
#[inline(always)]
fn project<const N: usize, M: Madd>(
    out: &mut [f32],
    b: &[f32],
    wt: &[f32],
    xh: &[f32],
    stride: usize,
    t: usize,
) {
    debug_assert_eq!(out.len(), N);
    let mut acc = [0.0f32; N];
    acc.copy_from_slice(&b[t..t + N]);
    for (k, &x) in xh.iter().enumerate() {
        let col = &wt[k * stride + t..k * stride + t + N];
        for (a, &w) in acc.iter_mut().zip(col) {
            *a = M::madd(*a, w, x);
        }
    }
    out.copy_from_slice(&acc);
}

#[derive(Debug)]
pub(crate) struct LstmCell {
    hidden_size: usize,
    /// `hidden_size` rounded up to a multiple of [`LANES`].
    padded: usize,
    input_size: usize,
    /// `W` transposed and padded: one contiguous row per input column.
    wt: Vec<f32>,
    /// 4 × padded.
    b: Vec<f32>,
    /// Exported initial h/c, zero-padded; `reset()` restores them.
    h0: Vec<f32>,
    c0: Vec<f32>,
    /// Hidden/cell once settled against silence, taken by `capture_settled()`;
    /// `restore_settled()` returns to these. Empty until captured.
    h_settled: Vec<f32>,
    c_settled: Vec<f32>,
    // --- mutable state + scratch (pre-allocated) ---
    h: Vec<f32>,     // padded
    c: Vec<f32>,     // padded
    xh: Vec<f32>,    // input_size + H
    gates: Vec<f32>, // 4 × padded
}

impl LstmCell {
    pub(crate) fn new(
        input_size: usize,
        hidden_size: usize,
        w: Vec<f32>,
        b: Vec<f32>,
        h0: Vec<f32>,
        c0: Vec<f32>,
    ) -> Self {
        debug_assert_eq!(w.len(), 4 * hidden_size * (input_size + hidden_size));
        debug_assert_eq!(b.len(), 4 * hidden_size);
        debug_assert_eq!(h0.len(), hidden_size);
        debug_assert_eq!(c0.len(), hidden_size);
        let row = input_size + hidden_size;
        let padded = hidden_size.next_multiple_of(LANES);
        // Unit j of gate block q (i, f, g, o) goes to q * padded + j.
        let slot = |g: usize| (g / hidden_size) * padded + g % hidden_size;
        let mut wt = vec![0.0; row * 4 * padded];
        let mut b_padded = vec![0.0; 4 * padded];
        for g in 0..4 * hidden_size {
            for k in 0..row {
                wt[k * 4 * padded + slot(g)] = w[g * row + k];
            }
            b_padded[slot(g)] = b[g];
        }
        let pad = |v: Vec<f32>| {
            let mut p = vec![0.0; padded];
            p[..hidden_size].copy_from_slice(&v);
            p
        };
        let (h0, c0) = (pad(h0), pad(c0));
        Self {
            hidden_size,
            padded,
            input_size,
            wt,
            b: b_padded,
            h: h0.clone(),
            c: c0.clone(),
            h0,
            c0,
            h_settled: Vec::new(),
            c_settled: Vec::new(),
            xh: vec![0.0; row],
            gates: vec![0.0; 4 * padded],
        }
    }

    /// Advance one timestep with input `x` (length `input_size`); returns the new
    /// hidden state `h` (length `hidden_size`). Allocation-free; inlined into each
    /// build, with `M` its multiply-add.
    #[inline(always)]
    pub(crate) fn process<M: Madd>(&mut self, x: &[f32]) -> &[f32] {
        let real = self.hidden_size;
        let h = self.padded;
        let row = self.input_size + real;

        // xh = [x; h], real units only
        self.xh[..self.input_size].copy_from_slice(x);
        self.xh[self.input_size..].copy_from_slice(&self.h[..real]);

        // gates = W · xh + b in TILE-gate tiles, plus a 16-gate tail.
        let b = &self.b;
        let wt = &self.wt;
        let gates = &mut self.gates[..4 * h];
        let xh = &self.xh[..row];
        let split = gates.len() - gates.len() % TILE;
        let (full, tail) = gates.split_at_mut(split);
        for (t, out) in full.chunks_exact_mut(TILE).enumerate() {
            project::<TILE, M>(out, b, wt, xh, 4 * h, t * TILE);
        }
        if !tail.is_empty() {
            debug_assert_eq!(tail.len(), 16);
            project::<16, M>(tail, b, wt, xh, 4 * h, split);
        }

        // Gate order i, f, g, o; activations over whole slices, so they vectorize.
        for v in &mut gates[..2 * h] {
            *v = sigmoid::<M>(*v);
        }
        for v in &mut gates[2 * h..3 * h] {
            *v = tanh::<M>(*v);
        }
        for v in &mut gates[3 * h..] {
            *v = sigmoid::<M>(*v);
        }
        let (ifg, o) = gates.split_at(3 * h);
        let (i_f, g_) = ifg.split_at(2 * h);
        let (i, f) = i_f.split_at(h);
        let c = &mut self.c[..h];
        for j in 0..h {
            c[j] = f[j] * c[j] + i[j] * g_[j];
        }
        let hs = &mut self.h[..h];
        for j in 0..h {
            hs[j] = o[j] * tanh::<M>(c[j]);
        }
        &self.h[..real]
    }

    /// Restore `h`/`c` to the exported initial state.
    pub(crate) fn reset(&mut self) {
        self.h.copy_from_slice(&self.h0);
        self.c.copy_from_slice(&self.c0);
    }

    /// Remember the current `h`/`c` as the settled state. Allocates, so it belongs
    /// to model construction.
    pub(crate) fn capture_settled(&mut self) {
        self.h_settled.clone_from(&self.h);
        self.c_settled.clone_from(&self.c);
    }

    /// Restore `h`/`c` to what `capture_settled()` saw. Allocation-free.
    pub(crate) fn restore_settled(&mut self) {
        debug_assert_eq!(
            self.h_settled.len(),
            self.h.len(),
            "settled state not captured"
        );
        self.h.copy_from_slice(&self.h_settled);
        self.c.copy_from_slice(&self.c_settled);
    }

    pub(crate) fn hidden_size(&self) -> usize {
        self.hidden_size
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::Native;

    #[test]
    fn single_cell_matches_hand_computed_step() {
        // H=1, input_size=1. Row-major W (4H x (in+H) = 4x2), gate order i,f,g,o.
        // W rows: i:[1,0] f:[0,0] g:[2,0] o:[0,0]; bias=[0,0,0,0]; h0=c0=0.
        let w = vec![
            1.0, 0.0, // i: w_xi=1, w_hi=0
            0.0, 0.0, // f
            2.0, 0.0, // g: w_xg=2
            0.0, 0.0, // o
        ];
        let b = vec![0.0, 0.0, 0.0, 0.0];
        let mut cell = LstmCell::new(1, 1, w, b, vec![0.0], vec![0.0]);

        // x=0.5: i=sig(0.5)=0.622459, f=sig(0)=0.5, g=tanh(1.0)=0.761594, o=sig(0)=0.5
        // c = f*0 + i*g = 0.622459*0.761594 = 0.474061
        // h = o*tanh(c) = 0.5*tanh(0.474061) = 0.5*0.441510 = 0.220755
        // (hand arithmetic; 1e-3 tol — the 1e-5 gate is the parity test vs canonical NAM)
        let h = cell.process::<Native>(&[0.5]);
        assert!((h[0] - 0.2208).abs() < 1e-3, "got {}", h[0]);
    }

    /// The unpadded cell, step by step: the reference for the padded one.
    fn unpadded_step(
        w: &[f32],
        b: &[f32],
        input: usize,
        hidden: usize,
        x: &[f32],
        h: &mut [f32],
        c: &mut [f32],
    ) {
        let row = input + hidden;
        let xh: Vec<f32> = x.iter().chain(h.iter()).copied().collect();
        let gate = |g: usize| {
            let mut s = b[g];
            for (k, &v) in xh.iter().enumerate() {
                s = Native::madd(s, w[g * row + k], v);
            }
            s
        };
        for j in 0..hidden {
            let (i, f) = (
                sigmoid::<Native>(gate(j)),
                sigmoid::<Native>(gate(hidden + j)),
            );
            let (g, o) = (
                tanh::<Native>(gate(2 * hidden + j)),
                sigmoid::<Native>(gate(3 * hidden + j)),
            );
            c[j] = f * c[j] + i * g;
            h[j] = o * tanh::<Native>(c[j]);
        }
    }

    /// Widths on, off and just past a multiple of `LANES`, as first and later layers.
    #[test]
    fn padding_does_not_change_the_bits() {
        for (input, hidden) in [(1, 18), (18, 18), (1, 16), (1, 3), (5, 9)] {
            let row = input + hidden;
            let w: Vec<f32> = (0..4 * hidden * row)
                .map(|i| ((i * 37 % 23) as f32 - 11.0) * 0.05)
                .collect();
            let b: Vec<f32> = (0..4 * hidden)
                .map(|i| (i % 7) as f32 * 0.1 - 0.3)
                .collect();
            let h0: Vec<f32> = (0..hidden).map(|j| j as f32 * 0.01).collect();
            let c0: Vec<f32> = (0..hidden).map(|j| -(j as f32) * 0.02).collect();
            let mut cell =
                LstmCell::new(input, hidden, w.clone(), b.clone(), h0.clone(), c0.clone());
            let (mut h, mut c) = (h0, c0);
            for t in 0..200 {
                let x: Vec<f32> = (0..input)
                    .map(|i| 0.8 * ((t * input + i) as f32 * 0.013).sin())
                    .collect();
                unpadded_step(&w, &b, input, hidden, &x, &mut h, &mut c);
                let got = cell.process::<Native>(&x);
                assert_eq!(got.len(), hidden);
                for (j, (a, b)) in got.iter().zip(&h).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "in {input} H {hidden} t {t} unit {j}"
                    );
                }
            }
        }
    }

    #[test]
    fn reset_restores_initial_state() {
        let w = vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0];
        let b = vec![0.0; 4];
        let mut cell = LstmCell::new(1, 1, w, b, vec![0.0], vec![0.0]);
        let first = cell.process::<Native>(&[0.5])[0];
        cell.process::<Native>(&[0.5]); // advance state
        cell.reset();
        let after = cell.process::<Native>(&[0.5])[0];
        assert!((first - after).abs() < 1e-7, "{first} vs {after}");
    }
}
