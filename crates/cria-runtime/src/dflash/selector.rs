//! DFlash-2 `CandidateSelector`: fast host-side pairwise bigram rescoring over top-K draft logits.
//!
//! Keeps `predecessor_codebook` and `successor_codebook` (`[vocab, rank]` BF16, ~206 MB for Muse
//! Glimmer 1.5) zero-copy memory-mapped on the host so they consume zero VRAM.

use super::weights::CodebookTable;
use crate::sampling::{Dice, Sampling};

/// Result of proposing a block of draft tokens, including candidate IDs and pairwise scores for
/// exact parity tests against `z-lab/dflash`.
#[derive(Debug, Clone)]
pub struct ProposedBlock {
    pub tokens: Vec<u32>,
    pub chances: Vec<f32>,
    pub candidates: Vec<Vec<u32>>,
    pub scores: Vec<Vec<f32>>,
}

/// Pairwise candidate selector using zero-copy host codebooks.
pub struct CandidateSelector {
    predecessor: CodebookTable,
    successor: CodebookTable,
    top_k: usize,
}

impl CandidateSelector {
    pub fn new(predecessor: CodebookTable, successor: CodebookTable, top_k: usize) -> Self {
        assert_eq!(predecessor.rank(), successor.rank());
        Self {
            predecessor,
            successor,
            top_k,
        }
    }

    pub fn rank(&self) -> usize {
        self.predecessor.rank()
    }

    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// Select one draft token per position from pre-extracted `[positions, top_k]` unary logits
    /// and candidate IDs, plus `[positions, rank]` projected hidden states (`hidden_projection(h)`).
    ///
    /// - Greedy (`sampling.is_greedy()`): picks exact `argmax` of `unary + pairwise` (matching
    ///   `z-lab/dflash`'s `CandidateSelector.select` with `temperature == 0`).
    /// - Sampled (`temperature > 0`): uses the same descending-CDF inverse-transform draw against
    ///   `dice` as `Sampling::draw`, maximizing acceptance with `Slot::draw_all` while preserving
    ///   exact lossless target-model verification.
    pub fn select_from_topk(
        &self,
        topk_vals: &[f32],
        topk_ids: &[u32],
        h_proj: &[f32],
        anchor_id: u32,
        sampling: Sampling,
        dice: &mut Dice,
    ) -> ProposedBlock {
        let rank = self.rank();
        let k = self.top_k;
        let positions = h_proj.len() / rank;
        let mut tokens = Vec::with_capacity(positions);
        let mut chances = Vec::with_capacity(positions);
        let mut all_candidates = Vec::with_capacity(positions);
        let mut all_scores = Vec::with_capacity(positions);

        let mut pred_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut scores = vec![0.0f32; k];
        let mut pred = anchor_id;

        for p in 0..positions {
            self.predecessor.row_into(pred, &mut pred_vec);
            let hp = &h_proj[p * rank..(p + 1) * rank];
            for (v, &h) in pred_vec.iter_mut().zip(hp) {
                *v *= h;
            }
            let cands = &topk_ids[p * k..(p + 1) * k];
            let unary = &topk_vals[p * k..(p + 1) * k];
            for i in 0..k {
                self.successor.row_into(cands[i], &mut succ_vec);
                let mut dot = 0.0f32;
                for (&a, &b) in pred_vec.iter().zip(&succ_vec) {
                    dot += a * b;
                }
                scores[i] = unary[i] + dot;
            }

            let (chosen, chance) = if sampling.is_greedy() {
                let mut best_i = 0usize;
                let mut best_s = scores[0];
                for i in 1..k {
                    if scores[i] > best_s || (scores[i] == best_s && cands[i] < cands[best_i]) {
                        best_s = scores[i];
                        best_i = i;
                    }
                }
                let denom: f32 = scores.iter().map(|&s| (s - best_s).exp()).sum();
                (cands[best_i], (1.0 / denom).clamp(0.0, 1.0))
            } else {
                sample_candidates(&scores, cands, sampling, dice)
            };

            all_candidates.push(cands.to_vec());
            all_scores.push(scores.clone());
            tokens.push(chosen);
            chances.push(chance);
            pred = chosen;
        }

        ProposedBlock {
            tokens,
            chances,
            candidates: all_candidates,
            scores: all_scores,
        }
    }
}

/// Coupled descending-CDF draw over candidate scores (mirrors `Sampling::draw`).
fn sample_candidates(
    scores: &[f32],
    cands: &[u32],
    sampling: Sampling,
    dice: &mut Dice,
) -> (u32, f32) {
    let mut order: Vec<(f32, u32)> = scores.iter().copied().zip(cands.iter().copied()).collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    let limit = if sampling.top_k > 0 {
        sampling.top_k.min(order.len())
    } else {
        order.len()
    };
    let kept = &order[..limit];
    let high = kept[0].0;
    let temp = f64::from(sampling.temperature);
    let weights: Vec<f64> = kept
        .iter()
        .map(|&(s, _)| (f64::from(s - high) / temp).exp())
        .collect();
    let mut sums = Vec::with_capacity(weights.len());
    let mut acc = 0.0;
    for &w in &weights {
        acc += w;
        sums.push(acc);
    }
    let total = *sums.last().unwrap_or(&1.0);
    let nucleus = if sampling.top_p >= 1.0 {
        total
    } else {
        let enough = f64::from(sampling.top_p) * total;
        sums.iter().copied().find(|&s| s >= enough).unwrap_or(total)
    };
    let roll = f64::from(dice.roll());
    let idx = sums
        .iter()
        .position(|&s| s > roll * nucleus)
        .unwrap_or(kept.len() - 1);
    (kept[idx].1, (weights[idx] / nucleus) as f32)
}

/// Apply optional `output_multiplier` and `final_logit_softcapping`, then extract exact top-K
/// `(values, ids)` per row on CPU (sorted descending by value, ties broken by smaller token ID).
pub(crate) fn host_topk(
    logits: &[f32],
    rows: usize,
    vocab: usize,
    top_k: usize,
    multiplier: f32,
    softcap: Option<f32>,
) -> (Vec<f32>, Vec<u32>) {
    let k = top_k.min(vocab);
    let mut out_vals = Vec::with_capacity(rows * k);
    let mut out_ids = Vec::with_capacity(rows * k);
    let mut buf: Vec<(f32, u32)> = Vec::with_capacity(vocab);
    for r in 0..rows {
        buf.clear();
        let row = &logits[r * vocab..(r + 1) * vocab];
        for (id, &raw) in row.iter().enumerate() {
            let mut v = raw * multiplier;
            if let Some(cap) = softcap {
                v = (v / cap).tanh() * cap;
            }
            buf.push((v, id as u32));
        }
        buf.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(v, id) in buf.iter().take(k) {
            out_vals.push(v);
            out_ids.push(id);
        }
    }
    (out_vals, out_ids)
}

/// Merge GPU per-chunk top-K output `[rows, chunks, top_k]` into global `[rows, top_k]`.
pub(crate) fn merge_chunk_topk(
    chunk_vals: &[f32],
    chunk_ids: &[u32],
    rows: usize,
    chunks: usize,
    top_k: usize,
) -> (Vec<f32>, Vec<u32>) {
    let per_row = chunks * top_k;
    let mut out_vals = Vec::with_capacity(rows * top_k);
    let mut out_ids = Vec::with_capacity(rows * top_k);
    let mut buf: Vec<(f32, u32)> = Vec::with_capacity(per_row);
    for r in 0..rows {
        buf.clear();
        let base = r * per_row;
        for i in 0..per_row {
            buf.push((chunk_vals[base + i], chunk_ids[base + i]));
        }
        buf.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for &(v, id) in buf.iter().take(top_k) {
            out_vals.push(v);
            out_ids.push(id);
        }
    }
    (out_vals, out_ids)
}
