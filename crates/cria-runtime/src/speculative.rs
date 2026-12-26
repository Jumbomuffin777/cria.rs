//! Speculative decoding: a drafter guesses the next tokens, and the model checks all of them in one
//! step.
//!
//! The check draws every token from the model's own distribution, with the same random number as
//! without drafts, and keeps a guess only if it is the token that was drawn. Drafts can therefore
//! never change an answer, greedy or sampled. For a single guess this is rejection sampling: it is
//! accepted with the probability that the model gives it, and otherwise replaced by a draw from the
//! rest.

use crate::RuntimeError;
use crate::executor::{Executor, Output, PAGE_TOKENS};
use crate::gpu_engine::{DraftSegment, Outputs, Prediction, Segment, Wanted};
use crate::math::top1_argmax;
use crate::paged_kv::PageId;
use crate::sampling::{Dice, Sampling};
use std::ops::Range;
use std::time::Instant;

/// One sequence after a step.
#[derive(Debug, Clone)]
pub struct DraftSlot<'a> {
    pub slot: usize,
    /// Every known token. The last one may not have been processed yet.
    pub tokens: &'a [u32],
    /// Rows of the last step that belong to the sequence, and the position of the first one.
    /// Rejected drafts are left out.
    pub rows: Range<usize>,
    pub pos: usize,
    /// Most tokens to guess. Zero while the prompt is not complete.
    pub limit: usize,
    pub sampling: Sampling,
    /// Copy of the random numbers that the check will use.
    pub dice: Dice,
    /// How well earlier guesses for this sequence matched their estimated chances.
    pub calibration: &'a Calibration,
}

/// What a guess has to bring in to make decoding faster.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Price {
    /// Chance at which one more row pays for itself.
    pub row: f32,
    /// Tokens that steps produce per second, which is what drafting time costs.
    pub second: f32,
}

/// Guesses for one sequence.
#[derive(Debug, Clone, PartialEq)]
pub struct Draft {
    tokens: Vec<u32>,
    /// Estimated chance of each guess, given that the ones before it are right.
    chances: Vec<f32>,
    /// Leading guesses that are worth checking, and the chance that all of them are right.
    rows: usize,
    combined: f32,
}

impl Default for Draft {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            chances: Vec::new(),
            rows: 0,
            combined: 1.0,
        }
    }
}

impl Draft {
    /// Add a guess. Returns whether it is worth checking. If not, further ones are not either, but
    /// this one still shows later whether the estimate was fair.
    pub fn push(&mut self, token: u32, chance: f32, slot: &DraftSlot<'_>, price: Price) -> bool {
        let depth = self.tokens.len();
        debug_assert_eq!(depth, self.rows, "the last guess was not worth checking");
        self.tokens.push(token);
        self.chances.push(chance);
        self.combined *= (chance * slot.calibration.factor(depth)).min(1.0);
        let pays = self.combined >= price.row;
        self.rows += usize::from(pays);
        pays
    }

    /// Guesses to check in the next step.
    pub fn worthy(&self) -> &[u32] {
        &self.tokens[..self.rows]
    }

    /// Build a draft block produced in a single parallel pass (e.g., DFlash-2), where every
    /// proposed token is checked together in one batched target step.
    pub fn from_block(tokens: Vec<u32>, chances: Vec<f32>) -> Self {
        debug_assert_eq!(tokens.len(), chances.len());
        let rows = tokens.len();
        let combined = chances.iter().copied().fold(1.0f32, |a, p| a * p);
        Self {
            tokens,
            chances,
            rows,
            combined,
        }
    }
}

/// Source of guesses. It may be wrong, but never changes what is generated.
pub trait SpeculativeDrafter {
    fn name(&self) -> &'static str;

    /// Guess the next tokens of every sequence that took part in the last step.
    fn draft(
        &mut self,
        executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        price: Price,
    ) -> Result<Vec<Draft>, RuntimeError>;

    /// A new sequence starts in `slot`.
    fn reset(&mut self, _slot: usize) {}
}

/// Continues with what followed the last few tokens earlier in the same sequence. This costs no
/// device memory and works well when an answer repeats its prompt, as in code edits.
#[derive(Debug, Clone)]
pub struct NgramLookupDrafter {
    /// Shortest and longest run of tokens to look for.
    pub shortest: usize,
    pub longest: usize,
}

impl Default for NgramLookupDrafter {
    fn default() -> Self {
        Self {
            shortest: 2,
            longest: 8,
        }
    }
}

impl NgramLookupDrafter {
    /// End and length of the longest earlier copy of the last tokens. The latest one wins.
    fn find(&self, tokens: &[u32]) -> Option<(usize, usize)> {
        let (&last, head) = tokens.split_last()?;
        let mut best = None;
        let mut length = self.shortest - 1;
        for end in (0..head.len()).rev() {
            if head[end] != last {
                continue;
            }
            let same = head[..end].iter().rev().zip(head.iter().rev());
            let run = 1 + same
                .take(self.longest - 1)
                .take_while(|(a, b)| a == b)
                .count();
            if run > length {
                (best, length) = (Some((end + 1, run)), run);
                if run == self.longest {
                    break;
                }
            }
        }
        best
    }
}

impl SpeculativeDrafter for NgramLookupDrafter {
    fn name(&self) -> &'static str {
        "ngram"
    }

    fn draft(
        &mut self,
        _executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        price: Price,
    ) -> Result<Vec<Draft>, RuntimeError> {
        let guess = |s: &DraftSlot<'_>| {
            let mut draft = Draft::default();
            if s.limit == 0 {
                return draft;
            }
            let Some((from, run)) = self.find(s.tokens) else {
                return draft;
            };
            // A copy that reaches the end of the sequence repeats itself.
            let period = s.tokens.len() - from;
            for i in 0..s.limit {
                // Longer copies are more likely to go on.
                let chance = 1.0 - 0.5 / (run + i) as f32;
                if !draft.push(s.tokens[from + i % period], chance, s, price) {
                    break;
                }
            }
            draft
        };
        Ok(slots.iter().map(guess).collect())
    }
}

/// One more token to predict after a guess.
struct Next {
    /// Index of the sequence in the list of slots.
    index: usize,
    /// Its row in the previous pass, counting only sequences that got a prediction.
    row: usize,
    /// Guesses before this one.
    depth: usize,
    token: u32,
}

/// Typical chance that one more guess is right as well.
const CONTINUE: f32 = 0.8;

/// Turn predictions into guesses, and ask `next` for more while they are worth the time. `first`
/// holds one prediction for every slot that wants guesses. `pass` follows the time that `next` takes.
fn guess_in_turn(
    slots: &[DraftSlot<'_>],
    price: Price,
    pass: &mut f32,
    first: Vec<Prediction>,
    mut next: impl FnMut(&[Next]) -> Result<Vec<Prediction>, RuntimeError>,
) -> Result<Vec<Draft>, RuntimeError> {
    let mut drafts = vec![Draft::default(); slots.len()];
    let wanted = slots.iter().enumerate().filter(|(_, s)| s.limit > 0);
    let mut live: Vec<_> = wanted.map(|(i, s)| (i, s.dice.clone())).collect();
    let mut predictions = first;
    loop {
        debug_assert_eq!(live.len(), predictions.len());
        let mut asked = Vec::new();
        let mut row = 0;
        let mut predicted = predictions.into_iter();
        live.retain_mut(|(index, dice)| {
            let (s, draft) = (&slots[*index], &mut drafts[*index]);
            let (token, chance) = match predicted.next().expect("one per live sequence") {
                Prediction::Best(token, chance) => (token, chance),
                Prediction::Logits(logits) => {
                    // The check rolls the same number, so similar distributions mostly agree.
                    s.sampling.draw(&logits, dice)
                }
            };
            let depth = draft.worthy().len();
            let more = draft.push(token, chance, s, price) && depth + 1 < s.limit;
            if more {
                asked.push(Next {
                    index: *index,
                    row,
                    depth,
                    token,
                });
            }
            row += 1;
            more
        });
        // All sequences share the next pass, so together they have to be worth its time.
        let expected = live.iter().map(|l| drafts[l.0].combined * CONTINUE);
        let gain: f32 = expected.map(|chance| (chance - price.row).max(0.0)).sum();
        if asked.is_empty() || gain <= *pass * price.second {
            return Ok(drafts);
        }
        let start = Instant::now();
        predictions = next(&asked)?;
        let seconds = start.elapsed().as_secs_f32();
        // Follow the usual time, and ignore the odd slow pass.
        *pass = match *pass {
            0.0 => seconds,
            usual => usual + 0.1 * (seconds.min(2.0 * usual) - usual),
        };
    }
}

fn wanted(s: &DraftSlot<'_>) -> Wanted {
    if s.limit == 0 {
        Wanted::Nothing
    } else if s.sampling.is_greedy() {
        Wanted::Best
    } else {
        Wanted::Logits
    }
}

/// Lets the draft layer that was trained with the model continue its residual streams.
///
/// The layer has a cache of its own, so it runs over every new row, also those of prompts. Its first
/// guess comes with that pass, and each further one takes a small pass of its own.
#[derive(Debug, Clone, Default)]
pub struct MtpDrafter {
    /// Recent time of a pass that only continues guesses, in seconds.
    pass: f32,
}

impl SpeculativeDrafter for MtpDrafter {
    fn name(&self) -> &'static str {
        "mtp"
    }

    fn draft(
        &mut self,
        executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        price: Price,
    ) -> Result<Vec<Draft>, RuntimeError> {
        let mut segments = Vec::new();
        // Last row of every sequence that wants guesses.
        let mut rows = Vec::new();
        let mut row = 0;
        for s in slots {
            let n = s.rows.len();
            segments.push(DraftSegment {
                slot: s.slot,
                source: s.rows.start,
                pos: s.pos,
                tokens: &s.tokens[s.pos + 1..][..n],
                wanted: wanted(s),
            });
            row += n;
            if s.limit > 0 {
                rows.push(row - 1);
            }
        }
        let first = executor.draft_pass(&segments)?;
        guess_in_turn(slots, price, &mut self.pass, first, |asked| {
            let segments: Vec<_> = asked
                .iter()
                .map(|n| DraftSegment {
                    slot: slots[n.index].slot,
                    source: if n.depth == 0 { rows[n.row] } else { n.row },
                    pos: slots[n.index].tokens.len() - 1 + n.depth,
                    tokens: std::slice::from_ref(&n.token),
                    wanted: wanted(&slots[n.index]),
                })
                .collect();
            executor.draft_pass(&segments)
        })
    }
}

/// Lets a small model with the same vocabulary guess. It works for any model, but takes device memory
/// and time for the small one.
pub struct ExternalModelDrafter {
    executor: Box<dyn Executor>,
    slots: Vec<Follower>,
    pass: f32,
}

/// What the small model knows of a sequence.
#[derive(Debug, Clone, Default)]
struct Follower {
    /// Processed tokens, including guesses.
    tokens: Vec<u32>,
    /// Tokens up to the last snapshot, for models that cannot simply go back.
    kept: usize,
    pages: usize,
}

impl ExternalModelDrafter {
    /// `executor` runs the small model with a slot for each slot of the large one, and pages for a full
    /// context in each. If it has recurrent state, it also needs a snapshot per slot.
    pub fn new(executor: Box<dyn Executor>) -> Result<Self, RuntimeError> {
        let l = executor.limits();
        if l.pages < l.slots * l.context.div_ceil(PAGE_TOKENS)
            || (l.recurrent && l.snapshots < l.slots)
        {
            return Err(RuntimeError::Model(
                "the draft model needs memory for every slot".into(),
            ));
        }
        Ok(Self {
            slots: vec![Follower::default(); l.slots],
            executor,
            pass: 0.0,
        })
    }

    /// Bring the small model to `tokens`, with room for `extra` more. Returns the logits after them
    /// if `output` is set.
    fn follow(
        &mut self,
        slot: usize,
        tokens: &[u32],
        extra: usize,
        output: bool,
    ) -> Result<Option<Vec<f32>>, RuntimeError> {
        let limits = self.executor.limits();
        let f = &mut self.slots[slot];
        let common = f.tokens.iter().zip(tokens).take_while(|(a, b)| a == b);
        let mut pos = common.count().min(tokens.len() - 1);
        if limits.recurrent && pos < f.tokens.len() {
            // Its state includes guesses that were wrong, or a token that is needed again.
            if f.kept <= pos && f.kept > 0 {
                self.executor.load_snapshot(slot, slot);
                pos = f.kept;
            } else {
                self.executor.clear_slot(slot);
                pos = 0;
            }
        }
        let per_slot = limits.context.div_ceil(PAGE_TOKENS);
        let room = (tokens.len() + extra).min(limits.context);
        for i in f.pages..room.div_ceil(PAGE_TOKENS) {
            let page = (slot * per_slot + i) as PageId;
            self.executor.map_page(slot, i, page);
            f.pages = i + 1;
        }
        let mut last = None;
        while pos < tokens.len() {
            let end = (pos + limits.rows).min(tokens.len());
            let outputs = if output && end == tokens.len() {
                Outputs::Last
            } else {
                Outputs::None
            };
            let segment = Segment {
                slot,
                pos,
                tokens: &tokens[pos..end],
                previous: &tokens[..pos],
                replay: 0,
                certain: end - pos,
                outputs,
                greedy: false,
            };
            last = self.executor.step(&[segment])?.pop();
            pos = end;
        }
        f.tokens.clear();
        f.tokens.extend_from_slice(tokens);
        Ok(last.map(|output| match output {
            Output::Logits(logits) => logits,
            Output::Best(_) => unreachable!("asked for logits"),
        }))
    }
}

/// The most likely token with its probability, or all logits for requests that draw.
fn prediction(s: &DraftSlot<'_>, logits: Vec<f32>) -> Prediction {
    if !s.sampling.is_greedy() {
        return Prediction::Logits(logits);
    }
    let best = top1_argmax(&logits);
    let total: f32 = logits.iter().map(|l| (l - logits[best]).exp()).sum();
    Prediction::Best(best as u32, 1.0 / total)
}

impl SpeculativeDrafter for ExternalModelDrafter {
    fn name(&self) -> &'static str {
        "model"
    }

    fn draft(
        &mut self,
        _executor: &mut dyn Executor,
        slots: &[DraftSlot<'_>],
        price: Price,
    ) -> Result<Vec<Draft>, RuntimeError> {
        let recurrent = self.executor.limits().recurrent;
        let mut first = Vec::new();
        for s in slots {
            let decoding = s.limit > 0;
            // While a prompt is processed, stay as far as the large model is.
            let known = match decoding {
                true => s.tokens,
                false => &s.tokens[..s.pos + s.rows.len()],
            };
            let logits = self.follow(s.slot, known, s.limit, decoding)?;
            if recurrent {
                self.executor.save_snapshot(s.slot, s.slot);
                self.slots[s.slot].kept = known.len();
            }
            first.extend(logits.map(|logits| prediction(s, logits)));
        }
        let mut pass = self.pass;
        let drafts = guess_in_turn(slots, price, &mut pass, first, |asked| {
            let mut predictions = Vec::new();
            for n in asked {
                let s = &slots[n.index];
                let known = &self.slots[s.slot].tokens;
                let tokens = [&known[..], &[n.token]].concat();
                let logits = self.follow(s.slot, &tokens, 0, true)?;
                predictions.push(prediction(s, logits.expect("asked for them")));
            }
            Ok(predictions)
        })?;
        self.pass = pass;
        Ok(drafts)
    }

    fn reset(&mut self, slot: usize) {
        let per_slot = self.executor.limits().context.div_ceil(PAGE_TOKENS);
        let old = std::mem::take(&mut self.slots[slot]);
        for i in 0..old.pages {
            self.executor.free_page((slot * per_slot + i) as PageId);
        }
        self.executor.clear_slot(slot);
    }
}

/// Compares the estimated chances of guesses with what really happened, by their place in a draft.
#[derive(Debug, Clone)]
pub struct Calibration {
    expected: [f32; 3],
    right: [f32; 3],
}

impl Default for Calibration {
    fn default() -> Self {
        // Start by believing the drafter, but let a few dozen guesses change that.
        Self {
            expected: [8.0; 3],
            right: [8.0; 3],
        }
    }
}

impl Calibration {
    /// Correction for the estimated chance of guess `depth`.
    pub fn factor(&self, depth: usize) -> f32 {
        let i = depth.min(2);
        self.right[i] / self.expected[i]
    }

    /// Compare a draft with the tokens that were generated instead.
    pub(crate) fn record(&mut self, draft: &Draft, tokens: &[u32]) {
        let guesses = draft.tokens.iter().zip(&draft.chances);
        for (depth, ((guess, chance), token)) in guesses.zip(tokens).enumerate() {
            let (i, right) = (depth.min(2), guess == token);
            // Old guesses fade, so the correction follows the text.
            self.expected[i] = self.expected[i] * 0.98 + chance;
            self.right[i] = self.right[i] * 0.98 + if right { 1.0 } else { 0.0 };
            if !right {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_prefers_long_then_recent_copies() {
        let d = NgramLookupDrafter::default();
        assert_eq!(d.find(&[]), None);
        assert_eq!(d.find(&[1, 2, 3]), None);
        // One equal token is not enough.
        assert_eq!(d.find(&[7, 2, 9, 2]), None);
        assert_eq!(d.find(&[1, 2, 5, 1, 2, 6, 1, 2]), Some((5, 2)));
        assert_eq!(d.find(&[9, 1, 2, 5, 1, 2, 6, 9, 1, 2]), Some((3, 3)));
        // A repeated token overlaps with itself.
        assert_eq!(d.find(&[4, 4, 4]), Some((2, 2)));
    }

    #[test]
    fn drafts_stop_where_they_no_longer_pay() {
        fn slot(calibration: &Calibration) -> DraftSlot<'_> {
            DraftSlot {
                slot: 0,
                tokens: &[1, 2],
                rows: 0..1,
                pos: 0,
                limit: 3,
                sampling: Sampling::default(),
                dice: Dice::new(0),
                calibration,
            }
        }
        let mut calibration = Calibration::default();
        let draft = |c: &Calibration| {
            let mut draft = Draft::default();
            let price = Price {
                row: 0.6,
                second: 0.0,
            };
            let pushed = [5, 6, 7]
                .iter()
                .take_while(|&&t| draft.push(t, 0.8, &slot(c), price));
            (pushed.count(), draft)
        };
        let (pays, last) = draft(&calibration);
        assert_eq!((pays, last.worthy()), (2, &[5, 6][..]));
        // The third guess is not checked, but it was made.
        assert_eq!(last.tokens, [5, 6, 7]);
        for _ in 0..200 {
            calibration.record(&last, &[9]);
        }
        assert!(calibration.factor(0) < 0.1);
        assert_eq!(calibration.factor(1), 1.0);
        let (pays, last) = draft(&calibration);
        assert_eq!((pays, last.worthy()), (0, &[][..]));
        // The guess alone is enough to find out that the drafter has become useful again.
        for _ in 0..200 {
            calibration.record(&last, &[5]);
        }
        assert!((calibration.factor(0) - 1.25).abs() < 0.05);
        // Now the first guess is as good as certain, so the third one pays too.
        assert_eq!(draft(&calibration).0, 3);
    }
}
