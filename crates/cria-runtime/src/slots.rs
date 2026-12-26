//! Continuous batching: many requests share a fixed number of slots, one step at a time.
//!
//! Every step advances each decoding slot, and fills up with prompt tokens of one waiting request.
//! How many depends on measured time: prompts may slow decoding slots down by a set fraction, and
//! run at full speed while nothing decodes. Finished prompts stay in a prefix cache. When pages run
//! out, cached prefixes go first, and then the youngest request goes back to the queue.
//!
//! With a [`SpeculativeDrafter`], decoding slots also check guesses of their next tokens. A slot can
//! then gain several tokens in one step, and its answer stays the same.

use crate::RuntimeError;
use crate::executor::{Executor, Limits, Output, PAGE_TOKENS};
use crate::gpu_engine::{Outputs, Segment};
use crate::paged_kv::PageId;
use crate::radix::{Evicted, PageAllocator, RadixPrefixCache};
use crate::sampling::{Dice, Sampling};
use crate::speculative::{Calibration, Draft, DraftSlot, Price, SpeculativeDrafter};
use rayon::prelude::*;
use std::collections::VecDeque;
use std::ops::Range;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SlotStatus {
    Queued,
    Prefilling,
    Decoding,
    Finished,
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    /// A stop token was generated.
    Stop,
    /// The request's token limit was reached.
    Length,
    /// The context or the page pool is full.
    Context,
    Cancelled,
}

/// A prompt and how to continue it.
#[derive(Debug, Clone, Default)]
pub struct Request {
    pub prompt: Vec<u32>,
    pub max_new_tokens: usize,
    /// Tokens that end the answer. They are part of the output.
    pub stop: Vec<u32>,
    pub sampling: Sampling,
    /// Return the logits that chose the last token.
    pub logits: bool,
    pub forced: Forced,
}

/// Tokens that go into an answer instead of being drawn, such as the start of a required tool call.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Forced {
    pub tokens: Vec<u32>,
    /// They follow the first copy of this token. Otherwise they start the answer.
    pub after: Option<u32>,
}

/// Something that happened to a request during a step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotEvent {
    pub id: usize,
    pub kind: EventKind,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    Token(u32),
    Finished(FinishReason),
}

/// Completed output of one request.
#[derive(Debug, Clone)]
pub struct SlotOutput {
    pub slot_id: usize,
    pub prompt_tokens: Vec<u32>,
    pub generated_tokens: Vec<u32>,
    /// Empty unless the request asked for them.
    pub last_logits: Vec<f32>,
    pub prefix_tokens_reused: usize,
    pub prefix_tokens_computed: usize,
    pub status: SlotStatus,
    pub reason: FinishReason,
    /// Time from submission to the first token.
    pub first_token: Option<Duration>,
}

/// Live view of one request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlotInfo {
    pub id: usize,
    /// Slot number, unless the request still waits.
    pub slot: Option<usize>,
    pub status: SlotStatus,
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    /// Tokens of the sequence that were processed or reused.
    pub processed_tokens: usize,
    pub pages: usize,
    pub paused: bool,
}

/// Live metrics across all slots in [`SlotManager`].
#[derive(Debug, Clone, Copy, Default)]
pub struct SlotMetrics {
    pub max_slots: usize,
    pub active_slots: usize,
    pub queued: usize,
    pub completed_slots: usize,
    pub cancelled_slots: usize,
    /// Requests that lost their pages and had to start over from the queue.
    pub preempted: usize,
    pub generated_tokens: usize,
    /// Guesses that were checked, and those that were right.
    pub drafted_tokens: usize,
    pub accepted_tokens: usize,
    pub steps: usize,
    pub prefix_tokens_reused: usize,
    pub prefix_tokens_computed: usize,
    /// Aggregate fraction of prompt tokens served directly from Radix prefix cache.
    pub kv_reuse_ratio: f64,
    /// Per-hit warm-slot KV reuse ratio (slots after initial cache miss).
    pub warm_kv_reuse_ratio: f64,
    /// Total prompt tokens divided by actually prefilled tokens (`> 5x` on shared prefixes!).
    pub prefill_compute_reduction: f64,
    pub pages_total: usize,
    pub pages_allocated: usize,
    pub pages_cached: usize,
    pub pages_shared: usize,
    pub peak_pages_shared: usize,
    pub snapshots: usize,
    /// Prompt tokens per step that the pacing currently allows next to decoding slots.
    pub prefill_rows: usize,
}

/// Scheduling choices that do not change any output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlotConfig {
    /// Requests that may wait for a slot. More are refused.
    pub queue: usize,
    /// Largest slowdown of decoding slots while prompts are processed.
    pub max_slowdown: f64,
    /// Seconds of that slowdown that quiet phases can save up. A new prompt runs at full speed until
    /// they are used up, so short ones start to answer at once.
    pub burst: f64,
    /// Shortest distance between snapshots of a prompt, in pages.
    pub snapshot_stride: usize,
}

impl Default for SlotConfig {
    fn default() -> Self {
        Self {
            queue: 64,
            max_slowdown: 0.08,
            burst: 2.0,
            snapshot_stride: 1,
        }
    }
}

struct Slot {
    id: usize,
    /// Prompt, then generated tokens.
    tokens: Vec<u32>,
    prompt: usize,
    /// Tokens whose state the executor holds.
    pos: usize,
    max_new: usize,
    stop: Vec<u32>,
    sampling: Sampling,
    dice: Dice,
    /// The first token to put in comes last.
    forced: Forced,
    pages: Vec<PageId>,
    /// Deepest prefix-cache node on this sequence.
    node: usize,
    /// Node whose state the slot started from.
    origin: usize,
    /// Where the prompt leaves text that an earlier one had as well.
    branch: usize,
    /// Whether the slot's state was set up.
    started: bool,
    paused: bool,
    /// Steps that this prompt waited while others ran.
    waited: usize,
    reused: usize,
    computed: usize,
    logits: bool,
    last_logits: Vec<f32>,
    /// Guesses to check in the next step.
    draft: Draft,
    calibration: Calibration,
    /// Accepted guesses of the last step. The executor has yet to apply their state.
    replay: usize,
    submitted: Instant,
    first_token: Option<Duration>,
}

impl Slot {
    fn left(&self) -> usize {
        self.tokens.len() - self.pos
    }

    /// Whether the next step produces a token from the last known one.
    fn decoding(&self) -> bool {
        self.started && self.left() == 1 && self.tokens.len() > self.prompt
    }

    fn status(&self) -> SlotStatus {
        if self.decoding() {
            SlotStatus::Decoding
        } else {
            SlotStatus::Prefilling
        }
    }

    /// The next token after `output`.
    fn draw(&mut self, output: Output) -> u32 {
        if self.forced.after.is_none()
            && let Some(token) = self.forced.tokens.pop()
        {
            return token;
        }
        let token = match output {
            Output::Best(token) => token,
            Output::Logits(logits) => {
                let (token, _) = self.sampling.draw(&logits, &mut self.dice);
                if self.logits {
                    self.last_logits = logits;
                }
                token
            }
        };
        self.forced.after = self.forced.after.filter(|&after| after != token);
        token
    }

    /// Tokens after the rows of a step, of which the last ones checked `drafts` guesses. Every token
    /// is drawn as without guesses, and the first difference makes the rest of the rows useless.
    fn draw_all(&mut self, outputs: Vec<Output>, drafts: usize) -> Vec<u32> {
        let mut drawn = Vec::with_capacity(outputs.len());
        for (i, output) in outputs.into_iter().enumerate() {
            let token = self.draw(output);
            drawn.push(token);
            if i >= drafts || self.draft.worthy()[i] != token {
                break;
            }
        }
        drawn
    }
}

fn median(values: impl Iterator<Item = f64>) -> Option<f64> {
    let mut sorted: Vec<_> = values.collect();
    sorted.sort_by(f64::total_cmp);
    sorted.get(sorted.len() / 2).copied()
}

/// Times of the last few steps without prompt tokens. Their rows vary with the number of guesses.
#[derive(Debug, Clone, Default)]
struct PlainSteps(VecDeque<(f64, f64)>);

impl PlainSteps {
    fn push(&mut self, rows: usize, seconds: f64) {
        if self.0.len() == 15 {
            self.0.pop_front();
        }
        self.0.push_back((rows as f64, seconds));
    }

    /// Time of one more row: the median over all pairs of steps, so outliers do not matter.
    fn per_row(&self) -> Option<f64> {
        let pairs = self.0.iter().enumerate().flat_map(|(i, a)| {
            let later = self.0.iter().skip(i + 1).filter(move |b| a.0 != b.0);
            later.map(move |b| (b.1 - a.1) / (b.0 - a.0))
        });
        // No row costs more than its share of a whole step.
        let shares = self.0.iter().map(|s| s.1 / s.0);
        Some(median(pairs)?.clamp(0.0, shares.fold(f64::INFINITY, f64::min)))
    }

    /// Expected time of a step with `rows` rows.
    fn at(&self, rows: usize) -> Option<f64> {
        let slope = self.per_row().unwrap_or(0.0);
        median(self.0.iter().map(|s| s.1 + slope * (rows as f64 - s.0)))
    }
}

/// Finds how many prompt tokens fit next to decoding slots without slowing them down too much.
struct Pace {
    limit: f64,
    /// Seconds that prompts may still take from decoding slots at full speed, and the most that can
    /// be saved up.
    credit: f64,
    burst: f64,
    /// Steps without prompt tokens, by the number of decoding slots.
    plain: Vec<PlainSteps>,
    /// Slowdown of the last few steps with prompt tokens.
    mixed: VecDeque<f64>,
    rows: usize,
    since_plain: usize,
}

impl Pace {
    /// Mixed steps between two plain ones, which keep the comparison up to date.
    const REFRESH: usize = 48;

    fn new(slots: usize, limit: f64, burst: f64) -> Self {
        Self {
            limit,
            credit: burst,
            burst,
            plain: vec![PlainSteps::default(); slots + 1],
            mixed: VecDeque::new(),
            rows: 1,
            since_plain: 0,
        }
    }

    /// Prompt tokens to add to a step with `decoding` slots.
    fn allowed(&self, decoding: usize) -> usize {
        // Three plain steps give a first estimate that one slow outlier cannot spoil.
        if self.plain[decoding].0.len() < 3 {
            0
        } else if self.credit > 0.0 {
            usize::MAX
        } else if self.since_plain >= Self::REFRESH {
            0
        } else {
            self.rows
        }
    }

    /// Book a step with `rows` rows of `decoding` slots, and `prompt` more.
    fn record(&mut self, decoding: usize, rows: usize, prompt: usize, seconds: f64) {
        if decoding == 0 {
            return;
        }
        if prompt == 0 {
            // A single plain step between two others is only there to compare them with.
            if self.since_plain == 0 {
                self.credit = (self.credit + self.limit * seconds).min(self.burst);
            }
            self.plain[decoding].push(rows, seconds);
            self.since_plain = 0;
            return;
        }
        self.since_plain += 1;
        let Some(plain) = self.plain[decoding].at(rows) else {
            return;
        };
        if self.credit > 0.0 {
            self.credit -= (seconds - plain).max(0.0);
            return;
        }
        if self.mixed.len() == 9 {
            self.mixed.pop_front();
        }
        self.mixed.push_back(seconds / plain);
        let slowdown = median(self.mixed.iter().copied()).expect("one sample");
        let allowed = 1.0 + self.limit;
        let step = (self.rows / 8).max(1);
        if self.mixed.len() >= 3 && slowdown > allowed {
            self.rows = self.rows.saturating_sub(step).max(1);
            self.mixed.clear();
        } else if self.mixed.len() >= 5 && slowdown < allowed * 0.97 && prompt >= self.rows {
            self.rows += step;
            self.mixed.clear();
        }
    }

    /// Price of guesses while steps produce `tokens` tokens on average.
    fn price(&self, decoding: usize, tokens: f64) -> Price {
        let plain = &self.plain[decoding];
        match plain.per_row().zip(plain.at(decoding)) {
            // A row pays if it adds tokens at least as fast as the step does without it.
            Some((row, step)) => Price {
                row: (row * tokens / step).clamp(0.05, 0.9) as f32,
                second: (tokens / step) as f32,
            },
            None => Price {
                row: 0.3,
                second: 0.0,
            },
        }
    }
}

/// Work of one slot in the next step.
struct Work {
    slot: usize,
    rows: usize,
    /// The last of these rows are guesses.
    drafts: usize,
    decode: bool,
}

/// Schedules requests on an [`Executor`].
pub struct SlotManager {
    executor: Box<dyn Executor>,
    drafter: Option<Box<dyn SpeculativeDrafter>>,
    drafting: bool,
    /// Average tokens per slot and step while decoding.
    gain: f64,
    limits: Limits,
    config: SlotConfig,
    slots: Vec<Option<Slot>>,
    queue: VecDeque<Slot>,
    pages: PageAllocator,
    cache: RadixPrefixCache,
    free_snapshots: Vec<usize>,
    pace: Pace,
    next_id: usize,
    outputs: Vec<SlotOutput>,
    events: Vec<SlotEvent>,
    totals: SlotMetrics,
    warm_reused: usize,
    warm_total: usize,
}

impl SlotManager {
    pub fn new(executor: Box<dyn Executor>, config: SlotConfig) -> Self {
        let limits = executor.limits();
        Self {
            slots: (0..limits.slots).map(|_| None).collect(),
            queue: VecDeque::new(),
            pages: PageAllocator::new(limits.pages),
            cache: RadixPrefixCache::new(limits.recurrent),
            free_snapshots: (0..limits.snapshots).rev().collect(),
            pace: Pace::new(limits.slots, config.max_slowdown, config.burst),
            next_id: 0,
            outputs: Vec::new(),
            events: Vec::new(),
            totals: SlotMetrics::default(),
            warm_reused: 0,
            warm_total: 0,
            drafter: None,
            drafting: true,
            gain: 1.0,
            executor,
            limits,
            config,
        }
    }

    /// Let `drafter` guess tokens for all requests from now on. It does nothing if the executor was
    /// set up without room for drafts.
    pub fn with_drafter(mut self, drafter: Box<dyn SpeculativeDrafter>) -> Self {
        self.drafter = (self.limits.drafts > 0).then_some(drafter);
        self
    }

    /// Turn guessing off and on again, for example to compare speeds. Do this between requests,
    /// because drafters may rely on having seen a whole sequence.
    pub fn set_drafting(&mut self, on: bool) {
        self.drafting = on;
    }

    pub fn drafter(&self) -> Option<&'static str> {
        self.drafter.as_ref().map(|d| d.name())
    }

    pub fn limits(&self) -> Limits {
        self.limits
    }

    pub fn executor(&self) -> &dyn Executor {
        &*self.executor
    }

    pub fn executor_mut(&mut self) -> &mut dyn Executor {
        &mut *self.executor
    }

    /// See [`Executor::keep_experts_in_place`].
    pub fn keep_experts_in_place(&mut self, fixed: bool) {
        self.executor.keep_experts_in_place(fixed);
    }

    /// Queue a request and return its id.
    pub fn submit(&mut self, request: Request) -> Result<usize, RuntimeError> {
        let refuse = |why: String| Err(RuntimeError::Model(why));
        let Request {
            prompt,
            max_new_tokens,
            stop,
            sampling,
            logits,
            mut forced,
        } = request;
        if prompt.is_empty() {
            return refuse("prompt_tokens must not be empty".into());
        }
        let known = |t: &u32| (*t as usize) < self.limits.vocab;
        if !prompt.iter().chain(&forced.tokens).all(known) {
            return refuse("token outside vocabulary".into());
        }
        let room = self
            .limits
            .context
            .min(self.limits.pages.saturating_mul(PAGE_TOKENS));
        if prompt.len() > room {
            return refuse(format!(
                "prompt of {} tokens exceeds the context of {room}",
                prompt.len()
            ));
        }
        if self.queue.len() >= self.config.queue && self.slots.iter().all(Option::is_some) {
            return Err(RuntimeError::Busy);
        }
        forced.tokens.reverse();
        let id = self.next_id;
        self.next_id += 1;
        self.queue.push_back(Slot {
            id,
            prompt: prompt.len(),
            tokens: prompt,
            pos: 0,
            max_new: max_new_tokens,
            stop,
            sampling,
            dice: Dice::new(sampling.seed),
            forced,
            pages: Vec::new(),
            node: 0,
            origin: 0,
            branch: 0,
            started: false,
            paused: false,
            waited: 0,
            reused: 0,
            computed: 0,
            logits,
            last_logits: Vec::new(),
            draft: Draft::default(),
            calibration: Calibration::default(),
            replay: 0,
            submitted: Instant::now(),
            first_token: None,
        });
        Ok(id)
    }

    /// Queue a greedy request.
    pub fn submit_prompt(
        &mut self,
        prompt: Vec<u32>,
        max_new_tokens: usize,
        stop: Vec<u32>,
    ) -> Result<usize, RuntimeError> {
        self.submit(Request {
            prompt,
            max_new_tokens,
            stop,
            ..Request::default()
        })
    }

    fn active(&self) -> impl Iterator<Item = &Slot> {
        self.slots.iter().flatten()
    }

    /// Requests that are running or waiting.
    pub fn active_count(&self) -> usize {
        self.active().count() + self.queue.len()
    }

    /// Whether any request still has prompt tokens to process.
    pub fn is_prefilling(&self) -> bool {
        !self.queue.is_empty() || self.active().any(|s| !s.decoding())
    }

    /// Let a slot wait, for example because its client does not read. Returns whether it exists.
    pub fn set_paused(&mut self, id: usize, paused: bool) -> bool {
        let slots = self.slots.iter_mut().flatten();
        let slot = slots.chain(&mut self.queue).find(|s| s.id == id);
        slot.map(|s| s.paused = paused).is_some()
    }

    fn reclaim(&mut self, evicted: Evicted) {
        for page in evicted.pages {
            self.executor.free_page(page);
        }
        self.free_snapshots.extend(evicted.snapshots);
    }

    /// Give back everything a slot holds.
    fn release(&mut self, slot: &mut Slot) {
        self.cache.unpin(slot.node);
        slot.node = 0;
        for page in slot.pages.drain(..) {
            if self.pages.release(page) {
                self.executor.free_page(page);
            }
        }
    }

    fn finish(&mut self, index: usize, reason: FinishReason) {
        let mut slot = self.slots[index].take().expect("active slot");
        self.release(&mut slot);
        self.close(slot, reason);
    }

    fn close(&mut self, mut slot: Slot, reason: FinishReason) {
        let cancelled = reason == FinishReason::Cancelled;
        if cancelled {
            self.totals.cancelled_slots += 1;
        } else {
            self.totals.completed_slots += 1;
        }
        self.events.push(SlotEvent {
            id: slot.id,
            kind: EventKind::Finished(reason),
        });
        let generated_tokens = slot.tokens.split_off(slot.prompt);
        self.outputs.push(SlotOutput {
            slot_id: slot.id,
            prompt_tokens: slot.tokens,
            generated_tokens,
            last_logits: slot.last_logits,
            prefix_tokens_reused: slot.reused,
            prefix_tokens_computed: slot.computed,
            status: if cancelled {
                SlotStatus::Cancelled
            } else {
                SlotStatus::Finished
            },
            reason,
            first_token: slot.first_token,
        });
    }

    /// Stop a request and free its pages at once. Returns whether it was still there.
    pub fn cancel_slot(&mut self, id: usize) -> bool {
        if let Some(at) = self.queue.iter().position(|s| s.id == id) {
            let slot = self.queue.remove(at).expect("queued");
            self.close(slot, FinishReason::Cancelled);
            return true;
        }
        let at = self
            .slots
            .iter()
            .position(|s| s.as_ref().is_some_and(|s| s.id == id));
        if let Some(index) = at {
            self.finish(index, FinishReason::Cancelled);
        }
        at.is_some()
    }

    /// Move waiting requests into free slots while their prompts fit beside the running ones.
    fn admit(&mut self) {
        while let Some(index) = self.slots.iter().position(Option::is_none) {
            let Some(next) = self.queue.front() else {
                return;
            };
            let pages = |s: &Slot| s.pages.len().max(s.tokens.len().div_ceil(PAGE_TOKENS));
            let running: usize = self.active().map(pages).sum();
            if running > 0 && running + pages(next) > self.limits.pages {
                return;
            }
            self.slots[index] = self.queue.pop_front();
        }
    }

    /// Set up the state of a slot, from the longest cached prefix if there is one.
    fn start(&mut self, index: usize) {
        let slot = self.slots[index].as_mut().expect("active slot");
        let found = self.cache.find(&slot.tokens);
        for &page in &found.pages {
            self.pages.retain(page);
        }
        self.cache.pin(found.node);
        slot.started = true;
        slot.pos = found.tokens;
        slot.node = found.node;
        slot.origin = found.node;
        slot.branch = found.known;
        slot.reused += found.tokens;
        self.totals.prefix_tokens_reused += found.tokens;
        if found.tokens > 0 {
            self.warm_reused += found.tokens;
            self.warm_total += slot.tokens.len();
        }
        for (i, &page) in found.pages.iter().enumerate() {
            self.executor.map_page(index, i, page);
        }
        slot.pages = found.pages;
        match found.snapshot {
            Some(id) if self.limits.recurrent => self.executor.load_snapshot(id, index),
            _ => self.executor.clear_slot(index),
        }
        if let Some(drafter) = &mut self.drafter {
            drafter.reset(index);
        }
    }

    /// Give slot `index` pages for its first `tokens` tokens. Returns how many tokens now fit.
    fn reserve(&mut self, index: usize, tokens: usize) -> usize {
        let held = self.slots[index].as_ref().expect("active slot").pages.len();
        let need = tokens.div_ceil(PAGE_TOKENS).saturating_sub(held);
        let missing = need.saturating_sub(self.pages.available());
        if missing > 0 {
            let evicted = self.cache.evict(&mut self.pages, missing);
            self.reclaim(evicted);
        }
        for i in held..held + need {
            let Some(page) = self.pages.alloc() else {
                break;
            };
            self.executor.map_page(index, i, page);
            let slot = self.slots[index].as_mut().expect("active slot");
            slot.pages.push(page);
        }
        let slot = self.slots[index].as_ref().expect("active slot");
        (slot.pages.len() * PAGE_TOKENS).min(tokens)
    }

    /// Send a slot back to the front of the queue. It keeps its tokens and starts over from them.
    fn preempt(&mut self, index: usize) {
        let mut slot = self.slots[index].take().expect("active slot");
        self.release(&mut slot);
        slot.started = false;
        slot.pos = 0;
        slot.replay = 0;
        slot.draft = Draft::default();
        self.totals.preempted += 1;
        self.queue.push_front(slot);
    }

    /// Pages of a prompt after which its state must be kept, and the distance between further places
    /// that are used while there is room to spare.
    ///
    /// A conversation goes on from the last whole page, and prompts with a common start resume where
    /// they part. Evenly spread states help prompts that differ somewhere else.
    fn snapshot_pages(&self, slot: &Slot) -> ([usize; 2], usize) {
        let last = slot.prompt.saturating_sub(1) / PAGE_TOKENS;
        let stride = last.div_ceil(self.limits.snapshots.max(1));
        let stride = stride.max(self.config.snapshot_stride).max(1);
        ([last, slot.branch / PAGE_TOKENS], stride)
    }

    fn keeps_snapshots(&self) -> bool {
        self.limits.snapshots > 0 && self.limits.recurrent
    }

    /// Next position where the state of a prompt is worth keeping.
    fn next_snapshot(&self, slot: &Slot) -> Option<usize> {
        if !self.keeps_snapshots() {
            return None;
        }
        let ([last, branch], stride) = self.snapshot_pages(slot);
        let page = slot.pos / PAGE_TOKENS + 1;
        let spare = !self.free_snapshots.is_empty();
        let spread = spare.then(|| page.next_multiple_of(stride));
        let places = [Some(last), Some(branch), spread].into_iter().flatten();
        let ahead = places.filter(|place| (page..=last).contains(place));
        ahead.min().map(|place| place * PAGE_TOKENS)
    }

    /// The prompt to work on next. Short remainders go first, but waiting raises the priority.
    fn next_prompt(&self) -> Option<usize> {
        let slots = self.slots.iter().enumerate();
        let waiting: Vec<_> = slots
            .filter_map(|(i, s)| Some((i, s.as_ref()?)))
            .filter(|(_, s)| !s.decoding() && !s.paused)
            .collect();
        // A prompt that starts like one in progress waits, because it can reuse those pages soon.
        let follows = |slot: &Slot| {
            !slot.started
                && waiting.iter().any(|(_, lead)| {
                    let same = lead.tokens.iter().zip(&slot.tokens);
                    let same = same.take_while(|(a, b)| a == b).count();
                    lead.started && same.min(lead.prompt) >= lead.pos + PAGE_TOKENS
                })
        };
        waiting
            .iter()
            .filter(|(_, s)| !follows(s))
            .min_by_key(|(_, s)| (s.left().saturating_sub(64 * s.waited), s.id))
            .map(|&(i, _)| i)
    }

    /// Choose the segments of the next step and reserve their pages.
    fn plan(&mut self) -> Vec<Work> {
        let mut work = Vec::new();
        for index in 0..self.slots.len() {
            let ready = |s: &Slot| s.decoding() && !s.paused;
            while let Some(slot) = self.slots[index].as_ref().filter(|s| ready(s)) {
                let (id, need) = (slot.id, slot.tokens.len());
                if self.reserve(index, need) == need {
                    work.push(Work {
                        slot: index,
                        rows: 1,
                        drafts: 0,
                        decode: true,
                    });
                    break;
                }
                // Out of pages: the youngest other request starts over later.
                let others = self.slots.iter().enumerate().filter_map(|(i, s)| {
                    let s = s.as_ref()?;
                    (i != index && !s.pages.is_empty()).then_some((s.id, i))
                });
                match others.max() {
                    Some((other, _)) if other < id => {
                        self.preempt(index);
                        break;
                    }
                    Some((_, victim)) => {
                        work.retain(|w| w.slot != victim);
                        self.preempt(victim);
                    }
                    None => {
                        self.finish(index, FinishReason::Context);
                        break;
                    }
                }
            }
        }
        let decoding = work.len();
        self.add_drafts(&mut work);
        let taken: usize = work.iter().map(|w| w.rows).sum();
        let free = self.limits.rows.saturating_sub(taken);
        let budget = match decoding {
            0 => free,
            n => self.pace.allowed(n).min(free),
        };
        if budget > 0
            && let Some(index) = self.next_prompt()
        {
            if !self.slots[index].as_ref().expect("waiting").started {
                self.start(index);
            }
            let slot = self.slots[index].as_ref().expect("waiting");
            let pos = slot.pos;
            let mut rows = slot.left().min(budget);
            if let Some(stop) = self.next_snapshot(slot) {
                rows = rows.min(stop - pos);
            }
            let rows = self.reserve(index, pos + rows).saturating_sub(pos);
            if rows > 0 {
                work.push(Work {
                    slot: index,
                    rows,
                    drafts: 0,
                    decode: false,
                });
            } else if decoding == 0 {
                // Nothing else will free pages, so make room or give up.
                let others = self.slots.iter().enumerate().filter_map(|(i, s)| {
                    let s = s.as_ref()?;
                    (i != index && !s.pages.is_empty()).then_some((s.id, i))
                });
                match others.max() {
                    Some((_, victim)) => self.preempt(victim),
                    None => self.finish(index, FinishReason::Context),
                }
            }
            for (i, slot) in self.slots.iter_mut().enumerate() {
                if let Some(slot) = slot.as_mut().filter(|s| i != index && !s.decoding()) {
                    slot.waited += 1;
                }
            }
        }
        work
    }

    /// Add the guesses of decoding slots, as far as rows, logits and pages reach.
    fn add_drafts(&mut self, work: &mut [Work]) {
        // A prompt's last token needs logits too.
        let most = self.limits.rows.min(self.limits.outputs.saturating_sub(1));
        let mut free = most.saturating_sub(work.len());
        for w in work {
            let slot = self.slots[w.slot].as_ref().expect("planned slot");
            let (known, wanted) = (slot.tokens.len(), slot.draft.worthy().len().min(free));
            if wanted > 0 {
                w.drafts = self.reserve(w.slot, known + wanted) - known;
                w.rows += w.drafts;
                free -= w.drafts;
            }
        }
    }

    /// Run one step. Returns the number of processed tokens, which is zero when there is nothing to
    /// do at the moment.
    pub fn step_all(&mut self) -> Result<usize, RuntimeError> {
        self.admit();
        let work = self.plan();
        if work.is_empty() {
            return Ok(0);
        }
        let tokens: Vec<Vec<u32>> = work
            .iter()
            .map(|w| {
                let slot = self.slots[w.slot].as_ref().expect("planned slot");
                let known = &slot.tokens[slot.pos..slot.pos + w.rows - w.drafts];
                [known, &slot.draft.worthy()[..w.drafts]].concat()
            })
            .collect();
        let segments: Vec<_> = work
            .iter()
            .zip(&tokens)
            .map(|(w, tokens)| {
                let slot = self.slots[w.slot].as_ref().expect("planned slot");
                let certain = w.rows - w.drafts;
                Segment {
                    slot: w.slot,
                    pos: slot.pos,
                    tokens,
                    previous: &slot.tokens[..slot.pos],
                    replay: slot.replay,
                    certain,
                    outputs: if w.drafts > 0 {
                        Outputs::All
                    } else if slot.pos + certain == slot.tokens.len() {
                        Outputs::Last
                    } else {
                        Outputs::None
                    },
                    greedy: slot.sampling.is_greedy() && !slot.logits,
                }
            })
            .collect();
        let started = Instant::now();
        let outputs = self.executor.step(&segments)?;
        let drawn = self.draw(&work, outputs);
        let decoding = work.iter().filter(|w| w.decode).count();
        let rows: usize = work.iter().filter(|w| w.decode).map(|w| w.rows).sum();
        let total: usize = work.iter().map(|w| w.rows).sum();
        self.totals.steps += 1;
        let mut first = 0;
        let mut kept = Vec::new();
        for (w, drawn) in work.into_iter().zip(drawn) {
            let slot = self.slots[w.slot].as_ref().expect("planned slot");
            let (id, index, pos, next) = (slot.id, w.slot, slot.pos, first + w.rows);
            let valid = self.advance(w, drawn);
            if self.slots[index].as_ref().is_some_and(|s| s.id == id) {
                kept.push((index, first..first + valid, pos));
            }
            first = next;
        }
        self.guess(kept, decoding)?;
        let seconds = started.elapsed().as_secs_f64();
        self.pace.record(decoding, rows, total - rows, seconds);
        self.totals.peak_pages_shared = self.totals.peak_pages_shared.max(self.pages.shared());
        Ok(total)
    }

    /// Draw the next tokens of all slots in `work`. The list of a slot stays empty while its prompt is
    /// not complete.
    fn draw(&mut self, work: &[Work], outputs: Vec<Output>) -> Vec<Vec<u32>> {
        // Sampling reads the whole vocabulary, so it is worth a few threads.
        let sampled = outputs.iter().any(|o| matches!(o, Output::Logits(_)));
        let mut outputs = outputs.into_iter();
        let mut slots: Vec<_> = self.slots.iter_mut().map(Option::as_mut).collect();
        let jobs: Vec<_> = work
            .iter()
            .map(|w| {
                let slot = slots[w.slot].take().expect("planned slot");
                let complete = slot.pos + w.rows - w.drafts == slot.tokens.len();
                let count = if complete { 1 + w.drafts } else { 0 };
                (slot, outputs.by_ref().take(count).collect(), w.drafts)
            })
            .collect();
        let draw = |(slot, outputs, drafts): (&mut Slot, Vec<_>, _)| slot.draw_all(outputs, drafts);
        match sampled && jobs.len() > 1 {
            true => jobs.into_par_iter().map(draw).collect(),
            false => jobs.into_iter().map(draw).collect(),
        }
    }

    /// Ask the drafter for the next tokens of the slots in `kept`, given as slot, valid rows of the
    /// step, and position of the first one.
    fn guess(
        &mut self,
        kept: Vec<(usize, Range<usize>, usize)>,
        decoding: usize,
    ) -> Result<(), RuntimeError> {
        if self.drafter.is_none() || !self.drafting {
            return Ok(());
        }
        let mut limits = Vec::new();
        for (index, _, _) in &kept {
            let slot = self.slots[*index].as_ref().expect("still active");
            let (known, answered) = (slot.tokens.len(), slot.tokens.len() - slot.prompt);
            // The step that checks the guesses adds one token of its own.
            let left = slot.max_new.saturating_sub(answered + 1);
            let room = self.limits.context.saturating_sub(known);
            let most = self.limits.drafts.min(left).min(room);
            // Drafters may keep a cache of their own on the same pages.
            limits.push(match slot.decoding() && most > 0 {
                true => self.reserve(*index, known + most).saturating_sub(known),
                false => 0,
            });
        }
        let drafter = self.drafter.as_mut().expect("checked above");
        let price = self.pace.price(decoding, self.gain * decoding as f64);
        let asks: Vec<_> = kept
            .into_iter()
            .zip(limits)
            .map(|((index, rows, pos), limit)| {
                let slot = self.slots[index].as_ref().expect("still active");
                DraftSlot {
                    slot: index,
                    tokens: &slot.tokens,
                    rows,
                    pos,
                    limit,
                    sampling: slot.sampling,
                    dice: slot.dice.clone(),
                    calibration: &slot.calibration,
                }
            })
            .collect();
        if asks.is_empty() {
            return Ok(());
        }
        let drafts = drafter.draft(&mut *self.executor, &asks, price)?;
        let slots: Vec<_> = asks.iter().map(|a| a.slot).collect();
        for (index, draft) in slots.into_iter().zip(drafts) {
            self.slots[index].as_mut().expect("still active").draft = draft;
        }
        Ok(())
    }

    /// Book the processed rows of one slot and the tokens that were drawn after them. Returns how many
    /// of the rows belong to the sequence, which leaves out wrong guesses.
    fn advance(&mut self, w: Work, drawn: Vec<u32>) -> usize {
        let certain = w.rows - w.drafts;
        let slot = self.slots[w.slot].as_mut().expect("planned slot");
        let from = slot.pos;
        slot.pos += certain;
        slot.replay = 0;
        if !w.decode {
            slot.waited = 0;
            slot.computed += w.rows;
            self.totals.prefix_tokens_computed += w.rows;
            self.cache_pages(w.slot, from);
        }
        let slot = self.slots[w.slot].as_mut().expect("planned slot");
        if slot.left() > 0 {
            return certain;
        }
        if slot.tokens.len() - slot.prompt >= slot.max_new {
            // Only prompts without an answer get here.
            self.finish(w.slot, FinishReason::Length);
            return certain;
        }
        let draft = std::mem::take(&mut slot.draft);
        let accepted = drawn.len() - 1;
        slot.pos += accepted;
        slot.replay = accepted;
        slot.calibration.record(&draft, &drawn);
        if w.decode {
            self.totals.drafted_tokens += w.drafts;
            self.totals.accepted_tokens += accepted;
            self.gain += 0.05 * (drawn.len() as f64 - self.gain);
        }
        for token in drawn {
            if !self.push_token(w.slot, token) {
                break;
            }
        }
        certain + accepted
    }

    /// Add a token to the answer. Returns whether the answer goes on.
    fn push_token(&mut self, index: usize, token: u32) -> bool {
        let slot = self.slots[index].as_mut().expect("active slot");
        slot.tokens.push(token);
        slot.first_token
            .get_or_insert_with(|| slot.submitted.elapsed());
        self.totals.generated_tokens += 1;
        self.events.push(SlotEvent {
            id: slot.id,
            kind: EventKind::Token(token),
        });
        let reason = if slot.stop.contains(&token) {
            Some(FinishReason::Stop)
        } else if slot.tokens.len() - slot.prompt >= slot.max_new {
            Some(FinishReason::Length)
        } else if slot.tokens.len() > self.limits.context {
            Some(FinishReason::Context)
        } else {
            None
        };
        if let Some(reason) = reason {
            self.finish(index, reason);
        }
        reason.is_none()
    }

    /// Put prompt pages that were completed since `from` into the prefix cache.
    fn cache_pages(&mut self, index: usize, from: usize) {
        let slot = self.slots[index].as_ref().expect("active slot");
        let whole = slot.pos.min(slot.prompt) / PAGE_TOKENS;
        let mut node = slot.node;
        for page in from / PAGE_TOKENS..whole {
            let block = &slot.tokens[page * PAGE_TOKENS..(page + 1) * PAGE_TOKENS];
            node = self
                .cache
                .insert(node, block, slot.pages[page], &mut self.pages);
        }
        let old = slot.node;
        let (page, rest) = (slot.pos / PAGE_TOKENS, slot.pos % PAGE_TOKENS);
        let (needed, stride) = self.snapshot_pages(slot);
        let whole = self.keeps_snapshots() && rest == 0 && page <= needed[0];
        let needed = whole && needed.contains(&page);
        let useful = whole && page.is_multiple_of(stride);
        if node != old {
            self.cache.pin(node);
            self.cache.unpin(old);
            self.slots[index].as_mut().expect("active slot").node = node;
        }
        if (needed || useful) && self.cache.snapshot(node).is_none() {
            let mut id = self.free_snapshots.pop();
            if needed && id.is_none() {
                // The state that this conversation started from is out of date now.
                let origin = self.slots[index].as_ref().expect("active slot").origin;
                id = self.cache.take_replaced_snapshot(origin);
                id = id.or_else(|| self.cache.take_oldest_snapshot());
            }
            if let Some(id) = id {
                self.executor.save_snapshot(index, id);
                self.cache.set_snapshot(node, id);
            }
        }
    }

    /// Step until every request that is not paused has finished.
    pub fn run_to_completion(&mut self) -> Result<Vec<SlotOutput>, RuntimeError> {
        let paused = |m: &Self| m.active().chain(&m.queue).all(|s| s.paused);
        while self.active_count() > 0 && !paused(self) {
            self.step_all()?;
        }
        Ok(self.take_outputs())
    }

    /// Finished requests since the last call, by id.
    pub fn take_outputs(&mut self) -> Vec<SlotOutput> {
        self.outputs.sort_by_key(|s| s.slot_id);
        std::mem::take(&mut self.outputs)
    }

    /// Tokens and endings since the last call, in order.
    pub fn take_events(&mut self) -> Vec<SlotEvent> {
        std::mem::take(&mut self.events)
    }

    /// Cancel everything. Cached prefixes stay.
    pub fn release_all_slots(&mut self) {
        let waiting = self.queue.iter().map(|s| s.id);
        let ids: Vec<_> = self.active().map(|s| s.id).chain(waiting).collect();
        for id in ids {
            self.cancel_slot(id);
        }
        self.outputs.clear();
        self.events.clear();
    }

    /// Cancel everything and empty the prefix cache.
    pub fn drain_and_clear(&mut self) {
        self.release_all_slots();
        let evicted = self.cache.clear(&mut self.pages);
        self.reclaim(evicted);
    }

    /// Every running and waiting request.
    pub fn slots(&self) -> Vec<SlotInfo> {
        let info = |slot: Option<usize>, s: &Slot| SlotInfo {
            id: s.id,
            slot,
            status: match slot {
                Some(_) => s.status(),
                None => SlotStatus::Queued,
            },
            prompt_tokens: s.prompt,
            generated_tokens: s.tokens.len() - s.prompt,
            processed_tokens: s.pos,
            pages: s.pages.len(),
            paused: s.paused,
        };
        let running = self.slots.iter().enumerate();
        running
            .filter_map(|(i, s)| Some(info(Some(i), s.as_ref()?)))
            .chain(self.queue.iter().map(|s| info(None, s)))
            .collect()
    }

    pub fn metrics(&self) -> SlotMetrics {
        let t = &self.totals;
        let ratio = |a: usize, b: usize| if b == 0 { 0.0 } else { a as f64 / b as f64 };
        let seen = t.prefix_tokens_reused + t.prefix_tokens_computed;
        SlotMetrics {
            max_slots: self.limits.slots,
            active_slots: self.active().count(),
            queued: self.queue.len(),
            kv_reuse_ratio: ratio(t.prefix_tokens_reused, seen),
            warm_kv_reuse_ratio: ratio(self.warm_reused, self.warm_total),
            prefill_compute_reduction: if t.prefix_tokens_computed == 0 {
                1.0
            } else {
                ratio(seen, t.prefix_tokens_computed)
            },
            pages_total: self.pages.capacity(),
            pages_allocated: self.pages.used(),
            pages_cached: self.cache.cached_pages(),
            pages_shared: self.pages.shared(),
            snapshots: self.cache.snapshot_count(),
            prefill_rows: self.pace.rows,
            ..*t
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    const VOCAB: u32 = 50;
    /// Content of a page that nobody owns.
    const FREE: u32 = u32::MAX;

    fn mix(state: u64, token: u32) -> u64 {
        (state ^ u64::from(token) ^ 0x51).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 3
    }

    /// The only possible continuation of `tokens`.
    fn follow(tokens: &[u32]) -> u32 {
        (tokens.iter().fold(0, |s, &t| mix(s, t)) % u64::from(VOCAB)) as u32
    }

    #[derive(Clone, Copy, Default)]
    struct State {
        hash: u64,
        pos: usize,
    }

    /// An engine whose next token depends on every token before it. It stores tokens in pages like
    /// a real cache, and fails as soon as a slot sees a page that does not belong to its sequence.
    struct Fake {
        limits: Limits,
        slots: Vec<State>,
        /// States after the certain rows of the last step and after each of its guesses.
        drafted: Vec<Vec<State>>,
        snapshots: Vec<State>,
        table: Vec<Vec<PageId>>,
        pages: Vec<[u32; PAGE_TOKENS]>,
        /// Rows of every step.
        steps: Rc<RefCell<Vec<Vec<usize>>>>,
    }

    impl Executor for Fake {
        fn limits(&self) -> Limits {
            self.limits
        }
        fn snapshot_bytes(&self) -> usize {
            8
        }
        fn clear_slot(&mut self, slot: usize) {
            self.slots[slot] = State::default();
            self.drafted[slot].clear();
        }
        fn save_snapshot(&mut self, slot: usize, id: usize) {
            assert!(self.drafted[slot].is_empty(), "guesses are not settled");
            self.snapshots[id] = self.slots[slot];
        }
        fn load_snapshot(&mut self, id: usize, slot: usize) {
            self.slots[slot] = self.snapshots[id];
            self.drafted[slot].clear();
        }
        fn map_page(&mut self, slot: usize, index: usize, page: PageId) {
            self.table[slot].truncate(index);
            assert_eq!(self.table[slot].len(), index);
            self.table[slot].push(page);
        }
        fn free_page(&mut self, page: PageId) {
            self.pages[page as usize] = [FREE; PAGE_TOKENS];
        }
        fn step(&mut self, segments: &[Segment<'_>]) -> Result<Vec<Output>, RuntimeError> {
            let rows: Vec<_> = segments.iter().map(|s| s.tokens.len()).collect();
            assert!(rows.iter().sum::<usize>() <= self.limits.rows);
            self.steps.borrow_mut().push(rows);
            let mut outputs = Vec::new();
            for s in segments {
                let state = &mut self.slots[s.slot];
                let drafted = std::mem::take(&mut self.drafted[s.slot]);
                match drafted.get(s.replay) {
                    Some(settled) => *state = *settled,
                    None => assert_eq!(s.replay, 0, "nothing to replay"),
                }
                assert!(s.tokens.len() - s.certain <= self.limits.drafts);
                if !self.limits.recurrent {
                    // Only pages carry the sequence, so any whole prefix can be resumed.
                    let hash = s.previous.iter().fold(0, |h, &t| mix(h, t));
                    *state = State { hash, pos: s.pos };
                }
                assert_eq!(state.pos, s.pos, "state of another position");
                assert_eq!(s.previous.len(), s.pos);
                let table = &self.table[s.slot];
                for (i, &t) in s.previous.iter().enumerate() {
                    let page = &self.pages[table[i / PAGE_TOKENS] as usize];
                    assert_eq!(page[i % PAGE_TOKENS], t, "page of another sequence");
                }
                for (i, &t) in s.tokens.iter().enumerate() {
                    let at = s.pos + i;
                    self.pages[table[at / PAGE_TOKENS] as usize][at % PAGE_TOKENS] = t;
                    state.hash = mix(state.hash, t);
                    state.pos += 1;
                    if i + 1 >= s.certain && s.certain < s.tokens.len() {
                        self.drafted[s.slot].push(*state);
                    }
                    let last = i + 1 == s.tokens.len();
                    if s.outputs == Outputs::All || (s.outputs == Outputs::Last && last) {
                        let best = (state.hash % u64::from(VOCAB)) as u32;
                        outputs.push(if s.greedy {
                            Output::Best(best)
                        } else {
                            // The second best token has a chance of one in five.
                            let mut row = vec![-1e9; VOCAB as usize];
                            row[best as usize] = 4.0f32.ln();
                            row[((best + 1) % VOCAB) as usize] = 0.0;
                            Output::Logits(row)
                        });
                    }
                }
            }
            assert!(outputs.len() <= self.limits.outputs);
            Ok(outputs)
        }
    }

    /// Knows the greedy answer, but is wrong every now and then, and too sure of itself.
    struct Guesser {
        dice: Dice,
        right: f32,
    }

    impl SpeculativeDrafter for Guesser {
        fn name(&self) -> &'static str {
            "test"
        }
        fn draft(
            &mut self,
            _executor: &mut dyn Executor,
            slots: &[DraftSlot<'_>],
            price: Price,
        ) -> Result<Vec<Draft>, RuntimeError> {
            let guess = |s: &DraftSlot<'_>| {
                // One row for every token between the old and the new end.
                assert!(!s.rows.is_empty() && s.pos + s.rows.len() < s.tokens.len());
                let mut tokens = s.tokens.to_vec();
                let mut draft = Draft::default();
                for _ in 0..s.limit {
                    let mut token = follow(&tokens);
                    if self.dice.roll() >= self.right {
                        token = (token + 1) % VOCAB;
                    }
                    if !draft.push(token, 0.9, s, price) {
                        break;
                    }
                    tokens.push(token);
                }
                draft
            };
            Ok(slots.iter().map(guess).collect())
        }
    }

    type Steps = Rc<RefCell<Vec<Vec<usize>>>>;

    fn manager(limits: Limits, config: SlotConfig) -> (SlotManager, Steps) {
        let guesser = Guesser {
            dice: Dice::new(limits.rows as u64),
            right: 0.7,
        };
        let steps = Steps::default();
        let fake = Fake {
            slots: vec![State::default(); limits.slots],
            drafted: vec![Vec::new(); limits.slots],
            snapshots: vec![State::default(); limits.snapshots],
            table: vec![Vec::new(); limits.slots],
            pages: vec![[FREE; PAGE_TOKENS]; limits.pages],
            steps: steps.clone(),
            limits,
        };
        let manager = SlotManager::new(Box::new(fake), config);
        (manager.with_drafter(Box::new(guesser)), steps)
    }

    fn limits() -> Limits {
        Limits {
            slots: 4,
            rows: 24,
            outputs: 4,
            context: 400,
            pages: 64,
            drafts: 0,
            snapshots: 3,
            vocab: VOCAB as usize,
            recurrent: true,
        }
    }

    #[track_caller]
    fn check(out: &SlotOutput) {
        let mut tokens = out.prompt_tokens.clone();
        for &t in &out.generated_tokens {
            assert_eq!(t, follow(&tokens), "request {}", out.slot_id);
            tokens.push(t);
        }
    }

    #[test]
    fn random_load_never_changes_an_answer() {
        let mut accepted = 0;
        for seed in 0..300u64 {
            let mut dice = Dice::new(seed);
            let mut below = |n: usize| (dice.roll() * n as f32) as usize;
            let limits = Limits {
                slots: 1 + below(5),
                rows: 5 + below(40),
                outputs: 5 + below(20),
                drafts: below(5),
                pages: 20 + below(30),
                snapshots: below(4),
                recurrent: seed % 3 != 0,
                ..limits()
            };
            let config = SlotConfig {
                queue: 5,
                snapshot_stride: 1 + below(4),
                ..Default::default()
            };
            let (mut m, _) = manager(limits, config);
            let mut wanted = std::collections::HashMap::new();
            let (mut done, mut refused, mut paused) = (0, 0, Vec::new());
            for round in 0..400 {
                if round < 250 && below(6) == 0 {
                    // A few common beginnings, so that prefixes are shared.
                    let family = below(3) as u32;
                    let mut prompt: Vec<u32> = (0..below(150) as u32)
                        .map(|i| (i * 7 + family * 13) % VOCAB)
                        .collect();
                    prompt.extend((0..1 + below(40)).map(|_| below(VOCAB as usize) as u32));
                    let count = below(60);
                    match m.submit_prompt(prompt, count, vec![]) {
                        Ok(id) => {
                            wanted.insert(id, count);
                        }
                        Err(RuntimeError::Busy) => refused += 1,
                        Err(e) => panic!("{e}"),
                    }
                }
                let ids: Vec<_> = m.slots().iter().map(|s| s.id).collect();
                if !ids.is_empty() && below(40) == 0 {
                    let id = ids[below(ids.len())];
                    assert!(m.cancel_slot(id));
                    wanted.remove(&id);
                } else if !ids.is_empty() && below(20) == 0 {
                    let id = ids[below(ids.len())];
                    m.set_paused(id, true);
                    paused.push(id);
                }
                if below(8) == 0 {
                    for id in paused.drain(..) {
                        m.set_paused(id, false);
                    }
                }
                m.step_all().unwrap();
            }
            for id in paused.drain(..) {
                m.set_paused(id, false);
            }
            for out in m.run_to_completion().unwrap() {
                check(&out);
                if out.status == SlotStatus::Cancelled {
                    continue;
                }
                let count = wanted.remove(&out.slot_id).expect("answered once");
                if out.reason == FinishReason::Length {
                    assert_eq!(out.generated_tokens.len(), count);
                }
                done += 1;
            }
            assert!(wanted.is_empty(), "seed {seed}: lost {wanted:?}");
            assert!(done > 0 && refused < 250);
            let metrics = m.metrics();
            accepted += metrics.accepted_tokens;
            assert!(limits.drafts > 0 || metrics.drafted_tokens == 0);
            assert_eq!(metrics.pages_allocated, metrics.pages_cached);
            m.drain_and_clear();
            assert_eq!(m.pages.used(), 0, "seed {seed} leaked pages");
            assert_eq!(m.free_snapshots.len(), limits.snapshots);
        }
        assert!(accepted > 10_000, "only {accepted} guesses were right");
    }

    /// Sampled answers must be the same token for token, not just as likely.
    #[test]
    fn forced_tokens_replace_drawn_ones() {
        let prompt = vec![3; 20];
        let answer = |forced: Forced, drafts| {
            let limits = Limits {
                drafts,
                outputs: 8,
                ..limits()
            };
            let (mut m, _) = manager(limits, SlotConfig::default());
            m.submit(Request {
                prompt: prompt.clone(),
                max_new_tokens: 40,
                forced,
                ..Default::default()
            })
            .unwrap();
            m.run_to_completion().unwrap().remove(0).generated_tokens
        };
        let free = answer(Forced::default(), 0);
        let tokens = vec![7, 8, 9];
        // Everything after them continues the text that they are part of now.
        let continues = |answer: &[u32], from: usize| {
            let all = [&prompt[..], answer].concat();
            (prompt.len() + from..all.len()).all(|i| all[i] == follow(&all[..i]))
        };
        for drafts in [0, 4] {
            let start = Forced {
                tokens: tokens.clone(),
                after: None,
            };
            let forced = answer(start, drafts);
            assert_eq!((forced.len(), &forced[..3]), (40, &tokens[..]));
            assert!(continues(&forced, 3));
            // The first copy of the fifth token is where they go.
            let at = free.iter().position(|t| *t == free[4]).unwrap() + 1;
            let later = Forced {
                tokens: tokens.clone(),
                after: Some(free[4]),
            };
            let forced = answer(later, drafts);
            assert_eq!(forced[..at], free[..at]);
            assert_eq!(forced[at..at + 3], tokens);
            assert!(continues(&forced, at + 3));
        }
        let (mut m, _) = manager(limits(), SlotConfig::default());
        let unknown = Request {
            prompt,
            forced: Forced {
                tokens: vec![VOCAB],
                after: None,
            },
            ..Default::default()
        };
        assert!(m.submit(unknown).is_err());
    }

    #[test]
    fn guesses_change_the_speed_but_not_the_answer() {
        let answers = |drafts, temperature| {
            let limits = Limits {
                drafts,
                outputs: 24,
                pages: 200,
                context: 700,
                ..limits()
            };
            let (mut m, _) = manager(limits, SlotConfig::default());
            for seed in 0..4 {
                m.submit(Request {
                    prompt: vec![seed as u32; 30],
                    max_new_tokens: 600,
                    sampling: Sampling {
                        temperature,
                        seed,
                        ..Default::default()
                    },
                    ..Default::default()
                })
                .unwrap();
            }
            let outs = m.run_to_completion().unwrap();
            let answers: Vec<_> = outs.into_iter().map(|o| o.generated_tokens).collect();
            (answers, m.metrics())
        };
        for temperature in [0.0, 1.0] {
            let (plain, slow) = answers(0, temperature);
            let (drafted, fast) = answers(4, temperature);
            assert_eq!(plain, drafted);
            assert!(fast.accepted_tokens > 500, "{}", fast.accepted_tokens);
            assert!(fast.steps < slow.steps * 3 / 4);
            assert_eq!(fast.generated_tokens, 2400);
        }
        let differ = answers(0, 0.0).0 != answers(0, 1.0).0;
        assert!(differ, "sampling had no effect");
    }

    #[test]
    fn conversations_keep_their_states() {
        let limits = Limits {
            slots: 2,
            snapshots: 4,
            pages: 400,
            ..limits()
        };
        let (mut m, _) = manager(limits, SlotConfig::default());
        let system: Vec<u32> = (0..100).map(|i| i % 11).collect();
        let mut chats: Vec<_> = (0..3u32)
            .map(|i| [&system[..], &[20 + i; 30]].concat())
            .collect();
        for turn in 0..4 {
            for (i, chat) in chats.iter_mut().enumerate() {
                let before = m.metrics().prefix_tokens_computed;
                m.submit_prompt(chat.clone(), 20, vec![]).unwrap();
                let out = m.run_to_completion().unwrap().remove(0);
                check(&out);
                let computed = m.metrics().prefix_tokens_computed - before;
                // Only the first two prompts read the common start. The second one leaves a state where
                // it ends. From then on, a turn costs the last answer and what was added to it.
                let most = match (turn, i) {
                    (0, 0 | 1) => 130,
                    (0, _) => 130 - 96,
                    _ => 20 + 15 + PAGE_TOKENS,
                };
                assert!(computed <= most, "chat {i}, turn {turn}: {computed} tokens");
                chat.extend(out.generated_tokens);
                chat.extend([30 + turn as u32; 15]);
            }
        }
    }

    #[test]
    fn events_follow_the_tokens() {
        let (mut m, _) = manager(limits(), SlotConfig::default());
        let prompt = vec![3; 20];
        let stop = {
            let mut t = prompt.clone();
            (0..6).for_each(|_| t.push(follow(&t)));
            t[25]
        };
        let id = m.submit_prompt(prompt, 100, vec![stop]).unwrap();
        let out = m.run_to_completion().unwrap().remove(0);
        assert_eq!(out.reason, FinishReason::Stop);
        assert_eq!(out.generated_tokens.last(), Some(&stop));
        assert!(out.first_token.is_some());
        let mut events = m.take_events();
        let end = events.pop().unwrap();
        assert_eq!(end.kind, EventKind::Finished(FinishReason::Stop));
        let tokens: Vec<_> = events.iter().map(|e| (e.id, e.kind)).collect();
        let expected = out.generated_tokens.iter();
        let expected: Vec<_> = expected.map(|&t| (id, EventKind::Token(t))).collect();
        assert_eq!(tokens, expected);
    }

    #[test]
    fn decoding_slots_advance_every_step_beside_a_long_prompt() {
        let limits = Limits {
            pages: 300,
            context: 1000,
            ..limits()
        };
        let (mut m, steps) = manager(limits, SlotConfig::default());
        for i in 0..3 {
            // Long enough even if the prompt advances by a single token per step.
            m.submit_prompt(vec![i; 5], 990, vec![]).unwrap();
        }
        while m.is_prefilling() {
            m.step_all().unwrap();
        }
        steps.borrow_mut().clear();
        m.submit_prompt(vec![9; 900], 1, vec![]).unwrap();
        while m.is_prefilling() {
            m.step_all().unwrap();
        }
        for rows in steps.borrow().iter() {
            assert_eq!(rows[..3], [1, 1, 1]);
            assert!(rows.len() <= 4 && rows.iter().sum::<usize>() <= 24);
        }
        m.run_to_completion().unwrap().iter().for_each(check);
    }

    #[test]
    fn a_full_pool_sends_the_youngest_request_back() {
        let limits = Limits {
            pages: 12,
            snapshots: 0,
            ..limits()
        };
        let (mut m, _) = manager(limits, SlotConfig::default());
        for i in 0..3 {
            m.submit_prompt(vec![i; 40], 80, vec![]).unwrap();
        }
        let outs = m.run_to_completion().unwrap();
        assert!(m.metrics().preempted > 0);
        for out in &outs {
            check(out);
            assert_eq!(out.generated_tokens.len(), 80);
        }
        // Alone and still too large: the answer ends where the memory does.
        m.submit_prompt(vec![4; 100], 200, vec![]).unwrap();
        let out = m.run_to_completion().unwrap().remove(0);
        assert_eq!(out.reason, FinishReason::Context);
        assert_eq!(out.prompt_tokens.len() + out.generated_tokens.len(), 193);
        check(&out);
    }

    /// Slow outliers at high row counts must not make a small step look free.
    #[test]
    fn step_times_stay_positive_in_noise() {
        for seed in 0..2000 {
            let mut noise = Dice::new(seed);
            let mut steps = PlainSteps::default();
            for _ in 0..15 {
                let rows = 8 + (noise.roll() * 24.0) as usize;
                let slow = if noise.roll() < 0.4 { 6.0 } else { 1.0 };
                steps.push(rows, (0.010 + 0.0005 * rows as f64) * slow);
            }
            for rows in [1, 8, 20, 64] {
                let seconds = steps.at(rows).unwrap();
                // Beyond the samples, a step takes at least as long as within them.
                let least = 0.0005 * rows.min(32) as f64;
                assert!(seconds >= least, "{rows} rows in {seconds} s");
            }
        }
    }

    #[test]
    fn short_prompts_use_saved_time() {
        let (plain, per_row, most) = (0.020, 0.001, 57);
        let mut pace = Pace::new(8, 0.10, 1.0);
        let step = |pace: &mut Pace, waiting: bool| {
            let rows = if waiting {
                pace.allowed(7).min(most)
            } else {
                0
            };
            let seconds = plain + per_row * rows as f64;
            pace.record(7, 7, rows, seconds);
            (rows, seconds)
        };
        let spent = |pace: &mut Pace, steps: usize| {
            let taken = (0..steps).map(|_| step(pace, true).1 - plain);
            taken.sum::<f64>()
        };
        for _ in 0..3 {
            step(&mut pace, false);
        }
        // At first a prompt takes whole steps, until it has used up the credit.
        assert_eq!(step(&mut pace, true).0, most);
        let burst = spent(&mut pace, 40);
        assert!((0.9..1.2).contains(&burst), "{burst}");
        // From then on a long prompt keeps to the limit, and saves nothing up.
        let steps = 2000;
        let share = spent(&mut pace, steps) / (steps as f64 * plain);
        assert!((0.05..0.115).contains(&share), "{share}");
        assert!(step(&mut pace, true).0 < 5);
        // Ten quiet seconds bring one second back.
        for _ in 0..250 {
            step(&mut pace, false);
        }
        let half = spent(&mut pace, 20);
        assert!((0.4..0.75).contains(&half), "{half}");
        for _ in 0..5000 {
            step(&mut pace, false);
        }
        let burst = spent(&mut pace, 40);
        assert!((0.9..1.2).contains(&burst), "{burst}");
    }

    #[test]
    fn pace_settles_at_the_allowed_slowdown() {
        for (plain, per_row) in [(0.020, 0.0005), (0.012, 0.0002), (0.020, 0.004)] {
            let mut pace = Pace::new(8, 0.10, 0.0);
            let mut noise = Dice::new(3);
            let mut mixed = Vec::new();
            for step in 0..3000 {
                let rows = pace.allowed(7).min(57);
                let jitter = 1.0 + 0.02 * (f64::from(noise.roll()) - 0.5);
                let seconds = (plain + per_row * rows as f64) * jitter;
                pace.record(7, 7, rows, seconds);
                if step > 1000 && rows > 0 {
                    mixed.push(rows as f64);
                }
            }
            let mean = mixed.iter().sum::<f64>() / mixed.len() as f64;
            let ideal = (plain * 0.10 / per_row).max(1.0);
            assert!(
                mean > 0.75 * ideal && mean < 1.1 * ideal,
                "{mean} of {ideal}"
            );
        }
    }
}
