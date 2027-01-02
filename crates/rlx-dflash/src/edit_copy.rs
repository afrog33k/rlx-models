// Algorithm ported from HelgeMagnusKeck/Nibbler-Kernel-Nvidia-Qwen4-35B-A3B
// (engine/lookup.cpp, engine/edit_copy.cpp), MIT License.
//
// O(1) hash-chained prompt-lookup suffix matching (`PromptLookup`) paired with
// online edit-replacement learning (`EditCopy`). While copying from earlier
// context, differences the model writes before resynchronizing (e.g., symbol
// renames) are learnt as `(a -> b)` replacements and applied inside later
// lookup drafts. Drafts only: the target verifies every drafted token, so
// greedy outputs remain exact.

use std::collections::HashMap;

pub const K_MAX_MATCH: usize = 32;
pub const K_MAX_TRIES: usize = 64;

/// A candidate continuation returned by [`PromptLookup`] or [`EditCopy::propose`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LookupMatch {
    /// Matched suffix length (0 means no match).
    pub length: usize,
    /// Start index of the continuation in `tokens` (or in `built` when `built == true`).
    pub start: i32,
    /// Number of continuation tokens available from `start`.
    pub avail: usize,
    /// When true, draft tokens live in `PromptLookup::built()` instead of `tokens`.
    pub built: bool,
}

/// O(1) hash-chained backward suffix matcher over token history.
#[derive(Debug, Clone)]
pub struct PromptLookup {
    tokens: Vec<u32>,
    prev: Vec<i32>,
    last: HashMap<u32, i32>,
    built: Vec<u32>,
}

impl Default for PromptLookup {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptLookup {
    pub fn new() -> Self {
        Self {
            tokens: Vec::with_capacity(4096),
            prev: Vec::with_capacity(4096),
            last: HashMap::with_capacity(1024),
            built: Vec::with_capacity(K_MAX_MATCH),
        }
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.prev.clear();
        self.last.clear();
        self.built.clear();
    }

    pub fn push(&mut self, toks: &[u32]) {
        self.tokens.reserve(toks.len());
        self.prev.reserve(toks.len());
        for &tok in toks {
            let p = self.last.insert(tok, self.tokens.len() as i32).unwrap_or(-1);
            self.prev.push(p);
            self.tokens.push(tok);
        }
    }

    pub fn set_history(&mut self, toks: &[u32]) {
        self.clear();
        self.push(toks);
    }

    #[inline]
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    #[inline]
    pub fn at(&self, idx: i32) -> Option<u32> {
        if idx < 0 {
            None
        } else {
            self.tokens.get(idx as usize).copied()
        }
    }

    #[inline]
    pub fn built(&self) -> &[u32] {
        &self.built
    }

    #[inline]
    pub fn built_mut(&mut self) -> &mut Vec<u32> {
        &mut self.built
    }

    /// Return up to `max_k` drafted tokens from `m`.
    pub fn proposal_tokens(&self, m: &LookupMatch, max_k: usize) -> Vec<u32> {
        if m.length == 0 || m.start < 0 || max_k == 0 {
            return Vec::new();
        }
        let s = m.start as usize;
        let src = if m.built { &self.built } else { &self.tokens };
        if s >= src.len() {
            return Vec::new();
        }
        let take = max_k.min(m.avail).min(src.len() - s);
        src[s..s + take].to_vec()
    }

    /// Find the longest earlier match for the suffix ending at the last pushed token.
    pub fn find(&self) -> LookupMatch {
        let mut best = LookupMatch::default();
        let n = self.tokens.len();
        if n == 0 {
            return best;
        }
        let mut p = self.prev[n - 1];
        let mut tries = 0usize;
        while p >= 0 && tries < K_MAX_TRIES {
            tries += 1;
            let j = p as usize;
            let mut len = 1usize;
            while len < K_MAX_MATCH && j >= len && n > len && self.tokens[j - len] == self.tokens[n - 1 - len] {
                len += 1;
            }
            if j + 1 < n && len > best.length {
                best = LookupMatch {
                    length: len,
                    start: (j + 1) as i32,
                    avail: n - 1 - j,
                    built: false,
                };
                if len == K_MAX_MATCH {
                    break;
                }
            }
            p = self.prev[j];
        }
        best
    }

    /// Like [`Self::find`], also handling callers where `anchor` has not yet been
    /// pushed to `tokens`.
    pub fn find_with_anchor(&self, anchor: u32) -> LookupMatch {
        let n = self.tokens.len();
        if n == 0 {
            return LookupMatch::default();
        }
        if self.tokens[n - 1] == anchor {
            return self.find();
        }
        let mut best = LookupMatch::default();
        let mut p = self.last.get(&anchor).copied().unwrap_or(-1);
        let mut tries = 0usize;
        while p >= 0 && tries < K_MAX_TRIES {
            tries += 1;
            let j = p as usize;
            let mut len = 1usize;
            while len < K_MAX_MATCH
                && j >= len
                && n >= len
                && self.tokens[j - len] == self.tokens[n - len]
            {
                len += 1;
            }
            if j + 1 < n && len > best.length {
                best = LookupMatch {
                    length: len,
                    start: (j + 1) as i32,
                    avail: n - 1 - j,
                    built: false,
                };
                if len == K_MAX_MATCH {
                    break;
                }
            }
            p = self.prev[j];
        }
        best
    }
}

pub const K_MAX_REPS: usize = 16;
pub const K_MAX_SPAN: usize = 8;
pub const K_RESYNC: usize = 4;
pub const K_MIN_RUN: usize = 12;
pub const K_MAX_APPS: usize = 16;
const K_COUNT_MAX: i16 = 1000;
const K_INSIDE: i32 = -2;

#[derive(Debug, Clone, Copy)]
struct Rep {
    a: [u32; K_MAX_SPAN],
    b: [u32; K_MAX_SPAN],
    na: usize,
    nb: usize,
    hits: i16,
    misses: i16,
    used: u32,
}

impl Default for Rep {
    fn default() -> Self {
        Self {
            a: [0; K_MAX_SPAN],
            b: [0; K_MAX_SPAN],
            na: 0,
            nb: 0,
            hits: 0,
            misses: 0,
            used: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct App {
    rep: usize,
    at: usize,
    len: usize,
}

/// Online replacement learner carried into prompt-lookup proposals.
#[derive(Debug, Clone)]
pub struct EditCopy {
    reps: [Rep; K_MAX_REPS],
    nreps: usize,
    clock: u32,
    learnt: i64,
    hits: i64,
    misses: i64,
    // Copy cursor over `look.tokens()`.
    cur: Option<i32>,
    run: usize,
    edit_end: i32,
    // Pending difference awaiting `K_RESYNC` matching tokens.
    pend: Option<(i32, usize, usize)>, // (source index pend_s, output index pend_o, pend_run)
    // In-flight proposal state (propose -> observe).
    plan_fresh: bool,
    plan_has_src: bool,
    plan_identity: bool,
    plan_start: i32,
    plan_follow: bool,
    plan_continues: bool,
    plan_credit: usize,
    plan_end: i32,
    plan_resolves: bool,
    plan_tok: Vec<u32>,
    plan_after: Vec<i32>,
    plan_refuse: Vec<i32>,
    plan_at: Vec<i32>,
    plan_ends: Vec<bool>,
    plan_q: Vec<u8>,
    plan_pre: usize,
    apps: [App; K_MAX_APPS],
    napps: usize,
}

impl Default for EditCopy {
    fn default() -> Self {
        Self::new()
    }
}

impl EditCopy {
    pub fn new() -> Self {
        Self {
            reps: [Rep::default(); K_MAX_REPS],
            nreps: 0,
            clock: 0,
            learnt: 0,
            hits: 0,
            misses: 0,
            cur: None,
            run: 0,
            edit_end: -1,
            pend: None,
            plan_fresh: false,
            plan_has_src: false,
            plan_identity: true,
            plan_start: 0,
            plan_follow: false,
            plan_continues: false,
            plan_credit: 0,
            plan_end: -1,
            plan_resolves: false,
            plan_tok: Vec::with_capacity(K_MAX_MATCH),
            plan_after: Vec::with_capacity(K_MAX_MATCH),
            plan_refuse: Vec::with_capacity(K_MAX_MATCH),
            plan_at: Vec::with_capacity(K_MAX_MATCH),
            plan_ends: Vec::with_capacity(K_MAX_MATCH),
            plan_q: Vec::with_capacity(K_MAX_MATCH),
            plan_pre: 0,
            apps: [App::default(); K_MAX_APPS],
            napps: 0,
        }
    }

    pub fn clear(&mut self) {
        self.reps = [Rep::default(); K_MAX_REPS];
        self.nreps = 0;
        self.clock = 0;
        self.learnt = 0;
        self.hits = 0;
        self.misses = 0;
        self.cur = None;
        self.run = 0;
        self.edit_end = -1;
        self.pend = None;
        self.plan_fresh = false;
        self.plan_has_src = false;
        self.plan_identity = true;
        self.plan_start = 0;
        self.plan_follow = false;
        self.plan_continues = false;
        self.plan_credit = 0;
        self.plan_end = -1;
        self.plan_resolves = false;
        self.plan_tok.clear();
        self.plan_after.clear();
        self.plan_refuse.clear();
        self.plan_at.clear();
        self.plan_ends.clear();
        self.plan_q.clear();
        self.plan_pre = 0;
        self.napps = 0;
    }

    #[inline]
    pub fn replacements(&self) -> usize {
        self.nreps
    }

    #[inline]
    pub fn learnt(&self) -> i64 {
        self.learnt
    }

    #[inline]
    pub fn hits(&self) -> i64 {
        self.hits
    }

    #[inline]
    pub fn misses(&self) -> i64 {
        self.misses
    }

    #[inline]
    pub fn carried(&self, offered: usize) -> bool {
        self.plan_follow || (self.napps > 0 && self.apps[0].at < offered)
    }

    /// True if substitutions carry immediately; insertions/deletions wait until confirmed (`hits > 0`).
    #[inline]
    fn carry(r: &Rep) -> bool {
        if r.hits > 0 {
            return true;
        }
        r.na > 0 && r.nb > 0 && r.a[0] != r.b[0] && r.a[r.na - 1] != r.b[r.nb - 1]
    }

    fn drop_rep(&mut self, r: usize) {
        self.nreps -= 1;
        self.reps[r] = self.reps[self.nreps];
        self.reps[self.nreps] = Rep::default();
    }

    /// Learn `a -> b`; returns true when already known (incrementing `hits`).
    fn learn(&mut self, a: &[u32], b: &[u32], may_add: bool) -> bool {
        if a.len() > K_MAX_SPAN || b.len() > K_MAX_SPAN {
            return false;
        }
        for i in 0..self.nreps {
            let r = &mut self.reps[i];
            if r.na != a.len() || &r.a[..r.na] != a {
                continue;
            }
            if r.nb == b.len() && &r.b[..r.nb] == b {
                r.used = self.clock;
                r.hits = (r.hits + 1).min(K_COUNT_MAX);
                return true;
            }
            if !may_add {
                return false;
            }
            r.used = self.clock;
            r.nb = b.len();
            r.b[..b.len()].copy_from_slice(b);
            r.hits = 0;
            r.misses = 0;
            self.learnt += 1;
            return false;
        }
        if !may_add {
            return false;
        }
        let slot = if self.nreps == K_MAX_REPS {
            let mut lru = 0usize;
            for i in 1..K_MAX_REPS {
                if self.reps[i].used < self.reps[lru].used {
                    lru = i;
                }
            }
            lru
        } else {
            let s = self.nreps;
            self.nreps += 1;
            s
        };
        let mut rep = Rep {
            na: a.len(),
            nb: b.len(),
            used: self.clock,
            ..Rep::default()
        };
        rep.a[..a.len()].copy_from_slice(a);
        rep.b[..b.len()].copy_from_slice(b);
        self.reps[slot] = rep;
        self.learnt += 1;
        false
    }

    fn written(&self, look: &PromptLookup, src_idx: i32, o: usize, n: usize, insertions: bool) -> Option<usize> {
        let out = look.tokens();
        for r in 0..self.nreps {
            let rp = &self.reps[r];
            if o + rp.nb > n {
                continue;
            }
            if insertions && !(rp.na == 1 && rp.nb >= 2 && rp.b[0] == rp.a[0]) {
                continue;
            }
            if (0..rp.na).any(|q| look.at(src_idx + q as i32) != Some(rp.a[q])) {
                continue;
            }
            if (0..rp.nb).any(|q| out[o + q] != rp.b[q]) {
                continue;
            }
            if rp.nb == 0 && !(o < n && look.at(src_idx + rp.na as i32) == Some(out[o])) {
                continue;
            }
            return Some(r);
        }
        None
    }

    fn begun(&self, look: &PromptLookup, src_idx: i32, o: usize, n: usize) -> bool {
        let out = look.tokens();
        if n <= o {
            return false;
        }
        let w = n - o;
        for r in 0..self.nreps {
            let rp = &self.reps[r];
            if w >= rp.nb {
                continue;
            }
            if (0..rp.na).all(|q| look.at(src_idx + q as i32) == Some(rp.a[q]))
                && (0..w).all(|q| out[o + q] == rp.b[q])
            {
                return true;
            }
        }
        false
    }

    fn follow(&mut self, look: &PromptLookup, mut o: usize, n: usize) {
        let out = look.tokens();
        while o < n {
            let Some(cur_idx) = self.cur else {
                break;
            };
            let s = look.at(cur_idx);
            if s == Some(out[o]) {
                self.cur = Some(cur_idx + 1);
                self.run += 1;
                o += 1;
                continue;
            }
            let mut found = self.written(look, cur_idx, o, n, false).map(|r| (r, 0usize));
            if found.is_none() && o >= 1 && cur_idx >= 1 {
                found = self
                    .written(look, cur_idx - 1, o - 1, n, true)
                    .map(|r| (r, 1usize));
            }
            if let Some((r, back)) = found {
                let (na, nb) = {
                    let rp = &mut self.reps[r];
                    rp.hits = (rp.hits + 1).min(K_COUNT_MAX);
                    rp.used = self.clock;
                    (rp.na, rp.nb)
                };
                self.cur = Some(cur_idx + na as i32 - back as i32);
                o += nb - back;
                self.run += nb - back;
                self.edit_end = o as i32;
                continue;
            }
            if s.is_some() && (self.run >= K_MIN_RUN || self.begun(look, cur_idx, o, n)) {
                self.pend = Some((cur_idx, o, self.run.max(K_MIN_RUN)));
            }
            self.cur = None;
            self.run = 0;
        }
    }

    fn resync(&mut self, look: &PromptLookup) -> bool {
        let Some((s0, o0, pend_run)) = self.pend else {
            return false;
        };
        let out = look.tokens();
        let n = out.len();
        for d in 1..=(2 * K_MAX_SPAN) {
            let lb_lo = d.saturating_sub(K_MAX_SPAN);
            let lb_hi = d.min(K_MAX_SPAN);
            for lb in lb_lo..=lb_hi {
                let la = d - lb;
                let o1 = o0 + lb;
                let s1 = s0 + la as i32;
                if o1 + K_RESYNC > n {
                    continue;
                }
                if (0..K_RESYNC).any(|r| look.at(s1 + r as i32) != Some(out[o1 + r])) {
                    continue;
                }
                let mut a_buf = [0u32; K_MAX_SPAN];
                let mut valid = true;
                for q in 0..la {
                    match look.at(s0 + q as i32) {
                        Some(tok) => a_buf[q] = tok,
                        None => {
                            valid = false;
                            break;
                        }
                    }
                }
                if !valid {
                    continue;
                }
                let b_slice = &out[o0..o0 + lb];
                let near = self.edit_end >= 0 && (o0 as i32 - self.edit_end) < K_MIN_RUN as i32;
                let known = if la > 0 {
                    self.learn(&a_buf[..la], b_slice, !near)
                } else if s0 >= 1
                    && o0 >= 1
                    && lb < K_MAX_SPAN
                    && look.at(s0 - 1) == Some(out[o0 - 1])
                {
                    let a1 = [out[o0 - 1]];
                    let mut b1 = [0u32; K_MAX_SPAN];
                    b1[0] = a1[0];
                    b1[1..1 + lb].copy_from_slice(b_slice);
                    self.learn(&a1, &b1[..1 + lb], !near)
                } else {
                    false
                };
                self.pend = None;
                self.cur = Some(s1 + K_RESYNC as i32);
                self.run = if near && !known {
                    K_RESYNC
                } else {
                    pend_run + K_RESYNC
                };
                self.edit_end = o1 as i32;
                self.follow(look, o1 + K_RESYNC, n);
                return true;
            }
        }
        if n - o0 >= K_MAX_SPAN + K_RESYNC {
            self.pend = None;
        }
        false
    }

    /// Enhance a plain lookup match with cursor-following past the last edit
    /// and learnt replacements.
    pub fn propose(&mut self, look: &mut PromptLookup, m: LookupMatch, max: usize) -> LookupMatch {
        self.napps = 0;
        self.plan_fresh = true;
        self.plan_follow = false;
        self.plan_resolves = false;
        self.plan_identity = true;
        self.plan_has_src = m.length > 0 && !m.built;
        self.plan_start = m.start;
        self.plan_credit = m.length;
        self.plan_end = -1;
        self.plan_continues = self.plan_has_src && self.cur == Some(m.start);

        if (self.nreps == 0 && self.edit_end < 0) || max == 0 {
            return m;
        }
        let out = look.tokens();
        let n = out.len();

        let mut follow_src = self.cur.is_some()
            && self.edit_end >= 0
            && (n as i32 - self.edit_end) < K_MAX_MATCH as i32
            && self.run.min(K_MAX_MATCH) >= m.length
            && !self.plan_continues;
        let mut bk = if follow_src {
            self.cur
        } else if self.plan_has_src {
            Some(m.start)
        } else {
            None
        };
        let mut credit = if follow_src {
            self.run.min(K_MAX_MATCH)
        } else {
            m.length
        };

        let mut plain = m;
        if self.plan_continues
            && self.edit_end >= 0
            && (n as i32 - self.edit_end) < K_MAX_MATCH as i32
        {
            plain.length = m.length.max(self.run.min(K_MAX_MATCH));
        }
        self.plan_credit = plain.length;

        let mut pre_rep: Option<(usize, usize, i32, bool)> = None;
        if self.cur.is_none()
            && let Some((pend_s, pend_o, pend_run)) = self.pend
            && pend_run.min(K_MAX_MATCH) >= m.length
            && n > pend_o
        {
            let w = n - pend_o;
            for r in 0..self.nreps {
                let rp = &self.reps[r];
                if rp.nb <= w {
                    continue;
                }
                if (0..rp.na).all(|q| look.at(pend_s + q as i32) == Some(rp.a[q]))
                    && (0..w).all(|q| out[pend_o + q] == rp.b[q])
                {
                    pre_rep = Some((r, w, pend_s, true));
                    bk = Some(pend_s + rp.na as i32);
                    credit = pend_run.min(K_MAX_MATCH);
                    follow_src = true;
                    break;
                }
            }
        }
        let Some(bs) = bk else {
            return plain;
        };
        if pre_rep.is_none()
            && bs >= 1
            && n >= 1
            && let Some(before) = look.at(bs - 1)
            && out[n - 1] == before
        {
            for r in 0..self.nreps {
                let rp = &self.reps[r];
                if rp.hits > 0 && rp.na == 1 && rp.nb >= 2 && rp.a[0] == before && rp.b[0] == before
                {
                    pre_rep = Some((r, 1, bs - 1, false));
                    break;
                }
            }
        }
        if self.nreps == 0 && !follow_src {
            return plain;
        }

        self.plan_tok.clear();
        self.plan_after.clear();
        self.plan_refuse.clear();
        self.plan_at.clear();
        self.plan_ends.clear();
        self.plan_q.clear();
        self.plan_pre = 0;

        let mut refuse_next = -2i32;
        if let Some((r, from, at_idx, pre_b)) = pre_rep {
            let rp = self.reps[r];
            if rp.nb - from <= max {
                self.apps[self.napps] = App {
                    rep: r,
                    at: 0,
                    len: rp.nb - from,
                };
                self.napps += 1;
                let mut p = 0usize;
                while p < rp.na && p < rp.nb && rp.a[p] == rp.b[p] {
                    p += 1;
                }
                for q in from..rp.nb {
                    let after = if q + 1 == rp.nb {
                        at_idx + rp.na as i32
                    } else if q < p {
                        at_idx + q as i32 + 1
                    } else {
                        K_INSIDE
                    };
                    let refuse = if q <= p { at_idx + q as i32 } else { -1 };
                    self.plan_tok.push(rp.b[q]);
                    self.plan_after.push(after);
                    self.plan_refuse.push(refuse);
                    self.plan_ends.push(q + 1 == rp.nb);
                    self.plan_at.push(at_idx);
                    self.plan_q.push(q as u8);
                }
                if p == rp.nb {
                    refuse_next = at_idx + rp.nb as i32;
                }
                self.plan_resolves = pre_b;
                self.plan_pre = if pre_b { self.plan_tok.len() } else { 0 };
            }
        }

        let mut i = bs;
        while self.plan_tok.len() < max {
            let Some(t) = look.at(i) else {
                break;
            };
            let mut best: Option<usize> = None;
            for r in 0..self.nreps {
                let rp = &self.reps[r];
                if rp.na == 0 || rp.a[0] != t || !Self::carry(rp) {
                    continue;
                }
                if best.is_some_and(|b| rp.na <= self.reps[b].na) {
                    continue;
                }
                if (1..rp.na).all(|q| look.at(i + q as i32) == Some(rp.a[q])) {
                    best = Some(r);
                }
            }
            if let Some(r) = best {
                let rp = self.reps[r];
                if self.plan_tok.len() + rp.nb > max || self.napps == K_MAX_APPS {
                    break;
                }
                self.apps[self.napps] = App {
                    rep: r,
                    at: self.plan_tok.len(),
                    len: rp.nb,
                };
                self.napps += 1;
                let mut p = 0usize;
                while p < rp.na && p < rp.nb && rp.a[p] == rp.b[p] {
                    p += 1;
                }
                for q in 0..rp.nb {
                    let after = if q + 1 == rp.nb {
                        i + rp.na as i32
                    } else if q < p {
                        i + q as i32 + 1
                    } else {
                        K_INSIDE
                    };
                    let refuse = if q <= p { i + q as i32 } else { -1 };
                    self.plan_tok.push(rp.b[q]);
                    self.plan_after.push(after);
                    self.plan_refuse.push(refuse);
                    self.plan_ends.push(q + 1 == rp.nb);
                    self.plan_at.push(i);
                    self.plan_q.push(q as u8);
                }
                refuse_next = if p == rp.nb { i + rp.nb as i32 } else { -2 };
                i += rp.na as i32;
                continue;
            }
            let refuse = if refuse_next != -2 { refuse_next } else { i };
            self.plan_tok.push(t);
            self.plan_after.push(i + 1);
            self.plan_refuse.push(refuse);
            self.plan_ends.push(false);
            self.plan_at.push(-1);
            self.plan_q.push(0);
            refuse_next = -2;
            i += 1;
        }

        if (self.napps == 0 && !follow_src) || self.plan_tok.is_empty() {
            self.napps = 0;
            self.plan_resolves = false;
            return plain;
        }
        look.built_mut().clear();
        look.built_mut().extend_from_slice(&self.plan_tok);
        let mut r = plain;
        r.built = true;
        r.start = 0;
        r.avail = self.plan_tok.len();
        if follow_src {
            r.length = credit;
        }
        self.plan_identity = false;
        self.plan_follow = follow_src;
        self.plan_has_src = true;
        self.plan_start = bs;
        self.plan_credit = r.length;
        self.plan_end = i;
        self.plan_continues = self.cur == Some(bs);
        r
    }

    /// Observe round outcome after the `emitted` committed tokens have already been pushed to `look`.
    pub fn observe(
        &mut self,
        look: &PromptLookup,
        drafted: bool,
        offered: usize,
        kept: usize,
        rejected: bool,
        emitted: usize,
    ) {
        let n = look.tokens().len();
        let first = n.saturating_sub(emitted);
        self.clock = self.clock.wrapping_add(1);

        if drafted && self.napps > 0 {
            let mut drop = [false; K_MAX_REPS];
            for a in 0..self.napps {
                let ap = self.apps[a];
                let span = ap.len.max(1);
                if ap.at >= offered || ap.rep >= self.nreps {
                    continue;
                }
                let rp = &mut self.reps[ap.rep];
                if kept >= ap.at + span {
                    rp.hits = (rp.hits + 1).min(K_COUNT_MAX);
                    rp.used = self.clock;
                    self.hits += 1;
                } else if kept >= ap.at && rejected {
                    rp.misses = (rp.misses + 1).min(K_COUNT_MAX);
                    self.misses += 1;
                    if rp.misses > rp.hits {
                        drop[ap.rep] = true;
                    }
                }
            }
            for r in (0..self.nreps).rev() {
                if drop[r] {
                    self.drop_rep(r);
                }
            }
        }

        let resynced = self.pend.is_some() && self.resync(look);
        if !resynced {
            if drafted && offered > 0 && self.plan_fresh && self.plan_has_src {
                self.cur = Some(self.plan_start);
                if !self.plan_continues {
                    self.run = self.plan_credit;
                }
                let out = look.tokens();
                let total = if self.plan_identity {
                    offered
                } else {
                    self.plan_tok.len()
                };
                let mut o = first;
                let mut j = 0usize;
                while o < n
                    && (j < kept
                        || (!self.plan_identity
                            && j < total
                            && out[o] == self.plan_tok[j]))
                {
                    if self.plan_identity {
                        self.cur = Some(self.plan_start + j as i32 + 1);
                    } else {
                        if self.plan_after[j] != K_INSIDE {
                            self.cur = Some(self.plan_after[j]);
                        }
                        if self.plan_ends[j] {
                            self.edit_end = (o + 1) as i32;
                            if self.plan_resolves {
                                self.pend = None;
                                self.plan_resolves = false;
                            }
                        }
                    }
                    j += 1;
                    o += 1;
                    self.run += 1;
                }
                if o >= n && j > 0 && !self.plan_identity && self.plan_after[j - 1] == K_INSIDE {
                    if j - 1 >= self.plan_pre {
                        self.pend = Some((
                            self.plan_at[j - 1],
                            o - 1 - self.plan_q[j - 1] as usize,
                            self.run,
                        ));
                    }
                    self.cur = None;
                } else if o < n {
                    if self.plan_identity {
                        self.cur = Some(self.plan_start + j as i32);
                    } else if j >= total {
                        self.cur = Some(self.plan_end);
                    } else if self.plan_refuse[j] >= 0 {
                        self.cur = Some(self.plan_refuse[j]);
                    } else {
                        self.cur = None;
                    }
                    self.follow(look, o, n);
                }
            } else if self.cur.is_some() {
                self.follow(look, first, n);
            } else if self.plan_fresh && self.plan_has_src && self.plan_identity {
                self.cur = Some(self.plan_start);
                self.run = self.plan_credit;
                self.follow(look, first, n);
            }
        }

        for _ in 0..8 {
            if self.cur.is_some() || self.pend.is_none() || !self.resync(look) {
                break;
            }
        }
        self.plan_fresh = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_lookup_hash_chain_finds_longest_suffix() {
        let mut look = PromptLookup::new();
        // Earlier short match [1, 2, 3] -> 99, later longer match [10, 1, 2, 3] -> 42, 43.
        look.push(&[1, 2, 3, 99, 50, 10, 1, 2, 3, 42, 43, 77, 10, 1, 2, 3]);
        let m = look.find();
        assert_eq!(m.length, 4);
        assert_eq!(look.proposal_tokens(&m, 2), vec![42, 43]);

        // Also test find_with_anchor when anchor is not pushed yet.
        let mut look2 = PromptLookup::new();
        look2.push(&[1, 2, 3, 99, 50, 10, 1, 2, 3, 42, 43, 77, 10, 1, 2]);
        let m2 = look2.find_with_anchor(3);
        assert_eq!(m2.length, 4);
        assert_eq!(look2.proposal_tokens(&m2, 2), vec![42, 43]);
    }

    #[test]
    fn edit_copy_learns_rename_and_carries_forward() {
        let mut look = PromptLookup::new();
        let mut ec = EditCopy::new();

        // Source block: 12 prefix tokens + 2-token old name [100, 101] + 6 resync/tail tokens.
        let prefix: Vec<u32> = (1..=12).collect();
        let old_name = [100u32, 101];
        let new_name = [200u32, 201];
        let tail: Vec<u32> = (300..308).collect();
        let mut src = Vec::new();
        src.extend_from_slice(&prefix);
        src.extend_from_slice(&old_name);
        src.extend_from_slice(&tail);
        // Second occurrence of old_name right after tail + separator.
        let mut full = src.clone();
        full.extend_from_slice(&[900, 901, 902, 903]);
        full.extend_from_slice(&old_name);
        full.extend_from_slice(&[400, 401, 402, 403]);
        look.push(&full);

        // Model starts copying prefix.
        look.push(&prefix);
        let m = look.find();
        let _ = ec.propose(&mut look, m, 8);
        ec.observe(&look, false, 0, 0, false, 0);

        // Model writes renamed identifier + 4 resync tokens matching tail[0..4].
        let mut emitted = Vec::new();
        emitted.extend_from_slice(&new_name);
        emitted.extend_from_slice(&tail[..4]);
        look.push(&emitted);
        ec.observe(&look, false, 0, 0, false, emitted.len());
        assert_eq!(ec.replacements(), 1);
        assert_eq!(ec.learnt(), 1);

        // Continue copying tail[4..8] + separator [900..904].
        let mut cont = Vec::new();
        cont.extend_from_slice(&tail[4..]);
        cont.extend_from_slice(&[900, 901, 902, 903]);
        look.push(&cont);
        ec.observe(&look, false, 0, 0, false, cont.len());
        let m2 = look.find();
        let prop = ec.propose(&mut look, m2, 8);
        let draft = look.proposal_tokens(&prop, 6);
        // Expect the rename [200, 201] carried inside the draft before [400, 401, 402, 403].
        assert!(prop.built);
        assert_eq!(draft, vec![200, 201, 400, 401, 402, 403]);
    }

    #[test]
    fn edit_copy_gates_one_off_insertion_until_second_occurrence() {
        let mut look = PromptLookup::new();
        let mut ec = EditCopy::new();

        let prefix: Vec<u32> = (1..=12).collect();
        let anchor = 50u32;
        let inserted = 60u32;
        let tail: Vec<u32> = (70..76).collect();
        let mut src = Vec::new();
        src.extend_from_slice(&prefix);
        src.push(anchor);
        src.extend_from_slice(&tail);
        src.extend_from_slice(&[80, 81, 82, 83, anchor, 90, 91, 92, 93]);
        look.push(&src);

        // Copy prefix + anchor.
        let mut start = prefix.clone();
        start.push(anchor);
        look.push(&start);
        let m = look.find();
        let _ = ec.propose(&mut look, m, 8);
        ec.observe(&look, false, 0, 0, false, 0);

        // First insertion: anchor already written, model inserts `60` then resyncs on tail[0..4].
        let mut em = vec![inserted];
        em.extend_from_slice(&tail[..4]);
        look.push(&em);
        ec.observe(&look, false, 0, 0, false, em.len());
        assert_eq!(ec.replacements(), 1);

        // Before second occurrence (hits == 0), insertion must NOT be carried on next anchor.
        look.push(&[74, 75, 80, 81, 82, 83, anchor]);
        ec.observe(&look, false, 0, 0, false, 7);
        let m2 = look.find();
        let p2 = ec.propose(&mut look, m2, 4);
        assert_eq!(look.proposal_tokens(&p2, 4), vec![90, 91, 92, 93]);

        // Second identical insertion confirms it (hits > 0).
        let mut em2 = vec![inserted];
        em2.extend_from_slice(&tail[..4]);
        let _ = ec.learn(&[anchor], &[anchor, inserted], true);
        assert_eq!(ec.reps[0].hits, 1);
        assert!(EditCopy::carry(&ec.reps[0]));
        let _ = em2;
    }

    #[test]
    fn edit_copy_drops_replacement_after_more_misses_than_hits() {
        let mut look = PromptLookup::new();
        let mut ec = EditCopy::new();

        let prefix: Vec<u32> = (1..=12).collect();
        let mut src = prefix.clone();
        src.extend_from_slice(&[100, 101, 300, 301, 302, 303, 900, 901, 902, 903, 100, 101, 400, 401]);
        look.push(&src);

        look.push(&prefix);
        let m = look.find();
        let _ = ec.propose(&mut look, m, 8);
        ec.observe(&look, false, 0, 0, false, 0);

        let em = [200u32, 201, 300, 301, 302, 303];
        look.push(&em);
        ec.observe(&look, false, 0, 0, false, em.len());
        assert_eq!(ec.replacements(), 1);

        // Propose the rename at the second [100, 101], then reject it on the first token (kept=0).
        look.push(&[900, 901, 902, 903]);
        ec.observe(&look, false, 0, 0, false, 4);
        let m2 = look.find();
        let p2 = ec.propose(&mut look, m2, 4);
        assert!(p2.built);
        look.push(&[100]); // model kept the original token instead of 200
        ec.observe(&look, true, 4, 0, true, 1);
        assert_eq!(ec.misses(), 1);
        assert_eq!(ec.replacements(), 0);
    }

    #[test]
    fn edit_copy_lru_eviction_at_max_reps() {
        let mut ec = EditCopy::new();
        for i in 0..K_MAX_REPS {
            ec.clock = (i + 1) as u32;
            assert!(!ec.learn(&[1000 + i as u32], &[2000 + i as u32], true));
        }
        assert_eq!(ec.replacements(), K_MAX_REPS);
        // Touch slot 0 so slot 1 becomes LRU.
        ec.clock = 100;
        assert!(ec.learn(&[1000], &[2000], true));
        // Insert one more replacement; slot 1 (1001 -> 2001) should be evicted.
        ec.clock = 101;
        assert!(!ec.learn(&[9999], &[8888], true));
        assert_eq!(ec.replacements(), K_MAX_REPS);
        assert!((0..ec.replacements()).any(|i| ec.reps[i].a[0] == 1000));
        assert!((0..ec.replacements()).any(|i| ec.reps[i].a[0] == 9999));
        assert!(!(0..ec.replacements()).any(|i| ec.reps[i].a[0] == 1001));
    }
}
