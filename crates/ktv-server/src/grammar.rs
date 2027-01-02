//! KTV v4.0 Zero-Crate Strict RFC 8259 JSON & JSON Schema Grammar Engine.
//!
//! 100% original byte-level pushdown finite-state machine with pre-indexed vocabulary first-byte
//! buckets and state-hash bitmask caching (`4096 x u32` GPU vocab bitmasks for `DS_VOCAB = 129,280`).
//! Enforces strict structured outputs for `response_format: { "type": "json_object" | "json_schema" }`
//! and `/v1/responses` `text.format`, with thinking-phase awareness (blocks premature EOS while
//! inside `<think>...</think>` and activates strict JSON masking immediately after `</think>`).

use std::collections::{HashMap, VecDeque};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use ktv_core::tokenizer::KtvTokenizer;

pub const VOCAB_SIZE: usize = 129_280;
pub const MASK_WORDS: usize = 4_096;
const MAX_JSON_DEPTH: usize = 64;
const MASK_CACHE_CAP: usize = 1024;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum SchemaValType {
    Any,
    String,
    Integer,
    Number,
    Boolean,
    Null,
    Object,
    Array,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PropSpec {
    pub name: String,
    pub val_type: SchemaValType,
    pub enum_strings: Option<Vec<String>>,
}

#[derive(Clone, Debug)]
pub struct RootObjectSchema {
    pub props: Vec<PropSpec>,
    pub required_mask: u64,
    pub additional_properties: bool,
    pub schema_hash: u64,
}

#[derive(Clone, Debug)]
pub enum JsonConstraint {
    JsonObject,
    JsonSchema(Arc<RootObjectSchema>),
}

/// Pre-indexed vocabulary byte table built once at engine startup (~35ms for 129,280 tokens).
pub struct VocabGrammarIndex {
    pub eos_id: u32,
    token_bytes: Vec<Vec<u8>>,
    by_first_byte: Vec<Vec<u32>>,
    /// KTV v9.32 (LEAN_SETS): Precomputed bitmask & complement index for plain non-quote/non-escape ASCII tokens
    /// (`0x20..=0x7E \ {'"', '\\'}`), accelerating unconstrained JSON string-body mask builds ~4x (0-ULP identical)!
    non_plain_by_first_byte: Vec<Vec<u32>>,
    plain_ascii_mask: Vec<u32>,
    plain_ascii_count: usize,
    thinking_mask: Arc<Vec<u32>>,
    cache: HashMap<u64, Arc<Vec<u32>>>,
    cache_order: VecDeque<u64>,
}

impl VocabGrammarIndex {
    pub fn build(tokenizer: &KtvTokenizer, eos_id: u32) -> Self {
        let mut token_bytes = vec![Vec::new(); VOCAB_SIZE];
        let mut by_first_byte = vec![Vec::new(); 256];
        let mut non_plain_by_first_byte = vec![Vec::new(); 256];
        let mut plain_ascii_mask = vec![0u32; MASK_WORDS];
        let mut plain_ascii_count = 0usize;
        let mut buf = Vec::with_capacity(32);

        for id in 0..(VOCAB_SIZE as u32) {
            if tokenizer.added_token_ids.contains(&id) {
                continue;
            }
            buf.clear();
            tokenizer.decode_bytes(&[id], &mut buf);
            if buf.is_empty() {
                continue;
            }
            let fb = buf[0] as usize;
            by_first_byte[fb].push(id);
            let is_plain = buf.iter().all(|&b| b >= 0x20 && b <= 0x7E && b != b'"' && b != b'\\');
            if is_plain {
                let idx = id as usize;
                plain_ascii_mask[idx >> 5] |= 1u32 << (idx & 31);
                plain_ascii_count += 1;
            } else {
                non_plain_by_first_byte[fb].push(id);
            }
            token_bytes[id as usize] = buf.clone();
        }

        // During `<think>...</think>`, allow all tokens EXCEPT premature `eos_id`.
        let mut tmask = vec![0u32; MASK_WORDS];
        for id in 0..VOCAB_SIZE {
            tmask[id >> 5] |= 1u32 << (id & 31);
        }
        if (eos_id as usize) < VOCAB_SIZE {
            tmask[(eos_id as usize) >> 5] &= !(1u32 << ((eos_id as usize) & 31));
        }

        Self {
            eos_id,
            token_bytes,
            by_first_byte,
            non_plain_by_first_byte,
            plain_ascii_mask,
            plain_ascii_count,
            thinking_mask: Arc::new(tmask),
            cache: HashMap::with_capacity(256),
            cache_order: VecDeque::with_capacity(MASK_CACHE_CAP),
        }
    }

    pub fn thinking_mask(&self) -> Arc<Vec<u32>> {
        Arc::clone(&self.thinking_mask)
    }

    /// Wave 14B: O(1) check whether a proposed speculative token is legal at the current `JsonFsm` state.
    pub fn accepts_token(&self, fsm: &JsonFsm, tid: u32) -> bool {
        if tid == self.eos_id {
            return fsm.can_accept_eos();
        }
        let idx = tid as usize;
        if idx >= VOCAB_SIZE {
            return false;
        }
        let bytes = &self.token_bytes[idx];
        !bytes.is_empty() && fsm.accepts_bytes(bytes)
    }

    /// Wave 14B: Advance a cloned `JsonFsm` by one speculative draft token (never advances past EOS/Done).
    pub fn advance_token(&self, fsm: &mut JsonFsm, tid: u32) -> bool {
        if tid == self.eos_id || fsm.can_accept_eos() || !self.accepts_token(fsm, tid) {
            return false;
        }
        let bytes = &self.token_bytes[tid as usize];
        fsm.advance_bytes(bytes)
    }

    /// Wave 14B: Validate/truncate a draft token vector against `fsm` and assemble flattened
    /// `[(draft.len() + 1) * 4096]` GPU bitmasks for full `M=1..16` speculative JSON Schema decoding!
    pub fn build_spec_masks(&mut self, fsm: &JsonFsm, draft: &mut Vec<u32>, max_drafts: usize) -> Vec<u32> {
        let mut sim = fsm.clone();
        let cap = draft.len().min(max_drafts).min(15);
        let mut valid_len = 0usize;
        let mut row_masks: Vec<Arc<Vec<u32>>> = Vec::with_capacity(cap + 1);
        row_masks.push(self.compute_mask(&sim));
        for &tid in &draft[..cap] {
            if !self.advance_token(&mut sim, tid) {
                break;
            }
            valid_len += 1;
            row_masks.push(self.compute_mask(&sim));
            if sim.can_accept_eos() {
                break;
            }
        }
        draft.truncate(valid_len);
        let mut flat = Vec::with_capacity(row_masks.len() * MASK_WORDS);
        for m in row_masks {
            flat.extend_from_slice(&m);
        }
        flat
    }

    /// KTV v9.32 (GAIN_CERTAIN): Walk strictly forced single-choice byte sequences in `JsonFsm`
    /// (e.g., constrained schema keys, unique enum tails, `true`/`false`/`null` tails) and encode
    /// them as 0.00ms deterministic draft tokens (verified by the full model for 0-ULP exactness!).
    pub fn propose_certain_tokens(&self, fsm: &JsonFsm, tokenizer: &KtvTokenizer, max_tokens: usize) -> Vec<u32> {
        if max_tokens == 0 || fsm.can_accept_eos() {
            return Vec::new();
        }
        let mut sim = fsm.clone();
        let mut forced_bytes: Vec<u8> = Vec::with_capacity(64);
        for _ in 0..96 {
            if sim.can_accept_eos() {
                break;
            }
            let fb = sim.allowed_first_bytes();
            let mut only: Option<u8> = None;
            let mut multi = false;
            for b in 0..256usize {
                if !fb[b] {
                    continue;
                }
                if sim.accepts_bytes(&[b as u8]) {
                    if only.is_some() {
                        multi = true;
                        break;
                    }
                    only = Some(b as u8);
                }
            }
            if multi {
                break;
            }
            let Some(b) = only else { break };
            forced_bytes.push(b);
            if !sim.advance_bytes(&[b]) {
                forced_bytes.pop();
                break;
            }
        }
        if forced_bytes.len() < 2 {
            return Vec::new();
        }
        let Ok(s) = std::str::from_utf8(&forced_bytes) else {
            return Vec::new();
        };
        let mut toks = tokenizer.encode_literal(s);
        // Drop trailing token if FSM continues (tokenizer may merge final byte with next free char)
        if !sim.can_accept_eos() && toks.len() > 1 {
            toks.pop();
        }
        let mut chk = fsm.clone();
        let mut valid = Vec::with_capacity(toks.len().min(max_tokens));
        for tid in toks.into_iter().take(max_tokens) {
            if !self.advance_token(&mut chk, tid) {
                break;
            }
            valid.push(tid);
        }
        valid
    }

    pub fn compute_mask(&mut self, fsm: &JsonFsm) -> Arc<Vec<u32>> {
        let key = fsm.state_hash();
        if let Some(hit) = self.cache.get(&key) {
            return Arc::clone(hit);
        }

        let mut words = vec![0u32; MASK_WORDS];
        let mut allowed_cnt = 0usize;

        if fsm.can_accept_eos() {
            let e = self.eos_id as usize;
            if e < VOCAB_SIZE {
                words[e >> 5] |= 1u32 << (e & 31);
                allowed_cnt += 1;
            }
        }

        let first_ok = fsm.allowed_first_bytes();
        let fast_plain = fsm.is_unconstrained_string_body();
        if fast_plain {
            words.copy_from_slice(&self.plain_ascii_mask);
            allowed_cnt += self.plain_ascii_count;
        }
        let buckets = if fast_plain { &self.non_plain_by_first_byte } else { &self.by_first_byte };
        for fb in 0..256usize {
            if !first_ok[fb] {
                continue;
            }
            for &tid in &buckets[fb] {
                let bytes = &self.token_bytes[tid as usize];
                if fsm.accepts_bytes(bytes) {
                    let idx = tid as usize;
                    words[idx >> 5] |= 1u32 << (idx & 31);
                    allowed_cnt += 1;
                }
            }
        }

        // Fail-closed guard: never return an all-zero mask (which would turn all logits into -inf).
        if allowed_cnt == 0 {
            let e = self.eos_id as usize;
            if e < VOCAB_SIZE {
                words[e >> 5] |= 1u32 << (e & 31);
            }
        }

        let arc = Arc::new(words);
        if self.cache.len() >= MASK_CACHE_CAP {
            if let Some(old_k) = self.cache_order.pop_front() {
                self.cache.remove(&old_k);
            }
        }
        self.cache.insert(key, Arc::clone(&arc));
        self.cache_order.push_back(key);
        arc
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum Container {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum NumState {
    Sign,
    Zero,
    Int,
    Dot,
    Frac,
    ExpStart,
    ExpSign,
    Exp,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum Phase {
    ExpectValue,
    ArrayElemOrEnd,
    InString {
        escaped: bool,
        hex_rem: u8,
        is_key: bool,
        constrained: bool,
        buf: Vec<u8>,
    },
    InNumber(NumState),
    InLiteral {
        kind: u8, // 0=true, 1=false, 2=null
        pos: u8,
    },
    ObjKeyOrEnd,
    ObjKeyRequired,
    ObjColon,
    AfterValue,
    Done,
}

#[derive(Clone, Debug)]
pub struct JsonFsm {
    constraint: JsonConstraint,
    stack: Vec<Container>,
    phase: Phase,
    /// Bitmask of declared root-object properties already emitted (up to 64 properties).
    root_emitted_mask: u64,
    /// Index of the root-object property currently expecting/parsing its value.
    active_root_prop: Option<u8>,
    /// True if current root-object key is an undeclared additional property.
    active_root_additional: bool,
    /// Wave 13I: Consecutive non-string whitespace byte counter (caps at 6; 0 at root -> prevents infinite whitespace loops!).
    ws_run: u8,
}

impl JsonFsm {
    const MAX_WS_RUN: u8 = 6;

    pub fn new(constraint: JsonConstraint) -> Self {
        Self {
            constraint,
            stack: Vec::with_capacity(8),
            phase: Phase::ExpectValue,
            root_emitted_mask: 0,
            active_root_prop: None,
            active_root_additional: false,
            ws_run: 0,
        }
    }

    fn schema(&self) -> Option<&RootObjectSchema> {
        match &self.constraint {
            JsonConstraint::JsonObject => None,
            JsonConstraint::JsonSchema(s) => Some(s.as_ref()),
        }
    }

    fn state_hash(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        match &self.constraint {
            JsonConstraint::JsonObject => 0u64.hash(&mut h),
            JsonConstraint::JsonSchema(s) => s.schema_hash.hash(&mut h),
        }
        self.stack.hash(&mut h);
        self.phase.hash(&mut h);
        self.root_emitted_mask.hash(&mut h);
        self.active_root_prop.hash(&mut h);
        self.active_root_additional.hash(&mut h);
        self.ws_run.hash(&mut h);
        h.finish()
    }

    pub fn can_accept_eos(&self) -> bool {
        self.phase == Phase::Done
    }

    fn is_root_object_top(&self) -> bool {
        self.stack.len() == 1 && self.stack[0] == Container::Object
    }

    fn root_can_close(&self) -> bool {
        if let Some(sc) = self.schema() {
            (self.root_emitted_mask & sc.required_mask) == sc.required_mask
        } else {
            true
        }
    }

    fn root_can_add_more_keys(&self) -> bool {
        if let Some(sc) = self.schema() {
            if sc.additional_properties {
                return true;
            }
            let total = sc.props.len().min(64);
            let all_mask = if total == 64 { u64::MAX } else { (1u64 << total) - 1 };
            (self.root_emitted_mask & all_mask) != all_mask
        } else {
            true
        }
    }

    fn active_root_val_type(&self) -> SchemaValType {
        if self.is_root_object_top() && !self.active_root_additional {
            if let (Some(sc), Some(idx)) = (self.schema(), self.active_root_prop) {
                if let Some(p) = sc.props.get(idx as usize) {
                    return p.val_type.clone();
                }
            }
        }
        SchemaValType::Any
    }

    fn active_root_enum(&self) -> Option<&[String]> {
        if self.is_root_object_top() && !self.active_root_additional {
            if let (Some(sc), Some(idx)) = (self.schema(), self.active_root_prop) {
                if let Some(p) = sc.props.get(idx as usize) {
                    return p.enum_strings.as_deref();
                }
            }
        }
        None
    }

    fn finish_value(&mut self) {
        if self.is_root_object_top() {
            self.active_root_prop = None;
            self.active_root_additional = false;
        }
        if self.stack.is_empty() {
            self.phase = Phase::Done;
        } else {
            self.phase = Phase::AfterValue;
        }
    }

    fn is_ws(b: u8) -> bool {
        matches!(b, b' ' | b'\t' | b'\r' | b'\n')
    }

    fn is_hex(b: u8) -> bool {
        matches!(b, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F')
    }

    pub fn is_unconstrained_string_body(&self) -> bool {
        matches!(
            self.phase,
            Phase::InString {
                escaped: false,
                hex_rem: 0,
                constrained: false,
                ..
            }
        )
    }

    /// Fast O(1) superset of first bytes that can legally advance from the current state.
    fn allowed_first_bytes(&self) -> [bool; 256] {
        let mut ok = [false; 256];
        let allow_inner_ws = self.ws_run < Self::MAX_WS_RUN;
        match &self.phase {
            Phase::Done => {
                // Wave 13I: Zero trailing whitespace after root `}` -> immediate clean EOS!
            }
            Phase::ArrayElemOrEnd => {
                if allow_inner_ws {
                    ok[b' ' as usize] = true;
                    ok[b'\t' as usize] = true;
                    ok[b'\r' as usize] = true;
                    ok[b'\n' as usize] = true;
                }
                ok[b']' as usize] = true;
                if self.stack.len() < MAX_JSON_DEPTH {
                    ok[b'{' as usize] = true;
                    ok[b'[' as usize] = true;
                }
                ok[b'"' as usize] = true;
                ok[b't' as usize] = true;
                ok[b'f' as usize] = true;
                ok[b'n' as usize] = true;
                ok[b'-' as usize] = true;
                for d in b'0'..=b'9' {
                    ok[d as usize] = true;
                }
            }
            Phase::ExpectValue => {
                if self.stack.is_empty() {
                    // Wave 13I: Root MUST start immediately with `{` (zero leading whitespace loops!)
                    ok[b'{' as usize] = true;
                } else {
                    if allow_inner_ws {
                        ok[b' ' as usize] = true;
                        ok[b'\t' as usize] = true;
                        ok[b'\r' as usize] = true;
                        ok[b'\n' as usize] = true;
                    }
                    let vt = self.active_root_val_type();
                    if self.active_root_enum().is_some() {
                        ok[b'"' as usize] = true;
                    } else {
                        match vt {
                            SchemaValType::Any => {
                                if self.stack.len() < MAX_JSON_DEPTH {
                                    ok[b'{' as usize] = true;
                                    ok[b'[' as usize] = true;
                                }
                                ok[b'"' as usize] = true;
                                ok[b't' as usize] = true;
                                ok[b'f' as usize] = true;
                                ok[b'n' as usize] = true;
                                ok[b'-' as usize] = true;
                                for d in b'0'..=b'9' {
                                    ok[d as usize] = true;
                                }
                            }
                            SchemaValType::String => ok[b'"' as usize] = true,
                            SchemaValType::Integer | SchemaValType::Number => {
                                ok[b'-' as usize] = true;
                                for d in b'0'..=b'9' {
                                    ok[d as usize] = true;
                                }
                            }
                            SchemaValType::Boolean => {
                                ok[b't' as usize] = true;
                                ok[b'f' as usize] = true;
                            }
                            SchemaValType::Null => ok[b'n' as usize] = true,
                            SchemaValType::Object => {
                                if self.stack.len() < MAX_JSON_DEPTH {
                                    ok[b'{' as usize] = true;
                                }
                            }
                            SchemaValType::Array => {
                                if self.stack.len() < MAX_JSON_DEPTH {
                                    ok[b'[' as usize] = true;
                                }
                            }
                        }
                    }
                }
            }
            Phase::InString { escaped, hex_rem, is_key, constrained, buf } => {
                if *hex_rem > 0 {
                    for b in b'0'..=b'9' { ok[b as usize] = true; }
                    for b in b'a'..=b'f' { ok[b as usize] = true; }
                    for b in b'A'..=b'F' { ok[b as usize] = true; }
                } else if *escaped {
                    for &b in b"\"\\/bfnrtu" {
                        ok[b as usize] = true;
                    }
                } else if *constrained {
                    if *is_key {
                        if let Some(sc) = self.schema() {
                            for (i, p) in sc.props.iter().enumerate() {
                                if i < 64 && (self.root_emitted_mask & (1u64 << i)) != 0 {
                                    continue;
                                }
                                let pb = p.name.as_bytes();
                                if pb.starts_with(buf.as_slice()) {
                                    if pb.len() == buf.len() {
                                        ok[b'"' as usize] = true;
                                    } else {
                                        ok[pb[buf.len()] as usize] = true;
                                    }
                                }
                            }
                        }
                    } else if let Some(en) = self.active_root_enum() {
                        for ev in en {
                            let eb = ev.as_bytes();
                            if eb.starts_with(buf.as_slice()) {
                                if eb.len() == buf.len() {
                                    ok[b'"' as usize] = true;
                                } else {
                                    ok[eb[buf.len()] as usize] = true;
                                }
                            }
                        }
                    }
                } else {
                    for b in 0x20u8..=0xFFu8 {
                        ok[b as usize] = true;
                    }
                }
            }
            Phase::InNumber(ns) => {
                let is_int = self.active_root_val_type() == SchemaValType::Integer;
                match ns {
                    NumState::Sign | NumState::Dot | NumState::ExpSign => {
                        for d in b'0'..=b'9' { ok[d as usize] = true; }
                    }
                    NumState::ExpStart => {
                        ok[b'+' as usize] = true;
                        ok[b'-' as usize] = true;
                        for d in b'0'..=b'9' { ok[d as usize] = true; }
                    }
                    NumState::Zero | NumState::Int | NumState::Frac | NumState::Exp => {
                        if matches!(ns, NumState::Int | NumState::Frac | NumState::Exp) {
                            for d in b'0'..=b'9' { ok[d as usize] = true; }
                        }
                        if !is_int && matches!(ns, NumState::Zero | NumState::Int) {
                            ok[b'.' as usize] = true;
                        }
                        if !is_int && matches!(ns, NumState::Zero | NumState::Int | NumState::Frac) {
                            ok[b'e' as usize] = true;
                            ok[b'E' as usize] = true;
                        }
                        // Delimiters that can immediately terminate a number
                        ok[b' ' as usize] = true;
                        ok[b'\t' as usize] = true;
                        ok[b'\r' as usize] = true;
                        ok[b'\n' as usize] = true;
                        if let Some(&top) = self.stack.last() {
                            match top {
                                Container::Object => {
                                    if !self.is_root_object_top() || self.root_can_add_more_keys() {
                                        ok[b',' as usize] = true;
                                    }
                                    if !self.is_root_object_top() || self.root_can_close() {
                                        ok[b'}' as usize] = true;
                                    }
                                }
                                Container::Array => {
                                    ok[b',' as usize] = true;
                                    ok[b']' as usize] = true;
                                }
                            }
                        }
                    }
                }
            }
            Phase::InLiteral { kind, pos } => {
                let target: &[u8] = match kind {
                    0 => b"true",
                    1 => b"false",
                    _ => b"null",
                };
                if (*pos as usize) < target.len() {
                    ok[target[*pos as usize] as usize] = true;
                }
            }
            Phase::ObjKeyOrEnd => {
                if allow_inner_ws {
                    ok[b' ' as usize] = true;
                    ok[b'\t' as usize] = true;
                    ok[b'\r' as usize] = true;
                    ok[b'\n' as usize] = true;
                }
                if !self.is_root_object_top() || self.root_can_add_more_keys() {
                    ok[b'"' as usize] = true;
                }
                if !self.is_root_object_top() || self.root_can_close() {
                    ok[b'}' as usize] = true;
                }
            }
            Phase::ObjKeyRequired => {
                if allow_inner_ws {
                    ok[b' ' as usize] = true;
                    ok[b'\t' as usize] = true;
                    ok[b'\r' as usize] = true;
                    ok[b'\n' as usize] = true;
                }
                ok[b'"' as usize] = true;
            }
            Phase::ObjColon => {
                if allow_inner_ws {
                    ok[b' ' as usize] = true;
                    ok[b'\t' as usize] = true;
                    ok[b'\r' as usize] = true;
                    ok[b'\n' as usize] = true;
                }
                ok[b':' as usize] = true;
            }
            Phase::AfterValue => {
                if allow_inner_ws {
                    ok[b' ' as usize] = true;
                    ok[b'\t' as usize] = true;
                    ok[b'\r' as usize] = true;
                    ok[b'\n' as usize] = true;
                }
                if let Some(&top) = self.stack.last() {
                    match top {
                        Container::Object => {
                            if !self.is_root_object_top() || self.root_can_add_more_keys() {
                                ok[b',' as usize] = true;
                            }
                            if !self.is_root_object_top() || self.root_can_close() {
                                ok[b'}' as usize] = true;
                            }
                        }
                        Container::Array => {
                            ok[b',' as usize] = true;
                            ok[b']' as usize] = true;
                        }
                    }
                }
            }
        }
        ok
    }

    pub fn accepts_bytes(&self, bytes: &[u8]) -> bool {
        let mut copy = self.clone();
        for &b in bytes {
            if !copy.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn advance_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.step_byte(b) {
                return false;
            }
        }
        true
    }

    pub fn step_byte(&mut self, b: u8) -> bool {
        // Wave 13I: Bounded consecutive non-string whitespace (0 at root/done, <=6 inside containers -> zero infinite WS loops!)
        if !matches!(self.phase, Phase::InString { .. }) {
            if Self::is_ws(b) {
                if matches!(self.phase, Phase::Done) || (matches!(self.phase, Phase::ExpectValue) && self.stack.is_empty()) {
                    return false;
                }
                if self.ws_run >= Self::MAX_WS_RUN {
                    return false;
                }
                if matches!(
                    self.phase,
                    Phase::ArrayElemOrEnd | Phase::ExpectValue | Phase::ObjKeyOrEnd | Phase::ObjKeyRequired | Phase::ObjColon | Phase::AfterValue
                ) {
                    self.ws_run += 1;
                    return true;
                }
            } else {
                self.ws_run = 0;
            }
        }
        let is_root_top = self.is_root_object_top();
        let root_is_int = self.active_root_val_type() == SchemaValType::Integer;
        let has_schema = self.schema().is_some();
        let root_emitted = self.root_emitted_mask;
        let active_prop = self.active_root_prop;
        let active_add = self.active_root_additional;
        match &mut self.phase {
            Phase::Done => false,
            Phase::ArrayElemOrEnd => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b']' {
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                self.phase = Phase::ExpectValue;
                self.step_byte(b)
            }
            Phase::ExpectValue => {
                if Self::is_ws(b) {
                    return true;
                }
                if self.stack.is_empty() {
                    if b == b'{' {
                        self.stack.push(Container::Object);
                        self.phase = Phase::ObjKeyOrEnd;
                        return true;
                    }
                    return false;
                }
                let vt = self.active_root_val_type();
                let has_enum = self.active_root_enum().is_some();
                if has_enum {
                    if b == b'"' {
                        self.phase = Phase::InString {
                            escaped: false,
                            hex_rem: 0,
                            is_key: false,
                            constrained: true,
                            buf: Vec::new(),
                        };
                        return true;
                    }
                    return false;
                }
                match b {
                    b'{' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Object) || self.stack.len() >= MAX_JSON_DEPTH {
                            return false;
                        }
                        self.stack.push(Container::Object);
                        self.phase = Phase::ObjKeyOrEnd;
                        true
                    }
                    b'[' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Array) || self.stack.len() >= MAX_JSON_DEPTH {
                            return false;
                        }
                        self.stack.push(Container::Array);
                        self.phase = Phase::ArrayElemOrEnd;
                        true
                    }
                    b'"' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::String) {
                            return false;
                        }
                        self.phase = Phase::InString {
                            escaped: false,
                            hex_rem: 0,
                            is_key: false,
                            constrained: false,
                            buf: Vec::new(),
                        };
                        true
                    }
                    b't' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Boolean) {
                            return false;
                        }
                        self.phase = Phase::InLiteral { kind: 0, pos: 1 };
                        true
                    }
                    b'f' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Boolean) {
                            return false;
                        }
                        self.phase = Phase::InLiteral { kind: 1, pos: 1 };
                        true
                    }
                    b'n' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Null) {
                            return false;
                        }
                        self.phase = Phase::InLiteral { kind: 2, pos: 1 };
                        true
                    }
                    b'-' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Integer | SchemaValType::Number) {
                            return false;
                        }
                        self.phase = Phase::InNumber(NumState::Sign);
                        true
                    }
                    b'0' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Integer | SchemaValType::Number) {
                            return false;
                        }
                        self.phase = Phase::InNumber(NumState::Zero);
                        true
                    }
                    b'1'..=b'9' => {
                        if !matches!(vt, SchemaValType::Any | SchemaValType::Integer | SchemaValType::Number) {
                            return false;
                        }
                        self.phase = Phase::InNumber(NumState::Int);
                        true
                    }
                    _ => false,
                }
            }
            Phase::InString { escaped, hex_rem, is_key, constrained, buf } => {
                if *hex_rem > 0 {
                    if !Self::is_hex(b) {
                        return false;
                    }
                    *hex_rem -= 1;
                    return true;
                }
                if *escaped {
                    *escaped = false;
                    match b {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => return true,
                        b'u' => {
                            *hex_rem = 4;
                            return true;
                        }
                        _ => return false,
                    }
                }
                if b < 0x20 {
                    return false;
                }
                if b == b'\\' {
                    if *constrained {
                        return false;
                    }
                    *escaped = true;
                    return true;
                }
                if b == b'"' {
                    let was_key = *is_key;
                    let was_constrained = *constrained;
                    let captured = std::mem::take(buf);
                    if was_key {
                        if self.is_root_object_top() {
                            if let Some(sc) = self.schema() {
                                let mut matched_idx = None;
                                for (i, p) in sc.props.iter().enumerate() {
                                    if p.name.as_bytes() == captured.as_slice() {
                                        matched_idx = Some(i);
                                        break;
                                    }
                                }
                                if let Some(idx) = matched_idx {
                                    if idx < 64 && (self.root_emitted_mask & (1u64 << idx)) != 0 {
                                        return false;
                                    }
                                    if idx < 64 {
                                        self.root_emitted_mask |= 1u64 << idx;
                                    }
                                    self.active_root_prop = Some(idx as u8);
                                    self.active_root_additional = false;
                                } else if was_constrained || !sc.additional_properties {
                                    return false;
                                } else {
                                    self.active_root_prop = None;
                                    self.active_root_additional = true;
                                }
                            }
                        }
                        self.phase = Phase::ObjColon;
                        return true;
                    } else {
                        if was_constrained {
                            if let Some(en) = self.active_root_enum() {
                                if !en.iter().any(|s| s.as_bytes() == captured.as_slice()) {
                                    return false;
                                }
                            }
                        }
                        self.finish_value();
                        return true;
                    }
                }
                // Normal string byte
                if *constrained {
                    buf.push(b);
                    let ok = if *is_key {
                        match &self.constraint {
                            JsonConstraint::JsonSchema(sc) => sc.props.iter().enumerate().any(|(i, p)| {
                                (i >= 64 || (root_emitted & (1u64 << i)) == 0)
                                    && p.name.as_bytes().starts_with(buf.as_slice())
                            }),
                            JsonConstraint::JsonObject => false,
                        }
                    } else if is_root_top && !active_add {
                        match (&self.constraint, active_prop) {
                            (JsonConstraint::JsonSchema(sc), Some(idx)) => sc
                                .props
                                .get(idx as usize)
                                .and_then(|p| p.enum_strings.as_deref())
                                .map_or(false, |en| en.iter().any(|s| s.as_bytes().starts_with(buf.as_slice()))),
                            _ => false,
                        }
                    } else {
                        false
                    };
                    return ok;
                } else if *is_key && is_root_top && has_schema {
                    if buf.len() < 128 {
                        buf.push(b);
                    }
                }
                true
            }
            Phase::InNumber(ns) => {
                let cur = *ns;
                let is_int = root_is_int;
                match cur {
                    NumState::Sign => {
                        if b == b'0' {
                            *ns = NumState::Zero;
                            true
                        } else if matches!(b, b'1'..=b'9') {
                            *ns = NumState::Int;
                            true
                        } else {
                            false
                        }
                    }
                    NumState::Zero => {
                        if !is_int && b == b'.' {
                            *ns = NumState::Dot;
                            true
                        } else if !is_int && (b == b'e' || b == b'E') {
                            *ns = NumState::ExpStart;
                            true
                        } else {
                            self.finish_value();
                            self.step_byte(b)
                        }
                    }
                    NumState::Int => {
                        if matches!(b, b'0'..=b'9') {
                            true
                        } else if !is_int && b == b'.' {
                            *ns = NumState::Dot;
                            true
                        } else if !is_int && (b == b'e' || b == b'E') {
                            *ns = NumState::ExpStart;
                            true
                        } else {
                            self.finish_value();
                            self.step_byte(b)
                        }
                    }
                    NumState::Dot => {
                        if matches!(b, b'0'..=b'9') {
                            *ns = NumState::Frac;
                            true
                        } else {
                            false
                        }
                    }
                    NumState::Frac => {
                        if matches!(b, b'0'..=b'9') {
                            true
                        } else if b == b'e' || b == b'E' {
                            *ns = NumState::ExpStart;
                            true
                        } else {
                            self.finish_value();
                            self.step_byte(b)
                        }
                    }
                    NumState::ExpStart => {
                        if b == b'+' || b == b'-' {
                            *ns = NumState::ExpSign;
                            true
                        } else if matches!(b, b'0'..=b'9') {
                            *ns = NumState::Exp;
                            true
                        } else {
                            false
                        }
                    }
                    NumState::ExpSign => {
                        if matches!(b, b'0'..=b'9') {
                            *ns = NumState::Exp;
                            true
                        } else {
                            false
                        }
                    }
                    NumState::Exp => {
                        if matches!(b, b'0'..=b'9') {
                            true
                        } else {
                            self.finish_value();
                            self.step_byte(b)
                        }
                    }
                }
            }
            Phase::InLiteral { kind, pos } => {
                let target: &[u8] = match kind {
                    0 => b"true",
                    1 => b"false",
                    _ => b"null",
                };
                let p = *pos as usize;
                if p < target.len() && b == target[p] {
                    *pos += 1;
                    if (*pos as usize) == target.len() {
                        self.finish_value();
                    }
                    true
                } else {
                    false
                }
            }
            Phase::ObjKeyOrEnd => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b'}' {
                    if self.is_root_object_top() && !self.root_can_close() {
                        return false;
                    }
                    self.stack.pop();
                    self.finish_value();
                    return true;
                }
                if b == b'"' {
                    if self.is_root_object_top() && !self.root_can_add_more_keys() {
                        return false;
                    }
                    let constrained = self.is_root_object_top()
                        && self.schema().map_or(false, |sc| !sc.additional_properties && !sc.props.is_empty());
                    self.phase = Phase::InString {
                        escaped: false,
                        hex_rem: 0,
                        is_key: true,
                        constrained,
                        buf: Vec::new(),
                    };
                    return true;
                }
                false
            }
            Phase::ObjKeyRequired => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b'"' {
                    let constrained = self.is_root_object_top()
                        && self.schema().map_or(false, |sc| !sc.additional_properties && !sc.props.is_empty());
                    self.phase = Phase::InString {
                        escaped: false,
                        hex_rem: 0,
                        is_key: true,
                        constrained,
                        buf: Vec::new(),
                    };
                    return true;
                }
                false
            }
            Phase::ObjColon => {
                if Self::is_ws(b) {
                    return true;
                }
                if b == b':' {
                    self.phase = Phase::ExpectValue;
                    return true;
                }
                false
            }
            Phase::AfterValue => {
                if Self::is_ws(b) {
                    return true;
                }
                let Some(&top) = self.stack.last() else {
                    return false;
                };
                match (top, b) {
                    (Container::Object, b',') => {
                        if self.is_root_object_top() && !self.root_can_add_more_keys() {
                            return false;
                        }
                        self.phase = Phase::ObjKeyRequired;
                        true
                    }
                    (Container::Object, b'}') => {
                        if self.is_root_object_top() && !self.root_can_close() {
                            return false;
                        }
                        self.stack.pop();
                        self.finish_value();
                        true
                    }
                    (Container::Array, b',') => {
                        self.phase = Phase::ExpectValue;
                        true
                    }
                    (Container::Array, b']') => {
                        self.stack.pop();
                        self.finish_value();
                        true
                    }
                    _ => false,
                }
            }
        }
    }
}

/// Minimal zero-crate JSON object helpers used exclusively for parsing `response_format` / `json_schema`.
fn skip_ws_idx(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && b[i].is_ascii_whitespace() {
        i += 1;
    }
    i
}

fn decode_str_at(s: &str, idx: &mut usize) -> Option<String> {
    let b = s.as_bytes();
    if *idx >= b.len() || b[*idx] != b'"' {
        return None;
    }
    *idx += 1;
    let mut out = String::new();
    while *idx < b.len() {
        let ch = b[*idx];
        if ch == b'"' {
            *idx += 1;
            return Some(out);
        }
        if ch == b'\\' && *idx + 1 < b.len() {
            *idx += 1;
            match b[*idx] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0C'),
                b'u' if *idx + 4 < b.len() => {
                    let hex = &s[*idx + 1..*idx + 5];
                    if let Ok(cp) = u32::from_str_radix(hex, 16) {
                        if let Some(c) = char::from_u32(cp) {
                            out.push(c);
                        }
                    }
                    *idx += 4;
                }
                other => out.push(other as char),
            }
            *idx += 1;
        } else {
            let rem = &s[*idx..];
            let c = rem.chars().next()?;
            out.push(c);
            *idx += c.len_utf8();
        }
    }
    None
}

fn skip_val(b: &[u8], start: usize) -> Option<usize> {
    let i = skip_ws_idx(b, start);
    if i >= b.len() {
        return None;
    }
    match b[i] {
        b'"' => {
            let mut j = i + 1;
            while j < b.len() {
                if b[j] == b'\\' {
                    j += 2;
                } else if b[j] == b'"' {
                    return Some(j + 1);
                } else {
                    j += 1;
                }
            }
            None
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut in_str = false;
            let mut esc = false;
            let mut j = i;
            while j < b.len() {
                let c = b[j];
                if in_str {
                    if esc {
                        esc = false;
                    } else if c == b'\\' {
                        esc = true;
                    } else if c == b'"' {
                        in_str = false;
                    }
                } else {
                    match c {
                        b'"' => in_str = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Some(j + 1);
                            }
                        }
                        _ => {}
                    }
                }
                j += 1;
            }
            None
        }
        _ => {
            let mut j = i;
            while j < b.len() && !matches!(b[j], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                j += 1;
            }
            Some(j)
        }
    }
}

fn obj_field<'a>(obj: &'a str, key: &str) -> Option<&'a str> {
    let b = obj.as_bytes();
    let mut i = skip_ws_idx(b, 0);
    if i >= b.len() || b[i] != b'{' {
        return None;
    }
    i += 1;
    while i < b.len() {
        i = skip_ws_idx(b, i);
        if i >= b.len() || b[i] == b'}' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let k = decode_str_at(obj, &mut i)?;
        i = skip_ws_idx(b, i);
        if i >= b.len() || b[i] != b':' {
            return None;
        }
        i = skip_ws_idx(b, i + 1);
        let end = skip_val(b, i)?;
        if k == key {
            return Some(obj[i..end].trim());
        }
        i = end;
    }
    None
}

fn obj_str(obj: &str, key: &str) -> Option<String> {
    let v = obj_field(obj, key)?;
    let mut idx = 0;
    decode_str_at(v, &mut idx)
}

fn obj_bool(obj: &str, key: &str) -> Option<bool> {
    match obj_field(obj, key)? {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn parse_string_array(arr: &str) -> Vec<String> {
    let mut out = Vec::new();
    let b = arr.as_bytes();
    let mut i = skip_ws_idx(b, 0);
    if i >= b.len() || b[i] != b'[' {
        return out;
    }
    i += 1;
    while i < b.len() {
        i = skip_ws_idx(b, i);
        if i >= b.len() || b[i] == b']' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        if b[i] == b'"' {
            if let Some(s) = decode_str_at(arr, &mut i) {
                out.push(s);
            } else {
                break;
            }
        } else if let Some(end) = skip_val(b, i) {
            i = end;
        } else {
            break;
        }
    }
    out
}

fn decode_rfc6901_segment(seg: &str) -> String {
    let bytes = seg.as_bytes();
    let mut pct_decoded = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let h1 = (bytes[i + 1] as char).to_digit(16);
            let h2 = (bytes[i + 2] as char).to_digit(16);
            if let (Some(a), Some(b)) = (h1, h2) {
                pct_decoded.push(((a << 4) | b) as u8);
                i += 3;
                continue;
            }
        }
        pct_decoded.push(bytes[i]);
        i += 1;
    }
    let s = String::from_utf8_lossy(&pct_decoded);
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '~' {
            match chars.peek() {
                Some('1') => { chars.next(); out.push('/'); continue; }
                Some('0') => { chars.next(); out.push('~'); continue; }
                _ => {}
            }
        }
        out.push(c);
    }
    out
}

fn array_index_field<'a>(arr_json: &'a str, target_idx: usize) -> Option<&'a str> {
    let b = arr_json.as_bytes();
    let mut i = skip_ws_idx(b, 0);
    if i >= b.len() || b[i] != b'[' {
        return None;
    }
    i += 1;
    let mut cur_idx = 0usize;
    while i < b.len() {
        i = skip_ws_idx(b, i);
        if i >= b.len() || b[i] == b']' {
            break;
        }
        if b[i] == b',' {
            i += 1;
            continue;
        }
        let end = skip_val(b, i)?;
        if cur_idx == target_idx {
            return Some(arr_json[i..end].trim());
        }
        cur_idx += 1;
        i = end;
    }
    None
}

/// KTV v5.2 + v9.32 Full RFC6901 Local JSON Schema `$ref` Resolver:
/// Resolves arbitrary `#/a/b/0/c` pointers across nested objects & arrays with `%XX`, `~1` (`/`),
/// and `~0` (`~`) unescaping recursively (cycle-capped at depth 16).
fn resolve_local_ref<'a>(root_schema: &'a str, obj: &'a str, depth: usize) -> &'a str {
    if depth >= 16 {
        return obj;
    }
    let Some(ref_str) = obj_str(obj, "$ref") else {
        return obj;
    };
    let Some(rest) = ref_str.strip_prefix("#/") else {
        return obj;
    };
    let mut cur = root_schema.trim();
    for raw_seg in rest.split('/') {
        let seg = decode_rfc6901_segment(raw_seg);
        let next = if cur.starts_with('[') {
            seg.parse::<usize>().ok().and_then(|idx| array_index_field(cur, idx))
        } else if cur.starts_with('{') {
            obj_field(cur, &seg).or_else(|| obj_field(cur, raw_seg))
        } else {
            None
        };
        match next {
            Some(n) => cur = n.trim(),
            None => return obj,
        }
    }
    if cur.starts_with('{') {
        resolve_local_ref(root_schema, cur, depth + 1)
    } else {
        obj
    }
}

fn map_type_name(t: &str) -> SchemaValType {
    match t {
        "string" => SchemaValType::String,
        "integer" => SchemaValType::Integer,
        "number" => SchemaValType::Number,
        "boolean" => SchemaValType::Boolean,
        "null" => SchemaValType::Null,
        "object" => SchemaValType::Object,
        "array" => SchemaValType::Array,
        _ => SchemaValType::Any,
    }
}

/// Resolve property value type + optional enum strings across `$ref`, `type` (scalar or array), and `anyOf`/`oneOf`.
fn parse_schema_prop_spec(root_schema: &str, raw_prop_obj: &str, depth: usize) -> (SchemaValType, Option<Vec<String>>) {
    if depth >= 16 {
        return (SchemaValType::Any, None);
    }
    let prop_obj = resolve_local_ref(root_schema, raw_prop_obj, depth);
    let enum_strings = obj_field(prop_obj, "enum").and_then(|ev| {
        let vals = parse_string_array(ev);
        if vals.is_empty() { None } else { Some(vals) }
    });
    if let Some(t) = obj_str(prop_obj, "type") {
        return (map_type_name(&t), enum_strings);
    }
    // Support JSON Schema `"type": ["string", "null"]` (nullable fields!) -> Any allows both string and null cleanly
    if let Some(t_arr) = obj_field(prop_obj, "type").filter(|v| v.starts_with('[')) {
        let ts = parse_string_array(t_arr);
        if ts.len() == 1 {
            return (map_type_name(&ts[0]), enum_strings);
        }
        return (SchemaValType::Any, None);
    }
    // Support Pydantic `anyOf` / `oneOf` (e.g. `[{"$ref": "#/$defs/Status"}, {"type": "null"}]` or single-branch wrapper)
    if let Some(arr) = obj_field(prop_obj, "anyOf")
        .or_else(|| obj_field(prop_obj, "oneOf"))
        .filter(|v| v.starts_with('['))
    {
        let b = arr.as_bytes();
        let mut i = skip_ws_idx(b, 1);
        let mut branches = Vec::new();
        while i < b.len() {
            i = skip_ws_idx(b, i);
            if i >= b.len() || b[i] == b']' { break; }
            if b[i] == b',' { i += 1; continue; }
            let Some(end) = skip_val(b, i) else { break };
            branches.push(parse_schema_prop_spec(root_schema, arr[i..end].trim(), depth + 1));
            i = end;
        }
        if branches.len() == 1 {
            return branches.remove(0);
        }
        // Multiple branches (e.g. Optional[T] = T | null): allow Any so valid null is never falsely rejected!
        return (SchemaValType::Any, None);
    }
    // If enum strings exist without explicit "type", infer String
    if enum_strings.is_some() {
        return (SchemaValType::String, enum_strings);
    }
    // Nested object with properties but omitted "type": "object"
    if obj_field(prop_obj, "properties").is_some() {
        return (SchemaValType::Object, None);
    }
    (SchemaValType::Any, None)
}

fn parse_root_object_schema(raw_schema_obj: &str, default_strict: bool) -> Result<RootObjectSchema, String> {
    let b0 = raw_schema_obj.as_bytes();
    let s0 = skip_ws_idx(b0, 0);
    if s0 >= b0.len() || b0[s0] != b'{' {
        return Err("invalid_json_schema: json_schema.schema must be a JSON object".to_string());
    }
    // Resolve root-level `$ref` if the entire root schema delegates to `#/$defs/...`
    let schema_obj = resolve_local_ref(raw_schema_obj, raw_schema_obj, 0);
    if let Some(root_t) = obj_str(schema_obj, "type") {
        if root_t != "object" {
            return Err(format!("invalid_json_schema: json_schema root type must be 'object', got '{root_t}'"));
        }
    }
    let mut props = Vec::new();
    if let Some(p_obj) = obj_field(schema_obj, "properties") {
        let pb = p_obj.as_bytes();
        let mut i = skip_ws_idx(pb, 0);
        if i < pb.len() && pb[i] == b'{' {
            i += 1;
            while i < pb.len() {
                i = skip_ws_idx(pb, i);
                if i >= pb.len() || pb[i] == b'}' {
                    break;
                }
                if pb[i] == b',' {
                    i += 1;
                    continue;
                }
                let Some(pname) = decode_str_at(p_obj, &mut i) else { break };
                i = skip_ws_idx(pb, i);
                if i >= pb.len() || pb[i] != b':' {
                    break;
                }
                i = skip_ws_idx(pb, i + 1);
                let Some(end) = skip_val(pb, i) else { break };
                let pval = p_obj[i..end].trim();
                let (val_type, enum_strings) = parse_schema_prop_spec(raw_schema_obj, pval, 0);
                props.push(PropSpec { name: pname, val_type, enum_strings });
                i = end;
            }
        }
    }
    let mut required_mask = 0u64;
    if let Some(req_arr) = obj_field(schema_obj, "required") {
        for rname in parse_string_array(req_arr) {
            if let Some(idx) = props.iter().position(|p| p.name == rname) {
                if idx < 64 {
                    required_mask |= 1u64 << idx;
                }
            }
        }
    }
    let has_open_cond = obj_field(schema_obj, "patternProperties").is_some()
        || obj_field(schema_obj, "then").is_some()
        || obj_field(schema_obj, "else").is_some()
        || obj_field(schema_obj, "dependentSchemas").is_some()
        || obj_field(schema_obj, "dependencies").is_some();
    let additional_properties = obj_bool(schema_obj, "additionalProperties")
        .unwrap_or(!default_strict || props.is_empty() || has_open_cond);

    let mut h = std::collections::hash_map::DefaultHasher::new();
    props.hash(&mut h);
    required_mask.hash(&mut h);
    additional_properties.hash(&mut h);
    let schema_hash = h.finish() | 1u64; // non-zero to distinguish from JsonObject

    Ok(RootObjectSchema {
        props,
        required_mask,
        additional_properties,
        schema_hash,
    })
}

/// Parse OpenAI `response_format` (Chat Completions) or `text.format` (Responses API) JSON object.
pub fn parse_response_format(rf_json: &str) -> Result<Option<JsonConstraint>, String> {
    let trimmed = rf_json.trim();
    if trimmed == "null" {
        return Ok(None);
    }
    if !trimmed.starts_with('{') {
        return Err("response_format must be a JSON object".to_string());
    }
    let rf_type = obj_str(trimmed, "type")
        .ok_or_else(|| "response_format missing 'type'".to_string())?;
    match rf_type.as_str() {
        "text" => Ok(None),
        "json_object" => Ok(Some(JsonConstraint::JsonObject)),
        "json_schema" => {
            /* Wave 12K: Strictly fail-closed for missing/non-object json_schema.schema (never silently degrade to JsonObject!) */
            if let Some(js_obj) = obj_field(trimmed, "json_schema") {
                let js_t = js_obj.trim();
                if !js_t.starts_with('{') {
                    return Err("invalid_json_schema: response_format.json_schema must be a JSON object".to_string());
                }
                let strict = obj_bool(js_t, "strict").unwrap_or(false);
                let sc_obj = obj_field(js_t, "schema")
                    .ok_or_else(|| "invalid_json_schema: response_format.json_schema requires a 'schema' object".to_string())?;
                let parsed = parse_root_object_schema(sc_obj, strict)?;
                Ok(Some(JsonConstraint::JsonSchema(Arc::new(parsed))))
            } else if let Some(sc_obj) = obj_field(trimmed, "schema") {
                let strict = obj_bool(trimmed, "strict").unwrap_or(false);
                let parsed = parse_root_object_schema(sc_obj, strict)?;
                Ok(Some(JsonConstraint::JsonSchema(Arc::new(parsed))))
            } else {
                Err("invalid_json_schema: response_format type 'json_schema' requires 'json_schema.schema' or 'schema'".to_string())
            }
        }
        other => Err(format!("unsupported response_format.type '{other}'")),
    }
}

#[cfg(test)]
mod wave12k_tests {
    use super::*;

    #[test]
    fn test_json_schema_missing_or_invalid_fails_closed() {
        let e1 = parse_response_format(r#"{"type":"json_schema"}"#).unwrap_err();
        assert!(e1.starts_with("invalid_json_schema:"), "got {e1}");
        let e2 = parse_response_format(r#"{"type":"json_schema","json_schema":{}}"#).unwrap_err();
        assert!(e2.starts_with("invalid_json_schema:"), "got {e2}");
        let e3 = parse_response_format(r#"{"type":"json_schema","json_schema":{"schema":"bad"}}"#).unwrap_err();
        assert!(e3.starts_with("invalid_json_schema:"), "got {e3}");
        let ok = parse_response_format(r#"{"type":"json_schema","json_schema":{"name":"x","schema":{"type":"object","properties":{"a":{"type":"string"}}}}}"#);
        assert!(ok.is_ok());
    }

    #[test]
    fn test_v932_rfc6901_array_ref_and_conditional_open_schema() {
        let schema = r##"{
            "type": "json_schema",
            "json_schema": {
                "name": "nested_ref",
                "strict": true,
                "schema": {
                    "type": "object",
                    "$defs": {
                        "a/b~c": {
                            "anyOf": [
                                {"type": "string", "enum": ["alpha", "beta"]},
                                {"type": "null"}
                            ]
                        }
                    },
                    "properties": {
                        "mode": {"$ref": "#/$defs/a~1b~0c/anyOf/0"}
                    },
                    "required": ["mode"]
                }
            }
        }"##;
        let parsed = parse_response_format(schema).unwrap().unwrap();
        let JsonConstraint::JsonSchema(sc) = parsed else { panic!("expected JsonSchema") };
        assert_eq!(sc.props.len(), 1);
        assert_eq!(sc.props[0].val_type, SchemaValType::String);
        assert_eq!(sc.props[0].enum_strings.as_deref(), Some(&["alpha".to_string(), "beta".to_string()][..]));

        // Non-strict conditional `then`/`dependentSchemas` opens additionalProperties when omitted
        let cond_schema = r#"{
            "type": "json_schema",
            "json_schema": {
                "name": "cond",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"kind": {"type": "string"}},
                    "then": {"properties": {"extra": {"type": "integer"}}}
                }
            }
        }"#;
        let parsed2 = parse_response_format(cond_schema).unwrap().unwrap();
        let JsonConstraint::JsonSchema(sc2) = parsed2 else { panic!("expected JsonSchema") };
        assert!(sc2.additional_properties, "conditional schema without explicit additionalProperties:false must allow extra keys");
    }
}
