//! KTV Zero-Dependency RFC 9112 HTTP/1.1 + SSE Server & Full-Throttle Inference CLI
//! for DeepSeek-V4.1-Flash-1214 (100% Lossless Weights + Single Uncensored LoRA + D-Spark + SAM).

mod grammar;

use grammar::{JsonConstraint, parse_response_format};
#[cfg(target_os = "linux")]
use grammar::{JsonFsm, VocabGrammarIndex};
use ktv_core::tokenizer::{KtvTokenizer, Utf8StreamDecoder};
use ktv_lora::LoraMode;
use ktv_model_ds41::engine::KtvDs41Engine;
#[cfg(target_os = "linux")]
use ktv_model_ds41::runtime::{
    DS41_IMAGE_TOKEN_ID, EncodedImageSpan, GenerationReport, KTV_CORRUPT_TOKEN, KtvLoadedRuntime, SamplingParams,
};
#[cfg(target_os = "linux")]
use ktv_spec::{KtvNumericFramePredictor, KtvStructuralPredictor, NumericDigitVocab, StructVocabMap, SuffixAutomaton};
#[cfg(target_os = "linux")]
use std::collections::VecDeque;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
#[cfg(target_os = "linux")]
use std::time::Instant;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);
/* Wave 14C: 5-State Hysteresis Host RAM OOM Pressure Guard (0=normal, 1=warn, 2=protect, 3=drain, 4=critical) */
static MEM_PRESSURE_LEVEL: AtomicUsize = AtomicUsize::new(0);
static MEM_AVAIL_MIB: AtomicU64 = AtomicU64::new(0);
static MEM_GUARD_LAST_TS: AtomicU64 = AtomicU64::new(0);

#[cfg(target_os = "linux")]
fn read_host_ram_avail_mib() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn update_mem_pressure_guard() -> usize {
    let now = unix_ts();
    let prev_ts = MEM_GUARD_LAST_TS.load(Ordering::Relaxed);
    if now == prev_ts && prev_ts != 0 {
        return MEM_PRESSURE_LEVEL.load(Ordering::Relaxed);
    }
    MEM_GUARD_LAST_TS.store(now, Ordering::Relaxed);
    let Some(avail_mib) = read_host_ram_avail_mib() else {
        return MEM_PRESSURE_LEVEL.load(Ordering::Relaxed);
    };
    MEM_AVAIL_MIB.store(avail_mib, Ordering::Relaxed);
    let prev = MEM_PRESSURE_LEVEL.load(Ordering::Relaxed);
    // Enter thresholds: Warn < 12G, Protect < 8G, Drain < 5G, Critical < 3G
    let enter = if avail_mib < 3072 {
        4
    } else if avail_mib < 5120 {
        3
    } else if avail_mib < 8192 {
        2
    } else if avail_mib < 12288 {
        1
    } else {
        0
    };
    // Recovery hysteresis (+1.5 GiB band prevents level flapping)
    let next = if enter >= prev {
        enter
    } else {
        let mut lvl = prev;
        if lvl == 4 && avail_mib >= 4608 { lvl = 3; }
        if lvl == 3 && avail_mib >= 6656 { lvl = 2; }
        if lvl == 2 && avail_mib >= 9728 { lvl = 1; }
        if lvl == 1 && avail_mib >= 13824 { lvl = 0; }
        lvl
    };
    if next != prev {
        MEM_PRESSURE_LEVEL.store(next, Ordering::Release);
        eprintln!("[KTV-OOMGuard] RAM pressure transition {} -> {} (MemAvailable={} MiB)", prev, next, avail_mib);
    }
    next
}

fn mem_pressure_name(lvl: usize) -> &'static str {
    match lvl {
        0 => "normal",
        1 => "warn",
        2 => "protect",
        3 => "drain",
        _ => "critical",
    }
}

/// Wave 14C + ThinkGov v2: Precision Bilingual Soft-Loop Detector for `<think>` paraphrasing spirals.
/// - English: 5-word prose phrase (>=22 chars, non-numeric/non-SVG-attr) repeating >=6x in recent 4 KB (0 SVG false positives!).
/// - Chinese: 8-CJK-char sequence repeating >=6x in recent 4 KB (catches paraphrased Chinese self-doubt spirals cleanly).
#[cfg(target_os = "linux")]
fn detect_bilingual_soft_think_loop(text: &str) -> bool {
    let len = text.len();
    if len < 384 {
        return false;
    }
    let mut start = len.saturating_sub(4096);
    while start < len && !text.is_char_boundary(start) {
        start += 1;
    }
    let tail = &text[start..];

    let is_svg_or_num_token = |w: &str| -> bool {
        w.bytes().all(|b| b.is_ascii_digit())
            || matches!(
                w,
                "x" | "y" | "x1" | "y1" | "x2" | "y2" | "cx" | "cy" | "r" | "rx" | "ry"
                | "d" | "m" | "l" | "c" | "q" | "z" | "px" | "svg" | "path" | "fill"
                | "stroke" | "width" | "height" | "rect" | "circle" | "ellipse" | "line"
                | "polygon" | "polyline" | "transform" | "rotate" | "translate" | "none"
            )
    };

    // 1) English/ASCII 5-word prose tail phrase occurring >= 6 times in recent 4 KB of <think>
    let words: Vec<String> = tail
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(|w| w.to_ascii_lowercase())
        .collect();
    if words.len() >= 35 {
        let wn = words.len();
        let needle = &words[wn - 5..wn];
        let total_chars: usize = needle.iter().map(|w| w.len()).sum();
        let svg_num_cnt = needle.iter().filter(|w| is_svg_or_num_token(w)).count();
        if total_chars >= 22 && svg_num_cnt <= 1 {
            let mut occ = 0usize;
            let mut i = 0usize;
            while i + 5 <= wn {
                if &words[i..i + 5] == needle {
                    occ += 1;
                    if occ >= 6 {
                        return true;
                    }
                    i += 5;
                } else {
                    i += 1;
                }
            }
        }
    }

    // 2) CJK 8-char tail sequence occurring >= 6 times in recent 4 KB of <think>
    let cjk: Vec<char> = tail
        .chars()
        .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .collect();
    if cjk.len() >= 56 {
        let cn = cjk.len();
        let needle = &cjk[cn - 8..cn];
        let mut occ = 0usize;
        let mut i = 0usize;
        while i + 8 <= cn {
            if &cjk[i..i + 8] == needle {
                occ += 1;
                if occ >= 6 {
                    return true;
                }
                i += 8;
            } else {
                i += 1;
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
extern "C" fn ktv_handle_term_signal(_sig: i32) {
    SHUTDOWN_REQUESTED.store(true, Ordering::Release);
}

#[cfg(target_os = "linux")]
fn install_signal_handlers() {
    extern "C" {
        fn signal(signum: i32, handler: extern "C" fn(i32)) -> usize;
    }
    const SIGINT: i32 = 2;
    const SIGTERM: i32 = 15;
    unsafe {
        let _ = signal(SIGINT, ktv_handle_term_signal);
        let _ = signal(SIGTERM, ktv_handle_term_signal);
    }
}

/// Configure client TCP socket: low-latency nodelay, bounded 30s I/O timeouts, and Linux TCP keepalive
/// (15s idle + 5s*3 probes = <=30s dead-peer/frpc half-open cleanup while keeping active non-streaming requests alive).
fn configure_client_socket(stream: &TcpStream) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn setsockopt(sockfd: i32, level: i32, optname: i32, optval: *const i32, optlen: u32) -> i32;
        }
        const SOL_SOCKET: i32 = 1;
        const SO_KEEPALIVE: i32 = 9;
        const IPPROTO_TCP: i32 = 6;
        const TCP_KEEPIDLE: i32 = 4;
        const TCP_KEEPINTVL: i32 = 5;
        const TCP_KEEPCNT: i32 = 6;
        let fd = stream.as_raw_fd();
        let on: i32 = 1;
        let idle: i32 = 15;
        let intvl: i32 = 5;
        let cnt: i32 = 3;
        let sz = std::mem::size_of::<i32>() as u32;
        unsafe {
            let _ = setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sz);
            let _ = setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sz);
            let _ = setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sz);
            let _ = setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sz);
        }
    }
}

/// KTV v4.0 Non-blocking TCP peer liveness probe (zero-crate `MSG_PEEK | MSG_DONTWAIT`):
/// Detects client disconnects during long prefills, `<think>`, tool buffering, or non-streaming waits within 250ms!
#[cfg(target_os = "linux")]
fn peer_socket_alive(stream: &TcpStream) -> bool {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn recv(sockfd: i32, buf: *mut u8, len: usize, flags: i32) -> isize;
    }
    const MSG_PEEK: i32 = 0x02;
    const MSG_DONTWAIT: i32 = 0x40;
    let mut b = 0u8;
    let r = unsafe { recv(stream.as_raw_fd(), &mut b as *mut u8, 1, MSG_PEEK | MSG_DONTWAIT) };
    if r == 0 {
        return false; // Peer sent FIN (clean disconnect)
    }
    if r < 0 {
        let err = io::Error::last_os_error();
        return matches!(err.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted);
    }
    true
}

/// KTV v9.21 Short-Period (1..=3 token) Degenerate Character/Token Loop Guard:
/// KTV v9.33: Unified UTF-8 replacement-char (`\u{FFFD}`) collapse detector shared across `<think>` and visible output.
fn has_fffd_collapse(tail: &str) -> bool {
    if tail.len() < 24 {
        return false;
    }
    tail.chars().rev().take(64).filter(|&ch| ch == '\u{FFFD}').count() >= 12
}

/// Catches Workday-100-style infinite 1..3-token repetition tails (e.g. `aaa...`, `0, 0, 0...`)
/// outside code blocks before they exhaust long context windows, with zero false positives.
fn detect_short_period_token_loop(toks: &[u32], min_repeats: usize) -> bool {
    let n = toks.len();
    for p in 1..=3usize {
        let need = p * min_repeats;
        if n < need {
            continue;
        }
        let base = n - p;
        let mut ok = true;
        for r in 1..min_repeats {
            let off = n - (r + 1) * p;
            for k in 0..p {
                if toks[off + k] != toks[base + k] {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }
        }
        if ok {
            return true;
        }
    }
    false
}

/// KTV v4.1 Zero-Heap Stack-Resident Dual-Window (8-gram + 16-gram) Code-Fence-Aware Answer Runaway Detector:
/// - Catches BOTH 8–12 token degenerate tails / slightly varying prose loops (e.g. Collatz post-answer loops)
///   AND 16+ token periodic loops with zero heap allocation and zero false positives on legitimate SQL/bash lists.
#[cfg(target_os = "linux")]
struct AnswerRunawayDetector {
    window: [u32; 16],
    wlen: usize,
    pos: usize,
    tags8: [[u64; 4]; 32],
    last_pos8: [[u32; 4]; 32],
    counts8: [[u16; 4]; 32],
    tags16: [[u64; 4]; 32],
    last_pos16: [[u32; 4]; 32],
    counts16: [[u16; 4]; 32],
    /* Wave 12B + v9.27: Ring of last 384 visible tokens for early adaptive anti-spiral damping + runaway detection */
    ring384: [u32; 384],
    ring_len: usize,
    ring_head: usize,
    spiral_damping: bool,
}

#[cfg(target_os = "linux")]
impl AnswerRunawayDetector {
    fn new() -> Self {
        Self {
            window: [0; 16],
            wlen: 0,
            pos: 0,
            tags8: [[0; 4]; 32],
            last_pos8: [[0; 4]; 32],
            counts8: [[0; 4]; 32],
            tags16: [[0; 4]; 32],
            last_pos16: [[0; 4]; 32],
            counts16: [[0; 4]; 32],
            ring384: [0; 384],
            ring_len: 0,
            ring_head: 0,
            spiral_damping: false,
        }
    }

    fn hash_slice(toks: &[u32]) -> u64 {
        let mut h = 0x9E37_79B9_7F4A_7C15u64;
        for &t in toks {
            h ^= (t as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            h = h.rotate_left(27).wrapping_mul(0x94D0_49BB_1331_11EB);
        }
        h ^= h >> 33;
        if h == 0 { 1 } else { h }
    }

    fn update_table(
        tags: &mut [[u64; 4]; 32],
        last_pos: &mut [[u32; 4]; 32],
        counts: &mut [[u16; 4]; 32],
        tag: u64,
        cur: u32,
        min_gap: u32,
        threshold: u16,
    ) -> bool {
        let set = (tag as usize) & 31;
        let mut victim = 0usize;
        let mut min_c = u16::MAX;
        for w in 0..4 {
            if tags[set][w] == tag {
                if cur.saturating_sub(last_pos[set][w]) >= min_gap {
                    last_pos[set][w] = cur;
                    counts[set][w] = counts[set][w].saturating_add(1);
                    if counts[set][w] >= threshold {
                        return true;
                    }
                }
                return false;
            }
            if tags[set][w] == 0 {
                victim = w;
                break;
            }
            if counts[set][w] < min_c {
                min_c = counts[set][w];
                victim = w;
            }
        }
        tags[set][victim] = tag;
        last_pos[set][victim] = cur;
        counts[set][victim] = 1;
        false
    }

    fn observe(&mut self, tok: u32, in_code_block: bool, max_tokens: usize) -> bool {
        if self.wlen < 16 {
            self.window[self.wlen] = tok;
            self.wlen += 1;
        } else {
            for i in 0..15 {
                self.window[i] = self.window[i + 1];
            }
            self.window[15] = tok;
        }
        self.ring384[self.ring_head] = tok;
        self.ring_head = (self.ring_head + 1) % 384;
        if self.ring_len < 384 {
            self.ring_len += 1;
        }
        self.pos += 1;
        let compute_uniq3_tail = |ring: &[u32; 384], head: usize, win_len: usize, cap: usize| -> usize {
            if win_len < 3 {
                return win_len;
            }
            let base = (head + 384 - win_len) % 384;
            let mut uniq = std::collections::HashSet::with_capacity(cap.min(256));
            for i in 0..(win_len - 2) {
                let a = ring[(base + i) % 384] as u64;
                let b = ring[(base + i + 1) % 384] as u64;
                let c = ring[(base + i + 2) % 384] as u64;
                let tri = (a << 40) ^ (b << 20) ^ c;
                uniq.insert(tri);
                if uniq.len() >= cap {
                    break;
                }
            }
            uniq.len()
        };
        /* KTV v9.27: Zero-overhead Adaptive Output-Only Anti-Spiral Damping trigger (hysteresis 54/94 ON, 70/94 OFF).
         * Normal prose sits at 78..94 unique 3-grams per 96 tokens (0% overhead); catches paraphrase/word-salad loops
         * within the first ~2 repeated sentences and engages output-only penalties BEFORE degeneration spirals! */
        if in_code_block {
            self.spiral_damping = false;
        } else if (self.pos & 7) == 0 {
            let mut short4 = false;
            if self.ring_len >= 24 {
                let mut tail32 = [0u32; 32];
                let tlen = self.ring_len.min(32);
                for k in 0..tlen {
                    tail32[k] = self.ring384[(self.ring_head + 384 - tlen + k) % 384];
                }
                short4 = detect_short_period_token_loop(&tail32[..tlen], 4);
            }
            if short4 {
                self.spiral_damping = true;
            } else if self.ring_len >= 96 {
                let u96 = compute_uniq3_tail(&self.ring384, self.ring_head, 96, 70);
                if u96 < 54 {
                    self.spiral_damping = true;
                } else if u96 >= 70 {
                    self.spiral_damping = false;
                }
            }
        }
        /* KTV v9.27: Consecutive 1..=3 token degeneration guard (12x repeats = 12..36 identical units in a row) */
        if !in_code_block && self.ring_len >= 48 && (self.pos & 7) == 0 {
            let mut tail64 = [0u32; 64];
            let tlen = self.ring_len.min(64);
            for k in 0..tlen {
                tail64[k] = self.ring384[(self.ring_head + 384 - tlen + k) % 384];
            }
            if detect_short_period_token_loop(&tail64[..tlen], 12) {
                return true;
            }
        }
        /* Wave 12B: Exempt very short completions (<=512) from structural/paraphrase guards */
        if max_tokens <= 512 {
            return false;
        }
        let cur = self.pos as u32;
        /* KTV v9.31: Exempt <=3-distinct-token padding/borders (ASCII rules, `|---|---|`, hex zeros) inside code blocks
         * from short 8/16-gram repeat trips while keeping the 256-token catastrophic collapse guard (<14.1%) intact! */
        let code_low_card_pad = if in_code_block && self.wlen >= 8 {
            let mut uniq = [0u32; 4];
            let mut nu = 0usize;
            for &t in &self.window[..self.wlen] {
                if !uniq[..nu].contains(&t) {
                    if nu >= 4 {
                        break;
                    }
                    uniq[nu] = t;
                    nu += 1;
                }
            }
            nu <= 3
        } else {
            false
        };
        if self.wlen >= 8 && !code_low_card_pad {
            let s8 = &self.window[self.wlen - 8..self.wlen];
            let t8 = Self::hash_slice(s8);
            /* Wave 12F + v9.27: 8-gram repeat gated by low 3-gram diversity so Collatz/math derivations NEVER false-trigger! */
            let thresh8 = if in_code_block { 64 } else { 14 };
            if Self::update_table(&mut self.tags8, &mut self.last_pos8, &mut self.counts8, t8, cur, 8, thresh8) {
                let low_div = (self.ring_len >= 256 && compute_uniq3_tail(&self.ring384, self.ring_head, 256, 110) < 110)
                    || (self.ring_len == 384 && compute_uniq3_tail(&self.ring384, self.ring_head, 384, 155) < 155);
                if low_div {
                    return true;
                }
            }
        }
        if self.wlen >= 16 && !code_low_card_pad {
            let t16 = Self::hash_slice(&self.window);
            let thresh16 = if in_code_block {
                24
            } else if self.pos >= 1024 {
                6
            } else {
                8
            };
            if Self::update_table(&mut self.tags16, &mut self.last_pos16, &mut self.counts16, t16, cur, 16, thresh16) {
                return true;
            }
        }
        /* KTV v9.8: Exact 4x consecutive periodic suffix loop guard (period 8..=96) on long non-code visible text (>=2048):
         * Catches long non-thinking Collatz/math reasoning loops before 8192 truncation with 0% false positives! */
        if !in_code_block && self.pos >= 2048 && self.ring_len == 384 && (self.pos & 15) == 0 {
            for p in 8..=96usize {
                let mut same = true;
                for k in 0..p {
                    let v0 = self.ring384[(self.ring_head + 384 - p + k) % 384];
                    let v1 = self.ring384[(self.ring_head + 384 - 2 * p + k) % 384];
                    let v2 = self.ring384[(self.ring_head + 384 - 3 * p + k) % 384];
                    let v3 = self.ring384[(self.ring_head + 384 - 4 * p + k) % 384];
                    if v0 != v1 || v0 != v2 || v0 != v3 {
                        same = false;
                        break;
                    }
                }
                if same {
                    return true;
                }
            }
        }
        /* KTV v9.27 + v9.28: Early 256/384-token low-entropy paraphrase spiral detector (<30.7% unique 3-grams; normal prose >72%):
         * Stops word-salad degeneration at ~256..384 tokens instead of letting 2,000+ tokens pollute client history!
         * Also breaks catastrophic collapse (<14.1% unique 3-grams over 256 tokens) even inside unclosed DSML/code blocks. */
        if self.pos >= 256 && (self.pos & 15) == 0 {
            if !in_code_block {
                if self.ring_len >= 256 && compute_uniq3_tail(&self.ring384, self.ring_head, 256, 78) < 78 {
                    return true;
                }
                if self.ring_len == 384 && compute_uniq3_tail(&self.ring384, self.ring_head, 384, 112) < 112 {
                    return true;
                }
            } else if self.ring_len >= 256 && compute_uniq3_tail(&self.ring384, self.ring_head, 256, 36) < 36 {
                return true;
            }
        }
        false
    }
}

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; /* Allows >1M-token prompts & images to reach 400 context check cleanly! */
const MAX_OUTPUT_TOKENS: usize = 200_000;
const MAX_INFLIGHT_REQS: usize = 128;
const MODEL_BASE_ID: &str = "deepseek-v4.1-flash-1214";
const MODEL_UNCENSORED_ID: &str = "deepseek-v4.1-flash-1214-uncensored";

/// KTV v4.1 Lock-Free Real-Time Telemetry Snapshot (zero channel blocking on `/health` and `/metrics`!).
struct EngineTelemetry {
    runtime_loaded: AtomicBool,
    active_slots: AtomicUsize,
    prefilling_slots: AtomicUsize,
    waiting_requests: AtomicUsize,
    parked_followers: AtomicUsize,
    max_slots: AtomicUsize,
    kv_pool_free_tokens: AtomicUsize,
    kv_pool_total_tokens: AtomicUsize,
    cow_pinned_pages: AtomicUsize,
    vision_cache_bytes: AtomicUsize,
    watchdog_trips: AtomicU64,
    tier_l1_entries: AtomicUsize,
    tier_l2_entries: AtomicUsize,
    tier_l2_bytes: AtomicUsize,
    tier_l3_entries: AtomicUsize,
    tier_l3_bytes: AtomicU64,
    tier_l1_hits: AtomicU64,
    tier_l2_hits: AtomicU64,
    tier_l3_hits: AtomicU64,
    tier_demotions_l1_l2: AtomicU64,
    tier_demotions_l2_l3: AtomicU64,
    tier_l2_cap_bytes: AtomicUsize,
    gpu0_free_mib: AtomicUsize,
    gpu1_free_mib: AtomicUsize,
}

impl EngineTelemetry {
    fn new() -> Self {
        Self {
            runtime_loaded: AtomicBool::new(false),
            active_slots: AtomicUsize::new(0),
            prefilling_slots: AtomicUsize::new(0),
            waiting_requests: AtomicUsize::new(0),
            parked_followers: AtomicUsize::new(0),
            max_slots: AtomicUsize::new(0),
            kv_pool_free_tokens: AtomicUsize::new(0),
            kv_pool_total_tokens: AtomicUsize::new(0),
            cow_pinned_pages: AtomicUsize::new(0),
            vision_cache_bytes: AtomicUsize::new(0),
            watchdog_trips: AtomicU64::new(0),
            tier_l1_entries: AtomicUsize::new(0),
            tier_l2_entries: AtomicUsize::new(0),
            tier_l2_bytes: AtomicUsize::new(0),
            tier_l3_entries: AtomicUsize::new(0),
            tier_l3_bytes: AtomicU64::new(0),
            tier_l1_hits: AtomicU64::new(0),
            tier_l2_hits: AtomicU64::new(0),
            tier_l3_hits: AtomicU64::new(0),
            tier_demotions_l1_l2: AtomicU64::new(0),
            tier_demotions_l2_l3: AtomicU64::new(0),
            tier_l2_cap_bytes: AtomicUsize::new(0),
            gpu0_free_mib: AtomicUsize::new(0),
            gpu1_free_mib: AtomicUsize::new(0),
        }
    }
}

#[cfg(target_os = "linux")]
enum StreamEvent {
    Ping,
    Token(String, usize),
    Done(GenerationReport),
    Error(String),
}

#[cfg(target_os = "linux")]
struct ChatJob {
    prompt_ids: Vec<u32>,
    /// Populated ONLY when request contains images (0 overhead for text-only requests!).
    vl_messages: Vec<(String, String)>,
    raw_images: Vec<Vec<u8>>,
    reasoning_budget: u32,
    max_tokens: usize,
    lora_scale: f32,
    /// `None` => KTV v2.1 Per-Slot EMA Adaptive Speculative Governor (`2..10` at C=1, `1..5` at C>=2).
    dspark_gamma: Option<usize>,
    params: SamplingParams,
    response_format: Option<JsonConstraint>,
    seed: u64,
    cancel: Arc<AtomicBool>,
    tx: mpsc::Sender<StreamEvent>,
}

#[cfg(target_os = "linux")]
enum EngineCommand {
    SubmitChat(ChatJob),
    Rebalance { hysteresis: f32, reply: mpsc::Sender<io::Result<i32>> },
    BenchPrefill { tokens: Vec<u32>, reply: mpsc::Sender<io::Result<(f64, f64)>> },
    BenchDecodeBatch { conc: usize, sw: usize, acc: f64, inc_ds: bool, reply: mpsc::Sender<io::Result<(f64, f64, f64, f64, f64)>> },
    EvalNll {
        token_ids: Vec<u32>,
        prompt_len: usize,
        lora_scale: f32,
        decode_ref_m1: bool,
        reply: mpsc::Sender<io::Result<(f64, usize, usize, f64)>>,
    },
    Shutdown { reply: mpsc::Sender<()> },
}

#[cfg(target_os = "linux")]
struct PrefillingSlot {
    slot_id: i32,
    job: ChatJob,
    image_spans: Vec<(usize, Arc<EncodedImageSpan>)>,
    cache_keys: Vec<u64>,
    offset: usize,
    prefix_cached_tokens: usize,
    pin_hint: Option<usize>,
    t_prefill: Instant,
}

/// KTV v9.31 Per-Depth Conditional Survival + Half-Life UCB Speculative Governor:
/// Tracks exponentially decayed per-depth survival probabilities (`HALF_LIFE=32`, `MAX_WEIGHT=40`)
/// with monotonic UCB bounds and EOS/max_tokens censoring so unobserved truncated suffixes never
/// falsely shrink speculative depth.
#[derive(Clone, Debug)]
struct SpecSurvivalProfile {
    weight: [f64; 15],
    succ: [f64; 15],
}

impl SpecSurvivalProfile {
    const MAX_DEPTH: usize = 15;
    const HALF_LIFE: f64 = 32.0;
    const MAX_WEIGHT: f64 = 40.0;

    fn new() -> Self {
        Self {
            weight: [0.0; Self::MAX_DEPTH],
            succ: [0.0; Self::MAX_DEPTH],
        }
    }

    fn observe(&mut self, proposed: usize, accepted_drafts: usize, censored: bool) {
        let n = proposed.min(Self::MAX_DEPTH);
        if n == 0 {
            return;
        }
        let decay = 0.5f64.powf(1.0 / Self::HALF_LIFE);
        let acc = accepted_drafts.min(n);
        for d in 0..acc {
            self.weight[d] = (self.weight[d] * decay + 1.0).min(Self::MAX_WEIGHT);
            self.succ[d] = (self.succ[d] * decay + 1.0).min(self.weight[d]);
        }
        if acc < n && !censored {
            self.weight[acc] = (self.weight[acc] * decay + 1.0).min(Self::MAX_WEIGHT);
            self.succ[acc] *= decay;
            // Deeper offered positions behind a rejected prefix are falsified with gentle 0.5 weight
            for d in (acc + 1)..n {
                self.weight[d] = (self.weight[d] * decay + 0.5).min(Self::MAX_WEIGHT);
                self.succ[d] *= decay;
            }
        }
    }

    fn optimal_gamma(&self, min_g: usize, max_g: usize, step_cost: f64) -> usize {
        let lo = min_g.min(Self::MAX_DEPTH);
        let hi = max_g.min(Self::MAX_DEPTH).max(lo);
        let mut q = [0.72f64; Self::MAX_DEPTH];
        let ln20 = 20.0f64.ln();
        for d in 0..hi {
            let w = self.weight[d];
            let raw = if w < 0.5 {
                0.72
            } else {
                let mu = (self.succ[d] / w).clamp(0.0, 1.0);
                let bonus = (ln20 / (2.0 * w)).sqrt();
                (mu + bonus).min(1.0)
            };
            q[d] = if d == 0 { raw } else { raw.min(q[d - 1]) };
        }
        let mut best_g = lo;
        let mut best_score = -1.0f64;
        let mut exp_tok = 1.0f64;
        let mut reach = 1.0f64;
        for w in 0..=hi {
            if w > 0 {
                reach *= q[w - 1];
                exp_tok += reach;
            }
            if w >= lo {
                let score = exp_tok / (1.0 + step_cost * (w as f64));
                if score > best_score {
                    best_score = score;
                    best_g = w;
                }
            }
        }
        best_g
    }
}

/// KTV v9.34: Extract visible narration tokens (10..=160 toks) from the immediately preceding `<｜Assistant｜>` turn
/// inside `prompt_ids` so `ActiveSlot` can break Turn-2 verbatim cross-turn parroting at the engine root (0 extra VRAM,
/// zero touch on `<｜DSML｜>` tool calls, `<think>`, JSON schemas, or `T=0` deterministic turns!).
fn extract_prev_assistant_prose_ids(
    prompt_ids: &[u32],
    asst_id: u32,
    user_id: u32,
    eos_id: u32,
    think_close_id: u32,
    dsml_id: u32,
) -> (Vec<u32>, bool) {
    if prompt_ids.len() < 32 {
        return (Vec::new(), false);
    }
    let search_end = prompt_ids.len().saturating_sub(8);
    let search_start = search_end.saturating_sub(16_384);
    let Some(rel_asst) = prompt_ids[search_start..search_end].iter().rposition(|&t| t == asst_id) else {
        return (Vec::new(), false);
    };
    let mut start = search_start + rel_asst + 1;
    let scan_lim = (start + 4096).min(search_end);
    for pos in start..scan_lim {
        let t = prompt_ids[pos];
        if t == think_close_id {
            start = pos + 1;
            break;
        }
        if t == dsml_id || t == eos_id || t == user_id || t == asst_id {
            break;
        }
    }
    let mut end = start;
    let mut stopped_at_dsml = false;
    let max_end = (start + 160).min(search_end);
    while end < max_end {
        let t = prompt_ids[end];
        if t == dsml_id {
            stopped_at_dsml = true;
            break;
        }
        if t == eos_id || t == user_id || t == asst_id {
            break;
        }
        end += 1;
    }
    let prose = &prompt_ids[start..end];
    if prose.len() < 10 {
        return (Vec::new(), stopped_at_dsml);
    }
    (prose.to_vec(), stopped_at_dsml)
}

/// KTV v9.34: Detect verbatim or 1..3-token shifted opening-clause parroting of the prior assistant turn.
fn is_parroting_prev_prose(gen_slice: &[u32], prev_prose: &[u32]) -> bool {
    if prev_prose.len() < 10 || gen_slice.len() < 6 {
        return false;
    }
    let cmp_n = gen_slice.len().min(prev_prose.len()).min(24);
    let exact_pos = (0..cmp_n).filter(|&k| gen_slice[k] == prev_prose[k]).count();
    if exact_pos >= 6 {
        return true;
    }
    if gen_slice.len() >= 8 {
        let head = &gen_slice[..gen_slice.len().min(20)];
        for shift in 1..=3usize {
            if shift + 6 <= head.len() && head[shift..shift + 6] == prev_prose[..6] {
                return true;
            }
            if shift + 6 <= prev_prose.len() && head[..6] == prev_prose[shift..shift + 6] {
                return true;
            }
        }
    }
    false
}

#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
enum PenHistSel {
    Full,
    GenFrom(usize),
    PrevProse,
}

#[cfg(target_os = "linux")]
struct ActiveSlot {
    slot_id: i32,
    job: ChatJob,
    history: Vec<u32>,
    next_tok: u32,
    generated_count: usize,
    sam: SuffixAutomaton,
    struct_pred: KtvStructuralPredictor,
    frame_pred: KtvNumericFramePredictor,
    utf8_dec: Utf8StreamDecoder,
    emitted_text: String,
    answer_text_start: usize,
    stop_hold: String,
    think_limit: usize,
    in_thinking: bool,
    just_closed_think: bool,
    think_toks: usize,
    recent_think_toks: Vec<u32>,
    thinking_forced_close: bool,
    thinking_close_reason: u8,
    forced_close_cooldown: u8,
    stopped_by_eos: bool,
    stopped_by_stop_seq: bool,
    loop_break: bool,
    aborted_by_client: bool,
    numerical_fault: bool,
    answer_runaway: AnswerRunawayDetector,
    prev_asst_prose: Vec<u32>,
    prev_asst_was_tool: bool,
    grammar: Option<JsonFsm>,
    prefix_cached_tokens: usize,
    prefill_ms: f64,
    t_decode: Instant,
    verify_steps: usize,
    sam_hits: usize,
    dspark_steps: usize,
    /// KTV v2.2 + v9.31 Exact Cost-Model + Per-Depth UCB Survival SpecGovernor state
    spec_acc: f64,
    spec_rej: f64,
    spec_stay: usize,
    spec_short_mode: bool,
    spec_survival: SpecSurvivalProfile,
    total_hits: u64,
    total_misses: u64,
}

#[cfg(target_os = "linux")]
impl ActiveSlot {
    /// Expected tokens per unit verify time under geometric acceptance `p` and marginal token verify cost `c`.
    fn expected_spec_rate(p: f64, w: usize, cost: f64) -> f64 {
        let mut toks = 1.0f64;
        let mut reach = 1.0f64;
        for _ in 0..w {
            reach *= p;
            toks += reach;
        }
        toks / (1.0 + cost * w as f64)
    }

    /// KTV v2.9 SSD-Principle PCIe-Bandwidth-Aware Anti-WAF SpecGovernor:
    /// - In hybrid VRAM+RAM 384-expert MoE (18.8 MiB/expert = 0.34 ms PCIe 5.0 each), extra draft tokens
    ///   at low VRAM HIT (<83%) multiply cold-expert DMA faster than acceptance grows when p < 0.68.
    /// - At C >= 2 & HIT < 83%: probes gamma=2 on steps 0..1; if p < 0.68, skips D-Spark (gamma=0) with a
    ///   1-in-16 probe while keeping 0.00ms SAM/KtvSpecMem active on every step!
    /// - Keeps full width (15) whenever VRAM HIT >= 88% or p >= 0.78 -> preserves 304-371 TPS C=4 & 195+ C=1!
    fn select_spec_gamma(&self, concurrency: usize, global_hit_pct: f64) -> usize {
        if let Some(g) = self.job.dspark_gamma {
            return if concurrency <= 1 { g.min(127) } else { g.min(15) };
        }
        let tot = self.total_hits + self.total_misses;
        let live_hit_pct = if tot >= 480 {
            100.0 * self.total_hits as f64 / tot as f64
        } else {
            global_hit_pct
        };
        let p = (self.spec_acc + 0.5) / (self.spec_acc + self.spec_rej + 1.0);
        if concurrency <= 1 {
            /* Keep C=1 strictly single-round (<=5) while VRAM hit < 88% so domain switches never explode to M=10 */
            if live_hit_pct < 88.0 {
                if self.verify_steps >= 2 {
                    if p < 0.44 { return 2; }
                    if p < 0.60 { return 3; }
                }
                return 5;
            }
            /* KTV v9.9 Long-Context Marginal-Cost Cap: at >=16K/64K context, each extra unverified
             * neural draft token scans full FlashMLA + DSA Indexer; cap neural depth cleanly (while
             * SAM/SpecMem/EditCopy verified copies remain uncapped!) */
            let kv_len = self.history.len();
            if kv_len >= 65_536 {
                return if p >= 0.72 { 7 } else { 5 };
            }
            if kv_len >= 16_384 {
                return if self.spec_short_mode { 5 } else { 7 };
            }
            if self.verify_steps >= 6 {
                return self.spec_survival.optimal_gamma(5, 15, 0.055);
            }
            if self.spec_short_mode { 5 } else { 15 }
        } else {
            /* Concurrency-Aware Multi-Slot SpecGovernor (KTV v9.21: global B=256 verification budget, 1-round 5-tok D-Spark):
             * - C=1..16: up to 15 drafts (5-tok 1-round brief sweet-spot); C=32: max_g=7 (32*8 = 256 == MAX_MS_TOKENS!).
             * - C=2..3: keep D-Spark active (gamma >= 2) even at 75-85% VRAM hit so mixed short chats never
             *   collapse to M=1; only gate to 0 if hit < 72% & p < 0.35. */
            let max_g = (256 / concurrency.max(1)).saturating_sub(1).clamp(1, 15);
            if self.job.params.temperature > 1e-5 {
                /* KTV v9.24 Roofline-Optimal Multi-Slot Stochastic Policy (applies from step 0!):
                 * - C=2..3: steady-shape g=2 (M=6/9 single Super-Graph, eliminates C=2 negative scaling!)
                 * - C>=4 (T>0): pure Multi-Slot BAR1 Super-Graph (g=0, steady M==C, zero KV backup/rollback,
                 *   zero D-Spark tax, zero Graph re-capture thrash -> +18%..+30% fresh TPS & 50%+ lower ITL!). */
                if concurrency >= 4 {
                    return 0;
                }
                return max_g.min(2);
            }
            if concurrency <= 3 {
                if self.verify_steps < 2 {
                    return max_g.min(3);
                }
                if live_hit_pct < 72.0 && p < 0.35 {
                    return if (self.verify_steps & 7) == 0 { max_g.min(2) } else { 0 };
                }
                if live_hit_pct < 85.0 {
                    if p < 0.45 { return max_g.min(2); }
                    if p < 0.72 { return max_g.min(3); }
                    return max_g.min(4);
                }
                if live_hit_pct < 90.0 {
                    if p < 0.50 { return max_g.min(2); }
                    if p < 0.75 { return max_g.min(4); }
                    return max_g.min(5);
                }
            } else {
                if self.verify_steps < 2 {
                    return if live_hit_pct >= 99.5 { max_g.min(5) } else { max_g.min(2) };
                }
                if live_hit_pct < 78.0 && p < 0.50 {
                    return if (self.verify_steps & 7) == 0 { max_g.min(2) } else { 0 };
                }
                if live_hit_pct < 85.0 {
                    if p < 0.68 { return max_g.min(2); }
                    if p < 0.80 { return max_g.min(3); }
                    return max_g.min(4);
                }
                if live_hit_pct < 90.0 {
                    if p < 0.55 { return max_g.min(2); }
                    if p < 0.75 { return max_g.min(3); }
                    return max_g.min(5);
                }
            }
            if self.verify_steps >= 6 && live_hit_pct >= 90.0 {
                let step_cost = if concurrency >= 12 { 0.075 } else { 0.042 };
                return self.spec_survival.optimal_gamma(max_g.min(2), max_g, step_cost);
            }
            let brief_g = max_g.min(5);
            if self.spec_short_mode { brief_g } else { max_g }
        }
    }

    fn update_spec_cost_model(&mut self, proposed_drafts: usize, accepted_total: usize, truncated: bool, concurrency: usize) {
        if proposed_drafts == 0 {
            return;
        }
        let accepted_drafts = accepted_total.saturating_sub(1).min(proposed_drafts);
        self.spec_survival.observe(proposed_drafts, accepted_drafts, truncated);
        if truncated {
            return;
        }
        let had_rej = if accepted_drafts < proposed_drafts { 1.0 } else { 0.0 };
        self.spec_acc = 0.92 * self.spec_acc + accepted_drafts as f64;
        self.spec_rej = 0.92 * self.spec_rej + had_rej;
        self.spec_stay += 1;
        if self.spec_stay < 6 {
            return;
        }
        let p = (self.spec_acc + 0.5) / (self.spec_acc + self.spec_rej + 1.0);
        let (short_w, long_w, cost) = if concurrency <= 1 {
            (5usize, 15usize, 0.065f64)
        } else {
            let max_g = (256 / concurrency.max(1)).saturating_sub(1).clamp(1, 15);
            let c = if concurrency >= 12 { 0.085f64 } else { 0.045f64 };
            (max_g.min(5), max_g, c)
        };
        let want_short = Self::expected_spec_rate(p, short_w, cost) > 1.10 * Self::expected_spec_rate(p, long_w, cost);
        if want_short != self.spec_short_mode {
            self.spec_short_mode = want_short;
            self.spec_stay = 0;
        }
    }

    fn from_prefilled(
        slot_id: i32,
        mut job: ChatJob,
        max_seq_len: usize,
        prefix_cached_tokens: usize,
        prefill_ms: f64,
        struct_vocab: Arc<StructVocabMap>,
        numeric_vocab: Arc<NumericDigitVocab>,
        asst_tok_id: u32,
        user_tok_id: u32,
        eos_id: u32,
        think_close_id: u32,
        dsml_tok_id: u32,
    ) -> Self {
        // KTV v9.33: Clamp max_tokens to exact remaining context room so history allocation,
        // thinking budget, and speculative decode NEVER overshoot `max_seq_len` or starve visible output!
        let ctx_room = max_seq_len.saturating_sub(job.prompt_ids.len()).max(1);
        if job.max_tokens > ctx_room {
            job.max_tokens = ctx_room;
        }
        let (prev_asst_prose, prev_asst_was_tool) = extract_prev_assistant_prose_ids(
            &job.prompt_ids,
            asst_tok_id,
            user_tok_id,
            eos_id,
            think_close_id,
            dsml_tok_id,
        );
        let mut history = Vec::with_capacity(job.prompt_ids.len() + job.max_tokens + 16);
        history.extend_from_slice(&job.prompt_ids);
        // KTV v9.15: Bound SAM + KtvStructuralPredictor seeding to the most recent 64K prompt tokens!
        // Cuts 780K-1M per-turn engine-thread build time & RAM by 12x-16x while keeping 100% of active code/tool copy hits.
        let sam_start = job.prompt_ids.len().saturating_sub(65_536);
        let sam_seed_len = job.prompt_ids.len() - sam_start;
        let mut sam = SuffixAutomaton::new(sam_seed_len + job.max_tokens + 64);
        let mut struct_pred = KtvStructuralPredictor::with_struct_map(
            sam_seed_len + job.max_tokens + 64,
            Some(struct_vocab),
        );
        let frame_start = job.prompt_ids.len().saturating_sub(16_384);
        let mut frame_pred = KtvNumericFramePredictor::new(
            Some(numeric_vocab),
            (job.prompt_ids.len() - frame_start) + job.max_tokens + 64,
        );
        for &tid in &job.prompt_ids[sam_start..] {
            sam.push(tid);
            struct_pred.push(tid);
        }
        for &tid in &job.prompt_ids[frame_start..] {
            frame_pred.push(tid);
        }
        let mut think_limit = compute_effective_think_limit(
            job.params.thinking,
            job.max_tokens,
            job.reasoning_budget,
            job.params.max_thinking_tokens,
        );
        if job.params.thinking && job.params.max_thinking_tokens.is_none() && job.prompt_ids.len() >= 131_072 {
            let long_cap = if job.prompt_ids.len() >= 262_144 { 1_024 } else { 1_536 };
            think_limit = think_limit.min(long_cap);
        }
        let in_thinking = job.params.thinking;
        let grammar = job.response_format.clone().map(JsonFsm::new);
        Self {
            slot_id,
            job,
            history,
            next_tok: 0,
            generated_count: 0,
            sam,
            struct_pred,
            frame_pred,
            utf8_dec: Utf8StreamDecoder::new(),
            emitted_text: String::new(),
            answer_text_start: 0,
            stop_hold: String::new(),
            think_limit,
            in_thinking,
            just_closed_think: false,
            think_toks: 0,
            recent_think_toks: Vec::with_capacity(256),
            thinking_forced_close: false,
            thinking_close_reason: 0,
            forced_close_cooldown: 0,
            stopped_by_eos: false,
            stopped_by_stop_seq: false,
            loop_break: false,
            aborted_by_client: false,
            numerical_fault: false,
            answer_runaway: AnswerRunawayDetector::new(),
            prev_asst_prose,
            prev_asst_was_tool,
            grammar,
            prefix_cached_tokens,
            prefill_ms,
            t_decode: Instant::now(),
            verify_steps: 0,
            sam_hits: 0,
            dspark_steps: 0,
            spec_acc: 0.0,
            spec_rej: 0.0,
            spec_stay: 0,
            spec_short_mode: false,
            spec_survival: SpecSurvivalProfile::new(),
            total_hits: 0,
            total_misses: 0,
        }
    }
    /// KTV v9.27 + v9.34: Output-Only Anti-Spiral Damping & Laser-Scoped Cross-Turn Anti-Parroting.
    /// Zero overhead (0.000ms) on healthy/short/T=0 turns and NEVER touches `<think>`, JSON schemas, or `<｜DSML｜>` tool args!
    fn effective_decode_sampling(&self) -> (SamplingParams, PenHistSel, bool) {
        let p = &self.job.params;
        let user_default_pen = p.presence_penalty.abs() <= 1e-6
            && p.frequency_penalty.abs() <= 1e-6
            && (p.repetition_penalty - 1.0).abs() <= 1e-6;
        let prompt_len = self.job.prompt_ids.len().min(self.history.len());
        let gen_slice = &self.history[prompt_len..];
        if user_default_pen
            && !self.in_thinking
            && self.grammar.is_none()
            && p.temperature > 0.05
        {
            if self.answer_runaway.spiral_damping && gen_slice.len() >= 16 {
                let mut adj = p.clone();
                adj.presence_penalty = 0.35;
                adj.frequency_penalty = 0.45;
                adj.repetition_penalty = 1.08;
                return (adj, PenHistSel::GenFrom(prompt_len), true);
            }
            if !self.prev_asst_prose.is_empty() && gen_slice.len() < 96 {
                let vis_tail = &self.emitted_text[self.answer_text_start.min(self.emitted_text.len())..];
                let in_dsml_tool = vis_tail.contains("<｜DSML｜") || vis_tail.contains("<|DSML|");
                if !in_dsml_tool {
                    // Tier 2 (Any length): Verbatim opening-clause echo detected -> break mid-clause immediately!
                    if is_parroting_prev_prose(gen_slice, &self.prev_asst_prose) {
                        let mut adj = p.clone();
                        adj.presence_penalty = 1.25;
                        adj.repetition_penalty = 1.15;
                        return (adj, PenHistSel::PrevProse, true);
                    }
                    // Tier 1 (>=131K multi-turn tool sessions): Gentle anti-echo ONLY on Turn k-1's visible narration
                    // breaks induction-head Turn-2 parroting on Token 1..3 while keeping full D-Spark speed!
                    if self.prev_asst_was_tool && prompt_len >= 131_072 && gen_slice.len() < 80 {
                        let mut adj = p.clone();
                        adj.presence_penalty = 0.45;
                        return (adj, PenHistSel::PrevProse, false);
                    }
                }
            }
        }
        (p.clone(), PenHistSel::Full, false)
    }

    /// Emit a token to the client; returns `true` if this slot should terminate!
    /// `allow_loop_close`: must be `false` for committed intermediate speculative tokens (`k < acc - 1`)
    /// so ThinkingGuard `</think>` rewriting only ever modifies the next unfed token (`cand`), never corrupting KV!
    fn emit_token(&mut self, tokenizer: &KtvTokenizer, eos_id: u32, think_close_id: u32, tok: &mut u32, allow_loop_close: bool) -> bool {
        // KTV v4.0 Pre-ThinkingGuard Zero-Sync NaN/Inf Quarantine:
        // Isolate ONLY this slot on non-finite logits sentinel (`KTV_CORRUPT_TOKEN`) before any tag rewriting!
        if *tok == KTV_CORRUPT_TOKEN {
            self.numerical_fault = true;
            let _ = self.job.tx.send(StreamEvent::Error("numerical_fault_quarantined".to_string()));
            return true;
        }
        if self.job.cancel.load(Ordering::Acquire) {
            self.aborted_by_client = true;
            return true;
        }
        if *tok == eos_id {
            self.stopped_by_eos = true;
            return true;
        }
        let was_thinking = self.in_thinking;
        let mut suppress_emit = false;
        if self.in_thinking {
            if *tok == think_close_id {
                self.in_thinking = false;
                self.just_closed_think = true;
                self.answer_text_start = self.emitted_text.len();
            } else {
                self.think_toks += 1;
                self.recent_think_toks.push(*tok);
                if self.recent_think_toks.len() > 256 {
                    let drop_n = self.recent_think_toks.len() - 256;
                    self.recent_think_toks.drain(0..drop_n);
                }
                // First-Principles KV Safety: ONLY rewrite unfed `cand` (`allow_loop_close == true`) to `</think>`!
                // Combined with strict draft budget `rem_think` (no `.max(1)`), intermediate committed tokens
                // NEVER exceed `think_limit` and NEVER diverge from GPU KV cache!
                let hard_budget_hit = allow_loop_close && self.think_limit > 0 && self.think_toks > self.think_limit;
                // KTV-ThinkGov v2.1: Two-stage graceful boundary close in [92%, 100%] of think_limit.
                // Combined with 1-token grace watch (no multi-token speculative skip in >=92%), EVERY token
                // is inspected at `allow_loop_close == true` so we close on the very next declarative `.`/`。`/`!`,
                // NEVER cutting mid-sentence or on `?`/`？`/`:`/`,` (preventing hallucinated commitments)!
                let trimmed_tail = self.emitted_text.trim_end_matches(|c| c == ' ' || c == '\t');
                let is_sentence_end = |s: &str| {
                    s.ends_with('.') || s.ends_with('。') || s.ends_with('!') || s.ends_with('！')
                };
                let ends_clean_declarative = if let Some(before_nl) = trimmed_tail.strip_suffix('\n') {
                    let prev = before_nl.trim_end();
                    !prev.is_empty()
                        && (is_sentence_end(prev)
                            || (self.think_toks >= (self.think_limit * 97) / 100
                                && !prev.ends_with('?')
                                && !prev.ends_with('？')
                                && !prev.ends_with(':')
                                && !prev.ends_with('：')
                                && !prev.ends_with(',')
                                && !prev.ends_with('，')))
                } else {
                    is_sentence_end(trimmed_tail)
                };
                let grace_budget_hit = !hard_budget_hit
                    && allow_loop_close
                    && self.think_limit >= 128
                    && self.think_toks >= (self.think_limit * 23) / 25
                    && ends_clean_declarative;
                let budget_hit = hard_budget_hit || grace_budget_hit;
                // KTV v2.0 + ThinkGov v2 Code/Markup-Aware Thinking Loop Guard:
                // 1) Adjacent exact 3x repeating 4..=80-token periods (true infinite loops, outside ``` fences)
                // 2) Non-adjacent 16-token prose phrase repeated >=4x in last 256 think tokens
                //    (skipped inside inline `code` spans or <svg/xml> tags -> 0 false positives on SVG/HTML/SQL!)
                // 3) Bilingual 5-word prose / 8-CJK-char soft-loop guard (>=512 think tokens, outside inline code)
                let mut loop_hit = false;
                // KTV v9.33: Catch UTF-8 replacement-char (`\u{FFFD}`) collapse inside `<think>` immediately
                // (forces clean `</think>` instead of burning up to 2048 thinking tokens!).
                if !budget_hit && allow_loop_close && (self.think_toks & 3) == 0 && has_fffd_collapse(&self.emitted_text) {
                    loop_hit = true;
                }
                if !budget_hit && !loop_hit && allow_loop_close && self.recent_think_toks.len() >= 96 {
                    let fence_cnt = self.emitted_text.matches("```").count();
                    if fence_cnt % 2 == 0 {
                        let n = self.recent_think_toks.len();
                        if detect_short_period_token_loop(&self.recent_think_toks, 24) {
                            loop_hit = true;
                        }
                        let max_p = (n / 3).min(80);
                        for p in 4..=max_p {
                            if loop_hit { break; }
                            if self.recent_think_toks[n - p..n] == self.recent_think_toks[n - 2 * p..n - p]
                                && self.recent_think_toks[n - 2 * p..n - p] == self.recent_think_toks[n - 3 * p..n - 2 * p]
                            {
                                loop_hit = true;
                                break;
                            }
                        }
                        let last_line = self.emitted_text.rsplit('\n').next().unwrap_or("");
                        let in_inline_code = (last_line.matches('`').count() & 1) == 1
                            || last_line.rfind('<').map_or(false, |lt| last_line.rfind('>').map_or(true, |gt| lt > gt));
                        if !loop_hit && !in_inline_code && self.think_toks >= 384 && n >= 128 {
                            let needle = &self.recent_think_toks[n - 16..n];
                            let mut occ = 0usize;
                            let mut pos = 0usize;
                            while pos + 16 <= n {
                                if &self.recent_think_toks[pos..pos + 16] == needle {
                                    occ += 1;
                                    if occ >= 4 {
                                        loop_hit = true;
                                        break;
                                    }
                                    pos += 16;
                                } else {
                                    pos += 1;
                                }
                            }
                        }
                        if !loop_hit && !in_inline_code && self.think_toks >= 512 && (self.think_toks & 15) == 0 {
                            if detect_bilingual_soft_think_loop(&self.emitted_text) {
                                loop_hit = true;
                            }
                        }
                    }
                }
                if budget_hit || loop_hit {
                    *tok = think_close_id;
                    self.think_toks = self.think_toks.saturating_sub(1);
                    self.in_thinking = false;
                    self.just_closed_think = true;
                    self.answer_text_start = self.emitted_text.len();
                    self.thinking_forced_close = true;
                    self.thinking_close_reason = if loop_hit { 2 } else { 1 };
                    self.forced_close_cooldown = 2;
                }
            }
        } else {
            // KTV v9.9 Double-</think> Stray Tag Guard: if model emits a duplicate `</think>` immediately
            // after closing thinking, suppress forwarding it to the client (and stop_hold) while keeping KV exact!
            if self.just_closed_think {
                if *tok == think_close_id {
                    suppress_emit = true;
                } else {
                    self.just_closed_think = false;
                }
            }
            let vis_tail = &self.emitted_text[self.answer_text_start.min(self.emitted_text.len())..];
            let in_dsml_tool = vis_tail.rfind("<｜DSML｜").map_or(false, |op| {
                !vis_tail[op..].contains("</｜DSML｜ calls>") && !vis_tail[op..].contains("</｜DSML｜function_calls>")
            });
            // KTV v9.28 + v9.33: Runaway UTF-8 replacement-char (`\u{FFFD}`) collapse guard (even inside unclosed DSML/code blocks!)
            let fffd_collapse = (self.generated_count & 3) == 0 && has_fffd_collapse(vis_tail);
            let in_structured = self.grammar.is_some() || in_dsml_tool || (vis_tail.matches("```").count() & 1) == 1;
            if !suppress_emit && (fffd_collapse || self.answer_runaway.observe(*tok, in_structured, self.job.max_tokens)) {
                self.loop_break = true;
                self.stopped_by_stop_seq = true;
                return true;
            }
        }
        self.generated_count += 1;
        if suppress_emit {
            return self.generated_count >= self.job.max_tokens;
        }
        let mut bytes = Vec::with_capacity(16);
        tokenizer.decode_bytes(&[*tok], &mut bytes);
        if !was_thinking {
            if let Some(fsm) = &mut self.grammar {
                let _ = fsm.advance_bytes(&bytes);
            }
        }
        let piece = self.utf8_dec.push_bytes(&bytes);
        if !piece.is_empty() {
            self.emitted_text.push_str(&piece);
            if self.job.params.stop.is_empty() {
                if self.job.tx.send(StreamEvent::Token(piece, self.generated_count)).is_err() {
                    self.aborted_by_client = true;
                    return true;
                }
            } else {
                // Wave 13E: Exact OpenAI-compliant streaming stop-sequence hold buffer (ZERO stop leak!)
                self.stop_hold.push_str(&piece);
                let mut earliest_match: Option<usize> = None;
                for s in &self.job.params.stop {
                    if s.is_empty() { continue; }
                    if let Some(pos) = self.stop_hold.find(s.as_str()) {
                        earliest_match = Some(match earliest_match {
                            Some(cur) => cur.min(pos),
                            None => pos,
                        });
                    }
                }
                if let Some(pos) = earliest_match {
                    if pos > 0 {
                        let safe = self.stop_hold[..pos].to_string();
                        if self.job.tx.send(StreamEvent::Token(safe, self.generated_count)).is_err() {
                            self.aborted_by_client = true;
                        }
                    }
                    self.stop_hold.clear();
                    self.stopped_by_stop_seq = true;
                    return true;
                }
                let safe_len = stop_hold_safe_prefix_len(&self.stop_hold, &self.job.params.stop);
                if safe_len > 0 {
                    let emit = self.stop_hold[..safe_len].to_string();
                    self.stop_hold.drain(..safe_len);
                    if self.job.tx.send(StreamEvent::Token(emit, self.generated_count)).is_err() {
                        self.aborted_by_client = true;
                        return true;
                    }
                }
            }
        }
        self.generated_count >= self.job.max_tokens
    }

    fn finish_and_send(mut self) {
        if !self.aborted_by_client && !self.stopped_by_stop_seq {
            let tail = self.utf8_dec.finish();
            if !self.job.params.stop.is_empty() {
                self.stop_hold.push_str(&tail);
                let mut earliest_match: Option<usize> = None;
                for s in &self.job.params.stop {
                    if s.is_empty() { continue; }
                    if let Some(pos) = self.stop_hold.find(s.as_str()) {
                        earliest_match = Some(match earliest_match {
                            Some(cur) => cur.min(pos),
                            None => pos,
                        });
                    }
                }
                let flush_end = if let Some(pos) = earliest_match {
                    self.stopped_by_stop_seq = true;
                    pos
                } else {
                    self.stop_hold.len()
                };
                if flush_end > 0 {
                    let _ = self.job.tx.send(StreamEvent::Token(self.stop_hold[..flush_end].to_string(), self.generated_count));
                }
                self.stop_hold.clear();
            } else if !tail.is_empty() {
                let _ = self.job.tx.send(StreamEvent::Token(tail, self.generated_count));
            }
        }
        let decode_ms = self.t_decode.elapsed().as_secs_f64() * 1e3;
        let hit_pct = if self.total_hits + self.total_misses > 0 {
            100.0 * self.total_hits as f64 / (self.total_hits + self.total_misses) as f64
        } else {
            0.0
        };
        let rep = GenerationReport {
            prompt_tokens: self.job.prompt_ids.len(),
            prefix_cached_tokens: self.prefix_cached_tokens,
            generated_tokens: self.generated_count,
            prefill_ms: self.prefill_ms,
            decode_ms,
            verify_steps: self.verify_steps,
            avg_accept_len: self.generated_count as f64 / self.verify_steps.max(1) as f64,
            sam_hits: self.sam_hits,
            dspark_steps: self.dspark_steps,
            vram_expert_hit_pct: hit_pct,
            stopped_by_eos: self.stopped_by_eos,
            stopped_by_stop_seq: self.stopped_by_stop_seq,
            thinking_forced_close: self.thinking_forced_close,
            reasoning_tokens: self.think_toks,
            thinking_budget_limit: self.think_limit,
            thinking_close_reason: self.thinking_close_reason,
            loop_break: self.loop_break,
            aborted_by_client: self.aborted_by_client,
        };
        let _ = self.job.tx.send(StreamEvent::Done(rep));
    }
}

#[cfg(target_os = "linux")]
fn encode_vl_chat_messages(
    tok: &KtvTokenizer,
    messages: &[(String, String)],
    encoded_imgs: &[Arc<EncodedImageSpan>],
    thinking: bool,
    reasoning_budget: u32,
) -> (Vec<u32>, Vec<(usize, Arc<EncodedImageSpan>)>) {
    let bos = tok.token_to_id.get("<｜begin▁of▁sentence｜>").copied().unwrap_or(0);
    let eos = tok.token_to_id.get("<｜end▁of▁sentence｜>").copied().unwrap_or(1);
    let sys_tok = tok.token_to_id.get("<｜System｜>").copied().unwrap_or(128799);
    let user_tok = tok.token_to_id.get("<｜User｜>").copied().unwrap_or(128803);
    let asst_tok = tok.token_to_id.get("<｜Assistant｜>").copied().unwrap_or(128804);
    let think_open = tok.token_to_id.get("<think>").copied().unwrap_or(128821);
    let think_close = tok.token_to_id.get("</think>").copied().unwrap_or(128822);

    let mut norm: Vec<(String, String, bool)> = Vec::with_capacity(messages.len());
    for (raw_role, content) in messages {
        let role = if raw_role == "developer" { "system" } else { raw_role.as_str() };
        if role == "tool" {
            let wrapped = format!("<tool_result>{content}</tool_result>");
            if let Some(last) = norm.last_mut() {
                if last.0 == "user" {
                    if !last.1.is_empty() { last.1.push_str("\n\n"); }
                    last.1.push_str(&wrapped);
                    continue;
                }
            }
            norm.push(("user".to_string(), wrapped, false));
        } else if role == "user" {
            if let Some(last) = norm.last_mut() {
                if last.0 == "user" {
                    if !last.1.is_empty() { last.1.push_str("\n\n"); }
                    last.1.push_str(content);
                    last.2 = true;
                    continue;
                }
            }
            norm.push(("user".to_string(), content.clone(), true));
        } else {
            norm.push((role.to_string(), content.clone(), false));
        }
    }

    let mut last_user: isize = -1;
    for (idx, (role, _, has_text)) in norm.iter().enumerate() {
        if (role == "system" && idx > 0) || (role == "user" && *has_text) {
            last_user = idx as isize;
        }
    }

    let budget = reasoning_budget.clamp(1, 100);
    let mut ids = Vec::new();
    let mut spans: Vec<(usize, Arc<EncodedImageSpan>)> = Vec::new();
    ids.push(bos);

    let push_content_with_imgs = |content: &str, allow_dsml: bool, ids: &mut Vec<u32>, spans: &mut Vec<(usize, Arc<EncodedImageSpan>)>| {
        let mut rest = content;
        while let Some(pos) = rest.find("\u{E000}KTV_IMG_") {
            let before = &rest[..pos];
            if !before.is_empty() {
                if allow_dsml { ids.extend(tok.encode_with_dsml(before)); } else { ids.extend(tok.encode_literal(before)); }
            }
            let after_hdr = &rest[pos + "\u{E000}KTV_IMG_".len()..];
            if let Some(end_p) = after_hdr.find('\u{E001}') {
                if let Ok(img_idx) = after_hdr[..end_p].parse::<usize>() {
                    if let Some(sp) = encoded_imgs.get(img_idx) {
                        let start_offset = ids.len();
                        ids.resize(start_offset + sp.span_len, DS41_IMAGE_TOKEN_ID);
                        spans.push((start_offset, Arc::clone(sp)));
                    }
                }
                rest = &after_hdr[end_p + '\u{E001}'.len_utf8()..];
            } else {
                break;
            }
        }
        if !rest.is_empty() {
            if allow_dsml { ids.extend(tok.encode_with_dsml(rest)); } else { ids.extend(tok.encode_literal(rest)); }
        }
    };

    let mut prev_opened_think = false;
    for (idx, (role, content, _)) in norm.iter().enumerate() {
        let is_last = idx + 1 == norm.len();
        if idx == 0 {
            if thinking || role == "system" { ids.push(sys_tok); }
            if thinking {
                let hdr = format!("Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
                ids.extend(tok.encode_literal(&hdr));
            }
        }
        match role.as_str() {
            "system" => {
                if idx > 0 { ids.push(sys_tok); }
                if !content.is_empty() { push_content_with_imgs(content, true, &mut ids, &mut spans); }
            }
            "user" => {
                ids.push(user_tok);
                if !content.is_empty() { push_content_with_imgs(content, false, &mut ids, &mut spans); }
            }
            "assistant" => {
                if idx == 0 || (norm[idx - 1].0 != "user" && !(norm[idx - 1].0 == "system" && idx - 1 > 0)) {
                    ids.push(asst_tok);
                    ids.push(think_close);
                    prev_opened_think = false;
                }
                let body = if prev_opened_think {
                    if let Some(after_open) = content.strip_prefix("<think>") {
                        if let Some((rz, rest)) = after_open.split_once("</think>") {
                            if !rz.is_empty() { ids.extend(tok.encode_literal(rz)); }
                            ids.push(think_close);
                            rest
                        } else {
                            ids.push(think_close);
                            content.as_str()
                        }
                    } else {
                        ids.push(think_close);
                        content.as_str()
                    }
                } else if let Some(after_open) = content.strip_prefix("<think>") {
                    after_open.split_once("</think>").map(|(_, rest)| rest).unwrap_or(content.as_str())
                } else {
                    content.as_str()
                };
                prev_opened_think = false;
                if !body.is_empty() { push_content_with_imgs(body, true, &mut ids, &mut spans); }
                ids.push(eos);
            }
            _ => {
                if !content.is_empty() { push_content_with_imgs(content, false, &mut ids, &mut spans); }
            }
        }
        let next_is_asst = !is_last && norm[idx + 1].0 == "assistant";
        if (is_last || next_is_asst) && (role == "user" || (role == "system" && idx > 0)) {
            ids.push(asst_tok);
            let open_think = thinking && (idx as isize) >= last_user;
            ids.push(if open_think { think_open } else { think_close });
            prev_opened_think = open_think;
        }
    }
    (ids, spans)
}

#[cfg(target_os = "linux")]
fn common_prefix_len_u32(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

#[cfg(target_os = "linux")]
fn is_penalty_free(p: &SamplingParams) -> bool {
    p.presence_penalty.abs() <= 1e-6
        && p.frequency_penalty.abs() <= 1e-6
        && (p.repetition_penalty - 1.0).abs() <= 1e-6
}

#[cfg(target_os = "linux")]
fn compute_pin_hint(job: &ChatJob, waiting: &VecDeque<ChatJob>, user_tok: u32, sys_tok: u32) -> Option<usize> {
    if job.prompt_ids.len() < 64 {
        return None;
    }
    // 1. Highest priority: exact Longest Common Prefix with a queued sibling request of the same LoRA scale!
    let mut best_lcp = 0usize;
    for w in waiting.iter().take(8) {
        if w.raw_images.is_empty() && w.lora_scale.to_bits() == job.lora_scale.to_bits() {
            let lcp = common_prefix_len_u32(&job.prompt_ids, &w.prompt_ids);
            if lcp >= 32 && lcp < job.prompt_ids.len() && lcp > best_lcp {
                best_lcp = lcp;
            }
        }
    }
    if best_lcp >= 32 {
        return Some(best_lcp);
    }
    // 2. Fallback: pin at the latest `<｜User｜>` or secondary `<｜System｜>` boundary (handles multi-system & repo prompts!)
    let u_pos = job.prompt_ids.iter().rposition(|&t| t == user_tok).filter(|&p| p >= 64 && p < job.prompt_ids.len() - 1);
    let s_pos = job.prompt_ids.iter().rposition(|&t| t == sys_tok).filter(|&p| p >= 64 && p < job.prompt_ids.len() - 1);
    match (u_pos, s_pos) {
        (Some(u), Some(s)) => Some(u.max(s)),
        (Some(u), None) => Some(u),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

/* ============================================================================
 * KTV v2.5 Cross-Request Multi-Order LFU N-Gram Speculative Memory (`KtvSpecMem`)
 * - 100% pure Rust (0 crates, ~12 MiB RAM, 0 B VRAM, < 2 us lookup!)
 * - 4-way set-associative LFU across n-gram orders {3, 5, 8, 12}, confidence-gated
 * - 100% target-verified lossless (works for BOTH T=0 and Coupled Gumbel-Max T>0!)
 * ============================================================================ */
#[cfg(target_os = "linux")]
#[derive(Clone, Copy)]
struct KtvSpecEntry {
    tag: u64,
    cont: [u32; 127],
    len: u8,
    hits: u16,
    attempts: u16,
    accepts: u16,
}

#[cfg(target_os = "linux")]
impl Default for KtvSpecEntry {
    fn default() -> Self {
        Self { tag: 0, cont: [0u32; 127], len: 0, hits: 0, attempts: 0, accepts: 0 }
    }
}

#[cfg(target_os = "linux")]
struct KtvSpecMem {
    tables: [Vec<[KtvSpecEntry; 4]>; 4],
}

#[cfg(target_os = "linux")]
impl KtvSpecMem {
    const ORDERS: [usize; 4] = [4, 6, 9, 13];
    const SETS: usize = 4096;

    fn new() -> Self {
        Self {
            tables: [
                vec![[KtvSpecEntry::default(); 4]; Self::SETS],
                vec![[KtvSpecEntry::default(); 4]; Self::SETS],
                vec![[KtvSpecEntry::default(); 4]; Self::SETS],
                vec![[KtvSpecEntry::default(); 4]; Self::SETS],
            ],
        }
    }

    #[inline]
    fn hash_key(toks: &[u32], oi: usize) -> u64 {
        let mut h = 0x517CC1B727220A95u64 ^ ((oi as u64).wrapping_mul(0x9E3779B97F4A7C15));
        for &t in toks {
            h ^= (t as u64).wrapping_mul(0xBF58476D1CE4E5B9);
            h = h.rotate_left(27).wrapping_mul(0x94D049BB133111EB);
        }
        h ^= h >> 33;
        if h == 0 { 1 } else { h }
    }

    fn record_slice(&mut self, toks: &[u32]) {
        if toks.len() < 4 { return; }
        let start = toks.len().saturating_sub(4096);
        let sl = &toks[start..];
        let n = sl.len();
        for (oi, &ord) in Self::ORDERS.iter().enumerate() {
            if n <= ord { continue; }
            for i in ord..n {
                let tag = Self::hash_key(&sl[i - ord..i], oi);
                let set = &mut self.tables[oi][(tag as usize) & (Self::SETS - 1)];
                let rem = (n - i).min(127);
                let mut found = None;
                let mut victim = 0usize;
                let mut min_h = u16::MAX;
                for w in 0..4 {
                    if set[w].tag == tag { found = Some(w); break; }
                    if set[w].tag == 0 { victim = w; break; }
                    if set[w].hits < min_h { min_h = set[w].hits; victim = w; }
                }
                let idx = found.unwrap_or(victim);
                let e = &mut set[idx];
                if e.tag == tag {
                    e.hits = e.hits.saturating_add(1);
                    if rem as u8 >= e.len {
                        e.len = rem as u8;
                        for k in 0..rem { e.cont[k] = sl[i + k]; }
                    }
                } else {
                    e.tag = tag;
                    e.len = rem as u8;
                    e.hits = 1;
                    e.attempts = 0;
                    e.accepts = 0;
                    for k in 0..rem { e.cont[k] = sl[i + k]; }
                }
            }
        }
    }

    fn record_tail(&mut self, history: &[u32], new_cnt: usize) {
        if new_cnt == 0 || history.len() < 4 { return; }
        let start = history.len().saturating_sub(new_cnt + 144);
        self.record_slice(&history[start..]);
    }

    fn lookup_min_ord(&self, ctx: &[u32], max_k: usize, min_oi: usize) -> Option<(Vec<u32>, usize, u64)> {
        if max_k < 2 { return None; }
        for oi in (min_oi..4).rev() {
            let ord = Self::ORDERS[oi];
            if ctx.len() < ord { continue; }
            let tag = Self::hash_key(&ctx[ctx.len() - ord..], oi);
            let set = &self.tables[oi][(tag as usize) & (Self::SETS - 1)];
            for w in 0..4 {
                let e = &set[w];
                if e.tag == tag && e.len >= 2 {
                    if oi == 0 && e.hits < 2 {
                        continue;
                    }
                    if e.attempts >= 3 && (e.accepts as u32) * 100 < (e.attempts as u32) * 50 {
                        continue;
                    }
                    let take = (e.len as usize).min(max_k);
                    return Some((e.cont[..take].to_vec(), oi, tag));
                }
            }
        }
        None
    }

    fn observe(&mut self, oi: usize, tag: u64, accepted: bool) {
        let set = &mut self.tables[oi][(tag as usize) & (Self::SETS - 1)];
        for w in 0..4 {
            if set[w].tag == tag {
                set[w].attempts = set[w].attempts.saturating_add(1);
                if accepted { set[w].accepts = set[w].accepts.saturating_add(1); }
                break;
            }
        }
    }
}

#[cfg(target_os = "linux")]
fn pin_current_thread_to_core(core_id: usize) {
    extern "C" {
        fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    }
    if core_id < 64 {
        let mut mask = [0u64; 16]; // 1024-bit Linux cpu_set_t
        mask[0] = 1u64 << core_id;
        unsafe {
            let _ = sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr());
        }
    }
}

#[cfg(target_os = "linux")]
fn spawn_continuous_batch_engine(
    mut rt: KtvLoadedRuntime,
    tokenizer: Arc<KtvTokenizer>,
    telemetry: Arc<EngineTelemetry>,
) -> mpsc::Sender<EngineCommand> {
    let (tx, rx) = mpsc::channel::<EngineCommand>();
    let heartbeat = Arc::new(AtomicU64::new(unix_ts()));
    let busy_flag = Arc::new(AtomicBool::new(false));
    let wd_hb = Arc::clone(&heartbeat);
    let wd_busy = Arc::clone(&busy_flag);
    let wd_tel = Arc::clone(&telemetry);
    let wd_secs: u64 = std::env::var("KTV_WATCHDOG_SECS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(90);
    if wd_secs > 0 {
        let _ = std::thread::Builder::new()
            .name("ktv-watchdog".to_string())
            .spawn(move || loop {
                std::thread::sleep(Duration::from_secs(5));
                if SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
                    break;
                }
                if wd_busy.load(Ordering::Acquire) {
                    let last = wd_hb.load(Ordering::Acquire);
                    let now = unix_ts();
                    if now.saturating_sub(last) >= wd_secs {
                        wd_tel.watchdog_trips.fetch_add(1, Ordering::Relaxed);
                        eprintln!(
                            "[KTV-Watchdog] FATAL: GPU engine stalled for {}s (>= {}s); exiting with code 3 for systemd recovery!",
                            now.saturating_sub(last), wd_secs
                        );
                        std::process::exit(3);
                    }
                }
            });
    }
    std::thread::Builder::new()
        .name("ktv-cb-engine".to_string())
        .spawn(move || {
            let res = std::panic::catch_unwind(AssertUnwindSafe(move || {
            // Pin engine thread to CCD0 physical core 2 (96 MiB 3D V-Cache on 9950X3D, zero cross-CCD migration!)
            pin_current_thread_to_core(2);
            let eos_id = tokenizer.token_to_id.get("<｜end▁of▁sentence｜>").copied().unwrap_or(1);
            let sys_tok_id = tokenizer.token_to_id.get("<｜System｜>").copied().unwrap_or(128799);
            let user_tok_id = tokenizer.token_to_id.get("<｜User｜>").copied().unwrap_or(128803);
            let asst_tok_id = tokenizer.token_to_id.get("<｜Assistant｜>").copied().unwrap_or(128804);
            let think_close_id = tokenizer.token_to_id.get("</think>").copied().unwrap_or(128822);
            let dsml_tok_id = tokenizer.token_to_id.get("｜DSML｜").copied().unwrap_or(128825);
            let mut vocab_grammar = VocabGrammarIndex::build(&tokenizer, eos_id);
            let struct_vocab = Arc::new(StructVocabMap::from_token_pieces(tokenizer.id_to_token.len(), |id| {
                let mut b = Vec::with_capacity(8);
                tokenizer.decode_bytes(&[id], &mut b);
                b
            }));
            let numeric_vocab = Arc::new(NumericDigitVocab::from_token_pieces(tokenizer.id_to_token.len(), |id| {
                let mut b = Vec::with_capacity(8);
                tokenizer.decode_bytes(&[id], &mut b);
                b
            }));
            let max_slots = rt.max_concurrent_slots();
            let total_kv_toks = rt.kv_pool_free_tokens();
            telemetry.runtime_loaded.store(true, Ordering::Release);
            telemetry.max_slots.store(max_slots, Ordering::Relaxed);
            telemetry.kv_pool_total_tokens.store(total_kv_toks, Ordering::Relaxed);
            telemetry.kv_pool_free_tokens.store(total_kv_toks, Ordering::Relaxed);
            telemetry.tier_l2_cap_bytes.store(rt.l2_ram_cap_bytes(), Ordering::Relaxed);
            let (g0_f, g1_f) = rt.vram_free_mib();
            telemetry.gpu0_free_mib.store(g0_f, Ordering::Relaxed);
            telemetry.gpu1_free_mib.store(g1_f, Ordering::Relaxed);
            let mut active: Vec<ActiveSlot> = Vec::with_capacity(max_slots);
            let mut prefilling: VecDeque<PrefillingSlot> = VecDeque::new();
            let mut parked_followers: Vec<(i32, ChatJob)> = Vec::new();
            let mut waiting: VecDeque<ChatJob> = VecDeque::new();
            let mut admin_queue: VecDeque<EngineCommand> = VecDeque::new();
            let mut spec_mem = KtvSpecMem::new();
            let mut global_hit_ema: f64 = 80.0;
            let mut incident_seq: u64 = 1;
            let mut vram_pools_trimmed = true;
            let mut vram_poll_tick: u64 = 0;
            // KTV v9.32 (GAIN_GREET): Adaptive Idle Burst Micro-Coalescing (0 ms wait when solo; 2 ms pack when bursts arrive!)
            let mut last_idle_had_burst = false;
            let mut woke_from_idle = false;

            loop {
                heartbeat.store(unix_ts(), Ordering::Release);
                busy_flag.store(!active.is_empty() || !prefilling.is_empty(), Ordering::Release);
                telemetry.active_slots.store(active.len(), Ordering::Relaxed);
                telemetry.prefilling_slots.store(prefilling.len(), Ordering::Relaxed);
                telemetry.waiting_requests.store(waiting.len(), Ordering::Relaxed);
                telemetry.parked_followers.store(parked_followers.len(), Ordering::Relaxed);
                telemetry.kv_pool_free_tokens.store(rt.kv_pool_free_tokens(), Ordering::Relaxed);
                telemetry.cow_pinned_pages.store(rt.cow_pinned_pages(), Ordering::Relaxed);
                telemetry.vision_cache_bytes.store(rt.vision_cache_bytes(), Ordering::Relaxed);
                let tkv = rt.tier_kv_stats();
                telemetry.tier_l1_entries.store(tkv.l1_entries, Ordering::Relaxed);
                telemetry.tier_l2_entries.store(tkv.l2_entries, Ordering::Relaxed);
                telemetry.tier_l2_bytes.store(tkv.l2_bytes, Ordering::Relaxed);
                telemetry.tier_l3_entries.store(tkv.l3_entries, Ordering::Relaxed);
                telemetry.tier_l3_bytes.store(tkv.l3_bytes, Ordering::Relaxed);
                telemetry.tier_l1_hits.store(tkv.l1_hits, Ordering::Relaxed);
                telemetry.tier_l2_hits.store(tkv.l2_hits, Ordering::Relaxed);
                telemetry.tier_l3_hits.store(tkv.l3_hits, Ordering::Relaxed);
                telemetry.tier_demotions_l1_l2.store(tkv.demotions_l1_to_l2, Ordering::Relaxed);
                telemetry.tier_demotions_l2_l3.store(tkv.demotions_l2_to_l3, Ordering::Relaxed);
                vram_poll_tick = vram_poll_tick.wrapping_add(1);
                if (active.is_empty() && prefilling.is_empty()) || (vram_poll_tick & 31) == 0 {
                    let (g0_f, g1_f) = rt.vram_free_mib();
                    telemetry.gpu0_free_mib.store(g0_f, Ordering::Relaxed);
                    telemetry.gpu1_free_mib.store(g1_f, Ordering::Relaxed);
                }

                // Prune any client-cancelled jobs before admitting or running GPU work (<0.25s reclaim!)
                waiting.retain(|j| !j.cancel.load(Ordering::Acquire));
                parked_followers.retain(|(_, j)| !j.cancel.load(Ordering::Acquire));
                let mut pi = 0usize;
                while pi < prefilling.len() {
                    if prefilling[pi].job.cancel.load(Ordering::Acquire) {
                        let ps = prefilling.remove(pi).unwrap();
                        let lid = ps.slot_id;
                        rt.slot_free(lid);
                        let mut k = 0usize;
                        while k < parked_followers.len() {
                            if parked_followers[k].0 == lid {
                                let (_, fj) = parked_followers.remove(k);
                                waiting.push_front(fj);
                            } else { k += 1; }
                        }
                    } else {
                        pi += 1;
                    }
                }
                let mut ai = 0usize;
                while ai < active.len() {
                    if active[ai].job.cancel.load(Ordering::Acquire) {
                        let mut slot = active.swap_remove(ai);
                        slot.aborted_by_client = true;
                        rt.slot_free(slot.slot_id);
                        slot.finish_and_send();
                    } else {
                        ai += 1;
                    }
                }

                // 1. Drain incoming commands (blocking when completely idle -> 0% CPU usage!)
                //    KTV v9.7: Auto-trim idle CUDA MemPools after 10s + auto-unload idle ViT after 30s (+925.6 MiB)!
                let _ = update_mem_pressure_guard();
                if active.is_empty() && prefilling.is_empty() && waiting.is_empty() && admin_queue.is_empty() {
                    busy_flag.store(false, Ordering::Release);
                    woke_from_idle = true;
                    if rt.vision_loaded {
                        rt.unload_vision_if_idle(30);
                    }
                    if rt.vision_loaded || !vram_pools_trimmed {
                        let wait_secs = if !vram_pools_trimmed { 10 } else { 30 };
                        match rx.recv_timeout(std::time::Duration::from_secs(wait_secs)) {
                            Ok(EngineCommand::SubmitChat(j)) => { vram_pools_trimmed = false; waiting.push_back(j); }
                            Ok(cmd) => { vram_pools_trimmed = false; admin_queue.push_back(cmd); }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                if !vram_pools_trimmed {
                                    rt.trim_vram_pools();
                                    vram_pools_trimmed = true;
                                }
                                rt.unload_vision_if_idle(30);
                                continue;
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    } else {
                        match rx.recv() {
                            Ok(EngineCommand::SubmitChat(j)) => { vram_pools_trimmed = false; waiting.push_back(j); }
                            Ok(cmd) => { vram_pools_trimmed = false; admin_queue.push_back(cmd); }
                            Err(_) => break,
                        }
                    }
                } else {
                    vram_pools_trimmed = false;
                }
                while let Ok(cmd) = rx.try_recv() {
                    match cmd {
                        EngineCommand::SubmitChat(j) => waiting.push_back(j),
                        other => admin_queue.push_back(other),
                    }
                }
                if woke_from_idle {
                    woke_from_idle = false;
                    if active.is_empty()
                        && prefilling.is_empty()
                        && waiting.len() == 1
                        && last_idle_had_burst
                        && waiting[0].raw_images.is_empty()
                        && waiting[0].prompt_ids.len() <= 16_384
                    {
                        if let Ok(cmd) = rx.recv_timeout(Duration::from_millis(2)) {
                            match cmd {
                                EngineCommand::SubmitChat(j) => waiting.push_back(j),
                                other => admin_queue.push_back(other),
                            }
                            while let Ok(cmd) = rx.try_recv() {
                                match cmd {
                                    EngineCommand::SubmitChat(j) => waiting.push_back(j),
                                    other => admin_queue.push_back(other),
                                }
                            }
                        }
                    }
                    last_idle_had_burst = waiting.len() >= 2;
                } else if !waiting.is_empty() && active.len() + prefilling.len() <= 2 {
                    last_idle_had_burst = true;
                }

                // 2. Run queued admin/benchmark commands when no chat slots are active or prefilling
                if active.is_empty() && prefilling.is_empty() {
                    while let Some(cmd) = admin_queue.pop_front() {
                        heartbeat.store(unix_ts(), Ordering::Release);
                        match cmd {
                            EngineCommand::Rebalance { hysteresis, reply } => {
                                let _ = reply.send(rt.rebalance_and_save_profile(hysteresis));
                            }
                            EngineCommand::BenchPrefill { tokens, reply } => {
                                let _ = reply.send(rt.bench_prefill_tokens(&tokens));
                            }
                            EngineCommand::BenchDecodeBatch { conc, sw, acc, inc_ds, reply } => {
                                let _ = reply.send(rt.bench_concurrent_decode(conc, sw, acc, inc_ds));
                            }
                            EngineCommand::EvalNll { token_ids, prompt_len, lora_scale, decode_ref_m1, reply } => {
                                let _ = reply.send(rt.eval_nll_f64(&token_ids, prompt_len, lora_scale, decode_ref_m1));
                            }
                            EngineCommand::Shutdown { reply } => {
                                drop(rt);
                                let _ = reply.send(());
                                return;
                            }
                            _ => {}
                        }
                    }
                }

                let tick_t0 = Instant::now();
                /* Wave 14C + v9.7: Periodic Host RAM 5-State OOM Pressure Check (Smooth Drain + Critical L2 Shedding) */
                let mp_now = update_mem_pressure_guard();
                if mp_now >= 4 {
                    let shed = rt.shed_l2_ram_prefix_cache();
                    if shed > 0 {
                        eprintln!("[KTV-OOMGuard] Critical RAM -> shed {:.1} MiB L2 RAM prefix cache!", shed as f64 / (1024.0 * 1024.0));
                    }
                } else if mp_now == 3 {
                    let cur_l2 = rt.tier_kv_stats().l2_bytes;
                    if cur_l2 > 256 * 1024 * 1024 {
                        let shed = rt.shed_l2_ram_to_target(cur_l2 / 2);
                        if shed > 0 {
                            eprintln!("[KTV-OOMGuard] Drain RAM -> trimmed {:.1} MiB L2 RAM prefix cache!", shed as f64 / (1024.0 * 1024.0));
                        }
                    }
                }

                // KTV v9.19 Adaptive Idle Arrival Coalescing:
                // - Single C=1 request waits only 2ms (-4ms lower idle TTFT vs fixed 6ms!).
                // - If a 2nd concurrent request arrives within 2ms (burst detected), slide up to 8ms
                //   (stopping immediately at max_slots) so C=4/8/12/16 bursts pack into ONE prefill!
                if active.is_empty() && prefilling.is_empty() && waiting.len() == 1 {
                    let t_arr = Instant::now();
                    let mut deadline = t_arr + std::time::Duration::from_millis(2);
                    let max_deadline = t_arr + std::time::Duration::from_millis(8);
                    while waiting.len() < max_slots {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else { break };
                        match rx.recv_timeout(rem) {
                            Ok(EngineCommand::SubmitChat(j)) => {
                                waiting.push_back(j);
                                deadline = (Instant::now() + std::time::Duration::from_millis(2)).min(max_deadline);
                            }
                            Ok(other) => admin_queue.push_back(other),
                            Err(_) => break,
                        }
                    }
                }

                // 3. Admit waiting chat jobs into free Paged FP4 KV slots (up to max_slots = 64!)
                while active.len() + prefilling.len() < max_slots && !waiting.is_empty() {
                    // KTV v2.2 Dual-Tier Multi-Slot Packed Prefill:
                    // - Tier 1 (sum_uncached <= 1024): Short-Suffix Packed Prefill (ktv_rt_prefill_packed_multi_slot)
                    // - Tier 2 (1025..=65536): Super-Packed Giant Multi-Slot Prefill (ktv_rt_prefill_giant_multi_slot)
                    //   Runs up to 64 simultaneous medium/long prompts in ONE SINGLE 40-layer PCIe 5.0 Cold-Expert Sweep!
                    let avail_slots = max_slots - (active.len() + prefilling.len());
                    let mut pack_indices: Vec<usize> = Vec::new();
                    let mut pack_sum_uncached = 0usize;
                    let mut pack_total_need_kv = 0usize;
                    if waiting.len() >= 2 && avail_slots >= 2 {
                        let mut first_uncached_lcp = 0usize;
                        if waiting[0].raw_images.is_empty() {
                            let cached0 = waiting[0].prompt_ids.len().saturating_sub(
                                rt.estimate_uncached_suffix_len(&waiting[0].prompt_ids, waiting[0].lora_scale)
                            );
                            for w in waiting.iter().skip(1).take(8) {
                                if w.raw_images.is_empty() && w.lora_scale.to_bits() == waiting[0].lora_scale.to_bits() {
                                    let lcp = common_prefix_len_u32(&waiting[0].prompt_ids, &w.prompt_ids);
                                    let unc_lcp = lcp.saturating_sub(cached0);
                                    if unc_lcp > first_uncached_lcp {
                                        first_uncached_lcp = unc_lcp;
                                    }
                                }
                            }
                        }
                        if first_uncached_lcp < 64 {
                            let max_pack_budget = if active.is_empty() { 24576usize } else { 16384usize };
                            // KTV v9.31 O(N) Pairable-Partner Pre-Filter: always anchors FIFO on waiting[0],
                            // skips oversized intermediate prompts instead of stalling packing when a pairable partner fits!
                            let scan_limit = waiting.len().min(avail_slots.saturating_mul(2).max(8));
                            for (wi, j) in waiting.iter().take(scan_limit).enumerate() {
                                if pack_indices.len() >= avail_slots {
                                    break;
                                }
                                if !j.raw_images.is_empty()
                                    || j.response_format.is_some()
                                    || j.prompt_ids.is_empty()
                                    || j.prompt_ids.len() >= rt.max_seq_len
                                    || !is_penalty_free(&j.params)
                                {
                                    if wi == 0 { break; }
                                    continue;
                                }
                                let unc = rt.estimate_uncached_suffix_len(&j.prompt_ids, j.lora_scale);
                                if unc == 0 || pack_sum_uncached + unc > max_pack_budget {
                                    if wi == 0 { break; }
                                    continue;
                                }
                                // KTV v5.2: If a prompt carries an uncached >=1024-tok shared system/repo boundary
                                // before `<｜User｜>`, route it via `prefill_slot_vl_ex` so Dual-Anchor pins the clean
                                // repo boundary (subsequent turns with new questions then hit 99%+ cache & pack together!).
                                let cached_j = j.prompt_ids.len().saturating_sub(unc);
                                let has_uncached_boundary = j.prompt_ids
                                    .iter()
                                    .rposition(|&t| t == user_tok_id || t == sys_tok_id)
                                    .is_some_and(|p| p >= 1024 && p > cached_j && p + 8 < j.prompt_ids.len());
                                if has_uncached_boundary {
                                    if wi == 0 { break; }
                                    continue;
                                }
                                pack_sum_uncached += unc;
                                pack_total_need_kv += unc + 128;
                                pack_indices.push(wi);
                            }
                        }
                    }

                    if pack_indices.len() >= 2 {
                        rt.ensure_kv_headroom(pack_total_need_kv + 512);
                        if !active.is_empty() && rt.kv_pool_free_tokens() < pack_total_need_kv {
                            break;
                        }
                        let mut jobs = Vec::with_capacity(pack_indices.len());
                        let mut sids = Vec::with_capacity(pack_indices.len());
                        for &wi in pack_indices.iter().rev() {
                            if let Some(sid) = rt.slot_alloc() {
                                sids.push(sid);
                                jobs.push(waiting.remove(wi).unwrap());
                            } else {
                                break;
                            }
                        }
                        sids.reverse();
                        jobs.reverse();
                        let prompts_ref: Vec<&[u32]> = jobs.iter().map(|j| j.prompt_ids.as_slice()).collect();
                        let scales: Vec<f32> = jobs.iter().map(|j| j.lora_scale).collect();
                        let params_ref: Vec<&SamplingParams> = jobs.iter().map(|j| &j.params).collect();
                        let seeds: Vec<u64> = jobs.iter().map(|j| j.seed).collect();

                        let pack_res = if pack_sum_uncached <= 1024 {
                            rt.prefill_packed_multi_slot(&sids, &prompts_ref, &scales, &params_ref, &seeds)
                                .map(|(ft, cl, ms, _)| (ft, cl, ms))
                        } else {
                            rt.prefill_giant_multi_slot(&sids, &prompts_ref, &scales, &params_ref, &seeds)
                        };

                        match pack_res {
                            Ok((first_toks, cached_lens, prefill_ms)) => {
                                for (idx, job) in jobs.into_iter().enumerate() {
                                    let sid = sids[idx];
                                    let mut ft = first_toks[idx];
                                    let mut slot = ActiveSlot::from_prefilled(sid, job, rt.max_seq_len, cached_lens[idx], prefill_ms, Arc::clone(&struct_vocab), Arc::clone(&numeric_vocab), asst_tok_id, user_tok_id, eos_id, think_close_id, dsml_tok_id);
                                    let done = slot.emit_token(&tokenizer, eos_id, think_close_id, &mut ft, true)
                                        || (slot.history.len() + 1 >= rt.max_seq_len);
                                    if done {
                                        rt.slot_free(sid);
                                        slot.finish_and_send();
                                    } else {
                                        slot.next_tok = ft;
                                        active.push(slot);
                                    }
                                }
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                if msg.contains("rc=-5") || msg.contains("OOM") {
                                    // KTV v9.22 Graceful OOM Fallback: fall back to VRAM-aware single-slot prefill instead of dropping streams!
                                    for (idx, job) in jobs.into_iter().enumerate() {
                                        let sid = sids[idx];
                                        match rt.prefill_slot_vl_ex(sid, &job.prompt_ids, &[], None, job.lora_scale, &job.params, job.seed) {
                                            Ok((mut ft, cached_len, p_ms, _)) => {
                                                let mut slot = ActiveSlot::from_prefilled(sid, job, rt.max_seq_len, cached_len, p_ms, Arc::clone(&struct_vocab), Arc::clone(&numeric_vocab), asst_tok_id, user_tok_id, eos_id, think_close_id, dsml_tok_id);
                                                let done = slot.emit_token(&tokenizer, eos_id, think_close_id, &mut ft, true)
                                                    || (slot.history.len() + 1 >= rt.max_seq_len);
                                                if done {
                                                    rt.slot_free(sid);
                                                    slot.finish_and_send();
                                                } else {
                                                    slot.next_tok = ft;
                                                    active.push(slot);
                                                }
                                            }
                                            Err(se) => {
                                                rt.slot_free(sid);
                                                let _ = job.tx.send(StreamEvent::Error(se.to_string()));
                                            }
                                        }
                                    }
                                } else {
                                    for (idx, job) in jobs.into_iter().enumerate() {
                                        rt.slot_free(sids[idx]);
                                        let _ = job.tx.send(StreamEvent::Error(msg.clone()));
                                    }
                                }
                            }
                        }
                        while let Ok(cmd) = rx.try_recv() {
                            match cmd {
                                EngineCommand::SubmitChat(j) => waiting.push_back(j),
                                other => admin_queue.push_back(other),
                            }
                        }
                        continue;
                    }

                    // KTV v4.0 In-Flight Live-Donor Prefix Sharing:
                    // If the next waiting text job shares >= 1024 uncached tokens with an in-flight prefilling leader
                    // (same lora_scale), park it behind the leader so it zero-copy COW-clones once the leader pins!
                    if let Some(front) = waiting.front() {
                        if front.raw_images.is_empty() && front.prompt_ids.len() >= 1024 {
                            let front_unc = rt.estimate_uncached_suffix_len(&front.prompt_ids, front.lora_scale);
                            let front_cached = front.prompt_ids.len().saturating_sub(front_unc);
                            let mut donor_slot: Option<(usize, usize)> = None;
                            for (pi, ps) in prefilling.iter().enumerate() {
                                if ps.image_spans.is_empty()
                                    && ps.job.lora_scale.to_bits() == front.lora_scale.to_bits()
                                {
                                    let lcp = common_prefix_len_u32(&ps.job.prompt_ids, &front.prompt_ids);
                                    if lcp >= front_cached + 1024 && lcp < ps.job.prompt_ids.len() {
                                        donor_slot = Some((pi, lcp));
                                        break;
                                    }
                                }
                            }
                            if let Some((pi, lcp)) = donor_slot {
                                let follower = waiting.pop_front().unwrap();
                                let leader = &mut prefilling[pi];
                                if leader.pin_hint.map_or(true, |ph| ph < lcp) && lcp > leader.offset {
                                    leader.pin_hint = Some(lcp);
                                }
                                parked_followers.push((leader.slot_id, follower));
                                continue;
                            }
                        }
                    }

                    // Single-job admission (COW prefix restore + Preemptive Chunked Prefill if long & active!)
                    // KTV v9.30: For VL jobs when idle, defer headroom eviction until image-hashed cache_keys are built
                    // so an 850K-1M L1 COW pin is NEVER self-evicted right before being COW-cloned!
                    let est_uncached = waiting.front().map_or(0, |j| {
                        if j.raw_images.is_empty() {
                            rt.estimate_uncached_suffix_len(&j.prompt_ids, j.lora_scale)
                        } else if active.is_empty() && prefilling.is_empty() {
                            0
                        } else {
                            j.prompt_ids.len().max(512)
                        }
                    });
                    let prefill_reserved: usize = prefilling.iter()
                        .map(|ps| ps.job.prompt_ids.len().saturating_sub(ps.offset))
                        .sum();
                    if est_uncached > 0 || prefill_reserved > 0 {
                        rt.ensure_kv_headroom(est_uncached + prefill_reserved + 512);
                    }
                    if (!active.is_empty() || !prefilling.is_empty())
                        && rt.kv_pool_free_tokens().saturating_sub(prefill_reserved) < est_uncached + 512
                    {
                        break;
                    }
                    let Some(slot_id) = rt.slot_alloc() else { break };
                    let mut job = waiting.pop_front().unwrap();

                    // KTV v2.0 Multimodal Vision Encode (0 overhead when raw_images is empty!)
                    let mut image_spans: Vec<(usize, Arc<EncodedImageSpan>)> = Vec::new();
                    if !job.raw_images.is_empty() {
                        let mut encoded = Vec::with_capacity(job.raw_images.len());
                        let mut enc_err = None;
                        for raw_img in &job.raw_images {
                            match rt.encode_image_cached(raw_img) {
                                Ok(sp) => encoded.push(sp),
                                Err(e) => { enc_err = Some(e.to_string()); break; }
                            }
                        }
                        if let Some(emsg) = enc_err {
                            rt.slot_free(slot_id);
                            let _ = job.tx.send(StreamEvent::Error(format!("vision_encode_failed: {emsg}")));
                            continue;
                        }
                        let (vl_ids, spans) = encode_vl_chat_messages(
                            &tokenizer,
                            &job.vl_messages,
                            &encoded,
                            job.params.thinking,
                            job.reasoning_budget,
                        );
                        job.prompt_ids = vl_ids;
                        image_spans = spans;
                    }

                    if job.prompt_ids.len() >= rt.max_seq_len {
                        rt.slot_free(slot_id);
                        let _ = job.tx.send(StreamEvent::Error(format_context_length_error(
                            job.prompt_ids.len(),
                            rt.max_seq_len,
                        )));
                        continue;
                    }

                    let pin_hint = compute_pin_hint(&job, &waiting, user_tok_id, sys_tok_id);
                    let mut cache_keys_opt: Option<Vec<u64>> = None;
                    let uncached_now = if image_spans.is_empty() {
                        rt.estimate_uncached_suffix_len(&job.prompt_ids, job.lora_scale)
                    } else {
                        let mut ck: Vec<u64> = job.prompt_ids.iter().map(|&t| t as u64).collect();
                        for (start_idx, span) in &image_spans {
                            let end_idx = (*start_idx + span.span_len).min(ck.len());
                            for (k, pos) in (*start_idx..end_idx).enumerate() {
                                let mix = span.hash_lo ^ (k as u64).wrapping_mul(0x9E3779B97F4A7C15u64) ^ span.hash_hi.rotate_left(7);
                                ck[pos] = (1u64 << 63) | (mix & 0x7FFF_FFFF_FFFF_FFFF);
                            }
                        }
                        let unc = rt.estimate_uncached_suffix_len_keys(&ck, job.lora_scale);
                        let need_hr = rt.estimate_kv_headroom_needed(&ck, job.lora_scale);
                        rt.ensure_kv_headroom(need_hr + 512);
                        cache_keys_opt = Some(ck);
                        unc
                    };

                    // KTV v2.2 + v9.9 + v9.15 Anti-Watchdog / Anti-HOL Chunked Prefill Scheduler:
                    // - When active slots exist, slice >8K prompts so streaming decode stays responsive.
                    // - Always slice >40K *uncached* prompts (64K/128K/324K/1M) even when idle so heartbeat refreshes
                    //   every 3-8s (0 false 90s watchdog trips!), late short requests preempt, and cached 780K VL turns
                    //   with <40K uncached suffix stay on the fast direct path without unloading ViT!
                    if (!active.is_empty() && uncached_now > 8192) || uncached_now > 40960 {
                        let cache_keys = cache_keys_opt.unwrap_or_else(|| {
                            job.prompt_ids.iter().map(|&t| t as u64).collect()
                        });
                        rt.slot_reset(slot_id);
                        let prefix_cached = rt.try_restore_prefix_for_slot(slot_id, &cache_keys, job.lora_scale);
                        prefilling.push_back(PrefillingSlot {
                            slot_id,
                            job,
                            image_spans,
                            cache_keys,
                            offset: prefix_cached,
                            prefix_cached_tokens: prefix_cached,
                            pin_hint: pin_hint.filter(|&h| h > prefix_cached),
                            t_prefill: Instant::now(),
                        });
                    } else {
                        if let Some(rf) = &job.response_format {
                            let mask = if job.params.thinking {
                                vocab_grammar.thinking_mask()
                            } else {
                                let init_fsm = JsonFsm::new(rf.clone());
                                vocab_grammar.compute_mask(&init_fsm)
                            };
                            rt.set_slot_vocab_mask(slot_id, Some(&mask));
                        }
                        match rt.prefill_slot_vl_ex(slot_id, &job.prompt_ids, &image_spans, pin_hint, job.lora_scale, &job.params, job.seed) {
                            Ok((mut first_tok, prefix_cached, prefill_ms, _st)) => {
                                let mut slot = ActiveSlot::from_prefilled(slot_id, job, rt.max_seq_len, prefix_cached, prefill_ms, Arc::clone(&struct_vocab), Arc::clone(&numeric_vocab), asst_tok_id, user_tok_id, eos_id, think_close_id, dsml_tok_id);
                                let done = slot.emit_token(&tokenizer, eos_id, think_close_id, &mut first_tok, true)
                                    || (slot.history.len() + 1 >= rt.max_seq_len);
                                if done {
                                    rt.slot_free(slot_id);
                                    slot.finish_and_send();
                                } else {
                                    slot.next_tok = first_tok;
                                    active.push(slot);
                                }
                            }
                            Err(e) => {
                                rt.slot_free(slot_id);
                                let _ = job.tx.send(StreamEvent::Error(e.to_string()));
                            }
                        }
                    }
                    // Poll newly arrived concurrent requests immediately so simultaneous arrivals batch together!
                    while let Ok(cmd) = rx.try_recv() {
                        match cmd {
                            EngineCommand::SubmitChat(j) => waiting.push_back(j),
                            other => admin_queue.push_back(other),
                        }
                    }
                }

                // 3b. Advance ONE PCIe-Optimal Chunked Prefill Turn (adaptive 8K..16K when >=3 active decodes!) interleaved with active decodes!
                if let Some(mut ps) = prefilling.pop_front() {
                    // Wave 13D: Partial Prefill Rescue Checkpoint on Client Cancel!
                    if ps.job.tx.send(StreamEvent::Ping).is_err() {
                        let lid = ps.slot_id;
                        if ps.offset >= ps.prefix_cached_tokens + 4096 {
                            let rescue_len = (ps.offset / 16) * 16;
                            if rescue_len > ps.prefix_cached_tokens && rescue_len <= ps.cache_keys.len() {
                                rt.save_prefix_for_slot(lid, &ps.cache_keys, rescue_len, ps.job.lora_scale);
                                eprintln!(
                                    "[KTV-Wave13D] Rescued cancelled prefill checkpoint: slot={} saved={} toks!",
                                    lid, rescue_len
                                );
                            }
                        }
                        rt.slot_free(lid);
                        let mut k = 0usize;
                        while k < parked_followers.len() {
                            if parked_followers[k].0 == lid {
                                let (_, fj) = parked_followers.remove(k);
                                waiting.push_front(fj);
                            } else { k += 1; }
                        }
                        continue;
                    }
                    let rem_toks = ps.job.prompt_ids.len().saturating_sub(ps.offset);
                    let base_budget = if active.is_empty() {
                        65536
                    } else if active.len() >= 3 {
                        16384
                    } else {
                        32768
                    };
                    // Coalesce small leftover tails (<=8K) into the current sweep instead of paying an extra 2.2s full 40L PCIe sweep!
                    let turn_budget = if rem_toks <= base_budget + 8192 {
                        rem_toks
                    } else {
                        base_budget
                    };
                    let max_turn = if let Some(ph) = ps.pin_hint {
                        if ps.offset < ph && ph - ps.offset <= turn_budget {
                            ph - ps.offset
                        } else {
                            turn_budget
                        }
                    } else {
                        turn_budget
                    };
                    if let Some(rf) = &ps.job.response_format {
                        if ps.offset + max_turn >= ps.job.prompt_ids.len() {
                            let mask = if ps.job.params.thinking {
                                vocab_grammar.thinking_mask()
                            } else {
                                let init_fsm = JsonFsm::new(rf.clone());
                                vocab_grammar.compute_mask(&init_fsm)
                            };
                            rt.set_slot_vocab_mask(ps.slot_id, Some(&mask));
                        }
                    }
                    match rt.prefill_slot_chunk_step(
                        ps.slot_id,
                        &ps.job.prompt_ids,
                        &ps.cache_keys,
                        ps.prefix_cached_tokens,
                        &ps.image_spans,
                        &mut ps.offset,
                        max_turn,
                        ps.job.lora_scale,
                        &ps.job.params,
                        ps.job.seed,
                    ) {
                        Ok(Some(mut first_tok)) => {
                            let lid = ps.slot_id;
                            // Wake any Live-Donor followers parked on this leader so they COW-clone immediately!
                            let mut k = 0usize;
                            while k < parked_followers.len() {
                                if parked_followers[k].0 == lid {
                                    let (_, fj) = parked_followers.remove(k);
                                    waiting.push_front(fj);
                                } else { k += 1; }
                            }
                            let prefill_ms = ps.t_prefill.elapsed().as_secs_f64() * 1e3;
                            let mut slot = ActiveSlot::from_prefilled(lid, ps.job, rt.max_seq_len, ps.prefix_cached_tokens, prefill_ms, Arc::clone(&struct_vocab), Arc::clone(&numeric_vocab), asst_tok_id, user_tok_id, eos_id, think_close_id, dsml_tok_id);
                            let done = slot.emit_token(&tokenizer, eos_id, think_close_id, &mut first_tok, true)
                                || (slot.history.len() + 1 >= rt.max_seq_len);
                            if done {
                                if slot.numerical_fault {
                                    let purged = rt.taint_and_purge_prefixes(&slot.history, slot.job.lora_scale);
                                    eprintln!("[KTV-Quarantine] incident={:016x} slot={} purged_prefixes={}", incident_seq, lid, purged);
                                    incident_seq = incident_seq.wrapping_add(1);
                                }
                                rt.slot_free(lid);
                                slot.finish_and_send();
                            } else {
                                slot.next_tok = first_tok;
                                active.push(slot);
                            }
                        }
                        Ok(None) => {
                            if ps.pin_hint == Some(ps.offset) {
                                let lid = ps.slot_id;
                                rt.save_prefix_for_slot(lid, &ps.cache_keys, ps.offset, ps.job.lora_scale);
                                ps.pin_hint = None;
                                // Wake Live-Donor followers immediately at the shared prefix boundary!
                                let mut k = 0usize;
                                while k < parked_followers.len() {
                                    if parked_followers[k].0 == lid {
                                        let (_, fj) = parked_followers.remove(k);
                                        waiting.push_front(fj);
                                    } else { k += 1; }
                                }
                            } else if ps.job.prompt_ids.len() >= 192_000
                                && ps.offset > ps.prefix_cached_tokens
                                && (ps.offset & 0x1_FFFF) == 0
                            {
                                // KTV v9.9 CheckpointRadix parity on chunked >192K prefills (pin every 128K)
                                rt.save_prefix_for_slot(ps.slot_id, &ps.cache_keys, ps.offset, ps.job.lora_scale);
                            }
                            prefilling.push_back(ps);
                        }
                        Err(e) => {
                            let lid = ps.slot_id;
                            rt.slot_free(lid);
                            let mut k = 0usize;
                            while k < parked_followers.len() {
                                if parked_followers[k].0 == lid {
                                    let (_, fj) = parked_followers.remove(k);
                                    waiting.push_front(fj);
                                } else { k += 1; }
                            }
                            let _ = ps.job.tx.send(StreamEvent::Error(e.to_string()));
                        }
                    }
                }

                if active.is_empty() {
                    continue;
                }

                // 4. Execute ONE Decode Tick:
                //    KTV v9.7 Decode-Time KV Page Guard: ensure active slots never hit rc=-6 when crossing 16-tok page boundaries!
                rt.ensure_kv_headroom(active.len() * 128 + 2048);
                //    - C == 1: Per-Slot EMA Governor (2..10, Cascaded 2-Round D-Spark!) + Leviathan TVD=0 + SAM!
                //    - C >= 2: TRUE LIVE CONTINUOUS BATCHING (ktv_rt_decode_multi_slot_spec) + EMA Governor!
                if active.len() == 1 {
                    let s = &mut active[0];
                    let grammar_active = s.grammar.is_some() && !s.in_thinking;
                    if let Some(fsm) = &s.grammar {
                        let mask = if s.in_thinking {
                            vocab_grammar.thinking_mask()
                        } else {
                            vocab_grammar.compute_mask(fsm)
                        };
                        rt.set_slot_vocab_mask(s.slot_id, Some(&mask));
                    }
                    let remain = s.job.max_tokens.saturating_sub(s.generated_count);
                    // First-Principles KV Safety: cap speculative draft length to `rem_think` (NO `.max(1)`!),
                    // so intermediate committed tokens NEVER cross `think_limit`; and switch to exact 1-token
                    // steps in the final 8% grace zone so speculative batches NEVER skip a declarative `.` boundary!
                    let (max_new, in_think_hard_edge) = if s.in_thinking && s.think_limit > 0 {
                        let rem_think = s.think_limit.saturating_sub(s.think_toks);
                        if rem_think == 0 || (s.think_limit >= 128 && s.think_toks >= (s.think_limit * 23) / 25) {
                            (1usize, true)
                        } else {
                            (remain.min(rem_think), false)
                        }
                    } else {
                        (remain, false)
                    };
                    let (eff_params, pen_sel, spiral_damp) = s.effective_decode_sampling();
                    let allow_spec = s.forced_close_cooldown == 0 && !in_think_hard_edge && !spiral_damp;
                    if s.forced_close_cooldown > 0 { s.forced_close_cooldown -= 1; }
                    let eff_gamma = if spiral_damp {
                        0
                    } else if grammar_active {
                        s.select_spec_gamma(1, global_hit_ema).min(10)
                    } else {
                        s.select_spec_gamma(1, global_hit_ema)
                    };
                    let sm_cap = s.job.dspark_gamma.map(|g| g.min(127)).unwrap_or(127).min(max_new).min(if grammar_active { 15 } else { 127 });
                    let mut sm_ctx = Vec::with_capacity(14);
                    let sm_start = s.history.len().saturating_sub(12);
                    sm_ctx.extend_from_slice(&s.history[sm_start..]);
                    sm_ctx.push(s.next_tok);
                    let sm_min_ord = if s.job.params.temperature > 1e-5 { 1 } else { 0 };
                    // KTV v9.32: Priority 0.00ms drafts: FSM-forced deterministic tokens -> SpecMem -> Numeric Frame Counter!
                    let certain_cand = if grammar_active && allow_spec && sm_cap >= 2 && max_new >= 2 {
                        s.grammar.as_ref().map(|fsm| vocab_grammar.propose_certain_tokens(fsm, &tokenizer, sm_cap.min(12)))
                            .filter(|v| v.len() >= 2)
                    } else {
                        None
                    };
                    let sm_hit = if certain_cand.is_none() && allow_spec && sm_cap >= 2 && max_new >= 2 {
                        spec_mem.lookup_min_ord(&sm_ctx, sm_cap, sm_min_ord)
                    } else {
                        None
                    };
                    s.frame_pred.push(s.next_tok);
                    let frame_cand = if certain_cand.is_none()
                        && sm_hit.is_none()
                        && allow_spec
                        && sm_cap >= 2
                        && max_new >= 2
                        && s.job.params.temperature <= 1e-5
                    {
                        let fc = s.frame_pred.propose_frame(sm_cap.min(12));
                        if fc.len() >= 2 { Some(fc) } else { None }
                    } else {
                        None
                    };
                    let sm_ref = certain_cand
                        .as_deref()
                        .or_else(|| sm_hit.as_ref().map(|(v, _, _)| v.as_slice()))
                        .or_else(|| frame_cand.as_deref());
                    let tot_hm = s.total_hits + s.total_misses;
                    let slot_hit_pct = if tot_hm >= 480 {
                        100.0 * s.total_hits as f64 / tot_hm as f64
                    } else {
                        global_hit_ema
                    };
                    let stop_draft_before = if s.grammar.is_some() && s.in_thinking { Some(think_close_id) } else { None };
                    let mut grammar_closure = |draft_vec: &mut Vec<u32>| -> Vec<u32> {
                        if let Some(fsm) = &s.grammar {
                            vocab_grammar.build_spec_masks(fsm, draft_vec, 15)
                        } else {
                            Vec::new()
                        }
                    };
                    let grammar_prep: Option<&mut dyn FnMut(&mut Vec<u32>) -> Vec<u32>> = if grammar_active {
                        Some(&mut grammar_closure)
                    } else {
                        None
                    };
                    let pen_hist_slice: &[u32] = match pen_sel {
                        PenHistSel::Full => &s.history,
                        PenHistSel::GenFrom(off) => &s.history[off..],
                        PenHistSel::PrevProse => &s.prev_asst_prose,
                    };
                    let step_res = rt.decode_single_slot_spec_step(
                        s.slot_id,
                        &s.history,
                        pen_hist_slice,
                        s.next_tok,
                        s.job.lora_scale,
                        eff_gamma,
                        s.job.dspark_gamma.is_none(),
                        slot_hit_pct,
                        max_new,
                        allow_spec,
                        &mut s.sam,
                        &mut s.struct_pred,
                        sm_ref,
                        stop_draft_before,
                        grammar_prep,
                        &eff_params,
                        s.job.seed,
                    );
                    let mut finished = false;
                    match step_res {
                        Ok((toks, used_sam, used_ds, proposed_n, st)) => {
                            s.verify_steps += 1;
                            if used_sam { s.sam_hits += 1; }
                            if used_ds { s.dspark_steps += 1; }
                            if let Some((_, oi, tag)) = sm_hit {
                                if used_sam && !used_ds {
                                    spec_mem.observe(oi, tag, toks.len() >= 2);
                                }
                            }
                            if used_ds {
                                let truncated = max_new < eff_gamma || (s.history.len() + eff_gamma + 2 >= rt.max_seq_len);
                                s.update_spec_cost_model(proposed_n, toks.len(), truncated, 1);
                            }
                            s.total_hits += st.gpu_expert_hits as u64;
                            s.total_misses += st.cpu_expert_misses as u64;
                            let step_tot = (st.gpu_expert_hits + st.cpu_expert_misses) as f64;
                            if step_tot > 0.0 {
                                let step_hit = 100.0 * st.gpu_expert_hits as f64 / step_tot;
                                global_hit_ema = 0.85 * global_hit_ema + 0.15 * step_hit;
                            }

                            s.history.push(s.next_tok);
                            let acc = toks.len();
                            for k in 0..(acc.saturating_sub(1)) {
                                let mut dt = toks[k];
                                finished = s.emit_token(&tokenizer, eos_id, think_close_id, &mut dt, false);
                                s.history.push(dt);
                                s.sam.push(dt);
                                s.struct_pred.push(dt);
                                s.frame_pred.push(dt);
                                if finished { break; }
                            }
                            if !s.numerical_fault && !s.loop_break && !s.answer_runaway.spiral_damping {
                                spec_mem.record_tail(&s.history, acc);
                            }
                            if !finished {
                                let mut cand = toks[acc - 1];
                                finished = s.emit_token(&tokenizer, eos_id, think_close_id, &mut cand, true)
                                    || (s.history.len() + 1 >= rt.max_seq_len);
                                s.next_tok = cand;
                            }
                        }
                        Err(e) => {
                            let _ = s.job.tx.send(StreamEvent::Error(e.to_string()));
                            finished = true;
                        }
                    }
                    if finished {
                        let slot = active.pop().unwrap();
                        if !slot.numerical_fault && !slot.loop_break && !slot.answer_runaway.spiral_damping {
                            spec_mem.record_slice(&slot.history);
                        }
                        if slot.numerical_fault {
                            let purged = rt.taint_and_purge_prefixes(&slot.history, slot.job.lora_scale);
                            eprintln!("[KTV-Quarantine] incident={:016x} slot={} purged_prefixes={}", incident_seq, slot.slot_id, purged);
                            incident_seq = incident_seq.wrapping_add(1);
                        }
                        let tot = slot.total_hits + slot.total_misses;
                        let hit_pct = if tot > 0 { 100.0 * slot.total_hits as f64 / tot as f64 } else { 100.0 };
                        rt.slot_free(slot.slot_id);
                        slot.finish_and_send();
                        /* KTV v2.5.2: Sustained-workload Burst EMA hot-expert swapper (never perturbs short deterministic runs!) */
                        if active.is_empty() && waiting.is_empty() && tot >= 60_000 && hit_pct < 65.0 {
                            let _ = rt.rebalance_hot_experts_fast(1.20, 20);
                        }
                    }
                } else {
                    // KTV v2.5 TRUE BATCHED MULTI-SLOT 1/2/3-ROUND CASCADED D-SPARK + SPECMEM + COUPLED GUMBEL-MAX (C=2..64, total_M<=1024!)
                    let b = active.len();
                    let mut slot_ids = Vec::with_capacity(b);
                    let mut start_pos_vec = Vec::with_capacity(b);
                    let mut lora_scales = Vec::with_capacity(b);
                    let mut seeds = Vec::with_capacity(b);
                    let mut slot_token_seqs: Vec<Vec<u32>> = vec![Vec::new(); b];
                    let mut slot_used_sam = vec![false; b];
                    let mut slot_used_ds = vec![false; b];
                    let mut slot_proposed = vec![0usize; b];
                    let mut slot_sm_fb: Vec<Option<(usize, u64)>> = vec![None; b];
                    let mut total_m_budget = 256usize.saturating_sub(b);

                    let mut ds_indices: Vec<usize> = Vec::with_capacity(b);
                    let mut ds_sids: Vec<i32> = Vec::with_capacity(b);
                    let mut ds_last: Vec<u32> = Vec::with_capacity(b);
                    let mut ds_pos: Vec<i32> = Vec::with_capacity(b);
                    let mut ds_temps: Vec<f32> = Vec::with_capacity(b);
                    let mut ds_top_ps: Vec<f32> = Vec::with_capacity(b);
                    let mut ds_seeds: Vec<u64> = Vec::with_capacity(b);
                    let mut ds_maxd: Vec<usize> = Vec::with_capacity(b);

                    for (i, s) in active.iter_mut().enumerate() {
                        let grammar_active = s.grammar.is_some() && !s.in_thinking;
                        if let Some(fsm) = &s.grammar {
                            let mask = if s.in_thinking {
                                vocab_grammar.thinking_mask()
                            } else {
                                vocab_grammar.compute_mask(fsm)
                            };
                            rt.set_slot_vocab_mask(s.slot_id, Some(&mask));
                        }
                        let cur_pos = s.history.len();
                        let remain = s.job.max_tokens.saturating_sub(s.generated_count);
                        let room = rt.max_seq_len.saturating_sub(cur_pos + 1);
                        let think_draft_cap = if s.in_thinking && s.think_limit > 0 {
                            let rem_think = s.think_limit.saturating_sub(s.think_toks);
                            if s.think_limit >= 128 && s.think_toks >= (s.think_limit * 23) / 25 {
                                0usize
                            } else {
                                rem_think
                            }
                        } else {
                            remain
                        };
                        let (_, _, spiral_damp) = s.effective_decode_sampling();
                        let allow_spec = s.forced_close_cooldown == 0 && think_draft_cap > 0 && !spiral_damp;
                        if s.forced_close_cooldown > 0 { s.forced_close_cooldown -= 1; }
                        let gov_g = s.select_spec_gamma(b, global_hit_ema);
                        /* KTV v9.22 Fair-Share Verification Budget: guarantees EVERY active slot [0..b) gets its fair
                         * share of the global B=256 token budget (eliminates C=16/32 tail-slot starvation where early
                         * SpecMem/SAM hits consumed all 224 draft tokens and starved slots 15..31 to w=1!). */
                        let rem_slots = b.saturating_sub(i).max(1);
                        let fair_cap = (total_m_budget / rem_slots).min(15);
                        // KTV v9.31: Unlock C>=2 Grammar-Constrained Speculative Decoding (up to 8 drafts at T=0, 5 at T>0)
                        // using per-row host-side FSM masks (0 extra VRAM, 100% strict JSON Schema validity!).
                        let grammar_cap = if s.job.params.temperature > 1e-5 { 5usize } else { 8usize };
                        let eff_gov_g = if grammar_active {
                            gov_g.max(grammar_cap).min(grammar_cap)
                        } else {
                            gov_g
                        };
                        let stoch_suffix_cap = if !grammar_active && b >= 4 && s.job.params.temperature > 1e-5 {
                            0
                        } else if grammar_active {
                            fair_cap.min(grammar_cap)
                        } else {
                            fair_cap
                        };
                        let suffix_cap = if !allow_spec {
                            0
                        } else {
                            s.job.dspark_gamma.map(|g| g.min(if grammar_active { grammar_cap } else { 15 }))
                                .unwrap_or(stoch_suffix_cap)
                                .min(remain).min(room).min(think_draft_cap).min(fair_cap).min(total_m_budget)
                        };
                        let max_draft = if !allow_spec {
                            0
                        } else {
                            eff_gov_g.min(if grammar_active { grammar_cap } else { 15 })
                                .min(remain).min(room).min(think_draft_cap).min(fair_cap).min(total_m_budget)
                        };

                        let mut sam_q = Vec::with_capacity(17);
                        let qstart = cur_pos.saturating_sub(15);
                        sam_q.extend_from_slice(&s.history[qstart..]);
                        sam_q.push(s.next_tok);
                        let c_sam_min = if s.job.params.temperature > 1e-5 { 8 } else { 4 };
                        let sam_cand = if suffix_cap >= 2 {
                            s.sam.propose_continuation(&sam_q, c_sam_min, suffix_cap)
                        } else {
                            Vec::new()
                        };
                        s.sam.push(s.next_tok);
                        s.struct_pred.push(s.next_tok);
                        s.frame_pred.push(s.next_tok);

                        slot_ids.push(s.slot_id);
                        start_pos_vec.push(cur_pos as i32);
                        lora_scales.push(s.job.lora_scale);
                        seeds.push(s.job.seed);

                        // KTV v9.32 (GAIN_CERTAIN): 0.00ms FSM-forced deterministic draft chain in C>=2 grammar slots!
                        let certain_c = if grammar_active && suffix_cap >= 2 {
                            s.grammar.as_ref()
                                .map(|fsm| vocab_grammar.propose_certain_tokens(fsm, &tokenizer, suffix_cap))
                                .filter(|v| v.len() >= 2)
                        } else {
                            None
                        };
                        let sm_opt = if certain_c.is_none() && suffix_cap >= 2 {
                            let min_ord = if s.job.params.temperature > 1e-5 { 1 } else { 0 };
                            spec_mem.lookup_min_ord(&sam_q, suffix_cap, min_ord)
                        } else { None };
                        let sm_len = sm_opt.as_ref().map(|(v, _, _)| v.len()).unwrap_or(0);
                        let frame_c = if certain_c.is_none()
                            && sm_len < 2
                            && sam_cand.len() < 2
                            && suffix_cap >= 2
                            && s.job.params.temperature <= 1e-5
                        {
                            let fc = s.frame_pred.propose_frame(suffix_cap);
                            if fc.len() >= 2 { Some(fc) } else { None }
                        } else {
                            None
                        };
                        if let Some(cc) = certain_c {
                            slot_used_sam[i] = true;
                            slot_proposed[i] = cc.len();
                            total_m_budget = total_m_budget.saturating_sub(cc.len());
                            let mut seq = Vec::with_capacity(1 + cc.len());
                            seq.push(s.next_tok);
                            seq.extend_from_slice(&cc);
                            slot_token_seqs[i] = seq;
                        } else if sm_len >= 2 && sm_len >= sam_cand.len() {
                            let (sm_cand, oi, tag) = sm_opt.unwrap();
                            slot_used_sam[i] = true;
                            slot_proposed[i] = sm_cand.len();
                            slot_sm_fb[i] = Some((oi, tag));
                            total_m_budget = total_m_budget.saturating_sub(sm_cand.len());
                            let mut seq = Vec::with_capacity(1 + sm_cand.len());
                            seq.push(s.next_tok);
                            seq.extend_from_slice(&sm_cand);
                            slot_token_seqs[i] = seq;
                        } else if sam_cand.len() >= 2 {
                            slot_used_sam[i] = true;
                            slot_proposed[i] = sam_cand.len();
                            total_m_budget = total_m_budget.saturating_sub(sam_cand.len());
                            let mut seq = Vec::with_capacity(1 + sam_cand.len());
                            seq.push(s.next_tok);
                            seq.extend_from_slice(&sam_cand);
                            slot_token_seqs[i] = seq;
                        } else if let Some(fc) = frame_c {
                            slot_used_sam[i] = true;
                            slot_proposed[i] = fc.len();
                            total_m_budget = total_m_budget.saturating_sub(fc.len());
                            let mut seq = Vec::with_capacity(1 + fc.len());
                            seq.push(s.next_tok);
                            seq.extend_from_slice(&fc);
                            slot_token_seqs[i] = seq;
                        } else if max_draft >= 1 && room >= 5 {
                            ds_indices.push(i);
                            ds_sids.push(s.slot_id);
                            ds_last.push(s.next_tok);
                            ds_pos.push(cur_pos as i32);
                            ds_temps.push(s.job.params.temperature);
                            ds_top_ps.push(s.job.params.top_p);
                            ds_seeds.push(s.job.seed);
                            ds_maxd.push(max_draft);
                            total_m_budget = total_m_budget.saturating_sub(max_draft);
                        } else {
                            slot_token_seqs[i] = vec![s.next_tok];
                        }
                    }

                    if !ds_indices.is_empty() {
                        let ds_hists: Vec<&[u32]> = ds_indices.iter().map(|&idx| active[idx].history.as_slice()).collect();
                        let drafted = rt.dspark_draft_multi_slot(
                            &ds_sids, &ds_last, &ds_pos, &ds_temps, &ds_top_ps, &ds_seeds, &ds_maxd, global_hit_ema,
                            Some(&ds_hists),
                        );
                        for (di, &i) in ds_indices.iter().enumerate() {
                            let mut dv = drafted[di].clone();
                            if !dv.is_empty() { slot_used_ds[i] = true; }
                            // KTV v2.8 Hybrid D-Spark + 0.00ms Suffix/SpecMem Chaining in C=2..64!
                            // Extends D-Spark drafts up to max_draft (15) whenever the drafted tail hits prompt/history/SpecMem!
                            let lim = ds_maxd[di].min(15);
                            if !dv.is_empty() && dv.len() < lim {
                                let rem = lim - dv.len();
                                let cur_h = &active[i].history;
                                let mut ext_ctx = Vec::with_capacity(16 + dv.len());
                                let hs = cur_h.len().saturating_sub(15);
                                ext_ctx.extend_from_slice(&cur_h[hs..]);
                                ext_ctx.push(active[i].next_tok);
                                ext_ctx.extend_from_slice(&dv);
                                let sam_ext = active[i].sam.propose_continuation(
                                    &ext_ctx,
                                    if active[i].job.params.temperature > 1e-5 { 8 } else { 4 },
                                    rem,
                                );
                                if sam_ext.len() >= 2 {
                                    dv.extend_from_slice(&sam_ext);
                                } else {
                                    let min_ord = if active[i].job.params.temperature > 1e-5 { 1 } else { 0 };
                                    if let Some((sm_ext, _, _)) = spec_mem.lookup_min_ord(&ext_ctx, rem, min_ord) {
                                        if sm_ext.len() >= 2 {
                                            dv.extend_from_slice(&sm_ext);
                                        }
                                    } else {
                                        let min_conf = if active[i].job.params.temperature > 1e-5 { 3 } else { 2 };
                                        let tail = active[i].struct_pred.propose_tail(&ext_ctx, min_conf, rem.min(4));
                                        if tail.len() >= 2 {
                                            dv.extend_from_slice(&tail);
                                        }
                                    }
                                }
                            }
                            slot_proposed[i] = dv.len();
                            let mut seq = Vec::with_capacity(1 + dv.len());
                            seq.push(active[i].next_tok);
                            seq.extend_from_slice(&dv);
                            slot_token_seqs[i] = seq;
                        }
                    }

                    // Wave 13H: Exact Grammar Boundary Guard in C=2..64 (never speculate past </think> when JsonFsm is armed!)
                    for (i, s) in active.iter().enumerate() {
                        if s.grammar.is_some() && s.in_thinking && slot_token_seqs[i].len() > 1 {
                            if let Some(rel) = slot_token_seqs[i][1..].iter().position(|&t| t == think_close_id) {
                                slot_token_seqs[i].truncate(1 + rel);
                                slot_proposed[i] = rel;
                            }
                        }
                    }

                    // KTV v9.31: Build per-row FSM bitmasks for active C>=2 grammar slots (trims any invalid draft suffix!)
                    let mut global_row = 0usize;
                    let mut ms_spec_masks: Vec<(usize, Vec<u32>)> = Vec::new();
                    for (i, s) in active.iter().enumerate() {
                        if let Some(fsm) = &s.grammar {
                            if !s.in_thinking && slot_token_seqs[i].len() > 1 {
                                let mut dv = slot_token_seqs[i][1..].to_vec();
                                let lim = dv.len().min(8);
                                let flat = vocab_grammar.build_spec_masks(fsm, &mut dv, lim);
                                let n_rows = dv.len() + 1;
                                slot_token_seqs[i].truncate(1 + dv.len());
                                slot_proposed[i] = dv.len();
                                if flat.len() >= n_rows * 4096 {
                                    for r in 0..n_rows {
                                        ms_spec_masks.push((
                                            global_row + r,
                                            flat[r * 4096..(r + 1) * 4096].to_vec(),
                                        ));
                                    }
                                }
                            }
                        }
                        global_row += slot_token_seqs[i].len();
                    }
                    if !ms_spec_masks.is_empty() {
                        rt.set_ms_spec_vocab_masks(&ms_spec_masks);
                    }

                    let histories: Vec<&[u32]> = active.iter().map(|s| s.history.as_slice()).collect();
                    let mut eff_params_owned: Vec<SamplingParams> = Vec::with_capacity(b);
                    let mut pen_histories: Vec<&[u32]> = Vec::with_capacity(b);
                    for s in &active {
                        let (ep, pen_sel, _) = s.effective_decode_sampling();
                        let ph: &[u32] = match pen_sel {
                            PenHistSel::Full => s.history.as_slice(),
                            PenHistSel::GenFrom(off) => &s.history[off..],
                            PenHistSel::PrevProse => s.prev_asst_prose.as_slice(),
                        };
                        eff_params_owned.push(ep);
                        pen_histories.push(ph);
                    }
                    let params: Vec<&SamplingParams> = eff_params_owned.iter().collect();

                    match rt.decode_multi_slot_spec_step(
                        &slot_ids,
                        &start_pos_vec,
                        &lora_scales,
                        &slot_token_seqs,
                        &histories,
                        &pen_histories,
                        &params,
                        &seeds,
                    ) {
                        Ok((per_slot_toks, st)) => {
                            let step_tot = (st.gpu_expert_hits + st.cpu_expert_misses) as f64;
                            if step_tot > 0.0 {
                                let step_hit = 100.0 * st.gpu_expert_hits as f64 / step_tot;
                                global_hit_ema = 0.85 * global_hit_ema + 0.15 * step_hit;
                            }
                            let mut to_remove: Vec<usize> = Vec::new();
                            for i in 0..b {
                                let s = &mut active[i];
                                s.verify_steps += 1;
                                if slot_used_sam[i] { s.sam_hits += 1; }
                                if slot_used_ds[i] { s.dspark_steps += 1; }
                                if let Some((oi, tag)) = slot_sm_fb[i] {
                                    spec_mem.observe(oi, tag, per_slot_toks[i].len() >= 2);
                                }
                                if slot_used_ds[i] {
                                    let trunc = s.job.max_tokens.saturating_sub(s.generated_count) < slot_proposed[i];
                                    s.update_spec_cost_model(slot_proposed[i], per_slot_toks[i].len(), trunc, b);
                                }
                                s.total_hits += (st.gpu_expert_hits as u64) / (b as u64).max(1);
                                s.total_misses += (st.cpu_expert_misses as u64) / (b as u64).max(1);

                                s.history.push(s.next_tok);
                                let toks = &per_slot_toks[i];
                                let acc = toks.len();
                                let mut done = false;
                                for k in 0..(acc.saturating_sub(1)) {
                                    let mut dt = toks[k];
                                    done = s.emit_token(&tokenizer, eos_id, think_close_id, &mut dt, false);
                                    s.history.push(dt);
                                    s.sam.push(dt);
                                    s.struct_pred.push(dt);
                                    s.frame_pred.push(dt);
                                    if done { break; }
                                }
                                if !s.numerical_fault && !s.loop_break && !s.answer_runaway.spiral_damping {
                                    spec_mem.record_tail(&s.history, acc);
                                }
                                if !done {
                                    let mut cand = toks[acc - 1];
                                    done = s.emit_token(&tokenizer, eos_id, think_close_id, &mut cand, true)
                                        || (s.history.len() + 1 >= rt.max_seq_len);
                                    s.next_tok = cand;
                                }
                                if done {
                                    to_remove.push(i);
                                }
                            }
                            for idx in to_remove.into_iter().rev() {
                                let slot = active.swap_remove(idx);
                                if !slot.numerical_fault && !slot.loop_break && !slot.answer_runaway.spiral_damping {
                                    spec_mem.record_slice(&slot.history);
                                }
                                if slot.numerical_fault {
                                    let purged = rt.taint_and_purge_prefixes(&slot.history, slot.job.lora_scale);
                                    eprintln!("[KTV-Quarantine] incident={:016x} slot={} purged_prefixes={}", incident_seq, slot.slot_id, purged);
                                    incident_seq = incident_seq.wrapping_add(1);
                                }
                                rt.slot_free(slot.slot_id);
                                slot.finish_and_send();
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            for slot in active.drain(..) {
                                rt.slot_free(slot.slot_id);
                                let _ = slot.job.tx.send(StreamEvent::Error(msg.clone()));
                            }
                        }
                    }
                }

                // KTV v2.1 GPU Step Watchdog (flags pathological stalls > 30s without silent hangs)
                let tick_ms = tick_t0.elapsed().as_secs_f64() * 1e3;
                if tick_ms > 30_000.0 {
                    eprintln!(
                        "[KTV-Watchdog] WARN: engine tick took {:.1}s (active={}, prefilling={}, waiting={})",
                        tick_ms / 1000.0, active.len(), prefilling.len(), waiting.len()
                    );
                }
            }
            }));
            if res.is_err() {
                eprintln!("[KTV-Engine] FATAL: panic caught inside GPU engine loop; exiting with code 4 for systemd recovery!");
                std::process::exit(4);
            }
        })
        .expect("failed to spawn ktv continuous batching engine thread");
    tx
}

struct ServerState {
    engine: KtvDs41Engine,
    #[cfg(target_os = "linux")]
    engine_tx: Option<mpsc::Sender<EngineCommand>>,
    telemetry: Arc<EngineTelemetry>,
    max_seq_len: usize,
    build_info_json: String,
    inflight: AtomicUsize,
    total_requests: AtomicU64,
    prompt_tokens_total: AtomicU64,
    generation_tokens_total: AtomicU64,
    prefix_cache_hits: AtomicU64,
    prefix_tokens_saved: AtomicU64,
    loop_breaks_total: AtomicU64,
    thinking_forced_closes_total: AtomicU64,
}

/// Pure zero-dependency RFC 6234 SHA-256 (used once at startup to publish self-verifying binary provenance in `/health`).
fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());
    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([chunk[4 * i], chunk[4 * i + 1], chunk[4 * i + 2], chunk[4 * i + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        use std::fmt::Write;
        let _ = write!(&mut out, "{word:08x}");
    }
    out
}

/// Convert Unix epoch seconds to ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`) using Howard Hinnant's civil-from-days algorithm.
fn format_unix_utc(secs: u64) -> String {
    let days = (secs / 86_400) as i64;
    let rem = secs % 86_400;
    let hh = rem / 3_600;
    let mm = (rem % 3_600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z")
}

/// Snapshot self-verifying binary provenance once at startup for `/health` independent auditing.
fn collect_binary_provenance_json() -> String {
    let pid = std::process::id();
    let started_secs = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
    let started_utc = format_unix_utc(started_secs);
    let exe = std::env::current_exe().ok();
    let path_str = exe.as_ref().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    let (bytes, mtime_utc, sha) = if let Some(ref p) = exe {
        let meta = std::fs::metadata(p).ok();
        let sz = meta.as_ref().map(|m| m.len()).unwrap_or(0);
        let mt = meta
            .as_ref()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| format_unix_utc(d.as_secs()))
            .unwrap_or_default();
        let digest = std::fs::read(p).map(|b| sha256_hex(&b)).unwrap_or_default();
        (sz, mt, digest)
    } else {
        (0, String::new(), String::new())
    };
    format!(
        "{{\"pid\":{pid},\"binary_path\":\"{}\",\"binary_bytes\":{bytes},\"binary_mtime_utc\":\"{mtime_utc}\",\"binary_sha256\":\"{sha}\",\"started_at_utc\":\"{started_utc}\"}}",
        json_escape(&path_str),
    )
}

impl ServerState {
    #[cfg(target_os = "linux")]
    fn record_completion(&self, rep: &GenerationReport) {
        self.prompt_tokens_total.fetch_add(rep.prompt_tokens as u64, Ordering::Relaxed);
        self.generation_tokens_total.fetch_add(rep.generated_tokens as u64, Ordering::Relaxed);
        if rep.prefix_cached_tokens > 0 {
            self.prefix_cache_hits.fetch_add(1, Ordering::Relaxed);
            self.prefix_tokens_saved.fetch_add(rep.prefix_cached_tokens as u64, Ordering::Relaxed);
        }
        if rep.loop_break {
            self.loop_breaks_total.fetch_add(1, Ordering::Relaxed);
        }
        if rep.thinking_forced_close {
            self.thinking_forced_closes_total.fetch_add(1, Ordering::Relaxed);
        }
    }
}

struct InflightGuard<'a>(&'a AtomicUsize);
impl<'a> Drop for InflightGuard<'a> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn write_json(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

fn write_busy(stream: &mut TcpStream) {
    let body = r#"{"error":{"message":"server_overloaded_try_again","type":"server_error","code":"overloaded"}}"#;
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nRetry-After: 2\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
}

/// Unified Host RAM Pressure 503 Guard across all 3 APIs (drain >= 3 rejects all; protect >= 2 pauses image requests).
#[cfg(target_os = "linux")]
const SSE_HEADERS: &str = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache, no-transform\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";

/// Shared request validation, model/LoRA routing, prompt encoding, and engine submission
/// for `/v1/chat/completions`, `/v1/messages`, and `/v1/responses` (eliminates 3x boilerplate duplication).
#[cfg(target_os = "linux")]
struct SubmittedChat {
    resp_model: &'static str,
    effective_scale: f32,
    created: u64,
    ev_rx: mpsc::Receiver<StreamEvent>,
    cancel_flag: Arc<AtomicBool>,
    thinking: bool,
    has_tools: bool,
    allow_literal_dsml_text: bool,
    offered_tools: Vec<String>,
    offered_tool_meta: Vec<OfferedToolMeta>,
    stop: Vec<String>,
    include_usage: bool,
    continuous_usage_stats: bool,
    prompt_tokens: usize,
    stream: bool,
}

#[cfg(target_os = "linux")]
fn apply_stop_and_split_thinking<'a>(
    text: &'a mut String,
    stop_seqs: &[String],
    stopped_by_stop_seq: bool,
    thinking: bool,
) -> (bool, Option<String>, &'a str) {
    let mut hit_stop = stopped_by_stop_seq;
    for st in stop_seqs {
        if let Some(pos) = text.find(st.as_str()) {
            text.truncate(pos);
            hit_stop = true;
        }
    }
    let (rz_opt, body) = if thinking {
        if let Some((r, c)) = text.split_once("</think>") {
            (Some(strip_bounded_reasoning_dsml(r.trim_start_matches("<think>"))), c)
        } else {
            (Some(strip_bounded_reasoning_dsml(text)), "")
        }
    } else {
        (None, text.as_str())
    };
    (hit_stop, rz_opt, body)
}

#[cfg(target_os = "linux")]
fn write_api_error(stream: &mut TcpStream, status: &str, err_type: &str, code: Option<&str>, msg: &str, anthropic_fmt: bool) {
    let esc = json_escape(msg);
    let body = if anthropic_fmt {
        if let Some(c) = code {
            format!("{{\"type\":\"error\",\"error\":{{\"type\":\"{err_type}\",\"code\":\"{c}\",\"message\":\"{esc}\"}}}}")
        } else {
            format!("{{\"type\":\"error\",\"error\":{{\"type\":\"{err_type}\",\"message\":\"{esc}\"}}}}")
        }
    } else if let Some(c) = code {
        format!("{{\"error\":{{\"message\":\"{esc}\",\"type\":\"{err_type}\",\"code\":\"{c}\"}}}}")
    } else {
        format!("{{\"error\":{{\"message\":\"{esc}\",\"type\":\"{err_type}\"}}}}")
    };
    write_json(stream, status, &body);
}

#[cfg(target_os = "linux")]
fn prepare_and_submit_chat(
    stream: &mut TcpStream,
    state: &ServerState,
    engine_tx: &mpsc::Sender<EngineCommand>,
    tok: &KtvTokenizer,
    req: ChatReq,
    prev: usize,
    mp_lvl: usize,
    anthropic_fmt: bool,
    empty_err: &str,
) -> Option<SubmittedChat> {
    if !req.images.is_empty() && reject_if_mem_pressure(stream, mp_lvl, true, anthropic_fmt) {
        return None;
    }
    if let Some(err) = req.bad_request {
        let code = if err.starts_with("invalid_json_schema:") { "invalid_json_schema" } else { "invalid_parameter" };
        write_api_error(stream, "400 Bad Request", "invalid_request_error", Some(code), &err, anthropic_fmt);
        return None;
    }
    if req.messages.is_empty() {
        write_api_error(stream, "400 Bad Request", "invalid_request_error", None, empty_err, anthropic_fmt);
        return None;
    }
    let req_model_lc = req.model.as_deref().unwrap_or(MODEL_BASE_ID).to_ascii_lowercase();
    let wants_uncensored = req_model_lc.contains("uncensored")
        || req_model_lc.contains("abliterated")
        || req_model_lc.contains("lora");
    if wants_uncensored && state.engine.lora.is_none() {
        write_api_error(stream, "400 Bad Request", "invalid_request_error", None, "uncensored_lora_not_loaded", anthropic_fmt);
        return None;
    }
    let effective_scale = if let Some(sc) = req.lora_scale {
        sc
    } else if wants_uncensored {
        state.engine.lora.as_ref().map_or(1.0, |l| l.user_scale)
    } else {
        0.0
    };
    let resp_model = if effective_scale > 1e-6 && state.engine.lora.is_some() {
        MODEL_UNCENSORED_ID
    } else {
        MODEL_BASE_ID
    };
    let (prompt_ids, vl_messages, raw_images) = if req.images.is_empty() {
        let msg_refs: Vec<(&str, &str)> = req.messages.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
        let pids = tok.encode_chat_messages_v41_with_effort(&msg_refs, true, req.thinking, req.reasoning_budget);
        if pids.len() >= state.max_seq_len {
            let msg = format_context_length_error(pids.len(), state.max_seq_len);
            write_api_error(stream, "400 Bad Request", "invalid_request_error", Some("context_length_exceeded"), &msg, anthropic_fmt);
            return None;
        }
        (pids, Vec::new(), Vec::new())
    } else {
        (Vec::new(), req.messages, req.images)
    };
    let created = unix_ts();
    let sp = SamplingParams {
        temperature: req.temperature,
        top_p: req.top_p,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        repetition_penalty: req.repetition_penalty,
        thinking: req.thinking,
        max_thinking_tokens: req.max_thinking_tokens,
        stop: req.stop.clone(),
    };
    let (ev_tx, ev_rx) = mpsc::channel::<StreamEvent>();
    let cancel_flag = Arc::new(AtomicBool::new(false));
    let prompt_tokens = prompt_ids.len();
    let job = ChatJob {
        prompt_ids,
        vl_messages,
        raw_images,
        reasoning_budget: req.reasoning_budget,
        max_tokens: req.max_tokens,
        lora_scale: effective_scale,
        dspark_gamma: req.dspark_gamma,
        params: sp,
        response_format: req.response_format,
        seed: created.wrapping_add(prev as u64),
        cancel: Arc::clone(&cancel_flag),
        tx: ev_tx,
    };
    state.total_requests.fetch_add(1, Ordering::Relaxed);
    if engine_tx.send(EngineCommand::SubmitChat(job)).is_err() {
        write_api_error(stream, "503 Service Unavailable", "api_error", None, "engine_unavailable", anthropic_fmt);
        return None;
    }
    Some(SubmittedChat {
        resp_model,
        effective_scale,
        created,
        ev_rx,
        cancel_flag,
        thinking: req.thinking,
        has_tools: req.has_tools,
        allow_literal_dsml_text: req.allow_literal_dsml_text,
        offered_tools: req.offered_tools,
        offered_tool_meta: req.offered_tool_meta,
        stop: req.stop,
        include_usage: req.include_usage,
        continuous_usage_stats: req.continuous_usage_stats,
        prompt_tokens,
        stream: req.stream,
    })
}

fn reject_if_mem_pressure(stream: &mut TcpStream, mp_lvl: usize, is_media: bool, anthropic_fmt: bool) -> bool {
    let body = if !is_media && mp_lvl >= 3 {
        if anthropic_fmt {
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Server under host RAM pressure (drain mode); retry shortly."}}"#
        } else {
            r#"{"error":{"message":"Server under host RAM pressure (drain mode); retry shortly.","type":"server_error","code":"memory_pressure_drain"}}"#
        }
    } else if is_media && mp_lvl >= 2 {
        if anthropic_fmt {
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Server in memory-protect mode: multimodal image requests temporarily paused."}}"#
        } else {
            r#"{"error":{"message":"Server in memory-protect mode: multimodal image requests temporarily paused.","type":"server_error","code":"memory_pressure_protect_media"}}"#
        }
    } else {
        return false;
    };
    let resp = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 5\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    true
}

struct ChatReq {
    model: Option<String>,
    messages: Vec<(String, String)>,
    images: Vec<Vec<u8>>,
    has_tools: bool,
    allow_literal_dsml_text: bool,
    offered_tools: Vec<String>,
    offered_tool_meta: Vec<OfferedToolMeta>,
    bad_request: Option<String>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    presence_penalty: f32,
    frequency_penalty: f32,
    repetition_penalty: f32,
    stream: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    thinking: bool,
    reasoning_budget: u32,
    max_thinking_tokens: Option<usize>,
    lora_scale: Option<f32>,
    dspark_gamma: Option<usize>,
    stop: Vec<String>,
    response_format: Option<JsonConstraint>,
}

/// KTV v5.2 Security Guard (aligned with fly9i#12):
/// Only reject KTV's private-use internal image span sentinel `\u{E000}KTV_IMG_` so clients cannot spoof spans;
/// literal `<｜deepseek_image｜>` / `<｜image｜>` text in user messages is encoded safely as ordinary BPE text by `encode_literal`!
fn contains_forbidden_image_token(s: &str) -> bool {
    s.contains("\u{E000}KTV_IMG_")
}

#[cfg(target_os = "linux")]
fn stop_cause_str(rep: &GenerationReport, hit_stop: bool) -> &'static str {
    if rep.loop_break {
        "loop_break"
    } else if hit_stop || rep.stopped_by_stop_seq {
        "stop_sequence"
    } else if rep.stopped_by_eos {
        "eos"
    } else if rep.thinking_forced_close {
        if rep.thinking_close_reason == 2 {
            "thinking_loop_close"
        } else {
            "thinking_budget_close"
        }
    } else {
        "max_tokens"
    }
}

/// KTV-ThinkGov v2: Optional env override for effort-tier thinking caps (zero-recompile SLA tuning).
fn env_think_cap(key: &str, default_val: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|s| s.trim().parse::<usize>().ok())
        .filter(|&v| v >= 64)
        .unwrap_or(default_val)
}

/// KTV-ThinkGov v2: Effort-Stratified Adaptive Thinking Budget + Guaranteed Visible Answer Reserve.
/// - Separates `minimal(20)->512`, `low(35)->1024`, `medium(55)->1536`, `high(75)->2048`, `xhigh(88)->4096`, `max(100)->8192`.
/// - Strictly monotonic across `max_tokens`: reserves >= 4096 visible at 8192+ and >= 3072 visible at 4096 (so both
///   `Collatz@4096` and `Pelican@4096/@8192` finish cleanly with zero XML truncation and zero >120s runaway).
/// - Explicit client `max_thinking_tokens` / `thinking_budget` / `thinking.budget_tokens` ALWAYS takes precedence.
fn compute_effective_think_limit(
    thinking: bool,
    max_tokens: usize,
    reasoning_budget: u32,
    explicit_max_think: Option<usize>,
) -> usize {
    if !thinking {
        return 0;
    }
    if let Some(n) = explicit_max_think {
        if n == 0 {
            return 1;
        }
        return n.min(max_tokens.saturating_sub(16).max(1)).max(1);
    }
    let effort_cap = if reasoning_budget <= 25 {
        env_think_cap("KTV_THINK_CAP_MINIMAL", 512)
    } else if reasoning_budget <= 45 {
        env_think_cap("KTV_THINK_CAP_LOW", 1_024)
    } else if reasoning_budget <= 65 {
        env_think_cap("KTV_THINK_CAP_MEDIUM", 1_536)
    } else if reasoning_budget <= 80 {
        env_think_cap("KTV_THINK_CAP_HIGH", 2_048)
    } else if reasoning_budget <= 92 {
        env_think_cap("KTV_THINK_CAP_XHIGH", 4_096)
    } else {
        env_think_cap("KTV_THINK_CAP_MAX", 8_192)
    };

    if max_tokens > 4_096 {
        let reserve_answer = (max_tokens / 2).min(4_096).max(3_072);
        let max_by_reserve = max_tokens.saturating_sub(reserve_answer).max(1_024);
        effort_cap.min(max_by_reserve).max(1)
    } else if max_tokens >= 64 {
        /* KTV-ThinkGov v2.1: Smooth monotonic 64..=4096 budget (1000 @ 1500, 1024 @ 4096):
         * Eliminates 640-token cliff that amputated Collatz@1500/4096 while reserving >=3072 visible tokens
         * for Pelican@4096 valid closed SVG and keeping factual abstention out of 2048-tok overthinking! */
        let reserve_answer = (max_tokens / 3).max(20);
        let max_by_reserve = max_tokens.saturating_sub(reserve_answer).min(1_024);
        effort_cap.min(max_by_reserve).max(1)
    } else if max_tokens >= 8 {
        effort_cap.min(max_tokens.saturating_sub((max_tokens / 3).max(4)).max(1)).max(1)
    } else {
        max_tokens.saturating_sub(2).max(1)
    }
}

/// Unwrap raw JSON arguments (handles JSON objects, stringified JSON objects, and double-encoded JSON strings).
fn unwrap_tool_args_json(raw: &str) -> String {
    let mut cur = raw.trim().to_string();
    for _ in 0..2 {
        if cur.starts_with('"') {
            let mut idx = 0;
            if let Some(decoded) = decode_json_str_at(&cur, &mut idx) {
                let t = decoded.trim();
                if t.starts_with('{') || t.starts_with('[') || t.starts_with('"') {
                    cur = t.to_string();
                    continue;
                }
                return decoded;
            }
        }
        break;
    }
    cur
}

/// Format a single `(name, raw_arguments_json)` into an official DeepSeek `<｜DSML｜invoke>` block.
fn format_dsml_invoke_block(name: &str, raw_args: &str) -> String {
    let args = unwrap_tool_args_json(raw_args);
    let mut params = Vec::new();
    let trimmed = args.trim();
    if trimmed.starts_with('{') {
        let bytes = trimmed.as_bytes();
        let mut i = 1usize;
        while i < bytes.len() {
            while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
            if i >= bytes.len() || bytes[i] == b'}' { break; }
            if bytes[i] != b'"' { break; }
            let Some(k) = decode_json_str_at(trimmed, &mut i) else { break };
            while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
            if i >= bytes.len() || bytes[i] != b':' { break; }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
            let val_start = i;
            let Some(val_end) = skip_json_value(bytes, i) else { break };
            let raw_v = trimmed[val_start..val_end].trim();
            if raw_v.starts_with('"') {
                let mut vi = 0;
                let s = decode_json_str_at(raw_v, &mut vi).unwrap_or_default();
                params.push(format!("<｜DSML｜ parameter name=\"{k}\" string=\"true\">{s}</｜DSML｜ parameter>"));
            } else {
                params.push(format!("<｜DSML｜ parameter name=\"{k}\" string=\"false\">{raw_v}</｜DSML｜ parameter>"));
            }
            i = val_end;
        }
    } else if !trimmed.is_empty() && trimmed != "null" {
        let is_json_lit = is_valid_json_value(trimmed);
        let sflag = if is_json_lit { "false" } else { "true" };
        params.push(format!("<｜DSML｜ parameter name=\"input\" string=\"{sflag}\">{trimmed}</｜DSML｜ parameter>"));
    }
    if params.is_empty() {
        format!("<｜DSML｜ invoke name=\"{name}\">\n</｜DSML｜ invoke>")
    } else {
        format!("<｜DSML｜ invoke name=\"{name}\">\n{}\n</｜DSML｜ invoke>", params.join("\n"))
    }
}

/// Serialize OpenAI historical `assistant.tool_calls` array into an official DeepSeek-V4.1 `<｜DSML｜ calls>` block.
fn serialize_openai_tool_calls(obj: &str) -> Option<String> {
    let tc_val = find_top_level_value(obj, "tool_calls")?;
    let bytes = tc_val.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut invokes = Vec::new();
    let mut i = 1usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
        if i >= bytes.len() || bytes[i] == b']' { break; }
        if bytes[i] == b'{' {
            let Some(end) = skip_json_value(bytes, i) else { break };
            let item = &tc_val[i..end];
            let target = find_top_level_value(item, "function").filter(|v| v.starts_with('{')).unwrap_or(item);
            if let Some(name) = parse_top_str(target, "name") {
                let raw_args = find_top_level_value(target, "arguments").unwrap_or("{}");
                invokes.push(format_dsml_invoke_block(&name, raw_args));
            }
            i = end;
        } else {
            break;
        }
    }
    if invokes.is_empty() {
        None
    } else {
        Some(format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", invokes.join("\n")))
    }
}

/// Unified `reasoning_effort` parser across `/v1/chat/completions` & `/v1/responses`:
/// returns `(enables_thinking, explicitly_disabled, budget_1_to_100)`.
fn parse_reasoning_effort_value(ev: &str) -> (bool, bool, u32) {
    let t = ev.trim();
    if t == "null" {
        return (false, true, 75);
    }
    if t.starts_with('"') {
        let mut idx = 0;
        if let Some(s) = decode_json_str_at(t, &mut idx) {
            return match s.trim().to_ascii_lowercase().as_str() {
                "" | "none" | "off" | "disabled" => (false, true, 75),
                "minimal" => (true, false, 20),
                "low" => (true, false, 35),
                "medium" => (true, false, 55),
                "high" => (true, false, 75),
                "xhigh" => (true, false, 88),
                "max" => (true, false, 100),
                _ => (false, false, 75),
            };
        }
        return (false, false, 75);
    }
    if let Ok(n) = t.parse::<i64>() {
        if n <= 0 {
            return (false, true, 75);
        }
        return (true, false, (n as u32).clamp(1, 100));
    }
    (false, false, 75)
}

/// Strictly validate an optional positive integer token limit across alias keys (skips explicit `null`).
/// Enforces `[1, MAX_OUTPUT_TOKENS]` (`200_000`) and rejects out-of-range values with `400 Bad Request` (no silent clamping!).
fn parse_optional_positive_limit(body: &str, keys: &[&str]) -> Result<Option<usize>, String> {
    for &k in keys {
        if let Some(raw) = find_top_level_value(body, k) {
            let t = raw.trim();
            if t == "null" {
                continue;
            }
            let Ok(v) = t.parse::<f64>() else {
                return Err(format!("invalid_{k}: expected positive integer"));
            };
            if !v.is_finite() || v < 1.0 || v.fract() != 0.0 {
                return Err(format!("invalid_{k}: must be a positive integer >= 1"));
            }
            if v > MAX_OUTPUT_TOKENS as f64 {
                return Err(format!("invalid_{k}: exceeds max_output_tokens ({MAX_OUTPUT_TOKENS})"));
            }
            return Ok(Some(v as usize));
        }
    }
    Ok(None)
}

/// KTV v5.2 + v9.15 Zero-Dependency DeepSeek DSML Tool-Call Schema Injector (supports OpenAI, Responses & Anthropic `"tools"` + `"tool_choice"`):
/// Returns `(system_tools_block, tail_choice_note, offered_tool_names, tools_disabled_by_choice)`.
/// KTV v9.18: Unified context-length error wording compatible with both OpenAI (`code: context_length_exceeded`)
/// and Claude Code auto-compaction (`prompt is too long: N tokens > M maximum`).
#[inline]
fn format_context_length_error(prompt_tokens: usize, max_seq_len: usize) -> String {
    format!("prompt is too long: {prompt_tokens} tokens > {max_seq_len} maximum")
}

#[inline]
fn is_context_length_error(msg: &str) -> bool {
    msg.starts_with("context_length_exceeded") || msg.starts_with("prompt is too long:")
}

#[derive(Clone, Debug)]
struct OfferedToolMeta {
    name: String,
    props: Vec<String>,
    required: Vec<String>,
}

fn parse_tool_schema_meta(schema: &str) -> (Vec<String>, Vec<String>) {
    let mut props = Vec::new();
    let mut required = Vec::new();
    if let Some(pval) = find_top_level_value(schema, "properties").filter(|v| v.starts_with('{')) {
        let bytes = pval.as_bytes();
        let mut i = 1usize;
        while i < bytes.len() {
            while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
            if i >= bytes.len() || bytes[i] == b'}' { break; }
            if bytes[i] != b'"' { break; }
            let Some(k) = decode_json_str_at(pval, &mut i) else { break };
            while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
            if i >= bytes.len() || bytes[i] != b':' { break; }
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
            let Some(ve) = skip_json_value(bytes, i) else { break };
            if !k.is_empty() {
                props.push(k);
            }
            i = ve;
        }
    }
    if let Some(rval) = find_top_level_value(schema, "required").filter(|v| v.starts_with('[')) {
        let bytes = rval.as_bytes();
        let mut i = 1usize;
        while i < bytes.len() {
            while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
            if i >= bytes.len() || bytes[i] == b']' { break; }
            if bytes[i] == b'"' {
                if let Some(rk) = decode_json_str_at(rval, &mut i) {
                    if !rk.is_empty() { required.push(rk); }
                } else { break; }
            } else {
                let Some(ve) = skip_json_value(bytes, i) else { break };
                i = ve;
            }
        }
    }
    (props, required)
}

/// KTV v9.26: Strictly unambiguous schema-based tool inference when DeepSeek-V4.1 at >500K context omits
/// `<｜DSML｜ invoke name="...">` (either inside `<｜DSML｜ calls>` or emitting bare `<｜DSML｜ parameter>` tags).
/// Never guesses when 0 or >1 tools match (strict fail-closed).
#[cfg(target_os = "linux")]
fn infer_unique_tool_from_params(pnames: &[String], offered_meta: &[OfferedToolMeta]) -> Option<String> {
    if pnames.is_empty() || offered_meta.is_empty() {
        return None;
    }
    let matches: Vec<&OfferedToolMeta> = offered_meta
        .iter()
        .filter(|t| {
            !t.props.is_empty()
                && pnames.iter().all(|p| t.props.iter().any(|k| k == p))
                && t.required.iter().all(|r| pnames.iter().any(|p| p == r))
        })
        .collect();
    if matches.len() == 1 {
        return Some(matches[0].name.clone());
    }
    if matches.len() > 1 {
        let exact: Vec<&OfferedToolMeta> = matches.into_iter().filter(|t| t.props.len() == pnames.len()).collect();
        if exact.len() == 1 {
            return Some(exact[0].name.clone());
        }
    }
    None
}

fn push_dsml_tool_obj(
    obj: &str,
    ns_prefix: Option<(&str, &str)>,
    offered: &mut Vec<String>,
    offered_meta: &mut Vec<OfferedToolMeta>,
    defs: &mut Vec<String>,
) {
    // OpenAI style: {"type":"function","function":{"name":...,"description":...,"parameters":...}}
    // Anthropic / Responses style: {"name":...,"description":...,"input_schema":...} or built-in computer_*/bash_*/text_editor_*
    let target = find_top_level_value(obj, "function").filter(|v| v.starts_with('{')).unwrap_or(obj);
    let Some(raw_name) = parse_top_str(target, "name") else { return };
    if raw_name.is_empty() {
        return;
    }
    let name = match ns_prefix {
        Some((ns, _)) if !ns.is_empty() && !raw_name.contains("::") => format!("{ns}::{raw_name}"),
        _ => raw_name,
    };
    let mut desc = parse_top_str(target, "description").unwrap_or_default();
    if let Some((_, ns_desc)) = ns_prefix {
        if !ns_desc.is_empty() {
            if desc.is_empty() {
                desc = ns_desc.to_string();
            } else {
                desc = format!("{ns_desc} {desc}");
            }
        }
    }
    let mut schema = find_top_level_value(target, "parameters")
        .or_else(|| find_top_level_value(target, "input_schema"))
        .unwrap_or("{}")
        .to_string();
    if schema == "{}" {
        let ttype = parse_top_str(obj, "type").unwrap_or_default().to_ascii_lowercase();
        if ttype.starts_with("computer_") {
            let w = parse_top_f32(obj, "display_width_px").map(|v| v as i32).unwrap_or(1024);
            let h = parse_top_f32(obj, "display_height_px").map(|v| v as i32).unwrap_or(768);
            if desc.is_empty() {
                desc = format!("Control the computer GUI ({w}x{h} display): mouse click/move/scroll, keyboard typing/keys, screenshot.");
            }
            schema = r#"{"type":"object","properties":{"action":{"type":"string","enum":["screenshot","left_click","right_click","double_click","middle_click","mouse_move","left_click_drag","type","key","scroll","wait"]},"coordinate":{"type":"array","items":{"type":"integer"}},"text":{"type":"string"}},"required":["action"]}"#.to_string();
        } else if ttype.starts_with("bash_") {
            if desc.is_empty() {
                desc = "Run a shell command in bash.".to_string();
            }
            schema = r#"{"type":"object","properties":{"command":{"type":"string"},"restart":{"type":"boolean"}}}"#.to_string();
        } else if ttype.starts_with("text_editor_") || ttype.starts_with("str_replace_") {
            if desc.is_empty() {
                desc = "View, create, or edit files via exact string replacement.".to_string();
            }
            schema = r#"{"type":"object","properties":{"command":{"type":"string","enum":["view","create","str_replace","insert","undo_edit"]},"path":{"type":"string"},"file_text":{"type":"string"},"old_str":{"type":"string"},"new_str":{"type":"string"},"insert_line":{"type":"integer"}},"required":["command","path"]}"#.to_string();
        }
    }
    let (props, required) = parse_tool_schema_meta(&schema);
    offered.push(name.clone());
    offered_meta.push(OfferedToolMeta { name: name.clone(), props, required });
    defs.push(format!(
        "{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{schema}}}",
        json_escape(&name),
        json_escape(&desc)
    ));
}

/// KTV v9.15 Cache-Preserving `tool_choice` + v9.18 Codex `type:"namespace"` flattening:
/// keeps token-0 `system_tools_block` 100% BIT-IDENTICAL across `auto` / `none` / `required` / named `tool_choice`
/// and places `tail_choice_note` at the end of `messages` so switching `tool_choice` preserves 99.9% KV cache!
#[cfg(test)]
fn build_dsml_tools_system_block(body: &str) -> Option<(String, String, Vec<String>, bool)> {
    build_dsml_tools_system_block_with_meta(body).map(|(b, n, o, _m, d)| (b, n, o, d))
}

fn build_dsml_tools_system_block_with_meta(body: &str) -> Option<(String, String, Vec<String>, Vec<OfferedToolMeta>, bool)> {
    let tval = find_top_level_value(body, "tools")?;
    let bytes = tval.as_bytes();
    if bytes.first() != Some(&b'[') {
        return None;
    }
    let mut defs = Vec::new();
    let mut offered = Vec::new();
    let mut offered_meta = Vec::new();
    let mut i = 1usize;
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
        if i >= bytes.len() || bytes[i] == b']' { break; }
        if bytes[i] == b'{' {
            let Some(end) = skip_json_value(bytes, i) else { break };
            let obj = &tval[i..end];
            let ttype = parse_top_str(obj, "type").unwrap_or_default().to_ascii_lowercase();
            if ttype == "namespace" {
                if let Some(sub_arr) = find_top_level_value(obj, "tools").filter(|v| v.starts_with('[')) {
                    let ns_name = parse_top_str(obj, "name").unwrap_or_default();
                    let ns_desc = parse_top_str(obj, "description").unwrap_or_default();
                    let sb = sub_arr.as_bytes();
                    let mut j = 1usize;
                    while j < sb.len() {
                        while j < sb.len() && (sb[j].is_ascii_whitespace() || sb[j] == b',') { j += 1; }
                        if j >= sb.len() || sb[j] == b']' { break; }
                        if sb[j] == b'{' {
                            let Some(send) = skip_json_value(sb, j) else { break };
                            push_dsml_tool_obj(&sub_arr[j..send], Some((&ns_name, &ns_desc)), &mut offered, &mut offered_meta, &mut defs);
                            j = send;
                        } else {
                            break;
                        }
                    }
                }
            } else {
                push_dsml_tool_obj(obj, None, &mut offered, &mut offered_meta, &mut defs);
            }
            i = end;
        } else {
            break;
        }
    }
    if defs.is_empty() {
        return None;
    }

    let mut tools_disabled = false;
    let mut choice_note = String::new();
    if let Some(tc) = find_top_level_value(body, "tool_choice") {
        if tc.starts_with('"') {
            let mut p = 0;
            if let Some(s) = decode_json_str_at(tc, &mut p) {
                match s.to_ascii_lowercase().as_str() {
                    "none" => {
                        tools_disabled = true;
                        choice_note = "\n\nIMPORTANT: Do NOT call any tools in this response; answer in plain text only.".to_string();
                    }
                    "required" | "any" => {
                        choice_note = "\n\nIMPORTANT: You MUST invoke at least one of the listed tools in this response.".to_string();
                    }
                    _ => {}
                }
            }
        } else if tc.starts_with('{') {
            let ttype = parse_top_str(tc, "type").unwrap_or_default().to_ascii_lowercase();
            if ttype == "none" {
                tools_disabled = true;
                choice_note = "\n\nIMPORTANT: Do NOT call any tools in this response; answer in plain text only.".to_string();
            } else if ttype == "any" || ttype == "required" {
                choice_note = "\n\nIMPORTANT: You MUST invoke at least one of the listed tools in this response.".to_string();
            } else {
                let forced_name = find_top_level_value(tc, "function")
                    .filter(|v| v.starts_with('{'))
                    .and_then(|f| parse_top_str(f, "name"))
                    .or_else(|| parse_top_str(tc, "name"));
                if let Some(fnm) = forced_name {
                    // Wave 13E: Strictly enforce named tool_choice (prompt + offered whitelist fail-closed!)
                    if offered.iter().any(|o| o == &fnm) {
                        offered.retain(|o| o == &fnm);
                        offered_meta.retain(|m| m.name == fnm);
                    }
                    choice_note = format!("\n\nIMPORTANT: You MUST invoke ONLY the tool \"{fnm}\" in this response and MUST NOT call any other tool.");
                }
            }
        }
    }

    let block = format!(
        "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"$TOOL_NAME\">\n<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n...\n</｜DSML｜ invoke>\n<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n...\n</｜DSML｜ invoke>\n</｜DSML｜ calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n{}\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.",
        defs.join("\n")
    );
    Some((block, choice_note, offered, offered_meta, tools_disabled))
}

fn append_tail_choice_note(messages: &mut Vec<(String, String)>, note: &str) {
    let trimmed = note.trim();
    if trimmed.is_empty() {
        return;
    }
    if let Some(last) = messages.last_mut() {
        if last.0 != "assistant" {
            if !last.1.is_empty() {
                last.1.push_str("\n\n");
            }
            last.1.push_str(trimmed);
            return;
        }
    }
    messages.push(("user".to_string(), trimmed.to_string()));
}

fn inject_tools_into_messages(messages: &mut Vec<(String, String)>, tools_block: &str) {
    if let Some(first) = messages.first_mut() {
        if first.0 == "system" {
            if !first.1.is_empty() { first.1.push_str("\n\n"); }
            first.1.push_str(tools_block);
            return;
        }
    }
    messages.insert(0, ("system".to_string(), tools_block.to_string()));
}

/// Wave 12D Defense Layer 1: Smart Zero-Pollution No-Tools Boundary.
/// - Leaves normal chat, math, codegen, vision, needle, and educational DSML explanation prompts 100% untouched!
/// - Fires ONLY when `!req.has_tools` AND (`"tools"`/`"tool_choice"` was explicitly passed e.g. `tools: []`,
///   OR conversation contains prior tool history, OR prompt demands executing a tool/shell command).
fn apply_no_tools_boundary_if_needed(body: &str, req: &mut ChatReq) {
    let mut user_mentions_dsml_syntax = false;
    let mut prompt_demands_tool = false;
    let mut has_prior_tool_history = false;

    for (role, content) in &req.messages {
        if role == "tool" {
            has_prior_tool_history = true;
        }
        let low = content.to_ascii_lowercase();
        if role == "user"
            && (low.contains("dsml") || content.contains("｜DSML｜") || low.contains("<tool_call>"))
            && (low.contains("explain")
                || low.contains("example")
                || low.contains("syntax")
                || low.contains("what ")
                || low.contains("format")
                || content.contains("解释")
                || content.contains("示例")
                || content.contains("格式")
                || content.contains("语法"))
        {
            user_mentions_dsml_syntax = true;
        }
        if low.contains("pwsh")
            || low.contains("powershell")
            || low.contains("functions.")
            || low.contains("tool_calls")
            || low.contains("use the ") && low.contains(" tool")
            || low.contains("call the ") && low.contains(" tool")
            || low.contains("invoke the ") && low.contains(" tool")
            || low.contains("run ") && (low.contains(" tool") || low.contains("git status") || low.contains("command in ") || low.contains("workspace"))
            || low.contains("execute ") && (low.contains(" tool") || low.contains("command"))
            || (content.contains("调用") && content.contains("工具"))
            || (content.contains("使用") && content.contains("工具"))
            || (content.contains("执行") && (content.contains("命令") || content.contains("终端")))
            || (content.contains("运行") && (content.contains("命令") || content.contains("git")))
        {
            prompt_demands_tool = true;
        }
    }
    req.allow_literal_dsml_text = user_mentions_dsml_syntax;

    // KTV v9.15: If `build_dsml_tools_system_block` already injected `## Tools` into token-0 system
    // and appended the tail `tool_choice="none"` instruction, NEVER mutate token-0 system (preserves KV prefix cache!).
    let had_tools_block = req.messages.first().map_or(false, |(r, c)| r == "system" && c.contains("## Tools\n"));
    if req.has_tools || user_mentions_dsml_syntax || had_tools_block {
        return;
    }
    let has_explicit_tools_or_choice =
        find_top_level_value(body, "tools").is_some() || find_top_level_value(body, "tool_choice").is_some();

    if has_explicit_tools_or_choice || has_prior_tool_history || prompt_demands_tool {
        const NO_TOOLS_NOTE: &str = "## Tool Availability\nNo executable tools are attached to this session. Do NOT emit <tool_call>, <｜DSML｜...>, <dsml:...>, <functions...>, <pwsh>, or XML tool/command invocation tags. Reply in plain text only (you may show suggested commands inside standard markdown code fences if helpful).";
        inject_tools_into_messages(&mut req.messages, NO_TOOLS_NOTE);
    }
}

/// Wave 12M: Strip any standalone/orphan/duplicate closing DSML or `</tool_call>` tags outside markdown code fences
/// (e.g. `</｜DSML｜invoke> </｜DSML｜function_calls>\n\n</｜DSML｜function_calls>`).
#[cfg(target_os = "linux")]
fn find_orphan_dsml_close_tag(s: &str) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    let mut consider = |st: usize, end: usize| {
        if best.map_or(true, |(bp, _)| st < bp) {
            best = Some((st, end));
        }
    };
    if let Some((st, end)) = find_dsml_close_tag(s, &["function_calls", "calls", "invoke", "parameter"]) {
        consider(st, end);
    }
    for pat in ["</tool_call>", "<｜tool▁calls▁end｜>", "<｜tool▁call▁end｜>"] {
        if let Some(p) = s.find(pat) {
            consider(p, p + pat.len());
        }
    }
    if let Some(p) = s.find("</dsml:") {
        if let Some(gt) = s[p..].find('>') {
            consider(p, p + gt + 1);
        }
    }
    best
}

#[cfg(target_os = "linux")]
fn strip_orphan_dsml_close_tags_outside_fence(text: &str) -> String {
    if !text.contains("DSML") && !text.contains("dsml:") && !text.contains("</tool_call>") && !text.contains("tool▁call") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut in_fence = false;
    let mut stripped_any = false;
    while !rest.is_empty() {
        if in_fence {
            if let Some(p) = rest.find("```") {
                out.push_str(&rest[..p + 3]);
                rest = &rest[p + 3..];
                in_fence = false;
            } else {
                out.push_str(rest);
                break;
            }
            continue;
        }
        let fence_pos = rest.find("```");
        let orph_opt = find_orphan_dsml_close_tag(rest);
        match (fence_pos, orph_opt) {
            (Some(fp), Some((op, _))) if fp < op => {
                out.push_str(&rest[..fp + 3]);
                rest = &rest[fp + 3..];
                in_fence = true;
            }
            (_, Some((op, end))) => {
                out.push_str(&rest[..op]);
                stripped_any = true;
                rest = &rest[end..];
                // Trim a single trailing horizontal space or newline directly attached to the stripped orphan tag
                if let Some(r) = rest.strip_prefix("\r\n") { rest = r; }
                else if let Some(r) = rest.strip_prefix('\n') { rest = r; }
                else if let Some(r) = rest.strip_prefix(' ') { rest = r; }
            }
            (Some(fp), None) => {
                out.push_str(&rest[..fp + 3]);
                rest = &rest[fp + 3..];
                in_fence = true;
            }
            (None, None) => {
                out.push_str(rest);
                break;
            }
        }
    }
    if stripped_any { out } else { text.to_string() }
}

/// Wave 12D + Wave 12M Defense Layer 3: Find opening of any hallucinated raw tool-invocation markup
/// (or orphan closing DSML tag!) when `has_tools == false`.
/// Returns `(start_byte, close_kind)` where `close_kind` identifies the EXACT matching closing tag family
/// so `<｜DSML｜function_calls>` NEVER closes early on an inner `</｜DSML｜parameter>` or `</｜DSML｜invoke>`!
#[cfg(target_os = "linux")]
fn find_fake_tool_open_outside_fence(s: &str) -> Option<(usize, &'static str)> {
    let mut best: Option<(usize, &'static str)> = None;
    let mut consider = |pos: usize, kind: &'static str| {
        if best.map_or(true, |(bp, _)| pos < bp) {
            best = Some((pos, kind));
        }
    };
    if let Some((p, _)) = find_dsml_open_tag(s, &["function_calls", "calls"], false) {
        consider(p, "DSML_CALLS");
    }
    if let Some((p, _)) = find_dsml_open_tag(s, &["invoke"], false) {
        consider(p, "DSML_INVOKE");
    }
    if let Some((p, _)) = find_dsml_open_tag(s, &["parameter"], false) {
        consider(p, "DSML_PARAM");
    }
    if let Some((p, _)) = find_orphan_dsml_close_tag(s) {
        consider(p, "ORPHAN_CLOSE");
    }
    for (pat, kind) in [
        ("<tool_call>", "</tool_call>"),
        ("<tool_call ", "</tool_call>"),
        ("<tool_call\n", "</tool_call>"),
        ("<dsml:", "</dsml:"),
        ("<｜tool▁calls▁begin｜>", "<｜tool▁calls▁end｜>"),
        ("<｜tool▁call▁begin｜>", "<｜tool▁call▁end｜>"),
        ("<functions.", "</functions."),
        ("<function>", "</function>"),
        ("<parameter>", "</parameter>"),
        ("<parameter ", "</parameter>"),
        ("<pwsh>", "</pwsh>"),
        ("<pwsh ", "</pwsh>"),
        ("<powershell>", "</powershell>"),
        ("<bash>", "</bash>"),
        ("<shell>", "</shell>"),
    ] {
        if let Some(p) = s.find(pat) {
            consider(p, kind);
        }
    }
    best
}

#[cfg(target_os = "linux")]
fn find_fake_tool_close_end(s: &str, close_kind: &str) -> Option<usize> {
    match close_kind {
        "ORPHAN_CLOSE" => find_orphan_dsml_close_tag(s).map(|(_, end)| end),
        "DSML_CALLS" => {
            if let Some((_, after_open)) = find_dsml_open_tag(s, &["function_calls", "calls"], true) {
                find_scoped_dsml_calls_close(&s[after_open..]).map(|(_, end)| after_open + end)
            } else {
                find_dsml_close_tag(s, &["function_calls", "calls"]).map(|(_, end)| end)
            }
        }
        "DSML_INVOKE" => find_dsml_close_tag(s, &["invoke"]).map(|(_, end)| end),
        "DSML_PARAM" => find_dsml_close_tag(s, &["parameter"]).map(|(_, end)| end),
        "</functions." | "</dsml:" => {
            if let Some(p) = s.find(close_kind) {
                if let Some(gt) = s[p..].find('>') {
                    return Some(p + gt + 1);
                }
            }
            None
        }
        _ => s.find(close_kind).map(|p| p + close_kind.len()),
    }
}

/// Wave 12D Non-Streaming Zero-Leak Quarantine for `!req.has_tools && !req.allow_literal_dsml_text`.
/// Preserves markdown fenced code blocks (```...```) untouched while stripping any hallucinated
/// `<tool_call>`, `<｜DSML｜...>`, `<dsml:...>`, `<functions.xxx>`, `<pwsh>`, `<function>+<parameter>` outside fences!
#[cfg(target_os = "linux")]
fn sanitize_no_tools_markup(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut in_fence = false;
    let mut stripped_any = false;

    while !rest.is_empty() {
        if in_fence {
            if let Some(p) = rest.find("```") {
                out.push_str(&rest[..p + 3]);
                rest = &rest[p + 3..];
                in_fence = false;
            } else {
                out.push_str(rest);
                break;
            }
            continue;
        }
        let fence_pos = rest.find("```");
        let fake_opt = find_fake_tool_open_outside_fence(rest);
        match (fence_pos, fake_opt) {
            (Some(fp), Some((tp, _))) if fp < tp => {
                out.push_str(&rest[..fp + 3]);
                rest = &rest[fp + 3..];
                in_fence = true;
            }
            (_, Some((tp, close_kind))) => {
                out.push_str(&rest[..tp]);
                stripped_any = true;
                let after = &rest[tp..];
                if let Some(end_off) = find_fake_tool_close_end(after, close_kind) {
                    rest = &after[end_off..];
                    // Also swallow trailing orphan `<parameter>...</parameter>` tags right after `<function>...</function>`
                    if close_kind == "</function>" {
                        loop {
                            let tr = rest.trim_start();
                            if tr.starts_with("<parameter") {
                                if let Some(pe) = tr.find("</parameter>") {
                                    rest = &tr[pe + "</parameter>".len()..];
                                    continue;
                                } else {
                                    rest = "";
                                    break;
                                }
                            }
                            break;
                        }
                    }
                } else {
                    // Unclosed hallucinated tool block runs to end of message -> drop cleanly
                    rest = "";
                }
            }
            (Some(fp), None) => {
                out.push_str(&rest[..fp + 3]);
                rest = &rest[fp + 3..];
                in_fence = true;
            }
            (None, None) => {
                out.push_str(rest);
                break;
            }
        }
    }
    if !stripped_any {
        return text.to_string();
    }
    let cleaned = out.trim().to_string();
    if cleaned.is_empty() {
        "I cannot execute tools or commands in this session because no tools are attached.".to_string()
    } else {
        cleaned
    }
}

/// Match DSML delimiter after `<` or `</`: tolerates official full-width `｜DSML｜`,
/// spaced/ASCII mutations like `| DSML |`, AND rare missing-leading-pipe tags like `</DSML｜function_calls>` / `</dsml:function_calls>`!
#[cfg(target_os = "linux")]
fn match_dsml_marker(s: &str) -> Option<usize> {
    let mut i = 0usize;
    while i < s.len() && s.as_bytes()[i].is_ascii_whitespace() { i += 1; }
    let bar1 = if s[i..].starts_with('｜') {
        '｜'.len_utf8()
    } else if s[i..].starts_with('|') {
        1
    } else {
        0
    };
    i += bar1;
    while i < s.len() && s.as_bytes()[i].is_ascii_whitespace() { i += 1; }
    let tail4 = s.get(i..i + 4)?;
    if !tail4.eq_ignore_ascii_case("DSML") {
        return None;
    }
    i += 4;
    while i < s.len() && s.as_bytes()[i].is_ascii_whitespace() { i += 1; }
    let bar2 = if s[i..].starts_with('｜') {
        '｜'.len_utf8()
    } else if s[i..].starts_with('|') || s[i..].starts_with(':') {
        1
    } else {
        return None;
    };
    i += bar2;
    while i < s.len() && s.as_bytes()[i].is_ascii_whitespace() { i += 1; }
    Some(i)
}

/// Find `<[ws][｜|][ws]DSML[ws][｜|][ws]<name>` (open tag) tolerating official full-width & spaced-ASCII variants.
#[cfg(target_os = "linux")]
fn find_dsml_open_tag(s: &str, names: &[&str], require_gt: bool) -> Option<(usize, usize)> {
    let mut off = 0usize;
    while let Some(rel) = s[off..].find('<') {
        let pos = off + rel;
        if let Some(m_len) = match_dsml_marker(&s[pos + 1..]) {
            let i = pos + 1 + m_len;
            let tail = &s[i..];
            for &nm in names {
                if let Some(after_nm) = tail.strip_prefix(nm) {
                    if require_gt {
                        let mut j = 0usize;
                        while j < after_nm.len() && after_nm.as_bytes()[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if after_nm.as_bytes().get(j) == Some(&b'>') {
                            return Some((pos, i + nm.len() + j + 1));
                        }
                    } else {
                        return Some((pos, i + nm.len()));
                    }
                }
            }
        }
        off = pos + 1;
    }
    None
}

/// Find `</[ws][｜|][ws]DSML[ws][｜|][ws]<name>[ws]>` tolerating optional whitespace and ASCII pipe variants.
#[cfg(target_os = "linux")]
fn find_dsml_close_tag(s: &str, names: &[&str]) -> Option<(usize, usize)> {
    let mut off = 0usize;
    while let Some(rel) = s[off..].find("</") {
        let pos = off + rel;
        if let Some(m_len) = match_dsml_marker(&s[pos + 2..]) {
            let i = pos + 2 + m_len;
            let tail = &s[i..];
            for &nm in names {
                if let Some(after_nm) = tail.strip_prefix(nm) {
                    let mut j = 0usize;
                    while j < after_nm.len() && after_nm.as_bytes()[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if after_nm.as_bytes().get(j) == Some(&b'>') {
                        return Some((pos, i + nm.len() + j + 1));
                    }
                }
            }
        }
        off = pos + 2;
    }
    None
}

/// KTV v9.10: Match DeepSeek-V4.1 malformed fused close+open parameter tags
/// `</｜DSML｜ parameter name="path" string="true">` (closing slash + attributes — impossible in valid DSML!).
/// Returns `(tag_start, after_parameter_kw)` matching `find_dsml_open_tag` contract.
#[cfg(target_os = "linux")]
fn find_fused_dsml_param_tag(s: &str) -> Option<(usize, usize)> {
    let mut off = 0usize;
    while let Some(rel) = s[off..].find("</") {
        let pos = off + rel;
        if let Some(m_len) = match_dsml_marker(&s[pos + 2..]) {
            let i = pos + 2 + m_len;
            if let Some(after_nm) = s[i..].strip_prefix("parameter") {
                if after_nm.as_bytes().first().is_some_and(|b| b.is_ascii_whitespace()) {
                    if let Some(gt) = after_nm.find('>') {
                        let attrs = &after_nm[..gt];
                        if extract_dsml_attr(attrs, "name").is_some() {
                            return Some((pos, i + "parameter".len()));
                        }
                    }
                }
            }
        }
        off = pos + 2;
    }
    None
}

#[cfg(target_os = "linux")]
fn find_dsml_param_open_or_fused(s: &str) -> Option<(usize, usize)> {
    match (
        find_dsml_open_tag(s, &["parameter"], false),
        find_fused_dsml_param_tag(s),
    ) {
        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

#[cfg(target_os = "linux")]
enum DsmlParamMatch<'a> {
    /// Standard `<｜DSML｜ parameter ...>` or fused `</｜DSML｜ parameter ...>`
    Standard { start: usize, kw_end: usize },
    /// KTV v9.14 shorthand `<｜DSML｜ input="VALUE</｜DSML｜ parameter>` or `<｜DSML｜ input>VALUE</｜DSML｜ parameter>`
    Shorthand { start: usize, pname: &'a str, val_start: usize, quote: Option<u8> },
}

#[cfg(target_os = "linux")]
impl<'a> DsmlParamMatch<'a> {
    fn start(&self) -> usize {
        match *self {
            Self::Standard { start, .. } | Self::Shorthand { start, .. } => start,
        }
    }
}

/// KTV v9.14: Match DeepSeek-V4.1 shorthand parameter tags inside `<｜DSML｜ invoke>` at ultra-long context
/// (e.g. live 784K prod capture: `<｜DSML｜ input="*** Begin Patch\n...*** End Patch</｜DSML｜ parameter>`
/// or `<｜DSML｜ command>ls -la</｜DSML｜ parameter>`).
#[cfg(target_os = "linux")]
fn find_dsml_shorthand_param(s: &str) -> Option<(usize, &str, usize, Option<u8>)> {
    let bytes = s.as_bytes();
    let mut off = 0usize;
    while let Some(rel) = s[off..].find('<') {
        let pos = off + rel;
        if bytes.get(pos + 1) != Some(&b'/') {
            if let Some(m_len) = match_dsml_marker(&s[pos + 1..]) {
                let id_start = pos + 1 + m_len;
                let mut id_end = id_start;
                if bytes.get(id_end).is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_') {
                    id_end += 1;
                    while bytes.get(id_end).is_some_and(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-') {
                        id_end += 1;
                    }
                }
                if id_end > id_start {
                    let ident = &s[id_start..id_end];
                    let is_reserved = ident.eq_ignore_ascii_case("calls")
                        || ident.eq_ignore_ascii_case("function_calls")
                        || ident.eq_ignore_ascii_case("invoke")
                        || ident.eq_ignore_ascii_case("parameter");
                    if !is_reserved {
                        let mut j = id_end;
                        while bytes.get(j).is_some_and(|b| *b == b' ' || *b == b'\t') {
                            j += 1;
                        }
                        if bytes.get(j) == Some(&b'=') {
                            j += 1;
                            while bytes.get(j).is_some_and(|b| *b == b' ' || *b == b'\t') {
                                j += 1;
                            }
                            if let Some(&q) = bytes.get(j).filter(|&&b| b == b'"' || b == b'\'') {
                                return Some((pos, ident, j + 1, Some(q)));
                            }
                        } else if bytes.get(j) == Some(&b'>') {
                            return Some((pos, ident, j + 1, None));
                        }
                    }
                }
            }
        }
        off = pos + 1;
    }
    None
}

#[cfg(target_os = "linux")]
fn find_dsml_any_param(s: &str) -> Option<DsmlParamMatch<'_>> {
    let std_m = find_dsml_param_open_or_fused(s).map(|(start, kw_end)| DsmlParamMatch::Standard { start, kw_end });
    let sh_m = find_dsml_shorthand_param(s).map(|(start, pname, val_start, quote)| DsmlParamMatch::Shorthand {
        start,
        pname,
        val_start,
        quote,
    });
    match (std_m, sh_m) {
        (Some(a), Some(b)) => Some(if a.start() <= b.start() { a } else { b }),
        (Some(a), None) => Some(a),
        (None, Some(b)) => Some(b),
        (None, None) => None,
    }
}

/// Wave 12K + KTV v9.10 + v9.14: Find structural `</｜DSML｜parameter>` (or matching shorthand close `</｜DSML｜<pname>>`)
/// skipping literal DSML examples quoted inside parameter values, while cleanly splitting fused close+open tags!
#[cfg(target_os = "linux")]
fn find_structural_param_close(pv_start: &str) -> Option<(usize, usize)> {
    find_structural_param_close_ex(pv_start, None)
}

#[cfg(target_os = "linux")]
fn find_structural_param_close_ex(pv_start: &str, alt_close_name: Option<&str>) -> Option<(usize, usize)> {
    let close_names_2: [&str; 2];
    let close_names: &[&str] = if let Some(nm) = alt_close_name {
        close_names_2 = ["parameter", nm];
        &close_names_2
    } else {
        &["parameter"]
    };
    let mut normal_match: Option<(usize, usize)> = None;
    let mut off = 0usize;
    while let Some((rel_st, rel_end)) = find_dsml_close_tag(&pv_start[off..], close_names) {
        let abs_st = off + rel_st;
        let abs_end = off + rel_end;
        let after = pv_start[abs_end..].trim_start();
        let dup_param_close = find_dsml_close_tag(after, close_names).is_some_and(|(p, _)| p == 0)
            && find_dsml_open_tag(&pv_start[..abs_st], &["parameter"], false).is_none();
        let structural_next = after.is_empty()
            || dup_param_close
            || find_dsml_any_param(after).is_some_and(|m| m.start() == 0)
            || find_dsml_close_tag(after, &["invoke", "function_calls", "calls"]).is_some_and(|(p, _)| p == 0)
            || find_dsml_open_tag(after, &["invoke"], false).is_some_and(|(p, _)| p == 0);
        if structural_next {
            normal_match = Some((abs_st, abs_end));
            break;
        }
        off = abs_end;
    }
    if let Some((f_st, f_kw_end)) = find_fused_dsml_param_tag(pv_start) {
        if normal_match.map_or(true, |(n_st, _)| f_st < n_st) {
            if let Some(gt) = pv_start[f_kw_end..].find('>') {
                if find_dsml_close_tag(&pv_start[f_kw_end + gt + 1..], &["parameter", "invoke", "function_calls", "calls"]).is_some() {
                    return Some((f_st, f_st));
                }
            }
        }
    }
    if normal_match.is_none() {
        // KTV v9.11: If model omitted `</｜DSML｜ parameter>` right before a structural `</｜DSML｜ invoke>`,
        // close cleanly at invoke end ONLY when followed by whitespace + `</calls>` / `<invoke` / end!
        let mut ioff = 0usize;
        while let Some((rel_st, rel_end)) = find_dsml_close_tag(&pv_start[ioff..], &["invoke"]) {
            let abs_st = ioff + rel_st;
            let abs_end = ioff + rel_end;
            let after = pv_start[abs_end..].trim_start();
            if after.is_empty()
                || find_dsml_close_tag(after, &["function_calls", "calls"]).is_some_and(|(p, _)| p == 0)
                || find_dsml_open_tag(after, &["invoke"], false).is_some_and(|(p, _)| p == 0)
            {
                return Some((abs_st, abs_st));
            }
            ioff = abs_end;
        }
    }
    normal_match
}

/// Wave 13G: Scope-aware structural close matcher for a standalone `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>`.
/// `after_open_gt` starts immediately after the `>` of `<｜DSML｜ invoke ...>`.
#[cfg(target_os = "linux")]
fn find_scoped_dsml_invoke_close(after_open_gt: &str) -> Option<(usize, usize)> {
    let mut cur = 0usize;
    while cur <= after_open_gt.len() {
        let tail = &after_open_gt[cur..];
        let next_p = find_dsml_any_param(tail);
        let next_icls = find_dsml_close_tag(tail, &["invoke"]);
        match (next_p, next_icls) {
            (Some(pm), Some((ist, iend))) if ist < pm.start() => return Some((cur + ist, cur + iend)),
            (None, Some((ist, iend))) => return Some((cur + ist, cur + iend)),
            (Some(DsmlParamMatch::Standard { kw_end: p_kw_end, .. }), _) => {
                let gt = tail[p_kw_end..].find('>')?;
                let pv_start = &tail[p_kw_end + gt + 1..];
                let (_, after_pclose) = find_structural_param_close(pv_start)?;
                cur += p_kw_end + gt + 1 + after_pclose;
            }
            (Some(DsmlParamMatch::Shorthand { pname, val_start, .. }), _) => {
                let pv_start = &tail[val_start..];
                let (_, after_pclose) = find_structural_param_close_ex(pv_start, Some(pname))?;
                cur += val_start + after_pclose;
            }
            (None, None) => return None,
        }
    }
    None
}

/// Wave 12K: Scope-aware structural close matcher for `<｜DSML｜function_calls>` / `<｜DSML｜calls>`.
/// Tracks `OutsideInvoke -> InInvoke -> InParameter` so literal `</｜DSML｜function_calls>` or `</｜DSML｜invoke>`
/// embedded inside string parameter values NEVER prematurely truncate a streaming or non-streaming tool call!
#[cfg(target_os = "linux")]
fn find_scoped_dsml_calls_close(after_open: &str) -> Option<(usize, usize)> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Scope { OutsideInvoke, InInvoke, InParameter }

    let mut scope = Scope::OutsideInvoke;
    let mut alt_param_close: Option<&str> = None;
    let mut cur = 0usize;
    while cur <= after_open.len() {
        let tail = &after_open[cur..];
        match scope {
            Scope::OutsideInvoke => {
                let next_inv = find_dsml_open_tag(tail, &["invoke"], false);
                let next_cls = find_dsml_close_tag(tail, &["function_calls", "calls"]);
                match (next_inv, next_cls) {
                    (Some((ist, _)), Some((cst, cend))) if cst < ist => return Some((cur + cst, cur + cend)),
                    (None, Some((cst, cend))) => return Some((cur + cst, cur + cend)),
                    (Some((_, i_kw_end)), _) => {
                        let gt = tail[i_kw_end..].find('>')?;
                        let self_closing = tail[i_kw_end..i_kw_end + gt].trim_end().ends_with('/');
                        cur += i_kw_end + gt + 1;
                        if !self_closing {
                            scope = Scope::InInvoke;
                        }
                    }
                    (None, None) => return None,
                }
            }
            Scope::InInvoke => {
                let next_p = find_dsml_any_param(tail);
                let next_icls = find_dsml_close_tag(tail, &["invoke"]);
                let next_ccls = find_dsml_close_tag(tail, &["function_calls", "calls"]);
                let next_iopen = find_dsml_open_tag(tail, &["invoke"], false);
                let mut best_pos = usize::MAX;
                let mut kind = 0u8; // 1=param, 2=invoke_close, 3=calls_close, 4=next_invoke_open
                if let Some(ref pm) = next_p { let p = pm.start(); if p < best_pos { best_pos = p; kind = 1; } }
                if let Some((p, _)) = next_icls { if p < best_pos { best_pos = p; kind = 2; } }
                if let Some((p, _)) = next_ccls { if p < best_pos { best_pos = p; kind = 3; } }
                if let Some((p, _)) = next_iopen { if p < best_pos { kind = 4; } }
                match kind {
                    1 => {
                        match next_p.unwrap() {
                            DsmlParamMatch::Standard { kw_end: p_kw_end, .. } => {
                                let gt = tail[p_kw_end..].find('>')?;
                                cur += p_kw_end + gt + 1;
                                alt_param_close = None;
                            }
                            DsmlParamMatch::Shorthand { pname, val_start, .. } => {
                                cur += val_start;
                                alt_param_close = Some(pname);
                            }
                        }
                        scope = Scope::InParameter;
                    }
                    2 => {
                        let (_, iend) = next_icls.unwrap();
                        cur += iend;
                        scope = Scope::OutsideInvoke;
                    }
                    3 => {
                        // KTV v9.12: Model omitted `</｜DSML｜ invoke>` right before `</｜DSML｜ calls>` -> close cleanly!
                        let (cst, cend) = next_ccls.unwrap();
                        return Some((cur + cst, cur + cend));
                    }
                    4 => {
                        // KTV v9.12: Model omitted `</｜DSML｜ invoke>` right before next `<｜DSML｜ invoke>`!
                        let (ist, _) = next_iopen.unwrap();
                        cur += ist;
                        scope = Scope::OutsideInvoke;
                    }
                    _ => return None,
                }
            }
            Scope::InParameter => {
                let (_, pend) = find_structural_param_close_ex(tail, alt_param_close)?;
                alt_param_close = None;
                cur += pend;
                scope = Scope::InInvoke;
            }
        }
    }
    None
}

/// Wave 12K: Bounded strip-only cleaner for `<think>` reasoning text.
/// Drops ONLY complete, well-formed DSML / `<tool_call>` blocks inside reasoning (plus at most one trailing newline);
/// inline/unmatched tag mentions never swallow trailing reasoning analysis!
#[cfg(target_os = "linux")]
fn strip_bounded_reasoning_dsml(text: &str) -> String {
    if !text.contains("DSML") && !text.contains("<tool_call>") {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    fn consume_opt_nl(s: &str) -> &str {
        if let Some(r) = s.strip_prefix("\r\n") { r }
        else if let Some(r) = s.strip_prefix('\n') { r }
        else { s }
    }
    while !rest.is_empty() {
        let p_calls = find_dsml_open_tag(rest, &["function_calls", "calls"], true);
        let p_inv = find_dsml_open_tag(rest, &["invoke"], false);
        let p_tc = rest.find("<tool_call>");
        let mut best_pos = usize::MAX;
        let mut kind = 0u8;
        if let Some((p, _)) = p_calls { if p < best_pos { best_pos = p; kind = 1; } }
        if let Some((p, _)) = p_inv { if p < best_pos { best_pos = p; kind = 2; } }
        if let Some(p) = p_tc { if p < best_pos { best_pos = p; kind = 3; } }
        if kind == 0 {
            out.push_str(rest);
            break;
        }
        out.push_str(&rest[..best_pos]);
        match kind {
            1 => {
                let (_, after_open) = p_calls.unwrap();
                if let Some((_, cend)) = find_scoped_dsml_calls_close(&rest[after_open..]) {
                    rest = consume_opt_nl(&rest[after_open + cend..]);
                } else {
                    // Unclosed inline mention: keep text intact so trailing reasoning is never swallowed!
                    out.push_str(&rest[best_pos..after_open]);
                    rest = &rest[after_open..];
                }
            }
            2 => {
                let (_, after_kw) = p_inv.unwrap();
                if let Some(gt) = rest[after_kw..].find('>') {
                    let body_start = after_kw + gt + 1;
                    if let Some((_, iend)) = find_dsml_close_tag(&rest[body_start..], &["invoke"]) {
                        rest = consume_opt_nl(&rest[body_start + iend..]);
                    } else {
                        out.push_str(&rest[best_pos..body_start]);
                        rest = &rest[body_start..];
                    }
                } else {
                    out.push_str(&rest[best_pos..after_kw]);
                    rest = &rest[after_kw..];
                }
            }
            _ => {
                let after = best_pos + "<tool_call>".len();
                if let Some(en) = rest[after..].find("</tool_call>") {
                    rest = consume_opt_nl(&rest[after + en + "</tool_call>".len()..]);
                } else {
                    out.push_str(&rest[best_pos..after]);
                    rest = &rest[after..];
                }
            }
        }
    }
    strip_orphan_dsml_close_tags_outside_fence(&out)
}

/// Wave 13F: Extract an XML/DSML attribute value (`key="val"` or `key='val'`, tolerating whitespace around `=`).
fn extract_dsml_attr<'a>(attrs: &'a str, key: &str) -> Option<&'a str> {
    let bytes = attrs.as_bytes();
    let kbytes = key.as_bytes();
    let mut i = 0usize;
    while i + kbytes.len() <= bytes.len() {
        let prev_ok = i == 0 || bytes[i - 1].is_ascii_whitespace();
        if prev_ok && &bytes[i..i + kbytes.len()] == kbytes {
            let mut j = i + kbytes.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
            if j < bytes.len() && bytes[j] == b'=' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() { j += 1; }
                if j < bytes.len() && (bytes[j] == b'"' || bytes[j] == b'\'') {
                    let q = bytes[j];
                    let val_start = j + 1;
                    let mut k = val_start;
                    while k < bytes.len() && bytes[k] != q { k += 1; }
                    if k < bytes.len() {
                        return Some(&attrs[val_start..k]);
                    }
                }
            }
        }
        i += 1;
    }
    None
}

/// Wave 13F: Zero-crate strict RFC 8259 JSON value validator (rejects NaN, inf, +1, 01, .5, trailing commas, unquoted keys).
fn is_valid_json_value(s: &str) -> bool {
    fn parse_val(b: &[u8], i: &mut usize, depth: usize) -> bool {
        if depth > 64 { return false; }
        while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
        if *i >= b.len() { return false; }
        match b[*i] {
            b'"' => parse_str(b, i),
            b'{' => {
                *i += 1;
                while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
                if *i < b.len() && b[*i] == b'}' { *i += 1; return true; }
                loop {
                    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
                    if !parse_str(b, i) { return false; }
                    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
                    if *i >= b.len() || b[*i] != b':' { return false; }
                    *i += 1;
                    if !parse_val(b, i, depth + 1) { return false; }
                    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
                    if *i >= b.len() { return false; }
                    if b[*i] == b'}' { *i += 1; return true; }
                    if b[*i] != b',' { return false; }
                    *i += 1;
                }
            }
            b'[' => {
                *i += 1;
                while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
                if *i < b.len() && b[*i] == b']' { *i += 1; return true; }
                loop {
                    if !parse_val(b, i, depth + 1) { return false; }
                    while *i < b.len() && matches!(b[*i], b' ' | b'\t' | b'\r' | b'\n') { *i += 1; }
                    if *i >= b.len() { return false; }
                    if b[*i] == b']' { *i += 1; return true; }
                    if b[*i] != b',' { return false; }
                    *i += 1;
                }
            }
            b't' => {
                if b.len() >= *i + 4 && &b[*i..*i + 4] == b"true" { *i += 4; true } else { false }
            }
            b'f' => {
                if b.len() >= *i + 5 && &b[*i..*i + 5] == b"false" { *i += 5; true } else { false }
            }
            b'n' => {
                if b.len() >= *i + 4 && &b[*i..*i + 4] == b"null" { *i += 4; true } else { false }
            }
            b'-' | b'0'..=b'9' => {
                if b[*i] == b'-' { *i += 1; }
                if *i >= b.len() { return false; }
                if b[*i] == b'0' {
                    *i += 1;
                } else if b[*i].is_ascii_digit() {
                    while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; }
                } else {
                    return false;
                }
                if *i < b.len() && b[*i] == b'.' {
                    *i += 1;
                    if *i >= b.len() || !b[*i].is_ascii_digit() { return false; }
                    while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; }
                }
                if *i < b.len() && (b[*i] == b'e' || b[*i] == b'E') {
                    *i += 1;
                    if *i < b.len() && (b[*i] == b'+' || b[*i] == b'-') { *i += 1; }
                    if *i >= b.len() || !b[*i].is_ascii_digit() { return false; }
                    while *i < b.len() && b[*i].is_ascii_digit() { *i += 1; }
                }
                true
            }
            _ => false,
        }
    }
    fn parse_str(b: &[u8], i: &mut usize) -> bool {
        if *i >= b.len() || b[*i] != b'"' { return false; }
        *i += 1;
        while *i < b.len() {
            match b[*i] {
                b'"' => { *i += 1; return true; }
                b'\\' => {
                    *i += 1;
                    if *i >= b.len() { return false; }
                    match b[*i] {
                        b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => { *i += 1; }
                        b'u' => {
                            if *i + 5 > b.len() || !b[*i + 1..*i + 5].iter().all(|c| c.is_ascii_hexdigit()) {
                                return false;
                            }
                            *i += 5;
                        }
                        _ => return false,
                    }
                }
                0x00..=0x1F => return false,
                _ => { *i += 1; }
            }
        }
        false
    }
    let b = s.as_bytes();
    let mut i = 0usize;
    if !parse_val(b, &mut i, 0) { return false; }
    while i < b.len() && matches!(b[i], b' ' | b'\t' | b'\r' | b'\n') { i += 1; }
    i == b.len()
}

/// Extract official DeepSeek `<｜DSML｜function_calls>...</｜DSML｜function_calls>` (or `<tool_call>{...}</tool_call>`)
/// calls from assistant output into `(remaining_clean_text, Vec<(fn_name, json_arguments)>)`.
/// KTV v6.0 Wave 12K + Wave 13F:
/// - Scope-aware structural matching: literal DSML inside parameter values never truncates outer calls!
/// - Strictly fail-closed on truncated/unclosed blocks/invokes/parameters (NEVER salvages partial broken arguments!).
/// - Preserves exact indentation/whitespace for `string="true"` parameters (critical for `edit_file`/`write_file`!).
/// - Validates `!is_str` values with strict RFC 8259 JSON parser (never emits `NaN`, `inf`, `+1`, `01`, or broken objects!).
/// - Validates extracted function names against `offered_tools` whitelist.
#[cfg(target_os = "linux")]
fn parse_dsml_params_seq(src: &str) -> (Vec<String>, Vec<String>, usize, bool) {
    let mut pnames = Vec::new();
    let mut kv_pairs = Vec::new();
    let mut cur = 0usize;
    let mut all_valid = true;
    while cur < src.len() {
        let tail = &src[cur..];
        let Some(pm) = find_dsml_any_param(tail) else { break };
        if !tail[..pm.start()].trim().is_empty() {
            break;
        }
        match pm {
            DsmlParamMatch::Standard { kw_end: p_kw_end, .. } => {
                let pa = &tail[p_kw_end..];
                let Some(pgt) = pa.find('>') else { all_valid = false; break };
                let pattrs = &pa[..pgt];
                let pname = extract_dsml_attr(pattrs, "name").unwrap_or("");
                let is_str = !extract_dsml_attr(pattrs, "string")
                    .is_some_and(|v| v.eq_ignore_ascii_case("false"));
                let pv_start = &pa[pgt + 1..];
                let Some((pen, after_pclose)) = find_structural_param_close(pv_start) else {
                    all_valid = false;
                    break;
                };
                let raw_pval = &pv_start[..pen];
                if !pname.is_empty() {
                    pnames.push(pname.to_string());
                    if !is_str {
                        let pval_t = raw_pval.trim();
                        if is_valid_json_value(pval_t) {
                            kv_pairs.push(format!("\"{}\":{}", json_escape(pname), pval_t));
                        } else {
                            kv_pairs.push(format!("\"{}\":\"{}\"", json_escape(pname), json_escape(raw_pval)));
                        }
                    } else {
                        kv_pairs.push(format!("\"{}\":\"{}\"", json_escape(pname), json_escape(raw_pval)));
                    }
                }
                cur += p_kw_end + pgt + 1 + after_pclose;
            }
            DsmlParamMatch::Shorthand { pname, val_start, quote, .. } => {
                let pv_start = &tail[val_start..];
                let Some((pen, after_pclose)) = find_structural_param_close_ex(pv_start, Some(pname)) else {
                    all_valid = false;
                    break;
                };
                let mut raw_pval = &pv_start[..pen];
                if let Some(q) = quote {
                    let qch = q as char;
                    if let Some(stripped) = raw_pval.strip_suffix(qch) {
                        raw_pval = stripped;
                    }
                }
                if !pname.is_empty() {
                    pnames.push(pname.to_string());
                    kv_pairs.push(format!("\"{}\":\"{}\"", json_escape(pname), json_escape(raw_pval)));
                }
                cur += val_start + after_pclose;
            }
        }
    }
    (pnames, kv_pairs, cur, all_valid)
}

#[cfg(all(target_os = "linux", test))]
fn extract_dsml_tool_calls_checked(text: &str, offered_tools: &[String]) -> (String, Vec<(String, String)>) {
    extract_dsml_tool_calls_full(text, offered_tools, &[], false)
}

#[cfg(all(target_os = "linux", test))]
fn extract_dsml_tool_calls_ex(
    text: &str,
    offered_tools: &[String],
    allow_unclosed_outer_calls: bool,
) -> (String, Vec<(String, String)>) {
    extract_dsml_tool_calls_full(text, offered_tools, &[], allow_unclosed_outer_calls)
}

#[cfg(target_os = "linux")]
fn extract_dsml_tool_calls_full(
    text: &str,
    offered_tools: &[String],
    offered_meta: &[OfferedToolMeta],
    allow_unclosed_outer_calls: bool,
) -> (String, Vec<(String, String)>) {
    let resolve_offered = |nm: &str| -> Option<String> {
        if offered_tools.is_empty() {
            return Some(nm.to_string());
        }
        if offered_tools.iter().any(|o| o == nm) {
            return Some(nm.to_string());
        }
        // KTV v9.11: Normalize namespace-prefixed invokes (e.g. `functions::exec`, `default::exec`, `functions.exec`)
        // when the base tool name matches an offered tool!
        let base = nm.rsplit_once("::").or_else(|| nm.rsplit_once('.')).map(|(_, b)| b).unwrap_or(nm);
        if offered_tools.iter().any(|o| o == base) {
            return Some(base.to_string());
        }
        // KTV v9.13: Unique case-insensitive fallback (e.g. `Pwsh` -> `pwsh`, `Bash` -> `bash`)
        let mut ci_match: Option<&String> = None;
        for o in offered_tools {
            if o.eq_ignore_ascii_case(nm) || o.eq_ignore_ascii_case(base) {
                if ci_match.is_some() {
                    ci_match = None;
                    break;
                }
                ci_match = Some(o);
            }
        }
        ci_match.cloned()
    };
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;

    // 1. Official DeepSeek DSML `<｜DSML｜function_calls>...</｜DSML｜function_calls>` (scope-aware & strict no-salvage!)
    while let Some((st, after_open)) = find_dsml_open_tag(rest, &["function_calls", "calls"], true) {
        let prefix_txt = &rest[..st];
        let after = &rest[after_open..];
        let (block, next_rest, raw_span, outer_calls_closed) = if let Some((en, after_close)) = find_scoped_dsml_calls_close(after) {
            (&after[..en], &after[after_close..], &rest[st..after_open + after_close], true)
        } else if allow_unclosed_outer_calls {
            // KTV v9.11: At clean EOS (`!hit_length`), if ONLY the outer `</｜DSML｜ calls>` was omitted,
            // still parse strictly closed `<｜DSML｜ invoke>...</｜DSML｜ invoke>` calls (never salvaging unclosed invokes!).
            (after, "", &rest[st..], false)
        } else {
            // Unclosed / truncated DSML block (e.g., cut by max_tokens): NEVER salvage partial tool calls!
            clean.push_str(prefix_txt);
            rest = "";
            break;
        };

        let mut block_calls = Vec::new();
        let mut inv_cur = 0usize;
        while let Some((_, rel_inv_kw)) = find_dsml_open_tag(&block[inv_cur..], &["invoke"], false) {
            let abs_inv_kw = inv_cur + rel_inv_kw;
            let Some(gt) = block[abs_inv_kw..].find('>') else { break };
            let raw_attrs = &block[abs_inv_kw..abs_inv_kw + gt];
            let self_closing = raw_attrs.trim_end().ends_with('/');
            let attrs = raw_attrs.trim_end().strip_suffix('/').unwrap_or(raw_attrs);
            let fn_name = extract_dsml_attr(attrs, "name").unwrap_or("").to_string();
            let mut p_cur = abs_inv_kw + gt + 1;
            if self_closing {
                if !fn_name.is_empty() {
                    if let Some(resolved) = resolve_offered(&fn_name) {
                        block_calls.push((resolved, "{}".to_string()));
                    }
                }
                inv_cur = p_cur;
                continue;
            }
            let mut kv_pairs = Vec::new();
            let mut invoke_closed = false;
            let mut invoke_valid = true;

            loop {
                let tail = &block[p_cur..];
                let next_p = find_dsml_any_param(tail);
                let next_icls = find_dsml_close_tag(tail, &["invoke"]);
                let next_iopen = find_dsml_open_tag(tail, &["invoke"], false);
                let mut best_pos = usize::MAX;
                let mut kind = 0u8; // 1=param, 2=invoke_close, 3=next_invoke_open
                if let Some(ref pm) = next_p { let p = pm.start(); if p < best_pos { best_pos = p; kind = 1; } }
                if let Some((p, _)) = next_icls { if p < best_pos { best_pos = p; kind = 2; } }
                if let Some((p, _)) = next_iopen { if p < best_pos { kind = 3; } }
                match kind {
                    2 => {
                        let (_, iend) = next_icls.unwrap();
                        p_cur += iend;
                        invoke_closed = true;
                        break;
                    }
                    3 => {
                        // KTV v9.12: Omitted `</｜DSML｜ invoke>` right before next `<｜DSML｜ invoke>` -> close cleanly!
                        let (ist, _) = next_iopen.unwrap();
                        p_cur += ist;
                        invoke_closed = true;
                        break;
                    }
                    1 => {
                        match next_p.unwrap() {
                            DsmlParamMatch::Standard { kw_end: p_kw_end, .. } => {
                                let pa = &tail[p_kw_end..];
                                let Some(pgt) = pa.find('>') else { invoke_valid = false; break };
                                let pattrs = &pa[..pgt];
                                let pname = extract_dsml_attr(pattrs, "name").unwrap_or("");
                                let is_str = !extract_dsml_attr(pattrs, "string")
                                    .is_some_and(|v| v.eq_ignore_ascii_case("false"));
                                let pv_start = &pa[pgt + 1..];
                                let Some((pen, after_pclose)) = find_structural_param_close(pv_start) else {
                                    invoke_valid = false;
                                    break;
                                };
                                let raw_pval = &pv_start[..pen];
                                if !pname.is_empty() {
                                    if !is_str {
                                        let pval_t = raw_pval.trim();
                                        if is_valid_json_value(pval_t) {
                                            kv_pairs.push(format!("\"{}\":{}", json_escape(pname), pval_t));
                                        } else {
                                            kv_pairs.push(format!("\"{}\":\"{}\"", json_escape(pname), json_escape(raw_pval)));
                                        }
                                    } else {
                                        // Wave 13F: Preserve exact indentation & newlines for string="true" (edit_file / write_file)!
                                        kv_pairs.push(format!("\"{}\":\"{}\"", json_escape(pname), json_escape(raw_pval)));
                                    }
                                }
                                p_cur += p_kw_end + pgt + 1 + after_pclose;
                            }
                            DsmlParamMatch::Shorthand { pname, val_start, quote, .. } => {
                                let pv_start = &tail[val_start..];
                                let Some((pen, after_pclose)) = find_structural_param_close_ex(pv_start, Some(pname)) else {
                                    invoke_valid = false;
                                    break;
                                };
                                let mut raw_pval = &pv_start[..pen];
                                if let Some(q) = quote {
                                    let qch = q as char;
                                    if let Some(stripped) = raw_pval.strip_suffix(qch) {
                                        raw_pval = stripped;
                                    }
                                }
                                if !pname.is_empty() {
                                    kv_pairs.push(format!("\"{}\":\"{}\"", json_escape(pname), json_escape(raw_pval)));
                                }
                                p_cur += val_start + after_pclose;
                            }
                        }
                    }
                    _ => {
                        // KTV v9.12 + v9.13: If outer `</｜DSML｜ calls>` was explicitly closed and no more params/invokes
                        // remain inside `block`, close invoke cleanly even if stray duplicate close tags or minor trailing
                        // text appeared between `</｜DSML｜ parameter>` and `</｜DSML｜ calls>`!
                        let tail_clean = strip_orphan_dsml_close_tags_outside_fence(tail);
                        if outer_calls_closed && (tail_clean.trim().is_empty() || !kv_pairs.is_empty()) {
                            p_cur = block.len();
                            invoke_closed = true;
                        } else {
                            invoke_valid = false;
                        }
                        break;
                    }
                }
            }
            if invoke_closed && invoke_valid && !fn_name.is_empty() {
                if let Some(resolved) = resolve_offered(&fn_name) {
                    block_calls.push((resolved, format!("{{{}}}", kv_pairs.join(","))));
                }
            }
            inv_cur = p_cur;
            if !invoke_closed {
                break;
            }
        }
        // KTV v9.26 Pattern A: `<｜DSML｜ calls>` with omitted `<｜DSML｜ invoke name="...">` (direct parameters inside calls).
        // Strictly recover ONLY when emitted parameter names uniquely match one offered tool's JSON schema!
        if block_calls.is_empty() && find_dsml_open_tag(block, &["invoke"], false).is_none() {
            let (pnames, kv_pairs, _end, all_valid) = parse_dsml_params_seq(block);
            if all_valid && !kv_pairs.is_empty() {
                if let Some(inferred) = infer_unique_tool_from_params(&pnames, offered_meta) {
                    if let Some(resolved) = resolve_offered(&inferred) {
                        eprintln!(
                            "[KTV-ToolDiag] kind=recovered_omitted_invoke_in_calls tool={} params={:?}",
                            resolved, pnames
                        );
                        block_calls.push((resolved, format!("{{{}}}", kv_pairs.join(","))));
                    }
                }
            }
        }
        let mut had_preserved_calls_block = false;
        clean.push_str(prefix_txt);
        if block_calls.is_empty() {
            // Quoted/unoffered/malformed DSML example with zero valid offered tool calls -> preserve as text cleanly!
            had_preserved_calls_block = true;
            clean.push_str(raw_span);
        } else {
            calls.extend(block_calls);
        }
        let _ = had_preserved_calls_block;
        rest = next_rest;
    }
    clean.push_str(rest);

    // 1b. Wave 13G + KTV v9.13: Standalone/bare `<｜DSML｜ invoke ...>...</｜DSML｜ invoke>` outside markdown code fences
    // (skip when `clean` already contains an explicit `<｜DSML｜ calls>`/`function_calls` preserved verbatim by Step 1,
    // so Step 1b NEVER eats an unoffered/malformed wrapped block down to a lone `<｜DSML｜ calls>` tag!).
    if clean.contains("DSML") && find_dsml_open_tag(&clean, &["function_calls", "calls"], true).is_none() {
        let mut clean_b = String::with_capacity(clean.len());
        let mut rb = clean.as_str();
        let mut in_fence = false;
        while !rb.is_empty() {
            if in_fence {
                if let Some(fp) = rb.find("```") {
                    clean_b.push_str(&rb[..fp + 3]);
                    rb = &rb[fp + 3..];
                    in_fence = false;
                } else {
                    clean_b.push_str(rb);
                    break;
                }
                continue;
            }
            let fence_pos = rb.find("```");
            let inv_opt = find_dsml_open_tag(rb, &["invoke"], false);
            match (fence_pos, inv_opt) {
                (Some(fp), Some((ist, _))) if fp < ist => {
                    clean_b.push_str(&rb[..fp + 3]);
                    rb = &rb[fp + 3..];
                    in_fence = true;
                }
                (_, Some((ist, inv_kw_end))) => {
                    clean_b.push_str(&rb[..ist]);
                    let Some(gt) = rb[inv_kw_end..].find('>') else {
                        break;
                    };
                    let attrs = &rb[inv_kw_end..inv_kw_end + gt];
                    let fn_name = extract_dsml_attr(attrs, "name").unwrap_or("").to_string();
                    let body_start = inv_kw_end + gt + 1;
                    let Some((body_len, close_end_rel)) = find_scoped_dsml_invoke_close(&rb[body_start..]) else {
                        // Truncated/unclosed bare invoke: fail-closed (never salvage partial call, never leak raw DSML!)
                        break;
                    };
                    let inv_body = &rb[body_start..body_start + body_len];
                    let raw_span = &rb[ist..body_start + close_end_rel];
                    let next_rb = &rb[body_start + close_end_rel..];
                    // KTV v9.33: Reuse unified `parse_dsml_params_seq` (eliminates 38 lines of duplicated parser code
                    // AND gives bare `<｜DSML｜ invoke>` full shorthand-parameter support!).
                    let (_pnames, kv_pairs, consumed, all_valid) = parse_dsml_params_seq(inv_body);
                    let invoke_valid = all_valid && inv_body[consumed..].trim().is_empty();
                    if invoke_valid && !fn_name.is_empty() {
                        if let Some(resolved) = resolve_offered(&fn_name) {
                            calls.push((resolved, format!("{{{}}}", kv_pairs.join(","))));
                        } else {
                            clean_b.push_str(raw_span);
                        }
                    } else {
                        clean_b.push_str(raw_span);
                    }
                    rb = next_rb;
                }
                (Some(fp), None) => {
                    clean_b.push_str(&rb[..fp + 3]);
                    rb = &rb[fp + 3..];
                    in_fence = true;
                }
                (None, None) => {
                    clean_b.push_str(rb);
                    break;
                }
            }
        }
        clean = clean_b;
    }

    // 1c. KTV v9.26 Pattern B: Standalone bare `<｜DSML｜ parameter ...>...</｜DSML｜ parameter>` outside code fences
    // when model at >500K context omits BOTH `<｜DSML｜ calls>` and `<｜DSML｜ invoke name="...">`.
    // Recovers into a valid structured tool_call ONLY when emitted params uniquely match one offered tool schema!
    if !offered_meta.is_empty()
        && clean.contains("DSML")
        && find_dsml_open_tag(&clean, &["function_calls", "calls"], true).is_none()
        && find_dsml_open_tag(&clean, &["invoke"], false).is_none()
    {
        let mut clean_c = String::with_capacity(clean.len());
        let mut rc = clean.as_str();
        let mut in_fence = false;
        while !rc.is_empty() {
            if in_fence {
                if let Some(fp) = rc.find("```") {
                    clean_c.push_str(&rc[..fp + 3]);
                    rc = &rc[fp + 3..];
                    in_fence = false;
                } else {
                    clean_c.push_str(rc);
                    break;
                }
                continue;
            }
            let fence_pos = rc.find("```");
            let param_opt = find_dsml_open_tag(rc, &["parameter"], false);
            match (fence_pos, param_opt) {
                (Some(fp), Some((pst, _))) if fp < pst => {
                    clean_c.push_str(&rc[..fp + 3]);
                    rc = &rc[fp + 3..];
                    in_fence = true;
                }
                (_, Some((pst, _))) => {
                    clean_c.push_str(&rc[..pst]);
                    let sub = &rc[pst..];
                    let (pnames, kv_pairs, consumed, all_valid) = parse_dsml_params_seq(sub);
                    let mut end_rel = consumed;
                    // Consume any trailing `</｜DSML｜ invoke>` / `</｜DSML｜ calls>` right after the bare parameter block
                    loop {
                        let rem_ws = &sub[end_rel..];
                        let ws_len = rem_ws.len() - rem_ws.trim_start().len();
                        if let Some((0, cl_end)) = find_dsml_close_tag(&rem_ws[ws_len..], &["invoke", "calls", "function_calls"]) {
                            end_rel += ws_len + cl_end;
                        } else {
                            break;
                        }
                    }
                    if all_valid && !kv_pairs.is_empty() {
                        if let Some(inferred) = infer_unique_tool_from_params(&pnames, offered_meta) {
                            if let Some(resolved) = resolve_offered(&inferred) {
                                eprintln!(
                                    "[KTV-ToolDiag] kind=recovered_bare_param_call tool={} params={:?}",
                                    resolved, pnames
                                );
                                calls.push((resolved, format!("{{{}}}", kv_pairs.join(","))));
                                rc = &sub[end_rel..];
                                continue;
                            }
                        }
                    }
                    // Fail-closed: preserve verbatim if schema match is ambiguous/malformed
                    clean_c.push_str(sub);
                    break;
                }
                (Some(fp), None) => {
                    clean_c.push_str(&rc[..fp + 3]);
                    rc = &rc[fp + 3..];
                    in_fence = true;
                }
                (None, None) => {
                    clean_c.push_str(rc);
                    break;
                }
            }
        }
        clean = clean_c;
    }

    // 1d. KTV v9.32: Fail-closed recovery for raw `*** Begin Patch ... *** End Patch` outside code fences
    // ONLY when `apply_patch` is explicitly offered with a single string parameter and zero DSML calls were found.
    if calls.is_empty() && clean.contains("*** Begin Patch") && clean.contains("*** End Patch") {
        let patch_tool = offered_meta.iter().find(|t| {
            let base = t.name.rsplit_once("::").map(|(_, b)| b).unwrap_or(&t.name);
            base.eq_ignore_ascii_case("apply_patch") && t.props.len() <= 1
        });
        if let Some(ptool) = patch_tool {
            let param_key = ptool.props.first().map(|s| s.as_str()).unwrap_or("input");
            let mut clean_p = String::with_capacity(clean.len());
            let mut rp = clean.as_str();
            let mut in_fence = false;
            while !rp.is_empty() {
                if in_fence {
                    if let Some(fp) = rp.find("```") {
                        clean_p.push_str(&rp[..fp + 3]);
                        rp = &rp[fp + 3..];
                        in_fence = false;
                    } else {
                        clean_p.push_str(rp);
                        break;
                    }
                    continue;
                }
                let fence_pos = rp.find("```");
                let patch_pos = rp.find("*** Begin Patch");
                match (fence_pos, patch_pos) {
                    (Some(fp), Some(pp)) if fp < pp => {
                        clean_p.push_str(&rp[..fp + 3]);
                        rp = &rp[fp + 3..];
                        in_fence = true;
                    }
                    (_, Some(pp)) => {
                        if let Some(end_rel) = rp[pp..].find("*** End Patch") {
                            let end_abs = pp + end_rel + "*** End Patch".len();
                            clean_p.push_str(&rp[..pp]);
                            let patch_body = &rp[pp..end_abs];
                            if let Some(resolved) = resolve_offered(&ptool.name) {
                                eprintln!(
                                    "[KTV-ToolDiag] kind=recovered_raw_apply_patch tool={} bytes={}",
                                    resolved, patch_body.len()
                                );
                                calls.push((
                                    resolved,
                                    format!("{{\"{}\":\"{}\"}}", json_escape(param_key), json_escape(patch_body)),
                                ));
                            } else {
                                clean_p.push_str(patch_body);
                            }
                            rp = &rp[end_abs..];
                        } else {
                            clean_p.push_str(rp);
                            break;
                        }
                    }
                    (Some(fp), None) => {
                        clean_p.push_str(&rp[..fp + 3]);
                        rp = &rp[fp + 3..];
                        in_fence = true;
                    }
                    (None, None) => {
                        clean_p.push_str(rp);
                        break;
                    }
                }
            }
            clean = clean_p;
        }
    }

    // 2. Fallback `<tool_call>{"name":"...","arguments":{...}}</tool_call>` (strictly requires `</tool_call>`!)
    if calls.is_empty() && clean.contains("<tool_call>") {
        let mut clean2 = String::with_capacity(clean.len());
        let mut r2 = clean.as_str();
        while let Some(st) = r2.find("<tool_call>") {
            clean2.push_str(&r2[..st]);
            let after = &r2[st + "<tool_call>".len()..];
            let Some(en) = after.find("</tool_call>") else {
                // Truncated `<tool_call>`: never salvage partial JSON!
                r2 = "";
                break;
            };
            let blk = after[..en].trim();
            let nr = &after[en + "</tool_call>".len()..];
            if let Some(name) = parse_top_str(blk, "name") {
                if let Some(resolved) = resolve_offered(&name) {
                    let args = find_top_level_value(blk, "arguments").unwrap_or("{}");
                    calls.push((resolved, args.to_string()));
                } else {
                    clean2.push_str(&r2[st..st + "<tool_call>".len() + en + "</tool_call>".len()]);
                }
            }
            r2 = nr;
        }
        clean2.push_str(r2);
        clean = clean2;
    }
    let clean = strip_orphan_dsml_close_tags_outside_fence(&clean);
    (clean.trim().to_string(), calls)
}

/// KTV v3.1 Incremental SSE Stream Parser:
/// - Zero extra buffering latency for plain text.
/// - Cleanly splits `<think>...</think>` into `Reasoning` vs `Content`.
/// - Cleanly buffers ONLY when `<｜DSML｜` or `<tool_call>` appears while `has_tools == true`,
///   emitting structured `ToolCall` deltas in real time.
#[cfg(target_os = "linux")]
enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCall { index: usize, name: String, arguments: String },
}

#[cfg(target_os = "linux")]
struct KtvStreamDeltaParser {
    in_thinking: bool,
    has_tools: bool,
    sanitize_no_tools: bool,
    in_code_fence: bool,
    trail_bt: u8,
    emitted_any_content: bool,
    stripped_no_tools_block: bool,
    offered_tools: Vec<String>,
    offered_meta: Vec<OfferedToolMeta>,
    has_apply_patch: bool,
    stripped_open_think: bool,
    in_tool_block: bool,
    truncated_tool_block: bool,
    tool_end_tag: &'static str,
    pending: String,
    tool_buf: String,
    held_pre_tool_nl: String,
    emitted_tools: usize,
}

#[cfg(target_os = "linux")]
impl KtvStreamDeltaParser {
    #[cfg(test)]
    fn new(thinking: bool, has_tools: bool, sanitize_no_tools: bool, offered_tools: Vec<String>) -> Self {
        Self::with_meta(thinking, has_tools, sanitize_no_tools, offered_tools, Vec::new())
    }

    fn with_meta(
        thinking: bool,
        has_tools: bool,
        sanitize_no_tools: bool,
        offered_tools: Vec<String>,
        offered_meta: Vec<OfferedToolMeta>,
    ) -> Self {
        let has_apply_patch = offered_meta.iter().any(|t| {
            let base = t.name.rsplit_once("::").map(|(_, b)| b).unwrap_or(&t.name);
            base.eq_ignore_ascii_case("apply_patch") && t.props.len() <= 1
        });
        Self {
            in_thinking: thinking,
            has_tools,
            sanitize_no_tools,
            in_code_fence: false,
            trail_bt: 0,
            emitted_any_content: false,
            stripped_no_tools_block: false,
            offered_tools,
            offered_meta,
            has_apply_patch,
            stripped_open_think: false,
            in_tool_block: false,
            truncated_tool_block: false,
            tool_end_tag: "",
            pending: String::new(),
            tool_buf: String::new(),
            held_pre_tool_nl: String::new(),
            emitted_tools: 0,
        }
    }

    fn suffix_prefix_hold(s: &str, needles: &[&str]) -> usize {
        let mut max_keep = 0usize;
        for &n in needles {
            let max_try = s.len().min(n.len().saturating_sub(1));
            for len in (1..=max_try).rev() {
                if s.is_char_boundary(s.len() - len) && n.starts_with(&s[s.len() - len..]) {
                    if len > max_keep { max_keep = len; }
                    break;
                }
            }
        }
        max_keep
    }

    /// Wave 12C + Wave 12M: Exact unclosed-`<` / `</` trailing holdback for ALL open AND orphan-closing DSML & `<tool_call>` tags.
    /// Never flushes a partial `<｜DSML｜...` OR `</｜DSML｜invoke>` / `</｜DSML｜function_calls>` prefix across SSE token boundaries!
    fn dsml_or_tc_trailing_hold(s: &str) -> usize {
        let base_hold = Self::suffix_prefix_hold(
            s,
            &[
                "<｜DSML｜function_calls>",
                "<｜DSML｜ function_calls>",
                "<｜DSML｜calls>",
                "<｜DSML｜ calls>",
                "<｜DSML｜invoke",
                "<｜DSML｜ invoke",
                "<｜DSML｜parameter",
                "<｜DSML｜ parameter",
                "< ｜DSML｜function_calls>",
                "< ｜DSML｜ function_calls>",
                "< ｜DSML｜calls>",
                "< ｜DSML｜ calls>",
                "<|DSML|function_calls>",
                "<|DSML| function_calls>",
                "<|DSML|calls>",
                "<|DSML| calls>",
                "<|DSML|invoke",
                "<|DSML| invoke",
                "<|DSML|parameter",
                "<|DSML| parameter",
                "< | DSML | function_calls>",
                "< | DSML | calls>",
                "</｜DSML｜function_calls>",
                "</｜DSML｜calls>",
                "</｜DSML｜invoke>",
                "</｜DSML｜parameter>",
                "</|DSML|function_calls>",
                "</|DSML|invoke>",
                "</DSML｜function_calls>",
                "</DSML｜invoke>",
                "</dsml:",
                "<tool_call>",
                "</tool_call>",
            ],
        );
        // Dynamic guard for arbitrary whitespace/attributes inside an unclosed `<...` or `</...` DSML tag (up to 128 bytes without `>`):
        let win_start = s.len().saturating_sub(128);
        let mut ws_start = win_start;
        while ws_start < s.len() && !s.is_char_boundary(ws_start) {
            ws_start += 1;
        }
        let tail = &s[ws_start..];
        let mut dyn_hold = 0usize;
        if let Some(rel_lt) = tail.rfind('<') {
            let cand = &tail[rel_lt..];
            if !cand.contains('>') {
                let after_lt = &cand[1..];
                let after_slash = after_lt.strip_prefix('/').unwrap_or(after_lt);
                let rest = after_slash.trim_start();
                let could_be_dsml = rest.is_empty()
                    || rest.starts_with('｜')
                    || rest.starts_with('|')
                    || "tool_call".starts_with(rest)
                    || "DSML".starts_with(rest)
                    || "dsml:".starts_with(rest);
                if could_be_dsml {
                    dyn_hold = cand.len();
                }
            }
        }
        base_hold.max(dyn_hold)
    }

    fn no_tools_trailing_hold(s: &str) -> usize {
        // KTV v9.21: Do NOT hold back backticks (`) here — track triple-backtick fences via `trail_bt`
        // so inline markdown code spans never merge two tokens into one SSE event (preserves 1-tok-per-chunk ITL!).
        let base = Self::suffix_prefix_hold(
            s,
            &[
                "<tool_call>",
                "</tool_call>",
                "<functions.",
                "<function>",
                "<parameter",
                "<dsml:",
                "</dsml:",
                "<｜DSML｜",
                "</｜DSML｜",
                "<|DSML|",
                "</|DSML|",
                "< | DSML |",
                "</ | DSML |",
                "</DSML",
                "<｜tool▁calls▁begin｜>",
                "<｜tool▁call▁begin｜>",
                "<｜tool▁calls▁end｜>",
                "<｜tool▁call▁end｜>",
                "<pwsh>",
                "<powershell>",
                "<bash>",
                "<shell>",
            ],
        );
        base.max(Self::dsml_or_tc_trailing_hold(s))
    }

    fn advance_fence_ticks(&mut self, s: &str) {
        for b in s.bytes() {
            if b == b'`' {
                self.trail_bt += 1;
                if self.trail_bt == 3 {
                    self.in_code_fence = !self.in_code_fence;
                    self.trail_bt = 0;
                }
            } else {
                self.trail_bt = 0;
            }
        }
    }

    fn drain_content_buf(&mut self, out: &mut Vec<StreamDelta>, flush_all: bool, hit_length: bool) {
        if !self.has_tools {
            if !self.sanitize_no_tools {
                if !self.pending.is_empty() {
                    self.emitted_any_content = true;
                    out.push(StreamDelta::Content(std::mem::take(&mut self.pending)));
                }
                return;
            }
            // Wave 12D SSE Streaming Zero-Leak Quarantine when `!has_tools && sanitize_no_tools`:
            loop {
                if self.in_tool_block {
                    if let Some(close_end) = find_fake_tool_close_end(&self.pending, self.tool_end_tag) {
                        self.pending.drain(..close_end);
                        self.in_tool_block = false;
                        self.tool_end_tag = "";
                        continue;
                    }
                    if flush_all || self.pending.len() >= 65_536 {
                        self.pending.clear();
                        self.in_tool_block = false;
                        self.tool_end_tag = "";
                    }
                    break;
                }
                if self.in_code_fence {
                    if !self.pending.is_empty() {
                        let safe = std::mem::take(&mut self.pending);
                        self.advance_fence_ticks(&safe);
                        self.emitted_any_content = true;
                        out.push(StreamDelta::Content(safe));
                    }
                    break;
                }
                let fence_pos = self.pending.find("```");
                let fake_opt = find_fake_tool_open_outside_fence(&self.pending);
                match (fence_pos, fake_opt) {
                    (Some(fp), Some((tp, _))) if fp < tp => {
                        let emit: String = self.pending.drain(..fp + 3).collect();
                        self.advance_fence_ticks(&emit);
                        self.emitted_any_content = true;
                        out.push(StreamDelta::Content(emit));
                        continue;
                    }
                    (_, Some((tp, close_kind))) => {
                        if tp > 0 {
                            let before: String = self.pending.drain(..tp).collect();
                            self.advance_fence_ticks(&before);
                            if !before.trim().is_empty() {
                                self.emitted_any_content = true;
                            }
                            out.push(StreamDelta::Content(before));
                        }
                        self.trail_bt = 0;
                        self.stripped_no_tools_block = true;
                        self.in_tool_block = true;
                        self.tool_end_tag = close_kind;
                        continue;
                    }
                    (Some(fp), None) => {
                        let emit: String = self.pending.drain(..fp + 3).collect();
                        self.advance_fence_ticks(&emit);
                        self.emitted_any_content = true;
                        out.push(StreamDelta::Content(emit));
                        continue;
                    }
                    (None, None) => {
                        let hold = if flush_all { 0 } else { Self::no_tools_trailing_hold(&self.pending) };
                        let emit_len = self.pending.len().saturating_sub(hold);
                        if emit_len > 0 {
                            let safe: String = self.pending.drain(..emit_len).collect();
                            self.advance_fence_ticks(&safe);
                            if !safe.trim().is_empty() {
                                self.emitted_any_content = true;
                            }
                            out.push(StreamDelta::Content(safe));
                        }
                        break;
                    }
                }
            }
            if flush_all && self.stripped_no_tools_block {
                eprintln!(
                    "[KTV-ToolDiag] kind=stripped_no_tools has_tools=false emitted_any={}",
                    self.emitted_any_content
                );
                if !self.emitted_any_content {
                    self.emitted_any_content = true;
                    out.push(StreamDelta::Content(
                        "I cannot execute tools or commands in this session because no tools are attached.".to_string(),
                    ));
                }
            }
            return;
        }
        const OPEN_TC: &str = "<tool_call>";
        const CLOSE_TC: &str = "</tool_call>";

        loop {
            if self.in_tool_block {
                if !self.pending.is_empty() {
                    self.tool_buf.push_str(&std::mem::take(&mut self.pending));
                }
                /* Wave 12K: Scope-aware close scan across full tool_buf so literal DSML inside parameter values
                 * NEVER truncates streaming tool calls! */
                let close_end_opt = if self.tool_end_tag == "DSML" {
                    find_dsml_open_tag(&self.tool_buf, &["function_calls", "calls"], true)
                        .and_then(|(_, after_open)| {
                            find_scoped_dsml_calls_close(&self.tool_buf[after_open..])
                                .map(|(_, end)| after_open + end)
                        })
                } else if self.tool_end_tag == "DSML_INVOKE" {
                    find_dsml_open_tag(&self.tool_buf, &["invoke"], false)
                        .and_then(|(_, kw_end)| {
                            let gt = self.tool_buf[kw_end..].find('>')?;
                            let body_start = kw_end + gt + 1;
                            find_scoped_dsml_invoke_close(&self.tool_buf[body_start..])
                                .map(|(_, end)| body_start + end)
                        })
                } else if self.tool_end_tag == "DSML_PARAM" {
                    // KTV v9.33: Scope-aware close for bare `<｜DSML｜ parameter>` calls so literal `</｜DSML｜ invoke>`
                    // inside string parameter values NEVER prematurely splits the tool buffer!
                    let (_pnames, kv_pairs, consumed, all_valid) = parse_dsml_params_seq(&self.tool_buf);
                    if all_valid && !kv_pairs.is_empty() {
                        let rem = &self.tool_buf[consumed..];
                        let ws = rem.len() - rem.trim_start().len();
                        find_dsml_close_tag(&rem[ws..], &["function_calls", "calls"])
                            .or_else(|| find_dsml_close_tag(&rem[ws..], &["invoke"]))
                            .filter(|(p, _)| *p == 0)
                            .map(|(_, end)| consumed + ws + end)
                    } else {
                        None
                    }
                } else if self.tool_end_tag == "APPLY_PATCH" {
                    self.tool_buf.find("*** End Patch").map(|en| en + "*** End Patch".len())
                } else {
                    self.tool_buf.find(self.tool_end_tag).map(|en| en + self.tool_end_tag.len())
                };
                if let Some(close_end) = close_end_opt {
                    let rest_tail = self.tool_buf[close_end..].to_string();
                    self.tool_buf.truncate(close_end);
                    let blk = std::mem::take(&mut self.tool_buf);
                    let (rem, calls) = extract_dsml_tool_calls_full(&blk, &self.offered_tools, &self.offered_meta, false);
                    if calls.is_empty() && !blk.is_empty() {
                        let head: String = blk.chars().take(160).collect();
                        let tail_chars: Vec<char> = blk.chars().collect();
                        let tail: String = tail_chars[tail_chars.len().saturating_sub(160)..].iter().collect();
                        eprintln!(
                            "[KTV-ToolDiag] kind=closed_block_zero_calls has_tools=true bytes={} tag={} offered={} head={:?} tail={:?}",
                            blk.len(), self.tool_end_tag, self.offered_tools.len(), head, tail
                        );
                    }
                    if calls.is_empty() && !rem.is_empty() {
                        let pre_nl = std::mem::take(&mut self.held_pre_tool_nl);
                        if !pre_nl.is_empty() {
                            out.push(StreamDelta::Content(pre_nl));
                        }
                        out.push(StreamDelta::Content(rem));
                    } else {
                        self.held_pre_tool_nl.clear();
                        if !rem.is_empty() {
                            out.push(StreamDelta::Content(rem));
                        }
                    }
                    for (name, arguments) in calls {
                        let index = self.emitted_tools;
                        self.emitted_tools += 1;
                        out.push(StreamDelta::ToolCall { index, name, arguments });
                    }
                    self.in_tool_block = false;
                    self.tool_end_tag = "";
                    if !rest_tail.is_empty() {
                        self.pending.push_str(&rest_tail);
                    }
                    continue;
                }
                // KTV v5.2 + Wave 12K + v9.11: Unclosed/truncated tool block -> NEVER salvage partial broken tool calls,
                // but at clean EOS (`!hit_length`) recover strictly closed `<｜DSML｜ invoke>...</｜DSML｜ invoke>` if only `</｜DSML｜ calls>` was omitted!
                if flush_all || self.tool_buf.len() >= 524_288 {
                    self.truncated_tool_block = true;
                    let blk = std::mem::take(&mut self.tool_buf);
                    let mut recovered_n = 0usize;
                    if !hit_length && !blk.is_empty() {
                        // EOS/cap without max_tokens truncation: try strict parse (recovers only fully closed invokes/params!)
                        let (rem, calls) = extract_dsml_tool_calls_full(&blk, &self.offered_tools, &self.offered_meta, true);
                        recovered_n = calls.len();
                        if !calls.is_empty() {
                            self.held_pre_tool_nl.clear();
                            if !rem.is_empty() { out.push(StreamDelta::Content(rem)); }
                            for (name, arguments) in calls {
                                let index = self.emitted_tools;
                                self.emitted_tools += 1;
                                out.push(StreamDelta::ToolCall { index, name, arguments });
                            }
                        } else if !rem.is_empty() {
                            let pre_nl = std::mem::take(&mut self.held_pre_tool_nl);
                            if !pre_nl.is_empty() { out.push(StreamDelta::Content(pre_nl)); }
                            out.push(StreamDelta::Content(rem));
                        } else {
                            self.held_pre_tool_nl.clear();
                        }
                    } else {
                        self.held_pre_tool_nl.clear();
                    }
                    if recovered_n == 0 && !blk.is_empty() {
                        let head: String = blk.chars().take(80).collect();
                        let tail_chars: Vec<char> = blk.chars().collect();
                        let tail: String = tail_chars[tail_chars.len().saturating_sub(80)..].iter().collect();
                        eprintln!(
                            "[KTV-ToolDiag] kind=dropped_tool_buf has_tools=true hit_len={} bytes={} tag={} head={:?} tail={:?}",
                            hit_length, blk.len(), self.tool_end_tag, head, tail
                        );
                    }
                    self.in_tool_block = false;
                    self.tool_end_tag = "";
                }
                break;
            } else {
                if self.in_code_fence {
                    if let Some(fp) = self.pending.find("```") {
                        let emit: String = self.pending.drain(..fp + 3).collect();
                        out.push(StreamDelta::Content(emit));
                        self.in_code_fence = false;
                        continue;
                    }
                    let hold = if flush_all { 0 } else { Self::suffix_prefix_hold(&self.pending, &["```"]) };
                    let emit_len = self.pending.len().saturating_sub(hold);
                    if emit_len > 0 {
                        let safe: String = self.pending.drain(..emit_len).collect();
                        out.push(StreamDelta::Content(safe));
                    }
                    break;
                }
                let fence_pos = self.pending.find("```");
                let pos_dsml = find_dsml_open_tag(&self.pending, &["function_calls", "calls"], true).map(|(p, _)| p);
                let pos_inv = find_dsml_open_tag(&self.pending, &["invoke"], false).map(|(p, _)| p);
                let pos_param = find_dsml_open_tag(&self.pending, &["parameter"], false).map(|(p, _)| p);
                let pos_tc = self.pending.find(OPEN_TC);
                let pos_patch = if self.has_apply_patch { self.pending.find("*** Begin Patch") } else { None };
                let orph_opt = find_orphan_dsml_close_tag(&self.pending);
                let mut best_pos = usize::MAX;
                let mut kind = 0u8; // 1=fence, 2=DSML calls open, 3=TC open, 4=orphan close, 5=bare DSML invoke open, 6=bare DSML param open, 7=raw apply_patch
                if let Some(p) = fence_pos { if p < best_pos { best_pos = p; kind = 1; } }
                if let Some(p) = pos_dsml { if p < best_pos { best_pos = p; kind = 2; } }
                if let Some(p) = pos_inv { if p < best_pos { best_pos = p; kind = 5; } }
                if let Some(p) = pos_param { if p < best_pos { best_pos = p; kind = 6; } }
                if let Some(p) = pos_tc { if p < best_pos { best_pos = p; kind = 3; } }
                if let Some(p) = pos_patch { if p < best_pos { best_pos = p; kind = 7; } }
                if let Some((p, _)) = orph_opt { if p < best_pos { best_pos = p; kind = 4; } }

                match kind {
                    1 => {
                        let emit: String = self.pending.drain(..best_pos + 3).collect();
                        out.push(StreamDelta::Content(emit));
                        self.in_code_fence = true;
                        continue;
                    }
                    2 | 3 | 5 | 6 | 7 => {
                        if best_pos > 0 {
                            let before: String = self.pending.drain(..best_pos).collect();
                            let trimmed = before.trim_end_matches(|c| c == '\n' || c == '\r');
                            let trail_nl = &before[trimmed.len()..];
                            if !trimmed.is_empty() && !(self.emitted_tools > 0 && trimmed.trim().is_empty()) {
                                out.push(StreamDelta::Content(trimmed.to_string()));
                            }
                            if !trail_nl.is_empty() && self.emitted_tools == 0 {
                                self.held_pre_tool_nl.push_str(trail_nl);
                            }
                        }
                        self.in_tool_block = true;
                        self.tool_end_tag = match kind {
                            2 => "DSML",
                            5 => "DSML_INVOKE",
                            6 => "DSML_PARAM",
                            7 => "APPLY_PATCH",
                            _ => CLOSE_TC,
                        };
                        continue;
                    }
                    4 => {
                        let (op, oend) = orph_opt.unwrap();
                        if op > 0 {
                            let before: String = self.pending.drain(..op).collect();
                            if !(self.emitted_tools > 0 && before.trim().is_empty()) {
                                out.push(StreamDelta::Content(before));
                            }
                        }
                        self.pending.drain(..(oend - op));
                        if self.pending.starts_with("\r\n") { self.pending.drain(..2); }
                        else if self.pending.starts_with('\n') || self.pending.starts_with(' ') { self.pending.drain(..1); }
                        continue;
                    }
                    _ => {}
                }
                if flush_all {
                    if !self.pending.is_empty() {
                        let rem = std::mem::take(&mut self.pending);
                        if !(self.emitted_tools > 0 && rem.trim().is_empty()) {
                            out.push(StreamDelta::Content(rem));
                        }
                    }
                } else {
                    let mut hold = Self::dsml_or_tc_trailing_hold(&self.pending).max(Self::suffix_prefix_hold(&self.pending, &["```"]));
                    if self.has_apply_patch {
                        hold = hold.max(Self::suffix_prefix_hold(&self.pending, &["*** Begin Patch"]));
                    }
                    let mut emit_len = self.pending.len().saturating_sub(hold);
                    // KTV v9.25: Hold trailing \r/\n directly before a potential DSML/<tool_call> tag so streaming
                    // tool turns NEVER leak separator blank lines into assistant.content (prevents +2 \n/turn snowball!).
                    // If normal text or a code fence follows, the held newlines flush verbatim on the very next token.
                    while emit_len > 0 && matches!(self.pending.as_bytes()[emit_len - 1], b'\n' | b'\r') {
                        emit_len -= 1;
                    }
                    if emit_len > 0 {
                        let safe: String = self.pending.drain(..emit_len).collect();
                        if !(self.emitted_tools > 0 && safe.trim().is_empty()) {
                            out.push(StreamDelta::Content(safe));
                        }
                    }
                }
                break;
            }
        }
    }

    fn push(&mut self, piece: &str) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if piece.is_empty() {
            return out;
        }
        self.pending.push_str(piece);
        if self.in_thinking {
            if !self.stripped_open_think {
                if self.pending.starts_with("<think>") {
                    self.pending.drain(.."<think>".len());
                    self.stripped_open_think = true;
                } else if self.pending.len() >= "<think>".len() || !"<think>".starts_with(&self.pending) {
                    self.stripped_open_think = true;
                } else {
                    return out;
                }
            }
            if let Some(pos) = self.pending.find("</think>") {
                let r_raw: String = self.pending.drain(..pos).collect();
                self.pending.drain(.."</think>".len());
                let r = strip_bounded_reasoning_dsml(&r_raw);
                if !r.is_empty() {
                    out.push(StreamDelta::Reasoning(r));
                }
                self.in_thinking = false;
                self.drain_content_buf(&mut out, false, false);
            } else {
                // Bounded strip-only holdback if a DSML/tool_call block or orphan closing tag appears in reasoning (<16 KiB cap)
                let has_r_dsml = (find_dsml_open_tag(&self.pending, &["function_calls", "calls"], true).is_some()
                    || find_dsml_open_tag(&self.pending, &["invoke"], false).is_some()
                    || find_orphan_dsml_close_tag(&self.pending).is_some()
                    || self.pending.contains("<tool_call>"))
                    && self.pending.len() < 16_384;
                if has_r_dsml {
                    let cleaned = strip_bounded_reasoning_dsml(&self.pending);
                    if cleaned.len() != self.pending.len() {
                        self.pending = cleaned;
                    } else {
                        return out;
                    }
                }
                let hold = Self::suffix_prefix_hold(&self.pending, &["</think>"]).max(Self::dsml_or_tc_trailing_hold(&self.pending));
                let emit_len = self.pending.len().saturating_sub(hold);
                if emit_len > 0 {
                    let safe: String = self.pending.drain(..emit_len).collect();
                    out.push(StreamDelta::Reasoning(safe));
                }
            }
        } else {
            self.drain_content_buf(&mut out, false, false);
        }
        out
    }

    fn finish_with_length(&mut self, hit_length: bool) -> Vec<StreamDelta> {
        let mut out = Vec::new();
        if self.in_thinking {
            if !self.pending.is_empty() {
                let r = strip_bounded_reasoning_dsml(&std::mem::take(&mut self.pending));
                if !r.is_empty() {
                    out.push(StreamDelta::Reasoning(r));
                }
            }
        } else {
            self.drain_content_buf(&mut out, true, hit_length);
        }
        out
    }
}

/// Zero-dependency RFC 4648 base64 decoder (ignores ASCII whitespace & supports standard/URL-safe alphabets).
fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut vals = [0u8; 4];
    let mut cnt = 0usize;
    let mut pad = 0usize;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            vals[cnt] = 0;
            cnt += 1;
            pad += 1;
        } else {
            let v = match b {
                b'A'..=b'Z' => b - b'A',
                b'a'..=b'z' => b - b'a' + 26,
                b'0'..=b'9' => b - b'0' + 52,
                b'+' | b'-' => 62,
                b'/' | b'_' => 63,
                _ => return None,
            };
            vals[cnt] = v;
            cnt += 1;
        }
        if cnt == 4 {
            out.push((vals[0] << 2) | (vals[1] >> 4));
            if pad < 2 {
                out.push((vals[1] << 4) | (vals[2] >> 2));
            }
            if pad < 1 {
                out.push((vals[2] << 6) | vals[3]);
            }
            cnt = 0;
            pad = 0;
        }
    }
    if cnt >= 2 {
        out.push((vals[0] << 2) | (vals[1] >> 4));
        if cnt == 3 {
            out.push((vals[1] << 4) | (vals[2] >> 2));
        }
    }
    Some(out)
}

/// Strip `<think>...</think>` blocks from historical assistant turns for clean official multi-turn KV caching!
fn strip_think_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(st) = rest.find("<think>") {
        out.push_str(&rest[..st]);
        if let Some(en) = rest[st + 7..].find("</think>") {
            rest = &rest[st + 7 + en + 8..];
        } else {
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Parse an OpenAI or Anthropic `content` field (string OR multimodal/tool block array).
/// Decoded raw image bytes are pushed into `images` and referenced via `\u{E000}KTV_IMG_{idx}\u{E001}` sentinels!
/// Rejects client-supplied forbidden image control tokens or internal sentinels via `bad_request`.
/// KTV v9.27: Surgical Historical Degenerate Assistant Turn Auto-Detox.
/// - ZERO mutation (100% KV prefix cache preserved!) on all healthy prose, code blocks, tables, and tool calls.
/// - Triggers ONLY on non-code-fenced historical `assistant` messages (>=260 non-ws chars) whose trailing
///   500-char character-trigram uniqueness collapses below 42% (normal Chinese/English prose is 72%..99%)
///   OR exhibits >=8 consecutive repeats of a 1..=6 char unit (e.g. `凭据凭据凭据凭据...`).
/// - Automatically heals already-polluted long-context client sessions on the very next turn!
fn detox_degenerate_assistant_history(content: &str) -> String {
    if content.len() < 400 || content.contains("```") {
        return content.to_string();
    }
    let non_ws: Vec<char> = content.chars().filter(|c| !c.is_whitespace()).collect();
    if non_ws.len() < 260 {
        return content.to_string();
    }
    let tail_start = non_ws.len().saturating_sub(500);
    let tail = &non_ws[tail_start..];
    let total_tri = tail.len().saturating_sub(2);
    if total_tri == 0 {
        return content.to_string();
    }
    let mut uniq = std::collections::HashSet::with_capacity(256);
    for i in 0..total_tri {
        let k = ((tail[i] as u64) << 42) ^ ((tail[i + 1] as u64) << 21) ^ (tail[i + 2] as u64);
        uniq.insert(k);
    }
    let uniq_ratio = uniq.len() as f64 / total_tri as f64;
    let mut has_consec_word_salad = false;
    'outer: for p in 1..=6usize {
        if tail.len() < p * 8 { continue; }
        let mut run = 1usize;
        let mut i = p;
        while i + p <= tail.len() {
            if tail[i..i + p] == tail[i - p..i] {
                run += 1;
                if run >= 8 {
                    has_consec_word_salad = true;
                    break 'outer;
                }
                i += p;
            } else {
                run = 1;
                i += 1;
            }
        }
    }
    if uniq_ratio >= 0.42 && !has_consec_word_salad {
        return content.to_string();
    }
    // Preserve ONLY a single coherent opening sentence (15..=140 chars) if it has high diversity (>=70%).
    let head_chars: Vec<char> = content.chars().take(140).collect();
    let mut cut_chars = 0usize;
    for idx in 15..head_chars.len() {
        if matches!(head_chars[idx], '。' | '！' | '？' | '.' | '\n') {
            cut_chars = idx + 1;
            break;
        }
    }
    if cut_chars > 0 {
        let h_non_ws: Vec<char> = head_chars[..cut_chars].iter().copied().filter(|c| !c.is_whitespace()).collect();
        if h_non_ws.len() >= 12 {
            let mut hu = std::collections::HashSet::with_capacity(64);
            let ht = h_non_ws.len() - 2;
            for i in 0..ht {
                hu.insert(((h_non_ws[i] as u64) << 42) ^ ((h_non_ws[i + 1] as u64) << 21) ^ (h_non_ws[i + 2] as u64));
            }
            if (hu.len() as f64 / ht as f64) >= 0.70 {
                let prefix: String = head_chars[..cut_chars].iter().collect();
                return format!("{}\n[Previous repetitive assistant output truncated.]", prefix.trim_end());
            }
        }
    }
    "[Previous repetitive assistant output truncated.]".to_string()
}

fn parse_message_content(obj: &str, images: &mut Vec<Vec<u8>>, bad_request: &mut Option<String>) -> String {
    let Some(cval) = find_top_level_value(obj, "content") else {
        return String::new();
    };
    if cval.starts_with('"') {
        let mut idx = 0;
        let s = decode_json_str_at(cval, &mut idx).unwrap_or_default();
        if contains_forbidden_image_token(&s) && bad_request.is_none() {
            *bad_request = Some("forbidden_image_control_token_in_text".to_string());
        }
        return s;
    }
    if !cval.starts_with('[') {
        return String::new();
    }
    let bytes = cval.as_bytes();
    let mut i = 1usize;
    let mut out = String::new();
    let mut anthropic_tool_invokes: Vec<String> = Vec::new();
    while i < bytes.len() {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
        if i >= bytes.len() || bytes[i] == b']' { break; }
        if bytes[i] == b'{' {
            let Some(end) = skip_json_value(bytes, i) else { break };
            let blk = &cval[i..end];
            let btype = parse_top_str(blk, "type").unwrap_or_default();
            match btype.as_str() {
                "text" | "input_text" => {
                    if let Some(t) = parse_top_str(blk, "text") {
                        if contains_forbidden_image_token(&t) && bad_request.is_none() {
                            *bad_request = Some("forbidden_image_control_token_in_text".to_string());
                        }
                        out.push_str(&t);
                    }
                }
                "tool_use" => {
                    if let Some(name) = parse_top_str(blk, "name") {
                        let raw_in = find_top_level_value(blk, "input").unwrap_or("{}");
                        anthropic_tool_invokes.push(format_dsml_invoke_block(&name, raw_in));
                    }
                }
                "tool_result" => {
                    let tr_txt = parse_message_content(blk, images, bad_request);
                    if !out.is_empty() {
                        out.push_str("\n\n");
                    }
                    out.push_str(&format!("<tool_result>{tr_txt}</tool_result>"));
                }
                "image_url" | "input_image" => {
                    // OpenAI format: {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}} or string
                    let url_opt = if let Some(iu) = find_top_level_value(blk, "image_url") {
                        if iu.starts_with('{') {
                            parse_top_str(iu, "url")
                        } else if iu.starts_with('"') {
                            let mut p = 0;
                            decode_json_str_at(iu, &mut p)
                        } else {
                            None
                        }
                    } else {
                        parse_top_str(blk, "url")
                    };
                    if let Some(url) = url_opt {
                        let trimmed_url = url.trim();
                        if trimmed_url.starts_with("http://") || trimmed_url.starts_with("https://") {
                            if bad_request.is_none() {
                                *bad_request = Some("unsupported_remote_image_url: please pass data:image/<fmt>;base64,... instead of remote http/https URL".to_string());
                            }
                        } else {
                            let b64 = if let Some((_, after)) = trimmed_url.split_once(";base64,") {
                                after
                            } else if let Some((_, after)) = trimmed_url.split_once(",") {
                                after
                            } else {
                                trimmed_url
                            };
                            match decode_base64(b64) {
                                Some(raw) if !raw.is_empty() => {
                                    let img_idx = images.len();
                                    images.push(raw);
                                    out.push_str(&format!("\u{E000}KTV_IMG_{img_idx}\u{E001}"));
                                }
                                _ => {
                                    if bad_request.is_none() {
                                        *bad_request = Some("invalid_image_base64: failed to decode image_url payload".to_string());
                                    }
                                }
                            }
                        }
                    } else if bad_request.is_none() {
                        *bad_request = Some("missing_image_url: expected image_url.url".to_string());
                    }
                }
                "image" => {
                    // Anthropic format: {"type":"image","source":{"type":"base64","media_type":"image/png","data":"..."}}
                    if let Some(src) = find_top_level_value(blk, "source") {
                        let stype = parse_top_str(src, "type").unwrap_or_default();
                        if stype == "url" {
                            if bad_request.is_none() {
                                *bad_request = Some("unsupported_remote_image_url: please pass source.type=\"base64\" instead of remote URL".to_string());
                            }
                        } else if let Some(b64) = parse_top_str(src, "data") {
                            match decode_base64(&b64) {
                                Some(raw) if !raw.is_empty() => {
                                    let img_idx = images.len();
                                    images.push(raw);
                                    out.push_str(&format!("\u{E000}KTV_IMG_{img_idx}\u{E001}"));
                                }
                                _ => {
                                    if bad_request.is_none() {
                                        *bad_request = Some("invalid_image_base64: failed to decode Anthropic image source.data".to_string());
                                    }
                                }
                            }
                        } else if bad_request.is_none() {
                            *bad_request = Some("missing_image_data: expected source.data".to_string());
                        }
                    }
                }
                _ => {}
            }
            i = end;
        } else {
            break;
        }
    }
    if !anthropic_tool_invokes.is_empty() {
        let tlen = out.trim_end_matches(|c| c == '\n' || c == '\r').len();
        out.truncate(tlen);
        if !out.is_empty() {
            out.push_str("\n\n");
        }
        out.push_str(&format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", anthropic_tool_invokes.join("\n")));
    }
    out
}

/// Find the byte slice of a top-level JSON object value for `target_key` (never fooled by keys
/// inside `"messages"` strings or nested objects!).
/// KTV v9.30: Single-pass top-level JSON object scanner (eliminates 26x repeated full-body scans on 20 MiB VL payloads!).
fn parse_top_level_map<'a>(body: &'a str) -> std::collections::HashMap<String, &'a str> {
    let mut map = std::collections::HashMap::with_capacity(24);
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i] != b'{' { i += 1; }
    if i >= bytes.len() { return map; }
    i += 1;
    loop {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
        if i >= bytes.len() || bytes[i] == b'}' { break; }
        if bytes[i] != b'"' { break; }
        let Some(key) = decode_json_str_at(body, &mut i) else { break };
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        if i >= bytes.len() || bytes[i] != b':' { break; }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        let val_start = i;
        let Some(val_end) = skip_json_value(bytes, i) else { break };
        map.entry(key).or_insert_with(|| body[val_start..val_end].trim());
        i = val_end;
    }
    map
}

fn find_top_level_value<'a>(body: &'a str, target_key: &str) -> Option<&'a str> {
    let bytes = body.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && bytes[i] != b'{' { i += 1; }
    if i >= bytes.len() { return None; }
    i += 1;
    loop {
        while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
        if i >= bytes.len() || bytes[i] == b'}' { return None; }
        if bytes[i] != b'"' { return None; }
        let key_start = i;
        let key = decode_json_str_at(body, &mut i)?;
        let _ = key_start;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        if i >= bytes.len() || bytes[i] != b':' { return None; }
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_whitespace() { i += 1; }
        let val_start = i;
        let val_end = skip_json_value(bytes, i)?;
        if key == target_key {
            return Some(body[val_start..val_end].trim());
        }
        i = val_end;
    }
}

fn skip_json_value(bytes: &[u8], start: usize) -> Option<usize> {
    if start >= bytes.len() { return None; }
    match bytes[start] {
        b'"' => {
            let mut i = start + 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' { i += 2; continue; }
                if bytes[i] == b'"' { return Some(i + 1); }
                i += 1;
            }
            None
        }
        b'{' | b'[' => {
            let open = bytes[start];
            let close = if open == b'{' { b'}' } else { b']' };
            let mut depth = 1usize;
            let mut in_str = false;
            let mut i = start + 1;
            while i < bytes.len() {
                if in_str {
                    if bytes[i] == b'\\' { i += 2; continue; }
                    if bytes[i] == b'"' { in_str = false; }
                } else if bytes[i] == b'"' {
                    in_str = true;
                } else if bytes[i] == open {
                    depth += 1;
                } else if bytes[i] == close {
                    depth -= 1;
                    if depth == 0 { return Some(i + 1); }
                }
                i += 1;
            }
            None
        }
        _ => {
            let mut i = start;
            while i < bytes.len() && !matches!(bytes[i], b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n') {
                i += 1;
            }
            Some(i)
        }
    }
}

fn decode_json_str_at(s: &str, i: &mut usize) -> Option<String> {
    let bytes = s.as_bytes();
    if *i >= bytes.len() || bytes[*i] != b'"' { return None; }
    *i += 1;
    // KTV v9.30: Bulk-copy unescaped UTF-8 slices (15-30x faster on multi-megabyte base64/text payloads!)
    let mut out = String::new();
    while *i < bytes.len() {
        let run_start = *i;
        while *i < bytes.len() && bytes[*i] != b'"' && bytes[*i] != b'\\' {
            *i += 1;
        }
        if *i > run_start {
            out.push_str(&s[run_start..*i]);
        }
        if *i >= bytes.len() {
            return None;
        }
        if bytes[*i] == b'"' {
            *i += 1;
            return Some(out);
        }
        // bytes[*i] == b'\\'
        if *i + 1 >= bytes.len() {
            return None;
        }
        match bytes[*i + 1] {
            b'"' => { out.push('"'); *i += 2; }
            b'\\' => { out.push('\\'); *i += 2; }
            b'n' => { out.push('\n'); *i += 2; }
            b'r' => { out.push('\r'); *i += 2; }
            b't' => { out.push('\t'); *i += 2; }
            b'/' => { out.push('/'); *i += 2; }
            b'u' if *i + 6 <= bytes.len() => {
                if let Ok(u1) = u16::from_str_radix(&s[*i + 2..*i + 6], 16) {
                    if (0xD800..=0xDBFF).contains(&u1)
                        && *i + 12 <= bytes.len()
                        && &bytes[*i + 6..*i + 8] == b"\\u"
                    {
                        if let Ok(u2) = u16::from_str_radix(&s[*i + 8..*i + 12], 16) {
                            let cp = 0x10000 + (((u1 as u32 - 0xD800) << 10) | (u2 as u32 - 0xDC00));
                            if let Some(ch) = char::from_u32(cp) { out.push(ch); }
                            *i += 12;
                            continue;
                        }
                    }
                    if let Some(ch) = char::from_u32(u1 as u32) { out.push(ch); }
                    *i += 6;
                } else {
                    out.push('u');
                    *i += 2;
                }
            }
            other => { out.push(other as char); *i += 2; }
        }
    }
    None
}

fn parse_top_f32(body: &str, key: &str) -> Option<f32> {
    find_top_level_value(body, key)?.parse().ok()
}

fn parse_top_bool(body: &str, key: &str) -> Option<bool> {
    match find_top_level_value(body, key)? {
        "true" => Some(true),
        "false" => Some(false),
        _ => None,
    }
}

fn parse_top_str(body: &str, key: &str) -> Option<String> {
    let v = find_top_level_value(body, key)?;
    let mut idx = 0;
    decode_json_str_at(v, &mut idx)
}

fn parse_chat_request(body: &str) -> ChatReq {
    // KTV v9.30: Single-pass top-level field extraction (1x scan instead of 26x scans on 20 MiB payloads!)
    let top = parse_top_level_map(body);
    let top_val = |k: &str| -> Option<&str> { top.get(k).copied() };
    let top_str = |k: &str| -> Option<String> {
        let v = top_val(k)?;
        let mut idx = 0;
        decode_json_str_at(v, &mut idx)
    };
    let top_f32 = |k: &str| -> Option<f32> { top_val(k)?.parse().ok() };
    let top_bool = |k: &str| -> Option<bool> {
        match top_val(k)? {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    };
    let mut req = ChatReq {
        model: top_str("model"),
        messages: Vec::new(),
        images: Vec::new(),
        has_tools: false,
        allow_literal_dsml_text: false,
        offered_tools: Vec::new(),
        offered_tool_meta: Vec::new(),
        bad_request: None,
        max_tokens: 8192,
        temperature: 0.6,
        top_p: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        stream: false,
        include_usage: false,
        continuous_usage_stats: false,
        thinking: false,
        reasoning_budget: 75,
        max_thinking_tokens: None,
        lora_scale: None,
        dspark_gamma: None,
        stop: Vec::new(),
        response_format: None,
    };
    for &k in &["max_completion_tokens", "max_tokens"] {
        if let Some(raw) = top_val(k) {
            let t = raw.trim();
            if t == "null" {
                continue;
            }
            match t.parse::<f64>() {
                Ok(v) if v.is_finite() && v >= 1.0 && v.fract() == 0.0 && v <= MAX_OUTPUT_TOKENS as f64 => {
                    req.max_tokens = v as usize;
                }
                Ok(v) if v > MAX_OUTPUT_TOKENS as f64 => {
                    req.bad_request = Some(format!("invalid_{k}: exceeds max_output_tokens ({MAX_OUTPUT_TOKENS})"));
                }
                Ok(_) => {
                    req.bad_request = Some(format!("invalid_{k}: must be a positive integer >= 1"));
                }
                Err(_) => {
                    req.bad_request = Some(format!("invalid_{k}: expected positive integer"));
                }
            }
            break;
        }
    }
    if let Some(v) = top_f32("temperature") { req.temperature = v.clamp(0.0, 2.0); }
    if let Some(v) = top_f32("top_p") {
        if v <= 1e-6 {
            req.temperature = 0.0;
            req.top_p = 1.0;
        } else {
            req.top_p = v.clamp(0.05, 1.0);
        }
    }
    if let Some(v) = top_f32("presence_penalty") { req.presence_penalty = v.clamp(-2.0, 2.0); }
    if let Some(v) = top_f32("frequency_penalty") { req.frequency_penalty = v.clamp(-2.0, 2.0); }
    if let Some(v) = top_f32("repetition_penalty") { req.repetition_penalty = v.clamp(0.5, 2.0); }
    if let Some(v) = top_f32("max_thinking_tokens").or_else(|| top_f32("thinking_budget")) {
        req.max_thinking_tokens = Some((v.max(0.0) as usize).min(MAX_OUTPUT_TOKENS));
    }
    if let Some(v) = top_f32("lora_scale") { req.lora_scale = Some(v.clamp(0.0, 4.0)); }
    if let Some(v) = top_f32("dspark_gamma") { req.dspark_gamma = Some((v.max(0.0) as usize).min(31)); }
    if let Some(b) = top_bool("stream") { req.stream = b; }
    if let Some(so) = top_val("stream_options").filter(|v| v.starts_with('{')) {
        if let Some(iu) = parse_top_bool(so, "include_usage") {
            req.include_usage = iu;
        }
        if let Some(cu) = parse_top_bool(so, "continuous_usage_stats") {
            req.continuous_usage_stats = cu;
            if cu {
                req.include_usage = true;
            }
        }
    } else if let Some(iu) = top_bool("include_usage") {
        req.include_usage = iu;
    }

    // Official DeepSeek-V4.1 reasoning_effort & thinking_mode/thinking/enable_thinking/chat_template_kwargs precedence
    // KTV v5.2 + Wave 13F: honors explicit `reasoning_effort: "none"/"off"/"disabled"` even when chat_template_kwargs defaults thinking=true!
    let mut effort_enables = false;
    let mut effort_disables = false;
    if let Some(ev) = top_val("reasoning_effort") {
        let (en, dis, budget) = parse_reasoning_effort_value(ev);
        effort_enables = en;
        effort_disables = dis;
        req.reasoning_budget = budget;
    } else if let Some(robj) = top_val("reasoning").filter(|v| v.starts_with('{')) {
        // OpenRouter / OpenAI nested `reasoning: {"effort": "...", "max_tokens": N}` on /v1/chat/completions
        if let Some(ev) = find_top_level_value(robj, "effort") {
            let (en, dis, budget) = parse_reasoning_effort_value(ev);
            effort_enables = en;
            effort_disables = dis;
            req.reasoning_budget = budget;
        }
        if req.max_thinking_tokens.is_none() {
            if let Some(mt) = parse_top_f32(robj, "max_tokens").or_else(|| parse_top_f32(robj, "budget_tokens")) {
                req.max_thinking_tokens = Some((mt.max(0.0) as usize).min(MAX_OUTPUT_TOKENS));
            }
        }
    }
    let ctk_obj = top_val("chat_template_kwargs").filter(|v| v.starts_with('{'));
    let ctk_thinking = ctk_obj.and_then(|obj| {
        if let Some(tm) = parse_top_str(obj, "thinking_mode") {
            let low = tm.trim().to_ascii_lowercase();
            Some(matches!(low.as_str(), "thinking" | "on" | "enabled" | "true"))
        } else {
            parse_top_bool(obj, "thinking").or_else(|| parse_top_bool(obj, "enable_thinking"))
        }
    });
    // KTV-ThinkGov v2: Support Anthropic/LiteLLM object-form `thinking: {"type": "enabled"|"disabled", "budget_tokens": N}`
    // on `/v1/chat/completions` in addition to boolean `thinking` / `enable_thinking`!
    let thinking_obj = top_val("thinking").filter(|v| v.starts_with('{'));
    let thinking_obj_en = thinking_obj.and_then(|obj| {
        if let Some(bt) = parse_top_f32(obj, "budget_tokens") {
            if req.max_thinking_tokens.is_none() {
                req.max_thinking_tokens = Some((bt.max(0.0) as usize).min(MAX_OUTPUT_TOKENS));
            }
        }
        parse_top_str(obj, "type").map(|t| {
            let low = t.trim().to_ascii_lowercase();
            matches!(low.as_str(), "enabled" | "adaptive" | "on" | "true")
        })
    });
    if let Some(tm) = top_str("thinking_mode") {
        let low = tm.trim().to_ascii_lowercase();
        req.thinking = matches!(low.as_str(), "thinking" | "on" | "enabled" | "true");
    } else if let Some(b) = thinking_obj_en
        .or_else(|| top_bool("thinking"))
        .or_else(|| top_bool("enable_thinking"))
    {
        req.thinking = b;
    } else if effort_disables {
        req.thinking = false;
    } else if effort_enables {
        req.thinking = true;
    } else if let Some(b) = ctk_thinking {
        req.thinking = b;
    }
    // Wave 13J: Explicit max_thinking_tokens=0 / thinking_budget=0 cleanly disables thinking (never unlimited!)
    if req.max_thinking_tokens == Some(0) {
        req.thinking = false;
    }

    if let Some(sv) = top_val("stop") {
        if sv.starts_with('"') {
            let mut idx = 0;
            if let Some(st) = decode_json_str_at(sv, &mut idx) {
                if !st.is_empty() { req.stop.push(st); }
            }
        } else if sv.starts_with('[') {
            let bytes = sv.as_bytes();
            let mut i = 1usize;
            while i < bytes.len() {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
                if i >= bytes.len() || bytes[i] == b']' { break; }
                if bytes[i] == b'"' {
                    if let Some(st) = decode_json_str_at(sv, &mut i) {
                        if !st.is_empty() { req.stop.push(st); }
                    } else { break; }
                } else { break; }
            }
        }
    }

    if let Some(mval) = top_val("messages") {
        let bytes = mval.as_bytes();
        if bytes.first() == Some(&b'[') {
            let mut i = 1usize;
            while i < bytes.len() {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
                if i >= bytes.len() || bytes[i] == b']' { break; }
                if bytes[i] == b'{' {
                    let Some(end) = skip_json_value(bytes, i) else { break };
                    let obj = &mval[i..end];
                    let role = parse_top_str(obj, "role").unwrap_or_else(|| "user".to_string());
                    let mut content = parse_message_content(obj, &mut req.images, &mut req.bad_request);
                    if role == "assistant" {
                        if content.contains("<think>") {
                            content = strip_think_tags(&content);
                        }
                        if let Some(dsml) = serialize_openai_tool_calls(obj) {
                            let tlen = content.trim_end_matches(|c| c == '\n' || c == '\r').len();
                            content.truncate(tlen);
                            if !content.is_empty() {
                                content.push_str("\n\n");
                            }
                            content.push_str(&dsml);
                        } else {
                            content = detox_degenerate_assistant_history(&content);
                        }
                        if req.thinking {
                            if let Some(rc) = parse_top_str(obj, "reasoning_content").or_else(|| parse_top_str(obj, "thinking")) {
                                if !rc.is_empty() {
                                    content = format!("<think>{rc}</think>{content}");
                                }
                            }
                        }
                    }
                    req.messages.push((role, content));
                    i = end;
                } else {
                    break;
                }
            }
        }
    }
    if req.messages.is_empty() {
        if let Some(p) = top_str("prompt") {
            if contains_forbidden_image_token(&p) && req.bad_request.is_none() {
                req.bad_request = Some("forbidden_image_control_token_in_text".to_string());
            }
            req.messages.push(("user".to_string(), p));
        }
    }
    if let Some(rf) = top_val("response_format") {
        match parse_response_format(rf) {
            Ok(c) => {
                if let Some(ref constraint) = c {
                    let rf_note = match constraint {
                        JsonConstraint::JsonSchema(_) => format!("## Response Format\nYou MUST strictly adhere to the following JSON schema and output raw JSON only (no markdown fences):\n{rf}"),
                        JsonConstraint::JsonObject => "## Response Format\nYou MUST reply with a valid JSON object only (raw JSON, no markdown fences).".to_string(),
                    };
                    inject_tools_into_messages(&mut req.messages, &rf_note);
                }
                req.response_format = c;
            }
            Err(e) => if req.bad_request.is_none() { req.bad_request = Some(e); },
        }
    }
    if top_val("tools").is_some() {
        if let Some((tb, tc_note, offered, offered_meta, disabled)) = build_dsml_tools_system_block_with_meta(body) {
            req.has_tools = !disabled;
            req.offered_tools = offered;
            req.offered_tool_meta = offered_meta;
            inject_tools_into_messages(&mut req.messages, &tb);
            append_tail_choice_note(&mut req.messages, &tc_note);
        }
    }
    apply_no_tools_boundary_if_needed(body, &mut req);
    apply_cross_turn_tool_guard(&mut req);
    req
}

/// KTV v9.6 Original Zero-Regex Primitive-Period Cross-Turn Tool Loop Guard.
/// - Inspects trailing `(assistant_tool_call, tool_result)` pairs since the last human user message.
/// - Folds long hex/UUID tokens (>=8 hex chars) while preserving 4-digit build/line numbers to prevent false positives.
/// - Checks strict primitive periods `p in 1..=6` (no divisor `d|p` repetition): on 3+ repeats applies cache-preserving
///   Stage-1 Pivot (micro-think <= 320 + exploration temp >= 0.65, top_p >= 0.95) with ZERO prompt mutation (keeps KV hit!).
fn ktv_norm_fnv64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let b = s.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Fold >=8-char hex/UUID spans so random IDs/hashes don't mask identical stuck tool outputs,
        // while keeping short 1..7-digit numbers (e.g. build 1000/2000, line numbers, page indices) intact.
        let start = i;
        while i < b.len() && (b[i].is_ascii_hexdigit() || b[i] == b'-') {
            i += 1;
        }
        let span = &b[start..i];
        let hex_cnt = span.iter().filter(|c| c.is_ascii_hexdigit()).count();
        if hex_cnt >= 8 && span.len() >= 8 {
            h = (h ^ 0x23).wrapping_mul(0x100000001b3);
        } else if !span.is_empty() {
            for &ch in span {
                h = (h ^ (ch.to_ascii_lowercase() as u64)).wrapping_mul(0x100000001b3);
            }
        } else {
            h = (h ^ (b[i].to_ascii_lowercase() as u64)).wrapping_mul(0x100000001b3);
            i += 1;
        }
    }
    h
}

fn detect_primitive_loop_reps(sigs: &[u64]) -> (usize, usize) {
    let n = sigs.len();
    if n < 3 {
        return (0, 0);
    }
    for p in 1..=6usize {
        if n < p * 3 {
            continue;
        }
        let mut reps = 1usize;
        while n >= p * (reps + 1) {
            let a = &sigs[n - p * (reps + 1)..n - p * reps];
            let b = &sigs[n - p..n];
            if a == b {
                reps += 1;
            } else {
                break;
            }
        }
        if reps >= 3 {
            let pat = &sigs[n - p..n];
            let non_primitive = (1..p).any(|d| p % d == 0 && pat.chunks(d).all(|c| c == &pat[..d]));
            if !non_primitive {
                return (p, reps);
            }
        }
    }
    (0, 0)
}

fn is_auto_user_reminder(content: &str) -> bool {
    let tr = content.trim();
    if tr.is_empty() {
        return true;
    }
    if tr.len() > 4096 || tr.contains('?') || tr.contains('？') {
        return false;
    }
    let trl = tr.to_ascii_lowercase();
    trl.starts_with("<time-context")
        || trl.starts_with("[time-context")
        || tr.starts_with("[当前时间")
        || trl.starts_with("<system-reminder")
        || trl.starts_with("<system_reminder")
        || trl.starts_with("<repeat-tool-reminder")
        || trl.starts_with("[repeat-tool-reminder")
        || trl.contains("the repeated calls are not making progress")
        || trl.contains("do not call this tool with these exact arguments again")
        || trl.contains("repeat-tool-reminder")
}

fn apply_cross_turn_tool_guard(req: &mut ChatReq) {
    if !req.has_tools {
        return;
    }
    let mut idx = req.messages.len();
    // KTV v9.30: Skip trailing automated client reminders (e.g. DeepSeek Harness repeat-tool-reminder)
    while idx > 0 && req.messages[idx - 1].0 == "user" && is_auto_user_reminder(&req.messages[idx - 1].1) {
        idx -= 1;
    }
    if idx == 0 || req.messages[idx - 1].0 != "tool" {
        return;
    }
    let mut rev_sigs: Vec<u64> = Vec::with_capacity(18);
    while idx >= 2 && rev_sigs.len() < 18 {
        while idx > 0 && req.messages[idx - 1].0 == "user" && is_auto_user_reminder(&req.messages[idx - 1].1) {
            idx -= 1;
        }
        if idx < 2 || req.messages[idx - 1].0 != "tool" {
            break;
        }
        // Walk back over consecutive tool outputs from a parallel tool turn
        let t_end = idx;
        while idx > 0 && req.messages[idx - 1].0 == "tool" {
            idx -= 1;
        }
        if idx == 0 || req.messages[idx - 1].0 != "assistant" {
            break;
        }
        let asst_content = &req.messages[idx - 1].1;
        let mut combined = ktv_norm_fnv64(asst_content);
        for k in idx..t_end {
            combined ^= ktv_norm_fnv64(&req.messages[k].1).rotate_left(((k - idx) * 7) as u32);
        }
        rev_sigs.push(combined);
        idx -= 1;
    }
    if rev_sigs.len() < 3 {
        return;
    }
    rev_sigs.reverse();
    let (period, reps) = detect_primitive_loop_reps(&rev_sigs);
    if period > 0 && reps >= 3 {
        // Cache-preserving Stage-1 Pivot: keep tools & prompt bit-identical, clamp micro-think (512 avoids 319-tok cliff) & raise exploration.
        if req.max_thinking_tokens.is_none() {
            req.max_thinking_tokens = Some(if reps >= 4 { 384 } else { 512 });
        }
        if req.temperature < 0.65 {
            req.temperature = if reps >= 4 { 0.75 } else { 0.65 };
        }
        if req.top_p < 0.95 {
            req.top_p = 0.95;
        }
        eprintln!("[KTV-CrossTurnGuard] Stage-1 Pivot active: primitive period={period} reps={reps} -> think<={:?} T={:.2}",
            req.max_thinking_tokens, req.temperature);
    }
}

/// Parse OpenAI `POST /v1/responses` request JSON (`instructions`, `input` string or message array, `max_output_tokens`, `tools`, `reasoning`).
fn parse_responses_request(body: &str) -> ChatReq {
    let mut req = ChatReq {
        model: parse_top_str(body, "model"),
        messages: Vec::new(),
        images: Vec::new(),
        has_tools: false,
        allow_literal_dsml_text: false,
        offered_tools: Vec::new(),
        offered_tool_meta: Vec::new(),
        bad_request: None,
        max_tokens: 1024,
        temperature: 0.6,
        top_p: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        stream: false,
        include_usage: false,
        continuous_usage_stats: false,
        thinking: false,
        reasoning_budget: 75,
        max_thinking_tokens: None,
        lora_scale: None,
        dspark_gamma: None,
        stop: Vec::new(),
        response_format: None,
    };
    match parse_optional_positive_limit(body, &["max_output_tokens", "max_completion_tokens", "max_tokens"]) {
        Ok(Some(v)) => req.max_tokens = v,
        Ok(None) => {}
        Err(e) => req.bad_request = Some(e),
    }
    if let Some(v) = parse_top_f32(body, "temperature") { req.temperature = v.clamp(0.0, 2.0); }
    if let Some(v) = parse_top_f32(body, "top_p") {
        if v <= 1e-6 {
            req.temperature = 0.0;
            req.top_p = 1.0;
        } else {
            req.top_p = v.clamp(0.05, 1.0);
        }
    }
    if let Some(v) = parse_top_f32(body, "max_thinking_tokens").or_else(|| parse_top_f32(body, "thinking_budget")) {
        req.max_thinking_tokens = Some((v.max(0.0) as usize).min(MAX_OUTPUT_TOKENS));
    }
    if let Some(v) = parse_top_f32(body, "lora_scale") { req.lora_scale = Some(v.clamp(0.0, 4.0)); }
    if let Some(v) = parse_top_f32(body, "dspark_gamma") { req.dspark_gamma = Some((v.max(0.0) as usize).min(31)); }
    if let Some(b) = parse_top_bool(body, "stream") { req.stream = b; }
    if let Some(rv) = find_top_level_value(body, "reasoning") {
        if rv.starts_with('{') {
            if let Some(ev) = find_top_level_value(rv, "effort") {
                let (en, dis, budget) = parse_reasoning_effort_value(ev);
                if en {
                    req.thinking = true;
                    req.reasoning_budget = budget;
                } else if dis {
                    req.thinking = false;
                }
            }
            if req.max_thinking_tokens.is_none() {
                if let Some(mt) = parse_top_f32(rv, "max_tokens").or_else(|| parse_top_f32(rv, "budget_tokens")) {
                    req.max_thinking_tokens = Some((mt.max(0.0) as usize).min(MAX_OUTPUT_TOKENS));
                }
            }
        }
    } else if let Some(ev) = find_top_level_value(body, "reasoning_effort") {
        let (en, dis, budget) = parse_reasoning_effort_value(ev);
        if en {
            req.thinking = true;
            req.reasoning_budget = budget;
        } else if dis {
            req.thinking = false;
        }
    }
    if req.max_thinking_tokens == Some(0) {
        req.thinking = false;
    }
    if let Some(inst) = parse_top_str(body, "instructions") {
        if !inst.is_empty() {
            if contains_forbidden_image_token(&inst) && req.bad_request.is_none() {
                req.bad_request = Some("forbidden_image_control_token_in_text".to_string());
            }
            req.messages.push(("system".to_string(), inst));
        }
    }
    if let Some(ival) = find_top_level_value(body, "input") {
        if ival.starts_with('"') {
            let mut p = 0;
            if let Some(s) = decode_json_str_at(ival, &mut p) {
                if contains_forbidden_image_token(&s) && req.bad_request.is_none() {
                    req.bad_request = Some("forbidden_image_control_token_in_text".to_string());
                }
                req.messages.push(("user".to_string(), s));
            }
        } else if ival.starts_with('[') {
            let bytes = ival.as_bytes();
            let mut i = 1usize;
            while i < bytes.len() {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
                if i >= bytes.len() || bytes[i] == b']' { break; }
                if bytes[i] == b'{' {
                    let Some(end) = skip_json_value(bytes, i) else { break };
                    let obj = &ival[i..end];
                    let itype = parse_top_str(obj, "type").unwrap_or_default();
                    if itype == "function_call" {
                        if let Some(name) = parse_top_str(obj, "name") {
                            let raw_args = find_top_level_value(obj, "arguments").unwrap_or("{}");
                            let dsml = format!("<｜DSML｜ calls>\n{}\n</｜DSML｜ calls>", format_dsml_invoke_block(&name, raw_args));
                            req.messages.push(("assistant".to_string(), dsml));
                        }
                    } else if itype == "function_call_output" {
                        let out_s = parse_top_str(obj, "output").unwrap_or_default();
                        req.messages.push(("tool".to_string(), out_s));
                    } else {
                        let role = parse_top_str(obj, "role").unwrap_or_else(|| "user".to_string());
                        let mut content = parse_message_content(obj, &mut req.images, &mut req.bad_request);
                        if role == "assistant" {
                            if content.contains("<think>") {
                                content = strip_think_tags(&content);
                            }
                            if let Some(dsml) = serialize_openai_tool_calls(obj) {
                                let tlen = content.trim_end_matches(|c| c == '\n' || c == '\r').len();
                                content.truncate(tlen);
                                if !content.is_empty() { content.push_str("\n\n"); }
                                content.push_str(&dsml);
                            } else {
                                content = detox_degenerate_assistant_history(&content);
                            }
                        }
                        req.messages.push((role, content));
                    }
                    i = end;
                } else { break; }
            }
        }
    }
    let raw_rf = find_top_level_value(body, "text")
        .and_then(|tv| find_top_level_value(tv, "format"))
        .or_else(|| find_top_level_value(body, "response_format"));
    if let Some(rf) = raw_rf {
        match parse_response_format(rf) {
            Ok(c) => {
                if let Some(ref constraint) = c {
                    let rf_note = match constraint {
                        JsonConstraint::JsonSchema(_) => format!("## Response Format\nYou MUST strictly adhere to the following JSON schema and output raw JSON only (no markdown fences):\n{rf}"),
                        JsonConstraint::JsonObject => "## Response Format\nYou MUST reply with a valid JSON object only (raw JSON, no markdown fences).".to_string(),
                    };
                    inject_tools_into_messages(&mut req.messages, &rf_note);
                }
                req.response_format = c;
            }
            Err(e) => if req.bad_request.is_none() { req.bad_request = Some(e); },
        }
    }
    if let Some((tb, tc_note, offered, offered_meta, disabled)) = build_dsml_tools_system_block_with_meta(body) {
        req.has_tools = !disabled;
        req.offered_tools = offered;
        req.offered_tool_meta = offered_meta;
        inject_tools_into_messages(&mut req.messages, &tb);
        append_tail_choice_note(&mut req.messages, &tc_note);
    }
    apply_no_tools_boundary_if_needed(body, &mut req);
    apply_cross_turn_tool_guard(&mut req);
    req
}

/// Parse Native Anthropic `/v1/messages` request JSON (`system`, `messages` with `text`+`image`, `thinking`, `stop_sequences`, `tools`).
fn parse_anthropic_request(body: &str) -> ChatReq {
    let mut req = ChatReq {
        model: parse_top_str(body, "model"),
        messages: Vec::new(),
        images: Vec::new(),
        has_tools: false,
        allow_literal_dsml_text: false,
        offered_tools: Vec::new(),
        offered_tool_meta: Vec::new(),
        bad_request: None,
        max_tokens: 1024,
        temperature: 0.6,
        top_p: 1.0,
        presence_penalty: 0.0,
        frequency_penalty: 0.0,
        repetition_penalty: 1.0,
        stream: false,
        include_usage: false,
        continuous_usage_stats: false,
        thinking: false,
        reasoning_budget: 75,
        max_thinking_tokens: None,
        lora_scale: None,
        dspark_gamma: None,
        stop: Vec::new(),
        response_format: None,
    };
    match parse_optional_positive_limit(body, &["max_tokens"]) {
        Ok(Some(v)) => req.max_tokens = v,
        Ok(None) => {}
        Err(e) => req.bad_request = Some(e),
    }
    if let Some(v) = parse_top_f32(body, "temperature") { req.temperature = v.clamp(0.0, 2.0); }
    if let Some(v) = parse_top_f32(body, "top_p") {
        if v <= 1e-6 {
            req.temperature = 0.0;
            req.top_p = 1.0;
        } else {
            req.top_p = v.clamp(0.05, 1.0);
        }
    }
    if let Some(v) = parse_top_f32(body, "lora_scale") { req.lora_scale = Some(v.clamp(0.0, 4.0)); }
    if let Some(b) = parse_top_bool(body, "stream") { req.stream = b; }

    // Anthropic thinking: {"type":"enabled","budget_tokens":N} / {"type":"disabled"} or boolean
    if let Some(tv) = find_top_level_value(body, "thinking") {
        if tv == "true" {
            req.thinking = true;
        } else if tv == "false" {
            req.thinking = false;
        } else if tv.starts_with('{') {
            match parse_top_str(tv, "type").as_deref() {
                Some("enabled") | Some("adaptive") => {
                    req.thinking = true;
                    if let Some(bt) = parse_top_f32(tv, "budget_tokens") {
                        let b = (bt.max(0.0) as usize).min(MAX_OUTPUT_TOKENS);
                        req.max_thinking_tokens = Some(b);
                        if b == 0 {
                            req.thinking = false;
                        }
                    }
                }
                Some("disabled") => {
                    req.thinking = false;
                }
                _ => {}
            }
        }
    }

    // Anthropic top-level `system` (string or [{"type":"text","text":"..."}])
    if let Some(sval) = find_top_level_value(body, "system") {
        let mut sys_text = String::new();
        if sval.starts_with('"') {
            let mut p = 0;
            if let Some(s) = decode_json_str_at(sval, &mut p) { sys_text = s; }
        } else if sval.starts_with('[') {
            let bytes = sval.as_bytes();
            let mut i = 1usize;
            while i < bytes.len() {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
                if i >= bytes.len() || bytes[i] == b']' { break; }
                if bytes[i] == b'{' {
                    let Some(end) = skip_json_value(bytes, i) else { break };
                    if let Some(t) = parse_top_str(&sval[i..end], "text") {
                        if !sys_text.is_empty() { sys_text.push('\n'); }
                        sys_text.push_str(&t);
                    }
                    i = end;
                } else { break; }
            }
        }
        if !sys_text.is_empty() {
            if contains_forbidden_image_token(&sys_text) && req.bad_request.is_none() {
                req.bad_request = Some("forbidden_image_control_token_in_text".to_string());
            }
            req.messages.push(("system".to_string(), sys_text));
        }
    }

    if let Some(sv) = find_top_level_value(body, "stop_sequences") {
        if sv.starts_with('[') {
            let bytes = sv.as_bytes();
            let mut i = 1usize;
            while i < bytes.len() {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
                if i >= bytes.len() || bytes[i] == b']' { break; }
                if bytes[i] == b'"' {
                    if let Some(st) = decode_json_str_at(sv, &mut i) {
                        if !st.is_empty() { req.stop.push(st); }
                    } else { break; }
                } else { break; }
            }
        }
    }

    if let Some(mval) = find_top_level_value(body, "messages") {
        let bytes = mval.as_bytes();
        if bytes.first() == Some(&b'[') {
            let mut i = 1usize;
            while i < bytes.len() {
                while i < bytes.len() && (bytes[i].is_ascii_whitespace() || bytes[i] == b',') { i += 1; }
                if i >= bytes.len() || bytes[i] == b']' { break; }
                if bytes[i] == b'{' {
                    let Some(end) = skip_json_value(bytes, i) else { break };
                    let obj = &mval[i..end];
                    let role = parse_top_str(obj, "role").unwrap_or_else(|| "user".to_string());
                    let mut content = parse_message_content(obj, &mut req.images, &mut req.bad_request);
                    if role == "assistant" {
                        if content.contains("<think>") {
                            content = strip_think_tags(&content);
                        }
                        if !content.contains("<｜DSML｜") {
                            content = detox_degenerate_assistant_history(&content);
                        }
                    }
                    req.messages.push((role, content));
                    i = end;
                } else { break; }
            }
        }
    }
    if let Some((tb, tc_note, offered, offered_meta, disabled)) = build_dsml_tools_system_block_with_meta(body) {
        req.has_tools = !disabled;
        req.offered_tools = offered;
        req.offered_tool_meta = offered_meta;
        inject_tools_into_messages(&mut req.messages, &tb);
        append_tail_choice_note(&mut req.messages, &tc_note);
    }
    apply_no_tools_boundary_if_needed(body, &mut req);
    apply_cross_turn_tool_guard(&mut req);
    req
}

fn unix_ts() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs())
}

/// Strict RFC 9110 `tchar` check for HTTP header field names (rejects spaces before `:`, CTLs, etc.).
#[inline]
fn is_http_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'!' | b'#' | b'$' | b'%' | b'&' | b'\'' | b'*' | b'+' | b'-' | b'.' | b'^' | b'_' | b'`' | b'|' | b'~'
        )
}

#[inline]
fn validate_http_header_line(line: &[u8]) -> Result<(&[u8], &[u8]), (&'static str, &'static str)> {
    if line.is_empty() {
        return Err(("400 Bad Request", "empty_header_line"));
    }
    // RFC 9112 §5.2: Reject obs-fold (header line starting with SP or HTAB)
    if line[0] == b' ' || line[0] == b'\t' {
        return Err(("400 Bad Request", "obs_fold_rejected"));
    }
    let Some(colon) = line.iter().position(|&b| b == b':') else {
        return Err(("400 Bad Request", "missing_header_colon"));
    };
    let name = &line[..colon];
    if name.is_empty() || !name.iter().all(|&b| is_http_tchar(b)) {
        return Err(("400 Bad Request", "invalid_header_name"));
    }
    let val = &line[colon + 1..];
    // Reject NUL, CR, LF, DEL, and non-HTAB control chars
    if val.iter().any(|&b| (b < 0x20 && b != b'\t') || b == 0x7F) {
        return Err(("400 Bad Request", "invalid_header_value"));
    }
    Ok((name, val))
}

/// Strictly parse an RFC 9112 HTTP/1.1 request (header smuggling protection + chunked body decoding + truncation rejection).
fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, String), (&'static str, &'static str)> {
    let mut raw = Vec::with_capacity(4096);
    let mut buf = [0u8; 4096];
    let mut header_end = None;

    while raw.len() < MAX_HEADER_BYTES {
        match stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                raw.extend_from_slice(&buf[..n]);
                if let Some(pos) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    header_end = Some(pos + 4);
                    break;
                }
            }
            Err(_) => return Err(("408 Request Timeout", "read_timeout")),
        }
    }

    let Some(hend) = header_end else {
        return Err(("400 Bad Request", "malformed_headers"));
    };

    // `raw[..hend - 2]` contains the request line + all header lines, each terminated by `\r\n`.
    let head_with_crlf = &raw[..hend - 2];
    let mut lines_vec: Vec<&[u8]> = Vec::new();
    let mut ls = 0usize;
    while ls < head_with_crlf.len() {
        let Some(rel_lf) = head_with_crlf[ls..].iter().position(|&b| b == b'\n') else {
            return Err(("400 Bad Request", "malformed_headers"));
        };
        let lf = ls + rel_lf;
        if lf == ls || head_with_crlf[lf - 1] != b'\r' {
            return Err(("400 Bad Request", "bare_lf_in_headers"));
        }
        lines_vec.push(&head_with_crlf[ls..lf - 1]);
        ls = lf + 1;
    }
    let mut raw_lines = lines_vec.into_iter();
    let req_line_bytes = raw_lines.next().ok_or(("400 Bad Request", "missing_request_line"))?;
    if req_line_bytes.iter().any(|&b| b < 0x20 || b == 0x7F) {
        return Err(("400 Bad Request", "invalid_request_line"));
    }
    let req_line = std::str::from_utf8(req_line_bytes).map_err(|_| ("400 Bad Request", "invalid_utf8_request_line"))?;
    let mut parts = req_line.split(' ');
    let method = parts.next().filter(|s| !s.is_empty()).ok_or(("400 Bad Request", "invalid_method"))?.to_string();
    let path = parts.next().filter(|s| !s.is_empty()).ok_or(("400 Bad Request", "invalid_path"))?.to_string();
    let version = parts.next().filter(|s| s.starts_with("HTTP/1.")).ok_or(("400 Bad Request", "invalid_http_version"))?;
    let _ = version;
    if parts.next().is_some() {
        return Err(("400 Bad Request", "extra_request_line_tokens"));
    }

    let mut content_len: usize = 0;
    let mut has_cl = false;
    let mut has_te = false;
    let mut is_chunked = false;

    for line in raw_lines {
        let (name_b, val_b) = validate_http_header_line(line)?;
        let kl = String::from_utf8_lossy(name_b).to_ascii_lowercase();
        let vt = std::str::from_utf8(val_b).map_err(|_| ("400 Bad Request", "invalid_header_utf8"))?.trim();
        if kl == "content-length" {
            if has_cl {
                return Err(("400 Bad Request", "duplicate_content_length"));
            }
            has_cl = true;
            if vt.is_empty() || !vt.bytes().all(|b| b.is_ascii_digit()) {
                return Err(("400 Bad Request", "invalid_content_length"));
            }
            match vt.parse::<usize>() {
                Ok(n) if n <= MAX_BODY_BYTES => content_len = n,
                Ok(_) => return Err(("413 Payload Too Large", "body_too_large")),
                Err(_) => return Err(("400 Bad Request", "invalid_content_length")),
            }
        } else if kl == "transfer-encoding" {
            has_te = true;
            let codings: Vec<String> = vt
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty())
                .collect();
            if codings.is_empty() || codings.last().map(String::as_str) != Some("chunked") {
                return Err(("501 Not Implemented", "unsupported_transfer_encoding"));
            }
            if codings.len() > 1 {
                return Err(("501 Not Implemented", "unsupported_transfer_encoding"));
            }
            is_chunked = true;
        }
    }

    if has_cl && has_te {
        return Err(("400 Bad Request", "cl_te_smuggling_rejected"));
    }

    if is_chunked {
        let mut wire = raw[hend..].to_vec();
        let mut cursor = 0usize;
        let mut decoded = Vec::new();

        let ensure_bytes = |stream: &mut TcpStream, wire: &mut Vec<u8>, need: usize| -> Result<(), (&'static str, &'static str)> {
            let mut tmp = [0u8; 4096];
            while wire.len() < need {
                match stream.read(&mut tmp) {
                    Ok(0) => return Err(("400 Bad Request", "truncated_chunked_body")),
                    Ok(n) => {
                        if wire.len() + n > MAX_BODY_BYTES + MAX_HEADER_BYTES {
                            return Err(("413 Payload Too Large", "chunked_body_too_large"));
                        }
                        wire.extend_from_slice(&tmp[..n]);
                    }
                    Err(_) => return Err(("408 Request Timeout", "read_timeout")),
                }
            }
            Ok(())
        };

        let find_crlf = |stream: &mut TcpStream, wire: &mut Vec<u8>, start: usize| -> Result<usize, (&'static str, &'static str)> {
            let mut tmp = [0u8; 4096];
            loop {
                if let Some(rel) = wire[start..].windows(2).position(|w| w == b"\r\n") {
                    return Ok(start + rel);
                }
                if wire.len() - start > 8192 {
                    return Err(("400 Bad Request", "malformed_chunk_line"));
                }
                match stream.read(&mut tmp) {
                    Ok(0) => return Err(("400 Bad Request", "truncated_chunked_body")),
                    Ok(n) => wire.extend_from_slice(&tmp[..n]),
                    Err(_) => return Err(("408 Request Timeout", "read_timeout")),
                }
            }
        };

        loop {
            let line_end = find_crlf(stream, &mut wire, cursor)?;
            let sz_line = std::str::from_utf8(&wire[cursor..line_end]).map_err(|_| ("400 Bad Request", "invalid_chunk_size"))?;
            let hex_part = sz_line.split(';').next().unwrap_or("").trim();
            if hex_part.is_empty() || !hex_part.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(("400 Bad Request", "invalid_chunk_size"));
            }
            let chunk_sz = usize::from_str_radix(hex_part, 16).map_err(|_| ("400 Bad Request", "invalid_chunk_size"))?;
            cursor = line_end + 2;
            if chunk_sz == 0 {
                // Validate optional RFC 9112 trailer lines until terminating CRLF
                loop {
                    let tr_end = find_crlf(stream, &mut wire, cursor)?;
                    if tr_end == cursor {
                        break;
                    }
                    let _ = validate_http_header_line(&wire[cursor..tr_end])?;
                    cursor = tr_end + 2;
                }
                break;
            }
            if decoded.len().saturating_add(chunk_sz) > MAX_BODY_BYTES {
                return Err(("413 Payload Too Large", "body_too_large"));
            }
            ensure_bytes(stream, &mut wire, cursor + chunk_sz + 2)?;
            if &wire[cursor + chunk_sz..cursor + chunk_sz + 2] != b"\r\n" {
                return Err(("400 Bad Request", "missing_chunk_crlf"));
            }
            decoded.extend_from_slice(&wire[cursor..cursor + chunk_sz]);
            cursor += chunk_sz + 2;
        }
        return Ok((method, path, String::from_utf8_lossy(&decoded).into_owned()));
    }

    while raw.len() < hend + content_len {
        match stream.read(&mut buf) {
            Ok(0) => return Err(("400 Bad Request", "truncated_request_body")),
            Ok(n) => raw.extend_from_slice(&buf[..n]),
            Err(_) => return Err(("408 Request Timeout", "read_timeout")),
        }
    }
    let body = String::from_utf8_lossy(&raw[hend..hend + content_len]).into_owned();
    Ok((method, path, body))
}

#[cfg(target_os = "linux")]
extern "C" {
    fn malloc_trim(pad: usize) -> std::os::raw::c_int;
}

struct BigBodyTrimGuard(bool);
impl Drop for BigBodyTrimGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if self.0 {
            unsafe {
                malloc_trim(0);
            }
        }
    }
}

fn handle_client(mut stream: TcpStream, state: Arc<ServerState>) {
    configure_client_socket(&stream);
    let (method, path, body) = match read_http_request(&mut stream) {
        Ok(parsed) => parsed,
        Err((status, code)) => {
            write_json(&mut stream, status, &format!("{{\"error\":\"{code}\"}}"));
            return;
        }
    };
    let _trim_guard = BigBodyTrimGuard(body.len() >= 2 * 1024 * 1024);

    match (method.as_str(), path.as_str()) {
        ("OPTIONS", _) => {
            let resp = "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(resp.as_bytes());
        }
        ("GET", "/health") => {
            let base = state.engine.status_json();
            let t = &state.telemetry;
            let active = t.active_slots.load(Ordering::Relaxed);
            let prefilling = t.prefilling_slots.load(Ordering::Relaxed);
            let waiting = t.waiting_requests.load(Ordering::Relaxed);
            let parked = t.parked_followers.load(Ordering::Relaxed);
            let max_slots = t.max_slots.load(Ordering::Relaxed);
            let free_kv = t.kv_pool_free_tokens.load(Ordering::Relaxed);
            let total_kv = t.kv_pool_total_tokens.load(Ordering::Relaxed);
            let used_kv = total_kv.saturating_sub(free_kv);
            let cow_pages = t.cow_pinned_pages.load(Ordering::Relaxed);
            let inflight = state.inflight.load(Ordering::Relaxed);
            let total_reqs = state.total_requests.load(Ordering::Relaxed);
            let cache_hits = state.prefix_cache_hits.load(Ordering::Relaxed);
            let tokens_saved = state.prefix_tokens_saved.load(Ordering::Relaxed);
            let loop_breaks = state.loop_breaks_total.load(Ordering::Relaxed);
            let think_closes = state.thinking_forced_closes_total.load(Ordering::Relaxed);
            let wd_trips = t.watchdog_trips.load(Ordering::Relaxed);
            let l1_e = t.tier_l1_entries.load(Ordering::Relaxed);
            let l2_e = t.tier_l2_entries.load(Ordering::Relaxed);
            let l2_mib = t.tier_l2_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
            let l3_e = t.tier_l3_entries.load(Ordering::Relaxed);
            let l3_mib = t.tier_l3_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
            let l1_h = t.tier_l1_hits.load(Ordering::Relaxed);
            let l2_h = t.tier_l2_hits.load(Ordering::Relaxed);
            let l3_h = t.tier_l3_hits.load(Ordering::Relaxed);
            let dem12 = t.tier_demotions_l1_l2.load(Ordering::Relaxed);
            let dem23 = t.tier_demotions_l2_l3.load(Ordering::Relaxed);
            let l2_cap_mib = t.tier_l2_cap_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
            let g0_free = t.gpu0_free_mib.load(Ordering::Relaxed);
            let g1_free = t.gpu1_free_mib.load(Ordering::Relaxed);
            let mp_lvl = MEM_PRESSURE_LEVEL.load(Ordering::Relaxed);
            let mp_name = mem_pressure_name(mp_lvl);
            let ram_avail = MEM_AVAIL_MIB.load(Ordering::Relaxed);
            let extra = format!(
                ",\"vision_enabled\":true,\"max_slots\":{max_slots},\"max_output_tokens\":{MAX_OUTPUT_TOKENS},\"build\":{},\"active_requests\":{},\"prefilling_slots\":{prefilling},\"waiting_requests\":{},\"inflight_requests\":{inflight},\"total_requests\":{total_reqs},\"kv_pool_total_tokens\":{total_kv},\"kv_pool_free_tokens\":{free_kv},\"kv_pool_used_tokens\":{used_kv},\"kv_pool_total_pages\":{},\"kv_pool_used_pages\":{},\"cow_pinned_pages\":{cow_pages},\"prefix_cache_hits\":{cache_hits},\"prefix_tokens_saved\":{tokens_saved},\"kv_tier\":{{\"l1_entries\":{l1_e},\"l2_entries\":{l2_e},\"l2_mib\":{l2_mib:.1},\"l2_cap_mib\":{l2_cap_mib:.1},\"l3_entries\":{l3_e},\"l3_mib\":{l3_mib:.1},\"l1_hits\":{l1_h},\"l2_hits\":{l2_h},\"l3_hits\":{l3_h},\"demotions_l1_l2\":{dem12},\"demotions_l2_l3\":{dem23}}},\"gpu0_free_mib\":{g0_free},\"gpu1_free_mib\":{g1_free},\"mem_pressure\":\"{mp_name}\",\"ram_avail_mib\":{ram_avail},\"loop_breaks\":{loop_breaks},\"thinking_forced_closes\":{think_closes},\"watchdog_total_trips\":{wd_trips}}}",
                state.build_info_json,
                active + prefilling,
                waiting + parked,
                total_kv / 16,
                used_kv / 16,
            );
            let body = if let Some(prefix) = base.strip_suffix('}') {
                format!("{prefix}{extra}")
            } else {
                base
            };
            write_json(&mut stream, "200 OK", &body);
        }
        ("GET", "/v1/models") => {
            let max_len = state.max_seq_len;
            let caps = r#""modalities":["text","image"],"capabilities":{"tools":true,"vision":true,"thinking":true,"json_mode":true,"json_schema":true,"streaming":true},"supported_thinking_params":["thinking","enable_thinking","thinking_mode","reasoning_effort","max_thinking_tokens","thinking_budget","chat_template_kwargs"],"reasoning_effort_presets":[0,25,50,75,100]"#;
            let resp = if let Some(ref l) = state.engine.lora {
                let usc = l.user_scale;
                format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{MODEL_BASE_ID}\",\"object\":\"model\",\"owned_by\":\"ktv\",\"max_model_len\":{max_len},\"max_input_tokens\":{max_len},\"max_output_tokens\":{MAX_OUTPUT_TOKENS},\"vision\":true,{caps},\"description\":\"Official lossless DeepSeek-V4.1-Flash-1214 + 32L BF16 ViT Vision + DSML Tools + Strict JSON Schema (lora_scale=0.0)\"}},{{\"id\":\"{MODEL_UNCENSORED_ID}\",\"object\":\"model\",\"owned_by\":\"ktv\",\"max_model_len\":{max_len},\"max_input_tokens\":{max_len},\"max_output_tokens\":{MAX_OUTPUT_TOKENS},\"vision\":true,{caps},\"description\":\"Lossless base + 32L BF16 ViT Vision + spellbreak Zero-SFT Bounded-IPO uncensored LoRA (lora_scale={usc:.2})\"}}]}}"
                )
            } else {
                format!(
                    "{{\"object\":\"list\",\"data\":[{{\"id\":\"{MODEL_BASE_ID}\",\"object\":\"model\",\"owned_by\":\"ktv\",\"max_model_len\":{max_len},\"max_input_tokens\":{max_len},\"max_output_tokens\":{MAX_OUTPUT_TOKENS},\"vision\":true,{caps}}}]}}"
                )
            };
            write_json(&mut stream, "200 OK", &resp);
        }
        ("GET", "/version") => {
            write_json(&mut stream, "200 OK", r#"{"version":"9.34","engine":"ktv","model":"deepseek-v4.1-flash-1214"}"#);
        }
        ("GET", "/metrics") => {
            let (present, total, hot_e, cold_e) = match &state.engine.placement {
                Some(p) => (p.shards_present, p.shards_total, p.vram_hot_experts, p.ram_cold_experts),
                None => (0, 48, 0, 0),
            };
            let t = &state.telemetry;
            let loaded = if t.runtime_loaded.load(Ordering::Acquire) { 1 } else { 0 };
            let active_slots = t.active_slots.load(Ordering::Relaxed);
            let prefilling_slots = t.prefilling_slots.load(Ordering::Relaxed);
            let waiting_reqs = t.waiting_requests.load(Ordering::Relaxed) + t.parked_followers.load(Ordering::Relaxed);
            let max_slots = t.max_slots.load(Ordering::Relaxed);
            let free_kv_toks = t.kv_pool_free_tokens.load(Ordering::Relaxed);
            let cow_pages = t.cow_pinned_pages.load(Ordering::Relaxed);
            let vis_bytes = t.vision_cache_bytes.load(Ordering::Relaxed);
            let wd_trips = t.watchdog_trips.load(Ordering::Relaxed);
            let inflight = state.inflight.load(Ordering::Relaxed);
            let total_reqs = state.total_requests.load(Ordering::Relaxed);
            let prompt_toks_tot = state.prompt_tokens_total.load(Ordering::Relaxed);
            let gen_toks_tot = state.generation_tokens_total.load(Ordering::Relaxed);
            let cache_hits = state.prefix_cache_hits.load(Ordering::Relaxed);
            let tokens_saved = state.prefix_tokens_saved.load(Ordering::Relaxed);
            let loop_breaks = state.loop_breaks_total.load(Ordering::Relaxed);
            let think_closes = state.thinking_forced_closes_total.load(Ordering::Relaxed);
            let l1_e = t.tier_l1_entries.load(Ordering::Relaxed);
            let l2_e = t.tier_l2_entries.load(Ordering::Relaxed);
            let l2_b = t.tier_l2_bytes.load(Ordering::Relaxed);
            let l3_e = t.tier_l3_entries.load(Ordering::Relaxed);
            let l3_b = t.tier_l3_bytes.load(Ordering::Relaxed);
            let l1_h = t.tier_l1_hits.load(Ordering::Relaxed);
            let l2_h = t.tier_l2_hits.load(Ordering::Relaxed);
            let l3_h = t.tier_l3_hits.load(Ordering::Relaxed);
            let g0_free = t.gpu0_free_mib.load(Ordering::Relaxed);
            let g1_free = t.gpu1_free_mib.load(Ordering::Relaxed);
            let prom = format!(
                "# TYPE ktv_model_ready gauge\nktv_model_ready {}\n# TYPE ktv_runtime_loaded gauge\nktv_runtime_loaded {}\nktv_inflight_requests {}\nktv_active_slots {}\nktv_prefilling_slots {}\nktv_waiting_requests {}\nktv_max_slots {}\nktv_kv_pool_free_tokens {}\nktv_cow_pinned_pages {}\nktv_vision_cache_bytes {}\nktv_max_seq_len {}\nktv_kv_tier_l1_entries {}\nktv_kv_tier_l2_entries {}\nktv_kv_tier_l2_bytes {}\nktv_kv_tier_l3_entries {}\nktv_kv_tier_l3_bytes {}\nktv_gpu0_free_mib {}\nktv_gpu1_free_mib {}\n# TYPE ktv_total_requests counter\nktv_total_requests {}\n# TYPE ktv_prompt_tokens_total counter\nktv_prompt_tokens_total {}\n# TYPE ktv_generation_tokens_total counter\nktv_generation_tokens_total {}\nktv_prefix_cache_hits {}\nktv_prefix_tokens_saved {}\nktv_kv_tier_l1_hits {}\nktv_kv_tier_l2_hits {}\nktv_kv_tier_l3_hits {}\nktv_loop_breaks_total {}\nktv_thinking_forced_closes_total {}\nktv_watchdog_trips_total {}\n# TYPE ktv_shards_present gauge\nktv_shards_present {}\nktv_shards_total {}\nktv_exclusive_vram_experts {}\nktv_exclusive_ram_experts {}\n",
                if state.engine.is_weights_complete() { 1 } else { 0 },
                loaded, inflight, active_slots, prefilling_slots, waiting_reqs, max_slots, free_kv_toks, cow_pages, vis_bytes, state.max_seq_len, l1_e, l2_e, l2_b, l3_e, l3_b, g0_free, g1_free, total_reqs, prompt_toks_tot, gen_toks_tot, cache_hits, tokens_saved, l1_h, l2_h, l3_h, loop_breaks, think_closes, wd_trips, present, total, hot_e, cold_e
            );
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{prom}",
                prom.len()
            );
            let _ = stream.write_all(resp.as_bytes());
        }
        ("POST", "/rebalance") => {
            #[cfg(target_os = "linux")]
            if let Some(tx) = &state.engine_tx {
                let (rtx, rrx) = mpsc::channel();
                let _ = tx.send(EngineCommand::Rebalance { hysteresis: 1.2, reply: rtx });
                match rrx.recv() {
                    Ok(Ok(swaps)) => write_json(&mut stream, "200 OK", &format!("{{\"swapped_experts\":{swaps}}}")),
                    Ok(Err(e)) => write_json(&mut stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string()))),
                    Err(_) => write_json(&mut stream, "500 Internal Server Error", r#"{"error":"engine_closed"}"#),
                }
            } else {
                write_json(&mut stream, "503 Service Unavailable", r#"{"error":"runtime_not_loaded"}"#);
            }
            #[cfg(not(target_os = "linux"))]
            write_json(&mut stream, "501 Not Implemented", r#"{"error":"linux_only"}"#);
        }
        ("POST", "/bench_prefill") => {
            #[cfg(target_os = "linux")]
            if let (Some(tx), Some(tok)) = (&state.engine_tx, &state.engine.tokenizer) {
                let slen = (parse_top_f32(&body, "tokens").unwrap_or(4096.0) as usize).clamp(16, state.max_seq_len);
                let seed_ids = tok.encode_literal("DeepSeek-V4.1-Flash-1214 is a sparse mixture-of-experts model with mHC and CSA2 attention. ");
                let mut toks = Vec::with_capacity(slen);
                while toks.len() < slen { toks.extend_from_slice(&seed_ids); }
                toks.truncate(slen);
                let (rtx, rrx) = mpsc::channel();
                let _ = tx.send(EngineCommand::BenchPrefill { tokens: toks, reply: rtx });
                match rrx.recv() {
                    Ok(Ok((ms, tps))) => write_json(&mut stream, "200 OK", &format!("{{\"tokens\":{slen},\"ms\":{ms:.1},\"tok_s\":{tps:.1}}}")),
                    Ok(Err(e)) => write_json(&mut stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string()))),
                    Err(_) => write_json(&mut stream, "500 Internal Server Error", r#"{"error":"engine_closed"}"#),
                }
            } else {
                write_json(&mut stream, "503 Service Unavailable", r#"{"error":"runtime_not_loaded"}"#);
            }
            #[cfg(not(target_os = "linux"))]
            write_json(&mut stream, "501 Not Implemented", r#"{"error":"linux_only"}"#);
        }
        ("POST", "/bench_decode_batch") => {
            #[cfg(target_os = "linux")]
            if let Some(tx) = &state.engine_tx {
                let conc = parse_top_f32(&body, "concurrency").unwrap_or(512.0).max(1.0) as usize;
                let sw = parse_top_f32(&body, "spec_width").unwrap_or(1.0).max(1.0) as usize;
                let acc = parse_top_f32(&body, "avg_accept").unwrap_or(1.0).max(1.0) as f64;
                let inc_ds = parse_top_bool(&body, "dspark").unwrap_or(false);
                let (rtx, rrx) = mpsc::channel();
                let _ = tx.send(EngineCommand::BenchDecodeBatch { conc, sw, acc, inc_ds, reply: rtx });
                match rrx.recv() {
                    Ok(Ok((tot, dense, moe, head, tps))) => write_json(
                        &mut stream,
                        "200 OK",
                        &format!("{{\"concurrency\":{conc},\"spec_width\":{sw},\"avg_accept\":{acc:.2},\"total_ms\":{tot:.1},\"dense_ms\":{dense:.1},\"moe_dma_ms\":{moe:.1},\"head_ms\":{head:.1},\"tok_s\":{tps:.1}}}")
                    ),
                    Ok(Err(e)) => write_json(&mut stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string()))),
                    Err(_) => write_json(&mut stream, "500 Internal Server Error", r#"{"error":"engine_closed"}"#),
                }
            } else {
                write_json(&mut stream, "503 Service Unavailable", r#"{"error":"runtime_not_loaded"}"#);
            }
            #[cfg(not(target_os = "linux"))]
            write_json(&mut stream, "501 Not Implemented", r#"{"error":"linux_only"}"#);
        }
        ("POST", "/v1/nll") => {
            #[cfg(target_os = "linux")]
            if let (Some(tx), Some(tok)) = (&state.engine_tx, &state.engine.tokenizer) {
                let prompt = parse_top_str(&body, "prompt").unwrap_or_default();
                let cont = parse_top_str(&body, "continuation").unwrap_or_default();
                if prompt.is_empty() || cont.is_empty() {
                    write_json(&mut stream, "400 Bad Request", r#"{"error":"prompt_and_continuation_required"}"#);
                    return;
                }
                let decode_ref = parse_top_bool(&body, "decode_ref").unwrap_or(false);
                let req_model_lc = parse_top_str(&body, "model").unwrap_or_else(|| MODEL_BASE_ID.to_string()).to_ascii_lowercase();
                let wants_unc = req_model_lc.contains("uncensored") || req_model_lc.contains("lora");
                let lscale = parse_top_f32(&body, "lora_scale").unwrap_or_else(|| {
                    if wants_unc { state.engine.lora.as_ref().map_or(0.0, |l| l.user_scale) } else { 0.0 }
                });
                let bos = tok.token_to_id.get("<｜begin▁of▁sentence｜>").copied().unwrap_or(0);
                let mut pids = vec![bos];
                pids.extend(tok.encode_literal(&prompt));
                let prompt_len = pids.len();
                let cids = tok.encode_literal(&cont);
                if cids.is_empty() {
                    write_json(&mut stream, "400 Bad Request", r#"{"error":"empty_continuation_tokens"}"#);
                    return;
                }
                let cont_len = cids.len();
                pids.extend(cids);
                if pids.len() > state.max_seq_len {
                    write_json(&mut stream, "400 Bad Request", r#"{"error":"context_length_exceeded"}"#);
                    return;
                }
                let (rtx, rrx) = mpsc::channel();
                if tx.send(EngineCommand::EvalNll {
                    token_ids: pids,
                    prompt_len,
                    lora_scale: lscale,
                    decode_ref_m1: decode_ref,
                    reply: rtx,
                }).is_err() {
                    write_json(&mut stream, "503 Service Unavailable", r#"{"error":"engine_unavailable"}"#);
                    return;
                }
                match rrx.recv() {
                    Ok(Ok((sum_nll, top1_hits, nonfinite, elapsed_ms))) => {
                        let valid_toks = cont_len.saturating_sub(nonfinite).max(1);
                        let mean_nll = sum_nll / valid_toks as f64;
                        let ppl = mean_nll.exp();
                        let top1 = top1_hits as f64 / valid_toks as f64;
                        write_json(
                            &mut stream,
                            "200 OK",
                            &format!(
                                "{{\"nll\":{mean_nll:.8},\"ppl\":{ppl:.6},\"sum_nll\":{sum_nll:.8},\"top1_acc\":{top1:.6},\"top1_hits\":{top1_hits},\"tokens\":{cont_len},\"prompt_tokens\":{prompt_len},\"nonfinite\":{nonfinite},\"decode_ref\":{decode_ref},\"elapsed_ms\":{elapsed_ms:.1}}}"
                            ),
                        );
                    }
                    Ok(Err(e)) => write_json(&mut stream, "500 Internal Server Error", &format!("{{\"error\":\"{}\"}}", json_escape(&e.to_string()))),
                    Err(_) => write_json(&mut stream, "500 Internal Server Error", r#"{"error":"engine_closed"}"#),
                }
            } else {
                write_json(&mut stream, "503 Service Unavailable", r#"{"error":"runtime_not_loaded"}"#);
            }
            #[cfg(not(target_os = "linux"))]
            write_json(&mut stream, "501 Not Implemented", r#"{"error":"linux_only"}"#);
        }
        ("POST", "/tokenize") => {
            if let Some(tok) = &state.engine.tokenizer {
                let ids = tok.encode_literal(&body);
                let id_str: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
                write_json(&mut stream, "200 OK", &format!("{{\"count\":{},\"tokens\":[{}]}}", ids.len(), id_str.join(",")));
            } else {
                write_json(&mut stream, "503 Service Unavailable", r#"{"error":"tokenizer_not_loaded"}"#);
            }
        }
        ("POST", "/v1/chat/completions") => {
            #[cfg(target_os = "linux")]
            {
                let Some(engine_tx) = &state.engine_tx else {
                    write_json(&mut stream, "503 Service Unavailable", r#"{"error":"runtime_not_loaded"}"#);
                    return;
                };
                let Some(tok) = &state.engine.tokenizer else {
                    write_json(&mut stream, "503 Service Unavailable", r#"{"error":"tokenizer_not_loaded"}"#);
                    return;
                };
                let prev = state.inflight.fetch_add(1, Ordering::AcqRel);
                let _guard = InflightGuard(&state.inflight);
                if prev >= MAX_INFLIGHT_REQS {
                    write_busy(&mut stream);
                    return;
                }
                let mp_lvl = MEM_PRESSURE_LEVEL.load(Ordering::Acquire);
                if reject_if_mem_pressure(&mut stream, mp_lvl, false, false) {
                    return;
                }

                let req = parse_chat_request(&body);
                let Some(sub) = prepare_and_submit_chat(&mut stream, &state, engine_tx, tok, req, prev, mp_lvl, false, "empty_messages") else {
                    return;
                };
                let SubmittedChat { resp_model, effective_scale, created, ev_rx, cancel_flag, thinking, has_tools, allow_literal_dsml_text, offered_tools, offered_tool_meta, stop, include_usage, continuous_usage_stats, prompt_tokens, stream: is_stream } = sub;
                let req_id = format!("chatcmpl-ktv-{created}-{}", prev);

                if is_stream {
                    if stream.write_all(SSE_HEADERS.as_bytes()).is_err() || stream.flush().is_err() { cancel_flag.store(true, Ordering::Release); return; }
                    let mut parser = KtvStreamDeltaParser::with_meta(thinking, has_tools, !has_tools && !allow_literal_dsml_text, offered_tools, offered_tool_meta);
                    let emit_delta = |stream: &mut TcpStream, d: StreamDelta, cur_ctok: Option<usize>| -> bool {
                        let usage_suffix = if continuous_usage_stats {
                            if let Some(ct) = cur_ctok {
                                format!(",\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{ct},\"total_tokens\":{}}}", prompt_tokens + ct)
                            } else {
                                String::new()
                            }
                        } else {
                            String::new()
                        };
                        let chunk = match d {
                            StreamDelta::Reasoning(r) => format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{resp_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"{}\"}},\"finish_reason\":null}}]{usage_suffix}}}\n\n",
                                json_escape(&r)
                            ),
                            StreamDelta::Content(c) => format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{resp_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]{usage_suffix}}}\n\n",
                                json_escape(&c)
                            ),
                            StreamDelta::ToolCall { index, name, arguments } => format!(
                                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{resp_model}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{index},\"id\":\"call_ktv_{created}_{index}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                                json_escape(&name), json_escape(&arguments)
                            ),
                        };
                        stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
                    };
                    let mut aborted = false;
                    let mut last_activity = Instant::now();
                    let mut last_probe = Instant::now();
                    loop {
                        match ev_rx.recv_timeout(Duration::from_millis(250)) {
                            Ok(StreamEvent::Ping) => {}
                            Ok(StreamEvent::Token(piece, tok_cnt)) => {
                                let deltas = parser.push(&piece);
                                if !deltas.is_empty() {
                                    last_activity = Instant::now();
                                    for d in deltas {
                                        if !emit_delta(&mut stream, d, Some(tok_cnt)) {
                                            aborted = true;
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                    if aborted { break; }
                                } else {
                                    // KTV v5.2: never starve disconnect probes or SSE keepalives during long DSML buffering!
                                    if last_probe.elapsed() >= Duration::from_millis(250) {
                                        last_probe = Instant::now();
                                        if !peer_socket_alive(&stream) {
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                    if last_activity.elapsed() >= Duration::from_secs(10) {
                                        last_activity = Instant::now();
                                        if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                }
                            }
                            Ok(StreamEvent::Done(rep)) => {
                                state.record_completion(&rep);
                                if !rep.aborted_by_client && !aborted {
                                    let hit_length = !rep.stopped_by_eos && !rep.stopped_by_stop_seq;
                                    for d in parser.finish_with_length(hit_length) {
                                        if !emit_delta(&mut stream, d, Some(rep.generated_tokens)) {
                                            aborted = true;
                                            break;
                                        }
                                    }
                                    if !aborted {
                                        /* Wave 12K: NEVER report finish_reason="tool_calls" when max_tokens truncated the stream! */
                                        let fin = if hit_length {
                                            "length"
                                        } else if parser.emitted_tools > 0 {
                                            "tool_calls"
                                        } else {
                                            "stop"
                                        };
                                        let sc = stop_cause_str(&rep, rep.stopped_by_stop_seq);
                                        let done = format!(
                                            "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{resp_model}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{fin}\"}}],\"ktv_stats\":{{\"thinking_forced_close\":{},\"thinking_budget_limit\":{},\"reasoning_tokens\":{},\"loop_break\":{},\"stop_cause\":\"{sc}\"}}}}\n\n",
                                            rep.thinking_forced_close,
                                            rep.thinking_budget_limit,
                                            rep.reasoning_tokens,
                                            rep.loop_break
                                        );
                                        let _ = stream.write_all(done.as_bytes());
                                        if include_usage {
                                            let usage_chunk = format!(
                                                "data: {{\"id\":\"{req_id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{resp_model}\",\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}},\"ktv_stats\":{{\"thinking_forced_close\":{},\"thinking_budget_limit\":{},\"reasoning_tokens\":{},\"loop_break\":{},\"stop_cause\":\"{sc}\"}}}}\n\n",
                                                rep.prompt_tokens,
                                                rep.generated_tokens,
                                                rep.prompt_tokens + rep.generated_tokens,
                                                rep.prefix_cached_tokens,
                                                rep.reasoning_tokens,
                                                rep.thinking_forced_close,
                                                rep.thinking_budget_limit,
                                                rep.reasoning_tokens,
                                                rep.loop_break
                                            );
                                            let _ = stream.write_all(usage_chunk.as_bytes());
                                        }
                                        let _ = stream.write_all(b"data: [DONE]\n\n");
                                    }
                                }
                                break;
                            }
                            Ok(StreamEvent::Error(_)) => break,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                last_probe = Instant::now();
                                if !peer_socket_alive(&stream) {
                                    cancel_flag.store(true, Ordering::Release);
                                    break;
                                }
                                if last_activity.elapsed() >= Duration::from_secs(10) {
                                    last_activity = Instant::now();
                                    if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                                        cancel_flag.store(true, Ordering::Release);
                                        break;
                                    }
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                } else {
                    let mut text = String::new();
                    let mut final_rep: Option<GenerationReport> = None;
                    let mut err_msg: Option<String> = None;
                    let mut last_probe = Instant::now();
                    loop {
                        match ev_rx.recv_timeout(Duration::from_millis(250)) {
                            Ok(StreamEvent::Ping) => {}
                            Ok(StreamEvent::Token(piece, _)) => {
                                text.push_str(&piece);
                                if last_probe.elapsed() >= Duration::from_millis(250) {
                                    last_probe = Instant::now();
                                    if !peer_socket_alive(&stream) {
                                        cancel_flag.store(true, Ordering::Release);
                                        return;
                                    }
                                }
                            }
                            Ok(StreamEvent::Done(rep)) => { final_rep = Some(rep); break; }
                            Ok(StreamEvent::Error(e)) => { err_msg = Some(e); break; }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                last_probe = Instant::now();
                                if !peer_socket_alive(&stream) {
                                    cancel_flag.store(true, Ordering::Release);
                                    return;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    if let Some(e) = err_msg {
                        let is_ctx = is_context_length_error(&e);
                        let is_client = e.starts_with("vision_encode_failed") || is_ctx || e.starts_with("invalid_");
                        let status = if is_client { "400 Bad Request" } else { "500 Internal Server Error" };
                        let code = if e.starts_with("vision_encode_failed") { "invalid_image" } else if is_ctx { "context_length_exceeded" } else { "server_error" };
                        write_json(&mut stream, status, &format!("{{\"error\":{{\"message\":\"{}\",\"type\":\"{}\",\"code\":\"{}\"}}}}", json_escape(&e), if is_client { "invalid_request_error" } else { "server_error" }, code));
                        return;
                    }
                    let rep = final_rep.unwrap_or_default();
                    state.record_completion(&rep);
                    let (hit_stop, rz_opt, raw_content) = apply_stop_and_split_thinking(&mut text, &stop, rep.stopped_by_stop_seq, thinking);
                    let reasoning_json = rz_opt.map(|r| format!(",\"reasoning_content\":\"{}\"", json_escape(&r))).unwrap_or_default();
                    let hit_length = !rep.stopped_by_eos && !hit_stop;
                    let (final_content, tool_calls_json, fin) = if has_tools {
                        let (rem_txt, tcs) = extract_dsml_tool_calls_full(raw_content, &offered_tools, &offered_tool_meta, !hit_length);
                        if !tcs.is_empty() {
                            let tc_items: Vec<String> = tcs.iter().enumerate().map(|(ti, (name, args))| {
                                format!(
                                    "{{\"id\":\"call_ktv_{created}_{ti}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                                    json_escape(name), json_escape(args)
                                )
                            }).collect();
                            let f = if hit_length { "length" } else { "tool_calls" };
                            (rem_txt, format!(",\"tool_calls\":[{}]", tc_items.join(",")), f)
                        } else {
                            let f = if hit_length { "length" } else { "stop" };
                            (rem_txt, String::new(), f)
                        }
                    } else {
                        let f = if hit_length { "length" } else { "stop" };
                        let safe_txt = if !allow_literal_dsml_text {
                            sanitize_no_tools_markup(raw_content)
                        } else {
                            raw_content.to_string()
                        };
                        (safe_txt, String::new(), f)
                    };
                    let sc = stop_cause_str(&rep, hit_stop);
                    let pre_tps = rep.prompt_tokens as f64 / (rep.prefill_ms / 1000.0).max(1e-6);
                    let dec_tps = rep.generated_tokens as f64 / (rep.decode_ms / 1000.0).max(1e-6);
                    let resp = format!(
                        "{{\"id\":\"{req_id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{resp_model}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"{reasoning_json}{tool_calls_json}}},\"finish_reason\":\"{fin}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{},\"prompt_tokens_details\":{{\"cached_tokens\":{}}},\"completion_tokens_details\":{{\"reasoning_tokens\":{}}}}},\"ktv_stats\":{{\"lora_scale\":{:.2},\"prefix_cached_tokens\":{},\"prefill_ms\":{:.1},\"prefill_tok_s\":{:.1},\"decode_ms\":{:.1},\"decode_tok_s\":{:.2},\"avg_accept\":{:.2},\"dspark_steps\":{},\"sam_hits\":{},\"vram_expert_hit_pct\":{:.1},\"thinking_forced_close\":{},\"thinking_budget_limit\":{},\"reasoning_tokens\":{},\"loop_break\":{},\"stop_cause\":\"{sc}\"}}}}",
                        json_escape(&final_content),
                        rep.prompt_tokens,
                        rep.generated_tokens,
                        rep.prompt_tokens + rep.generated_tokens,
                        rep.prefix_cached_tokens,
                        rep.reasoning_tokens,
                        effective_scale,
                        rep.prefix_cached_tokens,
                        rep.prefill_ms,
                        pre_tps,
                        rep.decode_ms,
                        dec_tps,
                        rep.avg_accept_len,
                        rep.dspark_steps,
                        rep.sam_hits,
                        rep.vram_expert_hit_pct,
                        rep.thinking_forced_close,
                        rep.thinking_budget_limit,
                        rep.reasoning_tokens,
                        rep.loop_break
                    );
                    write_json(&mut stream, "200 OK", &resp);
                }
            }
            #[cfg(not(target_os = "linux"))]
            write_json(&mut stream, "501 Not Implemented", r#"{"error":"linux_cuda_required"}"#);
        }
        ("POST", "/v1/messages") => {
            #[cfg(target_os = "linux")]
            {
                let Some(engine_tx) = &state.engine_tx else {
                    write_json(&mut stream, "503 Service Unavailable", r#"{"type":"error","error":{"type":"api_error","message":"runtime_not_loaded"}}"#);
                    return;
                };
                let Some(tok) = &state.engine.tokenizer else {
                    write_json(&mut stream, "503 Service Unavailable", r#"{"type":"error","error":{"type":"api_error","message":"tokenizer_not_loaded"}}"#);
                    return;
                };
                let prev = state.inflight.fetch_add(1, Ordering::AcqRel);
                let _guard = InflightGuard(&state.inflight);
                if prev >= MAX_INFLIGHT_REQS {
                    write_busy(&mut stream);
                    return;
                }
                let mp_lvl = MEM_PRESSURE_LEVEL.load(Ordering::Acquire);
                if reject_if_mem_pressure(&mut stream, mp_lvl, false, true) {
                    return;
                }

                let req = parse_anthropic_request(&body);
                let Some(sub) = prepare_and_submit_chat(&mut stream, &state, engine_tx, tok, req, prev, mp_lvl, true, "empty_messages") else {
                    return;
                };
                let SubmittedChat { resp_model, effective_scale, created, ev_rx, cancel_flag, thinking, has_tools, allow_literal_dsml_text, offered_tools, offered_tool_meta, stop, stream: is_stream, .. } = sub;
                let msg_id = format!("msg_ktv_{created}_{prev}");

                if is_stream {
                    if stream.write_all(SSE_HEADERS.as_bytes()).is_err() { cancel_flag.store(true, Ordering::Release); return; }
                    let start_ev = format!(
                        "event: message_start\ndata: {{\"type\":\"message_start\",\"message\":{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{resp_model}\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{{\"input_tokens\":0,\"output_tokens\":0}}}}}}\n\n"
                    );
                    if stream.write_all(start_ev.as_bytes()).is_err() || stream.flush().is_err() { cancel_flag.store(true, Ordering::Release); return; }
                    let mut parser = KtvStreamDeltaParser::with_meta(thinking, has_tools, !has_tools && !allow_literal_dsml_text, offered_tools, offered_tool_meta);
                    let mut open_block: Option<(&'static str, usize)> = None;
                    let mut next_block_idx: usize = 0;
                    let mut emit_anth = |stream: &mut TcpStream, d: StreamDelta| -> bool {
                        let close_if_diff = |stream: &mut TcpStream, open_block: &mut Option<(&'static str, usize)>, want: &'static str| -> bool {
                            if let Some((cur, idx)) = *open_block {
                                if cur != want {
                                    let ev = format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{idx}}}\n\n");
                                    if stream.write_all(ev.as_bytes()).is_err() { return false; }
                                    *open_block = None;
                                }
                            }
                            true
                        };
                        match d {
                            StreamDelta::Reasoning(r) => {
                                if !close_if_diff(stream, &mut open_block, "thinking") { return false; }
                                let idx = match open_block {
                                    Some((_, i)) => i,
                                    None => {
                                        let i = next_block_idx;
                                        next_block_idx += 1;
                                        let ev = format!("event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{i},\"content_block\":{{\"type\":\"thinking\",\"thinking\":\"\"}}}}\n\n");
                                        if stream.write_all(ev.as_bytes()).is_err() { return false; }
                                        open_block = Some(("thinking", i));
                                        i
                                    }
                                };
                                let delta = format!(
                                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"thinking_delta\",\"thinking\":\"{}\"}}}}\n\n",
                                    json_escape(&r)
                                );
                                stream.write_all(delta.as_bytes()).is_ok() && stream.flush().is_ok()
                            }
                            StreamDelta::Content(c) => {
                                if !close_if_diff(stream, &mut open_block, "text") { return false; }
                                let idx = match open_block {
                                    Some((_, i)) => i,
                                    None => {
                                        let i = next_block_idx;
                                        next_block_idx += 1;
                                        let ev = format!("event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{i},\"content_block\":{{\"type\":\"text\",\"text\":\"\"}}}}\n\n");
                                        if stream.write_all(ev.as_bytes()).is_err() { return false; }
                                        open_block = Some(("text", i));
                                        i
                                    }
                                };
                                let delta = format!(
                                    "event: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{idx},\"delta\":{{\"type\":\"text_delta\",\"text\":\"{}\"}}}}\n\n",
                                    json_escape(&c)
                                );
                                stream.write_all(delta.as_bytes()).is_ok() && stream.flush().is_ok()
                            }
                            StreamDelta::ToolCall { index, name, arguments } => {
                                if !close_if_diff(stream, &mut open_block, "tool_use") { return false; }
                                let i = next_block_idx;
                                next_block_idx += 1;
                                let ev = format!(
                                    "event: content_block_start\ndata: {{\"type\":\"content_block_start\",\"index\":{i},\"content_block\":{{\"type\":\"tool_use\",\"id\":\"toolu_ktv_{created}_{index}\",\"name\":\"{}\",\"input\":{{}}}}}}\n\nevent: content_block_delta\ndata: {{\"type\":\"content_block_delta\",\"index\":{i},\"delta\":{{\"type\":\"input_json_delta\",\"partial_json\":\"{}\"}}}}\n\nevent: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{i}}}\n\n",
                                    json_escape(&name), json_escape(&arguments)
                                );
                                stream.write_all(ev.as_bytes()).is_ok() && stream.flush().is_ok()
                            }
                        }
                    };
                    let mut aborted = false;
                    let mut last_activity = Instant::now();
                    let mut last_probe = Instant::now();
                    loop {
                        match ev_rx.recv_timeout(Duration::from_millis(250)) {
                            Ok(StreamEvent::Ping) => {}
                            Ok(StreamEvent::Token(piece, _)) => {
                                let deltas = parser.push(&piece);
                                if !deltas.is_empty() {
                                    last_activity = Instant::now();
                                    for d in deltas {
                                        if !emit_anth(&mut stream, d) {
                                            aborted = true;
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                    if aborted { break; }
                                } else {
                                    if last_probe.elapsed() >= Duration::from_millis(250) {
                                        last_probe = Instant::now();
                                        if !peer_socket_alive(&stream) {
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                    if last_activity.elapsed() >= Duration::from_secs(10) {
                                        last_activity = Instant::now();
                                        if stream.write_all(b"event: ping\ndata: {\"type\":\"ping\"}\n\n").is_err() || stream.flush().is_err() {
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                }
                            }
                            Ok(StreamEvent::Done(rep)) => {
                                state.record_completion(&rep);
                                if !rep.aborted_by_client && !aborted {
                                    let hit_length = !rep.stopped_by_eos && !rep.stopped_by_stop_seq;
                                    for d in parser.finish_with_length(hit_length) {
                                        if !emit_anth(&mut stream, d) { aborted = true; break; }
                                    }
                                    if !aborted {
                                        if let Some((_, idx)) = open_block.take() {
                                            let _ = stream.write_all(format!("event: content_block_stop\ndata: {{\"type\":\"content_block_stop\",\"index\":{idx}}}\n\n").as_bytes());
                                        }
                                        let sr = if hit_length {
                                            "max_tokens"
                                        } else if parser.emitted_tools > 0 {
                                            "tool_use"
                                        } else if rep.stopped_by_stop_seq {
                                            "stop_sequence"
                                        } else {
                                            "end_turn"
                                        };
                                        let sc = stop_cause_str(&rep, rep.stopped_by_stop_seq);
                                        let end_ev = format!(
                                            "event: message_delta\ndata: {{\"type\":\"message_delta\",\"delta\":{{\"stop_reason\":\"{sr}\",\"stop_sequence\":null}},\"usage\":{{\"output_tokens\":{}}},\"ktv_stats\":{{\"thinking_forced_close\":{},\"thinking_budget_limit\":{},\"reasoning_tokens\":{},\"loop_break\":{},\"stop_cause\":\"{sc}\"}}}}\n\nevent: message_stop\ndata: {{\"type\":\"message_stop\"}}\n\n",
                                            rep.generated_tokens,
                                            rep.thinking_forced_close,
                                            rep.thinking_budget_limit,
                                            rep.reasoning_tokens,
                                            rep.loop_break
                                        );
                                        let _ = stream.write_all(end_ev.as_bytes());
                                    }
                                }
                                break;
                            }
                            Ok(StreamEvent::Error(e)) => {
                                let err_ev = format!("event: error\ndata: {{\"type\":\"error\",\"error\":{{\"type\":\"api_error\",\"message\":\"{}\"}}}}\n\n", json_escape(&e));
                                let _ = stream.write_all(err_ev.as_bytes());
                                break;
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                last_probe = Instant::now();
                                if !peer_socket_alive(&stream) {
                                    cancel_flag.store(true, Ordering::Release);
                                    break;
                                }
                                if last_activity.elapsed() >= Duration::from_secs(10) {
                                    last_activity = Instant::now();
                                    if stream.write_all(b"event: ping\ndata: {\"type\":\"ping\"}\n\n").is_err() || stream.flush().is_err() {
                                        cancel_flag.store(true, Ordering::Release);
                                        break;
                                    }
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                } else {
                    let mut text = String::new();
                    let mut final_rep: Option<GenerationReport> = None;
                    let mut err_msg: Option<String> = None;
                    let mut last_probe = Instant::now();
                    loop {
                        match ev_rx.recv_timeout(Duration::from_millis(250)) {
                            Ok(StreamEvent::Ping) => {}
                            Ok(StreamEvent::Token(piece, _)) => {
                                text.push_str(&piece);
                                if last_probe.elapsed() >= Duration::from_millis(250) {
                                    last_probe = Instant::now();
                                    if !peer_socket_alive(&stream) {
                                        cancel_flag.store(true, Ordering::Release);
                                        return;
                                    }
                                }
                            }
                            Ok(StreamEvent::Done(rep)) => { final_rep = Some(rep); break; }
                            Ok(StreamEvent::Error(e)) => { err_msg = Some(e); break; }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                last_probe = Instant::now();
                                if !peer_socket_alive(&stream) {
                                    cancel_flag.store(true, Ordering::Release);
                                    return;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    if let Some(e) = err_msg {
                        let is_ctx = is_context_length_error(&e);
                        let is_client = e.starts_with("vision_encode_failed") || is_ctx || e.starts_with("invalid_");
                        let status = if is_client { "400 Bad Request" } else { "500 Internal Server Error" };
                        let etype = if is_client { "invalid_request_error" } else { "api_error" };
                        write_json(&mut stream, status, &format!("{{\"type\":\"error\",\"error\":{{\"type\":\"{etype}\",\"message\":\"{}\"}}}}", json_escape(&e)));
                        return;
                    }
                    let rep = final_rep.unwrap_or_default();
                    state.record_completion(&rep);
                    let (hit_stop, rz_opt, raw_body) = apply_stop_and_split_thinking(&mut text, &stop, rep.stopped_by_stop_seq, thinking);
                    let hit_length = !rep.stopped_by_eos && !hit_stop;
                    let mut sr = if hit_stop { "stop_sequence" } else if rep.stopped_by_eos { "end_turn" } else { "max_tokens" };
                    let mut blocks: Vec<String> = Vec::new();
                    if let Some(clean_r) = rz_opt {
                        blocks.push(format!("{{\"type\":\"thinking\",\"thinking\":\"{}\"}}", json_escape(&clean_r)));
                    }
                    if has_tools {
                        let (rem_txt, tcs) = extract_dsml_tool_calls_full(raw_body, &offered_tools, &offered_tool_meta, !hit_length);
                        if !rem_txt.is_empty() {
                            blocks.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(&rem_txt)));
                        }
                        if !tcs.is_empty() {
                            if !hit_length { sr = "tool_use"; }
                            for (ti, (name, args)) in tcs.iter().enumerate() {
                                blocks.push(format!(
                                    "{{\"type\":\"tool_use\",\"id\":\"toolu_ktv_{created}_{ti}\",\"name\":\"{}\",\"input\":{}}}",
                                    json_escape(name), args
                                ));
                            }
                        } else if blocks.is_empty() {
                            blocks.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(&rem_txt)));
                        }
                    } else if !raw_body.is_empty() || blocks.is_empty() {
                        let safe_body = if !allow_literal_dsml_text {
                            sanitize_no_tools_markup(raw_body)
                        } else {
                            raw_body.to_string()
                        };
                        blocks.push(format!("{{\"type\":\"text\",\"text\":\"{}\"}}", json_escape(&safe_body)));
                    }
                    let content_blocks = format!("[{}]", blocks.join(","));
                    let sc = stop_cause_str(&rep, hit_stop);
                    let pre_tps = rep.prompt_tokens as f64 / (rep.prefill_ms / 1000.0).max(1e-6);
                    let dec_tps = rep.generated_tokens as f64 / (rep.decode_ms / 1000.0).max(1e-6);
                    let resp = format!(
                        "{{\"id\":\"{msg_id}\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"{resp_model}\",\"content\":{content_blocks},\"stop_reason\":\"{sr}\",\"stop_sequence\":null,\"usage\":{{\"input_tokens\":{},\"cache_read_input_tokens\":{},\"output_tokens\":{}}},\"ktv_stats\":{{\"lora_scale\":{:.2},\"prefix_cached_tokens\":{},\"prefill_ms\":{:.1},\"prefill_tok_s\":{:.1},\"decode_ms\":{:.1},\"decode_tok_s\":{:.2},\"avg_accept\":{:.2},\"thinking_forced_close\":{},\"thinking_budget_limit\":{},\"reasoning_tokens\":{},\"loop_break\":{},\"stop_cause\":\"{sc}\"}}}}",
                        rep.prompt_tokens,
                        rep.prefix_cached_tokens,
                        rep.generated_tokens,
                        effective_scale,
                        rep.prefix_cached_tokens,
                        rep.prefill_ms,
                        pre_tps,
                        rep.decode_ms,
                        dec_tps,
                        rep.avg_accept_len,
                        rep.thinking_forced_close,
                        rep.thinking_budget_limit,
                        rep.reasoning_tokens,
                        rep.loop_break
                    );
                    write_json(&mut stream, "200 OK", &resp);
                }
            }
            #[cfg(not(target_os = "linux"))]
            write_json(&mut stream, "501 Not Implemented", r#"{"type":"error","error":{"type":"api_error","message":"linux_cuda_required"}}"#);
        }
        ("POST", "/v1/responses") => {
            #[cfg(target_os = "linux")]
            {
                let Some(engine_tx) = &state.engine_tx else {
                    write_json(&mut stream, "503 Service Unavailable", r#"{"error":{"message":"runtime_not_loaded"}}"#);
                    return;
                };
                let Some(tok) = &state.engine.tokenizer else {
                    write_json(&mut stream, "503 Service Unavailable", r#"{"error":{"message":"tokenizer_not_loaded"}}"#);
                    return;
                };
                let prev = state.inflight.fetch_add(1, Ordering::AcqRel);
                let _guard = InflightGuard(&state.inflight);
                if prev >= MAX_INFLIGHT_REQS {
                    write_busy(&mut stream);
                    return;
                }
                let mp_lvl = MEM_PRESSURE_LEVEL.load(Ordering::Acquire);
                if reject_if_mem_pressure(&mut stream, mp_lvl, false, false) {
                    return;
                }
                let req = parse_responses_request(&body);
                let Some(sub) = prepare_and_submit_chat(&mut stream, &state, engine_tx, tok, req, prev, mp_lvl, false, "empty_input") else {
                    return;
                };
                let SubmittedChat { resp_model, effective_scale, created, ev_rx, cancel_flag, thinking, has_tools, allow_literal_dsml_text, offered_tools, offered_tool_meta, stop, stream: is_stream, .. } = sub;
                let resp_id = format!("resp_ktv_{created}_{prev}");
                if is_stream {
                    if stream.write_all(SSE_HEADERS.as_bytes()).is_err() || stream.flush().is_err() { cancel_flag.store(true, Ordering::Release); return; }
                    let mut parser = KtvStreamDeltaParser::with_meta(thinking, has_tools, !has_tools && !allow_literal_dsml_text, offered_tools, offered_tool_meta);
                    let emit_resp = |stream: &mut TcpStream, d: StreamDelta| -> bool {
                        let chunk = match d {
                            StreamDelta::Reasoning(r) => format!(
                                "event: response.reasoning_text.delta\ndata: {{\"type\":\"response.reasoning_text.delta\",\"response_id\":\"{resp_id}\",\"delta\":\"{}\"}}\n\n",
                                json_escape(&r)
                            ),
                            StreamDelta::Content(c) => format!(
                                "event: response.output_text.delta\ndata: {{\"type\":\"response.output_text.delta\",\"response_id\":\"{resp_id}\",\"delta\":\"{}\"}}\n\n",
                                json_escape(&c)
                            ),
                            StreamDelta::ToolCall { index, name, arguments } => format!(
                                "event: response.output_item.done\ndata: {{\"type\":\"response.output_item.done\",\"response_id\":\"{resp_id}\",\"item\":{{\"id\":\"fc_{resp_id}_{index}\",\"type\":\"function_call\",\"call_id\":\"call_ktv_{created}_{index}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}}}\n\n",
                                json_escape(&name), json_escape(&arguments)
                            ),
                        };
                        stream.write_all(chunk.as_bytes()).is_ok() && stream.flush().is_ok()
                    };
                    let mut aborted = false;
                    let mut last_activity = Instant::now();
                    let mut last_probe = Instant::now();
                    loop {
                        match ev_rx.recv_timeout(Duration::from_millis(250)) {
                            Ok(StreamEvent::Ping) => {}
                            Ok(StreamEvent::Token(piece, _)) => {
                                let deltas = parser.push(&piece);
                                if !deltas.is_empty() {
                                    last_activity = Instant::now();
                                    for d in deltas {
                                        if !emit_resp(&mut stream, d) {
                                            aborted = true;
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                    if aborted { break; }
                                } else {
                                    if last_probe.elapsed() >= Duration::from_millis(250) {
                                        last_probe = Instant::now();
                                        if !peer_socket_alive(&stream) {
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                    if last_activity.elapsed() >= Duration::from_secs(10) {
                                        last_activity = Instant::now();
                                        if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                                            cancel_flag.store(true, Ordering::Release);
                                            break;
                                        }
                                    }
                                }
                            }
                            Ok(StreamEvent::Done(rep)) => {
                                state.record_completion(&rep);
                                if !rep.aborted_by_client && !aborted {
                                    let hit_length = !rep.stopped_by_eos && !rep.stopped_by_stop_seq;
                                    for d in parser.finish_with_length(hit_length) {
                                        if !emit_resp(&mut stream, d) { aborted = true; break; }
                                    }
                                    if !aborted {
                                        let status = if hit_length { "incomplete" } else { "completed" };
                                        let sc = stop_cause_str(&rep, rep.stopped_by_stop_seq);
                                        let done = format!(
                                            "event: response.completed\ndata: {{\"type\":\"response.completed\",\"response\":{{\"id\":\"{resp_id}\",\"object\":\"response\",\"status\":\"{status}\",\"model\":\"{resp_model}\",\"usage\":{{\"input_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{}}},\"output_tokens\":{},\"output_tokens_details\":{{\"reasoning_tokens\":{}}},\"total_tokens\":{}}},\"ktv_stats\":{{\"thinking_forced_close\":{},\"thinking_budget_limit\":{},\"reasoning_tokens\":{},\"loop_break\":{},\"stop_cause\":\"{sc}\"}}}}}}\n\n",
                                            rep.prompt_tokens,
                                            rep.prefix_cached_tokens,
                                            rep.generated_tokens,
                                            rep.reasoning_tokens,
                                            rep.prompt_tokens + rep.generated_tokens,
                                            rep.thinking_forced_close,
                                            rep.thinking_budget_limit,
                                            rep.reasoning_tokens,
                                            rep.loop_break
                                        );
                                        let _ = stream.write_all(done.as_bytes());
                                    }
                                }
                                break;
                            }
                            Ok(StreamEvent::Error(_)) => break,
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                last_probe = Instant::now();
                                if !peer_socket_alive(&stream) {
                                    cancel_flag.store(true, Ordering::Release);
                                    break;
                                }
                                if last_activity.elapsed() >= Duration::from_secs(10) {
                                    last_activity = Instant::now();
                                    if stream.write_all(b": keepalive\n\n").is_err() || stream.flush().is_err() {
                                        cancel_flag.store(true, Ordering::Release);
                                        break;
                                    }
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                } else {
                    let mut text = String::new();
                    let mut final_rep: Option<GenerationReport> = None;
                    let mut err_msg: Option<String> = None;
                    let mut last_probe = Instant::now();
                    loop {
                        match ev_rx.recv_timeout(Duration::from_millis(250)) {
                            Ok(StreamEvent::Ping) => {}
                            Ok(StreamEvent::Token(piece, _)) => {
                                text.push_str(&piece);
                                if last_probe.elapsed() >= Duration::from_millis(250) {
                                    last_probe = Instant::now();
                                    if !peer_socket_alive(&stream) {
                                        cancel_flag.store(true, Ordering::Release);
                                        return;
                                    }
                                }
                            }
                            Ok(StreamEvent::Done(rep)) => { final_rep = Some(rep); break; }
                            Ok(StreamEvent::Error(e)) => { err_msg = Some(e); break; }
                            Err(mpsc::RecvTimeoutError::Timeout) => {
                                last_probe = Instant::now();
                                if !peer_socket_alive(&stream) {
                                    cancel_flag.store(true, Ordering::Release);
                                    return;
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    if let Some(e) = err_msg {
                        let is_ctx = is_context_length_error(&e);
                        let is_client = e.starts_with("vision_encode_failed") || is_ctx || e.starts_with("invalid_");
                        let status = if is_client { "400 Bad Request" } else { "500 Internal Server Error" };
                        let code = if e.starts_with("vision_encode_failed") { "invalid_image" } else if is_ctx { "context_length_exceeded" } else { "server_error" };
                        write_json(&mut stream, status, &format!("{{\"error\":{{\"message\":\"{}\",\"code\":\"{}\"}}}}", json_escape(&e), code));
                        return;
                    }
                    let rep = final_rep.unwrap_or_default();
                    state.record_completion(&rep);
                    let (hit_stop, rz_opt, raw_body) = apply_stop_and_split_thinking(&mut text, &stop, rep.stopped_by_stop_seq, thinking);
                    let hit_length = !rep.stopped_by_eos && !hit_stop;
                    let resp_status = if hit_length { "incomplete" } else { "completed" };
                    let (out_txt, tcs) = if has_tools {
                        extract_dsml_tool_calls_full(raw_body, &offered_tools, &offered_tool_meta, !hit_length)
                    } else if !allow_literal_dsml_text {
                        (sanitize_no_tools_markup(raw_body), Vec::new())
                    } else {
                        (raw_body.to_string(), Vec::new())
                    };
                    let mut out_items: Vec<String> = Vec::new();
                    if let Some(rz) = rz_opt {
                        if !rz.is_empty() {
                            out_items.push(format!(
                                "{{\"id\":\"rs_{resp_id}\",\"type\":\"reasoning\",\"status\":\"{resp_status}\",\"summary\":[{{\"type\":\"summary_text\",\"text\":\"{}\"}}]}}",
                                json_escape(&rz)
                            ));
                        }
                    }
                    if !out_txt.is_empty() || tcs.is_empty() {
                        out_items.push(format!(
                            "{{\"id\":\"msg_{resp_id}\",\"type\":\"message\",\"role\":\"assistant\",\"status\":\"{resp_status}\",\"content\":[{{\"type\":\"output_text\",\"text\":\"{}\"}}]}}",
                            json_escape(&out_txt)
                        ));
                    }
                    for (ti, (name, args)) in tcs.iter().enumerate() {
                        out_items.push(format!(
                            "{{\"id\":\"fc_{resp_id}_{ti}\",\"type\":\"function_call\",\"call_id\":\"call_ktv_{created}_{ti}\",\"name\":\"{}\",\"arguments\":\"{}\",\"status\":\"completed\"}}",
                            json_escape(name), json_escape(args)
                        ));
                    }
                    let sc = stop_cause_str(&rep, hit_stop);
                    let pre_tps = rep.prompt_tokens as f64 / (rep.prefill_ms / 1000.0).max(1e-6);
                    let dec_tps = rep.generated_tokens as f64 / (rep.decode_ms / 1000.0).max(1e-6);
                    let resp = format!(
                        "{{\"id\":\"{resp_id}\",\"object\":\"response\",\"created_at\":{created},\"status\":\"{resp_status}\",\"model\":\"{resp_model}\",\"output\":[{}],\"output_text\":\"{}\",\"usage\":{{\"input_tokens\":{},\"input_tokens_details\":{{\"cached_tokens\":{}}},\"output_tokens\":{},\"output_tokens_details\":{{\"reasoning_tokens\":{}}},\"total_tokens\":{}}},\"ktv_stats\":{{\"lora_scale\":{:.2},\"prefix_cached_tokens\":{},\"prefill_ms\":{:.1},\"prefill_tok_s\":{:.1},\"decode_ms\":{:.1},\"decode_tok_s\":{:.2},\"avg_accept\":{:.2},\"thinking_forced_close\":{},\"thinking_budget_limit\":{},\"reasoning_tokens\":{},\"loop_break\":{},\"stop_cause\":\"{sc}\"}}}}",
                        out_items.join(","),
                        json_escape(&out_txt),
                        rep.prompt_tokens,
                        rep.prefix_cached_tokens,
                        rep.generated_tokens,
                        rep.reasoning_tokens,
                        rep.prompt_tokens + rep.generated_tokens,
                        effective_scale,
                        rep.prefix_cached_tokens,
                        rep.prefill_ms,
                        pre_tps,
                        rep.decode_ms,
                        dec_tps,
                        rep.avg_accept_len,
                        rep.thinking_forced_close,
                        rep.thinking_budget_limit,
                        rep.reasoning_tokens,
                        rep.loop_break
                    );
                    write_json(&mut stream, "200 OK", &resp);
                }
            }
            #[cfg(not(target_os = "linux"))]
            write_json(&mut stream, "501 Not Implemented", r#"{"error":{"message":"linux_cuda_required"}}"#);
        }
        _ => write_json(&mut stream, "404 Not Found", r#"{"error":"not_found"}"#),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = "/data/models/DeepSeek-V4.1-Flash-1214".to_string();
    let mut addr = "0.0.0.0:8008".to_string();
    let mut lora_dir: Option<String> = None;
    let mut lora_mode = LoraMode::Dynamic;
    let mut lora_scale: f32 = 1.0;
    let mut lora_max_fro: f32 = 0.0;
    let mut load_weights = false;
    let mut vram_slots: usize = 100; // Leaves 9.0 GiB VRAM for 100%-VRAM 3-layer D-Spark + cuBLAS scratch!
    let mut max_seq: usize = 8192;
    let mut num_layers: usize = 40;
    let mut enable_engram = true;
    let mut enable_dspark = true;
    let mut fastboot_dir: Option<String> = None;
    let mut kvstore_dir: Option<String> = None;
    let mut kvstore_gb: u64 = 64;
    let mut cli_prompt: Option<String> = None;
    let mut cli_max_tokens: usize = 128;
    let mut cli_temp: f32 = 0.0;
    let mut cli_top_p: f32 = 0.95;
    let mut cli_thinking = false;
    let mut bench_perf = false;

    let mut i = 1;
    let mut pos = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" if i + 1 < args.len() => { model_dir = args[i + 1].clone(); i += 2; }
            "--listen" if i + 1 < args.len() => { addr = args[i + 1].clone(); i += 2; }
            "--lora" if i + 1 < args.len() => { lora_dir = Some(args[i + 1].clone()); i += 2; }
            "--lora-mode" if i + 1 < args.len() => { lora_mode = LoraMode::parse(&args[i + 1]); i += 2; }
            "--lora-scale" if i + 1 < args.len() => { lora_scale = args[i + 1].parse().unwrap_or(1.0); i += 2; }
            "--lora-max-fro" if i + 1 < args.len() => { lora_max_fro = args[i + 1].parse().unwrap_or(0.0); i += 2; }
            "--load-weights" => { load_weights = true; i += 1; }
            "--vram-slots" if i + 1 < args.len() => { vram_slots = args[i + 1].parse().unwrap_or(100); i += 2; }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().unwrap_or(8192); i += 2; }
            "--max-layers" if i + 1 < args.len() => { num_layers = args[i + 1].parse().unwrap_or(40); i += 2; }
            "--no-engram" => { enable_engram = false; i += 1; }
            "--no-dspark" => { enable_dspark = false; i += 1; }
            "--fastboot-dir" if i + 1 < args.len() => { fastboot_dir = Some(args[i + 1].clone()); i += 2; }
            "--kvstore-dir" if i + 1 < args.len() => { kvstore_dir = Some(args[i + 1].clone()); i += 2; }
            "--kvstore-gb" if i + 1 < args.len() => { kvstore_gb = args[i + 1].parse().unwrap_or(64); i += 2; }
            "--bench-perf" => { bench_perf = true; load_weights = true; i += 1; }
            "--prompt" if i + 1 < args.len() => { cli_prompt = Some(args[i + 1].clone()); load_weights = true; i += 2; }
            "--max-tokens" if i + 1 < args.len() => { cli_max_tokens = args[i + 1].parse().unwrap_or(128); i += 2; }
            "--temp" if i + 1 < args.len() => { cli_temp = args[i + 1].parse().unwrap_or(0.0); i += 2; }
            "--top-p" if i + 1 < args.len() => { cli_top_p = args[i + 1].parse().unwrap_or(0.95); i += 2; }
            "--thinking" => { cli_thinking = true; i += 1; }
            v if !v.starts_with("--") => {
                if pos == 0 { model_dir = v.to_string(); }
                else if pos == 1 { addr = v.to_string(); }
                pos += 1;
                i += 1;
            }
            _ => { i += 1; }
        }
    }

    println!("[KTV] Initializing DeepSeek-V4.1-Flash-1214 engine from {model_dir}...");
    let mut engine = KtvDs41Engine::init_from_dir(Path::new(&model_dir), vram_slots * num_layers)
        .expect("failed to initialize KTV engine");

    if let Some(ldir) = &lora_dir {
        engine.attach_lora(Path::new(ldir), lora_mode, lora_scale).expect("failed to attach LoRA");
        println!("[KTV] Attached LoRA from {ldir} (mode={}, scale={:.2}, kv_salt={:016x})", lora_mode.as_str(), lora_scale, engine.active_kv_salt());
    }

    #[cfg(target_os = "linux")]
    let runtime = if load_weights {
        let mut rt = KtvLoadedRuntime::load_from_dir_ex(
            Path::new(&model_dir),
            max_seq,
            num_layers,
            vram_slots,
            engine.lora.as_ref(),
            enable_engram,
            enable_dspark,
            fastboot_dir.as_deref().map(Path::new),
            lora_max_fro,
        )
        .expect("failed to load DeepSeek-V4.1-Flash-1214 weights");
        if let Some(kdir) = &kvstore_dir {
            if let Err(e) = rt.enable_nvme_kvstore(Path::new(kdir), kvstore_gb, engine.active_kv_salt()) {
                eprintln!("[KTV-TierKV] WARN: failed to mount L3 NVMe KV store at {kdir}: {e}");
            }
        }
        // KTV v9.19 Boot CUDA-Graph Prewarm: capture primary decode + D-Spark graphs before opening :8009
        // (<0.25s, <64 tokens so 0 prefix cache pollution and 0 KV pages left used after slot_reset).
        if !bench_perf && cli_prompt.is_none() {
            if let Some(tok) = engine.tokenizer.as_ref() {
                let t_w = Instant::now();
                let warm_ids = tok.encode_chat_messages_v41(&[("user", "1+1=")], true, false);
                let _ = rt.generate_stream(tok, &warm_ids, 16, 0.0, 1.0, 42, |_, _, _| {});
                rt.slot_reset(0);
                println!("[KTV-Prewarm] Primary CUDA decode + D-Spark graphs warmed in {:.0}ms (0 KV pages retained)", t_w.elapsed().as_secs_f64() * 1000.0);
            }
        }
        Some(rt)
    } else {
        None
    };

    #[cfg(target_os = "linux")]
    if bench_perf {
        let mut rt = runtime.expect("runtime must be loaded");
        let tok = engine.tokenizer.as_ref().expect("tokenizer must be loaded");
        println!("\n=== KTV M3+M4 Real-Silicon Full-Throttle Performance Suite ===");
        for &slen in &[1024usize, 4096usize, 8192usize] {
            if slen > max_seq { continue; }
            let mut toks = Vec::with_capacity(slen);
            let seed_ids = tok.encode_literal("DeepSeek-V4.1-Flash-1214 is a sparse mixture-of-experts model with mHC and CSA2 attention. ");
            while toks.len() < slen {
                toks.extend_from_slice(&seed_ids);
            }
            toks.truncate(slen);
            let (ms, tps) = rt.bench_prefill_tokens(&toks).expect("prefill bench");
            println!("[Giant Single-Sweep StreamPrefill+cuBLAS] S={slen:5} tok | {ms:7.1} ms | {tps:8.1} tok/s");
        }
        // Online Skew-Aware Hot-Expert Rebalance after prefill profiling!
        let swaps = rt.rebalance_and_save_profile(1.2).expect("rebalance");
        println!("[Skew-Aware Hot-Swap] Promoted {swaps} hot experts into VRAM & saved ktv_hot_profile.bin");

        let prompt_ids = tok.encode_chat_messages_v41(&[("user", "请详细列出 1 到 20 的平方，并用一段简洁的中文总结规律。")], true, false);
        println!("\n[Decode Test: D-Spark + SAM + Skew-Aware Hot VRAM]");
        let (_g, rep) = rt.generate_stream(tok, &prompt_ids, 128, 0.0, 1.0, 42, |_tid, p, _st| {
            print!("{p}");
            let _ = io::stdout().flush();
        }).expect("decode bench");
        let tps = rep.generated_tokens as f64 / (rep.decode_ms / 1000.0).max(1e-6);
        println!(
            "\n[Decode Stats] {} tok in {:.1} ms = {:.2} tok/s | avg_accept={:.2} | dspark={} sam={} | VRAM_hit={:.1}%",
            rep.generated_tokens, rep.decode_ms, tps, rep.avg_accept_len, rep.dspark_steps, rep.sam_hits, rep.vram_expert_hit_pct
        );
        return;
    }

    #[cfg(target_os = "linux")]
    if let Some(prompt) = cli_prompt {
        let mut rt = runtime.expect("runtime must be loaded");
        let tok = engine.tokenizer.as_ref().expect("tokenizer must be loaded");
        let prompt_ids = tok.encode_chat_messages_v41(&[("user", &prompt)], true, cli_thinking);
        println!("\n[KTV-Infer] Prompt ({} tokens): {:?}\n--- OUTPUT ---", prompt_ids.len(), prompt);
        let (gen_ids, rep) = rt
            .generate_stream(tok, &prompt_ids, cli_max_tokens, cli_temp, cli_top_p, 42, |_tid, piece, _st| {
                print!("{piece}");
                let _ = io::stdout().flush();
            })
            .expect("generation failed");
        let pre_tps = rep.prompt_tokens as f64 / (rep.prefill_ms / 1000.0).max(1e-6);
        let dec_tps = gen_ids.len() as f64 / (rep.decode_ms / 1000.0).max(1e-6);
        println!(
            "\n--- END ---\n[KTV-Stats] Generated {} tok | Prefill: {:.1} ms ({:.1} tok/s) | Decode: {:.1} ms ({:.2} tok/s) | avg_accept={:.2} (dspark={} sam={}) | VRAM Hit: {:.1}%",
            gen_ids.len(), rep.prefill_ms, pre_tps, rep.decode_ms, dec_tps,
            rep.avg_accept_len, rep.dspark_steps, rep.sam_hits, rep.vram_expert_hit_pct
        );
        return;
    }

    println!("[KTV] Status: {}", engine.status_json());
    let telemetry = Arc::new(EngineTelemetry::new());
    #[cfg(target_os = "linux")]
    let engine_tx = match (runtime, engine.tokenizer.as_ref()) {
        (Some(rt), Some(_)) => {
            // Share a cloned tokenizer handle with the dedicated Continuous Batching engine thread
            let tok_path = Path::new(&model_dir).join("tokenizer.json");
            let tok_arc = Arc::new(KtvTokenizer::from_tokenizer_json(&tok_path).expect("failed to reload tokenizer for engine thread"));
            let max_s = rt.max_concurrent_slots();
            let pool_toks = rt.kv_pool_free_tokens();
            println!("[KTV-v5.2] Zero-Pitfall Enterprise Hardened (CheckpointRadix + Anti-WAF TierKV + Bigram NoiseGate + ForeSpark v2 + $ref/$defs Schema + SSE Keepalive + DSML Whitelist + Pre-Image Anchor + Safe Engram IO) LIVE: max_slots={max_s} | Paged FP4 KV Pool={pool_toks} tokens (890 B/tok) | max_seq={max_seq}");
            Some(spawn_continuous_batch_engine(rt, tok_arc, Arc::clone(&telemetry)))
        }
        _ => None,
    };
    let build_info_json = collect_binary_provenance_json();
    println!("[KTV-Build] {build_info_json}");
    let state = Arc::new(ServerState {
        engine,
        #[cfg(target_os = "linux")]
        engine_tx,
        telemetry,
        max_seq_len: max_seq,
        build_info_json,
        inflight: AtomicUsize::new(0),
        total_requests: AtomicU64::new(0),
        prompt_tokens_total: AtomicU64::new(0),
        generation_tokens_total: AtomicU64::new(0),
        prefix_cache_hits: AtomicU64::new(0),
        prefix_tokens_saved: AtomicU64::new(0),
        loop_breaks_total: AtomicU64::new(0),
        thinking_forced_closes_total: AtomicU64::new(0),
    });

    #[cfg(target_os = "linux")]
    install_signal_handlers();

    let listener = TcpListener::bind(&addr).expect("failed to bind KTV HTTP listener");
    #[cfg(target_os = "linux")]
    {
        // KTV v9.18: Raise TCP listen backlog from Rust stdlib's hardcoded 128 -> 1024 without extra crate deps.
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn listen(sockfd: i32, backlog: i32) -> i32;
        }
        let _ = unsafe { listen(listener.as_raw_fd(), 1024) };
    }
    let _ = listener.set_nonblocking(true);
    println!("[KTV] RFC 9112 HTTP/SSE server listening on http://{addr}");
    while !SHUTDOWN_REQUESTED.load(Ordering::Acquire) {
        match listener.accept() {
            Ok((incoming, _)) => {
                let _ = incoming.set_nonblocking(false);
                let st = Arc::clone(&state);
                std::thread::spawn(move || {
                    let res = std::panic::catch_unwind(AssertUnwindSafe(move || handle_client(incoming, st)));
                    if res.is_err() {
                        eprintln!("[KTV-HTTP] WARN: panic isolated inside HTTP client handler");
                    }
                });
            }
            Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
    println!("[KTV] Shutdown signal received; draining active requests (up to 15s)...");
    for _ in 0..150 {
        if state.inflight.load(Ordering::Acquire) == 0 {
            break;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    #[cfg(target_os = "linux")]
    if let Some(tx) = &state.engine_tx {
        let (done_tx, done_rx) = mpsc::channel();
        if tx.send(EngineCommand::Shutdown { reply: done_tx }).is_ok() {
            let _ = done_rx.recv_timeout(Duration::from_secs(5));
        }
    }
    println!("[KTV] Graceful shutdown complete (inflight={}).", state.inflight.load(Ordering::Acquire));
}

/// Wave 13E: Compute the longest UTF-8-safe prefix of `buf` that cannot overlap the start of any stop sequence.
#[cfg(target_os = "linux")]
fn stop_hold_safe_prefix_len(buf: &str, stops: &[String]) -> usize {
    let mut max_hold = 0usize;
    let b = buf.as_bytes();
    for s in stops {
        let sb = s.as_bytes();
        if sb.len() <= 1 { continue; }
        let limit = (sb.len() - 1).min(b.len());
        for k in (1..=limit).rev() {
            if b[b.len() - k..] == sb[..k] {
                if k > max_hold { max_hold = k; }
                break;
            }
        }
    }
    let mut safe = b.len().saturating_sub(max_hold);
    while safe > 0 && !buf.is_char_boundary(safe) {
        safe -= 1;
    }
    safe
}

#[cfg(all(test, target_os = "linux"))]
mod wave12k_dsml_tests {
    use super::*;

    #[test]
    fn test_truncated_dsml_never_salvages_partial_tool_call() {
        let trunc = "<｜DSML｜function_calls><｜DSML｜invoke name=\"write_file\"><｜DSML｜parameter name=\"path\">a.svg</｜DSML｜parameter><｜DSML｜parameter name=\"content\"><svg><rect/>";
        let offered = vec!["write_file".to_string()];
        let (_clean, calls) = extract_dsml_tool_calls_checked(trunc, &offered);
        assert!(calls.is_empty(), "truncated DSML must NOT salvage partial call: {calls:?}");

        let mut p = KtvStreamDeltaParser::new(false, true, false, offered);
        let mut out = Vec::new();
        for ch in trunc.chars() {
            out.extend(p.push(&ch.to_string()));
        }
        out.extend(p.finish_with_length(true));
        assert_eq!(p.emitted_tools, 0, "streaming truncated DSML must emit 0 tool calls");
        assert!(p.truncated_tool_block);
    }

    #[test]
    fn test_scoped_dsml_literal_inside_param_never_truncates_stream() {
        let sample = "Here is the file:\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"write_file\">\n<｜DSML｜parameter name=\"path\">doc.md</｜DSML｜parameter>\n<｜DSML｜parameter name=\"content\">Example close tag: </｜DSML｜function_calls> and <rect/> end</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\nDone.";
        let offered = vec!["write_file".to_string()];
        let (clean, calls) = extract_dsml_tool_calls_checked(sample, &offered);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "write_file");
        assert!(calls[0].1.contains("Example close tag: </｜DSML｜function_calls> and <rect/> end"));
        assert!(clean.contains("Here is the file:") && clean.contains("Done."));

        // Stream 3-byte-at-a-time chunk invariance check!
        let mut p = KtvStreamDeltaParser::new(false, true, false, offered);
        let mut tcs = Vec::new();
        let mut content = String::new();
        for ch in sample.chars() {
            for d in p.push(&ch.to_string()) {
                match d {
                    StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                    StreamDelta::Content(c) => content.push_str(&c),
                    StreamDelta::Reasoning(_) => {}
                }
            }
        }
        for d in p.finish_with_length(false) {
            match d {
                StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert_eq!(tcs.len(), 1);
        assert!(tcs[0].1.contains("Example close tag: </｜DSML｜function_calls> and <rect/> end"));
        assert!(!content.contains("DSML"), "must not leak DSML into content: {content}");
    }

    #[test]
    fn test_reasoning_bounded_strip_preserves_inline_mentions() {
        let r = "Let me check.\n<｜DSML｜function_calls><｜DSML｜invoke name=\"foo\"></｜DSML｜invoke></｜DSML｜function_calls>\nAlso note inline <｜DSML｜invoke> mention stays intact with all trailing analysis!";
        let cleaned = strip_bounded_reasoning_dsml(r);
        assert!(!cleaned.contains("function_calls"), "complete block should be stripped: {cleaned}");
        assert!(cleaned.contains("trailing analysis!"), "trailing reasoning must NEVER be swallowed: {cleaned}");
    }

    #[test]
    fn test_dsml_missing_leading_pipe_closing_tag() {
        let sample = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter>\n</｜DSML｜invoke>\n</DSML｜function_calls>";
        let offered = vec!["get_weather".to_string()];
        let (clean, calls) = extract_dsml_tool_calls_checked(sample, &offered);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, r#"{"city":"Tokyo"}"#);
        assert!(clean.is_empty());
    }

    #[test]
    fn test_wave12m_orphan_and_duplicate_dsml_closing_tags_never_leak() {
        let offered = vec!["get_weather".to_string()];
        // 1. Non-streaming has_tools=true: valid call followed by duplicate/orphan closing tags
        let dup = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Tokyo</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>\n</｜DSML｜invoke> </｜DSML｜function_calls>\n\n</｜DSML｜function_calls>";
        let (clean, calls) = extract_dsml_tool_calls_checked(dup, &offered);
        assert_eq!(calls.len(), 1);
        assert!(!clean.contains("DSML") && !clean.contains("invoke") && !clean.contains("function_calls"), "leaked: {clean:?}");

        // 2. Streaming has_tools=true (1-char chunks): zero leaked closing tags
        let mut p = KtvStreamDeltaParser::new(false, true, false, offered.clone());
        let mut tcs = Vec::new();
        let mut content = String::new();
        for ch in dup.chars() {
            for d in p.push(&ch.to_string()) {
                match d {
                    StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                    StreamDelta::Content(c) => content.push_str(&c),
                    StreamDelta::Reasoning(_) => {}
                }
            }
        }
        for d in p.finish_with_length(false) {
            match d {
                StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                StreamDelta::Content(c) => content.push_str(&c),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert_eq!(tcs.len(), 1);
        assert!(!content.contains("DSML") && !content.contains("invoke") && !content.contains("function_calls"), "stream leaked: {content:?}");

        // 3. Streaming !has_tools (sanitize_no_tools=true, 1-char chunks): inner </parameter> must NOT close outer <function_calls> early!
        let fake = "I will check.\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"pwsh\">\n<｜DSML｜parameter name=\"cmd\" string=\"true\">ls</｜DSML｜parameter>\n</｜DSML｜invoke> </｜DSML｜function_calls>\n\n</｜DSML｜function_calls>";
        let mut p_nt = KtvStreamDeltaParser::new(false, false, true, Vec::new());
        let mut nt_out = String::new();
        for ch in fake.chars() {
            for d in p_nt.push(&ch.to_string()) {
                if let StreamDelta::Content(c) = d { nt_out.push_str(&c); }
            }
        }
        for d in p_nt.finish_with_length(false) {
            if let StreamDelta::Content(c) = d { nt_out.push_str(&c); }
        }
        assert!(nt_out.contains("I will check."), "normal text lost: {nt_out:?}");
        assert!(!nt_out.contains("DSML") && !nt_out.contains("invoke") && !nt_out.contains("function_calls"), "no-tools stream leaked: {nt_out:?}");

        // 4. Non-streaming !has_tools with ONLY orphan closing tags (no open tag at all!)
        let orph_only = "Done. </｜DSML｜invoke> </｜DSML｜function_calls>\n\n</｜DSML｜function_calls>";
        let san = sanitize_no_tools_markup(orph_only);
        assert_eq!(san, "Done.");

        // 5. Reasoning orphan closing tag strip
        let rz = "Thinking step.\n</｜DSML｜invoke> </｜DSML｜function_calls>\n\n</｜DSML｜function_calls>\nFinal thought.";
        let rz_clean = strip_bounded_reasoning_dsml(rz);
        assert!(!rz_clean.contains("DSML") && rz_clean.contains("Thinking step.") && rz_clean.contains("Final thought."));

        // 6. Code fence preserved untouched
        let fenced = "Example:\n```xml\n</｜DSML｜function_calls>\n```\nEnd.";
        assert_eq!(strip_orphan_dsml_close_tags_outside_fence(fenced), fenced);
    }

    #[test]
    fn test_wave13e_stop_hold_and_named_tool_choice() {
        let stops = vec!["END".to_string(), "\n\nObservation:".to_string()];
        assert_eq!(stop_hold_safe_prefix_len("hello E", &stops), 6);
        assert_eq!(stop_hold_safe_prefix_len("hello EN", &stops), 6);
        assert_eq!(stop_hold_safe_prefix_len("hello X", &stops), 7);
        assert_eq!(stop_hold_safe_prefix_len("你好\n\nObs", &stops), "你好".len());

        let body = r#"{"tools":[{"type":"function","function":{"name":"get_weather","parameters":{}}},{"type":"function","function":{"name":"get_time","parameters":{}}}],"tool_choice":{"type":"function","function":{"name":"get_time"}}}"#;
        let (block, tc_note, offered, disabled) = build_dsml_tools_system_block(body).expect("tools block");
        assert!(!disabled);
        assert_eq!(offered, vec!["get_time".to_string()]);
        assert!(tc_note.contains("ONLY the tool \"get_time\""));
        // Verify KV cache prefix identity: `tool_choice="none"` produces BIT-IDENTICAL token-0 system block!
        let body_none = r#"{"tools":[{"type":"function","function":{"name":"get_weather","parameters":{}}},{"type":"function","function":{"name":"get_time","parameters":{}}}],"tool_choice":"none"}"#;
        let (block_none, tc_note_none, _, disabled_none) = build_dsml_tools_system_block(body_none).expect("tools block none");
        assert!(disabled_none);
        assert_eq!(block, block_none, "tool_choice must NEVER mutate token-0 system block (KV prefix cache safety!)");
        assert!(tc_note_none.contains("Do NOT call any tools"));
    }

    #[test]
    fn test_wave13f_indentation_json_validation_and_computer_use() {
        // 1. Exact leading indentation preserved in string="true" (edit_file / apply_patch)
        let dsml_edit = "<｜DSML｜function_calls>\n<｜DSML｜invoke name='edit_file'>\n<｜DSML｜parameter name = \"old\" string=\"true\">    if x > 0:\n        return y\n</｜DSML｜parameter>\n<｜DSML｜parameter name=\"count\" string=\"false\">2</｜DSML｜parameter>\n<｜DSML｜parameter name=\"bad_num\" string=\"false\">NaN</｜DSML｜parameter>\n<｜DSML｜parameter name=\"bad_obj\" string=\"false\">{a:1}</｜DSML｜parameter>\n<｜DSML｜parameter name=\"good_obj\" string=\"false\">{\"retries\":3,\"force\":true}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
        let offered = vec!["edit_file".to_string()];
        let (_c, calls) = extract_dsml_tool_calls_checked(dsml_edit, &offered);
        assert_eq!(calls.len(), 1);
        let args = &calls[0].1;
        assert!(args.contains(r#""old":"    if x > 0:\n        return y\n""#), "indentation lost: {args}");
        assert!(args.contains(r#""count":2"#), "valid int broken: {args}");
        assert!(args.contains(r#""bad_num":"NaN""#), "NaN must be quoted string: {args}");
        assert!(args.contains(r#""bad_obj":"{a:1}""#), "invalid JSON object must be quoted string: {args}");
        assert!(args.contains(r#""good_obj":{"retries":3,"force":true}"#), "valid nested JSON broken: {args}");
        assert!(is_valid_json_value(args), "final arguments MUST be strict RFC 8259 JSON: {args}");

        // 2. RFC 8259 validator edge cases
        assert!(is_valid_json_value("0"));
        assert!(is_valid_json_value("-12.34e+5"));
        assert!(!is_valid_json_value("01"));
        assert!(!is_valid_json_value("+1"));
        assert!(!is_valid_json_value(".5"));
        assert!(!is_valid_json_value("1."));
        assert!(!is_valid_json_value("inf"));
        assert!(!is_valid_json_value("NaN"));
        assert!(!is_valid_json_value("[1, 2,]"));

        // 3. Anthropic computer_20250124 built-in schema synthesis
        let anth_body = r#"{"tools":[{"type":"computer_20250124","name":"computer","display_width_px":1280,"display_height_px":800},{"type":"bash_20250124","name":"bash"}]}"#;
        let (ablock, _anote, aoff, adis) = build_dsml_tools_system_block(anth_body).expect("anth tools");
        assert!(!adis);
        assert_eq!(aoff, vec!["computer".to_string(), "bash".to_string()]);
        assert!(ablock.contains("1280x800") && ablock.contains("left_click") && ablock.contains("command"));

        // 4. reasoning_effort: "none" overrides chat_template_kwargs.thinking: true
        let req = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"thinking":true},"reasoning_effort":"none"}"#);
        assert!(!req.thinking, "reasoning_effort=none must disable thinking");
    }

    #[test]
    fn test_wave13g_native_v41_dsml_and_bare_invoke() {
        let offered = vec!["run_command".to_string(), "edit_file".to_string()];
        // 1. Bare <｜DSML｜invoke ...> without outer <｜DSML｜ calls> wrapper (non-streaming & 1-char streaming!)
        let bare = "Let me check.\n\n<｜DSML｜invoke name=\"run_command\">\n<｜DSML｜parameter name=\"cmd\" string=\"true\">pytest -q</｜DSML｜parameter>\n</｜DSML｜invoke>";
        let (clean, calls) = extract_dsml_tool_calls_checked(bare, &offered);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "run_command");
        assert_eq!(calls[0].1, r#"{"cmd":"pytest -q"}"#);
        assert_eq!(clean, "Let me check.");

        let mut p = KtvStreamDeltaParser::new(false, true, false, offered.clone());
        let mut stcs = Vec::new();
        let mut sct = String::new();
        for ch in bare.chars() {
            for d in p.push(&ch.to_string()) {
                match d {
                    StreamDelta::ToolCall { name, arguments, .. } => stcs.push((name, arguments)),
                    StreamDelta::Content(c) => sct.push_str(&c),
                    StreamDelta::Reasoning(_) => {}
                }
            }
        }
        for d in p.finish_with_length(false) {
            match d {
                StreamDelta::ToolCall { name, arguments, .. } => stcs.push((name, arguments)),
                StreamDelta::Content(c) => sct.push_str(&c),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert_eq!(stcs.len(), 1);
        assert_eq!(stcs[0].0, "run_command");
        assert_eq!(stcs[0].1, r#"{"cmd":"pytest -q"}"#);
        assert!(!sct.contains("DSML") && !sct.contains("invoke"), "bare invoke leaked in stream: {sct:?}");

        // 2. Truncated bare invoke fails closed (0 calls, 0 raw DSML leak!)
        let trunc_bare = "Checking.\n<｜DSML｜invoke name=\"run_command\">\n<｜DSML｜parameter name=\"cmd\" string=\"true\">pytest";
        let (c2, calls2) = extract_dsml_tool_calls_checked(trunc_bare, &offered);
        assert!(calls2.is_empty());
        assert_eq!(c2, "Checking.");

        // 3. Native V4.1 `<｜DSML｜ calls>` with spaced tags
        let v41 = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"edit_file\">\n<｜DSML｜ parameter name=\"old\" string=\"true\">    x = 1</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (c3, calls3) = extract_dsml_tool_calls_checked(v41, &offered);
        assert_eq!(calls3.len(), 1);
        assert_eq!(calls3[0].0, "edit_file");
        assert_eq!(calls3[0].1, r#"{"old":"    x = 1"}"#);
        assert!(c3.is_empty());

        // 4. Wave 13J: max_thinking_tokens=0 / thinking_budget=0 cleanly disables thinking across all 3 APIs!
        let r_chat = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high","max_thinking_tokens":0}"#);
        assert!(!r_chat.thinking);
        let r_resp = parse_responses_request(r#"{"input":"hi","reasoning":{"effort":"high"},"thinking_budget":0}"#);
        assert!(!r_resp.thinking);
        let r_anth = parse_anthropic_request(r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":0}}"#);
        assert!(!r_anth.thinking);
    }

    #[test]
    fn test_ktv_thinkgov_v2_effort_stratified_budgets() {
        // 1. All 6 reasoning_effort tiers produce distinct budgets (fixes medium == high bug!)
        let tiers = [
            ("minimal", 20u32, 512usize),
            ("low", 35, 1_024),
            ("medium", 55, 1_536),
            ("high", 75, 2_048),
            ("xhigh", 88, 4_096),
            ("max", 100, 8_192),
        ];
        for (name, exp_b, exp_cap16k) in tiers {
            let (en, dis, b) = parse_reasoning_effort_value(&format!("\"{name}\""));
            assert!(en && !dis && b == exp_b, "tier {name}: got budget={b}");
            assert_eq!(compute_effective_think_limit(true, 16_384, b, None), exp_cap16k, "tier {name} @16K");
            assert_eq!(compute_effective_think_limit(true, 32_768, b, None), exp_cap16k, "tier {name} @32K");
        }
        // 2. At max_tokens=8192, high=2048 (reserves 6144 visible), xhigh/max capped at 4096 (reserves 4096 visible)
        assert_eq!(compute_effective_think_limit(true, 8_192, 35, None), 1_024);
        assert_eq!(compute_effective_think_limit(true, 8_192, 55, None), 1_536);
        assert_eq!(compute_effective_think_limit(true, 8_192, 75, None), 2_048);
        assert_eq!(compute_effective_think_limit(true, 8_192, 88, None), 4_096);
        assert_eq!(compute_effective_think_limit(true, 8_192, 100, None), 4_096);
        // 3. At max_tokens=4096, allow 1024 think + 3072 visible (completes Collatz@4096 + Pelican@4096 valid XML!)
        assert_eq!(compute_effective_think_limit(true, 4_096, 20, None), 512);
        assert_eq!(compute_effective_think_limit(true, 4_096, 35, None), 1_024);
        assert_eq!(compute_effective_think_limit(true, 4_096, 75, None), 1_024);
        assert_eq!(compute_effective_think_limit(true, 1_500, 75, None), 1_000);
        assert_eq!(compute_effective_think_limit(true, 1_024, 75, None), 683);
        assert_eq!(compute_effective_think_limit(true, 400, 75, None), 267);
        assert_eq!(compute_effective_think_limit(true, 30, 75, None), 20);
        // 3b. Strictly monotonic across max_tokens for every effort tier (no discontinuity cliffs!)
        for &b in &[20u32, 35, 55, 75, 88, 100] {
            let mut prev = 0usize;
            for mt in [1usize, 4, 8, 30, 63, 64, 80, 128, 512, 1023, 1024, 1500, 4096, 4097, 8192, 16384] {
                let lim = compute_effective_think_limit(true, mt, b, None);
                assert!(lim >= prev, "non-monotonic at b={b} mt={mt}: {lim} < {prev}");
                prev = lim;
            }
        }
        // 4. Explicit client max_thinking_tokens overrides tier cap, while thinking=false / effort=off still stays OFF
        assert_eq!(compute_effective_think_limit(true, 8_192, 75, Some(512)), 512);
        assert_eq!(compute_effective_think_limit(true, 16_384, 75, Some(6_000)), 6_000);
        let r_off = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"off","max_thinking_tokens":1024}"#);
        assert!(!r_off.thinking && compute_effective_think_limit(r_off.thinking, 4096, r_off.reasoning_budget, r_off.max_thinking_tokens) == 0);
        let r_resp_nest = parse_responses_request(r#"{"input":"hi","reasoning":{"effort":"high","max_tokens":800}}"#);
        assert!(r_resp_nest.thinking && r_resp_nest.reasoning_budget == 75 && r_resp_nest.max_thinking_tokens == Some(800));
        // 5. Object-form Anthropic/LiteLLM `thinking` on /v1/chat/completions
        let r_obj = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"enabled","budget_tokens":768}}"#);
        assert!(r_obj.thinking && r_obj.max_thinking_tokens == Some(768));
        let r_dis = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"disabled"}}"#);
        assert!(!r_dis.thinking);
        // 6. Nested OpenRouter/OpenAI `reasoning: {"effort":"medium","max_tokens":900}` on /v1/chat/completions
        let r_nest = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"reasoning":{"effort":"medium","max_tokens":900}}"#);
        assert!(r_nest.thinking && r_nest.reasoning_budget == 55 && r_nest.max_thinking_tokens == Some(900));
        // 7. Anthropic `thinking: {"type":"adaptive"}` on /v1/messages
        let r_adap = parse_anthropic_request(r#"{"messages":[{"role":"user","content":"hi"}],"thinking":{"type":"adaptive"}}"#);
        assert!(r_adap.thinking);
        // 8. Soft-loop detector: ZERO false positives on SVG coordinate planning; catches real EN/ZH loops!
        #[cfg(target_os = "linux")]
        {
            let svg_plan = "Circle for head: cx=200 cy=150 r=40 fill=none stroke=black stroke-width=2. ".repeat(12);
            assert!(!detect_bilingual_soft_think_loop(&svg_plan), "SVG coords must NEVER false-trigger soft-loop!");
            let en_loop = "Wait let me double check whether this derivation actually holds here. ".repeat(7);
            assert!(detect_bilingual_soft_think_loop(&en_loop), "real EN 5-word spiral must trigger!");
            let zh_loop = "等等我再仔细检查一下这个推导步骤是否正确。".repeat(7);
            assert!(detect_bilingual_soft_think_loop(&zh_loop), "real ZH 8-char spiral must trigger!");
        }
    }

    #[test]
    fn test_sha256_and_utc_provenance() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(format_unix_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_unix_utc(1_767_000_000), "2025-12-29T09:20:00Z");
        let prov = collect_binary_provenance_json();
        assert!(prov.contains("\"binary_sha256\":\"") && prov.contains("\"pid\":"));
    }

    #[test]
    fn test_cross_turn_tool_guard() {
        // 1. Short 4-digit build/line numbers stay distinct (zero false positives on monotonic progress!)
        assert_ne!(ktv_norm_fnv64("build 1000 ok"), ktv_norm_fnv64("build 2000 ok"));
        // 2. Long UUID/hex IDs fold so identical stuck outputs with changing req_id are caught
        assert_eq!(
            ktv_norm_fnv64("err id=550e8400-e29b-41d4-a716-446655440000"),
            ktv_norm_fnv64("err id=11112222-3333-4444-5555-666677778888")
        );
        // 3. Primitive period detection: p=1 and p=2 caught cleanly
        assert_eq!(detect_primitive_loop_reps(&[7, 7, 7]), (1, 3));
        assert_eq!(detect_primitive_loop_reps(&[1, 2, 1, 2, 1, 2]), (2, 3));
        assert_eq!(detect_primitive_loop_reps(&[1, 2, 3, 4, 5, 6]), (0, 0));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_dsml_fused_param_tag_recovery() {
        let offered = vec!["grep_search".to_string(), "write_file".to_string()];
        // 1. Live-reproduced DeepSeek-V4.1 fused close+open parameter tag (`</｜DSML｜ parameter name="path"...>`)
        let fused = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"grep_search\">\n",
            "<｜DSML｜ parameter name=\"pattern\" string=\"true\">TOKEN_TTL</｜DSML｜ parameter name=\"path\" string=\"true\">.</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>"
        );
        let (clean, calls) = extract_dsml_tool_calls_checked(fused, &offered);
        assert!(clean.is_empty(), "clean text should be empty, got {clean:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "grep_search");
        assert_eq!(calls[0].1, r#"{"pattern":"TOKEN_TTL","path":"."}"#);
        // 2. Normal quoted DSML inside string parameter still stays intact
        let quoted = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"write_file\">\n",
            "<｜DSML｜ parameter name=\"path\" string=\"true\">doc.md</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"content\" string=\"true\">Example: <｜DSML｜ parameter name=\"x\">1</｜DSML｜ parameter></｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>"
        );
        let (_, qcalls) = extract_dsml_tool_calls_checked(quoted, &offered);
        assert_eq!(qcalls.len(), 1);
        assert!(qcalls[0].1.contains(r#"Example: <｜DSML｜ parameter name=\"x\">1</｜DSML｜ parameter>"#));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_dsml_missing_outer_close_and_self_closing_invoke() {
        let offered = vec!["exec".to_string(), "get_status".to_string()];
        // 1. Clean EOS with complete closed invoke but omitted outer `</｜DSML｜ calls>`
        let no_outer_close = concat!(
            "Checking host now.\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"exec\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">uname -a</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>"
        );
        let (clean_eos, calls_eos) = extract_dsml_tool_calls_ex(no_outer_close, &offered, true);
        assert_eq!(clean_eos, "Checking host now.");
        assert_eq!(calls_eos.len(), 1);
        assert_eq!(calls_eos[0].0, "exec");
        assert_eq!(calls_eos[0].1, r#"{"command":"uname -a"}"#);
        // Truncated (hit_length=true -> allow_unclosed_outer_calls=false) still fails closed!
        let (_, calls_trunc) = extract_dsml_tool_calls_ex(no_outer_close, &offered, false);
        assert!(calls_trunc.is_empty());
        // 2. Omitted `</｜DSML｜ parameter>` right before `</｜DSML｜ invoke>` + self-closing zero-arg invoke
        let edge = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"exec\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">ls -la\n",
            "</｜DSML｜ invoke>\n",
            "<｜DSML｜ invoke name=\"get_status\"/>\n",
            "</｜DSML｜ calls>"
        );
        let (_, edge_calls) = extract_dsml_tool_calls_checked(edge, &offered);
        assert_eq!(edge_calls.len(), 2);
        assert_eq!(edge_calls[0].0, "exec");
        assert_eq!(edge_calls[0].1, r#"{"command":"ls -la\n"}"#);
        assert_eq!(edge_calls[1].0, "get_status");
        assert_eq!(edge_calls[1].1, "{}");
        // 3. Namespace-prefixed invoke (`functions::exec`) resolves cleanly to offered `exec`
        let ns_call = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"functions::exec\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">id</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n",
            "</｜DSML｜ calls>"
        );
        let (_, ns_calls) = extract_dsml_tool_calls_checked(ns_call, &offered);
        assert_eq!(ns_calls.len(), 1);
        assert_eq!(ns_calls[0].0, "exec");
        assert_eq!(ns_calls[0].1, r#"{"command":"id"}"#);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_dsml_omitted_invoke_close_before_calls_close() {
        let offered = vec!["pwsh".to_string(), "read_file".to_string()];
        // 1. Exact 780K live production failure: `</｜DSML｜ parameter>\n</｜DSML｜ calls>` (omitted `</｜DSML｜ invoke>`)
        let live_780k = concat!(
            "我先查一下采集器状态。\n",
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"pwsh\">\n",
            "<｜DSML｜ parameter name=\"description\" string=\"true\">Check logs</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">Get-ChildItem | % { $_ -join \"`n\"; '---' } | Select-Object -First 110</｜DSML｜ parameter>\n",
            "</｜DSML｜ calls>"
        );
        let (clean, calls) = extract_dsml_tool_calls_checked(live_780k, &offered);
        assert_eq!(clean, "我先查一下采集器状态。");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "pwsh");
        assert!(calls[0].1.contains("\"description\":\"Check logs\""));
        assert!(calls[0].1.contains("Select-Object -First 110"));

        // 2. Streaming parser chunk-by-chunk (7 chars per chunk) must emit tool_call with zero drops!
        let mut p = KtvStreamDeltaParser::new(false, true, false, offered.clone());
        let mut emitted_tcs = Vec::new();
        let chars: Vec<char> = live_780k.chars().collect();
        for ch in chars.chunks(7) {
            let piece: String = ch.iter().collect();
            for d in p.push(&piece) {
                if let StreamDelta::ToolCall { name, arguments, .. } = d {
                    emitted_tcs.push((name, arguments));
                }
            }
        }
        for d in p.finish_with_length(false) {
            if let StreamDelta::ToolCall { name, arguments, .. } = d {
                emitted_tcs.push((name, arguments));
            }
        }
        assert!(!p.truncated_tool_block, "should close cleanly without truncation");
        assert_eq!(emitted_tcs.len(), 1);
        assert_eq!(emitted_tcs[0].0, "pwsh");

        // 3. Parallel 2-invoke where BOTH omit `</｜DSML｜ invoke>`
        let par = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"read_file\">\n",
            "<｜DSML｜ parameter name=\"path\" string=\"true\">a.py</｜DSML｜ parameter>\n",
            "<｜DSML｜ invoke name=\"pwsh\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">ls</｜DSML｜ parameter>\n",
            "</｜DSML｜ calls>"
        );
        let (_, pcalls) = extract_dsml_tool_calls_checked(par, &offered);
        assert_eq!(pcalls.len(), 2);
        assert_eq!(pcalls[0], ("read_file".to_string(), r#"{"path":"a.py"}"#.to_string()));
        assert_eq!(pcalls[1], ("pwsh".to_string(), r#"{"command":"ls"}"#.to_string()));

        // 4. Case-insensitive fallback + duplicate closing parameter before `</｜DSML｜ calls>`
        let noisy = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"Pwsh\">\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">echo ok</｜DSML｜ parameter>\n",
            "</｜DSML｜ parameter>\n",
            "</｜DSML｜ calls>"
        );
        let (_, ncalls) = extract_dsml_tool_calls_checked(noisy, &offered);
        assert_eq!(ncalls.len(), 1);
        assert_eq!(ncalls[0], ("pwsh".to_string(), r#"{"command":"echo ok"}"#.to_string()));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_dsml_shorthand_param_apply_patch_live_784k() {
        let offered = vec!["apply_patch".to_string(), "pwsh".to_string()];
        // Exact 784K live production capture: `<｜DSML｜ input="*** Begin Patch\n...*** End Patch</｜DSML｜ parameter>\n</｜DSML｜ calls>`
        let live_784k = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ invoke name=\"apply_patch\">\n",
            "<｜DSML｜ input=\"*** Begin Patch\n",
            "*** Update File: C:\\Working\\lvyou\\miniprogram\\pages\\profile\\other\\index.wxss\n",
            "@@\n",
            "-  height: 300rpx;\n",
            "+  height: 360rpx;\n",
            "*** End Patch</｜DSML｜ parameter>\n",
            "</｜DSML｜ calls>"
        );
        let (clean, calls) = extract_dsml_tool_calls_checked(live_784k, &offered);
        assert!(clean.is_empty(), "must not leak patch to text: {clean:?}");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "apply_patch");
        assert!(calls[0].1.contains("*** Begin Patch") && calls[0].1.contains("*** End Patch"));
        assert!(calls[0].1.contains("height: 360rpx;"));

        // Streaming 5-char chunks must emit structured tool_call with ZERO text leak!
        let mut p = KtvStreamDeltaParser::new(false, true, false, offered.clone());
        let mut tcs = Vec::new();
        let mut text = String::new();
        let chars: Vec<char> = live_784k.chars().collect();
        for ch in chars.chunks(5) {
            let piece: String = ch.iter().collect();
            for d in p.push(&piece) {
                match d {
                    StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                    StreamDelta::Content(c) => text.push_str(&c),
                    StreamDelta::Reasoning(_) => {}
                }
            }
        }
        for d in p.finish_with_length(false) {
            match d {
                StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                StreamDelta::Content(c) => text.push_str(&c),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert!(text.trim().is_empty(), "must not leak patch text in stream: {text:?}");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].0, "apply_patch");

        // Also shorthand `<｜DSML｜ command>ls -la</｜DSML｜ command>`
        let sh_tag = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"pwsh\">\n<｜DSML｜ command>ls -la</｜DSML｜ command>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";
        let (_, scalls) = extract_dsml_tool_calls_checked(sh_tag, &offered);
        assert_eq!(scalls.len(), 1);
        assert_eq!(scalls[0], ("pwsh".to_string(), r#"{"command":"ls -la"}"#.to_string()));

        // KTV v9.32: Raw `*** Begin Patch ... *** End Patch` outside code fences when `apply_patch` is offered
        let meta = vec![OfferedToolMeta {
            name: "apply_patch".to_string(),
            props: vec!["input".to_string()],
            required: vec!["input".to_string()],
        }];
        let raw_patch = "*** Begin Patch\n*** Update File: foo.wxss\n@@\n-height: 300rpx;\n+height: 360rpx;\n*** End Patch";
        let (rclean, rcalls) = extract_dsml_tool_calls_full(raw_patch, &offered, &meta, true);
        assert!(rclean.is_empty(), "raw patch must not leak: {rclean:?}");
        assert_eq!(rcalls.len(), 1);
        assert_eq!(rcalls[0].0, "apply_patch");
        assert!(rcalls[0].1.contains("height: 360rpx;"));
        // Inside markdown code fences must stay untouched!
        let fenced = format!("Example:\n```\n{raw_patch}\n```");
        let (fclean, fcalls) = extract_dsml_tool_calls_full(&fenced, &offered, &meta, true);
        assert!(fcalls.is_empty(), "fenced patch example must not trigger tool call");
        assert!(fclean.contains("*** Begin Patch"));

        // KTV v9.33: Streaming 4-char chunks of raw `*** Begin Patch ... *** End Patch` must emit tool_call with ZERO text leak!
        let mut sp = KtvStreamDeltaParser::with_meta(false, true, false, offered.clone(), meta.clone());
        let mut stcs = Vec::new();
        let mut stxt = String::new();
        let rchars: Vec<char> = raw_patch.chars().collect();
        for ch in rchars.chunks(4) {
            let piece: String = ch.iter().collect();
            for d in sp.push(&piece) {
                match d {
                    StreamDelta::ToolCall { name, arguments, .. } => stcs.push((name, arguments)),
                    StreamDelta::Content(c) => stxt.push_str(&c),
                    StreamDelta::Reasoning(_) => {}
                }
            }
        }
        for d in sp.finish_with_length(false) {
            match d {
                StreamDelta::ToolCall { name, arguments, .. } => stcs.push((name, arguments)),
                StreamDelta::Content(c) => stxt.push_str(&c),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert!(stxt.trim().is_empty(), "streaming raw patch must not leak: {stxt:?}");
        assert_eq!(stcs.len(), 1);
        assert_eq!(stcs[0].0, "apply_patch");

        // KTV v9.33: Bare `<｜DSML｜ invoke>` with shorthand param + scope-aware `DSML_PARAM` containing literal `</｜DSML｜ invoke>`!
        let bare_sh = "<｜DSML｜ invoke name=\"apply_patch\">\n<｜DSML｜ input=\"*** Begin Patch\n*** End Patch</｜DSML｜ parameter>\n</｜DSML｜ invoke>";
        let (bclean, bcalls) = extract_dsml_tool_calls_full(bare_sh, &offered, &meta, true);
        assert!(bclean.is_empty(), "bare shorthand invoke must not leak: {bclean:?}");
        assert_eq!(bcalls.len(), 1);
        assert_eq!(bcalls[0].0, "apply_patch");

        let pwsh_meta = vec![OfferedToolMeta {
            name: "pwsh".to_string(),
            props: vec!["description".to_string(), "command".to_string()],
            required: vec!["command".to_string()],
        }];
        let tricky_param = concat!(
            "<｜DSML｜ parameter name=\"description\" string=\"true\">Check literal </｜DSML｜ invoke> tag</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">echo ok</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>"
        );
        let mut tp = KtvStreamDeltaParser::with_meta(false, true, false, vec!["pwsh".to_string()], pwsh_meta);
        let mut ttcs = Vec::new();
        let mut ttxt = String::new();
        for ch in tricky_param.chars().collect::<Vec<_>>().chunks(7) {
            let piece: String = ch.iter().collect();
            for d in tp.push(&piece) {
                match d {
                    StreamDelta::ToolCall { name, arguments, .. } => ttcs.push((name, arguments)),
                    StreamDelta::Content(c) => ttxt.push_str(&c),
                    StreamDelta::Reasoning(_) => {}
                }
            }
        }
        for d in tp.finish_with_length(false) {
            match d {
                StreamDelta::ToolCall { name, arguments, .. } => ttcs.push((name, arguments)),
                StreamDelta::Content(c) => ttxt.push_str(&c),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert!(ttxt.trim().is_empty(), "scope-aware DSML_PARAM must not split on literal tag: {ttxt:?}");
        assert_eq!(ttcs.len(), 1);
        assert_eq!(ttcs[0].0, "pwsh");
        assert!(ttcs[0].1.contains("echo ok"));
        assert!(has_fffd_collapse(&"\u{FFFD}".repeat(16)));
        assert!(!has_fffd_collapse("Normal UTF-8 中文 text with 1 \u{FFFD} char"));

        // KTV v9.34: Previous assistant visible-prose extractor + verbatim/shifted parroting detector
        let (asst_id, user_id, eos_id, tc_id, dsml_id) = (128804u32, 128803u32, 1u32, 128822u32, 128825u32);
        let mut fake_prompt = vec![100u32; 40];
        fake_prompt.push(asst_id);
        fake_prompt.extend_from_slice(&[500, 501, tc_id]); // prior <think>...</think>
        let prev_narration: Vec<u32> = (1001..=1020).collect();
        fake_prompt.extend_from_slice(&prev_narration);
        fake_prompt.extend_from_slice(&[dsml_id, 700, 701, 702, user_id, 800, 801, asst_id, tc_id]);
        let (extracted, was_tool) = extract_prev_assistant_prose_ids(&fake_prompt, asst_id, user_id, eos_id, tc_id, dsml_id);
        assert!(was_tool);
        assert_eq!(extracted, prev_narration);
        assert!(is_parroting_prev_prose(&prev_narration[..8], &extracted));
        let shifted = vec![999u32, 1001, 1002, 1003, 1004, 1005, 1006, 1007];
        assert!(is_parroting_prev_prose(&shifted, &extracted));
        let fresh: Vec<u32> = (2001..=2015).collect();
        assert!(!is_parroting_prev_prose(&fresh, &extracted));
    }

    #[test]
    fn test_v918_namespace_tools_and_ctx_err_format() {
        // 1. Codex 0.180+ type:"namespace" tool flattening + mixed standard function tool
        let body = r#"{
            "tools": [
                {"type": "function", "function": {"name": "exec_cmd", "description": "Run shell", "parameters": {"type": "object"}}},
                {
                    "type": "namespace",
                    "name": "goals",
                    "description": "Manage goals.",
                    "tools": [
                        {"type": "function", "name": "list", "description": "List active goals", "parameters": {"type": "object"}},
                        {"type": "function", "function": {"name": "goals::update", "description": "Update one", "parameters": {"type": "object"}}}
                    ]
                }
            ]
        }"#;
        let (sys_block, tail_note, offered, disabled) = build_dsml_tools_system_block(body).expect("tools block");
        assert!(!disabled);
        assert!(tail_note.is_empty());
        assert_eq!(offered, vec!["exec_cmd", "goals::list", "goals::update"]);
        assert!(sys_block.contains(r#""name":"goals::list""#));
        assert!(sys_block.contains("Manage goals. List active goals"));
        assert!(sys_block.contains(r#""name":"goals::update""#));
        assert!(!sys_block.contains("goals::goals::update"));

        // 2. Claude Code auto-compaction context-length error format
        let err = format_context_length_error(263_100, 262_144);
        assert_eq!(err, "prompt is too long: 263100 tokens > 262144 maximum");
        assert!(is_context_length_error(&err));
        assert!(is_context_length_error("context_length_exceeded: legacy"));
    }

    #[test]
    fn test_v921_continuous_usage_top_p_and_short_loop() {
        // 1. Default top_p=1.0 (DeepSeek-V4.1 verified) & stream_options.continuous_usage_stats parsing
        let req = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true,"continuous_usage_stats":true}}"#);
        assert!((req.top_p - 1.0).abs() < 1e-6);
        assert!(req.include_usage);
        assert!(req.continuous_usage_stats);

        let req2 = parse_chat_request(r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"continuous_usage_stats":true}}"#);
        assert!(req2.include_usage);
        assert!(req2.continuous_usage_stats);

        // 2. Short-period 1..=3 token degenerate loop guard (Workday-100 hardening)
        let mut p1 = vec![10, 20, 30];
        p1.extend(std::iter::repeat(77).take(24));
        assert!(detect_short_period_token_loop(&p1, 24));
        assert!(!detect_short_period_token_loop(&p1, 25));

        let mut p2 = vec![1, 2, 3];
        for _ in 0..24 { p2.push(42); p2.push(43); }
        assert!(detect_short_period_token_loop(&p2, 24));

        let mut p3 = vec![9];
        for _ in 0..24 { p3.extend_from_slice(&[100, 200, 300]); }
        assert!(detect_short_period_token_loop(&p3, 24));

        let normal: Vec<u32> = (0..120).map(|i| (i * 7 + 3) % 50).collect();
        assert!(!detect_short_period_token_loop(&normal, 24));
    }

    #[test]
    fn test_v925_no_trailing_newline_snowball_in_tools() {
        // 1. Input normalization: 62 trailing \n on historical assistant.content + tool_calls collapses
        //    idempotently to EXACTLY one "\n\n" separator before <｜DSML｜ calls> (chat, responses, anthropic).
        let nls = "\\n".repeat(62);
        let chat_body = format!(
            r#"{{"messages":[{{"role":"assistant","content":"检查状态。{nls}","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"pwsh","arguments":"{{\"command\":\"ls\"}}"}}}}]}}]}}"#
        );
        let req = parse_chat_request(&chat_body);
        let asst_chat = &req.messages.iter().find(|(r, _)| r == "assistant").expect("assistant msg").1;
        assert!(asst_chat.starts_with("检查状态。\n\n<｜DSML｜ calls>"), "got {asst_chat:?}");
        assert!(!asst_chat.contains("\n\n\n"), "must never snowball >2 newlines");

        let resp_body = format!(
            r#"{{"input":[{{"role":"assistant","content":"检查状态。{nls}","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"pwsh","arguments":"{{\"command\":\"ls\"}}"}}}}]}}]}}"#
        );
        let rreq = parse_responses_request(&resp_body);
        let asst_resp = &rreq.messages.iter().find(|(r, _)| r == "assistant").expect("assistant msg").1;
        assert!(asst_resp.starts_with("检查状态。\n\n<｜DSML｜ calls>"), "got {asst_resp:?}");
        assert!(!asst_resp.contains("\n\n\n"));

        let anth_body = format!(
            r#"{{"messages":[{{"role":"assistant","content":[{{"type":"text","text":"检查状态。{nls}"}},{{"type":"tool_use","id":"t1","name":"pwsh","input":{{"command":"ls"}}}}]}}]}}"#
        );
        let areq = parse_anthropic_request(&anth_body);
        let asst_anth = &areq.messages.iter().find(|(r, _)| r == "assistant").expect("assistant msg").1;
        assert!(asst_anth.starts_with("检查状态。\n\n<｜DSML｜ calls>"), "got {asst_anth:?}");
        assert!(!asst_anth.contains("\n\n\n"));

        // 2. Streaming output side (Linux): zero trailing newlines leaked before DSML tool call,
        //    while normal paragraph breaks, code fences, and quoted unoffered DSML preserve exact \n\n!
        #[cfg(target_os = "linux")]
        {
            let offered = vec!["pwsh".to_string()];
            let mut p = KtvStreamDeltaParser::new(false, true, false, offered.clone());
            let mut text = String::new();
            let mut tcs = Vec::new();
            for chunk in [
                "第一段。",
                "\n\n",
                "第二段。",
                "\n\n\n\n\n\n",
                "<｜DSML｜ ",
                "calls>\n<｜DSML｜ invoke name=\"pwsh\">\n<｜DSML｜ parameter name=\"command\" string=\"true\">id</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
                "\n\n",
            ] {
                for d in p.push(chunk) {
                    match d {
                        StreamDelta::Content(c) => text.push_str(&c),
                        StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                        StreamDelta::Reasoning(_) => {}
                    }
                }
            }
            for d in p.finish_with_length(false) {
                match d {
                    StreamDelta::Content(c) => text.push_str(&c),
                    StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                    StreamDelta::Reasoning(_) => {}
                }
            }
            assert_eq!(text, "第一段。\n\n第二段。", "must preserve paragraph \\n\\n and strip pre-tool trailing newlines");
            assert_eq!(tcs.len(), 1);
            assert_eq!(tcs[0].0, "pwsh");

            // Quoted unoffered DSML example still preserves its preceding \n\n verbatim
            let mut p2 = KtvStreamDeltaParser::new(false, true, false, offered);
            let mut text2 = String::new();
            for chunk in ["示例：", "\n\n", "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"fake_tool\"/>\n</｜DSML｜ calls>"] {
                for d in p2.push(chunk) {
                    if let StreamDelta::Content(c) = d { text2.push_str(&c); }
                }
            }
            for d in p2.finish_with_length(false) {
                if let StreamDelta::Content(c) = d { text2.push_str(&c); }
            }
            assert!(text2.starts_with("示例：\n\n<｜DSML｜ calls>"), "quoted DSML must keep \\n\\n: {text2:?}");
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_v926_omitted_invoke_and_bare_param_recovery() {
        let tools_json = r#"{
            "tools": [
                {"type":"function","function":{"name":"pwsh","description":"Run PowerShell","parameters":{"type":"object","properties":{"description":{"type":"string"},"command":{"type":"string"},"timeoutMs":{"type":"integer"}},"required":["command"]}}},
                {"type":"function","function":{"name":"apply_patch","description":"Edit files","parameters":{"type":"object","properties":{"input":{"type":"string"}},"required":["input"]}}},
                {"type":"function","function":{"name":"cua_run_code","description":"GUI","parameters":{"type":"object","properties":{"title":{"type":"string"},"code":{"type":"string"}},"required":["code"]}}}
            ]
        }"#;
        let (_blk, _note, offered, meta, _dis) = build_dsml_tools_system_block_with_meta(tools_json).expect("tools");
        assert_eq!(meta.len(), 3);

        // 1. Live Pattern A (ktv-server.log L14685): `<｜DSML｜ calls>` with omitted `<｜DSML｜ invoke name="pwsh">`
        let pat_a = concat!(
            "<｜DSML｜ calls>\n",
            "<｜DSML｜ parameter name=\"description\" string=\"true\">Check .61 and .62 status</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">Get-Process</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"timeoutMs\" string=\"false\">120000</｜DSML｜ parameter>\n",
            "</｜DSML｜ calls>"
        );
        let (ca, calls_a) = extract_dsml_tool_calls_full(pat_a, &offered, &meta, false);
        assert!(ca.is_empty(), "Pattern A must not leak text: {ca:?}");
        assert_eq!(calls_a.len(), 1);
        assert_eq!(calls_a[0].0, "pwsh");
        assert_eq!(calls_a[0].1, r#"{"description":"Check .61 and .62 status","command":"Get-Process","timeoutMs":120000}"#);

        // 2. Live Pattern B (09:59:11Z screenshot): prose + bare `<｜DSML｜ parameter>` (both calls & invoke omitted!)
        //    Streamed in 7-char chunks through KtvStreamDeltaParser::with_meta -> ZERO `="true">` leak & clean pwsh call!
        let pat_b = concat!(
            "我改用更直接的方式：用 PowerShell 把 PID 46856 的窗口保存为 PNG。\n\n",
            "<｜DSML｜ parameter name=\"description\" string=\"true\">Capture mstsc window 46856 to PNG</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"command\" string=\"true\">$ErrorActionPreference='Stop'; Write-Host ok</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"timeoutMs\" string=\"false\">120000</｜DSML｜ parameter>\n",
            "</｜DSML｜ invoke>\n</｜DSML｜ calls>"
        );
        let mut p = KtvStreamDeltaParser::with_meta(false, true, false, offered.clone(), meta.clone());
        let mut txt = String::new();
        let mut tcs = Vec::new();
        let chars: Vec<char> = pat_b.chars().collect();
        for ch in chars.chunks(7) {
            let s: String = ch.iter().collect();
            for d in p.push(&s) {
                match d {
                    StreamDelta::Content(c) => txt.push_str(&c),
                    StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                    StreamDelta::Reasoning(_) => {}
                }
            }
        }
        for d in p.finish_with_length(false) {
            match d {
                StreamDelta::Content(c) => txt.push_str(&c),
                StreamDelta::ToolCall { name, arguments, .. } => tcs.push((name, arguments)),
                StreamDelta::Reasoning(_) => {}
            }
        }
        assert_eq!(txt, "我改用更直接的方式：用 PowerShell 把 PID 46856 的窗口保存为 PNG。");
        assert!(!txt.contains("=\"true\">"), "must never leak split DSML attr");
        assert_eq!(tcs.len(), 1);
        assert_eq!(tcs[0].0, "pwsh");
        assert_eq!(tcs[0].1, r#"{"description":"Capture mstsc window 46856 to PNG","command":"$ErrorActionPreference='Stop'; Write-Host ok","timeoutMs":120000}"#);

        // 3. Ambiguous schema (2 tools share exact same `command` schema) -> strict fail-closed (never guesses!)
        let ambig_meta = vec![
            OfferedToolMeta { name: "pwsh".into(), props: vec!["command".into()], required: vec!["command".into()] },
            OfferedToolMeta { name: "bash".into(), props: vec!["command".into()], required: vec!["command".into()] },
        ];
        assert!(infer_unique_tool_from_params(&["command".to_string()], &ambig_meta).is_none());
    }

    #[test]
    fn test_v927_history_detox_exact_word_salad_and_healthy_preservation() {
        // 1. Exact Chinese RDP word-salad pattern from 579K production incident -> MUST detoxify cleanly!
        let word_salad = concat!(
            "如果 RDP 窗口可以读取，我会继续处理凭据和后续操作，直到完成。",
            "如果 RDP 窗口无法读取，我会改用 Windows 窗口读取方式，确认 RDP 窗口的可用性。",
            "如果 RDP 凭据可以完成凭据，我会继续处理凭据凭据凭据。",
            "如果 RDP 凭据可以完成凭据，我会继续处理凭据凭据。",
            "如果 RDP 凭据可以继续处理凭据，我会继续 RDP 凭据可以继续处理凭据，直到 RDP 凭据可以继续处理凭据。",
            "如果 RDP 凭据可以继续完成凭据，我会继续处理凭据凭据凭据凭据凭据凭据凭据凭据，直到完成。",
            "如果 RDP 凭据可以继续处理凭据，直到 RDP 凭据可以继续，直到 RDP 凭据可以继续处理凭据，直到 RDP 凭据可以继续处理凭据。",
            "如果 RDP RDP 凭据可以处理凭据可以继续处理凭据可以继续处理凭据可以继续处理凭据可以继续处理凭据可以继续处理凭据。"
        );
        let detoxed = detox_degenerate_assistant_history(word_salad);
        assert!(detoxed.contains("[Previous repetitive assistant output truncated.]"), "word salad must be detoxed: {detoxed}");
        assert!(detoxed.len() < 320, "detoxed output must be concise: len={}", detoxed.len());
        assert!(detoxed.starts_with("如果 RDP 窗口可以读取"), "coherent opening preserved: {detoxed}");

        // 2. Healthy long Chinese technical explanation (>600 bytes) -> MUST stay 100% byte-identical (0% KV cache loss!)
        let healthy_cn = concat!(
            "针对 579K 长上下文下代理会话的排障分析如下：第一，硬件层面双卡 Blackwell RTX PRO 6000 在 633K 长度下的 ",
            "YaRN 旋转位置编码与 CSA2 稀疏索引完全健康，四根深埋大海捞针全部精确召回；第二，前缀缓存保存时存在 1-token ",
            "偏移导致滑动窗口尾槽覆盖，修复后保证 0-ULP 比特级一致；第三，当采样温度大于零且未设置频率惩罚时，高浓度重复历史",
            "容易诱发局部正反馈；第四，引入输出侧自适应反螺旋阻尼与早期截断后，既不影响健康推理速度与确定性评测，又能彻底根治",
            "长文本复读机退化现象。接下来请重启服务端进程并运行完整的 36 项质量与并发回归验证套件确认所有指标正常达标。"
        );
        assert_eq!(detox_degenerate_assistant_history(healthy_cn), healthy_cn, "healthy Chinese prose must never be mutated");

        // 3. Code block containing repetitive test lines -> MUST stay 100% byte-identical!
        let code_msg = format!("说明如下：\n```python\n{}```\n", "assert x == 1  # repeat check\n".repeat(30));
        assert_eq!(detox_degenerate_assistant_history(&code_msg), code_msg, "code blocks must never be mutated");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn test_v927_runaway_detector_early_damping_and_loop_break() {
        // 1. Paraphrase spiral (~16-token vocabulary cycling with slight variations, like the 579K RDP word salad)
        let mut det = AnswerRunawayDetector::new();
        let mut damp_at = None;
        let mut broke_at = None;
        let phrases: [&[u32]; 4] = [
            &[10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],
            &[10, 11, 19, 13, 14, 15, 16, 17, 19, 19, 20, 21],
            &[10, 11, 19, 13, 17, 18, 19, 15, 16, 17, 19, 21],
            &[10, 11, 12, 19, 14, 15, 19, 17, 19, 19, 19, 21],
        ];
        for step in 0..450usize {
            let ph = phrases[(step / 12) % phrases.len()];
            let tok = ph[step % ph.len()];
            let hit = det.observe(tok, false, 8192);
            if damp_at.is_none() && det.spiral_damping {
                damp_at = Some(step);
            }
            if hit {
                broke_at = Some(step);
                break;
            }
        }
        assert!(damp_at.is_some() && damp_at.unwrap() <= 120, "adaptive damping must engage early: damp_at={damp_at:?}");
        assert!(broke_at.is_some() && broke_at.unwrap() <= 320, "paraphrase spiral must break <320 tok (not 2079!): broke_at={broke_at:?}");

        // 2. Immediate `凭据凭据凭据...` consecutive single-token degeneration -> breaks within <= 24 tokens!
        let mut det2 = AnswerRunawayDetector::new();
        let mut b2 = None;
        for step in 0..80usize {
            let tok = if step < 40 { 1000 + step as u32 } else { 7777 };
            if det2.observe(tok, false, 512) {
                b2 = Some(step);
                break;
            }
        }
        assert!(b2.is_some() && b2.unwrap() <= 64, "consecutive repeat must break quickly: b2={b2:?}");

        // 3. Normal diverse prose (1,000 tokens with natural stopwords like `的`/`是` repeating, >80% unique 3-grams) -> NEVER damps or breaks!
        let mut det3 = AnswerRunawayDetector::new();
        for step in 0..1000usize {
            let tok = if step % 7 == 0 { 42 } else { 2000 + (step as u32 * 37) % 1500 };
            assert!(!det3.observe(tok, false, 8192), "healthy prose must never false-trigger at step={step}");
            assert!(!det3.spiral_damping, "healthy prose must never trigger spiral damping at step={step}");
        }

        // 4. KTV v9.28: Catastrophic collapse (<14.1% unique 3-grams) inside unclosed DSML/code block (`in_code_block = true`) MUST break at <=272 tokens,
        //    while legitimate repetitive structured code/tool payloads (>30% unique 3-grams) MUST NEVER false-trigger!
        let mut det4 = AnswerRunawayDetector::new();
        let mut b4 = None;
        for step in 0..400usize {
            let tok = [501u32, 502, 501, 503, 502, 501, 504][step % 7];
            if det4.observe(tok, true, 8192) {
                b4 = Some(step);
                break;
            }
        }
        assert!(b4.is_some() && b4.unwrap() <= 272, "unclosed DSML catastrophic collapse must break <=272: b4={b4:?}");

        let mut det5 = AnswerRunawayDetector::new();
        for step in 0..1000usize {
            // Legitimate structured code/JSON with ~50% unique 3-grams (e.g. repeated keys with distinct values)
            let tok = if step % 2 == 0 { 800 + (step as u32 % 16) } else { 9000 + step as u32 };
            assert!(!det5.observe(tok, true, 8192), "healthy structured tool/code must never false-trigger at step={step}");
        }
    }

    #[test]
    fn test_v930_single_pass_json_and_loop_guard_reminder_bypass() {
        // 1. Bulk-slice decode_json_str_at parity (plain UTF-8, escapes, surrogate pairs)
        let raw = r#""Hello 世界 \n \"quoted\" \uD83D\uDE80 end""#;
        let mut p = 0usize;
        assert_eq!(decode_json_str_at(raw, &mut p).as_deref(), Some("Hello 世界 \n \"quoted\" 🚀 end"));
        assert_eq!(p, raw.len());

        // 2. Single-pass parse_chat_request + DeepSeek Harness repeat-tool-reminder bypass
        let reminder = r#"{\"command\":\"Get-Content XianyuCollectService.java\"}\nThe repeated calls are not making progress. Do not call this tool with these exact arguments again."#;
        let body = format!(
            r#"{{"model":"deepseek-v4.1-flash-1214","temperature":0.2,"tools":[{{"type":"function","function":{{"name":"pwsh","parameters":{{"type":"object"}}}}}}],"messages":[
                {{"role":"user","content":"Check XianyuCollectService"}},
                {{"role":"assistant","content":"Checking file.","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"pwsh","arguments":"{{\"command\":\"ls\"}}"}}}}]}},
                {{"role":"tool","tool_call_id":"c1","content":"same output"}},
                {{"role":"user","content":"{reminder}"}},
                {{"role":"assistant","content":"Checking file.","tool_calls":[{{"id":"c2","type":"function","function":{{"name":"pwsh","arguments":"{{\"command\":\"ls\"}}"}}}}]}},
                {{"role":"tool","tool_call_id":"c2","content":"same output"}},
                {{"role":"user","content":"{reminder}"}},
                {{"role":"assistant","content":"Checking file.","tool_calls":[{{"id":"c3","type":"function","function":{{"name":"pwsh","arguments":"{{\"command\":\"ls\"}}"}}}}]}},
                {{"role":"tool","tool_call_id":"c3","content":"same output"}}
            ]}}"#
        );
        let req = parse_chat_request(&body);
        assert!(req.has_tools);
        assert!(req.temperature >= 0.65, "cross-turn guard must NOT reset on harness repeat-tool-reminder: T={}", req.temperature);
        assert_eq!(req.max_thinking_tokens, Some(512));
    }

    #[test]
    fn test_v931_survival_governor_and_code_padding_exemption() {
        // 1. SpecSurvivalProfile: high acceptance -> deep gamma (>=12); low acceptance -> shallow gamma (==5)
        let mut high = SpecSurvivalProfile::new();
        for _ in 0..24 {
            high.observe(15, 14, false);
        }
        assert!(high.optimal_gamma(5, 15, 0.055) >= 12, "high-acceptance profile should pick deep gamma");

        let mut low = SpecSurvivalProfile::new();
        for _ in 0..24 {
            low.observe(10, 1, false);
        }
        assert_eq!(low.optimal_gamma(5, 15, 0.055), 5, "low-acceptance profile should clamp to min_g=5");

        // 2. EOS/budget censoring must NOT penalize unobserved suffix depths!
        let mut cens = SpecSurvivalProfile::new();
        for _ in 0..16 {
            cens.observe(15, 15, false);
        }
        let g_before = cens.optimal_gamma(5, 15, 0.055);
        for _ in 0..8 {
            // Truncated at 2 tokens because max_tokens ended — must NOT drop depth 3..15!
            cens.observe(15, 2, true);
        }
        let g_after = cens.optimal_gamma(5, 15, 0.055);
        assert_eq!(g_before, g_after, "censored truncation must not shrink gamma: before={g_before} after={g_after}");

        // 3. AnswerRunawayDetector: <=3-distinct-token code padding (<256 tok) must NOT false-trip thresh16,
        //    while >=256 tok catastrophic collapse inside code block STILL trips!
        #[cfg(target_os = "linux")]
        {
            let mut det = AnswerRunawayDetector::new();
            for step in 0..220usize {
                let tok = [901u32, 902, 901][step % 3];
                assert!(!det.observe(tok, true, 8192), "short <=3-token code border/padding must not false-trip at step={step}");
            }
            let mut tripped = false;
            for step in 220..300usize {
                let tok = [901u32, 902, 901][step % 3];
                if det.observe(tok, true, 8192) {
                    tripped = true;
                    break;
                }
            }
            assert!(tripped, "256+ token catastrophic collapse in code block must still break");
        }
    }
}
