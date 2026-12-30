//! Render mode by measured time: Mesa's tu_autotune PROFILED algorithm (src/freedreno/vulkan/tu_autotune.cc, profiled_algo and
//! adaptive_average). Each render pass that could run either way keeps the times of both modes; the slower one is tried ever less often and
//! no more once the difference is large and lasting.

use std::collections::HashMap;

const PROBABILITY_MAX: u32 = 100;
const PROBABILITY_MID: u32 = 50;
const PREFER_SYSMEM: u32 = 80;
const PREFER_GMEM: u32 = 20;
const MIN_PROFILE_DURATION_COUNT: u32 = 5;
const MIN_LOCK_DURATION_COUNT: u32 = 15;
/// 1 ms of the 19.2 MHz always-on counter.
const MIN_LOCK_THRESHOLD: f64 = 19_200.0;
const LOCK_PERCENT_DIFF: f64 = 30.0;
const LOCK_TIME_WINDOW_NS: u64 = 30_000_000_000;
/// Histories unused for this long go (tu_autotune.cc reap_old_rp_histories).
const MAX_AGE_NS: u64 = 5_000_000_000;

pub const SYSMEM: u32 = 0;
pub const GMEM: u32 = 1;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RpTuneChoice {
    pub sig: u64,
    pub mode: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RpTuneEntry {
    pub sig: u64,
    pub mode: u32,
    pub start_slot: u32,
    pub end_slot: u32,
    pub reserved: u32,
}

#[derive(Default)]
struct AdaptiveAverage {
    slow: Option<f64>,
    fast: Option<f64>,
    count: u32,
}

impl AdaptiveAverage {
    fn add(&mut self, v: f64) {
        let ema = |old: Option<f64>, alpha: f64| Some(old.map_or(v, |o| (1.0 - alpha) * o + alpha * v));
        self.slow = ema(self.slow, 0.1);
        self.fast = ema(self.fast, 0.5);
        self.count += 1;
    }

    fn get(&self) -> f64 {
        let (Some(s), Some(f)) = (self.slow, self.fast) else {
            return 0.0;
        };
        if (f - s).abs() / s < 0.3 { f } else { s + (f - s) * 0.3 }
    }
}

struct History {
    sysmem: AdaptiveAverage,
    gmem: AdaptiveAverage,
    probability: u32,
    should_reset: bool,
    locked: bool,
    sysmem_winning: bool,
    winning_since: u64,
    last_use: u64,
    seed: [u64; 2],
}

impl History {
    fn new(sig: u64, now: u64) -> Self {
        Self {
            sysmem: AdaptiveAverage::default(),
            gmem: AdaptiveAverage::default(),
            probability: PROBABILITY_MID,
            should_reset: false,
            locked: false,
            sysmem_winning: false,
            winning_since: 0,
            last_use: now,
            seed: [0x3bff_b839_78e2_4f88, sig],
        }
    }

    /// util/rand_xor.c rand_xorshift128plus
    fn random(&mut self) -> u64 {
        let (mut s1, s0) = (self.seed[0], self.seed[1]);
        self.seed[0] = s0;
        s1 ^= s1 << 23;
        self.seed[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5);
        self.seed[1].wrapping_add(s0)
    }

    fn update(&mut self, now: u64) {
        if self.locked {
            return;
        }
        let mut p = self.probability;
        if self.sysmem.count < MIN_PROFILE_DURATION_COUNT || self.gmem.count < MIN_PROFILE_DURATION_COUNT {
            p = if self.sysmem.count < self.gmem.count { PREFER_SYSMEM } else { PREFER_GMEM };
            self.should_reset = true;
        } else {
            if self.should_reset {
                p = PROBABILITY_MID;
                self.should_reset = false;
            }
            let (s, g) = (self.sysmem.get(), self.gmem.get());
            if g < s {
                if p > 5 && p <= 95 {
                    p = p.saturating_sub(5).max(5);
                } else if p > 1 {
                    p -= 1;
                }
            } else if s < g {
                if (5..95).contains(&p) {
                    p = (p + 5).min(95);
                } else if p < 99 {
                    p += 1;
                }
            }
            let winning = s < g;
            if self.winning_since == 0 || winning != self.sysmem_winning {
                self.winning_since = now;
                self.sysmem_winning = winning;
            }
            let (min, max) = (s.min(g), s.max(g));
            if (p == 99 || p == 1)
                && self.sysmem.count >= MIN_LOCK_DURATION_COUNT
                && self.gmem.count >= MIN_LOCK_DURATION_COUNT
                && max >= MIN_LOCK_THRESHOLD
                && min > 0.0
                && 100.0 * (max - min) / min >= LOCK_PERCENT_DIFF
                && now.saturating_sub(self.winning_since) >= LOCK_TIME_WINDOW_NS
            {
                p = if g < s { 0 } else { PROBABILITY_MAX };
                self.locked = true;
            }
        }
        self.probability = p;
    }
}

#[derive(Default)]
pub struct RpAutotune {
    histories: HashMap<u64, History>,
    reaped: u64,
}

impl RpAutotune {
    pub fn active(&self) -> bool {
        !self.histories.is_empty()
    }

    /// A pass that may run in either mode was recorded.
    pub fn seen(&mut self, sig: u64, now: u64) {
        self.histories.entry(sig).or_insert_with(|| History::new(sig, now)).last_use = now;
        if now.saturating_sub(self.reaped) > 1_000_000_000 {
            self.reaped = now;
            self.histories.retain(|_, h| now.saturating_sub(h.last_use) < MAX_AGE_NS);
        }
    }

    pub fn record(&mut self, sig: u64, mode: u32, ticks: u64, now: u64) {
        if let Some(h) = self.histories.get_mut(&sig) {
            if mode == SYSMEM { &mut h.sysmem } else { &mut h.gmem }.add(ticks as f64);
            h.update(now);
        }
    }

    /// The mode of every known pass for the next submission.
    pub fn choose(&mut self, out: &mut [RpTuneChoice; 64]) -> u32 {
        let mut n = 0;
        for (sig, h) in &mut self.histories {
            if n == out.len() {
                break;
            }
            let p = u64::from(h.probability);
            let sysmem = h.random() % u64::from(PROBABILITY_MAX) < p;
            out[n] = RpTuneChoice { sig: *sig, mode: if sysmem { SYSMEM } else { GMEM }, reserved: 0 };
            n += 1;
        }
        n as u32
    }

    pub fn log(&self) -> String {
        let mut v: Vec<_> = self.histories.iter().filter(|(_, h)| h.sysmem.count + h.gmem.count > 0).collect();
        v.sort_by(|a, b| b.1.sysmem.get().max(b.1.gmem.get()).total_cmp(&a.1.sysmem.get().max(a.1.gmem.get())));
        v.iter()
            .take(6)
            .map(|(s, h)| {
                format!(
                    " {:08x}:sys {:.0}us/{} gmem {:.0}us/{} p{}{}",
                    *s >> 32,
                    h.sysmem.get() / 19.2,
                    h.sysmem.count,
                    h.gmem.get() / 19.2,
                    h.gmem.count,
                    h.probability,
                    if h.locked { "L" } else { "" }
                )
            })
            .collect()
    }
}
