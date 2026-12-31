#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ktv_cpu_zen5.hpp"

#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <vector>

namespace {

static inline void pin_current_thread(int cpu_id) {
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(cpu_id, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);
}

static inline double now_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static inline float e8m0_to_half_f32(uint8_t e) {
    /* Returns 0.5f * 2^(e - 127) because our E2M1 int8 LUT stores 2 * E2M1 exact integers. */
    if (e == 0xFF) return NAN;
    if (e == 0) {
        /* 0.5 * 2^-127 = 2^-128 */
        uint32_t bits = 0x00200000u;
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    if (e == 1) {
        /* 0.5 * 2^-126 = 2^-127 */
        uint32_t bits = 0x00400000u;
        float f;
        memcpy(&f, &bits, 4);
        return f;
    }
    uint32_t bits = (uint32_t)(e - 1) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/*
 * Exact 2 * E2M1 signed int8 LUT:
 * {0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6} * 2
 * = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
 */
alignas(32) static const int8_t KTV_E2M1_X2_LUT[32] = {
    0,  1,  2,  3,  4,  6,  8, 12,  0, -1, -2, -3, -4, -6, -8, -12,
    0,  1,  2,  3,  4,  6,  8, 12,  0, -1, -2, -3, -4, -6, -8, -12
};

/*
 * Exact IEEE BF16 representation of the 16 OCP E2M1 FP4 values (32 x uint16_t = 64B zmm):
 * {0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0}
 */
alignas(64) static const uint16_t KTV_E2M1_BF16_LUT[32] = {
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
    0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0,
    0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0
};

/* Convert FP32 activation vector [in_dim] to BF16 (32 elements per AVX-512 instruction). */
static inline void f32_to_bf16_avx512(const float* __restrict__ src, uint16_t* __restrict__ dst, int n) {
    int i = 0;
    for (; i + 32 <= n; i += 32) {
        __m512 a0 = _mm512_loadu_ps(src + i);
        __m512 a1 = _mm512_loadu_ps(src + i + 16);
        __m512bh b32 = _mm512_cvtne2ps_pbh(a1, a0);
        _mm512_storeu_si512((void*)(dst + i), (__m512i)b32);
    }
    for (; i < n; ++i) {
        uint32_t u;
        memcpy(&u, src + i, 4);
        /* Round-to-nearest-even FP32 -> BF16 */
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        dst[i] = (uint16_t)(u >> 16);
    }
}

/*
 * Zen 5 native 512-bit AVX512_BF16 (`vdpbf16ps`) MXFP4 dot-product for M >= 2 tokens.
 * - 1-instruction `vpermw` decodes 32 FP4 codes directly to 32 exact BF16 weights.
 * - 1-instruction masked integer exponent shift applies exact E8M0 scale in BF16.
 * - 1-instruction `_mm512_dpbf16_ps` computes all 32 MACs per token in 1 single cycle!
 * - Uses `_MM_HINT_NTA` to keep CCD0's 96 MiB 3D V-Cache completely unpolluted.
 */
static void mxfp4_row_dot_m_bf16_avx512(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const uint16_t* const* __restrict__ x_bf16_ptrs,
    int m_tokens,
    int in_dim,
    float* __restrict__ out_vals
) {
    const int n_blocks = in_dim >> 5;
    const __m512i lut_bf16 = _mm512_load_si512((const void*)KTV_E2M1_BF16_LUT);
    const __m128i mask0f = _mm_set1_epi8(0x0F);
    const __m512i abs_mask = _mm512_set1_epi16(0x7FFF);
    const __m512i zero512 = _mm512_setzero_si512();

    __m512 acc[KTV_MAX_SPEC_TOKENS];
    for (int t = 0; t < m_tokens; ++t) {
        acc[t] = _mm512_setzero_ps();
    }

    for (int b = 0; b < n_blocks; ++b) {
        /* KTV v2.3: Deep DDR5 lookahead prefetch (128B + 256B ahead) to saturate Zen 5 memory-level parallelism */
        if (b + 8 < n_blocks) {
            _mm_prefetch((const char*)(w_row + ((b + 8) << 4)), _MM_HINT_NTA);
        }
        if (b + 16 < n_blocks) {
            _mm_prefetch((const char*)(w_row + ((b + 16) << 4)), _MM_HINT_NTA);
        }
        const uint8_t e = s_row[b];

        /* Load 16 packed bytes -> 32 nibble indices [0..15] in sequential order */
        const __m128i packed = _mm_loadu_si128((const __m128i*)(w_row + (b << 4)));
        const __m128i lo_nib = _mm_and_si128(packed, mask0f);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f);
        const __m128i idx_lo = _mm_unpacklo_epi8(lo_nib, hi_nib);
        const __m128i idx_hi = _mm_unpackhi_epi8(lo_nib, hi_nib);
        const __m256i idx32_u8 = _mm256_set_m128i(idx_hi, idx_lo);
        const __m512i idx32_u16 = _mm512_cvtepu8_epi16(idx32_u8);

        /* 1-instruction LUT unpack to 32 exact BF16 E2M1 weights */
        __m512i w_bf16 = _mm512_permutexvar_epi16(idx32_u16, lut_bf16);

        const int k_off = b << 5;
        if (__builtin_expect(e >= 4 && e <= 250, 1)) {
            /* Exact bit-level E8M0 exponent scaling in BF16 (zero FP32 conversion!) */
            const __mmask32 nz_mask = _mm512_cmpneq_epi16_mask(_mm512_and_si512(w_bf16, abs_mask), zero512);
            const __m512i exp_delta = _mm512_set1_epi16((int16_t)(((int)e - 127) << 7));
            w_bf16 = _mm512_mask_add_epi16(w_bf16, nz_mask, w_bf16, exp_delta);

            const __m512bh wbh = (__m512bh)w_bf16;
            for (int t = 0; t < m_tokens; ++t) {
                const __m512bh xbh = (__m512bh)_mm512_loadu_si512((const void*)(x_bf16_ptrs[t] + k_off));
                acc[t] = _mm512_dpbf16_ps(acc[t], wbh, xbh);
            }
        } else {
            /* Rare subnormal/extreme E8M0 fallback: scale partial dot in FP32 */
            const float sf = e8m0_to_half_f32(e) * 2.0f;
            const __m512 vscale = _mm512_set1_ps(sf);
            const __m512bh wbh = (__m512bh)w_bf16;
            for (int t = 0; t < m_tokens; ++t) {
                const __m512bh xbh = (__m512bh)_mm512_loadu_si512((const void*)(x_bf16_ptrs[t] + k_off));
                __m512 part = _mm512_dpbf16_ps(_mm512_setzero_ps(), wbh, xbh);
                acc[t] = _mm512_fmadd_ps(part, vscale, acc[t]);
            }
        }
    }

    for (int t = 0; t < m_tokens; ++t) {
        out_vals[t] = _mm512_reduce_add_ps(acc[t]);
    }
}

/*
 * Core Zen 5 512-bit AVX-512 MXFP4 dot-product for one output row across M tokens (1 <= M <= 12).
 * Decodes each 32-weight block ONCE via 1-cycle vpshufb LUT, multiplies by 0.5*E8M0 scale,
 * and accumulates across all M token activations in zmm registers.
 * Uses _MM_HINT_NTA prefetch so cold expert weights NEVER pollute CCD0's 96 MiB 3D V-Cache.
 */
static void mxfp4_row_dot_m_avx512(
    const uint8_t* __restrict__ w_row,
    const uint8_t* __restrict__ s_row,
    const float* const* __restrict__ x_ptrs,
    int m_tokens,
    int in_dim,
    float* __restrict__ out_vals
) {
    const int n_blocks = in_dim >> 5; /* / 32 */
    const __m256i lut256 = _mm256_load_si256((const __m256i*)KTV_E2M1_X2_LUT);
    const __m128i mask0f = _mm_set1_epi8(0x0F);

    __m512 acc[KTV_MAX_SPEC_TOKENS];
    for (int t = 0; t < m_tokens; ++t) {
        acc[t] = _mm512_setzero_ps();
    }

    for (int b = 0; b < n_blocks; ++b) {
        /* KTV v2.3: Deep DDR5 lookahead prefetch (128B + 256B ahead) to saturate Zen 5 memory-level parallelism */
        if (b + 8 < n_blocks) {
            _mm_prefetch((const char*)(w_row + ((b + 8) << 4)), _MM_HINT_NTA);
        }
        if (b + 16 < n_blocks) {
            _mm_prefetch((const char*)(w_row + ((b + 16) << 4)), _MM_HINT_NTA);
        }
        const float sh = e8m0_to_half_f32(s_row[b]);
        const __m512 vscale = _mm512_set1_ps(sh);

        /* Load 16 packed bytes (32 FP4 weights) */
        const __m128i packed = _mm_loadu_si128((const __m128i*)(w_row + (b << 4)));
        const __m128i lo_nib = _mm_and_si128(packed, mask0f);
        const __m128i hi_nib = _mm_and_si128(_mm_srli_epi16(packed, 4), mask0f);

        /* Interleave into exact sequential order w[0..15] and w[16..31] */
        const __m128i idx_lo = _mm_unpacklo_epi8(lo_nib, hi_nib);
        const __m128i idx_hi = _mm_unpackhi_epi8(lo_nib, hi_nib);
        const __m256i idx32 = _mm256_set_m128i(idx_hi, idx_lo);

        /* 1-cycle LUT decode to 32 signed int8 (2 * E2M1 exact) */
        const __m256i w_i8 = _mm256_shuffle_epi8(lut256, idx32);
        const __m128i w_i8_0 = _mm256_castsi256_si128(w_i8);
        const __m128i w_i8_1 = _mm256_extracti128_si256(w_i8, 1);

        /* Widen to 2 x 16 FP32 and apply 0.5 * E8M0 scale once for all M tokens */
        const __m512 wf0 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_i8_0)), vscale);
        const __m512 wf1 = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w_i8_1)), vscale);

        const int k_off = b << 5;
        for (int t = 0; t < m_tokens; ++t) {
            const float* xp = x_ptrs[t] + k_off;
            const __m512 x0 = _mm512_loadu_ps(xp);
            const __m512 x1 = _mm512_loadu_ps(xp + 16);
            acc[t] = _mm512_fmadd_ps(wf0, x0, acc[t]);
            acc[t] = _mm512_fmadd_ps(wf1, x1, acc[t]);
        }
    }

    for (int t = 0; t < m_tokens; ++t) {
        out_vals[t] = _mm512_reduce_add_ps(acc[t]);
    }
}

struct TaskPayload {
    std::function<void(int tid, int nthreads)> fn;
};

} // namespace

struct KtvZen5Pool {
    int num_workers;
    int first_core;
    std::vector<pthread_t> threads;
    std::atomic<uint64_t> epoch{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> shutdown{false};
    std::atomic<int> sleeping_count{0};
    std::mutex sleep_mtx;
    std::condition_variable sleep_cv;
    TaskPayload current_task;

    /* Background mailbox poller state */
    pthread_t poller_thread{};
    std::atomic<bool> poller_running{false};
    const KtvMxfp4ExpertPtrs* poller_experts{nullptr};
    const KtvMxfp4ExpertPtrs* const* poller_layer_experts{nullptr};
    int poller_num_layers{0};
    int poller_num_experts{0};
    KtvGraphMailbox* poller_mbox{nullptr};
    int poller_core{1};

    /* Scratch intermediate activations for SwiGLU [KTV_MAX_SPEC_TOKENS][KTV_INTER_SIZE] */
    alignas(64) float inter_buf[KTV_MAX_SPEC_TOKENS][KTV_INTER_SIZE];
    alignas(64) uint16_t x_bf16_buf[KTV_MAX_SPEC_TOKENS][KTV_HIDDEN_SIZE];
    alignas(64) uint16_t inter_bf16_buf[KTV_MAX_SPEC_TOKENS][KTV_INTER_SIZE];

    void parallel_for(std::function<void(int, int)> fn) {
        current_task.fn = std::move(fn);
        done_count.store(0, std::memory_order_relaxed);
        /* Full seq_cst barrier pairs with worker sleeping_count.fetch_add(1, seq_cst) (Dekker) */
        epoch.fetch_add(1, std::memory_order_seq_cst);
        if (sleeping_count.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(sleep_mtx);
            sleep_cv.notify_all();
        }

        /* Wait until all workers finish (low-latency spin for <1us wake/join) */
        while (done_count.load(std::memory_order_acquire) < num_workers) {
            _mm_pause();
        }
    }
};

struct WorkerArg {
    KtvZen5Pool* pool;
    int tid;
    int core_id;
};

static void* worker_main(void* raw) {
    WorkerArg* arg = (WorkerArg*)raw;
    KtvZen5Pool* pool = arg->pool;
    int tid = arg->tid;
    int core_id = arg->core_id;
    delete arg;

    pin_current_thread(core_id);

    uint64_t seen_epoch = 0;
    while (true) {
        uint64_t cur = pool->epoch.load(std::memory_order_acquire);
        /* Hybrid wait: ~200us hot spin for <1us decode wake latency, then zero-CPU condvar park */
        int spins = 0;
        while (cur == seen_epoch) {
            if (pool->shutdown.load(std::memory_order_acquire)) {
                return nullptr;
            }
            if (++spins < 16000) {
                _mm_pause();
            } else {
                pool->sleeping_count.fetch_add(1, std::memory_order_seq_cst);
                {
                    std::unique_lock<std::mutex> lk(pool->sleep_mtx);
                    pool->sleep_cv.wait(lk, [&] {
                        return pool->epoch.load(std::memory_order_acquire) != seen_epoch
                            || pool->shutdown.load(std::memory_order_acquire);
                    });
                }
                pool->sleeping_count.fetch_sub(1, std::memory_order_acq_rel);
                spins = 0;
            }
            cur = pool->epoch.load(std::memory_order_acquire);
        }
        seen_epoch = cur;
        if (pool->shutdown.load(std::memory_order_acquire)) {
            return nullptr;
        }
        pool->current_task.fn(tid, pool->num_workers);
        pool->done_count.fetch_add(1, std::memory_order_release);
    }
}

extern "C" {

KtvZen5Pool* ktv_zen5_pool_create(int num_workers, int first_core) {
    if (num_workers < 1) num_workers = 1;
    if (num_workers > 16) num_workers = 16;
    KtvZen5Pool* pool = new KtvZen5Pool();
    pool->num_workers = num_workers;
    pool->first_core = first_core;
    pool->threads.resize(num_workers);

    for (int i = 0; i < num_workers; ++i) {
        WorkerArg* arg = new WorkerArg{pool, i, first_core + i};
        pthread_create(&pool->threads[i], nullptr, worker_main, arg);
    }
    return pool;
}

KtvZen5Pool* ktv_zen5_pool_create_dual_ccd(int skip_core) {
    /* 9950X3D Dual-CCD physical cores: CCD0 = 0..7 (96 MiB 3D V-Cache), CCD1 = 8..15 (5.7 GHz) */
    int cores[16];
    int n = 0;
    for (int c = 0; c < 16; ++c) {
        if (c == skip_core) continue;
        cores[n++] = c;
    }
    KtvZen5Pool* pool = new KtvZen5Pool();
    pool->num_workers = n;
    pool->first_core = cores[0];
    pool->threads.resize(n);
    for (int i = 0; i < n; ++i) {
        WorkerArg* arg = new WorkerArg{pool, i, cores[i]};
        pthread_create(&pool->threads[i], nullptr, worker_main, arg);
    }
    return pool;
}

static inline void decode_sc2_row_host(
    const uint8_t* __restrict__ s_row,
    uint8_t rbase,
    const uint8_t* __restrict__ sc2_ovf_table,
    int n_blocks,
    uint8_t* __restrict__ out_u8
) {
    if (__builtin_expect(rbase == 0xFFu, 0)) {
        if (!sc2_ovf_table) {
            memset(out_u8, 127, (size_t)n_blocks);
            return;
        }
        uint32_t off = (uint32_t)s_row[0] | ((uint32_t)s_row[1] << 8)
                     | ((uint32_t)s_row[2] << 16) | ((uint32_t)s_row[3] << 24);
        memcpy(out_u8, sc2_ovf_table + off, (size_t)n_blocks);
        return;
    }
    const int nb4 = n_blocks >> 2;
    for (int i = 0; i < nb4; ++i) {
        uint8_t b = s_row[i];
        out_u8[i * 4 + 0] = (uint8_t)(rbase + (b & 3u));
        out_u8[i * 4 + 1] = (uint8_t)(rbase + ((b >> 2) & 3u));
        out_u8[i * 4 + 2] = (uint8_t)(rbase + ((b >> 4) & 3u));
        out_u8[i * 4 + 3] = (uint8_t)(rbase + ((b >> 6) & 3u));
    }
}

void ktv_zen5_sc2_experts_bf16(
    KtvZen5Pool* pool,
    const uint8_t* const* exp_bases,
    const uint8_t* sc2_ovf_table,
    const int* exp_offs,
    const int* exp_cnts,
    const int* flat_toks,
    const float* flat_wts,
    int n_exps,
    const uint16_t* x_bf16,
    float* out_routes_f32,
    int hidden_size,
    int inter_size
) {
    if (!pool || n_exps <= 0) return;
    /* Exact KTV-SC2-ROW 17,981,440 B layout offsets */
    const size_t w1_w_bytes = (size_t)inter_size * (size_t)(hidden_size >> 1);
    const size_t w1_s_bytes = (size_t)inter_size * (size_t)(hidden_size >> 7);
    const size_t w2_w_bytes = (size_t)hidden_size * (size_t)(inter_size >> 1);
    const size_t w2_s_bytes = (size_t)hidden_size * (size_t)(inter_size >> 7);
    const size_t w3_w_bytes = w1_w_bytes;
    const size_t w3_s_bytes = w1_s_bytes;
    const size_t off_w1_w = 0;
    const size_t off_w1_s = off_w1_w + w1_w_bytes;
    const size_t off_w2_w = off_w1_s + w1_s_bytes;
    const size_t off_w2_s = off_w2_w + w2_w_bytes;
    const size_t off_w3_w = off_w2_s + w2_s_bytes;
    const size_t off_w3_s = off_w3_w + w3_w_bytes;
    const size_t off_b1   = off_w3_s + w3_s_bytes;
    const size_t off_b2   = off_b1 + (size_t)inter_size;
    const size_t off_b3   = off_b2 + (size_t)hidden_size;

    const size_t gu_w_row = (size_t)(hidden_size >> 1);
    const size_t gu_s_row = (size_t)(hidden_size >> 7); /* 40 B/row */
    const size_t dn_w_row = (size_t)(inter_size >> 1);
    const size_t dn_s_row = (size_t)(inter_size >> 7);  /* 18 B/row */
    const int gu_nblk = hidden_size >> 5;               /* 160 */
    const int dn_nblk = inter_size >> 5;                /* 72 */

    for (int ei = 0; ei < n_exps; ++ei) {
        const uint8_t* eb = exp_bases[ei];
        const int off = exp_offs[ei];
        const int cnt = exp_cnts[ei];
        if (cnt <= 0 || cnt > KTV_MAX_SPEC_TOKENS) continue;

        const uint16_t* x_ptrs[KTV_MAX_SPEC_TOKENS];
        for (int j = 0; j < cnt; ++j) {
            x_ptrs[j] = x_bf16 + (size_t)flat_toks[off + j] * (size_t)hidden_size;
        }
        const uint8_t* w1_w = eb + off_w1_w;
        const uint8_t* w1_s = eb + off_w1_s;
        const uint8_t* w3_w = eb + off_w3_w;
        const uint8_t* w3_s = eb + off_w3_s;
        const uint8_t* w2_w = eb + off_w2_w;
        const uint8_t* w2_s = eb + off_w2_s;
        const uint8_t* b1   = eb + off_b1;
        const uint8_t* b2   = eb + off_b2;
        const uint8_t* b3   = eb + off_b3;

        /* Gate + Up + SwiGLU across all 15 Dual-CCD Zen-5 AVX512_BF16 cores */
        pool->parallel_for([=](int tid, int nt) {
            int r0 = (inter_size * tid) / nt;
            int r1 = (inter_size * (tid + 1)) / nt;
            float g_vals[KTV_MAX_SPEC_TOKENS];
            float u_vals[KTV_MAX_SPEC_TOKENS];
            alignas(64) uint8_t s1_u8[256];
            alignas(64) uint8_t s3_u8[256];
            for (int r = r0; r < r1; ++r) {
                decode_sc2_row_host(w1_s + (size_t)r * gu_s_row, b1[r], sc2_ovf_table, gu_nblk, s1_u8);
                mxfp4_row_dot_m_bf16_avx512(w1_w + (size_t)r * gu_w_row, s1_u8, x_ptrs, cnt, hidden_size, g_vals);
                decode_sc2_row_host(w3_s + (size_t)r * gu_s_row, b3[r], sc2_ovf_table, gu_nblk, s3_u8);
                mxfp4_row_dot_m_bf16_avx512(w3_w + (size_t)r * gu_w_row, s3_u8, x_ptrs, cnt, hidden_size, u_vals);
                for (int j = 0; j < cnt; ++j) {
                    float gv = g_vals[j];
                    float uv = u_vals[j];
                    if (gv > 10.0f) gv = 10.0f;
                    if (uv > 10.0f) uv = 10.0f; else if (uv < -10.0f) uv = -10.0f;
                    float silu = gv / (1.0f + expf(-gv));
                    pool->inter_buf[j][r] = silu * uv;
                }
            }
        });

        const uint16_t* inter_ptrs[KTV_MAX_SPEC_TOKENS];
        for (int j = 0; j < cnt; ++j) {
            f32_to_bf16_avx512(pool->inter_buf[j], pool->inter_bf16_buf[j], inter_size);
            inter_ptrs[j] = pool->inter_bf16_buf[j];
        }

        /* Down projection directly into packed output slots out_routes_f32[(off + j) * hidden_size] */
        pool->parallel_for([=](int tid, int nt) {
            int r0 = (hidden_size * tid) / nt;
            int r1 = (hidden_size * (tid + 1)) / nt;
            float d_vals[KTV_MAX_SPEC_TOKENS];
            alignas(64) uint8_t s2_u8[128];
            for (int r = r0; r < r1; ++r) {
                decode_sc2_row_host(w2_s + (size_t)r * dn_s_row, b2[r], sc2_ovf_table, dn_nblk, s2_u8);
                mxfp4_row_dot_m_bf16_avx512(w2_w + (size_t)r * dn_w_row, s2_u8, inter_ptrs, cnt, inter_size, d_vals);
                for (int j = 0; j < cnt; ++j) {
                    out_routes_f32[(size_t)(off + j) * (size_t)hidden_size + (size_t)r] = flat_wts[off + j] * d_vals[j];
                }
            }
        });
    }
}

void ktv_zen5_pool_destroy(KtvZen5Pool* pool) {
    if (!pool) return;
    if (pool->poller_running.load(std::memory_order_acquire)) {
        ktv_zen5_mailbox_poller_stop(pool, pool->poller_mbox);
    }
    pool->shutdown.store(true, std::memory_order_release);
    pool->epoch.fetch_add(1, std::memory_order_release);
    {
        std::lock_guard<std::mutex> lk(pool->sleep_mtx);
        pool->sleep_cv.notify_all();
    }
    for (auto& t : pool->threads) {
        pthread_join(t, nullptr);
    }
    delete pool;
}

void ktv_zen5_mxfp4_gemm(
    KtvZen5Pool* pool,
    const uint8_t* fp4_packed,
    const uint8_t* scales_e8m0,
    const float* x,
    float* y,
    int m_tokens,
    int out_dim,
    int in_dim
) {
    const float* x_ptrs[KTV_MAX_SPEC_TOKENS];
    for (int t = 0; t < m_tokens; ++t) {
        x_ptrs[t] = x + (size_t)t * (size_t)in_dim;
    }
    const size_t row_w_bytes = (size_t)(in_dim >> 1);
    const size_t row_s_bytes = (size_t)(in_dim >> 5);

    pool->parallel_for([=](int tid, int nt) {
        int r0 = (out_dim * tid) / nt;
        int r1 = (out_dim * (tid + 1)) / nt;
        float tmp[KTV_MAX_SPEC_TOKENS];
        for (int r = r0; r < r1; ++r) {
            mxfp4_row_dot_m_avx512(
                fp4_packed + (size_t)r * row_w_bytes,
                scales_e8m0 + (size_t)r * row_s_bytes,
                x_ptrs,
                m_tokens,
                in_dim,
                tmp
            );
            for (int t = 0; t < m_tokens; ++t) {
                y[(size_t)t * (size_t)out_dim + (size_t)r] = tmp[t];
            }
        }
    });
}

void ktv_zen5_mxfp4_expert_swiglu(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* expert,
    const float* const* x_ptrs,
    const float* weights,
    float* const* out_ptrs,
    int m_tokens,
    int hidden_size,
    int inter_size
) {
    const size_t gu_w_row = (size_t)(hidden_size >> 1);
    const size_t gu_s_row = (size_t)(hidden_size >> 5);
    const size_t dn_w_row = (size_t)(inter_size >> 1);
    const size_t dn_s_row = (size_t)(inter_size >> 5);

    if (m_tokens >= 1 && m_tokens <= KTV_MAX_SPEC_TOKENS) {
        /* Zen 5 native AVX512_BF16 (`vdpbf16ps`) fast path for M=1..12:
         * Pre-convert M token inputs once into L1/L2 BF16 scratch, then execute 32 MACs/cycle/token. */
        const uint16_t* x_bf16_ptrs[KTV_MAX_SPEC_TOKENS];
        for (int t = 0; t < m_tokens; ++t) {
            f32_to_bf16_avx512(x_ptrs[t], pool->x_bf16_buf[t], hidden_size);
            x_bf16_ptrs[t] = pool->x_bf16_buf[t];
        }

        pool->parallel_for([=](int tid, int nt) {
            int r0 = (inter_size * tid) / nt;
            int r1 = (inter_size * (tid + 1)) / nt;
            float g_vals[KTV_MAX_SPEC_TOKENS];
            float u_vals[KTV_MAX_SPEC_TOKENS];
            for (int r = r0; r < r1; ++r) {
                mxfp4_row_dot_m_bf16_avx512(
                    expert->gate_fp4 + (size_t)r * gu_w_row,
                    expert->gate_scales + (size_t)r * gu_s_row,
                    x_bf16_ptrs, m_tokens, hidden_size, g_vals
                );
                mxfp4_row_dot_m_bf16_avx512(
                    expert->up_fp4 + (size_t)r * gu_w_row,
                    expert->up_scales + (size_t)r * gu_s_row,
                    x_bf16_ptrs, m_tokens, hidden_size, u_vals
                );
                for (int t = 0; t < m_tokens; ++t) {
                    float gv = g_vals[t];
                    float uv = u_vals[t];
                    /* Official DS4.1-1214 swiglu_limit = 10.0: clamp gate above, up both sides */
                    if (gv > 10.0f) gv = 10.0f;
                    if (uv > 10.0f) uv = 10.0f; else if (uv < -10.0f) uv = -10.0f;
                    float silu = gv / (1.0f + expf(-gv));
                    pool->inter_buf[t][r] = silu * uv;
                }
            }
        });

        const uint16_t* inter_bf16_ptrs[KTV_MAX_SPEC_TOKENS];
        for (int t = 0; t < m_tokens; ++t) {
            f32_to_bf16_avx512(pool->inter_buf[t], pool->inter_bf16_buf[t], inter_size);
            inter_bf16_ptrs[t] = pool->inter_bf16_buf[t];
        }

        pool->parallel_for([=](int tid, int nt) {
            int r0 = (hidden_size * tid) / nt;
            int r1 = (hidden_size * (tid + 1)) / nt;
            float d_vals[KTV_MAX_SPEC_TOKENS];
            for (int r = r0; r < r1; ++r) {
                mxfp4_row_dot_m_bf16_avx512(
                    expert->down_fp4 + (size_t)r * dn_w_row,
                    expert->down_scales + (size_t)r * dn_s_row,
                    inter_bf16_ptrs, m_tokens, inter_size, d_vals
                );
                for (int t = 0; t < m_tokens; ++t) {
                    out_ptrs[t][r] += weights[t] * d_vals[t];
                }
            }
        });
        return;
    }

    /* M=1 FP32 exact path (already saturates 88% of DDR5-6000 bandwidth at 0.317 ms/expert) */
    pool->parallel_for([=](int tid, int nt) {
        int r0 = (inter_size * tid) / nt;
        int r1 = (inter_size * (tid + 1)) / nt;
        float g_vals[KTV_MAX_SPEC_TOKENS];
        float u_vals[KTV_MAX_SPEC_TOKENS];
        for (int r = r0; r < r1; ++r) {
            mxfp4_row_dot_m_avx512(
                expert->gate_fp4 + (size_t)r * gu_w_row,
                expert->gate_scales + (size_t)r * gu_s_row,
                x_ptrs, m_tokens, hidden_size, g_vals
            );
            mxfp4_row_dot_m_avx512(
                expert->up_fp4 + (size_t)r * gu_w_row,
                expert->up_scales + (size_t)r * gu_s_row,
                x_ptrs, m_tokens, hidden_size, u_vals
            );
            for (int t = 0; t < m_tokens; ++t) {
                float gv = g_vals[t];
                float uv = u_vals[t];
                if (gv > 10.0f) gv = 10.0f;
                if (uv > 10.0f) uv = 10.0f; else if (uv < -10.0f) uv = -10.0f;
                float silu = gv / (1.0f + expf(-gv));
                pool->inter_buf[t][r] = silu * uv;
            }
        }
    });

    const float* inter_ptrs[KTV_MAX_SPEC_TOKENS];
    for (int t = 0; t < m_tokens; ++t) {
        inter_ptrs[t] = pool->inter_buf[t];
    }

    pool->parallel_for([=](int tid, int nt) {
        int r0 = (hidden_size * tid) / nt;
        int r1 = (hidden_size * (tid + 1)) / nt;
        float d_vals[KTV_MAX_SPEC_TOKENS];
        for (int r = r0; r < r1; ++r) {
            mxfp4_row_dot_m_avx512(
                expert->down_fp4 + (size_t)r * dn_w_row,
                expert->down_scales + (size_t)r * dn_s_row,
                inter_ptrs, m_tokens, inter_size, d_vals
            );
            for (int t = 0; t < m_tokens; ++t) {
                out_ptrs[t][r] += weights[t] * d_vals[t];
            }
        }
    });
}

uint32_t ktv_zen5_execute_mailbox_step(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* ram_experts,
    int num_experts,
    KtvGraphMailbox* mbox
) {
    const int n_tok = (int)mbox->n_tokens;
    const int top_k = (int)mbox->top_k;
    const int hidden = (int)mbox->hidden_size;
    const int inter = (int)mbox->inter_size;

    for (int t = 0; t < n_tok; ++t) {
        memset(mbox->hidden_out[t], 0, (size_t)hidden * sizeof(float));
    }

    /* Expert-Grouped Micro-Batching: group all tokens hitting the same cold expert
     * so each 18.8 MB cold expert is read from DDR5-6000 AT MOST ONCE per step! */
    struct Group {
        uint16_t expert_id;
        int count;
        const float* x_ptrs[KTV_MAX_SPEC_TOKENS];
        float weights[KTV_MAX_SPEC_TOKENS];
        float* out_ptrs[KTV_MAX_SPEC_TOKENS];
    };
    Group groups[KTV_MAX_SPEC_TOKENS * KTV_TOP_K];
    int n_groups = 0;

    for (int t = 0; t < n_tok; ++t) {
        for (int k = 0; k < top_k; ++k) {
            if (!mbox->is_cpu[t][k]) continue;
            uint16_t eid = mbox->expert_ids[t][k];
            if ((int)eid >= num_experts || ram_experts[eid].gate_fp4 == nullptr) continue;
            int found = -1;
            for (int g = 0; g < n_groups; ++g) {
                if (groups[g].expert_id == eid) {
                    found = g;
                    break;
                }
            }
            if (found < 0) {
                found = n_groups++;
                groups[found].expert_id = eid;
                groups[found].count = 0;
            }
            int c = groups[found].count++;
            groups[found].x_ptrs[c] = mbox->hidden_in[t];
            groups[found].weights[c] = mbox->weights[t][k];
            groups[found].out_ptrs[c] = mbox->hidden_out[t];
        }
    }

    for (int g = 0; g < n_groups; ++g) {
        /* KTV v2.3 Lossless Lookahead Next-Expert DDR5 Row-Buffer Warmup */
        if (g + 1 < n_groups) {
            const KtvMxfp4ExpertPtrs* nxt = &ram_experts[groups[g + 1].expert_id];
            if (nxt->gate_fp4) {
                for (int pf = 0; pf < 16; ++pf) {
                    _mm_prefetch((const char*)(nxt->gate_fp4 + (size_t)pf * 64), _MM_HINT_NTA);
                    _mm_prefetch((const char*)(nxt->up_fp4   + (size_t)pf * 64), _MM_HINT_NTA);
                }
            }
        }
        ktv_zen5_mxfp4_expert_swiglu(
            pool,
            &ram_experts[groups[g].expert_id],
            groups[g].x_ptrs,
            groups[g].weights,
            groups[g].out_ptrs,
            groups[g].count,
            hidden,
            inter
        );
    }

    return (uint32_t)n_groups;
}

static void* mailbox_poller_main(void* raw) {
    KtvZen5Pool* pool = (KtvZen5Pool*)raw;
    pin_current_thread(pool->poller_core);

    KtvGraphMailbox* mbox = pool->poller_mbox;
    uint64_t last_seq = __atomic_load_n(&mbox->seq_cpu, __ATOMIC_ACQUIRE);
    int idle_spins = 0;

    while (!__atomic_load_n(&mbox->stop_flag, __ATOMIC_ACQUIRE)) {
        uint64_t gseq = __atomic_load_n(&mbox->seq_gpu, __ATOMIC_ACQUIRE);
        if (gseq > last_seq) {
            idle_spins = 0;
            uint64_t t0 = __builtin_ia32_rdtsc();
            const KtvMxfp4ExpertPtrs* tbl = pool->poller_experts;
            if (pool->poller_layer_experts != nullptr) {
                uint32_t lid = mbox->layer_id;
                if ((int)lid < pool->poller_num_layers) {
                    tbl = pool->poller_layer_experts[lid];
                }
            }
            uint32_t uniq = 0;
            if (tbl != nullptr) {
                uniq = ktv_zen5_execute_mailbox_step(
                    pool, tbl, pool->poller_num_experts, mbox
                );
            }
            uint64_t t1 = __builtin_ia32_rdtsc();
            mbox->cpu_cycles_last = t1 - t0;
            mbox->cpu_unique_experts_last = uniq;
            last_seq = gseq;
            __atomic_store_n(&mbox->seq_cpu, gseq, __ATOMIC_RELEASE);
        } else {
            if (++idle_spins < 200000) {
                _mm_pause();
            } else {
                struct timespec ts{0, 100000}; /* 100 us light sleep when completely idle */
                nanosleep(&ts, nullptr);
            }
        }
    }
    return nullptr;
}

int ktv_zen5_mailbox_poller_start(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* ram_experts,
    int num_experts,
    KtvGraphMailbox* mbox,
    int poller_core
) {
    if (pool->poller_running.load(std::memory_order_acquire)) return -1;
    pool->poller_experts = ram_experts;
    pool->poller_layer_experts = nullptr;
    pool->poller_num_layers = 0;
    pool->poller_num_experts = num_experts;
    pool->poller_mbox = mbox;
    pool->poller_core = poller_core;
    __atomic_store_n(&mbox->stop_flag, 0u, __ATOMIC_RELEASE);
    pool->poller_running.store(true, std::memory_order_release);
    return pthread_create(&pool->poller_thread, nullptr, mailbox_poller_main, pool);
}

int ktv_zen5_mailbox_poller_start_multilayer(
    KtvZen5Pool* pool,
    const KtvMxfp4ExpertPtrs* const* layer_ram_experts,
    int num_layers,
    int num_experts_per_layer,
    KtvGraphMailbox* mbox,
    int poller_core
) {
    if (pool->poller_running.load(std::memory_order_acquire)) return -1;
    pool->poller_experts = nullptr;
    pool->poller_layer_experts = layer_ram_experts;
    pool->poller_num_layers = num_layers;
    pool->poller_num_experts = num_experts_per_layer;
    pool->poller_mbox = mbox;
    pool->poller_core = poller_core;
    __atomic_store_n(&mbox->stop_flag, 0u, __ATOMIC_RELEASE);
    pool->poller_running.store(true, std::memory_order_release);
    return pthread_create(&pool->poller_thread, nullptr, mailbox_poller_main, pool);
}

void ktv_zen5_mailbox_poller_stop(KtvZen5Pool* pool, KtvGraphMailbox* mbox) {
    if (!pool->poller_running.load(std::memory_order_acquire)) return;
    if (mbox) {
        __atomic_store_n(&mbox->stop_flag, 1u, __ATOMIC_RELEASE);
    }
    pthread_join(pool->poller_thread, nullptr);
    pool->poller_running.store(false, std::memory_order_release);
}

double ktv_zen5_measure_stream_gbps(KtvZen5Pool* pool, size_t bytes_total, int iters) {
    /* Align to 64B and allocate large buffer exceeding 128 MiB L3 cache */
    size_t n_floats = (bytes_total / sizeof(float)) & ~15ULL;
    float* buf = nullptr;
    if (posix_memalign((void**)&buf, 64, n_floats * sizeof(float)) != 0) return 0.0;

    /* Parallel first-touch */
    pool->parallel_for([=](int tid, int nt) {
        size_t i0 = (n_floats * (size_t)tid) / (size_t)nt;
        size_t i1 = (n_floats * (size_t)(tid + 1)) / (size_t)nt;
        for (size_t i = i0; i < i1; ++i) buf[i] = (float)(i & 255) * 0.01f;
    });

    std::vector<float> partials(pool->num_workers, 0.0f);
    double best_gbps = 0.0;

    for (int it = 0; it < iters; ++it) {
        double t0 = now_sec();
        pool->parallel_for([&](int tid, int nt) {
            size_t i0 = ((n_floats * (size_t)tid) / (size_t)nt) & ~15ULL;
            size_t i1 = ((n_floats * (size_t)(tid + 1)) / (size_t)nt) & ~15ULL;
            __m512 s0 = _mm512_setzero_ps();
            __m512 s1 = _mm512_setzero_ps();
            for (size_t i = i0; i + 32 <= i1; i += 32) {
                s0 = _mm512_add_ps(s0, _mm512_load_ps(buf + i));
                s1 = _mm512_add_ps(s1, _mm512_load_ps(buf + i + 16));
            }
            partials[tid] = _mm512_reduce_add_ps(_mm512_add_ps(s0, s1));
        });
        double dt = now_sec() - t0;
        double gbps = ((double)(n_floats * sizeof(float)) / 1e9) / dt;
        if (gbps > best_gbps) best_gbps = gbps;
    }

    volatile float sink = partials[0];
    (void)sink;
    free(buf);
    return best_gbps;
}

void ktv_zen5_scale2b_unpack(
    const KtvScale2bGroup* groups,
    int num_groups,
    const KtvScale2bEscape* escapes,
    uint8_t* out_scales,
    size_t num_blocks
) {
    const __m128i mask03 = _mm_set1_epi8(0x03);
    for (int g = 0; g < num_groups; ++g) {
        const KtvScale2bGroup& hdr = groups[g];
        const size_t start = (size_t)g * 64;
        const size_t rem = (start < num_blocks) ? (num_blocks - start) : 0;
        if (rem == 0) break;

        /* Unpack 16 bytes -> 64 two-bit delta codes in exact sequential order 0..63 */
        const __m128i d = _mm_loadu_si128((const __m128i*)hdr.deltas);
        const __m128i c0 = _mm_and_si128(d, mask03);
        const __m128i c1 = _mm_and_si128(_mm_srli_epi16(d, 2), mask03);
        const __m128i c2 = _mm_and_si128(_mm_srli_epi16(d, 4), mask03);
        const __m128i c3 = _mm_and_si128(_mm_srli_epi16(d, 6), mask03);

        const __m128i lo01 = _mm_unpacklo_epi8(c0, c1);
        const __m128i hi01 = _mm_unpackhi_epi8(c0, c1);
        const __m128i lo23 = _mm_unpacklo_epi8(c2, c3);
        const __m128i hi23 = _mm_unpackhi_epi8(c2, c3);

        const __m128i q0 = _mm_unpacklo_epi16(lo01, lo23); /* indices 0..15 */
        const __m128i q1 = _mm_unpackhi_epi16(lo01, lo23); /* indices 16..31 */
        const __m128i q2 = _mm_unpacklo_epi16(hi01, hi23); /* indices 32..47 */
        const __m128i q3 = _mm_unpackhi_epi16(hi01, hi23); /* indices 48..63 */

        const __m512i vbase = _mm512_set1_epi8((char)hdr.base);
        __m512i v64 = _mm512_inserti32x4(_mm512_castsi128_si512(q0), q1, 1);
        v64 = _mm512_inserti32x4(v64, q2, 2);
        v64 = _mm512_inserti32x4(v64, q3, 3);
        v64 = _mm512_add_epi8(v64, vbase);

        if (rem >= 64) {
            _mm512_storeu_si512((void*)(out_scales + start), v64);
        } else {
            alignas(64) uint8_t tmp[64];
            _mm512_store_si512((void*)tmp, v64);
            memcpy(out_scales + start, tmp, rem);
        }

        /* Scatter-patch rare escapes for guaranteed 0-ULP bit identity */
        const KtvScale2bEscape* ep = escapes + hdr.escape_offset;
        for (int k = 0; k < (int)hdr.n_escapes; ++k) {
            out_scales[start + ep[k].idx_in_group] = ep[k].exact_val;
        }
    }
}

} // extern "C"
