#pragma once
/*
 * KTV v8.0 — 100% Original Blackwell SM120 KTV-VQ4D-10bA-UE4M4 (2.625 bpw) Inference Kernels
 * - All 384/384 experts fit in 166.11 GiB across 2x RTX PRO 6000 (100% ALL-VRAM, ZERO PCIe spill!)
 * - 32-point self-inverse Walsh-Hadamard Transform (WHT_32) fused into activation prep & SwiGLU epilogue (0 extra launches!)
 * - 512-centroid antipodal 4D codebook per layer (4 KiB SMEM LUT -> 1,024 effective centroids, 1-cycle funnel-shift + 1 LDS + 1 XOR!)
 * - UE4M4 positive scale per 64 weights (4-bit mantissa, 0 underflow, 1-cycle FP32 bit-shift decode!)
 */

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace ktv_vq4d {

constexpr int DS_HIDDEN_VQ = 5120;
constexpr int DS_INTER_VQ  = 2304;
constexpr int DS_TOP_K_VQ  = 6;
constexpr int VQ_CB_HALF   = 512;
constexpr int UE4M4_BIAS   = 113;

// KTV v9.1a: Blackwell SM120 Hardware PDL (Programmatic Dependent Launch) primitives (0-ULP, NOP on non-PDL launches!)
__device__ __forceinline__ void d_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;");
#endif
}
__device__ __forceinline__ void d_pdl_signal() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// KTV v9.23: Blackwell SM120 asynchronous 16-byte global -> shared memory pipeline primitives
// Bypasses register file completely (saves 12 prefetch regs/thread + cuts __syncwarp barriers in half!)
__device__ __forceinline__ void d_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(smem_addr), "l"(gmem_ptr) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = __ldcs(reinterpret_cast<const uint4*>(gmem_ptr));
#endif
}
__device__ __forceinline__ void d_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N>
__device__ __forceinline__ void d_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Exact 2.625 bpw per-expert layout (11,612,160 B = 2,835 * 4,096 B exact 4 KiB aligned!)
constexpr size_t VQ_W1_W_BYTES  = (size_t)DS_INTER_VQ  * (DS_HIDDEN_VQ / 64) * 20; // 3,686,400
constexpr size_t VQ_W1_S_BYTES  = (size_t)DS_INTER_VQ  * (DS_HIDDEN_VQ / 64);      //   184,320
constexpr size_t VQ_W2_W_BYTES  = (size_t)DS_HIDDEN_VQ * (DS_INTER_VQ  / 64) * 20; // 3,686,400
constexpr size_t VQ_W2_S_BYTES  = (size_t)DS_HIDDEN_VQ * (DS_INTER_VQ  / 64);      //   184,320
constexpr size_t VQ_W3_W_BYTES  = VQ_W1_W_BYTES;
constexpr size_t VQ_W3_S_BYTES  = VQ_W1_S_BYTES;

constexpr size_t VQ_OFF_W1_W    = 0;
constexpr size_t VQ_OFF_W1_S    = VQ_OFF_W1_W + VQ_W1_W_BYTES;
constexpr size_t VQ_OFF_W2_W    = VQ_OFF_W1_S + VQ_W1_S_BYTES;
constexpr size_t VQ_OFF_W2_S    = VQ_OFF_W2_W + VQ_W2_W_BYTES;
constexpr size_t VQ_OFF_W3_W    = VQ_OFF_W2_S + VQ_W2_S_BYTES;
constexpr size_t VQ_OFF_W3_S    = VQ_OFF_W3_W + VQ_W3_W_BYTES;
constexpr size_t VQ_TOTAL_BYTES = VQ_OFF_W3_S + VQ_W3_S_BYTES; // 11,612,160 B

__device__ __forceinline__ float d_ue4m4_to_f32(uint8_t u) {
    return (u == 0u) ? 0.0f : __int_as_float((UE4M4_BIAS << 23) + ((int)u << 19));
}

__device__ __forceinline__ float d_wht32_warp(float v) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, step);
        v = ((threadIdx.x & step) == 0) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663687f; // 1 / sqrt(32)
}

// Extract 10-bit antipodal code for quad q in [0..15] from 5 packed uint32_t words
__device__ __forceinline__ uint32_t d_vq4d_extract_code10(const uint32_t* w5, int q) {
    int b = q * 10;
    int wi = b >> 5;
    int bo = b & 31;
    if (bo <= 22) {
        return (w5[wi] >> bo) & 0x3FFu;
    } else {
        return __funnelshift_r(w5[wi], w5[wi + 1], bo) & 0x3FFu;
    }
}

// Decode half-quad (2 BF16 weights packed as uint32_t) from 4 KiB SMEM codebook (s_cb32 = 1024 x uint32_t)
__device__ __forceinline__ uint32_t d_vq4d_lookup_bf16x2(const uint32_t* s_cb32, uint32_t code10, int half) {
    uint32_t sgn = (code10 & 0x200u) ? 0x80008000u : 0u;
    return s_cb32[((code10 & 0x1FFu) << 1) | (uint32_t)half] ^ sgn;
}

// KTV v8.5: Full-quad 64-bit LDS.64 lookup (4 BF16 weights = uint2) -> cuts codebook LDS & bank conflicts by 2x via __shfl_xor_sync!
__device__ __forceinline__ uint2 d_vq4d_lookup_bf16x4(const uint2* s_cb64, uint32_t code10) {
    uint32_t sgn = (code10 & 0x200u) ? 0x80008000u : 0u;
    uint2 v = s_cb64[code10 & 0x1FFu];
    v.x ^= sgn; v.y ^= sgn;
    return v;
}

// KTV v8.5: 100% branchless, zero-divergence 8-code extractor from 5 packed uint32_t words (shifts 160-bit word by q_pair*10 once!)
__device__ __forceinline__ void d_vq4d_extract_8_branchless(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, uint32_t w4,
    int sh, uint32_t c[8]
) {
    uint32_t u0 = __funnelshift_r(w0, w1, sh);
    uint32_t u1 = __funnelshift_r(w1, w2, sh);
    uint32_t u2 = __funnelshift_r(w2, w3, sh);
    uint32_t u3 = __funnelshift_r(w3, w4, sh);
    uint32_t u4 = w4 >> sh;
    c[0] = u0 & 0x3FFu;
    c[1] = (u0 >> 20) & 0x3FFu;
    c[2] = (u1 >> 8) & 0x3FFu;
    c[3] = __funnelshift_r(u1, u2, 28) & 0x3FFu;
    c[4] = (u2 >> 16) & 0x3FFu;
    c[5] = (u3 >> 4) & 0x3FFu;
    c[6] = __funnelshift_r(u3, u4, 24) & 0x3FFu;
    c[7] = (u4 >> 12) & 0x3FFu;
}

// Fused F32 -> WHT_32 -> BF16 dual output (replaces k_f32_to_bf16_dual with 0 extra launches!)
// grid = dim3((K/32 + 3)/4, M), block = 128
__global__ void k_f32_to_bf16_wht32_dual(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst0,
    __nv_bfloat16* __restrict__ dst1_opt,
    int M, int K
) {
    int row = blockIdx.y;
    int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= M || blk >= (K >> 5)) return;
    size_t idx = (size_t)row * K + (size_t)blk * 32 + lane;
    __nv_bfloat16 b = __float2bfloat16(d_wht32_warp(src[idx]));
    dst0[idx] = b;
    if (dst1_opt != nullptr) dst1_opt[idx] = b;
}

// KTV v8.4: Fused 1-Read F32 -> Unrotated BF16 (for TP=2 Shared FFN + GPU 1 P2P) + WHT_32-Rotated BF16 (for GPU 0 VQ4D MoE)!
// grid = dim3((K/32 + 3)/4, M), block = 128
__global__ void k_f32_to_bf16_unrot_and_wht32(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_unrot,
    __nv_bfloat16* __restrict__ dst_rot,
    int M, int K
) {
    int row = blockIdx.y;
    int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= M || blk >= (K >> 5)) return;
    size_t idx = (size_t)row * K + (size_t)blk * 32 + lane;
    float v = src[idx];
    dst_unrot[idx] = __float2bfloat16(v);
    dst_rot[idx]   = __float2bfloat16(d_wht32_warp(v));
}

// In-place or out-of-place BF16 -> WHT_32 -> BF16 (for GiantPrefill xnorm rotation!)
// grid = dim3((K/32 + 3)/4, M), block = 128
__global__ void k_bf16_wht32_rows(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int M, int K
) {
    int row = blockIdx.y;
    int blk = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= M || blk >= (K >> 5)) return;
    size_t idx = (size_t)row * K + (size_t)blk * 32 + lane;
    dst[idx] = __float2bfloat16(d_wht32_warp(__bfloat162float(src[idx])));
}

// KTV v8.0 Hot Grouped Gate+Up+SwiGLU + FUSED WHT_32 Epilogue (outputs ALREADY-WHT32-ROTATED BF16 inter_out!)
// Template parameter HotGroupT matches runtime's HotGroupGpu struct!
// grid = dim3(DS_INTER / 64, n_groups), block = 128 (4 warps x 16 rows = 64 rows/CTA)
template <typename HotGroupT, int MAX_SPEC_TOKS>
__global__ void k_vq4d_mma_hot_grouped_gate_up(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint2* __restrict__ layer_cb,        // [512] BF16x4 antipodal codebook (4 KiB!)
    const HotGroupT* __restrict__ groups,
    int n_groups,
    const __nv_bfloat16* __restrict__ X_rot_bf16, // [M, DS_HIDDEN] WHT_32-rotated BF16
    __nv_bfloat16* __restrict__ inter_rot_out,    // [total_asg, DS_INTER] WHT_32-rotated BF16
    const int32_t* __restrict__ d_n_groups = nullptr
) {
    int g_idx = blockIdx.y;
    int ng = (d_n_groups != nullptr) ? *d_n_groups : n_groups;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (g_idx >= ng || row0 >= DS_INTER_VQ) return;

    __shared__ uint16_t s_toks[MAX_SPEC_TOKS];
    __shared__ uint16_t s_vslot, s_cnt, s_ioff;
    __shared__ alignas(16) uint2 s_cb64[VQ_CB_HALF];              // 4 KiB codebook LUT (LDS.64 + shfl_xor -> 2x fewer LDS!)
    __shared__ alignas(16) union {
        uint32_t w[2][4][16][20];                                 // 10 KiB double-buffered weights
        float    swg[16][64];                                     // 4 KiB SwiGLU -> WHT_32 staging (disjoint in time!)
    } sm_u;
    auto& sm_w = sm_u.w;
    auto& s_swg = sm_u.swg;

    // Cooperative load 4 KiB codebook into SMEM (4 uint4 per thread = 128 * 32B = 4 KiB!)
    {
        const uint4* cb_src = (const uint4*)layer_cb;
        uint4* cb_dst = (uint4*)s_cb64;
        cb_dst[threadIdx.x] = cb_src[threadIdx.x];
        cb_dst[threadIdx.x + 128] = cb_src[threadIdx.x + 128];
    }
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_cnt   = groups[g_idx].count;
        s_ioff  = groups[g_idx].inter_off;
    }
    __syncthreads();
    int cnt = s_cnt;
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = groups[g_idx].toks[threadIdx.x];
    __syncthreads();

    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_HIDDEN_VQ / 64) * 20; // 1600 B/row = 100 uint4/row
    constexpr int S_STR = DS_HIDDEN_VQ / 64;        // 80 B/row = 20 uint32/row
    constexpr int N_KTILES = DS_HIDDEN_VQ / 256;    // 20 K-tiles of 256 elements (4 groups of 64!)
    int lg = lane >> 2, lt = lane & 3;
    int r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3; // lr in 0..7, lc in 0..3
    int q_half = lt & 1;
    int sh = (lt >> 1) * 10;

    auto swg_f32 = [](float ga, float ua) -> float {
        if (ga > 10.0f) ga = 10.0f;
        if (ua > 10.0f) ua = 10.0f;
        else if (ua < -10.0f) ua = -10.0f;
        return (ga / (1.0f + expf(-ga))) * ua;
    };

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        int rem = cnt - t0;
        int n0 = (rem < 8) ? rem : 8;
        int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
        int n_tot = n0 + n1;
        int tok_c0 = (lg < n0) ? (int)s_toks[t0 + lg] : (int)s_toks[t0];
        int tok_c1 = (lg < n1) ? (int)s_toks[t0 + 8 + lg] : (int)s_toks[t0];
        const __nv_bfloat16* xc0 = X_rot_bf16 + (size_t)tok_c0 * DS_HIDDEN_VQ;
        const __nv_bfloat16* xc1 = X_rot_bf16 + (size_t)tok_c1 * DS_HIDDEN_VQ;

        auto run_mat = [&](size_t w_off, size_t s_off,
                           float& d0, float& d1, float& d2, float& d3,
                           float& e0, float& e1, float& e2, float& e3) {
            const uint4* wbase = (const uint4*)(eb + w_off + (size_t)row0 * W_STR);
            const uint32_t* sr0 = (const uint32_t*)(eb + s_off + (size_t)r0 * S_STR);
            const uint32_t* sr1 = (const uint32_t*)(eb + s_off + (size_t)r1 * S_STR);
            constexpr int ROW_U4 = W_STR >> 4; // 100 uint4/row
            d0 = d1 = d2 = d3 = 0.0f;
            e0 = e1 = e2 = e3 = 0.0f;

            // Prologue: load kt=0 into stage 0
            ((uint4*)&sm_w[0][wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + lc);
            ((uint4*)&sm_w[0][wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + lc);
            if (lane < 16) ((uint4*)&sm_w[0][wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + 4);
            uint32_t sc0_cur = __ldcs(sr0);
            uint32_t sc1_cur = __ldcs(sr1);
            __syncwarp();

            if (n1 == 0) {
                for (int kt = 0; kt < N_KTILES; ++kt) {
                    int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                    uint4 nv0, nv1, nv2;
                    uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                    if (kt + 1 < N_KTILES) {
                        int ko = (kt + 1) * 5;
                        nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                        nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                        if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                        sc0_nxt = __ldcs(sr0 + kt + 1);
                        sc1_nxt = __ldcs(sr1 + kt + 1);
                    }
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                        float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                        const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                        uint32_t cc[8];
                        d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        int k_base = kt * 256 + grp * 64;
                        #pragma unroll
                        for (int hk = 0; hk < 4; ++hk) {
                            uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                            uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                            uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                            uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                            uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                            uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                            uint32_t a0 = q_half ? ot_lo : my_lo;
                            uint32_t a1 = q_half ? my_lo : ot_lo;
                            uint32_t a2 = q_half ? ot_hi : my_hi;
                            uint32_t a3 = q_half ? my_hi : ot_hi;
                            const uint32_t* xb0 = (const uint32_t*)(xc0 + k_base + hk * 16);
                            uint32_t b0 = __ldg(xb0 + lt), b1 = __ldg(xb0 + 4 + lt);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                            );
                        }
                        d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                        d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                    }
                    if (kt + 1 < N_KTILES) {
                        ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                        ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                        if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                        sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                        __syncwarp();
                    }
                }
            } else {
                for (int kt = 0; kt < N_KTILES; ++kt) {
                    int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                    uint4 nv0, nv1, nv2;
                    uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                    if (kt + 1 < N_KTILES) {
                        int ko = (kt + 1) * 5;
                        nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                        nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                        if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                        sc0_nxt = __ldcs(sr0 + kt + 1);
                        sc1_nxt = __ldcs(sr1 + kt + 1);
                    }
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                        float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                        const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                        uint32_t cc[8];
                        d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                        int k_base = kt * 256 + grp * 64;
                        #pragma unroll
                        for (int hk = 0; hk < 4; ++hk) {
                            uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                            uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                            uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                            uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                            uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                            uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                            uint32_t a0 = q_half ? ot_lo : my_lo;
                            uint32_t a1 = q_half ? my_lo : ot_lo;
                            uint32_t a2 = q_half ? ot_hi : my_hi;
                            uint32_t a3 = q_half ? my_hi : ot_hi;
                            const uint32_t* xb0 = (const uint32_t*)(xc0 + k_base + hk * 16);
                            uint32_t b0 = __ldg(xb0 + lt), b1 = __ldg(xb0 + 4 + lt);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                            );
                            const uint32_t* xb1 = (const uint32_t*)(xc1 + k_base + hk * 16);
                            uint32_t c0 = __ldg(xb1 + lt), c1 = __ldg(xb1 + 4 + lt);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0), "r"(c1)
                            );
                        }
                        d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                        d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                        e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1);
                        e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3);
                    }
                    if (kt + 1 < N_KTILES) {
                        ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                        ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                        if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                        sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                        __syncwarp();
                    }
                }
            }
        };

        float g0, g1, g2, g3, g4, g5, g6, g7;
        float u0, u1, u2, u3, u4, u5, u6, u7;
        run_mat(VQ_OFF_W1_W, VQ_OFF_W1_S, g0, g1, g2, g3, g4, g5, g6, g7);
        run_mat(VQ_OFF_W3_W, VQ_OFF_W3_S, u0, u1, u2, u3, u4, u5, u6, u7);
        __syncthreads(); // Ensure all warps finish reading sm_u.w before writing sm_u.swg!

        // Stage SwiGLU [n_tot, 64] into SMEM, apply exact WHT_32 across both 32-element sub-blocks, store BF16!
        int loc_r0 = wid * 16 + lg;
        int loc_r1 = loc_r0 + 8;
        int c0 = lt * 2, c1 = lt * 2 + 1;
        if (c0 < n0) { s_swg[c0][loc_r0] = swg_f32(g0, u0); s_swg[c0][loc_r1] = swg_f32(g2, u2); }
        if (c1 < n0) { s_swg[c1][loc_r0] = swg_f32(g1, u1); s_swg[c1][loc_r1] = swg_f32(g3, u3); }
        if (c0 < n1) { s_swg[8 + c0][loc_r0] = swg_f32(g4, u4); s_swg[8 + c0][loc_r1] = swg_f32(g6, u6); }
        if (c1 < n1) { s_swg[8 + c1][loc_r0] = swg_f32(g5, u5); s_swg[8 + c1][loc_r1] = swg_f32(g7, u7); }
        __syncthreads();

        // 4 warps rotate all n_tot tokens x 2 WHT_32 blocks (cols 0..31 & 32..63)!
        int blk_base = blockIdx.x * 64;
        for (int task = wid; task < n_tot * 2; task += 4) {
            int ti = task >> 1;
            int sub32 = (task & 1) * 32;
            float v = d_wht32_warp(s_swg[ti][sub32 + lane]);
            inter_rot_out[(size_t)(s_ioff + t0 + ti) * DS_INTER_VQ + blk_base + sub32 + lane] = __float2bfloat16(v);
        }
        if (t0 + 16 < cnt) __syncthreads();
    }
}

// KTV v8.0 Hot Grouped Down-Det (reads ALREADY-WHT32-ROTATED inter_rot_bf16 -> exact unrotated F32 det_buf!)
// grid = dim3(DS_HIDDEN / 64, n_groups), block = 128
template <typename HotGroupT, int MAX_SPEC_TOKS>
__global__ void k_vq4d_mma_hot_grouped_down_det(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint2* __restrict__ layer_cb,
    const HotGroupT* __restrict__ groups,
    int n_groups,
    const __nv_bfloat16* __restrict__ I_rot_bf16,
    float* __restrict__ det_buf,
    const int32_t* __restrict__ d_n_groups = nullptr
) {
    int g_idx = blockIdx.y;
    int ng = (d_n_groups != nullptr) ? *d_n_groups : n_groups;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (g_idx >= ng || row0 >= DS_HIDDEN_VQ) return;

    __shared__ uint16_t s_toks[MAX_SPEC_TOKS];
    __shared__ uint16_t s_ks[MAX_SPEC_TOKS];
    __shared__ float    s_wts[MAX_SPEC_TOKS];
    __shared__ uint16_t s_vslot, s_cnt, s_ioff;
    __shared__ alignas(16) uint2 s_cb64[VQ_CB_HALF];
    __shared__ alignas(16) uint32_t sm_w[2][4][16][20];

    {
        const uint4* cb_src = (const uint4*)layer_cb;
        uint4* cb_dst = (uint4*)s_cb64;
        cb_dst[threadIdx.x] = cb_src[threadIdx.x];
        cb_dst[threadIdx.x + 128] = cb_src[threadIdx.x + 128];
    }
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_cnt   = groups[g_idx].count;
        s_ioff  = groups[g_idx].inter_off;
    }
    __syncthreads();
    int cnt = s_cnt;
    if (threadIdx.x < cnt) {
        s_toks[threadIdx.x] = groups[g_idx].toks[threadIdx.x];
        s_ks[threadIdx.x]   = groups[g_idx].slot_ks[threadIdx.x];
        s_wts[threadIdx.x]  = groups[g_idx].wts[threadIdx.x];
    }
    __syncthreads();

    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_INTER_VQ / 64) * 20; // 720 B/row = 45 uint4/row
    constexpr int S_STR = DS_INTER_VQ / 64;        // 36 B/row = 9 uint32/row
    constexpr int N_KTILES = DS_INTER_VQ / 256;    // 9 K-tiles of 256 elements
    constexpr int ROW_U4 = W_STR >> 4;             // 45 uint4/row
    int lg = lane >> 2, lt = lane & 3;
    int r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3;
    int q_half = lt & 1, sh = (lt >> 1) * 10;

    const uint4* wbase = (const uint4*)(eb + VQ_OFF_W2_W + (size_t)row0 * W_STR);
    const uint32_t* sr0 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r0 * S_STR);
    const uint32_t* sr1 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r1 * S_STR);

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        int rem = cnt - t0;
        int n0 = (rem < 8) ? rem : 8;
        int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
        int i_row0 = (int)s_ioff + t0 + ((lg < n0) ? lg : 0);
        int i_row1 = (int)s_ioff + t0 + ((lg < n1) ? (8 + lg) : 0);
        const __nv_bfloat16* ic0 = I_rot_bf16 + (size_t)i_row0 * DS_INTER_VQ;
        const __nv_bfloat16* ic1 = I_rot_bf16 + (size_t)i_row1 * DS_INTER_VQ;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        ((uint4*)&sm_w[0][wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + lc);
        ((uint4*)&sm_w[0][wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + lc);
        if (lane < 16) ((uint4*)&sm_w[0][wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + 4);
        uint32_t sc0_cur = __ldcs(sr0);
        uint32_t sc1_cur = __ldcs(sr1);
        __syncwarp();

        if (n1 == 0) {
            for (int kt = 0; kt < N_KTILES; ++kt) {
                int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                uint4 nv0, nv1, nv2;
                uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < N_KTILES) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1);
                    sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                    const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                    uint32_t cc[8];
                    d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    int k_base = kt * 256 + grp * 64;
                    #pragma unroll
                    for (int hk = 0; hk < 4; ++hk) {
                        uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                        uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                        uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                        uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                        uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                        uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                        uint32_t a0 = q_half ? ot_lo : my_lo;
                        uint32_t a1 = q_half ? my_lo : ot_lo;
                        uint32_t a2 = q_half ? ot_hi : my_hi;
                        uint32_t a3 = q_half ? my_hi : ot_hi;
                        const uint32_t* ib0 = (const uint32_t*)(ic0 + k_base + hk * 16);
                        uint32_t b0 = __ldg(ib0 + lt), b1 = __ldg(ib0 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                    d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                }
                if (kt + 1 < N_KTILES) {
                    ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        } else {
            for (int kt = 0; kt < N_KTILES; ++kt) {
                int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                uint4 nv0, nv1, nv2;
                uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < N_KTILES) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1);
                    sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                    const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                    uint32_t cc[8];
                    d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                    int k_base = kt * 256 + grp * 64;
                    #pragma unroll
                    for (int hk = 0; hk < 4; ++hk) {
                        uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                        uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                        uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                        uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                        uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                        uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                        uint32_t a0 = q_half ? ot_lo : my_lo;
                        uint32_t a1 = q_half ? my_lo : ot_lo;
                        uint32_t a2 = q_half ? ot_hi : my_hi;
                        uint32_t a3 = q_half ? my_hi : ot_hi;
                        const uint32_t* ib0 = (const uint32_t*)(ic0 + k_base + hk * 16);
                        uint32_t b0 = __ldg(ib0 + lt), b1 = __ldg(ib0 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                        const uint32_t* ib1 = (const uint32_t*)(ic1 + k_base + hk * 16);
                        uint32_t c0 = __ldg(ib1 + lt), c1 = __ldg(ib1 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0), "r"(c1)
                        );
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                    d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                    e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1);
                    e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3);
                }
                if (kt + 1 < N_KTILES) {
                    ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        }

        int c0 = lt * 2, c1 = lt * 2 + 1;
        auto store_det = [&](int idx_l, float v0, float v1) {
            size_t base = ((size_t)s_toks[idx_l] * DS_TOP_K_VQ + (size_t)s_ks[idx_l]) * DS_HIDDEN_VQ;
            float w = s_wts[idx_l];
            det_buf[base + r0] = v0 * w;
            det_buf[base + r1] = v1 * w;
        };
        if (c0 < n0) store_det(t0 + c0, d0, d2);
        if (c1 < n0) store_det(t0 + c1, d1, d3);
        if (c0 < n1) store_det(t0 + 8 + c0, e0, e2);
        if (c1 < n1) store_det(t0 + 8 + c1, e1, e3);
    }
}

// Multi-Slot (C=2..16) Grouped Hot Gate+Up+SwiGLU + Fused WHT_32 Epilogue
template <typename MsHotGroupT>
__global__ void k_vq4d_mma_ms_hot_grouped_gate_up(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint2* __restrict__ layer_cb,
    const MsHotGroupT* __restrict__ groups,
    int n_groups,
    const int32_t* __restrict__ exp_toks,
    const __nv_bfloat16* __restrict__ X_rot_bf16,
    __nv_bfloat16* __restrict__ inter_rot_out
) {
    int g_idx = blockIdx.y;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (g_idx >= n_groups || row0 >= DS_INTER_VQ) return;

    __shared__ uint32_t s_vslot, s_toff, s_cnt, s_ioff;
    __shared__ alignas(16) uint2 s_cb64[VQ_CB_HALF];
    __shared__ alignas(16) union {
        uint32_t w[2][4][16][20];
        float    swg[16][64];
    } sm_u;
    auto& sm_w = sm_u.w;
    auto& s_swg = sm_u.swg;

    {
        const uint4* cb_src = (const uint4*)layer_cb;
        uint4* cb_dst = (uint4*)s_cb64;
        cb_dst[threadIdx.x] = cb_src[threadIdx.x];
        cb_dst[threadIdx.x + 128] = cb_src[threadIdx.x + 128];
    }
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_toff  = groups[g_idx].tok_off;
        s_cnt   = groups[g_idx].cnt;
        s_ioff  = groups[g_idx].inter_off;
    }
    __syncthreads();
    int cnt = (int)s_cnt;
    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_HIDDEN_VQ / 64) * 20;
    constexpr int S_STR = DS_HIDDEN_VQ / 64;
    constexpr int N_KTILES = DS_HIDDEN_VQ / 256;
    constexpr int ROW_U4 = W_STR >> 4;
    int lg = lane >> 2, lt = lane & 3;
    int r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3;
    int q_half = lt & 1, sh = (lt >> 1) * 10;

    auto swg_f32 = [](float ga, float ua) -> float {
        if (ga > 10.0f) ga = 10.0f;
        if (ua > 10.0f) ua = 10.0f;
        else if (ua < -10.0f) ua = -10.0f;
        return (ga / (1.0f + expf(-ga))) * ua;
    };

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        int rem = cnt - t0;
        int n0 = (rem < 8) ? rem : 8;
        int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
        int n_tot = n0 + n1;
        int tok_c0 = (lg < n0) ? exp_toks[s_toff + t0 + lg] : exp_toks[s_toff + t0];
        int tok_c1 = (lg < n1) ? exp_toks[s_toff + t0 + 8 + lg] : exp_toks[s_toff + t0];
        const __nv_bfloat16* xc0 = X_rot_bf16 + (size_t)tok_c0 * DS_HIDDEN_VQ;
        const __nv_bfloat16* xc1 = X_rot_bf16 + (size_t)tok_c1 * DS_HIDDEN_VQ;

        auto run_mat = [&](size_t w_off, size_t s_off,
                           float& d0, float& d1, float& d2, float& d3,
                           float& e0, float& e1, float& e2, float& e3) {
            const uint4* wbase = (const uint4*)(eb + w_off + (size_t)row0 * W_STR);
            const uint32_t* sr0 = (const uint32_t*)(eb + s_off + (size_t)r0 * S_STR);
            const uint32_t* sr1 = (const uint32_t*)(eb + s_off + (size_t)r1 * S_STR);
            d0 = d1 = d2 = d3 = 0.0f;
            e0 = e1 = e2 = e3 = 0.0f;
            ((uint4*)&sm_w[0][wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + lc);
            ((uint4*)&sm_w[0][wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + lc);
            if (lane < 16) ((uint4*)&sm_w[0][wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + 4);
            uint32_t sc0_cur = __ldcs(sr0);
            uint32_t sc1_cur = __ldcs(sr1);
            __syncwarp();
            if (n1 == 0) {
                for (int kt = 0; kt < N_KTILES; ++kt) {
                    int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                    uint4 nv0, nv1, nv2;
                    uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                    if (kt + 1 < N_KTILES) {
                        int ko = (kt + 1) * 5;
                        nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                        nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                        if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                        sc0_nxt = __ldcs(sr0 + kt + 1);
                        sc1_nxt = __ldcs(sr1 + kt + 1);
                    }
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                        float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                        const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                        uint32_t cc[8];
                        d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        int k_base = kt * 256 + grp * 64;
                        #pragma unroll
                        for (int hk = 0; hk < 4; ++hk) {
                            uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                            uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                            uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                            uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                            uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                            uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                            uint32_t a0 = q_half ? ot_lo : my_lo;
                            uint32_t a1 = q_half ? my_lo : ot_lo;
                            uint32_t a2 = q_half ? ot_hi : my_hi;
                            uint32_t a3 = q_half ? my_hi : ot_hi;
                            const uint32_t* xb0 = (const uint32_t*)(xc0 + k_base + hk * 16);
                            uint32_t b0 = __ldg(xb0 + lt), b1 = __ldg(xb0 + 4 + lt);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                            );
                        }
                        d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                        d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                    }
                    if (kt + 1 < N_KTILES) {
                        ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                        ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                        if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                        sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                        __syncwarp();
                    }
                }
            } else {
                for (int kt = 0; kt < N_KTILES; ++kt) {
                    int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                    uint4 nv0, nv1, nv2;
                    uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                    if (kt + 1 < N_KTILES) {
                        int ko = (kt + 1) * 5;
                        nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                        nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                        if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                        sc0_nxt = __ldcs(sr0 + kt + 1);
                        sc1_nxt = __ldcs(sr1 + kt + 1);
                    }
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                        float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                        const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                        uint32_t cc[8];
                        d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                        int k_base = kt * 256 + grp * 64;
                        #pragma unroll
                        for (int hk = 0; hk < 4; ++hk) {
                            uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                            uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                            uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                            uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                            uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                            uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                            uint32_t a0 = q_half ? ot_lo : my_lo;
                            uint32_t a1 = q_half ? my_lo : ot_lo;
                            uint32_t a2 = q_half ? ot_hi : my_hi;
                            uint32_t a3 = q_half ? my_hi : ot_hi;
                            const uint32_t* xb0 = (const uint32_t*)(xc0 + k_base + hk * 16);
                            uint32_t b0 = __ldg(xb0 + lt), b1 = __ldg(xb0 + 4 + lt);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                            );
                            const uint32_t* xb1 = (const uint32_t*)(xc1 + k_base + hk * 16);
                            uint32_t c0 = __ldg(xb1 + lt), c1 = __ldg(xb1 + 4 + lt);
                            asm volatile(
                                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                                : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0), "r"(c1)
                            );
                        }
                        d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                        d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                        e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1);
                        e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3);
                    }
                    if (kt + 1 < N_KTILES) {
                        ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                        ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                        if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                        sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                        __syncwarp();
                    }
                }
            }
        };

        float g0, g1, g2, g3, g4, g5, g6, g7;
        float u0, u1, u2, u3, u4, u5, u6, u7;
        run_mat(VQ_OFF_W1_W, VQ_OFF_W1_S, g0, g1, g2, g3, g4, g5, g6, g7);
        run_mat(VQ_OFF_W3_W, VQ_OFF_W3_S, u0, u1, u2, u3, u4, u5, u6, u7);
        __syncthreads(); // Ensure all warps finish reading sm_u.w before writing sm_u.swg!

        int loc_r0 = wid * 16 + lg;
        int loc_r1 = loc_r0 + 8;
        int c0 = lt * 2, c1 = lt * 2 + 1;
        if (c0 < n0) { s_swg[c0][loc_r0] = swg_f32(g0, u0); s_swg[c0][loc_r1] = swg_f32(g2, u2); }
        if (c1 < n0) { s_swg[c1][loc_r0] = swg_f32(g1, u1); s_swg[c1][loc_r1] = swg_f32(g3, u3); }
        if (c0 < n1) { s_swg[8 + c0][loc_r0] = swg_f32(g4, u4); s_swg[8 + c0][loc_r1] = swg_f32(g6, u6); }
        if (c1 < n1) { s_swg[8 + c1][loc_r0] = swg_f32(g5, u5); s_swg[8 + c1][loc_r1] = swg_f32(g7, u7); }
        __syncthreads();

        int blk_base = blockIdx.x * 64;
        for (int task = wid; task < n_tot * 2; task += 4) {
            int ti = task >> 1;
            int sub32 = (task & 1) * 32;
            float v = d_wht32_warp(s_swg[ti][sub32 + lane]);
            inter_rot_out[(size_t)(s_ioff + t0 + ti) * DS_INTER_VQ + blk_base + sub32 + lane] = __float2bfloat16(v);
        }
        if (t0 + 16 < cnt) __syncthreads();
    }
}

// Multi-Slot (C=2..16) Grouped Hot Down -> atomicAdd into ffn_out
template <typename MsHotGroupT>
__global__ void k_vq4d_mma_ms_hot_grouped_down(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint2* __restrict__ layer_cb,
    const MsHotGroupT* __restrict__ groups,
    int n_groups,
    const int32_t* __restrict__ exp_toks,
    const float* __restrict__ exp_wts,
    const __nv_bfloat16* __restrict__ I_rot_bf16,
    float* __restrict__ ffn_out
) {
    int g_idx = blockIdx.y;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (g_idx >= n_groups || row0 >= DS_HIDDEN_VQ) return;

    __shared__ uint32_t s_vslot, s_toff, s_cnt, s_ioff;
    __shared__ alignas(16) uint2 s_cb64[VQ_CB_HALF];
    __shared__ alignas(16) uint32_t sm_w[2][4][16][20];

    {
        const uint4* cb_src = (const uint4*)layer_cb;
        uint4* cb_dst = (uint4*)s_cb64;
        cb_dst[threadIdx.x] = cb_src[threadIdx.x];
        cb_dst[threadIdx.x + 128] = cb_src[threadIdx.x + 128];
    }
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_toff  = groups[g_idx].tok_off;
        s_cnt   = groups[g_idx].cnt;
        s_ioff  = groups[g_idx].inter_off;
    }
    __syncthreads();
    int cnt = (int)s_cnt;
    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_INTER_VQ / 64) * 20;
    constexpr int S_STR = DS_INTER_VQ / 64;
    constexpr int N_KTILES = DS_INTER_VQ / 256;
    constexpr int ROW_U4 = W_STR >> 4;
    int lg = lane >> 2, lt = lane & 3;
    int r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3;
    int q_half = lt & 1, sh = (lt >> 1) * 10;

    const uint4* wbase = (const uint4*)(eb + VQ_OFF_W2_W + (size_t)row0 * W_STR);
    const uint32_t* sr0 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r0 * S_STR);
    const uint32_t* sr1 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r1 * S_STR);

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        int rem = cnt - t0;
        int n0 = (rem < 8) ? rem : 8;
        int n1 = (rem > 8) ? ((rem - 8 < 8) ? (rem - 8) : 8) : 0;
        int i_row0 = (int)s_ioff + t0 + ((lg < n0) ? lg : 0);
        int i_row1 = (int)s_ioff + t0 + ((lg < n1) ? (8 + lg) : 0);
        const __nv_bfloat16* ic0 = I_rot_bf16 + (size_t)i_row0 * DS_INTER_VQ;
        const __nv_bfloat16* ic1 = I_rot_bf16 + (size_t)i_row1 * DS_INTER_VQ;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        ((uint4*)&sm_w[0][wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + lc);
        ((uint4*)&sm_w[0][wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + lc);
        if (lane < 16) ((uint4*)&sm_w[0][wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + 4);
        uint32_t sc0_cur = __ldcs(sr0);
        uint32_t sc1_cur = __ldcs(sr1);
        __syncwarp();
        if (n1 == 0) {
            for (int kt = 0; kt < N_KTILES; ++kt) {
                int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                uint4 nv0, nv1, nv2;
                uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < N_KTILES) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1);
                    sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                    const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                    uint32_t cc[8];
                    d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    int k_base = kt * 256 + grp * 64;
                    #pragma unroll
                    for (int hk = 0; hk < 4; ++hk) {
                        uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                        uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                        uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                        uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                        uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                        uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                        uint32_t a0 = q_half ? ot_lo : my_lo;
                        uint32_t a1 = q_half ? my_lo : ot_lo;
                        uint32_t a2 = q_half ? ot_hi : my_hi;
                        uint32_t a3 = q_half ? my_hi : ot_hi;
                        const uint32_t* ib0 = (const uint32_t*)(ic0 + k_base + hk * 16);
                        uint32_t b0 = __ldg(ib0 + lt), b1 = __ldg(ib0 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                    d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                }
                if (kt + 1 < N_KTILES) {
                    ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        } else {
            for (int kt = 0; kt < N_KTILES; ++kt) {
                int cur_s = kt & 1, nxt_s = cur_s ^ 1;
                uint4 nv0, nv1, nv2;
                uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < N_KTILES) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1);
                    sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32((sc1_cur >> (grp * 8)) & 0xFFu);
                    const uint32_t* wm = &sm_w[cur_s][wid][lg + q_half * 8][grp * 5];
                    uint32_t cc[8];
                    d_vq4d_extract_8_branchless(wm[0], wm[1], wm[2], wm[3], wm[4], sh, cc);
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                    int k_base = kt * 256 + grp * 64;
                    #pragma unroll
                    for (int hk = 0; hk < 4; ++hk) {
                        uint2 v_lo = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2]);
                        uint2 v_hi = d_vq4d_lookup_bf16x4(s_cb64, cc[hk * 2 + 1]);
                        uint32_t my_lo = q_half ? v_lo.y : v_lo.x;
                        uint32_t ot_lo = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_lo.x : v_lo.y, 1);
                        uint32_t my_hi = q_half ? v_hi.y : v_hi.x;
                        uint32_t ot_hi = __shfl_xor_sync(0xFFFFFFFFu, q_half ? v_hi.x : v_hi.y, 1);
                        uint32_t a0 = q_half ? ot_lo : my_lo;
                        uint32_t a1 = q_half ? my_lo : ot_lo;
                        uint32_t a2 = q_half ? ot_hi : my_hi;
                        uint32_t a3 = q_half ? my_hi : ot_hi;
                        const uint32_t* ib0 = (const uint32_t*)(ic0 + k_base + hk * 16);
                        uint32_t b0 = __ldg(ib0 + lt), b1 = __ldg(ib0 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                        );
                        const uint32_t* ib1 = (const uint32_t*)(ic1 + k_base + hk * 16);
                        uint32_t c0 = __ldg(ib1 + lt), c1 = __ldg(ib1 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0), "r"(c1)
                        );
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1);
                    d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                    e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1);
                    e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3);
                }
                if (kt + 1 < N_KTILES) {
                    ((uint4*)&sm_w[nxt_s][wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm_w[nxt_s][wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm_w[nxt_s][wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        }
        int c0 = lt * 2, c1 = lt * 2 + 1;
        auto acc_add = [&](int idx_l, float v0, float v1) {
            int tok = exp_toks[s_toff + idx_l];
            float w = exp_wts[s_toff + idx_l];
            atomicAdd(&ffn_out[(size_t)tok * DS_HIDDEN_VQ + r0], v0 * w);
            atomicAdd(&ffn_out[(size_t)tok * DS_HIDDEN_VQ + r1], v1 * w);
        };
        if (c0 < n0) acc_add(t0 + c0, d0, d2);
        if (c1 < n0) acc_add(t0 + c1, d1, d3);
        if (c0 < n1) acc_add(t0 + 8 + c0, e0, e2);
        if (c1 < n1) acc_add(t0 + 8 + c1, e1, e3);
    }
}

// Fast 1-cycle FP32 amax -> UE8M0 ceiling scale (eliminates ceilf(log2f(...)) in VQ4D unpack!)
__device__ __forceinline__ uint8_t d_vq4d_f32_to_ue8m0_ceil(float amax) {
    float req = amax * (1.0f / 448.0f);
    if (req <= 1e-37f) return 1u;
    uint32_t bits = __float_as_uint(req);
    uint32_t exp = (bits >> 23) & 0xFFu;
    if ((bits & 0x7FFFFFu) != 0u && exp < 254u) exp += 1u;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return (uint8_t)exp;
}

// KTV v8.3 4x-Vectorized 128B-Coalesced VQ4D -> MXFP8 + Swizzled UE8M0 Unpack (diff_w=0, 1137 GB/s!)
// grid = dim3(2, (M + 7) / 8), block = 256 (8 warps x 1 row -> 4x fewer s_cb64 loads, 100% coalesced!)
__global__ void k_unpack_vq4d_to_mxfp8_swz(
    const uint8_t* __restrict__ w_vq,
    const uint8_t* __restrict__ s_vq,
    const uint2* __restrict__ layer_cb,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M, int K
) {
    __shared__ alignas(16) uint2 s_cb64[VQ_CB_HALF];
    ((uint4*)s_cb64)[threadIdx.x] = ((const uint4*)layer_cb)[threadIdx.x];
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = blockIdx.y * (blockDim.x >> 5) + wid;
    if (r >= M) return;

    int g_per_row = K >> 6;
    int gp_tot = g_per_row >> 1;
    int gp_beg = (gp_tot * (int)blockIdx.x) / (int)gridDim.x;
    int gp_end = (gp_tot * ((int)blockIdx.x + 1)) / (int)gridDim.x;
    int k_tiles = ((K >> 5) + 3) >> 2;
    int rb = r >> 7, r_in = r & 127;
    size_t row_swz_base = (size_t)rb * k_tiles * 512 + (size_t)(r_in & 31) * 16 + (size_t)(r_in >> 5) * 4;
    const uint32_t* w_row32 = (const uint32_t*)(w_vq + (size_t)r * g_per_row * 20);
    const uint8_t* s_row = s_vq + (size_t)r * g_per_row;
    uint32_t* fp8_row32 = (uint32_t*)(out_fp8 + (size_t)r * K);

    int g_sub = lane >> 4;
    int q = lane & 15;
    int base_lane = g_sub * 5;

    for (int gp = gp_beg; gp < gp_end; ++gp) {
        int g0 = gp * 2;
        uint32_t w_ld = (lane < 10) ? __ldcs(w_row32 + g0 * 5 + lane) : 0u;
        uint32_t ww[5];
        ww[0] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 0);
        ww[1] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 1);
        ww[2] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 2);
        ww[3] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 3);
        ww[4] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 4);
        uint32_t s_ld = (lane < 2) ? (uint32_t)__ldcs(s_row + g0 + lane) : 0u;
        float sc = d_ue4m4_to_f32(__shfl_sync(0xFFFFFFFFu, s_ld, g_sub));

        uint32_t code = d_vq4d_extract_code10(ww, q);
        uint32_t sign_xor = (code & 512u) ? 0x80008000u : 0u;
        uint2 cbv = s_cb64[code & 511u];
        uint32_t bf_lo = cbv.x ^ sign_xor;
        uint32_t bf_hi = cbv.y ^ sign_xor;
        float2 f01 = __bfloat1622float2(*(const __nv_bfloat162*)&bf_lo);
        float2 f23 = __bfloat1622float2(*(const __nv_bfloat162*)&bf_hi);
        f01.x *= sc; f01.y *= sc; f23.x *= sc; f23.y *= sc;

        float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
        float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;

        __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(make_float2(f01.x * inv_s, f01.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(make_float2(f23.x * inv_s, f23.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        fp8_row32[gp * 32 + lane] = (uint32_t)p01 | ((uint32_t)p23 << 16);

        if ((lane & 7) == 0) {
            int kb = gp * 4 + (lane >> 3);
            out_sc_swz[row_swz_base + (size_t)(kb >> 2) * 512 + (kb & 3)] = ue8;
        }
    }
}

// KTV v9.2b 8-Warp 128B-Coalesced Paired W1+W3 unpack (4x fewer s_cb64 loads, bit-exact!)
// grid = dim3(2, (2*M_each + 7) / 8), block = 256
__global__ void k_unpack_vq4d_pair_to_mxfp8_swz(
    const uint8_t* __restrict__ w1_vq, const uint8_t* __restrict__ s1_vq,
    const uint8_t* __restrict__ w3_vq, const uint8_t* __restrict__ s3_vq,
    const uint2* __restrict__ layer_cb,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M_each, int K
) {
    __shared__ alignas(16) uint2 s_cb64[VQ_CB_HALF];
    ((uint4*)s_cb64)[threadIdx.x] = ((const uint4*)layer_cb)[threadIdx.x];
    __syncthreads();

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r_out = blockIdx.y * (blockDim.x >> 5) + wid;
    if (r_out >= 2 * M_each) return;

    bool is_w3 = (r_out >= M_each);
    int r = is_w3 ? (r_out - M_each) : r_out;
    const uint8_t* w_vq = is_w3 ? w3_vq : w1_vq;
    const uint8_t* s_vq = is_w3 ? s3_vq : s1_vq;

    int g_per_row = K >> 6;
    int gp_tot = g_per_row >> 1;
    int gp_beg = (gp_tot * (int)blockIdx.x) / (int)gridDim.x;
    int gp_end = (gp_tot * ((int)blockIdx.x + 1)) / (int)gridDim.x;
    int k_tiles = ((K >> 5) + 3) >> 2;
    int rb = r_out >> 7, r_in = r_out & 127;
    size_t row_swz_base = (size_t)rb * k_tiles * 512 + (size_t)(r_in & 31) * 16 + (size_t)(r_in >> 5) * 4;
    const uint32_t* w_row32 = (const uint32_t*)(w_vq + (size_t)r * g_per_row * 20);
    const uint8_t* s_row = s_vq + (size_t)r * g_per_row;
    uint32_t* fp8_row32 = (uint32_t*)(out_fp8 + (size_t)r_out * K);

    int g_sub = lane >> 4;
    int q = lane & 15;
    int base_lane = g_sub * 5;

    for (int gp = gp_beg; gp < gp_end; ++gp) {
        int g0 = gp * 2;
        uint32_t w_ld = (lane < 10) ? __ldcs(w_row32 + g0 * 5 + lane) : 0u;
        uint32_t ww[5];
        ww[0] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 0);
        ww[1] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 1);
        ww[2] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 2);
        ww[3] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 3);
        ww[4] = __shfl_sync(0xFFFFFFFFu, w_ld, base_lane + 4);
        uint32_t s_ld = (lane < 2) ? (uint32_t)__ldcs(s_row + g0 + lane) : 0u;
        float sc = d_ue4m4_to_f32(__shfl_sync(0xFFFFFFFFu, s_ld, g_sub));

        uint32_t code = d_vq4d_extract_code10(ww, q);
        uint32_t sign_xor = (code & 512u) ? 0x80008000u : 0u;
        uint2 cbv = s_cb64[code & 511u];
        uint32_t bf_lo = cbv.x ^ sign_xor;
        uint32_t bf_hi = cbv.y ^ sign_xor;
        float2 f01 = __bfloat1622float2(*(const __nv_bfloat162*)&bf_lo);
        float2 f23 = __bfloat1622float2(*(const __nv_bfloat162*)&bf_hi);
        f01.x *= sc; f01.y *= sc; f23.x *= sc; f23.y *= sc;

        float amax = fmaxf(fmaxf(fabsf(f01.x), fabsf(f01.y)), fmaxf(fabsf(f23.x), fabsf(f23.y)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
        float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;

        __nv_fp8x2_storage_t p01 = __nv_cvt_float2_to_fp8x2(make_float2(f01.x * inv_s, f01.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        __nv_fp8x2_storage_t p23 = __nv_cvt_float2_to_fp8x2(make_float2(f23.x * inv_s, f23.y * inv_s), __NV_SATFINITE, __NV_E4M3);
        fp8_row32[gp * 32 + lane] = (uint32_t)p01 | ((uint32_t)p23 << 16);

        if ((lane & 7) == 0) {
            int kb = gp * 4 + (lane >> 3);
            out_sc_swz[row_swz_base + (size_t)(kb >> 2) * 512 + (kb & 3)] = ue8;
        }
    }
}

// Fused SwiGLU(stacked [M, 2*DS_INTER] BF16) + WHT_32 -> MXFP8 + Swizzled UE8M0 (for GiantPrefill W2!)
// grid = dim3((DS_INTER / 32 + 3) / 4, m_swz), block = 128 (4 warps x 32 elems = 4 MXFP8 blocks!)
__global__ void k_swiglu_stacked_bf16_wht32_to_mxfp8_swz(
    const __nv_bfloat16* __restrict__ gu_bf16,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int m_valid, int m_pad, int inter_dim
) {
    int r = blockIdx.y;
    int kb = blockIdx.x * 4 + (threadIdx.x >> 5); // 0 .. inter_dim/32 - 1
    int lane = threadIdx.x & 31;
    int k_blks = inter_dim >> 5;
    if (kb >= k_blks) return;

    float val = 0.0f;
    if (r >= m_pad) {
        if (lane == 0) {
            int k_tiles = (k_blks + 3) >> 2;
            int rb = r >> 7, r_in = r & 127;
            int kb4 = kb >> 2, k_in = kb & 3;
            size_t swz_idx = ((size_t)rb * k_tiles + kb4) * 512
                           + (size_t)(r_in & 31) * 16 + (size_t)(r_in >> 5) * 4 + k_in;
            out_sc_swz[swz_idx] = 127u;
        }
        return;
    }
    if (r < m_valid) {
        const __nv_bfloat16* row_g = gu_bf16 + (size_t)r * (2 * inter_dim);
        const __nv_bfloat16* row_u = row_g + inter_dim;
        int col = kb * 32 + lane;
        float ga = __bfloat162float(row_g[col]);
        float ua = __bfloat162float(row_u[col]);
        if (ga > 10.0f) ga = 10.0f;
        if (ua > 10.0f) ua = 10.0f;
        else if (ua < -10.0f) ua = -10.0f;
        float swg = (ga / (1.0f + __expf(-ga))) * ua;
        val = d_wht32_warp(swg);
    }

    float amax = fabsf(val);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
    float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;
    if (r < m_pad) {
        __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(val * inv_s);
        out_fp8[(size_t)r * inter_dim + kb * 32 + lane] = *(const uint8_t*)&f8;
    }
    if (lane == 0) {
        int k_tiles = (k_blks + 3) >> 2;
        int rb = r >> 7, r_in = r & 127;
        int kb4 = kb >> 2, k_in = kb & 3;
        size_t swz_idx = ((size_t)rb * k_tiles + kb4) * 512
                       + (size_t)(r_in & 31) * 16 + (size_t)(r_in >> 5) * 4 + k_in;
        out_sc_swz[swz_idx] = ue8;
    }
}

// KTV v8.2 O(total) Bucketed GPU 1 Autonomous Hot-Group Builder + Per-Token Bitmask!
// Eliminates O(total^2) 1-thread stall at C=16 (total=384): 1 linear O(total) pass in < 2 us!
template <typename HotGroupT, int MAX_SPEC_TOKS>
__global__ void k_gpu1_build_hot_groups_and_mask(
    const uint16_t* __restrict__ route_ids,  // [M * DS_TOP_K] on GPU 1
    const uint8_t* __restrict__ route_cpu,   // [M * DS_TOP_K] (residency: 0=GPU0, 2=GPU1)
    const float* __restrict__ route_w,       // [M * DS_TOP_K]
    const uint16_t* __restrict__ d_g1_slot,  // [DS_EXPERTS] GPU 1 local slot (gs - gpu0_total_slots)
    int m_tokens,
    HotGroupT* __restrict__ groups,
    int32_t* __restrict__ out_n_groups,
    uint16_t* __restrict__ out_tok_mask      // [M] bit k set iff route (m, k) ran on GPU 1
) {
    __shared__ uint16_t s_id[MAX_SPEC_TOKS * DS_TOP_K_VQ];
    __shared__ uint8_t  s_res[MAX_SPEC_TOKS * DS_TOP_K_VQ];
    __shared__ float    s_w[MAX_SPEC_TOKS * DS_TOP_K_VQ];
    __shared__ uint16_t s_sl[MAX_SPEC_TOKS * DS_TOP_K_VQ];
    __shared__ uint16_t s_gidx[384];
    int total = m_tokens * DS_TOP_K_VQ;
    for (int i = threadIdx.x; i < 384; i += blockDim.x) s_gidx[i] = 0xFFFFu;
    for (int i = threadIdx.x; i < m_tokens; i += blockDim.x) out_tok_mask[i] = 0u;
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        uint16_t eid = route_ids[i];
        uint8_t res = route_cpu[i];
        s_id[i] = eid;
        s_res[i] = res;
        s_w[i] = route_w[i];
        s_sl[i] = (res == 2u && eid < 384u) ? d_g1_slot[eid] : 0u;
    }
    __syncthreads();
    if (threadIdx.x != 0) return;

    int ng = 0;
    for (int i = 0; i < total; ++i) {
        if (s_res[i] != 2u) continue;
        uint16_t eid = s_id[i];
        uint16_t gi = s_gidx[eid];
        if (gi == 0xFFFFu) {
            gi = (uint16_t)ng++;
            s_gidx[eid] = gi;
            groups[gi].vram_slot = s_sl[i];
            groups[gi].count = 0u;
        }
        HotGroupT& grp = groups[gi];
        uint16_t c = grp.count;
        uint16_t tok = (uint16_t)(i / DS_TOP_K_VQ);
        uint16_t k   = (uint16_t)(i % DS_TOP_K_VQ);
        grp.toks[c]    = tok;
        grp.slot_ks[c] = k;
        grp.wts[c]     = s_w[i];
        grp.count      = c + 1u;
        out_tok_mask[tok] |= (uint16_t)(1u << k);
    }
    uint16_t ioff = 0;
    for (int g = 0; g < ng; ++g) {
        groups[g].inter_off = ioff;
        ioff += groups[g].count;
    }
    *out_n_groups = ng;
}

// Reduce GPU 1 det_buf [M, 6, 5120] -> ffn_out [M, 5120] using tok_mask (optional += for TP=2 Shared FFN!)
// grid = dim3(DS_HIDDEN / 256, M), block = 256
template <bool ADD_TO_OUT = false>
__global__ void k_gpu1_reduce_det_masked(
    const float* __restrict__ det_buf,
    const uint16_t* __restrict__ tok_mask,
    float* __restrict__ ffn_out
) {
    int m = blockIdx.y;
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= DS_HIDDEN_VQ) return;
    uint32_t mask = (uint32_t)tok_mask[m];
    float acc = 0.0f;
    const float* base = det_buf + (size_t)m * DS_TOP_K_VQ * DS_HIDDEN_VQ + d;
    #pragma unroll
    for (int k = 0; k < DS_TOP_K_VQ; ++k) {
        if (mask & (1u << k)) acc += base[(size_t)k * DS_HIDDEN_VQ];
    }
    if constexpr (ADD_TO_OUT) {
        ffn_out[(size_t)m * DS_HIDDEN_VQ + d] += acc;
    } else {
        ffn_out[(size_t)m * DS_HIDDEN_VQ + d] = acc;
    }
}

// ============================================================================
// KTV v8.8a: Native Blackwell SM120 FP8-Codebook VQ4D m16n8k32 (+31.6% GU / +10.4% DN!)
// - 2 KiB pre-scaled E4M3x4 codebook in SMEM (scale=64, 1/64 folded into UE4M4 bias - 6!)
// - Single-stage 5 KiB weight SMEM -> 6-8 CTAs/SM max occupancy, zero bank-conflict shuffle!
// - Fused WHT_32 -> MXFP8 (I8, IS) epilogue -> zero extra quant kernel, 2x less inter BW!
// ============================================================================

__device__ __forceinline__ float d_ue4m4_to_f32_div64(uint8_t u) {
    return (u == 0u) ? 0.0f : __int_as_float(((UE4M4_BIAS - 6) << 23) + ((int)u << 19));
}

__device__ __forceinline__ void d_vq4d_extract4_bl(
    const uint32_t* __restrict__ wm, int lt,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3
) {
    uint32_t w0 = wm[0], w1 = wm[1], w2 = wm[2], w3 = wm[3], w4 = wm[4];
    int s0 = lt * 10;
    c0 = __funnelshift_r(w0, w1, s0) & 1023u;
    int s1 = s0 + 8;
    c1 = __funnelshift_r((s1 < 32) ? w1 : w2, (s1 < 32) ? w2 : w3, s1 & 31) & 1023u;
    int s2 = s0 + 16;
    c2 = __funnelshift_r((s2 < 32) ? w2 : w3, (s2 < 32) ? w3 : w4, s2 & 31) & 1023u;
    int s3 = s0 + 24;
    c3 = __funnelshift_r((s3 < 32) ? w3 : w4, (s3 < 32) ? w4 : 0u, s3 & 31) & 1023u;
}

// Fused 1-Read F32 -> Unrotated BF16 (optional, for P2P) + WHT_32-Rotated MXFP8 (X8, XS) + Optional Plain MXFP8 (Shared FFN)!
// grid = dim3((K/32 + 3)/4, M), block = 128
__global__ void k_f32_to_bf16_unrot_and_wht32_mxfp8(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_unrot_opt,
    uint8_t* __restrict__ dst_x8,
    uint8_t* __restrict__ dst_xs,
    int M, int K,
    uint8_t* __restrict__ dst_plain_x8 = nullptr,
    uint8_t* __restrict__ dst_plain_xs = nullptr
) {
    int row = blockIdx.y;
    int kb = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int K_B = K >> 5;
    if (row >= M || kb >= K_B) return;
    size_t idx = (size_t)row * K + (size_t)kb * 32 + lane;
    float v = src[idx];
    if (dst_unrot_opt != nullptr) dst_unrot_opt[idx] = __float2bfloat16(v);
    if (dst_plain_x8 != nullptr && dst_plain_xs != nullptr) {
        float pamax = fabsf(v);
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) pamax = fmaxf(pamax, __shfl_xor_sync(0xFFFFFFFFu, pamax, s));
        uint8_t pue8 = (isfinite(pamax) && pamax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(pamax) : 127u;
        float pinv = (isfinite(pamax) && pamax > 0.0f) ? __uint_as_float((254u - (uint32_t)pue8) << 23) : 1.0f;
        __nv_fp8_e4m3 pf8(v * pinv);
        dst_plain_x8[idx] = pf8.__x;
        if (lane == 0) dst_plain_xs[(size_t)row * K_B + kb] = pue8;
    }
    float r = d_wht32_warp(v);
    float amax = fabsf(r);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
    float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(r * inv_s);
    dst_x8[idx] = f8.__x;
    if (lane == 0) dst_xs[(size_t)row * K_B + kb] = ue8;
}

// Fused BF16 -> WHT_32-Rotated MXFP8 (X8, XS) for GPU 1 after TP=2 Shared FFN!
// grid = dim3((K/32 + 3)/4, M), block = 128
__global__ void k_bf16_wht32_to_mxfp8(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_x8,
    uint8_t* __restrict__ dst_xs,
    int M, int K,
    uint8_t* __restrict__ dst_plain_x8 = nullptr,
    uint8_t* __restrict__ dst_plain_xs = nullptr
) {
    int row = blockIdx.y;
    int kb = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int K_B = K >> 5;
    if (row >= M || kb >= K_B) return;
    size_t idx = (size_t)row * K + (size_t)kb * 32 + lane;
    float x_raw = __bfloat162float(src[idx]);
    if (dst_plain_x8 != nullptr) {
        float pamax = fabsf(x_raw);
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) pamax = fmaxf(pamax, __shfl_xor_sync(0xFFFFFFFFu, pamax, s));
        uint8_t pue8 = (isfinite(pamax) && pamax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(pamax) : 127u;
        float pinv_s = (isfinite(pamax) && pamax > 0.0f) ? __uint_as_float((254u - (uint32_t)pue8) << 23) : 1.0f;
        __nv_fp8_e4m3 pf8 = __nv_fp8_e4m3(x_raw * pinv_s);
        dst_plain_x8[idx] = pf8.__x;
        if (lane == 0) dst_plain_xs[(size_t)row * K_B + kb] = pue8;
    }
    float r = d_wht32_warp(x_raw);
    float amax = fabsf(r);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
    float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;
    __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(r * inv_s);
    dst_x8[idx] = f8.__x;
    if (lane == 0) dst_xs[(size_t)row * K_B + kb] = ue8;
}

// KTV v8.8a: SM120 FP8-Codebook Hot Grouped Gate+Up+SwiGLU + Fused WHT_32 -> MXFP8 (I8_rot, IS_rot)
// grid = dim3(DS_INTER / 32, max_groups), block = 128 (ROWS_PER_CTA=32, SK=2 -> 1,386 GB/s!)
template <typename HotGroupT, int MAX_SPEC_TOKS, int ROWS_PER_CTA = 32, int SK = 2>
__global__ void k_vq4d_fp8_hot_grouped_gate_up(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint32_t* __restrict__ layer_cb_f8, // [512] E4M3x4 pre-scaled by 64 (2 KiB!)
    const HotGroupT* __restrict__ groups,
    int n_groups,
    const uint8_t* __restrict__ X8_rot,
    const uint8_t* __restrict__ XS_rot,
    uint8_t* __restrict__ I8_rot_out,
    uint8_t* __restrict__ IS_rot_out,
    const int32_t* __restrict__ d_n_groups = nullptr
) {
    constexpr int N_RG = ROWS_PER_CTA / 16;
    constexpr int NWARP = N_RG * SK;
    int g_idx = blockIdx.y;
    int ng = (d_n_groups != nullptr) ? *d_n_groups : n_groups;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int rg = wid / SK, sk = wid % SK;
    int row0 = (blockIdx.x * N_RG + rg) * 16;
    if (g_idx >= ng || row0 >= DS_INTER_VQ) return;

    __shared__ uint16_t s_toks[MAX_SPEC_TOKS];
    __shared__ uint16_t s_vslot, s_cnt, s_ioff;
    __shared__ alignas(16) uint32_t s_cb32[VQ_CB_HALF]; // 2 KiB
    __shared__ union {
        alignas(16) uint32_t w[NWARP][16][20];          // 5 KiB
        struct { float g[SK][ROWS_PER_CTA][8]; float u[SK][ROWS_PER_CTA][8]; } red;
        float swg[8][ROWS_PER_CTA];
    } sm;

    for (int ci = threadIdx.x; ci < (VQ_CB_HALF >> 2); ci += blockDim.x)
        ((uint4*)s_cb32)[ci] = ((const uint4*)layer_cb_f8)[ci];
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_cnt   = groups[g_idx].count;
        s_ioff  = groups[g_idx].inter_off;
    }
    __syncthreads();
    int cnt = s_cnt;
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = groups[g_idx].toks[threadIdx.x];
    __syncthreads();

    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_HIDDEN_VQ / 64) * 20;
    constexpr int S_STR = DS_HIDDEN_VQ / 64;
    constexpr int N_KTILES = DS_HIDDEN_VQ / 256; // 20
    constexpr int ROW_U4 = W_STR >> 4;
    constexpr int K_B = DS_HIDDEN_VQ >> 5;       // 160
    constexpr int I_K_B = DS_INTER_VQ >> 5;      // 72
    int kt_beg = (N_KTILES * sk) / SK;
    int kt_end = (N_KTILES * (sk + 1)) / SK;

    int lg = lane >> 2, lt = lane & 3;
    int r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3;
    int loc_r0 = rg * 16 + lg, loc_r1 = loc_r0 + 8;
    int c0 = lt * 2, c1 = lt * 2 + 1;

    auto lu = [&](uint32_t code) -> uint32_t {
        uint32_t v = s_cb32[code & 511u];
        return (code & 512u) ? (v ^ 0x80808080u) : v;
    };
    auto swg_f32 = [](float ga, float ua) -> float {
        if (ga > 10.0f) ga = 10.0f;
        if (ua > 10.0f) ua = 10.0f;
        else if (ua < -10.0f) ua = -10.0f;
        return (ga / (1.0f + expf(-ga))) * ua;
    };

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        int n0 = ((cnt - t0) < 8) ? (cnt - t0) : 8;
        int tok_c0 = (lg < n0) ? (int)s_toks[t0 + lg] : (int)s_toks[t0];
        const uint32_t* xc0 = (const uint32_t*)(X8_rot + (size_t)tok_c0 * DS_HIDDEN_VQ);
        const uint2*    xs0 = (const uint2*)(XS_rot + (size_t)tok_c0 * K_B);

        auto run_mat = [&](size_t w_off, size_t s_off, float& d0, float& d1, float& d2, float& d3) {
            const uint4* wbase = (const uint4*)(eb + w_off + (size_t)row0 * W_STR);
            const uint32_t* sr0 = (const uint32_t*)(eb + s_off + (size_t)r0 * S_STR);
            const uint32_t* sr1 = (const uint32_t*)(eb + s_off + (size_t)r1 * S_STR);
            d0 = d1 = d2 = d3 = 0.0f;
            int k0 = kt_beg * 5;
            ((uint4*)&sm.w[wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + k0 + lc);
            ((uint4*)&sm.w[wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + k0 + lc);
            if (lane < 16) ((uint4*)&sm.w[wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + k0 + 4);
            uint32_t sc0_cur = __ldcs(sr0 + kt_beg), sc1_cur = __ldcs(sr1 + kt_beg);
            __syncwarp();

            constexpr uint32_t SFA_ONE = (127u | (127u << 8));
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 nv0, nv1, nv2; uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < kt_end) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                uint2 sfb_v = __ldg(xs0 + kt);
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
                    uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
                    d_vq4d_extract4_bl(&sm.w[wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
                    d_vq4d_extract4_bl(&sm.w[wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
                    uint32_t sv = (grp < 2) ? sfb_v.x : sfb_v.y;
                    int sh_s = (grp & 1) * 16;
                    uint32_t sfb0 = (sv >> sh_s) & 0xFFu;
                    uint32_t sfb1 = (sv >> (sh_s + 8)) & 0xFFu;
                    int k32 = (kt * 8 + grp * 2) * 8;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    {
                        uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                        uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0));
                    }
                    {
                        uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                        uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1));
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                }
                if (kt + 1 < kt_end) {
                    __syncwarp();
                    ((uint4*)&sm.w[wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm.w[wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm.w[wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        };

        float g0, g1, g2, g3, u0, u1, u2, u3;
        run_mat(VQ_OFF_W1_W, VQ_OFF_W1_S, g0, g1, g2, g3);
        run_mat(VQ_OFF_W3_W, VQ_OFF_W3_S, u0, u1, u2, u3);
        __syncthreads();
        if constexpr (SK > 1) {
            sm.red.g[sk][loc_r0][c0] = g0; sm.red.g[sk][loc_r0][c1] = g1;
            sm.red.g[sk][loc_r1][c0] = g2; sm.red.g[sk][loc_r1][c1] = g3;
            sm.red.u[sk][loc_r0][c0] = u0; sm.red.u[sk][loc_r0][c1] = u1;
            sm.red.u[sk][loc_r1][c0] = u2; sm.red.u[sk][loc_r1][c1] = u3;
            __syncthreads();
            if (sk == 0) {
                #pragma unroll
                for (int k = 1; k < SK; ++k) {
                    g0 += sm.red.g[k][loc_r0][c0]; g1 += sm.red.g[k][loc_r0][c1];
                    g2 += sm.red.g[k][loc_r1][c0]; g3 += sm.red.g[k][loc_r1][c1];
                    u0 += sm.red.u[k][loc_r0][c0]; u1 += sm.red.u[k][loc_r0][c1];
                    u2 += sm.red.u[k][loc_r1][c0]; u3 += sm.red.u[k][loc_r1][c1];
                }
            }
            __syncthreads();
        }
        if (sk == 0) {
            if (c0 < n0) { sm.swg[c0][loc_r0] = swg_f32(g0, u0); sm.swg[c0][loc_r1] = swg_f32(g2, u2); }
            if (c1 < n0) { sm.swg[c1][loc_r0] = swg_f32(g1, u1); sm.swg[c1][loc_r1] = swg_f32(g3, u3); }
        }
        __syncthreads();

        // Fused WHT_32 + MXFP8 quantization directly in registers (1 warp = exact 32-elem MXFP8 block!)
        if (t0 + 8 >= cnt) d_pdl_signal();
        constexpr int SUB_BLKS = ROWS_PER_CTA / 32;
        int kb_base = blockIdx.x * SUB_BLKS;
        for (int task = wid; task < n0 * SUB_BLKS; task += NWARP) {
            int ti = task / SUB_BLKS;
            int sb = task % SUB_BLKS;
            float v = d_wht32_warp(sm.swg[ti][sb * 32 + lane]);
            float amax = fabsf(v);
            #pragma unroll
            for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
            uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
            float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;
            __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(v * inv_s);
            size_t i_row = (size_t)(s_ioff + t0 + ti);
            int kb = kb_base + sb;
            I8_rot_out[i_row * DS_INTER_VQ + kb * 32 + lane] = f8.__x;
            if (lane == 0) IS_rot_out[i_row * I_K_B + kb] = ue8;
        }
        if (t0 + 8 < cnt) __syncthreads();
    }
}

// KTV v8.8a: SM120 FP8-Codebook Hot Grouped Down-Det (reads MXFP8 I8_rot, IS_rot -> exact det_buf!)
// grid = dim3(DS_HIDDEN / 64, max_groups), block = 128 (ROWS_PER_CTA=64, SK=1 -> 1,231 GB/s!)
template <typename HotGroupT, int MAX_SPEC_TOKS, int ROWS_PER_CTA = 64, int SK = 1>
__global__ void k_vq4d_fp8_hot_grouped_down_det(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint32_t* __restrict__ layer_cb_f8,
    const HotGroupT* __restrict__ groups,
    int n_groups,
    const uint8_t* __restrict__ I8_rot,
    const uint8_t* __restrict__ IS_rot,
    float* __restrict__ det_buf,
    const int32_t* __restrict__ d_n_groups = nullptr
) {
    constexpr int N_RG = ROWS_PER_CTA / 16;
    constexpr int NWARP = N_RG * SK;
    int g_idx = blockIdx.y;
    int ng = (d_n_groups != nullptr) ? *d_n_groups : n_groups;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int rg = wid / SK, sk = wid % SK;
    int row0 = (blockIdx.x * N_RG + rg) * 16;
    if (g_idx >= ng || row0 >= DS_HIDDEN_VQ) return;

    __shared__ uint16_t s_toks[MAX_SPEC_TOKS], s_ks[MAX_SPEC_TOKS];
    __shared__ float s_wts[MAX_SPEC_TOKS];
    __shared__ uint16_t s_vslot, s_cnt, s_ioff;
    __shared__ alignas(16) uint32_t s_cb32[VQ_CB_HALF];
    __shared__ union {
        alignas(16) uint32_t w[NWARP][16][20];
        float red[SK][ROWS_PER_CTA][8];
    } sm;

    for (int ci = threadIdx.x; ci < (VQ_CB_HALF >> 2); ci += blockDim.x)
        ((uint4*)s_cb32)[ci] = ((const uint4*)layer_cb_f8)[ci];
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_cnt   = groups[g_idx].count;
        s_ioff  = groups[g_idx].inter_off;
    }
    __syncthreads();
    int cnt = s_cnt;
    if (threadIdx.x < cnt) {
        s_toks[threadIdx.x] = groups[g_idx].toks[threadIdx.x];
        s_ks[threadIdx.x]   = groups[g_idx].slot_ks[threadIdx.x];
        s_wts[threadIdx.x]  = groups[g_idx].wts[threadIdx.x];
    }
    __syncthreads();

    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_INTER_VQ / 64) * 20; // 720
    constexpr int S_STR = DS_INTER_VQ / 64;        // 36
    constexpr int N_KTILES = DS_INTER_VQ / 256;    // 9
    constexpr int ROW_U4 = W_STR >> 4;
    constexpr int K_B = DS_INTER_VQ >> 5;          // 72
    int kt_beg = (N_KTILES * sk) / SK;
    int kt_end = (N_KTILES * (sk + 1)) / SK;

    int lg = lane >> 2, lt = lane & 3;
    int r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3;
    int c0 = lt * 2, c1 = lt * 2 + 1;
    const uint4* wbase = (const uint4*)(eb + VQ_OFF_W2_W + (size_t)row0 * W_STR);
    const uint32_t* sr0 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r0 * S_STR);
    const uint32_t* sr1 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r1 * S_STR);
    auto lu = [&](uint32_t code) -> uint32_t {
        uint32_t v = s_cb32[code & 511u];
        return (code & 512u) ? (v ^ 0x80808080u) : v;
    };

    for (int t0 = 0; t0 < cnt; t0 += 8) {
        int n0 = ((cnt - t0) < 8) ? (cnt - t0) : 8;
        int i_row = (int)s_ioff + t0 + ((lg < n0) ? lg : 0);
        const uint32_t* xc0 = (const uint32_t*)(I8_rot + (size_t)i_row * DS_INTER_VQ);
        const uint2*    xs0 = (const uint2*)(IS_rot + (size_t)i_row * K_B);
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        constexpr uint32_t SFA_ONE = (127u | (127u << 8));
        if (kt_beg < kt_end) {
            int k0 = kt_beg * 5;
            ((uint4*)&sm.w[wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + k0 + lc);
            ((uint4*)&sm.w[wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + k0 + lc);
            if (lane < 16) ((uint4*)&sm.w[wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + k0 + 4);
            uint32_t sc0_cur = __ldcs(sr0 + kt_beg), sc1_cur = __ldcs(sr1 + kt_beg);
            __syncwarp();
            if (t0 == 0) d_pdl_wait();
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 nv0, nv1, nv2; uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < kt_end) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                uint2 sfb_v = __ldg(xs0 + kt);
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
                    uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
                    d_vq4d_extract4_bl(&sm.w[wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
                    d_vq4d_extract4_bl(&sm.w[wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
                    uint32_t sv = (grp < 2) ? sfb_v.x : sfb_v.y;
                    int sh_s = (grp & 1) * 16;
                    uint32_t sfb0 = (sv >> sh_s) & 0xFFu;
                    uint32_t sfb1 = (sv >> (sh_s + 8)) & 0xFFu;
                    int k32 = (kt * 8 + grp * 2) * 8;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    {
                        uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                        uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0));
                    }
                    {
                        uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                        uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1));
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                }
                if (kt + 1 < kt_end) {
                    __syncwarp();
                    ((uint4*)&sm.w[wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm.w[wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm.w[wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        }
        if constexpr (SK > 1) {
            __syncthreads();
            int loc_r0 = rg * 16 + lg, loc_r1 = loc_r0 + 8;
            sm.red[sk][loc_r0][c0] = d0; sm.red[sk][loc_r0][c1] = d1;
            sm.red[sk][loc_r1][c0] = d2; sm.red[sk][loc_r1][c1] = d3;
            __syncthreads();
            if (sk == 0) {
                #pragma unroll
                for (int k = 1; k < SK; ++k) {
                    d0 += sm.red[k][loc_r0][c0]; d1 += sm.red[k][loc_r0][c1];
                    d2 += sm.red[k][loc_r1][c0]; d3 += sm.red[k][loc_r1][c1];
                }
            }
        }
        if (t0 + 8 >= cnt) d_pdl_signal();
        if (sk == 0) {
            if (c0 < n0) {
                size_t o = ((size_t)s_toks[t0 + c0] * DS_TOP_K_VQ + (size_t)s_ks[t0 + c0]) * DS_HIDDEN_VQ;
                float w = s_wts[t0 + c0]; det_buf[o + r0] = d0 * w; det_buf[o + r1] = d2 * w;
            }
            if (c1 < n0) {
                size_t o = ((size_t)s_toks[t0 + c1] * DS_TOP_K_VQ + (size_t)s_ks[t0 + c1]) * DS_HIDDEN_VQ;
                float w = s_wts[t0 + c1]; det_buf[o + r0] = d1 * w; det_buf[o + r1] = d3 * w;
            }
        }
        if (t0 + 8 < cnt) __syncthreads();
    }
}

// ============================================================================
// KTV v9.0a: Zero-CPU-Sync L2-Shared Slice-16 FP8-Codebook VQ4D Multi-Slot MoE
// - Slices any expert with cnt > 16 into ceil(cnt/16) 16-token slices -> zero tail straggler!
// - Eliminates det_buf + reduce kernel + 40x cudaStreamSynchronize for C=4..16 (M = 17..256)!
// ============================================================================
struct SliceGroupGpu {
    uint16_t vram_slot;
    uint16_t count;
    uint16_t inter_off;
    uint16_t pad;
    uint16_t toks[16];
    float    wts[16];
};

// Autonomous 1-block O(total) Slice-16 group builder (TARGET_RES=0 for GPU0, 2 for GPU1)
// grid = 1, block = 256
template <uint8_t TARGET_RES, int N_EXP = 384, int TOP_K = DS_TOP_K_VQ>
__global__ void k_gpu_build_slice16_groups(
    const uint16_t* __restrict__ route_ids,
    const uint8_t* __restrict__ route_cpu,
    const float* __restrict__ route_w,
    const uint16_t* __restrict__ d_slot,
    int m_tokens,
    SliceGroupGpu* __restrict__ slices,
    int32_t* __restrict__ out_n_slices,
    int max_slices
) {
    __shared__ uint32_t s_cnt[N_EXP];
    __shared__ uint32_t s_off[N_EXP + 1];
    __shared__ uint32_t s_cur[N_EXP];
    __shared__ uint16_t s_tok[256 * TOP_K];
    __shared__ float    s_wt[256 * TOP_K];
    int total = m_tokens * TOP_K;
    for (int e = threadIdx.x; e < N_EXP; e += blockDim.x) s_cnt[e] = 0u;
    __syncthreads();
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        if (route_cpu[i] == TARGET_RES) {
            uint16_t eid = route_ids[i];
            if (eid < (uint16_t)N_EXP) atomicAdd(&s_cnt[eid], 1u);
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t acc = 0u;
        for (int e = 0; e < N_EXP; ++e) {
            s_off[e] = acc;
            s_cur[e] = acc;
            acc += s_cnt[e];
        }
        s_off[N_EXP] = acc;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < total; i += blockDim.x) {
        if (route_cpu[i] == TARGET_RES) {
            uint16_t eid = route_ids[i];
            if (eid < (uint16_t)N_EXP) {
                uint32_t idx = atomicAdd(&s_cur[eid], 1u);
                s_tok[idx] = (uint16_t)(i / TOP_K);
                s_wt[idx]  = route_w[i];
            }
        }
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int ns = 0;
    uint16_t ioff = 0u;
    for (int e = 0; e < N_EXP; ++e) {
        int c = (int)s_cnt[e];
        if (c == 0) continue;
        uint16_t vs = d_slot[e];
        int base = (int)s_off[e];
        for (int o = 0; o < c; o += 16) {
            if (ns >= max_slices) break;
            int n = (c - o < 16) ? (c - o) : 16;
            SliceGroupGpu& g = slices[ns++];
            g.vram_slot = vs;
            g.count = (uint16_t)n;
            g.inter_off = ioff;
            g.pad = 0u;
            for (int j = 0; j < n; ++j) {
                g.toks[j] = s_tok[base + o + j];
                g.wts[j]  = s_wt[base + o + j];
            }
            ioff += (uint16_t)n;
        }
    }
    *out_n_slices = ns;
}

template <int ROWS_PER_CTA = 32, int SK = 2>
__global__ void k_vq4d_fp8_slice16_gate_up(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint32_t* __restrict__ layer_cb_f8,
    const SliceGroupGpu* __restrict__ groups,
    int max_groups,
    const uint8_t* __restrict__ X8_rot,
    const uint8_t* __restrict__ XS_rot,
    uint8_t* __restrict__ I8_rot_out,
    uint8_t* __restrict__ IS_rot_out,
    const int32_t* __restrict__ d_n_groups = nullptr
) {
    constexpr int N_RG = ROWS_PER_CTA / 16, NWARP = N_RG * SK;
    int g_idx = blockIdx.y;
    int ng = (d_n_groups != nullptr) ? *d_n_groups : max_groups;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, rg = wid / SK, sk = wid % SK;
    int row0 = (blockIdx.x * N_RG + rg) * 16;
    if (g_idx >= ng || row0 >= DS_INTER_VQ) return;

    __shared__ uint16_t s_toks[16], s_vslot, s_cnt, s_ioff;
    __shared__ alignas(16) uint32_t s_cb32[VQ_CB_HALF];
    __shared__ union {
        alignas(16) uint32_t w[NWARP][16][20];
        struct { float g[SK][ROWS_PER_CTA][16]; float u[SK][ROWS_PER_CTA][16]; } red;
        float swg[16][ROWS_PER_CTA];
    } sm;

    for (int ci = threadIdx.x; ci < (VQ_CB_HALF >> 2); ci += blockDim.x)
        ((uint4*)s_cb32)[ci] = ((const uint4*)layer_cb_f8)[ci];
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_cnt   = groups[g_idx].count;
        s_ioff  = groups[g_idx].inter_off;
    }
    if (threadIdx.x < 16) s_toks[threadIdx.x] = groups[g_idx].toks[threadIdx.x];
    __syncthreads();

    int ntot = s_cnt, n0 = (ntot < 8) ? ntot : 8, n1 = (ntot > 8) ? (ntot - 8) : 0;
    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_HIDDEN_VQ / 64) * 20, S_STR = DS_HIDDEN_VQ / 64;
    constexpr int N_KTILES = DS_HIDDEN_VQ / 256, ROW_U4 = W_STR >> 4;
    constexpr int K_B = DS_HIDDEN_VQ >> 5, I_K_B = DS_INTER_VQ >> 5;
    int kt_beg = (N_KTILES * sk) / SK, kt_end = (N_KTILES * (sk + 1)) / SK;
    int lg = lane >> 2, lt = lane & 3, r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3, loc_r0 = rg * 16 + lg, loc_r1 = loc_r0 + 8;
    int c0 = lt * 2, c1 = lt * 2 + 1;
    auto lu = [&](uint32_t code) -> uint32_t { uint32_t v = s_cb32[code & 511u]; return (code & 512u) ? (v ^ 0x80808080u) : v; };
    auto swg_f32 = [](float ga, float ua) -> float {
        if (ga > 10.0f) ga = 10.0f;
        if (ua > 10.0f) ua = 10.0f;
        else if (ua < -10.0f) ua = -10.0f;
        return (ga / (1.0f + __expf(-ga))) * ua;
    };

    int tok_c0 = (lg < n0) ? (int)s_toks[lg] : (int)s_toks[0];
    int tok_c1 = (n1 > 0 && lg < n1) ? (int)s_toks[8 + lg] : tok_c0;
    const uint32_t* xc0 = (const uint32_t*)(X8_rot + (size_t)tok_c0 * DS_HIDDEN_VQ);
    const uint2*    xs0 = (const uint2*)(XS_rot + (size_t)tok_c0 * K_B);
    const uint32_t* xc1 = (const uint32_t*)(X8_rot + (size_t)tok_c1 * DS_HIDDEN_VQ);
    const uint2*    xs1 = (const uint2*)(XS_rot + (size_t)tok_c1 * K_B);

    auto run_mat = [&](size_t w_off, size_t s_off,
                       float& d0, float& d1, float& d2, float& d3,
                       float& e0, float& e1, float& e2, float& e3) {
        const uint4* wbase = (const uint4*)(eb + w_off + (size_t)row0 * W_STR);
        const uint32_t* sr0 = (const uint32_t*)(eb + s_off + (size_t)r0 * S_STR);
        const uint32_t* sr1 = (const uint32_t*)(eb + s_off + (size_t)r1 * S_STR);
        d0 = d1 = d2 = d3 = e0 = e1 = e2 = e3 = 0.0f;
        int k0 = kt_beg * 5;
        ((uint4*)&sm.w[wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + k0 + lc);
        ((uint4*)&sm.w[wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + k0 + lc);
        if (lane < 16) ((uint4*)&sm.w[wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + k0 + 4);
        uint32_t sc0_cur = __ldcs(sr0 + kt_beg), sc1_cur = __ldcs(sr1 + kt_beg);
        __syncwarp();
        constexpr uint32_t SFA_ONE = (127u | (127u << 8));
        if (n1 == 0) {
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 nv0, nv1, nv2; uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < kt_end) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                uint2 sfb_v = __ldg(xs0 + kt);
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
                    uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
                    d_vq4d_extract4_bl(&sm.w[wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
                    d_vq4d_extract4_bl(&sm.w[wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
                    uint32_t sv = (grp < 2) ? sfb_v.x : sfb_v.y;
                    int sh_s = (grp & 1) * 16;
                    uint32_t sfb0 = (sv >> sh_s) & 0xFFu, sfb1 = (sv >> (sh_s + 8)) & 0xFFu;
                    int k32 = (kt * 8 + grp * 2) * 8;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    {
                        uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                        uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0));
                    }
                    {
                        uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                        uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1));
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                }
                if (kt + 1 < kt_end) {
                    __syncwarp();
                    ((uint4*)&sm.w[wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm.w[wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm.w[wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        } else {
            for (int kt = kt_beg; kt < kt_end; ++kt) {
                uint4 nv0, nv1, nv2; uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
                if (kt + 1 < kt_end) {
                    int ko = (kt + 1) * 5;
                    nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                    nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                    if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                    sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
                }
                uint2 sfb_v0 = __ldg(xs0 + kt), sfb_v1 = __ldg(xs1 + kt);
                #pragma unroll
                for (int grp = 0; grp < 4; ++grp) {
                    float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
                    float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
                    uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
                    d_vq4d_extract4_bl(&sm.w[wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
                    d_vq4d_extract4_bl(&sm.w[wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
                    uint32_t sv0 = (grp < 2) ? sfb_v0.x : sfb_v0.y;
                    uint32_t sv1 = (grp < 2) ? sfb_v1.x : sfb_v1.y;
                    int sh_s = (grp & 1) * 16;
                    uint32_t sfb0_0 = (sv0 >> sh_s) & 0xFFu, sfb1_0 = (sv0 >> (sh_s + 8)) & 0xFFu;
                    uint32_t sfb0_1 = (sv1 >> sh_s) & 0xFFu, sfb1_1 = (sv1 >> (sh_s + 8)) & 0xFFu;
                    int k32 = (kt * 8 + grp * 2) * 8;
                    float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                    {
                        uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                        uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                        uint32_t c0b = __ldg(xc1 + k32 + lt), c1b = __ldg(xc1 + k32 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0_0));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb0_1));
                    }
                    {
                        uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                        uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                        uint32_t c0b = __ldg(xc1 + k32 + 8 + lt), c1b = __ldg(xc1 + k32 + 12 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1_0));
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb1_1));
                    }
                    d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                    e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1); e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3);
                }
                if (kt + 1 < kt_end) {
                    __syncwarp();
                    ((uint4*)&sm.w[wid][lr][0])[lc]     = nv0;
                    ((uint4*)&sm.w[wid][lr + 8][0])[lc] = nv1;
                    if (lane < 16) ((uint4*)&sm.w[wid][lane][0])[4] = nv2;
                    sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                    __syncwarp();
                }
            }
        }
    };

    float g0, g1, g2, g3, g4, g5, g6, g7;
    float u0, u1, u2, u3, u4, u5, u6, u7;
    run_mat(VQ_OFF_W1_W, VQ_OFF_W1_S, g0, g1, g2, g3, g4, g5, g6, g7);
    run_mat(VQ_OFF_W3_W, VQ_OFF_W3_S, u0, u1, u2, u3, u4, u5, u6, u7);
    __syncthreads();
    if constexpr (SK > 1) {
        sm.red.g[sk][loc_r0][c0] = g0; sm.red.g[sk][loc_r0][c1] = g1;
        sm.red.g[sk][loc_r1][c0] = g2; sm.red.g[sk][loc_r1][c1] = g3;
        sm.red.u[sk][loc_r0][c0] = u0; sm.red.u[sk][loc_r0][c1] = u1;
        sm.red.u[sk][loc_r1][c0] = u2; sm.red.u[sk][loc_r1][c1] = u3;
        if (n1 > 0) {
            sm.red.g[sk][loc_r0][8 + c0] = g4; sm.red.g[sk][loc_r0][8 + c1] = g5;
            sm.red.g[sk][loc_r1][8 + c0] = g6; sm.red.g[sk][loc_r1][8 + c1] = g7;
            sm.red.u[sk][loc_r0][8 + c0] = u4; sm.red.u[sk][loc_r0][8 + c1] = u5;
            sm.red.u[sk][loc_r1][8 + c0] = u6; sm.red.u[sk][loc_r1][8 + c1] = u7;
        }
        __syncthreads();
        if (sk == 0) {
            #pragma unroll
            for (int k = 1; k < SK; ++k) {
                g0 += sm.red.g[k][loc_r0][c0]; g1 += sm.red.g[k][loc_r0][c1];
                g2 += sm.red.g[k][loc_r1][c0]; g3 += sm.red.g[k][loc_r1][c1];
                u0 += sm.red.u[k][loc_r0][c0]; u1 += sm.red.u[k][loc_r0][c1];
                u2 += sm.red.u[k][loc_r1][c0]; u3 += sm.red.u[k][loc_r1][c1];
                if (n1 > 0) {
                    g4 += sm.red.g[k][loc_r0][8 + c0]; g5 += sm.red.g[k][loc_r0][8 + c1];
                    g6 += sm.red.g[k][loc_r1][8 + c0]; g7 += sm.red.g[k][loc_r1][8 + c1];
                    u4 += sm.red.u[k][loc_r0][8 + c0]; u5 += sm.red.u[k][loc_r0][8 + c1];
                    u6 += sm.red.u[k][loc_r1][8 + c0]; u7 += sm.red.u[k][loc_r1][8 + c1];
                }
            }
        }
        __syncthreads();
    }
    if (sk == 0) {
        if (c0 < n0) { sm.swg[c0][loc_r0] = swg_f32(g0, u0); sm.swg[c0][loc_r1] = swg_f32(g2, u2); }
        if (c1 < n0) { sm.swg[c1][loc_r0] = swg_f32(g1, u1); sm.swg[c1][loc_r1] = swg_f32(g3, u3); }
        if (c0 < n1) { sm.swg[8 + c0][loc_r0] = swg_f32(g4, u4); sm.swg[8 + c0][loc_r1] = swg_f32(g6, u6); }
        if (c1 < n1) { sm.swg[8 + c1][loc_r0] = swg_f32(g5, u5); sm.swg[8 + c1][loc_r1] = swg_f32(g7, u7); }
    }
    __syncthreads();
    constexpr int SUB_BLKS = ROWS_PER_CTA / 32;
    int kb_base = blockIdx.x * SUB_BLKS;
    for (int task = wid; task < ntot * SUB_BLKS; task += NWARP) {
        int ti = task / SUB_BLKS, sb = task % SUB_BLKS;
        float v = d_wht32_warp(sm.swg[ti][sb * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
        uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
        float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;
        __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(v * inv_s);
        size_t i_row = (size_t)(s_ioff + ti);
        int kb = kb_base + sb;
        I8_rot_out[i_row * DS_INTER_VQ + kb * 32 + lane] = f8.__x;
        if (lane == 0) IS_rot_out[i_row * I_K_B + kb] = ue8;
    }
}

__global__ void k_vq4d_fp8_slice16_down_atomic(
    const uint8_t* __restrict__ vram_exp_slab,
    const uint32_t* __restrict__ layer_cb_f8,
    const SliceGroupGpu* __restrict__ groups,
    int max_groups,
    const uint8_t* __restrict__ I8_rot,
    const uint8_t* __restrict__ IS_rot,
    float* __restrict__ ffn_out,
    const int32_t* __restrict__ d_n_groups = nullptr
) {
    int g_idx = blockIdx.y;
    int ng = (d_n_groups != nullptr) ? *d_n_groups : max_groups;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (g_idx >= ng || row0 >= DS_HIDDEN_VQ) return;
    __shared__ uint16_t s_toks[16], s_vslot, s_cnt, s_ioff;
    __shared__ float s_wts[16];
    __shared__ alignas(16) uint32_t s_cb32[VQ_CB_HALF];
    __shared__ alignas(16) uint32_t sm_w[4][16][20];
    for (int ci = threadIdx.x; ci < (VQ_CB_HALF >> 2); ci += blockDim.x)
        ((uint4*)s_cb32)[ci] = ((const uint4*)layer_cb_f8)[ci];
    if (threadIdx.x == 0) {
        s_vslot = groups[g_idx].vram_slot;
        s_cnt   = groups[g_idx].count;
        s_ioff  = groups[g_idx].inter_off;
    }
    if (threadIdx.x < 16) {
        s_toks[threadIdx.x] = groups[g_idx].toks[threadIdx.x];
        s_wts[threadIdx.x]  = groups[g_idx].wts[threadIdx.x];
    }
    __syncthreads();
    int ntot = s_cnt, n0 = (ntot < 8) ? ntot : 8, n1 = (ntot > 8) ? (ntot - 8) : 0;
    const uint8_t* eb = vram_exp_slab + (size_t)s_vslot * VQ_TOTAL_BYTES;
    constexpr int W_STR = (DS_INTER_VQ / 64) * 20, S_STR = DS_INTER_VQ / 64;
    constexpr int N_KTILES = DS_INTER_VQ / 256, ROW_U4 = W_STR >> 4, K_B = DS_INTER_VQ >> 5;
    int lg = lane >> 2, lt = lane & 3, r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3, c0 = lt * 2, c1 = lt * 2 + 1;
    const uint4* wbase = (const uint4*)(eb + VQ_OFF_W2_W + (size_t)row0 * W_STR);
    const uint32_t* sr0 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r0 * S_STR);
    const uint32_t* sr1 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r1 * S_STR);
    auto lu = [&](uint32_t code) -> uint32_t { uint32_t v = s_cb32[code & 511u]; return (code & 512u) ? (v ^ 0x80808080u) : v; };

    int ir0 = (int)s_ioff + ((lg < n0) ? lg : 0);
    int ir1 = (int)s_ioff + 8 + ((n1 > 0 && lg < n1) ? lg : 0);
    const uint32_t* xc0 = (const uint32_t*)(I8_rot + (size_t)ir0 * DS_INTER_VQ);
    const uint2*    xs0 = (const uint2*)(IS_rot + (size_t)ir0 * K_B);
    const uint32_t* xc1 = (const uint32_t*)(I8_rot + (size_t)ir1 * DS_INTER_VQ);
    const uint2*    xs1 = (const uint2*)(IS_rot + (size_t)ir1 * K_B);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    constexpr uint32_t SFA_ONE = (127u | (127u << 8));
    ((uint4*)&sm_w[wid][lr][0])[lc]     = __ldcs(wbase + (size_t)lr * ROW_U4 + lc);
    ((uint4*)&sm_w[wid][lr + 8][0])[lc] = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + lc);
    if (lane < 16) ((uint4*)&sm_w[wid][lane][0])[4] = __ldcs(wbase + (size_t)lane * ROW_U4 + 4);
    uint32_t sc0_cur = __ldcs(sr0), sc1_cur = __ldcs(sr1);
    __syncwarp();
    if (n1 == 0) {
        for (int kt = 0; kt < N_KTILES; ++kt) {
            uint4 nv0, nv1, nv2; uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
            if (kt + 1 < N_KTILES) {
                int ko = (kt + 1) * 5;
                nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
            }
            uint2 sfb_v0 = __ldg(xs0 + kt);
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
                float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
                uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
                d_vq4d_extract4_bl(&sm_w[wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
                d_vq4d_extract4_bl(&sm_w[wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
                uint32_t sv0 = (grp < 2) ? sfb_v0.x : sfb_v0.y;
                int sh_s = (grp & 1) * 16;
                uint32_t sfb0_0 = (sv0 >> sh_s) & 0xFFu, sfb1_0 = (sv0 >> (sh_s + 8)) & 0xFFu;
                int k32 = (kt * 8 + grp * 2) * 8;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                {
                    uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                    uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0_0));
                }
                {
                    uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                    uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1_0));
                }
                d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
            }
            if (kt + 1 < N_KTILES) {
                __syncwarp();
                ((uint4*)&sm_w[wid][lr][0])[lc]     = nv0;
                ((uint4*)&sm_w[wid][lr + 8][0])[lc] = nv1;
                if (lane < 16) ((uint4*)&sm_w[wid][lane][0])[4] = nv2;
                sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                __syncwarp();
            }
        }
    } else {
        for (int kt = 0; kt < N_KTILES; ++kt) {
            uint4 nv0, nv1, nv2; uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
            if (kt + 1 < N_KTILES) {
                int ko = (kt + 1) * 5;
                nv0 = __ldcs(wbase + (size_t)lr * ROW_U4 + ko + lc);
                nv1 = __ldcs(wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
                if (lane < 16) nv2 = __ldcs(wbase + (size_t)lane * ROW_U4 + ko + 4);
                sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
            }
            uint2 sfb_v0 = __ldg(xs0 + kt), sfb_v1 = __ldg(xs1 + kt);
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
                float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
                uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
                d_vq4d_extract4_bl(&sm_w[wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
                d_vq4d_extract4_bl(&sm_w[wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
                uint32_t sv0 = (grp < 2) ? sfb_v0.x : sfb_v0.y;
                uint32_t sv1 = (grp < 2) ? sfb_v1.x : sfb_v1.y;
                int sh_s = (grp & 1) * 16;
                uint32_t sfb0_0 = (sv0 >> sh_s) & 0xFFu, sfb1_0 = (sv0 >> (sh_s + 8)) & 0xFFu;
                uint32_t sfb0_1 = (sv1 >> sh_s) & 0xFFu, sfb1_1 = (sv1 >> (sh_s + 8)) & 0xFFu;
                int k32 = (kt * 8 + grp * 2) * 8;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                {
                    uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                    uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                    uint32_t c0b = __ldg(xc1 + k32 + lt), c1b = __ldg(xc1 + k32 + 4 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0_0));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb0_1));
                }
                {
                    uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                    uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                    uint32_t c0b = __ldg(xc1 + k32 + 8 + lt), c1b = __ldg(xc1 + k32 + 12 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1_0));
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb1_1));
                }
                d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1); e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3);
            }
            if (kt + 1 < N_KTILES) {
                __syncwarp();
                ((uint4*)&sm_w[wid][lr][0])[lc]     = nv0;
                ((uint4*)&sm_w[wid][lr + 8][0])[lc] = nv1;
                if (lane < 16) ((uint4*)&sm_w[wid][lane][0])[4] = nv2;
                sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
                __syncwarp();
            }
        }
    }
    auto add_o = [&](int idx_l, float v0, float v1) {
        int tok = s_toks[idx_l];
        float w = s_wts[idx_l];
        atomicAdd(&ffn_out[(size_t)tok * DS_HIDDEN_VQ + r0], v0 * w);
        atomicAdd(&ffn_out[(size_t)tok * DS_HIDDEN_VQ + r1], v1 * w);
    };
    if (c0 < n0) add_o(c0, d0, d2);
    if (c1 < n0) add_o(c1, d1, d3);
    if (c0 < n1) add_o(8 + c0, e0, e2);
    if (c1 < n1) add_o(8 + c1, e1, e3);
}

// KTV v9.0a: Fused Swizzled-MXFP8 -> WHT_32 BF16 (used on GPU 1 after 2x-smaller MXFP8 d1_x RX!)
// grid = dim3((K/32 + 3)/4, M), block = 128
__global__ void k_mxfp8_swz_to_bf16_wht32(
    const uint8_t* __restrict__ X_fp8,
    const uint8_t* __restrict__ X_swz,
    __nv_bfloat16* __restrict__ dst_bf16,
    int M, int K
) {
    int r = blockIdx.y;
    int kb = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int K_sc = K >> 5;
    if (r >= M || kb >= K_sc) return;
    int k_tiles = (K_sc + 3) >> 2;
    size_t swz_idx = ((size_t)(r >> 7) * k_tiles + (kb >> 2)) * 512
                   + (size_t)((r & 127) & 31) * 16 + (size_t)((r & 127) >> 5) * 4 + (kb & 3);
    uint8_t ue8 = X_swz[swz_idx];
    float sc = __uint_as_float((uint32_t)ue8 << 23);
    size_t idx = (size_t)r * K + (size_t)kb * 32 + lane;
    __nv_fp8_e4m3 q; q.__x = X_fp8[idx];
    float v = d_wht32_warp((float)q * sc);
    dst_bf16[idx] = __float2bfloat16(v);
}

// ============================================================================
// KTV v9.23: On-Chip Fused SM120a FP8-Codebook VQ4D Prefill Kernels (0 B Unpack Writeback!)
// For small/medium expert batches (cnt <= 32): eliminates 70.8 MB FP8 unpack write + cuBLASLt re-read (3x..6x less DRAM!)
// ============================================================================
__global__ void k_gather_rot_bf16_to_vq4d_mxfp8(
    const __nv_bfloat16* __restrict__ X_rot_all,
    const int32_t* __restrict__ d_toks,
    uint8_t* __restrict__ dst_x8,
    uint8_t* __restrict__ dst_xs,
    int cnt, int K
) {
    int r = blockIdx.y;
    int kb = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int K_B = K >> 5;
    if (r >= cnt || kb >= K_B) return;
    int tok = d_toks[r];
    float v = __bfloat162float(X_rot_all[(size_t)tok * K + (size_t)kb * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
    uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
    float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;
    __nv_fp8_e4m3 f8(v * inv_s);
    dst_x8[(size_t)r * K + (size_t)kb * 32 + lane] = f8.__x;
    if (lane == 0) dst_xs[(size_t)r * K_B + kb] = ue8;
}

__global__ void k_vq4d_fp8_prefill_gate_up(
    const uint8_t* __restrict__ eb,
    const uint32_t* __restrict__ layer_cb_f8,
    const uint8_t* __restrict__ X8_rot,
    const uint8_t* __restrict__ XS_rot,
    int cnt,
    uint8_t* __restrict__ I8_rot_out,
    uint8_t* __restrict__ IS_rot_out
) {
    constexpr int ROWS_PER_CTA = 64, SK = 2, N_RG = 4, NWARP = 8;
    int t_base = blockIdx.y * 16;
    if (t_base >= cnt) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31, rg = wid / SK, sk = wid % SK;
    int row0 = (blockIdx.x * N_RG + rg) * 16;
    if (row0 >= DS_INTER_VQ) return;

    __shared__ alignas(16) uint32_t s_cb32[VQ_CB_HALF];
    __shared__ union {
        alignas(16) uint32_t w[2][NWARP][16][20];
        struct { float g[SK][ROWS_PER_CTA][16]; float u[SK][ROWS_PER_CTA][16]; } red;
        float swg[16][ROWS_PER_CTA];
    } sm;
    for (int ci = threadIdx.x; ci < (VQ_CB_HALF >> 2); ci += blockDim.x)
        ((uint4*)s_cb32)[ci] = ((const uint4*)layer_cb_f8)[ci];
    __syncthreads();

    int ntot = ((cnt - t_base) < 16) ? (cnt - t_base) : 16;
    int n0 = (ntot < 8) ? ntot : 8, n1 = (ntot > 8) ? (ntot - 8) : 0;
    constexpr int W_STR = (DS_HIDDEN_VQ / 64) * 20, S_STR = DS_HIDDEN_VQ / 64;
    constexpr int N_KTILES = DS_HIDDEN_VQ / 256, ROW_U4 = W_STR >> 4;
    constexpr int K_B = DS_HIDDEN_VQ >> 5, I_K_B = DS_INTER_VQ >> 5;
    int kt_beg = (N_KTILES * sk) / SK, kt_end = (N_KTILES * (sk + 1)) / SK;
    int lg = lane >> 2, lt = lane & 3, r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3, loc_r0 = rg * 16 + lg, loc_r1 = loc_r0 + 8;
    int c0 = lt * 2, c1 = lt * 2 + 1;
    auto lu = [&](uint32_t code) -> uint32_t { uint32_t v = s_cb32[code & 511u]; return (code & 512u) ? (v ^ 0x80808080u) : v; };
    auto swg_f32 = [](float ga, float ua) -> float {
        if (ga > 10.0f) ga = 10.0f;
        if (ua > 10.0f) ua = 10.0f;
        else if (ua < -10.0f) ua = -10.0f;
        return (ga / (1.0f + __expf(-ga))) * ua;
    };

    int r_c0 = t_base + ((lg < n0) ? lg : 0);
    int r_c1 = t_base + ((n1 > 0 && lg < n1) ? (8 + lg) : 0);
    const uint32_t* xc0 = (const uint32_t*)(X8_rot + (size_t)r_c0 * DS_HIDDEN_VQ);
    const uint2*    xs0 = (const uint2*)(XS_rot + (size_t)r_c0 * K_B);
    const uint32_t* xc1 = (const uint32_t*)(X8_rot + (size_t)r_c1 * DS_HIDDEN_VQ);
    const uint2*    xs1 = (const uint2*)(XS_rot + (size_t)r_c1 * K_B);

    auto run_mat = [&](size_t w_off, size_t s_off,
                       float& d0, float& d1, float& d2, float& d3,
                       float& e0, float& e1, float& e2, float& e3) {
        const uint4* wbase = (const uint4*)(eb + w_off + (size_t)row0 * W_STR);
        const uint32_t* sr0 = (const uint32_t*)(eb + s_off + (size_t)r0 * S_STR);
        const uint32_t* sr1 = (const uint32_t*)(eb + s_off + (size_t)r1 * S_STR);
        d0 = d1 = d2 = d3 = e0 = e1 = e2 = e3 = 0.0f;
        auto issue_kt = [&](int kt_i, int stage) {
            int ko = kt_i * 5;
            d_cp_async_cg_16(&((uint4*)&sm.w[stage][wid][lr][0])[lc],     wbase + (size_t)lr * ROW_U4 + ko + lc);
            d_cp_async_cg_16(&((uint4*)&sm.w[stage][wid][lr + 8][0])[lc], wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
            if (lane < 16) d_cp_async_cg_16(&((uint4*)&sm.w[stage][wid][lane][0])[4], wbase + (size_t)lane * ROW_U4 + ko + 4);
            d_cp_async_commit();
        };
        issue_kt(kt_beg, 0);
        uint32_t sc0_cur = __ldcs(sr0 + kt_beg), sc1_cur = __ldcs(sr1 + kt_beg);
        d_cp_async_wait<0>();
        __syncwarp();
        constexpr uint32_t SFA_ONE = (127u | (127u << 8));
        for (int kt = kt_beg; kt < kt_end; ++kt) {
            int cur = (kt - kt_beg) & 1, nxt = cur ^ 1;
            uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
            if (kt + 1 < kt_end) {
                issue_kt(kt + 1, nxt);
                sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
            }
            uint2 sfb_v0 = __ldg(xs0 + kt);
            uint2 sfb_v1 = (n1 > 0) ? __ldg(xs1 + kt) : sfb_v0;
            #pragma unroll
            for (int grp = 0; grp < 4; ++grp) {
                float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
                float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
                uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
                d_vq4d_extract4_bl(&sm.w[cur][wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
                d_vq4d_extract4_bl(&sm.w[cur][wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
                uint32_t sv0 = (grp < 2) ? sfb_v0.x : sfb_v0.y;
                uint32_t sv1 = (grp < 2) ? sfb_v1.x : sfb_v1.y;
                int sh_s = (grp & 1) * 16;
                uint32_t sfb0_0 = (sv0 >> sh_s) & 0xFFu, sfb1_0 = (sv0 >> (sh_s + 8)) & 0xFFu;
                uint32_t sfb0_1 = (sv1 >> sh_s) & 0xFFu, sfb1_1 = (sv1 >> (sh_s + 8)) & 0xFFu;
                int k32 = (kt * 8 + grp * 2) * 8;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                {
                    uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                    uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0_0));
                    if (n1 > 0) {
                        uint32_t c0b = __ldg(xc1 + k32 + lt), c1b = __ldg(xc1 + k32 + 4 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb0_1));
                    }
                }
                {
                    uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                    uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1_0));
                    if (n1 > 0) {
                        uint32_t c0b = __ldg(xc1 + k32 + 8 + lt), c1b = __ldg(xc1 + k32 + 12 + lt);
                        asm volatile(
                            "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                            : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb1_1));
                    }
                }
                d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
                if (n1 > 0) { e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1); e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3); }
            }
            if (kt + 1 < kt_end) {
                d_cp_async_wait<0>();
                __syncwarp();
                sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
            }
        }
    };

    float g0, g1, g2, g3, g4, g5, g6, g7;
    float u0, u1, u2, u3, u4, u5, u6, u7;
    run_mat(VQ_OFF_W1_W, VQ_OFF_W1_S, g0, g1, g2, g3, g4, g5, g6, g7);
    run_mat(VQ_OFF_W3_W, VQ_OFF_W3_S, u0, u1, u2, u3, u4, u5, u6, u7);
    __syncthreads();
    sm.red.g[sk][loc_r0][c0] = g0; sm.red.g[sk][loc_r0][c1] = g1;
    sm.red.g[sk][loc_r1][c0] = g2; sm.red.g[sk][loc_r1][c1] = g3;
    sm.red.u[sk][loc_r0][c0] = u0; sm.red.u[sk][loc_r0][c1] = u1;
    sm.red.u[sk][loc_r1][c0] = u2; sm.red.u[sk][loc_r1][c1] = u3;
    if (n1 > 0) {
        sm.red.g[sk][loc_r0][8 + c0] = g4; sm.red.g[sk][loc_r0][8 + c1] = g5;
        sm.red.g[sk][loc_r1][8 + c0] = g6; sm.red.g[sk][loc_r1][8 + c1] = g7;
        sm.red.u[sk][loc_r0][8 + c0] = u4; sm.red.u[sk][loc_r0][8 + c1] = u5;
        sm.red.u[sk][loc_r1][8 + c0] = u6; sm.red.u[sk][loc_r1][8 + c1] = u7;
    }
    __syncthreads();
    if (sk == 0) {
        g0 += sm.red.g[1][loc_r0][c0]; g1 += sm.red.g[1][loc_r0][c1];
        g2 += sm.red.g[1][loc_r1][c0]; g3 += sm.red.g[1][loc_r1][c1];
        u0 += sm.red.u[1][loc_r0][c0]; u1 += sm.red.u[1][loc_r0][c1];
        u2 += sm.red.u[1][loc_r1][c0]; u3 += sm.red.u[1][loc_r1][c1];
        if (n1 > 0) {
            g4 += sm.red.g[1][loc_r0][8 + c0]; g5 += sm.red.g[1][loc_r0][8 + c1];
            g6 += sm.red.g[1][loc_r1][8 + c0]; g7 += sm.red.g[1][loc_r1][8 + c1];
            u4 += sm.red.u[1][loc_r0][8 + c0]; u5 += sm.red.u[1][loc_r0][8 + c1];
            u6 += sm.red.u[1][loc_r1][8 + c0]; u7 += sm.red.u[1][loc_r1][8 + c1];
        }
    }
    __syncthreads();
    if (sk == 0) {
        if (c0 < n0) { sm.swg[c0][loc_r0] = swg_f32(g0, u0); sm.swg[c0][loc_r1] = swg_f32(g2, u2); }
        if (c1 < n0) { sm.swg[c1][loc_r0] = swg_f32(g1, u1); sm.swg[c1][loc_r1] = swg_f32(g3, u3); }
        if (c0 < n1) { sm.swg[8 + c0][loc_r0] = swg_f32(g4, u4); sm.swg[8 + c0][loc_r1] = swg_f32(g6, u6); }
        if (c1 < n1) { sm.swg[8 + c1][loc_r0] = swg_f32(g5, u5); sm.swg[8 + c1][loc_r1] = swg_f32(g7, u7); }
    }
    __syncthreads();
    constexpr int SUB_BLKS = 2;
    int kb_base = blockIdx.x * SUB_BLKS;
    for (int task = wid; task < ntot * SUB_BLKS; task += NWARP) {
        int ti = task / SUB_BLKS, sb = task % SUB_BLKS;
        float v = d_wht32_warp(sm.swg[ti][sb * 32 + lane]);
        float amax = fabsf(v);
        #pragma unroll
        for (int s = 16; s >= 1; s >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, s));
        uint8_t ue8 = (isfinite(amax) && amax > 0.0f) ? d_vq4d_f32_to_ue8m0_ceil(amax) : 127u;
        float inv_s = (isfinite(amax) && amax > 0.0f) ? __uint_as_float((254u - (uint32_t)ue8) << 23) : 1.0f;
        __nv_fp8_e4m3 f8(v * inv_s);
        size_t i_row = (size_t)(t_base + ti);
        int kb = kb_base + sb;
        I8_rot_out[i_row * DS_INTER_VQ + kb * 32 + lane] = f8.__x;
        if (lane == 0) IS_rot_out[i_row * I_K_B + kb] = ue8;
    }
}

__global__ void k_vq4d_fp8_prefill_down_scatter(
    const uint8_t* __restrict__ eb,
    const uint32_t* __restrict__ layer_cb_f8,
    const uint8_t* __restrict__ I8_rot,
    const uint8_t* __restrict__ IS_rot,
    const int32_t* __restrict__ d_toks,
    const float* __restrict__ d_wts,
    int cnt,
    float* __restrict__ ffn_out
) {
    int t_base = blockIdx.y * 16;
    if (t_base >= cnt) return;
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x * 4 + wid) * 16;
    if (row0 >= DS_HIDDEN_VQ) return;

    __shared__ int32_t s_toks[16];
    __shared__ float   s_wts[16];
    __shared__ alignas(16) uint32_t s_cb32[VQ_CB_HALF];
    __shared__ alignas(16) uint32_t sm_w[2][4][16][20];
    for (int ci = threadIdx.x; ci < (VQ_CB_HALF >> 2); ci += blockDim.x)
        ((uint4*)s_cb32)[ci] = ((const uint4*)layer_cb_f8)[ci];
    int ntot = ((cnt - t_base) < 16) ? (cnt - t_base) : 16;
    if (threadIdx.x < ntot) {
        s_toks[threadIdx.x] = d_toks[t_base + threadIdx.x];
        s_wts[threadIdx.x]  = d_wts[t_base + threadIdx.x];
    }
    __syncthreads();

    int n0 = (ntot < 8) ? ntot : 8, n1 = (ntot > 8) ? (ntot - 8) : 0;
    constexpr int W_STR = (DS_INTER_VQ / 64) * 20, S_STR = DS_INTER_VQ / 64;
    constexpr int N_KTILES = DS_INTER_VQ / 256, ROW_U4 = W_STR >> 4, K_B = DS_INTER_VQ >> 5;
    int lg = lane >> 2, lt = lane & 3, r0 = row0 + lg, r1 = row0 + lg + 8;
    int lr = lane >> 2, lc = lane & 3, c0 = lt * 2, c1 = lt * 2 + 1;
    const uint4* wbase = (const uint4*)(eb + VQ_OFF_W2_W + (size_t)row0 * W_STR);
    const uint32_t* sr0 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r0 * S_STR);
    const uint32_t* sr1 = (const uint32_t*)(eb + VQ_OFF_W2_S + (size_t)r1 * S_STR);
    auto lu = [&](uint32_t code) -> uint32_t { uint32_t v = s_cb32[code & 511u]; return (code & 512u) ? (v ^ 0x80808080u) : v; };

    int ir0 = t_base + ((lg < n0) ? lg : 0);
    int ir1 = t_base + ((n1 > 0 && lg < n1) ? (8 + lg) : 0);
    const uint32_t* xc0 = (const uint32_t*)(I8_rot + (size_t)ir0 * DS_INTER_VQ);
    const uint2*    xs0 = (const uint2*)(IS_rot + (size_t)ir0 * K_B);
    const uint32_t* xc1 = (const uint32_t*)(I8_rot + (size_t)ir1 * DS_INTER_VQ);
    const uint2*    xs1 = (const uint2*)(IS_rot + (size_t)ir1 * K_B);
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
    constexpr uint32_t SFA_ONE = (127u | (127u << 8));
    auto issue_kt = [&](int kt_i, int stage) {
        int ko = kt_i * 5;
        d_cp_async_cg_16(&((uint4*)&sm_w[stage][wid][lr][0])[lc],     wbase + (size_t)lr * ROW_U4 + ko + lc);
        d_cp_async_cg_16(&((uint4*)&sm_w[stage][wid][lr + 8][0])[lc], wbase + (size_t)(lr + 8) * ROW_U4 + ko + lc);
        if (lane < 16) d_cp_async_cg_16(&((uint4*)&sm_w[stage][wid][lane][0])[4], wbase + (size_t)lane * ROW_U4 + ko + 4);
        d_cp_async_commit();
    };
    issue_kt(0, 0);
    uint32_t sc0_cur = __ldcs(sr0), sc1_cur = __ldcs(sr1);
    d_cp_async_wait<0>();
    __syncwarp();
    for (int kt = 0; kt < N_KTILES; ++kt) {
        int cur = kt & 1, nxt = cur ^ 1;
        uint32_t sc0_nxt = 0u, sc1_nxt = 0u;
        if (kt + 1 < N_KTILES) {
            issue_kt(kt + 1, nxt);
            sc0_nxt = __ldcs(sr0 + kt + 1); sc1_nxt = __ldcs(sr1 + kt + 1);
        }
        uint2 sfb_v0 = __ldg(xs0 + kt);
        uint2 sfb_v1 = (n1 > 0) ? __ldg(xs1 + kt) : sfb_v0;
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            float sc0 = d_ue4m4_to_f32_div64((sc0_cur >> (grp * 8)) & 0xFFu);
            float sc1 = d_ue4m4_to_f32_div64((sc1_cur >> (grp * 8)) & 0xFFu);
            uint32_t ra0, ra1, ra2, ra3, rb0, rb1, rb2, rb3;
            d_vq4d_extract4_bl(&sm_w[cur][wid][lg][grp * 5], lt, ra0, ra1, ra2, ra3);
            d_vq4d_extract4_bl(&sm_w[cur][wid][lg + 8][grp * 5], lt, rb0, rb1, rb2, rb3);
            uint32_t sv0 = (grp < 2) ? sfb_v0.x : sfb_v0.y;
            uint32_t sv1 = (grp < 2) ? sfb_v1.x : sfb_v1.y;
            int sh_s = (grp & 1) * 16;
            uint32_t sfb0_0 = (sv0 >> sh_s) & 0xFFu, sfb1_0 = (sv0 >> (sh_s + 8)) & 0xFFu;
            uint32_t sfb0_1 = (sv1 >> sh_s) & 0xFFu, sfb1_1 = (sv1 >> (sh_s + 8)) & 0xFFu;
            int k32 = (kt * 8 + grp * 2) * 8;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            {
                uint32_t a0 = lu(ra0), a1 = lu(rb0), a2 = lu(ra1), a3 = lu(rb1);
                uint32_t b0 = __ldg(xc0 + k32 + lt), b1 = __ldg(xc0 + k32 + 4 + lt);
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                    : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb0_0));
                if (n1 > 0) {
                    uint32_t c0b = __ldg(xc1 + k32 + lt), c1b = __ldg(xc1 + k32 + 4 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb0_1));
                }
            }
            {
                uint32_t a0 = lu(ra2), a1 = lu(rb2), a2 = lu(ra3), a3 = lu(rb3);
                uint32_t b0 = __ldg(xc0 + k32 + 8 + lt), b1 = __ldg(xc0 + k32 + 12 + lt);
                asm volatile(
                    "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                    "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                    : "+f"(p0), "+f"(p1), "+f"(p2), "+f"(p3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(SFA_ONE), "r"(sfb1_0));
                if (n1 > 0) {
                    uint32_t c0b = __ldg(xc1 + k32 + 8 + lt), c1b = __ldg(xc1 + k32 + 12 + lt);
                    asm volatile(
                        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};\n"
                        : "+f"(q0), "+f"(q1), "+f"(q2), "+f"(q3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(c0b), "r"(c1b), "r"(SFA_ONE), "r"(sfb1_1));
                }
            }
            d0 = fmaf(sc0, p0, d0); d1 = fmaf(sc0, p1, d1); d2 = fmaf(sc1, p2, d2); d3 = fmaf(sc1, p3, d3);
            if (n1 > 0) { e0 = fmaf(sc0, q0, e0); e1 = fmaf(sc0, q1, e1); e2 = fmaf(sc1, q2, e2); e3 = fmaf(sc1, q3, e3); }
        }
        if (kt + 1 < N_KTILES) {
            d_cp_async_wait<0>();
            __syncwarp();
            sc0_cur = sc0_nxt; sc1_cur = sc1_nxt;
        }
    }
    auto add_o = [&](int idx_l, float v0, float v1) {
        int tok = s_toks[idx_l];
        float w = s_wts[idx_l];
        atomicAdd(&ffn_out[(size_t)tok * DS_HIDDEN_VQ + r0], v0 * w);
        atomicAdd(&ffn_out[(size_t)tok * DS_HIDDEN_VQ + r1], v1 * w);
    };
    if (c0 < n0) add_o(c0, d0, d2);
    if (c1 < n0) add_o(c1, d1, d3);
    if (c0 < n1) add_o(8 + c0, e0, e2);
    if (c1 < n1) add_o(8 + c1, e1, e3);
}

} // namespace ktv_vq4d
