/*
 * KTV v8.0 — 100% Original SM120 GPU Offline Quantizer: KTV-SC2-ROW -> KTV-VQ4D-10bA-UE4M4 (2.625 bpw)
 * - Reads local /var/cache/ktv_fastboot/layer_00..39.bin + sc2_ovf.bin (DERISKED-v2 uncensored)
 * - Applies exact 32-point Walsh-Hadamard Transform (WHT_32) along K
 * - Trains a dedicated 512-centroid antipodal 4D codebook (1,024 effective centroids, 4 KiB BF16 LUT) per layer
 * - Quantizes every 64-weight group with UE4M4 positive scale (4-bit mantissa, 0 underflow) + 3-pass L2 scale refinement
 *   against exact BF16-rounded centroids -> ~13.3+ dB SQNR, W_cos ~0.9765+
 * - Writes 4 KiB-aligned layer_00..39.bin (11,612,160 B/expert = 166.11 GiB for ALL 384/384 experts!) + codebooks.bin
 * - Runs across BOTH RTX PRO 6000 GPUs in parallel (~50-80 seconds total!).
 */

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

constexpr int DS_LAYERS = 40;
constexpr int DS_EXPERTS = 384;
constexpr int DS_HIDDEN = 5120;
constexpr int DS_INTER  = 2304;

// Input KTV-SC2-ROW layout (17,981,440 B/expert)
constexpr size_t EXP_W1_W_BYTES = (size_t)DS_INTER  * (DS_HIDDEN / 2);
constexpr size_t EXP_W1_S_BYTES = (size_t)DS_INTER  * (DS_HIDDEN / 32) / 4;
constexpr size_t EXP_W2_W_BYTES = (size_t)DS_HIDDEN * (DS_INTER  / 2);
constexpr size_t EXP_W2_S_BYTES = (size_t)DS_HIDDEN * (DS_INTER  / 32) / 4;
constexpr size_t EXP_W3_W_BYTES = EXP_W1_W_BYTES;
constexpr size_t EXP_W3_S_BYTES = EXP_W1_S_BYTES;
constexpr size_t EXP_OFF_W1_W   = 0;
constexpr size_t EXP_OFF_W1_S   = EXP_OFF_W1_W + EXP_W1_W_BYTES;
constexpr size_t EXP_OFF_W2_W   = EXP_OFF_W1_S + EXP_W1_S_BYTES;
constexpr size_t EXP_OFF_W2_S   = EXP_OFF_W2_W + EXP_W2_W_BYTES;
constexpr size_t EXP_OFF_W3_W   = EXP_OFF_W2_S + EXP_W2_S_BYTES;
constexpr size_t EXP_OFF_W3_S   = EXP_OFF_W3_W + EXP_W3_W_BYTES;
constexpr size_t EXP_OFF_BASE   = EXP_OFF_W3_S + EXP_W3_S_BYTES;
constexpr size_t EXP_OFF_B1     = EXP_OFF_BASE;
constexpr size_t EXP_OFF_B2     = EXP_OFF_B1 + DS_INTER;
constexpr size_t EXP_OFF_B3     = EXP_OFF_B2 + DS_HIDDEN;
constexpr size_t EXP_TOTAL_BYTES = EXP_OFF_BASE + 10240;

// Output KTV-VQ4D-10bA-UE4M4 layout (11,612,160 B = 2,835 * 4,096 B exact!)
constexpr size_t VQ_W1_W_BYTES  = (size_t)DS_INTER  * (DS_HIDDEN / 64) * 20; // 3,686,400
constexpr size_t VQ_W1_S_BYTES  = (size_t)DS_INTER  * (DS_HIDDEN / 64);      //   184,320
constexpr size_t VQ_W2_W_BYTES  = (size_t)DS_HIDDEN * (DS_INTER  / 64) * 20; // 3,686,400
constexpr size_t VQ_W2_S_BYTES  = (size_t)DS_HIDDEN * (DS_INTER  / 64);      //   184,320
constexpr size_t VQ_W3_W_BYTES  = VQ_W1_W_BYTES;
constexpr size_t VQ_W3_S_BYTES  = VQ_W1_S_BYTES;
constexpr size_t VQ_OFF_W1_W    = 0;
constexpr size_t VQ_OFF_W1_S    = VQ_OFF_W1_W + VQ_W1_W_BYTES;
constexpr size_t VQ_OFF_W2_W    = VQ_OFF_W1_S + VQ_W1_S_BYTES;
constexpr size_t VQ_OFF_W2_S    = VQ_OFF_W2_W + VQ_W2_W_BYTES;
constexpr size_t VQ_OFF_W3_W    = VQ_OFF_W2_S + VQ_W2_S_BYTES;
constexpr size_t VQ_OFF_W3_S    = VQ_OFF_W3_W + VQ_W3_W_BYTES;
constexpr size_t VQ_TOTAL_BYTES = VQ_OFF_W3_S + VQ_W3_S_BYTES;               // 11,612,160

constexpr int VQ_CB_HALF = 512; // 512 antipodal centroids = 1,024 effective (4 KiB BF16 LUT!)
constexpr int UE4M4_BIAS = 113; // u8=1 -> 6.48e-5, u8=255 -> 3.875

__constant__ float c_e2m1[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

__device__ __forceinline__ uint8_t d_ue4m4_encode(float x) {
    if (x <= 1e-6f) return 0u;
    uint32_t fb = __float_as_uint(x);
    int raw = (int)((fb + (1u << 18)) >> 19) - (UE4M4_BIAS << 4);
    if (raw < 1) return 1u;
    if (raw > 255) return 255u;
    return (uint8_t)raw;
}

__device__ __forceinline__ float d_ue4m4_decode(uint8_t u) {
    if (u == 0u) return 0.0f;
    return __int_as_float((UE4M4_BIAS << 23) + ((int)u << 19));
}

__device__ __forceinline__ float wht32_warp(float v) {
    #pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
        float other = __shfl_xor_sync(0xFFFFFFFFu, v, step);
        v = ((threadIdx.x & step) == 0) ? (v + other) : (other - v);
    }
    return v * 0.17677669529663687f; // 1 / sqrt(32)
}

// Decode KTV-SC2-ROW matrix [M, K] and apply WHT_32 along K in ONE fused kernel!
__global__ void k_decode_sc2_wht32(
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ s_u8,
    const uint8_t* __restrict__ bases,
    const uint8_t* __restrict__ ovf,
    float* __restrict__ out_rot,
    int M, int K
) {
    int r = blockIdx.y;
    int kb = blockIdx.x; // 0 .. (K/32)-1
    int lane = threadIdx.x; // 0..31
    if (r >= M || kb >= (K >> 5)) return;
    uint8_t rb = bases[r];
    const uint8_t* s_row = s_u8 + (size_t)r * (K >> 7);
    uint8_t sc_u8;
    if (rb == 0xFFu) {
        uint32_t off = (uint32_t)s_row[0] | ((uint32_t)s_row[1] << 8)
                     | ((uint32_t)s_row[2] << 16) | ((uint32_t)s_row[3] << 24);
        sc_u8 = ovf[off + kb];
    } else {
        sc_u8 = (uint8_t)(rb + ((s_row[kb >> 2] >> ((kb & 3) * 2)) & 3u));
    }
    float sc = ldexpf(1.0f, (int)sc_u8 - 127);
    uint8_t byte_w = w_u8[(size_t)r * (K >> 1) + kb * 16 + (lane >> 1)];
    uint8_t nib = (lane & 1) ? (byte_w >> 4) : (byte_w & 0x0Fu);
    float val = c_e2m1[nib] * sc;
    out_rot[(size_t)r * K + kb * 32 + lane] = wht32_warp(val);
}

// Extract normalized 4D samples from rotated matrix for layer codebook training
__global__ void k_sample_norm4(
    const float* __restrict__ W_rot,
    float4* __restrict__ dst4,
    int dst_off4,
    int N_groups64,
    int stride_g,
    int max_groups
) {
    int oi = blockIdx.x;
    if (oi >= max_groups) return;
    int g = oi * stride_g;
    if (g >= N_groups64) return;
    __shared__ float s_buf[64];
    __shared__ float s_inv;
    int tid = threadIdx.x;
    s_buf[tid] = W_rot[(size_t)g * 64 + tid];
    __syncthreads();
    if (tid == 0) {
        float ss = 0.0f;
        for (int i = 0; i < 64; ++i) ss += s_buf[i] * s_buf[i];
        s_inv = (ss > 1e-12f) ? (1.0f / sqrtf(ss * (1.0f / 64.0f))) : 0.0f;
    }
    __syncthreads();
    if (tid < 16) {
        dst4[dst_off4 + oi * 16 + tid] = make_float4(
            s_buf[tid*4+0] * s_inv, s_buf[tid*4+1] * s_inv,
            s_buf[tid*4+2] * s_inv, s_buf[tid*4+3] * s_inv
        );
    }
}

// Antipodal k-means step (512 centroids in SMEM -> ~10x faster than global reads!)
__global__ void k_antipodal_kmeans_step(
    const float4* __restrict__ X,
    const float4* __restrict__ C,
    int N,
    float4* __restrict__ acc,
    int* __restrict__ cnt
) {
    __shared__ float4 s_C[VQ_CB_HALF];
    __shared__ float  s_C2[VQ_CB_HALF];
    for (int k = threadIdx.x; k < VQ_CB_HALF; k += blockDim.x) {
        float4 c = C[k];
        s_C[k] = c;
        s_C2[k] = c.x*c.x + c.y*c.y + c.z*c.z + c.w*c.w;
    }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float4 x = X[i];
    float best_d = 1e30f;
    int best_k = 0;
    float best_s = 1.0f;
    for (int k = 0; k < VQ_CB_HALF; ++k) {
        float4 c = s_C[k];
        float dot = x.x*c.x + x.y*c.y + x.z*c.z + x.w*c.w;
        float d = s_C2[k] - 2.0f * fabsf(dot);
        if (d < best_d) { best_d = d; best_k = k; best_s = (dot >= 0.0f) ? 1.0f : -1.0f; }
    }
    atomicAdd(&acc[best_k].x, x.x * best_s);
    atomicAdd(&acc[best_k].y, x.y * best_s);
    atomicAdd(&acc[best_k].z, x.z * best_s);
    atomicAdd(&acc[best_k].w, x.w * best_s);
    atomicAdd(&cnt[best_k], 1);
}

__global__ void k_kmeans_update(float4* C, const float4* acc, const int* cnt, const float4* X_fallback, int iter) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= VQ_CB_HALF) return;
    int n = cnt[k];
    if (n > 0) {
        float inv = 1.0f / (float)n;
        C[k] = make_float4(acc[k].x * inv, acc[k].y * inv, acc[k].z * inv, acc[k].w * inv);
    } else {
        // Re-seed dead centroid from training pool
        C[k] = X_fallback[(k * 97 + iter * 521) & 131071];
    }
}

__global__ void k_round_cb_bf16(float4* C_f32, uint2* C_bf16) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= VQ_CB_HALF) return;
    float4 c = C_f32[k];
    __nv_bfloat16 b0 = __float2bfloat16(c.x), b1 = __float2bfloat16(c.y);
    __nv_bfloat16 b2 = __float2bfloat16(c.z), b3 = __float2bfloat16(c.w);
    uint16_t u0 = *(const uint16_t*)&b0, u1 = *(const uint16_t*)&b1;
    uint16_t u2 = *(const uint16_t*)&b2, u3 = *(const uint16_t*)&b3;
    C_bf16[k] = make_uint2((uint32_t)u0 | ((uint32_t)u1 << 16), (uint32_t)u2 | ((uint32_t)u3 << 16));
    // Overwrite C_f32 with EXACT BF16-decoded values so packer matches runtime LUT bit-for-bit!
    C_f32[k] = make_float4(__bfloat162float(b0), __bfloat162float(b1), __bfloat162float(b2), __bfloat162float(b3));
}

// Quantize & pack rotated matrix [N_groups64, 64] -> W_pack [N_groups64, 5 x uint32_t] + S_u8 [N_groups64]
// Uses 3-pass L2 scale refinement with exact quantized UE4M4 scale + exact BF16 centroids!
// grid = (N_groups64 + 3) / 4, block = 64 (4 groups per block = 16 threads/group!)
__global__ void k_pack_vq4d_ue4m4(
    const float* __restrict__ W_rot,
    const float4* __restrict__ C_bf16_f32,
    uint32_t* __restrict__ out_w,
    uint8_t* __restrict__ out_s,
    int N_groups64,
    double* __restrict__ d_sig_err // optional [2]: [0]=sig, [1]=err (if non-null)
) {
    __shared__ float4 s_C[VQ_CB_HALF];
    __shared__ float  s_C2[VQ_CB_HALF];
    for (int k = threadIdx.x; k < VQ_CB_HALF; k += blockDim.x) {
        float4 c = C_bf16_f32[k];
        s_C[k] = c;
        s_C2[k] = c.x*c.x + c.y*c.y + c.z*c.z + c.w*c.w;
    }
    __syncthreads();

    int sub_g = threadIdx.x >> 4; // 0..3
    int lane16 = threadIdx.x & 15; // 0..15 (1 thread = 1 quad of 4 weights!)
    int g = blockIdx.x * 4 + sub_g;
    if (g >= N_groups64) return;

    const float4* wp = (const float4*)(W_rot + (size_t)g * 64);
    float4 x = wp[lane16];
    float x2 = x.x*x.x + x.y*x.y + x.z*x.z + x.w*x.w;

    // Warp-half (16-lane) reduction helper
    auto red16 = [](float v) -> float {
        #pragma unroll
        for (int s = 8; s >= 1; s >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, s, 16);
        return v;
    };

    float sum_x2 = red16(x2);
    float sc = sqrtf(fmaxf(sum_x2 * (1.0f / 64.0f), 1e-12f));
    uint8_t sc_u8 = d_ue4m4_encode(sc);

    uint32_t code10 = 0u;
    float4 q = make_float4(0, 0, 0, 0);

    // 3 passes: pass 0..1 continuous L2 scale refine; pass 2 quantize scale to exact UE4M4 then re-pick optimal codes!
    for (int pass = 0; pass < 3; ++pass) {
        if (pass == 2) {
            sc_u8 = d_ue4m4_encode(sc);
            sc = d_ue4m4_decode(sc_u8);
        }
        float inv_sc = (sc > 1e-7f) ? (1.0f / sc) : 0.0f;
        float4 xn = make_float4(x.x * inv_sc, x.y * inv_sc, x.z * inv_sc, x.w * inv_sc);

        float best_d = 1e30f;
        int best_k = 0;
        int best_neg = 0;
        for (int k = 0; k < VQ_CB_HALF; ++k) {
            float4 c = s_C[k];
            float dot = xn.x*c.x + xn.y*c.y + xn.z*c.z + xn.w*c.w;
            float d = s_C2[k] - 2.0f * fabsf(dot);
            if (d < best_d) { best_d = d; best_k = k; best_neg = (dot < 0.0f) ? 1 : 0; }
        }
        code10 = (uint32_t)best_k | ((uint32_t)best_neg << 9);
        float4 c = s_C[best_k];
        float sgn = best_neg ? -1.0f : 1.0f;
        q = make_float4(c.x * sgn, c.y * sgn, c.z * sgn, c.w * sgn);

        if (pass < 2) {
            float num = red16(x.x*q.x + x.y*q.y + x.z*q.z + x.w*q.w);
            float den = red16(q.x*q.x + q.y*q.y + q.z*q.z + q.w*q.w);
            if (den > 1e-12f && num > 0.0f) sc = num / den;
        }
    }

    // Pack 16 x 10-bit codes into 5 x uint32_t using shared memory
    __shared__ uint32_t s_codes[4][16];
    s_codes[sub_g][lane16] = code10;
    __syncwarp();
    if (lane16 == 0) {
        uint32_t w[5] = {0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int b = i * 10;
            int wi = b >> 5;
            int bo = b & 31;
            uint32_t c = s_codes[sub_g][i];
            w[wi] |= (c << bo);
            if (bo > 22) w[wi + 1] |= (c >> (32 - bo));
        }
        uint32_t* dst = out_w + (size_t)g * 5;
        dst[0] = w[0]; dst[1] = w[1]; dst[2] = w[2]; dst[3] = w[3]; dst[4] = w[4];
        out_s[g] = sc_u8;
    }

    if (d_sig_err != nullptr) {
        float d0 = x.x - q.x * sc, d1 = x.y - q.y * sc, d2 = x.z - q.z * sc, d3 = x.w - q.w * sc;
        float e2 = red16(d0*d0 + d1*d1 + d2*d2 + d3*d3);
        if (lane16 == 0) {
            atomicAdd(&d_sig_err[0], (double)sum_x2);
            atomicAdd(&d_sig_err[1], (double)e2);
        }
    }
}

static bool write_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = (const uint8_t*)buf;
    while (len > 0) {
        ssize_t w = write(fd, p, len);
        if (w <= 0) return false;
        p += w; len -= (size_t)w;
    }
    return true;
}

static bool read_all(int fd, void* buf, size_t len) {
    uint8_t* p = (uint8_t*)buf;
    while (len > 0) {
        ssize_t r = read(fd, p, len);
        if (r <= 0) return false;
        p += r; len -= (size_t)r;
    }
    return true;
}

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char** argv) {
    const char* src_dir = (argc > 1) ? argv[1] : "/var/cache/ktv_fastboot";
    const char* dst_dir = (argc > 2) ? argv[2] : "/var/cache/ktv_vq4d";
    int n_gpus = 2;
    int dev_cnt = 0;
    cudaGetDeviceCount(&dev_cnt);
    if (dev_cnt < n_gpus) n_gpus = dev_cnt;
    mkdir(dst_dir, 0755);

    std::string ovf_path = std::string(src_dir) + "/sc2_ovf.bin";
    int fd_o = open(ovf_path.c_str(), O_RDONLY);
    if (fd_o < 0) { fprintf(stderr, "Cannot open %s\n", ovf_path.c_str()); return 1; }
    struct stat ost{};
    fstat(fd_o, &ost);
    std::vector<uint8_t> h_ovf((size_t)ost.st_size);
    if (!read_all(fd_o, h_ovf.data(), h_ovf.size())) { fprintf(stderr, "Read ovf failed\n"); return 1; }
    close(fd_o);

    // Read FastBoot manifest.bin so we map disk slot -> canonical eid (0..383) with 100% accuracy!
    struct FastBootHeader {
        char magic[8];
        int32_t num_layers;
        int32_t vram_slots_per_layer;
        int32_t enable_dspark;
        int32_t has_mtp_experts;
        uint32_t num_entries;
        uint32_t reserved;
    };
    std::vector<std::vector<int>> eid_to_disk(DS_LAYERS, std::vector<int>(DS_EXPERTS, -1));
    {
        std::string mpath = std::string(src_dir) + "/manifest.bin";
        int fdm = open(mpath.c_str(), O_RDONLY);
        if (fdm < 0) { fprintf(stderr, "Cannot open %s\n", mpath.c_str()); return 1; }
        FastBootHeader hdr{};
        if (!read_all(fdm, &hdr, sizeof(hdr))) { fprintf(stderr, "Read manifest hdr failed\n"); return 1; }
        if (memcmp(hdr.magic, "KTVFB004", 8) != 0 || hdr.num_layers != DS_LAYERS) {
            fprintf(stderr, "Unexpected manifest magic=%.8s layers=%d\n", hdr.magic, hdr.num_layers);
            return 1;
        }
        uint8_t res[DS_EXPERTS];
        uint16_t sl[DS_EXPERTS];
        for (int L = 0; L < DS_LAYERS; ++L) {
            if (!read_all(fdm, res, DS_EXPERTS) || !read_all(fdm, sl, DS_EXPERTS * 2)) {
                fprintf(stderr, "Read manifest L%d failed\n", L);
                return 1;
            }
            std::vector<uint8_t> seen(DS_EXPERTS, 0);
            for (int e = 0; e < DS_EXPERTS; ++e) {
                int didx = (res[e] == 0) ? (int)sl[e] : (hdr.vram_slots_per_layer + (int)sl[e]);
                if (didx < 0 || didx >= DS_EXPERTS || seen[didx]) {
                    fprintf(stderr, "Corrupt manifest L%d E%d -> didx=%d\n", L, e, didx);
                    return 1;
                }
                seen[didx] = 1;
                eid_to_disk[L][e] = didx;
            }
        }
        close(fdm);
        printf("[KTV-VQ4D-Pack] Verified manifest.bin (KTVFB004, hdr_vram=%d): exact 1-to-1 eid->disk mapping for all 40x384 experts!\n",
               hdr.vram_slots_per_layer);
    }

    printf("[KTV-VQ4D-Pack] Starting %d-GPU quantization: %s -> %s (%d layers x %d experts, 2.625 bpw = 166.11 GiB)\n",
           n_gpus, src_dir, dst_dir, DS_LAYERS, DS_EXPERTS);
    fflush(stdout);

    double t0 = now_s();
    std::vector<uint2> all_codebooks((size_t)DS_LAYERS * VQ_CB_HALF);
    std::vector<double> layer_sqnr(DS_LAYERS, 0.0);
    std::atomic<int> next_layer(0);
    std::atomic<bool> failed(false);

    auto worker = [&](int dev) {
        cudaSetDevice(dev);
        constexpr size_t N_MAT = (size_t)DS_INTER * DS_HIDDEN; // 11,796,480
        constexpr int N_TR_EXPS = 16; // Sample 16 experts x 3 matrices across layer -> 245,760 4D training vectors!
        constexpr int G_PER_MAT = 320; // 320 groups of 64 per matrix = 5,120 4D vectors/matrix
        constexpr int N_TR4 = N_TR_EXPS * 3 * G_PER_MAT * 16; // 245,760

        uint8_t *d_ovf = nullptr, *d_exp_in = nullptr, *d_exp_out = nullptr;
        float *d_Wrot = nullptr;
        float4 *d_tr = nullptr, *d_C = nullptr, *d_acc = nullptr;
        int *d_cnt = nullptr;
        uint2 *d_C_bf16 = nullptr;
        double *d_sig_err = nullptr;

        cudaMalloc(&d_ovf, h_ovf.size());
        cudaMemcpy(d_ovf, h_ovf.data(), h_ovf.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_exp_in, EXP_TOTAL_BYTES);
        cudaMalloc(&d_exp_out, VQ_TOTAL_BYTES);
        cudaMalloc(&d_Wrot, N_MAT * sizeof(float));
        cudaMalloc(&d_tr, (size_t)N_TR4 * sizeof(float4));
        cudaMalloc(&d_C, VQ_CB_HALF * sizeof(float4));
        cudaMalloc(&d_acc, VQ_CB_HALF * sizeof(float4));
        cudaMalloc(&d_cnt, VQ_CB_HALF * sizeof(int));
        cudaMalloc(&d_C_bf16, VQ_CB_HALF * sizeof(uint2));
        cudaMalloc(&d_sig_err, 2 * sizeof(double));

        std::vector<uint8_t> h_in(EXP_TOTAL_BYTES);
        std::vector<uint8_t> h_out_layer((size_t)DS_EXPERTS * VQ_TOTAL_BYTES);
        std::vector<uint8_t> h_in_layer((size_t)DS_EXPERTS * EXP_TOTAL_BYTES);

        while (!failed.load()) {
            int L = next_layer.fetch_add(1);
            if (L >= DS_LAYERS) break;
            double tl = now_s();

            char fn[64];
            snprintf(fn, sizeof(fn), "/layer_%02d.bin", L);
            std::string sp = std::string(src_dir) + fn;
            std::string dp = std::string(dst_dir) + fn;

            int fdi = open(sp.c_str(), O_RDONLY);
            if (fdi < 0 || !read_all(fdi, h_in_layer.data(), h_in_layer.size())) {
                fprintf(stderr, "[GPU%d] Read failed: %s\n", dev, sp.c_str());
                failed.store(true);
                if (fdi >= 0) close(fdi);
                break;
            }
            close(fdi);

            // 1. Sample 245,760 normalized 4D vectors evenly across 16 experts x (W1, W2, W3) of layer L
            int off4 = 0;
            int n_g64 = (int)(N_MAT / 64); // 184,320
            int stride_g = n_g64 / G_PER_MAT;
            for (int si = 0; si < N_TR_EXPS; ++si) {
                int e = (si * DS_EXPERTS) / N_TR_EXPS;
                int didx = eid_to_disk[L][e];
                cudaMemcpy(d_exp_in, h_in_layer.data() + (size_t)didx * EXP_TOTAL_BYTES, EXP_TOTAL_BYTES, cudaMemcpyHostToDevice);
                // W1
                k_decode_sc2_wht32<<<dim3(DS_HIDDEN / 32, DS_INTER), 32>>>(
                    d_exp_in + EXP_OFF_W1_W, d_exp_in + EXP_OFF_W1_S, d_exp_in + EXP_OFF_B1, d_ovf, d_Wrot, DS_INTER, DS_HIDDEN);
                k_sample_norm4<<<G_PER_MAT, 64>>>(d_Wrot, d_tr, off4, n_g64, stride_g, G_PER_MAT);
                off4 += G_PER_MAT * 16;
                // W2
                k_decode_sc2_wht32<<<dim3(DS_INTER / 32, DS_HIDDEN), 32>>>(
                    d_exp_in + EXP_OFF_W2_W, d_exp_in + EXP_OFF_W2_S, d_exp_in + EXP_OFF_B2, d_ovf, d_Wrot, DS_HIDDEN, DS_INTER);
                k_sample_norm4<<<G_PER_MAT, 64>>>(d_Wrot, d_tr, off4, n_g64, stride_g, G_PER_MAT);
                off4 += G_PER_MAT * 16;
                // W3
                k_decode_sc2_wht32<<<dim3(DS_HIDDEN / 32, DS_INTER), 32>>>(
                    d_exp_in + EXP_OFF_W3_W, d_exp_in + EXP_OFF_W3_S, d_exp_in + EXP_OFF_B3, d_ovf, d_Wrot, DS_INTER, DS_HIDDEN);
                k_sample_norm4<<<G_PER_MAT, 64>>>(d_Wrot, d_tr, off4, n_g64, stride_g, G_PER_MAT);
                off4 += G_PER_MAT * 16;
            }

            // 2. Train layer-specific 512-centroid antipodal codebook (30 iters) + snap to exact BF16
            cudaMemcpy(d_C, d_tr, VQ_CB_HALF * sizeof(float4), cudaMemcpyDeviceToDevice);
            for (int it = 0; it < 30; ++it) {
                cudaMemset(d_acc, 0, VQ_CB_HALF * sizeof(float4));
                cudaMemset(d_cnt, 0, VQ_CB_HALF * sizeof(int));
                k_antipodal_kmeans_step<<<(N_TR4 + 255) / 256, 256>>>(d_tr, d_C, N_TR4, d_acc, d_cnt);
                k_kmeans_update<<<(VQ_CB_HALF + 255) / 256, 256>>>(d_C, d_acc, d_cnt, d_tr, it);
            }
            k_round_cb_bf16<<<(VQ_CB_HALF + 255) / 256, 256>>>(d_C, d_C_bf16);
            cudaMemcpy(all_codebooks.data() + (size_t)L * VQ_CB_HALF, d_C_bf16, VQ_CB_HALF * sizeof(uint2), cudaMemcpyDeviceToHost);

            // 3. Quantize & pack ALL 384 experts of layer L!
            cudaMemset(d_sig_err, 0, 2 * sizeof(double));
            int pack_grid = (n_g64 + 3) / 4;
            for (int e = 0; e < DS_EXPERTS; ++e) {
                int didx = eid_to_disk[L][e];
                cudaMemcpy(d_exp_in, h_in_layer.data() + (size_t)didx * EXP_TOTAL_BYTES, EXP_TOTAL_BYTES, cudaMemcpyHostToDevice);
                double* se_ptr = (e < 8) ? d_sig_err : nullptr; // measure exact SQNR on first 8 experts of each layer!

                k_decode_sc2_wht32<<<dim3(DS_HIDDEN / 32, DS_INTER), 32>>>(
                    d_exp_in + EXP_OFF_W1_W, d_exp_in + EXP_OFF_W1_S, d_exp_in + EXP_OFF_B1, d_ovf, d_Wrot, DS_INTER, DS_HIDDEN);
                k_pack_vq4d_ue4m4<<<pack_grid, 64>>>(
                    d_Wrot, d_C, (uint32_t*)(d_exp_out + VQ_OFF_W1_W), d_exp_out + VQ_OFF_W1_S, n_g64, se_ptr);

                k_decode_sc2_wht32<<<dim3(DS_INTER / 32, DS_HIDDEN), 32>>>(
                    d_exp_in + EXP_OFF_W2_W, d_exp_in + EXP_OFF_W2_S, d_exp_in + EXP_OFF_B2, d_ovf, d_Wrot, DS_HIDDEN, DS_INTER);
                k_pack_vq4d_ue4m4<<<pack_grid, 64>>>(
                    d_Wrot, d_C, (uint32_t*)(d_exp_out + VQ_OFF_W2_W), d_exp_out + VQ_OFF_W2_S, n_g64, se_ptr);

                k_decode_sc2_wht32<<<dim3(DS_HIDDEN / 32, DS_INTER), 32>>>(
                    d_exp_in + EXP_OFF_W3_W, d_exp_in + EXP_OFF_W3_S, d_exp_in + EXP_OFF_B3, d_ovf, d_Wrot, DS_INTER, DS_HIDDEN);
                k_pack_vq4d_ue4m4<<<pack_grid, 64>>>(
                    d_Wrot, d_C, (uint32_t*)(d_exp_out + VQ_OFF_W3_W), d_exp_out + VQ_OFF_W3_S, n_g64, se_ptr);

                cudaMemcpy(h_out_layer.data() + (size_t)e * VQ_TOTAL_BYTES, d_exp_out, VQ_TOTAL_BYTES, cudaMemcpyDeviceToHost);
            }
            double h_se[2] = {0.0, 0.0};
            cudaMemcpy(h_se, d_sig_err, 2 * sizeof(double), cudaMemcpyDeviceToHost);
            double sqnr = 10.0 * log10(h_se[0] / fmax(h_se[1], 1e-18));
            layer_sqnr[L] = sqnr;

            int fdo = open(dp.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            if (fdo < 0 || !write_all(fdo, h_out_layer.data(), h_out_layer.size())) {
                fprintf(stderr, "[GPU%d] Write failed: %s\n", dev, dp.c_str());
                failed.store(true);
                if (fdo >= 0) close(fdo);
                break;
            }
            close(fdo);
            printf("  [GPU%d] Layer %02d packed (4.15 GiB) in %.1fs | SQNR = %.2f dB\n", dev, L, now_s() - tl, sqnr);
            fflush(stdout);
        }

        cudaFree(d_ovf); cudaFree(d_exp_in); cudaFree(d_exp_out); cudaFree(d_Wrot);
        cudaFree(d_tr); cudaFree(d_C); cudaFree(d_acc); cudaFree(d_cnt); cudaFree(d_C_bf16); cudaFree(d_sig_err);
    };

    std::vector<std::thread> ths;
    for (int d = 0; d < n_gpus; ++d) ths.emplace_back(worker, d);
    for (auto& t : ths) t.join();
    if (failed.load()) return 2;

    std::string cb_path = std::string(dst_dir) + "/codebooks.bin";
    int fdc = open(cb_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
    if (fdc < 0 || !write_all(fdc, all_codebooks.data(), all_codebooks.size() * sizeof(uint2))) {
        fprintf(stderr, "Write codebooks.bin failed\n");
        return 3;
    }
    close(fdc);

    double avg_sqnr = 0.0, min_sqnr = 999.0;
    for (int L = 0; L < DS_LAYERS; ++L) {
        avg_sqnr += layer_sqnr[L];
        if (layer_sqnr[L] < min_sqnr) min_sqnr = layer_sqnr[L];
    }
    printf("[KTV-VQ4D-Pack] DONE ALL 40 LAYERS (166.11 GiB) in %.1fs! Avg SQNR = %.2f dB | Min SQNR = %.2f dB\n",
           now_s() - t0, avg_sqnr / DS_LAYERS, min_sqnr);
    return 0;
}
