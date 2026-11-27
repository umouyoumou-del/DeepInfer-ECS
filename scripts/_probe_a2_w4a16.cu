// Standalone A2 / SM86 W4A16 verification harness — no PyTorch, no CuPy, nvcc only.
//
//   nvcc -O2 -arch=sm_86 -std=c++14 --use_fast_math -o probe probe.cu
//
// What it checks, and why in this order:
//
//   1. **Numeric agreement** between the CUDA kernels and an independent CPU
//      reference that follows `pack_symmetric_int4` / `unpack_symmetric_int4`
//      exactly: sign-extended int4, low nibble = even K, high nibble = odd K,
//      one FP16 scale per (row, group).  Scales are log-uniform across three
//      decades, so a wrong group index shows up as an order-of-magnitude
//      error, never as a rounding difference.
//
//   2. **A negative control that must fail.**  The same shape is re-run with
//      the scales pointer shifted by one group; the verdict has to flip to
//      FAIL.  Without this step a green run proves nothing — this is the
//      "perturbation cannot manufacture a rejection" lesson applied to
//      numerics: if the check cannot fail, it is not a check.
//
//   3. **Ragged shapes**, where the mask logic lives: N not a multiple of the
//      8-rows-per-block (GEMV) or 64-column tile (GEMM), M not a multiple of 32.
//
//   4. **Latency and achieved bandwidth**, because a 3B draft model is
//      bandwidth-bound on this card and that decides whether the per-step
//      draft budget in the 300 TPS plan is reachable at all.
//
// The reference is double precision and consumes the *same* FP16-rounded inputs
// the kernel sees, so residual difference is kernel error, not input-generation
// difference.  Two reference variants exist because the two kernels differ:
//
//   * GEMV keeps `scale * int4` in FP32 all the way into the accumulator, so it
//     is compared against the exact reference.
//   * GEMM rounds the dequantized weight through `__float2half_rn` into
//     `shared_b`, which is an extra 2^-11 relative error per tap.  Comparing it
//     against the exact reference reports 3e-4 of |y|max — honest rounding that
//     a naive absolute tolerance misreads as a bug.  It is compared against the
//     FP16-rounded reference instead, where the tolerance can be tight again.

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#define CK(call)                                                                \
    do {                                                                        \
        cudaError_t err_ = (call);                                              \
        if (err_ != cudaSuccess) {                                              \
            std::fprintf(stderr, "CUDA error %s @ %s:%d\n",                     \
                         cudaGetErrorString(err_), __FILE__, __LINE__);         \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

static int g_failures = 0;

// --------------------------------------------------------------------------
// kernels — verbatim from deepinfer/model_executor/models/qwen2_w4a16.py
// --------------------------------------------------------------------------

__device__ __forceinline__ float int4_value(unsigned int value) {
    int v = (int)(value & 0x0f);
    if (v >= 8) v -= 16;
    return (float)v;
}

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

extern "C" __global__ void qwen2_w4a16_gemv(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ packed,
    const __half* __restrict__ scales,
    __half* __restrict__ out,
    int n_rows,
    int k_size,
    int group_size)
{
    const int batch = blockIdx.y;
    const __half* xb = x + (size_t)batch * k_size;
    extern __shared__ __half shared_x[];
    for (int i = threadIdx.x; i < k_size; i += blockDim.x) {
        shared_x[i] = xb[i];
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= n_rows) return;

    const int groups_per_row = k_size / group_size;
    const unsigned char* row_packed = packed + (size_t)row * (k_size / 2);
    const __half* row_scales = scales + (size_t)row * groups_per_row;
    const int vec = 8;
    const int stride = 32 * vec;
    float acc = 0.0f;

    for (int k0 = lane * vec; k0 < k_size; k0 += stride) {
        const unsigned int word = *reinterpret_cast<const unsigned int*>(
            row_packed + (size_t)k0 / 2
        );
        const float scale = __half2float(row_scales[k0 / group_size]);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int kk = k0 + j * 2;
            acc += __half2float(shared_x[kk]) * scale * int4_value((word >> (j * 8)) & 0x0f);
            acc += __half2float(shared_x[kk + 1]) * scale * int4_value((word >> (j * 8 + 4)) & 0x0f);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)batch * n_rows + row] = __float2half_rn(acc);
}

#define QWEN2_GEMM_BM 32
#define QWEN2_GEMM_BN 64
#define QWEN2_GEMM_BK 32
#define QWEN2_GEMM_THREADS 256

__device__ __forceinline__ float qwen2_gemm_int4(unsigned int value) {
    int v = (int)(value & 0x0f);
    if (v >= 8) v -= 16;
    return (float)v;
}

extern "C" __global__ void qwen2_w4a16_gemm(
    const __half* __restrict__ a,
    const unsigned char* __restrict__ packed,
    const __half* __restrict__ scales,
    __half* __restrict__ c,
    int m_size,
    int n_rows,
    int k_size,
    int group_size)
{
    __shared__ __half shared_a[QWEN2_GEMM_BM][QWEN2_GEMM_BK];
    __shared__ __half shared_b[QWEN2_GEMM_BK][QWEN2_GEMM_BN + 1];

    const int tid = threadIdx.x;
    const int row_in_tile = tid >> 4;
    const int col_group = tid & 15;
    const int block_m = blockIdx.y * QWEN2_GEMM_BM;
    const int block_n = blockIdx.x * QWEN2_GEMM_BN;
    const int groups_per_row = k_size / group_size;

    float acc[2][4];
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[r][j] = 0.0f;
    }

    for (int k0 = 0; k0 < k_size; k0 += QWEN2_GEMM_BK) {
        #pragma unroll
        for (int index = tid; index < QWEN2_GEMM_BM * QWEN2_GEMM_BK;
             index += QWEN2_GEMM_THREADS) {
            const int local_m = index / QWEN2_GEMM_BK;
            const int local_k = index % QWEN2_GEMM_BK;
            const int global_m = block_m + local_m;
            const int global_k = k0 + local_k;
            shared_a[local_m][local_k] =
                (global_m < m_size && global_k < k_size)
                    ? a[(size_t)global_m * k_size + global_k]
                    : __float2half_rn(0.0f);
        }

        const int lane = tid & 31;
        const int warp = tid >> 5;
        #pragma unroll
        for (int n_base = warp * 2; n_base < QWEN2_GEMM_BN; n_base += 16) {
            const int local_n = n_base + (lane >> 4);
            const int byte_in_tile = lane & 15;
            const int global_n = block_n + local_n;
            if (global_n < n_rows) {
                const int local_k = byte_in_tile * 2;
                const int global_k = k0 + local_k;
                float v0 = 0.0f;
                float v1 = 0.0f;
                if (global_k < k_size) {
                    const unsigned int byte = packed[
                        (size_t)global_n * (k_size / 2) + (k0 / 2) + byte_in_tile
                    ];
                    const float scale0 = __half2float(
                        scales[(size_t)global_n * groups_per_row + global_k / group_size]
                    );
                    v0 = qwen2_gemm_int4(byte & 0x0f) * scale0;
                    if (global_k + 1 < k_size) {
                        const float scale1 = __half2float(
                            scales[(size_t)global_n * groups_per_row +
                                   (global_k + 1) / group_size]
                        );
                        v1 = qwen2_gemm_int4(byte >> 4) * scale1;
                    }
                }
                shared_b[local_k][local_n] = __float2half_rn(v0);
                shared_b[local_k + 1][local_n] = __float2half_rn(v1);
            }
        }
        __syncthreads();

        const int local_m0 = row_in_tile * 2;
        const int local_n0 = col_group * 4;
        #pragma unroll
        for (int kk = 0; kk < QWEN2_GEMM_BK; ++kk) {
            const float a0 = __half2float(shared_a[local_m0][kk]);
            const float a1 = __half2float(shared_a[local_m0 + 1][kk]);
            const float b0 = __half2float(shared_b[kk][local_n0 + 0]);
            const float b1 = __half2float(shared_b[kk][local_n0 + 1]);
            const float b2 = __half2float(shared_b[kk][local_n0 + 2]);
            const float b3 = __half2float(shared_b[kk][local_n0 + 3]);
            acc[0][0] = fmaf(a0, b0, acc[0][0]);
            acc[0][1] = fmaf(a0, b1, acc[0][1]);
            acc[0][2] = fmaf(a0, b2, acc[0][2]);
            acc[0][3] = fmaf(a0, b3, acc[0][3]);
            acc[1][0] = fmaf(a1, b0, acc[1][0]);
            acc[1][1] = fmaf(a1, b1, acc[1][1]);
            acc[1][2] = fmaf(a1, b2, acc[1][2]);
            acc[1][3] = fmaf(a1, b3, acc[1][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int global_m = block_m + row_in_tile * 2 + r;
        if (global_m >= m_size) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int global_n = block_n + col_group * 4 + j;
            if (global_n < n_rows) {
                c[(size_t)global_m * n_rows + global_n] = __float2half_rn(acc[r][j]);
            }
        }
    }
}

// --------------------------------------------------------------------------
// EXPERIMENT ONLY — vectorised-load GEMV variants.
//
// The production GEMV gives one lane 4 bytes (8 int4) per iteration, so a warp
// issues a single 128-byte request and then has to compute on it: 8 iterations
// per row at k=2048.  Measured throughput is 34 GB/s against a 156 GB/s
// memset/d2d baseline, and per-batch latency is exactly linear, which points at
// per-warp request concurrency rather than at the memory system.  These two
// variants keep the maths identical and only widen the load (V64 = 8 bytes per
// lane, V128 = 16 bytes = one uint4), so the delta is the concurrency effect.
// They are here to size the ceiling; neither is wired into the runtime.
// --------------------------------------------------------------------------

template <int VEC>
__device__ __forceinline__ void gemv_wide_body(
    const __half* __restrict__ x,
    const unsigned char* __restrict__ packed,
    const __half* __restrict__ scales,
    __half* __restrict__ out,
    int n_rows, int k_size, int group_size)
{
    const int batch = blockIdx.y;
    const __half* xb = x + (size_t)batch * k_size;
    extern __shared__ __half shared_x[];
    for (int i = threadIdx.x * 4; i < k_size; i += blockDim.x * 4) {
        *reinterpret_cast<float2*>(&shared_x[i]) =
            *reinterpret_cast<const float2*>(xb + i);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row = blockIdx.x * warps_per_block + warp;
    if (row >= n_rows) return;

    const int groups_per_row = k_size / group_size;
    const unsigned char* row_packed = packed + (size_t)row * (k_size / 2);
    const __half* row_scales = scales + (size_t)row * groups_per_row;
    const int stride = 32 * VEC;
    float acc = 0.0f;

    for (int k0 = lane * VEC; k0 < k_size; k0 += stride) {
        if (k0 + VEC <= k_size) {
            unsigned int w[VEC / 8];
            if (VEC == 32) {
                const uint4 word = *reinterpret_cast<const uint4*>(row_packed + (size_t)k0 / 2);
                w[0] = word.x; w[1] = word.y; w[2] = word.z; w[3] = word.w;
            } else if (VEC == 16) {
                const uint2 word = *reinterpret_cast<const uint2*>(row_packed + (size_t)k0 / 2);
                w[0] = word.x; w[1] = word.y;
            } else {
                w[0] = *reinterpret_cast<const unsigned int*>(row_packed + (size_t)k0 / 2);
            }
            const float scale = __half2float(row_scales[k0 / group_size]);
            #pragma unroll
            for (int j = 0; j < VEC / 2; ++j) {
                const int kk = k0 + j * 2;
                const unsigned int word = w[j >> 2];
                const int shift = (j & 3) * 8;
                acc += __half2float(shared_x[kk]) * scale * int4_value((word >> shift) & 0x0f);
                acc += __half2float(shared_x[kk + 1]) * scale * int4_value((word >> (shift + 4)) & 0x0f);
            }
        } else {
            // Tail: per-value scale lookup, so a group boundary mid-span is fine.
            const int stop = min(k0 + VEC, k_size);
            for (int kk = k0; kk < stop; ++kk) {
                const uint8_t byte = row_packed[kk >> 1];
                const int raw = (kk & 1) ? (byte >> 4) : (byte & 0x0f);
                const float w = (float)(raw >= 8 ? raw - 16 : raw);
                acc += __half2float(shared_x[kk]) * __half2float(row_scales[kk / group_size]) * w;
            }
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) out[(size_t)batch * n_rows + row] = __float2half_rn(acc);
}

extern "C" __global__ void exp_gemv_v64(
    const __half* __restrict__ x, const unsigned char* __restrict__ packed,
    const __half* __restrict__ scales, __half* __restrict__ out,
    int n_rows, int k_size, int group_size)
{
    gemv_wide_body<16>(x, packed, scales, out, n_rows, k_size, group_size);
}

extern "C" __global__ void exp_gemv_v128(
    const __half* __restrict__ x, const unsigned char* __restrict__ packed,
    const __half* __restrict__ scales, __half* __restrict__ out,
    int n_rows, int k_size, int group_size)
{
    gemv_wide_body<32>(x, packed, scales, out, n_rows, k_size, group_size);
}

// --------------------------------------------------------------------------
// host reference
// --------------------------------------------------------------------------

static inline float to_f16(float value) { return __half2float(__float2half(value)); }

static inline float nib_to_int(uint8_t byte, int parity) {
    const int raw = parity ? (byte >> 4) : (byte & 0x0f);
    return (float)(raw >= 8 ? raw - 16 : raw);
}

struct Dataset {
    std::vector<uint8_t> packed;  // [n, k/2]
    std::vector<float> scales;    // [n, k/g]  fp16-rounded
    std::vector<float> x;         // [m, k]    fp16-rounded
};

// Random nibbles, log-uniform per-group scales, normal activations.  The
// log-uniform spread over three decades is deliberate: it makes a wrong group
// index produce an order-of-magnitude error instead of a rounding-level one.
static void generate(Dataset& d, int n, int k, int g, int m, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> nib(0, 15);
    d.packed.resize((size_t)n * (k / 2));
    for (auto& byte : d.packed) {
        byte = (uint8_t)((nib(rng) & 0x0f) | ((nib(rng) & 0x0f) << 4));
    }
    std::uniform_real_distribution<double> log_scale(std::log(1e-3), std::log(1e-1));
    d.scales.resize((size_t)n * (k / g));
    for (auto& s : d.scales) s = to_f16((float)std::exp(log_scale(rng)));
    std::normal_distribution<float> normal(0.0f, 1.0f);
    d.x.resize((size_t)m * k);
    for (auto& v : d.x) v = to_f16(normal(rng));
}

// `round_weight` mirrors the GEMM's `__float2half_rn` on the dequantized weight.
static void reference(const Dataset& d, int m, int n, int k, int g, bool round_weight,
                      std::vector<double>& y) {
    y.assign((size_t)m * n, 0.0);
    for (int b = 0; b < m; ++b) {
        const float* xr = d.x.data() + (size_t)b * k;
        for (int r = 0; r < n; ++r) {
            const uint8_t* pr = d.packed.data() + (size_t)r * (k / 2);
            const float* sr = d.scales.data() + (size_t)r * (k / g);
            double acc = 0.0;
            for (int kk = 0; kk < k; ++kk) {
                double w = (double)nib_to_int(pr[kk >> 1], kk & 1) * (double)sr[kk / g];
                if (round_weight) w = (double)to_f16((float)w);
                acc += (double)xr[kk] * w;
            }
            y[(size_t)b * n + r] = acc;
        }
    }
}

struct Verdict {
    double max_abs = 0.0;
    double max_ref = 0.0;
    double norm = 0.0;   // max_abs / max|ref|  — scale invariant
    double rms = 0.0;    // sqrt(mean err^2) / max|ref|
    int nan_out = 0;
    bool ok = true;
};

// The verdict is on the *normalised* error, so it does not depend on how large
// the activations happen to be.  FP16 output rounding alone lands at ~3e-4;
// a structural indexing error lands at ~1.  The gate sits at 1e-3.
static Verdict compare(const std::vector<double>& ref, const std::vector<float>& got) {
    Verdict v;
    double sq = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double err = std::fabs((double)got[i] - ref[i]);
        if (!std::isfinite(got[i])) ++v.nan_out;
        v.max_abs = std::max(v.max_abs, err);
        v.max_ref = std::max(v.max_ref, std::fabs(ref[i]));
        sq += err * err;
    }
    v.norm = v.max_abs / std::max(v.max_ref, 1e-30);
    v.rms = std::sqrt(sq / (double)ref.size()) / std::max(v.max_ref, 1e-30);
    v.ok = (v.nan_out == 0) && (v.norm < 1e-3);
    return v;
}

// --------------------------------------------------------------------------
// device plumbing
// --------------------------------------------------------------------------

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    void alloc(size_t n) {
        count = n;
        CK(cudaMalloc((void**)&ptr, sizeof(T) * (n ? n : 1)));
    }
    void free() {
        if (ptr) CK(cudaFree(ptr));
        ptr = nullptr;
    }
};

static void upload_halves(DevBuf<__half>& dst, const std::vector<float>& src) {
    std::vector<__half> tmp(src.size());
    for (size_t i = 0; i < src.size(); ++i) tmp[i] = __float2half(src[i]);
    dst.alloc(tmp.size());
    CK(cudaMemcpy(dst.ptr, tmp.data(), sizeof(__half) * tmp.size(), cudaMemcpyHostToDevice));
}

struct Launch {
    // variant: 0 = production kernel, 1 = 8-byte loads, 2 = 16-byte loads.
    static void gemv(const DevBuf<__half>& x, const DevBuf<uint8_t>& p,
                     const DevBuf<__half>& s, DevBuf<__half>& out, int n, int k, int g,
                     int m, int block = 256, int variant = 0) {
        const int rows_per_block = block / 32;
        dim3 grid((n + rows_per_block - 1) / rows_per_block, m);
        const size_t smem = (size_t)k * sizeof(__half);
        if (variant == 2) {
            exp_gemv_v128<<<grid, block, smem>>>(x.ptr, p.ptr, s.ptr, out.ptr, n, k, g);
        } else if (variant == 1) {
            exp_gemv_v64<<<grid, block, smem>>>(x.ptr, p.ptr, s.ptr, out.ptr, n, k, g);
        } else {
            qwen2_w4a16_gemv<<<grid, block, smem>>>(x.ptr, p.ptr, s.ptr, out.ptr, n, k, g);
        }
        CK(cudaGetLastError());
    }
    static void gemm(const DevBuf<__half>& a, const DevBuf<uint8_t>& p,
                     const DevBuf<__half>& s, DevBuf<__half>& c, int m, int n, int k,
                     int g) {
        dim3 grid((n + 63) / 64, (m + 31) / 32);
        qwen2_w4a16_gemm<<<grid, 256>>>(a.ptr, p.ptr, s.ptr, c.ptr, m, n, k, g);
        CK(cudaGetLastError());
    }
};

static float time_ms(int iters, const std::function<void()>& body) {
    cudaEvent_t start, stop;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&stop));
    body();  // warm up
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(start));
    for (int i = 0; i < iters; ++i) body();
    CK(cudaEventRecord(stop));
    CK(cudaEventSynchronize(stop));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, start, stop));
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(stop));
    return ms / iters;
}

static double weight_bytes(int n, int k, int g) {
    return (double)n * (k / 2.0) + (double)n * (k / g) * 2.0;
}

// --------------------------------------------------------------------------
// correctness cases
// --------------------------------------------------------------------------

// `scale_shift` offsets the scales pointer by whole groups.  Nonzero is the
// negative control: the reference does not shift, so the verdict must fail.
static Verdict run_gemv(int n, int k, int g, int m, uint64_t seed, int scale_shift,
                        int variant = 0) {
    Dataset d;
    generate(d, n, k, g, m, seed);
    std::vector<double> ref;
    reference(d, m, n, k, g, /*round_weight=*/false, ref);

    DevBuf<__half> x, sc, out;
    DevBuf<uint8_t> pk;
    upload_halves(x, d.x);
    // One spare group at the tail so the negative control's one-group shift
    // stays inside the allocation instead of reading past it.
    std::vector<float> padded = d.scales;
    padded.resize(padded.size() + (size_t)(k / g), 1.0f);
    upload_halves(sc, padded);
    pk.alloc(d.packed.size());
    CK(cudaMemcpy(pk.ptr, d.packed.data(), d.packed.size(), cudaMemcpyHostToDevice));
    out.alloc((size_t)m * n);
    CK(cudaMemset(out.ptr, 0xff, sizeof(__half) * (size_t)m * n));  // NaN sentinel

    DevBuf<__half> shifted;
    shifted.ptr = sc.ptr + (size_t)scale_shift * (k / g);
    shifted.count = sc.count - (size_t)scale_shift * (k / g);
    Launch::gemv(x, pk, scale_shift ? shifted : sc, out, n, k, g, m, 256, variant);
    CK(cudaDeviceSynchronize());

    std::vector<__half> got((size_t)m * n);
    CK(cudaMemcpy(got.data(), out.ptr, sizeof(__half) * got.size(), cudaMemcpyDeviceToHost));
    std::vector<float> gotf(got.size());
    for (size_t i = 0; i < got.size(); ++i) gotf[i] = __half2float(got[i]);

    const Verdict v = compare(ref, gotf);
    x.free(); sc.free(); out.free(); pk.free();
    return v;
}

static Verdict run_gemm(int n, int k, int g, int m, uint64_t seed, int scale_shift) {
    Dataset d;
    generate(d, n, k, g, m, seed);
    std::vector<double> ref;
    reference(d, m, n, k, g, /*round_weight=*/true, ref);

    DevBuf<__half> a, sc, out;
    DevBuf<uint8_t> pk;
    upload_halves(a, d.x);
    std::vector<float> padded = d.scales;
    padded.resize(padded.size() + (size_t)(k / g), 1.0f);
    upload_halves(sc, padded);
    pk.alloc(d.packed.size());
    CK(cudaMemcpy(pk.ptr, d.packed.data(), d.packed.size(), cudaMemcpyHostToDevice));
    out.alloc((size_t)m * n);
    CK(cudaMemset(out.ptr, 0xff, sizeof(__half) * (size_t)m * n));

    DevBuf<__half> shifted;
    shifted.ptr = sc.ptr + (size_t)scale_shift * (k / g);
    shifted.count = sc.count - (size_t)scale_shift * (k / g);
    Launch::gemm(a, pk, scale_shift ? shifted : sc, out, m, n, k, g);
    CK(cudaDeviceSynchronize());

    std::vector<__half> got((size_t)m * n);
    CK(cudaMemcpy(got.data(), out.ptr, sizeof(__half) * got.size(), cudaMemcpyDeviceToHost));
    std::vector<float> gotf(got.size());
    for (size_t i = 0; i < got.size(); ++i) gotf[i] = __half2float(got[i]);

    const Verdict v = compare(ref, gotf);
    a.free(); sc.free(); out.free(); pk.free();
    return v;
}

static void report(const char* tag, const char* kind, int n, int k, int g, int m,
                   const Verdict& v, bool expect_fail) {
    const bool pass = expect_fail ? (!v.ok) : v.ok;
    if (!pass) ++g_failures;
    std::printf("[%s] %-4s n=%-6d k=%-6d g=%-4d m=%-3d  |y|max=%-8.2f max_err=%-10.3e "
                "norm=%-8.2e rms=%-8.2e nan=%-3d  %s\n",
                tag, kind, n, k, g, m, v.max_ref, v.max_abs, v.norm, v.rms, v.nan_out,
                expect_fail ? (v.ok ? "FAIL (negative control not caught -> check is void)" : "OK (failed as required)")
                            : (v.ok ? "OK" : "FAIL"));
}

// --------------------------------------------------------------------------
// benchmarks
// --------------------------------------------------------------------------

static float bench_gemv(const DevBuf<__half>& x, const DevBuf<uint8_t>& pk,
                        const DevBuf<__half>& sc, DevBuf<__half>& out, int n, int k,
                        int g, int m, int block, int iters, int variant = 0) {
    float ms = time_ms(iters, [&] { Launch::gemv(x, pk, sc, out, n, k, g, m, block, variant); });
    const double bytes = weight_bytes(n, k, g) + (double)m * k * 2.0;
    std::printf("[time] gemv n=%-6d k=%-6d m=%-2d blk=%-4d v=%d  %8.3f ms  %6.1f GB/s\n",
                n, k, m, block, variant, ms, bytes / ms / 1e6);
    return ms;
}

static float bench_gemm(const DevBuf<__half>& a, const DevBuf<uint8_t>& pk,
                        const DevBuf<__half>& sc, DevBuf<__half>& out, int n, int k,
                        int g, int m, int iters) {
    float ms = time_ms(iters, [&] { Launch::gemm(a, pk, sc, out, m, n, k, g); });
    std::printf("[time] gemm n=%-6d k=%-6d m=%-2d        %8.3f ms  %6.1f GB/s  %6.1f GFLOP/s\n",
                n, k, m, ms, weight_bytes(n, k, g) / ms / 1e6,
                2.0 * m * n * (double)k / ms / 1e6);
    return ms;
}

static void memory_baseline() {
    const size_t bytes = 512ull << 20;
    void* buf = nullptr;
    void* buf2 = nullptr;
    CK(cudaMalloc(&buf, bytes));
    CK(cudaMalloc(&buf2, bytes));
    const float memset_ms = time_ms(50, [&] { CK(cudaMemset(buf, 0, bytes)); });
    const float copy_ms =
        time_ms(50, [&] { CK(cudaMemcpy(buf2, buf, bytes, cudaMemcpyDeviceToDevice)); });
    std::printf("[mem ] memset 512MB %8.3f ms -> %6.1f GB/s (write)\n", memset_ms,
                bytes / memset_ms / 1e6);
    std::printf("[mem ] d2d    512MB %8.3f ms -> %6.1f GB/s (read+write)\n", copy_ms,
                2.0 * bytes / copy_ms / 1e6);
    CK(cudaFree(buf));
    CK(cudaFree(buf2));
}

int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    const double spec_bw = prop.memoryClockRate / 1e6 * (prop.memoryBusWidth / 8.0) * 2.0;
    std::printf("[dev ] %s  sm_%d%d  SM=%d  clock=%.2f GHz  mem=%.1f GB  spec_bw=%.0f GB/s\n\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                prop.clockRate / 1e6, prop.totalGlobalMem / 1e9, spec_bw);

    std::printf("=== 1. numerics: CUDA kernel vs double-precision CPU reference ===\n");
    // Real Qwen2.5-3B projections, then deliberately ragged ones.
    struct G { int n, k, g, m; uint64_t seed; };
    const G gemv_cases[] = {
        {2048, 2048, 128, 1, 11},   // q_proj / o_proj
        {256, 2048, 128, 1, 12},    // k_proj / v_proj
        {11008, 2048, 128, 1, 13},  // gate_proj / up_proj
        {2048, 11008, 128, 1, 14},  // down_proj
        {100, 256, 128, 1, 15},     // N 不是 8 的倍数 → 尾块掩码
        {37, 96, 32, 3, 16},        // g=32，k/g=3 → 组索引边界
        {64, 4096, 128, 2, 17},     // 长 K，多 word 迭代
    };
    for (const G& c : gemv_cases) {
        report("gemv", "", c.n, c.k, c.g, c.m, run_gemv(c.n, c.k, c.g, c.m, c.seed, 0), false);
    }
    const G gemm_cases[] = {
        {2048, 2048, 128, 33, 21},  // M 跨两个 32 行 tile
        {100, 2048, 128, 1, 22},    // N 不是 64 的倍数
        {512, 1024, 128, 32, 23},   // M 恰好整除
        {64, 96, 32, 5, 24},        // 小 K，多 K-tile（BK=32）
        {128, 4096, 128, 16, 25},   // 长 K 分块
    };
    for (const G& c : gemm_cases) {
        report("gemm", "", c.n, c.k, c.g, c.m, run_gemm(c.n, c.k, c.g, c.m, c.seed, 0), false);
    }

    std::printf("\n--- 1b. experimental wide-load variants (same maths, wider loads) ---\n");
    for (int variant : {1, 2}) {
        const char* name = variant == 1 ? "v64" : "v128";
        report("exp ", name, 2048, 2048, 128, 1, run_gemv(2048, 2048, 128, 1, 11, 0, variant), false);
        report("exp ", name, 11008, 2048, 128, 1, run_gemv(11008, 2048, 128, 1, 13, 0, variant), false);
        report("exp ", name, 2048, 11008, 128, 1, run_gemv(2048, 11008, 128, 1, 14, 0, variant), false);
        report("exp ", name, 37, 96, 32, 3, run_gemv(37, 96, 32, 3, 16, 0, variant), false);
    }

    std::printf("\n=== 2. negative control: scales pointer shifted by one group, must FAIL ===\n");
    report("neg ", "gemv", 2048, 2048, 128, 1, run_gemv(2048, 2048, 128, 1, 11, 1), true);
    report("neg ", "gemm", 2048, 2048, 128, 33, run_gemm(2048, 2048, 128, 33, 21, 1), true);

    std::printf("\n=== 3. bandwidth baseline ===\n");
    memory_baseline();

    std::printf("\n=== 4. latency, real Qwen2.5-3B shapes ===\n");
    const int kHidden = 2048, kInter = 11008, kVocab = 151936;
    DevBuf<__half> xb, sc, out;
    DevBuf<uint8_t> pk;
    const size_t maxPack = std::max((size_t)kVocab * (kHidden / 2),
                                    (size_t)kInter * (kInter / 2));
    const size_t maxScales = (size_t)kVocab * (kHidden / 128);
    upload_halves(xb, std::vector<float>(8 * kInter, 1.0f));  // [8, 11008]
    upload_halves(sc, std::vector<float>(maxScales, 0.01f));
    pk.alloc(maxPack);
    CK(cudaMemset(pk.ptr, 0x88, maxPack));  // 任意字节，只测时间
    out.alloc(std::max((size_t)kVocab, (size_t)64 * kInter));

    const float q = bench_gemv(xb, pk, sc, out, kHidden, kHidden, 128, 1, 256, 300);
    const float kv = bench_gemv(xb, pk, sc, out, 256, kHidden, 128, 1, 256, 300);
    const float gate = bench_gemv(xb, pk, sc, out, kInter, kHidden, 128, 1, 256, 300);
    const float down = bench_gemv(xb, pk, sc, out, kHidden, kInter, 128, 1, 256, 300);
    const float vocab = bench_gemv(xb, pk, sc, out, kVocab, kHidden, 128, 1, 256, 100);

    std::printf("\n--- 4b. block-size sweep (gate_proj 11008x2048) ---\n");
    for (int block : {128, 256, 512, 1024}) {
        bench_gemv(xb, pk, sc, out, kInter, kHidden, 128, 1, block, 200);
    }
    std::printf("\n--- 4c. batch sweep (same kernel, L2 reuse of weights) ---\n");
    for (int m : {1, 2, 4, 8}) {
        bench_gemv(xb, pk, sc, out, kInter, kHidden, 128, m, 256, 100);
    }

    std::printf("\n--- 4d. prefill (tiled GEMM) ---\n");
    const float prefill = bench_gemm(xb, pk, sc, out, kInter, kHidden, 128, 8, 100);
    bench_gemm(xb, pk, sc, out, kInter, kHidden, 128, 32, 100);
    bench_gemm(xb, pk, sc, out, kInter, kHidden, 128, 64, 100);

    std::printf("\n--- 4e. variant timing, same three shapes ---\n");
    float wide_q = 0, wide_gate = 0, wide_down = 0, wide_vocab = 0;
    for (int variant : {0, 1, 2}) {
        const float vq = bench_gemv(xb, pk, sc, out, kHidden, kHidden, 128, 1, 512, 300, variant);
        const float vg = bench_gemv(xb, pk, sc, out, kInter, kHidden, 128, 1, 512, 300, variant);
        const float vd = bench_gemv(xb, pk, sc, out, kHidden, kInter, 128, 1, 512, 300, variant);
        const float vv = bench_gemv(xb, pk, sc, out, kVocab, kHidden, 128, 1, 512, 100, variant);
        if (variant == 2) { wide_q = vq; wide_gate = vg; wide_down = vd; wide_vocab = vv; }
    }

    std::printf("\n=== 5. one 3B draft step, from the measurements ===\n");
    const double layer_ms = q * 2 + kv * 2 + gate * 2 + down;
    std::printf("per layer: q*2 + kv*2 + gate*2 + down\n");
    std::printf("    = %.3f*2 + %.3f*2 + %.3f*2 + %.3f = %.3f ms\n", q, kv, gate, down,
                layer_ms);
    std::printf("36 layers        = %6.2f ms\n", layer_ms * 36);
    std::printf("lm_head(151936)  = %6.2f ms\n", vocab);
    std::printf("one token total  = %6.2f ms  (= %.1f token/s, single-request ceiling)\n",
                layer_ms * 36 + vocab, 1000.0 / (layer_ms * 36 + vocab));
    const double weight_gb =
        (36.0 * (2 * 2048.0 * 2048 + 2 * 256.0 * 2048 + 3.0 * 11008 * 2048) +
         151936.0 * 2048) * 0.5 * (1.0 + 2.0 / 128.0) / 1e9;
    std::printf("weights %.3f GB; spec-bandwidth floor = %.2f ms/token\n", weight_gb,
                weight_gb / (spec_bw / 1e3));
    std::printf("prefill(m=8, gate) = %.3f ms\n", prefill);

    xb.free(); pk.free(); sc.free(); out.free();
    std::printf("\n%s (%d checks failed)\n", g_failures ? "FAILED" : "ALL GREEN", g_failures);
    return g_failures ? 1 : 0;
}
