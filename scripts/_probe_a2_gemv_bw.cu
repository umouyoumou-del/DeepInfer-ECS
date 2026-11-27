// ---------------------------------------------------------------------------
// Why does the W4A16 GEMV only reach 34 GB/s on a 167 GB/s device?
//
// The full kernel and the wide-load variants both plateau near 34 GB/s while
// memset/d2d reach 156/167 GB/s, and per-batch latency is exactly linear in m
// (weights read m times, never reused).  Three suspects, peeled apart here by
// building up from a bare streaming read:
//
//   A  k_read      stream the packed weights only, uint4 per lane, no x, no
//                  scales, no int4 decode.  This is the memory-system ceiling
//                  for the exact access pattern (one warp owns one row).
//   B  k_read_sx   same, plus the per-block shared_x staging copy that the
//                  production kernel does (4 KB per block, 1376 blocks).
//   C  k_read2     same as A but one warp owns two rows, doubling the number
//                  of independent in-flight requests per warp.
//   D  k_full_ldg  full arithmetic (scale + int4 sign-extend + fma) with x read
//                  through __ldg instead of shared, uint4 loads, 2 iterations.
//
// If A is near the memset baseline then the memory system is fine and the
// production kernel is losing time to C-level concurrency and arithmetic; if A
// is already near 34 GB/s then one-warp-per-row is itself the problem.
// ---------------------------------------------------------------------------
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(call)                                                              \
    do {                                                                      \
        cudaError_t e_ = (call);                                              \
        if (e_ != cudaSuccess) {                                              \
            std::printf("CUDA ERR %d: %s\n", __LINE__, cudaGetErrorString(e_)); \
            std::exit(1);                                                     \
        }                                                                     \
    } while (0)

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float i4(unsigned int v) {
    const int t = (int)(v & 0x0f);
    return (float)(t >= 8 ? t - 16 : t);
}

// --- A: pure streaming read, uint4 per lane, one warp per row ---------------
extern "C" __global__ void k_read(const unsigned char* __restrict__ p,
                                  float* __restrict__ sink, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n) return;
    const uint4* rp = reinterpret_cast<const uint4*>(p + (size_t)row * (k / 2));
    const int nvec = (k / 2) >> 4;                 // 16 bytes per uint4
    float acc = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
        const uint4 w = rp[i];
        acc += (float)(w.x & 0xf) + (float)(w.y & 0xf) +
               (float)(w.z & 0xf) + (float)(w.w & 0xf);
    }
    acc = warp_sum(acc);
    if (lane == 0) sink[row] = acc;
}

// --- B: same, plus the shared_x staging copy the production kernel does -----
extern "C" __global__ void k_read_sx(const __half* __restrict__ x,
                                     const unsigned char* __restrict__ p,
                                     float* __restrict__ sink, int n, int k) {
    extern __shared__ __half sx[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n) return;
    const uint4* rp = reinterpret_cast<const uint4*>(p + (size_t)row * (k / 2));
    const int nvec = (k / 2) >> 4;
    float acc = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
        const uint4 w = rp[i];
        acc += __half2float(sx[i & (k - 1)]) * 1e-6f;
        acc += (float)(w.x & 0xf) + (float)(w.y & 0xf) +
               (float)(w.z & 0xf) + (float)(w.w & 0xf);
    }
    acc = warp_sum(acc);
    if (lane == 0) sink[row] = acc;
}

// --- C: one warp owns two rows -> two independent request streams -----------
extern "C" __global__ void k_read2(const unsigned char* __restrict__ p,
                                   float* __restrict__ sink, int n, int k) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int base = (blockIdx.x * (blockDim.x >> 5) + warp) * 2;
    if (base + 1 >= n) return;
    const int nvec = (k / 2) >> 4;
    const uint4* r0 = reinterpret_cast<const uint4*>(p + (size_t)base * (k / 2));
    const uint4* r1 = reinterpret_cast<const uint4*>(p + (size_t)(base + 1) * (k / 2));
    float a0 = 0.0f, a1 = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
        const uint4 w0 = r0[i];
        const uint4 w1 = r1[i];
        a0 += (float)(w0.x & 0xf) + (float)(w0.y & 0xf) +
              (float)(w0.z & 0xf) + (float)(w0.w & 0xf);
        a1 += (float)(w1.x & 0xf) + (float)(w1.y & 0xf) +
              (float)(w1.z & 0xf) + (float)(w1.w & 0xf);
    }
    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0) {
        sink[base] = a0;
        sink[base + 1] = a1;
    }
}

// --- D: full arithmetic, uint4 loads, x via __ldg (no shared staging) -------
extern "C" __global__ void k_full_ldg(const __half* __restrict__ x,
                                      const unsigned char* __restrict__ p,
                                      const __half* __restrict__ s,
                                      __half* __restrict__ out,
                                      int n, int k, int g) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n) return;
    const uint4* rp = reinterpret_cast<const uint4*>(p + (size_t)row * (k / 2));
    const __half* rs = s + (size_t)row * (k / g);
    const int nvec = (k / 2) >> 4;
    float acc = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
        const uint4 wi = rp[i];
        const unsigned int ws[4] = {wi.x, wi.y, wi.z, wi.w};
        const int k0 = i * 32;
        // 32 weights per uint4, group_size divides 32 for every shape we use,
        // so one scale covers the whole span.
        const float sc = __half2float(rs[k0 / g]);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned int word = ws[j >> 2];
            const int sh = (j & 3) * 8;
            const int kk = k0 + j * 2;
            acc += __half2float(__ldg(x + kk)) * sc * i4(word >> sh);
            acc += __half2float(__ldg(x + kk + 1)) * sc * i4(word >> (sh + 4));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] = __float2half_rn(acc);
}

// --- E: the shape the data points at: shared_x kept, uint4 weights, half2 fma -
// B proved the staging copy costs only 4.6%, D proved scalar __ldg(x) is fatal
// (32x sector amplification on x).  So keep shared_x and spend the budget on
// wide weight loads with a broken dependency chain.
extern "C" __global__ void k_full_sx(const __half* __restrict__ x,
                                     const unsigned char* __restrict__ p,
                                     const __half* __restrict__ s,
                                     __half* __restrict__ out,
                                     int n, int k, int g) {
    extern __shared__ __half sx[];
    for (int i = threadIdx.x; i < k; i += blockDim.x) sx[i] = x[i];
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row >= n) return;
    const uint4* rp = reinterpret_cast<const uint4*>(p + (size_t)row * (k / 2));
    const __half* rs = s + (size_t)row * (k / g);
    const int nvec = (k / 2) >> 4;
    float acc = 0.0f;
    for (int i = lane; i < nvec; i += 32) {
        const uint4 wi = rp[i];
        const unsigned int ws[4] = {wi.x, wi.y, wi.z, wi.w};
        const int k0 = i * 32;
        const float sc = __half2float(rs[k0 / g]);
        const __half2* xp = reinterpret_cast<const __half2*>(sx + k0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const unsigned int word = ws[j >> 2];
            const int sh = (j & 3) * 8;
            const __half2 xv = xp[j];
            const float lo = __half2float(__low2half(xv)) * i4(word >> sh);
            const float hi = __half2float(__high2half(xv)) * i4(word >> (sh + 4));
            switch (j & 3) {
                case 0: a0 += lo + hi; break;
                case 1: a1 += lo + hi; break;
                case 2: a2 += lo + hi; break;
                default: a3 += lo + hi; break;
            }
        }
        acc += ((a0 + a1) + (a2 + a3)) * sc;
    }
    acc = warp_sum(acc);
    if (lane == 0) out[row] = __float2half_rn(acc);
}

// ---------------------------------------------------------------------------
struct Dev {
    __half* x = nullptr;
    uint8_t* pk = nullptr;
    __half* sc = nullptr;
    __half* out = nullptr;
    float* sink = nullptr;
};

static float time_ms(int iters, void (*body)(void*), void* ctx) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) body(ctx);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) body(ctx);
    CK(cudaEventRecord(b));
    CK(cudaDeviceSynchronize());
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms / iters;
}

struct Ctx {
    const Dev* d;
    int n, k, g, block, mode;
};

static void dispatch(void* raw) {
    Ctx* c = (Ctx*)raw;
    const Dev& d = *c->d;
    const int wpb = c->block / 32;
    switch (c->mode) {
        case 0: {
            const int grid = (c->n + wpb - 1) / wpb;
            k_read<<<grid, c->block>>>(d.pk, d.sink, c->n, c->k);
        } break;
        case 1: {
            const int grid = (c->n + wpb - 1) / wpb;
            k_read_sx<<<grid, c->block, (size_t)c->k * sizeof(__half)>>>(
                d.x, d.pk, d.sink, c->n, c->k);
        } break;
        case 2: {
            const int grid = (c->n / 2 + wpb - 1) / wpb;
            k_read2<<<grid, c->block>>>(d.pk, d.sink, c->n, c->k);
        } break;
        case 3: {
            const int grid = (c->n + wpb - 1) / wpb;
            k_full_ldg<<<grid, c->block>>>(d.x, d.pk, d.sc, d.out, c->n, c->k, c->g);
        } break;
        case 4: {
            const int grid = (c->n + wpb - 1) / wpb;
            k_full_sx<<<grid, c->block, (size_t)c->k * sizeof(__half)>>>(
                d.x, d.pk, d.sc, d.out, c->n, c->k, c->g);
        } break;
    }
    CK(cudaGetLastError());
}

int main() {
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    const double spec_bw =
        prop.memoryClockRate / 1e6 * (prop.memoryBusWidth / 8.0) * 2.0;
    std::printf("[dev ] %s  SM=%d  mem=%.1f GB  spec_bw=%.0f GB/s\n\n",
                prop.name, prop.multiProcessorCount,
                prop.totalGlobalMem / 1e9, spec_bw);

    // Real 3B shape: gate_proj 11008 x 2048, group 128.
    const int n = 11008, k = 2048, g = 128;
    const size_t weight_bytes = (size_t)n * (k / 2) + (size_t)n * (k / g) * 2;
    const double weight_gb = weight_bytes / 1e9;

    Dev d;
    CK(cudaMalloc(&d.x, sizeof(__half) * k));
    CK(cudaMalloc(&d.pk, (size_t)n * (k / 2)));
    CK(cudaMalloc(&d.sc, sizeof(__half) * (size_t)n * (k / g)));
    CK(cudaMalloc(&d.out, sizeof(__half) * n));
    CK(cudaMalloc(&d.sink, sizeof(float) * n));
    CK(cudaMemset(d.x, 0x00, sizeof(__half) * k));
    CK(cudaMemset(d.pk, 0x88, (size_t)n * (k / 2)));
    CK(cudaMemset(d.sc, 0x00, sizeof(__half) * (size_t)n * (k / g)));
    CK(cudaMemset(d.sink, 0, sizeof(float) * n));

    // backend baseline
    void* big = nullptr;
    CK(cudaMalloc(&big, 512u << 20));
    {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        CK(cudaEventRecord(a));
        for (int i = 0; i < 20; ++i) CK(cudaMemsetAsync(big, 0, 512u << 20));
        CK(cudaEventRecord(b));
        CK(cudaDeviceSynchronize());
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, a, b));
        ms /= 20;
        std::printf("[base] memset 512MB  %8.3f ms  %6.1f GB/s (write)\n",
                    ms, (512.0 * 1024 * 1024) / ms / 1e6);
        CK(cudaEventRecord(a));
        for (int i = 0; i < 20; ++i)
            CK(cudaMemcpyAsync(big, big, 512u << 20, cudaMemcpyDeviceToDevice));
        CK(cudaEventRecord(b));
        CK(cudaDeviceSynchronize());
        CK(cudaEventElapsedTime(&ms, a, b));
        ms /= 20;
        std::printf("[base] d2d    512MB  %8.3f ms  %6.1f GB/s (r+w)\n\n",
                    ms, 2.0 * (512.0 * 1024 * 1024) / ms / 1e6);
        CK(cudaEventDestroy(a));
        CK(cudaEventDestroy(b));
        cudaFree(big);
    }

    const char* names[5] = {
        "A  k_read     stream only, uint4, no shared, no math",
        "B  k_read_sx  + per-block shared_x staging copy",
        "C  k_read2    two rows per warp (2x in-flight)",
        "D  k_full_ldg full math, uint4, x via __ldg, 2 iters",
        "E  k_full_sx  full math, uint4, shared_x, 4 accumulators",
    };

    std::printf("weights %.3f GB, shape n=%d k=%d g=%d, m=1\n\n", weight_gb, n, k, g);
    std::printf("%-56s %8s %8s %7s\n", "variant", "ms", "GB/s", "of peak");
    float best = 1e9f;
    for (int mode = 0; mode < 5; ++mode) {
        Ctx c{&d, n, k, g, 256, mode};
        const float ms = time_ms(300, dispatch, &c);
        if (mode == 4) best = ms;
        std::printf("%-56s %8.4f %8.1f %6.1f%%\n", names[mode], ms,
                    weight_gb * 1e3 / ms, weight_gb * 1e3 / ms / 167.0 * 100.0);
    }

    // block sweep on the best variant (A) -- is it launch-bound or occupancy-bound?
    std::printf("\nblock sweep on A:\n");
    for (int blk : {128, 256, 512, 1024}) {
        Ctx c{&d, n, k, g, blk, 0};
        const float ms = time_ms(300, dispatch, &c);
        std::printf("  block=%-5d %8.4f ms  %6.1f GB/s\n", blk, ms,
                    weight_gb * 1e3 / ms);
    }

    std::printf("\nblock sweep on C (two rows per warp):\n");
    for (int blk : {128, 256, 512, 1024}) {
        Ctx c{&d, n, k, g, blk, 2};
        const float ms = time_ms(300, dispatch, &c);
        std::printf("  block=%-5d %8.4f ms  %6.1f GB/s\n", blk, ms,
                    weight_gb * 1e3 / ms);
    }

    std::printf("\nblock sweep on E (the full kernel, eventual replacement):\n");
    float best_e = 1e9f;
    for (int blk : {128, 256, 512, 1024}) {
        Ctx c{&d, n, k, g, blk, 4};
        const float ms = time_ms(300, dispatch, &c);
        if (ms < best_e) best_e = ms;
        std::printf("  block=%-5d %8.4f ms  %6.1f GB/s\n", blk, ms,
                    weight_gb * 1e3 / ms);
    }
    best = best_e;

    // Also the shapes that make up a draft step, to check the model holds.
    // One Qwen2.5-3B layer is q,o (2048x2048) + k,v (256x2048) +
    // gate,up (11008x2048) + down (2048x11008); lm_head runs once.
    std::printf("\nE on every shape of a draft step (block=256):\n");
    const int shapes[5][2] = {
        {2048, 2048},      // q_proj, o_proj
        {256, 2048},       // k_proj, v_proj
        {11008, 2048},     // gate_proj, up_proj
        {2048, 11008},     // down_proj
        {151936, 2048},    // lm_head
    };
    double per_layer = 0.0, lm_head_ms = 0.0;
    for (int s = 0; s < 5; ++s) {
        const int ns = shapes[s][0], ks = shapes[s][1];
        const size_t bytes = (size_t)ns * (ks / 2) + (size_t)ns * (ks / g) * 2;
        Dev dd;
        CK(cudaMalloc(&dd.x, sizeof(__half) * ks));
        CK(cudaMalloc(&dd.pk, (size_t)ns * (ks / 2)));
        CK(cudaMalloc(&dd.sc, sizeof(__half) * (size_t)ns * (ks / g)));
        CK(cudaMalloc(&dd.out, sizeof(__half) * ns));
        CK(cudaMalloc(&dd.sink, 4));
        CK(cudaMemset(dd.x, 0x00, sizeof(__half) * ks));
        CK(cudaMemset(dd.pk, 0x88, (size_t)ns * (ks / 2)));
        CK(cudaMemset(dd.sc, 0x00, sizeof(__half) * (size_t)ns * (ks / g)));
        Ctx c{&dd, ns, ks, g, 256, 4};
        const float ms = time_ms(300, dispatch, &c);
        const double gbs = bytes / 1e6 / ms;
        std::printf("  n=%-6d k=%-6d %8.4f ms  %6.1f GB/s  (%.3f MB)\n",
                    ns, ks, ms, gbs, bytes / 1e6);
        if (s == 0) per_layer += ms * 2.0;
        else if (s == 1) per_layer += ms * 2.0;
        else if (s == 2) per_layer += ms * 2.0;
        else if (s == 3) per_layer += ms;
        else lm_head_ms = ms;
        cudaFree(dd.x); cudaFree(dd.pk); cudaFree(dd.sc);
        cudaFree(dd.out); cudaFree(dd.sink);
    }
    std::printf("  per layer = %.3f ms   -> 36 layers = %.2f ms\n",
                per_layer, per_layer * 36.0);
    std::printf("  lm_head = %.3f ms (runs once per token)\n", lm_head_ms);
    std::printf("  ONE DRAFT TOKEN = %.2f ms  (= %.1f token/s, single request)\n",
                per_layer * 36.0 + lm_head_ms,
                1000.0 / (per_layer * 36.0 + lm_head_ms));

    const double best_bw = weight_gb * 1e3 / best;
    std::printf("\nfloor for one 3B draft step at the best measured stream rate:\n");
    std::printf("  best stream %6.1f GB/s  ->  1.567 GB of weights = %6.2f ms/token\n",
                best_bw, 1.567 / best_bw * 1000.0);
    std::printf("  (production kernel today: 48.3 ms/token; 9B-Q4 target: ~34.6 ms)\n");

    cudaFree(d.x);
    cudaFree(d.pk);
    cudaFree(d.sc);
    cudaFree(d.out);
    cudaFree(d.sink);
    return 0;
}
