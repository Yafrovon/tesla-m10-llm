// q8p_bench.cu - the helper expert kernel of patch 0006 outside the engine, with variants, on one GM107.
//
// Build:  nvcc -O3 -std=c++17 -arch=sm_50 -o q8p_bench q8p_bench.cu
// Run:    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./q8p_bench [reps=200]
//
// A "launch" is what one M10 gets for one layer of one verify window: G experts (groups), each routed by 1..n tokens (entries).
// The engine's timer (STRATA_REMOTE_PROF, batch s3-03) measured 0.32 ms per launch at 3.2 experts / 5 entries with the kernels
// "gu_v1" + "down_v1" below.  This bench times each kernel alone and in pairs for several launch shapes, and checks every variant
// against v1 (max relative difference of the output rows).
//
// Slot layout (v1, as in the engine): gate int8 [512][2048] | up int8 [512][2048] | down int8 [2048][512] | gate scales fp16 [512][64]
// | up scales fp16 [512][64] | down scales fp16 [2048][16].   The transposed down variant uses its own copy of the down part:
// down words [128][2048] (word = 4 consecutive inputs of one output row) and scales fp16 [16][2048].
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)

constexpr int H = 2048, FF = 512, E = 4;
constexpr size_t UP = 1u << 20, DOWN = 2u << 20, SG = 3u << 20, SU = SG + 65536, SD = SU + 65536, BLOB = SD + 65536;

__device__ __forceinline__ float wsum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16); v += __shfl_down_sync(0xffffffffu, v, 8); v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2); v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ int dot4(uint32_t v, uint32_t u) {
    int t = (int) (int8_t) (v) * (int) (int8_t) (u);
    t += (int) (int8_t) (v >> 8) * (int) (int8_t) (u >> 8);
    t += (int) (int8_t) (v >> 16) * (int) (int8_t) (u >> 16);
    t += ((int32_t) v >> 24) * ((int32_t) u >> 24);
    return t;
}

// shared by the gate/up variants: stage the entries' activations, and quantize a block's 32 intermediates
#define GU_HEAD \
    const int g = blockIdx.y; \
    if (g >= *n_groups) return; \
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0; \
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]); \
    __shared__ uint32_t xs[E][H / 4]; \
    __shared__ float xd[E][H / 32]; \
    __shared__ float hb[E][32]; \
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#define GU_STAGE \
        const int c = min(E, cnt - base); \
        for (int i = threadIdx.x; i < c * (H / 4); i += blockDim.x) { \
            const int e = i / (H / 4), w = i % (H / 4); \
            const uint8_t* blk = xq + ((size_t) ent_tok[e0 + base + e] * (H / 32) + (w >> 3)) * 36; \
            xs[e][w] = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4); \
        } \
        for (int i = threadIdx.x; i < c * (H / 32); i += blockDim.x) { \
            const int e = i / (H / 32), b = i % (H / 32); \
            xd[e][b] = __half2float(*reinterpret_cast<const __half*>(xq + ((size_t) ent_tok[e0 + base + e] * (H / 32) + b) * 36)); \
        } \
        __syncthreads();
#define GU_QUANT \
        __syncthreads(); \
        if (warp < c) { \
            const float v = hb[warp][lane]; \
            const float amax = wmax(fabsf(v)); \
            const float d = amax / 127.0f; \
            const float id = d != 0.0f ? 1.0f / d : 0.0f; \
            const int q = (int) roundf(v * id); \
            float sum = wsum((float) q); \
            uint8_t* blk = hq + ((size_t) (e0 + base + warp) * (FF / 32) + blockIdx.x) * 36; \
            blk[4 + lane] = (uint8_t) (int8_t) q; \
            if (lane == 0) { reinterpret_cast<__half*>(blk)[0] = __float2half(d); reinterpret_cast<__half*>(blk)[1] = __float2half(d * sum); } \
        } \
        __syncthreads();
#define GU_ARGS const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups, \
                const int32_t* __restrict__ ent_tok, const uint8_t* __restrict__ xq, uint8_t* __restrict__ hq

// v1 = the engine's kernel: 256 threads, a warp does 4 rows one after the other; lane j reads word j of the row (16 trips), one scale load and one FMA per word
__global__ void __launch_bounds__(256) gu_v1(GU_ARGS) {
    GU_HEAD
    for (int base = 0; base < cnt; base += E) {
        GU_STAGE
        for (int rr = 0; rr < 4; ++rr) {
            const int row = blockIdx.x * 32 + warp * 4 + rr;
            const uint32_t* G = reinterpret_cast<const uint32_t*>(blob + (size_t) row * H);
            const uint32_t* U = reinterpret_cast<const uint32_t*>(blob + UP + (size_t) row * H);
            const __half* SGp = reinterpret_cast<const __half*>(blob + SG) + (size_t) row * (H / 32);
            const __half* SUp = reinterpret_cast<const __half*>(blob + SU) + (size_t) row * (H / 32);
            float ag[E], au[E];
#pragma unroll
            for (int e = 0; e < E; ++e) { ag[e] = 0.0f; au[e] = 0.0f; }
            for (int j = lane; j < H / 4; j += 32) {
                const uint32_t wg = G[j], wu = U[j];
                const float sg = __half2float(SGp[j >> 3]), su = __half2float(SUp[j >> 3]);
#pragma unroll
                for (int e = 0; e < E; ++e)
                    if (e < c) {
                        const uint32_t u = xs[e][j];
                        const float d = xd[e][j >> 3];
                        ag[e] = fmaf((float) dot4(wg, u), sg * d, ag[e]);
                        au[e] = fmaf((float) dot4(wu, u), su * d, au[e]);
                    }
            }
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (e < c) {
                    const float a = wsum(ag[e]), b = wsum(au[e]);
                    if (lane == 0) hb[e][warp * 4 + rr] = a / (1.0f + expf(-a)) * b;
                }
        }
        GU_QUANT
    }
}

// blk: a lane owns whole 32-value blocks (2 of the row's 64): 8 word loads per block, the int8 products summed as an integer,
// ONE scale load and ONE FMA per block instead of per word.  Lanes read addresses 32 bytes apart.  TPB threads a block (32 rows a block).
template <int TPB>
__global__ void __launch_bounds__(TPB) gu_blk(GU_ARGS) {
    GU_HEAD
    constexpr int RPW = 32 / (TPB / 32);
    for (int base = 0; base < cnt; base += E) {
        GU_STAGE
        for (int rr = 0; rr < RPW; ++rr) {
            const int row = blockIdx.x * 32 + warp * RPW + rr;
            const uint32_t* G = reinterpret_cast<const uint32_t*>(blob + (size_t) row * H);
            const uint32_t* U = reinterpret_cast<const uint32_t*>(blob + UP + (size_t) row * H);
            const __half* SGp = reinterpret_cast<const __half*>(blob + SG) + (size_t) row * (H / 32);
            const __half* SUp = reinterpret_cast<const __half*>(blob + SU) + (size_t) row * (H / 32);
            float ag[E], au[E];
#pragma unroll
            for (int e = 0; e < E; ++e) { ag[e] = 0.0f; au[e] = 0.0f; }
            for (int b = lane; b < H / 32; b += 32) {
                int tg[E], tu[E];
#pragma unroll
                for (int e = 0; e < E; ++e) { tg[e] = 0; tu[e] = 0; }
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t wg = G[b * 8 + k], wu = U[b * 8 + k];
#pragma unroll
                    for (int e = 0; e < E; ++e)
                        if (e < c) { const uint32_t u = xs[e][b * 8 + k]; tg[e] += dot4(wg, u); tu[e] += dot4(wu, u); }
                }
                const float sg = __half2float(SGp[b]), su = __half2float(SUp[b]);
#pragma unroll
                for (int e = 0; e < E; ++e)
                    if (e < c) { const float d = xd[e][b]; ag[e] = fmaf((float) tg[e], sg * d, ag[e]); au[e] = fmaf((float) tu[e], su * d, au[e]); }
            }
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (e < c) {
                    const float a = wsum(ag[e]), bb = wsum(au[e]);
                    if (lane == 0) hb[e][warp * RPW + rr] = a / (1.0f + expf(-a)) * bb;
                }
        }
        GU_QUANT
    }
}

// wsumi: as v1 (lane j = word j, contiguous 128-byte warp loads) but the 8 lanes of a 32-value block add their integer products with shuffles
// before the scale: one FMA per block per entry, done by every 8th lane.  16 trips, 3 shuffle stages each.
__global__ void __launch_bounds__(256) gu_wsumi(GU_ARGS) {
    GU_HEAD
    for (int base = 0; base < cnt; base += E) {
        GU_STAGE
        for (int rr = 0; rr < 4; ++rr) {
            const int row = blockIdx.x * 32 + warp * 4 + rr;
            const uint32_t* G = reinterpret_cast<const uint32_t*>(blob + (size_t) row * H);
            const uint32_t* U = reinterpret_cast<const uint32_t*>(blob + UP + (size_t) row * H);
            const __half* SGp = reinterpret_cast<const __half*>(blob + SG) + (size_t) row * (H / 32);
            const __half* SUp = reinterpret_cast<const __half*>(blob + SU) + (size_t) row * (H / 32);
            float ag[E], au[E];
#pragma unroll
            for (int e = 0; e < E; ++e) { ag[e] = 0.0f; au[e] = 0.0f; }
            for (int j = lane; j < H / 4; j += 32) {
                const uint32_t wg = G[j], wu = U[j];
                const bool head = (lane & 7) == 0;
                float sg = 0.0f, su = 0.0f;
                if (head) { sg = __half2float(SGp[j >> 3]); su = __half2float(SUp[j >> 3]); }
#pragma unroll
                for (int e = 0; e < E; ++e)
                    if (e < c) {
                        const uint32_t u = xs[e][j];
                        int tg = dot4(wg, u), tu = dot4(wu, u);
                        tg += __shfl_down_sync(0xffffffffu, tg, 4); tu += __shfl_down_sync(0xffffffffu, tu, 4);
                        tg += __shfl_down_sync(0xffffffffu, tg, 2); tu += __shfl_down_sync(0xffffffffu, tu, 2);
                        tg += __shfl_down_sync(0xffffffffu, tg, 1); tu += __shfl_down_sync(0xffffffffu, tu, 1);
                        if (head) { const float d = xd[e][j >> 3]; ag[e] = fmaf((float) tg, sg * d, ag[e]); au[e] = fmaf((float) tu, su * d, au[e]); }
                    }
            }
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (e < c) {
                    const float a = wsum(ag[e]), b = wsum(au[e]);
                    if (lane == 0) hb[e][warp * 4 + rr] = a / (1.0f + expf(-a)) * b;
                }
        }
        GU_QUANT
    }
}

// ---- second round of gate/up variants (v1 won the first round: 44 GB/s; blk and wsumi were slower).
// gu2<TPB, IL, PAIR>: v1's mapping (lane j = word j, contiguous warp loads, FMA per word) with
//   - the entry count specialised (1, 2 or 4 accumulator sets, no per-entry test in the inner loop),
//   - TPB threads a block (a block is still 32 rows = one q8_1 block of h),
//   - IL: gate and up interleaved word by word (one 8-byte load + one 4-byte scale load a trip instead of 2 + 2),
//   - PAIR: a warp runs two rows at once (m10dis: paired chains gave more ILP on GM107).
template <int EC, bool IL, int PAIR>
__device__ __forceinline__ void gu2_rows(const uint8_t* blob, const uint8_t* il, int row0, int nrows, int lane, int slot0, int c,
                                         const uint32_t (*xs)[H / 4], const float (*xd)[H / 32], float (*hb)[32]) {
    for (int rr = 0; rr < nrows; rr += PAIR) {
        float ag[PAIR][EC], au[PAIR][EC];
#pragma unroll
        for (int p = 0; p < PAIR; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) { ag[p][e] = 0.0f; au[p][e] = 0.0f; }
        for (int j = lane; j < H / 4; j += 32) {
#pragma unroll
            for (int p = 0; p < PAIR; ++p) {
                const int row = row0 + rr + p;
                uint32_t wg, wu;
                float sg, su;
                if (IL) {
                    const uint2 w = reinterpret_cast<const uint2*>(il + (size_t) row * (H * 2))[j];
                    const uint32_t sc = reinterpret_cast<const uint32_t*>(il + (size_t) FF * H * 2 + (size_t) row * (H / 32) * 4)[j >> 3];
                    wg = w.x; wu = w.y;
                    __half hg, hu;
                    const uint16_t lo = (uint16_t) sc, hi = (uint16_t) (sc >> 16);
                    memcpy(&hg, &lo, 2); memcpy(&hu, &hi, 2);
                    sg = __half2float(hg); su = __half2float(hu);
                } else {
                    wg = reinterpret_cast<const uint32_t*>(blob + (size_t) row * H)[j];
                    wu = reinterpret_cast<const uint32_t*>(blob + UP + (size_t) row * H)[j];
                    sg = __half2float((reinterpret_cast<const __half*>(blob + SG) + (size_t) row * (H / 32))[j >> 3]);
                    su = __half2float((reinterpret_cast<const __half*>(blob + SU) + (size_t) row * (H / 32))[j >> 3]);
                }
#pragma unroll
                for (int e = 0; e < EC; ++e) {
                    const uint32_t u = xs[e][j];
                    const float d = xd[e][j >> 3];
                    ag[p][e] = fmaf((float) dot4(wg, u), sg * d, ag[p][e]);
                    au[p][e] = fmaf((float) dot4(wu, u), su * d, au[p][e]);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < PAIR; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) {
                const float a = wsum(ag[p][e]), b = wsum(au[p][e]);
                if (lane == 0 && e < c) hb[e][slot0 + rr + p] = a / (1.0f + expf(-a)) * b;
            }
    }
}
template <int TPB, bool IL, int PAIR>
__global__ void __launch_bounds__(TPB) gu2(GU_ARGS, const unsigned long long* __restrict__ grp_ptr_il) {
    GU_HEAD
    const uint8_t* il = reinterpret_cast<const uint8_t*>(grp_ptr_il[g]);
    constexpr int RPW = 32 / (TPB / 32);
    for (int base = 0; base < cnt; base += E) {
        GU_STAGE
        const int row0 = blockIdx.x * 32 + warp * RPW;
        if (c == 1) gu2_rows<1, IL, PAIR>(blob, il, row0, RPW, lane, warp * RPW, c, xs, xd, hb);
        else if (c == 2) gu2_rows<2, IL, PAIR>(blob, il, row0, RPW, lane, warp * RPW, c, xs, xd, hb);
        else gu2_rows<4, IL, PAIR>(blob, il, row0, RPW, lane, warp * RPW, c, xs, xd, hb);
        GU_QUANT
    }
}

#define DN_ARGS const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups, \
                const int32_t* __restrict__ ent_dst, const uint8_t* __restrict__ hq, float* __restrict__ out
#define DN_HEAD \
    const int g = blockIdx.y; \
    if (g >= *n_groups) return; \
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0; \
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]); \
    __shared__ uint32_t hs[E][FF / 4]; \
    __shared__ float hd[E][FF / 32];
#define DN_STAGE \
        const int c = min(E, cnt - base); \
        for (int i = threadIdx.x; i < c * (FF / 4); i += blockDim.x) { \
            const int e = i / (FF / 4), w = i % (FF / 4); \
            const uint8_t* blk = hq + ((size_t) (e0 + base + e) * (FF / 32) + (w >> 3)) * 36; \
            hs[e][w] = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4); \
        } \
        if (threadIdx.x < c * (FF / 32)) { \
            const int e = threadIdx.x / (FF / 32), b = threadIdx.x % (FF / 32); \
            hd[e][b] = __half2float(*reinterpret_cast<const __half*>(hq + ((size_t) (e0 + base + e) * (FF / 32) + b) * 36)); \
        } \
        __syncthreads();

// v1 = the engine's down kernel: warp per output row (8 rows a warp, 64 a block), lane j = word j (4 trips), FMA per word
__global__ void __launch_bounds__(256) down_v1(DN_ARGS) {
    DN_HEAD
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < cnt; base += E) {
        DN_STAGE
        for (int rr = 0; rr < 8; ++rr) {
            const int row = blockIdx.x * 64 + warp * 8 + rr;
            const uint32_t* D = reinterpret_cast<const uint32_t*>(blob + DOWN + (size_t) row * FF);
            const __half* SDp = reinterpret_cast<const __half*>(blob + SD) + (size_t) row * (FF / 32);
            float acc[E];
#pragma unroll
            for (int e = 0; e < E; ++e) acc[e] = 0.0f;
            for (int j = lane; j < FF / 4; j += 32) {
                const uint32_t wd = D[j];
                const float sd = __half2float(SDp[j >> 3]);
#pragma unroll
                for (int e = 0; e < E; ++e)
                    if (e < c) acc[e] = fmaf((float) dot4(wd, hs[e][j]), sd * hd[e][j >> 3], acc[e]);
            }
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (e < c) { const float a = wsum(acc[e]); if (lane == 0) out[(size_t) ent_dst[e0 + base + e] * H + row] = a; }
        }
        __syncthreads();
    }
}

// T = transposed (m10dis's down): one THREAD per output row, weights stored [input word][row] so a warp's loads are contiguous; no shuffles,
// integer sums per 32-block, one FMA per block.  grid (2048 / TPB, groups).  `dt` = the transposed down part of each group (separate buffer here).
template <int TPB>
__global__ void __launch_bounds__(TPB) down_T(const unsigned long long* __restrict__ grp_ptr_t, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ n_groups,
                                             const int32_t* __restrict__ ent_dst, const uint8_t* __restrict__ hq, float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint32_t* DT = reinterpret_cast<const uint32_t*>(grp_ptr_t[g]);                          // [128][2048]
    const __half* SDT = reinterpret_cast<const __half*>(grp_ptr_t[g] + (size_t) (FF / 4) * H * 4);   // [16][2048]
    __shared__ uint32_t hs[E][FF / 4];
    __shared__ float hd[E][FF / 32];
    const int row = blockIdx.x * TPB + threadIdx.x;
    for (int base = 0; base < cnt; base += E) {
        DN_STAGE
        float acc[E];
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = 0.0f;
        for (int b = 0; b < FF / 32; ++b) {
            int t[E];
#pragma unroll
            for (int e = 0; e < E; ++e) t[e] = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t w = DT[(size_t) (b * 8 + k) * H + row];
#pragma unroll
                for (int e = 0; e < E; ++e)
                    if (e < c) t[e] += dot4(w, hs[e][b * 8 + k]);
            }
            const float sd = __half2float(SDT[(size_t) b * H + row]);
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (e < c) acc[e] = fmaf((float) t[e], sd * hd[e][b], acc[e]);
        }
#pragma unroll
        for (int e = 0; e < E; ++e)
            if (e < c) out[(size_t) ent_dst[e0 + base + e] * H + row] = acc[e];
        __syncthreads();
    }
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 200;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("device: %s, cc %d.%d, %d SMs\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    constexpr int NEXP = 48, MAXG = 16, MAXENT = 48, NTOK = 8;
    // experts: random planar blobs (+ the transposed down copy), spread over a 160 MiB buffer so launches are not cache-warm
    const size_t ILB = (size_t) FF * H * 2 + (size_t) FF * (H / 32) * 4;   // interleaved gate/up words + interleaved scales
    std::vector<uint8_t> ilb((size_t) NEXP * ILB);
    std::vector<uint8_t> blob((size_t) NEXP * BLOB), dtb((size_t) NEXP * ((size_t) (FF / 4) * H * 4 + (size_t) (FF / 32) * H * 2));
    uint32_t seed = 7;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    const size_t DTB = (size_t) (FF / 4) * H * 4 + (size_t) (FF / 32) * H * 2;
    for (int x = 0; x < NEXP; ++x) {
        uint8_t* b = blob.data() + (size_t) x * BLOB;
        for (size_t i = 0; i < SG; ++i) b[i] = (uint8_t) (int8_t) ((int) (rnd() % 255) - 127);
        __half* s = reinterpret_cast<__half*>(b + SG);
        std::vector<float> sf((BLOB - SG) / 2);
        for (auto& v : sf) v = 0.0005f + (float) (rnd() % 1000) * 1e-6f;
        for (size_t i = 0; i < sf.size(); ++i) { const __half hv = __float2half(sf[i]); std::memcpy(&s[i], &hv, 2); }
        uint8_t* q = ilb.data() + (size_t) x * ILB;
        for (int r = 0; r < FF; ++r)
            for (int w = 0; w < H / 4; ++w) {
                std::memcpy(q + ((size_t) r * (H / 4) + w) * 8, b + (size_t) r * H + (size_t) w * 4, 4);
                std::memcpy(q + ((size_t) r * (H / 4) + w) * 8 + 4, b + UP + (size_t) r * H + (size_t) w * 4, 4);
            }
        for (int r = 0; r < FF; ++r)
            for (int bb = 0; bb < H / 32; ++bb) {
                std::memcpy(q + (size_t) FF * H * 2 + ((size_t) r * (H / 32) + bb) * 4, b + SG + ((size_t) r * (H / 32) + bb) * 2, 2);
                std::memcpy(q + (size_t) FF * H * 2 + ((size_t) r * (H / 32) + bb) * 4 + 2, b + SU + ((size_t) r * (H / 32) + bb) * 2, 2);
            }
        uint8_t* t = dtb.data() + (size_t) x * DTB;
        for (int r = 0; r < H; ++r)
            for (int w = 0; w < FF / 4; ++w) std::memcpy(t + ((size_t) w * H + r) * 4, b + DOWN + (size_t) r * FF + (size_t) w * 4, 4);
        for (int r = 0; r < H; ++r)
            for (int bb = 0; bb < FF / 32; ++bb) std::memcpy(t + (size_t) (FF / 4) * H * 4 + ((size_t) bb * H + r) * 2, b + SD + ((size_t) r * (FF / 32) + bb) * 2, 2);
    }
    std::vector<uint8_t> xq((size_t) NTOK * (H / 32) * 36);
    for (int t = 0; t < NTOK; ++t)
        for (int bk = 0; bk < H / 32; ++bk) {
            uint8_t* p = xq.data() + ((size_t) t * (H / 32) + bk) * 36;
            const __half d = __float2half(0.01f + (float) (rnd() % 100) * 1e-4f), z = __float2half(0.0f);
            std::memcpy(p, &d, 2); std::memcpy(p + 2, &z, 2);
            for (int i = 0; i < 32; ++i) p[4 + i] = (uint8_t) (int8_t) ((int) (rnd() % 255) - 127);
        }
    uint8_t *dBlob, *dDt, *dXq, *dHq, *dIl; float *dOut; unsigned long long *dPtr, *dPtrT, *dPtrI; int32_t *dStart, *dN, *dDst, *dTok;
    CK(cudaMalloc(&dBlob, blob.size())); CK(cudaMalloc(&dDt, dtb.size())); CK(cudaMalloc(&dXq, xq.size())); CK(cudaMalloc(&dHq, (size_t) MAXENT * (FF / 32) * 36));
    CK(cudaMalloc(&dOut, (size_t) MAXENT * H * 4)); CK(cudaMalloc(&dPtr, MAXG * 8)); CK(cudaMalloc(&dPtrT, MAXG * 8)); CK(cudaMalloc(&dPtrI, MAXG * 8));
    CK(cudaMalloc(&dIl, ilb.size())); CK(cudaMemcpy(dIl, ilb.data(), ilb.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dStart, (MAXG + 1) * 4)); CK(cudaMalloc(&dN, 4)); CK(cudaMalloc(&dDst, MAXENT * 4)); CK(cudaMalloc(&dTok, MAXENT * 4));
    CK(cudaMemcpy(dBlob, blob.data(), blob.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dDt, dtb.data(), dtb.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dXq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    struct Shape { int groups, entries; };
    const Shape shapes[] = {{1, 1}, {3, 5}, {5, 8}, {8, 12}, {16, 32}};
    for (const Shape sh : shapes) {
        // `rot` shifts which experts a repetition uses, so the weights of a launch were not just read
        auto setup = [&](int rot) {
            std::vector<unsigned long long> ptr(sh.groups), ptrT(sh.groups), ptrI(sh.groups);
            std::vector<int32_t> start(sh.groups + 1), dst(sh.entries), tok(sh.entries);
            for (int g = 0; g < sh.groups; ++g) {
                const int x = (rot * 5 + g * 7) % NEXP;
                ptr[g] = (unsigned long long) (dBlob + (size_t) x * BLOB);
                ptrT[g] = (unsigned long long) (dDt + (size_t) x * DTB);
                ptrI[g] = (unsigned long long) (dIl + (size_t) x * ILB);
                start[g] = (int) ((long long) g * sh.entries / sh.groups);
            }
            start[sh.groups] = sh.entries;
            for (int i = 0; i < sh.entries; ++i) { dst[i] = i; tok[i] = i % NTOK; }
            CK(cudaMemcpy(dPtr, ptr.data(), sh.groups * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dPtrT, ptrT.data(), sh.groups * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dPtrI, ptrI.data(), sh.groups * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dStart, start.data(), (sh.groups + 1) * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dN, &sh.groups, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dDst, dst.data(), sh.entries * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dTok, tok.data(), sh.entries * 4, cudaMemcpyHostToDevice));
        };
        const unsigned G = (unsigned) sh.groups;
        auto gu = [&](int v) {
            switch (v) {
                case 0: gu_v1<<<dim3(FF / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq); break;
                case 1: gu_blk<256><<<dim3(FF / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq); break;
                case 2: gu_blk<128><<<dim3(FF / 32, G), 128>>>(dPtr, dStart, dN, dTok, dXq, dHq); break;
                case 3: gu_blk<512><<<dim3(FF / 32, G), 512>>>(dPtr, dStart, dN, dTok, dXq, dHq); break;
                case 4: gu_wsumi<<<dim3(FF / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq); break;
                case 10: gu2<256, false, 1><<<dim3(FF / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
                case 11: gu2<128, false, 1><<<dim3(FF / 32, G), 128>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
                case 12: gu2<512, false, 1><<<dim3(FF / 32, G), 512>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
                case 13: gu2<256, true, 1><<<dim3(FF / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
                case 14: gu2<256, false, 2><<<dim3(FF / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
                case 15: gu2<256, true, 2><<<dim3(FF / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
                case 16: gu2<128, true, 1><<<dim3(FF / 32, G), 128>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
                case 17: gu2<128, true, 2><<<dim3(FF / 32, G), 128>>>(dPtr, dStart, dN, dTok, dXq, dHq, dPtrI); break;
            }
        };
        auto dn = [&](int v) {
            switch (v) {
                case 0: down_v1<<<dim3(H / 64, G), 256>>>(dPtr, dStart, dN, dDst, dHq, dOut); break;
                case 1: down_T<256><<<dim3(H / 256, G), 256>>>(dPtrT, dStart, dN, dDst, dHq, dOut); break;
                case 2: down_T<128><<<dim3(H / 128, G), 128>>>(dPtrT, dStart, dN, dDst, dHq, dOut); break;
                case 3: down_T<512><<<dim3(H / 512, G), 512>>>(dPtrT, dStart, dN, dDst, dHq, dOut); break;
            }
        };
        std::vector<float> ref((size_t) sh.entries * H), got((size_t) sh.entries * H);
        auto time = [&](const char* name, int gv, int dv, bool check) {
            float tot = 0;
            for (int r = -5; r < reps; ++r) {
                setup(r + 5);
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0));
                if (gv >= 0) gu(gv);
                if (dv >= 0) dn(dv);
                CK(cudaEventRecord(e1));
                CK(cudaEventSynchronize(e1));
                float ms = 0;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r >= 0) tot += ms;
            }
            double err = -1;
            if (check) {
                setup(0);
                gu(gv >= 0 ? gv : 0); dn(dv >= 0 ? dv : 0);
                CK(cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost));
                if (gv == 0 && dv == 0) ref = got;
                err = 0;
                for (size_t i = 0; i < got.size(); ++i) err = std::fmax(err, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + 1e-2));
            }
            const double mb = (gv >= 0 ? sh.groups * 2.0 : 0) + (dv >= 0 ? sh.groups * 1.0 : 0);
            std::printf("  %-22s %7.1f us  %5.1f GB/s", name, tot / reps * 1000.0, mb * 1.048576 / (tot / reps));
            if (err >= 0) std::printf("  max rel diff vs v1 %.1e", err);
            std::printf("\n");
        };
        std::printf("launch shape: %d experts, %d entries\n", sh.groups, sh.entries);
        time("gu_v1 + down_v1", 0, 0, true);
        time("gu_v1 alone", 0, -1, false);
        time("gu2 spec 256", 10, -1, false);
        time("gu2 spec 128", 11, -1, false);
        time("gu2 spec 512", 12, -1, false);
        time("gu2 spec 256 interleaved", 13, -1, false);
        time("gu2 spec 256 pair", 14, -1, false);
        time("gu2 spec 256 il+pair", 15, -1, false);
        time("gu2 spec 128 interleaved", 16, -1, false);
        time("gu2 spec 128 il+pair", 17, -1, false);
        time("down_v1 alone", -1, 0, false);
        time("down_T<256> alone", -1, 1, false);
        time("gu_v1 + down_T<256>", 0, 1, true);
        time("gu2 spec 256 + down_T", 10, 1, true);
        time("gu2 il 256 + down_T", 13, 1, true);
        time("gu2 il+pair 256 + down_T", 15, 1, true);
        time("gu2 il 128 + down_T", 16, 1, true);
    }
    return 0;
}
