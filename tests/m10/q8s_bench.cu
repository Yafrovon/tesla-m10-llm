// q8s_bench.cu - the helper kernels of the engine (q8p_engine_kernels.inc, copied verbatim from patches 0006-0011) and variants for
// SLICED launches, on one GM107.   Build: nvcc -O3 -std=c++17 -arch=sm_50 -o q8s_bench q8s_bench.cu     Run: CUDA_VISIBLE_DEVICES=<m10> ./q8s_bench [reps]
//
// s3-07 timer: a sliced launch (STRATA_REMOTE_Q8S=4) is ~15.8 quarter-experts / 25.7 entries per die and took 0.345 ms (36 GB/s), where whole
// experts ran at ~42 GB/s: many small blocks (4 gate/up + 8 down blocks per group).  Variants:
//   gu_mg / down_mg   the engine kernels with a group loop inside the block: grid.y = Y block rows share the groups (Y = groups is the engine form)
//   gu_one            one block per group does all its rows (stages the activations once instead of once per 32 rows)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)
#include "q8p_engine_kernels.inc"

template <int FFS>
__global__ void __launch_bounds__(256) gu_mg(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                    const uint8_t* __restrict__ xq, uint8_t* __restrict__ hq) {
    constexpr int ffs = FFS;
    for (int g = blockIdx.y; g < *n_groups; g += gridDim.y) {
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    __shared__ uint32_t xs[Q8P_E][Q8P_H / 4];
    __shared__ float xd[Q8P_E][Q8P_H / 32];
    __shared__ float hb[Q8P_E][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < cnt; base += Q8P_E) {
        const int c = min(Q8P_E, cnt - base);
        for (int i = threadIdx.x; i < Q8P_E * (Q8P_H / 4); i += 256) {
            const int e = i / (Q8P_H / 4), w = i % (Q8P_H / 4);
            uint32_t v = 0;   // (entries past c are zero: the 4-entry form reads them)
            if (e < c) {
                const uint8_t* blk = xq + ((size_t) ent_tok[e0 + base + e] * (Q8P_H / 32) + (w >> 3)) * 36;
                v = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
            }
            xs[e][w] = v;
        }
        for (int i = threadIdx.x; i < Q8P_E * (Q8P_H / 32); i += 256) {
            const int e = i / (Q8P_H / 32), b = i % (Q8P_H / 32);
            xd[e][b] = e < c ? __half2float(*reinterpret_cast<const __half*>(xq + ((size_t) ent_tok[e0 + base + e] * (Q8P_H / 32) + b) * 36)) : 0.0f;
        }
        __syncthreads();
        const int row0 = blockIdx.x * 32 + warp * 4;
        if (c == 1) q8p_gu_rows<1, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else if (c == 2) q8p_gu_rows<2, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else q8p_gu_rows<4, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        __syncthreads();
        if (warp < c) {   // warp e quantizes entry e's 32 intermediates of this block: ggml quantize_row_q8_1
            const float v = hb[warp][lane];
            const float amax = q8p_wmax(fabsf(v));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int q = (int) roundf(v * id);
            float sum = q8p_wsum((float) q);
            uint8_t* blk = hq + ((size_t) (e0 + base + warp) * (ffs / 32) + blockIdx.x) * 36;
            blk[4 + lane] = (uint8_t) (int8_t) q;
            if (lane == 0) {
                reinterpret_cast<__half*>(blk)[0] = __float2half(d);
                reinterpret_cast<__half*>(blk)[1] = __float2half(d * sum);
            }
        }
        __syncthreads();
    }
}
}

template <int FFS>
__global__ void __launch_bounds__(256) gu_one(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                    const uint8_t* __restrict__ xq, uint8_t* __restrict__ hq) {
    constexpr int ffs = FFS;
    for (int g = blockIdx.y; g < *n_groups; g += gridDim.y) {
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    __shared__ uint32_t xs[Q8P_E][Q8P_H / 4];
    __shared__ float xd[Q8P_E][Q8P_H / 32];
    __shared__ float hb[Q8P_E][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < cnt; base += Q8P_E) {
        const int c = min(Q8P_E, cnt - base);
        for (int i = threadIdx.x; i < Q8P_E * (Q8P_H / 4); i += 256) {
            const int e = i / (Q8P_H / 4), w = i % (Q8P_H / 4);
            uint32_t v = 0;   // (entries past c are zero: the 4-entry form reads them)
            if (e < c) {
                const uint8_t* blk = xq + ((size_t) ent_tok[e0 + base + e] * (Q8P_H / 32) + (w >> 3)) * 36;
                v = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
            }
            xs[e][w] = v;
        }
        for (int i = threadIdx.x; i < Q8P_E * (Q8P_H / 32); i += 256) {
            const int e = i / (Q8P_H / 32), b = i % (Q8P_H / 32);
            xd[e][b] = e < c ? __half2float(*reinterpret_cast<const __half*>(xq + ((size_t) ent_tok[e0 + base + e] * (Q8P_H / 32) + b) * 36)) : 0.0f;
        }
        __syncthreads();
        for (int pass = 0; pass < FFS / 32; ++pass) {
        const int row0 = pass * 32 + warp * 4;
        if (c == 1) q8p_gu_rows<1, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else if (c == 2) q8p_gu_rows<2, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        else q8p_gu_rows<4, FFS>(blob, row0, lane, warp * 4, c, xs, xd, hb);
        __syncthreads();
        if (warp < c) {   // warp e quantizes entry e's 32 intermediates of this block: ggml quantize_row_q8_1
            const float v = hb[warp][lane];
            const float amax = q8p_wmax(fabsf(v));
            const float d = amax / 127.0f;
            const float id = d != 0.0f ? 1.0f / d : 0.0f;
            const int q = (int) roundf(v * id);
            float sum = q8p_wsum((float) q);
            uint8_t* blk = hq + ((size_t) (e0 + base + warp) * (ffs / 32) + pass) * 36;
            blk[4 + lane] = (uint8_t) (int8_t) q;
            if (lane == 0) {
                reinterpret_cast<__half*>(blk)[0] = __float2half(d);
                reinterpret_cast<__half*>(blk)[1] = __float2half(d * sum);
            }
        }
        __syncthreads();
        }
    }
}
}

template <int FFS>
__global__ void __launch_bounds__(256) down_mg(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                      const uint8_t* __restrict__ hq, float* __restrict__ out) {
    constexpr int ffs = FFS;
    for (int g = blockIdx.y; g < *n_groups; g += gridDim.y) {
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const uint32_t* DT = reinterpret_cast<const uint32_t*>(blob + Q8P_DOWN);   // [128][2048]
    const __half* SDT = reinterpret_cast<const __half*>(blob + Q8P_SD);        // [16][2048]
    __shared__ uint32_t hs[Q8P_E][Q8P_FF / 4];
    __shared__ float hd[Q8P_E][Q8P_FF / 32];
    const int row = blockIdx.x * 256 + threadIdx.x;
    for (int base = 0; base < cnt; base += Q8P_E) {
        const int c = min(Q8P_E, cnt - base);
        for (int i = threadIdx.x; i < c * (ffs / 4); i += 256) {
            const int e = i / (ffs / 4), w = i % (ffs / 4);
            const uint8_t* blk = hq + ((size_t) (e0 + base + e) * (ffs / 32) + (w >> 3)) * 36;
            hs[e][w] = *reinterpret_cast<const uint32_t*>(blk + 4 + (w & 7) * 4);
        }
        if (threadIdx.x < c * (ffs / 32)) {
            const int e = threadIdx.x / (ffs / 32), b = threadIdx.x % (ffs / 32);
            hd[e][b] = __half2float(*reinterpret_cast<const __half*>(hq + ((size_t) (e0 + base + e) * (ffs / 32) + b) * 36));
        }
        __syncthreads();
        float acc[Q8P_E];
#pragma unroll
        for (int e = 0; e < Q8P_E; ++e) acc[e] = 0.0f;
        for (int b = 0; b < ffs / 32; ++b) {
            int t[Q8P_E];
#pragma unroll
            for (int e = 0; e < Q8P_E; ++e) t[e] = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t w = DT[(size_t) (b * 8 + k) * Q8P_H + row];
#pragma unroll
                for (int e = 0; e < Q8P_E; ++e)
                    if (e < c) t[e] += q8p_dot4(w, hs[e][b * 8 + k]);
            }
            const float sd = __half2float(SDT[(size_t) b * Q8P_H + row]);
#pragma unroll
            for (int e = 0; e < Q8P_E; ++e)
                if (e < c) acc[e] = fmaf((float) t[e], sd * hd[e][b], acc[e]);
        }
#pragma unroll
        for (int e = 0; e < Q8P_E; ++e)
            if (e < c) out[(size_t) ent_dst[e0 + base + e] * Q8P_H + row] = acc[e];
        __syncthreads();
    }
}
}

template <int FFS>
static void run(int reps) {
    constexpr int NEXP = 96, MAXG = 32, MAXENT = 64, NTOK = 8;
    constexpr int ffs = FFS;
    const size_t SLOT = Q8P_SD + (size_t) (ffs / 32) * Q8P_H * 2;
    std::vector<uint8_t> blob((size_t) NEXP * SLOT);
    uint32_t seed = 7;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    for (int x = 0; x < NEXP; ++x) {
        uint8_t* b = blob.data() + (size_t) x * SLOT;
        for (size_t i = 0; i < Q8P_SG; ++i) b[i] = (uint8_t) (int8_t) ((int) (rnd() % 255) - 127);
        for (size_t i = Q8P_SG; i < SLOT; i += 2) { const __half hv = __float2half(0.0005f + (float) (rnd() % 1000) * 1e-6f); std::memcpy(b + i, &hv, 2); }
    }
    std::vector<uint8_t> xq((size_t) NTOK * (Q8P_H / 32) * 36);
    for (int t = 0; t < NTOK; ++t)
        for (int bk = 0; bk < Q8P_H / 32; ++bk) {
            uint8_t* p = xq.data() + ((size_t) t * (Q8P_H / 32) + bk) * 36;
            const __half d = __float2half(0.01f + (float) (rnd() % 100) * 1e-4f), z = __float2half(0.0f);
            std::memcpy(p, &d, 2); std::memcpy(p + 2, &z, 2);
            for (int i = 0; i < 32; ++i) p[4 + i] = (uint8_t) (int8_t) ((int) (rnd() % 255) - 127);
        }
    uint8_t *dBlob, *dXq, *dHq; float* dOut; unsigned long long* dPtr; int32_t *dStart, *dN, *dDst, *dTok;
    CK(cudaMalloc(&dBlob, blob.size())); CK(cudaMalloc(&dXq, xq.size())); CK(cudaMalloc(&dHq, (size_t) MAXENT * (Q8P_FF / 32) * 36));
    CK(cudaMalloc(&dOut, (size_t) MAXENT * Q8P_H * 4)); CK(cudaMalloc(&dPtr, MAXG * 8));
    CK(cudaMalloc(&dStart, (MAXG + 1) * 4)); CK(cudaMalloc(&dN, 4)); CK(cudaMalloc(&dDst, MAXENT * 4)); CK(cudaMalloc(&dTok, MAXENT * 4));
    CK(cudaMemcpy(dBlob, blob.data(), blob.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dXq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    struct Shape { int groups, entries; };
    const Shape whole[] = {{3, 5}, {5, 8}}, sliced[] = {{8, 12}, {13, 21}, {16, 26}, {24, 40}};
    const Shape* shapes = FFS == 512 ? whole : sliced;
    const int nshapes = FFS == 512 ? 2 : 4;
    for (int si = 0; si < nshapes; ++si) {
        const Shape sh = shapes[si];
        auto setup = [&](int rot) {
            std::vector<unsigned long long> ptr(sh.groups);
            std::vector<int32_t> start(sh.groups + 1), dst(sh.entries), tok(sh.entries);
            for (int g = 0; g < sh.groups; ++g) {
                ptr[g] = (unsigned long long) (dBlob + (size_t) ((rot * 5 + g * 7) % NEXP) * SLOT);
                start[g] = (int) ((long long) g * sh.entries / sh.groups);
            }
            start[sh.groups] = sh.entries;
            for (int i = 0; i < sh.entries; ++i) { dst[i] = i; tok[i] = i % NTOK; }
            CK(cudaMemcpy(dPtr, ptr.data(), sh.groups * 8, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dStart, start.data(), (sh.groups + 1) * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dN, &sh.groups, 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dDst, dst.data(), sh.entries * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dTok, tok.data(), sh.entries * 4, cudaMemcpyHostToDevice));
        };
        const unsigned G = (unsigned) sh.groups;
        // gate/up variants: 0 = engine; 1..4 = gu_mg with Y = 8, 4, 2, 1 rows of blocks; 5 = gu_one (a block per group); 6..8 = gu_one with Y = 8, 4, 2
        auto gu = [&](int v) {
            const unsigned ys[] = {G, 8, 4, 2, 1};
            if (v == 0) q8p_gu_kernel<FFS><<<dim3(FFS / 32, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq);
            else if (v <= 4) gu_mg<FFS><<<dim3(FFS / 32, ys[v] < G ? ys[v] : G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq);
            else if (v == 5) gu_one<FFS><<<dim3(1, G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq);
            else gu_one<FFS><<<dim3(1, ys[v - 5] < G ? ys[v - 5] : G), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq);
        };
        // down variants: 0 = engine; 1..4 = down_mg with Y = 8, 4, 2, 1
        auto dn = [&](int v) {
            const unsigned ys[] = {G, 8, 4, 2, 1};
            if (v == 0) q8p_down_kernel<FFS><<<dim3(Q8P_H / 256, G), 256>>>(dPtr, dStart, dN, dDst, dHq, dOut);
            else down_mg<FFS><<<dim3(Q8P_H / 256, ys[v] < G ? ys[v] : G), 256>>>(dPtr, dStart, dN, dDst, dHq, dOut);
        };
        std::vector<float> ref((size_t) sh.entries * Q8P_H), got((size_t) sh.entries * Q8P_H);
        auto time = [&](const char* name, int gv, int dv) {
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
            setup(0);
            gu(gv >= 0 ? gv : 0); dn(dv >= 0 ? dv : 0);
            CK(cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost));
            if (gv == 0 && dv == 0) ref = got;
            double err = 0;
            for (size_t i = 0; i < got.size(); ++i) err = std::fmax(err, std::fabs(got[i] - ref[i]) / (std::fabs(ref[i]) + 1e-2));
            const double mb = ((gv >= 0 ? 2.0 : 0) + (dv >= 0 ? 1.0 : 0)) * sh.groups * FFS * Q8P_H / 1048576.0;
            std::printf("  %-26s %7.1f us  %5.1f GB/s  max rel diff vs engine %.1e\n", name, tot / reps * 1000.0, mb * 1.048576 / (tot / reps), err);
        };
        std::printf("FFS %d, launch shape: %d groups, %d entries (%.1f MB of weights)\n", FFS, sh.groups, sh.entries, 3.0 * sh.groups * FFS * Q8P_H / 1e6);
        time("engine gu + engine down", 0, 0);
        time("engine gu alone", 0, -1);
        time("gu_mg Y=8", 1, -1); time("gu_mg Y=4", 2, -1); time("gu_mg Y=2", 3, -1);
        time("gu_one (block per group)", 5, -1); time("gu_one Y=8", 6, -1); time("gu_one Y=4", 7, -1);
        time("engine down alone", -1, 0);
        time("down_mg Y=8", -1, 1); time("down_mg Y=4", -1, 2); time("down_mg Y=2", -1, 3); time("down_mg Y=1", -1, 4);
        time("gu_one + down_mg Y=4", 5, 2); time("gu_one + down_mg Y=2", 5, 3); time("gu_mg Y=4 + down_mg Y=4", 2, 2); time("gu_one Y=8 + down_mg Y=2", 6, 3);
    }
    cudaFree(dBlob); cudaFree(dXq); cudaFree(dHq); cudaFree(dOut); cudaFree(dPtr); cudaFree(dStart); cudaFree(dN); cudaFree(dDst); cudaFree(dTok);
}

int main(int argc, char** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 100;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("device: %s, cc %d.%d, %d SMs\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
    run<128>(reps);
    run<512>(reps);
    return 0;
}
