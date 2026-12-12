constexpr int Q8P_H = 2048, Q8P_FF = 512, Q8P_E = 4;   // Q8P_E: entries (tokens routed to one expert) per pass over its weights
// (patch 0010) a slot holds `ffs` of the 512 intermediate rows: 512 = the whole expert, 128 = a quarter (STRATA_REMOTE_Q8S=4: every expert is
// sliced over four helper GPUs, each computes its quarter of gate/up and the down contribution of those 128 intermediates, the host adds the four
// partial outputs: m10dis's "slice, do not place" - every die gets the same work for every layer, so no die is the one the layer waits for).
// Offsets inside a slot, as functions of ffs (512 gives the patch 0006 layout: 1 MiB, 2 MiB, 3 MiB, +64 KiB, +64 KiB):
#define Q8P_UP ((size_t) ffs * Q8P_H)
#define Q8P_DOWN ((size_t) ffs * Q8P_H * 2)
#define Q8P_SG ((size_t) ffs * Q8P_H * 3)
#define Q8P_SU (Q8P_SG + (size_t) ffs * (Q8P_H / 32) * 2)
#define Q8P_SD (Q8P_SU + (size_t) ffs * (Q8P_H / 32) * 2)

__device__ __forceinline__ float q8p_wsum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}
__device__ __forceinline__ float q8p_wmax(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}
__device__ __forceinline__ int q8p_dot4(uint32_t v, uint32_t u) {
    int t = (int) (int8_t) (v) * (int) (int8_t) (u);
    t += (int) (int8_t) (v >> 8) * (int) (int8_t) (u >> 8);
    t += (int) (int8_t) (v >> 16) * (int) (int8_t) (u >> 16);
    t += ((int32_t) v >> 24) * ((int32_t) u >> 24);
    return t;
}

// gate + up + SwiGLU + q8_1 of the intermediates (patch 0008: the second form of this kernel).  grid (16, groups), 256 threads: a block is 32
// intermediate rows of one expert (= one 32-value q8_1 block of h); a warp does 4 of them, TWO AT A TIME (four independent load chains), and the
// inner loop is compiled for 1, 2 or 4 entries so it carries no per-entry test.  q8p_bench on one GM107 (3 experts, 5 entries): 119.7 us against
// 142.2 us for the first form (one row at a time, a test per entry).
// (patch 0011) FFS, the slot's intermediate rows, is a template parameter: as a run-time argument (patch 0010) every row address cost a multiply
// and the whole-expert path lost ~8% (s3-07: 101.2 -> 93.6 tok/s).
template <int EC, int FFS>
__device__ __forceinline__ void q8p_gu_rows(const uint8_t* blob, int row0, int lane, int slot0, int c, const uint32_t (*xs)[Q8P_H / 4],
                                            const float (*xd)[Q8P_H / 32], float (*hb)[32]) {
    constexpr int ffs = FFS;
    for (int rr = 0; rr < 4; rr += 2) {
        float ag[2][EC], au[2][EC];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) { ag[p][e] = 0.0f; au[p][e] = 0.0f; }
        for (int j = lane; j < Q8P_H / 4; j += 32) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int row = row0 + rr + p;
                const uint32_t wg = reinterpret_cast<const uint32_t*>(blob + (size_t) row * Q8P_H)[j];
                const uint32_t wu = reinterpret_cast<const uint32_t*>(blob + Q8P_UP + (size_t) row * Q8P_H)[j];
                const float sg = __half2float((reinterpret_cast<const __half*>(blob + Q8P_SG) + (size_t) row * (Q8P_H / 32))[j >> 3]);
                const float su = __half2float((reinterpret_cast<const __half*>(blob + Q8P_SU) + (size_t) row * (Q8P_H / 32))[j >> 3]);
#pragma unroll
                for (int e = 0; e < EC; ++e) {
                    const uint32_t u = xs[e][j];
                    const float d = xd[e][j >> 3];
                    ag[p][e] = fmaf((float) q8p_dot4(wg, u), sg * d, ag[p][e]);
                    au[p][e] = fmaf((float) q8p_dot4(wu, u), su * d, au[p][e]);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) {
                const float a = q8p_wsum(ag[p][e]), b = q8p_wsum(au[p][e]);
                if (lane == 0 && e < c) hb[e][slot0 + rr + p] = a / (1.0f + expf(-a)) * b;
            }
    }
}

template <int FFS>
__global__ void __launch_bounds__(256) q8p_gu_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                    const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_tok,
                                                    const uint8_t* __restrict__ xq, uint8_t* __restrict__ hq) {
    constexpr int ffs = FFS;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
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

// down, TRANSPOSED (patch 0007; m10dis's down layout): one thread per output row; the slot stores the down weights as [input word][row]
// (a word = 4 consecutive inputs of one output row) and the scales as [input block][row], so a warp's loads are contiguous and no shuffle is
// needed; the int8 products of a 32-input block are summed as an integer, one FMA per block.  grid (8, groups), 256 threads.
// q8p_bench on one GM107 (3 experts, 5 entries): 74.5 us against 127.5 us for the warp-per-row kernel it replaces.
template <int FFS>
__global__ void __launch_bounds__(256) q8p_down_kernel(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start,
                                                      const int32_t* __restrict__ n_groups, const int32_t* __restrict__ ent_dst,
                                                      const uint8_t* __restrict__ hq, float* __restrict__ out) {
    constexpr int ffs = FFS;
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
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
