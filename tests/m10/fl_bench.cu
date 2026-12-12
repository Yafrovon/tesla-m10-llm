// fl_bench: would a GM107 run experts faster from FLOAT weights (fp16 or fp32 on the die) than from the integer planar forms?
// (User question, 2026-12-10: at lower quants the dies have spare room - use the card's native format.)
//   nvcc -O3 -std=c++17 -arch=sm_50 fl_bench.cu -o fl_bench && CUDA_VISIBLE_DEVICES=1 ./fl_bench
// Same kernel shape as the integer kernels (kq_engine_kernels.inc): gate/up a warp per row, two rows at a time, up to 4 entries a pass,
// activations staged in shared memory; down transposed, a thread per output row.  No quantization anywhere: x and h are float32.
// Timed for whole experts (ffs 512) and quarter slices (ffs 128), 3 experts / 5 entries (decode) and 8 experts / 12 entries (busy step);
// compare with kq_bench.out (kq 4, kq 60) and q8p_bench.out on the same die.  Output checked against a double-precision host reference.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

constexpr int H = 2048, FF = 512, E = 4;

template <typename T> __device__ __forceinline__ float ld(const T* p, size_t i);
template <> __device__ __forceinline__ float ld<float>(const float* p, size_t i) { return p[i]; }
template <> __device__ __forceinline__ float ld<__half>(const __half* p, size_t i) { return __half2float(p[i]); }

__device__ __forceinline__ float wsum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

// slot: gate T[ffs][2048] | up T[ffs][2048] | down transposed T[ffs][2048] (input i, output row r at [i][r])
template <typename T, int EC, int FFS>
__device__ __forceinline__ void gu_rows(const T* blob, int row0, int lane, int slot0, int c, const float (*xs)[H], float (*hb)[32]) {
    for (int rr = 0; rr < 4; rr += 2) {
        float ag[2][EC], au[2][EC];
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) { ag[p][e] = 0.0f; au[p][e] = 0.0f; }
        for (int j = lane; j < H; j += 32) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const size_t row = (size_t) (row0 + rr + p);
                const float wg = ld<T>(blob, row * H + j), wu = ld<T>(blob, (size_t) FFS * H + row * H + j);
#pragma unroll
                for (int e = 0; e < EC; ++e) {
                    const float x = xs[e][j];
                    ag[p][e] = fmaf(wg, x, ag[p][e]);
                    au[p][e] = fmaf(wu, x, au[p][e]);
                }
            }
        }
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int e = 0; e < EC; ++e) {
                const float a = wsum(ag[p][e]), b = wsum(au[p][e]);
                if (lane == 0 && e < c) hb[e][slot0 + rr + p] = a / (1.0f + expf(-a)) * b;
            }
    }
}

template <typename T, int FFS>
__global__ void __launch_bounds__(256) gu_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_tok,
                                                const float* x, float* h) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const T* blob = reinterpret_cast<const T*>(grp_ptr[g]);
    __shared__ float xs[E][H];
    __shared__ float hb[E][32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int base = 0; base < cnt; base += E) {
        const int c = min(E, cnt - base);
        for (int i = threadIdx.x; i < E * H; i += 256) {
            const int e = i / H, w = i % H;
            xs[e][w] = e < c ? x[(size_t) ent_tok[e0 + base + e] * H + w] : 0.0f;
        }
        __syncthreads();
        const int row0 = blockIdx.x * 32 + warp * 4;
        if (c == 1) gu_rows<T, 1, FFS>(blob, row0, lane, warp * 4, c, xs, hb);
        else if (c == 2) gu_rows<T, 2, FFS>(blob, row0, lane, warp * 4, c, xs, hb);
        else gu_rows<T, 4, FFS>(blob, row0, lane, warp * 4, c, xs, hb);
        __syncthreads();
        if (warp < c) h[(size_t) (e0 + base + warp) * FFS + blockIdx.x * 32 + lane] = hb[warp][lane];
        __syncthreads();
    }
}

template <typename T, int FFS>
__global__ void __launch_bounds__(256) down_kernel(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups, const int32_t* ent_dst,
                                                  const float* h, float* out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    const T* DT = reinterpret_cast<const T*>(grp_ptr[g]) + (size_t) 2 * FFS * H;
    __shared__ float hs[E][FF];
    const int row = blockIdx.x * 256 + threadIdx.x;
    for (int base = 0; base < cnt; base += E) {
        const int c = min(E, cnt - base);
        for (int i = threadIdx.x; i < c * FFS; i += 256) hs[i / FFS][i % FFS] = h[(size_t) (e0 + base + i / FFS) * FFS + i % FFS];
        __syncthreads();
        float acc[E];
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = 0.0f;
        for (int i = 0; i < FFS; ++i) {
            const float w = ld<T>(DT, (size_t) i * H + row);
#pragma unroll
            for (int e = 0; e < E; ++e)
                if (e < c) acc[e] = fmaf(w, hs[e][i], acc[e]);
        }
#pragma unroll
        for (int e = 0; e < E; ++e)
            if (e < c) out[(size_t) ent_dst[e0 + base + e] * H + row] = acc[e];
        __syncthreads();
    }
}

template <typename T, int FFS>
void launch(const unsigned long long* p, const int32_t* st, const int32_t* n, const int32_t* dst, const int32_t* tok, int groups, const float* x, float* h, float* out) {
    gu_kernel<T, FFS><<<dim3(FFS / 32, groups), 256>>>(p, st, n, tok, x, h);
    down_kernel<T, FFS><<<dim3(H / 256, groups), 256>>>(p, st, n, dst, h, out);
}

static uint16_t f2h(float f) {
    uint32_t x; std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000; int e = (int) ((x >> 23) & 255) - 127 + 15; uint32_t m = (x >> 13) & 1023;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00);
    return (uint16_t) (sign | (e << 10) | m);
}
static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m | 1024), (int) e - 25);
    return s ? -v : v;
}

template <typename T, int FFS> double run(const char* name, int groups, int entries, const std::vector<std::vector<float>>& W, const std::vector<float>& x, int ntok, bool check) {
    const size_t slot = (size_t) 3 * FFS * H;   // elements (slice 0 of 512 / FFS)
    T* d_slots; cudaMalloc(&d_slots, slot * sizeof(T) * groups);
    std::vector<T> buf(slot);
    std::vector<unsigned long long> ptr(groups);
    for (int g = 0; g < groups; ++g) {
        // W[g]: gate [512][2048], up [512][2048], down [2048][512] (row-major); slice 0 = intermediate rows [0, FFS)
        for (int r = 0; r < FFS; ++r)
            for (int j = 0; j < H; ++j) {
                const float a = W[g][(size_t) r * H + j], b = W[g][(size_t) FF * H + (size_t) r * H + j], d = W[g][(size_t) 2 * FF * H + (size_t) j * FF + r];
                if (sizeof(T) == 4) { std::memcpy(&buf[(size_t) r * H + j], &a, 4); std::memcpy(&buf[(size_t) FFS * H + (size_t) r * H + j], &b, 4); std::memcpy(&buf[(size_t) 2 * FFS * H + (size_t) r * H + j], &d, 4); }
                else { const uint16_t ha = f2h(a), hb = f2h(b), hd = f2h(d); std::memcpy(&buf[(size_t) r * H + j], &ha, 2); std::memcpy(&buf[(size_t) FFS * H + (size_t) r * H + j], &hb, 2); std::memcpy(&buf[(size_t) 2 * FFS * H + (size_t) r * H + j], &hd, 2); }
            }
        cudaMemcpy(d_slots + slot * g, buf.data(), slot * sizeof(T), cudaMemcpyHostToDevice);
        ptr[g] = (unsigned long long) (d_slots + slot * g);
    }
    std::vector<int32_t> start(groups + 1), tok(entries), dst(entries);
    for (int g = 0; g <= groups; ++g) start[g] = (int) ((long long) g * entries / groups);
    for (int e = 0; e < entries; ++e) { tok[e] = e % ntok; dst[e] = e; }
    unsigned long long* d_ptr; int32_t *d_start, *d_n, *d_tok, *d_dst; float *d_x, *d_h, *d_out;
    cudaMalloc(&d_ptr, 8 * groups); cudaMalloc(&d_start, 4 * (groups + 1)); cudaMalloc(&d_n, 4); cudaMalloc(&d_tok, 4 * entries); cudaMalloc(&d_dst, 4 * entries);
    cudaMalloc(&d_x, x.size() * 4); cudaMalloc(&d_h, (size_t) entries * FF * 4); cudaMalloc(&d_out, (size_t) entries * H * 4);
    cudaMemcpy(d_ptr, ptr.data(), 8 * groups, cudaMemcpyHostToDevice); cudaMemcpy(d_start, start.data(), 4 * (groups + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_n, &groups, 4, cudaMemcpyHostToDevice); cudaMemcpy(d_tok, tok.data(), 4 * entries, cudaMemcpyHostToDevice);
    cudaMemcpy(d_dst, dst.data(), 4 * entries, cudaMemcpyHostToDevice); cudaMemcpy(d_x, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    launch<T, FFS>(d_ptr, d_start, d_n, d_dst, d_tok, groups, d_x, d_h, d_out);
    cudaDeviceSynchronize();
    double rel = -1;
    if (check) {   // entry 0 of group 0 against the host, weights as the die holds them
        std::vector<float> o(H); cudaMemcpy(o.data(), d_out, H * 4, cudaMemcpyDeviceToHost);
        auto wv = [&](float v) { return sizeof(T) == 4 ? (double) v : (double) h2f(f2h(v)); };
        std::vector<double> hh(FFS);
        for (int r = 0; r < FFS; ++r) {
            double a = 0, b = 0;
            for (int j = 0; j < H; ++j) { a += wv(W[0][(size_t) r * H + j]) * x[j]; b += wv(W[0][(size_t) FF * H + (size_t) r * H + j]) * x[j]; }
            hh[r] = a / (1.0 + std::exp(-a)) * b;
        }
        double num = 0, den = 0;
        for (int j = 0; j < H; ++j) {
            double v = 0;
            for (int r = 0; r < FFS; ++r) v += wv(W[0][(size_t) 2 * FF * H + (size_t) j * FF + r]) * hh[r];
            num += (o[j] - v) * (o[j] - v); den += v * v;
        }
        rel = std::sqrt(num / den);
    }
    const int reps = 300;
    const auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) launch<T, FFS>(d_ptr, d_start, d_n, d_dst, d_tok, groups, d_x, d_h, d_out);
    cudaDeviceSynchronize();
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
    std::printf("%-5s ffs %3d  %d experts %2d entries: %7.1f us/launch  %5.1f G MAC/s  read %5.1f GB/s  slot %5.2f MB%s\n", name, FFS, groups, entries, us,
                (double) entries * 3.0 * H * FFS / us / 1e3, (double) groups * slot * sizeof(T) / us / 1e3, slot * sizeof(T) / 1e6,
                check ? (rel < 1e-3 ? "  OK" : "  WRONG") : "");
    if (check) std::printf("      rel err vs host %.2e\n", rel);
    cudaFree(d_slots); cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_n); cudaFree(d_tok); cudaFree(d_dst); cudaFree(d_x); cudaFree(d_h); cudaFree(d_out);
    return us;
}

int main() {
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 0.02f);
    const int NEXP = 8, NTOK = 6;
    std::vector<std::vector<float>> W(NEXP, std::vector<float>((size_t) 3 * FF * H));
    for (auto& w : W) for (auto& v : w) v = nd(rng);
    std::vector<float> x((size_t) NTOK * H);
    for (auto& v : x) v = nd(rng) * 50.0f;
    for (int rep = 0; rep < 2; ++rep) {   // second pass: warm clocks
        run<float, 512>("fp32", 3, 5, W, x, NTOK, rep == 0);
        run<float, 512>("fp32", 8, 12, W, x, NTOK, false);
        run<float, 128>("fp32", 3, 5, W, x, NTOK, rep == 0);
        run<float, 128>("fp32", 8, 12, W, x, NTOK, false);
        run<__half, 512>("fp16", 3, 5, W, x, NTOK, rep == 0);
        run<__half, 512>("fp16", 8, 12, W, x, NTOK, false);
        run<__half, 128>("fp16", 3, 5, W, x, NTOK, rep == 0);
        run<__half, 128>("fp16", 8, 12, W, x, NTOK, false);
    }
    return 0;
}
