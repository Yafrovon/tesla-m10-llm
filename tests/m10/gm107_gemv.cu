// gm107_gemv.cu - ceilings of one Tesla M10 GPU (GM107, sm_50) for a Q8 expert GEMV.
//
// Build:  nvcc -O3 -arch=sm_50 -o gm107_gemv gm107_gemv.cu        (CUDA 12.x; also runs on newer cards with -arch=sm_75)
// Run:    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 ./gm107_gemv [rows=16384] [cols=2048] [reps=20]
//
// The matrix is planar Q8: int8 W[rows][cols] and one float scale per 32 columns (what a Q8_0 block holds, without the
// 34-byte interleave).  16384 x 2048 = 32 MiB of weights = the gate+up matrices of 16 Qwen4-35B-A3B experts, i.e. what one
// helper launch of the s3-01 baseline streamed (measured there: ~2.1 ms per launch).
//
// Variants (all one warp per output row, 8 rows per block, x staged in shared memory, warp-shuffle reduction):
//   read    raw coalesced 32-bit loads, XOR-summed: the DRAM ceiling
//   fma4    load 4 int8 per lane, convert to float, 4 FMA against float x
//   imul4   load 4 int8, 4 integer multiplies against int8 x (the emulated dp4a Strata's sm_50 build falls back to), float scale per lane-chunk
//   fma8    lane loads 8 int8 (two words), 8 FMA: half the loop trips
//   fma16   lane loads 16 int8 (uint4), 16 FMA: a row is 4 trips of 512-byte warp loads
// Every variant is checked against a CPU reference (max relative error printed).
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

static __device__ __forceinline__ float wsum(float v) {
    v += __shfl_down_sync(0xffffffffu, v, 16);
    v += __shfl_down_sync(0xffffffffu, v, 8);
    v += __shfl_down_sync(0xffffffffu, v, 4);
    v += __shfl_down_sync(0xffffffffu, v, 2);
    v += __shfl_down_sync(0xffffffffu, v, 1);
    return v;
}

__global__ void k_read(const uint32_t* __restrict__ w, int cols, uint32_t* __restrict__ out) {
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint32_t* p = w + (size_t) row * (cols / 4);
    uint32_t acc = 0;
    for (int j = lane; j < cols / 4; j += 32) acc ^= p[j];
    for (int o = 16; o > 0; o >>= 1) acc ^= __shfl_down_sync(0xffffffffu, acc, o);
    if (lane == 0) out[row] = acc;
}

__global__ void k_fma4(const uint32_t* __restrict__ w, const float* __restrict__ sc, const float* __restrict__ x, int cols, float* __restrict__ y) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint32_t* p = w + (size_t) row * (cols / 4);
    const float* s = sc + (size_t) row * (cols / 32);
    float acc = 0.0f;
    for (int j = lane; j < cols / 4; j += 32) {
        const uint32_t v = p[j];
        const float4 xv = *reinterpret_cast<const float4*>(&xs[j * 4]);
        float t = (float) (int8_t) (v) * xv.x;
        t = fmaf((float) (int8_t) (v >> 8), xv.y, t);
        t = fmaf((float) (int8_t) (v >> 16), xv.z, t);
        t = fmaf((float) ((int32_t) v >> 24), xv.w, t);
        acc = fmaf(t, s[j >> 3], acc);
    }
    acc = wsum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void k_imul4(const uint32_t* __restrict__ w, const float* __restrict__ sc, const uint32_t* __restrict__ xq, float xscale, int cols, float* __restrict__ y) {
    extern __shared__ uint32_t xi[];
    for (int i = threadIdx.x; i < cols / 4; i += blockDim.x) xi[i] = xq[i];
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint32_t* p = w + (size_t) row * (cols / 4);
    const float* s = sc + (size_t) row * (cols / 32);
    float acc = 0.0f;
    for (int j = lane; j < cols / 4; j += 32) {
        const uint32_t v = p[j], u = xi[j];
        int t = (int) (int8_t) (v) * (int) (int8_t) (u);
        t += (int) (int8_t) (v >> 8) * (int) (int8_t) (u >> 8);
        t += (int) (int8_t) (v >> 16) * (int) (int8_t) (u >> 16);
        t += ((int32_t) v >> 24) * ((int32_t) u >> 24);
        acc = fmaf((float) t, s[j >> 3], acc);
    }
    acc = wsum(acc) * xscale;
    if (lane == 0) y[row] = acc;
}

__global__ void k_fma8(const uint32_t* __restrict__ w, const float* __restrict__ sc, const float* __restrict__ x, int cols, float* __restrict__ y) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint2* p = reinterpret_cast<const uint2*>(w + (size_t) row * (cols / 4));
    const float* s = sc + (size_t) row * (cols / 32);
    float acc = 0.0f;
    for (int j = lane; j < cols / 8; j += 32) {
        const uint2 v = p[j];
        const float4 xa = *reinterpret_cast<const float4*>(&xs[j * 8]);
        const float4 xb = *reinterpret_cast<const float4*>(&xs[j * 8 + 4]);
        float t = (float) (int8_t) (v.x) * xa.x;
        t = fmaf((float) (int8_t) (v.x >> 8), xa.y, t);
        t = fmaf((float) (int8_t) (v.x >> 16), xa.z, t);
        t = fmaf((float) ((int32_t) v.x >> 24), xa.w, t);
        t = fmaf((float) (int8_t) (v.y), xb.x, t);
        t = fmaf((float) (int8_t) (v.y >> 8), xb.y, t);
        t = fmaf((float) (int8_t) (v.y >> 16), xb.z, t);
        t = fmaf((float) ((int32_t) v.y >> 24), xb.w, t);
        acc = fmaf(t, s[j >> 2], acc);
    }
    acc = wsum(acc);
    if (lane == 0) y[row] = acc;
}

__global__ void k_fma16(const uint32_t* __restrict__ w, const float* __restrict__ sc, const float* __restrict__ x, int cols, float* __restrict__ y) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < cols; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const uint4* p = reinterpret_cast<const uint4*>(w + (size_t) row * (cols / 4));
    const float* s = sc + (size_t) row * (cols / 32);
    float acc = 0.0f;
    for (int j = lane; j < cols / 16; j += 32) {
        const uint4 v = p[j];
        const uint32_t q[4] = {v.x, v.y, v.z, v.w};
        float t = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 xv = *reinterpret_cast<const float4*>(&xs[j * 16 + k * 4]);
            t = fmaf((float) (int8_t) (q[k]), xv.x, t);
            t = fmaf((float) (int8_t) (q[k] >> 8), xv.y, t);
            t = fmaf((float) (int8_t) (q[k] >> 16), xv.z, t);
            t = fmaf((float) ((int32_t) q[k] >> 24), xv.w, t);
        }
        acc = fmaf(t, s[j >> 1], acc);   // 16 columns share one of the two halves of a 32-column scale block
    }
    acc = wsum(acc);
    if (lane == 0) y[row] = acc;
}

int main(int argc, char** argv) {
    const int rows = argc > 1 ? std::atoi(argv[1]) : 16384, cols = argc > 2 ? std::atoi(argv[2]) : 2048, reps = argc > 3 ? std::atoi(argv[3]) : 20;
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("device: %s, cc %d.%d, %d SMs, %.0f MiB; matrix %d x %d int8 = %.1f MiB, %d reps\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount,
                pr.totalGlobalMem / 1048576.0, rows, cols, (double) rows * cols / 1048576.0, reps);
    const size_t nw = (size_t) rows * cols;
    std::vector<int8_t> W(nw);
    std::vector<float> S((size_t) rows * (cols / 32)), X(cols), Yref(rows);
    std::vector<int8_t> Xq(cols);
    uint32_t seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    for (auto& v : W) v = (int8_t) ((int) (rnd() % 255) - 127);
    for (auto& v : S) v = 0.001f + (float) (rnd() % 1000) * 1e-6f;
    float amax = 0;
    for (auto& v : X) { v = ((float) (rnd() % 2001) - 1000.0f) * 1e-3f; amax = std::fmax(amax, std::fabs(v)); }
    const float xscale = amax / 127.0f;
    for (int i = 0; i < cols; ++i) Xq[i] = (int8_t) std::lrintf(X[i] / xscale);
    // references: float x (fma variants) and quantized x (imul variant)
    std::vector<float> YrefQ(rows);
    for (int r = 0; r < rows; ++r) {
        double a = 0, b = 0;
        for (int c = 0; c < cols; ++c) {
            const double w = (double) W[(size_t) r * cols + c] * S[(size_t) r * (cols / 32) + c / 32];
            a += w * X[c];
            b += w * (double) Xq[c] * xscale;
        }
        Yref[r] = (float) a;
        YrefQ[r] = (float) b;
    }
    uint32_t* dW; float* dS; float* dX; uint32_t* dXq; float* dY; uint32_t* dO;
    CK(cudaMalloc(&dW, nw)); CK(cudaMalloc(&dS, S.size() * 4)); CK(cudaMalloc(&dX, cols * 4)); CK(cudaMalloc(&dXq, cols));
    CK(cudaMalloc(&dY, rows * 4)); CK(cudaMalloc(&dO, rows * 4));
    CK(cudaMemcpy(dW, W.data(), nw, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dS, S.data(), S.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dX, X.data(), cols * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dXq, Xq.data(), cols, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    const int grid = rows / 8;
    std::vector<float> Y(rows);
    auto run = [&](const char* name, int which, const std::vector<float>* ref) {
        auto launch = [&]() {
            switch (which) {
                case 0: k_read<<<grid, 256>>>(dW, cols, dO); break;
                case 1: k_fma4<<<grid, 256, cols * 4>>>(dW, dS, dX, cols, dY); break;
                case 2: k_imul4<<<grid, 256, cols>>>(dW, dS, dXq, xscale, cols, dY); break;
                case 3: k_fma8<<<grid, 256, cols * 4>>>(dW, dS, dX, cols, dY); break;
                case 4: k_fma16<<<grid, 256, cols * 4>>>(dW, dS, dX, cols, dY); break;
            }
        };
        for (int i = 0; i < 3; ++i) launch();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int i = 0; i < reps; ++i) launch();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= reps;
        double err = 0;
        if (ref) {
            CK(cudaMemcpy(Y.data(), dY, rows * 4, cudaMemcpyDeviceToHost));
            for (int r = 0; r < rows; ++r) err = std::fmax(err, std::fabs(Y[r] - (*ref)[r]) / (std::fabs((*ref)[r]) + 1e-3));
        }
        std::printf("%-7s %8.3f ms  %7.1f GB/s of weights  %6.1f Gweights/s  max rel err %.2e\n", name, ms, (double) nw / 1e9 / (ms / 1e3), (double) nw / 1e9 / (ms / 1e3), err);
    };
    run("read", 0, nullptr);
    run("fma4", 1, &Yref);
    run("imul4", 2, &YrefQ);
    run("fma8", 3, &Yref);
    run("fma16", 4, &Yref);
    return 0;
}
