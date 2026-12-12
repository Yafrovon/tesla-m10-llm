// m10_prefill_probe.cu - two numbers that decide whether the M10s can take a share of PROMPT READING (prefill):
//   1. how many int8 multiply-adds per second one GM107 does when an expert is applied to MANY tokens (prefill: an expert of a
//      2,048-token chunk is routed by ~64 tokens on average), with the engine's kernels (q8p_engine_kernels.inc), slice size 128 and 512;
//   2. how fast result rows come back to the host from 1 and from 4 dies at once (prefill returns one 2048-float row per token-expert entry).
// Build: nvcc -O3 -std=c++17 -arch=sm_50 -o m10_prefill_probe m10_prefill_probe.cu -lpthread
// Run:   CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2,3,4 ./m10_prefill_probe
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); std::exit(1); } } while (0)
#include "q8p_engine_kernels.inc"

template <int FFS>
static void mac_rate() {
    constexpr int ffs = FFS;
    constexpr int NEXP = 64, NTOK = 2048;
    const size_t SLOT = Q8P_SD + (size_t) (ffs / 32) * Q8P_H * 2;
    std::vector<uint8_t> blob((size_t) NEXP * SLOT), xq((size_t) NTOK * (Q8P_H / 32) * 36);
    uint32_t seed = 3;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed >> 8; };
    for (auto& b : blob) b = (uint8_t) (rnd() % 255);
    for (int x = 0; x < NEXP; ++x)
        for (size_t i = Q8P_SG; i < SLOT; i += 2) { const __half hv = __float2half(0.001f); std::memcpy(blob.data() + (size_t) x * SLOT + i, &hv, 2); }
    for (int t = 0; t < NTOK; ++t)
        for (int bk = 0; bk < Q8P_H / 32; ++bk) {
            uint8_t* p = xq.data() + ((size_t) t * (Q8P_H / 32) + bk) * 36;
            const __half d = __float2half(0.01f), z = __float2half(0.0f);
            std::memcpy(p, &d, 2); std::memcpy(p + 2, &z, 2);
            for (int i = 0; i < 32; ++i) p[4 + i] = (uint8_t) (rnd() % 255);
        }
    const int MAXENT = 16384;
    uint8_t *dBlob, *dXq, *dHq; float* dOut; unsigned long long* dPtr; int32_t *dStart, *dN, *dDst, *dTok;
    CK(cudaMalloc(&dBlob, blob.size())); CK(cudaMalloc(&dXq, xq.size())); CK(cudaMalloc(&dHq, (size_t) MAXENT * (Q8P_FF / 32) * 36));
    CK(cudaMalloc(&dOut, (size_t) MAXENT * Q8P_H * 4)); CK(cudaMalloc(&dPtr, NEXP * 8));
    CK(cudaMalloc(&dStart, (NEXP + 1) * 4)); CK(cudaMalloc(&dN, 4)); CK(cudaMalloc(&dDst, MAXENT * 4)); CK(cudaMalloc(&dTok, MAXENT * 4));
    CK(cudaMemcpy(dBlob, blob.data(), blob.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dXq, xq.data(), xq.size(), cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int per : {4, 16, 64, 256}) {   // tokens per expert
        const int groups = NEXP, entries = groups * per;
        std::vector<unsigned long long> ptr(groups);
        std::vector<int32_t> start(groups + 1), dst(entries), tok(entries);
        for (int g = 0; g < groups; ++g) { ptr[g] = (unsigned long long) (dBlob + (size_t) g * SLOT); start[g] = g * per; }
        start[groups] = entries;
        for (int i = 0; i < entries; ++i) { dst[i] = i; tok[i] = (i * 37) % NTOK; }
        CK(cudaMemcpy(dPtr, ptr.data(), groups * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dStart, start.data(), (groups + 1) * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dN, &groups, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dDst, dst.data(), entries * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dTok, tok.data(), entries * 4, cudaMemcpyHostToDevice));
        float best = 1e9f;
        for (int r = 0; r < 4; ++r) {
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e0));
            q8p_gu_kernel<FFS><<<dim3(FFS / 32, groups), 256>>>(dPtr, dStart, dN, dTok, dXq, dHq);
            q8p_down_kernel<FFS><<<dim3(Q8P_H / 256, groups), 256>>>(dPtr, dStart, dN, dDst, dHq, dOut);
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            best = std::fmin(best, ms);
        }
        const double mac = (double) entries * 3.0 * FFS * Q8P_H;   // gate + up + down multiply-adds of this slice
        std::printf("  slice %3d rows, %2d experts x %3d tokens each (%5d entries): %8.2f ms  %6.1f G multiply-adds/s  (%.2f us per entry)\n", FFS, groups, per, entries, best,
                    mac / 1e9 / (best / 1e3), best * 1e3 / entries);
    }
    cudaFree(dBlob); cudaFree(dXq); cudaFree(dHq); cudaFree(dOut); cudaFree(dPtr); cudaFree(dStart); cudaFree(dN); cudaFree(dDst); cudaFree(dTok);
}

int main() {
    int nd = 0;
    CK(cudaGetDeviceCount(&nd));
    CK(cudaSetDevice(0));
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    std::printf("device 0: %s, %d visible\n1. multiply-add rate, engine kernels, one die:\n", pr.name, nd);
    mac_rate<128>();
    mac_rate<512>();
    // 2. device -> pinned host copies, 256 MiB, per die alone and all at once
    std::printf("2. device -> host copies of 256 MiB (pinned), per die alone, then all %d at once:\n", nd);
    const size_t bytes = 256u << 20;
    std::vector<void*> dev(nd), host(nd);
    for (int d = 0; d < nd; ++d) { CK(cudaSetDevice(d)); CK(cudaMalloc(&dev[d], bytes)); CK(cudaMemset(dev[d], 1, bytes)); CK(cudaHostAlloc(&host[d], bytes, cudaHostAllocPortable)); std::memset(host[d], 0, bytes); CK(cudaDeviceSynchronize()); }
    auto one = [&](int d, int reps) { CK(cudaSetDevice(d)); for (int i = 0; i < reps; ++i) CK(cudaMemcpy(host[d], dev[d], bytes, cudaMemcpyDeviceToHost)); };
    auto up = [&](int d, int reps) { CK(cudaSetDevice(d)); for (int i = 0; i < reps; ++i) CK(cudaMemcpy(dev[d], host[d], bytes, cudaMemcpyHostToDevice)); };
    for (int d = 0; d < nd; ++d) {
        one(d, 1);
        auto t0 = std::chrono::steady_clock::now();
        one(d, 4);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t0 = std::chrono::steady_clock::now();
        up(d, 4);
        double s2 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  die %d alone: device->host %.2f GB/s, host->device %.2f GB/s\n", d, 4.0 * bytes / 1e9 / s, 4.0 * bytes / 1e9 / s2);
    }
    {
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::thread> th;
        for (int d = 0; d < nd; ++d) th.emplace_back(one, d, 4);
        for (auto& t : th) t.join();
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("  all %d dies at once: device->host %.2f GB/s in total\n", nd, 4.0 * nd * bytes / 1e9 / s);
    }
    return 0;
}
