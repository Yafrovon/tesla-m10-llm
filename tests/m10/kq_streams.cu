// kq_streams: does one GM107 have parallel headroom inside a helper launch?  (User question, 2026-12-10.)
//   nvcc -O3 -std=c++17 -arch=sm_50 kq_streams.cu -o kq_streams && CUDA_VISIBLE_DEVICES=1 ./kq_streams
// The same quarter-slice work (packed Q4_K and Q6_K-as-int8, ffs 128) as: one launch; two launches back to back on one stream;
// two launches at once on two streams (own experts, own activations, own outputs).  If "two at once" takes clearly less than
// "back to back", a die is not saturated by one launch and the engine could split a die's work over streams.
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <random>
#include <vector>
#include "kq_engine_kernels.inc"
using namespace strata::kernels;

struct Job { unsigned long long* ptr; int32_t *start, *n, *tok, *dst; uint8_t *xq, *hq; float* out; int groups; };

static Job make(int kq, int groups, int entries, std::mt19937& rng) {
    const int H = 2048, FF = 512, NTOK = 6;
    const size_t slot = (kq_slot_bytes(kq, 4) + 255) / 256 * 256;
    uint8_t* d_slots; cudaMalloc(&d_slots, slot * groups);
    std::vector<uint8_t> buf(slot * groups);
    for (auto& v : buf) v = (uint8_t) rng();
    cudaMemcpy(d_slots, buf.data(), buf.size(), cudaMemcpyHostToDevice);
    std::vector<unsigned long long> ptr(groups);
    for (int g = 0; g < groups; ++g) ptr[g] = (unsigned long long) (d_slots + slot * g);
    std::vector<int32_t> start(groups + 1), tok(entries), dst(entries);
    for (int g = 0; g <= groups; ++g) start[g] = (int) ((long long) g * entries / groups);
    for (int e = 0; e < entries; ++e) { tok[e] = e % NTOK; dst[e] = e; }
    std::vector<uint8_t> xq((size_t) NTOK * (H / 32) * 36);
    for (auto& v : xq) v = (uint8_t) (rng() & 0x3f);
    Job j; j.groups = groups;
    cudaMalloc(&j.ptr, 8 * groups); cudaMalloc(&j.start, 4 * (groups + 1)); cudaMalloc(&j.n, 4); cudaMalloc(&j.tok, 4 * entries); cudaMalloc(&j.dst, 4 * entries);
    cudaMalloc(&j.xq, xq.size()); cudaMalloc(&j.hq, (size_t) entries * (FF / 32) * 36); cudaMalloc(&j.out, (size_t) entries * H * 4);
    cudaMemcpy(j.ptr, ptr.data(), 8 * groups, cudaMemcpyHostToDevice); cudaMemcpy(j.start, start.data(), 4 * (groups + 1), cudaMemcpyHostToDevice);
    cudaMemcpy(j.n, &groups, 4, cudaMemcpyHostToDevice); cudaMemcpy(j.tok, tok.data(), 4 * entries, cudaMemcpyHostToDevice);
    cudaMemcpy(j.dst, dst.data(), 4 * entries, cudaMemcpyHostToDevice); cudaMemcpy(j.xq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
    return j;
}
static void go(int kq, const Job& j, cudaStream_t s) { kq_expert_grouped(kq, j.ptr, j.start, j.n, j.dst, j.tok, j.groups, j.xq, j.hq, j.out, s, 128); }

int main() {
    std::mt19937 rng(3);
    cudaStream_t s1, s2;
    cudaStreamCreate(&s1); cudaStreamCreate(&s2);
    struct Shape { int g, e; };
    for (int kq : {4, 60})
        for (Shape sh : {Shape{3, 5}, Shape{8, 12}, Shape{24, 40}}) {
            Job a = make(kq, sh.g, sh.e, rng), b = make(kq, sh.g, sh.e, rng);
            auto time = [&](int mode) {
                const int reps = 400;
                go(kq, a, s1); go(kq, b, s2); cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                for (int r = 0; r < reps; ++r) {
                    go(kq, a, s1);
                    if (mode == 1) go(kq, b, s1);
                    if (mode == 2) go(kq, b, s2);
                    cudaStreamSynchronize(s1);
                    if (mode == 2) cudaStreamSynchronize(s2);
                }
                return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
            };
            const double one = time(0), seq = time(1), par = time(2);
            std::printf("kq %2d  %2d experts %2d entries (quarter slices): one launch %6.1f us | two back to back %6.1f us | two at once on two streams %6.1f us  (%.2fx of back to back)\n",
                        kq, sh.g, sh.e, one, seq, par, par / seq);
        }
    return 0;
}
