// kq_bench: correctness and speed of the K-quant planar helper kernel (kq_engine_kernels.inc, HomeAI patch 0017) on one GPU.
//   nvcc -O3 -std=c++17 -arch=sm_50 kq_bench.cu -o kq_bench && CUDA_VISIBLE_DEVICES=1 ./kq_bench
// For Q6_K and Q4_K, whole experts (ffs 512) and four slices (ffs 128): random GGUF blobs and q8_1 activations, the kernel's output
// against a host reference computed from ggml's dequantization formulas (double precision, the same q8_1 of the intermediates),
// then the time of a launch shaped like decode (3 experts, 5 entries) and like a busy layer (8 experts, 12 entries).
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kq_engine_kernels.inc"

using namespace strata::kernels;

static float h2f(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float) (m | 1024), (int) e - 25);
    return s ? -v : v;
}
static uint16_t f2h(float f) {   // good enough for positive normal test values
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int e = (int) ((x >> 23) & 255) - 127 + 15;
    uint32_t m = (x >> 13) & 1023;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7c00);
    return (uint16_t) (sign | (e << 10) | m);
}

// ggml dequantization of a row of n values
static void dequant(int kq, const uint8_t* src, int n, std::vector<double>& y) {
    y.resize(n);
    uint8_t q[256];
    int8_t sc[16];
    uint8_t mn[8];
    uint16_t d, dm;
    for (int s = 0; s < n / 256; ++s) {
        kq_super(kq, src + (size_t) s * kq_super_bytes(kq), q, sc, mn, &d, &dm);
        for (int i = 0; i < 256; ++i)
            y[s * 256 + i] = kq != 4 ? (double) h2f(d) * sc[i / 16] * ((int) q[i] - 32) : (double) h2f(d) * sc[i / 32] * q[i] - (double) h2f(dm) * mn[i / 32];
    }
}

int main() {
    std::mt19937 rng(7);
    const int H = 2048, FF = 512;
    bool all_ok = true;
    for (int kq : {6, 60, 4}) {
        const size_t sbb = kq_super_bytes(kq), gu_row = 8 * sbb, d_row = 2 * sbb, up_off = FF * gu_row, down_off = 2 * up_off, blob_b = down_off + H * d_row;
        const int NEXP = 8, NTOK = 6;
        std::vector<std::vector<uint8_t>> blobs(NEXP, std::vector<uint8_t>(blob_b));
        for (auto& b : blobs) {
            for (auto& v : b) v = (uint8_t) rng();
            for (size_t s = 0; s < blob_b / sbb; ++s) {   // sane scales: d ~ 1e-4, dmin ~ 1e-3
                uint8_t* blk = b.data() + s * sbb;
                const uint16_t d = f2h(1e-4f * (1.0f + (rng() % 100) / 100.0f)), dm = f2h(1e-3f * (1.0f + (rng() % 100) / 100.0f));
                if (kq != 4) std::memcpy(blk + 208, &d, 2);
                else { std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &dm, 2); }
            }
        }
        // activations: NTOK rows of q8_1 blocks (fp16 d, fp16 s, 32 int8)
        std::vector<uint8_t> xq((size_t) NTOK * (H / 32) * 36);
        std::vector<std::vector<double>> x(NTOK, std::vector<double>(H));
        for (int t = 0; t < NTOK; ++t)
            for (int b = 0; b < H / 32; ++b) {
                uint8_t* blk = xq.data() + ((size_t) t * (H / 32) + b) * 36;
                const uint16_t d = f2h(0.01f * (1.0f + (rng() % 100) / 50.0f));
                int sum = 0;
                for (int i = 0; i < 32; ++i) { const int8_t v = (int8_t) ((int) (rng() % 255) - 127); blk[4 + i] = (uint8_t) v; sum += v; x[t][b * 32 + i] = (double) h2f(d) * v; }
                const uint16_t s = f2h(h2f(d) * sum);
                std::memcpy(blk, &d, 2);
                std::memcpy(blk + 2, &s, 2);
            }
        // groups: expert g gets entries; entry -> token, destination row
        struct Shape { int groups, entries; };
        for (int nsl : {1, 4}) {
            const int ffs = FF / nsl;
            const size_t slot_b = (kq_slot_bytes(kq, nsl) + 255) / 256 * 256;
            for (Shape sh : {Shape{3, 5}, Shape{8, 12}}) {
                std::vector<int32_t> start(sh.groups + 1), tok(sh.entries), dst(sh.entries);
                for (int g = 0; g <= sh.groups; ++g) start[g] = (int) ((long long) g * sh.entries / sh.groups);
                for (int e = 0; e < sh.entries; ++e) { tok[e] = e % NTOK; dst[e] = e; }
                // reference
                std::vector<double> ref((size_t) sh.entries * H, 0.0), wrow;
                std::vector<double> hq_ref(FF);
                for (int g = 0; g < sh.groups; ++g) {
                    std::vector<std::vector<double>> wg(FF), wu(FF), wd(H);
                    for (int r = 0; r < FF; ++r) { dequant(kq, blobs[g].data() + (size_t) r * gu_row, H, wg[r]); dequant(kq, blobs[g].data() + up_off + (size_t) r * gu_row, H, wu[r]); }
                    for (int r = 0; r < H; ++r) dequant(kq, blobs[g].data() + down_off + (size_t) r * d_row, FF, wd[r]);
                    for (int e = start[g]; e < start[g + 1]; ++e) {
                        const auto& xe = x[tok[e]];
                        for (int r = 0; r < FF; ++r) {
                            double a = 0, b = 0;
                            for (int i = 0; i < H; ++i) { a += wg[r][i] * xe[i]; b += wu[r][i] * xe[i]; }
                            hq_ref[r] = (double) ((float) a / (1.0f + std::exp(-(float) a)) * (float) b);
                        }
                        for (int b = 0; b < FF / 32; ++b) {   // q8_1 of h
                            float amax = 0;
                            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs((float) hq_ref[b * 32 + i]));
                            const float d = amax / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
                            const float dh = h2f(f2h(d));
                            for (int i = 0; i < 32; ++i) hq_ref[b * 32 + i] = (double) dh * std::round((float) hq_ref[b * 32 + i] * id);
                        }
                        for (int r = 0; r < H; ++r) {
                            double o = 0;
                            for (int i = 0; i < FF; ++i) o += wd[r][i] * hq_ref[i];
                            ref[(size_t) dst[e] * H + r] = o;
                        }
                    }
                }
                // device
                std::vector<double> got((size_t) sh.entries * H, 0.0);
                double us = 0;
                for (int sl = 0; sl < nsl; ++sl) {
                    uint8_t* d_slots;
                    cudaMalloc(&d_slots, slot_b * sh.groups);
                    std::vector<uint8_t> buf(slot_b);
                    std::vector<unsigned long long> ptr(sh.groups);
                    for (int g = 0; g < sh.groups; ++g) {
                        kq_relayout(kq, blobs[g].data(), up_off, down_off, buf.data(), sl, nsl);
                        cudaMemcpy(d_slots + slot_b * g, buf.data(), slot_b, cudaMemcpyHostToDevice);
                        ptr[g] = (unsigned long long) (d_slots + slot_b * g);
                    }
                    unsigned long long* d_ptr; int32_t *d_start, *d_n, *d_tok, *d_dst; uint8_t *d_xq, *d_hq; float* d_out;
                    cudaMalloc(&d_ptr, 8 * sh.groups); cudaMalloc(&d_start, 4 * (sh.groups + 1)); cudaMalloc(&d_n, 4);
                    cudaMalloc(&d_tok, 4 * sh.entries); cudaMalloc(&d_dst, 4 * sh.entries);
                    cudaMalloc(&d_xq, xq.size()); cudaMalloc(&d_hq, (size_t) sh.entries * (FF / 32) * 36); cudaMalloc(&d_out, (size_t) sh.entries * H * 4);
                    cudaMemcpy(d_ptr, ptr.data(), 8 * sh.groups, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_start, start.data(), 4 * (sh.groups + 1), cudaMemcpyHostToDevice);
                    cudaMemcpy(d_n, &sh.groups, 4, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_tok, tok.data(), 4 * sh.entries, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_dst, dst.data(), 4 * sh.entries, cudaMemcpyHostToDevice);
                    cudaMemcpy(d_xq, xq.data(), xq.size(), cudaMemcpyHostToDevice);
                    kq_expert_grouped(kq, d_ptr, d_start, d_n, d_dst, d_tok, sh.groups, d_xq, d_hq, d_out, nullptr, ffs);
                    cudaDeviceSynchronize();
                    std::vector<float> o((size_t) sh.entries * H);
                    cudaMemcpy(o.data(), d_out, o.size() * 4, cudaMemcpyDeviceToHost);
                    for (size_t i = 0; i < o.size(); ++i) got[i] += o[i];
                    const int reps = 300;
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r) kq_expert_grouped(kq, d_ptr, d_start, d_n, d_dst, d_tok, sh.groups, d_xq, d_hq, d_out, nullptr, ffs);
                    cudaDeviceSynchronize();
                    us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / reps;
                    cudaFree(d_slots); cudaFree(d_ptr); cudaFree(d_start); cudaFree(d_n); cudaFree(d_tok); cudaFree(d_dst); cudaFree(d_xq); cudaFree(d_hq); cudaFree(d_out);
                }
                double num = 0, den = 0, mx = 0;
                for (size_t i = 0; i < ref.size(); ++i) { const double e = got[i] - ref[i]; num += e * e; den += ref[i] * ref[i]; mx = std::fmax(mx, std::fabs(e)); }
                const double rel = std::sqrt(num / (den > 0 ? den : 1));
                const bool ok = rel < 2e-2;   // the q8_1 rounding of h can flip on float-order differences; a layout error gives ~1
                all_ok = all_ok && ok;
                const double mac = (double) sh.entries * 3.0 * H * ffs;
                std::printf("kq %2d ffs %3d  %d experts %2d entries: rel err %.2e (max abs %.3g)  %s   %.1f us/launch  %.1f G MAC/s  slot %.2f MB\n",
                            kq, ffs, sh.groups, sh.entries, rel, mx, ok ? "OK" : "WRONG", us, mac / us / 1e3, slot_b / 1e6);
            }
        }
    }
    std::printf(all_ok ? "ALL OK\n" : "FAILED\n");
    return all_ok ? 0 : 1;
}
