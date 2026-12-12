// ---- HomeAI patch B001 (Basalt): Tesla M10 helper GPUs, in ANOTHER PROCESS, take part of the CPU pool's share of a decode window ---------
// Included by src/models/qwen4exp/decode/expert_dispatch.cpp (apply_b001.py). The other end is our patched Strata helper binary (build/b50,
// started with STRATA_REMOTE_SERVER=<tag>, engine patch 0021, experiments/strata-q8/coexist/remote_ipc.inc): same shared-memory segments
// (/dev/shm/strata-ripc-<tag>-<n>, one per helper GPU), same requests. Basalt itself cannot open an M10 (it refuses every card that is not
// compute capability 12.x, and the RTX 5070 and the M10s need different kernel drivers), so the helpers can only be reached this way.
//
// What it does: expert_pool_dispatch_multi() has decided each routed entry's tier (kind: 0 main card, 1 PCIe, 2 peer, -1 CPU pool). Of the
// CPU entries, those whose expert the helper process holds are sent to it (kind becomes kHelperKind and the pool skips them); the helper's
// rows are written into `out` after the pool has run. Nothing else in Basalt changes: the device-planned tail still only sees "the host's
// rows are ready".
//
// Environment (main process):
//   BASALT_HELPER_IPC=<tag>      turn it on; the helper server must already be running with STRATA_REMOTE_SERVER=<tag>
//   BASALT_HELPER_PROFILE=<file> expert ranking (Strata/Basalt profile.bin format) used to choose what the helpers hold; without it the
//                                order is expert-then-layer
//   BASALT_HELPER_MAXT=<n>       rows of a window the helper build takes (its STRATA_WINDOW_MAX_T; default 8). A wider window sends only its
//                                first n rows' entries to the helpers
//   BASALT_HELPER_CHECK=1        self-check: the CPU pool ALSO computes the helper's rows, the two are compared and the CPU's are kept
//   BASALT_HELPER_ALL=1          (patch B004) offer the helpers every expert, not only those the main card does not hold at start
//   BASALT_HELPER_CPU_US=<us>    (patch B005) the pool cost the bus-versus-pool split of missed experts assumes (default: Basalt's, 80)
//   BASALT_HELPER_MIN=<n>        send a window to the helpers only when at least n of its entries are theirs (default 1)
// Only the sliced helper mode is supported (helper env STRATA_REMOTE_Q8P=1 STRATA_REMOTE_Q8S=<number of helper GPUs>): every helper holds one
// slice of the same experts and a row is the sum of the helpers' partial rows.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <immintrin.h>
#include <cerrno>
#include <cmath>

namespace basalt::core::hipc {
constexpr int32_t kHelperKind = 3;
enum : uint32_t { OP_INIT = 1, OP_PREFLIGHT, OP_OPEN, OP_BEGIN, OP_FINISH, OP_CLOSE };
enum : uint32_t { ST_IDLE = 0, ST_REQ = 1, ST_REPLY = 2, ST_NEED_BLOB = 3, ST_BLOB = 4 };
constexpr size_t kInts = 1ull << 20, kFlt = 8ull << 20, kBlob = 16ull << 20, kSize = 64ull << 20;
constexpr int kMaxHelpers = 8, kMaxT = 128, kMaxEntries = kMaxT * 10;   // B006: kMaxT was 16; the helper build's own limit is BASALT_HELPER_MAXT
// HomeAI patch B005: BASALT_HELPER_CPU_US=<microseconds> replaces the pool's cost per missed expert in Basalt's bus-versus-pool split
// (ExpertTier::bus_by_rows: the bus takes the share cpu_us / (cpu_us + bus_us) of a window's missed experts, the rest are the pool's and
// with B001 the helpers'). Basalt's prior is 80; a Q8 blob over a 27.8 GB/s link is about 117. Smaller = more of the misses to the M10s.
inline double bus_cpu_us(double measured) {
    static const double o = [] { const char* v = std::getenv("BASALT_HELPER_CPU_US"); return v ? std::atof(v) : 0.0; }();
    return o > 0 ? o : measured;
}

struct Hdr {
    std::atomic<uint32_t> state;
    uint32_t op;
    int32_t ok;
    uint32_t pad;
    int64_t a[16];
    double d[4];
    char err[512];
};
struct Chan {
    uint8_t* base = nullptr;
    Hdr* h() const { return (Hdr*) base; }
    int32_t* ints() const { return (int32_t*) (base + kInts); }
    float* flt() const { return (float*) (base + kFlt); }
    uint8_t* blob() const { return base + kBlob; }
};
struct LayWire { int64_t native, n_layers, n_expert, version; uint64_t max_blob, total, n_fmt, n_off, n_bytes; };
// Strata f73230d's strata::kernels::cpu::NativeFmt, member for member (the helper process reads the array raw)
struct StrataNativeFmt {
    int gu_type = -1, d_type = -1;
    int gu_act = -1, d_act = -1;
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;
    size_t up_off = 0, down_off = 0;
    size_t bytes = 0;
    size_t act_bytes = 0, h_bytes = 0;
    size_t tail_off = 0;
    int had_block = 0;
    bool had_gu = false, had_d = false;
    int layer = -1;
    const float* gu_signs = nullptr;
    const float* d_signs = nullptr;
};
static_assert(sizeof(StrataNativeFmt) == 128, "Strata's NativeFmt is 128 bytes");

using Clock = std::chrono::steady_clock;

struct Client {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    bool tried = false, on = false, check = false;
    int n = 0, max_t = 8, min_entries = 1;
    Chan ch[kMaxHelpers];
    int64_t n_layers = 0, n_expert = 0;
    std::vector<uint8_t> held, layer_any;
    std::vector<float> acc;
    int32_t hk[kMaxEntries];
    uint8_t owned[kMaxEntries];
    int64_t win_n = 0;
    // statistics (logged every 30 s of use)
    int64_t windows = 0, entries = 0, cpu_candidates = 0, wide = 0, hist[kMaxT + 2] = {};
    double ms_begin = 0, ms_finish = 0;
    double chk_max_abs = 0, chk_max_rel = 0;
    int64_t chk_rows = 0, chk_bad = 0;
    Clock::time_point last_log = Clock::now();
};
static Client g;

static const char* tag() {
    static const char* t = std::getenv("BASALT_HELPER_IPC");
    return (t && t[0]) ? t : nullptr;
}

static bool map_segment(Chan& c, int idx) {
    const std::string name = std::string("/strata-ripc-") + tag() + "-" + std::to_string(idx);
    const int fd = shm_open(name.c_str(), O_RDWR, 0600);
    if (fd < 0) return false;
    void* p = mmap(nullptr, kSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) return false;
    c.base = (uint8_t*) p;
    return true;
}

static void post(Chan& c, uint32_t op) {
    Hdr* h = c.h();
    h->op = op;
    h->ok = 0;
    h->state.store(ST_REQ, std::memory_order_release);
}

// waits for every posted channel [0, n); `on_blob(channel)` serves a blob request (start-up only)
template <class F>
static bool wait_all(Chan* ch, int n, int timeout_s, std::string& err, F&& on_blob) {
    uint64_t spins = 0;
    auto t0 = Clock::now();
    for (;;) {
        bool all = true;
        for (int i = 0; i < n; ++i) {
            const uint32_t s = ch[i].h()->state.load(std::memory_order_acquire);
            if (s == ST_REPLY) continue;
            all = false;
            if (s == ST_NEED_BLOB) { on_blob(ch[i]); ch[i].h()->state.store(ST_BLOB, std::memory_order_release); t0 = Clock::now(); }
        }
        if (all) break;
        _mm_pause();
        if ((++spins & 0xFFFFF) == 0 && Clock::now() - t0 > std::chrono::seconds(timeout_s)) {
            err = "helper process: no answer for " + std::to_string(timeout_s) + " s";
            return false;
        }
    }
    bool ok = true;
    for (int i = 0; i < n; ++i) {
        Hdr* h = ch[i].h();
        h->state.store(ST_IDLE, std::memory_order_release);
        if (!h->ok) { ok = false; err = "helper " + std::to_string(i) + ": " + std::string(h->err, strnlen(h->err, sizeof h->err)); }
    }
    return ok;
}
static void no_blob(Chan&) {}

static bool read_profile(const char* path, int64_t layers, int64_t experts, std::vector<std::pair<int32_t, int32_t>>& out) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    uint32_t h[5];
    char magic[4];   // Strata's files start with "STRP"; a Basalt pack's profile section has no magic
    bool ok = std::fread(magic, 1, 4, f) == 4;
    if (ok && std::memcmp(magic, "STRP", 4) != 0) std::rewind(f);
    ok = ok && std::fread(h, 4, 5, f) == 5 && (int64_t) h[1] == layers && (int64_t) h[2] == experts && h[4] <= (uint64_t) layers * (uint64_t) experts;
    if (ok) {
        std::vector<uint16_t> p((size_t) h[4] * 2);
        ok = std::fread(p.data(), 2, p.size(), f) == p.size();
        if (ok) for (size_t i = 0; i < (size_t) h[4]; ++i) out.emplace_back((int32_t) p[2 * i], (int32_t) p[2 * i + 1]);
    }
    std::fclose(f);
    return ok;
}

static bool open(Client& c, ExpertDispatch& d, std::string& err) {
    using namespace basalt::kernels::cpu;
    const ExpertLayout& lay = expert_layout();
    if (!lay.native || lay.n_layers <= 0 || lay.n_expert <= 0 || d.src == nullptr) { err = "no native expert layout or no expert source"; return false; }
    const int64_t L = lay.n_layers, E = lay.n_expert;
    for (int64_t l = 0; l < L; ++l) {
        const NativeFmt& f = lay.fmt[(size_t) l];
        if (lay.has_per_expert(l) || f.up_type != f.gu_type || f.tail != 0 || f.n_embd != 2048 || f.n_ff != 512 || f.bytes > kSize - kBlob) {
            err = "layer " + std::to_string(l) + ": only uniform GGUF expert blobs of a 2048 x 512 model are supported (no NVFP4, no per-expert types)";
            return false;
        }
    }
    if (const char* v = std::getenv("BASALT_HELPER_MAXT")) c.max_t = std::max(1, std::min(kMaxT, std::atoi(v)));
    if (const char* v = std::getenv("BASALT_HELPER_MIN")) c.min_entries = std::max(1, std::atoi(v));
    if (const char* v = std::getenv("BASALT_HELPER_CHECK")) c.check = v[0] == '1';
    c.n = 0;
    while (c.n < kMaxHelpers && map_segment(c.ch[c.n], c.n)) ++c.n;
    if (c.n == 0) { err = std::string("no shared-memory segment /dev/shm/strata-ripc-") + tag() + "-0 (is the helper server running?)"; return false; }
    for (int r = 0; r < c.n; ++r) post(c.ch[r], OP_PREFLIGHT);
    if (!wait_all(c.ch, c.n, 120, err, no_blob)) return false;
    // the expert layout, in Strata's form
    std::vector<StrataNativeFmt> sf((size_t) L);
    for (int64_t l = 0; l < L; ++l) {
        const NativeFmt& f = lay.fmt[(size_t) l];
        StrataNativeFmt& s = sf[(size_t) l];
        s.gu_type = f.gu_type; s.d_type = f.d_type; s.gu_act = f.gu_act; s.d_act = f.d_act; s.n_embd = f.n_embd; s.n_ff = f.n_ff;
        s.gu_row = f.gu_row; s.d_row = f.d_row; s.up_off = f.up_off; s.down_off = f.down_off; s.bytes = f.bytes;
        s.act_bytes = f.act_bytes; s.h_bytes = f.h_bytes; s.layer = (int) l;
    }
    for (int r = 0; r < c.n; ++r) {
        LayWire w{1, L, E, 3, lay.max_blob, lay.total, (uint64_t) L, (uint64_t) lay.offset.size(), (uint64_t) lay.bytes.size()};
        uint8_t* p = (uint8_t*) c.ch[r].ints();
        std::memcpy(p, &w, sizeof w); p += sizeof w;
        std::memcpy(p, sf.data(), sf.size() * sizeof(sf[0])); p += sf.size() * sizeof(sf[0]);
        std::memcpy(p, lay.offset.data(), lay.offset.size() * 8); p += lay.offset.size() * 8;
        std::memcpy(p, lay.bytes.data(), lay.bytes.size() * 8);
        post(c.ch[r], OP_INIT);
        if (!wait_all(c.ch + r, 1, 120, err, no_blob)) return false;
    }
    // what to offer: the ranking's pairs the main card does not hold now, then every other pair (expert-then-layer)
    std::vector<std::pair<int32_t, int32_t>> ranked;
    const char* prof = std::getenv("BASALT_HELPER_PROFILE");
    if (prof && prof[0] && !read_profile(prof, L, E, ranked)) {
        basalt::log::warn("basalt helper", "BASALT_HELPER_PROFILE %s could not be read for %lld x %lld; expert-then-layer order instead", prof, (long long) L, (long long) E);
        ranked.clear();
    }
    const size_t n_prof = ranked.size();
    {
        std::vector<uint8_t> seen((size_t) L * (size_t) E, 0);
        for (const auto& pr : ranked) if (pr.first >= 0 && pr.first < L && pr.second >= 0 && pr.second < E) seen[(size_t) pr.first * (size_t) E + (size_t) pr.second] = 1;
        for (int64_t e = 0; e < E; ++e)
            for (int64_t l = 0; l < L; ++l)
                if (!seen[(size_t) l * (size_t) E + (size_t) e]) ranked.emplace_back((int32_t) l, (int32_t) e);
    }
    // HomeAI patch B004: BASALT_HELPER_ALL=1 offers EVERY expert, also those the main card holds now, so that an expert the main card
    // later drops still has a helper copy and never falls to the CPU pool (needs helper memory for all of them: 8 slices on 8 dies).
    const bool offer_all = [] { const char* v = std::getenv("BASALT_HELPER_ALL"); return v && v[0] == '1'; }();
    std::vector<uint8_t> claimed((size_t) L * (size_t) E, 0);
    c.held.assign((size_t) L * (size_t) E, 0);
    const auto t0 = Clock::now();
    int64_t blobs = 0;
    for (int r = 0; r < c.n; ++r) {
        Chan& ch = c.ch[r];
        Hdr* h = ch.h();
        int32_t* ints = ch.ints();
        int64_t n = 0;
        for (const auto& pr : ranked) {
            if (pr.first < 0 || pr.first >= L || pr.second < 0 || pr.second >= E) continue;
            if (!offer_all && d.host_res != nullptr && d.host_res[(size_t) pr.first * (size_t) E + (size_t) pr.second] >= 0) continue;
            ints[2 * n] = pr.first; ints[2 * n + 1] = pr.second; ++n;
        }
        std::memcpy(ints + 2 * n, claimed.data(), claimed.size());
        h->a[0] = L * E; h->a[1] = L; h->a[2] = E; h->a[3] = 1; h->a[4] = n; h->a[5] = (int64_t) claimed.size();
        auto on_blob = [&](Chan& bc) {
            Hdr* bh = bc.h();
            const int64_t l = bh->a[10], e = bh->a[11];
            const uint8_t* b = (l >= 0 && l < L && e >= 0 && e < E) ? d.src->blob(l, e) : nullptr;
            const uint64_t bytes = b ? lay.blob_size(l, e) : 0;
            if (b && bytes <= kSize - kBlob) { std::memcpy(bc.blob(), b, (size_t) bytes); bh->a[12] = (int64_t) bytes; ++blobs; }
            else bh->a[12] = 0;
        };
        post(ch, OP_OPEN);
        if (!wait_all(&ch, 1, 300, err, on_blob)) return false;
        const int64_t held = h->a[0];
        const int slice = (int) h->a[1];
        if (c.n > 1 && slice != r) {
            err = "the helpers are not in sliced mode (start the helper server with STRATA_REMOTE_Q8P=1 STRATA_REMOTE_Q8S=" + std::to_string(c.n) + ")";
            return false;
        }
        std::vector<uint8_t> mine((size_t) L * (size_t) E, 0);
        for (int64_t i = 0; i < held; ++i) mine[(size_t) ints[2 * i] * (size_t) E + (size_t) ints[2 * i + 1]] = 1;
        std::memcpy(claimed.data(), ints + 2 * held, claimed.size());
        if (r == 0) c.held = mine;
        else for (size_t i = 0; i < mine.size(); ++i) c.held[i] = c.held[i] && mine[i];   // an entry goes to the helpers only when every slice is there
        basalt::log::info("basalt helper", "helper %d: %lld experts, %.2f GiB, slice %d", r, (long long) held, h->d[0], slice);
    }
    c.layer_any.assign((size_t) L, 0);
    int64_t total = 0;
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < E; ++e)
            if (c.held[(size_t) l * (size_t) E + (size_t) e]) { c.layer_any[(size_t) l] = 1; ++total; }
    c.n_layers = L; c.n_expert = E;
    c.acc.assign((size_t) kMaxEntries * 2048, 0.f);
    basalt::log::info("basalt helper", "HomeAI patch B001: %d helper GPU(s) in another process (tag %s) hold %lld of %lld experts (%zu ranked pairs from %s); "
                      "%lld blobs sent in %.1f s; rows per window %d%s",
                      c.n, tag(), (long long) total, (long long) (L * E), n_prof, prof && prof[0] ? prof : "no profile", (long long) blobs,
                      std::chrono::duration<double>(Clock::now() - t0).count(), c.max_t, c.check ? "; SELF-CHECK on (the CPU's rows are kept)" : "");
    return total > 0;
}

static void fail(ExpertDispatch& d, const std::string& err, const char* what) {
    basalt::log::error("basalt helper", "%s (layer %lld)", err.c_str(), (long long) d.layers);
    d.failed = true;
    d.fail = what;
    d.fail_layer = d.layers;
}

static void log_stats(Client& c) {
    const auto now = Clock::now();
    if (now - c.last_log < std::chrono::seconds(30) || c.windows == 0) return;
    c.last_log = now;
    char hist[256];
    int at = 0;
    for (int t = 1; t <= kMaxT + 1 && at < 230; ++t)
        if (c.hist[t]) at += std::snprintf(hist + at, sizeof hist - (size_t) at, " %s%d:%lld", t > kMaxT ? ">" : "", t > kMaxT ? kMaxT : t, (long long) c.hist[t]);
    hist[at] = 0;
    basalt::log::info("basalt helper", "%lld windows used the helpers: %.1f entries each (%.1f CPU-share entries were candidates), %lld wider than %d rows; "
                      "host ms per window: begin %.3f, finish wait %.3f; window rows%s",
                      (long long) c.windows, (double) c.entries / (double) c.windows, (double) c.cpu_candidates / (double) c.windows, (long long) c.wide, c.max_t,
                      c.ms_begin / (double) c.windows, c.ms_finish / (double) c.windows, hist);
    if (c.check)
        basalt::log::info("basalt helper", "self-check: %lld rows compared, max |helper - cpu| %.3g, max relative (to the row's largest value) %.3g, %lld rows over 1e-3",
                          (long long) c.chk_rows, c.chk_max_abs, c.chk_max_rel, (long long) c.chk_bad);
}

/// Sends the helper's share of this window. True when a helper window is in flight (finish() must then be called).
static bool begin(ExpertDispatch& d, const float* x, const int32_t* ids, int64_t n_tok, int64_t k, int32_t* kind, int64_t H) {
    if (!tag()) return false;
    Client& c = g;
    if (c.tried && !c.on) return false;
    if (c.busy.test_and_set(std::memory_order_acquire)) return false;   // another thread's window is with the helpers: this one stays on the CPU
    bool keep = false;
    struct Release { Client& c; bool& keep; ~Release() { if (!keep) c.busy.clear(std::memory_order_release); } } release{c, keep};
    if (!c.tried) {
        c.tried = true;
        std::string err;
        c.on = open(c, d, err);
        if (!c.on) { basalt::log::warn("basalt helper", "BASALT_HELPER_IPC is set but the helpers are not used: %s", err.c_str()); return false; }
    }
    const int64_t layer = d.layers;
    if (k != 8 || H != 2048 || layer < 0 || layer >= c.n_layers || !c.layer_any[(size_t) layer]) return false;
    const int64_t nt = std::min<int64_t>(n_tok, c.max_t), n = nt * k;
    const uint8_t* held = c.held.data() + (size_t) layer * (size_t) c.n_expert;
    int64_t want = 0, cand = 0;
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids[i];
        cand += kind[i] < 0;
        c.hk[i] = (kind[i] < 0 && e >= 0 && e < c.n_expert && held[e]) ? -1 : 0;
        want += c.hk[i] == -1;
    }
    if (want < c.min_entries) return false;
    const auto t0 = Clock::now();
    for (int r = 0; r < c.n; ++r) {
        Chan& ch = c.ch[r];
        Hdr* h = ch.h();
        std::memcpy(ch.flt(), x, (size_t) nt * (size_t) H * sizeof(float));
        int32_t* ints = ch.ints();
        std::memcpy(ints, ids, (size_t) n * 4);
        std::memcpy(ints + n, c.hk, (size_t) n * 4);
        h->a[0] = layer; h->a[1] = nt; h->a[2] = k; h->a[3] = 1; h->a[4] = 0;
        post(ch, OP_BEGIN);
    }
    std::string err;
    if (!wait_all(c.ch, c.n, 60, err, no_blob)) { fail(d, err, "the helper process could not start its experts"); return false; }
    int64_t got = 0;
    for (int r = 0; r < c.n; ++r) {
        const uint8_t* ow = (const uint8_t*) c.ch[r].ints();
        if (r == 0) {
            std::memcpy(c.owned, ow, (size_t) n);
            for (int64_t i = 0; i < n; ++i) got += c.owned[i] != 0;
        } else if (std::memcmp(c.owned, ow, (size_t) n) != 0) {
            fail(d, "the helpers disagree on the entries they take", "the helper process's slices disagree");
            return false;
        }
        if (got > 0 && c.ch[r].h()->a[0] == 0) { fail(d, "a helper took entries but launched nothing", "the helper process launched nothing"); return false; }
    }
    for (int64_t i = 0; i < n; ++i)
        if (c.owned[i] && c.hk[i] != -1) { fail(d, "a helper took an entry it was not offered", "the helper process took a foreign entry"); return false; }
    if (got == 0) return false;
    if (!c.check)
        for (int64_t i = 0; i < n; ++i) if (c.owned[i]) kind[i] = kHelperKind;
    c.win_n = n;
    c.ms_begin += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    ++c.windows; c.entries += got; c.cpu_candidates += cand; c.wide += n_tok > c.max_t;
    ++c.hist[n_tok > kMaxT ? kMaxT + 1 : n_tok];
    keep = true;
    return true;
}

/// Waits for the helpers and writes their rows (the sum of the slices' partial rows) into `out`.
static bool finish(ExpertDispatch& d, float* out, int64_t H) {
    Client& c = g;
    struct Release { Client& c; ~Release() { c.busy.clear(std::memory_order_release); } } release{c};
    const auto t0 = Clock::now();
    for (int r = 0; r < c.n; ++r) post(c.ch[r], OP_FINISH);
    std::string err;
    if (!wait_all(c.ch, c.n, 60, err, no_blob)) { fail(d, err, "the helper process's experts failed"); return false; }
    const int64_t n = c.win_n;
    for (int64_t i = 0; i < n; ++i) if (c.owned[i]) std::memset(c.acc.data() + (size_t) i * (size_t) H, 0, (size_t) H * sizeof(float));
    for (int r = 0; r < c.n; ++r) {
        const int64_t rows = c.ch[r].h()->a[0];
        const int32_t* orow = c.ch[r].ints();
        const float* data = c.ch[r].flt();
        for (int64_t j = 0; j < rows; ++j) {
            const int64_t i = orow[j];
            if (i < 0 || i >= n || !c.owned[i]) { fail(d, "a helper returned a row it does not own", "the helper process returned a foreign row"); return false; }
            float* a = c.acc.data() + (size_t) i * (size_t) H;
            const float* p = data + (size_t) j * (size_t) H;
            for (int64_t q = 0; q < H; ++q) a[q] += p[q];
        }
    }
    for (int64_t i = 0; i < n; ++i) {
        if (!c.owned[i]) continue;
        const float* a = c.acc.data() + (size_t) i * (size_t) H;
        float* o = out + (size_t) i * (size_t) H;
        if (!c.check) { std::memcpy(o, a, (size_t) H * sizeof(float)); continue; }
        double max_abs = 0, max_ref = 0;
        for (int64_t q = 0; q < H; ++q) {
            max_abs = std::max(max_abs, (double) std::fabs(a[q] - o[q]));
            max_ref = std::max(max_ref, (double) std::fabs(o[q]));
        }
        const double rel = max_ref > 0 ? max_abs / max_ref : (max_abs > 0 ? 1.0 : 0.0);
        c.chk_max_abs = std::max(c.chk_max_abs, max_abs);
        c.chk_max_rel = std::max(c.chk_max_rel, rel);
        ++c.chk_rows;
        c.chk_bad += rel > 1e-3;
    }
    c.ms_finish += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if ((c.windows & 1023) == 0) log_stats(c);
    return true;
}
}   // namespace basalt::core::hipc

namespace basalt::core {
/// HomeAI patch B003: fill the helpers at model load (called from load/token_path.cpp once the residency table exists) instead of at the
/// first decode window, so the first request does not wait for it (about 22 s for Q8).
void helper_ipc_warm(ExpertDispatch& d) {
    if (!hipc::tag()) return;
    hipc::Client& c = hipc::g;
    if (c.tried || c.busy.test_and_set(std::memory_order_acquire)) return;
    c.tried = true;
    std::string err;
    c.on = hipc::open(c, d, err);
    if (!c.on) basalt::log::warn("basalt helper", "BASALT_HELPER_IPC is set but the helpers are not used: %s", err.c_str());
    c.busy.clear(std::memory_order_release);
}
}   // namespace basalt::core
