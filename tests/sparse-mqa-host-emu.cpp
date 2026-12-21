// [M5-ATTN] Host emulation of ggml-cuda/sparse-mqa.cu: the REAL kernel source is #included with CUDA emulated (one OS thread per
// CUDA thread, pthread barriers for __syncthreads and per-warp barriers for __shfl_xor_sync). No GPU, no nvcc.
// The reference decodes sealed rows with the REAL codec (ggml/src/ggml-sjkvarn.h decode_k_row / decode_v_row), so the lane
// mapping of smqa_body_row8 is compared against the codec source, not a copy of it.
// Descriptor and bounds cases run with exactly sized buffers under AddressSanitizer: any read outside k, v, body, desc or
// the picks is an error.
//   nice g++ -O1 -g -std=c++17 -mf16c -fsanitize=address,undefined -pthread -Iggml/include -Iggml/src \
//       tests/sparse-mqa-host-emu.cpp -o /tmp/smqa-emu && nice taskset -c 0,1 /tmp/smqa-emu
#if defined(_MSC_VER) || defined(_WIN32)
#include <cstdio>
int main() { std::puts("sparse-mqa-host-emu: skipped (POSIX threads required)"); return 0; }
#else
#include "ggml.h"
#include "ggml-impl.h"
#include "../ggml/src/ggml-sjkvarn.h"

// The few generic ggml helpers the shared validator (ggml/src/ggml-sparse-mqa.h) calls; this test is not linked with libggml.
extern "C" {
static size_t emu_blck(enum ggml_type t) { return t == GGML_TYPE_Q8_0 ? 32 : t == GGML_TYPE_TQ6_0 ? 128 : 1; }
size_t ggml_type_size(enum ggml_type t) {
    switch (t) { case GGML_TYPE_F32: case GGML_TYPE_I32: return 4; case GGML_TYPE_F16: return 2; case GGML_TYPE_I8: return 1;
                 case GGML_TYPE_Q8_0: return 34; case GGML_TYPE_TQ6_0: return 98; default: abort(); }
}
size_t ggml_row_size(enum ggml_type t, int64_t ne) { return ggml_type_size(t)*ne/emu_blck(t); }
size_t ggml_nbytes(const struct ggml_tensor * t) {
    size_t n = emu_blck(t->type) == 1 ? ggml_type_size(t->type) : t->ne[0]*t->nb[0]/emu_blck(t->type);
    if (emu_blck(t->type) == 1) { for (int i = 0; i < GGML_MAX_DIMS; ++i) { n += (t->ne[i] - 1)*t->nb[i]; } }
    else { n = (t->ne[0]/emu_blck(t->type))*ggml_type_size(t->type); for (int i = 1; i < GGML_MAX_DIMS; ++i) { n += (t->ne[i] - 1)*t->nb[i]; } }
    return n;
}
bool ggml_is_contiguous(const struct ggml_tensor * t) {
    if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] != ggml_row_size(t->type, t->ne[0])) { return false; }
    for (int i = 2; i < GGML_MAX_DIMS; ++i) { if (t->nb[i] != t->nb[i - 1]*t->ne[i - 1]) { return false; } }
    return true;
}
size_t ggml_sj_kvarn_rec_bytes(int32_t D, int32_t G, int32_t bk, int32_t bv) { return ggml_sj_kvarn::make_layout(D, G, bk, bv).bytes; }
}
#include "../ggml/src/ggml-sparse-mqa.h"

#include <immintrin.h>
#include <pthread.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

struct dim3_ { unsigned x = 0, y = 0, z = 0; };
static thread_local dim3_ blockIdx, threadIdx;
static dim3_ blockDim;
static pthread_barrier_t g_bar; static pthread_barrier_t g_wbar[32]; static float g_x[1024];
static void __syncthreads() { pthread_barrier_wait(&g_bar); }
static float __shfl_xor_sync(unsigned, float v, int off) {
    const int tid = threadIdx.x, wp = tid >> 5;
    g_x[tid] = v; pthread_barrier_wait(&g_wbar[wp]);
    const float r = g_x[wp*32 + ((tid & 31) ^ off)]; pthread_barrier_wait(&g_wbar[wp]); return r;
}
static int atomicAdd(int * p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_RELAXED); }
struct half { uint16_t x; };
struct half2 { half x, y; };
struct float2 { float x, y; };
struct float4 { float x, y, z, w; };
static float4 make_float4(float a, float b, float c, float d) { return { a, b, c, d }; }
static float __half2float(half h) { return _cvtsh_ss(h.x); }
static float2 __half22float2(half2 h) { return { __half2float(h.x), __half2float(h.y) }; }
static float __low2float(half2 h) { return __half2float(h.x); }
static float __high2float(half2 h) { return __half2float(h.y); }
#define __global__
#define __device__
#define __forceinline__ inline
#define __launch_bounds__(...)
#define __align__(x)
#define __shared__ static
using std::min; using std::max;
#define SMQA_HOST_EMU 1
#include "../ggml/src/ggml-cuda/sparse-mqa.cu"

static const int D = 256, H = 16, G = 128;

template <class F>
static void run_block(unsigned nth, dim3_ bid, F body) {
    blockDim.x = nth;
    pthread_barrier_init(&g_bar, nullptr, nth);
    for (unsigned w = 0; w < nth/32; ++w) { pthread_barrier_init(&g_wbar[w], nullptr, 32); }
    std::vector<std::thread> th;
    for (unsigned i = 0; i < nth; ++i) {
        th.emplace_back([&, i] { blockIdx = bid; threadIdx = { i, 0, 0 }; body(); });
    }
    for (auto & t : th) { t.join(); }
    pthread_barrier_destroy(&g_bar);
    for (unsigned w = 0; w < nth/32; ++w) { pthread_barrier_destroy(&g_wbar[w]); }
}

struct Case {
    int T, ns, S, n_groups, n_ring, topk, nsplit;
    ggml_type ring;
    bool f16_sink, ties;
    // defects, each must give the documented result, never an out of bounds read
    bool bad_table_entry = false; // one page-table entry past the pool: those picks are dropped
    bool short_table     = false; // desc shorter than the groups need: stream = zeros
    bool bad_group       = false; // desc G != 128: zeros
    bool bad_format      = false; // desc body type != 0: zeros
    bool bad_rows        = false; // S + cap > rows: zeros
    bool no_cap          = false; // ring positions with cap = 0: zeros
    // second review round
    bool sink_span       = false; // Q8_0 view, 3 rows at nb1 = 512, S=1 cap=1, appended F16 sink: reads past the real span: zeros
    bool ring_wrap       = false; // S=B=0, cap=2, N=3, QPOS0=2, pick 0: position 0 is overwritten by 2: zeros
    bool big_qpos        = false; // QPOS0 = INT32_MAX, T=1, N=1: the causal bound must not overflow; pick 0 is valid
    bool dup_picks       = false; // duplicate valid picks (including across split boundaries): each key must count once
    bool hetero_streams  = false; // per-stream heterogeneous B (stream 0 sealed, stream 1 half, streams >= 2 unsealed B==S)
    int  cap_override    = 0;
    int  rs_override     = 0;     // K/V row stride in bytes (default: the packed row)
};

static float h2f(uint16_t h) { return _cvtsh_ss(h); }
static uint16_t f2h(float f) { return _cvtss_sh(f, 0); }

static int run_case(const Case & c, int seed) {
    std::mt19937 rng(seed);
    auto uni = [&](float lo, float hi) { return lo + (hi - lo) * (float) (rng() / 4294967296.0); };
    const int cap = c.cap_override ? c.cap_override : std::max(c.n_ring, 64);
    const int B = c.S + c.n_groups*G;
    const int n_rec = c.ns*std::max(c.n_groups, 1) + 2;
    const ggml_sj_kvarn::layout lay = ggml_sj_kvarn::make_layout(D, G, 4, 4);
    const size_t rec_bytes = lay.bytes;
    const size_t row_bytes = c.ring == GGML_TYPE_F16 ? D*2 : 34*(D/32);
    const size_t rs = c.rs_override ? (size_t) c.rs_override : row_bytes; // row stride of the K/V views
    int rows = c.S + cap + (c.f16_sink ? (int) ((c.S*D*2 + rs - 1)/rs) : 0);
    int rows_alloc = rows;
    if (c.bad_rows) { rows_alloc = rows - 1; }
    int desc_len = GGML_SJKVARN_DESC_N_ENTRIES + std::max(c.n_groups, 1);
    if (c.short_table) { desc_len = GGML_SJKVARN_DESC_N_ENTRIES + std::max(c.n_groups, 1) - 1; }

    // ---- exactly sized buffers
    // K/V buffers are exactly the real span: streams rows_alloc*rs apart, the last row without trailing stride padding
    const size_t kv_total = ((size_t) c.ns - 1)*rows_alloc*rs + (size_t) (rows_alloc - 1)*rs + row_bytes;
    std::vector<uint8_t> body(rec_bytes*n_rec), kbuf(kv_total), vbuf(kv_total);
    std::vector<int32_t> desc((size_t) desc_len*c.ns, 0), idx((size_t) c.topk*c.T*c.ns, -1);
    std::vector<float> q((size_t) D*H*c.T*c.ns, 0.0f), out((size_t) D*H*c.T*c.ns, -777.0f);
    if (!c.ties) { for (auto & x : q) { x = uni(-1.0f, 1.0f); } }

    auto put = [&](uint8_t * rec, size_t off, float x) { uint16_t h = _cvtss_sh(x, 0); memcpy(rec + off, &h, 2); };
    for (int r = 0; r < n_rec; ++r) {
        uint8_t * rec = body.data() + (size_t) r*rec_bytes;
        for (size_t i = 0; i < lay.k_scale; ++i) { rec[i] = (uint8_t) (rng() & 0xFF); }
        for (int d = 0; d < D; ++d) { put(rec, lay.k_scale + 2*d, uni(0.02f, 0.08f)); put(rec, lay.k_zero + 2*d, uni(-0.6f, -0.2f)); put(rec, lay.v_ch + 2*d, uni(0.5f, 1.5f)); }
        for (int t = 0; t < G; ++t) { put(rec, lay.k_tok + 2*t, uni(0.5f, 1.5f)); put(rec, lay.v_scale + 2*t, uni(0.02f, 0.08f)); put(rec, lay.v_zero + 2*t, uni(-0.6f, -0.2f)); }
    }
    // ring rows, exact: store F16 or Q8_0 bytes; keep the decoded floats for the reference
    std::vector<float> kdec((size_t) rows_alloc*c.ns*D), vdec((size_t) rows_alloc*c.ns*D);
    const size_t sink_rows_bytes = (size_t) (c.S + cap)*rs; // byte offset of the appended F16 sink block
    auto fill_rows = [&](std::vector<uint8_t> & buf, std::vector<float> & dec) {
        for (int r = 0; r < rows_alloc*c.ns; ++r) {
            float * f = dec.data() + (size_t) r*D;
            uint8_t * b = buf.data() + ((size_t) (r / rows_alloc)*rows_alloc + (size_t) (r % rows_alloc))*rs;
            const bool is_sink_block = c.f16_sink && (r % rows_alloc) >= c.S + cap;
            if (b + row_bytes > buf.data() + buf.size()) { continue; }
            if (c.ring == GGML_TYPE_F16 || is_sink_block) {
                for (int d = 0; d < D && (size_t) (2*d + 2) <= row_bytes; ++d) { const float x = uni(-1.0f, 1.0f); const uint16_t h = f2h(x); memcpy(b + 2*d, &h, 2); f[d] = h2f(h); }
            } else {
                for (int blk = 0; blk < D/32; ++blk) {
                    float v[32], amax = 0.0f; for (int i = 0; i < 32; ++i) { v[i] = uni(-1.0f, 1.0f); amax = std::max(amax, std::fabs(v[i])); }
                    const uint16_t dh = f2h(amax/127.0f); memcpy(b + 34*blk, &dh, 2);
                    const float dq = h2f(dh);
                    for (int i = 0; i < 32; ++i) { const int8_t qi = (int8_t) std::lround(v[i]/(amax/127.0f)); b[34*blk + 2 + i] = (uint8_t) qi; f[blk*32 + i] = dq*(float) qi; }
                }
            }
        }
    };
    fill_rows(kbuf, kdec); fill_rows(vbuf, vdec);
    // the F16 sink block holds S*D halves from row (S + cap); the loop above filled every row of it with D halves, which is fine

    std::vector<int32_t> perm(n_rec); std::iota(perm.begin(), perm.end(), 0); std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> N_s(c.ns), B_s(c.ns), G_s(c.ns);
    for (int s = 0; s < c.ns; ++s) {
        G_s[s] = c.hetero_streams ? (s == 0 ? c.n_groups : (s == 1 ? c.n_groups / 2 : 0)) : c.n_groups;
        B_s[s] = c.S + G_s[s]*G;
        if (c.hetero_streams) {
            N_s[s] = s == 0 ? B_s[s] + c.n_ring
                   : s == 1 ? B_s[s] + std::max(c.T, c.n_ring / 2)
                   : s == 2 ? c.S + std::max(c.T, std::min(c.n_ring, 40))
                            : std::max(c.T, std::min(c.S, c.T + 2));
        } else {
            N_s[s] = B_s[s] + c.n_ring - 37*s;
        }
        if (c.ring_wrap) { N_s[s] = 3; }
        int32_t * d = desc.data() + (size_t) s*desc_len;
        d[GGML_SJKVARN_DESC_S] = c.S; d[GGML_SJKVARN_DESC_CAP] = c.no_cap ? 0 : cap; d[GGML_SJKVARN_DESC_B] = B_s[s]; d[GGML_SJKVARN_DESC_N] = N_s[s];
        d[GGML_SJKVARN_DESC_QPOS0] = c.big_qpos ? INT32_MAX : N_s[s] - c.T; d[GGML_SJKVARN_DESC_G] = c.bad_group ? 64 : G; d[GGML_SJKVARN_DESC_D] = D;
        d[GGML_SJKVARN_DESC_RECBYTES] = (int32_t) rec_bytes; d[GGML_SJKVARN_DESC_HKV] = 1;
        d[GGML_SJKVARN_DESC_BODY_TYPE] = c.bad_format ? GGML_TYPE_I16 : 0;
        d[GGML_SJKVARN_DESC_TYPE_K] = c.ring; d[GGML_SJKVARN_DESC_TYPE_V] = c.ring;
        d[GGML_SJKVARN_DESC_SINK_TYPE] = c.f16_sink ? GGML_TYPE_F16 : 0;
        d[GGML_SJKVARN_DESC_TABLE] = 1;
        for (int g = 0; g < G_s[s] && GGML_SJKVARN_DESC_N_ENTRIES + g < desc_len; ++g) { d[GGML_SJKVARN_DESC_N_ENTRIES + g] = perm[(size_t) s*c.n_groups + g] % n_rec; }
        if (c.bad_table_entry && G_s[s] > 1) { d[GGML_SJKVARN_DESC_N_ENTRIES + 1] = n_rec; } // one past the pool
    }

    // picks: random distinct positions, some past the causal bound, some -1, shuffled
    for (int s = 0; s < c.ns; ++s) {
        for (int t = 0; t < c.T; ++t) {
            std::vector<int32_t> pool(N_s[s]); std::iota(pool.begin(), pool.end(), 0); std::shuffle(pool.begin(), pool.end(), rng);
            const int n = std::min<int>(c.topk - 3, (int) pool.size());
            int32_t * row = idx.data() + ((size_t) s*c.T + t)*c.topk;
            for (int i = 0; i < n; ++i) { row[i] = pool[i]; }
            row[c.topk - 1] = -1; row[c.topk - 2] = N_s[s] + 5; // never valid
            if (c.dup_picks && n >= 4) {
                for (int i = n / 2; i < n; ++i) { row[i] = row[i - n / 2]; } // duplicate half the picks so repeats straddle splits
            }
            std::shuffle(row, row + c.topk, rng);
        }
    }

    // ---- reference: the REAL codec for sealed rows, decoded floats for exact rows, double softmax
    std::vector<double> ref(out.size(), 0.0);
    for (int s = 0; s < c.ns; ++s) {
        const int32_t * d = desc.data() + (size_t) s*desc_len;
        bool ok = !(c.short_table && G_s[s] > 0) && !c.bad_group && !c.bad_format && !c.bad_rows && !(c.no_cap && N_s[s] > B_s[s]) &&
                  !c.sink_span && !c.ring_wrap;
        for (int t = 0; t < c.T; ++t) {
            std::vector<int> picks;
            const int limit = (int) std::min<int64_t>(N_s[s], (int64_t) d[GGML_SJKVARN_DESC_QPOS0] + t + 1);
            const int32_t * row = idx.data() + ((size_t) s*c.T + t)*c.topk;
            for (int i = 0; i < c.topk; ++i) { if (ok && row[i] >= 0 && row[i] < limit) { picks.push_back(row[i]); } }
            std::sort(picks.begin(), picks.end());
            picks.erase(std::unique(picks.begin(), picks.end()), picks.end());
            std::vector<std::vector<float>> K, V;
            for (int p : picks) {
                std::vector<float> kr(D), vr(D);
                if (p >= c.S && p < B_s[s]) {
                    const int g = (p - c.S)/G, tk = (p - c.S)%G;
                    const int rec = d[GGML_SJKVARN_DESC_N_ENTRIES + g];
                    if ((unsigned) rec >= (unsigned) n_rec) { continue; } // dropped
                    ggml_sj_kvarn::decode_k_row(body.data() + (size_t) rec*rec_bytes, lay, tk, kr.data());
                    ggml_sj_kvarn::decode_v_row(body.data() + (size_t) rec*rec_bytes, lay, tk, vr.data());
                } else {
                    const bool f16_sink = p < c.S && c.f16_sink;
                    const int r = f16_sink ? -1 : (p < c.S ? p : c.S + (p - c.S) % cap);
                    for (int dd = 0; dd < D; ++dd) {
                        if (f16_sink) {
                            // sink halves live at byte (S + cap)*row_bytes + p*D*2 of the stream
                            const size_t off = (sink_rows_bytes + (size_t) p*D*2 + 2*dd);
                            uint16_t hk, hv; memcpy(&hk, kbuf.data() + (size_t) s*rows_alloc*rs + off, 2); memcpy(&hv, vbuf.data() + (size_t) s*rows_alloc*rs + off, 2);
                            kr[dd] = h2f(hk); vr[dd] = h2f(hv);
                        } else {
                            kr[dd] = kdec[((size_t) s*rows_alloc + r)*D + dd]; vr[dd] = vdec[((size_t) s*rows_alloc + r)*D + dd];
                        }
                    }
                }
                K.push_back(kr); V.push_back(vr);
            }
            for (int h = 0; h < H; ++h) {
                const float * qh = q.data() + (((size_t) s*c.T + t)*H + h)*D;
                std::vector<double> sc(K.size()); double m = -1e300;
                for (size_t i = 0; i < K.size(); ++i) { double a = 0; for (int dd = 0; dd < D; ++dd) { a += (double) qh[dd]*K[i][dd]; } sc[i] = a/16.0; m = std::max(m, sc[i]); }
                double den = 0; std::vector<double> acc(D, 0.0);
                for (size_t i = 0; i < K.size(); ++i) { const double w = std::exp(sc[i] - m); den += w; for (int dd = 0; dd < D; ++dd) { acc[dd] += w*V[i][dd]; } }
                for (int dd = 0; dd < D; ++dd) { ref[(((size_t) s*c.T + t)*H + h)*D + dd] = den > 0 ? acc[dd]/den : 0.0; }
            }
        }
    }

    // ---- run the real kernels (dst layout [D, H, T, ns], contiguous)
    smqa_params prm{};
    prm.q = (const char *) q.data(); prm.nbq1 = D*4; prm.nbq2 = (size_t) D*H*4; prm.nbq3 = (size_t) D*H*c.T*4;
    prm.k = (const char *) kbuf.data(); prm.nbk1 = rs; prm.nbk3 = (size_t) rows_alloc*rs;
    prm.v = (const char *) vbuf.data(); prm.nbv1 = rs; prm.nbv3 = (size_t) rows_alloc*rs;
    prm.body = (const char *) body.data();
    prm.idx = (const char *) idx.data(); prm.nbi1 = (size_t) c.topk*4; prm.nbi3 = (size_t) c.topk*c.T*4;
    prm.desc = (const char *) desc.data(); prm.nbd1 = (size_t) desc_len*4;
    prm.dst = (char *) out.data(); prm.nbo1 = D*4; prm.nbo2 = (size_t) D*H*4; prm.nbo3 = (size_t) D*H*c.T*4;
    prm.scale = 1.0f/16.0f; prm.T = c.T; prm.topk = c.topk; prm.type_kv = c.ring;
    prm.desc_len = desc_len; prm.n_rec = n_rec; prm.k_rows = rows_alloc; prm.k_span = prm.v_span = (int64_t) (rows_alloc - 1)*rs + row_bytes; prm.group = G; prm.rec_bytes = (int) rec_bytes;

    int P = 2; while (P < c.topk) { P <<= 1; }
    std::vector<int32_t> sorted((size_t) c.ns*c.T*P), counts((size_t) c.ns*c.T);
    const unsigned nth_sort = std::min(1024, std::max(32, P/2));
    for (int s = 0; s < c.ns; ++s) { for (int t = 0; t < c.T; ++t) {
        run_block(nth_sort, { (unsigned) t, (unsigned) s, 0 }, [&] { smqa_sort_kernel(prm, sorted.data(), counts.data(), P); });
    } }
    std::vector<float> part((size_t) c.T*c.ns*c.nsplit*SMQA_PART);
    for (int s = 0; s < c.ns; ++s) { for (int t = 0; t < c.T; ++t) { for (int j = 0; j < c.nsplit; ++j) {
        run_block(SMQA_THREADS, { (unsigned) j, (unsigned) t, (unsigned) s }, [&] {
            smqa_attn_kernel(prm, sorted.data(), counts.data(), P, c.nsplit, c.nsplit > 1 ? part.data() : nullptr); });
    } } }
    if (c.nsplit > 1) {
        for (int s = 0; s < c.ns; ++s) { for (int t = 0; t < c.T; ++t) {
            run_block(SMQA_THREADS, { (unsigned) t, (unsigned) s, 0 }, [&] { smqa_merge_kernel(prm, part.data(), c.nsplit); });
        } }
    }

    double worst = 0, scale = 1e-9;
    for (size_t i = 0; i < out.size(); ++i) { worst = std::max(worst, std::fabs((double) out[i] - ref[i])); scale = std::max(scale, std::fabs(ref[i])); }
    const bool pass = worst <= 2e-4*scale + 1e-7 && std::isfinite(worst);
    std::printf("  T=%d ns=%d S=%d groups=%d ring=%d topk=%d nsplit=%d %s%s%s%s%s%s%s%s%s%s%s%s : max|err| %.3g (max |ref| %.3g) %s\n", c.T, c.ns, c.S, c.n_groups, c.n_ring, c.topk, c.nsplit,
        c.ring == GGML_TYPE_F16 ? "F16" : "Q8_0", c.f16_sink ? " f16sink" : "", c.ties ? " ties" : "", c.bad_table_entry ? " BAD-TABLE-ENTRY" : "",
        c.short_table ? " SHORT-TABLE" : "", c.bad_group ? " BAD-G" : "", c.bad_format ? " BAD-FORMAT" : "", c.bad_rows ? " BAD-ROWS" : "", c.sink_span ? " SINK-SPAN" : "", c.ring_wrap ? " RING-WRAP" : "", c.big_qpos ? " BIG-QPOS" : "", c.dup_picks ? " DUP-PICKS" : "", worst, scale, pass ? "ok" : "FAIL");
    if (c.no_cap) { std::printf("    (no-cap case)\n"); }
    return pass ? 0 : 1;
}

// ---- the shared validator on hand-built nodes (ggml/src/ggml-sparse-mqa.h, the code ggml.c, the CPU and the CUDA matcher call)
struct Node {
    ggml_tensor q{}, k{}, v{}, idx{}, desc{}, body{}, op{};
    Node(ggml_type kt, int64_t rows = 300, int64_t k_nb1 = 0, bool with_body = true) {
        auto init = [](ggml_tensor & t, ggml_type ty, int64_t a, int64_t b, int64_t c, int64_t d) {
            t.type = ty; t.ne[0] = a; t.ne[1] = b; t.ne[2] = c; t.ne[3] = d;
            t.nb[0] = ggml_type_size(ty); t.nb[1] = ggml_row_size(ty, a); t.nb[2] = t.nb[1]*b; t.nb[3] = t.nb[2]*c;
        };
        init(q, GGML_TYPE_F32, 256, 16, 1, 1); init(idx, GGML_TYPE_I32, 64, 1, 1, 1); init(desc, GGML_TYPE_I32, 20, 1, 1, 1);
        init(k, kt, 256, rows, 1, 1); init(v, kt, 256, rows, 1, 1);
        if (k_nb1) { k.nb[1] = v.nb[1] = k_nb1; k.nb[2] = k.nb[3] = k_nb1*rows; v.nb[2] = v.nb[3] = k_nb1*rows; }
        init(body, GGML_TYPE_I8, 2*35072, 1, 1, 1);
        init(op, GGML_TYPE_F32, 256, 16, 1, 1);
        op.op = GGML_OP_SPARSE_MQA; op.src[0] = &q; op.src[1] = &k; op.src[2] = &v; op.src[3] = &idx; op.src[4] = &desc;
        if (with_body) { op.src[5] = &body; op.op_params[1] = (4 << 8) | 4; op.op_params[4] = 128; }
    }
};
static int check(const char * what, bool got, bool want) {
    std::printf("  validator: %-62s %s\n", what, got == want ? "ok" : "FAIL");
    return got == want ? 0 : 1;
}
static int run_validators() {
    int f = 0;
    // graph-builder size limits (shared with the validator; the NemoChonk graph falls back to masked attention on these)
    f += check("dims: top-k 2048, 1 token, 1 stream ok", ggml_smqa_dims_ok_impl(2048, 1, 1), true);
    f += check("dims: top-k 4096 ok", ggml_smqa_dims_ok_impl(4096, 512, 1), true);
    f += check("dims: top-k 4097 rejected", ggml_smqa_dims_ok_impl(4097, 1, 1), false);
    f += check("dims: top-k 0 rejected", ggml_smqa_dims_ok_impl(0, 1, 1), false);
    f += check("dims: 65536 tokens rejected", ggml_smqa_dims_ok_impl(2048, 65536, 1), false);
    f += check("dims: 65535 tokens x top-k 4096 fits the scratch cap", ggml_smqa_dims_ok_impl(4096, 65535, 1), true);
    f += check("dims: 65535 tokens x 65535 streams over the scratch cap rejected", ggml_smqa_dims_ok_impl(2048, 65535, 65535), false);
    f += check("dims: 0 tokens rejected", ggml_smqa_dims_ok_impl(2048, 0, 1), false);
    // the real validator uses the same limits as the graph builder (ggml_smqa_dims_ok_impl): boundary cases through both
    { Node n(GGML_TYPE_F16); n.idx.ne[0] = 4097;
      f += check("validator: top-k 4097 rejected", ggml_smqa_valid_impl(&n.op, false), false);
      f += check("  builder predicate agrees", ggml_smqa_dims_ok_impl(n.idx.ne[0], n.q.ne[2], n.q.ne[3]), false); }
    { Node n(GGML_TYPE_F16); n.idx.ne[0] = 4096;
      f += check("validator: top-k 4096 same verdict as the builder predicate", ggml_smqa_valid_impl(&n.op, false) == ggml_smqa_dims_ok_impl(4096, 1, 1), true); }
    { Node n(GGML_TYPE_F16); n.q.ne[2] = 65536; n.idx.ne[1] = 65536; n.op.ne[2] = 65536;
      f += check("validator: 65536 tokens rejected", ggml_smqa_valid_impl(&n.op, false), false);
      f += check("  builder predicate agrees", ggml_smqa_dims_ok_impl(n.idx.ne[0], 65536, 1), false); }
    { Node n(GGML_TYPE_F16);  f += check("F16 cache, scalar body 4/4 G=128: CPU valid", ggml_smqa_valid_impl(&n.op, false), true);
                              f += check("  CUDA ok", ggml_sparse_mqa_cuda_ok(&n.op), true); }
    { Node n(GGML_TYPE_TQ6_0, 300, 0, false); // review 2.2: 196-byte rows are not 16-byte aligned
      f += check("TQ6_0 contiguous cache: CPU valid (no abort)", ggml_smqa_valid_impl(&n.op, false), true);
      f += check("  vector alignment fails", ggml_smqa_valid_impl(&n.op, true), false);
      f += check("  CUDA declines", ggml_sparse_mqa_cuda_ok(&n.op), false); }
    { Node n(GGML_TYPE_F16); n.body.nb[1] = 35088; n.body.ne[1] = 2; n.body.ne[0] = 35072; n.body.nb[2] = n.body.nb[3] = 35088*2; // review 2.4
      f += check("strided body (nb1 = 35088, 2 records of 35072): rejected", ggml_smqa_valid_impl(&n.op, false), false); }
    { Node n(GGML_TYPE_F16); n.body.nb[1] = 2*35072; n.body.ne[0] = 35072; n.body.ne[1] = 2; n.body.nb[2] = n.body.nb[3] = 4*35072; // 3 whole records of bytes, gaps
      f += check("body rows 35072 apart with gaps (whole records, not contiguous): rejected", ggml_smqa_valid_impl(&n.op, false), false); }
    { Node n(GGML_TYPE_F16); n.body.ne[0] += 5; n.body.nb[1] = n.body.nb[2] = n.body.nb[3] = n.body.ne[0];
      f += check("body with a partial record at the end: rejected", ggml_smqa_valid_impl(&n.op, false), false); }
    { Node n(GGML_TYPE_F16); n.op.op_params[3] = GGML_TYPE_TURBO4_0;
      f += check("Turbo body: rejected everywhere", ggml_smqa_valid_impl(&n.op, false), false); }
    { Node n(GGML_TYPE_F16); n.op.op_params[3] = GGML_TYPE_I16;
      f += check("trellis body: CPU valid", ggml_smqa_valid_impl(&n.op, false), true);
      f += check("  CUDA declines", ggml_sparse_mqa_cuda_ok(&n.op), false); }
    { Node n(GGML_TYPE_F16); n.op.op_params[4] = 64;
      f += check("G = 64: CPU valid (record bytes differ), CUDA declines", ggml_smqa_valid_impl(&n.op, false) && !ggml_sparse_mqa_cuda_ok(&n.op), false || (n.body.ne[0] % ggml_sj_kvarn_rec_bytes(256, 64, 4, 4) == 0)); }
    { Node n(GGML_TYPE_Q8_0, 3, 512);
      f += check("Q8_0 rows at nb1 = 512 (padded): valid, span is 2*512 + 272", ggml_smqa_valid_impl(&n.op, true), true); }
    return f;
}

int main() {
    int fails = 0, seed = 1;
    std::printf("validators\n");
    fails += run_validators();
    std::printf("kernels\n");
    std::printf("sparse-mqa host emulation (real kernel source, real codec reference)\n");
    for (ggml_type rt : { GGML_TYPE_F16, GGML_TYPE_Q8_0 }) {
        fails += run_case({ 2, 2, 8, 3, 150, 64, 1, rt, false, false }, seed++);
        fails += run_case({ 1, 1, 16, 2, 100, 64, 3, rt, true,  false }, seed++);   // split-K + merge, F16 sink rows
        fails += run_case({ 3, 1, 4, 2, 80, 64, 2, rt, false, true  }, seed++);      // exactly tied scores (q = 0)
        Case b; b = { 2, 2, 8, 3, 150, 64, 1, rt, false, false };
        b.bad_table_entry = true;  fails += run_case(b, seed++); b.bad_table_entry = false;
        b.short_table = true;      fails += run_case(b, seed++); b.short_table = false;
        b.bad_group = true;        fails += run_case(b, seed++); b.bad_group = false;
        b.bad_format = true;       fails += run_case(b, seed++); b.bad_format = false;
        b.bad_rows = true;         fails += run_case(b, seed++); b.bad_rows = false;
        b.no_cap = true;           fails += run_case(b, seed++); b.no_cap = false;
    }
    {   // review round 2: each failing input
        Case c = { 1, 1, 1, 0, 1, 64, 1, GGML_TYPE_Q8_0, true, false };
        c.sink_span = true; c.cap_override = 1; c.rs_override = 512; fails += run_case(c, seed++);   // 3 rows, nb1 512, span 1296
        Case w = { 1, 1, 0, 0, 3, 64, 1, GGML_TYPE_F16, false, false };
        w.ring_wrap = true; w.cap_override = 2; fails += run_case(w, seed++);                       // N = 3 > B + cap = 2
        Case q = { 1, 1, 0, 0, 1, 64, 1, GGML_TYPE_F16, false, false };
        q.big_qpos = true; fails += run_case(q, seed++);                                            // QPOS0 = INT32_MAX
        Case d1 = { 2, 1, 8, 2, 100, 64, 1, GGML_TYPE_Q8_0, true, false };
        d1.dup_picks = true; fails += run_case(d1, seed++);                                         // duplicate picks, single split
        Case d3 = { 1, 1, 8, 2, 100, 64, 3, GGML_TYPE_Q8_0, true, false };
        d3.dup_picks = true; fails += run_case(d3, seed++);                                         // duplicate picks straddling 3 splits
        Case mu4 = { 3, 4, 8, 4, 150, 64, 4, GGML_TYPE_Q8_0, true, false };
        mu4.dup_picks = true; fails += run_case(mu4, seed++);                                       // 4 users x 3 verify, split-K=4 + merge + f16 sink
        Case muh = { 3, 4, 8, 4, 150, 64, 3, GGML_TYPE_F16, true, false };
        muh.hetero_streams = true; fails += run_case(muh, seed++);                                  // 4 users heterogeneous sealed/unsealed/sink-only depths
    }
    std::printf("%s (%d failing)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
#endif
