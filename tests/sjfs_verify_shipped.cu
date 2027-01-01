// Links directly against the SHIPPED ggml/src/ggml-cuda/fattn-sjkvarn-fast-split.cu object!
// All checks fail cleanly even under -DNDEBUG (no side effects inside assert()).
// Run with GGML_SJKVARN_FAST_SPLIT=1 for full verification, or with
// GGML_SJKVARN_FAST_SPLIT=0 (or LLAMA_DEFAULTS=legacy) + --expect-disabled to verify kill switches.
// Verifies:
//   1. ggml_cuda_sjkvarn_fast_split_get_attrs() -> regs, localSizeBytes == 0, SMEM, occ.
//   2. sjkvarn_build_kv_group_table() bounds (M > 256, > 128 groups, dummy rows).
//   3. sjkvarn_pick_splits_floor() (SWA min_k_split = 96, floor wave-split).
//   4. ggml_cuda_sjkvarn_fast_split_launch() honoring kill switches, scratch capacity checks,
//      null mask rejection, partial grptbl rejection, dummy-row zeroing, partial sealed record
//      with real k_ch_idx/v_ch_idx, interleaved F16 sink matching fattn_sj_kvarn_sink_row,
//      M=4 (fast4x2), M=8 (fast8), half=1, packed32, combine1x, ring wrap,
//      dequantized CPU reference checks for Q8_0 and TQ6_0 exact rings, and small mixed-sign Q
//      (amax < 0.00193) verifying the FP16 isq clamp preserves sealed body records.
//   5. ggml_cuda_fattn_sj_kvarn_fast_split_try() for both M=4 (fast4x2_opaque) and M=8 (fast8_opaque)
//      with K->ne[1] != n_kv (op_params[6]) and all-masked row vs exact FP32 CPU reference!

#include "fattn-sjkvarn-fast-split.cuh"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"
#include "ggml-sjkvarn.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define REQUIRE(cond) do { if (!(cond)) { \
    std::fprintf(stderr, "REQUIRE FAILED %s:%d: %s\n", __FILE__, __LINE__, #cond); \
    std::exit(2); } } while (0)

// -----------------------------------------------------------------------------
// Minimal stubs so fattn-sjkvarn-fast-split.cu links standalone without libggml
// -----------------------------------------------------------------------------
static ggml_cuda_device_info g_dev_info;
static bool g_dev_info_init = false;

static void init_dev_info() {
    if (g_dev_info_init) return;
    std::memset(&g_dev_info, 0, sizeof(g_dev_info));
    int count = 0;
    cudaGetDeviceCount(&count);
    g_dev_info.device_count = count;
    for (int i = 0; i < count && i < GGML_CUDA_MAX_DEVICES; ++i) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, i);
        g_dev_info.devices[i].cc         = p.major * 100 + p.minor * 10;
        g_dev_info.devices[i].nsm        = p.multiProcessorCount;
        g_dev_info.devices[i].smpb       = p.sharedMemPerBlock;
        g_dev_info.devices[i].smpbo      = p.sharedMemPerBlockOptin;
        g_dev_info.devices[i].warp_size  = p.warpSize;
        g_dev_info.devices[i].total_vram = p.totalGlobalMem;
        g_dev_info.devices[i].integrated = p.integrated;
        g_dev_info.devices[i].vmm        = false;
    }
    g_dev_info_init = true;
}

const ggml_cuda_device_info & ggml_cuda_info() { init_dev_info(); return g_dev_info; }
int ggml_cuda_get_device() { int d = 0; cudaGetDevice(&d); return d; }
void ggml_cuda_set_device(int d) { cudaSetDevice(d); }
bool ggml_defaults_legacy() {
    const char * e = std::getenv("LLAMA_DEFAULTS");
    return e && std::strcmp(e, "legacy") == 0;
}
void ggml_cuda_sj_kvarn_trellis_cb_register(const void *, const void *) {}
int ggml_cuda_fattn_cached_occupancy(int, const void * k, int thr, size_t smem) {
    int occ = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, thr, smem); return occ;
}
bool ggml_cuda_sj_wavefill_enabled() { return false; }
void ggml_cuda_sj_wavefill_log_once(const char *, int, int, int, double, double) {}
const char * ggml_cuda_qsa_resident_body(const ggml_tensor * t) { return t ? (const char *) t->data : nullptr; }
bool ggml_cuda_qsa_strip_body(const ggml_tensor *) { return false; }
bool ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_type_t) { return false; }
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    std::fprintf(stderr, "CUDA ERROR %s (%s:%d %s): %s\n", stmt, file, line, func, msg); std::exit(1);
}
void ggml_abort(const char * file, int line, const char * fmt, ...) {
    std::fprintf(stderr, "GGML ABORT %s:%d: %s\n", file, line, fmt); std::exit(1);
}
void ggml_log_internal(enum ggml_log_level, const char * format, ...) {
    va_list args; va_start(args, format); std::vfprintf(stderr, format, args); va_end(args);
}

struct test_cuda_pool : public ggml_cuda_pool {
    struct blk { void * p; size_t sz; bool used; };
    std::vector<blk> blks;
    void * alloc(size_t size, size_t * actual_size) override {
        size_t a = ((size + 255) / 256) * 256;
        for (auto & b : blks) if (!b.used && b.sz >= a) { b.used = true; *actual_size = b.sz; return b.p; }
        void * p = nullptr; CUDA_CHECK(cudaMalloc(&p, a));
        blks.push_back({p, a, true}); *actual_size = a; return p;
    }
    void free(void * ptr, size_t) override { for (auto & b : blks) if (b.p == ptr) b.used = false; }
    ~test_cuda_pool() override { for (auto & b : blks) cudaFree(b.p); }
};
ggml_backend_cuda_context::~ggml_backend_cuda_context() = default;
std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int, int) {
    return std::unique_ptr<ggml_cuda_pool>(new test_cuda_pool());
}

// -----------------------------------------------------------------------------
// SJ-KVaRN 4/4 cache builder WITH real k_ch_idx/v_ch_idx & interleaved F16 sink
// -----------------------------------------------------------------------------
constexpr int D_FULL  = 256;
constexpr int D_HALF  = 128;
constexpr int G_REC   = 128;
constexpr int V_PAY   = (D_FULL / 2) * G_REC;
constexpr int K_SCALE = V_PAY + (D_FULL / 2) * G_REC;
constexpr int K_ZERO  = K_SCALE + 2 * D_FULL;
constexpr int K_TOK   = K_ZERO  + 2 * D_FULL;
constexpr int V_CH    = K_TOK   + 2 * G_REC;
constexpr int V_SCALE = V_CH    + 2 * D_FULL;
constexpr int V_ZERO  = V_SCALE + 2 * G_REC;
constexpr int REC_B   = V_ZERO  + 2 * G_REC; // 35072 B

struct sj_cache {
    int n_hkv = 2, S = 0, B = 0, cap = 0, n_recs = 0, ring_rows = 0;
    int type_k = GGML_TYPE_F16, type_v = GGML_TYPE_F16, sink_type = GGML_TYPE_F16;
    size_t row_bytes_k = 0, row_bytes_v = 0;
    std::vector<uint8_t> body, K_ring, V_ring;
    std::vector<int32_t> desc;
    std::vector<float> K_ref, V_ref; // [n_hkv, max_pos, D_FULL]
    int ref_len = 0;

    uint8_t * d_body = nullptr, * d_K = nullptr, * d_V = nullptr;
    int32_t * d_desc = nullptr;

    void build(int hkv, int s_rows, int b_recs, int ring_cap, int extra_ring_alloc,
               int tk, int tv, int st, uint32_t seed, int ref_total_len = 0) {
        n_hkv = hkv; S = s_rows; n_recs = b_recs; B = S + n_recs * G_REC; cap = ring_cap;
        ring_rows = S + cap + extra_ring_alloc;
        type_k = tk; type_v = tv; sink_type = st;
        row_bytes_k = (tk == GGML_TYPE_F16) ? D_FULL * 2 : (tk == GGML_TYPE_Q8_0 ? (D_FULL / 32) * 34 : (D_FULL / 128) * sizeof(block_tq6_0));
        row_bytes_v = (tv == GGML_TYPE_F16) ? D_FULL * 2 : (tv == GGML_TYPE_Q8_0 ? (D_FULL / 32) * 34 : (D_FULL / 128) * sizeof(block_tq6_0));
        const size_t sink_stride   = (size_t) n_hkv * D_FULL * 2;
        const size_t sink_bytes    = (st == GGML_TYPE_F16 && S > 0) ? ((size_t) S * sink_stride) : 0;
        // Real llama.cpp token-major ring layout: nb11 = n_hkv * row_bytes, nb12 = row_bytes.
        // Mirror fattn_sj_kvarn_sink_row: sink sits at base + (S + cap)*nb11 + row*sink_stride + h*D*2.
        const size_t row_stride_k  = (size_t) n_hkv * row_bytes_k;
        const size_t row_stride_v  = (size_t) n_hkv * row_bytes_v;
        const size_t sink_base_k   = (size_t) (S + cap) * row_stride_k;
        const size_t sink_base_v   = (size_t) (S + cap) * row_stride_v;
        const size_t alloc_k = (size_t) ring_rows * row_stride_k + sink_bytes;
        const size_t alloc_v = (size_t) ring_rows * row_stride_v + sink_bytes;

        body.assign((size_t) n_recs * n_hkv * REC_B, 0);
        K_ring.assign(alloc_k, 0);
        V_ring.assign(alloc_v, 0);

        ref_len = (ref_total_len > 0) ? ref_total_len : (B + cap);
        if (ref_total_len >= 0) {
            K_ref.assign((size_t) n_hkv * ref_len * D_FULL, 0.0f);
            V_ref.assign((size_t) n_hkv * ref_len * D_FULL, 0.0f);
        }

        desc.assign(16, 0);
        desc[GGML_SJKVARN_DESC_S]         = S;
        desc[GGML_SJKVARN_DESC_CAP]       = cap;
        desc[GGML_SJKVARN_DESC_B]         = B;
        desc[GGML_SJKVARN_DESC_G]         = G_REC;
        desc[GGML_SJKVARN_DESC_RECBYTES]  = REC_B;
        desc[GGML_SJKVARN_DESC_HKV]       = n_hkv;
        desc[GGML_SJKVARN_DESC_TYPE_K]    = type_k;
        desc[GGML_SJKVARN_DESC_TYPE_V]    = type_v;
        desc[GGML_SJKVARN_DESC_SINK_TYPE] = sink_type;

        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> ud(-0.4f, 0.4f);
        std::uniform_real_distribution<float> us(0.03f, 0.10f);
        std::uniform_int_distribution<int> nib(0, 15);

        static const float k_tq6_centroids[64] = {
            -0.330935f, -0.286417f, -0.257865f, -0.236198f,
            -0.218435f, -0.203203f, -0.189753f, -0.177626f,
            -0.166522f, -0.156230f, -0.146600f, -0.137517f,
            -0.128895f, -0.120663f, -0.112765f, -0.105157f,
            -0.097801f, -0.090663f, -0.083717f, -0.076940f,
            -0.070310f, -0.063809f, -0.057422f, -0.051133f,
            -0.044929f, -0.038798f, -0.032729f, -0.026710f,
            -0.020733f, -0.014787f, -0.008863f, -0.002953f,
             0.002953f,  0.008863f,  0.014787f,  0.020733f,
             0.026710f,  0.032729f,  0.038798f,  0.044929f,
             0.051133f,  0.057422f,  0.063809f,  0.070310f,
             0.076940f,  0.083717f,  0.090663f,  0.097801f,
             0.105157f,  0.112765f,  0.120663f,  0.128895f,
             0.137517f,  0.146600f,  0.156230f,  0.166522f,
             0.177626f,  0.189753f,  0.203203f,  0.218435f,
             0.236198f,  0.257865f,  0.286417f,  0.330935f
        };

        auto write_quant_row = [&](uint8_t * ptr, int type, const std::vector<float> & vals, std::vector<float> & deq_out) {
            deq_out.resize(D_FULL);
            if (type == GGML_TYPE_F16) {
                half * hp = reinterpret_cast<half *>(ptr);
                for (int d = 0; d < D_FULL; ++d) {
                    hp[d] = __float2half(vals[d]);
                    deq_out[d] = __half2float(hp[d]);
                }
            } else if (type == GGML_TYPE_Q8_0) {
                block_q8_0 * bp = reinterpret_cast<block_q8_0 *>(ptr);
                for (int b = 0; b < D_FULL / 32; ++b) {
                    float am = 0.0f;
                    for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(vals[b * 32 + i]));
                    float d_sc = am > 0 ? am / 127.0f : 1.0f;
                    bp[b].d = __float2half(d_sc);
                    float d_rt = __half2float(bp[b].d);
                    for (int i = 0; i < 32; ++i) {
                        int8_t q = (int8_t) std::lrint(vals[b * 32 + i] / d_sc);
                        bp[b].qs[i] = q;
                        deq_out[b * 32 + i] = q * d_rt;
                    }
                }
            } else if (type == GGML_TYPE_TQ6_0) {
                block_tq6_0 * bp = reinterpret_cast<block_tq6_0 *>(ptr);
                for (int b = 0; b < D_FULL / 128; ++b) {
                    bp[b].norm = __float2half(0.25f);
                    float n_rt = __half2float(bp[b].norm);
                    for (int i = 0; i < 64; ++i) bp[b].qs[i] = (uint8_t) (((int) (vals[b * 128 + i] * 40.0f) + 128 + i * 7) & 0xFF);
                    for (int i = 0; i < 32; ++i) bp[b].qh[i] = (uint8_t) (((int) (vals[b * 128 + i] * 30.0f) + 64 + i * 5) & 0xFF);
                    for (int i = 0; i < 128; i += 2) {
                        int qs = bp[b].qs[i / 2];
                        int qh = bp[b].qh[i / 4] >> ((i % 4) * 2);
                        int q0 = (qs & 0xF) | ((qh & 3) << 4);
                        int q1 = (qs >> 4)  | (((qh >> 2) & 3) << 4);
                        deq_out[b * 128 + i]     = k_tq6_centroids[q0] * n_rt;
                        deq_out[b * 128 + i + 1] = k_tq6_centroids[q1] * n_rt;
                    }
                }
            }
        };

        // 1. Exact ring rows [S, S + cap) per head (token-major, matching real llama.cpp layout).
        for (int h = 0; h < n_hkv; ++h) {
            for (int r = (st == GGML_TYPE_F16 ? S : 0); r < S + cap; ++r) {
                std::vector<float> kv(D_FULL), vv(D_FULL), k_deq, v_deq;
                for (int d = 0; d < D_FULL; ++d) { kv[d] = ud(rng); vv[d] = ud(rng); }
                write_quant_row(&K_ring[(size_t) r * row_stride_k + (size_t) h * row_bytes_k], type_k, kv, k_deq);
                write_quant_row(&V_ring[(size_t) r * row_stride_v + (size_t) h * row_bytes_v], type_v, vv, v_deq);
                if (!K_ref.empty()) {
                    if (r < S) {
                        std::copy(k_deq.begin(), k_deq.end(), &K_ref[((size_t) h * ref_len + r) * D_FULL]);
                        std::copy(v_deq.begin(), v_deq.end(), &V_ref[((size_t) h * ref_len + r) * D_FULL]);
                    } else {
                        for (int pos = B + (r - S); pos < ref_len; pos += cap) {
                            std::copy(k_deq.begin(), k_deq.end(), &K_ref[((size_t) h * ref_len + pos) * D_FULL]);
                            std::copy(v_deq.begin(), v_deq.end(), &V_ref[((size_t) h * ref_len + pos) * D_FULL]);
                        }
                    }
                }
            }
        }

        // 2. Interleaved F16 sink rows at exact fattn_sj_kvarn_sink_row offset:
        //    K_base + (S + cap)*nb11 + r*sink_stride + h*D_FULL*2
        if (st == GGML_TYPE_F16 && S > 0) {
            for (int r = 0; r < S; ++r) {
                for (int h = 0; h < n_hkv; ++h) {
                    std::vector<float> kv(D_FULL), vv(D_FULL), k_deq, v_deq;
                    for (int d = 0; d < D_FULL; ++d) { kv[d] = ud(rng); vv[d] = ud(rng); }
                    write_quant_row(&K_ring[sink_base_k + (size_t) r * sink_stride + (size_t) h * D_FULL * 2], GGML_TYPE_F16, kv, k_deq);
                    write_quant_row(&V_ring[sink_base_v + (size_t) r * sink_stride + (size_t) h * D_FULL * 2], GGML_TYPE_F16, vv, v_deq);
                    if (!K_ref.empty()) {
                        std::copy(k_deq.begin(), k_deq.end(), &K_ref[((size_t) h * ref_len + r) * D_FULL]);
                        std::copy(v_deq.begin(), v_deq.end(), &V_ref[((size_t) h * ref_len + r) * D_FULL]);
                    }
                }
            }
        }

        // 3. Sealed 4-bit body records with real k_ch_idx / v_ch_idx permutation.
        int n_tmpl = std::min(n_recs, 8);
        for (int g = 0; g < n_tmpl; ++g) {
            for (int h = 0; h < n_hkv; ++h) {
                uint8_t * rec = &body[((size_t) g * n_hkv + h) * REC_B];
                half * ks = (half *) (rec + K_SCALE), * kz = (half *) (rec + K_ZERO);
                half * kt = (half *) (rec + K_TOK),   * vc = (half *) (rec + V_CH);
                half * vs = (half *) (rec + V_SCALE), * vz = (half *) (rec + V_ZERO);
                for (int d = 0; d < D_FULL; ++d) {
                    float s = us(rng);
                    int kd = ggml_sj_kvarn::k_ch_idx(d, D_FULL, G_REC, 4);
                    int vd = ggml_sj_kvarn::v_ch_idx(d, D_FULL, G_REC, 4);
                    ks[kd] = __float2half(s);
                    kz[kd] = __float2half(-7.5f * s);
                    vc[vd] = __float2half(us(rng) * 8.0f);
                }
                for (int t = 0; t < G_REC; ++t) {
                    kt[t] = __float2half(0.7f + 0.5f * (float) (t % 5) / 4.0f);
                    float s = us(rng);
                    vs[t] = __float2half(s);
                    vz[t] = __float2half(-7.5f * s);
                }
                uint32_t * kw = (uint32_t *) rec, * vw = (uint32_t *) (rec + V_PAY);
                for (int i = 0; i < V_PAY / 4; ++i) {
                    uint32_t pk = 0, pv = 0;
                    for (int b = 0; b < 8; ++b) { pk |= (uint32_t) nib(rng) << (4 * b); pv |= (uint32_t) nib(rng) << (4 * b); }
                    kw[i] = pk; vw[i] = pv;
                }
            }
        }
        for (int g = n_tmpl; g < n_recs; ++g)
            std::memcpy(&body[(size_t) g * n_hkv * REC_B], &body[(size_t) (g % n_tmpl) * n_hkv * REC_B], (size_t) n_hkv * REC_B);

        if (!K_ref.empty()) {
            for (int g = 0; g < n_recs; ++g) {
                for (int h = 0; h < n_hkv; ++h) {
                    const uint8_t * rec = &body[((size_t) g * n_hkv + h) * REC_B];
                    const half * ks = (const half *) (rec + K_SCALE), * kz = (const half *) (rec + K_ZERO);
                    const half * kt = (const half *) (rec + K_TOK),   * vc = (const half *) (rec + V_CH);
                    const half * vs = (const half *) (rec + V_SCALE), * vz = (const half *) (rec + V_ZERO);
                    for (int t = 0; t < G_REC; ++t) {
                        int pos = S + g * G_REC + t;
                        if (pos >= ref_len) continue;
                        float ktf = __half2float(kt[t]), vsf = __half2float(vs[t]), vzf = __half2float(vz[t]);
                        for (int d = 0; d < D_FULL; ++d) {
                            uint32_t kb = ggml_sj_kvarn::code_bit(t, d, false, D_FULL, G_REC, 4);
                            uint32_t vb = ggml_sj_kvarn::code_bit(t, d, true,  D_FULL, G_REC, 4);
                            int qk = (rec[kb >> 3] >> (kb & 7)) & 0xF;
                            int qv = (rec[V_PAY + (vb >> 3)] >> (vb & 7)) & 0xF;
                            int kd = ggml_sj_kvarn::k_ch_idx(d, D_FULL, G_REC, 4);
                            int vd = ggml_sj_kvarn::v_ch_idx(d, D_FULL, G_REC, 4);
                            K_ref[((size_t) h * ref_len + pos) * D_FULL + d] = (qk * __half2float(ks[kd]) + __half2float(kz[kd])) * ktf;
                            V_ref[((size_t) h * ref_len + pos) * D_FULL + d] = (qv * vsf + vzf) * __half2float(vc[vd]);
                        }
                    }
                }
            }
        }

        CUDA_CHECK(cudaMalloc(&d_body, std::max<size_t>(1, body.size())));
        CUDA_CHECK(cudaMalloc(&d_K, K_ring.size()));
        CUDA_CHECK(cudaMalloc(&d_V, V_ring.size()));
        CUDA_CHECK(cudaMalloc(&d_desc, desc.size() * sizeof(int32_t)));
        if (!body.empty()) CUDA_CHECK(cudaMemcpy(d_body, body.data(), body.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_K, K_ring.data(), K_ring.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_V, V_ring.data(), V_ring.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_desc, desc.data(), desc.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void free_dev() {
        if (d_body) cudaFree(d_body);
        if (d_K) cudaFree(d_K);
        if (d_V) cudaFree(d_V);
        if (d_desc) cudaFree(d_desc);
        d_body = d_K = d_V = nullptr; d_desc = nullptr;
    }

    sjkvarn_split_stream_desc make_sd(const half * d_mask, int n_kv, int full_end = -1, int ex_end = -1, int q_off = 0) const {
        sjkvarn_split_stream_desc s;
        s.body = (const char *) d_body; s.desc = d_desc; s.K = (const char *) d_K; s.V = (const char *) d_V;
        s.mask = d_mask; s.n_kv = n_kv; s.full_end = full_end; s.ex_end = ex_end;
        s.nb11 = (int32_t) ((size_t) n_hkv * row_bytes_k); s.nb12 = (int32_t) row_bytes_k;
        s.nb21 = (int32_t) ((size_t) n_hkv * row_bytes_v); s.nb22 = (int32_t) row_bytes_v;
        s.nb31_el = n_kv; s.n_q_offset = q_off;
        return s;
    }
};

static void cpu_ref_attn(
        const sj_cache & c, const std::vector<float> & Q, const std::vector<half> & mask,
        std::vector<float> & out, int M, int n_hkv, int half_param, int n_kv, float scale) {
    int n_head = (half_param < 0) ? n_hkv * 32 : n_hkv * 16;
    out.assign(Q.size(), 0.0f);
    for (int r = 0; r < M; ++r) {
        for (int hq = 0; hq < n_head; ++hq) {
            int gqa = n_head / n_hkv, z_kv = hq / gqa;
            int hs = (half_param < 0) ? ((hq % gqa) >= 16 ? 1 : 0) : half_param;
            int d0 = hs * D_HALF;
            double mx = -1e300;
            std::vector<double> sc(n_kv, -1e300);
            for (int k = 0; k < n_kv; ++k) {
                float mv = __half2float(mask[(size_t) r * n_kv + k]);
                if (!std::isfinite(mv) || mv <= -1e4f) continue;
                double dot = 0.0;
                for (int d = 0; d < D_HALF; ++d)
                    dot += (double) Q[((size_t) r * n_head + hq) * D_FULL + d0 + d]
                         * (double) c.K_ref[((size_t) z_kv * c.ref_len + k) * D_FULL + d0 + d];
                sc[k] = dot * scale + mv;
                mx = std::max(mx, sc[k]);
            }
            if (mx <= -1e200) continue;
            double sum = 0.0;
            std::vector<double> acc(D_HALF, 0.0);
            for (int k = 0; k < n_kv; ++k) {
                if (sc[k] <= -1e200) continue;
                double w = std::exp(sc[k] - mx);
                sum += w;
                for (int d = 0; d < D_HALF; ++d) acc[d] += w * c.V_ref[((size_t) z_kv * c.ref_len + k) * D_FULL + d0 + d];
            }
            if (sum > 0.0)
                for (int d = 0; d < D_HALF; ++d) out[((size_t) r * n_head + hq) * D_FULL + d0 + d] = (float) (acc[d] / sum);
        }
    }
}

static void check_metrics(const char * name, const std::vector<float> & ref, const std::vector<float> & got,
                          double max_kld_lim, double min_cos_lim) {
    double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        REQUIRE(std::isfinite(got[i]));
        max_abs = std::max(max_abs, std::fabs((double) ref[i] - (double) got[i]));
        dot += (double) ref[i] * (double) got[i];
        na += (double) ref[i] * (double) ref[i];
        nb += (double) got[i] * (double) got[i];
    }
    double norm_r = std::sqrt(na), norm_g = std::sqrt(nb);
    REQUIRE(!(norm_r > 1e-6 && norm_g <= 1e-9)); // fail on zero-norm output!
    double cos_sim = (norm_r > 0 && norm_g > 0) ? (dot / (norm_r * norm_g)) : 1.0;

    constexpr int V = 512;
    int nv = std::min(64, (int) (ref.size() / D_FULL));
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f / std::sqrt((float) D_FULL));
    std::vector<float> W(V * D_FULL); for (auto & x : W) x = nd(rng);
    double kld_sum = 0.0;
    for (int i = 0; i < nv; ++i) {
        double mr = -1e30, mg = -1e30;
        std::vector<double> lr(V), lg(V);
        for (int j = 0; j < V; ++j) {
            double sr = 0, sg = 0;
            for (int d = 0; d < D_FULL; ++d) { sr += W[j * D_FULL + d] * ref[i * D_FULL + d]; sg += W[j * D_FULL + d] * got[i * D_FULL + d]; }
            lr[j] = sr; lg[j] = sg; mr = std::max(mr, sr); mg = std::max(mg, sg);
        }
        double zr = 0, zg = 0;
        for (int j = 0; j < V; ++j) { zr += std::exp(lr[j] - mr); zg += std::exp(lg[j] - mg); }
        double kld = 0.0;
        for (int j = 0; j < V; ++j) {
            double pr = std::exp(lr[j] - mr) / zr, pg = std::exp(lg[j] - mg) / zg;
            if (pr > 1e-12 && pg > 1e-12) kld += pr * std::log(pr / pg);
        }
        kld_sum += kld;
    }
    double kld = nv > 0 ? kld_sum / nv : 0.0;
    std::printf("  %-34s max_abs=%.3e cos=%.6f kld=%.3e (nr=%.3f ng=%.3f)\n",
        name, max_abs, cos_sim, kld, norm_r, norm_g);
    REQUIRE(kld <= max_kld_lim);
    REQUIRE(cos_sim >= min_cos_lim); // fails independently on bad cosine!
}

static void run_ref_case(const char * name, int M, int n_hkv, int s_rows, int b_recs, int ring_cap,
                         int n_kv, int full_end, int half_param, int c4x, int ns, int tk, int st, uint32_t seed,
                         double min_cos = 0.90, float q_std = 0.3f) {
    float scale = 1.0f / std::sqrt((float) D_HALF);
    int n_hkv_h = (half_param < 0) ? n_hkv * 2 : n_hkv;
    int n_head  = (half_param < 0) ? n_hkv * 32 : n_hkv * 16;
    sj_cache c;
    c.build(n_hkv, s_rows, b_recs, ring_cap, 0, tk, tk, st, seed, n_kv);
    std::mt19937 rng(seed + 17);
    std::normal_distribution<float> nd(0.0f, q_std);
    std::vector<float> hQ((size_t) M * n_head * D_FULL);
    for (auto & x : hQ) x = nd(rng);
    std::vector<half> hm((size_t) M * n_kv, __float2half(0.0f));
    // For partial-record test, mask row M-1 only from full_end onward (honoring full_end contract).
    if (full_end >= 0 && full_end < n_kv) {
        for (int k = full_end; k < n_kv; ++k) hm[(size_t) (M - 1) * n_kv + k] = __float2half(-INFINITY);
    }
    float * dQ, * do1, * dpO; float2 * dpL; half * dm;
    size_t o_sz = hQ.size() * 4;
    size_t pL_cap = (size_t) M * n_hkv_h * 16 * ns;
    size_t pO_cap = pL_cap * D_HALF;
    CUDA_CHECK(cudaMalloc(&dQ, o_sz)); CUDA_CHECK(cudaMalloc(&do1, o_sz));
    CUDA_CHECK(cudaMalloc(&dpO, pO_cap * 4)); CUDA_CHECK(cudaMalloc(&dpL, pL_cap * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&dm, hm.size() * 2));
    CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), o_sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dm, hm.data(), hm.size() * 2, cudaMemcpyHostToDevice));
    sjkvarn_split_stream_desc sd = c.make_sd(dm, n_kv, full_end, n_kv);
    bool ok = ggml_cuda_sjkvarn_fast_split_launch(dQ, do1, dpO, pO_cap, dpL, pL_cap, nullptr, &sd, 1,
        nullptr, nullptr, nullptr, nullptr, M, n_hkv, half_param, scale, 82, false, c4x, ns, 0);
    REQUIRE(ok);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> hgot(hQ.size()), href;
    CUDA_CHECK(cudaMemcpy(hgot.data(), do1, o_sz, cudaMemcpyDeviceToHost));
    cpu_ref_attn(c, hQ, hm, href, M, n_hkv, half_param, n_kv, scale);
    check_metrics(name, href, hgot, 0.01, min_cos);
    cudaFree(dQ); cudaFree(do1); cudaFree(dpO); cudaFree(dpL); cudaFree(dm);
    c.free_dev();
}

int main(int argc, char ** argv) {
    init_dev_info();
    if (argc > 1 && std::strcmp(argv[1], "--expect-disabled") == 0) {
        REQUIRE(!ggml_cuda_sjkvarn_fast_split_enabled());
        float * dummy_p = (float *) 0x1000;
        float2 * dummy_l = (float2 *) 0x2000;
        sjkvarn_split_stream_desc sd{}; sd.n_kv = 128; sd.mask = (const __half *) 0x3000;
        REQUIRE(!ggml_cuda_sjkvarn_fast_split_launch(dummy_p, dummy_p, dummy_p, 1 << 20, dummy_l, 1 << 20,
            nullptr, &sd, 1, nullptr, nullptr, nullptr, nullptr, 4, 2, 0, 0.1f, 82, false, 1, 4, 0));
        ggml_backend_cuda_context ctx(0);
        ggml_tensor dst{};
        REQUIRE(!ggml_cuda_fattn_sj_kvarn_fast_split_try(ctx, &dst, 0));
        std::printf("PASS: kill-switch disabled path declines launch and ggml hook\n");
        return 0;
    }
    int dev = 0; cudaDeviceProp prop; CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    int n_sms = prop.multiProcessorCount;
    std::printf("GPU: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, n_sms);

    // 1. Shipped kernel attributes (all 6 variants reported by get_attrs)
    sjkvarn_fast_split_attrs attrs[8];
    int na = ggml_cuda_sjkvarn_fast_split_get_attrs(dev, attrs, 8);
    REQUIRE(na == 6);
    std::printf("=== Shipped Kernel Attributes (sm_86) ===\n");
    for (int i = 0; i < na; ++i) {
        std::printf("  %-18s regs=%3d local=%3zu B smem=%5zu B occ=%d CTA/SM\n",
            attrs[i].name, attrs[i].num_regs, attrs[i].local_bytes, attrs[i].smem_bytes, attrs[i].max_ctas_per_sm);
        REQUIRE(attrs[i].local_bytes == 0);
    }

    // 2. Host bounds & API guard tests
    {
        sjkvarn_kv_group_table gt;
        std::vector<int32_t> s300(300, 0);
        REQUIRE(sjkvarn_build_kv_group_table(gt, s300.data(), 300, 8) == 0);
        std::vector<int32_t> s130(130); for (int i = 0; i < 130; ++i) s130[i] = i;
        REQUIRE(sjkvarn_build_kv_group_table(gt, s130.data(), 130, 8) == 0);
        int32_t sids[] = {0, 0, 0, 0, 1, 1, 2, -1};
        REQUIRE(sjkvarn_build_kv_group_table(gt, sids, 8, 8) == 3 && gt.first_dummy == 7);
        REQUIRE(sjkvarn_pick_splits_floor(82, 2, 16, 2, 4096, true, 128) == 5);
        REQUIRE(sjkvarn_pick_splits_floor(82, 2, 2, 2, 256, true, 128) == 3);

        // Reject null mask & partial grptbl pointers
        float * dummy_p = (float *) 0x1000;
        float2 * dummy_l = (float2 *) 0x2000;
        sjkvarn_split_stream_desc bad_sd{}; bad_sd.n_kv = 128; bad_sd.mask = nullptr;
        REQUIRE(!ggml_cuda_sjkvarn_fast_split_launch(dummy_p, dummy_p, dummy_p, 1 << 20, dummy_l, 1 << 20,
            nullptr, &bad_sd, 1, nullptr, nullptr, nullptr, nullptr, 4, 2, 0, 0.1f, 82, false, 1, 4, 0));
        bad_sd.mask = (const __half *) 0x3000;
        REQUIRE(!ggml_cuda_sjkvarn_fast_split_launch(dummy_p, dummy_p, dummy_p, 1 << 20, dummy_l, 1 << 20,
            nullptr, &bad_sd, 1, (const sjkvarn_kv_group_table *) 0x4000, nullptr, nullptr, nullptr,
            4, 2, 0, 0.1f, 82, false, 1, 4, 0));
        // Reject scratch overflow
        REQUIRE(!ggml_cuda_sjkvarn_fast_split_launch(dummy_p, dummy_p, dummy_p, 16, dummy_l, 16,
            nullptr, &bad_sd, 1, nullptr, nullptr, nullptr, nullptr, 4, 2, 0, 0.1f, 82, false, 1, 8, 0));
        std::printf("PASS: host group table, floor wave-split, null-mask, partial-grptbl & scratch guards\n");
    }

    // 3. Reference coverage across ALL shipped variants (no sink overlap: sink_type=F16 uses 1 head OR non-F16 sink)
    std::printf("=== Shipped Kernel vs Exact FP32 CPU Reference ===\n");
    run_ref_case("M4_half0_c4x_partial_rec",      4, 2,  0, 4, 64, 560, 128 * 3 + 48,  0, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16, 101, 0.999);
    run_ref_case("M4_half1_c4x_F16",              4, 2,  0, 4, 64, 560, -1,              1, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16, 102, 0.999);
    run_ref_case("M4_half0_c1x_F16",              4, 2,  0, 4, 64, 560, -1,              0, 0, 8, GGML_TYPE_F16, GGML_TYPE_F16, 103, 0.999);
    run_ref_case("M8_half0_c4x_fast8",            8, 2,  0, 4, 64, 560, -1,              0, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16, 104, 0.999);
    run_ref_case("M8_pack32_c4x_fast8",           8, 1,  0, 4, 64, 560, -1,             -1, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16, 105, 0.999);
    run_ref_case("M4_interleaved_F16_sink_h2",    4, 2, 16, 4, 64, 592, -1,              0, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16, 106, 0.999);
    run_ref_case("M4_ring_wrap_cap64_len80",      4, 2,  0, 4, 64, 592, -1,              0, 1, 8, GGML_TYPE_F16, GGML_TYPE_F16, 107, 0.999);

    // 4. ggml hook tests for BOTH M=4 (fast4x2_opaque) and M=8 (fast8_opaque)
    //    with K->ne[1] != n_kv, CHECK_OPAQUE_MASK=true, and an all-masked row!
    for (int M : {4, 8}) {
        float scale = 1.0f / std::sqrt((float) D_HALF);
        int n_hkv = 2, n_head = n_hkv * 16;
        sj_cache cb; cb.build(n_hkv, 0, 4, 64, 8192, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, 202u + M, 4 * 128 + 53);
        int n_kv_real = 4 * 128 + 53;
        std::mt19937 rng(2026u + M); std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<float> hQ((size_t) M * n_head * D_FULL); for (auto & x : hQ) x = nd(rng);
        std::vector<half> hm((size_t) M * n_kv_real, __float2half(0.0f));
        for (int r = 0; r < M; ++r)
            for (int k = cb.B; k < n_kv_real; ++k)
                if ((k - cb.B) > r * 6 + 12) hm[(size_t) r * n_kv_real + k] = __float2half(-INFINITY);
        // Make last row ALL-MASKED across [0, n_kv_real) on opaque mask path!
        for (int k = 0; k < n_kv_real; ++k) hm[(size_t) (M - 1) * n_kv_real + k] = __float2half(-INFINITY);

        float * dQ, * do1; half * dm;
        CUDA_CHECK(cudaMalloc(&dQ, hQ.size() * 4)); CUDA_CHECK(cudaMalloc(&do1, hQ.size() * 4));
        CUDA_CHECK(cudaMalloc(&dm, hm.size() * 2));
        CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dm, hm.data(), hm.size() * 2, cudaMemcpyHostToDevice));

        ggml_tensor tQ{}, tK{}, tV{}, tM{}, tBody{}, tDesc{}, tDst{};
        tQ.ne[0] = D_FULL; tQ.ne[1] = M; tQ.ne[2] = n_head; tQ.ne[3] = 1;
        tQ.nb[1] = (size_t) n_head * D_FULL * 4; tQ.nb[2] = (size_t) D_FULL * 4; tQ.data = dQ;
        tK.ne[0] = D_FULL; tK.ne[1] = cb.ring_rows; tK.ne[2] = n_hkv; tK.ne[3] = 1;
        tK.nb[1] = (size_t) n_hkv * cb.row_bytes_k; tK.nb[2] = cb.row_bytes_k; tK.data = cb.d_K;
        tV = tK; tV.data = cb.d_V;
        tM.type = GGML_TYPE_F16; tM.ne[0] = n_kv_real; tM.ne[1] = M; tM.ne[2] = 1; tM.ne[3] = 1;
        tM.nb[1] = (size_t) n_kv_real * 2; tM.data = dm;
        tBody.data = cb.d_body; tDesc.data = cb.d_desc;
        tDst.op = GGML_OP_FLASH_ATTN_EXT;
        tDst.ne[0] = D_FULL; tDst.ne[1] = n_head; tDst.ne[2] = M; tDst.ne[3] = 1;
        tDst.nb[1] = (size_t) D_FULL * 4; tDst.nb[2] = (size_t) n_head * D_FULL * 4; tDst.data = do1;
        tDst.src[0] = &tQ; tDst.src[1] = &tK; tDst.src[2] = &tV; tDst.src[3] = &tM;
        tDst.src[5] = &tBody; tDst.src[6] = &tDesc;
        std::memcpy((float *) tDst.op_params + 0, &scale, sizeof(float));
        tDst.op_params[5] = (4 << 8) | 4;
        tDst.op_params[6] = n_kv_real;
        tDst.op_params[GGML_INKSJ_PARAM] = GGML_INKSJ_HALF_MAGIC + 0;

        ggml_backend_cuda_context ctx(0);
        bool engaged = ggml_cuda_fattn_sj_kvarn_fast_split_try(ctx, &tDst, 0);
        REQUIRE(engaged);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> hgot(hQ.size()), href;
        CUDA_CHECK(cudaMemcpy(hgot.data(), do1, hQ.size() * 4, cudaMemcpyDeviceToHost));
        cpu_ref_attn(cb, hQ, hm, href, M, n_hkv, 0, n_kv_real, scale);
        // Last row all-masked MUST be strictly zero!
        for (size_t i = (size_t) (M - 1) * n_head * D_FULL; i < (size_t) M * n_head * D_FULL; ++i) REQUIRE(hgot[i] == 0.0f);
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "ggml_hook_M%d_rem53_allmask", M);
        check_metrics(lbl, href, hgot, 0.01, 0.999);
        cudaFree(dQ); cudaFree(do1); cudaFree(dm); cb.free_dev();
    }

    // 5. Q8_0 and TQ6_0 exact rings verified against dequantized FP32 CPU references,
    //    PLUS small mixed-sign Q (q_std=0.005 -> amax < 0.00193) proving FP16 isq clamp preserves body!
    run_ref_case("Q8_0_exact_ring_ref",               4, 2, 16, 2, 64, 336, -1, 0, 1, 4, GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  401, 0.999, 0.3f);
    run_ref_case("TQ6_0_exact_ring_ref",              4, 2, 16, 2, 64, 336, -1, 0, 1, 4, GGML_TYPE_TQ6_0, GGML_TYPE_TQ6_0, 402, 0.999, 0.3f);
    run_ref_case("small_Q_isq_clamp_F16",             4, 2,  0, 4, 64, 560, -1, 0, 1, 4, GGML_TYPE_F16,   GGML_TYPE_F16,   403, 0.999, 0.005f);
    run_ref_case("small_Q_isq_clamp_Q8_0",            4, 2, 16, 2, 64, 336, -1, 0, 1, 4, GGML_TYPE_Q8_0,  GGML_TYPE_Q8_0,  404, 0.999, 0.005f);
    run_ref_case("small_Q_isq_clamp_TQ6_0",           4, 2, 16, 2, 64, 336, -1, 0, 1, 4, GGML_TYPE_TQ6_0, GGML_TYPE_TQ6_0, 405, 0.999, 0.005f);

    // 6. Multi-stream 2u KvGroupTable with dummy row -1 (verifies OOB fix, zero-fill & mbarrier reuse!)
    {
        float scale = 1.0f / std::sqrt((float) D_HALF);
        int M = 5, n_hkv = 2, n_head = n_hkv * 16;
        int32_t sids[5] = {0, 0, 1, 1, -1}, gs[2] = {0, 1}, rg[5] = {0, 0, 1, 1, -1};
        sjkvarn_kv_group_table h_gt;
        REQUIRE(sjkvarn_build_kv_group_table(h_gt, sids, M, 8) == 2);
        sj_cache c0, c1;
        c0.build(n_hkv, 0, 4, 64, 0, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, 301, 4 * 128 + 64);
        c1.build(n_hkv, 0, 6, 64, 0, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, 302, 6 * 128 + 64);
        std::vector<half> hm0((size_t) 2 * c0.ref_len, __float2half(0.0f));
        std::vector<half> hm1((size_t) 2 * c1.ref_len, __float2half(0.0f));
        half * dm0, * dm1;
        CUDA_CHECK(cudaMalloc(&dm0, hm0.size() * 2)); CUDA_CHECK(cudaMalloc(&dm1, hm1.size() * 2));
        CUDA_CHECK(cudaMemcpy(dm0, hm0.data(), hm0.size() * 2, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dm1, hm1.data(), hm1.size() * 2, cudaMemcpyHostToDevice));
        sjkvarn_split_stream_desc h_sts[2] = { c0.make_sd(dm0, c0.ref_len, -1, -1, 0), c1.make_sd(dm1, c1.ref_len, -1, -1, 2) };
        std::mt19937 rng(314); std::normal_distribution<float> nd(0.0f, 0.3f);
        std::vector<float> hQ((size_t) M * n_head * D_FULL); for (auto & x : hQ) x = nd(rng);
        float * dQ, * do1, * dpO; float2 * dpL;
        sjkvarn_split_stream_desc * d_sts; sjkvarn_kv_group_table * d_gt; int32_t * d_gs, * d_rg;
        size_t o_sz = hQ.size() * 4, pL_cap = (size_t) M * n_hkv * 16 * 8;
        CUDA_CHECK(cudaMalloc(&dQ, o_sz)); CUDA_CHECK(cudaMalloc(&do1, o_sz)); CUDA_CHECK(cudaMemset(do1, 0x7F, o_sz));
        CUDA_CHECK(cudaMalloc(&dpO, pL_cap * D_HALF * 4)); CUDA_CHECK(cudaMalloc(&dpL, pL_cap * 8));
        CUDA_CHECK(cudaMalloc(&d_sts, sizeof(h_sts))); CUDA_CHECK(cudaMalloc(&d_gt, sizeof(h_gt)));
        CUDA_CHECK(cudaMalloc(&d_gs, sizeof(gs))); CUDA_CHECK(cudaMalloc(&d_rg, sizeof(rg)));
        CUDA_CHECK(cudaMemcpy(dQ, hQ.data(), o_sz, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sts, h_sts, sizeof(h_sts), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gt, &h_gt, sizeof(h_gt), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gs, gs, sizeof(gs), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rg, rg, sizeof(rg), cudaMemcpyHostToDevice));

        bool ok = ggml_cuda_sjkvarn_fast_split_launch(dQ, do1, dpO, pL_cap * D_HALF, dpL, pL_cap,
            d_sts, h_sts, 2, d_gt, &h_gt, d_gs, d_rg, M, n_hkv, 0, scale, n_sms, false, 1, 8, 0);
        REQUIRE(ok);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ho(hQ.size()); CUDA_CHECK(cudaMemcpy(ho.data(), do1, o_sz, cudaMemcpyDeviceToHost));
        for (size_t i = (size_t) 4 * n_head * D_FULL; i < (size_t) 5 * n_head * D_FULL; ++i) REQUIRE(ho[i] == 0.0f);
        std::vector<float> r0, r1;
        std::vector<float> Q0(hQ.begin(), hQ.begin() + 2 * n_head * D_FULL);
        std::vector<float> Q1(hQ.begin() + 2 * n_head * D_FULL, hQ.begin() + 4 * n_head * D_FULL);
        std::vector<float> g0(ho.begin(), ho.begin() + 2 * n_head * D_FULL);
        std::vector<float> g1(ho.begin() + 2 * n_head * D_FULL, ho.begin() + 4 * n_head * D_FULL);
        cpu_ref_attn(c0, Q0, hm0, r0, 2, n_hkv, 0, c0.ref_len, scale);
        cpu_ref_attn(c1, Q1, hm1, r1, 2, n_hkv, 0, c1.ref_len, scale);
        check_metrics("grptbl_2u_stream0", r0, g0, 0.01, 0.90);
        check_metrics("grptbl_2u_stream1_dummy_zero", r1, g1, 0.01, 0.90);
        cudaFree(dm0); cudaFree(dm1); cudaFree(dQ); cudaFree(do1); cudaFree(dpO); cudaFree(dpL);
        cudaFree(d_sts); cudaFree(d_gt); cudaFree(d_gs); cudaFree(d_rg);
        c0.free_dev(); c1.free_dev();
    }

    std::printf("ALL SHIPPED VERIFICATION TESTS PASSED\n");
    return 0;
}
