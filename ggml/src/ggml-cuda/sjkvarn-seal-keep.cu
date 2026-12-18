// Mixed-precision SJ-KVaRN seal (SEALTOP5, phase 1 quality-only emulation).
//
// When LLAMA_SJKVARN_SEAL_KEEP_EMU=1:
// - At seal time, the 4-bit body is written untouched by sjkvarn-seal.cu, and this file's
//   seal-keep kernel scores every K row in each newly sealed G-row group by either per-row
//   max-abs (LLAMA_SJKVARN_SEAL_KEEP_SCORE=maxabs, default) or per-row L2 energy (score=l2)
//   of the rotated key, selects the exact top k_keep rows (~LLAMA_SJKVARN_SEAL_KEEP_PCT%),
//   and stores exact block_tq6_0 copies of those K rows in a device side buffer keyed by
//   (device, body_ptr). V stays 4-bit.
// - At attention time, every 4/4 scalar SJ-KVaRN node (D=256 or D=512, any n_q >= 1) expands
//   sink/body/ring into temporary F16 K/V scratch, substituting the kept K rows from the TQ6
//   side buffer via the exact ring TQ6 warp decoder, then runs plain F16 FlashAttention.
//
// With LLAMA_SJKVARN_SEAL_KEEP_EMU unset/0 (default) and LLAMA_SJKVARN_SEAL_KEEP_PCT unset/0:
// nothing in this file allocates or executes; base behavior is byte-identical.

#include "sjkvarn-seal-keep.cuh"
#include "fattn.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "kv-tier-buf.cuh"
#include "qsa-resident.cuh"
#include "turbo-quant.cuh"
#include "../ggml-sjkvarn.h"
#include "../ggml-sjkvarn-seal-keep.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <utility>

namespace {

using namespace ggml_sj_kvarn::seal_keep;

struct seal_keep_config {
    bool       emu   = false;
    double     pct   = 0.0;
    score_mode score = SCORE_MAXABS;
};

const seal_keep_config & get_cfg() {
    static const seal_keep_config cfg = []() {
        seal_keep_config c;
        const char * e_emu   = getenv("LLAMA_SJKVARN_SEAL_KEEP_EMU");
        const char * e_pct   = getenv("LLAMA_SJKVARN_SEAL_KEEP_PCT");
        const char * e_score = getenv("LLAMA_SJKVARN_SEAL_KEEP_SCORE");
        if (!parse_emu(e_emu, c.emu)) {
            GGML_LOG_ERROR("SEALTOP5: invalid LLAMA_SJKVARN_SEAL_KEEP_EMU='%s' (expected 0 or 1)\n", e_emu);
            abort();
        }
        if (!parse_pct(e_pct, c.pct)) {
            GGML_LOG_ERROR("SEALTOP5: invalid LLAMA_SJKVARN_SEAL_KEEP_PCT='%s' (expected number in [0, 100])\n", e_pct);
            abort();
        }
        if (!parse_score(e_score, c.score)) {
            GGML_LOG_ERROR("SEALTOP5: invalid LLAMA_SJKVARN_SEAL_KEEP_SCORE='%s' (expected maxabs or l2)\n", e_score);
            abort();
        }
        if (c.pct > 0.0 && !c.emu) {
            GGML_LOG_ERROR("SEALTOP5: LLAMA_SJKVARN_SEAL_KEEP_PCT=%.2f requires LLAMA_SJKVARN_SEAL_KEEP_EMU=1 in phase 1\n", c.pct);
            abort();
        }
        if (c.emu) {
            GGML_LOG_WARN("SEALTOP5 engaged (phase-1 EMU): keep_pct=%.2f%% score=%s "
                          "(exact TQ6_0 side-buffer K substitution in FA; 4-bit body untouched, V stays 4-bit)\n",
                          c.pct, score_mode_name(c.score));
        }
        return c;
    }();
    return cfg;
}

struct side_buf_entry {
    size_t        total_records = 0;
    int           D             = 0;
    int           G             = 0;
    int           k_keep        = 0;
    uint64_t    * d_masks       = nullptr; // [total_records * 2]
    block_tq6_0 * d_tq6         = nullptr; // [total_records * k_keep * (D / QK_TQ6)]
};

struct side_buf_registry {
    std::mutex mu;
    std::map<std::pair<int, const void *>, side_buf_entry> entries;
};

// Intentionally leaked singleton so process teardown never calls cudaFree after CUDA runtime unload.
side_buf_registry & get_registry() {
    static side_buf_registry * reg = new side_buf_registry();
    return *reg;
}

void assert_not_capturing(cudaStream_t stream, const char * where) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
        GGML_LOG_ERROR("SEALTOP5: %s cannot allocate side buffer during CUDA graph capture\n", where);
        abort();
    }
}

side_buf_entry get_or_create_entry(
        int device,
        const void * body_ptr,
        size_t total_records,
        int D,
        int G,
        int k_keep,
        cudaStream_t stream,
        size_t * out_bytes = nullptr) {
    GGML_ASSERT(body_ptr != nullptr);
    GGML_ASSERT(total_records > 0);
    GGML_ASSERT(D > 0 && D % QK_TQ6 == 0);
    GGML_ASSERT(G > 0 && G <= MAX_G);
    GGML_ASSERT(k_keep >= 0 && k_keep <= G);

    side_buf_registry & reg = get_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const std::pair<int, const void *> key(device, body_ptr);
    auto it = reg.entries.find(key);
    if (it != reg.entries.end() &&
            it->second.total_records == total_records &&
            it->second.D == D &&
            it->second.G == G &&
            it->second.k_keep == k_keep) {
        if (out_bytes) {
            const size_t mask_bytes = k_keep > 0 ? total_records * 2 * sizeof(uint64_t) : 0;
            const size_t tq6_bytes  = k_keep > 0 ? total_records * (size_t) k_keep * (size_t) (D / QK_TQ6) * sizeof(block_tq6_0) : 0;
            *out_bytes = mask_bytes + tq6_bytes;
        }
        return it->second;
    }

    if (k_keep == 0) {
        side_buf_entry e;
        e.total_records = total_records;
        e.D             = D;
        e.G             = G;
        e.k_keep        = 0;
        if (it != reg.entries.end()) {
            const int prev_dev = ggml_cuda_get_device();
            if (prev_dev != device) {
                ggml_cuda_set_device(device);
            }
            if (it->second.d_masks != nullptr) {
                CUDA_CHECK(cudaFree(it->second.d_masks));
            }
            if (it->second.d_tq6 != nullptr) {
                CUDA_CHECK(cudaFree(it->second.d_tq6));
            }
            if (prev_dev != device) {
                ggml_cuda_set_device(prev_dev);
            }
            reg.entries.erase(it);
        }
        reg.entries.emplace(key, e);
        if (out_bytes) {
            *out_bytes = 0;
        }
        return e;
    }

    assert_not_capturing(stream, "get_or_create_entry");
    const int prev_dev = ggml_cuda_get_device();
    if (prev_dev != device) {
        ggml_cuda_set_device(device);
    }

    if (it != reg.entries.end()) {
        if (it->second.d_masks != nullptr) {
            CUDA_CHECK(cudaFree(it->second.d_masks));
        }
        if (it->second.d_tq6 != nullptr) {
            CUDA_CHECK(cudaFree(it->second.d_tq6));
        }
        reg.entries.erase(it);
    }

    side_buf_entry e;
    e.total_records = total_records;
    e.D             = D;
    e.G             = G;
    e.k_keep        = k_keep;

    const size_t mask_bytes = total_records * 2 * sizeof(uint64_t);
    const size_t tq6_bytes  = k_keep > 0 ? total_records * (size_t) k_keep * (size_t) (D / QK_TQ6) * sizeof(block_tq6_0) : 0;
    CUDA_CHECK(cudaMalloc(&e.d_masks, mask_bytes));
    CUDA_CHECK(cudaMemsetAsync(e.d_masks, 0, mask_bytes, stream));
    if (tq6_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&e.d_tq6, tq6_bytes));
        CUDA_CHECK(cudaMemsetAsync(e.d_tq6, 0, tq6_bytes, stream));
    }

    if (prev_dev != device) {
        ggml_cuda_set_device(prev_dev);
    }

    reg.entries.emplace(key, e);
    if (out_bytes) {
        *out_bytes = mask_bytes + tq6_bytes;
    }
    return e;
}

bool lookup_entry(int device, const void * body_ptr, side_buf_entry & out) {
    side_buf_registry & reg = get_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const auto it = reg.entries.find(std::make_pair(device, body_ptr));
    if (it == reg.entries.end()) {
        return false;
    }
    out = it->second;
    return true;
}

static __device__ __forceinline__ float load_k_elem_f32(
        const char * __restrict__ row_src, const int type_k, const int d) {
    if (type_k == GGML_TYPE_TQ6_0) {
        const block_tq6_0 * b = ((const block_tq6_0 *) row_src) + (d / QK_TQ6);
        return tq6_dequant_element(b, d % QK_TQ6, __half2float(b->norm));
    }
    if (type_k == GGML_TYPE_Q8_0) {
        const block_q8_0 & b = ((const block_q8_0 *) row_src)[d / QK8_0];
        return __half2float(b.d) * (float) b.qs[d % QK8_0];
    }
    return __half2float(((const half *) row_src)[d]);
}

// One 128-thread CTA per (group, kv_head) record.
// Computes rotated-K outlier score per token row t in [0, G), picks exact top k_keep rows
// with deterministic tie-breaking (higher score wins; ties pick smaller t), writes the
// 128-bit mask, and stores exact block_tq6_0 copies for each kept row in ascending t order.
static __global__ void k_sj_kvarn_seal_keep(
        const char    * __restrict__ ksrc,
        const int32_t * __restrict__ desc,
        uint64_t      * __restrict__ d_masks,
        block_tq6_0   * __restrict__ d_tq6,
        const size_t total_records,
        const size_t k_nb1,
        const int    D,
        const int    G,
        const int    hkv,
        const int    type_k,
        const int    k_keep,
        const int    score_mode_i) {
    const int tid  = threadIdx.x; // 0..127
    const int lane = tid & 31;
    const int warp = tid >> 5;    // 0..3

    int rec = blockIdx.x;
    int row0 = 0;
    int h = 0;
    if (desc == nullptr) {
        row0 = (rec / hkv) * G;
        h    = rec % hkv;
    } else {
        const int S     = desc[GGML_SJKVARN_DESC_S];
        const int cap   = desc[GGML_SJKVARN_DESC_CAP];
        const int B     = desc[GGML_SJKVARN_DESC_B];
        const int B_old = desc[GGML_SJKVARN_DESC_B_OLD];
        const int n_new = B > B_old ? (B - B_old) / G : 0;
        const int g     = rec / hkv;
        if (g >= n_new) {
            return;
        }
        row0 = S + (B_old + g * G - S) % cap;
        const int lg = (B_old - S) / G + g;
        const int pg = desc[GGML_SJKVARN_DESC_TABLE] ? desc[GGML_SJKVARN_DESC_N_ENTRIES + lg] : lg;
        h   = rec % hkv;
        rec = pg * hkv + h;
    }
    if (rec < 0 || (size_t) rec >= total_records) {
        __trap();
        return;
    }
    if (k_keep <= 0) {
        if (tid == 0) {
            d_masks[2 * (size_t) rec + 0] = 0ULL;
            d_masks[2 * (size_t) rec + 1] = 0ULL;
        }
        return;
    }

    const size_t head_bytes =
        type_k == GGML_TYPE_TQ6_0 ? (size_t) (D / QK_TQ6) * sizeof(block_tq6_0) :
        type_k == GGML_TYPE_Q8_0  ? (size_t) (D / QK8_0)  * sizeof(block_q8_0)  :
                                    (size_t) D * sizeof(half);
    const char * khead = ksrc + (size_t) h * head_bytes;

    __shared__ double  s_warp[4];
    __shared__ double  s_score[MAX_G];
    __shared__ uint8_t s_kept[MAX_G];
    __shared__ uint8_t s_kept_toks[MAX_G];

    // Step 1: per-row outlier score over rotated key channels [0, D).
    for (int t = 0; t < G; ++t) {
        const char * row_src = khead + (size_t) (row0 + t) * k_nb1;
        double acc = 0.0;
        if (score_mode_i == SCORE_L2) {
            for (int d = tid; d < D; d += 128) {
                const double v = (double) load_k_elem_f32(row_src, type_k, d);
                acc += v * v;
            }
            for (int w = 16; w > 0; w >>= 1) {
                acc += __shfl_xor_sync(0xFFFFFFFF, acc, w, 32);
            }
        } else {
            for (int d = tid; d < D; d += 128) {
                const double a = fabs((double) load_k_elem_f32(row_src, type_k, d));
                if (isnan(a) || a > acc) {
                    acc = a;
                }
            }
            for (int w = 16; w > 0; w >>= 1) {
                const double o = __shfl_xor_sync(0xFFFFFFFF, acc, w, 32);
                if (isnan(o) || o > acc) {
                    acc = o;
                }
            }
        }
        if (lane == 0) {
            s_warp[warp] = acc;
        }
        __syncthreads();
        if (tid == 0) {
            double total = s_warp[0];
            if (score_mode_i == SCORE_L2) {
                total += s_warp[1] + s_warp[2] + s_warp[3];
            } else {
                for (int w = 1; w < 4; ++w) {
                    if (isnan(s_warp[w]) || s_warp[w] > total) {
                        total = s_warp[w];
                    }
                }
            }
            s_score[t] = sanitize_score(total);
        }
        __syncthreads();
    }

    // Step 2: exact deterministic top-k_keep selection (higher score wins; ties pick smaller t).
    if (tid < G) {
        const double my_s = s_score[tid];
        int rank = 0;
        for (int j = 0; j < G; ++j) {
            if (score_beats(s_score[j], j, my_s, tid)) {
                ++rank;
            }
        }
        s_kept[tid] = rank < k_keep ? 1 : 0;
    }
    __syncthreads();

    if (tid == 0) {
        uint64_t m0 = 0ULL;
        uint64_t m1 = 0ULL;
        int cnt = 0;
        for (int t = 0; t < G; ++t) {
            if (s_kept[t]) {
                if (t < 64) {
                    m0 |= (1ULL << t);
                } else {
                    m1 |= (1ULL << (t - 64));
                }
                s_kept_toks[cnt++] = (uint8_t) t;
            }
        }
        d_masks[2 * (size_t) rec + 0] = m0;
        d_masks[2 * (size_t) rec + 1] = m1;
    }
    __syncthreads();

    // Step 3: store exact block_tq6_0 copies for each kept K row in ascending token order.
    const int n_blocks = D / QK_TQ6;
    __shared__ float s_wsum_v[4];
    __shared__ float s_wsum_r[4];

    for (int slot = 0; slot < k_keep; ++slot) {
        const int t = (int) s_kept_toks[slot];
        const char * row_src = khead + (size_t) (row0 + t) * k_nb1;
        block_tq6_0 * row_dst = d_tq6 + ((size_t) rec * (size_t) k_keep + (size_t) slot) * (size_t) n_blocks;

        if (type_k == GGML_TYPE_TQ6_0) {
            const size_t nbytes = (size_t) n_blocks * sizeof(block_tq6_0);
            const uint8_t * sb = (const uint8_t *) row_src;
            uint8_t * db = (uint8_t *) row_dst;
            for (size_t bi = tid; bi < nbytes; bi += 128) {
                db[bi] = sb[bi];
            }
            __syncthreads();
        } else {
            // Exact TQ6_0 quantizer (matching set-rows-sjkvarn-rot.cu) on rotated Q8_0 or F16 staging rows.
            for (int b = 0; b < n_blocks; ++b) {
                const float r = load_k_elem_f32(row_src, type_k, b * QK_TQ6 + tid);
                float v2 = r * r;
                for (int off = 16; off > 0; off >>= 1) {
                    v2 += __shfl_xor_sync(0xFFFFFFFF, v2, off, 32);
                }
                if (lane == 0) {
                    s_wsum_v[warp] = v2;
                }
                __syncthreads();
                const float grp_norm = sqrtf(s_wsum_v[0] + s_wsum_v[1] + s_wsum_v[2] + s_wsum_v[3]);
                const float inv_norm = grp_norm > 1e-10f ? 1.0f / grp_norm : 0.0f;
                const uint8_t idx = tq6_nearest_centroid(r * inv_norm);

                block_tq6_0 * blk = row_dst + b;
                const uint8_t my_nibble = idx & 0xF;
                const uint8_t my_high   = (idx >> 4) & 0x3;
                const uint8_t partner_nibble = __shfl_sync(0xFFFFFFFF, my_nibble, lane ^ 1, 32);
                if ((tid & 1) == 0) {
                    blk->qs[tid >> 1] = (uint8_t) (my_nibble | (partner_nibble << 4));
                }
                const int quad = lane & ~3;
                const uint8_t h0 = __shfl_sync(0xFFFFFFFF, my_high, quad + 0, 32);
                const uint8_t h1 = __shfl_sync(0xFFFFFFFF, my_high, quad + 1, 32);
                const uint8_t h2 = __shfl_sync(0xFFFFFFFF, my_high, quad + 2, 32);
                const uint8_t h3 = __shfl_sync(0xFFFFFFFF, my_high, quad + 3, 32);
                if ((tid & 3) == 0) {
                    blk->qh[tid >> 2] = (uint8_t) (h0 | (h1 << 2) | (h2 << 4) | (h3 << 6));
                }

                const float c = TQ6_CENTROIDS[idx];
                float rc = c * c;
                for (int off = 16; off > 0; off >>= 1) {
                    rc += __shfl_xor_sync(0xFFFFFFFF, rc, off, 32);
                }
                if (lane == 0) {
                    s_wsum_r[warp] = rc;
                }
                __syncthreads();
                if (tid == 0) {
                    const float recon_norm = sqrtf(s_wsum_r[0] + s_wsum_r[1] + s_wsum_r[2] + s_wsum_r[3]);
                    blk->norm = __float2half(recon_norm > 1e-10f ? grp_norm / recon_norm : grp_norm);
                }
                __syncthreads();
            }
        }
    }
}

// Phase-1 FA expand-and-substitute kernel (D2 = 128 for D = 256, D2 = 256 for D = 512).
// Expands sink, sealed 4-bit body (with kept K rows replaced from the TQ6_0 side buffer),
// and ring rows into contiguous F16 K_out / V_out scratch.
template <int D2>
static __global__ void k_sj_kvarn_seal_keep_expand(
        const char        * __restrict__ K,
        const char        * __restrict__ V,
        const char        * __restrict__ body,
        const int32_t     * __restrict__ desc,
        const uint64_t    * __restrict__ d_masks,
        const block_tq6_0 * __restrict__ d_tq6,
        const size_t total_records,
        const int    k_keep,
        const size_t k_row_stride,
        const size_t k_head_stride,
        const size_t v_row_stride,
        const size_t v_head_stride,
        half2 * __restrict__ K_out,
        half2 * __restrict__ V_out,
        const int n_out,
        const int head_first) {
    constexpr int rows = 16;
    static_assert(D2 % 32 == 0, "fattn_sj_kvarn_ring_pair_warp requires warp-uniform rows");
    extern __shared__ half2 tile[];

    const int tid  = threadIdx.y * 32 + threadIdx.x;
    const int p0   = blockIdx.x * rows;
    const int head = head_first + blockIdx.y;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 2 * D2, 4, 4, k_head_stride, v_head_stride);
    const size_t out_offset = ((size_t) blockIdx.y * (size_t) n_out + (size_t) p0) * (size_t) D2;
    const float tq6_mag = TQ6_CENTROIDS[32 + threadIdx.x];

    if (p0 >= kv.S && p0 < kv.B) {
        const int group = (p0 - kv.S) / kv.G;
        const int token = (p0 - kv.S) % kv.G;
        const char * rec = fattn_sj_kvarn_rec(kv, group);

        // Decode 4-bit K tile first, then overwrite kept rows from the TQ6_0 side buffer.
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, false>(rec, token, kv, tile, rows);
        __syncthreads();

        uint64_t m0 = 0ULL;
        uint64_t m1 = 0ULL;
        size_t phys_rec = 0;
        if (k_keep > 0 && d_masks != nullptr && d_tq6 != nullptr) {
            const int hkv = desc[GGML_SJKVARN_DESC_HKV];
            const int phys_group = kv.table ? kv.table[group] : group;
            const int64_t pr = (int64_t) phys_group * (int64_t) hkv + (int64_t) head;
            if (pr < 0 || (size_t) pr >= total_records) {
                __trap();
                return;
            }
            phys_rec = (size_t) pr;
            m0 = d_masks[2 * phys_rec + 0];
            m1 = d_masks[2 * phys_rec + 1];
        }

        for (int i = tid; i < rows * D2; i += 256) {
            const int r   = i / D2;
            const int col = i % D2;
            const int t   = token + r;
            half2 kval = tile[i];
            if (k_keep > 0 && d_masks != nullptr && d_tq6 != nullptr) {
                // Warp-uniform because D2 % 32 == 0 and stride is 256 -> all 32 lanes share r and t.
                if (mask_test(m0, m1, t)) {
                    const int slot = mask_slot(m0, m1, t);
                    if (slot < 0 || slot >= k_keep) {
                        __trap();
                        return;
                    }
                    const char * tq6_row = (const char *) (d_tq6 + (phys_rec * (size_t) k_keep + (size_t) slot) * (size_t) (2 * D2 / QK_TQ6));
                    kval = fattn_sj_kvarn_ring_pair_warp(tq6_row, col, GGML_TYPE_TQ6_0, tq6_mag);
                }
            }
            K_out[out_offset + i] = kval;
        }
        __syncthreads();

        // V stays 4-bit in v1.
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, true>(rec, token, kv, tile, rows);
        __syncthreads();
        for (int i = tid; i < rows * D2; i += 256) {
            V_out[out_offset + i] = tile[i];
        }
    } else {
        const int visible_end = desc[GGML_SJKVARN_DESC_N];
        for (int i = tid; i < rows * D2; i += 256) {
            const int pos = p0 + i / D2;
            const int col = i % D2;
            half2 k = make_half2(0.0f, 0.0f);
            half2 v = make_half2(0.0f, 0.0f);
            if (pos < visible_end) {
                const int row = pos < kv.S ? pos : kv.S + (pos - kv.S) % kv.cap;
                const bool f16_sink = pos < kv.S && kv.sink_type == GGML_TYPE_F16;
                const char * kh = K + (size_t) head * k_head_stride;
                const char * vh = V + (size_t) head * v_head_stride;
                k = fattn_sj_kvarn_ring_pair_warp(
                    f16_sink ? fattn_sj_kvarn_sink_row(kh, kv, k_row_stride, row, false) : kh + (size_t) row * k_row_stride,
                    col, f16_sink ? GGML_TYPE_F16 : kv.type_k, tq6_mag);
                v = fattn_sj_kvarn_ring_pair_warp(
                    f16_sink ? fattn_sj_kvarn_sink_row(vh, kv, v_row_stride, row, true) : vh + (size_t) row * v_row_stride,
                    col, f16_sink ? GGML_TYPE_F16 : kv.type_v, tq6_mag);
            }
            K_out[out_offset + i] = k;
            V_out[out_offset + i] = v;
        }
    }
}

static __global__ void k_sj_kvarn_seal_keep_scatter(
        const float * __restrict__ src,
        char        * __restrict__ dst,
        const size_t elements,
        const int    D,
        const int    query_heads,
        const int    head_first,
        const size_t nb0,
        const size_t nb1,
        const size_t nb2) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) {
        return;
    }
    const int channel = (int) (i % (size_t) D);
    const size_t head_row = i / (size_t) D;
    const int head = head_first + (int) (head_row % (size_t) query_heads);
    const size_t row = head_row / (size_t) query_heads;
    *(float *) (dst + row * nb2 + (size_t) head * nb1 + (size_t) channel * nb0) = src[i];
}

struct emu_fa_plan {
    bool   ok              = false;
    int    D               = 0;
    int    heads_per_group = 0;
    size_t kv_elements     = 0;
    size_t out_elements    = 0;
    size_t scratch_bytes   = 0;
};

size_t emu_scratch_budget() {
    static const size_t budget = []() {
        const char * v = getenv("GGML_SJKVARN_SEAL_KEEP_EMU_MIB");
        const long mib = v ? strtol(v, nullptr, 10) : 256;
        return size_t(mib > 0 && mib <= 16384 ? mib : 256) << 20;
    }();
    return budget;
}

emu_fa_plan make_emu_fa_plan(const int cc, const ggml_tensor * dst, const bool fail_closed) {
    emu_fa_plan p;
    if (!get_cfg().emu || dst == nullptr || dst->src[5] == nullptr || dst->src[6] == nullptr) {
        return p;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int D         = (int) Q->ne[0];
    const int bits_pair = ggml_get_op_params_i32(dst, 5);
    const int n_kv      = ggml_get_op_params_i32(dst, 6);
    const int body_type = ggml_get_op_params_i32(dst, 7);

    auto reject = [&](const char * reason) -> emu_fa_plan {
        if (fail_closed) {
            GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: unsupported FA node (%s) [D=%d bits=%d/%d body=%s n_q=%lld n_kv=%d]\n",
                           reason, D, bits_pair >> 8, bits_pair & 0xff, ggml_type_name((ggml_type) body_type),
                           (long long) Q->ne[1], n_kv);
            abort();
        }
        return emu_fa_plan{};
    };

    if (!ampere_mma_available(cc)) {
        return reject("Ampere MMA required");
    }
    if (bits_pair != ((4 << 8) | 4) || body_type != GGML_TYPE_F32) {
        return reject("requires 4/4 scalar SJ-KVaRN body");
    }
    if (D != 256 && D != 512) {
        return reject("requires D=256 or D=512");
    }
    if (K->ne[0] != D || V->ne[0] != D || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
        return reject("requires batch 1 and matching K/V head dim");
    }
    if ((K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) ||
        (V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_Q8_0 && V->type != GGML_TYPE_TQ6_0)) {
        return reject("unsupported staging KV type");
    }
    if (K->ne[2] != V->ne[2] || K->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0 || n_kv <= 0 || n_kv % 256 != 0) {
        return reject("invalid head counts or n_kv padding");
    }
    if (!ggml_is_contiguous(dst) || dst->type != GGML_TYPE_F32) {
        return reject("requires contiguous F32 output");
    }
    const ggml_tensor * body_root = dst->src[5];
    while (body_root->view_src != nullptr) {
        body_root = body_root->view_src;
    }
    if (body_root->buffer != nullptr && ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(body_root->buffer))) {
        return reject("QSA resident body not supported in phase 1");
    }
    if ((reinterpret_cast<uintptr_t>(ggml_cuda_qsa_resident_body(dst->src[5])) & 3) != 0) {
        return reject("tagged resident body pointer not supported in phase 1");
    }
    if (dst->src[7] != nullptr || dst->src[8] != nullptr || ggml_flash_attn_ext_get_lse(dst) != nullptr ||
        ggml_flash_attn_ext_get_lsa_block(dst) > 0) {
        return reject("LSA/LSE/QSA extras not supported in phase 1");
    }
    if (mask == nullptr) {
        return reject("mask required");
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    const int hkv = (int) K->ne[2];
    const int gqa = (int) (Q->ne[2] / K->ne[2]);
    if (D == 512 && (gqa < 2 || mask->ne[2] != 1 || max_bias != 0.0f)) {
        return reject("plain F16 D=512 MMA requires gqa >= 2, shared mask, no ALiBi");
    }

    const size_t kv_per_head  = (size_t) n_kv * (size_t) D;
    const size_t out_per_head = (size_t) Q->ne[1] * (size_t) gqa * (size_t) D;
    const size_t all_heads    = 2 * kv_per_head * sizeof(half) * (size_t) hkv;
    const size_t budget       = emu_scratch_budget();
    int hpg = hkv;
    if (all_heads > budget) {
        const size_t per_head = 2 * kv_per_head * sizeof(half) + out_per_head * sizeof(float);
        hpg = (int) std::max<size_t>(1, std::min<size_t>((size_t) hkv, budget / std::max<size_t>(1, per_head)));
    }
    p.ok              = true;
    p.D               = D;
    p.heads_per_group = hpg;
    p.kv_elements     = kv_per_head * (size_t) hpg;
    p.out_elements    = hpg < hkv ? out_per_head * (size_t) hpg : 0;
    p.scratch_bytes   = 2 * p.kv_elements * sizeof(half) + p.out_elements * sizeof(float);
    return p;
}

} // namespace

bool ggml_cuda_sj_kvarn_seal_keep_emu_enabled() {
    return get_cfg().emu;
}

void ggml_cuda_sj_kvarn_seal_keep_on_seal(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * dst,
        const ggml_tensor * k,
        const ggml_tensor * desc,
        const int D,
        const int G,
        const int hkv,
        const int n_groups,
        const size_t rec_bytes) {
    const seal_keep_config & cfg = get_cfg();
    if (!cfg.emu) {
        return;
    }
    GGML_ASSERT(dst != nullptr && k != nullptr);
    if (D != 256 && D != 512) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: seal requires D=256 or D=512 (got %d)\n", D);
        abort();
    }
    if (G <= 0 || G > MAX_G || (G & (G - 1)) != 0) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: seal requires power-of-two G <= %d (got %d)\n", MAX_G, G);
        abort();
    }
    const ggml_tensor * dst_root = dst;
    while (dst_root->view_src != nullptr) {
        dst_root = dst_root->view_src;
    }
    if (dst_root->buffer != nullptr && ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(dst_root->buffer))) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: QSA resident body not supported\n");
        abort();
    }
    const int n_rec = hkv * n_groups;
    if (n_rec <= 0) {
        return;
    }

    const uint8_t * body_ptr = ggml_cuda_kv_tier_seal_output(dst);
    GGML_ASSERT(body_ptr != nullptr);
    GGML_ASSERT(rec_bytes > 0 && (size_t) ggml_nelements(dst) % rec_bytes == 0);
    const size_t total_records = (size_t) ggml_nelements(dst) / rec_bytes;
    const int k_keep = keep_count(G, cfg.pct);

    size_t side_bytes = 0;
    const side_buf_entry entry = get_or_create_entry(
        ctx.device, body_ptr, total_records, D, G, k_keep, ctx.stream(), &side_bytes);

    static std::atomic_flag seal_logged = ATOMIC_FLAG_INIT;
    if (!seal_logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("SEALTOP5 seal engaged: D=%d G=%d hkv=%d k_keep=%d/%d (%.2f%%) score=%s src_k=%s side_buf=%.2f MiB/layer\n",
                      D, G, hkv, k_keep, G, 100.0 * (double) k_keep / (double) G,
                      score_mode_name(cfg.score), ggml_type_name(k->type),
                      (double) side_bytes / (1024.0 * 1024.0));
    }

    if (k_keep == 0) {
        return;
    }

    k_sj_kvarn_seal_keep<<<n_rec, 128, 0, ctx.stream()>>>(
        (const char *) k->data,
        desc ? (const int32_t *) desc->data : nullptr,
        entry.d_masks,
        entry.d_tq6,
        entry.total_records,
        k->nb[1],
        D,
        G,
        hkv,
        (int) k->type,
        k_keep,
        (int) cfg.score);
    CUDA_CHECK(cudaGetLastError());
}

size_t ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu_alloc_size(const int device, const ggml_tensor * dst) {
    if (!get_cfg().emu) {
        return 0;
    }
    const emu_fa_plan p = make_emu_fa_plan(ggml_cuda_info().devices[device].cc, dst, /*fail_closed=*/false);
    if (!p.ok) {
        return 0;
    }
    const size_t all_heads = 2 * (size_t) ggml_get_op_params_i32(dst, 6) * (size_t) p.D * sizeof(half) * (size_t) dst->src[1]->ne[2];
    return GGML_PAD(ggml_nbytes(dst), 128) + std::max(p.scratch_bytes, std::min(emu_scratch_budget(), all_heads));
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const seal_keep_config & cfg = get_cfg();
    if (!cfg.emu) {
        return false;
    }
    GGML_ASSERT(!ggml_cuda_fattn_sj_kvarn_rot(dst)); // fattn.cu runs rot_unfused before calling this
    const emu_fa_plan plan = make_emu_fa_plan(ggml_cuda_info().devices[ctx.device].cc, dst, /*fail_closed=*/true);
    GGML_ASSERT(plan.ok);

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * body = dst->src[5];
    const ggml_tensor * desc = dst->src[6];

    const int D    = plan.D;
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    const int hkv  = (int) K->ne[2];
    const int gqa  = (int) (Q->ne[2] / K->ne[2]);
    const bool grouped = plan.out_elements > 0;

    side_buf_entry entry;
    const bool have_entry = lookup_entry(ctx.device, body->data, entry);
    if (have_entry) {
        GGML_ASSERT(entry.D == D);
    } else if (cfg.pct > 0.0 && body->data != nullptr) {
        // Pre-allocate zeroed side buffer before any CUDA graph capture so pointers stay stable across sealing.
        const int G = (body->op_params[1] > 0 && body->op_params[1] <= MAX_G) ? body->op_params[1] : 128;
        const ggml_sj_kvarn::layout l = ggml_sj_kvarn::make_layout(D, G, 4, 4);
        if ((size_t) ggml_nelements(body) >= l.bytes && (size_t) ggml_nelements(body) % l.bytes == 0) {
            const size_t total_records = (size_t) ggml_nelements(body) / l.bytes;
            const int k_keep = keep_count(G, cfg.pct);
            entry = get_or_create_entry(ctx.device, body->data, total_records, D, G, k_keep, ctx.stream());
        }
    }

    static std::atomic_flag fa_logged = ATOMIC_FLAG_INIT;
    if (!fa_logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("SEALTOP5 FA engaged: D=%d hkv=%d gqa=%d n_q=%lld n_kv=%d k_keep=%d (hpg=%d, side-buffer TQ6 K substitution -> plain F16 FA)\n",
                      D, hkv, gqa, (long long) Q->ne[1], n_kv, entry.k_keep, plan.heads_per_group);
    }

    const size_t offset = GGML_PAD(ggml_nbytes(dst), 128);
    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && ((uintptr_t) dst->data % 128 == 0) &&
        offset + plan.scratch_bytes <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<half> scratch_pool(ctx.pool());
    half * scratch = reserved ? (half *) ((char *) dst->data + offset)
                              : scratch_pool.alloc((plan.scratch_bytes + sizeof(half) - 1) / sizeof(half));
    float * output = grouped ? (float *) (scratch + 2 * plan.kv_elements) : (float *) dst->data;

    for (int head_first = 0; head_first < hkv; head_first += plan.heads_per_group) {
        const int heads = std::min(plan.heads_per_group, hkv - head_first);
        const size_t elements = (size_t) n_kv * (size_t) D * (size_t) heads;
        const size_t smem = (size_t) 16 * (size_t) (D / 2) * sizeof(half2);
        const ggml_cuda_kernel_launch_params lp(dim3(n_kv / 16, heads, 1), dim3(32, 8, 1), smem, ctx.stream());
        if (D == 512) {
            ggml_cuda_kernel_launch(k_sj_kvarn_seal_keep_expand<256>, lp,
                (const char *) K->data, (const char *) V->data,
                ggml_cuda_qsa_resident_body(body), (const int32_t *) desc->data,
                entry.d_masks, entry.d_tq6, entry.total_records, entry.k_keep,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2],
                (half2 *) scratch, (half2 *) (scratch + elements), n_kv, head_first);
        } else {
            ggml_cuda_kernel_launch(k_sj_kvarn_seal_keep_expand<128>, lp,
                (const char *) K->data, (const char *) V->data,
                ggml_cuda_qsa_resident_body(body), (const int32_t *) desc->data,
                entry.d_masks, entry.d_tq6, entry.total_records, entry.k_keep,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2],
                (half2 *) scratch, (half2 *) (scratch + elements), n_kv, head_first);
        }
        CUDA_CHECK(cudaGetLastError());

        ggml_tensor q = *Q;
        q.ne[2] = heads * gqa;
        q.nb[3] = q.nb[2] * q.ne[2];
        q.data = (char *) Q->data + (size_t) head_first * (size_t) gqa * Q->nb[2];
        q.view_src = nullptr;
        q.view_offs = 0;

        ggml_tensor k = *K;
        ggml_tensor v = *V;
        for (ggml_tensor * t : {&k, &v}) {
            t->type = GGML_TYPE_F16;
            t->ne[1] = n_kv;
            t->ne[2] = heads;
            t->nb[0] = sizeof(half);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                t->nb[d] = t->nb[d - 1] * t->ne[d - 1];
            }
            t->view_src = nullptr;
            t->view_offs = 0;
            t->buffer = nullptr;
        }
        k.data = scratch;
        v.data = scratch + elements;

        ggml_tensor m = *mask;
        if (grouped && mask->ne[2] != 1) {
            m.ne[2] = heads * gqa;
            m.nb[3] = m.nb[2] * m.ne[2];
            m.data = (char *) mask->data + (size_t) head_first * (size_t) gqa * mask->nb[2];
            m.view_src = nullptr;
            m.view_offs = 0;
        }

        ggml_tensor out = *dst;
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            out.src[i] = nullptr;
        }
        out.src[0] = &q;
        out.src[1] = &k;
        out.src[2] = &v;
        out.src[3] = &m;
        out.src[4] = dst->src[4];
        for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) {
            ggml_set_op_params_i32(&out, i, 0);
        }
        out.buffer = nullptr;
        out.view_src = nullptr;
        out.view_offs = 0;

        ggml_tensor sinks;
        if (grouped) {
            out.ne[1] = q.ne[2];
            out.nb[0] = sizeof(float);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                out.nb[d] = out.nb[d - 1] * out.ne[d - 1];
            }
            out.data = output;
            if (dst->src[4] != nullptr) {
                sinks = *dst->src[4];
                sinks.ne[0] = q.ne[2];
                sinks.data = (char *) sinks.data + (size_t) head_first * (size_t) gqa * sinks.nb[0];
                sinks.view_src = nullptr;
                sinks.view_offs = 0;
                out.src[4] = &sinks;
            }
        }

        ggml_cuda_flash_attn_ext(ctx, &out);

        if (grouped) {
            const size_t n = (size_t) Q->ne[1] * (size_t) gqa * (size_t) heads * (size_t) D;
            ggml_cuda_kernel_launch(
                k_sj_kvarn_seal_keep_scatter,
                ggml_cuda_kernel_launch_params(dim3((unsigned int) ((n + 255) / 256)), dim3(256), 0, ctx.stream()),
                (const float *) output, (char *) dst->data, n, D, heads * gqa, head_first * gqa,
                dst->nb[0], dst->nb[1], dst->nb[2]);
            CUDA_CHECK(cudaGetLastError());
        }
    }

    return true;
}
