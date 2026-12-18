// Mixed-precision SJ-KVaRN seal (SEALTOP5, phase 1 quality-only emulation).
//
// When LLAMA_SJKVARN_SEAL_KEEP_EMU=1:
// - At seal time, the 4-bit body is written untouched by sjkvarn-seal.cu, and this file's
//   seal-keep kernel scores every K row in each newly sealed G-row group by either per-row
//   max-abs (LLAMA_SJKVARN_SEAL_KEEP_SCORE=maxabs, default) or per-row L2 energy (score=l2)
//   of the rotated key, selects the exact top k_keep rows (~LLAMA_SJKVARN_SEAL_KEEP_PCT%),
//   and stores exact block_tq6_0 copies of those K rows in a device side buffer bound to
//   (device, owner_buf, body_ptr). V stays 4-bit.
// - At attention time, every 4/4 scalar SJ-KVaRN node (D=256 or D=512, any n_q >= 1) expands
//   sink/body/ring into temporary F16 K/V scratch, substituting the kept K rows from the TQ6
//   side buffer via the exact ring TQ6 warp decoder, then runs plain F16 FlashAttention.
// - Side buffers are bound to the owning cache buffer (freed/invalidated on buffer free, clear,
//   or direct host/copy writes to the body range), and CUDA graph capture is disabled for EMU
//   nodes so pointers never outlive their owning buffer or get baked into captured graphs.
//
// With LLAMA_SJKVARN_SEAL_KEEP_EMU unset/0 (default) and LLAMA_SJKVARN_SEAL_KEEP_PCT unset/0:
// only the one-time env check runs; no side buffers allocate, no score env is parsed, no
// emulation kernels or dispatch changes execute, and base behavior is byte-identical.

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
#include <memory>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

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
        const char * e_emu = getenv("LLAMA_SJKVARN_SEAL_KEEP_EMU");
        const char * e_pct = getenv("LLAMA_SJKVARN_SEAL_KEEP_PCT");
        if (!parse_emu(e_emu, c.emu)) {
            GGML_LOG_ERROR("SEALTOP5: invalid LLAMA_SJKVARN_SEAL_KEEP_EMU='%s' (expected 0 or 1)\n", e_emu);
            abort();
        }
        if (!parse_pct(e_pct, c.pct)) {
            GGML_LOG_ERROR("SEALTOP5: invalid LLAMA_SJKVARN_SEAL_KEEP_PCT='%s' (expected number in [0, 100])\n", e_pct);
            abort();
        }
        if (c.pct > 0.0 && !c.emu) {
            GGML_LOG_ERROR("SEALTOP5: LLAMA_SJKVARN_SEAL_KEEP_PCT=%.2f requires LLAMA_SJKVARN_SEAL_KEEP_EMU=1 in phase 1\n", c.pct);
            abort();
        }
        if (!c.emu) {
            // Switch OFF: do not parse score env or log anything.
            return c;
        }
        const char * e_score = getenv("LLAMA_SJKVARN_SEAL_KEEP_SCORE");
        if (!parse_score(e_score, c.score)) {
            GGML_LOG_ERROR("SEALTOP5: invalid LLAMA_SJKVARN_SEAL_KEEP_SCORE='%s' (expected maxabs or l2)\n", e_score);
            abort();
        }
        GGML_LOG_WARN("SEALTOP5 config (phase-1 EMU): keep_pct=%.2f%% score=%s "
                      "(exact TQ6_0 side-buffer K substitution in FA; 4-bit body untouched, V stays 4-bit; "
                      "config only - see execution/summary logs for actual counts)\n",
                      c.pct, score_mode_name(c.score));
        return c;
    }();
    return cfg;
}

enum stat_idx : int {
    STAT_SEAL_RECORDS_WRITTEN = 0,
    STAT_SEAL_ROWS_KEPT       = 1,
    STAT_SEAL_ROWS_TOTAL      = 2,
    STAT_FA_BODY_ROWS_READ    = 3,
    STAT_FA_ROWS_SUBSTITUTED  = 4,
    STAT_COUNT                = 5,
};

std::atomic<size_t> g_active_entries{0};
std::atomic<size_t> g_active_bytes{0};
std::atomic<uint64_t> g_next_generation{1};
std::atomic<bool> g_seal_exec_logged{false};
std::atomic<bool> g_fa_sub_logged{false};

struct side_buf_entry {
    int                   device        = -1;
    ggml_backend_buffer_t owner_buf     = nullptr;
    const void          * body_ptr      = nullptr;
    size_t                body_bytes    = 0;
    size_t                total_records = 0;
    int                   D             = 0;
    int                   G             = 0;
    int                   hkv           = 0;
    int                   k_keep        = 0;
    uint64_t              generation    = 0;
    size_t                alloc_bytes   = 0;
    uint64_t            * d_masks       = nullptr; // [total_records * 2]
    block_tq6_0         * d_tq6         = nullptr; // [total_records * k_keep * (D / QK_TQ6)]
    unsigned long long  * d_stats       = nullptr; // [STAT_COUNT]
    unsigned long long  * d_head_kept   = nullptr; // [hkv]
    unsigned long long  * d_head_total  = nullptr; // [hkv]
    unsigned long long  * d_fa_head_sub = nullptr; // [hkv]
    unsigned long long  * d_fa_head_tot = nullptr; // [hkv]
    bool                  log_on_retire = false;

    ~side_buf_entry() {
        if (device < 0 || (d_masks == nullptr && d_tq6 == nullptr && d_stats == nullptr &&
                d_head_kept == nullptr && d_head_total == nullptr &&
                d_fa_head_sub == nullptr && d_fa_head_tot == nullptr)) {
            return;
        }
        int prev_dev = -1;
        const cudaError_t get_err = cudaGetDevice(&prev_dev);
        if (get_err == cudaErrorCudartUnloading) {
            return;
        }
        if (prev_dev != device) {
            if (cudaSetDevice(device) == cudaErrorCudartUnloading) {
                return;
            }
        }
        // Synchronize the owning device so no in-flight stream references these allocations.
        const cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err == cudaErrorCudartUnloading) {
            return;
        }

        if (log_on_retire && sync_err == cudaSuccess && d_stats != nullptr) {
            unsigned long long st[STAT_COUNT] = {};
            std::vector<unsigned long long> hk(hkv > 0 ? (size_t) hkv : 0, 0);
            std::vector<unsigned long long> ht(hkv > 0 ? (size_t) hkv : 0, 0);
            std::vector<unsigned long long> fs(hkv > 0 ? (size_t) hkv : 0, 0);
            std::vector<unsigned long long> ft(hkv > 0 ? (size_t) hkv : 0, 0);
            const bool st_ok = cudaMemcpy(st, d_stats, sizeof(st), cudaMemcpyDeviceToHost) == cudaSuccess;
            if (st_ok && hkv > 0 && d_head_kept != nullptr && d_head_total != nullptr &&
                    d_fa_head_sub != nullptr && d_fa_head_tot != nullptr) {
                (void) cudaMemcpy(hk.data(), d_head_kept,   (size_t) hkv * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                (void) cudaMemcpy(ht.data(), d_head_total,  (size_t) hkv * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                (void) cudaMemcpy(fs.data(), d_fa_head_sub, (size_t) hkv * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
                (void) cudaMemcpy(ft.data(), d_fa_head_tot, (size_t) hkv * sizeof(unsigned long long), cudaMemcpyDeviceToHost);
            }
            if (st_ok) {
                const double seal_pct = st[STAT_SEAL_ROWS_TOTAL] > 0
                    ? 100.0 * (double) st[STAT_SEAL_ROWS_KEPT] / (double) st[STAT_SEAL_ROWS_TOTAL] : 0.0;
                const double fa_pct = st[STAT_FA_BODY_ROWS_READ] > 0
                    ? 100.0 * (double) st[STAT_FA_ROWS_SUBSTITUTED] / (double) st[STAT_FA_BODY_ROWS_READ] : 0.0;
                std::string per_head;
                char buf[96];
                for (int h = 0; h < hkv; ++h) {
                    const double hp = ht[h] > 0 ? 100.0 * (double) hk[h] / (double) ht[h] : 0.0;
                    const double fp = ft[h] > 0 ? 100.0 * (double) fs[h] / (double) ft[h] : 0.0;
                    if (h > 0) {
                        per_head += " ";
                    }
                    snprintf(buf, sizeof(buf), "h%d:seal=%llu/%llu(%.2f%%),fa=%llu/%llu(%.2f%%)",
                             h, hk[h], ht[h], hp, fs[h], ft[h], fp);
                    per_head += buf;
                }
                GGML_LOG_WARN("SEALTOP5 summary: gen=%llu D=%d G=%d hkv=%d k_keep=%d/%d "
                              "seal_records=%llu seal_rows_kept=%llu/%llu (%.2f%%) "
                              "fa_rows_sub=%llu/%llu (%.2f%%) active_entries=%zu active_bytes=%zu per_head=[%s]\n",
                              (unsigned long long) generation, D, G, hkv, k_keep, G,
                              st[STAT_SEAL_RECORDS_WRITTEN], st[STAT_SEAL_ROWS_KEPT], st[STAT_SEAL_ROWS_TOTAL], seal_pct,
                              st[STAT_FA_ROWS_SUBSTITUTED], st[STAT_FA_BODY_ROWS_READ], fa_pct,
                              g_active_entries.load(std::memory_order_acquire),
                              g_active_bytes.load(std::memory_order_acquire),
                              per_head.c_str());
            }
        }

        if (d_masks       != nullptr) { (void) cudaFree(d_masks);       d_masks       = nullptr; }
        if (d_tq6         != nullptr) { (void) cudaFree(d_tq6);         d_tq6         = nullptr; }
        if (d_stats       != nullptr) { (void) cudaFree(d_stats);       d_stats       = nullptr; }
        if (d_head_kept   != nullptr) { (void) cudaFree(d_head_kept);   d_head_kept   = nullptr; }
        if (d_head_total  != nullptr) { (void) cudaFree(d_head_total);  d_head_total  = nullptr; }
        if (d_fa_head_sub != nullptr) { (void) cudaFree(d_fa_head_sub); d_fa_head_sub = nullptr; }
        if (d_fa_head_tot != nullptr) { (void) cudaFree(d_fa_head_tot); d_fa_head_tot = nullptr; }

        if (prev_dev >= 0 && prev_dev != device) {
            (void) cudaSetDevice(prev_dev);
        }
    }
};

struct side_buf_key {
    int                   device;
    ggml_backend_buffer_t owner_buf;
    const void          * body_ptr;

    bool operator<(const side_buf_key & o) const {
        return std::tie(device, owner_buf, body_ptr) < std::tie(o.device, o.owner_buf, o.body_ptr);
    }
};

struct side_buf_registry {
    std::mutex mu;
    std::map<side_buf_key, std::shared_ptr<side_buf_entry>> entries;
};

// Intentionally leaked singleton so process teardown never calls cudaFree after CUDA runtime unload.
// Normal cache/buffer destruction frees all entries deterministically via on_buffer_free.
side_buf_registry & get_registry() {
    static side_buf_registry * reg = new side_buf_registry();
    return *reg;
}

const ggml_tensor * root_tensor(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

void assert_not_capturing(cudaStream_t stream, const char * where) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
        GGML_LOG_ERROR("SEALTOP5: %s cannot run during CUDA graph capture\n", where);
        abort();
    }
}

std::shared_ptr<side_buf_entry> get_or_create_entry(
        int device,
        ggml_backend_buffer_t owner_buf,
        const void * body_ptr,
        size_t body_bytes,
        size_t total_records,
        int D,
        int G,
        int hkv,
        int k_keep,
        cudaStream_t stream,
        size_t * out_bytes = nullptr) {
    GGML_ASSERT(owner_buf != nullptr);
    GGML_ASSERT(body_ptr != nullptr);
    GGML_ASSERT(body_bytes > 0);
    GGML_ASSERT(total_records > 0);
    GGML_ASSERT(D > 0 && D % QK_TQ6 == 0);
    GGML_ASSERT(G > 0 && G <= MAX_G);
    GGML_ASSERT(hkv > 0);
    GGML_ASSERT(k_keep >= 0 && k_keep <= G);

    side_buf_registry & reg = get_registry();
    const side_buf_key key{ device, owner_buf, body_ptr };

    {
        std::lock_guard<std::mutex> lock(reg.mu);
        auto it = reg.entries.find(key);
        if (it != reg.entries.end()) {
            const auto & cur = it->second;
            if (cur->body_bytes == body_bytes &&
                    cur->total_records == total_records &&
                    cur->D == D &&
                    cur->G == G &&
                    cur->hkv == hkv &&
                    cur->k_keep == k_keep) {
                if (out_bytes) {
                    *out_bytes = cur->alloc_bytes;
                }
                return cur;
            }
        }
    }

    assert_not_capturing(stream, "get_or_create_entry");

    // Allocate the new entry outside the registry mutex; retire any mismatched entry outside
    // the mutex too so device synchronization never stalls registry lookups.
    auto fresh = std::make_shared<side_buf_entry>();
    fresh->device        = device;
    fresh->owner_buf     = owner_buf;
    fresh->body_ptr      = body_ptr;
    fresh->body_bytes    = body_bytes;
    fresh->total_records = total_records;
    fresh->D             = D;
    fresh->G             = G;
    fresh->hkv           = hkv;
    fresh->k_keep        = k_keep;
    fresh->generation    = g_next_generation.fetch_add(1, std::memory_order_relaxed);
    fresh->log_on_retire = true;

    const int prev_dev = ggml_cuda_get_device();
    if (prev_dev != device) {
        ggml_cuda_set_device(device);
    }

    const size_t mask_bytes = k_keep > 0 ? total_records * 2 * sizeof(uint64_t) : 0;
    const size_t tq6_bytes  = k_keep > 0 ? total_records * (size_t) k_keep * (size_t) (D / QK_TQ6) * sizeof(block_tq6_0) : 0;
    const size_t stat_bytes = STAT_COUNT * sizeof(unsigned long long);
    const size_t head_bytes = (size_t) hkv * sizeof(unsigned long long);

    if (mask_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&fresh->d_masks, mask_bytes));
        CUDA_CHECK(cudaMemsetAsync(fresh->d_masks, 0, mask_bytes, stream));
    }
    if (tq6_bytes > 0) {
        CUDA_CHECK(cudaMalloc(&fresh->d_tq6, tq6_bytes));
        CUDA_CHECK(cudaMemsetAsync(fresh->d_tq6, 0, tq6_bytes, stream));
    }
    CUDA_CHECK(cudaMalloc(&fresh->d_stats, stat_bytes));
    CUDA_CHECK(cudaMemsetAsync(fresh->d_stats, 0, stat_bytes, stream));
    CUDA_CHECK(cudaMalloc(&fresh->d_head_kept, head_bytes));
    CUDA_CHECK(cudaMemsetAsync(fresh->d_head_kept, 0, head_bytes, stream));
    CUDA_CHECK(cudaMalloc(&fresh->d_head_total, head_bytes));
    CUDA_CHECK(cudaMemsetAsync(fresh->d_head_total, 0, head_bytes, stream));
    CUDA_CHECK(cudaMalloc(&fresh->d_fa_head_sub, head_bytes));
    CUDA_CHECK(cudaMemsetAsync(fresh->d_fa_head_sub, 0, head_bytes, stream));
    CUDA_CHECK(cudaMalloc(&fresh->d_fa_head_tot, head_bytes));
    CUDA_CHECK(cudaMemsetAsync(fresh->d_fa_head_tot, 0, head_bytes, stream));

    if (prev_dev != device) {
        ggml_cuda_set_device(prev_dev);
    }

    fresh->alloc_bytes = mask_bytes + tq6_bytes;

    std::shared_ptr<side_buf_entry> retired;
    {
        std::lock_guard<std::mutex> lock(reg.mu);
        auto it = reg.entries.find(key);
        if (it != reg.entries.end()) {
            const auto & cur = it->second;
            if (cur->body_bytes == body_bytes &&
                    cur->total_records == total_records &&
                    cur->D == D &&
                    cur->G == G &&
                    cur->hkv == hkv &&
                    cur->k_keep == k_keep) {
                // Another thread created the matching entry concurrently.
                fresh->log_on_retire = false;
                if (out_bytes) {
                    *out_bytes = cur->alloc_bytes;
                }
                return cur;
            }
            retired = std::move(it->second);
            g_active_bytes.fetch_sub(retired->alloc_bytes, std::memory_order_release);
            it->second = fresh;
            g_active_bytes.fetch_add(fresh->alloc_bytes, std::memory_order_release);
        } else {
            reg.entries.emplace(key, fresh);
            g_active_entries.fetch_add(1, std::memory_order_release);
            g_active_bytes.fetch_add(fresh->alloc_bytes, std::memory_order_release);
        }
    }

    if (out_bytes) {
        *out_bytes = fresh->alloc_bytes;
    }
    // `retired` drops out of scope here (outside mutex) and safely syncs + frees.
    return fresh;
}

std::shared_ptr<side_buf_entry> lookup_entry(
        int device, ggml_backend_buffer_t owner_buf, const void * body_ptr) {
    if (g_active_entries.load(std::memory_order_acquire) == 0 || owner_buf == nullptr || body_ptr == nullptr) {
        return nullptr;
    }
    side_buf_registry & reg = get_registry();
    std::lock_guard<std::mutex> lock(reg.mu);
    const auto it = reg.entries.find(side_buf_key{ device, owner_buf, body_ptr });
    if (it == reg.entries.end()) {
        return nullptr;
    }
    return it->second;
}

void evict_entries_for_buffer(ggml_backend_buffer_t buffer, bool log_summary) {
    if (buffer == nullptr || g_active_entries.load(std::memory_order_acquire) == 0) {
        return;
    }
    std::vector<std::shared_ptr<side_buf_entry>> retired;
    {
        side_buf_registry & reg = get_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        for (auto it = reg.entries.begin(); it != reg.entries.end(); ) {
            if (it->first.owner_buf == buffer) {
                it->second->log_on_retire = log_summary;
                g_active_entries.fetch_sub(1, std::memory_order_release);
                g_active_bytes.fetch_sub(it->second->alloc_bytes, std::memory_order_release);
                retired.push_back(std::move(it->second));
                it = reg.entries.erase(it);
            } else {
                ++it;
            }
        }
    }
    // Destroy retired entries outside mutex; each destructor syncs device and frees VRAM.
    retired.clear();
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
// 128-bit mask, stores exact block_tq6_0 copies for each kept row in ascending t order,
// and increments device execution counters only for records actually written.
static __global__ void k_sj_kvarn_seal_keep(
        const char          * __restrict__ ksrc,
        const int32_t       * __restrict__ desc,
        uint64_t            * __restrict__ d_masks,
        block_tq6_0         * __restrict__ d_tq6,
        unsigned long long  * __restrict__ d_stats,
        unsigned long long  * __restrict__ d_head_kept,
        unsigned long long  * __restrict__ d_head_total,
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
        if (tid == 0 && d_masks != nullptr) {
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

    // Step 1: per-row outlier score over the exact rotated key channels [0, D) quantized by sjkvarn-seal.cu.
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
        if (cnt != k_keep) {
            __trap();
            return;
        }
        d_masks[2 * (size_t) rec + 0] = m0;
        d_masks[2 * (size_t) rec + 1] = m1;
        if (d_stats != nullptr) {
            atomicAdd(&d_stats[STAT_SEAL_RECORDS_WRITTEN], 1ULL);
            atomicAdd(&d_stats[STAT_SEAL_ROWS_KEPT], (unsigned long long) cnt);
            atomicAdd(&d_stats[STAT_SEAL_ROWS_TOTAL], (unsigned long long) G);
        }
        if (d_head_kept != nullptr && d_head_total != nullptr && h >= 0 && h < hkv) {
            atomicAdd(&d_head_kept[h], (unsigned long long) cnt);
            atomicAdd(&d_head_total[h], (unsigned long long) G);
        }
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
// Fails closed (__trap) if any sealed body tile is read under k_keep > 0 without a valid
// side-buffer mask containing exactly k_keep bits (e.g. unsealed/restored/overwritten body).
template <int D2>
static __global__ void k_sj_kvarn_seal_keep_expand(
        const char          * __restrict__ K,
        const char          * __restrict__ V,
        const char          * __restrict__ body,
        const int32_t       * __restrict__ desc,
        const uint64_t      * __restrict__ d_masks,
        const block_tq6_0   * __restrict__ d_tq6,
        unsigned long long  * __restrict__ d_stats,
        unsigned long long  * __restrict__ d_fa_head_sub,
        unsigned long long  * __restrict__ d_fa_head_tot,
        const size_t total_records,
        const int    hkv_entry,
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
        if (k_keep > 0) {
            if (d_masks == nullptr || d_tq6 == nullptr) {
                __trap();
                return;
            }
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
            if (popcnt64(m0) + popcnt64(m1) != k_keep) {
                __trap();
                return;
            }
        }

        for (int i = tid; i < rows * D2; i += 256) {
            const int r   = i / D2;
            const int col = i % D2;
            const int t   = token + r;
            half2 kval = tile[i];
            bool substituted = false;
            if (k_keep > 0) {
                // Warp-uniform because D2 % 32 == 0 and stride is 256 -> all 32 lanes share r and t.
                if (mask_test(m0, m1, t)) {
                    const int slot = mask_slot(m0, m1, t);
                    if (slot < 0 || slot >= k_keep) {
                        __trap();
                        return;
                    }
                    const char * tq6_row = (const char *) (d_tq6 + (phys_rec * (size_t) k_keep + (size_t) slot) * (size_t) (2 * D2 / QK_TQ6));
                    kval = fattn_sj_kvarn_ring_pair_warp(tq6_row, col, GGML_TYPE_TQ6_0, tq6_mag);
                    substituted = true;
                }
            }
            if (col == 0) {
                if (d_stats != nullptr) {
                    atomicAdd(&d_stats[STAT_FA_BODY_ROWS_READ], 1ULL);
                    if (substituted) {
                        atomicAdd(&d_stats[STAT_FA_ROWS_SUBSTITUTED], 1ULL);
                    }
                }
                if (d_fa_head_tot != nullptr && head >= 0 && head < hkv_entry) {
                    atomicAdd(&d_fa_head_tot[head], 1ULL);
                    if (substituted && d_fa_head_sub != nullptr) {
                        atomicAdd(&d_fa_head_sub[head], 1ULL);
                    }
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

static __global__ void k_sj_kvarn_seal_keep_gather_q(
        const char * __restrict__ src,
        float      * __restrict__ dst,
        const size_t elements,
        const int    D,
        const int    nq,
        const int    head_first_q,
        const size_t nb0,
        const size_t nb1,
        const size_t nb2) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) {
        return;
    }
    const int d = (int) (i % (size_t) D);
    const size_t t = i / (size_t) D;
    const int q = (int) (t % (size_t) nq);
    const int h = head_first_q + (int) (t / (size_t) nq);
    dst[i] = *(const float *) (src + (size_t) h * nb2 + (size_t) q * nb1 + (size_t) d * nb0);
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
    bool   need_q_copy     = false;
    int    D               = 0;
    int    heads_per_group = 0;
    size_t kv_elements     = 0;
    size_t out_elements    = 0;
    size_t q_elements      = 0;
    size_t q_offset_bytes  = 0;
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

struct plain_f16_fa_desc {
    ggml_tensor q;
    ggml_tensor k;
    ggml_tensor v;
    ggml_tensor m;
    ggml_tensor sinks;
    ggml_tensor out;
};

// Shared descriptor builder used by BOTH make_emu_fa_plan (for exact dispatcher validation via
// ggml_cuda_flash_attn_ext_supported) and execution so matcher and dispatcher cannot drift.
void build_plain_f16_fa_desc(
        plain_f16_fa_desc & d,
        const ggml_tensor * dst,
        const int n_kv,
        const int head_first,
        const int heads,
        const int gqa,
        const bool grouped,
        const bool need_q_copy,
        void * q_scratch,
        void * k_scratch,
        void * v_scratch,
        void * out_scratch) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    d.q = *Q;
    d.q.ne[2] = heads * gqa;
    if (need_q_copy) {
        d.q.nb[0] = sizeof(float);
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            d.q.nb[i] = d.q.nb[i - 1] * d.q.ne[i - 1];
        }
        d.q.data = q_scratch;
    } else {
        d.q.nb[3] = d.q.nb[2] * d.q.ne[2];
        d.q.data = Q->data ? (char *) Q->data + (size_t) head_first * (size_t) gqa * Q->nb[2] : nullptr;
    }
    d.q.view_src  = nullptr;
    d.q.view_offs = 0;
    d.q.buffer    = nullptr;

    d.k = *K;
    d.v = *V;
    for (ggml_tensor * t : {&d.k, &d.v}) {
        t->type  = GGML_TYPE_F16;
        t->ne[1] = n_kv;
        t->ne[2] = heads;
        t->nb[0] = sizeof(half);
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            t->nb[i] = t->nb[i - 1] * t->ne[i - 1];
        }
        t->view_src  = nullptr;
        t->view_offs = 0;
        t->buffer    = nullptr;
    }
    d.k.data = k_scratch;
    d.v.data = v_scratch;

    d.m = *mask;
    if (grouped && mask->ne[2] != 1) {
        d.m.ne[2] = heads * gqa;
        d.m.nb[3] = d.m.nb[2] * d.m.ne[2];
        d.m.data = mask->data ? (char *) mask->data + (size_t) head_first * (size_t) gqa * mask->nb[2] : nullptr;
        d.m.view_src  = nullptr;
        d.m.view_offs = 0;
    }

    d.out = *dst;
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        d.out.src[i] = nullptr;
    }
    d.out.src[0] = &d.q;
    d.out.src[1] = &d.k;
    d.out.src[2] = &d.v;
    d.out.src[3] = &d.m;
    d.out.src[4] = dst->src[4];
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) {
        ggml_set_op_params_i32(&d.out, i, 0);
    }
    d.out.buffer    = nullptr;
    d.out.view_src  = nullptr;
    d.out.view_offs = 0;

    if (grouped) {
        d.out.ne[1] = d.q.ne[2];
        d.out.nb[0] = sizeof(float);
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            d.out.nb[i] = d.out.nb[i - 1] * d.out.ne[i - 1];
        }
        d.out.data = out_scratch;
        if (dst->src[4] != nullptr) {
            d.sinks = *dst->src[4];
            d.sinks.ne[0] = d.q.ne[2];
            d.sinks.data = d.sinks.data ? (char *) d.sinks.data + (size_t) head_first * (size_t) gqa * d.sinks.nb[0] : nullptr;
            d.sinks.view_src  = nullptr;
            d.sinks.view_offs = 0;
            d.out.src[4] = &d.sinks;
        }
    }
}

emu_fa_plan make_emu_fa_plan(const int device, const ggml_tensor * dst, const bool fail_closed) {
    emu_fa_plan p;
    if (!get_cfg().emu || dst == nullptr || dst->src[5] == nullptr || dst->src[6] == nullptr) {
        return p;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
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
    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float)) {
        return reject("requires F32 Q with contiguous inner dim");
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
    const ggml_tensor * body_root = root_tensor(dst->src[5]);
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

    const int hkv = (int) K->ne[2];
    const int gqa = (int) (Q->ne[2] / K->ne[2]);

    // If Q has any non-16-byte-aligned higher stride or offset (permitted by SJ-KVaRN's own
    // matcher, which only checks Q->nb[1] % 16 == 0, but rejected by plain F16 D=512 MMA's
    // gqa_opt_applies check across all dims), materialize a contiguous 16-byte-aligned Q copy.
    bool need_q_copy = (Q->view_offs % 16 != 0) || (Q->data != nullptr && ((uintptr_t) Q->data % 16 != 0));
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (Q->nb[i] % 16 != 0) {
            need_q_copy = true;
            break;
        }
    }

    const size_t kv_per_head  = (size_t) n_kv * (size_t) D;
    const size_t out_per_head = (size_t) Q->ne[1] * (size_t) gqa * (size_t) D;
    const size_t q_per_head   = need_q_copy ? out_per_head : 0;
    const size_t all_heads    = 2 * kv_per_head * sizeof(half) * (size_t) hkv + q_per_head * sizeof(float) * (size_t) hkv;
    const size_t budget       = emu_scratch_budget();
    int hpg = hkv;
    if (all_heads > budget) {
        const size_t per_head = 2 * kv_per_head * sizeof(half) + out_per_head * sizeof(float) + q_per_head * sizeof(float);
        hpg = (int) std::max<size_t>(1, std::min<size_t>((size_t) hkv, budget / std::max<size_t>(1, per_head)));
    }

    const bool grouped = hpg < hkv;
    // Validate the exact constructed plain F16 FA descriptor(s) against the real dispatcher.
    auto check_group = [&](int head_first, int heads) -> bool {
        plain_f16_fa_desc d;
        build_plain_f16_fa_desc(d, dst, n_kv, head_first, heads, gqa, grouped, need_q_copy,
                                nullptr, nullptr, nullptr, nullptr);
        return ggml_cuda_flash_attn_ext_supported(device, &d.out);
    };
    if (!check_group(0, hpg)) {
        return reject("delegated plain F16 FA dispatcher rejects constructed node");
    }
    const int rem = hkv % hpg;
    if (rem > 0 && !check_group(hkv - rem, rem)) {
        return reject("delegated plain F16 FA dispatcher rejects tail head group");
    }

    const size_t kv_elems  = kv_per_head * (size_t) hpg;
    const size_t out_elems = grouped ? out_per_head * (size_t) hpg : 0;
    const size_t q_elems   = q_per_head * (size_t) hpg;
    const size_t q_off     = GGML_PAD(2 * kv_elems * sizeof(half) + out_elems * sizeof(float), 128);

    p.ok              = true;
    p.need_q_copy     = need_q_copy;
    p.D               = D;
    p.heads_per_group = hpg;
    p.kv_elements     = kv_elems;
    p.out_elements    = out_elems;
    p.q_elements      = q_elems;
    p.q_offset_bytes  = q_off;
    p.scratch_bytes   = q_off + q_elems * sizeof(float);
    return p;
}

} // namespace

bool ggml_cuda_sj_kvarn_seal_keep_emu_enabled() {
    return get_cfg().emu;
}

void ggml_cuda_sj_kvarn_seal_keep_on_buffer_free(ggml_backend_buffer_t buffer) {
    evict_entries_for_buffer(buffer, /*log_summary=*/true);
}

void ggml_cuda_sj_kvarn_seal_keep_on_buffer_clear(ggml_backend_buffer_t buffer) {
    evict_entries_for_buffer(buffer, /*log_summary=*/false);
}

void ggml_cuda_sj_kvarn_seal_keep_on_tensor_write(const ggml_tensor * tensor, size_t offset, size_t size) {
    if (tensor == nullptr || size == 0 || g_active_entries.load(std::memory_order_acquire) == 0) {
        return;
    }
    const ggml_tensor * root = root_tensor(tensor);
    ggml_backend_buffer_t owner_buf = root != nullptr ? root->buffer : nullptr;
    if (owner_buf == nullptr || tensor->data == nullptr) {
        return;
    }
    const uintptr_t w0 = reinterpret_cast<uintptr_t>(tensor->data) + offset;
    const uintptr_t w1 = w0 + size;
    if (w1 < w0) {
        return;
    }

    std::vector<std::shared_ptr<side_buf_entry>> retired;
    {
        side_buf_registry & reg = get_registry();
        std::lock_guard<std::mutex> lock(reg.mu);
        for (auto it = reg.entries.begin(); it != reg.entries.end(); ) {
            if (it->first.owner_buf == owner_buf) {
                const uintptr_t b0 = reinterpret_cast<uintptr_t>(it->second->body_ptr);
                const uintptr_t b1 = b0 + it->second->body_bytes;
                if (w0 < b1 && b0 < w1) {
                    it->second->log_on_retire = false;
                    g_active_entries.fetch_sub(1, std::memory_order_release);
                    g_active_bytes.fetch_sub(it->second->alloc_bytes, std::memory_order_release);
                    retired.push_back(std::move(it->second));
                    it = reg.entries.erase(it);
                    continue;
                }
            }
            ++it;
        }
    }
    retired.clear();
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
    assert_not_capturing(ctx.stream(), "ggml_cuda_sj_kvarn_seal_keep_on_seal");
    if (D != 256 && D != 512) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: seal requires D=256 or D=512 (got %d)\n", D);
        abort();
    }
    if (G <= 0 || G > MAX_G || (G & (G - 1)) != 0) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: seal requires power-of-two G <= %d (got %d)\n", MAX_G, G);
        abort();
    }
    const ggml_tensor * dst_root = root_tensor(dst);
    ggml_backend_buffer_t owner_buf = dst_root != nullptr ? dst_root->buffer : nullptr;
    if (owner_buf == nullptr) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: sealed body has no owning backend buffer\n");
        abort();
    }
    if (ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(owner_buf))) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: QSA resident body not supported\n");
        abort();
    }
    const int n_rec = hkv * n_groups;
    if (n_rec <= 0) {
        return;
    }

    const void * body_ptr = dst->data;
    if (body_ptr == nullptr || ggml_cuda_kv_tier_seal_output(dst) != body_ptr) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: kv-tier Stage 2/3 device-map body not supported\n");
        abort();
    }
    const size_t body_bytes = (size_t) ggml_nelements(dst);
    GGML_ASSERT(rec_bytes > 0 && body_bytes % rec_bytes == 0);
    const size_t total_records = body_bytes / rec_bytes;
    const int k_keep = keep_count(G, cfg.pct);

    size_t side_bytes = 0;
    const std::shared_ptr<side_buf_entry> entry = get_or_create_entry(
        ctx.device, owner_buf, body_ptr, body_bytes, total_records, D, G, hkv, k_keep, ctx.stream(), &side_bytes);

    if (k_keep == 0) {
        return;
    }

    k_sj_kvarn_seal_keep<<<n_rec, 128, 0, ctx.stream()>>>(
        (const char *) k->data,
        desc ? (const int32_t *) desc->data : nullptr,
        entry->d_masks,
        entry->d_tq6,
        entry->d_stats,
        entry->d_head_kept,
        entry->d_head_total,
        entry->total_records,
        k->nb[1],
        D,
        G,
        hkv,
        (int) k->type,
        k_keep,
        (int) cfg.score);
    CUDA_CHECK(cudaGetLastError());

    // Report execution evidence only after verifying on-device records_written > 0 outside capture.
    if (!g_seal_exec_logged.load(std::memory_order_acquire)) {
        unsigned long long st[3] = {};
        CUDA_CHECK(cudaMemcpyAsync(st, entry->d_stats, sizeof(st), cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (st[STAT_SEAL_RECORDS_WRITTEN] > 0 && !g_seal_exec_logged.exchange(true, std::memory_order_acq_rel)) {
            const double pct = st[STAT_SEAL_ROWS_TOTAL] > 0
                ? 100.0 * (double) st[STAT_SEAL_ROWS_KEPT] / (double) st[STAT_SEAL_ROWS_TOTAL] : 0.0;
            GGML_LOG_WARN("SEALTOP5 seal executed: records_written=%llu rows_kept=%llu/%llu (%.2f%%) "
                          "D=%d G=%d hkv=%d k_keep=%d/%d score=%s src_k=%s side_buf=%.2f MiB/layer\n",
                          st[STAT_SEAL_RECORDS_WRITTEN], st[STAT_SEAL_ROWS_KEPT], st[STAT_SEAL_ROWS_TOTAL], pct,
                          D, G, hkv, k_keep, G, score_mode_name(cfg.score), ggml_type_name(k->type),
                          (double) side_bytes / (1024.0 * 1024.0));
        }
    }
}

size_t ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu_alloc_size(const int device, const ggml_tensor * dst) {
    if (!get_cfg().emu) {
        return 0;
    }
    const emu_fa_plan p = make_emu_fa_plan(device, dst, /*fail_closed=*/false);
    if (!p.ok) {
        return 0;
    }
    return GGML_PAD(ggml_nbytes(dst), 128) + p.scratch_bytes;
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const seal_keep_config & cfg = get_cfg();
    if (!cfg.emu) {
        return false;
    }
    assert_not_capturing(ctx.stream(), "ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu");
    GGML_ASSERT(!ggml_cuda_fattn_sj_kvarn_rot(dst)); // fattn.cu runs rot_unfused before calling this
    const emu_fa_plan plan = make_emu_fa_plan(ctx.device, dst, /*fail_closed=*/true);
    GGML_ASSERT(plan.ok);

    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * body = dst->src[5];
    const ggml_tensor * desc = dst->src[6];

    const int D    = plan.D;
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    const int hkv  = (int) K->ne[2];
    const int gqa  = (int) (Q->ne[2] / K->ne[2]);
    const bool grouped = plan.out_elements > 0;

    const ggml_tensor * body_root = root_tensor(body);
    ggml_backend_buffer_t owner_buf = body_root != nullptr ? body_root->buffer : nullptr;
    if (owner_buf == nullptr || body->data == nullptr) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: FA body tensor has no owning backend buffer\n");
        abort();
    }

    const int expected_G = (body->op_params[1] > 0 && body->op_params[1] <= MAX_G) ? body->op_params[1] : 128;
    const ggml_sj_kvarn::layout l = ggml_sj_kvarn::make_layout(D, expected_G, 4, 4);
    const size_t body_bytes = (size_t) ggml_nelements(body);
    if (body_bytes < l.bytes || body_bytes % l.bytes != 0) {
        GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: body size %zu is not a multiple of record size %zu\n",
                       body_bytes, l.bytes);
        abort();
    }
    const size_t expected_total_records = body_bytes / l.bytes;
    const int expected_k_keep = keep_count(expected_G, cfg.pct);

    const std::shared_ptr<side_buf_entry> entry = lookup_entry(ctx.device, owner_buf, body->data);
    if (entry != nullptr) {
        if (entry->body_bytes != body_bytes ||
                entry->total_records != expected_total_records ||
                entry->D != D ||
                entry->G != expected_G ||
                entry->hkv != hkv ||
                entry->k_keep != expected_k_keep) {
            GGML_LOG_ERROR("SEALTOP5 phase-1 EMU: side-buffer metadata mismatch "
                           "(entry D=%d G=%d hkv=%d recs=%zu k_keep=%d vs FA D=%d G=%d hkv=%d recs=%zu k_keep=%d)\n",
                           entry->D, entry->G, entry->hkv, entry->total_records, entry->k_keep,
                           D, expected_G, hkv, expected_total_records, expected_k_keep);
            abort();
        }
    }

    static std::atomic_flag fa_dispatch_logged = ATOMIC_FLAG_INIT;
    if (!fa_dispatch_logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("SEALTOP5 FA dispatch: D=%d hkv=%d gqa=%d n_q=%lld n_kv=%d k_keep=%d (hpg=%d q_copy=%d)\n",
                      D, hkv, gqa, (long long) Q->ne[1], n_kv, expected_k_keep, plan.heads_per_group,
                      plan.need_q_copy ? 1 : 0);
    }

    const size_t offset = GGML_PAD(ggml_nbytes(dst), 128);
    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && ((uintptr_t) dst->data % 128 == 0) &&
        offset + plan.scratch_bytes <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<half> scratch_pool(ctx.pool());
    half * scratch = reserved ? (half *) ((char *) dst->data + offset)
                              : scratch_pool.alloc((plan.scratch_bytes + sizeof(half) - 1) / sizeof(half));
    float * output    = grouped ? (float *) (scratch + 2 * plan.kv_elements) : (float *) dst->data;
    float * q_scratch = plan.need_q_copy ? (float *) ((char *) scratch + plan.q_offset_bytes) : nullptr;

    const uint64_t           * d_masks       = entry ? entry->d_masks       : nullptr;
    const block_tq6_0        * d_tq6         = entry ? entry->d_tq6         : nullptr;
    unsigned long long       * d_stats       = entry ? entry->d_stats       : nullptr;
    unsigned long long       * d_fa_head_sub = entry ? entry->d_fa_head_sub : nullptr;
    unsigned long long       * d_fa_head_tot = entry ? entry->d_fa_head_tot : nullptr;
    const size_t               total_records = entry ? entry->total_records : 0;
    const int                  hkv_entry     = entry ? entry->hkv           : 0;

    for (int head_first = 0; head_first < hkv; head_first += plan.heads_per_group) {
        const int heads = std::min(plan.heads_per_group, hkv - head_first);
        const size_t elements = (size_t) n_kv * (size_t) D * (size_t) heads;
        const size_t smem = (size_t) 16 * (size_t) (D / 2) * sizeof(half2);
        const ggml_cuda_kernel_launch_params lp(dim3(n_kv / 16, heads, 1), dim3(32, 8, 1), smem, ctx.stream());
        if (D == 512) {
            ggml_cuda_kernel_launch(k_sj_kvarn_seal_keep_expand<256>, lp,
                (const char *) K->data, (const char *) V->data,
                ggml_cuda_qsa_resident_body(body), (const int32_t *) desc->data,
                d_masks, d_tq6, d_stats, d_fa_head_sub, d_fa_head_tot,
                total_records, hkv_entry, expected_k_keep,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2],
                (half2 *) scratch, (half2 *) (scratch + elements), n_kv, head_first);
        } else {
            ggml_cuda_kernel_launch(k_sj_kvarn_seal_keep_expand<128>, lp,
                (const char *) K->data, (const char *) V->data,
                ggml_cuda_qsa_resident_body(body), (const int32_t *) desc->data,
                d_masks, d_tq6, d_stats, d_fa_head_sub, d_fa_head_tot,
                total_records, hkv_entry, expected_k_keep,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2],
                (half2 *) scratch, (half2 *) (scratch + elements), n_kv, head_first);
        }
        CUDA_CHECK(cudaGetLastError());

        if (plan.need_q_copy) {
            const size_t qn = (size_t) D * (size_t) Q->ne[1] * (size_t) heads * (size_t) gqa;
            ggml_cuda_kernel_launch(
                k_sj_kvarn_seal_keep_gather_q,
                ggml_cuda_kernel_launch_params(dim3((unsigned int) ((qn + 255) / 256)), dim3(256), 0, ctx.stream()),
                (const char *) Q->data, q_scratch, qn, D, (int) Q->ne[1], head_first * gqa,
                Q->nb[0], Q->nb[1], Q->nb[2]);
            CUDA_CHECK(cudaGetLastError());
        }

        plain_f16_fa_desc fa_desc;
        build_plain_f16_fa_desc(fa_desc, dst, n_kv, head_first, heads, gqa, grouped, plan.need_q_copy,
                                q_scratch, scratch, scratch + elements, output);

        ggml_cuda_flash_attn_ext(ctx, &fa_desc.out);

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

    // Report FA substitution evidence only after verifying on-device fa_rows_substituted > 0.
    if (entry != nullptr && expected_k_keep > 0 && !g_fa_sub_logged.load(std::memory_order_acquire)) {
        unsigned long long st[STAT_COUNT] = {};
        CUDA_CHECK(cudaMemcpyAsync(st, entry->d_stats, sizeof(st), cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        if (st[STAT_FA_ROWS_SUBSTITUTED] > 0 && !g_fa_sub_logged.exchange(true, std::memory_order_acq_rel)) {
            const double pct = st[STAT_FA_BODY_ROWS_READ] > 0
                ? 100.0 * (double) st[STAT_FA_ROWS_SUBSTITUTED] / (double) st[STAT_FA_BODY_ROWS_READ] : 0.0;
            GGML_LOG_WARN("SEALTOP5 FA substituted: rows_substituted=%llu/%llu (%.2f%%) "
                          "D=%d hkv=%d gqa=%d k_keep=%d/%d\n",
                          st[STAT_FA_ROWS_SUBSTITUTED], st[STAT_FA_BODY_ROWS_READ], pct,
                          D, hkv, gqa, expected_k_keep, expected_G);
        }
    }

    return true;
}
