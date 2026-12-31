#include "fattn-sjkvarn-prefill512.cuh"
#include "sjkvarn-seal-keep.cuh"
#include "fattn-sjkvarn-rows.cuh"
#include "fattn-sjkvarn-qsa-fused.cuh"
#include "qsa-topk-fattn.cuh"
#include "common.cuh"
#include "ggml-defaults.h"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-mma-turbo.cuh"
#include "fattn-mma-sjkvarn.cuh"
#include "fattn-sjkvarn-rot.cuh"
#include "fattn-sjkvarn-v16.cuh"
#include "fattn-sjkvarn-v78.cuh"
#include "fattn-sjkvarn-w8.cuh"
#include "fattn-sjkvarn-ms.cuh"
#include "fattn-sjkvarn-msf.cuh"
#include "fattn-mma-turbo-d128-tq5t4.cuh"
#include "fattn-sjkvarn-verify.cuh"
#include "fattn-sjkvarn-wide.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"
#include "fattn-prefill-policy.h"
#include "fattn-i8qk.cuh"
#include "convert.cuh"
#include "kv-stream-span-tuner.h"
#include "kv-tier-buf.cuh"
#include "inkattn.cuh"
#include "amp-attn.cuh"
#include "amp-sj.cuh"
#include "amp-fa.cuh"
#include "fattn-q8-tc.cuh"
#include "fattn-q8-verify.cuh"
#include "fattn-f16-gqa16.cuh"
#include "fattn-sjkvarn-gqa16h.cuh"
#include "ggml-inksj.h"
#include "inkattn-rag.cuh"
#include "inkattn-ragrel.cuh"
#include "inkfa.cuh"
#include "inkgqa.cuh"
#include "inksjd128.cuh"
#include "ggml-fa-mask.h"
#include "ggml-fa-kqpos.h"
#include "g15-attn-maskfree.cuh"
#include "fattn-union-sfa.cuh"
#include "wstable-winattn.cuh"
#include "wstable-farattn.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

static void ggml_cuda_fattn_kqpos_node(const ggml_tensor * dst, ggml_tensor & tab, ggml_tensor & node); // KQPOS

// kv_rows (upstream FLASH_ATTN_EXT K/V row lists) lives in src[9] in this tree (upstream uses src[5], taken by SJ-KVaRN).
// Non-SJ-KVaRN kv_rows nodes route via fused TurboQuant/Q8 indirect MMA, VEC decode, or generic MMA f16;
// SJ-KVaRN 4/4 kv_rows nodes route separately to ggml_cuda_flash_attn_ext_sj_kvarn_rows.
static bool ggml_cuda_fattn_kv_rows_route_ok(const ggml_tensor * dst) {
    const ggml_tensor * mask = dst->src[3];
    return dst->src[6] == nullptr && dst->src[7] == nullptr &&
        (dst->src[8] == nullptr || ggml_flash_attn_ext_get_kv_rows_counts(dst) != nullptr) &&
        (mask == nullptr || mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32) &&
        ggml_get_op_params_i32(dst, 4) <= 0 &&
        !ggml_flash_attn_ext_is_inkrel(dst) && ggml_flash_attn_ext_get_lsa_block(dst) == 0;
}

struct ggml_cuda_kv_stream_resident_cache;

namespace {

constexpr size_t KV_STREAM_NO_REQUEST = std::numeric_limits<size_t>::max();
constexpr uint32_t KV_STREAM_NO_LAYER = std::numeric_limits<uint32_t>::max();
constexpr uint32_t KV_STREAM_COPY_BATCH_PAGES = 32;
constexpr uint32_t KV_STREAM_DECODE_SPAN_PAGES = KV_STREAM_COPY_BATCH_PAGES;

struct kv_stream_graph_request {
    const char * k_data = nullptr;
    const char * v_data = nullptr;
    size_t k_nb1 = 0;
    size_t k_nb2 = 0;
    size_t v_nb1 = 0;
    size_t v_nb2 = 0;
    int64_t n_head_kv = 0;
    int64_t token_begin = 0;
    int64_t token_count = 0;
    size_t k_row_bytes = 0;
    size_t v_row_bytes = 0;
    size_t k_head_bytes = 0;
    size_t k_bytes = 0;
    size_t v_offset = 0;
    size_t v_head_bytes = 0;
    size_t v_bytes = 0;
    uint32_t layer = 0;
    uint32_t slot = 0;
    uint32_t ready_slot = 0;
    bool mutable_tail = false;
    bool eligible = false;
    bool scheduled = false;
    bool consumed = false;
    bool deadline_sample = false;
};

} // namespace

struct ggml_cuda_kv_stream_transfer_ring {
    char * pool_data = nullptr;
    size_t page_bytes = 0;
    char * conversion_data = nullptr;
    size_t conversion_bytes = 0;
    uint32_t capacity_slots = 0;
    uint32_t active_slots = 0;
    uint32_t forced_decode_span_pages = 0;
    uint32_t graph_decode_span_pages = UINT32_MAX;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t producer_ready = nullptr;
    cudaEvent_t eval_start = nullptr;
    cudaEvent_t eval_end = nullptr;
    cudaEvent_t copy_sample_start = nullptr;
    cudaEvent_t copy_sample_end = nullptr;
    std::vector<cudaEvent_t> ready;
    std::vector<cudaEvent_t> consumed;
    std::vector<uint8_t> slot_used;
    std::vector<size_t> slot_request;
    uint32_t * ready_flags_host = nullptr;
    uint32_t * ready_flags_device = nullptr;
    uint64_t * deadline_counters_host = nullptr;
    uint64_t * deadline_counters_device = nullptr;

    bool graph_active = false;
    bool graph_decode = true;
    ggml_cuda_kv_stream_span_tuner span_tuner;
    uint32_t graph_layer_count = 0;
    uint32_t current_layer = KV_STREAM_NO_LAYER;
    size_t next_request = 0;
    ggml_cuda_kv_stream_resident_cache * graph_resident_cache = nullptr;
    std::vector<kv_stream_graph_request> graph_requests;
    std::unordered_map<const void *, uint32_t> graph_layer_by_k;
    std::unordered_map<const void *, std::vector<size_t>> graph_request_by_k_page;

    uint64_t asynchronous_page_uploads = 0;
    uint64_t host_to_device_copy_commands = 0;
    uint64_t compute_stream_waits = 0;
    uint64_t stage_slot_reuses = 0;
    uint64_t cross_layer_prefetches = 0;
    uint32_t current_occupancy = 0;
    uint32_t ring_peak_occupancy = 0;
    uint32_t current_ring_peak_occupancy = 0;
    uint32_t last_ring_peak_occupancy = 0;
    uint64_t current_epoch_uploads = 0;
    double last_copy_engine_busy_ratio = 0.0;
    uint32_t copy_sample_uploads = 0;
    bool timing_pending = false;
    bool timing_current = false;
    bool last_graph_decode = false;
    bool last_graph_bounded = false;
    bool last_graph_streamed = false;
    bool copy_sample_recorded = false;
};

ggml_cuda_kv_stream_transfer_ring * ggml_cuda_kv_stream_transfer_ring_new(
        void * pool_data, size_t page_bytes, uint32_t stage_slots,
        void * conversion_data, size_t conversion_bytes,
        uint32_t forced_decode_span_pages) {
    if (pool_data == nullptr || page_bytes == 0 || stage_slots == 0 ||
            (conversion_bytes != 0 && conversion_data == nullptr)) {
        return nullptr;
    }

    auto * ring = new ggml_cuda_kv_stream_transfer_ring;
    ring->pool_data = static_cast<char *>(pool_data);
    ring->page_bytes = page_bytes;
    ring->conversion_data = static_cast<char *>(conversion_data);
    ring->conversion_bytes = conversion_bytes;
    ring->capacity_slots = stage_slots;
    ring->active_slots = stage_slots;
    ring->ready.resize(stage_slots, nullptr);
    ring->forced_decode_span_pages = forced_decode_span_pages;
    ring->consumed.resize(stage_slots, nullptr);
    ring->slot_used.resize(stage_slots, 0);
    ring->slot_request.resize(stage_slots, KV_STREAM_NO_REQUEST);

    auto cleanup = [&]() {
        for (cudaEvent_t event : ring->ready) {
            if (event != nullptr) {
                (void) cudaEventDestroy(event);
            }
        }
        for (cudaEvent_t event : ring->consumed) {
            if (event != nullptr) {
                (void) cudaEventDestroy(event);
            }
        }
        if (ring->producer_ready != nullptr) {
            (void) cudaEventDestroy(ring->producer_ready);
        }
        if (ring->eval_start != nullptr) {
            (void) cudaEventDestroy(ring->eval_start);
        }
        if (ring->eval_end != nullptr) {
            (void) cudaEventDestroy(ring->eval_end);
        }
        if (ring->copy_sample_start != nullptr) {
            (void) cudaEventDestroy(ring->copy_sample_start);
        }
        if (ring->copy_sample_end != nullptr) {
            (void) cudaEventDestroy(ring->copy_sample_end);
        }
        if (ring->copy_stream != nullptr) {
            (void) cudaStreamDestroy(ring->copy_stream);
        }
        if (ring->ready_flags_host != nullptr) {
            (void) cudaFreeHost(ring->ready_flags_host);
        }
        if (ring->deadline_counters_host != nullptr) {
            (void) cudaFreeHost(ring->deadline_counters_host);
        }
        delete ring;
    };

    if (cudaHostAlloc(reinterpret_cast<void **>(&ring->ready_flags_host),
            stage_slots*sizeof(uint32_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&ring->ready_flags_device),
            ring->ready_flags_host, 0) != cudaSuccess ||
        cudaHostAlloc(reinterpret_cast<void **>(&ring->deadline_counters_host),
            2*sizeof(uint64_t), cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(reinterpret_cast<void **>(&ring->deadline_counters_device),
            ring->deadline_counters_host, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        return nullptr;
    }
    std::fill_n(ring->ready_flags_host, stage_slots, 0u);
    std::fill_n(ring->deadline_counters_host, 2, uint64_t(0));

    if (cudaStreamCreateWithFlags(&ring->copy_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&ring->producer_ready, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreate(&ring->eval_start) != cudaSuccess ||
        cudaEventCreate(&ring->eval_end) != cudaSuccess ||
        cudaEventCreate(&ring->copy_sample_start) != cudaSuccess ||
        cudaEventCreate(&ring->copy_sample_end) != cudaSuccess) {
        (void) cudaGetLastError();
        cleanup();
        return nullptr;
    }
    for (uint32_t slot = 0; slot < stage_slots; ++slot) {
        if (cudaEventCreateWithFlags(&ring->ready[slot], cudaEventDisableTiming) != cudaSuccess ||
            cudaEventCreateWithFlags(&ring->consumed[slot], cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            cleanup();
            return nullptr;
        }
    }
    return ring;
}

void ggml_cuda_kv_stream_transfer_ring_free(ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring == nullptr) {
        return;
    }
    CUDA_CHECK(cudaStreamSynchronize(ring->copy_stream));
    for (cudaEvent_t event : ring->ready) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    for (cudaEvent_t event : ring->consumed) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    CUDA_CHECK(cudaEventDestroy(ring->producer_ready));
    CUDA_CHECK(cudaEventDestroy(ring->eval_start));
    CUDA_CHECK(cudaEventDestroy(ring->eval_end));
    CUDA_CHECK(cudaEventDestroy(ring->copy_sample_start));
    CUDA_CHECK(cudaEventDestroy(ring->copy_sample_end));
    CUDA_CHECK(cudaStreamDestroy(ring->copy_stream));
    CUDA_CHECK(cudaFreeHost(ring->ready_flags_host));
    CUDA_CHECK(cudaFreeHost(ring->deadline_counters_host));
    delete ring;
}

bool ggml_cuda_kv_stream_transfer_ring_set_active_slots(
        ggml_cuda_kv_stream_transfer_ring * ring, uint32_t stage_slots) {
    if (ring == nullptr || stage_slots == 0 || stage_slots > ring->capacity_slots) {
        return false;
    }
    if (ring->active_slots != stage_slots) {
        ring->span_tuner.reset();
        ring->timing_pending = false;
        ring->timing_current = false;
    }
    ring->active_slots = stage_slots;
    return true;
}

void ggml_cuda_kv_stream_transfer_ring_set_conversion_data(
        ggml_cuda_kv_stream_transfer_ring * ring, void * conversion_data) {
    if (ring != nullptr) {
        ring->conversion_data = static_cast<char *>(conversion_data);
    }
}

void ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(
        ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring != nullptr) {
        ring->span_tuner.reset();
        ring->timing_pending = false;
        ring->timing_current = false;
    }
}

bool ggml_cuda_kv_stream_transfer_ring_observe_decode_latency(
        ggml_cuda_kv_stream_transfer_ring * ring, double elapsed_ms) {
    if (ring == nullptr) {
        return false;
    }
    if (ring->forced_decode_span_pages != 0) {
        return true;
    }
    const bool was_selected = ring->span_tuner.selected();
    ring->span_tuner.observe(
        elapsed_ms, ring->last_graph_decode && ring->last_graph_streamed,
        ring->last_graph_bounded);
    if (!was_selected && ring->span_tuner.selected()) {
        GGML_LOG_WARN(
            "%s: selected %s decode spans from end-to-end latency "
            "(unbounded %.3f ms, %u-page %.3f ms)\n",
            __func__, ring->span_tuner.use_bounded() ? "bounded" : "unbounded",
            ring->span_tuner.unbounded_average_ms(), KV_STREAM_DECODE_SPAN_PAGES,
            ring->span_tuner.bounded_average_ms());
    }
    return true;
}

ggml_cuda_kv_stream_transfer_stats ggml_cuda_kv_stream_transfer_ring_get_stats(
        const ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring == nullptr) {
        return {};
    }
    return {
        ring->asynchronous_page_uploads,
        ring->host_to_device_copy_commands,
        ring->compute_stream_waits,
        ring->stage_slot_reuses,
        ring->cross_layer_prefetches,
        ring->deadline_counters_host[0],
        ring->deadline_counters_host[1],
        ring->ring_peak_occupancy,
    };
}

struct ggml_cuda_kv_stream_resident_cache {
    char * pool_data = nullptr;
    size_t pool_bytes = 0;
    size_t scratch_bytes = 0;
    size_t page_bytes = 0;
    uint32_t layer_count = 0;
    uint32_t page_tokens = 0;
    uint32_t resident_pages_per_layer = 0;
    uint32_t decode_active_pages = 0;
    uint32_t next_layer = 0;
    std::vector<uint32_t> layer_pages;
    std::vector<size_t> layer_offsets;
    std::unordered_map<const void *, uint32_t> layer_by_k;
    std::unordered_map<const void *, uint32_t> layer_by_data;
    std::unordered_map<const void *, void *> mirror_by_data;
    std::vector<uint8_t> loaded;
    std::vector<uint8_t> dirty;
    std::vector<uint8_t> precise_dirty_tracking;
    std::vector<int64_t> dirty_rows;
    std::vector<uint32_t> mutable_pages;
    bool all_pages_mutable = false;
    ggml_cuda_kv_stream_resident_stats stats;
};

static bool kv_stream_resident_cache_layout(
        const ggml_cuda_kv_stream_resident_cache * cache,
        size_t pool_bytes,
        size_t scratch_bytes,
        uint32_t decode_active_pages,
        uint32_t & resident_pages_per_layer,
        std::vector<uint32_t> & layer_pages,
        std::vector<size_t> & layer_offsets) {
    if (cache == nullptr || scratch_bytes > pool_bytes ||
            scratch_bytes%cache->page_bytes != 0) {
        return false;
    }
    const size_t resident_pages_total =
        (pool_bytes - scratch_bytes)/cache->page_bytes;
    const size_t pages_per_layer = resident_pages_total/cache->layer_count;
    if (pages_per_layer > UINT32_MAX ||
            pages_per_layer > std::numeric_limits<size_t>::max()/cache->layer_count) {
        return false;
    }

    resident_pages_per_layer = uint32_t(pages_per_layer);
    const size_t controlled_resident_pages = pages_per_layer*cache->layer_count;
    layer_pages.assign(cache->layer_count, resident_pages_per_layer);
    if (decode_active_pages > resident_pages_per_layer) {
        const uint64_t total_active_pages =
            uint64_t(decode_active_pages)*cache->layer_count;
        if (total_active_pages < controlled_resident_pages) {
            return false;
        }
        const uint64_t streamed_pages =
            total_active_pages - controlled_resident_pages;
        const uint64_t ring_pages = scratch_bytes/cache->page_bytes;
        if (ring_pages == 0 || streamed_pages == 0) {
            return false;
        }

        // Reduce the number of split-attention layers while each streamed
        // working set fits in both the shared ring and the active pages owned
        // by one layer. When even one split per model layer exceeds the ring,
        // that layer streams in multiple waves. Spread split layers across
        // model order so resident layers provide prefetch windows.
        const auto ceil_div = [](uint64_t numerator, uint64_t denominator) {
            return numerator/denominator + (numerator%denominator != 0);
        };
        const uint64_t splits_for_ring = ceil_div(streamed_pages, ring_pages);
        const uint64_t splits_for_layer_capacity =
            ceil_div(streamed_pages, decode_active_pages);
        const uint64_t ring_bounded_splits =
            std::min<uint64_t>(cache->layer_count, splits_for_ring);
        const uint64_t split_layers_wide =
            std::max(ring_bounded_splits, splits_for_layer_capacity);
        if (split_layers_wide == 0 || split_layers_wide > cache->layer_count) {
            return false;
        }
        const uint32_t split_layers = uint32_t(split_layers_wide);
        const uint64_t base_streamed = streamed_pages/split_layers;
        const uint64_t remainder = streamed_pages%split_layers;
        layer_pages.assign(cache->layer_count, decode_active_pages);
        for (uint32_t split = 0; split < split_layers; ++split) {
            const uint32_t layer = uint32_t(
                uint64_t(split)*cache->layer_count/split_layers);
            const uint64_t layer_streamed = base_streamed + (split < remainder ? 1 : 0);
            if (layer_streamed > decode_active_pages) {
                return false;
            }
            layer_pages[layer] = decode_active_pages - uint32_t(layer_streamed);
        }
    }

    layer_offsets.assign(size_t(cache->layer_count) + 1, 0);
    for (uint32_t layer = 0; layer < cache->layer_count; ++layer) {
        layer_offsets[layer + 1] = layer_offsets[layer] + layer_pages[layer];
    }
    return layer_offsets.back() == controlled_resident_pages;
}

static size_t kv_stream_resident_index(
        const ggml_cuda_kv_stream_resident_cache * cache,
        uint32_t layer,
        uint32_t page) {
    GGML_ASSERT(layer < cache->layer_count && page < cache->layer_pages[layer]);
    return cache->layer_offsets[layer] + page;
}

ggml_cuda_kv_stream_resident_cache * ggml_cuda_kv_stream_resident_cache_new(
        void * pool_data, size_t pool_bytes, size_t scratch_bytes, size_t page_bytes,
        uint32_t layer_count, uint32_t page_tokens) {
    if (pool_data == nullptr || scratch_bytes == 0 || scratch_bytes >= pool_bytes ||
            page_bytes == 0 || scratch_bytes%page_bytes != 0 ||
            layer_count == 0 || page_tokens != 256) {
        return nullptr;
    }

    const size_t resident_pages = (pool_bytes - scratch_bytes)/(page_bytes*layer_count);
    if (resident_pages == 0 || resident_pages > UINT32_MAX) {
        return nullptr;
    }

    auto * cache = new ggml_cuda_kv_stream_resident_cache;
    cache->pool_data = static_cast<char *>(pool_data);
    cache->pool_bytes = pool_bytes;
    cache->scratch_bytes = scratch_bytes;
    cache->page_bytes = page_bytes;
    cache->layer_count = layer_count;
    cache->page_tokens = page_tokens;
    cache->resident_pages_per_layer = resident_pages;
    cache->layer_pages.assign(layer_count, uint32_t(resident_pages));
    cache->layer_offsets.resize(size_t(layer_count) + 1);
    for (uint32_t layer = 0; layer <= layer_count; ++layer) {
        cache->layer_offsets[layer] = size_t(layer)*resident_pages;
    }
    cache->loaded.resize(cache->layer_offsets.back(), 0);
    cache->dirty.resize(cache->layer_offsets.back(), 0);
    cache->precise_dirty_tracking.resize(layer_count, 0);
    return cache;
}

void ggml_cuda_kv_stream_resident_cache_free(ggml_cuda_kv_stream_resident_cache * cache) {
    delete cache;
}

void ggml_cuda_kv_stream_resident_cache_reset(ggml_cuda_kv_stream_resident_cache * cache) {
    if (cache == nullptr) {
        return;
    }
    std::fill(cache->loaded.begin(), cache->loaded.end(), 0);
    std::fill(cache->dirty.begin(), cache->dirty.end(), 0);
    std::fill(cache->precise_dirty_tracking.begin(), cache->precise_dirty_tracking.end(), 0);
    cache->dirty_rows.clear();
    cache->mutable_pages.clear();
    cache->all_pages_mutable = false;
    cache->layer_by_k.clear();
    cache->layer_by_data.clear();
    cache->mirror_by_data.clear();
    cache->next_layer = 0;
    cache->stats = {};
}

bool ggml_cuda_kv_stream_resident_cache_reshape(
        ggml_cuda_kv_stream_resident_cache * cache,
        size_t pool_bytes,
        size_t scratch_bytes,
        uint32_t active_pages_per_layer) {
    if (cache == nullptr) {
        return false;
    }

    // KV_STREAM_KEEP in any position leaves that dimension untouched, so one
    // entry point covers a pool resize, a scratch repartition, a decode layout
    // switch, and any combination of them.
    if (pool_bytes == KV_STREAM_KEEP_BYTES) {
        pool_bytes = cache->pool_bytes;
    }
    if (scratch_bytes == KV_STREAM_KEEP_BYTES) {
        scratch_bytes = cache->scratch_bytes;
    }
    if (active_pages_per_layer == KV_STREAM_KEEP_PAGES) {
        active_pages_per_layer = cache->decode_active_pages;
    }

    uint32_t pages_per_layer = 0;
    std::vector<uint32_t> layer_pages;
    std::vector<size_t> layer_offsets;
    if (!kv_stream_resident_cache_layout(
            cache, pool_bytes, scratch_bytes, active_pages_per_layer,
            pages_per_layer, layer_pages, layer_offsets)) {
        return false;
    }

    const bool pool_changed = cache->pool_bytes != pool_bytes;
    const bool scratch_changed = cache->scratch_bytes != scratch_bytes;
    const bool layout_changed = cache->layer_pages != layer_pages;
    cache->pool_bytes = pool_bytes;
    cache->decode_active_pages = active_pages_per_layer;
    cache->resident_pages_per_layer = pages_per_layer;
    if (!scratch_changed && !layout_changed) {
        return true;
    }

    // Publish the scratch boundary and the layout together. Both change
    // physical K/V addresses, so one invalidation is required; applying them
    // separately would discard and reload the same resident working set twice.
    // Resident storage uses separate contiguous K and V planes per layer, so a
    // layout change moves both the layer base and the V-plane boundary and
    // page-sized byte slots cannot be migrated. Reload lazily from the
    // authoritative host cache instead.
    cache->scratch_bytes = scratch_bytes;
    cache->layer_pages = std::move(layer_pages);
    cache->layer_offsets = std::move(layer_offsets);
    cache->loaded.assign(cache->layer_offsets.back(), 0);
    cache->dirty.assign(cache->layer_offsets.back(), 0);
    cache->precise_dirty_tracking.assign(cache->layer_count, 0);
    cache->dirty_rows.clear();
    cache->mutable_pages.clear();
    cache->all_pages_mutable = false;
    cache->layer_by_k.clear();
    cache->layer_by_data.clear();
    cache->mirror_by_data.clear();
    cache->next_layer = 0;
    if (pool_changed || scratch_changed) {
        cache->stats = {};
    }
    return true;
}

uint32_t ggml_cuda_kv_stream_resident_cache_pages_per_layer(
        const ggml_cuda_kv_stream_resident_cache * cache) {
    return cache == nullptr ? 0 : cache->resident_pages_per_layer;
}

uint32_t ggml_cuda_kv_stream_resident_cache_decode_active_pages(
        const ggml_cuda_kv_stream_resident_cache * cache) {
    return cache == nullptr ? 0 : cache->decode_active_pages;
}

ggml_cuda_kv_stream_resident_stats ggml_cuda_kv_stream_resident_cache_get_stats(
        const ggml_cuda_kv_stream_resident_cache * cache) {
    return cache == nullptr ? ggml_cuda_kv_stream_resident_stats{} : cache->stats;
}

bool ggml_cuda_kv_stream_resident_cache_mark_dirty_rows(
        ggml_cuda_kv_stream_resident_cache * cache,
        const int64_t * rows, size_t count) {
    if (cache == nullptr || (rows == nullptr && count != 0)) {
        return false;
    }

    cache->mutable_pages.clear();
    cache->all_pages_mutable = false;
    if (count == 0) {
        cache->dirty_rows.clear();
    } else {
        cache->dirty_rows.assign(rows, rows + count);
    }
    std::fill(cache->dirty.begin(), cache->dirty.end(), 0);
    for (uint32_t layer = 0; layer < cache->layer_count; ++layer) {
        cache->precise_dirty_tracking[layer] = 1;
    }
    for (size_t i = 0; i < count; ++i) {
        if (rows[i] < 0) {
            cache->all_pages_mutable = true;
            std::fill(cache->dirty.begin(), cache->dirty.end(), 1);
            return true;
        }
        const uint32_t page = uint32_t(uint64_t(rows[i])/cache->page_tokens);
        if (std::find(cache->mutable_pages.begin(), cache->mutable_pages.end(), page) ==
                cache->mutable_pages.end()) {
            cache->mutable_pages.push_back(page);
        }
        for (uint32_t layer = 0; layer < cache->layer_count; ++layer) {
            if (page < cache->layer_pages[layer]) {
                cache->dirty[kv_stream_resident_index(cache, layer, page)] = 1;
            }
        }
    }
    return true;
}

bool ggml_cuda_kv_stream_resident_cache_all_layers_fit(
        const ggml_cuda_kv_stream_resident_cache * cache,
        uint32_t active_pages) {
    if (cache == nullptr || active_pages == 0) {
        return false;
    }
    return std::all_of(cache->layer_pages.begin(), cache->layer_pages.end(),
        [active_pages](uint32_t pages) { return pages >= active_pages; });
}

bool ggml_cuda_kv_stream_resident_cache_get_mirror(
        ggml_cuda_kv_stream_resident_cache * cache,
        const ggml_tensor * target,
        void ** data) {
    if (cache == nullptr || target == nullptr || data == nullptr ||
            cache->dirty_rows.empty()) {
        return false;
    }
    const auto layer_it = cache->layer_by_data.find(target->data);
    const auto mirror_it = cache->mirror_by_data.find(target->data);
    if (layer_it == cache->layer_by_data.end() || mirror_it == cache->mirror_by_data.end()) {
        return false;
    }
    const uint64_t capacity = uint64_t(cache->layer_pages[layer_it->second])*cache->page_tokens;
    for (const int64_t row : cache->dirty_rows) {
        if (row < 0 || uint64_t(row) >= capacity) {
            return false;
        }
    }
    *data = mirror_it->second;
    return true;
}

void ggml_cuda_kv_stream_resident_cache_mark_mirrored(
        ggml_cuda_kv_stream_resident_cache * cache,
        const ggml_tensor * target) {
    if (cache == nullptr || target == nullptr) {
        return;
    }
    const auto layer_it = cache->layer_by_data.find(target->data);
    if (layer_it == cache->layer_by_data.end()) {
        return;
    }
    const uint32_t layer = layer_it->second;
    for (const int64_t row : cache->dirty_rows) {
        if (row < 0) {
            return;
        }
        const uint32_t page = uint32_t(uint64_t(row)/cache->page_tokens);
        if (page < cache->layer_pages[layer]) {
            cache->dirty[kv_stream_resident_index(cache, layer, page)] = 0;
        }
    }
}

void ggml_cuda_kv_stream_resident_cache_mark_dirty(
        ggml_cuda_kv_stream_resident_cache * cache,
        const ggml_tensor * target, const ggml_tensor * indices) {
    if (cache == nullptr || target == nullptr || indices == nullptr) {
        return;
    }
    const auto layer_it = cache->layer_by_data.find(target->data);
    if (layer_it == cache->layer_by_data.end()) {
        return;
    }
    const uint32_t layer = layer_it->second;
    GGML_ASSERT(layer < cache->layer_count);
    if (indices->buffer == nullptr || !ggml_backend_buffer_is_host(indices->buffer) ||
            !ggml_is_contiguous(indices) ||
            (indices->type != GGML_TYPE_I32 && indices->type != GGML_TYPE_I64)) {
        return;
    }

    cache->precise_dirty_tracking[layer] = 1;
    const size_t begin = cache->layer_offsets[layer];
    const size_t end = cache->layer_offsets[layer + 1];
    const size_t count = ggml_nelements(indices);
    for (size_t i = 0; i < count; ++i) {
        const int64_t row = indices->type == GGML_TYPE_I32 ?
            static_cast<const int32_t *>(indices->data)[i] :
            static_cast<const int64_t *>(indices->data)[i];
        if (row < 0) {
            std::fill(cache->dirty.begin() + begin, cache->dirty.begin() + end, 1);
            return;
        }
        const uint64_t page = uint64_t(row)/cache->page_tokens;
        if (page < cache->layer_pages[layer]) {
            cache->dirty[begin + page] = 1;
        }
    }
}

static uint32_t kv_stream_resident_layer(
        ggml_cuda_kv_stream_resident_cache * cache, const void * k_key) {
    GGML_ASSERT(cache != nullptr);
    auto [it, inserted] = cache->layer_by_k.emplace(k_key, cache->next_layer);
    if (inserted) {
        GGML_ASSERT(cache->next_layer < cache->layer_count);
        ++cache->next_layer;
    }
    return it->second;
}

static bool kv_stream_page_mutable(
        const ggml_cuda_kv_stream_resident_cache * cache,
        uint32_t page) {
    return cache->all_pages_mutable ||
        std::find(cache->mutable_pages.begin(), cache->mutable_pages.end(), page) !=
            cache->mutable_pages.end();
}

namespace {

constexpr int KV_STREAM_HEAD_DIM = 256;
constexpr int KV_STREAM_MAX_PARTS_PER_CHUNK = 16;
constexpr int KV_STREAM_QUERY_WORKSPACE_TOKENS = 256;

static int kv_stream_parts_per_chunk() {
    static const int parts = []() {
        const char * value = getenv("GGML_CUDA_KV_STREAM_PARTS");
        const int parsed = value == nullptr ? 16 : atoi(value);
        return parsed == 2 || parsed == 4 || parsed == 8 || parsed == 16 ? parsed : 16;
    }();
    return parts;
}

static int64_t kv_stream_block_tokens(const ggml_tensor * dst, size_t stage_bytes) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const size_t k_row_bytes = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row_bytes = ggml_row_size(V->type, V->ne[0]);
    const size_t bytes_per_token = k_row_bytes*K->ne[2] + v_row_bytes*V->ne[2];
    if (bytes_per_token == 0) {
        return 0;
    }

    int64_t tokens = std::min<int64_t>(K->ne[1], stage_bytes/bytes_per_token);
    tokens = tokens/FATTN_KQ_STRIDE*FATTN_KQ_STRIDE;
    while (tokens > 0) {
        const size_t k_bytes = k_row_bytes*tokens*K->ne[2];
        const size_t v_offset = GGML_PAD(k_bytes, 128);
        const size_t v_bytes = v_row_bytes*tokens*V->ne[2];
        if (v_offset <= stage_bytes && v_bytes <= stage_bytes - v_offset) {
            return tokens;
        }
        tokens -= FATTN_KQ_STRIDE;
    }
    return 0;
}

template<int D>
static __global__ void kv_stream_accumulate_chunk_results(
        const float * parts,
        const float2 * meta,
        float * accumulator,
        float2 * accumulator_meta,
        int nrows,
        bool initialize,
        int nparts) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= nrows || tid >= D) {
        return;
    }
    ggml_cuda_pdl_sync();

    __shared__ float old_maximum;
    __shared__ float maximum;
    __shared__ float old_scale;
    __shared__ float denominator;

    const int base = row*nparts;
    if (tid == 0) {
        old_maximum = initialize ? -FLT_MAX : accumulator_meta[row].x;
        maximum = old_maximum;
        for (int part = 0; part < nparts; ++part) {
            maximum = fmaxf(maximum, meta[base + part].x);
        }

        old_scale = initialize ? 0.0f : expf(old_maximum - maximum);
        denominator = initialize ? 0.0f : old_scale*accumulator_meta[row].y;
        for (int part = 0; part < nparts; ++part) {
            const float weight = expf(meta[base + part].x - maximum);
            denominator += weight*meta[base + part].y;
        }
        accumulator_meta[row] = make_float2(maximum, denominator);
    }
    __syncthreads();

    float numerator = initialize ? 0.0f : old_scale*accumulator[row*D + tid];
    for (int part = 0; part < nparts; ++part) {
        const float weight = expf(meta[base + part].x - maximum);
        numerator += weight*parts[(base + part)*D + tid];
    }
    accumulator[row*D + tid] = numerator;
}

template<int D>
static __global__ void kv_stream_normalize_chunk_results(
        const float * accumulator,
        const float2 * accumulator_meta,
        float * dst,
        int nrows) {
    ggml_cuda_pdl_lc();
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= nrows || tid >= D) {
        return;
    }
    ggml_cuda_pdl_sync();

    // A row whose mask is entirely -inf (e.g. a padding row filled in just to
    // round the grid out to a uniform block/row count, never written back to
    // the real output) has a zero softmax normalizer here. Guard the divide
    // so that stays a harmless zero rather than a silent NaN/Inf that could
    // propagate if such a row's output were ever read by mistake.
    const float denom = accumulator_meta[row].y;
    dst[row*D + tid] = denom > 0.0f ? accumulator[row*D + tid]/denom : 0.0f;
}

} // namespace (reopened below)

// [TRPF] KV-chunked SJ-KVaRN trellis prefill (fattn-sjkvarn-prefill.cu): one f16 MMA partial launch per expanded KV
// chunk, folded into a running (max, sum, numerator) with the same kernels the KV stream uses.
void ggml_cuda_sj_kvarn_prefill_partial(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * parts, float2 * meta);
void ggml_cuda_sj_kvarn_prefill_accumulate(const float * parts, const float2 * meta, float * acc, float2 * acc_meta,
        int nrows, bool initialize, cudaStream_t stream);
void ggml_cuda_sj_kvarn_prefill_normalize(const float * acc, const float2 * acc_meta, float * dst, int nrows, cudaStream_t stream);

void ggml_cuda_sj_kvarn_prefill_partial(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * parts, float2 * meta) {
    ggml_cuda_flash_attn_ext_mma_f16_partial_case<256, 256, 8, 8>(ctx, dst, parts, meta);
}

void ggml_cuda_sj_kvarn_prefill_accumulate(const float * parts, const float2 * meta, float * acc, float2 * acc_meta,
        const int nrows, const bool initialize, cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(dim3(nrows, 1, 1), dim3(KV_STREAM_HEAD_DIM, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(kv_stream_accumulate_chunk_results<KV_STREAM_HEAD_DIM>, launch_params,
        parts, meta, acc, acc_meta, nrows, initialize, 1);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_sj_kvarn_prefill_normalize(const float * acc, const float2 * acc_meta, float * dst, const int nrows,
        cudaStream_t stream) {
    const ggml_cuda_kernel_launch_params launch_params(dim3(nrows, 1, 1), dim3(KV_STREAM_HEAD_DIM, 1, 1), 0, stream);
    ggml_cuda_kernel_launch(kv_stream_normalize_chunk_results<KV_STREAM_HEAD_DIM>, launch_params,
        acc, acc_meta, dst, nrows);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

#ifdef GGML_CUDA_FA_ALL_QUANTS
using kv_stream_native_partial_fn = void (*)(
    ggml_backend_cuda_context &, ggml_tensor *, float *, float2 *, int);

template<ggml_type type_K>
static kv_stream_native_partial_fn kv_stream_resolve_native_partial_for_v(ggml_type type_v) {
    // TurboQuant cross-type native kernels are only instantiated for a
    // deliberately narrow set of pairings (turbo K/V combined with {f16,
    // q8_0} and with each other) - see fattn-vec.cuh's EXTERN_DECL_FATTN_VEC_CASE
    // blocks for turbo2/3/4/5/6. Every other case below must be compile-time
    // excluded (if constexpr, not a runtime check) whenever it isn't one of
    // those instantiated pairs, or taking the function's address would be an
    // undefined reference at link time for a pairing nobody built.
    constexpr bool k_is_turbo =
        type_K == GGML_TYPE_TURBO2_0 || type_K == GGML_TYPE_TURBO3_0 || type_K == GGML_TYPE_TURBO4_0 ||
        type_K == GGML_TYPE_TQ5_0 || type_K == GGML_TYPE_TQ6_0;
    switch (type_v) {
        case GGML_TYPE_F16:
            return &ggml_cuda_flash_attn_ext_vec_partial_case<
                KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_F16>;
        case GGML_TYPE_Q4_0:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q4_0>;
            }
            return nullptr;
        case GGML_TYPE_Q4_1:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q4_1>;
            }
            return nullptr;
        case GGML_TYPE_Q5_0:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q5_0>;
            }
            return nullptr;
        case GGML_TYPE_Q5_1:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q5_1>;
            }
            return nullptr;
        case GGML_TYPE_Q8_0:
            return &ggml_cuda_flash_attn_ext_vec_partial_case<
                KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_Q8_0>;
        case GGML_TYPE_BF16:
            if constexpr (!k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_BF16>;
            }
            return nullptr;
        case GGML_TYPE_TURBO2_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO2_0>;
            }
            return nullptr;
        case GGML_TYPE_TURBO3_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO3_0>;
            }
            return nullptr;
        case GGML_TYPE_TURBO4_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TURBO4_0>;
            }
            return nullptr;
        case GGML_TYPE_TQ5_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TQ5_0>;
            }
            return nullptr;
        case GGML_TYPE_TQ6_0:
            if constexpr (type_K == GGML_TYPE_F16 || type_K == GGML_TYPE_Q8_0 || k_is_turbo) {
                return &ggml_cuda_flash_attn_ext_vec_partial_case<
                    KV_STREAM_HEAD_DIM, type_K, GGML_TYPE_TQ6_0>;
            }
            return nullptr;
        default:
            return nullptr;
    }
}

static kv_stream_native_partial_fn kv_stream_resolve_native_partial(
        ggml_type type_k, ggml_type type_v) {
#define KV_STREAM_NATIVE_K_CASE(type_K) \
        case type_K: return kv_stream_resolve_native_partial_for_v<type_K>(type_v)
    switch (type_k) {
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_F16);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q4_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q4_1);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q5_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q5_1);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_Q8_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_BF16);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO2_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO3_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TURBO4_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TQ5_0);
        KV_STREAM_NATIVE_K_CASE(GGML_TYPE_TQ6_0);
        default: return nullptr;
    }
#undef KV_STREAM_NATIVE_K_CASE
}
#endif // GGML_CUDA_FA_ALL_QUANTS

} // namespace

struct ggml_backend_cuda_kv_stream_type_capabilities
ggml_backend_cuda_kv_stream_get_type_capabilities(ggml_type type) {
    ggml_backend_cuda_kv_stream_type_capabilities result{};

    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        // TurboQuant: WHT-rotated, per-group nearest-centroid quantized K/V
        // types. Real backing storage (storage=true falls out below, since
        // they aren't the Q8_1/Q8_K auxiliary types), writable directly from
        // F32 via set_rows_cuda_turbo{2,3,4,5,6} (set-rows.cu), and dequantizable
        // to F16 via ggml_get_to_fp16_cuda (convert.cu) - so they qualify for
        // ATTENTION_F16 mode below whenever direct_attention isn't available
        // for a given pair (see the direct_attention switch below - a native
        // kernel exists but is only instantiated for a subset of type pairs).
        // The F16 round-trip is correct as-is regardless: Q is unconditionally
        // pre-rotated at the graph level whenever K/V is a turbo type
        // (llama-graph.cpp), and turbo's dequantize functions deliberately
        // do not invert that rotation, so <dequantized-to-F16 K, pre-rotated
        // Q> is exactly right with no extra work.
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TQ5_0:
        case GGML_TYPE_TQ6_0:
            result.classified = true;
            break;
        default:
            return result;
    }

    result.storage = type != GGML_TYPE_Q8_1 && type != GGML_TYPE_Q8_K;

    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TQ5_0:
        case GGML_TYPE_TQ6_0:
            result.online_write = true;
            break;
        default:
            break;
    }

    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TQ5_0:
        case GGML_TYPE_TQ6_0:
            result.decode_f16 = true;
            break;
        default:
            break;
    }

    switch (type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        // TurboQuant: a native decode-inline attention kernel already exists
        // for turbo K/V (fattn-vec.cuh, plus a fused MMA path in
        // fattn-mma-f16.cuh) and is used unconditionally by the ordinary
        // non-streaming FA dispatch - the comment above the `classified`
        // switch previously claiming no such kernel exists was stale. Only
        // instantiated for turbo paired with {f16, q8_0, turbo2, turbo3,
        // turbo4, tq5, tq6} (see kv_stream_resolve_native_partial_for_v below, which
        // gates on exactly this set); other pairings fall back to
        // ATTENTION_F16 via the storage/online_write/decode_f16 capabilities
        // set above.
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TQ5_0:
        case GGML_TYPE_TQ6_0:
            result.direct_attention = true;
            break;
        default:
            break;
    }

    result.requires_initialization =
        type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_S;
    result.requires_importance_matrix =
        type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
        type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M;
    result.auxiliary = type == GGML_TYPE_Q8_1 || type == GGML_TYPE_Q8_K;
    return result;
}

#ifdef GGML_CUDA_FA_ALL_QUANTS
// The original direct_attention type set (F16/BF16/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0)
// is a fully-connected cross product - every pair among them has a native
// kernel instantiated. TurboQuant breaks that assumption: turbo only pairs
// natively with {f16, q8_0, turbo2, turbo3, turbo4, tq5, tq6} (see
// kv_stream_resolve_native_partial_for_v above), not with Q4_0/Q4_1/Q5_0/
// Q5_1/BF16. direct_attention is a per-type capability flag, so without this
// explicit pairwise check, get_attention_mode would wrongly select DIRECT
// for e.g. (Q4_0, TURBO2_0) - a pair with no instantiated kernel - and hit
// the GGML_ASSERT in ggml_cuda_flash_attn_ext_streamed that guards against
// exactly that.
static bool kv_stream_direct_attention_pair_supported(ggml_type type_k, ggml_type type_v) {
    const auto is_turbo = [](ggml_type t) {
        return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0 ||
               t == GGML_TYPE_TQ5_0 || t == GGML_TYPE_TQ6_0;
    };
    if (!is_turbo(type_k) && !is_turbo(type_v)) {
        return true;
    }
    const auto turbo_compatible = [&](ggml_type t) {
        return t == GGML_TYPE_F16 || t == GGML_TYPE_Q8_0 || is_turbo(t);
    };
    return turbo_compatible(type_k) && turbo_compatible(type_v);
}
#endif // GGML_CUDA_FA_ALL_QUANTS

ggml_backend_cuda_kv_stream_attention_mode
ggml_backend_cuda_kv_stream_get_attention_mode(ggml_type type_k, ggml_type type_v) {
    const auto capabilities_k = ggml_backend_cuda_kv_stream_get_type_capabilities(type_k);
    const auto capabilities_v = ggml_backend_cuda_kv_stream_get_type_capabilities(type_v);
#ifdef GGML_CUDA_FA_ALL_QUANTS
    if (capabilities_k.direct_attention && capabilities_v.direct_attention &&
            kv_stream_direct_attention_pair_supported(type_k, type_v)) {
        return GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT;
    }
#endif // GGML_CUDA_FA_ALL_QUANTS
    if (capabilities_k.storage && capabilities_v.storage &&
            capabilities_k.online_write && capabilities_v.online_write &&
            capabilities_k.decode_f16 && capabilities_v.decode_f16 &&
            !capabilities_k.requires_importance_matrix && !capabilities_v.requires_importance_matrix) {
        return GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_F16;
    }
    return GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_UNSUPPORTED;
}

// TurboQuant K/V storage zero-pads non-128-aligned head dims to the next
// multiple of 128 (see llama-kv-cache.cpp) so the WHT rotation always sees
// full 128-wide groups. Streaming page/workspace geometry must size rows
// off that padded width, not the raw model head_dim, or pages allocated
// here would be too small for what llama-kv-cache.cpp actually writes.
static inline uint32_t ggml_cuda_kv_stream_padded_head_dim(ggml_type type, uint32_t head_dim) {
    const bool is_turbo =
        type == GGML_TYPE_TURBO2_0 || type == GGML_TYPE_TURBO3_0 || type == GGML_TYPE_TURBO4_0 ||
        type == GGML_TYPE_TQ5_0 || type == GGML_TYPE_TQ6_0;
    if (!is_turbo) {
        return head_dim;
    }
    return ((head_dim + 127) / 128) * 128;
}

// NOTE: an earlier version of this function special-cased head_dim_v == 0 to
// mean "no separate V storage" for MLA-shaped (has_v == false) layers, on
// the assumption that such layers' attention op never needs a real V
// region. That assumption is wrong: DSV4's compressed-cache attention (see
// models/deepseek4.cpp, build_attn_mha called with k_all passed as BOTH K
// and V) and plain MLA's graph-reconstructed V (llama-graph.cpp) both feed
// a real, non-null V tensor into the streamed FLASH_ATTN_EXT op regardless
// of whether the persistent cache stores V separately - reserving zero V
// bytes in the page corrupted those reads. Confirmed empirically: streaming
// vs non-streaming KL-divergence on a real DeepSeek-V4 model showed a real,
// arena-size-independent mismatch (mean KLD 0.07, max 4.3) that vanished
// once this was reverted. Determining the *correct* V-region size for each
// K-only architecture (it's not simply head_dim_k, and not simply the raw
// model head_dim_v either - see llama_hparams::n_embd_head_v_mla() vs plain
// n_embd_head_v()) needs dedicated per-architecture investigation before
// any such special-casing is reintroduced.
bool ggml_cuda_kv_stream_page_bytes(
        ggml_type type_k, ggml_type type_v,
        uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
        uint32_t page_tokens, size_t * page_bytes) {
    if (head_dim_k == 0 || head_dim_v == 0 || head_count == 0 || page_tokens == 0 || page_bytes == nullptr) {
        return false;
    }

    const auto capabilities_k = ggml_backend_cuda_kv_stream_get_type_capabilities(type_k);
    const auto capabilities_v = ggml_backend_cuda_kv_stream_get_type_capabilities(type_v);
    if (!capabilities_k.storage || !capabilities_v.storage) {
        return false;
    }

    const uint32_t stored_head_dim_k = ggml_cuda_kv_stream_padded_head_dim(type_k, head_dim_k);
    const uint32_t stored_head_dim_v = ggml_cuda_kv_stream_padded_head_dim(type_v, head_dim_v);

    const uint32_t block_size_k = ggml_blck_size(type_k);
    const uint32_t block_size_v = ggml_blck_size(type_v);
    if (block_size_k == 0 || block_size_v == 0 ||
            stored_head_dim_k % block_size_k != 0 || stored_head_dim_v % block_size_v != 0) {
        return false;
    }

    const size_t maximum = std::numeric_limits<size_t>::max();
    const size_t row_bytes_k = ggml_row_size(type_k, stored_head_dim_k);
    const size_t row_bytes_v = ggml_row_size(type_v, stored_head_dim_v);
    if (row_bytes_k > maximum/head_count || row_bytes_v > maximum/head_count) {
        return false;
    }
    const size_t token_bytes_k = row_bytes_k*head_count;
    const size_t token_bytes_v = row_bytes_v*head_count;
    if (token_bytes_k > maximum/page_tokens || token_bytes_v > maximum/page_tokens) {
        return false;
    }
    const size_t page_bytes_k = token_bytes_k*page_tokens;
    const size_t page_bytes_v = token_bytes_v*page_tokens;
    if (page_bytes_k > maximum - 127) {
        return false;
    }
    const size_t page_offset_v = (page_bytes_k + 127) & ~size_t(127);
    if (page_bytes_v > maximum - page_offset_v) {
        return false;
    }

    *page_bytes = page_offset_v + page_bytes_v;
    return true;
}

bool ggml_cuda_kv_stream_workspace_bytes(
        ggml_type type_k, ggml_type type_v,
        uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
        uint32_t page_tokens, size_t * workspace_bytes) {
    if (workspace_bytes == nullptr) {
        return false;
    }
    const auto mode =
        ggml_backend_cuda_kv_stream_get_attention_mode(type_k, type_v);
    if (mode == GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT) {
        *workspace_bytes = 0;
        return true;
    }
    if (mode != GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_F16) {
        return false;
    }
    // The F16 conversion workspace must match the row width Q is padded/rotated
    // to at the graph level, which for turbo K/V is the padded (not raw) head
    // dim - see ggml_cuda_kv_stream_padded_head_dim().
    const uint32_t stored_head_dim_k = ggml_cuda_kv_stream_padded_head_dim(type_k, head_dim_k);
    const uint32_t stored_head_dim_v = ggml_cuda_kv_stream_padded_head_dim(type_v, head_dim_v);
    return ggml_cuda_kv_stream_page_bytes(
        GGML_TYPE_F16, GGML_TYPE_F16,
        stored_head_dim_k, stored_head_dim_v, head_count, page_tokens, workspace_bytes);
}

// ggml_cuda_flash_attn_ext_streamed's chunked partial-attention reduction
// (parts/meta/accumulator/accumulator_meta below) allocates its scratch
// buffers from the device's general ctx.pool() - a separate CUDA memory
// pool from the phase arena, not carved out of it. A caller that sizes the
// arena to exactly fill remaining VRAM can construct successfully and still
// hit a hard, unrecoverable abort the first time this pool needs to grow
// mid-request (see docs/kv-stream.md's "Sizing the arena"). This returns
// the worst case those four allocations can reach, so a caller can confirm
// that much *additional* free VRAM survives reserving the arena, and refuse
// construction up front instead.
bool ggml_cuda_kv_stream_transient_workspace_bytes(
        uint32_t n_head_q, uint32_t head_dim_v, uint32_t n_ubatch, size_t * transient_bytes) {
    if (n_head_q == 0 || head_dim_v == 0 || n_ubatch == 0 || transient_bytes == nullptr) {
        return false;
    }

    // parts/meta size off max(KV_STREAM_MAX_PARTS_PER_CHUNK*KV_STREAM_QUERY_WORKSPACE_TOKENS, n_ubatch)
    // query-rows worth of per-head partial state - the first term bounds the
    // non-MMA chunked-reduction path (partial_count <= 16, workspace_queries
    // <= 256 regardless of n_ubatch), the second bounds the MMA-prefill path
    // (partial_count == 1, workspace_queries == the real ubatch token count,
    // unclamped). accumulator/accumulator_meta are always exactly one
    // n_ubatch-worth of the real destination tensor.
    const uint64_t max_parts_workspace_rows =
        uint64_t(KV_STREAM_MAX_PARTS_PER_CHUNK)*uint64_t(KV_STREAM_QUERY_WORKSPACE_TOKENS);
    const uint64_t worst_case_rows = std::max<uint64_t>(max_parts_workspace_rows, n_ubatch);

    const size_t maximum = std::numeric_limits<size_t>::max();
    if (worst_case_rows > maximum/n_head_q) {
        return false;
    }
    const uint64_t worst_case_row_heads = worst_case_rows*n_head_q;
    if (worst_case_row_heads > maximum/head_dim_v || worst_case_row_heads > maximum/sizeof(float2)) {
        return false;
    }
    const size_t parts_bytes = size_t(worst_case_row_heads)*head_dim_v*sizeof(float);
    const size_t meta_bytes  = size_t(worst_case_row_heads)*sizeof(float2);

    if (uint64_t(n_ubatch) > maximum/n_head_q) {
        return false;
    }
    const uint64_t ubatch_row_heads = uint64_t(n_ubatch)*n_head_q;
    if (ubatch_row_heads > maximum/head_dim_v || ubatch_row_heads > maximum/sizeof(float2)) {
        return false;
    }
    const size_t accumulator_bytes      = size_t(ubatch_row_heads)*head_dim_v*sizeof(float);
    const size_t accumulator_meta_bytes = size_t(ubatch_row_heads)*sizeof(float2);

    if (parts_bytes > maximum - meta_bytes ||
            parts_bytes + meta_bytes > maximum - accumulator_bytes ||
            parts_bytes + meta_bytes + accumulator_bytes > maximum - accumulator_meta_bytes) {
        return false;
    }

    *transient_bytes = parts_bytes + meta_bytes + accumulator_bytes + accumulator_meta_bytes;
    return true;
}

bool ggml_cuda_flash_attn_ext_streamed_supported(const ggml_tensor * dst, size_t stage_bytes) {
    if (dst == nullptr || dst->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }
    if (ggml_flash_attn_ext_uses_src9(dst)) {
        return false; // kv_rows or an LSE output (src[9]): the kv-stream streamed FA reads K/V pages in cell order
                      // only and writes no LSE
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    return Q != nullptr && K != nullptr && V != nullptr &&
        Q->type == GGML_TYPE_F32 &&
        ggml_backend_cuda_kv_stream_get_attention_mode(K->type, V->type) != GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_UNSUPPORTED &&
        Q->ne[0] == KV_STREAM_HEAD_DIM && V->ne[0] == KV_STREAM_HEAD_DIM &&
        Q->ne[1] >= 1 && Q->ne[3] == 1 && K->ne[3] == 1 && V->ne[3] == 1 &&
        K->ne[1] == V->ne[1] && K->ne[2] == V->ne[2] &&
        K->ne[1] % FATTN_KQ_STRIDE == 0 &&
        K->nb[0] == ggml_element_size(K) && V->nb[0] == ggml_element_size(V) &&
        K->nb[1] >= ggml_row_size(K->type, K->ne[0]) &&
        V->nb[1] >= ggml_row_size(V->type, V->ne[0]) &&
        K->nb[1] == ggml_row_size(K->type, K->ne[0])*K->ne[2] &&
        K->nb[2] == ggml_row_size(K->type, K->ne[0]) &&
        V->nb[1] == ggml_row_size(V->type, V->ne[0])*V->ne[2] &&
        V->nb[2] == ggml_row_size(V->type, V->ne[0]) &&
        (mask == nullptr || (mask->type == GGML_TYPE_F16 && ggml_is_contiguous(mask))) &&
        sinks == nullptr && kv_stream_block_tokens(dst, stage_bytes) > 0;
}

namespace {

static __global__ void kv_stream_record_deadline(
        const uint32_t * ready_flag,
        uint64_t * samples,
        uint64_t * misses) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        atomicAdd(reinterpret_cast<unsigned long long *>(samples), 1ULL);
        if (*ready_flag == 0) {
            atomicAdd(reinterpret_cast<unsigned long long *>(misses), 1ULL);
        }
    }
}

static bool kv_stream_collect_timing(ggml_cuda_kv_stream_transfer_ring * ring) {
    if (!ring->timing_pending) {
        return true;
    }
    const cudaError_t status = cudaEventQuery(ring->eval_end);
    if (status == cudaErrorNotReady) {
        return false;
    }
    CUDA_CHECK(status);

    float eval_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&eval_ms, ring->eval_start, ring->eval_end));
    double busy_ratio = 0.0;
    if (ring->copy_sample_recorded && eval_ms > 0.0f && ring->current_epoch_uploads > 0) {
        float copy_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(
            &copy_ms, ring->copy_sample_start, ring->copy_sample_end));
        GGML_ASSERT(ring->copy_sample_uploads > 0);
        busy_ratio = std::min(1.0, double(copy_ms)*double(ring->current_epoch_uploads)/
            (double(ring->copy_sample_uploads)*double(eval_ms)));
    }
    ring->last_copy_engine_busy_ratio = busy_ratio;
    ring->last_ring_peak_occupancy = ring->current_ring_peak_occupancy;
    ring->timing_pending = false;
    return true;
}

static void kv_stream_graph_upload(
        ggml_cuda_kv_stream_transfer_ring * ring,
        kv_stream_graph_request & request,
        uint32_t slot) {
    // Preserve the host cache's compact token-major layout. This makes each
    // page one contiguous K transfer plus one contiguous V transfer.
    char * k_stage = ring->pool_data + size_t(slot)*request.k_bytes;
    char * v_stage = ring->pool_data +
        size_t(ring->active_slots)*request.k_bytes + size_t(slot)*request.v_bytes;
    if (ring->slot_used[slot]) {
        CUDA_CHECK(cudaStreamWaitEvent(ring->copy_stream, ring->consumed[slot], 0));
        ++ring->stage_slot_reuses;
    }
    if (request.deadline_sample) {
        CUDA_CHECK(cudaMemsetAsync(
            ring->ready_flags_device + slot, 0, sizeof(uint32_t), ring->copy_stream));
    }
    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_start, ring->copy_stream));
    }
    GGML_ASSERT(request.k_nb1 == request.k_row_bytes*request.n_head_kv);
    GGML_ASSERT(request.k_nb2 == request.k_row_bytes);
    GGML_ASSERT(request.v_nb1 == request.v_row_bytes*request.n_head_kv);
    GGML_ASSERT(request.v_nb2 == request.v_row_bytes);
    CUDA_CHECK(cudaMemcpyAsync(
        k_stage, request.k_data + request.token_begin*request.k_nb1,
        request.k_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    CUDA_CHECK(cudaMemcpyAsync(
        v_stage, request.v_data + request.token_begin*request.v_nb1,
        request.v_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    ring->host_to_device_copy_commands += 2;
    if (request.deadline_sample) {
        CUDA_CHECK(cudaMemsetAsync(
            ring->ready_flags_device + slot, 1, sizeof(uint32_t), ring->copy_stream));
    }
    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_end, ring->copy_stream));
        ring->copy_sample_recorded = true;
        ring->copy_sample_uploads = 1;
    }
    CUDA_CHECK(cudaEventRecord(ring->ready[slot], ring->copy_stream));
    request.slot = slot;
    request.scheduled = true;
    ring->slot_used[slot] = 1;
    request.ready_slot = slot;
    ring->slot_request[slot] = size_t(&request - ring->graph_requests.data());
    ++ring->current_occupancy;
    ring->ring_peak_occupancy = std::max(
        ring->ring_peak_occupancy, ring->current_occupancy);
    ring->current_ring_peak_occupancy = std::max(
        ring->current_ring_peak_occupancy, ring->current_occupancy);
    ++ring->asynchronous_page_uploads;
    ++ring->current_epoch_uploads;
    if (ring->graph_resident_cache != nullptr) {
        ring->graph_resident_cache->stats.host_to_device_bytes +=
            request.k_bytes + request.v_bytes;
    }
    if (ring->current_layer != KV_STREAM_NO_LAYER && request.layer > ring->current_layer) {
        ++ring->cross_layer_prefetches;
    }
}

static bool kv_stream_graph_request_follows(
        const kv_stream_graph_request & previous,
        const kv_stream_graph_request & request) {
    return request.eligible && !request.scheduled && !request.consumed &&
        request.layer == previous.layer &&
        request.k_data == previous.k_data && request.v_data == previous.v_data &&
        request.k_nb1 == previous.k_nb1 && request.v_nb1 == previous.v_nb1 &&
        request.k_bytes == previous.k_bytes && request.v_bytes == previous.v_bytes &&
        request.token_count == previous.token_count &&
        request.token_begin == previous.token_begin + previous.token_count;
}

static void kv_stream_graph_upload_batch(
        ggml_cuda_kv_stream_transfer_ring * ring,
        size_t first_request,
        uint32_t first_slot,
        uint32_t batch_pages) {
    GGML_ASSERT(batch_pages > 1);
    GGML_ASSERT(first_request + batch_pages <= ring->graph_requests.size());
    GGML_ASSERT(first_slot + batch_pages <= ring->active_slots);
    auto & first = ring->graph_requests[first_request];

    for (uint32_t page = 0; page < batch_pages; ++page) {
        auto & request = ring->graph_requests[first_request + page];
        const uint32_t slot = first_slot + page;
        GGML_ASSERT(request.eligible && !request.scheduled && !request.consumed);
        GGML_ASSERT(ring->slot_request[slot] == KV_STREAM_NO_REQUEST);
        if (ring->slot_used[slot]) {
            CUDA_CHECK(cudaStreamWaitEvent(ring->copy_stream, ring->consumed[slot], 0));
            ++ring->stage_slot_reuses;
        }
        if (request.deadline_sample) {
            CUDA_CHECK(cudaMemsetAsync(
                ring->ready_flags_device + slot, 0, sizeof(uint32_t), ring->copy_stream));
        }
    }

    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_start, ring->copy_stream));
    }
    GGML_ASSERT(first.k_nb1 == first.k_row_bytes*first.n_head_kv);
    GGML_ASSERT(first.k_nb2 == first.k_row_bytes);
    GGML_ASSERT(first.v_nb1 == first.v_row_bytes*first.n_head_kv);
    GGML_ASSERT(first.v_nb2 == first.v_row_bytes);
    char * k_stage = ring->pool_data + size_t(first_slot)*first.k_bytes;
    char * v_stage = ring->pool_data +
        size_t(ring->active_slots)*first.k_bytes + size_t(first_slot)*first.v_bytes;
    CUDA_CHECK(cudaMemcpyAsync(
        k_stage, first.k_data + first.token_begin*first.k_nb1,
        size_t(batch_pages)*first.k_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    CUDA_CHECK(cudaMemcpyAsync(
        v_stage, first.v_data + first.token_begin*first.v_nb1,
        size_t(batch_pages)*first.v_bytes, cudaMemcpyHostToDevice, ring->copy_stream));
    ring->host_to_device_copy_commands += 2;

    for (uint32_t page = 0; page < batch_pages; ++page) {
        auto & request = ring->graph_requests[first_request + page];
        if (request.deadline_sample) {
            CUDA_CHECK(cudaMemsetAsync(
                ring->ready_flags_device + first_slot + page, 1,
                sizeof(uint32_t), ring->copy_stream));
        }
    }
    if (ring->timing_current && !ring->copy_sample_recorded) {
        CUDA_CHECK(cudaEventRecord(ring->copy_sample_end, ring->copy_stream));
        ring->copy_sample_recorded = true;
        ring->copy_sample_uploads = batch_pages;
    }
    CUDA_CHECK(cudaEventRecord(ring->ready[first_slot], ring->copy_stream));

    for (uint32_t page = 0; page < batch_pages; ++page) {
        auto & request = ring->graph_requests[first_request + page];
        const uint32_t slot = first_slot + page;
        request.slot = slot;
        request.ready_slot = first_slot;
        request.scheduled = true;
        ring->slot_used[slot] = 1;
        ring->slot_request[slot] = first_request + page;
        ++ring->current_occupancy;
        ++ring->asynchronous_page_uploads;
        ++ring->current_epoch_uploads;
        if (ring->graph_resident_cache != nullptr) {
            ring->graph_resident_cache->stats.host_to_device_bytes +=
                request.k_bytes + request.v_bytes;
        }
        if (ring->current_layer != KV_STREAM_NO_LAYER && request.layer > ring->current_layer) {
            ++ring->cross_layer_prefetches;
        }
    }
    ring->ring_peak_occupancy = std::max(
        ring->ring_peak_occupancy, ring->current_occupancy);
    ring->current_ring_peak_occupancy = std::max(
        ring->current_ring_peak_occupancy, ring->current_occupancy);
}

static uint32_t kv_stream_graph_batch_pages(
        const ggml_cuda_kv_stream_transfer_ring * ring,
        uint32_t first_slot) {
    if (!ring->graph_active || first_slot >= ring->active_slots ||
            ring->next_request >= ring->graph_requests.size() ||
            ring->slot_request[first_slot] != KV_STREAM_NO_REQUEST) {
        return 0;
    }
    const auto & first = ring->graph_requests[ring->next_request];
    if (!first.eligible) {
        return 0;
    }
    GGML_ASSERT(!first.scheduled && !first.consumed);

    const uint32_t maximum = std::min<uint32_t>({
        KV_STREAM_COPY_BATCH_PAGES,
        ring->active_slots - first_slot,
        uint32_t(ring->graph_requests.size() - ring->next_request),
    });
    uint32_t pages = 1;
    while (pages < maximum) {
        if (ring->slot_request[first_slot + pages] != KV_STREAM_NO_REQUEST ||
                !kv_stream_graph_request_follows(
                    ring->graph_requests[ring->next_request + pages - 1],
                    ring->graph_requests[ring->next_request + pages])) {
            break;
        }
        ++pages;
    }
    return pages;
}

static uint32_t kv_stream_graph_schedule_batch(
        ggml_cuda_kv_stream_transfer_ring * ring,
        uint32_t first_slot) {
    const uint32_t batch_pages = kv_stream_graph_batch_pages(ring, first_slot);
    if (batch_pages == 0) {
        return 0;
    }
    const size_t first_request = ring->next_request;
    // Probe every immutable copy batch at its actual compute deadline. Mutable
    // tails are produced by this graph and are excluded from prefetch quality
    // feedback so they do not force unnecessary resident-page demotions.
    ring->graph_requests[first_request].deadline_sample =
        !ring->graph_requests[first_request].mutable_tail;
    ring->next_request += batch_pages;
    if (batch_pages == 1) {
        kv_stream_graph_upload(
            ring, ring->graph_requests[first_request], first_slot);
    } else {
        kv_stream_graph_upload_batch(
            ring, first_request, first_slot, batch_pages);
    }
    return batch_pages;
}

static void kv_stream_graph_fill_free_slots(ggml_cuda_kv_stream_transfer_ring * ring) {
    for (uint32_t slot = 0; slot < ring->active_slots; ++slot) {
        if (ring->slot_request[slot] != KV_STREAM_NO_REQUEST) {
            continue;
        }
        const uint32_t scheduled = kv_stream_graph_schedule_batch(ring, slot);
        if (scheduled == 0) {
            break;
        }
        slot += scheduled - 1;
    }
}

static bool kv_stream_graph_layer_begin(
        ggml_cuda_kv_stream_transfer_ring * ring,
        const void * k_key,
        cudaStream_t compute_stream) {
    if (!ring->graph_active) {
        return false;
    }
    const auto layer_it = ring->graph_layer_by_k.find(k_key);
    if (layer_it == ring->graph_layer_by_k.end()) {
        return false;
    }

    ring->current_layer = layer_it->second;
    CUDA_CHECK(cudaEventRecord(ring->producer_ready, compute_stream));
    CUDA_CHECK(cudaStreamWaitEvent(ring->copy_stream, ring->producer_ready, 0));
    for (auto & request : ring->graph_requests) {
        if (request.layer == ring->current_layer && request.mutable_tail) {
            request.eligible = true;
        }
    }
    kv_stream_graph_fill_free_slots(ring);
    return true;
}

static size_t kv_stream_graph_request_index(
        const ggml_cuda_kv_stream_transfer_ring * ring,
        const void * k_key,
        uint32_t page) {
    const auto it = ring->graph_request_by_k_page.find(k_key);
    if (it == ring->graph_request_by_k_page.end() || page >= it->second.size()) {
        return KV_STREAM_NO_REQUEST;
    }
    return it->second[page];
}

static void kv_stream_graph_release(
        ggml_cuda_kv_stream_transfer_ring * ring,
        size_t request_index,
        cudaStream_t compute_stream) {
    GGML_ASSERT(request_index < ring->graph_requests.size());
    auto & request = ring->graph_requests[request_index];
    GGML_ASSERT(request.scheduled && !request.consumed);
    const uint32_t slot = request.slot;
    GGML_ASSERT(ring->slot_request[slot] == request_index);
    CUDA_CHECK(cudaEventRecord(ring->consumed[slot], compute_stream));
    request.consumed = true;
    ring->slot_request[slot] = KV_STREAM_NO_REQUEST;
    GGML_ASSERT(ring->current_occupancy > 0);
    --ring->current_occupancy;
}

} // namespace

void ggml_cuda_kv_stream_graph_begin(ggml_cuda_kv_stream_transfer_ring * ring) {
    GGML_ASSERT(ring != nullptr);
    const bool timing_available = kv_stream_collect_timing(ring);
    ring->graph_active = true;
    ring->graph_decode = true;
    ring->graph_decode_span_pages = ring->forced_decode_span_pages != 0 ?
        ring->forced_decode_span_pages :
        (ring->span_tuner.use_bounded() ? KV_STREAM_DECODE_SPAN_PAGES : UINT32_MAX);
    ring->graph_layer_count = 0;
    ring->current_layer = KV_STREAM_NO_LAYER;
    ring->next_request = 0;
    ring->graph_resident_cache = nullptr;
    ring->graph_requests.clear();
    ring->graph_layer_by_k.clear();
    ring->graph_request_by_k_page.clear();
    ring->current_occupancy = 0;
    if (timing_available) {
        ring->current_ring_peak_occupancy = 0;
        ring->current_epoch_uploads = 0;
        ring->copy_sample_recorded = false;
        ring->copy_sample_uploads = 0;
    }
    ring->timing_current = timing_available;
    std::fill(ring->slot_request.begin(), ring->slot_request.end(), KV_STREAM_NO_REQUEST);
}

bool ggml_cuda_kv_stream_graph_add_attention(
        ggml_cuda_kv_stream_transfer_ring * ring,
        ggml_cuda_kv_stream_resident_cache * resident_cache,
        const ggml_tensor * dst) {
    GGML_ASSERT(ring != nullptr);
    const ggml_tensor * K = dst == nullptr ? nullptr : dst->src[1];
    const ggml_tensor * V = dst == nullptr ? nullptr : dst->src[2];
    if (resident_cache == nullptr || dst == nullptr ||
            !ggml_cuda_flash_attn_ext_streamed_supported(dst, ring->page_bytes)) {
        return false;
    }
    if (ring->graph_resident_cache != nullptr && ring->graph_resident_cache != resident_cache) {
        return false;
    }
    ring->graph_decode = ring->graph_decode && dst->src[0]->ne[1] == 1;
    if (dst->src[0]->ne[1] != 1) {
        // Graphs are rebuilt across warmup, prompt chunks, and slot reuse.
        // Relearn pointer-to-layer identity once per prefill graph while the
        // resident page contents are refreshed by the local multi-token path.
        if (ring->graph_resident_cache == nullptr) {
            resident_cache->layer_by_k.clear();
            resident_cache->layer_by_data.clear();
            resident_cache->next_layer = 0;
            ring->graph_resident_cache = resident_cache;
        }
        const uint32_t resident_layer = kv_stream_resident_layer(resident_cache, K->data);
        resident_cache->layer_by_data[K->data] = resident_layer;
        resident_cache->layer_by_data[V->data] = resident_layer;
        char * layer_base = resident_cache->pool_data + resident_cache->scratch_bytes +
            resident_cache->layer_offsets[resident_layer]*resident_cache->page_bytes;
        resident_cache->mirror_by_data[K->data] = layer_base;
        resident_cache->mirror_by_data[V->data] = layer_base +
            size_t(resident_cache->layer_pages[resident_layer])*K->nb[1]*resident_cache->page_tokens;
        return false;
    }
    ring->graph_resident_cache = resident_cache;
    // Resident placement is stable across evaluations, while deadlines must
    // follow this graph's finalized execution order.
    const uint32_t resident_layer = kv_stream_resident_layer(resident_cache, K->data);
    resident_cache->layer_by_data[K->data] = resident_layer;
    resident_cache->layer_by_data[V->data] = resident_layer;
    char * layer_base = resident_cache->pool_data + resident_cache->scratch_bytes +
        resident_cache->layer_offsets[resident_layer]*resident_cache->page_bytes;
    resident_cache->mirror_by_data[K->data] = layer_base;
    resident_cache->mirror_by_data[V->data] = layer_base +
        size_t(resident_cache->layer_pages[resident_layer])*K->nb[1]*resident_cache->page_tokens;

    const int64_t block_tokens = resident_cache->page_tokens;
    const int nchunks = int((K->ne[1] + block_tokens - 1)/block_tokens);
    if (uint32_t(nchunks) <= resident_cache->layer_pages[resident_layer]) {
        return true;
    }
    const uint32_t layer = ring->graph_layer_count++;
    ring->graph_layer_by_k[K->data] = layer;
    auto & page_requests = ring->graph_request_by_k_page[K->data];
    page_requests.assign(nchunks, KV_STREAM_NO_REQUEST);

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        const uint32_t page = uint32_t(chunk);
        if (page < resident_cache->layer_pages[resident_layer]) {
            continue;
        }
        const int64_t token_begin = chunk*block_tokens;
        const int64_t token_count = std::min<int64_t>(block_tokens, K->ne[1] - token_begin);
        const size_t k_row_bytes = ggml_row_size(K->type, K->ne[0]);
        const size_t v_row_bytes = ggml_row_size(V->type, V->ne[0]);

        kv_stream_graph_request request;
        request.k_data = static_cast<const char *>(K->data);
        request.v_data = static_cast<const char *>(V->data);
        request.k_nb1 = K->nb[1];
        request.k_nb2 = K->nb[2];
        request.v_nb1 = V->nb[1];
        request.v_nb2 = V->nb[2];
        request.n_head_kv = K->ne[2];
        request.token_begin = token_begin;
        request.token_count = token_count;
        request.k_row_bytes = k_row_bytes;
        request.v_row_bytes = v_row_bytes;
        request.k_head_bytes = k_row_bytes*token_count;
        request.k_bytes = request.k_head_bytes*K->ne[2];
        request.v_offset = GGML_PAD(request.k_bytes, 128);
        request.v_head_bytes = v_row_bytes*token_count;
        request.v_bytes = request.v_head_bytes*V->ne[2];
        request.layer = layer;
        request.mutable_tail = chunk == nchunks - 1 ||
            kv_stream_page_mutable(resident_cache, page);
        request.eligible = !request.mutable_tail;
        GGML_ASSERT(request.v_offset + request.v_bytes == ring->page_bytes);

        page_requests[page] = ring->graph_requests.size();
        ring->graph_requests.push_back(request);
    }
    return true;
}

void ggml_cuda_kv_stream_graph_finalize(
        ggml_cuda_kv_stream_transfer_ring * ring, cudaStream_t compute_stream) {
    GGML_ASSERT(ring != nullptr);
    ring->last_graph_decode = ring->graph_decode;
    ring->last_graph_bounded = ring->graph_decode_span_pages != UINT32_MAX;
    ring->last_graph_streamed = !ring->graph_requests.empty();
    if (ring->graph_requests.empty()) {
        ring->timing_current = false;
        return;
    }
    if (ring->timing_current) {
        CUDA_CHECK(cudaEventRecord(ring->eval_start, compute_stream));
    }
    kv_stream_graph_fill_free_slots(ring);
}

void ggml_cuda_kv_stream_graph_end(
        ggml_cuda_kv_stream_transfer_ring * ring, cudaStream_t compute_stream) {
    GGML_ASSERT(ring != nullptr);
    if (ring->timing_current) {
        CUDA_CHECK(cudaEventRecord(ring->eval_end, compute_stream));
        ring->timing_pending = true;
        ring->timing_current = false;
    }
}

double ggml_cuda_kv_stream_copy_engine_busy_ratio(
        ggml_cuda_kv_stream_transfer_ring * ring) {
    if (ring == nullptr) {
        return 0.0;
    }
    (void) kv_stream_collect_timing(ring);
    return ring->last_copy_engine_busy_ratio;
}

uint32_t ggml_cuda_kv_stream_last_ring_peak_occupancy(
        const ggml_cuda_kv_stream_transfer_ring * ring) {
    return ring == nullptr ? 0 : ring->last_ring_peak_occupancy;
}

void ggml_cuda_flash_attn_ext_streamed(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        ggml_cuda_kv_stream_transfer_ring * transfer_ring,
        ggml_cuda_kv_stream_resident_cache * resident_cache) {
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        GGML_ABORT("kv-stream streamed flash attention does not support kv_rows (FLASH_ATTN_EXT src[9]); disable LLAMA_KV_ROWS");
    }
    GGML_ASSERT(transfer_ring != nullptr);
    void * stage_data = transfer_ring->pool_data;
    const size_t stage_bytes = transfer_ring->page_bytes;
    GGML_ASSERT(ggml_cuda_flash_attn_ext_streamed_supported(dst, stage_bytes));

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const auto attention_mode =
        ggml_backend_cuda_kv_stream_get_attention_mode(K->type, V->type);
    const bool convert_to_f16 =
        attention_mode == GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_F16;
#ifdef GGML_CUDA_FA_ALL_QUANTS
    const kv_stream_native_partial_fn native_partial =
        attention_mode == GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT ?
            kv_stream_resolve_native_partial(K->type, V->type) : nullptr;
    GGML_ASSERT(attention_mode != GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT ||
        native_partial != nullptr);
#endif // GGML_CUDA_FA_ALL_QUANTS
    const to_fp16_cuda_t converter_k = convert_to_f16 && K->type != GGML_TYPE_F16 ?
        ggml_get_to_fp16_cuda(K->type) : nullptr;
    const to_fp16_cuda_t converter_v = convert_to_f16 && V->type != GGML_TYPE_F16 ?
        ggml_get_to_fp16_cuda(V->type) : nullptr;
    GGML_ASSERT(!convert_to_f16 || K->type == GGML_TYPE_F16 || converter_k != nullptr);
    GGML_ASSERT(!convert_to_f16 || V->type == GGML_TYPE_F16 || converter_v != nullptr);
    const int64_t block_tokens = resident_cache != nullptr ?
        resident_cache->page_tokens : kv_stream_block_tokens(dst, stage_bytes);
    const int nchunks = (K->ne[1] + block_tokens - 1)/block_tokens;
    const int nrows = ggml_nrows(dst);
    const uint32_t maximum_streamed_span_pages = Q->ne[1] == 1 ?
        transfer_ring->graph_decode_span_pages : UINT32_MAX;

    struct chunk_descriptor {
        int64_t token_begin = 0;
        int64_t token_count = 0;
        size_t k_row_bytes = 0;
        size_t v_row_bytes = 0;
        size_t k_head_bytes = 0;
        size_t k_bytes = 0;
        size_t v_offset = 0;
        size_t v_head_bytes = 0;
        size_t v_bytes = 0;
        char * k_stage = nullptr;
        char * v_stage = nullptr;
        size_t k_stage_token_stride = 0;
        size_t k_stage_head_stride = 0;
        size_t v_stage_token_stride = 0;
        size_t v_stage_head_stride = 0;
        bool upload = true;
        bool resident_refresh = false;
        bool streamed = false;
        uint32_t slot = 0;
        size_t request_index = KV_STREAM_NO_REQUEST;
    };

    uint32_t resident_layer = 0;
    if (resident_cache != nullptr) {
        resident_layer = kv_stream_resident_layer(resident_cache, K->data);
    }
    const uint32_t resident_layer_pages = resident_cache == nullptr ?
        0 : resident_cache->layer_pages[resident_layer];
    const bool graph_planned = kv_stream_graph_layer_begin(
        transfer_ring, K->data, ctx.stream());

    std::vector<chunk_descriptor> chunks(nchunks);
    std::vector<size_t> streamed_chunks;
    streamed_chunks.reserve(nchunks);

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        auto & desc = chunks[chunk];
        const int64_t token_begin = chunk*block_tokens;
        const int64_t token_count = std::min<int64_t>(block_tokens, K->ne[1] - token_begin);
        const size_t k_row_bytes = ggml_row_size(K->type, K->ne[0]);
        const size_t v_row_bytes = ggml_row_size(V->type, V->ne[0]);
        const size_t k_head_bytes = k_row_bytes*token_count;
        const size_t k_bytes = k_head_bytes*K->ne[2];
        const size_t v_offset = GGML_PAD(k_bytes, 128);
        const size_t v_head_bytes = v_row_bytes*token_count;
        const size_t v_bytes = v_head_bytes*V->ne[2];
        GGML_ASSERT(v_offset <= stage_bytes && v_bytes <= stage_bytes - v_offset);

        desc.token_begin = token_begin;
        desc.token_count = token_count;
        desc.k_row_bytes = k_row_bytes;
        desc.v_row_bytes = v_row_bytes;
        desc.k_head_bytes = k_head_bytes;
        desc.k_bytes = k_bytes;
        desc.v_offset = v_offset;
        desc.v_head_bytes = v_head_bytes;
        desc.v_bytes = v_bytes;
        desc.k_stage = static_cast<char *>(stage_data);
        desc.v_stage = desc.k_stage + v_offset;
        desc.k_stage_token_stride = k_row_bytes*K->ne[2];
        desc.k_stage_head_stride = k_row_bytes;
        desc.v_stage_token_stride = v_row_bytes*V->ne[2];
        desc.v_stage_head_stride = v_row_bytes;

        if (resident_cache != nullptr) {
            GGML_ASSERT(token_count == resident_cache->page_tokens);
            GGML_ASSERT(v_offset + v_bytes == resident_cache->page_bytes);

            const uint32_t page = token_begin/resident_cache->page_tokens;
            if (page < resident_layer_pages) {
                const size_t resident_index =
                    kv_stream_resident_index(resident_cache, resident_layer, page);
                // Keep each layer's resident K and V in separate token-major
                // planes so resident pages form one directly consumable span.
                char * layer_base = resident_cache->pool_data + resident_cache->scratch_bytes +
                    resident_cache->layer_offsets[resident_layer]*resident_cache->page_bytes;
                const size_t resident_k_plane_bytes =
                    size_t(resident_layer_pages)*k_bytes;
                desc.k_stage = layer_base + size_t(page)*k_bytes;
                desc.v_stage = layer_base + resident_k_plane_bytes + size_t(page)*v_bytes;
                if (resident_cache->loaded[resident_index]) {
                    ++resident_cache->stats.resident_hits;
                    desc.upload = resident_cache->precise_dirty_tracking[resident_layer] ?
                        resident_cache->dirty[resident_index] :
                        (dst->src[0]->ne[1] > 1 || chunk == nchunks - 1);
                    desc.resident_refresh = desc.upload;
                } else {
                    ++resident_cache->stats.resident_misses;
                    resident_cache->loaded[resident_index] = 1;
                }
            } else {
                ++resident_cache->stats.streamed_pages;
                desc.streamed = true;
            }
        } else {
            desc.streamed = true;
        }

        if (desc.streamed) {
            const size_t stream_index = streamed_chunks.size();
            if (graph_planned) {
                desc.request_index = kv_stream_graph_request_index(
                    transfer_ring, K->data, uint32_t(chunk));
                GGML_ASSERT(desc.request_index != KV_STREAM_NO_REQUEST);
            } else {
                desc.slot = uint32_t(stream_index%transfer_ring->active_slots);
                desc.k_stage = transfer_ring->pool_data + size_t(desc.slot)*desc.k_bytes;
                desc.v_stage = transfer_ring->pool_data +
                    size_t(transfer_ring->active_slots)*desc.k_bytes +
                    size_t(desc.slot)*desc.v_bytes;
            }
            streamed_chunks.push_back(chunk);
        }
    }

    // Turbo pairs classify to the F16 path so streamed spans can dequantize,
    // but their native kernels read the coalesced resident span directly.
    // Route fully resident (or single-page) turbo runs to native FA like
    // DIRECT. Support-gated: native FA aborts on uncovered geometries.
    // Turbo on either side makes the per-page F16 conversion wasteful: the
    // plain native kernels take mixed turbo + q8_0/f16 pairs directly.
    // Narrowed to both sides in {turbo, q8_0, f16} with at least one turbo:
    // the tip's pair check (kv_stream_direct_attention_pair_supported)
    // encodes the same set, and the VEC dispatch has no BF16/Q4_x/Q5_x
    // x turbo instances.
    const auto turbo_kv = [](ggml_type t) {
        return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0
            || t == GGML_TYPE_TQ5_0 || t == GGML_TYPE_TQ6_0;
    };
    const auto turbo_fast_side = [&](ggml_type t) {
        return turbo_kv(t) || t == GGML_TYPE_Q8_0 || t == GGML_TYPE_F16;
    };
    const bool turbo_pair =
        turbo_fast_side(K->type) && turbo_fast_side(V->type) &&
        (turbo_kv(K->type) || turbo_kv(V->type));
    const bool turbo_native_supported =
        turbo_pair && ggml_cuda_flash_attn_ext_supported(ggml_cuda_get_device(), dst);
    const bool turbo_fast = convert_to_f16 && turbo_native_supported &&
        (streamed_chunks.empty() || nchunks == 1);
    const bool effective_convert = convert_to_f16 && !turbo_fast;
    // MMA reads staged pages directly: native quantized/turbo tiles in native
    // mode, F16-converted tiles in F16 mode. So type is not a gate. Width is:
    // MMA partial pins parallel_blocks to 1, so narrow decode queries stay on
    // vec partial.
    const bool use_mma_prefill =
        Q->ne[1] > 8 && Q->ne[0] == 256 && V->ne[0] == 256 &&
        mask != nullptr && Q->ne[2] % K->ne[2] == 0 && Q->ne[2]/K->ne[2] <= 8;
    const int partial_count = use_mma_prefill ? 1 : kv_stream_parts_per_chunk();
    GGML_ASSERT(partial_count > 0 && partial_count <= KV_STREAM_MAX_PARTS_PER_CHUNK);
    GGML_ASSERT(Q->ne[1] > 0 && nrows % Q->ne[1] == 0);
    const int64_t rows_per_query = nrows/Q->ne[1];
    const int64_t workspace_queries = use_mma_prefill ? Q->ne[1] :
        std::min<int64_t>(Q->ne[1], KV_STREAM_QUERY_WORKSPACE_TOKENS);
    const size_t workspace_rows = size_t(workspace_queries*rows_per_query);
    const size_t workspace_elements = workspace_rows*dst->ne[0];

    ggml_cuda_pool & pool = ctx.pool();
    ggml_cuda_pool_alloc<float> parts(pool);
    ggml_cuda_pool_alloc<float2> meta(pool);
    ggml_cuda_pool_alloc<float> accumulator(pool);
    ggml_cuda_pool_alloc<float2> accumulator_meta(pool);
    const bool needs_partial_reduction = effective_convert || (!streamed_chunks.empty() && nchunks > 1);
    if (needs_partial_reduction) {
        parts.alloc(size_t(partial_count)*workspace_elements);
        meta.alloc(size_t(partial_count)*workspace_rows);
        accumulator.alloc(ggml_nelements(dst));
        accumulator_meta.alloc(nrows);
    }

    auto upload = [&](const chunk_descriptor & desc, cudaStream_t stream) {
        if (!desc.upload) {
            return;
        }
        GGML_ASSERT(K->nb[1] == desc.k_stage_token_stride && K->nb[2] == desc.k_stage_head_stride);
        GGML_ASSERT(V->nb[1] == desc.v_stage_token_stride && V->nb[2] == desc.v_stage_head_stride);
        size_t dirty_row_count = 0;
        if (resident_cache != nullptr && desc.resident_refresh &&
                !resident_cache->all_pages_mutable) {
            for (const int64_t row : resident_cache->dirty_rows) {
                if (row >= desc.token_begin && row < desc.token_begin + desc.token_count) {
                    ++dirty_row_count;
                }
            }
        }
        const size_t dirty_bytes = dirty_row_count*(desc.k_stage_token_stride + desc.v_stage_token_stride);
        if (dirty_row_count > 0 && dirty_bytes < desc.k_bytes + desc.v_bytes) {
            for (const int64_t row : resident_cache->dirty_rows) {
                if (row < desc.token_begin || row >= desc.token_begin + desc.token_count) {
                    continue;
                }
                const size_t page_row = size_t(row - desc.token_begin);
                CUDA_CHECK(cudaMemcpyAsync(
                    desc.k_stage + page_row*desc.k_stage_token_stride,
                    static_cast<const char *>(K->data) + row*K->nb[1],
                    desc.k_stage_token_stride, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(
                    desc.v_stage + page_row*desc.v_stage_token_stride,
                    static_cast<const char *>(V->data) + row*V->nb[1],
                    desc.v_stage_token_stride, cudaMemcpyHostToDevice, stream));
            }
            transfer_ring->host_to_device_copy_commands += 2*dirty_row_count;
            resident_cache->stats.host_to_device_bytes += dirty_bytes;
            return;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            desc.k_stage, static_cast<const char *>(K->data) + desc.token_begin*K->nb[1],
            desc.k_bytes, cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(
            desc.v_stage, static_cast<const char *>(V->data) + desc.token_begin*V->nb[1],
            desc.v_bytes, cudaMemcpyHostToDevice, stream));
        transfer_ring->host_to_device_copy_commands += 2;
        if (resident_cache != nullptr) {
            resident_cache->stats.host_to_device_bytes += desc.k_bytes + desc.v_bytes;
        }
    };

    auto schedule_streamed = [&](size_t stream_index) {
        auto & desc = chunks[streamed_chunks[stream_index]];
        const uint32_t slot = desc.slot;
        if (transfer_ring->slot_used[slot]) {
            CUDA_CHECK(cudaStreamWaitEvent(
                transfer_ring->copy_stream, transfer_ring->consumed[slot], 0));
            ++transfer_ring->stage_slot_reuses;
        }
        upload(desc, transfer_ring->copy_stream);
        CUDA_CHECK(cudaEventRecord(transfer_ring->ready[slot], transfer_ring->copy_stream));
        transfer_ring->slot_used[slot] = 1;
        ++transfer_ring->asynchronous_page_uploads;
        return size_t(1);
    };

    // Group consecutive streamed pages with consecutive stage slots and token
    // ranges into one wide H2D copy pair: WDDM call overhead dominates deep
    // spill decode, so one wide memcpy beats per-page copies.
    auto schedule_streamed_batch = [&](size_t stream_index, size_t max_pages) {
        auto & first = chunks[streamed_chunks[stream_index]];
        if (!first.upload) {
            return schedule_streamed(stream_index);
        }
        size_t count = 1;
        while (count < max_pages && stream_index + count < streamed_chunks.size()) {
            auto & next = chunks[streamed_chunks[stream_index + count]];
            if (!next.upload ||
                    next.slot != first.slot + count ||
                    next.token_begin != first.token_begin + int64_t(count)*block_tokens ||
                    next.token_count != first.token_count) {
                break;
            }
            ++count;
        }
        // The wide memcpy relies on host contiguity; upload() carried these
        // asserts, so repeat them here (the batch path skips upload()).
        GGML_ASSERT(K->nb[1] == first.k_stage_token_stride && K->nb[2] == first.k_stage_head_stride);
        GGML_ASSERT(V->nb[1] == first.v_stage_token_stride && V->nb[2] == first.v_stage_head_stride);
        for (size_t i = 0; i < count; ++i) {
            auto & member = chunks[streamed_chunks[stream_index + i]];
            if (transfer_ring->slot_used[member.slot]) {
                CUDA_CHECK(cudaStreamWaitEvent(
                    transfer_ring->copy_stream, transfer_ring->consumed[member.slot], 0));
                ++transfer_ring->stage_slot_reuses;
            }
        }
        CUDA_CHECK(cudaMemcpyAsync(
            first.k_stage, static_cast<const char *>(K->data) + first.token_begin*K->nb[1],
            count*first.k_bytes, cudaMemcpyHostToDevice, transfer_ring->copy_stream));
        CUDA_CHECK(cudaMemcpyAsync(
            first.v_stage, static_cast<const char *>(V->data) + first.token_begin*V->nb[1],
            count*first.v_bytes, cudaMemcpyHostToDevice, transfer_ring->copy_stream));
        transfer_ring->host_to_device_copy_commands += 2;
        if (resident_cache != nullptr) {
            resident_cache->stats.host_to_device_bytes += count*(first.k_bytes + first.v_bytes);
        }
        // Record a ready event per member: one shared batch event would be
        // re-recorded by a refill before a partially consumed span's later
        // members are waited on (F16 mode always spans one page), stalling
        // the copy. Costs count event records and the compute-wait
        // reduction, keeps the copy reduction.
        for (size_t i = 0; i < count; ++i) {
            auto & member = chunks[streamed_chunks[stream_index + i]];
            CUDA_CHECK(cudaEventRecord(
                transfer_ring->ready[member.slot], transfer_ring->copy_stream));
            transfer_ring->slot_used[member.slot] = 1;
            ++transfer_ring->asynchronous_page_uploads;
        }
        return count;
    };

    size_t stream_index = 0;
    if (!graph_planned && !streamed_chunks.empty()) {
        // SET_ROWS and all other producers for this layer are ordered before
        // this marker on the compute stream. The copy stream may then run
        // independently while attention consumes previously prepared pages.
        CUDA_CHECK(cudaEventRecord(transfer_ring->producer_ready, ctx.stream()));
        CUDA_CHECK(cudaStreamWaitEvent(
            transfer_ring->copy_stream, transfer_ring->producer_ready, 0));
        const size_t initial = std::min<size_t>(
            transfer_ring->active_slots, streamed_chunks.size());
        while (stream_index < initial) {
            stream_index += schedule_streamed_batch(stream_index, initial - stream_index);
        }
    }

    for (int chunk = 0; chunk < nchunks; ++chunk) {
        auto & desc = chunks[chunk];
        uint32_t streamed_span_pages = 0;
        if (desc.streamed) {
            streamed_span_pages = 1;
            uint32_t ready_slot = desc.slot;
            if (graph_planned) {
                auto & request = transfer_ring->graph_requests[desc.request_index];
                GGML_ASSERT(request.scheduled && !request.consumed);
                desc.slot = request.slot;
                ready_slot = request.ready_slot;
                desc.k_stage = transfer_ring->pool_data + size_t(desc.slot)*desc.k_bytes;
                desc.v_stage = transfer_ring->pool_data +
                    size_t(transfer_ring->active_slots)*desc.k_bytes +
                    size_t(desc.slot)*desc.v_bytes;
                if (request.deadline_sample) {
                    kv_stream_record_deadline<<<1, 1, 0, ctx.stream()>>>(
                        transfer_ring->ready_flags_device + desc.slot,
                        transfer_ring->deadline_counters_device + 0,
                        transfer_ring->deadline_counters_device + 1);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
            CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), transfer_ring->ready[ready_slot], 0));
            ++transfer_ring->compute_stream_waits;

            // Coalesce ready pages that occupy consecutive plane slots. The
            // head stride remains the full active-ring plane width, while the
            // tensor's token extent grows across adjacent slots.
            // Kept on the raw convert flag: turbo-fast runs never enter this
            // loop (nothing streams, or a single staged page needs no coalescing).
            while (!convert_to_f16 &&
                    streamed_span_pages < maximum_streamed_span_pages &&
                    chunk + int(streamed_span_pages) < nchunks) {
                auto & candidate = chunks[chunk + streamed_span_pages];
                uint32_t candidate_ready_slot = candidate.slot;
                if (!candidate.streamed) {
                    break;
                }
                if (graph_planned) {
                    auto & request = transfer_ring->graph_requests[candidate.request_index];
                    if (!request.scheduled || request.consumed) {
                        break;
                    }
                    candidate.slot = request.slot;
                    candidate_ready_slot = request.ready_slot;
                    candidate.k_stage = transfer_ring->pool_data +
                        size_t(candidate.slot)*candidate.k_bytes;
                    candidate.v_stage = transfer_ring->pool_data +
                        size_t(transfer_ring->active_slots)*candidate.k_bytes +
                        size_t(candidate.slot)*candidate.v_bytes;
                }
                if (candidate.slot != desc.slot + streamed_span_pages ||
                        candidate.token_begin != desc.token_begin +
                            int64_t(streamed_span_pages)*block_tokens) {
                    break;
                }
                if (graph_planned) {
                    auto & request = transfer_ring->graph_requests[candidate.request_index];
                    if (request.deadline_sample) {
                        kv_stream_record_deadline<<<1, 1, 0, ctx.stream()>>>(
                            transfer_ring->ready_flags_device + candidate.slot,
                            transfer_ring->deadline_counters_device + 0,
                            transfer_ring->deadline_counters_device + 1);
                        CUDA_CHECK(cudaGetLastError());
                    }
                }
                if (candidate_ready_slot != ready_slot) {
                    CUDA_CHECK(cudaStreamWaitEvent(
                        ctx.stream(), transfer_ring->ready[candidate_ready_slot], 0));
                    ++transfer_ring->compute_stream_waits;
                    ready_slot = candidate_ready_slot;
                }
                ++streamed_span_pages;
            }
            desc.token_count = int64_t(streamed_span_pages)*block_tokens;
            if (resident_cache != nullptr) {
                ++resident_cache->stats.streamed_attention_spans;
                resident_cache->stats.streamed_pages_attended += streamed_span_pages;
            }
        } else {
            if (effective_convert) {
                // Generic quantized K/V is converted one page at a time into
                // the bounded workspace. Keep resident pages separate so the
                // fallback never creates a context-sized F16 allocation.
                upload(desc, ctx.stream());
                if (desc.upload && resident_cache->precise_dirty_tracking[resident_layer]) {
                    resident_cache->dirty[kv_stream_resident_index(
                        resident_cache, resident_layer, uint32_t(chunk))] = 0;
                }
                ++resident_cache->stats.resident_attention_spans;
                ++resident_cache->stats.resident_pages_attended;
            } else {
                // Native kernels consume the resident K/V prefix in one span.
                if (chunk > 0) {
                    continue;
                }
                const uint32_t resident_span_pages =
                    std::min<uint32_t>(uint32_t(nchunks), resident_layer_pages);
                GGML_ASSERT(resident_span_pages > 0);
                for (uint32_t page = 0; page < resident_span_pages; ++page) {
                    upload(chunks[page], ctx.stream());
                    if (chunks[page].upload &&
                            resident_cache->precise_dirty_tracking[resident_layer]) {
                        resident_cache->dirty[
                            kv_stream_resident_index(resident_cache, resident_layer, page)] = 0;
                    }
                }
                desc.token_count = int64_t(resident_span_pages)*block_tokens;
                desc.k_head_bytes = desc.k_row_bytes*desc.token_count;
                desc.k_bytes = desc.k_head_bytes*K->ne[2];
                desc.v_head_bytes = desc.v_row_bytes*desc.token_count;
                desc.v_bytes = desc.v_head_bytes*V->ne[2];
                ++resident_cache->stats.resident_attention_spans;
                resident_cache->stats.resident_pages_attended += resident_span_pages;
            }
        }

        ggml_tensor staged_k = *K;
        ggml_tensor staged_v = *V;
        staged_k.data = desc.k_stage;
        staged_k.ne[1] = desc.token_count;
        staged_k.nb[1] = desc.k_stage_token_stride;
        staged_k.nb[2] = desc.k_stage_head_stride;
        staged_k.nb[3] = desc.k_stage_token_stride*desc.token_count;
        staged_v.data = desc.v_stage;
        staged_v.ne[1] = desc.token_count;
        staged_v.nb[1] = desc.v_stage_token_stride;
        staged_v.nb[2] = desc.v_stage_head_stride;
        staged_v.nb[3] = desc.v_stage_token_stride*desc.token_count;
        if (turbo_fast) {
            // turbo_fast implies nchunks == 1, so the single chunk spans all
            // K->ne[1] rows; the native FA path needs the full extent.
            GGML_ASSERT(staged_k.ne[1] == K->ne[1]);
        }

        ggml_tensor converted_k{};
        ggml_tensor converted_v{};
        if (effective_convert) {
            GGML_ASSERT(transfer_ring->conversion_data != nullptr);
            const size_t k_elements = size_t(K->ne[0])*desc.token_count*K->ne[2];
            const size_t v_elements = size_t(V->ne[0])*desc.token_count*V->ne[2];
            const size_t k_f16_bytes = k_elements*sizeof(half);
            const size_t v_f16_offset = GGML_PAD(k_f16_bytes, 128);
            const size_t v_f16_bytes = v_elements*sizeof(half);
            GGML_ASSERT(v_f16_offset <= transfer_ring->conversion_bytes &&
                v_f16_bytes <= transfer_ring->conversion_bytes - v_f16_offset);

            auto convert_page = [&](const ggml_tensor & src, half * converted,
                    size_t elements, to_fp16_cuda_t converter) {
                if (converter == nullptr) {
                    CUDA_CHECK(cudaMemcpyAsync(
                        converted, src.data, elements*sizeof(half),
                        cudaMemcpyDeviceToDevice, ctx.stream()));
                    return;
                }
                converter(src.data, converted, elements, ctx.stream());
            };

            auto * converted_k_data = reinterpret_cast<half *>(transfer_ring->conversion_data);
            auto * converted_v_data = reinterpret_cast<half *>(
                transfer_ring->conversion_data + v_f16_offset);
            convert_page(staged_k, converted_k_data, k_elements, converter_k);
            convert_page(staged_v, converted_v_data, v_elements, converter_v);

            converted_k = staged_k;
            converted_k.type = GGML_TYPE_F16;
            converted_k.data = converted_k_data;
            converted_k.nb[0] = sizeof(half);
            converted_k.nb[1] = size_t(K->ne[0])*K->ne[2]*sizeof(half);
            converted_k.nb[2] = size_t(K->ne[0])*sizeof(half);
            converted_k.nb[3] = converted_k.nb[1]*converted_k.ne[1];
            converted_v = staged_v;
            converted_v.type = GGML_TYPE_F16;
            converted_v.data = converted_v_data;
            converted_v.nb[0] = sizeof(half);
            converted_v.nb[1] = size_t(V->ne[0])*V->ne[2]*sizeof(half);
            converted_v.nb[2] = size_t(V->ne[0])*sizeof(half);
            converted_v.nb[3] = converted_v.nb[1]*converted_v.ne[1];
        }
        ggml_tensor staged_mask{};
        ggml_tensor * staged_mask_ptr = nullptr;
        if (mask != nullptr) {
            staged_mask = *mask;
            staged_mask.data = static_cast<char *>(mask->data) + desc.token_begin*mask->nb[0];
            staged_mask.ne[0] = desc.token_count;
            staged_mask_ptr = &staged_mask;
        }
        GGML_ASSERT(staged_mask_ptr == nullptr || staged_mask_ptr->ne[0] == staged_k.ne[1]);

        ggml_tensor staged_dst = *dst;
        staged_dst.src[1] = effective_convert ? &converted_k : &staged_k;
        staged_dst.src[2] = effective_convert ? &converted_v : &staged_v;
        staged_dst.src[3] = staged_mask_ptr;

        // Preserve normal CUDA flash attention when the active cache is fully resident or fits in one streamed page.
        // This avoids a partial reduction and keeps logits identical to a non-streamed cache.
        if (!effective_convert && (streamed_chunks.empty() || nchunks == 1)) {
            ggml_cuda_flash_attn_ext(ctx, &staged_dst);
            if (desc.streamed) {
                if (graph_planned) {
                    kv_stream_graph_release(transfer_ring, desc.request_index, ctx.stream());
                    kv_stream_graph_fill_free_slots(transfer_ring);
                } else {
                    CUDA_CHECK(cudaEventRecord(transfer_ring->consumed[desc.slot], ctx.stream()));
                }
            }
            return;
        }

        GGML_ASSERT(needs_partial_reduction);

        // Keep each staged KV span alive while all bounded query tiles consume it.
        // This bounds vector scratch without issuing another H2D transfer for the span.
        for (int64_t query_begin = 0; query_begin < Q->ne[1]; query_begin += workspace_queries) {
            const int64_t query_count = std::min<int64_t>(
                workspace_queries, Q->ne[1] - query_begin);
            ggml_tensor query_q = *Q;
            query_q.data = static_cast<char *>(Q->data) + query_begin*Q->nb[1];
            query_q.ne[1] = query_count;

            ggml_tensor query_mask{};
            ggml_tensor * query_mask_ptr = nullptr;
            if (staged_mask_ptr != nullptr) {
                query_mask = *staged_mask_ptr;
                query_mask.data = static_cast<char *>(staged_mask_ptr->data) +
                    query_begin*mask->nb[1];
                query_mask.ne[1] = query_count;
                query_mask_ptr = &query_mask;
            }

            ggml_tensor query_dst = staged_dst;
            query_dst.ne[1] = query_count;
            query_dst.src[0] = &query_q;
            query_dst.src[3] = query_mask_ptr;

            if (use_mma_prefill) {
                ggml_cuda_flash_attn_ext_mma_f16_partial_case<256, 256, 8, 8>(
                    ctx, &query_dst, parts.ptr, meta.ptr);
                if (resident_cache != nullptr) {
                    ++resident_cache->stats.mma_prefill_attention_spans;
                }
            } else {
                if (effective_convert) {
                    ggml_cuda_flash_attn_ext_vec_partial_case<
                        KV_STREAM_HEAD_DIM, GGML_TYPE_F16, GGML_TYPE_F16>(
                            ctx, &query_dst, parts.ptr, meta.ptr, partial_count);
                } else {
#ifdef GGML_CUDA_FA_ALL_QUANTS
                    GGML_ASSERT(native_partial != nullptr);
                    native_partial(ctx, &query_dst, parts.ptr, meta.ptr, partial_count);
#else
                    GGML_ABORT("native quantized KV streaming requires GGML_CUDA_FA_ALL_QUANTS");
#endif // GGML_CUDA_FA_ALL_QUANTS
                }
            }

            const int tile_nrows = int(query_count*rows_per_query);
            const size_t row_offset = size_t(query_begin*rows_per_query);
            const dim3 blocks(tile_nrows, 1, 1);
            const dim3 threads(KV_STREAM_HEAD_DIM, 1, 1);
            const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
            ggml_cuda_kernel_launch(
                kv_stream_accumulate_chunk_results<KV_STREAM_HEAD_DIM>, launch_params,
                parts.ptr, meta.ptr, accumulator.ptr + row_offset*dst->ne[0],
                accumulator_meta.ptr + row_offset, tile_nrows, chunk == 0, partial_count);
            CUDA_CHECK(cudaGetLastError());
        }

        if (desc.streamed) {
            if (graph_planned) {
                for (uint32_t page = 0; page < streamed_span_pages; ++page) {
                    kv_stream_graph_release(
                        transfer_ring, chunks[chunk + page].request_index, ctx.stream());
                }
                kv_stream_graph_fill_free_slots(transfer_ring);
            } else {
                for (uint32_t page = 0; page < streamed_span_pages; ++page) {
                    CUDA_CHECK(cudaEventRecord(
                        transfer_ring->consumed[chunks[chunk + page].slot], ctx.stream()));
                }
                // Refill exactly the consumed pages so freed slots are reused
                // one to one and no batch ever waits on a live consumer.
                size_t remaining = streamed_span_pages;
                while (remaining > 0 && stream_index < streamed_chunks.size()) {
                    const size_t got = schedule_streamed_batch(stream_index, remaining);
                    stream_index += got;
                    remaining -= got;
                }
            }
            chunk += int(streamed_span_pages) - 1;
        }
    }

    const dim3 blocks(nrows, 1, 1);
    const dim3 threads(KV_STREAM_HEAD_DIM, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 0, ctx.stream());
    ggml_cuda_kernel_launch(kv_stream_normalize_chunk_results<KV_STREAM_HEAD_DIM>, launch_params,
        accumulator.ptr, accumulator_meta.ptr, static_cast<float *>(dst->data), nrows);
    CUDA_CHECK(cudaGetLastError());
}

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include "../ggml-sjkvarn.h"

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33, const bool packed) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    using lane_mask_t = std::conditional_t<warp_size == 64, uint64_t, uint32_t>;
    constexpr uint64_t ballot_mask = ~(lane_mask_t)0;
    const auto popc = [](const lane_mask_t mask) {
        if constexpr (warp_size == 64) {
            return __popcll(mask);
        } else {
            return __popc(mask);
        }
    };
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        lane_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    // [#175] packed: bit i%32 of I32 word i/32 set = visible (s31/s33 still count halves)
                    selected |= (!oob || q < q1 - q0) && (packed ?
                        ((((const uint32_t *) (mask + q*s31))[i >> 5] >> (i & 31)) & 1u) != 0 :
                        isfinite(__half2float(mask[q*s31 + i])));
                }
            }
            selected_warp[item] = (lane_mask_t)__ballot_sync(ballot_mask, (int) selected);
            warp_count += popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const lane_mask_t lane_mask = lane == 0 ? 0 : ((lane_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((lane_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const bool packed = mask->type == GGML_TYPE_I32;
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 2 || ncols1 == 4 || ncols1 == 8); // 2/4: [G16]
    const bool oob = n_queries % ncols1 != 0;
    const auto kernel = ncols1 == 1 ? flash_attn_mask_to_sparse_indices<1, false> :
                        ncols1 == 2 ? (oob ? flash_attn_mask_to_sparse_indices<2, true> : flash_attn_mask_to_sparse_indices<2, false>) :
                        ncols1 == 4 ? (oob ? flash_attn_mask_to_sparse_indices<4, true> : flash_attn_mask_to_sparse_indices<4, false>) :
                                      (oob ? flash_attn_mask_to_sparse_indices<8, true> : flash_attn_mask_to_sparse_indices<8, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]*(packed ? 32 : 1)), n_queries, n_kv_max, s31, s33, packed);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// LLAMA_QSA_DIRECT_LISTS: the same per-tile lists as flash_attn_mask_to_sparse_indices, built from the selected-cell rows
// (src[8], cells >= n_cells are dead) instead of the n_kv-wide mask: the tile's cells are set in a shared bitmap, then
// written in ascending order and cut at n_kv_max, which is the order and the cut of the mask scan.
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_rows_to_sparse_indices(
        const int32_t * rows, int32_t * indices, int32_t * counts, const int c0, const int n_cells, const int n_sel, const int64_t s_row,
        const int n_queries, const int n_kv_max) {
    ggml_cuda_pdl_sync();

    extern __shared__ uint32_t cell_bits[];
    __shared__ int warp_sums[256/WARP_SIZE];
    const int tid     = threadIdx.x;
    const int group   = blockIdx.x;
    const int n_words = (n_cells + 31)/32;
    int32_t * out = indices + int64_t(group)*n_kv_max;

    for (int w = tid; w < n_words; w += blockDim.x) {
        cell_bits[w] = 0;
    }
    __syncthreads();
    const int q0 = group*ncols1;
#pragma unroll
    for (int q = 0; q < ncols1; ++q) {
        if (oob && q0 + q >= n_queries) {
            break;
        }
        const int32_t * row = rows + int64_t(q0 + q)*s_row;
        for (int s = tid; s < n_sel; s += blockDim.x) {
            const int32_t c = row[s] - c0;
            if (c >= 0 && c < n_cells) {
                atomicOr(&cell_bits[c >> 5], 1u << (c & 31));
            }
        }
    }
    __syncthreads();

    // each thread owns a contiguous run of words; an exclusive scan of the run counts gives its first output slot
    const int per_thread = (n_words + blockDim.x - 1)/blockDim.x;
    const int w0 = min(tid*per_thread, n_words);
    const int w1 = min(w0 + per_thread, n_words);
    int run = 0;
    for (int w = w0; w < w1; ++w) {
        run += __popc(cell_bits[w]);
    }
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    int incl = run;
#pragma unroll
    for (int off = 1; off < WARP_SIZE; off *= 2) {
        const int v = __shfl_up_sync(0xFFFFFFFF, incl, off);
        incl += lane >= off ? v : 0;
    }
    if (lane == WARP_SIZE - 1) {
        warp_sums[warp] = incl;
    }
    __syncthreads();
    int base = incl - run;
    int total = 0;
    for (int iw = 0; iw < (int) (blockDim.x/WARP_SIZE); ++iw) {
        base  += iw < warp ? warp_sums[iw] : 0;
        total += warp_sums[iw];
    }
    for (int w = w0; w < w1 && base < n_kv_max; ++w) {
        uint32_t b = cell_bits[w];
        while (b != 0 && base < n_kv_max) {
            const int bit = __ffs(b) - 1;
            b &= b - 1;
            out[base++] = w*32 + bit;
        }
    }
    const int count = min(total, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        out[i] = -1;
    }
    if (tid == 0) {
        counts[group] = count;
    }
    __syncthreads();
    ggml_cuda_pdl_lc();
}

static __global__ void flash_attn_sparse_lists_diff(
        const int32_t * a, const int32_t * b, const int64_t n, unsigned long long * n_diff) {
    unsigned long long d = 0;
    for (int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x; i < n; i += int64_t(gridDim.x)*blockDim.x) {
        d += a[i] != b[i];
    }
    if (d) {
        atomicAdd(n_diff, d);
    }
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// the window of the selected-cell rows that the next attention call covers: a chunked caller (the SJ-KVaRN prefill KV
// chunks) attends queries [q0, q0 + n_queries) over cells [c0, c0 + n_cells) of the node, the rows hold node cells
static thread_local int64_t fattn_rows_q0 = 0;
static thread_local int     fattn_rows_c0 = 0;

void ggml_cuda_flash_attn_ext_set_rows_window(const int64_t q0, const int c0) {
    fattn_rows_q0 = q0;
    fattn_rows_c0 = c0;
}

int ggml_cuda_flash_attn_ext_direct_lists_mode() {
    static const int mode = [] { const char * e = getenv("LLAMA_QSA_DIRECT_LISTS"); if (e) return atoi(e); const char * l = getenv("LLAMA_LEAN_PROMPT"); return l && atoi(l) != 0 ? 1 : 0; }(); // LLAMA_LEAN_PROMPT (unset = off; set by llama_context on small cards): see qwen4exp.cpp
    return mode;
}

// false: the caller scans the mask. Mode 2 also scans and logs how many list entries and counts differ (synchronizes).
bool ggml_cuda_flash_attn_ext_lists_from_rows(
        ggml_backend_cuda_context & ctx, const ggml_tensor * rows, const ggml_tensor * mask, int32_t * indices, int32_t * counts,
        int32_t n_queries, int32_t ncols1, int32_t n_kv_max, int64_t n_lists) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(ctx, rows, mask, indices, counts, n_queries, ncols1, n_kv_max, n_lists);
    return false;
#else
    static const bool nc1_enabled = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_DIRECT_LISTS_NC1");
        return e != nullptr && e[0] != '\0' && std::strcmp(e, "0") != 0 &&
               std::strcmp(e, "off") != 0 && std::strcmp(e, "false") != 0 && std::strcmp(e, "no") != 0;
    }();
    const int mode = ggml_cuda_flash_attn_ext_direct_lists_mode();
    const int n_cells = (int) (mask->ne[0]*(mask->type == GGML_TYPE_I32 ? 32 : 1)); // [#175] packed: one bit per cell
    const size_t smem = size_t((n_cells + 31)/32)*sizeof(uint32_t);
    const int64_t q0 = fattn_rows_q0;
    // Reserve 256 B headroom for static __shared__ warp_sums in flash_attn_rows_to_sparse_indices (no extended smem opt-in).
    const bool ncols1_ok = (ncols1 == 1 && nc1_enabled) || ncols1 == 2 || ncols1 == 4 || ncols1 == 8;
    if (mode <= 0 || rows == nullptr || rows->type != GGML_TYPE_I32 || rows->ne[1] < q0 + n_queries || rows->ne[2] != 1 ||
            rows->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1 || smem > 48*1024 - 256 ||
            rows->nb[0] != sizeof(int32_t) || (rows->nb[1] % sizeof(int32_t)) != 0 || !ncols1_ok) {
        return false;
    }
    const int n_groups = (n_queries + ncols1 - 1)/ncols1;
    if (n_lists != n_groups) {
        return false; // query tiles are not ncols1 tokens (compact Q5/G6): keep the mask scan's layout
    }
    if (ncols1 == 1) {
        static std::atomic<bool> logged_nc1{false};
        if (!logged_nc1.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[Q4_DIRECT_LISTS_NC1] engaged (n_queries=%d, n_cells=%d, n_sel=%lld, n_kv_max=%d)\n",
                n_queries, n_cells, (long long) rows->ne[0], n_kv_max);
        }
    }
    cudaStream_t stream = ctx.stream();
    const bool oob = n_queries % ncols1 != 0;
    const auto kernel = ncols1 == 1 ? flash_attn_rows_to_sparse_indices<1, false> :
                        ncols1 == 2 ? (oob ? flash_attn_rows_to_sparse_indices<2, true> : flash_attn_rows_to_sparse_indices<2, false>) :
                        ncols1 == 4 ? (oob ? flash_attn_rows_to_sparse_indices<4, true> : flash_attn_rows_to_sparse_indices<4, false>) :
                                      (oob ? flash_attn_rows_to_sparse_indices<8, true> : flash_attn_rows_to_sparse_indices<8, false>);
    const ggml_cuda_kernel_launch_params launch_params(dim3(n_groups, 1, 1), dim3(256, 1, 1), smem, stream);
    ggml_cuda_kernel_launch(kernel, launch_params, (const int32_t *) ((const char *) rows->data + q0*rows->nb[1]), indices, counts,
        fattn_rows_c0, n_cells, (int) rows->ne[0],
        (int64_t) (rows->nb[1]/sizeof(int32_t)), (int) n_queries, (int) n_kv_max);
    CUDA_CHECK(cudaGetLastError());
    if (mode >= 2) {
        const int64_t n_list = int64_t(n_groups)*n_kv_max;
        ggml_cuda_pool_alloc<int32_t> ref(ctx.pool(), n_list + n_groups);
        ggml_cuda_pool_alloc<unsigned long long> n_diff(ctx.pool(), 1);
        ggml_cuda_flash_attn_ext_compact_mask(mask, ref.get(), ref.get() + n_list, n_queries, ncols1, n_kv_max, stream);
        CUDA_CHECK(cudaMemsetAsync(n_diff.get(), 0, sizeof(unsigned long long), stream));
        flash_attn_sparse_lists_diff<<<256, 256, 0, stream>>>(indices, ref.get(), n_list, n_diff.get());
        flash_attn_sparse_lists_diff<<<1, 256, 0, stream>>>(counts, ref.get() + n_list, n_groups, n_diff.get());
        unsigned long long diff = 0;
        CUDA_CHECK(cudaMemcpyAsync(&diff, n_diff.get(), sizeof(diff), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        static unsigned long long calls = 0, bad = 0;
        ++calls;
        bad += diff != 0;
        if (diff != 0 || calls <= 4 || calls % 64 == 0) {
            GGML_LOG_INFO("[QSA lists] call %llu: n_queries %d n_cells %d n_kv_max %d: %llu entries differ from the mask scan (%llu bad calls)\n",
                calls, n_queries, n_cells, n_kv_max, diff, bad);
        }
    }
    return true;
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    // [G16] the (4,16)/(2,16) tiles replace the (8,8) tile for the same heads, keep its depth threshold
    const int ncols1_gather = (ncols1 > 1 && ncols2 == 16 && K->ne[0] == 256) ? 8 : ncols1;
    const int64_t n_gather = (ncols1_gather == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1_gather) * (int64_t) n_kv_max;

    // GGML_CUDA_FA_SPARSE_MIN_KV=<cells>: prompt batches (>= 256 queries) gather once the cache holds that many cells
    // (never under 2x the selected cells). Default 16384; =0 restores the tile rule (32768).
    static const int64_t min_kv_env = [] {
        const char * value = getenv("GGML_CUDA_FA_SPARSE_MIN_KV");
        return value ? std::max<int64_t>(0, atoll(value)) : 16384;
    }();
    const int64_t tile_min_kv = std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
    // Only wide multi-query tiles (ncols1 > 1) share one gathered union across queries; keep tile_min_kv for ncols1 == 1.
    const bool override_min_kv = min_kv_env > 0 && ncols1 > 1 && Q->ne[1] >= 256;
    const int64_t min_kv = override_min_kv ?
        std::max<int64_t>(min_kv_env, 2*(int64_t) n_kv_max) :
        tile_min_kv;

    const bool use = ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && ggml_flash_attn_ext_get_kv_rows(dst) == nullptr && // kv_rows: src[9] here (upstream uses src[5], taken by SJ-KVaRN)
        mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0]*(mask->type == GGML_TYPE_I32 ? 32 : 1) == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= min_kv;
    if (use && override_min_kv && K->ne[1] < tile_min_kv && dst->data != nullptr) {
        static std::atomic_flag logged = ATOMIC_FLAG_INIT;
        if (!logged.test_and_set()) {
            GGML_LOG_INFO("fattn sparse min_kv ENGAGED: GGML_CUDA_FA_SPARSE_MIN_KV=%lld (n_kv=%lld < tile_min_kv=%lld, n_q=%lld, n_kv_max=%d, tile=%dx%d)\n",
                (long long) min_kv_env, (long long) K->ne[1], (long long) tile_min_kv, (long long) Q->ne[1], (int) n_kv_max, ncols1, ncols2);
        }
    }
    return use;
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool preserve_cand = false) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2>(ctx, dst, preserve_cand);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst, preserve_cand);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst, preserve_cand);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst, preserve_cand);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst, preserve_cand);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool preserve_cand = false) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // with kv_rows the kernel iterates over the mask columns
    // kv_rows: src[9] here (upstream uses src[5], taken by SJ-KVaRN)
    const int64_t n_kv = ggml_flash_attn_ext_get_kv_rows(dst) ? ggml_flash_attn_ext_get_kv_rows(dst)->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations. Quantized tensors
    //     (incl. turbo2/3/4) are skipped here: their loaders dequantize into SMEM via the
    //     swizzled/padded tile helpers rather than reading nb[] directly, so the 16-byte-stride
    //     alignment this loop checks for doesn't apply to them.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = (mask ? mask->ne[2] == 1 : ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) &&
        max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            const size_t stride = t == mask && t->type == GGML_TYPE_I64 ?
                sizeof(half)*K->ne[1]*(i > 1 ? mask->ne[1] : 1)*(i > 2 ? mask->ne[2] : 1) : t->nb[i];
            if (stride % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // [HQ4] opt-in prefill tile probe (fattn-prefill-policy.h); unset = the rule below
    if constexpr (DKQ == 256 && DV == 256) {
        const int arm = ggml_cuda_fa_prefill_ncols2_env();
        if (arm != 0) {
            switch (ggml_cuda_fa_prefill_ncols2_pick(arm, cc, DKQ, DV, Q->ne[1], gqa_ratio, Q->ne[3] == 1, use_gqa_opt)) {
                case 1:
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst, preserve_cand);
                    return;
                case 2:
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst, preserve_cand);
                    return;
                case 8:
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst, preserve_cand);
                    return;
                default:
                    break;
            }
        }
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // [G16] sparse GQA 9..16 as (4,16)/(2,16) tiles instead of two (8,8) head groups
    if constexpr (DKQ == 256 && DV == 256) {
        const int g16 = ggml_cuda_fa_sparse_g16();
        if (g16 != 0 && use_gqa_opt && gqa_ratio > 8 && gqa_ratio <= 16 && GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
                Q->ne[1] >= ggml_cuda_fa_sparse_g16_minq() && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, g16, 16)) {
            ggml_cuda_fa_sparse_g16_note("switch_ncols2", g16);
            if (g16 == 4) {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 4, 16>(ctx, dst, preserve_cand);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 2, 16>(ctx, dst, preserve_cand);
            }
            return;
        }
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst, preserve_cand);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst, preserve_cand);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst, preserve_cand);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst, preserve_cand);
            return;
        } else {
            GGML_ABORT("fatal error");
        }
    }

    // On RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask.
    if (amd_wmma_available(cc)) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst, preserve_cand);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst, preserve_cand);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst, preserve_cand);
            return;
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst, preserve_cand);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst, preserve_cand);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst, preserve_cand);
        return;
    }

    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst, preserve_cand);
    } else {
        GGML_ABORT("fatal error");
    }
}

// ---------------------------------------------------------------------------
// turbo4 fused MMA decode dispatch (mirrors the f16 switch helpers, type-parametric).
// Only reached from the gate for turbo4 K==V, D in {128,256}, Q->ne[1] <= 4, turing MMA.
//
// The reachable (ncols1, ncols2) set for Q->ne[1] in {1..4} with GQA-packing is exactly
// {(1,8),(2,8),(4,8),(2,4),(4,4),(4,2),(8,1)} — the 7 compiled instances per D. Each ncols2
// has an explicit dispatcher so ONLY those pairs are instantiated (an unguarded ncols1=8/ncols2
// fallthrough would also instantiate uncompiled cases like (8,4) -> link error).

// SLOWKV: fused routes for the non-default D256 KV pairs on sm86 (GGML_VL_AT_Q5G6 keeps tq5_0/turbo4 alone).
// GGML_SLOWKV picks the pairs:
//   unset, empty or "0" = off (routing and kernels exactly as before); "1" or "all" = all four;
//   tq6_0/tq6_0 is always on since FA66 (see ggml_cuda_fattn_slowkv_pair);
//   otherwise a comma list of q8 (q8_0/q8_0), turbo4 (turbo4_0/turbo4_0), tq6 (tq6_0/tq6_0), q5_1 (q8_0 K / q5_1 V).
// Routes per pair:
//   - width 5, GQA 6 (compact_applies): the compact tile, 5 queries x 6 heads in the 32-column (4,8) tile (see
//     fattn-query-layout.cuh). q8_0/q8_0 swaps its (8,8) width-5 tile for it.
//   - turbo4/turbo4 and tq6_0/tq6_0 widths 5-8 that do not take the compact tile (wide_applies): the fused (8,8) tile.
//     Without the switch these pairs are fused only up to width 4 and fall to the generic f16 MMA route above it,
//     which converts the whole K and V cache to f16 per call.
//   - q8_0/q5_1 widths 1-8 (q5_1_applies): the fused tiles with the q5_1 V loader (flash_attn_ext_q5_1_load_tile)
//     instead of the generic route (full-cache f16 conversion at every width).
// The switch is read once per process.
enum : int {
    GGML_CUDA_SLOWKV_Q8_Q8   = 1,
    GGML_CUDA_SLOWKV_T4_T4   = 2,
    GGML_CUDA_SLOWKV_TQ6_TQ6 = 4,
    GGML_CUDA_SLOWKV_Q8_Q51  = 8,
};

static int ggml_cuda_fattn_slowkv_pairs() {
    static const int pairs = [] {
        const char * e = getenv("GGML_SLOWKV");
        if (e == nullptr || e[0] == '\0' || strcmp(e, "0") == 0) {
            return 0;
        }
        if (strcmp(e, "1") == 0 || strcmp(e, "all") == 0) {
            return GGML_CUDA_SLOWKV_Q8_Q8 | GGML_CUDA_SLOWKV_T4_T4 | GGML_CUDA_SLOWKV_TQ6_TQ6 | GGML_CUDA_SLOWKV_Q8_Q51;
        }
        int m = 0;
        const char * p = e;
        while (*p) {
            const char * end = strchr(p, ',');
            const size_t n = end ? size_t(end - p) : strlen(p);
            if (n == 2 && strncmp(p, "q8", 2) == 0) {
                m |= GGML_CUDA_SLOWKV_Q8_Q8;
            } else if (n == 6 && strncmp(p, "turbo4", 6) == 0) {
                m |= GGML_CUDA_SLOWKV_T4_T4;
            } else if (n == 3 && strncmp(p, "tq6", 3) == 0) {
                m |= GGML_CUDA_SLOWKV_TQ6_TQ6;
            } else if (n == 4 && strncmp(p, "q5_1", 4) == 0) {
                m |= GGML_CUDA_SLOWKV_Q8_Q51;
            } else if (n > 0) {
                GGML_LOG_WARN("GGML_SLOWKV: ignoring unknown pair \"%.*s\" (known: q8, turbo4, tq6, q5_1, 1, all)\n", (int) n, p);
            }
            p += n;
            if (*p == ',') {
                ++p;
            }
        }
        return m;
    }();
    return pairs;
}

static bool ggml_cuda_fattn_slowkv_pair(const ggml_type type_K, const ggml_type type_V) {
    // FA66: matched tq6_0/tq6_0 (the MTP drafter cache under a SJ-KVaRN 4/4 trunk) takes the fused SLOWKV tiles at widths
    // 5-8 by default, independent of GGML_SLOWKV (the "tq6" entry is kept and is now a no-op).
    if (type_K == GGML_TYPE_TQ6_0 && type_V == GGML_TYPE_TQ6_0) {
        return true;
    }
    const int pairs = ggml_cuda_fattn_slowkv_pairs();
    if (pairs == 0) {
        return false;
    }
    if (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q5_1) {
        return (pairs & GGML_CUDA_SLOWKV_Q8_Q51) != 0;
    }
    if (type_K != type_V) {
        return false;
    }
    switch (type_K) {
        case GGML_TYPE_Q8_0:     return (pairs & GGML_CUDA_SLOWKV_Q8_Q8)   != 0;
        case GGML_TYPE_TURBO4_0: return (pairs & GGML_CUDA_SLOWKV_T4_T4)   != 0;
        case GGML_TYPE_TQ6_0:    return (pairs & GGML_CUDA_SLOWKV_TQ6_TQ6) != 0;
        default:                 return false;
    }
}

// Common SLOWKV preconditions: an enabled pair on a cc 8.6 CUDA device with D256 for Q/K/V.
static bool ggml_cuda_fattn_slowkv_base(const ggml_tensor * dst, const int device) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (!ggml_cuda_fattn_slowkv_pair(K->type, V->type)) {
        return false;
    }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    const int cc = ggml_cuda_info().devices[device].cc;
    return (cc == 800 || cc == 860) && Q->ne[0] == 256 && K->ne[0] == 256 && V->ne[0] == 256;
#endif
}

// The ncols2 switch's use_gqa_opt test (mask present, no ALiBi, KV a multiple of FATTN_KQ_STRIDE, 16-byte strides on
// the non-quantized tensors). With GQA > 4 it sends a call to the ncols1 == 8 dispatch.
static bool ggml_cuda_fattn_slowkv_gqa_opt(const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];
    if (mask == nullptr && kv_rows == nullptr) {
        return false;
    }
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f || n_kv % FATTN_KQ_STRIDE != 0) {
        return false;
    }
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }
    return true;
}

// True when a SLOWKV pair's call takes the compact tile. The fused gate uses it to admit width 5 for turbo4/turbo4 and
// tq6_0/tq6_0, and the ncols1 == 8 dispatch below uses it to pick the tile, so the two cannot disagree. It repeats the
// ncols2 switch's use_gqa_opt test so an admitted call always reaches the ncols1 == 8 dispatch (GQA 6 > 4).
static bool ggml_cuda_fattn_slowkv_compact_applies(const ggml_tensor * dst, const int device) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr || !ggml_cuda_fattn_slowkv_base(dst, device)) {
        return false;
    }
    if (Q->ne[1] != 5 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || Q->ne[2] != 6*K->ne[2]) {
        return false;
    }
    if (mask == nullptr || mask->ne[1] < 5 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    return ggml_cuda_fattn_slowkv_gqa_opt(dst);
}

// True when a turbo4/turbo4 or tq6_0/tq6_0 call of width 5-8 takes the fused (8,8) tile: the switch is on for the pair,
// the call reaches the ncols1 == 8 dispatch (use_gqa_opt, GQA > 4) and the compact tile does not apply. The fused gate
// admits widths 5-8 for these pairs on this predicate only, and the dispatch picks (8,8) for every admitted width > 4
// that is not compact, so gate and tile cannot disagree.
static bool ggml_cuda_fattn_slowkv_wide_applies(const ggml_tensor * dst, const int device) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (K->type != V->type || (K->type != GGML_TYPE_TURBO4_0 && K->type != GGML_TYPE_TQ6_0)) {
        return false;
    }
    if (Q->ne[1] < 5 || Q->ne[1] > 8 || !ggml_cuda_fattn_slowkv_base(dst, device)) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] <= 4 || !ggml_cuda_fattn_slowkv_gqa_opt(dst)) {
        return false;
    }
    return !ggml_cuda_fattn_slowkv_compact_applies(dst, device);
}

// True when a q8_0 K / q5_1 V call of width 1-8 takes the fused tiles (q5_1 V loader). The tile follows the usual
// GQA-packed dispatch: (2,8)/(4,8) up to width 4, compact at width 5 when compact_applies, (8,8) above.
static bool ggml_cuda_fattn_slowkv_q5_1_applies(const ggml_tensor * dst, const int device) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    return K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q5_1 && Q->ne[1] >= 1 && Q->ne[1] <= 8 &&
        ggml_cuda_fattn_slowkv_base(dst, device);
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_8(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    // Pack five queries and six heads into the 32-column tile.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if constexpr (DKQ == 256 && DV == 256 && ((type_K == type_V &&
                  (type_K == GGML_TYPE_Q8_0 || type_K == GGML_TYPE_TURBO4_0 || type_K == GGML_TYPE_TQ6_0)) ||
                  (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q5_1))) {
        if (ggml_cuda_fattn_slowkv_compact_applies(dst, ctx.device)) {
            ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 8, type_K, type_V, true>(ctx, dst);
            return;
        }
    }
    // SLOWKV widths 5-8 of turbo4/turbo4 and tq6_0/tq6_0: the fused gate admits them only when wide_applies holds
    if constexpr (DKQ == 256 && DV == 256 && type_K == type_V && (type_K == GGML_TYPE_TURBO4_0 || type_K == GGML_TYPE_TQ6_0)) {
        if (Q->ne[1] > 4) {
            ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 8, 8, type_K, type_V>(ctx, dst);
            return;
        }
    }
    if constexpr (DKQ == 256 && DV == 256 && type_K == GGML_TYPE_TQ5_0 && type_V == GGML_TYPE_TURBO4_0) {
        static const bool compact = [] {
            const char * e = getenv("GGML_VL_AT_Q5G6");
            if (e == nullptr) {
                e = getenv("GGML_CUDA_FATTN_Q5G6_COMPACT");
            }
            // default ON since the M1 gate (2026-10-07, +2.33% G at 100K); =0 restores the generic tile
            return e == nullptr || strcmp(e, "0") != 0;
        }();
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * mask = dst->src[3];
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (compact && ggml_flash_attn_ext_get_kv_rows(dst) == nullptr && (cc == 800 || cc == 860) &&
                Q->ne[1] == 5 && Q->ne[3] == 1 && Q->ne[2] == 6*K->ne[2] &&
                K->ne[3] == 1 && dst->src[2]->ne[3] == 1 &&
                mask != nullptr && mask->ne[1] >= 5 && mask->ne[2] == 1 && mask->ne[3] == 1) {
            ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 8, type_K, type_V, true>(ctx, dst);
            return;
        }
    }
#endif
    // Other widths, types, and layouts keep the existing tile dispatch.
    // GGML_Q8_TURBO3_MMA_NCOLS1_MIN pads single queries into the (2,8) instance. Default 2 since P5b:
    // the (1,8) instance runs 84 blocks at 4% occupancy (883 us at 100K under ncu) while the padded
    // (2,8) route runs 252 blocks (390 vs 700 us/launch in test-backend-ops perf). Set =1 to disable.
    static const int ncols1_min = [] { const char * e = getenv("GGML_Q8_TURBO3_MMA_NCOLS1_MIN"); const int v = e ? atoi(e) : 2; return (v == 1 || v == 2 || v == 4) ? v : 2; }();
    if (Q->ne[1] <= 1 && ncols1_min == 1) { ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 1, 8, type_K, type_V>(ctx, dst); return; }
    if (Q->ne[1] <= 2 && ncols1_min <= 2) { ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 2, 8, type_K, type_V>(ctx, dst); return; }
    if constexpr (DKQ == 256 && DV == 256 && ((type_K == GGML_TYPE_Q8_0 && (type_V == GGML_TYPE_TURBO3_0 || type_V == GGML_TYPE_Q8_0)) ||
                                             (type_K == GGML_TYPE_TQ6_0 && type_V == GGML_TYPE_TURBO3_0) ||
                                             (type_K == GGML_TYPE_TQ5_0 && type_V == GGML_TYPE_TURBO3_0) ||
                                             ((type_K == GGML_TYPE_TQ5_0 || type_K == GGML_TYPE_TQ6_0 || type_K == GGML_TYPE_Q8_0) && type_V == GGML_TYPE_TURBO4_0) ||
                                             ((type_K == GGML_TYPE_TQ6_0 || type_K == GGML_TYPE_TQ5_0) && type_V == GGML_TYPE_TQ5_0) ||
                                             (type_K == GGML_TYPE_Q8_0 && type_V == GGML_TYPE_Q5_1))) {
        if (Q->ne[1] > 4) {
            ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 8, 8, type_K, type_V>(ctx, dst);
            return;
        }
    }
    ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 8, type_K, type_V>(ctx, dst); // Q->ne[1] in {3,4}
}
template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0]; // ncols2 == 4: (2,4),(4,4)
    if (Q->ne[1] <= 2) { ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 2, 4, type_K, type_V>(ctx, dst); return; }
    ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 4, type_K, type_V>(ctx, dst); // Q->ne[1] in {3,4}
}

static bool ggml_cuda_flash_attn_ext_mma_turbo_use_gqa(const ggml_tensor * dst) {
    const ggml_tensor * KQV     = dst;
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Mirror the f16 use_gqa_opt computation. Quantized tensors are skipped in the nb%16 loop.
    bool use_gqa_opt = (mask ? mask->ne[2] == 1 : kv_rows != nullptr) && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    return use_gqa_opt;
}

template <int DKQ, int DV, ggml_type type_K, ggml_type type_V>
static void ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const bool use_gqa_opt = ggml_cuda_flash_attn_ext_mma_turbo_use_gqa(dst);

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    if (use_gqa_opt && gqa_ratio > 4) {                                  // ncols2 = 8
        ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_8<DKQ, DV, type_K, type_V>(ctx, dst);
        return;
    }
    if (use_gqa_opt && gqa_ratio > 2) {                                  // ncols2 = 4
        ggml_cuda_flash_attn_ext_mma_turbo_dispatch_ncols1_4<DKQ, DV, type_K, type_V>(ctx, dst);
        return;
    }
    if (use_gqa_opt && gqa_ratio > 1) {                                  // ncols2 = 2 -> (4,2)
        ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 4, 2, type_K, type_V>(ctx, dst);
        return;
    }
    ggml_cuda_flash_attn_ext_mma_turbo_case<DKQ, DV, 8, 1, type_K, type_V>(ctx, dst); // ncols2 = 1 -> (8,1)
}

// Env latch for the fused turbo MMA decode path. DEFAULT ON.
//
// The MMA path is correctness-validated (coherent output, KLD == VEC baseline 0.008396)
// and faster than VEC at every depth (beats rival "buun"), BUT it is NOT bit/token-identical
// to the VEC reference: MMA and VEC accumulate the P·V (VKQ) reduction in f16 with different
// reduction trees (tensor-core fragment order vs per-thread VEC order), so a near-tie greedy
// token can flip (~1 in ~25 tokens on a hard tie). This is the same irreducible f16-order
// difference that exists between the base f16-MMA and f16-VEC kernels — not a regression — but
// it fails strict token-identity. GGML_TURBO_MMA_FUSED=0 is the VEC kill-switch for anyone who
// needs that identity guarantee back.
// [GEMKV2] D=512 q8_0/q8_0 flash attention (Gemma 4 global layers) reads the quantized KV in place (fused MMA tile
// loader) instead of converting the whole K and V to f16 on every decode/verify call. Same f16 values, rounding-only tile
// order. DEFAULT ON for Ampere (cc 8.0-8.7); newer arches only with an explicit GGML_CUDA_FA_Q8_D512=1 (untested there).
// GGML_CUDA_FA_Q8_D512=0/off/false/no = kill switch. q4_0 KV is not covered (still converts). The opt-in packed I32 mask
// (LLAMA_KQ_MASK_PACKED=1) reaches this route through the shared kernel's packed-mask read; not separately tested at D=512.
// Returns: 0 = off, 1 = default (Ampere only), 2 = explicitly enabled (any arch with Ampere MMA).
static int ggml_cuda_fattn_q8_d512() {
    static const int on = [] {
        const char * e = getenv("GGML_CUDA_FA_Q8_D512");
        if (e == nullptr || *e == '\0') {
            return 1;
        }
        // portable case-insensitive match (no strcasecmp on MSVC), surrounding whitespace ignored
        const char * b = e;
        while (isspace((unsigned char) *b)) {
            ++b;
        }
        size_t n = strlen(b);
        while (n > 0 && isspace((unsigned char) b[n - 1])) {
            --n;
        }
        auto is = [b, n](const char * w) {
            size_t i = 0;
            for (; i < n && w[i] != '\0'; ++i) {
                if (tolower((unsigned char) b[i]) != w[i]) {
                    return false;
                }
            }
            return i == n && w[i] == '\0';
        };
        const bool off = is("0") || is("off") || is("false") || is("no");
        GGML_LOG_WARN("GGML_CUDA_FA_Q8_D512=%s: D=512 q8_0 KV fused MMA route %s\n", e, off ? "disabled (kill switch)" : "enabled");
        return off ? 0 : 2;
    }();
    return on;
}
// engage proof: WARN (INFO never reaches a default server log)
static void ggml_cuda_fattn_q8_d512_log(const int64_t n_q, const int64_t n_kv) {
    // default: one line per process; explicit env: once per (query rows 1..4, n_kv below / at or above 32K) so rows >= 2
    // at 32K+ prove the main model's verify ran fused
    static bool logged[5][2] = {};
    static bool logged_once = false;
    if (ggml_cuda_fattn_q8_d512() < 2) {
        if (!logged_once) {
            logged_once = true;
            GGML_LOG_WARN("flash_attn_ext: Q8_D512 ENGAGED (default): D=512 q8_0/q8_0 fused MMA, n_q %d, n_kv %d\n", (int) n_q, (int) n_kv);
        }
        return;
    }
    const int r = n_q < 1 ? 0 : (n_q > 4 ? 4 : (int) n_q);
    const int i = n_kv >= 32768 ? 1 : 0;
    if (!logged[r][i]) {
        logged[r][i] = true;
        GGML_LOG_WARN("flash_attn_ext: Q8_D512 ENGAGED: D=512 q8_0/q8_0 fused MMA, n_q %d, n_kv %d\n", (int) n_q, (int) n_kv);
    }
}

static bool ggml_cuda_turbo_mma_fused() {
    static const bool v = []{
        const char * s = getenv("GGML_TURBO_MMA_FUSED");
        return !(s && s[0] == '0');  // default ON (faster GQA-packed MMA, quality-neutral); GGML_TURBO_MMA_FUSED=0 = VEC kill-switch
    }();
    return v;
}

// Fused Q8_0-K / TURBO3-V MMA path. Default ON since P5b (2026-09-09): D7/D7b census and the
// P5a temp-1.0 ABBA showed it beats the vector and generic-MMA routes at every verify width
// 1..5 for D=256. Set GGML_Q8_TURBO3_MMA_FUSED=0 to fall back to the pre-P5b routing.
static bool ggml_cuda_q8_turbo3_mma_fused() {
    static const bool value = [] {
        const char * env = getenv("GGML_Q8_TURBO3_MMA_FUSED");
        return env == nullptr || env[0] != '0';
    }();
    return value;
}

// smallest query width routed to the q8_0/turbo3 MMA path. Default 1 since P5b: width-1
// fused MMA is 797 us vs 1418 us for the vector kernel at 100K (D7b), width-2 434 us vs the
// generic MMA + f16 temporaries. GGML_Q8_TURBO3_MMA_MIN_Q=3 restores the pre-P5b routing.
static int ggml_cuda_q8_turbo3_mma_min_q() {
    static const int value = [] {
        const char * env = getenv("GGML_Q8_TURBO3_MMA_MIN_Q");
        const int v = env ? atoi(env) : 1;
        return (v >= 1 && v <= 5) ? v : 1;
    }();
    return value;
}

// largest query width routed to the fused q8_0-K MMA paths. Default 8: the (8,8) instance is a full eight-row
// tile, so widths 6..8 (MTP depth 5..7, n-gram drafts up to 7, DFlash block_size 8 verify) use it instead of
// falling to the generic mma_f16 dequant path (kv=100352 width 8: 1434 -> 429 us per layer, widths 1..5 unchanged,
// test-backend-ops 1158/1158). GGML_Q8_TURBO3_MMA_MAX_Q=5 restores the previous routing (valid 5..8).
static int ggml_cuda_q8_turbo3_mma_max_q() {
    static const int value = [] {
        const char * env = getenv("GGML_Q8_TURBO3_MMA_MAX_Q");
        const int v = env ? atoi(env) : 8;
        return (v >= 5 && v <= 8) ? v : 8;
    }();
    return value;
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst, bool preserve_cand = false) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst, preserve_cand);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst, preserve_cand);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst, preserve_cand);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst, preserve_cand);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            if (ggml_cuda_fattn_f16_gqa16_try(ctx, dst, preserve_cand)) {
                break;
            }
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst, preserve_cand);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16>(ctx, dst, preserve_cand);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8>(ctx, dst, preserve_cand);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst, preserve_cand);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32>(ctx, dst, preserve_cand);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst, preserve_cand);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_DGX_SPARK) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst, preserve_cand);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst, preserve_cand);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst, preserve_cand);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst, preserve_cand);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst, preserve_cand);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst, preserve_cand);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst, preserve_cand);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst, preserve_cand);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst, preserve_cand);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst, preserve_cand);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst, preserve_cand);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst, preserve_cand);
            }
        } break;
        case 640: {
            // Padded turbo KV cache for GLM-4.7 Flash (K head_dim=576 zero-padded to 640).
            // D=640 shared memory (Q storage = ncols*(DKQ/2+4)*4) exceeds hardware limit at ncols1>=4.
            // Cap at ncols1=2 (ncols=32): Q=32*324*4=41KB + KV≈37KB = ~78KB total.
            GGML_ASSERT(V->ne[0] == 512);
            if (Q->ne[1] <= 1) {
                ggml_cuda_flash_attn_ext_mma_f16_case<640, 512, 1, 16>(ctx, dst, preserve_cand);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<640, 512, 2, 16>(ctx, dst, preserve_cand);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    // TurboQuant KV cache types (fork-only, always compiled - see ggml_cuda_fattn_vec_instances)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0,     TURBO3_0)
    FATTN_VEC_CASES_ALL_D(F16,      TURBO3_0)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, F16)

    FATTN_VEC_CASES_ALL_D(TURBO2_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0,     TURBO2_0)
    FATTN_VEC_CASES_ALL_D(F16,      TURBO2_0)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, F16)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, TURBO3_0)

    FATTN_VEC_CASES_ALL_D(TURBO4_0, TURBO4_0)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0,     TURBO4_0)
    FATTN_VEC_CASES_ALL_D(F16,      TURBO4_0)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, F16)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, TURBO3_0)
    FATTN_VEC_CASES_ALL_D(TURBO3_0, TURBO4_0)
    FATTN_VEC_CASES_ALL_D(TURBO4_0, TURBO2_0)
    FATTN_VEC_CASES_ALL_D(TURBO2_0, TURBO4_0)

    // tq6 blocks hold 128 values: head dim 64 has no instance (see the cmake FA_TQ6_COMBINATIONS list)
    FATTN_VEC_CASE(128, TQ6_0,    TQ6_0)
    FATTN_VEC_CASE(256, TQ6_0,    TQ6_0)
    FATTN_VEC_CASE(128, TQ6_0,    TURBO3_0)
    FATTN_VEC_CASE(256, TQ6_0,    TURBO3_0)
    FATTN_VEC_CASE(128, TQ6_0,    Q8_0)
    FATTN_VEC_CASE(256, TQ6_0,    Q8_0)
    FATTN_VEC_CASE(128, Q8_0,     TQ6_0)
    FATTN_VEC_CASE(256, Q8_0,     TQ6_0)
    FATTN_VEC_CASE(128, TQ6_0,    F16)
    FATTN_VEC_CASE(256, TQ6_0,    F16)
    FATTN_VEC_CASE(128, F16,      TQ6_0)
    FATTN_VEC_CASE(256, F16,      TQ6_0)

    // tq5 shares the tq6 geometry (128 values per block)
    FATTN_VEC_CASE(128, TQ5_0,    TQ5_0)
    FATTN_VEC_CASE(256, TQ5_0,    TQ5_0)
    FATTN_VEC_CASE(128, TQ5_0,    TURBO3_0)
    FATTN_VEC_CASE(256, TQ5_0,    TURBO3_0)
    FATTN_VEC_CASE(128, TQ5_0,    Q8_0)
    FATTN_VEC_CASE(256, TQ5_0,    Q8_0)
    FATTN_VEC_CASE(128, Q8_0,     TQ5_0)
    FATTN_VEC_CASE(256, Q8_0,     TQ5_0)
    FATTN_VEC_CASE(128, TQ5_0,    F16)
    FATTN_VEC_CASE(256, TQ5_0,    F16)
    FATTN_VEC_CASE(128, F16,      TQ5_0)
    FATTN_VEC_CASE(256, F16,      TQ5_0)

    return nullptr;
}

#define FATTN_VEC_CASE_D512(type_K, type_V)                                                                          \
    {                                                                                                                \
        const bool type_K_okay = K->type == (type_K) || (K->type == GGML_TYPE_F32 && (type_K) == GGML_TYPE_F16);   \
        const bool type_V_okay = V->type == (type_V) || (V->type == GGML_TYPE_F32 && (type_V) == GGML_TYPE_F16);   \
        if (Q->ne[0] == 512 && type_K_okay && type_V_okay) {                                                        \
            ggml_cuda_flash_attn_ext_vec_case_d512<type_K, type_V>(ctx, dst);                                       \
            return;                                                                                                  \
        }                                                                                                            \
    }                                                                                                                \

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const bool has_kv_rows = ggml_flash_attn_ext_get_kv_rows(dst) != nullptr;

#ifdef GGML_USE_HIP
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_F16)
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0)
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_BF16)
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_TURBO3_0)
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_TURBO2_0)
    FATTN_VEC_CASE_D512(GGML_TYPE_Q8_0, GGML_TYPE_TURBO4_0)
#endif

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        if (has_kv_rows && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32) {
            GGML_ABORT("flash_attn_ext: kv_rows (src[9]) vec route requires a compiled K/V vector instance");
        }
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
            // turbo KV types; head-dim geometry is validated separately in
            // ggml_cuda_get_best_fattn_kernel (multiples of 64 only)
            return true;
        case GGML_TYPE_TQ6_0:
        case GGML_TYPE_TQ5_0:
            // tq6/tq5 KV types; head dim must be a multiple of 128 (block size), checked below
            return true;
        default:
            return false;
    }
}

// Latent attention: V is the first part of each K row, in the same memory. The MMA kernel for K of 576 reads only K.
static bool ggml_cuda_fattn_v_is_start_of_k(const ggml_tensor * K, const ggml_tensor * V) {
    const ggml_tensor * root_k = K->view_src ? K->view_src : K;
    const ggml_tensor * root_v = V->view_src ? V->view_src : V;
    const size_t        offs_k = K->view_src ? K->view_offs : 0;
    const size_t        offs_v = V->view_src ? V->view_offs : 0;
    if (root_k != root_v || offs_k != offs_v || K->type != V->type) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (K->nb[i] != V->nb[i]) {
            return false;
        }
    }
    return true;
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst); // kv_rows: src[9] here (upstream uses src[5], taken by SJ-KVaRN)

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    bool gqa_opt_applies = gqa_ratio >= 2 && (mask ? mask->ne[2] == 1 : kv_rows != nullptr) &&
        max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 640:
#ifdef GGML_USE_HIP
            // The D=640 tile kernel exceeds HIP's local memory limit and is not compiled:
            // at ncols=32 the fp16 path needs 67584 B against a 65536 B limit. D=576 needs
            // 63488 B at the same config and is compiled, so it is handled above.
            return BEST_FATTN_KERNEL_NONE;
#endif
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    // turbo VEC/MMA kernels are instantiated for head dims that are multiples of 64
    {
        auto is_turbo = [](ggml_type t) {
            return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0;
        };
        if ((is_turbo(K->type) && K->ne[0] % 64 != 0) ||
            (is_turbo(V->type) && V->ne[0] % 64 != 0)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // tq6 packs 128 values per block and is only instantiated for head dims 128 and 256
        if (((K->type == GGML_TYPE_TQ6_0 || K->type == GGML_TYPE_TQ5_0) && K->ne[0] % 128 != 0) ||
            ((V->type == GGML_TYPE_TQ6_0 || V->type == GGML_TYPE_TQ5_0) && V->ne[0] % 128 != 0)) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    if (mask && mask->ne[2] != 1) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    if (kv_rows) {
        if (!ggml_cuda_fattn_kv_rows_route_ok(dst)) {
            return BEST_FATTN_KERNEL_NONE;
        }
        const bool can_vec = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 &&
            n_kv % FATTN_KQ_STRIDE == 0 && Q->ne[1] <= 2 &&
            (mask == nullptr || (mask->type == GGML_TYPE_F16 && mask->nb[1] == (size_t) n_kv * sizeof(half))) &&
            ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) != nullptr;
        const bool prefer_vec = can_vec && (!turing_mma_available(cc) || Q->ne[0] == 40 || Q->ne[0] == 72 ||
            !gqa_opt_applies || (Q->ne[0] == 256 && K->type == GGML_TYPE_TURBO2_0 && V->type == GGML_TYPE_TURBO2_0) ||
            (cc >= GGML_CUDA_CC_ADA_LOVELACE && (ggml_is_quantized(K->type) || ggml_is_quantized(V->type))) ||
            (!ggml_cuda_turbo_mma_fused() && (ggml_is_quantized(K->type) || ggml_is_quantized(V->type))));
        if (prefer_vec) {
            return BEST_FATTN_KERNEL_VEC;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        const bool mma_rows_ok = GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc) &&
            Q->ne[0] == V->ne[0] &&
            (Q->ne[0] == 64 || Q->ne[0] == 80 || Q->ne[0] == 96 || Q->ne[0] == 112 ||
             Q->ne[0] == 128 || Q->ne[0] == 256 || Q->ne[0] == 512) &&
            (logit_softcap == 0.0f || Q->ne[0] == 128 || Q->ne[0] == 256 || Q->ne[0] == 512);
        return mma_rows_ok ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // The MMA kernel for K of 576 takes V out of K; the tile kernel reads V by itself, but only for 4n query heads per KV head.
    if (K->ne[0] == 576 && !ggml_cuda_fattn_v_is_start_of_k(K, V)) {
        return gqa_ratio % 4 == 0 ? BEST_FATTN_KERNEL_TILE : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
#ifdef GGML_USE_HIP
    // D=512 VEC is decode-only (ncols=1) with K=q8_0; turbo K types are register-unsafe at D=512.
    const bool d512_v_supported = V->type == GGML_TYPE_F16 || V->type == GGML_TYPE_Q8_0 ||
        V->type == GGML_TYPE_BF16 || V->type == GGML_TYPE_TURBO2_0 ||
        V->type == GGML_TYPE_TURBO3_0 || V->type == GGML_TYPE_TURBO4_0;
    const bool d512_vec_safe = Q->ne[0] == 512 && Q->ne[1] == 1 &&
        K->type == GGML_TYPE_Q8_0 && d512_v_supported;
    const bool can_use_vector_kernel = (Q->ne[0] <= 256 || d512_vec_safe)
                                    && Q->ne[0] % 64 == 0
                                    && Q->ne[0] != 192
                                    && K->ne[1] % FATTN_KQ_STRIDE == 0;
#else
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && K->ne[1] % FATTN_KQ_STRIDE == 0;
#endif

#ifdef GGML_USE_HIP
    // Prefer inline-dequant VEC for small quantized-KV batches. D=512 is limited
    // to the decode-only q8_0 K instances above; larger batches use TILE/MMA.
    if ((ggml_is_quantized(K->type) || ggml_is_quantized(V->type)) && can_use_vector_kernel && Q->ne[1] <= 8) {
        return BEST_FATTN_KERNEL_VEC;
    }
#endif // GGML_USE_HIP

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                    ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                    ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 640 || Q->ne[0] == 192) ? 16 : 8);
    int gqa_ratio_eff = 1;
    while (max_bias == 0.0f && (!mask || mask->ne[2] == 1) && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // TQ: RDNA4 fast path for TurboQuant cache types — prefer VEC for quantized K/V at small q-cols
    if (amd_wmma_available(cc) && GGML_CUDA_CC_IS_RDNA4(cc) && gqa_opt_applies && Q->ne[0] <= 128 && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                if (Q->ne[1] == 1) {
                    if (!gqa_opt_applies) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            } else {
                if (Q->ne[1] <= 2) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        }
        int gqa_ratio_eff_rdna4 = 1;
        const int ncols2_max_rdna4 = (Q->ne[0] == 576 || Q->ne[0] == 640) ? 16 : 8;
        while (gqa_ratio % (2*gqa_ratio_eff_rdna4) == 0 && gqa_ratio_eff_rdna4 < ncols2_max_rdna4) {
            gqa_ratio_eff_rdna4 *= 2;
        }
        if (Q->ne[1] * gqa_ratio_eff_rdna4 <= 8) {
            return BEST_FATTN_KERNEL_TILE;
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * gqa_ratio_eff > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * gqa_ratio_eff > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

static bool ggml_cuda_fattn_kv_rows_turbo_ok(const ggml_tensor * dst) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    if (!kv_rows || !ggml_cuda_fattn_kv_rows_route_ok(dst)) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float)) {
        return false;
    }
    if (Q->nb[1] % sizeof(float2) != 0 || Q->nb[2] % sizeof(float2) != 0 ||
            (Q->ne[3] > 1 && Q->nb[3] % sizeof(float2) != 0)) {
        return false;
    }
    if (K->ne[2] <= 0 || K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0 ||
            K->ne[3] != 1 || V->ne[3] != 1) {
        return false;
    }
    if (mask != nullptr && mask->type == GGML_TYPE_I32 && (mask->nb[1] & 3) != 0) {
        return false;
    }
    const int64_t gqa = Q->ne[2] / K->ne[2];
    if (Q->ne[0] == 256 && gqa > 1 && ggml_cuda_flash_attn_ext_mma_turbo_use_gqa(dst)) {
        const size_t k_align = (K->type == GGML_TYPE_TQ6_0 || K->type == GGML_TYPE_TQ5_0) ? 4 : 16;
        if (K->type == GGML_TYPE_Q8_0 || K->type == GGML_TYPE_TQ6_0 || K->type == GGML_TYPE_TQ5_0) {
            if (K->nb[1] % k_align != 0 || K->nb[2] % k_align != 0 ||
                    (K->data != nullptr && ((uintptr_t) K->data) % k_align != 0)) {
                return false;
            }
            const bool check_v = V->type == GGML_TYPE_TURBO3_0 || V->type == GGML_TYPE_Q8_0 ||
                V->type == GGML_TYPE_TURBO4_0 || (GGML_CUDA_FA66_STAGE >= 2 && K->type == GGML_TYPE_TQ6_0 && V->type == GGML_TYPE_TQ6_0);
            if (check_v) {
                const size_t v_align = V->type == GGML_TYPE_Q8_0 ? 16 : 4;
                if (V->nb[1] % v_align != 0 || V->nb[2] % v_align != 0 ||
                        (V->data != nullptr && ((uintptr_t) V->data) % v_align != 0)) {
                    return false;
                }
            }
        }
    }
    return true;
}

// The fused packed-KV routes (q8_0 K over turbo3 / q8_0 V, and the turbo / tq gate) run before the generic selector
// and read K/V in place: launch_fattn gets need_f16_K = need_f16_V = false. This one function decides the route for
// execution (ctx != nullptr: launch) and for ggml_cuda_flash_attn_ext_get_alloc_size (ctx == nullptr: only report),
// so the scratch reserved behind dst follows the kernel that runs (#64). Returns true when a fused route applies.
static bool ggml_cuda_flash_attn_ext_fused(ggml_backend_cuda_context * ctx, ggml_tensor * dst, const int device) {
#define FATTN_FUSED_LAUNCH(DKQ_, DV_, TK_, TV_) \
    do { if (ctx != nullptr) { ggml_cuda_flash_attn_ext_mma_turbo_switch_ncols2<DKQ_, DV_, TK_, TV_>(*ctx, dst); } return true; } while (0)

    // SJ-KVaRN region attention: its q8_0 / tq6_0 staging rows would otherwise match the q8/q8 and turbo gates below
    if (dst->src[6] != nullptr) {
        return false;
    }
    const ggml_tensor * kv_rows = ggml_flash_attn_ext_get_kv_rows(dst);
    if (kv_rows != nullptr && !ggml_cuda_fattn_kv_rows_turbo_ok(dst)) {
        return false;
    }

    if (kv_rows == nullptr && ggml_cuda_flash_attn_ext_d128_tq5t4_try(ctx, dst, device)) {
        return true;
    }

    // Qwen3.8 verification fast path: Q8 K and Turbo3 V are decoded directly
    // into the Stream-K MMA tile. This removes full-cache FP16 conversion and
    // shares each compressed tile across the packed MTP query rows.
    {
        const ggml_tensor * Q = dst->src[0];
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * V = dst->src[2];
        const int cc = ggml_cuda_info().devices[device].cc;
        const int64_t q8_min_q = kv_rows ? 1 : ggml_cuda_q8_turbo3_mma_min_q();
        const int64_t q8_max_q = kv_rows ? std::numeric_limits<int64_t>::max() : ggml_cuda_q8_turbo3_mma_max_q();
        if (ggml_cuda_q8_turbo3_mma_fused() && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_TURBO3_0 &&
                Q->ne[0] == 256 && V->ne[0] == 256 && Q->ne[1] >= q8_min_q && Q->ne[1] <= q8_max_q && turing_mma_available(cc)) {
            FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_Q8_0, GGML_TYPE_TURBO3_0);
        }
        // Same fused path for a q8_0 K / q8_0 V cache (e.g. the MTP draft cache): identical staging and
        // K decode, V decoded with the q8_0 tile loader instead of turbo3. Same routing knobs.
        if (ggml_cuda_q8_turbo3_mma_fused() && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 &&
                Q->ne[0] == 256 && V->ne[0] == 256 && Q->ne[1] >= q8_min_q && Q->ne[1] <= q8_max_q && turing_mma_available(cc)) {
            FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
        }
    }

    // [GEMKV2] D=512 q8_0 K / q8_0 V (Gemma 4 global layers) at decode/verify widths 1..4 with GQA > 4: the q8_0 tiles are
    // decoded straight into the MMA tile (same loader as the D=256 q8/q8 route above), so the whole q8_0 KV of the layer is
    // no longer converted to f16 every call. Tiles (1,8), (2,8), (4,8); all take full-row K/V (D=512 q8 override, host + device).
    if (ggml_cuda_fattn_q8_d512() && kv_rows == nullptr) {
        const ggml_tensor * Q    = dst->src[0];
        const ggml_tensor * K    = dst->src[1];
        const ggml_tensor * V    = dst->src[2];
        const ggml_tensor * mask = dst->src[3];
        const int cc = ggml_cuda_info().devices[device].cc;
        bool extra_src = false;
        for (int i = 5; i < GGML_MAX_SRC; ++i) {
            extra_src = extra_src || dst->src[i] != nullptr;
        }
        if (!extra_src && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q8_0 && Q->ne[0] == 512 && K->ne[0] == 512 &&
                V->ne[0] == 512 && Q->ne[1] >= 1 && Q->ne[1] <= 4 && mask != nullptr &&
                ampere_mma_available(cc) && (ggml_cuda_fattn_q8_d512() >= 2 || cc < GGML_CUDA_CC_ADA_LOVELACE) &&
                GGML_CUDA_CC_IS_NVIDIA(cc) && Q->ne[2] % K->ne[2] == 0 && Q->ne[2] / K->ne[2] > 4 &&
                (Q->ne[2] / K->ne[2]) % 8 == 0 && ggml_cuda_flash_attn_ext_mma_turbo_use_gqa(dst)) {
            if (ctx != nullptr) {
                ggml_cuda_fattn_q8_d512_log(Q->ne[1], K->ne[1]);
                if (Q->ne[1] == 1) {
                    ggml_cuda_flash_attn_ext_mma_turbo_case<512, 512, 1, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(*ctx, dst);
                } else if (Q->ne[1] == 2) {
                    ggml_cuda_flash_attn_ext_mma_turbo_case<512, 512, 2, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(*ctx, dst);
                } else {
                    // 3..4 rows in one 32-column tile: the KV is read and decoded once (two (2,8) tiles took 1.66x the time)
                    ggml_cuda_flash_attn_ext_mma_turbo_case<512, 512, 4, 8, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0>(*ctx, dst);
                }
            }
            return true;
        }
    }

    // Fused turbo MMA decode gate (DEFAULT ON, see ggml_cuda_turbo_mma_fused; GGML_TURBO_MMA_FUSED=0 disables).
    // Routes turbo2/3/4 K==V, D in {128,256}, decode (Q->ne[1] <= 4) onto the GQA-packed
    // MMA path (KV read once per head-group instead of per query head). Q is ALREADY
    // graph-rotated (src/llama-graph.cpp) and the FA output is inverse-rotated there, so this
    // path does NO inline FWHT and NO src swap. GGML_TURBO_MMA_FUSED=0 falls straight through
    // to the original VEC dispatch (kill-switch).
    {
        const ggml_tensor * Q = dst->src[0];
        const ggml_tensor * K = dst->src[1];
        const ggml_tensor * V = dst->src[2];
        const int cc = ggml_cuda_info().devices[device].cc;
        const bool turbo_matched = (K->type == V->type &&
            (K->type == GGML_TYPE_TURBO4_0 || K->type == GGML_TYPE_TURBO3_0 || K->type == GGML_TYPE_TURBO2_0 ||
             K->type == GGML_TYPE_TQ6_0 || K->type == GGML_TYPE_TQ5_0)) ||
            // asymmetric tq6/tq5 K over a turbo3 V: the pair they are meant for, K and V decoded by
            // their own tile loaders into the same GQA-packed tile.
            ((K->type == GGML_TYPE_TQ6_0 || K->type == GGML_TYPE_TQ5_0) && V->type == GGML_TYPE_TURBO3_0) ||
            // turbo4 V under a q8_0/tq6_0/tq5_0 K (D=256 only): unstaged turbo4 V tile loader, K loader as above
            ((K->type == GGML_TYPE_TQ6_0 || K->type == GGML_TYPE_TQ5_0 || K->type == GGML_TYPE_Q8_0) && V->type == GGML_TYPE_TURBO4_0 && Q->ne[0] == 256) ||
            // tq6_0 K over a tq5_0 V (D=256 only): both tiles staged, same loaders as the matched tq6/tq5 pairs
            (K->type == GGML_TYPE_TQ6_0 && V->type == GGML_TYPE_TQ5_0 && Q->ne[0] == 256);
        // the tq6_0/tq5_0 K / turbo3_0 V pairs at D=256 have an (8,8) instance, so MTP verify widths 5..8 stay fused.
        // FA55: matched tq5_0/tq5_0 at D=256 takes the compiled (8,8) route when the GQA-packed dispatch picks ncols2 = 8
        // (gqa > 4); other layouts keep their existing fallback.
        const bool tq5_wide = K->type == GGML_TYPE_TQ5_0 && V->type == GGML_TYPE_TQ5_0 && Q->ne[0] == 256 &&
            Q->ne[2] / K->ne[2] > 4 && ggml_cuda_flash_attn_ext_mma_turbo_use_gqa(dst);
        int64_t turbo_max_q = (((K->type == GGML_TYPE_TQ6_0 || K->type == GGML_TYPE_TQ5_0 || K->type == GGML_TYPE_Q8_0) &&
                                      (V->type == GGML_TYPE_TURBO3_0 || V->type == GGML_TYPE_TURBO4_0) && Q->ne[0] == 256) ||
                                     (K->type == GGML_TYPE_TQ6_0 && V->type == GGML_TYPE_TQ5_0 && Q->ne[0] == 256) || tq5_wide) ? 8 : 4;
        if (kv_rows != nullptr) {
            turbo_max_q = std::numeric_limits<int64_t>::max();
        }
        // SLOWKV (GGML_SLOWKV, default off): widths 5-8 of turbo4/turbo4 and tq6_0/tq6_0 take the fused compact (4,8)
        // tile (width 5) or the fused (8,8) tile instead of the generic f16 route; only when the ncols1 == 8 dispatch
        // will pick one of those tiles.
        if (turbo_max_q == 4 && Q->ne[1] > 4 && Q->ne[1] <= 8 &&
                (ggml_cuda_fattn_slowkv_compact_applies(dst, device) || ggml_cuda_fattn_slowkv_wide_applies(dst, device))) {
            turbo_max_q = Q->ne[1];
        }
        // SLOWKV q8_0 K / q5_1 V: fused at widths 1-8 with the q5_1 V tile loader (generic route without the switch)
        if (ggml_cuda_turbo_mma_fused() && turing_mma_available(cc) &&
                ((kv_rows && K->type == GGML_TYPE_Q8_0 && V->type == GGML_TYPE_Q5_1 && Q->ne[0] == 256 && V->ne[0] == 256) ||
                 ggml_cuda_fattn_slowkv_q5_1_applies(dst, device))) {
            FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_Q8_0, GGML_TYPE_Q5_1);
        }
        if (ggml_cuda_turbo_mma_fused() && turbo_matched
                && Q->ne[1] <= turbo_max_q && V->ne[0] == Q->ne[0] && turing_mma_available(cc)) {
            if (K->type == GGML_TYPE_TQ6_0 && V->type == GGML_TYPE_TURBO3_0) {
                if (Q->ne[0] == 128) { FATTN_FUSED_LAUNCH(128, 128, GGML_TYPE_TQ6_0, GGML_TYPE_TURBO3_0); }
                if (Q->ne[0] == 256) { FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TQ6_0, GGML_TYPE_TURBO3_0); }
            }
            if (V->type == GGML_TYPE_TURBO4_0 && Q->ne[0] == 256) {
                if (K->type == GGML_TYPE_TQ5_0) { FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TQ5_0, GGML_TYPE_TURBO4_0); }
                if (K->type == GGML_TYPE_TQ6_0) { FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TQ6_0, GGML_TYPE_TURBO4_0); }
                if (K->type == GGML_TYPE_Q8_0)  { FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_Q8_0,  GGML_TYPE_TURBO4_0); }
            }
            if (K->type == GGML_TYPE_TQ6_0 && V->type == GGML_TYPE_TQ5_0 && Q->ne[0] == 256) {
                FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TQ6_0, GGML_TYPE_TQ5_0);
            }
            if (K->type == GGML_TYPE_TQ5_0 && V->type == GGML_TYPE_TURBO3_0) {
                if (Q->ne[0] == 128) { FATTN_FUSED_LAUNCH(128, 128, GGML_TYPE_TQ5_0, GGML_TYPE_TURBO3_0); }
                if (Q->ne[0] == 256) { FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TQ5_0, GGML_TYPE_TURBO3_0); }
            }
            if (Q->ne[0] == 128) {
                switch (K->type) {
                    case GGML_TYPE_TURBO4_0: FATTN_FUSED_LAUNCH(128, 128, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
                    case GGML_TYPE_TURBO3_0: FATTN_FUSED_LAUNCH(128, 128, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
                    case GGML_TYPE_TURBO2_0: FATTN_FUSED_LAUNCH(128, 128, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
                    case GGML_TYPE_TQ6_0:    FATTN_FUSED_LAUNCH(128, 128, GGML_TYPE_TQ6_0,    GGML_TYPE_TQ6_0);
                    case GGML_TYPE_TQ5_0:    FATTN_FUSED_LAUNCH(128, 128, GGML_TYPE_TQ5_0,    GGML_TYPE_TQ5_0);
                    default: break;
                }
            }
            if (Q->ne[0] == 256) {
                switch (K->type) {
                    case GGML_TYPE_TURBO4_0: FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TURBO4_0, GGML_TYPE_TURBO4_0);
                    case GGML_TYPE_TURBO3_0: FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TURBO3_0, GGML_TYPE_TURBO3_0);
                    case GGML_TYPE_TQ6_0:    FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TQ6_0,    GGML_TYPE_TQ6_0);
                    case GGML_TYPE_TQ5_0:    FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TQ5_0,    GGML_TYPE_TQ5_0);
                    case GGML_TYPE_TURBO2_0: {
                        // Prefer VEC for kv_rows D=256 TURBO2 when VEC natively handles <=2 queries without full-KV fallback.
                        const ggml_tensor * mask = dst->src[3];
                        const bool t2_vec = kv_rows != nullptr && Q->ne[1] <= 2 && kv_rows->ne[0] % FATTN_KQ_STRIDE == 0 &&
                            (mask == nullptr || (mask->type == GGML_TYPE_F16 && mask->nb[1] == (size_t) kv_rows->ne[0] * sizeof(half)));
                        if (kv_rows != nullptr && !t2_vec) {
                            FATTN_FUSED_LAUNCH(256, 256, GGML_TYPE_TURBO2_0, GGML_TYPE_TURBO2_0);
                        }
                    } break;
                    // turbo2 + head_dim 256 (dense KV): intentionally NO fused case (routes to VEC via
                    // default below). At 2-bit KV the fused path's GQA-pack saving is tiny while the
                    // dequant/no-pipeline overhead is unchanged, so it is neutral on high-BW GPUs and
                    // regresses ~1-2.5% on bandwidth-limited ones (tester @everson: Gemma-12B / RTX
                    // 5060 Ti). VEC == baseline there. turbo2 + hd128 keeps fused (a +6.6..+69% depth
                    // win on dense models); turbo3/turbo4 stay fused at both head dims.
                    default: break;
                }
            }
        }
    }


    return false;
#undef FATTN_FUSED_LAUNCH
}

// GGML_CUDA_FATTN_ALLOC_ROUTE=0 restores the generic-selector sizing: f16 K+V copies for TILE/MMA (and VEC without a
// type instance) even when a fused route runs and never touches them. Default 1 (#64).
static bool ggml_cuda_fattn_alloc_route() {
    static const bool v = [] { const char * e = getenv("GGML_CUDA_FATTN_ALLOC_ROUTE"); return !(e && e[0] == '0'); }();
    return v;
}

// ---------------------------------------------------------------------------------------------------------------------
// [#22/#29] Bounded f16 prefill. GGML_CUDA_PREFILL_KV_MIB=<MiB> (1..16384) sets the workspace budget; unset or empty
// = the default budget of 256 MiB; 0 or off = off, and off runs none of the code below (the plan returns before reading
// the tensors), so sizing and launch are exactly the #64 tree's. The default: at 256 MiB prefill measured 1.5% slower
// than unbounded (4.8-5.1% at 1 MiB), decode unchanged, output identical, and ATX IQ4_XS tq5_0/turbo4 at ctx 262,144
// fits under 23,552 MiB (bounded-prefill/STATUS.md, 2026-09-25). Shapes whose full f16 K+V copies fit the budget keep
// the unbounded route, so the default changes nothing below that size (4 KV heads at D 256: n_kv <= 65,536).
//
// The generic MMA route converts the whole quantized K and V cache to f16 before the kernel (launch_fattn,
// fattn-common.cuh), and ggml_cuda_flash_attn_ext_get_alloc_size reserves both copies behind dst in the compute buffer:
// 2 * n_kv * n_head_kv * D * 2 bytes, 1 GiB for 4 KV heads at D 256 and n_kv 262,144, reserved at load for the
// worst-case prefill graph. The bounded plan converts one group of whole KV heads at a time into a workspace of
// heads * (f16 K + f16 V + that group's f32 output) and runs the ordinary f16 MMA kernel per group, then scatters the
// group's output rows into dst. The attention math per head is the f16 MMA kernel's; only the grid (fewer heads per
// launch) differs, which can change the stream-k partition and so the f32 reduction order at some shapes.
//
// #29: the workspace never drops below one complete GQA head group (one KV head's f16 K+V plus the outputs of its gqa
// query heads). When the budget is below that floor at the current n_kv, the floor is used (WARN once, with sizes);
// the full-copy path stays only for shapes the plan excludes. Token-axis stripes are a separate item.
//
// One function, ggml_cuda_fattn_bounded_prefill_plan, decides eligibility and sizes for the allocator
// (ggml_cuda_flash_attn_ext_get_alloc_size), the executor (ggml_cuda_flash_attn_ext) and the CUDA graph compatibility
// check (ggml_cuda_flash_attn_ext_bounded_prefill_applies, called from ggml-cuda.cu), so they cannot disagree.
struct ggml_cuda_fattn_bounded_plan {
    int    heads      = 0;     // KV heads per group; 0 = the plan does not apply
    int    n_head_kv  = 0;
    int    gqa        = 0;     // query heads per KV head
    int    streams    = 1;     // caches of several users (ne[3]): one after the other through the same workspace
    size_t kv_bytes   = 0;     // f16 bytes of one group's K (and, separately, V): heads * n_kv * D * 2
    size_t out_bytes  = 0;     // f32 bytes of one group's output: heads * gqa * n_q * D * 4
    size_t offset     = 0;     // workspace offset behind dst->data: ggml_nbytes(dst) padded to 128
    size_t workspace  = 0;     // 2 * kv_bytes + out_bytes
    size_t reserve    = 0;     // bytes reserved behind dst: max(workspace, budget), see below
    size_t budget     = 0;     // GGML_CUDA_PREFILL_KV_MIB in bytes (256 MiB when unset)
    size_t floor_bytes = 0;     // one KV head's f16 K+V plus its GQA group's output at this n_kv
    size_t full       = 0;     // the full f16 K+V copies the unbounded route reserves, of all streams
    bool   floor_used = false; // budget < floor: one head per group
};

static size_t ggml_cuda_fattn_prefill_budget() {
    static const size_t budget = [] {
        constexpr size_t default_mib = 256;
        const char * s = getenv("GGML_CUDA_PREFILL_KV_MIB");
        if (s == nullptr || *s == '\0') {
            return default_mib << 20;
        }
        if (strcmp(s, "off") == 0) {
            return size_t(0);
        }
        size_t n = 0;
        for (const char * c = s; *c; ++c) {
            if (*c < '0' || *c > '9' || n > 16384) {
                GGML_LOG_WARN("fattn bounded prefill: GGML_CUDA_PREFILL_KV_MIB=\"%s\" is not an integer in 0..16384; "
                              "bounded prefill stays off\n", s);
                return size_t(0);
            }
            n = n*10 + size_t(*c - '0');
        }
        if (n > 16384) {
            GGML_LOG_WARN("fattn bounded prefill: GGML_CUDA_PREFILL_KV_MIB=%zu is above 16384; bounded prefill stays off\n", n);
            return size_t(0);
        }
        return n << 20;
    }();
    return budget;
}

static ggml_cuda_fattn_bounded_plan ggml_cuda_fattn_bounded_prefill_plan(const int device, const ggml_tensor * dst) {
    ggml_cuda_fattn_bounded_plan p;

    const size_t budget = ggml_cuda_fattn_prefill_budget();
    if (budget == 0) {
        return p;
    }
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (Q == nullptr || K == nullptr || V == nullptr) {
        return p;
    }
    // any further source (hybrid / SJ-KVaRN descriptors and the like) is not an ordinary quantized cache: excluded
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return p;
        }
    }

    // Ampere only (the measured target; Ada and newer and every AMD device keep the #64 route)
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
        return p;
    }

    // D 256 only, widths above 8: decode and MTP / n-gram verify widths 1-8 never take the plan (they keep
    // their routes and their CUDA graphs); every wider batch that reaches the f16 MMA kernel does, so that no runtime
    // shape smaller than the reserved worst case falls back to the full copy (see `reserve`)
    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256) {
        return p;
    }
    // several users: a cache each. Without the plan the f16 copies of all of them are reserved at once, 4 GiB for 4 slots of 250K cells
    static const bool several = [] { const char * e = getenv("GGML_CUDA_PREFILL_KV_STREAMS"); return !(e && e[0] == '0') && !ggml_defaults_legacy(); }();
    const int64_t streams = Q->ne[3];
    if (Q->ne[1] <= 8 || Q->ne[1] > 65536 || Q->ne[2] < 1 || Q->ne[2] > 256 || streams < 1 || streams > (several ? 256 : 1)) {
        return p;
    }
    if (K->ne[1] < 1 || K->ne[1] > (int64_t(1) << 24) || K->ne[1] != V->ne[1]) {
        return p;
    }
    // at least two KV heads in all (one head cannot be split), matching K/V head counts, integral GQA
    if (K->ne[2]*streams < 2 || K->ne[2] != V->ne[2] || K->ne[2] > Q->ne[2] || Q->ne[2] % K->ne[2] != 0 ||
            Q->ne[2] / K->ne[2] > 32 || K->ne[3] != streams || V->ne[3] != streams) {
        return p;
    }
    // contiguous f32 output [D, n_head, n_q, streams]: the per-group scatter below writes whole D-rows into it
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != 256 || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] ||
            dst->ne[3] != streams || !ggml_is_contiguous(dst)) {
        return p;
    }
    // shared K/V views (MLA) are excluded: the full path converts that tensor once for both
    if (K == V || V->view_src == K || K->view_src == V ||
            (V->view_src != nullptr && V->view_src == K->view_src && V->view_offs == K->view_offs)) {
        return p;
    }
    // ordinary quantized cache types with a strided f16 converter (ggml_get_to_fp16_nc_cuda), block-contiguous rows
    for (const ggml_tensor * t : {K, V}) {
        switch (t->type) {
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_TURBO2_0:
            case GGML_TYPE_TURBO3_0:
            case GGML_TYPE_TURBO4_0:
            case GGML_TYPE_TQ5_0:
            case GGML_TYPE_TQ6_0:
                break;
            default:
                return p;
        }
        const size_t ts = ggml_type_size(t->type);
        if (t->ne[0] % ggml_blck_size(t->type) != 0 || t->nb[0] != ts || t->nb[1] % ts != 0 || t->nb[2] % ts != 0 ||
                t->nb[3] % ts != 0) {
            return p;
        }
    }
    // ALiBi slopes use the global query head index; renumbered heads would get the wrong slope
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (max_bias != 0.0f) {
        return p;
    }
    // one mask shared by every head (per-head masks excluded)
    if (mask != nullptr && ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_I32) ||
            mask->ne[0]*(mask->type == GGML_TYPE_I32 ? 32 : 1) < K->ne[1] || mask->ne[1] < Q->ne[1] ||
            mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != streams))) {
        return p;
    }
    // sinks: one f32 per query head, contiguous, so a group's sinks are a pointer offset
    if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) || sinks->ne[0] != Q->ne[2] ||
            ggml_nelements(sinks) != Q->ne[2])) {
        return p;
    }

    // the route this op takes without the plan: not a fused packed-KV route, and the generic selector's f16 MMA kernel
    // (the only consumer the per-group launch below calls)
    if (ggml_cuda_flash_attn_ext_fused(nullptr, const_cast<ggml_tensor *>(dst), device)) {
        return p;
    }
    if (ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_MMA_F16) {
        return p;
    }

    const int64_t n_head_kv    = K->ne[2];
    const int64_t gqa          = Q->ne[2] / n_head_kv;
    const size_t  kv_per_head  = size_t(K->ne[1]) * 256 * sizeof(half);
    const size_t  out_per_head = size_t(Q->ne[1]) * size_t(gqa) * 256 * sizeof(float);

    p.budget = budget;
    p.full   = 2 * kv_per_head * size_t(n_head_kv) * size_t(streams);
    p.floor_bytes  = 2 * kv_per_head + out_per_head;
    // the full copies fit the budget, or one group is no smaller than the full copies: unchanged route
    if (p.full <= budget || p.floor_bytes >= p.full) {
        return p;
    }

    size_t heads = budget / p.floor_bytes;
    if (heads == 0) {
        heads        = 1; // #29: never below one complete GQA head group, never back to the full copy
        p.floor_used = true;
    }
    heads = std::min(heads, size_t(n_head_kv));

    p.heads     = int(heads);
    p.n_head_kv = int(n_head_kv);
    p.gqa       = int(gqa);
    p.streams   = int(streams);
    p.kv_bytes  = kv_per_head * heads;
    p.out_bytes = out_per_head * heads;
    p.offset    = GGML_PAD(ggml_nbytes(dst), 128);
    p.workspace = 2 * p.kv_bytes + p.out_bytes;
    // The compute buffer is sized once, from the worst-case graph (n_ubatch queries, full context), and every runtime
    // shape must fit what that shape reserved. Smaller runtime shapes can take more heads per group (a smaller floor) or
    // the full copies (when they fit the budget): both are <= budget. Reserving max(workspace, budget) at every shape
    // therefore keeps every runtime reservation <= the worst-case one; the extra over `workspace` is < one floor.
    // Several users: the worst case splits the rows evenly, but one user alone can bring all of them. Its group has the
    // output of all rows, which counts where one group alone is over the budget (4 users, 2,048 rows, 6 query heads a
    // KV head: 9 MiB).
    p.reserve   = std::max({ p.workspace, budget, 2 * kv_per_head + out_per_head * size_t(streams) });

    if (p.floor_used) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            GGML_LOG_WARN("fattn bounded prefill: GGML_CUDA_PREFILL_KV_MIB=%zu is below the one-group floor at n_kv=%lld "
                          "(f16 K+V of 1 KV head %.1f MiB + output of its %lld query heads at n_q=%lld %.1f MiB = %.1f MiB); "
                          "using the floor: 1 of %lld KV heads per group, workspace %.1f MiB instead of the %.1f MiB "
                          "full f16 copies (logged once)\n",
                          budget >> 20, (long long) K->ne[1], 2 * kv_per_head / 1048576.0, (long long) gqa,
                          (long long) Q->ne[1], out_per_head / 1048576.0, p.floor_bytes / 1048576.0, (long long) n_head_kv,
                          p.workspace / 1048576.0, p.full / 1048576.0);
        }
    }
    return p;
}

static void ggml_cuda_fattn_mask_f16_desc(const ggml_tensor * mask, ggml_tensor & m2); // [#175] below
static bool ggml_cuda_fattn_mask_is_packed(const ggml_tensor * dst);            // [#175] below
static bool ggml_cuda_fattn_sj_kvarn_compact16(const ggml_tensor * dst);       // [DSPINE4 VERIFY16] below

bool ggml_cuda_flash_attn_ext_bounded_prefill_applies(int device, const ggml_tensor * dst) {
    if (ggml_flash_attn_ext_is_inkrel(dst)) {
        return false; // INKATTN only
    }
    if (ggml_flash_attn_ext_is_kqpos(dst)) {
        ggml_tensor tab, node;
        ggml_cuda_fattn_kqpos_node(dst, tab, node);
        return ggml_cuda_flash_attn_ext_bounded_prefill_applies(device, &node);
    }
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        return false; // kv_rows (src[9]): runs on the generic MMA route only
    }
    if (dst->src[3] != nullptr && dst->src[3]->type == GGML_TYPE_I32) {
        // [#175] packed mask: the plan of the f16-expanded node the executor runs
        ggml_tensor m2;
        ggml_cuda_fattn_mask_f16_desc(dst->src[3], m2);
        ggml_tensor d2 = *dst;
        d2.src[3] = &m2;
        return ggml_cuda_fattn_bounded_prefill_plan(device, &d2).heads > 0;
    }
    return ggml_cuda_fattn_bounded_prefill_plan(device, dst).heads > 0;
}

// Scatter one group's contiguous output [D, heads*gqa, n_q] into dst [D, n_head, n_q] at query head `first`.
static __global__ void ggml_cuda_fattn_bounded_prefill_scatter(
        const float * src, float * dst, const int64_t n, const int group_heads,
        const int first, const int all_heads) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    const int64_t row = i / 256;            // (token, head within the group)
    const int64_t tok = row / group_heads;
    const int64_t h   = row % group_heads;
    dst[(tok*all_heads + first + h)*256 + i % 256] = src[i];
}

static void ggml_cuda_flash_attn_ext_bounded_prefill(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_fattn_bounded_plan & p) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    cudaStream_t stream = ctx.stream();

    // No allocation inside CUDA graph capture. ggml_cuda_graph_check_compability (ggml-cuda.cu) marks every cgraph that
    // holds a node this plan applies to as incompatible, so such graphs always run eagerly and this assert holds by
    // construction; it is here so that a future change to the capture rules fails loudly instead of recording a pool
    // allocation into a graph.
    {
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(stream, &capture_status));
        GGML_ASSERT(capture_status == cudaStreamCaptureStatusNone && "bounded prefill must not run inside CUDA graph capture");
    }

    // Workspace: the region ggml_cuda_flash_attn_ext_get_alloc_size reserved behind dst from the same plan, or the pool
    // when dst was not allocated through the buffer type (a view, or no buffer).
    ggml_cuda_pool_alloc<char> ws_pool(ctx.pool());
    char * ws = nullptr;
    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && (uintptr_t) dst->data % 128 == 0 &&
        p.offset + p.workspace <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    if (reserved) {
        ws = (char *) dst->data + p.offset;
    } else {
        ws = ws_pool.alloc(p.workspace);
    }
    half  * K_ws = (half  *)  ws;
    half  * V_ws = (half  *) (ws + p.kv_bytes);
    float * O_ws = (float *) (ws + 2*p.kv_bytes);

    // Groups in ascending KV-head order on one stream: deterministic, and the workspace is reused group after group
    // (stream order serialises each group's conversion after the previous group's kernel and scatter).
    for (int first = 0, user = 0; user < p.streams; first += p.heads, first >= p.n_head_kv ? (first = 0, ++user) : 0) {
        const int heads = std::min(p.heads, p.n_head_kv - first);

        ggml_tensor q = *Q;
        ggml_tensor k = *K;
        ggml_tensor v = *V;
        ggml_tensor out = *dst;
        ggml_tensor sinks;
        ggml_tensor mask;
        q.ne[3] = k.ne[3] = v.ne[3] = out.ne[3] = 1;

        q.ne[2] = int64_t(heads) * p.gqa;
        q.data  = (char *) Q->data + size_t(user) * Q->nb[3] + size_t(first) * p.gqa * Q->nb[2];

        // Converter: ggml_get_to_fp16_nc_cuda (convert.cu:934) -> dequantize_block_cuda (convert.cu:417) -> kernel
        // dequantize_block (convert.cu:10). A head slice of the KV cache view is not contiguous (the cache interleaves
        // heads per token: nb[1] = n_head_kv rows, nb[2] = one row), so this is always the strided converter with
        // block-unit strides (nb / type size), never the contiguous converter on a head slice. The output is canonical
        // contiguous f16 [D, n_kv, heads].
        ggml_tensor * kv_t[2]  = { &k, &v };
        half        * kv_ws[2] = { K_ws, V_ws };
        for (int j = 0; j < 2; ++j) {
            ggml_tensor * t = kv_t[j];
            const size_t ts = ggml_type_size(t->type);
            const to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(t->type);
            GGML_ASSERT(to_fp16 != nullptr);
            to_fp16((const char *) t->data + size_t(user) * t->nb[3] + size_t(first) * t->nb[2], kv_ws[j],
                t->ne[0], t->ne[1], heads, 1, int64_t(t->nb[1] / ts), int64_t(t->nb[2] / ts), int64_t(t->nb[3] / ts), stream);
            CUDA_CHECK(cudaGetLastError());

            t->type  = GGML_TYPE_F16;
            t->ne[2] = heads;
            t->nb[0] = sizeof(half);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                t->nb[d] = t->nb[d - 1] * t->ne[d - 1];
            }
            t->data      = kv_ws[j];
            t->buffer    = nullptr;
            t->view_src  = nullptr;
            t->view_offs = 0;
        }

        out.src[0] = &q;
        out.src[1] = &k;
        out.src[2] = &v;
        if (dst->src[3] != nullptr && dst->src[3]->ne[3] > 1) {
            mask       = *dst->src[3];
            mask.ne[3] = 1;
            mask.data  = (char *) mask.data + size_t(user) * mask.nb[3];
            out.src[3] = &mask;
        }
        out.ne[1]  = q.ne[2];
        out.nb[0]  = sizeof(float);
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            out.nb[d] = out.nb[d - 1] * out.ne[d - 1];
        }
        out.data      = O_ws;
        out.buffer    = nullptr; // launch_fattn: no reserved-region lookup (K/V are f16 already, nothing converts)
        out.view_src  = nullptr;
        out.view_offs = 0;
        if (dst->src[4] != nullptr) {
            sinks       = *dst->src[4];
            sinks.ne[0] = q.ne[2];
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                sinks.nb[d] = sinks.nb[d - 1] * sinks.ne[d - 1];
            }
            sinks.data  = (char *) dst->src[4]->data + size_t(first) * p.gqa * sizeof(float);
            out.src[4]  = &sinks;
        }

        // Consumer: ggml_cuda_flash_attn_ext_mma_f16 (this file) -> ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>
        // -> ggml_cuda_flash_attn_ext_mma_f16_case (fattn-mma-f16.cuh) -> launch_fattn (fattn-common.cuh), the same kernel
        // the unbounded route runs, with the same gqa ratio (so the same ncols2), on `heads` KV heads.
        // That kernel adds up in F16, which loses accuracy from about 30K cells on. GGML_CUDA_AMP_FA_BOUNDED=1: the launch with F32 sums takes the group where it
        // can (amp-fa.cu, from 96 queries on)
        static const bool f32 = [] { const char * e = getenv("GGML_CUDA_AMP_FA_BOUNDED"); return !ggml_defaults_legacy() && e && atoi(e) != 0; }();
        const bool done = f32 && out.ne[2] >= 96 && ggml_cuda_amp_fa_try(ctx, &out);
        if (done) {
            static std::atomic_flag logged = ATOMIC_FLAG_INIT;
            if (!logged.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_WARN("[AMP_FA_BOUNDED] prompt attention over a quantized cache with F32 sums (%d of %d KV heads at a time, %d queries, %d cells); GGML_CUDA_AMP_FA_BOUNDED=0 turns it off\n",
                        heads, p.n_head_kv, (int) out.ne[2], (int) k.ne[1]);
            }
        } else {
            ggml_cuda_flash_attn_ext_mma_f16(ctx, &out, ggml_cuda_fattn_mma_cand_pair(K->type, V->type));
        }

        const int64_t n = ggml_nelements(&out);
        const ggml_cuda_kernel_launch_params launch(dim3((unsigned int) ((n + 255) / 256)), dim3(256), 0, stream);
        ggml_cuda_kernel_launch(ggml_cuda_fattn_bounded_prefill_scatter, launch, (const float *) O_ws, (float *) ((char *) dst->data + size_t(user) * dst->nb[3]),
            n, heads * p.gqa, first * p.gqa, (int) Q->ne[2]);
        CUDA_CHECK(cudaGetLastError());
    }
}

// [I8QK] default-on int8-QK prefill route (GGML_CUDA_FA_I8QK=0 opts out, fattn-i8qk.cu). Takes only ops that would run the f16 MMA
// kernel (generic or bounded prefill route). Quantized caches reuse the f16 K/V reservation behind dst; F16 KV caches
// (GGML_CUDA_FA_I8QK_F16=1) pool transient int8 K tiles in bounded head groups while reading F16 V in place.
static bool ggml_cuda_flash_attn_ext_i8qk_route(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;
    if (!ggml_cuda_fattn_i8qk_applies(cc, dst)) {
        return false;
    }
    if (ggml_cuda_flash_attn_ext_fused(nullptr, dst, device) ||
            ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_MMA_F16) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * lse  = ggml_flash_attn_ext_get_lse(dst);

    const bool k_conv = K->type != GGML_TYPE_F16;
    const bool v_conv = V->type != GGML_TYPE_F16;

    const ggml_cuda_fattn_bounded_plan p = (k_conv && v_conv) ?
        ggml_cuda_fattn_bounded_prefill_plan(device, dst) : ggml_cuda_fattn_bounded_plan();
    ggml_cuda_flash_attn_ext_f16_extra_data want = {};
    if (p.heads == 0 && (k_conv || v_conv)) {
        // quantized K and/or V need the f16 reservation behind dst rather than pulling full f16 copies from the pool
        if (dst->buffer == nullptr || dst->view_src != nullptr) {
            return false;
        }
        want = ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, true, true);
        if ((k_conv && want.K == 0) || (v_conv && want.V == 0) ||
                want.end - (uintptr_t) dst->data > ggml_backend_buffer_get_alloc_size(dst->buffer, dst)) {
            return false;
        }
    }

    ggml_cuda_pool_alloc<char>   ws_pool(ctx.pool());
    ggml_cuda_pool_alloc<int8_t> kq_pool(ctx.pool());
    ggml_cuda_pool_alloc<half>   f16_pool(ctx.pool());

    char * bounded_ws = nullptr;
    if (p.heads > 0) {
        // same workspace and capture rule as ggml_cuda_flash_attn_ext_bounded_prefill
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture_status));
        GGML_ASSERT(capture_status == cudaStreamCaptureStatusNone && "bounded prefill must not run inside CUDA graph capture");
        const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && (uintptr_t) dst->data % 128 == 0 &&
            p.offset + p.workspace <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
        bounded_ws = reserved ? (char *) dst->data + p.offset : ws_pool.alloc(p.workspace);
    }

    int grp_heads = (int) K->ne[2];
    if (p.heads == 0 && (!k_conv || !v_conv)) {
        static const size_t f16_cap = [] {
            const char * e = getenv("GGML_CUDA_FA_I8QK_F16_MIB");
            const int mib = (e && *e) ? atoi(e) : 256;
            return mib > 0 ? size_t(mib) << 20 : size_t(-1);
        }();
        const size_t head_elems = (size_t) K->ne[1]*K->ne[0];
        const size_t head_bytes = !k_conv ? head_elems : head_elems*sizeof(half);
        if (f16_cap != size_t(-1)) {
            grp_heads = std::max(1, (int) std::min<size_t>(K->ne[2], f16_cap/head_bytes));
        }
        if (!k_conv) {
            kq_pool.alloc((size_t) grp_heads*head_elems);
        } else {
            f16_pool.alloc((size_t) grp_heads*head_elems);
        }
    }

    for (int64_t seq = 0; seq < Q->ne[3]; ++seq) {
        ggml_tensor qs = *Q, ks = *K, vs = *V, ds = *dst;
        ggml_tensor ms, ls;
        ggml_tensor * d_seq = dst;
        if (Q->ne[3] > 1) {
            qs.ne[3] = 1; qs.data = (char *) Q->data + (size_t) seq*Q->nb[3];
            ks.ne[3] = 1; ks.data = (char *) K->data + (K->ne[3] > 1 ? (size_t) seq*K->nb[3] : 0);
            vs.ne[3] = 1; vs.data = (char *) V->data + (V->ne[3] > 1 ? (size_t) seq*V->nb[3] : 0);
            ds.ne[3] = 1; ds.data = (char *) dst->data + (size_t) seq*dst->nb[3];
            ds.src[0] = &qs;
            ds.src[1] = &ks;
            ds.src[2] = &vs;
            if (mask != nullptr) {
                ms = *mask;
                ms.ne[3] = 1;
                ms.data = (char *) mask->data + (mask->ne[3] > 1 ? (size_t) seq*mask->nb[3] : 0);
                ds.src[3] = &ms;
            }
            if (lse != nullptr) {
                ls = *lse;
                ls.ne[2] = 1;
                ls.data = (char *) lse->data + (size_t) seq*lse->nb[2];
                ds.src[9] = &ls;
            }
            d_seq = &ds;
        }
        if (p.heads > 0) {
            for (int first = 0; first < p.n_head_kv; first += p.heads) {
                const int heads = std::min(p.heads, p.n_head_kv - first);
                ggml_cuda_flash_attn_ext_i8qk(ctx, d_seq, first, heads, bounded_ws, (half *) (bounded_ws + p.kv_bytes));
            }
        } else if (!k_conv) {
            half * ws_v = v_conv ? (half *) want.V : nullptr;
            for (int first = 0; first < (int) K->ne[2]; first += grp_heads) {
                const int heads = std::min(grp_heads, (int) K->ne[2] - first);
                ggml_cuda_flash_attn_ext_i8qk(ctx, d_seq, first, heads, kq_pool.ptr, ws_v);
            }
        } else if (!v_conv) {
            for (int first = 0; first < (int) K->ne[2]; first += grp_heads) {
                const int heads = std::min(grp_heads, (int) K->ne[2] - first);
                ggml_cuda_flash_attn_ext_i8qk(ctx, d_seq, first, heads, (void *) want.K, f16_pool.ptr);
            }
        } else {
            ggml_cuda_flash_attn_ext_i8qk(ctx, d_seq, 0, (int) K->ne[2], (void *) want.K, (half *) want.V);
        }
    }
    return true;
}

static size_t ggml_cuda_fattn_generic_alloc_size(const int device, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    // SJ-KVaRN region attention (src[6]) runs its own MMA path with no f16 K/V copies behind dst
    const best_fattn_kernel kernel = dst->src[6] != nullptr ? BEST_FATTN_KERNEL_NONE : ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

size_t ggml_cuda_flash_attn_ext_sj_kvarn_prefill_alloc_size(int device, const ggml_tensor * dst); // fattn-sjkvarn-prefill.cu

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);
    if (ggml_flash_attn_ext_is_kqpos(dst)) {
        ggml_tensor tab, node;
        ggml_cuda_fattn_kqpos_node(dst, tab, node);
        return ggml_cuda_flash_attn_ext_get_alloc_size(device, &node);
    }
    if (ggml_flash_attn_ext_is_inkrel(dst)) {
        return ggml_nbytes(dst); // INKATTN only: scratch from the pool
    }
    if (dst->src[0] && dst->src[1] && dst->src[0]->ne[3] == 1 && dst->src[1]->ne[3] > 1) {
        return ggml_nbytes(dst); // INKATTN-RAG only: scratch from the pool
    }
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        if (ggml_cuda_q4_sjqsa_fused_supported(device, dst)) {
            return ggml_cuda_q4_sjqsa_fused_alloc_size(device, dst);
        }
        if (ggml_cuda_q4p_qsa_fattn_supported(device, dst)) {
            return ggml_cuda_q4p_qsa_fattn_alloc_size(device, dst);
        }
        if (dst->src[6] != nullptr) {
            return ggml_cuda_flash_attn_ext_sj_kvarn_rows_alloc_size(device, dst);
        }
    }
    if (ggml_cuda_fattn_mask_is_packed(dst)) {
        // [#175] reserve as for the f16 mask: the routes plan the same scratch either way (the expansion is pool memory)
        ggml_tensor m2;
        ggml_cuda_fattn_mask_f16_desc(dst->src[3], m2);
        ggml_tensor d2 = *dst;
        d2.src[3] = &m2;
        const size_t size = ggml_cuda_flash_attn_ext_get_alloc_size(device, &d2);
        // a pair of 128-wide heads gets more room with one bit per cell (fattn_sj_kvarn_prefill_solo_cap), which the F16 stand-in cannot tell
        return ggml_cuda_amp_fa_long(device, dst) ?
            std::max(size, ggml_cuda_flash_attn_ext_sj_kvarn_prefill_alloc_size(device, dst)) : size;
    }


    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    if (ggml_cuda_fattn_q8_verify_would_run(device, dst)) {
        return ggml_nbytes(dst); // direct Q8_0/Q4_0 verify: pool partials only, no f16 K/V copies
    }

    // dry run: nothing launches and dst is not modified
    const bool fused = ggml_cuda_flash_attn_ext_fused(nullptr, const_cast<ggml_tensor *>(dst), device);

    const size_t size_generic = ggml_cuda_fattn_generic_alloc_size(device, dst);
    const size_t size_fused   = ggml_nbytes(dst); // no f16 K/V copies
    // [#22/#29] the same plan the executor runs (ggml_cuda_fattn_bounded_prefill_plan); budget 0 = never applies
    const ggml_cuda_fattn_bounded_plan bounded = fused ? ggml_cuda_fattn_bounded_plan() :
        ggml_cuda_fattn_bounded_prefill_plan(device, dst);
    const size_t size_bounded = bounded.offset + bounded.reserve;
    // SJ-KVaRN 4/4 prefill expand (fattn-sjkvarn-prefill.cu): its f16 K/V scratch lives behind dst in the compute buffer
    // (0 when the expand does not apply); the bounded plan above never applies to SJ-KVaRN ops.
    const size_t size_sj_kvarn   = dst->src[6] != nullptr ? std::max({
                                       ggml_cuda_flash_attn_ext_sj_kvarn_prefill_alloc_size(device, dst),
                                       ggml_cuda_flash_attn_ext_sj_pf512_alloc_size(device, dst),
                                       ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu_alloc_size(device, dst)}) : 0; // [SJPF512] D 512 expand / [SEALTOP5] EMU
    const size_t size         = std::max(size_sj_kvarn, fused && ggml_cuda_fattn_alloc_route() ? size_fused :
                                bounded.heads > 0 ? size_bounded : size_generic);

    return size;
}

void ggml_cuda_flash_attn_sj_kvarn_lowbits(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_packed_ok(
        int device, const ggml_tensor * dst, cudaStream_t stream = nullptr, bool allow_device_read = false);
bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_would_run(
        int device, const ggml_tensor * dst, cudaStream_t stream = nullptr, bool allow_device_read = false);
bool ggml_cuda_flash_attn_ext_sj_kvarn_compact_direct_sel_skip_rows_mask(ggml_backend_cuda_context & ctx, const ggml_tensor * dst);
bool ggml_cuda_flash_attn_ext_sj_kvarn_compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*run_reference)(ggml_backend_cuda_context &, ggml_tensor *));

// [#139] same predicate as the low-bit branch of ggml_cuda_flash_attn_ext below
static bool ggml_cuda_fattn_sj_kvarn_is_lowbits(const ggml_tensor * dst) {
    return ggml_get_op_params_i32(dst,5) != ((4 << 8) | 4) || (ggml_get_op_params_i32(dst,7) == GGML_TYPE_I16 && ggml_sj_kvarn::trellis3::tokens4());
}

// [#139] fork-only: the SJ-KVaRN paths that apply the fused Q / output rotation inside their kernels. Must mirror the
// dispatch above: the low-bit tile kernel (Ampere config, nbatch_combine == DV/2) and width kernel, and the 4/4
// stream decode kernel (widths <= GGML_SJKVARN_DIRECT_STREAM_MAX). Everything else runs the separate-pass fallback.
static bool ggml_cuda_fattn_sj_kvarn_rot_in_kernel(ggml_backend_cuda_context & ctx, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    // GGML_SJKVARN_FUSED_ROT_SEPARATE=1: every path takes the separate passes (A/B of the in-kernel rotation)
    static const bool separate = getenv("GGML_SJKVARN_FUSED_ROT_SEPARATE") != nullptr && atoi(getenv("GGML_SJKVARN_FUSED_ROT_SEPARATE")) != 0;
    if (separate || ggml_cuda_sj_kvarn_seal_keep_emu_enabled() || !ggml_cuda_fattn_sj_kvarn_rot_q_aligned(Q) || ggml_get_op_params_i32(dst, 7) == GGML_TYPE_TURBO4_0) {
        return false;
    }
    if (ggml_cuda_fattn_sj_kvarn_is_lowbits(dst)) {
        return true; // fattn-sjkvarn-lowbits.cu rotates in-kernel or takes the separate passes itself
    }
    GGML_UNUSED(ctx);
    // 4/4: the single-pass V16 / W8 compact kernels (GGML_SJKVARN_V16 / GGML_SJKVARN_W8) rotate in-kernel too, as do
    // the opt-in direct verify / PV16 stream paths (GGML_SJKVARN_DIRECT_VERIFY / GGML_SJKVARN_STREAM_PV16)
    if (ggml_cuda_flash_attn_ext_sj_kvarn_v16_supported(dst) || ggml_cuda_flash_attn_ext_sj_kvarn_v78_supported(dst) ||
        ggml_cuda_flash_attn_ext_sj_kvarn_w8_supported(dst) ||
        ggml_cuda_flash_attn_ext_sj_kvarn_direct_verify_applies(dst) ||
        ggml_cuda_flash_attn_ext_sj_kvarn_stream_pv16_applies(dst) ||
        ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(dst)) {
        return true;
    }
    // 4/4: the stream decode kernel (fattn-sjkvarn-stream.cuh) through ggml_cuda_flash_attn_ext_sj_kvarn_direct_impl
    static const int stream_max = getenv("GGML_SJKVARN_DIRECT_STREAM_MAX") != nullptr
                                ? atoi(getenv("GGML_SJKVARN_DIRECT_STREAM_MAX")) : 8; // same default as fattn-sjkvarn-direct.cuh
    if (Q->ne[1] > 8 && ggml_cuda_fattn_sj_kvarn_compact16(dst)) {
        return true; // [DSPINE4 VERIFY16] the compact16 tile rotates in-kernel like widths <= 8
    }
    const ggml_tensor * mask = dst->src[3];
    if (mask == nullptr || mask->type != GGML_TYPE_F16) {
        return false; // direct_supported / stream_impl requires an F16 mask
    }
    const ggml_tensor * body_root = dst->src[5];
    while (body_root && body_root->view_src) {
        body_root = body_root->view_src;
    }
    if (body_root && body_root->buffer &&
            ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(body_root->buffer)) &&
            !ggml_cuda_qsa_strip_body(dst->src[5])) {
        return false; // QSA CLOCK / resident bodies must pass through rot_unfused
    }
    if (ggml_cuda_flash_attn_ext_sj_kvarn_compact_would_run(ggml_cuda_get_device(), dst, nullptr, /*allow_device_read=*/false)) {
        return false; // sparse compact decode runs after rot_unfused strips ROT_PARAM
    }
    return Q->ne[1] <= 8 && Q->ne[1] <= stream_max && Q->ne[1] < 128 && ggml_cuda_flash_attn_ext_sj_kvarn_direct_supported(dst);
}

// One-bit KQ masks are read by the MMA loaders. Other routes expand the same values into the pool.
bool ggml_cuda_flash_attn_sj_kvarn_lowbits_tile_route(const ggml_tensor * dst); // fattn-sjkvarn-lowbits.cu
bool ggml_cuda_flash_attn_ext_sj_kvarn_compact16_ok(const ggml_tensor * dst); // template-instances/fattn-mma-sjkvarn-compact16-instance.cu

// [#195] GGML_SJKVARN_DIRECT_Q5G6 (fattn-sjkvarn-stream.cuh) covers the 4/4 stream decode kernel only. Say so once when
// it is set and an SJ-KVaRN decode node takes another route (low-bit 3/3, 3/2t, ... caches, trellis bodies, the tile
// loader), instead of silently doing nothing.
static bool ggml_cuda_fattn_sj_kvarn_q5g6_set() {
    static const bool set = [] { const char * e = getenv("GGML_SJKVARN_DIRECT_Q5G6"); return e != nullptr && *e != '\0' && strcmp(e, "0") != 0; }();
    return set;
}

static void ggml_cuda_fattn_sj_kvarn_q5g6_refuse(const ggml_tensor * dst, const char * route) {
    if (!ggml_cuda_fattn_sj_kvarn_q5g6_set() || dst->src[0]->ne[1] > 8) {
        return;
    }
    static std::atomic_flag warned = ATOMIC_FLAG_INIT;
    if (!warned.test_and_set()) {
        const int bits = ggml_get_op_params_i32(dst, 5);
        GGML_LOG_WARN("%s: GGML_SJKVARN_DIRECT_Q5G6 is set but this SJ-KVaRN cache (K%d/V%d, body %s) decodes through %s, "
                      "which it does not cover (4/4 stream kernel only): compact Q5/G6 tile OFF\n",
                      __func__, bits >> 8, bits & 0xff, ggml_type_name((ggml_type) ggml_get_op_params_i32(dst, 7)), route);
    }
}

static bool ggml_cuda_fattn_mask_is_packed(const ggml_tensor * dst) {
    return dst->src[3] != nullptr && dst->src[3]->type == GGML_TYPE_I32 && !ggml_flash_attn_ext_is_kqpos(dst);
}

// the KV width of the f16 mask the packed one stands for: op_params[0] of the input tensor (a row view's op_params hold
// its offset, so read the source's), or every bit of a row when it is unset
static int64_t ggml_cuda_fattn_mask_packed_width(const ggml_tensor * mask) {
    const ggml_tensor * src = mask->view_src ? mask->view_src : mask;
    const int64_t n = (src->type == GGML_TYPE_I32 && src->op == GGML_OP_NONE) ? src->op_params[0] : 0;
    return n > 0 && n <= mask->ne[0]*32 ? n : mask->ne[0]*32;
}

// an f16 mask descriptor with the expanded shape (no data): routing, support and reservation queries see the f16 node
static void ggml_cuda_fattn_mask_f16_desc(const ggml_tensor * mask, ggml_tensor & m2) {
    m2 = *mask;
    m2.type  = GGML_TYPE_F16;
    m2.ne[0] = ggml_cuda_fattn_mask_packed_width(mask);
    m2.nb[0] = sizeof(half);
    m2.nb[1] = m2.nb[0]*m2.ne[0];
    m2.nb[2] = m2.nb[1]*m2.ne[1];
    m2.nb[3] = m2.nb[2]*m2.ne[2];
    m2.view_src  = nullptr;
    m2.view_offs = 0;
    m2.data      = nullptr;
}

// [ROWSPLIT] fork, default on (Jake 2026-11-13); GGML_SJKVARN_ROWSPLIT=0 (or off/false/no) turns it off. Off while
// LSA is on (see the guard below). SJ-KVaRN 4/4 verify widths 9..16 run as chunks of at most 8
// query rows through the n_q <= 8 decode kernel (one launch per chunk) instead of the shared-memory tile kernel, which
// above 8 rows walks two 8-row query tiles over the whole body. Every query row is independent, so a chunk is a view of
// Q, mask and dst rows; K, V, body and descriptor are shared.
static bool ggml_cuda_fattn_sj_kvarn_rowsplit_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_SJKVARN_ROWSPLIT");
        if (e == nullptr || *e == 0) {
            return true;
        }
        std::string w(e);
        for (char & c : w) {
            c = (char) tolower((unsigned char) c);
        }
        return !(w == "0" || w == "off" || w == "false" || w == "no");
    }();
    return v;
}

static constexpr int64_t SJ_KVARN_ROWSPLIT_CHUNK = 8;
static constexpr int64_t SJ_KVARN_ROWSPLIT_MAX   = 16; // 3090 Ti verify ON/OFF: 9 rows 0.85, 12 rows 0.89, 16 rows 0.96; 10, 11, 13..15 untested

// [POSTREV4] GGML_SJKVARN_MU_SPLIT=1 (default off): a 4/4 node with a row-group hint (ggml_flash_attn_ext_set_row_groups,
// set by the graph for unified-KV multi-user ubatches) of 9..32 rows runs one decode launch per sequence (a sequence
// longer than 8 rows: chunks of 8), each with the live-record walk, so a user's launch reads only the records its rows
// can see. Without the hint, or with the flag unset, the plain ROWSPLIT chunks (9..16 rows, chunks of 8) are unchanged.
static constexpr int64_t SJ_KVARN_MU_SPLIT_MAX = 32;

static bool ggml_cuda_fattn_sj_kvarn_mu_split_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_SJKVARN_MU_SPLIT");
        return e != nullptr && *e != 0 && atoi(e) != 0;
    }();
    return v;
}

// the row chunks of a split node as (r0, nr) pairs: per sequence when the hint is used, else fixed chunks of 8
static int ggml_cuda_fattn_sj_kvarn_rowsplit_chunks(const ggml_tensor * dst, int64_t n_q, int64_t (*ch)[2], bool & mu) {
    const uint32_t groups = ggml_cuda_fattn_sj_kvarn_mu_split_enabled() ? ggml_flash_attn_ext_get_row_groups(dst) : 0u;
    mu = groups != 0 && n_q <= SJ_KVARN_MU_SPLIT_MAX;
    int n = 0;
    if (!mu) {
        for (int64_t r0 = 0; r0 < n_q; r0 += SJ_KVARN_ROWSPLIT_CHUNK) {
            ch[n][0] = r0;
            ch[n][1] = std::min(SJ_KVARN_ROWSPLIT_CHUNK, n_q - r0);
            ++n;
        }
        return n;
    }
    int64_t r0 = 0;
    for (int64_t r = 1; r <= n_q; ++r) {
        if (r == n_q || (groups >> r) & 1u || r - r0 == SJ_KVARN_ROWSPLIT_CHUNK) {
            ch[n][0] = r0;
            ch[n][1] = r - r0;
            ++n;
            r0 = r;
        }
    }
    return n;
}

// rows [r0, r0 + nr) of a flash_attn_ext node: d (with d.src[0] = &q, d.src[3] = &m) writes dst rows r0.. in place
static void ggml_cuda_fattn_sj_kvarn_rowsplit_view(const ggml_tensor * dst, const ggml_tensor * mask, int64_t r0, int64_t nr,
        ggml_tensor & d, ggml_tensor & q, ggml_tensor & m) {
    const ggml_tensor * Q = dst->src[0];
    q = *Q;
    q.ne[1] = nr;
    q.data  = Q->data ? (char *) Q->data + r0*Q->nb[1] : nullptr;
    q.view_src  = Q->view_src ? Q->view_src : const_cast<ggml_tensor *>(Q);
    q.view_offs = Q->view_offs + r0*Q->nb[1];
    m = *mask;
    m.ne[1] = mask->ne[1] - r0;
    m.data  = mask->data ? (char *) mask->data + r0*mask->nb[1] : nullptr;
    m.view_src  = mask->view_src ? mask->view_src : const_cast<ggml_tensor *>(mask);
    m.view_offs = mask->view_offs + r0*mask->nb[1];
    d = *dst;
    d.ne[2] = nr;
    d.data  = dst->data ? (char *) dst->data + r0*dst->nb[2] : nullptr;
    d.view_src  = dst->view_src ? dst->view_src : const_cast<ggml_tensor *>(dst);
    d.view_offs = dst->view_offs + r0*dst->nb[2];
    d.src[0] = &q;
    d.src[3] = &m;
}

// true when every chunk of this node is served by the n_q <= 8 decode kernel (a packed mask is judged by its f16
// expansion, which ggml_cuda_fattn_mask_packed_native then selects for this node)
static bool ggml_cuda_fattn_sj_kvarn_rowsplit(const ggml_tensor * dst) {
    if (ggml_cuda_flash_attn_ext_sj_kvarn_direct_verify_applies(dst)) {
        return false; // verify-tuned IMMA path handles T = 4..64 directly in a single launch
    }
    if (!ggml_cuda_fattn_sj_kvarn_rowsplit_enabled() || dst->src[6] == nullptr || ggml_cuda_fattn_sj_kvarn_is_lowbits(dst) ||
            ggml_flash_attn_ext_get_lsa_block(dst) > 0 || dst->src[7] != nullptr || dst->src[8] != nullptr || dst->src[9] != nullptr) {
        // LSA guard: block-list / value-key / selected-row / LSE nodes keep their per-node inputs whole. With LSA on, the
        // context also sets GGML_SJKVARN_ROWSPLIT=0 when it is unset (llama-context.cpp), so no LSA node splits by default.
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const int64_t n_q = Q->ne[1];
    const int64_t n_q_max = ggml_cuda_fattn_sj_kvarn_mu_split_enabled() && ggml_flash_attn_ext_get_row_groups(dst) != 0 ?
        SJ_KVARN_MU_SPLIT_MAX : SJ_KVARN_ROWSPLIT_MAX;
    if (n_q <= SJ_KVARN_ROWSPLIT_CHUNK || n_q > n_q_max || mask == nullptr || mask->ne[1] < n_q ||
            Q->ne[3] != 1 || dst->ne[3] != 1 || dst->ne[2] != n_q || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            ggml_get_op_params_i32(dst, 6) % FATTN_KQ_STRIDE != 0 || Q->nb[1] % 16 != 0) {
        // the last two: the decode kernel contract that ggml_cuda_flash_attn_ext_mma_sj_kvarn_switch_ncols2 asserts
        return false;
    }
    ggml_tensor m16;
    if (ggml_cuda_fattn_mask_is_packed(dst)) {
        ggml_cuda_fattn_mask_f16_desc(mask, m16);
        mask = &m16;
    } else if (mask->type != GGML_TYPE_F16) {
        return false;
    }
    int64_t ch[SJ_KVARN_MU_SPLIT_MAX][2];
    bool mu = false;
    const int n_ch = ggml_cuda_fattn_sj_kvarn_rowsplit_chunks(dst, n_q, ch, mu);
    for (int c = 0; c < n_ch; ++c) {
        ggml_tensor d, q, m;
        ggml_cuda_fattn_sj_kvarn_rowsplit_view(dst, mask, ch[c][0], ch[c][1], d, q, m);
        if (!ggml_cuda_flash_attn_ext_sj_kvarn_direct_supported(&d)) {
            return false;
        }
    }
    return true;
}

static void ggml_cuda_fattn_sj_kvarn_rowsplit_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int64_t n_q = dst->src[0]->ne[1];
    // proof of route for the gate logs: once per distinct width 9..16 (the text is kept as the route checks read it)
    static std::atomic<uint32_t> logged{0};
    const uint32_t bit = 1u << (n_q & 31);
    if (!(logged.fetch_or(bit) & bit)) {
        GGML_LOG_WARN("%s: GGML_SJKVARN_ROWSPLIT=1: SJ-KVaRN 4/4 row split on (%d query rows in chunks of %d)\n",
                __func__, (int) n_q, (int) SJ_KVARN_ROWSPLIT_CHUNK);
    }
    int64_t ch[SJ_KVARN_MU_SPLIT_MAX][2];
    bool mu = false;
    const int n_ch = ggml_cuda_fattn_sj_kvarn_rowsplit_chunks(dst, n_q, ch, mu);
    if (mu) {
        static std::atomic<uint32_t> logged_mu{0};
        if (!(logged_mu.fetch_or(bit) & bit)) {
            GGML_LOG_WARN("%s: GGML_SJKVARN_MU_SPLIT=1: SJ-KVaRN 4/4 per-user split (%d query rows in %d launches, live records)\n",
                    __func__, (int) n_q, n_ch);
        }
    }
    ggml_cuda_fattn_sj_live_force = mu; // [POSTREV4] each user's launch walks only the records its rows see
    for (int c = 0; c < n_ch; ++c) {
        ggml_tensor d, q, m;
        ggml_cuda_fattn_sj_kvarn_rowsplit_view(dst, dst->src[3], ch[c][0], ch[c][1], d, q, m);
        ggml_cuda_flash_attn_ext_sj_kvarn_direct(ctx, &d);
    }
    ggml_cuda_fattn_sj_live_force = false;
}

// [DSPINE4 VERIFY16] a 9..16-row 4/4 node the row split would take, served instead in one pass by the compact16 tile
// (GGML_SJKVARN_COMPACT16=1). Same input contract as the row split (F16 mask view, decode kernel shapes) plus GQA 6.
static bool ggml_cuda_fattn_sj_kvarn_compact16(const ggml_tensor * dst) {
    if (dst->src[0]->ne[1] <= 8 || dst->src[0]->ne[1] > 16 || !ggml_cuda_fattn_sj_kvarn_rowsplit(dst)) {
        return false;
    }
    if (!ggml_cuda_fattn_mask_is_packed(dst)) {
        return ggml_cuda_flash_attn_ext_sj_kvarn_compact16_ok(dst);
    }
    ggml_tensor m16;
    ggml_cuda_fattn_mask_f16_desc(dst->src[3], m16);
    ggml_tensor d16 = *dst;
    d16.src[3] = &m16;
    return ggml_cuda_flash_attn_ext_sj_kvarn_compact16_ok(&d16);
}

// GGML_CUDA_MASK_PACKED_NATIVE=0: every route takes the f16 expansion (A/B of the native loader)
static bool ggml_cuda_fattn_mask_packed_native(const ggml_tensor * dst, ggml_backend_cuda_context * ctx = nullptr) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_MASK_PACKED_NATIVE"); return e == nullptr || atoi(e) != 0; }();
    const ggml_tensor * mask = dst->src[3];
    if (mask == nullptr) {
        return false; // no mask (vision encoders, non-causal attention): nothing packed to read
    }
    // sparse nodes: the list scan and the MMA sparse loader read packed rows; only SJ-KVaRN prompt batches take them here
    if (enabled && dst->src[6] != nullptr &&
            ggml_cuda_flash_attn_ext_sj_kvarn_compact_packed_ok(
                ctx ? ctx->device : ggml_cuda_get_device(), dst, ctx ? ctx->stream() : nullptr, ctx != nullptr)) {
        return true;
    }
    const bool sj_prompt = dst->src[6] != nullptr && dst->src[0]->ne[1] > 8;
    const bool f16_sparse_prompt = dst->src[6] == nullptr && dst->src[0]->ne[1] > 8 &&
            dst->src[1]->type == GGML_TYPE_F16 && dst->src[2]->type == GGML_TYPE_F16 &&
            dst->src[0]->ne[0] == 256 && dst->src[2]->ne[0] == 256;
    if (!enabled || mask->ne[2] != 1 || (mask->nb[1] & 3) != 0 ||
            (ggml_get_op_params_i32(dst, 4) > 0 && !sj_prompt && !f16_sparse_prompt)) {
        return false;
    }
    // fork: the non-compact resident/CLOCK fetchers expect F16 visibility. Prompt batches (> 8 queries) skip them and read packed visibility (LLAMA_QSA_ROWS_MASK).
    const ggml_tensor * body_root = dst->src[5];
    while (body_root && body_root->view_src) {
        body_root = body_root->view_src;
    }
    if (body_root && body_root->buffer &&
            ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(body_root->buffer)) && !sj_prompt) {
        return false;
    }
    if (dst->src[6] != nullptr) {
        if (ggml_cuda_fattn_sj_kvarn_is_lowbits(dst)) {
            return ggml_cuda_flash_attn_sj_kvarn_lowbits_tile_route(dst);
        }
        if (ggml_cuda_flash_attn_ext_sj_kvarn_direct_verify_applies(dst) ||
            ggml_cuda_flash_attn_ext_sj_kvarn_stream_pv16_applies(dst)) {
            return false; // expand I32 packed mask to F16 cleanly
        }
        ggml_tensor m16;
        ggml_cuda_fattn_mask_f16_desc(mask, m16);
        ggml_tensor d16 = *dst;
        d16.src[3] = &m16;
        // the 4/4 direct decode reader (also each GGML_SJKVARN_ROWSPLIT chunk, GQA16H wide 9..32, V16, and wide verify) still needs F16
        const bool gqa16h_wide = dst->src[0]->ne[1] <= 32 &&
            (ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst) || ggml_flash_attn_ext_sj_half(dst) >= 0) &&
            getenv("GGML_SJKVARN_GQA16H") != nullptr && atoi(getenv("GGML_SJKVARN_GQA16H")) > 0;
        return dst->src[0]->ne[1] > 8 && !gqa16h_wide && !ggml_cuda_fattn_sj_kvarn_rowsplit(dst) &&
            !ggml_cuda_flash_attn_ext_sj_kvarn_v16_supported(&d16) &&
            !ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_applies(&d16);
    }
    ggml_tensor m2;
    ggml_cuda_fattn_mask_f16_desc(mask, m2);
    // The launcher's head grouping must match the expanded mask's alignment decision.
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if ((mask->nb[i] % 16 == 0) != (m2.nb[i] % 16 == 0)) {
            return false;
        }
    }
    ggml_tensor d2 = *dst;
    d2.src[3] = &m2;
    const int device = ggml_cuda_get_device();
    if (ggml_cuda_amp_attn_fits(device, &d2) || ggml_cuda_amp_attn_wide_fits(device, &d2) || ggml_cuda_amp_attn_mla_fits(device, &d2) || ggml_cuda_fattn_q8_tc_takes(device, &d2) || ggml_cuda_fattn_q8_verify_would_run(device, &d2)) {
        return false; // these read an F16 mask
    }
    return ggml_cuda_flash_attn_ext_fused(nullptr, &d2, device) ||
        ggml_cuda_get_best_fattn_kernel(device, &d2) == BEST_FATTN_KERNEL_MMA_F16;
}

// KQPOS (mask-free attention, g15-attn-maskfree.cu): the table node the routes see. One-bit table where the packed
// path reads it natively, else F16 (the 906 MiB graph-input table of the dense path then becomes pool scratch).
static void ggml_cuda_fattn_kqpos_node(const ggml_tensor * dst, ggml_tensor & tab, ggml_tensor & node) {
    ggml_cuda_kqpos_table_node(dst, true, tab, node);
    if (!ggml_cuda_fattn_mask_packed_native(&node)) {
        ggml_cuda_kqpos_table_node(dst, false, tab, node);
    }
}

static void ggml_cuda_flash_attn_ext_kqpos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_tensor tab, node;
    ggml_cuda_fattn_kqpos_node(dst, tab, node);
    ggml_cuda_pool_alloc<char> buf(ctx.pool(), ggml_nbytes(&tab));
    tab.data = buf.ptr;
    ggml_cuda_kqpos_fill_table(ctx.stream(), dst, tab);
    ggml_cuda_flash_attn_ext(ctx, &node);
}

// LLAMA_QSA_ROWS_MASK: the graph hands attention a zero-filled packed mask (n_kv/32 words per query) and the selected-cell
// rows (src[8]); each row's cells below n_cells set their bit, the same visible set as the f16 selection mask the graph
// builds otherwise (cells >= n_kv are dump rows and stay invisible). Bits are ORed, so repeated cells are harmless.
static __global__ void ggml_cuda_fattn_rows_to_mask_bits(
        const int32_t * rows, const int64_t s_row, const int n_sel, uint32_t * bits, const int64_t s_w, const int n_cells) {
    const int q = blockIdx.y;
    const int32_t * row = rows + int64_t(q)*s_row;
    uint32_t * out = bits + int64_t(q)*s_w;
    for (int s = blockIdx.x*blockDim.x + threadIdx.x; s < n_sel; s += gridDim.x*blockDim.x) {
        const int32_t c = row[s];
        if (c >= 0 && c < n_cells) {
            atomicOr(&out[c >> 5], 1u << (c & 31));
        }
    }
}

// called once per graph node, before any route (the routes hand views of the mask to inner calls)
void ggml_cuda_flash_attn_ext_rows_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        return; // src[8] on kv_rows nodes holds kv_counts, not QSA row lists
    }
    ggml_tensor * mask = dst->src[3];
    if (mask == nullptr || mask->type != GGML_TYPE_I32 || mask->op != GGML_OP_FILL || dst->src[8] == nullptr) {
        return;
    }
    if (ggml_cuda_fattn_mask_packed_native(dst, &ctx) &&
            ggml_cuda_flash_attn_ext_sj_kvarn_compact_direct_sel_skip_rows_mask(ctx, dst)) {
        return; // [Q4_SJKVARN_COMPACT_DIRECT_SEL] compact union reads src[8] directly; skip n_kv bitmask scatter
    }
    ggml_cuda_set_device(ctx.device);
    const ggml_tensor * rows = dst->src[8];
    const int64_t n_queries = dst->src[0]->ne[1];
    GGML_ASSERT(rows->type == GGML_TYPE_I32 && rows->nb[0] == sizeof(int32_t) && rows->ne[1] >= n_queries);
    GGML_ASSERT(mask->ne[1] >= n_queries && mask->ne[2] == 1 && mask->ne[3] == 1 && mask->nb[1] % sizeof(uint32_t) == 0);
    GGML_ASSERT(n_queries <= 65535 && mask->ne[0]*32 <= INT32_MAX);
    const dim3 blocks((unsigned) std::min<int64_t>((rows->ne[0] + 255)/256, 8), (unsigned) n_queries, 1);
    ggml_cuda_fattn_rows_to_mask_bits<<<blocks, 256, 0, ctx.stream()>>>((const int32_t *) rows->data,
            (int64_t) (rows->nb[1]/sizeof(int32_t)), (int) rows->ne[0], (uint32_t *) mask->data,
            (int64_t) (mask->nb[1]/sizeof(uint32_t)), (int) (mask->ne[0]*32));
    CUDA_CHECK(cudaGetLastError());
}

static __global__ void ggml_cuda_fattn_mask_expand(
        const char * src, half * dst, const int64_t ne0, const int64_t ne1, const int64_t ne2,
        const size_t nb1, const size_t nb2, const size_t nb3) {
    const int64_t i0 = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i0 >= ne0) {
        return;
    }
    const int64_t i1 = blockIdx.y;
    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    const uint32_t w = ((const uint32_t *) (src + i1*nb1 + i2*nb2 + i3*nb3))[i0 >> 5];
    dst[((i3*ne2 + i2)*ne1 + i1)*ne0 + i0] = ((w >> (i0 & 31)) & 1u) ? __float2half(0.0f) : __float2half(-INFINITY);
}

static void ggml_cuda_flash_attn_ext_mask_expanded(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        void (*run)(ggml_backend_cuda_context & ctx, ggml_tensor * dst)) {
    const ggml_tensor * mask = dst->src[3];
    ggml_tensor m2;
    ggml_cuda_fattn_mask_f16_desc(mask, m2);
    GGML_ASSERT(m2.ne[1] <= 65535 && m2.ne[2]*m2.ne[3] <= 65535);
    // The reserve does not know this table (0.8 GB at 100K cells and 4096 rows): a plain node goes through in strips of its rows, each with its own
    // table of at most so many KiB. 0: all rows at once
    static const int64_t limit = [] {
        const char * e = getenv("GGML_CUDA_FATTN_MASK_KIB");
        return 1024*(e && *e ? (int64_t) std::max(0, atoi(e)) : ggml_defaults_legacy() ? 0 : (int64_t) 65536);
    }();
    const int64_t T = dst->src[0]->ne[1];
    const int64_t n = std::max<int64_t>(64, limit/(int64_t) (m2.ne[0]*sizeof(half))/64*64);
    bool plain = limit > 0 && T > n && dst->src[0]->ne[3] == 1 && m2.ne[2]*m2.ne[3] == 1 && m2.ne[1] >= T;
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        plain = plain && dst->src[i] == nullptr;
    }
    if (plain) {
        for (int64_t t = 0; t < T; t += n) {
            ggml_tensor q = *dst->src[0], m = *mask, d = *dst;
            q.ne[1] = d.ne[2] = m.ne[1] = std::min(n, T - t);
            q.data  = (char *) q.data + t*q.nb[1];
            m.data  = (char *) m.data + t*m.nb[1];
            d.data  = (char *) d.data + t*d.nb[2];
            for (int i = 2; i < GGML_MAX_DIMS; ++i) {
                m.nb[i] = m.nb[i - 1]*m.ne[i - 1];
            }
            d.nb[3]  = d.nb[2]*d.ne[2];
            d.src[0] = &q;
            d.src[3] = &m;
            ggml_cuda_flash_attn_ext_mask_expanded(ctx, &d, run);
        }
        return;
    }
    ggml_cuda_pool_alloc<half> buf(ctx.pool(), ggml_nelements(&m2));
    m2.data = buf.ptr;
    const dim3 blocks((m2.ne[0] + 255)/256, m2.ne[1], m2.ne[2]*m2.ne[3]);
    ggml_cuda_fattn_mask_expand<<<blocks, 256, 0, ctx.stream()>>>((const char *) mask->data, buf.ptr,
            m2.ne[0], m2.ne[1], m2.ne[2], mask->nb[1], mask->nb[2], mask->nb[3]);
    CUDA_CHECK(cudaGetLastError());
    ggml_tensor d2 = *dst;
    d2.src[3] = &m2;
    run(ctx, &d2);
}

// Prefix masks initially use the ordinary F16-KV MMA route only. Other routes stay unsupported until ported.
static bool ggml_cuda_fattn_prefix_supported(int device, const ggml_tensor * dst) {
    if (ggml_flash_attn_ext_is_mask_arbitrary(dst)) {
        return false; // TREE1SEQ (N5): I64 prefix masks cannot encode non-causal sibling holes
    }
    const ggml_tensor * mask = dst->src[3];
    if (mask->ne[0] != 1 || mask->ne[2] != 1 || !ggml_is_contiguous(mask) ||
            dst->src[5] || dst->src[6] || ggml_get_op_params_i32(dst, 4) > 0 ||
            dst->src[1]->type != GGML_TYPE_F16 || dst->src[2]->type != GGML_TYPE_F16) {
        return false;
    }
    float max_bias;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(max_bias));
    if (max_bias != 0.0f) {
        return false;
    }
    ggml_tensor m = *mask;
    m.type = GGML_TYPE_F16;
    m.ne[0] = dst->src[1]->ne[1];
    m.nb[0] = sizeof(half);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        m.nb[i] = m.nb[i - 1]*m.ne[i - 1];
    }
    ggml_tensor d = *dst;
    d.src[3] = &m;
    return !ggml_cuda_flash_attn_ext_fused(nullptr, &d, device) &&
        ggml_cuda_get_best_fattn_kernel(device, &d) == BEST_FATTN_KERNEL_MMA_F16;
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_inksj_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst); // fattn-sjkvarn-prefill.cu

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
    // the query still misses its norm (GGML_CUDA_AMP_QKN): only this launch knows, so it goes before all others. The matcher checked that it takes the node
    if (ggml_cuda_amp_attn_q_pending()) {
        GGML_ASSERT(ggml_cuda_amp_attn_try(ctx, dst));
        return;
    }
    if (ggml_flash_attn_ext_is_kqpos(dst)) {
        ggml_cuda_flash_attn_ext_kqpos(ctx, dst);
        return;
    }
    // fork: [TILEROT] Keep the outer node across recursive dispatch of expanded caches and masks.
    struct tilerot_scope {
        const bool owner = ggml_cuda_fa_tilerot_enabled() && !ggml_cuda_fa_tilerot_root;
        ~tilerot_scope() {
            if (owner) {
                ggml_cuda_fa_tilerot_root = nullptr;
            }
        }
    } tilerot_guard;
    if (tilerot_guard.owner) {
        ggml_cuda_fa_tilerot_root = dst;
    }
    if (dst->src[6] != nullptr && ggml_cuda_amp_sj_wide_try(ctx, dst)) {
        return;
    }
    // fork (INKATTN): relative bias table + gate inside the node (ggml-inkrel.h): no other route reads them
    if (ggml_flash_attn_ext_is_inkrel(dst)) {
        if (ggml_cuda_inkattn_ragrel_try(ctx, dst)) { // [INKRAGREL] ragged multi-stream INKREL (inkattn-ragrel.cu, GGML_CUDA_INKATTN_RAGREL=1)
            return;
        }
        if (ggml_cuda_inkgqa_vwide_try(ctx, dst)) { // GGML_CUDA_VWIDE_GQA=1: ahead of the slicing of VWIDE_ATTN
            return;
        }
        if (ggml_cuda_wstable_winattn_try(ctx, dst)) {
            return;
        }
        // [INKMU2] GGML_CUDA_INKATTN_MU=1: verify-width INKREL nodes (several users x draft rows on one unified stream) as
        // row groups in INKATTN, ahead of the prefill routes that otherwise take g*T > 16
        if (ggml_cuda_inkattn_mu_inkrel_wants(ctx.device, dst) && ggml_cuda_inkattn_try(ctx, dst)) {
            return;
        }
        // [INKGQA] GQA-group prefill (inkgqa.cu): the INKREL factor form, and table nodes under GGML_CUDA_INKGQA_SWA=1
        if (ggml_cuda_inkgqa_inkrel_try(ctx, dst)) {
            return;
        }
        GGML_ASSERT(!ggml_flash_attn_ext_is_inkrel_factor(dst) && "INKREL factor node refused by INKGQA");
        if (ggml_cuda_inkfa_try(ctx, dst)) { // [INKPREFILL] prefill widths (inkfa.cu, GGML_CUDA_INKFA=0 off)
            return;
        }
        GGML_ASSERT(ggml_cuda_inkattn_try(ctx, dst) && "INKREL flash attention node refused by INKATTN");
        return;
    }
    // kv_rows (src[9]; upstream src[5]): SJ-KVaRN 4/4 routes to fattn-sjkvarn-rows; plain/quantized routes via fused/vec/mma_f16.
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        if (dst->src[6] != nullptr && ggml_cuda_sj_kvarn_seal_keep_emu_enabled()) {
            GGML_ABORT("SEALTOP5 phase-1 EMU does not support kv_rows SJ-KVaRN nodes");
        }
        if (ggml_cuda_q4_sjqsa_fused_try(ctx, dst)) {
            return;
        }
        if (ggml_cuda_q4p_qsa_fattn_try(ctx, dst)) {
            return;
        }
        if (dst->src[6] != nullptr) {
            ggml_cuda_flash_attn_ext_sj_kvarn_rows(ctx, dst);
            return;
        }
        if (!ggml_cuda_fattn_kv_rows_route_ok(dst)) {
            GGML_ABORT("flash_attn_ext: unsupported kv_rows (src[9]) configuration");
        }
        if (ggml_cuda_fattn_mask_is_packed(dst) && !ggml_cuda_fattn_mask_packed_native(dst)) {
            ggml_cuda_flash_attn_ext_mask_expanded(ctx, dst, ggml_cuda_flash_attn_ext);
            return;
        }
        if (ggml_cuda_flash_attn_ext_fused(&ctx, dst, ggml_cuda_get_device())) {
            return;
        }
        switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
            case BEST_FATTN_KERNEL_VEC:
                ggml_cuda_flash_attn_ext_vec(ctx, dst);
                return;
            case BEST_FATTN_KERNEL_MMA_F16:
                ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
                return;
            default:
                GGML_ABORT("flash_attn_ext: kv_rows (src[9]) requires VEC or MMA f16 kernel");
        }
    }
    if (dst->src[3] && dst->src[3]->type == GGML_TYPE_I64) {
        GGML_ASSERT(ggml_cuda_fattn_prefix_supported(ctx.device, dst));
        ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
        return;
    }
    // Check unsupported SJ multi-stream nodes before packed-mask dispatch so packed I32
    // masks cannot route through fattn-sjkvarn-ms fallback into single-stream slices.
    if (dst->src[6] != nullptr && ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0 &&
            ggml_cuda_sj_kvarn_seal_keep_emu_enabled()) {
        GGML_ABORT("SEALTOP5 phase-1 EMU does not support multi-stream SJ-KVaRN");
    }
    if (ggml_cuda_fattn_mask_is_packed(dst)) {
        const int64_t n_kv = dst->src[6] ? ggml_get_op_params_i32(dst, 6) : dst->src[1]->ne[1];
        GGML_ASSERT(dst->src[3]->ne[0]*32 >= n_kv);
        if (dst->src[6] != nullptr && ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0) {
            ggml_cuda_fattn_sj_kvarn_ms_fallback(ctx, dst, ggml_cuda_flash_attn_ext);
            return;
        }
        const bool native = ggml_cuda_fattn_mask_packed_native(dst, &ctx);
        if (!native) {
            ggml_cuda_flash_attn_ext_mask_expanded(ctx, dst, ggml_cuda_flash_attn_ext);
            return;
        }
    }

    ggml_cuda_qsa_resident_prepare(ctx, dst);

    // [INKGQA] GGML_CUDA_INKGQA_FAR=1: plain F16 GQA-3 D128 prefill nodes (inkgqa.cu; declines anything else)
    if (dst->src[6] == nullptr && ggml_cuda_inkgqa_fa_try(ctx, dst)) {
        return;
    }

    // SJ-KVaRN region-aware attention (sink/ring f16 rows + sealed 4-bit body records): dedicated MMA path.
    if (dst->src[6] != nullptr) {
        const bool seal_keep_emu = ggml_cuda_sj_kvarn_seal_keep_emu_enabled();
        if (ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0) {
            if (seal_keep_emu) {
                GGML_ABORT("SEALTOP5 phase-1 EMU does not support multi-stream SJ-KVaRN");
            }
            if (ggml_cuda_fattn_sj_kvarn_ms_try(ctx, dst)) {
                return;
            }
            if (ggml_cuda_fattn_sj_kvarn_msf_try(ctx, dst)) {
                return;
            }
            ggml_cuda_fattn_sj_kvarn_ms_fallback(ctx, dst, ggml_cuda_flash_attn_ext);
            return;
        }
        if (!seal_keep_emu && ggml_cuda_ink_sj_d128_try(ctx, dst)) { // [INKPREFILL] packed D128 heads at D 128 (inksjd128.cu, GGML_CUDA_INK_SJ_D128=0 off)
            return;
        }
        // INKKV (ggml-inksj.h): pair-packed Inkling prefill at D 128 (un-rotated Q in, un-rotated output out); runs where
        // the INKPREFILL D128 path above declines the node
        if (!seal_keep_emu && ggml_cuda_flash_attn_ext_sj_kvarn_inksj_prefill(ctx, dst)) {
            return;
        }
        // [WSTABLEFIX] GGML_CUDA_WSTABLE bit 16 (off by default): width-stable far attention before the 9..64-row
        // branches below and before the separate-pass rotation split, so a fused-rotation node (INKKV v2 far node, with
        // its LSE output) runs as the <= 8-row decode launches a narrow verify runs; returns false at once with the flag off
        if (!seal_keep_emu && ggml_cuda_wstable_farattn_try(ctx, dst, ggml_cuda_fattn_sj_kvarn_rot_in_kernel)) {
            return;
        }
        if (ggml_cuda_fattn_sj_kvarn_rot(dst) && !ggml_cuda_fattn_sj_kvarn_rot_in_kernel(ctx, dst)) {
            // separate passes around this same dispatch, on a copy of the node without the flag
            ggml_cuda_flash_attn_ext_sj_kvarn_rot_unfused(ctx, dst, ggml_cuda_flash_attn_ext);
            return;
        }
        // R4-M5: Trigger generalized Stage 3 ahead-staging after EVERY SJ-KVaRN decode attention
        // (128-cell low-bit pages, 16-cell scalar strips, and 4-cell QSA pages)!
        struct kv_tier_ahead_scope {
            ggml_backend_cuda_context & ctx;
            const ggml_tensor * dst;
            ~kv_tier_ahead_scope() { ggml_cuda_kv_tier_page_ahead(ctx, dst); }
        } kv_tier_ahead_guard{ctx, dst};
        ggml_cuda_qsa_clock_prepare(ctx, dst);
        // 4/4 token-axis trellis4 body (I16 under an explicit nonzero GGML_SJKVARN_TRELLIS_TOKENS; the low-bit token-axis default does not apply to 4/4): the low-bit tile loader
        if (ggml_get_op_params_i32(dst,5) != ((4 << 8) | 4) || (ggml_get_op_params_i32(dst,7) == GGML_TYPE_I16 && ggml_sj_kvarn::trellis3::tokens4())) {
            if (seal_keep_emu) {
                GGML_ABORT("SEALTOP5 phase-1 EMU supports 4/4 scalar SJ-KVaRN bodies only");
            }
            ggml_cuda_lsa_page_prepare(ctx, dst); // LLAMA_LSA_RESIDENT record pages only (no-op otherwise)
            ggml_cuda_fattn_sj_kvarn_q5g6_refuse(dst, "the low-bit kernels");
            ggml_cuda_flash_attn_sj_kvarn_lowbits(ctx,dst);
            ggml_cuda_lsa_page_ahead(ctx, dst); // GGML_CUDA_LSA_STAGE_AHEAD (no-op unless record pages + stage)
            return;
        }
        if (seal_keep_emu && ggml_cuda_flash_attn_ext_sj_kvarn_seal_keep_emu(ctx, dst)) {
            return;
        }
        if (ggml_cuda_fattn_sj_kvarn_q5g6_set() && !ggml_cuda_flash_attn_ext_sj_kvarn_direct_supported(dst)) {
            ggml_cuda_fattn_sj_kvarn_q5g6_refuse(dst, "the 4/4 tile loader");
        }
        if (dst->src[0]->ne[0] == 512) {
            if (ggml_cuda_flash_attn_ext_sj_pf512(ctx, dst)) {
                return; // [SJPF512] LLAMA_SJ_PF512=1: expand once per ubatch, then the plain f16 D 512 route
            }
            ggml_cuda_flash_attn_ext_mma_sj_kvarn_switch_ncols2<512, 512>(ctx, dst);
            return;
        }
        // fork: compact only the main model's sparse scalar4/4 verify rows; default dispatch stays unchanged.
        if (ggml_cuda_flash_attn_ext_sj_kvarn_compact(ctx, dst, ggml_cuda_flash_attn_ext_mma_sj_kvarn_switch_ncols2<256, 256>)) {
            return;
        }
        if (ggml_cuda_fattn_sj_kvarn_compact16(dst)) {
            ggml_cuda_flash_attn_ext_sj_kvarn_direct(ctx, dst); // [DSPINE4 VERIFY16] one pass at 9..16 rows
            return;
        }
        if (ggml_cuda_flash_attn_ext_sj_kvarn_v16_supported(dst)) {
            ggml_cuda_flash_attn_ext_sj_kvarn_v16(ctx, dst);
            return;
        }
        if (ggml_cuda_flash_attn_ext_sj_kvarn_v78_supported(dst)) {
            ggml_cuda_flash_attn_ext_sj_kvarn_v78(ctx, dst);
            return;
        }
        if (ggml_cuda_flash_attn_ext_sj_kvarn_w8_supported(dst)) {
            ggml_cuda_flash_attn_ext_sj_kvarn_w8(ctx, dst);
            return;
        }
        if (!ggml_cuda_fattn_sj_kvarn_rot(dst) && dst->src[0]->ne[1] >= 9 && dst->src[0]->ne[1] <= 32 &&
                ggml_cuda_fattn_sj_kvarn_gqa16h_try(ctx, dst, ggml_flash_attn_ext_sj_half(dst))) {
            return;
        }
        if (ggml_cuda_fattn_sj_kvarn_rowsplit(dst)) {
            ggml_cuda_fattn_sj_kvarn_rowsplit_run(ctx, dst);
            return;
        }
        ggml_cuda_flash_attn_ext_mma_sj_kvarn_switch_ncols2<256, 256>(ctx, dst);
        return;
    }

    // fork (INKATTN-RAG): ragged multi-stream window attention (Q ne[3]==1, K/V ne[3]>1, GGML_CUDA_INKATTN_RAG=1)
    if (dst->src[0]->ne[3] == 1 && dst->src[1]->ne[3] > 1) {
        if (ggml_cuda_inkattn_rag_try(ctx, dst)) {
            return;
        }
        GGML_ASSERT(false && "ragged multi-plane FLASH_ATTN_EXT node refused by INKATTN-RAG");
    }

    if (ggml_cuda_wstable_winattn_try(ctx, dst)) {
        return;
    }

    // fork (INKATTN): GQA-grouped tensor-core decode for D 128 F16 K/V, g*T <= 16 (GGML_CUDA_INKATTN=0 = off)
    if (ggml_cuda_inkattn_try(ctx, dst)) {
        return;
    }

    // SM 8.6 Tensor Core Q8_0 / Q4_0 KV decode attention (heads of 128 and 256, GGML_CUDA_FATTN_Q8_TC=0 off)
    if ((dst->src[1]->type == GGML_TYPE_Q8_0 && ggml_cuda_amp_attn_try(ctx, dst)) || ggml_cuda_fattn_q8_tc_try(ctx, dst)) {
        return;
    }

    // Direct Ampere+ Tensor Core Q8_0 / Q4_0 KV verify attention (D=128, T <= 32, arbitrary GQA, GGML_CUDA_FATTN_Q8_VERIFY=0 off)
    if (ggml_cuda_fattn_q8_verify_try(ctx, dst)) {
        return;
    }

    // fork (LSA compensation, opt-in): an LSE output (src[9]) is written only by the parallel-block combine of the
    // generic kernels, the MMA stream-k uniform fixup, or i8qk when GGML_CUDA_FA_I8QK_EXT=1
    if (ggml_flash_attn_ext_get_lse(dst) != nullptr) {
        if (ggml_cuda_fattn_i8qk_ext_enabled() && ggml_cuda_flash_attn_ext_i8qk_route(ctx, dst)) {
            return;
        }
        const best_fattn_kernel k = ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst);
        GGML_ASSERT(k != BEST_FATTN_KERNEL_NONE);
        // MMA f16 with the stream-k uniform fixup writing the LSE (INKREL 32K gate: within the batch-split rounding
        // floor, prefill faster than tile); GGML_CUDA_FA_LSE_MMA=0 restores the tile route
        static const bool lse_mma = [] { const char * e = getenv("GGML_CUDA_FA_LSE_MMA"); return !(e && *e) || atoi(e) != 0; }();
        if (k == BEST_FATTN_KERNEL_VEC) {
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
        } else if (k == BEST_FATTN_KERNEL_MMA_F16 && lse_mma) {
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
        } else {
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
        }
        return;
    }

    if (ggml_cuda_flash_attn_ext_fused(&ctx, dst, ggml_cuda_get_device())) {
        return;
    }

    if (ggml_cuda_flash_attn_ext_i8qk_route(ctx, dst)) {
        return;
    }

    // [#22/#29] bounded f16 prefill: the plan the allocator sized this op's reservation with
    {
        const ggml_cuda_fattn_bounded_plan bounded = ggml_cuda_fattn_bounded_prefill_plan(ggml_cuda_get_device(), dst);
        if (bounded.heads > 0) {
            ggml_cuda_flash_attn_ext_bounded_prefill(ctx, dst, bounded);
            return;
        }
    }

    // [UNION-SFA] Opt-in (GGML_CUDA_UNION_SFA=1, default OFF): union block-list sparse attention
    // across N in [2..4] contiguous same-sequence verify rows (D=256 F16 KV, Ampere sm_80+).
    if (ggml_cuda_union_sfa_try(ctx, dst)) {
        return;
    }

    // prompt batches, F16 K/V, Ampere (GGML_CUDA_AMP_FA=0 off)
    if (ggml_cuda_amp_fa_try(ctx, dst)) {
        return;
    }

    // one query token, F16 K/V, head size 64 or 128, Ampere (GGML_CUDA_AMP_ATTN=0 off)
    if (ggml_cuda_amp_attn_try(ctx, dst)) {
        return;
    }

    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    if (ggml_flash_attn_ext_is_kqpos(dst)) {
        ggml_tensor tab, node;
        ggml_cuda_fattn_kqpos_node(dst, tab, node);
        return dst->src[0]->ne[1] <= 65535 && ggml_cuda_flash_attn_ext_supported(device, &node);
    }
    if (dst->src[0] && dst->src[1] && dst->src[0]->ne[3] == 1 && dst->src[1]->ne[3] > 1) {
        return ggml_cuda_inkattn_rag_supported(device, dst) || ggml_cuda_inkattn_ragrel_supported(device, dst);
    }
    if (ggml_flash_attn_ext_is_inkrel(dst)) {
        if (ggml_cuda_inkgqa_inkrel_supported(device, dst)) { // [INKGQA] inkgqa.cu
            return true;
        }
        return !ggml_flash_attn_ext_is_inkrel_factor(dst) &&
            (ggml_cuda_inkfa_supported(device, dst) || ggml_cuda_inkattn_supported(device, dst)); // [INKPREFILL] inkfa.cu
    }
    if (ggml_flash_attn_ext_get_kv_rows(dst) != nullptr) {
        if (ggml_cuda_q4_sjqsa_fused_supported(device, dst)) {
            return true;
        }
        if (ggml_cuda_q4p_qsa_fattn_supported(device, dst)) {
            return true;
        }
        if (dst->src[6] != nullptr) {
            return ggml_cuda_flash_attn_ext_sj_kvarn_rows_supported(device, dst);
        }
        if (!ggml_cuda_fattn_kv_rows_route_ok(dst)) {
            return false;
        }
        if (ggml_cuda_fattn_mask_is_packed(dst) && !ggml_cuda_fattn_mask_packed_native(dst)) {
            ggml_tensor m2;
            ggml_cuda_fattn_mask_f16_desc(dst->src[3], m2);
            ggml_tensor d2 = *dst;
            d2.src[3] = &m2;
            return ggml_cuda_flash_attn_ext_supported(device, &d2);
        }
        return ggml_cuda_flash_attn_ext_fused(nullptr, const_cast<ggml_tensor *>(dst), device) ||
            ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
    }
    if (dst->src[3] && dst->src[3]->type == GGML_TYPE_I64) {
        return ggml_cuda_fattn_prefix_supported(device, dst);
    }
    if (ggml_cuda_fattn_mask_is_packed(dst)) {
        // [#175] the packed mask runs wherever its f16 expansion does (no ALiBi: ggml_flash_attn_ext asserts it)
        ggml_tensor m2;
        ggml_cuda_fattn_mask_f16_desc(dst->src[3], m2);
        ggml_tensor d2 = *dst;
        d2.src[3] = &m2;
        if (dst->src[6] != nullptr && ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0) {
            if (dst->src[3]->ne[0]*32 < ggml_get_op_params_i32(dst, 6) || m2.ne[1] > 65535) {
                return false;
            }
            const int cc = ggml_cuda_info().devices[device].cc;
            return ggml_cuda_fattn_sj_kvarn_ms_fallback_supported(cc, &d2, ggml_cuda_flash_attn_ext_sj_kvarn_supported);
        }
        return ggml_cuda_flash_attn_ext_supported(device, &d2);
    }
    if (dst->src[6] != NULL) {
        // SJ-KVaRN region attention: only the dedicated MMA path (fattn-mma-sjkvarn.cuh) serves it
        const int cc = ggml_cuda_info().devices[device].cc;
        if (ggml_flash_attn_ext_get_sj_kvarn_streams(dst, nullptr, 0) > 0) {
            if (ggml_cuda_fattn_sj_kvarn_ms_supported(device, dst)) {
                return true;
            }
            if (ggml_cuda_fattn_sj_kvarn_msf_supported(device, dst)) {
                return true;
            }
            return ggml_cuda_fattn_sj_kvarn_ms_fallback_supported(cc, dst, ggml_cuda_flash_attn_ext_sj_kvarn_supported);
        }
        return ggml_cuda_flash_attn_ext_sj_kvarn_supported(cc, dst);
    }
    // one query token on a latent KV head: that launch reads V by itself for any number of query heads
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE || ggml_cuda_amp_attn_mla_fits(device, dst);
}

namespace {

std::atomic<int> g_sj_wavefill_override{-1};

struct sj_fattn_occ_key {
    int          device;
    const void * kernel;
    int          nthreads;
    size_t       nbytes_shared;

    bool operator==(const sj_fattn_occ_key & o) const {
        return device == o.device && kernel == o.kernel && nthreads == o.nthreads && nbytes_shared == o.nbytes_shared;
    }
};

struct sj_fattn_occ_hash {
    size_t operator()(const sj_fattn_occ_key & k) const {
        size_t h = std::hash<const void *>{}(k.kernel);
        h ^= std::hash<int>{}(k.device)          + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<int>{}(k.nthreads)        + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= std::hash<size_t>{}(k.nbytes_shared) + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

} // namespace

extern "C" int ggml_backend_cuda_set_sj_wavefill(int mode) {
    const int norm = mode < 0 ? -1 : (mode > 0 ? 1 : 0);
    return g_sj_wavefill_override.exchange(norm, std::memory_order_relaxed);
}

bool ggml_cuda_sj_wavefill_enabled() {
    const int ov = g_sj_wavefill_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    const char * e = getenv("GGML_CUDA_SJ_WAVEFILL");
    return e != nullptr && *e != '\0' && atoi(e) != 0;
}

int ggml_cuda_fattn_cached_occupancy(int device, const void * kernel, int nthreads, size_t nbytes_shared) {
    static std::mutex mtx;
    static std::unordered_map<sj_fattn_occ_key, int, sj_fattn_occ_hash> cache;
    const sj_fattn_occ_key key { device, kernel, nthreads, nbytes_shared };
    {
        std::lock_guard<std::mutex> lock(mtx);
        auto it = cache.find(key);
        if (it != cache.end()) {
            return it->second;
        }
    }
    int blocks = 0;
    const int prev_dev = ggml_cuda_get_device();
    if (prev_dev != device) {
        ggml_cuda_set_device(device);
    }
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, nthreads, nbytes_shared));
    if (prev_dev != device) {
        ggml_cuda_set_device(prev_dev);
    }
    {
        std::lock_guard<std::mutex> lock(mtx);
        cache[key] = blocks;
    }
    return blocks;
}

void ggml_cuda_sj_wavefill_log_once(
        const char * kernel_name, int tiles, int splits_before, int splits_after,
        double waves_before, double waves_after) {
    if (splits_before == splits_after) {
        return;
    }
    static std::mutex mtx;
    static std::vector<std::pair<std::string, int>> seen;
    const std::string kname = kernel_name ? kernel_name : "unknown";
    {
        std::lock_guard<std::mutex> lock(mtx);
        for (const auto & entry : seen) {
            if (entry.second == tiles && entry.first == kname) {
                return;
            }
        }
        seen.emplace_back(kname, tiles);
    }
    GGML_LOG_WARN("[SJ-WAVEFILL] kernel %s tiles %d splits %d -> %d (waves %.2f -> %.2f)\n",
                  kname.c_str(), tiles, splits_before, splits_after, waves_before, waves_after);
}
