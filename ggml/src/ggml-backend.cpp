// Note: porting this file to C++ is a work in progress

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-fa-mask.h"
#include "ggml-impl.h"
#include "ggml-host-ram.h"
#include "ggml-backend-moe-cache.h"
#include "ggml-backend-bookkeep.h"
#include "ggml-moe-onegraph.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

// MoE expert cache providers, keyed by backend registration object. Multiple
// backends (CUDA, Metal, Vulkan, HIP) can register; each scheduler picks the
// provider that owns a device in its backend set.
static std::mutex g_moe_cache_registry_mu;
static std::vector<ggml_moe_cache_api> g_moe_cache_providers;

void ggml_moe_cache_register(const ggml_moe_cache_api * api) {
    if (!api || !api->owner || !api->session_create || !api->session_destroy ||
        !api->session_enter || !api->session_leave) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    for (ggml_moe_cache_api & existing : g_moe_cache_providers) {
        if (existing.owner == api->owner) {
            existing = *api; // refresh: a rebuilt library re-registers
            return;
        }
    }
    g_moe_cache_providers.push_back(*api);
}

void ggml_moe_cache_unregister(const void * owner) {
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    g_moe_cache_providers.erase(
        std::remove_if(g_moe_cache_providers.begin(), g_moe_cache_providers.end(),
            [owner](const ggml_moe_cache_api & api) { return api.owner == owner; }),
        g_moe_cache_providers.end());
}

ggml_moe_cache_api ggml_moe_cache_get(const void * owner) {
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    for (const ggml_moe_cache_api & api : g_moe_cache_providers) {
        if (api.owner == owner) {
            return api;
        }
    }
    return ggml_moe_cache_api{};
}

// The provider table the current thread is executing under. Set by the
// scheduler scope while a graph with a cache session runs; the CPU backend
// reads it to reach the session's provider callbacks.
static thread_local ggml_moe_cache_api t_moe_cache_active;

// Expert keep policy active on this thread (#215/#217), set by the scheduler scope.
struct ggml_moe_expert_keep_policy {
    int32_t         keep_default = -1;
    const int32_t * keep_layer   = nullptr;
    int32_t         n_layer      = 0;
};
static thread_local ggml_moe_expert_keep_policy t_moe_expert_keep;

int32_t ggml_moe_cache_expert_keep(const char * tensor_name) {
    const ggml_moe_expert_keep_policy & policy = t_moe_expert_keep;
    if (policy.keep_default < 0 && policy.n_layer <= 0) {
        return -1;
    }
    int layer = -1;
    if (tensor_name && strncmp(tensor_name, "blk.", 4) == 0) {
        const char * p = tensor_name + 4;
        if (*p >= '0' && *p <= '9') {
            long value = 0;
            while (*p >= '0' && *p <= '9' && value < 1000000) {
                value = value*10 + (*p - '0');
                p++;
            }
            if (*p == '.') {
                layer = (int) value;
            }
        }
    }
    if (layer < 0) {
        return -1;
    }
    if (layer < policy.n_layer && policy.keep_layer) {
        return policy.keep_layer[layer] < 0 ? -1 : policy.keep_layer[layer];
    }
    return policy.keep_default < 0 ? -1 : policy.keep_default;
}

ggml_moe_cache_api ggml_moe_cache_active(void) {
    if (t_moe_cache_active.owner) {
        return t_moe_cache_active;
    }
    // Direct CPU users outside a scheduler scope fall back to the first
    // registered provider.
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    for (const ggml_moe_cache_api & api : g_moe_cache_providers) {
        if (api.session_create && api.session_destroy) {
            return api;
        }
    }
    return ggml_moe_cache_api{};
}

static std::atomic<size_t> g_moe_resident_count{0};
bool ggml_moe_cache_has_residents(void) { return g_moe_resident_count.load(std::memory_order_acquire) != 0; }
void ggml_moe_cache_resident_notify(bool created) {
    if (created) { g_moe_resident_count.fetch_add(1, std::memory_order_release); }
    else { g_moe_resident_count.fetch_sub(1, std::memory_order_release); }
}

// fork: restoration cannot depend on the scheduler's active or suspended session.
void ggml_moe_cache_host_restore(const void * data, size_t size) {
    if (!data || !size || !ggml_moe_cache_has_residents()) { return; }
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    for (const auto & api : g_moe_cache_providers) {
        if (api.host_restore && !api.host_restore(data, size)) {
            GGML_ABORT("cannot restore permanent expert host bytes");
        }
    }
}

static std::vector<ggml_moe_bank_hole> g_moe_bank_holes;

void ggml_moe_bank_holes_set(const ggml_moe_bank_hole * holes, size_t n) {
    g_moe_bank_holes.assign(holes, holes + n);
    std::sort(g_moe_bank_holes.begin(), g_moe_bank_holes.end(),
            [](const ggml_moe_bank_hole & a, const ggml_moe_bank_hole & b) { return a.begin < b.begin; });
}

const ggml_moe_bank_hole * ggml_moe_bank_holes(size_t * n) {
    *n = g_moe_bank_holes.size();
    return g_moe_bank_holes.empty() ? nullptr : g_moe_bank_holes.data();
}

bool ggml_moe_cache_resident_copy(ggml_backend_t backend, struct ggml_tensor * dst, size_t offset, const void * host, size_t size) {
    // fork: prompt loans retain runtime slots without a permanent resident allocation.
    static const bool keep_prompt = [] {
        const char * e = getenv("LLAMA_PP_KEEP_EXPERTS");
        return e && strcmp(e, "1") == 0;
    }();
    if (!keep_prompt && !ggml_moe_cache_has_residents() && g_moe_bank_holes.empty()) { return false; }
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    for (const auto & api : g_moe_cache_providers) {
        if (api.resident_copy && api.resident_copy(backend, dst, offset, host, size)) { return true; }
    }
    return false;
}

const void * ggml_moe_cache_resident_lookup(const void * data, size_t size, ggml_backend_dev_t device) {
    if (!data || !size || !device || !ggml_moe_cache_has_residents()) { return nullptr; }
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    for (const auto & api : g_moe_cache_providers) {
        if (api.resident_lookup) {
            const void * result = api.resident_lookup(data, size, device);
            if (result) { return result; }
        }
    }
    return nullptr;
}

// Providers whose backend owns at least one device in the scheduler set, in
// registration order. Returns copies: the scheduler keeps the selected copy
// with its session so later registration changes cannot alter the callbacks.
static std::vector<ggml_moe_cache_api> ggml_moe_cache_provider_candidates(
        void * const * backends, int n_backends) {
    std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
    std::vector<ggml_moe_cache_api> result;
    for (const ggml_moe_cache_api & api : g_moe_cache_providers) {
        if (!api.session_create || !api.session_destroy ||
            !api.session_enter || !api.session_leave) {
            continue;
        }
        for (int b = 0; b < n_backends; b++) {
            ggml_backend_dev_t device = ggml_backend_get_device((ggml_backend_t) backends[b]);
            if (device && (const void *) ggml_backend_dev_backend_reg(device) == api.owner) {
                result.push_back(api);
                break;
            }
        }
    }
    return result;
}

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <mutex>
#include <unordered_map>
#include <string>
#include <unordered_set>
#include <vector>

#ifdef __APPLE__
#include <sys/types.h>
#include <sys/sysctl.h>
#endif


// backend buffer type

const char * ggml_backend_buft_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_name(buft);
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_ASSERT(buft);
    if (size == 0) {
        // return a dummy buffer for zero-sized allocations
        return ggml_backend_buffer_init(buft, {}, NULL, 0);
    }
    return buft->iface.alloc_buffer(buft, size);
}

// shared planning logic for allocating a list of tensors into one or more buffers of the given type
struct ggml_backend_buft_alloc_buffer_n_plan_item {
    size_t size;  // total bytes for this buffer
    int    first; // first tensor index (inclusive)
    int    last;  // last tensor index (exclusive)
};

using ggml_backend_buft_alloc_buffer_n_plan_t = std::vector<ggml_backend_buft_alloc_buffer_n_plan_item>;

static ggml_backend_buft_alloc_buffer_n_plan_t ggml_backend_buft_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_buft_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = ggml_backend_buft_get_max_size(buft);

    size_t cur_buf_size = 0;
    int    first        = 0;

    for (int i = 0; i < n_tensors; i++) {
        size_t this_size = 0;
        struct ggml_tensor * t = tensors[i];
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        // flush the current buffer if adding this tensor would exceed max_size
        if (this_size > 0 && cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            plan.push_back({ cur_buf_size, first, i });
            cur_buf_size = this_size;
            first        = i;
        } else {
            cur_buf_size += this_size;
        }
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, first, n_tensors });
    }

    return plan;
}

// default implementation of alloc_buffer_n
// allocates tensors from a list into one or more buffers of the given type
static ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        // allocate tensors in the current buffer
        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    // view of a pre-allocated tensor
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

// default implementation of get_alloc_size_n
// returns the total size that alloc_buffer_n_default would allocate for the given tensors
static size_t ggml_backend_buft_get_alloc_size_n_default(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_buft_alloc_buffer_n_plan_t plan = ggml_backend_buft_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const ggml_backend_buft_alloc_buffer_n_plan_item & item : plan) {
        total += item.size;
    }
    return total;
}

ggml_backend_buffer_t ggml_backend_buft_alloc_buffer_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.alloc_buffer_n) {
        return buft->iface.alloc_buffer_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_alloc_buffer_n_default(buft, tensors, n_tensors);
}

size_t ggml_backend_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->iface.get_alignment(buft);
}

size_t ggml_backend_buft_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    // get_max_size is optional, defaults to SIZE_MAX
    if (buft->iface.get_max_size) {
        return buft->iface.get_max_size(buft);
    }
    return SIZE_MAX;
}

size_t ggml_backend_buft_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * tensor) {
    GGML_ASSERT(buft);
    // get_alloc_size is optional, defaults to ggml_nbytes
    if (buft->iface.get_alloc_size) {
        size_t size = buft->iface.get_alloc_size(buft, tensor);
        assert(size >= ggml_nbytes(tensor));

        // [TAG_ALLOC_SIZE_EXPAND]
        // if you hit this assert, update ggml_backend_op_alloc_size_may_expand() accordingly
        GGML_ASSERT(size <= ggml_nbytes(tensor) ||
                    ggml_op_is_empty(tensor->op) ||
                    ggml_is_quantized(tensor->type) || // [TAG_ALLOC_SIZE_EXPAND]
                    ggml_op_alloc_size_may_expand(tensor->op));

        return size;
    }
    return ggml_nbytes(tensor);
}

size_t ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    GGML_ASSERT(buft);
    if (buft->iface.get_alloc_size_n) {
        return buft->iface.get_alloc_size_n(buft, tensors, n_tensors);
    }
    return ggml_backend_buft_get_alloc_size_n_default(buft, tensors, n_tensors);
}

bool ggml_backend_buft_is_host(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    if (buft->iface.is_host) {
        return buft->iface.is_host(buft);
    }
    return false;
}

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(buft);
    return buft->device;
}

static void ggml_backend_moe_cache_invalidate_buffer(
        ggml_backend_buffer_t buffer, const void * address, size_t size) {
    if (!buffer || !address || size == 0 ||
        buffer->usage != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        !ggml_backend_buffer_is_host(buffer)) {
        return;
    }
    // Each registered provider invalidates its own sessions.
    std::vector<ggml_moe_cache_api> providers;
    {
        std::lock_guard<std::mutex> lock(g_moe_cache_registry_mu);
        providers = g_moe_cache_providers;
    }
    for (const ggml_moe_cache_api & api : providers) {
        if (api.invalidate) {
            api.invalidate(address, size);
        }
    }
}

// backend buffer

ggml_backend_buffer_t ggml_backend_buffer_init(
               ggml_backend_buffer_type_t buft,
        struct ggml_backend_buffer_i      iface,
               void *                     context,
               size_t                     size) {
    ggml_backend_buffer_t buffer = new ggml_backend_buffer {
        /* .interface = */ iface,
        /* .buft      = */ buft,
        /* .context   = */ context,
        /* .size      = */ size,
        /* .usage     = */ GGML_BACKEND_BUFFER_USAGE_ANY
    };

    return buffer;
}

const char * ggml_backend_buffer_name(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_name(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_free(ggml_backend_buffer_t buffer) {
    if (buffer == NULL) {
        return;
    }

    // Host weight buffers can back queued cache-fill jobs.
    if (buffer->iface.get_base) {
        void * base = ggml_backend_buffer_get_base(buffer);
        if (base) {
            ggml_backend_moe_cache_invalidate_buffer(
                    buffer, base, ggml_backend_buffer_get_size(buffer));
        }
    }

    if (buffer->iface.free_buffer != NULL) {
        buffer->iface.free_buffer(buffer);
    }
    delete buffer;
}

size_t ggml_backend_buffer_get_size(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->size;
}

void * ggml_backend_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    // get_base is optional if the buffer is zero-sized
    if (!ggml_backend_buffer_is_meta(buffer) && buffer->size == 0) {
        return NULL;
    }

    // FIXME JG: a multi_buffer has a non-zero size, according to the above comment get_base is not optional,
    //     I don't know whether the above comment is correct
    if (!buffer->iface.get_base) {
        return NULL;
    }

    void * base = buffer->iface.get_base(buffer);

    GGML_ASSERT(base != NULL && "backend buffer base cannot be NULL");

    return base;
}

enum ggml_status ggml_backend_buffer_init_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor) {
    GGML_ASSERT(buffer);
    // init_tensor is optional
    if (buffer->iface.init_tensor) {
        return buffer->iface.init_tensor(buffer, tensor);
    }
    return GGML_STATUS_SUCCESS;
}

void ggml_backend_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    // clear is optional if the buffer is zero-sized
    if (buffer->size == 0) {
        return;
    }

    if (buffer->iface.get_base) {
        ggml_backend_moe_cache_invalidate_buffer(
                buffer, ggml_backend_buffer_get_base(buffer), buffer->size);
    }
    buffer->iface.clear(buffer, value);
}

size_t ggml_backend_buffer_get_alignment(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_max_size(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_get_max_size(ggml_backend_buffer_get_type(buffer));
}

size_t ggml_backend_buffer_get_alloc_size(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor) {
    return ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(buffer), tensor);
}

bool ggml_backend_buffer_is_host(ggml_backend_buffer_t buffer) {
    return ggml_backend_buft_is_host(ggml_backend_buffer_get_type(buffer));
}

void ggml_backend_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    if (usage != buffer->usage && buffer->iface.get_base) {
        ggml_backend_moe_cache_invalidate_buffer(
                buffer, ggml_backend_buffer_get_base(buffer), buffer->size);
    }
    buffer->usage = usage;

    // FIXME: add a generic callback to the buffer interface
    if (ggml_backend_buffer_is_multi_buffer(buffer)) {
        ggml_backend_multi_buffer_set_usage(buffer, usage);
    } else if (ggml_backend_buffer_is_meta(buffer)) {
        ggml_backend_meta_buffer_set_usage(buffer, usage);
    }
}

enum ggml_backend_buffer_usage ggml_backend_buffer_get_usage(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->usage;
}

ggml_backend_buffer_type_t ggml_backend_buffer_get_type(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->buft;
}

void ggml_backend_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    if (buffer->iface.reset) {
        if (buffer->iface.get_base) {
            ggml_backend_moe_cache_invalidate_buffer(
                    buffer, ggml_backend_buffer_get_base(buffer), buffer->size);
        }
        buffer->iface.reset(buffer);
    }
}

struct ggml_backend_buffer_view_context {
    ggml_backend_buffer_t parent;
    size_t offset;
};

static void ggml_backend_buffer_view_free(ggml_backend_buffer_t buffer) {
    delete static_cast<ggml_backend_buffer_view_context *>(buffer->context);
}

static void * ggml_backend_buffer_view_base(ggml_backend_buffer_t buffer) {
    auto * ctx = static_cast<ggml_backend_buffer_view_context *>(buffer->context);
    return static_cast<char *>(ggml_backend_buffer_get_base(ctx->parent)) + ctx->offset;
}

static ggml_status ggml_backend_buffer_view_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto * ctx = static_cast<ggml_backend_buffer_view_context *>(buffer->context);
    // Backend kernels need the parent's buffer context, including device and tensor metadata.
    tensor->buffer = ctx->parent;
    return ggml_backend_buffer_init_tensor(ctx->parent, tensor);
}

static void ggml_backend_buffer_view_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * ctx = static_cast<ggml_backend_buffer_view_context *>(buffer->context);
    ggml_tensor tensor = {};
    tensor.type = GGML_TYPE_I8;
    tensor.ne[0] = buffer->size;
    tensor.nb[0] = 1;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        tensor.ne[i] = 1;
        tensor.nb[i] = buffer->size;
    }
    tensor.data = ggml_backend_buffer_view_base(buffer);
    tensor.buffer = ctx->parent;
    ctx->parent->iface.memset_tensor(ctx->parent, &tensor, value, 0, buffer->size);
}

ggml_backend_buffer_t ggml_backend_buffer_view(ggml_backend_buffer_t parent, size_t offset, size_t size) {
    if (!parent || offset > parent->size || size > parent->size - offset || size > INT64_MAX ||
            !parent->iface.get_base || !parent->iface.memset_tensor || ggml_backend_buffer_is_meta(parent)) {
        return nullptr;
    }
    void * base = ggml_backend_buffer_get_base(parent);
    const size_t alignment = ggml_backend_buffer_get_alignment(parent);
    if (!base || (reinterpret_cast<uintptr_t>(base) + offset) % alignment != 0) {
        return nullptr;
    }
    ggml_backend_buffer_i iface = {};
    iface.free_buffer = ggml_backend_buffer_view_free;
    iface.get_base = ggml_backend_buffer_view_base;
    iface.init_tensor = ggml_backend_buffer_view_init_tensor;
    iface.clear = ggml_backend_buffer_view_clear;
    auto * ctx = new ggml_backend_buffer_view_context{parent, offset};
    return ggml_backend_buffer_init(parent->buft, iface, ctx, size);
}

bool ggml_backend_buffer_copy_tensor(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_moe_cache_host_restore(src->data, ggml_nbytes(src));
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (dst_buf->iface.cpy_tensor) {
        ggml_backend_moe_cache_invalidate_buffer(
                dst_buf, dst->data, ggml_nbytes(dst));
        return dst_buf->iface.cpy_tensor(dst_buf, src, dst);
    }
    return false;
}

// backend

ggml_guid_t ggml_backend_guid(ggml_backend_t backend) {
    if (backend == NULL) {
        return NULL;
    }
    return backend->guid;
}

const char * ggml_backend_name(ggml_backend_t backend) {
    if (backend == NULL) {
        return "NULL";
    }
    return backend->iface.get_name(backend);
}

void ggml_backend_free(ggml_backend_t backend) {
    if (backend == NULL) {
        return;
    }

    backend->iface.free(backend);
}

ggml_backend_buffer_type_t ggml_backend_get_default_buffer_type(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_buffer_type(backend->device);
}

ggml_backend_buffer_t ggml_backend_alloc_buffer(ggml_backend_t backend, size_t size) {
    return ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(backend), size);
}

size_t ggml_backend_get_alignment(ggml_backend_t backend) {
    return ggml_backend_buft_get_alignment(ggml_backend_get_default_buffer_type(backend));
}

size_t ggml_backend_get_max_size(ggml_backend_t backend) {
    return ggml_backend_buft_get_max_size(ggml_backend_get_default_buffer_type(backend));
}

template <typename cb_get_buffer>
static void ggml_backend_tensor_buft_groups(size_t n_tensors, cb_get_buffer && get_buffer, std::vector<std::vector<size_t>> & groups) {
    std::unordered_map<ggml_backend_buffer_type_t, size_t> buft_idx;
    groups.clear();
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t buf = get_buffer(i);
        auto it = buft_idx.find(buf->buft);
        if (it == buft_idx.end()) {
            buft_idx[buf->buft] = groups.size();
            groups.emplace_back();
        }
        groups[buft_idx[buf->buft]].push_back(i);
    }
}

static bool ggml_backend_tensor_batch_is_2d(
        const struct ggml_tensor * const * tensors,
        const size_t * offsets,
        const size_t * sizes,
        const size_t * data_offsets,
        size_t n_tensors,
        size_t * base_offset,
        size_t * size,
        size_t * stride_tensor,
        size_t * stride_data) {
    if (n_tensors <= 1) {
        return false;
    }

    const struct ggml_tensor * tensor = tensors[0];
    const size_t size0 = sizes[0];

    if (size0 == 0 || offsets[1] < offsets[0] || data_offsets[1] < data_offsets[0]) {
        return false;
    }

    const size_t stride_tensor0 = offsets[1] - offsets[0];
    const size_t stride_data0   = data_offsets[1] - data_offsets[0];

    for (size_t i = 1; i < n_tensors; i++) {
        if (tensors[i] != tensor || sizes[i] != size0) {
            return false;
        }
        if (offsets[i] != offsets[0] + i*stride_tensor0 || data_offsets[i] != data_offsets[0] + i*stride_data0) {
            return false;
        }
    }

    *base_offset   = offsets[0];
    *size          = size0;
    *stride_tensor = stride_tensor0;
    *stride_data   = stride_data0;

    return true;
}

void ggml_backend_tensor_set_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset && "tensor write out of bounds");

    if (backend->iface.set_tensor_async == NULL) {
        ggml_moe_cache_host_restore(data, size);
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(tensor, data, offset, size);
    } else {
        ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        ggml_backend_moe_cache_invalidate_buffer(
                buf, (const char *) tensor->data + offset, size);
        // fork: copy permanent bytes without repopulating released host pages.
        const char * resident_upload = getenv("GGML_MOE_RESIDENT_UPLOAD");
        if (resident_upload && strcmp(resident_upload, "1") == 0 &&
                ggml_moe_cache_resident_copy(backend, tensor, offset, data, size)) {
            return;
        }
        ggml_moe_cache_host_restore(data, size);
        backend->iface.set_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_get_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_moe_cache_host_restore((const char *) tensor->data + offset, size);
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    if (backend->iface.get_tensor_async == NULL) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_get(tensor, data, offset, size);
    } else {
        backend->iface.get_tensor_async(backend, tensor, data, offset, size);
    }
}

void ggml_backend_tensor_set_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (ggml_moe_cache_has_residents()) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_moe_cache_host_restore((const char *) data + i * stride_data, size);
        }
    }

    if (n_copies <= 1 || backend->iface.set_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set_async(backend, tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    ggml_backend_moe_cache_invalidate_buffer(
            buf, (const char *) tensor->data + offset,
            (n_copies - 1)*stride_tensor + size);
    backend->iface.set_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(backend);
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");

    if (ggml_moe_cache_has_residents()) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_moe_cache_host_restore((const char *) tensor->data + offset + i * stride_tensor, size);
        }
    }

    if (n_copies <= 1 || backend->iface.get_tensor_2d_async == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get_async(backend, tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");
    backend->iface.get_tensor_2d_async(backend, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_moe_cache_host_restore(data, size);
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    ggml_backend_moe_cache_invalidate_buffer(
            buf, (const char *) tensor->data + offset, size);
    buf->iface.set_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_get(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_moe_cache_host_restore((const char *) tensor->data + offset, size);
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor(buf, tensor, data, offset, size);
}

void ggml_backend_tensor_set_2d(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (ggml_moe_cache_has_residents()) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_moe_cache_host_restore((const char *) data + i * stride_data, size);
        }
    }

    if (n_copies <= 1 || buf->iface.set_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_set(tensor, (const char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    ggml_backend_moe_cache_invalidate_buffer(
            buf, (const char *) tensor->data + offset,
            (n_copies - 1)*stride_tensor + size);
    buf->iface.set_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_get_2d(const struct ggml_tensor * tensor, void * data, size_t offset, size_t size,
            size_t n_copies, size_t stride_tensor, size_t stride_data) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    GGML_ASSERT(buf != NULL && "tensor buffer not set");

    if (ggml_moe_cache_has_residents()) {
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_moe_cache_host_restore((const char *) tensor->data + offset + i * stride_tensor, size);
        }
    }

    if (n_copies <= 1 || buf->iface.get_tensor_2d == NULL) {
        for (size_t i = 0; i < n_copies; i++) {
            ggml_backend_tensor_get(tensor, (char *) data + i*stride_data, offset + i*stride_tensor, size);
        }
        return;
    }
    if (size == 0) {
        return;
    }

    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + (n_copies-1)*stride_tensor + size <= ggml_nbytes(tensor) && "tensor read out of bounds");

    buf->iface.get_tensor_2d(buf, tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

void ggml_backend_tensor_set_n(struct ggml_tensor * const * tensors, const void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<const void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (const char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor write out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.set_tensor_n != NULL) {
        buf->iface.set_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_set_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_set_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_set(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_get_n(const struct ggml_tensor * const * tensors, void * data,
        const size_t * offsets, const size_t * sizes, const size_t * data_offsets, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    std::vector<void *> data_ptrs(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) {
        data_ptrs[i] = (char *) data + data_offsets[i];
    }

    ggml_backend_buffer_t buf = NULL;
    bool same_buft = true;

    for (size_t i = 0; i < n_tensors; i++) {
        GGML_ASSERT(tensors[i] != NULL);
        ggml_backend_buffer_t tensor_buf = tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        GGML_ASSERT(tensor_buf != NULL && "tensor buffer not set");
        GGML_ASSERT(tensors[i]->data != NULL && "tensor not allocated");
        GGML_ASSERT(offsets[i] + sizes[i] <= ggml_nbytes(tensors[i]) && "tensor read out of bounds");

        if (buf == NULL) {
            buf = tensor_buf;
        } else if (buf->buft != tensor_buf->buft) {
            same_buft = false;
        }
    }

    if (same_buft && buf->iface.get_tensor_n != NULL) {
        buf->iface.get_tensor_n(buf, tensors, data_ptrs.data(), offsets, sizes, n_tensors);
        return;
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return tensors[i]->view_src ? tensors[i]->view_src->buffer : tensors[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_tensors;
            std::vector<size_t> g_offsets;
            std::vector<size_t> g_sizes;
            std::vector<size_t> g_data_offsets;
            g_tensors.reserve(groups[g].size());
            g_offsets.reserve(groups[g].size());
            g_sizes.reserve(groups[g].size());
            g_data_offsets.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_tensors.push_back(tensors[i]);
                g_offsets.push_back(offsets[i]);
                g_sizes.push_back(sizes[i]);
                g_data_offsets.push_back(data_offsets[i]);
            }

            ggml_backend_tensor_get_n(g_tensors.data(), data, g_offsets.data(), g_sizes.data(), g_data_offsets.data(), g_tensors.size());
        }
        return;
    }

    size_t base_offset = 0, size = 0, stride_tensor = 0, stride_data = 0;
    if (ggml_backend_tensor_batch_is_2d(tensors, offsets, sizes, data_offsets, n_tensors,
                &base_offset, &size, &stride_tensor, &stride_data)) {
        ggml_backend_tensor_get_2d(tensors[0], data_ptrs[0], base_offset, size,
                n_tensors, stride_tensor, stride_data);
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_tensor_get(tensors[i], data_ptrs[i], offsets[i], sizes[i]);
    }
}

void ggml_backend_tensor_memset(struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    if (size == 0) {
        return;
    }

    GGML_ASSERT(buf != NULL && "tensor buffer not set");
    GGML_ASSERT(tensor->data != NULL && "tensor not allocated");
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor) && "tensor write out of bounds");

    if (buf->iface.memset_tensor == NULL) {
        GGML_ASSERT(buf->iface.set_tensor != NULL && "memset not implemented by backend buffer");

        // fallback: write the value in chunks with set_tensor
        const std::vector<uint8_t> chunk(std::min(size, (size_t) 1024*1024), value);
        for (size_t chunk_offset = 0; chunk_offset < size; chunk_offset += chunk.size()) {
            ggml_backend_tensor_set(tensor, chunk.data(), offset + chunk_offset, std::min(size - chunk_offset, chunk.size()));
        }
        return;
    }

    ggml_backend_moe_cache_invalidate_buffer(
            buf, (const char *) tensor->data + offset, size);
    buf->iface.memset_tensor(buf, tensor, value, offset, size);
}

void ggml_backend_synchronize(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    if (backend->iface.synchronize == NULL) {
        return;
    }

    backend->iface.synchronize(backend);
}

ggml_backend_graph_plan_t ggml_backend_graph_plan_create(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_create != NULL);

    return backend->iface.graph_plan_create(backend, cgraph);
}

void ggml_backend_graph_plan_free(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_free != NULL);

    backend->iface.graph_plan_free(backend, plan);
}

enum ggml_status ggml_backend_graph_plan_compute(ggml_backend_t backend, ggml_backend_graph_plan_t plan) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.graph_plan_compute != NULL);

    return backend->iface.graph_plan_compute(backend, plan);
}

enum ggml_status ggml_backend_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    enum ggml_status err = ggml_backend_graph_compute_async(backend, cgraph);
    if (err != GGML_STATUS_FAILED) {
        ggml_backend_synchronize(backend);
    }
    return err;
}

enum ggml_status ggml_backend_graph_compute_async(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(backend);
    return backend->iface.graph_compute(backend, cgraph);
}

bool ggml_backend_supports_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_op(backend->device, op);
}

bool ggml_backend_supports_buft(ggml_backend_t backend, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_supports_buft(backend->device, buft);
}

bool ggml_backend_offload_op(ggml_backend_t backend, const struct ggml_tensor * op) {
    GGML_ASSERT(backend);
    return ggml_backend_dev_offload_op(backend->device, op);
}

ggml_backend_dev_t ggml_backend_get_device(ggml_backend_t backend) {
    GGML_ASSERT(backend);
    return backend->device;
}

// backend copy

void ggml_backend_tensor_copy(const struct ggml_tensor * src, struct ggml_tensor * dst) {
    ggml_moe_cache_host_restore(src->data, ggml_nbytes(src));
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (ggml_backend_buffer_is_host(src_buf)) {
        ggml_backend_tensor_set(dst, src->data, 0, ggml_nbytes(src));
    } else if (ggml_backend_buffer_is_host(dst_buf)) {
        ggml_backend_moe_cache_invalidate_buffer(
                dst_buf, dst->data, ggml_nbytes(dst));
        ggml_backend_tensor_get(src, dst->data, 0, ggml_nbytes(src));
    } else if (!ggml_backend_buffer_copy_tensor(src, dst)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: warning: slow copy from %s to %s\n", __func__, ggml_backend_buffer_name(src->buffer), ggml_backend_buffer_name(dst->buffer));
#endif // NDEBUG
        size_t nbytes = ggml_nbytes(src);
        void * data = malloc(nbytes);
        ggml_backend_tensor_get(src, data, 0, nbytes);
        ggml_backend_tensor_set(dst, data, 0, nbytes);
        free(data);
    }
}

void ggml_backend_tensor_copy_n(const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    if (n_tensors == 0) {
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        GGML_ASSERT(ggml_are_same_layout(srcs[i], dsts[i]) && "cannot copy tensors with different layouts");
    }

    ggml_backend_buffer_t buf = dsts[0]->view_src ? dsts[0]->view_src->buffer : dsts[0]->buffer;
    bool same_buft = true;
    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        if (dst_buf->buft != buf->buft) {
            same_buft = false;
            break;
        }
    }

    // if cpy_tensor_n returns false, it must not have performed any copies
    if (same_buft && buf->iface.cpy_tensor_n != NULL) {
        if (buf->iface.cpy_tensor_n(buf, srcs, dsts, n_tensors)) {
            return;
        }
    }

    if (!same_buft) {
        std::vector<std::vector<size_t>> groups;
        ggml_backend_tensor_buft_groups(n_tensors, [&](size_t i) {
            return dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        }, groups);

        for (size_t g = 0; g < groups.size(); g++) {
            std::vector<const ggml_tensor *> g_srcs;
            std::vector<ggml_tensor *> g_dsts;
            g_srcs.reserve(groups[g].size());
            g_dsts.reserve(groups[g].size());

            for (size_t i : groups[g]) {
                g_srcs.push_back(srcs[i]);
                g_dsts.push_back(dsts[i]);
            }

            ggml_backend_tensor_copy_n(g_srcs.data(), g_dsts.data(), g_srcs.size());
        }
        return;
    }

    for (size_t i = 0; i < n_tensors; ++i) {
        ggml_backend_tensor_copy(srcs[i], dsts[i]);
    }
}

void ggml_backend_tensor_copy_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(ggml_are_same_layout(src, dst) && "cannot copy tensors with different layouts");

    if (src == dst) {
        return;
    }

    GGML_ASSERT(backend_dst);
    const char * resident_upload = getenv("GGML_MOE_RESIDENT_UPLOAD");
    ggml_backend_buffer_t src_buf = src->view_src ? src->view_src->buffer : src->buffer;
    if (resident_upload && strcmp(resident_upload, "1") == 0 && ggml_moe_cache_has_residents() &&
            ggml_backend_buffer_is_host(src_buf) && backend_dst->iface.set_tensor_async) {
        ggml_backend_synchronize(backend_src);
        ggml_backend_tensor_set_async(backend_dst, dst, src->data, 0, ggml_nbytes(src));
        return;
    }
    ggml_moe_cache_host_restore(src->data, ggml_nbytes(src));
    if (backend_dst->iface.cpy_tensor_async != NULL) {
        ggml_backend_buffer_t dst_buf = dst->view_src ? dst->view_src->buffer : dst->buffer;
        ggml_backend_moe_cache_invalidate_buffer(
                dst_buf, dst->data, ggml_nbytes(dst));
        if (backend_dst->iface.cpy_tensor_async(backend_src, backend_dst, src, dst)) {
            return;
        }
    }

    // an async copy would normally happen after all the queued operations on both backends are completed
    // to simulate the same behavior, we need to synchronize both backends first, and do a blocking copy
    ggml_backend_synchronize(backend_src);
    ggml_backend_synchronize(backend_dst);
    ggml_backend_tensor_copy(src, dst);
}

// events

ggml_backend_event_t ggml_backend_event_new(ggml_backend_dev_t device) {
    // null device is allowed for the transition period to the device interface
    if (device == NULL || device->iface.event_new == NULL) {
        return NULL;
    }
    return device->iface.event_new(device);
}

void ggml_backend_event_free(ggml_backend_event_t event) {
    if (event == NULL) {
        return;
    }
    event->device->iface.event_free(event->device, event);
}

void ggml_backend_event_record(ggml_backend_event_t event, ggml_backend_t backend) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_record != NULL);

    backend->iface.event_record(backend, event);
}

void ggml_backend_event_synchronize(ggml_backend_event_t event) {
    GGML_ASSERT(event);
    GGML_ASSERT(event->device->iface.event_synchronize);

    event->device->iface.event_synchronize(event->device, event);
}

void ggml_backend_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    GGML_ASSERT(backend);
    GGML_ASSERT(backend->iface.event_wait != NULL);

    backend->iface.event_wait(backend, event);
}

static void ggml_backend_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(backend);
    if (backend->iface.graph_optimize != NULL) {
        backend->iface.graph_optimize(backend, cgraph, params);
    }
}

// Backend device

const char * ggml_backend_dev_name(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_name(device);
}

const char * ggml_backend_dev_description(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_description(device);
}

void ggml_backend_dev_memory(ggml_backend_dev_t device, size_t * free, size_t * total) {
    GGML_ASSERT(device);
    device->iface.get_memory(device, free, total);
}

enum ggml_backend_dev_type ggml_backend_dev_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_type(device);
}

void ggml_backend_dev_get_props(ggml_backend_dev_t device, struct ggml_backend_dev_props * props) {
    GGML_ASSERT(device);
    memset(props, 0, sizeof(*props));
    device->iface.get_props(device, props);
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->reg;
}

ggml_backend_t ggml_backend_dev_init(ggml_backend_dev_t device, const char * params) {
    GGML_ASSERT(device);
    return device->iface.init_backend(device, params);
}

ggml_backend_buffer_type_t ggml_backend_dev_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    return device->iface.get_buffer_type(device);
}

ggml_backend_buffer_type_t ggml_backend_dev_host_buffer_type(ggml_backend_dev_t device) {
    GGML_ASSERT(device);
    if (device->iface.get_host_buffer_type == NULL) {
        return NULL;
    }

    return device->iface.get_host_buffer_type(device);
}

ggml_backend_buffer_t ggml_backend_dev_buffer_from_host_ptr(ggml_backend_dev_t device, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_ASSERT(device);
    return device->iface.buffer_from_host_ptr(device, ptr, size, max_tensor_size);
}

bool ggml_backend_dev_supports_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    return device->iface.supports_op(device, op);
}

bool ggml_backend_dev_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(device);
    return device->iface.supports_buft(device, buft);
}

bool ggml_backend_dev_offload_op(ggml_backend_dev_t device, const struct ggml_tensor * op) {
    GGML_ASSERT(device);
    if (device->iface.offload_op != NULL) {
        return device->iface.offload_op(device, op);
    }

    return false;
}

// Backend (reg)

// A null reg is legal: the dynamic meta device used by --split-mode tensor has no backend registry.
static void ggml_backend_null_reg_note(const char * fn) {
    static std::atomic<bool> noted{false};
    if (!noted.exchange(true)) {
        GGML_LOG_DEBUG("%s: null backend registry (tensor-split meta device); treated as a non-CUDA device\n", fn);
    }
}

const char * ggml_backend_reg_name(ggml_backend_reg_t reg) {
    if (!reg) {
        ggml_backend_null_reg_note(__func__);
        return "";
    }
    return reg->iface.get_name(reg);
}

size_t ggml_backend_reg_dev_count(ggml_backend_reg_t reg) {
    if (!reg) {
        return 0;
    }
    return reg->iface.get_device_count(reg);
}

ggml_backend_dev_t ggml_backend_reg_dev_get(ggml_backend_reg_t reg, size_t index) {
    if (!reg) {
        return NULL;
    }
    return reg->iface.get_device(reg, index);
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (!reg) {
        ggml_backend_null_reg_note(__func__);
        return NULL;
    }
    if (!reg->iface.get_proc_address) {
        return NULL;
    }
    return reg->iface.get_proc_address(reg, name);
}

// multi-buffer buffer

struct ggml_backend_multi_buffer_context {
    ggml_backend_buffer_t * buffers;
    size_t n_buffers;
};

static void ggml_backend_multi_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_free(ctx->buffers[i]);
    }

    free(ctx->buffers);
    free(ctx);
}

static void ggml_backend_multi_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_clear(ctx->buffers[i], value);
    }
}

static const struct ggml_backend_buffer_i ggml_backend_multi_buffer_i = {
    /* .free_buffer     = */ ggml_backend_multi_buffer_free_buffer,
    /* .get_base        = */ NULL,
    /* .init_tensor     = */ NULL,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ NULL,
    /* .get_tensor      = */ NULL,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_multi_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

ggml_backend_buffer_t ggml_backend_multi_buffer_alloc_buffer(ggml_backend_buffer_t * buffers, size_t n_buffers) {
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) malloc(sizeof(struct ggml_backend_multi_buffer_context));
    ctx->n_buffers = n_buffers;
    ctx->buffers = (ggml_backend_buffer_t *) malloc(n_buffers * sizeof(ggml_backend_buffer_t));

    GGML_ASSERT(ctx->buffers != NULL);

    size_t total_size = 0;
    for (size_t i = 0; i < n_buffers; i++) {
        ctx->buffers[i] = buffers[i];
        total_size += ggml_backend_buffer_get_size(buffers[i]);
    }

    return ggml_backend_buffer_init(buffers[0]->buft, ggml_backend_multi_buffer_i, ctx, total_size);
}

bool ggml_backend_buffer_is_multi_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    return buffer->iface.free_buffer == ggml_backend_multi_buffer_free_buffer;
}

void ggml_backend_multi_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(buffer);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer));
    ggml_backend_multi_buffer_context * ctx = (ggml_backend_multi_buffer_context *) buffer->context;
    for (size_t i = 0; i < ctx->n_buffers; i++) {
        ggml_backend_buffer_set_usage(ctx->buffers[i], usage);
    }
}

// creates a copy of the tensor with the same memory layout
static struct ggml_tensor * ggml_dup_tensor_layout(struct ggml_context * ctx, const struct ggml_tensor * tensor) {
    struct ggml_tensor * dup = ggml_dup_tensor(ctx, tensor);
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        dup->nb[i] = tensor->nb[i];
    }
    return dup;
}

static bool ggml_is_view_op(enum ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// scheduler

#ifndef GGML_SCHED_MAX_BACKENDS
#define GGML_SCHED_MAX_BACKENDS 16
#endif

#ifndef GGML_SCHED_MAX_SPLIT_INPUTS
#define GGML_SCHED_MAX_SPLIT_INPUTS 30
#endif

#ifndef GGML_SCHED_MAX_COPIES
#define GGML_SCHED_MAX_COPIES 4
#endif

#ifndef GGML_SCHED_MAX_PLANS
#define GGML_SCHED_MAX_PLANS 64
#endif

struct ggml_backend_sched_split {
    int backend_id;
    int i_start;
    int i_end;
    struct ggml_tensor ** inputs;
    int n_inputs;
    int inputs_capacity;
    // graph view of this split
    struct ggml_cgraph graph;
};

struct ggml_backend_sched {
    bool is_reset; // true if the scheduler has been reset since the last graph split
    bool is_alloc;

    int n_backends;

    ggml_backend_t backends[GGML_SCHED_MAX_BACKENDS];
    ggml_backend_buffer_type_t bufts[GGML_SCHED_MAX_BACKENDS];
    ggml_gallocr_t galloc;

    // hash map of the nodes in the graph
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;   // [hash_set.size]
    struct ggml_tensor ** hv_tensor_copies;        // [hash_set.size][n_backends][n_copies]
    size_t                hv_tensor_copies_cap;    // allocated elements in hv_tensor_copies
    bool                * hv_tensor_requires_copy; // [hash_set.size] decides if input needs to be copied to each split

    int * node_backend_ids; // [graph_size]
    int * leaf_backend_ids; // [graph_size]

    int * prev_node_backend_ids; // [graph_size]
    int * prev_leaf_backend_ids; // [graph_size]

    // copy of the graph with modified inputs
    struct ggml_cgraph graph;

    // graph splits
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;
    size_t graph_cache_min_sent[GGML_SCHED_MAX_BACKENDS];

    // pipeline parallelism support
    int n_copies;
    int cur_copy;
    int next_copy;
    ggml_backend_event_t events[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    // 2-slot pinned host staging buffers for async CPU -> GPU split inputs when n_copies > 1
    ggml_backend_buffer_t host_stage_buf[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    uint8_t *             host_stage_ptr[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    size_t                host_stage_cap[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    size_t                host_stage_off[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    ggml_backend_event_t  host_stage_ev [GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    bool                  host_stage_ev_rec[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES];
    struct ggml_pipe_tail_state * pipe_tail;
    enum ggml_status              pipe_tail_last_error;
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;

    struct ggml_context * ctx;
    void * moe_cache_session;
    ggml_backend_sched_t moe_cache_donor;
    bool moe_cache_device_graph;
    bool preserve_output_copies;
    bool preserve_output_hash_valid;
    uint64_t preserve_output_hash;
    // The provider table selected for this session. Copied at creation so a
    // later registration change cannot alter the session's callbacks.
    struct ggml_moe_cache_api moe_cache_api;
    // how the session was made (0 none, 1 default at creation, 2 set_moe_cache), so a suspended session can be
    // made again the same way
    int                      moe_cache_made;
    enum ggml_moe_cache_mode moe_cache_mode_last;
    size_t                   moe_cache_budget_last;
    bool                     moe_cache_suspended;
    // layer split: backend id that runs each layer (-1 = none), given to every new session
    int * moe_layer_backend_ids;
    int   moe_n_layer_backends;
    int                      moe_cache_prefetch_mode;
    // expert keep policy (#215/#217), owned copy; keep_default -1 and n_layer 0 = off
    int32_t   moe_keep_default;
    int32_t * moe_keep_layer;
    // --moe-skip-tail value last handed to moe_skip_tail_session (0 = exact)
    int       moe_skip_tail;
    bool      moe_skip_mass;
    void *    moe_skip_tail_session;
    int32_t   moe_keep_n_layer;

    ggml_backend_sched_eval_callback callback_eval;
    void * callback_eval_user_data;

    ggml_backend_sched_copy_callback callback_copy;
    void * callback_copy_user_data;

    ggml_backend_sched_input_copy_callback callback_input_copy;
    void * callback_input_copy_user_data;
    ggml_backend_sched_realloc_callback callback_realloc;
    void * callback_realloc_user_data;

    char * context_buffer;
    size_t context_buffer_size;
    // cap for the split context: graph_size x 60 tensor headers; the scheduler and its spare plans start with none and
    // grow theirs to the graph they actually split, never past this (GH #180: ~617 MiB per plan x up to 32 MTP width plans)
    size_t context_buffer_size_max;

    bool op_offload;

    // expert streamer for op-offloaded MoE weights in host memory, see ggml_sched_xstream below
    struct ggml_sched_xstream * xs;
    bool xs_measure; // true inside reserve_size: no ring placement

    int debug;

    // graph size of the current and the previous scheduling, used by the realloc callback and for debugging
    // graph reallocations [GGML_SCHED_DEBUG_REALLOC]
    // ref: https://github.com/ggml-org/llama.cpp/pull/17617
    int graph_size;
    int prev_graph_size;

    int debug_realloc;
    int debug_graph_size;
    int debug_prev_graph_size;

    // fork ROUNDPREP plan slots (ggml_backend_sched_plan_select): the per-graph split plan of every slot that is not
    // current, swapped in and out whole; plans[plan_cur] is always NULL (its plan lives in the scheduler fields) and
    // a slot's entry stays NULL until that slot is first selected. VGRAPH widened this from 2 slots to
    // GGML_SCHED_MAX_PLANS so a target context can keep one verify graph per draft width.
    size_t graph_size_cfg;
    int    plan_cur;
    struct ggml_backend_sched_plan * plans[GGML_SCHED_MAX_PLANS];
    uint64_t plan_gen; // bumped when the allocator is replaced, so an old plan's epoch can never match again
    uint64_t split_serial; // per plan: changes on every split of a graph into the current plan

    // inputs of the next split read from the backend of the current split before it computes, see ggml_backend_sched_prefetch_inputs
    ggml_backend_event_t prefetch_events[GGML_SCHED_MAX_BACKENDS]; // created on first use, NULL if the backend has no events
    bool                 prefetch_tried [GGML_SCHED_MAX_BACKENDS];

    // backends that take host inputs with set_tensor_async, see ggml_backend_dev_caps
    bool fast_async_host_input[GGML_SCHED_MAX_BACKENDS];
    struct ggml_tensor * prefetched[GGML_SCHED_MAX_SPLIT_INPUTS];
    int n_prefetched;
    int prefetch_split;     // the split that reads the prefetched inputs
    int prefetch_backend_id; // the backend that copies them

    // fork HOSTCPU-2 (LLAMA_BOOKKEEP_TIMING=1): calloc zeroes it; execution and snapshots are externally serialized
    struct ggml_backend_sched_bookkeep_perf bookkeep;
};

static bool ggml_backend_bookkeep_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("LLAMA_BOOKKEEP_TIMING");
        return value && atoi(value) != 0;
    }();
    return enabled;
}

struct ggml_backend_bookkeep_timer {
    uint64_t * total;
    int64_t start;
    explicit ggml_backend_bookkeep_timer(uint64_t * total) : total(total), start(total ? ggml_time_us() : 0) {}
    ~ggml_backend_bookkeep_timer() {
        if (total) { *total += uint64_t(ggml_time_us() - start); }
    }
};

// fork ROUNDPREP: everything ggml_backend_sched_split_graph and alloc_splits write for one graph. Two plans let a caller
// alternate between two allocated graphs (the MTP helper's catch-up and its guess step) without splitting and
// allocating again; both live in the same compute buffer, so only one may run at a time and each one's inputs are set
// before every compute (llama does both).
struct ggml_backend_sched_plan {
    bool is_reset;
    bool is_alloc;
    struct ggml_hash_set  hash_set;
    int                 * hv_tensor_backend_ids;
    struct ggml_tensor ** hv_tensor_copies;
    size_t                hv_tensor_copies_cap;
    bool                * hv_tensor_requires_copy; // upstream: per hash_set, so per plan
    int * node_backend_ids;
    int * leaf_backend_ids;
    int * prev_node_backend_ids;
    int * prev_leaf_backend_ids;
    struct ggml_cgraph graph;
    struct ggml_backend_sched_split * splits;
    int n_splits;
    int splits_capacity;
    struct ggml_tensor ** graph_inputs;
    int n_graph_inputs;
    int graph_inputs_capacity;
    struct ggml_context * ctx;
    char * context_buffer;
    size_t context_buffer_size;
    bool moe_cache_device_graph;
    int debug_graph_size;
    int debug_prev_graph_size;
    uint64_t split_serial;
};

#define hash_id(tensor) ggml_hash_find_or_insert(&sched->hash_set, tensor)
#define tensor_backend_id(tensor) sched->hv_tensor_backend_ids[hash_id(tensor)]
#define tensor_id_copy(id, backend_id, copy_id) sched->hv_tensor_copies[(id) * sched->n_backends * sched->n_copies + (backend_id) * sched->n_copies + (copy_id)]
#define tensor_copy(tensor, backend_id, copy_id) tensor_id_copy(hash_id(tensor), backend_id, copy_id)

// ---------------------------------------------------------------------------------------------------------------------
// Expert streamer for op-offloaded MoE weights in host memory (prefill with the experts in host RAM, -ot exps=CPU).
//
// Without it, each MUL_MAT_ID split whose expert weights live in host memory first reads the routing ids back to the
// host (the GPU idles until then), then copies the routed experts into the compute buffer from pageable memory on the
// compute stream: the copies never overlap GPU work, and the thread that queues the kernels waits for each of them.
//
// With it, for batches of at least min_tokens tokens (where nearly every expert is routed anyway):
//   - the device copies of those weights live in a separate device ring, each at a fixed place (graph order, wrapping),
//     so ggml-alloc leaves them out of the compute buffer;
//   - a streamer thread copies ALL experts of each weight (no id readback) to its ring place on a second stream of the
//     same device, through a small pinned staging ring that a few threads fill from the (mmap'd, pageable) weights;
//   - the compute stream waits on a per-weight "ready" event; before the streamer overwrites a ring place, the copy
//     stream waits on the "consumed" event recorded after the matmul that used that place was queued.
// The matmul reads the same expert bytes as before, so the output is bit-identical. Smaller batches keep the normal
// path (id readback + routed-only copies), into the same ring places.
// Env: GGML_SCHED_XSTREAM=1 enables; _MIB ring size (default: the largest two consecutive layers); _MIN_TOKENS (1024);
// _CHUNK_MIB staging chunk (16); _STAGES staging chunks (4); _THREADS memcpy threads (4); _WILLNEED readahead distance
// in weights (0 = off).
// [FNPORT] _PIN_MIB=N copies up to N MiB of the streamed host weights, once, when the first ring is placed, into
// page-locked anonymous memory (transparent huge pages where the kernel allows, locked with the device's host-register
// call; the mapped model file itself cannot be locked read-only on every driver), and points those weight tensors at the
// copies. Those weights then go to the ring in one direct copy each, with no staging memcpy, and stay resident; CPU ops
// read the same bytes from the copies. Copying stops early when MemAvailable minus the next weight would fall below
// _PIN_FLOOR_MIB (default 8192). The original pointers are restored when the last scheduler using a copy is freed.
// Not used with an active MoE expert cache (it keys host weights by address). Off (0) by default.
// ---------------------------------------------------------------------------------------------------------------------

struct ggml_sched_xs_item {
    int split_id;
    struct ggml_tensor * input;     // host weight
    struct ggml_tensor * cpy;       // device copy, placed in the ring
    const struct ggml_tensor * ids; // node->src[2] of the split's first node (groups the weights of one layer)
    size_t off;                     // ring place
    size_t size;
    bool pinned;                    // input points at a page-locked copy: direct copy, no staging
};

// a few threads that split one memcpy between them
struct ggml_sched_xs_pool {
    std::vector<std::thread> threads;
    std::mutex m;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    uint64_t gen = 0;
    int pending = 0;
    bool quit = false;
    uint8_t * dst = nullptr;
    const uint8_t * src = nullptr;
    size_t len = 0;
    int n_parts = 1;
};

struct ggml_sched_xstream {
    // config
    bool    enabled    = false;
    size_t  env_bytes  = 0;
    int64_t min_tokens = 1024;
    size_t  chunk      = 16u << 20;
    int     n_stages   = 4;
    int     n_threads  = 4;
    int     willneed   = 0;
    size_t  pin_bytes  = 0;
    size_t  pin_floor  = 8192u << 20;

    // device state
    int backend_id = -1;
    ggml_backend_t copy_backend = nullptr;
    ggml_backend_buffer_t ring = nullptr;
    size_t ring_size = 0;
    ggml_backend_buffer_t stage = nullptr;
    uint8_t * stage_base = nullptr;
    std::vector<ggml_backend_event_t> ev_stage;
    std::vector<uint8_t> stage_used;
    size_t stage_next = 0;
    std::vector<ggml_backend_event_t> ev_ready;
    std::vector<ggml_backend_event_t> ev_consumed;
    ggml_backend_event_t ev_start = nullptr;
    bool stream_ok = false;

    // page-locked weight copies this scheduler holds a reference on (see ggml_sched_xs_pin)
    bool pin_tried = false;
    std::vector<struct ggml_tensor *> pins;

    // current graph
    std::vector<ggml_sched_xs_item> items;
    std::vector<int> item_of_split;
    bool active = false; // this graph streams

    // compute thread <-> streamer thread
    std::mutex m;
    std::condition_variable cv;
    std::vector<uint8_t> issued;   // per item: ready event recorded (this graph)
    std::vector<uint8_t> consumed; // per item: consumed event recorded (this graph)
    uint64_t job = 0;
    uint64_t job_done = 0;
    bool abort = false;
    bool quit = false;
    std::thread streamer;
    ggml_sched_xs_pool pool;
};

// page-locked weight copies, shared by every scheduler of the process (several contexts can stream one model's
// weights); a copy is unlocked, freed and the tensor pointed back at its original bytes with its last scheduler
struct ggml_sched_xs_pin_copy {
    void * orig;
    void * base;
    size_t len;
    int refs;
    void (*unpin)(void *);
};
static std::mutex ggml_sched_xs_pin_m;
static std::unordered_map<struct ggml_tensor *, ggml_sched_xs_pin_copy> ggml_sched_xs_pin_copies;

static void ggml_sched_xs_pin_release(struct ggml_tensor * t, ggml_sched_xs_pin_copy & c) {
    t->data = c.orig;
    c.unpin(c.base);
#if defined(__linux__)
    munmap(c.base, c.len);
#endif
}

static size_t ggml_sched_xs_env(const char * name, size_t def) {
    const char * e = getenv(name);
    return e ? (size_t) strtoull(e, nullptr, 10) : def;
}

static struct ggml_sched_xstream * ggml_sched_xs_new(void) {
    auto * x = new ggml_sched_xstream;
    x->enabled    = ggml_sched_xs_env("GGML_SCHED_XSTREAM", 0) != 0;
    x->env_bytes  = ggml_sched_xs_env("GGML_SCHED_XSTREAM_MIB", 0) << 20;
    x->min_tokens = (int64_t) ggml_sched_xs_env("GGML_SCHED_XSTREAM_MIN_TOKENS", 1024);
    x->chunk      = std::max<size_t>(1, ggml_sched_xs_env("GGML_SCHED_XSTREAM_CHUNK_MIB", 16)) << 20;
    x->n_stages   = (int) std::max<size_t>(2, ggml_sched_xs_env("GGML_SCHED_XSTREAM_STAGES", 4));
    x->n_threads  = (int) std::min<size_t>(16, std::max<size_t>(1, ggml_sched_xs_env("GGML_SCHED_XSTREAM_THREADS", 4)));
    x->willneed   = (int) ggml_sched_xs_env("GGML_SCHED_XSTREAM_WILLNEED", 0);
    x->pin_bytes  = ggml_sched_xs_env("GGML_SCHED_XSTREAM_PIN_MIB", 0) << 20;
    x->pin_floor  = ggml_sched_xs_env("GGML_SCHED_XSTREAM_PIN_FLOOR_MIB", 8192) << 20;
    return x;
}

static void ggml_sched_xs_part(uint8_t * dst, const uint8_t * src, size_t len, int part, int n_parts) {
    const size_t page = 4096;
    size_t per = (len + n_parts - 1) / n_parts;
    per = (per + page - 1) & ~(page - 1);
    const size_t a = std::min(len, per * part);
    const size_t b = std::min(len, a + per);
    if (b > a) {
        memcpy(dst + a, src + a, b - a);
    }
}

static void ggml_sched_xs_pool_worker(ggml_sched_xs_pool * p, int part) {
    uint64_t seen = 0;
    for (;;) {
        uint8_t * dst;
        const uint8_t * src;
        size_t len;
        int n_parts;
        {
            std::unique_lock<std::mutex> lk(p->m);
            p->cv_work.wait(lk, [&] { return p->quit || p->gen != seen; });
            if (p->quit) {
                return;
            }
            seen = p->gen; dst = p->dst; src = p->src; len = p->len; n_parts = p->n_parts;
        }
        ggml_sched_xs_part(dst, src, len, part, n_parts);
        {
            std::lock_guard<std::mutex> lk(p->m);
            if (--p->pending == 0) {
                p->cv_done.notify_one();
            }
        }
    }
}

static void ggml_sched_xs_memcpy(ggml_sched_xs_pool * p, uint8_t * dst, const uint8_t * src, size_t len) {
    const int n_workers = (int) p->threads.size();
    if (n_workers == 0 || len < (1u << 20)) {
        memcpy(dst, src, len);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(p->m);
        p->dst = dst; p->src = src; p->len = len; p->n_parts = n_workers + 1; p->pending = n_workers; p->gen++;
    }
    p->cv_work.notify_all();
    ggml_sched_xs_part(dst, src, len, 0, n_workers + 1);
    std::unique_lock<std::mutex> lk(p->m);
    p->cv_done.wait(lk, [&] { return p->pending == 0; });
}

static double ggml_sched_xs_secs(std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
    return std::chrono::duration<double>(b - a).count();
}

static void ggml_sched_xs_willneed(const struct ggml_tensor * t) {
#if defined(__linux__)
    const uintptr_t page = 4096;
    const uintptr_t a = (uintptr_t) t->data & ~(page - 1);
    const uintptr_t b = ((uintptr_t) t->data + ggml_nbytes(t) + page - 1) & ~(page - 1);
    (void) madvise((void *) a, b - a, MADV_WILLNEED);
#else
    GGML_UNUSED(t);
#endif
}

// streamer thread: one graph
static void ggml_sched_xs_stream_graph(struct ggml_sched_xstream * x) {
    struct live_t { size_t off; size_t size; int item; };
    std::vector<live_t> live;

    // nothing in the ring is overwritten before the compute stream has reached this graph
    ggml_backend_event_wait(x->copy_backend, x->ev_start);

    const int n = (int) x->items.size();
    if (x->willneed > 0) {
        for (int i = 0; i < std::min(n, x->willneed); i++) {
            ggml_sched_xs_willneed(x->items[i].input);
        }
    }
    for (int i = 0; i < n; i++) {
        const ggml_sched_xs_item & it = x->items[i];
        if (x->willneed > 0 && i + x->willneed < n && !x->items[i + x->willneed].pinned) {
            ggml_sched_xs_willneed(x->items[i + x->willneed].input);
        }

        // the matmuls that used this place must have been queued; then the copy stream waits for them on the device
        size_t k = 0;
        for (size_t j = 0; j < live.size(); j++) {
            const live_t lv = live[j];
            if (lv.off < it.off + it.size && it.off < lv.off + lv.size) {
                {
                    std::unique_lock<std::mutex> lk(x->m);
                    x->cv.wait(lk, [&] { return x->abort || x->consumed[lv.item]; });
                    if (x->abort) {
                        return;
                    }
                }
                ggml_backend_event_wait(x->copy_backend, x->ev_consumed[lv.item]);
            } else {
                live[k++] = lv;
            }
        }
        live.resize(k);
        live.push_back({ it.off, it.size, i });

        const uint8_t * src = (const uint8_t *) it.input->data;
        const size_t nbytes = ggml_nbytes(it.input);
        if (it.pinned) {
            // page-locked source: one direct copy, no staging
            ggml_backend_tensor_set_async(x->copy_backend, it.cpy, src, 0, nbytes);
        }
        for (size_t off = 0; !it.pinned && off < nbytes; off += x->chunk) {
            const size_t len = std::min(x->chunk, nbytes - off);
            const size_t s = x->stage_next++ % (size_t) x->n_stages;
            uint8_t * buf = x->stage_base + s * x->chunk;
            if (x->stage_used[s]) {
                ggml_backend_event_synchronize(x->ev_stage[s]);
            }
            ggml_sched_xs_memcpy(&x->pool, buf, src + off, len);
            ggml_backend_tensor_set_async(x->copy_backend, it.cpy, buf, off, len);
            ggml_backend_event_record(x->ev_stage[s], x->copy_backend);
            x->stage_used[s] = 1;
        }
        ggml_backend_event_record(x->ev_ready[i], x->copy_backend);
        {
            std::lock_guard<std::mutex> lk(x->m);
            x->issued[i] = 1;
        }
        x->cv.notify_all();
    }
}

static void ggml_sched_xs_run(struct ggml_sched_xstream * x) {
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(x->m);
            x->cv.wait(lk, [&] { return x->quit || x->job != seen; });
            if (x->quit) {
                return;
            }
            seen = x->job;
        }
        ggml_sched_xs_stream_graph(x);
        {
            std::lock_guard<std::mutex> lk(x->m);
            x->job_done = seen;
        }
        x->cv.notify_all();
    }
}

// wait until the streamer thread has finished its last graph (compute thread)
static void ggml_sched_xs_idle(struct ggml_sched_xstream * x) {
    if (!x || !x->streamer.joinable()) {
        return;
    }
    std::unique_lock<std::mutex> lk(x->m);
    x->cv.wait(lk, [&] { return x->job_done == x->job; });
}

static void ggml_sched_xs_sync(struct ggml_sched_xstream * x) {
    if (x && x->copy_backend) {
        ggml_backend_synchronize(x->copy_backend);
    }
}

static void ggml_sched_xs_free(struct ggml_sched_xstream * x) {
    if (!x) {
        return;
    }
    if (x->streamer.joinable()) {
        {
            std::lock_guard<std::mutex> lk(x->m);
            x->quit = true;
            x->abort = true;
        }
        x->cv.notify_all();
        x->streamer.join();
    }
    {
        std::lock_guard<std::mutex> lk(x->pool.m);
        x->pool.quit = true;
    }
    x->pool.cv_work.notify_all();
    for (auto & t : x->pool.threads) {
        t.join();
    }
    ggml_sched_xs_sync(x);
    if (!x->pins.empty()) {
        std::lock_guard<std::mutex> lk(ggml_sched_xs_pin_m);
        for (struct ggml_tensor * t : x->pins) {
            auto f = ggml_sched_xs_pin_copies.find(t);
            if (f != ggml_sched_xs_pin_copies.end() && --f->second.refs == 0) {
                ggml_sched_xs_pin_release(t, f->second);
                ggml_sched_xs_pin_copies.erase(f);
            }
        }
        x->pins.clear();
    }
    for (auto * e : x->ev_stage)    { ggml_backend_event_free(e); }
    for (auto * e : x->ev_ready)    { ggml_backend_event_free(e); }
    for (auto * e : x->ev_consumed) { ggml_backend_event_free(e); }
    if (x->ev_start) {
        ggml_backend_event_free(x->ev_start);
    }
    if (x->stage) {
        ggml_backend_buffer_free(x->stage);
    }
    if (x->ring) {
        ggml_backend_buffer_free(x->ring);
    }
    if (x->copy_backend) {
        ggml_backend_free(x->copy_backend);
    }
    delete x;
}

// usable host RAM, SIZE_MAX when unknown
static size_t ggml_sched_xs_mem_available(void) {
#if defined(__linux__)
    const size_t avail = ggml_host_ram_available();
    return avail > 0 ? avail : SIZE_MAX;
#else
    return SIZE_MAX;
#endif
}

// copy up to pin_bytes of the streamed host weights into page-locked memory, once (see the env notes above), in graph
// order; a weight that another scheduler of the process already copied is shared
static void ggml_sched_xs_pin(ggml_backend_sched_t sched, struct ggml_sched_xstream * x, ggml_backend_dev_t dev) {
    x->pin_tried = true;
#if !defined(__linux__)
    GGML_UNUSED(sched);
    GGML_UNUSED(dev);
    GGML_LOG_WARN("%s: expert stream: PIN is implemented for Linux only, off\n", __func__);
#else
    using clk = std::chrono::steady_clock;
    if (sched->moe_cache_session != nullptr) {
        GGML_LOG_WARN("%s: expert stream: an MoE expert cache is active (it keys host weights by address), PIN off\n", __func__);
        return;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto pin   = (bool (*)(void *, size_t)) (reg ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin")   : nullptr);
    auto unpin = (void (*)(void *))         (reg ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin") : nullptr);
    if (!pin || !unpin) {
        GGML_LOG_WARN("%s: expert stream: %s cannot page-lock host memory, PIN off\n", __func__, ggml_backend_dev_name(dev));
        return;
    }
    // the copy threads (the streamer starts them later otherwise)
    for (int t = (int) x->pool.threads.size() + 1; t < x->n_threads; t++) {
        x->pool.threads.emplace_back(ggml_sched_xs_pool_worker, &x->pool, t);
    }
    const size_t huge = 2u << 20;

    std::lock_guard<std::mutex> lk(ggml_sched_xs_pin_m);
    const size_t avail0 = ggml_sched_xs_mem_available();
    const auto t_start = clk::now();
    size_t copied = 0, shared = 0, total = 0;
    int n_copied = 0;
    double t_alloc = 0, t_copy = 0, t_lock = 0;
    const char * stop = nullptr;
    for (const auto & it : x->items) {
        struct ggml_tensor * t = it.input;
        const size_t nbytes = ggml_nbytes(t);
        total += nbytes;
        if (t->data == nullptr) {
            continue;
        }
        auto f = ggml_sched_xs_pin_copies.find(t);
        if (f != ggml_sched_xs_pin_copies.end()) {
            if (std::find(x->pins.begin(), x->pins.end(), t) == x->pins.end()) {
                f->second.refs++;
                x->pins.push_back(t);
                shared += nbytes;
            }
            continue;
        }
        if (stop != nullptr) {
            continue;
        }
        const size_t len = GGML_PAD(nbytes, huge);
        if (copied + len > x->pin_bytes) {
            stop = "the PIN_MIB budget";
            continue;
        }
        const size_t avail = ggml_sched_xs_mem_available();
        if (avail != SIZE_MAX && (avail < len || avail - len < x->pin_floor)) {
            stop = "the MemAvailable floor";
            continue;
        }
        const auto t0 = clk::now();
        void * base = mmap(nullptr, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (base == MAP_FAILED) {
            base = nullptr;
        } else {
            (void) madvise(base, len, MADV_HUGEPAGE);
        }
        if (base == nullptr) {
            stop = "an allocation failure";
            continue;
        }
        const auto t1 = clk::now();
        ggml_sched_xs_memcpy(&x->pool, (uint8_t *) base, (const uint8_t *) t->data, nbytes);
        const auto t2 = clk::now();
        const bool ok = pin(base, len);
        const auto t3 = clk::now();
        t_alloc += ggml_sched_xs_secs(t0, t1);
        t_copy  += ggml_sched_xs_secs(t1, t2);
        t_lock  += ggml_sched_xs_secs(t2, t3);
        if (!ok) {
            munmap(base, len);
            stop = "the lock call failing";
            continue;
        }
        ggml_sched_xs_pin_copies[t] = { t->data, base, len, 1, unpin };
        t->data = base;
        x->pins.push_back(t);
        copied += len;
        n_copied++;
    }
    const double t_all = ggml_sched_xs_secs(t_start, clk::now());
    // stderr like the streamer counters (an opt-in, one line): some front ends hide the library's info lines
    fprintf(stderr, "expert stream: copied %d weights, %.2f GiB, to page-locked memory (+%.2f GiB shared) of %.2f GiB "
        "streamed host weights in %.2f s (alloc %.2f s, copy %.2f s at %.1f GB/s, lock %.2f s); MemAvailable before %.1f GiB, "
        "floor %.1f GiB; stopped at: %s\n", n_copied, copied/1073741824.0, shared/1073741824.0, total/1073741824.0,
        t_all, t_alloc, t_copy, t_copy > 0 ? copied/1e9/t_copy : 0.0, t_lock, avail0 == SIZE_MAX ? -1.0 : avail0/1073741824.0,
        x->pin_floor/1073741824.0, stop ? stop : "all streamed weights");
#endif
}

// called at the end of split_graph, before the graph copy is allocated: place the expert weight copies in the ring so
// that ggml-alloc leaves them out of the compute buffer
static void ggml_sched_xs_place(ggml_backend_sched_t sched) {
    struct ggml_sched_xstream * x = sched->xs;
    if (!x) {
        return;
    }
    ggml_sched_xs_idle(x);
    x->items.clear();
    x->item_of_split.assign(sched->n_splits, -1);
    x->active = false;
    if (!x->enabled || sched->n_copies != 1 || !sched->op_offload || sched->xs_measure) {
        return;
    }

    int backend_id = -1;
    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        if (split->graph.n_nodes == 0) {
            continue;
        }
        struct ggml_tensor * node = split->graph.nodes[0];
        if (node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }
        for (int j = 0; j < split->n_inputs; j++) {
            struct ggml_tensor * input = split->inputs[j];
            struct ggml_tensor * cpy = tensor_copy(input, split->backend_id, sched->cur_copy);
            if (cpy == NULL || node->src[0] != cpy || (input->flags & GGML_TENSOR_FLAG_INPUT) ||
                    input->buffer == NULL ||
                    ggml_backend_buffer_get_usage(input->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
                    !ggml_backend_buffer_is_host(input->buffer)) {
                continue;
            }
            if (backend_id == -1) {
                backend_id = split->backend_id;
            }
            // fork: a looped model lists one expert weight in each visit's split (see split_graph); the ring places
            // one copy per item, so a repeated copy turns the stream off for this graph (normal copies are used)
            bool repeated = false;
            for (const auto & prev_it : x->items) {
                if (prev_it.cpy == cpy) {
                    repeated = true;
                    break;
                }
            }
            static bool repeat_logged = false;
            if (repeated && !repeat_logged) {
                repeat_logged = true;
                GGML_LOG_INFO("%s: expert stream off for this graph: %s is copied in more than one split\n", __func__, input->name);
            }
            if (repeated || split->backend_id != backend_id || x->item_of_split[i] != -1 || cpy->data || cpy->buffer) {
                x->items.clear();
                x->item_of_split.assign(sched->n_splits, -1);
                return;
            }
            ggml_sched_xs_item it;
            it.split_id = i;
            it.input    = input;
            it.cpy      = cpy;
            it.ids      = node->src[2];
            it.off      = 0;
            it.size     = 0;
            it.pinned   = false;
            x->item_of_split[i] = (int) x->items.size();
            x->items.push_back(it);
        }
    }
    if (x->items.empty()) {
        return;
    }

    ggml_backend_t backend = sched->backends[backend_id];
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_buffer_type_t buft = sched->bufts[backend_id];
    const size_t align = std::max<size_t>(256, ggml_backend_buft_get_alignment(buft));
    size_t max_item = 0;
    for (auto & it : x->items) {
        it.size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, it.cpy), align);
        max_item = std::max(max_item, it.size);
    }
    // default size: the largest two consecutive layers (a layer = consecutive weights that share the ids tensor)
    size_t need = 0;
    {
        std::vector<size_t> layer_bytes;
        const struct ggml_tensor * prev = nullptr;
        for (const auto & it : x->items) {
            if (layer_bytes.empty() || it.ids != prev) {
                layer_bytes.push_back(0);
                prev = it.ids;
            }
            layer_bytes.back() += it.size;
        }
        for (size_t l = 0; l < layer_bytes.size(); l++) {
            need = std::max(need, layer_bytes[l] + (l + 1 < layer_bytes.size() ? layer_bytes[l + 1] : 0));
        }
    }
    const size_t want = x->env_bytes ? GGML_PAD(std::max(x->env_bytes, max_item), align) : need;

    if (x->ring == nullptr || x->ring_size < want || x->backend_id != backend_id) {
        for (int b = 0; b < sched->n_backends; b++) {
            ggml_backend_synchronize(sched->backends[b]);
        }
        ggml_sched_xs_sync(x);
        if (x->ring) {
            ggml_backend_buffer_free(x->ring);
            x->ring = nullptr;
            x->ring_size = 0;
        }
        x->ring = ggml_backend_buft_alloc_buffer(buft, want);
        if (x->ring == nullptr) {
            GGML_LOG_WARN("%s: expert stream: failed to allocate a %.1f MiB ring, off\n", __func__, want/1048576.0);
            x->enabled = false;
            x->items.clear();
            x->item_of_split.assign(sched->n_splits, -1);
            return;
        }
        // same usage as the compute buffer the copies lived in before (no padding memset on placement)
        ggml_backend_buffer_set_usage(x->ring, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        x->ring_size = ggml_backend_buffer_get_size(x->ring);
        GGML_LOG_INFO("%s: expert stream: %.1f MiB ring on %s for %zu host expert weights (largest %.1f MiB)\n", __func__,
            x->ring_size/1048576.0, ggml_backend_name(backend), x->items.size(), max_item/1048576.0);
    }

    // copy stream, events and pinned staging: once per device
    if (x->backend_id != backend_id) {
        x->stream_ok = false;
        x->backend_id = backend_id;
        x->copy_backend = ggml_backend_dev_init(dev, nullptr);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (x->copy_backend && host_buft) {
            x->stage = ggml_backend_buft_alloc_buffer(host_buft, x->chunk * x->n_stages);
        }
        x->ev_start = ggml_backend_event_new(dev);
        bool ok = x->copy_backend && x->stage && x->ev_start;
        for (int s = 0; ok && s < x->n_stages; s++) {
            ggml_backend_event_t e = ggml_backend_event_new(dev);
            ok = e != nullptr;
            x->ev_stage.push_back(e);
        }
        if (ok) {
            x->stage_base = (uint8_t *) ggml_backend_buffer_get_base(x->stage);
            x->stage_used.assign(x->n_stages, 0);
            x->stream_ok = true;
        } else {
            GGML_LOG_WARN("%s: expert stream: no copy stream / pinned staging on %s, streaming off\n", __func__,
                ggml_backend_name(backend));
        }
    }
    while (x->stream_ok && x->ev_ready.size() < x->items.size()) {
        ggml_backend_event_t a = ggml_backend_event_new(dev);
        ggml_backend_event_t b = ggml_backend_event_new(dev);
        if (!a || !b) {
            ggml_backend_event_free(a);
            ggml_backend_event_free(b);
            x->stream_ok = false;
            break;
        }
        x->ev_ready.push_back(a);
        x->ev_consumed.push_back(b);
    }

    if (x->stream_ok && x->pin_bytes > 0 && !x->pin_tried) {
        ggml_sched_xs_pin(sched, x, dev);
    }
    for (auto & it : x->items) {
        it.pinned = !x->pins.empty() && std::find(x->pins.begin(), x->pins.end(), it.input) != x->pins.end();
    }

    uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(x->ring);
    size_t cursor = 0;
    for (auto & it : x->items) {
        if (cursor + it.size > x->ring_size) {
            cursor = 0;
        }
        it.off = cursor;
        cursor += it.size;
        enum ggml_status st = ggml_backend_tensor_alloc(x->ring, it.cpy, base + it.off);
        GGML_ASSERT(st == GGML_STATUS_SUCCESS);
    }
}

// compute thread, start of compute_splits: stream this graph?
static void ggml_sched_xs_begin(ggml_backend_sched_t sched) {
    struct ggml_sched_xstream * x = sched->xs;
    if (!x) {
        return;
    }
    x->active = false;
    if (x->items.empty() || !x->stream_ok || sched->callback_eval) {
        return;
    }
    const struct ggml_tensor * ids = x->items[0].ids;
    if (ids == NULL || ids->ne[1] < x->min_tokens) {
        return;
    }
    if (!x->streamer.joinable()) {
        for (int t = (int) x->pool.threads.size() + 1; t < x->n_threads; t++) {
            x->pool.threads.emplace_back(ggml_sched_xs_pool_worker, &x->pool, t);
        }
        x->streamer = std::thread(ggml_sched_xs_run, x);
    }
    ggml_sched_xs_idle(x);
    // the copy stream waits for everything queued on the compute stream before this graph
    ggml_backend_event_record(x->ev_start, sched->backends[x->backend_id]);
    {
        std::lock_guard<std::mutex> lk(x->m);
        x->issued.assign(x->items.size(), 0);
        x->consumed.assign(x->items.size(), 0);
        x->abort = false;
        x->job++;
    }
    x->cv.notify_all();
    x->active = true;
}

// compute thread: is input_cpy of split_id streamed? if so, make the split's stream wait for it
static bool ggml_sched_xs_use(ggml_backend_sched_t sched, int split_id, struct ggml_tensor * input_cpy, ggml_backend_t backend) {
    struct ggml_sched_xstream * x = sched->xs;
    if (!x || !x->active) {
        return false;
    }
    const int i = x->item_of_split[split_id];
    if (i < 0 || x->items[i].cpy != input_cpy) {
        return false;
    }
    {
        std::unique_lock<std::mutex> lk(x->m);
        x->cv.wait(lk, [&] { return x->issued[i] != 0; });
    }
    ggml_backend_event_wait(backend, x->ev_ready[i]);
    return true;
}

// compute thread: the split was queued
static void ggml_sched_xs_consumed(ggml_backend_sched_t sched, int split_id, ggml_backend_t backend) {
    struct ggml_sched_xstream * x = sched->xs;
    if (!x || !x->active) {
        return;
    }
    const int i = x->item_of_split[split_id];
    if (i < 0) {
        return;
    }
    ggml_backend_event_record(x->ev_consumed[i], backend);
    {
        std::lock_guard<std::mutex> lk(x->m);
        x->consumed[i] = 1;
    }
    x->cv.notify_all();
}

// compute thread, end of compute_splits (also on early return): stop a streamer that still waits for this graph
static void ggml_sched_xs_end(ggml_backend_sched_t sched) {
    struct ggml_sched_xstream * x = sched->xs;
    if (!x || !x->active) {
        return;
    }
    bool all = true;
    {
        std::lock_guard<std::mutex> lk(x->m);
        for (uint8_t c : x->consumed) {
            all = all && c;
        }
        if (!all) {
            x->abort = true;
        }
    }
    if (!all) {
        x->cv.notify_all();
        ggml_sched_xs_idle(x);
        ggml_sched_xs_sync(x);
    }
    x->active = false;
}

static void ggml_backend_sched_split_inputs_grow(struct ggml_backend_sched_split * split) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (split->inputs_capacity > 0) {
        new_cap = 2*split->inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing split inputs capacity from %d to %d\n", __func__, split->inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) split->inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow split inputs container");
    }
    split->inputs = pnew;
    split->inputs_capacity = new_cap;
}

static void ggml_backend_sched_graph_inputs_grow(ggml_backend_sched_t sched) {
    int new_cap = GGML_SCHED_MAX_SPLIT_INPUTS;
    if (sched->graph_inputs_capacity > 0) {
        new_cap = 2*sched->graph_inputs_capacity;
        GGML_LOG_DEBUG("%s: increasing graph inputs capacity from %d to %d\n", __func__, sched->graph_inputs_capacity, new_cap);
    }
    auto * pnew = (struct ggml_tensor **) realloc((void *) sched->graph_inputs, new_cap * sizeof(struct ggml_tensor *));
    if (pnew == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, new_cap * sizeof(struct ggml_tensor *));
        GGML_ABORT("failed to grow graph inputs container");
    }
    sched->graph_inputs = pnew;
    sched->graph_inputs_capacity = new_cap;
}

// returns the priority of the backend, lower id is higher priority
static int ggml_backend_sched_backend_id(ggml_backend_sched_t sched, ggml_backend_t backend) {
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->backends[i] == backend) {
            return i;
        }
    }
    return -1;
}

static int ggml_backend_sched_backend_from_buffer(ggml_backend_sched_t sched, const struct ggml_tensor * tensor, const struct ggml_tensor * op) {
    ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
    if (buffer == NULL) {
        return -1;
    }

    // find highest prio backend that supports the buffer type and the op
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_supports_buft(sched->backends[i], buffer->buft) &&
            ggml_backend_supports_op(sched->backends[i], op)) {
            return i;
        }
    }

#ifndef NDEBUG
    GGML_LOG_DEBUG("%s: warning: no backend supports op %s with a weight with buffer type %s used in tensor %s, the weight will need to be copied\n",
        __func__, ggml_op_desc(tensor), ggml_backend_buffer_name(buffer), tensor->name);
#endif

    return -1;
}

#if 0
#define GGML_SCHED_MAX_SPLITS_DEBUG 4096
static char causes[GGML_DEFAULT_GRAPH_SIZE*16 + GGML_SCHED_MAX_SPLITS_DEBUG*GGML_SCHED_MAX_SPLIT_INPUTS][128]; // debug only
#define SET_CAUSE(node, ...) sprintf(causes[hash_id(node)], __VA_ARGS__)
#define GET_CAUSE(node) causes[hash_id(node)]
#else
#define SET_CAUSE(node, ...)
#define GET_CAUSE(node) ""
#endif

// fork: a prepared cache keeps host expert sources out of scheduler copies.
static bool ggml_backend_sched_moe_device_supports(ggml_backend_sched_t sched,
        const ggml_tensor * node, int backend_id) {
    auto * cache = sched->moe_cache_donor ? sched->moe_cache_donor : sched;
    const bool supported = cache->moe_cache_session && cache->moe_cache_api.device_supports &&
        cache->moe_cache_api.device_supports(cache->moe_cache_session,
                sched->backends[backend_id], node);
    sched->moe_cache_device_graph |= supported;
    return supported;
}

// [Q4P_ROUND] small GET_ROWS whose src[0] is a page-locked GPU-mapped host weight (ggml_cuda_host_pin)
// executes directly on the CUDA backend without a CPU split or a full-table GPU copy.
using ggml_sched_pinned_get_rows_fn_t = bool (*)(ggml_backend_t, const ggml_tensor *);
static bool ggml_backend_sched_pinned_host_get_rows_ok(ggml_backend_sched_t sched,
        const ggml_tensor * node, int backend_id, bool allow_input_leaf = true) {
    if (!node || node->op != GGML_OP_GET_ROWS || !node->src[0] || !node->src[0]->buffer ||
        !ggml_backend_buffer_is_host(node->src[0]->buffer)) {
        return false;
    }
    if (!allow_input_leaf && node->src[1] && (node->src[1]->flags & GGML_TENSOR_FLAG_INPUT)) {
        return false;
    }
    ggml_backend_t backend = sched->backends[backend_id];
    ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return false;
    }
    static std::mutex mu;
    static std::vector<std::pair<ggml_backend_reg_t, ggml_sched_pinned_get_rows_fn_t>> cache;
    ggml_sched_pinned_get_rows_fn_t fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu);
        bool found = false;
        for (const auto & c : cache) {
            if (c.first == reg) {
                fn = c.second;
                found = true;
                break;
            }
        }
        if (!found) {
            fn = (ggml_sched_pinned_get_rows_fn_t) ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_cuda_pinned_host_get_rows_ok");
            cache.emplace_back(reg, fn);
        }
    }
    return fn != nullptr && fn(backend, node);
}

// returns the backend that should be used for the node based on the current locations
static int ggml_backend_sched_backend_id_from_cur(ggml_backend_sched_t sched, struct ggml_tensor * tensor,
        bool allow_pinned_input_get_rows = true) {
    // assign pre-allocated nodes to their backend
    int cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor, tensor);
    if (cur_backend_id != -1) {
        SET_CAUSE(tensor, "1.dst");
        return cur_backend_id;
    }

    // view_src
    if (tensor->view_src != NULL) {
        cur_backend_id = ggml_backend_sched_backend_from_buffer(sched, tensor->view_src, tensor);
        if (cur_backend_id != -1) {
            SET_CAUSE(tensor, "1.vsrc");
            return cur_backend_id;
        }
    }

    if (tensor->buffer || (tensor->view_src && tensor->view_src->buffer)) {
        // since the tensor is pre-allocated, it cannot be moved to another backend
        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        GGML_ABORT("pre-allocated tensor (%s) in a buffer (%s) that cannot run the operation (%s)", tensor->name, ggml_backend_buffer_name(buffer), ggml_op_name(tensor->op));
    }

    // graph input
    if (tensor->flags & GGML_TENSOR_FLAG_INPUT) {
        cur_backend_id = sched->n_backends - 1; // last backend (assumed CPU)
        SET_CAUSE(tensor, "1.inp");
        return cur_backend_id;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID) {
        for (int b = 0; b < sched->n_backends; ++b) {
            if (ggml_backend_sched_moe_device_supports(sched, tensor, b)) {
                SET_CAUSE(tensor, "1.moe-device");
                return b;
            }
        }
        // Layer split: an expert op too large for the device tables still runs on the device that holds its
        // layer, so its experts come from that device's resident copies and not from host memory.
        // Prompt batches only (the size at which the device takes host weights at all): with a few rows, the experts of every
        // op but the first in a split were uploaded whole for each token (GH #264, ~11 GB per token on a 16 GB expert set).
        const struct ggml_tensor * w = tensor->src[0];
        int layer = -1;
        if (sched->moe_layer_backend_ids && w && w->buffer && ggml_backend_buffer_is_host(w->buffer) &&
                w->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                sscanf(w->name, "blk.%d.", &layer) == 1 && layer >= 0 && layer < sched->moe_n_layer_backends) {
            const int owner = sched->moe_layer_backend_ids[layer];
            if (sched->op_offload && owner >= 0 && owner < sched->n_backends - 1 &&
                    ggml_backend_supports_op(sched->backends[owner], tensor) &&
                    ggml_backend_offload_op(sched->backends[owner], tensor)) {
                SET_CAUSE(tensor, "1.moe-layer");
                return owner;
            }
        }
    }

    if (tensor->op == GGML_OP_GET_ROWS) {
        for (int b = 0; b < sched->n_backends; ++b) {
            if (ggml_backend_sched_pinned_host_get_rows_ok(sched, tensor, b, allow_pinned_input_get_rows)) {
                SET_CAUSE(tensor, "1.pinned-get-rows");
                return b;
            }
        }
    }

    // operations with weights are preferably run on the same backend as the weights
    // TODO: there are exceptions (see below) - not an ideal solution
    bool allow = true;

    // skip ROPE since the rope freqs tensor is too small to choose a backend based on it
    allow = allow && tensor->op != GGML_OP_ROPE;

    // skip FLASH_ATTN_EXT since the sinks tensor is too small to choose a based based on it
    allow = allow && tensor->op != GGML_OP_FLASH_ATTN_EXT;

    if (allow) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            const struct ggml_tensor * src = tensor->src[i];
            if (src == NULL) {
                continue;
            }
            if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                int src_backend_id = ggml_backend_sched_backend_from_buffer(sched, src, tensor);
                // check if a backend with higher prio wants to offload the op
                if (sched->op_offload && src_backend_id == sched->n_backends - 1 && ggml_backend_buffer_is_host(src->buffer)) {
                    for (int b = 0; b < src_backend_id; b++) {
                        if (ggml_backend_supports_op(sched->backends[b], tensor) && ggml_backend_offload_op(sched->backends[b], tensor)) {
                            SET_CAUSE(tensor, "1.off");
                            return b;
                        }
                    }
                }
                SET_CAUSE(tensor, "1.wgt%d", i);
                return src_backend_id;
            }
        }
    }

    return -1;
}

static char * fmt_size(size_t size) {
    static char buffer[128];
    if (size >= 1024*1024) {
        snprintf(buffer, sizeof(buffer), "%zuM", size/1024/1024);
    } else {
        snprintf(buffer, sizeof(buffer), "%zuK", size/1024);
    }
    return buffer;
}

static void ggml_backend_sched_print_assignments(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    int cur_split = 0;
    for (int i = 0; i < graph->n_nodes; i++) {
        if (cur_split < sched->n_splits && i == sched->splits[cur_split].i_start) {
            ggml_backend_t split_backend = sched->backends[sched->splits[cur_split].backend_id];
            GGML_LOG_DEBUG("\n## SPLIT #%d: %s # %d inputs", cur_split, ggml_backend_name(split_backend),
                sched->splits[cur_split].n_inputs);
            for (int j = 0; j < sched->splits[cur_split].n_inputs; j++) {
                if (j == 0) {
                    GGML_LOG_DEBUG(": ");
                }
                GGML_LOG_DEBUG("[%s (%5.5s)] ", sched->splits[cur_split].inputs[j]->name,
                    fmt_size(ggml_nbytes(sched->splits[cur_split].inputs[j])));
            }
            GGML_LOG_DEBUG("\n");
            cur_split++;
        }
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        if (sched->debug > 1) {
            ggml_backend_t tensor_backend = ggml_backend_sched_get_tensor_backend(sched, node);
            GGML_LOG_DEBUG("node #%3d (%10.10s): %20.20s (%5.5s) [%5.5s %8.8s] use=%d,c=%d:", i, ggml_op_desc(node), node->name,
                fmt_size(ggml_nbytes(node)), tensor_backend ? ggml_backend_name(tensor_backend) : "NULL", GET_CAUSE(node),
                graph->use_counts[ggml_hash_find(&graph->visited_hash_set, node)], node->flags & GGML_TENSOR_FLAG_COMPUTE ? 1 : 0);
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                size_t src_id = ggml_hash_find(&sched->hash_set, src);
                int src_backend_id = (src_id != GGML_HASHSET_FULL && ggml_bitset_get(sched->hash_set.used, src_id))
                    ? sched->hv_tensor_backend_ids[src_id] : -1;
                ggml_backend_t src_backend = src_backend_id != -1 ? sched->backends[src_backend_id] : NULL;
                GGML_LOG_DEBUG(" %20.20s (%5.5s) [%5.5s %8.8s]", src->name,
                    fmt_size(ggml_nbytes(src)), src_backend ? ggml_backend_name(src_backend) : "NULL", GET_CAUSE(src));
            }
            GGML_LOG_DEBUG("\n");
        }
    }
}

static bool ggml_backend_sched_buffer_supported(ggml_backend_sched_t sched, struct ggml_tensor * t, int backend_id) {
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    ggml_backend_buffer_type_t buft = NULL;

    if (buf) {
        // the tensor is already allocated
        buft = buf->buft;
    } else {
        // see if the tensor already has a backend assigned, and use the buffer type of that backend
        int tensor_backend_id = tensor_backend_id(t);
        if (tensor_backend_id == -1 && t->view_src) {
            tensor_backend_id = tensor_backend_id(t->view_src);
        }
        if (tensor_backend_id != -1) {
            buft = sched->bufts[tensor_backend_id];
        }
    }

    return buft != NULL && ggml_backend_supports_buft(sched->backends[backend_id], buft);
}

static void ggml_backend_sched_set_if_supported(ggml_backend_sched_t sched, struct ggml_tensor * node, int cur_backend_id, int * node_backend_id) {
    if (ggml_backend_supports_op(sched->backends[cur_backend_id], node)) {
        *node_backend_id = cur_backend_id;
        SET_CAUSE(node, "2.sup");
    }
}

// assigns backends to ops and splits the graph into subgraphs that can be computed on the same backend
int ggml_backend_sched_lower_moe_exact_splits(
        struct ggml_cgraph * graph,
        const int          * split_starts,
        const int          * split_ends,
        int                  n_splits,
        bool                 force_sync) {
    if (graph == NULL || graph->n_nodes <= 0) {
        return 0;
    }
    struct exact_node_ref {
        struct ggml_tensor * node;
        int                  idx;
        int                  mode;
    };
    std::vector<exact_node_ref> exact_nodes;
    for (int i = 0; i < graph->n_nodes; ++i) {
        struct ggml_tensor * node = graph->nodes[i];
        if (node == NULL || node->op != GGML_OP_MOE_OG_SLOTS) {
            continue;
        }
        const int mode = ((const int32_t *) node->op_params)[5];
        if (mode == GGML_MOE_OG_MODE_EXACT_BEGIN || mode == GGML_MOE_OG_MODE_EXACT_WAIT ||
                mode == GGML_MOE_OG_MODE_EXACT_WAIT_UP || mode == GGML_MOE_OG_MODE_EXACT_WAIT_DOWN) {
            exact_nodes.push_back({ node, i, mode });
        }
    }
    if (exact_nodes.empty()) {
        return 0;
    }
    // Clear previous lowering marks so re-splitting a graph after backend changes computes a fresh decision.
    for (const auto & en : exact_nodes) {
        ((int32_t *) en.node->op_params)[8] &= ~GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED;
    }
    auto split_of_idx = [&](int idx) -> int {
        if (split_starts == NULL || split_ends == NULL || n_splits <= 0) {
            return -1;
        }
        for (int s = 0; s < n_splits; ++s) {
            if (idx >= split_starts[s] && idx < split_ends[s]) {
                return s;
            }
        }
        return -1;
    };
    auto src0_matches = [](const struct ggml_tensor * consumer, const struct ggml_tensor * producer) -> bool {
        if (consumer == NULL || producer == NULL || consumer->src[0] == NULL) {
            return false;
        }
        return consumer->src[0] == producer || consumer->src[0]->view_src == producer;
    };

    int n_lowered = 0;
    for (size_t bi = 0; bi < exact_nodes.size(); ++bi) {
        if (exact_nodes[bi].mode != GGML_MOE_OG_MODE_EXACT_BEGIN) {
            continue;
        }
        struct ggml_tensor * beg = exact_nodes[bi].node;
        const int idx_b = exact_nodes[bi].idx;
        const int s_b   = split_of_idx(idx_b);
        const int32_t * bp = (const int32_t *) beg->op_params;
        const int row       = bp[0];
        const int layer     = bp[1];
        const bool proj_pipe = (bp[8] & GGML_MOE_OG_EXACT_FLAG_PROJ_PIPE) != 0;

        struct ggml_tensor * w_node   = NULL;
        struct ggml_tensor * wup_node = NULL;
        struct ggml_tensor * wdn_node = NULL;
        int idx_w = -1, idx_wup = -1, idx_wdn = -1;

        for (size_t wi = 0; wi < exact_nodes.size(); ++wi) {
            const auto & cand = exact_nodes[wi];
            const int32_t * cp = (const int32_t *) cand.node->op_params;
            if (cp[0] != row || cp[1] != layer) {
                continue;
            }
            if (!proj_pipe && cand.mode == GGML_MOE_OG_MODE_EXACT_WAIT && src0_matches(cand.node, beg)) {
                w_node = cand.node;
                idx_w  = cand.idx;
                break;
            }
            if (proj_pipe && cand.mode == GGML_MOE_OG_MODE_EXACT_WAIT_UP && src0_matches(cand.node, beg)) {
                wup_node = cand.node;
                idx_wup  = cand.idx;
            }
        }
        if (proj_pipe && wup_node != NULL) {
            for (size_t di = 0; di < exact_nodes.size(); ++di) {
                const auto & cand = exact_nodes[di];
                const int32_t * cp = (const int32_t *) cand.node->op_params;
                if (cand.mode == GGML_MOE_OG_MODE_EXACT_WAIT_DOWN && cp[0] == row && cp[1] == layer &&
                        src0_matches(cand.node, wup_node)) {
                    wdn_node = cand.node;
                    idx_wdn  = cand.idx;
                    break;
                }
            }
        }

        const int idx_end = proj_pipe ? idx_wdn : idx_w;
        bool nested_begin = false;
        if (idx_end > idx_b) {
            for (size_t oi = 0; oi < exact_nodes.size(); ++oi) {
                if (exact_nodes[oi].mode == GGML_MOE_OG_MODE_EXACT_BEGIN &&
                        exact_nodes[oi].idx > idx_b && exact_nodes[oi].idx < idx_end) {
                    nested_begin = true;
                    break;
                }
            }
        }

        bool can_overlap = !force_sync && s_b >= 0 && !nested_begin;
        if (!proj_pipe) {
            can_overlap = can_overlap && w_node != NULL && idx_w > idx_b && split_of_idx(idx_w) == s_b;
        } else {
            can_overlap = can_overlap && wup_node != NULL && wdn_node != NULL &&
                          idx_wup > idx_b && idx_wdn > idx_wup &&
                          split_of_idx(idx_wup) == s_b && split_of_idx(idx_wdn) == s_b;
        }

        if (!can_overlap) {
            ((int32_t *) beg->op_params)[8] |= GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED;
            if (w_node != NULL)   { ((int32_t *) w_node->op_params)[8]   |= GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED; }
            if (wup_node != NULL) { ((int32_t *) wup_node->op_params)[8] |= GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED; }
            if (wdn_node != NULL) { ((int32_t *) wdn_node->op_params)[8] |= GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED; }
            n_lowered++;
        }
    }
    return n_lowered;
}

void ggml_backend_sched_split_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    // reset splits
    sched->moe_cache_device_graph = false;
    sched->n_splits = 0;
    sched->n_graph_inputs = 0;
    sched->is_reset = false;
    // fork ROUNDPREP: unique across plans, so a plan's serial can never come back to a value recorded for another graph
    static std::atomic<uint64_t> g_split_serial{0};
    sched->split_serial = ++g_split_serial;

    struct ggml_init_params params = {
        /* .mem_size =   */ sched->context_buffer_size,
        /* .mem_buffer = */ sched->context_buffer,
        /* .no_alloc =   */ true
    };

    ggml_free(sched->ctx);
    sched->ctx = NULL;

    // the split context (the scheduler's own and each spare plan's) is sized for the graph it splits: the same bound as the scheduler's own buffer
    // (MAX_SPLIT_INPUTS*2 tensors per possible split, one split per node) with this graph's nodes and leafs in place of
    // graph_size, capped at the scheduler's own size
    {
        const size_t n_obj  = (size_t) (graph->n_nodes + graph->n_leafs) * (GGML_SCHED_MAX_SPLIT_INPUTS*2 + 1) + 1024;
        const size_t needed = std::min(sched->context_buffer_size_max,
                n_obj * sched->n_copies * ggml_tensor_overhead() + ggml_graph_overhead_custom(sched->graph_size_cfg, false));
        if (sched->context_buffer_size < needed) {
            // the expert streamer may still write through tensor copies in the old buffer
            ggml_sched_xs_idle(sched->xs);
            ggml_sched_xs_sync(sched->xs);
            free(sched->context_buffer);
            // input copies recorded in the old buffer must not be reused (a caller that splits without a reset)
            memset(sched->hv_tensor_copies, 0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
            sched->context_buffer      = (char *) malloc(needed);
            sched->context_buffer_size = needed;
            if (sched->context_buffer == NULL) {
                GGML_ABORT("%s: failed to allocate %.1f MiB of host memory for the graph split context\n", __func__,
                        needed / (1024.0 * 1024.0));
            }
            GGML_LOG_DEBUG("%s: [SCHEDMEM] sched %p split context grown to %.1f MiB (%d nodes, %d leafs)\n", __func__,
                    (void *) sched, needed / (1024.0 * 1024.0), graph->n_nodes, graph->n_leafs);
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                GGML_LOG_INFO("%s: split context %.1f MiB for %d nodes + %d leafs (full size %.1f MiB)\n", __func__,
                        needed / (1024.0 * 1024.0), graph->n_nodes, graph->n_leafs, sched->context_buffer_size_max / (1024.0 * 1024.0));
            }
        }
        params.mem_size   = sched->context_buffer_size;
        params.mem_buffer = sched->context_buffer;
    }

    sched->ctx = ggml_init(params);
    if (sched->ctx == NULL) {
        GGML_ABORT("%s: failed to initialize context\n", __func__);
    }

    graph->uid = ggml_graph_next_uid();

    // [Q4P_ROUND] Do not offload a host-input-leaf GET_ROWS (e.g. target verify's tok_embd) to CUDA when
    // the graph also has an unpinned host-weight GET_ROWS (e.g. per_layer_token_embd) that forces a CPU split:
    // putting embd0 on CUDA ahead of CPU ple_emb splits verify into CUDA0 -> sync -> CPU -> CUDA0.
    bool allow_pinned_input_get_rows = true;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (node->op == GGML_OP_GET_ROWS && node->src[0] && node->src[0]->buffer &&
            node->src[0]->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
            ggml_backend_buffer_is_host(node->src[0]->buffer)) {
            bool pinned_ok = false;
            for (int b = 0; b < sched->n_backends && !pinned_ok; ++b) {
                pinned_ok = ggml_backend_sched_pinned_host_get_rows_ok(sched, node, b, true);
            }
            if (!pinned_ok) {
                allow_pinned_input_get_rows = false;
                break;
            }
        }
    }

    // pass 1: assign backends to ops with pre-allocated inputs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        int * leaf_backend_id = &tensor_backend_id(leaf);
        // do not overwrite user assignments
        if (*leaf_backend_id == -1) {
            *leaf_backend_id = ggml_backend_sched_backend_id_from_cur(sched, leaf, allow_pinned_input_get_rows);
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * node_backend_id = &tensor_backend_id(node);
        // do not overwrite user assignments
        if (*node_backend_id == -1) {
            *node_backend_id = ggml_backend_sched_backend_id_from_cur(sched, node, allow_pinned_input_get_rows);

#if 0
            // src
            if (node->op == GGML_OP_NONE) {
                continue;
            }

            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }
                int * src_backend_id = &tensor_backend_id(src);
                if (*src_backend_id == -1) {
                    *src_backend_id = ggml_backend_sched_backend_id_from_cur(sched, src);
                }
            }
#endif
        }
    }

    // pass 2: expand current backend assignments
    // assign the same backend to adjacent nodes
    // expand gpu backends (i.e. non last prio) up and down, ignoring cpu (the lowest priority backend)
    // thus, cpu will never be used unless weights are on cpu, or there are no gpu ops between cpu ops
    // ops unsupported by the backend being expanded will be left unassigned so that they can be assigned later when the locations of its inputs are known
    // expand gpu down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand gpu up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                if (*node_backend_id == sched->n_backends - 1) {
                    // skip cpu (lowest prio backend)
                    cur_backend_id = -1;
                } else {
                    cur_backend_id = *node_backend_id;
                }
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest down
    {
        int cur_backend_id = -1;
        for (int i = 0; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }
    // expand rest up
    {
        int cur_backend_id = -1;
        for (int i = graph->n_nodes - 1; i >= 0; i--) {
            struct ggml_tensor * node = graph->nodes[i];
            if (ggml_is_view_op(node->op)) {
                continue;
            }
            int * node_backend_id = &tensor_backend_id(node);
            if (*node_backend_id != -1) {
                cur_backend_id = *node_backend_id;
            } else if (cur_backend_id != -1) {
                ggml_backend_sched_set_if_supported(sched, node, cur_backend_id, node_backend_id);
            }
        }
    }

    // pass 3: upgrade nodes to higher prio backends with compatible buffer types
    // if the tensor is already in the same buffer type (*) as another higher priority backend, we should move it there
    // however, we also need to verify that the sources are in compatible buffer types
    // (*) the actual requirement is more relaxed, the buffer type of the backend should be supported by all the users of this tensor further down the graph
    // however, this is slow to verify, so we have a more strict requirement that the buffer type is the same
    // this is not uncommon since multiple backends can use host memory, with the same buffer type (eg. BLAS and CPU)
    // additionally, set remaining unassigned nodes to the backend with the most supported inputs
    // only nodes that could not be assigned during expansion due to the backend not supporting the op should be unassigned at this point
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view_op(node->op)) {
            continue;
        }
        int * node_backend_id = &tensor_backend_id(node);
        if (*node_backend_id == -1) {
            // unassigned node: find the backend with the most supported inputs
            int n_supported_best = -1;
            for (int b = 0; b < sched->n_backends; b++) {
                if (ggml_backend_supports_op(sched->backends[b], node)) {
                    int n_supported = 0;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if ((tensor_backend_id(src) != -1 || tensor_backend_id(src->view_src) != -1) && ggml_backend_sched_buffer_supported(sched, src, b)) {
                            n_supported++;
                        }
                    }
                    if (n_supported > n_supported_best) {
                        n_supported_best = n_supported;
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.best");
                    }
                }
            }
        } else {
            // assigned node: upgrade to higher prio backend if possible
            for (int b = 0; b < *node_backend_id; b++) {
                if (sched->bufts[b] == sched->bufts[*node_backend_id] && ggml_backend_supports_op(sched->backends[b], node)) {
                    bool supported = true;
                    for (int j = 0; j < GGML_MAX_SRC; j++) {
                        struct ggml_tensor * src = node->src[j];
                        if (src == NULL) {
                            continue;
                        }
                        if (!ggml_backend_sched_buffer_supported(sched, src, b)) {
                            supported = false;
                            break;
                        }
                    }
                    if (supported) {
                        *node_backend_id = b;
                        SET_CAUSE(node, "3.upg");
                        break;
                    }
                }
            }
        }
    }

    // pass 4: assign backends to remaining src from dst and view_src
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int * cur_backend_id = &tensor_backend_id(node);
        if (node->view_src != NULL && *cur_backend_id == -1) {
            *cur_backend_id = tensor_backend_id(node->view_src);
            SET_CAUSE(node, "4.vsrc");
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            int * src_backend_id = &tensor_backend_id(src);
            if (*src_backend_id == -1) {
                if (src->view_src != NULL) {
                    // views are always on the same backend as the source
                    *src_backend_id = tensor_backend_id(src->view_src);
                    SET_CAUSE(src, "4.vsrc");
                } else {
                    *src_backend_id = *cur_backend_id;
                    SET_CAUSE(src, "4.cur");
                }
            }
        }
        // if the node is still unassigned, assign it to the first backend that supports it
        for (int b = 0; b < sched->n_backends && *cur_backend_id == -1; b++) {
            ggml_backend_sched_set_if_supported(sched, node, b, cur_backend_id);
        }
        GGML_ASSERT(*cur_backend_id != -1);
    }

    // pass 5: split graph, find tensors that need to be copied
    {
        int i_split = 0;
        struct ggml_backend_sched_split * split = &sched->splits[0];
        // find the backend of the first split, skipping view ops
        int i = 0;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];
            if (!ggml_is_view_op(node->op)) {
                split->backend_id = tensor_backend_id(node);
                break;
            }
        }
        split->i_start = 0;
        split->n_inputs = 0;
        int cur_backend_id = split->backend_id;
        bool split_has_nodes = false;
        for (; i < graph->n_nodes; i++) {
            struct ggml_tensor * node = graph->nodes[i];

            if (ggml_is_view_op(node->op)) {
                continue;
            }

            const int node_backend_id = tensor_backend_id(node);

            GGML_ASSERT(node_backend_id != -1); // all nodes should be assigned by now, this can happen if there is no CPU fallback

            // check if we should start a new split based on the sources of the current node
            // this also applies to a split without inputs, e.g. one that follows a split that only writes to a host buffer
            bool need_new_split = false;
            if (node_backend_id == cur_backend_id && split_has_nodes) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    struct ggml_tensor * src = node->src[j];
                    if (src == NULL) {
                        continue;
                    }
                    // check if a weight is on a different and incompatible backend
                    // by starting a new split, the memory of the previously offloaded weights can be reused
                    if (src->buffer != NULL && src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                        int src_backend_id = tensor_backend_id(src);
                        if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id) &&
                            !(j == 0 && ggml_backend_sched_moe_device_supports(sched, node, cur_backend_id)) &&
                            !(j == 0 && ggml_backend_sched_pinned_host_get_rows_ok(sched, node, cur_backend_id, allow_pinned_input_get_rows))) {
                            need_new_split = true;
                            break;
                        }
                    }
                }
            }

            if (node_backend_id != cur_backend_id || need_new_split) {
                split->i_end = i;
                i_split++;
                if (i_split >= sched->splits_capacity) {
                    int old_cap = sched->splits_capacity;
                    sched->splits_capacity *= 2;
                    sched->splits = (ggml_backend_sched_split *)
                        realloc(sched->splits, sched->splits_capacity * sizeof(struct ggml_backend_sched_split));
                    GGML_ASSERT(sched->splits != NULL);
                    for (int k = old_cap; k < sched->splits_capacity; k++) {
                        memset(&sched->splits[k], 0, sizeof(struct ggml_backend_sched_split));
                    }
                }
                split = &sched->splits[i_split];
                split->backend_id = node_backend_id;
                split->i_start = i;
                split->n_inputs = 0;
                cur_backend_id = node_backend_id;
            }
            split_has_nodes = true;

            // find inputs that are not on the same backend
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * src = node->src[j];
                if (src == NULL) {
                    continue;
                }

                size_t src_id = hash_id(src);
                const int src_backend_id = sched->hv_tensor_backend_ids[src_id];
                GGML_ASSERT(src_backend_id != -1); // all inputs should be assigned by now

                if (src_backend_id != cur_backend_id && !ggml_backend_sched_buffer_supported(sched, src, cur_backend_id) &&
                    !(j == 0 && ggml_backend_sched_moe_device_supports(sched, node, cur_backend_id)) &&
                    !(j == 0 && ggml_backend_sched_pinned_host_get_rows_ok(sched, node, cur_backend_id, allow_pinned_input_get_rows))) {
                    // Match monolithic _exps.weight, [B2] _exps_hot/_exps_cold.weight, and [N-BUCKET] _exps_b[0-7].weight
                    const char * nb_pos = strstr(src->name, "_exps_b");
                    const bool is_nb_exps = nb_pos != NULL &&
                            nb_pos[7] >= '0' && nb_pos[7] <= '7' &&
                            strcmp(nb_pos + 8, ".weight") == 0;
                    const bool is_exps_weight =
                            strstr(src->name, "_exps.weight") != NULL ||
                            strstr(src->name, "_exps_hot.weight") != NULL ||
                            strstr(src->name, "_exps_cold.weight") != NULL ||
                            is_nb_exps;
                    // create a copy of the input in the split's backend
                    if (tensor_id_copy(src_id, cur_backend_id, 0) == NULL) {
                        ggml_backend_t backend = sched->backends[cur_backend_id];
                        for (int c = 0; c < sched->n_copies; c++) {
                            struct ggml_tensor * tensor_copy = ggml_dup_tensor_layout(sched->ctx, src);
                            if (ggml_kq_mask_window(src) > 0) { // a copy has no op_params, and this mark is for the backend that reads it
                                ggml_kq_mask_set_window(tensor_copy, ggml_kq_mask_window(src));
                            }
                            // fork: arena expert planes use a host stride; device copies are packed.
                            if (sched->callback_copy && is_exps_weight &&
                                    (ggml_is_contiguous_2(src) && src->nb[1] == ggml_row_size(src->type, src->ne[0])) && src->ne[3] == 1) {
                                tensor_copy->nb[2] = src->nb[1] * src->ne[1];
                                tensor_copy->nb[3] = tensor_copy->nb[2] * src->ne[2];
                            }
                            ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), src->name, c);
                            if (sched->n_copies > 1 || (sched->preserve_output_copies && (src->flags & GGML_TENSOR_FLAG_OUTPUT))) {
                                ggml_set_input(tensor_copy);
                                ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                            }
                            tensor_id_copy(src_id, cur_backend_id, c) = tensor_copy;
                            SET_CAUSE(tensor_copy, "4.cpy");
                        }
                        int n_inputs = split->n_inputs++;
                        if (n_inputs >= split->inputs_capacity) {
                            ggml_backend_sched_split_inputs_grow(split);
                        }
                        split->inputs[n_inputs] = src;
                    } else if (sched->callback_copy && src->buffer != NULL &&
                               src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && is_exps_weight) {
                        // fork: the copy callback uploads only the experts this split's ids select, so an expert weight
                        // that an earlier split already copied (a looped model visits one physical layer several times)
                        // must be copied again for this split; otherwise its experts are the earlier visit's set and the
                        // rest of the copy holds stale bytes (10ink NaN at pos 3730, --cpu-moe --op-offload)
                        bool listed = false;
                        for (int k = 0; k < split->n_inputs; k++) {
                            if (split->inputs[k] == src) {
                                listed = true;
                                break;
                            }
                        }
                        if (!listed) {
                            static bool logged = false;
                            if (!logged) {
                                logged = true;
                                GGML_LOG_INFO("%s: expert weight %s is read by more than one split; it is copied again for each\n",
                                        __func__, src->name);
                            }
                            int n_inputs = split->n_inputs++;
                            if (n_inputs >= split->inputs_capacity) {
                                ggml_backend_sched_split_inputs_grow(split);
                            }
                            split->inputs[n_inputs] = src;
                        }
                    }
                    // inputs of nodes that are not computed (e.g. the unselected branches of ggml_build_forward_select)
                    // stay in the split so that the allocation does not change, but they do not need to be copied
                    if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                        sched->hv_tensor_requires_copy[src_id] = true;
                    }
                    node->src[j] = tensor_id_copy(src_id, cur_backend_id, sched->cur_copy);
                }
            }
        }
        split->i_end = graph->n_nodes;
        sched->n_splits = i_split + 1;
    }

    // fork (NANO-EXACT-PF B4): if any exact-PF BEGIN..WAIT (or BEGIN..WAIT_UP..WAIT_DOWN) interval crosses a
    // scheduler split or runs under callback_eval, lower that interval to synchronous main-stream execution before
    // optimization, allocation, and CUDA graph capture so no split can lose its matching BEGIN token.
    {
        bool has_exact_pf = false;
        for (int i = 0; i < graph->n_nodes; ++i) {
            struct ggml_tensor * node = graph->nodes[i];
            if (node != NULL && node->op == GGML_OP_MOE_OG_SLOTS) {
                const int mode = ((const int32_t *) node->op_params)[5];
                if (mode >= GGML_MOE_OG_MODE_EXACT_BEGIN && mode <= GGML_MOE_OG_MODE_EXACT_WAIT_DOWN) {
                    has_exact_pf = true;
                    break;
                }
            }
        }
        if (has_exact_pf) {
            std::vector<int> s_beg(sched->n_splits);
            std::vector<int> s_end(sched->n_splits);
            for (int i = 0; i < sched->n_splits; ++i) {
                s_beg[i] = sched->splits[i].i_start;
                s_end[i] = sched->splits[i].i_end;
            }
            ggml_backend_sched_lower_moe_exact_splits(graph, s_beg.data(), s_end.data(), sched->n_splits, sched->callback_eval != NULL);
        }
    }

    if (sched->debug) {
        ggml_backend_sched_print_assignments(sched, graph);
    }

    // pass 6: collect all input tensors into graph_inputs
    //         this includes inputs not consumed by any node (e.g. the embeddings input of a text-only batch) so that
    //         the graph composition does not depend on which inputs are used, which would otherwise cause graph
    //         reallocations when switching between different types of batches [GGML_SCHED_DEBUG_REALLOC]
    if (sched->n_copies > 1) {
        for (int i = 0; i < graph->n_leafs; i++) {
            struct ggml_tensor * leaf = graph->leafs[i];
            if ((leaf->flags & GGML_TENSOR_FLAG_INPUT) == 0) {
                continue;
            }

            const size_t leaf_id = hash_id(leaf);
            const int leaf_backend_id = tensor_backend_id(leaf);
            GGML_ASSERT(leaf_backend_id != -1); // all leafs should be assigned by now

            if (tensor_id_copy(leaf_id, leaf_backend_id, 0) == NULL) {
                ggml_backend_t backend = sched->backends[leaf_backend_id];
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * tensor_copy;
                    if (c == sched->cur_copy) {
                        tensor_copy = leaf; // use the original tensor as the current copy
                    } else {
                        tensor_copy = ggml_dup_tensor_layout(sched->ctx, leaf);
                        ggml_format_name(tensor_copy, "%s#%s#%d", ggml_backend_name(backend), leaf->name, c);
                    }
                    ggml_set_input(tensor_copy);
                    ggml_set_output(tensor_copy); // prevent ggml-alloc from overwriting the tensor
                    tensor_id_copy(leaf_id, leaf_backend_id, c) = tensor_copy;
                    SET_CAUSE(tensor_copy, "6.cpy");
                }
            }

            int n_graph_inputs = sched->n_graph_inputs++;
            if (n_graph_inputs >= sched->graph_inputs_capacity) {
                ggml_backend_sched_graph_inputs_grow(sched);
            }
            sched->graph_inputs[n_graph_inputs] = leaf;
        }
    }

    // swap node_backend_ids and leaf _backend_ids with prevs
    {
        int * tmp = sched->node_backend_ids;
        sched->node_backend_ids = sched->prev_node_backend_ids;
        sched->prev_node_backend_ids = tmp;

        tmp = sched->leaf_backend_ids;
        sched->leaf_backend_ids = sched->prev_leaf_backend_ids;
        sched->prev_leaf_backend_ids = tmp;
    }

    // optimize the split graphs and collect the allocation dependencies and scratch tensors added by the backends
    // this needs to happen before we make graph_copy, so they are in sync
    // TODO: this may create many small allocations in the scheduler, restructure to use a flat array
    struct optimize_state {
        ggml_context * ctx;
        // node -> tensors kept allocated until the node has been computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> alloc_deps;
        // node -> scratch tensors allocated before the node is computed
        std::unordered_map<ggml_tensor *, std::vector<ggml_tensor *>> scratch;
    } opt_state;
    opt_state.ctx = sched->ctx;

    struct ggml_backend_graph_optimize_params opt_params = {
        /* .add_alloc_dep = */ [](void * user_data, ggml_tensor * tensor, ggml_tensor * until) {
            auto & state = *(optimize_state *) user_data;
            std::vector<ggml_tensor *> & keep = state.alloc_deps[until];
            if (std::find(keep.begin(), keep.end(), tensor) == keep.end()) {
                keep.push_back(tensor);
            }
        },
        /* .add_scratch   = */ [](void * user_data, size_t nbytes, ggml_tensor * first, ggml_tensor * last) {
            auto & state = *(optimize_state *) user_data;
            GGML_ASSERT(nbytes > 0);
            ggml_tensor * t = ggml_new_tensor_1d(state.ctx, GGML_TYPE_I8, (int64_t) nbytes);
            std::vector<ggml_tensor *> & first_scratch = state.scratch[first];
            ggml_format_name(t, "scratch-%zu (%s)", first_scratch.size(), first->name);
            first_scratch.push_back(t);
            // the scratch tensor has no other users, the dep at `last` is what frees it
            state.alloc_deps[last].push_back(t);
            return t;
        },
        /* .user_data     = */ &opt_state,
        /* .has_eval_callback = */ sched->callback_eval != NULL,
    };

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];
        split->graph = ggml_graph_view(graph, split->i_start, split->i_end);

        ggml_backend_graph_optimize(sched->backends[split->backend_id], &split->graph, &opt_params);
    }

    // place the host expert weight copies in the expert stream ring (ggml-alloc skips tensors that have data)
    ggml_sched_xs_place(sched);
    const auto & alloc_deps = opt_state.alloc_deps;

    // each dep is added to graph_copy as a GGML_OP_NONE node with the kept tensors as srcs
    int n_dep_nodes = 0;
    for (const auto & it : alloc_deps) {
        n_dep_nodes += (it.second.size() + GGML_MAX_SRC - 1) / GGML_MAX_SRC;
    }

    // each scratch tensor is added to graph_copy as a GGML_OP_NONE node right before its first user
    // scratch tensors not yet added to graph_copy
    std::unordered_set<ggml_tensor *> scratch_pending;
    for (const auto & it : opt_state.scratch) {
        scratch_pending.insert(it.second.begin(), it.second.end());
    }
    const int n_scratch_nodes = (int) scratch_pending.size();

    int total_inputs = sched->n_graph_inputs;
    for (int i = 0; i < sched->n_splits; i++) {
        total_inputs += sched->splits[i].n_inputs;
    }
    int graph_size = std::max(graph->n_nodes, graph->n_leafs) + total_inputs * 2 * sched->n_copies + n_dep_nodes + n_scratch_nodes;

    // remember the actual graph_size for performing reallocation checks later
    sched->prev_graph_size = sched->graph_size;
    sched->graph_size = graph_size;

    if (sched->graph.size < graph_size) {
        sched->graph.size = graph_size;
        sched->graph.nodes = (ggml_tensor **) realloc(sched->graph.nodes, graph_size * sizeof(struct ggml_tensor *));
        sched->graph.leafs = (ggml_tensor **) realloc(sched->graph.leafs, graph_size * sizeof(struct ggml_tensor *));
        GGML_ASSERT(sched->graph.nodes != NULL);
        GGML_ASSERT(sched->graph.leafs != NULL);
    }
    sched->graph.n_nodes = 0;
    sched->graph.n_leafs = 0;

    struct ggml_cgraph * graph_copy = &sched->graph;

    int n_dep_nodes_added = 0;

    for (int i = 0; i < sched->n_splits; i++) {
        struct ggml_backend_sched_split * split = &sched->splits[i];

        // add inputs to the graph copy so that they are allocated by ggml-alloc at the start of the split
        for (int j = 0; j < split->n_inputs; j++) {
            assert(graph_copy->size > (graph_copy->n_nodes + 1));

            struct ggml_tensor * input = split->inputs[j];
            const size_t input_id = hash_id(input);
            struct ggml_tensor * input_cpy = tensor_id_copy(input_id, split->backend_id, sched->cur_copy);

            // add a dependency to the input source so that it is not freed before the copy is done
            struct ggml_tensor * input_dep = ggml_view_tensor(sched->ctx, input);
            input_dep->src[0] = input;
            sched->node_backend_ids[graph_copy->n_nodes] = sched->hv_tensor_backend_ids[input_id];
            graph_copy->nodes[graph_copy->n_nodes++] = input_dep;

            // add a dependency to the input copy so that it is allocated at the start of the split
            sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
            graph_copy->nodes[graph_copy->n_nodes++] = input_cpy;
        }

        for (int j = split->i_start; j < split->i_end; j++) {
            // add the scratch tensors first so that they are allocated before this node is computed
            if (!scratch_pending.empty()) {
                auto it = opt_state.scratch.find(graph->nodes[j]);
                if (it != opt_state.scratch.end()) {
                    for (ggml_tensor * t : it->second) {
                        assert(graph_copy->size > graph_copy->n_nodes);
                        sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                        graph_copy->nodes[graph_copy->n_nodes++] = t;
                        scratch_pending.erase(t);
                    }
                }
            }

            assert(graph_copy->size > graph_copy->n_nodes);
            sched->node_backend_ids[graph_copy->n_nodes] = tensor_backend_id(graph->nodes[j]);
            graph_copy->nodes[graph_copy->n_nodes++] = graph->nodes[j];

            if (alloc_deps.empty()) {
                continue;
            }

            // add a dependency node so that the kept tensors are not freed before this node is computed
            auto it = alloc_deps.find(graph->nodes[j]);
            if (it != alloc_deps.end()) {
                const std::vector<ggml_tensor *> & keep = it->second;
                for (size_t k = 0; k < keep.size(); k += GGML_MAX_SRC) {
                    struct ggml_tensor * dep = ggml_view_tensor(sched->ctx, keep[k]);
                    for (size_t s = 0; s < GGML_MAX_SRC && k + s < keep.size(); s++) {
                        // a scratch tensor freed before it was allocated: its `last` comes before its `first`
                        GGML_ASSERT(scratch_pending.count(keep[k + s]) == 0 && "add_scratch: last is before first");
                        dep->src[s] = keep[k + s];
                    }
                    assert(graph_copy->size > graph_copy->n_nodes);
                    sched->node_backend_ids[graph_copy->n_nodes] = split->backend_id;
                    graph_copy->nodes[graph_copy->n_nodes++] = dep;
                    n_dep_nodes_added++;
                }
            }
        }
    }

    // a mismatch means a backend added a dep with an `until` tensor that is not a node of the optimized graph
    GGML_ASSERT(n_dep_nodes_added == n_dep_nodes);
    // a scratch tensor left over means a backend passed a `first` tensor that is not a node of the optimized graph
    GGML_ASSERT(scratch_pending.empty() && "add_scratch: first is not a node of the graph");

    if (sched->n_copies > 1) {
        // add input copies as leafs so that they are allocated first
        for (int i = 0; i < sched->n_graph_inputs; i++) {
            struct ggml_tensor * input = sched->graph_inputs[i];
            size_t id = hash_id(input);
            int backend_id = tensor_backend_id(input);
            for (int c = 0; c < sched->n_copies; c++) {
                struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                assert(graph_copy->size > graph_copy->n_leafs);
                graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
            }
        }

        for (int i = 0; i < sched->n_splits; i++) {
            struct ggml_backend_sched_split * split = &sched->splits[i];
            int backend_id = split->backend_id;
            for (int j = 0; j < split->n_inputs; j++) {
                struct ggml_tensor * input = split->inputs[j];
                size_t id = hash_id(input);
                for (int c = 0; c < sched->n_copies; c++) {
                    struct ggml_tensor * input_cpy = tensor_id_copy(id, backend_id, c);
                    sched->leaf_backend_ids[graph_copy->n_leafs] = backend_id;
                    assert(graph_copy->size > graph_copy->n_leafs);
                    graph_copy->leafs[graph_copy->n_leafs++] = input_cpy;
                }
            }
        }
    }

    // add leafs from the original graph
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        sched->leaf_backend_ids[graph_copy->n_leafs] = tensor_backend_id(leaf);
        assert(graph_copy->size > graph_copy->n_leafs);
        graph_copy->leafs[graph_copy->n_leafs++] = leaf;
    }

    // set ids for all splits
    for (int i = 0; i < sched->n_splits; ++i) {
        sched->splits[i].graph.uid = ggml_graph_next_uid();
    }

    // Spilled MoE and hybrid CPU/GPU graphs split into one GPU segment per MoE layer
    // (30-64+ segments per forward pass across decode/verify batch shapes). Raise the
    // CUDA graph LRU cache floor so per-segment graphs stay resident
    // instead of thrashing the default 64-entry cap (explicit GGML_CUDA_GRAPH_MAX still wins).
    // GGML_SCHED_GRAPH_CACHE_FLOOR=1 (default off: the kept graphs take card memory that small cards planned for the cache).
    static const bool graph_cache_floor = [] {
        const char * e = getenv("GGML_SCHED_GRAPH_CACHE_FLOOR");
        return e != NULL && atoi(e) != 0;
    }();
    if (graph_cache_floor && sched->n_splits > 1) {
        int n_be_splits[GGML_SCHED_MAX_BACKENDS] = {};
        for (int i = 0; i < sched->n_splits; ++i) {
            const int bid = sched->splits[i].backend_id;
            if (bid >= 0 && bid < sched->n_backends) {
                n_be_splits[bid]++;
            }
        }
        typedef void (*set_graph_cache_min_t)(ggml_backend_t, size_t);
        for (int b = 0; b < sched->n_backends; ++b) {
            if (n_be_splits[b] <= 1) {
                continue;
            }
            ggml_backend_t be = sched->backends[b];
            ggml_backend_dev_t dev = be ? ggml_backend_get_device(be) : NULL;
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            size_t free_b = 0, total_b = 0;
            ggml_backend_dev_memory(dev, &free_b, &total_b);
            const size_t free_mib = total_b > 0 ? (free_b >> 20) : 8192;
            const size_t ns = (size_t) n_be_splits[b];
            const size_t want_graphs =
                    (free_mib < 4096) ? std::min<size_t>(256, std::max<size_t>(192, 2 * ns)) :
                                        std::min<size_t>(1024, std::max<size_t>(256, 4 * ns));
            if (want_graphs > sched->graph_cache_min_sent[b]) {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                if (reg != NULL) {
                    auto fn = (set_graph_cache_min_t) ggml_backend_reg_get_proc_address(
                        reg, "ggml_backend_cuda_set_graph_cache_min");
                    if (fn != NULL) {
                        fn(be, want_graphs);
                    }
                }
                sched->graph_cache_min_sent[b] = want_graphs;
                GGML_LOG_INFO("%s: GGML_SCHED_GRAPH_CACHE_FLOOR=1: %s keeps up to %zu CUDA graphs (%zu parts per pass)\n", __func__, ggml_backend_name(be), want_graphs, ns);
            }
        }
    }
}

static void ggml_backend_sched_pipe_tail_drain_internal(ggml_backend_sched_t sched);

static bool ggml_backend_sched_alloc_splits(ggml_backend_sched_t sched) {
    bool backend_ids_changed = false;
    for (int i = 0; i < sched->graph.n_nodes; i++) {
        if (sched->node_backend_ids[i] != sched->prev_node_backend_ids[i] &&
            sched->bufts[sched->node_backend_ids[i]] != sched->bufts[sched->prev_node_backend_ids[i]]) {
            backend_ids_changed = true;
            break;
        }
    }
    if (!backend_ids_changed) {
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            if (sched->leaf_backend_ids[i] != sched->prev_leaf_backend_ids[i] &&
                sched->bufts[sched->leaf_backend_ids[i]] != sched->bufts[sched->prev_leaf_backend_ids[i]]) {
                backend_ids_changed = true;
                break;
            }
        }
    }

    // allocate graph
    bool output_flags_changed = false;
    uint64_t output_flags_hash = 0;
    if (sched->preserve_output_copies) {
        output_flags_hash = 14695981039346656037ULL;
        const auto mix = [&](uint64_t v) {
            output_flags_hash ^= v;
            output_flags_hash *= 1099511628211ULL;
        };
        mix((uint64_t) sched->graph.n_nodes);
        mix((uint64_t) sched->graph.n_leafs);
        for (int i = 0; i < sched->graph.n_nodes; i++) {
            const struct ggml_tensor * n = sched->graph.nodes[i];
            mix((uint64_t) (n && (n->flags & GGML_TENSOR_FLAG_OUTPUT) ? 1 : 0));
            if (n) {
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    const struct ggml_tensor * s = n->src[j];
                    mix((uint64_t) (s && (s->flags & GGML_TENSOR_FLAG_OUTPUT) ? 1 : 0));
                }
            }
        }
        for (int i = 0; i < sched->graph.n_leafs; i++) {
            const struct ggml_tensor * l = sched->graph.leafs[i];
            mix((uint64_t) (l && (l->flags & GGML_TENSOR_FLAG_OUTPUT) ? 1 : 0));
        }
        if (!sched->preserve_output_hash_valid || output_flags_hash != sched->preserve_output_hash) {
            output_flags_changed = true;
        }
    } else {
        sched->preserve_output_hash_valid = false;
    }
    if (backend_ids_changed || output_flags_changed || !ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: failed to allocate graph, reserving (backend_ids_changed = %d)\n", __func__, backend_ids_changed);
#endif

        // a reallocation with an unchanged graph size means that the previous reservation was not sufficient
        const bool graph_size_changed = sched->prev_graph_size != sched->graph_size;

        if (sched->callback_realloc != NULL) {
            sched->callback_realloc(sched, &sched->graph, backend_ids_changed, graph_size_changed, sched->callback_realloc_user_data);
        }

        if (sched->debug_realloc > 0) {
            // we are interested only in situations where the graph was reallocated even though its size remained the same [GGML_SCHED_DEBUG_REALLOC]
            // example: https://github.com/ggml-org/llama.cpp/pull/17143
            const bool unexpected = !backend_ids_changed && !graph_size_changed;

            if (unexpected || sched->debug_realloc > 1) {
                GGML_ABORT("%s: unexpected graph reallocation (graph size = %d, nodes = %d, leafs = %d), debug_realloc = %d\n", __func__,
                        sched->graph_size, sched->graph.n_nodes, sched->graph.n_leafs, sched->debug_realloc);
            }
        }

        // the re-allocation may cause the split inputs to be moved to a different address
        // synchronize without ggml_backend_sched_synchronize to avoid changing cur_copy
        // fork: plan first. When the new plan fits the current buffers (nothing freed or grown), work still in
        // flight keeps valid memory and the new graph runs after it on the same stream, so the wait is skipped:
        // it drained the GPU for the host work that follows (~10 ms per prompt ubatch whose graph changed).
        // Only with one graph copy and backends unchanged. Opt-in (port, default off): GGML_SCHED_PLAN_FIRST=1; unset or 0
        // always waits and plans once with ggml_gallocr_reserve_n (the base path).
        // Default-ON plan-first (kill switch: GGML_SCHED_PLAN_FIRST=0 restores blocking sync before reserve).
        static const bool plan_first = [] { const char * e = getenv("GGML_SCHED_PLAN_FIRST"); return e == nullptr || atoi(e) != 0; }();
        int n_gpu = 0, n_other = 0;  // one CUDA device plus CPU: copies between devices are not ordered on one stream
        for (int i = 0; plan_first && i < sched->n_backends; i++) {
            ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[i]);
            const char * reg = dev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)) : "";
            if (strcmp(reg, "CUDA") == 0) {
                n_gpu++;
            } else if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                n_other++;
            }
        }
        const bool planned = plan_first && n_gpu == 1 && n_other == 0 && !backend_ids_changed && sched->n_copies == 1;
        const bool keep_running = planned &&
            ggml_gallocr_plan_fits(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids);
        if (!keep_running) {
            // Drain any in-flight async tail worker before syncing/re-reserving buffers.
            ggml_backend_sched_pipe_tail_drain_internal(sched);
        }
        for (int i = 0; i < sched->n_backends && !keep_running; i++) {
            ggml_backend_synchronize(sched->backends[i]);
        }

        // plan_fits has planned the graph already: back that plan instead of planning it again
        if (!(planned ? ggml_gallocr_reserve_planned(sched->galloc) :
                        ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids))) {
            GGML_LOG_ERROR("%s: failed to reserve graph buffers\n", __func__);
            return false;
        }
        if (!ggml_gallocr_alloc_graph(sched->galloc, &sched->graph)) {
            GGML_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            return false;
        }
    }
    if (sched->preserve_output_copies) {
        sched->preserve_output_hash = output_flags_hash;
        sched->preserve_output_hash_valid = true;
    }

    return true;
}

static bool ggml_backend_sched_is_host_weight(const struct ggml_tensor * t) {
    return t->buffer != NULL &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

static bool ggml_sched_upload_kernel_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_SCHED_UPLOAD_KERNEL");
        return e == nullptr || atoi(e) != 0;  // default on (POSTFIX trio 73.25 / 76.92 / 73.80 tok/s, identical words); 0 turns it off
    }();
    return on;
}
using ggml_sched_upload_fn_t = bool (*)(ggml_backend_t, const void *, ggml_tensor *, size_t);
static ggml_sched_upload_fn_t ggml_sched_upload_fn(ggml_backend_t backend) {
    if (ggml_backend_is_meta(backend)) {
        return ggml_backend_meta_upload_host_small;
    }
    static std::mutex mu;
    static std::vector<std::pair<ggml_backend_reg_t, ggml_sched_upload_fn_t>> cache;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mu);
    for (const auto & c : cache) {
        if (c.first == reg) {
            return c.second;
        }
    }
    auto fn = (ggml_sched_upload_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_host_small");
    cache.emplace_back(reg, fn);
    return fn;
}

// GGML_SCHED_UPLOAD_BATCH=1: the backend stages the small input copies above and launches them as one kernel when the
// scheduler calls this after the inputs of a split are staged (no-op for backends without the proc address).
using ggml_sched_upload_flush_fn_t = void (*)(ggml_backend_t);
static void ggml_sched_upload_flush(ggml_backend_t backend) {
    if (ggml_backend_is_meta(backend)) {
        ggml_backend_meta_upload_flush(backend);
        return;
    }
    static std::mutex mu;
    static std::vector<std::pair<ggml_backend_reg_t, ggml_sched_upload_flush_fn_t>> cache;
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (!reg) {
        return;
    }
    ggml_sched_upload_flush_fn_t fn = nullptr;
    {
        std::lock_guard<std::mutex> lock(mu);
        auto it = std::find_if(cache.begin(), cache.end(), [reg](const auto & c) { return c.first == reg; });
        if (it == cache.end()) {
            cache.emplace_back(reg, (ggml_sched_upload_flush_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_flush"));
            it = cache.end() - 1;
        }
        fn = it->second;
    }
    if (fn) {
        fn(backend);
    }
}

static bool ggml_sched_pipe_stage_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_SCHED_PIPE_STAGE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static int ggml_sched_pipe_trace_mode() {
    static const int mode = [] {
        const char * e = getenv("LLAMA_PP_PIPE_TRACE");
        return e == nullptr ? -1 : atoi(e);
    }();
    return mode;
}

static bool ggml_sched_pipe_threads_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_SCHED_PIPE_STAGE_THREADS");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

using ggml_peer_src_async_fn_t = bool (*)(
        ggml_backend_t, ggml_backend_t, const struct ggml_tensor *, struct ggml_tensor *, ggml_backend_event_t);

struct ggml_pipe_tail_stage_item {
    struct ggml_tensor * dst;
    const void *         src;
    size_t               nbytes;
};

struct ggml_pipe_tail_cb_item {
    struct ggml_tensor * dst = NULL;
    void * user_data = NULL;
    bool (*fn)(ggml_backend_t backend, struct ggml_tensor * dst, void * user_data) = NULL;
    void (*destroy)(void * user_data) = NULL;
};

static void ggml_pipe_tail_clear_cbs(std::vector<ggml_pipe_tail_cb_item> & cbs) {
    for (auto & cb : cbs) {
        if (cb.destroy != NULL) {
            cb.destroy(cb.user_data);
        }
    }
    cbs.clear();
}

static thread_local std::vector<ggml_pipe_tail_cb_item> * t_pipe_tail_capture = NULL;

static void ggml_pipe_tail_log_skip(const char * fmt, ...) {
    static std::mutex mu;
    static std::unordered_set<std::string> seen;
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    std::lock_guard<std::mutex> lk(mu);
    if (seen.size() < 16 && seen.emplace(buf).second) {
        GGML_LOG_WARN("[PP-PIPE-TAIL] skip %s\n", buf);
    }
}

struct ggml_pipe_tail_split {
    int                                 split_id = 0;
    struct ggml_cgraph                  graph    = {};
    std::vector<struct ggml_tensor *>   weight_inputs;
    std::vector<struct ggml_tensor *>   weight_cpys;
    std::vector<struct ggml_tensor *>   hash_keys;
    std::vector<ggml_bitset_t>          hash_used;
    std::vector<int32_t>                use_counts;
};

struct ggml_pipe_tail_slot {
    bool                                    busy          = false;
    int                                     pending_jobs  = 0;
    int                                     copy_id       = 0;
    int                                     tail_be_id    = -1;
    ggml_backend_t                          tail_backend  = NULL;
    ggml_backend_dev_t                      xfer_dev      = NULL;
    ggml_backend_event_t                    xfer_ev       = NULL;
    bool                                    xfer_ev_rec   = false;
    ggml_backend_event_t                    dst_ev        = NULL;
    bool                                    dst_ev_rec    = false;
    ggml_backend_event_t                    stage_ev      = NULL;
    bool                                    stage_used    = false;
    bool                                    pp_trace      = false;
    uint64_t                                pp_call_idx   = 0;
    ggml_moe_cache_api                      cache_api     = {};
    void *                                  cache_session = NULL;
    ggml_moe_expert_keep_policy             keep          = {};
    ggml_backend_sched_copy_callback        callback_copy = NULL;
    void *                                  callback_copy_user_data = NULL;
    std::vector<ggml_pipe_tail_stage_item>  stage_items;
    std::vector<ggml_pipe_tail_cb_item>     pre_cbs;
    std::vector<ggml_pipe_tail_split>       splits;
    std::vector<struct ggml_tensor>         tensors;
    std::vector<struct ggml_tensor *>       graph_ptrs;
    std::vector<std::pair<int, int>>        split_node_ranges; // [offset, count) in graph_ptrs
    std::vector<std::pair<int, int>>        split_leaf_ranges; // [offset, count) in graph_ptrs
};

struct ggml_pipe_tail_job {
    enum kind_t { TAIL_SPLITS, OWNED_FN } kind = TAIL_SPLITS;
    int    slot_idx = -1;
    void * user_data = NULL;
    bool (*fn)(void *) = NULL;
    void (*destroy)(void *) = NULL;
};

struct ggml_pipe_tail_state {
    ggml_backend_sched_t                       sched         = NULL;
    std::mutex                                 mu;
    std::condition_variable                    cv;
    std::thread                                worker;
    bool                                       started       = false;
    bool                                       stop          = false;
    bool                                       worker_active = false;
    bool                                       failed        = false;
    enum ggml_status                           last_status   = GGML_STATUS_SUCCESS;
    int                                        head_be_id    = -1;
    int                                        tail_be_id    = -1;
    ggml_backend_t                             tail_backend  = NULL;
    int                                        last_tail_copy   = -1;
    bool                                       last_tail_queued = false;
    ggml_pipe_tail_slot                        slots[GGML_SCHED_MAX_COPIES];
    std::deque<ggml_pipe_tail_job>             queue;
    std::unordered_map<const ggml_tensor *, int> tmp_map;
    std::vector<const ggml_tensor *>           tmp_bfs;
};

static bool ggml_pipe_tail_run_slot(ggml_pipe_tail_state * st, ggml_pipe_tail_slot & slot, enum ggml_status & err_out) {
    err_out = GGML_STATUS_SUCCESS;
    const int64_t t_all0 = slot.pp_trace ? ggml_time_us() : 0;

    struct worker_cache_scope {
        void * session;
        void (*leave)(void *);
        ggml_moe_cache_api previous_active;
        ggml_moe_expert_keep_policy previous_keep;
        worker_cache_scope(void * s, void (*enter)(void *), void (*lv)(void *),
                const ggml_moe_cache_api & api, const ggml_moe_expert_keep_policy & kp)
            : session(s), leave(lv), previous_active(t_moe_cache_active), previous_keep(t_moe_expert_keep) {
            if (enter) { enter(session); }
            t_moe_cache_active = api;
            t_moe_expert_keep  = kp;
        }
        ~worker_cache_scope() {
            t_moe_cache_active = previous_active;
            t_moe_expert_keep  = previous_keep;
            if (leave) { leave(session); }
        }
    } cache_scope(slot.cache_session, slot.cache_api.session_enter, slot.cache_api.session_leave,
                  slot.cache_api, slot.keep);

    if (slot.dst_ev != NULL) {
        ggml_backend_event_wait(slot.tail_backend, slot.dst_ev);
    }
    if (slot.xfer_ev_rec && slot.xfer_ev != NULL) {
        ggml_backend_event_wait(slot.tail_backend, slot.xfer_ev);
    }
    for (const auto & item : slot.stage_items) {
        ggml_backend_tensor_set_async(slot.tail_backend, item.dst, item.src, 0, item.nbytes);
    }
    if (slot.stage_used && slot.stage_ev != NULL) {
        ggml_backend_event_record(slot.stage_ev, slot.tail_backend);
    }
    for (size_t i = 0; i < slot.pre_cbs.size(); ++i) {
        auto & cb = slot.pre_cbs[i];
        const bool ok = cb.fn != NULL && cb.fn(slot.tail_backend, cb.dst, cb.user_data);
        if (cb.destroy != NULL) {
            cb.destroy(cb.user_data);
            cb.user_data = NULL;
            cb.destroy = NULL;
        }
        if (!ok) {
            ggml_pipe_tail_clear_cbs(slot.pre_cbs);
            err_out = GGML_STATUS_FAILED;
            return false;
        }
    }
    slot.pre_cbs.clear();
    for (auto & sp : slot.splits) {
        const int64_t sp_t0 = slot.pp_trace ? ggml_time_us() : 0;
        for (size_t k = 0; k < sp.weight_inputs.size(); ++k) {
            if (slot.callback_copy == NULL ||
                    !slot.callback_copy(slot.tail_backend, sp.weight_inputs[k], sp.weight_cpys[k],
                            &sp.graph, slot.callback_copy_user_data)) {
                err_out = GGML_STATUS_FAILED;
                return false;
            }
        }
        const int64_t sp_tw = slot.pp_trace ? ggml_time_us() : 0;
        const enum ggml_status ec = ggml_backend_graph_compute_async(slot.tail_backend, &sp.graph);
        if (ec != GGML_STATUS_SUCCESS) {
            err_out = ec;
            return false;
        }
        if (slot.pp_trace && slot.pp_call_idx == 20) {
            const int64_t sp_tc = ggml_time_us();
            GGML_LOG_WARN("[PP-PIPE-TAIL20] s%d(%s n=%d wi=%.2f c=%.2f)\n",
                    sp.split_id, ggml_backend_name(slot.tail_backend), sp.graph.n_nodes,
                    (sp_tw - sp_t0) / 1000.0, (sp_tc - sp_tw) / 1000.0);
        }
    }
    if (slot.dst_ev != NULL) {
        ggml_backend_event_record(slot.dst_ev, slot.tail_backend);
    }
    if (slot.pp_trace) {
        GGML_LOG_WARN("[PP-PIPE-TAIL] call=%llu copy=%d n_splits=%zu tot=%.2fms\n",
                (unsigned long long) slot.pp_call_idx, slot.copy_id, slot.splits.size(),
                (ggml_time_us() - t_all0) / 1000.0);
    }
    GGML_UNUSED(st);
    return true;
}

static void ggml_pipe_tail_worker_main(ggml_pipe_tail_state * st) {
    while (true) {
        ggml_pipe_tail_job job;
        bool prev_failed = false;
        {
            std::unique_lock<std::mutex> lk(st->mu);
            st->cv.wait(lk, [&] { return st->stop || !st->queue.empty(); });
            if (st->queue.empty() && st->stop) {
                return;
            }
            job = st->queue.front();
            st->queue.pop_front();
            st->worker_active = true;
            prev_failed = st->failed;
        }
        bool ok = true;
        enum ggml_status ec = GGML_STATUS_SUCCESS;
        if (job.kind == ggml_pipe_tail_job::TAIL_SPLITS) {
            ok = ggml_pipe_tail_run_slot(st, st->slots[job.slot_idx], ec);
        } else {
            if (job.fn && !(job.slot_idx >= 0 && prev_failed)) {
                ok = job.fn(job.user_data);
                if (!ok) {
                    ec = GGML_STATUS_FAILED;
                }
            }
            if (job.destroy) {
                job.destroy(job.user_data);
            }
        }
        {
            std::lock_guard<std::mutex> lk(st->mu);
            if (job.slot_idx >= 0 && job.slot_idx < GGML_SCHED_MAX_COPIES) {
                auto & slot = st->slots[job.slot_idx];
                if (job.kind == ggml_pipe_tail_job::TAIL_SPLITS &&
                        slot.stage_used && slot.tail_be_id >= 0 && slot.copy_id >= 0) {
                    st->sched->host_stage_ev_rec[slot.tail_be_id][slot.copy_id] = true;
                }
                if (slot.pending_jobs > 0) {
                    slot.pending_jobs--;
                }
                slot.busy = slot.pending_jobs > 0;
            }
            if (!ok && !st->failed) {
                st->failed = true;
                st->last_status = ec != GGML_STATUS_SUCCESS ? ec : GGML_STATUS_FAILED;
            }
            st->worker_active = false;
            st->cv.notify_all();
        }
    }
}

static ggml_pipe_tail_state * ggml_backend_sched_pipe_tail_ensure(ggml_backend_sched_t sched) {
    if (sched->pipe_tail != NULL) {
        return sched->pipe_tail;
    }
    auto * st = new ggml_pipe_tail_state();
    st->sched = sched;
    st->started = true;
    st->worker = std::thread(ggml_pipe_tail_worker_main, st);
    sched->pipe_tail = st;
    return st;
}

static enum ggml_status ggml_backend_sched_pipe_tail_wait_slot(ggml_backend_sched_t sched, int c) {
    auto * st = sched->pipe_tail;
    if (st == NULL || c < 0 || c >= GGML_SCHED_MAX_COPIES) {
        return GGML_STATUS_SUCCESS;
    }
    std::unique_lock<std::mutex> lk(st->mu);
    st->cv.wait(lk, [&] { return st->slots[c].pending_jobs == 0; });
    return st->failed ? st->last_status : GGML_STATUS_SUCCESS;
}

static void ggml_backend_sched_pipe_tail_drain_internal(ggml_backend_sched_t sched) {
    auto * st = sched->pipe_tail;
    if (st == NULL) {
        return;
    }
    std::unique_lock<std::mutex> lk(st->mu);
    st->cv.wait(lk, [&] { return st->queue.empty() && !st->worker_active; });
    st->last_tail_queued = false;
    if (st->failed) {
        sched->pipe_tail_last_error = st->last_status;
        GGML_LOG_ERROR("%s: [PP-PIPE-TAIL] async tail worker recorded error status=%d\n", __func__, (int) st->last_status);
    }
}

static void ggml_backend_sched_pipe_tail_stop(ggml_backend_sched_t sched) {
    auto * st = sched->pipe_tail;
    if (st == NULL) {
        return;
    }
    {
        std::unique_lock<std::mutex> lk(st->mu);
        st->stop = true;
        st->cv.notify_all();
    }
    if (st->worker.joinable()) {
        st->worker.join();
    }
    if (st->failed) {
        sched->pipe_tail_last_error = st->last_status;
        GGML_LOG_ERROR("%s: [PP-PIPE-TAIL] async tail worker recorded error status=%d before stop\n", __func__, (int) st->last_status);
    }
    for (int c = 0; c < GGML_SCHED_MAX_COPIES; ++c) {
        ggml_pipe_tail_clear_cbs(st->slots[c].pre_cbs);
        if (st->slots[c].xfer_ev != NULL) {
            ggml_backend_event_free(st->slots[c].xfer_ev);
            st->slots[c].xfer_ev = NULL;
        }
    }
    delete st;
    sched->pipe_tail = NULL;
}

bool ggml_backend_sched_pipe_tail_get_async(
        ggml_backend_sched_t sched,
        ggml_backend_t backend,
        const struct ggml_tensor * src,
        void * dst,
        size_t offset,
        size_t size) {
    if (sched == NULL || backend == NULL || src == NULL || dst == NULL || sched->pipe_tail == NULL) {
        return false;
    }
    auto * st = sched->pipe_tail;
    std::lock_guard<std::mutex> lk(st->mu);
    const int c = st->last_tail_copy;
    if (!st->started || st->stop || st->failed || !st->last_tail_queued ||
            st->tail_backend != backend || c < 0 || c >= GGML_SCHED_MAX_COPIES ||
            c != sched->cur_copy) {
        return false;
    }
    struct pipe_d2h_job {
        ggml_backend_t       backend;
        ggml_backend_event_t dst_ev;
        struct ggml_tensor   src;
        void *               dst;
        size_t               offset;
        size_t               size;
    };
    auto * dj = new pipe_d2h_job{};
    dj->backend      = backend;
    dj->dst_ev       = st->slots[c].dst_ev;
    dj->src          = *src;
    dj->src.buffer   = src->view_src ? src->view_src->buffer : src->buffer;
    dj->src.view_src = NULL;
    dj->dst          = dst;
    dj->offset       = offset;
    dj->size         = size;
    auto run_fn = [](void * p) -> bool {
        auto * d = (pipe_d2h_job *) p;
        ggml_backend_tensor_get_async(d->backend, &d->src, d->dst, d->offset, d->size);
        if (d->dst_ev != NULL) {
            // Re-record dst_ev after the D2H so copy slot reuse on chunk i+2 cannot overwrite src early.
            ggml_backend_event_record(d->dst_ev, d->backend);
        }
        return true;
    };
    auto destroy_fn = [](void * p) { delete (pipe_d2h_job *) p; };
    st->slots[c].pending_jobs++;
    st->slots[c].busy = true;
    ggml_pipe_tail_job job;
    job.kind      = ggml_pipe_tail_job::OWNED_FN;
    job.slot_idx  = c;
    job.user_data = dj;
    job.fn        = run_fn;
    job.destroy   = destroy_fn;
    st->queue.push_back(job);
    st->cv.notify_one();
    return true;
}

void ggml_backend_sched_pipe_tail_drain_if_backend(
        ggml_backend_sched_t sched,
        ggml_backend_t backend) {
    if (sched == NULL || sched->pipe_tail == NULL) {
        return;
    }
    auto * st = sched->pipe_tail;
    std::unique_lock<std::mutex> lk(st->mu);
    if (backend != NULL && st->tail_backend != backend) {
        return;
    }
    st->cv.wait(lk, [&] { return st->queue.empty() && !st->worker_active; });
    st->last_tail_queued = false;
    if (st->failed) {
        sched->pipe_tail_last_error = st->last_status;
        GGML_LOG_ERROR("%s: [PP-PIPE-TAIL] async tail worker recorded error status=%d\n", __func__, (int) st->last_status);
    }
}

bool ggml_backend_sched_pipe_tail_is_capturing(void) {
    return t_pipe_tail_capture != NULL;
}

bool ggml_backend_sched_pipe_tail_defer_input_cb(
        struct ggml_tensor * dst,
        void * user_data,
        bool (*fn)(ggml_backend_t backend, struct ggml_tensor * dst, void * user_data),
        void (*destroy)(void * user_data)) {
    if (t_pipe_tail_capture == NULL || dst == NULL || fn == NULL) {
        return false;
    }
    t_pipe_tail_capture->push_back(ggml_pipe_tail_cb_item{ dst, user_data, fn, destroy });
    return true;
}

enum ggml_status ggml_backend_sched_pipe_tail_take_error(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return GGML_STATUS_SUCCESS;
    }
    if (sched->pipe_tail != NULL) {
        std::lock_guard<std::mutex> lk(sched->pipe_tail->mu);
        if (sched->pipe_tail->failed) {
            sched->pipe_tail_last_error = sched->pipe_tail->last_status;
            return sched->pipe_tail->last_status;
        }
    }
    const enum ggml_status err = sched->pipe_tail_last_error;
    sched->pipe_tail_last_error = GGML_STATUS_SUCCESS;
    return err;
}

bool ggml_backend_sched_pipe_run_owned(
        ggml_backend_sched_t sched,
        ggml_backend_t backend,
        void * user_data,
        bool (*fn)(void * user_data),
        void (*destroy)(void * user_data)) {
    if (sched == NULL || backend == NULL || fn == NULL || sched->pipe_tail == NULL) {
        return false;
    }
    auto * st = sched->pipe_tail;
    std::lock_guard<std::mutex> lk(st->mu);
    if (!st->started || st->stop || st->failed || st->tail_backend != backend) {
        return false;
    }
    ggml_pipe_tail_job job;
    job.kind      = ggml_pipe_tail_job::OWNED_FN;
    job.user_data = user_data;
    job.fn        = fn;
    job.destroy   = destroy;
    st->queue.push_back(job);
    st->cv.notify_one();
    return true;
}

static bool ggml_pipe_tail_is_persistent_weight(const struct ggml_tensor * t) {
    // Only treat root weight tensors as persistent headers; view/reshape ops created in ctx0
    // inherit the weight buffer's usage flag and must still be cloned into the slot snapshot.
    return t != NULL && t->op == GGML_OP_NONE && t->view_src == NULL &&
           t->buffer != NULL && t->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static bool ggml_backend_sched_can_stage_async(
        ggml_backend_sched_t sched,
        int split_backend_id,
        struct ggml_tensor * input,
        const struct ggml_tensor * input_cpy);

static bool ggml_pipe_tail_find_partition(
        ggml_backend_sched_t sched,
        int & head_start,
        int & tail_start,
        int & head_be_id,
        int & tail_be_id,
        ggml_peer_src_async_fn_t & peer_fn_out) {
    head_start = -1;
    tail_start = -1;
    head_be_id = -1;
    tail_be_id = -1;
    peer_fn_out = NULL;
    if (sched->n_copies != 2 || !ggml_sched_pipe_threads_enabled()) {
        return false;
    }
    if (sched->callback_eval != NULL) {
        ggml_pipe_tail_log_skip("reason=callback_eval_set");
        return false;
    }
    if (sched->xs && sched->xs->enabled) {
        ggml_pipe_tail_log_skip("reason=xs_enabled");
        return false;
    }
    if (sched->n_splits < 3) {
        ggml_pipe_tail_log_skip("reason=n_splits_lt_3 n_splits=%d", sched->n_splits);
        return false;
    }
    const int c = sched->cur_copy;
    int s = 0;
    while (s < sched->n_splits &&
            ggml_backend_dev_type(ggml_backend_get_device(sched->backends[sched->splits[s].backend_id])) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        s++;
    }
    if (s >= sched->n_splits - 1) {
        ggml_pipe_tail_log_skip("reason=no_head_tail_gpu cpu_splits=%d n_splits=%d", s, sched->n_splits);
        return false;
    }
    head_start = s;
    head_be_id = sched->splits[s].backend_id;
    while (s < sched->n_splits && sched->splits[s].backend_id == head_be_id) {
        s++;
    }
    if (s >= sched->n_splits) {
        ggml_pipe_tail_log_skip("reason=single_gpu_splits head=%s n_splits=%d",
                ggml_backend_name(sched->backends[head_be_id]), sched->n_splits);
        return false;
    }
    tail_start = s;
    tail_be_id = sched->splits[s].backend_id;
    if (tail_be_id == head_be_id) {
        ggml_pipe_tail_log_skip("reason=same_head_tail_be id=%d", head_be_id);
        return false;
    }
    while (s < sched->n_splits && sched->splits[s].backend_id == tail_be_id) {
        s++;
    }
    if (s != sched->n_splits) {
        ggml_pipe_tail_log_skip("reason=non_contiguous_tail split=%d be=%s n_splits=%d",
                s, ggml_backend_name(sched->backends[sched->splits[s].backend_id]), sched->n_splits);
        return false;
    }
    ggml_backend_t head_be = sched->backends[head_be_id];
    ggml_backend_t tail_be = sched->backends[tail_be_id];
    ggml_backend_dev_t head_dev = ggml_backend_get_device(head_be);
    ggml_backend_dev_t tail_dev = ggml_backend_get_device(tail_be);
    if (head_dev == NULL || tail_dev == NULL ||
            ggml_backend_is_meta(head_be) || ggml_backend_is_meta(tail_be) ||
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(head_dev)), "CUDA") != 0 ||
            strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(tail_dev)), "CUDA") != 0 ||
            sched->events[head_be_id][c] == NULL || sched->events[tail_be_id][c] == NULL ||
            sched->splits[tail_start].n_inputs == 0 ||
            tail_be->iface.set_tensor_async == NULL) {
        ggml_pipe_tail_log_skip("reason=backend_caps head=%s tail=%s ev_h=%d ev_t=%d tail_n_inp=%d set_async=%d",
                ggml_backend_name(head_be), ggml_backend_name(tail_be),
                sched->events[head_be_id][c] != NULL ? 1 : 0,
                sched->events[tail_be_id][c] != NULL ? 1 : 0,
                sched->splits[tail_start].n_inputs,
                tail_be->iface.set_tensor_async != NULL ? 1 : 0);
        return false;
    }
    peer_fn_out = (ggml_peer_src_async_fn_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(head_dev), "ggml_backend_cuda_cpy_tensor_peer_src_async");
    if (peer_fn_out == NULL) {
        ggml_pipe_tail_log_skip("reason=no_peer_src_async_fn head=%s", ggml_backend_name(head_be));
        return false;
    }
    // Check tail split inputs are strictly peer (head->tail), CPU host-stageable (or deferred mask cb), or callback-handled host weights.
    for (int sid = tail_start; sid < sched->n_splits; ++sid) {
        struct ggml_backend_sched_split * sp = &sched->splits[sid];
        for (int iid = 0; iid < sp->n_inputs; ++iid) {
            struct ggml_tensor * inp = sp->inputs[iid];
            if (!sched->hv_tensor_requires_copy[hash_id(inp)]) {
                continue;
            }
            if (ggml_backend_sched_is_host_weight(inp)) {
                if (sched->callback_copy == NULL) {
                    ggml_pipe_tail_log_skip("reason=host_weight_no_cb sid=%d inp=%s type=%s",
                            sid, inp->name, ggml_type_name(inp->type));
                    return false;
                }
                continue;
            }
            ggml_backend_t inp_be = ggml_backend_sched_get_tensor_backend(sched, inp);
            struct ggml_tensor * inp_cpy = tensor_copy(inp, tail_be_id, c);
            if (inp_be == head_be) {
                if ((inp->flags & GGML_TENSOR_FLAG_INPUT) || inp_cpy == NULL) {
                    ggml_pipe_tail_log_skip("reason=peer_input_ineligible sid=%d inp=%s type=%s flags=0x%x cpy=%d",
                            sid, inp->name, ggml_type_name(inp->type), (unsigned) inp->flags, inp_cpy != NULL ? 1 : 0);
                    return false;
                }
            } else if (inp_cpy != NULL && ggml_nbytes(inp) == 0 && ggml_nbytes(inp_cpy) == 0) {
                continue;
            } else if (!ggml_backend_sched_can_stage_async(sched, tail_be_id, inp, inp_cpy)) {
                ggml_pipe_tail_log_skip("reason=cannot_stage_async sid=%d inp=%s type=%s flags=0x%x inp_be=%s contig=%d same_layout=%d view=%d",
                        sid, inp->name, ggml_type_name(inp->type), (unsigned) inp->flags,
                        inp_be ? ggml_backend_name(inp_be) : "null",
                        ggml_is_contiguous(inp) ? 1 : 0,
                        (inp_cpy != NULL && ggml_are_same_layout(inp, inp_cpy)) ? 1 : 0,
                        inp->view_src != NULL ? 1 : 0);
                return false;
            }
        }
    }
    return true;
}

static bool ggml_pipe_tail_snapshot(
        ggml_backend_sched_t sched,
        ggml_pipe_tail_state * st,
        ggml_pipe_tail_slot & slot,
        int tail_start,
        int tail_be_id,
        const std::vector<std::pair<struct ggml_tensor *, ggml_pipe_tail_stage_item>> & raw_stage,
        std::vector<ggml_pipe_tail_cb_item> & raw_cbs,
        bool pp_trace,
        uint64_t pp_call_idx) {
    const int c = sched->cur_copy;
    auto & map = st->tmp_map;
    auto & bfs = st->tmp_bfs;
    map.clear();
    bfs.clear();
    ggml_pipe_tail_clear_cbs(slot.pre_cbs);
    slot.tensors.clear();
    slot.graph_ptrs.clear();
    slot.splits.clear();
    slot.stage_items.clear();
    slot.split_node_ranges.clear();
    slot.split_leaf_ranges.clear();

    auto enqueue = [&](const struct ggml_tensor * t) {
        if (t == NULL || ggml_pipe_tail_is_persistent_weight(t)) {
            return;
        }
        if (map.find(t) != map.end()) {
            return;
        }
        const int idx = (int) slot.tensors.size();
        map.emplace(t, idx);
        slot.tensors.push_back(*t);
        bfs.push_back(t);
    };

    for (int sid = tail_start; sid < sched->n_splits; ++sid) {
        const auto * sp = &sched->splits[sid];
        for (int j = 0; j < sp->graph.n_nodes; ++j) {
            enqueue(sp->graph.nodes[j]);
        }
        for (int j = 0; j < sp->graph.n_leafs; ++j) {
            enqueue(sp->graph.leafs[j]);
        }
        for (int iid = 0; iid < sp->n_inputs; ++iid) {
            struct ggml_tensor * inp = sp->inputs[iid];
            if (ggml_backend_sched_is_host_weight(inp) && sched->hv_tensor_requires_copy[hash_id(inp)]) {
                enqueue(tensor_copy(inp, tail_be_id, c));
            }
        }
    }
    for (const auto & s : raw_stage) {
        enqueue(s.first);
    }
    for (const auto & cb : raw_cbs) {
        enqueue(cb.dst);
    }
    for (size_t qi = 0; qi < bfs.size(); ++qi) {
        const struct ggml_tensor * t = bfs[qi];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            enqueue(t->src[k]);
        }
        enqueue(t->view_src);
    }
    auto remap = [&](struct ggml_tensor * t) -> struct ggml_tensor * {
        if (t == NULL) {
            return NULL;
        }
        const auto it = map.find(t);
        return it == map.end() ? t : &slot.tensors[it->second];
    };
    for (auto & t : slot.tensors) {
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            t.src[k] = remap(t.src[k]);
        }
        t.view_src = remap(t.view_src);
    }
    const struct ggml_tensor * slot_beg = slot.tensors.data();
    const struct ggml_tensor * slot_end = slot_beg + slot.tensors.size();
    auto check_ptr = [&](const char * role, const struct ggml_tensor * owner, const struct ggml_tensor * p) {
        if (p == NULL || (p >= slot_beg && p < slot_end) || ggml_pipe_tail_is_persistent_weight(p)) {
            return;
        }
        static std::atomic<int> logged_bad{0};
        if (logged_bad.fetch_add(1, std::memory_order_relaxed) < 8) {
            GGML_LOG_ERROR("[PP-PIPE-TAIL] unremapped non-persistent tensor ptr role=%s owner=%s ptr=%p name=%s op=%d view=%d buf=%p usage=%d\n",
                    role, owner ? owner->name : "?", (const void *) p, p->name, (int) p->op,
                    p->view_src != NULL ? 1 : 0, (const void *) p->buffer,
                    p->buffer != NULL ? (int) p->buffer->usage : -1);
        }
    };
    for (const auto & t : slot.tensors) {
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            check_ptr("src", &t, t.src[k]);
        }
        check_ptr("view_src", &t, t.view_src);
    }

    size_t total_ptrs = 0;
    for (int sid = tail_start; sid < sched->n_splits; ++sid) {
        total_ptrs += (size_t) sched->splits[sid].graph.n_nodes + (size_t) sched->splits[sid].graph.n_leafs;
    }
    slot.graph_ptrs.reserve(total_ptrs);
    slot.splits.reserve((size_t) (sched->n_splits - tail_start));
    slot.split_node_ranges.reserve((size_t) (sched->n_splits - tail_start));
    slot.split_leaf_ranges.reserve((size_t) (sched->n_splits - tail_start));

    for (int sid = tail_start; sid < sched->n_splits; ++sid) {
        const auto * sp = &sched->splits[sid];
        ggml_pipe_tail_split out_sp;
        out_sp.split_id = sid;
        const int n_off = (int) slot.graph_ptrs.size();
        for (int j = 0; j < sp->graph.n_nodes; ++j) {
            slot.graph_ptrs.push_back(remap(sp->graph.nodes[j]));
        }
        const int l_off = (int) slot.graph_ptrs.size();
        for (int j = 0; j < sp->graph.n_leafs; ++j) {
            slot.graph_ptrs.push_back(remap(sp->graph.leafs[j]));
        }
        slot.split_node_ranges.emplace_back(n_off, sp->graph.n_nodes);
        slot.split_leaf_ranges.emplace_back(l_off, sp->graph.n_leafs);
        out_sp.graph.size    = std::max(sp->graph.n_nodes, sp->graph.n_leafs);
        out_sp.graph.n_nodes = sp->graph.n_nodes;
        out_sp.graph.n_leafs = sp->graph.n_leafs;
        out_sp.graph.order   = sp->graph.order;
        out_sp.graph.uid     = sp->graph.uid;
        const size_t hsz = sp->graph.visited_hash_set.size;
        if (hsz > 0 && sp->graph.visited_hash_set.used != NULL && sp->graph.visited_hash_set.keys != NULL) {
            out_sp.hash_keys.assign(hsz, NULL);
            out_sp.hash_used.assign(ggml_bitset_size(hsz), 0);
            out_sp.use_counts.assign(hsz, 0);
            out_sp.graph.visited_hash_set.size = hsz;
            out_sp.graph.visited_hash_set.used = out_sp.hash_used.data();
            out_sp.graph.visited_hash_set.keys = out_sp.hash_keys.data();
            out_sp.graph.use_counts            = sp->graph.use_counts != NULL ? out_sp.use_counts.data() : NULL;
            for (size_t old_pos = 0; old_pos < hsz; ++old_pos) {
                if (!ggml_bitset_get(sp->graph.visited_hash_set.used, old_pos)) {
                    continue;
                }
                struct ggml_tensor * remapped = remap(sp->graph.visited_hash_set.keys[old_pos]);
                if (remapped == NULL) {
                    continue;
                }
                const size_t new_pos = ggml_hash_find_or_insert(&out_sp.graph.visited_hash_set, remapped);
                GGML_ASSERT(new_pos != GGML_HASHSET_FULL);
                if (sp->graph.use_counts != NULL) {
                    out_sp.use_counts[new_pos] = sp->graph.use_counts[old_pos];
                }
            }
        }
        for (int iid = 0; iid < sp->n_inputs; ++iid) {
            struct ggml_tensor * inp = sp->inputs[iid];
            if (ggml_backend_sched_is_host_weight(inp) && sched->hv_tensor_requires_copy[hash_id(inp)]) {
                // Keep original weight pointer for pointer-keyed lookup in callback_copy.
                out_sp.weight_inputs.push_back(inp);
                out_sp.weight_cpys.push_back(remap(tensor_copy(inp, tail_be_id, c)));
            }
        }
        slot.splits.push_back(std::move(out_sp));
    }
    for (size_t i = 0; i < slot.splits.size(); ++i) {
        const auto [n_off, n_cnt] = slot.split_node_ranges[i];
        const auto [l_off, l_cnt] = slot.split_leaf_ranges[i];
        auto & sp = slot.splits[i];
        sp.graph.nodes = n_cnt > 0 ? &slot.graph_ptrs[n_off] : NULL;
        sp.graph.leafs = l_cnt > 0 ? &slot.graph_ptrs[l_off] : NULL;
        if (!sp.hash_keys.empty()) {
            sp.graph.visited_hash_set.used = sp.hash_used.data();
            sp.graph.visited_hash_set.keys = sp.hash_keys.data();
            if (!sp.use_counts.empty() && sp.graph.use_counts != NULL) {
                sp.graph.use_counts = sp.use_counts.data();
            }
        }
    }
    slot.stage_items.reserve(raw_stage.size());
    for (const auto & s : raw_stage) {
        ggml_pipe_tail_stage_item item = s.second;
        item.dst = remap(s.first);
        slot.stage_items.push_back(item);
    }
    slot.pre_cbs.reserve(raw_cbs.size());
    for (auto & cb : raw_cbs) {
        cb.dst = remap(cb.dst);
        slot.pre_cbs.push_back(cb);
    }
    raw_cbs.clear();

    slot.copy_id                 = c;
    slot.tail_be_id              = tail_be_id;
    slot.tail_backend            = sched->backends[tail_be_id];
    slot.dst_ev                  = sched->events[tail_be_id][c];
    slot.stage_ev                = sched->host_stage_ev[tail_be_id][c];
    slot.stage_used              = !slot.stage_items.empty();
    slot.pp_trace                = pp_trace;
    slot.pp_call_idx             = pp_call_idx;
    slot.cache_api               = sched->moe_cache_api;
    slot.cache_session           = sched->moe_cache_session;
    slot.keep                    = { sched->moe_keep_default, sched->moe_keep_layer, sched->moe_keep_n_layer };
    slot.callback_copy           = sched->callback_copy;
    slot.callback_copy_user_data = sched->callback_copy_user_data;
    return true;
}

static void ggml_backend_sched_free_host_stage(ggml_backend_sched_t sched) {
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < GGML_SCHED_MAX_COPIES; c++) {
            if (sched->host_stage_buf[b][c] != NULL) {
                ggml_backend_buffer_free(sched->host_stage_buf[b][c]);
                sched->host_stage_buf[b][c] = NULL;
            }
            sched->host_stage_ptr[b][c] = NULL;
            sched->host_stage_cap[b][c] = 0;
            sched->host_stage_off[b][c] = 0;
            if (sched->host_stage_ev[b][c] != NULL) {
                ggml_backend_event_free(sched->host_stage_ev[b][c]);
                sched->host_stage_ev[b][c] = NULL;
            }
            sched->host_stage_ev_rec[b][c] = false;
        }
    }
}

static bool ggml_backend_sched_can_stage_async(
        ggml_backend_sched_t sched,
        int split_backend_id,
        struct ggml_tensor * input,
        const struct ggml_tensor * input_cpy) {
    if (sched->n_copies <= 1 || !ggml_sched_pipe_stage_enabled() || input == NULL || input_cpy == NULL) {
        return false;
    }
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    ggml_backend_dev_t split_dev = ggml_backend_get_device(split_backend);
    if (split_dev == NULL || ggml_backend_dev_type(split_dev) == GGML_BACKEND_DEVICE_TYPE_CPU ||
            split_backend->iface.set_tensor_async == NULL || ggml_backend_is_meta(split_backend) ||
            ggml_backend_dev_host_buffer_type(split_dev) == NULL) {
        return false;
    }
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    if (input_backend == NULL ||
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        return false;
    }
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    ggml_backend_buffer_t dst_buf   = input_cpy->view_src ? input_cpy->view_src->buffer : input_cpy->buffer;
    if (input_buf == NULL || !ggml_backend_buffer_is_host(input_buf) ||
            dst_buf == NULL || ggml_backend_buffer_is_host(dst_buf) ||
            ggml_backend_sched_is_host_weight(input) || input->data == NULL) {
        return false;
    }
    const size_t nbytes = ggml_nbytes(input);
    return nbytes > 0 && nbytes == ggml_nbytes(input_cpy) &&
            ggml_is_contiguous(input) && ggml_is_contiguous(input_cpy) &&
            ggml_are_same_layout(input, input_cpy);
}

static bool ggml_backend_sched_ensure_host_stage(ggml_backend_sched_t sched, int b, int c, size_t need_bytes) {
    if (need_bytes == 0) {
        return false;
    }
    if (sched->host_stage_ev_rec[b][c] && sched->host_stage_ev[b][c] != NULL) {
        ggml_backend_event_synchronize(sched->host_stage_ev[b][c]);
        sched->host_stage_ev_rec[b][c] = false;
    }
    sched->host_stage_off[b][c] = 0;
    if (sched->host_stage_cap[b][c] >= need_bytes && sched->host_stage_buf[b][c] != NULL &&
            sched->host_stage_ptr[b][c] != NULL && sched->host_stage_ev[b][c] != NULL) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(sched->backends[b]);
    ggml_backend_buffer_type_t host_buft = dev ? ggml_backend_dev_host_buffer_type(dev) : NULL;
    if (host_buft == NULL) {
        return false;
    }
    if (sched->host_stage_buf[b][c] != NULL) {
        ggml_backend_buffer_free(sched->host_stage_buf[b][c]);
        sched->host_stage_buf[b][c] = NULL;
        sched->host_stage_ptr[b][c] = NULL;
        sched->host_stage_cap[b][c] = 0;
    }
    if (sched->host_stage_ev[b][c] == NULL) {
        sched->host_stage_ev[b][c] = ggml_backend_event_new(dev);
        if (sched->host_stage_ev[b][c] == NULL) {
            return false;
        }
    }
    const size_t alloc_bytes = std::max<size_t>(need_bytes, size_t(1) << 20);
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(host_buft, alloc_bytes);
    if (buf == NULL) {
        return false;
    }
    void * base = ggml_backend_buffer_get_base(buf);
    if (buf->buft != host_buft || base == NULL) {
        ggml_backend_buffer_free(buf);
        return false;
    }
    sched->host_stage_buf[b][c] = buf;
    sched->host_stage_ptr[b][c] = (uint8_t *) base;
    sched->host_stage_cap[b][c] = alloc_bytes;
    return true;
}

// returns true if the copy is reading asynchronously from host memory, to safely write to the memory a synchronization on the split backend is then needed
static bool ggml_backend_sched_copy_input(
        ggml_backend_sched_t sched,
        struct ggml_backend_sched_split * split,
        struct ggml_tensor * input,
        bool stage_ready,
        bool * stage_used) {
    auto * perf = ggml_backend_bookkeep_enabled() ? &sched->bookkeep : nullptr;
    const ggml_backend_bookkeep_timer copy_timer(perf ? &perf->input_copy_host_us : nullptr);
    const int split_backend_id = split->backend_id;
    ggml_backend_t split_backend = sched->backends[split_backend_id];
    ggml_backend_t input_backend = ggml_backend_sched_get_tensor_backend(sched, input);
    struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);

    // read before the previous split, wait for the copy only
    if (split == &sched->splits[sched->prefetch_split]) {
        for (int i = 0; i < sched->n_prefetched; i++) {
            if (sched->prefetched[i] == input) {
                ggml_backend_event_synchronize(sched->prefetch_events[sched->prefetch_backend_id]);
                return false;
            }
        }
    }

    if (sched->callback_input_copy != NULL && input_backend != NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) &&
            !ggml_backend_sched_is_host_weight(input) &&
            sched->callback_input_copy(split_backend, input, input_cpy, sched->callback_input_copy_user_data)) {
        return false;
    }

    // [POSTFIX] GGML_SCHED_UPLOAD_KERNEL=1: a small host-resident input (a user input or a CPU split's output) is
    // snapshotted into the split backend's staging memory and copied on that backend's stream (CUDA:
    // ggml_backend_cuda_upload_host_small). Stream order replaces the host waits below, and the copy does not queue
    // behind a large copy-engine transfer. Same bytes as the plain copy.
    if (ggml_sched_upload_kernel_enabled() && input_backend != NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            input->buffer != NULL && ggml_backend_buffer_is_host(input->buffer) && input->data != NULL &&
            !ggml_backend_sched_is_host_weight(input) && ggml_are_same_layout(input, input_cpy)) {
        const ggml_sched_upload_fn_t upload = ggml_sched_upload_fn(split_backend);
        if (upload) {
            if (!(input->flags & GGML_TENSOR_FLAG_INPUT)) {
                ggml_backend_synchronize(input_backend);  // the producing CPU split must be finished
            }
            if (upload(split_backend, input->data, input_cpy, ggml_nbytes(input))) {
                return false;
            }
        }
    }

    // without pipeline parallelism the input copy has a single slot, so it can be written in order on the split backend
    // [UPSYNC] upstream's async host-input copy: off unless GGML_SCHED_FAST_ASYNC_INPUT=1 (needs its own A/B vs POSTFIX)
    static const bool fast_async_on = [] { const char * e = getenv("GGML_SCHED_FAST_ASYNC_INPUT"); return e && atoi(e) != 0; }();
    ggml_backend_buffer_t input_buf = input->view_src ? input->view_src->buffer : input->buffer;
    if (fast_async_on && sched->fast_async_host_input[split_backend_id] && sched->events[split_backend_id][sched->cur_copy] == NULL &&
            input_backend != NULL && input_buf != NULL && input->data != NULL &&
            ggml_backend_dev_type(ggml_backend_get_device(input_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
            ggml_backend_buffer_is_host(input_buf) && !ggml_backend_sched_is_host_weight(input) &&
            ggml_are_same_layout(input, input_cpy) && ggml_nbytes(input) > 0) {
        ggml_backend_tensor_set_async(split_backend, input_cpy, input->data, 0, ggml_nbytes(input));
        return true;
    }

    if (input->flags & GGML_TENSOR_FLAG_INPUT) {
        // inputs from the user must be copied immediately to prevent the user overwriting the data before the copy is done
        if (stage_ready && stage_used != nullptr &&
                ggml_backend_sched_can_stage_async(sched, split_backend_id, input, input_cpy)) {
            const size_t nbytes = ggml_nbytes(input);
            const size_t aligned = (nbytes + 255u) & ~size_t(255u);
            const size_t off = sched->host_stage_off[split_backend_id][sched->cur_copy];
            const size_t cap = sched->host_stage_cap[split_backend_id][sched->cur_copy];
            if (aligned >= nbytes && off <= cap && aligned <= cap - off) {
                uint8_t * dst_stage = sched->host_stage_ptr[split_backend_id][sched->cur_copy] + off;
                memcpy(dst_stage, input->data, nbytes);
                if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                    // GPU-side order against prior copy reuse; avoid draining earlier splits of this same chunk.
                    ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
                }
                ggml_backend_tensor_set_async(split_backend, input_cpy, dst_stage, 0, nbytes);
                sched->host_stage_off[split_backend_id][sched->cur_copy] = off + aligned;
                *stage_used = true;
                static std::atomic<bool> logged_inp_stage{false};
                if (!logged_inp_stage.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_WARN("%s: [PP-PIPE] pinned async stage user input engaged (n_copies=%d, input=%s, %s -> %s, bytes=%zu)\n",
                            __func__, sched->n_copies, input->name,
                            input_backend ? ggml_backend_name(input_backend) : "null",
                            ggml_backend_name(split_backend), nbytes);
                }
                return false;
            }
        }
        if (input_cpy != NULL && ggml_nbytes(input) == 0 && ggml_nbytes(input_cpy) == 0) {
            return false;
        }
        {
            if (sched->n_copies > 1) {
                static std::atomic<int> logged_user_sync{0};
                if (logged_user_sync.fetch_add(1, std::memory_order_relaxed) < 8) {
                    GGML_LOG_WARN("%s: [PP-PIPE] user_input sync fallback (input=%s type=%s flags=0x%x %s -> %s stage_ready=%d can_stage=%d contig=%d same_layout=%d view=%d bytes=%zu)\n",
                            __func__, input->name, ggml_type_name(input->type), (unsigned) input->flags,
                            input_backend ? ggml_backend_name(input_backend) : "null",
                            ggml_backend_name(split_backend),
                            stage_ready ? 1 : 0,
                            ggml_backend_sched_can_stage_async(sched, split_backend_id, input, input_cpy) ? 1 : 0,
                            ggml_is_contiguous(input) ? 1 : 0,
                            ggml_are_same_layout(input, input_cpy) ? 1 : 0,
                            input->view_src != NULL ? 1 : 0,
                            ggml_nbytes(input));
                }
            }
            const ggml_backend_bookkeep_timer sync_timer(perf ? &perf->user_input_sync_host_us : nullptr);
            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(split_backend);
            }
        }
        ggml_backend_tensor_copy(input, input_cpy);
        return false;
    }

    // wait for the split backend to finish using the input before overwriting it
    if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
        ggml_backend_event_wait(split_backend, sched->events[split_backend_id][sched->cur_copy]);
    } else {
        ggml_backend_synchronize(split_backend);
    }

    if (sched->callback_copy != NULL && ggml_backend_sched_is_host_weight(input) &&
        sched->callback_copy(split_backend, input, input_cpy, &split->graph, sched->callback_copy_user_data)) {
        return false;
    }

    // fork: immutable host weights can combine permanent GPU spans and cold RAM.
    const char * resident_upload = getenv("GGML_MOE_RESIDENT_UPLOAD");
    if (resident_upload && strcmp(resident_upload, "1") == 0 && ggml_backend_sched_is_host_weight(input) &&
            ggml_moe_cache_resident_copy(split_backend, input_cpy, 0, input->data, ggml_nbytes(input))) {
        return false;
    }

    // try async copy, but if not possible, we can still use a sync copy without synchronizing the dst backend, since we handle the synchronization here with multiple copies and events
    // TODO: add public function to facilitate this, since applications do not have direct access to the backend interface
    bool copied_async = false;
    if (split_backend->iface.cpy_tensor_async != NULL) {
        static const bool meta_d2d_on = [] {
            const char * e = getenv("GGML_META_D2D_COPY");
            return e == nullptr || atoi(e) != 0;
        }();
        if (meta_d2d_on && sched->events[split_backend_id][sched->cur_copy] == NULL &&
                input_backend != NULL &&
                ggml_backend_is_meta(input_backend) && !ggml_backend_is_meta(split_backend)) {
            // Unwrap ONLY j=0 so bytes stay bit-identical with Meta's get_tensor (which reads sub-backend 0).
            struct ggml_tensor * s0 = ggml_backend_meta_mirrored_simple_tensor(input_backend, input, 0);
            if (s0 != NULL && input_cpy != NULL && input_cpy->data != NULL && input_cpy->view_src == NULL &&
                    ggml_is_contiguous(input_cpy) && ggml_are_same_layout(s0, input_cpy) &&
                    ggml_nbytes(s0) == ggml_nbytes(input_cpy)) {
                ggml_backend_t sbe0 = ggml_backend_meta_simple_backend(input_backend, 0);
                copied_async = split_backend->iface.cpy_tensor_async(sbe0, split_backend, s0, input_cpy);
                if (copied_async) {
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true, std::memory_order_relaxed)) {
                        GGML_LOG_WARN("%s: META_D2D_COPY engaged (default on; GGML_META_D2D_COPY=0 disables): %s[0] (%s) -> %s (first=%s %zu B)\n",
                                      __func__, ggml_backend_name(input_backend), ggml_backend_name(sbe0),
                                      ggml_backend_name(split_backend), input->name, ggml_nbytes(input_cpy));
                    }
                }
            }
        }
        if (!copied_async) {
            copied_async = split_backend->iface.cpy_tensor_async(input_backend, split_backend, input, input_cpy);
        }
    }
    if (!copied_async) {
        if (stage_ready && stage_used != nullptr &&
                ggml_backend_sched_can_stage_async(sched, split_backend_id, input, input_cpy)) {
            const size_t nbytes = ggml_nbytes(input);
            const size_t aligned = (nbytes + 255u) & ~size_t(255u);
            const size_t off = sched->host_stage_off[split_backend_id][sched->cur_copy];
            const size_t cap = sched->host_stage_cap[split_backend_id][sched->cur_copy];
            if (aligned >= nbytes && off <= cap && aligned <= cap - off) {
                ggml_backend_synchronize(input_backend);
                uint8_t * dst_stage = sched->host_stage_ptr[split_backend_id][sched->cur_copy] + off;
                memcpy(dst_stage, input->data, nbytes);
                ggml_backend_tensor_set_async(split_backend, input_cpy, dst_stage, 0, nbytes);
                sched->host_stage_off[split_backend_id][sched->cur_copy] = off + aligned;
                *stage_used = true;
                static std::atomic<bool> logged_stage{false};
                if (!logged_stage.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_WARN("%s: [PP-PIPE] pinned async stage copy_input engaged (n_copies=%d, input=%s, %s -> %s, bytes=%zu)\n",
                            __func__, sched->n_copies, input->name,
                            input_backend ? ggml_backend_name(input_backend) : "null",
                            ggml_backend_name(split_backend), nbytes);
                }
                return false;
            }
        }
        const int64_t t_fb0 = sched->n_copies > 1 ? ggml_time_us() : 0;
        ggml_backend_synchronize(input_backend);
        const int64_t t_fb1 = sched->n_copies > 1 ? ggml_time_us() : 0;
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_synchronize(sched->events[split_backend_id][sched->cur_copy]);
        } else {
            ggml_backend_synchronize(split_backend);
        }
        const int64_t t_fb2 = sched->n_copies > 1 ? ggml_time_us() : 0;
        ggml_backend_tensor_copy(input, input_cpy);
        if (sched->n_copies > 1) {
            const int64_t t_fb3 = ggml_time_us();
            static std::mutex sync_log_mu;
            static std::vector<std::string> sync_log_seen;
            const std::string key = std::string(input->name) + "|" +
                    (input_backend ? ggml_backend_name(input_backend) : "null") + "|" +
                    ggml_backend_name(split_backend);
            bool do_log = false;
            {
                std::lock_guard<std::mutex> lk(sync_log_mu);
                if (sync_log_seen.size() < 16 &&
                        std::find(sync_log_seen.begin(), sync_log_seen.end(), key) == sync_log_seen.end()) {
                    sync_log_seen.push_back(key);
                    do_log = true;
                }
            }
            if (do_log) {
                GGML_LOG_WARN("%s: [PP-PIPE] sync fallback copy_input (n_copies=%d, input=%s, %s -> %s, bytes=%zu, in_sync=%.2fms ev_sync=%.2fms cpy=%.2fms)\n",
                        __func__, sched->n_copies, input->name,
                        input_backend ? ggml_backend_name(input_backend) : "null",
                        ggml_backend_name(split_backend), ggml_nbytes(input),
                        (t_fb1 - t_fb0) / 1000.0, (t_fb2 - t_fb1) / 1000.0, (t_fb3 - t_fb2) / 1000.0);
            }
        }
    }
    return false;
}

// the inputs of the next split that are computed on the backend of this split before it, and copied to host memory,
// are copied before this split computes, so that the next split waits for these copies instead of this split
// e.g. a CPU split runs while a GPU split computes, if it reads only the results of the earlier splits
static void ggml_backend_sched_prefetch_inputs(ggml_backend_sched_t sched, int split_id) {
    sched->n_prefetched = 0;
    if (split_id + 1 >= sched->n_splits) {
        return;
    }
    struct ggml_backend_sched_split * split = &sched->splits[split_id];
    struct ggml_backend_sched_split * next  = &sched->splits[split_id + 1];
    const int backend_id = split->backend_id;
    ggml_backend_t backend = sched->backends[backend_id];
    if (backend->iface.get_tensor_async == NULL) {
        return;
    }

    for (int i = 0; i < next->n_inputs && sched->n_prefetched < GGML_SCHED_MAX_SPLIT_INPUTS; i++) {
        struct ggml_tensor * input = next->inputs[i];
        if ((input->flags & GGML_TENSOR_FLAG_INPUT) || tensor_backend_id(input) != backend_id) {
            continue;
        }
        struct ggml_tensor * input_cpy = tensor_copy(input, next->backend_id, sched->cur_copy);
        if (input_cpy->buffer == NULL || !ggml_backend_buffer_is_host(input_cpy->buffer)) {
            continue;
        }

        // only results of earlier splits, the copy callback of this split runs later and can write other tensors (e.g. the MoE cache)
        const struct ggml_tensor * base = input->view_src ? input->view_src : input;
        if (base->buffer == NULL || ggml_backend_buffer_get_usage(base->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            continue;
        }

        // not if this split computes or writes the input
        bool written = false;
        for (int j = 0; j < split->graph.n_nodes && !written; j++) {
            const struct ggml_tensor * node = split->graph.nodes[j];
            written = !ggml_is_view_op(node->op) && (node == base || node->view_src == base);
        }
        if (written) {
            continue;
        }

        if (!sched->prefetch_tried[backend_id]) {
            sched->prefetch_tried[backend_id]  = true;
            sched->prefetch_events[backend_id] = ggml_backend_event_new(backend->device);
        }
        if (sched->prefetch_events[backend_id] == NULL) {
            return;
        }

        ggml_backend_tensor_get_async(backend, input, input_cpy->data, 0, ggml_nbytes(input));
        sched->prefetched[sched->n_prefetched++] = input;
    }

    if (sched->n_prefetched > 0) {
        sched->prefetch_split      = split_id + 1;
        sched->prefetch_backend_id = backend_id;
        ggml_backend_event_record(sched->prefetch_events[backend_id], backend);
    }
}

static int & ggml_eval_cb_depth_ref() {
    static thread_local int depth = 0;
    return depth;
}

struct ggml_eval_cb_scope {
    int & depth;
    explicit ggml_eval_cb_scope(int & d) : depth(d) { ++depth; }
    ~ggml_eval_cb_scope() { --depth; }
};

extern "C" bool ggml_backend_sched_eval_cb_active(void) {
    return ggml_eval_cb_depth_ref() > 0;
}

static enum ggml_status ggml_backend_sched_compute_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    struct ggml_backend_sched_split * splits = sched->splits;
    auto * cache = sched->moe_cache_donor ? sched->moe_cache_donor : sched;
    auto * perf = ggml_backend_bookkeep_enabled() ? &sched->bookkeep : nullptr;

    struct moe_cache_scope {
        void * session;
        void (*leave)(void *);
        ggml_moe_cache_api previous_active;
        ggml_moe_expert_keep_policy previous_keep;
        ggml_backend_sched_bookkeep_perf * perf;

        explicit moe_cache_scope(void * session, void (*enter)(void *),
                                 void (*leave_fn)(void *),
                                 const ggml_moe_cache_api & active_api,
                                 const ggml_moe_expert_keep_policy & keep,
                                 ggml_backend_sched_bookkeep_perf * perf)
            : session(session), leave(leave_fn), previous_active(t_moe_cache_active),
              previous_keep(t_moe_expert_keep), perf(perf) {
            const ggml_backend_bookkeep_timer timer(perf ? &perf->session_host_us : nullptr);
            t_moe_cache_active = active_api;
            t_moe_expert_keep = keep;
            if (enter && leave) {
                enter(session);
            } else {
                leave = nullptr;
            }
        }

        ~moe_cache_scope() {
            const ggml_backend_bookkeep_timer timer(perf ? &perf->session_host_us : nullptr);
            t_moe_cache_active = previous_active;
            t_moe_expert_keep = previous_keep;
            if (leave) {
                leave(session);
            }
        }
    } cache_scope(cache->moe_cache_session,
                  cache->moe_cache_api.session_enter,
                  cache->moe_cache_api.session_leave,
                  cache->moe_cache_api,
                  ggml_moe_expert_keep_policy{sched->moe_keep_default, sched->moe_keep_layer, sched->moe_keep_n_layer},
                  perf);

    if (sched->moe_cache_device_graph) {
        for (int i = 0; i < sched->n_splits; ++i) {
            const auto & split = splits[i];
            for (int j = 0; j < split.graph.n_nodes; ++j) {
                const ggml_tensor * node = split.graph.nodes[j];
                if (node->op == GGML_OP_MUL_MAT_ID && ggml_backend_sched_is_host_weight(node->src[0]) &&
                        !ggml_backend_sched_moe_device_supports(sched, node, split.backend_id) &&
                        ggml_backend_dev_type(ggml_backend_get_device(sched->backends[split.backend_id])) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    GGML_LOG_ERROR("[moe-cache] device expert mapping invalidated; rebuild scheduler and graph before compute\n");
                    return GGML_STATUS_FAILED;
                }
            }
        }
    }

    int prev_backend_id = -1;

    ggml_sched_xs_begin(sched);
    struct xs_scope {
        ggml_backend_sched_t sched;
        ~xs_scope() { ggml_sched_xs_end(sched); }
    } xs_guard { sched };

    static std::atomic<uint64_t> pp_split_seq{0};
    const int pp_trace_mode = sched->n_copies > 1 ? ggml_sched_pipe_trace_mode() : 0;
    const uint64_t pp_call_idx = (sched->n_copies > 1 && pp_trace_mode != 0)
            ? pp_split_seq.fetch_add(1, std::memory_order_relaxed) : 0;
    const bool pp_trace = sched->n_copies > 1 &&
            (pp_trace_mode > 0 || (pp_trace_mode < 0 && (pp_call_idx < 6 || (pp_call_idx >= 20 && pp_call_idx < 24))));
    const int64_t pp_all_t0 = pp_trace ? ggml_time_us() : 0;
    std::string pp_trace_line;
    if (pp_trace) {
        char hdr[160];
        snprintf(hdr, sizeof(hdr), "[PP-PIPE-SPLIT] call=%llu n_copies=%d cur_copy=%d n_splits=%d",
                (unsigned long long) pp_call_idx, sched->n_copies, sched->cur_copy, sched->n_splits);
        pp_trace_line = hdr;
    }

    if (sched->pipe_tail != NULL) {
        std::lock_guard<std::mutex> lk(sched->pipe_tail->mu);
        if (sched->pipe_tail->failed) {
            return sched->pipe_tail->last_status;
        }
    }

    int head_start = -1, tail_start = -1, head_be_id = -1, tail_be_id = -1;
    ggml_peer_src_async_fn_t peer_src_async_fn = NULL;
    const bool use_pipe_tail = ggml_pipe_tail_find_partition(
            sched, head_start, tail_start, head_be_id, tail_be_id, peer_src_async_fn);
    const int inline_split_end = use_pipe_tail ? tail_start : sched->n_splits;
    if (!use_pipe_tail && sched->pipe_tail != NULL) {
        ggml_backend_sched_pipe_tail_drain_internal(sched);
        std::lock_guard<std::mutex> lk(sched->pipe_tail->mu);
        if (sched->pipe_tail->failed) {
            return sched->pipe_tail->last_status;
        }
    }

    for (int split_id = 0; split_id < inline_split_end; split_id++) {
        struct ggml_backend_sched_split * split = &splits[split_id];
        int split_backend_id = split->backend_id;
        ggml_backend_t split_backend = sched->backends[split_backend_id];
        const int64_t sp_t0 = pp_trace ? ggml_time_us() : 0;

        // ensure the previous split's async work has completed before we start
        // this split, the allocator may have reused buffer regions across splits
        if (split->n_inputs == 0 && prev_backend_id >= 0 && prev_backend_id != split_backend_id) {
            if (sched->n_copies > 1) {
                static std::atomic<bool> logged_zero_inp{false};
                if (!logged_zero_inp.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_WARN("%s: [PP-PIPE] split->n_inputs==0 sync (n_copies=%d, split=%d, %s -> %s)\n",
                            __func__, sched->n_copies, split_id,
                            ggml_backend_name(sched->backends[prev_backend_id]),
                            ggml_backend_name(split_backend));
                }
            }
            const ggml_backend_bookkeep_timer timer(perf ? &perf->transition_host_us : nullptr);
            if (sched->events[prev_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_synchronize(sched->events[prev_backend_id][sched->cur_copy]);
            } else {
                ggml_backend_synchronize(sched->backends[prev_backend_id]);
            }
        }
        const int64_t sp_tz = pp_trace ? ggml_time_us() : 0;

        // copy the input tensors to the split backend
        // the weights in host memory are copied last, so that the copy callback can read the other inputs of the split
        // GGML_CUDA_HOST_BLOCK_MS=<ms> (diagnostic): name each input copy whose host call takes >= <ms>
        static const float host_block_ms = [] { const char * e = getenv("GGML_CUDA_HOST_BLOCK_MS"); return e && *e ? (float) atof(e) : 0.0f; }();
        bool stage_ready = false;
        bool stage_used  = false;
        if (sched->n_copies > 1 && ggml_sched_pipe_stage_enabled()) {
            size_t stage_need = 0;
            bool stage_overflow = false;
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                struct ggml_tensor * input = split->inputs[input_id];
                if (!ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                    struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
                    if (ggml_backend_sched_can_stage_async(sched, split_backend_id, input, input_cpy)) {
                        const size_t nbytes = ggml_nbytes(input);
                        const size_t aligned = (nbytes + 255u) & ~size_t(255u);
                        if (aligned < nbytes || aligned > SIZE_MAX - stage_need) {
                            stage_overflow = true;
                            break;
                        }
                        stage_need += aligned;
                    }
                }
            }
            if (!stage_overflow && stage_need > 0) {
                stage_ready = ggml_backend_sched_ensure_host_stage(sched, split_backend_id, sched->cur_copy, stage_need);
            }
        }
        bool host_read_pending = false;
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id];
            if (!ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                const int64_t t0 = host_block_ms > 0.0f ? ggml_time_us() : 0;
                host_read_pending |= ggml_backend_sched_copy_input(sched, split, input, stage_ready, &stage_used);
                if (host_block_ms > 0.0f && (ggml_time_us() - t0) / 1000.0f >= host_block_ms) {
                    GGML_LOG_INFO("[HOSTBLOCK] input split=%d %s (%s) bytes=%zu ms=%.2f\n", split_id, input->name,
                            ggml_backend_name(split_backend), ggml_nbytes(input), (ggml_time_us() - t0) / 1000.0f);
                }
            }
        }
        if (stage_used && sched->host_stage_ev[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->host_stage_ev[split_backend_id][sched->cur_copy], split_backend);
            sched->host_stage_ev_rec[split_backend_id][sched->cur_copy] = true;
        }
        ggml_sched_upload_flush(split_backend);
        // the host data of async copies can be overwritten by later splits or by the user after this function returns
        if (host_read_pending) {
            ggml_backend_synchronize(split_backend);
        }
        const int64_t sp_ti = pp_trace ? ggml_time_us() : 0;
        // after the copies above, which may read host memory reused by the copies of the next split
        // before the weights, whose copy callback may queue large uploads
        ggml_backend_sched_prefetch_inputs(sched, split_id);
        for (int input_id = 0; input_id < split->n_inputs; input_id++) {
            struct ggml_tensor * input = split->inputs[input_id];
            if (ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                if (ggml_sched_xs_use(sched, split_id,
                        tensor_copy(input, split_backend_id, sched->cur_copy), split_backend)) {
                    continue;
                }
                ggml_backend_sched_copy_input(sched, split, input, false, nullptr);
            }
        }
        const int64_t sp_tw = pp_trace ? ggml_time_us() : 0;

        {
            uint64_t * compute_us = nullptr;
            if (perf) {
                const auto device_type = ggml_backend_dev_type(ggml_backend_get_device(split_backend));
                if (device_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    compute_us = &perf->cpu_compute_host_us;
                    ++perf->cpu_split_calls;
                } else if (device_type == GGML_BACKEND_DEVICE_TYPE_GPU || device_type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                    compute_us = &perf->gpu_compute_host_us;
                    ++perf->gpu_split_calls;
                } else {
                    compute_us = &perf->other_compute_host_us;
                    ++perf->other_split_calls;
                }
            }
            const ggml_backend_bookkeep_timer compute_timer(compute_us);
            if (!sched->callback_eval) {
                enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
                if (ec != GGML_STATUS_SUCCESS) {
                    return ec;
                }
            } else {
                const ggml_eval_cb_scope cb_guard(ggml_eval_cb_depth_ref());
                // fork (NANO-EXACT-PF B4): callback_eval slices split->graph into sub-views; ensure any exact-PF
                // nodes in this split run synchronously even if callback_eval was installed after split_graph.
                for (int k = 0; k < split->graph.n_nodes; ++k) {
                    struct ggml_tensor * n = split->graph.nodes[k];
                    if (n != NULL && n->op == GGML_OP_MOE_OG_SLOTS) {
                        const int m = ((const int32_t *) n->op_params)[5];
                        if (m >= GGML_MOE_OG_MODE_EXACT_BEGIN && m <= GGML_MOE_OG_MODE_EXACT_WAIT_DOWN) {
                            ((int32_t *) n->op_params)[8] |= GGML_MOE_OG_EXACT_FLAG_SYNC_LOWERED;
                        }
                    }
                }
                // similar to ggml_backend_compare_graph_backend
                for (int j0 = 0; j0 < split->graph.n_nodes; j0++) {
                    struct ggml_tensor * t = split->graph.nodes[j0];

                    // check if the user needs data from this node
                    bool need = sched->callback_eval(t, true, sched->callback_eval_user_data);

                    int j1 = j0;

                    // determine the range [j0, j1] of nodes that can be computed together
                    while (!need && j1 < split->graph.n_nodes - 1) {
                        t = split->graph.nodes[++j1];
                        need = sched->callback_eval(t, true, sched->callback_eval_user_data);
                    }

                    struct ggml_cgraph gv = ggml_graph_view(&split->graph, j0, j1 + 1);

                    enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &gv);
                    if (ec != GGML_STATUS_SUCCESS) {
                        return ec;
                    }

                    // TODO: pass backend to the callback, then the user can decide if they want to synchronize
                    ggml_backend_synchronize(split_backend);

                    if (need && !sched->callback_eval(t, false, sched->callback_eval_user_data)) {
                        break;
                    }

                    j0 = j1;
                }
            }
        }

        ggml_sched_xs_consumed(sched, split_id, split_backend);

        // record the event of this split
        if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
            ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
        }
        if (pp_trace) {
            const int64_t sp_tc = ggml_time_us();
            const double c_ms = (sp_tc - sp_tw) / 1000.0;
            const double wi_ms = (sp_tw - sp_ti) / 1000.0;
            if (split_id < 12 || pp_call_idx == 20) {
                char seg[160];
                snprintf(seg, sizeof(seg), " s%d(%s n=%d inp=%d z=%.2f ci=%.2f stg=%d hr=%d wi=%.2f c=%.2f)",
                        split_id, ggml_backend_name(split_backend), split->graph.n_nodes, split->n_inputs,
                        (sp_tz - sp_t0) / 1000.0, (sp_ti - sp_tz) / 1000.0, stage_used ? 1 : 0,
                        host_read_pending ? 1 : 0, wi_ms, c_ms);
                if (split_id < 12) {
                    pp_trace_line += seg;
                } else {
                    GGML_LOG_WARN("[PP-PIPE-SPLIT20]%s\n", seg);
                }
            }
        }

        prev_backend_id = split_backend_id;
    }

    if (use_pipe_tail) {
        const int c = sched->cur_copy;
        ggml_backend_t head_be = sched->backends[head_be_id];
        ggml_backend_t tail_be = sched->backends[tail_be_id];
        ggml_pipe_tail_state * st = ggml_backend_sched_pipe_tail_ensure(sched);
        const enum ggml_status prev_ec = ggml_backend_sched_pipe_tail_wait_slot(sched, c);
        if (prev_ec != GGML_STATUS_SUCCESS) {
            return prev_ec;
        }
        auto & slot = st->slots[c];
        std::vector<ggml_pipe_tail_cb_item> raw_cbs;
        std::vector<struct ggml_tensor *> tail_stage_inputs;
        std::vector<struct ggml_tensor *> tail_stage_cpys;
        size_t stage_need = 0;
        bool stage_overflow = false;
        if (slot.dst_ev_rec && sched->events[tail_be_id][c] != NULL) {
            ggml_backend_event_wait(head_be, sched->events[tail_be_id][c]);
        }
        for (int sid = tail_start; sid < sched->n_splits; ++sid) {
            auto * sp = &splits[sid];
            for (int iid = 0; iid < sp->n_inputs; ++iid) {
                struct ggml_tensor * inp = sp->inputs[iid];
                if (ggml_backend_sched_is_host_weight(inp) || !sched->hv_tensor_requires_copy[hash_id(inp)]) {
                    continue;
                }
                ggml_backend_t inp_be = ggml_backend_sched_get_tensor_backend(sched, inp);
                if (inp_be != head_be) {
                    struct ggml_tensor * inp_cpy = tensor_copy(inp, tail_be_id, c);
                    if (inp_cpy != NULL && ggml_nbytes(inp) == 0 && ggml_nbytes(inp_cpy) == 0) {
                        continue;
                    }
                    bool captured = false;
                    if (sched->callback_input_copy != NULL &&
                            inp_be != NULL &&
                            ggml_backend_dev_type(ggml_backend_get_device(inp_be)) == GGML_BACKEND_DEVICE_TYPE_CPU &&
                            inp->buffer != NULL && ggml_backend_buffer_is_host(inp->buffer)) {
                        t_pipe_tail_capture = &raw_cbs;
                        captured = sched->callback_input_copy(tail_be, inp, inp_cpy, sched->callback_input_copy_user_data);
                        t_pipe_tail_capture = NULL;
                    }
                    if (!captured) {
                        const size_t nbytes = ggml_nbytes(inp);
                        const size_t aligned = (nbytes + 255u) & ~size_t(255u);
                        if (aligned < nbytes || aligned > SIZE_MAX - stage_need) {
                            stage_overflow = true;
                            break;
                        }
                        stage_need += aligned;
                        tail_stage_inputs.push_back(inp);
                        tail_stage_cpys.push_back(inp_cpy);
                    }
                }
            }
        }
        bool tail_stage_ok = (stage_need == 0);
        if (!stage_overflow && stage_need > 0) {
            tail_stage_ok = ggml_backend_sched_ensure_host_stage(sched, tail_be_id, c, stage_need);
        }
        std::vector<std::pair<struct ggml_tensor *, ggml_pipe_tail_stage_item>> raw_stage;
        size_t n_peer = 0;
        bool peer_ok = tail_stage_ok;
        if (peer_ok) {
            for (int sid = tail_start; sid < sched->n_splits && peer_ok; ++sid) {
                auto * sp = &splits[sid];
                for (int iid = 0; iid < sp->n_inputs; ++iid) {
                    struct ggml_tensor * inp = sp->inputs[iid];
                    if (ggml_backend_sched_is_host_weight(inp) || !sched->hv_tensor_requires_copy[hash_id(inp)]) {
                        continue;
                    }
                    if (ggml_backend_sched_get_tensor_backend(sched, inp) == head_be) {
                        struct ggml_tensor * inp_cpy = tensor_copy(inp, tail_be_id, c);
                        if (!peer_src_async_fn(head_be, tail_be, inp, inp_cpy, NULL)) {
                            peer_ok = false;
                            break;
                        }
                        n_peer++;
                    }
                }
            }
            for (size_t i = 0; i < tail_stage_inputs.size() && peer_ok; ++i) {
                struct ggml_tensor * inp = tail_stage_inputs[i];
                struct ggml_tensor * inp_cpy = tail_stage_cpys[i];
                ggml_backend_t inp_be = ggml_backend_sched_get_tensor_backend(sched, inp);
                if (!(inp->flags & GGML_TENSOR_FLAG_INPUT)) {
                    ggml_backend_synchronize(inp_be);
                }
                const size_t nbytes = ggml_nbytes(inp);
                const size_t aligned = (nbytes + 255u) & ~size_t(255u);
                const size_t off = sched->host_stage_off[tail_be_id][c];
                uint8_t * dst_stage = sched->host_stage_ptr[tail_be_id][c] + off;
                memcpy(dst_stage, inp->data, nbytes);
                sched->host_stage_off[tail_be_id][c] = off + aligned;
                raw_stage.emplace_back(inp_cpy, ggml_pipe_tail_stage_item{ NULL, dst_stage, nbytes });
            }
        }
        if (peer_ok) {
            if (n_peer > 0) {
                ggml_backend_dev_t head_dev = ggml_backend_get_device(head_be);
                if (slot.xfer_ev == NULL || slot.xfer_dev != head_dev) {
                    if (slot.xfer_ev != NULL) {
                        ggml_backend_event_free(slot.xfer_ev);
                    }
                    slot.xfer_ev = ggml_backend_event_new(head_dev);
                    slot.xfer_dev = head_dev;
                }
                if (slot.xfer_ev != NULL) {
                    ggml_backend_event_record(slot.xfer_ev, head_be);
                    slot.xfer_ev_rec = true;
                } else {
                    peer_ok = false;
                }
            } else {
                slot.xfer_ev_rec = false;
            }
        }
        if (peer_ok && ggml_pipe_tail_snapshot(sched, st, slot, tail_start, tail_be_id, raw_stage, raw_cbs, pp_trace, pp_call_idx)) {
            static std::atomic<bool> logged_tail{false};
            if (!logged_tail.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_WARN("%s: [PP-PIPE-TAIL] engaged (%s [s%d..s%d] -> %s [s%d..s%d], peer=%zu, stage=%zu, cbs=%zu, tensors=%zu; GGML_SCHED_PIPE_STAGE_THREADS=0 disables)\n",
                        __func__, ggml_backend_name(head_be), head_start, tail_start - 1,
                        ggml_backend_name(tail_be), tail_start, sched->n_splits - 1,
                        n_peer, slot.stage_items.size(), slot.pre_cbs.size(), slot.tensors.size());
            }
            {
                std::lock_guard<std::mutex> lk(st->mu);
                st->head_be_id = head_be_id;
                st->tail_be_id = tail_be_id;
                st->tail_backend = tail_be;
                st->last_tail_copy = c;
                st->last_tail_queued = true;
                slot.pending_jobs++;
                slot.busy = true;
                slot.dst_ev_rec = true;
                ggml_pipe_tail_job job;
                job.kind = ggml_pipe_tail_job::TAIL_SPLITS;
                job.slot_idx = c;
                st->queue.push_back(job);
                st->cv.notify_one();
            }
            if (pp_trace) {
                GGML_LOG_WARN("%s head_tot=%.2fms (tail s%d..s%d queued to worker)\n",
                        pp_trace_line.c_str(), (ggml_time_us() - pp_all_t0) / 1000.0, tail_start, sched->n_splits - 1);
            }
            return GGML_STATUS_SUCCESS;
        }
        // Fallback: drain head & tail worker and run tail inline.
        ggml_pipe_tail_clear_cbs(raw_cbs);
        ggml_backend_synchronize(head_be);
        ggml_backend_sched_pipe_tail_drain_internal(sched);
        for (int split_id = tail_start; split_id < sched->n_splits; split_id++) {
            struct ggml_backend_sched_split * split = &splits[split_id];
            int split_backend_id = split->backend_id;
            ggml_backend_t split_backend = sched->backends[split_backend_id];
            bool stage_ready = false;
            bool stage_used  = false;
            if (ggml_sched_pipe_stage_enabled()) {
                size_t fb_need = 0;
                bool fb_ov = false;
                for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                    struct ggml_tensor * input = split->inputs[input_id];
                    if (!ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                        struct ggml_tensor * input_cpy = tensor_copy(input, split_backend_id, sched->cur_copy);
                        if (ggml_backend_sched_can_stage_async(sched, split_backend_id, input, input_cpy)) {
                            const size_t nbytes = ggml_nbytes(input);
                            const size_t aligned = (nbytes + 255u) & ~size_t(255u);
                            if (aligned < nbytes || aligned > SIZE_MAX - fb_need) { fb_ov = true; break; }
                            fb_need += aligned;
                        }
                    }
                }
                if (!fb_ov && fb_need > 0) {
                    stage_ready = ggml_backend_sched_ensure_host_stage(sched, split_backend_id, sched->cur_copy, fb_need);
                }
            }
            bool host_read_pending = false;
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                struct ggml_tensor * input = split->inputs[input_id];
                if (!ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                    host_read_pending |= ggml_backend_sched_copy_input(sched, split, input, stage_ready, &stage_used);
                }
            }
            if (stage_used && sched->host_stage_ev[split_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_record(sched->host_stage_ev[split_backend_id][sched->cur_copy], split_backend);
                sched->host_stage_ev_rec[split_backend_id][sched->cur_copy] = true;
            }
            if (host_read_pending) {
                ggml_backend_synchronize(split_backend);
            }
            for (int input_id = 0; input_id < split->n_inputs; input_id++) {
                struct ggml_tensor * input = split->inputs[input_id];
                if (ggml_backend_sched_is_host_weight(input) && sched->hv_tensor_requires_copy[hash_id(input)]) {
                    ggml_backend_sched_copy_input(sched, split, input, false, nullptr);
                }
            }
            enum ggml_status ec = ggml_backend_graph_compute_async(split_backend, &split->graph);
            if (ec != GGML_STATUS_SUCCESS) {
                return ec;
            }
            if (sched->events[split_backend_id][sched->cur_copy] != NULL) {
                ggml_backend_event_record(sched->events[split_backend_id][sched->cur_copy], split_backend);
            }
        }
    }
    if (pp_trace) {
        GGML_LOG_WARN("%s tot=%.2fms\n", pp_trace_line.c_str(), (ggml_time_us() - pp_all_t0) / 1000.0);
    }

    return GGML_STATUS_SUCCESS;
}

static void ggml_sched_moe_cache_layer_devices(ggml_backend_sched_t sched) {
    if (!sched->moe_cache_session || !sched->moe_cache_api.set_layer_device) {
        return;
    }
    for (int il = 0; il < sched->moe_n_layer_backends; il++) {
        const int id = sched->moe_layer_backend_ids[il];
        if (id >= 0 && id < sched->n_backends) {
            sched->moe_cache_api.set_layer_device(sched->moe_cache_session, il, sched->backends[id]);
        }
    }
}

void ggml_backend_sched_set_moe_cache_layer_backends(ggml_backend_sched_t sched,
        const ggml_backend_t * backends, int n_layer) {
    GGML_ASSERT(sched);
    free(sched->moe_layer_backend_ids);
    sched->moe_layer_backend_ids = nullptr;
    sched->moe_n_layer_backends  = 0;
    if (!backends || n_layer <= 0) {
        return;
    }
    sched->moe_layer_backend_ids = (int *) malloc((size_t) n_layer * sizeof(int));
    GGML_ASSERT(sched->moe_layer_backend_ids);
    sched->moe_n_layer_backends = n_layer;
    for (int il = 0; il < n_layer; il++) {
        sched->moe_layer_backend_ids[il] = -1;
        for (int id = 0; id < sched->n_backends; id++) {
            if (backends[il] && sched->backends[id] == backends[il]) {
                sched->moe_layer_backend_ids[il] = id;
                break;
            }
        }
    }
    ggml_sched_moe_cache_layer_devices(sched);
}

// the session a new scheduler gets when nobody sets a mode: the first provider that accepts the default config
static void ggml_sched_moe_cache_default(ggml_backend_sched_t sched) {
    void * cache_backends[GGML_SCHED_MAX_BACKENDS];
    for (int b = 0; b < sched->n_backends; b++) {
        cache_backends[b] = sched->backends[b];
    }
    for (const ggml_moe_cache_api & api :
            ggml_moe_cache_provider_candidates(cache_backends, sched->n_backends)) {
        void * session = api.session_create(cache_backends, sched->n_backends, nullptr);
        if (session) {
            sched->moe_cache_session = session;
            sched->moe_cache_api     = api;
            sched->moe_cache_made    = 1;
            break;
        }
    }
    ggml_sched_moe_cache_layer_devices(sched);
}

ggml_backend_sched_t ggml_backend_sched_new(
        ggml_backend_t * backends,
        ggml_backend_buffer_type_t * bufts,
        int n_backends,
        size_t graph_size,
        bool parallel,
        bool op_offload) {
    GGML_ASSERT(n_backends > 0);
    GGML_ASSERT(n_backends <= GGML_SCHED_MAX_BACKENDS);
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[n_backends - 1])) == GGML_BACKEND_DEVICE_TYPE_CPU);

    struct ggml_backend_sched * sched = (ggml_backend_sched *) calloc(1, sizeof(struct ggml_backend_sched));

    const char * GGML_SCHED_DEBUG = getenv("GGML_SCHED_DEBUG");
    sched->debug = GGML_SCHED_DEBUG ? atoi(GGML_SCHED_DEBUG) : 0;

    sched->debug_realloc = 0;
#ifdef GGML_SCHED_NO_REALLOC
    sched->debug_realloc = 1;
#endif
    const char * GGML_SCHED_DEBUG_REALLOC = getenv("GGML_SCHED_DEBUG_REALLOC");
    sched->debug_realloc = GGML_SCHED_DEBUG_REALLOC ? atoi(GGML_SCHED_DEBUG_REALLOC) : sched->debug_realloc;

    sched->n_backends = n_backends;
    sched->n_copies = parallel ? GGML_SCHED_MAX_COPIES : 1;
    sched->graph_size_cfg = graph_size;

    // initialize hash table
    // FIXME: needs to be size*2 to account for leafs (do it in graph_split instead)
    sched->hash_set    = ggml_hash_set_new(graph_size);
    sched->hv_tensor_backend_ids   = (int *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
    sched->hv_tensor_copies_cap    = sched->hash_set.size * (size_t) sched->n_backends * (size_t) sched->n_copies;
    sched->hv_tensor_copies        = (ggml_tensor **) malloc(sched->hv_tensor_copies_cap * sizeof(struct ggml_tensor *));
    sched->hv_tensor_requires_copy = (bool *) malloc(sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));

    const size_t ggml_sched_max_splits = graph_size; // at most there is one split for each node in the graph
    const size_t nodes_size = graph_size + ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    sched->node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->node_backend_ids[0]));
    sched->leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->leaf_backend_ids[0]));
    sched->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_node_backend_ids[0]));
    sched->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(sched->prev_leaf_backend_ids[0]));

    sched->graph_size      = 0;
    sched->prev_graph_size = 0;

    sched->context_buffer_size = ggml_sched_max_splits*GGML_SCHED_MAX_SPLIT_INPUTS*2*sizeof(struct ggml_tensor) + ggml_graph_overhead_custom(graph_size, false);
    // the split context is allocated by the first ggml_backend_sched_split_graph, sized for the graph it splits (same bound
    // per node, from that graph's nodes and leafs): a scheduler sized for 163,840 nodes needed 3.3 GiB up front, of which a
    // decode or verify split uses ~155 MiB, and Windows commits all of it (GH #180)
    sched->context_buffer_size_max = sched->context_buffer_size;
    sched->context_buffer = NULL;
    sched->context_buffer_size = 0;
    GGML_LOG_DEBUG("%s: [SCHEDMEM] sched %p: graph size %zu, split context up to %.1f MiB (allocated at the first split), node id arrays %.1f MiB\n", __func__,
            (void *) sched, graph_size, sched->context_buffer_size_max / (1024.0 * 1024.0), 4.0 * nodes_size * sizeof(int) / (1024.0 * 1024.0));

    const int initial_splits_capacity = 16;
    sched->splits = (ggml_backend_sched_split *) calloc(initial_splits_capacity, sizeof(sched->splits[0]));
    sched->splits_capacity = initial_splits_capacity;

    sched->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    sched->graph_inputs = (struct ggml_tensor **) calloc(sched->graph_inputs_capacity, sizeof(struct ggml_tensor *));

    for (int b = 0; b < n_backends; b++) {
        sched->backends[b] = backends[b];
        sched->bufts[b] = bufts ? bufts[b] : ggml_backend_get_default_buffer_type(backends[b]);
        GGML_ASSERT(ggml_backend_supports_buft(backends[b], sched->bufts[b]));

        struct ggml_backend_dev_props props;
        ggml_backend_dev_get_props(ggml_backend_get_device(backends[b]), &props);
        sched->fast_async_host_input[b] = props.caps.fast_async_host_input && backends[b]->iface.set_tensor_async != NULL && !ggml_backend_is_meta(backends[b]);

        if (sched->n_copies > 1) {
            for (int c = 0; c < sched->n_copies; c++) {
                sched->events[b][c] = ggml_backend_event_new(backends[b]->device);
            }
        }
    }

    ggml_sched_moe_cache_default(sched);

    sched->moe_keep_default = -1;
    sched->moe_keep_layer   = nullptr;
    sched->moe_keep_n_layer = 0;

    sched->galloc = ggml_gallocr_new_n(sched->bufts, n_backends);
    sched->op_offload = op_offload;
    sched->xs = ggml_sched_xs_new();

    ggml_backend_sched_reset(sched);

    return sched;
}

int ggml_backend_sched_moe_cache_status(ggml_backend_sched_t sched, size_t * allocated_bytes) {
    *allocated_bytes = 0;
    if (!sched || !sched->moe_cache_session) {
        return 0;
    }
    if (!sched->moe_cache_api.session_status) {
        return -1;
    }
    return sched->moe_cache_api.session_status(sched->moe_cache_session, allocated_bytes);
}

void ggml_backend_sched_moe_cache_set_skip_tail(ggml_backend_sched_t sched, int rank, bool mass) {
    GGML_ASSERT(rank >= 0 && rank <= 9);
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.set_skip_tail) {
        return;
    }
    if (sched->moe_skip_tail == rank && sched->moe_skip_mass == mass && sched->moe_skip_tail_session == sched->moe_cache_session) {
        return;
    }
    // The previous graph may still read the old policy's tables.
    ggml_backend_sched_synchronize(sched);
    sched->moe_cache_api.set_skip_tail(sched->moe_cache_session, rank, mass);
    sched->moe_skip_tail = rank;
    sched->moe_skip_mass = mass;
    sched->moe_skip_tail_session = sched->moe_cache_session;
}

void ggml_backend_sched_moe_cache_set_decode_window(ggml_backend_sched_t sched, bool decode) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.set_decode_window) {
        return;
    }
    sched->moe_cache_api.set_decode_window(sched->moe_cache_session, decode);
}

void ggml_backend_sched_set_moe_cache(
        ggml_backend_sched_t sched, enum ggml_moe_cache_mode mode, size_t budget_mib) {
    GGML_ASSERT(sched);
    if (mode == GGML_MOE_CACHE_MODE_UNSPECIFIED) {
        return;
    }

    sched->moe_cache_donor = nullptr;
    if (sched->moe_cache_session && sched->moe_cache_api.session_destroy) {
        sched->moe_cache_api.session_destroy(sched->moe_cache_session);
        sched->moe_skip_tail_session = nullptr;
    }
    sched->moe_cache_session = nullptr;
    sched->moe_cache_api = ggml_moe_cache_api{};
    sched->moe_cache_made = 0;
    sched->moe_cache_suspended = false;
    if (mode == GGML_MOE_CACHE_MODE_OFF) {
        return;
    }
    sched->moe_cache_made        = 2;
    sched->moe_cache_mode_last   = mode;
    sched->moe_cache_budget_last = budget_mib;

    void * cache_backends[GGML_SCHED_MAX_BACKENDS];
    for (int index = 0; index < sched->n_backends; index++) {
        cache_backends[index] = sched->backends[index];
    }

    // Probe the providers against this scheduler's backend set and pick the
    // first one that can create a session, retrying another provider when
    // session_create returns null.
    const int automatic = mode == GGML_MOE_CACHE_MODE_AUTO ? 1 : 0;
    bool provider_tried = false;
    for (const ggml_moe_cache_api & api :
            ggml_moe_cache_provider_candidates(cache_backends, sched->n_backends)) {
        ggml_moe_cache_config config = {};
        if (!api.query_config || !api.query_config(automatic, budget_mib, &config)) {
            continue;
        }
        provider_tried = true;
        void * session = api.session_create(cache_backends, sched->n_backends, &config);
        if (session) {
            sched->moe_cache_session = session;
            sched->moe_cache_api = api;
            break;
        }
    }
    if (provider_tried && !sched->moe_cache_session) {
        GGML_LOG_INFO("[moe-cache] session creation failed: all candidate providers returned null\n");
    }
    ggml_sched_moe_cache_layer_devices(sched);
}

// fork: warm the serving cache without synthetic decode plans or calibration samples.
int ggml_backend_sched_moe_cache_warm(
        ggml_backend_sched_t sched, const ggml_moe_cache_tensor_desc * tensors,
        const uint64_t * const * counts, int n_tensors) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.warm ||
        !tensors || n_tensors <= 0) {
        return 0;
    }
    ggml_backend_sched_synchronize(sched);
    try {
        return sched->moe_cache_api.warm(sched->moe_cache_session, tensors, counts, n_tensors);
    } catch (const std::bad_alloc &) {
        GGML_LOG_WARN("[moe-cache] warm skipped after host allocation failure\n");
        return 0;
    }
}

int ggml_backend_sched_moe_cache_device_prepare(ggml_backend_sched_t sched,
        const ggml_moe_cache_tensor_desc * tensors, int n_tensors) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.device_prepare ||
            n_tensors < 0 || (n_tensors > 0 && !tensors)) {
        return 0;
    }
    ggml_backend_sched_synchronize(sched);
    return sched->moe_cache_api.device_prepare(sched->moe_cache_session, tensors, n_tensors);
}

int ggml_backend_sched_moe_cache_device_copy(ggml_backend_sched_t sched, ggml_backend_t backend,
        struct ggml_tensor * dst, const void * host_base, const uint8_t * used, int64_t n_expert, size_t dst_stride) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.device_copy || !backend || !dst || !host_base ||
            !used || n_expert <= 0) {
        return 0;
    }
    return sched->moe_cache_api.device_copy(sched->moe_cache_session, backend, dst, host_base, used, n_expert, dst_stride);
}

int ggml_backend_sched_moe_cache_decode_capacity(ggml_backend_sched_t sched, int64_t n_expert_used,
        const int32_t * types, int n_types) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.decode_capacity || n_expert_used <= 0 ||
            !types || n_types <= 0) {
        return 0;
    }
    return sched->moe_cache_api.decode_capacity(sched->moe_cache_session, n_expert_used, types, n_types);
}

void ggml_backend_sched_moe_cache_print_stats(ggml_backend_sched_t sched) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.print_stats) {
        GGML_LOG_INFO("[moe-cache] phase snapshot unavailable: reason=no-provider\n");
        return;
    }
    ggml_backend_sched_synchronize(sched);
    sched->moe_cache_api.print_stats(sched->moe_cache_session);
}

bool ggml_backend_sched_reset_compute(ggml_backend_sched_t sched) {
    if (!sched) {
        return false;
    }
    ggml_backend_sched_synchronize(sched);
    ggml_gallocr_t replacement = ggml_gallocr_new_n(sched->bufts, sched->n_backends);
    if (!replacement) {
        return false;
    }
    ggml_backend_sched_reset(sched);
    ggml_gallocr_free(sched->galloc);
    sched->galloc = replacement;
    sched->plan_gen++;
    bool any_plan = false;
    for (int i = 0; i < GGML_SCHED_MAX_PLANS; i++) {
        if (sched->plans[i]) {
            // the spare plans' tensors point into the freed allocator's buffers
            sched->plans[i]->is_alloc = false;
            any_plan = true;
        }
    }
    if (any_plan) {
        ggml_gallocr_set_epoch_on_realloc(sched->galloc, true);
    }
    sched->moe_cache_device_graph = false;
    sched->n_splits = 0;
    sched->debug_prev_graph_size = 0;
    return true;
}

size_t ggml_backend_sched_moe_cache_trim(ggml_backend_sched_t sched, size_t bytes) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.trim || !bytes) {
        return 0;
    }
    ggml_backend_sched_synchronize(sched);
    const size_t released = sched->moe_cache_api.trim(sched->moe_cache_session, bytes);
    ggml_backend_sched_reset(sched);
    return released;
}

size_t ggml_backend_sched_moe_cache_restore(ggml_backend_sched_t sched) {
    if (!sched || !sched->moe_cache_session || !sched->moe_cache_api.restore) {
        return 0;
    }
    ggml_backend_sched_synchronize(sched);
    const size_t restored = sched->moe_cache_api.restore(sched->moe_cache_session);
    ggml_backend_sched_reset(sched);
    return restored;
}

bool ggml_backend_sched_moe_cache_suspend(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    if (!sched->moe_cache_session || sched->moe_cache_suspended || !sched->moe_cache_api.session_destroy) {
        return false;
    }
    ggml_backend_sched_synchronize(sched);
    sched->moe_cache_api.session_destroy(sched->moe_cache_session);
    sched->moe_skip_tail_session = nullptr;
    sched->moe_cache_session   = nullptr;
    sched->moe_cache_suspended = true;
    sched->moe_cache_device_graph = false;
    ggml_backend_sched_reset(sched);
    return true;
}

void ggml_backend_sched_moe_cache_resume(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    if (!sched->moe_cache_suspended) {
        return;
    }
    sched->moe_cache_suspended = false;
    if (sched->moe_cache_made == 2) {
        ggml_backend_sched_set_moe_cache(sched, sched->moe_cache_mode_last, sched->moe_cache_budget_last);
    } else {
        sched->moe_cache_api = ggml_moe_cache_api{};
        ggml_sched_moe_cache_default(sched);
    }
    if (sched->moe_cache_session && sched->moe_cache_api.prompt_resume) {
        sched->moe_cache_api.prompt_resume(sched->moe_cache_session);
    }
    // B1 destroys and recreates the cache session. Restore prediction settings
    // on the new session as well as its prompt/profile state.
    ggml_backend_sched_moe_cache_prefetch_configure(sched, sched->moe_cache_prefetch_mode);
    ggml_backend_sched_reset(sched);
}

void ggml_backend_sched_set_moe_expert_keep(
        ggml_backend_sched_t sched, int32_t keep_default, const int32_t * keep_per_layer, int32_t n_layer) {
    GGML_ASSERT(sched);
    free(sched->moe_keep_layer);
    sched->moe_keep_layer   = nullptr;
    sched->moe_keep_n_layer = 0;
    sched->moe_keep_default = keep_default < 0 ? -1 : keep_default;
    if (keep_per_layer && n_layer > 0) {
        sched->moe_keep_layer = (int32_t *) malloc(sizeof(int32_t) * n_layer);
        GGML_ASSERT(sched->moe_keep_layer);
        memcpy(sched->moe_keep_layer, keep_per_layer, sizeof(int32_t) * n_layer);
        sched->moe_keep_n_layer = n_layer;
    }
}

static void ggml_backend_sched_free_plans(ggml_backend_sched_t sched) {
    for (int pi = 0; pi < GGML_SCHED_MAX_PLANS; pi++) {
        struct ggml_backend_sched_plan * p = sched->plans[pi];
        if (!p) {
            continue;
        }
        ggml_free(p->ctx);
        ggml_hash_set_free(&p->hash_set);
        for (int i = 0; i < p->splits_capacity; i++) {
            free(p->splits[i].inputs);
        }
        free(p->splits);
        free(p->graph_inputs);
        free(p->hv_tensor_backend_ids);
        free(p->hv_tensor_copies);
        free(p->hv_tensor_requires_copy);
        free(p->node_backend_ids);
        free(p->leaf_backend_ids);
        free(p->prev_node_backend_ids);
        free(p->prev_leaf_backend_ids);
        free(p->context_buffer);
        free(p->graph.nodes);
        free(p->graph.leafs);
        free(p);
        sched->plans[pi] = NULL;
    }
    sched->plan_cur = 0;
}

void ggml_backend_sched_free(ggml_backend_sched_t sched) {
    if (sched == NULL) {
        return;
    }
    ggml_backend_sched_pipe_tail_stop(sched);
    free(sched->moe_keep_layer);
    sched->moe_keep_layer = nullptr;
    if (sched->moe_cache_session && sched->moe_cache_api.session_destroy) {
        sched->moe_cache_api.session_destroy(sched->moe_cache_session);
        sched->moe_skip_tail_session = nullptr;
        sched->moe_cache_session = NULL;
    }
    ggml_backend_sched_free_host_stage(sched);
    for (int b = 0; b < sched->n_backends; b++) {
        for (int c = 0; c < GGML_SCHED_MAX_COPIES; c++) {
            ggml_backend_event_free(sched->events[b][c]);
            sched->events[b][c] = NULL;
        }
        ggml_backend_event_free(sched->prefetch_events[b]);
    }
    ggml_sched_xs_free(sched->xs);
    sched->xs = NULL;
    ggml_gallocr_free(sched->galloc);
    ggml_free(sched->ctx);
    ggml_hash_set_free(&sched->hash_set);
    for (int i = 0; i < sched->splits_capacity; i++) {
        free(sched->splits[i].inputs);
    }
    free(sched->splits);
    free(sched->graph_inputs);
    free(sched->hv_tensor_backend_ids);
    free(sched->hv_tensor_copies);
    free(sched->hv_tensor_requires_copy);
    free(sched->node_backend_ids);
    free(sched->leaf_backend_ids);
    free(sched->prev_node_backend_ids);
    free(sched->prev_leaf_backend_ids);
    free(sched->context_buffer);
    free(sched->graph.nodes);
    free(sched->graph.leafs);
    ggml_backend_sched_free_plans(sched);
    free(sched->moe_layer_backend_ids);
    free(sched);
}

void ggml_backend_sched_reset(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    // reset state for the next run
    if (!sched->is_reset) {
        ggml_hash_set_reset(&sched->hash_set);
        memset(sched->hv_tensor_backend_ids,  -1, sched->hash_set.size * sizeof(sched->hv_tensor_backend_ids[0]));
        memset(sched->hv_tensor_copies,        0, sched->hash_set.size * sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *));
        memset(sched->hv_tensor_requires_copy, 0, sched->hash_set.size * sizeof(sched->hv_tensor_requires_copy[0]));
        sched->is_reset = true;
    }
    sched->is_alloc = false;
}

void ggml_backend_sched_reserve_size(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph, size_t * sizes) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);
    GGML_ASSERT(sizes);

    ggml_backend_sched_reset(sched);

    ggml_backend_sched_synchronize(sched);

    sched->xs_measure = true;
    ggml_backend_sched_split_graph(sched, measure_graph);
    sched->xs_measure = false;

    ggml_gallocr_reserve_n_size(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids, sizes);
}

bool ggml_backend_sched_reserve(ggml_backend_sched_t sched, struct ggml_cgraph * measure_graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= measure_graph->n_nodes + measure_graph->n_leafs);

    ggml_backend_sched_synchronize(sched);

    ggml_backend_sched_split_graph(sched, measure_graph);

    if (!ggml_gallocr_reserve_n(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids)) {
        sched->preserve_output_hash_valid = false;
        return false;
    }

    ggml_backend_sched_reset(sched);
    sched->preserve_output_hash_valid = false;

    return true;
}

bool ggml_backend_sched_alloc_graph(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    GGML_ASSERT((int)sched->hash_set.size >= graph->n_nodes + graph->n_leafs);
    GGML_ASSERT(!sched->is_alloc);

    sched->cur_copy = sched->next_copy;
    sched->next_copy = (sched->next_copy + 1) % sched->n_copies;

    ggml_backend_sched_split_graph(sched, graph);

    if (!ggml_backend_sched_alloc_splits(sched)) {
        return false;
    }

    sched->is_alloc = true;

    return true;
}

enum ggml_status ggml_backend_sched_graph_compute(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    enum ggml_status err = ggml_backend_sched_graph_compute_async(sched, graph);
    if (err != GGML_STATUS_FAILED) {
        ggml_backend_sched_synchronize(sched);
    }
    return err;
}

enum ggml_status ggml_backend_sched_graph_compute_async(ggml_backend_sched_t sched, struct ggml_cgraph * graph) {
    GGML_ASSERT(sched);
    if (!sched->is_reset && !sched->is_alloc) {
        ggml_backend_sched_reset(sched);
    }

    if (!sched->is_alloc) {
        if (!ggml_backend_sched_alloc_graph(sched, graph)) {
            return GGML_STATUS_ALLOC_FAILED;
        }
    }

    return ggml_backend_sched_compute_splits(sched);
}

struct ggml_backend_sched_bookkeep_perf ggml_backend_sched_get_bookkeep_perf(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->bookkeep;
}

void ggml_backend_sched_synchronize(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    ggml_backend_sched_pipe_tail_drain_internal(sched);
    for (int i = 0; i < sched->n_backends; i++) {
        ggml_backend_synchronize(sched->backends[i]);
    }
    ggml_sched_xs_sync(sched->xs);
    if (!sched->is_alloc) {
        // if the graph is not already allocated, always use copy 0 after a synchronization
        // this ensures that during generation the same copy is used every time,
        // which avoids changes in the graph that could cause CUDA or other graphs to be disabled
        sched->next_copy = 0;
    }
}

void ggml_backend_sched_moe_cache_prefetch_configure(ggml_backend_sched_t sched, int mode) {
    GGML_ASSERT(sched);
    sched->moe_cache_prefetch_mode = mode;
    if (sched->moe_cache_session && sched->moe_cache_api.prefetch_configure) {
        sched->moe_cache_api.prefetch_configure(sched->moe_cache_session, mode);
    }
}

void ggml_backend_sched_set_eval_callback(ggml_backend_sched_t sched, ggml_backend_sched_eval_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_eval = callback;
    sched->callback_eval_user_data = user_data;
}

void ggml_backend_sched_set_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_copy = callback;
    sched->callback_copy_user_data = user_data;
}

void ggml_backend_sched_set_input_copy_callback(ggml_backend_sched_t sched, ggml_backend_sched_input_copy_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_input_copy = callback;
    sched->callback_input_copy_user_data = user_data;
}

void ggml_backend_sched_set_realloc_callback(ggml_backend_sched_t sched, ggml_backend_sched_realloc_callback callback, void * user_data) {
    GGML_ASSERT(sched);
    sched->callback_realloc = callback;
    sched->callback_realloc_user_data = user_data;
}

void ggml_backend_sched_set_preserve_output_copies(ggml_backend_sched_t sched, bool preserve) {
    GGML_ASSERT(sched);
    if (sched->preserve_output_copies != preserve) {
        sched->preserve_output_copies = preserve;
        sched->preserve_output_hash_valid = false;
    }
}

int ggml_backend_sched_get_n_splits(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_splits;
}

int ggml_backend_sched_get_n_copies(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_copies;
}

bool ggml_backend_sched_set_n_copies(ggml_backend_sched_t sched, int n_copies) {
    if (!sched || n_copies < 1 || n_copies > GGML_SCHED_MAX_COPIES) {
        return false;
    }
    if (sched->n_copies == n_copies) {
        return true;
    }
    if (n_copies > 1 && sched->xs && sched->xs->enabled) {
        return false;
    }
    const size_t copies_count = sched->hash_set.size * (size_t) sched->n_backends * (size_t) n_copies;
    const bool need_alloc = copies_count > sched->hv_tensor_copies_cap;
    struct ggml_tensor ** new_copies = NULL;
    if (need_alloc) {
        new_copies = (struct ggml_tensor **) calloc(copies_count, sizeof(struct ggml_tensor *));
        if (!new_copies) {
            return false;
        }
    }
    bool created[GGML_SCHED_MAX_BACKENDS][GGML_SCHED_MAX_COPIES] = {};
    if (n_copies > 1) {
        for (int b = 0; b < sched->n_backends; b++) {
            ggml_backend_dev_t dev = sched->backends[b]->device;
            struct ggml_backend_dev_props props;
            ggml_backend_dev_get_props(dev, &props);
            const bool need_event = ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && props.caps.events;
            for (int c = 0; c < n_copies; c++) {
                if (sched->events[b][c] == NULL) {
                    sched->events[b][c] = ggml_backend_event_new(dev);
                    if (sched->events[b][c] == NULL) {
                        if (need_event) {
                            for (int rb = 0; rb <= b; rb++) {
                                for (int rc = 0; rc < n_copies; rc++) {
                                    if (created[rb][rc]) {
                                        ggml_backend_event_free(sched->events[rb][rc]);
                                        sched->events[rb][rc] = NULL;
                                    }
                                }
                            }
                            free(new_copies);
                            return false;
                        }
                        continue;
                    }
                    created[b][c] = true;
                }
            }
        }
    }
    ggml_backend_sched_synchronize(sched);
    ggml_backend_sched_free_plans(sched);
    if (n_copies == 1) {
        // Match parallel=false scheduler state exactly so decode never waits on leftover pipeline events.
        ggml_backend_sched_pipe_tail_stop(sched);
        ggml_backend_sched_free_host_stage(sched);
        for (int b = 0; b < sched->n_backends; b++) {
            for (int c = 0; c < GGML_SCHED_MAX_COPIES; c++) {
                if (sched->events[b][c] != NULL) {
                    ggml_backend_event_free(sched->events[b][c]);
                    sched->events[b][c] = NULL;
                }
            }
        }
    }
    if (need_alloc) {
        free(sched->hv_tensor_copies);
        sched->hv_tensor_copies = new_copies;
        sched->hv_tensor_copies_cap = copies_count;
    }
    sched->n_copies = n_copies;
    sched->cur_copy = 0;
    sched->next_copy = 0;
    sched->n_splits = 0;
    sched->moe_cache_device_graph = false;
    sched->plan_gen++;
    sched->is_reset = false;
    ggml_backend_sched_reset(sched);
    return true;
}

void ggml_backend_sched_synchronize_cur_copy(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    if (sched->n_copies <= 1 || !sched->is_alloc) {
        ggml_backend_sched_synchronize(sched);
        return;
    }
    const int c = sched->cur_copy;
    (void) ggml_backend_sched_pipe_tail_wait_slot(sched, c);
    for (int i = 0; i < sched->n_backends; i++) {
        if (sched->events[i][c] != NULL) {
            ggml_backend_event_synchronize(sched->events[i][c]);
        } else {
            ggml_backend_synchronize(sched->backends[i]);
        }
    }
}

int ggml_backend_sched_get_n_backends(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->n_backends;
}

ggml_backend_t ggml_backend_sched_get_backend(ggml_backend_sched_t sched, int i) {
    GGML_ASSERT(sched);
    GGML_ASSERT(i >= 0 && i < sched->n_backends);
    return sched->backends[i];
}

ggml_backend_buffer_type_t ggml_backend_sched_get_buffer_type(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return sched->bufts[backend_index];
}

bool ggml_backend_sched_set_donor(ggml_backend_sched_t sched, ggml_backend_sched_t donor) {
    if (sched == NULL) {
        return false;
    }
    if (donor == NULL) {
        sched->moe_cache_donor = nullptr;
        ggml_gallocr_set_donor(sched->galloc, NULL);
        return true;
    }
    if (donor == sched || donor->n_backends != sched->n_backends) {
        return false;
    }
    for (int i = 0; i < sched->n_backends; i++) {
        if (donor->bufts[i] != sched->bufts[i]) {
            return false;
        }
    }
    ggml_gallocr_set_donor(sched->galloc, donor->galloc);
    return true;
}

bool ggml_backend_sched_set_donor_skip_host(ggml_backend_sched_t sched, bool skip_host) {
    if (sched == NULL || sched->galloc == NULL) {
        return false;
    }
    ggml_gallocr_set_donor_skip_host(sched->galloc, skip_host);
    return true;
}

bool ggml_backend_sched_shares_host_buffer(ggml_backend_sched_t sched) {
    if (sched == NULL || sched->galloc == NULL) {
        return false;
    }
    for (int i = 0; i < sched->n_backends; i++) {
        if (ggml_backend_buft_is_host(sched->bufts[i]) && ggml_gallocr_shares_buffer(sched->galloc, i)) {
            return true;
        }
    }
    return false;
}

bool ggml_backend_sched_set_moe_cache_donor(ggml_backend_sched_t sched, ggml_backend_sched_t donor) {
    if (!sched || sched->moe_cache_session || (donor && (donor == sched || donor->moe_cache_donor))) {
        return false;
    }
    if (donor) {
        if (donor->n_backends != sched->n_backends) { return false; }
        for (int i = 0; i < sched->n_backends; ++i) {
            if (donor->bufts[i] != sched->bufts[i]) { return false; }
        }
    }
    ggml_backend_sched_synchronize(sched);
    sched->moe_cache_donor = donor;
    ggml_backend_sched_reset(sched);
    return true;
}

bool ggml_backend_sched_set_buffer(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_buffer_t buffer) {
    return ggml_backend_sched_set_buffers(sched, backend, buffer ? &buffer : nullptr, buffer ? 1 : 0);
}

bool ggml_backend_sched_set_buffers(ggml_backend_sched_t sched, ggml_backend_t backend, ggml_backend_buffer_t * buffers, int n_buffers) {
    if (!sched || !sched->is_reset || sched->is_alloc) {
        return false;
    }
    const int backend_index = ggml_backend_sched_backend_id(sched, backend);
    if (backend_index < 0 || backend_index >= sched->n_backends) {
        return false;
    }
    ggml_backend_sched_synchronize(sched);
    return ggml_gallocr_set_buffers(sched->galloc, backend_index, buffers, n_buffers);
}

bool ggml_backend_sched_plan_fits_buffers(ggml_backend_sched_t sched, ggml_backend_t backend,
        const size_t * chunk_limits, int n_chunks, size_t * chunk_used, int * n_chunks_used) {
    if (!sched || !backend || !chunk_limits || n_chunks <= 0 || sched->is_alloc || sched->graph.n_nodes <= 0) {
        return false;
    }
    const int backend_index = ggml_backend_sched_backend_id(sched, backend);
    if (backend_index < 0 || backend_index >= sched->n_backends) {
        return false;
    }
    return ggml_gallocr_plan_fits_limits(sched->galloc, &sched->graph, sched->node_backend_ids, sched->leaf_backend_ids,
            backend_index, chunk_limits, n_chunks, chunk_used, n_chunks_used);
}

uint64_t ggml_backend_sched_get_alloc_epoch(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return ggml_gallocr_get_epoch(sched->galloc) + (sched->plan_gen << 40);
}

// fork ROUNDPREP: create a spare plan, empty (the first ggml_backend_sched_reset after it is swapped in clears it)
// frees a plan that ggml_backend_sched_plan_new could not finish (only the arrays it allocates)
static void ggml_backend_sched_plan_free_partial(struct ggml_backend_sched_plan * p) {
    free(p->hash_set.keys);
    free(p->hash_set.used);
    free(p->hv_tensor_backend_ids);
    free(p->hv_tensor_copies);
    free(p->hv_tensor_requires_copy);
    free(p->node_backend_ids);
    free(p->leaf_backend_ids);
    free(p->prev_node_backend_ids);
    free(p->prev_leaf_backend_ids);
    free(p->context_buffer);
    free(p->splits);
    free(p->graph_inputs);
    free(p);
}

// A spare plan is an optimization (one kept graph per slot). When host memory runs out (Windows commit limit, GH #180)
// return NULL so ggml_backend_sched_plan_select reports false and the caller keeps using the current plan, instead of
// aborting the process.
static struct ggml_backend_sched_plan * ggml_backend_sched_plan_new(ggml_backend_sched_t sched) {
    struct ggml_backend_sched_plan * p = (struct ggml_backend_sched_plan *) calloc(1, sizeof(struct ggml_backend_sched_plan));
    if (!p) {
        return NULL;
    }
    const size_t graph_size = sched->graph_size_cfg;
    // the hash set by hand: ggml_hash_set_new aborts when malloc fails
    const size_t hash_size = ggml_hash_size(graph_size);
    p->hash_set.size = hash_size;
    p->hash_set.keys = (struct ggml_tensor **) malloc(hash_size * sizeof(struct ggml_tensor *));
    p->hash_set.used = (ggml_bitset_t *) calloc(ggml_bitset_size(hash_size), sizeof(ggml_bitset_t));
    p->hv_tensor_backend_ids = (int *) malloc(hash_size * sizeof(p->hv_tensor_backend_ids[0]));
    p->hv_tensor_copies_cap  = hash_size * (size_t) sched->n_backends * (size_t) sched->n_copies;
    p->hv_tensor_copies      = (ggml_tensor **) malloc(p->hv_tensor_copies_cap * sizeof(struct ggml_tensor *));
    p->hv_tensor_requires_copy = (bool *) malloc(hash_size * sizeof(p->hv_tensor_requires_copy[0]));
    const size_t nodes_size = graph_size + graph_size*GGML_SCHED_MAX_SPLIT_INPUTS*2;
    p->node_backend_ids      = (int *) calloc(nodes_size, sizeof(p->node_backend_ids[0]));
    p->leaf_backend_ids      = (int *) calloc(nodes_size, sizeof(p->leaf_backend_ids[0]));
    p->prev_node_backend_ids = (int *) calloc(nodes_size, sizeof(p->prev_node_backend_ids[0]));
    p->prev_leaf_backend_ids = (int *) calloc(nodes_size, sizeof(p->prev_leaf_backend_ids[0]));
    // the context buffer is allocated by the first ggml_backend_sched_split_graph on this plan, sized for its graph
    p->context_buffer_size = 0;
    p->context_buffer = NULL;
    p->splits_capacity = 16;
    p->splits = (ggml_backend_sched_split *) calloc(p->splits_capacity, sizeof(p->splits[0]));
    p->graph_inputs_capacity = GGML_SCHED_MAX_SPLIT_INPUTS;
    p->graph_inputs = (struct ggml_tensor **) calloc(p->graph_inputs_capacity, sizeof(struct ggml_tensor *));
    const size_t plan_bytes = hash_size * (sizeof(struct ggml_tensor *) + sizeof(int) + sizeof(bool) +
                sched->n_backends * sched->n_copies * sizeof(struct ggml_tensor *)) +
            4 * nodes_size * sizeof(int) + p->context_buffer_size;
    if (!(p->hash_set.keys && p->hash_set.used && p->hv_tensor_backend_ids && p->hv_tensor_copies &&
            p->hv_tensor_requires_copy && p->node_backend_ids && p->leaf_backend_ids && p->prev_node_backend_ids &&
            p->prev_leaf_backend_ids && p->splits && p->graph_inputs)) {
        static std::atomic<bool> warned{false};
        if (!warned.exchange(true)) {
            GGML_LOG_WARN("%s: out of host memory for a spare graph plan (%.1f MiB, graph size %zu); "
                    "keeping the current plan (slower, not fatal)\n", __func__, plan_bytes / (1024.0 * 1024.0), graph_size);
        }
        ggml_backend_sched_plan_free_partial(p);
        return NULL;
    }
    {
        static std::atomic<int> n_plans{0};
        GGML_LOG_DEBUG("%s: [SCHEDMEM] spare plan #%d for sched %p: %.1f MiB up front (graph size %zu)\n", __func__,
                ++n_plans, (void *) sched, plan_bytes / (1024.0 * 1024.0), graph_size);
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_INFO("%s: spare graph plan uses %.1f MiB of host memory up front (graph size %zu; its split context is sized to its graph)\n", __func__,
                    plan_bytes / (1024.0 * 1024.0), graph_size);
        }
    }
    p->is_reset = false;
    p->is_alloc = false;
    return p;
}

#define GGML_SCHED_PLAN_SWAP(field) std::swap(sched->field, p->field)

bool ggml_backend_sched_plan_select(ggml_backend_sched_t sched, int slot) {
    GGML_ASSERT(sched);
    if (slot < 0 || slot >= GGML_SCHED_MAX_PLANS) {
        return false;
    }
    if (slot == sched->plan_cur) {
        return true;
    }
    // one graph copy only, and no expert-stream ring placement (its items are per split plan)
    if (sched->n_copies != 1 || (sched->xs && sched->xs->enabled)) {
        return false;
    }
    if (!sched->plans[slot]) {
        sched->plans[slot] = ggml_backend_sched_plan_new(sched);
        if (!sched->plans[slot]) {
            return false;
        }
        ggml_gallocr_set_epoch_on_realloc(sched->galloc, true);
    }
    struct ggml_backend_sched_plan * p = sched->plans[slot];
    GGML_SCHED_PLAN_SWAP(is_reset);
    GGML_SCHED_PLAN_SWAP(is_alloc);
    GGML_SCHED_PLAN_SWAP(hash_set);
    GGML_SCHED_PLAN_SWAP(hv_tensor_backend_ids);
    GGML_SCHED_PLAN_SWAP(hv_tensor_copies);
    GGML_SCHED_PLAN_SWAP(hv_tensor_copies_cap);
    GGML_SCHED_PLAN_SWAP(hv_tensor_requires_copy);
    GGML_SCHED_PLAN_SWAP(node_backend_ids);
    GGML_SCHED_PLAN_SWAP(leaf_backend_ids);
    GGML_SCHED_PLAN_SWAP(prev_node_backend_ids);
    GGML_SCHED_PLAN_SWAP(prev_leaf_backend_ids);
    GGML_SCHED_PLAN_SWAP(graph);
    GGML_SCHED_PLAN_SWAP(splits);
    GGML_SCHED_PLAN_SWAP(n_splits);
    GGML_SCHED_PLAN_SWAP(splits_capacity);
    GGML_SCHED_PLAN_SWAP(graph_inputs);
    GGML_SCHED_PLAN_SWAP(n_graph_inputs);
    GGML_SCHED_PLAN_SWAP(graph_inputs_capacity);
    GGML_SCHED_PLAN_SWAP(ctx);
    GGML_SCHED_PLAN_SWAP(context_buffer);
    GGML_SCHED_PLAN_SWAP(context_buffer_size);
    GGML_SCHED_PLAN_SWAP(moe_cache_device_graph);
    GGML_SCHED_PLAN_SWAP(debug_graph_size);
    GGML_SCHED_PLAN_SWAP(debug_prev_graph_size);
    GGML_SCHED_PLAN_SWAP(split_serial);
    // p now holds the plan of the slot we left; the selected slot's plan lives in the scheduler fields
    sched->plans[sched->plan_cur] = p;
    sched->plans[slot] = NULL;
    sched->plan_cur = slot;
    return true;
}

#undef GGML_SCHED_PLAN_SWAP

uint64_t ggml_backend_sched_get_plan_serial(ggml_backend_sched_t sched) {
    GGML_ASSERT(sched);
    return sched->split_serial;
}

size_t ggml_backend_sched_get_buffer_size(ggml_backend_sched_t sched, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);

    return ggml_gallocr_get_buffer_size(sched->galloc, backend_index);
}

void ggml_backend_sched_set_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node, ggml_backend_t backend) {
    GGML_ASSERT(sched);
    int backend_index = ggml_backend_sched_backend_id(sched, backend);
    GGML_ASSERT(backend_index >= 0 && backend_index < sched->n_backends);
    tensor_backend_id(node) = backend_index;
    SET_CAUSE(node, "usr");
    sched->is_reset = false;
}

ggml_backend_t ggml_backend_sched_get_tensor_backend(ggml_backend_sched_t sched, struct ggml_tensor * node) {
    GGML_ASSERT(sched);
    int backend_index = tensor_backend_id(node);
    if (backend_index == -1) {
        return NULL;
    }
    return sched->backends[backend_index];
}

// utils

bool ggml_op_alloc_size_may_expand(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CUMSUM:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_TOP_K_ROWS_PACKED:
        case GGML_OP_ARGMAX:
        case GGML_OP_CONV_2D:
            return true;
        default:
            return false;
    }
}

enum ggml_status ggml_backend_view_init(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->view_src != NULL);
    GGML_ASSERT(tensor->view_src->buffer != NULL);
    GGML_ASSERT(tensor->view_src->data != NULL);

    tensor->buffer = tensor->view_src->buffer;
    tensor->data = (char *)tensor->view_src->data + tensor->view_offs;
    return ggml_backend_buffer_init_tensor(tensor->buffer, tensor);
}

enum ggml_status ggml_backend_tensor_alloc(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, void * addr) {
    GGML_ASSERT(tensor);
    GGML_ASSERT(tensor->buffer == NULL);
    GGML_ASSERT(tensor->data == NULL);
    GGML_ASSERT(tensor->view_src == NULL);
    GGML_ASSERT(addr >= ggml_backend_buffer_get_base(buffer));
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer) ||
        (char *) addr + ggml_backend_buffer_get_alloc_size(buffer, tensor) <=
        (char *) ggml_backend_buffer_get_base(buffer) + ggml_backend_buffer_get_size(buffer));

    tensor->buffer = buffer;
    tensor->data = addr;
    return ggml_backend_buffer_init_tensor(buffer, tensor);
}

static struct ggml_tensor * graph_copy_dup_tensor(struct ggml_hash_set hash_set, struct ggml_tensor ** node_copies,
    struct ggml_context * ctx_allocated, struct ggml_context * ctx_unallocated, struct ggml_tensor * src) {

    GGML_ASSERT(src != NULL);
    GGML_ASSERT(src->data && "graph must be allocated");

    size_t id = ggml_hash_insert(&hash_set, src);
    if (id == GGML_HASHSET_ALREADY_EXISTS) {
        return node_copies[ggml_hash_find(&hash_set, src)];
    }

    struct ggml_tensor * dst = ggml_dup_tensor_layout(src->data && !src->view_src ? ctx_allocated : ctx_unallocated, src);
    if (src->view_src != NULL) {
        dst->view_src = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, src->view_src);
        dst->view_offs = src->view_offs;
    }
    dst->op = src->op;
    dst->flags = src->flags;
    memcpy(dst->op_params, src->op_params, sizeof(dst->op_params));
    ggml_set_name(dst, src->name);

    // copy src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        dst->src[i] = graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, s);
    }

    node_copies[id] = dst;
    return dst;
}

static void graph_copy_init_tensor(struct ggml_hash_set * hash_set, struct ggml_tensor ** node_copies, bool * node_init, struct ggml_tensor * src) {
    size_t id = ggml_hash_find(hash_set, src);
    if (node_init[id]) {
        return;
    }
    node_init[id] = true;

    struct ggml_tensor * dst = node_copies[id];
    if (dst->view_src != NULL) {
        graph_copy_init_tensor(hash_set, node_copies, node_init, src->view_src);
        enum ggml_status status = ggml_backend_view_init(dst);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    }
    else {
        ggml_backend_tensor_copy(src, dst);
    }

    // init src
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        struct ggml_tensor * s = src->src[i];
        if (s == NULL) {
            continue;
        }
        graph_copy_init_tensor(hash_set, node_copies, node_init, s);
    }
}

struct ggml_backend_graph_copy ggml_backend_graph_copy(ggml_backend_t backend, struct ggml_cgraph * graph) {
    GGML_ASSERT(graph);
    struct ggml_hash_set hash_set = ggml_hash_set_new(graph->visited_hash_set.size);
    struct ggml_tensor ** node_copies = (ggml_tensor **) calloc(hash_set.size, sizeof(node_copies[0])); // NOLINT
    bool * node_init = (bool *) calloc(hash_set.size, sizeof(node_init[0]));

    struct ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead()*hash_set.size + ggml_graph_overhead_custom(graph->size, false),
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true
    };

    struct ggml_context * ctx_allocated = ggml_init(params);
    struct ggml_context * ctx_unallocated = ggml_init(params);

    if (ctx_allocated == NULL || ctx_unallocated == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate context for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    // dup nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_dup_tensor(hash_set, node_copies, ctx_allocated, ctx_unallocated, node);
    }

    // allocate nodes
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx_allocated, backend);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer for graph copy\n", __func__);
        ggml_hash_set_free(&hash_set);
        free(node_copies);
        free(node_init);
        ggml_free(ctx_allocated);
        ggml_free(ctx_unallocated);
        return {
            /* .buffer           = */ NULL,
            /* .ctx_allocated    = */ NULL,
            /* .ctx_unallocated  = */ NULL,
            /* .graph            = */ NULL,
        };
    }

    //printf("copy buffer size: %zu MB\n", ggml_backend_buffer_get_size(buffer) / 1024 / 1024);

    // copy data and init views
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        graph_copy_init_tensor(&hash_set, node_copies, node_init, node);
    }

    // build graph copy
    struct ggml_cgraph * graph_copy = ggml_new_graph_custom(ctx_allocated, graph->size, false);
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct ggml_tensor * node_copy = node_copies[ggml_hash_find(&hash_set, node)];
        graph_copy->nodes[i] = node_copy;
    }
    graph_copy->n_nodes = graph->n_nodes;

    ggml_hash_set_free(&hash_set);
    free(node_copies);
    free(node_init);

    return {
        /* .buffer           = */ buffer,
        /* .ctx_allocated    = */ ctx_allocated,
        /* .ctx_unallocated  = */ ctx_unallocated,
        /* .graph            = */ graph_copy,
    };
}

void ggml_backend_graph_copy_free(struct ggml_backend_graph_copy copy) {
    ggml_backend_buffer_free(copy.buffer);
    ggml_free(copy.ctx_allocated);
    ggml_free(copy.ctx_unallocated);
}

bool ggml_backend_compare_graph_backend(ggml_backend_t backend1, ggml_backend_t backend2, struct ggml_cgraph * graph, ggml_backend_eval_callback callback, void * user_data, struct ggml_tensor const * const * test_nodes, size_t num_test_nodes) {
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(backend2, graph);
    if (copy.buffer == NULL) {
        return false;
    }

    struct ggml_cgraph * g1 = graph;
    struct ggml_cgraph * g2 = copy.graph;

    assert(g1->n_nodes == g2->n_nodes);

    {
        const ggml_eval_cb_scope cb_guard(ggml_eval_cb_depth_ref());
        if (num_test_nodes != 0) {
            GGML_ASSERT(test_nodes);
            // Compute the whole graph and only test the output for specific tensors
            ggml_backend_graph_compute(backend1, g1);
            ggml_backend_graph_compute(backend2, g2);

            bool verified = false;
            for (int i = 0; i < g1->n_nodes; i++) {
                for (size_t j = 0; j < num_test_nodes; ++j) {
                    if (g1->nodes[i] == test_nodes[j]) {
                        callback(i, g1->nodes[i], g2->nodes[i], user_data);
                        verified = true;
                    }
                }
            }
            GGML_ASSERT(verified);
        } else {
            for (int i = 0; i < g1->n_nodes; i++) {
                struct ggml_tensor * t1 = g1->nodes[i];
                struct ggml_tensor * t2 = g2->nodes[i];

                assert(t1->op == t2->op && ggml_are_same_layout(t1, t2));

                struct ggml_cgraph g1v = ggml_graph_view(g1, i, i + 1);
                struct ggml_cgraph g2v = ggml_graph_view(g2, i, i + 1);

                ggml_backend_graph_compute(backend1, &g1v);
                ggml_backend_graph_compute(backend2, &g2v);

                if (ggml_is_view_op(t1->op)) {
                    continue;
                }

                // compare results, calculate rms etc
                if (!callback(i, t1, t2, user_data)) {
                    break;
                }
            }
        }
    }
    ggml_backend_graph_copy_free(copy);

    return true;
}

// CPU backend - buffer

static void * ggml_backend_cpu_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    uintptr_t data = (uintptr_t)buffer->context;

    // align the buffer
    if (data % TENSOR_ALIGNMENT != 0) {
        data = GGML_PAD(data, TENSOR_ALIGNMENT);
    }

    return (void *)data;
}

static void ggml_backend_cpu_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(buffer);
    ggml_aligned_free(buffer->context, buffer->size);
}

static void ggml_backend_cpu_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memset((char *)tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy((char *)tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_ASSERT(tensor);
    memcpy(data, (const char *)tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cpu_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    GGML_ASSERT(src);
    if (ggml_backend_buffer_is_host(src->buffer)) {
        memcpy(dst->data, src->data, ggml_nbytes(src));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cpu_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_ASSERT(buffer);
    memset(buffer->context, value, buffer->size);
}

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_i = {
    /* .free_buffer     = */ ggml_backend_cpu_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

static const struct ggml_backend_buffer_i ggml_backend_cpu_buffer_from_ptr_i = {
    /* .free_buffer     = */ NULL, // ptr is not owned by the buffer, so it does not need to be freed
    /* .get_base        = */ ggml_backend_cpu_buffer_get_base,
    /* .init_tensor     = */ NULL, // no initialization required
    /* .memset_tensor   = */ ggml_backend_cpu_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cpu_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cpu_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_cpu_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cpu_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// CPU backend buffer type

// this buffer type is defined here to make it available to all backends

static const char * ggml_backend_cpu_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cpu_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = ggml_aligned_malloc(size);

    if (data == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate buffer of size %zu\n", __func__, size);
        return NULL;
    }

    return ggml_backend_buffer_init(buft, ggml_backend_cpu_buffer_i, data, size);
}

static size_t ggml_backend_cpu_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return TENSOR_ALIGNMENT;

    GGML_UNUSED(buft);
}

static bool ggml_backend_cpu_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

ggml_backend_buffer_type_t ggml_backend_cpu_buffer_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

static const char * ggml_backend_cpu_buffer_from_ptr_type_get_name(ggml_backend_buffer_type_t buft) {
    return "CPU_Mapped";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t ggml_backend_cpu_buffer_from_ptr_type(void) {
    static struct ggml_backend_buffer_type ggml_backend_cpu_buffer_type = {
        /* .iface   = */ {
            /* .get_name            = */ ggml_backend_cpu_buffer_from_ptr_type_get_name,
            /* .alloc_buffer        = */ ggml_backend_cpu_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type_get_alignment,
            /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size      = */ NULL, // defaults to ggml_nbytes
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type_is_host,
        },
        /* .device  = */ NULL, // FIXME ggml_backend_reg_dev_get(ggml_backend_cpu_reg(), 0),
        /* .context = */ NULL,
    };

    return &ggml_backend_cpu_buffer_type;
}

ggml_backend_buffer_t ggml_backend_cpu_buffer_from_ptr(void * ptr, size_t size) {
    GGML_ASSERT((uintptr_t)ptr % TENSOR_ALIGNMENT == 0 && "buffer pointer must be aligned");
    return ggml_backend_buffer_init(ggml_backend_cpu_buffer_from_ptr_type(), ggml_backend_cpu_buffer_from_ptr_i, ptr, size);
}
