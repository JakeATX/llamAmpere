#include "ggml-backend-meta-shard.h"
#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-nano-q8mv.h"
#include "ggml-alloc.h"
#include "ggml-cpp.h"
#include "ggml-runtime-switch.h"

#include <algorithm>
#if defined(__linux__)
#include <pthread.h>
#endif
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <mutex>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

struct ggml_backend_meta_device;
struct ggml_backend_meta_buffer_type;
struct ggml_backend_meta_buffer;
struct ggml_backend_meta;

// [HYDRA] helper declared in ggml-backend.h
bool ggml_backend_meta_split_state_is_dp(const struct ggml_backend_meta_split_state * ss) {
    if (ss->axis != GGML_BACKEND_SPLIT_AXIS_NONE) {
        return false;
    }
    for (size_t j = 0; j < GGML_BACKEND_META_MAX_DEVICES; j++) {
        if (ss->ne[j] == 2) {
            return true;
        }
    }
    return false;
}

const char * ggml_backend_meta_split_axis_name(enum ggml_backend_meta_split_axis split_axis) {
    switch (split_axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
            return "0";
        case GGML_BACKEND_SPLIT_AXIS_1:
            return "1";
        case GGML_BACKEND_SPLIT_AXIS_2:
            return "2";
        case GGML_BACKEND_SPLIT_AXIS_3:
            return "3";
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            return "MIRRORED";
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL:
            return "PARTIAL";
        case GGML_BACKEND_SPLIT_AXIS_NONE:
            return "NONE";
        case GGML_BACKEND_SPLIT_AXIS_UNKNOWN:
            return "UNKNOWN";
        default:
            GGML_ABORT("fatal error");
    }
}

//
// meta backend device
//

struct ggml_backend_meta_device_context {
    std::vector<ggml_backend_dev_t>     simple_devs;
    ggml_backend_meta_get_split_state_t get_split_state;
    void *                              get_split_state_ud;

    std::string name;
    std::string description;

    ggml_backend_meta_device_context(
            std::vector<ggml_backend_dev_t> simple_devs_in, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) :
            simple_devs(std::move(simple_devs_in)), get_split_state(get_split_state), get_split_state_ud(get_split_state_ud) {
        name        = std::string("Meta(");
        description = std::string("Meta(");
        for (size_t i = 0; i < this->simple_devs.size(); i++) {
            if (i > 0) {
                name        += ",";
                description += ",";
            }
            name        += ggml_backend_dev_name       (this->simple_devs[i]);
            description += ggml_backend_dev_description(this->simple_devs[i]);
        }
        name        += ")";
        description += ")";
    }

    bool operator<(const ggml_backend_meta_device_context & other) const {
        return std::tie(simple_devs, get_split_state, get_split_state_ud)
            < std::tie(other.simple_devs, other.get_split_state, other.get_split_state_ud);
    }
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev);

static const char * ggml_backend_meta_device_get_name(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->name.c_str();
}

static const char * ggml_backend_meta_device_get_description(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->description.c_str();
}

static void ggml_backend_meta_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = 0;
    *total = 0;
    for (ggml_backend_dev_t dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(dev, &tmp_free, &tmp_total);
        *free  += tmp_free;
        *total += tmp_total;
    }
}

// the smallest free and total memory of any simple device: a tensor-split buffer allocates its largest slice on every
// device, so this (not the sum above) is the budget a fit must compare a meta buffer size against
void ggml_backend_meta_device_get_memory_min(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    *free  = SIZE_MAX;
    *total = SIZE_MAX;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        size_t tmp_free, tmp_total;
        ggml_backend_dev_memory(simple_dev, &tmp_free, &tmp_total);
        *free  = std::min(*free,  tmp_free);
        *total = std::min(*total, tmp_total);
    }
    if (meta_dev_ctx->simple_devs.empty()) {
        *free  = 0;
        *total = 0;
    }
}

size_t ggml_backend_meta_device_n_devs(ggml_backend_dev_t dev) {
    if (dev == nullptr || !ggml_backend_dev_is_meta(dev)) {
        return 0;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return meta_dev_ctx->simple_devs.size();
}

ggml_backend_dev_t ggml_backend_meta_device_simple_dev(ggml_backend_dev_t dev, size_t index) {
    if (dev == nullptr || !ggml_backend_dev_is_meta(dev)) {
        return nullptr;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    return index < meta_dev_ctx->simple_devs.size() ? meta_dev_ctx->simple_devs[index] : nullptr;
}

static enum ggml_backend_dev_type ggml_backend_meta_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_META;

    GGML_UNUSED(dev);
}

static void ggml_backend_meta_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    // TODO replace placeholders
    props->name        = ggml_backend_meta_device_get_name(dev);
    props->description = ggml_backend_meta_device_get_description(dev);
    props->type        = ggml_backend_meta_device_get_type(dev);
    props->device_id   = 0;

    ggml_backend_meta_device_get_memory(dev, &props->memory_free, &props->memory_total);

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false, // Not implemented.
        /* .buffer_from_host_ptr  = */ false, // Not implemented.
        /* .events                = */ false, // Not implemented.
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_dev_props tmp_props;
        ggml_backend_dev_get_props(simple_dev, &tmp_props);
        props->caps.async                = props->caps.async                && tmp_props.caps.async;
        props->caps.host_buffer          = props->caps.host_buffer          && tmp_props.caps.host_buffer;
        props->caps.buffer_from_host_ptr = props->caps.buffer_from_host_ptr && tmp_props.caps.buffer_from_host_ptr;
        props->caps.events               = props->caps.events               && tmp_props.caps.events;
        props->caps.mmap_support         = props->caps.mmap_support         && tmp_props.caps.mmap_support;
    }
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev);

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev);

static bool ggml_backend_meta_dev_same_simple_devs(ggml_backend_dev_t a, ggml_backend_dev_t b) {
    if (!ggml_backend_dev_is_meta(a) || !ggml_backend_dev_is_meta(b)) {
        return false;
    }
    if (a == b) {
        return true;
    }
    const ggml_backend_meta_device_context * ctx_a = (const ggml_backend_meta_device_context *) a->context;
    const ggml_backend_meta_device_context * ctx_b = (const ggml_backend_meta_device_context *) b->context;
    return ctx_a->simple_devs == ctx_b->simple_devs;
}

static bool ggml_backend_meta_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_flash_attn_ext_has_bias(op) || op->op == GGML_OP_LSA_PREFETCH) {
        return false;
    }

    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    const size_t n_devs = meta_dev_ctx->simple_devs.size();

    // Check if any op source resides in a custom (non-default) Meta buffer compatible with this device (e.g. per-card
    // strip/page/CLOCK resident KV buffers). If so, unwrap that source to its per-device simple tensor so
    // simple backends' supports_op predicates see the real simple buffer type and tensor extra.
    bool has_custom_meta_src = false;
    for (int k = 0; k < GGML_MAX_SRC; k++) {
        const ggml_tensor * s = op->src[k];
        if (!s) {
            continue;
        }
        const ggml_tensor * root = s;
        while (root->view_src) {
            root = root->view_src;
        }
        if (root->buffer && root->buffer->buft && ggml_backend_buft_is_meta(root->buffer->buft) &&
                ggml_backend_meta_dev_same_simple_devs(ggml_backend_buft_get_device(root->buffer->buft), dev) &&
                ggml_backend_meta_buft_n_bufts(root->buffer->buft) == n_devs) {
            for (size_t i = 0; i < n_devs; i++) {
                if (ggml_backend_meta_buft_simple_buft(root->buffer->buft, i) !=
                        ggml_backend_dev_buffer_type(meta_dev_ctx->simple_devs[i])) {
                    has_custom_meta_src = true;
                    break;
                }
            }
            if (has_custom_meta_src) {
                break;
            }
        }
    }

    if (!has_custom_meta_src) {
        return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
            [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_supports_op(simple_dev, op); });
    }

    for (size_t i = 0; i < n_devs; i++) {
        ggml_backend_dev_t simple_dev = meta_dev_ctx->simple_devs[i];
        ggml_tensor op_i = *op;
        ggml_tensor src_tmp[GGML_MAX_SRC];
        ggml_tensor root_tmp[GGML_MAX_SRC];
        ggml_backend_buffer buf_tmp[GGML_MAX_SRC];
        for (int k = 0; k < GGML_MAX_SRC; k++) {
            const ggml_tensor * s = op->src[k];
            if (!s) {
                continue;
            }
            const ggml_tensor * root = s;
            while (root->view_src) {
                root = root->view_src;
            }
            if (!root->buffer || !root->buffer->buft || !ggml_backend_buft_is_meta(root->buffer->buft) ||
                    !ggml_backend_meta_dev_same_simple_devs(ggml_backend_buft_get_device(root->buffer->buft), dev) ||
                    ggml_backend_meta_buft_n_bufts(root->buffer->buft) != n_devs) {
                continue;
            }
            ggml_backend_buffer_type_t sbuft = ggml_backend_meta_buft_simple_buft(root->buffer->buft, i);
            if (sbuft == ggml_backend_dev_buffer_type(simple_dev)) {
                continue;
            }
            ggml_tensor * st = ggml_backend_buffer_is_meta(root->buffer)
                ? ggml_backend_meta_buffer_get_simple_tensor(s, i, /*mirrored_only =*/ false)
                : nullptr;
            ggml_tensor * st_root = (!st && ggml_backend_buffer_is_meta(root->buffer))
                ? ggml_backend_meta_buffer_get_simple_tensor(root, i, /*mirrored_only =*/ false)
                : nullptr;
            if (st) {
                op_i.src[k] = st;
            } else if (st_root) {
                src_tmp[k]          = *s;
                src_tmp[k].view_src = st_root;
                src_tmp[k].buffer   = st_root->buffer;
                op_i.src[k]         = &src_tmp[k];
            } else {
                // no_alloc placeholder or uninitialized Meta buffer: synthesize a simple-buft wrapper so supports_op sees sbuft
                buf_tmp[k]      = *root->buffer;
                buf_tmp[k].buft = sbuft;
                if (s == root) {
                    src_tmp[k]        = *s;
                    src_tmp[k].buffer = &buf_tmp[k];
                    op_i.src[k]       = &src_tmp[k];
                } else {
                    root_tmp[k]         = *root;
                    root_tmp[k].buffer  = &buf_tmp[k];
                    src_tmp[k]          = *s;
                    src_tmp[k].view_src = &root_tmp[k];
                    src_tmp[k].buffer   = &buf_tmp[k];
                    op_i.src[k]         = &src_tmp[k];
                }
            }
        }
        if (!ggml_backend_dev_supports_op(simple_dev, &op_i)) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_meta_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    if (!ggml_backend_buft_is_meta(buft)) {
        return false;
    }
    ggml_backend_dev_t dev_buft = ggml_backend_buft_get_device(buft);
    if (!ggml_backend_meta_dev_same_simple_devs(dev, dev_buft)) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    const size_t n_devs = meta_dev_ctx->simple_devs.size();
    if (ggml_backend_meta_buft_n_bufts(buft) != n_devs) {
        return false;
    }
    for (size_t i = 0; i < n_devs; i++) {
        if (!ggml_backend_dev_supports_buft(meta_dev_ctx->simple_devs[i], ggml_backend_meta_buft_simple_buft(buft, i))) {
            return false;
        }
    }
    return true;
}

static bool ggml_backend_meta_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    // [EP2] Offload host-weight MUL_MAT_ID to the meta backend when LLAMA_DSV41_EP2=1 so uncached large-batch
    // prefill runs expert-parallel on both GPUs via sched_copy_experts instead of falling back to CPU.
    // Guarded to 2-device MIRRORED weights whose CUDA kernel honors skipped id < 0 routes; all other workloads keep
    // exact prior scheduling behavior.
    static const bool ep2_on = [] { const char * e = getenv("LLAMA_DSV41_EP2"); return e && atoi(e) != 0; }();
    if (!ep2_on || op == nullptr || op->op != GGML_OP_MUL_MAT_ID || op->src[0] == nullptr) {
        return false;
    }
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * base = src0->view_src ? src0->view_src : src0;
    if (!ggml_backend_meta_ep2_type_supported(src0->type) ||
            base->buffer == nullptr || !ggml_backend_buffer_is_host(base->buffer) ||
            std::strncmp(base->name, "blk.", 4) != 0) {
        return false;
    }
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    if (meta_dev_ctx->simple_devs.size() != 2 || meta_dev_ctx->get_split_state == nullptr ||
            meta_dev_ctx->get_split_state(base, meta_dev_ctx->get_split_state_ud).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
        return false;
    }
    return std::all_of(meta_dev_ctx->simple_devs.begin(), meta_dev_ctx->simple_devs.end(),
            [op](ggml_backend_dev_t simple_dev) { return ggml_backend_dev_offload_op(simple_dev, op); });
}

static const ggml_backend_device_i ggml_backend_meta_device_iface = {
    /* .get_name             = */ ggml_backend_meta_device_get_name,
    /* .get_description      = */ ggml_backend_meta_device_get_description,
    /* .get_memory           = */ ggml_backend_meta_device_get_memory,
    /* .get_type             = */ ggml_backend_meta_device_get_type,
    /* .get_props            = */ ggml_backend_meta_device_get_props,
    /* .init_backend         = */ ggml_backend_meta_device_init_backend,
    /* .get_buffer_type      = */ ggml_backend_meta_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_meta_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ nullptr,
    /* .supports_op          = */ ggml_backend_meta_device_supports_op,
    /* .supports_buft        = */ ggml_backend_meta_device_supports_buft,
    /* .offload_op           = */ ggml_backend_meta_device_offload_op,
    /* .event_new            = */ nullptr,
    /* .event_free           = */ nullptr,
    /* .event_synchronize    = */ nullptr,
};

static bool ggml_backend_dev_is_meta(ggml_backend_dev_t dev) {
    return dev != nullptr && dev->iface.get_name == ggml_backend_meta_device_iface.get_name;
}

size_t ggml_backend_meta_dev_n_devs(ggml_backend_dev_t meta_dev) {
    return ggml_backend_meta_device_n_devs(meta_dev);
}

ggml_backend_dev_t ggml_backend_meta_dev_simple_dev(ggml_backend_dev_t meta_dev, size_t index) {
    return ggml_backend_meta_device_simple_dev(meta_dev, index);
}

ggml_backend_dev_t ggml_backend_meta_device(
        ggml_backend_dev_t * devs, size_t n_devs, ggml_backend_meta_get_split_state_t get_split_state, void * get_split_state_ud) {
    GGML_ASSERT(n_devs <= GGML_BACKEND_META_MAX_DEVICES);
    // TODO: this is not thread-safe - needs to be fixed
    static std::vector<std::unique_ptr<ggml_backend_meta_device_context>>         ctxs;
    static std::map<ggml_backend_meta_device_context, struct ggml_backend_device> meta_devs;

    std::vector<ggml_backend_dev_t> simple_devs;
    simple_devs.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_devs.push_back(devs[i]);
    }
    ggml_backend_meta_device_context ctx(simple_devs, get_split_state, get_split_state_ud);

    {
        auto it = meta_devs.find(ctx);
        if (it != meta_devs.end()) {
            return &it->second;
        }
    }
    ctxs.push_back(std::make_unique<ggml_backend_meta_device_context>(ctx));

    struct ggml_backend_device meta_dev = {
        /*iface  =*/ ggml_backend_meta_device_iface,
        /*reg    =*/ nullptr,
        /*ctx    =*/ ctxs.back().get(),
    };

    auto result = meta_devs.emplace(*ctxs.back(), meta_dev);
    return &result.first->second;
}

//
// meta backend buffer type
//

struct ggml_backend_meta_buffer_type_context {
    std::vector<ggml_backend_buffer_type_t> simple_bufts;

    std::string name;

    ggml_backend_meta_buffer_type_context(std::vector<ggml_backend_buffer_type_t> simple_bufts_in) : simple_bufts(std::move(simple_bufts_in)) {
        name = "Meta(";
        for (size_t i = 0; i < this->simple_bufts.size(); i++) {
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_buft_name(this->simple_bufts[i]);
        }
        name += ")";
    }

    bool operator<(const ggml_backend_meta_buffer_type_context & other) const {
        return simple_bufts < other.simple_bufts;
    }
};

size_t ggml_backend_meta_buft_n_bufts(ggml_backend_buffer_type_t meta_buft) {
    if (meta_buft == nullptr || !ggml_backend_buft_is_meta(meta_buft)) {
        return 0;
    }
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return meta_buft_ctx->simple_bufts.size();
}

static const char * ggml_backend_meta_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_backend_buft_is_meta(buft));
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) buft->context;
    return meta_buft_ctx->name.c_str();
}

ggml_backend_buffer_type_t ggml_backend_meta_buft_simple_buft(ggml_backend_buffer_type_t meta_buft, size_t index) {
    if (meta_buft == nullptr || !ggml_backend_buft_is_meta(meta_buft)) {
        return nullptr;
    }
    const ggml_backend_meta_buffer_type_context * meta_buft_ctx = (const ggml_backend_meta_buffer_type_context *) meta_buft->context;
    return index < meta_buft_ctx->simple_bufts.size() ? meta_buft_ctx->simple_bufts[index] : nullptr;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size);

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors);

static size_t ggml_backend_meta_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alignment = 1;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alignment = ggml_backend_buft_get_alignment(ggml_backend_meta_buft_simple_buft(buft, i));
        max_alignment = std::max(max_alignment, alignment);
        GGML_ASSERT(max_alignment % alignment == 0);
    }
    return max_alignment;
}

static size_t ggml_backend_meta_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_size = SIZE_MAX;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        max_size = std::min(max_size, ggml_backend_buft_get_max_size(ggml_backend_meta_buft_simple_buft(buft, i)));
    }
    return max_size;
}

static size_t ggml_backend_meta_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);
    size_t max_alloc_size = 0;
    for (size_t i = 0; i < n_simple_bufts; i++) {
        const size_t alloc_size = ggml_backend_buft_get_alloc_size(ggml_backend_meta_buft_simple_buft(buft, i), tensor);
        max_alloc_size = std::max(max_alloc_size, alloc_size);
    }
    return max_alloc_size;
}

// Size of what alloc_buffer_n would allocate on its LARGEST device: each device gets its own slice of every split tensor
// (the default per-tensor get_alloc_size counts every tensor whole on every device, so a no-alloc dry run such as the
// fit saw the whole model on each card). Mirrored / unsplit tensors count whole on every device. GGML_META_ALLOC_SIZE_N=0
// restores the old whole-tensor estimate.
static size_t ggml_backend_meta_buffer_type_get_alloc_size_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    static const bool on = [] { const char * e = getenv("GGML_META_ALLOC_SIZE_N"); return !(e && e[0] == '0'); }();
    const size_t n_bufs = ggml_backend_meta_buft_n_bufts(buft);
    if (!on || n_tensors <= 0) {
        size_t total = 0;
        for (int i = 0; i < n_tensors; i++) {
            total += GGML_PAD(ggml_backend_meta_buffer_type_get_alloc_size(buft, tensors[i]), ggml_backend_meta_buffer_type_get_alignment(buft));
        }
        return total;
    }
    const ggml_backend_dev_t dev = buft->device;
    const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
    const ggml_init_params params = {
        /*.mem_size   =*/ (size_t) n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    size_t max_size = 0;
    for (size_t j = 0; j < n_bufs; j++) {
        ggml_context * ctx = ggml_init(params);
        GGML_ASSERT(ctx);
        std::vector<ggml_tensor *> slices;
        slices.reserve(n_tensors);
        for (int i = 0; i < n_tensors; i++) {
            const ggml_tensor * t = tensors[i];
            int64_t ne[GGML_MAX_DIMS];
            for (int k = 0; k < GGML_MAX_DIMS; k++) {
                ne[k] = t->ne[k];
            }
            if (t->view_src == nullptr && ggml_nelements(t) != 0) {
                const ggml_backend_meta_split_state ss = dev_ctx->get_split_state(t, dev_ctx->get_split_state_ud);
                if (ss.axis >= 0 && ss.axis < GGML_MAX_DIMS) {
                    int64_t n = 0;
                    for (size_t s = 0; s < ss.n_segments; s++) {
                        n += ss.ne[s*n_bufs + j] * ss.nr[s];
                    }
                    ne[ss.axis] = n;
                } else if (ss.axis == GGML_BACKEND_SPLIT_AXIS_NONE && ss.ne[j] == 0) {
                    for (int k = 0; k < GGML_MAX_DIMS; k++) {
                        ne[k] = 0;
                    }
                }
            }
            ggml_tensor * tj = ggml_new_tensor(ctx, t->type, GGML_MAX_DIMS, ne);
            tj->op = t->op;
            memcpy(tj->op_params, t->op_params, sizeof(t->op_params));
            ggml_set_name(tj, t->name);
            if (t->view_src == nullptr && ggml_nelements(tj) != 0) {
                slices.push_back(tj);
            }
        }
        const size_t size_j = slices.empty() ? 0 :
            ggml_backend_buft_get_alloc_size_n(ggml_backend_meta_buft_simple_buft(buft, j), slices.data(), (int) slices.size());
        max_size = std::max(max_size, size_j);
        ggml_free(ctx);
    }
    return max_size;
}

static bool ggml_backend_meta_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    // A meta buffer spans multiple simple buffers and never exposes a directly dereferenceable
    // host tensor->data pointer (get_base returns a synthetic meta address). Returning true would
    // cause ggml_backend_tensor_copy() and host-view checks to dereference or misclassify meta tensors.
    GGML_UNUSED(buft);
    return false;
}

static const struct ggml_backend_buffer_type_i ggml_backend_meta_buffer_type_iface = {
    /* .get_name            = */ ggml_backend_meta_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_meta_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_meta_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_meta_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_meta_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_meta_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_meta_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_meta_buffer_type_is_host,
};

bool ggml_backend_buft_is_meta(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_meta_buffer_type_iface.get_name;
}

ggml_backend_buffer_type_t ggml_backend_meta_buffer_type_from_simple(
        ggml_backend_dev_t meta_dev, const ggml_backend_buffer_type_t * simple_bufts, size_t n_bufts) {
    if (!ggml_backend_dev_is_meta(meta_dev) || simple_bufts == nullptr) {
        return nullptr;
    }
    const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
    if (n_devs == 0 || n_bufts != n_devs) {
        return nullptr;
    }
    std::vector<ggml_backend_buffer_type_t> bufts_vec;
    bufts_vec.reserve(n_bufts);
    for (size_t i = 0; i < n_bufts; i++) {
        ggml_backend_buffer_type_t sbuft = simple_bufts[i];
        ggml_backend_dev_t         sdev  = ggml_backend_meta_dev_simple_dev(meta_dev, i);
        if (sbuft == nullptr) {
            return nullptr;
        }
        const char * sname = ggml_backend_buft_name(sbuft);
        if (sname != nullptr && (strncmp(sname, "CUDA_KV_Stream", 14) == 0 || strstr(sname, "_Phase_Arena") != nullptr)) {
            // Runtime-owned ephemeral buffer types cannot be safely interned with process lifetime.
            return nullptr;
        }
        ggml_backend_dev_t buft_dev = ggml_backend_buft_get_device(sbuft);
        const bool dev_ok = (buft_dev == sdev) || (buft_dev == nullptr && sbuft == ggml_backend_dev_buffer_type(sdev));
        if (!dev_ok || !ggml_backend_dev_supports_buft(sdev, sbuft)) {
            return nullptr;
        }
        bufts_vec.push_back(sbuft);
    }

    struct meta_buft_entry {
        ggml_backend_meta_buffer_type_context ctx;
        struct ggml_backend_buffer_type       buft;

        meta_buft_entry(ggml_backend_dev_t dev, std::vector<ggml_backend_buffer_type_t> sb) :
            ctx(std::move(sb)),
            buft{
                /*iface  =*/ ggml_backend_meta_buffer_type_iface,
                /*device =*/ dev,
                /*ctx    =*/ &ctx,
            } {}
    };

    using key_t = std::pair<ggml_backend_dev_t, std::vector<ggml_backend_buffer_type_t>>;
    static std::mutex mutex;
    static std::map<key_t, std::unique_ptr<meta_buft_entry>> meta_bufts;

    std::lock_guard<std::mutex> lock(mutex);
    key_t key(meta_dev, bufts_vec);
    auto it = meta_bufts.find(key);
    if (it != meta_bufts.end()) {
        return &it->second->buft;
    }

    auto entry = std::make_unique<meta_buft_entry>(meta_dev, std::move(bufts_vec));
    ggml_backend_buffer_type_t ret = &entry->buft;
    meta_bufts.emplace(std::move(key), std::move(entry));
    return ret;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const size_t n_devs = ggml_backend_meta_dev_n_devs(dev);
    std::vector<ggml_backend_buffer_type_t> simple_bufts;
    simple_bufts.reserve(n_devs);
    for (size_t i = 0; i < n_devs; i++) {
        simple_bufts.push_back(ggml_backend_dev_buffer_type(ggml_backend_meta_dev_simple_dev(dev, i)));
    }
    ggml_backend_buffer_type_t meta_buft = ggml_backend_meta_buffer_type_from_simple(dev, simple_bufts.data(), n_devs);
    GGML_ASSERT(meta_buft != nullptr);
    return meta_buft;
}

static ggml_backend_buffer_type_t ggml_backend_meta_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_ASSERT(ggml_backend_dev_is_meta(dev));
    const ggml_backend_meta_device_context * meta_dev_ctx = (const ggml_backend_meta_device_context *) dev->context;

    ggml_backend_buffer_type_t host_buft = nullptr;
    for (ggml_backend_dev_t simple_dev : meta_dev_ctx->simple_devs) {
        ggml_backend_buffer_type_t simple_host_buft = ggml_backend_dev_host_buffer_type(simple_dev);
        if (simple_host_buft == nullptr) {
            return nullptr;
        }
        if (host_buft == nullptr) {
            host_buft = simple_host_buft;
        } else if (host_buft != simple_host_buft) {
            // if different simple devices have different host buffer types,
            // we cannot provide a single host buffer type for the meta device
            return nullptr;
        }
    }
    return host_buft;
}

//
// meta backend buffer
//

// Container to hold the tensor slices per simple ggml backend buffer.
struct ggml_backend_meta_simple_tensor_container {
    std::vector<ggml_context_ptr> ctxs;
    // INKTSPLIT R18, compute containers only (growable): full contexts swapped out by ggml_backend_meta_stc_ctx_with_room.
    // On a reset they are ggml_reset and kept in spare for reuse (never freed before the buffer), so a slice pointer
    // held past a reset reads stale memory exactly as with the stock contexts, not freed memory.
    bool growable = false;
    std::vector<ggml_context_ptr> spill;
    std::vector<ggml_context_ptr> spare;
    std::map<const ggml_tensor *, std::vector<ggml_tensor *>> simple_tensors;

    ggml_backend_meta_simple_tensor_container(const ggml_init_params & params, const int n_simple) {
        ctxs.reserve(n_simple);
        for (int i = 0; i < n_simple; i++) {
            ctxs.emplace_back(ggml_init(params));
        }
    }
    ggml_backend_meta_simple_tensor_container() {}
};

// [TSP35-PLANCACHE] bumped whenever a compute container is reset: the per-card simple tensors a cached subgraph plan
// points at may then be gone, so the plan cache (GGML_META_PLAN_CACHE) drops every cached plan when it sees a new value
static std::atomic<uint64_t> g_ggml_meta_stc_reset_gen{0};

// Bumped whenever a meta buffer is freed so cached whole-window CUDA graphs cannot retain
// stale device pointers into freed sub-buffers (benign stc_compute rotations do not free device memory).
static std::atomic<uint64_t> g_ggml_meta_buf_free_gen{0};

struct ggml_backend_meta_buffer_context {
    // FIXME
    // Most tensors can simply be stored statically in their own buffer.
    // Externally created views however also need a mapping to simple tensors but they use the buffer of the view source.
    // If external views are simply using that buffer they will slowly deplete its memory.
    // Current solution: rotating set of 2 "compute" containers to hold external views, works correctly for llama.cpp.
    // Long-term: tie the lifetime of external views to the meta backend executing the graph instead,
    //     currently not possible due to graph-external operations in the backend scheduler.
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute[2];
    int stc_compute_index      = 0;
    int stc_compute_index_next = 0;
    // a container is reset on its next allocation, not when another graph starts computing:
    // two contexts (MTP target + draft) share this buffer and reuse graphs across each other's computes
    bool stc_compute_dirty[2] = {true, true};
    std::vector<ggml_backend_buffer_ptr> bufs;

    // FIXME
    // The size of the split state cache is unbounded and can theoretically grow infinitely large.
    // However, it is also expensive to build and clearing it on every rebuild in ggml_backend_meta_graph_compute is too expensive.
    static constexpr size_t nbtc = GGML_TENSOR_SIZE - sizeof(ggml_tensor::padding);
    std::map<std::pair<const ggml_tensor *, bool>, std::pair<ggml_backend_meta_split_state, char[nbtc]>> split_state_cache;

    int debug;

    ggml_backend_meta_buffer_context(
            ggml_backend_meta_simple_tensor_container & stc_static,
            ggml_backend_meta_simple_tensor_container & stc_compute_0,
            ggml_backend_meta_simple_tensor_container & stc_compute_1,
            const std::vector<ggml_backend_buffer_t> & bufs)
            : stc_static(std::move(stc_static)), stc_compute{std::move(stc_compute_0), std::move(stc_compute_1)} {
        this->bufs.reserve(bufs.size());
        for (ggml_backend_buffer_t buf : bufs) {
            this->bufs.emplace_back(buf);
        }
        const char * GGML_META_DEBUG = getenv("GGML_META_DEBUG");
        debug = GGML_META_DEBUG ? atoi(GGML_META_DEBUG) : 0;
    }

    ggml_backend_meta_simple_tensor_container & get_simple_tensor_container(const ggml_tensor * tensor) {
        if (stc_static.simple_tensors.find(tensor) != stc_static.simple_tensors.end()) {
            return stc_static;
        }
        if (stc_compute[stc_compute_index].simple_tensors.find(tensor) != stc_compute[stc_compute_index].simple_tensors.end()) {
            return stc_compute[stc_compute_index];
        }
        // a reused graph can belong to the other container while a second context holds the current index
        if (stc_compute[stc_compute_index ^ 1].simple_tensors.find(tensor) != stc_compute[stc_compute_index ^ 1].simple_tensors.end()) {
            return stc_compute[stc_compute_index ^ 1];
        }
        return stc_compute[stc_compute_index];
    }
};

static void ggml_backend_meta_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    g_ggml_meta_buf_free_gen.fetch_add(1, std::memory_order_acq_rel);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    delete buf_ctx;
}

static size_t ggml_backend_meta_buffer_n_bufs(ggml_backend_buffer_t meta_buf) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    return buf_ctx->bufs.size();
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_simple_buffer(ggml_backend_buffer_t meta_buf, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(meta_buf));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) meta_buf->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());
    return buf_ctx->bufs[index].get();
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor);

static struct ggml_tensor * ggml_backend_meta_buffer_simple_tensor(const struct ggml_tensor * tensor, size_t index) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    GGML_ASSERT(index < buf_ctx->bufs.size());

    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->get_simple_tensor_container(tensor);
    auto it = stc.simple_tensors.find(tensor);
    if (it == stc.simple_tensors.end()) {
        // a reused graph (MTP target + draft) can outlive the container rotation and lose its registration:
        // re-register the still-live tensor on demand instead of returning null
        ggml_backend_meta_simple_tensor_container & cur = buf_ctx->stc_compute[buf_ctx->stc_compute_index];
        ggml_backend_meta_buffer_init_tensor_impl(cur, const_cast<ggml_tensor *>(tensor));
        it = cur.simple_tensors.find(tensor);
        GGML_ASSERT(it != cur.simple_tensors.end());
    }
    return it->second[index];
}

// bytes spanned by all dims except skip_dim
static size_t ggml_backend_meta_inner_extent(const struct ggml_tensor * tensor, int skip_dim) {
    size_t extent = 0;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (i != skip_dim && tensor->ne[i] > 1) {
            extent += (size_t) (tensor->ne[i] - 1) * tensor->nb[i];
        }
    }
    return extent;
}

// the view dim that holds the split axis of src, or -1
// all other dims of src and view must stay inside one slab of that axis
static int ggml_backend_meta_view_slab_dim(const struct ggml_tensor * view, const struct ggml_tensor * src, int axis) {
    const size_t slab = src->nb[axis];
    if (ggml_backend_meta_inner_extent(src, axis) >= slab) {
        return -1;
    }
    for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
        if (view->ne[dim] == src->ne[axis] && view->nb[dim] == slab) {
            return ggml_backend_meta_inner_extent(view, dim) < slab ? dim : -1;
        }
    }
    return -1;
}

struct ggml_backend_meta_repeat_info {
    struct seg {
        int64_t  len;
        uint32_t nr;
    };
    seg     segs[16] = {};
    size_t  n_segs   = 0;
    int64_t total    = 0;
    bool    ok       = false;
};

static ggml_backend_meta_repeat_info ggml_backend_meta_resolve_split_repeat_info(
        const ggml_tensor * t, std::map<const ggml_tensor *, ggml_backend_meta_repeat_info> & memo);

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync);

// tensors whose split state is being computed on this thread, outermost first (recursion depth = size)
static thread_local std::vector<const ggml_tensor *> g_ss_chain;
// deepest split-state recursion seen in this process (reported in the deep-fill log)
static std::atomic<size_t> g_ss_max_depth{0};

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(
        ggml_backend_meta_simple_tensor_container & stc, const struct ggml_tensor * tensor, bool assume_sync) {
    // FIXME Currently this function preserves/erases the information in n_segments and nr in an inconsistent way.
    // Since the operations in question are developed specifically for llama.cpp this currently does not manifest as a bug there.
    // However, in a broader ggml context with arbitrary ggml graphs this can lead to unexpected results.
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;

    auto split_states_equal = [&](const ggml_backend_meta_split_state & a, const ggml_backend_meta_split_state & b) -> bool {
        if (a.axis != b.axis) {
            return false;
        }
        if (a.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_bufs; j++) {
                if ((a.ne[j] == 0) != (b.ne[j] == 0)) {
                    return false;
                }
            }
            return true;
        }
        for (size_t j = 0; j < n_bufs; j++) {
            int64_t sum_a = 0;
            for (size_t s = 0; s < a.n_segments; s++) {
                sum_a += a.ne[s*n_bufs + j] * a.nr[s];
            }
            int64_t sum_b = 0;
            for (size_t s = 0; s < b.n_segments; s++) {
                sum_b += b.ne[s*n_bufs + j] * b.nr[s];
            }
            if (sum_a != sum_b) {
                return false;
            }
        }
        return true;
    };

    auto handle_generic = [&](const std::vector<ggml_backend_meta_split_state> & src_ss, bool scalar_only) -> ggml_backend_meta_split_state {
        ggml_backend_meta_split_state ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            // The first valid source sets the split state from the UNKNOWN default:
            if (ret.axis == GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                ret = src_ss[i];
                continue;
            }
            // If after the first source there is an inconsistency, restore the UNKNOWN default and terminate the loop:
            if (!split_states_equal(src_ss[i], ret)) {
                ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
                break;
            }
        }
        if (scalar_only && ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
            ret = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        GGML_ASSERT(ret.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        return ret;
    };

    // Some ops process data on a per-row bases:
    auto handle_per_row = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_0);
        return src_ss[0];
    };

    // Some ops broadcast the src1 data across src0:
    auto handle_bin_bcast = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS &&
                tensor->src[1]->ne[src_ss[0].axis] == 1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        if (src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[0].axis == src_ss[1].axis ||
           (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL)))) {
            return src_ss[0]; // GGML_OP_ADD_ID
        }
        GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_concat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const ggml_backend_meta_split_axis concat_axis = ggml_backend_meta_split_axis(ggml_get_op_params_i32(tensor, 0));
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis >= 0 && src_ss[1].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[1].axis);
            return src_ss[1];
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(concat_axis != src_ss[0].axis);
            return src_ss[0];
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis != concat_axis) {
            return src_ss[0];
        }
        if (src_ss[0].axis == concat_axis && src_ss[1].axis == concat_axis &&
                concat_axis >= 0 && concat_axis < GGML_MAX_DIMS) {
            // Concatenating two head-split projections along their split axis (e.g. NemoChonk GDP
            // q | k | v before ssm_conv1d): each device concatenates its own matching head shards;
            // the post-switch ratio check enforces identical per-device proportions on both inputs.
            return {concat_axis, {0}, {1}, 1};
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_mul_mat = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            ggml_backend_meta_split_state ret = src_ss[0];
            ret.axis = GGML_BACKEND_SPLIT_AXIS_0;
            ret.nr[0] = 1;
            ret.n_segments = 1;
            return ret;
        }
        if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[1].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[1].axis < GGML_MAX_DIMS) {
            return src_ss[1];
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }
        if (src_ss[0].axis == src_ss[1].axis && src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[0].axis < GGML_MAX_DIMS) {
            const int ax = src_ss[0].axis;
            if (tensor->src[0]->ne[ax] == tensor->src[1]->ne[ax]) {
                GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
                return src_ss[0];
            }
            // GQA broadcast on batch axis (e.g. unfused LSA COMP=2 Kb [D,nbs,H_kv] x qp [D,T,H]):
            // each device holds matching head fractions; the ratio loop below checks exact consistency.
            GGML_ASSERT(src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1 &&
                        src_ss[1].n_segments == 1 && src_ss[1].nr[0] == 1);
            GGML_ASSERT(tensor->src[1]->ne[ax] % tensor->src[0]->ne[ax] == 0);
            return {src_ss[1].axis, {0}, {1}, 1};
        }
        // batched matmul with the batches split across devices and a replicated activation
        if (src_ss[0].axis >= GGML_BACKEND_SPLIT_AXIS_2 && src_ss[0].axis < GGML_MAX_DIMS &&
                src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        // mirrored weight with dim-0 split activation: exact all-gather of src1 before full-K matmul
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(src_ss[1].n_segments == 1);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        GGML_ABORT("unsupported mul_mat split states: node=%s src0=%s axis=%d src1=%s axis=%d",
            tensor->name, tensor->src[0]->name, (int) src_ss[0].axis, tensor->src[1]->name, (int) src_ss[1].axis);
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_reshape = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                int64_t base_ne_in = 1;
                for (int dim = 0; dim <= src_ss[0].axis; dim++) {
                    base_ne_in *= tensor->src[0]->ne[dim];
                }
                // When a dim-0 split compute tensor came from a single-segment repeated weight (e.g. NemoChonk
                // ssm_beta [H*R, N] with nr=R reshaped to [H, R, N] or [1, H, T*R, S], for both N > 1 and N == 1),
                // each device holds nr repeats of (ne_local/nr), so unfolding into the exact repeat unit splits on
                // that dim (checked before the outermost-dim shortcut which triggers when N == 1).
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1 &&
                        tensor->src[0]->ne[0] > tensor->ne[0]) {
                    std::map<const ggml_tensor *, ggml_backend_meta_repeat_info> memo;
                    const ggml_backend_meta_repeat_info ri = ggml_backend_meta_resolve_split_repeat_info(tensor->src[0], memo);
                    if (ri.ok && ri.n_segs == 1 && ri.segs[0].nr > 1 && base_ne_in % ri.segs[0].nr == 0) {
                        const int64_t unit = base_ne_in / ri.segs[0].nr;
                        int64_t prod = 1;
                        for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                            prod *= tensor->ne[dim];
                            if (prod == unit) {
                                return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                            }
                            if (prod > unit) {
                                break;
                            }
                        }
                    }
                }
                if (src_ss[0].n_segments == 1) {
                    base_ne_in /= src_ss[0].nr[0];
                    if (src_ss[0].axis == ggml_n_dims(tensor->src[0]) - 1 && src_ss[0].nr[0] == 1) {
                        return {ggml_backend_meta_split_axis(ggml_n_dims(tensor) - 1), {0}, {1}, 1};
                    }
                    if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && tensor->ne[0] == tensor->src[0]->ne[0] &&
                            tensor->ne[1] == 1 && src_ss[0].nr[0] == 1) {
                        bool complete_rows = true;
                        for (size_t j = 0; j < n_bufs; j++) {
                            const int64_t ne = src_ss[0].ne[j];
                            complete_rows = complete_rows && (ne == 0 || ne == tensor->src[0]->ne[0]);
                        }
                        if (complete_rows) {
                            // Move a complete dim-0 split to the following singleton dimension.
                            return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
                        }
                    }
                }
                // Reshape outputs use one segment; split-state propagation merges source segments.
                int64_t base_ne_out = 1;
                for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                    base_ne_out *= tensor->ne[dim];
                    if (base_ne_out % base_ne_in == 0) {
                        return {ggml_backend_meta_split_axis(dim), {0}, {uint32_t(base_ne_out/base_ne_in)}, 1};
                    }
                    if (base_ne_out > base_ne_in) {
                        GGML_ASSERT(src_ss[0].n_segments == 1);
                        GGML_ASSERT(src_ss[0].nr[0]      == 1);
                        return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                    }
                }
                GGML_ABORT("shape mismatch for %s", ggml_op_name(tensor->op));
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_cpy = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            return handle_reshape(src_ss);
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_view = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int axis = src_ss[0].axis;
        {
            // Keep the split axis when strides match; reshape is ambiguous across singleton dimensions.
            bool all_strides_the_same = true;
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 && tensor->src[0]->ne[dim] == 1) {
                    continue;
                }
                if (tensor->nb[dim] != tensor->src[0]->nb[dim]) {
                    all_strides_the_same = false;
                    break;
                }
            }
            if (all_strides_the_same) {
                return src_ss[0];
            }
        }
        // If src[0] has a repeated/segmented split layout (e.g. NemoChonk GDP ssm_conv output
        // [q | k0..k2 | v0..v2] viewed as [width, H, steps, N] for both N > 1 and N == 1), a
        // non-permuted view whose inner stride matches one segment period splits on that inner
        // head dim (before the contiguous-reshape fallback, which collapses N == 1 sub-slices).
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            int outer_dim = -1;
            for (int dim = 1; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    outer_dim = dim;
                    break;
                }
            }
            if (outer_dim > 0) {
                std::map<const ggml_tensor *, ggml_backend_meta_repeat_info> memo;
                const ggml_backend_meta_repeat_info ri = ggml_backend_meta_resolve_split_repeat_info(tensor->src[0], memo);
                if (ri.ok && ri.total > 0 && (ri.n_segs > 1 || ri.segs[0].nr > 1)) {
                    const size_t src_span = (size_t) tensor->src[0]->ne[axis] * tensor->src[0]->nb[axis];
                    const size_t t_span   = (size_t) tensor->ne[outer_dim] * tensor->nb[outer_dim];
                    const size_t offs     = tensor->src[0]->nb[axis+1] > 0 ? (tensor->view_offs % tensor->src[0]->nb[axis+1]) : tensor->view_offs;
                    size_t seg_start = 0;
                    for (size_t s = 0; s < ri.n_segs; s++) {
                        const uint64_t num = (uint64_t) src_span * (uint64_t) ri.segs[s].len;
                        if (num % (uint64_t) ri.total != 0) {
                            break;
                        }
                        const size_t seg_bytes = (size_t) (num / (uint64_t) ri.total);
                        const size_t seg_end   = seg_start + seg_bytes;
                        if (offs >= seg_start && offs <= seg_end && t_span <= seg_end - offs) {
                            const uint32_t nr_s = ri.segs[s].nr;
                            if (nr_s >= 1 && seg_bytes % nr_s == 0) {
                                const size_t period = seg_bytes / nr_s;
                                if (period > 0 && period < tensor->src[0]->nb[axis+1] &&
                                        (offs - seg_start) % period == 0 && t_span % period == 0) {
                                    for (int d = 0; d < outer_dim; d++) {
                                        if (tensor->nb[d+1] == period) {
                                            return {ggml_backend_meta_split_axis(d), {0}, {1}, 1};
                                        }
                                    }
                                }
                            }
                            break;
                        }
                        seg_start = seg_end;
                    }
                }
            }
        }
        if (ggml_is_contiguous(tensor) && ggml_is_contiguous(tensor->src[0])) {
            return handle_reshape(src_ss);
        }
        if (!ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                if (tensor->nb[dim+1] == tensor->src[0]->nb[axis+1]) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            for (int dim = 0; dim < GGML_MAX_DIMS-1; dim++) {
                // Strided slice stepping by whole multiples of src->nb[axis+1] (e.g. every R-th step),
                // with view_offs aligned to a whole step boundary.
                if (tensor->ne[dim] * tensor->nb[dim] == tensor->src[0]->nb[axis+1] &&
                        tensor->src[0]->nb[axis+1] > 0 &&
                        tensor->nb[dim+1] % tensor->src[0]->nb[axis+1] == 0 &&
                        tensor->view_offs % tensor->src[0]->nb[axis+1] == 0) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
            GGML_ABORT("fatal error");
        }
        // permuted view: split the view dim that spans the src split axis, other dims must be inside one element of it or outside the span
        if (ggml_is_permuted(tensor) && !ggml_is_permuted(tensor->src[0]) && axis >= 0 && axis < GGML_MAX_DIMS-1) {
            const size_t nb_axis = tensor->src[0]->nb[axis];
            const size_t nb_next = tensor->src[0]->nb[axis+1];
            for (int dim = 0; dim < GGML_MAX_DIMS; dim++) {
                if (tensor->ne[dim] == 1 || tensor->nb[dim] < nb_axis || tensor->nb[dim]*tensor->ne[dim] != nb_next) {
                    continue;
                }
                bool others_ok = true;
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    if (i == dim || tensor->ne[i] == 1) {
                        continue;
                    }
                    others_ok = others_ok && (tensor->nb[i]*tensor->ne[i] <= tensor->nb[dim] || tensor->nb[i] % nb_next == 0);
                }
                if (others_ok) {
                    return {ggml_backend_meta_split_axis(dim), {0}, {1}, 1};
                }
            }
        }
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
            return src_ss[0];
        }
        // a view that only regroups dims inside one slab of the split axis keeps the split,
        // the per-device strides are only rescaled above nb[axis] (e.g. the KV streams of a permuted q)
        if (axis >= 0 && axis < GGML_MAX_DIMS && tensor->view_offs == tensor->src[0]->view_offs) {
            const int dim = ggml_backend_meta_view_slab_dim(tensor, tensor->src[0], axis);
            if (dim >= 0) {
                ggml_backend_meta_split_state ret = src_ss[0];
                ret.axis = ggml_backend_meta_split_axis(dim);
                return ret;
            }
        }
        GGML_ABORT("view of permuted tensor not implemented");
        //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
    };

    auto handle_permute = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1:
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(tensor->op_params[src_ss[0].axis]), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_transpose = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        switch (src_ss[0].axis) {
            case GGML_BACKEND_SPLIT_AXIS_0:
            case GGML_BACKEND_SPLIT_AXIS_1: {
                GGML_ASSERT(src_ss[0].n_segments == 1 || src_ss[0].nr[0] == 1);
                return {ggml_backend_meta_split_axis(int(src_ss[0].axis) ^ 1), {0}, {src_ss[0].nr[0]}, 1};
            }
            case GGML_BACKEND_SPLIT_AXIS_2:
            case GGML_BACKEND_SPLIT_AXIS_3:
            case GGML_BACKEND_SPLIT_AXIS_MIRRORED:
            case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
                return src_ss[0];
            }
            default: {
                GGML_ABORT("fatal error");
                //return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            }
        }
    };

    auto handle_get_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        return handle_generic(src_ss, /*scalar_only =*/ true);
    };

    auto handle_set_rows = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(split_states_equal(src_ss[0], src_ss[2]));
        return src_ss[0];
    };

    auto handle_rope = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        return src_ss[0];
    };

    auto handle_pad = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis >= 0 && src_ss[0].axis < GGML_MAX_DIMS) {
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 0] == 0);
            GGML_ASSERT(tensor->op_params[2*src_ss[0].axis + 1] == 0);
        }
        return src_ss[0];
    };

    auto handle_flash_attn_ext = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        GGML_ASSERT(tensor->src[3] == nullptr || src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            // SJ-KVaRN (src[5] body, src[6] descriptor): replicated attention needs the whole body on every device
            GGML_ASSERT(!ggml_flash_attn_ext_is_sj_kvarn(tensor) || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(!ggml_flash_attn_ext_get_lsa_vk(tensor) || (src_ss[7].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                    src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED));
            GGML_ASSERT(ggml_flash_attn_ext_get_lsa_block(tensor) == 0 || src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(ggml_flash_attn_ext_get_lse(tensor) == nullptr || src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }

        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_2);
        const bool kv_split = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_2 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_2;
        const bool kv_mirrored = src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        GGML_ASSERT(kv_split || kv_mirrored);
        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
        // SJ-KVaRN: a head-split K/V (LLAMA_TSPLIT_SJKV_HEADS) needs the body split by the same heads (axis 0 of the
        // (group, head) record rows; the share is checked against the other split srcs after this handler)
        GGML_ASSERT(!ggml_flash_attn_ext_is_sj_kvarn(tensor) || src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        GGML_ASSERT(!ggml_flash_attn_ext_is_sj_kvarn(tensor) ||
                src_ss[5].axis == (kv_split ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_MIRRORED));
        // LSA extra FA sources (scoped to LSA/VK/LSE nodes so non-LSA src[7]/src[8] users like INKREL stay untouched):
        if (ggml_flash_attn_ext_get_lsa_vk(tensor)) {
            GGML_ASSERT(src_ss[7].axis == (kv_split ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_MIRRORED));
            GGML_ASSERT(src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            GGML_ASSERT(src_ss[9].axis == (kv_split ? GGML_BACKEND_SPLIT_AXIS_0 : GGML_BACKEND_SPLIT_AXIS_MIRRORED));
        } else {
            GGML_ASSERT(ggml_flash_attn_ext_get_lsa_block(tensor) == 0 || src_ss[8].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            if (ggml_flash_attn_ext_get_lse(tensor) != nullptr) {
                GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_0);
            } else if (ggml_flash_attn_ext_get_kv_rows(tensor) != nullptr) {
                GGML_ASSERT(src_ss[9].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
        }
        return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
    };

    auto handle_lightning_indexer = [&](
            const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < 4; i++) {
            GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    // ops that only run replicated: every source is mirrored and so is the result
    auto handle_mirrored_only = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                GGML_ABORT("%s (%s): src[%zu] %s has split axis %d, this op only runs replicated",
                    tensor->name, ggml_op_name(tensor->op), i, tensor->src[i]->name, (int) src_ss[i].axis);
            }
        }
        return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
    };

    auto handle_ssm_conv = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == src_ss[1].axis) {
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0) {
                return {GGML_BACKEND_SPLIT_AXIS_1, {0}, {1}, 1};
            }
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1) {
                return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
            }
        }
        return handle_generic(src_ss, /*scalar_only =*/ false);
    };

    auto handle_gated_delta_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            return src_ss[0];
        }
        {
            const bool ok = src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1 &&
                src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1 && (src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 ||
                src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
            if (!ok) {
                // say which input broke the split contract (name, op, axis, and the op/axis chain of the state)
                for (int i = 0; i < 6; i++) {
                    const ggml_tensor * t = tensor->src[i];
                    GGML_LOG_ERROR("%s: gated_delta_net %s src[%d] %s op %s ne [%lld %lld %lld %lld] axis %d\n", __func__,
                        tensor->name, i, t ? t->name : "-", t ? ggml_op_desc(t) : "-", t ? (long long) t->ne[0] : 0LL,
                        t ? (long long) t->ne[1] : 0LL, t ? (long long) t->ne[2] : 0LL, t ? (long long) t->ne[3] : 0LL, (int) src_ss[i].axis);
                }
                int depth = 0;
                for (const ggml_tensor * t = tensor->src[5]; t != nullptr && depth < 12; t = t->src[0] ? t->src[0] : t->view_src, depth++) {
                    GGML_LOG_ERROR("%s:   state chain: %s op %s ne [%lld %lld %lld %lld] view_src %s\n", __func__, t->name, ggml_op_desc(t),
                        (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                        t->view_src ? t->view_src->name : "-");
                    if (t->src[0] == nullptr && t->view_src == nullptr) {
                        break;
                    }
                    if (t->src[0] == nullptr && t->view_src == t) {
                        break;
                    }
                }
            }
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1);
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_1);
        // state shape is [S_v, S_v, H_v, n_seqs] (s0 only); the heads dim is its own axis 2,
        // so a head-aligned split on the input cache lands on axis 2 here.
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_1 || src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_0);
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto handle_gdp_net = [&](const std::vector<ggml_backend_meta_split_state> & src_ss) -> ggml_backend_meta_split_state {
        const int32_t mode = ggml_get_op_params_i32(tensor, 1);
        if (mode == GGML_GDP_MODE_TAPEFOLD) {
            const int32_t T = ggml_get_op_params_i32(tensor, 6);
            GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED); // ctrl
            if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                for (int i = 1; i < 12; i++) {
                    GGML_ASSERT(tensor->src[i] == nullptr || src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                }
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
            GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0); // state
            GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0); // conv_state
            GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_0); // tape
            GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_1); // conv_w
            if (T == 0) {
                // Flush-only node has dummy [1, 1] output; each device flushes its own H_local heads in-place.
                for (int i = 5; i < 12; i++) {
                    GGML_ASSERT(tensor->src[i] == nullptr);
                }
                for (size_t j = 0; j < n_bufs; j++) {
                    auto sum_ne = [&](int idx) -> int64_t {
                        int64_t s_tot = 0;
                        for (size_t s = 0; s < src_ss[idx].n_segments; s++) {
                            s_tot += src_ss[idx].ne[s*n_bufs + j] * src_ss[idx].nr[s];
                        }
                        return s_tot;
                    };
                    const int64_t s0 = sum_ne(0);
                    GGML_ASSERT(s0 * tensor->src[1]->ne[0] == sum_ne(1) * tensor->src[0]->ne[0]);
                    GGML_ASSERT(s0 * tensor->src[2]->ne[0] == sum_ne(2) * tensor->src[0]->ne[0]);
                    GGML_ASSERT(s0 * tensor->src[3]->ne[1] == sum_ne(3) * tensor->src[0]->ne[0]);
                }
                return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            }
            for (int i = 5; i < 12; i++) {
                GGML_ASSERT(tensor->src[i] != nullptr && src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_0);
            }
            return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
        }
        GGML_ASSERT(mode == GGML_GDP_MODE_STANDARD);
        GGML_ASSERT(tensor->src[6] == nullptr || src_ss[6].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED); // optional lens
        if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            for (int i = 1; i < 6; i++) {
                GGML_ASSERT(src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
            }
            return {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
        }
        GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1); // q     [D, H, N]
        GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1); // k     [D, H, R, N]
        GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1); // v     [Dv, H, R, N]
        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_0); // beta  [H, R, N]
        GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0); // decay [H, N]
        GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_2); // state [D, Dv, H, S]
        return {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
    };

    auto calculate_split_state = [&]() -> ggml_backend_meta_split_state {
        // the split state of a tensor is derived from its sources (and view source) recursively: a cycle in those links
        // would recurse until the stack overflows (a segfault with no message). Track the chain and stop with the
        // tensors involved instead.
        std::vector<const ggml_tensor *> & ss_chain = g_ss_chain;
        struct ss_chain_guard {
            explicit ss_chain_guard(const ggml_tensor * t) {
                g_ss_chain.push_back(t);
                if (g_ss_chain.size() > g_ss_max_depth.load(std::memory_order_relaxed)) {
                    g_ss_max_depth.store(g_ss_chain.size(), std::memory_order_relaxed);
                }
            }
            ~ss_chain_guard() { g_ss_chain.pop_back(); }
        } ss_guard(tensor);
        const bool ss_cycle = ss_chain.size() > 64 && std::find(ss_chain.begin(), ss_chain.end() - 1, tensor) != ss_chain.end() - 1;
        // each level costs ~23 KB of stack (split-state structs are 2 KB each): stop cleanly while 512 KB are left
        static thread_local uintptr_t ss_stack_lo = 0;
        static thread_local size_t    ss_stack_sz = 0;
#if defined(__linux__)
        if (ss_stack_lo == 0) {
            pthread_attr_t attr;
            void * lo = nullptr;
            size_t sz = 0;
            if (pthread_getattr_np(pthread_self(), &attr) == 0) {
                if (pthread_attr_getstack(&attr, &lo, &sz) == 0) {
                    ss_stack_lo = (uintptr_t) lo;
                    ss_stack_sz = sz;
                }
                pthread_attr_destroy(&attr);
            }
            if (ss_stack_lo == 0) {
                ss_stack_lo = 1; // unknown: skip the stack check
            }
        }
#endif
        const uintptr_t ss_sp  = (uintptr_t) &ss_guard;
        const bool      ss_low = ss_stack_lo > 1 && ss_sp > ss_stack_lo && ss_sp - ss_stack_lo < (512u << 10);
        if (ss_low) {
            GGML_LOG_ERROR("%s: split-state recursion near the end of the thread stack: depth %zu, %zu KiB of %zu KiB used\n",
                    __func__, ss_chain.size(), (size_t) ((ss_stack_lo + ss_stack_sz - ss_sp) >> 10), ss_stack_sz >> 10);
        }
        if (ss_cycle || ss_low || ss_chain.size() > 2048) {
            GGML_LOG_ERROR("%s: split-state %s at depth %zu; last tensors in the chain:\n", __func__,
                    ss_cycle ? "cycle" : (ss_low ? "stack nearly exhausted" : "recursion too deep"), ss_chain.size());
            const size_t n_show = std::min<size_t>(ss_chain.size(), 24);
            for (size_t k = ss_chain.size() - n_show; k < ss_chain.size(); ++k) {
                const ggml_tensor * t = ss_chain[k];
                GGML_LOG_ERROR("  [%zu] %p '%s' op=%s view_src=%p src0=%p src1=%p src2=%p ne=[%lld,%lld,%lld,%lld]\n", k, (const void *) t,
                        t->name, ggml_op_name(t->op), (const void *) t->view_src, (const void *) t->src[0], (const void *) t->src[1],
                        (const void *) t->src[2], (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3]);
            }
            GGML_ABORT("ggml_backend_meta: split-state %s for tensor '%s' (op %s)", ss_cycle ? "cycle" : (ss_low ? "stack nearly exhausted" : "recursion too deep"),
                    tensor->name, ggml_op_name(tensor->op));
        }
        if (ggml_nelements(tensor) == 0) {
            return {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        }
        if (ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && tensor->view_src == nullptr) {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
            const ggml_backend_meta_device_context * dev_ctx = (const ggml_backend_meta_device_context *) dev->context;
            ggml_backend_meta_split_state ret = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
            if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
                const int64_t granularity = ret.axis == GGML_BACKEND_SPLIT_AXIS_0 ? ggml_blck_size(tensor->type) : 1;
                int64_t ne_sum = 0;
                int64_t ne_dev[GGML_BACKEND_META_MAX_DEVICES] = {0};
                for (size_t s = 0; s < ret.n_segments; s++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        GGML_ASSERT(ret.ne[s*n_bufs + j] % granularity == 0);
                        const int64_t ne_sj = ret.ne[s*n_bufs + j] * ret.nr[s];
                        ne_sum += ne_sj;
                        ne_dev[j] += ne_sj;
                    }
                }
                GGML_ASSERT(ne_sum == tensor->ne[ret.axis]);
                // override split state with NONE if all data is on the same device:
                if (n_bufs > 1) {
                    size_t n_active_devs = 0;
                    size_t j_single = 0;
                    for (size_t j = 0; j < n_bufs; j++) {
                        if (ne_dev[j] > 0) {
                            n_active_devs++;
                            j_single = j;
                        }
                    }
                    if (n_active_devs == 1) {
                        ret.axis = GGML_BACKEND_SPLIT_AXIS_NONE;
                        memset(ret.ne, 0, sizeof(ret.ne));
                        ret.ne[j_single] = 1;
                        ret.nr[0] = 1;
                        ret.n_segments = 1;
                    }
                }
            } else if (ret.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || ret.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || ret.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                GGML_ASSERT(ret.n_segments == 1);
                GGML_ASSERT(ret.nr[0] == 1);
            }
            return ret;
        }

        std::vector<ggml_backend_meta_split_state> src_ss(GGML_MAX_SRC, {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1});
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            src_ss[i] = ggml_backend_meta_get_split_state(stc, tensor->src[i], /*assume_sync =*/ true);
            GGML_ASSERT(src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
        }

        bool has_none_axis = false;
        bool all_axes_none_or_mirrored = true;
        ggml_backend_meta_split_state single_dev_ss = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
        for (size_t i = 0; i < GGML_MAX_SRC; i++) {
            if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                continue;
            }
            if (src_ss[i].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                if (!has_none_axis) {
                    single_dev_ss = src_ss[i];
                    has_none_axis = true;
                } else if (!split_states_equal(src_ss[i], single_dev_ss)) {
                    all_axes_none_or_mirrored = false;
                    break;
                }
            } else if (src_ss[i].axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                all_axes_none_or_mirrored = false;
                break;
            }
        }
        if (has_none_axis) {
            // if at least one NONE, then all other sources must be NONE with same dev or MIRRORED:
            GGML_ASSERT(all_axes_none_or_mirrored);
            // [HYDRA] a "DP" NONE state (ne[j] == 2 on the holding device) is a hydra data-parallel pass: the whole chain
            // of the pass runs on one card with no synchronization (matmuls stay NONE) and writes its rows into mirrored caches
            const bool hydra_dp = ggml_backend_meta_split_state_is_dp(&single_dev_ss);
            if (hydra_dp && tensor->op == GGML_OP_SCALE && strncmp(tensor->name, GGML_BACKEND_META_DP_MERGE, strlen(GGML_BACKEND_META_DP_MERGE)) == 0) {
                // the hydra merge: the holding card's rows become a partial sum (the other card adds zeros) and the
                // all-reduce that follows leaves the rows mirrored on both cards
                return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
            }
            if (tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID) {
                // the synchronization pattern is to sync and restore MIRRORED after 2 matrix multiplications,
                //   therefore if src1 is already NONE, then we should transition back to PARTIAL/MIRRORED
                if (!hydra_dp && src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
                    return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } else if (tensor->op == GGML_OP_CPY && tensor->src[1] == tensor) {
                // [HYDRA] ggml_cast: the result is its own destination (src[1] == tensor), there is no cache to check; it follows its
                // source (e.g. the F32 cast of a data-parallel layer's small weight, qwen4exp ple_conv1d)
            } else if (tensor->op == GGML_OP_CPY) {
                if (!(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE || (hydra_dp && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED))) {
                    // [HYDRA] name the offending copy (its destination is not NONE / mirrored) before the assert aborts
                    const ggml_tensor * d = tensor->src[1];
                    const ggml_tensor * dv = d != nullptr && d->view_src != nullptr ? d->view_src : d;
                    GGML_LOG_ERROR("%s: [HYDRA] CPY '%s' dst '%s' (view of '%s') axis %d, src '%s' axis %d, hydra_dp %d\n", __func__, tensor->name,
                            d ? d->name : "?", dv ? dv->name : "?", (int) src_ss[1].axis, tensor->src[0] ? tensor->src[0]->name : "?", (int) src_ss[0].axis, (int) hydra_dp);
                }
                GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_NONE || (hydra_dp && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED));
            } else if (tensor->op == GGML_OP_SET_ROWS) {
                // [HYDRA] a DP pass writes its own rows into a mirrored cache (each card keeps the rows of its own users)
                GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_NONE || (hydra_dp && src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED));
            } else if (tensor->op == GGML_OP_QSA_POOL_UPDATE) {
                // [HYDRA] a DP pass re-pools into its card's copy of the mirrored indexer cache (input 5 = the pooled half)
                GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_NONE || (hydra_dp && src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED));
            } else if (tensor->op == GGML_OP_SET || tensor->op == GGML_OP_ACC) {
                GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_NONE);
            }
            return single_dev_ss;
        }

        // [HYDRA] pass-local QSA pooled-key gather: pin to its owning card so the other card skips it and
        // the owning card's GGML_CUDA_LID_GATHER fusion can fold it into the lightning indexer
        if (tensor->op == GGML_OP_GET_ROWS && strncmp(tensor->name, "hydra_dp", 8) == 0 &&
                (tensor->name[8] == '0' || tensor->name[8] == '1') && tensor->name[9] == '_') {
            const size_t dp_dev = (size_t) (tensor->name[8] - '0');
            GGML_ASSERT(dp_dev < GGML_BACKEND_META_MAX_DEVICES);
            ggml_backend_meta_split_state dp_ss = {GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1};
            dp_ss.ne[dp_dev] = 2;
            return dp_ss;
        }

        // [EP2] Expert-parallel routed MoE output: each GPU computed a disjoint subset of experts
        // (skipping peer experts via MUL_MAT_ID id < 0), so summing across GPUs via AllReduce restores
        // the full mirrored output (and get_i_delayed combines it with ffn_shexp into 1 AllReduce).
        if (strncmp(tensor->name, "ep_partial", 10) == 0) {
            return {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
        }

        ggml_backend_meta_split_state split_state;
        bool keep_ne = false; // [TSPVOCAB] the rule set ne per device itself (no ratio taken over from a source)
        switch (tensor->op) {
            case GGML_OP_NONE: {
                if (tensor->view_src != nullptr && tensor->src[0] != nullptr && ggml_are_same_shape(tensor, tensor->src[0]) &&
                        src_ss[0].axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN) {
                    // [TSPVOCAB] full-tensor view of src[0] (the scheduler's input_dep / alloc dep views): take the split
                    // state of src[0] itself. view_src is collapsed to the base tensor, which for a reshape chain has a
                    // different shape and split axis (e.g. [1, n, rows] split on axis 1 under a [n, rows] reshape).
                    split_state = src_ss[0];
                    keep_ne = true;
                } else if (tensor->view_src != nullptr) {
                    // full-tensor view created with ggml_view_tensor, transparent for the split state
                    split_state = ggml_backend_meta_get_split_state(stc, tensor->view_src, assume_sync);
                } else if (strncmp(tensor->name, "lsa_lse", 7) == 0 && tensor->buffer != nullptr) {
                    // LLAMA_LSA_HEADSPLIT: FA LSE auxiliary output is a compute-buffer leaf (op=NONE) whose head dim
                    // splits on axis 0 when the layer's attention is head-split.
                    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(tensor->buffer));
                    const ggml_backend_meta_device_context * dev_ctx = dev != nullptr ? (const ggml_backend_meta_device_context *) dev->context : nullptr;
                    if (dev_ctx != nullptr && dev_ctx->get_split_state != nullptr) {
                        split_state = dev_ctx->get_split_state(tensor, dev_ctx->get_split_state_ud);
                        keep_ne = true;
                    } else {
                        split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                    }
                } else {
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_DUP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ADD:
            case GGML_OP_ADD_ID: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_ACC: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV: {
                split_state = handle_bin_bcast(src_ss);
            } break;
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
            case GGML_OP_SIN:
            case GGML_OP_COS: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SUM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SUM_ROWS:
            case GGML_OP_CUMSUM:
            case GGML_OP_MEAN:
            case GGML_OP_ARGMAX:
            case GGML_OP_COUNT_EQUAL: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_REPEAT:
            case GGML_OP_REPEAT_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONCAT: {
                split_state = handle_concat(src_ss);
            } break;
            case GGML_OP_SILU_BACK:
            case GGML_OP_SIGMOID_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_RMS_NORM_BACK:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID: {
                split_state = handle_mul_mat(src_ss);
            } break;
            case GGML_OP_OUT_PROD: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_SET: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CPY: {
                split_state = handle_cpy(src_ss);
            } break;
            case GGML_OP_CONT:
            case GGML_OP_RESHAPE: {
                split_state = handle_reshape(src_ss);
            } break;
            case GGML_OP_VIEW: {
                split_state = handle_view(src_ss);
            } break;
            case GGML_OP_PERMUTE: {
                split_state = handle_permute(src_ss);
            } break;
            case GGML_OP_TRANSPOSE: {
                split_state = handle_transpose(src_ss);
            } break;
            case GGML_OP_GET_ROWS: {
                if (ggml_get_op_params_i32(tensor, 0) == GGML_BACKEND_META_SHARD_LOCAL) {
                    // [TSPVOCAB] shard-local gather: src0 rows split on axis 1, src1 = shard-local TOP_K indices split on axis 0
                    GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_1 && src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
                    GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].n_segments == 1 && src_ss[1].nr[0] == 1);
                    GGML_ASSERT(tensor->ne[1] == tensor->src[1]->ne[0]);
                    split_state = src_ss[1];
                    split_state.axis = GGML_BACKEND_SPLIT_AXIS_1;
                    keep_ne = true;
                } else {
                    split_state = handle_get_rows(src_ss);
                }
            } break;
            case GGML_OP_GET_ROWS_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SET_ROWS: {
                split_state = handle_set_rows(src_ss);
            } break;
            case GGML_OP_DIAG: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SOFT_MAX:
            case GGML_OP_SOFT_MAX_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_ROPE: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_ROPE_BACK: {
                split_state = handle_rope(src_ss);
            } break;
            case GGML_OP_CLAMP: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_CONV_TRANSPOSE_1D:
            case GGML_OP_IM2COL:
            case GGML_OP_IM2COL_BACK:
            case GGML_OP_IM2COL_3D:
            case GGML_OP_CONV_2D:
            case GGML_OP_CONV_3D:
            case GGML_OP_CONV_2D_DW:
            case GGML_OP_CONV_TRANSPOSE_2D:
            case GGML_OP_POOL_1D:
            case GGML_OP_POOL_2D:
            case GGML_OP_POOL_2D_BACK:
            case GGML_OP_UPSCALE: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_PAD: {
                split_state = handle_pad(src_ss);
            } break;
            case GGML_OP_PAD_REFLECT_1D:
            case GGML_OP_ROLL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_ARANGE: {
                // no sources, every device computes the full range
                split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
            } break;
            case GGML_OP_TIMESTEP_EMBEDDING: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_TOP_K: {
                if (ggml_get_op_params_i32(tensor, 0) == GGML_BACKEND_META_SHARD_LOCAL) {
                    // [TSPVOCAB] shard-local top-k: each device keeps ne[0]/n_dev slice-local indices of its own slice
                    GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[0].n_segments == 1 && src_ss[0].nr[0] == 1);
                    const size_t n_bufs_k = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
                    GGML_ASSERT(n_bufs_k > 0 && tensor->ne[0] % (int64_t) n_bufs_k == 0);
                    const int64_t k_dev = tensor->ne[0] / (int64_t) n_bufs_k;
                    split_state = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
                    for (size_t j = 0; j < n_bufs_k; j++) {
                        GGML_ASSERT(src_ss[0].ne[j] >= k_dev);
                        split_state.ne[j] = k_dev;
                    }
                    keep_ne = true;
                } else {
                    split_state = handle_per_row(src_ss);
                }
            } break;
            case GGML_OP_ARGSORT: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_LEAKY_RELU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_FILL: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_FLASH_ATTN_EXT: {
                split_state = handle_flash_attn_ext(src_ss);
            } break;
            case GGML_OP_FLASH_ATTN_BACK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_SSM_CONV: {
                split_state = handle_ssm_conv(src_ss);
            } break;
            case GGML_OP_SSM_SCAN:
            case GGML_OP_WIN_PART:
            case GGML_OP_WIN_UNPART:
            case GGML_OP_GET_REL_POS:
            case GGML_OP_ADD_REL_POS:
            case GGML_OP_RWKV_WKV6:
            case GGML_OP_GATED_LINEAR_ATTN:
            case GGML_OP_RWKV_WKV7:
            case GGML_OP_SOLVE_TRI: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_GATED_DELTA_NET: {
                split_state = handle_gated_delta_net(src_ss);
            } break;
            case GGML_OP_GDP_NET: {
                split_state = handle_gdp_net(src_ss);
            } break;
            case GGML_OP_LIGHTNING_INDEXER: {
                split_state = handle_lightning_indexer(src_ss);
            } break;
            case GGML_OP_SPARSE_MQA: {
                split_state = handle_mirrored_only(src_ss);
            } break;
            case GGML_OP_DSV4_HC_COMB:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_POST:
            case GGML_OP_DSV4_HC_DOWN:
            case GGML_OP_DSV4_HC_UP:
            case GGML_OP_TOP_K_MASK: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_UNARY: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_MAP_CUSTOM1:
            case GGML_OP_MAP_CUSTOM2:
            case GGML_OP_MAP_CUSTOM3:
            case GGML_OP_CUSTOM: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ true);
            } break;
            case GGML_OP_CROSS_ENTROPY_LOSS:
            case GGML_OP_CROSS_ENTROPY_LOSS_BACK: {
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_OPT_STEP_ADAMW:
            case GGML_OP_OPT_STEP_SGD:
            case GGML_OP_GLU: {
                split_state = handle_generic(src_ss, /*scalar_only =*/ false);
            } break;
            case GGML_OP_TURBO_WHT: {
                // the rotation mixes whole dim-0 groups; the optional InnerQ scale is a mirrored parameter
                GGML_ASSERT(tensor->src[1] == nullptr || src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                split_state = handle_per_row(src_ss);
            } break;
            case GGML_OP_SJKVARN_SEAL: {
                // the seal packs whole KV heads into the body: mirrored K/V rows -> mirrored body (attention replicated);
                // K/V rows split by whole heads on axis 0 (LLAMA_TSPLIT_SJKV_HEADS) -> every device seals its own heads
                // into its slice of the body, records indexed (group, local head); the body is split on axis 0 in the
                // same proportion (checked against both sources below)
                GGML_ASSERT(tensor->src[2] == nullptr || src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    split_state = {GGML_BACKEND_SPLIT_AXIS_MIRRORED, {0}, {1}, 1};
                } else {
                    GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0 && src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0);
                    GGML_ASSERT(split_states_equal(src_ss[0], src_ss[1]));
                    GGML_ASSERT(tensor->view_src == nullptr ||
                            ggml_backend_meta_get_split_state(stc, tensor->view_src, assume_sync).axis == GGML_BACKEND_SPLIT_AXIS_0);
                    split_state = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_DEPTH_MIX:
            case GGML_OP_LOOP_GATE:
            case GGML_OP_QSA_POOL_UPDATE:
            case GGML_OP_TOP_K_ROWS_PACKED:
            case GGML_OP_QWEN4_ATTN_GATE_MUL:
            case GGML_OP_QWEN4_MTP_COMB:
            case GGML_OP_DFLASH2_CONV:
            case GGML_OP_M5_RES:
            case GGML_OP_GUMBEL_SAMPLE:
            case GGML_OP_LSA_BLOCK_SELECT:
            case GGML_OP_LSA_UNIT_LSE: {
                // depth mix / loop gate read the replicated stream; LSA_UNIT_LSE and LSA_BLOCK_SELECT read the
                // mirrored index cache, mirrored query index (produced by all-reduced wq^T qs), and mirrored
                // selection state. LLAMA_LSA_RESIDENT_STICKY is vetoed under headsplit so src[7] is always mirrored.
                // Not listed on purpose (they abort below): LSA_PREFETCH and MOE_OG_SLOTS keep host-side state with
                // one consumer, which a replicated node would drain twice.
                split_state = handle_mirrored_only(src_ss);
            } break;
            case GGML_OP_LSA_COMP_MERGE: {
                // Mirrored: all sources mirrored -> mirrored output.
                // Head-split (LLAMA_LSA_HEADSPLIT): o_kept/lse/kmv/vmv split on axis 0, q split on axis 1, nd mirrored ->
                // each device merges its own heads locally (zero cross-card sync); H_kv in op_params[0] is scaled per device.
                if (src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    split_state = handle_mirrored_only(src_ss);
                } else {
                    GGML_ASSERT(src_ss[0].axis == GGML_BACKEND_SPLIT_AXIS_0);
                    GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_0);
                    GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_1);
                    GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_0);
                    GGML_ASSERT(src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_0);
                    GGML_ASSERT(src_ss[5].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    split_state = {GGML_BACKEND_SPLIT_AXIS_0, {0}, {1}, 1};
                }
            } break;
            case GGML_OP_LSA_R2_MASS: {
                // Exact shortlisted head-summed attention mass: linear sum across heads, so head-split computes a
                // partial sum on each card (op_params[0] scaled to local H_kv) and all-reduces to mirrored [n_kv, T].
                if (src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                    split_state = handle_mirrored_only(src_ss);
                } else {
                    const bool is_sj = tensor->src[3] != nullptr;
                    GGML_ASSERT(src_ss[1].axis == GGML_BACKEND_SPLIT_AXIS_1);
                    GGML_ASSERT(src_ss[2].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    GGML_ASSERT(src_ss[0].axis == (is_sj ? GGML_BACKEND_SPLIT_AXIS_2 : GGML_BACKEND_SPLIT_AXIS_0));
                    if (is_sj) {
                        GGML_ASSERT(src_ss[3].axis == GGML_BACKEND_SPLIT_AXIS_0);
                        GGML_ASSERT(tensor->src[4] == nullptr || src_ss[4].axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);
                    }
                    // Verify matching head ratios across q (src[1]), k (src[0]), and optional SJ body (src[3]).
                    const size_t n_b = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
                    for (size_t j = 0; j < n_b; j++) {
                        int64_t q_j = 0, k_j = 0;
                        for (size_t s = 0; s < src_ss[1].n_segments; s++) { q_j += src_ss[1].ne[s*n_b + j] * src_ss[1].nr[s]; }
                        for (size_t s = 0; s < src_ss[0].n_segments; s++) { k_j += src_ss[0].ne[s*n_b + j] * src_ss[0].nr[s]; }
                        GGML_ASSERT(q_j * tensor->src[0]->ne[src_ss[0].axis] == k_j * tensor->src[1]->ne[1]);
                        if (is_sj) {
                            int64_t b_j = 0;
                            for (size_t s = 0; s < src_ss[3].n_segments; s++) { b_j += src_ss[3].ne[s*n_b + j] * src_ss[3].nr[s]; }
                            GGML_ASSERT(q_j * tensor->src[3]->ne[0] == b_j * tensor->src[1]->ne[1]);
                        }
                    }
                    split_state = {assume_sync ? GGML_BACKEND_SPLIT_AXIS_MIRRORED : GGML_BACKEND_SPLIT_AXIS_PARTIAL, {0}, {1}, 1};
                }
            } break;
            default: {
                GGML_ABORT("ggml op not implemented: %s", ggml_op_name(tensor->op));
                split_state = {GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1};
            } break;
        }
        if (!keep_ne && split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS) {
            bool first_src_split_by_axis = true;
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || src_ss[i].axis < 0 || src_ss[i].axis >= GGML_MAX_DIMS) {
                    continue;
                }
                if (first_src_split_by_axis) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Take over ratio from src:
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[s*n_bufs + j] = 0;
                        }
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            split_state.ne[j] += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        split_state.ne[j] *= tensor->ne[split_state.axis];
                        if (split_state.ne[j] != 0 || tensor->src[i]->ne[src_ss[i].axis] != 0) {
                            const int64_t div = tensor->src[i]->ne[src_ss[i].axis] * split_state.nr[0];
                            if (split_state.ne[j] % div != 0) {
                                GGML_ABORT("split ratio: %s (%s, ne %lld,%lld,%lld) src%zu %s (%s, axis %d, ne %lld,%lld) dev %zu: %lld %% %lld",
                                        tensor->name, ggml_op_name(tensor->op), (long long) tensor->ne[0], (long long) tensor->ne[1],
                                        (long long) tensor->ne[2], i, tensor->src[i]->name, ggml_op_name(tensor->src[i]->op),
                                        (int) src_ss[i].axis, (long long) tensor->src[i]->ne[0], (long long) tensor->src[i]->ne[1], j,
                                        (long long) split_state.ne[j], (long long) div);
                            }
                            split_state.ne[j] /= div;
                        }
                    }
                } else {
                    GGML_ASSERT(split_state.n_segments == 1);
                    for (size_t j = 0; j < n_bufs; j++) {
                        // Assert that ratio is consistent:
                        int64_t sum = 0;
                        for (size_t s = 0; s < src_ss[i].n_segments; s++) {
                            sum += src_ss[i].ne[s*n_bufs + j] * src_ss[i].nr[s];
                        }
                        GGML_ASSERT(split_state.ne[j]*split_state.nr[0] * tensor->src[i]->ne[src_ss[i].axis]
                                                                 == sum * tensor->ne[split_state.axis]);
                    }
                }
                first_src_split_by_axis = false;
            }
            GGML_ASSERT(!first_src_split_by_axis);
        }
        return split_state;
    };

    const std::pair key = std::make_pair(tensor, assume_sync);
    auto it = buf_ctx->split_state_cache.find(key);
    if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
        GGML_LOG_DEBUG("%s: [SSDEPTH] split-state cache clear: '%s' (op %s) changed at a cached address\n", __func__,
                tensor->name, ggml_op_name(tensor->op));
        buf_ctx->split_state_cache.clear();
        it = buf_ctx->split_state_cache.end();
    }

    // [SSDEPTH] calculate_split_state follows every source link back to the graph inputs. With a warm cache each call
    // goes one level down, but once the cache is cleared (a cached address holds a changed tensor header) a query on a
    // late node walks back through many layers, tens of levels per layer at ~23 KB of stack each: 4 users with
    // -sm tensor --replicas off on a 27B, after context-checkpoint restores, reached depth 336 / 7.5 MiB and segfaulted.
    // Once the recursion is 8 levels deep, fill the cache for this tensor's sources first, deepest first, with an explicit
    // stack: the recursive calls below then find their sources cached, so the depth stays near 8 (~10 levels, ~250 KB,
    // inside a 1 MB Windows thread stack; the stack-headroom guard above is Linux only). Same states, computed in a
    // different order; lookups that stay shallow (almost all: 1-2 levels) pay nothing. GGML_META_SS_PREFILL=0 turns it off.
    static thread_local bool ss_prefill_active = false;
    static const bool ss_prefill_on = [] {
        const char * e = getenv("GGML_META_SS_PREFILL");
        return e == nullptr || atoi(e) != 0;
    }();
    if (it == buf_ctx->split_state_cache.end() && ss_prefill_on && !ss_prefill_active && g_ss_chain.size() >= 8) {
        struct prefill_flag {
            prefill_flag()  { ss_prefill_active = true; }
            ~prefill_flag() { ss_prefill_active = false; }
        } ss_prefill_scope;
        std::set<ggml_backend_meta_buffer_context *> stale_ctx;
        // true if (t, sync) holds a valid cache entry; a stale entry marks its cache for one clear before filling
        auto cached_ok = [&](const ggml_tensor * t, bool sync) -> bool {
            if (t->buffer == nullptr || !ggml_backend_buffer_is_meta(t->buffer)) {
                return true; // not a meta tensor: nothing to fill
            }
            ggml_backend_meta_buffer_context * bc = (ggml_backend_meta_buffer_context *) t->buffer->context;
            auto f = bc->split_state_cache.find(std::make_pair(t, sync));
            if (f == bc->split_state_cache.end()) {
                return false;
            }
            if (memcmp(f->second.second, (const char *) t, sizeof(f->second.second)) != 0) {
                stale_ctx.insert(bc);
                return false;
            }
            return true;
        };
        // the early returns of calculate_split_state: these tensors do not look at their sources
        auto reads_sources = [](const ggml_tensor * t) -> bool {
            return t->buffer != nullptr && ggml_backend_buffer_is_meta(t->buffer) && ggml_nelements(t) != 0 &&
                !(ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && t->view_src == nullptr);
        };
        {
            struct frame {
                const ggml_tensor * t;
                int next; // 0..GGML_MAX_SRC-1: src[next]; GGML_MAX_SRC: view_src
            };
            std::vector<frame> stk;
            std::vector<const ggml_tensor *> order; // post-order: every tensor after its sources
            std::set<const ggml_tensor *> seen;
            size_t n_walk_clears = 0;
            size_t walk_depth    = 0; // longest chain of uncached tensors the walk filled (information only: after a clear
                                      // it can exceed the depth the old recursive lookup reached)
            std::set<const ggml_tensor *> via_src; // reached through a src link: computed with assume_sync = true, exactly as
                                                   // calculate_split_state would; view_src targets are only walked through
            // a stale entry clears its whole cache, including hits the walk stopped at: clear, then walk again until a
            // walk sees no stale entry (each cache is cleared at most once, so this ends)
            for (int pass = 0; ; ++pass) {
                stk.clear();
                order.clear();
                seen.clear();
                via_src.clear();
                stk.push_back({tensor, 0});
                seen.insert(tensor);
                while (!stk.empty()) {
                    const ggml_tensor * t = stk.back().t;
                    const ggml_tensor * child = nullptr;
                    if (reads_sources(t)) {
                        while (child == nullptr && stk.back().next <= GGML_MAX_SRC) {
                            const int k = stk.back().next++;
                            const ggml_tensor * c = k < GGML_MAX_SRC ? t->src[k] : t->view_src;
                            if (c == nullptr || c == t) {
                                continue;
                            }
                            if (k < GGML_MAX_SRC) {
                                via_src.insert(c);
                            } else {
                                cached_ok(c, false); // only to see a stale entry
                            }
                            if (seen.count(c) != 0 || cached_ok(c, true)) {
                                continue;
                            }
                            seen.insert(c);
                            child = c;
                        }
                    }
                    if (child != nullptr) {
                        stk.push_back({child, 0});
                        walk_depth = std::max(walk_depth, stk.size());
                        continue;
                    }
                    order.push_back(t);
                    stk.pop_back();
                }
                if (stale_ctx.empty() || pass >= 16) {
                    break;
                }
                for (ggml_backend_meta_buffer_context * bc : stale_ctx) {
                    bc->split_state_cache.clear();
                }
                n_walk_clears += stale_ctx.size();
                stale_ctx.clear();
            }
            for (const ggml_tensor * t : order) {
                if (t != tensor && via_src.count(t) != 0 && ggml_backend_buffer_is_meta(t->buffer)) {
                    ggml_backend_meta_get_split_state(stc, t, /*assume_sync =*/ true);
                }
            }
            {
                // short chains are routine (first use of each weight, rebuilt graphs); long ones include the case that used
                // to overflow the stack (one ~23 KB frame per level, ~330 levels on an 8 MB stack): log every chain of 64+
                // levels (first 100, then every 100th) with its length and the caches cleared first
                const size_t n_filled = order.size() > 0 ? order.size() - 1 : 0;
                if (walk_depth >= 64) {
                    static std::atomic<int64_t> n_deep{0};
                    const int64_t nd = ++n_deep;
                    if (nd <= 100 || nd % 100 == 0) {
                        GGML_LOG_INFO("%s: [SSDEPTH] deep split-state fill #%lld for '%s' (op %s): chain depth %zu, %zu source states "
                                "filled iteratively, %zu stale caches cleared first, max recursion depth so far %zu\n", __func__, (long long) nd,
                                tensor->name, ggml_op_name(tensor->op), walk_depth, n_filled, n_walk_clears,
                                g_ss_max_depth.load(std::memory_order_relaxed));
                    }
                } else {
                    GGML_LOG_DEBUG("%s: [SSDEPTH] split-state fill for '%s': %zu source states, %zu stale caches cleared\n", __func__,
                            tensor->name, n_filled, n_walk_clears);
                }
            }
        }
        it = buf_ctx->split_state_cache.find(key);
        if (it != buf_ctx->split_state_cache.end() && memcmp(it->second.second, (const char *) tensor, sizeof(it->second.second)) != 0) {
            buf_ctx->split_state_cache.clear();
            it = buf_ctx->split_state_cache.end();
        }
    }

    if (it == buf_ctx->split_state_cache.end()) {
        buf_ctx->split_state_cache[key].first = calculate_split_state();
        memcpy(buf_ctx->split_state_cache[key].second, tensor, sizeof(buf_ctx->split_state_cache[key].second));
        if (buf_ctx->debug > 0) {
            std::string srcs_info;
            for (size_t i = 0; i < GGML_MAX_SRC; i++) {
                if (tensor->src[i] == nullptr || tensor->src[i] == tensor) {
                    continue;
                }
                if (!srcs_info.empty()) {
                    srcs_info += ", ";
                }
                const ggml_backend_meta_split_state split_state =
                        ggml_backend_meta_get_split_state(tensor->src[i], true);
                GGML_ASSERT(split_state.n_segments == 1);
                const char * axis_name = ggml_backend_meta_split_axis_name(split_state.axis);
                std::string ne_info;
                for (size_t j = 0; j < n_bufs; j++) {
                    if (!ne_info.empty()) {
                        ne_info += ", ";
                    }
                    ne_info += std::to_string(split_state.ne[j]) + "x" + std::to_string(split_state.nr[0]);
                }
                srcs_info += std::string(tensor->src[i]->name) + "[" + ggml_op_name(tensor->src[i]->op) + ", " + axis_name + ", {" + ne_info + "}]";
            }
            std::string ne_info;
            for (size_t j = 0; j < n_bufs; j++) {
                if (!ne_info.empty()) {
                    ne_info += ", ";
                }
                const ggml_backend_meta_split_state & ss = buf_ctx->split_state_cache[key].first;
                ne_info += std::to_string(ss.ne[j]) + "x" + std::to_string(ss.nr[0]);
            }
            GGML_LOG_DEBUG("SPLIT_STATE: {%s} -> %s[%s, %s, {%s}]\n", srcs_info.c_str(), tensor->name, ggml_op_name(tensor->op),
                ggml_backend_meta_split_axis_name(buf_ctx->split_state_cache[key].first.axis), ne_info.c_str());
        }
    }

    ggml_backend_meta_split_state ret = buf_ctx->split_state_cache[key].first;
#ifndef NDEBUG
    if (ret.axis >= 0 && ret.axis < GGML_MAX_DIMS) {
        int64_t ne_ret = 0;
        for (size_t s = 0; s < ret.n_segments; s++) {
            for (size_t j = 0; j < n_bufs; j++) {
                ne_ret += ret.ne[s*n_bufs + j] * ret.nr[s];
            }
        }
        assert(ne_ret == tensor->ne[int(ret.axis)]);
    }
#endif // NDEBUG
    return ret;
}

static bool ggml_backend_meta_is_host_view(const struct ggml_tensor * tensor) {
    return ggml_is_view(tensor) && !ggml_backend_buffer_is_meta(tensor->view_src->buffer) &&
           ggml_backend_buffer_is_host(tensor->view_src->buffer);
}

static struct ggml_backend_meta_split_state ggml_backend_meta_get_split_state(const struct ggml_tensor * tensor, bool assume_sync) {
    // [TAG_META_HOST_VIEWS]
    // TODO: technically, this check should not be needed if the backend scheduler correctly prevents assigning
    //       such host-buffer views to the meta backend. figure out how to update the scheduler logic to achieve that
    //       ref: https://github.com/ggml-org/llama.cpp/pull/30217
    if (!ggml_backend_buffer_is_meta(tensor->buffer)) {
        GGML_ASSERT(ggml_backend_meta_is_host_view(tensor));

        // the view is not allocated in the meta buffer, it is not split across the sub-devices
        return { GGML_BACKEND_SPLIT_AXIS_UNKNOWN, {0}, {1}, 1 };
    }

    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    return ggml_backend_meta_get_split_state(buf_ctx->get_simple_tensor_container(tensor), tensor, assume_sync);
}

static void * ggml_backend_meta_buffer_get_base(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return (void *) 0x1000000000000000; // FIXME
}

// INKTSPLIT R18: a compute container that runs out of tensor slots (views made by graphs that never pass through the meta
// graph_compute, so the container never rotates, e.g. a drafter context reading target tensors) used to abort in
// ggml_new_tensor (GGML_ASSERT(obj_new)). Compute containers only (stc_static is sized exactly and never grows): when the
// next slice does not fit, swap in a fresh (or reset spare) context of the same size and keep the full one until the
// container resets. A context that still has room for one more tensor is returned unchanged, so paths that did not
// abort see the same context. Capped, logged with a count of new contexts so a leak shows as a steady climb.
static ggml_context * ggml_backend_meta_stc_ctx_with_room(ggml_backend_meta_simple_tensor_container & stc, size_t j) {
    ggml_context * ctx = stc.ctxs[j].get();
    if (!stc.growable) {
        return ctx;
    }
    const size_t mem = ggml_get_mem_size(ctx);
    if (ggml_used_mem(ctx) + ggml_tensor_overhead() <= mem) {
        return ctx;
    }
    GGML_ASSERT(stc.spill.size() + stc.spare.size() < 256 && "meta: compute view container keeps growing (view leak?)");
    stc.spill.emplace_back(std::move(stc.ctxs[j]));
    if (!stc.spare.empty()) {
        stc.ctxs[j] = std::move(stc.spare.back());
        stc.spare.pop_back();
        return stc.ctxs[j].get();
    }
    static std::atomic<int> n_grow{0};
    const int n = ++n_grow;
    if (n <= 4 || (n & (n - 1)) == 0) {
        GGML_LOG_WARN("%s: meta view container full (%zu bytes, %zu spilled): adding a context (grow #%d)\n",
            __func__, mem, stc.spill.size(), n);
    }
    const ggml_init_params params = { mem, nullptr, true };
    stc.ctxs[j].reset(ggml_init(params));
    return stc.ctxs[j].get();
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor_impl(ggml_backend_meta_simple_tensor_container & stc, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(tensor->buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) tensor->buffer->context;
    const size_t n_simple_bufs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(stc, tensor, /*assume_sync =*/ true);
    GGML_ASSERT(ggml_nelements(tensor) == 0 || split_state.axis != GGML_BACKEND_SPLIT_AXIS_UNKNOWN);
    GGML_ASSERT(split_state.n_segments <= 16);

    int split_dim = split_state.axis;

    std::vector<ggml_tensor *> simple_tensors;
    simple_tensors.reserve(n_simple_bufs);
    for (size_t j = 0; j < n_simple_bufs; j++) {
        ggml_context          * simple_ctx = ggml_backend_meta_stc_ctx_with_room(stc, j);
        ggml_backend_buffer_t   simple_buf = buf_ctx->bufs[j].get();

        int64_t ne[GGML_MAX_DIMS];
        size_t  nb[GGML_MAX_DIMS];
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ne[k] = tensor->ne[k];
            nb[k] = tensor->nb[k];
        }

        if (split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
            // TODO: the following assert fails for llama-parallel even though the results are correct:
            // GGML_ASSERT(ggml_is_contiguously_allocated(tensor));
            ne[split_dim] = 0;
            for (size_t s = 0; s < split_state.n_segments; s++) {
                ne[split_dim] += split_state.ne[s*n_simple_bufs + j] * split_state.nr[s];
            }
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                if (tensor->nb[i] > tensor->nb[split_dim]) {
                    nb[i] = tensor->nb[i] * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        } else if (split_dim == GGML_BACKEND_SPLIT_AXIS_NONE && split_state.ne[j] == 0) {
            for (int i = 0; i < GGML_MAX_DIMS; i++) {
                ne[i] = 0;
                nb[i] = 0;
            }
        }

        ggml_tensor * t_ij = ggml_new_tensor(simple_ctx, tensor->type, GGML_MAX_DIMS, ne);
        t_ij->op = tensor->op;
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            t_ij->nb[i] = nb[i];
        }
        t_ij->flags = tensor->flags;
        memcpy(t_ij->op_params, tensor->op_params, sizeof(tensor->op_params));
        if (tensor->op == GGML_OP_LSA_COMP_MERGE && split_dim == GGML_BACKEND_SPLIT_AXIS_0) {
            const int64_t h_kv_full = ggml_get_op_params_i32(tensor, 0);
            GGML_ASSERT(h_kv_full > 0 && tensor->ne[0] > 0 && (h_kv_full * ne[0]) % tensor->ne[0] == 0);
            ggml_set_op_params_i32(t_ij, 0, (int32_t) ((h_kv_full * ne[0]) / tensor->ne[0]));
        } else if (tensor->op == GGML_OP_LSA_R2_MASS && tensor->src[1] != nullptr &&
                ggml_backend_buffer_is_meta(tensor->src[1]->buffer)) {
            const ggml_backend_meta_split_state q_ss = ggml_backend_meta_get_split_state(stc, tensor->src[1], /*assume_sync =*/ true);
            if (q_ss.axis == GGML_BACKEND_SPLIT_AXIS_1) {
                int64_t q_j = 0;
                for (size_t s = 0; s < q_ss.n_segments; s++) {
                    q_j += q_ss.ne[s*n_simple_bufs + j] * q_ss.nr[s];
                }
                const int64_t h_kv_full = ggml_get_op_params_i32(tensor, 0);
                GGML_ASSERT(h_kv_full > 0 && tensor->src[1]->ne[1] > 0 && (h_kv_full * q_j) % tensor->src[1]->ne[1] == 0);
                ggml_set_op_params_i32(t_ij, 0, (int32_t) ((h_kv_full * q_j) / tensor->src[1]->ne[1]));
                // Every rank writes 0.0f on masked cells so no -1e30f sentinel enters AllReduce (safe under BF16 and Q8
                // wires); callers restore -1e30f on masked cells from the mirrored mask after reduction.
                ggml_set_op_params_i32(t_ij, 5, 1);
            }
        } else if (tensor->op == GGML_OP_GDP_NET &&
                ggml_get_op_params_i32(tensor, 1) == GGML_GDP_MODE_TAPEFOLD &&
                tensor->src[0] != nullptr && ggml_backend_buffer_is_meta(tensor->src[0]->buffer)) {
            const ggml_backend_meta_split_state s0_ss = ggml_backend_meta_get_split_state(stc, tensor->src[0], /*assume_sync =*/ true);
            if (s0_ss.axis == GGML_BACKEND_SPLIT_AXIS_0) {
                int64_t s0_j = 0;
                for (size_t s = 0; s < s0_ss.n_segments; s++) {
                    s0_j += s0_ss.ne[s*n_simple_bufs + j] * s0_ss.nr[s];
                }
                const int64_t h_full = ggml_get_op_params_i32(tensor, 2);
                GGML_ASSERT(h_full > 0 && tensor->src[0]->ne[0] > 0 && (h_full * s0_j) % tensor->src[0]->ne[0] == 0);
                const int64_t h_local = (h_full * s0_j) / tensor->src[0]->ne[0];
                GGML_ASSERT(h_local > 0);
                ggml_set_op_params_i32(t_ij, 2, (int32_t) h_local);
            }
        }
        ggml_set_name(t_ij, tensor->name);
        t_ij->buffer = simple_buf;
        t_ij->view_src = tensor->view_src;
        t_ij->view_offs = tensor->view_offs;
        if (t_ij->view_src != nullptr && ggml_backend_buffer_is_meta(t_ij->view_src->buffer)) {
            t_ij->view_src = ggml_backend_meta_buffer_simple_tensor(tensor->view_src, j);
            if (t_ij->view_offs > 0 && split_dim >= 0 && split_dim < GGML_MAX_DIMS) {
                GGML_ASSERT(tensor->ne[split_dim] != 0);
                const int split_dim_view_src = ggml_backend_meta_get_split_state(tensor->view_src, /*assume_sync =*/ true).axis;
                GGML_ASSERT(split_dim_view_src >= 0 && split_dim_view_src < GGML_MAX_DIMS);

                // The offset can be internal to the data split, in those cases the view offset should not be scaled.
                // If however, the offset is larger than the data split then it needs to be scaled proportionally.
                bool split_internal_offset = t_ij->view_offs <= tensor->view_src->nb[split_dim_view_src];
                for (int i = 0; i < GGML_MAX_DIMS; i++) {
                    const size_t dim_size = tensor->ne[i] * tensor->nb[i];
                    if (tensor->view_offs <= dim_size && dim_size < tensor->nb[split_dim]) {
                        split_internal_offset = true;
                        break;
                    }
                }
                if (!split_internal_offset) {
                    t_ij->view_offs = t_ij->view_offs * ne[split_dim]/tensor->ne[split_dim];
                }
            }
        }
        // TODO: revisit once the graph allocator has been refactored, see https://github.com/ggml-org/llama.cpp/pull/25051#issuecomment-4842873396
        ggml_backend_buffer_t init_buf = simple_buf;
        if (t_ij->view_src != nullptr) {
            t_ij->data = (char *) t_ij->view_src->data + t_ij->view_offs;
            // views inherit the source slice's concrete sub-buffer (issue 22197)
            if (tensor->view_src != nullptr && ggml_backend_buffer_is_meta(tensor->view_src->buffer)
                    && t_ij->view_src->buffer != nullptr) {
                t_ij->buffer = t_ij->view_src->buffer;
                init_buf     = t_ij->view_src->buffer;
            }
        } else if (simple_buf != nullptr) {
            if (ggml_backend_buffer_is_multi_buffer(simple_buf)) {
                GGML_ABORT("multi buffers are not supported by the meta backend");
            }
            t_ij->data = (char *) ggml_backend_buffer_get_base(simple_buf)
                + size_t(tensor->data) - size_t(ggml_backend_buffer_get_base(tensor->buffer));
        }

        if (init_buf) {
            // the backend that owns the buffer will set .extra
            ggml_backend_buffer_init_tensor(init_buf, t_ij);
        } else {
            t_ij->extra = tensor->extra;
        }

        for (int i = 0; i < GGML_MAX_SRC; i++) {
            t_ij->src[i] = tensor->src[i];
            if (tensor->src[i] == tensor) {
                t_ij->src[i] = t_ij;
            } else if (t_ij->src[i] != nullptr && ggml_backend_buffer_is_meta(t_ij->src[i]->buffer)) {
                t_ij->src[i] = ggml_backend_meta_buffer_simple_tensor(tensor->src[i], j);
            }
        }

        simple_tensors.push_back(t_ij);
    }

    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
        for (size_t j = 0; j < n_simple_bufs; j++) {
            if (split_state.ne[j] == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    // If one of the sources has a zero-sized slice, disable the computation:
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i] == nullptr || !ggml_backend_buffer_is_meta(tensor->src[i]->buffer)) {
            continue;
        }

        const ggml_backend_meta_split_state split_state_src = ggml_backend_meta_get_split_state(tensor->src[i], /*assume_sync =*/ true);
        if (split_state_src.axis == GGML_BACKEND_SPLIT_AXIS_NONE) {
            for (size_t j = 0; j < n_simple_bufs; j++) {
                if (split_state_src.ne[j] == 0) {
                    simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                }
            }
            continue;
        }
        if (split_state_src.axis < 0 || split_state_src.axis >= GGML_MAX_DIMS) {
            continue;
        }
        if (tensor->op == GGML_OP_MUL_MAT && i == 1 && split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                tensor->src[0] != nullptr && ggml_backend_buffer_is_meta(tensor->src[0]->buffer) &&
                ggml_backend_meta_get_split_state(tensor->src[0], /*assume_sync =*/ true).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
            continue;
        }
        for (size_t j = 0; j < n_simple_bufs; j++) {
            int64_t ne_sum = 0;
            for (size_t s = 0; s < split_state_src.n_segments; s++) {
                ne_sum += split_state_src.ne[s*n_simple_bufs + j] * split_state_src.nr[s];
            }
            if (ne_sum == 0) {
                simple_tensors[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            }
        }
    }

    stc.simple_tensors[tensor] = simple_tensors;

    return GGML_STATUS_SUCCESS;
}

static enum ggml_status ggml_backend_meta_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    buf_ctx->stc_compute_index = buf_ctx->stc_compute_index_next;
    ggml_backend_meta_simple_tensor_container & stc = buf_ctx->stc_compute[buf_ctx->stc_compute_index];
    if (buf_ctx->stc_compute_dirty[buf_ctx->stc_compute_index]) {
        for (ggml_context_ptr & ctx : stc.ctxs) {
            ggml_reset(ctx.get());
        }
        stc.simple_tensors.clear();
        for (ggml_context_ptr & ctx : stc.spill) {
            ggml_reset(ctx.get());
            stc.spare.emplace_back(std::move(ctx));
        }
        stc.spill.clear();
        buf_ctx->stc_compute_dirty[buf_ctx->stc_compute_index] = false;
        g_ggml_meta_stc_reset_gen.fetch_add(1, std::memory_order_relaxed);
    }
    return ggml_backend_meta_buffer_init_tensor_impl(stc, tensor);
}

// EXL3 trellis weights are stored k-tile-major, [K/16][N/16][tile], one 16x16 tile per quant block (see ggml.h), so a
// slice along either axis is a set of whole tiles rather than a row-major byte range: along axis 0 each device's
// k-tile rows form one contiguous run, along axis 1 each device's n-tiles form one run inside every k-tile row.
struct ggml_backend_meta_exl3_run {
    size_t j;        // device
    size_t src_unit; // first tile along the split axis in the full tensor
    size_t dst_unit; // first tile along the split axis in the device tensor
    size_t n_units;  // tiles along the split axis
};

static std::vector<ggml_backend_meta_exl3_run> ggml_backend_meta_exl3_runs(
        const ggml_tensor * tensor, const ggml_backend_meta_split_state & split_state, size_t n_bufs) {
    GGML_ASSERT(ggml_exl3_bits(tensor->type) != 0 || ggml_type_is_exl3_nt(tensor->type));
    GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);
    GGML_ASSERT(tensor->ne[2] == 1 && tensor->ne[3] == 1);
    GGML_ASSERT(tensor->ne[0] % 16 == 0 && tensor->ne[1] % 16 == 0);

    std::vector<ggml_backend_meta_exl3_run> runs;
    std::vector<size_t> dst_units(n_bufs, 0);
    size_t src_unit = 0;
    for (size_t s = 0; s < split_state.n_segments; s++) {
        for (size_t r = 0; r < split_state.nr[s]; r++) {
            for (size_t j = 0; j < n_bufs; j++) {
                const int64_t ne = split_state.ne[s*n_bufs + j];
                GGML_ASSERT(ne % 16 == 0);
                const size_t n_units = ne / 16;
                if (n_units > 0) {
                    runs.push_back({j, src_unit, dst_units[j], n_units});
                }
                src_unit     += n_units;
                dst_units[j] += n_units;
            }
        }
    }
    GGML_ASSERT((int64_t) src_unit * 16 == tensor->ne[split_state.axis]);
    return runs;
}

enum ggml_backend_meta_exl3_op { GGML_META_EXL3_SET, GGML_META_EXL3_GET, GGML_META_EXL3_MEMSET };

// set/get/memset of the byte range [offset, offset + size) of a tensor-split EXL3 weight
static void ggml_backend_meta_buffer_exl3_op(ggml_backend_buffer_t buffer, const ggml_tensor * tensor,
        const ggml_backend_meta_split_state & split_state, ggml_backend_meta_exl3_op op,
        void * data, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const bool is_nt = ggml_type_is_exl3_nt(tensor->type);
    GGML_ASSERT(offset + size <= ggml_nbytes(tensor));

    if (is_nt) {
        // n-tile-major (safetensors EXL3): [ne3][ne2][N/16][K/16][16*half_bits bytes]
        // Handles 2D/3D/4D tensors, split axis 0/1/2, multi-segment, and arbitrary byte ranges.
        const int axis = split_state.axis;
        GGML_ASSERT(axis == GGML_BACKEND_SPLIT_AXIS_0 || axis == GGML_BACKEND_SPLIT_AXIS_1 || axis == GGML_BACKEND_SPLIT_AXIS_2);
        const size_t tb = (size_t) (16 * ggml_exl3_nt_half_bits(tensor->type));
        const int64_t unit_elems = axis == GGML_BACKEND_SPLIT_AXIS_0 ? 16 : (axis == GGML_BACKEND_SPLIT_AXIS_1 ? 16 : 1);
        const size_t  unit_bytes = axis == GGML_BACKEND_SPLIT_AXIS_0 ? tb
                                 : (axis == GGML_BACKEND_SPLIT_AXIS_1 ? (size_t) (tensor->ne[0] / 16) * tb : tensor->nb[2]);
        const bool whole = split_state.n_segments == 1 && split_state.nr[0] == 1;
        std::vector<size_t> piece(split_state.n_segments * n_bufs);
        std::vector<size_t> local_stripe(n_bufs, 0);
        for (size_t s = 0; s < split_state.n_segments; ++s) {
            for (size_t rank = 0; rank < n_bufs; ++rank) {
                const int64_t ne = whole ? ggml_backend_meta_buffer_simple_tensor(tensor, rank)->ne[axis]
                                         : split_state.ne[s * n_bufs + rank];
                GGML_ASSERT(ne % unit_elems == 0);
                piece[s * n_bufs + rank] = (size_t) (ne / unit_elems) * unit_bytes;
            }
            for (size_t rank = 0; rank < n_bufs; ++rank) {
                local_stripe[rank] += split_state.nr[s] * piece[s * n_bufs + rank];
            }
        }
        const size_t stripe_bytes = (size_t) (tensor->ne[axis] / unit_elems) * unit_bytes;
        const size_t n_stripes    = ggml_nbytes(tensor) / stripe_bytes;
        for (size_t j = 0; j < n_bufs; ++j) {
            ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
            struct span_t { size_t full; size_t local; size_t len; };
            std::vector<span_t> spans;
            for (size_t stripe = offset / stripe_bytes; stripe < n_stripes && stripe * stripe_bytes < offset + size; ++stripe) {
                size_t full  = stripe * stripe_bytes;
                size_t local = stripe * local_stripe[j];
                for (size_t s = 0; s < split_state.n_segments; ++s) {
                    for (size_t r = 0; r < split_state.nr[s]; ++r) {
                        for (size_t rank = 0; rank < n_bufs; ++rank) {
                            const size_t bytes = piece[s * n_bufs + rank];
                            if (rank == j) {
                                const size_t lo = std::max(full, offset);
                                const size_t hi = std::min(full + bytes, offset + size);
                                if (hi > lo) {
                                    spans.push_back({ lo, local + (lo - full), hi - lo });
                                }
                                local += bytes;
                            }
                            full += bytes;
                        }
                    }
                }
            }
            if (spans.empty()) {
                continue;
            }
            if (op == GGML_META_EXL3_MEMSET) {
                // coalesce contiguous local ranges
                size_t run_lo = spans[0].local, run_len = spans[0].len;
                for (size_t k = 1; k < spans.size(); ++k) {
                    if (spans[k].local == run_lo + run_len) {
                        run_len += spans[k].len;
                    } else {
                        ggml_backend_tensor_memset(simple_tensor, value, run_lo, run_len);
                        run_lo = spans[k].local;
                        run_len = spans[k].len;
                    }
                }
                ggml_backend_tensor_memset(simple_tensor, value, run_lo, run_len);
                continue;
            }
            // Check if spans are uniformly strided for a single 2D transfer; otherwise stage through host.
            size_t stride = spans.size() > 1 ? spans[1].full - spans[0].full : spans[0].len;
            bool uniform = true;
            for (size_t k = 1; k < spans.size(); ++k) {
                if (spans[k].len != spans[0].len || spans[k].full - spans[k - 1].full != stride ||
                        spans[k].local != spans[k - 1].local + spans[k - 1].len) {
                    uniform = false;
                    break;
                }
            }
            if (uniform && spans.size() == 1) {
                if (op == GGML_META_EXL3_SET) {
                    ggml_backend_tensor_set(simple_tensor, (const char *) data + (spans[0].full - offset), spans[0].local, spans[0].len);
                } else {
                    ggml_backend_tensor_get(simple_tensor, (char *) data + (spans[0].full - offset), spans[0].local, spans[0].len);
                }
            } else if (uniform) {
                if (op == GGML_META_EXL3_SET) {
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + (spans[0].full - offset),
                        spans[0].local, spans[0].len, spans.size(), spans[0].len, stride);
                } else {
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + (spans[0].full - offset),
                        spans[0].local, spans[0].len, spans.size(), spans[0].len, stride);
                }
            } else {
                const size_t start = spans.front().local;
                const size_t total = spans.back().local + spans.back().len - start;
                std::vector<uint8_t> staging(total);
                if (op == GGML_META_EXL3_GET) {
                    ggml_backend_tensor_get(simple_tensor, staging.data(), start, total);
                    for (const auto & sp : spans) {
                        memcpy((char *) data + (sp.full - offset), staging.data() + (sp.local - start), sp.len);
                    }
                } else {
                    // Preserve any untouched gaps if needed (spans are always contiguous in local for single-j)
                    for (const auto & sp : spans) {
                        memcpy(staging.data() + (sp.local - start), (const char *) data + (sp.full - offset), sp.len);
                    }
                    ggml_backend_tensor_set(simple_tensor, staging.data(), start, total);
                }
            }
        }
        return;
    }

    const std::vector<ggml_backend_meta_exl3_run> runs = ggml_backend_meta_exl3_runs(tensor, split_state, n_bufs);
    // k-tile-major (GGUF EXL3): tb = ggml_type_size(type) (32*bits).
    const size_t tb       = ggml_type_size(tensor->type);
    const size_t row_full = (tensor->ne[1] / 16) * tb;

    const bool contiguous_axis = (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0);
    if (contiguous_axis) {
        // device j holds whole major-tile rows [src_unit, src_unit + n_units): one contiguous run
        for (const ggml_backend_meta_exl3_run & run : runs) {
            ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, run.j);
            const size_t src_lo = std::max(offset,        run.src_unit * row_full);
            const size_t src_hi = std::min(offset + size, (run.src_unit + run.n_units) * row_full);
            if (src_lo >= src_hi) {
                continue;
            }
            const size_t dst    = run.dst_unit * row_full + (src_lo - run.src_unit * row_full);
            const size_t nbytes = src_hi - src_lo;
            switch (op) {
                case GGML_META_EXL3_SET:    ggml_backend_tensor_set   (simple_tensor, (const char *) data + (src_lo - offset), dst, nbytes); break;
                case GGML_META_EXL3_GET:    ggml_backend_tensor_get   (simple_tensor, (char *)       data + (src_lo - offset), dst, nbytes); break;
                case GGML_META_EXL3_MEMSET: ggml_backend_tensor_memset(simple_tensor, value,                                   dst, nbytes); break;
            }
        }
        return;
    }

    // strided minor-tile axis (axis 1 for k-tile-major, axis 0 for n-tile-major)
    GGML_ASSERT(offset % row_full == 0 && size % row_full == 0);
    const size_t t0  = offset / row_full;
    const size_t n_t = size   / row_full;
    for (const ggml_backend_meta_exl3_run & run : runs) {
        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, run.j);
        const size_t row_j  = (simple_tensor->ne[1] / 16) * tb;
        const size_t dst    = t0 * row_j + run.dst_unit * tb;
        const size_t nbytes = run.n_units * tb;
        char * d = (char *) data + run.src_unit * tb;
        switch (op) {
            case GGML_META_EXL3_SET: ggml_backend_tensor_set_2d(simple_tensor, d, dst, nbytes, n_t, row_j, row_full); break;
            case GGML_META_EXL3_GET: ggml_backend_tensor_get_2d(simple_tensor, d, dst, nbytes, n_t, row_j, row_full); break;
            case GGML_META_EXL3_MEMSET: {
                for (size_t ti = 0; ti < n_t; ti++) {
                    ggml_backend_tensor_memset(simple_tensor, value, dst + ti * row_j, nbytes);
                }
            } break;
        }
    }
}

// AI+ weights (ggml.h) are stored in row slabs: AITk in 32-row x 512-K chunks, the unit, U2 and AIF types in 16-row
// units. Inside a slab the bytes run K-major in whole blocks, so a nominal ggml row is not a contiguous byte range. A
// slice along axis 0 is a contiguous run inside every slab, so the axis-0 paths below step whole slabs (a slab is
// `slab` nominal rows: slab*nb[1] bytes, a block column of it slab*nb[0] bytes). Axis-1 slices must hold whole slabs
// (the split granularity in llama-model.cpp guarantees it). GGML_META_AI_SLAB=0 restores the nominal-row copy (wrong
// for these types; kept only to reproduce the old behaviour).
// An AITk row slice starts at a multiple of 1024 rows (32 row tiles) and its kernels read the column scales from its own
// first 32 row tiles. That is only right if every group of 32 row tiles carries the same column scales, which the AI+
// encoder writes (P76 AI4: all 206 AIT tensors). Check it on the host data before the slice is uploaded.
static void ggml_backend_meta_ait_check_col_scales(const ggml_tensor * tensor, const uint8_t * data, size_t offset, size_t size) {
    if (offset != 0 || size != ggml_nbytes(tensor) || tensor->ne[1] < 2048) {
        return; // partial writes are not produced by the loader for split weights; one group has nothing to compare
    }
    const int     k  = ggml_ait_rate(tensor->type);
    const int64_t S  = tensor->ne[0] / 512, G = tensor->ne[1] / 32;
    const size_t  cb = 32 * (64 * (size_t) k + 2), cs_off = 2048 * (size_t) k + 32;
    for (int64_t rt = 32; rt < G; rt++) {
        for (int64_t ks = 0; ks < S; ks++) {
            const uint8_t * a = data + (size_t) ((rt % 32) * S + ks) * cb + cs_off;
            const uint8_t * b = data + (size_t) (rt * S + ks) * cb + cs_off;
            if (memcmp(a, b, 32) != 0) {
                GGML_ABORT("%s: AIT column scales differ between row-tile groups (row tile %lld, K slice %lld): "
                    "this tensor cannot be tensor-split by rows", tensor->name, (long long) rt, (long long) ks);
            }
        }
    }
}

static size_t ggml_backend_meta_slab_rows(const ggml_tensor * tensor) {
    static const bool on = [] { const char * e = getenv("GGML_META_AI_SLAB"); return !(e && e[0] == '0'); }();
    size_t slab = 1;
    if (ggml_ait_rate(tensor->type) != 0) {
        slab = 32;
    } else if (ggml_ai4_rate(tensor->type) != 0 || tensor->type == GGML_TYPE_AIF25_U || tensor->type == GGML_TYPE_AIF25_U2 ||
            tensor->type == GGML_TYPE_AIF175_U2 || tensor->type == GGML_TYPE_AIF25_U2_512 ||
            tensor->type == GGML_TYPE_AIT5V_U2_512 || tensor->type == GGML_TYPE_AIT4V_U2_512 ||
            tensor->type == GGML_TYPE_AI65NL || tensor->type == GGML_TYPE_AI8H ||
            tensor->type == GGML_TYPE_S4G64 ||
            tensor->type == GGML_TYPE_AIF25_V3 || tensor->type == GGML_TYPE_AIF25_V3_128 ||
            tensor->type == GGML_TYPE_AIF35_V3 || tensor->type == GGML_TYPE_AIF35_V3_128) {
        slab = 16;
    }
    if (!on || slab == 1) {
        return 1;
    }
    GGML_ASSERT(tensor->ne[1] % (int64_t) slab == 0);
    return slab;
}

static void ggml_backend_meta_buffer_memset_tensor(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state =
            ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    const size_t slab = ggml_backend_meta_slab_rows(tensor);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (ggml_type_is_exl3_nt(tensor->type) && !ggml_type_is_exl3_mixed(tensor->type) &&
            (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_2)) {
        ggml_backend_meta_buffer_exl3_op(buffer, tensor, split_state, GGML_META_EXL3_MEMSET, nullptr, value, offset, size);
        return;
    }
    if (ggml_exl3_bits(tensor->type) != 0 &&
            (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1)) {
        ggml_backend_meta_buffer_exl3_op(buffer, tensor, split_state, GGML_META_EXL3_MEMSET, nullptr, value, offset, size);
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1]*slab;
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]/(int64_t) slab);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0]*slab;
                        for (int64_t row = 0; row < row_count; row++) {
                            ggml_backend_tensor_memset(simple_tensor, value,
                                    simple_offsets[j] + (row_start + row)*simple_tensor->nb[1]*slab, nbytes);
                        }
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            return;
        }

        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    for (int64_t row = 0; row < row_count; row++) {
                        ggml_backend_tensor_memset(simple_tensor, value,
                                simple_offsets[j] + (row_start + row)*simple_tensor->nb[2], nbytes);
                    }
                    simple_offsets[j] += nbytes;
                }
            }
        }
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        / chunk_size_full;
            const int64_t i_stop  = (offset + size) / chunk_size_full;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size = simple_tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
                if (chunk_size == 0) {
                    continue;
                }
                for (int64_t i = i_start; i < i_stop; i++) {
                    ggml_backend_tensor_memset(simple_tensor, value, i*chunk_size, chunk_size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(value == 0);
            [[fallthrough]];
        }
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_memset(simple_tensor, value, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_memset(simple_tensor, value, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    const size_t slab = ggml_backend_meta_slab_rows(tensor);
    if (ggml_ait_rate(tensor->type) != 0 && split_state.axis == GGML_BACKEND_SPLIT_AXIS_1) {
        ggml_backend_meta_ait_check_col_scales(tensor, (const uint8_t *) data, offset, size);
    }
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (ggml_type_is_exl3_nt(tensor->type) && !ggml_type_is_exl3_mixed(tensor->type) &&
            (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_2)) {
        ggml_backend_meta_buffer_exl3_op(buffer, tensor, split_state, GGML_META_EXL3_SET, const_cast<void *>(data), 0, offset, size);
        return;
    }
    if (ggml_exl3_bits(tensor->type) != 0 &&
            (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1)) {
        ggml_backend_meta_buffer_exl3_op(buffer, tensor, split_state, GGML_META_EXL3_SET, const_cast<void *>(data), 0, offset, size);
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1]*slab;
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]/(int64_t) slab);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0]*slab;
                        ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1]*slab, nbytes,
                            row_count, simple_tensor->nb[1]*slab, tensor->nb[1]*slab);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_set_2d(simple_tensor, (const char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                ggml_backend_tensor_set(simple_tensor, data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_set(simple_tensor, data, offset, size);
                }
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_PARTIAL: {
            GGML_ASSERT(tensor->type == GGML_TYPE_F32);
            GGML_ASSERT(offset % sizeof(float) == 0);
            GGML_ASSERT(size   % sizeof(float) == 0);
            const size_t n_values = size / sizeof(float);
            size_t n_contributors = 0;
            for (size_t j = 0; j < n_bufs; j++) {
                n_contributors += split_state.ne[j] != 0;
            }
            const bool has_contributor_mask = n_contributors != 0;
            if (!has_contributor_mask) {
                n_contributors = n_bufs;
            }
            std::vector<float> tmp(n_values);
            for (size_t i = 0; i < n_values; i++) {
                tmp[i] = ((const float *) data)[i] / n_contributors;
            }
            std::vector<float> zero;
            if (has_contributor_mask) {
                zero.resize(n_values, 0.0f);
            }
            for (size_t j = 0; j < n_bufs; j++) {
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const float * partial = has_contributor_mask && split_state.ne[j] == 0 ? zero.data() : tmp.data();
                ggml_backend_tensor_set(simple_tensor, partial, offset, size);
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static thread_local int g_meta_mirrored_read_dev = 0;

int ggml_backend_meta_set_mirrored_read_dev(int dev) {
    GGML_ASSERT(dev >= 0 && (size_t) dev < GGML_BACKEND_META_MAX_DEVICES);
    const int prev = g_meta_mirrored_read_dev;
    g_meta_mirrored_read_dev = dev;
    return prev;
}

static void ggml_backend_meta_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(buffer);
    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    const size_t slab = ggml_backend_meta_slab_rows(tensor);
    GGML_ASSERT(ggml_is_contiguous(tensor) || split_state.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED);

    if (ggml_type_is_exl3_nt(tensor->type) && !ggml_type_is_exl3_mixed(tensor->type) &&
            (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_2)) {
        ggml_backend_meta_buffer_exl3_op(buffer, tensor, split_state, GGML_META_EXL3_GET, data, 0, offset, size);
        return;
    }
    if (ggml_exl3_bits(tensor->type) != 0 &&
            (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 || split_state.axis == GGML_BACKEND_SPLIT_AXIS_1)) {
        ggml_backend_meta_buffer_exl3_op(buffer, tensor, split_state, GGML_META_EXL3_GET, data, 0, offset, size);
        return;
    }

    if (split_state.n_segments != 1 || split_state.nr[0] != 1) {
        GGML_ASSERT(split_state.axis >= 0 && split_state.axis < GGML_MAX_DIMS);
        GGML_ASSERT(split_state.nr[0] != 0);
        GGML_ASSERT(tensor->ne[3] == 1);

        size_t offset_data = 0;
        std::vector<size_t> simple_offsets(n_bufs, 0);
        if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_0) {
            GGML_ASSERT(tensor->ne[2] == 1);

            const size_t row_stride = tensor->nb[1]*slab;
            GGML_ASSERT(offset % row_stride == 0);
            GGML_ASSERT(size   % row_stride == 0);
            const int64_t row_start = offset / row_stride;
            const int64_t row_count = size   / row_stride;
            GGML_ASSERT(row_start + row_count <= tensor->ne[1]/(int64_t) slab);

            const int64_t blck_size = ggml_blck_size(tensor->type);
            for (size_t s = 0; s < split_state.n_segments; s++) {
                for (size_t r = 0; r < split_state.nr[s]; r++) {
                    for (size_t j = 0; j < n_bufs; j++) {
                        const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                        GGML_ASSERT(split_state.ne[s*n_bufs + j] % blck_size == 0);
                        const size_t nbytes = split_state.ne[s*n_bufs + j]/blck_size * tensor->nb[0]*slab;
                        ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                            simple_offsets[j] + row_start * simple_tensor->nb[1]*slab, nbytes,
                            row_count, simple_tensor->nb[1]*slab, tensor->nb[1]*slab);
                        offset_data       += nbytes;
                        simple_offsets[j] += nbytes;
                    }
                }
            }
            GGML_ASSERT(offset_data*row_count == size);
            return;
        }
        GGML_ASSERT(split_state.axis == GGML_BACKEND_SPLIT_AXIS_1);

        const size_t row_stride = tensor->nb[2];
        GGML_ASSERT(offset % row_stride == 0);
        GGML_ASSERT(size   % row_stride == 0);
        const int64_t row_start = offset / row_stride;
        const int64_t row_count = size   / row_stride;
        GGML_ASSERT(row_start + row_count <= tensor->ne[2]);

        for (size_t s = 0; s < split_state.n_segments; s++) {
            for (size_t r = 0; r < split_state.nr[s]; r++) {
                for (size_t j = 0; j < n_bufs; j++) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    const size_t nbytes = split_state.ne[s*n_bufs + j] * tensor->nb[1];
                    ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_data,
                        simple_offsets[j] + row_start * simple_tensor->nb[2], nbytes,
                        row_count, simple_tensor->nb[2], tensor->nb[2]);
                    offset_data       += nbytes;
                    simple_offsets[j] += nbytes;
                }
            }
        }
        GGML_ASSERT(offset_data*row_count == size);
        return;
    }

    // [TSPLITVOCAB] a range of whole rows of a 2-D matrix split by rows (AXIS_1, one segment, plain row types): each
    // row lives on exactly one device, so copy the overlap from each device's slice. The chunk path below only reads
    // the whole matrix (its chunk along AXIS_1 is nb[2]); this lets a caller read single rows (draft shortlist rows).
    if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_1 && tensor->ne[2] == 1 && tensor->ne[3] == 1 && slab == 1 &&
            (offset % tensor->nb[2] != 0 || size % tensor->nb[2] != 0)) {
        const size_t row = tensor->nb[1];
        GGML_ASSERT(offset % row == 0);
        GGML_ASSERT(size   % row == 0);
        const int64_t r0 = offset / row;
        const int64_t r1 = (offset + size) / row;
        int64_t first = 0; // first row of device j's slice
        for (size_t j = 0; j < n_bufs && first < r1; j++) {
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
            GGML_ASSERT(simple_tensor->nb[1] == row);
            const int64_t last = first + simple_tensor->ne[1];
            const int64_t a = std::max(first, r0);
            const int64_t b = std::min(last,  r1);
            if (a < b) {
                ggml_backend_tensor_get(simple_tensor, (char *) data + (a - r0)*row, (a - first)*row, (b - a)*row);
            }
            first = last;
        }
        GGML_ASSERT(first >= r1);
        return;
    }

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_bufs; j++){
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
                if (chunk_size_j == 0) {
                    continue;
                }
                const size_t simple_offset = i_start * chunk_size_j;
                ggml_backend_tensor_get_2d(simple_tensor, (char *) data + offset_j, simple_offset, chunk_size_j, i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            const size_t dev = (size_t) g_meta_mirrored_read_dev < n_bufs ? (size_t) g_meta_mirrored_read_dev : 0;
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, dev);
            ggml_backend_tensor_get(simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_bufs; j++) {
                if (split_state.ne[j] != 0) {
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get(simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    const size_t n_buffers = ggml_backend_meta_buffer_n_bufs(buffer);
    for (size_t i = 0; i < n_buffers; i++) {
        ggml_backend_buffer_clear(ggml_backend_meta_buffer_simple_buffer(buffer, i), value);
    }
}

struct ggml_tensor * ggml_backend_meta_buffer_get_simple_tensor(const struct ggml_tensor * tensor, size_t index, bool mirrored_only) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return nullptr;
    }
    const ggml_backend_meta_buffer_context * buf_ctx = (const ggml_backend_meta_buffer_context *) tensor->buffer->context;
    auto it = buf_ctx->stc_static.simple_tensors.find(tensor);
    if (it == buf_ctx->stc_static.simple_tensors.end() || index >= it->second.size()) {
        return nullptr;
    }
    if (mirrored_only) {
        const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
        if (ss.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED || ss.n_segments != 1 || ss.nr[0] != 1) {
            return nullptr;
        }
    }
    return it->second[index];
}

static void ggml_backend_meta_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        ggml_backend_buffer_reset(ggml_backend_meta_buffer_simple_buffer(buffer, i));
    }
}

static const ggml_backend_buffer_i ggml_backend_meta_buffer_iface = {
    /* .free_buffer     = */ ggml_backend_meta_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_meta_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_meta_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_meta_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_meta_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_meta_buffer_get_tensor,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_meta_buffer_clear,
    /* .reset           = */ ggml_backend_meta_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

bool ggml_backend_buffer_is_meta(ggml_backend_buffer_t buf) {
    return buf != nullptr && buf->iface.free_buffer == ggml_backend_meta_buffer_iface.free_buffer;
}

void ggml_backend_meta_buffer_set_usage(ggml_backend_buffer_t buffer, enum ggml_backend_buffer_usage usage) {
    GGML_ASSERT(ggml_backend_buffer_is_meta(buffer));
    ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buffer->context;
    for (size_t i = 0; i < buf_ctx->bufs.size(); i++) {
        if (buf_ctx->bufs[i]) {
            ggml_backend_buffer_set_usage(buf_ctx->bufs[i].get(), usage);
        }
    }
}

bool ggml_backend_meta_get_tensor_split_state(
        const struct ggml_tensor * tensor,
        struct ggml_backend_meta_split_state * out_state,
        size_t * out_n_devs) {
    if (tensor == nullptr || tensor->buffer == nullptr || !ggml_backend_buffer_is_meta(tensor->buffer)) {
        return false;
    }
    if (out_state != nullptr) {
        *out_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    }
    if (out_n_devs != nullptr) {
        *out_n_devs = ggml_backend_meta_buffer_n_bufs(tensor->buffer);
    }
    return true;
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    const ggml_init_params params = {
        /*.mem_size   =*/ 1024*1024*ggml_tensor_overhead(), // FIXME
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static;
    ggml_backend_meta_simple_tensor_container stc_compute_0(params, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params, n_simple_bufts);
    stc_compute_0.growable = stc_compute_1.growable = true; // INKTSPLIT R18

    size_t max_size = 0;
    std::vector<ggml_backend_buffer_t> bufs;
    bufs.reserve(n_simple_bufts);
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_backend_buffer_t sbuf = ggml_backend_buft_alloc_buffer(ggml_backend_meta_buft_simple_buft(buft, i), size);
        if (sbuf == nullptr) {
            GGML_LOG_ERROR("%s: allocating %.2f MiB on device %zu of the meta device failed\n", __func__, size / 1048576.0, i);
            for (ggml_backend_buffer_t b : bufs) {
                ggml_backend_buffer_free(b);
            }
            return nullptr;
        }
        bufs.push_back(sbuf);
        max_size = std::max(max_size, ggml_backend_buffer_get_size(sbuf));
    }
    ggml_backend_meta_buffer_context * buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    return ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, buf_ctx, max_size);
}

static ggml_backend_buffer_t ggml_backend_meta_buffer_type_alloc_buffer_n(ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    const size_t n_simple_bufts = ggml_backend_meta_buft_n_bufts(buft);

    constexpr size_t compute_headroom = 64; // Maximum number of views per statically allocated tensor that can be created between evals.
    constexpr size_t compute_headroom_min = 256; // A buffer with few tensors can still get many views, e.g. a KV cache shared by many layers.
    const ggml_init_params params_static = {
        /*.mem_size   =*/ n_tensors * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    const ggml_init_params params_compute = {
        /*.mem_size   =*/ std::max(compute_headroom * n_tensors, compute_headroom_min) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_backend_meta_simple_tensor_container stc_static   (params_static,  n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_0(params_compute, n_simple_bufts);
    ggml_backend_meta_simple_tensor_container stc_compute_1(params_compute, n_simple_bufts);
    stc_compute_0.growable = stc_compute_1.growable = true; // INKTSPLIT R18

    std::vector<ggml_backend_buffer_t> bufs(n_simple_bufts, nullptr);
    ggml_backend_meta_buffer_context * meta_buf_ctx = new ggml_backend_meta_buffer_context(stc_static, stc_compute_0, stc_compute_1, bufs);

    ggml_backend_buffer_t meta_buf = ggml_backend_buffer_init(buft, ggml_backend_meta_buffer_iface, meta_buf_ctx, 0);
    for (int i = 0; i < n_tensors; i++) {
        ggml_tensor * t = tensors[i];
        t->buffer = meta_buf;
        ggml_backend_meta_buffer_init_tensor_impl(meta_buf_ctx->stc_static, t);
        t->data = (void *) 0x2000000000000000; // FIXME
    }
    for (size_t i = 0; i < n_simple_bufts; i++) {
        ggml_context * ctx = meta_buf_ctx->stc_static.ctxs[i].get();
        ggml_backend_buffer_type_t simple_buft = ggml_backend_meta_buft_simple_buft(buft, i);

        // If a ggml_context only has zero-sized tensors, ggml_backend_alloc_ctx_tensors_from_buft returns NULL.
        // For those edge cases, allocate a dummy buffer instead.
        bool any_nonzero_slice = false;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            if (ggml_nelements(t) != 0) {
                any_nonzero_slice = true;
                break;
            }
        }
        if (any_nonzero_slice) {
            meta_buf_ctx->bufs[i].reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, simple_buft));
        } else {
            meta_buf_ctx->bufs[i].reset(ggml_backend_buft_alloc_buffer(simple_buft, 0));
            for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
                t->buffer = meta_buf_ctx->bufs[i].get();
            }
        }
        if (meta_buf_ctx->bufs[i] == nullptr) {
            for (int k = 0; k < n_tensors; k++) {
                tensors[k]->buffer = nullptr;
                tensors[k]->data   = nullptr;
            }
            ggml_backend_buffer_free(meta_buf);
            return nullptr;
        }
        meta_buf->size = std::max(meta_buf->size, ggml_backend_buffer_get_size(meta_buf_ctx->bufs[i].get()));
    }
    return meta_buf;
}

//
// meta backend
//

static ggml_guid_t ggml_backend_meta_guid() {
    static ggml_guid guid = {0xf1, 0x0e, 0x34, 0xcf, 0x9c, 0x6f, 0x43, 0xcb, 0x96, 0x92, 0xbe, 0x8e, 0xbb, 0x71, 0x3f, 0xda};
    return &guid;
}

using ggml_backend_meta_upload_small_fn_t = bool (*)(ggml_backend_t, const void *, ggml_tensor *, size_t);
using ggml_backend_meta_upload_flush_fn_t = void (*)(ggml_backend_t);
using ggml_backend_meta_fill_mask_fn_t    = bool (*)(ggml_backend_t, ggml_tensor *, const int32_t *, int64_t, int64_t);

struct ggml_backend_meta_context {
    struct gather_op {
        bool          active   = false;
        int           node_idx = -1;
        ggml_tensor * meta_src = nullptr;
        uint32_t      nr       = 1;
    };
    struct subgraph_config {
        bool      post_allreduce = false;
        gather_op pre_gather;
    };
    struct cgraph_config {
        ggml_cgraph * cgraph_main = nullptr;
        int           offset      = 0; // Node offset vs. original graph
        // Fused all-reduce epilogue: cgraph_tail skips the first `fuse_skip` nodes of the next subgraph
        // (1 for R10 ADD(residual, partial); 3 for AR_FUSE_NORM ADD -> RMS_NORM -> MUL(gamma)).
        ggml_cgraph * cgraph_tail = nullptr;
        int           fuse_skip   = 0;
        ggml_tensor * ar_next_mm  = nullptr; // opt-in (GGML_CUDA_AR_L2PF=1): first dense MUL_MAT in next subgraph for L2 pre-warm
        bool          has_compute = true;    // false when every node in cgraph_main is empty or has COMPUTE cleared (e.g. other card's DP chunk)

        std::vector<ggml_cgraph *> cgraphs_aux;
    };
    struct backend_config {
        ggml_backend_t backend;

        std::vector<cgraph_config>           cgraphs;
        std::vector<ggml_tensor *>           nodes;
        std::vector<ggml_backend_buffer_ptr> bufs;
        ggml_backend_buffer_ptr              gather_buf;
        std::vector<ggml_tensor *>           gather_tensors;
        std::vector<ggml_tensor *>           gather_srcs;

        ggml_backend_meta_upload_small_fn_t upload_small = nullptr;
        ggml_backend_meta_upload_flush_fn_t upload_flush = nullptr;
        ggml_backend_meta_fill_mask_fn_t    fill_mask    = nullptr;
        ggml_backend_meta_fill_mask_fn_t    nk_fill_mask = nullptr;

        backend_config(ggml_backend_t backend, const size_t n_reduce_steps) : backend(backend) {
            bufs.resize(n_reduce_steps);
        }
    };
    std::string                 name;
    std::vector<backend_config> backend_configs;
    ggml_context_ptr            ctx;
    std::vector<ggml_cgraph *>  cgraphs_aux;
    std::vector<ggml_tensor *>  nodes_aux;
    size_t                      n_reduce_steps;
    int                         max_nnodes    = 0;
    size_t                      max_tmp_size  = 0;
    size_t                      max_subgraphs = 0;
    size_t                      n_subgraphs   = 0;
    size_t                      graph_cache_min_sent = 0;
    uint64_t                    uid           = 0;
    bool                        upload_all_supported = false;
    bool                        upload_logged        = false;
    bool                        fill_mask_logged     = false;
    ggml_backend_dev_t           meta_dev        = nullptr;
    std::vector<subgraph_config> subgraphs;
    ggml_backend_buffer_ptr      gather_host_buf[2];
    std::vector<uint8_t>         gather_host_fallback[2];
    size_t                       max_gather_size = 0;
    size_t                       gather_slot     = 0;

    void *                               comm_ctx       = nullptr;
    ggml_backend_comm_allreduce_tensor_t comm_allreduce = nullptr;
    // INKTSPLIT R10: fused all-reduce + residual add, looked up only with GGML_CUDA_AR_FUSE_ADD=1 (default off)
    ggml_backend_comm_allreduce_add_tensor_t          comm_allreduce_add          = nullptr;
    // Fused BF16 all-reduce + residual add + RMSNorm * gamma, looked up when GGML_CUDA_AR_FUSE_NORM is non-zero (llama sets it for a 1-slot Qwen 3.5 context on -sm tensor unless the user set it; =0 disables)
    ggml_backend_comm_allreduce_add_rms_norm_tensor_t comm_allreduce_add_rms_norm = nullptr;
    // Fused all-reduce for sandwich norms (Gemma), looked up when GGML_CUDA_AR_FUSE_SANDWICH is non-zero (llama sets it for Gemma 4 on -sm tensor unless the user set it; =0 disables)
    ggml_backend_comm_allreduce_sandwich_norm_tensor_t comm_allreduce_sandwich_norm = nullptr;
    typedef bool (*ggml_backend_meta_comm_allreduce_l2pf_fn_t)(
        void * comm_ctx, struct ggml_tensor ** tensors, struct ggml_tensor ** next_mm);
    ggml_backend_meta_comm_allreduce_l2pf_fn_t comm_allreduce_l2pf = nullptr;
    bool ar_fuse_add_requested = false;
    bool ar_fuse_add_disabled  = false;
    // [CONVRING2C] the simple backend's conv ring allocation deps (CUDA: ggml_backend_cuda_conv_ring_alloc_deps), see
    // ggml_backend_meta_graph_optimize
    typedef int (*ggml_backend_meta_conv_ring_deps_fn_t)(struct ggml_cgraph * cgraph, struct ggml_backend_graph_optimize_params * params);
    ggml_backend_meta_conv_ring_deps_fn_t conv_ring_deps = nullptr;
    // [AIGRP2C] the simple backend's AI+ MUL_MAT group reorder (CUDA: ggml_backend_cuda_ai_mmv_group_optimize)
    typedef bool (*ggml_backend_meta_ai_mmv_barrier_fn_t)(const struct ggml_tensor * node, void * user_data);
    typedef int (*ggml_backend_meta_ai_mmv_group_opt_fn_t)(
        struct ggml_cgraph * cgraph, ggml_backend_meta_ai_mmv_barrier_fn_t is_barrier, void * barrier_ud);
    ggml_backend_meta_ai_mmv_group_opt_fn_t ai_mmv_group_opt = nullptr;

    // Whole-window per-card CUDA graph capture (GGML_CUDA_WHOLE_GRAPH=1, default off).
    typedef enum ggml_status (*ggml_backend_meta_wg_eval_fn_t)(void * user_data, bool allow_fuse_norm, bool in_capture);
    typedef void * (*ggml_backend_meta_wg_init_fn_t)(ggml_backend_t * backends, size_t n_backends, void * comm_ctx);
    typedef void   (*ggml_backend_meta_wg_free_fn_t)(void * wg_ctx);
    typedef int    (*ggml_backend_meta_wg_try_compute_fn_t)(
        void * wg_ctx,
        const struct ggml_cgraph * logical_cgraph,
        struct ggml_cgraph * const * const * subgraphs_per_dev,
        const uint8_t * post_allreduce,
        const uint8_t * pre_gather,
        const int * fuse_skip,
        size_t n_subgraphs,
        uint64_t plan_reset_gen,
        uint64_t plan_epoch,
        uint64_t plan_build_gen,
        ggml_backend_meta_wg_eval_fn_t eval_fn,
        void * eval_user_data);
    void *                                 wg_ctx         = nullptr;
    ggml_backend_meta_wg_free_fn_t         wg_free        = nullptr;
    ggml_backend_meta_wg_try_compute_fn_t  wg_try_compute = nullptr;
    uint64_t                               plan_build_gen = 0;
    uint64_t                               plan_build_seq = 0;
    std::vector<std::vector<ggml_cgraph *>> wg_sg_ptrs;
    std::vector<ggml_cgraph * const *>     wg_sg_dev_ptrs;
    std::vector<uint8_t>                   wg_post_ar;
    std::vector<uint8_t>                   wg_pre_gather;
    std::vector<int>                       wg_fuse_skip;

    // [TSP35-PLANCACHE] GGML_META_PLAN_CACHE=N (default 0 = off): keep the subgraph plans of up to N split graphs, keyed by
    // graph UID. The scheduler hands this backend several split graphs per llama graph (and MTP alternates target/verify
    // widths), so the single-entry UID check above misses on every call and the plan is rebuilt each time (HP35 12-11:
    // rebuild_frac 1.000, ~0.4 ms per call). A plan is everything the rebuild writes that the dispatch reads; the cache
    // swaps it in and out of the fields the rebuild and the dispatch already use, so neither path changes. Shared buffers
    // (tmp, gather) are not part of a plan: plans are dropped when the gather buffer moves (gather tensors point into it)
    // or a compute container is reset (the per-card node tensors may be gone).
    struct plan_state {
        struct per_backend {
            std::vector<cgraph_config> cgraphs;
            std::vector<ggml_tensor *> nodes;
            std::vector<ggml_tensor *> gather_tensors;
            std::vector<ggml_tensor *> gather_srcs;
        };
        uint64_t                     uid            = 0;
        uint64_t                     plan_build_gen = 0;
        ggml_context_ptr             ctx;
        std::vector<ggml_cgraph *>   cgraphs_aux;
        std::vector<ggml_tensor *>   nodes_aux;
        int                          max_nnodes    = 0;
        size_t                       max_subgraphs = 0;
        size_t                       n_subgraphs   = 0;
        std::vector<subgraph_config> subgraphs;
        std::vector<per_backend>     be;
        uint64_t                     last_use      = 0;
    };
    int                     plan_cache_n     = -1; // read from the env on first use
    std::vector<plan_state> plan_cache;
    uint64_t                plan_epoch       = 0;  // bumped when the gather buffer is reallocated
    uint64_t                plan_epoch_seen  = 0;
    uint64_t                plan_reset_seen  = 0;
    uint64_t                plan_tick        = 0;
    uint64_t                plan_stats[4]    = {0, 0, 0, 0}; // calls, hits, misses, flushes
    bool                    plan_ab_last_on  = true; // [TSP35-TESTAB] last logged mode

    void plan_swap(plan_state & p) {
        std::swap(p.uid, uid);
        std::swap(p.plan_build_gen, plan_build_gen);
        std::swap(p.ctx, ctx);
        std::swap(p.cgraphs_aux, cgraphs_aux);
        std::swap(p.nodes_aux, nodes_aux);
        std::swap(p.max_nnodes, max_nnodes);
        std::swap(p.max_subgraphs, max_subgraphs);
        std::swap(p.n_subgraphs, n_subgraphs);
        std::swap(p.subgraphs, subgraphs);
        p.be.resize(backend_configs.size());
        for (size_t j = 0; j < backend_configs.size(); j++) {
            std::swap(p.be[j].cgraphs,        backend_configs[j].cgraphs);
            std::swap(p.be[j].nodes,          backend_configs[j].nodes);
            std::swap(p.be[j].gather_tensors, backend_configs[j].gather_tensors);
            std::swap(p.be[j].gather_srcs,    backend_configs[j].gather_srcs);
        }
    }

    // Called before the UID check. On return, uid == cgraph_uid means a valid plan for this graph is loaded (no rebuild);
    // otherwise the loaded plan is free to be rebuilt (the previous plan was stashed in the cache).
    void plan_select(uint64_t cgraph_uid) {
        if (plan_cache_n < 0) {
            const char * v = getenv("GGML_META_PLAN_CACHE");
            if (v != nullptr && v[0] != '\0') {
                plan_cache_n = std::max(0, std::min(256, atoi(v)));
            } else {
                plan_cache_n = (wg_ctx != nullptr) ? 32 : 0;
            }
            if (plan_cache_n > 0) {
                GGML_LOG_INFO("%s: [TSP35-PLANCACHE] subgraph plan cache on, %d entries\n", __func__, plan_cache_n);
            }
            plan_reset_seen = g_ggml_meta_stc_reset_gen.load(std::memory_order_relaxed);
        }
        if (plan_cache_n == 0) {
            return;
        }
        // [TSP35-TESTAB] test-only (GGML_RUNTIME_SWITCH_FILE set): a file value GGML_META_PLAN_CACHE=0 runs the stock single-entry
        // path in the same process; any other value keeps the cache on (its size stays the one read at start). Production
        // never reads the switch.
        static const bool rs_live = [] {
            const char * f = getenv("GGML_RUNTIME_SWITCH_FILE");
            const bool live = f != nullptr && f[0] != '\0';
            if (live) {
                GGML_LOG_INFO("[TSP35-TESTAB] test-only A/B switch live (GGML_RUNTIME_SWITCH_FILE=%s): plan cache on/off per call\n", f);
            }
            return live;
        }();
        const bool ab_on = !rs_live || ggml_rs_get_int("GGML_META_PLAN_CACHE", plan_cache_n) != 0;
        if (rs_live && ab_on != plan_ab_last_on) {
            plan_ab_last_on = ab_on;
            if (ab_on) {
                for (plan_state & p : plan_cache) {
                    p.uid = 0; // the stock path may have rebuilt a plan we also hold: start the cache clean
                }
            }
            GGML_LOG_INFO("[TSP35-TESTAB] plan cache -> %s at call %llu\n", ab_on ? "on" : "off (stock)",
                (unsigned long long) plan_stats[0]);
        }
        if (!ab_on) {
            return;
        }
        plan_stats[0]++;
        const uint64_t reset_gen = g_ggml_meta_stc_reset_gen.load(std::memory_order_relaxed);
        if (reset_gen != plan_reset_seen || plan_epoch != plan_epoch_seen) {
            for (plan_state & p : plan_cache) {
                p.uid = 0; // keep the allocations for reuse, drop the plans
            }
            uid = 0;       // the loaded plan is stale too
            plan_reset_seen = reset_gen;
            plan_epoch_seen = plan_epoch;
            plan_stats[3]++;
        }
        if (cgraph_uid != 0 && cgraph_uid != uid) {
            plan_state * hit  = nullptr;
            plan_state * slot = nullptr; // where the loaded plan goes on a miss: a free entry, else the least recently used
            for (plan_state & p : plan_cache) {
                if (p.uid == cgraph_uid) {
                    hit = &p;
                    break;
                }
                if (slot == nullptr || (slot->uid != 0 && (p.uid == 0 || p.last_use < slot->last_use))) {
                    slot = &p;
                }
            }
            if (hit != nullptr) {
                plan_stats[1]++;
                plan_swap(*hit); // the loaded plan goes where the hit was
                hit->last_use = plan_tick;
            } else {
                plan_stats[2]++;
                if (uid != 0) {
                    if ((int) plan_cache.size() < plan_cache_n && (slot == nullptr || slot->uid != 0)) {
                        plan_cache.emplace_back();
                        slot = &plan_cache.back();
                    }
                    plan_swap(*slot); // stash the loaded plan; take that entry's allocations for the rebuild
                    slot->last_use = plan_tick;
                    uid = 0;
                }
            }
        }
        plan_tick++;
        if (plan_stats[0] % 4000 == 0) {
            GGML_LOG_INFO("[TSP35-PLANCACHE] calls=%llu hits=%llu misses=%llu flushes=%llu entries=%zu\n",
                (unsigned long long) plan_stats[0], (unsigned long long) plan_stats[1], (unsigned long long) plan_stats[2],
                (unsigned long long) plan_stats[3], plan_cache.size());
        }
    }

    ggml_backend_meta_context(ggml_backend_dev_t meta_dev, const char * params) : meta_dev(meta_dev) {
        const size_t n_devs = ggml_backend_meta_dev_n_devs(meta_dev);
        n_reduce_steps = std::ceil(std::log2(n_devs));
        name = "Meta(";
        std::vector<ggml_backend_t> simple_backends;
        backend_configs.reserve(n_devs);
        simple_backends.reserve(n_devs);
        upload_all_supported = n_devs > 0;
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_dev_t simple_dev = ggml_backend_meta_dev_simple_dev(meta_dev, i);
            if (i > 0) {
                name += ",";
            }
            name += ggml_backend_dev_name(simple_dev);
            simple_backends.push_back(ggml_backend_dev_init(simple_dev, params));
            backend_configs.emplace_back(simple_backends.back(), n_reduce_steps);
            auto & bc = backend_configs.back();
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(simple_dev);
            if (reg != nullptr) {
                bc.upload_small = (ggml_backend_meta_upload_small_fn_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_host_small");
                bc.upload_flush = (ggml_backend_meta_upload_flush_fn_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_flush");
                bc.fill_mask = (ggml_backend_meta_fill_mask_fn_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fill_prefix_mask");
                bc.nk_fill_mask = (ggml_backend_meta_fill_mask_fn_t)
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_nk_fill_prefix_mask");
            }
            if (bc.upload_small == nullptr) {
                upload_all_supported = false;
            }
        }
        name += ")";

        // [CONVRING2C / AIGRP2C] only when every simple backend offers the same graph_optimize helper (one backend type)
        for (size_t i = 0; i < n_devs; i++) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[i]));
            auto fn = reg != nullptr ? (ggml_backend_meta_conv_ring_deps_fn_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_conv_ring_alloc_deps") : nullptr;
            auto grp_fn = reg != nullptr ? (ggml_backend_meta_ai_mmv_group_opt_fn_t)
                ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_ai_mmv_group_optimize") : nullptr;
            if (i == 0) {
                conv_ring_deps   = fn;
                ai_mmv_group_opt = grp_fn;
            } else {
                if (fn != conv_ring_deps) {
                    conv_ring_deps = nullptr;
                }
                if (grp_fn != ai_mmv_group_opt) {
                    ai_mmv_group_opt = nullptr;
                }
            }
        }

        if (n_devs > 1) {
            ggml_backend_comm_init_t comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_init");
            if (comm_init != nullptr) {
                comm_ctx = comm_init(simple_backends.data(), simple_backends.size());
            }
        }
        if (comm_ctx != nullptr) {
            comm_allreduce = (ggml_backend_comm_allreduce_tensor_t)
                ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                    ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor");
            GGML_ASSERT(comm_allreduce != nullptr);
            const char * fa = getenv("GGML_CUDA_AR_FUSE_ADD");
            if (n_devs == 2 && fa != nullptr && atoi(fa) != 0) {
                ar_fuse_add_requested = true;
                const char * dis = getenv("GGML_META_DISABLE_AR_FUSE_ADD");
                ar_fuse_add_disabled = dis != nullptr && atoi(dis) != 0;
                if (!ar_fuse_add_disabled) {
                    comm_allreduce_add = (ggml_backend_comm_allreduce_add_tensor_t)
                        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                            ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_add_tensor");
                }
                GGML_LOG_INFO("%s: [INKTSPLIT] R10 fused reduce + residual hook %s\n", __func__,
                    ar_fuse_add_disabled ? "disabled for arch" :
                    comm_allreduce_add   ? "armed" : "not offered by the backend");
            }
            const char * fn = getenv("GGML_CUDA_AR_FUSE_NORM");
            if (n_devs == 2 && fn != nullptr && atoi(fn) != 0) {
                comm_allreduce_add_rms_norm = (ggml_backend_comm_allreduce_add_rms_norm_tensor_t)
                    ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                        ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_add_rms_norm_tensor");
                GGML_LOG_INFO("%s: fused AR+ADD+RMSNorm hook %s\n", __func__,
                    comm_allreduce_add_rms_norm ? "armed" : "not offered by the backend");
            }
            const char * fs = getenv("GGML_CUDA_AR_FUSE_SANDWICH");
            if (n_devs == 2 && fs != nullptr && atoi(fs) != 0) {
                comm_allreduce_sandwich_norm = (ggml_backend_comm_allreduce_sandwich_norm_tensor_t)
                    ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                        ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_sandwich_norm_tensor");
                GGML_LOG_INFO("%s: fused AR sandwich-norm hook %s\n", __func__,
                    comm_allreduce_sandwich_norm ? "armed" : "not offered by the backend");
            }
            const char * l2pf_env = getenv("GGML_CUDA_AR_L2PF");
            if (n_devs == 2 && l2pf_env != nullptr && l2pf_env[0] != '\0') {
                char * end = nullptr;
                const unsigned long long v = strtoull(l2pf_env, &end, 10);
                if (end != l2pf_env && v != 0) {
                    comm_allreduce_l2pf = (ggml_backend_meta_comm_allreduce_l2pf_fn_t)
                        ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(
                            ggml_backend_get_device(simple_backends[0])), "ggml_backend_comm_allreduce_tensor_l2pf");
                    GGML_LOG_INFO("%s: AR_L2PF weight pre-warm hook %s\n", __func__,
                        comm_allreduce_l2pf ? "armed" : "not offered by the backend");
                }
            }
            if (n_devs == 2) {
                ggml_backend_reg_t reg0 = ggml_backend_dev_backend_reg(ggml_backend_get_device(simple_backends[0]));
                if (reg0 != nullptr) {
                    auto wg_init = (ggml_backend_meta_wg_init_fn_t)
                        ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_whole_graph_init");
                    wg_free = (ggml_backend_meta_wg_free_fn_t)
                        ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_whole_graph_free");
                    wg_try_compute = (ggml_backend_meta_wg_try_compute_fn_t)
                        ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_whole_graph_try_compute");
                    if (wg_init != nullptr && wg_free != nullptr && wg_try_compute != nullptr) {
                        wg_ctx = wg_init(simple_backends.data(), simple_backends.size(), comm_ctx);
                    }
                }
            }
        }
    }

    ~ggml_backend_meta_context() {
        if (wg_ctx != nullptr && wg_free != nullptr) {
            wg_free(wg_ctx);
            wg_ctx = nullptr;
        }
        if (comm_ctx != nullptr) {
            ggml_backend_comm_free_t comm_free = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_configs[0].backend)), "ggml_backend_comm_free");
            GGML_ASSERT(comm_free != nullptr);
            comm_free(comm_ctx);
        }
        gather_host_buf[0].reset();
        gather_host_buf[1].reset();
        for (auto & bc : backend_configs) {
            bc.gather_buf.reset();
            ggml_backend_free(bc.backend);
        }
    }
};

static const char * ggml_backend_meta_get_name(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    return backend_ctx->name.c_str();
}

static void ggml_backend_meta_free(ggml_backend_t backend) {
    GGML_ASSERT(ggml_backend_is_meta(backend));
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;
    delete backend_ctx;
    delete backend;
}

static bool ggml_backend_meta_buffer_has_custom_buft(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr || !ggml_backend_buffer_is_meta(buffer) || buffer->buft == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buffer->buft);
    return dev != nullptr && buffer->buft != ggml_backend_dev_buffer_type(dev);
}

static void ggml_backend_meta_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (ggml_backend_meta_buffer_has_custom_buft(tensor->buffer) ||
            (ggml_type_is_exl3_nt(tensor->type) && !ggml_type_is_exl3_mixed(tensor->type))) {
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
        }
        ggml_backend_meta_buffer_set_tensor(tensor->buffer, tensor, data, offset, size);
        return;
    }
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);
    const size_t slab = ggml_backend_meta_slab_rows(tensor);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_set_2d_async(simple_backend, simple_tensor, (const char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_tensor_set_async(
                    ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
            }
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_tensor_set_async(
                        ggml_backend_meta_simple_backend(backend, j), ggml_backend_meta_buffer_simple_tensor(tensor, j), data, offset, size);
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    if (ggml_backend_meta_buffer_has_custom_buft(tensor->buffer) ||
            (ggml_type_is_exl3_nt(tensor->type) && !ggml_type_is_exl3_mixed(tensor->type))) {
        for (size_t j = 0; j < n_backends; j++) {
            ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, j));
        }
        ggml_backend_meta_buffer_get_tensor(tensor->buffer, tensor, data, offset, size);
        return;
    }
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(ggml_is_contiguous(tensor));

    const ggml_backend_meta_split_state split_state = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    GGML_ASSERT(split_state.n_segments == 1);
    GGML_ASSERT(split_state.nr[0]      == 1);
    const size_t slab = ggml_backend_meta_slab_rows(tensor);

    switch (split_state.axis) {
        case GGML_BACKEND_SPLIT_AXIS_0:
        case GGML_BACKEND_SPLIT_AXIS_1:
        case GGML_BACKEND_SPLIT_AXIS_2: {
            // Exploit that tensors are contiguous to splice it with simple tensors as "chunks".
            const size_t chunk_size_full = tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
            GGML_ASSERT(offset % chunk_size_full == 0);
            GGML_ASSERT(size   % chunk_size_full == 0);
            const int64_t i_start =  offset        /chunk_size_full;
            const int64_t i_stop  = (offset + size)/chunk_size_full;
            size_t offset_j = 0;
            for (size_t j = 0; j < n_backends; j++){
                ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                const size_t chunk_size_j = simple_tensor->nb[split_state.axis + 1]*(split_state.axis == GGML_BACKEND_SPLIT_AXIS_0 ? slab : 1);
                if (chunk_size_j == 0) {
                    continue;
                }
                ggml_backend_tensor_get_2d_async(simple_backend, simple_tensor, (char *) data + offset_j, offset, chunk_size_j,
                    i_stop - i_start, chunk_size_j, chunk_size_full);
                offset_j += chunk_size_j;
            }
            GGML_ASSERT(offset_j == chunk_size_full);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_MIRRORED: {
            const size_t dev = (size_t) g_meta_mirrored_read_dev < n_backends ? (size_t) g_meta_mirrored_read_dev : 0;
            ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, dev);
            const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, dev);
            ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
        } break;
        case GGML_BACKEND_SPLIT_AXIS_NONE: {
            for (size_t j = 0; j < n_backends; j++) {
                if (split_state.ne[j] != 0) {
                    ggml_backend_t simple_backend = ggml_backend_meta_simple_backend(backend, j);
                    const ggml_tensor * simple_tensor = ggml_backend_meta_buffer_simple_tensor(tensor, j);
                    ggml_backend_tensor_get_async(simple_backend, simple_tensor, data, offset, size);
                    break;
                }
            }
        } break;
        default: {
            GGML_ABORT("fatal error");
        }
    }
}

static void ggml_backend_meta_synchronize(ggml_backend_t backend) {
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    for (size_t i = 0; i < n_backends; i++) {
        ggml_backend_synchronize(ggml_backend_meta_simple_backend(backend, i));
    }
}

static bool ggml_backend_meta_is_gather_mul_mat(const ggml_tensor * node) {
    return node->op == GGML_OP_MUL_MAT &&
        node->src[0] != nullptr && node->src[1] != nullptr &&
        ggml_backend_buffer_is_meta(node->src[0]->buffer) &&
        ggml_backend_buffer_is_meta(node->src[1]->buffer) &&
        ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
        ggml_backend_meta_get_split_state(node->src[1], /*assume_sync =*/ false).axis == GGML_BACKEND_SPLIT_AXIS_0;
}

// Recover segment repeat layout of a dim-split compute tensor (split_state flattens nr to 1 on compute ops).
static ggml_backend_meta_repeat_info ggml_backend_meta_resolve_split_repeat_info(
        const ggml_tensor * t, std::map<const ggml_tensor *, ggml_backend_meta_repeat_info> & memo) {
    const auto it = memo.find(t);
    if (it != memo.end()) { return it->second; }
    GGML_ASSERT(t != nullptr && t->buffer != nullptr && ggml_backend_buffer_is_meta(t->buffer));
    const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(t, /*assume_sync =*/ true);
    GGML_ASSERT(ss.axis >= 0 && ss.axis < GGML_MAX_DIMS);

    auto make_single = [](uint32_t nr) -> ggml_backend_meta_repeat_info {
        ggml_backend_meta_repeat_info r;
        r.segs[0] = { (int64_t) nr, nr };
        r.n_segs  = 1;
        r.total   = (int64_t) nr;
        r.ok      = nr >= 1;
        return r;
    };

    ggml_backend_meta_repeat_info res;
    if (ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE && t->view_src == nullptr) {
        if (ss.n_segments == 1 && ss.nr[0] >= 1) {
            res = make_single(ss.nr[0]);
        } else if (ss.n_segments > 1 && ss.n_segments <= 16) {
            const size_t n_bufs = ggml_backend_meta_buffer_n_bufs(t->buffer);
            res.n_segs = ss.n_segments;
            res.total  = 0;
            bool valid = true;
            for (size_t s = 0; s < ss.n_segments; s++) {
                int64_t seg_unit = 0;
                for (size_t j = 0; j < n_bufs; j++) {
                    seg_unit += ss.ne[s*n_bufs + j];
                }
                if (ss.nr[s] < 1 || seg_unit <= 0) {
                    valid = false;
                    break;
                }
                const int64_t seg_len = seg_unit * (int64_t) ss.nr[s];
                res.segs[s] = { seg_len, ss.nr[s] };
                res.total += seg_len;
            }
            res.ok = valid && res.total == t->ne[ss.axis];
        }
    } else if (t->op == GGML_OP_GATED_DELTA_NET) {
        res = ggml_backend_meta_resolve_split_repeat_info(t->src[5], memo);
    } else if (t->op == GGML_OP_GDP_NET) {
        res = ggml_backend_meta_resolve_split_repeat_info(t->src[0], memo);
    } else if (t->op == GGML_OP_SSM_CONV) {
        res = ggml_backend_meta_resolve_split_repeat_info(t->src[1], memo);
    } else if (t->op == GGML_OP_FLASH_ATTN_EXT) {
        res = ggml_backend_meta_resolve_split_repeat_info(t->src[0], memo);
    } else if (t->op == GGML_OP_VIEW || (t->op == GGML_OP_NONE && t->view_src != nullptr)) {
        const ggml_tensor * src = t->src[0] != nullptr ? t->src[0] : t->view_src;
        const ggml_backend_meta_repeat_info src_info = ggml_backend_meta_resolve_split_repeat_info(src, memo);
        if (!src_info.ok) {
            res.ok = false;
        } else if (src->op == GGML_OP_GATED_DELTA_NET || (src_info.n_segs == 1 && src_info.segs[0].nr <= 1)) {
            res = src_info;
        } else {
            const ggml_backend_meta_split_state ss_src = ggml_backend_meta_get_split_state(src, /*assume_sync =*/ true);
            GGML_ASSERT(ss_src.axis >= 0 && ss_src.axis < GGML_MAX_DIMS);
            const size_t src_span = (size_t) src->ne[ss_src.axis] * src->nb[ss_src.axis];
            const size_t t_span   = (size_t) t->ne[ss.axis] * t->nb[ss.axis];
            size_t offs = t->view_offs;
            if (ss_src.axis + 1 < GGML_MAX_DIMS && src->nb[ss_src.axis + 1] >= src_span && src->nb[ss_src.axis + 1] > 0) {
                offs %= src->nb[ss_src.axis + 1];
            }
            if (offs == 0 && t_span == src_span) {
                res = src_info;
            } else if (src_info.total > 0 && src_span > 0 && t_span > 0) {
                size_t seg_start = 0;
                for (size_t s = 0; s < src_info.n_segs; s++) {
                    const uint64_t num = (uint64_t) src_span * (uint64_t) src_info.segs[s].len;
                    if (num % (uint64_t) src_info.total != 0) {
                        break;
                    }
                    const size_t seg_bytes = (size_t) (num / (uint64_t) src_info.total);
                    const size_t seg_end   = seg_start + seg_bytes;
                    if (offs >= seg_start && offs <= seg_end && t_span <= seg_end - offs) {
                        const uint32_t nr_s = src_info.segs[s].nr;
                        if (nr_s >= 1 && seg_bytes % nr_s == 0) {
                            const size_t period = seg_bytes / nr_s;
                            if (period > 0 && (offs - seg_start) % period == 0 && t_span % period == 0) {
                                res = make_single((uint32_t) (t_span / period));
                            }
                        }
                        break;
                    }
                    seg_start = seg_end;
                }
            }
        }
    } else if (t->op == GGML_OP_GLU && t->src[1] == nullptr) {
        const ggml_backend_meta_repeat_info src_info = ggml_backend_meta_resolve_split_repeat_info(t->src[0], memo);
        if (src_info.ok && src_info.n_segs == 1 && src_info.segs[0].nr >= 2 && src_info.segs[0].nr % 2 == 0) {
            res = make_single(src_info.segs[0].nr / 2);
        }
    } else {
        auto info_equal = [](const ggml_backend_meta_repeat_info & a, const ggml_backend_meta_repeat_info & b) {
            if (a.n_segs != b.n_segs || a.total != b.total) { return false; }
            for (size_t s = 0; s < a.n_segs; s++) {
                if (a.segs[s].len != b.segs[s].len || a.segs[s].nr != b.segs[s].nr) { return false; }
            }
            return true;
        };
        bool have = false;
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * src = t->src[s];
            if (src == nullptr || src == t || !ggml_backend_buffer_is_meta(src->buffer)) { continue; }
            const ggml_backend_meta_split_state ss_s = ggml_backend_meta_get_split_state(src, /*assume_sync =*/ true);
            if (ss_s.axis < 0 || ss_s.axis >= GGML_MAX_DIMS) { continue; }
            const ggml_backend_meta_repeat_info r = ggml_backend_meta_resolve_split_repeat_info(src, memo);
            if (!r.ok) {
                res.ok = false;
                have = true;
                break;
            }
            if (!have) {
                res = r;
                have = true;
            } else if (!info_equal(res, r)) {
                res.ok = false;
                break;
            }
        }
    }
    memo[t] = res;
    return res;
}

static uint32_t ggml_backend_meta_resolve_split_repeat(
        const ggml_tensor * t, std::map<const ggml_tensor *, ggml_backend_meta_repeat_info> & memo) {
    const ggml_backend_meta_repeat_info info = ggml_backend_meta_resolve_split_repeat_info(t, memo);
    if (info.ok && info.n_segs == 1 && info.segs[0].nr >= 1) {
        return info.segs[0].nr;
    }
    GGML_LOG_WARN("%s: could not resolve single-segment split repeat for %s (op=%s, ok=%d, n_segs=%zu), falling back to nr=1\n",
        __func__, t->name, ggml_op_name(t->op), (int) info.ok, info.n_segs);
    return 1;
}

// GGML_CUDA_AR_FUSE_SANDWICH: match sandwich norms (Gemma) at the start of the subgraph after a reduce of P = nodes[i_first - 1]:
//   RMS_NORM(P) -> MUL(gamma_post) -> ADD(X) [-> MUL(out_scale, 1 element)] -> RMS_NORM -> MUL(gamma_pre)
// Returns how many leading nodes the fused reduce computes (5, or 6 with out_scale), 0 if no match. Only the ADD
// (or out_scale MUL) result and the last MUL are written by the fused kernel, so every other matched node must
// have no other consumer and must not be a graph output.
static int ggml_backend_meta_sandwich_skip(ggml_backend_meta_context * ctx, ggml_cgraph * cgraph,
        const int i_first, const int i_stop_next, const bool next_post_allreduce) {
    const int i_last = i_first - 1;
    if (i_first + 5 > i_stop_next) {
        return 0;
    }
    auto inner = [&](int i) { // node whose result only the next node consumes; no view/in-place op whose side effect skipping would drop
        ggml_tensor * t = cgraph->nodes[i];
        return ggml_node_get_use_count(cgraph, i) == 1 && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && t->view_src == nullptr;
    };
    auto mirrored = [](ggml_tensor * t) {
        return t != nullptr && ggml_backend_meta_get_split_state(t, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    };
    auto src_idx = [](ggml_tensor * t, ggml_tensor * in) { return t->src[0] == in ? 0 : t->src[1] == in ? 1 : -1; };

    ggml_tensor * p    = cgraph->nodes[i_last];
    ggml_tensor * rms1 = cgraph->nodes[i_first];
    ggml_tensor * mul1 = cgraph->nodes[i_first + 1];
    ggml_tensor * add  = cgraph->nodes[i_first + 2];
    if (!inner(i_last) || !ggml_backend_buffer_is_meta(p->buffer) ||
            ggml_backend_meta_get_split_state(p, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
        return 0;
    }
    if (rms1->op != GGML_OP_RMS_NORM || rms1->src[0] != p || !inner(i_first) || !mirrored(rms1)) {
        return 0;
    }
    const int k1 = mul1->op == GGML_OP_MUL ? src_idx(mul1, rms1) : -1;
    if (k1 < 0 || !inner(i_first + 1) || !mirrored(mul1) || !mirrored(mul1->src[k1 ^ 1]) || mul1->src[k1 ^ 1] == rms1) {
        return 0;
    }
    const int ka = add->op == GGML_OP_ADD ? src_idx(add, mul1) : -1;
    if (ka < 0 || add->src[ka ^ 1] == mul1 || !mirrored(add) || !mirrored(add->src[ka ^ 1]) ||
            !ggml_backend_buffer_is_meta(add->buffer)) {
        return 0;
    }
    int j = i_first + 3;
    int ks = -1;
    ggml_tensor * res = add;
    {
        ggml_tensor * ms = cgraph->nodes[j];
        ks = ms->op == GGML_OP_MUL ? src_idx(ms, add) : -1;
        if (ks >= 0 && ms->src[ks ^ 1] != add && ms->src[ks ^ 1] != nullptr && ggml_nelements(ms->src[ks ^ 1]) == 1 &&
                mirrored(ms) && mirrored(ms->src[ks ^ 1]) && inner(i_first + 2)) {
            res = ms;
            j++;
        } else {
            ks = -1;
        }
    }
    if (j + 2 > i_stop_next) {
        return 0;
    }
    ggml_tensor * rms2 = cgraph->nodes[j];
    ggml_tensor * mul2 = cgraph->nodes[j + 1];
    if (rms2->op != GGML_OP_RMS_NORM || rms2->src[0] != res || !inner(j) || !mirrored(rms2)) {
        return 0;
    }
    const int k2 = mul2->op == GGML_OP_MUL ? src_idx(mul2, rms2) : -1;
    if (k2 < 0 || mul2->src[k2 ^ 1] == rms2 || !mirrored(mul2) || !mirrored(mul2->src[k2 ^ 1]) ||
            !ggml_backend_buffer_is_meta(mul2->buffer)) {
        return 0;
    }
    const int skip = j + 2 - i_first;
    // the reduce at the end of the next subgraph needs that subgraph's last node computed
    if (i_stop_next - i_first == skip && next_post_allreduce) {
        return 0;
    }
    // the per-device graphs must have the same links
    for (size_t d = 0; d < 2; d++) {
        ggml_tensor ** n = ctx->backend_configs[d].nodes.data();
        const int js = i_first + 3;
        if (n[i_first]->src[0] != n[i_last] || n[i_first + 1]->src[k1] != n[i_first] || n[i_first + 1]->src[k1 ^ 1] == nullptr ||
                n[i_first + 2]->src[ka] != n[i_first + 1] || n[i_first + 2]->src[ka ^ 1] == nullptr ||
                (ks >= 0 && (n[js]->src[ks] != n[i_first + 2] || n[js]->src[ks ^ 1] == nullptr)) ||
                n[j]->src[0] != n[j - 1] || n[j + 1]->src[k2] != n[j] || n[j + 1]->src[k2 ^ 1] == nullptr) {
            return 0;
        }
    }
    return skip;
}

static enum ggml_status ggml_backend_meta_graph_compute(ggml_backend_t backend, struct ggml_cgraph * cgraph) {
    GGML_ASSERT(cgraph->grads == nullptr);
    const size_t n_backends = ggml_backend_meta_n_backends(backend);
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) backend->context;

    backend_ctx->plan_select(cgraph->uid); // [TSP35-PLANCACHE] no-op unless GGML_META_PLAN_CACHE is set

    // If the previous cgraph had a defined UID it can be used to skip rebuilding the subgraphs per simple backend.
    const bool needs_rebuild = (cgraph->uid == 0) || (cgraph->uid != backend_ctx->uid);

    bool max_nnodes_raised = false;
    if (cgraph->n_nodes > backend_ctx->max_nnodes) {
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            bcj.nodes.resize(cgraph->n_nodes);
            bcj.cgraphs.resize(cgraph->n_nodes);
            bcj.gather_srcs.resize(cgraph->n_nodes);
        }
        backend_ctx->subgraphs.resize(cgraph->n_nodes);
        backend_ctx->max_nnodes = cgraph->n_nodes;
        max_nnodes_raised = true;
        assert(needs_rebuild);
    }

    if (needs_rebuild) {
        std::set<ggml_backend_buffer_t> used_buffers;
        for (int i = 0; i < cgraph->n_leafs; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->leafs[i]->buffer)) {
                used_buffers.emplace(cgraph->leafs[i]->buffer);
            }
        }
        for (int i = 0; i < cgraph->n_nodes; i++) {
            if (ggml_backend_buffer_is_meta(cgraph->nodes[i]->buffer)) {
                used_buffers.emplace(cgraph->nodes[i]->buffer);
            }
        }
        for (ggml_backend_buffer_t buf : used_buffers) {
            ggml_backend_meta_buffer_context * buf_ctx = (ggml_backend_meta_buffer_context *) buf->context;
            buf_ctx->stc_compute_index_next = buf_ctx->stc_compute_index ^ 1;
            // defer the reset to the next allocation into that container: a second context (MTP draft)
            // may still reuse graphs registered there
            buf_ctx->stc_compute_dirty[buf_ctx->stc_compute_index_next] = true;
        }
        size_t n_subgraphs     = 0;
        size_t max_tmp_size    = 0;
        size_t max_gather_size = 0;

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (!ggml_backend_buffer_is_meta(node->buffer)) {
                    // [TAG_META_HOST_VIEWS]
                    GGML_ASSERT(ggml_backend_meta_is_host_view(node));

                    // keep the node as is, mapping it to a simple tensor is not possible
                    bcj.nodes[i] = node;
                    continue;
                }
                bcj.nodes[i] = ggml_backend_meta_buffer_simple_tensor(node, j);
                GGML_ASSERT(bcj.nodes[i]);
            }
        }

        {
            // For MoE models it may make sense to delay the AllReduce in order to reduce I/O:
            auto get_i_delayed_branch = [&](const int i) -> int {
                int id = i; // i_delayed
                int idr = i; // i_delayed return, last safe return value

                ggml_tensor * node = cgraph->nodes[id];
                int32_t n_used = ggml_node_get_use_count(cgraph, id);

                // Skip MIRRORED nodes that don't consume node
                auto skip_unrelated = [&]() {
                    while (id + 1 < cgraph->n_nodes) {
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            break;
                        }
                        bool safe = true;
                        for (int s = 0; s < GGML_MAX_SRC; s++) {
                            if (next->src[s] == nullptr) {
                                continue;
                            }
                            if (next->src[s] == node) {
                                safe = false;
                                break;
                            }
                            if (ggml_backend_meta_get_split_state(next->src[s], false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                                safe = false;
                                break;
                            }
                        }
                        if (!safe) {
                            break;
                        }
                        id++;
                    }
                };

                // Chain of MULs with MIRRORED src[1], returns false at the end of the graph
                auto absorb_muls = [&]() -> bool {
                    while (true) {
                        skip_unrelated();
                        if (id + 1 >= cgraph->n_nodes) {
                            return false;
                        }
                        ggml_tensor * next = cgraph->nodes[id+1];
                        if (next->op == GGML_OP_MUL && next->src[0] == node &&
                                ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                            node = next;
                            id++;
                            idr = id;
                            n_used = ggml_node_get_use_count(cgraph, id);
                        } else {
                            return true;
                        }
                    }
                };

                // MULs before the PARTIAL bias (e.g. a per-expert weight scale): sum_j(s*p_j + b/n) == s*sum_j(p_j) + b
                if (!absorb_muls()) {
                    return idr;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op == GGML_OP_ADD_ID && next->src[0] == node &&
                            ggml_backend_meta_get_split_state(next->src[1], false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                            ggml_backend_meta_get_split_state(next->src[2], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        node = next;
                        id++;
                        idr = id;
                        n_used = ggml_node_get_use_count(cgraph, id);
                    }
                }
                if (!absorb_muls()) {
                    return idr;
                }

                // [INKTSPLIT] LLAMA_INK_TSPLIT=1 (default off): decode / verify widths sum the weighted experts with
                // PERMUTE -> CONT -> SUM_ROWS, which is linear in the partial node, so the reduce moves behind the sum:
                // [n_embd, n_tokens] on the wire instead of [n_embd, n_expert_used, n_tokens]. Flag-held because it
                // changes the order of the cross-card sum for every MoE architecture (the prompt-width view/add tree
                // below already does the same).
                // INKTSPLIT R15: set by llama only for Inkling 2 under LLAMA_INK_TSPLIT=1 (llm_arch_supports_sm_tensor), so other MoE
                // architectures keep the stock reduce order even with the lane flag set
                static const bool delay_sum_rows = [] { const char * e = getenv("GGML_META_DELAY_SUM_ROWS"); return e && atoi(e) != 0; }();
                if (delay_sum_rows && n_used == 1 && id + 3 < cgraph->n_nodes) {
                    const ggml_tensor * perm = cgraph->nodes[id+1];
                    const ggml_tensor * cont = cgraph->nodes[id+2];
                    const ggml_tensor * sum  = cgraph->nodes[id+3];
                    if (perm->op == GGML_OP_PERMUTE  && perm->src[0] == node && ggml_node_get_use_count(cgraph, id+1) == 1 &&
                        cont->op == GGML_OP_CONT     && cont->src[0] == perm && ggml_node_get_use_count(cgraph, id+2) == 1 &&
                        sum->op  == GGML_OP_SUM_ROWS && sum->src[0]  == cont) {
                        return id + 3;
                    }
                }

                if (n_used != node->ne[1] || id + 2*n_used-1 >= cgraph->n_nodes) {
                    return idr;
                }
                for (int32_t k = 0; k < n_used; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_VIEW || next->view_src != node || next->view_offs != k*node->nb[1] ||
                            next->ne[0] != node->ne[0] || next->ne[1] != node->ne[2] || next->nb[1] != node->nb[2] ||
                            ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id - (n_used-1)] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                for (int32_t k = 0; k < n_used - 2; k++) {
                    ggml_tensor * next = cgraph->nodes[id+1];
                    if (next->op != GGML_OP_ADD || next->src[0] != cgraph->nodes[id] ||
                            next->src[1] != cgraph->nodes[id - (n_used-2)] || ggml_node_get_use_count(cgraph, id+1) != 1) {
                        return idr;
                    }
                    id++;
                }
                idr = id;
                return idr;
            };

            // AllReduce(a) + AllReduce(b) == AllReduce(a + b) for independent partial branches.
            auto get_i_delayed = [&](const int i) -> int {
                const int i_delayed = get_i_delayed_branch(i);
                ggml_tensor * node = cgraph->nodes[i_delayed];

                if (ggml_node_get_use_count(cgraph, i_delayed) != 1) {
                    return i_delayed;
                }

                for (int id = i_delayed + 1; id < cgraph->n_nodes; id++) {
                    ggml_tensor * next = cgraph->nodes[id];
                    if (next->view_src == node) {
                        return i_delayed;
                    }
                    for (int s = 0; s < GGML_MAX_SRC; s++) {
                        if (next->src[s] == node) {
                            return i_delayed;
                        }
                    }

                    if (next->view_src != nullptr && next->view_src->op == GGML_OP_NONE &&
                            !ggml_backend_buffer_is_meta(next->view_src->buffer) &&
                            ggml_backend_buffer_is_host(next->view_src->buffer)) {
                        continue;
                    }
                    if (n_backends > 1 && ggml_backend_meta_is_gather_mul_mat(next)) {
                        return i_delayed;
                    }
                    if (ggml_backend_meta_get_split_state(next, false).axis != GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                        continue;
                    }

                    const int i_other = id;
                    const int i_other_delayed = get_i_delayed_branch(i_other);
                    ggml_tensor * other = cgraph->nodes[i_other_delayed];
                    if (ggml_node_get_use_count(cgraph, i_other_delayed) != 1 || i_other_delayed + 1 >= cgraph->n_nodes) {
                        return i_delayed;
                    }

                    ggml_tensor * sum = cgraph->nodes[i_other_delayed + 1];
                    if (sum->op != GGML_OP_ADD ||
                            !ggml_are_same_shape(node, other) || node->type != other->type || sum->type != node->type ||
                            !((sum->src[0] == node && sum->src[1] == other) ||
                              (sum->src[0] == other && sum->src[1] == node)) ||
                            ggml_backend_meta_get_split_state(sum, false).axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        return i_delayed;
                    }

                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        const bool compute       = bcj.nodes[i]->flags       & GGML_TENSOR_FLAG_COMPUTE;
                        const bool compute_other = bcj.nodes[i_other]->flags & GGML_TENSOR_FLAG_COMPUTE;
                        if (compute != compute_other) {
                            return i_delayed;
                        }
                    }
                    return i_other_delayed + 1;
                }
                return i_delayed;
            };

            std::map<const ggml_tensor *, ggml_backend_meta_repeat_info> repeat_memo;
            int i_start = 0;
            if (cgraph->n_nodes > 0) {
                backend_ctx->subgraphs[0] = {};
            }
            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                const bool is_host_view = node->view_src != nullptr && node->view_src->op == GGML_OP_NONE &&
                        !ggml_backend_buffer_is_meta(node->view_src->buffer) &&
                        ggml_backend_buffer_is_host(node->view_src->buffer);
                if (!is_host_view && n_backends > 1 && ggml_backend_meta_is_gather_mul_mat(node)) {
                    GGML_ASSERT(ggml_is_contiguous(node->src[1]));
                    max_gather_size = std::max(max_gather_size, ggml_nbytes(node->src[1]));
                    if (i > i_start) {
                        for (size_t j = 0; j < n_backends; j++) {
                            backend_ctx->backend_configs[j].cgraphs[n_subgraphs].offset = i_start;
                        }
                        backend_ctx->subgraphs[n_subgraphs].post_allreduce = false;
                        n_subgraphs++;
                        backend_ctx->subgraphs[n_subgraphs] = {};
                        i_start = i;
                    }
                    const uint32_t nr = ggml_backend_meta_resolve_split_repeat(node->src[1], repeat_memo);
                    backend_ctx->subgraphs[n_subgraphs].pre_gather = { true, i, node->src[1], nr };
                }
                const ggml_backend_meta_split_state split_state = is_host_view
                    ? ggml_backend_meta_split_state{ GGML_BACKEND_SPLIT_AXIS_NONE, {0}, {1}, 1 }
                    : ggml_backend_meta_get_split_state(node, /*assume_sync =*/ false);
                if (split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL) {
                    max_tmp_size = std::max(max_tmp_size, ggml_nbytes(node));
                }
                // [HYDRA] a chunk break of the data-parallel block: a SCALE(x, 1.0) node named hydra_brk-* is a subgraph boundary without an all-reduce
                // (llama-hydra.cpp build_hydra_block cuts the block into chunks so the cards' CUDA graphs launch in turn)
                const bool hydra_brk = node->op == GGML_OP_SCALE && strncmp(node->name, "hydra_brk", 9) == 0;
                const bool new_subgraph = i + 1 == cgraph->n_nodes || split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL || hydra_brk;
                if (!new_subgraph) {
                    continue;
                }

                const int i_delayed = split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL ? get_i_delayed(i) : i;

                // If we can delay the AllReduce we need to consider the interaction with zero-sized tensor slices.
                // A backend with such a slice would normally have valid data after participating in the AllReduce with a node that has
                //     its compute flag disabled and thus gets its data zeroed out.
                // If the AllReduce is delayed then the nodes until that point also need to have their compute flag disabled.
                if (i_delayed > i) {
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        if ((bcj.nodes[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                            for (int ii = i + 1; ii <= i_delayed; ii++) {
                                bcj.nodes[ii]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
                            }
                        }
                    }
                }

                i = i_delayed;

                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[n_subgraphs].offset = i_start;
                }
                backend_ctx->subgraphs[n_subgraphs].post_allreduce =
                    split_state.axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL && i + 1 < cgraph->n_nodes;
                n_subgraphs++;
                if (n_subgraphs < backend_ctx->subgraphs.size()) {
                    backend_ctx->subgraphs[n_subgraphs] = {};
                }
                i_start = i + 1;
            }
            GGML_ASSERT(i_start == cgraph->n_nodes);
        }

        backend_ctx->uid            = cgraph->uid;
        backend_ctx->n_subgraphs    = n_subgraphs;
        backend_ctx->plan_build_gen = ++backend_ctx->plan_build_seq;

        if (n_subgraphs > 1) {
            // Under -sm tensor each token executes ~n_subgraphs subgraphs per GPU across decode/verify
            // shapes (27B has 226 distinct graphs vs the default 64). Raise the CUDA graph cache floor
            // automatically so hot per-token subgraphs fit, while capping it on tight VRAM (< 4 GiB free)
            // so CUDA driver graph allocations do not crowd 24 GB headroom (explicit GGML_CUDA_GRAPH_MAX still overrides).
            size_t min_free_mib = SIZE_MAX;
            for (size_t j = 0; j < n_backends; j++) {
                ggml_backend_dev_t simple_dev = ggml_backend_get_device(backend_ctx->backend_configs[j].backend);
                if (simple_dev != nullptr && ggml_backend_dev_type(simple_dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    size_t f = 0, t = 0;
                    ggml_backend_dev_memory(simple_dev, &f, &t);
                    if (t > 0) {
                        min_free_mib = std::min<size_t>(min_free_mib, f >> 20);
                    }
                }
            }
            const size_t want_graphs =
                    (min_free_mib < 4096) ? std::min<size_t>(256, std::max<size_t>(192, 2 * n_subgraphs)) :
                                            std::min<size_t>(2048, std::max<size_t>(1024, 4 * n_subgraphs));
            if (want_graphs > backend_ctx->graph_cache_min_sent) {
                typedef void (*set_graph_cache_min_t)(ggml_backend_t, size_t);
                for (size_t j = 0; j < n_backends; j++) {
                    ggml_backend_t simple_be = backend_ctx->backend_configs[j].backend;
                    ggml_backend_dev_t simple_dev = ggml_backend_get_device(simple_be);
                    ggml_backend_reg_t simple_reg = simple_dev ? ggml_backend_dev_backend_reg(simple_dev) : nullptr;
                    if (simple_reg != nullptr) {
                        auto fn = (set_graph_cache_min_t) ggml_backend_reg_get_proc_address(
                            simple_reg, "ggml_backend_cuda_set_graph_cache_min");
                        if (fn != nullptr) {
                            fn(simple_be, want_graphs);
                        }
                    }
                }
                backend_ctx->graph_cache_min_sent = want_graphs;
            }
        }

        if (max_tmp_size > backend_ctx->max_tmp_size) {
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                for (size_t i = 0; i < backend_ctx->n_reduce_steps; i++) {
                    bcj.bufs[i].reset(ggml_backend_alloc_buffer(bcj.backend, max_tmp_size));
                }
            }
            backend_ctx->max_tmp_size = max_tmp_size;
        }

        if (max_gather_size > backend_ctx->max_gather_size) {
            if (backend_ctx->max_gather_size > 0) {
                ggml_backend_meta_synchronize(backend);
            }
            ggml_backend_buffer_type_t host_buft = ggml_backend_meta_device_get_host_buffer_type(backend_ctx->meta_dev);
            for (int s = 0; s < 2; s++) {
                backend_ctx->gather_host_buf[s].reset(
                    host_buft != nullptr ? ggml_backend_buft_alloc_buffer(host_buft, max_gather_size) : nullptr);
                if (backend_ctx->gather_host_buf[s] == nullptr) {
                    backend_ctx->gather_host_fallback[s].resize(max_gather_size);
                } else {
                    backend_ctx->gather_host_fallback[s].clear();
                }
            }
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                bcj.gather_buf.reset(ggml_backend_alloc_buffer(bcj.backend, max_gather_size));
                GGML_ASSERT(bcj.gather_buf != nullptr);
            }
            backend_ctx->max_gather_size = max_gather_size;
            backend_ctx->plan_epoch++; // [TSP35-PLANCACHE] cached plans' gather tensors point into the old buffers
        }

        if (max_nnodes_raised || n_subgraphs > backend_ctx->max_subgraphs) {
            backend_ctx->max_subgraphs = std::max(backend_ctx->max_subgraphs, n_subgraphs);
            const size_t n_nodes_per_device = 3 * backend_ctx->n_reduce_steps; // tmp + ADD (+zeroing) graph per step and device
            const size_t n_cgraphs_per_device = 2 * backend_ctx->n_reduce_steps; // ADD ( + zeroing) graph per step and device
            const bool   need_tail_cgraph = backend_ctx->comm_allreduce_add != nullptr || backend_ctx->comm_allreduce_add_rms_norm != nullptr ||
                                            backend_ctx->comm_allreduce_sandwich_norm != nullptr;
            const size_t n_main_graphs = need_tail_cgraph ? 2 : 1; // + cgraph_tail per subgraph when fused reduce is armed
            const size_t mem_per_device_graphs_main = n_main_graphs*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(backend_ctx->max_nnodes, cgraph->grads);
            const size_t mem_per_device_graphs_aux = n_cgraphs_per_device*backend_ctx->max_subgraphs*ggml_graph_overhead_custom(1, cgraph->grads);
            const size_t mem_per_device_nodes_aux = n_nodes_per_device*backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const size_t mem_per_device_nodes_gather = backend_ctx->max_subgraphs*ggml_tensor_overhead();
            const ggml_init_params params = {
                /*.mem_size   =*/ n_backends * (mem_per_device_graphs_main + mem_per_device_graphs_aux + mem_per_device_nodes_aux + mem_per_device_nodes_gather),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            backend_ctx->ctx.reset(ggml_init(params));
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                bcj.gather_tensors.resize(backend_ctx->max_subgraphs);
                for (size_t i = 0; i < backend_ctx->max_subgraphs; i++) {
                    bcj.cgraphs[i].cgraph_main = ggml_new_graph_custom(backend_ctx->ctx.get(), backend_ctx->max_nnodes, /*grads =*/ false);
                    bcj.cgraphs[i].cgraph_tail = need_tail_cgraph ?
                        ggml_new_graph_custom(backend_ctx->ctx.get(), backend_ctx->max_nnodes, /*grads =*/ false) : nullptr;
                    bcj.gather_tensors[i]      = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
                }
            }
            backend_ctx->cgraphs_aux.resize(n_backends*n_cgraphs_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->cgraphs_aux.size(); k++) {
                backend_ctx->cgraphs_aux[k] = ggml_new_graph_custom(backend_ctx->ctx.get(), 1, cgraph->grads);
            }
            backend_ctx->nodes_aux.resize(n_backends*n_nodes_per_device*backend_ctx->max_subgraphs);
            for (size_t k = 0; k < backend_ctx->nodes_aux.size(); k++) {
                backend_ctx->nodes_aux[k] = ggml_new_tensor_1d(backend_ctx->ctx.get(), GGML_TYPE_F32, 1);
            }
        }

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                const auto & g = backend_ctx->subgraphs[i_graph].pre_gather;
                if (g.active) {
                    bcj.gather_srcs[i_graph] = ggml_backend_meta_buffer_simple_tensor(g.meta_src, j);
                    ggml_tensor * gt = bcj.gather_tensors[i_graph];
                    memset(gt, 0, sizeof(ggml_tensor));
                    gt->op     = GGML_OP_NONE;
                    gt->type   = g.meta_src->type;
                    gt->buffer = bcj.gather_buf.get();
                    gt->data   = bcj.gather_buf != nullptr ? ggml_backend_buffer_get_base(bcj.gather_buf.get()) : nullptr;
                    for (int d = 0; d < GGML_MAX_DIMS; d++) {
                        gt->ne[d] = g.meta_src->ne[d];
                        gt->nb[d] = g.meta_src->nb[d];
                    }
                    ggml_set_name(gt, g.meta_src->name);
                }
                ggml_cgraph * cgraph_ij = bcj.cgraphs[i_graph].cgraph_main;
                const size_t i_node_start = bcj.cgraphs[i_graph].offset;
                const size_t i_node_stop = i_graph + 1 < n_subgraphs ? bcj.cgraphs[i_graph + 1].offset : cgraph->n_nodes;
                cgraph_ij->n_nodes = i_node_stop - i_node_start;
                ggml_hash_set_reset(&cgraph_ij->visited_hash_set);
                bool has_compute = false;
                for (size_t i_node = i_node_start; i_node < i_node_stop; i_node++) {
                    ggml_tensor * node_ij = bcj.nodes[i_node];
                    if ((node_ij->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 && !ggml_op_is_empty(node_ij->op)) {
                        has_compute = true;
                    }
                    cgraph_ij->nodes[i_node - i_node_start] = node_ij;
                    const size_t hash_pos_orig = ggml_hash_find(&cgraph->visited_hash_set, cgraph->nodes[i_node]);
                    const size_t hash_pos_ij = ggml_hash_insert(&cgraph_ij->visited_hash_set, node_ij);
                    cgraph_ij->use_counts[hash_pos_ij] = cgraph->use_counts[hash_pos_orig];
                }
                bcj.cgraphs[i_graph].has_compute = has_compute;
                cgraph_ij->uid = ggml_graph_next_uid();
            }
        }

        // Mark subgraph boundaries where the reduced partial P (last node of subgraph i) feeds only the
        // first node of subgraph i+1:
        //   - fuse_skip == 3 (AR_FUSE_NORM): ADD(X, P) -> RMS_NORM(add) -> MUL(rms, gamma)
        //   - fuse_skip == 1 (R10 FUSE_ADD): ADD(X, P) only
        // When fused, subgraph i+1 runs from cgraph_tail (skipping the fused prefix nodes).
        if (backend_ctx->comm_allreduce_add || backend_ctx->comm_allreduce_add_rms_norm || backend_ctx->comm_allreduce_sandwich_norm) {
            int n_fusable_add  = 0;
            int n_fusable_norm = 0;
            int n_fusable_sw   = 0;
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                int fuse_skip = 0;
                if (i_graph + 1 < n_subgraphs && n_backends == 2 &&
                        backend_ctx->subgraphs[i_graph].post_allreduce &&
                        !backend_ctx->subgraphs[i_graph + 1].pre_gather.active) {
                    const int i_first     = backend_ctx->backend_configs[0].cgraphs[i_graph + 1].offset;
                    const int i_last      = i_first - 1;
                    const int i_stop_next = i_first + backend_ctx->backend_configs[0].cgraphs[i_graph + 1].cgraph_main->n_nodes;
                    ggml_tensor * p   = cgraph->nodes[i_last];
                    ggml_tensor * add = cgraph->nodes[i_first];
                    const int k_p = add->op == GGML_OP_ADD ? (add->src[0] == p ? 0 : add->src[1] == p ? 1 : -1) : -1;
                    bool add_ok = k_p >= 0 && add->src[k_p ^ 1] != p &&
                        ggml_backend_buffer_is_meta(add->buffer) && ggml_backend_buffer_is_meta(p->buffer) &&
                        ggml_node_get_use_count(cgraph, i_last) == 1 && (p->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_backend_meta_get_split_state(p, false).axis == GGML_BACKEND_SPLIT_AXIS_PARTIAL &&
                        ggml_backend_meta_get_split_state(add->src[k_p ^ 1], false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                        ggml_backend_meta_get_split_state(add, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
                    for (size_t j = 0; add_ok && j < 2; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        add_ok = bcj.nodes[i_first]->src[k_p] == bcj.nodes[i_last] &&
                                 bcj.nodes[i_first]->src[k_p ^ 1] != nullptr;
                    }
                    if (add_ok && backend_ctx->comm_allreduce_add_rms_norm && i_first + 2 < i_stop_next) {
                        ggml_tensor * rms = cgraph->nodes[i_first + 1];
                        ggml_tensor * mul = cgraph->nodes[i_first + 2];
                        const int k_r = mul->op == GGML_OP_MUL ? (mul->src[0] == rms ? 0 : mul->src[1] == rms ? 1 : -1) : -1;
                        ggml_tensor * gamma = k_r >= 0 ? mul->src[k_r ^ 1] : nullptr;
                        bool norm_ok =
                            rms->op == GGML_OP_RMS_NORM && rms->src[0] == add &&
                            ggml_node_get_use_count(cgraph, i_first + 1) == 1 &&
                            (rms->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                            ggml_backend_buffer_is_meta(rms->buffer) &&
                            ggml_backend_meta_get_split_state(rms, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                            k_r >= 0 && gamma != nullptr && gamma != rms &&
                            ggml_backend_buffer_is_meta(mul->buffer) &&
                            ggml_backend_meta_get_split_state(mul, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                            ggml_backend_meta_get_split_state(gamma, false).axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED &&
                            !(i_stop_next - i_first == 3 && backend_ctx->subgraphs[i_graph + 1].post_allreduce);
                        for (size_t j = 0; norm_ok && j < 2; j++) {
                            auto & bcj = backend_ctx->backend_configs[j];
                            norm_ok = bcj.nodes[i_first + 1]->src[0] == bcj.nodes[i_first] &&
                                      bcj.nodes[i_first + 2]->src[k_r] == bcj.nodes[i_first + 1] &&
                                      bcj.nodes[i_first + 2]->src[k_r ^ 1] != nullptr;
                        }
                        if (norm_ok) {
                            fuse_skip = 3;
                        }
                    }
                    if (fuse_skip == 0 && add_ok && backend_ctx->comm_allreduce_add) {
                        fuse_skip = 1;
                    }
                    if (fuse_skip == 0 && backend_ctx->comm_allreduce_sandwich_norm) {
                        fuse_skip = ggml_backend_meta_sandwich_skip(backend_ctx, cgraph, i_first, i_stop_next,
                            backend_ctx->subgraphs[i_graph + 1].post_allreduce);
                    }
                }
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[i_graph].fuse_skip = fuse_skip;
                    if (i_graph == 0) {
                        continue;
                    }
                    ggml_cgraph * cgraph_main = bcj.cgraphs[i_graph].cgraph_main;
                    ggml_cgraph * cgraph_tail = bcj.cgraphs[i_graph].cgraph_tail;
                    cgraph_tail->n_nodes = 0;
                    ggml_hash_set_reset(&cgraph_tail->visited_hash_set);
                    const int prev_skip = bcj.cgraphs[i_graph - 1].fuse_skip;
                    if (prev_skip <= 0) {
                        continue;
                    }
                    for (int k = prev_skip; k < cgraph_main->n_nodes; k++) {
                        ggml_tensor * node_ij = cgraph_main->nodes[k];
                        cgraph_tail->nodes[cgraph_tail->n_nodes++] = node_ij;
                        const size_t hash_pos_main = ggml_hash_find(&cgraph_main->visited_hash_set, node_ij);
                        const size_t hash_pos_tail = ggml_hash_insert(&cgraph_tail->visited_hash_set, node_ij);
                        cgraph_tail->use_counts[hash_pos_tail] = cgraph_main->use_counts[hash_pos_main];
                    }
                    cgraph_tail->uid = ggml_graph_next_uid();
                }
                if (fuse_skip == 1) { n_fusable_add++;  }
                if (fuse_skip == 3) { n_fusable_norm++; }
                if (fuse_skip == 5 || fuse_skip == 6) { n_fusable_sw++; }
            }
            if (backend_ctx->comm_allreduce_sandwich_norm) {
                static std::atomic<bool> logged_sw_warn{false};
                if (n_subgraphs > 1 && !logged_sw_warn.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_WARN("%s: AR_FUSE_SANDWICH fusable %d of %zu boundaries\n",
                        __func__, n_fusable_sw, n_subgraphs - 1);
                }
            }
            if (backend_ctx->comm_allreduce_add) {
                static std::atomic<bool> logged_r10_warn{false};
                if (n_subgraphs > 1 && !logged_r10_warn.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_WARN("%s: [INKTSPLIT] R10 fusable %d of %zu boundaries\n",
                        __func__, n_fusable_add, n_subgraphs - 1);
                }
                static std::atomic<int> n_log{0};
                const int nl = ++n_log;
                if (nl <= 4 || (nl & (nl - 1)) == 0) {
                    GGML_LOG_INFO("%s: [INKTSPLIT] R10 fusable reduce + residual boundaries: %d of %zu (rebuild #%d)\n",
                        __func__, n_fusable_add, n_subgraphs > 0 ? n_subgraphs - 1 : 0, nl);
                }
            }
            if (backend_ctx->comm_allreduce_add_rms_norm) {
                static std::atomic<bool> logged_fn_warn{false};
                if (n_subgraphs > 1 && !logged_fn_warn.exchange(true, std::memory_order_relaxed)) {
                    GGML_LOG_WARN("%s: AR_FUSE_NORM fusable %d of %zu boundaries\n",
                        __func__, n_fusable_norm, n_subgraphs - 1);
                }
            }
        } else if (backend_ctx->ar_fuse_add_requested && backend_ctx->ar_fuse_add_disabled && n_subgraphs > 1) {
            static std::atomic<bool> logged_r10_disabled{false};
            if (!logged_r10_disabled.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_WARN("%s: [INKTSPLIT] R10 fusable 0 of %zu boundaries (gated off for Inkling: MoE output feeds convolve() state before residual ADD)\n",
                    __func__, n_subgraphs - 1);
            }
        }

        // Opt-in AR_L2PF (GGML_CUDA_AR_L2PF=1): locate the first dense MUL_MAT following each AllReduce
        // (+ lightweight residual ADD / RMSNorm / MUL / view glue) so extra AR CTAs pre-warm its weights.
        if (backend_ctx->comm_allreduce_l2pf) {
            int n_l2pf_bound = 0;
            for (size_t i_graph = 0; i_graph < n_subgraphs; i_graph++) {
                const bool eligible_boundary =
                    i_graph + 1 < n_subgraphs &&
                    backend_ctx->subgraphs[i_graph].post_allreduce &&
                    !backend_ctx->subgraphs[i_graph + 1].pre_gather.active;
                bool any_found = false;
                for (size_t j = 0; j < n_backends; j++) {
                    auto & bcj = backend_ctx->backend_configs[j];
                    bcj.cgraphs[i_graph].ar_next_mm = nullptr;
                    if (!eligible_boundary) {
                        continue;
                    }
                    ggml_cgraph * cg_next = bcj.cgraphs[i_graph + 1].cgraph_main;
                    const int scan_lim = std::min<int>(cg_next->n_nodes, 8);
                    for (int k = 0; k < scan_lim; k++) {
                        ggml_tensor * node = cg_next->nodes[k];
                        if (node->op == GGML_OP_MUL_MAT) {
                            if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0 &&
                                node->src[0] != nullptr && node->src[1] != nullptr &&
                                ggml_nbytes(node->src[0]) >= 65536) {
                                bcj.cgraphs[i_graph].ar_next_mm = node;
                                any_found = true;
                            }
                            break;
                        }
                        if (node->op != GGML_OP_ADD &&
                            node->op != GGML_OP_RMS_NORM &&
                            node->op != GGML_OP_NORM &&
                            node->op != GGML_OP_MUL &&
                            node->op != GGML_OP_VIEW &&
                            node->op != GGML_OP_RESHAPE &&
                            node->op != GGML_OP_PERMUTE &&
                            node->op != GGML_OP_TRANSPOSE &&
                            node->op != GGML_OP_CONT &&
                            node->op != GGML_OP_CPY &&
                            node->op != GGML_OP_DUP &&
                            node->op != GGML_OP_SCALE &&
                            node->op != GGML_OP_NONE) {
                            break;
                        }
                    }
                }
                if (any_found) {
                    n_l2pf_bound++;
                }
            }
            static std::atomic<bool> logged_l2pf_scan{false};
            if (n_subgraphs > 1 && !logged_l2pf_scan.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_WARN("%s: AR_L2PF matched %d of %zu AllReduce boundaries to next MUL_MAT\n",
                    __func__, n_l2pf_bound, n_subgraphs - 1);
            }
        }
    }

    // fork: a cached plan retains simple tensors even when permissions change at the same graph UID.
    static const bool nano = ggml_nano_q8mv_parse_env(getenv("LLAMA_NANO_Q8MV")) &&
                             !ggml_nano_q8mv_q8p_env_on(getenv("GGML_CUDA_Q8P"));
    if (nano) {
        auto sync_flags = [](ggml_tensor * dst, const ggml_tensor * src) {
            const int32_t changed = (dst->flags ^ src->flags) & GGML_NANO_Q8MV_FLAG_MASK;
            if (changed) {
                dst->flags ^= changed;
            }
        };
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * node = cgraph->nodes[i];
            if (node->op != GGML_OP_MUL_MAT || node->src[0]->type != GGML_TYPE_Q8_0) {
                continue;
            }
            for (size_t j = 0; j < n_backends; ++j) {
                ggml_tensor * simple = backend_ctx->backend_configs[j].nodes[i];
                sync_flags(simple, node);
                ggml_tensor * sw = simple->src[0];
                for (const ggml_tensor * w = node->src[0]; w && sw && w != sw; w = w->view_src) {
                    sync_flags(sw, w);
                    sw = sw->view_src;
                }
            }
        }
    }

    size_t iga = 0; // i graph aux
    size_t ina = 0; // i node aux

    auto get_node_aux = [&](ggml_tensor * t) -> ggml_tensor * {
        ggml_tensor * ret = backend_ctx->nodes_aux[ina++];
        memset(ret, 0, sizeof(ggml_tensor));
        ret->op   = GGML_OP_NONE;
        ret->type = t->type;
        for (size_t k = 0; k < GGML_MAX_DIMS; k++) {
            ret->ne[k] = t->ne[k];
            ret->nb[k] = t->nb[k];
        }
        return ret;
    };
    auto set_tmp_data = [&](ggml_tensor * tensor, const size_t j, const size_t i_buf) {
        auto & bcj = backend_ctx->backend_configs[j];
        ggml_backend_buffer_ptr & buf_ptr = bcj.bufs[i_buf];
        if (!buf_ptr || ggml_backend_buffer_get_size(buf_ptr.get()) < backend_ctx->max_tmp_size) {
            buf_ptr.reset(ggml_backend_alloc_buffer(bcj.backend, backend_ctx->max_tmp_size));
        }
        tensor->buffer = buf_ptr.get();
        tensor->data   = ggml_backend_buffer_get_base(buf_ptr.get());
    };
    // FIXME usage_counts
    auto get_cgraph_aux = [&]() -> ggml_cgraph * {
        ggml_cgraph * ret = backend_ctx->cgraphs_aux[iga++];
        return ret;
    };

    // Preferentially use backend-specific allreduce_tensor_async (e.g. NCCL for CUDA), use a generic fallback if unavailable:
    auto allreduce_fallback = [&](size_t i) -> ggml_status {
        std::vector<ggml_cgraph *> step_cgraphs(n_backends, nullptr);

        // Zero out nodes that were disabled due to having a zero-sized slice:
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_tensor * node = bcj.cgraphs[i].cgraph_main->nodes[bcj.cgraphs[i].cgraph_main->n_nodes - 1];
            if (node->flags & GGML_TENSOR_FLAG_COMPUTE) {
                continue;
            }
            if (ggml_nelements(node) > 0) {
                ggml_tensor * node_zero = get_node_aux(node);
                node_zero->op = GGML_OP_FILL;
                node_zero->src[0] = node; // only used for the shape, the data is not read
                ggml_set_op_params_f32(node_zero, 0, 0.0f);
                node_zero->data = node->data;
                node_zero->buffer = node->buffer;
                node_zero->flags |= GGML_TENSOR_FLAG_COMPUTE;

                step_cgraphs[j] = get_cgraph_aux();
                step_cgraphs[j]->nodes[0] = node_zero;
                step_cgraphs[j]->n_nodes = 1;
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
        }
        std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

        auto push_data = [&](const size_t j_src, const size_t j_dst, const size_t i_buf) {
            assert(step_cgraphs[j_dst] == nullptr);
            auto & bcj_src = backend_ctx->backend_configs[j_src];
            auto & bcj_dst = backend_ctx->backend_configs[j_dst];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            GGML_ASSERT(ggml_is_contiguous(node_src));
            GGML_ASSERT(ggml_is_contiguous(node_dst));

            ggml_tensor * node_tmp = get_node_aux(node_dst);
            set_tmp_data(node_tmp, j_dst, i_buf);

            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_tmp);

            ggml_tensor * node_red = get_node_aux(node_dst);
            node_red->view_src = node_dst->view_src == nullptr ? node_dst : node_dst->view_src;
            node_red->view_offs = node_dst->view_offs;
            node_red->op = GGML_OP_ADD;
            node_red->src[0] = node_dst;
            node_red->src[1] = node_tmp;
            node_red->flags |= GGML_TENSOR_FLAG_COMPUTE;
            ggml_backend_view_init(node_red);

            ggml_cgraph * cgraph_aux = get_cgraph_aux();
            cgraph_aux->nodes[0] = node_red;
            cgraph_aux->n_nodes = 1;
            step_cgraphs[j_dst] = cgraph_aux;
        };

        size_t offset_j = n_backends/2;
        while ((offset_j & (offset_j - 1)) != 0) {
            offset_j--;
        }
        const size_t offset_j_max = offset_j;
        size_t i_buf = 0;

        // If n_backends is not a power of 2, fold in the excess prior to butterfly reduction:
        for (size_t j_src = 2*offset_j_max; j_src < n_backends; j_src++) {
            const size_t j_dst = j_src - 2*offset_j_max;
            push_data(j_src, j_dst, i_buf);
            const ggml_status status = ggml_backend_graph_compute_async(backend_ctx->backend_configs[j_dst].backend, step_cgraphs[j_dst]);
            if (status != GGML_STATUS_SUCCESS) {
                return status;
            }
            i_buf = 1;
        }

        // Butterfly reduction:
        for (; offset_j >= 1; offset_j /= 2) {
            std::fill(step_cgraphs.begin(), step_cgraphs.end(), nullptr);

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                const size_t j_other = j ^ offset_j;
                if (j_other >= n_backends) {
                    continue;
                }
                push_data(j, j_other, i_buf);
            }

            for (size_t j = 0; j < 2*offset_j_max; j++) {
                if (step_cgraphs[j] == nullptr) {
                    continue;
                }
                auto & bcj = backend_ctx->backend_configs[j];
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, step_cgraphs[j]);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            i_buf++;
        }
        assert(i_buf == backend_ctx->n_reduce_steps);

        // If n_backends is not a power of 2, copy back the reduced tensors to the excess:
        for (size_t j = 2*offset_j_max; j < n_backends; j++) {
            auto & bcj_src = backend_ctx->backend_configs[j - 2*offset_j_max];
            auto & bcj_dst = backend_ctx->backend_configs[j];

            ggml_tensor * node_src = bcj_src.cgraphs[i].cgraph_main->nodes[bcj_src.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_tensor * node_dst = bcj_dst.cgraphs[i].cgraph_main->nodes[bcj_dst.cgraphs[i].cgraph_main->n_nodes - 1];
            ggml_backend_tensor_copy_async(bcj_src.backend, bcj_dst.backend, node_src, node_dst);
        }

        return GGML_STATUS_SUCCESS;
    };

    auto allgather = [&](size_t i) -> ggml_status {
        const auto & g = backend_ctx->subgraphs[i].pre_gather;
        const size_t total_bytes = ggml_nbytes(g.meta_src);
        if (total_bytes == 0) { return GGML_STATUS_SUCCESS; }
        const size_t row_bytes = ggml_row_size(g.meta_src->type, g.meta_src->ne[0]);
        GGML_ASSERT(g.nr >= 1 && row_bytes % g.nr == 0);
        const size_t period_bytes = row_bytes / g.nr;
        const size_t nrows = (size_t) ggml_nrows(g.meta_src);

        const size_t slot = backend_ctx->gather_slot;
        backend_ctx->gather_slot ^= 1;
        char * host_ptr = backend_ctx->gather_host_buf[slot] != nullptr
            ? (char *) ggml_backend_buffer_get_base(backend_ctx->gather_host_buf[slot].get())
            : (char *) backend_ctx->gather_host_fallback[slot].data();

        size_t col_off = 0;
        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            const ggml_tensor * st = bcj.gather_srcs[i];
            const size_t dev_row_bytes = ggml_row_size(st->type, st->ne[0]);
            if (dev_row_bytes == 0) { continue; }
            GGML_ASSERT(dev_row_bytes % g.nr == 0);
            const size_t w_j = dev_row_bytes / g.nr;
            for (uint32_t rep = 0; rep < g.nr; rep++) {
                ggml_backend_tensor_get_2d_async(bcj.backend, st, host_ptr + rep * period_bytes + col_off,
                    rep * w_j, w_j, nrows, dev_row_bytes, row_bytes);
            }
            col_off += w_j;
        }
        GGML_ASSERT(col_off == period_bytes);
        ggml_backend_meta_synchronize(backend);

        for (size_t j = 0; j < n_backends; j++) {
            auto & bcj = backend_ctx->backend_configs[j];
            ggml_backend_tensor_set_async(bcj.backend, bcj.gather_tensors[i], host_ptr, 0, total_bytes);
        }
        return GGML_STATUS_SUCCESS;
    };

    auto run_subgraphs = [&](bool allow_fuse_norm, bool in_capture) -> ggml_status {
        bool skip_first = false; // INKTSPLIT R10: the first node of subgraph i was computed by the fused reduce
        for (size_t i = 0; i < backend_ctx->n_subgraphs; i++) {
            const bool pre_gather = n_backends > 1 && backend_ctx->subgraphs[i].pre_gather.active;
            // exact-mode gather binds src[1] of the subgraph's first node; the R10 fused reduce skips that node (Inkling only)
            GGML_ASSERT(!(pre_gather && skip_first));
            if (pre_gather) {
                const ggml_status status = allgather(i);
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            for (size_t j = 0; j < n_backends; j++) {
                auto & bcj = backend_ctx->backend_configs[j];
                ggml_cgraph * cgraph_ij  = skip_first ? bcj.cgraphs[i].cgraph_tail : bcj.cgraphs[i].cgraph_main;
                if (cgraph_ij->n_nodes == 0) {
                    continue;
                }
                if (!skip_first && !pre_gather && !bcj.cgraphs[i].has_compute) {
                    continue;
                }
                ggml_tensor * mm_node    = nullptr;
                ggml_tensor * saved_src1 = nullptr;
                if (pre_gather) {
                    // Bind src[1] to this context's gather tensor only for this dispatch so shared simple tensors stay clean.
                    GGML_ASSERT(cgraph_ij->n_nodes > 0);
                    mm_node = cgraph_ij->nodes[0];
                    GGML_ASSERT(mm_node == bcj.nodes[backend_ctx->subgraphs[i].pre_gather.node_idx]);
                    saved_src1 = mm_node->src[1];
                    mm_node->src[1] = bcj.gather_tensors[i];
                }
                const ggml_status status = ggml_backend_graph_compute_async(bcj.backend, cgraph_ij);
                if (mm_node != nullptr) {
                    mm_node->src[1] = saved_src1;
                }
                if (status != GGML_STATUS_SUCCESS) {
                    return status;
                }
            }
            skip_first = false;

            if (n_backends > 1 && backend_ctx->subgraphs[i].post_allreduce) {
                bool backend_allreduce_success = false;
                const int fuse_skip = backend_ctx->backend_configs[0].cgraphs[i].fuse_skip;
                if (allow_fuse_norm && backend_ctx->comm_allreduce_sandwich_norm && (fuse_skip == 5 || fuse_skip == 6)) {
                    // next subgraph starts RMS_NORM, MUL(gamma_post), ADD(X) [, MUL(out_scale)], RMS_NORM, MUL(gamma_pre)
                    ggml_tensor * partials[2];
                    ggml_tensor * gammas_post[2];
                    ggml_tensor * residuals[2];
                    ggml_tensor * out_scales[2];
                    ggml_tensor * res_dsts[2];
                    ggml_tensor * rms_posts[2];
                    ggml_tensor * rms_pres[2];
                    ggml_tensor * gammas_pre[2];
                    ggml_tensor * norm_dsts[2];
                    for (size_t j = 0; j < 2; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                        ggml_tensor ** nx = bcj.cgraphs[i + 1].cgraph_main->nodes;
                        ggml_tensor * mul1 = nx[1];
                        ggml_tensor * add  = nx[2];
                        ggml_tensor * mul2 = nx[fuse_skip - 1];
                        partials[j]    = cgraph_ij->nodes[cgraph_ij->n_nodes - 1];
                        rms_posts[j]   = nx[0];
                        gammas_post[j] = mul1->src[0] == nx[0] ? mul1->src[1] : mul1->src[0];
                        residuals[j]   = add->src[0] == mul1 ? add->src[1] : add->src[0];
                        out_scales[j]  = fuse_skip == 6 ? (nx[3]->src[0] == add ? nx[3]->src[1] : nx[3]->src[0]) : nullptr;
                        res_dsts[j]    = nx[fuse_skip - 3];
                        rms_pres[j]    = nx[fuse_skip - 2];
                        gammas_pre[j]  = mul2->src[0] == rms_pres[j] ? mul2->src[1] : mul2->src[0];
                        norm_dsts[j]   = mul2;
                    }
                    // on false nothing was enqueued: the stock reduce below and the full next subgraph run instead
                    if (backend_ctx->comm_allreduce_sandwich_norm(backend_ctx->comm_ctx, partials, gammas_post, residuals,
                            out_scales, res_dsts, rms_posts, rms_pres, gammas_pre, norm_dsts)) {
                        static std::atomic<bool> logged_sw{false};
                        if (!logged_sw.exchange(true)) {
                            GGML_LOG_WARN("%s: fused AR sandwich-norm engaged\n", __func__);
                        }
                        skip_first = true;
                        continue;
                    }
                }
                if (allow_fuse_norm && backend_ctx->comm_allreduce_add_rms_norm && fuse_skip == 3) {
                    ggml_tensor * partials[2];
                    ggml_tensor * residuals[2];
                    ggml_tensor * res_dsts[2];
                    ggml_tensor * rms_norms[2];
                    ggml_tensor * gammas[2];
                    ggml_tensor * norm_dsts[2];
                    for (size_t j = 0; j < 2; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_cgraph * cgraph_ij   = bcj.cgraphs[i].cgraph_main;
                        ggml_cgraph * cgraph_next = bcj.cgraphs[i + 1].cgraph_main;
                        ggml_tensor * add = cgraph_next->nodes[0];
                        ggml_tensor * rms = cgraph_next->nodes[1];
                        ggml_tensor * mul = cgraph_next->nodes[2];
                        partials[j]  = cgraph_ij->nodes[cgraph_ij->n_nodes - 1];
                        residuals[j] = add->src[0] == partials[j] ? add->src[1] : add->src[0];
                        res_dsts[j]  = add;
                        rms_norms[j] = rms;
                        gammas[j]    = mul->src[0] == rms ? mul->src[1] : mul->src[0];
                        norm_dsts[j] = mul;
                    }
                    if (backend_ctx->comm_allreduce_add_rms_norm(
                            backend_ctx->comm_ctx, partials, residuals, res_dsts, rms_norms, gammas, norm_dsts)) {
                        static std::atomic<bool> logged_fn{false};
                        if (!logged_fn.exchange(true)) {
                            GGML_LOG_WARN("%s: fused AR+ADD+RMSNorm engaged\n", __func__);
                        }
                        skip_first = true;
                        continue;
                    }
                }
                if (backend_ctx->comm_allreduce_add && fuse_skip == 1) {
                    ggml_tensor * partials[2];
                    ggml_tensor * residuals[2];
                    ggml_tensor * dsts[2];
                    for (size_t j = 0; j < 2; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                        ggml_tensor * add = bcj.cgraphs[i + 1].cgraph_main->nodes[0];
                        partials[j]  = cgraph_ij->nodes[cgraph_ij->n_nodes-1];
                        residuals[j] = add->src[0] == partials[j] ? add->src[1] : add->src[0];
                        dsts[j]      = add;
                    }
                    // on false nothing was enqueued: the stock reduce below and the full next subgraph run instead
                    if (backend_ctx->comm_allreduce_add(backend_ctx->comm_ctx, partials, residuals, dsts)) {
                        static std::atomic<bool> logged{false};
                        if (!logged.exchange(true)) {
                            GGML_LOG_WARN("%s: [INKTSPLIT] R10 fused reduce + residual engaged\n", __func__);
                        }
                        skip_first = true;
                        continue;
                    }
                }
                if (backend_ctx->comm_ctx) {
                    std::vector<ggml_tensor *> nodes;
                    nodes.reserve(n_backends);
                    for (size_t j = 0; j < n_backends; j++) {
                        auto & bcj = backend_ctx->backend_configs[j];
                        ggml_cgraph * cgraph_ij = bcj.cgraphs[i].cgraph_main;
                        nodes.push_back(cgraph_ij->nodes[cgraph_ij->n_nodes-1]);
                    }
                    if (backend_ctx->comm_allreduce_l2pf && n_backends == 2) {
                        ggml_tensor * next_mm[2] = {
                            backend_ctx->backend_configs[0].cgraphs[i].ar_next_mm,
                            backend_ctx->backend_configs[1].cgraphs[i].ar_next_mm,
                        };
                        backend_allreduce_success = backend_ctx->comm_allreduce_l2pf(backend_ctx->comm_ctx, nodes.data(), next_mm);
                    }
                    if (!backend_allreduce_success) {
                        backend_allreduce_success = backend_ctx->comm_allreduce(backend_ctx->comm_ctx, nodes.data());
                    }
                }

                if (!backend_allreduce_success) {
                    if (in_capture) {
                        // Never enter generic butterfly fallback (cross-device copies/events) during active stream capture.
                        return GGML_STATUS_FAILED;
                    }
                    const ggml_status status = allreduce_fallback(i);
                    if (status != GGML_STATUS_SUCCESS) {
                        return status;
                    }
                }
            }
        }
        return GGML_STATUS_SUCCESS;
    };

    if (backend_ctx->wg_ctx != nullptr && backend_ctx->wg_try_compute != nullptr &&
            n_backends > 1 && backend_ctx->n_subgraphs > 1) {
        const size_t n_sg = backend_ctx->n_subgraphs;
        backend_ctx->wg_sg_ptrs.resize(n_backends);
        backend_ctx->wg_sg_dev_ptrs.resize(n_backends);
        backend_ctx->wg_post_ar.resize(n_sg);
        backend_ctx->wg_pre_gather.resize(n_sg);
        backend_ctx->wg_fuse_skip.resize(n_sg);
        for (size_t j = 0; j < n_backends; j++) {
            auto & v = backend_ctx->wg_sg_ptrs[j];
            v.resize(n_sg);
            for (size_t i = 0; i < n_sg; i++) {
                v[i] = backend_ctx->backend_configs[j].cgraphs[i].cgraph_main;
            }
            backend_ctx->wg_sg_dev_ptrs[j] = v.data();
        }
        for (size_t i = 0; i < n_sg; i++) {
            backend_ctx->wg_post_ar[i]    = backend_ctx->subgraphs[i].post_allreduce ? 1 : 0;
            backend_ctx->wg_pre_gather[i] = backend_ctx->subgraphs[i].pre_gather.active ? 1 : 0;
            backend_ctx->wg_fuse_skip[i]  = backend_ctx->backend_configs[0].cgraphs[i].fuse_skip;
        }
        auto thunk = [](void * ud, bool allow_fn, bool in_cap) -> enum ggml_status {
            return (*static_cast<decltype(&run_subgraphs)>(ud))(allow_fn, in_cap);
        };
        const int wg_rc = backend_ctx->wg_try_compute(
            backend_ctx->wg_ctx,
            cgraph,
            backend_ctx->wg_sg_dev_ptrs.data(),
            backend_ctx->wg_post_ar.data(),
            backend_ctx->wg_pre_gather.data(),
            backend_ctx->wg_fuse_skip.data(),
            n_sg,
            g_ggml_meta_buf_free_gen.load(std::memory_order_acquire),
            backend_ctx->plan_epoch,
            backend_ctx->plan_build_gen,
            thunk,
            &run_subgraphs);
        if (wg_rc > 0) {
            return GGML_STATUS_SUCCESS;
        }
        if (wg_rc < 0) {
            return GGML_STATUS_FAILED;
        }
    }

    return run_subgraphs(true, false);
}

// [CONVRING2C] GGML_META_CONV_RING_DEPS (default on, =0 kill switch): the meta backend allocates the logical graph and every
// device's tensors sit at the same offsets in its own buffer, but it had no graph_optimize, so the simple backend's allocation
// deps were never added under -sm tensor. On one card the CUDA graph_optimize keeps a GDN layer's CONCAT operands (conv state
// and new columns) and the window row indices allocated until the ssm_conv's last fused node; without that the allocator may
// reuse their memory before the ssm_conv, the eval-time conv ring check refuses, and each layer runs the CONCAT and its
// window copies as separate kernels. This adds only those deps (no node is moved or fused here); the per-device eval-time
// check still decides, and the ring keeps bit copies of what the copies wrote, so the output bytes do not change.
static bool ggml_backend_meta_conv_ring_deps_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_META_CONV_RING_DEPS");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

static bool ggml_backend_meta_ai_mmv_group_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_META_AI_MMV_GROUP");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// [AIGRP2C] Subgraph-boundary barrier for logical-graph AI+ MUL_MAT grouping under -sm tensor:
// never start a group on or move any node across a row-split (PARTIAL -> AllReduce) MUL_MAT/MUL_MAT_ID,
// a potential pre_gather mirrored-weight MUL_MAT, or a Hydra chunk break (hydra_brk*).
static bool ggml_backend_meta_ai_mmv_group_barrier(const struct ggml_tensor * node, void * /*user_data*/) {
    if (node == nullptr) {
        return false;
    }
    if (node->op == GGML_OP_SCALE && strncmp(node->name, "hydra_brk", 9) == 0) {
        return true;
    }
    if (strncmp(node->name, "ep_partial", 10) == 0) {
        return true;
    }
    if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) &&
            node->src[0] != nullptr && node->src[0]->buffer != nullptr &&
            ggml_backend_buffer_is_meta(node->src[0]->buffer)) {
        const auto axis = ggml_backend_meta_get_split_state(node->src[0], /*assume_sync =*/ false).axis;
        if (axis == GGML_BACKEND_SPLIT_AXIS_0) {
            return true; // row-split weight -> SPLIT_AXIS_PARTIAL -> AllReduce boundary
        }
        if ((axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED || axis == GGML_BACKEND_SPLIT_AXIS_NONE) &&
                node->src[1] != nullptr &&
                node->src[1]->op != GGML_OP_MUL && node->src[1]->op != GGML_OP_RMS_NORM &&
                node->src[1]->op != GGML_OP_ADD) {
            return true; // conservative pre_gather / double-NONE AllReduce boundary guard
        }
    }
    return false;
}

static void ggml_backend_meta_graph_optimize(ggml_backend_t backend, struct ggml_cgraph * cgraph,
                                             struct ggml_backend_graph_optimize_params * params) {
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) backend->context;
    if (cgraph == nullptr) {
        return;
    }
    // [AIGRP2C] run before conv_ring_deps (same order as single-card CUDA graph_optimize) so sibling AI+/AI65NL/AI8H
    // MUL_MATs sharing src[1] are adjacent inside every per-device subgraph under -sm tensor.
    if (backend_ctx->ai_mmv_group_opt != nullptr && ggml_backend_meta_ai_mmv_group_enabled()) {
        const int n_moved = backend_ctx->ai_mmv_group_opt(cgraph, ggml_backend_meta_ai_mmv_group_barrier, nullptr);
        if (n_moved > 0) {
            static std::atomic<int> logged_grp{-1};
            if (ggml_log_once(logged_grp)) {
                GGML_LOG_WARN("%s: [AIGRP2C] grouped %d AI+ MUL_MAT nodes under -sm tensor (GGML_META_AI_MMV_GROUP=0 turns it off)\n",
                              __func__, n_moved);
            }
        }
    }
    if (backend_ctx->conv_ring_deps == nullptr || params == nullptr ||
            !ggml_backend_meta_conv_ring_deps_enabled()) {
        return;
    }
    const int n_conv = backend_ctx->conv_ring_deps(cgraph, params);
    // engagement: one line per distinct ssm_conv count (prefill / decode widths), at most 8 lines
    // the --fit pass logs below ERROR as DEBUG: start over on each log-once epoch (fit starts a new one when it ends)
    static std::mutex mtx;
    static std::set<int> seen;
    static int seen_epoch = -1;
    std::lock_guard<std::mutex> lock(mtx);
    if (seen_epoch != ggml_log_once_epoch()) {
        seen_epoch = ggml_log_once_epoch();
        seen.clear();
    }
    if (n_conv > 0 && seen.size() < 8 && seen.insert(n_conv).second) {
        GGML_LOG_WARN("%s: [CONVRING2C] conv ring allocation deps for %d ssm_conv nodes (GGML_META_CONV_RING_DEPS=0 turns them off)\n",
                      __func__, n_conv);
    }
}

static const ggml_backend_i ggml_backend_meta_i = {
    /* .get_name                = */ ggml_backend_meta_get_name,
    /* .free                    = */ ggml_backend_meta_free,
    /* .set_tensor_async        = */ ggml_backend_meta_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_meta_get_tensor_async,
    /* .set_tensor_2d_async     = */ nullptr,
    /* .get_tensor_2d_async     = */ nullptr,
    /* .cpy_tensor_async        = */ nullptr,
    /* .synchronize             = */ ggml_backend_meta_synchronize,
    /* .graph_plan_create       = */ nullptr,
    /* .graph_plan_free         = */ nullptr,
    /* .graph_plan_update       = */ nullptr,
    /* .graph_plan_compute      = */ nullptr,
    /* .graph_compute           = */ ggml_backend_meta_graph_compute,
    /* .event_record            = */ nullptr,
    /* .event_wait              = */ nullptr,
    /* .graph_optimize          = */ ggml_backend_meta_graph_optimize,
};

bool ggml_backend_is_meta(ggml_backend_t backend) {
    return backend != nullptr && backend->iface.get_name == ggml_backend_meta_i.get_name;
}

static ggml_backend_t ggml_backend_meta_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    ggml_backend_meta_context * backend_ctx = new ggml_backend_meta_context(dev, params);

    ggml_backend_t backend = new struct ggml_backend;
    backend->guid    = ggml_backend_meta_guid();
    backend->iface   = ggml_backend_meta_i;
    backend->device  = dev;
    backend->context = backend_ctx;
    return backend;
}

size_t ggml_backend_meta_n_backends(ggml_backend_t meta_backend) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs.size();
}

ggml_backend_t ggml_backend_meta_simple_backend(ggml_backend_t meta_backend, size_t index) {
    GGML_ASSERT(ggml_backend_is_meta(meta_backend));
    const ggml_backend_meta_context * backend_ctx = (const ggml_backend_meta_context *) meta_backend->context;
    return backend_ctx->backend_configs[index].backend;
}

static bool ggml_backend_meta_upload_kernel_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_META_UPLOAD_KERNEL");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// GGML_META_UPLOAD_KERNEL (default on; =0 disables): stage small mirrored host->Meta inputs through each
// sub-backend's stream-ordered upload kernel instead of synchronizing every sub-stream on the host.
bool ggml_backend_meta_upload_host_small(
        ggml_backend_t meta_backend, const void * src, struct ggml_tensor * dst, size_t size) {
    if (!ggml_backend_meta_upload_kernel_enabled() || !ggml_backend_is_meta(meta_backend) ||
            src == nullptr || dst == nullptr || dst->buffer == nullptr ||
            !ggml_backend_buffer_is_meta(dst->buffer) || dst->view_src != nullptr ||
            !ggml_is_contiguous(dst) || size == 0 || size != ggml_nbytes(dst)) {
        return false;
    }

    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    const size_t n_backends = backend_ctx->backend_configs.size();
    if (!backend_ctx->upload_all_supported || n_backends == 0 ||
            ggml_backend_meta_buffer_n_bufs(dst->buffer) != n_backends) {
        return false;
    }

    const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(dst, /*assume_sync =*/ false);
    if (ss.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED || ss.n_segments != 1 || ss.nr[0] != 1) {
        return false;
    }

    constexpr size_t max_stack = 16;
    ggml_tensor * simple_stack[max_stack];
    std::vector<ggml_tensor *> simple_vec;
    ggml_tensor ** simple_tensors = simple_stack;
    if (n_backends > max_stack) {
        simple_vec.resize(n_backends);
        simple_tensors = simple_vec.data();
    }

    for (size_t j = 0; j < n_backends; j++) {
        auto & bc = backend_ctx->backend_configs[j];
        ggml_backend_buffer_t sbuf = ggml_backend_meta_buffer_simple_buffer(dst->buffer, j);
        if (sbuf == nullptr || !ggml_backend_supports_buft(bc.backend, sbuf->buft)) {
            return false;
        }
        ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (st == nullptr || st->data == nullptr || !ggml_is_contiguous(st) || ggml_nbytes(st) != size) {
            return false;
        }
        simple_tensors[j] = st;
    }

    for (size_t j = 0; j < n_backends; j++) {
        auto & bc = backend_ctx->backend_configs[j];
        if (!bc.upload_small(bc.backend, src, simple_tensors[j], size)) {
            for (size_t k = 0; k < j; k++) {
                auto & bck = backend_ctx->backend_configs[k];
                if (bck.upload_flush != nullptr) {
                    bck.upload_flush(bck.backend);
                }
            }
            return false;
        }
    }

    if (!backend_ctx->upload_logged) {
        backend_ctx->upload_logged = true;
        GGML_LOG_WARN("%s: META_UPLOAD_KERNEL engaged (default on; GGML_META_UPLOAD_KERNEL=0 disables): %s (%zu backends, first=%s %zu B)\n",
                      __func__, backend_ctx->name.c_str(), n_backends, dst->name, size);
    }
    return true;
}

void ggml_backend_meta_upload_flush(ggml_backend_t meta_backend) {
    if (!ggml_backend_meta_upload_kernel_enabled() || !ggml_backend_is_meta(meta_backend)) {
        return;
    }
    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    for (auto & bc : backend_ctx->backend_configs) {
        if (bc.upload_flush != nullptr) {
            bc.upload_flush(bc.backend);
        }
    }
}

static bool ggml_backend_meta_fill_mask_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_META_FILL_MASK");
        return e == nullptr || atoi(e) != 0;
    }();
    return on;
}

// GGML_META_FILL_MASK (default on; =0 disables): fill mirrored F16 prefix masks directly on each
// sub-backend's stream instead of building the mask on the host and copying it to every GPU.
bool ggml_backend_meta_fill_prefix_mask(
        ggml_backend_t meta_backend, struct ggml_tensor * dst, const int32_t * n_visible,
        int64_t n_rows, int64_t n_kv, bool nk) {
    if (!ggml_backend_meta_fill_mask_enabled() || !ggml_backend_is_meta(meta_backend) ||
            dst == nullptr || n_visible == nullptr || n_rows <= 0 || n_kv <= 0 ||
            dst->buffer == nullptr || !ggml_backend_buffer_is_meta(dst->buffer) ||
            dst->view_src != nullptr || dst->type != GGML_TYPE_F16 || !ggml_is_contiguous(dst) ||
            dst->ne[0] != n_kv || n_rows != dst->ne[1] * dst->ne[2] * dst->ne[3]) {
        return false;
    }

    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    const size_t n_backends = backend_ctx->backend_configs.size();
    if (n_backends == 0 || ggml_backend_meta_buffer_n_bufs(dst->buffer) != n_backends) {
        return false;
    }

    const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(dst, /*assume_sync =*/ false);
    if (ss.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED || ss.n_segments != 1 || ss.nr[0] != 1) {
        return false;
    }

    constexpr size_t max_stack = 16;
    ggml_tensor *                    simple_stack[max_stack];
    ggml_backend_meta_fill_mask_fn_t fn_stack[max_stack];
    std::vector<ggml_tensor *>                    simple_vec;
    std::vector<ggml_backend_meta_fill_mask_fn_t> fn_vec;
    ggml_tensor **                    simple_tensors = simple_stack;
    ggml_backend_meta_fill_mask_fn_t * fns           = fn_stack;
    if (n_backends > max_stack) {
        simple_vec.resize(n_backends);
        fn_vec.resize(n_backends);
        simple_tensors = simple_vec.data();
        fns            = fn_vec.data();
    }

    const size_t dst_bytes = ggml_nbytes(dst);
    // Resolve and validate every sub-backend before launching any fill kernel.
    for (size_t j = 0; j < n_backends; j++) {
        auto & bc = backend_ctx->backend_configs[j];
        ggml_backend_meta_fill_mask_fn_t fn = (nk && bc.nk_fill_mask != nullptr) ? bc.nk_fill_mask : bc.fill_mask;
        if (fn == nullptr) {
            return false;
        }
        ggml_backend_buffer_t sbuf = ggml_backend_meta_buffer_simple_buffer(dst->buffer, j);
        if (sbuf == nullptr || !ggml_backend_supports_buft(bc.backend, sbuf->buft)) {
            return false;
        }
        ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(dst, j);
        if (st == nullptr || st->data == nullptr || st->type != GGML_TYPE_F16 ||
                !ggml_is_contiguous(st) || ggml_nbytes(st) != dst_bytes ||
                st->ne[0] != n_kv || n_rows != st->ne[1] * st->ne[2] * st->ne[3]) {
            return false;
        }
        simple_tensors[j] = st;
        fns[j]            = fn;
    }

    for (size_t j = 0; j < n_backends; j++) {
        auto & bc = backend_ctx->backend_configs[j];
        if (!fns[j](bc.backend, simple_tensors[j], n_visible, n_rows, n_kv)) {
            return false;
        }
    }

    if (!backend_ctx->fill_mask_logged) {
        backend_ctx->fill_mask_logged = true;
        GGML_LOG_WARN("%s: META_FILL_MASK engaged (default on; GGML_META_FILL_MASK=0 disables): %s (%zu backends, nk=%d, first=%s %lldx%lld)\n",
                      __func__, backend_ctx->name.c_str(), n_backends, nk ? 1 : 0, dst->name, (long long) n_rows, (long long) n_kv);
    }
    return true;
}

struct ggml_tensor * ggml_backend_meta_mirrored_simple_tensor(
        ggml_backend_t meta_backend, struct ggml_tensor * tensor, size_t index) {
    if (!ggml_backend_is_meta(meta_backend) || tensor == nullptr || tensor->buffer == nullptr ||
            !ggml_backend_buffer_is_meta(tensor->buffer) || tensor->view_src != nullptr ||
            !ggml_is_contiguous(tensor)) {
        return nullptr;
    }

    ggml_backend_meta_context * backend_ctx = (ggml_backend_meta_context *) meta_backend->context;
    const size_t n_backends = backend_ctx->backend_configs.size();
    if (index >= n_backends || ggml_backend_meta_buffer_n_bufs(tensor->buffer) != n_backends) {
        return nullptr;
    }

    const ggml_backend_meta_split_state ss = ggml_backend_meta_get_split_state(tensor, /*assume_sync =*/ false);
    if (ss.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED || ss.n_segments != 1 || ss.nr[0] != 1) {
        return nullptr;
    }

    auto & bc = backend_ctx->backend_configs[index];
    ggml_backend_buffer_t sbuf = ggml_backend_meta_buffer_simple_buffer(tensor->buffer, index);
    if (sbuf == nullptr || !ggml_backend_supports_buft(bc.backend, sbuf->buft)) {
        return nullptr;
    }

    ggml_tensor * st = ggml_backend_meta_buffer_simple_tensor(tensor, index);
    if (st == nullptr || st->data == nullptr || !ggml_is_contiguous(st) ||
            st->type != tensor->type || ggml_nbytes(st) != ggml_nbytes(tensor)) {
        return nullptr;
    }
    return st;
}
