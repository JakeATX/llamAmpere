#include "llama-spec-dev-accept.h"
#include "llama-ext.h"
#include "llama-impl.h"

#include "ggml.h"
#include "../ggml/src/ggml-backend-impl.h" // ggml_backend_is_meta, ggml_backend_meta_n_backends, ggml_backend_meta_simple_backend, ggml_backend_meta_get_tensor_split_state

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

static bool parse_dev_accept_env() {
    const char * env = std::getenv("LLAMA_SPEC_DEV_ACCEPT");
    if (env == nullptr || env[0] == '\0') {
        return false;
    }
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "off") == 0) {
        return false;
    }
    return std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 || std::strcmp(env, "on") == 0 || std::atoi(env) != 0;
}

bool llama_spec_dev_accept_enabled() {
    static const bool enabled = parse_dev_accept_env();
    return enabled;
}

// Public C API wrapper declared in llama-ext.h
bool llama_spec_dev_accept_is_enabled() {
    return llama_spec_dev_accept_enabled();
}

static size_t align_up(size_t v, size_t align) {
    return (v + align - 1) & ~(align - 1);
}

static bool is_cuda_gpu_backend(ggml_backend_t be) {
    if (be == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    if (dev == nullptr) {
        return false;
    }
    const auto type = ggml_backend_dev_type(dev);
    if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
        return false;
    }
    const char * name = ggml_backend_name(be);
    return name != nullptr && std::strncmp(name, "CUDA", 4) == 0;
}

static void collect_simple_gpu_backends(const std::vector<ggml_backend_t> & in_backends, std::vector<ggml_backend_t> & out) {
    out.clear();
    auto push_unique = [&](ggml_backend_t sb) {
        if (!is_cuda_gpu_backend(sb)) {
            return;
        }
        if (std::find(out.begin(), out.end(), sb) == out.end()) {
            out.push_back(sb);
        }
    };
    for (ggml_backend_t be : in_backends) {
        if (be == nullptr) {
            continue;
        }
        if (ggml_backend_is_meta(be)) {
            const size_t n = ggml_backend_meta_n_backends(be);
            for (size_t j = 0; j < n; ++j) {
                push_unique(ggml_backend_meta_simple_backend(be, j));
            }
        } else {
            push_unique(be);
        }
    }
}

static ggml_backend_dev_t first_gpu_device(const std::vector<ggml_backend_t> & gpu_backends) {
    for (ggml_backend_t be : gpu_backends) {
        if (be == nullptr) {
            continue;
        }
        if (ggml_backend_is_meta(be)) {
            const size_t n = ggml_backend_meta_n_backends(be);
            for (size_t j = 0; j < n; ++j) {
                ggml_backend_t sb = ggml_backend_meta_simple_backend(be, j);
                if (is_cuda_gpu_backend(sb)) {
                    return ggml_backend_get_device(sb);
                }
            }
        } else if (is_cuda_gpu_backend(be)) {
            return ggml_backend_get_device(be);
        }
    }
    return nullptr;
}

static bool can_async_upload_dst(ggml_backend_t be, const ggml_tensor * dst, size_t size) {
    if (be == nullptr || dst == nullptr || dst->buffer == nullptr || dst->data == nullptr) {
        return false;
    }
    if (ggml_backend_buffer_is_host(dst->buffer) || dst->view_src != nullptr || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (size == 0 || size > ggml_nbytes(dst) || size > llama_spec_async_upload_ring::MAX_STAGE_BYTES) {
        return false;
    }
    if (be->iface.set_tensor_async == nullptr) {
        return false;
    }
    if (ggml_backend_is_meta(be)) {
        ggml_backend_meta_split_state ss{};
        size_t n_devs = 0;
        const size_t n_be = ggml_backend_meta_n_backends(be);
        if (n_be == 0 || !ggml_backend_meta_get_tensor_split_state(dst, &ss, &n_devs) || n_devs != n_be) {
            return false;
        }
        // Restrict Meta async upload to all-CUDA sub-backends (single FIFO stream per device;
        // avoids bypassing separate transfer-queue dependencies on non-CUDA backends such as Vulkan).
        for (size_t j = 0; j < n_be; ++j) {
            if (!is_cuda_gpu_backend(ggml_backend_meta_simple_backend(be, j))) {
                return false;
            }
        }
        if (ss.n_segments != 1 || ss.nr[0] != 1) {
            return false;
        }
        // Only async-upload mirrored or single-device Meta tensors (graph metadata inputs);
        // split-axis/partial tensors fall back cleanly to the default scheduler copy path.
        if (ss.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED && ss.axis != GGML_BACKEND_SPLIT_AXIS_NONE) {
            return false;
        }
        return true;
    }
    return is_cuda_gpu_backend(be);
}

llama_spec_async_upload_ring::~llama_spec_async_upload_ring() {
    flush_all();
    for (int i = 0; i < N_SLOTS; ++i) {
        free_slot(slots[i]);
    }
}

void llama_spec_async_upload_ring::wait_slot(slot & s) {
    if (!s.pending) {
        return;
    }
    for (ggml_backend_event_t ev : s.events) {
        if (ev != nullptr) {
            ggml_backend_event_synchronize(ev);
        }
    }
    s.pending    = false;
    s.used_async = false;
}

void llama_spec_async_upload_ring::free_slot(slot & s) {
    for (ggml_backend_event_t ev : s.events) {
        if (ev != nullptr) {
            ggml_backend_event_free(ev);
        }
    }
    s.events.clear();
    s.ev_backends.clear();
    s.sync_backends.clear();
    s.tracked_gpus.clear();
    if (s.buf != nullptr) {
        ggml_backend_buffer_free(s.buf);
        s.buf = nullptr;
    }
    s.host_dev   = nullptr;
    s.cap        = 0;
    s.used       = 0;
    s.need_grow  = 0;
    s.used_async = false;
    s.pending    = false;
}

bool llama_spec_async_upload_ring::ensure_slot_capacity(slot & s, ggml_backend_dev_t host_dev, size_t want_bytes) {
    if (want_bytes == 0 || want_bytes > MAX_STAGE_BYTES) {
        return false;
    }
    if (s.buf != nullptr && s.host_dev == host_dev && s.cap >= want_bytes) {
        return true;
    }
    GGML_ASSERT(!s.pending && s.used == 0);
    if (s.buf != nullptr) {
        ggml_backend_buffer_free(s.buf);
        s.buf = nullptr;
        s.cap = 0;
    }
    const size_t alloc_sz = std::min(MAX_STAGE_BYTES, align_up(std::max(want_bytes, INIT_SLOT_BYTES), 4096));
    ggml_backend_buffer_type_t buft = host_dev != nullptr ? ggml_backend_dev_host_buffer_type(host_dev) : nullptr;
    if (buft == nullptr) {
        buft = ggml_backend_cpu_buffer_type();
    }
    s.buf = ggml_backend_buft_alloc_buffer(buft, alloc_sz);
    if (s.buf == nullptr && buft != ggml_backend_cpu_buffer_type()) {
        s.buf = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), alloc_sz);
    }
    if (s.buf == nullptr) {
        s.host_dev = nullptr;
        s.cap      = 0;
        return false;
    }
    s.host_dev = host_dev;
    s.cap      = alloc_sz;
    return true;
}

void llama_spec_async_upload_ring::begin_step(const std::vector<ggml_backend_t> & gpu_backends) {
    cur_slot = (cur_slot + 1) % N_SLOTS;
    slot & s = slots[cur_slot];
    wait_slot(s);
    s.used       = 0;
    s.used_async = false;

    ggml_backend_dev_t hdev = first_gpu_device(gpu_backends);
    const size_t want = std::max(INIT_SLOT_BYTES, std::min(s.need_grow, MAX_STAGE_BYTES));
    s.need_grow = 0;
    if (hdev != nullptr) {
        (void) ensure_slot_capacity(s, hdev, want);
    }
}

bool llama_spec_async_upload_ring::stage_and_upload_copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    if (cur_slot < 0 || cur_slot >= N_SLOTS || src == nullptr || dst == nullptr ||
            src->buffer == nullptr || src->data == nullptr ||
            !ggml_backend_buffer_is_host(src->buffer) || !ggml_is_contiguous(src)) {
        n_sync_fallbacks++;
        return false;
    }
    const size_t size = ggml_nbytes(src);
    if (size != ggml_nbytes(dst) || !can_async_upload_dst(backend, dst, size)) {
        n_sync_fallbacks++;
        return false;
    }

    slot & s = slots[cur_slot];
    const size_t off = align_up(s.used, ALIGN_BYTES);
    const size_t end = off + size;
    if (s.buf == nullptr || end > s.cap) {
        if (s.used == 0 && end <= MAX_STAGE_BYTES) {
            if (!ensure_slot_capacity(s, s.host_dev, end)) {
                n_sync_fallbacks++;
                return false;
            }
        } else {
            if (end <= MAX_STAGE_BYTES) {
                s.need_grow = std::max(s.need_grow, end);
            }
            n_sync_fallbacks++;
            return false;
        }
    }

    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(s.buf));
    if (base == nullptr) {
        n_sync_fallbacks++;
        return false;
    }

    std::memcpy(base + off, src->data, size);
    ggml_backend_tensor_set_async(backend, dst, base + off, 0, size);
    s.used       = end;
    s.used_async = true;
    n_async_copies++;
    if (n_async_copies == 1) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_INFO("%s: [DEVACCEPT] async pinned-host input upload ENGAGED (LLAMA_SPEC_DEV_ACCEPT=1)\n", __func__);
        }
    }
    return true;
}

void llama_spec_async_upload_ring::record_step(const std::vector<ggml_backend_t> & gpu_backends) {
    if (cur_slot < 0 || cur_slot >= N_SLOTS) {
        return;
    }
    slot & s = slots[cur_slot];
    if (!s.used_async) {
        return;
    }

    std::vector<ggml_backend_t> simple_gpus;
    collect_simple_gpu_backends(gpu_backends, simple_gpus);

    bool rebuild_events = s.tracked_gpus.size() != simple_gpus.size();
    if (!rebuild_events) {
        for (size_t i = 0; i < simple_gpus.size(); ++i) {
            if (s.tracked_gpus[i] != simple_gpus[i]) {
                rebuild_events = true;
                break;
            }
        }
    }
    if (rebuild_events) {
        wait_slot(s);
        for (ggml_backend_event_t ev : s.events) {
            if (ev != nullptr) {
                ggml_backend_event_free(ev);
            }
        }
        s.events.clear();
        s.ev_backends.clear();
        s.sync_backends.clear();
        s.tracked_gpus = simple_gpus;
        for (ggml_backend_t be : simple_gpus) {
            ggml_backend_event_t ev = ggml_backend_event_new(ggml_backend_get_device(be));
            if (ev != nullptr) {
                s.ev_backends.push_back(be);
                s.events.push_back(ev);
            } else {
                // Backend does not provide events: track for immediate synchronous drain below.
                s.sync_backends.push_back(be);
            }
        }
    }

    for (size_t i = 0; i < s.events.size(); ++i) {
        ggml_backend_event_record(s.events[i], s.ev_backends[i]);
    }
    for (ggml_backend_t be : s.sync_backends) {
        ggml_backend_synchronize(be);
    }
    if (s.events.empty()) {
        s.used_async = false;
        s.pending    = false;
    } else {
        s.pending = true;
    }
}

void llama_spec_async_upload_ring::flush_all() {
    for (int i = 0; i < N_SLOTS; ++i) {
        wait_slot(slots[i]);
    }
}
