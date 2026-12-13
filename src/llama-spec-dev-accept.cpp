#include "llama-spec-dev-accept.h"
#include "llama-ext.h"

#include "ggml.h"
#include "../ggml/src/ggml-backend-impl.h" // ggml_backend_is_meta, ggml_backend_meta_n_backends, ggml_backend_meta_simple_backend

#include <algorithm>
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

static bool is_gpu_backend(ggml_backend_t be) {
    if (be == nullptr) {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    if (dev == nullptr) {
        return false;
    }
    const auto type = ggml_backend_dev_type(dev);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static void collect_simple_gpu_backends(const std::vector<ggml_backend_t> & in_backends, std::vector<ggml_backend_t> & out) {
    out.clear();
    auto push_unique = [&](ggml_backend_t sb) {
        if (!is_gpu_backend(sb)) {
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
                if (is_gpu_backend(sb)) {
                    return ggml_backend_get_device(sb);
                }
            }
        } else if (is_gpu_backend(be)) {
            return ggml_backend_get_device(be);
        }
    }
    return nullptr;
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
    // Caller must have waited for s.pending == false and s.used == 0 before reallocating.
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

bool llama_spec_async_upload_ring::stage_and_upload(ggml_backend_sched_t sched, ggml_tensor * tensor, const void * data, size_t size) {
    if (tensor == nullptr || data == nullptr || size == 0) {
        return false;
    }
    if (cur_slot < 0 || cur_slot >= N_SLOTS || sched == nullptr || tensor->buffer == nullptr ||
            ggml_backend_buffer_is_host(tensor->buffer) || !ggml_is_contiguous(tensor) ||
            tensor->op != GGML_OP_NONE || size > MAX_STAGE_BYTES) {
        ggml_backend_tensor_set(tensor, data, 0, size);
        n_sync_fallbacks++;
        return false;
    }

    ggml_backend_t be = ggml_backend_sched_get_tensor_backend(sched, tensor);
    if (be == nullptr) {
        ggml_backend_tensor_set(tensor, data, 0, size);
        n_sync_fallbacks++;
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(be);
    if (dev != nullptr && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        ggml_backend_tensor_set(tensor, data, 0, size);
        n_sync_fallbacks++;
        return false;
    }

    slot & s = slots[cur_slot];
    const size_t off = align_up(s.used, ALIGN_BYTES);
    const size_t end = off + size;
    if (s.buf == nullptr || end > s.cap) {
        // Never reallocate mid-step while earlier async copies in this slot are in flight;
        // record the required size so the slot grows cleanly on its next cycle after fencing.
        if (s.used == 0 && end <= MAX_STAGE_BYTES) {
            if (!ensure_slot_capacity(s, s.host_dev, end)) {
                ggml_backend_tensor_set(tensor, data, 0, size);
                n_sync_fallbacks++;
                return false;
            }
        } else {
            if (end <= MAX_STAGE_BYTES) {
                s.need_grow = std::max(s.need_grow, end);
            }
            ggml_backend_tensor_set(tensor, data, 0, size);
            n_sync_fallbacks++;
            return false;
        }
    }

    uint8_t * base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(s.buf));
    if (base == nullptr) {
        ggml_backend_tensor_set(tensor, data, 0, size);
        n_sync_fallbacks++;
        return false;
    }

    std::memcpy(base + off, data, size);
    ggml_backend_tensor_set_async(be, tensor, base + off, 0, size);
    s.used       = end;
    s.used_async = true;
    n_async_copies++;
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

    // Unwrap Meta backends to their underlying simple GPU backends (deduplicated).
    std::vector<ggml_backend_t> simple_gpus;
    collect_simple_gpu_backends(gpu_backends, simple_gpus);

    // Lazily match one event per simple GPU backend.
    bool rebuild_events = s.ev_backends.size() != simple_gpus.size();
    if (!rebuild_events) {
        for (size_t i = 0; i < simple_gpus.size(); ++i) {
            if (s.ev_backends[i] != simple_gpus[i]) {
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
        for (ggml_backend_t be : simple_gpus) {
            ggml_backend_event_t ev = ggml_backend_event_new(ggml_backend_get_device(be));
            if (ev != nullptr) {
                s.ev_backends.push_back(be);
                s.events.push_back(ev);
            }
        }
    }

    if (s.events.empty()) {
        // Fallback if backend does not support events: synchronize GPU backends immediately.
        for (ggml_backend_t be : simple_gpus) {
            ggml_backend_synchronize(be);
        }
        s.used_async = false;
        s.pending    = false;
        return;
    }

    for (size_t i = 0; i < s.events.size(); ++i) {
        ggml_backend_event_record(s.events[i], s.ev_backends[i]);
    }
    s.pending = true;
}

void llama_spec_async_upload_ring::flush_all() {
    for (int i = 0; i < N_SLOTS; ++i) {
        wait_slot(slots[i]);
    }
}

namespace {
thread_local llama_spec_async_upload_ring * tls_upload_ring  = nullptr;
thread_local ggml_backend_sched_t           tls_upload_sched = nullptr;
}

llama_spec_async_upload_scope::llama_spec_async_upload_scope(llama_spec_async_upload_ring * ring, ggml_backend_sched_t sched)
    : prev_ring(tls_upload_ring), prev_sched(tls_upload_sched) {
    tls_upload_ring  = ring;
    tls_upload_sched = sched;
}

llama_spec_async_upload_scope::~llama_spec_async_upload_scope() {
    tls_upload_ring  = prev_ring;
    tls_upload_sched = prev_sched;
}

void llama_spec_tensor_set(ggml_tensor * tensor, const void * data, size_t size) {
    if (tls_upload_ring != nullptr && tls_upload_sched != nullptr) {
        tls_upload_ring->stage_and_upload(tls_upload_sched, tensor, data, size);
        return;
    }
    ggml_backend_tensor_set(tensor, data, 0, size);
}
