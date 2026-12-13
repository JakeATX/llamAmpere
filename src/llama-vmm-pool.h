#pragma once

// Clean-room CUDA VMM helpers and single-range interleaved KV pool planner.
// Opt-in switches (default off):
//   LLAMA_KV_VMM_POOL=1      - pack per-device KV layers into one interleaved CUDA VMM reservation
//   LLAMA_SLOT_STATE_LAZY=1  - map per-slot fixed recurrent/staging VMM pages only while active (0 MiB idle)

#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

static inline bool llama_kv_vmm_pool_enabled() {
    const char * e = std::getenv("LLAMA_KV_VMM_POOL");
    return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
}

static inline bool llama_slot_state_lazy_enabled() {
    const char * e = std::getenv("LLAMA_SLOT_STATE_LAZY");
    return e != nullptr && e[0] != '\0' && std::atoi(e) != 0;
}

static inline ggml_backend_buffer_type_t llama_vmm_elastic_buft(ggml_backend_dev_t dev) {
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (reg == nullptr) {
        return nullptr;
    }
    using fn_t = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    auto * fn = reinterpret_cast<fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_buffer_type"));
    return fn ? fn(dev) : nullptr;
}

// Exception-safe RAII guard for one-shot initial VMM page mapping (pass n = 0 for 0 MiB at boot).
struct llama_vmm_first_ranges_guard {
    using fn_t = void (*)(const size_t *, const size_t *, int);
    fn_t fn = nullptr;

    llama_vmm_first_ranges_guard(ggml_backend_buffer_type_t buft, const size_t * off, const size_t * len, int n) {
        if (buft == nullptr) {
            return;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        fn = reg ? reinterpret_cast<fn_t>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_first_ranges")) : nullptr;
        if (fn != nullptr) {
            fn(off, len, n);
        }
    }

    ~llama_vmm_first_ranges_guard() {
        if (fn != nullptr) {
            fn(nullptr, nullptr, -1);
        }
    }

    llama_vmm_first_ranges_guard(const llama_vmm_first_ranges_guard &) = delete;
    llama_vmm_first_ranges_guard & operator=(const llama_vmm_first_ranges_guard &) = delete;
};

static inline void * llama_vmm_buf_proc(ggml_backend_buffer_t buf, const char * name) {
    if (buf == nullptr) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

static inline bool llama_vmm_set_ranges(
        ggml_backend_buffer_t buf,
        ggml_backend_t        be,
        const size_t        * off,
        const size_t        * len,
        int                   n) {
    if (buf == nullptr) {
        return false;
    }
    if (be != nullptr && ggml_backend_get_device(be) == ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf))) {
        using set_stream_fn = bool (*)(ggml_backend_t, ggml_backend_buffer_t, const size_t *, const size_t *, int);
        auto * fn_stream = reinterpret_cast<set_stream_fn>(llama_vmm_buf_proc(buf, "ggml_backend_cuda_elastic_set_ranges_stream"));
        if (fn_stream != nullptr) {
            return fn_stream(be, buf, off, len, n);
        }
    }
    using set_fn = bool (*)(ggml_backend_buffer_t, const size_t *, const size_t *, int);
    auto * fn = reinterpret_cast<set_fn>(llama_vmm_buf_proc(buf, "ggml_backend_cuda_elastic_set_ranges"));
    return fn != nullptr && fn(buf, off, len, n);
}

static inline size_t llama_vmm_mapped_bytes(ggml_backend_buffer_t buf) {
    using fn_t = size_t (*)(ggml_backend_buffer_t);
    auto * fn = reinterpret_cast<fn_t>(llama_vmm_buf_proc(buf, "ggml_backend_cuda_elastic_mapped"));
    return fn ? fn(buf) : 0;
}

static inline size_t llama_vmm_page_bytes(ggml_backend_buffer_t buf) {
    using fn_t = size_t (*)(ggml_backend_buffer_t);
    auto * fn = reinterpret_cast<fn_t>(llama_vmm_buf_proc(buf, "ggml_backend_cuda_elastic_page"));
    return fn ? fn(buf) : 0;
}

//
// Single-range interleaved KV layout planner (pure function, CPU-testable)
//

struct llama_vmm_layer_spec {
    uint32_t  il          = 0;
    size_t    k_row_bytes = 0;
    size_t    v_row_bytes = 0;
    size_t    k_type_size = 1;
    size_t    v_type_size = 1;
    bool      has_v       = true;
};

struct llama_vmm_layer_placement {
    uint32_t il    = 0;
    size_t   k_off = 0;
    size_t   v_off = 0;
    bool     has_v = true;
};

struct llama_vmm_slab_plan {
    std::vector<llama_vmm_layer_placement> layers;
    size_t   cell_stride   = 0; // bytes per cell across all layers in this slab
    size_t   stream_stride = 0; // kv_rows * cell_stride (exact per-stream byte span)
    size_t   total_bytes   = 0; // n_stream * stream_stride
    uint32_t kv_rows       = 0;
    uint32_t n_stream      = 0;
};

static inline bool llama_vmm_align_up_checked(size_t x, size_t a, size_t & out) {
    if (a <= 1) {
        out = x;
        return true;
    }
    const size_t rem = x % a;
    if (rem == 0) {
        out = x;
        return true;
    }
    const size_t add = a - rem;
    if (x > SIZE_MAX - add) {
        return false;
    }
    out = x + add;
    return true;
}

static inline bool llama_vmm_lcm_checked(size_t a, size_t b, size_t & out) {
    if (a == 0 || b == 0) {
        out = std::max(a, b);
        return true;
    }
    const size_t g = std::gcd(a, b);
    const size_t q = a / g;
    if (q > SIZE_MAX / b) {
        return false;
    }
    out = q * b;
    return true;
}

// Pack layers interleaved by cell into one VMM slab (or the minimum number of slabs if
// n_stream * kv_rows * cell_stride would exceed max_total_bytes, protecting 32-bit kernel
// row offsets in both per-stream FlashAttention and cross-stream fused RoPE+SET_ROWS).
// Every K/V row starts on a 256-byte boundary and cell_stride is a common multiple of 256
// and every layer's block/element type size so quantized set_rows and FlashAttention strides
// are exact with zero remainder.
static inline std::vector<llama_vmm_slab_plan> llama_vmm_build_interleave_plan(
        const std::vector<llama_vmm_layer_spec> & specs,
        uint32_t kv_rows,
        uint32_t n_stream,
        size_t   max_total_bytes = (size_t(1920) << 20)) {
    std::vector<llama_vmm_slab_plan> slabs;
    if (specs.empty() || kv_rows == 0 || n_stream == 0) {
        return slabs;
    }

    const size_t total_cap = std::min(max_total_bytes, (size_t) INT32_MAX);
    constexpr size_t k_row_align = 256;

    auto finalize_slab = [&](const std::vector<llama_vmm_layer_spec> & group, llama_vmm_slab_plan & out) -> bool {
        out = {};
        out.kv_rows  = kv_rows;
        out.n_stream = n_stream;
        size_t off   = 0;
        size_t stride_align = k_row_align;
        out.layers.reserve(group.size());
        for (const auto & s : group) {
            if (s.k_row_bytes == 0 || s.k_type_size == 0 || (s.has_v && (s.v_row_bytes == 0 || s.v_type_size == 0))) {
                return false;
            }
            size_t k_off = 0;
            if (!llama_vmm_align_up_checked(off, k_row_align, k_off) || k_off > SIZE_MAX - s.k_row_bytes) {
                return false;
            }
            off = k_off + s.k_row_bytes;
            if (!llama_vmm_lcm_checked(stride_align, s.k_type_size, stride_align)) {
                return false;
            }

            size_t v_off = 0;
            if (s.has_v) {
                if (!llama_vmm_align_up_checked(off, k_row_align, v_off) || v_off > SIZE_MAX - s.v_row_bytes) {
                    return false;
                }
                off = v_off + s.v_row_bytes;
                if (!llama_vmm_lcm_checked(stride_align, s.v_type_size, stride_align)) {
                    return false;
                }
            }
            out.layers.push_back({ s.il, k_off, v_off, s.has_v });
        }
        if (stride_align == 0 || !llama_vmm_align_up_checked(off, stride_align, out.cell_stride)) {
            return false;
        }
        if (out.cell_stride == 0 || out.cell_stride > (size_t) INT32_MAX) {
            return false;
        }
        if ((size_t) kv_rows > SIZE_MAX / out.cell_stride) {
            return false;
        }
        out.stream_stride = (size_t) kv_rows * out.cell_stride;
        if ((size_t) n_stream > SIZE_MAX / out.stream_stride) {
            return false;
        }
        out.total_bytes = (size_t) n_stream * out.stream_stride;
        return true;
    };

    std::vector<llama_vmm_layer_spec> cur;
    for (const auto & s : specs) {
        std::vector<llama_vmm_layer_spec> trial = cur;
        trial.push_back(s);
        llama_vmm_slab_plan plan;
        const bool ok = finalize_slab(trial, plan);
        if (ok && plan.total_bytes <= total_cap) {
            cur.push_back(s);
            continue;
        }
        if (!cur.empty()) {
            llama_vmm_slab_plan done;
            if (!finalize_slab(cur, done) || done.total_bytes > total_cap) {
                return {};
            }
            slabs.push_back(std::move(done));
            cur.clear();
        }
        cur.push_back(s);
        llama_vmm_slab_plan single;
        if (!finalize_slab(cur, single) || single.total_bytes > total_cap) {
            // Even a single layer exceeds the 32-bit safe slab bound; caller falls back cleanly.
            return {};
        }
    }
    if (!cur.empty()) {
        llama_vmm_slab_plan done;
        if (!finalize_slab(cur, done) || done.total_bytes > total_cap) {
            return {};
        }
        slabs.push_back(std::move(done));
    }
    return slabs;
}
