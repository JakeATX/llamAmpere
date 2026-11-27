#include "ggml-cuda.h"
#include "qsa-resident.cuh"
#include "ggml-cuda-kv-stream-testing.h"
#include "moe-devsort.cuh"
#include "q8p.cuh"

// [INKDENSE Q8P] any copy into or out of a planar weight (or a view of one) first turns it back into Q8_0 blocks for good
static void ggml_cuda_q8p_to_blocks(const ggml_tensor * t) {
    if (t == nullptr) {
        return;
    }
    ggml_tensor * base = (ggml_tensor *) (t->view_src ? t->view_src : t);
    if (ggml_cuda_q8p_is(base)) {
        ggml_cuda_q8p_unpack_inplace(base, cudaStreamPerThread);
        base->flags = (base->flags & ~GGML_CUDA_Q8P_FLAG) | GGML_CUDA_Q8P_FLAG_DENY;
    }
}
#include "ggml-impl.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc-impl.h"

#include "ggml-cuda/allreduce.cuh"
#include "ggml-cuda/common.cuh"
#include "ggml-cuda/graph-share.h"
#include "ggml-cuda/moe-cache.cuh"
#include "ggml-cuda/moe-cpu-split.h"
#include "ggml-cuda/head-topk.h"
#include "ggml-cuda/head-topk.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/batch-get.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/hc-gate-pre.cuh"
#include "ggml-cuda/col2im-1d.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/conv3d.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/convrot.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fp8.cuh"
#include "ggml-cuda/fwht.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mmq-few.cuh"
#include "ggml-cuda/dense-tc.cuh"
#include "ggml-cuda/mmq-prefill.cuh"
#include "ggml-cuda/mmv-cr.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/mmvq-kq-tc.cuh"
#include "ggml-cuda/mmvq-kqrows.cuh"
#include "ggml-cuda/mmvf-rows.cuh"
#include "ggml-cuda/moe-weighted-reduction.cuh"
#include "ggml-cuda/nemotron-moe.cuh"
#include "ggml-cuda/nemotron-ssm.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/peer-experts.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/pool1d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/snake.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/inkglue.cuh"
#include "ggml-cuda/fuse-relmerge.cuh"
#include "ggml-cuda/fuse-routert.cuh"
#include "ggml-cuda/fuse-kvconv.cuh"
#include "ggml-cuda/fuse-kvstore.cuh"
#include "ggml-cuda/fattn-sjkvarn-wide.cuh"
#include "ggml-cuda/inksituq.cuh"
#include "ggml-cuda/nvfp4mt.cuh"
#include "ggml-cuda/nk-nvfp4-tc.cuh"
#include "ggml-cuda/nk-q8-moe-tc.cuh"
#include "ggml-cuda/nk-mask-fill.cuh"
#include "ggml-cuda/nk-dspark-head.cuh"
#include "ggml-cuda/nk-dense-tc.cuh"
#include "ggml-cuda/nvfp4pf.cuh"
#include "ggml-cuda/gffn-p9.cuh"
#include "ggml-cuda/nk-pf-mm.cuh"
#include "ggml-cuda/nvfp4moe.cuh"
#include "ggml-cuda/inkreltab.cuh"
#include "ggml-cuda/inkreltab2.cuh"
#include "ggml-cuda/inkprep.cuh"
#include "ggml-cuda/inkcomb.cuh"
#include "ggml-cuda/inkcomb_mt.cuh"
#include "ggml-cuda/inkdyn.cuh"
#include "ggml-cuda/inkpreq.cuh"
#include "ggml-cuda/ai4-exp-turbo.cuh"
#include "ggml-cuda/dspark-head.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/dsv4-hc.cuh"
#include "ggml-cuda/hc-fused.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows-sjkvarn-rot.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/turbo-wht.cuh"
#include "ggml-cuda/lsa-select.cuh"
#include "ggml-cuda/lsa-r2mass.cuh"
#include "ggml-cuda/depth-mix.cuh"
#include "ggml-cuda/loop-gate.cuh"
#include "ggml-cuda/lsa-comp.cuh"
#include "ggml-cuda/sjkvarn-seal.cuh"
#include "ggml-cuda/mmvq-tq.cuh"
#include "ggml-cuda/ai4-mm.cuh"
#include "ggml-cuda/ait-mm.cuh"
#include "ggml-cuda/exl3.cuh"
#include "ggml-cuda/chain.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/lightning-indexer.cuh"
#include "ggml-cuda/top-k-mask.cuh"
#include "ggml-cuda/inkmask.cuh"
#include "ggml-cuda/inkrouter.cuh"
#include "ggml-cuda/q8a16.cuh"
#include "ggml-cuda/q8tc.cuh"
#include "ggml-cuda/head2.cuh"
#include "ggml-cuda/moe-onegraph.cuh"
#include "ggml-cuda/elastic-buf.cuh"
#include "ggml-cuda/prefill-glue.cuh"
#include "ggml-cuda/dspine-ops.cuh"
#include "ggml-cuda/mmq-few-exact.cuh"
#include "ggml.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <set>
#include <unordered_set>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

// Environment is a startup-only setting; runtime reserve validates malformed modes.
static bool ggml_cuda_moe_table_prefetch_enabled() {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool enabled = [] {
        const char * mode = std::getenv("GGML_MOE_TABLE_PREFETCH");
        return mode && (std::strcmp(mode, "pred") == 0 || std::strcmp(mode, "stub") == 0 ||
                        std::strcmp(mode, "on") == 0 || std::strcmp(mode, "1") == 0 ||
                        std::strcmp(mode, "2") == 0 || std::strcmp(mode, "3") == 0);
    }();
    return enabled;
#else
    return false;
#endif
}

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

// Keep the boundaries of registrations made by the writable-host pin API.
// Sparse expert arenas retain those registrations across host restoration so
// published device aliases stay valid. A CUDA host copy must not straddle them.
static std::mutex ggml_cuda_host_pin_mutex;
static std::map<uintptr_t, size_t> ggml_cuda_host_pins;

bool ggml_cuda_host_pin_contains(const void * ptr, size_t size) {
    const uintptr_t begin = (uintptr_t) ptr;
    if (!ptr || !size || size > UINTPTR_MAX - begin) { return false; }
    std::lock_guard<std::mutex> lock(ggml_cuda_host_pin_mutex);
    auto next = ggml_cuda_host_pins.upper_bound(begin);
    if (next == ggml_cuda_host_pins.begin()) { return false; }
    const auto & range = *std::prev(next);
    return begin - range.first < range.second && size <= range.second - (begin - range.first);
}

static bool ggml_cuda_host_unpinned_locked(uintptr_t begin, size_t size) {
    uintptr_t end = begin + size;
#if defined(__linux__)
    // CUDA pins whole pages even when the requested byte ranges are disjoint.
    static const long page_size = sysconf(_SC_PAGESIZE);
    GGML_ASSERT(page_size > 0);
    const size_t page = (size_t) page_size;
    const size_t padding = end % page ? page - end % page : 0;
    if (padding > UINTPTR_MAX - end) { return false; }
    begin -= begin % page;
    end += padding;
#endif
    const auto next = ggml_cuda_host_pins.lower_bound(begin);
    return (next == ggml_cuda_host_pins.end() || next->first >= end) &&
            (next == ggml_cuda_host_pins.begin() || std::prev(next)->second <= begin - std::prev(next)->first);
}

static bool ggml_cuda_host_is_unpinned(const void * ptr, size_t size) {
    const uintptr_t begin = (uintptr_t) ptr;
    if (!ptr || !size || size > UINTPTR_MAX - begin) { return false; }
    std::lock_guard<std::mutex> lock(ggml_cuda_host_pin_mutex);
    return ggml_cuda_host_unpinned_locked(begin, size);
}

cudaError_t ggml_cuda_host_register(void * ptr, size_t size, unsigned int flags) {
    const uintptr_t begin = (uintptr_t) ptr;
    if (!ptr || !size || size > UINTPTR_MAX - begin) { return cudaErrorInvalidValue; }
    std::lock_guard<std::mutex> lock(ggml_cuda_host_pin_mutex);
    if (!ggml_cuda_host_unpinned_locked(begin, size)) {
        GGML_LOG_ERROR("%s: overlapping host registration rejected\n", __func__);
        return cudaErrorInvalidValue;
    }
    // Reserve bookkeeping before publishing a successful CUDA registration.
    try {
        if (!ggml_cuda_host_pins.emplace(begin, size).second) { return cudaErrorInvalidValue; }
    } catch (...) { return cudaErrorMemoryAllocation; }
    const cudaError_t err = cudaHostRegister(ptr, size, flags);
    if (err != cudaSuccess) { ggml_cuda_host_pins.erase(begin); }
    return err;
}

static bool ggml_cuda_host_pin(void * ptr, size_t size) {
    const cudaError_t err = ggml_cuda_host_register(ptr, size, cudaHostRegisterPortable | cudaHostRegisterMapped);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: failed to page-lock %.1f MiB: %s\n", __func__, size / 1048576.0, cudaGetErrorString(err));
        return false;
    }
    return true;
}

void ggml_cuda_host_unregister(void * ptr) {
    std::lock_guard<std::mutex> lock(ggml_cuda_host_pin_mutex);
    const auto found = ggml_cuda_host_pins.find((uintptr_t) ptr);
    if (found == ggml_cuda_host_pins.end()) {
        // not registered through ggml_cuda_host_register (or its registration failed): previous behavior
        if (cudaHostUnregister(ptr) != cudaSuccess) { (void) cudaGetLastError(); }
        return;
    }
    // Portable aliases can be read on any visible card. Drain them before unmapping.
    int previous = 0, count = 0;
    CUDA_CHECK(cudaGetDevice(&previous));
    CUDA_CHECK(cudaGetDeviceCount(&count));
    for (int device = 0; device < count; ++device) {
        CUDA_CHECK(cudaSetDevice(device));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    CUDA_CHECK(cudaSetDevice(previous));
    // A failed unregister must stop the caller before it can release the pages.
    CUDA_CHECK(cudaHostUnregister(ptr));
    ggml_cuda_host_pins.erase(found);
}

void ggml_cuda_host_unregister_batch(void * const * ptrs, size_t n) {
    std::lock_guard<std::mutex> lock(ggml_cuda_host_pin_mutex);
    bool drained = false;
    for (size_t i = 0; i < n; ++i) {
        const auto found = ggml_cuda_host_pins.find((uintptr_t) ptrs[i]);
        if (found == ggml_cuda_host_pins.end()) {
            if (cudaHostUnregister(ptrs[i]) != cudaSuccess) { (void) cudaGetLastError(); }
            continue;
        }
        if (!drained) {
            // Portable aliases can be read on any visible card: drain them once before the first unmap.
            int previous = 0, count = 0;
            CUDA_CHECK(cudaGetDevice(&previous));
            CUDA_CHECK(cudaGetDeviceCount(&count));
            for (int device = 0; device < count; ++device) {
                CUDA_CHECK(cudaSetDevice(device));
                CUDA_CHECK(cudaDeviceSynchronize());
            }
            CUDA_CHECK(cudaSetDevice(previous));
            drained = true;
        }
        CUDA_CHECK(cudaHostUnregister(ptrs[i]));
        ggml_cuda_host_pins.erase(found);
    }
}

static void ggml_cuda_host_unpin(void * ptr) {
    ggml_cuda_host_unregister(ptr);
}

// Caller holds the registry lock through enqueue, excluding concurrent changes
// to the source's registration boundaries. The owner's usual async source
// lifetime (including completion before unpin) is unchanged.
static cudaError_t ggml_cuda_memcpy_h2d_locked(void * dst, const void * src, size_t bytes, cudaStream_t stream) {
    uintptr_t begin = (uintptr_t)src;
    if (bytes > UINTPTR_MAX - begin || bytes > UINTPTR_MAX - (uintptr_t)dst) { return cudaErrorInvalidValue; }
    const uintptr_t end = begin + bytes;
    auto next = ggml_cuda_host_pins.upper_bound(begin);
    if (next != ggml_cuda_host_pins.begin()) {
        auto previous = std::prev(next);
        if (begin - previous->first < previous->second) { next = previous; }
    }
    while (begin < end) {
        uintptr_t stop = end;
        if (next != ggml_cuda_host_pins.end()) {
            if (begin < next->first) { stop = std::min(end, next->first); }
            else { stop = std::min(end, next->first + next->second); ++next; }
        }
        const size_t part = stop - begin;
        const cudaError_t err = cudaMemcpyAsync(dst, (const void *)begin, part, cudaMemcpyHostToDevice, stream);
        if (err != cudaSuccess) {
            GGML_LOG_ERROR("%s: source=%p destination=%p fragment_bytes=%zu: %s\n",
                    __func__, (const void *)begin, dst, part, cudaGetErrorString(err));
            return err;
        }
        dst = (char *)dst + part;
        begin = stop;
    }
    return cudaSuccess;
}

cudaError_t ggml_cuda_memcpy_h2d_async(void * dst, const void * src, size_t bytes, cudaStream_t stream) {
    std::lock_guard<std::mutex> lock(ggml_cuda_host_pin_mutex);
    return ggml_cuda_memcpy_h2d_locked(dst, src, bytes, stream);
}

static cudaError_t ggml_cuda_memcpy_h2d_2d_async(void * dst, size_t dst_pitch, const void * src, size_t src_pitch,
        size_t width, size_t height, cudaStream_t stream) {
    if (!width || !height) { return cudaSuccess; }
    if (width > src_pitch || width > dst_pitch ||
            (src_pitch && height - 1 > (SIZE_MAX - width) / src_pitch) ||
            (dst_pitch && height - 1 > (SIZE_MAX - width) / dst_pitch)) { return cudaErrorInvalidValue; }
    const size_t extent = (height - 1) * src_pitch + width;
    const uintptr_t begin = (uintptr_t)src;
    if (extent > UINTPTR_MAX - begin || (height - 1) * dst_pitch + width > UINTPTR_MAX - (uintptr_t)dst) {
        return cudaErrorInvalidValue;
    }
    std::lock_guard<std::mutex> lock(ggml_cuda_host_pin_mutex);
    auto next = ggml_cuda_host_pins.upper_bound(begin);
    bool split = next != ggml_cuda_host_pins.end() && next->first < begin + extent;
    if (next != ggml_cuda_host_pins.begin()) {
        const auto previous = std::prev(next);
        split = split || (begin - previous->first < previous->second &&
                extent > previous->second - (begin - previous->first));
    }
    if (!split) { return cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, width, height, cudaMemcpyHostToDevice, stream); }
    for (size_t row = 0; row < height; ++row) {
        const cudaError_t err = ggml_cuda_memcpy_h2d_locked((char *)dst + row * dst_pitch,
                (const char *)src + row * src_pitch, width, stream);
        if (err != cudaSuccess) { return err; }
    }
    return cudaSuccess;
}

#define GGML_LOG_WARN_ONCE(str) \
    { static std::once_flag warn_flag; std::call_once(warn_flag, []() { GGML_LOG_WARN(str); }); }

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// map a (possibly virtual) device id to the physical CUDA device that backs it
static int ggml_cuda_get_physical_device(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_device;
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
// Forward declarations for host-staged cross-GPU copy helpers
// (used by buffer ops before their definition site).
void ggml_cuda_set_device(int device) {
    // translate the (possibly virtual) device id to the physical CUDA device that backs it
    const int physical_device = ggml_cuda_get_physical_device(device);

    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (physical_device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(physical_device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

static bool ggml_cuda_env_flag(const char * name) {
    const char * env = getenv(name);
    return env != nullptr && std::atoi(env) != 0;
}

static int ggml_cuda_env_int(const char * name, int default_value) {
    const char * env = getenv(name);
    return env != nullptr ? std::atoi(env) : default_value;
}

static bool ggml_cuda_env_set(const char * name) {
    return getenv(name) != nullptr;
}

static bool ggml_cuda_unified_memory_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    return enabled;
}

static bool ggml_cuda_pinned_memory_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_NO_PINNED");
    return disabled;
}

static bool ggml_cuda_register_host_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_REGISTER_HOST");
    return enabled;
}

static bool ggml_cuda_fusion_disabled() {
    static const bool disabled = ggml_cuda_env_flag("GGML_CUDA_DISABLE_FUSION");
    return disabled;
}

static bool ggml_cuda_p2p_enabled() {
    static const bool enabled = ggml_cuda_env_set("GGML_CUDA_P2P");
    return enabled;
}

bool ggml_cuda_pool_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_POOL_DEBUG");
    return enabled;
}

static int ggml_cuda_op_offload_min_batch() {
    static const int min_batch = ggml_cuda_env_int("GGML_OP_OFFLOAD_MIN_BATCH", 32);
    return min_batch;
}

cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    if (ggml_cuda_unified_memory_enabled()) {
        err = cudaMallocManaged(ptr, size);
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
        }
#endif // defined(GGML_USE_HIP)
    } else {
        err = cudaMalloc(ptr, size);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(const char * devName) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    // Extract the base architecture model ("gfx908:sramecc+:xnack-" -> "908")
    std::string archName = devName;
    archName.erase(0, 3);
    archName = archName.substr(0, archName.find(':'));

    const auto hex = [](const std::string & s) { return (int) strtoul(s.c_str(), nullptr, 16); };

    int cc = 0;

    // tease out the version information
    if (archName.size() > 8) {
        // versions labeled generic use '-' as delimiter
        if (archName.compare(archName.size() - 8, 8, "-generic") == 0) {
            archName.resize(archName.size() - 8);
            const size_t sep = archName.find('-');
            cc = 0x100 * hex(archName.substr(0, sep));
            if (sep != std::string::npos) {
                cc += 0x10 * hex(archName.substr(sep + 1));
            }
        }
    } else if (archName.size() >= 3) {
        // ordinary IDs are the version in hex
        cc = hex(archName);
    }

    return GGML_CUDA_CC_OFFSET_AMD + cc;
}
#endif // defined(GGML_USE_HIP)

// GGML_CUDA_VRAM_CAP_MIB=N (test switch, default off): make each physical card act like an N MiB card for fit tests.
// GGML_CUDA_VRAM_CAP_CEIL_MIB=C (optional, default = the card's total): the card-wide ceiling the N MiB card is mapped
// into. At start a ballast of (C - N) MiB is taken with cudaMalloc and never freed; memory readers then see total = N
// and free = real free - (card total - C). Other processes' share (a desktop) counts inside N, as on a real desktop card.
// With C below the card total, an allocation past the N MiB room still succeeds physically (up to total - C more): the
// harness must judge fit by card-wide use <= C (e.g. a watchdog at C), not only by allocation failures.
// Fit testing only: SM count, memory speed, L2 and the PCIe link stay the big card's. Single-process, all cards capped.
// Fit rule: a "fits on an N MiB card" claim reads (card-wide peak use - ballast) <= N minus the desktop share. The
// health check passing alone is not a fit claim (bl-vramcap: c2 peak 21,118 - ballast 11,588 = c3 peak 9,530 MiB).
static int64_t g_ggml_cuda_vram_cap_mib = -1;   // -1 = not read yet, 0 = off
static size_t  g_ggml_cuda_vram_ballast[GGML_CUDA_MAX_DEVICES] = {};
static size_t  g_ggml_cuda_vram_slack[GGML_CUDA_MAX_DEVICES]   = {}; // card total - C

static int64_t ggml_cuda_vram_env_mib(const char * name) {
    const char * e = getenv(name);
    if (e == nullptr || *e == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long long v = strtoll(e, &end, 10);
    if (end == e || *end != '\0' || v <= 0) {
        GGML_LOG_ERROR("%s: %s='%s' is not a positive whole number of MiB\n", __func__, name, e);
        GGML_ABORT("bad VRAM cap value");
    }
    return (int64_t) v;
}

static int64_t ggml_cuda_vram_cap_mib() {
    if (g_ggml_cuda_vram_cap_mib < 0) {
        g_ggml_cuda_vram_cap_mib = ggml_cuda_vram_env_mib("GGML_CUDA_VRAM_CAP_MIB");
    }
    return g_ggml_cuda_vram_cap_mib;
}

static void ggml_cuda_vram_cap_apply(const ggml_cuda_device_info & info) {
    const int64_t cap_mib = ggml_cuda_vram_cap_mib();
    if (cap_mib <= 0) {
        return;
    }
    const int64_t ceil_mib = ggml_cuda_vram_env_mib("GGML_CUDA_VRAM_CAP_CEIL_MIB");
    for (int id = 0; id < info.physical_device_count; ++id) {
        CUDA_CHECK(cudaSetDevice(id));
        size_t free = 0, total = 0;
        CUDA_CHECK(cudaMemGetInfo(&free, &total));
        const size_t cap  = (size_t) cap_mib * 1024 * 1024;
        const size_t ceil = ceil_mib > 0 ? std::min(total, (size_t) ceil_mib * 1024 * 1024) : total;
        if (cap >= ceil) {
            GGML_LOG_WARN("%s: GGML_CUDA_VRAM_CAP_MIB=%lld is not below device %d ceiling %zu MiB: no cap\n",
                          __func__, (long long) cap_mib, id, ceil / (1024 * 1024));
            continue;
        }
        const size_t ballast = ceil - cap;
        void * ptr = nullptr;
        const cudaError_t err = ballast <= free ? cudaMalloc(&ptr, ballast) : cudaErrorMemoryAllocation;
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: GGML_CUDA_VRAM_CAP_MIB=%lld: device %d cannot take a %zu MiB ballast (free %zu of %zu MiB)\n",
                           __func__, (long long) cap_mib, id, ballast / (1024 * 1024), free / (1024 * 1024),
                           total / (1024 * 1024));
            GGML_ABORT("VRAM cap ballast failed");
        }
        g_ggml_cuda_vram_ballast[id] = ballast;
        g_ggml_cuda_vram_slack[id]   = total - ceil;
        const size_t room = free - ballast - std::min(free - ballast, total - ceil);
        GGML_LOG_INFO("%s: VRAM cap: device %d acts as a %lld MiB card inside a %zu MiB ceiling (ballast %zu MiB held, "
                      "%zu MiB free after it as reported, %zu MiB physical)\n", __func__, id, (long long) cap_mib,
                      ceil / (1024 * 1024), ballast / (1024 * 1024), room / (1024 * 1024), (free - ballast) / (1024 * 1024));
    }
    CUDA_CHECK(cudaSetDevice(0));
}

// with a cap: total = N, free = real free minus the slack above the ceiling (no-op without a ballast)
void ggml_cuda_vram_cap_adjust(int physical_device, size_t * free, size_t * total) {
    if (physical_device < 0 || physical_device >= GGML_CUDA_MAX_DEVICES || g_ggml_cuda_vram_ballast[physical_device] == 0) {
        return;
    }
    const size_t ballast = g_ggml_cuda_vram_ballast[physical_device], slack = g_ggml_cuda_vram_slack[physical_device];
    if (total) {
        *total -= std::min(*total, ballast + slack);
    }
    if (free) {
        *free -= std::min(*free, slack);
    }
}

cudaError_t ggml_cuda_mem_get_info_capped(size_t * free, size_t * total) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err == cudaSuccess) {
        err = cudaMemGetInfo(free, total);
    }
    if (err == cudaSuccess) {
        ggml_cuda_vram_cap_adjust(dev, free, total);
    }
    return err;
}

// P2P sanity probe (GGML_CUDA_P2P_PROBE=0 turns it off).
// Some IOMMU/ACS root complexes report cudaDeviceCanAccessPeer = 1 but drop or zero peer
// transfers, which gives silent garbage under layer/tensor split. After peer access is enabled, a 4 KiB pattern is
// copied peer-to-peer in both directions and read back; on a mismatch (or any CUDA error) peer access is disabled for
// that pair, so copies go through the driver's host-staged path. Runs once at init, never inside graph capture.
// GGML_CUDA_P2P_PROBE_FAIL=1 (test only) makes every probe report a mismatch.
static bool ggml_cuda_peer_broken_tab[GGML_CUDA_MAX_DEVICES][GGML_CUDA_MAX_DEVICES] = {{}};

static bool ggml_cuda_p2p_probe_pair(int a, int b) {
    constexpr size_t n = 1024; // 4 KiB of uint32
    std::vector<uint32_t> pat_a(n), pat_b(n), got(n);
    for (size_t i = 0; i < n; ++i) {
        pat_a[i] = 0x9E3779B9u * (uint32_t) (i + 1) ^ (0xA5000000u | (uint32_t) (a << 8 | b));
        pat_b[i] = ~pat_a[i] * 0x85EBCA6Bu + (uint32_t) i;
    }
    void * buf_a = nullptr;
    void * buf_b = nullptr;
    bool ok = true;
    const auto chk = [&](cudaError_t e) {
        if (e != cudaSuccess) {
            GGML_LOG_WARN("ggml_cuda_p2p_probe: CUDA error %s while probing peer copy %d <-> %d\n", cudaGetErrorString(e), a, b);
            (void) cudaGetLastError();
            ok = false;
        }
        return ok;
    };
    // a -> b and b -> a, each landing in a buffer that was pre-filled with something else
    ok = chk(cudaSetDevice(a)) && chk(cudaMalloc(&buf_a, n * sizeof(uint32_t))) &&
         chk(cudaSetDevice(b)) && chk(cudaMalloc(&buf_b, n * sizeof(uint32_t)));
    if (ok) {
        ok = chk(cudaSetDevice(a)) && chk(cudaMemcpy(buf_a, pat_a.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice)) &&
             chk(cudaSetDevice(b)) && chk(cudaMemcpy(buf_b, pat_b.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice)) &&
             chk(cudaSetDevice(a)) && chk(cudaMemcpyPeer(buf_b, b, buf_a, a, n * sizeof(uint32_t))) &&
             chk(cudaDeviceSynchronize()) &&
             chk(cudaSetDevice(b)) && chk(cudaMemcpy(got.data(), buf_b, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        ok = ok && got == pat_a;
        if (ok) {
            ok = chk(cudaMemcpy(buf_b, pat_b.data(), n * sizeof(uint32_t), cudaMemcpyHostToDevice)) &&
                 chk(cudaMemcpyPeer(buf_a, a, buf_b, b, n * sizeof(uint32_t))) &&
                 chk(cudaDeviceSynchronize()) &&
                 chk(cudaSetDevice(a)) && chk(cudaMemcpy(got.data(), buf_a, n * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            ok = ok && got == pat_b;
        }
    }
    if (buf_a) { (void) cudaSetDevice(a); (void) cudaFree(buf_a); }
    if (buf_b) { (void) cudaSetDevice(b); (void) cudaFree(buf_b); }
    (void) cudaGetLastError();
    // a sticky error (e.g. an IOMMU fault) cannot be cleared: stop here with a hint instead of a puzzling abort later
    for (int d : { a, b }) {
        const cudaError_t e = cudaSetDevice(d) == cudaSuccess ? cudaDeviceSynchronize() : cudaErrorInvalidDevice;
        if (e != cudaSuccess) {
            GGML_LOG_ERROR("ggml_cuda_p2p_probe: CUDA%d is unusable after probing peer copies %d <-> %d (%s); "
                           "run without GGML_CUDA_P2P or with GGML_CUDA_P2P_PROBE=0\n", d, a, b, cudaGetErrorString(e));
            GGML_ABORT("peer copy probe left a sticky CUDA error");
        }
    }
    if (ggml_cuda_env_flag("GGML_CUDA_P2P_PROBE_FAIL")) {
        ok = false;
    }
    return ok;
}

// true when the probe found the peer path between two physical devices broken (peer access was disabled for them)
static bool ggml_cuda_peer_broken(int a, int b) {
    return a >= 0 && b >= 0 && a < GGML_CUDA_MAX_DEVICES && b < GGML_CUDA_MAX_DEVICES && ggml_cuda_peer_broken_tab[a][b];
}

static bool ggml_cuda_p2p_probe_off() {
    return ggml_cuda_env_set("GGML_CUDA_P2P_PROBE") && !ggml_cuda_env_flag("GGML_CUDA_P2P_PROBE");
}

#if defined(GGML_USE_NCCL)
// NCCL builds without GGML_CUDA_P2P: NCCL enables peer access itself and picks its own P2P transport, so probe each
// pair with peer access enabled just for the probe (then restored). On a broken pair, NCCL_P2P_DISABLE=1 is set
// (unless the user set it) before any communicator exists, and the VMM pool skips that peer.
static void ggml_cuda_p2p_probe_nccl(const ggml_cuda_device_info & info) {
    if (ggml_cuda_p2p_probe_off()) {
        return;
    }
    for (int a = 0; a < info.physical_device_count; ++a) {
        for (int b = a + 1; b < info.physical_device_count; ++b) {
            int ab = 0, ba = 0;
            if (cudaDeviceCanAccessPeer(&ab, a, b) != cudaSuccess || cudaDeviceCanAccessPeer(&ba, b, a) != cudaSuccess || !ab || !ba) {
                (void) cudaGetLastError();
                continue;
            }
            bool enabled_ab = false, enabled_ba = false;
            if (cudaSetDevice(a) == cudaSuccess) { enabled_ab = cudaDeviceEnablePeerAccess(b, 0) == cudaSuccess; }
            if (cudaSetDevice(b) == cudaSuccess) { enabled_ba = cudaDeviceEnablePeerAccess(a, 0) == cudaSuccess; }
            (void) cudaGetLastError();
            const bool ok = ggml_cuda_p2p_probe_pair(a, b);
            if (enabled_ab) { (void) cudaSetDevice(a); (void) cudaDeviceDisablePeerAccess(b); }
            if (enabled_ba) { (void) cudaSetDevice(b); (void) cudaDeviceDisablePeerAccess(a); }
            (void) cudaGetLastError();
            if (!ok) {
                GGML_LOG_WARN("%s: peer copies between CUDA%d and CUDA%d return wrong data (IOMMU/ACS?): "
                              "NCCL_P2P_DISABLE=1, the VMM pool skips this peer\n", __func__, a, b);
                ggml_cuda_peer_broken_tab[a][b] = ggml_cuda_peer_broken_tab[b][a] = true;
#if defined(_WIN32)
                if (getenv("NCCL_P2P_DISABLE") == nullptr) { _putenv_s("NCCL_P2P_DISABLE", "1"); }
#else
                setenv("NCCL_P2P_DISABLE", "1", 0);
#endif
            }
        }
    }
}
#endif // defined(GGML_USE_NCCL)

static void ggml_cuda_p2p_probe(ggml_cuda_device_info & info) {
    if (ggml_cuda_p2p_probe_off()) {
        return;
    }
    for (int a = 0; a < info.physical_device_count; ++a) {
        for (int b = a + 1; b < info.physical_device_count; ++b) {
            if (!info.peer_access[a][b] && !info.peer_access[b][a]) {
                continue;
            }
            if (ggml_cuda_p2p_probe_pair(a, b)) {
                continue;
            }
            GGML_LOG_WARN("%s: peer copies between CUDA%d and CUDA%d return wrong data (IOMMU/ACS?): "
                          "peer access disabled for this pair, copies go through host memory\n", __func__, a, b);
            for (const auto & [from, to] : { std::pair<int, int>{a, b}, std::pair<int, int>{b, a} }) {
                if (info.peer_access[from][to]) {
                    (void) cudaSetDevice(from);
                    (void) cudaDeviceDisablePeerAccess(to);
                    (void) cudaGetLastError();
                    info.peer_access[from][to] = false;
                }
                ggml_cuda_peer_broken_tab[from][to] = true;
            }
        }
    }
}

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.physical_device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.physical_device_count <= GGML_CUDA_MAX_DEVICES);

    // by default expose exactly the physical devices; GGML_CUDA_DEVICES can request a different
    // number of (virtual) devices to emulate multi-GPU systems on a machine with fewer GPUs
    info.device_count = info.physical_device_count;

    const char * devices_env = getenv("GGML_CUDA_DEVICES");
    if (devices_env != nullptr && info.physical_device_count > 0) {
        const int requested = atoi(devices_env);
        if (requested > 0) {
            info.device_count = requested;
        } else {
            GGML_LOG_WARN("%s: ignoring invalid GGML_CUDA_DEVICES=\"%s\"\n", __func__, devices_env);
        }
    }

    if (info.device_count > GGML_CUDA_MAX_DEVICES) {
        GGML_LOG_WARN("%s: requested %d devices, clamping to GGML_CUDA_MAX_DEVICES=%d\n",
                      __func__, info.device_count, GGML_CUDA_MAX_DEVICES);
        info.device_count = GGML_CUDA_MAX_DEVICES;
    }

    // map each (virtual) device to a backing physical device (round-robin), assign each its index
    // among the (virtual) devices sharing that physical GPU, and store the per-physical share count
    int physical_share_count[GGML_CUDA_MAX_DEVICES] = {};
    GGML_ASSERT(info.device_count == 0 || info.physical_device_count > 0);
    for (int id = 0; id < info.device_count; ++id) {
        info.devices[id].physical_device = id % info.physical_device_count;
        info.devices[id].virtual_index  = physical_share_count[info.devices[id].physical_device]++;
    }

    int64_t total_vram = 0;
    for (int id = 0; id < info.physical_device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.physical_device_count, (size_t)(total_vram / (1024 * 1024)));
    if (info.device_count != info.physical_device_count) {
        GGML_LOG_INFO("%s: emulating %d virtual device(s) on %d physical device(s) (GGML_CUDA_DEVICES)\n",
                      __func__, info.device_count, info.physical_device_count);
    }
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        const int physical_id = info.devices[id].physical_device;

        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, physical_id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = physical_id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, physical_id));

        // a virtual device owns only a share of its physical GPU's memory; report that share so the
        // logged per-device VRAM sums to the physical total above.
        GGML_ASSERT(physical_share_count[physical_id] > 0);
        info.devices[id].physical_share_count = physical_share_count[physical_id];
        const size_t device_vram = prop.totalGlobalMem / info.devices[id].physical_share_count;
        const size_t device_vram_mib = device_vram / (1024 * 1024);

        info.default_tensor_split[id] = total_vram;
        total_vram += device_vram;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, physical_id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      device_vram_mib);
#elif defined(GGML_USE_MUSA)
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      device_vram_mib);
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(physical_id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    if (ggml_cuda_p2p_enabled()) {
        for (int id = 0; id < info.physical_device_count; ++id) {
            CUDA_CHECK(cudaSetDevice(id));
            for (int id_other = 0; id_other < info.physical_device_count; ++id_other) {
                if (id == id_other) {
                    continue;
                }
                int can_access_peer;
                CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
                if (can_access_peer) {
                    CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
                    info.peer_access[id][id_other] = true;
                }
            }
        }
        ggml_cuda_p2p_probe(info);
    }
#if defined(GGML_USE_NCCL)
    else {
        ggml_cuda_p2p_probe_nccl(info);
    }
#endif // defined(GGML_USE_NCCL)

    ggml_cuda_vram_cap_apply(info);

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

// buffer pool for cuda (legacy)
struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    static const int MAX_BUFFERS = 256;

    int device;
    struct ggml_cuda_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_cuda_buffer buffer_pool[MAX_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_cuda_pool_leg(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_leg() {
        clear_pool();
        GGML_ASSERT(pool_size == 0);
    }

    void clear_pool() {
        ggml_cuda_set_device(device);
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                CUDA_CHECK(cudaFree(b.ptr));
                pool_size -= b.size;
                b.ptr  = nullptr;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_CUDA_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_CUDA_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_cuda_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);
        look_ahead_size = 256 * ((look_ahead_size + 255)/256);
        ggml_cuda_set_device(device);
        cudaError_t err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            const size_t cached_bytes = pool_size;
            GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: alloc of %.2f MiB failed, flushing %.2f MiB of cached buffers and retrying\n",
                           device, look_ahead_size/1024.0/1024.0, cached_bytes/1024.0/1024.0);
            CUDA_CHECK(cudaDeviceSynchronize());
            clear_pool();
            err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
            if (err == cudaErrorMemoryAllocation) {
                // Last resort: surrender cache storage before aborting on allocation failure.

                (void)cudaGetLastError();
                if (ggml_moe_cache_trim(device) > 0) {
                    err = ggml_cuda_device_malloc(&ptr, look_ahead_size, device);
                }
            }
            if (err == cudaSuccess) {
                GGML_LOG_DEBUG(GGML_CUDA_NAME " pool[%d]: retry succeeded\n", device);
            }
        }
        CUDA_CHECK(err);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
#ifdef DEBUG_CUDA_MALLOC
        GGML_LOG_INFO("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, device, nnz,
                           (uint32_t)(max_size / 1024 / 1024), (uint32_t)(pool_size / 1024 / 1024), (uint32_t)(size / 1024 / 1024));
#endif
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_BUFFERS; ++i) {
            ggml_cuda_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    int physical_device;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t max_size = CUDA_POOL_VMM_MAX_SIZE;
    size_t granularity;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device),
        physical_device(ggml_cuda_get_physical_device(device)),
        granularity(ggml_cuda_info().devices[device].vmm_granularity) {
    }

    // A CUDA graph can retain pool addresses after its temporary handles are
    // destroyed. The caller must discard graphs and quiesce this backend first.
    size_t trim_unused() {
        if (pool_used != 0 || pool_size == 0) {
            return 0;
        }
        const size_t released = pool_size;
        ggml_cuda_set_device(device);
#if defined(GGML_USE_HIP)
        for (const auto & mapping : mappings) {
            CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
        }
        mappings.clear();
#else
        CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
        pool_size = 0;
        return released;
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            if (pool_size != 0) {
                CU_CHECK(cuMemUnmap(pool_addr, pool_size));
            }
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, max_size));
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CUresult err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                while (err == CUDA_ERROR_OUT_OF_MEMORY && (max_size >> 1) >= reserve_size && (max_size >> 1) >= granularity) {
                    max_size >>= 1;
                    err = cuMemAddressReserve(&pool_addr, max_size, 0, 0, 0);
                }
                CU_CHECK(err);
                if (max_size < CUDA_POOL_VMM_MAX_SIZE) {
                    GGML_LOG_WARN(GGML_CUDA_NAME " pool[%d]: reserved %.2f GiB of virtual memory instead of %.2f GiB\n",
                                  device, max_size / (1024.0 * 1024.0 * 1024.0), CUDA_POOL_VMM_MAX_SIZE / (1024.0 * 1024.0 * 1024.0));
                }
            }

            GGML_ASSERT(pool_size + reserve_size <= max_size);

            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = physical_device;
            CUmemGenericAllocationHandle handle;
            // On OOM, surrender MoE cache storage and retry once. cuMemCreate is
            // a driver-API call, so on CUDA it returns CUresult while
            // cudaErrorMemoryAllocation is a runtime-API cudaError_t; comparing
            // them is -Werror=enum-compare even though both happen to be 2. On
            // HIP and MUSA the vendor headers alias cuMemCreate onto the runtime
            // error type, so the runtime constant is the correct one there.
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
            const auto cu_err_out_of_memory = cudaErrorMemoryAllocation;
#else
            const CUresult cu_err_out_of_memory = CUDA_ERROR_OUT_OF_MEMORY;
#endif
            auto create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            if (create_result == cu_err_out_of_memory &&
                ggml_moe_cache_trim(device) > 0) {
                create_result = cuMemCreate(&handle, reserve_size, &prop, 0);
            }
            CU_CHECK(create_result);

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // VMM Bug fix for P2P access if GGML_CUDA_P2P is set, or if NCCL build
            bool use_peer_access = ggml_cuda_p2p_enabled();
#if defined(GGML_USE_NCCL)
            use_peer_access = true;
#endif // defined(GGML_USE_NCCL)

            if (use_peer_access) {
                // NCCL implicitly enables peer access (cudaDeviceEnablePeerAccess), and
                // GGML_CUDA_P2P enables it explicitly. Unlike cudaMalloc buffers, VMM
                // allocations do not become peer-accessible from that alone, so access
                // must be granted explicitly here. With virtual devices, grant access
                // on the backing *physical* devices (deduplicated, since several
                // virtual devices can map to the same physical GPU).
                std::vector<CUmemAccessDesc> access_descs;
                bool physical_seen[GGML_CUDA_MAX_DEVICES] = {};
                const int device_count = ggml_cuda_info().device_count;
                for (int id = 0; id < device_count; ++id) {
                    const int id_physical = ggml_cuda_get_physical_device(id);
                    if (id_physical != physical_device) {
                        int can_access_peer = 0;
                        CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id_physical, physical_device));
                        if (!can_access_peer || ggml_cuda_peer_broken(id_physical, physical_device)) {
                            continue;
                        }
                    }
                    if (physical_seen[id_physical]) {
                        continue;
                    }
                    physical_seen[id_physical] = true;
                    CUmemAccessDesc access = {};
                    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                    access.location.id = id_physical;
                    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                    access_descs.push_back(access);
                }
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, access_descs.data(), access_descs.size()));
            } else {
                // set access for non P2P
                CUmemAccessDesc access = {};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                access.location.id = physical_device;
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                CU_CHECK(cuMemSetAccess(start_ptr, reserve_size, &access, 1));
            }

            // add to the pool
            pool_size += reserve_size;

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }
};
#endif // defined(GGML_USE_VMM)

// Debug pool for NVIDIA compute-sanitizer, e.g.
// `GGML_CUDA_POOL_DEBUG=1 compute-sanitizer --tool memcheck ./build/bin/test-backend-ops -b CUDA0`
// Allocations are exact-size and freed on release,
// allowing memcheck to catch out-of-bounds and use-after-free.
struct ggml_cuda_pool_debug : public ggml_cuda_pool {
    int device;
    size_t pool_size = 0;       // leak check (error if not zero at destruction)

    explicit ggml_cuda_pool_debug(int device) :
        device(device) {
    }

    ~ggml_cuda_pool_debug() {
        GGML_ASSERT(pool_size == 0);
    }

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr;
        CUDA_CHECK(ggml_cuda_device_malloc(&ptr, size, device));
        *actual_size = size;
        pool_size += size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ptr));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
    if (ggml_cuda_pool_debug_enabled()) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_debug(device));
    }
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// [FIT12 overhead] One scratch pool for two backend contexts on the same device whose graphs never run at the same time
// (a target context and its MTP draft context with shared compute buffers: each synchronizes the other before it
// computes). Each context keeps a forwarding entry in its pools[][] slot; the pool itself lives as long as either
// context. The high-water mark becomes max(target, draft) instead of the sum. Requested by llama by default (LLAMA_SHARED_POOL=0 opts out).
struct ggml_cuda_pool_shared_ref : public ggml_cuda_pool {
    std::shared_ptr<ggml_cuda_pool> pool;

    explicit ggml_cuda_pool_shared_ref(std::shared_ptr<ggml_cuda_pool> pool) : pool(std::move(pool)) {}

    void * alloc(size_t size, size_t * actual_size) override {
        return pool->alloc(size, actual_size);
    }

    void free(void * ptr, size_t size) override {
        pool->free(ptr, size);
    }
};

struct ggml_cuda_pool_borrowed : public ggml_cuda_pool {
    ggml_borrowed_arena arena;

    explicit ggml_cuda_pool_borrowed(std::vector<ggml_borrowed_arena::span> spans) : arena(std::move(spans)) {}

    void * alloc(size_t size, size_t * actual_size) override {
        void * ptr = arena.alloc(size, actual_size);
        GGML_ASSERT(ptr != nullptr && "borrowed CUDA scratch exceeded preflight");
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        GGML_ASSERT(arena.free(ptr, size));
    }
};

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

void ggml_backend_cuda_context::release_scratch(bool preserve_blas) {
    if (scratch_borrowed) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && (CUBLAS_VER_MAJOR > 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR >= 2))
        if (cublas_handles[device][0]) {
            CUBLAS_CHECK(cublasSetWorkspace(cublas_handles[device][0], cublas_workspaces[device][0], cublas_workspace_sizes[device]));
        }
#endif
        scratch_borrowed = false;
        borrowed_blas_workspace = nullptr;
    }
    // The cache buffers are raw device allocations, not pool memory: the VMM pool frees strict
    // LIFO and these are taken while transient pool allocations sit below them, so free order
    // here does not matter.
    auto free_buf = [](char * ptr, int dev) {
        if (ptr != nullptr) {
            ggml_cuda_set_device(dev);
            CUDA_CHECK(cudaFree(ptr));
        }
    };

    for (const auto & e : q8_cache.entries) {
        free_buf(e.ptr, e.dev);
    }
    for (const auto & r : q8_cache.retired) {
        free_buf(r.ptr, r.dev);
    }
    free_buf(i8qk_flags.ptr, i8qk_flags.dev);
    free_buf(mmq_prefill_cache.ptr, mmq_prefill_cache.dev);
    for (const auto & r : mmq_prefill_cache.retired) {
        free_buf(r.ptr, r.dev);
    }
    free_buf(ink_situq.ptr, ink_situq.dev);
    for (const auto & r : ink_situq.retired) {
        free_buf(r.ptr, r.dev);
    }
    free_buf(tq_rot_cache.ptr, tq_rot_cache.dev);
    for (const auto & r : tq_rot_cache.retired) {
        free_buf(r.ptr, r.dev);
    }
    for (const auto & e : ai_prep_cache.entries) {
        free_buf(e.ptr, e.dev);
    }
    for (const auto & r : ai_prep_cache.retired) {
        free_buf(r.ptr, r.dev);
    }
    for (const auto & t : moe_tables) {
        free_buf((char *) t.ptr, t.dev);
    }
    for (const auto & r : moe_tables_retired) {
        free_buf(r.ptr, r.dev);
    }
    for (const auto & s : moe_slabs) {
        free_buf((char *) s.slab,        s.dev);
        free_buf((char *) s.slot_expert, s.dev);
        free_buf((char *) s.claim,       s.dev);
        free_buf((char *) s.hit,         s.dev);
        free_buf((char *) s.won,         s.dev);
        free_buf((char *) s.miss_expert, s.dev);
        free_buf((char *) s.miss_slot,   s.dev);
        free_buf((char *) s.n_miss,      s.dev);
    }

    q8_cache = {};
    i8qk_flags = {};
    i8qk_mask_graph = nullptr;
    mmq_prefill_cache = {};
    ink_situq = {};
    tq_rot_cache = {};
    ai_prep_cache = {};
    moe_tables.clear();
    moe_tables_retired.clear();
    moe_slabs.clear();
    ggml_cuda_prefill_glue_free(this);

    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            pools[i][j].reset();
            if (!preserve_blas && cublas_handles[i][j] != nullptr) {
                ggml_cuda_set_device(i);
                CUBLAS_CHECK(cublasDestroy(cublas_handles[i][j]));
                cublas_handles[i][j] = nullptr;
            }
            if (!preserve_blas && cublas_workspaces[i][j] != nullptr) {
                ggml_cuda_set_device(i);
                CUDA_CHECK(cudaFree(cublas_workspaces[i][j]));
                cublas_workspaces[i][j] = nullptr;
            }
        }
    }
}

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });
    // per-context device caches: cudaFree only after no other context is mid-capture (same rule as graph_reset / pool_trim)
    ggml_cuda_ink_ai4_preq_free(this);
    ggml_cuda_ai4_exp_turbo_free(this);
    ggml_cuda_prefill_glue_free(this);
    ggml_cuda_moe_distinct_stats_flush();

    // [OPT9] which AI+ drop-in fusions ran (graph builds/captures, not replays); only with one of the switches on
    if (ggml_cuda_ai_fuse_act_enabled() || ggml_cuda_ai_fuse_glu_enabled() || ggml_cuda_ai_mmv_group_spec_enabled()) {
        GGML_LOG_INFO("AI+ fuse: device %d: norm_q %lld, glu_q %lld, dense_glu %lld, dense_glu_q8 %lld, group_spec %lld, prep_hits %lld\n",
                      device, (long long) fusion_stats.ai_fuse_norm_q, (long long) fusion_stats.ai_fuse_glu_q,
                      (long long) fusion_stats.ai_fuse_dense_glu, (long long) fusion_stats.ai_fuse_dense_glu_q8,
                      (long long) fusion_stats.ai_mmv_group_spec, (long long) fusion_stats.ai_prep_hits);
    }
    // [#136] fold (default on): how often each fold matched (graph builds/captures, not replays)
    if (ggml_cuda_exl3_glue_fold_enabled() && fusion_stats.exl3_fold_norm + fusion_stats.exl3_fold_add + fusion_stats.exl3_fold_gu > 0) {
        GGML_LOG_INFO("EXL3 glue fold: device %d: norm %lld, residual add %lld, fused gate|up %lld, #74 bridge %lld\n", device,
                      (long long) fusion_stats.exl3_fold_norm, (long long) fusion_stats.exl3_fold_add,
                      (long long) fusion_stats.exl3_fold_gu, (long long) fusion_stats.exl3_ffn_bridge);
    }

    release_scratch();

    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11080
        if (cublaslt_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasLtDestroy(cublaslt_handles[i]));
        }
#endif
    }
}


// cuda buffer

struct ggml_backend_cuda_phase_arena;
static void ggml_backend_cuda_phase_arena_release(ggml_backend_cuda_phase_arena_t arena);
static const char * ggml_backend_cuda_phase_arena_buffer_type_get_name(
    ggml_backend_buffer_type_t buft);

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    ggml_backend_cuda_phase_arena_t arena = nullptr;
    ggml_cuda_elastic * elastic = nullptr; // fork (SURGE-cache): VMM pages that can be unmapped, see elastic-buf.cuh
    std::string name;

    // TQ4_1S load-time q8_0 conversion bookkeeping (see ggml_tq_convert_q8). Pointers are only
    // compared, never dereferenced from these sets.
    std::unordered_set<const ggml_tensor *> tq_keep_native; // bases viewed before their data arrived
    std::unordered_set<const ggml_tensor *> tq_converted;   // bases rewritten to q8_0 in place

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ggml_backend_cuda_buffer_context(
            int device, void * dev_ptr, ggml_backend_cuda_phase_arena_t arena) :
        device(device), dev_ptr(dev_ptr), arena(arena),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context();
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static bool ggml_tq_convert_q8();

// The TQ4_1S -> q8_0 load-time conversion (ggml_backend_cuda_buffer_set_tensor) rewrites the base
// tensor's bytes, type and strides in place. A view keeps the TQ4_1S type and the TQ4_1S strides and
// offset it was created with, so after the conversion it would read q8_0 bytes as TQ4_1S blocks
// (garbage scales, NaN). Keep views consistent with their base:
//  - view created before the base's data arrived: mark the base so the conversion skips it and the
//    tensor stays native TQ4_1S (the native kernels handle it; the q8_0-sized allocation is only
//    padding then). The TQ4_1S sources of an op whose result is that view stay native with it;
//  - view created after the conversion: rewrite the view to the base's q8_0 layout. TQ4_1S and q8_0
//    both hold 32 values per block, so block-aligned byte offsets and strides scale by 34/20.
static void ggml_backend_cuda_buffer_tq_view_follow_base(ggml_backend_cuda_buffer_context * ctx, ggml_tensor * tensor) {
    if (tensor->type != GGML_TYPE_TQ4_1S || !ggml_tq_convert_q8()) {
        return;
    }
    const ggml_tensor * base = tensor->view_src;
    if (base->type == GGML_TYPE_TQ4_1S) {
        ctx->tq_keep_native.insert(base);
        // A view that is an op result (CPY into its dst) pairs the base with the op's other sources.
        // Keep their TQ4_1S sources native too so the op sees one format. The sources are operands
        // of the tensor being initialised, so they are alive here.
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            const ggml_tensor * src = tensor->src[i];
            if (src != nullptr && src->type == GGML_TYPE_TQ4_1S) {
                ctx->tq_keep_native.insert(src->view_src != nullptr ? src->view_src : src);
            }
        }
        return;
    }
    if (base->type != GGML_TYPE_Q8_0 || ctx->tq_converted.count(base) == 0) {
        return;
    }
    const size_t tb = sizeof(block_tq4_1s);
    const size_t qb = sizeof(block_q8_0);
    bool aligned = tensor->nb[0] == tb && tensor->view_offs % tb == 0;
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        aligned = aligned && tensor->nb[i] % tb == 0;
    }
    if (!aligned) {
        GGML_ABORT("%s: view '%s' of a TQ4_1S tensor converted to q8_0 is not block aligned; "
                   "set GGML_TQ_NATIVE=1 to keep TQ4_1S weights native", __func__, tensor->name);
    }
    tensor->type = GGML_TYPE_Q8_0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        tensor->nb[i] = tensor->nb[i] / tb * qb;
    }
    tensor->view_offs = tensor->view_offs / tb * qb;
    tensor->data      = (char *) base->data + tensor->view_offs;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        ggml_backend_cuda_buffer_tq_view_follow_base(ctx, tensor);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemsetAsync((char *)tensor->data + original_size, 0, padded_size - original_size, cudaStreamPerThread));
            CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8p_to_blocks(tensor);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// TQ4_1S load-time q8_0 conversion: ON by default for best prefill speed.
// Native TQ4_1S decode is faster (+29-33%) but prefill is 2× slower because
// cuBLAS dequant-to-f16 requires per-element inverse WHT.
// Opt-out: GGML_TQ_NATIVE=1 for decode-heavy workloads (saves 1.7× VRAM).
static bool ggml_tq_convert_q8() {
    static int val = -1;
    if (val == -1) {
        const char * env = getenv("GGML_TQ_NATIVE");
        val = (env && env[0] == '1') ? 0 : 1;  // default ON, GGML_TQ_NATIVE=1 disables
    }
    return val == 1;
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8p_to_blocks(tensor);
    // TQ4_1S → q8_0 load-time conversion (default on, GGML_TQ_NATIVE=1 disables). Skipped for views
    // and for bases that already have a view (see ggml_backend_cuda_buffer_tq_view_follow_base).
    if (ggml_tq_convert_q8() && tensor->type == GGML_TYPE_TQ4_1S && offset == 0 && size == ggml_nbytes(tensor) &&
            tensor->view_src == nullptr && ctx->tq_keep_native.count(tensor) == 0) {
        const int64_t n_elements = ggml_nelements(tensor);

        // Upload TQ4_1S to a temp GPU buffer
        void * tmp_tq4;
        CUDA_CHECK(cudaMalloc(&tmp_tq4, size));
        CUDA_CHECK(ggml_cuda_memcpy_h2d_async(tmp_tq4, data, size, cudaStreamPerThread));

        // Convert TQ4_1S (tmp) → q8_0 (tensor->data, which has q8_0-sized allocation)
        ggml_cuda_convert_tq4_1s_to_q8_0(tmp_tq4, tensor->data, n_elements, cudaStreamPerThread);
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));

        CUDA_CHECK(cudaFree(tmp_tq4));

        // Update tensor metadata to q8_0
        ctx->tq_converted.insert(tensor);
        tensor->type = GGML_TYPE_Q8_0;
        tensor->nb[0] = ggml_type_size(GGML_TYPE_Q8_0);
        tensor->nb[1] = tensor->nb[0] * (tensor->ne[0] / ggml_blck_size(GGML_TYPE_Q8_0));
        for (int i = 2; i < GGML_MAX_DIMS; i++) {
            tensor->nb[i] = tensor->nb[i-1] * tensor->ne[i-1];
        }

        return;
    }

    CUDA_CHECK(ggml_cuda_memcpy_h2d_async((char *) tensor->data + offset, data, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8p_to_blocks(tensor);
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8p_to_blocks(tensor);
    CUDA_CHECK(ggml_cuda_memcpy_h2d_2d_async(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    ggml_cuda_q8p_to_blocks(tensor);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_cuda_q8p_to_blocks(tensors[i]);
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            (char *) tensors[i]->data + offsets[i],
            data[i],
            sizes[i],
            cudaMemcpyHostToDevice,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);

    if (!ggml_cuda_pinned_memory_disabled() &&
            ggml_cuda_get_tensor_n(ctx->device, tensors, data, offsets, sizes, n_tensors)) {
        return;
    }

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_cuda_q8p_to_blocks(tensors[i]);
        if (sizes[i] == 0) {
            continue;
        }
        CUDA_CHECK(cudaMemcpyAsync(
            data[i],
            (const char *) tensors[i]->data + offsets[i],
            sizes[i],
            cudaMemcpyDeviceToHost,
            cudaStreamPerThread));
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_cuda_q8p_to_blocks(src);
    ggml_cuda_q8p_to_blocks(dst);
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else if (ggml_cuda_info().peer_access[src_ctx->device][dst_ctx->device]) {
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_ctx->device, src->data, src_ctx->device, ggml_nbytes(src), cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static bool ggml_backend_cuda_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        if (!ggml_backend_buffer_is_cuda(src_buf)) {
            return false;
        }
    }

#ifdef GGML_CUDA_NO_PEER_COPY
    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical != dst_physical) {
            return false;
        }
    }
#endif

    ggml_cuda_set_device(dst_ctx->device);

    for (size_t i = 0; i < n_tensors; i++) {
        ggml_backend_buffer_t src_buf = srcs[i]->view_src ? srcs[i]->view_src->buffer : srcs[i]->buffer;
        ggml_backend_buffer_t dst_buf = dsts[i]->view_src ? dsts[i]->view_src->buffer : dsts[i]->buffer;
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src_buf->context;
        ggml_backend_cuda_buffer_context * dst_ctx_i = (ggml_backend_cuda_buffer_context *)dst_buf->context;
        const int src_physical = ggml_cuda_get_physical_device(src_ctx->device);
        const int dst_physical = ggml_cuda_get_physical_device(dst_ctx_i->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            GGML_ABORT("peer copy not supported");
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dsts[i]->data, dst_physical, srcs[i]->data, src_physical, ggml_nbytes(srcs[i]), cudaStreamPerThread));
#endif
        }
    }

    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    return true;
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ctx->elastic != nullptr) {
        ggml_cuda_elastic_clear(ctx->elastic, value); // unmapped pages take the value when they are mapped
        return;
    }
    CUDA_CHECK(cudaMemset(ctx->dev_ptr, value, buffer->size));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ ggml_backend_cuda_buffer_set_tensor_n,
    /* .get_tensor_n    = */ ggml_backend_cuda_buffer_get_tensor_n,
    /* .cpy_tensor_n    = */ ggml_backend_cuda_buffer_cpy_tensor_n,
};

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_elastic_buffer_type_get_name(ggml_backend_buffer_type_t buft);

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name ||
        buft->iface.get_name == ggml_backend_cuda_phase_arena_buffer_type_get_name ||
        buft->iface.get_name == ggml_backend_cuda_elastic_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    ggml_cuda_set_device(buft_ctx->device);

    void * dev_ptr;
    cudaError_t err = ggml_cuda_device_malloc(&dev_ptr, size, buft_ctx->device);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n", __func__, size / 1024.0 / 1024.0, buft_ctx->device, cudaGetErrorString(err));
        if (g_ggml_cuda_vram_ballast[ggml_cuda_get_physical_device(buft_ctx->device)] > 0) {
            GGML_LOG_ERROR("%s: this config does not fit the GGML_CUDA_VRAM_CAP_MIB=%lld MiB card\n", __func__, (long long) ggml_cuda_vram_cap_mib());
        }
        return nullptr;
    }

    ggml_backend_cuda_buffer_context * ctx = new ggml_backend_cuda_buffer_context(buft_ctx->device, dev_ptr);

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size_for_device(
        int device, const ggml_tensor * tensor) {
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_cuda_flash_attn_ext_get_alloc_size(device, tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    // [TAG_ALLOC_SIZE_EXPAND]
    // TQ4_1S → q8_0 load-time conversion: allocate q8_0-sized space if opted in
    if (ggml_tq_convert_q8() && tensor->type == GGML_TYPE_TQ4_1S) {
        // q8_0 block: 34 bytes per 32 elements. TQ4_1S block: 20 bytes per 32 elements.
        const int64_t n_blocks = ggml_nelements(tensor) / QK_TQ4_1S;
        size = n_blocks * sizeof(block_q8_0);
    }

    // Fractional row-scale kernels read complete slabs, with no generic row padding.
    if (ggml_is_quantized(tensor->type) && tensor->type != GGML_TYPE_AIF25_U2 && tensor->type != GGML_TYPE_AIF175_U2 &&
        tensor->type != GGML_TYPE_AIF25_U2_512) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    auto * buft_ctx = static_cast<ggml_backend_cuda_buffer_type_context *>(buft->context);
    return ggml_backend_cuda_buffer_type_get_alloc_size_for_device(buft_ctx->device, tensor);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

struct ggml_backend_cuda_phase_arena {
    int device = 0;
    void * data = nullptr;
    size_t size = 0;
    size_t compute_offset = 0;
    size_t compute_size = 0;
    bool compute_leased = false;
    size_t kv_size = 0;
    bool kv_leased = false;
    std::atomic<uint32_t> references{1};
    std::mutex mutex;
    std::string name;
    ggml_backend_buffer_type buffer_type{};
};

static void ggml_backend_cuda_phase_arena_acquire(ggml_backend_cuda_phase_arena_t arena) {
    arena->references.fetch_add(1, std::memory_order_relaxed);
}

static bool ggml_backend_cuda_phase_arena_bind_kv(
        ggml_backend_cuda_phase_arena_t arena, size_t size) {
    if (arena == nullptr || size == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(arena->mutex);
    if (arena->kv_leased || arena->compute_size == 0 || size > arena->compute_offset) {
        return false;
    }
    arena->kv_size = size;
    arena->kv_leased = true;
    ggml_backend_cuda_phase_arena_acquire(arena);
    return true;
}

static bool ggml_backend_cuda_phase_arena_can_resize_kv(
        ggml_backend_cuda_phase_arena_t arena, size_t size) {
    if (arena == nullptr || size == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(arena->mutex);
    return arena->kv_leased && size <= arena->compute_offset;
}

static void ggml_backend_cuda_phase_arena_resize_kv(
        ggml_backend_cuda_phase_arena_t arena, size_t size) {
    std::lock_guard<std::mutex> lock(arena->mutex);
    GGML_ASSERT(arena->kv_leased && size != 0 && size <= arena->compute_offset);
    arena->kv_size = size;
}

static void ggml_backend_cuda_phase_arena_unbind_kv(
        ggml_backend_cuda_phase_arena_t arena) {
    if (arena == nullptr) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(arena->mutex);
        GGML_ASSERT(arena->kv_leased);
        arena->kv_size = 0;
        arena->kv_leased = false;
    }
    ggml_backend_cuda_phase_arena_release(arena);
}

static void ggml_backend_cuda_phase_arena_release(ggml_backend_cuda_phase_arena_t arena) {
    if (arena == nullptr || arena->references.fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return;
    }

    ggml_cuda_set_device(arena->device);
    CUDA_CHECK(cudaFree(arena->data));
    delete arena;
}

ggml_backend_cuda_buffer_context::~ggml_backend_cuda_buffer_context() {
    if (elastic != nullptr) {
        ggml_cuda_elastic_destroy(elastic);
        return;
    }
    if (arena == nullptr) {
        CUDA_CHECK(cudaFree(dev_ptr));
        return;
    }

    {
        std::lock_guard<std::mutex> lock(arena->mutex);
        GGML_ASSERT(arena->compute_leased);
        arena->compute_leased = false;
    }
    ggml_backend_cuda_phase_arena_release(arena);
}

static const char * ggml_backend_cuda_phase_arena_buffer_type_get_name(
        ggml_backend_buffer_type_t buft) {
    auto * arena = static_cast<ggml_backend_cuda_phase_arena_t>(buft->context);
    return arena->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_cuda_phase_arena_buffer_type_alloc(
        ggml_backend_buffer_type_t buft, size_t size) {
    auto * arena = static_cast<ggml_backend_cuda_phase_arena_t>(buft->context);
    std::lock_guard<std::mutex> lock(arena->mutex);
    if (size == 0 || size > arena->compute_size || arena->compute_leased) {
        return nullptr;
    }

    arena->compute_leased = true;
    ggml_backend_cuda_phase_arena_acquire(arena);
    void * data = static_cast<char *>(arena->data) + arena->compute_offset;
    auto * context = new ggml_backend_cuda_buffer_context(arena->device, data, arena);
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, context, size);
}

static size_t ggml_backend_cuda_phase_arena_buffer_type_alignment(
        ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 128;
}

static size_t ggml_backend_cuda_phase_arena_buffer_type_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    auto * arena = static_cast<ggml_backend_cuda_phase_arena_t>(buft->context);
    return ggml_backend_cuda_buffer_type_get_alloc_size_for_device(arena->device, tensor);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_phase_arena_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_phase_arena_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_phase_arena_buffer_type_alloc,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_cuda_phase_arena_buffer_type_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_cuda_phase_arena_buffer_type_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

ggml_backend_cuda_phase_arena_t ggml_backend_cuda_phase_arena_new(int device, size_t size) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count() || size == 0) {
        return nullptr;
    }

    ggml_cuda_set_device(device);
    void * data = nullptr;
    const cudaError_t error = cudaMalloc(&data, size);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB phase arena on device %d failed: %s\n",
            __func__, size/1024.0/1024.0, device, cudaGetErrorString(error));
        return nullptr;
    }

    auto * arena = new ggml_backend_cuda_phase_arena;
    arena->device = device;
    arena->data = data;
    arena->size = size;
    arena->name = GGML_CUDA_NAME "_Phase_Arena" + std::to_string(device);
    arena->buffer_type = {
        /* .iface   = */ ggml_backend_cuda_phase_arena_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ arena,
    };
    return arena;
}

void ggml_backend_cuda_phase_arena_free(ggml_backend_cuda_phase_arena_t arena) {
    ggml_backend_cuda_phase_arena_release(arena);
}

size_t ggml_backend_cuda_phase_arena_size(ggml_backend_cuda_phase_arena_t arena) {
    return arena == nullptr ? 0 : arena->size;
}

// fork (SURGE-cache, elastic KV): a CUDA buffer type whose buffers are VMM ranges with unmappable pages
// (elastic-buf.cuh). Same buffer interface and kernels as the plain CUDA buffer; only the backing differs.
struct ggml_backend_cuda_elastic_buft_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_elastic_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return static_cast<ggml_backend_cuda_elastic_buft_context *>(buft->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_cuda_elastic_buffer_type_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    auto * bctx = static_cast<ggml_backend_cuda_elastic_buft_context *>(buft->context);
    ggml_cuda_set_device(bctx->device);
    void * base = nullptr;
    ggml_cuda_elastic * e = ggml_cuda_elastic_create(bctx->device, ggml_cuda_get_physical_device(bctx->device), size, &base);
    if (e == nullptr) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: mapping %.2f MiB of elastic VMM memory on device %d failed\n", __func__, size/1024.0/1024.0, bctx->device);
        return nullptr;
    }
    auto * ctx = new ggml_backend_cuda_buffer_context(bctx->device, base);
    ctx->elastic = e;
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_elastic_buffer_type_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return 128;
}

static size_t ggml_backend_cuda_elastic_buffer_type_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    return ggml_backend_cuda_buffer_type_get_alloc_size_for_device(
        static_cast<ggml_backend_cuda_elastic_buft_context *>(buft->context)->device, tensor);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_elastic_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_elastic_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_elastic_buffer_type_alloc,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_cuda_elastic_buffer_type_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_cuda_elastic_buffer_type_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ nullptr,
};

static ggml_backend_buffer_type_t ggml_backend_cuda_elastic_buffer_type(int device) {
#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static std::mutex mutex;
    static ggml_backend_buffer_type types[GGML_CUDA_MAX_DEVICES];
    static ggml_backend_cuda_elastic_buft_context ctxs[GGML_CUDA_MAX_DEVICES];
    static bool init[GGML_CUDA_MAX_DEVICES] = {};
    if (device < 0 || device >= ggml_backend_cuda_get_device_count() || !ggml_cuda_info().devices[device].vmm) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex);
    if (!init[device]) {
        ctxs[device]  = { device, GGML_CUDA_NAME + std::to_string(device) + "_Elastic" };
        types[device] = {
            /* .iface   = */ ggml_backend_cuda_elastic_buffer_type_interface,
            /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
            /* .context = */ &ctxs[device],
        };
        init[device] = true;
    }
    return &types[device];
#else
    GGML_UNUSED(device);
    return nullptr;
#endif
}

static ggml_cuda_elastic * ggml_backend_cuda_buffer_elastic(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr || buffer->iface.free_buffer != ggml_backend_cuda_buffer_free_buffer) {
        return nullptr;
    }
    return static_cast<ggml_backend_cuda_buffer_context *>(buffer->context)->elastic;
}

bool ggml_backend_cuda_phase_arena_set_compute(
        ggml_backend_cuda_phase_arena_t arena, size_t offset, size_t size) {
    if (arena == nullptr || size == 0 || offset % 128 != 0 ||
            offset > arena->size || size > arena->size - offset) {
        return false;
    }

    std::lock_guard<std::mutex> lock(arena->mutex);
    if (arena->compute_leased || (arena->kv_leased && offset < arena->kv_size)) {
        return false;
    }
    arena->compute_offset = offset;
    arena->compute_size = size;
    return true;
}

ggml_backend_buffer_type_t ggml_backend_cuda_phase_arena_buffer_type(
        ggml_backend_cuda_phase_arena_t arena) {
    return arena == nullptr ? nullptr : &arena->buffer_type;
}

// Communication context for multi-GPU AllReduce during tensor parallelism.
//
// Created once per meta backend instance.  Resources for the selected mode
// (NCCL communicators or the internal AllReduce pipeline) are initialised
// eagerly during comm_init so any init failure surfaces at startup rather
// than mid-run.
struct ggml_backend_cuda_comm_context {
    using try_allreduce_fn = bool(*)(ggml_backend_cuda_comm_context *, struct ggml_tensor **);

    std::vector<ggml_backend_t> backends;
    std::vector<int>            dev_ids;

    // Set by the init chain (comm_init_{nccl, internal, none}) to one of
    // try_allreduce_{nccl, internal, butterfly}.  nccl needs `comms`,
    // internal needs `ar_pipeline`, butterfly needs nothing.  Per-call
    // failures return false; the meta backend's generic implementation then
    // handles that call.
    try_allreduce_fn            try_allreduce = nullptr;

    ggml_cuda_ar_pipeline *     ar_pipeline = nullptr;

    // Number of ranks in the communicator when each rank is a separate process. Zero unless
    // comm_init_rank created this context.
    int                         world_size = 0;

    // Number of ranks taking part in the reduction. For a communicator from comm_init_rank this is
    // world_size. Otherwise it is the number of backends this process holds. The NCCL reduction
    // uses it to choose the tensor size below which it reduces in F32 rather than converting to
    // BF16 first.
    size_t n_ranks() const {
        return world_size > 0 ? (size_t) world_size : backends.size();
    }

#ifdef GGML_USE_NCCL
    std::vector<ncclComm_t>     comms;
#endif // GGML_USE_NCCL

    ~ggml_backend_cuda_comm_context() {
#ifdef GGML_USE_NCCL
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
#endif // GGML_USE_NCCL
        ggml_cuda_ar_pipeline_free(ar_pipeline);
    }
};

#ifdef GGML_USE_NCCL
// AllReduce via NCCL. Reduces as FP32 for small tensors and BF16 for large
// tensors (bandwidth-bound), then converts back to FP32.
static bool ggml_backend_cuda_comm_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    const size_t n_backends = comm_ctx->backends.size();
    const size_t n_ranks    = comm_ctx->n_ranks();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_ranks <= 2 && ne < 32768) || (n_ranks == 3 && ne < 131072) || (n_ranks >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());
        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
}
#endif // GGML_USE_NCCL

// Run the internal AR pipeline.  Returns false on unsupported / failed input
// -- the caller decides whether to abort (env-forced) or fall back silently.
static bool ggml_backend_cuda_comm_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    GGML_ASSERT(comm_ctx->ar_pipeline != nullptr);

    const size_t n_backends = comm_ctx->backends.size();
    GGML_ASSERT(n_backends == 2);
    GGML_ASSERT(tensors[0] != nullptr);

    const int64_t   ne   = ggml_nelements(tensors[0]);
    const ggml_type type = tensors[0]->type;

    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        GGML_LOG_DEBUG("%s: internal unsupported: type=%d\n", __func__, (int) type);
        return false;
    }

    if (ne == 0) {
        return true;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (tensors[i] == nullptr) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] is null\n", __func__, i);
            return false;
        }
        if (ggml_nelements(tensors[i]) != ne || tensors[i]->type != type) {
            GGML_LOG_ERROR("%s: internal failed: tensor[%zu] ne=%" PRId64 " type=%d expected ne=%" PRId64 " type=%d\n",
                           __func__, i, ggml_nelements(tensors[i]), (int) tensors[i]->type, ne, (int) type);
            return false;
        }
        if (!ggml_is_contiguously_allocated(tensors[i])) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] is not contiguously allocated: ne=%" PRId64 " nbytes=%zu packed=%zu type=%d\n",
                           __func__, i, ne, ggml_nbytes(tensors[i]),
                           (size_t) ne * ggml_type_size(type) / ggml_blck_size(type), (int) type);
            return false;
        }
        if (((uintptr_t) tensors[i]->data & 0xF) != 0) {
            GGML_LOG_DEBUG("%s: internal unsupported: tensor[%zu] data pointer is not 16-byte aligned: %p type=%d ne=%" PRId64 "\n",
                           __func__, i, tensors[i]->data, (int) type, ne);
            return false;
        }
        GGML_ASSERT((ggml_nbytes(tensors[i]) & 0xF) == 0);
    }

    return ggml_cuda_ar_allreduce(comm_ctx->ar_pipeline, comm_ctx->backends.data(), tensors);
}

// ---------------------------------------------------------------------------
// Per-call dispatch -- three variants, one per backend.  Each is set as
// comm_ctx->try_allreduce by the matching init step.  Per-call failure
// returns false; the meta backend's generic implementation handles that call.
// ---------------------------------------------------------------------------

#ifdef GGML_USE_NCCL
static bool ggml_backend_cuda_comm_try_allreduce_nccl(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_nccl(comm_ctx, tensors);
}
#endif // GGML_USE_NCCL

static bool ggml_backend_cuda_comm_try_allreduce_internal(
        ggml_backend_cuda_comm_context * comm_ctx, struct ggml_tensor ** tensors) {
    return ggml_backend_cuda_comm_allreduce_internal(comm_ctx, tensors);
}

static bool ggml_backend_cuda_comm_try_allreduce_butterfly(
        ggml_backend_cuda_comm_context *, struct ggml_tensor **) {
    return false;
}

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
    if (comm_ctx_v == nullptr) {
        return;
    }
    delete static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
}

// ---------------------------------------------------------------------------
// Init -- chained nccl -> internal -> none.  Each step tries to bring up its
// resource; on failure it warns and recurses into the next step.
// ---------------------------------------------------------------------------
static void ggml_backend_cuda_comm_init_none(ggml_backend_cuda_comm_context * ret) {
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_butterfly;
}

static void ggml_backend_cuda_comm_init_internal(ggml_backend_cuda_comm_context * ret) {
    ret->ar_pipeline = ggml_cuda_ar_pipeline_init(ret->dev_ids.data(), ret->dev_ids.size());
    if (ret->ar_pipeline) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_internal;
        return;
    }

    // Clear sticky CUDA error from the failed init.
    (void) cudaGetLastError();
    GGML_LOG_WARN("internal AllReduce init failed (n_devices != 2?); "
                  "falling back to meta-backend butterfly\n");
    ggml_backend_cuda_comm_init_none(ret);
}

static void ggml_backend_cuda_comm_init_nccl(ggml_backend_cuda_comm_context * ret) {
#ifdef GGML_USE_NCCL
    // Disabling NCCL path when CUDA virtual devices are in use since NCCL requires one distinct physical GPU per rank.
    const ggml_cuda_device_info & info = ggml_cuda_info();
    if (info.device_count > info.physical_device_count) {
        GGML_LOG_WARN("NCCL disabled: virtual devices in use; "
                      "falling back to internal AllReduce\n");
        ggml_backend_cuda_comm_init_internal(ret);
        return;
    }

    const size_t n = ret->dev_ids.size();
    ret->comms.resize(n);
    ncclResult_t rc = ncclCommInitAll(ret->comms.data(), (int) n, ret->dev_ids.data());
    if (rc == ncclSuccess) {
        ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;
        return;
    }

    ret->comms.clear();
    GGML_LOG_WARN("NCCL init failed (%s); falling back to internal AllReduce\n",
                  ncclGetErrorString(rc));
#else // GGML_USE_NCCL
#ifndef GGML_USE_HIP
    GGML_LOG_WARN("NCCL not compiled in; falling back to internal AllReduce.  "
                  "Recompile with -DGGML_CUDA_NCCL=ON for best multi-GPU performance.\n");
#endif // !GGML_USE_HIP
#endif // GGML_USE_NCCL

    ggml_backend_cuda_comm_init_internal(ret);
}

// Top-level init.  Picks one of the three init paths based on
// GGML_CUDA_ALLREDUCE (or the platform default) and lets the chain handle
// any fallback.  Unrecognised env values warn and fall through to the
// platform default.
static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
    }

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.assign(backends, backends + n_backends);
    ret->dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->dev_ids.push_back(static_cast<ggml_backend_cuda_context *>(backends[i]->context)->device);
    }

    const char * env = getenv("GGML_CUDA_ALLREDUCE");
    if (!env) {
        // Platform default: Linux uses NCCL, otherwise (generally Windows) internal
#if defined(__linux__)
        ggml_backend_cuda_comm_init_nccl(ret);
#else
        ggml_backend_cuda_comm_init_internal(ret);
#endif // defined(__linux__)
    } else {
        std::string env_str(env);
        if (env_str == "nccl") {
            ggml_backend_cuda_comm_init_nccl(ret);
        } else if (env_str == "internal") {
            ggml_backend_cuda_comm_init_internal(ret);
        } else if (env_str == "none") {
            ggml_backend_cuda_comm_init_none(ret);
        } else {
            GGML_LOG_WARN("unknown GGML_CUDA_ALLREDUCE value: %s\n", env);
            ggml_backend_cuda_comm_init_none(ret);
        }
    }

    return ret;
}

#ifdef GGML_USE_NCCL
// Builds the communicator with ncclCommInitRank, for the case where each rank is its own
// process. Blocks until all world_size ranks have joined.
static void * ggml_backend_cuda_comm_init_rank(ggml_backend_t backend, int rank, int world_size,
                                               ggml_backend_comm_bootstrap_callback bootstrap_callback, void * bootstrap_callback_data) {
    if (world_size < 1 || rank < 0 || rank >= world_size) {
        GGML_LOG_ERROR("%s: invalid rank %d for world size %d\n", __func__, rank, world_size);
        return nullptr;
    }

    // Every rank sends whether its local checks passed, and rank 0 also sends the NCCL unique id.
    // So all ranks either join together or fail together, and no rank waits in ncclCommInitRank alone.
    struct bootstrap_msg {
        uint8_t      ok;
        ncclUniqueId id;
    };
    bootstrap_msg local;
    memset(&local, 0, sizeof(local));
    local.ok = 1;

    if (!ggml_backend_is_cuda(backend)) {
        GGML_LOG_ERROR("%s: backend is not a CUDA backend\n", __func__);
        local.ok = 0;
    } else {
        // NCCL requires one distinct physical GPU per rank, see ggml_backend_cuda_comm_init_nccl.
        const ggml_cuda_device_info & info = ggml_cuda_info();
        if (info.device_count > info.physical_device_count) {
            GGML_LOG_ERROR("%s: CUDA virtual devices are in use, which NCCL does not support\n", __func__);
            local.ok = 0;
        }
    }
    if (local.ok && rank == 0) {
        const ncclResult_t rc = ncclGetUniqueId(&local.id);
        if (rc != ncclSuccess) {
            GGML_LOG_ERROR("%s: ncclGetUniqueId failed (%s)\n", __func__, ncclGetErrorString(rc));
            local.ok = 0;
        }
    }

    std::vector<bootstrap_msg> all(world_size);
    if (!bootstrap_callback(bootstrap_callback_data, &local, all.data(), sizeof(local))) {
        GGML_LOG_ERROR("%s: bootstrap exchange failed on rank %d\n", __func__, rank);
        return nullptr;
    }
    for (int i = 0; i < world_size; i++) {
        if (!all[i].ok) {
            GGML_LOG_ERROR("%s: rank %d failed its setup checks\n", __func__, i);
            return nullptr;
        }
    }

    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

    auto * ret = new ggml_backend_cuda_comm_context;
    ret->backends.push_back(backend);
    ret->dev_ids.push_back(cuda_ctx->device);
    ret->world_size = world_size;
    ret->comms.resize(1);
    ret->try_allreduce = ggml_backend_cuda_comm_try_allreduce_nccl;

    // On DGX Spark, NCCL picks 64 channels by default, which is slower and uses more memory than 8.
    // NCCL_MAX_CTAS still overrides this.
    ncclConfig_t config = NCCL_CONFIG_INITIALIZER;
    const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_DGX_SPARK) {
        config.maxCTAs = 8;
    }

    ggml_cuda_set_device(cuda_ctx->device);
    const ncclResult_t rc = ncclCommInitRankConfig(&ret->comms[0], world_size, all[0].id, rank, &config);
    if (rc != ncclSuccess) {
        GGML_LOG_ERROR("%s: ncclCommInitRankConfig failed for rank %d/%d (%s)\n",
                       __func__, rank, world_size, ncclGetErrorString(rc));
        ret->comms.clear();
        delete ret;
        return nullptr;
    }

    GGML_LOG_INFO("%s: joined NCCL communicator as rank %d/%d on device %d\n",
                  __func__, rank, world_size, cuda_ctx->device);
    return ret;
}
#endif // GGML_USE_NCCL

// Top-level dispatch -- calls the function pointer chosen by comm_init.
// Returns false to let the meta-backend's butterfly run.
static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (comm_ctx_v == nullptr) {
        return false;
    }
    auto * comm_ctx = static_cast<ggml_backend_cuda_comm_context *>(comm_ctx_v);
    return comm_ctx->try_allreduce(comm_ctx, tensors);
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

// Whether a discrete device will accept a weight that stays in pinned host memory. Opt-in: the
// hardware can address it under unified addressing, but reads run at PCIe speed, and on the models
// measured so far leaving an embedding in plain CPU memory and gathering it there was slightly
// faster than gathering it on the GPU across the bus. It pays when the tensor is large enough that
// the VRAM matters and sparse enough that the reads do not.
// Whether MoE expert weights may stay in pinned host memory and be read per expert. Separate from
// the gather opt-in above because the cost model is different: a gather touches a few rows, while
// an expert read moves megabytes, and is only affordable when most routed experts are cached.
static bool ggml_cuda_moe_host_experts_enabled() {
    static const bool enabled = getenv("GGML_MOE_HOST_EXPERTS") != nullptr;
    return enabled;
}

static bool ggml_cuda_host_weights_enabled() {
    static const bool enabled = getenv("GGML_CUDA_ALLOW_HOST_WEIGHTS") != nullptr;
    return enabled;
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    CUDA_CHECK(cudaFreeHost(buffer->context));
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (ggml_cuda_pinned_memory_disabled()) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_cuda_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    // very large pinned allocations can fail (e.g. on Windows) and fall back to pageable memory, smaller ones succeed
    return 4ull*1024*1024*1024;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name            = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer        = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .alloc_buffer_n      = */ NULL,
            /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size        = */ ggml_backend_cuda_host_buffer_type_get_max_size,
            /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .get_alloc_size_n    = */ NULL,
            /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

// fork: exact QSA raw indexer history in mapped pinned host memory. Its CUDA device gathers and scatters
// rows in place (supports_op admits only GET_ROWS, SET_ROWS and views), so the full history never takes
// VRAM, and only the rows an op names cross the bus. Host I/O (state save/restore, clear) is plain memcpy.
static const char * ggml_backend_cuda_qsa_raw_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_CUDA_NAME "_QSA_Raw_Host";
}

static bool ggml_backend_buft_is_cuda_qsa_raw_host(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_cuda_qsa_raw_host_buffer_type_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_qsa_raw_host_buffer_alloc(ggml_backend_buffer_type_t buft, size_t size) {
    ggml_cuda_set_device((int) (intptr_t) buft->context);
    void * ptr = nullptr;
    void * dev_ptr = nullptr;
    if (cudaHostAlloc(&ptr, std::max<size_t>(size, 1), cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
        cudaHostGetDevicePointer(&dev_ptr, ptr, 0) != cudaSuccess || dev_ptr != ptr) {
        // kernels address the history through its host pointer, which needs unified addressing
        (void) cudaGetLastError();
        if (ptr) { CUDA_CHECK(cudaFreeHost(ptr)); }
        GGML_LOG_ERROR("%s: cannot map %.2f MiB of pinned indexer history\n", __func__, size/1048576.0);
        return nullptr;
    }
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;
    return buffer;
}

static ggml_backend_buffer_type_t ggml_backend_cuda_qsa_raw_host_buffer_type(ggml_backend_dev_t dev) {
    static std::mutex mutex;
    static ggml_backend_buffer_type types[GGML_CUDA_MAX_DEVICES];
    static bool initialized = false;
    std::lock_guard<std::mutex> lock(mutex);
    if (!initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            types[i] = {
                /* .iface    = */ {
                    /* .get_name         = */ ggml_backend_cuda_qsa_raw_host_buffer_type_name,
                    /* .alloc_buffer     = */ ggml_backend_cuda_qsa_raw_host_buffer_alloc,
                    /* .alloc_buffer_n   = */ NULL,
                    /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
                    /* .get_max_size     = */ NULL,
                    /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
                    /* .get_alloc_size_n = */ NULL,
                    /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ (void *) (intptr_t) i,
            };
        }
        initialized = true;
    }
    for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
        if (types[i].device == dev) { return &types[i]; }
    }
    return nullptr;
}

struct ggml_backend_cuda_kv_stream_runtime {
    int device = 0;
    size_t stage_bytes = 0;
    uint32_t stage_slots = 0;
    size_t pool_bytes = 0;
    size_t maximum_pool_bytes = 0;
    size_t staging_pool_bytes = 0;
    size_t conversion_bytes = 0;
    uint32_t resident_layer_count = 0;
    void * stage_data = nullptr;
    ggml_backend_cuda_phase_arena_t phase_arena = nullptr;
    ggml_cuda_kv_stream_transfer_ring * transfer_ring = nullptr;
    ggml_cuda_kv_stream_resident_cache * resident_cache = nullptr;
    std::vector<int64_t> dirty_rows;
    uint32_t dirty_rows_remaining = 0;
    uint64_t staged_set_rows = 0;
    uint64_t staged_set_rows_bytes = 0;
    uint64_t generation = 0;

    std::atomic<uint32_t> references{1};
    ggml_backend_buffer_type buffer_type{};
};

// Process-wide count of live KV streaming runtimes. Lets
// ggml_cuda_graph_update_required skip its per-node kv_stream_generation
// scan entirely for the common case (no caller has ever enabled streaming),
// instead of paying that O(n_nodes * GGML_MAX_SRC) cost on every graph
// compute - including every decode step - regardless of whether streaming
// is in use at all.
static std::atomic<uint32_t> g_kv_stream_runtime_count{0};

struct ggml_backend_cuda_kv_stream_buffer_context {
    ggml_backend_cuda_kv_stream_runtime_t runtime = nullptr;
    void * host_data = nullptr;
};

static void ggml_backend_cuda_kv_stream_runtime_release(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    if (runtime == nullptr || runtime->references.fetch_sub(1, std::memory_order_acq_rel) != 1) {
        return;
    }

    ggml_cuda_set_device(runtime->device);
    ggml_cuda_kv_stream_transfer_ring_free(runtime->transfer_ring);
    ggml_cuda_kv_stream_resident_cache_free(runtime->resident_cache);
    if (runtime->phase_arena != nullptr) {
        ggml_backend_cuda_phase_arena_unbind_kv(runtime->phase_arena);
    } else {
        CUDA_CHECK(cudaFree(runtime->stage_data));
    }
    delete runtime;
    g_kv_stream_runtime_count.fetch_sub(1, std::memory_order_acq_rel);
}

static const char * ggml_backend_cuda_kv_stream_buffer_type_name(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return GGML_CUDA_NAME "_KV_Stream_Host";
}

static bool ggml_backend_buft_is_cuda_kv_stream(ggml_backend_buffer_type_t buft) {
    return buft != nullptr && buft->iface.get_name == ggml_backend_cuda_kv_stream_buffer_type_name;
}

static void ggml_backend_cuda_kv_stream_buffer_free(ggml_backend_buffer_t buffer) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    CUDA_CHECK(cudaFreeHost(context->host_data));
    ggml_backend_cuda_kv_stream_runtime_release(context->runtime);
    delete context;
}

static void * ggml_backend_cuda_kv_stream_buffer_base(ggml_backend_buffer_t buffer) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    return context->host_data;
}

static void ggml_backend_cuda_kv_stream_buffer_memset(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    ggml_cuda_kv_stream_resident_cache_reset(context->runtime->resident_cache);
    ++context->runtime->generation;
    memset(static_cast<char *>(tensor->data) + offset, value, size);
}

static void ggml_backend_cuda_kv_stream_buffer_set(
        ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    ggml_cuda_kv_stream_resident_cache_reset(context->runtime->resident_cache);
    ++context->runtime->generation;
    memcpy(static_cast<char *>(tensor->data) + offset, data, size);
}

static void ggml_backend_cuda_kv_stream_buffer_get(
        ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    GGML_UNUSED(buffer);
    memcpy(data, static_cast<const char *>(tensor->data) + offset, size);
}

static void ggml_backend_cuda_kv_stream_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(buffer->context);
    ggml_cuda_kv_stream_resident_cache_reset(context->runtime->resident_cache);
    ++context->runtime->generation;
    memset(context->host_data, value, buffer->size);
}

static const ggml_backend_buffer_i ggml_backend_cuda_kv_stream_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_kv_stream_buffer_free,
    /* .get_base        = */ ggml_backend_cuda_kv_stream_buffer_base,
    /* .init_tensor     = */ nullptr,
    /* .memset_tensor   = */ ggml_backend_cuda_kv_stream_buffer_memset,
    /* .set_tensor      = */ ggml_backend_cuda_kv_stream_buffer_set,
    /* .get_tensor      = */ ggml_backend_cuda_kv_stream_buffer_get,
    /* .set_tensor_2d   = */ nullptr,
    /* .get_tensor_2d   = */ nullptr,
    /* .cpy_tensor      = */ nullptr,
    /* .clear           = */ ggml_backend_cuda_kv_stream_buffer_clear,
    /* .reset           = */ nullptr,
};

static ggml_backend_buffer_t ggml_backend_cuda_kv_stream_buffer_alloc(
        ggml_backend_buffer_type_t buft, size_t size) {
    auto * runtime = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(buft->context);
    ggml_cuda_set_device(runtime->device);

    void * host_data = nullptr;
    // Direct GPU writes to mapped write-combined host memory can fault under
    // WDDM, including CUDA running through WSL. Keep the storage mapped, but
    // do not request write-combined memory for the authoritative KV cache.
    const unsigned int host_flags = cudaHostAllocMapped;
    const cudaError_t error = cudaHostAlloc(&host_data, size, host_flags);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB pinned KV storage failed: %s\n",
            __func__, size/1024.0/1024.0, cudaGetErrorString(error));
        return nullptr;
    }

    runtime->references.fetch_add(1, std::memory_order_relaxed);
    auto * context = new ggml_backend_cuda_kv_stream_buffer_context{runtime, host_data};
    return ggml_backend_buffer_init(buft, ggml_backend_cuda_kv_stream_buffer_interface, context, size);
}

static size_t ggml_backend_cuda_kv_stream_buffer_alignment(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
}

static size_t ggml_backend_cuda_kv_stream_buffer_alloc_size(
        ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    GGML_UNUSED(buft);
    return ggml_nbytes(tensor);
}

static bool ggml_backend_cuda_kv_stream_buffer_is_host(ggml_backend_buffer_type_t buft) {
    GGML_UNUSED(buft);
    return true;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_kv_stream_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_kv_stream_buffer_type_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_kv_stream_buffer_alloc,
    /* .alloc_buffer_n   = */ nullptr,
    /* .get_alignment    = */ ggml_backend_cuda_kv_stream_buffer_alignment,
    /* .get_max_size     = */ nullptr,
    /* .get_alloc_size   = */ ggml_backend_cuda_kv_stream_buffer_alloc_size,
    /* .get_alloc_size_n = */ nullptr,
    /* .is_host          = */ ggml_backend_cuda_kv_stream_buffer_is_host,
};

static ggml_backend_cuda_kv_stream_runtime_t ggml_backend_cuda_kv_stream_runtime_new_impl(
        ggml_backend_cuda_kv_stream_params params,
        ggml_backend_cuda_phase_arena_t phase_arena,
        size_t maximum_pool_bytes) {
    if (params.device < 0 || params.device >= ggml_backend_cuda_get_device_count() ||
        params.stage_bytes == 0 || params.stage_slots == 0 ||
        params.stage_bytes > std::numeric_limits<size_t>::max()/params.stage_slots) {
        return nullptr;
    }

    const bool resident_enabled =
        params.pool_bytes != 0 || params.resident_layer_count != 0 || params.page_tokens != 0;
    const size_t scratch_bytes = params.stage_bytes*params.stage_slots;
    if (params.conversion_bytes > std::numeric_limits<size_t>::max() - scratch_bytes) {
        return nullptr;
    }
    const size_t minimum_pool_bytes = scratch_bytes + params.conversion_bytes;
    if (resident_enabled && (params.pool_bytes <= minimum_pool_bytes ||
            params.resident_layer_count == 0 || params.page_tokens != 256)) {
        return nullptr;
    }

    const size_t pool_bytes = resident_enabled ? params.pool_bytes : minimum_pool_bytes;
    if (phase_arena == nullptr) {
        maximum_pool_bytes = pool_bytes;
    } else if (phase_arena->device != params.device ||
            maximum_pool_bytes < pool_bytes ||
            maximum_pool_bytes > phase_arena->size ||
            params.conversion_bytes >= maximum_pool_bytes ||
            !ggml_backend_cuda_phase_arena_bind_kv(phase_arena, pool_bytes)) {
        return nullptr;
    }

    auto * runtime = new ggml_backend_cuda_kv_stream_runtime;
    runtime->device      = params.device;
    runtime->stage_bytes = params.stage_bytes;
    runtime->stage_slots = params.stage_slots;
    runtime->pool_bytes  = pool_bytes;
    runtime->maximum_pool_bytes = maximum_pool_bytes;
    runtime->conversion_bytes = params.conversion_bytes;
    runtime->staging_pool_bytes = runtime->pool_bytes - runtime->conversion_bytes;
    GGML_ASSERT(runtime->staging_pool_bytes >= scratch_bytes);
    runtime->resident_layer_count = params.resident_layer_count;
    runtime->phase_arena = phase_arena;

    ggml_cuda_set_device(params.device);
    if (phase_arena != nullptr) {
        runtime->stage_data = phase_arena->data;
    } else {
        const cudaError_t error = cudaMalloc(&runtime->stage_data, runtime->pool_bytes);
        if (error != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_ERROR("%s: allocating %.2f MiB KV staging on device %d failed: %s\n",
                __func__, runtime->pool_bytes/1024.0/1024.0,
                params.device, cudaGetErrorString(error));
            delete runtime;
            return nullptr;
        }
    }

    auto cleanup = [&]() {
        ggml_cuda_kv_stream_transfer_ring_free(runtime->transfer_ring);
        ggml_cuda_kv_stream_resident_cache_free(runtime->resident_cache);
        if (runtime->phase_arena != nullptr) {
            ggml_backend_cuda_phase_arena_unbind_kv(runtime->phase_arena);
        } else if (runtime->stage_data != nullptr) {
            CUDA_CHECK(cudaFree(runtime->stage_data));
        }
        delete runtime;
    };

    if (resident_enabled) {
        runtime->resident_cache = ggml_cuda_kv_stream_resident_cache_new(
            runtime->stage_data, runtime->staging_pool_bytes, scratch_bytes, params.stage_bytes,
            params.resident_layer_count, params.page_tokens);
        if (runtime->resident_cache == nullptr) {
            cleanup();
            return nullptr;
        }
    }

    const size_t maximum_staging_pool_bytes =
        maximum_pool_bytes - runtime->conversion_bytes;
    const size_t ring_capacity = resident_enabled ?
        maximum_staging_pool_bytes/runtime->stage_bytes : runtime->stage_slots;
    if (ring_capacity == 0 || ring_capacity > UINT32_MAX) {
        cleanup();
        return nullptr;
    }
    runtime->transfer_ring = ggml_cuda_kv_stream_transfer_ring_new(
        runtime->stage_data, runtime->stage_bytes, uint32_t(ring_capacity),
        runtime->conversion_bytes == 0 ? nullptr :
            static_cast<char *>(runtime->stage_data) + runtime->staging_pool_bytes,
        runtime->conversion_bytes,
        params.decode_span_pages);
    if (runtime->transfer_ring == nullptr) {
        cleanup();
        return nullptr;
    }
    GGML_ASSERT(ggml_cuda_kv_stream_transfer_ring_set_active_slots(
        runtime->transfer_ring, runtime->stage_slots));

    runtime->buffer_type = {
        /* .iface   = */ ggml_backend_cuda_kv_stream_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), params.device),
        /* .context = */ runtime,
    };
    g_kv_stream_runtime_count.fetch_add(1, std::memory_order_acq_rel);
    return runtime;
}

ggml_backend_cuda_kv_stream_runtime_t ggml_backend_cuda_kv_stream_runtime_new(
        ggml_backend_cuda_kv_stream_params params) {
    return ggml_backend_cuda_kv_stream_runtime_new_impl(params, nullptr, 0);
}

ggml_backend_cuda_kv_stream_runtime_t
ggml_backend_cuda_kv_stream_runtime_new_in_phase_arena(
        ggml_backend_cuda_phase_arena_t arena,
        size_t maximum_pool_bytes,
        ggml_backend_cuda_kv_stream_params params) {
    return ggml_backend_cuda_kv_stream_runtime_new_impl(
        params, arena, maximum_pool_bytes);
}

void ggml_backend_cuda_kv_stream_runtime_free(ggml_backend_cuda_kv_stream_runtime_t runtime) {
    ggml_backend_cuda_kv_stream_runtime_release(runtime);
}

ggml_backend_buffer_type_t ggml_backend_cuda_kv_stream_buffer_type(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? nullptr : &runtime->buffer_type;
}

size_t ggml_backend_cuda_kv_stream_stage_bytes(ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 : runtime->stage_bytes;
}

uint32_t ggml_backend_cuda_kv_stream_stage_slots(ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 : runtime->stage_slots;
}

uint32_t ggml_backend_cuda_kv_stream_resident_pages_per_layer(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 :
        ggml_cuda_kv_stream_resident_cache_pages_per_layer(runtime->resident_cache);
}

size_t ggml_backend_cuda_kv_stream_pool_bytes(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    return runtime == nullptr ? 0 : runtime->pool_bytes;
}

bool ggml_backend_cuda_kv_stream_resize_pool(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        size_t pool_bytes,
        uint32_t active_pages_per_layer,
        uint32_t stage_slots) {
    if (runtime == nullptr || runtime->resident_cache == nullptr ||
            pool_bytes <= runtime->conversion_bytes ||
            pool_bytes > runtime->maximum_pool_bytes ||
            stage_slots == 0 ||
            runtime->stage_bytes > std::numeric_limits<size_t>::max()/stage_slots) {
        GGML_LOG_ERROR(
            "%s: invalid resize request: pool=%zu, maximum=%zu, conversion=%zu, page=%zu, ring=%u\n",
            __func__, pool_bytes,
            runtime == nullptr ? size_t(0) : runtime->maximum_pool_bytes,
            runtime == nullptr ? size_t(0) : runtime->conversion_bytes,
            runtime == nullptr ? size_t(0) : runtime->stage_bytes,
            stage_slots);
        return false;
    }
    if (runtime->phase_arena == nullptr) {
        return pool_bytes == runtime->pool_bytes &&
            ggml_backend_cuda_kv_stream_reconfigure(
                runtime, active_pages_per_layer, stage_slots);
    }

    const size_t staging_pool_bytes = pool_bytes - runtime->conversion_bytes;
    const size_t scratch_bytes = runtime->stage_bytes*stage_slots;
    if (scratch_bytes >= staging_pool_bytes) {
        GGML_LOG_ERROR(
            "%s: ring consumes resized staging pool: scratch=%zu, staging=%zu\n",
            __func__, scratch_bytes, staging_pool_bytes);
        return false;
    }
    if (!ggml_backend_cuda_phase_arena_can_resize_kv(
            runtime->phase_arena, pool_bytes)) {
        GGML_LOG_ERROR(
            "%s: resized KV overlaps compute slice: pool=%zu, compute_offset=%zu\n",
            __func__, pool_bytes, runtime->phase_arena->compute_offset);
        return false;
    }

    const bool pool_changed = runtime->pool_bytes != pool_bytes;
    const bool ring_changed = runtime->stage_slots != stage_slots;
    const bool layout_changed =
        ggml_cuda_kv_stream_resident_cache_decode_active_pages(
            runtime->resident_cache) != active_pages_per_layer;
    if (!pool_changed && !ring_changed && !layout_changed) {
        return true;
    }

    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, staging_pool_bytes,
            scratch_bytes, active_pages_per_layer)) {
        GGML_LOG_ERROR(
            "%s: resident layout rejected resize: staging=%zu, scratch=%zu, active_pages=%u\n",
            __func__, staging_pool_bytes, scratch_bytes,
            active_pages_per_layer);
        return false;
    }
    GGML_ASSERT(ggml_cuda_kv_stream_transfer_ring_set_active_slots(
        runtime->transfer_ring, stage_slots));
    ggml_cuda_kv_stream_transfer_ring_set_conversion_data(
        runtime->transfer_ring,
        runtime->conversion_bytes == 0 ? nullptr :
            static_cast<char *>(runtime->stage_data) + staging_pool_bytes);
    ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(runtime->transfer_ring);
    ggml_backend_cuda_phase_arena_resize_kv(runtime->phase_arena, pool_bytes);

    runtime->pool_bytes = pool_bytes;
    runtime->staging_pool_bytes = staging_pool_bytes;
    runtime->stage_slots = stage_slots;
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    ++runtime->generation;
    return true;
}

bool ggml_backend_cuda_kv_stream_reconfigure(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t active_pages_per_layer,
        uint32_t stage_slots) {
    if (runtime == nullptr || runtime->resident_cache == nullptr || stage_slots == 0 ||
            runtime->stage_bytes > std::numeric_limits<size_t>::max()/stage_slots) {
        return false;
    }

    const size_t scratch_bytes = runtime->stage_bytes*stage_slots;
    if (scratch_bytes > runtime->staging_pool_bytes) {
        return false;
    }

    const bool ring_changed = runtime->stage_slots != stage_slots;
    const bool layout_changed =
        ggml_cuda_kv_stream_resident_cache_decode_active_pages(
            runtime->resident_cache) != active_pages_per_layer;
    if (!ring_changed && !layout_changed) {
        return true;
    }

    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, KV_STREAM_KEEP_BYTES,
            scratch_bytes, active_pages_per_layer) ||
        !ggml_cuda_kv_stream_transfer_ring_set_active_slots(
            runtime->transfer_ring, stage_slots)) {
        return false;
    }
    if (layout_changed && !ring_changed) {
        ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(runtime->transfer_ring);
    }

    runtime->stage_slots = stage_slots;
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    ++runtime->generation;
    return true;
}


bool ggml_backend_cuda_kv_stream_repartition(
        ggml_backend_cuda_kv_stream_runtime_t runtime, uint32_t stage_slots) {
    if (runtime == nullptr || runtime->resident_cache == nullptr || stage_slots == 0 ||
        runtime->stage_bytes > std::numeric_limits<size_t>::max()/stage_slots) {
        return false;
    }

    const size_t scratch_bytes = runtime->stage_bytes*stage_slots;
    if (scratch_bytes > runtime->staging_pool_bytes) {
        return false;
    }

    const bool changed = runtime->stage_slots != stage_slots;
    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_transfer_ring_set_active_slots(runtime->transfer_ring, stage_slots) ||
        !ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, KV_STREAM_KEEP_BYTES,
            scratch_bytes, KV_STREAM_KEEP_PAGES)) {
        return false;
    }
    runtime->stage_slots = stage_slots;
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    runtime->generation += changed;
    return true;
}

bool ggml_backend_cuda_kv_stream_set_decode_layout(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t active_pages_per_layer) {
    if (runtime == nullptr || runtime->resident_cache == nullptr) {
        return false;
    }
    if (ggml_cuda_kv_stream_resident_cache_decode_active_pages(
            runtime->resident_cache) == active_pages_per_layer) {
        return true;
    }

    ggml_cuda_set_device(runtime->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ggml_cuda_kv_stream_resident_cache_reshape(
            runtime->resident_cache, KV_STREAM_KEEP_BYTES,
            KV_STREAM_KEEP_BYTES, active_pages_per_layer)) {
        return false;
    }
    ggml_cuda_kv_stream_transfer_ring_reset_span_tuner(runtime->transfer_ring);
    runtime->dirty_rows.clear();
    runtime->dirty_rows_remaining = 0;
    runtime->staged_set_rows = 0;
    runtime->staged_set_rows_bytes = 0;
    ++runtime->generation;
    return true;
}

bool ggml_backend_cuda_kv_stream_mark_dirty_rows(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        const int64_t * rows, size_t count) {
    if (runtime == nullptr || rows == nullptr || count == 0 ||
            !ggml_cuda_kv_stream_resident_cache_mark_dirty_rows(
                runtime->resident_cache, rows, count)) {
        return false;
    }
    runtime->dirty_rows.assign(rows, rows + count);
    // Every attention layer sharing this runtime updates both K and V.
    const uint64_t set_rows_uses = 2ULL*runtime->resident_layer_count;
    runtime->dirty_rows_remaining = set_rows_uses > UINT32_MAX ?
        UINT32_MAX : uint32_t(set_rows_uses);
    return true;
}

ggml_backend_cuda_kv_stream_stats ggml_backend_cuda_kv_stream_get_stats(
        ggml_backend_cuda_kv_stream_runtime_t runtime) {
    if (runtime == nullptr) {
        return {};
    }
    const auto stats = ggml_cuda_kv_stream_resident_cache_get_stats(runtime->resident_cache);
    const auto transfer_stats = ggml_cuda_kv_stream_transfer_ring_get_stats(runtime->transfer_ring);
    return {
        stats.resident_hits,
        stats.resident_misses,
        stats.streamed_pages,
        stats.host_to_device_bytes,
        stats.resident_attention_spans,
        stats.resident_pages_attended,
        stats.streamed_attention_spans,
        stats.streamed_pages_attended,
        stats.mma_prefill_attention_spans,
        transfer_stats.asynchronous_page_uploads,
        transfer_stats.host_to_device_copy_commands,
        transfer_stats.compute_stream_waits,
        transfer_stats.stage_slot_reuses,
        transfer_stats.cross_layer_prefetches,
        transfer_stats.deadline_samples,
        transfer_stats.deadline_misses,
        transfer_stats.ring_peak_occupancy,
        runtime->staged_set_rows,
        runtime->staged_set_rows_bytes,
    };
}

bool ggml_backend_cuda_kv_stream_stage_upload(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t slot,
        size_t offset,
        const void * source,
        size_t size) {
    if (runtime == nullptr || slot >= runtime->stage_slots ||
        offset > runtime->stage_bytes || size > runtime->stage_bytes - offset ||
        (size > 0 && source == nullptr)) {
        return false;
    }

    ggml_cuda_set_device(runtime->device);
    void * destination = static_cast<char *>(runtime->stage_data) + slot*runtime->stage_bytes + offset;
    const cudaError_t error = cudaMemcpy(destination, source, size, cudaMemcpyHostToDevice);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: staging upload failed: %s\n", __func__, cudaGetErrorString(error));
        return false;
    }
    return true;
}

bool ggml_backend_cuda_kv_stream_stage_download(
        ggml_backend_cuda_kv_stream_runtime_t runtime,
        uint32_t slot,
        size_t offset,
        void * destination,
        size_t size) {
    if (runtime == nullptr || slot >= runtime->stage_slots ||
        offset > runtime->stage_bytes || size > runtime->stage_bytes - offset ||
        (size > 0 && destination == nullptr)) {
        return false;
    }

    ggml_cuda_set_device(runtime->device);
    const void * source = static_cast<const char *>(runtime->stage_data) + slot*runtime->stage_bytes + offset;
    const cudaError_t error = cudaMemcpy(destination, source, size, cudaMemcpyDeviceToHost);
    if (error != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_ERROR("%s: staging download failed: %s\n", __func__, cudaGetErrorString(error));
        return false;
    }
    return true;
}

static ggml_backend_cuda_kv_stream_runtime_t ggml_cuda_kv_stream_runtime_from_tensor(
        const ggml_tensor * tensor) {
    if (tensor == nullptr || tensor->buffer == nullptr ||
            !ggml_backend_buft_is_cuda_kv_stream(tensor->buffer->buft)) {
        return nullptr;
    }

    auto * context = static_cast<ggml_backend_cuda_kv_stream_buffer_context *>(tensor->buffer->context);
    return context->runtime;
}

static bool ggml_cuda_kv_stream_fattn_fits(const ggml_tensor * dst) {
    GGML_ASSERT(dst != nullptr && dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];
    auto * k_runtime = ggml_cuda_kv_stream_runtime_from_tensor(k);
    auto * v_runtime = ggml_cuda_kv_stream_runtime_from_tensor(v);
    if (k_runtime == nullptr || v_runtime == nullptr || k_runtime != v_runtime) {
        return false;
    }
    return ggml_cuda_flash_attn_ext_streamed_supported(dst, k_runtime->stage_bytes);
}

static void ggml_cuda_kv_stream_fattn(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_kv_stream_fattn_fits(dst));

    const ggml_tensor * k = dst->src[1];
    auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(k);
    GGML_ASSERT(runtime->device == ctx.device);
    ggml_cuda_flash_attn_ext_streamed(
        ctx, dst, runtime->transfer_ring, runtime->resident_cache);
}

static std::vector<ggml_backend_cuda_kv_stream_runtime_t> ggml_cuda_kv_stream_prepare_graph(
        const ggml_cgraph * cgraph, cudaStream_t compute_stream) {
    std::vector<ggml_backend_cuda_kv_stream_runtime_t> runtimes;
    std::unordered_set<ggml_backend_cuda_kv_stream_runtime_t> seen;

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_FLASH_ATTN_EXT) {
            continue;
        }
        auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node->src[1]);
        if (runtime != nullptr && runtime == ggml_cuda_kv_stream_runtime_from_tensor(node->src[2]) &&
                seen.insert(runtime).second) {
            ggml_cuda_kv_stream_graph_begin(runtime->transfer_ring);
            runtimes.push_back(runtime);
        }
    }

    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_FLASH_ATTN_EXT || !ggml_cuda_kv_stream_fattn_fits(node)) {
            continue;
        }
        auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node->src[1]);
        (void) ggml_cuda_kv_stream_graph_add_attention(
            runtime->transfer_ring, runtime->resident_cache, node);
    }

    for (auto * runtime : runtimes) {
        ggml_cuda_kv_stream_graph_finalize(runtime->transfer_ring, compute_stream);
    }
    return runtimes;
}

// CUDA_Host_W: pinned host memory for weights only; CUDA does not claim it, so the scheduler copies these weights to the device per split
// separate from CUDA_Host, which also holds model inputs: CUDA never accepts CUDA_Host_W, so the scheduler keeps its input copies and sync barrier
static const char * ggml_backend_cuda_host_weights_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host_W";

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_host_weights_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

// same row padding as the CUDA buffer type; the GPU never reads this buffer, it reads the scheduler's device copy
static size_t ggml_backend_cuda_host_weights_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t size = ggml_nbytes(tensor);
    if (ggml_is_quantized(tensor->type) && tensor->type != GGML_TYPE_AIF25_U2 && tensor->type != GGML_TYPE_AIF175_U2 &&
        tensor->type != GGML_TYPE_AIF25_U2_512 && tensor->ne[0] % MATRIX_ROW_PADDING != 0) {
        size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - tensor->ne[0] % MATRIX_ROW_PADDING);
    }
    return size;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t ggml_backend_cuda_host_weights_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // pin from the projector's device context (-mmdev), so the mapping belongs to that card
    ggml_cuda_set_device((int) (intptr_t) buft->context);
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        // pinned memory only, no pageable fallback: the caller uses device memory instead, or fails the load after a memory fit
        GGML_LOG_WARN("%s: failed to pin %.2f MiB of host memory for weights\n",
                __func__, size / 1024.0 / 1024.0);
        return nullptr;
    }

    memset(ptr, 0, size); // zero the row padding too, so CPU fallback ops never see uninitialized bytes

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

// one CUDA_Host_W buffer type per device: the buffer follows the projector's device (-mmdev), not device 0
static ggml_backend_buffer_type_t ggml_backend_cuda_host_weights_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types_host_weights[GGML_CUDA_MAX_DEVICES];
    static bool initialized = false;

    if (!initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types_host_weights[i] = {
                /* .iface    = */ {
                    /* .get_name            = */ ggml_backend_cuda_host_weights_buffer_type_name,
                    /* .alloc_buffer        = */ ggml_backend_cuda_host_weights_buffer_type_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_cuda_host_weights_buffer_type_get_alignment,
                    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
                    /* .get_alloc_size      = */ ggml_backend_cuda_host_weights_buffer_type_get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ (void *) (intptr_t) i,
            };
        }
        initialized = true;
    }

    return &ggml_backend_cuda_buffer_types_host_weights[device];
}

// only reachable through get_proc_address (tools/mtmd, --mmproj-host-weights), so no other tensor can land in CUDA_Host_W
static ggml_backend_buffer_type_t ggml_backend_cuda_get_host_weights_buffer_type_dev(int device) {
    return ggml_backend_cuda_host_weights_buffer_type(device);
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type compute_type>
static void ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / sizeof(float);
    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    cublasHandle_t cublas_h = ctx.cublas_handle();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    float * dst_ddf = (float *) dst->data;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        src0_alloc.alloc(ggml_nelements(src0));

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        src1_alloc.alloc(ggml_nelements(src1));

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_ptr;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    bool prefer_f32_output = false;
    if (compute_type == GGML_TYPE_F16) {
        prefer_f32_output = cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc);
    } else if (compute_type == GGML_TYPE_BF16) {
        prefer_f32_output = !GGML_CUDA_CC_IS_RDNA3(cc) && !GGML_CUDA_CC_IS_RDNA4_M(cc) && !GGML_CUDA_CC_IS_CDNA(cc);
    }

    if (prefer_f32_output) {
        dst_ptr = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    } else {
        if constexpr (compute_type == GGML_TYPE_F32) {
            dst_ptr = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_ptr = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static ggml_type ggml_cuda_mul_mat_cublas_compute_type(const ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || compute_type == GGML_TYPE_F8_E4M3) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        // [PFGAP-U3] the dense tensor-core path: bf16 data, FP32 accumulate (unless the op asks for F32)
        if (prec != GGML_PREC_F32 && src0->ne[2] == 1 && src0->ne[3] == 1 && ggml_cuda_dense_tc_wants(src0->type, src1->ne[1])) {
            return GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    if (env_c != nullptr) {
        std::string env_cpp = env_c;
        for (char & c : env_cpp) {
            c = std::tolower(c);
        }
        if (env_cpp == "f32" || env_cpp == "fp32") {
            compute_type = GGML_TYPE_F32;
        } else if (env_cpp == "f16" || env_cpp == "fp16") {
            compute_type = GGML_TYPE_F16;
        } else if (env_cpp == "bf16") {
            compute_type = GGML_TYPE_BF16;
        } else if (env_cpp != "auto") {
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s", __func__, env_cpp.c_str());
        }
    }
    return compute_type;
}

static void ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_type compute_type = ggml_cuda_mul_mat_cublas_compute_type(ctx, src0, src1, dst);

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
            }
            return;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_scale = nullptr,
                                          const ggml_tensor * ffn_gate_scale = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;
    const bool has_scale = ffn_up_scale != nullptr || ffn_gate_scale != nullptr;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }
    if (has_scale && (!ffn_up_scale || !ffn_gate_scale)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;
    const ggml_tensor * ffn_up_bias_src   = has_scale ? ffn_up_scale   : ffn_up;
    const ggml_tensor * ffn_gate_bias_src = has_scale ? ffn_gate_scale : ffn_gate;
    const ggml_tensor * ffn_up_out        = has_bias ? ffn_up_bias     : ffn_up_bias_src;
    const ggml_tensor * ffn_gate_out      = has_bias ? ffn_gate_bias   : ffn_gate_bias_src;

    if (glu->src[0] != ffn_gate_out || glu->src[1] != ffn_up_out) {
        return false;
    }

    if (has_scale) {
        if (ffn_up_scale->op != GGML_OP_MUL || ffn_gate_scale->op != GGML_OP_MUL) {
            return false;
        }
        const bool up_has_mm   = ffn_up_scale->src[0] == ffn_up || ffn_up_scale->src[1] == ffn_up;
        const bool gate_has_mm = ffn_gate_scale->src[0] == ffn_gate || ffn_gate_scale->src[1] == ffn_gate;
        if (!up_has_mm || !gate_has_mm) {
            return false;
        }
    }

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up_bias_src || ffn_up_bias->src[1] == ffn_up_bias_src;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate_bias_src || ffn_gate_bias->src[1] == ffn_gate_bias_src;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up_bias_src || ffn_gate_bias->src[0] != ffn_gate_bias_src) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    // CR weights need their activations rotated first, not supported by the fused kernels
    if (ffn_up->src[0]->type == GGML_TYPE_Q8_CR ||
            ffn_up->src[0]->type == GGML_TYPE_Q5_CR ||
            ffn_up->src[0]->type == GGML_TYPE_Q6_CR) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (is_mul_mat_id && ffn_up->src[2] != ffn_gate->src[2]) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_SWIGLU_OAI, GGML_GLU_OP_SWIGLU_CLAMP };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor, const ggml_tensor * gate = nullptr) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 ||
         src0->type == GGML_TYPE_F8_E4M3) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0, cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    if (gate && !ggml_cuda_should_use_mmvf(gate->src[0], cc, warp_size, is_mul_mat_id ? src1->ne[2] : src1->ne[1])) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor, bool allow_batch_glu = false) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const bool is_tq_weight = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S);
    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && !bad_padding_clear && !is_tq_weight &&
                             ggml_exl3_bits(src0->type) == 0 && ggml_ai4_rate(src0->type) == 0 && ggml_ait_rate(src0->type) == 0 && src0->type != GGML_TYPE_AIF25_U && src0->type != GGML_TYPE_AIF25_U2 && src0->type != GGML_TYPE_AIF175_U2 && src0->type != GGML_TYPE_AIF25_U2_512 &&
                             src0->type != GGML_TYPE_Q8_CR &&
                             src0->type != GGML_TYPE_Q5_CR &&
                             src0->type != GGML_TYPE_Q6_CR &&
                             src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 && src1->ne[1] <= MMVQ_MAX_BATCH_SIZE;

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    // fork: batch fusion is limited to plain GLU and the shared-expert formats.
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        static const bool batch_glu = [] {
            const char * value = getenv("GGML_CUDA_MMVQ_BATCH_GLU");
            return value && strcmp(value, "1") == 0;
        }();
        const bool supported_type = src0->type == GGML_TYPE_IQ3_S || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_Q4_K;
        if (!allow_batch_glu || !batch_glu || !supported_type || dst->ne[1] > 8) {
            return false;
        }
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// GGML_TQ_MMQ gates the native TQ MMQ prefill path. Read it once: getenv() is short-circuited
// away on NVIDIA but is a libc call per mul_mat node on the AMD path.
static bool ggml_cuda_tq_mmq_enabled() {
    static const bool enabled = getenv("GGML_TQ_MMQ") != nullptr;
    return enabled;
}

static bool ggml_cuda_match_shared_expert(const ggml_cgraph * graph, int routed_idx, int shared_idx) {
    if (routed_idx + 2 >= graph->n_nodes || shared_idx + 2 >= graph->n_nodes || shared_idx < routed_idx + 3) {
        return false;
    }
    const int nodes[] = { routed_idx, routed_idx + 1, routed_idx + 2, shared_idx, shared_idx + 1, shared_idx + 2 };
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU,
                           GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int outputs[] = { routed_idx + 2, shared_idx + 2 };
    if (!ggml_can_fuse_subgraph_ext(graph, nodes, 6, ops, outputs, 2)) {
        return false;
    }

    const ggml_tensor * routed = graph->nodes[routed_idx + 2];
    const ggml_tensor * shared = graph->nodes[shared_idx + 2];
    const ggml_tensor * gate = routed->src[0];
    const ggml_tensor * up = routed->src[1];
    const ggml_tensor * shared_gate = shared->src[0];
    const ggml_tensor * shared_up = shared->src[1];
    const auto is_pair = [&](const ggml_tensor * a, const ggml_tensor * b, int idx) {
        return (a == graph->nodes[idx] && b == graph->nodes[idx + 1]) ||
               (b == graph->nodes[idx] && a == graph->nodes[idx + 1]);
    };
    // only batch-size independent checks here: graph_optimize must produce the same graph topology for every ubatch
    // size, otherwise ggml-alloc has to re-reserve (and the scheduler to synchronize) at runtime.
    // the MMVQ batch size check is done in ggml_cuda_try_fuse
    if (!is_pair(gate, up, routed_idx) || !is_pair(shared_gate, shared_up, shared_idx) ||
            !ggml_cuda_should_fuse_mul_mat(up, gate, routed) ||
            !ggml_cuda_should_fuse_mul_mat(shared_up, shared_gate, shared) ||
            !up->src[0]->buffer ||
            !ggml_is_quantized(up->src[0]->type)) {
        return false;
    }
    const ggml_tensor * input = up->src[1];
    const ggml_tensor * weight = up->src[0];
    const ggml_tensor * shared_weight = shared_up->src[0];
    if (input->op != GGML_OP_RESHAPE || input->src[0] != shared_up->src[1] ||
            input->ne[1] != 1 || input->ne[3] != 1 || !ggml_is_contiguous(input) ||
            !ggml_is_contiguous(shared_up->src[1]) || !ggml_is_matrix(shared_up->src[1]) ||
            weight->type != shared_weight->type || weight->ne[0] != shared_weight->ne[0] ||
            weight->ne[1] != shared_weight->ne[1] || weight->nb[1] != shared_weight->nb[1] || weight->ne[3] != 1 ||
            !ggml_is_matrix(shared_weight) || !ggml_is_contiguous(shared_weight) ||
            !ggml_is_contiguous(shared_gate->src[0]) || !ggml_is_contiguous(routed) || !ggml_is_contiguous(shared)) {
        return false;
    }
    if (shared_weight->op != GGML_OP_NONE || shared_gate->src[0]->op != GGML_OP_NONE ||
            ggml_get_glu_op(routed) != ggml_get_glu_op(shared) ||
            ggml_get_op_params_f32(routed, 3) != ggml_get_op_params_f32(shared, 3)) {
        return false;
    }
    return true;
}

// The weight scale that scale_node (MUL) applies to the output of mm_node (MUL_MAT), or nullptr.
// Shared by ggml_cuda_try_fuse and graph_optimize so that both accept the same patterns.
static const ggml_tensor * ggml_cuda_get_mul_mat_scale(const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    const bool scale_lhs_mm = scale_node->src[0] == mm_node;
    const bool scale_rhs_mm = scale_node->src[1] == mm_node;
    if (!scale_lhs_mm && !scale_rhs_mm) {
        return nullptr;
    }

    const ggml_tensor * scale = scale_lhs_mm ? scale_node->src[1] : scale_node->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != 1 ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// The same for MUL_MAT_ID with one scale per expert: RESHAPE, REPEAT and GET_ROWS (by the ids) of the scales, then the MUL.
static const ggml_tensor * ggml_cuda_get_mul_mat_id_scale(const ggml_tensor * reshape, const ggml_tensor * repeat, const ggml_tensor * getrows,
        const ggml_tensor * scale_node, const ggml_tensor * mm_node) {
    if (repeat->src[0] != reshape || getrows->src[0] != repeat || getrows->src[1] != mm_node->src[2]) {
        return nullptr;
    }
    if (!((scale_node->src[0] == mm_node && scale_node->src[1] == getrows) ||
            (scale_node->src[0] == getrows && scale_node->src[1] == mm_node))) {
        return nullptr;
    }

    const ggml_tensor * scale = reshape->src[0];
    if ((mm_node->src[0]->type != GGML_TYPE_NVFP4 && mm_node->src[0]->type != GGML_TYPE_F8_E4M3) || scale_node->type != GGML_TYPE_F32 ||
            scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != mm_node->src[0]->ne[2] ||
            !ggml_are_same_shape(scale_node, mm_node)) {
        return nullptr;
    }

    return scale;
}

// Buffer- and batch-size independent, so graph_optimize produces the same graph topology for every ubatch size (see #29986).
// up_scale/gate_scale: the MUL nodes that apply the NVFP4 weight scales (per tensor or per expert) between the MUL_MATs and the GLU.
static bool ggml_cuda_mul_mat_q_fusion_matches(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu, const int device,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];

    if ((up->op != GGML_OP_MUL_MAT && up->op != GGML_OP_MUL_MAT_ID) || !ggml_cuda_mmq_fusion_supported(x_up->type) || y->type != GGML_TYPE_F32) {
        return false;
    }

    // The fused kernel is only compiled for weights whose rows fill whole tiles (no fallback).
    if (ggml_cuda_mmq_needs_fallback(x_up->ne[1])) {
        return false;
    }

    if (!ggml_cuda_should_fuse_mul_mat(up, gate, glu, nullptr, nullptr, up_scale, gate_scale)) {
        return false;
    }

    // The fused kernel runs both MUL_MATs at one src1 precision, see ggml_cuda_mul_mat_q.
    if (ggml_prec_get_src(up, 1) != ggml_prec_get_src(gate, 1)) {
        return false;
    }

    // The fused write-back applies SWIGLU_OAI with the default alpha and limit of ggml_cuda_op_swiglu_oai_single.
    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_OAI && (ggml_get_op_params_f32(glu, 2) != 1.702f || ggml_get_op_params_f32(glu, 3) != 7.0f)) {
        return false;
    }

    // NVIDIA only: the fused write-back relies on the MMA accumulator layout.
    return turing_mma_available(ggml_cuda_info().devices[device].cc);
}

static bool ggml_cuda_mmq_few_takes(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc);
static int  ggml_cuda_mmq_exact_mode();

static bool ggml_cuda_should_fuse_mul_mat_q(const ggml_tensor * up, const ggml_tensor * gate, const ggml_tensor * glu,
        const ggml_tensor * up_scale = nullptr, const ggml_tensor * gate_scale = nullptr) {
    // A hinted matmul can be fused, but its unfused path may be faster (e.g. FWHT for GGML_HINT_SRC0_IS_HADAMARD).
    if (ggml_get_op_params_i32(up, 1) != GGML_HINT_NONE || ggml_get_op_params_i32(gate, 1) != GGML_HINT_NONE) {
        return false;
    }

    // The padding of a compute-buffer weight that is a view cannot be cleared, see ggml_cuda_mul_mat.
    const auto bad_padding_clear = [](const ggml_tensor * x) {
        return ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(x) != ggml_backend_buffer_get_alloc_size(x->buffer, x) && x->view_src;
    };
    const int device = ggml_cuda_get_device();
    if (!ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, device, up_scale, gate_scale) || bad_padding_clear(up->src[0]) || bad_padding_clear(gate->src[0])) {
        return false;
    }

    // The batch size checks are done here, not in ggml_cuda_mul_mat_q_fusion_matches.
    const ggml_tensor * x_up = up->src[0];
    const ggml_tensor * y    = up->src[1];
    const int           cc   = ggml_cuda_info().devices[device].cc;

    // For MUL_MAT_ID: same kernel choice as ggml_cuda_mul_mat_id, with the nominal tiles of all experts (the per-expert token counts are only known on the GPU).
    const bool    is_id     = up->op == GGML_OP_MUL_MAT_ID;
    const int64_t ncols     = is_id ? y->ne[2]    : y->ne[1];
    const int64_t nchannels = is_id ? x_up->ne[2] : y->ne[2]*y->ne[3];
    const bool    use_mmvq  = is_id ? ncols <= get_mmvq_mmid_max_batch(x_up->type, cc) : ggml_cuda_should_use_mmvq(x_up->type, cc, ncols);
    // [MMQFEW] do not fuse the matmuls that few-row MMQ takes in ggml_cuda_mul_mat
    if (!is_id && ggml_cuda_mmq_few_takes(x_up, y, up, cc)) {
        return false;
    }
    if (use_mmvq || !ggml_cuda_should_use_mmq(x_up->type, cc, ncols, /*n_experts =*/ is_id ? x_up->ne[2] : 0)) {
        return false;
    }
    if (!is_id && ggml_cuda_mmq_exact_mode() != 0 && ggml_cuda_should_use_mmq_few_exact(x_up, y, up, cc)) {
        return false;
    }

    // The fused kernel needs one block per tile (no stream-k split), so only fuse if the tiling is efficient.
    return ggml_cuda_mmq_fusion_is_efficient(x_up->type, ggml_prec_get_src(up, 1), x_up->ne[1], ncols, nchannels, device);
}

// [MMQFEW] upstream few-row MMQ (#31533): int8 MMA for 2..24 src1 columns of Q8_0, Q3_K..Q6_K, IQ3_S, IQ4_NL, IQ4_XS
// (spec-decoding verify widths). AI4 / AI+ (AIT) / CR / TQ weights never reach it: ggml_cuda_mul_mat dispatches them
// before the route. GGML_CUDA_MMQ_FEW: 1 (set explicitly) = on, except the IQ4_XS widths [PARW] already takes (9..its max);
// 2 = on for every width it supports, PARW included; draft = mode 1 restricted to DFlash/DSpine draft and KV-inject
// graphs (target model weights stay untouched so target logits remain bit-identical); draftx = bit-exact row-parallel
// Q4_K/Q6_K MMQ restricted to DFlash/DSpine draft/inject graphs on widths baseline routes to MMQ (matches regular MMQ
// to 0 ULP, leaving n<=4 on MMVQ); 0 (default) = off (the pre-merge routes).
// GGML_CUDA_MMQ_EXACT: 0 (default) = off; 1 = bit-exact row-parallel Q4_K/Q6_K MMQ on ROUTE_MMQ (e.g. target output.weight
// at n=5..8); 2 = same plus on-GPU bit-exact self-check against regular MMQ (traps on any 1-bit mismatch).
static thread_local bool g_cuda_graph_is_draft = false;
static std::atomic<int64_t> ggml_cuda_mmq_few_count{0};
static std::atomic<int64_t> ggml_cuda_mmq_exact_count{0};

static bool ggml_cuda_tensor_is_draft_tag(const ggml_tensor * t) {
    if (t == nullptr) {
        return false;
    }
    const char c = t->name[0];
    if (c == 'i') {
        return strcmp(t->name, "inp_noise_embd") == 0 ||
               strcmp(t->name, "inp_g_embeddings") == 0 ||
               strcmp(t->name, "inp_target_features") == 0;
    }
    if (c == 'd') {
        return strcmp(t->name, "dspine_lattice") == 0;
    }
    return false;
}

static bool ggml_cuda_cgraph_is_draft(const ggml_cgraph * cgraph) {
    if (cgraph == nullptr) {
        return false;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        if (ggml_cuda_tensor_is_draft_tag(cgraph->nodes[i])) {
            return true;
        }
    }
    for (int i = 0; i < cgraph->n_leafs; ++i) {
        if (ggml_cuda_tensor_is_draft_tag(cgraph->leafs[i])) {
            return true;
        }
    }
    return false;
}

struct ggml_cuda_draft_graph_scope {
    bool prev;
    explicit ggml_cuda_draft_graph_scope(bool is_draft) : prev(g_cuda_graph_is_draft) {
        g_cuda_graph_is_draft = is_draft;
    }
    ~ggml_cuda_draft_graph_scope() {
        g_cuda_graph_is_draft = prev;
    }
};

static int ggml_cuda_mmq_few_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_MMQ_FEW");
        if (e == nullptr || *e == '\0' || strcmp(e, "0") == 0) {
            return 0;
        }
        if (strcmp(e, "1") == 0) {
            return 1;
        }
        if (strcmp(e, "2") == 0) {
            return 2;
        }
        if (strcmp(e, "draft") == 0) {
            return 3;
        }
        if (strcmp(e, "draftx") == 0) {
            return 4;
        }
        GGML_LOG_WARN("%s: GGML_CUDA_MMQ_FEW=\"%s\" is not 0, 1, 2, draft or draftx: few-row MMQ falls back to 0 (the default)\n", __func__, e);
        return 0;
    }();
    return mode;
}

static bool ggml_cuda_mmq_few_draft_scoped() {
    const int mode = ggml_cuda_mmq_few_mode();
    return mode == 3 || mode == 4;
}

static int ggml_cuda_mmq_exact_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_MMQ_EXACT");
        if (e == nullptr || *e == '\0' || strcmp(e, "0") == 0) {
            return 0;
        }
        if (strcmp(e, "1") == 0) {
            return 1;
        }
        if (strcmp(e, "2") == 0) {
            return 2;
        }
        GGML_LOG_WARN("%s: GGML_CUDA_MMQ_EXACT=\"%s\" is not 0, 1 or 2: bit-exact MMQ falls back to 0 (the default)\n", __func__, e);
        return 0;
    }();
    return mode;
}

static bool ggml_cuda_mmq_few_takes(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    const int mode = ggml_cuda_mmq_few_mode();
    if (mode == 0) {
        return false;
    }
    if (mode == 4) {
        return g_cuda_graph_is_draft &&
            !ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1]) &&
            ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[1], /*n_experts =*/ 0) &&
            ggml_cuda_should_use_mmq_few_exact(src0, src1, dst, cc);
    }
    if ((mode == 3 && !g_cuda_graph_is_draft) || !ggml_cuda_should_use_mmq_few(src0, src1, cc)) {
        return false;
    }
    if ((mode == 1 || mode == 3) && src0->type == GGML_TYPE_IQ4_XS && src1->ne[1] > MMVQ_MAX_BATCH_SIZE &&
            src1->ne[1] <= ggml_cuda_iq4xs_wide_max_ncols()) {
        return false; // [PARW] keeps its widths
    }
    return true;
}

static bool ggml_cuda_tq_mmq_supported(const ggml_tensor * src0, const int cc) {
    if (!ggml_cuda_tq_mmq_enabled()) {
        return false;
    }

    const int id = ggml_cuda_get_device();
    return ggml_cuda_mmq_has_config(src0->type, src0->ne[1], cc, ggml_cuda_info().devices[id].smpbo);
}

// [#46] Kernel family ggml_cuda_mul_mat picks once the ConvRot rewrite, the Hadamard hint and the EXL3 branch are behind
// it. One copy: ggml_cuda_mul_mat dispatches on it and ggml_cuda_add_rms_q8_consumer_type asks it which MUL_MAT will
// quantize its activation through the MMVQ shared-quantize cache, so the two cannot drift. Checks run in dispatch order.
enum ggml_cuda_mm_route {
    GGML_CUDA_MM_ROUTE_CUBLAS_FORCED,   // src0 padding cannot be cleared (compute-buffer view), or src1/dst not f32
    GGML_CUDA_MM_ROUTE_FROWS,           // [FROWS] narrow F32/F16/BF16 weight at 2..8 columns, R rows per block (GGML_CUDA_FROWS=1)
    GGML_CUDA_MM_ROUTE_MMVF,
    GGML_CUDA_MM_ROUTE_MMVF_TRANSPOSED, // f32 src0 with one row: src1 is the matrix
    GGML_CUDA_MM_ROUTE_MMF,
    GGML_CUDA_MM_ROUTE_MMQ_FEW,         // [MMQFEW] upstream few-row MMQ (quantizes src1 itself; not through the q8_cache)
    GGML_CUDA_MM_ROUTE_MMVQ,            // ggml_cuda_mul_mat_vec_q with the plain src1 (q8_1 through the q8_cache)
    GGML_CUDA_MM_ROUTE_MMQ,
    GGML_CUDA_MM_ROUTE_OTHER,           // TQ weights and the cuBLAS tail, decided in ggml_cuda_mul_mat
};

static ggml_cuda_mm_route ggml_cuda_mul_mat_route(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
                                                  const int cc, const int warp_size) {
    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    if (bad_padding_clear || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return GGML_CUDA_MM_ROUTE_CUBLAS_FORCED;
    }

    const int64_t ne11 = src1->ne[1];

    if (ggml_cuda_frows_wants(src0, src1, dst, cc)) {
        return GGML_CUDA_MM_ROUTE_FROWS;
    }
    if (ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne11)) {
        // The custom F16 vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        return GGML_CUDA_MM_ROUTE_MMVF;
    }
    // A transposed vector can still use MMVQ (i.e. ne01 == 1)
    if (src0->ne[1] == 1 && ne11 > MMVF_MAX_BATCH_SIZE && dst->ne[2] == 1 && dst->ne[3] == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1->type, cc, warp_size, src1->ne, src1->nb, /*ne11 =*/ 1)) {
        return GGML_CUDA_MM_ROUTE_MMVF_TRANSPOSED;
    }
    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false)) {
        return GGML_CUDA_MM_ROUTE_MMF;
    }

    // TQ weight types use the fused dp4a path (decode) or runtime q8_0 conversion + cuBLAS (prefill),
    // never mmvq/mmq (mmvq's type switch has no TQ cases and aborts).
    const bool is_tq_weight = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S);
    // [KQROWS] plain 2D Q4_K/Q5_K/Q6_K products at 2..8 columns whose shape the row kernel wins (GGML_CUDA_KQ_ROWS=1)
    if (!is_tq_weight && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
            ggml_cuda_kqrows_wants(src0->type, cc, src0->ne[0], src0->ne[1], ne11)) {
        return GGML_CUDA_MM_ROUTE_MMVQ;
    }
    // [MMQFEW] upstream order: MMVQ below the per-type minimum width, few-row MMQ from it up to 24, MMQ above
    if (!is_tq_weight && ggml_cuda_mmq_few_takes(src0, src1, dst, cc)) {
        return GGML_CUDA_MM_ROUTE_MMQ_FEW;
    }
    if (ggml_cuda_should_use_mmvq(src0->type, cc, ne11) && !is_tq_weight) {
        return GGML_CUDA_MM_ROUTE_MMVQ;
    }
    if (ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0)) {
        return GGML_CUDA_MM_ROUTE_MMQ;
    }
    return GGML_CUDA_MM_ROUTE_OTHER;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0_, const ggml_tensor * src1_, ggml_tensor * dst) {
    if (ggml_cuda_q8p_is(src0_)) {
        // [INKDENSE Q8P] decode: planar matvec; larger batches: unpack to Q8_0 blocks in the pool and take the usual path
        if (dst->src[0] == src0_ && dst->src[1] == src1_ && ggml_cuda_q8p_mmv(ctx, &dst, 1)) {
            return;
        }
        const size_t nbytes = ggml_nbytes(src0_);
        const size_t alloc  = std::max(nbytes, ggml_backend_buffer_get_alloc_size(src0_->buffer, src0_));
        ggml_cuda_pool_alloc<char> blocks(ctx.pool(), alloc);
        if (alloc > nbytes) {
            CUDA_CHECK(cudaMemsetAsync(blocks.get() + nbytes, 0, alloc - nbytes, ctx.stream()));
        }
        ggml_cuda_q8p_unpack_to(src0_, blocks.get(), ctx.stream());
        ggml_tensor w = *src0_;
        w.data   = blocks.get();
        w.flags &= ~GGML_CUDA_Q8P_FLAG;
        ggml_cuda_mul_mat(ctx, &w, src1_, dst);
        return;
    }
    // Q8_CR weights are stored rotated: rotate the activations with the same
    // matrix and run the standard Q8_0 kernels (the rotations cancel)
    ggml_cuda_pool_alloc<float> src1_rot_buf;
    ggml_tensor src1_rot;
    ggml_tensor src0_q8_0;
    ggml_tensor src0_q5_0;
    ggml_tensor src0_q6_K_cr;

    const ggml_tensor * src0 = src0_;
    const ggml_tensor * src1 = src1_;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const bool is_cr = src0->type == GGML_TYPE_Q8_CR ||
                       src0->type == GGML_TYPE_Q5_CR ||
                       src0->type == GGML_TYPE_Q6_CR;
    if (is_cr) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        const bool direct_inverse = (cc <= GGML_CUDA_CC_PASCAL && src1->ne[1] == 1) ||
                                    src0->ne[1] <= 4;
        if (direct_inverse && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
                ggml_is_contiguously_allocated(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            if (ggml_cuda_mul_mat_vec_cr(src0->type, src0->data, (const float *) src1->data,
                    (float *) dst->data, src0->ne[1], src1->ne[1], src0->ne[0], cc, ctx.stream())) {
                return;
            }
        }

        const bool bad_padding_clear =
            ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
        if (cc > GGML_CUDA_CC_PASCAL && !bad_padding_clear &&
                src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
                src1->ne[0] % QK8_CR == 0 && ggml_is_contiguously_allocated(src0) &&
                ggml_is_contiguous(src1) && ggml_is_contiguous(dst)) {
            const ggml_tensor * src0_fast = nullptr;
            if (src0->type == GGML_TYPE_Q8_CR) {
                src0_q8_0 = *src0;
                src0_q8_0.type = GGML_TYPE_Q8_0;
                src0_q8_0.nb[0] = sizeof(block_q8_0);
                src0_fast = &src0_q8_0;
            } else if (src0->type == GGML_TYPE_Q5_CR) {
                src0_q5_0 = *src0;
                src0_q5_0.type = GGML_TYPE_Q5_0;
                src0_q5_0.nb[0] = sizeof(block_q5_0);
                src0_fast = &src0_q5_0;
            } else {
                src0_q6_K_cr = *src0;
                src0_q6_K_cr.type = GGML_TYPE_Q6_K;
                src0_fast = &src0_q6_K_cr;
            }

            if (ggml_cuda_should_use_mmvq(src0_fast->type, cc, src1->ne[1])) {
                ggml_cuda_mul_mat_vec_q(ctx, src0_fast, src1, nullptr, dst, nullptr, true);
                return;
            }
            if (ggml_cuda_should_use_mmq(src0_fast->type, cc, src1->ne[1], /*n_experts =*/ 0)) {
                ggml_cuda_mul_mat_q(ctx, src0_fast, src1, nullptr, dst, true);
                return;
            }
        }
    }
#endif

    if (src0->type == GGML_TYPE_Q8_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q8_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q8_0 = *src0;
        src0_q8_0.type = GGML_TYPE_Q8_0;
        src0_q8_0.nb[0] = sizeof(block_q8_0);

        src0 = &src0_q8_0;
        src1 = &src1_rot;
    } else if (src0->type == GGML_TYPE_Q5_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q5_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q5_0 = *src0;
        src0_q5_0.type = GGML_TYPE_Q5_0;
        src0_q5_0.nb[0] = sizeof(block_q5_0);

        src0 = &src0_q5_0;
        src1 = &src1_rot;
    } else if (src0->type == GGML_TYPE_Q6_CR) {
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(src1) || src1->ne[0] % QK8_CR != 0) {
            GGML_ABORT("%s: Q6_CR requires f32 contiguous activations with rows divisible by QK8_CR", __func__);
        }

        src1_rot_buf.alloc(ctx.pool(), ggml_nelements(src1));

        src1_rot   = *src1;
        src1_rot.data = src1_rot_buf.get();
        ggml_cuda_convrot_rotate(ctx, src1, (float *) src1_rot.data);

        src0_q6_K_cr = *src0;
        src0_q6_K_cr.type = GGML_TYPE_Q6_K;

        src0 = &src0_q6_K_cr;
        src1 = &src1_rot;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return;
    }

    // EXL3 trellis weights: whole-tensor reconstruct + cuBLAS (M1 reference path); never mmvq/mmq/mmf
    if (ggml_exl3_bits(src0->type) != 0) {
        ggml_cuda_mul_mat_exl3(ctx, src0, src1, dst);
        return;
    }

    if (src0->type == GGML_TYPE_AIF25_U || src0->type == GGML_TYPE_AIF25_U2 || src0->type == GGML_TYPE_AIF175_U2 || src0->type == GGML_TYPE_AIF25_U2_512) {
        ggml_cuda_mul_mat_aif25(ctx, src0, src1, dst);
        return;
    }

    if (ggml_ai4_rate(src0->type) != 0) {
        ggml_cuda_mul_mat_ai4(ctx, src0, src1, dst);
        return;
    }

    if (ggml_ait_rate(src0->type) != 0) {
        ggml_cuda_mul_mat_ait(ctx, src0, src1, dst);
        return;
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // [#46] routing decision shared with the ADD + RMS_NORM + MUL q8_1 prefill (ggml_cuda_add_rms_q8_consumer_type)
    const ggml_cuda_mm_route route = ggml_cuda_mul_mat_route(src0, src1, dst, cc, warp_size);

    if (route == GGML_CUDA_MM_ROUTE_CUBLAS_FORCED) {
        ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
        return;
    }
    if (route == GGML_CUDA_MM_ROUTE_FROWS) {
        ggml_cuda_frows_mul_mat(ctx, src0, src1, dst);
        return;
    }
    if (route == GGML_CUDA_MM_ROUTE_MMVF) {
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (route == GGML_CUDA_MM_ROUTE_MMVF_TRANSPOSED) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return;
    }
    if (route == GGML_CUDA_MM_ROUTE_MMF) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return;
    }

    // TQ weight types use the fused dp4a path (decode) or runtime q8_0 conversion + cuBLAS (prefill),
    // never mmvq/mmq (mmvq's type switch has no TQ cases and aborts).
    const bool is_tq_weight = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S);
    // [KQTC] K-quant / IQ3_S at 2..8 columns on int8 tensor cores (GGML_CUDA_KQ_TC, default off)
    // [KQROWS] a shape the row kernel's default table claims stays on the row kernel even with KQTC on: the table only
    // claims cells where the row kernel measured faster than both the default route and KQTC (kq_table.py KQ_RIVALS)
    const bool kqrows_claims = route == GGML_CUDA_MM_ROUTE_MMVQ &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_cuda_kqrows_wants(src0->type, cc, src0->ne[0], src0->ne[1], src1->ne[1]);
    if (!kqrows_claims && (route == GGML_CUDA_MM_ROUTE_MMVQ || route == GGML_CUDA_MM_ROUTE_MMQ) &&
            ggml_cuda_mul_mat_kq_tc_try(ctx, src0, src1, dst)) {
        return;
    }
    // [Q8TC-MU] Q8_0 multi-slot verify widths (9..32) as <= 8-column f16 tensor-core launches (GGML_CUDA_Q8TC_MU, default off)
    if ((route == GGML_CUDA_MM_ROUTE_MMQ_FEW || route == GGML_CUDA_MM_ROUTE_MMQ) && ggml_cuda_q8tc_wide(ctx, src0, src1, dst)) {
        return;
    }
    if (route == GGML_CUDA_MM_ROUTE_MMQ_FEW) {
        ggml_cuda_mmq_few_count.fetch_add(1, std::memory_order_relaxed);
        const int few_mode = ggml_cuda_mmq_few_mode();
        if (few_mode == 3 || few_mode == 4) {
            static std::atomic_flag logged_draft = ATOMIC_FLAG_INIT;
            if (!logged_draft.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("MMQ FEW: %s mode active (type=%s, m=%lld, n=%lld, k=%lld)\n",
                        few_mode == 4 ? "draftx (bit-exact)" : "draft-only",
                        ggml_type_name(src0->type), (long long) src0->ne[1], (long long) src1->ne[1], (long long) src0->ne[0]);
            }
            // harness audit: one line per distinct weight (type, m, k) that takes MMQ_FEW in draft/draftx mode, so a gate can
            // prove no target-only weight type/shape is routed here (scope-leak check).
            {
                static std::mutex audit_mu;
                static std::vector<std::array<int64_t, 3>> audit_seen;
                const std::array<int64_t, 3> key = { (int64_t) src0->type, src0->ne[1], src0->ne[0] };
                std::lock_guard<std::mutex> lk(audit_mu);
                if (audit_seen.size() < 256 && std::find(audit_seen.begin(), audit_seen.end(), key) == audit_seen.end()) {
                    audit_seen.push_back(key);
                    GGML_LOG_INFO("MMQ FEW: draft weight (type=%s, m=%lld, k=%lld, name=%s)\n", ggml_type_name(src0->type),
                            (long long) src0->ne[1], (long long) src0->ne[0], src0->name);
                }
            }
        }
        if (few_mode == 4) {
            ggml_cuda_mul_mat_q_few_exact(ctx, src0, src1, dst, /*self_check =*/ false);
        } else {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, dst);
        }
        return;
    }
    if (route == GGML_CUDA_MM_ROUTE_MMVQ) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    if (route == GGML_CUDA_MM_ROUTE_MMQ) {
        // [PARW] multi-slot verify widths (9..32) of IQ4_XS: int8 tensor-core matvec instead of an MMQ tile
        if (ggml_cuda_mul_mat_iq4xs_wide_try(ctx, src0, src1, dst)) {
            return;
        }
        const int exact_mode = ggml_cuda_mmq_exact_mode();
        if (exact_mode != 0 && ggml_cuda_should_use_mmq_few_exact(src0, src1, dst, cc)) {
            ggml_cuda_mmq_exact_count.fetch_add(1, std::memory_order_relaxed);
            static std::atomic_flag logged_exact = ATOMIC_FLAG_INIT;
            if (!logged_exact.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("MMQ EXACT: active (mode=%d, type=%s, m=%lld, n=%lld, k=%lld)\n",
                        exact_mode, ggml_type_name(src0->type),
                        (long long) src0->ne[1], (long long) src1->ne[1], (long long) src0->ne[0]);
            }
            ggml_cuda_mul_mat_q_few_exact(ctx, src0, src1, dst, /*self_check =*/ exact_mode == 2);
            return;
        }
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
        return;
    }
    // TQ weight types: fused dp4a path (decode) or runtime q8_0 conversion + cuBLAS (prefill).
    // Note: upstream removed the fork's `!split` guard, so TQ weights on multi-GPU split layouts
    // are routed to the fused kernel like any other batch (the split layout is not specially handled).
    //
    // The fused TQ kernels index src1/dst as flat contiguous buffers (no nb[] stride handling in
    // mmvq-tq.cu), so permuted/viewed activations (e.g. DeepSeek-V4 MLA projections) must take the
    // stride-aware cuBLAS fallback below, which dequantizes TQ via ggml_get_to_fp16_cuda.
    // They also treat src1 as one [K, N] matrix. For contiguous src1 and dst against a 2D weight
    // that is exact with N = ne11*ne12*ne13, so the column count below folds the batch dims in: a
    // hybrid model's GDN output projection takes [K, n_seq_tokens, n_seqs], and with several
    // sequences in a ubatch only the first sequence's columns used to be computed. A batched
    // (3D/4D) weight is not one matrix, so it takes the cuBLAS fallback.
    const bool    tq_fast_path_ok = ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
                                    src0->ne[2] == 1 && src0->ne[3] == 1;
    const int64_t tq_ncols        = ggml_nrows(src1);

    // GGML_TYPE_TQ3_1S: the fused warp-scalar kernel (mul_mat_tq3_1s_multi /
    // tq_prerotate_activation in mmvq-tq.cu) is disabled here pending a fix.
    // Root-caused via eval-callback node-diffing on DeepSeek-V4-Flash (real
    // TQ3_1S attn/ffn weights, CUDA vs CPU-oracle): output for some MUL_MAT
    // nodes (e.g. blk.N.attn_q_a, a 4096->1024 low-rank bottleneck) diverges
    // ~2%/layer, compounding over 61 layers into incoherent generation on
    // CUDA (coherent on CPU/Metal). The math of the fused kernel (per-block
    // WHT rotation + centroid dot product) was verified bit-for-bit
    // equivalent to the (known-correct) dequantize_tq3_1s inverse-WHT used
    // by the cuBLAS fallback, and switching the pre-rotated activation
    // buffer from half to float (removing one candidate precision loss)
    // made no measurable difference — so this is very likely a reduction-
    // order/cancellation sensitivity in the kernel's per-lane accumulation
    // for real (non-synthetic) weight/activation distributions rather than
    // a simple indexing bug: test-backend-ops MUL_MAT cases at the exact
    // failing shape (tq3_1s, m=1024, n=8, k=4096) pass with random data.
    // Disabling *only* TQ3_1S here (confirmed via a direct A/B on the CUDA0
    // repro: forcing all TQ mul_mats through cuBLAS restores coherent
    // output) routes it to the verified-correct dequant+cuBLAS path below.
    // TQ4_1S (dp4a and the AMD scalar variant) is untouched — no model on
    // hand uses it and there's no evidence it shares this bug, so the fast
    // path stays enabled for that type to avoid regressing existing users.
#if defined(GGML_USE_HIP)
    // HIP A/B (gfx1100): the TQ3_1S fused-kernel disable was root-caused and
    // confirmed only on CUDA0 (DeepSeek-V4). Reduction-order cancellation is
    // hardware-specific, so test the fused path on RDNA3 rather than inheriting
    // the CUDA disable and forcing the slow dequant+hipBLAS path.
    // Toggleable for the perplexity A/B: fused-on by default on gfx1100,
    // TQ3_FUSE_OFF=1 forces the verified dequant+hipBLAS path.
    static const bool tq3_fuse_off = (getenv("TQ3_FUSE_OFF") != nullptr);
    const bool tq3_1s_fused_disabled = (src0->type == GGML_TYPE_TQ3_1S) && tq3_fuse_off;
#else
    const bool tq3_1s_fused_disabled = (src0->type == GGML_TYPE_TQ3_1S);
#endif

    if (is_tq_weight && tq_fast_path_ok && !tq3_1s_fused_disabled && tq_ncols <= MMVQ_MAX_BATCH_SIZE) {
        // Fused TQ weight mul_mat with pre-rotated activations via warp shuffle WHT
        // Handles ne[1]=1 (decode) and ne[1]≤8 (multi-token / speculative decoding)
        ggml_cuda_mul_mat_tq(ctx, src0, src1, dst);
        return;
    }
    if (is_tq_weight && tq_fast_path_ok && src0->type == GGML_TYPE_TQ4_1S
            && (amd_mfma_available(cc) || amd_wmma_available(cc) || GGML_CUDA_CC_IS_RDNA2(cc))
            && ggml_cuda_tq_mmq_supported(src0, cc)) {
        // Phase 2 (gfx90a): native MFMA-i8 MMQ prefill via activation pre-rotation.
        // A/B against the cuBLAS path below (unset GGML_TQ_MMQ to fall back).
        ggml_cuda_mul_mat_tq4_1s_mmq(ctx, src0, src1, dst);
        return;
    }
    if (is_tq_weight && tq_fast_path_ok && src0->type == GGML_TYPE_TQ4_1S) {
        // Large prefill: runtime TQ4_1S -> q8_0 scratch conversion + cuBLAS
        ggml_cuda_mul_mat_tq4_1s_cublas(ctx, src0, src1, dst);
        return;
    }
    // [v1.0 FP8] native FP8 (E4M3) GEMM through cuBLASLt where the hardware has it; otherwise the cuBLAS path below
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst)) {
        return;
    }

    ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
static bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return true;
    }

    if (ggml_ai4_rate(src0->type) != 0) {
        return ggml_cuda_ai4_id_needs_sync(cc, src0->type);
    }
    if (ggml_cuda_aif_rows_supported(dst)) {
        return false;   // [KAIFUSE R2] device-side row groups, no host sync
    }
    if (ggml_cuda_dspark_f16_rows_supported(dst)) {
        return false;   // [DSPARK] capture-safe F16 1-row-expert shortlist GEMV, no host sync
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    // TQ weights take the capture-safe device-routed matvec (ggml_cuda_mul_mat_id_tq) at small
    // batch with contiguous src1; only the large-batch dequant-to-f16 cuBLAS fallback still
    // synchronizes the stream. Keep this in sync with the dispatch in ggml_cuda_mul_mat_id.
    if (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S) {
        return dst->ne[2] > MMVQ_MAX_BATCH_SIZE || !ggml_is_contiguous(src1);
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc)) {
                return false;
            }
        } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                ggml_cuda_should_use_mmvf(src0, cc, warp_size, dst->ne[2])) {
            return false;
        } else if (src0->type != GGML_TYPE_F8_E4M3 && GGML_CUDA_CC_IS_AMD(cc)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    // TQ weights: small batch uses the capture-safe device-routed matvec (ggml_cuda_mul_mat_id_tq);
    // large batch falls through to the dequant-to-f16 cuBLAS path, which synchronizes the stream.
    const bool is_tq_weight_id = (src0->type == GGML_TYPE_TQ4_1S || src0->type == GGML_TYPE_TQ3_1S);
    if (ggml_ai4_rate(src0->type) != 0) {
        ggml_cuda_mul_mat_id_ai4(ctx, dst);
        return;
    }
    if (ggml_cuda_aif_rows_supported(dst)) {
        ggml_cuda_mul_mat_id_aif_rows(ctx, dst);
        return;
    }
    if (ggml_cuda_dspark_f16_rows_supported(dst)) {
        ggml_cuda_dspark_mul_mat_id_f16_rows(ctx, dst);
        return;
    }
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (is_tq_weight_id && ggml_is_contiguous(src1)) {
                // Device-side expert routing: no host sync, so the whole decode step is graph-capturable.
                ggml_cuda_mul_mat_id_tq(ctx, src0, src1, ids, dst);
                return;
            }
            if (ggml_is_quantized(src0->type) && !is_tq_weight_id) {
                const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
                if (ne2 <= mmvq_mmid_max) {
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else if (src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_cuda_should_use_mmvf(src0, cc, warp_size, ne2)) {
                // [v1.0 FP8] FP8 experts take MMVF at small batch on every vendor (matches mul_mat_id_needs_sync)
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return;
            } else if (!ggml_is_quantized(src0->type)) {
                // ggml_cuda_mul_mat_vec_f() needs an even column count and suitably aligned
                // strides. ggml_cuda_should_use_mmvf() is exactly that predicate, and the
                // non-id path above already consults it; this shortcut did not, so an expert
                // matrix with an odd k reached the kernel and tripped its ncols assert.
                // Declining here falls through to the sorted-routing path below.
                if (GGML_CUDA_CC_IS_AMD(cc) &&
                    ggml_cuda_should_use_mmvf(src0->type, cc, ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size, src0->ne, src0->nb, src1->ne[2])) {
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        // Phase 2: native TQ4_1S MFMA MMQ for large-batch (prefill) MoE experts (gfx90a). Reached
        // only when ne2 > MMVQ_MAX_BATCH_SIZE (the small-batch TQ path above returns for decode).
        // Pre-rotates the activation once, then runs MMQ_ID with the TQ4_1S int8-centroid load_tiles,
        // avoiding the 2x-slower dequant-to-f16 cuBLAS fallback so native (GGML_TQ_NATIVE) experts
        // keep their ~1.7x-smaller 5bpw footprint without a prefill penalty. Env-gated by GGML_TQ_MMQ.
        if (is_tq_weight_id && src0->type == GGML_TYPE_TQ4_1S && (amd_mfma_available(cc) || amd_wmma_available(cc) || GGML_CUDA_CC_IS_RDNA2(cc))
                && ggml_is_contiguous(src1) && ggml_cuda_tq_mmq_supported(src0, cc)) {
            ggml_cuda_mul_mat_id_tq4_1s_mmq(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_F8_E4M3 ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);
    std::vector<int32_t> tokens_per_expert(ne02, 0);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    // Build the expert routing: ids_to_sorted | ids_from_sorted packed into ids_buf_dev,
    // plus tokens_per_expert. By default this is done on-device (a counting sort) so the
    // GPU is not left idle copying ids to the host and sorting token-slots by expert on
    // the CPU. Set GGML_MOE_HOST_ROUTE=1 to force the original host-side routing loop.
    static const bool moe_host_route = (getenv("GGML_MOE_HOST_ROUTE") != nullptr);
    if (!moe_host_route) {
        ggml_cuda_pool_alloc<int32_t> tpe_dev(ctx.pool(), ne02);
        ggml_cuda_pool_alloc<int32_t> off_dev(ctx.pool(), ne02);
        ggml_cuda_pool_alloc<int32_t> fill_dev(ctx.pool(), ne02);
        ggml_cuda_moe_build_sorted_ids(
            ids->data, (int)ne12, (int)n_expert_used, (int)ne02, (int)ne11,
            ids->nb[0], ids->nb[1],
            ids_buf_dev.ptr, ids_buf_dev.ptr + ne_get_rows,
            tpe_dev.ptr, off_dev.ptr, fill_dev.ptr, stream);
        // Only tokens_per_expert (ne02 ints) needs to reach the host, for GEMM sizing.
        CUDA_CHECK(cudaMemcpyAsync(tokens_per_expert.data(), tpe_dev.ptr, ne02*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    } else {
        std::vector<int32_t> ids_to_sorted_host;
        ids_to_sorted_host.reserve(2*ne_get_rows);
        std::vector<int32_t> ids_from_sorted_host(ne_get_rows);

        std::vector<char> ids_host(ggml_nbytes(ids));
        CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
            for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
                for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                    const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                    assert(expert_to_use >= 0 && expert_to_use < ne02);
                    if (expert_to_use == i02) {
                        ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                        ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                        tokens_per_expert[i02]++;
                        break;
                    }
                }
            }
        }

        GGML_ASSERT(ids_to_sorted_host.size() == size_t(ne_get_rows));

        ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

        CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
        ne10, nb11, nb12, nb13,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
    CUDA_CHECK(cudaGetLastError());

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_kv_stream_staged_set_rows_range(
        const ggml_backend_cuda_kv_stream_runtime_t runtime, const ggml_tensor * dst,
        int64_t * first_row, int64_t * row_count) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    // set_rows_cuda_turbo{2,3,4,5,6} (set-rows.cu) write F32 -> turbo K/V but
    // don't accept a row-base offset, which the true page-staging path below
    // relies on. Force turbo writes through the online_write mirror fallback
    // instead (two absolute-position ggml_cuda_op_set_rows calls, no offset
    // needed).
    if (dst->type == GGML_TYPE_TURBO2_0 || dst->type == GGML_TYPE_TURBO3_0 ||
            dst->type == GGML_TYPE_TURBO4_0 || dst->type == GGML_TYPE_TQ5_0 ||
            dst->type == GGML_TYPE_TQ6_0) {
        return false;
    }
    if (runtime == nullptr || runtime->resident_cache == nullptr ||
            runtime->dirty_rows_remaining == 0 || runtime->dirty_rows.size() <= 1 ||
            src0 == nullptr || src1 == nullptr || src0->type != GGML_TYPE_F32 ||
            src1->type != GGML_TYPE_I64 ||
            !ggml_backend_cuda_kv_stream_get_type_capabilities(
                dst->type).online_write ||
            src0->ne[1] != int64_t(runtime->dirty_rows.size()) ||
            ggml_nelements(src1) != int64_t(runtime->dirty_rows.size()) ||
            src0->ne[2] != 1 || src0->ne[3] != 1 ||
            dst->nb[1] != ggml_row_size(dst->type, dst->ne[0])) {
        return false;
    }

    const int64_t first = runtime->dirty_rows.front();
    const int64_t count = int64_t(runtime->dirty_rows.size());
    if (first < 0 || first + count > dst->ne[1]) {
        return false;
    }
    for (int64_t i = 1; i < count; ++i) {
        if (runtime->dirty_rows[size_t(i)] != first + i) {
            return false;
        }
    }

    *first_row = first;
    *row_count = count;
    return true;
}

// [GDNREC] GGML_CUDA_GDN_REC_SIDE=1 (default off, only with GGML_CUDA_GDN_SIDE=1): graph_optimize sets the no-record
// bit on small-batch gated_delta_net calls that emit ingredients AND records the node in a runtime mark set
// (ggml_cuda_gdn_rec_side_mark); here such a call (flag on + bit + mark) forks
// its ingredient record (ggml_cuda_gdn_record: raw k, v, g, beta copies into the op output or the direct ring) onto the
// second stream, runs the recurrence on the main stream, and joins right after it, so the record overlaps the
// recurrence and every later reader of the slots (the ring cpy, the next round's prefix) sees it. Both kernels read
// only the op inputs and write disjoint bytes. Without a free second stream (inside a GGML_CUDA_GRAPH_OPT concurrent
// run) the record runs serially on the current stream. Same bytes either way. The plain bit keeps its documented meaning
// ("skip the slots, an external recorder fills them"): a node with the bit but without the mark (test-backend-ops, any
// other caller) runs the no-record op only.
static bool ggml_cuda_gdn_rec_side_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_REC_SIDE"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

struct ggml_cuda_gdn_rec_side_state {
    std::mutex mtx;
    std::unordered_set<const ggml_tensor *> marked;   // nodes graph_optimize split, see ggml_cuda_gdn_rec_side_mark
    std::atomic<uint64_t> n_side{0}, n_serial{0};      // records launched since the last mark pass
};

static ggml_cuda_gdn_rec_side_state & ggml_cuda_gdn_rec_side_st() {
    static ggml_cuda_gdn_rec_side_state st;
    return st;
}

static bool ggml_cuda_gdn_rec_side_marked(const ggml_tensor * t) {
    if (!ggml_cuda_gdn_rec_side_enabled() || ggml_get_op_params_i32(t, 1) == 0 || !ggml_gated_delta_net_get_no_record(t)) {
        return false;
    }
    ggml_cuda_gdn_rec_side_state & st = ggml_cuda_gdn_rec_side_st();
    std::lock_guard<std::mutex> lock(st.mtx);
    return st.marked.count(t) != 0;
}

static cudaEvent_t ggml_cuda_gdn_rec_event(int device, int which) {
    static cudaEvent_t ev[GGML_CUDA_MAX_DEVICES][2] = {};
    if (ev[device][which] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[device][which], cudaEventDisableTiming));
    }
    return ev[device][which];
}

static void ggml_cuda_op_gated_delta_net_rec_side(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int dev = ctx.device;
    if (ctx.curr_stream_no != 0) {
        ggml_cuda_op_gated_delta_net(ctx, dst);
        ggml_cuda_gdn_record(ctx, dst, ctx.stream());
        ggml_cuda_gdn_rec_side_st().n_serial.fetch_add(1);
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_WARN("%s: GGML_CUDA_GDN_REC_SIDE=1: %s ran on stream %d, ingredient record serial after it\n",
                          __func__, dst->name, ctx.curr_stream_no);
        }
        return;
    }
    cudaStream_t main_s = ctx.stream(dev, 0);
    cudaStream_t side_s = ctx.stream(dev, 1);
    CUDA_CHECK(cudaEventRecord(ggml_cuda_gdn_rec_event(dev, 0), main_s));
    CUDA_CHECK(cudaStreamWaitEvent(side_s, ggml_cuda_gdn_rec_event(dev, 0), 0));
    ggml_cuda_gdn_record(ctx, dst, side_s);
    CUDA_CHECK(cudaEventRecord(ggml_cuda_gdn_rec_event(dev, 1), side_s));
    ggml_cuda_op_gated_delta_net(ctx, dst);
    CUDA_CHECK(cudaStreamWaitEvent(main_s, ggml_cuda_gdn_rec_event(dev, 1), 0));
    ggml_cuda_gdn_rec_side_st().n_side.fetch_add(1);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
    if (ggml_cuda_moe_skipmass_supports(dst)) { return ggml_cuda_moe_skipmass_compute(ctx, dst); }
    // [HEAD2] LLAMA_HEAD2 (default off): the relaid-out output head
    if (ggml_cuda_head2_active() && ggml_cuda_head2_forward(ctx, dst)) {
        return true;
    }
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS: {
            bool staged = false;
            bool mirrored = false;
            if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(dst);
                    runtime != nullptr && runtime->resident_cache != nullptr) {
                ggml_cuda_kv_stream_resident_cache_mark_dirty(
                    runtime->resident_cache, dst, dst->src[1]);
                int64_t first_row = 0;
                int64_t row_count = 0;
                staged = ggml_cuda_kv_stream_staged_set_rows_range(
                    runtime, dst, &first_row, &row_count);
                if (runtime->dirty_rows_remaining > 0) {
                    --runtime->dirty_rows_remaining;
                }
                if (staged) {
                    void * mirror_data = nullptr;
                    ggml_cuda_kv_stream_resident_cache_get_mirror(
                        runtime->resident_cache, dst, &mirror_data);
                    ggml_cuda_op_set_rows_staged(
                        ctx, dst, first_row, row_count, mirror_data);
                    if (mirror_data != nullptr) {
                        ggml_cuda_kv_stream_resident_cache_mark_mirrored(
                            runtime->resident_cache, dst);
                    }
                    ++runtime->staged_set_rows;
                    runtime->staged_set_rows_bytes += size_t(row_count)*dst->nb[1];
                } else if (dst->src[0]->type == GGML_TYPE_F32 &&
                        dst->src[1]->type == GGML_TYPE_I64 &&
                        ggml_backend_cuda_kv_stream_get_type_capabilities(dst->type).online_write) {
                    void * mirror_data = nullptr;
                    if (ggml_cuda_kv_stream_resident_cache_get_mirror(
                            runtime->resident_cache, dst, &mirror_data)) {
                        ggml_cuda_op_set_rows(ctx, dst);
                        ggml_tensor mirror = *dst;
                        mirror.data = mirror_data;
                        ggml_cuda_op_set_rows(ctx, &mirror);
                        ggml_cuda_kv_stream_resident_cache_mark_mirrored(
                            runtime->resident_cache, dst);
                        mirrored = true;
                    }
                }
            }
            if (!staged && !mirrored) {
                ggml_cuda_op_set_rows(ctx, dst);
            }
            break;
        }
        case GGML_OP_TURBO_WHT:
            ggml_cuda_turbo_wht(ctx, dst);
            break;
        case GGML_OP_SJKVARN_SEAL:
            ggml_cuda_sj_kvarn_seal(ctx, dst);
            break;
        case GGML_OP_LSA_BLOCK_SELECT:
            ggml_cuda_lsa_block_select(ctx, dst);
            break;
        case GGML_OP_LSA_COMP_MERGE:
            ggml_cuda_lsa_comp_merge(ctx, dst);
            break;
        case GGML_OP_LSA_UNIT_LSE:
            ggml_cuda_lsa_unit_lse(ctx, dst);
            break;
        case GGML_OP_LSA_R2_MASS:
            ggml_cuda_lsa_r2_mass(ctx, dst);
            break;
        case GGML_OP_DEPTH_MIX:
            ggml_cuda_depth_mix(ctx, dst);
            break;
        case GGML_OP_LOOP_GATE:
            ggml_cuda_loop_gate(ctx, dst);
            break;
        case GGML_OP_LSA_PREFETCH:
            ggml_cuda_lsa_prefetch(ctx, dst); // no-op unless the body has record-page slots
            break;
        case GGML_OP_MOE_OG_SLOTS:
            ggml_cuda_moe_og_slots(ctx, dst); // fork (ONEGRAPH)
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_cuda_op_swiglu_clamp(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            if (!ggml_cuda_moe_cache_device_compute(ctx, dst)) {
                ggml_cuda_mul_mat_id(ctx, dst);
            }
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_cuda_op_conv3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_cuda_op_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_cuda_op_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            // TurboQuant: the source only ever checks "does K or V have a
            // kv-stream runtime attached" here, matching its one validated
            // config (head_dim == KV_STREAM_HEAD_DIM) where that's always
            // equivalent to "does this op actually fit the streamed kernel's
            // constraints" (ggml_cuda_kv_stream_fattn_fits, already used this
            // way in supports_op below). A streamed cache on a model with a
            // different head_dim still gets a runtime attached but can't use
            // the streamed kernel - fall back to plain attention instead of
            // asserting inside ggml_cuda_kv_stream_fattn.
            ggml_cuda_flash_attn_ext_rows_mask(ctx, dst);
            if ((ggml_cuda_kv_stream_runtime_from_tensor(dst->src[1]) != nullptr ||
                    ggml_cuda_kv_stream_runtime_from_tensor(dst->src[2]) != nullptr) &&
                    ggml_cuda_kv_stream_fattn_fits(dst)) {
                ggml_cuda_kv_stream_fattn(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext(ctx, dst);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            if (ggml_cuda_gdn_rec_side_marked(dst)) {
                ggml_cuda_op_gated_delta_net_rec_side(ctx, dst);  // [GDNREC]
            } else {
                ggml_cuda_op_gated_delta_net(ctx, dst);
            }
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_cuda_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_cuda_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_cuda_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_DOWN:
            ggml_cuda_op_dsv4_hc_down(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_UP:
            ggml_cuda_op_dsv4_hc_up(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_cuda_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_TOP_K_MASK:
            ggml_cuda_op_top_k_mask(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed\n", __func__, ggml_op_desc(dst));
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");
    ggml_cuda_q8p_to_blocks(tensor);

    CUDA_CHECK(ggml_cuda_memcpy_h2d_async((char *) tensor->data + offset, data, size, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");
    ggml_cuda_q8p_to_blocks(tensor);

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");
    ggml_cuda_q8p_to_blocks(tensor);

    CUDA_CHECK(ggml_cuda_memcpy_h2d_2d_async(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(ggml_backend_buffer_is_cuda(buf) &&
        static_cast<ggml_backend_cuda_buffer_context *>(buf->context)->device == cuda_ctx->device &&
        "unsupported buffer type");
    ggml_cuda_q8p_to_blocks(tensor);

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_cuda_q8p_any(src) || ggml_cuda_q8p_any(dst)) {
        return false;   // [INKDENSE Q8P] the scheduler falls back to the synchronous copy, which converts
    }
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        // compare the backing physical devices: distinct virtual devices may share one physical GPU,
        // in which case a same-device copy (not a peer copy) is required
        const int src_physical = ggml_cuda_get_physical_device(cuda_ctx_src->device);
        const int dst_physical = ggml_cuda_get_physical_device(cuda_ctx_dst->device);
        if (src_physical == dst_physical) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else if (ggml_cuda_info().peer_access[cuda_ctx_src->device][cuda_ctx_dst->device]) {
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, cuda_ctx_dst->device, src->data, cuda_ctx_src->device, ggml_nbytes(dst), cuda_ctx_src->stream()));
        } else if (ggml_cuda_peer_copy_on() && ggml_cuda_peer_copy(backend_src, backend_dst, src, dst)) {
            // GGML_PEER_EXPERTS copy hook (off unless enabled): mailbox post/wait, stream-ordered on both sides
            return true;
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_physical, src->data, src_physical, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        // record event on src stream after the copy
        if (!cuda_ctx_src->copy_event) {
            ggml_cuda_set_device(cuda_ctx_src->device);
            CUDA_CHECK(cudaEventCreateWithFlags(&cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }

        CUDA_CHECK(cudaEventRecord(cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (moe_cs_help_enabled()) {
        cudaError_t status;
        while ((status = cudaStreamQuery(cuda_ctx->stream())) == cudaErrorNotReady) { moe_cs_help(); }
        CUDA_CHECK(status);
    } else {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    }

    GGML_UNUSED(backend);
}

static void ggml_backend_cuda_graph_reset_locked(ggml_backend_cuda_context * cuda_ctx) {
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
#ifdef USE_CUDA_GRAPH
    cuda_ctx->cuda_graphs.clear();
    cuda_ctx->graph_share.clear();  // [GRAPHSHARE] the shared executables went with their last graph
    cuda_ctx->last_graph_eviction_sweep = 0;
#endif
    cuda_ctx->stream_context().reset();
}

bool ggml_backend_cuda_graph_reset(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }

    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, [] {
        return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0;
    });
    ggml_backend_cuda_graph_reset_locked(cuda_ctx);
    return true;
}

// Optional backend proc used only at an idle prompt-to-generation transition.
// It deliberately keeps shared pools: a peer's captured graphs may still hold
// their addresses even when no C++ allocation handle is currently outstanding.
size_t ggml_backend_cuda_pool_trim(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return 0;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, [] {
        return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0;
    });
#ifdef USE_CUDA_GRAPH
    if (!cuda_ctx->cuda_graphs.empty()) {
        GGML_LOG_WARN("%s: retained CUDA graphs; trim skipped\n", __func__);
        return 0;
    }
#endif
    ggml_cuda_set_device(cuda_ctx->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    size_t free_before = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_before, &total));
    size_t released = 0;
    size_t active_pools = 0;
    size_t shared_pools = 0;
    for (int dev = 0; dev < GGML_CUDA_MAX_DEVICES; ++dev) {
        for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream) {
            ggml_cuda_pool * pool = cuda_ctx->pools[dev][stream].get();
            if (!pool) {
                continue;
            }
            if (auto * ref = dynamic_cast<ggml_cuda_pool_shared_ref *>(pool)) {
                if (ref->pool.use_count() > 1) {
                    ++shared_pools;
                    continue;
                }
                // The peer detached and cleared its graphs; this context is the only remaining owner.
                pool = ref->pool.get();
            }
            if (auto * legacy = dynamic_cast<ggml_cuda_pool_leg *>(pool)) {
                const size_t before = legacy->pool_size;
                legacy->clear_pool(); // Only cached, unused blocks are in buffer_pool.
                released += before - legacy->pool_size;
                active_pools += legacy->pool_size != 0;
            }
#if defined(GGML_USE_VMM)
            else if (auto * vmm = dynamic_cast<ggml_cuda_pool_vmm *>(pool)) {
                active_pools += vmm->pool_used != 0;
                released += vmm->trim_unused(); // Refuses every outstanding allocation.
            }
#endif
        }
    }
    ggml_cuda_set_device(cuda_ctx->device);
    size_t free_after = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_after, &total));
    GGML_LOG_INFO("%s: CUDA temporary pool return bytes: released=%zu free_before=%zu free_after=%zu active_pools=%zu shared_pools=%zu\n",
            __func__, released, free_before, free_after, active_pools, shared_pools);
    return released;
}

static bool ggml_backend_cuda_reset_scratch(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, [] {
        return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0;
    });
    ggml_backend_cuda_graph_reset_locked(cuda_ctx);
    // Pool addresses and BLAS workspaces cannot survive in a captured graph.
    cuda_ctx->release_scratch(true);
    return true;
}

static constexpr size_t GGML_CUDA_BORROWED_BLAS_BYTES = 4ull * 1024 * 1024;

static bool ggml_cuda_borrowed_weight_type(ggml_type type) {
    return type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q8_0 ||
           type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

static bool ggml_cuda_borrowed_plan(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph,
        std::vector<std::vector<size_t>> & plan, size_t & total, size_t & largest) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || CUBLAS_VER_MAJOR < 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR < 2)
    GGML_UNUSED_VARS(ctx, graph, plan, total, largest);
    return false;
#else
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
        return false;
    }
    const ggml_cuda_draft_graph_scope draft_scope(ggml_cuda_mmq_few_draft_scoped() && ggml_cuda_cgraph_is_draft(graph));
    total = largest = GGML_CUDA_BORROWED_BLAS_BYTES;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        std::vector<size_t> allocs;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (node->src[s] && node->src[s]->buffer && ggml_backend_buft_is_cuda_kv_stream(node->src[s]->buffer->buft)) {
                return false;
            }
        }
        if (ggml_cuda_head2_active() && ggml_cuda_head2_touches(node)) {
            return false; // [HEAD2] its scratch is not in this plan
        }
        switch (node->op) {
            case GGML_OP_NONE:
            case GGML_OP_RESHAPE:
            case GGML_OP_VIEW:
            case GGML_OP_PERMUTE:
            case GGML_OP_TRANSPOSE:
            case GGML_OP_CONT:
            case GGML_OP_CPY:
            case GGML_OP_RMS_NORM:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SCALE:
            case GGML_OP_CONCAT:
            case GGML_OP_ROPE:
            case GGML_OP_TURBO_WHT:
            case GGML_OP_REPEAT:
            case GGML_OP_FILL:
            case GGML_OP_UNARY:
            case GGML_OP_DSV4_HC_PRE:
            case GGML_OP_DSV4_HC_UP:
                break;
            case GGML_OP_DSV4_HC_DOWN: {
                // hc-fused.cu: split-K partials [n_chunks][n_rows][T] and chunk sums of squares [n_chunks][T]
                const int64_t T        = node->src[0]->ne[2];
                const int64_t n_chunks = node->src[0]->ne[0]*node->src[0]->ne[1]/512;
                const int64_t n_rows   = node->src[2]->ne[1] + ggml_get_op_params_i32(node, 1);
                allocs.push_back(size_t(n_chunks*n_rows*T)*sizeof(float));
                allocs.push_back(size_t(n_chunks*T)*sizeof(float));
                break;
            }
            case GGML_OP_GET_ROWS:
                if (!ggml_cuda_borrowed_weight_type(node->src[0]->type) &&
                        node->src[0]->type != GGML_TYPE_Q4_K && node->src[0]->type != GGML_TYPE_Q6_K) {
                    return false;
                }
                break;
            case GGML_OP_SET_ROWS:
                if (ggml_cuda_set_rows_is_sj_kvarn_rot(node)) {
                    return false;
                }
                break;
            case GGML_OP_MUL_MAT: {
                if (ggml_cuda_op_mul_mat_use_fwht(node)) {
                    const int64_t n = node->ne[0];
                    if (n < 64 || n > 8192 || (n & (n - 1)) != 0) {
                        return false;
                    }
                    break;
                }
                const ggml_tensor * w = node->src[0];
                const ggml_tensor * x = node->src[1];
                if (!w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device) ||
                        !ggml_cuda_borrowed_weight_type(w->type) || (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) || node->type != GGML_TYPE_F32 ||
                        w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
                        x->ne[1] < 1 || x->ne[1] > 8192 || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(node)) {
                    return false;
                }
                const auto route = ggml_cuda_mul_mat_route(w, x, node, cc, warp_size);
                if (route == GGML_CUDA_MM_ROUTE_MMVQ) {
                    allocs.push_back(size_t(x->ne[1]) * GGML_PAD(x->ne[0], MATRIX_ROW_PADDING) * sizeof(block_q8_1) / QK8_1);
                } else if (route == GGML_CUDA_MM_ROUTE_MMQ_FEW) {
                    allocs.push_back(ggml_cuda_mmq_few_mode() == 4
                        ? ggml_cuda_mmq_few_exact_pool_bytes(w, x)
                        : ggml_cuda_mmq_few_pool_bytes(w, x));
                } else if (route == GGML_CUDA_MM_ROUTE_MMQ) {
                    const int exact_mode = ggml_cuda_mmq_exact_mode();
                    if (exact_mode != 0 && ggml_cuda_should_use_mmq_few_exact(w, x, node, cc)) {
                        if (exact_mode == 2) {
                            return false;
                        }
                        allocs.push_back(ggml_cuda_mmq_few_exact_pool_bytes(w, x));
                    } else {
                        const bool fallback = w->ne[1] % 128 != 0;
                        allocs.push_back(size_t(x->ne[1]) * GGML_PAD(x->ne[0], MATRIX_ROW_PADDING) * sizeof(block_q8_1_mmq) / QK8_1_MMQ +
                                ggml_cuda_mmq_get_J_max(w->type, fallback, cc, x->ne[1]) * sizeof(block_q8_1_mmq));
                    }
                } else if (route == GGML_CUDA_MM_ROUTE_OTHER || route == GGML_CUDA_MM_ROUTE_CUBLAS_FORCED) {
                    if (!ctx.cublas_handles[ctx.device][0] || !ctx.cublas_workspaces[ctx.device][0] ||
                            ctx.cublas_workspace_sizes[ctx.device] != GGML_CUDA_BORROWED_BLAS_BYTES) {
                        return false;
                    }
                    const ggml_type type = ggml_cuda_mul_mat_cublas_compute_type(ctx, w, x, node);
                    const size_t ts = ggml_type_size(type);
                    if (w->type != type) {
                        allocs.push_back(ggml_nelements(w) * ts);
                    }
                    if (x->type != type) {
                        allocs.push_back(ggml_nelements(x) * ts);
                    }
                    if (type != GGML_TYPE_F32) {
                        allocs.push_back(ggml_nelements(node) * ts);
                    }
                }
                break;
            }
            default:
                return false;
        }
        size_t peak = GGML_CUDA_BORROWED_BLAS_BYTES;
        for (size_t & bytes : allocs) {
            bytes = GGML_PAD(bytes, 128);
            peak += bytes;
            largest = std::max(largest, bytes);
        }
        total = std::max(total, peak);
        plan.push_back(std::move(allocs));
    }
    return true;
#endif
}

static bool ggml_backend_cuda_scratch_requirements(ggml_backend_t backend, const ggml_cgraph * graph, size_t * total, size_t * largest) {
    if (!backend || !graph || !total || !largest || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    std::vector<std::vector<size_t>> plan;
    return ggml_cuda_borrowed_plan(*ctx, graph, plan, *total, *largest);
}

static bool ggml_cuda_borrowed_plan_fits(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    auto * pool = dynamic_cast<ggml_cuda_pool_borrowed *>(ctx.pools[ctx.device][0].get());
    if (!pool || !pool->arena.empty()) {
        return false;
    }
    size_t total = 0, largest = 0;
    std::vector<std::vector<size_t>> plan;
    if (!ggml_cuda_borrowed_plan(ctx, graph, plan, total, largest)) {
        return false;
    }
    for (const auto & sizes : plan) {
        auto probe = pool->arena;
        for (size_t bytes : sizes) {
            size_t actual = 0;
            if (!probe.alloc(bytes, &actual)) {
                return false;
            }
        }
    }
    return true;
}

static bool ggml_backend_cuda_scratch_preflight(ggml_backend_t backend, const ggml_cgraph * graph) {
    return backend && graph && ggml_backend_is_cuda(backend) &&
        ggml_cuda_borrowed_plan_fits(*static_cast<ggml_backend_cuda_context *>(backend->context), graph);
}

// [POSTFIX] small host -> card scheduler input copies through a mapped pinned staging ring and a copy kernel on the
// backend stream (ggml-backend.cpp asks for this through the proc address "ggml_backend_cuda_upload_host_small").
// The plain path is a cudaMemcpyAsync on the per-thread stream followed by cudaStreamSynchronize. That DMA copy
// queues behind any large host -> card copy already in flight: the MoE cache swap issues ~100 MB right after every
// check, so the helper's first input after a check waited ~2 ms on the host. A kernel that reads the mapped staging
// memory does not wait for that copy queue, and the host does not wait at all (the copy is ordered on the stream).
// The copied bytes are the same. Staging slots are reused only after their copy kernel finished (one event per slot).
struct ggml_cuda_upload_ring {
    static constexpr size_t RING_BYTES = 8u << 20;
    std::mutex mu;
    char * host = nullptr;
    char * dev  = nullptr;
    size_t head = 0;
    bool   failed = false;
    struct pending { size_t beg, end; cudaEvent_t ev; };
    std::vector<pending>     inflight;  // oldest first
    std::vector<cudaEvent_t> spare;
    // GGML_SCHED_UPLOAD_BATCH=1: staged but not yet launched copies, one list per backend stream (see
    // ggml_backend_cuda_upload_flush)
    struct staged { const char * src; char * dst; size_t n; };
    struct batch  { std::vector<staged> items; size_t beg = 0, end = 0; };
    std::map<cudaStream_t, batch> batches;
};

static bool ggml_cuda_upload_batch_enabled() {
    // [T5-IDLE] H5: default ON (collapses ~38 k_cuda_upload_copy launches + events/round into 3 batched launches);
    // Kill switch: GGML_SCHED_UPLOAD_BATCH=0
    static const bool on = [] { const char * e = getenv("GGML_SCHED_UPLOAD_BATCH"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// one launch for up to UPLOAD_BATCH_MAX staged copies: block row y copies entry y (same bytes as k_cuda_upload_copy)
#define UPLOAD_BATCH_MAX 32
struct ggml_cuda_upload_batch_args {
    const char * src[UPLOAD_BATCH_MAX];
    char *       dst[UPLOAD_BATCH_MAX];
    uint32_t     n[UPLOAD_BATCH_MAX];
};

static __global__ void k_cuda_upload_copy(const char * __restrict__ src, char * __restrict__ dst, size_t n) {
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((((uintptr_t) dst) & 15) == 0) {  // src is 256-byte aligned
        const size_t n16 = n / 16;
        for (size_t i = i0; i < n16; i += stride) {
            ((uint4 *) dst)[i] = ((const uint4 *) src)[i];
        }
        for (size_t i = n16 * 16 + i0; i < n; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = i0; i < n; i += stride) {
            dst[i] = src[i];
        }
    }
}

static ggml_cuda_upload_ring & ggml_cuda_upload_ring_for(int device) {
    static ggml_cuda_upload_ring rings[GGML_CUDA_MAX_DEVICES];
    return rings[device];
}

static __global__ void k_cuda_upload_copy_batch(const ggml_cuda_upload_batch_args a) {
    const int    e = blockIdx.y;
    const char * src = a.src[e];
    char *       dst = a.dst[e];
    const size_t n = a.n[e];
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    const size_t i0 = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if ((((uintptr_t) dst) & 15) == 0) {
        const size_t n16 = n / 16;
        for (size_t i = i0; i < n16; i += stride) {
            ((uint4 *) dst)[i] = ((const uint4 *) src)[i];
        }
        for (size_t i = n16 * 16 + i0; i < n; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = i0; i < n; i += stride) {
            dst[i] = src[i];
        }
    }
}

// launch the staged copies of one stream as one kernel and one event; caller holds r.mu
static void ggml_cuda_upload_launch_batch(ggml_cuda_upload_ring & r, cudaStream_t stream) {
    auto it = r.batches.find(stream);
    if (it == r.batches.end() || it->second.items.empty()) {
        return;
    }
    auto & b = it->second;
    ggml_cuda_upload_batch_args args;
    size_t n_items = b.items.size(), max_n = 1;
    for (size_t i = 0; i < n_items; ++i) {
        args.src[i] = b.items[i].src;
        args.dst[i] = b.items[i].dst;
        args.n[i]   = (uint32_t) b.items[i].n;
        max_n = std::max(max_n, b.items[i].n);
    }
    const int threads = 256;
    const unsigned gx = (unsigned) std::min<size_t>(256, std::max<size_t>(1, (max_n + 16 * threads - 1) / (16 * threads)));
    k_cuda_upload_copy_batch<<<dim3(gx, (unsigned) n_items), threads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
    cudaEvent_t ev = nullptr;
    if (!r.spare.empty()) {
        ev = r.spare.back();
        r.spare.pop_back();
    } else {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(ev, stream));
    r.inflight.push_back({ b.beg, b.end, ev });
    b.items.clear();
}

// GGML_SCHED_UPLOAD_BATCH=1: the scheduler calls this once after it has staged all inputs of a split, right before the
// split's graph compute; every copy staged on this stream so far goes out as one kernel. Also called when the staging
// ring wraps and from the CUDA graph compute entry, so a staged copy is always launched before any kernel that could
// read its destination.
static void ggml_backend_cuda_upload_flush(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend) || !ggml_cuda_upload_batch_enabled()) {
        return;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    auto & r = ggml_cuda_upload_ring_for(ctx->device);
    std::lock_guard<std::mutex> lock(r.mu);
    if (!r.batches.empty()) {
        ggml_cuda_set_device(ctx->device);
        ggml_cuda_upload_launch_batch(r, ctx->stream());
    }
}

static bool ggml_backend_cuda_upload_host_small(ggml_backend_t backend, const void * src, ggml_tensor * dst, size_t size) {
    if (!backend || !ggml_backend_is_cuda(backend) || !src || !dst || !dst->data || size == 0 ||
            size > ggml_cuda_upload_ring::RING_BYTES / 8) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ctx->scratch_borrowed) {
        return false;
    }
    auto & r = ggml_cuda_upload_ring_for(ctx->device);
    std::lock_guard<std::mutex> lock(r.mu);
    if (r.failed) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    if (!r.host) {
        if (cudaHostAlloc((void **) &r.host, ggml_cuda_upload_ring::RING_BYTES, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void **) &r.dev, r.host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            r.failed = true;
            GGML_LOG_WARN("%s: no mapped staging ring; small uploads use the copy engine\n", __func__);
            return false;
        }
    }
    const size_t need = GGML_PAD(size, 256);
    const bool batch = ggml_cuda_upload_batch_enabled();
    if (r.head + need > ggml_cuda_upload_ring::RING_BYTES) {
        if (batch) {  // staged copies still read the end of the ring: launch them before it is reused
            for (auto & kv : r.batches) {
                ggml_cuda_upload_launch_batch(r, kv.first);
            }
        }
        r.head = 0;
    }
    const size_t beg = r.head, end = beg + need;
    // retire finished copies; wait only for one that still reads the bytes about to be overwritten
    size_t n_done = 0;
    for (; n_done < r.inflight.size(); ++n_done) {
        const auto & p = r.inflight[n_done];
        const bool overlap = p.beg < end && beg < p.end;
        if (overlap) {
            CUDA_CHECK(cudaEventSynchronize(p.ev));
        } else if (cudaEventQuery(p.ev) != cudaSuccess) {
            (void) cudaGetLastError();
            break;
        }
        r.spare.push_back(p.ev);
    }
    r.inflight.erase(r.inflight.begin(), r.inflight.begin() + n_done);
    for (const auto & p : r.inflight) {  // a still-running copy further back must not overlap either
        if (p.beg < end && beg < p.end) {
            CUDA_CHECK(cudaEventSynchronize(p.ev));
        }
    }
    memcpy(r.host + beg, src, size);
    cudaStream_t stream = ctx->stream();
    if (batch) {
        auto & b = r.batches[stream];
        if (b.items.empty()) {
            b.beg = beg;
        }
        b.end = end;
        b.items.push_back({ r.dev + beg, (char *) dst->data, size });
        r.head = end;
        if (b.items.size() >= UPLOAD_BATCH_MAX) {
            ggml_cuda_upload_launch_batch(r, stream);
        }
        return true;
    }
    cudaEvent_t ev = nullptr;
    if (!r.spare.empty()) {
        ev = r.spare.back();
        r.spare.pop_back();
    } else {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    }
    const int threads = 256;
    const int blocks  = (int) std::min<size_t>(256, std::max<size_t>(1, (size + 16 * threads - 1) / (16 * threads)));
    k_cuda_upload_copy<<<blocks, threads, 0, stream>>>(r.dev + beg, (char *) dst->data, size);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(ev, stream));
    r.inflight.push_back({ beg, end, ev });
    r.head = end;
    return true;
}

// [PPIMPL] LLAMA_KQ_MASK_DEVICE: the host only computes how many leading cells each query row sees (the used cells are
// contiguous and in position order); this fills the f16 mask on the card from those counts: 0 for the first count cells
// of the row, -INF for the rest. Same values as the host fill, without the host wait and the ~0.3 GB copy per ubatch.
// The counts go through a small mapped pinned ring; a slot is reused only after the fill that read it has finished.
static __global__ void k_cuda_fill_prefix_mask(half * __restrict__ dst, const int32_t * __restrict__ n_visible,
                                               int64_t n_kv, int64_t n_rows) {
    const int64_t row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }
    const int64_t c  = n_visible[row];
    const int64_t nv = c < 0 ? 0 : c > n_kv ? n_kv : c;
    half * r = dst + row*n_kv;
    const __half_raw keep = { 0x0000 }, drop = { 0xFC00 };
    for (int64_t j = threadIdx.x; j < n_kv; j += blockDim.x) {
        r[j] = j < nv ? half(keep) : half(drop);
    }
}

static bool ggml_backend_cuda_fill_prefix_mask(ggml_backend_t backend, ggml_tensor * dst, const int32_t * n_visible,
                                               int64_t n_rows, int64_t n_kv) {
    constexpr int    N_SLOTS    = 4;
    constexpr size_t SLOT_BYTES = 256u << 10;
    if (!backend || !ggml_backend_is_cuda(backend) || !dst || !dst->data || dst->type != GGML_TYPE_F16 ||
            !ggml_is_contiguous(dst) || dst->ne[0] != n_kv || n_rows <= 0 ||
            n_rows != dst->ne[1]*dst->ne[2]*dst->ne[3] || (size_t) n_rows*sizeof(int32_t) > SLOT_BYTES) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ctx->scratch_borrowed) {
        return false;
    }
    struct ring {
        std::mutex  mu;
        bool        failed = false;
        char      * host = nullptr;
        char      * dev  = nullptr;
        cudaEvent_t ev[N_SLOTS] = {};
        int         next = 0;
    };
    static ring rings[GGML_CUDA_MAX_DEVICES];
    auto & r = rings[ctx->device];
    std::lock_guard<std::mutex> lock(r.mu);
    if (r.failed) {
        return false;
    }
    ggml_cuda_set_device(ctx->device);
    if (!r.host) {
        if (cudaHostAlloc((void **) &r.host, N_SLOTS*SLOT_BYTES, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer((void **) &r.dev, r.host, 0) != cudaSuccess) {
            (void) cudaGetLastError();
            r.failed = true;
            GGML_LOG_WARN("%s: no mapped count ring; the mask is filled on the host\n", __func__);
            return false;
        }
        for (auto & e : r.ev) {
            CUDA_CHECK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        }
    }
    const int slot = r.next;
    r.next = (r.next + 1) % N_SLOTS;
    CUDA_CHECK(cudaEventSynchronize(r.ev[slot]));  // the fill that read this slot N_SLOTS uploads ago
    memcpy(r.host + slot*SLOT_BYTES, n_visible, (size_t) n_rows*sizeof(int32_t));
    cudaStream_t stream = ctx->stream();
    k_cuda_fill_prefix_mask<<<(unsigned) n_rows, 256, 0, stream>>>((half *) dst->data,
            (const int32_t *) (r.dev + slot*SLOT_BYTES), n_kv, n_rows);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(r.ev[slot], stream));
    return true;
}

// [RTPORT] LLAMA_MTP_PIPELINE: a guess step can be queued on the stream before its input token is known, so
// all guess steps can be launched back to back while the host only polls mapped memory. This kernel is queued in front of
// the step's graph: one thread polls a host-mapped sequence word until the host has published the step's token
// embedding row, then the block copies that row into the graph's input tensor. Everything behind it on the stream
// waits for it, so the host can queue the next step while the card still runs the current one. If the word never
// arrives (a host-side stream sync behind this kernel would otherwise hang), the kernel gives up after timeout_ns,
// writes zeros and stores the sequence number in *status; the caller then discards that step.
static __device__ __forceinline__ uint64_t ggml_cuda_globaltimer_ns() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __global__ void k_cuda_mtp_row_wait(const volatile uint32_t * flag, uint32_t want, const volatile float * src,
        float * __restrict__ dst, int n, volatile uint32_t * status, uint64_t timeout_ns) {
    __shared__ int ok;
    if (threadIdx.x == 0) {
        const uint64_t t0 = ggml_cuda_globaltimer_ns();
        int good = 1;
        while ((int32_t) (*flag - want) < 0) {
            if (ggml_cuda_globaltimer_ns() - t0 > timeout_ns) {
                good = 0;
                break;
            }
            __nanosleep(256);
        }
        __threadfence_system();
        if (!good) {
            *status = want;
        }
        ok = good;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        dst[i] = ok ? src[i] : 0.0f;
    }
}

// flag/src/status are host pointers of pinned memory (mapped under unified addressing); dst is an F32 device tensor
static bool ggml_backend_cuda_mtp_row_wait(ggml_backend_t backend, ggml_tensor * dst, const uint32_t * flag,
        uint32_t want, const float * src, uint32_t * status, uint64_t timeout_ns) {
    if (!backend || !ggml_backend_is_cuda(backend) || !dst || !dst->data || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || !flag || !src || !status) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    void * d_flag = nullptr, * d_src = nullptr, * d_status = nullptr;
    if (cudaHostGetDevicePointer(&d_flag, (void *) flag, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_src, (void *) src, 0) != cudaSuccess ||
            cudaHostGetDevicePointer(&d_status, (void *) status, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int n = (int) ggml_nelements(dst);
    k_cuda_mtp_row_wait<<<1, 256, 0, ctx->stream()>>>((const volatile uint32_t *) d_flag, want,
            (const volatile float *) d_src, (float *) dst->data, n, (volatile uint32_t *) d_status, timeout_ns);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

static bool ggml_backend_cuda_set_scratch_buffers(ggml_backend_t backend, ggml_backend_buffer_t * buffers, int n_buffers) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA) || CUBLAS_VER_MAJOR < 11 || (CUBLAS_VER_MAJOR == 11 && CUBLAS_VER_MINOR < 2)
    GGML_UNUSED_VARS(backend, buffers, n_buffers);
    return false;
#else
    if (!backend || !ggml_backend_is_cuda(backend) || !buffers || n_buffers < 1 || n_buffers > 16) {
        return false;
    }
    auto * ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    const int dev = ctx->device;
    const int cc = ggml_cuda_info().devices[dev].cc;
    if (cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_ADA_LOVELACE ||
            ctx->scratch_borrowed || ctx->curr_stream_no != 0 || ctx->pools[dev][0] ||
            (ctx->cublas_handles[dev][0] && (!ctx->cublas_workspaces[dev][0] ||
                ctx->cublas_workspace_sizes[dev] != GGML_CUDA_BORROWED_BLAS_BYTES)) || !buffers[0] ||
            ggml_backend_buffer_get_size(buffers[0]) <= GGML_CUDA_BORROWED_BLAS_BYTES) {
        return false;
    }
    std::vector<ggml_borrowed_arena::span> spans;
    for (int i = 0; i < n_buffers; ++i) {
        if (!buffers[i] || ggml_backend_buffer_get_type(buffers[i]) != ggml_backend_cuda_buffer_type(dev)) {
            return false;
        }
        auto * base = static_cast<char *>(ggml_backend_buffer_get_base(buffers[i]));
        const size_t size = ggml_backend_buffer_get_size(buffers[i]);
        if (!base || uintptr_t(base) % 128 != 0) {
            return false;
        }
        for (int j = 0; j < i; ++j) {
            const uintptr_t other = uintptr_t(ggml_backend_buffer_get_base(buffers[j]));
            const size_t other_size = ggml_backend_buffer_get_size(buffers[j]);
            if ((uintptr_t(base) >= other && uintptr_t(base) - other < other_size) || (other >= uintptr_t(base) && other - uintptr_t(base) < size)) {
                return false;
            }
        }
        const size_t prefix = i == 0 ? GGML_CUDA_BORROWED_BLAS_BYTES : 0;
        spans.push_back({base + prefix, size - prefix});
    }
    ctx->stream_context().reset();
    ctx->pools[dev][0] = std::make_unique<ggml_cuda_pool_borrowed>(std::move(spans));
    ctx->borrowed_blas_workspace = ggml_backend_buffer_get_base(buffers[0]);
    if (ctx->cublas_handles[dev][0]) {
        CUBLAS_CHECK(cublasSetWorkspace(ctx->cublas_handles[dev][0], ctx->borrowed_blas_workspace, GGML_CUDA_BORROWED_BLAS_BYTES));
    }
    ctx->scratch_borrowed = true;
    return true;
#endif
}

static bool ggml_cuda_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE ||
           (t->op == GGML_OP_NONE && (t->src[0] == nullptr || !ggml_cuda_q8p_enabled()));   // [INKDENSE Q8P] a NONE node with sources is a hidden MUL_MAT
}

#ifdef USE_CUDA_GRAPH
// [ROUNDFIX] GGML_CUDA_COMPAT_FAST=1: the same answer as ggml_cuda_graph_check_compability below, cheaper per node.
// The plain walk asks the runtime for the current device for every node (cudaGetDevice, twice per node) and looks up a
// KV streaming runtime for every node and source, which costs ~0.4 ms per call on a 5,000-node verify graph. Here:
//  - the device and its compute capability are read once (nothing in the walk changes the device);
//  - the MoE device-table check runs only for MUL_MAT_ID nodes (it returns false for every other op);
//  - the KV streaming lookups are skipped while no streaming runtime exists (no tensor can then reference one, see
//    the comment in ggml_cuda_graph_update_required), exactly as before otherwise.
static bool ggml_cuda_graph_check_compability_plain(ggml_cgraph * cgraph);
static bool ggml_cuda_graph_check_compability_fast(ggml_cgraph * cgraph) {
    const int  device = ggml_cuda_get_device();
    const int  cc     = ggml_cuda_info().devices[device].cc;
    const bool device_cache_capture = ggml_cuda_moe_cache_device_capture_generation(device) != 0;
    const bool kv_stream = g_kv_stream_runtime_count.load(std::memory_order_acquire) != 0;
    if (kv_stream) {
        return ggml_cuda_graph_check_compability_plain(cgraph);
    }
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const bool device_cache = ggml_cuda_moe_cache_device_supports(node, device);
            if (device_cache && !device_cache_capture) {
                return false;
            }
            if (ggml_cuda_is_view_or_noop(node)) {
                continue;
            }
            if (!device_cache && ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                return false;
            }
            continue;
        }
        if (node->op == GGML_OP_FLASH_ATTN_EXT && !ggml_cuda_is_view_or_noop(node) &&
                ggml_cuda_flash_attn_ext_bounded_prefill_applies(device, node)) {
            return false;
        }
        if (node->op == GGML_OP_LSA_PREFETCH) {
            if (!ggml_cuda_lsa_j3_graphs()) {
                return false; // same rule as the plain check
            }
            ggml_cuda_lsa_prefetch_reserve(node); // all J3 host setup before capture
        }
    }
    return true;
}

static bool ggml_cuda_graph_debug_enabled() {
    static const bool enabled = ggml_cuda_env_flag("GGML_CUDA_GRAPH_DEBUG");
    return enabled;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {
    // 2 = run both and count calls where they disagree (logged every 4,096 calls and on every disagreement)
    static const int fast = [] { const char * e = getenv("GGML_CUDA_COMPAT_FAST"); return e ? atoi(e) : 1; }();
    if (fast == 2) {
        static std::atomic<uint64_t> n_calls{0};
        static std::atomic<uint64_t> n_diff{0};
        const bool a = ggml_cuda_graph_check_compability_plain(cgraph);
        const bool b = ggml_cuda_graph_check_compability_fast(cgraph);
        const uint64_t n = ++n_calls;
        if (a != b) {
            ++n_diff;
            GGML_LOG_WARN("%s: GGML_CUDA_COMPAT_FAST check: plain %d fast %d (n_nodes %d)\n", __func__, a, b, cgraph->n_nodes);
        }
        if (a != b || n % 4096 == 0) {
            GGML_LOG_INFO("%s: GGML_CUDA_COMPAT_FAST check: %llu calls, %llu differ\n", __func__,
                          (unsigned long long) n, (unsigned long long) n_diff.load());
        }
        return a;
    }
    return fast ? ggml_cuda_graph_check_compability_fast(cgraph) : ggml_cuda_graph_check_compability_plain(cgraph);
}

static bool ggml_cuda_graph_check_compability_plain(ggml_cgraph * cgraph) {

    bool use_cuda_graph = true;
    const bool device_cache_capture = ggml_cuda_moe_cache_device_capture_generation(ggml_cuda_get_device()) != 0;
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        const bool device_cache = ggml_cuda_moe_cache_device_supports(node, ggml_cuda_get_device());
        if (device_cache && !device_cache_capture) {
            return false;
        }

        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }

        auto * node_runtime = ggml_cuda_kv_stream_runtime_from_tensor(node);
        bool mirrorable_set_rows = false;
        if (node_runtime != nullptr) {
            mirrorable_set_rows = node->op == GGML_OP_SET_ROWS &&
                node_runtime->dirty_rows.size() == 1 && node_runtime->dirty_rows[0] >= 0 &&
                node->src[0] != nullptr && node->src[0]->type == GGML_TYPE_F32 &&
                node->src[1] != nullptr && node->src[1]->type == GGML_TYPE_I64 &&
                ggml_backend_cuda_kv_stream_get_type_capabilities(
                    node->type).online_write;
            void * mirror_data = nullptr;
            mirrorable_set_rows = mirrorable_set_rows &&
                ggml_cuda_kv_stream_resident_cache_get_mirror(
                    node_runtime->resident_cache, node, &mirror_data);
            if (!mirrorable_set_rows) {
                use_cuda_graph = false;
            }
        }

        for (int j = 0; use_cuda_graph && j < GGML_MAX_SRC; ++j) {
            auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node->src[j]);
            if (runtime == nullptr) {
                continue;
            }
            const bool resident_attention = mirrorable_set_rows ||
                (node->op == GGML_OP_FLASH_ATTN_EXT &&
                node->src[0]->ne[1] == 1 && ggml_cuda_kv_stream_fattn_fits(node) &&
                ggml_cuda_kv_stream_resident_cache_all_layers_fit(
                    runtime->resident_cache,
                    uint32_t((node->src[1]->ne[1] + 255)/256)));
            if (!resident_attention) {
                use_cuda_graph = false;
            }
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const bool is_tq_w = (node->src[0]->type == GGML_TYPE_TQ4_1S || node->src[0]->type == GGML_TYPE_TQ3_1S);
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            if (!device_cache && ggml_cuda_mul_mat_id_needs_sync(node, cc)) {
                // the mul_mat_id fallback path synchronizes the stream, so we cannot use CUDA graphs
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
                if (ggml_cuda_graph_debug_enabled()) {
                    GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
                }
            }
        }

        // [#22/#29] bounded f16 prefill runs a group loop with pool/reserved scratch and asserts it is not captured:
        // a graph holding such a node always runs eagerly. With GGML_CUDA_PREFILL_KV_MIB=0/off the check returns at once.
        if (node->op == GGML_OP_FLASH_ATTN_EXT && ggml_cuda_flash_attn_ext_bounded_prefill_applies(ggml_cuda_get_device(), node)) {
            use_cuda_graph = false;
        }

        // LLAMA_LSA_J3: the prefetch forks a side stream and decides on the host per call (scratch growth, pending joins).
        // GGML_CUDA_LSA_J3_GRAPHS=1 moves that setup here, before capture, and keeps the graph.
        if (node->op == GGML_OP_LSA_PREFETCH) {
            if (ggml_cuda_lsa_j3_graphs()) {
                ggml_cuda_lsa_prefetch_reserve(node);
            } else {
                use_cuda_graph = false;
            }
        }

        if (!use_cuda_graph) {
            break;
        }
    }

    return use_cuda_graph;
}

// rows of the first matmul against a weight buffer (= tokens in the batch), -1 if there is none (allowed). Weights the
// scheduler copied into a compute buffer are skipped (usage COMPUTE). MUL_MAT_ID src1 is [n_embd, n_used, n_tokens].
static int64_t ggml_cuda_graph_batch_rows(const ggml_cgraph * cgraph) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * n = cgraph->nodes[i];
        if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) && n->src[0] != nullptr && n->src[1] != nullptr &&
                n->src[0]->buffer != nullptr &&
                ggml_backend_buffer_get_usage(n->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return n->op == GGML_OP_MUL_MAT_ID ? n->src[1]->ne[2] : n->src[1]->ne[1] * n->src[1]->ne[2] * n->src[1]->ne[3];
        }
    }
    return -1;
}

// GGML_CUDA_GRAPH_MAX_ROWS=N (default 0 = off): no CUDA graph, and no cache entry, for a batch of more than N rows (prefill)
static bool ggml_cuda_graph_rows_reject(const ggml_cgraph * cgraph) {
    static const int64_t max_rows = [] {
        const char * s = getenv("GGML_CUDA_GRAPH_MAX_ROWS");
        return (int64_t) (s ? atoll(s) : 0);
    }();
    if (ggml_cuda_moe_distinct_stats_on()) {
        return true;   // GGML_CUDA_MOE_DISTINCT_STATS: its id readback synchronizes, so nothing is captured
    }
    return max_rows > 0 && ggml_cuda_graph_batch_rows(cgraph) > max_rows;
}

// GGML_CUDA_GRAPH_SUPERSEDE=1 (opt-in, default off): see ggml_backend_cuda_context::supersede_cuda_graphs.
// GGML_CUDA_GRAPH_SUPERSEDE_MS=N (default 500, 0..600000): idle time before an older same-row-shape graph may go.
static bool ggml_cuda_graph_supersede_on() {
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GRAPH_SUPERSEDE");
        return s != nullptr && s[0] == '1' && s[1] == '\0';
    }();
    return on;
}
static int64_t ggml_cuda_graph_supersede_idle_us() {
    static const int64_t us = [] {
        const char * s = getenv("GGML_CUDA_GRAPH_SUPERSEDE_MS");
        const long long ms = s && s[0] ? atoll(s) : 500;
        return (int64_t) (ms >= 0 && ms <= 600000 ? ms : 500) * 1000;
    }();
    return us;
}
// first/last node op + shape, without the node pointer and the node count of ggml_cuda_graph_get_key; never 0
static uint64_t ggml_cuda_graph_row_sig(const ggml_cgraph * cgraph) {
    uint64_t sig = 0xcbf29ce484222325ull;
    auto mix = [&sig](uint64_t v) {
        sig = (sig ^ v) * 0x100000001b3ull;
    };
    const ggml_tensor * f = cgraph->nodes[0];
    const ggml_tensor * l = cgraph->nodes[cgraph->n_nodes - 1];
    mix((uint64_t) f->op);
    mix((uint64_t) l->op);
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        mix((uint64_t) f->ne[d]);
        mix((uint64_t) l->ne[d]);
    }
    return sig ? sig : 1;
}

// a captured graph hard-codes its shapes, so with one key per split an alternating shape
// (a speculative verify batch) resets warmup forever. O(1) on purpose: walking nodes undoes the
// point of a cuda graph. A shape this fails to separate re-captures as before, so it cannot regress.
static uint64_t ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    // GGML_CUDA_GRAPH_NO_SHAPE_KEY=1 goes back to one key per split (see QWEN_AMPERE.md)
    static const bool shape_keys = getenv("GGML_CUDA_GRAPH_NO_SHAPE_KEY") == nullptr;

    // unlike the previous key this dereferences nodes[0], so an empty graph is not safe here
    if (cgraph->n_nodes <= 0) {
        return 0;
    }

    uint64_t key = (uint64_t) (uintptr_t) cgraph->nodes[0];

    auto mix = [&key](uint64_t v) {
        key = (key ^ v) * 0x100000001b3ull;
    };

    if (!shape_keys) {
        return key;
    }

    mix(cgraph->n_nodes);

    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        mix(cgraph->nodes[0]->ne[d]);
        mix(cgraph->nodes[cgraph->n_nodes - 1]->ne[d]);
    }

    return key;
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const uint64_t graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    // This must precede the graph-uid shortcut: tensor pointers and uid may
    // survive cache release, reprepare, or a switch to another active session.
    const uint64_t moe_cache_generation = ggml_cuda_moe_cache_device_capture_generation(cuda_ctx->device);
    const bool moe_cache_changed = graph->moe_cache_generation != moe_cache_generation;
    if (moe_cache_changed) {
        graph->moe_cache_generation = moe_cache_generation;
        res = true;
    }
    // [INKDENSE Q8P] a weight changed layout (pack / unpack in place): every graph re-captures, including one reused by uid
    bool q8p_changed = false;
    if (ggml_cuda_q8p_enabled()) {   // port: no map/mutex work with the flag off
        static std::unordered_map<const void *, uint64_t> q8p_seen;
        static std::mutex q8p_seen_mutex;
        std::lock_guard<std::mutex> q8p_lock(q8p_seen_mutex);
        const uint64_t gen = ggml_cuda_q8p_generation();
        auto it = q8p_seen.find(graph);
        if (it == q8p_seen.end()) {
            q8p_seen.emplace(graph, gen);
        } else if (it->second != gen) {
            it->second = gen;
            q8p_changed = true;
            res = true;
        }
    }
    // J3 scratch moved (generation bump): every graph holding the old pointers re-captures, including one reused by uid
    bool lsa_j3_changed = false;
    if (ggml_cuda_lsa_j3_graphs()) {
        const uint64_t lsa_j3_generation = ggml_cuda_lsa_j3_generation();
        if (graph->lsa_j3_generation != lsa_j3_generation) {
            static std::atomic<int64_t> n_recapture{0};
            GGML_LOG_WARN("%s: LSA J3 scratch generation %llu -> %llu: graph re-capture %lld (uid %zu)\n", __func__,
                    (unsigned long long) graph->lsa_j3_generation, (unsigned long long) lsa_j3_generation,
                    (long long) ++n_recapture, (size_t) cgraph->uid);
            graph->lsa_j3_generation = lsa_j3_generation;
            lsa_j3_changed = true;
            res = true;
        }
    }

    // A live tensor can only reference a KV streaming runtime by holding a
    // reference to its buffer, which in turn holds a reference to the
    // runtime (see ggml_backend_cuda_kv_stream_buffer_free) - so no live
    // tensor anywhere can reference a runtime once the global live count
    // drops to zero. Skip this O(n_nodes * GGML_MAX_SRC) scan entirely for
    // the common case where no caller has ever enabled streaming, rather
    // than paying it on every graph compute (including every decode step)
    // regardless of whether streaming is in use at all.
    uint64_t kv_stream_generation = 0;
    uint64_t previous_kv_stream_generation = 0;
    if (g_kv_stream_runtime_count.load(std::memory_order_acquire) != 0) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(cgraph->nodes[i])) {
                kv_stream_generation = std::max(kv_stream_generation, runtime->generation);
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(cgraph->nodes[i]->src[j])) {
                    kv_stream_generation = std::max(kv_stream_generation, runtime->generation);
                }
            }
        }
        for (const auto & prop : graph->node_props) {
            previous_kv_stream_generation = std::max(
                previous_kv_stream_generation, prop.kv_stream_generation);
        }
    }

    if (!moe_cache_changed && !lsa_j3_changed && !q8p_changed && cgraph->uid != 0 &&
        cgraph->uid == graph->uid &&
        kv_stream_generation == previous_kv_stream_generation) {
        GGML_LOG_DEBUG("CUDA Graph id %zu reused\n", cgraph->uid);
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    const bool has_kv_stream = g_kv_stream_runtime_count.load(std::memory_order_acquire) != 0;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        auto & dst_prop = graph->node_props[i];

        if (!res && !has_kv_stream) {
            // [T5-IDLE] H6: in-place comparison avoids 1.1 KB stack memset+memcpy per node (~5 MB/round on verify)
            bool same = dst_prop.kv_stream_generation == 0 &&
                        memcmp(&dst_prop.node, node, sizeof(ggml_tensor)) == 0;
            if (same) {
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    const ggml_tensor * s = node->src[j];
                    if (s) {
                        if (dst_prop.node_src_data_ptrs[j] != s->data ||
                            memcmp(dst_prop.node_src_ne[j], s->ne, sizeof(dst_prop.node_src_ne[j])) != 0 ||
                            memcmp(dst_prop.node_src_nb[j], s->nb, sizeof(dst_prop.node_src_nb[j])) != 0) {
                            same = false;
                            break;
                        }
                    } else if (dst_prop.node_src_data_ptrs[j] != nullptr) {
                        same = false;
                        break;
                    }
                }
            }
            if (same) {
                continue;
            }
            res = true;
        }

        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, node, sizeof(ggml_tensor));

        if (has_kv_stream) {
            if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node)) {
                prop.kv_stream_generation = runtime->generation;
            }
        }

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (node->src[j]) {
                if (has_kv_stream) {
                    if (auto * runtime = ggml_cuda_kv_stream_runtime_from_tensor(node->src[j])) {
                        prop.kv_stream_generation = std::max(
                            prop.kv_stream_generation, runtime->generation);
                    }
                }
                prop.node_src_data_ptrs[j] = node->src[j]->data;
                memcpy(prop.node_src_ne[j], node->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], node->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&dst_prop, &prop, sizeof(prop)) != 0) {
            dst_prop = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_instantiate_exec(cudaGraphExec_t * instance, cudaGraph_t cuda_graph) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && CUDART_VERSION >= 11070
    // fork MOEGAP: GGML_CUDA_GRAPH_NODE_PRIORITY=1 (default off) keeps the priority each kernel was captured
    // with. Without it a replayed graph runs every node at one priority, so the hit-first expert copies (captured
    // on the high-priority side stream) queue behind all blocks of the hit matrix-vector product they should hide
    // under. Scheduling only: the same kernels on the same data.
    static const bool node_prio = [] {
        const char * v = std::getenv("GGML_CUDA_GRAPH_NODE_PRIORITY");
        return v && std::strcmp(v, "1") == 0;
    }();
    if (node_prio || ggml_cuda_moe_table_prefetch_enabled()) {
        CUDA_CHECK(cudaGraphInstantiateWithFlags(instance, cuda_graph, cudaGraphInstantiateFlagUseNodePriority));
        return;
    }
#else
    if (ggml_cuda_moe_table_prefetch_enabled()) {
        GGML_ABORT("GGML_MOE_TABLE_PREFETCH requires CUDA >= 11.7 for captured node priorities");
    }
#endif
    CUDA_CHECK(cudaGraphInstantiate(instance, cuda_graph, NULL, NULL, 0));
}

static void ggml_cuda_graph_instantiate_impl(ggml_cuda_graph * graph) {
    ggml_cuda_graph_instantiate_exec(&graph->instance, graph->graph);
}

// [HOSTGAP08] GGML_CUDA_GRAPH_LOG=1 also logs the device memory each instantiate takes (cudaMemGetInfo before/after,
// so other allocations at the same moment would show too): the small-card fit needs the graph cost per card class.
static void ggml_cuda_graph_instantiate(ggml_cuda_graph * graph) {
    if (!ggml_cuda_graph_log_on()) {
        ggml_cuda_graph_instantiate_impl(graph);
        return;
    }
    static std::atomic<int64_t> n_inst{0};
    static std::atomic<int64_t> total_kib{0};
    size_t free0 = 0, free1 = 0, total = 0;
    CUDA_CHECK(cudaMemGetInfo(&free0, &total));
    ggml_cuda_graph_instantiate_impl(graph);
    CUDA_CHECK(cudaMemGetInfo(&free1, &total));
    size_t n_nodes = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph->graph, nullptr, &n_nodes));
    const int64_t kib = ((int64_t) free0 - (int64_t) free1) / 1024;
    const int64_t n   = ++n_inst;
    const int64_t sum = total_kib += kib;
    GGML_LOG_INFO("cuda_graph: instantiate %lld: %zu nodes, device memory %+lld KiB (sum over instantiates %lld KiB), free %zu MiB\n",
        (long long) n, n_nodes, (long long) kib, (long long) sum, free1 >> 20);
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, uint64_t graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    GGML_ASSERT(!graph->share); // [GRAPHSHARE] shared executables are updated by ggml_cuda_graph_share_load only

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
        if (ggml_cuda_graph_debug_enabled()) {
            GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
        }

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        ggml_cuda_graph_instantiate(graph);
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}

// [GLCHUNK] GGML_CUDA_GRAPH_CHUNK=N (default 0 = off): capture a graph as a series of executables of about N ggml nodes each,
// launching each one as soon as its capture ends, and on replay launching them in order on the same stream. A graph launch
// call costs host time per node (~0.8 us) and the GPU starts its first kernel only when the call returns, so a 5,000-node
// multi-user decode graph leaves the GPU idle ~4 ms per step. With chunks the GPU starts after the first chunk and the rest
// is enqueued while it runs. The kernels, their order and their stream are unchanged. GGML_CUDA_GRAPH_CHUNK_FIRST (default
// N/4, at least 16) sizes the first chunk. Cuts are made only in a graph whose last whole capture was one chain of nodes (no
// side-stream fork anywhere in it), only on the main stream, and never inside a concurrent or shared-expert side region.
static int ggml_cuda_graph_chunk_nodes() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return 0;
#else
    static const int n = [] { const char * e = getenv("GGML_CUDA_GRAPH_CHUNK"); return e ? std::max(0, atoi(e)) : 0; }();
    return n;
#endif
}

static int ggml_cuda_graph_chunk_first() {
    static const int n = [] {
        const char * e = getenv("GGML_CUDA_GRAPH_CHUNK_FIRST");
        return std::max(16, e ? atoi(e) : ggml_cuda_graph_chunk_nodes() / 4);
    }();
    return n;
}

// true when every node has at most one dependency and one dependent and the edges connect all nodes (a single chain)
static bool ggml_cuda_graph_is_chain(cudaGraph_t cuda_graph) {
    size_t n_nodes = 0, n_edges = 0;
    if (cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaGraphGetEdges(cuda_graph, nullptr, nullptr, nullptr, &n_edges);
#else
    cudaError_t err = cudaGraphGetEdges(cuda_graph, nullptr, nullptr, &n_edges);
#endif
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (n_nodes <= 1) {
        return n_edges == 0;
    }
    if (n_edges != n_nodes - 1) {
        return false;
    }
    std::vector<cudaGraphNode_t> from(n_edges), to(n_edges);
#if CUDART_VERSION >= 13000
    err = cudaGraphGetEdges(cuda_graph, from.data(), to.data(), nullptr, &n_edges);
#else
    err = cudaGraphGetEdges(cuda_graph, from.data(), to.data(), &n_edges);
#endif
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    std::unordered_map<cudaGraphNode_t, uint8_t> n_out, n_in;
    n_out.reserve(n_edges);
    n_in.reserve(n_edges);
    for (size_t i = 0; i < n_edges; ++i) {
        if (++n_out[from[i]] > 1 || ++n_in[to[i]] > 1) {
            return false;
        }
    }
    return true;
}

// A cut is safe when the capture so far is one chain of nodes whose last node is the capturing stream's only dependency:
// no side stream holds work that is not joined back yet (ending the capture then would fail). 1 = safe, 0 = nothing captured
// yet (try a later node), -1 = not a chain (stop cutting this graph).
static int ggml_cuda_graph_capture_cut_ok(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaGraph_t cuda_graph = nullptr;
    const cudaGraphNode_t * deps = nullptr;
    size_t n_deps = 0;
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaStreamGetCaptureInfo(stream, &st, nullptr, &cuda_graph, &deps, nullptr, &n_deps);
#else
    cudaError_t err = cudaStreamGetCaptureInfo(stream, &st, nullptr, &cuda_graph, &deps, &n_deps);
#endif
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    if (st != cudaStreamCaptureStatusActive || cuda_graph == nullptr) {
        return -1;
    }
    if (n_deps == 0) {
        return 0;
    }
    if (n_deps != 1 || !ggml_cuda_graph_is_chain(cuda_graph)) {
        return -1;
    }
    size_t n_out = 0;
#if CUDART_VERSION >= 13000
    err = cudaGraphNodeGetDependentNodes(deps[0], nullptr, nullptr, &n_out);
#else
    err = cudaGraphNodeGetDependentNodes(deps[0], nullptr, &n_out);
#endif
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return -1;
    }
    return n_out == 0 ? 1 : -1;
}

// end the capture of chunk idx, create or update its executable and launch it; chunk 0 lives in graph->graph / instance
// [GRAPHSHARE] GGML_CUDA_GRAPH_SHARE=1 (default off): cached graphs of one topology class (graph-share.h: node kinds,
// kernel functions and edges) share one executable instead of one each, so the device memory of the executables grows
// with the classes, not with the shapes. Before a launch the shared executable is updated in place to the launching
// graph's own captured parameters (cudaGraphExecUpdate), so each launch runs the nodes that graph captured: outputs are
// the same as with private executables. An update that fails falls back to a private executable for that graph. Off with
// GGML_CUDA_GRAPH_CHUNK (chunked captures keep private executables). GGML_CUDA_GRAPH_LOG=1 logs binds and fallbacks.
static bool ggml_cuda_graph_share_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = [] {
        const char * s = getenv("GGML_CUDA_GRAPH_SHARE");
        const bool v = s != nullptr && atoi(s) > 0;
        if (v && ggml_cuda_graph_chunk_nodes() > 0) {
            GGML_LOG_WARN("%s: GGML_CUDA_GRAPH_SHARE is off with GGML_CUDA_GRAPH_CHUNK\n", __func__);
            return false;
        }
        if (v) {
            GGML_LOG_INFO("%s: [GRAPHSHARE] graphs of one topology class share one executable\n", __func__);
        }
        return v;
    }();
    return on;
#endif
}

// 0 when the graph cannot be read (the graph then keeps a private executable)
static uint64_t ggml_cuda_graph_topology_class(cudaGraph_t cuda_graph) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(cuda_graph);
    return 0;  // never reached: ggml_cuda_graph_share_enabled() is false there
#else
    size_t n_nodes = 0, n_edges = 0;
    if (cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    if (n_nodes > 0 && cudaGraphGetNodes(cuda_graph, nodes.data(), &n_nodes) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    std::unordered_map<cudaGraphNode_t, uint32_t> index;
    index.reserve(n_nodes);
    std::vector<ggml_graph_share_node> kinds(n_nodes);
    for (size_t i = 0; i < n_nodes; ++i) {
        index[nodes[i]] = (uint32_t) i;
        cudaGraphNodeType type;
        if (cudaGraphNodeGetType(nodes[i], &type) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        kinds[i].kind = (int) type;
        if (type == cudaGraphNodeTypeKernel) {
            cudaKernelNodeParams p = {};
            if (cudaGraphKernelNodeGetParams(nodes[i], &p) != cudaSuccess) {
                // e.g. a library kernel without a runtime handle: the class is coarser there, and a graph it wrongly
                // joins fails its update and falls back to a private executable
                (void) cudaGetLastError();
                p.func = nullptr;
            }
            kinds[i].func = (uint64_t) (uintptr_t) p.func;
        }
    }
#if CUDART_VERSION >= 13000
    cudaError_t err = cudaGraphGetEdges(cuda_graph, nullptr, nullptr, nullptr, &n_edges);
#else
    cudaError_t err = cudaGraphGetEdges(cuda_graph, nullptr, nullptr, &n_edges);
#endif
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    std::vector<cudaGraphNode_t> from(n_edges), to(n_edges);
    if (n_edges > 0) {
#if CUDART_VERSION >= 13000
        err = cudaGraphGetEdges(cuda_graph, from.data(), to.data(), nullptr, &n_edges);
#else
        err = cudaGraphGetEdges(cuda_graph, from.data(), to.data(), &n_edges);
#endif
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
    }
    std::vector<uint64_t> edges(n_edges);
    for (size_t i = 0; i < n_edges; ++i) {
        edges[i] = ((uint64_t) index[from[i]] << 32) | index[to[i]];
    }
    const uint64_t cls = ggml_graph_share_class(kinds, std::move(edges));
    return cls == 0 ? 1 : cls;
#endif
}

struct ggml_cuda_graph_share_stats {
    std::atomic<int64_t> execs{0}, attach{0}, loads{0}, fallback{0}, recreated{0};
};
static ggml_cuda_graph_share_stats g_graph_share_stats;

static void ggml_cuda_graph_share_log(const char * what, uint64_t graph_key, uint64_t cls) {
    if (!ggml_cuda_graph_log_on()) {
        return;
    }
    static std::atomic<int64_t> n_logged{0};
    if (n_logged.fetch_add(1) >= 256) {
        return;
    }
    const auto & st = g_graph_share_stats;
    GGML_LOG_INFO("cuda_graph: [GRAPHSHARE] %s key %016llx class %016llx (shared execs %lld, attaches %lld, updates %lld, "
                  "fallbacks %lld, re-created %lld)\n", what, (unsigned long long) graph_key, (unsigned long long) cls,
                  (long long) st.execs.load(), (long long) st.attach.load(), (long long) st.loads.load(),
                  (long long) st.fallback.load(), (long long) st.recreated.load());
}

// drop the graph's executable: a shared one is only released, a private one destroyed
static void ggml_cuda_graph_share_detach(ggml_cuda_graph * graph) {
    if (graph->share) {
        graph->share.reset();
    } else if (graph->instance != nullptr) {
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
    }
    graph->instance = nullptr;
    graph->share_class = 0;
}

// update the shared executable to this graph's parameters (graph->instance then points at it). An executable a failed
// update destroyed is re-created here from this graph's own capture. When the update fails, the executable is destroyed
// (its contents are unknown, as upstream treats a failed update; the next holder re-creates it) and false is returned.
static bool ggml_cuda_graph_share_update(ggml_cuda_graph * graph) {
    ggml_cuda_graph_shared_exec * sx = graph->share.get();
    if (sx->exec == nullptr) {
        ggml_cuda_graph_instantiate_exec(&sx->exec, graph->graph);
        sx->loaded_id   = graph->share_id;
        graph->instance = sx->exec;
        g_graph_share_stats.recreated++;
        return true;
    }
#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(sx->exec, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(sx->exec, graph->graph, &errorNode, &result_info);
#endif
    if (stat == cudaSuccess) {
        sx->loaded_id   = graph->share_id;
        graph->instance = sx->exec;
        g_graph_share_stats.loads++;
        return true;
    }
    GGML_ASSERT(stat == cudaErrorGraphExecUpdateFailure);
    (void) cudaGetLastError();
    CUDA_CHECK(cudaGraphExecDestroy(sx->exec));  // no partly updated executable is ever launched
    sx->exec        = nullptr;
    sx->loaded_id   = 0;
    graph->instance = nullptr;
    return false;
}

// before a launch without a capture: make the shared executable hold this graph's parameters; when that fails the graph
// gets a private executable
static void ggml_cuda_graph_share_load(ggml_cuda_graph * graph, uint64_t graph_key) {
    if (!graph->share) {
        return;
    }
    if (graph->share->exec != nullptr && graph->share->loaded_id == graph->share_id) {
        graph->instance = graph->share->exec; // another holder may have re-created it
        return;
    }
    if (ggml_cuda_graph_share_update(graph)) {
        return;
    }
    const uint64_t cls = graph->share_class;
    ggml_cuda_graph_share_detach(graph);
    ggml_cuda_graph_instantiate(graph);
    g_graph_share_stats.fallback++;
    ggml_cuda_graph_share_log("update failed, private executable for", graph_key, cls);
}

// after a capture (or the first launch): keep the class executable when the new capture updates into it (no node walk),
// else join the executable of the graph's topology class, or start one
static void ggml_cuda_graph_share_bind(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, uint64_t graph_key) {
    static std::atomic<uint64_t> next_id{1};
    if (graph->share_id == 0) {
        graph->share_id = next_id++;
    }
    if (graph->share && ggml_cuda_graph_share_update(graph)) {
        return;
    }
    ggml_cuda_graph_share_detach(graph);
    const uint64_t cls = ggml_cuda_graph_topology_class(graph->graph);
    if (cls == 0) {
        ggml_cuda_graph_instantiate(graph);
        return;
    }
    std::weak_ptr<ggml_cuda_graph_shared_exec> & slot = cuda_ctx->graph_share[cls];
    if (auto sx = slot.lock()) {
        graph->share       = sx;
        graph->instance    = sx->exec;
        graph->share_class = cls;
        g_graph_share_stats.attach++;
        ggml_cuda_graph_share_log("attach", graph_key, cls);
        if ((sx->exec == nullptr || sx->loaded_id != graph->share_id) && !ggml_cuda_graph_share_update(graph)) {
            ggml_cuda_graph_share_detach(graph);   // same class but the update failed: private executable
            ggml_cuda_graph_instantiate(graph);
            g_graph_share_stats.fallback++;
            ggml_cuda_graph_share_log("update failed, private executable for", graph_key, cls);
        }
        return;
    }
    // a new class: drop the entries whose executable went with its last graph (the map otherwise grows by one per class)
    for (auto it = cuda_ctx->graph_share.begin(); it != cuda_ctx->graph_share.end();) {
        it = (it->first != cls && it->second.expired()) ? cuda_ctx->graph_share.erase(it) : std::next(it);
    }
    ggml_cuda_graph_instantiate(graph);
    auto sx = std::make_shared<ggml_cuda_graph_shared_exec>();
    sx->exec      = graph->instance;
    sx->loaded_id = graph->share_id;
    slot               = sx;
    graph->share       = std::move(sx);
    graph->share_class = cls;
    g_graph_share_stats.execs++;
    ggml_cuda_graph_share_log("new executable for", graph_key, cls);
}

static void ggml_cuda_graph_chunk_launch(ggml_backend_cuda_context * cuda_ctx, ggml_cuda_graph * graph, uint64_t graph_key, size_t idx) {
    cudaGraph_t cuda_graph = nullptr;
    CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &cuda_graph));
    if (!ggml_cuda_graph_is_chain(cuda_graph)) {
        graph->chunk_state = -1;  // the next capture of this graph is whole again
        static bool warned = false;
        if (!warned) {
            warned = true;
            GGML_LOG_WARN("%s: a graph chunk is not a single chain of nodes; this graph is captured whole from now on\n", __func__);
        }
    }
    if (idx == 0) {
        if (graph->graph != nullptr) {
            CUDA_CHECK(cudaGraphDestroy(graph->graph));
        }
        graph->graph = cuda_graph;
        if (graph->instance == nullptr) {
            ggml_cuda_graph_instantiate(graph);
        } else {
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
        return;
    }
    const size_t k = idx - 1;
    GGML_ASSERT(k <= graph->chunk_tail.size());
    if (k == graph->chunk_tail.size()) {
        graph->chunk_tail.push_back(nullptr);
        ggml_cuda_graph_instantiate_exec(&graph->chunk_tail[k], cuda_graph);
    } else {
#if CUDART_VERSION >= 12000
        cudaGraphExecUpdateResultInfo result_info;
        cudaError_t stat = cudaGraphExecUpdate(graph->chunk_tail[k], cuda_graph, &result_info);
#else
        cudaGraphNode_t errorNode;
        cudaGraphExecUpdateResult result_info;
        cudaError_t stat = cudaGraphExecUpdate(graph->chunk_tail[k], cuda_graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000
        if (stat == cudaErrorGraphExecUpdateFailure) {
            (void) cudaGetLastError();
            CUDA_CHECK(cudaGraphExecDestroy(graph->chunk_tail[k]));
            graph->chunk_tail[k] = nullptr;
            ggml_cuda_graph_instantiate_exec(&graph->chunk_tail[k], cuda_graph);
        } else {
            GGML_ASSERT(stat == cudaSuccess);
        }
    }
    CUDA_CHECK(cudaGraphDestroy(cuda_graph));
    CUDA_CHECK(cudaGraphLaunch(graph->chunk_tail[k], cuda_ctx->stream()));
}

// keep the first n tail executables (a shorter or whole capture drops the rest)
static void ggml_cuda_graph_chunk_trim(ggml_cuda_graph * graph, size_t n) {
    for (size_t i = n; i < graph->chunk_tail.size(); ++i) {
        CUDA_CHECK(cudaGraphExecDestroy(graph->chunk_tail[i]));
    }
    if (graph->chunk_tail.size() > n) {
        graph->chunk_tail.resize(n);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox/multi shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    return true;
}

static bool ggml_cuda_should_fuse_rms_norm_mul_rope(const ggml_tensor * rms_norm,
                                                    const ggml_tensor * mul,
                                                    const ggml_tensor * rope,
                                                    const bool          with_set_rows = false) {
    if (rms_norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rope->op != GGML_OP_ROPE) {
        return false;
    }

    if (rms_norm->src[0]->type != GGML_TYPE_F32 || rms_norm->type != GGML_TYPE_F32 ||
        mul->src[0]->type != GGML_TYPE_F32 || mul->src[1]->type != GGML_TYPE_F32 ||
        mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32) {
        return false;
    }

    if (rope->src[0] != mul) {
        return false;
    }

    //if rms norm is the B operand, then we don't handle broadcast
    if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
        return false;
    }

    if (!ggml_are_same_shape(rms_norm, mul)) {
        return false;
    }

    //rms_norm kernel assumes contiguous rows
    if (!ggml_is_contiguous_rows(rms_norm->src[0]) ||
        !ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
        return false;
    }

    // the fused kernel handles the norm/neox rope modes, plus multi-axis rope on prompts when opted in
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        // GGML_CUDA_FUSE_NORM_MROPE=1 (default off): prompt-only multi-axis fusion; decode keeps its existing path
        static const bool multi = [] {
            const char * value = getenv("GGML_CUDA_FUSE_NORM_MROPE");
            return value != nullptr && atoi(value) == 1;
        }();
        if (!multi || with_set_rows || (mode != GGML_ROPE_TYPE_MROPE && mode != GGML_ROPE_TYPE_IMROPE) || rope->ne[2] <= 8) {
            return false;
        }
        int64_t section_sum = 0;
        for (int i = 0; i < 4; ++i) {
            const int section = ((const int32_t *) rope->op_params)[11 + i];
            if (section < 0 || section > INT_MAX/3) {
                return false;
            }
            section_sum += section;
        }
        if (section_sum == 0 || section_sum > INT_MAX || rope->ne[2] > INT_MAX/4 || rope->src[1]->type != GGML_TYPE_I32 ||
                !ggml_is_contiguous(rope->src[1]) || rope->src[1]->ne[0]/4 < rope->ne[2]) {
            return false;
        }
        const int n_dims_multi = ((const int32_t *) rope->op_params)[1];
        if (n_dims_multi <= 0 || n_dims_multi > rope->ne[0]) {
            return false;
        }
    }

    const int n_dims = ((const int32_t *) rope->op_params)[1];
    if (n_dims % 2 != 0 || rope->src[0]->ne[0] % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset is not yet supported in the fused kernel
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (n_offs != 0) {
        return false;
    }

    return true;
}

// the recurrent cache types the gated_delta_net kernel can store to directly (--cache-type-s).
// q8_0 is stored warp-cooperatively, one 32-lane warp per block, so it needs 32-wide warps and
// state columns that are whole blocks (S_v a multiple of 32).
static bool ggml_cuda_gdn_cache_type_ok(ggml_type type, int64_t S_v) {
    if (type == GGML_TYPE_Q8_0) {
        return S_v % QK8_0 == 0 && ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size == QK8_0;
    }
    return type == GGML_TYPE_F32 || type == GGML_TYPE_BF16 || type == GGML_TYPE_F16;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
static int ggml_cuda_try_gdn_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_gated_delta_net_fused_cache & fused_state_cpy) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    // emit_mode 1/2 (ingredients) use a different output layout (ingredient slots plus a
    // trailing final-state block) that this matcher's shape checks below are not written for;
    // today they happen to reject it anyway (4*S_v*H != S_v*S_v*H for any real head width), but
    // make that an explicit invariant rather than relying on a shape coincidence.
    if (ggml_get_op_params_i32(gdn, 1) != 0) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if ((n->op != GGML_OP_CPY && n->op != GGML_OP_SET_ROWS) || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    if (cpy->op == GGML_OP_SET_ROWS) {
        // [TAG_RECURRENT_ROLLBACK_RING] set_rows(cache2d, view of the snapshot tail as
        // [D, n_seqs * n_written], I32 rows): slot i of seq s -> cache row rows[i * n_seqs + s]
        const ggml_tensor * src  = cpy->src[0];
        const ggml_tensor * rows = cpy->src[1];
        const int64_t n_rows = n_seqs * n_written;
        if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
            !ggml_is_contiguous(src) || src->ne[0] != D || src->ne[1] != n_rows || src->ne[2] != 1 || src->ne[3] != 1) {
            return 0;
        }
        if (rows->type != GGML_TYPE_I32 || rows->data == nullptr || rows->ne[0] != n_rows ||
            rows->ne[1] != 1 || rows->ne[2] != 1) {
            return 0;
        }
        // the cache itself (set_rows is in place): F32 (or bf16/f16/q8_0, --cache-type-s) rows of exactly D
        if (!ggml_cuda_gdn_cache_type_ok(cpy->type, S_v) || cpy->data == nullptr || cpy->ne[0] != D ||
            cpy->nb[0] != ggml_type_size(cpy->type) || cpy->nb[1] != (size_t) ggml_row_size(cpy->type, D) ||
            !ggml_is_contiguous(cpy)) {
            return 0;
        }
        fused_state_cpy.data        = cpy->data;
        fused_state_cpy.type        = cpy->type;
        fused_state_cpy.slot_stride = 0;
        fused_state_cpy.slot_rows   = (const int32_t *) rows->data;
        return skip;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D (the per-seq stride the kernel
    // assumes). ggml_cpy pins src to the same element count.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || !ggml_cuda_gdn_cache_type_ok(dst->type, S_v) || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(dst->type) || dst->nb[1] != (size_t) ggml_row_size(dst->type, D) ||
        dst->nb[2] % ggml_type_size(dst->type) != 0) {
        return 0;
    }

    fused_state_cpy.data        = dst->data; // rollback group 0 (newest)
    fused_state_cpy.type        = dst->type;
    // the kernel addresses the cache in elements (a q8_0 block holds QK8_0 of them)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / ggml_type_size(dst->type)) * ggml_blck_size(dst->type) : 0;
    fused_state_cpy.slot_rows   = nullptr;
    return skip;
}

// [#87] gated_delta_net reads its input state through s_copy.
//
// build_rs (src/llama-graph.cpp) gathers each sequence's recurrent state out of the cache with
//   G = GET_ROWS(cache2d [D, rows], s_copy_main [n_seqs])  ->  RESHAPE [S_v, S_v, H, n_seqs]  ->  src[5] of the gdn
// For the Qwen3.5/3.8 GDN layers that is one 3 MiB copy per layer per ubatch, read once by the gdn. When the
// plan below accepts a (G, gdn) pair, G is not launched and the gdn launch reads row s_copy_main[s] of the cache
// itself (gated_delta_net.cu, ggml_cuda_gated_delta_net_state_src). The kernels read exactly the floats G would
// have copied (G is a bit copy: k_get_rows_float_vec moves int4s), at the same positions, so the output is the
// same bytes. Correct only while every one of these holds (checked per evaluation, with data pointers):
//  - the gdn is G's only consumer, through at most two zero-offset contiguous RESHAPE/VIEW nodes each read only by
//    the next (use counts, no OUTPUT flag), so nothing else ever reads G's now unwritten output;
//  - no node that runs between G and the gdn writes the cache matrix or the s_copy rows (byte ranges; this also
//    catches the allocator reusing the rows' memory in a graph that never went through graph_optimize, which is
//    where the rows are kept allocated until the gdn with an alloc dep), so the gdn sees what G would have seen;
//  - with n_seqs > 1 the gdn does not write the cache itself (ggml_cuda_try_gdn_cache_fusion): one sequence's
//    source row can be another sequence's snapshot row (find_slot cell swaps), and different blocks would race.
//    With one sequence each thread reads its state elements before it writes the same elements of any snapshot
//    row, so source row == snapshot row (a ring plane reused in place) is safe;
//  - the gdn's own output (non-fused) and the fused snapshot rows never overlap the s_copy rows;
//  - the node order is not rearranged by concurrent streams (GGML_CUDA_GRAPH_OPT): no plan is made then.
// GGML_CUDA_GDN_STATE_READ=0 or GGML_CUDA_DISABLE_FUSION=1 turn it off.
static bool ggml_cuda_gdn_state_read_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_GDN_STATE_READ");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static int32_t ggml_cuda_gdn_state_read_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    if (cgraph->use_counts == nullptr) {
        return -1;
    }
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

// [VG87] GGML_CUDA_GDN_STATE_READ_EMPTY=1 (default off): build_rs gathers the ubatch states and the extra states
// with one GET_ROWS; for a one-sequence ubatch the extra-state view and its copy have zero rows, so they read none
// of the gather's bytes, but they count as a second reader and the plan above refused every Qwen3.5-family gdn.
// With the switch, readers that are empty tensors do not count, and empty nodes between the gather and the gdn
// (they write zero bytes) do not fail the overlap check.
static bool ggml_cuda_gdn_state_read_empty_ok() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_STATE_READ_EMPTY"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// number of readers of G that are not empty tensors (an empty reader reads no byte of G)
static int32_t ggml_cuda_gdn_state_read_nonempty_uses(const ggml_cgraph * cgraph, const ggml_tensor * G) {
    int32_t n = 0;
    for (int k = 0; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * t = cgraph->nodes[k];
        for (int si = 0; si < GGML_MAX_SRC; ++si) {
            if (t->src[si] == G && !ggml_is_empty(t)) {
                n++;
                break;
            }
        }
    }
    return n;
}

// structural match (no data pointers: also runs in graph_optimize before allocation): the GET_ROWS whose
// output reaches gdn->src[5] and nothing else, or nullptr
static const ggml_tensor * ggml_cuda_gdn_state_read_source(const ggml_cgraph * cgraph, const ggml_tensor * gdn) {
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return nullptr;
    }
    const ggml_tensor * s = gdn->src[5];
    const ggml_tensor * v = gdn->src[2];
    if (s == nullptr || v == nullptr || s->type != GGML_TYPE_F32 || !ggml_is_contiguous(s)) {
        return nullptr;
    }
    const int64_t S_v    = v->ne[0];
    const int64_t H      = v->ne[1];
    const int64_t n_seqs = v->ne[3];
    const int64_t D      = S_v * S_v * H;
    if (ggml_nelements(s) != D * n_seqs) {
        return nullptr;
    }

    // view_src is the root of a view chain and view_offs is relative to it, so a zero offset on every hop
    // plus s->view_src == G below means src[5]->data == G->data
    const ggml_tensor * t = s;
    for (int hop = 0; hop < 2 && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW); ++hop) {
        if (t->src[0] == nullptr || t->view_src == nullptr || t->view_offs != 0 || !ggml_is_contiguous(t) ||
            (t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_gdn_state_read_uses(cgraph, t) != 1) {
            return nullptr;
        }
        t = t->src[0];
    }

    const ggml_tensor * G = t;
    if (s != G && s->view_src != G) {
        return nullptr;
    }
    const int32_t G_uses = ggml_cuda_gdn_state_read_uses(cgraph, G);
    const bool G_one_reader = G_uses == 1 ||
        (G_uses > 1 && ggml_cuda_gdn_state_read_empty_ok() && ggml_cuda_gdn_state_read_nonempty_uses(cgraph, G) == 1);
    if (G->op != GGML_OP_GET_ROWS || G->type != GGML_TYPE_F32 || G->view_src != nullptr ||
        (G->flags & GGML_TENSOR_FLAG_OUTPUT) || (G->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        !G_one_reader || !ggml_is_contiguous(G) ||
        G->ne[0] != D || G->ne[1] != n_seqs || G->ne[2] != 1 || G->ne[3] != 1) {
        return nullptr;
    }
    const ggml_tensor * cache = G->src[0];
    const ggml_tensor * rows  = G->src[1];
    if (cache == nullptr || rows == nullptr || cache->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_I32 ||
        cache->ne[0] != D || cache->ne[2] != 1 || cache->ne[3] != 1 ||
        cache->nb[0] != sizeof(float) || cache->nb[1] % sizeof(float) != 0 ||
        rows->ne[0] != n_seqs || rows->ne[1] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1 ||
        rows->nb[0] != sizeof(int32_t)) {
        return nullptr;
    }
    return G;
}

// [begin, end) bytes a node's result occupies (the allocation size where the buffer pads it)
static void ggml_cuda_gdn_state_read_range(const ggml_tensor * t, uintptr_t & begin, uintptr_t & end) {
    begin = (uintptr_t) t->data;
    size_t size = ggml_nbytes(t);
    if (t->buffer != nullptr && t->view_src == nullptr) {
        size = std::max(size, ggml_backend_buft_get_alloc_size(t->buffer->buft, t));
    }
    end = begin + size;
}

static bool ggml_cuda_gdn_state_read_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    uintptr_t a0, a1, b0, b1;
    ggml_cuda_gdn_state_read_range(a, a0, a1);
    ggml_cuda_gdn_state_read_range(b, b0, b1);
    return a0 < b1 && b0 < a1;
}

// fills cuda_ctx->gdn_state_reads and marks the GET_ROWS nodes the evaluation skips
static void ggml_cuda_gdn_state_read_plan(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
                                          std::vector<uint8_t> & skip) {
    cuda_ctx->gdn_state_reads.clear();
    skip.clear();

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion || !ggml_cuda_gdn_state_read_enabled()) {
        return;
    }

    for (int gi = 0; gi < cgraph->n_nodes; ++gi) {
        const ggml_tensor * gdn = cgraph->nodes[gi];
        if (gdn->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        const ggml_tensor * G = ggml_cuda_gdn_state_read_source(cgraph, gdn);
        if (G == nullptr) {
            continue;
        }
        int ri = -1;
        for (int j = gi - 1; j >= 0; --j) {
            if (cgraph->nodes[j] == G) {
                ri = j;
                break;
            }
        }
        if (ri < 0 || (!skip.empty() && skip[ri])) {
            continue;
        }
        const ggml_tensor * cache = G->src[0];
        const ggml_tensor * rows  = G->src[1];
        if (cache->data == nullptr || rows->data == nullptr || gdn->data == nullptr) {
            continue;
        }

        bool ok = true;
        for (int j = ri + 1; j < gi && ok; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            // [GDNGETTER] an empty node (the zero-row tail gather / extra-state copy of a one-sequence ubatch)
            // writes nothing; opt-in GGML_CUDA_GDN_STATE_READ_SKIP_EMPTY=1 (default off) lets the check pass over it
            static const bool skip_empty = [] { const char * e = getenv("GGML_CUDA_GDN_STATE_READ_SKIP_EMPTY"); return e != nullptr && atoi(e) != 0; }();
            if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
                ((skip_empty || ggml_cuda_gdn_state_read_empty_ok()) && ggml_is_empty(n))) {
                continue;
            }
            ok = n->data != nullptr && !ggml_cuda_gdn_state_read_overlap(n, cache) &&
                 !ggml_cuda_gdn_state_read_overlap(n, rows);
        }
        if (!ok) {
            continue;
        }

        const int64_t n_seqs = gdn->src[2]->ne[3];
        ggml_cuda_gated_delta_net_fused_cache fused_cache;
        const int cache_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, gi, fused_cache);
        if (cache_skip > 0) {
            if (n_seqs > 1 || ggml_cuda_gdn_state_read_overlap(cgraph->nodes[gi + cache_skip], rows)) {
                continue;
            }
        }
        if (ggml_cuda_gdn_state_read_overlap(gdn, rows) || ggml_cuda_gdn_state_read_overlap(gdn, cache)) {
            continue;
        }

        if (skip.empty()) {
            skip.assign(cgraph->n_nodes, 0);
        }
        skip[ri] = 1;

        ggml_backend_cuda_context::gdn_state_read_entry e;
        e.gdn        = gdn;
        e.base       = (const float *) cache->data;
        e.rows       = (const int32_t *) rows->data;
        e.row_stride = (int64_t) (cache->nb[1] / sizeof(float));
        cuda_ctx->gdn_state_reads.push_back(e);
    }
}

// every planned gdn must have taken its rows: a skipped GET_ROWS whose reader did not would leave the state unread
static void ggml_cuda_gdn_state_read_finish(ggml_backend_cuda_context * cuda_ctx) {
    for (const auto & e : cuda_ctx->gdn_state_reads) {
        if (!e.used) {
            GGML_ABORT("[#87] gated_delta_net %s skipped its state GET_ROWS but was not launched with the cache rows",
                       e.gdn->name);
        }
    }
    cuda_ctx->gdn_state_reads.clear();
}

// [GDNDIRECT] GGML_CUDA_GDN_REPLAY_DIRECT=1 (opt-in): a prefixed gated_delta_net (--gdn-replay's folded verify call)
// emits its final state and the next round's checkpoint as trailing blocks of its own output, and two F32 cpys move
// them into the recurrent cache (delta-net-base.cpp). With the switch the launch stores both blocks in the cache rows
// itself and the cpys are skipped: same floats, same rows, two launches and 4 x D floats of traffic fewer per layer.
// The K new ingredient slots go to the ring row the same way (a third cpy skipped).
// Correct only while, checked per evaluation with data pointers:
//  - one sequence (with n_seqs > 1 an input row read in place can be another sequence's output row; see [#87]);
//  - the block's only reader is the cpy (through at most one RESHAPE), nothing else views those bytes of the gdn;
//  - the cpy writes a contiguous F32 [D] range, and no node between the gdn and the cpy reads or writes that range
//    (it would see, or overwrite, the value the cpy has not written yet in the unfused order).
// An in-place input row equal to an output row is safe: each thread reads its state elements before it stores the
// same elements (the [#87] argument).
static bool ggml_cuda_gdn_replay_direct_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_REPLAY_DIRECT"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// [MULTI08 B] the same direct stores for n_seqs > 1 (multi-user verify, 12.6 MB final state + 12.6 MB checkpoint per
// GDN layer at 4 users), default ON: GGML_CUDA_GDN_REPLAY_DIRECT_MULTI=0, or GGML_CUDA_GDN_REPLAY_DIRECT=0 set
// explicitly, turns it off. Same floats stored at the same addresses, so the output is bit-identical.
// [MULTI08 B] GGML_CUDA_GDN_DIRECT_DEBUG=1 (default off): print each distinct (shape, params, outcome) of the planner once
static bool ggml_cuda_gdn_direct_debug_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_DIRECT_DEBUG"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static bool ggml_cuda_gdn_direct_debug(const ggml_tensor * gdn, const char * what) {
    static std::set<std::string> seen;
    const ggml_tensor * v = gdn->src[2];
    char buf[256];
    snprintf(buf, sizeof(buf), "n_seqs=%" PRId64 " n_tokens=%" PRId64 " params=(%d,%d,%d) state_src_op=%s: %s", v->ne[3], v->ne[2],
             ggml_get_op_params_i32(gdn, 0), ggml_get_op_params_i32(gdn, 1), ggml_get_op_params_i32(gdn, 2),
             gdn->src[5] ? ggml_op_name(gdn->src[5]->op) : "-", what);
    if (seen.insert(buf).second) {
        fprintf(stderr, "[GDNDIRECT-DBG] %s (%s)\n", buf, gdn->name);
        return true;
    }
    return false;
}

static bool ggml_cuda_gdn_replay_direct_multi_enabled() {
    static const bool on = [] {
        const char * m = getenv("GGML_CUDA_GDN_REPLAY_DIRECT_MULTI");
        const char * d = getenv("GGML_CUDA_GDN_REPLAY_DIRECT");
        return (m == nullptr || atoi(m) != 0) && (d == nullptr || atoi(d) != 0);
    }();
    return on;
}

// the cpy that moves bytes [off, off + D floats) of gdn into the cache, or -1; refuses any other reader of that range.
// [MULTI08 B] ring_row > 0 (ingredient slots of n_seqs > 1 sequences): the destination may also be the strided ring
// view [ring_row, n_seqs, n_slots = D / (ring_row * n_seqs)] whose sequences' rows are n_slots * ring_row floats apart,
// exactly the layout the kernel stores at ingr_dst (sequence s, slot j at (s * K + j) * ring_row).
static int ggml_cuda_gdn_replay_direct_cpy(const ggml_cgraph * cgraph, int gi, size_t off, int64_t D,
                                           int64_t ring_row = 0, int64_t n_seqs = 1) {
    const ggml_tensor * gdn = cgraph->nodes[gi];
    const size_t end = off + D * sizeof(float);
    int ci = -1;
    for (int k = gi + 1; k < cgraph->n_nodes; ++k) {
        const ggml_tensor * n = cgraph->nodes[k];
        // a VIEW/RESHAPE of gdn reads only its own bytes; it may be the block itself (one hop towards the cpy)
        const bool is_view = (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE) && n->view_src == gdn;
        for (int si = 0; si < GGML_MAX_SRC; ++si) {
            const ggml_tensor * src = n->src[si];
            if (src == nullptr || (src != gdn && src->view_src != gdn)) {
                continue;
            }
            const ggml_tensor * r = is_view ? n : src; // whose bytes of gdn are read
            const size_t s0 = r == gdn ? 0 : r->view_offs;
            const size_t s1 = s0 + ggml_nbytes(r);
            if (s1 <= off || end <= s0) {
                continue;
            }
            if (is_view) {
                if (si == 0 && n->view_offs == off && ggml_nelements(n) == D && ggml_is_contiguous(n) &&
                    !(n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    continue;
                }
                return -1;
            }
            const bool cpy = n->op == GGML_OP_CPY && si == 0 && src != gdn && src->view_offs == off &&
                ggml_nelements(src) == D && ggml_is_contiguous(src) && !(n->flags & GGML_TENSOR_FLAG_OUTPUT);
            if (!cpy || ci >= 0) {
                return -1;
            }
            ci = k;
        }
    }
    if (ci < 0) {
        return -1;
    }
    const ggml_tensor * dst = cgraph->nodes[ci]->src[1];
    if (dst->type != GGML_TYPE_F32 || dst->data == nullptr || ggml_nelements(dst) != D) {
        return -1;
    }
    // a contiguous ring destination matches the kernel's sequence-major slots only when one of n_seqs, K is 1
    if (ggml_is_contiguous(dst) && ring_row > 0 && n_seqs > 1 && D != ring_row * n_seqs) {
        return -1;
    }
    if (!ggml_is_contiguous(dst)) {
        if (ring_row <= 0 || n_seqs <= 1 || D % (ring_row * n_seqs) != 0) {
            return -1;
        }
        const int64_t n_slots = D / (ring_row * n_seqs);
        if (dst->ne[0] != ring_row || dst->ne[1] != n_seqs || dst->ne[2] != n_slots || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || dst->nb[2] != (size_t) ring_row * sizeof(float) ||
            dst->nb[1] != (size_t) (n_slots * ring_row) * sizeof(float)) {
            return -1;
        }
    }
    for (int j = gi + 1; j < ci; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_is_empty(n)) {
            continue;
        }
        if (n->data == nullptr || ggml_cuda_gdn_state_read_overlap(n, dst)) {
            return -1;
        }
        for (int si = 0; si < GGML_MAX_SRC; ++si) {
            if (n->src[si] != nullptr && (n->src[si]->data == nullptr || ggml_cuda_gdn_state_read_overlap(n->src[si], dst))) {
                return -1;
            }
        }
    }
    return ci;
}

// fills cuda_ctx->gdn_replay_directs and marks the cpy nodes the evaluation skips (in `skip`, sized like the graph)
static void ggml_cuda_gdn_replay_direct_plan(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
                                             std::vector<uint8_t> & skip) {
    cuda_ctx->gdn_replay_directs.clear();
    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    const bool single_on = ggml_cuda_gdn_replay_direct_enabled();
    const bool multi_on  = ggml_cuda_gdn_replay_direct_multi_enabled();
    if (disable_fusion || (!single_on && !multi_on)) {
        return;
    }
    for (int gi = 0; gi < cgraph->n_nodes; ++gi) {
        const ggml_tensor * gdn = cgraph->nodes[gi];
        if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 || gdn->data == nullptr ||
            (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_get_op_params_i32(gdn, 1) == 0 || ggml_get_op_params_i32(gdn, 2) <= 0) {
            if (gdn->op == GGML_OP_GATED_DELTA_NET && ggml_cuda_gdn_direct_debug_on()) {
                ggml_cuda_gdn_direct_debug(gdn, "not a prefixed call");
            }
            continue;
        }
        const ggml_tensor * v = gdn->src[2];
        const int64_t S_v = v->ne[0], H = v->ne[1], n_tokens = v->ne[2], n_seqs = v->ne[3];
        const bool multi = n_seqs > 1;
        if (multi ? !multi_on : !single_on) {
            continue;
        }
        // [MULTI08 B] n_seqs > 1: different blocks store different sequences' rows, so no block may read bytes another
        // block stores. No src of the gdn may share bytes with a destination (checked per destination below). When the
        // state is read in place ([#87]) a sequence's input row can be another sequence's output row after a find_slot
        // cell swap: the launch sets guard_in_place, the kernels check the rows on the device and fall back to the op
        // output + gdn_direct_fallback on a conflict. Here: the destinations must not touch the rows the kernels read
        // (rows tensor), and the ingredient ring (no device guard) must not touch the cache read in place.
        const bool dbg = ggml_cuda_gdn_direct_debug_on();
        const ggml_tensor * ip_cache = nullptr;
        const ggml_tensor * ip_rows  = nullptr;
        if (multi) {
            for (const auto & r : cuda_ctx->gdn_state_reads) {
                if (r.gdn == gdn) {
                    const ggml_tensor * G = ggml_cuda_gdn_state_read_source(cgraph, gdn);
                    if (G == nullptr) {
                        ip_cache = gdn; // cannot name the rows: refuse below
                    } else {
                        ip_cache = G->src[0];
                        ip_rows  = G->src[1];
                    }
                }
            }
            if (ip_cache != nullptr && ip_rows == nullptr) {
                if (dbg) {
                    ggml_cuda_gdn_direct_debug(gdn, "skip, in-place read without a known source");
                }
                continue;
            }
        }
        auto srcs_clear = [&](const ggml_tensor * dst) {
            for (int si = 0; si < GGML_MAX_SRC; ++si) {
                const ggml_tensor * src = gdn->src[si];
                if (si >= 8) {
                    continue; // [CPYNODE] the set_state_dst destinations themselves
                }
                if (src != nullptr && (src->data == nullptr || ggml_cuda_gdn_state_read_overlap(src, dst))) {
                    return false;
                }
            }
            return ip_rows == nullptr || !ggml_cuda_gdn_state_read_overlap(ip_rows, dst);
        };
        const int64_t D       = S_v * S_v * H;
        const int64_t K       = ggml_get_op_params_i32(gdn, 0);
        const int64_t region  = ggml_gated_delta_net_ingr_region(S_v, gdn->src[3]->ne[0], H, n_seqs, K, ggml_get_op_params_i32(gdn, 1));
        const size_t  fin_off = (S_v * H * n_tokens * n_seqs + region) * sizeof(float);
        // the final-state / checkpoint blocks hold n_seqs D-float states back to back, as do the cache rows
        // [kv_head, kv_head + n_seqs) they are copied to
        // [CPYNODE] ggml_gated_delta_net_set_state_dst: the destinations are srcs 8 / 9, there are no cpy nodes to skip;
        // refused here, the launch copies the blocks from the op output (ggml_cuda_gdn_state_dst_copy)
        const ggml_tensor * sd_fin  = gdn->src[8];
        const ggml_tensor * sd_ckpt = gdn->src[9];
        if (sd_fin != nullptr) {
            if (sd_fin->data == nullptr || (sd_ckpt != nullptr && sd_ckpt->data == nullptr) ||
                (sd_ckpt != nullptr && ggml_cuda_gdn_state_read_overlap(sd_fin, sd_ckpt)) ||
                !srcs_clear(sd_fin) || (sd_ckpt != nullptr && !srcs_clear(sd_ckpt))) {
                if (dbg) {
                    ggml_cuda_gdn_direct_debug(gdn, "skip, set_state_dst destinations overlap");
                }
                continue;
            }
        }
        const int fi = sd_fin ? INT_MAX : ggml_cuda_gdn_replay_direct_cpy(cgraph, gi, fin_off, D * n_seqs);
        if (fi < 0 || (multi && !sd_fin && !srcs_clear(cgraph->nodes[fi]->src[1]))) {
            if (dbg) {
                if (ggml_cuda_gdn_direct_debug(gdn, fi < 0 ? "skip, final cpy not matched" : "skip, final dst overlaps a src") && fi < 0) {
                    for (int k = gi + 1; k < cgraph->n_nodes && k < gi + 40; ++k) {
                        const ggml_tensor * n = cgraph->nodes[k];
                        if (n->op == GGML_OP_CPY && n->src[0] && n->src[0]->view_src == gdn) {
                            const ggml_tensor * d = n->src[1];
                            fprintf(stderr, "[GDNDIRECT-DBG]   cpy %s src offs=%zu ne=%" PRId64 " contig=%d want off=%zu D=%" PRId64 "; dst ne=[%" PRId64 ",%" PRId64 ",%" PRId64 "] nb=[%zu,%zu,%zu] contig=%d\n",
                                    n->name, n->src[0]->view_offs, ggml_nelements(n->src[0]), (int) ggml_is_contiguous(n->src[0]), fin_off, D * n_seqs,
                                    d->ne[0], d->ne[1], d->ne[2], d->nb[0], d->nb[1], d->nb[2], (int) ggml_is_contiguous(d));
                        }
                    }
                }
            }
            continue;
        }
        int ci = sd_fin ? (sd_ckpt ? INT_MAX : -1) : ggml_cuda_gdn_replay_direct_cpy(cgraph, gi, fin_off + D * n_seqs * sizeof(float), D * n_seqs);
        if (ci >= 0 && multi && !sd_fin && !srcs_clear(cgraph->nodes[ci]->src[1])) {
            ci = -1;
        }
        // the K new ingredient slots, right after the attention output, -> the ring row (one cpy of all K slots,
        // n_tokens >= K; the layouts match for one sequence, n_seqs > 1 lands in the strided ring view). The
        // launch reads every src while it stores them, so none may share bytes with the ring row (the prefix
        // reads the gathered ring copy, src 6).
        const int64_t ingr_row = ggml_gated_delta_net_ingr_width(S_v, gdn->src[3]->ne[0], ggml_get_op_params_i32(gdn, 1)) * H;
        const int64_t ingr_n   = K * ingr_row * n_seqs;
        int ii = n_tokens >= K ? ggml_cuda_gdn_replay_direct_cpy(cgraph, gi, S_v * H * n_tokens * n_seqs * sizeof(float), ingr_n,
                                                                 ingr_row, n_seqs) : -1;
        if (ii >= 0 && (!srcs_clear(cgraph->nodes[ii]->src[1]) ||
                        (ip_cache != nullptr && ggml_cuda_gdn_state_read_overlap(ip_cache, cgraph->nodes[ii]->src[1])))) {
            ii = -1;
        }
        if (dbg) {
            ggml_cuda_gdn_direct_debug(gdn, ci >= 0 && ii >= 0 ? "direct final+ckpt+ingr" : ci >= 0 ? "direct final+ckpt" : ii >= 0 ? "direct final+ingr" : "direct final");
        }
        if (skip.empty()) {
            skip.assign(cgraph->n_nodes, 0);
        }
        ggml_backend_cuda_context::gdn_replay_direct_entry e;
        e.gdn       = gdn;
        if (sd_fin) {
            e.final_dst = (float *) sd_fin->data;
            e.ckpt_dst  = sd_ckpt ? (float *) sd_ckpt->data : nullptr;
        } else {
            e.final_dst = (float *) cgraph->nodes[fi]->src[1]->data;
            skip[fi]    = 1;
            if (ci >= 0) {
                e.ckpt_dst = (float *) cgraph->nodes[ci]->src[1]->data;
                skip[ci]   = 1;
            }
        }
        if (ii >= 0) {
            e.ingr_dst = (float *) cgraph->nodes[ii]->src[1]->data;
            skip[ii]   = 1;
        }
        cuda_ctx->gdn_replay_directs.push_back(e);
    }
    static bool logged = false;
    if (!logged && !cuda_ctx->gdn_replay_directs.empty()) {
        logged = true;
        GGML_LOG_INFO("[GDNDIRECT] %zu gated_delta_net calls store final state%s%s in the cache\n",
            cuda_ctx->gdn_replay_directs.size(), cuda_ctx->gdn_replay_directs[0].ckpt_dst ? " and checkpoint" : "",
            cuda_ctx->gdn_replay_directs[0].ingr_dst ? " and ingredient slots" : "");
    }
    static bool logged_multi = false;
    if (!logged_multi) {
        for (const auto & e : cuda_ctx->gdn_replay_directs) {
            if (e.gdn->src[2]->ne[3] > 1) {
                logged_multi = true;
                GGML_LOG_INFO("[GDNDIRECT] multi-seq: %zu gated_delta_net calls (%" PRId64 " sequences) store final state%s%s in the cache\n",
                    cuda_ctx->gdn_replay_directs.size(), e.gdn->src[2]->ne[3], e.ckpt_dst ? " and checkpoint" : "",
                    e.ingr_dst ? " and ingredient slots" : "");
                break;
            }
        }
    }
}

// every planned gdn must have stored its blocks: a skipped cpy whose gdn did not would leave the cache stale
static void ggml_cuda_gdn_replay_direct_finish(ggml_backend_cuda_context * cuda_ctx) {
    for (const auto & e : cuda_ctx->gdn_replay_directs) {
        if (!e.used) {
            GGML_ABORT("[GDNDIRECT] gated_delta_net %s skipped its state cpy but was not launched with the cache rows", e.gdn->name);
        }
    }
    cuda_ctx->gdn_replay_directs.clear();
}

// [ROUNDFIX] pooled-key gather read in place (GGML_CUDA_LID_GATHER=1).
//
// The Qwen4exp lightning indexer scores pooled keys gathered from the F16 key cache:
//   L = LIGHTNING_INDEXER(q, RESHAPE(GET_ROWS(view of F16 cache rows, I32 cells) -> F32 [128, n]), w, mask)
// The GET_ROWS writes an F32 copy of every pooled key (n x 512 B) that the indexer reads once. When
//  - the GET_ROWS result reaches L->src[1] only (one RESHAPE/VIEW hop, zero offset, no outputs on the way),
//  - L takes the small-batch 4-head vector path (n_embd 128, n_head 4, n_batch < 8, one stream),
//  - no node between the gather and L writes the cache rows or the cell list,
// the gather is skipped and L reads row rows[i] of the F16 cache directly. F16 -> F32 widening is exact and the
// vector kernel's F16 and F32 paths do the same float arithmetic, so L's scores are bit-identical.
static bool ggml_cuda_lid_gather_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_LID_GATHER");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static const ggml_tensor * ggml_cuda_lid_gather_source(const ggml_cgraph * cgraph, const ggml_tensor * lid) {
    if (lid->op != GGML_OP_LIGHTNING_INDEXER || lid->type != GGML_TYPE_F32 || (lid->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return nullptr;
    }
    const ggml_tensor * q = lid->src[0];
    const ggml_tensor * k = lid->src[1];
    if (q == nullptr || k == nullptr || q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 ||
        q->ne[0] != 128 || q->ne[1] != 4 || q->ne[2] >= 8 || q->ne[3] != 1 ||
        k->ne[0] != 128 || k->ne[1] != 1 || k->ne[3] != 1 || k->nb[0] != sizeof(float)) {
        return nullptr;
    }
    const ggml_tensor * t = k;
    for (int hop = 0; hop < 2 && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW); ++hop) {
        if (t->src[0] == nullptr || t->view_src == nullptr || t->view_offs != 0 || !ggml_is_contiguous(t) ||
            (t->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_gdn_state_read_uses(cgraph, t) != 1) {
            return nullptr;
        }
        t = t->src[0];
    }
    const ggml_tensor * G = t;
    if (G == k || k->view_src != G) {
        return nullptr;
    }
    if (G->op != GGML_OP_GET_ROWS || G->type != GGML_TYPE_F32 || G->view_src != nullptr ||
        (G->flags & GGML_TENSOR_FLAG_OUTPUT) || (G->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 ||
        ggml_cuda_gdn_state_read_uses(cgraph, G) != 1 || !ggml_is_contiguous(G) ||
        G->ne[0] != 128 || G->ne[1] != k->ne[2] || G->ne[2] != 1 || G->ne[3] != 1) {
        return nullptr;
    }
    const ggml_tensor * cache = G->src[0];
    const ggml_tensor * rows  = G->src[1];
    if (cache == nullptr || rows == nullptr || cache->type != GGML_TYPE_F16 || rows->type != GGML_TYPE_I32 ||
        cache->ne[0] != 128 || cache->ne[2] != 1 || cache->ne[3] != 1 ||
        cache->nb[0] != sizeof(half) || cache->nb[1] % 16 != 0 ||
        rows->ne[0] != G->ne[1] || rows->ne[1] != 1 || rows->ne[2] != 1 || rows->ne[3] != 1 ||
        rows->nb[0] != sizeof(int32_t)) {
        return nullptr;
    }
    return G;
}

static void ggml_cuda_lid_gather_plan(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
                                      std::vector<uint8_t> & skip) {
    cuda_ctx->lid_gathers.clear();
    skip.clear();

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion || !ggml_cuda_lid_gather_enabled()) {
        return;
    }

    for (int li = 0; li < cgraph->n_nodes; ++li) {
        const ggml_tensor * lid = cgraph->nodes[li];
        if (lid->op != GGML_OP_LIGHTNING_INDEXER) {
            continue;
        }
        const ggml_tensor * G = ggml_cuda_lid_gather_source(cgraph, lid);
        if (G == nullptr) {
            continue;
        }
        int ri = -1;
        for (int j = li - 1; j >= 0; --j) {
            if (cgraph->nodes[j] == G) {
                ri = j;
                break;
            }
        }
        if (ri < 0 || (!skip.empty() && skip[ri])) {
            continue;
        }
        const ggml_tensor * cache = G->src[0];
        const ggml_tensor * rows  = G->src[1];
        if (cache->data == nullptr || rows->data == nullptr || lid->data == nullptr ||
            ((uintptr_t) cache->data) % 16 != 0) {
            continue;
        }
        bool ok = true;
        for (int j = ri + 1; j < li && ok; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            ok = n->data != nullptr && !ggml_cuda_gdn_state_read_overlap(n, cache) &&
                 !ggml_cuda_gdn_state_read_overlap(n, rows);
        }
        if (!ok || ggml_cuda_gdn_state_read_overlap(lid, cache) || ggml_cuda_gdn_state_read_overlap(lid, rows)) {
            continue;
        }
        if (skip.empty()) {
            skip.assign(cgraph->n_nodes, 0);
        }
        skip[ri] = 1;

        ggml_backend_cuda_context::lid_gather_entry e;
        e.lid        = lid;
        e.base       = (const char *) cache->data;
        e.rows       = (const int32_t *) rows->data;
        e.row_stride = cache->nb[1];
        cuda_ctx->lid_gathers.push_back(e);
    }
}

static void ggml_cuda_lid_gather_finish(ggml_backend_cuda_context * cuda_ctx) {
    for (const auto & e : cuda_ctx->lid_gathers) {
        if (!e.used) {
            GGML_ABORT("[ROUNDFIX] lightning_indexer %s skipped its pooled-key GET_ROWS but was not launched with the cache rows",
                       e.lid->name);
        }
    }
    cuda_ctx->lid_gathers.clear();
}

// [#110 SF fold 2] conv ring read in place (GGML_VL_SF_CONVRING=1, or GGML_VL_SF=1 with GGML_VL_SF_CONVRING unset).
//
// llm_build_delta_net_base::build_conv_state (src/models/delta-net-base.cpp) emits, per GDN layer,
//   C = CONCAT(RESHAPE(GET_ROWS(conv cache)) [d_conv-1, ch, n_seqs], TRANSPOSE(qkv) [n_t, ch, n_seqs], dim 0)
//   for each snapshot window g: CPY(VIEW(C, column s_g), cache view)             (ubatch fills the ring / no ring)
//                           or  SET_ROWS(cache2d, CONT(VIEW(C, column s_g)), rows_g)   (ring, ubatch shorter than it)
//   SSM_CONV(C, conv1d) [-> ADD bias] -> SILU
// With a plan entry the CONCAT and the window nodes are not launched: the ssm_conv launch reads the two CONCAT
// operands itself and writes the windows (ssm_conv_ring_f32, ssm-conv.cu). The windows are therefore written at the
// ssm_conv's position instead of right after the CONCAT, and the operands are read there too. The result is the same
// bytes only while all of this holds (checked per evaluation, with data pointers):
//  - C is read by the window views and the ssm_conv only; each view by its one CPY / CONT, each CONT by its one
//    SET_ROWS; none of them is a graph output or read by anything else (use counts), so no reader of an unwritten
//    tensor remains;
//  - every other node that runs between C and the ssm_conv neither writes the operands, the conv weight or the row
//    indices, nor reads or writes the window destinations (byte ranges);
//  - the ssm_conv output does not overlap the operands, the rows or the windows; graph_optimize keeps the operands
//    and rows allocated until the ssm_conv's last fused node so the allocator does not hand their memory to it;
//  - d_conv 4, 1 <= n_t <= GGML_CUDA_CONV_RING_MAX_T, channels % 128 == 0, F32 throughout, I32 rows. Prefill
//    ubatches and anything else fail the match and run the unfused nodes.
// The window writes keep graph order (a later window wins an address two windows share), and every thread reads
// its channel's operands before it writes, so the rollback rows the ring keeps are bit copies of what the CPY /
// SET_ROWS nodes wrote.
static bool ggml_cuda_conv_ring_enabled() {
    if (ggml_cuda_nemotron_ssm_enabled()) {
        return false;
    }
    static const bool enabled = [] {
        const char * e = getenv("GGML_VL_SF_CONVRING");
        if (e != nullptr) {
            return atoi(e) != 0;
        }
        // default on (the ring keeps bit copies of what CPY / SET_ROWS wrote); GGML_VL_SF_CONVRING=0 turns it off
        const char * u = getenv("GGML_VL_SF");
        return u == nullptr || atoi(u) != 0;
    }();
    return enabled;
}

// [CRP] GGML_CUDA_CONV_RING_PREFILL=1 (opt-in): the same plan for prefill widths (n_t > GGML_CUDA_CONV_RING_MAX_T),
// launched as ssm_conv_ring_prefill_f32 (ssm-conv.cu, same per-term arithmetic as the long-token kernel: the output
// bytes match); independent of GGML_VL_SF_CONVRING, which keeps the decode widths. Also accepts the CONT(window VIEW)
// -> CPY(cache view) window form (qwen4exp build_conv_state_at).
static bool ggml_cuda_conv_ring_prefill_enabled() {
    if (ggml_cuda_nemotron_ssm_enabled()) {
        return false;
    }
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_CONV_RING_PREFILL");
        return e == nullptr || atoi(e) != 0; // PFMERGE: on by default, =0 turns it off
    }();
    return enabled;
}

static bool ggml_cuda_conv_ring_any_enabled() {
    return ggml_cuda_conv_ring_enabled() || ggml_cuda_conv_ring_prefill_enabled();
}

// [CONVRING4U] GGML_CUDA_CONV_RING_MU=1 (default off): multi-sequence ubatches (n_seqs > 1) may hand the ring a strided
// past, a [d_conv-1, ch, n_seqs] channel view of a wider history (Inkling: convolve() slices its site's channels out of
// the gathered history of all four conv sites). The ring kernels already read the state through its byte strides
// (state_nb1, state_nb2); the plan only refused it as "non-dense operands". Only the dense-in-time form is taken:
// nb[0] = 4, whole-float nb[1] >= (d_conv-1)*4, nb[2] >= ch*nb[1] (sequences never share bytes). n_seqs == 1 is untouched.
static bool ggml_cuda_conv_ring_mu_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_CONV_RING_MU"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// [CONVRING4U] GGML_CUDA_CONV_RING_MU_KEEPCAT=1 (default off), n_seqs > 1 only: a concat with readers besides its windows
// and the ssm_conv (Inkling's dynamic k/v convs read four more views of it after the ssm_conv) no longer refuses the
// ring. The CONCAT then stays in the graph and is computed for those readers; the ring folds only the window stores
// into the ssm_conv launch, reading the same operands the CONCAT copied. At n_seqs == 1 those convs belong to
// [INKGLUE DYN], which this never touches.
static bool ggml_cuda_conv_ring_mu_keepcat_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_CONV_RING_MU_KEEPCAT"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

struct ggml_cuda_conv_ring_match {
    int                 concat_idx = -1;
    int                 last_idx   = -1; // last node of the ssm_conv launch (SILU, or ADD+SILU when fused)
    const ggml_tensor * concat     = nullptr;
    int                 n_win      = 0;
    struct {
        const ggml_tensor * dst  = nullptr; // CPY: its destination view; SET_ROWS: the cache matrix
        const ggml_tensor * rows = nullptr; // SET_ROWS indices, nullptr for a CPY
        int                 s_idx = 0;
    } win[GGML_CUDA_CONV_RING_MAX_WIN];
    std::vector<int>    skip;              // CONCAT, CPY, CONT and SET_ROWS nodes the launch replaces
    std::vector<int>    between;           // other computed nodes between the CONCAT and the ssm_conv
    bool                keep_concat = false; // [CONVRING4U] KEEPCAT: the CONCAT runs (other readers), only the windows fold
    const char *        why = nullptr;     // reason for a refusal
};

// structural match (no data pointers: also runs in graph_optimize before allocation)
static bool ggml_cuda_conv_ring_match_at(const ggml_cgraph * cgraph, int conv_idx, ggml_cuda_conv_ring_match & m) {
    const ggml_tensor * conv   = cgraph->nodes[conv_idx];
    const ggml_tensor * concat = conv->src[0];
    const ggml_tensor * weight = conv->src[1];
    auto refuse = [&m](const char * why) {
        m.why = why;
        return false;
    };
    if (concat->op != GGML_OP_CONCAT || ggml_get_op_params_i32(concat, 0) != 0) {
        return refuse("input not a dim-0 concat");
    }
    const ggml_tensor * keep = concat->src[0];
    const ggml_tensor * xnew = concat->src[1];
    if (conv->type != GGML_TYPE_F32 || concat->type != GGML_TYPE_F32 || keep->type != GGML_TYPE_F32 ||
        xnew->type != GGML_TYPE_F32 || weight->type != GGML_TYPE_F32) {
        return refuse("type");
    }
    const int64_t d_conv = weight->ne[0];
    const int64_t ch     = conv->ne[0];
    const int64_t n_t    = conv->ne[1];
    const int64_t n_s    = conv->ne[2];
    if (d_conv != 4) {
        return refuse("d_conv");
    }
    if (n_t < 1 || (n_t <= GGML_CUDA_CONV_RING_MAX_T ? !ggml_cuda_conv_ring_enabled() : !ggml_cuda_conv_ring_prefill_enabled())) {
        return refuse("width");  // prefill ubatches without [CRP]: the unfused nodes
    }
    // [#110 SF fold 2] Bound the byte strides passed as int to the conv kernels before multiplying dimensions.
    const int64_t max_bytes     = std::numeric_limits<int>::max();
    const int64_t channel_bytes = (d_conv - 1 + n_t) * sizeof(float);
    if (ch <= 0 || ch > max_bytes / channel_bytes || n_s <= 0 || n_s > max_bytes / (channel_bytes * ch)) {
        return refuse("size");
    }
    if (ch % 128 != 0 || weight->ne[1] != ch || weight->nb[0] != sizeof(float) || weight->nb[1] % sizeof(float) != 0 ||
        conv->nb[0] != sizeof(float)) {
        return refuse("layout");
    }
    const int64_t n_keep = d_conv - 1;
    const std::array<int64_t, 4> ne_c = { n_keep + n_t, ch, n_s, 1 };
    const std::array<int64_t, 4> ne_k = { n_keep, ch, n_s, 1 };
    const std::array<int64_t, 4> ne_x = { n_t, ch, n_s, 1 };
    if (!std::equal(ne_c.begin(), ne_c.end(), concat->ne) || !std::equal(ne_k.begin(), ne_k.end(), keep->ne) ||
        !std::equal(ne_x.begin(), ne_x.end(), xnew->ne) || keep->nb[0] != sizeof(float)) {
        return refuse("shape");
    }
    // Qwen supplies a dense transpose of [channels, tokens, sequences]. Other strided inputs fall back.
    const bool x_transposed = xnew->nb[1] == sizeof(float) && xnew->nb[0] == ch * sizeof(float) &&
                              xnew->nb[2] == n_t * ch * sizeof(float);
    // [CONVRING4U] the strided past (see ggml_cuda_conv_ring_mu_enabled)
    const bool keep_strided = ggml_cuda_conv_ring_mu_enabled() && n_s > 1 && keep->nb[0] == sizeof(float) &&
                              keep->nb[1] % sizeof(float) == 0 &&
                              keep->nb[2] % sizeof(float) == 0 && keep->nb[1] >= (size_t) n_keep * sizeof(float) &&
                              keep->nb[2] >= (size_t) ch * keep->nb[1];
    if ((!ggml_is_contiguous(keep) && !keep_strided) || (!ggml_is_contiguous(xnew) && !x_transposed) ||
        !ggml_is_contiguous(concat) || !ggml_is_contiguous(conv) || !ggml_is_contiguous(weight)) {
        return refuse("non-dense operands");
    }
    if ((concat->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_gdn_state_read_uses(cgraph, concat) < 1) {
        return refuse("concat is an output / no use counts");
    }

    m.concat_idx = -1;
    for (int j = conv_idx - 1; j >= 0; --j) {
        if (cgraph->nodes[j] == concat) {
            m.concat_idx = j;
            break;
        }
    }
    if (m.concat_idx < 0) {
        return refuse("concat not in this graph");
    }

    const int64_t row_count = n_keep * ch;
    const bool    keepcat   = ggml_cuda_conv_ring_mu_keepcat_enabled() && n_s > 1;
    m.keep_concat = false;
    // a window: [d_conv-1, ch, n_seqs] view of the concat at column s_idx, read once
    auto window_col = [&](const ggml_tensor * v) -> int {
        if (v == nullptr || v->op != GGML_OP_VIEW || v->view_src != concat || v->type != GGML_TYPE_F32 ||
            v->ne[0] != n_keep || v->ne[1] != ch || v->ne[2] != n_s || v->ne[3] != 1 ||
            v->nb[0] != sizeof(float) || v->nb[1] != concat->nb[1] || v->nb[2] != concat->nb[2] ||
            v->view_offs % sizeof(float) != 0 || (v->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_cuda_gdn_state_read_uses(cgraph, v) != 1) {
            return -1;
        }
        const int64_t col = (int64_t) (v->view_offs / sizeof(float));
        return col <= n_t ? (int) col : -1;
    };
    auto sink = [&](const ggml_tensor * t) {
        return !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_cuda_gdn_state_read_uses(cgraph, t) == 0;
    };

    int n_views = 0;
    m.n_win = 0;
    m.skip.clear();
    m.between.clear();
    m.skip.push_back(m.concat_idx);
    std::vector<std::pair<const ggml_tensor *, int>> conts; // CONT waiting for its SET_ROWS, window column
    std::vector<std::pair<const ggml_tensor *, int>> conts3; // [CRP] [n_keep, ch, n_s] CONT waiting for its CPY
    for (int j = m.concat_idx + 1; j < conv_idx; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->op == GGML_OP_VIEW && n->view_src == concat) {
            if (window_col(n) < 0) {
                if (keepcat) {
                    continue;   // another reader of the computed CONCAT
                }
                return refuse("concat view is not a snapshot window");
            }
            n_views++;
            continue;
        }
        if (ggml_cuda_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const int col = n->op == GGML_OP_CPY || n->op == GGML_OP_CONT ? window_col(n->src[0]) : -1;
        if (n->op == GGML_OP_CONT && col >= 0 && ggml_cuda_conv_ring_prefill_enabled() &&
            n->ne[0] == n_keep && n->ne[1] == ch && n->ne[2] == n_s && n->ne[3] == 1) {
            // [CRP] the window in its own [n_keep, ch, n_s] layout, copied whole into the cache row by one CPY
            if (n->type != GGML_TYPE_F32 || !ggml_is_contiguous(n) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_cuda_gdn_state_read_uses(cgraph, n) != 1) {
                return refuse("window cont3 layout");
            }
            conts3.push_back({ n, col });
            m.skip.push_back(j);
            continue;
        }
        if (n->op == GGML_OP_CPY && !conts3.empty()) {
            auto it = std::find_if(conts3.begin(), conts3.end(), [n](const auto & p) { return p.first == n->src[0]; });
            if (it != conts3.end()) {
                const ggml_tensor * d = n->src[1];
                if (d->type != GGML_TYPE_F32 || d->ne[0] != row_count || d->ne[1] != n_s || d->ne[2] != 1 ||
                    d->ne[3] != 1 || d->nb[0] != sizeof(float) || d->nb[1] < row_count * sizeof(float) ||
                    d->nb[1] % sizeof(float) != 0 || !sink(n)) {
                    return refuse("window cont3 copy layout");
                }
                if (m.n_win == GGML_CUDA_CONV_RING_MAX_WIN) {
                    return refuse("too many windows");
                }
                m.win[m.n_win++] = { d, nullptr, it->second };
                conts3.erase(it);
                m.skip.push_back(j);
                continue;
            }
        }
        if (n->op == GGML_OP_CPY && col >= 0) {
            const ggml_tensor * d = n->src[1];
            if (d->type != GGML_TYPE_F32 || d->ne[0] != row_count || d->ne[1] != n_s || d->ne[2] != 1 ||
                d->ne[3] != 1 || d->nb[0] != sizeof(float) || d->nb[1] < row_count * sizeof(float) ||
                d->nb[1] % sizeof(float) != 0 || !sink(n)) {
                return refuse("window copy layout");
            }
            if (m.n_win == GGML_CUDA_CONV_RING_MAX_WIN) {
                return refuse("too many windows");
            }
            m.win[m.n_win++] = { d, nullptr, col };
            m.skip.push_back(j);
            continue;
        }
        if (n->op == GGML_OP_CONT && col >= 0) {
            if (n->type != GGML_TYPE_F32 || n->ne[0] != row_count || n->ne[1] != n_s || n->ne[2] != 1 ||
                n->ne[3] != 1 || !ggml_is_contiguous(n) || (n->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                ggml_cuda_gdn_state_read_uses(cgraph, n) != 1) {
                return refuse("window cont layout");
            }
            conts.push_back({ n, col });
            m.skip.push_back(j);
            continue;
        }
        if (n->op == GGML_OP_SET_ROWS) {
            // ggml_set_rows(a, b, c) stores src[0] = b (the rows written), src[1] = c (indices), src[2] = a (dst)
            auto it = std::find_if(conts.begin(), conts.end(), [n](const auto & p) { return p.first == n->src[0]; });
            if (it != conts.end()) {
                const ggml_tensor * a    = n->src[2];
                const ggml_tensor * rows = n->src[1];
                if (a->type != GGML_TYPE_F32 || a->ne[0] != row_count || a->ne[1] < 1 || a->ne[2] != 1 || a->ne[3] != 1 ||
                    a->nb[0] != sizeof(float) || a->nb[1] < row_count * sizeof(float) || a->nb[1] % sizeof(float) != 0 ||
                    rows->type != GGML_TYPE_I32 || rows->ne[0] != n_s || rows->ne[1] != 1 || rows->ne[2] != 1 ||
                    rows->ne[3] != 1 || rows->nb[0] != sizeof(int32_t) || !sink(n)) {
                    return refuse("window set_rows layout");
                }
                if (m.n_win == GGML_CUDA_CONV_RING_MAX_WIN) {
                    return refuse("too many windows");
                }
                m.win[m.n_win++] = { a, rows, it->second };
                conts.erase(it);
                m.skip.push_back(j);
                continue;
            }
        }
        m.between.push_back(j);
    }
    if (!conts.empty()) {
        return refuse("window cont without its set_rows");
    }
    if (!conts3.empty()) {
        return refuse("window cont3 without its cpy");
    }
    // every reader of the concat is accounted for: the windows (each consumed above) and the ssm_conv
    if (ggml_cuda_gdn_state_read_uses(cgraph, concat) != n_views + 1 || n_views != m.n_win) {
        if (!keepcat || m.n_win < 1) {
            return refuse("concat has other readers");
        }
        // [CONVRING4U] KEEPCAT: the CONCAT stays (skip[0] is its index), the matched windows fold
        m.keep_concat = true;
        m.skip.erase(m.skip.begin());
    }
    m.last_idx = conv_idx;
    if (conv_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * n1 = cgraph->nodes[conv_idx + 1];
        if (n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SILU && n1->src[0] == conv) {
            m.last_idx = conv_idx + 1;
        } else if (n1->op == GGML_OP_ADD && (n1->src[0] == conv || n1->src[1] == conv) && conv_idx + 2 < cgraph->n_nodes) {
            const ggml_tensor * n2 = cgraph->nodes[conv_idx + 2];
            if (n2->op == GGML_OP_UNARY && ggml_get_unary_op(n2) == GGML_UNARY_OP_SILU && n2->src[0] == n1) {
                m.last_idx = conv_idx + 2;
            }
        }
    }
    m.concat = concat;
    return true;
}

// pointer checks of the match (see the list above ggml_cuda_conv_ring_enabled)
static bool ggml_cuda_conv_ring_check(const ggml_cgraph * cgraph, int conv_idx, ggml_cuda_conv_ring_match & m) {
    const ggml_tensor * conv = cgraph->nodes[conv_idx];
    std::vector<const ggml_tensor *> reads  = { m.concat->src[0], m.concat->src[1], conv->src[1] };
    std::vector<const ggml_tensor *> writes;
    if (m.last_idx == conv_idx + 2) {
        const ggml_tensor * add = cgraph->nodes[conv_idx + 1];
        reads.push_back(add->src[0] == conv ? add->src[1] : add->src[0]);
    }
    for (int k = 0; k < m.n_win; ++k) {
        writes.push_back(m.win[k].dst);
        if (m.win[k].rows != nullptr) {
            reads.push_back(m.win[k].rows);
        }
    }
    auto any_overlap = [](const ggml_tensor * t, const std::vector<const ggml_tensor *> & set) {
        for (const ggml_tensor * u : set) {
            if (ggml_cuda_gdn_state_read_overlap(t, u)) {
                return true;
            }
        }
        return false;
    };
    for (const ggml_tensor * t : reads) {
        if (t->data == nullptr || any_overlap(t, writes)) {
            m.why = "operands overlap the windows";
            return false;
        }
    }
    for (const ggml_tensor * t : writes) {
        if (t->data == nullptr) {
            m.why = "unallocated window";
            return false;
        }
    }
    for (size_t k = 0; k < writes.size(); ++k) {
        for (size_t j = 0; j < k; ++j) {
            if (ggml_cuda_gdn_state_read_overlap(writes[k], writes[j]) &&
                (conv->ne[2] != 1 || writes[k]->data != writes[j]->data || writes[k]->nb[1] != writes[j]->nb[1])) {
                m.why = "windows overlap across channels or sequences";
                return false;
            }
        }
    }
    for (int j = conv_idx; j <= m.last_idx; ++j) {
        const ggml_tensor * out = cgraph->nodes[j];
        if (!ggml_is_contiguous(out) || out->data == nullptr || any_overlap(out, reads) || any_overlap(out, writes)) {
            m.why = "ssm_conv output overlaps its operands";
            return false;
        }
    }
    for (int j : m.between) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n->data == nullptr || any_overlap(n, reads) || any_overlap(n, writes)) {
            m.why = "a node in between writes the operands or the windows";
            return false;
        }
        for (int si = 0; si < GGML_MAX_SRC; ++si) {
            if (n->src[si] != nullptr && n->src[si]->data != nullptr && any_overlap(n->src[si], writes)) {
                m.why = "a node in between reads the windows";
                return false;
            }
        }
    }
    return true;
}

// fork: Fold Q/K normalization into the convolution; the ring plan still owns history writes.
static bool ggml_cuda_gdn_conv_norm_enabled() {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_GDN_CONV_NORM"); return e == nullptr || atoi(e) != 0; }();
    return enabled;
}

// any_width: match the pattern at every ubatch width, not only the widths the kernel takes (the alloc-dep planner)
static bool ggml_cuda_gdn_conv_norm_match(const ggml_cgraph * graph, int i, float & eps, bool any_width = false) {
    if (!ggml_cuda_gdn_conv_norm_enabled() || i + 7 >= graph->n_nodes) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_SSM_CONV, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM,
                           GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };
    for (int j = 0; j < 8; ++j) {
        if (graph->nodes[i + j]->op != ops[j] || graph->nodes[i + j]->type != GGML_TYPE_F32) {
            return false;
        }
        if (j != 1 && j != 4 && j != 7 &&
            ((graph->nodes[i + j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_gdn_state_read_uses(graph, graph->nodes[i + j]) != 1)) {
            return false;
        }
    }
    const ggml_tensor * conv = graph->nodes[i], * mixed = graph->nodes[i + 1];
    const int64_t ch = conv->ne[0], nt = conv->ne[1], ns = conv->ne[2];
    if (ch < 384 || ch % 128 || nt < 1 || (!any_width && nt > GGML_CUDA_CONV_RING_MAX_T) || ns < 1 ||
        ch > INT_MAX/(4*nt) || ns > INT_MAX/(4*nt*ch) || conv->ne[3] != 1 ||
        conv->src[1]->ne[0] != 4 || conv->src[1]->nb[1] != 4*sizeof(float) ||
        !ggml_is_contiguous(conv->src[1]) || mixed->src[0] != conv ||
        ggml_get_unary_op(mixed) != GGML_UNARY_OP_SILU || !ggml_are_same_shape(mixed, conv) ||
        !ggml_is_contiguous(mixed)) {
        return false;
    }
    const int64_t heads = graph->nodes[i + 2]->ne[1];
    if (heads < 1 || heads > ch/256 || 256*heads >= ch) {
        return false;
    }
    float first_eps = 0.0f;
    for (int j = 0; j < 2; ++j) {
        const ggml_tensor * view = graph->nodes[i + 2 + 3*j];
        const ggml_tensor * norm = graph->nodes[i + 3 + 3*j];
        const ggml_tensor * scale = graph->nodes[i + 4 + 3*j];
        if (view->src[0] != mixed || view->view_src != mixed || view->view_offs != j*128*heads*sizeof(float) ||
            view->ne[0] != 128 || view->ne[1] != heads || view->ne[2] != nt || view->ne[3] != ns ||
            view->nb[0] != sizeof(float) || view->nb[1] != 128*sizeof(float) ||
            view->nb[2] != ch*sizeof(float) || view->nb[3] != ch*nt*sizeof(float) ||
            norm->src[0] != view || norm->view_src != nullptr || scale->src[0] != norm || !ggml_are_same_shape(norm, view) ||
            !ggml_are_same_shape(scale, view) || !ggml_is_contiguous(scale)) {
            return false;
        }
        float e, factor, bias;
        memcpy(&e, norm->op_params, sizeof(float));
        memcpy(&factor, scale->op_params, sizeof(float));
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
        if (!std::isfinite(e) || e < 0.0f || factor != 1.0f/sqrtf(128.0f) || bias != 0.0f ||
            (j && e != first_eps)) {
            return false;
        }
        first_eps = e;
    }
    eps = first_eps;
    return std::isfinite(eps);
}

static bool ggml_cuda_gdn_conv_norm_span(const ggml_tensor * t, uintptr_t & begin, uintptr_t & end) {
    if (!t || !t->data) {
        return false;
    }
    size_t span = ggml_type_size(t->type);
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] < 1 || (t->nb[d] && (uint64_t) (t->ne[d] - 1) > (SIZE_MAX - span)/t->nb[d])) {
            return false;
        }
        span += (t->ne[d] - 1)*t->nb[d];
    }
    begin = (uintptr_t) t->data;
    if (span > UINTPTR_MAX - begin) {
        return false;
    }
    end = begin + span;
    return true;
}

static bool ggml_cuda_gdn_conv_norm_ranges(const ggml_cgraph * graph, int i, const ggml_cuda_conv_ring_match & m) {
    std::vector<const ggml_tensor *> others = { m.concat->src[0], m.concat->src[1], graph->nodes[i]->src[1] };
    for (int j = 0; j < m.n_win; ++j) {
        others.push_back(m.win[j].dst);
        if (m.win[j].rows) {
            others.push_back(m.win[j].rows);
        }
    }
    for (int j : { 1, 4, 7 }) {
        const ggml_tensor * out = graph->nodes[i + j];
        uintptr_t a, b;
        if (!ggml_cuda_gdn_conv_norm_span(out, a, b)) {
            return false;
        }
        for (const ggml_tensor * t : others) {
            uintptr_t c, d;
            if (!ggml_cuda_gdn_conv_norm_span(t, c, d) || (a < d && c < b)) {
                return false;
            }
        }
        others.push_back(out);
    }
    return true;
}

static bool ggml_cuda_try_gdn_conv_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    float eps;
    ggml_cuda_conv_ring_match m;
    if (!ctx.stream_context().concurrent_events.empty() || !ggml_cuda_gdn_conv_norm_match(graph, i, eps) ||
        !ggml_cuda_conv_ring_match_at(graph, i, m) || m.last_idx != i + 1 ||
        !ggml_cuda_conv_ring_check(graph, i, m) || !ggml_cuda_gdn_conv_norm_ranges(graph, i, m)) {
        return false;
    }
    if (!ggml_cuda_op_ssm_conv_norm(ctx, graph->nodes[i], graph->nodes[i + 1],
                                       graph->nodes[i + 4], graph->nodes[i + 7], eps)) {
        return false;
    }
    static bool reported = false;
    if (!reported) {
        reported = true;
        GGML_LOG_INFO("[gdn-conv-norm] convolution/SiLU/QK normalization enabled\n");
    }
    return true;
}

// fills cuda_ctx->conv_rings and marks the nodes the planned ssm_conv launches replace
static void ggml_cuda_conv_ring_plan(ggml_backend_cuda_context * cuda_ctx, const ggml_cgraph * cgraph,
                                     std::vector<uint8_t> & skip) {
    cuda_ctx->conv_rings.clear();
    skip.clear();

    static const bool disable_fusion = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr && std::atoi(getenv("GGML_CUDA_DISABLE_FUSION"));
    if (disable_fusion || !ggml_cuda_conv_ring_any_enabled()) {
        return;
    }

    ggml_cuda_conv_ring_match m;
    // [CONVRING4U] engagement report for multi-sequence graphs (only with a CONVRING4U flag on)
    const bool mu_report = ggml_cuda_conv_ring_mu_enabled() || ggml_cuda_conv_ring_mu_keepcat_enabled();
    int mu_ring = 0, mu_refused = 0, mu_seqs = 0;
    const char * mu_why = nullptr;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * conv = cgraph->nodes[i];
        if (conv->op != GGML_OP_SSM_CONV || (conv->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        const bool ok = ggml_cuda_conv_ring_match_at(cgraph, i, m) && ggml_cuda_conv_ring_check(cgraph, i, m);
        if (mu_report && conv->ne[2] > 1 && conv->ne[1] <= GGML_CUDA_CONV_RING_MAX_T) {
            mu_seqs = (int) conv->ne[2];
            if (ok) {
                mu_ring++;
            } else {
                mu_refused++;
                mu_why = mu_why ? mu_why : (m.why ? m.why : "?");
            }
        }
        if (!ok) {
            static bool logged_refuse = false;
            if (!logged_refuse && ggml_cuda_conv_ring_prefill_enabled() && conv->ne[1] > GGML_CUDA_CONV_RING_MAX_T) {
                logged_refuse = true;
                GGML_LOG_INFO("%s: GGML_CUDA_CONV_RING_PREFILL: %s refused (%s)\n", __func__, conv->name, m.why ? m.why : "?");
            }
            continue;
        }
        if (conv->ne[1] > GGML_CUDA_CONV_RING_MAX_T) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("%s: GGML_CUDA_CONV_RING_PREFILL: %s reads its concat operands (%d windows, %zu nodes skipped)\n",
                        __func__, conv->name, m.n_win, m.skip.size());
            }
        }

        ggml_backend_cuda_context::conv_ring_entry e;
        e.conv           = conv;
        e.args.state     = (const float *) m.concat->src[0]->data;
        e.args.state_nb1 = (int64_t) m.concat->src[0]->nb[1];
        e.args.state_nb2 = (int64_t) m.concat->src[0]->nb[2];
        e.args.x         = (const float *) m.concat->src[1]->data;
        e.args.x_nb0     = (int64_t) m.concat->src[1]->nb[0];
        e.args.x_nb1     = (int64_t) m.concat->src[1]->nb[1];
        e.args.x_nb2     = (int64_t) m.concat->src[1]->nb[2];
        e.args.n_win     = m.n_win;
        for (int k = 0; k < m.n_win; ++k) {
            ggml_cuda_conv_ring_window & w = e.args.win[k];
            w.dst        = (float *) m.win[k].dst->data;
            w.rows       = m.win[k].rows != nullptr ? (const int32_t *) m.win[k].rows->data : nullptr;
            w.row_stride = (int64_t) (m.win[k].dst->nb[1] / sizeof(float));
            w.s_idx      = m.win[k].s_idx;
        }
        cuda_ctx->conv_rings.push_back(e);

        if (skip.empty()) {
            skip.assign(cgraph->n_nodes, 0);
        }
        for (int j : m.skip) {
            skip[j] = 1;
        }
    }
    if (mu_ring + mu_refused > 0) {
        // the first multi-sequence decode graph, then the 256th one (past warm-up)
        static std::atomic<int> n_mu_graphs{0};
        const int g = ++n_mu_graphs;
        if (g == 1 || g == 256) {
            GGML_LOG_WARN("%s: GGML_CUDA_CONV_RING_MU: multi-seq graph %d (n_seqs %d): %d ssm_conv on the ring, %d refused%s%s\n",
                          __func__, g, mu_seqs, mu_ring, mu_refused, mu_why ? ", first refusal: " : "", mu_why ? mu_why : "");
        }
    }
}

// every planned ssm_conv must have run the ring kernel: a skipped CONCAT whose reader did not would leave it unread
static void ggml_cuda_conv_ring_finish(ggml_backend_cuda_context * cuda_ctx) {
    for (const auto & e : cuda_ctx->conv_rings) {
        if (!e.used) {
            GGML_ABORT("[#110] ssm_conv %s skipped its concat and windows but did not run the conv ring kernel",
                       e.conv->name);
        }
    }
    cuda_ctx->conv_rings.clear();
}

// match ssm_scan + the strided cpy that scatters its state snapshots into the cache, so the kernel writes them and skips the cpy
static int ggml_cuda_try_ssm_scan_cache_fusion(
        const ggml_cgraph * cgraph, int node_idx, ggml_cuda_ssm_scan_fused_cache & fused_state_cpy) {
    const ggml_tensor * ssm = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the scan output must not be a graph output
    if (ssm->op != GGML_OP_SSM_SCAN || ssm->type != GGML_TYPE_F32 || (ssm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const int64_t K = ggml_get_op_params_i32(ssm, 0); // snapshot slot count

    const ggml_tensor * s = ssm->src[0];
    const ggml_tensor * x = ssm->src[1];
    const ggml_tensor * A = ssm->src[3];

    const int64_t d_state = s->ne[0];
    const int64_t D       = d_state * s->ne[1] * x->ne[1]; // d_state * head_dim * n_head
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];

    // only the mamba-2 kernels (group scan and SSD) write to the cache; mamba-1 still uses the cpy
    if (A->nb[1] != sizeof(float) || (d_state != 96 && d_state != 128 && d_state != 256)) {
        return 0;
    }

    // the scan reads its input rows from the cache (picked by ids), so with more than one seq a seq can read a row that another seq writes in the same launch
    if (n_seqs != 1) {
        return 0;
    }

    const int64_t n_written = std::min<int64_t>(n_tok, K);
    const size_t  tail_off  = ggml_row_size(GGML_TYPE_F32, ggml_nelements(x));

    // snapshot cpy is the first real node after the scan (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(n)) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the scan snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this scan's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != ssm || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view; require nb[1] == D, the per-seq stride the kernel takes from src0->nb[3]
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback slot 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;
    return skip;
}

// expert group selection from build_moe_ffn (n_expert_groups > 1)
// src0/src1 index into this table, -1 is the (biased) probs, -2 is not checked
static const struct {
    ggml_op op;
    int     src0;
    int     src1;
} topk_moe_group_pattern[] = {
    { GGML_OP_RESHAPE,  -1, -2 }, //  0: [n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_RESHAPE,   0, -2 }, //  1: [1, n_exp_per_group, n_expert_groups, n_tokens]
    { GGML_OP_ARGSORT,   0, -2 }, //  2
    { GGML_OP_VIEW,      2, -2 }, //  3: top-2 per group
    { GGML_OP_GET_ROWS,  1,  3 }, //  4
    { GGML_OP_RESHAPE,   4, -2 }, //  5
    { GGML_OP_SUM_ROWS,  5, -2 }, //  6: group scores
    { GGML_OP_RESHAPE,   6, -2 }, //  7
    { GGML_OP_ARGSORT,   7, -2 }, //  8
    { GGML_OP_VIEW,      8, -2 }, //  9: top n_group_used groups
    { GGML_OP_GET_ROWS,  0,  9 }, // 10
    { GGML_OP_FILL,      0, -2 }, // 11
    { GGML_OP_SET_ROWS, 10,  9 }, // 12: unused groups -> -inf
    { GGML_OP_RESHAPE,  12, -2 }, // 13: [n_expert, n_tokens]
};

static bool ggml_cuda_topk_moe_group_fusion(const struct ggml_cgraph * cgraph, int node_idx, const ggml_tensor * selection, ggml_cuda_topk_moe_args & args) {
#if defined(GGML_USE_HIP) && HIP_VERSION < 60300000
    GGML_UNUSED_VARS(cgraph, node_idx, selection, args);
    return false;
#else
    const int n_ops = (int) std::size(topk_moe_group_pattern);
    if (node_idx + n_ops > cgraph->n_nodes) {
        return false;
    }

    ggml_tensor ** nodes = cgraph->nodes + node_idx;
    auto src_ok = [&](const ggml_tensor * src, int idx) {
        return idx == -2 || src == (idx == -1 ? selection : nodes[idx]);
    };

    for (int i = 0; i < n_ops; i++) {
        const auto & p = topk_moe_group_pattern[i];
        if (nodes[i]->op != p.op || !src_ok(nodes[i]->src[0], p.src0) || !src_ok(nodes[i]->src[1], p.src1)) {
            return false;
        }
    }

    const int n_groups     = nodes[0]->ne[1];
    const int n_group_used = nodes[9]->ne[0];

    if (nodes[3]->ne[0] != 2 || nodes[12]->src[2] != nodes[11] || ggml_get_op_params_f32(nodes[11], 0) != -INFINITY ||
            n_groups > WARP_SIZE) {
        return false;
    }

    args.n_groups     = n_groups;
    args.n_group_used = n_group_used;
    return true;
#endif // defined(GGML_USE_HIP) && HIP_VERSION < 60300000
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.sqrt_softplus   = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;
    args.n_groups        = 0;
    args.n_group_used    = 0;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        const ggml_unary_op unary_op = ggml_get_unary_op(nodes[node_idx]);
        if (unary_op == GGML_UNARY_OP_SIGMOID) {
            args.sigmoid = true;
        } else if (unary_op == GGML_UNARY_OP_SOFTPLUS && node_idx + 1 < n_nodes &&
                   nodes[node_idx + 1]->op == GGML_OP_SQRT && nodes[node_idx + 1]->src[0] == nodes[node_idx]) {
            // sqrt(softplus(x)) scoring (DeepSeek-V4)
            args.sqrt_softplus = true;
            node_idx++;
        } else {
            return false;
        }
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.sqrt_softplus || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        const ggml_tensor * selection = nodes[node_idx - 2];
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == selection) {
            args.prob_bias = true;
            selection = nodes[node_idx];
            node_idx++;
        }

        if (ggml_cuda_topk_moe_group_fusion(cgraph, node_idx, selection, args)) {
            node_idx += (int) std::size(topk_moe_group_pattern);
            selection = nodes[node_idx - 1];
        }

        // RESHAPE/ADD/group mask -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT || nodes[node_idx]->src[0] != selection) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }

        // kept groups must hold all used experts
        if (args.n_groups > 0 && nodes[node_idx]->ne[0] > args.n_group_used * (probs_reshaped->ne[1] / args.n_groups)) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        // INKGLUE (GGML_CUDA_INKGLUE_TOPK_EPS=0 = off): Inkling 2 normalizes with SUM_ROWS -> SCALE(1, eps) -> DIV, which
        // the kernel runs with the same arithmetic (norm_eps); n_expert_used <= 32 keeps its sum order equal to reduce_rows
        static const bool topk_eps = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_TOPK_EPS");
        args.norm = true;
        args.norm_eps = false;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else if (op == GGML_OP_CLAMP && topk_eps && nodes[node_idx]->op == GGML_OP_SCALE &&
                       nodes[node_idx]->src[0] == nodes[node_idx - 1] && ggml_get_op_params_f32(nodes[node_idx], 0) == 1.0f &&
                       nodes[node_idx - 2]->ne[0] <= WARP_SIZE && nodes[node_idx - 1]->ne[0] == 1) {
                args.norm_eps = true;
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // one block reads all logits before it writes, so logits may alias the out nodes
    const ggml_tensor * logits_may_alias = nullptr;
    if (is_topk_moe && ggml_nrows(cgraph->nodes[node_idx]) <= TOPK_MOE_ROWS_PER_BLOCK) {
        logits_may_alias = cgraph->nodes[node_idx]->src[0];
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                if (!src || src->op == GGML_OP_NONE || src == logits_may_alias) {
                    continue;
                }
                // ggml_cast records its destination as src[1]; it is not a read dependency.
                if (src_idx == 1 && cgraph->nodes[j]->op == GGML_OP_CPY && src == cgraph->nodes[j]) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}

// The long form spans 2*k + 1 nodes. ggml_can_fuse_subgraph() accepts at most
// 31 nodes, so k <= 15; larger values use the per-operation path.
static constexpr int MOE_WEIGHTED_REDUCTION_MAX_EXPERTS = 15;

static bool ggml_cuda_input_before_fusion(const ggml_cgraph * graph, int first, const ggml_tensor * input) {
    for (const ggml_tensor * t = input; t; t = t->view_src) {
        for (int i = first; i < graph->n_nodes; ++i) {
            if (graph->nodes[i] == t) {
                return false;
            }
        }
    }
    return true;
}

struct ggml_cuda_moe_bank_joint_match {
    const ggml_tensor * hot = nullptr;
    const ggml_tensor * cold = nullptr;
    const ggml_tensor * hot_weights = nullptr;
    const ggml_tensor * cold_weights = nullptr;
    ggml_tensor * dst = nullptr;
};

static bool ggml_cuda_match_moe_bank_mixed(const ggml_cgraph * graph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("LLAMA_MOE_BANK_MIXED");
        return !value || atoi(value) != 0;
    }();
    if (!enabled || i + 4 > graph->n_nodes) { return false; }
    const ggml_op ops[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_MUL, GGML_OP_ADD };
    const int output = i + 3;
    if (!ggml_can_fuse_subgraph(graph, i, 4, ops, &output, 1)) { return false; }
    const ggml_tensor * h = graph->nodes[i], * c = graph->nodes[i + 1];
    const ggml_tensor * mul = graph->nodes[i + 2], * add = graph->nodes[output];
    return add->src[0] == h && add->src[1] == mul && mul->src[0] == c && ggml_cuda_moe_mixed_base(add) == c;
}

static bool ggml_cuda_match_moe_bank_routing(const ggml_cgraph * graph, int i) {
    if (i + 14 > graph->n_nodes || !ggml_cuda_match_moe_bank_mixed(graph, i + 10)) { return false; }
    const ggml_op ops[] = { GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
        GGML_OP_RESHAPE, GGML_OP_CPY, GGML_OP_CPY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_RESHAPE,
        GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_MUL, GGML_OP_ADD };
    // The F32 cast has one self-use (its copy destination) in addition to SCALE.
    // Check its consumers explicitly: the generic helper only counts later-node uses.
    const ggml_tensor * cast = graph->nodes[i + 6];
    if (cast->src[1] != cast || (cast->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(graph, i + 6) != 2) { return false; }
    // cold_mask and STEP alias the same storage, including when set_output marks both.
    const ggml_tensor * mask = graph->nodes[i + 9];
    if (mask->view_src != graph->nodes[i + 8] || mask->view_offs != 0) { return false; }
    const int checked_outputs[] = { i + 5, i + 6, i + 8, i + 9, i + 13 };
    if (!ggml_can_fuse_subgraph(graph, i, 14, ops, checked_outputs, 5)) { return false; }
    const ggml_tensor * copy = graph->nodes[i], * rows = graph->nodes[i + 2];
    const ggml_tensor * map = rows->src[0], * hot = graph->nodes[i + 10], * cold = graph->nodes[i + 11];
    if (copy->src[0] != cold->src[2] || rows->src[1] != graph->nodes[i + 1] ||
            hot->src[2] != graph->nodes[i + 5] || graph->nodes[i + 12]->src[1] != graph->nodes[i + 9] ||
            !map || map->type != GGML_TYPE_F32 || !ggml_is_contiguous(map) ||
            map->ne[0] != 1 || map->ne[1] != cold->src[0]->ne[2] || map->ne[2] != 1 || map->ne[3] != 1 ||
            hot->src[1]->ne[1] != 1 || ggml_ai4_rate(hot->src[0]->type) == 0) {
        return false;
    }
    for (int j : { 1, 3, 4, 5, 6, 7, 8, 9 }) {
        if (graph->nodes[i + j]->src[0] != graph->nodes[i + j - 1]) { return false; }
    }
    return true;
}

// One routed group (gate or up) followed by the other over the same activations, routes and cold mask: one paired launch.
static bool ggml_cuda_match_moe_bank_pair(const ggml_cgraph * graph, int i) {
    return ggml_cuda_match_moe_bank_routing(graph, i) && ggml_cuda_match_moe_bank_mixed(graph, i + 14) &&
            graph->nodes[i + 16]->src[1] == graph->nodes[i + 9] &&
            ggml_cuda_moe_mixed_pair_supported(graph->nodes[i + 10], graph->nodes[i + 11],
                    graph->nodes[i + 14], graph->nodes[i + 15]);
}

// A paired launch whose next node is the SwiGLU of its two outputs also writes that SwiGLU.
static bool ggml_cuda_match_moe_bank_pair_glu(const ggml_cgraph * graph, int i) {
    return ggml_cuda_moe_mixed_glu_enabled() && i + 18 < graph->n_nodes && ggml_cuda_match_moe_bank_pair(graph, i) &&
            ggml_cuda_moe_mixed_glu_supported(graph->nodes[i + 13], graph->nodes[i + 17], graph->nodes[i + 18]);
}

static bool ggml_cuda_match_moe_bank_joint(const ggml_cgraph * graph, int i, ggml_cuda_moe_bank_joint_match & m) {
    static const bool enabled = [] {
        const char * value = getenv("LLAMA_MOE_BANK_JOINT_REDUCE");
        return value && atoi(value) != 0;
    }();
    if (!enabled || i + 7 > graph->n_nodes) {
        return false;
    }
    const ggml_op ops[] = { GGML_OP_MUL, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_SUM_ROWS, GGML_OP_RESHAPE };
    const int output = i + 6;
    if (!ggml_can_fuse_subgraph(graph, i, 7, ops, &output, 1)) {
        return false;
    }
    for (int j = i; j <= output; ++j) {
        if (graph->nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }
    const ggml_tensor * h = graph->nodes[i], * c = graph->nodes[i + 1], * add = graph->nodes[i + 2];
    const ggml_tensor * perm = graph->nodes[i + 3], * cont = graph->nodes[i + 4], * sum = graph->nodes[i + 5];
    ggml_tensor * dst = graph->nodes[output];
    if (add->src[0] != h || add->src[1] != c || perm->src[0] != add || cont->src[0] != perm || sum->src[0] != cont || dst->src[0] != sum ||
            h->ne[1] < 1 || h->ne[1] > 15 || h->ne[2] < 1 || h->ne[2] > 8 || h->ne[3] != 1 || !ggml_are_same_shape(h, c)) {
        return false;
    }
    if (!ggml_are_same_shape(add, h) || !ggml_is_contiguous(h) || !ggml_is_contiguous(c) ||
            !ggml_is_contiguous(add) || !ggml_is_contiguous(cont) || !ggml_are_same_shape(perm, cont) ||
            perm->ne[0] != h->ne[1] || perm->ne[1] != h->ne[0] || perm->ne[2] != h->ne[2] || perm->ne[3] != 1 ||
            sum->ne[0] != 1 || sum->ne[1] != h->ne[0] || sum->ne[2] != h->ne[2] || sum->ne[3] != 1) {
        return false;
    }
    for (int axis = 0; axis < 4; ++axis) {
        if (ggml_get_op_params_i32(perm, axis) != (axis < 2 ? 1 - axis : axis)) {
            return false;
        }
    }
    for (const ggml_tensor * mul : { h, c }) {
        const ggml_tensor * e = mul->src[0], * w = mul->src[1];
        if (!e || !w || !ggml_cuda_input_before_fusion(graph, i, e) || !ggml_cuda_input_before_fusion(graph, i, w) ||
                e->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
                !ggml_is_contiguous(e) || !ggml_is_contiguous(w) || !ggml_are_same_shape(e, h) ||
                w->ne[0] != 1 || w->ne[1] != h->ne[1] || w->ne[2] != h->ne[2] || w->ne[3] != 1) {
            return false;
        }
    }
    if (dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst) || dst->ne[0] != h->ne[0] ||
            dst->ne[1] != h->ne[2] || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }
    m.hot = h->src[0]; m.hot_weights = h->src[1];
    m.cold = c->src[0]; m.cold_weights = c->src[1]; m.dst = dst;
    return true;
}

struct ggml_cuda_moe_weighted_reduction_match {
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    ggml_tensor *       dst          = nullptr;
    int                 node_count   = 0;
    const ggml_tensor * bank_ids     = nullptr;
};

static bool ggml_cuda_match_moe_weighted_reduction(
        const ggml_cgraph * cgraph,
        int node_idx,
        ggml_cuda_moe_weighted_reduction_match & match) {
    const ggml_tensor * first = cgraph->nodes[node_idx];
    if (first->op != GGML_OP_MUL || first->type != GGML_TYPE_F32 || !ggml_is_contiguous(first)) {
        return false;
    }

    auto split_mul = [](const ggml_tensor * mul, const ggml_tensor *& full, const ggml_tensor *& broadcast) {
        auto is_weights = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) && tensor->ne[0] == 1 &&
                tensor->ne[1] == mul->ne[1] && tensor->ne[2] == mul->ne[2] && tensor->ne[3] == mul->ne[3];
        };
        auto is_experts = [mul](const ggml_tensor * tensor) {
            return tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor) &&
                ggml_are_same_shape(tensor, mul);
        };

        if (is_experts(mul->src[0]) && is_weights(mul->src[1])) {
            full      = mul->src[0];
            broadcast = mul->src[1];
            return true;
        }
        if (is_experts(mul->src[1]) && is_weights(mul->src[0])) {
            full      = mul->src[1];
            broadcast = mul->src[0];
            return true;
        }
        return false;
    };

    const ggml_tensor * weighted     = first;
    const ggml_tensor * experts      = nullptr;
    const ggml_tensor * expert_scale = nullptr;
    const ggml_tensor * weights      = nullptr;
    int                 mul_count    = 1;

    // Match both structural forms:
    //   (experts * expert_scale) * router_weight
    //   experts * router_weight
    // The matcher does not depend on the model or quantization type.
    if (node_idx + 1 < cgraph->n_nodes) {
        const ggml_tensor * second = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scaled = nullptr;
        const ggml_tensor * route  = nullptr;
        const ggml_tensor * raw    = nullptr;
        const ggml_tensor * scale  = nullptr;
        if (second->op == GGML_OP_MUL && second->type == GGML_TYPE_F32 && ggml_is_contiguous(second) &&
                split_mul(second, scaled, route) && scaled == first && split_mul(first, raw, scale)) {
            weighted     = second;
            experts      = raw;
            expert_scale = scale;
            weights      = route;
            mul_count    = 2;
        }
    }

    if (experts == nullptr && !split_mul(first, experts, weights)) {
        return false;
    }

    const int     n_expert_used = (int) weighted->ne[1];
    const int64_t n_tokens      = weighted->ne[2] * weighted->ne[3];
    if (n_expert_used < 2 || n_expert_used > MOE_WEIGHTED_REDUCTION_MAX_EXPERTS) {
        return false;
    }

    // The mixed expert graph reduces one slab through the portable transpose/sum form.
    static const bool mixed_enabled = !getenv("LLAMA_MOE_BANK_MIXED") || atoi(getenv("LLAMA_MOE_BANK_MIXED"));
    if (mixed_enabled && mul_count == 1 && ggml_cuda_moe_mixed_base(experts) && node_idx + 5 <= cgraph->n_nodes) {
        const ggml_op ops[] = { GGML_OP_MUL, GGML_OP_PERMUTE, GGML_OP_CONT, GGML_OP_SUM_ROWS, GGML_OP_RESHAPE };
        const int output_idx = node_idx + 4;
        // set_output(RESHAPE) also exposes its SUM_ROWS storage; the fused write produces both aliases.
        const int outputs[] = { output_idx - 1, output_idx };
        const ggml_tensor * perm = cgraph->nodes[node_idx + 1], * cont = cgraph->nodes[node_idx + 2];
        const ggml_tensor * sum = cgraph->nodes[node_idx + 3];
        ggml_tensor * dst = cgraph->nodes[output_idx];
        bool axes = true;
        for (int axis = 0; axis < 4; ++axis) {
            axes &= ggml_get_op_params_i32(perm, axis) == (axis < 2 ? 1 - axis : axis);
        }
        if (ggml_can_fuse_subgraph(cgraph, node_idx, 5, ops, outputs, 2) && axes &&
                weighted->ne[3] == 1 && perm->src[0] == weighted && cont->src[0] == perm &&
                sum->src[0] == cont && dst->src[0] == sum && dst->view_src == sum && dst->view_offs == 0 &&
                perm->type == GGML_TYPE_F32 && cont->type == GGML_TYPE_F32 && sum->type == GGML_TYPE_F32 &&
                dst->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) && ggml_is_contiguous(dst) &&
                ggml_are_same_shape(perm, cont) && perm->ne[0] == n_expert_used &&
                perm->ne[1] == weighted->ne[0] && perm->ne[2] == n_tokens && perm->ne[3] == 1 &&
                sum->ne[0] == 1 && sum->ne[1] == weighted->ne[0] && sum->ne[2] == n_tokens && sum->ne[3] == 1 &&
                dst->ne[0] == weighted->ne[0] && dst->ne[1] == n_tokens && dst->ne[2] == 1 && dst->ne[3] == 1) {
            match.experts = experts; match.weights = weights; match.dst = dst; match.node_count = 5;
            match.bank_ids = experts->src[0]->src[2];
            return true;
        }
    }

    const int node_count = 2 * n_expert_used + mul_count - 1;
    if (node_idx + node_count > cgraph->n_nodes) {
        return false;
    }

    std::vector<ggml_op> ops(node_count, GGML_OP_VIEW);
    ops[0] = GGML_OP_MUL;
    if (mul_count == 2) {
        ops[1] = GGML_OP_MUL;
    }
    std::vector<const ggml_tensor *> views;
    views.reserve(n_expert_used);
    const ggml_tensor * previous = nullptr;
    int n_adds = 0;
    for (int offset = mul_count; offset < node_count; ++offset) {
        const ggml_tensor * candidate = cgraph->nodes[node_idx + offset];
        ops[offset] = candidate->op;

        if (candidate->op == GGML_OP_VIEW) {
            const int expert = (int) views.size();
            if (expert >= n_expert_used || candidate->src[0] != weighted || candidate->view_src != weighted ||
                    candidate->type != GGML_TYPE_F32 || candidate->ne[0] != weighted->ne[0] ||
                    candidate->ne[1] != n_tokens || candidate->ne[2] != 1 || candidate->ne[3] != 1 ||
                    candidate->nb[0] != weighted->nb[0] || candidate->nb[1] != weighted->nb[2] ||
                    candidate->view_offs != (size_t) expert * weighted->nb[1]) {
                return false;
            }
            views.push_back(candidate);
            continue;
        }

        if (candidate->op != GGML_OP_ADD || views.size() < 2 || n_adds + 1 >= (int) views.size()) {
            return false;
        }
        const ggml_tensor * lhs = n_adds == 0 ? views[0] : previous;
        const ggml_tensor * rhs = views[n_adds + 1];
        if (candidate->src[0] != lhs || candidate->src[1] != rhs || candidate->type != GGML_TYPE_F32) {
            return false;
        }
        previous = candidate;
        ++n_adds;
    }

    if ((int) views.size() != n_expert_used || n_adds != n_expert_used - 1 || previous == nullptr) {
        return false;
    }
    if (!ggml_is_contiguous(previous) || previous->ne[0] != weighted->ne[0] ||
            previous->ne[1] != n_tokens || previous->ne[2] != 1 || previous->ne[3] != 1) {
        return false;
    }

    const int output_idx = node_idx + node_count - 1;
    if (!ggml_can_fuse_subgraph(cgraph, node_idx, node_count, ops.data(), &output_idx, 1)) {
        return false;
    }

    match.experts      = experts;
    match.expert_scale = expert_scale;
    match.weights      = weights;
    match.dst          = cgraph->nodes[output_idx];
    match.node_count   = node_count;
    return true;
}

// A banked down projection (MUL_MAT_ID at i, output i + 3) whose routed sum follows at i + 4 can write that sum
// itself (nodes i + 4 .. i + 8), the reduction kernel's arithmetic unchanged.
static bool ggml_cuda_match_moe_bank_down_reduce(const ggml_cgraph * graph, int i,
        ggml_cuda_moe_weighted_reduction_match & match) {
    return ggml_cuda_moe_mixed_reduce_enabled() && i + 8 < graph->n_nodes &&
            ggml_cuda_match_moe_bank_mixed(graph, i) && ggml_cuda_match_moe_weighted_reduction(graph, i + 4, match) &&
            match.bank_ids && match.node_count == 5 && match.experts == graph->nodes[i + 3] &&
            match.dst == graph->nodes[i + 8];
}


static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
    for (size_t j = 0; j < ops.size() && node_idx + j < (size_t) cgraph->n_nodes; ++j) {
        if (ggml_cuda_moe_cache_device_supports(cgraph->nodes[node_idx + j], ggml_cuda_get_device())) {
            return false;
        }
    }
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rms_norm_mul_rope_ops          = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
    std::initializer_list<enum ggml_op> rms_norm_mul_rope_set_rows_ops = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rms_norm_mul_rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 3];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 4];

        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 0, 2}, {4, 0, 3}}) &&
            ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope, true) &&
            ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if (is_equal(rms_norm_mul_rope_ops, ops) && ggml_can_fuse(cgraph, node_idx, ops)) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * mul      = cgraph->nodes[node_idx + 1];
        const ggml_tensor * rope     = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rms_norm_mul_rope(rms_norm, mul, rope)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    // scale_out*sigmoid(scale_in*post) as the hc_post weights (qwen4exp hc_combine)
    std::initializer_list<enum ggml_op> hc_post_gate_ops = { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

    if (is_equal(hc_post_gate_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 3 })) {
        const ggml_tensor * scale_in  = cgraph->nodes[node_idx];
        const ggml_tensor * sigmoid   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * scale_out = cgraph->nodes[node_idx + 2];

        // the chain must feed hc_post->src[2]; a bias on either scale is not handled
        if (ggml_check_edges(cgraph, node_idx, {{1, 0, 0}, {2, 0, 1}, {3, 2, 2}}) &&
            ggml_get_unary_op(sigmoid) == GGML_UNARY_OP_SIGMOID &&
            ggml_get_op_params_f32(scale_in, 1) == 0.0f && ggml_get_op_params_f32(scale_out, 1) == 0.0f &&
            scale_in->src[0]->type == GGML_TYPE_F32 && scale_out->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(scale_in->src[0], scale_out)) {
            int out_nodes[] = { node_idx + 3 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
        return false;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale    = cgraph->nodes[node_idx+1];

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        float bias;
        memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));

        return bias == 0.0f && scale->type == GGML_TYPE_F32;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_ADD
     && ops.begin()[2] == GGML_OP_UNARY && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * add      = cgraph->nodes[node_idx+1];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+2];
        if (ggml_get_unary_op(silu) != unary_ops.begin()[0]) {
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        // ADD must consume ssm_conv's output and broadcast a 1-D channel-wise bias.
        const ggml_tensor * bias = (add->src[0] == ssm_conv) ? add->src[1] : add->src[0];
        if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
            return false;
        }
        if (ggml_nelements(bias) != ssm_conv->ne[0] || bias->ne[0] != ssm_conv->ne[0]) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16 && unary->type != GGML_TYPE_BF16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_SQR
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_RELU) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * sqr   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != GGML_UNARY_OP_RELU) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != sqr->type) {
            return false;
        }

        if (!ggml_is_contiguous(unary->src[0])) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        // the fused softcap kernel is F32 only
        if (scale->src[0]->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32) {
            return false;
        }

        // TODO: make the fused softcap kernel stride aware, it reads src and writes dst as dense
        if (!ggml_is_contiguous(scale->src[0]) || !ggml_is_contiguous(scale2)) {
            return false;
        }

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// Row stride in floats of an f32 tensor whose rows (dims 1-3 flattened) sit at one uniform stride, else -1.
static int64_t ggml_cuda_chain_row_stride(const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) {
        return -1;
    }
    size_t s1     = 0;
    size_t expect = 0;
    for (int d = 1; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] == 1) {
            continue;
        }
        if (s1 == 0) {
            s1 = t->nb[d];
        } else if (t->nb[d] != expect) {
            return -1;
        }
        expect = t->nb[d]*t->ne[d];
    }
    if (s1 == 0) {
        return t->ne[0];
    }
    return s1 % sizeof(float) == 0 ? (int64_t) (s1/sizeof(float)) : -1;
}

// Elementwise chain ("midi-kernel"): collapse a run of consecutive same-shape elementwise
// ops into a single kernel that keeps the value in a register across the whole run. Saves a
// dispatch AND a full HBM round trip per elided op. Typical runs on hybrid MoE graphs are
// SIGMOID->MUL->ADD->ADD, ADD->SOFTPLUS->MUL, CLAMP->DIV, SILU->MUL.
// Returns the number of extra nodes fused (len - 1) or -1 when nothing was fused. Lives in its
// own function (not inline in ggml_cuda_try_fuse) so its locals do not add to that function's
// frame; gcc 13 reported a stringop-overflow false positive in an unrelated fusion there once
// the frame grew.
static int ggml_cuda_fuse_elem_chain(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (i + 1 >= cgraph->n_nodes) {
        return -1;
    }
    static bool disable_chain = getenv("GGML_CUDA_FUSE_CHAIN") != nullptr && std::atoi(getenv("GGML_CUDA_FUSE_CHAIN")) == 0;

    auto chain_code = [](const ggml_tensor * t, int & code, float & p0, float & p1) -> bool {
        switch (t->op) {
            case GGML_OP_ADD:   code = TQ_CHAIN_ADD;   return true;
            case GGML_OP_MUL:   code = TQ_CHAIN_MUL;   return true;
            case GGML_OP_DIV:   code = TQ_CHAIN_DIV;   return true;
            case GGML_OP_SCALE: code = TQ_CHAIN_SCALE;
                memcpy(&p0, (const char *) t->op_params + 0*sizeof(float), sizeof(float));
                memcpy(&p1, (const char *) t->op_params + 1*sizeof(float), sizeof(float));
                return true;
            case GGML_OP_CLAMP: code = TQ_CHAIN_CLAMP;
                memcpy(&p0, (const char *) t->op_params + 0*sizeof(float), sizeof(float));
                memcpy(&p1, (const char *) t->op_params + 1*sizeof(float), sizeof(float));
                return true;
            case GGML_OP_SQR:   code = TQ_CHAIN_SQR;   return true;
            case GGML_OP_UNARY:
                switch (ggml_get_unary_op(t)) {
                    case GGML_UNARY_OP_SILU:     code = TQ_CHAIN_SILU;     return true;
                    case GGML_UNARY_OP_SIGMOID:  code = TQ_CHAIN_SIGMOID;  return true;
                    case GGML_UNARY_OP_SOFTPLUS: code = TQ_CHAIN_SOFTPLUS; return true;
                    case GGML_UNARY_OP_GELU:     code = TQ_CHAIN_GELU;     return true;
                    case GGML_UNARY_OP_RELU:     code = TQ_CHAIN_RELU;     return true;
                    case GGML_UNARY_OP_NEG:      code = TQ_CHAIN_NEG;      return true;
                    default: return false;
                }
            default: return false;
        }
    };

    auto chain_ok_tensor = [](const ggml_tensor * t) -> bool {
        return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
    };

    tq_chain_desc desc = {};
    const ggml_tensor * head_src = nullptr;
    int len = 0;
    int head_off = 0;   // 1 when node i is a CONT that the chain folds into its head read

    if (!disable_chain) {
        const ggml_tensor * prev = nullptr;
        // CONT of a row-strided f32 view (e.g. the attention gate half of a joint Q+gate
        // projection): the chain reads the view in place and the copy is not run.
        if (cgraph->nodes[i]->op == GGML_OP_CONT && chain_ok_tensor(cgraph->nodes[i])) {
            const ggml_tensor * cont = cgraph->nodes[i];
            const int64_t s1 = ggml_cuda_chain_row_stride(cont->src[0]);
            if (s1 > 0 && ggml_nelements(cont->src[0]) == ggml_nelements(cont)) {
                head_src     = cont->src[0];
                desc.src_ne0 = head_src->ne[0];
                desc.src_s1  = s1;
                prev         = cont;
                head_off     = 1;
            }
        }
        for (int j = i + head_off; j < cgraph->n_nodes && len < TQ_CHAIN_MAX_OPS; ++j) {
            ggml_tensor * nd = cgraph->nodes[j];
            int code = 0; float p0 = 0.0f, p1 = 0.0f;

            if (!chain_ok_tensor(nd) || !chain_code(nd, code, p0, p1)) break;
            if ((len > 0 || head_off) && !ggml_are_same_shape(nd, cgraph->nodes[i])) break;

            const bool binary = (nd->op == GGML_OP_ADD || nd->op == GGML_OP_MUL || nd->op == GGML_OP_DIV);
            const ggml_tensor * a = nd->src[0];
            const ggml_tensor * b = binary ? nd->src[1] : nullptr;

            if (!chain_ok_tensor(a)) break;
            if (binary && !chain_ok_tensor(b)) break;
            // operand may be same-shape, or a single value broadcast over the run
            const bool a_b = chain_ok_tensor(a) && (ggml_are_same_shape(a, nd) || ggml_nelements(a) == 1);
            const bool b_b = !binary || (chain_ok_tensor(b) && (ggml_are_same_shape(b, nd) || ggml_nelements(b) == 1));
            if (!a_b || !b_b) break;

            const ggml_tensor * other = nullptr;
            int chain_lhs = 1;

            if (len == 0 && !head_off) {
                // the value we carry must be a full-size tensor, not the broadcast scalar
                if (ggml_nelements(a) != ggml_nelements(nd)) break;
                head_src = a;
                other    = b;
            } else {
                // must consume the previous node's output
                if (a == prev)              { other = b; chain_lhs = 1; }
                else if (binary && b == prev) { other = a; chain_lhs = 0; }
                else break;
            }

            // The other operand must not be a node this chain elides: those are never written
            // (e.g. t0 = SILU(x); out = MUL(t0, t0) passes the subgraph check because both uses
            // are inside it, but t0->data would be read unset).
            if (other) {
                bool is_intermediate = false;
                for (int k = i; k < j; ++k) {
                    if (cgraph->nodes[k] == other) { is_intermediate = true; break; }
                }
                if (is_intermediate) break;
            }

            desc.bcast[len]         = other ? (ggml_nelements(other) == 1 ? 1 : 0) : 0;
            desc.code[len]          = code;
            desc.other[len]         = other ? (const float *) other->data : nullptr;
            desc.chain_is_lhs[len]  = chain_lhs;
            desc.p0[len]            = p0;
            desc.p1[len]            = p1;
            len++;
            prev = nd;
        }
    }

    const int n_nodes = head_off + len;
    if (len >= 1 && n_nodes >= 2) {
        ggml_tensor * out = cgraph->nodes[i + n_nodes - 1];
        ggml_op ops_ch[TQ_CHAIN_MAX_OPS + 1];
        for (int k = 0; k < n_nodes; ++k) {
            ops_ch[k] = cgraph->nodes[i + k]->op;
        }
        const int out_ch[1] = { i + n_nodes - 1 };

        // A run of same-op ADDs or MULs over same-layout operands, chained through src0, is what
        // the tuned multi-ADD/MUL kernels in ggml_cuda_try_fuse() take, and they are a little
        // faster than the chain kernel for it (MI210, four ADDs over 4096x64 f32: 3.75-3.96 us
        // per run tuned vs 4.0 us chain). Leave that pattern to them.
        if (!head_off) {
            bool pure_run = (ops_ch[0] == GGML_OP_ADD || ops_ch[0] == GGML_OP_MUL);
            for (int k = 0; k < len && pure_run; ++k) {
                const ggml_tensor * nd = cgraph->nodes[i + k];
                pure_run = nd->op == ops_ch[0] && !desc.bcast[k] && (k == 0 || desc.chain_is_lhs[k]) &&
                           ggml_are_same_layout(nd->src[1], cgraph->nodes[i]->src[1]);
            }
            if (pure_run) {
                return -1;
            }
        }

        // Aliasing. ggml_cuda_check_fusion_memory_ranges() is not used here on purpose: it
        // vetoes any overlap between the output and an input, and exact in-place aliasing is
        // the common case for this pattern (galloc hands residual adds their input's buffer).
        // Every same-shape operand is read at index i and dst is written at index i after
        // that read, so an output that aliases an operand exactly is safe and must NOT be
        // vetoed. Anything else
        // that overlaps the output is not: a broadcast operand is read at index 0 by every
        // thread, and a same-shape operand at a different offset is read at index i after
        // another thread may already have written it.
        bool alias_veto = false;
        {
            const char * db = (const char *) out->data;
            const size_t dn = ggml_nbytes(out);
            auto overlaps = [&](const void * ptr, size_t n) {
                const char * ob = (const char *) ptr;
                return ob < db + dn && db < ob + n;
            };
            auto exact = [&](const void * ptr, size_t n) {
                return ptr == (const void *) db && n == dn;
            };
            if (overlaps(head_src->data, ggml_nbytes(head_src)) && !exact(head_src->data, ggml_nbytes(head_src))) {
                alias_veto = true;
            }
            for (int k = 0; k < len && !alias_veto; ++k) {
                if (!desc.other[k]) {
                    continue;
                }
                const ggml_tensor * nd = cgraph->nodes[i + head_off + k];
                const ggml_tensor * ot = desc.chain_is_lhs[k] ? nd->src[1] : nd->src[0];
                const size_t on = ggml_nbytes(ot);
                if (desc.bcast[k]) {
                    alias_veto |= overlaps(ot->data, on);
                } else {
                    alias_veto |= overlaps(ot->data, on) && !exact(ot->data, on);
                }
            }
        }

        if (!alias_veto &&
            ggml_are_same_shape(out, cgraph->nodes[i]) &&
            ggml_can_fuse_subgraph(cgraph, i, n_nodes, ops_ch, out_ch, 1)) {

            desc.n_ops = len;
            ctx.fusion_stats.elem_chain++;
            ggml_cuda_op_elem_chain(ctx, (const float *) head_src->data,
                                    (float *) out->data, ggml_nelements(out), desc);
            return n_nodes - 1;   // nodes consumed beyond this one
        }
    }
    return -1;
}

// [CAST] GGML_CUDA_NORM_CAST=1 (opt-in): RMS_NORM -> MUL(gamma) -> (RESHAPE/VIEW nodes) -> CPY to BF16 in one kernel.
// This is Flash-Next's hyper-connection norm with LLAMA_HC_BF16_ONCE: the norm output is read in f32 by the mixer and
// as one BF16 copy by its two BF16 matmuls. The fused norm writes both, so the CPY kernel (read f32, write BF16) does
// not run. Same f32 values and the same round-to-nearest-even conversion, so both outputs are bit-identical. Only
// RESHAPE/VIEW nodes (which run nothing and allocate nothing) may sit between MUL and CPY, so writing the CPY output
// early cannot clobber a buffer another node still uses. Returns the number of extra nodes consumed, or -1.
static bool ggml_cuda_norm_cast_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_NORM_CAST");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

static int ggml_cuda_fuse_norm_mul_cast(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_norm_cast_enabled() || i + 2 >= cgraph->n_nodes ||
        !ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return -1;
    }
    ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    if (!ggml_is_contiguous(mul)) {
        return -1;
    }
    int c = i + 2;
    while (c < cgraph->n_nodes && c < i + 8 && (cgraph->nodes[c]->op == GGML_OP_RESHAPE || cgraph->nodes[c]->op == GGML_OP_VIEW)) {
        ++c;
    }
    if (c >= cgraph->n_nodes) {
        return -1;
    }
    ggml_tensor * cpy = cgraph->nodes[c];
    const ggml_tensor * src = cpy->src[0];
    // the CPY reads the whole MUL output in its own element order: MUL itself, or a contiguous view of it at offset 0
    if (cpy->op != GGML_OP_CPY || cpy->type != GGML_TYPE_BF16 || !ggml_is_contiguous(cpy) || cpy->buffer == nullptr ||
        src == nullptr || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) ||
        !(src == mul || (src->view_src == mul && src->view_offs == 0)) || ggml_nelements(cpy) != ggml_nelements(mul)) {
        return -1;
    }
    // the BF16 output must not overlap anything the norm reads or writes
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    if (overlaps(cpy, norm->src[0]) || overlaps(cpy, mul->src[0]) || overlaps(cpy, mul->src[1]) || overlaps(cpy, mul)) {
        return -1;
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_CUDA_NORM_CAST: rms_norm+mul+cpy(bf16) fused (%s, %d extra nodes)\n", __func__, cpy->name, c - i);
    }
    ggml_cuda_op_rms_norm_fused(ctx, norm, mul, nullptr, (nv_bfloat16 *) cpy->data);
    return c - i;
}

// [HCPN] Flash-Next hyper-connection norm fusions, both opt-in and exact (see dsv4_hc_post_norm_f32 in dsv4-hc.cu).
//
// GGML_CUDA_HC_POST_NORM=1: DSV4_HC_POST (identity comb) -> RMS_NORM -> MUL(gamma) [-> RESHAPE/VIEW nodes -> CPY to
// BF16, the NORM_CAST pattern] runs as one kernel per norm row. The hc_post output is still written in f32 (the
// residual stream reads it), and the norm takes it from registers instead of reading it back. hc_post's expression
// and the norm's sum, reduction tree, scale and products are unchanged, so every output byte matches the unfused graph.
//
// GGML_CUDA_HC_PRE_XN=1: when the norm output xn has the BF16 copy and its only other reader is one gated
// DSV4_HC_PRE (through RESHAPE/VIEW nodes), the norm writes the BF16 copy plus one scale per row, into the first float
// of that row of xn's own buffer, instead of the f32 xn; the hc_pre rebuilds each xn value from the norm input as
// (scale * x) * gamma, the norm's two products in its order. xn stays allocated until that hc_pre (its reader) has
// run, and the norm input must be read again after the hc_pre (in this graph or, when this graph is a scheduler split
// that computes it, in a later split: the whole graph's use counts tell), so nothing reuses either buffer in between.
// Nothing between the norm and the hc_pre may write over the norm input. The hc_pre launch is queued here and issued
// by the graph loop when it reaches that node (ggml_cuda_hc_pre_xn_launch). Applies with or without HC_POST_NORM (the
// first layer and the PLE layers norm a tensor that is not an hc_post output).
static bool ggml_cuda_hc_post_norm_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_HC_POST_NORM");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static bool ggml_cuda_hc_pre_xn_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_HC_PRE_XN");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static std::atomic<int64_t> g_hc_post_norm_count{0};
static std::atomic<int64_t> g_hc_pre_xn_count{0};

struct ggml_cuda_hc_pre_xn_rec {
    const ggml_tensor * hc_pre;
    const ggml_tensor * x;          // the norm input
    const ggml_tensor * gamma;
    const float *       row_scale;  // in xn's buffer
};
// queued by the norm, issued by the graph loop at the hc_pre node in the same pass (cleared at the start of a pass)
static thread_local std::vector<ggml_cuda_hc_pre_xn_rec> g_hc_pre_xn_pending;

static bool ggml_cuda_hc_pre_xn_launch(ggml_backend_cuda_context & ctx, ggml_tensor * node) {
    if (g_hc_pre_xn_pending.empty() || node->op != GGML_OP_DSV4_HC_PRE) {
        return false;
    }
    for (size_t k = 0; k < g_hc_pre_xn_pending.size(); ++k) {
        const ggml_cuda_hc_pre_xn_rec rec = g_hc_pre_xn_pending[k];
        if (rec.hc_pre == node) {
            g_hc_pre_xn_pending.erase(g_hc_pre_xn_pending.begin() + k);
            ggml_cuda_op_dsv4_hc_pre_xn(ctx, node, rec.x, rec.gamma, rec.row_scale);
            g_hc_pre_xn_count++;
            return true;
        }
    }
    return false;
}

static bool ggml_cuda_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static int32_t ggml_cuda_graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return 0;
    }
    return cgraph->use_counts[pos];
}

// HC_PRE_XN: the index of the one gated DSV4_HC_PRE that, with the CPY, accounts for every use of mul (xn) and of its
// RESHAPE/VIEW descendants (use counts are the whole graph's, so a reader in another split also refuses), or -1
static int ggml_cuda_hc_pre_xn_match(const ggml_cgraph * cgraph, int n, const ggml_tensor * x, const ggml_tensor * gamma,
                                     const ggml_tensor * mul, const ggml_tensor * cpy) {
    if (mul->ne[3] != 1 || x->view_src != nullptr || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    const ggml_tensor * set[16];
    int     n_set = 0;
    int64_t want  = 0;
    int64_t seen  = 0;
    const auto in_set = [&](const ggml_tensor * t) {
        for (int k = 0; k < n_set; ++k) {
            if (set[k] == t) {
                return true;
            }
        }
        return false;
    };
    set[n_set++] = mul;
    want += ggml_cuda_graph_use_count(cgraph, mul);

    int pre_idx = -1;
    const int end = std::min(cgraph->n_nodes, n + 64);
    for (int j = n + 2; j < end && seen < want; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        int  refs    = 0;
        bool src0_in = false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr && in_set(t->src[s])) {
                refs++;
                src0_in = src0_in || s == 0;
            }
        }
        if (refs == 0) {
            continue;
        }
        if (refs != 1 || !src0_in) {
            return -1;
        }
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) {
            if (n_set == 16 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                return -1;
            }
            set[n_set++] = t;
            want += ggml_cuda_graph_use_count(cgraph, t);
        } else if (t == cpy) {
            // the absorbed BF16 copy
        } else if (t->op == GGML_OP_DSV4_HC_PRE && pre_idx < 0) {
            pre_idx = j;
        } else {
            return -1;
        }
        seen += refs;
    }
    if (pre_idx < 0 || seen != want) {
        return -1;
    }

    const ggml_tensor * pre  = cgraph->nodes[pre_idx];
    const ggml_tensor * pxn  = pre->src[0];
    const ggml_tensor * gate = pre->src[1];
    if (ggml_get_op_params_i32(pre, 1) == 0 || (pre->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || pre->type != GGML_TYPE_F32 ||
        gate == nullptr || gate->type != GGML_TYPE_F32 || gate->view_src == mul ||
        !(pxn == mul || (pxn->view_src == mul && pxn->view_offs == 0)) || !ggml_is_contiguous(pxn) ||
        !ggml_are_same_shape(pxn, mul)) {
        return -1;
    }
    // the scale lives in xn's buffer: nothing the hc_pre reads or writes may share it, and the hc_pre output must not
    // overlap what it reads
    if (ggml_cuda_overlaps(mul, x) || ggml_cuda_overlaps(mul, gamma) || ggml_cuda_overlaps(mul, gate) ||
        ggml_cuda_overlaps(mul, pre) || ggml_cuda_overlaps(pre, x) || ggml_cuda_overlaps(pre, gamma) ||
        ggml_cuda_overlaps(pre, gate)) {
        return -1;
    }
    // nothing between the norm and the hc_pre may write over the norm input
    for (int j = n + 1; j < pre_idx; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (!ggml_op_is_empty(t->op) && ggml_cuda_overlaps(t, x)) {
            return -1;
        }
    }
    // the norm input must outlive the hc_pre: an output, a weight, or read again (directly or through a view) later
    bool live = (x->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                (x->buffer != nullptr && ggml_backend_buffer_get_usage(x->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int j = pre_idx + 1; j < cgraph->n_nodes && !live; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] != nullptr && (t->src[s] == x || t->src[s]->view_src == x)) {
                live = true;
                break;
            }
        }
    }
    // the reader may be in a later split (this graph is then a view sharing the whole graph's use counts): when x is
    // computed in this graph, no reader precedes it, so whole-graph uses beyond those up to the hc_pre come after it
    if (!live) {
        int x_idx = -1;
        for (int j = n - 1; j >= 0 && j >= n - 8; --j) {
            if (cgraph->nodes[j] == x) {
                x_idx = j;
                break;
            }
        }
        if (x_idx >= 0) {
            int32_t uses = 0;
            for (int j = x_idx + 1; j <= pre_idx; ++j) {
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    uses += cgraph->nodes[j]->src[s] == x;
                }
            }
            live = ggml_cuda_graph_use_count(cgraph, x) > uses;
        }
    }
    return live ? pre_idx : -1;
}

// HC_POST_NORM, at graph_optimize: the index of the last node of the run DSV4_HC_POST (identity comb, node i) ->
// RMS_NORM -> MUL [-> RESHAPE/VIEW nodes -> CPY to BF16] that ggml_cuda_fuse_hc_norm may fuse, or -1. The fused kernel
// reads the hc_post inputs while it writes the norm output and its BF16 copy, and a block output or post weight row
// is read by every stream row of its token, so those outputs must not be placed over the inputs: the caller keeps the
// inputs allocated until this node.
static int ggml_cuda_hc_post_norm_last(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * hpost = cgraph->nodes[i];
    if (hpost->op != GGML_OP_DSV4_HC_POST || hpost->src[3] != nullptr || hpost->type != GGML_TYPE_F32 ||
        hpost->ne[0] > 4*1024 || i + 2 >= cgraph->n_nodes) {
        return -1;
    }
    const ggml_tensor * norm = cgraph->nodes[i + 1];
    const ggml_tensor * mul  = cgraph->nodes[i + 2];
    if (norm->op != GGML_OP_RMS_NORM || norm->src[0] != hpost || mul->op != GGML_OP_MUL ||
        (mul->src[0] != norm && mul->src[1] != norm)) {
        return -1;
    }
    int c = i + 3;
    while (c < cgraph->n_nodes && c < i + 9 && (cgraph->nodes[c]->op == GGML_OP_RESHAPE || cgraph->nodes[c]->op == GGML_OP_VIEW)) {
        ++c;
    }
    if (c < cgraph->n_nodes) {
        const ggml_tensor * t = cgraph->nodes[c];
        if (t->op == GGML_OP_CPY && t->type == GGML_TYPE_BF16 && t->src[0] != nullptr &&
            (t->src[0] == mul || t->src[0]->view_src == mul)) {
            return c;
        }
    }
    return i + 2;
}

// node i is DSV4_HC_POST (HC_POST_NORM, and HC_PRE_XN too if it applies) or RMS_NORM (HC_PRE_XN only).
// Returns the number of extra nodes consumed, or -1.
static int ggml_cuda_fuse_hc_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    const bool f_post = ggml_cuda_hc_post_norm_enabled();
    const bool f_xn   = ggml_cuda_hc_pre_xn_enabled();
    if (!f_post && !f_xn) {
        return -1;
    }
    const ggml_tensor * node  = cgraph->nodes[i];
    const ggml_tensor * hpost = nullptr;
    int n = i;
    if (node->op == GGML_OP_DSV4_HC_POST) {
        if (!f_post) {
            return -1;
        }
        hpost = node;
        n     = i + 1;
    } else if (node->op != GGML_OP_RMS_NORM || !f_xn) {
        return -1;
    }
    if (n + 1 >= cgraph->n_nodes) {
        return -1;
    }
    ggml_tensor * norm = cgraph->nodes[n];
    if (norm->op != GGML_OP_RMS_NORM || (hpost != nullptr && norm->src[0] != hpost) ||
        !ggml_cuda_can_fuse(cgraph, n, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return -1;
    }
    if (!ctx.stream_context().concurrent_events.empty()) {
        return -1;
    }
    ggml_tensor *       mul   = cgraph->nodes[n + 1];
    const ggml_tensor * x     = norm->src[0];
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (!ggml_is_contiguous(mul) || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        gamma->type != GGML_TYPE_F32 || gamma->nb[0] != sizeof(float) || gamma->ne[0] != x->ne[0] ||
        x->ne[0] > 4*1024 || x->ne[1] > INT_MAX || x->ne[2] > 65535 || x->ne[3] > 65535) {
        return -1;
    }
    if (hpost != nullptr) {
        const ggml_tensor * hx  = hpost->src[0];
        const ggml_tensor * res = hpost->src[1];
        const ggml_tensor * pw  = hpost->src[2];
        if (hpost->src[3] != nullptr || hpost->type != GGML_TYPE_F32 || hx->type != GGML_TYPE_F32 ||
            res->type != GGML_TYPE_F32 || pw->type != GGML_TYPE_F32 || hpost->ne[3] != 1 ||
            hpost->ne[0] != hx->ne[0] || hpost->ne[1] != res->ne[1] || hpost->ne[2] != hx->ne[1] ||
            (hpost->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return -1;
        }
    }

    // the NORM_CAST tail, if the graph has it
    ggml_tensor * cpy = nullptr;
    int c = n + 2;
    while (c < cgraph->n_nodes && c < n + 8 && (cgraph->nodes[c]->op == GGML_OP_RESHAPE || cgraph->nodes[c]->op == GGML_OP_VIEW)) {
        ++c;
    }
    if (c < cgraph->n_nodes) {
        ggml_tensor *       t   = cgraph->nodes[c];
        const ggml_tensor * src = t->src[0];
        if (t->op == GGML_OP_CPY && t->type == GGML_TYPE_BF16 && ggml_is_contiguous(t) && t->buffer != nullptr &&
            (t->flags & GGML_TENSOR_FLAG_COMPUTE) && src != nullptr && src->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(src) && (src == mul || (src->view_src == mul && src->view_offs == 0)) &&
            ggml_nelements(t) == ggml_nelements(mul)) {
            cpy = t;
        }
    }
    if (hpost == nullptr && cpy == nullptr) {
        return -1; // HC_PRE_XN needs the BF16 copy
    }

    // the outputs (xn or its scales, the BF16 copy, the hc_post output) must not overlap each other or any input. One
    // overlap is allowed: xn or the hc_post output sitting exactly on the hc_post residual (same address and layout),
    // which the allocator does when the hc_post was the residual's last reader; each block reads its own residual row
    // before it writes the same row of the output (dsv4_hc_post_norm_f32), so no block reads what another wrote.
    const ggml_tensor * res = hpost != nullptr ? hpost->src[1] : nullptr;
    const auto on_residual = [&](const ggml_tensor * out, const ggml_tensor * in) {
        return in == res && out != cpy && out->data == in->data && ggml_are_same_layout(out, in);
    };
    std::array<const ggml_tensor *, 4> ins  = { x, gamma, nullptr, nullptr };
    std::array<const ggml_tensor *, 3> outs = { mul, cpy, hpost };
    if (hpost != nullptr) {
        ins = { hpost->src[0], hpost->src[1], hpost->src[2], gamma };
    }
    for (size_t a = 0; a < outs.size(); ++a) {
        if (outs[a] == nullptr) {
            continue;
        }
        for (const ggml_tensor * in : ins) {
            if (in != nullptr && ggml_cuda_overlaps(outs[a], in) && !on_residual(outs[a], in)) {
                return -1;
            }
        }
        for (size_t b = a + 1; b < outs.size(); ++b) {
            if (outs[b] != nullptr && ggml_cuda_overlaps(outs[a], outs[b])) {
                return -1;
            }
        }
    }

    const int pre_idx = f_xn && cpy != nullptr ? ggml_cuda_hc_pre_xn_match(cgraph, n, x, gamma, mul, cpy) : -1;
    if (hpost == nullptr && pre_idx < 0) {
        return -1;
    }
    float * row_scale = pre_idx >= 0 ? (float *) mul->data : nullptr;

    ggml_cuda_op_dsv4_hc_post_norm(ctx, hpost, norm, mul, cpy ? (nv_bfloat16 *) cpy->data : nullptr, row_scale);

    if (hpost != nullptr) {
        g_hc_post_norm_count++;
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: GGML_CUDA_HC_POST_NORM: hc_post+rms_norm+mul%s fused (%s)\n", __func__,
                          cpy ? "+cpy(bf16)" : "", mul->name);
        }
    }
    if (pre_idx >= 0) {
        g_hc_pre_xn_pending.push_back({ cgraph->nodes[pre_idx], x, gamma, row_scale });
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: GGML_CUDA_HC_PRE_XN: %s rebuilds xn from the norm input, no f32 xn (%s)\n", __func__,
                          cgraph->nodes[pre_idx]->name, mul->name);
        }
    }
    return (cpy != nullptr ? c : n + 1) - i;
}

// [HCPC] GGML_CUDA_HC_POST_CPY=1 (opt-in): DSV4_HC_POST (identity comb) immediately followed by a CPY of its whole
// output into another f32 tensor of the same shape. This is Flash-Next's layer-major (B1) prefill handing the hidden
// state to the next layer range: the last hc_combine of a layer graph is copied into b1_carry. The hc_post kernel
// writes straight into the CPY destination and the copy (read 503 MB, write 503 MB at a 12,288-token ubatch) does not
// run. The CPY must be HC_POST's only consumer and HC_POST must not be a graph output (ggml_can_fuse_subgraph), so
// nothing else ever reads the skipped buffer. Same kernel, same arithmetic: bit-identical. The destination may be the
// residual input itself (phase-3 combine into b1_carry) only when the layouts match exactly: without comb each output
// element reads only the same element of the residual, from the same thread, before writing it. Disjoint from
// HC_POST_NORM (hc_post -> RMS_NORM) and HC_POST_DOWN (hc_post -> HC_DOWN): each matches a different next node.
static bool ggml_cuda_hc_post_cpy_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_HC_POST_CPY");
        return e == nullptr || atoi(e) != 0; // PFMERGE: on by default, =0 turns it off
    }();
    return enabled;
}

static std::atomic<int64_t> g_hc_post_cpy_count{0};

static int ggml_cuda_fuse_hc_post_cpy(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_hc_post_cpy_enabled() || i + 1 >= cgraph->n_nodes) {
        return -1;
    }
    ggml_tensor * post = cgraph->nodes[i];
    ggml_tensor * cpy  = cgraph->nodes[i + 1];
    if (post->op != GGML_OP_DSV4_HC_POST || post->src[3] != nullptr || post->type != GGML_TYPE_F32 ||
        cpy->op != GGML_OP_CPY || cpy->src[0] != post || cpy->type != GGML_TYPE_F32 || cpy->buffer == nullptr ||
        !ggml_are_same_shape(cpy, post) || !ggml_is_contiguous(cpy) || !ggml_is_contiguous(post)) {
        return -1;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_DSV4_HC_POST, GGML_OP_CPY }, { i + 1 })) {
        return -1;
    }
    const ggml_tensor * x        = post->src[0];
    const ggml_tensor * residual = post->src[1];
    const ggml_tensor * w        = post->src[2];
    if (ggml_cuda_overlaps(cpy, x) || ggml_cuda_overlaps(cpy, w)) {
        return -1;
    }
    if (ggml_cuda_overlaps(cpy, residual)) {
        const bool same_layout = residual->data == cpy->data && residual->type == GGML_TYPE_F32 &&
            ggml_are_same_shape(residual, cpy) && ggml_are_same_stride(residual, cpy);
        if (!same_layout) {
            return -1;
        }
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_CUDA_HC_POST_CPY: hc_post+cpy fused (%s -> %s)\n", __func__, post->name, cpy->name);
    }
    ggml_cuda_op_dsv4_hc_post(ctx, post, cpy);
    g_hc_post_cpy_count++;
    return 1;
}

// [HCGP] GGML_CUDA_HC_GATE_PRE=1 (opt-in): the hyper-connection mixer's gate GEMM (MUL_MAT of a BF16 [K, hc*n_embd]
// weight by f32 lo) and the gated DSV4_HC_PRE that reads it run as one kernel (hc-gate-pre.cu): the f32 gate
// (503 MB at a 12,288-token ubatch) is never written or read back. Taken only when, in this graph, every use of the
// MUL_MAT output (counted against the graph's use counts, which include other backend splits) is a contiguous
// RESHAPE/VIEW alias at offset 0 or src[1] of that one HC_PRE; the nodes between them run nothing (views); the gate is
// not a graph output; from 64 tokens up. When GGML_CUDA_HC_PRE_XN queued this HC_PRE (its norm wrote no f32 xn), the
// fused kernel takes over that queue entry and rebuilds xn from the norm input as dsv4_hc_pre_xn_f32 does; if it
// cannot index those inputs it declines, and the queued HC_PRE_XN launch runs at the HC_PRE node as before.
// Valid-math: only the order of the f32 accumulation over K differs from cuBLAS. Returns the extra nodes consumed, or -1.
static bool ggml_cuda_hc_gate_pre_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_HC_GATE_PRE");
        return e == nullptr || atoi(e) != 0; // PFMERGE: on by default, =0 turns it off
    }();
    return enabled;
}

// fusions taken (all contexts; test-backend-ops reads the advance through ggml_backend_cuda_fusion_count)
static std::atomic<int64_t> g_hc_gate_pre_count{0};
static std::atomic<int64_t> g_hc_gate_pre_xn_count{0};

static int ggml_cuda_fuse_hc_gate_pre(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_hc_gate_pre_enabled() || !ctx.stream_context().concurrent_events.empty()) {
        return -1;
    }
    const ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_BF16 || mm->src[1]->type != GGML_TYPE_F32 ||
        mm->type != GGML_TYPE_F32 || mm->ne[1] < 64 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        ggml_get_op_params_i32(mm, 1) != 0 || mm->src[0]->buffer == nullptr || !ggml_backend_buffer_is_cuda(mm->src[0]->buffer)) {
        return -1;
    }
    std::vector<const ggml_tensor *> alias     = { mm };
    std::vector<int>                 alias_use = { 0 };
    const auto alias_of = [&](const ggml_tensor * t) -> int {
        for (size_t k = 0; k < alias.size(); ++k) {
            if (alias[k] == t) {
                return (int) k;
            }
        }
        return -1;
    };
    int hc_pre_idx = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 16; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        int n_alias_src = 0;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const int a = node->src[k] ? alias_of(node->src[k]) : -1;
            if (a >= 0) {
                alias_use[a]++;
                n_alias_src++;
            }
        }
        if (n_alias_src == 0) {
            if (ggml_op_is_empty(node->op)) {
                continue;
            }
            return -1;
        }
        if ((node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW) && n_alias_src == 1 && node->view_src == mm &&
            node->view_offs == 0 && ggml_is_contiguous(node) && ggml_nelements(node) == ggml_nelements(mm) &&
            !(node->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            alias.push_back(node);
            alias_use.push_back(0);
            continue;
        }
        if (node->op == GGML_OP_DSV4_HC_PRE && n_alias_src == 1 && node->src[1] != nullptr && alias_of(node->src[1]) >= 0 &&
            ggml_get_op_params_i32(node, 1) != 0 && ggml_is_contiguous(node->src[1]) && node->src[0] != nullptr &&
            ggml_are_same_shape(node->src[0], node->src[1])) {
            hc_pre_idx = j;
        }
        break;
    }
    if (hc_pre_idx < 0) {
        return -1;
    }
    for (size_t k = 0; k < alias.size(); ++k) {
        if (alias_use[k] != ggml_cuda_graph_use_count(cgraph, alias[k])) {
            return -1;
        }
    }
    ggml_tensor * hc_pre = cgraph->nodes[hc_pre_idx];
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_hc_gate_pre_supported(mm, hc_pre, cc)) {
        static bool logged_reject = false;
        if (!logged_reject) {
            logged_reject = true;
            GGML_LOG_INFO("%s: GGML_CUDA_HC_GATE_PRE: %s -> %s matched but unsupported shape/layout\n", __func__, mm->name, hc_pre->name);
        }
        return -1;
    }
    // [HCPN] an HC_PRE_XN entry for this HC_PRE: its xn was never written, rebuild it from the norm input
    int xn_rec = -1;
    for (size_t k = 0; k < g_hc_pre_xn_pending.size(); ++k) {
        if (g_hc_pre_xn_pending[k].hc_pre == hc_pre) {
            xn_rec = (int) k;
            break;
        }
    }
    const ggml_tensor * xr    = nullptr;
    const float       * rs    = nullptr;
    const ggml_tensor * gamma = nullptr;
    if (xn_rec >= 0) {
        const ggml_cuda_hc_pre_xn_rec rec = g_hc_pre_xn_pending[xn_rec];
        if (!ggml_cuda_hc_gate_pre_xn_supported(rec.x, rec.gamma, hc_pre)) {
            static bool logged_xn = false;
            if (!logged_xn) {
                logged_xn = true;
                GGML_LOG_INFO("%s: GGML_CUDA_HC_GATE_PRE: %s has an HC_PRE_XN rebuild it cannot index; left to HC_PRE_XN\n", __func__, hc_pre->name);
            }
            return -1;
        }
        xr    = rec.x;
        rs    = rec.row_scale;
        gamma = rec.gamma;
        g_hc_pre_xn_pending.erase(g_hc_pre_xn_pending.begin() + xn_rec);
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: GGML_CUDA_HC_GATE_PRE: %s + %s fused (%d extra nodes, %s xn)\n", __func__, mm->name, hc_pre->name,
                hc_pre_idx - i, xr ? "rebuilt (HC_PRE_XN)" : "f32");
    }
    ggml_cuda_op_hc_gate_pre(ctx, mm, hc_pre, xr, rs, gamma);
    g_hc_gate_pre_count++;
    if (xr != nullptr) {
        g_hc_gate_pre_xn_count++;
        g_hc_pre_xn_count++; // the HC_PRE_XN rebuild still happened, inside the fused kernel
    }
    return hc_pre_idx - i;
}

// try and fuse nodes and return the number of nodes to skip
// nodes [i, i+4] = RMS_NORM, MUL, RMS_NORM, MUL, CONCAT(dim 0) over a single row, with the two
// MULs as the concat's only consumers of the norms. Returns the extra node count consumed, or -1.
static int ggml_cuda_fuse_norm_pair_concat(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i) {
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_CONCAT }, { i + 4 })) {
        return -1;
    }
    if (!ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) ||
        !ggml_cuda_can_fuse(cgraph, i + 2, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        return -1;
    }

    ggml_tensor * norm_a = cgraph->nodes[i];
    ggml_tensor * mul_a  = cgraph->nodes[i + 1];
    ggml_tensor * norm_b = cgraph->nodes[i + 2];
    ggml_tensor * mul_b  = cgraph->nodes[i + 3];
    ggml_tensor * concat = cgraph->nodes[i + 4];

    if (ggml_get_op_params_i32(concat, 0) != 0 || concat->type != GGML_TYPE_F32 || !ggml_is_contiguous(concat) ||
        ggml_nrows(concat) != 1) {
        return -1;
    }
    const bool a_first = concat->src[0] == mul_a && concat->src[1] == mul_b;
    const bool b_first = concat->src[0] == mul_b && concat->src[1] == mul_a;
    if (!a_first && !b_first) {
        return -1;
    }
    for (const ggml_tensor * m : { mul_a, mul_b }) {
        if (!ggml_is_contiguous(m) || ggml_nrows(m) != 1) {
            return -1;
        }
    }
    if (concat->src[0]->ne[0] + concat->src[1]->ne[0] != concat->ne[0]) {
        return -1;
    }

    // the fused kernels write the concat output while later inputs are still to be read
    const char * c0 = (const char *) concat->data;
    const char * c1 = c0 + ggml_nbytes(concat);
    for (const ggml_tensor * n : { norm_a, mul_a, norm_b, mul_b }) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (src == nullptr || src == norm_a || src == norm_b) {
                continue;
            }
            const char * s0 = (const char *) src->data;
            const char * s1 = s0 + ggml_nbytes(src);
            if (s0 < c1 && c0 < s1) {
                return -1;
            }
        }
    }

    float * dst0 = (float *) concat->data;
    float * dst_a = a_first ? dst0 : dst0 + mul_b->ne[0];
    float * dst_b = a_first ? dst0 + mul_a->ne[0] : dst0;
    ggml_cuda_op_rms_norm_fused(ctx, norm_a, mul_a, dst_a);
    ggml_cuda_op_rms_norm_fused(ctx, norm_b, mul_b, dst_b);
    ctx.fusion_stats.norm_pair_concat++;
    return 4;
}

// [#46] Weight type of the first MUL_MAT that consumes act, when that MUL_MAT will quantize act through the MMVQ
// shared-quantize cache (ggml_cuda_mul_mat -> ggml_cuda_mul_mat_vec_q with the plain activation), else GGML_TYPE_COUNT.
// The routing answer is ggml_cuda_mul_mat_route, the function ggml_cuda_mul_mat dispatches on (ggml-cuda.cu:2154), so
// it cannot drift. The three checks ahead of it are the branches ggml_cuda_mul_mat takes before the route
// (ggml-cuda.cu:2025-2147): ConvRot weights always run on a rotated pool copy of src1 (never the cached plain
// activation), EXL3 never reaches MMVQ, and a Hadamard hint is answered "no" without trying ggml_cuda_op_fwht (its src0
// is the Hadamard matrix, never an MMVQ type). The fused MMVQ launches in ggml_cuda_try_fuse
// (ggml_cuda_should_fuse_mul_mat_vec_q, ncols_dst == 1) quantize the same plain src1 through the same cache. A wrong
// answer only wastes the prefill: the consumer checks the full cache key (tensor, data, epoch, size, layout, weight
// type) itself (mmvq.cu:2286).
static ggml_type ggml_cuda_add_rms_q8_consumer_type(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
                                                    const int i_act) {
    const ggml_tensor * act = cgraph->nodes[i_act];
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    for (int j = i_act + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op != GGML_OP_MUL_MAT || node->src[1] != act) {
            continue;
        }
        const ggml_tensor * w = node->src[0];
        const bool rotated = w->type == GGML_TYPE_Q8_CR || w->type == GGML_TYPE_Q5_CR || w->type == GGML_TYPE_Q6_CR;
        if (rotated || w->buffer == nullptr || ggml_exl3_bits(w->type) != 0 || ggml_ai4_rate(w->type) != 0 || ggml_ait_rate(w->type) != 0 || (w->type == GGML_TYPE_AIF25_U || w->type == GGML_TYPE_AIF25_U2 || w->type == GGML_TYPE_AIF175_U2 || w->type == GGML_TYPE_AIF25_U2_512) ||
                ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
                ggml_cuda_mul_mat_route(w, act, node, cc, warp_size) != GGML_CUDA_MM_ROUTE_MMVQ) {
            return GGML_TYPE_COUNT;
        }
        if (w->type == GGML_TYPE_Q8_0 &&
                (ggml_cuda_nk_dense_tc_takes_rows(w->ne[1]) || ggml_cuda_q8a16_enabled())) {
            return GGML_TYPE_COUNT; // NK_DENSE_TC / Q8A16 reads the f32 activation directly
        }
        return w->type;
    }
    return GGML_TYPE_COUNT;
}

// fork: a producer may hand one swizzled D4 activation to its immediate MMQ consumer.
static constexpr int GGML_CUDA_MMQ_PREFILL_D4_SWIZZLED = 1;

char * ggml_cuda_mmq_prefill_q8_lookup(ggml_backend_cuda_context & ctx, const ggml_tensor * src1,
                                       const ggml_tensor * consumer, int64_t ne10_padded) {
    auto & e = ctx.mmq_prefill_cache;
    if (ctx.curr_stream_no != 0 || e.epoch != ctx.graph_epoch || e.dev != ctx.device ||
            e.src1 != src1 || e.data != src1->data || e.consumer != consumer ||
            e.ne10_padded != ne10_padded || e.layout != GGML_CUDA_MMQ_PREFILL_D4_SWIZZLED || e.stream != ctx.stream()) {
        return nullptr;
    }
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (e.ne[d] != src1->ne[d] || e.nb[d] != src1->nb[d]) {
            return nullptr;
        }
    }
    e.epoch = 0;
    ctx.fusion_stats.mmq_prefill_q8_hits++;
    return e.ptr;
}

static bool ggml_cuda_try_rms_norm_mmq(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * mmq = getenv("GGML_CUDA_MMQ_PREFILL");
        const char * q8  = getenv("GGML_CUDA_MMQ_PREFILL_Q8");
        return mmq != nullptr && strcmp(mmq, "1") == 0 && q8 != nullptr && strcmp(q8, "1") == 0;
    }();
    if (!enabled || i + 2 >= cgraph->n_nodes || ctx.curr_stream_no != 0 ||
            !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (cc != 800 && cc != 860) {
        return false;
    }
    ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * mm   = cgraph->nodes[i + 2];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != mul || mm->src[0] == nullptr ||
            (mm->src[0]->type != GGML_TYPE_IQ4_XS && mm->src[0]->type != GGML_TYPE_Q5_0)) {
        return false;
    }
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * x = norm->src[0];
    if (gamma == nullptr || x == nullptr || mul->ne[0] <= 0 || mul->ne[0] % 256 != 0 ||
            mul->ne[0] > std::numeric_limits<int>::max() - MATRIX_ROW_PADDING - 1024 || mul->ne[1] < 256 ||
            mul->ne[1] > std::numeric_limits<int>::max() || gamma->ne[0] != mul->ne[0] ||
            ggml_nrows(gamma) != 1 || !ggml_are_same_shape(x, mul) || !ggml_are_same_shape(norm, mul) ||
            mm->src[0]->ne[0] != mul->ne[0] || mm->src[0]->ne[1] > std::numeric_limits<int>::max()) {
        return false;
    }
    const ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), ctx.device);
    const ggml_tensor * tensors[] = { x, gamma, norm, mul, mm, mm->src[0] };
    for (const ggml_tensor * t : tensors) {
        if ((t != mm->src[0] && t->type != GGML_TYPE_F32) || !ggml_is_contiguous(t) || t->ne[2] != 1 ||
                t->ne[3] != 1 || t->buffer == nullptr || !ggml_backend_buft_is_cuda(t->buffer->buft) ||
                t->buffer->buft->device != dev) {
            return false;
        }
    }
    const ggml_tensor * w = mm->src[0];
    if (ggml_cuda_mul_mat_route(w, mul, mm, cc, ggml_cuda_info().devices[ctx.device].warp_size) != GGML_CUDA_MM_ROUTE_MMQ) {
        return false;
    }
    mmq_args args{};
    args.x = (const char *) w->data;
    args.type_x = w->type;
    args.dst = (float *) mm->data;
    args.ncols_x = mul->ne[0];
    args.nrows_x = w->ne[1];
    args.ncols_dst = args.ncols_y = args.ncols_max = mul->ne[1];
    args.stride_row_x = w->nb[1]/ggml_type_size(w->type);
    args.nrows_dst = mm->nb[1]/sizeof(float);
    args.nchannels_x = args.nchannels_y = args.nsamples_x = args.nsamples_y = 1;
    if (!ggml_cuda_should_use_mmq_prefill(args)) {
        return false;
    }
    const uintptr_t g0 = (uintptr_t) gamma->data;
    const uintptr_t m0 = (uintptr_t) mul->data;
    if ((g0 <= m0 && m0 - g0 < ggml_nbytes(gamma)) || (m0 < g0 && g0 - m0 < ggml_nbytes(mul))) {
        return false;
    }
    const uintptr_t x0 = (uintptr_t) x->data;
    if (x0 != m0 && ((x0 < m0 && m0 - x0 < ggml_nbytes(x)) || (m0 < x0 && x0 - m0 < ggml_nbytes(mul)))) {
        return false;
    }
    const int outputs[] = { i + 1 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, outputs, 1)) {
        return false;
    }
    const int64_t padded = GGML_PAD(mul->ne[0], MATRIX_ROW_PADDING);
    const size_t blocks = padded/QK8_1_MMQ;
    if ((size_t) mul->ne[1] > std::numeric_limits<size_t>::max()/sizeof(block_q8_1_mmq)/blocks) {
        return false;
    }
    const size_t bytes = blocks*mul->ne[1]*sizeof(block_q8_1_mmq);
    auto & e = ctx.mmq_prefill_cache;
    if (e.dev != ctx.device || e.cap < bytes) {
        if (e.ptr != nullptr) {
            e.retired.push_back({ e.ptr, e.cap, e.dev });
        }
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &e.ptr, bytes, ctx.device));
        e.cap = bytes;
        e.dev = ctx.device;
    }
    e.src1 = mul;
    e.consumer = mm;
    e.data = mul->data;
    e.epoch = ctx.graph_epoch;
    memcpy(e.ne, mul->ne, sizeof(e.ne));
    memcpy(e.nb, mul->nb, sizeof(e.nb));
    e.ne10_padded = padded;
    e.layout = GGML_CUDA_MMQ_PREFILL_D4_SWIZZLED;
    e.stream = ctx.stream();
    ggml_cuda_op_rms_norm_mmq_fused(ctx, norm, mul, e.ptr, padded);
    ctx.fusion_stats.mmq_prefill_q8++;
    return true;
}

// [#46] ADD -> RMS_NORM -> MUL(gamma) at nodes i..i+2 (the pre-norm residual of every layer): one kernel writes the
// residual sum and the normed activation, and prefills the MMVQ q8_1 cache for the first consumer. Opt-in with
// GGML_CUDA_ADD_RMS_Q8=1 (bit-identical to the unfused path, see tests/test-add-rms-q8.cpp). Returns nodes to skip.
static bool ggml_cuda_add_rms_q8_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_ADD_RMS_Q8");
        return e != nullptr && atoi(e) != 0;
    }();
    return enabled;
}

static int ggml_cuda_try_add_rms_norm_mul(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    if (!ggml_cuda_add_rms_q8_enabled() || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[i];
    ggml_tensor * rms = cgraph->nodes[i + 1];
    ggml_tensor * mul = cgraph->nodes[i + 2];
    if (add->op != GGML_OP_ADD || rms->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || rms->src[0] != add) {
        return 0;
    }
    const ggml_tensor * gamma = mul->src[0] == rms ? mul->src[1] : mul->src[1] == rms ? mul->src[0] : nullptr;
    const ggml_tensor * a     = add->src[0];
    const ggml_tensor * b     = add->src[1];
    if (gamma == nullptr || a == nullptr || b == nullptr) {
        return 0;
    }
    for (const ggml_tensor * t : { a, b, (const ggml_tensor *) add, (const ggml_tensor *) rms, (const ggml_tensor *) mul, gamma }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return 0;
        }
    }
    if (!ggml_are_same_shape(a, add) || !ggml_are_same_shape(b, add) || !ggml_are_same_shape(mul, add) ||
            gamma->ne[0] != add->ne[0] || ggml_nrows(gamma) != 1 || add->ne[0] > std::numeric_limits<int>::max()) {
        return 0;
    }
    // the add output is the residual (a second use), the rms_norm output is elided
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, { i, i + 2 })) {
        return 0;
    }
    // outputs may alias an input only exactly (see add_rms_norm_mul_f32), and never each other
    const auto disjoint_or_same = [](const ggml_tensor * x, const ggml_tensor * y, const bool same_ok) {
        const char * x0 = (const char *) x->data;
        const char * y0 = (const char *) y->data;
        const char * x1 = x0 + ggml_nbytes(x);
        const char * y1 = y0 + ggml_nbytes(y);
        return x1 <= y0 || y1 <= x0 || (same_ok && x0 == y0 && x1 == y1);
    };
    if (!disjoint_or_same(add, mul, false) || !disjoint_or_same(add, gamma, false) || !disjoint_or_same(mul, gamma, false) ||
            !disjoint_or_same(add, a, true) || !disjoint_or_same(add, b, true) ||
            !disjoint_or_same(mul, a, true) || !disjoint_or_same(mul, b, true)) {
        return 0;
    }

    void *    q8      = nullptr;
    ggml_type q8_type = GGML_TYPE_COUNT;
    const ggml_type consumer = ggml_cuda_add_rms_q8_consumer_type(ctx, cgraph, i + 2);
    if (consumer != GGML_TYPE_COUNT) {
        const int64_t ne10_padded = GGML_PAD(mul->ne[0], MATRIX_ROW_PADDING);
        const size_t  q8_bytes    = mul->ne[3]*mul->ne[2] * mul->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
        if (ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
            q8      = ggml_cuda_q8_cache_claim(ctx, mul, consumer, q8_bytes, ne10_padded);
            q8_type = consumer;
            ctx.fusion_stats.add_rms_q8++;
        }
    }
    ggml_cuda_op_add_rms_norm_mul(ctx, add, rms, mul, q8, q8_type);
    ctx.fusion_stats.add_rms++;
    return 2;
}

// [#74] EXL3 FFN: MUL_MAT gate/up (either order) at i, i+1, GLU SWIGLU split at i+2, MUL_MAT down at i+3 reading the
// GLU. The gate/up outputs and the GLU output are elided; one bridge kernel replaces both glue_outs, the SwiGLU and the
// down projection's glue_in. On by default (measured 2026-09-25 on 4.0 bpw: -0.3% per round, identical output);
// GGML_CUDA_EXL3_FFN_BRIDGE=0 or GGML_CUDA_DISABLE_FUSION=1 turn it off (see tests/test-exl3-ffn-bridge.cpp). Returns
// nodes to skip.
static bool ggml_cuda_exl3_ffn_bridge_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_EXL3_FFN_BRIDGE");
        return e == nullptr || atoi(e) != 0;
    }();
    return enabled;
}

static int ggml_cuda_try_exl3_ffn_bridge(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    if (!ggml_cuda_exl3_ffn_bridge_enabled() || i + 3 >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * a    = cgraph->nodes[i];
    ggml_tensor * b    = cgraph->nodes[i + 1];
    ggml_tensor * glu  = cgraph->nodes[i + 2];
    ggml_tensor * down = cgraph->nodes[i + 3];
    if (a->op != GGML_OP_MUL_MAT || b->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU || down->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] == nullptr || down->src[1] != glu) {
        return 0;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!((gate == a && up == b) || (gate == b && up == a))) {
        return 0;
    }
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_are_same_shape(gate, up) ||
            !ggml_are_same_shape(glu, gate)) {
        return 0;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { i + 3 })) {
        return 0;
    }
    if (!ggml_cuda_exl3_ffn_bridge(ctx, gate, up, down)) {
        return 0;
    }
    ctx.fusion_stats.exl3_ffn_bridge++;
    return 3;
}

// [#136] EXL3 glue folding, default on, GGML_CUDA_EXL3_GLUE_FOLD=0 turns it off (bit-identical; see ggml_cuda_exl3_glue_fold_enabled and
// tests/test-exl3-glue-fold.cpp). At node i:
//   [RMS_NORM, MUL(gamma)] -> EXL3 linear j: the norm kernel also writes the linear's glued fp16 input;
//   linear j = MUL_MAT [gate|up], GLU swiglu (single source), MUL_MAT down: the bridge on the two column halves;
//   linear j = MUL_MAT gate, MUL_MAT up, GLU swiglu_split, MUL_MAT down (#74 bridge, gate first when the norm folded);
//   the last linear -> ADD(residual): its glue_out adds the residual.
// Returns nodes to skip.

// the ADD at node k + 1 that adds a same-shape f32 residual to the EXL3 linear at node k, or null
static ggml_tensor * ggml_cuda_exl3_fold_res_add(ggml_cgraph * cgraph, const int k, const float ** res) {
    if (k + 1 >= cgraph->n_nodes) {
        return nullptr;
    }
    ggml_tensor * mm  = cgraph->nodes[k];
    ggml_tensor * add = cgraph->nodes[k + 1];
    if (add->op != GGML_OP_ADD) {
        return nullptr;
    }
    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[1] == mm ? add->src[0] : nullptr;
    if (other == nullptr || other == mm || other->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(other) || !ggml_is_contiguous(add) || !ggml_are_same_shape(other, mm) ||
            !ggml_are_same_shape(add, mm)) {
        return nullptr;
    }
    // the residual may be the ADD's output exactly (in place), not a partial overlap
    const char * a0 = (const char *) add->data;
    const char * r0 = (const char *) other->data;
    const size_t nb = ggml_nbytes(add);
    if (!(a0 + nb <= r0 || r0 + nb <= a0 || a0 == r0)) {
        return nullptr;
    }
    *res = (const float *) other->data;
    return add;
}

static bool ggml_cuda_exl3_ffn_bridge_enabled();

static int ggml_cuda_try_exl3_glue_fold(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    if (!ggml_cuda_exl3_glue_fold_enabled()) {
        return 0;
    }
    ggml_tensor * node = cgraph->nodes[i];
    const int n = cgraph->n_nodes;
    int j = i;
    ggml_cuda_pool_alloc<half> xh_buf(ctx.pool());
    const half * xh = nullptr;

    if (node->op == GGML_OP_RMS_NORM) {
        if (i + 2 >= n) {
            return 0;
        }
        ggml_tensor * mul = cgraph->nodes[i + 1];
        ggml_tensor * mm  = cgraph->nodes[i + 2];
        if (mul->op != GGML_OP_MUL || !ggml_cuda_exl3_fold_ok(mm) || mm->src[1] != mul) {
            return 0;
        }
        const ggml_tensor * gamma = mul->src[0] == node ? mul->src[1] : mul->src[1] == node ? mul->src[0] : nullptr;
        const ggml_tensor * x     = node->src[0];
        if (gamma == nullptr || gamma == node || x->type != GGML_TYPE_F32 || node->type != GGML_TYPE_F32 ||
                mul->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) ||
                !ggml_is_contiguous(mul) || !ggml_is_contiguous(gamma) || !ggml_are_same_shape(x, mul) ||
                gamma->ne[0] != x->ne[0] || ggml_nrows(gamma) != 1 || x->ne[0] != mm->src[0]->ne[0] || x->ne[0] % 128 != 0) {
            return 0;
        }
        if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, { i + 1 })) {
            return 0;
        }
        float eps = 0.0f;
        memcpy(&eps, node->op_params, sizeof(float));
        const int K = (int) x->ne[0];
        const int nrows = (int) ggml_nrows(x);
        xh = xh_buf.alloc((size_t) nrows * K);
        ggml_cuda_exl3_rms_norm_mul_glue((const float *) x->data, (const float *) gamma->data, (float *) mul->data,
                                         (const float *) mm->src[2]->data, xh_buf.get(), K, nrows, eps,
                                         ggml_cuda_exl3_x_scale(), ctx.stream());
        ctx.fusion_stats.exl3_fold_norm++;
        j = i + 2;
    } else if (!ggml_cuda_exl3_fold_ok(node)) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[j];

    // fused [gate | up] -> swiglu -> down (-> residual ADD)
    if (j + 2 < n) {
        ggml_tensor * glu  = cgraph->nodes[j + 1];
        ggml_tensor * down = cgraph->nodes[j + 2];
        if (glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->src[0] == mm && glu->src[1] == nullptr &&
                glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && down->op == GGML_OP_MUL_MAT && down->src[1] == glu &&
                ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { j + 2 })) {
            const float * res = nullptr;
            ggml_tensor * add = ggml_cuda_exl3_fold_res_add(cgraph, j + 2, &res);
            if (add != nullptr && !ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_ADD }, { j + 3 })) {
                add = nullptr;
                res = nullptr;
            }
            if (ggml_cuda_exl3_ffn_bridge_gu(ctx, mm, glu, down, xh, res, add ? (float *) add->data : nullptr)) {
                ctx.fusion_stats.exl3_fold_gu++;
                ctx.fusion_stats.exl3_fold_add += add != nullptr;
                return (j - i) + 2 + (add != nullptr);
            }
        }
    }

    // separate gate, up -> swiglu_split -> down (#74), with the norm-glued input only for the gate in front
    if (ggml_cuda_exl3_ffn_bridge_enabled() && j + 3 < n) {
        ggml_tensor * b    = cgraph->nodes[j + 1];
        ggml_tensor * glu  = cgraph->nodes[j + 2];
        ggml_tensor * down = cgraph->nodes[j + 3];
        if (b->op == GGML_OP_MUL_MAT && glu->op == GGML_OP_GLU && down->op == GGML_OP_MUL_MAT &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->src[1] != nullptr && down->src[1] == glu &&
                ((glu->src[0] == mm && glu->src[1] == b) || (xh == nullptr && glu->src[0] == b && glu->src[1] == mm)) &&
                glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu) && ggml_are_same_shape(glu->src[0], glu->src[1]) &&
                ggml_are_same_shape(glu, glu->src[0]) &&
                ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT }, { j + 3 })) {
            const float * res = nullptr;
            ggml_tensor * add = ggml_cuda_exl3_fold_res_add(cgraph, j + 3, &res);
            if (add != nullptr && !ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU, GGML_OP_MUL_MAT, GGML_OP_ADD }, { j + 4 })) {
                add = nullptr;
                res = nullptr;
            }
            if (ggml_cuda_exl3_ffn_bridge(ctx, glu->src[0], glu->src[1], down, xh, res, add ? (float *) add->data : nullptr)) {
                ctx.fusion_stats.exl3_ffn_bridge++;
                ctx.fusion_stats.exl3_fold_add += add != nullptr;
                return (j - i) + 3 + (add != nullptr);
            }
        }
    }

    // one linear (-> residual ADD)
    const float * res = nullptr;
    ggml_tensor * add = ggml_cuda_exl3_fold_res_add(cgraph, j, &res);
    if (add != nullptr && !ggml_can_fuse_subgraph(cgraph, j, { GGML_OP_MUL_MAT, GGML_OP_ADD }, { j + 1 })) {
        add = nullptr;
        res = nullptr;
    }
    if (xh == nullptr && add == nullptr) {
        return 0;
    }
    ggml_cuda_exl3_linear_fold(ctx, mm, xh, res, add ? (float *) add->data : nullptr);
    ctx.fusion_stats.exl3_fold_add += add != nullptr;
    return (j - i) + (add != nullptr);
}

// Reuse only prompt MMQ preparation. Both products remain graph outputs and
// retain their original MMQ dispatch, reduction partition, and write-back.
static bool ggml_cuda_try_mmq_pair(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_mmq_pair_enabled() || i + 1 >= cgraph->n_nodes ||
            !ctx.stream_context().concurrent_events.empty()) {
        return false;
    }
    ggml_tensor * a = cgraph->nodes[i];
    ggml_tensor * b = cgraph->nodes[i + 1];
    if ((a->op != GGML_OP_MUL_MAT && a->op != GGML_OP_MUL_MAT_ID) || b->op != a->op ||
            a->src[1] != b->src[1] || a->src[2] != b->src[2] ||
            ggml_cuda_moe_cache_device_supports(b, ctx.device)) {
        return false;
    }
    const bool with_ids = a->op == GGML_OP_MUL_MAT_ID;
    const int64_t tokens = a->src[1]->ne[with_ids ? 2 : 1];
    if (tokens < 128) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    const auto local = [&](const ggml_tensor * t) {
        return t && t->buffer && ggml_backend_buffer_is_cuda(t->buffer) &&
            static_cast<ggml_backend_cuda_buffer_context *>(t->buffer->context)->device == ctx.device;
    };
    const auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const uintptr_t xp = reinterpret_cast<uintptr_t>(x->data);
        const uintptr_t yp = reinterpret_cast<uintptr_t>(y->data);
        return xp < yp + ggml_nbytes(y) && yp < xp + ggml_nbytes(x);
    };
    for (ggml_tensor * dst : {a, b}) {
        if (!local(dst) || !local(dst->src[0]) || !local(dst->src[1]) || (with_ids && !local(dst->src[2]))) {
            return false;
        }
        const ggml_tensor * w = dst->src[0];
        // Moving a temporary weight's padding clear before the shared prepare
        // could touch another live tensor. Leave that case on its original path.
        if (ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(w) != ggml_backend_buffer_get_alloc_size(w->buffer, w)) {
            return false;
        }
        if (!with_ids) {
            if (ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
                    ggml_cuda_mul_mat_route(w, dst->src[1], dst, cc, warp_size) != GGML_CUDA_MM_ROUTE_MMQ) {
                return false;
            }
        } else if (!ggml_cuda_should_use_mmq(w->type, cc, tokens, w->ne[2])) {
            return false;
        }
        // Include leaf inputs, which the generic fusion range check omits.
        for (const ggml_tensor * product : {a, b}) {
            for (int s = 0; s < (with_ids ? 3 : 2); ++s) {
                if (overlaps(dst, product->src[s])) {
                    return false;
                }
            }
        }
    }
    const int outputs[] = {i, i + 1};
    if (overlaps(a, b) || !ggml_can_fuse_subgraph(cgraph, i, {a->op, a->op}, {i, i + 1}) ||
            !ggml_cuda_check_fusion_memory_ranges(cgraph, i, 2, outputs, 2)) {
        return false;
    }
    return ggml_cuda_mul_mat_q_pair(ctx, a, b);
}

// [GDNGATES] Match the gated-delta-net gate subgraph built by the Qwen3-Next style models:
//   MUL_MAT(W_alpha, y) [RESHAPE] ADD(dt) SOFTPLUS MUL(a) [RESHAPE...]   and   MUL_MAT(W_beta, y) [RESHAPE] SIGMOID [RESHAPE...]
// in either order, back to back, with the same y. Both chains run as one kernel (ggml_cuda_gdn_gates in hc-fused.cu),
// bit-identical to the unfused kernels. Opt-in: GGML_CUDA_GDN_GATES=1.
struct ggml_cuda_gdn_gates_chain {
    ggml_tensor * mm    = nullptr;
    ggml_tensor * out   = nullptr;   // SIGMOID (beta) or MUL (gate)
    ggml_tensor * bias  = nullptr;   // dt (gate chain only)
    ggml_tensor * scale = nullptr;   // a  (gate chain only)
    bool          is_beta = false;
    int           end   = 0;         // index after the chain, including trailing reshapes of out
};

static const char * ggml_cuda_gdn_gates_parse(const ggml_cgraph * cgraph, int i, ggml_cuda_gdn_gates_chain & c) {
    const int n = cgraph->n_nodes;
    if (i >= n || cgraph->nodes[i]->op != GGML_OP_MUL_MAT) {
        return "no mul_mat";
    }
    c = {};
    c.mm = cgraph->nodes[i];
    ggml_tensor * cur = c.mm;
    int j = i + 1;
    while (j < n && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == cur) {
        cur = cgraph->nodes[j++];
    }
    if (j >= n) {
        return "graph ends";
    }
    ggml_tensor * n0 = cgraph->nodes[j];
    if (n0->op == GGML_OP_UNARY && ggml_get_unary_op(n0) == GGML_UNARY_OP_SIGMOID && n0->src[0] == cur) {
        c.is_beta = true;
        c.out     = n0;
        j += 1;
    } else if (n0->op == GGML_OP_ADD && j + 2 < n) {
        ggml_tensor * sp  = cgraph->nodes[j + 1];
        ggml_tensor * mul = cgraph->nodes[j + 2];
        c.bias = n0->src[0] == cur ? n0->src[1] : (n0->src[1] == cur ? n0->src[0] : nullptr);
        if (c.bias == nullptr) {
            return "add does not read the matmul";
        }
        if (sp->op != GGML_OP_UNARY || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || sp->src[0] != n0) {
            return "add not followed by softplus";
        }
        if (mul->op != GGML_OP_MUL) {
            return "softplus not followed by mul";
        }
        c.scale = mul->src[0] == sp ? mul->src[1] : (mul->src[1] == sp ? mul->src[0] : nullptr);
        if (c.scale == nullptr) {
            return "mul does not read softplus";
        }
        c.out = mul;
        j += 3;
    } else {
        return "matmul not followed by sigmoid or add";
    }
    cur = c.out;
    while (j < n && cgraph->nodes[j]->op == GGML_OP_RESHAPE && cgraph->nodes[j]->src[0] == cur) {
        cur = cgraph->nodes[j++];
    }
    c.end = j;
    return nullptr;
}

static int ggml_cuda_try_fuse_gdn_gates(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_GDN_GATES"); return e == nullptr || atoi(e) != 0; }(); // default on (bitwise); =0 off
    if (!enabled) {
        return -1;
    }
    ggml_tensor * node = cgraph->nodes[i];
    if (node->op != GGML_OP_MUL_MAT || node->src[0]->type != GGML_TYPE_BF16 || node->src[1]->ne[1] > 8) {
        return -1;
    }
    const auto refuse = [](const char *) { return -1; };
    if (!ctx.stream_context().concurrent_events.empty()) {
        return refuse("concurrent streams");
    }
    ggml_cuda_gdn_gates_chain c0, c1;
    if (const char * why = ggml_cuda_gdn_gates_parse(cgraph, i, c0)) {
        return refuse(why);
    }
    if (const char * why = ggml_cuda_gdn_gates_parse(cgraph, c0.end, c1)) {
        return refuse(why);
    }
    if (c0.is_beta == c1.is_beta) {
        return refuse("two chains of the same kind");
    }
    if (c0.mm->src[1] != c1.mm->src[1]) {
        return refuse("chains read different inputs");
    }
    const ggml_cuda_gdn_gates_chain & ca = c0.is_beta ? c1 : c0;
    const ggml_cuda_gdn_gates_chain & cb = c0.is_beta ? c0 : c1;
    ggml_tensor * y = ca.mm->src[1];
    if (!ggml_cuda_gdn_gates_supported(ca.mm->src[0], cb.mm->src[0], y, ca.bias, ca.scale, ca.out, cb.out)) {
        return refuse("shapes or types");
    }
    if (ca.mm->ne[0] != ca.mm->src[0]->ne[1] || ca.mm->ne[1] != y->ne[1] || ca.bias->ne[0] != ca.mm->ne[0]) {
        return refuse("matmul shape");
    }
    const auto local = [&](const ggml_tensor * t) {
        return t->buffer && ggml_backend_buffer_is_cuda(t->buffer) &&
            static_cast<ggml_backend_cuda_buffer_context *>(t->buffer->context)->device == ctx.device;
    };
    for (const ggml_tensor * t : { (const ggml_tensor *) ca.mm->src[0], (const ggml_tensor *) cb.mm->src[0], (const ggml_tensor *) y,
                                   (const ggml_tensor *) ca.bias, (const ggml_tensor *) ca.scale, (const ggml_tensor *) ca.out,
                                   (const ggml_tensor *) cb.out }) {
        if (!local(t)) {
            return refuse("tensor not on this device");
        }
    }

    const int count = c1.end - i;
    if (count >= 32) {
        return refuse("too many nodes");
    }
    enum ggml_op ops[32];
    int          outs[32];
    int          n_outs = 0;
    bool         after_out = false;
    for (int k = 0; k < count; ++k) {
        ggml_tensor * t = cgraph->nodes[i + k];
        ops[k] = t->op;
        if (t == c0.out || t == c1.out) {
            after_out = true;
        } else if (t->op != GGML_OP_RESHAPE) {
            after_out = false;
        }
        // the chain outputs and the reshapes that view them may be read outside the fused range
        if (after_out) {
            outs[n_outs++] = i + k;
        }
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, count, ops, outs, n_outs)) {
        return refuse("intermediate used outside the subgraph");
    }
    const int mem_outs[2] = { (int) (std::find(cgraph->nodes + i, cgraph->nodes + i + count, ca.out) - cgraph->nodes),
                              (int) (std::find(cgraph->nodes + i, cgraph->nodes + i + count, cb.out) - cgraph->nodes) };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, count, mem_outs, 2)) {
        return refuse("output overlaps an input");
    }

    ggml_cuda_gdn_gates(ctx, ca.mm->src[0], cb.mm->src[0], y, ca.bias, ca.scale, ca.out, cb.out);
    return count - 1;
}

// [SHEXPGATE] MUL_MAT(w[K], y[K,T]) SIGMOID MUL(x, gate) ADD(other, gated), the shared-expert gate of the
// Qwen3-Next style FFN, as one kernel (ggml_cuda_shexp_gate in hc-fused.cu). On by default since 2026-10-22 (KLD inside noise, +4.4% Taichi); GGML_CUDA_SHEXP_GATE=0 turns it off.
static int ggml_cuda_try_fuse_shexp_gate(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_SHEXP_GATE"); return e == nullptr || atoi(e) != 0; }();
    if (!enabled) {
        return -1;
    }
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_F32 || mm->src[0]->ne[1] != 1 || mm->src[1]->ne[1] > 8) {
        return -1;
    }
    const auto refuse = [](const char *) { return -1; };
    if (!ctx.stream_context().concurrent_events.empty()) {
        return refuse("concurrent streams");
    }
    if (i + 3 >= cgraph->n_nodes) {
        return refuse("graph ends");
    }
    ggml_tensor * sig = cgraph->nodes[i + 1];
    ggml_tensor * mul = cgraph->nodes[i + 2];
    ggml_tensor * add = cgraph->nodes[i + 3];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm) {
        return refuse("matmul not followed by sigmoid");
    }
    if (mul->op != GGML_OP_MUL || mul->src[1] != sig) {
        return refuse("sigmoid not the mul's second operand");
    }
    if (add->op != GGML_OP_ADD || (add->src[0] != mul && add->src[1] != mul)) {
        return refuse("mul not followed by add");
    }
    ggml_tensor * x     = mul->src[0];
    ggml_tensor * other = add->src[0] == mul ? add->src[1] : add->src[0];
    ggml_tensor * y     = mm->src[1];
    if (!ggml_cuda_shexp_gate_supported(mm->src[0], y, x, other, add) || sig->ne[0] != 1 || sig->ne[1] != y->ne[1]) {
        return refuse("shapes or types");
    }
    const auto local = [&](const ggml_tensor * t) {
        return t->buffer && ggml_backend_buffer_is_cuda(t->buffer) &&
            static_cast<ggml_backend_cuda_buffer_context *>(t->buffer->context)->device == ctx.device;
    };
    for (const ggml_tensor * t : { (const ggml_tensor *) mm->src[0], (const ggml_tensor *) y, (const ggml_tensor *) x,
                                   (const ggml_tensor *) other, (const ggml_tensor *) add }) {
        if (!local(t)) {
            return refuse("tensor not on this device");
        }
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD }, { i + 3 })) {
        return refuse("intermediate used outside the subgraph");
    }
    const int outs[1] = { i + 3 };
    if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, outs, 1)) {
        // an in-place add over x or other is fine: each element is read once, by the thread that writes it
        const bool inplace_ok = add->data == x->data || add->data == other->data;
        const auto overlaps = [&](const ggml_tensor * a, const ggml_tensor * b) {
            const char * ap = (const char *) a->data, * bp = (const char *) b->data;
            return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
        };
        if (!inplace_ok || overlaps(add, y) || overlaps(add, mm->src[0]) ||
                (add->data == x->data && overlaps(add, other) && other->data != add->data) ||
                (add->data == other->data && overlaps(add, x) && x->data != add->data) ||
                !ggml_are_same_stride(add, add->data == x->data ? x : other)) {
            return refuse("output overlaps an input");
        }
    }
    ggml_cuda_shexp_gate(ctx, mm->src[0], y, x, other, add);
    return 3;
}

// [HCPD] GGML_CUDA_HC_POST_DOWN=1 (opt-in): the identity-comb DSV4_HC_POST whose output is the next DSV4_HC_DOWN's
// input (through RESHAPE/VIEW nodes) runs inside that down kernel (ggml_cuda_op_dsv4_hc_post_down in hc-fused.cu),
// which writes the hc_post output too, so one launch and one read of it go away. Same values bit for bit.
static bool ggml_cuda_hc_post_down_enabled() {
    static const bool enabled = [] { const char * e = getenv("GGML_CUDA_HC_POST_DOWN"); return e != nullptr && atoi(e) != 0; }();
    return enabled;
}

// the index of the DSV4_HC_DOWN that hc_post node i may fold into, or -1 (graph shape only)
static int ggml_cuda_hc_post_down_target(const ggml_cgraph * cgraph, int i) {
    const ggml_tensor * hpost = cgraph->nodes[i];
    if (hpost->op != GGML_OP_DSV4_HC_POST || hpost->src[3] != nullptr || hpost->type != GGML_TYPE_F32) {
        return -1;
    }
    int c = i + 1;
    while (c < cgraph->n_nodes && c < i + 9 &&
            (cgraph->nodes[c]->op == GGML_OP_RESHAPE || cgraph->nodes[c]->op == GGML_OP_VIEW)) {
        ++c;
    }
    if (c >= cgraph->n_nodes || cgraph->nodes[c]->op != GGML_OP_DSV4_HC_DOWN) {
        return -1;
    }
    const ggml_tensor * x = cgraph->nodes[c]->src[0];
    if (x != hpost && !(x->view_src == hpost && x->view_offs == 0)) {
        return -1;
    }
    return c;
}

static int ggml_cuda_try_fuse_hc_post_down(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_hc_post_down_enabled() || cgraph->nodes[i]->op != GGML_OP_DSV4_HC_POST) {
        return -1;
    }
    const auto refuse = [](const char *) { return -1; };
    const int c = ggml_cuda_hc_post_down_target(cgraph, i);
    if (c < 0) {
        return refuse("not followed by an hc_down of its output");
    }
    if (!ctx.stream_context().concurrent_events.empty()) {
        return refuse("concurrent streams");
    }
    ggml_tensor * hpost = cgraph->nodes[i];
    ggml_tensor * down  = cgraph->nodes[c];
    if (!ggml_cuda_dsv4_hc_post_down_supported(hpost, down)) {
        return refuse("shapes, types or alignment");
    }
    const auto local = [&](const ggml_tensor * t) {
        return t->buffer && ggml_backend_buffer_is_cuda(t->buffer) &&
            static_cast<ggml_backend_cuda_buffer_context *>(t->buffer->context)->device == ctx.device;
    };
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ap = (const char *) a->data, * bp = (const char *) b->data;
        return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
    };
    for (const ggml_tensor * t : { (const ggml_tensor *) hpost, (const ggml_tensor *) down,
                                   (const ggml_tensor *) hpost->src[0], (const ggml_tensor *) hpost->src[1],
                                   (const ggml_tensor *) hpost->src[2] }) {
        if (!local(t)) {
            return refuse("tensor not on this device");
        }
    }
    // the down kernel reads the hc_post inputs in every row block while row block 0 writes h and every block writes dn
    for (const ggml_tensor * out : { (const ggml_tensor *) hpost, (const ggml_tensor *) down }) {
        for (int s = 0; s < 3; ++s) {
            if (overlaps(out, hpost->src[s])) {
                return refuse("an output overlaps an hc_post input");
            }
        }
    }
    if (overlaps(hpost, down)) {
        return refuse("hc_post output overlaps the down output");
    }
    ggml_cuda_op_dsv4_hc_post_down(ctx, hpost, down);
    return c - i;
}

// [MOEGAP HCUPQ8] GGML_CUDA_HC_UP_Q8=1|check (default off): the hyper-connection mix (DSV4_HC_UP) also writes its
// output as q8_1 into the shared-quantize cache, in the layout of its first consumer that reads through that cache
// (an MMVQ matmul, or the routed experts of the device MoE cache, which find it with GGML_MOE_Q8_SHARE=1). Those
// consumers then skip their own quantize launch. The q8 bytes are quantize_row_q8_1_cuda's on the same floats; check
// mode quantizes the output again and traps on any byte difference.
static int ggml_cuda_hc_up_q8_mode() {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_HC_UP_Q8");
        if (!e) { return 0; }
        return strcmp(e, "check") == 0 ? 2 : atoi(e) != 0 ? 1 : 0;
    }();
    return mode;
}

static bool ggml_cuda_try_hc_up_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, const int i) {
    const int mode = ggml_cuda_hc_up_q8_mode();
    ggml_tensor * dst = cgraph->nodes[i];
    if (mode == 0 || dst->op != GGML_OP_DSV4_HC_UP || ggml_cuda_fusion_disabled() ||
            !ggml_cuda_dsv4_hc_up_q8_supported(ctx, dst)) {
        return false;
    }
    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;
    ggml_type layout = GGML_TYPE_COUNT;
    for (int j = i + 1; j < cgraph->n_nodes && j <= i + 512 && layout == GGML_TYPE_COUNT; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (node->op == GGML_OP_MUL_MAT && node->src[1] == dst) {
            const ggml_tensor * w = node->src[0];
            const bool rotated = w->type == GGML_TYPE_Q8_CR || w->type == GGML_TYPE_Q5_CR || w->type == GGML_TYPE_Q6_CR;
            if (rotated || w->buffer == nullptr || ggml_exl3_bits(w->type) != 0 || ggml_ai4_rate(w->type) != 0 ||
                    ggml_get_op_params_i32(node, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
                    ggml_cuda_mul_mat_route(w, dst, node, cc, warp_size) != GGML_CUDA_MM_ROUTE_MMVQ) {
                continue;
            }
            layout = w->type;
        } else if (node->op == GGML_OP_MUL_MAT_ID && node->src[1] != nullptr && node->src[1]->view_src == dst &&
                ggml_cuda_moe_cache_device_supports(node, ctx.device)) {
            layout = node->src[0]->type;
        }
    }
    if (layout == GGML_TYPE_COUNT) {
        return false;
    }
    const int64_t ne10_padded = GGML_PAD(dst->ne[0], MATRIX_ROW_PADDING);
    if (ne10_padded != dst->ne[0]) {
        return false;
    }
    const size_t q8_bytes = dst->ne[3]*dst->ne[2] * dst->ne[1]*ne10_padded * sizeof(block_q8_1)/QK8_1;
    if (!ggml_cuda_q8_cacheable(ctx, q8_bytes)) {
        return false;
    }
    char * q8 = ggml_cuda_q8_cache_claim(ctx, dst, layout, q8_bytes, ne10_padded);
    ggml_cuda_op_dsv4_hc_up_q8(ctx, dst, q8, layout == GGML_TYPE_IQ4_XS);
    if (mode == 2) {
        ggml_cuda_pool_alloc<char> ref(ctx.pool(), q8_bytes);
        quantize_row_q8_1_cuda((const float *) dst->data, nullptr, ref.get(), layout, dst->ne[0],
                dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float), dst->nb[3] / sizeof(float),
                ne10_padded, dst->ne[1], dst->ne[2], dst->ne[3], ctx.stream());
        ggml_cuda_moe_bits_check((const float *) ref.get(), (const float *) q8, (int64_t) (q8_bytes / sizeof(float)),
                ctx.stream());
    }
    return true;
}

// [MOECOMBINE] The routed reduction directly followed by the shared-expert gate of the Qwen3-Next style FFN:
//   [weighted reduction -> moe_out] MUL_MAT(w_gate[K], y) -> g[1,T]   UNARY SIGMOID(g)   MUL(shexp, sig)   ADD(moe_out, gated)
// The gate logit matmul still runs as its own node; the reduction, the sigmoid, the mul and the add become one kernel
// (ggml_cuda_op_moe_weighted_combine). Same float operations in the same order, so the output is bit-identical.
// On by default; GGML_CUDA_NO_MOE_COMBINE_FUSE=1 turns it off. GGML_CUDA_MOE_COMBINE_CHECK=1 also runs the unfused
// kernels and traps on any bit difference.
struct ggml_cuda_moe_combine_match {
    ggml_tensor * gate_mm = nullptr;
    ggml_tensor * sig     = nullptr;
    ggml_tensor * mul     = nullptr;
    ggml_tensor * add     = nullptr;
    ggml_tensor * shexp   = nullptr;
    int           add_idx = -1;
};

static bool ggml_cuda_moe_combine_enabled() {
    static const bool enabled = [] {
        const char * e = getenv("GGML_CUDA_NO_MOE_COMBINE_FUSE");
        return e == nullptr || atoi(e) == 0;
    }();
    return enabled;
}

// graph shape only; red_idx is the reduction's output node
static bool ggml_cuda_match_moe_combine(const ggml_cgraph * cgraph, int red_idx, ggml_cuda_moe_combine_match & m) {
    if (!ggml_cuda_moe_combine_enabled() || red_idx + 4 >= cgraph->n_nodes) {
        return false;
    }
    ggml_tensor * red = cgraph->nodes[red_idx];
    ggml_tensor * mm  = cgraph->nodes[red_idx + 1];
    ggml_tensor * sig = cgraph->nodes[red_idx + 2];
    ggml_tensor * mul = cgraph->nodes[red_idx + 3];
    ggml_tensor * add = cgraph->nodes[red_idx + 4];
    const int64_t E = red->ne[0];
    const int64_t T = red->ne[1];
    // 1..8 tokens belong to [SHEXPGATE], which also folds the gate logit matmul
    if (T <= 8 || mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32 || mm->ne[0] != 1 || mm->ne[1] != T ||
            mm->ne[2] != 1 || mm->ne[3] != 1 || mm->nb[0] != sizeof(float)) {
        return false;
    }
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm ||
            sig->type != GGML_TYPE_F32 || !ggml_are_same_shape(sig, mm)) {
        return false;
    }
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || (mul->src[0] != sig && mul->src[1] != sig)) {
        return false;
    }
    ggml_tensor * x = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    if (add->op != GGML_OP_ADD || add->type != GGML_TYPE_F32 ||
            !((add->src[0] == red && add->src[1] == mul) || (add->src[0] == mul && add->src[1] == red))) {
        return false;
    }
    const auto rows_ok = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == E && t->ne[1] == T &&
            t->ne[2] == 1 && t->ne[3] == 1;
    };
    if (x == sig || !rows_ok(x) || !rows_ok(mul) || !rows_ok(add)) {
        return false;
    }
    const int outs[1] = { red_idx + 4 };
    const ggml_op ops[5] = { red->op, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };
    if (!ggml_can_fuse_subgraph(cgraph, red_idx, 5, ops, outs, 1)) {
        return false;
    }
    m.gate_mm = mm;
    m.sig     = sig;
    m.mul     = mul;
    m.add     = add;
    m.shexp   = x;
    m.add_idx = red_idx + 4;
    return true;
}

static __global__ void moe_combine_check(const float * actual, const float * reference, int64_t n) {
    const int64_t i = int64_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < n && __float_as_uint(actual[i]) != __float_as_uint(reference[i])) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        asm volatile("trap;");
#endif
    }
}

// returns the number of nodes to skip after node i, or -1
static int ggml_cuda_try_moe_combine(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i,
        const ggml_cuda_moe_weighted_reduction_match & red) {
    ggml_cuda_moe_combine_match m;
    if (red.bank_ids || !ctx.stream_context().concurrent_events.empty() ||
            !ggml_cuda_match_moe_combine(cgraph, i + red.node_count - 1, m)) {
        return -1;
    }
    const auto local = [&](const ggml_tensor * t) {
        return t->buffer && ggml_backend_buffer_is_cuda(t->buffer) &&
            static_cast<ggml_backend_cuda_buffer_context *>(t->buffer->context)->device == ctx.device;
    };
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ap = (const char *) a->data, * bp = (const char *) b->data;
        return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
    };
    const ggml_tensor * reads[4] = { red.experts, red.weights, m.shexp, red.expert_scale };
    for (const ggml_tensor * t : reads) {
        // the gate logit is written before the combine kernel reads these
        if (t != nullptr && (!local(t) || overlaps(m.gate_mm, t))) {
            return -1;
        }
    }
    if (!local(m.add) || !local(m.gate_mm) || overlaps(m.add, m.gate_mm) || overlaps(m.add, red.experts) ||
            overlaps(m.add, red.weights) || (red.expert_scale && overlaps(m.add, red.expert_scale))) {
        return -1;
    }
    // writing over shexp in place is fine (each element is read by the thread that writes it), partial overlap is not
    if (overlaps(m.add, m.shexp) && (m.add->data != m.shexp->data || m.add->nb[1] != m.shexp->nb[1])) {
        return -1;
    }

    if (!ggml_cuda_compute_forward(ctx, m.gate_mm)) {
        GGML_ABORT("moe combine: gate logit matmul failed");
    }

    static const bool check = [] { const char * e = getenv("GGML_CUDA_MOE_COMBINE_CHECK"); return e && atoi(e) != 0; }();
    ggml_cuda_pool_alloc<float> ref_red(ctx.pool());
    ggml_cuda_pool_alloc<float> ref_sig(ctx.pool());
    ggml_cuda_pool_alloc<float> ref_mul(ctx.pool());
    ggml_cuda_pool_alloc<float> ref_out(ctx.pool());
    const bool do_check = check && ggml_is_contiguous(m.add);
    if (do_check) {
        // the unfused kernels on copies of the nodes, before the fused kernel can overwrite shexp in place
        ggml_tensor red_t = *red.dst, sig_t = *m.sig, mul_t = *m.mul, add_t = *m.add;
        red_t.data = ref_red.alloc(ggml_nelements(red.dst));
        sig_t.data = ref_sig.alloc(ggml_nelements(m.sig));
        mul_t.data = ref_mul.alloc(ggml_nelements(m.mul));
        add_t.data = ref_out.alloc(ggml_nelements(m.add));
        mul_t.nb[1] = add_t.nb[1] = red_t.nb[1];
        mul_t.nb[2] = add_t.nb[2] = red_t.nb[2];
        mul_t.nb[3] = add_t.nb[3] = red_t.nb[3];
        for (int s = 0; s < 2; ++s) {
            if (mul_t.src[s] == m.sig) { mul_t.src[s] = &sig_t; }
            if (add_t.src[s] == m.mul) { add_t.src[s] = &mul_t; }
            if (add_t.src[s] == red.dst) { add_t.src[s] = &red_t; }
        }
        ggml_cuda_op_moe_weighted_reduction(ctx, red.experts, red.expert_scale, red.weights, &red_t);
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, &sig_t));
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, &mul_t));
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, &add_t));
    }

    ggml_cuda_op_moe_weighted_combine(ctx, red.experts, red.expert_scale, red.weights, m.gate_mm, m.shexp, m.add);

    if (do_check) {
        const int64_t n = ggml_nelements(m.add);
        moe_combine_check<<<(n + 255)/256, 256, 0, ctx.stream()>>>((const float *) m.add->data, ref_out.get(), n);
        CUDA_CHECK(cudaGetLastError());
    }
    return m.add_idx - i;
}

// [GATEDNORM] RMS_NORM(x) -> MUL(weight) -> UNARY SIGMOID(gate) -> MUL as one kernel (the GDN output norm of Flash-Next:
// build_norm_gated). Bit-identical to the four ops (see rms_norm_rows_f32). GGML_CUDA_NO_GATED_NORM_FUSE=1 turns it
// off; GGML_CUDA_GATED_NORM_CHECK=1 also runs the four ops and traps on any bit difference.
// returns the number of nodes to skip after node i, or -1
static int ggml_cuda_try_gated_norm(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool off = [] { const char * e = getenv("GGML_CUDA_NO_GATED_NORM_FUSE"); return e && atoi(e) != 0; }();
    if (off || i + 3 >= cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return -1;
    }
    ggml_tensor * norm = cgraph->nodes[i];
    ggml_tensor * mul  = cgraph->nodes[i + 1];
    ggml_tensor * sig  = cgraph->nodes[i + 2];
    ggml_tensor * out  = cgraph->nodes[i + 3];
    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || sig->op != GGML_OP_UNARY ||
            ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || out->op != GGML_OP_MUL) {
        return -1;
    }
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    const ggml_tensor * gate = sig->src[0];
    if ((mul->src[0] != norm && mul->src[1] != norm) ||
            !((out->src[0] == mul && out->src[1] == sig) || (out->src[0] == sig && out->src[1] == mul))) {
        return -1;
    }
    if (x->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_F32 ||
            sig->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
            x->nb[0] != sizeof(float) || gate->nb[0] != sizeof(float) || !ggml_is_contiguous(w) ||
            w->ne[0] != x->ne[0] || ggml_nrows(w) != 1 || !ggml_are_same_shape(x, gate) ||
            !ggml_are_same_shape(x, mul) || !ggml_are_same_shape(x, out) || !ggml_is_contiguous(out) ||
            !ggml_is_contiguous(sig) || !ggml_cuda_rms_norm_mul_gate_supported(norm)) {
        return -1;
    }
    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL }, { i + 3 })) {
        return -1;
    }
    const auto local = [&](const ggml_tensor * t) {
        return t->buffer && ggml_backend_buffer_is_cuda(t->buffer) &&
            static_cast<ggml_backend_cuda_buffer_context *>(t->buffer->context)->device == ctx.device;
    };
    const auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ap = (const char *) a->data, * bp = (const char *) b->data;
        return ap < bp + ggml_nbytes(b) && bp < ap + ggml_nbytes(a);
    };
    // each output element is written by the lane that read x and gate at that element; anything else must not overlap
    const auto alias_ok = [&](const ggml_tensor * src) {
        return !overlaps(out, src) || (out->data == src->data && ggml_is_contiguous(src));
    };
    if (!local(x) || !local(w) || !local(gate) || !local(out) || overlaps(out, w) || !alias_ok(x) || !alias_ok(gate)) {
        return -1;
    }

    static const bool check = [] { const char * e = getenv("GGML_CUDA_GATED_NORM_CHECK"); return e && atoi(e) != 0; }();
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: gated RMS norm fusion on (%s)\n", __func__, check ? "bit check" : "no check");
    }
    if (!check) {
        ggml_cuda_op_rms_norm_mul_gate(ctx, norm, w, gate, (float *) out->data);
        return 3;
    }
    // the fused kernel into a copy first (the unfused ops may write over x or gate in place), then the four ops
    ggml_cuda_pool_alloc<float> ref(ctx.pool(), ggml_nelements(out));
    ggml_cuda_op_rms_norm_mul_gate(ctx, norm, w, gate, ref.get());
    for (int k = 0; k < 4; ++k) {
        GGML_ASSERT(ggml_cuda_compute_forward(ctx, cgraph->nodes[i + k]));
    }
    const int64_t n = ggml_nelements(out);
    moe_combine_check<<<(n + 255)/256, 256, 0, ctx.stream()>>>((const float *) out->data, ref.get(), n);
    CUDA_CHECK(cudaGetLastError());
    return 3;
}

// fork AIPFIX ONECHAIN (llama-graph.cpp build_moe_onechain_fill): kept = regular * cold_mask (in place),
// bank = AI+ MUL_MAT_ID with the bank routes (-1 elsewhere), out = kept + bank (in place). The bank kernel writes
// exactly the routes where cold_mask is 0 and never the others, so it writes straight into the regular output:
// no mask pass, no zero fill, no add. GGML_CUDA_MOE_ONECHAIN_FUSE=0 runs the three nodes as written.
static int ggml_cuda_try_moe_onechain_fill(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_CUDA_MOE_ONECHAIN_FUSE");
        return !value || atoi(value) != 0;
    }();
    if (!enabled || i + 3 > cgraph->n_nodes || !ctx.stream_context().concurrent_events.empty()) {
        return 0;
    }
    ggml_tensor * kept = cgraph->nodes[i], * bank = cgraph->nodes[i + 1], * out = cgraph->nodes[i + 2];
    if (kept->op != GGML_OP_MUL || bank->op != GGML_OP_MUL_MAT_ID || out->op != GGML_OP_ADD ||
            strcmp(bank->name, "moe_onechain_bank") != 0 || ggml_ai4_rate(bank->src[0]->type) == 0 ||
            out->src[0] != kept || out->src[1] != bank || kept->src[0] == nullptr ||
            kept->data != kept->src[0]->data || out->data != kept->data ||
            kept->type != GGML_TYPE_F32 || bank->type != GGML_TYPE_F32 || !ggml_are_same_shape(kept, bank) ||
            !ggml_are_same_shape(out, bank) || !ggml_is_contiguous(kept) || !ggml_is_contiguous(bank) ||
            ggml_cuda_ai4_id_needs_sync(ggml_cuda_info().devices[ctx.device].cc, bank->src[0]->type) ||
            kept->view_src != kept->src[0] || out->view_src == nullptr) {
        return 0;
    }
    // not ggml_can_fuse_subgraph: kept is an in-place view of the regular product (outside the three nodes), which
    // that helper always rejects. The two inner nodes must feed only out and must not be graph outputs.
    for (int j = i; j < i + 3; ++j) {
        if ((cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return 0;
        }
    }
    if ((kept->flags | bank->flags) & GGML_TENSOR_FLAG_OUTPUT ||
            ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return 0;
    }
    ggml_cuda_mul_mat_id_ai4(ctx, bank, (float *) out->data);
    ctx.fusion_stats.moe_onechain_fill++;
    static bool logged = false;
    if (!logged) {
        logged = true;
        GGML_LOG_INFO("%s: [moe-bank] onechain prompt fill fused (bank rows written into the regular expert output)\n",
                __func__);
    }
    return 2;
}

// [INKDENSE Q8P] GGML_CUDA_Q8P=1 (default off): before a graph runs, every Q8_0 weight it uses only as src0 of MUL_MAT is
// repacked in place to planes (q8p.cuh); a weight that any graph uses in another way goes back to blocks for good.
static void ggml_cuda_q8p_prepare(ggml_backend_cuda_context & ctx, ggml_cgraph * g) {
    const auto is_weight = [&](const ggml_tensor * t) {
        return t->type == GGML_TYPE_Q8_0 && t->buffer != nullptr &&
               ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    };
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            ggml_tensor * s = n->src[k];
            if (s == nullptr) {
                continue;
            }
            ggml_tensor * base = s->view_src ? s->view_src : s;
            if ((n->op == GGML_OP_MUL_MAT && k == 0 && s == base) || (base->flags & GGML_CUDA_Q8P_FLAG_DENY) || !is_weight(base)) {
                continue;
            }
            if (base->flags & GGML_CUDA_Q8P_FLAG) {
                ggml_cuda_q8p_unpack_inplace(base, ctx.stream());
                base->flags &= ~GGML_CUDA_Q8P_FLAG;
            }
            base->flags |= GGML_CUDA_Q8P_FLAG_DENY;
        }
    }
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * n = g->nodes[i];
        if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr) {
            continue;
        }
        ggml_tensor * w = n->src[0];
        if ((w->flags & (GGML_CUDA_Q8P_FLAG | GGML_CUDA_Q8P_FLAG_DENY)) || !is_weight(w) || !ggml_cuda_q8p_shape_ok(w) ||
                w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
            continue;
        }
        ggml_cuda_q8p_pack_inplace(w, ctx.stream());
        w->flags |= GGML_CUDA_Q8P_FLAG;
    }
}

// eval loop: node i is a planar MUL_MAT (op hidden as NONE). With can_group, later planar MUL_MATs with the same batch
// whose activations do not come from an earlier member join one launch; view / no-op nodes between them are passed
// over. Returns the nodes to skip.
static int ggml_cuda_q8p_launch_run(ggml_backend_cuda_context & ctx, ggml_cgraph * g, const int i, const int n_limit,
                                    const std::vector<uint8_t> & mark, const bool can_group) {
    ggml_tensor * a = g->nodes[i];
    ggml_tensor * dsts[GGML_CUDA_Q8P_GRP_MAX] = { a };
    int n = 1, last = i;
    const int64_t N = a->src[1]->ne[1];
    if (can_group && N <= 8 && a->src[1]->ne[2] == 1 && a->src[1]->ne[3] == 1) {
        for (int j = i + 1; j < n_limit && n < GGML_CUDA_Q8P_GRP_MAX; ++j) {
            ggml_tensor * b = g->nodes[j];
            if (!mark[j]) {
                if (ggml_cuda_is_view_or_noop(b) || (b->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }
                break;
            }
            if ((b->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || b->src[1] != a->src[1]) {
                break;   // same activations only: a freed src1 of one member may be reused for a later member's dst
            }
            const ggml_tensor * x = b->src[1]->view_src ? b->src[1]->view_src : b->src[1];
            bool dep = false;
            for (int k = 0; k < n; ++k) {
                dep |= x == dsts[k] || x == (dsts[k]->view_src ? dsts[k]->view_src : dsts[k]);
            }
            if (dep) {
                break;
            }
            dsts[n++] = b;
            last = j;
        }
    }
    if (n > 1 && ggml_cuda_q8p_mmv(ctx, dsts, n)) {
        return last - i;
    }
    ggml_cuda_mul_mat(ctx, a->src[0], a->src[1], a);
    return 0;
}

// graph_optimize test (the flag is set only at the first compute): a MUL_MAT that will run planar
static bool ggml_cuda_q8p_member(const ggml_tensor * n) {
    if (!ggml_cuda_q8p_enabled() || n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr || n->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * w = n->src[0];
    return (ggml_cuda_q8p_is(w) || ((w->flags & GGML_CUDA_Q8P_FLAG_DENY) == 0 && ggml_cuda_q8p_shape_ok(w))) &&
           n->src[1]->type == GGML_TYPE_F32 && n->type == GGML_TYPE_F32;
}

// [INKDENSE] GGML_CUDA_AI_MMV_GROUP (default on, =0 off): AI+ unit-type MUL_MATs that read the same activations (Inkling q / gate /
// rel of a visit, and k / v where they share the input) are moved next to each other at graph_optimize and run as one grouped
// decode mmv launch (ggml_cuda_mul_mat_ai4_group; bitwise equal to the separate launches).
static bool ggml_cuda_ai_mmv_group_on() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_AI_MMV_GROUP"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// structural (no data pointers, no batch size): graph_optimize and the launch use the same test
static bool ggml_cuda_ai_mmv_group_member(const ggml_tensor * n) {
    if (n->op != GGML_OP_MUL_MAT || n->src[0] == nullptr || n->src[1] == nullptr) {
        return false;
    }
    const ggml_tensor * w = n->src[0];
    const ggml_type t = w->type;
    // [OPT9] GGML_CUDA_AI_MMV_GROUP_SPEC=1 groups all 11 AI+ unit layouts (the 9..32-token launch takes every layout;
    // at <= 8 tokens ggml_cuda_mul_mat_ai4_group still takes only these four)
    return (t == GGML_TYPE_AIT4_U || t == GGML_TYPE_AIT5_U || t == GGML_TYPE_AIT2_U || t == GGML_TYPE_AIT3_U ||
            (ggml_cuda_ai_mmv_group_spec_enabled() && ggml_ai4_rate(t) != 0)) &&
           w->op == GGML_OP_NONE && w->ne[2] == 1 && w->ne[3] == 1 && w->ne[1] > 128 && w->ne[1] % 16 == 0 &&
           n->src[1]->type == GGML_TYPE_F32 && n->type == GGML_TYPE_F32 && ggml_get_op_params_i32(n, 1) == 0;
}

static bool ggml_cuda_ai_mmv_group_pair(const ggml_tensor * a, const ggml_tensor * b) {
    return ggml_cuda_ai_mmv_group_member(b) && b->src[1] == a->src[1] && b->src[0]->type == a->src[0]->type &&
           b->src[0]->ne[0] == a->src[0]->ne[0];
}

static bool ggml_cuda_grp_member(const ggml_tensor * n) {
    return (ggml_cuda_ai_mmv_group_on() && ggml_cuda_ai_mmv_group_member(n)) || ggml_cuda_q8p_member(n);
}

static bool ggml_cuda_grp_pair(const ggml_tensor * a, const ggml_tensor * b) {
    return ggml_cuda_ai_mmv_group_member(a) ? ggml_cuda_ai_mmv_group_pair(a, b)
                                            : ggml_cuda_q8p_member(b) && b->src[1] == a->src[1];
}

// graph_optimize: move every later member that shares the first member's activations (and layout, K) up behind it. A member
// reads only its weight (a leaf) and the shared activations, which are computed before the first member, so the order stays
// valid.
static void ggml_cuda_ai_mmv_group_optimize(ggml_cgraph * g) {
    const int n = g->n_nodes;
    std::vector<char> taken(n, 0);
    std::vector<ggml_tensor *> order;
    order.reserve(n);
    int moved = 0;
    for (int i = 0; i < n; ++i) {
        if (taken[i]) {
            continue;
        }
        ggml_tensor * a = g->nodes[i];
        order.push_back(a);
        if (!ggml_cuda_grp_member(a)) {
            continue;
        }
        int cnt = 1;
        const ggml_tensor * base = a->src[1]->view_src ? a->src[1]->view_src : a->src[1];
        for (int j = i + 1; j < n && cnt < GGML_CUDA_AI4_GRP_MAX; ++j) {
            const ggml_tensor * k = g->nodes[j];
            const bool pure_view = k->op == GGML_OP_VIEW || k->op == GGML_OP_RESHAPE || k->op == GGML_OP_PERMUTE ||
                                   k->op == GGML_OP_TRANSPOSE;
            if (!taken[j] && k->view_src == base && !pure_view) {
                break;   // writes the shared activations in place: no later member may move above it
            }
            if (!taken[j] && ggml_cuda_grp_pair(a, g->nodes[j])) {
                taken[j] = 1;
                order.push_back(g->nodes[j]);
                moved += j != i + cnt;
                ++cnt;
            }
        }
    }
    GGML_ASSERT((int) order.size() == n);
    if (moved) {
        std::copy(order.begin(), order.end(), g->nodes);
    }
}

// launch: the run of consecutive members from node i (after graph_optimize); returns the nodes to skip
static int ggml_cuda_try_ai_mmv_group(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * a = cgraph->nodes[i];
    if (!ggml_cuda_ai_mmv_group_on() || !ctx.stream_context().concurrent_events.empty() || !ggml_cuda_ai_mmv_group_member(a)) {
        return 0;
    }
    ggml_tensor * dsts[GGML_CUDA_AI4_GRP_MAX] = { a };
    int n = 1;
    while (i + n < cgraph->n_nodes && n < GGML_CUDA_AI4_GRP_MAX) {
        ggml_tensor * b = cgraph->nodes[i + n];
        if (!ggml_cuda_ai_mmv_group_pair(a, b) || (b->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            break;
        }
        dsts[n++] = b;
    }
    if (n < 2) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        const ggml_tensor * w = dsts[j]->src[0];
        if (!w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
            return 0;   // split / host / foreign weights keep their own path
        }
    }
    return ggml_cuda_mul_mat_ai4_group(ctx, dsts, n) ? n - 1 : 0;
}

// [OPT9] the prep variant of the first AI+ / AIF matmul (weights on this device) that reads act, directly or through a
// contiguous zero-offset RESHAPE / VIEW of it, in the window of nodes after node `after`; -1 = none. The fused producers
// below always write act in f32 too, so a consumer this misses (or one that reads another layout) still reads correct
// data and only quantizes as before.
static constexpr int GGML_CUDA_AI_FUSE_SCAN = 64;
static int ggml_cuda_ai_act_consumer_variant(const ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int after,
                                             const ggml_tensor * act) {
    const ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), ctx.device);
    const auto reads_act = [act](const ggml_tensor * t) {
        return t == act || (t != nullptr && t->src[0] == act && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW) &&
                            t->data == act->data && ggml_is_contiguous(t));
    };
    const int end = std::min(cgraph->n_nodes, after + 1 + GGML_CUDA_AI_FUSE_SCAN);
    for (int j = after + 1; j < end; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if ((n->op != GGML_OP_MUL_MAT && n->op != GGML_OP_MUL_MAT_ID) || !reads_act(n->src[1])) {
            continue;
        }
        const ggml_tensor * w = n->src[0];
        if (w == nullptr || w->buffer == nullptr || !ggml_backend_buft_is_cuda(w->buffer->buft) ||
                w->buffer->buft->device != dev) {
            continue;
        }
        const int v = ggml_cuda_ai_prep_variant_for(ctx, n);
        if (v >= 0) {
            return v;
        }
    }
    return -1;
}

static bool ggml_cuda_ai_fuse_ctx_ok(ggml_backend_cuda_context & ctx) {
    return ctx.curr_stream_no == 0 && !ctx.scratch_borrowed && ctx.stream_context().concurrent_events.empty();
}

static bool ggml_cuda_ai_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

// [OPT9] GGML_CUDA_AI_FUSE_ACT: RMS_NORM + MUL that also writes its AI+ consumer's int8 activation (false: not taken)
static bool ggml_cuda_try_rms_norm_ai4(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_ai_fuse_act_enabled() || !ggml_cuda_ai_fuse_ctx_ok(ctx) || i + 1 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * norm = cgraph->nodes[i];
    const ggml_tensor * mul  = cgraph->nodes[i + 1];
    if (norm->op != GGML_OP_RMS_NORM || mul->op != GGML_OP_MUL || (mul->src[0] != norm && mul->src[1] != norm)) {
        return false;
    }
    const ggml_tensor * x     = norm->src[0];
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (x == nullptr || gamma == nullptr || mul->ne[0] <= 0 || (mul->ne[0] & 127) != 0) {
        return false;
    }
    // the kernel reads x and gamma while it writes mul: no overlap at all (an in-place norm stays unfused)
    if (ggml_cuda_ai_ranges_overlap(mul, x) || ggml_cuda_ai_ranges_overlap(mul, gamma)) {
        return false;
    }
    const int variant = ggml_cuda_ai_act_consumer_variant(ctx, cgraph, i + 1, mul);
    if (variant < 0) {
        return false;
    }
    return ggml_cuda_ai_rms_norm_mul_prep(ctx, norm, mul, variant);
}

// [OPT9] GGML_CUDA_AI_FUSE_ACT: an unfused GLU that also writes its AI+ consumer's int8 activation (false: not taken)
static bool ggml_cuda_try_glu_ai4(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_ai_fuse_act_enabled() || !ggml_cuda_ai_fuse_ctx_ok(ctx)) {
        return false;
    }
    const ggml_tensor * glu = cgraph->nodes[i];
    if (glu->op != GGML_OP_GLU || glu->type != GGML_TYPE_F32 || glu->ne[0] <= 0 || (glu->ne[0] & 127) != 0) {
        return false;
    }
    for (const ggml_tensor * src : { glu->src[0], glu->src[1] }) {
        if (src != nullptr && ggml_cuda_ai_ranges_overlap(glu, src)) {
            return false;
        }
    }
    const int variant = ggml_cuda_ai_act_consumer_variant(ctx, cgraph, i, glu);
    if (variant < 0) {
        return false;
    }
    return ggml_cuda_ai_glu_prep(ctx, glu, variant);
}

// [OPT9] GGML_CUDA_AI_FUSE_GLU: dense AI+ MUL_MAT(gate), MUL_MAT(up), GLU as one launch; returns the nodes to skip
static int ggml_cuda_try_ai_dense_glu(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_ai_fuse_glu_enabled() || !ggml_cuda_ai_fuse_ctx_ok(ctx) || i + 2 >= cgraph->n_nodes) {
        return 0;
    }
    if (!ggml_cuda_can_fuse(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
        return 0;
    }
    ggml_tensor * glu  = cgraph->nodes[i + 2];
    ggml_tensor * gate = glu->src[0];
    ggml_tensor * up   = glu->src[1];
    if (!((gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]))) {
        return 0;
    }
    if (gate->src[0] == nullptr || up->src[0] == nullptr || gate->src[1] == nullptr ||
            ggml_ai4_rate(gate->src[0]->type) == 0 || gate->src[0]->type != up->src[0]->type) {
        return 0;
    }
    for (const ggml_tensor * w : { gate->src[0], up->src[0] }) {
        if (!w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(ctx.device)) {
            return 0;   // split / host / foreign weights keep their own path
        }
    }
    // the kernel reads the activations while it writes the GLU output (graph_optimize keeps them apart; checked anyway)
    if (ggml_cuda_ai_ranges_overlap(glu, gate->src[1])) {
        return 0;
    }
    // the GLU's first AI+ MUL_MAT consumer: with FUSE_ACT the launch also writes its PLAIN prep
    const ggml_tensor * down_next = nullptr;
    if (ggml_cuda_ai_fuse_act_enabled()) {
        const ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), ctx.device);
        const int end = std::min(cgraph->n_nodes, i + 3 + GGML_CUDA_AI_FUSE_SCAN);
        for (int j = i + 3; j < end && down_next == nullptr; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n->op == GGML_OP_MUL_MAT && n->src[1] == glu && n->src[0] != nullptr && n->src[0]->buffer != nullptr &&
                    ggml_backend_buft_is_cuda(n->src[0]->buffer->buft) && n->src[0]->buffer->buft->device == dev &&
                    ggml_ai4_rate(n->src[0]->type) != 0) {
                down_next = n;
            }
        }
    }
    return ggml_cuda_mul_mat_ai4_dense_glu(ctx, gate, up, glu, down_next) ? 2 : 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// INKGLUE matchers (kernels in inkglue.cu). Each finds a run that starts at node i: the run's compute nodes are exactly
// the nodes of the pattern (any order), plus view/no-op nodes, inside [i, last]; the pattern's internal nodes are read
// only inside it (ggml_can_fuse_subgraph); the output does not overlap any input it reads.
static bool ink_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a->data || !b->data) {
        return false; // plan mode (not allocated yet)
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    const char * a1 = a0 + ggml_nbytes(a);
    const char * b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool ink_perm_is(const ggml_tensor * p, int a0, int a1, int a2, int a3) {
    if (!p || p->op != GGML_OP_PERMUTE) {
        return false;
    }
    const int32_t * ax = (const int32_t *) p->op_params;
    return ax[0] == a0 && ax[1] == a1 && ax[2] == a2 && ax[3] == a3;
}

static bool ink_is_unary(const ggml_tensor * t, ggml_unary_op op) {
    return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op;
}

// the run [i, last] holds the pattern nodes (set, n_set) and view/no-op nodes only, i is a pattern node, and the internal
// nodes are used only inside the run; returns last or -1
static int ink_run_check(const ggml_cgraph * cgraph, int i, ggml_tensor * const * set, int n_set, const ggml_tensor * out,
        const ggml_tensor * out2 = nullptr) {
    int last = -1;
    int lo = INT_MAX;
    int idx[32];
    for (int k = 0; k < n_set; ++k) {
        idx[k] = -1;
        for (int j = i; j < cgraph->n_nodes && j < i + 48; ++j) {
            if (cgraph->nodes[j] == set[k]) {
                idx[k] = j;
                break;
            }
        }
        if (idx[k] < 0) {
            return -1;
        }
        last = std::max(last, idx[k]);
        lo   = std::min(lo, idx[k]);
    }
    if (lo != i || cgraph->nodes[last] != out || last - i + 1 > 31) {
        return -1;
    }
    ggml_op ops[32];
    for (int j = i; j <= last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        bool in_set = false;
        for (int k = 0; k < n_set; ++k) {
            in_set |= idx[k] == j;
        }
        if (!in_set && !ggml_cuda_is_view_or_noop(t)) {
            return -1;
        }
        ops[j - i] = t->op;
    }
    GGML_UNUSED(ops);
    // like ggml_can_fuse_subgraph: every node but the output is used only inside the run and is no graph output; unlike
    // it, a self-reference (ggml_cast sets src[1] = itself) counts as a use, and a no-op view of a tensor outside the
    // run is allowed (the fused kernel reads that tensor itself; it stays allocated until its last reader, in the run)
    // a view/no-op node that reads nothing made in the run (e.g. a view feeding a later, unrelated node) is not part of
    // the run's data flow: its readers outside the run do not matter
    bool rel[32];
    for (int j = i; j <= last; ++j) {
        bool r = false;
        for (int k = 0; k < n_set; ++k) {
            r |= idx[k] == j;
        }
        for (int s = 0; s < GGML_MAX_SRC && !r; ++s) {
            const ggml_tensor * src = cgraph->nodes[j]->src[s];
            for (int k = i; k < j && src && !r; ++k) {
                r = rel[k - i] && cgraph->nodes[k] == src;
            }
        }
        rel[j - i] = r;
    }
    for (int j = i; j < last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == out2 || !rel[j - i]) {
            continue; // a second output (computed by the fused kernel too), or an unrelated view
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return -1;
        }
        int uses = 0;
        for (int k = j; k <= last; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cgraph->nodes[k]->src[s] == t;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, j)) {
            return -1;
        }
    }
    if (!(cgraph->nodes[last]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return -1;
    }
    return last;
}

static bool ink_scale_of(const ggml_tensor * t, const ggml_tensor ** src) {
    if (!t || t->op != GGML_OP_SCALE || t->type != GGML_TYPE_F32) {
        return false;
    }
    *src = t->src[0];
    return true;
}

// b*tanh(x/b) as SCALE(TANH(SCALE(x))): returns x and the three nodes
static bool ink_match_tanh_cap(ggml_tensor * t, const ggml_tensor ** x, ggml_tensor ** n3) {
    const ggml_tensor * th = nullptr;
    const ggml_tensor * s1 = nullptr;
    const ggml_tensor * src = nullptr;
    if (!ink_scale_of(t, &th) || !ink_is_unary(th, GGML_UNARY_OP_TANH)) {
        return false;
    }
    s1 = th->src[0];
    if (!ink_scale_of(s1, &src)) {
        return false;
    }
    n3[0] = const_cast<ggml_tensor *>(s1);
    n3[1] = const_cast<ggml_tensor *>(th);
    n3[2] = t;
    *x = src;
    return true;
}

// [INKSITUQ] the down MUL_MAT_ID that reads the SITU output `out` (node last) as src1: the next compute node after last (no-op
// views between), the output's only use, AI+ experts with the H128 activation (K % 256 != 0: quantize_act128), decode-size
// (<= 8 tokens). nullptr = none (the SITU kernel runs alone). GGML_CUDA_INKSITUQ=0 = off
static thread_local const ggml_tensor * g_ink_situq_plan_down = nullptr;   // plan mode: the consumer the last SITU match would feed

static const ggml_tensor * ink_situq_consumer(const ggml_cgraph * cgraph, int last, const ggml_tensor * out) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKSITUQ");
    if (!on || (out->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(cgraph, last) != 1) {
        return nullptr;
    }
    int j = last + 1;
    while (j < cgraph->n_nodes && j < last + 8 && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    if (j >= cgraph->n_nodes) {
        return nullptr;
    }
    const ggml_tensor * down = cgraph->nodes[j];
    if (down->op != GGML_OP_MUL_MAT_ID || down->src[1] != out || down->src[0] == out || down->src[2] == out ||
            !(down->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return nullptr;
    }
    const ggml_tensor * w   = down->src[0];
    const ggml_tensor * ids = down->src[2];
    const int64_t K = out->ne[0];
    if (ggml_ai4_rate(w->type) == 0 || !ggml_cuda_ai4_supported(down) || w->ne[0] != K || K % 128 != 0 || K % 256 == 0 ||
            K > INT_MAX || out->ne[2] != ids->ne[1] || ids->ne[1] > 8 || out->ne[1]*out->ne[2] > 65535 || out->ne[3] != 1) {
        return nullptr;
    }
    return down;
}

// the SITU run that starts at node i: its g, u, output, scale params and last node index (-1: none)
static int ink_situ_find(ggml_cgraph * cgraph, int i, const ggml_tensor ** g_out, const ggml_tensor ** u_out,
        ggml_tensor ** out_out, ink_situ_params * p_out, ggml_tensor ** set9 = nullptr) {
    ggml_tensor * first = cgraph->nodes[i];
    if (first->op != GGML_OP_SCALE && !ink_is_unary(first, GGML_UNARY_OP_SIGMOID)) {
        return -1;
    }
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 16; ++j) {
        ggml_tensor * out = cgraph->nodes[j];
        if (out->op != GGML_OP_MUL || out->type != GGML_TYPE_F32 || !ggml_is_contiguous(out)) {
            continue;
        }
        for (int act_first = 1; act_first >= 0; --act_first) {
            ggml_tensor * a4 = out->src[act_first ? 0 : 1];
            ggml_tensor * u3 = out->src[act_first ? 1 : 0];
            if (!a4 || a4->op != GGML_OP_MUL) {
                continue;
            }
            for (int sig_first = 0; sig_first <= 1; ++sig_first) {
                ggml_tensor * sg = a4->src[sig_first ? 0 : 1];
                ggml_tensor * a3 = a4->src[sig_first ? 1 : 0];
                ggml_tensor * na[3], * nu[3];
                const ggml_tensor * g = nullptr, * u = nullptr;
                if (!ink_is_unary(sg, GGML_UNARY_OP_SIGMOID) || !ink_match_tanh_cap(a3, &g, na) || sg->src[0] != g ||
                        !ink_match_tanh_cap(u3, &u, nu)) {
                    continue;
                }
                if (g->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 || g->nb[0] != sizeof(float) || u->nb[0] != sizeof(float) ||
                        !ggml_are_same_shape(g, out) || !ggml_are_same_shape(u, out) || out->ne[3] != 1 ||
                        ggml_is_contiguous(na[0]) == false || !ggml_are_same_shape(na[0], out) || !ggml_are_same_shape(nu[0], out) ||
                        !ggml_are_same_shape(sg, out) || !ggml_are_same_shape(a4, out)) {
                    continue;
                }
                ggml_tensor * set[9] = { na[0], na[1], na[2], sg, a4, nu[0], nu[1], nu[2], out };
                const int last = ink_run_check(cgraph, i, set, 9, out);
                if (last < 0 || ink_overlap(out, g) || ink_overlap(out, u)) {
                    continue;
                }
                ink_situ_params p;
                p.ga_s = ggml_get_op_params_f32(na[0], 0); p.ga_b = ggml_get_op_params_f32(na[0], 1);
                p.gb_s = ggml_get_op_params_f32(na[2], 0); p.gb_b = ggml_get_op_params_f32(na[2], 1);
                p.ua_s = ggml_get_op_params_f32(nu[0], 0); p.ua_b = ggml_get_op_params_f32(nu[0], 1);
                p.ub_s = ggml_get_op_params_f32(nu[2], 0); p.ub_b = ggml_get_op_params_f32(nu[2], 1);
                p.sig_first = sig_first;
                p.act_first = act_first;
                *g_out = g; *u_out = u; *out_out = out; *p_out = p;
                if (set9) {
                    for (int k = 0; k < 9; ++k) {
                        set9[k] = set[k];
                    }
                }
                return last;
            }
        }
    }
    return -1;
}

static int ggml_cuda_try_fuse_ink_situ(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_SITU");
    if (!on) {
        return 0;
    }
    const ggml_tensor * g = nullptr, * u = nullptr;
    ggml_tensor * out = nullptr;
    ink_situ_params p;
    const int last = ink_situ_find(cgraph, i, &g, &u, &out, &p);
    if (last < 0) {
        return 0;
    }
    const ggml_tensor * down = ink_situq_consumer(cgraph, last, out);
    if (!ctx) {
        g_ink_situq_plan_down = down;
        return last - i;
    }
    if (!down || !ggml_cuda_ink_situq_launch(*ctx, g, u, out, p, down)) {
        // [PREFILL-GLUE] opt-in: the same SITU values, plus a quantized copy for the consumer matmul
        if (!ggml_cuda_prefill_situ_launch(*ctx, cgraph, last, g, u, out, p)) {
            ggml_cuda_ink_situ(*ctx, g, u, out, p);
        }
    }
    return last - i;
}

// MUL(e [n, k, T], w [1, k, T]) -> CONT(PERMUTE(1, 0, 2, 3)) -> SUM_ROWS [-> RESHAPE]
static int ggml_cuda_try_fuse_ink_moe_wsum(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_WSUM");
    ggml_tensor * mul = cgraph->nodes[i];
    if (!on || mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || mul->ne[3] != 1 ||
            mul->ne[1] > WARP_SIZE || mul->ne[0]*mul->ne[2]*WARP_SIZE >= INT_MAX) {
        return 0;
    }
    const ggml_tensor * e = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    if (!ggml_are_same_shape(e, mul) || e->type != GGML_TYPE_F32 || e->nb[0] != sizeof(float) || w->type != GGML_TYPE_F32 ||
            w->ne[0] != 1 || w->ne[1] != mul->ne[1] || w->ne[2] != mul->ne[2] || w->ne[3] != 1) {
        return 0;
    }
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 6; ++j) {
        ggml_tensor * sum = cgraph->nodes[j];
        if (sum->op != GGML_OP_SUM_ROWS) {
            continue;
        }
        ggml_tensor * cont = sum->src[0];
        if (!cont || cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32) {
            return 0;
        }
        ggml_tensor * perm = cont->src[0];
        if (!ink_perm_is(perm, 1, 0, 2, 3) || perm->src[0] != mul || cont->ne[0] != mul->ne[1] ||
                cont->ne[1] != mul->ne[0] || cont->ne[2] != mul->ne[2] || !ggml_is_contiguous(sum)) {
            return 0;
        }
        ggml_tensor * set[3] = { mul, cont, sum };
        const int last = ink_run_check(cgraph, i, set, 3, sum);
        if (last < 0 || ink_overlap(sum, e) || ink_overlap(sum, w)) {
            return 0;
        }
        if (!ctx) {
            return last - i;
        }
        ggml_cuda_ink_moe_wsum(*ctx, e, w, sum);
        return last - i;
    }
    return 0;
}

static int ggml_cuda_try_fuse_ink_wconv(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i);

// [INKNVFP4K] NVFP4 MoE decode visit in two launches (nvfp4moe.cu): MUL_MAT_ID(gate_up) [RESHAPE REPEAT GET_ROWS MUL
// = per-expert scale], the SITU run on its gate/up views, MUL_MAT_ID(down) [+ scale], the weighted expert sum
// (MUL -> CONT(PERMUTE) -> SUM_ROWS). Bit-identical at one token while mmvq small_k keeps 4 warps (QC4_NWARPS_1).
// GGML_CUDA_NVFP4MOE=0 off; GGML_CUDA_INKGLUE_WSUM=0 also turns it off on layers that own the sum (not WCONV layers) (the sum is matched by that matcher).
// PREQ scratch: x as q8_1 right after the q8_1 SITU rows, in the rest of the f32 SITU output's memory (13 of its 36.9 KB per
// token; at T == 1 only for NVFP4MT, see ggml_cuda_nvfp4mt_t1); nullptr (gate_up CTAs quantize x) at T == 1 without NVFP4MT, with GGML_CUDA_NVFP4MOE_PREQ=0, or if it does not fit
static block_q8_1 * ggml_cuda_nvfp4moe_xq_slot(const ggml_tensor * act, int64_t T, int64_t n_used, int64_t K, int64_t F, bool is_q8_0) {
    const size_t act_q8 = (size_t) (T*n_used*(F/QK8_1))*sizeof(block_q8_1);
    const size_t x_q8   = (size_t) (T*(K/QK8_1))*sizeof(block_q8_1);
    if (!is_q8_0 && ((T < 2 && !ggml_cuda_nvfp4mt_t1() && !ggml_cuda_nk_nvfp4_tc_enabled()) || !ggml_cuda_nvfp4moe_preq())) {
        return nullptr;
    }
    if (act_q8 % 16 != 0 || act_q8 + x_q8 > ggml_nbytes(act)) {
        return nullptr;
    }
    return (block_q8_1 *) ((char *) act->data + act_q8);
}

// [GFFN-P9] (gffn-p9.cuh, GGML_CUDA_GFFN_P9=1, default off): NVFP4 MoE prefill gate_up MUL_MAT_ID, RESHAPE REPEAT
// GET_ROWS MUL (per-expert scale), then the SITU run on its gate (offset 0) and up (offset F) views, as one NVFP4PF GEMM
// that stores SITU(gate, up) into the SITU output. Taken only where the unfused run takes NVFP4PF at the fused scale-MMQ
// site (MMQ size, plain weights) and the fused SITU kernel (INKGLUE SITU on), so the output is that run's bytes.
static int ggml_cuda_try_fuse_gffn_p9(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool situ_on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_SITU");   // also off with GGML_CUDA_INKGLUE=0
    ggml_tensor * gu = cgraph->nodes[i];
    if (!ggml_cuda_gffn_p9_on() || !situ_on || gu->op != GGML_OP_MUL_MAT_ID || gu->src[0]->type != GGML_TYPE_NVFP4 ||
            gu->ne[2] < 512 || gu->type != GGML_TYPE_F32 || !ggml_is_contiguous(gu) || i + 5 >= cgraph->n_nodes) {
        return 0;
    }
    const int device = ctx ? ctx->device : ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_tensor * w_gu = gu->src[0];
    const ggml_tensor * x    = gu->src[1];
    const ggml_tensor * ids  = gu->src[2];
    const int64_t F = w_gu->ne[1]/2, ncols = x->ne[2];
    // the fused scale-MMQ site's conditions for NVFP4PF (else the unfused run is MMVQ / MMQ, other numerics)
    const bool bad_padding_clear = w_gu->buffer &&
        ggml_backend_buffer_get_usage(w_gu->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        ggml_nbytes(w_gu) != ggml_backend_buffer_get_alloc_size(w_gu->buffer, w_gu) && w_gu->view_src;
    if (ncols <= get_mmvq_mmid_max_batch(w_gu->type, cc) || bad_padding_clear ||
            !ggml_cuda_should_use_mmq(w_gu->type, cc, ncols, w_gu->ne[2])) {
        return 0;
    }
    // weights read by pointer: this device's plain CUDA buffer only (no moe-cache arena, split or compute buffer)
    if (!w_gu->buffer || w_gu->buffer->buft != ggml_backend_cuda_buffer_type(device) ||
            ggml_backend_buffer_get_usage(w_gu->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            ggml_cuda_moe_cache_device_supports(gu, device)) {
        return 0;
    }
    ggml_tensor * set[16];
    int n_set = 0;
    set[n_set++] = gu;
    int j = i + 1;
    if (cgraph->nodes[j]->op != GGML_OP_RESHAPE || cgraph->nodes[j + 1]->op != GGML_OP_REPEAT ||
            cgraph->nodes[j + 2]->op != GGML_OP_GET_ROWS || cgraph->nodes[j + 3]->op != GGML_OP_MUL) {
        return 0;
    }
    const ggml_tensor * s_gu = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[j], cgraph->nodes[j + 1], cgraph->nodes[j + 2],
        cgraph->nodes[j + 3], gu);
    if (!s_gu) {
        return 0;
    }
    for (int k = 0; k < 4; ++k) {
        set[n_set++] = cgraph->nodes[j + k];
    }
    ggml_tensor * gu_out = cgraph->nodes[j + 3];
    j += 4;
    // SITU on the gate (offset 0) and up (offset F) views of the scaled product
    const ggml_tensor * g = nullptr, * u = nullptr;
    ggml_tensor * act = nullptr;
    ink_situ_params sp;
    int last_situ = -1;
    for (int js = j; js < j + 3 && js < cgraph->n_nodes && last_situ < 0; ++js) {
        if (cgraph->nodes[js]->op != GGML_OP_VIEW) {
            last_situ = ink_situ_find(cgraph, js, &g, &u, &act, &sp, set + n_set);
            if (last_situ < 0) {
                break;
            }
        }
    }
    if (last_situ < 0 || !ggml_is_contiguous(gu_out) || g->view_src != gu_out || u->view_src != gu_out ||
            g->view_offs != 0 || u->view_offs != (size_t) F*sizeof(float) || g->nb[1] != gu_out->nb[1] ||
            u->nb[1] != gu_out->nb[1] || g->nb[2] != gu_out->nb[2] || u->nb[2] != gu_out->nb[2] ||
            !ggml_cuda_gffn_p9_supported(cc, gu, s_gu, act, sp)) {
        return 0;
    }
    n_set += 9;
    const int last = ink_run_check(cgraph, i, set, n_set, act);
    if (last < 0) {
        return 0;
    }
    if (!ctx) {
        return last - i;
    }
    // act is written while x, ids, the scale and the weights are read
    const ggml_tensor * reads[] = { x, ids, s_gu, w_gu };
    for (const ggml_tensor * rd : reads) {
        if (ink_overlap(act, rd)) {
            return 0;
        }
    }
    if (!ggml_cuda_gffn_p9_launch(*ctx, gu, s_gu, act, sp)) {
        return 0;
    }
    return last - i;
}

static int ggml_cuda_try_fuse_ink_nvfp4moe(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * gu = cgraph->nodes[i];
    if (gu->op != GGML_OP_MUL_MAT_ID) {
        return 0;
    }
    const ggml_type w_type = gu->src[0]->type;
    const bool is_q8_0 = w_type == GGML_TYPE_Q8_0 && ggml_cuda_nk_q8_0_tc_enabled();
    if (!is_q8_0 && (w_type != GGML_TYPE_NVFP4 || !ggml_cuda_nvfp4moe_enabled())) {
        return 0;
    }
    const int device = ctx ? ctx->device : ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_tensor * w_gu = gu->src[0];
    const ggml_tensor * x    = gu->src[1];
    const ggml_tensor * ids  = gu->src[2];
    const int64_t K = w_gu->ne[0], F = w_gu->ne[1]/2, n_used = gu->ne[1], T = gu->ne[2];
    const bool shape_ok = is_q8_0
        ? (ggml_cuda_nk_q8_0_tc_supported(cc, K, F, n_used) && T >= 1 && T <= 8)
        : (ggml_cuda_nvfp4moe_supported(cc, K, F, n_used) && T >= 1 && T <= ggml_cuda_nvfp4moe_max_tok());
    const size_t gu_row_bytes = is_q8_0 ? (size_t) (K/QK8_0)*sizeof(block_q8_0) : (size_t) (K/64)*36;
    if (!shape_ok || w_gu->ne[1] != 2*F ||
            gu->ne[0] != 2*F || gu->ne[3] != 1 || !ggml_is_contiguous(gu) || gu->type != GGML_TYPE_F32 ||
            w_gu->nb[0] != ggml_type_size(w_type) || w_gu->nb[1] != gu_row_bytes || w_gu->ne[3] != 1 ||
            x->type != GGML_TYPE_F32 || x->ne[0] != K || x->ne[1] != 1 || x->ne[2] != T || x->nb[0] != sizeof(float) ||
            x->nb[2] % sizeof(float) != 0 ||
            ids->type != GGML_TYPE_I32 || ids->ne[0] != n_used || ids->ne[1] != T || ids->nb[0] != sizeof(int32_t) ||
            ids->nb[1] % sizeof(int32_t) != 0 || w_gu->nb[2] % 4 != 0) {
        return 0;
    }
    // weights read by pointer: this device's plain CUDA buffer only (no moe-cache host arena, split or compute buffer)
    auto plain_weight = [device](const ggml_tensor * op, const ggml_tensor * w) {
        return w->buffer && w->buffer->buft == ggml_backend_cuda_buffer_type(device) &&
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            !ggml_cuda_moe_cache_device_supports(op, device);
    };
    // per-expert scale chain RESHAPE -> REPEAT -> GET_ROWS -> MUL (checked before the shared helper, which assumes it)
    auto scale_chain = [cgraph](int j0) {
        return j0 + 3 < cgraph->n_nodes && cgraph->nodes[j0]->op == GGML_OP_RESHAPE && cgraph->nodes[j0]->src[0] &&
            cgraph->nodes[j0 + 1]->op == GGML_OP_REPEAT && cgraph->nodes[j0 + 2]->op == GGML_OP_GET_ROWS &&
            cgraph->nodes[j0 + 3]->op == GGML_OP_MUL;
    };
    if (!plain_weight(gu, w_gu)) {
        return 0;
    }
    ggml_tensor * set[32];
    int n_set = 0;
    set[n_set++] = gu;
    int j = i + 1;
    // per-expert scale of gate_up
    const ggml_tensor * s_gu = nullptr;
    ggml_tensor * gu_out = gu;
    if (scale_chain(j)) {
        s_gu = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[j], cgraph->nodes[j + 1], cgraph->nodes[j + 2], cgraph->nodes[j + 3], gu);
        if (s_gu) {
            for (int k = 0; k < 4; ++k) {
                set[n_set++] = cgraph->nodes[j + k];
            }
            gu_out = cgraph->nodes[j + 3];
            j += 4;
        }
    }
    // SITU on the gate (offset 0) and up (offset F) views
    const ggml_tensor * g = nullptr, * u = nullptr;
    ggml_tensor * act = nullptr;
    ink_situ_params sp;
    int last_situ = -1;
    for (int js = j; js < j + 3 && js < cgraph->n_nodes && last_situ < 0; ++js) {
        if (cgraph->nodes[js]->op != GGML_OP_VIEW) {
            last_situ = ink_situ_find(cgraph, js, &g, &u, &act, &sp, set + n_set);
            if (last_situ < 0) {
                break;
            }
        }
    }
    if (last_situ < 0 || !ggml_is_contiguous(gu_out) || g->view_src != gu_out || u->view_src != gu_out || g->view_offs != 0 ||
            u->view_offs != (size_t) F*sizeof(float) || g->nb[1] != gu_out->nb[1] || u->nb[1] != gu_out->nb[1] ||
            g->nb[2] != gu_out->nb[2] || u->nb[2] != gu_out->nb[2] || act->ne[0] != F || act->ne[1] != n_used ||
            act->ne[2] != T || !ggml_is_contiguous(act)) {
        return 0;
    }
    n_set += 9;
    // down projection of the SITU output
    j = last_situ + 1;
    while (j < cgraph->n_nodes && j < last_situ + 3 && cgraph->nodes[j]->op != GGML_OP_MUL_MAT_ID) {
        ++j;
    }
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * dn = cgraph->nodes[j];
    const ggml_tensor * w_dn = dn->src[0];
    const size_t dn_row_bytes = is_q8_0 ? (size_t) (F/QK8_0)*sizeof(block_q8_0) : (size_t) (F/64)*36;
    if (dn->op != GGML_OP_MUL_MAT_ID || dn->src[1] != act || dn->src[2] != ids || w_dn->type != w_type ||
            w_dn->ne[0] != F || w_dn->ne[1] != K || w_dn->ne[2] != w_gu->ne[2] || w_dn->ne[3] != 1 ||
            w_dn->nb[0] != ggml_type_size(w_type) || w_dn->nb[1] != dn_row_bytes || w_dn->nb[2] % 4 != 0 ||
            !plain_weight(dn, w_dn) || dn->ne[0] != K || dn->ne[1] != n_used || dn->ne[2] != T ||
            !ggml_is_contiguous(dn) || dn->type != GGML_TYPE_F32) {
        return 0;
    }
    set[n_set++] = dn;
    ++j;
    const ggml_tensor * s_dn = nullptr;
    ggml_tensor * dn_out = dn;
    if (scale_chain(j)) {
        s_dn = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[j], cgraph->nodes[j + 1], cgraph->nodes[j + 2], cgraph->nodes[j + 3], dn);
        if (s_dn) {
            for (int k = 0; k < 4; ++k) {
                set[n_set++] = cgraph->nodes[j + k];
            }
            dn_out = cgraph->nodes[j + 3];
            j += 4;
        }
    }
    // weighted expert sum: left to the graph when the WCONV combine (sum + conv ring in one kernel) takes it, else fused
    if (j >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * wmul = cgraph->nodes[j];
    const bool own_sum = ggml_cuda_try_fuse_ink_wconv(nullptr, cgraph, j) <= 0;
    // the graph sums (WCONV layers, and MTSPLIT past 8 tokens when the own sum below does not match: a verify batch of
    // several users, which WCONV declines) after the fused gate_up + SITU + down
    const int n_set0 = n_set;
    auto graph_sum = [&]() -> int {
        n_set = n_set0;
        if (wmul->src[0] != dn_out || !ggml_is_contiguous(dn_out)) {
            return 0;
        }
        const ggml_tensor * out_node = dn_out;
        const int last = ink_run_check(cgraph, i, set, n_set, out_node);
        if (last < 0) {
            return 0;
        }
        if (!ctx) {
            return last - i;
        }
        const ggml_tensor * reads[] = { x, ids, s_gu, s_dn };
        for (const ggml_tensor * rd : reads) {
            if (rd && (ink_overlap(act, rd) || ink_overlap(dn_out, rd))) {
                return 0;
            }
        }
        if (ink_overlap(act, dn_out) || (uintptr_t) act->data % 16 != 0 || (uintptr_t) w_gu->data % 4 != 0 ||
                (uintptr_t) w_dn->data % 4 != 0) {
            return 0;
        }
        nvfp4moe_params P = {};
        P.w_gu = (const char *) w_gu->data; P.gu_nb1 = w_gu->nb[1]; P.gu_nb2 = w_gu->nb[2];
        P.w_dn = (const char *) w_dn->data; P.dn_nb1 = w_dn->nb[1]; P.dn_nb2 = w_dn->nb[2];
        P.s_gu = s_gu ? (const float *) s_gu->data : nullptr;
        P.s_dn = s_dn ? (const float *) s_dn->data : nullptr;
        P.x = (const float *) x->data; P.x_s2 = x->nb[2]/sizeof(float);
        P.ids = (const int32_t *) ids->data; P.ids_s1 = ids->nb[1]/sizeof(int32_t);
        P.act = (block_q8_1 *) act->data;
        P.xq = ggml_cuda_nvfp4moe_xq_slot(act, T, n_used, K, F, is_q8_0);
        P.e_out = (float *) dn_out->data;
        P.situ = sp;
        P.K = (int) K; P.F = (int) F; P.n_used = (int) n_used; P.T = (int) T; P.write_sum = 0;
        P.actf = (float *) act->data; P.acth = (half2 *) act->data; P.f32act = (!is_q8_0 && T == 1) ? ggml_cuda_nvfp4moe_f32act() : 0;
        if (P.f32act == 1 && (uintptr_t) x->data % 16 != 0) { P.f32act = 0; }  // gu1f reads x as float4
        if (is_q8_0) {
            if (!ggml_cuda_nk_q8_0_tc_launch(P, ctx->stream())) {
                return 0;
            }
        } else {
            ggml_cuda_nvfp4moe_launch(P, ctx->stream());
        }
        return last - i;
    };
    if (!own_sum) {
        return graph_sum();
    }
    const bool sum_fallback = T > 8 && ggml_cuda_nvfp4mt_split_enabled();  // MTSPLIT (opt-in)
    const int n_w = ggml_cuda_try_fuse_ink_moe_wsum(nullptr, cgraph, j);
    if (n_w <= 0 || wmul->src[0] != dn_out || !ggml_is_contiguous(dn_out)) {
        return sum_fallback ? graph_sum() : 0;
    }
    ggml_tensor * sum = cgraph->nodes[j + n_w];
    const ggml_tensor * rw = wmul->src[1];
    if (sum->op != GGML_OP_SUM_ROWS || sum->src[0]->op != GGML_OP_CONT || rw->nb[0] != sizeof(float) ||
            rw->nb[1] % sizeof(float) != 0 || rw->nb[2] % sizeof(float) != 0) {
        return sum_fallback ? graph_sum() : 0;
    }
    set[n_set++] = wmul;
    set[n_set++] = sum->src[0];
    set[n_set++] = sum;
    const int last = ink_run_check(cgraph, i, set, n_set, sum);
    if (last < 0) {
        return sum_fallback ? graph_sum() : 0;
    }
    if (!ctx) {
        return last - i;
    }
    // the kernels read x, ids, weights, scales and rw while they write act (q8_1 in the SITU output's memory), e_out
    // (the scaled down output, T > 1 or NVFP4MT at T == 1) and sum
    const ggml_tensor * reads[] = { x, ids, rw, s_gu, s_dn };
    const ggml_tensor * writes[] = { act, T > 1 ? dn_out : nullptr, sum };
    for (const ggml_tensor * wt : writes) {
        if (!wt) {
            continue;
        }
        for (const ggml_tensor * rd : reads) {
            if (rd && ink_overlap(wt, rd)) {
                return sum_fallback ? graph_sum() : 0;
            }
        }
        for (const ggml_tensor * wt2 : writes) {
            if (wt2 && wt2 != wt && ink_overlap(wt, wt2)) {
                return sum_fallback ? graph_sum() : 0;
            }
        }
    }
    if ((uintptr_t) act->data % 16 != 0 || (uintptr_t) w_gu->data % 4 != 0 || (uintptr_t) w_dn->data % 4 != 0) {
        return sum_fallback ? graph_sum() : 0;
    }
    nvfp4moe_params P = {};
    P.w_gu = (const char *) w_gu->data; P.gu_nb1 = w_gu->nb[1]; P.gu_nb2 = w_gu->nb[2];
    P.w_dn = (const char *) w_dn->data; P.dn_nb1 = w_dn->nb[1]; P.dn_nb2 = w_dn->nb[2];
    P.s_gu = s_gu ? (const float *) s_gu->data : nullptr;
    P.s_dn = s_dn ? (const float *) s_dn->data : nullptr;
    P.x = (const float *) x->data; P.x_s2 = x->nb[2]/sizeof(float);
    P.ids = (const int32_t *) ids->data; P.ids_s1 = ids->nb[1]/sizeof(int32_t);
    P.rw = (const float *) rw->data; P.rw_s1 = rw->nb[1]/sizeof(float); P.rw_s2 = rw->nb[2]/sizeof(float);
    P.act = (block_q8_1 *) act->data;
    P.xq = ggml_cuda_nvfp4moe_xq_slot(act, T, n_used, K, F, is_q8_0);
    P.e_out = (float *) dn_out->data;
    P.out = (float *) sum->data;
    P.situ = sp;
    P.K = (int) K; P.F = (int) F; P.n_used = (int) n_used; P.T = (int) T; P.write_sum = is_q8_0 ? 0 : 1;
    P.actf = (float *) act->data; P.acth = (half2 *) act->data; P.f32act = (!is_q8_0 && T == 1) ? ggml_cuda_nvfp4moe_f32act() : 0;
    if (P.f32act == 1 && (uintptr_t) x->data % 16 != 0) { P.f32act = 0; }  // gu1f reads x as float4
    // NVFP4MT at one token writes e_out (dn_out) like T > 1 and the weighted sum runs below; else dn1 writes the sum
    bool e_out_sum = T > 1;
    if (T == 1) {
        P.write_sum = 0;
        e_out_sum = (is_q8_0 ? ggml_cuda_nk_q8_0_tc_accepts(P) : (ggml_cuda_nk_nvfp4_tc_accepts(P) || ggml_cuda_nvfp4mt_accepts(P))) &&
            !ink_overlap(dn_out, act) && !ink_overlap(dn_out, sum);
        for (const ggml_tensor * rd : reads) {
            e_out_sum = e_out_sum && !(rd && ink_overlap(dn_out, rd));
        }
        P.write_sum = (is_q8_0 || e_out_sum) ? 0 : 1;
    }
    if (is_q8_0) {
        if (!e_out_sum || !ggml_cuda_nk_q8_0_tc_launch(P, ctx->stream())) {
            return 0;
        }
    } else {
        ggml_cuda_nvfp4moe_launch(P, ctx->stream());
    }
    if (e_out_sum) {
        ggml_cuda_ink_moe_wsum(*ctx, dn_out, rw, sum);
    }
    return last - i;
}

// [MUL(x, m) ->] L2_NORM -> SCALE: the Inkling q/k/r clips
static int ggml_cuda_try_fuse_ink_clip(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_CLIP");
    ggml_tensor * first = cgraph->nodes[i];
    if (!on || (first->op != GGML_OP_MUL && first->op != GGML_OP_L2_NORM)) {
        return 0;
    }
    ggml_tensor * mul = first->op == GGML_OP_MUL ? first : nullptr;
    int j = i + 1;
    ggml_tensor * l2 = mul ? nullptr : first;
    for (; mul && j < cgraph->n_nodes && j < i + 4 && !l2; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_L2_NORM) {
            l2 = cgraph->nodes[j];
        }
    }
    if (!l2 || (mul && l2->src[0] != mul)) {
        return 0;
    }
    ggml_tensor * sc = nullptr;
    for (int k = i + 1; k < cgraph->n_nodes && k < i + 6; ++k) {
        if (cgraph->nodes[k]->op == GGML_OP_SCALE && cgraph->nodes[k]->src[0] == l2) {
            sc = cgraph->nodes[k];
            break;
        }
    }
    if (!sc) {
        return 0;
    }
    const ggml_tensor * x = mul ? mul->src[0] : l2->src[0];
    const ggml_tensor * m = mul ? mul->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[0] >= 1024 || x->ne[2] > 65535 ||
            !ggml_are_same_shape(x, l2) || !ggml_are_same_shape(l2, sc) || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32 ||
            l2->type != GGML_TYPE_F32) {
        return 0;
    }
    if (m && (m->type != GGML_TYPE_F32 || !ggml_is_contiguous(m) || m->ne[0] != x->ne[0] || m->ne[1] != x->ne[1] ||
            m->ne[2] != 1 || m->ne[3] != 1 || !ggml_are_same_shape(mul, x))) {
        return 0;
    }
    ggml_tensor * set[3] = { mul ? mul : l2, l2, sc };
    const int n_set = mul ? 3 : 2;
    ggml_tensor * set2[2] = { l2, sc };
    const int last = ink_run_check(cgraph, i, mul ? set : set2, n_set, sc);
    if (last < 0) {
        return 0;
    }
    // an exact alias of x is safe (each warp reads its row before it writes it), any other overlap is not
    if ((ink_overlap(sc, x) && !(sc->data == x->data && ggml_are_same_layout(sc, x))) || (m && ink_overlap(sc, m))) {
        return 0;
    }
    float eps;
    memcpy(&eps, l2->op_params, sizeof(float));
    if (!ctx) {
        return last - i;
    }
    ggml_cuda_ink_clip(*ctx, x, m, sc, eps, ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1));
    return last - i;
}

// the Inkling relative-position mask chain (build_attn_rel dense + build_attn):
//   [PAD(bias) -> MUL_MAT ->] SUB(table, sinks) -> CONT(PERMUTE) -> GET_ROWS(rel_pos) -> CONT(PERMUTE) [-> CPY(mask)] -> ADD
//   [-> CPY F16]; GGML_CUDA_INKGLUE_REL=1 from SUB (exact), =2 (default) also PAD + MUL_MAT (fmaf chain; measured logprob-identical)
static int ggml_cuda_try_fuse_ink_rel(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const int mode = [] {
        if (!ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_REL")) {
            return 0;
        }
        const char * e = getenv("GGML_CUDA_INKGLUE_REL");
        return e ? atoi(e) : 2; // 2 is the default: greedy 512 x 3 logprob-identical to the unfused graph (rent1, 3090)
    }();
    ggml_tensor * first = cgraph->nodes[i];
    if (mode == 0 || (first->op != GGML_OP_SUB && !(mode == 2 && first->op == GGML_OP_PAD))) {
        return 0;
    }
    ggml_tensor * pad = nullptr, * mm = nullptr, * sub = nullptr;
    if (first->op == GGML_OP_PAD) {
        pad = first;
        for (int j = i + 1; j < cgraph->n_nodes && j < i + 4 && !mm; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT && cgraph->nodes[j]->src[0] == pad) {
                mm = cgraph->nodes[j];
            }
        }
        if (!mm) {
            return 0;
        }
        for (int j = i + 2; j < cgraph->n_nodes && j < i + 6 && !sub; ++j) {
            if (cgraph->nodes[j]->op == GGML_OP_SUB && cgraph->nodes[j]->src[0] == mm) {
                sub = cgraph->nodes[j];
            }
        }
        if (!sub) {
            return 0;
        }
        const ggml_tensor * b = pad->src[0];
        const ggml_tensor * r = mm->src[1];
        int32_t pp[9];
        memcpy(pp, pad->op_params, sizeof(pp));
        if (b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) || b->ne[0] > 32 || b->ne[2] != 1 || b->ne[3] != 1 ||
                pp[0] || pp[1] || pp[2] || pp[3] != 1 || pp[4] || pp[5] || pp[6] || pp[7] || pp[8] ||
                r->type != GGML_TYPE_F32 || r->nb[0] != sizeof(float) || r->ne[0] != b->ne[0] || r->ne[3] != 1 ||
                mm->type != GGML_TYPE_F32 || mm->ne[0] != b->ne[1] + 1) {
            return 0;
        }
    } else {
        sub = first;
    }
    const ggml_tensor * tab = sub->src[0];
    const ggml_tensor * sk  = sub->src[1];
    if (sub->type != GGML_TYPE_F32 || tab->type != GGML_TYPE_F32 || tab->nb[0] != sizeof(float) || !ggml_are_same_shape(tab, sub) ||
            sk->type != GGML_TYPE_F32 || sk->ne[0] != 1 || sk->ne[1] != sub->ne[1] || sk->ne[2] != sub->ne[2] || sk->ne[3] != 1 ||
            sub->ne[3] != 1) {
        return 0;
    }
    // follow the single-use chain
    auto next = [&](const ggml_tensor * src, ggml_op op, int from) -> ggml_tensor * {
        for (int j = from; j < cgraph->n_nodes && j < from + 6; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t->op == op && (t->src[0] == src || (t->src[0] && ggml_cuda_is_view_or_noop(t->src[0]) && t->src[0]->src[0] == src) ||
                    (t->src[0] && ggml_cuda_is_view_or_noop(t->src[0]) && t->src[0]->src[0] && ggml_cuda_is_view_or_noop(t->src[0]->src[0]) &&
                     t->src[0]->src[0]->src[0] == src))) {
                return t;
            }
        }
        return nullptr;
    };
    const int isub = [&] { for (int j = i; j < i + 8; ++j) { if (cgraph->nodes[j] == sub) return j; } return -1; }();
    if (isub < 0) {
        return 0;
    }
    ggml_tensor * c1 = next(sub, GGML_OP_CONT, isub + 1);
    if (!c1 || !ink_perm_is(c1->src[0], 1, 0, 2, 3) || c1->src[0]->src[0] != sub || c1->ne[0] != sub->ne[1] || c1->ne[1] != sub->ne[0] || c1->ne[2] != sub->ne[2]) {
        return 0;
    }
    ggml_tensor * gr = nullptr;
    for (int j = isub + 2; j < cgraph->n_nodes && j < isub + 8 && !gr; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_GET_ROWS && cgraph->nodes[j]->src[0] == c1) {
            gr = cgraph->nodes[j];
        }
    }
    // INKATTN visit: the table itself is the output (the INKREL FA node reads it): PAD + MUL_MAT + SUB + CONT in one
    // launch, same fmaf chain as the dense fused mask. GGML_CUDA_INKGLUE_RELTAB=0 = off
    auto table_only = [&]() -> int {
        static const bool tab_on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_RELTAB");
        if (!tab_on || !pad || c1->type != GGML_TYPE_F32 || !ggml_is_contiguous(c1) || sub->ne[2] > 65535 ||
                (sub->ne[1]*pad->src[0]->ne[0] + sub->ne[1])*sizeof(float) > 32768) {
            return 0;
        }
        ggml_tensor * tset[4] = { pad, mm, sub, c1 };
        const int tlast = ink_run_check(cgraph, i, tset, 4, c1);
        if (tlast < 0 || ink_overlap(c1, sk) || ink_overlap(c1, pad->src[0]) || ink_overlap(c1, mm->src[1])) {
            return 0;
        }
        if (ctx) {
            // [INKPREFILL] inkreltab2.cu: same table, bit-identical, several tokens per block (GGML_CUDA_INK_RELTAB2=0 off).
            // Decode widths (T <= 8) keep ggml_cuda_ink_rel_table, which tries the T5 vec kernel first (GGML_CUDA_INK_RELTAB_VEC).
            if (ggml_cuda_ink_rel_table2_enabled() && sub->ne[2] > 8 &&
                    8*(sub->ne[1]*(pad->src[0]->ne[0] + 1) + sub->ne[1])*sizeof(float) <= 48*1024) {
                ggml_cuda_ink_rel_table2(*ctx, pad->src[0], mm->src[1], sk, c1);
            } else {
                ggml_cuda_ink_rel_table(*ctx, pad->src[0], mm->src[1], sk, c1);
            }
        }
        return tlast - i;
    };
    if (!gr) {
        return table_only();
    }
    // [FUSE RELTABFULL] (default on, GGML_CUDA_FUSE_RELTABFULL=0 = off): when the whole mask chain does not fuse at
    // decode widths (a full-attention visit with the far / near split: the table has a second reader, the far LSE
    // constant), the table part still runs as the one-launch table above instead of PAD, MUL_MAT, SUB and CONT
    static const bool tab_full = [] {
        const char * e = getenv("GGML_CUDA_FUSE_RELTABFULL");
        return !e || !*e || atoi(e) != 0;
    }();
    auto gr_refuse = [&]() -> int {
        return tab_full && sub->ne[2] <= 8 ? table_only() : 0;
    };
    const ggml_tensor * rp = gr->src[1];
    const int64_t H = sub->ne[1], T = sub->ne[2];
    if (T > 65535 || (pad && (H*pad->src[0]->ne[0] + H)*sizeof(float) > 32768)) {
        return gr_refuse();
    }
    if (rp->type != GGML_TYPE_I32 || rp->nb[0] != sizeof(int32_t) || rp->ne[1] != T || rp->ne[2] != 1 || rp->ne[3] != 1 ||
            gr->type != GGML_TYPE_F32) {
        return gr_refuse();
    }
    const int64_t n_kv = rp->ne[0];
    ggml_tensor * c2 = nullptr;
    for (int j = isub + 3; j < cgraph->n_nodes && j < isub + 10 && !c2; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CONT && ink_perm_is(t->src[0], 2, 0, 1, 3)) {
            const ggml_tensor * v = t->src[0]->src[0];
            while (v && v != gr && v->op == GGML_OP_RESHAPE) {
                v = v->src[0];
            }
            if (v == gr) {
                c2 = t;
            }
        }
    }
    if (!c2 || c2->type != GGML_TYPE_F32 || c2->ne[0] != n_kv || c2->ne[1] != T || c2->ne[2] != H || c2->ne[3] != 1) {
        return gr_refuse();
    }
    ggml_tensor * add = nullptr;
    for (int j = isub + 4; j < cgraph->n_nodes && j < isub + 12 && !add; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_ADD && (t->src[0] == c2 || t->src[1] == c2)) {
            add = t;
        }
    }
    if (!add || add->type != GGML_TYPE_F32 || !ggml_are_same_shape(add, c2)) {
        return gr_refuse();
    }
    ggml_tensor * mcast = add->src[0] == c2 ? add->src[1] : add->src[0];
    const ggml_tensor * mask = mcast;
    const bool has_mcast = mcast->op == GGML_OP_CPY && mcast->type == GGML_TYPE_F32 && mcast->src[0]->type == GGML_TYPE_F16 &&
            ggml_are_same_shape(mcast, mcast->src[0]);
    if (has_mcast) {
        mask = mcast->src[0];
    }
    if ((mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16) || mask->nb[0] != ggml_element_size(mask) ||
            mask->ne[0] != n_kv || mask->ne[1] != T || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return gr_refuse();
    }
    ggml_tensor * out = add;
    for (int j = isub + 5; j < cgraph->n_nodes && j < isub + 14; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0] == add && t->type == GGML_TYPE_F16 && ggml_is_contiguous(t) && ggml_are_same_shape(t, add)) {
            out = t;
            break;
        }
    }
    if (!ggml_is_contiguous(out)) {
        return gr_refuse();
    }
    ggml_tensor * set[10];
    int n_set = 0;
    if (pad) {
        set[n_set++] = pad;
        set[n_set++] = mm;
    }
    set[n_set++] = sub;
    set[n_set++] = c1;
    set[n_set++] = gr;
    set[n_set++] = c2;
    if (has_mcast) {
        set[n_set++] = mcast;
    }
    set[n_set++] = add;
    if (out != add) {
        set[n_set++] = out;
    }
    const int last = ink_run_check(cgraph, i, set, n_set, out);
    if (last < 0 || ink_overlap(out, tab) || ink_overlap(out, sk) || ink_overlap(out, rp) || ink_overlap(out, mask) ||
            (pad && (ink_overlap(out, pad->src[0]) || ink_overlap(out, mm->src[1])))) {
        return gr_refuse();
    }
    if (!ctx) {
        return last - i;
    }
    if (pad) {
        ggml_cuda_ink_rel_mask(*ctx, nullptr, pad->src[0], mm->src[1], sk, rp, mask, out);
    } else {
        ggml_cuda_ink_rel_mask(*ctx, tab, nullptr, nullptr, sk, rp, mask, out);
    }
    return last - i;
}

// the Inkling short-conv epilogue: SSM_CONV (planned conv ring) [-> RESHAPE] -> ADD(x, conv) -> SCALE, in the ring kernel
static int ggml_cuda_try_fuse_ink_conv_epi(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_CONV");
    ggml_tensor * conv = cgraph->nodes[i];
    // [CONVRING4U] n_seqs > 1 only with GGML_CUDA_CONV_RING_MU_EPI=1 (the ring kernel then indexes res per sequence)
    if (!on || conv->op != GGML_OP_SSM_CONV || conv->type != GGML_TYPE_F32 ||
            (conv->ne[2] != 1 && !ggml_cuda_conv_ring_mu_epi_enabled())) {
        return 0;
    }
    ggml_tensor * add = nullptr;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 4 && !add; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op != GGML_OP_ADD) {
            continue;
        }
        for (int k = 0; k < 2; ++k) {
            const ggml_tensor * v = t->src[k];
            while (v && v != conv && ggml_cuda_is_view_or_noop(v)) {
                v = v->src[0];
            }
            if (v == conv) {
                add = t;
            }
        }
    }
    if (!add || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || ggml_nelements(add) != ggml_nelements(conv)) {
        return 0;
    }
    const ggml_tensor * cv = add->src[0];
    while (cv && cv != conv && ggml_cuda_is_view_or_noop(cv)) {
        cv = cv->src[0];
    }
    const ggml_tensor * x = cv == conv ? add->src[1] : add->src[0];
    const ggml_tensor * cs = cv == conv ? add->src[0] : add->src[1];
    if (!ggml_are_same_shape(x, add) || !ggml_are_same_shape(cs, add) || !ggml_is_contiguous(cs)) {
        return 0;
    }
    ggml_tensor * sc = nullptr;
    for (int j = i + 2; j < cgraph->n_nodes && j < i + 6 && !sc; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SCALE && cgraph->nodes[j]->src[0] == add) {
            sc = cgraph->nodes[j];
        }
    }
    if (!sc || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || !ggml_are_same_shape(sc, add)) {
        return 0;
    }
    // then the residual ADD(res, sc) when it is the scaled value's only use (GGML_CUDA_INKGLUE_CONVRES=0 = stop at the SCALE)
    static const bool res_on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_CONVRES");
    if (res_on) {
        ggml_tensor * add2 = nullptr;
        for (int j = i + 3; j < cgraph->n_nodes && j < i + 8 && !add2; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_ADD && (t->src[0] == sc) != (t->src[1] == sc)) {
                add2 = t;
            }
        }
        if (add2 && add2->type == GGML_TYPE_F32 && ggml_is_contiguous(add2) && ggml_are_same_shape(add2, sc)) {
            const ggml_tensor * res = add2->src[0] == sc ? add2->src[1] : add2->src[0];
            ggml_tensor * set4[4] = { conv, add, sc, add2 };
            const int last4 = ink_run_check(cgraph, i, set4, 4, add2);
            const bool res_ok = res->type == GGML_TYPE_F32 && ggml_is_contiguous(res) && ggml_are_same_shape(res, add2) &&
                (res->data == add2->data || !ink_overlap(add2, res));
            if (last4 >= 0 && res_ok && !ink_overlap(add2, x) && !ink_overlap(add2, conv->src[1])) {
                if (!ctx) {
                    return last4 - i;
                }
                if (ggml_cuda_op_ssm_conv_ring_epi(*ctx, conv, x, add2, ggml_get_op_params_f32(sc, 0),
                        ggml_get_op_params_f32(sc, 1), res)) {
                    return last4 - i;
                }
                return 0;
            }
        }
    }
    ggml_tensor * set[3] = { conv, add, sc };
    const int last = ink_run_check(cgraph, i, set, 3, sc);
    if (last < 0 || ink_overlap(sc, x) || ink_overlap(sc, conv->src[1])) {
        return 0;
    }
    if (!ctx) {
        return last - i;
    }
    if (!ggml_cuda_op_ssm_conv_ring_epi(*ctx, conv, x, sc, ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1))) {
        return 0;
    }
    return last - i;
}

// DEPTH_MIX [-> RESHAPE] -> RMS_NORM -> MUL(weight): the norm of the mixed row in the mix kernel (1 row per block, the
// rms_norm_f32<1024> scalar sum and expressions); the mix output stays an output
static const ggml_tensor * ink_through_views(const ggml_tensor * t);
static int g_ink_fire_mixq = 0;

static int ggml_cuda_try_fuse_ink_mix_norm(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_MIXNORM") &&
        !(getenv("GGML_CUDA_RMS_NORM_VEC") && atoi(getenv("GGML_CUDA_RMS_NORM_VEC")) != 0);
    ggml_tensor * mix = cgraph->nodes[i];
    if (!on || mix->op != GGML_OP_DEPTH_MIX || mix->type != GGML_TYPE_F32 || mix->src[1]->ne[1] != 1 || !ggml_is_contiguous(mix) ||
            mix->ne[0] < 1024) {
        return 0;
    }
    // [FUSE MIXNORMV] (default on; GGML_CUDA_FUSE_MIXNORMV=0 = off): also through a whole-tensor VIEW of the mixed rows
    // (the one-query mix of a sliding-window visit reaches its input norm through the row view of input 0)
    static const bool view_on = [] {
        const char * e = getenv("GGML_CUDA_FUSE_MIXNORMV");
        return !e || !*e || atoi(e) != 0;
    }();
    auto whole_view = [&](const ggml_tensor * v) {
        return view_on && v->op == GGML_OP_VIEW && v->view_offs == 0 && v->src[0] && ggml_is_contiguous(v) &&
            ggml_is_contiguous(v->src[0]) && ggml_nelements(v) == ggml_nelements(v->src[0]) && v->type == v->src[0]->type;
    };
    ggml_tensor * norm = nullptr;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 4 && !norm; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_RMS_NORM) {
            const ggml_tensor * v = t->src[0];
            while (v && v != mix && (v->op == GGML_OP_RESHAPE || whole_view(v))) {
                v = v->src[0];
            }
            if (v == mix) {
                norm = t;
            }
        }
    }
    if (!norm || !ggml_are_same_shape(norm->src[0], norm) || norm->ne[0] != mix->ne[0] || ggml_nrows(norm) != ggml_nrows(mix) ||
            !ggml_is_contiguous(norm->src[0])) {
        return 0;
    }
    ggml_tensor * mul = nullptr;
    for (int j = i + 2; j < cgraph->n_nodes && j < i + 6 && !mul; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_MUL && t->src[0] == norm) {
            mul = t;
        }
    }
    if (!mul || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || !ggml_are_same_shape(mul, norm)) {
        return 0;
    }
    const ggml_tensor * w = mul->src[1];
    if (w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != mix->ne[0] || ggml_nrows(w) != 1) {
        return 0;
    }
    ggml_tensor * set[3] = { mix, norm, mul };
    const int last = ink_run_check(cgraph, i, set, 3, mul, mix);
    if (last < 0 || ink_overlap(mul, mix) || ink_overlap(mul, w) || ink_overlap(mul, mix->src[0]) || ink_overlap(mul, mix->src[1]) ||
            (mix->src[2] && ink_overlap(mul, mix->src[2]))) {
        return 0;
    }
    if (!ctx) {
        return last - i;
    }
    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));
    // [MIXQ] the AI+ MUL_MAT_ID (H256 activations, one token) that reads the normed row later in the layer gets its
    // activation from this launch (depth-mix.cu, rq4::quantize_act_body); GGML_CUDA_INKGLUE_MIXQ=0 = off
    static const bool mixq_on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_MIXQ");
    ggml_tensor * mm = nullptr;
    const int K = (int) mul->ne[0];
    if (mixq_on && ggml_nrows(mul) == 1 && K % 256 == 0 && K <= 32*256 && ctx->curr_stream_no == 0 && !ctx->scratch_borrowed &&
            ((uintptr_t) mul->data & 15) == 0) {
        for (int j = last + 1; j < cgraph->n_nodes && j < last + 48 && !mm; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_MUL_MAT_ID && ink_through_views(t->src[1]) == mul && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                    ggml_ai4_rate(t->src[0]->type) != 0 && t->src[1]->ne[0] == K && t->src[1]->ne[1] == 1 &&
                    t->src[2]->ne[1] == 1 && t->src[1]->data == mul->data) {
                mm = t;
            }
            if (!mm && !ggml_cuda_is_view_or_noop(t) && ink_overlap(t, mul)) {
                break; // something rewrites the normed row before its consumer
            }
        }
    }
    int8_t * aq = nullptr;
    float  * as = nullptr;
    if (mm && !ggml_cuda_ink_ai4_preq_alloc(*ctx, 1, K, 1, &aq, &as)) {
        mm = nullptr;
    }
    // [PREFILL-GLUE] opt-in: prompt rows also leave a quantized copy of the normed rows for the consumer matmul (mul is
    // always written; the copy is only taken by a consumer whose src1 / shape / layout match exactly)
    int pf_kf = 0;
    if (!mm && ggml_cuda_prefill_try_mix_norm_actq(*ctx, cgraph, last, mul, pf_kf, &aq, &as)) {
        if (ggml_cuda_depth_mix_norm(*ctx, mix, w, mul, eps, aq, as, pf_kf)) {
            ctx->fusion_stats.prefill_mix_actq++;
            return last - i;
        }
        // nothing was launched: drop the entry and run the plain fused mix-norm below
        ggml_cuda_prefill_invalidate_ptr(*ctx, mul->data, ggml_nbytes(mul));
        aq = nullptr;
        as = nullptr;
    }
    if (!ggml_cuda_depth_mix_norm(*ctx, mix, w, mul, eps, aq, as)) {
        if (mm) {
            ggml_cuda_ink_ai4_preq_release();
        }
        return 0;
    }
    if (mm) {
        ggml_cuda_ink_ai4_preq_set(mm, mul->data, 1, K, 1, aq, as);
        g_ink_fire_mixq++;
    }
    return last - i;
}

// MUL_MAT x n (2..8) back to back on one f32 activation, Q8_0 weights, one column, plain MMVQ route -> one grouped
// MMVQ launch (bit-identical; the model orders the products sharing an input next to each other).
// GGML_CUDA_INKGLUE_MMG=0 = off
static int ggml_cuda_try_fuse_ink_mmgroup(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    // [MMGV] (INKGLUE) the same at verify widths: a src1 of 5..8 columns, grouped by ggml_cuda_mul_mat_vec_q_group_nc.
    // GGML_CUDA_INKGLUE_MMGV=0 = off
    static const bool on   = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_MMG");
    static const bool on_v = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_MMGV");
    if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes || cgraph->nodes[i + 1]->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    const ggml_tensor * src1 = cgraph->nodes[i]->src[1];
    const int64_t nc = src1->ne[1];
    if (!(nc == 1 ? on : (on_v && nc >= 5 && nc <= 8))) {
        return 0;
    }
    auto ok = [&](const ggml_tensor * mm) {
        const ggml_tensor * w = mm->src[0];
        return mm->op == GGML_OP_MUL_MAT && mm->src[1] == src1 && w->type == GGML_TYPE_Q8_0 && mm->type == GGML_TYPE_F32 &&
            src1->type == GGML_TYPE_F32 && src1->ne[2] == 1 && src1->ne[3] == 1 && ggml_is_contiguous(src1) &&
            mm->ne[1] == nc && mm->ne[2] == 1 && mm->ne[3] == 1 &&
            w->ne[0] == src1->ne[0] && w->ne[2] == 1 && w->ne[3] == 1 && ggml_is_contiguous(w) && ggml_is_contiguous(mm) &&
            w->ne[1] <= INT_MAX && w->buffer &&
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
            ggml_get_op_params_i32(mm, 1) == 0 && (mm->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ggml_cuda_mul_mat_route(w, src1, mm, cc, warp_size) == GGML_CUDA_MM_ROUTE_MMVQ;
    };
    if (!ok(cgraph->nodes[i])) {
        return 0;
    }
    int j = i + 1;
    while (j < cgraph->n_nodes && j - i < 8 && ok(cgraph->nodes[j])) {
        ++j;
    }
    const int n = j - i;
    if (n < 2) {
        return 0;
    }
    if (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_GLU || cgraph->nodes[j]->op == GGML_OP_ADD)) {
        for (int k = i; k < j; ++k) {
            if (cgraph->nodes[j]->src[0] == cgraph->nodes[k] || cgraph->nodes[j]->src[1] == cgraph->nodes[k]) {
                return 0; // keep the existing MUL_MAT + GLU / bias ADD fusions
            }
        }
    }
    if (ctx) {
        for (int k = 0; k < n; ++k) {
            for (int l = 0; l < n; ++l) {
                if (ink_overlap(cgraph->nodes[i + k], cgraph->nodes[i + l]->src[1]) ||
                        (k != l && ink_overlap(cgraph->nodes[i + k], cgraph->nodes[i + l]))) {
                    return 0;
                }
            }
        }
        if (!(nc == 1 ? ggml_cuda_mul_mat_vec_q_group(*ctx, cgraph->nodes + i, n)
                      : ggml_cuda_mul_mat_vec_q_group_nc(*ctx, cgraph->nodes + i, n))) {
            return 0;
        }
    }
    return n - 1;
}

// [LGM] LOOP_GATE x G (2..4) of one shape and weight type, no-op views between, none reading another's output -> one
// down + one apply launch (loop-gate.cu's per-gate arithmetic, bit-identical). The model makes the Q, K and V gates of a
// looped visit adjacent. GGML_CUDA_INKGLUE_LGM=0 = off
static int ggml_cuda_try_fuse_ink_lgmulti(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_LGM");
    ggml_tensor * g0 = cgraph->nodes[i];
    if (!on || g0->op != GGML_OP_LOOP_GATE || !ggml_cuda_loop_gate_supported(g0) || g0->src[0]->ne[1] < 1 ||
            g0->type != GGML_TYPE_F32 || !ggml_is_contiguous(g0)) {
        return 0;
    }
    ggml_tensor * gates[INK_MULTI_MAX] = { g0 };
    int G = 1;
    int last = i;
    for (int j = i + 1; j < cgraph->n_nodes && G < INK_MULTI_MAX; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_LOOP_GATE) {
            if (!ggml_cuda_loop_gate_supported(t) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                    t->src[0]->ne[0] != g0->src[0]->ne[0] || t->src[0]->ne[1] != g0->src[0]->ne[1] ||
                    t->src[2]->ne[1] != g0->src[2]->ne[1] || t->src[2]->type != g0->src[2]->type ||
                    t->src[4]->type != g0->src[2]->type) {
                break;
            }
            bool dep = false;
            for (int k = 0; k < G; ++k) {
                for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                    const ggml_tensor * v = t->src[s];
                    while (v && v->view_src) {
                        v = v->view_src;
                    }
                    dep |= t->src[s] == gates[k] || v == gates[k];
                }
            }
            if (dep) {
                break;
            }
            gates[G++] = t;
            last = j;
        } else if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    if (G < 2) {
        return 0;
    }
    for (int k = 0; k < G; ++k) {
        for (int l = 0; l < G; ++l) {
            for (int s = 0; s < 5; ++s) {
                if (ink_overlap(gates[k], gates[l]->src[s])) {
                    return 0;
                }
            }
            if (k != l && ink_overlap(gates[k], gates[l])) {
                return 0;
            }
        }
    }
    if (ctx && !ggml_cuda_ink_loop_gate_multi(*ctx, gates, G)) {
        return 0;
    }
    return last - i;
}

// diagnostic (GGML_CUDA_INKGLUE_DUMP): the source line of the last RELMERGE / NORMQ refusal, written next to the node in
// the dump; eval-time refusals (after the plan matched) are also logged, at most 16 times
static int g_why_rm = 0;
static int g_why_nq = 0;
static int ink_why(int & v, const int line, const bool eval) {
    v = line;
    static const bool dump = getenv("GGML_CUDA_INKGLUE_DUMP") != nullptr;
    static int n_log = 0;
    if (eval && dump && n_log < 16) {
        n_log++;
        GGML_LOG_WARN("INKGLUE eval-time refusal at ggml-cuda.cu:%d\n", line);
    }
    return 0;
}

// [NORMQ] (RMS_NORM -> MUL(gamma)) x G (1..4: one f32 row each, or 5..8 rows each with NORMQV, same width, no-op views between), then MUL_MAT x n (1..8,
// Q8_0, plain MMVQ route, each reading one of the MUL outputs) -> one norm kernel (rms_norm_f32's scalar arithmetic and
// block size; writes the f32 rows and, for rows a product reads, their q8_1 exactly as quantize_q8_1) + one grouped MMVQ
// (mul_mat_vec_q's body per product). Bit-identical. GGML_CUDA_INKGLUE_NORMQ=0 = off
static int ggml_cuda_try_fuse_ink_normq(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_NORMQ") &&
        !(getenv("GGML_CUDA_RMS_NORM_VEC") && atoi(getenv("GGML_CUDA_RMS_NORM_VEC")) != 0);
    if (!on || cgraph->nodes[i]->op != GGML_OP_RMS_NORM) {
        return 0;
    }
    const int64_t ncols = cgraph->nodes[i]->ne[0];
    if (ncols < 1024 || ncols > INT_MAX || ncols % QK8_1 != 0) {
        return ink_why(g_why_nq, __LINE__, false);
    }
    // [NORMQV] (INKGLUE) the same at verify widths: each norm is 5..8 contiguous rows (one per token), the products run
    // grouped at that width (ggml_cuda_mul_mat_vec_q_group_nc_pre). GGML_CUDA_INKGLUE_NORMQV=0 = off
    static const bool on_v = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_NORMQV");
    const int64_t nr = ggml_nrows(cgraph->nodes[i]->src[0]);
    if (!(nr == 1 || (on_v && nr >= 5 && nr <= 8 && cgraph->nodes[i]->src[0]->ne[1] == nr))) {
        return ink_why(g_why_nq, __LINE__, false);
    }
    const ggml_tensor * xs[INK_MULTI_MAX];
    const ggml_tensor * gs[INK_MULTI_MAX];
    ggml_tensor *       outs[INK_MULTI_MAX];
    float               eps[INK_MULTI_MAX];
    int G = 0;
    int j = i;
    while (j + 1 < cgraph->n_nodes) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_RMS_NORM) {
            if (G == INK_MULTI_MAX) {
                return ink_why(g_why_nq, __LINE__, false);
            }
            ggml_tensor * mul = cgraph->nodes[j + 1];
            const ggml_tensor * x = t->src[0];
            if (mul->op != GGML_OP_MUL || (mul->src[0] != t && mul->src[1] != t) || mul->src[0] == mul->src[1]) {
                return ink_why(g_why_nq, __LINE__, false);
            }
            const ggml_tensor * gamma = mul->src[0] == t ? mul->src[1] : mul->src[0];
            if (t->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || gamma->type != GGML_TYPE_F32 ||
                    x->ne[0] != ncols || ggml_nrows(x) != nr || x->ne[1] != nr || !ggml_is_contiguous(x) || !ggml_are_same_shape(x, t) ||
                    !ggml_are_same_shape(mul, t) || !ggml_is_contiguous(mul) || !ggml_is_contiguous(gamma) ||
                    gamma->ne[0] != ncols || ggml_nrows(gamma) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                    ggml_node_get_use_count(cgraph, j) != 1) {
                return ink_why(g_why_nq, __LINE__, false);
            }
            memcpy(&eps[G], t->op_params, sizeof(float));
            if (!(eps[G] >= 0.0f)) {
                return ink_why(g_why_nq, __LINE__, false);
            }
            xs[G] = x; gs[G] = gamma; outs[G] = mul;
            ++G;
            j += 2;
        } else if (G > 0 && ggml_cuda_is_view_or_noop(t)) {
            ++j;
        } else {
            break;
        }
    }
    if (G == 0) {
        return ink_why(g_why_nq, __LINE__, false);
    }
    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    ggml_tensor * mms[8];
    int src_of[8];
    int n = 0;
    bool used[INK_MULTI_MAX] = {};
    for (; j < cgraph->n_nodes && n < 8; ++j) {
        ggml_tensor * mm = cgraph->nodes[j];
        if (mm->op != GGML_OP_MUL_MAT) {
            break;
        }
        int k = -1;
        for (int l = 0; l < G; ++l) {
            k = mm->src[1] == outs[l] ? l : k;
        }
        const ggml_tensor * w = mm->src[0];
        if (k < 0 || w->type != GGML_TYPE_Q8_0 || mm->type != GGML_TYPE_F32 || w->ne[0] != ncols || w->ne[2] != 1 || w->ne[3] != 1 ||
                mm->ne[1] != nr || mm->ne[2] != 1 || mm->ne[3] != 1 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(mm) || w->ne[1] > INT_MAX || !w->buffer ||
                ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
                ggml_get_op_params_i32(mm, 1) != 0 || !(mm->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                ggml_cuda_mul_mat_route(w, mm->src[1], mm, cc, warp_size) != GGML_CUDA_MM_ROUTE_MMVQ) {
            break;
        }
        src_of[n] = k;
        used[k] = true;
        mms[n++] = mm;
    }
    if (n == 0) {
        return ink_why(g_why_nq, __LINE__, false);
    }
    const int last = j - 1;
    if (j < cgraph->n_nodes && (cgraph->nodes[j]->op == GGML_OP_GLU || cgraph->nodes[j]->op == GGML_OP_ADD)) {
        for (int k = 0; k < n; ++k) {
            if (cgraph->nodes[j]->src[0] == mms[k] || cgraph->nodes[j]->src[1] == mms[k]) {
                return ink_why(g_why_nq, __LINE__, false); // keep the existing MUL_MAT + GLU / bias ADD fusions
            }
        }
    }
    // the norm kernel runs all rows at once: a row's output may alias only its own input exactly
    for (int k = 0; k < G; ++k) {
        for (int l = 0; l < G; ++l) {
            const bool same = outs[k]->data == xs[l]->data && ggml_nbytes(outs[k]) == ggml_nbytes(xs[l]);
            if ((ink_overlap(outs[k], xs[l]) && (k != l || !same)) || ink_overlap(outs[k], gs[l]) ||
                    (k != l && ink_overlap(outs[k], outs[l]))) {
                return ink_why(g_why_nq, __LINE__, false);
            }
        }
    }
    for (int k = 0; k < n; ++k) {
        for (int l = 0; l < n; ++l) {
            if (k != l && ink_overlap(mms[k], mms[l])) {
                return ink_why(g_why_nq, __LINE__, false);
            }
        }
    }
    if (!ctx) {
        return last - i;
    }
    // borrowed scratch is preflighted for one activation per MUL_MAT (ggml_cuda_borrowed_plan): stay unfused there
    if (ctx->scratch_borrowed && G*nr > 1) {
        return ink_why(g_why_nq, __LINE__, true);
    }
    auto group = [&](const void * const * vy) {
        return nr == 1 ? ggml_cuda_mul_mat_vec_q_group_pre(*ctx, mms, n, vy) : ggml_cuda_mul_mat_vec_q_group_nc_pre(*ctx, mms, n, vy);
    };
    if (!group(nullptr)) {
        return ink_why(g_why_nq, __LINE__, true);
    }
    const int64_t ncols_padded = GGML_PAD(ncols, MATRIX_ROW_PADDING);
    const size_t  q8_row       = ncols_padded*sizeof(block_q8_1)/QK8_1;
    ggml_cuda_pool_alloc<char> q8(ctx->pool(), q8_row*G*nr);
    void * q8p[INK_MULTI_MAX];
    const bool a16 = ggml_cuda_nk_dense_tc_group(*ctx, mms, n, true) || ggml_cuda_q8a16_group(*ctx, mms, n, true); // f32 norm output: no q8_1 rows
    for (int k = 0; k < G; ++k) {
        q8p[k] = used[k] && !a16 ? q8.get() + k*nr*q8_row : nullptr;
    }
    const void * vy[8];
    for (int k = 0; k < n; ++k) {
        vy[k] = q8p[src_of[k]];
    }
    if (!ggml_cuda_ink_rms_norm_mul_multi(*ctx, xs, gs, outs, q8p, eps, G)) {
        return ink_why(g_why_nq, __LINE__, true);
    }
    if (!group(vy)) {
        GGML_ABORT("INKGLUE NORMQ: grouped MMVQ refused after the norm ran");
    }
    return last - i;
}

// [PREP] the q / k / r clips ([MUL(x, m) ->] L2_NORM -> SCALE [-> MUL(tau)]) and the v RMS_NORM rows of a decode visit,
// back to back (the model orders them), in one launch; the k and v SET_ROWS into an F16 / F32 cache a few nodes later
// are written by the same launch and skipped when reached (nothing in between reads or writes the cache or the rows).
// GGML_CUDA_INKGLUE_PREP=0 = off
static thread_local std::vector<const ggml_tensor *> g_ink_prep_skip;

static bool ggml_cuda_ink_prep_skip(const ggml_tensor * node) {
    if (node->op != GGML_OP_SET_ROWS || g_ink_prep_skip.empty()) {
        return false;
    }
    for (size_t k = 0; k < g_ink_prep_skip.size(); ++k) {
        if (g_ink_prep_skip[k] == node) {
            g_ink_prep_skip.erase(g_ink_prep_skip.begin() + k);
            return true;
        }
    }
    return false;
}

static const ggml_tensor * ink_base(const ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static int ink_next_real(const ggml_cgraph * cgraph, int j) {
    while (j < cgraph->n_nodes && ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
        ++j;
    }
    return j;
}

static int ggml_cuda_try_fuse_ink_prep(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_PREP");
    if (!on) {
        return 0;
    }
    const ggml_op op0 = cgraph->nodes[i]->op;
    if (op0 != GGML_OP_MUL && op0 != GGML_OP_L2_NORM && op0 != GGML_OP_RMS_NORM) {
        return 0;
    }
    ink_prep_args a{};
    ggml_tensor * outs[INK_PREP_MAX_JOBS];   // each job's final tensor
    ggml_tensor * mids[INK_PREP_MAX_JOBS];   // a tau job's SCALE output (written too), else nullptr
    int last = -1;
    int j = i;
    int rows = 0;
    auto single_use = [&](const ggml_tensor * t, int idx) {
        return !(t->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(cgraph, idx) == 1;
    };
    while (a.n < INK_PREP_MAX_JOBS) {
        if (a.n > 0) {
            j = ink_next_real(cgraph, j);
        }
        if (j >= cgraph->n_nodes) {
            break;
        }
        ggml_tensor * t = cgraph->nodes[j];
        ink_prep_job & J = a.job[a.n];
        J = ink_prep_job{};
        mids[a.n] = nullptr;
        const int last0 = last;
        const ggml_tensor * x = nullptr;
        if (t->op == GGML_OP_RMS_NORM) {
            x = t->src[0];
            if (t->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[3] != 1 ||
                    x->ne[0] > 256 || !ggml_are_same_shape(x, t) || !ggml_is_contiguous(t)) {
                break;
            }
            J.kind = 1;
            memcpy(&J.eps, t->op_params, sizeof(float));
            J.dst = (float *) t->data;
            outs[a.n] = t;
            last = j;
            j = j + 1;
        } else if (t->op == GGML_OP_MUL || t->op == GGML_OP_L2_NORM) {
            ggml_tensor * mul = t->op == GGML_OP_MUL ? t : nullptr;
            int jl = j;
            if (mul) {
                jl = ink_next_real(cgraph, j + 1);
                if (jl >= cgraph->n_nodes || !single_use(mul, j)) {
                    break;
                }
            }
            ggml_tensor * l2 = cgraph->nodes[jl];
            if (l2->op != GGML_OP_L2_NORM || (mul && l2->src[0] != mul)) {
                break;
            }
            const int js = ink_next_real(cgraph, jl + 1);
            if (js >= cgraph->n_nodes || !single_use(l2, jl)) {
                break;
            }
            ggml_tensor * sc = cgraph->nodes[js];
            if (sc->op != GGML_OP_SCALE || sc->src[0] != l2) {
                break;
            }
            x = mul ? mul->src[0] : l2->src[0];
            const ggml_tensor * m = mul ? mul->src[1] : nullptr;
            if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[3] != 1 || x->ne[0] > 256 ||
                    !ggml_are_same_shape(x, l2) || !ggml_are_same_shape(l2, sc) || !ggml_is_contiguous(sc) ||
                    sc->type != GGML_TYPE_F32 || l2->type != GGML_TYPE_F32) {
                break;
            }
            if (m && (m->type != GGML_TYPE_F32 || !ggml_is_contiguous(m) || m->ne[0] != x->ne[0] || m->ne[1] != x->ne[1] ||
                    m->ne[2] != 1 || m->ne[3] != 1 || !ggml_are_same_shape(mul, x) || mul->type != GGML_TYPE_F32)) {
                break;
            }
            J.kind = 0;
            J.m = m ? (const float *) m->data : nullptr;
            memcpy(&J.eps, l2->op_params, sizeof(float));
            J.s = ggml_get_op_params_f32(sc, 0);
            J.b = ggml_get_op_params_f32(sc, 1);
            J.dst = (float *) sc->data;
            outs[a.n] = sc;
            last = js;
            j = js + 1;
            // the tau MUL right after
            const int jt = ink_next_real(cgraph, j);
            if (jt < cgraph->n_nodes) {
                ggml_tensor * tm = cgraph->nodes[jt];
                const ggml_tensor * tau = tm->op == GGML_OP_MUL ? (tm->src[0] == sc ? tm->src[1] : tm->src[1] == sc ? tm->src[0] : nullptr) : nullptr;
                if (tau && tm->src[0] == sc && tau->type == GGML_TYPE_F32 && ggml_is_contiguous(tau) && tau->ne[0] == 1 &&
                        tau->ne[1] == 1 && tau->ne[2] == x->ne[2] && tau->ne[3] == 1 && ggml_are_same_shape(tm, sc) &&
                        ggml_is_contiguous(tm) && tm->type == GGML_TYPE_F32 && single_use(sc, js)) {
                    J.tau  = (const float *) tau->data;
                    J.dst2 = (float *) tm->data;
                    mids[a.n] = sc;
                    outs[a.n] = tm;
                    last = jt;
                    j = jt + 1;
                }
            }
        } else {
            break;
        }
        J.x = (const float *) x->data;
        J.ncols = (int) x->ne[0];
        J.nrows = (int) x->ne[1];
        J.nch   = (int) x->ne[2];
        J.sx1 = x->nb[1]/sizeof(float);
        J.sx2 = x->nb[2]/sizeof(float);
        J.row0 = rows;
        if (x->nb[1] % sizeof(float) || x->nb[2] % sizeof(float) || (int64_t) J.nrows*J.nch > 4096) {
            last = last0; // this job is not run: its nodes are not consumed
            break;
        }
        rows += J.nrows*J.nch;
        a.n++;
    }
    if (a.n < 2) {
        return 0;
    }
    // every job's inputs are produced before the run and its outputs alias nothing else of the run (an exact alias of
    // its own x is safe: each lane reads its values before it writes them)
    for (int kk = 0; kk < 2*a.n; ++kk) {
        const int k = kk % a.n;
        const ggml_tensor * o = kk < a.n ? outs[k] : mids[k];
        if (!o || !o->data) {
            continue;
        }
        for (int l = 0; l < a.n; ++l) {
            const ink_prep_job & L = a.job[l];
            const char * o0 = (const char *) o->data;
            const char * o1 = o0 + ggml_nbytes(o);
            const char * x0 = (const char *) L.x;
            const char * x1 = x0 + ((int64_t) (L.nch - 1)*L.sx2 + (int64_t) (L.nrows - 1)*L.sx1 + L.ncols)*sizeof(float);
            if (o0 < x1 && x0 < o1 && !(k == l && o0 == x0 && L.sx1 == L.ncols && L.sx2 == (int64_t) L.ncols*L.nrows)) {
                return 0;
            }
            if (k != l && (ink_overlap(o, outs[l]) || (mids[l] && ink_overlap(o, mids[l])))) {
                return 0;
            }
            // the clip weight and tau are read by the kernel too (either may be a computed activation)
            const char * m0 = (const char *) L.m;
            const char * t0 = (const char *) L.tau;
            if ((m0 && o0 < m0 + (int64_t) L.ncols*L.nrows*sizeof(float) && m0 < o1) ||
                    (t0 && o0 < t0 + (int64_t) L.nch*sizeof(float) && t0 < o1)) {
                return 0;
            }
        }
    }
    // the k / v SET_ROWS after the run
    ggml_tensor * sr[2] = { nullptr, nullptr };
    int n_sr = 0;
    for (int s2 = last + 1; s2 < cgraph->n_nodes && s2 <= last + 64 && n_sr < 2; ++s2) {
        ggml_tensor * t = cgraph->nodes[s2];
        if (t->op != GGML_OP_SET_ROWS || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (ggml_cuda_kv_stream_runtime_from_tensor(t) != nullptr) {
            break; // a streamed KV cache: its SET_ROWS also maintain the mirror
        }
        const ggml_tensor * src = t->src[0];
        const ggml_tensor * idx = t->src[1];
        int k = -1;
        for (int l = 0; l < a.n; ++l) {
            if (ink_base(src) == ink_base(outs[l]) && src->data == outs[l]->data) {
                k = l;
            }
        }
        if (k < 0) {
            continue;
        }
        ink_prep_job & J = a.job[k];
        if (J.cache || J.tau || src->type != GGML_TYPE_F32 || !ggml_is_contiguous(src) || src->ne[0] != (int64_t) J.ncols*J.nrows ||
                src->ne[1] != J.nch || src->ne[2] != 1 || src->ne[3] != 1 || idx->type != GGML_TYPE_I64 || idx->ne[0] != J.nch ||
                !ggml_is_contiguous(idx) || (t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32) ||
                t->ne[0] != src->ne[0] || t->nb[0] != ggml_type_size(t->type) || t->ne[2] != 1 || t->ne[3] != 1) {
            break;
        }
        // nothing between the run and this SET_ROWS may touch the cache or the row, or produce the indices
        const ggml_tensor * cache = ink_base(t);
        bool clean = true;
        for (int q = i; q < s2 && clean; ++q) {
            const ggml_tensor * n2 = cgraph->nodes[q];
            if (ggml_cuda_is_view_or_noop(n2)) {
                continue; // the k_cur / cache views of cpy_k; a real reader of the cache is caught by its sources
            }
            if (ink_base(n2) == ink_base(idx) || ink_base(n2) == cache || (q > last && n2->data && ink_overlap(n2, outs[k]))) {
                clean = false;
            }
            for (int si = 0; si < GGML_MAX_SRC && n2->src[si] && clean; ++si) {
                if (ink_base(n2->src[si]) == cache) {
                    clean = false;
                }
            }
        }
        if (!clean) {
            break;
        }
        J.cache     = (char *) t->data;
        J.cache_nb1 = t->nb[1];
        J.cache_f16 = t->type == GGML_TYPE_F16;
        J.idx       = (const int64_t *) idx->data;
        sr[n_sr++]  = t;
    }
    if (!ctx) {
        return last - i;
    }
    ggml_cuda_ink_prep(*ctx, a, rows);
    for (int k = 0; k < n_sr; ++k) {
        g_ink_prep_skip.push_back(sr[k]);
    }
    return last - i;
}

// [WCONV] the Inkling MoE combine: MUL(e, w) -> CONT(PERMUTE) -> SUM_ROWS (the weighted expert sum) -> CONCAT(state, sum^T)
// [-> CPY windows] -> SSM_CONV -> ADD(sum, conv) -> SCALE -> ADD(res, .): the weighted sum, the planned conv ring (with its
// state windows) and the epilogue + residual in one launch (inkcomb.cu, the same arithmetic as the unfused nodes). The model
// makes this one contiguous run at decode. Only a ring the plan accepted (its CONCAT and windows are skipped) is fused.
// GGML_CUDA_INKGLUE_WCONV=0 = off
static thread_local const std::vector<uint8_t> * g_ink_ring_skip = nullptr;

static const ggml_tensor * ink_through_views(const ggml_tensor * t) {
    while (t && ggml_cuda_is_view_or_noop(t) && t->src[0]) {
        t = t->src[0];
    }
    return t;
}


static int ggml_cuda_try_fuse_ink_wconv(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_WCONV");
    const bool mt_on = ggml_cuda_ink_wsum_conv_mt_enabled();
    ggml_tensor * mul = cgraph->nodes[i];
    if (!on || mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) ||
            mul->ne[2] < 1 || mul->ne[2] > (mt_on ? GGML_CUDA_CONV_RING_MAX_T : 1) ||
            mul->ne[3] != 1 || mul->ne[1] > WARP_SIZE) {
        return 0;
    }
    const int64_t n_t = mul->ne[2];
    const ggml_tensor * e = mul->src[0];
    const ggml_tensor * w = mul->src[1];
    if (!ggml_are_same_shape(e, mul) || e->type != GGML_TYPE_F32 || e->nb[0] != sizeof(float) || w->type != GGML_TYPE_F32 ||
            w->ne[0] != 1 || w->ne[1] != mul->ne[1] || w->ne[2] != n_t || w->ne[3] != 1) {
        return 0;
    }
    ggml_tensor * cont = nullptr, * sum = nullptr, * cc = nullptr, * conv = nullptr, * add = nullptr, * sc = nullptr,
                * add2 = nullptr;
    // Multi-token ring snapshots may emit CPY or CONT+SET_ROWS per window (up to 2*GGML_CUDA_CONV_RING_MAX_WIN nodes)
    constexpr int MAX_WIN_NODES = 2 * GGML_CUDA_CONV_RING_MAX_WIN;
    ggml_tensor * wins[MAX_WIN_NODES];
    int n_wins = 0;
    const int jmax = std::min(cgraph->n_nodes, i + 50);
    for (int j = i + 1; j < jmax && !add2; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (!sum) {
            if (t->op == GGML_OP_CONT && ink_perm_is(t->src[0], 1, 0, 2, 3) && t->src[0]->src[0] == mul && !cont) {
                cont = t;
                continue;
            }
            if (t->op == GGML_OP_SUM_ROWS && cont && t->src[0] == cont) {
                sum = t;
                continue;
            }
            return 0;
        }
        if (!cc) {
            if (t->op == GGML_OP_CONCAT && ink_through_views(t->src[1]) == sum) {
                cc = t;
                continue;
            }
            return 0;
        }
        if (!conv) {
            if (n_wins < MAX_WIN_NODES) {
                if ((t->op == GGML_OP_CPY || t->op == GGML_OP_CONT) && ink_through_views(t->src[0]) == cc) {
                    wins[n_wins++] = t;
                    continue;
                }
                if (t->op == GGML_OP_SET_ROWS) {
                    const ggml_tensor * sr_src = ink_through_views(t->src[0]);
                    bool from_win = (sr_src == cc);
                    for (int k = 0; !from_win && k < n_wins; ++k) {
                        if (sr_src == wins[k]) {
                            from_win = true;
                        }
                    }
                    if (from_win) {
                        wins[n_wins++] = t;
                        continue;
                    }
                }
            }
            if (t->op == GGML_OP_SSM_CONV && t->src[0] == cc) {
                conv = t;
                continue;
            }
            return 0;
        }
        if (!add) {
            if (t->op == GGML_OP_ADD) {
                const ggml_tensor * a0 = ink_through_views(t->src[0]);
                const ggml_tensor * a1 = ink_through_views(t->src[1]);
                if ((a0 == sum && a1 == conv) || (a0 == conv && a1 == sum)) {
                    add = t;
                    continue;
                }
            }
            return 0;
        }
        if (!sc) {
            if (t->op == GGML_OP_SCALE && t->src[0] == add) {
                sc = t;
                continue;
            }
            return 0;
        }
        if (t->op == GGML_OP_ADD && (t->src[0] == sc) != (t->src[1] == sc)) {
            add2 = t;
            continue;
        }
        return 0;
    }
    const int64_t ne_tot = mul->ne[0] * n_t;
    if (!add2 || cont->ne[0] != mul->ne[1] || cont->ne[1] != mul->ne[0] || cont->ne[2] != n_t ||
            !ggml_is_contiguous(sum) || ggml_nelements(sum) != ne_tot ||
            conv->ne[0] != mul->ne[0] || conv->ne[1] != n_t || conv->ne[2] != 1 ||
            add->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || add2->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(add2) || ggml_nelements(add2) != ne_tot || ggml_nelements(add) != ne_tot ||
            ggml_nelements(sc) != ne_tot) {
        return 0;
    }
    const ggml_tensor * res = add2->src[0] == sc ? add2->src[1] : add2->src[0];
    if (res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || ggml_nelements(res) != ne_tot) {
        return 0;
    }
    ggml_tensor * set[8 + MAX_WIN_NODES] = { mul, cont, sum, cc, conv, add, sc, add2 };
    int n_set = 8;
    for (int k = 0; k < n_wins; ++k) {
        set[n_set++] = wins[k];
    }
    const int last = ink_run_check(cgraph, i, set, n_set, add2);
    if (last < 0) {
        return 0;
    }
    if (!ctx) {
        return last - i;
    }
    // eval: the CONCAT and every window node (CPY / CONT / SET_ROWS) must be skipped by the ring plan (the kernel does them),
    // and the output overlaps nothing the kernel reads (res exactly is fine)
    if (!g_ink_ring_skip || (int) g_ink_ring_skip->size() <= last) {
        return 0;
    }
    for (int j = i; j <= last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (t == cc) {
            if (!(*g_ink_ring_skip)[j]) {
                return 0;
            }
            continue;
        }
        for (int k = 0; k < n_wins; ++k) {
            if (t == wins[k] && !(*g_ink_ring_skip)[j]) {
                return 0;
            }
        }
    }
    const ggml_tensor * reads[5] = { e, w, cc->src[0], conv->src[1], sum };
    for (const ggml_tensor * r : reads) {
        if (ink_overlap(add2, r)) {
            return 0;
        }
    }
    if (res->data != add2->data && ink_overlap(add2, res)) {
        return 0;
    }
    if (ink_overlap(sum, e) || ink_overlap(sum, w) || ink_overlap(sum, cc->src[0]) || ink_overlap(sum, res)) {
        return 0;
    }
    const float sc_s = ggml_get_op_params_f32(sc, 0);
    const float sc_b = ggml_get_op_params_f32(sc, 1);
    if (mt_on && ggml_cuda_ink_wsum_conv_mt(*ctx, e, w, sum, conv, add2, sc_s, sc_b, res)) {
        return last - i;
    }
    if (n_t == 1 && ggml_cuda_ink_wsum_conv(*ctx, e, w, sum, conv, add2, sc_s, sc_b, res)) {
        return last - i;
    }
    return 0;
}

// [FUSE-WO] SURGE3 (GGML_CUDA_Q8TC_FUSEWO=1, default off): the Inkling attention output at verify widths,
// MUL_MAT(Q8_0 wo, attn) -> CONCAT(state, mm^T) [-> window CPY / SET_ROWS] -> SSM_CONV -> ADD(mm, conv) -> SCALE
// [-> ADD(res, .)], as one Q8TC launch whose CTAs finish their 16 output channels with the conv ring epilogue
// (q8tc-fwo.cu; the arithmetic of ssm_conv_ring_f32 epi). Only a ring the plan accepted (CONCAT + windows skipped).
static int ggml_cuda_try_fuse_q8tc_fwo(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_q8tc_fusewo_on()) {
        return 0;
    }
    ggml_tensor * mm = cgraph->nodes[i];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_Q8_0 || mm->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(mm) || mm->ne[1] < 1 || mm->ne[1] > GGML_CUDA_CONV_RING_MAX_T || mm->ne[2] != 1 ||
            mm->ne[3] != 1 || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return 0;
    }
    const int64_t n_t = mm->ne[1];
    constexpr int MAX_WIN_NODES = 2 * GGML_CUDA_CONV_RING_MAX_WIN;
    ggml_tensor * wins[MAX_WIN_NODES];
    int n_wins = 0;
    ggml_tensor * cc = nullptr, * conv = nullptr, * add = nullptr, * sc = nullptr, * add2 = nullptr;
    const int jmax = std::min(cgraph->n_nodes, i + 48);
    for (int j = i + 1; j < jmax && !add2; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(t)) {
            continue;
        }
        if (!cc) {
            if (t->op == GGML_OP_CONCAT && ink_through_views(t->src[1]) == mm) {
                cc = t;
                continue;
            }
            return 0;
        }
        if (!conv) {
            if (n_wins < MAX_WIN_NODES) {
                if ((t->op == GGML_OP_CPY || t->op == GGML_OP_CONT) && ink_through_views(t->src[0]) == cc) {
                    wins[n_wins++] = t;
                    continue;
                }
                if (t->op == GGML_OP_SET_ROWS) {
                    const ggml_tensor * sr_src = ink_through_views(t->src[0]);
                    bool from_win = sr_src == cc;
                    for (int k = 0; !from_win && k < n_wins; ++k) {
                        from_win = sr_src == wins[k];
                    }
                    if (from_win) {
                        wins[n_wins++] = t;
                        continue;
                    }
                }
            }
            if (t->op == GGML_OP_SSM_CONV && t->src[0] == cc) {
                conv = t;
                continue;
            }
            return 0;
        }
        if (!add) {
            if (t->op == GGML_OP_ADD) {
                const ggml_tensor * a0 = ink_through_views(t->src[0]);
                const ggml_tensor * a1 = ink_through_views(t->src[1]);
                if ((a0 == mm && a1 == conv) || (a0 == conv && a1 == mm)) {
                    add = t;
                    continue;
                }
            }
            return 0;
        }
        if (!sc) {
            if (t->op == GGML_OP_SCALE && t->src[0] == add) {
                sc = t;
                continue;
            }
            return 0;
        }
        if (t->op == GGML_OP_ADD && (t->src[0] == sc) != (t->src[1] == sc)) {
            add2 = t; // the residual ADD(res, scaled)
            continue;
        }
        break; // no residual here: the run ends at the SCALE
    }
    const int64_t ne_tot = mm->ne[0] * n_t;
    if (!sc || conv->ne[0] != mm->ne[0] || conv->ne[1] != n_t || conv->ne[2] != 1 || conv->src[1]->ne[0] != 4 ||
            conv->src[1]->type != GGML_TYPE_F32 || conv->src[1]->nb[0] != sizeof(float) ||
            add->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || ggml_nelements(add) != ne_tot ||
            !ggml_is_contiguous(sc) || ggml_nelements(sc) != ne_tot || mm->ne[0] % 16 != 0) {
        return 0;
    }
    ggml_tensor * out = add2 ? add2 : sc;
    const ggml_tensor * res = nullptr;
    if (add2) {
        res = add2->src[0] == sc ? add2->src[1] : add2->src[0];
        if (add2->type != GGML_TYPE_F32 || !ggml_is_contiguous(add2) || ggml_nelements(add2) != ne_tot ||
                res->type != GGML_TYPE_F32 || !ggml_is_contiguous(res) || ggml_nelements(res) != ne_tot) {
            return 0;
        }
    }
    ggml_tensor * set[7 + MAX_WIN_NODES] = { mm, cc, conv, add, sc };
    int n_set = 5;
    if (add2) {
        set[n_set++] = add2;
    }
    for (int k = 0; k < n_wins; ++k) {
        set[n_set++] = wins[k];
    }
    // every pattern node but out is used only inside the run (the kernel still stores mm)
    const int last = ink_run_check(cgraph, i, set, n_set, out);
    if (last < 0) {
        return 0;
    }
    if (!ctx) {
        return last - i;
    }
    const int device = ctx->device;
    const int ccap = ggml_cuda_info().devices[device].cc;
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    if (!w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(device) ||
            ggml_cuda_nk_dense_tc_enabled() ||
            ggml_cuda_mul_mat_route(w, y, mm, ccap, ggml_cuda_info().devices[device].warp_size) != GGML_CUDA_MM_ROUTE_MMVQ) {
        return 0; // only where the node would take the MMVQ -> Q8A16 -> Q8TC path
    }
    if (!g_ink_ring_skip || (int) g_ink_ring_skip->size() <= last) {
        return 0;
    }
    for (int j = i; j <= last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        bool need = t == cc;
        for (int k = 0; k < n_wins; ++k) {
            need |= t == wins[k];
        }
        if (need && !(*g_ink_ring_skip)[j]) {
            return 0;
        }
    }
    // writes: mm, out, the windows (per channel, after that channel's state read, as the ring kernel). Other CTAs still read
    // y, w, the state and the conv weight while one writes
    const ggml_tensor * reads[4] = { y, w, cc->src[0], conv->src[1] };
    for (const ggml_tensor * r : reads) {
        if (ink_overlap(out, r) || ink_overlap(mm, r)) {
            return 0;
        }
    }
    // out may be mm exactly (ggml-alloc runs ADD / SCALE in place on mm): each address is then written by its own lane after warp 0's mm store
    if ((out->data != mm->data && ink_overlap(out, mm)) || (out->data == mm->data && ggml_nbytes(out) != ggml_nbytes(mm)) || (res && ((res->data != out->data && ink_overlap(out, res)) || ink_overlap(mm, res)))) {
        return 0;
    }
    for (auto & e : ctx->conv_rings) {
        if (e.conv != conv) {
            continue;
        }
        if (e.args.x != (const float *) mm->data || e.args.x_nb1 != (int64_t) sizeof(float) ||
                (n_t > 1 && e.args.x_nb0 != (int64_t) mm->nb[1])) {
            return 0;
        }
        q8tc_epi ep{};
        ep.ring    = e.args;
        ep.w       = (const float *) conv->src[1]->data;
        ep.w_nb1   = (int) conv->src[1]->nb[1];
        ep.out     = (float *) out->data;
        ep.out_nb1 = (int) (mm->ne[0] * sizeof(float));
        ep.scale   = ggml_get_op_params_f32(sc, 0);
        ep.bias    = ggml_get_op_params_f32(sc, 1);
        ep.res     = res ? (const float *) res->data : nullptr;
        if (!ggml_cuda_q8tc_fwo(*ctx, w, y, mm, ep)) {
            return 0;
        }
        e.used = true;
        ctx->fusion_stats.conv_ring++;
        static bool logged = false;
        if (!logged) {
            logged = true;
            GGML_LOG_INFO("%s: GGML_CUDA_Q8TC_FUSEWO: %s + %s fused (T = %d, %d windows, residual %s)\n", __func__, w->name,
                    conv->name, (int) n_t, e.args.n_win, res ? "yes" : "no");
        }
        return last - i;
    }
    return 0;
}

// [INKROUTER] decode MoE router: MUL_MAT(BF16 ffn_gate_inp, x) + the sigmoid topk-moe chain behind it (the nodes the
// "//topk-moe" block of ggml_cuda_try_fuse takes at i + 1) in one launch (inkrouter.cu). The logits replay the MMVF
// reduction ggml_cuda_mul_mat runs for this product and the selection is topk_moe_cuda's own device code, so logits, ids
// and weights are bit-identical to the unfused MMVF + topk-moe pair. GGML_CUDA_INKROUTER=0 = off
static int ggml_cuda_try_fuse_ink_router(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKROUTER");
    ggml_tensor * mm = cgraph->nodes[i];
    if (!on || mm->op != GGML_OP_MUL_MAT || i + 1 >= cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * y = mm->src[1];
    // [FUSE ROUTERT] (fuse-routert.cuh, default on): also 2..8 rows
    const int64_t n_rows = y->ne[1];
    const bool    multi  = n_rows > 1;
    if (multi && (!ggml_cuda_fuse_routert_on() || n_rows > GGML_CUDA_ROUTERT_MAX_ROWS)) {
        return 0;
    }
    if (w->type != GGML_TYPE_BF16 || y->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            n_rows < 1 || y->ne[2] != 1 || y->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(y) || !ggml_is_contiguous(mm) ||
            mm->ne[0] != w->ne[1] || ggml_nrows(mm) != n_rows || ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE) {
        return 0;
    }
    const int device = ggml_cuda_get_device();
    if (!w->buffer || w->buffer->buft != ggml_backend_cuda_buffer_type(device) ||
            ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return 0; // a weight in this device's plain CUDA buffer only
    }
    const int cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    if (!multi && ggml_cuda_mul_mat_route(w, y, mm, cc, warp_size) != GGML_CUDA_MM_ROUTE_MMVF) {
        return 0; // the logits replay mul_mat_vec_f (2..8 rows: its per-column sums whatever route the node would take)
    }

    ggml_tensor * gating = cgraph->nodes[i + 1];
    if (gating->op != GGML_OP_UNARY || ggml_get_unary_op(gating) != GGML_UNARY_OP_SIGMOID || gating->src[0] != mm) {
        return 0;
    }
    ggml_cuda_topk_moe_args args;
    if (!ggml_cuda_topk_moe_fusion(cgraph, i + 1, args) || !args.sigmoid || args.delayed_softmax || args.n_groups != 0) {
        return 0;
    }

    // the "//topk-moe" block's op list, with the MUL_MAT in front
    std::vector<ggml_op> ops;
    ops.reserve(16);
    ops.insert(ops.end(), { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_RESHAPE });
    const ggml_tensor * bias = nullptr;
    if (args.prob_bias) {
        ops.push_back(GGML_OP_ADD);
        bias = cgraph->nodes[i + ops.size() - 1]->src[1];
    }
    ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
    int out_nodes[2];
    out_nodes[0] = i + ops.size() - 2;
    ggml_tensor * ids = cgraph->nodes[out_nodes[0]];
    const ggml_tensor * clamp = nullptr;
    const ggml_tensor * scale = nullptr;
    if (args.norm) {
        ops.insert(ops.end(),
                   { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
        clamp = cgraph->nodes[i + ops.size() - 3];
    }
    if (args.scale) {
        ops.push_back(GGML_OP_SCALE);
        scale = cgraph->nodes[i + ops.size() - 1];
    }
    out_nodes[1] = i + ops.size() - 1;
    if (out_nodes[1] >= cgraph->n_nodes) {
        return 0;
    }
    ggml_tensor * weights = cgraph->nodes[out_nodes[1]];

    if (!ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) ||
            !ggml_cuda_should_use_topk_moe(gating, mm, weights, ids)) {
        return 0;
    }
    if (weights->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            weights->ne[0] != 1 || weights->ne[2] != n_rows || weights->ne[3] != 1 || ids->ne[0] != weights->ne[1] ||
            ids->ne[1] != n_rows ||
            ids->nb[1] / ggml_type_size(ids->type) != (size_t) mm->ne[0] ||
            !ggml_cuda_inkrouter_supported(w, y, (int) weights->ne[1], cc, warp_size)) {
        return 0;
    }
    if (bias && (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) || ggml_nelements(bias) != mm->ne[0])) {
        return 0;
    }

    if (ctx) {
        // the logits are node i, an elided node of the run, so ids / weights may alias them: the one tail warp loads every
        // logit before it stores (as topk_moe_cuda with one row per block)
        if (!ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2) ||
                ink_overlap(mm, y) || (bias && ink_overlap(mm, bias)) || ink_overlap(ids, weights)) {
            return 0;
        }
        if (multi ? !ggml_cuda_op_router_t(*ctx, w, y, mm, weights, ids, clamp, scale, bias, args)
                  : !ggml_cuda_op_inkrouter(*ctx, w, y, mm, weights, ids, clamp, scale, bias, args)) {
            return 0;
        }
    }
    return (int) ops.size() - 1;
}

// ---------------------------------------------------------------------------------------------------------------------
// [INKGLUE DYN] the dynamic short convs (k and v) of an Inkling full-attention visit at decode in one launch (inkdyn.cu).
// The unfused graph runs ~15 kernels per conv (concat, state cpy, ssm_conv, 4 x (cont, mul, add), epilogue). The run
// starts at the k CONCAT and ends at the v SCALE; its compute nodes are exactly the nodes of the (one or two) units, plus
// view/no-op nodes. GGML_CUDA_INKGLUE_DYN=0 = off
// [INKDYNMU] GGML_CUDA_INKGLUE_DYN_MU=1 (default off): multi-sequence [INKGLUE DYN] (n_seqs <= INK_DYN_MAX_SEQS).
// Unset / 0 keeps the shipped 1u matcher and launch untouched bit for bit.
static bool ggml_cuda_inkglue_dyn_mu_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_INKGLUE_DYN_MU");
        return e != nullptr && atoi(e) != 0;
    }();
    return on;
}

struct ink_dyn_unit {
    ggml_tensor *       concat = nullptr;
    ggml_tensor *       conv   = nullptr;
    ggml_tensor *       sc     = nullptr;
    int                 sc_idx = -1;
    std::vector<ggml_tensor *> nodes;   // compute nodes of the unit
    ink_dyn_unit_args   a = {};
    const ggml_tensor * keep = nullptr, * xnew = nullptr, * w = nullptr, * xop = nullptr;
    const ggml_tensor * storev[INK_DYN_MAX_STORE] = {};
    const ggml_tensor * tapv[INK_DYN_MAX_TERMS] = {};
    bool                tap_4d[INK_DYN_MAX_TERMS] = {};
    int                 M = 0;
    int                 n_seqs = 1;
};

static int ink_node_index(const ggml_cgraph * cgraph, const ggml_tensor * t, int from, int to) {
    for (int j = from; j < cgraph->n_nodes && j < to; ++j) {
        if (cgraph->nodes[j] == t) {
            return j;
        }
    }
    return -1;
}

// the unit whose CONCAT is node ci; false: not this pattern
// op is a flat alias of base for a [ch] F32 elementwise read: base itself, or views/reshapes at offset 0 (no transpose or
// permute), contiguous, ch elements
static bool ink_dyn_flat(const ggml_tensor * op, const ggml_tensor * base, int64_t ch) {
    if (!op || op->type != GGML_TYPE_F32 || ggml_nelements(op) != ch || !ggml_is_contiguous(op)) {
        return false;
    }
    for (const ggml_tensor * t = op; t != base; t = t->src[0]) {
        if (!t || !(t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) || t->view_offs != 0) {
            return false;
        }
    }
    return true;
}

static bool ink_dyn_unit_at(const ggml_cgraph * cgraph, int ci, ink_dyn_unit & u) {
    ggml_tensor * C = cgraph->nodes[ci];
    if (C->op != GGML_OP_CONCAT || ggml_get_op_params_i32(C, 0) != 0 || C->type != GGML_TYPE_F32 || C->ne[0] < 4 ||
            C->ne[0] > 3 + INK_DYN_MAX_M || C->ne[2] != 1 || C->ne[3] != 1 || !ggml_is_contiguous(C)) {
        return false;
    }
    const int64_t M  = C->ne[0] - 3;
    const int64_t ch = C->ne[1];
    const ggml_tensor * keep = C->src[0];
    const ggml_tensor * xnew = C->src[1];
    if (ch <= 0 || ch > INT_MAX/(4*INK_DYN_MAX_M) || keep->type != GGML_TYPE_F32 || keep->ne[0] != 3 || keep->ne[1] != ch ||
            keep->nb[0] != sizeof(float) || keep->nb[1] % sizeof(float) != 0 || xnew->type != GGML_TYPE_F32 ||
            xnew->ne[0] != M || xnew->ne[1] != ch || xnew->nb[0] % sizeof(float) != 0 || xnew->nb[1] % sizeof(float) != 0) {
        return false;
    }
    const int64_t n = ch*M;
    const int lim = std::min(cgraph->n_nodes, ci + 256);
    u = ink_dyn_unit();
    u.concat = C;
    u.keep   = keep;
    u.xnew   = xnew;
    u.nodes.push_back(C);
    // the state stores CPY(VIEW(C, cols s..s+2), dst) (one per rollback slot) and the SSM_CONV(C, w)
    ggml_tensor * conv = nullptr;
    int conv_idx = -1;
    std::vector<ggml_tensor *> cpys;
    for (int j = ci + 1; j < lim && !conv; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src == C) {
            cpys.push_back(t);
        } else if (t->op == GGML_OP_SSM_CONV && t->src[0] == C) {
            conv = t;
            conv_idx = j;
        }
    }
    if (cpys.empty() || (int) cpys.size() > INK_DYN_MAX_STORE || !conv) {
        return false;
    }
    u.a.n_store = (int) cpys.size();
    for (size_t k = 0; k < cpys.size(); ++k) {
        const ggml_tensor * wv = cpys[k]->src[0];
        const ggml_tensor * sd = cpys[k]->src[1];
        if (wv->ne[0] != 3 || wv->ne[1] != ch || wv->ne[2] != 1 || wv->ne[3] != 1 || wv->nb[0] != sizeof(float) ||
                wv->nb[1] != C->nb[1] || wv->view_offs % sizeof(float) != 0 || (int64_t) (wv->view_offs/sizeof(float)) > M ||
                sd->type != GGML_TYPE_F32 || !ggml_is_contiguous(sd) || ggml_nelements(sd) != 3*ch) {
            return false;
        }
        u.nodes.push_back(cpys[k]);
        u.storev[k]       = sd;
        u.a.store_col[k]  = (int) (wv->view_offs/sizeof(float));
    }
    const ggml_tensor * w = conv->src[1];
    if (conv->type != GGML_TYPE_F32 || conv->ne[0] != ch || conv->ne[1] != M || conv->ne[2] != 1 || !ggml_is_contiguous(conv) ||
            w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != ch || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != sizeof(float) || w->nb[1] % sizeof(float) != 0) {
        return false;
    }
    u.nodes.push_back(conv);
    u.w = w;
    // y = ADD(y, MUL(window, tap)) ..., then ADD(x, y), then SCALE
    const ggml_tensor * xbase = ink_through_views(xnew);
    const ggml_tensor * cur = conv;
    int at = conv_idx;
    ggml_tensor * addx = nullptr;
    int n_terms = 0;
    int hs = 0;
    while (!addx) {
        ggml_tensor * add = nullptr;
        int add_idx = -1;
        for (int j = at + 1; j < lim && !add; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_ADD && (ink_through_views(t->src[0]) == cur || ink_through_views(t->src[1]) == cur)) {
                add = t;
                add_idx = j;
            }
        }
        if (!add || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || ggml_nelements(add) != n) {
            return false;
        }
        const bool cur0 = ink_through_views(add->src[0]) == cur;
        const ggml_tensor * other = cur0 ? add->src[1] : add->src[0];
        const ggml_tensor * ob = ink_through_views(other);
        if (!other || ob == cur || !ink_dyn_flat(cur0 ? add->src[0] : add->src[1], cur, n) || !ink_dyn_flat(other, ob, n)) {
            return false;
        }
        if (ob->op == GGML_OP_MUL) {
            if (n_terms >= INK_DYN_MAX_TERMS) {
                return false;
            }
            const ggml_tensor * mul = ob;
            const ggml_tensor * cont = ink_through_views(mul->src[0]);
            const ggml_tensor * tap = mul->src[1];
            if (mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || ggml_nelements(mul) != n || mul->ne[2] != M ||
                    mul->ne[3] != 1 || !ggml_are_same_shape(mul, mul->src[0]) || !ink_dyn_flat(mul->src[0], cont, n) ||
                    cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || ggml_nelements(cont) != n ||
                    tap->type != GGML_TYPE_F32 || tap->ne[0] != 1 || tap->ne[1] != mul->ne[1] || tap->ne[2] != M ||
                    tap->ne[3] != 1 || tap->nb[1] % sizeof(float) != 0 || tap->nb[2] % sizeof(float) != 0 ||
                    mul->ne[0]*mul->ne[1] != ch) {
                return false;
            }
            const ggml_tensor * tr = cont->src[0];
            if (tr->op != GGML_OP_TRANSPOSE || tr->ne[0] != ch || tr->ne[1] != M || tr->ne[2] != 1) {
                return false;
            }
            const ggml_tensor * vw = tr->src[0];
            if (vw->op != GGML_OP_VIEW || vw->view_src != C || vw->ne[0] != M || vw->ne[1] != ch || vw->ne[2] != 1 ||
                    vw->nb[0] != sizeof(float) || vw->nb[1] != C->nb[1] || vw->view_offs % sizeof(float) != 0 ||
                    vw->view_offs/sizeof(float) > 3) {
                return false;
            }
            if (hs != 0 && hs != mul->ne[0]) {
                return false;
            }
            hs = (int) mul->ne[0];
            u.a.col[n_terms] = (int) (vw->view_offs/sizeof(float));
            u.tapv[n_terms]  = tap;
            n_terms++;
            u.nodes.push_back(const_cast<ggml_tensor *>(cont));
            u.nodes.push_back(const_cast<ggml_tensor *>(mul));
            u.nodes.push_back(add);
            cur = add;
            at  = add_idx;
        } else if (ob == xbase && n_terms > 0) {
            addx = add;
            u.xop = other;
            u.nodes.push_back(add);
            at = add_idx;
        } else {
            return false;
        }
    }
    ggml_tensor * sc = nullptr;
    for (int j = at + 1; j < lim && !sc; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SCALE && cgraph->nodes[j]->src[0] == addx) {
            sc = cgraph->nodes[j];
            u.sc_idx = j;
        }
    }
    if (!sc || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || ggml_nelements(sc) != n) {
        return false;
    }
    u.nodes.push_back(sc);
    u.sc = sc;
    u.M  = (int) M;
    u.a.n_terms = n_terms;
    u.a.hs      = hs;
    u.a.scale   = ggml_get_op_params_f32(sc, 0);
    u.a.bias    = ggml_get_op_params_f32(sc, 1);
    return true;
}

// ink_run_check without the 31-node limit: the run [i, last] holds the pattern nodes and view/no-op nodes only, and every
// pattern node but the outputs is used only inside the run and is no graph output
static bool ink_run_check_big(const ggml_cgraph * cgraph, int i, int last, const std::vector<ggml_tensor *> & set,
        const std::vector<const ggml_tensor *> & outs) {
    const int n = last - i + 1;
    std::vector<uint8_t> in_set(n, 0), rel(n, 0);
    for (ggml_tensor * t : set) {
        const int j = ink_node_index(cgraph, t, i, last + 1);
        if (j < 0) {
            return false;
        }
        in_set[j - i] = 1;
    }
    if (!in_set[0] || !in_set[n - 1]) {
        return false;
    }
    for (int j = i; j <= last; ++j) {
        if (in_set[j - i] ? !(cgraph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) : !ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            return false;
        }
    }
    for (int j = i; j <= last; ++j) {
        bool r = in_set[j - i];
        for (int s = 0; s < GGML_MAX_SRC && !r; ++s) {
            const ggml_tensor * src = cgraph->nodes[j]->src[s];
            for (int k = i; k < j && src && !r; ++k) {
                r = rel[k - i] && cgraph->nodes[k] == src;
            }
        }
        rel[j - i] = r;
    }
    for (int j = i; j <= last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (!rel[j - i] || std::find(outs.begin(), outs.end(), t) != outs.end()) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int k = j; k <= last; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cgraph->nodes[k]->src[s] == t;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, j)) {
            return false;
        }
    }
    return (cgraph->nodes[last]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

// [INKDYNMU] multi-sequence dynamic short-conv unit (2 <= n_seqs <= INK_DYN_MAX_SEQS):
// relaxes C->ne[2] == n_s, strided past (nb0=4, nb1>=12, nb2>=ch*nb1), strided 2-D/3-D state stores,
// and both 3-D flattened taps ([1, nh, M*n_s, 1], inkling2.cpp) and 4-D taps ([1, nh, M, n_s]).
static bool ink_dyn_unit_at_mu(const ggml_cgraph * cgraph, int ci, ink_dyn_unit & u) {
    ggml_tensor * C = cgraph->nodes[ci];
    if (C->op != GGML_OP_CONCAT || ggml_get_op_params_i32(C, 0) != 0 || C->type != GGML_TYPE_F32 || C->ne[0] < 4 ||
            C->ne[0] > 3 + INK_DYN_MAX_M || C->ne[2] < 2 || C->ne[2] > INK_DYN_MAX_SEQS || C->ne[3] != 1 ||
            !ggml_is_contiguous(C)) {
        return false;
    }
    const int64_t M   = C->ne[0] - 3;
    const int64_t ch  = C->ne[1];
    const int64_t n_s = C->ne[2];
    const ggml_tensor * keep = C->src[0];
    const ggml_tensor * xnew = C->src[1];
    if (ch <= 0 || ch > INT_MAX/(4*INK_DYN_MAX_M*INK_DYN_MAX_SEQS) || !keep || !xnew ||
            keep->type != GGML_TYPE_F32 || keep->ne[0] != 3 || keep->ne[1] != ch || keep->ne[2] != n_s || keep->ne[3] != 1 ||
            keep->nb[0] != sizeof(float) || keep->nb[1] % sizeof(float) != 0 || keep->nb[1] < 3*sizeof(float) ||
            keep->nb[2] % sizeof(float) != 0 || keep->nb[2]/(size_t) ch < keep->nb[1] ||
            xnew->type != GGML_TYPE_F32 || xnew->ne[0] != M || xnew->ne[1] != ch || xnew->ne[2] != n_s || xnew->ne[3] != 1 ||
            xnew->nb[0] % sizeof(float) != 0 || xnew->nb[1] % sizeof(float) != 0 || xnew->nb[2] % sizeof(float) != 0) {
        return false;
    }
    const int64_t n = ch*M*n_s;
    const int lim = std::min(cgraph->n_nodes, ci + 256);
    u = ink_dyn_unit();
    u.concat = C;
    u.keep   = keep;
    u.xnew   = xnew;
    u.nodes.push_back(C);
    ggml_tensor * conv = nullptr;
    int conv_idx = -1;
    std::vector<ggml_tensor *> cpys;
    for (int j = ci + 1; j < lim && !conv; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CPY && t->src[0] && t->src[1] && t->src[0]->op == GGML_OP_VIEW && t->src[0]->view_src == C) {
            cpys.push_back(t);
        } else if (t->op == GGML_OP_SSM_CONV && t->src[0] == C) {
            conv = t;
            conv_idx = j;
        }
    }
    if (cpys.empty() || (int) cpys.size() > INK_DYN_MAX_STORE || !conv) {
        return false;
    }
    u.a.n_store = (int) cpys.size();
    for (size_t k = 0; k < cpys.size(); ++k) {
        const ggml_tensor * wv = cpys[k]->src[0];
        const ggml_tensor * sd = cpys[k]->src[1];
        if (wv->ne[0] != 3 || wv->ne[1] != ch || wv->ne[2] != n_s || wv->ne[3] != 1 || wv->nb[0] != sizeof(float) ||
                wv->nb[1] != C->nb[1] || wv->nb[2] != C->nb[2] || wv->view_offs % sizeof(float) != 0 ||
                (int64_t) (wv->view_offs/sizeof(float)) > M || sd->type != GGML_TYPE_F32 || sd->nb[0] != sizeof(float)) {
            return false;
        }
        size_t store_nb1_b = 0;
        if (sd->ne[0] == 3*ch && sd->ne[1] == n_s && sd->ne[2] == 1 && sd->ne[3] == 1) {
            store_nb1_b = sd->nb[1];
        } else if (sd->ne[0] == 3 && sd->ne[1] == ch && sd->ne[2] == n_s && sd->ne[3] == 1 && sd->nb[1] == 3*sizeof(float)) {
            store_nb1_b = sd->nb[2];
        } else {
            return false;
        }
        if (store_nb1_b % sizeof(float) != 0 || store_nb1_b < (size_t) 3*ch*sizeof(float)) {
            return false;
        }
        u.nodes.push_back(cpys[k]);
        u.storev[k]      = sd;
        u.a.store_nb1[k] = (int64_t) (store_nb1_b/sizeof(float));
        u.a.store_col[k] = (int) (wv->view_offs/sizeof(float));
    }
    const ggml_tensor * w = conv->src[1];
    if (!w || conv->type != GGML_TYPE_F32 || conv->ne[0] != ch || conv->ne[1] != M || conv->ne[2] != n_s ||
            conv->ne[3] != 1 || !ggml_is_contiguous(conv) ||
            w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != ch || w->ne[2] != 1 || w->ne[3] != 1 ||
            w->nb[0] != sizeof(float) || w->nb[1] % sizeof(float) != 0) {
        return false;
    }
    u.conv = conv;
    u.nodes.push_back(conv);
    u.w = w;
    // y = ADD(y, MUL(window, tap)) ..., then ADD(x, y), then SCALE
    const ggml_tensor * xbase = ink_through_views(xnew);
    const ggml_tensor * cur = conv;
    int at = conv_idx;
    ggml_tensor * addx = nullptr;
    int n_terms = 0;
    int hs = 0;
    while (!addx) {
        ggml_tensor * add = nullptr;
        int add_idx = -1;
        for (int j = at + 1; j < lim && !add; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (t->op == GGML_OP_ADD && (ink_through_views(t->src[0]) == cur || ink_through_views(t->src[1]) == cur)) {
                add = t;
                add_idx = j;
            }
        }
        if (!add || add->type != GGML_TYPE_F32 || !ggml_is_contiguous(add) || ggml_nelements(add) != n) {
            return false;
        }
        const bool cur0 = ink_through_views(add->src[0]) == cur;
        const ggml_tensor * other = cur0 ? add->src[1] : add->src[0];
        const ggml_tensor * ob = ink_through_views(other);
        if (!other || ob == cur || !ink_dyn_flat(cur0 ? add->src[0] : add->src[1], cur, n) || !ink_dyn_flat(other, ob, n)) {
            return false;
        }
        if (ob->op == GGML_OP_MUL) {
            if (n_terms >= INK_DYN_MAX_TERMS) {
                return false;
            }
            const ggml_tensor * mul  = ob;
            const ggml_tensor * cont = ink_through_views(mul->src[0]);
            const ggml_tensor * tap  = mul->src[1];
            if (!cont || !tap || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || ggml_nelements(mul) != n ||
                    !ggml_are_same_shape(mul, mul->src[0]) || !ink_dyn_flat(mul->src[0], cont, n) ||
                    cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || !ggml_is_contiguous(cont) ||
                    ggml_nelements(cont) != n || tap->type != GGML_TYPE_F32 || tap->ne[0] != 1 ||
                    tap->ne[1] != mul->ne[1] || tap->nb[1] % sizeof(float) != 0 || tap->nb[2] % sizeof(float) != 0 ||
                    mul->ne[0]*mul->ne[1] != ch) {
                return false;
            }
            const bool is_4d = mul->ne[2] == M && mul->ne[3] == n_s &&
                               tap->ne[2] == M && tap->ne[3] == n_s &&
                               tap->nb[3] % sizeof(float) == 0;
            const bool is_3d = mul->ne[2] == M*n_s && mul->ne[3] == 1 &&
                               tap->ne[2] == M*n_s && tap->ne[3] == 1;
            if (!is_4d && !is_3d) {
                return false;
            }
            const ggml_tensor * tr = cont->src[0];
            if (!tr || tr->op != GGML_OP_TRANSPOSE || tr->ne[0] != ch || tr->ne[1] != M || tr->ne[2] != n_s || tr->ne[3] != 1) {
                return false;
            }
            const ggml_tensor * vw = tr->src[0];
            if (!vw || vw->op != GGML_OP_VIEW || vw->view_src != C || vw->ne[0] != M || vw->ne[1] != ch ||
                    vw->ne[2] != n_s || vw->ne[3] != 1 || vw->nb[0] != sizeof(float) || vw->nb[1] != C->nb[1] ||
                    vw->nb[2] != C->nb[2] || vw->view_offs % sizeof(float) != 0 || vw->view_offs/sizeof(float) > 3) {
                return false;
            }
            if (hs != 0 && hs != mul->ne[0]) {
                return false;
            }
            hs = (int) mul->ne[0];
            u.a.col[n_terms]  = (int) (vw->view_offs/sizeof(float));
            u.tapv[n_terms]   = tap;
            u.tap_4d[n_terms] = is_4d;
            n_terms++;
            u.nodes.push_back(const_cast<ggml_tensor *>(cont));
            u.nodes.push_back(const_cast<ggml_tensor *>(mul));
            u.nodes.push_back(add);
            cur = add;
            at  = add_idx;
        } else if (ob == xbase && n_terms > 0) {
            addx = add;
            u.xop = other;
            u.nodes.push_back(add);
            at = add_idx;
        } else {
            return false;
        }
    }
    ggml_tensor * sc = nullptr;
    for (int j = at + 1; j < lim && !sc; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SCALE && cgraph->nodes[j]->src[0] == addx) {
            sc = cgraph->nodes[j];
            u.sc_idx = j;
        }
    }
    if (!sc || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || ggml_nelements(sc) != n) {
        return false;
    }
    u.nodes.push_back(sc);
    u.sc     = sc;
    u.M      = (int) M;
    u.n_seqs = (int) n_s;
    u.a.n_terms = n_terms;
    u.a.hs      = hs;
    u.a.scale   = ggml_get_op_params_f32(sc, 0);
    u.a.bias    = ggml_get_op_params_f32(sc, 1);
    return true;
}

// exact per-sequence slice overlap check for multi-seq [INKGLUE DYN]: allows k and v stores occupying
// disjoint channel slices of the same strided state rows while rejecting any true byte overlap or overflow
static bool ink_dyn_slices_overlap(const void * ptr_a, size_t stride_a, size_t len_a, int n_s_a,
        const void * ptr_b, size_t stride_b, size_t len_b, int n_s_b) {
    if (!ptr_a || !ptr_b || len_a == 0 || len_b == 0 || n_s_a <= 0 || n_s_b <= 0) {
        return true;
    }
    const uintptr_t base_a = (uintptr_t) ptr_a;
    const uintptr_t base_b = (uintptr_t) ptr_b;
    for (int sa = 0; sa < n_s_a; ++sa) {
        if (sa > 0 && stride_a > (UINTPTR_MAX - base_a)/(size_t) sa) {
            return true;
        }
        const uintptr_t a0 = base_a + (size_t) sa*stride_a;
        if (len_a > UINTPTR_MAX - a0) {
            return true;
        }
        const uintptr_t a1 = a0 + len_a;
        for (int sb = 0; sb < n_s_b; ++sb) {
            if (sb > 0 && stride_b > (UINTPTR_MAX - base_b)/(size_t) sb) {
                return true;
            }
            const uintptr_t b0 = base_b + (size_t) sb*stride_b;
            if (len_b > UINTPTR_MAX - b0) {
                return true;
            }
            const uintptr_t b1 = b0 + len_b;
            if (a0 < b1 && b0 < a1) {
                return true;
            }
        }
    }
    return false;
}

static std::atomic<int> g_ink_fire_dyn{0};
static std::atomic<int> g_ink_fire_dyn_mu{0};

static int ggml_cuda_try_fuse_ink_dyn(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_DYN");
    if (!on || cgraph->nodes[i]->op != GGML_OP_CONCAT) {
        return 0;
    }
    const bool is_mu = ggml_cuda_inkglue_dyn_mu_enabled() && cgraph->nodes[i]->ne[2] > 1;
    ink_dyn_unit un[INK_DYN_MAX_UNITS];
    if (is_mu) {
        if (!ink_dyn_unit_at_mu(cgraph, i, un[0])) {
            return 0;
        }
    } else {
        if (!ink_dyn_unit_at(cgraph, i, un[0])) {
            return 0;
        }
    }
    int n_units = 1;
    // a second unit (v) whose CONCAT comes before the first unit's conv chain ends
    for (int j = i + 1; j < un[0].sc_idx && n_units < INK_DYN_MAX_UNITS; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_CONCAT) {
            if (is_mu) {
                if (ink_dyn_unit_at_mu(cgraph, j, un[1]) && un[1].concat->ne[1] == un[0].concat->ne[1] &&
                        un[1].M == un[0].M && un[1].n_seqs == un[0].n_seqs) {
                    n_units = 2;
                }
            } else {
                if (ink_dyn_unit_at(cgraph, j, un[1]) && un[1].concat->ne[1] == un[0].concat->ne[1] && un[1].M == un[0].M) {
                    n_units = 2;
                }
            }
            break;
        }
    }
    const int ch = (int) un[0].concat->ne[1];
    int last = un[0].sc_idx;
    if (n_units == 2) {
        last = std::max(last, un[1].sc_idx);
    }
    std::vector<ggml_tensor *> set;
    std::vector<const ggml_tensor *> outs;
    for (int k = 0; k < n_units; ++k) {
        set.insert(set.end(), un[k].nodes.begin(), un[k].nodes.end());
        outs.push_back(un[k].sc);
    }
    if (cgraph->nodes[last] != un[n_units - 1].sc && (n_units == 1 || cgraph->nodes[last] != un[0].sc)) {
        return 0;
    }
    if (!ink_run_check_big(cgraph, i, last, set, outs)) {
        return 0;
    }
    if (!ctx) {
        return last - i;
    }
    ink_dyn_args args = {};
    args.n_units = n_units;
    args.ch     = ch;
    args.M      = un[0].M;
    args.n_seqs = is_mu ? un[0].n_seqs : 1;
    if (!is_mu) {
        for (int k = 0; k < n_units; ++k) {
            ink_dyn_unit & u = un[k];
            // the new row read for the concat and for ADD(x, y) must be the same values
            if (!u.xop->data || u.xop->data != u.xnew->data || !ggml_is_contiguous(u.xop) || u.xnew->nb[1] != sizeof(float) ||
                    (u.M > 1 && u.xnew->nb[0] != (size_t) ch*sizeof(float))) {
                return 0;
            }
            ink_dyn_unit_args & a = u.a;
            a.keep     = (const float *) u.keep->data;
            a.keep_nb1 = (int64_t) (u.keep->nb[1]/sizeof(float));
            a.x        = (const float *) u.xnew->data;
            a.x_nb1    = (int64_t) (u.xnew->nb[1]/sizeof(float));
            a.x_nb0    = (int64_t) (u.xnew->nb[0]/sizeof(float));
            a.w        = (const float *) u.w->data;
            a.w_nb1    = (int64_t) (u.w->nb[1]/sizeof(float));
            for (int k2 = 0; k2 < a.n_store; ++k2) {
                a.store[k2] = (float *) u.storev[k2]->data;
            }
            a.out      = (float *) u.sc->data;
            for (int t = 0; t < a.n_terms; ++t) {
                a.tap[t]     = (const float *) u.tapv[t]->data;
                a.tap_nb1[t] = (int64_t) (u.tapv[t]->nb[1]/sizeof(float));
                a.tap_nb2[t] = (int64_t) (u.tapv[t]->nb[2]/sizeof(float));
            }
            // no written tensor (outputs, state windows) may overlap any read operand of any unit, or another written one
            std::vector<const ggml_tensor *> wrs = { u.sc };
            wrs.insert(wrs.end(), u.storev, u.storev + a.n_store);
            for (int m = 0; m < n_units; ++m) {
                const ink_dyn_unit & r = un[m];
                for (const ggml_tensor * wr : wrs) {
                    if (ink_overlap(wr, r.keep) || ink_overlap(wr, r.xnew) || ink_overlap(wr, r.w) || ink_overlap(wr, r.xop)) {
                        return 0;
                    }
                    for (int t = 0; t < r.a.n_terms; ++t) {
                        if (ink_overlap(wr, r.tapv[t])) {
                            return 0;
                        }
                    }
                    const ggml_tensor * rw[1 + INK_DYN_MAX_STORE] = { r.sc };
                    for (int k2 = 0; k2 < r.a.n_store; ++k2) {
                        rw[1 + k2] = r.storev[k2];
                    }
                    for (int k2 = 0; k2 <= r.a.n_store; ++k2) {
                        if (rw[k2] != wr && ink_overlap(wr, rw[k2])) {
                            return 0;
                        }
                    }
                }
            }
        }
    } else {
        const int n_s = args.n_seqs;
        const size_t out_bytes = (size_t) ch*(size_t) args.M*(size_t) n_s*sizeof(float);
        const size_t st_row_bytes = (size_t) 3*(size_t) ch*sizeof(float);
        for (int k = 0; k < n_units; ++k) {
            ink_dyn_unit & u = un[k];
            if (!u.keep->data || !u.xnew->data || !u.w->data || !u.xop->data || !u.sc->data ||
                    u.xop->data != u.xnew->data || !ggml_is_contiguous(u.xop) || u.xnew->nb[1] != sizeof(float) ||
                    (u.M > 1 && u.xnew->nb[0] != (size_t) ch*sizeof(float)) ||
                    u.xnew->nb[2] != (size_t) u.M*(size_t) ch*sizeof(float)) {
                return 0;
            }
            ink_dyn_unit_args & a = u.a;
            a.keep     = (const float *) u.keep->data;
            a.keep_nb1 = (int64_t) (u.keep->nb[1]/sizeof(float));
            a.keep_nb2 = (int64_t) (u.keep->nb[2]/sizeof(float));
            a.x        = (const float *) u.xnew->data;
            a.x_nb0    = (int64_t) (u.xnew->nb[0]/sizeof(float));
            a.x_nb1    = (int64_t) (u.xnew->nb[1]/sizeof(float));
            a.x_nb2    = (int64_t) (u.xnew->nb[2]/sizeof(float));
            a.w        = (const float *) u.w->data;
            a.w_nb1    = (int64_t) (u.w->nb[1]/sizeof(float));
            for (int k2 = 0; k2 < a.n_store; ++k2) {
                if (!u.storev[k2]->data) {
                    return 0;
                }
                a.store[k2] = (float *) u.storev[k2]->data;
            }
            a.out     = (float *) u.sc->data;
            a.out_nb2 = (int64_t) u.M*ch;
            for (int t = 0; t < a.n_terms; ++t) {
                if (!u.tapv[t]->data) {
                    return 0;
                }
                a.tap[t]     = (const float *) u.tapv[t]->data;
                a.tap_nb1[t] = (int64_t) (u.tapv[t]->nb[1]/sizeof(float));
                a.tap_nb2[t] = (int64_t) (u.tapv[t]->nb[2]/sizeof(float));
                a.tap_nb3[t] = u.tap_4d[t] ? (int64_t) (u.tapv[t]->nb[3]/sizeof(float)) : (int64_t) u.M*a.tap_nb2[t];
            }
        }
        // exact per-sequence slice overlap check across all written and read operands of all units
        struct ink_dyn_slice {
            const void * ptr;
            size_t       stride;
            size_t       len;
            int          n_s;
        };
        for (int k = 0; k < n_units; ++k) {
            const ink_dyn_unit & u = un[k];
            ink_dyn_slice wrs[1 + INK_DYN_MAX_STORE];
            wrs[0] = { u.sc->data, 0, out_bytes, 1 };
            for (int k2 = 0; k2 < u.a.n_store; ++k2) {
                wrs[1 + k2] = { u.storev[k2]->data, (size_t) u.a.store_nb1[k2]*sizeof(float), st_row_bytes, n_s };
            }
            const int n_wr = 1 + u.a.n_store;
            for (int m = 0; m < n_units; ++m) {
                const ink_dyn_unit & r = un[m];
                const size_t keep_len = (size_t) (ch - 1)*r.keep->nb[1] + 3*sizeof(float);
                uintptr_t w0 = 0, w1 = 0;
                if (!ggml_cuda_gdn_conv_norm_span(r.w, w0, w1)) {
                    return 0;
                }
                for (int wi = 0; wi < n_wr; ++wi) {
                    const ink_dyn_slice & wr = wrs[wi];
                    if (ink_dyn_slices_overlap(wr.ptr, wr.stride, wr.len, wr.n_s, r.keep->data, r.keep->nb[2], keep_len, n_s) ||
                            ink_dyn_slices_overlap(wr.ptr, wr.stride, wr.len, wr.n_s, r.xnew->data, 0, out_bytes, 1) ||
                            ink_dyn_slices_overlap(wr.ptr, wr.stride, wr.len, wr.n_s, (const void *) w0, 0, (size_t) (w1 - w0), 1)) {
                        return 0;
                    }
                    for (int t = 0; t < r.a.n_terms; ++t) {
                        uintptr_t t0 = 0, t1 = 0;
                        if (!ggml_cuda_gdn_conv_norm_span(r.tapv[t], t0, t1) ||
                                ink_dyn_slices_overlap(wr.ptr, wr.stride, wr.len, wr.n_s, (const void *) t0, 0, (size_t) (t1 - t0), 1)) {
                            return 0;
                        }
                    }
                    for (int ri = 0; ri <= r.a.n_store; ++ri) {
                        if (m == k && ri == wi) {
                            continue;
                        }
                        const ink_dyn_slice rw = ri == 0
                            ? ink_dyn_slice { r.sc->data, 0, out_bytes, 1 }
                            : ink_dyn_slice { r.storev[ri - 1]->data, (size_t) r.a.store_nb1[ri - 1]*sizeof(float), st_row_bytes, n_s };
                        if (ink_dyn_slices_overlap(wr.ptr, wr.stride, wr.len, wr.n_s, rw.ptr, rw.stride, rw.len, rw.n_s)) {
                            return 0;
                        }
                    }
                }
            }
        }
    }
    args.u[0] = un[0].a;
    if (n_units == 2) {
        args.u[1] = un[1].a;
    }
    ggml_cuda_ink_dyn_conv(*ctx, args);
    if (is_mu) {
        // if conv_ring_plan (GGML_CUDA_CONV_RING_MU_KEEPCAT=1) planned this ssm_conv, mark it consumed so conv_ring_finish accepts it
        for (int k = 0; k < n_units; ++k) {
            for (auto & e : ctx->conv_rings) {
                if (e.conv == un[k].conv) {
                    e.used = true;
                }
            }
        }
        g_ink_fire_dyn_mu.fetch_add(1, std::memory_order_relaxed);
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[INKGLUE DYN MU] fused %d unit(s): n_seqs=%d, ch=%d, M=%d, stores=%d, terms=%d\n",
                    n_units, args.n_seqs, ch, args.M, un[0].a.n_store, un[0].a.n_terms);
        }
    }
    g_ink_fire_dyn.fetch_add(1, std::memory_order_relaxed);
    return last - i;
}

// Multi-output variant of ink_run_check (for DSpark head fusion emitting cand, vals, prev and their reshape views).
static int dspark_run_check(const ggml_cgraph * cgraph, int i, ggml_tensor * const * set, int n_set,
        const ggml_tensor * last_node, const ggml_tensor * const * allowed_outs, int n_outs) {
    if (n_set <= 0 || n_set > 32) {
        return -1;
    }
    int last = -1;
    int lo   = INT_MAX;
    int idx[32];
    for (int k = 0; k < n_set; ++k) {
        idx[k] = -1;
        for (int j = i; j < cgraph->n_nodes && j < i + 64; ++j) {
            if (cgraph->nodes[j] == set[k]) {
                idx[k] = j;
                break;
            }
        }
        if (idx[k] < 0) {
            return -1;
        }
        last = std::max(last, idx[k]);
        lo   = std::min(lo, idx[k]);
    }
    if (lo != i || cgraph->nodes[last] != last_node || last - i + 1 > 63) {
        return -1;
    }
    for (int j = i; j <= last; ++j) {
        bool in_set = false;
        for (int k = 0; k < n_set; ++k) {
            in_set |= idx[k] == j;
        }
        if (!in_set && !ggml_cuda_is_view_or_noop(cgraph->nodes[j])) {
            return -1;
        }
    }
    bool rel[64];
    for (int j = i; j <= last; ++j) {
        bool r = false;
        for (int k = 0; k < n_set; ++k) {
            r |= idx[k] == j;
        }
        for (int s = 0; s < GGML_MAX_SRC && !r; ++s) {
            const ggml_tensor * src = cgraph->nodes[j]->src[s];
            for (int k = i; k < j && src && !r; ++k) {
                r = rel[k - i] && cgraph->nodes[k] == src;
            }
        }
        rel[j - i] = r;
    }
    auto is_allowed_out = [&](const ggml_tensor * t) {
        for (int k = 0; k < n_outs; ++k) {
            if (allowed_outs[k] == t) {
                return true;
            }
        }
        return false;
    };
    for (int j = i; j < last; ++j) {
        const ggml_tensor * t = cgraph->nodes[j];
        if (!rel[j - i] || is_allowed_out(t)) {
            continue;
        }
        if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return -1;
        }
        int uses = 0;
        for (int k = j; k <= last; ++k) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += cgraph->nodes[k]->src[s] == t;
            }
        }
        if (uses != ggml_node_get_use_count(cgraph, j)) {
            return -1;
        }
    }
    if (!(cgraph->nodes[last]->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return -1;
    }
    return last;
}

static const ggml_tensor * dspark_strip_reshape(const ggml_tensor * t) {
    while (t && t->op == GGML_OP_RESHAPE) {
        t = t->src[0];
    }
    return t;
}

// [DSPARK GRU] Fuse Markov head GRU update (bias add + 3x chunk cont + sigmoid + tanh + sub + mul + add + tanh)
// into 1 kernel (k_dspark_gru_update in dspark-head.cu). Kill switch: GGML_CUDA_DSPARK_GRU=0.
static int ggml_cuda_try_fuse_dspark_gru(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_dspark_gru_enabled()) {
        return 0;
    }
    ggml_tensor * joint_b = cgraph->nodes[i];
    if (joint_b->op != GGML_OP_ADD || joint_b->type != GGML_TYPE_F32 ||
            joint_b->ne[2] != 1 || joint_b->ne[3] != 1 || !ggml_is_contiguous(joint_b)) {
        return 0;
    }
    const ggml_tensor * joint_raw = joint_b->src[0];
    const ggml_tensor * bias_w    = joint_b->src[1];
    if (!joint_raw || !bias_w || joint_raw->type != GGML_TYPE_F32 || bias_w->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(joint_raw) || !ggml_is_contiguous(bias_w) ||
            joint_raw->ne[0] != joint_b->ne[0] || joint_raw->ne[1] != joint_b->ne[1] ||
            joint_raw->ne[2] != 1 || joint_raw->ne[3] != 1 ||
            bias_w->ne[0] != joint_b->ne[0] || bias_w->ne[1] != 1 || bias_w->ne[2] != 1 || bias_w->ne[3] != 1 ||
            (joint_b->ne[0] % 3) != 0) {
        return 0;
    }
    const int64_t rank = joint_b->ne[0] / 3;
    const int64_t nb   = joint_b->ne[1];
    if (rank <= 0 || rank > 2048 || nb <= 0 || nb > 64) {
        return 0;
    }

    auto is_chunk = [&](const ggml_tensor * c, int64_t chunk_idx) -> bool {
        if (!c || c->op != GGML_OP_CONT || c->type != GGML_TYPE_F32 || c->ne[0] != rank || c->ne[1] != nb ||
                c->ne[2] != 1 || c->ne[3] != 1) {
            return false;
        }
        const ggml_tensor * v = c->src[0];
        if (!v || v->op != GGML_OP_VIEW || v->src[0] != joint_b || v->ne[0] != rank || v->ne[1] != nb) {
            return false;
        }
        size_t off = 0;
        memcpy(&off, v->op_params, sizeof(size_t));
        return off == (size_t) (chunk_idx * rank * sizeof(float)) && v->nb[1] == joint_b->nb[1];
    };

    ggml_tensor * c0 = nullptr, * c1 = nullptr, * c2 = nullptr;
    ggml_tensor * gate = nullptr, * cand = nullptr, * latent = nullptr;
    ggml_tensor * diff = nullptr, * prod = nullptr, * state_out = nullptr;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 24; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CONT) {
            if (!c0 && is_chunk(t, 0)) { c0 = t; }
            else if (!c1 && is_chunk(t, 1)) { c1 = t; }
            else if (!c2 && is_chunk(t, 2)) { c2 = t; }
        } else if (ink_is_unary(t, GGML_UNARY_OP_SIGMOID) && c0 && t->src[0] == c0) {
            gate = t;
        } else if (ink_is_unary(t, GGML_UNARY_OP_TANH)) {
            if (c1 && t->src[0] == c1) { cand = t; }
            else if (c2 && t->src[0] == c2) { latent = t; }
        } else if (t->op == GGML_OP_SUB && cand && t->src[1] == cand) {
            diff = t;
        } else if (t->op == GGML_OP_MUL && gate && diff &&
                ((t->src[0] == gate && t->src[1] == diff) || (t->src[0] == diff && t->src[1] == gate))) {
            prod = t;
        } else if (t->op == GGML_OP_ADD && cand && prod &&
                ((t->src[0] == cand && t->src[1] == prod) || (t->src[0] == prod && t->src[1] == cand))) {
            state_out = t;
        }
    }
    if (!c0 || !c1 || !c2 || !gate || !cand || !diff || !prod || !state_out || !latent) {
        return 0;
    }
    const ggml_tensor * state_in = diff->src[0];
    if (!state_in || state_in->type != GGML_TYPE_F32 || !ggml_is_contiguous(state_in) ||
            !ggml_is_contiguous(state_out) || !ggml_is_contiguous(latent) ||
            state_in->ne[0] != rank || state_in->ne[1] != nb || state_in->ne[2] != 1 || state_in->ne[3] != 1 ||
            !(state_out->flags & GGML_TENSOR_FLAG_COMPUTE)) {
        return 0;
    }

    ggml_tensor * set[10] = { joint_b, c0, gate, c1, cand, diff, prod, state_out, c2, latent };
    const ggml_tensor * outs[2] = { state_out, latent };
    const int last = dspark_run_check(cgraph, i, set, 10, latent, outs, 2);
    if (last < 0) {
        return 0;
    }
    if (ink_overlap(state_out, joint_raw) || ink_overlap(state_out, bias_w) || ink_overlap(state_out, state_in) ||
            ink_overlap(latent, joint_raw) || ink_overlap(latent, bias_w) || ink_overlap(latent, state_in) ||
            ink_overlap(state_out, latent)) {
        return 0;
    }
    if (ctx) {
        ggml_cuda_dspark_gru_update(*ctx, joint_raw, bias_w, state_in, state_out, latent);
    }
    return last - i;
}

// [DSPARK HEAD] Fuse folded Markov head GEMV (full vocab MUL_MAT or shortlist MUL_MAT_ID) + fold_bias + base
// + softcap(cap) + [unpad slice] + (TOP_K + [ids remap] + Gumbel-max | ARGMAX + [ids remap]) into 2 kernels
// (dspark-head.cu). Kill switch: GGML_CUDA_DSPARK_HEAD=0.
static int ggml_cuda_try_fuse_dspark_head(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_dspark_head_enabled()) {
        return 0;
    }
    ggml_tensor * bias_mm = cgraph->nodes[i];
    const bool is_shortlist = bias_mm->op == GGML_OP_MUL_MAT_ID;
    if (!is_shortlist && bias_mm->op != GGML_OP_MUL_MAT) {
        return 0;
    }
    const ggml_tensor * fold_w = bias_mm->src[0];
    const ggml_tensor * latent = bias_mm->src[1];
    const ggml_tensor * ids_in = is_shortlist ? bias_mm->src[2] : nullptr;
    if (!fold_w || !latent || fold_w->type != GGML_TYPE_F16 || fold_w->ne[0] != 256 || !ggml_is_contiguous(fold_w) ||
            latent->type != GGML_TYPE_F32 || latent->ne[0] != 256 || !ggml_is_contiguous(latent)) {
        return 0;
    }
    int64_t nb = 0;
    int64_t n_mm_rows = 0;
    const ggml_tensor * ids_vec = nullptr;
    if (is_shortlist) {
        if (!ids_in || ids_in->type != GGML_TYPE_I32 || fold_w->ne[1] != 1 || fold_w->ne[3] != 1 ||
                latent->ne[1] != 1 || latent->ne[3] != 1 || bias_mm->ne[0] != 1 || bias_mm->ne[3] != 1) {
            return 0;
        }
        if (ids_in->nb[0] != sizeof(int32_t) || (ids_in->ne[1] > 1 && ids_in->nb[1] != 0)) {
            return 0;
        }
        n_mm_rows = bias_mm->ne[1];
        nb        = bias_mm->ne[2];
        ids_vec   = ids_in->view_src ? ids_in->view_src : ids_in;
        if (ids_vec->type != GGML_TYPE_I32 || ids_vec->ne[0] != n_mm_rows || !ggml_is_contiguous(ids_vec)) {
            return 0;
        }
        // Unwrap latent reshape [256, 1, nb] -> [256, nb] so nb[1] is sequence stride
        if (latent->view_src && latent->view_src->ne[0] == 256 && latent->view_src->ne[1] == nb &&
                latent->view_src->ne[2] == 1 && latent->view_src->ne[3] == 1 &&
                ggml_is_contiguous(latent->view_src)) {
            latent = latent->view_src;
        } else if (nb != 1) {
            return 0;
        }
    } else {
        if (fold_w->ne[2] != 1 || fold_w->ne[3] != 1 || latent->ne[2] != 1 || latent->ne[3] != 1 ||
                bias_mm->ne[2] != 1 || bias_mm->ne[3] != 1) {
            return 0;
        }
        n_mm_rows = bias_mm->ne[0];
        nb        = bias_mm->ne[1];
    }
    if (nb <= 0 || nb > 64 || n_mm_rows <= 0 || n_mm_rows > INT_MAX ||
            (nb > 1 && (latent->ne[1] != nb || latent->ne[2] != 1 || latent->nb[1] < (size_t) 256 * sizeof(float)))) {
        return 0;
    }

    // Walk forward to match: bias_b -> logits -> s1 -> th -> col -> [lv] -> (sampled | greedy)
    ggml_tensor * bias_b = nullptr, * logits = nullptr, * s1 = nullptr, * th = nullptr, * col = nullptr;
    ggml_tensor * lv_cont = nullptr;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 20; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (!bias_b && t->op == GGML_OP_ADD &&
                (dspark_strip_reshape(t->src[0]) == bias_mm || dspark_strip_reshape(t->src[1]) == bias_mm)) {
            bias_b = t;
        } else if (bias_b && !logits && t->op == GGML_OP_ADD && (t->src[0] == bias_b || t->src[1] == bias_b)) {
            logits = t;
        } else if (logits && !s1 && t->op == GGML_OP_SCALE && t->src[0] == logits) {
            s1 = t;
        } else if (s1 && !th && ink_is_unary(t, GGML_UNARY_OP_TANH) && t->src[0] == s1) {
            th = t;
        } else if (th && !col && t->op == GGML_OP_SCALE && t->src[0] == th) {
            col = t;
        } else if (col && !lv_cont && !is_shortlist && t->op == GGML_OP_CONT &&
                t->src[0] && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == col) {
            size_t off = 0;
            memcpy(&off, t->src[0]->op_params, sizeof(size_t));
            if (off == 0 && t->ne[1] == nb && t->ne[0] > 0 && t->ne[0] <= n_mm_rows && t->src[0]->nb[1] == col->nb[1]) {
                lv_cont = t;
            }
        }
    }
    if (!bias_b || !logits || !s1 || !th || !col) {
        return 0;
    }
    const ggml_tensor * fold_bias = (dspark_strip_reshape(bias_b->src[0]) == bias_mm) ? bias_b->src[1] : bias_b->src[0];
    const ggml_tensor * base_in   = (logits->src[0] == bias_b) ? logits->src[1] : logits->src[0];
    if (!fold_bias || !base_in || fold_bias->type != GGML_TYPE_F32 || base_in->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(fold_bias) || fold_bias->ne[0] != n_mm_rows || fold_bias->ne[1] != 1 ||
            base_in->ne[0] != n_mm_rows || base_in->ne[1] != nb || base_in->ne[2] != 1 || base_in->ne[3] != 1 ||
            base_in->nb[0] != sizeof(float) || (base_in->nb[1] % sizeof(float)) != 0) {
        return 0;
    }
    const float inv_cap = ggml_get_op_params_f32(s1, 0);
    const float b1      = ggml_get_op_params_f32(s1, 1);
    const float cap     = ggml_get_op_params_f32(col, 0);
    const float b2      = ggml_get_op_params_f32(col, 1);
    if (!(cap > 0.0f) || !(inv_cap > 0.0f) || b1 != 0.0f || b2 != 0.0f || fabsf(cap * inv_cap - 1.0f) > 1e-5f) {
        return 0;
    }

    ggml_tensor * lv = lv_cont ? lv_cont : col;
    const int64_t n_eval = lv->ne[0];
    if (n_eval <= 0 || n_eval > n_mm_rows) {
        return 0;
    }

    // Match either Sampled (TOP_K + GET_ROWS(vals) + [GET_ROWS(cand_remap)] + SCALE + ADD(noise) + ARGMAX + GET_ROWS(prev))
    // or Greedy (ARGMAX + [GET_ROWS(prev_remap)])
    ggml_tensor * tk = nullptr, * cand_local = nullptr, * vals_gr = nullptr, * vals_view = nullptr;
    ggml_tensor * cand_gr = nullptr, * cand_view = nullptr;
    ggml_tensor * sc = nullptr, * gn = nullptr, * pick = nullptr, * prev_gr = nullptr;
    ggml_tensor * am_greedy = nullptr, * prev_greedy_gr = nullptr;

    for (int j = i + 5; j < cgraph->n_nodes && j < i + 56; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (!tk && t->op == GGML_OP_TOP_K && t->src[0] == lv) {
            tk = t;
        } else if (tk && !cand_local && t->op == GGML_OP_CONT && t->src[0] == tk) {
            cand_local = t;
        } else if (cand_local && !vals_gr && t->op == GGML_OP_GET_ROWS &&
                dspark_strip_reshape(t->src[0]) == lv && t->src[1] == cand_local) {
            vals_gr = t;
        } else if (vals_gr && !vals_view && t->op == GGML_OP_RESHAPE && t->src[0] == vals_gr) {
            vals_view = t;
        } else if (is_shortlist && cand_local && !cand_gr && t->op == GGML_OP_GET_ROWS &&
                dspark_strip_reshape(t->src[0]) == ids_vec && dspark_strip_reshape(t->src[1]) == cand_local) {
            cand_gr = t;
        } else if (cand_gr && !cand_view && t->op == GGML_OP_RESHAPE && t->src[0] == cand_gr) {
            cand_view = t;
        } else if (vals_gr && !sc && t->op == GGML_OP_SCALE && dspark_strip_reshape(t->src[0]) == vals_gr) {
            sc = t;
        } else if (sc && !gn && t->op == GGML_OP_ADD && (t->src[0] == sc || t->src[1] == sc)) {
            gn = t;
        } else if (gn && !pick && t->op == GGML_OP_ARGMAX && t->src[0] == gn) {
            pick = t;
        } else if (pick && !prev_gr && t->op == GGML_OP_GET_ROWS &&
                dspark_strip_reshape(t->src[0]) == (is_shortlist ? cand_gr : cand_local) &&
                dspark_strip_reshape(t->src[1]) == pick) {
            prev_gr = t;
            break;
        } else if (!tk && !am_greedy && t->op == GGML_OP_ARGMAX && t->src[0] == lv) {
            am_greedy = t;
            if (!is_shortlist) {
                break;
            }
        } else if (is_shortlist && am_greedy && !prev_greedy_gr && t->op == GGML_OP_GET_ROWS &&
                dspark_strip_reshape(t->src[0]) == ids_vec && t->src[1] == am_greedy) {
            prev_greedy_gr = t;
            break;
        }
    }

    ggml_tensor * set[24];
    int n_set = 0;
    set[n_set++] = bias_mm;
    set[n_set++] = bias_b;
    set[n_set++] = logits;
    set[n_set++] = s1;
    set[n_set++] = th;
    set[n_set++] = col;
    if (lv_cont) {
        set[n_set++] = lv_cont;
    }

    if (tk && cand_local && vals_gr && sc && gn && pick && prev_gr && (!is_shortlist || cand_gr)) {
        const int sk = (int) tk->ne[0];
        if (sk < 1 || sk > 64 || n_eval < sk) {
            return 0;
        }
        const float inv_temp = ggml_get_op_params_f32(sc, 0);
        const float sc_b     = ggml_get_op_params_f32(sc, 1);
        if (!(inv_temp > 0.0f) || sc_b != 0.0f) {
            return 0;
        }
        const ggml_tensor * noise_in = (gn->src[0] == sc) ? gn->src[1] : gn->src[0];
        if (!noise_in || noise_in->type != GGML_TYPE_F32 || noise_in->ne[0] != sk || noise_in->ne[1] != nb ||
                noise_in->nb[0] != sizeof(float) || (noise_in->nb[1] % sizeof(float)) != 0) {
            return 0;
        }

        set[n_set++] = tk;
        set[n_set++] = cand_local;
        set[n_set++] = vals_gr;
        if (cand_gr) {
            set[n_set++] = cand_gr;
        }
        set[n_set++] = sc;
        set[n_set++] = gn;
        set[n_set++] = pick;
        set[n_set++] = prev_gr;

        // Require explicit [sk, nb] RESHAPE views for vals (and cand in shortlist mode) so sequence stride nb[1]
        // is guaranteed to equal sk elements rather than GET_ROWS's inner dim-0 stride of 1 element.
        if (!vals_view || vals_view->ne[0] != sk || vals_view->ne[1] != nb || vals_view->ne[2] != 1 ||
                vals_view->ne[3] != 1 || !ggml_is_contiguous(vals_view)) {
            return 0;
        }
        ggml_tensor * cand_out = nullptr;
        if (is_shortlist) {
            if (!cand_view || cand_view->ne[0] != sk || cand_view->ne[1] != nb || cand_view->ne[2] != 1 ||
                    cand_view->ne[3] != 1 || !ggml_is_contiguous(cand_view)) {
                return 0;
            }
            cand_out = cand_view;
        } else {
            if (cand_local->ne[0] != sk || cand_local->ne[1] != nb || cand_local->ne[2] != 1 ||
                    cand_local->ne[3] != 1 || !ggml_is_contiguous(cand_local)) {
                return 0;
            }
            cand_out = cand_local;
        }
        ggml_tensor * vals_out = vals_view;
        const ggml_tensor * outs[6] = {
            cand_gr ? cand_gr : cand_local,
            cand_out,
            vals_gr,
            vals_out,
            prev_gr,
            nullptr,
        };
        const int last = dspark_run_check(cgraph, i, set, n_set, prev_gr, outs, 5);
        if (last < 0) {
            return 0;
        }
        if (!(cand_out->flags & GGML_TENSOR_FLAG_COMPUTE) && !((cand_gr ? cand_gr : cand_local)->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }
        if (!(vals_gr->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            return 0;
        }

        const ggml_tensor * ins[6] = { fold_w, latent, fold_bias, base_in, ids_vec, noise_in };
        const ggml_tensor * wouts[3] = { cand_out, vals_out, prev_gr };
        for (int o = 0; o < 3; ++o) {
            for (int k = 0; k < 6; ++k) {
                if (ins[k] && ink_overlap(wouts[o], ins[k])) {
                    return 0;
                }
            }
            for (int o2 = o + 1; o2 < 3; ++o2) {
                if (ink_overlap(wouts[o], wouts[o2])) {
                    return 0;
                }
            }
        }
        if (ctx) {
            if (!ggml_cuda_dspark_head_launch(*ctx, fold_w, latent, fold_bias, base_in,
                    is_shortlist ? ids_vec : nullptr, noise_in, cand_out, vals_out, prev_gr,
                    n_eval, sk, cap, inv_temp)) {
                return 0;
            }
        }
        return last - i;
    }

    if (am_greedy && (!is_shortlist || prev_greedy_gr)) {
        set[n_set++] = am_greedy;
        ggml_tensor * prev_out = am_greedy;
        if (prev_greedy_gr) {
            set[n_set++] = prev_greedy_gr;
            prev_out = prev_greedy_gr;
        }
        const ggml_tensor * outs[1] = { prev_out };
        const int last = dspark_run_check(cgraph, i, set, n_set, prev_out, outs, 1);
        if (last < 0) {
            return 0;
        }
        const ggml_tensor * ins[5] = { fold_w, latent, fold_bias, base_in, ids_vec };
        for (int k = 0; k < 5; ++k) {
            if (ins[k] && ink_overlap(prev_out, ins[k])) {
                return 0;
            }
        }
        if (ctx) {
            if (!ggml_cuda_dspark_head_launch(*ctx, fold_w, latent, fold_bias, base_in,
                    is_shortlist ? ids_vec : nullptr, nullptr, nullptr, nullptr, prev_out,
                    n_eval, 1, cap, 1.0f)) {
                return 0;
            }
        }
        return last - i;
    }

    return 0;
}

// [FUSE KVCONV] (fuse-kvconv.cuh, default on; GGML_CUDA_FUSE_KVCONV=0 = off): two conv-epilogue runs (SSM_CONV, ADD,
// SCALE) whose only nodes in between are the second ring's planned (skipped) CONCAT / window nodes and views, as one
// launch. Neither unit may read or write what the other writes (unfused, the first ran entirely before the second).
static int ggml_cuda_try_fuse_kvconv(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_fuse_kvconv_on()) {
        return 0;
    }
    ggml_tensor * c1 = cgraph->nodes[i];
    if (c1->op != GGML_OP_SSM_CONV) {
        return 0;
    }
    const int n1 = ggml_cuda_try_fuse_ink_conv_epi(nullptr, cgraph, i);
    if (n1 <= 0) {
        return 0;
    }
    const int last1 = i + n1;
    ggml_tensor * sc1 = cgraph->nodes[last1];
    if (sc1->op != GGML_OP_SCALE || sc1->src[0]->op != GGML_OP_ADD) {
        return 0; // the plain epilogue only (no residual)
    }
    int j = -1;
    for (int k = last1 + 1; k < cgraph->n_nodes && k <= last1 + 48; ++k) {
        if (cgraph->nodes[k]->op == GGML_OP_SSM_CONV) {
            j = k;
            break;
        }
    }
    if (j < 0) {
        return 0;
    }
    ggml_tensor * c2 = cgraph->nodes[j];
    ggml_cuda_conv_ring_match m1, m2;
    if (c2->ne[1] != c1->ne[1] || !ggml_cuda_conv_ring_match_at(cgraph, i, m1) || !ggml_cuda_conv_ring_match_at(cgraph, j, m2)) {
        return 0;
    }
    for (int k = last1 + 1; k < j; ++k) {
        if (ggml_cuda_is_view_or_noop(cgraph->nodes[k])) {
            continue;
        }
        if (std::find(m2.skip.begin(), m2.skip.end(), k) == m2.skip.end()) {
            return 0;
        }
    }
    const int n2 = ggml_cuda_try_fuse_ink_conv_epi(nullptr, cgraph, j);
    if (n2 <= 0) {
        return 0;
    }
    const int last2 = j + n2;
    ggml_tensor * sc2 = cgraph->nodes[last2];
    if (sc2->op != GGML_OP_SCALE || sc2->src[0]->op != GGML_OP_ADD || last2 - i + 1 > 96) {
        return 0;
    }
    if (!ctx) {
        return last2 - i;
    }
    // eval: the gap's compute nodes are skipped by the ring plan (the second launch writes them)
    if (!g_ink_ring_skip || (int) g_ink_ring_skip->size() <= last2) {
        return 0;
    }
    for (int k = last1 + 1; k < j; ++k) {
        if (!ggml_cuda_is_view_or_noop(cgraph->nodes[k]) && !(*g_ink_ring_skip)[k]) {
            return 0;
        }
    }
    auto add_x = [](const ggml_tensor * add, const ggml_tensor * conv) -> const ggml_tensor * {
        for (int k = 0; k < 2; ++k) {
            const ggml_tensor * v = add->src[k];
            while (v && v != conv && ggml_cuda_is_view_or_noop(v)) {
                v = v->src[0];
            }
            if (v == conv) {
                return add->src[1 - k];
            }
        }
        return nullptr;
    };
    const ggml_tensor * x1 = add_x(sc1->src[0], c1);
    const ggml_tensor * x2 = add_x(sc2->src[0], c2);
    if (!x1 || !x2) {
        return 0;
    }
    // what each unit reads and writes
    const ggml_tensor * rd[2][3 + GGML_CUDA_CONV_RING_MAX_WIN];
    const ggml_tensor * wr[2][1 + GGML_CUDA_CONV_RING_MAX_WIN];
    int nrd[2] = { 0, 0 }, nwr[2] = { 0, 0 };
    const ggml_cuda_conv_ring_match * ms[2] = { &m1, &m2 };
    ggml_tensor * cs[2] = { c1, c2 };
    ggml_tensor * os[2] = { sc1, sc2 };
    for (int u = 0; u < 2; ++u) {
        rd[u][nrd[u]++] = ms[u]->concat->src[0];
        rd[u][nrd[u]++] = ms[u]->concat->src[1];
        rd[u][nrd[u]++] = cs[u]->src[1];
        wr[u][nwr[u]++] = os[u];
        for (int k = 0; k < ms[u]->n_win; ++k) {
            if (ms[u]->win[k].rows) {
                rd[u][nrd[u]++] = ms[u]->win[k].rows;
            }
            wr[u][nwr[u]++] = ms[u]->win[k].dst;
        }
    }
    for (int u = 0; u < 2; ++u) {
        const int o = 1 - u;
        for (int a = 0; a < nwr[u]; ++a) {
            for (int b = 0; b < nrd[o]; ++b) {
                if (ink_overlap(wr[u][a], rd[o][b])) {
                    return 0;
                }
            }
            for (int b = 0; b < nwr[o]; ++b) {
                if (ink_overlap(wr[u][a], wr[o][b])) {
                    return 0;
                }
            }
        }
    }
    if (!ggml_cuda_op_kvconv_pair(*ctx, c1, x1, sc1, ggml_get_op_params_f32(sc1, 0), ggml_get_op_params_f32(sc1, 1),
                                        c2, x2, sc2, ggml_get_op_params_f32(sc2, 0), ggml_get_op_params_f32(sc2, 1))) {
        return 0;
    }
    return last2 - i;
}

// fused KVSTORE launches (process-wide; test-backend-ops reads them as "ink_kvstore")
static std::atomic<int64_t> g_fuse_kvstore_count{0};
// fused WIDE_VERIFY_APPEND launches (process-wide; test-backend-ops reads them as "wide_verify_append")
static std::atomic<int64_t> g_fuse_wide_verify_append_count{0};

// [FUSE KVSTORE] (fuse-kvstore.cuh, GGML_CUDA_FUSE_KVSTORE=1, default off): TURBO_WHT(Q, group 256), then the K and V
// SET_ROWS into the SJ-KVaRN TQ6_0 cache (256-point write rotation) with only views between, in one launch; the rotated
// Q stays an output.
// [WIDEVERIFY W5] (fattn-sjkvarn-wide.cuh, GGML_SJKVARN_WIDE_VERIFY_APPEND=1 with GGML_SJKVARN_WIDE_VERIFY=1, default off):
// the K and V SET_ROWS (256-point write rotation) plus views and an eligible rotated wide-verify FLASH_ATTN_EXT fold the
// KV writes into W3's Q-rotation prologue launch (bit-exact to set_rows_sj_kvarn_rot + wide_verify_run).
static int ggml_cuda_try_fuse_kvstore(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * first = cgraph->nodes[i];
    if (first->op == GGML_OP_SET_ROWS) {
        if (!ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_append_enabled()) {
            return 0;
        }
        ggml_tensor * st[2] = { first, nullptr };
        ggml_tensor * fa    = nullptr;
        for (int j = i + 1; j < cgraph->n_nodes && j < i + 32; ++j) {
            ggml_tensor * t = cgraph->nodes[j];
            if (st[1] == nullptr && t->op == GGML_OP_SET_ROWS) {
                st[1] = t;
            } else if (st[1] != nullptr && t->op == GGML_OP_FLASH_ATTN_EXT) {
                fa = t;
                break;
            } else if (!ggml_cuda_is_view_or_noop(t)) {
                break;
            }
        }
        if (st[1] == nullptr || fa == nullptr) {
            return 0;
        }
        for (int k = 0; k < 2; ++k) {
            if (!ggml_cuda_kvstore_store_ok(st[k]) || !(st[k]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                    ggml_cuda_kv_stream_runtime_from_tensor(st[k]) != nullptr) {
                return 0;
            }
        }
        if (!(fa->flags & GGML_TENSOR_FLAG_COMPUTE) || st[0]->src[1]->type != st[1]->src[1]->type) {
            return 0;
        }
        const int device = ctx ? ctx->device : -1;
        if (!ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_append_applies(fa, device, ctx == nullptr)) {
            return 0;
        }
        if (ggml_cuda_kv_stream_runtime_from_tensor(fa->src[1]) != nullptr ||
                ggml_cuda_kv_stream_runtime_from_tensor(fa->src[2]) != nullptr) {
            return 0;
        }
        const ggml_tensor * bk0 = ink_base(st[0]);
        const ggml_tensor * bk1 = ink_base(st[1]);
        const ggml_tensor * fk  = ink_base(fa->src[1]);
        const ggml_tensor * fv  = ink_base(fa->src[2]);
        if (bk0 == bk1 || fk == fv) {
            return 0;
        }
        ggml_tensor * sk = nullptr;
        ggml_tensor * sv = nullptr;
        if (bk0 == fk && bk1 == fv) {
            sk = st[0];
            sv = st[1];
        } else if (bk0 == fv && bk1 == fk) {
            sk = st[1];
            sv = st[0];
        } else {
            return 0;
        }
        const int64_t n_q    = fa->src[0]->ne[1];
        const int64_t kv_dim = fa->src[1]->ne[0] * fa->src[1]->ne[2];
        if (sk->ne[0] != kv_dim || sv->ne[0] != kv_dim ||
                sk->ne[2] != 1 || sk->ne[3] != 1 || sv->ne[2] != 1 || sv->ne[3] != 1 ||
                sk->src[0]->ne[0] != kv_dim || sv->src[0]->ne[0] != kv_dim ||
                sk->src[0]->ne[1] != n_q || sv->src[0]->ne[1] != n_q ||
                sk->src[0]->ne[2] != 1 || sk->src[0]->ne[3] != 1 ||
                sv->src[0]->ne[2] != 1 || sv->src[0]->ne[3] != 1) {
            return 0;
        }
        ggml_tensor * set[3]        = { st[0], st[1], fa };
        const ggml_tensor * outs[3] = { st[0], st[1], fa };
        const int last = dspark_run_check(cgraph, i, set, 3, fa, outs, 3);
        if (last < 0) {
            return 0;
        }
        if (ink_overlap(sk, sv) || ink_overlap(fa, sk) || ink_overlap(fa, sv)) {
            return 0;
        }
        const ggml_tensor * fa_reads[6] = { fa->src[0], fa->src[1], fa->src[2], fa->src[3], fa->src[5], fa->src[6] };
        for (const ggml_tensor * r : fa_reads) {
            if (r && ink_overlap(fa, r)) {
                return 0;
            }
        }
        const ggml_tensor * st_reads[8] = {
            fa->src[0], fa->src[3], fa->src[5], fa->src[6],
            sk->src[0], sk->src[1], sv->src[0], sv->src[1],
        };
        for (const ggml_tensor * r : st_reads) {
            if (r && (ink_overlap(sk, r) || ink_overlap(sv, r))) {
                return 0;
            }
        }
        if (!ctx) {
            return last - i;
        }
        if (!ggml_cuda_flash_attn_ext_sj_kvarn_wide_verify_run_append(*ctx, fa, sk, sv)) {
            return 0;
        }
        ++g_fuse_wide_verify_append_count;
        return last - i;
    }

    ggml_tensor * wht = first;
    if (!ggml_cuda_fuse_kvstore_on() || wht->op != GGML_OP_TURBO_WHT || !ggml_cuda_kvstore_wht_ok(wht)) {
        return 0;
    }
    ggml_tensor * st[2] = { nullptr, nullptr };
    int n_st = 0;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 10 && n_st < 2; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_SET_ROWS) {
            st[n_st++] = t;
        } else if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    if (n_st < 2) {
        return 0;
    }
    for (int k = 0; k < 2; ++k) {
        // a streamed KV cache: its SET_ROWS also maintain the mirror and the staged rows
        if (!ggml_cuda_kvstore_store_ok(st[k]) || !(st[k]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                ggml_cuda_kv_stream_runtime_from_tensor(st[k]) != nullptr) {
            return 0;
        }
    }
    if (!(wht->flags & GGML_TENSOR_FLAG_COMPUTE) || st[0]->src[1]->type != st[1]->src[1]->type ||
            ink_base(st[0]) == ink_base(st[1])) {
        return 0;
    }
    ggml_tensor * set[3] = { wht, st[0], st[1] };
    const int last = ink_run_check(cgraph, i, set, 3, st[1], wht);
    if (last < 0) {
        return 0;
    }
    for (int k = 0; k < 2; ++k) {
        if (ink_overlap(st[k], wht->src[0]) || ink_overlap(st[k], wht)) {
            return 0;
        }
        for (int s = 0; s < 2; ++s) {
            if (ink_overlap(wht, st[k]->src[s]) || ink_overlap(st[k], st[k]->src[s]) || ink_overlap(st[k], st[1 - k]->src[s])) {
                return 0;
            }
        }
    }
    if (!ctx) {
        return last - i;
    }
    if (!ggml_cuda_kvstore_launch(*ctx, wht, st[0], st[1])) {
        return 0;
    }
    ++g_fuse_kvstore_count;
    return last - i;
}

// [FUSE RELMERGE] (fuse-relmerge.cuh, default on; GGML_CUDA_FUSE_RELMERGE=0 = off): the far / near merge of an Inkling
// full-attention visit (llama-graph.cpp inkrel_merge: [unpack CONCAT,] ADD(far LSE, table constant), CONCAT, FILL 0,
// CONCAT, SOFT_MAX, CONT, MUL, CONT, MUL, ADD [, SIGMOID(gate), MUL]) as one launch; same values
static bool fuse_rm_f32c(const ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static int ggml_cuda_try_fuse_relmerge(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (!ggml_cuda_fuse_relmerge_on()) {
        return 0;
    }
    ggml_tensor * n0 = cgraph->nodes[i];
    if (n0->op != GGML_OP_CONCAT && n0->op != GGML_OP_ADD) {
        return 0;
    }
    // the unpack CONCAT of the far output comes before the LSE nodes, with a few views between: up to ~16 nodes ahead
    int ism = -1;
    for (int j = i + 1; j < cgraph->n_nodes && j < i + 24 && ism < 0; ++j) {
        if (cgraph->nodes[j]->op == GGML_OP_SOFT_MAX && cgraph->nodes[j]->ne[0] == 3) {
            ism = j;
        }
    }
    if (ism < 0) {
        return 0;
    }
    ggml_tensor * sm = cgraph->nodes[ism];
    float sm_scale, sm_bias;
    memcpy(&sm_scale, (const float *) sm->op_params + 0, sizeof(float));
    memcpy(&sm_bias,  (const float *) sm->op_params + 1, sizeof(float));
    if (!fuse_rm_f32c(sm) || sm->src[1] || sm->src[2] || sm_scale != 1.0f || sm_bias != 0.0f || sm->ne[3] != 1) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    const int64_t H = sm->ne[1];
    const int64_t T = sm->ne[2];
    ggml_tensor * c2 = sm->src[0];
    if (!c2 || c2->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c2, 0) != 0 || !fuse_rm_f32c(c2)) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    ggml_tensor * c1 = (ggml_tensor *) ink_through_views(c2->src[0]);
    ggml_tensor * f0 = (ggml_tensor *) ink_through_views(c2->src[1]);
    if (!c1 || c1->op != GGML_OP_CONCAT || ggml_get_op_params_i32(c1, 0) != 0 || !fuse_rm_f32c(c1) || c1->ne[0] != 2 ||
            !f0 || f0->op != GGML_OP_FILL || ggml_get_op_params_f32(f0, 0) != 0.0f || ggml_nelements(f0) != H*T) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    ggml_tensor * la = (ggml_tensor *) ink_through_views(c1->src[0]);
    const ggml_tensor * lbv = c1->src[1];
    if (!la || la->op != GGML_OP_ADD || !fuse_rm_f32c(la) || ggml_nelements(la) != H*T || !fuse_rm_f32c(lbv) || ggml_nelements(lbv) != H*T) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    const ggml_tensor * lf = la->src[0];
    const ggml_tensor * cf = la->src[1];
    if (!fuse_rm_f32c(lf) || !ggml_are_same_shape(lf, la) || lf->ne[0] != H || !cf || cf->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(cf, la) || cf->nb[0] % sizeof(float) != 0 || cf->nb[1] % sizeof(float) != 0) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    // the weights and the merge
    ggml_tensor * ca = nullptr, * cb = nullptr, * ma = nullptr, * mb = nullptr, * fadd = nullptr;
    int ilast = ism;
    for (int j = ism + 1; j < cgraph->n_nodes && j < ism + 12 && !fadd; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (t->op == GGML_OP_CONT && t->src[0] && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == sm &&
                ggml_nelements(t) == H*T && t->type == GGML_TYPE_F32) {
            const size_t offs = t->src[0]->view_offs;
            if (offs == 0 && !ca) {
                ca = t;
            } else if (offs == sizeof(float) && !cb) {
                cb = t;
            }
        } else if (t->op == GGML_OP_MUL && ca && t->src[1] == ca && !ma) {
            ma = t;
        } else if (t->op == GGML_OP_MUL && cb && t->src[1] == cb && !mb) {
            mb = t;
        } else if (t->op == GGML_OP_ADD && ma && mb && t->src[0] == ma && t->src[1] == mb) {
            fadd = t;
            ilast = j;
        }
    }
    if (!fadd || !fuse_rm_f32c(fadd) || !fuse_rm_f32c(ma) || !fuse_rm_f32c(mb) || ma->ne[1] != H || ma->ne[2] != T ||
            !ggml_are_same_shape(ma, mb) || !ggml_are_same_shape(ma, fadd)) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    const int64_t dv = ma->ne[0];
    if (dv < 32 || dv > 1024 || dv % 32 != 0) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    // the output gate: MUL(reshape(fadd), SIGMOID(gate)) right after
    ggml_tensor * sig = nullptr, * gm = nullptr;
    for (int j = ilast + 1; j < cgraph->n_nodes && j < ilast + 4 && !gm; ++j) {
        ggml_tensor * t = cgraph->nodes[j];
        if (ink_is_unary(t, GGML_UNARY_OP_SIGMOID) && !sig) {
            sig = t;
        } else if (t->op == GGML_OP_MUL && sig && ((ink_through_views(t->src[0]) == fadd && t->src[1] == sig) ||
                                                    (ink_through_views(t->src[1]) == fadd && t->src[0] == sig))) {
            gm = t;
        } else if (!ggml_cuda_is_view_or_noop(t)) {
            break;
        }
    }
    const ggml_tensor * gate = gm ? sig->src[0] : nullptr;
    if (gm && (!fuse_rm_f32c(gm) || !fuse_rm_f32c(sig) || !fuse_rm_f32c(gate) || ggml_nelements(gate) != dv*H*T ||
               ggml_nelements(gm) != dv*H*T)) {
        gm = nullptr;
        gate = nullptr;
    }
    // the near output o_b (contiguous) and the far output o_a (contiguous, or the unpack CONCAT of two views)
    const ggml_tensor * obv = mb->src[0];
    if (!fuse_rm_f32c(obv) || ggml_nelements(obv) != dv*H*T || obv->ne[0] != dv) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    const ggml_tensor * oav = ma->src[0];
    if (!oav || oav->type != GGML_TYPE_F32 || ggml_nelements(oav) != dv*H*T || oav->ne[0] != dv || !ggml_is_contiguous(oav)) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    ggml_tensor * unpack = nullptr;
    {
        const ggml_tensor * u = oav;
        while (u && u->op == GGML_OP_RESHAPE) {
            u = u->src[0];
        }
        if (u && u->op == GGML_OP_CONCAT) {
            unpack = (ggml_tensor *) u;
        }
    }
    ggml_cuda_relmerge_args a = {};
    if (unpack) {
        const ggml_tensor * v0 = unpack->src[0];
        const ggml_tensor * v1 = unpack->src[1];
        if (ggml_get_op_params_i32(unpack, 0) != 1 || !fuse_rm_f32c(unpack) || !v0 || !v1 || v0->type != GGML_TYPE_F32 ||
                v1->type != GGML_TYPE_F32 || !ggml_are_same_shape(v0, v1) || v0->ne[0] != dv || v0->nb[0] != sizeof(float) ||
                v1->nb[0] != sizeof(float) || v0->ne[1]*2*v0->ne[2] != H || v0->ne[3] != T) {
            return ink_why(g_why_rm, __LINE__, false);
        }
        a.a0 = (const char *) v0->data; a.a0_nb1 = v0->nb[1]; a.a0_nb2 = v0->nb[2]; a.a0_nb3 = v0->nb[3];
        a.a1 = (const char *) v1->data; a.a1_nb1 = v1->nb[1]; a.a1_nb2 = v1->nb[2]; a.a1_nb3 = v1->nb[3];
        a.g = (int) v0->ne[1];
    } else {
        a.a0 = (const char *) oav->data; a.a0_nb3 = (int64_t) (dv*H*sizeof(float));
        a.a1 = nullptr;
        a.g = 1;
    }
    ggml_tensor * out = gm ? gm : fadd;
    ggml_tensor * set[13];
    int n = 0;
    if (unpack) {
        set[n++] = unpack;
    }
    for (ggml_tensor * t : { la, c1, f0, c2, sm, ca, ma, cb, mb, fadd }) {
        set[n++] = t;
    }
    if (gm) {
        set[n++] = sig;
        set[n++] = gm;
    }
    const int last = ink_run_check(cgraph, i, set, n, out);
    if (last < 0) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    // the small inputs every thread of a block reads must not share memory with the output; the per-element ones may
    // only alias it element for element (the same layout: o_b, the gate, a contiguous o_a)
    if (ink_overlap(out, lf) || ink_overlap(out, cf) || ink_overlap(out, lbv) || (unpack && (ink_overlap(out, unpack->src[0]) ||
            ink_overlap(out, unpack->src[1]))) || (ink_overlap(out, obv) && obv->data != out->data) ||
            (!unpack && ink_overlap(out, oav) && oav->data != out->data) ||
            (gate && ink_overlap(out, gate) && gate->data != out->data)) {
        return ink_why(g_why_rm, __LINE__, false);
    }
    if (!ctx) {
        return last - i;
    }
    a.lf = (const float *) lf->data; a.lf_t = lf->nb[1]/sizeof(float);
    a.cf = (const float *) cf->data; a.cf_h = cf->nb[0]/sizeof(float); a.cf_t = cf->nb[1]/sizeof(float);
    a.ob = (const float *) obv->data; a.ob_t = dv*H;
    a.ln = (const float *) lbv->data; a.ln_t = H;
    a.gate = gate ? (const float *) gate->data : nullptr; a.gate_t = dv*H;
    a.dst = (float *) out->data; a.dst_t = dv*H;
    a.dv = (int) dv; a.H = (int) H; a.T = (int) T;
    ggml_cuda_relmerge_launch(*ctx, a);
    return last - i;
}

static int g_ink_fire[13] = {};

// ctx == nullptr: plan only (graph_optimize, tensors not allocated yet): match, launch nothing
static int ggml_cuda_try_fuse_inkglue(ggml_backend_cuda_context * ctx, ggml_cgraph * cgraph, int i) {
    if (ctx && !ctx->stream_context().concurrent_events.empty()) {
        return 0; // multi-stream graph (GGML_CUDA_GRAPH_OPT): the fused runs would skip cross-stream events
    }
    {
        const int n = ggml_cuda_try_fuse_relmerge(ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    {
        const int n = ggml_cuda_try_fuse_kvconv(ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    {
        const int n = ggml_cuda_try_fuse_dspark_head(ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    {
        const int n = ggml_cuda_try_fuse_dspark_gru(ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    {
        const int n = ggml_cuda_try_fuse_gffn_p9(ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    int (* const fns[13])(ggml_backend_cuda_context *, ggml_cgraph *, int) = {
        ggml_cuda_try_fuse_ink_nvfp4moe, ggml_cuda_try_fuse_ink_wconv, ggml_cuda_try_fuse_ink_prep, ggml_cuda_try_fuse_ink_situ, ggml_cuda_try_fuse_ink_moe_wsum, ggml_cuda_try_fuse_ink_clip, ggml_cuda_try_fuse_ink_rel,
        ggml_cuda_try_fuse_ink_conv_epi, ggml_cuda_try_fuse_ink_mix_norm, ggml_cuda_try_fuse_ink_mmgroup,
        ggml_cuda_try_fuse_ink_lgmulti, ggml_cuda_try_fuse_ink_normq, ggml_cuda_try_fuse_ink_router };
    {
        const int n = ggml_cuda_try_fuse_q8tc_fwo(ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    {
        const int n = ggml_cuda_try_fuse_ink_dyn(ctx, cgraph, i);
        if (n > 0) {
            return n;
        }
    }
    for (int k = 0; k < 13; ++k) {
        const int n = fns[k](ctx, cgraph, i);
        if (n > 0) {
            g_ink_fire[k] += ctx != nullptr;
            return n;
        }
    }
    return ggml_cuda_try_fuse_kvstore(ctx, cgraph, i);
}

static int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {

    if (ggml_cuda_fusion_disabled()) {
        return 0;
    }
    {
        const int n_ink = ggml_cuda_try_fuse_inkglue(cuda_ctx, cgraph, i);
        if (n_ink > 0) {
            return n_ink;
        }
    }
    {
        const int n_ds = ggml_cuda_try_fuse_dspine(cuda_ctx, cgraph, i);
        if (n_ds > 0) {
            return n_ds;
        }
    }

    ggml_tensor * node = cgraph->nodes[i];
    // [INKPREFILL] Inkling rel-bias mask chain (GET_ROWS .. CPY F16) as one kernel (inkmask.cu, GGML_CUDA_INK_MASK=0 off)
    if (node->op == GGML_OP_GET_ROWS && cuda_ctx->stream_context().concurrent_events.empty()) {
        // the match checks the output against every tensor the kernel reads and stages it when they alias
        const int n_rm = ggml_cuda_ink_relmask_match(cgraph, i);
        if (n_rm > 0) {
            ggml_cuda_ink_relmask_launch(*cuda_ctx, cgraph, i, n_rm);
            return n_rm;
        }
    }
    if (node->op == GGML_OP_MUL_MAT) {
        const int n_dglu = ggml_cuda_try_ai_dense_glu(*cuda_ctx, cgraph, i);   // [OPT9] 0 at once while off
        if (n_dglu > 0) {
            return n_dglu;
        }
        const int n_grp = ggml_cuda_try_ai_mmv_group(*cuda_ctx, cgraph, i);
        if (n_grp > 0) {
            return n_grp;
        }
    }
    if (node->op == GGML_OP_MUL) {
        const int n_fill = ggml_cuda_try_moe_onechain_fill(*cuda_ctx, cgraph, i);
        if (n_fill > 0) {
            return n_fill;
        }
    }
    if (node->op == GGML_OP_SSM_CONV && ggml_cuda_try_gdn_conv_norm(*cuda_ctx, cgraph, i)) {
        return 7;
    }
    if (node->op == GGML_OP_CONT && cuda_ctx->stream_context().concurrent_events.empty() &&
            GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
            ggml_cuda_info().devices[cuda_ctx->device].cc >= GGML_CUDA_CC_AMPERE &&
            ggml_cuda_match_moe_bank_routing(cgraph, i)) {
        const int outputs[] = { i + 5, i + 9, i + 13 };
        ggml_tensor * bank = cgraph->nodes[i + 10], * base = cgraph->nodes[i + 11];
        ggml_tensor * dst = cgraph->nodes[i + 13], * mask = cgraph->nodes[i + 9];
        const ggml_tensor * map = cgraph->nodes[i + 2]->src[0];
        if (!ggml_cuda_ai4_id_needs_sync(ggml_cuda_info().devices[cuda_ctx->device].cc, bank->src[0]->type) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 14, outputs, 3)) {
            const int pair_outputs[] = { i + 5, i + 9, i + 13, i + 17, i + 18 };
            if (ggml_cuda_moe_mixed_pair_enabled() && ggml_cuda_match_moe_bank_pair(cgraph, i) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 18, pair_outputs, 4)) {
                // The SwiGLU stays a separate node when another stream may run alongside the paired launch.
                const bool glu = cuda_ctx->stream_context().concurrent_events.empty() &&
                        ggml_cuda_match_moe_bank_pair_glu(cgraph, i) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, 19, pair_outputs, 5);
                ggml_tensor * bank2 = cgraph->nodes[i + 14], * base2 = cgraph->nodes[i + 15], * dst2 = cgraph->nodes[i + 17];
                ggml_tensor * glu_dst = glu ? cgraph->nodes[i + 18] : nullptr;
                bool done = ggml_cuda_moe_cache_mixed_pair_compute(*cuda_ctx, bank, base, dst, bank2, base2, dst2, map, mask,
                        glu_dst);
                if (!done && ggml_backend_buffer_is_cuda(base->src[0]->buffer) &&
                        ggml_backend_buffer_is_cuda(base2->src[0]->buffer) &&
                        base->ne[2] <= get_mmvq_mmid_max_batch(base->src[0]->type, ggml_cuda_info().devices[cuda_ctx->device].cc)) {
                    const ggml_cuda_moe_mixed_pair pair = { bank2, base2, dst2, nullptr, nullptr, nullptr, glu_dst };
                    ggml_cuda_mul_mat_id_mixed(*cuda_ctx, bank, base, dst, nullptr, nullptr, nullptr, nullptr, map, mask,
                            nullptr, nullptr, 0, &pair);
                    done = true;
                }
                if (done) {
                    cuda_ctx->fusion_stats.moe_bank_mixed += 2;
                    cuda_ctx->fusion_stats.moe_bank_routing++;
                    cuda_ctx->fusion_stats.moe_bank_pair++;
                    cuda_ctx->fusion_stats.moe_bank_pair_glu += glu;
                    return glu ? 18 : 17;
                }
            }
            if (ggml_cuda_moe_cache_mixed_compute(*cuda_ctx, bank, base, dst, map, mask)) {
                cuda_ctx->fusion_stats.moe_bank_mixed++;
                cuda_ctx->fusion_stats.moe_bank_routing++;
                return 13;
            }
            // Direct weights must retain native MMQ arithmetic above the MMVQ batch limit.
            if (ggml_backend_buffer_is_cuda(base->src[0]->buffer) &&
                    base->ne[2] <= get_mmvq_mmid_max_batch(base->src[0]->type, ggml_cuda_info().devices[cuda_ctx->device].cc)) {
                ggml_cuda_mul_mat_id_mixed(*cuda_ctx, bank, base, dst, nullptr, nullptr, nullptr, nullptr, map, mask);
                cuda_ctx->fusion_stats.moe_bank_mixed++;
                cuda_ctx->fusion_stats.moe_bank_routing++;
                return 13;
            }
        }
    }
    if (node->op == GGML_OP_MUL_MAT_ID) {
        const int output = i + 3;
        // Bank dispatch: a routed expert runs from the bank, a cache slot or the just-copied path, depending on what
        // the cache holds at that moment. All read the same weights; the summation order can differ, so reruns may
        // differ in last-digit rounding. LLAMA_MOE_BANK_DET=1 gives identical reruns.
        if (cuda_ctx->stream_context().concurrent_events.empty() && ggml_cuda_match_moe_bank_mixed(cgraph, i) &&
                GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[cuda_ctx->device].cc) &&
                ggml_cuda_info().devices[cuda_ctx->device].cc >= GGML_CUDA_CC_AMPERE &&
                !ggml_cuda_ai4_id_needs_sync(ggml_cuda_info().devices[cuda_ctx->device].cc, node->src[0]->type) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 4, &output, 1)) {
            ggml_tensor * base = cgraph->nodes[i + 1], * dst = cgraph->nodes[output];
            // set_output(RESHAPE) also exposes its SUM_ROWS storage; the fused write produces both aliases.
            const int red_outputs[] = { output, i + 7, i + 8 };
            ggml_cuda_moe_weighted_reduction_match rm;
            ggml_cuda_moe_mixed_reduce red_args;
            const ggml_cuda_moe_mixed_reduce * red = nullptr;
            if (ggml_cuda_match_moe_bank_down_reduce(cgraph, i, rm) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 9, red_outputs, 3)) {
                red_args = { rm.weights, rm.bank_ids, rm.dst };
                red = ggml_cuda_moe_mixed_reduce_supported(dst, red_args) ? &red_args : nullptr;
            }
            const auto fused = [&]() {
                cuda_ctx->fusion_stats.moe_bank_mixed++;
                if (red) {
                    cuda_ctx->fusion_stats.moe_bank_mixed_reduce++;
                    cuda_ctx->fusion_stats.moe_bank_down_reduce++;
                }
                return red ? 8 : 3;
            };
            if (ggml_cuda_moe_cache_mixed_compute(*cuda_ctx, node, base, dst, nullptr, nullptr, red)) {
                return fused();
            }
            // Direct weights must retain native MMQ arithmetic above the MMVQ batch limit.
            if (ggml_backend_buffer_is_cuda(base->src[0]->buffer) &&
                    base->ne[2] <= get_mmvq_mmid_max_batch(base->src[0]->type, ggml_cuda_info().devices[cuda_ctx->device].cc)) {
                ggml_cuda_mul_mat_id_mixed(*cuda_ctx, node, base, dst, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
                        nullptr, nullptr, 0, nullptr, red);
                return fused();
            }
        }
    }
    if (ggml_cuda_moe_cache_device_supports(node, cuda_ctx->device)) {
        if (cuda_ctx->stream_context().concurrent_events.empty() && i + 2 < cgraph->n_nodes) {
            ggml_tensor * glu = cgraph->nodes[i + 2];
            const int outputs[] = {i + 2};
            if (glu->op == GGML_OP_GLU &&
                    ((glu->src[0] == node && glu->src[1] == cgraph->nodes[i + 1]) ||
                     (glu->src[1] == node && glu->src[0] == cgraph->nodes[i + 1])) &&
                    ggml_can_fuse_subgraph(cgraph, i, {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU}, {i + 2}) &&
                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, 3, outputs, 1) &&
                    ggml_cuda_moe_cache_device_fused_compute(*cuda_ctx, glu->src[1], glu->src[0], glu)) {
                cuda_ctx->fusion_stats.mul_mat_glu++;
                return 2;
            }
        }
        return 0;
    }

    if (ggml_cuda_try_mmq_pair(*cuda_ctx, cgraph, i)) {
        return 1;
    }

    {
        const int n_gates = ggml_cuda_try_fuse_gdn_gates(*cuda_ctx, cgraph, i);
        if (n_gates >= 0) {
            return n_gates;
        }
        const int n_shg = ggml_cuda_try_fuse_shexp_gate(*cuda_ctx, cgraph, i);
        if (n_shg >= 0) {
            return n_shg;
        }
    }

    {
        const int n_hpd = ggml_cuda_try_fuse_hc_post_down(*cuda_ctx, cgraph, i);
        if (n_hpd >= 0) {
            return n_hpd;
        }
    }

    if (node->op == GGML_OP_RMS_NORM) {
        const int n_gn = ggml_cuda_try_gated_norm(*cuda_ctx, cgraph, i);
        if (n_gn >= 0) {
            return n_gn;
        }
    }

    // [HCPN] ahead of the other RMS_NORM fusions: HC_PRE_XN supersedes NORM_CAST at the norms it applies to
    if (node->op == GGML_OP_DSV4_HC_POST || node->op == GGML_OP_RMS_NORM) {
        const int n_hc = ggml_cuda_fuse_hc_norm(*cuda_ctx, cgraph, i);
        if (n_hc >= 0) {
            return n_hc;
        }
    }

    // [HCPC] the last hc_post of a B1 layer graph writes straight into the b1_carry copy
    if (node->op == GGML_OP_DSV4_HC_POST) {
        const int n_hpc = ggml_cuda_fuse_hc_post_cpy(*cuda_ctx, cgraph, i);
        if (n_hpc >= 0) {
            return n_hpc;
        }
    }

    // [HCGP] the mixer's gate GEMM + its gated hc_pre
    if (node->op == GGML_OP_MUL_MAT) {
        const int n_hgp = ggml_cuda_fuse_hc_gate_pre(*cuda_ctx, cgraph, i);
        if (n_hgp >= 0) {
            return n_hgp;
        }
    }

    // fork: optional single-token recurrent and routed-expert fusions.
    if (node->op == GGML_OP_CONCAT) {
        const int n_skip = ggml_cuda_fuse_nemotron_ssm(*cuda_ctx, cgraph, i);
        if (n_skip >= 0) {
            cuda_ctx->fusion_stats.nemotron_ssm++;
            return n_skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID) {
        const int n_skip = ggml_cuda_fuse_nemotron_moe(*cuda_ctx, cgraph, i);
        if (n_skip >= 0) {
            cuda_ctx->fusion_stats.nemotron_moe++;
            return n_skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT_ID && cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_cuda_match_shared_expert(cgraph, i, i + 3) &&
            ggml_cuda_should_fuse_mul_mat_vec_q(cgraph->nodes[i + 2]->src[1])) {
        const int outputs[] = { i + 2, i + 5 };
        if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, 6, outputs, 2)) {
            ggml_tensor * routed = cgraph->nodes[i + 2];
            ggml_tensor * shared = cgraph->nodes[i + 5];
            const ggml_tensor * up = routed->src[1];
            ggml_cuda_mm_fusion_args_host fusion{};
            fusion.gate = routed->src[0]->src[0];
            fusion.glu_op = ggml_get_glu_op(routed);
            fusion.glu_limit = ggml_get_op_params_f32(routed, 3);
            fusion.shared_up = shared->src[1]->src[0];
            fusion.shared_gate = shared->src[0]->src[0];
            fusion.shared_dst = shared;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, up->src[0], up->src[1], up->src[2], routed, &fusion);
            return 5;
        }
    }

    if (node->op == GGML_OP_MUL && cuda_ctx->stream_context().concurrent_events.empty()) {
        ggml_cuda_moe_bank_joint_match match;
        const int output = i + 6;
        if (ggml_cuda_match_moe_bank_joint(cgraph, i, match) &&
                ggml_cuda_check_fusion_memory_ranges(cgraph, i, 7, &output, 1)) {
            ggml_cuda_op_moe_bank_joint_reduction(*cuda_ctx, match.hot, match.cold, match.hot_weights, match.cold_weights, match.dst);
            return 6;
        }
    }

    if (node->op == GGML_OP_MUL) {
        ggml_cuda_moe_weighted_reduction_match match;
        if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
            const int n_combine = ggml_cuda_try_moe_combine(*cuda_ctx, cgraph, i, match);
            if (n_combine > 0) {
                return n_combine;
            }
            const int output_idx = i + match.node_count - 1;
            if (ggml_cuda_check_fusion_memory_ranges(cgraph, i, match.node_count, &output_idx, 1)) {
                if (match.bank_ids) {
                    ggml_cuda_op_moe_mixed_reduction(*cuda_ctx, match.experts, match.weights, match.bank_ids, match.dst);
                    cuda_ctx->fusion_stats.moe_bank_mixed_reduce++;
                } else {
                    ggml_cuda_op_moe_weighted_reduction(
                        *cuda_ctx, match.experts, match.expert_scale, match.weights, match.dst);
                }
                return match.node_count - 1;
            }
        }
    }

    if (node->op == GGML_OP_ADD) {
        const int n_prefill = ggml_cuda_try_fuse_prefill_norm(cuda_ctx, cgraph, i);
        if (n_prefill > 0) {
            return n_prefill;
        }
        const int n_skip = ggml_cuda_try_add_rms_norm_mul(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_RMS_NORM || (node->op == GGML_OP_MUL_MAT && ggml_exl3_bits(node->src[0]->type) != 0)) {
        const int n_skip = ggml_cuda_try_exl3_glue_fold(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    if (node->op == GGML_OP_MUL_MAT && ggml_exl3_bits(node->src[0]->type) != 0) {
        const int n_skip = ggml_cuda_try_exl3_ffn_bridge(*cuda_ctx, cgraph, i);
        if (n_skip > 0) {
            return n_skip;
        }
    }

    // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_GATED_DELTA_NET) {
        ggml_cuda_gated_delta_net_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused gated_delta_net snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_gated_delta_net_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    // ssm_scan -> cpy: scatter recurrent-state snapshots into the cache
    if (node->op == GGML_OP_SSM_SCAN) {
        ggml_cuda_ssm_scan_fused_cache fused_state_cpy;
        const int nodes_to_skip = ggml_cuda_try_ssm_scan_cache_fusion(cgraph, i, fused_state_cpy);
        if (nodes_to_skip > 0) {
#ifdef GGML_CUDA_DEBUG
            GGML_LOG_INFO("%s: fused ssm_scan snapshot copies for %s (skipped %d nodes)\n",
                          __func__, node->name, nodes_to_skip);
#endif
            ggml_cuda_op_ssm_scan_fused_cache(*cuda_ctx, node, fused_state_cpy);
            return nodes_to_skip;
        }
    }

    //topk-moe
    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
            cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
        ggml_cuda_topk_moe_args args;
        const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
        std::vector<ggml_op>    ops;
        ops.reserve(16);   // gcc 13 -Werror=stringop-overflow trips on the insert() calls below otherwise

        if (can_fuse) {
            const ggml_tensor * logits  = node->src[0];
            ggml_tensor *       weights = nullptr;
            ggml_tensor *       ids     = nullptr;
            const ggml_tensor * bias    = nullptr;
            const ggml_tensor * clamp   = nullptr;
            const ggml_tensor * scale   = nullptr;

            if (!args.delayed_softmax) {
                int out_nodes[2];  // nodes which can't be elided

                if (args.sigmoid) {
                    ops.insert(ops.end(), { GGML_OP_UNARY });
                } else if (args.sqrt_softplus) {
                    ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                } else {
                    ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                }
                ops.push_back(GGML_OP_RESHAPE);
                if (args.prob_bias) {
                    ops.push_back(GGML_OP_ADD);
                    bias = cgraph->nodes[i + ops.size() - 1]->src[1];
                }
                if (args.n_groups > 0) {
                    for (const auto & p : topk_moe_group_pattern) {
                        ops.push_back(p.op);
                    }
                }
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                out_nodes[0] = i + ops.size() - 2;
                ids = cgraph->nodes[out_nodes[0]];

                if (args.norm) {
                    ops.insert(ops.end(),
                               { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                    clamp = cgraph->nodes[i + ops.size() - 3];
                }
                if (args.scale) {
                    ops.insert(ops.end(), { GGML_OP_SCALE });
                    scale = cgraph->nodes[i + ops.size() - 1];
                }

                weights      = cgraph->nodes[i + ops.size() - 1];
                out_nodes[1] = i + ops.size() - 1;

                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            } else if (!args.norm && !args.prob_bias) {
                //special case gpt-oss, no norm, no bias.
                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_RESHAPE,
                                        GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                weights                     = cgraph->nodes[i + 5];
                ids                         = cgraph->nodes[i + 1];
                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                int out_nodes[2] = { i + 1, i + 5 };
                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                        ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                        ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/true)) {
                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                    return ops.size() - 1;
                }
            }
        }
    }

    // Elementwise chain ("midi-kernel"), see ggml_cuda_fuse_elem_chain(). It runs before the
    // tuned fusions below (multi-ADD/MUL, unary+MUL, RELU+SQR) and covers a superset of their
    // patterns; a pure same-layout ADD or MUL run is the one case it hands back to them, since
    // their kernels are a little faster for it (numbers in ggml_cuda_fuse_elem_chain()).
    {
        const int n_fused = ggml_cuda_fuse_elem_chain(*cuda_ctx, cgraph, i);
        if (n_fused >= 0) {
            return n_fused;
        }
    }

    // Hadamard sign flip + reshape + FWHT-hint matmul: multiply the sign
    // vector during the transform's load instead of a separate full pass
    if (ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT }, { i + 2 })) {
        const ggml_tensor * mul     = cgraph->nodes[i];
        const ggml_tensor * reshape = cgraph->nodes[i + 1];
        ggml_tensor *       mm      = cgraph->nodes[i + 2];

        const ggml_tensor * x     = mul->src[0];
        const ggml_tensor * signs = mul->src[1];

        const bool pattern_ok = ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
            mm->src[1] == reshape && reshape->src[0] == mul &&
            signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
            signs->type == GGML_TYPE_F32 &&
            (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16) &&
            // ggml_mul keeps src0's type, so an F16 x gives an F16 mul
            mul->type == x->type &&
            ggml_is_contiguous(x) && ggml_is_contiguous(signs) &&
            signs->ne[0] == x->ne[0] && signs->ne[0] % mm->src[0]->ne[0] == 0;

        if (pattern_ok && ggml_cuda_op_fwht_signed(*cuda_ctx, x, signs, mm)) {
            return 2;
        }
    }

    //RoPE + view + set-rows
    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_tensor * rope     = cgraph->nodes[i];
        ggml_tensor * set_rows = cgraph->nodes[i + 2];

        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
        return 2;
    }

    // Snake activation: y = x + sin(a*x)^2 * inv_b
    // Naive 5-op decomposition emitted by frontends: mul -> sin -> sqr -> mul -> add
    if (ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD },
            { i + 4 })) {
        const ggml_tensor * mul0 = cgraph->nodes[i];
        const ggml_tensor * sqr  = cgraph->nodes[i + 2];
        const ggml_tensor * mul1 = cgraph->nodes[i + 3];
        ggml_tensor *       add  = cgraph->nodes[i + 4];

        // x carries the full activation shape, a is the broadcast operand
        const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
        const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

        // mul1 reads sqr and inv_b in either operand order
        const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

        // closure check: the trailing add must read the same x as the leading mul
        const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

        // Kernel iterates over total = T * C, so x and add must be 2D and
        // a / inv_b must collapse to [1, C, 1, 1]. Higher dims are not handled.
        const bool dim_ok   = (x->ne[2]   == 1 && x->ne[3]   == 1) &&
                              (add->ne[2] == 1 && add->ne[3] == 1) &&
                              (a->ne[2]   == 1 && a->ne[3]   == 1);
        const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];

        // x is in the supported whitelist and every chain intermediate shares
        // x's type. launch_snake reads a and inv_b as const float *, so they
        // stay F32.
        const ggml_tensor * sin1 = cgraph->nodes[i + 1];
        const bool types_ok = (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
                              (a->type    == GGML_TYPE_F32) && (inv_b->type == GGML_TYPE_F32) &&
                              (mul0->type == x->type) && (sin1->type  == x->type) &&
                              (sqr->type  == x->type) && (mul1->type  == x->type) &&
                              (add->type  == x->type);

        // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
        const bool contig_ok = ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
                               ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

        if (types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x) {
            ggml_cuda_op_snake_fused(*cuda_ctx, x, a, inv_b, add);
            return 4;
        }
    }

    // multi-(add or mul)
    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
        int     n_fuse = 0;
        ggml_op ops[8];
        std::fill(ops, ops + 8, node->op);

        for (; n_fuse <= 6; ++n_fuse) {
            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                break;
            }
            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                break;
            }
            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                break;
            }
        }

        n_fuse++;

        if (n_fuse > 1) {
            ggml_tensor fused_node;
            memcpy(&fused_node, node, sizeof(ggml_tensor));
            for (int j = 0; j < n_fuse - 1; ++j) {
                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
            }
            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
            if (node->op == GGML_OP_ADD) {
                cuda_ctx->fusion_stats.fused_add++;
                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
            } else {
                cuda_ctx->fusion_stats.fused_mul++;
                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
            }
            return n_fuse - 1;
        }
    }

    bool fused_mul_mat_vec = false;
    int  fused_node_count  = 0;

    auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) -> const ggml_tensor * {
        if (op_bias == GGML_OP_ADD) {
            if (bias_node->src[0] == mul_node) {
                return bias_node->src[1];
            }
            if (bias_node->src[1] == mul_node) {
                return bias_node->src[0];
            }
            return nullptr;
        }
        GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
        GGML_ASSERT(bias_node->src[0] == mul_node);
        return bias_node->src[1];
    };

    // gate + glu + up, with optional scale/bias on both lanes.
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (op == GGML_OP_MUL_MAT) {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 1;
                const int gate_bias_idx  = with_bias ? i + 2 : -1;
                const int up_idx         = with_bias ? i + 3 : i + 2;
                const int up_scale_idx   = up_idx + 1;
                const int up_bias_idx    = with_bias ? up_idx + 2 : -1;
                const int glu_idx        = with_bias ? up_idx + 3 : up_idx + 2;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[7];
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                    ops[3] = op;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                    ops[6] = GGML_OP_GLU;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = op;
                    ops[3] = GGML_OP_MUL;
                    ops[4] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 7 : 5;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_scale(gate_scale_n, gate_n);
                const ggml_tensor * up_scale   = ggml_cuda_get_mul_mat_scale(up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;
                if (with_bias && (!ggml_are_same_shape(gate_out_n->src[0], gate_out_n->src[1]) ||
                        !ggml_are_same_shape(up_out_n->src[0], up_out_n->src[1]))) {
                    continue;
                }

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                // [v1.0 FP8] upstream's MMVF epilogue fusion here, FP8 weights only (ours did not fuse other types at this site)
                if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    cuda_ctx->fusion_stats.mul_mat_glu++;
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        } else {
            for (const bool with_bias : { false, true }) {
                const int gate_idx       = i;
                const int gate_scale_idx = i + 4;
                const int gate_bias_idx  = with_bias ? i + 5 : -1;
                const int up_idx         = with_bias ? i + 6 : i + 5;
                const int up_scale_idx   = up_idx + 4;
                const int up_bias_idx    = with_bias ? up_idx + 5 : -1;
                const int glu_idx        = with_bias ? up_idx + 6 : up_idx + 5;

                const int out_nodes[] = { glu_idx };
                ggml_op ops[13];
                if (with_bias) {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = bias_op;
                    ops[6]  = op;
                    ops[7]  = GGML_OP_RESHAPE;
                    ops[8]  = GGML_OP_REPEAT;
                    ops[9]  = GGML_OP_GET_ROWS;
                    ops[10] = GGML_OP_MUL;
                    ops[11] = bias_op;
                    ops[12] = GGML_OP_GLU;
                } else {
                    ops[0]  = op;
                    ops[1]  = GGML_OP_RESHAPE;
                    ops[2]  = GGML_OP_REPEAT;
                    ops[3]  = GGML_OP_GET_ROWS;
                    ops[4]  = GGML_OP_MUL;
                    ops[5]  = op;
                    ops[6]  = GGML_OP_RESHAPE;
                    ops[7]  = GGML_OP_REPEAT;
                    ops[8]  = GGML_OP_GET_ROWS;
                    ops[9]  = GGML_OP_MUL;
                    ops[10] = GGML_OP_GLU;
                }
                const int n_ops = with_bias ? 13 : 11;

                if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                    continue;
                }

                ggml_tensor * gate_n       = cgraph->nodes[gate_idx];
                ggml_tensor * gate_scale_n = cgraph->nodes[gate_scale_idx];
                ggml_tensor * gate_out_n   = with_bias ? cgraph->nodes[gate_bias_idx] : gate_scale_n;
                ggml_tensor * up_n         = cgraph->nodes[up_idx];
                ggml_tensor * up_scale_n   = cgraph->nodes[up_scale_idx];
                ggml_tensor * up_out_n     = with_bias ? cgraph->nodes[up_bias_idx] : up_scale_n;
                const ggml_tensor * glu = cgraph->nodes[glu_idx];

                if (!ggml_cuda_should_fuse_mul_mat(up_n, gate_n, glu,
                        with_bias ? up_out_n : nullptr, with_bias ? gate_out_n : nullptr, up_scale_n, gate_scale_n)) {
                    continue;
                }

                const ggml_tensor * gate_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[gate_idx + 1], cgraph->nodes[gate_idx + 2],
                        cgraph->nodes[gate_idx + 3], gate_scale_n, gate_n);
                const ggml_tensor * up_scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[up_idx + 1], cgraph->nodes[up_idx + 2],
                        cgraph->nodes[up_idx + 3], up_scale_n, up_n);
                if (!gate_scale || !up_scale) {
                    continue;
                }

                const ggml_tensor * up_bias   = with_bias ? get_bias_tensor(up_out_n, up_scale_n, bias_op) : nullptr;
                const ggml_tensor * gate_bias = with_bias ? get_bias_tensor(gate_out_n, gate_scale_n, bias_op) : nullptr;

                const ggml_tensor * src0 = up_n->src[0];
                const ggml_tensor * src1 = up_n->src[1];
                const ggml_tensor * ids  = up_n->src[2];

                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate       = gate_n->src[0];
                fusion_data.x_bias     = up_bias;
                fusion_data.gate_bias  = gate_bias;
                fusion_data.x_scale    = up_scale;
                fusion_data.gate_scale = gate_scale;
                fusion_data.glu_op     = ggml_get_glu_op(glu);
                fusion_data.glu_limit  = ggml_get_op_params_f32(glu, 3);

                // [v1.0 FP8] upstream's MMVF epilogue fusion here, FP8 weights only (ours did not fuse other types at this site)
                if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                    ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                    cuda_ctx->fusion_stats.mul_mat_glu++;
                    ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }

                if (!with_bias && ggml_cuda_should_fuse_mul_mat_q(up_n, gate_n, glu, up_scale_n, gate_scale_n)) {
                    fusion_data.prec_src1 = ggml_prec_get_src(up_n, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, cgraph->nodes[glu_idx], &fusion_data);
                    fused_mul_mat_vec = true;
                    fused_node_count  = n_ops;
                    break;
                }
            }

            if (fused_mul_mat_vec) {
                break;
            }
        }

        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu         = cgraph->nodes[i + 4];
            ggml_tensor * gate_bias_n = glu->src[0];
            ggml_tensor * up_bias_n   = glu->src[1];

            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
            ggml_tensor * gate_n = nullptr;
            ggml_tensor * up_n   = nullptr;

            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                gate_n = cgraph->nodes[i];
                up_n   = cgraph->nodes[i + 2];
            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                gate_n = cgraph->nodes[i + 2];
                up_n   = cgraph->nodes[i];
            } else {
                continue;
            }

            const ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
            const ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

            if (!up_bias_tensor || !gate_bias_tensor) {
                continue;
            }

            // we don't support repeating adds
            if (bias_op == GGML_OP_ADD && (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                           !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                continue;
            }

            const ggml_tensor * src0 = up_n->src[0];
            const ggml_tensor * src1 = up_n->src[1];
            const ggml_tensor * ids  = up_n->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n, gate_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate_n->src[0];
                fusion_data.x_bias    = up_bias_tensor;
                fusion_data.gate_bias = gate_bias_tensor;
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 5;
                break;
            }
        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
            ggml_tensor * glu  = cgraph->nodes[i + 2];
            ggml_tensor * gate = glu->src[0];
            ggml_tensor * up   = glu->src[1];

            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) ||
                      (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

            if (!ok) {
                continue;
            }

            const ggml_tensor * src0 = up->src[0];
            const ggml_tensor * src1 = up->src[1];
            const ggml_tensor * ids  = up->src[2];

            if (ggml_cuda_should_fuse_mul_mat_vec_f(up, gate)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(up, true)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);

                cuda_ctx->fusion_stats.mul_mat_glu++;
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }

            if (ggml_cuda_should_fuse_mul_mat_q(up, gate, glu)) {
                ggml_cuda_mm_fusion_args_host fusion_data{};
                fusion_data.gate      = gate->src[0];
                fusion_data.glu_op    = ggml_get_glu_op(glu);
                fusion_data.glu_limit = ggml_get_op_params_f32(glu, 3);
                fusion_data.prec_src1 = ggml_prec_get_src(up, 1);

                ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = 3;
                break;
            }
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    fused_mul_mat_vec = false;
    fused_node_count  = 0;

    // mul_mat + scale + optional bias
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        // try the bias form first: the scale-only op list is a prefix of it, so checking that one
        // first always matched and left the bias ADD to run as its own kernel
        for (const bool with_bias : { true, false }) {
            const int n_ops = op == GGML_OP_MUL_MAT ? (with_bias ? 3 : 2) : (with_bias ? 6 : 5);
            const int out_nodes[] = { i + n_ops - 1 };
            ggml_op ops[6];
            if (op == GGML_OP_MUL_MAT) {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                    ops[2] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_MUL;
                }
            } else {
                if (with_bias) {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                    ops[5] = bias_op;
                } else {
                    ops[0] = op;
                    ops[1] = GGML_OP_RESHAPE;
                    ops[2] = GGML_OP_REPEAT;
                    ops[3] = GGML_OP_GET_ROWS;
                    ops[4] = GGML_OP_MUL;
                }
            }

            if (!ggml_can_fuse_subgraph(cgraph, i, n_ops, ops, out_nodes, 1) ||
                    !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_ops, out_nodes, 1)) {
                continue;
            }

            ggml_tensor * mm_node    = cgraph->nodes[i];
            ggml_tensor * scale_node = op == GGML_OP_MUL_MAT ? cgraph->nodes[i + 1] : cgraph->nodes[i + 4];
            ggml_tensor * out_node   = with_bias ? cgraph->nodes[i + n_ops - 1] : scale_node;

            const ggml_tensor * scale = nullptr;
            if (op == GGML_OP_MUL_MAT) {
                scale = ggml_cuda_get_mul_mat_scale(scale_node, mm_node);
            } else {
                scale = ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], scale_node, mm_node);
            }
            if (!scale) {
                continue;
            }

            const ggml_tensor * bias = with_bias ? get_bias_tensor(out_node, scale_node, bias_op) : nullptr;
            if (with_bias && !bias) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD && !ggml_are_same_shape(out_node->src[0], out_node->src[1])) {
                continue;
            }
            if (with_bias && bias_op == GGML_OP_ADD_ID && out_node->src[2] != mm_node->src[2]) {
                continue;
            }

            const ggml_tensor * src0 = mm_node->src[0];
            const ggml_tensor * src1 = mm_node->src[1];
            const ggml_tensor * ids  = mm_node->src[2];

            ggml_cuda_mm_fusion_args_host fusion_data{};
            fusion_data.x_bias  = bias;
            fusion_data.x_scale = scale;

            // [v1.0 FP8] upstream's MMVF epilogue fusion here, FP8 weights only (ours did not fuse other types at this site)
            if (src0->type == GGML_TYPE_F8_E4M3 && ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }

            if (op == GGML_OP_MUL_MAT && !with_bias && src0->type == GGML_TYPE_F8_E4M3 &&
                    ggml_get_op_params_i32(mm_node, 3) != GGML_PREC_F32 &&
                    ggml_cuda_mul_mat_fp8(*cuda_ctx, src0, src1, scale_node, scale)) {
                return 1;
            }

            if (!with_bias && src0->type == GGML_TYPE_NVFP4 && src1->type == GGML_TYPE_F32 && mm_node->type == GGML_TYPE_F32) {
                const int cc = ggml_cuda_info().devices[cuda_ctx->device].cc;
                const bool is_id = op == GGML_OP_MUL_MAT_ID;
                const int64_t ncols = is_id ? src1->ne[2] : src1->ne[1];
                const bool use_mmvq = is_id ? ncols <= get_mmvq_mmid_max_batch(src0->type, cc) :
                                            ggml_cuda_should_use_mmvq(src0->type, cc, ncols);
                const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                               ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                               src0->view_src;
                if (!use_mmvq && !bad_padding_clear &&
                        ggml_cuda_should_use_mmq(src0->type, cc, ncols, /*n_experts =*/ is_id ? src0->ne[2] : 0)) {
                    // NVFP4PF: int8 tensor-core MoE prefill with the per-expert scale in its epilogue (opt-in, >= 512 tokens; quantizes
                    // src1 to int8 whatever prec_src1 asks, so only with the switch set)
                    if (is_id && ggml_cuda_nvfp4pf_try(*cuda_ctx, src0, src1, ids, out_node, scale)) {
                        return n_ops - 1;
                    }
                    fusion_data.prec_src1 = ggml_prec_get_src(mm_node, 1);
                    ggml_cuda_mul_mat_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                    return n_ops - 1;
                }
            }

            if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                // this site also fuses a scale with no bias; only count an actual ADD epilogue
                if (bias != nullptr) {
                    cuda_ctx->fusion_stats.mul_mat_bias++;
                }
                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, out_node, &fusion_data);
                fused_mul_mat_vec = true;
                fused_node_count  = n_ops;
                break;
            }
        }
        if (fused_mul_mat_vec) {
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // mul_mat + add
    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
            continue;
        }

        ggml_tensor * mm_node   = cgraph->nodes[i];
        ggml_tensor * bias_node = cgraph->nodes[i + 1];

        ggml_tensor * bias_tensor = nullptr;
        if (bias_op == GGML_OP_ADD) {
            if (bias_node->src[0] == mm_node) {
                bias_tensor = bias_node->src[1];
            } else if (bias_node->src[1] == mm_node) {
                bias_tensor = bias_node->src[0];
            } else {
                continue;
            }
        } else {
            if (bias_node->src[0] != mm_node) {
                continue;
            }
            bias_tensor = bias_node->src[1];
        }

        const ggml_tensor * src0 = mm_node->src[0];
        const ggml_tensor * src1 = mm_node->src[1];
        const ggml_tensor * ids  = mm_node->src[2];

        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
            continue;
        }

        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
            continue;
        }

        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.x_bias = bias_tensor;

        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
            cuda_ctx->fusion_stats.mul_mat_bias++;
            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }

        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
            cuda_ctx->fusion_stats.mul_mat_bias++;
            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
            fused_mul_mat_vec = true;
            fused_node_count  = 2;
            break;
        }
    }

    if (fused_mul_mat_vec) {
        return fused_node_count - 1;
    }

    // Two RMS_NORM+MUL pairs joined by a dim-0 CONCAT over one row (the MTP block input
    // e_norm ++ h_norm): each fused norm writes its half of the concat output directly and the
    // concat copy is not run. Same kernels and inputs as the unfused path, so the bytes match.
    {
        const int n_pair_concat = ggml_cuda_fuse_norm_pair_concat(*cuda_ctx, cgraph, i);
        if (n_pair_concat >= 0) {
            return n_pair_concat;
        }
    }

    {
        const int n_norm_cast = ggml_cuda_fuse_norm_mul_cast(*cuda_ctx, cgraph, i);
        if (n_norm_cast >= 0) {
            return n_norm_cast;
        }
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 4]);
        return 4;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE }, {})) {
        ggml_cuda_op_rms_norm_mul_rope_fused(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2], nullptr);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
        const int n_prefill = ggml_cuda_try_fuse_prefill_norm(cuda_ctx, cgraph, i);
        if (n_prefill > 0) {
            return n_prefill;
        }
        if (!ggml_cuda_try_rms_norm_mmq(*cuda_ctx, cgraph, i) &&
                !ggml_cuda_try_rms_norm_ai4(*cuda_ctx, cgraph, i)) {   // [OPT9] false at once while off
            ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        }
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
        ggml_cuda_op_rms_norm_scale_fused(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
        return 2;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
        ggml_cuda_op_ssm_conv(*cuda_ctx, node, /*bias_add_node=*/ nullptr, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_SQR }, { GGML_UNARY_OP_RELU })) {
        ggml_cuda_op_relu_sqr(*cuda_ctx, node, cgraph->nodes[i + 1]);
        return 1;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST }, { GGML_UNARY_OP_SIGMOID })) {
        ggml_cuda_op_dsv4_hc_post(*cuda_ctx, cgraph->nodes[i + 3], node, cgraph->nodes[i + 2]);
        return 3;
    }

    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i + 2], node);
        return 2;
    }

    return 0;
}

// [VSHX] GGML_CUDA_SHEXP_SIDE (default on; =0 opts out): the shared expert of a MoE layer runs on a second stream while the
// router, the routed experts and the hit-first miss copies run on the main one.
//  - graph_optimize moves the shared expert's own nodes (the nodes only the "ffn_shexp-<il>" tensor depends on) up
//    to just after their input, and keeps them allocated until their first outside reader, so nothing the main
//    stream allocates while they run can be placed over them.
//  - graph_compute forks the second stream at the first moved node and joins it right after the layer's
//    "ffn_moe_out-<il>" (or at the first outside reader). Only for small batches (<= 16 rows, or up to
//    GGML_CUDA_SHEXP_SIDE_ROWS when that is set: BC-252); larger ones run the moved nodes in order on the main stream.
//    Above 16 rows stream-0-only fusions decline on the side stream, so that range is not claimed bit-identical.
// Same kernels on the same inputs in the same order within each stream: the output is bit-identical.
static bool ggml_cuda_shexp_side_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_SHEXP_SIDE"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// [BC-252] GGML_CUDA_SHEXP_SIDE_ROWS=<n> (unset = 16, the base bound): largest batch whose shared-expert chain runs on
// the side stream. A prompt value (e.g. 8192) overlaps the shared expert with the routed experts and their host-RAM
// uploads on prompt ubatches. On the side stream the stream-0-only paths (prefill glue, act caches) decline for the
// chain, so flag-on is checked by identity / KLD, not assumed bit-equal.
static int64_t ggml_cuda_shexp_side_max_rows() {
    static const int64_t rows = [] {
        const char * e = getenv("GGML_CUDA_SHEXP_SIDE_ROWS");
        const long long v = e ? atoll(e) : 0;
        if (v > 16) {
            GGML_LOG_INFO("%s: [BC-252] ENGAGED shared expert on the side stream up to %lld rows\n", __func__, v);
            return (int64_t) v;
        }
        return (int64_t) 16;
    }();
    return rows;
}

struct ggml_cuda_shexp_chain {
    std::vector<int> nodes;       // graph indices, ascending; the last one is the ffn_shexp tensor
    int insert_at = -1;           // first index after every node the chain reads from outside
    int first_use = -1;           // first node outside the chain that reads the chain's output
    std::vector<const ggml_tensor *> ext;  // the graph nodes the chain reads from outside
};

static void ggml_cuda_shexp_uses(const ggml_cgraph * g, std::unordered_map<const ggml_tensor *, int> & idx,
                                 std::unordered_map<const ggml_tensor *, int> & n_use) {
    idx.clear();
    n_use.clear();
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * t = g->nodes[i];
        idx[t] = i;
        if (t->op == GGML_OP_NONE) {
            continue;  // the scheduler's allocation-dependency nodes (and graph_optimize's own) read nothing
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) {
                n_use[t->src[s]]++;
            }
        }
    }
}

// An input of a side-stream chain that is not a node of this graph and not a weight. With a model split over several
// backends the scheduler gives each split its own copy of a graph input (e.g. the positions); that copy lives in the
// compute buffer, so it must stay allocated until the join like the node inputs, or main-stream nodes can take its
// memory while the side stream still reads it (seen as run-to-run token differences at temperature 0 with a layer
// split and replayed CUDA graphs). Weights are never freed. GGML_CUDA_SIDE_INPUT_KEEP=0 restores the old rule.
static bool ggml_cuda_side_input_needs_keep(const ggml_tensor * x) {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_SIDE_INPUT_KEEP"); return e == nullptr || atoi(e) != 0; }();
    return on && x->op == GGML_OP_NONE &&
        (x->buffer == nullptr || ggml_backend_buffer_get_usage(x->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
}

// the chain of node d (the ffn_shexp tensor): d and every earlier node whose readers are all in the chain
static bool ggml_cuda_shexp_chain_find(const ggml_cgraph * g, int d, const std::unordered_map<const ggml_tensor *, int> & idx,
                                       const std::unordered_map<const ggml_tensor *, int> & n_use, ggml_cuda_shexp_chain & c) {
    c = ggml_cuda_shexp_chain();
    const ggml_tensor * D = g->nodes[d];
    if ((D->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cuda_is_view_or_noop(D) || D->view_src != nullptr) {
        return false;
    }
    std::unordered_map<const ggml_tensor *, int> inner;  // reads from inside the chain
    std::unordered_set<const ggml_tensor *> in_chain;
    const auto take = [&](const ggml_tensor * t) {
        in_chain.insert(t);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) {
                inner[t->src[s]]++;
            }
        }
    };
    std::vector<int> rev = { d };
    take(D);
    for (int k = d - 1; k >= 0 && k >= d - 64; --k) {
        const ggml_tensor * t = g->nodes[k];
        const auto it = inner.find(t);
        if (it == inner.end()) {
            continue;
        }
        const auto u = n_use.find(t);
        if (u == n_use.end() || u->second != it->second || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;  // read outside the chain too: an input of the chain, not part of it
        }
        if (t->view_src != nullptr && !ggml_cuda_is_view_or_noop(t)) {
            return false;  // writes in place into another tensor
        }
        rev.push_back(k);
        take(t);
    }
    c.nodes.assign(rev.rbegin(), rev.rend());
    bool has_mm = false;
    for (const int k : c.nodes) {
        const ggml_tensor * t = g->nodes[k];
        has_mm = has_mm || t->op == GGML_OP_MUL_MAT;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src == nullptr || in_chain.count(src)) {
                continue;
            }
            for (const ggml_tensor * x : { src, (const ggml_tensor *) src->view_src }) {
                if (x == nullptr) {
                    continue;
                }
                const auto xi = idx.find(x);
                if (xi != idx.end()) {
                    c.insert_at = std::max(c.insert_at, xi->second + 1);
                    if (std::find(c.ext.begin(), c.ext.end(), x) == c.ext.end()) {
                        c.ext.push_back(x);
                    }
                } else if (ggml_cuda_side_input_needs_keep(x) && std::find(c.ext.begin(), c.ext.end(), x) == c.ext.end()) {
                    c.ext.push_back(x);
                }
            }
        }
    }
    if (!has_mm || c.insert_at < 0) {
        return false;
    }
    for (int k = d + 1; k < g->n_nodes && c.first_use < 0; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_NONE) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s] == D || (t->src[s] && t->src[s]->view_src == D)) {
                c.first_use = k;
                break;
            }
        }
    }
    if (c.first_use < 0) {
        return false;
    }
    // a node the chain now runs ahead of must not write in place into what the chain reads
    for (int k = c.insert_at; k < d; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (in_chain.count(t) || ggml_cuda_is_view_or_noop(t) || t->view_src == nullptr) {
            continue;
        }
        if (std::find(c.ext.begin(), c.ext.end(), t->view_src) != c.ext.end()) {
            return false;
        }
    }
    return true;
}

// [QKVSIDE] GGML_CUDA_QKV_SIDE (default on; =0 opts out): in a sparse-attention layer the Q/K/V projections (with their norms,
// rotary embeddings and the output gate) depend only on the layer's block input, not on the indexer's selection, so
// they run on the second stream while the indexer scores, selects and compacts on the main one. Same kernels on the
// same inputs in the same order within each stream: bit-identical. Decode-sized batches only (<= 16 rows).
static bool ggml_cuda_qkv_side_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_QKV_SIDE"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// the group of one layer: every node that only the layer's rotary Q, rotary K, V and gate tensors depend on
static bool ggml_cuda_side_group_find(const ggml_cgraph * g, const std::vector<int> & seeds,
                                      const std::unordered_map<const ggml_tensor *, int> & idx,
                                      const std::unordered_map<const ggml_tensor *, int> & n_use, ggml_cuda_shexp_chain & c) {
    c = ggml_cuda_shexp_chain();
    std::unordered_map<const ggml_tensor *, int> inner;
    std::unordered_set<const ggml_tensor *> in_chain;
    const auto take = [&](const ggml_tensor * t) {
        in_chain.insert(t);
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (t->src[s]) {
                inner[t->src[s]]++;
            }
        }
    };
    int top = 0;
    std::vector<int> rev;
    for (const int d : seeds) {
        if (g->nodes[d]->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        rev.push_back(d);
        take(g->nodes[d]);
        top = std::max(top, d);
    }
    for (int k = top - 1; k >= 0 && k >= top - 192; --k) {
        const ggml_tensor * t = g->nodes[k];
        if (in_chain.count(t)) {
            continue;
        }
        const auto it = inner.find(t);
        if (it == inner.end()) {
            continue;
        }
        const auto u = n_use.find(t);
        if (u == n_use.end() || u->second != it->second || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;  // read outside the group too: an input of the group, not part of it
        }
        if (t->view_src != nullptr && !ggml_cuda_is_view_or_noop(t)) {
            return false;  // writes in place into another tensor
        }
        rev.push_back(k);
        take(t);
    }
    std::sort(rev.begin(), rev.end());
    c.nodes = rev;
    bool has_mm = false;
    for (const int k : c.nodes) {
        const ggml_tensor * t = g->nodes[k];
        has_mm = has_mm || t->op == GGML_OP_MUL_MAT;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = t->src[s];
            if (src == nullptr || in_chain.count(src)) {
                continue;
            }
            for (const ggml_tensor * x : { src, (const ggml_tensor *) src->view_src }) {
                if (x == nullptr) {
                    continue;
                }
                const auto xi = idx.find(x);
                if (xi != idx.end()) {
                    c.insert_at = std::max(c.insert_at, xi->second + 1);
                    if (std::find(c.ext.begin(), c.ext.end(), x) == c.ext.end()) {
                        c.ext.push_back(x);
                    }
                } else if (ggml_cuda_side_input_needs_keep(x) && std::find(c.ext.begin(), c.ext.end(), x) == c.ext.end()) {
                    c.ext.push_back(x);
                }
            }
        }
    }
    if (!has_mm || c.insert_at < 0) {
        return false;
    }
    for (int k = c.nodes.front() + 1; k < g->n_nodes && c.first_use < 0; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (t->op == GGML_OP_NONE || in_chain.count(t)) {
            continue;
        }
        for (int s = 0; s < GGML_MAX_SRC && c.first_use < 0; ++s) {
            for (const int d : seeds) {
                if (t->src[s] == g->nodes[d] || (t->src[s] && t->src[s]->view_src == g->nodes[d])) {
                    c.first_use = k;
                    break;
                }
            }
        }
    }
    if (c.first_use < 0) {
        return false;
    }
    for (int k = c.insert_at; k < top; ++k) {
        const ggml_tensor * t = g->nodes[k];
        if (in_chain.count(t) || ggml_cuda_is_view_or_noop(t) || t->view_src == nullptr) {
            continue;
        }
        if (std::find(c.ext.begin(), c.ext.end(), t->view_src) != c.ext.end()) {
            return false;
        }
    }
    return true;
}

// the Q/K/V group of every sparse-attention layer (a layer with an "indexer_score-<il>" node); small batches only
static void ggml_cuda_qkv_side_groups(const ggml_cgraph * g, const std::unordered_map<const ggml_tensor *, int> & idx,
                                      const std::unordered_map<const ggml_tensor *, int> & n_use,
                                      std::vector<ggml_cuda_shexp_chain> & groups) {
    groups.clear();
    static const char * const want[4] = { "Qcur-", "Kcur-", "Vcur-", "gate_reshaped-" };
    std::unordered_map<std::string, int> last;  // name -> last graph index
    std::vector<std::string> layers;
    for (int i = 0; i < g->n_nodes; ++i) {
        const char * nm = g->nodes[i]->name;
        if (strncmp(nm, "indexer_score-", 14) == 0) {
            layers.push_back(nm + 14);
        }
        for (const char * w : want) {
            if (strncmp(nm, w, strlen(w)) == 0 && g->nodes[i]->op != GGML_OP_NONE) {
                last[nm] = i;
            }
        }
    }
    for (const std::string & il : layers) {
        std::vector<int> seeds;
        for (const char * w : want) {
            const auto it = last.find(std::string(w) + il);
            if (it != last.end()) {
                seeds.push_back(it->second);
            }
        }
        const auto gate = last.find("gate_reshaped-" + il);
        ggml_cuda_shexp_chain c;
        if (seeds.size() != 4 || gate == last.end() || g->nodes[gate->second]->ne[1] > 16 ||
                !ggml_cuda_side_group_find(g, seeds, idx, n_use, c)) {
            continue;
        }
        groups.push_back(c);
    }
}

// graph_optimize: move every Q/K/V group up to its insert point and extend its lifetime (see [QKVSIDE] above)
static void ggml_cuda_qkv_side_optimize(ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    std::unordered_map<const ggml_tensor *, int> idx, n_use;
    ggml_cuda_shexp_uses(g, idx, n_use);
    std::vector<ggml_cuda_shexp_chain> groups;
    ggml_cuda_qkv_side_groups(g, idx, n_use, groups);
    for (const ggml_cuda_shexp_chain & c : groups) {
        // groups are in separate layers and never overlap, so indices of the later ones are untouched by a move
        ggml_tensor * until = g->nodes[c.first_use];
        std::vector<ggml_tensor *> members;
        for (const int j : c.nodes) {
            members.push_back(g->nodes[j]);
        }
        const int last = c.nodes.back();
        if (c.insert_at < c.nodes.front()) {
            std::vector<ggml_tensor *> chain, rest;
            size_t ci = 0;
            for (int k = c.insert_at; k <= last; ++k) {
                if (ci < c.nodes.size() && c.nodes[ci] == k) {
                    chain.push_back(g->nodes[k]);
                    ++ci;
                } else {
                    rest.push_back(g->nodes[k]);
                }
            }
            int k = c.insert_at;
            for (ggml_tensor * t : chain) { g->nodes[k++] = t; }
            for (ggml_tensor * t : rest)  { g->nodes[k++] = t; }
        }
        for (ggml_tensor * t : members) {
            params->add_alloc_dep(params->user_data, t, until);
        }
        for (const ggml_tensor * x : c.ext) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), until);
        }
    }
}

// [GDNSIDE] GGML_CUDA_GDN_SIDE=1 (default off): in a gated delta net layer the gate/beta controls (the beta and alpha
// projections, the beta sigmoid and the alpha bias + softplus + scale) depend only on the layer's normed input, so they
// run on the second stream while the main one runs the QKV / output-gate projections, the causal conv and the q/k norms;
// the main stream joins before the first reader of beta or gate (the gated_delta_net launch). Same kernels on the same
// inputs in the same order within each stream: bit-identical. Fork and join are events, so a captured CUDA graph keeps
// them as graph edges. Small batches only (decode and verify, <= GGML_CUDA_GDN_SIDE_MAX_ROWS token rows).
// Not combined with GGML_CUDA_GRAPH_OPT=1 (like the shared-expert and Q/K/V side runs).
static bool ggml_cuda_gdn_side_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_GDN_SIDE"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

static constexpr int64_t GGML_CUDA_GDN_SIDE_MAX_ROWS = 64;

// a seed's outermost single view: while the node's only reader is a view / reshape / permute, take the reader, so the
// group's first outside reader is the real consumer and not the reshape the graph builds right after the seed
static int ggml_cuda_gdn_side_seed(const ggml_cgraph * g, int s, const std::unordered_map<const ggml_tensor *, int> & n_use) {
    for (int hop = 0; hop < 4; ++hop) {
        const ggml_tensor * t = g->nodes[s];
        const auto u = n_use.find(t);
        if (u == n_use.end() || u->second != 1) {
            break;
        }
        int r = -1;
        for (int k = s + 1; k < g->n_nodes && k <= s + 256 && r < 0; ++k) {
            const ggml_tensor * c = g->nodes[k];
            if (c->op == GGML_OP_NONE) {
                continue;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (c->src[j] == t) {
                    r = k;
                    break;
                }
            }
        }
        if (r < 0) {
            break;
        }
        const ggml_tensor * c = g->nodes[r];
        if (!(c->op == GGML_OP_RESHAPE || c->op == GGML_OP_VIEW || c->op == GGML_OP_PERMUTE) || c->src[0] != t) {
            break;
        }
        s = r;
    }
    return s;
}

// the control group of every gated delta net layer (a layer with "beta_sigmoid-<il>" and "gate-<il>" nodes)
static void ggml_cuda_gdn_side_groups(const ggml_cgraph * g, const std::unordered_map<const ggml_tensor *, int> & idx,
                                      const std::unordered_map<const ggml_tensor *, int> & n_use,
                                      std::vector<ggml_cuda_shexp_chain> & groups) {
    groups.clear();
    std::unordered_map<std::string, int> beta, gate;  // layer suffix -> last graph index
    for (int i = 0; i < g->n_nodes; ++i) {
        const ggml_tensor * t = g->nodes[i];
        if (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_SIGMOID && strncmp(t->name, "beta_sigmoid-", 13) == 0) {
            beta[t->name + 13] = i;
        } else if (t->op == GGML_OP_MUL && strncmp(t->name, "gate-", 5) == 0) {
            gate[t->name + 5] = i;
        }
    }
    for (const auto & b : beta) {
        const auto gt = gate.find(b.first);
        if (gt == gate.end()) {
            continue;
        }
        const ggml_tensor * G = g->nodes[gt->second];
        if (G->ne[0] <= 0 || ggml_nelements(G)/G->ne[0] > GGML_CUDA_GDN_SIDE_MAX_ROWS) {
            continue;  // [n_v_heads, tokens, seqs]: prompt batches stay on the main stream
        }
        std::vector<int> seeds = { ggml_cuda_gdn_side_seed(g, b.second, n_use), ggml_cuda_gdn_side_seed(g, gt->second, n_use) };
        ggml_cuda_shexp_chain c;
        if (!ggml_cuda_side_group_find(g, seeds, idx, n_use, c)) {
            continue;
        }
        groups.push_back(c);
    }
    std::sort(groups.begin(), groups.end(), [](const ggml_cuda_shexp_chain & a, const ggml_cuda_shexp_chain & b) {
        return a.nodes.front() < b.nodes.front();
    });
}

// graph_optimize: move every GDN control group up to its insert point and keep it (and its outside inputs) allocated until
// the first outside reader (the same move as [QKVSIDE]; the groups are per layer and never overlap)
static void ggml_cuda_gdn_side_optimize(ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    std::unordered_map<const ggml_tensor *, int> idx, n_use;
    ggml_cuda_shexp_uses(g, idx, n_use);
    std::vector<ggml_cuda_shexp_chain> groups;
    ggml_cuda_gdn_side_groups(g, idx, n_use, groups);
    for (const ggml_cuda_shexp_chain & c : groups) {
        ggml_tensor * until = g->nodes[c.first_use];
        std::vector<ggml_tensor *> members;
        for (const int j : c.nodes) {
            members.push_back(g->nodes[j]);
        }
        const int last = c.nodes.back();
        if (c.insert_at < c.nodes.front()) {
            std::vector<ggml_tensor *> chain, rest;
            size_t ci = 0;
            for (int k = c.insert_at; k <= last; ++k) {
                if (ci < c.nodes.size() && c.nodes[ci] == k) {
                    chain.push_back(g->nodes[k]);
                    ++ci;
                } else {
                    rest.push_back(g->nodes[k]);
                }
            }
            int k = c.insert_at;
            for (ggml_tensor * t : chain) { g->nodes[k++] = t; }
            for (ggml_tensor * t : rest)  { g->nodes[k++] = t; }
        }
        for (ggml_tensor * t : members) {
            params->add_alloc_dep(params->user_data, t, until);
        }
        for (const ggml_tensor * x : c.ext) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), until);
        }
    }
}

// graph_optimize: the no-record bit on every gated_delta_net that emits ingredients (emit_mode 1/2) for a small batch
// (decode and verify, the [GDNSIDE] row cap); graph_compute then runs its record on the side stream
// (ggml_cuda_op_gated_delta_net_rec_side). Prompt batches and emit_mode 0 calls keep the in-kernel record.
// The engagement line (once, from the second marked graph on) reports how the records of the graphs computed since the
// previous pass ran: on the side stream or serial.
static void ggml_cuda_gdn_rec_side_mark(ggml_cgraph * g) {
    ggml_cuda_gdn_rec_side_state & st = ggml_cuda_gdn_rec_side_st();
    std::lock_guard<std::mutex> lock(st.mtx);
    size_t n_mark = 0, n_gdn = 0;
    for (int i = 0; i < g->n_nodes; ++i) {
        ggml_tensor * t = g->nodes[i];
        if (t->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        ++n_gdn;
        const ggml_tensor * v = t->src[2];
        if (t->type != GGML_TYPE_F32 || ggml_get_op_params_i32(t, 1) == 0 || v == nullptr ||
                v->ne[2] * v->ne[3] > GGML_CUDA_GDN_SIDE_MAX_ROWS) {
            continue;
        }
        ggml_gated_delta_net_set_no_record(t, true);
        st.marked.insert(t);
        ++n_mark;
    }
    const uint64_t n_side = st.n_side.exchange(0), n_serial = st.n_serial.exchange(0);
    static std::atomic<bool> logged{false};
    if (n_mark > 0 && n_side + n_serial > 0 && !logged.exchange(true)) {
        GGML_LOG_WARN("%s: GGML_CUDA_GDN_REC_SIDE=1: GDN ingredient record split off: %llu side, %llu serial since the "
                      "previous marked graph (%zu of %zu gated_delta_net calls marked in this graph)\n", __func__,
                      (unsigned long long) n_side, (unsigned long long) n_serial, n_mark, n_gdn);
    }
}

static bool ggml_cuda_shexp_is_down(const ggml_tensor * t) {
    return t->op != GGML_OP_NONE && strncmp(t->name, "ffn_shexp-", 10) == 0;
}

// graph_optimize: move every shared-expert chain up to its insert point and extend its lifetime (see [VSHX] above)
static void ggml_cuda_shexp_side_optimize(ggml_cgraph * g, ggml_backend_graph_optimize_params * params) {
    std::unordered_map<const ggml_tensor *, int> idx, n_use;
    ggml_cuda_shexp_uses(g, idx, n_use);
    for (int d = 0; d < g->n_nodes; ++d) {
        if (!ggml_cuda_shexp_is_down(g->nodes[d])) {
            continue;
        }
        ggml_cuda_shexp_chain c;
        if (!ggml_cuda_shexp_chain_find(g, d, idx, n_use, c)) {
            continue;
        }
        ggml_tensor * until = g->nodes[c.first_use];
        std::vector<ggml_tensor *> members;
        for (const int j : c.nodes) {
            members.push_back(g->nodes[j]);
        }
        if (c.insert_at < c.nodes.front()) {
            // stable move: [insert_at, d] becomes chain nodes then the others, each in their old order
            std::vector<ggml_tensor *> chain, rest;
            size_t ci = 0;
            for (int k = c.insert_at; k <= d; ++k) {
                if (ci < c.nodes.size() && c.nodes[ci] == k) {
                    chain.push_back(g->nodes[k]);
                    ++ci;
                } else {
                    rest.push_back(g->nodes[k]);
                }
            }
            int k = c.insert_at;
            for (ggml_tensor * t : chain) { g->nodes[k++] = t; }
            for (ggml_tensor * t : rest)  { g->nodes[k++] = t; }
            for (int j = c.insert_at; j <= d; ++j) {
                idx[g->nodes[j]] = j;
            }
        }
        // keep the chain's nodes and inputs allocated until the first outside reader
        for (ggml_tensor * t : members) {
            params->add_alloc_dep(params->user_data, t, until);
        }
        for (const ggml_tensor * x : c.ext) {
            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x), until);
        }
    }
}

struct ggml_cuda_shexp_side_run {
    int begin, end;   // chain nodes, contiguous [begin, end]
    int join_at;      // the main stream waits for the side stream before node join_at
    int first_use;
};

// graph_compute: the chains in their final (moved) place, for batches the side stream applies to
static void ggml_cuda_shexp_side_plan(const ggml_cgraph * g, std::vector<ggml_cuda_shexp_side_run> & runs) {
    runs.clear();
    bool any = false;
    for (int d = 0; d < g->n_nodes && !any; ++d) {
        any = ggml_cuda_shexp_is_down(g->nodes[d]) || (ggml_cuda_qkv_side_enabled() && strncmp(g->nodes[d]->name, "indexer_score-", 14) == 0) ||
              (ggml_cuda_gdn_side_enabled() && strncmp(g->nodes[d]->name, "beta_sigmoid-", 13) == 0);
    }
    if (!any) {
        return;
    }
    std::unordered_map<const ggml_tensor *, int> idx, n_use;
    ggml_cuda_shexp_uses(g, idx, n_use);
    for (int d = 0; d < g->n_nodes; ++d) {
        const ggml_tensor * D = g->nodes[d];
        if (!ggml_cuda_shexp_side_enabled() || !ggml_cuda_shexp_is_down(D)) {  // [GDNSIDE] plan may run with only GDN_SIDE on
            continue;
        }
        ggml_cuda_shexp_chain c;
        if (D->ne[1] > ggml_cuda_shexp_side_max_rows() || !ggml_cuda_shexp_chain_find(g, d, idx, n_use, c) ||
                c.nodes.back() - c.nodes.front() + 1 != (int) c.nodes.size() || c.insert_at != c.nodes.front() ||
                (!runs.empty() && runs.back().first_use >= c.nodes.front())) {
            continue;
        }
        ggml_cuda_shexp_side_run r = { c.nodes.front(), d, c.first_use, c.first_use };
        // join after the routed experts' output of the same layer, if it comes before the first reader
        const char * il = D->name + 10;
        char want[GGML_MAX_NAME];
        snprintf(want, sizeof(want), "ffn_moe_out-%s", il);
        for (int k = c.first_use - 1; k > d; --k) {
            if (strcmp(g->nodes[k]->name, want) == 0) {
                r.join_at = k + 1;
                break;
            }
        }
        if (D->ne[1] > 16) {
            static bool logged_prompt = false;
            if (!logged_prompt) {
                logged_prompt = true;
                GGML_LOG_INFO("%s: [BC-252] side-stream shared-expert run at %lld rows (%s)\n", __func__, (long long) D->ne[1], D->name);
            }
        }
        runs.push_back(r);
    }
    const bool qkv_side = ggml_cuda_shexp_side_enabled() && ggml_cuda_qkv_side_enabled();  // the optimize pass moves them only then
    if (qkv_side || ggml_cuda_gdn_side_enabled()) {
        std::vector<ggml_cuda_shexp_chain> groups;
        if (qkv_side) {
            ggml_cuda_qkv_side_groups(g, idx, n_use, groups);
        }
        for (const ggml_cuda_shexp_chain & c : groups) {
            // only groups the optimize pass left contiguous at their insert point
            if (c.nodes.back() - c.nodes.front() + 1 == (int) c.nodes.size() && c.insert_at == c.nodes.front()) {
                runs.push_back({ c.nodes.front(), c.nodes.back(), c.first_use, c.first_use });
            }
        }
        size_t n_gdn = 0;
        if (ggml_cuda_gdn_side_enabled()) {
            std::vector<ggml_cuda_shexp_chain> gdn;
            ggml_cuda_gdn_side_groups(g, idx, n_use, gdn);
            for (const ggml_cuda_shexp_chain & c : gdn) {
                if (c.nodes.back() - c.nodes.front() + 1 == (int) c.nodes.size() && c.insert_at == c.nodes.front()) {
                    runs.push_back({ c.nodes.front(), c.nodes.back(), c.first_use, c.first_use });
                    ++n_gdn;
                }
            }
            static std::atomic<bool> gdn_logged{false};
            if (n_gdn > 0 && !gdn_logged.exchange(true)) {
                GGML_LOG_WARN("%s: GGML_CUDA_GDN_SIDE=1: GDN gate/beta controls on the side stream (%zu of %zu layers in the first planned graph)\n",
                              __func__, n_gdn, gdn.size());
            }
        }
        std::sort(runs.begin(), runs.end(), [](const ggml_cuda_shexp_side_run & a, const ggml_cuda_shexp_side_run & b) {
            return a.begin < b.begin;
        });
        std::vector<ggml_cuda_shexp_side_run> kept;
        for (const ggml_cuda_shexp_side_run & r : runs) {
            if (kept.empty() || kept.back().join_at <= r.begin) {
                kept.push_back(r);
            }
        }
        runs.swap(kept);
        static bool logged = false;
        if (!logged && !runs.empty()) {
            logged = true;
            GGML_LOG_INFO("%s: [QKVSIDE] first planned graph: %zu Q/K/V groups found, %zu side runs kept (with shared-expert chains)\n", __func__, groups.size(), runs.size());
        }
    }
}

static cudaEvent_t ggml_cuda_shexp_side_event(int device, int which) {
    static cudaEvent_t ev[GGML_CUDA_MAX_DEVICES][2] = {};
    if (ev[device][which] == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&ev[device][which], cudaEventDisableTiming));
    }
    return ev[device][which];
}

// GGML_CUDA_OP_TIMES=<ms> (diagnostic, off by default): for uncaptured graphs, time each node on the main stream
// with events and on the host, and log the slowest op kinds of every graph whose GPU time is >= <ms>.
// Fused nodes count toward the first node of the fusion. Synchronizes once per graph.
// GGML_CUDA_OP_TIMES_TOP=<n> lists the n slowest op kinds instead of 8; GGML_CUDA_OP_TIMES_NODES=<n> logs only
// graphs with exactly n nodes (e.g. the PLE layer's graph), so a long list stays readable.
struct ggml_cuda_op_times {
    std::vector<cudaEvent_t> ev;
    std::vector<std::pair<int, int64_t>> marks; // node index, host us
    int device = -1;

    static float min_ms() {
        static const float v = [] { const char * e = getenv("GGML_CUDA_OP_TIMES"); return e && *e ? (float) atof(e) : 0.0f; }();
        return v;
    }
    static size_t top_n() {
        static const size_t v = [] { const char * e = getenv("GGML_CUDA_OP_TIMES_TOP"); return e && atoi(e) > 0 ? (size_t) atoi(e) : (size_t) 8; }();
        return v;
    }
    static int only_nodes() {
        static const int v = [] { const char * e = getenv("GGML_CUDA_OP_TIMES_NODES"); return e ? atoi(e) : 0; }();
        return v;
    }
    void mark(int device_, cudaStream_t stream, int i) {
        if (device != device_) {
            for (auto e : ev) { CUDA_CHECK(cudaEventDestroy(e)); }
            ev.clear();
            device = device_;
        }
        if (marks.size() == ev.size()) {
            cudaEvent_t e;
            CUDA_CHECK(cudaEventCreate(&e));
            ev.push_back(e);
        }
        CUDA_CHECK(cudaEventRecord(ev[marks.size()], stream));
        marks.push_back({ i, ggml_time_us() });
    }
    void finish(cudaStream_t stream, const ggml_cgraph * cgraph) {
        mark(device, stream, cgraph->n_nodes);
        CUDA_CHECK(cudaEventSynchronize(ev[marks.size() - 1]));
        std::map<std::string, std::pair<float, float>> by_op; // "op:name" -> gpu ms, host ms
        float total = 0.0f;
        for (size_t k = 0; k + 1 < marks.size(); ++k) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev[k], ev[k + 1]));
            const ggml_tensor * n = cgraph->nodes[marks[k].first];
            std::string name = n->name;
            const size_t dash = name.rfind('-');
            if (dash != std::string::npos && dash + 1 < name.size() && isdigit((unsigned char) name[dash + 1])) {
                name.resize(dash);
            }
            auto & acc = by_op[std::string(ggml_op_desc(n)) + ":" + name];
            acc.first  += ms;
            acc.second += (marks[k + 1].second - marks[k].second) / 1000.0f;
            total += ms;
        }
        if (total >= min_ms() && !by_op.empty() && (only_nodes() <= 0 || only_nodes() == cgraph->n_nodes)) {
            std::vector<std::pair<std::string, std::pair<float, float>>> v(by_op.begin(), by_op.end());
            std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.first > b.second.first; });
            std::string line;
            for (size_t k = 0; k < v.size() && k < top_n(); ++k) {
                char buf[192];
                snprintf(buf, sizeof(buf), " %s=%.2f/%.2f", v[k].first.c_str(), v[k].second.first, v[k].second.second);
                line += buf;
            }
            GGML_LOG_INFO("[OPT] graph nodes=%d gpu_ms=%.2f host_ms=%.2f top(gpu/host ms):%s\n", cgraph->n_nodes, total,
                    (marks.back().second - marks.front().second) / 1000.0f, line.c_str());
        }
        marks.clear();
    }
};

// GGML_CUDA_HOST_BLOCK_MS=<ms> (diagnostic, off by default, adds no synchronization): log every node launch and
// every graph-end hook whose host call takes >= <ms>, i.e. the op that makes the host wait inside graph compute.
struct ggml_cuda_host_block_timer {
    static float min_ms() {
        static const float v = [] { const char * e = getenv("GGML_CUDA_HOST_BLOCK_MS"); return e && *e ? (float) atof(e) : 0.0f; }();
        return v;
    }
    int64_t t0 = 0;
    void begin() {
        if (min_ms() > 0.0f) {
            t0 = ggml_time_us();
        }
    }
    void end(const char * what, const ggml_tensor * node) {
        if (min_ms() <= 0.0f) {
            return;
        }
        const float ms = (ggml_time_us() - t0) / 1000.0f;
        if (ms >= min_ms()) {
            GGML_LOG_INFO("[HOSTBLOCK] %s %s (%s) ne=[%lld,%lld,%lld] ms=%.2f\n", what, node ? node->name : "-",
                    node ? ggml_op_desc(node) : "-", node ? (long long) node->ne[0] : 0LL,
                    node ? (long long) node->ne[1] : 0LL, node ? (long long) node->ne[2] : 0LL, ms);
        }
    }
};

// GGML_CUDA_LAUNCH_STATS=1 (diagnostic, off by default, no synchronization): host time of the cudaGraphLaunch call and of
// the work in front of it (graph compute entry -> launch call) for decode-size graphs (>= 1,500 nodes), logged every 256
// such launches. Settles what a launch costs without a profiler attached.
static thread_local int64_t g_cuda_graph_compute_t_entry = 0;
static bool ggml_cuda_launch_stats_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_CUDA_LAUNCH_STATS"); return e && atoi(e) != 0; }();
    return on;
}
static void ggml_cuda_launch_stats_add(int n_nodes, int64_t pre_us, int64_t launch_us) {
    static thread_local struct { int64_t n = 0, pre = 0, launch = 0, max_launch = 0; int64_t n_small = 0, small_launch = 0; } st;
    if (n_nodes < 1500) {
        st.n_small++;
        st.small_launch += launch_us;
        return;
    }
    st.n++;
    st.pre += pre_us;
    st.launch += launch_us;
    st.max_launch = std::max(st.max_launch, launch_us);
    if (st.n % 256 == 0) {
        GGML_LOG_INFO("[LAUNCHSTATS] %lld big graphs (n_nodes %d): host in front of launch %.1f us, cudaGraphLaunch %.1f us (max %lld); "
                      "%lld small graphs: cudaGraphLaunch %.1f us\n", (long long) st.n, n_nodes, (double) st.pre / st.n,
                      (double) st.launch / st.n, (long long) st.max_launch, (long long) st.n_small,
                      st.n_small ? (double) st.small_launch / st.n_small : 0.0);
        st = {};
    }
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, uint64_t graph_key) {
    bool graph_evaluated_or_captured = false;
#ifdef USE_CUDA_GRAPH
    // [GLCHUNK] chunked capture state: chunk_next = node index of the next cut (INT_MAX = no cuts this capture)
    ggml_cuda_graph * chunk_graph = use_cuda_graph && ggml_cuda_graph_chunk_nodes() > 0 ? cuda_ctx->cuda_graph(graph_key) : nullptr;
    int    chunk_next  = INT_MAX;
    size_t n_chunk_cut = 0;
#endif

    // GGML_CUDA_INKGLUE_DUMP=<file> (diagnostic, off by default): write the node list (op, name, shape, sources) of the
    // first graph with >= 1,500 nodes and a 1-row ubatch (decode) to <file>, to map kernels to graph nodes.
    {
        static const char * dump_path = getenv("GGML_CUDA_INKGLUE_DUMP");
        static bool dumped = false;
        static int n_stat = 0;
        if (dump_path && cgraph->n_nodes >= 1500 && n_stat < 64) {
            n_stat++;
            GGML_LOG_INFO("INKGLUE fired (eval-time, cumulative): situ %d wsum %d clip %d rel %d conv %d mixnorm %d mmg %d lgm %d normq %d prep %d wconv %d router %d nvfp4moe %d situq %d/%d (taken/made) dyn %d mixq %d; nodes %d\n",
                    g_ink_fire[3], g_ink_fire[4], g_ink_fire[5], g_ink_fire[6], g_ink_fire[7], g_ink_fire[8], g_ink_fire[9],
                    g_ink_fire[10], g_ink_fire[11], g_ink_fire[2], g_ink_fire[1], g_ink_fire[12], g_ink_fire[0], ggml_cuda_ink_situq_count(1),
                    ggml_cuda_ink_situq_count(0), g_ink_fire_dyn.load(), g_ink_fire_mixq, cgraph->n_nodes);
        }
        if (dump_path && !dumped && cgraph->n_nodes >= 1500) {
            ggml_tensor * n0 = cgraph->nodes[cgraph->n_nodes - 1];
            static const int dump_m = getenv("GGML_CUDA_INKGLUE_DUMP_M") ? atoi(getenv("GGML_CUDA_INKGLUE_DUMP_M")) : 1;
            // GGML_CUDA_INKGLUE_DUMP_N=<n>: the n-th such graph (default 1; a server's first one is its warmup)
            static const int dump_n = getenv("GGML_CUDA_INKGLUE_DUMP_N") ? atoi(getenv("GGML_CUDA_INKGLUE_DUMP_N")) : 1;
            static int n_seen = 0;
            if ((dump_m == 1 ? (n0->ne[1] == 1 || ggml_nrows(n0) == 1) : n0->ne[1] == dump_m) && ++n_seen >= dump_n) {
                dumped = true;
                FILE * f = fopen(dump_path, "w");
                if (f) {
                    const ggml_tensor * situq_down = nullptr;
                    for (int k = 0; k < cgraph->n_nodes; ++k) {
                        const ggml_tensor * t = cgraph->nodes[k];
                        fprintf(f, "%d\t%s\t%s\t%s\t[%lld,%lld,%lld,%lld]\t%s", k, ggml_op_desc(t), t->name, ggml_type_name(t->type),
                                (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2], (long long) t->ne[3],
                                ggml_is_contiguous(t) ? "c" : "nc");
                        for (int j = 0; j < GGML_MAX_SRC && t->src[j]; ++j) {
                            fprintf(f, "\t%s", t->src[j]->name);
                        }
                        if (t == situq_down) {
                            fprintf(f, "\tINKSITUQ");   // takes the activation the SITU run before it quantized
                        }
                        g_ink_situq_plan_down = nullptr;
                        g_why_rm = 0;
                        g_why_nq = 0;
                        const int ink = ggml_cuda_try_fuse_inkglue(nullptr, cgraph, k);
                        if (ink <= 0 && (g_why_rm || g_why_nq)) {
                            fprintf(f, "\tWHY rm%d nq%d", g_why_rm, g_why_nq);
                        }
                        if (ink > 0) {
                            fprintf(f, "\tINKFUSE+%d", ink);
                            if (g_ink_situq_plan_down) {
                                situq_down = g_ink_situq_plan_down;
                                fprintf(f, "\tINKSITUQ");
                            }
                        }
                        fprintf(f, "\n");
                    }
                    fclose(f);
                }
            }
        }
    }

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (ggml_cuda_moe_table_prefetch_enabled()) {
                ggml_cuda_moe_cache_table_graph_begin(*cuda_ctx,
                    !should_launch_concurrent_events && cuda_ctx->curr_stream_no == 0);
            }
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            ggml_cuda_moe_cache_cs_graph_scan(*cuda_ctx, cgraph);   // fork MOEGAP (no-op unless GGML_MOE_CPU_SPLIT=1)
#endif

            // The graph order is now final. Build one shared deadline queue
            // per KV runtime before issuing any attention work.
            const auto kv_stream_runtimes = ggml_cuda_kv_stream_prepare_graph(
                cgraph, cuda_ctx->stream());

            // [INKDENSE Q8P] planar MUL_MATs read as GGML_OP_NONE for every plan and fusion below (none of them knows the
            // layout); the loop launches them itself and the ops are restored after it
            std::vector<uint8_t> q8p_mark;
            if (ggml_cuda_q8p_enabled()) {
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    ggml_tensor * n = cgraph->nodes[i];
                    if (n->op == GGML_OP_MUL_MAT && ggml_cuda_q8p_is(n->src[0])) {
                        if (q8p_mark.empty()) {
                            q8p_mark.assign(cgraph->n_nodes, 0);
                        }
                        q8p_mark[i] = 1;
                        n->op = GGML_OP_NONE;
                    }
                }
            }
            // [#87] GET_ROWS state gathers the gated_delta_net launches replace (see ggml_cuda_gdn_state_read_plan)
            std::vector<uint8_t> gdn_state_read_skip;
            // [#110] CONCAT and snapshot-window nodes the conv ring ssm_conv launches replace (ggml_cuda_conv_ring_plan)
            std::vector<uint8_t> conv_ring_skip;
            g_ink_ring_skip = nullptr;
            g_ink_prep_skip.clear(); // [INKGLUE PREP] SET_ROWS a prep launch of this eval wrote
            ggml_cuda_ink_ai4_preq_release(); // [INKGLUE MIXQ] no handoff crosses graph evals
            ggml_cuda_prefill_glue_reset(cuda_ctx);
            // [ROUNDFIX] pooled-key GET_ROWS nodes the lightning indexer reads in place (ggml_cuda_lid_gather_plan)
            std::vector<uint8_t> lid_gather_skip;
            // [GDNDIRECT] final-state / checkpoint cpys the prefixed gated_delta_net launches replace
            std::vector<uint8_t> gdn_direct_skip;
            if (should_launch_concurrent_events) {
                cuda_ctx->gdn_replay_directs.clear();
                cuda_ctx->gdn_state_reads.clear();
                cuda_ctx->conv_rings.clear();
                cuda_ctx->lid_gathers.clear();
            } else {
                ggml_cuda_gdn_state_read_plan(cuda_ctx, cgraph, gdn_state_read_skip);
                ggml_cuda_gdn_replay_direct_plan(cuda_ctx, cgraph, gdn_direct_skip);
                ggml_cuda_conv_ring_plan(cuda_ctx, cgraph, conv_ring_skip);
                g_ink_ring_skip = &conv_ring_skip;
                ggml_cuda_lid_gather_plan(cuda_ctx, cgraph, lid_gather_skip);
            }
            // [VSHX] shared-expert chains that run on the side stream (ggml_cuda_shexp_side_plan)
            std::vector<ggml_cuda_shexp_side_run> shexp_runs;
            if ((ggml_cuda_shexp_side_enabled() || ggml_cuda_gdn_side_enabled()) && !should_launch_concurrent_events &&
                    stream_ctx.concurrent_events.empty() && cuda_ctx->curr_stream_no == 0) {
                ggml_cuda_shexp_side_plan(cgraph, shexp_runs);
            }
            size_t shexp_next  = 0;
            int    shexp_state = 0;  // 0: main stream, 1: launching a chain on the side stream, 2: waiting to join
            const ggml_cuda_shexp_side_run * shexp_cur = nullptr;
            ggml_cgraph fusion_graph = *cgraph;

            g_hc_pre_xn_pending.clear();
            ggml_cuda_autofuse_plan * autofuse = ggml_cuda_autofuse_enabled() && !ggml_cuda_fusion_disabled() && stream_ctx.concurrent_events.empty() ?
                ggml_cuda_autofuse_prepare(*cuda_ctx, cgraph) : nullptr;

            // [HEADTOPK] GGML_CUDA_HEADTOPK=2: fused LM-head matmul + softcap + top-K + sequence scatter.
            // Mode 0 (unset/0) and mode 1 (diagnostic only) leave head_topk_plan inactive.
            ggml_cuda_head_topk_plan head_topk_plan;
            const bool head_topk_pre = !ggml_cuda_fusion_disabled() &&
                    !should_launch_concurrent_events && stream_ctx.concurrent_events.empty() &&
                    shexp_runs.empty() && autofuse == nullptr && !cuda_ctx->scratch_borrowed &&
                    cuda_ctx->curr_stream_no == 0;
            if (ggml_cuda_head_topk_mode() == 2 && !head_topk_pre) {
                ggml_cuda_head_topk_note("fused not tried on a graph: fusion disabled, concurrent streams, shexp runs, autofuse or borrowed scratch");
            }
            if (ggml_cuda_head_topk_mode() == 2 && head_topk_pre) {
                if (ggml_cuda_head_topk_plan_build(*cuda_ctx, cgraph, head_topk_plan)) {
                    const int cc        = ggml_cuda_info().devices[cuda_ctx->device].cc;
                    const int warp_size = ggml_cuda_info().devices[cuda_ctx->device].warp_size;
                    const ggml_tensor * head_node = cgraph->nodes[head_topk_plan.head_idx];
                    const ggml_cuda_mm_route route = ggml_cuda_mul_mat_route(
                        head_topk_plan.w, head_topk_plan.h, head_node, cc, warp_size);
                    const bool route_ok =
                        (head_topk_plan.regime == GGML_CUDA_HEAD_TOPK_MMQ && route == GGML_CUDA_MM_ROUTE_MMQ) ||
                        ((head_topk_plan.regime == GGML_CUDA_HEAD_TOPK_Q8A16 || head_topk_plan.regime == GGML_CUDA_HEAD_TOPK_NK_GRID) &&
                         route == GGML_CUDA_MM_ROUTE_MMVQ);
                    const auto is_cuda_t = [](const ggml_tensor * t) -> bool {
                        const ggml_backend_buffer_t buf = ggml_cuda_head_topk_buffer(t);
                        return buf != nullptr && buf->buft != nullptr && ggml_backend_buft_is_cuda(buf->buft);
                    };
                    bool ok = route_ok && !ggml_cuda_mmq_few_takes(head_topk_plan.w, head_topk_plan.h, head_node, cc) &&
                        is_cuda_t(head_topk_plan.w) && is_cuda_t(head_topk_plan.h);
                    for (const auto & seq : head_topk_plan.seqs) {
                        ok = ok &&
                            is_cuda_t(seq.dst_ids) &&
                            is_cuda_t(seq.dst_vals) &&
                            (seq.rows == nullptr || is_cuda_t(seq.rows));
                    }
                    for (int k = head_topk_plan.head_idx; ok && k <= head_topk_plan.last_idx; ++k) {
                        if (k == head_topk_plan.head_idx || head_topk_plan.skip[k]) {
                            if ((!lid_gather_skip.empty() && lid_gather_skip[k]) ||
                                    (!gdn_state_read_skip.empty() && gdn_state_read_skip[k]) ||
                                    (!gdn_direct_skip.empty() && gdn_direct_skip[k]) ||
                                    (!conv_ring_skip.empty() && conv_ring_skip[k])) {
                                ok = false;
                            }
                        }
                    }
                    if (!ok) {
                        head_topk_plan.active = false;
                        ggml_cuda_head_topk_note("fused declined: route, buffer or skip-set check after a fusable plan");
                    }
                }
            }

            static thread_local ggml_cuda_op_times op_times_state;
            ggml_cuda_op_times * op_times = !use_cuda_graph && ggml_cuda_op_times::min_ms() > 0.0f ? &op_times_state : nullptr;
            cudaStream_t op_times_stream = cuda_ctx->stream(cuda_ctx->device, 0);
            ggml_cuda_host_block_timer host_block;

            const bool pf_on = ggml_cuda_prefill_any_on();
#ifdef USE_CUDA_GRAPH
            // [GLCHUNK] cut this capture into chunks (see ggml_cuda_graph_chunk_launch)
            if (use_cuda_graph && cuda_graph_update_required && chunk_graph != nullptr && chunk_graph->chunk_state == 1 &&
                    shexp_runs.empty() && stream_ctx.concurrent_events.empty() && !should_launch_concurrent_events &&
                    kv_stream_runtimes.empty() && cuda_ctx->curr_stream_no == 0) {
                chunk_next = ggml_cuda_graph_chunk_first();
            }
#endif

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
#ifdef USE_CUDA_GRAPH
                if (i >= chunk_next && i + 32 <= cgraph->n_nodes && !is_concurrent_event_active && shexp_state == 0 &&
                        cuda_ctx->curr_stream_no == 0) {
                    const int cut = ggml_cuda_graph_capture_cut_ok(cuda_ctx->stream());
                    if (cut < 0) {
                        chunk_graph->chunk_state = -1;  // a side stream is open here: this graph stays whole from now on
                        chunk_next = INT_MAX;
                        static std::atomic<int> n_logged{0};
                        if (n_logged.fetch_add(1) < 4) {
                            GGML_LOG_INFO("%s: [GLCHUNK] graph %016llx: no safe cut at node %d (side-stream work open), "
                                          "captured whole from the next capture on\n", __func__, (unsigned long long) graph_key, i);
                        }
                    } else if (cut > 0) {
                        ggml_cuda_graph_chunk_launch(cuda_ctx, chunk_graph, graph_key, n_chunk_cut++);
                        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
                        chunk_next = chunk_graph->chunk_state == 1 ? i + ggml_cuda_graph_chunk_nodes() : INT_MAX;
                    }
                }
#endif
                if (op_times) {
                    op_times->mark(cuda_ctx->device, op_times_stream, i);
                }
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

                if (!shexp_runs.empty()) {
                    const int dev = cuda_ctx->device;
                    if (shexp_state == 1 && i > shexp_cur->end) {
                        // the previous launch covered [prev_i, i - 1]: it must not reach past the chain
                        GGML_ASSERT(i - 1 == shexp_cur->end && "GGML_CUDA_SHEXP_SIDE: a fused launch crossed the end of a shared-expert chain");
                        CUDA_CHECK(cudaEventRecord(ggml_cuda_shexp_side_event(dev, 1), cuda_ctx->stream(dev, 1)));
                        cuda_ctx->curr_stream_no = 0;
                        shexp_state = 2;
                    }
                    if (shexp_state == 2 && i >= shexp_cur->join_at) {
                        GGML_ASSERT(i - 1 < shexp_cur->first_use && "GGML_CUDA_SHEXP_SIDE: the shared-expert output was read before the join");
                        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ggml_cuda_shexp_side_event(dev, 1), 0));
                        shexp_state = 0;
                    }
                    if (shexp_state == 0 && shexp_next < shexp_runs.size() && i >= shexp_runs[shexp_next].begin) {
                        shexp_cur = &shexp_runs[shexp_next++];
                        GGML_ASSERT(i == shexp_cur->begin && "GGML_CUDA_SHEXP_SIDE: a fused launch crossed the start of a shared-expert chain");
                        CUDA_CHECK(cudaEventRecord(ggml_cuda_shexp_side_event(dev, 0), cuda_ctx->stream()));
                        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(dev, 1), ggml_cuda_shexp_side_event(dev, 0), 0));
                        cuda_ctx->curr_stream_no = 1;
                        shexp_state = 1;
                    }
                }

                prev_i = i;

                // fork: a fused launch must stop before the next stream fork, chain end or join.
                fusion_graph.n_nodes = cgraph->n_nodes;
                if (shexp_state == 1) {
                    fusion_graph.n_nodes = shexp_cur->end + 1;
                } else if (shexp_state == 2) {
                    fusion_graph.n_nodes = shexp_cur->join_at;
                } else if (shexp_next < shexp_runs.size()) {
                    fusion_graph.n_nodes = shexp_runs[shexp_next].begin;
                }
                if (head_topk_plan.active) {
                    if (i < head_topk_plan.head_idx) {
                        fusion_graph.n_nodes = std::min(fusion_graph.n_nodes, head_topk_plan.head_idx);
                    } else if (i > head_topk_plan.head_idx && i < head_topk_plan.last_idx && !head_topk_plan.skip[i]) {
                        for (int k = i + 1; k <= head_topk_plan.last_idx; ++k) {
                            if (head_topk_plan.skip[k]) {
                                fusion_graph.n_nodes = std::min(fusion_graph.n_nodes, k);
                                break;
                            }
                        }
                    }
                }

                if (!q8p_mark.empty() && q8p_mark[i]) {
                    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }
                    i += ggml_cuda_q8p_launch_run(*cuda_ctx, cgraph, i, fusion_graph.n_nodes, q8p_mark,
                            stream_ctx.concurrent_events.empty() && shexp_runs.empty() && !is_concurrent_event_active);
                    continue;
                }

                if (ggml_cuda_is_view_or_noop(node)) {
                    continue;
                }

                if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }

                // [PREFILL-GLUE] opt-in: a cached quantized activation is dropped as soon as a node writes its source
                // memory. Entries a fused launch creates in this step (born after pf_tick) are its own output and stay.
                const uint64_t pf_tick = cuda_ctx->prefill_act_cache.tick;
                if (pf_on) {
                    ggml_cuda_prefill_invalidate_ptr(*cuda_ctx, node->data, ggml_nbytes(node));
                }

                if (!lid_gather_skip.empty() && lid_gather_skip[i]) {
                    continue;
                }

                if (!gdn_state_read_skip.empty() && gdn_state_read_skip[i]) {
                    continue;
                }

                if (!gdn_direct_skip.empty() && gdn_direct_skip[i]) {
                    continue;
                }

                if (!conv_ring_skip.empty() && conv_ring_skip[i]) {
                    continue;
                }

                if (head_topk_plan.active) {
                    if (i == head_topk_plan.head_idx) {
                        ggml_cuda_head_topk_execute(*cuda_ctx, head_topk_plan);
                        if (pf_on) {
                            for (const auto & seq : head_topk_plan.seqs) {
                                ggml_cuda_prefill_invalidate_ptr(*cuda_ctx, seq.dst_ids->data, ggml_nbytes(seq.dst_ids));
                                ggml_cuda_prefill_invalidate_ptr(*cuda_ctx, seq.dst_vals->data, ggml_nbytes(seq.dst_vals));
                            }
                        }
                        continue;
                    }
                    if (head_topk_plan.skip[i]) {
                        continue;
                    }
                }

                // [INKGLUE PREP] a k / v SET_ROWS the prep launch already wrote
                if (ggml_cuda_ink_prep_skip(node)) {
                    continue;
                }

                // [HCPN] the hc_pre whose xn the norm did not write (GGML_CUDA_HC_PRE_XN)
                if (ggml_cuda_hc_pre_xn_launch(*cuda_ctx, node)) {
                    continue;
                }

                // [MOEGAP HCUPQ8] the hc mix that also writes its consumers' q8_1 activation
                if (node->op == GGML_OP_DSV4_HC_UP && ggml_cuda_try_hc_up_q8(*cuda_ctx, &fusion_graph, i)) {
                    continue;
                }

                // [HEAD2] no fused launch may read the relaid-out head: the head product and the few nodes before it
                // run unfused (only with LLAMA_HEAD2 set)
                bool head2_nofuse = false;
                if (ggml_cuda_head2_active()) {
                    for (int j = i; j < cgraph->n_nodes && j <= i + 8 && !head2_nofuse; ++j) {
                        head2_nofuse = ggml_cuda_head2_touches(cgraph->nodes[j]);
                    }
                }
                // [PREFILL-GLUE] opt-in fused GLU / SWIGLU: f32 output plus the consumer's quantized activation
                if (pf_on && !head2_nofuse && node->op == GGML_OP_GLU && ggml_cuda_try_fuse_prefill_glu(cuda_ctx, &fusion_graph, i)) {
                    continue;
                }

                int nodes_to_skip = head2_nofuse ? 0 : ggml_cuda_try_fuse(cuda_ctx, &fusion_graph, i);
                if (nodes_to_skip == 0 && autofuse && !head2_nofuse) {
                    nodes_to_skip = ggml_cuda_autofuse_launch(*cuda_ctx, &fusion_graph, i, *autofuse);
                }

                if (nodes_to_skip != 0) {
                    if (pf_on) {
                        // every node of the fused run wrote (or may have written) its memory: drop older entries over it
                        for (int j = i + 1; j <= i + nodes_to_skip && j < cgraph->n_nodes; ++j) {
                            ggml_cuda_prefill_invalidate_ptr(*cuda_ctx, cgraph->nodes[j]->data, ggml_nbytes(cgraph->nodes[j]), pf_tick);
                        }
                    }
#ifdef GGML_CUDA_DEBUG
                    const int last_fused = i + nodes_to_skip;
                    GGML_LOG_INFO("nodes_fused: %d, first: %s (%s), last: %s (%s)\n",
                            nodes_to_skip + 1, ggml_op_name(node->op), node->name,
                            ggml_op_name(cgraph->nodes[last_fused]->op), cgraph->nodes[last_fused]->name);
#endif
                    i += nodes_to_skip;
                    continue;
                }
#ifndef NDEBUG
                // On integrated GPUs (APUs, e.g. RDNA3.5) the scheduler may place a
                // node's output on the host-visible buffer, which the compute path
                // handles. Allow that here, mirroring the src-tensor check below.
                //
                // ggml_backend_buft_is_cuda/_is_cuda_kv_stream only check that a
                // buft belongs to *some* CUDA device's family, not this one - the
                // original assert here compared against
                // ggml_backend_cuda_buffer_type(cuda_ctx->device) directly, which
                // also catches a node scheduled against the wrong GPU in a
                // multi-GPU setup. Restore that identity check for both buffer
                // families (kv-stream buffer types carry a device the same way
                // ordinary CUDA ones do).
                const ggml_backend_dev_t expected_dev =
                    ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), cuda_ctx->device);
                // moe-cache device dispatch: an accepted MUL_MAT_ID stays on the card while its expert
                // src stays in the host arena; the kernels read it through the session pointer tables
                const bool moe_device_src = node->op == GGML_OP_MUL_MAT_ID &&
                        ggml_cuda_moe_cache_device_supports(node, cuda_ctx->device);
                assert(((ggml_backend_buft_is_cuda(node->buffer->buft) ||
                         ggml_backend_buft_is_cuda_kv_stream(node->buffer->buft) ||
                         ggml_backend_buft_is_cuda_qsa_raw_host(node->buffer->buft) ||
                         ggml_cuda_qsa_resident_is_buft(node->buffer->buft)) &&
                        node->buffer->buft->device == expected_dev) ||
                       ((integrated || ggml_cuda_host_weights_enabled()) &&
                        ggml_backend_buft_is_cuda_host(node->buffer->buft)));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(((ggml_backend_buft_is_cuda(node->src[j]->buffer->buft) ||
                                 ggml_backend_buft_is_cuda_kv_stream(node->src[j]->buffer->buft) ||
                                 ggml_backend_buft_is_cuda_qsa_raw_host(node->src[j]->buffer->buft) ||
                                 ggml_cuda_qsa_resident_is_buft(node->src[j]->buffer->buft)) &&
                                node->src[j]->buffer->buft->device == expected_dev) ||
                               ((integrated || ggml_cuda_host_weights_enabled()) &&
                                ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)) ||
                               (moe_device_src && ggml_backend_buft_is_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                host_block.begin();
                // [OPT9] GGML_CUDA_AI_FUSE_ACT: an unfused GLU that also writes its AI+ consumer's int8 activation
                bool ok = node->op == GGML_OP_GLU && !head2_nofuse && !ggml_cuda_fusion_disabled() &&
                          ggml_cuda_try_glu_ai4(*cuda_ctx, &fusion_graph, i);
                if (!ok) {
                    ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                }
                host_block.end("node", node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                // fork PREFETCHFIX: a look-ahead id list becomes an on-device prediction record.
                if (node->name[0] == 'm' && ggml_cuda_moe_cache_prefetch_async_active() &&
                        strncmp(node->name, "moe_prefetch-", 13) == 0) {
                    ggml_cuda_moe_cache_device_predict(*cuda_ctx, node);
                }

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }
            for (size_t k = 0; k < q8p_mark.size(); ++k) {
                if (q8p_mark[k]) {
                    cgraph->nodes[k]->op = GGML_OP_MUL_MAT;   // [INKDENSE Q8P] restore
                }
            }
            // [VSHX] a chain or a join still open at the end of the graph
            if (shexp_state != 0) {
                const int dev = cuda_ctx->device;
                if (shexp_state == 1) {
                    CUDA_CHECK(cudaEventRecord(ggml_cuda_shexp_side_event(dev, 1), cuda_ctx->stream(dev, 1)));
                    cuda_ctx->curr_stream_no = 0;
                }
                CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), ggml_cuda_shexp_side_event(dev, 1), 0));
                shexp_state = 0;
            }
            if (op_times) {
                op_times->finish(op_times_stream, cgraph);
            }
            // [HCPN] every queued hc_pre must have run: its xn was never written
            GGML_ASSERT(g_hc_pre_xn_pending.empty() && "GGML_CUDA_HC_PRE_XN: a queued hc_pre was not reached");
            if (autofuse) {
                ggml_cuda_autofuse_report(*cuda_ctx, *autofuse);
            }
            host_block.begin();
            for (auto * runtime : kv_stream_runtimes) {
                ggml_cuda_kv_stream_graph_end(runtime->transfer_ring, cuda_ctx->stream());
            }
            host_block.end("kv_stream_graph_end", nullptr);

            host_block.begin();
            ggml_cuda_gdn_state_read_finish(cuda_ctx);
            ggml_cuda_gdn_replay_direct_finish(cuda_ctx);
            host_block.end("gdn_state_read_finish", nullptr);
            host_block.begin();
            ggml_cuda_lid_gather_finish(cuda_ctx);
            host_block.end("lid_gather_finish", nullptr);
            host_block.begin();
            ggml_cuda_conv_ring_finish(cuda_ctx);
            g_ink_ring_skip = nullptr;
            ggml_cuda_ink_ai4_preq_release();
            ggml_cuda_prefill_glue_reset(cuda_ctx);
            host_block.end("conv_ring_finish", nullptr);
            host_block.begin();
            ggml_cuda_moe_cache_hf_graph_end(*cuda_ctx);
            host_block.end("moe_cache_hf_graph_end", nullptr);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (ggml_cuda_moe_table_prefetch_enabled()) {
                // The table copy branch rejoins here, before cudaStreamEndCapture.
                ggml_cuda_moe_cache_table_graph_end(*cuda_ctx);
            }
#endif
            if (ggml_cuda_lsa_j3_graphs()) {
                ggml_cuda_lsa_j3_graph_end(*cuda_ctx); // LLAMA_LSA_J3 side stream rejoins before cudaStreamEndCapture
            }
        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (n_chunk_cut > 0) {
                // [GLCHUNK] the last chunk: earlier chunks were launched at their cuts
                ggml_cuda_graph_chunk_launch(cuda_ctx, graph, graph_key, n_chunk_cut);
                ggml_cuda_graph_chunk_trim(graph, n_chunk_cut);
                static std::atomic<int> n_logged{0};
                if (n_logged.fetch_add(1) < 4) {
                    GGML_LOG_INFO("%s: [GLCHUNK] graph %016llx (%d nodes) captured as %zu chunks\n", __func__,
                                  (unsigned long long) graph_key, cgraph->n_nodes, n_chunk_cut + 1);
                }
            } else {
                if (graph->graph != nullptr) {
                    CUDA_CHECK(cudaGraphDestroy(graph->graph));
                    graph->graph = nullptr;
                }

                CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
                if (chunk_graph != nullptr) {
                    ggml_cuda_graph_chunk_trim(graph, 0);  // captured whole: no tail chunks
                    if (graph->chunk_state == 0) {
                        graph->chunk_state = ggml_cuda_graph_is_chain(graph->graph) ? 1 : -1;
                        static std::atomic<int> n_logged{0};
                        if (graph->chunk_state < 0 && n_logged.fetch_add(1) < 4) {
                            GGML_LOG_INFO("%s: [GLCHUNK] graph %016llx (%d nodes) is not one chain of nodes (a side-stream fork): "
                                          "captured whole\n", __func__, (unsigned long long) graph_key, cgraph->n_nodes);
                        }
                    } else if (graph->chunk_state == 1) {
                        graph->chunk_tried = true;  // a capture after the check made no cut (no forced re-capture again)
                    }
                }
            }
            if (n_chunk_cut > 0) {
                graph->chunk_tried = true;
            }
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (n_chunk_cut == 0) {  // [GLCHUNK] a chunked capture launched its chunks as they were captured
            if (ggml_cuda_graph_share_enabled()) {
                // [GRAPHSHARE] bind after a capture; otherwise make the shared executable hold this graph's parameters
                if (graph->instance == nullptr || cuda_graph_update_required) {
                    ggml_cuda_graph_share_bind(cuda_ctx, graph, graph_key);
                } else {
                    ggml_cuda_graph_share_load(graph, graph_key);
                }
            } else {
                if (graph->instance == nullptr) { // Create executable graph from captured graph.
                    ggml_cuda_graph_instantiate(graph);
                }
                if (cuda_graph_update_required) { // Update graph executable
                    ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
                }
            }
            // Launch graph (and, for a graph captured in chunks, the chunks after the first, in order)
            const int64_t t_launch = ggml_cuda_launch_stats_enabled() ? ggml_time_us() : 0;
            CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
            for (cudaGraphExec_t exec : graph->chunk_tail) {
                CUDA_CHECK(cudaGraphLaunch(exec, cuda_ctx->stream()));
            }
            if (ggml_cuda_launch_stats_enabled()) {
                ggml_cuda_launch_stats_add(cgraph->n_nodes, t_launch - g_cuda_graph_compute_t_entry, ggml_time_us() - t_launch);
            }
        }
        if (!cuda_graph_update_required) {
            cuda_ctx->fusion_stats.cuda_graph_replays++;   // a launch with no host-side op code run this eval
        }
        ggml_cuda_moe_cache_device_graph_record(cuda_ctx->device, cuda_graph_update_required, cgraph);
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, uint64_t graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_VOLTA) {
            if (!graph->disable_due_to_gpu_arch && ggml_cuda_graph_debug_enabled()) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

// [HEADTOPK] GGML_CUDA_HEADTOPK (default 0 = off): 1 = diagnostic report only (graph runs unchanged),
// 2 = report + fused LM-head + softcap + top-K + scatter kernel (head-topk.cu).
// A line is printed when a (n_rows, K, verdict) shape is first seen and every GGML_CUDA_HEADTOPK_EVERY graphs.
static bool ggml_cuda_head_topk_on() {
    return ggml_cuda_head_topk_mode() != 0;
}

static void ggml_cuda_head_topk_report(const ggml_cgraph * cgraph) {
    static const int64_t every = [] {
        const char * e = getenv("GGML_CUDA_HEADTOPK_EVERY");
        const int64_t v = e ? atoll(e) : 4096;
        return v > 0 ? v : (int64_t) 4096;
    }();
    static std::mutex mu;
    static std::set<std::string> seen;
    static int64_t graphs = 0, with_topk = 0, fusable = 0;
    const ggml_head_topk_scan r = ggml_head_topk_scan_graph(cgraph, 64);
    std::lock_guard<std::mutex> lock(mu);
    graphs++;
    with_topk += r.n_topk > 0;
    fusable   += r.fusable;
    if (r.n_topk == 0 && graphs % every != 0) {
        return;
    }
    const std::string key = std::to_string(r.n_rows) + "/" + std::to_string(r.k_max) + "/" + r.why;
    if (seen.insert(key).second || graphs % every == 0) {
        GGML_LOG_INFO("HEADTOPK graphs=%lld with_topk=%lld fusable=%lld | this: rows=%lld vocab=%lld K=%lld topk=%d vals=%d head=%s verdict=%s\n",
                      (long long) graphs, (long long) with_topk, (long long) fusable, (long long) r.n_rows, (long long) r.n_vocab,
                      (long long) r.k_max, r.n_topk, r.n_vals, r.head && r.head->src[0] ? ggml_type_name(r.head->src[0]->type) : "-", r.why);
    }
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    if (ggml_cuda_head_topk_on()) {
        ggml_cuda_head_topk_report(cgraph);
    }
    const ggml_cuda_draft_graph_scope draft_scope(ggml_cuda_mmq_few_draft_scoped() && ggml_cuda_cgraph_is_draft(cgraph));
    if (ggml_cuda_launch_stats_enabled()) {
        g_cuda_graph_compute_t_entry = ggml_time_us();
    }

    ggml_cuda_set_device(cuda_ctx->device);
    ggml_backend_cuda_upload_flush(backend);  // no-op unless GGML_SCHED_UPLOAD_BATCH=1 staged copies are waiting
    ggml_cuda_lsa_ahead_graph_begin(*cuda_ctx, cgraph); // GGML_CUDA_LSA_STAGE_AHEAD: none applied across graphs; first layer queued here
    if (ggml_cuda_q8p_enabled()) {
        ggml_cuda_q8p_prepare(*cuda_ctx, cgraph);   // [INKDENSE Q8P] before any capture: repacks are synchronous
    }
    if (cuda_ctx->scratch_borrowed && !ggml_cuda_borrowed_plan_fits(*cuda_ctx, cgraph)) {
        GGML_LOG_ERROR("%s: graph does not fit borrowed CUDA scratch\n", __func__);
        return GGML_STATUS_ALLOC_FAILED;
    }

    // New graph eval: invalidate the shared-quantize, TQ pre-rotation and AI+ prep caches (see q8_cache,
    // tq_rot_cache and ai_prep_cache in common.cuh).
    cuda_ctx->graph_epoch++;

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    uint64_t graph_key = 0;

#ifdef USE_CUDA_GRAPH
    if (!cuda_ctx->scratch_borrowed && !ggml_cuda_graph_rows_reject(cgraph)) {   // a rejected batch runs eagerly, as when borrowed
        graph_key = ggml_cuda_graph_get_key(cgraph);

        ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->is_enabled()) {
            // GGML_CUDA_GRAPH_WARMUP=K (default 2 = as before): capture on the K-th call, after K-1 calls in a row
            // with no property change
            static const int warmup_calls = [] {
                const char * s = getenv("GGML_CUDA_GRAPH_WARMUP");
                const int k = s ? atoi(s) : 2;
                return k >= 2 ? k : 2;
            }();
            // [T5-IDLE] H6: O(1) uid fast-path skips the 4,500-node ggml_cuda_graph_check_compability walk
            // when this exact cgraph uid was already verified and captured into graph->instance with unchanged generations.
            // Kill switch: GGML_CUDA_GRAPH_UID_FAST=0
            static const bool uid_fast_env = [] {
                const char * e = getenv("GGML_CUDA_GRAPH_UID_FAST");
                return e == nullptr || atoi(e) != 0;
            }();
            if (uid_fast_env && graph->warmup_complete && graph->instance != nullptr &&
                    cgraph->uid != 0 && cgraph->uid == graph->uid &&
                    g_kv_stream_runtime_count.load(std::memory_order_acquire) == 0 &&
                    graph->moe_cache_generation == ggml_cuda_moe_cache_device_capture_generation(cuda_ctx->device) &&
                    (!ggml_cuda_lsa_j3_graphs() || graph->lsa_j3_generation == ggml_cuda_lsa_j3_generation())) {
                graph->recaptured_last = false;
                use_cuda_graph = true;
                cuda_graph_update_required = false;
            } else if (ggml_cuda_graph_check_compability(cgraph)) {
                const bool properties_changed = ggml_cuda_graph_update_required(cuda_ctx, cgraph);

                if (!graph->warmup_complete) {
                    // Warmup: need at least 2 calls with no property change on the 2nd call
                    graph->stable_calls = properties_changed ? 0 : graph->stable_calls + 1;
                    if (graph->stable_calls >= warmup_calls - 1) {
                        graph->warmup_complete = true;
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                        if (ggml_cuda_graph_log_on() && cgraph->n_nodes > 0) {
                            const ggml_tensor * f = cgraph->nodes[0];
                            const ggml_tensor * l = cgraph->nodes[cgraph->n_nodes - 1];
                            GGML_LOG_INFO("cuda_graph: capture key %016llx n_nodes %d rows %lld first %s %s [%lld,%lld,%lld,%lld]"
                                " last %s %s [%lld,%lld,%lld,%lld] cached %zu\n", (unsigned long long) graph_key, cgraph->n_nodes,
                                (long long) ggml_cuda_graph_batch_rows(cgraph), ggml_op_desc(f), f->name,
                                (long long) f->ne[0], (long long) f->ne[1], (long long) f->ne[2], (long long) f->ne[3],
                                ggml_op_desc(l), l->name,
                                (long long) l->ne[0], (long long) l->ne[1], (long long) l->ne[2], (long long) l->ne[3],
                                cuda_ctx->cuda_graphs.size());
                        }
                        if (ggml_cuda_graph_supersede_on() && cgraph->n_nodes > 0) {
                            graph->row_sig = ggml_cuda_graph_row_sig(cgraph);
                            const size_t n_gone = cuda_ctx->supersede_cuda_graphs(graph, graph->row_sig, ggml_cuda_graph_supersede_idle_us());
                            if (n_gone > 0 && ggml_cuda_graph_log_on()) {
                                GGML_LOG_INFO("cuda_graph: supersede key %016llx n_nodes %d rows %lld: %zu older graph(s) with the same row shape erased, cached %zu\n",
                                    (unsigned long long) graph_key, cgraph->n_nodes, (long long) ggml_cuda_graph_batch_rows(cgraph),
                                    n_gone, cuda_ctx->cuda_graphs.size());
                            }
                        }
                        use_cuda_graph = true;
                        cuda_graph_update_required = true;
                    }
                    // else: properties changed or first call - execute directly (use_cuda_graph stays false)
                } else {
                    // Post-warmup: normal CUDA graph operation
                    // [HOSTGAP08] GGML_CUDA_GRAPH_FAST_RECAPTURE (default 1, 0 = off): a warm graph whose properties changed
                    // (a decode shape after the KV view grew past a padding step) is re-captured at once and its instance
                    // updated, instead of one eager call and a capture on the next. The captured kernels are the ones the
                    // eager call would launch. A key that changes again on the very next call goes back to the warmup rule,
                    // so a shape that changes every call still runs eagerly.
                    static const bool fast_recapture = [] {
                        const char * e = getenv("GGML_CUDA_GRAPH_FAST_RECAPTURE");
                        return e == nullptr || atoi(e) != 0;
                    }();
                    // A new shape's first run may grow the pool; inside capture an out-of-memory retry (pool trim, sync,
                    // free) is not legal, so the fast path needs headroom (GGML_CUDA_GRAPH_FAST_RECAPTURE_MIN_FREE_MIB,
                    // default 256) and near-full cards keep the eager first run.
                    static const size_t fast_recapture_min_free = [] {
                        const char * e = getenv("GGML_CUDA_GRAPH_FAST_RECAPTURE_MIN_FREE_MIB");
                        return (size_t) (e ? std::max(0, atoi(e)) : 256) << 20;
                    }();
                    bool headroom = false;
                    if (properties_changed && fast_recapture && graph->instance != nullptr && !graph->recaptured_last) {
                        size_t free_b = 0, total_b = 0;
                        const cudaError_t err = ggml_cuda_mem_get_info_capped(&free_b, &total_b);
                        if (err != cudaSuccess) {
                            (void) cudaGetLastError();  // only this query's error
                        }
                        headroom = err == cudaSuccess && free_b >= fast_recapture_min_free;
                    }
                    if (headroom) {
                        graph->recaptured_last = true;
                        use_cuda_graph = true;
                        cuda_graph_update_required = true;
                    } else if (properties_changed) {
                        // Properties changed - reset warmup, execute directly until stable again
                        graph->warmup_complete = false;
                        graph->stable_calls    = 0;
                        graph->recaptured_last = false;
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    } else {
                        graph->recaptured_last = false;
                        use_cuda_graph = true;
                        cuda_graph_update_required = graph->instance == nullptr;
                    }
                }
            }
        }
    }
    // [GLCHUNK] a replayed graph that passed the chain check is captured once more, in chunks
    if (use_cuda_graph && !cuda_graph_update_required && ggml_cuda_graph_chunk_nodes() > 0) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->chunk_state == 1 && !graph->chunk_tried && graph->instance != nullptr &&
                cgraph->n_nodes > ggml_cuda_graph_chunk_first() + 32) {
            cuda_graph_update_required = true;
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

#if defined(GGML_USE_HIP)
        // RDNA2 (gfx1030) faults (GPF in libamdhip64) capturing in Relaxed mode when
        // driven from a worker thread; ThreadLocal capture avoids it. Other archs keep Relaxed.
        const hipStreamCaptureMode capture_mode =
            GGML_CUDA_CC_IS_RDNA2(ggml_cuda_info().devices[cuda_ctx->device].cc)
                ? hipStreamCaptureModeThreadLocal
                : hipStreamCaptureModeRelaxed;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), capture_mode));
#else
        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
#endif
    }

    cuda_ctx->i8qk_mask_graph = cgraph;
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);
    cuda_ctx->i8qk_mask_graph = nullptr;

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord((cudaEvent_t)event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), (cudaEvent_t)event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    const ggml_cuda_draft_graph_scope draft_scope(ggml_cuda_mmq_few_draft_scoped() && ggml_cuda_cgraph_is_draft(cgraph));

    const bool disable_fusion = ggml_cuda_fusion_disabled();

    if (!disable_fusion) {
        ggml_cuda_nemotron_ssm_prepare(cgraph, params);
    }

    if (!disable_fusion && (ggml_cuda_ai_mmv_group_on() || ggml_cuda_q8p_enabled())) {
        ggml_cuda_ai_mmv_group_optimize(cgraph);
    }

    auto add_alloc_deps = [&](size_t start, size_t last_node) {

        for (size_t i = start; i < last_node; ++i) {
            params->add_alloc_dep(params->user_data, cgraph->nodes[i], cgraph->nodes[last_node]);

            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (cgraph->nodes[i]->src[j]) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[j], cgraph->nodes[last_node]);
                }
            }
        }
    };

    // [VSHX] shared expert on the side stream: move its chains up (ahead of the fusion matchers, which then see the
    // final order); not combined with the generic concurrent streams of GGML_CUDA_GRAPH_OPT
    if ((ggml_cuda_shexp_side_enabled() || ggml_cuda_gdn_side_enabled()) &&
            !(getenv("GGML_CUDA_GRAPH_OPT") && atoi(getenv("GGML_CUDA_GRAPH_OPT")) == 1)) {
        if (ggml_cuda_shexp_side_enabled()) {
            ggml_cuda_shexp_side_optimize(cgraph, params);
            if (ggml_cuda_qkv_side_enabled()) {
                ggml_cuda_qkv_side_optimize(cgraph, params);
            }
        }
        if (ggml_cuda_gdn_side_enabled()) {
            ggml_cuda_gdn_side_optimize(cgraph, params);  // [GDNSIDE]
            if (ggml_cuda_gdn_rec_side_enabled()) {
                ggml_cuda_gdn_rec_side_mark(cgraph);      // [GDNREC]
            }
        }
    }
    if (ggml_cuda_gdn_rec_side_enabled() && !ggml_cuda_gdn_side_enabled()) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            GGML_LOG_WARN("%s: GGML_CUDA_GDN_REC_SIDE=1 ignored: needs GGML_CUDA_GDN_SIDE=1\n", __func__);
        }
    }

    // INKGLUE: keep the inputs of each fused glue run allocated until its output, so the output is not placed over
    // memory the fused kernel still reads (the eval-time matchers also refuse any overlap)
    if (!disable_fusion && ggml_cuda_inkglue_on("GGML_CUDA_INKGLUE_DEPS")) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            // [GFFN-P9] the fused GEMM reads only x, ids and the expert scale and writes only the SITU output: keep just
            // those alive (the whole-run deps would also hold the gate_up product, never written here, until the
            // output: 2F x n_used x T x 4 B more compute buffer)
            const int np9 = ggml_cuda_try_fuse_gffn_p9(nullptr, cgraph, i);
            if (np9 > 0) {
                ggml_tensor * gu = cgraph->nodes[i];
                ggml_tensor * out = cgraph->nodes[i + np9];
                params->add_alloc_dep(params->user_data, gu->src[1], out);
                params->add_alloc_dep(params->user_data, gu->src[2], out);
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 1]->src[0], out);   // RESHAPE of the scale
                i += np9;
                continue;
            }
            const int n = ggml_cuda_try_fuse_inkglue(nullptr, cgraph, i);
            if (n > 0) {
                add_alloc_deps(i, i + n);
                i += n;
            }
        }
    }

    if (!disable_fusion) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const int n = ggml_cuda_try_fuse_dspine(nullptr, cgraph, i);
            if (n > 0) {
                add_alloc_deps(i, i + n);
                i += n;
            }
        }
    }

    if (!disable_fusion) {
        // add alloc deps for performance positive fusions. This may increase the overall compute buffer size.
        // TODO: consolidate fusion paths in graph_optimize and graph_compute
        ggml_cuda_set_device(cuda_ctx->device);
        for (int i = 0; i + 5 < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_MUL_MAT_ID) {
                continue;
            }
            for (int j = i + 3; j + 2 < cgraph->n_nodes; ++j) {
                if (cgraph->nodes[j]->op == GGML_OP_MUL_MAT_ID && cgraph->nodes[j + 1]->op == GGML_OP_MUL_MAT_ID) {
                    break;
                }
                if (cgraph->nodes[j]->op != GGML_OP_MUL_MAT || !ggml_cuda_match_shared_expert(cgraph, i, j)) {
                    continue;
                }
                // Group both outputs before allocation so the shared result cannot alias intervening nodes.
                std::rotate(cgraph->nodes + i + 3, cgraph->nodes + j, cgraph->nodes + j + 3);
                ggml_tensor * up = cgraph->nodes[i + 2]->src[1];
                params->add_alloc_dep(params->user_data, up->src[1], cgraph->nodes[i + 5]);
                params->add_alloc_dep(params->user_data, up->src[2], cgraph->nodes[i + 5]);
                i += 5;
                break;
            }
        }
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (ggml_cuda_match_moe_bank_routing(cgraph, i)) {
                // A paired launch also writes the gate output while it reads the routing inputs.
                const bool pair = ggml_cuda_match_moe_bank_pair(cgraph, i);
                // A fused SwiGLU is written while the routing inputs and both projections are read, too.
                const bool glu = pair && ggml_cuda_match_moe_bank_pair_glu(cgraph, i);
                for (ggml_tensor * dst : { cgraph->nodes[i + 13], pair ? cgraph->nodes[i + 17] : nullptr,
                                           glu ? cgraph->nodes[i + 18] : nullptr }) {
                    if (!dst) { continue; }
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[0], dst);
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 2]->src[0], dst);
                    for (int k : { i + 10, i + 11, i + 14, i + 15 }) {
                        if (k >= i + 14 && !pair) { continue; }
                        for (int s = 0; s < 3; ++s) {
                            params->add_alloc_dep(params->user_data, cgraph->nodes[k]->src[s], dst);
                        }
                    }
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 9], dst);
                }
                if (pair) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 13], cgraph->nodes[i + 17]);
                }
                if (glu) {
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 13], cgraph->nodes[i + 18]);
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 17], cgraph->nodes[i + 18]);
                }
                i += glu ? 18 : pair ? 17 : 13;
                continue;
            }
            if (ggml_cuda_match_moe_bank_mixed(cgraph, i)) {
                // with the routed sum fused in, the inputs are read while the sum is written, too
                ggml_cuda_moe_weighted_reduction_match rm;
                const bool red = ggml_cuda_match_moe_bank_down_reduce(cgraph, i, rm);
                for (ggml_tensor * dst : { cgraph->nodes[i + 3], red ? cgraph->nodes[i + 8] : nullptr }) {
                    if (!dst) { continue; }
                    for (int k : { i, i + 1 }) {
                        for (int s = 0; s < 3; ++s) {
                            params->add_alloc_dep(params->user_data, cgraph->nodes[k]->src[s], dst);
                        }
                    }
                    params->add_alloc_dep(params->user_data, cgraph->nodes[i + 2]->src[1], dst);
                }
                i += 3;
                continue;
            }
            ggml_cuda_moe_bank_joint_match joint;
            if (ggml_cuda_match_moe_bank_joint(cgraph, i, joint)) {
                for (const ggml_tensor * src : { joint.hot, joint.cold, joint.hot_weights, joint.cold_weights }) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(src), joint.dst);
                }
                i += 6;
                continue;
            }
            // Keep the inputs of the fused gate/up/GLU MMQ kernel alive until the GLU so that they cannot alias its output (under op offload the weights are buffer copies).
            if (i + 2 < cgraph->n_nodes && cgraph->nodes[i + 2]->op == GGML_OP_GLU) {
                ggml_tensor * glu  = cgraph->nodes[i + 2];
                ggml_tensor * gate = glu->src[0];
                ggml_tensor * up   = glu->src[1];
                const bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1]) || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);
                // [OPT9] GGML_CUDA_AI_FUSE_GLU: the dense AI+ gate + up + GLU launch reads them while it writes the GLU too
                const bool ai4_glu = ok && ggml_cuda_ai_fuse_glu_enabled() && gate->op == GGML_OP_MUL_MAT &&
                                     up->op == GGML_OP_MUL_MAT && gate->src[0] != nullptr && up->src[0] != nullptr &&
                                     ggml_ai4_rate(gate->src[0]->type) != 0 && gate->src[0]->type == up->src[0]->type;
                if (ok && (ggml_cuda_mul_mat_q_fusion_matches(up, gate, glu, cuda_ctx->device) || ai4_glu)) {
                    add_alloc_deps(i, i + 2);
                    i += 2;
                    continue;
                }
            }
            // Same with the NVFP4 scales: MUL_MAT(gate), MUL(gate scale), MUL_MAT(up), MUL(up scale), GLU.
            if (i + 4 < cgraph->n_nodes && cgraph->nodes[i + 4]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 4];
                ggml_tensor * gate_scale = cgraph->nodes[i + 1];
                ggml_tensor * up_scale   = cgraph->nodes[i + 3];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 2], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_scale(gate_scale, cgraph->nodes[i]) && ggml_cuda_get_mul_mat_scale(up_scale, cgraph->nodes[i + 2])) {
                    add_alloc_deps(i, i + 4);
                    i += 4;
                    continue;
                }
            }
            // Same with per-expert NVFP4 scales: MUL_MAT_ID, RESHAPE, REPEAT, GET_ROWS, MUL for gate and for up, GLU.
            if (i + 10 < cgraph->n_nodes && cgraph->nodes[i + 10]->op == GGML_OP_GLU) {
                ggml_tensor * glu        = cgraph->nodes[i + 10];
                ggml_tensor * gate_scale = cgraph->nodes[i + 4];
                ggml_tensor * up_scale   = cgraph->nodes[i + 9];
                if (glu->src[0] == gate_scale && glu->src[1] == up_scale &&
                        ggml_cuda_mul_mat_q_fusion_matches(cgraph->nodes[i + 5], cgraph->nodes[i], glu, cuda_ctx->device, up_scale, gate_scale) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 1], cgraph->nodes[i + 2], cgraph->nodes[i + 3], gate_scale, cgraph->nodes[i]) &&
                        ggml_cuda_get_mul_mat_id_scale(cgraph->nodes[i + 6], cgraph->nodes[i + 7], cgraph->nodes[i + 8], up_scale, cgraph->nodes[i + 5])) {
                    add_alloc_deps(i, i + 10);
                    i += 10;
                    continue;
                }
            }

            ggml_cuda_moe_weighted_reduction_match match;
            if (ggml_cuda_match_moe_weighted_reduction(cgraph, i, match)) {
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.experts), match.dst);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.weights), match.dst);
                if (match.bank_ids) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(match.bank_ids), match.dst);
                }
                if (match.expert_scale != nullptr) {
                    params->add_alloc_dep(
                        params->user_data, const_cast<ggml_tensor *>(match.expert_scale), match.dst);
                }
                // [MOECOMBINE] the combine kernel reads these after the gate logit and the final add are allocated
                ggml_cuda_moe_combine_match combine;
                if (ggml_cuda_match_moe_combine(cgraph, i + match.node_count - 1, combine)) {
                    for (const ggml_tensor * t : { match.experts, match.weights, match.expert_scale,
                                                   (const ggml_tensor *) combine.gate_mm }) {
                        if (t != nullptr) {
                            params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(t), combine.add);
                        }
                    }
                }
                i += match.node_count - 1;
            }

            if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                    cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                ggml_cuda_topk_moe_args args;
                const bool              can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);
                std::vector<ggml_op>    ops;
                ops.reserve(13);  // max ops; avoids gcc -Wstringop-overflow false positive

                const ggml_tensor * node = cgraph->nodes[i];

                if (can_fuse) {
                    const ggml_tensor * logits  = node->src[0];
                    ggml_tensor *       weights = nullptr;
                    ggml_tensor *       ids     = nullptr;

                    if (!args.delayed_softmax) {
                        int out_nodes[2];  // nodes which can't be elided

                        if (args.sigmoid) {
                            ops.insert(ops.end(), { GGML_OP_UNARY });
                        } else if (args.sqrt_softplus) {
                            ops.insert(ops.end(), { GGML_OP_UNARY, GGML_OP_SQRT });
                        } else {
                            ops.insert(ops.end(), { GGML_OP_SOFT_MAX });
                        }
                        const int i_probs = i + (int) ops.size() - 1;  // last node of the gating activation

                        if (args.prob_bias) {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                    GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 4;
                        } else {
                            ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS });
                            out_nodes[0] = i_probs + 3;
                        }
                        ids = cgraph->nodes[out_nodes[0]];

                        if (args.norm) {
                            ops.insert(ops.end(),
                                       { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, args.norm_eps ? GGML_OP_SCALE : GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE });
                        }
                        if (args.scale) {
                            ops.insert(ops.end(), { GGML_OP_SCALE });
                        }

                        weights      = cgraph->nodes[i + ops.size() - 1];
                        out_nodes[1] = i + ops.size() - 1;

                        if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                ggml_cuda_should_use_topk_moe(node, logits, weights, ids)) {

                            add_alloc_deps(i, i + ops.size());
                            i += ops.size() - 1;
                        }
                    }
                }
            }
        }
    }

    // [HCPN] GGML_CUDA_HC_POST_NORM: keep the hc_post inputs allocated until the last fused node, so the norm output
    // and its BF16 copy cannot be placed over them (ggml_cuda_hc_post_norm_last; the fusion still refuses any overlap
    // at eval). This may increase the compute buffer size.
    if (!disable_fusion && ggml_cuda_hc_post_norm_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const int last = ggml_cuda_hc_post_norm_last(cgraph, i);
            if (last < 0) {
                continue;
            }
            ggml_tensor * hpost = cgraph->nodes[i];
            for (int s = 0; s < 3; ++s) {
                params->add_alloc_dep(params->user_data, hpost->src[s], cgraph->nodes[last]);
            }
            i = last;
        }
    }

    // [HCPD] GGML_CUDA_HC_POST_DOWN: the down kernel reads the hc_post inputs, so they stay allocated until it has run
    // (the down output could otherwise be placed over them; the fold still refuses any overlap at eval)
    if (!disable_fusion && ggml_cuda_hc_post_down_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const int c = ggml_cuda_hc_post_down_target(cgraph, i);
            if (c < 0) {
                continue;
            }
            ggml_tensor * hpost = cgraph->nodes[i];
            for (int s = 0; s < 3; ++s) {
                params->add_alloc_dep(params->user_data, hpost->src[s], cgraph->nodes[c]);
            }
        }
    }

    // [#87] a gated_delta_net that reads its state through s_copy reads the s_copy rows at its own position, not
    // at the GET_ROWS it replaces: keep them allocated until then (the eval-time plan re-checks with pointers and
    // falls back to the GET_ROWS when anything in between writes them)
    if (!disable_fusion && ggml_cuda_gdn_state_read_enabled()) {
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * G = ggml_cuda_gdn_state_read_source(cgraph, cgraph->nodes[i]);
            if (G == nullptr) {
                continue;
            }
            params->add_alloc_dep(params->user_data, G->src[1], cgraph->nodes[i]);
            if (G->src[0]->data == nullptr) {
                params->add_alloc_dep(params->user_data, G->src[0], cgraph->nodes[i]);
            }
        }
    }

    // [#110] a planned ssm_conv reads the CONCAT operands and the window row indices at its own position: keep them
    // allocated until its last fused node (the eval-time plan re-checks with pointers and falls back otherwise)
    if (!disable_fusion && ggml_cuda_conv_ring_any_enabled()) {
        ggml_cuda_conv_ring_match m;
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            if (cgraph->nodes[i]->op != GGML_OP_SSM_CONV || !ggml_cuda_conv_ring_match_at(cgraph, i, m)) {
                continue;
            }
            // the dep's position must not depend on the ubatch width: the scheduler places each dep right after its
            // `until`, and ggml-alloc compares a graph to the reserved one node by node, so a decode or draft-verify
            // graph whose deps sit at i+7 while the reserved prefill graph has them at m.last_idx fails that compare
            // and reallocates; on a pipelined multi-GPU split the re-reserve keeps only the current sizes, so every
            // later prefill ubatch (its KQ mask one ubatch wider) reallocates again, each with a full sync
            float eps;
            const bool fused = m.last_idx == i + 1 && ggml_cuda_gdn_conv_norm_match(cgraph, i, eps, /*any_width =*/ true);
            ggml_tensor * until = cgraph->nodes[fused ? i + 7 : m.last_idx];
            if (fused) {
                params->add_alloc_dep(params->user_data, cgraph->nodes[i]->src[1], until);
                params->add_alloc_dep(params->user_data, cgraph->nodes[i + 1], until);
            }
            params->add_alloc_dep(params->user_data, m.concat->src[0], until);
            params->add_alloc_dep(params->user_data, m.concat->src[1], until);
            for (int k = 0; k < m.n_win; ++k) {
                if (m.win[k].rows != nullptr) {
                    params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(m.win[k].rows), until);
                }
            }
        }
    }

#ifdef USE_CUDA_GRAPH
    // GGML_CUDA_GRAPH_MAX_ROWS: same rule as graph_compute, so a rejected batch makes no cache entry here either
    const bool use_cuda_graph = !ggml_cuda_graph_rows_reject(cgraph) &&
        ggml_cuda_graph_set_enabled(cuda_ctx, ggml_cuda_graph_get_key(cgraph));
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization || cuda_ctx->scratch_borrowed) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    // fork: weight decisions publish the layer masks before its first projection.
    // [CPYNODE] GDN state_dst writes cache rows through src[8]/src[9], invisible to concurrent-stream dependency analysis.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_moe_skipmass_supports(node) ||
                (node->op == GGML_OP_GATED_DELTA_NET && (node->src[8] != nullptr || node->src[9] != nullptr))) {
            return;
        }
    }

    if (!use_cuda_graph) {
        return;
    }

    ggml_cuda_set_device(cuda_ctx->device);

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

static std::string ggml_cuda_device_description(int device) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(device)));

    const ggml_cuda_device_info & info = ggml_cuda_info();
    std::string description = prop.name;
    if (info.device_count > info.physical_device_count) {
        description += " (dev p" + std::to_string(info.devices[device].physical_device) +
                       "/v" + std::to_string(info.devices[device].virtual_index) + ")";
    }
    return description;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    snprintf(description, description_size, "%s", ggml_cuda_device_description(device).c_str());
}

static int ggml_cuda_physical_device_share_count(int device) {
    const ggml_cuda_device_info & info = ggml_cuda_info();
    GGML_ASSERT(device >= 0 && device < info.device_count);
    return info.devices[device].physical_share_count;
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));
    ggml_cuda_vram_cap_adjust(ggml_cuda_get_physical_device(device), free, total);

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(device);
    *free  /= share_count;
    *total /= share_count;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (!ggml_cuda_register_host_enabled()) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = ggml_cuda_host_register(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (!ggml_cuda_register_host_enabled()) {
        return;
    }

    ggml_cuda_host_unregister(buffer);
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    cudaError_t err = cudaMemGetInfo(free, total);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_WARN("%s: cudaMemGetInfo failed (%s), returning 0/0\n", __func__, cudaGetErrorString(err));
        *free = 0;
        *total = 0;
        return;
    }

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__) && !defined(GGML_USE_HIP)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    // Check if UMA is explicitly enabled via environment variable
    bool is_uma = prop.integrated > 0 || ggml_cuda_unified_memory_enabled();

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__) && !defined(GGML_USE_HIP)

    ggml_cuda_vram_cap_adjust(ggml_cuda_get_physical_device(ctx->device), free, total);

    // virtual devices sharing one physical GPU share its memory pool; split it between them
    const int share_count = ggml_cuda_physical_device_share_count(ctx->device);
    *free  /= share_count;
    *total /= share_count;
}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *) dev->context;

    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ggml_cuda_get_physical_device(ctx->device)));

    return prop.integrated
        ? GGML_BACKEND_DEVICE_TYPE_IGPU
        : GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    const bool host_buffer = !ggml_cuda_pinned_memory_disabled();
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ props->type != GGML_BACKEND_DEVICE_TYPE_IGPU,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    if (ggml_cuda_moe_skipmass_supports(op)) { return true; }
    if (ggml_cuda_moe_cache_device_supports(op, dev_ctx->device)) {
        return true;
    }
    bool uses_streamed_kv = false;

    // A source in pinned host memory is addressable but only at PCIe speed, measured here at
    // 26 GB/s against roughly 1 TB/s from VRAM. That is affordable for a gather, which touches a
    // few rows, and ruinous for anything that streams a whole tensor. Admit only the gather and
    // let the scheduler keep the rest on the CPU, so enabling host weights cannot accidentally
    // drag a matmul across the bus.
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const ggml_tensor * src = op->src[i];
        if (src != nullptr && src->buffer != nullptr && ggml_backend_buft_is_cuda_host(src->buffer->buft)) {
            if (op->op == GGML_OP_GET_ROWS) {
                continue;
            }
            // SET_ROWS reads its destination-row indices (src[1]) once per row: a few KiB at
            // most, not a streamed tensor. Block KV streaming builds that index in pinned host
            // memory so the copy engine can consume it, so rejecting it here would push every
            // streamed KV write to the CPU. The value and destination sources are not admitted.
            if (op->op == GGML_OP_SET_ROWS && i == 1) {
                continue;
            }
            // A MoE expert stack is the one weight that is not really streamed: a token routes to
            // a handful of experts out of hundreds, so the traffic is per-expert rather than the
            // whole tensor. That is what makes it a candidate for living in host memory with only
            // the hot experts cached in VRAM. Admitted only for the TQ expert path, which
            // addresses experts through a table and so can be pointed at either place, and only
            // when explicitly opted in.
            if (op->op == GGML_OP_MUL_MAT_ID && i == 0 &&
                (src->type == GGML_TYPE_TQ3_1S || src->type == GGML_TYPE_TQ4_1S) &&
                ggml_cuda_moe_host_experts_enabled()) {
                continue;
            }
            return false;
        }
    }

    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const auto * src = op->src[i];
        if (src && src->buffer && ggml_backend_buft_is_cuda_qsa_raw_host(src->buffer->buft) &&
            (src->buffer->buft->device != dev || !(ggml_op_is_empty(op->op) ||
             (i == 0 && (op->op == GGML_OP_GET_ROWS || op->op == GGML_OP_SET_ROWS))))) {
            return false; // never stream the mapped history: only named rows cross the bus
        }
        if (src && src->buffer && ggml_cuda_qsa_resident_is_buft(src->buffer->buft)) {
            if (src->buffer->buft->device != dev ||
                !((op->op == GGML_OP_FLASH_ATTN_EXT && i == 5) || op->op == GGML_OP_SJKVARN_SEAL ||
                  (op->op == GGML_OP_LSA_PREFETCH && i == 1))) { // LLAMA_LSA_J3: the slot map of the target body
                return false;
            }
        }
    }

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
        if (op->src[i] && op->src[i]->buffer &&
            ggml_backend_buft_is_cuda_kv_stream(op->src[i]->buffer->buft)) {
            if (op->src[i]->buffer->buft->device != dev) {
                return false;
            }
            uses_streamed_kv = true;
        }
    }

    if (uses_streamed_kv && op->op != GGML_OP_SET_ROWS && op->op != GGML_OP_FLASH_ATTN_EXT) {
        return false;
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    if (op->src[0]->type == GGML_TYPE_BF16 && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
                        return false;
                    }
                    return op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    if (op->src[0]->type == GGML_TYPE_BF16 &&
                            (ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI || ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_CLAMP)) {
                        return false;
                    }
                    if (op->src[0]->type == GGML_TYPE_F16 && ggml_get_glu_op(op) == GGML_GLU_OP_SWIGLU_OAI) {
                        return false;
                    }
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
                if (a->nb[0] != ggml_element_size(a) || b->nb[0] != ggml_element_size(b)) {
                    return false; // TODO this could in principle be implemented though currently there is no use case.
                }
                const bool is_hadamard = op->op == GGML_OP_MUL_MAT &&
                    ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD;
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16 &&
                    !(is_hadamard && a->type == GGML_TYPE_F32)) {
                    return false;
                }
                if (a->type == GGML_TYPE_AIF25_U || a->type == GGML_TYPE_AIF25_U2 || a->type == GGML_TYPE_AIF175_U2 || a->type == GGML_TYPE_AIF25_U2_512) {
                    const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
                        (ggml_cuda_aif25_supported(op) || ggml_cuda_aif_rows_supported(op));
                }
                if (ggml_ai4_rate(a->type) != 0) {
                    return ggml_cuda_ai4_supported(op);
                }
                if (ggml_ait_rate(a->type) != 0) {
                    return ggml_cuda_ait_supported(op);
                }
                if (ggml_exl3_bits(a->type) != 0) {
                    // EXL3: 2-D weights, f32 contiguous activations/output, no MoE
                    return op->op == GGML_OP_MUL_MAT && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32
                        && a->ne[2] == 1 && a->ne[3] == 1 && a->ne[0] % 16 == 0 && a->ne[1] % 16 == 0
                        && ggml_is_contiguous(b) && ggml_is_contiguous(op);
                }
                if (a->type == GGML_TYPE_Q8_CR || a->type == GGML_TYPE_Q5_CR || a->type == GGML_TYPE_Q6_CR) {
#ifdef GGML_USE_MUSA
                    return false;
#endif
                    if (op->op != GGML_OP_MUL_MAT) {
                        return false; // MoE experts are never quantized to CR types
                    }
                    return b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32
                        && ggml_is_contiguous(b) && ggml_is_contiguous(op)
                        && b->ne[0] % QK8_CR == 0;
                }
                const int cc_dev = ggml_cuda_info().devices[dev_ctx->device].cc;
                const bool f32_src1_ok = GGML_CUDA_CC_IS_NVIDIA(cc_dev) && cc_dev < GGML_CUDA_CC_AMPERE;
                const enum ggml_prec prec_src1 = ggml_prec_get_src(op, 1);
                const bool fp8_id_mmvf = op->op == GGML_OP_MUL_MAT_ID &&
                    a->type == GGML_TYPE_F8_E4M3 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                    ggml_cuda_should_use_mmvf(a, cc_dev, ggml_cuda_info().devices[dev_ctx->device].warp_size, b->ne[2]);
                if (prec_src1 == GGML_PREC_F32 && !fp8_id_mmvf && (op->op == GGML_OP_MUL_MAT_ID || !f32_src1_ok || a->type != GGML_TYPE_F32)) {
                    return false;
                }
                if (prec_src1 == GGML_PREC_BF16 && (op->op == GGML_OP_MUL_MAT_ID || a->type != GGML_TYPE_F32)) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PQ2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_TQ4_1S:
                    case GGML_TYPE_TQ3_1S:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_PQ2_0:
                    case GGML_TYPE_PTQ1_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_F8_E4M3:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_TQ4_1S:
                    case GGML_TYPE_TQ3_1S:
                        return true;
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_MXFP4:
                        // 32-value sub-blocks, the row size does not guarantee
                        // the QK_K super-blocks the get_rows kernel iterates on
                        return op->src[0]->ne[0] % QK_K == 0;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
        case GGML_OP_SET_ROWS:
            {
                if (ggml_cuda_set_rows_is_sj_kvarn_rot(op)) {  // SJ-KVaRN fused write rotation (#139)
                    const int64_t group = ggml_get_op_params_i32(op, 1) == GGML_SET_ROWS_SJKVARN_ROT256 ? 256 : 128;
                    return op->type == GGML_TYPE_TQ6_0 && op->src[0]->type == GGML_TYPE_F32 && op->src[0]->ne[0] % group == 0 &&
                           (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
                }
                // turbo types require head_dim divisible by appropriate group size
                if ((op->type == GGML_TYPE_TURBO3_0 || op->type == GGML_TYPE_TURBO2_0) && op->src[0]->ne[0] % 64 != 0) {
                    return false;
                }
                // turbo4, tq6 and tq5 block size is 128, so head_dim must be divisible by 128
                if ((op->type == GGML_TYPE_TURBO4_0 || op->type == GGML_TYPE_TQ5_0 || op->type == GGML_TYPE_TQ6_0) && op->src[0]->ne[0] % 128 != 0) {
                    return false;
                }
                return (
                           (
                               (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_F8_E4M3 ||
                               op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                               op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                               op->type == GGML_TYPE_TURBO3_0 || op->type == GGML_TYPE_TURBO2_0 || op->type == GGML_TYPE_TURBO4_0 ||
                               op->type == GGML_TYPE_TQ5_0 || op->type == GGML_TYPE_TQ6_0) &&
                               op->src[0]->type == GGML_TYPE_F32
                           ) || (
                               op->type == GGML_TYPE_F16 && op->src[0]->type == GGML_TYPE_F16
                           )
                       ) &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            }
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            }
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    src1_type == GGML_TYPE_F8_E4M3) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F8_E4M3 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_TQ6_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_TQ5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            }
        case GGML_OP_DUP:
                return true;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            return true;
        case GGML_OP_REPEAT:
            {
                // the CUDA REPEAT path only implements F32/F16; other types assert at runtime
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16;
            }
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                const int32_t dim = op->op_params[0];
                return src0_type == src1_type &&
                       src0_type == op->type &&
                       (
                           (
                               ggml_is_quantized(src0_type) &&
                               (
                                   (
                                       dim == 3 &&
                                       ggml_is_contiguous(op->src[0]) &&
                                       ggml_is_contiguous(op->src[1])
                                   ) || (
                                       dim != 3 &&
                                       ggml_is_contiguous_to_3(op->src[0]) &&
                                       ggml_is_contiguous_to_3(op->src[1])
                                   )
                               ) &&
                               op->src[0]->ne[0] % ggml_blck_size(src0_type) == 0 &&
                               op->src[1]->ne[0] % ggml_blck_size(src0_type) == 0
                           ) || (
                               !ggml_is_quantized(src0_type) &&
                               ggml_blck_size(src0_type) == 1 &&
                               (
                                   ggml_type_size(src0_type) == 1 ||
                                   ggml_type_size(src0_type) == 2 ||
                                   ggml_type_size(src0_type) == 4 ||
                                   ggml_type_size(src0_type) == 8
                               )
                           )
                       );
            }
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_COL2IM_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                return (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16 || src0_type == GGML_TYPE_BF16) &&
                    op->type == src0_type &&
                    ggml_is_contiguous(op->src[0]) &&
                    ggml_is_contiguous(op);
            }
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD_ID:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_TURBO_WHT:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] % 32 == 0;  // supports 32, 64, and 128 WHT groups
        case GGML_OP_SCALE:
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_BF16) && op->type == op->src[0]->type &&
                   ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_CLAMP:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            if (op->src[0]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
                return op->src[0]->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                    (op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_F32);
            }
            return (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) &&
                   (op->type         == GGML_TYPE_F32 || op->type         == GGML_TYPE_F16);
        case GGML_OP_SSM_SCAN: {
            const int32_t K = ggml_get_op_params_i32(op, 0);

            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && d_head % 16 == 0)
                const int64_t d_state = op->src[0]->ne[0];
                return (d_state == 64 || d_state == 96 || d_state == 128 || d_state == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                if (K > 1) {
                    return false;
                }

                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]));
        case GGML_OP_CONV_3D:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) && ggml_is_contiguous(op);
        case GGML_OP_CONV_2D_DW:
            return (op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32) &&
                   op->src[1]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguously_allocated(op->src[0]);
        case GGML_OP_TOP_K:
            return op->src[0]->ne[0] <= INT_MAX;
        case GGML_OP_ARGSORT:
#ifndef GGML_CUDA_USE_CUB
            {
                // bitonic path: the padded row must fit in shared memory
                int64_t ncols_pad = 1;
                while (ncols_pad < op->src[0]->ne[0]) {
                    ncols_pad *= 2;
                }
                return ncols_pad * sizeof(int) <= ggml_cuda_info().devices[dev_ctx->device].smpb;
            }
#else
            return op->src[0]->ne[0] <= INT_MAX;
#endif
        case GGML_OP_SUM_ROWS:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_MEAN:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            // emit_mode==0 (full snapshots) and emit_mode 1/2 (replay ingredients, compact in 2)
            // implemented; upstream #29193 enabled the op on MUSA as well.
            return true;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_DOWN:
            return ggml_cuda_dsv4_hc_down_supported(op);
        case GGML_OP_DSV4_HC_UP:
            return ggml_cuda_dsv4_hc_up_supported(op);
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_SJKVARN_SEAL:
            return ggml_cuda_sj_kvarn_seal_supported(op);
        case GGML_OP_LSA_BLOCK_SELECT:
            return ggml_cuda_lsa_block_select_supported(op);
        case GGML_OP_LSA_COMP_MERGE:
            return ggml_cuda_lsa_comp_merge_supported(op);
        case GGML_OP_LSA_UNIT_LSE:
            return ggml_cuda_lsa_unit_lse_supported(op);
        case GGML_OP_LSA_R2_MASS:
            return ggml_cuda_lsa_r2_mass_supported(op, dev_ctx->device);
        case GGML_OP_DEPTH_MIX:
            return ggml_cuda_depth_mix_supported(op);
        case GGML_OP_LOOP_GATE:
            return ggml_cuda_loop_gate_op_supported(op);
        case GGML_OP_LSA_PREFETCH:
            return true;
        case GGML_OP_MOE_OG_SLOTS:
            return ggml_cuda_moe_og_supported(op);
        case GGML_OP_FLASH_ATTN_EXT:
            // kv_rows: src[9] here (upstream uses src[5], taken by SJ-KVaRN). Only the generic MMA f16 route reads it:
            // refuse it with TurboQuant/TQ K/V, SJ-KVaRN (src[6]), QSA selected rows (src[8]) and kv-stream K/V buffers.
            if (ggml_flash_attn_ext_get_kv_rows(op) != nullptr) {
                auto kv_rows_turbo = [](ggml_type t) {
                    return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0 ||
                           t == GGML_TYPE_TQ5_0    || t == GGML_TYPE_TQ6_0;
                };
                if (kv_rows_turbo(op->src[1]->type) || kv_rows_turbo(op->src[2]->type) ||
                        op->src[6] != nullptr || op->src[8] != nullptr || uses_streamed_kv) {
                    return false;
                }
            }
            if (op->src[3] && op->src[3]->type == GGML_TYPE_I64) {
                return !uses_streamed_kv && ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
            }
            if (uses_streamed_kv) {
                return ggml_cuda_kv_stream_fattn_fits(op);
            }
            if (op->src[5] && op->src[5]->buffer && ggml_cuda_qsa_resident_is_buft(op->src[5]->buffer->buft) &&
                    !ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op)) {
                // a resident (pinned-master) body the card can not read here: the scheduler would run this attention on
                // the CPU, copying the body every step; say so once instead of failing silently slow
                static bool warned = false;
                if (!warned) {
                    warned = true;
                    GGML_LOG_WARN("%s: %s on a resident KV body is not supported by CUDA (rows %lld, LSA blocks %d); it will run on the CPU\n",
                        __func__, op->name, (long long) op->src[0]->ne[1], ggml_flash_attn_ext_get_lsa_block(op));
                }
                return false;
            }
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;
        case GGML_OP_FILL:
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                op->type == GGML_TYPE_I32 || (op->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(op));
        case GGML_OP_LIGHTNING_INDEXER:
            return ggml_cuda_lightning_indexer_supported(dev_ctx->device, op);
        case GGML_OP_TOP_K_MASK:
            return op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32;

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;

    // Pinned host memory is device-addressable under unified addressing, so a discrete GPU can read
    // a weight in place instead of needing it copied in. That is a poor trade for anything streamed:
    // an expert matmul reads its weights at PCIe speed, measured 26 GB/s here against roughly 1 TB/s
    // from VRAM. It is a good trade for a large tensor that is only gathered from. The per-layer
    // n-gram table in qwen4exp is the motivating case: 25.6 GB of which a token reads about 1.25 KB,
    // measured at 2.6 us per token from host memory against 1.9 us from VRAM.
    //
    // Off by default, because otherwise the scheduler is free to place any weight here, including
    // the ones that would be ruinous. Select tensors deliberately with --override-tensor.
    return (ggml_backend_buft_is_cuda(buft) && buft->device == dev)
        || (ggml_backend_buft_is_cuda_kv_stream(buft) && buft->device == dev)
        || (ggml_cuda_qsa_resident_is_buft(buft) && buft->device == dev)
        || (ggml_backend_buft_is_cuda_qsa_raw_host(buft) && buft->device == dev)
        || ((integrated || ggml_cuda_host_weights_enabled()) && ggml_backend_buft_is_cuda_host(buft));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED(dev);
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreate(&event));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

int64_t ggml_backend_cuda_fusion_count(ggml_backend_t backend, const char * name) {
    if (!ggml_backend_is_cuda(backend) || name == nullptr) {
        return -1;
    }
    const ggml_backend_cuda_context * ctx = (const ggml_backend_cuda_context *) backend->context;
    if (strcmp(name, "autofuse") == 0) {
        return ctx->fusion_stats.autofuse;
    }
    if (strcmp(name, "elem_chain") == 0) {
        return ctx->fusion_stats.elem_chain;
    }
    if (strcmp(name, "q8_cache_hits") == 0) {
        return ctx->fusion_stats.q8_cache_hits;
    }
    if (strcmp(name, "ai_prep_runs") == 0) {
        return ctx->fusion_stats.ai_prep_runs;
    }
    if (strcmp(name, "ai_prep_hits") == 0) {
        return ctx->fusion_stats.ai_prep_hits;
    }
    if (strcmp(name, "ai_fuse_norm_q") == 0) {
        return ctx->fusion_stats.ai_fuse_norm_q;
    }
    if (strcmp(name, "ai_fuse_glu_q") == 0) {
        return ctx->fusion_stats.ai_fuse_glu_q;
    }
    if (strcmp(name, "ai_fuse_dense_glu") == 0) {
        return ctx->fusion_stats.ai_fuse_dense_glu;
    }
    if (strcmp(name, "ai_fuse_dense_glu_q8") == 0) {
        return ctx->fusion_stats.ai_fuse_dense_glu_q8;
    }
    if (strcmp(name, "ai_mmv_group_spec") == 0) {
        return ctx->fusion_stats.ai_mmv_group_spec;
    }
    if (strcmp(name, "cuda_graph_replays") == 0) {
        return ctx->fusion_stats.cuda_graph_replays;
    }
    if (strcmp(name, "moe_onechain_fill") == 0) {
        return ctx->fusion_stats.moe_onechain_fill;
    }
    if (strcmp(name, "mmq_route_skip") == 0) {
        return ctx->fusion_stats.mmq_route_skip;
    }
    if (strcmp(name, "mmq_prefill") == 0) {
        return ctx->fusion_stats.mmq_prefill;
    }
    if (strcmp(name, "mmq_prefill_q8") == 0) {
        return ctx->fusion_stats.mmq_prefill_q8;
    }
    if (strcmp(name, "mmq_prefill_q8_hits") == 0) {
        return ctx->fusion_stats.mmq_prefill_q8_hits;
    }
    if (strcmp(name, "fused_add") == 0) {
        return ctx->fusion_stats.fused_add;
    }
    if (strcmp(name, "fused_mul") == 0) {
        return ctx->fusion_stats.fused_mul;
    }
    if (strcmp(name, "mul_mat_bias") == 0) {
        return ctx->fusion_stats.mul_mat_bias;
    }
    if (strcmp(name, "mul_mat_glu") == 0) {
        return ctx->fusion_stats.mul_mat_glu;
    }
    if (strcmp(name, "mmq_pair") == 0) {
        return ctx->fusion_stats.mmq_pair;
    }
    if (strcmp(name, "sj_compact") == 0) {
        return ctx->fusion_stats.sj_compact;
    }
    if (strcmp(name, "sj_mask_kq") == 0) {
        return ctx->fusion_stats.sj_mask_kq;
    }
    if (strcmp(name, "mmf_split") == 0) {
        return ctx->fusion_stats.mmf_split;
    }
    if (strcmp(name, "norm_pair_concat") == 0) {
        return ctx->fusion_stats.norm_pair_concat;
    }
    if (strcmp(name, "norm_mrope") == 0) {
        return ggml_cuda_norm_mrope_count();
    }
    if (strcmp(name, "gdn_state_read") == 0) {
        return ctx->fusion_stats.gdn_state_read;
    }
    if (strcmp(name, "frows") == 0) {
        return ggml_cuda_frows_count;
    }
    if (strcmp(name, "frows_bf16_f32_order") == 0) {
        return ggml_cuda_frows_bf16_f32_order_count;
    }
    if (strcmp(name, "kqrows") == 0) {
        extern int64_t ggml_cuda_kqrows_count; // mmvq-kqrows.cu
        return ggml_cuda_kqrows_count;
    }
    if (strcmp(name, "gdn_khshare") == 0) {
        extern int64_t ggml_cuda_gdn_khshare_count; // gated_delta_net.cu (#199)
        return ggml_cuda_gdn_khshare_count;
    }
    if (strcmp(name, "nk_nvfp4_tc") == 0) {
        return ggml_cuda_nk_nvfp4_tc_count();
    }
    if (strcmp(name, "gffn_p9") == 0) {
        return ggml_cuda_gffn_p9_count();
    }
    if (strcmp(name, "nk_q8_0_tc") == 0) {
        return ggml_cuda_nk_q8_0_tc_count();
    }
    if (strcmp(name, "nk_dev_mask") == 0) {
        return ggml_cuda_nk_dev_mask_count();
    }
    if (strcmp(name, "nk_dspark_head") == 0) {
        return ggml_cuda_nk_dspark_head_count();
    }
    if (strcmp(name, "nk_dense_tc") == 0) {
        return ggml_cuda_nk_dense_tc_count();
    }
    if (strcmp(name, "nk_dense_tc_head_grid") == 0) {
        return ggml_cuda_nk_dense_tc_head_grid_count();
    }
    if (strcmp(name, "nk_dense_tc_head_tc") == 0) {
        return ggml_cuda_nk_dense_tc_head_tc_count();
    }
    if (strcmp(name, "nk_dense_tc_dense") == 0) {
        return ggml_cuda_nk_dense_tc_dense_count();
    }
    if (strcmp(name, "dspine_fuse") == 0) {
        return ggml_cuda_dspine_fuse_count;
    }
    if (strcmp(name, "mmq_few") == 0) {
        return ggml_cuda_mmq_few_count.load(std::memory_order_relaxed);
    }
    if (strcmp(name, "mmq_exact") == 0) {
        return ggml_cuda_mmq_exact_count.load(std::memory_order_relaxed);
    }
    if (strcmp(name, "conv_ring") == 0) {
        return ctx->fusion_stats.conv_ring;
    }
    if (strcmp(name, "nemotron_ssm") == 0) {
        return ctx->fusion_stats.nemotron_ssm;
    }
    if (strcmp(name, "nemotron_moe") == 0) {
        return ctx->fusion_stats.nemotron_moe;
    }
    if (strcmp(name, "moe_bank_mixed_reduce") == 0) {
        return ctx->fusion_stats.moe_bank_mixed_reduce;
    }
    if (strcmp(name, "moe_bank_down_reduce") == 0) {
        return ctx->fusion_stats.moe_bank_down_reduce;
    }
    if (strcmp(name, "moe_bank_routing") == 0) {
        return ctx->fusion_stats.moe_bank_routing;
    }
    if (strcmp(name, "moe_bank_pair") == 0) {
        return ctx->fusion_stats.moe_bank_pair;
    }
    if (strcmp(name, "moe_bank_pair_glu") == 0) {
        return ctx->fusion_stats.moe_bank_pair_glu;
    }
    if (strcmp(name, "moe_bank_mixed") == 0) {
        return ctx->fusion_stats.moe_bank_mixed;
    }
    if (strcmp(name, "add_rms") == 0) {
        return ctx->fusion_stats.add_rms;
    }
    if (strcmp(name, "add_rms_q8") == 0) {
        return ctx->fusion_stats.add_rms_q8;
    }
    if (strcmp(name, "exl3_ffn_bridge") == 0) {
        return ctx->fusion_stats.exl3_ffn_bridge;
    }
    if (strcmp(name, "exl3_fold_norm") == 0) {
        return ctx->fusion_stats.exl3_fold_norm;
    }
    if (strcmp(name, "exl3_fold_add") == 0) {
        return ctx->fusion_stats.exl3_fold_add;
    }
    if (strcmp(name, "exl3_fold_gu") == 0) {
        return ctx->fusion_stats.exl3_fold_gu;
    }
    // [HCPN] process-wide counts (not per context)
    if (strcmp(name, "hc_post_norm") == 0) {
        return g_hc_post_norm_count.load();
    }
    if (strcmp(name, "hc_pre_xn") == 0) {
        return g_hc_pre_xn_count.load();
    }
    if (strcmp(name, "hc_post_cpy") == 0) {
        return g_hc_post_cpy_count.load();
    }
    if (strcmp(name, "hc_gate_pre") == 0) {
        return g_hc_gate_pre_count.load();
    }
    if (strcmp(name, "hc_gate_pre_xn") == 0) {
        return g_hc_gate_pre_xn_count.load();
    }
    if (strcmp(name, "prefill_glu_actq") == 0) {
        return ctx->fusion_stats.prefill_glu_actq;
    }
    if (strcmp(name, "prefill_norm_actq") == 0) {
        return ctx->fusion_stats.prefill_norm_actq;
    }
    if (strcmp(name, "prefill_mix_actq") == 0) {
        return ctx->fusion_stats.prefill_mix_actq;
    }
    if (strcmp(name, "prefill_actq_hits") == 0) {
        return ctx->fusion_stats.prefill_actq_hits;
    }
    if (strcmp(name, "nk_pf_mm") == 0) {
        return ggml_cuda_nk_pf_mm_count();
    }
    if (strcmp(name, "ink_kvstore") == 0) {
        return g_fuse_kvstore_count.load();
    }
    if (strcmp(name, "ink_dyn") == 0) {
        return g_ink_fire_dyn.load();
    }
    if (strcmp(name, "ink_dyn_mu") == 0) {
        return g_ink_fire_dyn_mu.load();
    }
    if (strcmp(name, "head_topk") == 0) {
        return ggml_cuda_head_topk_count();
    }
    if (strcmp(name, "wide_verify_append") == 0) {
        return g_fuse_wide_verify_append_count.load();
    }
    return -1;
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_FA_QUANTS
        features.push_back({ "FA_QUANTS", GGML_CUDA_FA_QUANTS });
    #endif

    {
        const auto & info = ggml_cuda_info();
        bool has_fp8 = false;
        bool has_fp4 = false;
        for (int id = 0; id < info.device_count; ++id) {
            has_fp8 |= fp8_mma_hardware_available(info.devices[id].cc);
            has_fp4 |= blackwell_mma_available(info.devices[id].cc);
            if (has_fp8 && has_fp4) {
                break;
            }
        }
        if (has_fp8) {
            features.push_back({ "NATIVE_FP8", "1"});
        }
        if (has_fp4) {
            features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

static void * ggml_backend_cuda_kv_stream_runtime_new_for_device_impl(
        ggml_backend_dev_t dev,
        ggml_backend_cuda_phase_arena_t phase_arena,
        size_t pool_bytes,
        size_t maximum_pool_bytes,
        size_t page_bytes,
        size_t conversion_bytes,
        uint32_t resident_layer_count) {
    if (dev == nullptr || dev->iface.get_name != ggml_backend_cuda_device_get_name) {
        return nullptr;
    }
    auto * dev_ctx = static_cast<ggml_backend_cuda_device_context *>(dev->context);
    if (page_bytes == 0 || conversion_bytes > pool_bytes) {
        return nullptr;
    }
    const size_t staging_pool_bytes = pool_bytes - conversion_bytes;
    if (staging_pool_bytes/page_bytes <= resident_layer_count) {
        return nullptr;
    }
    const size_t pool_pages = staging_pool_bytes/page_bytes;
    size_t minimum_slots = std::min<size_t>(
        8, pool_pages - resident_layer_count);
    // Diagnostic override for reproducible resident:ring sweeps. The
    // llama-layer controller treats its presence as a fixed boundary.
    if (const char * fixed_slots = getenv("GGML_CUDA_KV_STREAM_FIXED_RING_SLOTS")) {
        char * end = nullptr;
        const unsigned long requested = strtoul(fixed_slots, &end, 10);
        if (end == fixed_slots || *end != 0 || requested == 0 || requested >= pool_pages) {
            GGML_LOG_ERROR("%s: invalid GGML_CUDA_KV_STREAM_FIXED_RING_SLOTS=%s for %zu pool pages\n",
                    __func__, fixed_slots, pool_pages);
            return nullptr;
        }
        minimum_slots = size_t(requested);
    }
    const size_t resident_pages_per_layer =
        (pool_pages - minimum_slots)/resident_layer_count;
    const size_t stage_slots_wide =
        pool_pages - resident_pages_per_layer*resident_layer_count;
    if (stage_slots_wide == 0 || stage_slots_wide > UINT32_MAX) {
        return nullptr;
    }

    ggml_backend_cuda_kv_stream_params params{};
    params.device               = dev_ctx->device;
    params.stage_bytes          = page_bytes;
    params.stage_slots          = uint32_t(stage_slots_wide);
    params.pool_bytes           = pool_bytes;
    params.resident_layer_count = resident_layer_count;
    params.page_tokens          = 256;
    params.conversion_bytes     = conversion_bytes;
    return phase_arena == nullptr ?
        ggml_backend_cuda_kv_stream_runtime_new(params) :
        ggml_backend_cuda_kv_stream_runtime_new_in_phase_arena(
            phase_arena, maximum_pool_bytes, params);
}

static bool ggml_backend_cuda_share_pool(ggml_backend_t dst, ggml_backend_t src);

static bool ggml_backend_cuda_dspark_head_run(
        ggml_backend_t backend,
        bool use_nk,
        const ggml_tensor * fold_w,
        const ggml_tensor * latent,
        const ggml_tensor * fold_bias,
        const ggml_tensor * base,
        const ggml_tensor * ids,
        const ggml_tensor * noise,
        ggml_tensor       * cand_out,
        ggml_tensor       * vals_out,
        ggml_tensor       * prev_out,
        int64_t             n_eval,
        int                 sk,
        float               softcap,
        float               inv_temp,
        int                 ntiles_override) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    if (use_nk) {
        return ggml_cuda_nk_dspark_head_launch(*ctx, fold_w, latent, fold_bias, base, ids, noise,
            cand_out, vals_out, prev_out, n_eval, sk, softcap, inv_temp, ntiles_override);
    }
    return ggml_cuda_dspark_head_launch_base(*ctx, fold_w, latent, fold_bias, base, ids, noise,
        cand_out, vals_out, prev_out, n_eval, sk, softcap, inv_temp);
}

// test-backend-ops helper for GGML_TEST_NK_DENSE_TC=1 (single MUL_MAT: NK_DENSE_TC vs base q8a16)
static bool ggml_backend_cuda_nk_dense_tc_run(
        ggml_backend_t      backend,
        bool                use_nk,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    if (use_nk) {
        return ggml_cuda_nk_dense_tc_mul_mat(*ctx, src0, src1, dst, true, -1, false);
    }
    return ggml_cuda_q8a16_mul_mat(*ctx, src0, src1, dst);
}

// test-backend-ops helper with explicit path_override (-1=env, 0=auto, 1=tc, 2=grid) and respect_mint
// (falls back cleanly to base q8a16 when NK declines, e.g. T<MINT on head).
static bool ggml_backend_cuda_nk_dense_tc_run_ex(
        ggml_backend_t      backend,
        bool                use_nk,
        int                 path_override,
        bool                respect_mint,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor       * dst) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    if (use_nk) {
        if (ggml_cuda_nk_dense_tc_mul_mat(*ctx, src0, src1, dst, true, path_override, respect_mint)) {
            return true;
        }
        if (respect_mint) {
            return ggml_cuda_q8a16_mul_mat(*ctx, src0, src1, dst);
        }
        return false;
    }
    return ggml_cuda_q8a16_mul_mat(*ctx, src0, src1, dst);
}

// test-backend-ops helper for GGML_TEST_NK_DENSE_TC=1 (grouped QKV: NK_DENSE_TC vs base q8a16)
static bool ggml_backend_cuda_nk_dense_tc_group_run(
        ggml_backend_t        backend,
        bool                  use_nk,
        ggml_tensor * const * dsts,
        int                   n) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    if (use_nk) {
        return ggml_cuda_nk_dense_tc_group(*ctx, dsts, n, false, true);
    }
    return ggml_cuda_q8a16_group(*ctx, dsts, n, false);
}

// test-backend-ops helper for GGML_TEST_HEAD_TOPK_FUSED=1 (direct head_topk_fused Phase 1 + Phase 2)
static bool ggml_backend_cuda_head_topk_run(
        ggml_backend_t      backend,
        const ggml_tensor * w,
        const ggml_tensor * h,
        float               softcap,
        float               inv_softcap,
        int                 n_cols,
        int                 k_max,
        ggml_tensor       * ids_out,
        ggml_tensor       * vals_out) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return false;
    }
    auto * ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_cuda_set_device(ctx->device);
    return ggml_cuda_head_topk_direct(*ctx, w, h, softcap, inv_softcap, n_cols, k_max, ids_out, vals_out);
}

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_cuda_qsa_resident_device_bytes") == 0) {
        return (void *) ggml_backend_cuda_qsa_resident_device_bytes;
    }
    if (strcmp(name, "ggml_backend_cuda_qsa_resident_shared_bytes") == 0) {
        return (void *) ggml_backend_cuda_qsa_resident_shared_bytes;
    }
    if (strcmp(name, "ggml_backend_cuda_lsa_resident_set_stage") == 0) {
        return (void *) ggml_backend_cuda_lsa_resident_set_stage;
    }
    if (strcmp(name, "ggml_backend_cuda_qsa_raw_host_buffer_type") == 0) {
        return (void *) ggml_backend_cuda_qsa_raw_host_buffer_type;
    }
    if (strcmp(name, "ggml_backend_cuda_qsa_resident_buffer_type") == 0) {
        return (void *) ggml_backend_cuda_qsa_resident_buffer_type;
    }
#ifdef GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_comm_init_rank") == 0) {
        return (void *)ggml_backend_cuda_comm_init_rank;
    }
#endif // GGML_USE_NCCL
    if (strcmp(name, "ggml_backend_cuda_qsa_strip_buffer_type") == 0) { // LLAMA_LSA_RESIDENT (opt-in)
        return (void *) ggml_backend_cuda_qsa_strip_buffer_type;
    }
    if (strcmp(name, "ggml_backend_cuda_qsa_page_buffer_type") == 0) { // LLAMA_LSA_RESIDENT on low-bit bodies (opt-in)
        return (void *) ggml_backend_cuda_qsa_page_buffer_type;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_cuda_get_host_weights_buffer_type_dev") == 0) {
        return (void *)ggml_backend_cuda_get_host_weights_buffer_type_dev;
    }
    if (strcmp(name, "ggml_backend_cuda_moe_og_pin") == 0) {   // fork ONEGRAPH (LLAMA_MOE_ONEGRAPH=1 only)
        return (void *) ggml_backend_cuda_moe_og_pin;
    }
    if (strcmp(name, "ggml_backend_cuda_moe_og_unpin") == 0) {
        return (void *) ggml_backend_cuda_moe_og_unpin;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    // [FNPORT] page-lock an existing writable host range (anonymous memory: the read-only registration of a mapped
    // file is unsupported on some drivers) for direct copies; no env switch here: the caller's own opt-in decides (the
    // expert streamer uses it for GGML_SCHED_XSTREAM_PIN_MIB)
    // [HEAD2] LLAMA_HEAD2 (default off): relayout the output head into bit planes (the caller's opt-in decides)
    if (strcmp(name, "ggml_backend_cuda_head2_prepare") == 0) {
        return (void *) +[](ggml_tensor * t, int mode, int host_device, int top_k, float delta, float softcap) -> bool {
            if (t == nullptr || t->buffer == nullptr) {
                return false;
            }
            int device = host_device;
            if (ggml_backend_buft_is_cuda(t->buffer->buft)) {
                device = ((ggml_backend_cuda_buffer_context *) t->buffer->context)->device;
            } else if (!ggml_backend_buffer_is_host(t->buffer)) {
                return false; // split or other non-plain buffers
            }
            if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
                return false;
            }
            return ggml_cuda_head2_prepare(t, mode, device, top_k, delta, softcap);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_host_pin") == 0) {
        return (void *)ggml_cuda_host_pin;
    }
    // fork (INKMISS, LLAMA_INK_HOST_PIN): page-lock read-only file pages in place (unpin with ggml_backend_cuda_host_unpin)
    if (strcmp(name, "ggml_backend_cuda_host_pin_ro") == 0) {
        return (void *) +[](void * ptr, size_t size) -> bool {
            const cudaError_t err = ggml_cuda_host_register(ptr, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
            if (err != cudaSuccess) {
                (void) cudaGetLastError();
                GGML_LOG_WARN("%s: failed to page-lock %.1f MiB read only: %s\n", __func__, size / 1048576.0, cudaGetErrorString(err));
                return false;
            }
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_host_is_unpinned") == 0) {
        return (void *) ggml_cuda_host_is_unpinned;
    }
    if (strcmp(name, "ggml_backend_cuda_host_unpin") == 0) {
        return (void *)ggml_cuda_host_unpin;
    }
    // fork (SURGE-cache, elastic KV): buffer type of a device, then map/unmap pages of one of its buffers
    if (strcmp(name, "ggml_backend_cuda_elastic_buffer_type") == 0) {
        return (void *) +[](ggml_backend_dev_t dev) -> ggml_backend_buffer_type_t {
            if (dev == nullptr || dev->iface.get_name != ggml_backend_cuda_device_get_name) {
                return nullptr;
            }
            return ggml_backend_cuda_elastic_buffer_type(static_cast<ggml_backend_cuda_device_context *>(dev->context)->device);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_elastic_set_ranges") == 0) {
        return (void *) +[](ggml_backend_buffer_t buf, const size_t * off, const size_t * len, int n) -> bool {
            ggml_cuda_elastic * e = ggml_backend_cuda_buffer_elastic(buf);
            return e != nullptr && ggml_cuda_elastic_set_ranges(e, off, len, n);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_elastic_mapped") == 0) {
        return (void *) +[](ggml_backend_buffer_t buf) -> size_t {
            ggml_cuda_elastic * e = ggml_backend_cuda_buffer_elastic(buf);
            return e != nullptr ? ggml_cuda_elastic_mapped(e) : 0;
        };
    }
    // fork (ING-S1, LLAMA_MOE_KVTAIL): the next elastic buffer this thread allocates maps only these ranges
    if (strcmp(name, "ggml_backend_cuda_elastic_first_ranges") == 0) {
        return (void *) +[](const size_t * off, const size_t * len, int n) {
            ggml_cuda_elastic_first_ranges(off, len, n);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_elastic_page") == 0) {
        return (void *) +[](ggml_backend_buffer_t buf) -> size_t {
            ggml_cuda_elastic * e = ggml_backend_cuda_buffer_elastic(buf);
            return e != nullptr ? ggml_cuda_elastic_page(e) : 0;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_new_for_device") == 0) {
        return (void *) +[](ggml_backend_dev_t dev, size_t size) -> void * {
            if (dev == nullptr || dev->iface.get_name != ggml_backend_cuda_device_get_name) {
                return nullptr;
            }
            auto * dev_ctx = static_cast<ggml_backend_cuda_device_context *>(dev->context);
            return ggml_backend_cuda_phase_arena_new(dev_ctx->device, size);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_free") == 0) {
        return (void *) +[](void * arena) {
            ggml_backend_cuda_phase_arena_free(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_size") == 0) {
        return (void *) +[](void * arena) -> size_t {
            return ggml_backend_cuda_phase_arena_size(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_set_compute") == 0) {
        return (void *) +[](void * arena, size_t offset, size_t size) -> bool {
            return ggml_backend_cuda_phase_arena_set_compute(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena), offset, size);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_phase_arena_buffer_type") == 0) {
        return (void *) +[](void * arena) -> ggml_backend_buffer_type_t {
            return ggml_backend_cuda_phase_arena_buffer_type(
                static_cast<ggml_backend_cuda_phase_arena_t>(arena));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_share_pool") == 0) {
        return (void *) ggml_backend_cuda_share_pool;
    }
    if (strcmp(name, "ggml_backend_cuda_graph_reset") == 0) {
        return (void *) ggml_backend_cuda_graph_reset;
    }
    if (strcmp(name, "ggml_backend_cuda_pool_trim") == 0) {
        return (void *) ggml_backend_cuda_pool_trim;
    }
    if (strcmp(name, "ggml_backend_cuda_moe_cache_fill_epoch") == 0) {
        return (void *) ggml_cuda_moe_cache_fill_epoch;
    }
    if (strcmp(name, "ggml_backend_cuda_reset_scratch") == 0) {
        return (void *) ggml_backend_cuda_reset_scratch;
    }
    if (strcmp(name, "ggml_backend_cuda_scratch_requirements") == 0) {
        return (void *) ggml_backend_cuda_scratch_requirements;
    }
    if (strcmp(name, "ggml_backend_cuda_set_scratch_buffers") == 0) {
        return (void *) ggml_backend_cuda_set_scratch_buffers;
    }
    if (strcmp(name, "ggml_backend_cuda_upload_host_small") == 0) {
        return (void *) ggml_backend_cuda_upload_host_small;
    }
    if (strcmp(name, "ggml_backend_cuda_upload_flush") == 0) {
        return (void *) ggml_backend_cuda_upload_flush;
    }
    if (strcmp(name, "ggml_backend_cuda_fill_prefix_mask") == 0) {
        return (void *) ggml_backend_cuda_fill_prefix_mask;
    }
    if (strcmp(name, "ggml_backend_cuda_nk_fill_prefix_mask") == 0) {
        return (void *) ggml_backend_cuda_nk_fill_prefix_mask;
    }
    if (strcmp(name, "ggml_backend_cuda_dspark_head_run") == 0) {
        return (void *) ggml_backend_cuda_dspark_head_run;
    }
    if (strcmp(name, "ggml_backend_cuda_mtp_row_wait") == 0) {
        return (void *) ggml_backend_cuda_mtp_row_wait;
    }
    // GGML_PEER_EXPERTS transport (peer-experts.cuh); inert unless a caller asks for it
    if (strcmp(name, "ggml_backend_cuda_peer_mbox_new") == 0) {
        return (void *) ggml_backend_cuda_peer_mbox_new;
    }
    if (strcmp(name, "ggml_backend_cuda_peer_mbox_free") == 0) {
        return (void *) ggml_backend_cuda_peer_mbox_free;
    }
    if (strcmp(name, "ggml_backend_cuda_peer_post") == 0) {
        return (void *) ggml_backend_cuda_peer_post;
    }
    if (strcmp(name, "ggml_backend_cuda_peer_wait") == 0) {
        return (void *) ggml_backend_cuda_peer_wait;
    }
    if (strcmp(name, "ggml_backend_cuda_peer_status") == 0) {
        return (void *) ggml_backend_cuda_peer_status;
    }
    if (strcmp(name, "ggml_backend_cuda_peer_abort") == 0) {
        return (void *) ggml_backend_cuda_peer_abort;
    }
    if (strcmp(name, "ggml_backend_cuda_peer_copy_enable") == 0) {
        return (void *) ggml_backend_cuda_peer_copy_enable;
    }
    if (strcmp(name, "ggml_backend_cuda_peer_copy_failures") == 0) {
        return (void *) ggml_backend_cuda_peer_copy_failures;
    }
    if (strcmp(name, "ggml_backend_cuda_scratch_preflight") == 0) {
        return (void *) ggml_backend_cuda_scratch_preflight;
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_type_pair_supported") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v) {
            return ggml_backend_cuda_kv_stream_get_attention_mode(type_k, type_v) !=
                GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_UNSUPPORTED;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_type_pair_direct") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v) {
            return ggml_backend_cuda_kv_stream_get_attention_mode(type_k, type_v) ==
                GGML_BACKEND_CUDA_KV_STREAM_ATTENTION_DIRECT;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_page_bytes") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v,
                uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
                uint32_t page_tokens, size_t * page_bytes) {
            return ggml_cuda_kv_stream_page_bytes(
                type_k, type_v, head_dim_k, head_dim_v, head_count, page_tokens, page_bytes);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_workspace_bytes") == 0) {
        return (void *) +[](ggml_type type_k, ggml_type type_v,
                uint32_t head_dim_k, uint32_t head_dim_v, uint32_t head_count,
                uint32_t page_tokens, size_t * workspace_bytes) {
            return ggml_cuda_kv_stream_workspace_bytes(
                type_k, type_v, head_dim_k, head_dim_v, head_count, page_tokens, workspace_bytes);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_transient_workspace_bytes") == 0) {
        return (void *) +[](uint32_t n_head_q, uint32_t head_dim_v, uint32_t n_ubatch,
                size_t * transient_bytes) {
            return ggml_cuda_kv_stream_transient_workspace_bytes(
                n_head_q, head_dim_v, n_ubatch, transient_bytes);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_runtime_new_for_device") == 0) {
        return (void *) +[](ggml_backend_dev_t dev, size_t pool_bytes, size_t page_bytes,
                size_t conversion_bytes,
                uint32_t resident_layer_count) -> void * {
            return ggml_backend_cuda_kv_stream_runtime_new_for_device_impl(
                dev, nullptr, pool_bytes, pool_bytes, page_bytes,
                conversion_bytes, resident_layer_count);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_runtime_new_for_device_in_phase_arena") == 0) {
        return (void *) +[](ggml_backend_dev_t dev, void * arena,
                size_t pool_bytes, size_t maximum_pool_bytes, size_t page_bytes,
                size_t conversion_bytes, uint32_t resident_layer_count) -> void * {
            return ggml_backend_cuda_kv_stream_runtime_new_for_device_impl(
                dev, static_cast<ggml_backend_cuda_phase_arena_t>(arena),
                pool_bytes, maximum_pool_bytes, page_bytes,
                conversion_bytes, resident_layer_count);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_runtime_free") == 0) {
        return (void *) +[](void * runtime) {
            ggml_backend_cuda_kv_stream_runtime_free(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_buffer_type") == 0) {
        return (void *) +[](void * runtime) -> ggml_backend_buffer_type_t {
            return ggml_backend_cuda_kv_stream_buffer_type(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_pool_bytes") == 0) {
        return (void *) +[](void * runtime) -> size_t {
            return ggml_backend_cuda_kv_stream_pool_bytes(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime));
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_resize_pool") == 0) {
        return (void *) +[](void * runtime, size_t pool_bytes,
                uint32_t active_pages, uint32_t ring_slots) -> bool {
            return ggml_backend_cuda_kv_stream_resize_pool(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime),
                pool_bytes, active_pages, ring_slots);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_observe_decode_latency") == 0) {
        return (void *) +[](void * opaque, double elapsed_ms) -> bool {
            auto * runtime = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(opaque);
            return runtime != nullptr &&
                ggml_cuda_kv_stream_transfer_ring_observe_decode_latency(
                    runtime->transfer_ring, elapsed_ms);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_feedback") == 0) {
        return (void *) +[](void * opaque,
                uint64_t * deadline_samples,
                uint64_t * deadline_misses,
                double * copy_engine_busy_ratio,
                uint32_t * ring_peak_occupancy,
                uint32_t * ring_slots,
                uint32_t * resident_pages_per_layer,
                uint32_t * controlled_pool_pages) -> bool {
            auto * runtime = static_cast<ggml_backend_cuda_kv_stream_runtime_t>(opaque);
            if (runtime == nullptr || deadline_samples == nullptr || deadline_misses == nullptr ||
                    copy_engine_busy_ratio == nullptr || ring_peak_occupancy == nullptr ||
                    ring_slots == nullptr || resident_pages_per_layer == nullptr ||
                    controlled_pool_pages == nullptr || runtime->resident_cache == nullptr) {
                return false;
            }
            const auto stats = ggml_cuda_kv_stream_transfer_ring_get_stats(runtime->transfer_ring);
            *deadline_samples = stats.deadline_samples;
            *deadline_misses = stats.deadline_misses;
            *copy_engine_busy_ratio =
                ggml_cuda_kv_stream_copy_engine_busy_ratio(runtime->transfer_ring);
            *ring_peak_occupancy =
                ggml_cuda_kv_stream_last_ring_peak_occupancy(runtime->transfer_ring);
            *ring_slots = runtime->stage_slots;
            *resident_pages_per_layer =
                ggml_cuda_kv_stream_resident_cache_pages_per_layer(runtime->resident_cache);
            const uint64_t controlled = uint64_t(*ring_slots) +
                uint64_t(*resident_pages_per_layer)*runtime->resident_layer_count;
            if (controlled > UINT32_MAX) {
                return false;
            }
            *controlled_pool_pages = uint32_t(controlled);
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_host_is_write_combined") == 0) {
        return (void *) +[](const void * pointer, bool * write_combined) -> bool {
            if (pointer == nullptr || write_combined == nullptr) {
                return false;
            }
            unsigned int flags = 0;
            const cudaError_t error = cudaHostGetFlags(&flags, const_cast<void *>(pointer));
            if (error != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            *write_combined = (flags & cudaHostAllocWriteCombined) != 0;
            return true;
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_reconfigure") == 0) {
        return (void *) +[](void * runtime, uint32_t active_pages, uint32_t ring_slots) -> bool {
            return ggml_backend_cuda_kv_stream_reconfigure(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime),
                active_pages, ring_slots);
        };
    }

    if (strcmp(name, "ggml_backend_cuda_kv_stream_repartition") == 0) {
        return (void *) +[](void * runtime, uint32_t ring_slots) -> bool {
            return ggml_backend_cuda_kv_stream_repartition(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime), ring_slots);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_set_decode_layout") == 0) {
        return (void *) +[](void * runtime, uint32_t active_pages_per_layer) -> bool {
            return ggml_backend_cuda_kv_stream_set_decode_layout(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime),
                active_pages_per_layer);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_kv_stream_mark_dirty_rows") == 0) {
        return (void *) +[](void * runtime, const int64_t * rows, size_t count) -> bool {
            return ggml_backend_cuda_kv_stream_mark_dirty_rows(
                static_cast<ggml_backend_cuda_kv_stream_runtime_t>(runtime), rows, count);
        };
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    if (strcmp(name, "ggml_backend_cuda_fusion_count") == 0) {
        return (void *)ggml_backend_cuda_fusion_count;
    }
    if (strcmp(name, "ggml_backend_cuda_nk_dense_tc_run") == 0) {
        return (void *)ggml_backend_cuda_nk_dense_tc_run;
    }
    if (strcmp(name, "ggml_backend_cuda_nk_dense_tc_run_ex") == 0) {
        return (void *)ggml_backend_cuda_nk_dense_tc_run_ex;
    }
    if (strcmp(name, "ggml_backend_cuda_nk_dense_tc_group_run") == 0) {
        return (void *)ggml_backend_cuda_nk_dense_tc_group_run;
    }
    if (strcmp(name, "ggml_backend_cuda_head_topk_run") == 0) {
        return (void *)ggml_backend_cuda_head_topk_run;
    }
    if (strcmp(name, "ggml_backend_cuda_nk_pf_mm_run") == 0) {
        return (void *) +[](ggml_backend_t backend,
                const ggml_tensor * src0, const ggml_tensor * src1,
                const ggml_tensor * ids, ggml_tensor * dst,
                const ggml_tensor * s_exp, int use_nk) -> bool {
            if (!ggml_backend_is_cuda(backend)) {
                return false;
            }
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
            ggml_cuda_set_device(cuda_ctx->device);
            return ggml_cuda_nvfp4pf_try_mode(*cuda_ctx, src0, src1, ids, dst, s_exp, use_nk);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_nk_pf_mm_bench_kern") == 0) {
        return (void *) +[](ggml_backend_t backend,
                const ggml_tensor * src0, const ggml_tensor * src1,
                const ggml_tensor * ids, ggml_tensor * dst,
                const ggml_tensor * s_exp, int use_nk, int warmup, int iters) -> double {
            if (!ggml_backend_is_cuda(backend)) {
                return -1.0;
            }
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
            ggml_cuda_set_device(cuda_ctx->device);
            return ggml_cuda_nvfp4pf_bench_kern(*cuda_ctx, src0, src1, ids, dst, s_exp, use_nk, warmup, iters);
        };
    }
    if (strcmp(name, "ggml_backend_cuda_gdn_record") == 0) { return (void *) ggml_backend_cuda_gdn_record; }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = ggml_cuda_op_offload_min_batch();

            const ggml_cuda_device_info & info = ggml_cuda_info();
            const bool virtual_devices = info.device_count > info.physical_device_count;

            for (int i = 0; i < info.device_count; i++) {
                const int physical_id = info.devices[i].physical_device;

                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);
                dev_ctx->description = ggml_cuda_device_description(i);

                char pci_bus_id[32] = {};
                CUDA_CHECK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), physical_id));
                dev_ctx->pci_bus_id = pci_bus_id;
                if (virtual_devices) {
                    // make the pci bus id unique for virtual devices
                    dev_ctx->pci_bus_id += "-v" + std::to_string(i);
                }
                for (char & c : dev_ctx->pci_bus_id) {
                    c = std::tolower(c);
                }
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
#if !defined(GGML_USE_MUSA)
        ggml_cuda_moe_cache_register(&reg);
#endif
    }

    return &reg;
}

// [FIT12 overhead] dst uses src's scratch pools on their common device (see ggml_cuda_pool_shared_ref). dst must not
// have allocated from its own pools yet, because a captured CUDA graph may hold addresses inside them.
static bool ggml_backend_cuda_share_pool(ggml_backend_t dst, ggml_backend_t src) {
    if (dst == nullptr || src == nullptr || dst == src || !ggml_backend_is_cuda(dst) || !ggml_backend_is_cuda(src)) {
        return false;
    }
    auto * d = static_cast<ggml_backend_cuda_context *>(dst->context);
    auto * s = static_cast<ggml_backend_cuda_context *>(src->context);
    const int dev = d->device;
    if (s->device != dev) {
        return false;
    }
    for (int st = 0; st < GGML_CUDA_MAX_STREAMS; ++st) {
        if (d->pools[dev][st] != nullptr && dynamic_cast<ggml_cuda_pool_shared_ref *>(d->pools[dev][st].get()) == nullptr) {
            GGML_LOG_WARN("%s: device %d stream %d: destination pool already in use, not shared\n", __func__, dev, st);
            return false;
        }
    }
    for (int st = 0; st < GGML_CUDA_MAX_STREAMS; ++st) {
        std::shared_ptr<ggml_cuda_pool> shared;
        if (auto * ref = dynamic_cast<ggml_cuda_pool_shared_ref *>(s->pools[dev][st].get())) {
            shared = ref->pool;
        } else {
            if (s->pools[dev][st] == nullptr) {
                s->pools[dev][st] = ggml_backend_cuda_context::new_pool_for_device(dev, st);
            }
            shared = std::shared_ptr<ggml_cuda_pool>(s->pools[dev][st].release());
            s->pools[dev][st] = std::make_unique<ggml_cuda_pool_shared_ref>(shared);
        }
        d->pools[dev][st] = std::make_unique<ggml_cuda_pool_shared_ref>(shared);
    }
    GGML_LOG_INFO("%s: %s shares the scratch pool of %s\n", __func__, d->name.c_str(), s->name.c_str());
    return true;
}

// [FIT12 overhead] Per-thread stack (local memory) limit, set once per device when the first backend on it is created.
// The driver reserves limit x max resident threads per SM x SMs (the 1024 B driver default is 42 MiB on a 28-SM 3060,
// 120 MiB on an 80-SM 3080 Ti, 126 MiB on an 84-SM 3090 Ti) and grows the reservation again at the launch of any kernel
// whose frame is larger. Default: 0, so only what the launched kernels need is kept.
// GGML_CUDA_STACK_LIMIT=<bytes> overrides (1024 restores the driver default).
static void ggml_cuda_apply_stack_limit(int device) {
    static const char * env = getenv("GGML_CUDA_STACK_LIMIT");
    const bool from_env = env != nullptr && env[0] != '\0';
    static std::mutex mtx;
    static bool done[GGML_CUDA_MAX_DEVICES] = {};
    std::lock_guard<std::mutex> lock(mtx);
    if (done[device]) {
        return;
    }
    done[device] = true;
    ggml_cuda_set_device(device);
    size_t before = 0;
    CUDA_CHECK(cudaDeviceGetLimit(&before, cudaLimitStackSize));
    const size_t want = from_env ? (size_t) strtoull(env, nullptr, 10) : 0;
    const cudaError_t err = cudaDeviceSetLimit(cudaLimitStackSize, want);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: device %d: cudaDeviceSetLimit(stack, %zu) failed: %s\n", __func__, device, want, cudaGetErrorString(err));
        return;
    }
    size_t after = 0;
    CUDA_CHECK(cudaDeviceGetLimit(&after, cudaLimitStackSize));
    GGML_LOG_INFO("%s: device %d: per-thread stack limit %zu -> %zu B (%s)\n", __func__, device, before, after,
                  from_env ? "GGML_CUDA_STACK_LIMIT" : "default; grows at launch to the largest kernel need");
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }
    ggml_cuda_apply_stack_limit(device);
    ggml_cuda_dense_tc_detect(device);
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (ggml_cuda_moe_table_prefetch_enabled()) {
        // Precreate only the main stream. The existing accessor retains it for
        // this context's lifetime, including cached graph replay.
        ggml_cuda_set_device(device);
        int low, high;
        CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
        CUDA_CHECK(cudaStreamCreateWithPriority(&ctx->streams[device][0], cudaStreamNonBlocking, high));
    }
#endif

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)
