#include "elastic-buf.cuh"

#include <algorithm>
#include <memory>
#include <vector>

// fork (SURGE-cache, elastic KV): see elastic-buf.cuh. One physical allocation per page, so any page can be given back.

#if defined(GGML_USE_VMM) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

struct ggml_cuda_elastic {
    struct allocation {
        CUmemGenericAllocationHandle handle;
        explicit allocation(CUmemGenericAllocationHandle handle) : handle(handle) {}
        ~allocation() { CU_CHECK(cuMemRelease(handle)); }
    };
    int         device   = 0;
    int         physical = 0;
    CUdeviceptr base     = 0;
    size_t      size     = 0; // reserved bytes, a multiple of page
    size_t      page     = 0;
    uint8_t     value    = 0; // fill of a newly mapped page
    std::vector<uint8_t> mapped;
    std::vector<std::shared_ptr<allocation>> aliases;
    int test_fail_alias_after = -1;
    bool test_fail_detach = false;
    size_t      n_mapped    = 0;
    cudaStream_t fill_stream = nullptr; // fork (ELASTICMEM): non-blocking stream for zero-filling newly mapped pages
};

// map the n unmapped pages from page i: one physical allocation per page (any page can be given back alone), then one
// access call and one fill for the whole run (per page, the four calls took ~0.13 ms a 2 MiB page: ~0.3 s to map the
// 4.6 GiB a prompt lent again). The range of one access call may span many allocations once all of them are mapped.
// On a failure the pages of this run are unmapped again and false is returned.
static bool elastic_map_run(ggml_cuda_elastic * e, size_t i, size_t n) {
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = e->physical;
    size_t k = 0;
    for (; k < n; ++k) {
        CUmemGenericAllocationHandle handle;
        if (cuMemCreate(&handle, e->page, &prop, 0) != CUDA_SUCCESS) {
            break;
        }
        const CUdeviceptr ptr = e->base + (i + k)*e->page;
        if (cuMemMap(ptr, e->page, 0, handle, 0) != CUDA_SUCCESS) {
            cuMemRelease(handle);
            break;
        }
        // the mapping keeps the memory alive; the handle is not needed after it
        CU_CHECK(cuMemRelease(handle));
    }
    const CUdeviceptr ptr = e->base + i*e->page;
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id   = e->physical;
    access.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (k < n || cuMemSetAccess(ptr, n*e->page, &access, 1) != CUDA_SUCCESS) {
        for (size_t q = 0; q < k; ++q) {
            CU_CHECK(cuMemUnmap(ptr + q*e->page, e->page));
        }
        return false;
    }
    CUDA_CHECK(cudaMemsetAsync((void *) ptr, e->value, n*e->page, e->fill_stream));
    for (size_t q = 0; q < n; ++q) {
        e->mapped[i + q] = 1;
    }
    e->n_mapped += n;
    return true;
}

static void elastic_unmap_page(ggml_cuda_elastic * e, size_t i) {
    CU_CHECK(cuMemUnmap(e->base + i*e->page, e->page));
    if (!e->aliases.empty()) {
        e->aliases[i].reset();
    }
    e->mapped[i] = 0;
    e->n_mapped--;
}

// fork (ING-S1): the ranges the next create on this thread maps instead of the whole buffer
static thread_local bool                t_first_set = false;
static thread_local std::vector<size_t> t_first_off;
static thread_local std::vector<size_t> t_first_len;

void ggml_cuda_elastic_first_ranges(const size_t * off, const size_t * len, int n) {
    t_first_set = n >= 0;
    t_first_off.assign(off, off + (n > 0 ? n : 0));
    t_first_len.assign(len, len + (n > 0 ? n : 0));
}

size_t ggml_cuda_elastic_granularity(int physical_device) {
    CUmemAllocationProp prop = {};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = physical_device;
    size_t page = 0;
    return cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS ? page : 0;
}

ggml_cuda_elastic * ggml_cuda_elastic_create(int device, int physical_device, size_t size, void ** base) {
    const bool first = t_first_set;
    t_first_set = false;
    const size_t page = ggml_cuda_elastic_granularity(physical_device);
    if (page == 0) {
        return nullptr;
    }
    auto * e = new ggml_cuda_elastic;
    e->device   = device;
    e->physical = physical_device;
    e->page     = page;
    e->size     = std::max(page, (size + page - 1)/page*page);
    if (cuMemAddressReserve(&e->base, e->size, page, 0, 0) != CUDA_SUCCESS) {
        delete e;
        return nullptr;
    }
    e->mapped.assign(e->size/page, 0);
    ggml_cuda_set_device(device);
    if (cudaStreamCreateWithFlags(&e->fill_stream, cudaStreamNonBlocking) != cudaSuccess) {
        CU_CHECK(cuMemAddressFree(e->base, e->size));
        delete e;
        return nullptr;
    }
    // fork (ING-S1): a pending first-ranges request maps only those pages (a failed map leaves none mapped)
    const bool ok = first ? ggml_cuda_elastic_set_ranges(e, t_first_off.data(), t_first_len.data(), (int) t_first_off.size()) :
                            elastic_map_run(e, 0, e->mapped.size());
    if (!ok) {
        ggml_cuda_elastic_destroy(e);
        return nullptr;
    }
    CUDA_CHECK(cudaStreamSynchronize(e->fill_stream));
    *base = (void *) e->base;
    return e;
}

void ggml_cuda_elastic_destroy(ggml_cuda_elastic * e) {
    if (e == nullptr) {
        return;
    }
    ggml_cuda_set_device(e->device);
    if (e->n_mapped > 0) {
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (size_t i = 0; i < e->mapped.size(); ++i) {
        if (e->mapped[i]) {
            elastic_unmap_page(e, i);
        }
    }
    if (e->fill_stream != nullptr) {
        CUDA_CHECK(cudaStreamDestroy(e->fill_stream));
    }
    CU_CHECK(cuMemAddressFree(e->base, e->size));
    delete e;
}

void ggml_cuda_elastic_clear(ggml_cuda_elastic * e, uint8_t value) {
    ggml_cuda_set_device(e->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    // All virtual aliases are cleared together. Keep their ownership
    // bookkeeping intact so the first branch write still detaches.
    e->value = value;
    for (size_t i = 0; i < e->mapped.size();) {
        if (!e->mapped[i]) {
            i++;
            continue;
        }
        size_t n = 1;
        while (i + n < e->mapped.size() && e->mapped[i + n]) {
            n++;
        }
        CUDA_CHECK(cudaMemsetAsync((void *) (e->base + i*e->page), value, n*e->page, cudaStreamPerThread));
        i += n;
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

bool ggml_cuda_elastic_set_ranges(ggml_cuda_elastic * e, const size_t * off, const size_t * len, int n,
        void (*sync_fn)(void *), void * sync_user) {
    const size_t n_pages = e->mapped.size();
    std::vector<uint8_t> want(n_pages, 0);
    for (int i = 0; i < n; ++i) {
        if (len[i] == 0) {
            continue;
        }
        const size_t first = off[i]/e->page;
        const size_t last  = std::min(n_pages - 1, (off[i] + len[i] - 1)/e->page);
        for (size_t p = first; p <= last; ++p) {
            want[p] = 1;
        }
    }
    ggml_cuda_set_device(e->device);
    // fork (ELASTICMEM): sync owning streams (via sync_fn) before unmapping existing pages; newly mapped pages are
    // filled on non-blocking fill_stream and never need a full device sync.
    bool sync = false;
    std::vector<std::pair<size_t, size_t>> added; // runs of newly mapped pages
    for (size_t p = 0; p < n_pages;) {
        if (!want[p] || e->mapped[p]) {
            p++;
            continue;
        }
        size_t n = 1;
        while (p + n < n_pages && want[p + n] && !e->mapped[p + n]) {
            n++;
        }
        if (!elastic_map_run(e, p, n)) {
            // undo: only fill_stream touched these newly mapped pages
            for (const auto & r : added) {
                if (!sync) {
                    CUDA_CHECK(cudaStreamSynchronize(e->fill_stream));
                    sync = true;
                }
                for (size_t q = r.first; q < r.first + r.second; ++q) {
                    elastic_unmap_page(e, q);
                }
            }
            (void) cudaGetLastError();
            return false;
        }
        added.push_back({ p, n });
        p += n;
    }
    for (size_t p = 0; p < n_pages; ++p) {
        if (!want[p] && e->mapped[p]) {
            if (!sync) {
                if (sync_fn != nullptr) { sync_fn(sync_user); ggml_cuda_set_device(e->device); }
                else { CUDA_CHECK(cudaDeviceSynchronize()); }
                sync = true;
            }
            elastic_unmap_page(e, p);
        }
    }
    if (!added.empty()) {
        // wait only for fill_stream so the backend's non-blocking streams see the zeroed pages without a device sync
        CUDA_CHECK(cudaStreamSynchronize(e->fill_stream));
    }
    return true;
}

size_t ggml_cuda_elastic_mapped(const ggml_cuda_elastic * e) {
    return e->n_mapped*e->page;
}

size_t ggml_cuda_elastic_page(const ggml_cuda_elastic * e) {
    return e->page;
}

size_t ggml_cuda_elastic_mapped_prefix(const ggml_cuda_elastic * e, size_t byte_off, size_t nbytes) {
    if (!e || e->page == 0 || nbytes == 0) {
        return 0;
    }
    const size_t p0 = byte_off / e->page;
    const size_t p_end = std::min(e->mapped.size(), (byte_off + nbytes + e->page - 1) / e->page);
    size_t count = 0;
    for (size_t p = p0; p < p_end && e->mapped[p]; ++p) {
        ++count;
    }
    return count;
}

// Retain handles explicitly across alias/remap; the virtual addresses stay
// stable for graph views. These operations run on the serving thread.
static auto elastic_retain(ggml_cuda_elastic * e, size_t page) {
    if (e->aliases.empty()) {
        e->aliases.resize(e->mapped.size());
    }
    auto & ref = e->aliases[page];
    if (!ref) {
        CUmemGenericAllocationHandle handle;
        CU_CHECK(cuMemRetainAllocationHandle(&handle, (void *)(e->base + page*e->page)));
        try {
            ref = std::make_shared<ggml_cuda_elastic::allocation>(handle);
        } catch (...) {
            CU_CHECK(cuMemRelease(handle));
            throw;
        }
    }
    return ref;
}

static bool elastic_bind(ggml_cuda_elastic * e, CUdeviceptr addr, CUmemGenericAllocationHandle handle) {
    if (cuMemMap(addr, e->page, 0, handle, 0) != CUDA_SUCCESS) {
        return false;
    }
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = e->physical;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (cuMemSetAccess(addr, e->page, &access, 1) != CUDA_SUCCESS) {
        CU_CHECK(cuMemUnmap(addr, e->page));
        return false;
    }
    return true;
}

static bool elastic_rebind(ggml_cuda_elastic * e, size_t page, CUmemGenericAllocationHandle next,
        CUmemGenericAllocationHandle previous, bool fail_map = false) {
    const CUdeviceptr addr = e->base + page*e->page;
    CU_CHECK(cuMemUnmap(addr, e->page));
    if (!fail_map && elastic_bind(e, addr, next)) {
        return true;
    }
    GGML_ASSERT(elastic_bind(e, addr, previous) && "could not restore the original KV page mapping");
    return false;
}

bool ggml_cuda_elastic_alias(ggml_cuda_elastic * e, size_t src, size_t dst, size_t size) {
    if (size == 0 || src % e->page || dst % e->page || size % e->page ||
            src > e->size || size > e->size - src || dst > e->size || size > e->size - dst ||
            (src < dst + size && dst < src + size)) {
        return false;
    }
    ggml_cuda_set_device(e->device);
    CUDA_CHECK(cudaDeviceSynchronize());
    src /= e->page;
    dst /= e->page;
    const size_t count = size/e->page;
    std::vector<std::shared_ptr<ggml_cuda_elastic::allocation>> previous;
    previous.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        if (!e->mapped[src+i] || !e->mapped[dst+i]) {
            return false;
        }
        elastic_retain(e, src+i);
        previous.push_back(elastic_retain(e, dst+i));
    }
    size_t done = 0;
    for (; done < count; ++done) {
        const bool fail_map = e->test_fail_alias_after == static_cast<int>(done);
        if (fail_map) {
            e->test_fail_alias_after = -1;
        }
        if (!elastic_rebind(e, dst+done, e->aliases[src+done]->handle, previous[done]->handle, fail_map)) {
            break;
        }
        e->aliases[dst+done] = e->aliases[src+done];
    }
    if (done == count) {
        const char * trace = std::getenv("LLAMA_KV_COPY_TRACE");
        if (trace && std::atoi(trace) != 0) {
            const size_t released = std::count_if(previous.begin(), previous.end(),
                    [](const auto & ref) { return ref.unique(); });
            GGML_LOG_WARN("CUDA KV CoW: aliased %zu pages, released %zu private pages, allocated 0 pages\n", count, released);
        }
        return true;
    }
    while (done > 0) {
        --done;
        GGML_ASSERT(elastic_rebind(e, dst+done, previous[done]->handle, e->aliases[dst+done]->handle));
        e->aliases[dst+done] = previous[done];
    }
    return false;
}

bool ggml_cuda_elastic_detach(ggml_cuda_elastic * e, size_t offset, size_t size) {
    if (size == 0 || e->aliases.empty()) {
        return true;
    }
    if (offset > e->size || size > e->size - offset) {
        return false;
    }
    const size_t first = offset/e->page;
    const size_t last = (offset + size - 1)/e->page;
    bool synchronized = false;
    for (size_t i = first; i <= last; ++i) {
        auto & ref = e->aliases[i];
        if (!ref || ref.unique()) {
            continue;
        }
        if (e->test_fail_detach) {
            e->test_fail_detach = false;
            return false;
        }
        if (!synchronized) {
            ggml_cuda_set_device(e->device);
            CUDA_CHECK(cudaDeviceSynchronize());
            synchronized = true;
        }
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = e->physical;
        CUmemGenericAllocationHandle handle;
        if (cuMemCreate(&handle, e->page, &prop, 0) != CUDA_SUCCESS) {
            return false;
        }
        CUdeviceptr temporary;
        if (cuMemAddressReserve(&temporary, e->page, e->page, 0, 0) != CUDA_SUCCESS) {
            CU_CHECK(cuMemRelease(handle));
            return false;
        }
        const bool mapped = elastic_bind(e, temporary, handle);
        const bool copied = mapped && cuMemcpyDtoDAsync(temporary, e->base + i*e->page, e->page, e->fill_stream) == CUDA_SUCCESS;
        if (copied) {
            CUDA_CHECK(cudaStreamSynchronize(e->fill_stream));
        }
        const bool replaced = copied && elastic_rebind(e, i, handle, ref->handle);
        if (mapped) {
            CU_CHECK(cuMemUnmap(temporary, e->page));
        }
        CU_CHECK(cuMemAddressFree(temporary, e->page));
        CU_CHECK(cuMemRelease(handle));
        if (!replaced) {
            return false;
        }
        ref.reset();
        const char * trace = std::getenv("LLAMA_KV_COPY_TRACE");
        if (trace && std::atoi(trace) != 0) {
            GGML_LOG_WARN("CUDA KV CoW: detached %zu payload bytes\n", e->page);
        }
    }
    return true;
}

void ggml_cuda_elastic_fail_next(ggml_cuda_elastic * e, int alias_pages, bool detach) {
    e->test_fail_alias_after = alias_pages;
    e->test_fail_detach = detach;
}

#else // no VMM: the elastic buffer type is not offered

struct ggml_cuda_elastic {};

size_t ggml_cuda_elastic_granularity(int) { return 0; }

ggml_cuda_elastic * ggml_cuda_elastic_create(int, int, size_t, void **) { return nullptr; }
void   ggml_cuda_elastic_first_ranges(const size_t *, const size_t *, int) {}
void   ggml_cuda_elastic_destroy(ggml_cuda_elastic *) {}
void   ggml_cuda_elastic_clear(ggml_cuda_elastic *, uint8_t) {}
bool   ggml_cuda_elastic_set_ranges(ggml_cuda_elastic *, const size_t *, const size_t *, int, void (*)(void *), void *) { return false; }
size_t ggml_cuda_elastic_mapped(const ggml_cuda_elastic *) { return 0; }
size_t ggml_cuda_elastic_page(const ggml_cuda_elastic *) { return 0; }
size_t ggml_cuda_elastic_mapped_prefix(const ggml_cuda_elastic *, size_t, size_t) { return 0; }
bool ggml_cuda_elastic_alias(ggml_cuda_elastic *, size_t, size_t, size_t) { return false; }
bool ggml_cuda_elastic_detach(ggml_cuda_elastic *, size_t, size_t) { return false; }
void ggml_cuda_elastic_fail_next(ggml_cuda_elastic *, int, bool) {}

#endif
