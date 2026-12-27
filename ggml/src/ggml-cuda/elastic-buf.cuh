#pragma once

// fork (SURGE-cache, elastic KV): a device buffer whose virtual range is reserved once and whose physical pages can be
// mapped and unmapped while the buffer lives (CUDA VMM). The KV cache keeps its sealed-record pools in one so the pages
// past the live context can be given back to the driver (and taken by the MoE expert cache), then mapped again when the
// context grows. Unmapped pages read as the last clear value once mapped again. Opt-in: LLAMA_ELASTIC_KV=1.

#include "common.cuh"

struct ggml_cuda_elastic;
size_t ggml_cuda_elastic_granularity(int physical_device);

// reserve `size` bytes of virtual memory on `device` and map all of it; nullptr if VMM is not available or out of memory
ggml_cuda_elastic * ggml_cuda_elastic_create(int device, int physical_device, size_t size, void ** base);
// fork (ING-S1): one shot, per thread: the next ggml_cuda_elastic_create() on this thread maps only the pages that
// intersect these n ranges (the rest of the buffer is reserved but holds no memory until set_ranges maps it).
// n < 0 clears a pending request.
void   ggml_cuda_elastic_first_ranges(const size_t * off, const size_t * len, int n);
// one shot, per thread, for the next ggml_cuda_elastic_create(): pages wholly inside these ranges are never unmapped
// alone while the buffer lives (e.g. the MoE cache floor under an armed KV tail), so runs of them are backed by large
// physical allocations (faster create/map/unmap). set_ranges refuses to unmap part of one; alias is refused.
void   ggml_cuda_elastic_solid_ranges(const size_t * off, const size_t * len, int n);
void   ggml_cuda_elastic_destroy(ggml_cuda_elastic * e);
// memset the mapped pages; pages mapped later are filled with `value` too
void   ggml_cuda_elastic_clear(ggml_cuda_elastic * e, uint8_t value);
// map exactly the pages that intersect the n ranges [off[i], off[i] + len[i]) (offsets from the base), unmap the rest.
// Newly mapped pages are filled on a non-blocking stream. If sync_fn is set, it syncs the owning backend's streams
// before any page is unmapped; otherwise the device is synchronized. On a failed map nothing changes and false is returned.
bool   ggml_cuda_elastic_set_ranges(ggml_cuda_elastic * e, const size_t * off, const size_t * len, int n,
        void (*sync_fn)(void *) = nullptr, void * sync_user = nullptr);
size_t ggml_cuda_elastic_mapped(const ggml_cuda_elastic * e);
size_t ggml_cuda_elastic_page(const ggml_cuda_elastic * e);
// Number of contiguous mapped pages starting at `byte_off` within `[byte_off, byte_off + nbytes)`.
size_t ggml_cuda_elastic_mapped_prefix(const ggml_cuda_elastic * e, size_t byte_off, size_t nbytes);
bool ggml_cuda_elastic_alias(ggml_cuda_elastic * e, size_t src, size_t dst, size_t size);
bool ggml_cuda_elastic_detach(ggml_cuda_elastic * e, size_t offset, size_t size);
void ggml_cuda_elastic_fail_next(ggml_cuda_elastic * e, int alias_pages, bool detach);
