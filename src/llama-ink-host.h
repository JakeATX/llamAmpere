#pragma once

// fork (INKMISS): where the host-resident experts of a MoE model sit in RAM (Inkling 2 on 8/10/12 GB cards).
// All of it is off by default; with none of the env vars set nothing here runs and the experts stay in the model
// file pages, as before.
//
//  LLAMA_INK_HOST_ARENA=1  (#104) copy the host experts into one anonymous arena and point the tensors at it. Each layer
//                          is laid out like an expert slot of the prompt streamer (same offsets, zeroed tails), so one
//                          copy can upload a whole layer (LLAMA_INK_STREAM_DIRECT). Linux only. The file pages of the
//                          experts are dropped from the process after the copy.
//  LLAMA_INK_HOST_THP=0|1|2 (POSTREV 8) with the arena: back it with 2 MiB transparent huge pages. 1 (default) only when
//                          free 2 MiB blocks cover half of it (compaction on a fragmented box can stall the start), 2 always,
//                          0 never. Fewer page faults at start and fewer TLB misses for CPU-computed experts.
//  LLAMA_INK_HOST_PIN=1    (#104) page-lock the host experts for the GPU (the arena, else the file pages in place, read
//                          only): expert uploads (MoE cache misses, prompt streamer) become DMA from pinned memory instead of
//                          staged pageable copies, and the host thread no longer blocks on them.

#include "ggml-backend.h"

#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

struct llama_model;
struct llama_layer;

enum class llama_pinhost_mode { off, on, automatic };

// fork (PINHOST): model-owned direct expert buffer and its layout. Lives in llama_model::impl so a tensor
// borrower keeping the donor pimpl keeps both the backing RAM and the pin registration alive.
struct llama_ink_host_buffer {
    std::shared_ptr<void> mem; // custom deleter: llama_ink_host_free
    size_t size = 0;
    std::vector<std::pair<size_t, size_t>> spans;
    bool mlocked = false; // --load-mode mlock: the direct buffer is locked by llama_mlock
    llama_pinhost_mode pin_mode = llama_pinhost_mode::off;
};

bool llama_ink_host_has_overrides();
llama_pinhost_mode llama_ink_host_mode();

// opt-in switch LLAMA_PINHOST_DIRECT: default on Windows (1) for PINHOST parity, default off on Linux (0)
// until Linux 8/10/12 GB speed gates verify direct load vs mmap+THP arena.
bool llama_ink_host_direct_enabled();

// the RAM the pin must leave free (LLAMA_PINHOST_HEADROOM_MIB, else max(4 GiB, 10% of RAM))
double llama_ink_host_headroom();

// the experts of one layer in the streamer order: gate_up, gate, up, down (whichever the layer has)
std::vector<ggml_tensor *> llama_ink_host_layer_experts(const llama_layer & layer);

// one layer's offsets and tails in the streamer slot layout
struct llama_ink_host_layer_layout {
    std::vector<size_t> offs;
    std::vector<size_t> tails;
    size_t span = 0;
};

void llama_ink_host_layout_layer(const std::vector<ggml_tensor *> & experts, ggml_backend_buffer_type_t buft_dev,
        size_t align, llama_ink_host_layer_layout & out);

// page size, and one zeroed buffer with the final expert layout (model owns the RAM)
size_t llama_ink_host_page_size();
void * llama_ink_host_alloc(size_t size);
void llama_ink_host_free(void * ptr, size_t size);

// once per model, before the MoE cache and the prompt streamer read the experts; buft_dev: the GPU buffer type the
// streamer allocates its slots from (for the arena layout), may be nullptr. No-op unless one of the env vars is set.
void llama_ink_host_prepare(const llama_model & model, ggml_backend_buffer_type_t buft_dev);

// LAPTOP16B: bytes of host experts that llama_ink_host_prepare page-locked for this model (0 when none)
size_t llama_ink_host_pinned_bytes(const llama_model & model);

// whether [ptr, ptr + size) is host expert memory that llama_ink_host_prepare page-locked
bool llama_ink_host_pinned(const void * ptr, size_t size);

// bytes from ptr (the first expert tensor of a layer in the arena) to the end of that layer's last zeroed tail, laid out
// as a streamer slot for the given buffer type; 0 if ptr does not start such a layer
size_t llama_ink_host_layer_span(const void * ptr, ggml_backend_buffer_type_t buft_dev);
