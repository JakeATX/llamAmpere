#pragma once

#include "mtmd.h"

#include <cstdint>
#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd, the server and unit tests only !!!

#define MTMD_INTERNAL_HEADER

// The server requires pinned weights when the memory fit counted them as host memory.
MTMD_API mtmd_context * mtmd_init_from_file_impl(const char * mmproj_fname,
        const llama_model * text_model,
        const mtmd_context_params & ctx_params,
        bool host_weights_strict);

// bitmap is null for text parts
struct mtmd_internal_part {
    std::string text;
    const mtmd_bitmap * bitmap;
    // only used for text parts
    bool parse_special = false;
};

// [QWEN_VIDEO] merged parts are erased from `parts`, so one group always maps to one part
std::vector<std::vector<const mtmd_bitmap *>> mtmd_group_mergeable_bitmaps(std::vector<mtmd_internal_part> & parts, int n_merge);

// What the context remembers of the pictures of earlier requests (mtmd-media-cache.h), off by default, thread-safe.
//   shapes: a picture seen before is not decoded again to count its tokens, its pixels are made when it is encoded
//   embd_max_bytes: host memory for encoder outputs, 0 = none
struct mtmd_media_cache_stats {
    bool     shapes_on;
    size_t   n_shapes;
    uint64_t shape_hits;
    uint64_t shape_miss;
    size_t   n_embds;
    size_t   embd_bytes;
    size_t   embd_max_bytes;
    uint64_t embd_hits;
    uint64_t embd_miss;
    uint64_t embd_evicted;
};
MTMD_API void mtmd_set_media_cache(mtmd_context * ctx, bool shapes, size_t embd_max_bytes);
MTMD_API mtmd_media_cache_stats mtmd_get_media_cache_stats(const mtmd_context * ctx);

// true if the encoder output of this chunk is kept
MTMD_API bool mtmd_media_cache_has(const mtmd_context * ctx, const mtmd_input_chunk * chunk);
// fill the output of the batch from the cache instead of mtmd_batch_encode(); false (batch unchanged) unless all chunks are there
MTMD_API bool mtmd_batch_load_cached(mtmd_batch * batch);
// keep the output of an encoded batch
MTMD_API void mtmd_batch_store_cached(mtmd_batch * batch);

struct mtmd_image_preprocessor;

// mtmd_get_video_config() for a given template, without a context
mtmd_video_config mtmd_video_config_init(mtmd_video_template tmpl, const mtmd_image_preprocessor * preproc,
                                         int32_t src_width, int32_t src_height,
                                         int32_t src_n_frames, float src_fps);
