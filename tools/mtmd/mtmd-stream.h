#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <stddef.h>
#include <stdint.h>

#include <memory>
#include <unordered_map>
#include <vector>

// !!! Internal header, to be used by mtmd and unit tests only !!!

// --mmproj-stream: compute a graph whose weights stay in host memory. The weights are cut into chunks (one or more
// whole layers each) that take turns in a small staging buffer on the device. The scheduler still allocates and runs the
// graph, its eval callback marks where one chunk ends and the next one starts.

// weights are not cut into chunks smaller than this
#define MTMD_STREAM_MIN_CHUNK_BYTES ((size_t) 8 << 20)

// device memory left free (backend scratch) when choosing between two staging slots and one
#define MTMD_STREAM_RESERVE_BYTES ((size_t) 128 << 20)

struct mtmd_stream_plan {
    struct item {
        ggml_tensor * tensor;
        const void  * host;   // weight data in host memory
        size_t        offset; // in the chunk
    };

    struct chunk {
        std::vector<item> items;
        size_t size   = 0;
        size_t offset = 0; // in the staging buffer

        bool overlaps(const chunk & other) const {
            return offset < other.offset + other.size && other.offset < offset + size;
        }
    };

    std::vector<chunk> chunks; // in the order of first use
    chunk              held;   // weights used by several chunks, on the device during the whole graph
    size_t             max_slot_size = 0; // a larger chunk (a single node's weights) takes the whole staging buffer

    // the chunk each node reads from, nodes without weights or with held weights only are not listed
    std::unordered_map<const ggml_tensor *, int> node_chunk;

    // gf must not be allocated yet, ctx_weights holds the weights
    mtmd_stream_plan(ggml_cgraph * gf, ggml_context * ctx_weights, ggml_backend_buffer_type_t buft, size_t min_chunk);

    // set the offsets for one or two slots, returns the size of the staging buffer
    size_t place(bool double_buffer);

    // whether a second slot can be of any use
    bool can_double_buffer() const;
};

// staging size for all the weights of a model, without a graph
size_t mtmd_stream_staging_bytes(ggml_context * ctx_weights, ggml_backend_buffer_type_t buft, bool double_buffer);

// LLAMA_MMPROJ_STREAM_SINGLE=1 forces a single staging slot
bool mtmd_stream_force_single();

struct mtmd_stream_stats {
    int64_t n_encodes      = 0; // counted by the caller, the other fields are about the last graph
    bool    double_buffer  = false;
    int     n_chunks       = 0;
    int     n_prefetched   = 0; // chunks uploaded while the previous one was computed
    size_t  staging_bytes  = 0;
    size_t  uploaded_bytes = 0;
};

// one graph evaluation, the device memory is released by compute() or by the destructor
class mtmd_weight_stream {
public:
    enum status {
        STATUS_OK,
        STATUS_RETRY_SINGLE, // out of memory with two slots
        STATUS_FAILED,       // out of memory
        STATUS_UNSUPPORTED,  // the graph cannot run entirely on the backend
    };

    // cb_eval is the user's callback, can be nullptr; the scheduler gets it back at the end
    mtmd_weight_stream(ggml_backend_t backend, ggml_backend_sched_t sched, ggml_context * ctx_weights,
                       ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data,
                       size_t min_chunk = MTMD_STREAM_MIN_CHUNK_BYTES);
    ~mtmd_weight_stream();

    mtmd_weight_stream(const mtmd_weight_stream &) = delete;
    mtmd_weight_stream & operator=(const mtmd_weight_stream &) = delete;

    // allocate gf on the scheduler (which must be reset) and start the first uploads
    // if this does not return STATUS_OK, gf must be built again before any other use
    // until compute() returns, the weights used by gf have no valid data for the host
    status begin(ggml_cgraph * gf, bool allow_double);

    // the inputs must be set, the outputs can be read afterwards
    ggml_status compute(ggml_cgraph * gf);

    const mtmd_stream_stats & get_stats() const { return stats; }

private:
    struct segment {
        int                 chunk;
        const ggml_tensor * first;
        const ggml_tensor * last;
    };

    struct saved_tensor {
        ggml_tensor         * tensor;
        ggml_backend_buffer_t buffer;
        void                * data;
        void                * extra;
    };

    ggml_backend_t       backend;
    ggml_backend_sched_t sched;
    ggml_context       * ctx_weights;
    size_t               min_chunk;

    ggml_backend_sched_eval_callback cb_eval;
    void *                           cb_eval_user_data;

    std::unique_ptr<mtmd_stream_plan> plan;
    std::vector<segment>              segments;
    std::vector<saved_tensor>         saved;
    ggml_backend_buffer_ptr           staging;

    // second stream of the device, only with two slots
    ggml_backend_ptr       copy_backend;
    ggml_backend_event_ptr copy_events[2];
    int                    i_event = 0;

    std::vector<int> chunk_event; // event recorded after the upload of a chunk, -1 if the chunk is not on the device
    size_t           i_segment  = 0;
    bool             cb_set     = false;
    bool             user_need  = false;
    bool             user_stop  = false;

    mtmd_stream_stats stats;

    bool init_copy_backend();
    bool alloc_staging(size_t size);
    bool bind(const mtmd_stream_plan::chunk & chunk);
    void init_segments(ggml_cgraph * gf);
    void upload_items(const mtmd_stream_plan::chunk & chunk);
    void upload(int i_chunk);
    void prefetch(size_t i_next);
    bool on_node(ggml_tensor * t, bool ask);
    void release();
};
