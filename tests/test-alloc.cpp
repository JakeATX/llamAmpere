#include "ggml-alloc.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-impl.h"
#include "../ggml/src/ggml-alloc-impl.h"
#include "ggml.h"

#include <algorithm>
#include <memory>
#include <vector>

//
// dummy backend with configurable max_buffer_size, tracks allocations

uint8_t * const alloc_base = (uint8_t *) 16;

struct dummy_backend_context {
    size_t max_buffer_size = 64;
    size_t alignment       = 8;

    ggml_backend_buffer_i              buffer_interface;
    ggml_backend_device                device;
    ggml_backend                       backend;
    std::vector<ggml_backend_buffer_t> buffers;

    bool custom_alloc_buffer_n_called   = false;
    bool custom_get_alloc_size_n_called = false;
    size_t alloc_buffer_calls = 0;

    size_t allocated_total() const {
        size_t n = 0;
        for (ggml_backend_buffer_t buf : buffers) {
            n += ggml_backend_buffer_get_size(buf);
        }
        return n;
    }
};

// ggml_backend_buffer_type interface

static const char * dummy_backend_buffer_type_get_name(ggml_backend_buffer_type_t /*buft*/) {
    return "dummy_buffer_type";
}

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    dummy_backend_context * ctx    = (dummy_backend_context *) buft->context;
    ggml_backend_buffer_t & buffer = ctx->buffers.emplace_back();
    buffer                         = ggml_backend_buffer_init(buft, ctx->buffer_interface, ctx, size);
    return buffer;
}

static size_t dummy_backend_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->alignment;
}

static size_t dummy_backend_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    return ctx->max_buffer_size;
}

static ggml_backend_buffer_t dummy_backend_buffer_type_alloc_buffer_n_custom(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    ctx->custom_alloc_buffer_n_called = true;

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, 64);
    if (buffer == nullptr) {
        return nullptr;
    }
    for (int i = 0; i < n_tensors; i++) {
        tensors[i]->buffer = buffer;
        tensors[i]->data   = (char *) ggml_backend_buffer_get_base(buffer);
    }
    return buffer;
}

static size_t dummy_backend_buffer_type_get_alloc_size_n_custom(
        ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n_tensors) {
    dummy_backend_context * ctx = (dummy_backend_context *) buft->context;
    GGML_UNUSED(tensors);
    GGML_UNUSED(n_tensors);
    ctx->custom_get_alloc_size_n_called = true;
    return 64;
}

static bool dummy_backend_buffer_type_is_host(ggml_backend_buffer_type_t /*buft*/) {
    return true;
}

// ggml_backend_buffer interface

static void dummy_backend_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    dummy_backend_context * ctx = (dummy_backend_context *) buffer->context;

    auto i = std::find(ctx->buffers.begin(), ctx->buffers.end(), buffer);
    GGML_ASSERT(i != ctx->buffers.end());
    ctx->buffers.erase(i);
}

static void * dummy_backend_buffer_get_base(ggml_backend_buffer_t /*buft*/) {
    return alloc_base;
}

static ggml_status dummy_backend_buffer_init_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/) {
    return GGML_STATUS_SUCCESS;
}

static void dummy_backend_buffer_memset_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/, uint8_t, size_t, size_t) {}

static void dummy_backend_buffer_set_tensor(ggml_backend_buffer_t /*buft*/, ggml_tensor * /*x*/, const void *, size_t, size_t) {}

static void dummy_backend_buffer_get_tensor(ggml_backend_buffer_t /*buft*/, const ggml_tensor * /*x*/, void *, size_t, size_t) {}

static void dummy_backend_buffer_clear(ggml_backend_buffer_t /*buft*/, uint8_t /*val*/) {}

// ggml_backend_device interface

static enum ggml_backend_dev_type dummy_backend_device_get_type(ggml_backend_dev_t /*dev*/) {
    return GGML_BACKEND_DEVICE_TYPE_CPU;
}

static void dummy_backend_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name = "dummy_backend";
    props->type = dummy_backend_device_get_type(dev);
}

static bool dummy_backend_device_supports_op(ggml_backend_dev_t /*dev*/, const ggml_tensor * /*x*/) {
    return true;
}

static bool dummy_backend_device_supports_buft(ggml_backend_dev_t device, ggml_backend_buffer_type_t buft) {
    return device->context == buft->context;
}

// ggml_backend interface

static const char * dummy_backend_get_name(ggml_backend_t /*backend*/) {
    return "dummy_backend";
}

// dummy_backend

struct dummy_backend {
    std::unique_ptr<dummy_backend_context> context;
    ggml_backend_buffer_type               buffer_type;
};

static dummy_backend dummy_backend_init(size_t max_buffer_size, size_t alignment = 8) {
    dummy_backend b{};
    b.context                  = std::make_unique<dummy_backend_context>();
    b.context->alignment       = alignment;
    b.context->max_buffer_size = max_buffer_size;

    b.context->buffer_interface.free_buffer   = dummy_backend_buffer_free_buffer;
    b.context->buffer_interface.get_base      = dummy_backend_buffer_get_base;
    b.context->buffer_interface.init_tensor   = dummy_backend_buffer_init_tensor;
    b.context->buffer_interface.memset_tensor = dummy_backend_buffer_memset_tensor;
    b.context->buffer_interface.set_tensor    = dummy_backend_buffer_set_tensor;
    b.context->buffer_interface.get_tensor    = dummy_backend_buffer_get_tensor;
    b.context->buffer_interface.clear         = dummy_backend_buffer_clear;

    b.context->device.context             = b.context.get();
    b.context->device.iface.get_type      = dummy_backend_device_get_type;
    b.context->device.iface.get_props     = dummy_backend_device_get_props;
    b.context->device.iface.supports_op   = dummy_backend_device_supports_op;
    b.context->device.iface.supports_buft = dummy_backend_device_supports_buft;

    b.context->backend.context        = b.context.get();
    b.context->backend.device         = &b.context->device;
    b.context->backend.iface.get_name = dummy_backend_get_name;

    b.buffer_type.device              = &b.context->device;
    b.buffer_type.context             = b.context.get();
    b.buffer_type.iface.get_name      = dummy_backend_buffer_type_get_name;
    b.buffer_type.iface.alloc_buffer  = dummy_backend_buffer_type_alloc_buffer;
    b.buffer_type.iface.get_alignment = dummy_backend_buffer_type_get_alignment;
    b.buffer_type.iface.get_max_size  = dummy_backend_buffer_type_get_max_size;
    b.buffer_type.iface.is_host       = dummy_backend_buffer_type_is_host;
    return b;
}

//
// test utilities

struct test_context_with_graph {
    ggml_context *   ctx;
    ggml_cgraph *    graph;
    ggml_context_ptr ctx_ptr;
};

static test_context_with_graph make_context() {
    ggml_init_params params{};
    params.mem_size = 48 * ggml_tensor_overhead() + ggml_graph_overhead();
    params.no_alloc = true;

    ggml_context *   ctx     = ggml_init(params);
    ggml_context_ptr ctx_ptr = ggml_context_ptr(ctx);
    ggml_cgraph *    graph   = ggml_new_graph(ctx);
    return { ctx, graph, std::move(ctx_ptr) };
}

static ggml_tensor * make_input_1d(ggml_context * ctx, int64_t n_elements) {
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_elements);
    ggml_set_input(t);
    return t;
}

static ggml_tensor * make_input_with_size(ggml_context * ctx, size_t size_bytes) {
    GGML_ASSERT(size_bytes % 4 == 0);
    return make_input_1d(ctx, size_bytes / 4);
}

static void assign_names(ggml_context * ctx, const char * prefix = "x") {
    int i = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        ggml_format_name(t, "%s%d", prefix, i++);
    }
}

static int get_leaf_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_leafs; ++i) {
        if (strncmp(graph->leafs[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "leaf not found: %s\n", tensor_name);
    return -1;
}

static int get_node_id(ggml_cgraph * graph, const char * tensor_name) {
    for (int i = 0; i < graph->n_nodes; ++i) {
        if (strncmp(graph->nodes[i]->name, tensor_name, GGML_MAX_NAME) == 0) {
            return i;
        }
    }
    fprintf(stderr, "node not found: %s", tensor_name);
    return -1;
}

static ggml_gallocr_ptr allocate_graph(ggml_cgraph * graph, ggml_tensor * out, ggml_backend_buffer_type_t buft) {
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_gallocr_ptr galloc = ggml_gallocr_ptr(ggml_gallocr_new(buft));
    bool             result = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(result);
    return galloc;
}

//
// correctness checks for result allocations

static void check_all_allocated(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
}

static void check_max_size(ggml_context * ctx) {
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        auto * buft     = ggml_backend_buffer_get_type(t->buffer);
        size_t max_size = ggml_backend_buft_get_max_size(buft);
        size_t offset   = (char *) t->data - (char *) ggml_backend_buffer_get_base(t->buffer);
        GGML_ASSERT(t->data >= ggml_backend_buffer_get_base(t->buffer));
        GGML_ASSERT((size_t) offset + ggml_nbytes(t) <= max_size);
    }
}

static bool can_reuse_memory(ggml_cgraph * graph, int current_i, ggml_tensor * current, ggml_tensor * other) {
    if (other->flags & GGML_TENSOR_FLAG_OUTPUT) {
        return false;
    }
    // Check if `other` is still "alive", ie. an input to any node after the `current` op
    for (int i = current_i; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            if (t == current && ggml_op_can_inplace(t->op)) {
                continue;
            }
            if (t->src[s] == other) {
                return false;
            }
            if (t->src[s] && t->src[s]->view_src == other) {
                return false;
            }
        }
    }
    return true;
}

static bool memory_overlap(ggml_tensor * a, ggml_tensor * b) {
    if (a->buffer != b->buffer) {
        return false;
    }
    int64_t a0 = (int64_t) a->data;
    int64_t a1 = a0 + ggml_nbytes(a);
    int64_t b0 = (int64_t) b->data;
    int64_t b1 = b0 + ggml_nbytes(b);
    return a1 > b0 && b1 > a0;
}

static ggml_tensor * get_view_source(ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

static void check_no_overlap(ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        for (int j = 0; j < i; ++j) {
            ggml_tensor * t = ggml_graph_node(graph, i);
            ggml_tensor * o = ggml_graph_node(graph, j);
            GGML_ASSERT(t != o);

            if (get_view_source(t) == get_view_source(o)) {
                continue;
            }
            if (memory_overlap(t, o)) {
                GGML_ASSERT(can_reuse_memory(graph, i, t, o));
            }
        }
    }
}

//
// test cases

// Scenario where the first backend buffer is completely exhausted and there are further
// tensors which require a second buffer
static void test_max_size_too_many_tensors() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[7];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_mul(ctx, x[0], x[1]);
    x[4] = ggml_add(ctx, x[1], x[2]);
    x[5] = ggml_add(ctx, x[3], x[0]);
    x[6] = ggml_add(ctx, x[4], x[5]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[6], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 16 + 16);
}

// Scenario where there is some space left in the first buffer, but not enough to accommodate
// a larger tensor, so a second buffer is required
static void test_max_size_tensor_too_large() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 16);    // chunk 0, [0 , 16)
    x[1] = make_input_with_size(ctx, 8);     // chunk 0, [16, 24)
    x[2] = ggml_concat(ctx, x[0], x[1], 0);  // chunk 1, [0 , 24)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 24);
}

// Scenario where a single tensor exceeds the max buffer size - in this case the allocator
// should try to create a bigger buffer anyway, and wait for the backend to throw an error.
// Backends may report an artificially lower max size in some cases for compatibility reasons.
static void test_tensor_larger_than_max_size() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[1], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() == 24);
}

// This test assumes a max of 16 buffer chunks, and tries to allocate tensors that would
// require more. Expectation is that the last buffer should grow to fit everything,
// leaving it to the backend to error out if it can't allocate that much.
static void test_not_enough_chunks() {
    const int max_chunks = 16;
    const int max_size   = 8;

    dummy_backend backend      = dummy_backend_init(max_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[max_chunks + 1];
    for (int i = 0; i < max_chunks + 1; ++i) {
        x[i] = make_input_with_size(ctx, max_size);
    }
    ggml_tensor * acc = x[0];
    for (int i = 0; i < max_chunks; ++i) {
        acc = ggml_add(ctx, acc, x[i + 1]);
    }
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, acc, &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() > max_chunks * max_size);
}

// Fill up leftover unallocated space of a chunk after allocating a large tensor that
// requires a new chunk.
static void test_fill_leftover_space() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = ggml_pad(ctx, x[0], 2, 0, 0, 0);
    x[3] = ggml_mean(ctx, x[1]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[3], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 12 + 16);
}

// Check that views don't require any extra memory
static void test_view_inplace() {
    dummy_backend backend      = dummy_backend_init(32);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[6];
    x[0] = make_input_1d(ctx, 4);                // chunk 0, [0, 16)
    x[1] = ggml_reshape_2d(ctx, x[0], 2, 2);     // view of x0
    x[2] = ggml_permute(ctx, x[1], 1, 0, 2, 3);  // view of x0
    x[3] = ggml_view_1d(ctx, x[2], 2, 4);        // view of x0
    x[4] = make_input_1d(ctx, 2);                // chunk 0, [16, 24)
    x[5] = ggml_add(ctx, x[3], x[4]);            // reuse (inplace add)
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[5], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 24);
}

static void test_reuse_and_free() {
    dummy_backend backend      = dummy_backend_init(40);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 24);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = ggml_add(ctx, x[1], x[2]);        // reuse, free x2
    x[4] = ggml_pad(ctx, x[0], 2, 0, 0, 0);  // alloc new buffer, free x0
    x[5] = ggml_scale(ctx, x[4], 2.0f);      // alloc from free block
    x[6] = ggml_add(ctx, x[4], x[5]);        // reuse, free x5
    x[7] = ggml_view_1d(ctx, x[6], 2, 8);    // view
    x[8] = ggml_add(ctx, x[3], x[7]);        // reuse
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 40 + 32 + 32);
}

static void test_merge_free_block(size_t max_buffer_size) {
    dummy_backend backend      = dummy_backend_init(max_buffer_size);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = make_input_with_size(ctx, 16);
    x[2] = make_input_with_size(ctx, 16);
    x[3] = ggml_mean(ctx, x[0]);
    x[4] = ggml_mean(ctx, x[1]);
    x[5] = ggml_pad(ctx, x[2], 2, 0, 0, 0);
    x[6] = ggml_add(ctx, x[3], x[4]);
    x[7] = ggml_pad(ctx, x[6], 5, 0, 0, 0);
    x[8] = ggml_add(ctx, x[5], x[7]);
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[8], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend.context->allocated_total() <= 32 + 32 + 24);
}

// Check that freeing a zero-size tensor whose address lies inside a free block does not stop that block from merging with its neighbours
static void test_free_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[10];
    x[0]  = make_input_with_size(ctx, 16);      // [0, 16)
    x[1]  = make_input_1d(ctx, 0);              // zero-size, at 16
    x[2]  = make_input_with_size(ctx, 16);      // [16, 32)
    x[3]  = ggml_pad(ctx, x[0], 1, 0, 0, 0);    // [32, 56), frees x0
    x[4]  = ggml_cont(ctx, x[1]);               // x1 is visited before x2, so it is allocated at 16
    x[5]  = ggml_pad(ctx, x[2], 1, 0, 0, 0);    // [56, 80), frees x2: [0, 32) is free
    x[6]  = ggml_cont(ctx, x[1]);               // frees x1 inside the free block [0, 32)
    x[7]  = ggml_concat(ctx, x[3], x[5], 0);    // [80, 120), frees x3 and x5: [0, 80) is free
    x[8]  = ggml_mean(ctx, x[7]);               // [0, 8), frees x7: [8, inf) is free
    x[9]  = ggml_pad(ctx, x[8], 31, 0, 0, 0);   // 128 bytes, fits at 8
    assign_names(ctx);

    for (int i : { 3, 4, 5, 6 }) {
        ggml_build_forward_expand(graph, x[i]);
    }
    ggml_gallocr_ptr galloc = allocate_graph(graph, x[9], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() <= 136);
}

// Check that previously allocated but freed memory is preferred over allocating
// additional memory, even if the remaining space in a chunk would match tensor size better
static void test_prefer_already_allocated_memory() {
    dummy_backend backend      = dummy_backend_init(32, /*align*/ 4);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 24);  // [24b][8b unused]
    x[1] = ggml_mean(ctx, x[0]);           // [24b free][4b][4b unused]
    x[2] = ggml_mean(ctx, x[1]);           // should be allocated in the 24b block
    assign_names(ctx);

    ggml_gallocr_ptr galloc = allocate_graph(graph, x[2], &backend.buffer_type);
    check_all_allocated(graph);
    check_no_overlap(graph);
    GGML_ASSERT(backend.context->allocated_total() <= 28);
}

// test for allocating on multiple devices with some tensors in the graph
// allocated externally (not by gallocr).
static void test_multiple_buffer_types() {
    dummy_backend backend_a = dummy_backend_init(32);
    dummy_backend backend_b = dummy_backend_init(SIZE_MAX);

    auto [ctx_a, _a, ctx_a_ptr] = make_context();
    auto [ctx_b, _b, ctx_b_ptr] = make_context();
    auto [ctx, graph, ctx_ptr]  = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx_a, 16);
    a[1] = make_input_with_size(ctx_a, 16);
    assign_names(ctx_a, "a");

    ggml_tensor * b[2];
    b[0] = make_input_with_size(ctx_b, 24);
    b[1] = make_input_with_size(ctx_b, 4);
    assign_names(ctx_b, "b");

    ggml_tensor * x[9];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_mul(ctx, x[0], a[0]);
    x[2] = ggml_pad(ctx, x[1], 2, 0, 0, 0);
    x[3] = ggml_mul(ctx, x[2], b[0]);
    x[4] = ggml_mean(ctx, x[3]);
    x[5] = ggml_add(ctx, x[4], b[1]);
    x[6] = ggml_pad(ctx, x[5], 3, 0, 0, 0);
    x[7] = ggml_add(ctx, x[6], a[1]);
    x[8] = ggml_scale(ctx, x[7], 2.0f);
    assign_names(ctx, "x");

    ggml_backend_buffer_ptr    buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx_a, &backend_a.buffer_type));
    ggml_backend_buffer_ptr    buf_b(ggml_backend_alloc_ctx_tensors_from_buft(ctx_b, &backend_b.buffer_type));
    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };

    // assign buffer types manually to avoid extra complexity from backend scheduler
    ggml_set_output(x[8]);
    ggml_build_forward_expand(graph, x[8]);

    GGML_ASSERT(graph->n_leafs == 5);
    int leaf_buffer_ids[5];
    leaf_buffer_ids[get_leaf_id(graph, "a0")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "a1")] = 0;
    leaf_buffer_ids[get_leaf_id(graph, "b0")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "b1")] = 1;
    leaf_buffer_ids[get_leaf_id(graph, "x0")] = 0;

    GGML_ASSERT(graph->n_nodes == 8);
    int node_buffer_ids[8];
    node_buffer_ids[get_node_id(graph, "x1")] = 0;
    node_buffer_ids[get_node_id(graph, "x2")] = 0;
    node_buffer_ids[get_node_id(graph, "x3")] = 1;
    node_buffer_ids[get_node_id(graph, "x4")] = 1;
    node_buffer_ids[get_node_id(graph, "x5")] = 1;
    node_buffer_ids[get_node_id(graph, "x6")] = 1;
    node_buffer_ids[get_node_id(graph, "x7")] = 0;
    node_buffer_ids[get_node_id(graph, "x8")] = 0;

    ggml_gallocr_ptr galloc(ggml_gallocr_new_n(bufts, 2));
    ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    ggml_gallocr_alloc_graph(galloc.get(), graph);

    check_all_allocated(graph);
    check_no_overlap(graph);
    check_max_size(ctx);
    GGML_ASSERT(backend_a.context->allocated_total() <= 32 + 32 + 24);
    GGML_ASSERT(backend_b.context->allocated_total() <= 32 + 24);
}

static void test_buffer_size_zero() {
    dummy_backend backend_a    = dummy_backend_init(SIZE_MAX);
    dummy_backend backend_b    = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);

    ggml_set_output(x[1]);
    ggml_build_forward_expand(graph, x[1]);

    int leaf_buffer_ids[1] = { 0 };
    int node_buffer_ids[1] = { 0 };

    ggml_backend_buffer_type_t bufts[2] = { &backend_a.buffer_type, &backend_b.buffer_type };
    ggml_gallocr_ptr           galloc   = ggml_gallocr_ptr(ggml_gallocr_new_n(bufts, 2));
    bool                       res1     = ggml_gallocr_reserve_n(galloc.get(), graph, node_buffer_ids, leaf_buffer_ids);
    bool                       res2     = ggml_gallocr_alloc_graph(galloc.get(), graph);
    GGML_ASSERT(res1 && res2);

    check_all_allocated(graph);
    GGML_ASSERT(backend_a.context->allocated_total() == 16);
    GGML_ASSERT(backend_b.context->allocated_total() == 0);
}

// Test re-using gallocr for a different graph. The new graph has the same
// total size, but one of the chunks is larger, so reallocation is required.
static void test_reallocation() {
    dummy_backend    backend = dummy_backend_init(32, /*align*/ 4);
    ggml_gallocr_ptr galloc;
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[4];
        x[0] = make_input_with_size(ctx, 24);
        x[1] = make_input_with_size(ctx, 16);
        x[2] = ggml_view_1d(ctx, x[0], 4, 0);
        x[3] = ggml_add(ctx, x[2], x[1]);
        assign_names(ctx);

        galloc = allocate_graph(graph, x[3], &backend.buffer_type);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * x[3];
        x[0] = make_input_with_size(ctx, 20);
        x[1] = make_input_with_size(ctx, 20);
        x[2] = ggml_add(ctx, x[0], x[1]);
        assign_names(ctx);
        ggml_set_output(x[2]);
        ggml_build_forward_expand(graph, x[2]);

        bool result = ggml_gallocr_alloc_graph(galloc.get(), graph);
        GGML_ASSERT(result);
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() == 40);
    }
}

// A size-only query must not certify tensor assignments whose backing buffers
// have never been allocated (or are still sized for a previous graph).
static void test_measure_then_allocate() {
    for (bool preallocate : { false, true }) {
        dummy_backend backend = dummy_backend_init(SIZE_MAX);
        ggml_gallocr_ptr galloc(ggml_gallocr_new(&backend.buffer_type));
        if (preallocate) {
            auto [ctx, graph, ctx_ptr] = make_context();
            auto * x = make_input_with_size(ctx, 16);
            auto * y = ggml_scale(ctx, x, 2.0f);
            ggml_set_output(y);
            ggml_build_forward_expand(graph, y);
            GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        }
        const size_t before = backend.context->allocated_total();
        auto [ctx, graph, ctx_ptr] = make_context();
        auto * x = make_input_with_size(ctx, 128);
        auto * y = ggml_scale(ctx, x, 2.0f);
        ggml_set_output(y);
        ggml_build_forward_expand(graph, y);
        assign_names(ctx);
        size_t measured = 0;
        ggml_gallocr_reserve_n_size(galloc.get(), graph, nullptr, nullptr, &measured);
        GGML_ASSERT(measured > before);
        GGML_ASSERT(backend.context->allocated_total() == before);
        GGML_ASSERT(ggml_gallocr_alloc_graph(galloc.get(), graph));
        check_all_allocated(graph);
        GGML_ASSERT(backend.context->allocated_total() >= measured);
    }
}

static void test_backend_graph_optimize(ggml_backend_t /*backend*/, ggml_cgraph * graph, ggml_backend_graph_optimize_params * params) {
    GGML_ASSERT(graph->n_nodes == 3);
    params->add_alloc_dep(params->user_data, graph->nodes[0], graph->nodes[2]);
}

static bool graph_reuses_allocation(bool add_alloc_dep) {
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 16);
    x[1] = ggml_scale(ctx, x[0], 2.0f);
    x[2] = ggml_scale(ctx, x[1], 2.0f);
    x[3] = ggml_scale(ctx, x[2], 2.0f);

    ggml_set_output(x[3]);
    ggml_build_forward_expand(graph, x[3]);

    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    if (add_alloc_dep) {
        backend.context->backend.iface.graph_optimize = test_backend_graph_optimize;
    }

    ggml_backend_t             backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft        = &backend.buffer_type;
    ggml_backend_sched_ptr     sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 8, false, true));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));

    return x[1]->data == x[2]->data;
}

static void test_graph_optimize_alloc_dep() {
    GGML_ASSERT(graph_reuses_allocation(false));
    GGML_ASSERT(!graph_reuses_allocation(true));
}

static ggml_backend_buffer_t scheduler_copy_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * data = new std::vector<uint8_t>(size);
    ggml_backend_buffer_i iface{};
    iface.free_buffer = [](ggml_backend_buffer_t buffer) {
        delete (std::vector<uint8_t> *) buffer->context;
    };
    iface.get_base = [](ggml_backend_buffer_t buffer) -> void * {
        return ((std::vector<uint8_t> *) buffer->context)->data();
    };
    iface.memset_tensor = [](ggml_backend_buffer_t, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
        memset((char *) tensor->data + offset, value, size);
    };
    iface.set_tensor = [](ggml_backend_buffer_t, ggml_tensor * tensor, const void * src, size_t offset, size_t size) {
        memcpy((char *) tensor->data + offset, src, size);
    };
    iface.get_tensor = [](ggml_backend_buffer_t, const ggml_tensor * tensor, void * dst, size_t offset, size_t size) {
        memcpy(dst, (char *) tensor->data + offset, size);
    };
    iface.clear = [](ggml_backend_buffer_t buffer, uint8_t value) {
        auto & data = *(std::vector<uint8_t> *) buffer->context;
        std::fill(data.begin(), data.end(), value);
    };
    return ggml_backend_buffer_init(buft, iface, data, size);
}

struct scheduler_copy_state {
    struct copy {
        ggml_tensor * dst;
        const void * data;
        size_t size;
    };
    ggml_tensor * input = nullptr;
    ggml_tensor * activation = nullptr;
    ggml_tensor * weight = nullptr;
    std::vector<std::vector<uint8_t>> snapshots;
    std::vector<copy> queued;
    int mode = 0;
    int input_calls = 0;
    int weight_calls = 0;
    int consumed = 0;
};

static ggml_status scheduler_copy_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto & state = *(scheduler_copy_state *) backend->context;
    for (const auto & copy : state.queued) {
        ggml_backend_tensor_set(copy.dst, copy.data, 0, copy.size);
        ++state.consumed;
    }
    state.queued.clear();
    for (int i = 0; i < graph->n_nodes; ++i) {
        ggml_tensor * node = graph->nodes[i];
        if (ggml_is_view(node) || node->op == GGML_OP_NONE) {
            continue;
        }
        GGML_ASSERT(node->type == GGML_TYPE_F32);
        auto * dst = (float *) node->data;
        const auto * src = (const float *) node->src[0]->data;
        for (int64_t j = 0; j < ggml_nelements(node); ++j) {
            if (node->op == GGML_OP_SCALE) {
                dst[j] = src[j] * ggml_get_op_params_f32(node, 0);
            } else {
                GGML_ASSERT(node->op == GGML_OP_ADD);
                dst[j] = src[j] + ((const float *) node->src[1]->data)[j];
            }
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void test_borrowed_arena() {
    alignas(128) char first[384] = {};
    alignas(128) char second[256] = {};
    ggml_borrowed_arena arena({{first, sizeof(first)}, {second, sizeof(second)}});
    size_t a_size = 0, b_size = 0, c_size = 0;
    void * a = arena.alloc(129, &a_size);
    void * b = arena.alloc(128, &b_size);
    void * c = arena.alloc(129, &c_size);
    GGML_ASSERT(a == first && a_size == 256);
    GGML_ASSERT(b == first + 256 && b_size == 128);
    GGML_ASSERT(c == second && c_size == 256);
    size_t size = 0;
    GGML_ASSERT(!arena.alloc(1, &size));
    GGML_ASSERT(!arena.alloc(SIZE_MAX, &size));
    GGML_ASSERT(!arena.free(a, a_size));
    GGML_ASSERT(!arena.free(c, 128));
    GGML_ASSERT(arena.free(c, c_size));
    GGML_ASSERT(arena.free(b, b_size));
    GGML_ASSERT(arena.free(a, a_size));
    GGML_ASSERT(arena.empty());
    GGML_ASSERT(!arena.alloc(385, &size));
    GGML_ASSERT(arena.alloc(384, &size) == first && size == 384);
    auto probe = arena;
    GGML_ASSERT(probe.alloc(256, &size) == second);
    GGML_ASSERT(!probe.alloc(1, &size));
    GGML_ASSERT(arena.free(first, 384));
    GGML_ASSERT(arena.empty());
}

static void test_scheduler_borrowed_buffer() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer = scheduler_copy_alloc_buffer;
    backend.context->backend.iface.graph_compute = scheduler_copy_graph_compute;
    scheduler_copy_state state;
    backend.context->backend.context = &state;
    ggml_backend_t backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft = &backend.buffer_type;
    ggml_backend_buffer_ptr parent(ggml_backend_buft_alloc_buffer(buft, 4096));
    auto & data = *(std::vector<uint8_t> *) parent->context;
    std::fill(data.begin(), data.end(), 0xa5);
    ggml_backend_buffer_ptr view(ggml_backend_buffer_view(parent.get(), 128, 512));
    GGML_ASSERT(view);
    GGML_ASSERT(!ggml_backend_buffer_view(parent.get(), 1, 512));
    GGML_ASSERT(!ggml_backend_buffer_view(parent.get(), 4096, 1));
    GGML_ASSERT(!ggml_backend_buffer_view(parent.get(), SIZE_MAX, 1));
    GGML_ASSERT(!ggml_backend_buffer_view(parent.get(), 128, SIZE_MAX));
    ggml_backend_buffer_clear(view.get(), 0x3c);
    for (size_t i = 0; i < data.size(); ++i) {
        GGML_ASSERT(data[i] == (i >= 128 && i < 640 ? 0x3c : 0xa5));
    }
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 48, false, false));
    uint64_t epoch = ggml_backend_sched_get_alloc_epoch(sched.get());
    GGML_ASSERT(ggml_backend_sched_set_buffer(sched.get(), backend_ptr, view.get()));
    GGML_ASSERT(ggml_backend_sched_get_alloc_epoch(sched.get()) != epoch);
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * input = make_input_1d(ctx, 16);
        ggml_tensor * output = ggml_scale(ctx, input, 3.0f);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        GGML_ASSERT(!ggml_backend_sched_set_buffer(sched.get(), backend_ptr, nullptr));
        GGML_ASSERT(ggml_backend_sched_get_buffer_size(sched.get(), backend_ptr) == 512);
        for (ggml_tensor * tensor : { input, output }) {
            GGML_ASSERT(tensor->buffer == parent.get());
            GGML_ASSERT((uint8_t *) tensor->data >= data.data() + 128);
            GGML_ASSERT((uint8_t *) tensor->data + ggml_nbytes(tensor) <= data.data() + 640);
        }
        float values[16];
        for (int i = 0; i < 16; ++i) {
            values[i] = i + 1;
        }
        ggml_backend_tensor_set(input, values, 0, sizeof(values));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        float actual[16];
        ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
        for (int i = 0; i < 16; ++i) {
            GGML_ASSERT(actual[i] == 3.0f * values[i]);
        }
    }
    ggml_backend_sched_reset(sched.get());
    ggml_backend_buffer_ptr view_second(ggml_backend_buffer_view(parent.get(), 768, 512));
    GGML_ASSERT(view_second);
    ggml_backend_buffer_t chunks[] = { view.get(), view_second.get() };
    GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, chunks, 2));
    chunks[1] = view.get();
    GGML_ASSERT(!ggml_backend_sched_set_buffers(sched.get(), backend_ptr, chunks, 2));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * input_a = make_input_1d(ctx, 96);
        ggml_tensor * input_b = make_input_1d(ctx, 96);
        ggml_tensor * output = ggml_add(ctx, input_a, input_b);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        GGML_ASSERT(ggml_backend_sched_get_buffer_size(sched.get(), backend_ptr) == 1024);
        GGML_ASSERT(input_a->data != input_b->data);
        for (ggml_tensor * tensor : { input_a, input_b, output }) {
            const uint8_t * base = (uint8_t *) tensor->data;
            const uint8_t * end = base + ggml_nbytes(tensor);
            GGML_ASSERT(tensor->buffer == parent.get());
            GGML_ASSERT((base >= data.data() + 128 && end <= data.data() + 640) ||
                        (base >= data.data() + 768 && end <= data.data() + 1280));
        }
        float values[96];
        for (int i = 0; i < 96; ++i) {
            values[i] = i + 1;
        }
        ggml_backend_tensor_set(input_a, values, 0, sizeof(values));
        ggml_backend_tensor_set(input_b, values, 0, sizeof(values));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        float actual[96];
        ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
        for (int i = 0; i < 96; ++i) {
            GGML_ASSERT(actual[i] == 2.0f * values[i]);
        }
    }
    ggml_backend_sched_reset(sched.get());
    ggml_backend_buffer_ptr small(ggml_backend_buffer_view(parent.get(), 128, 128));
    ggml_backend_buffer_t uneven[] = {small.get(), view_second.get()};
    GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, uneven, 2));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * input = make_input_1d(ctx, 96);
        ggml_tensor * output = ggml_scale(ctx, input, 3.0f);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        GGML_ASSERT((uint8_t *) input->data >= data.data() + 768);
        GGML_ASSERT((uint8_t *) input->data + ggml_nbytes(input) <= data.data() + 1280);
        float values[96];
        std::fill(values, values + 96, 2.0f);
        ggml_backend_tensor_set(input, values, 0, sizeof(values));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(output, values, 0, sizeof(values));
        for (float value : values) { GGML_ASSERT(value == 6.0f); }
    }
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(ggml_backend_sched_set_buffer(sched.get(), backend_ptr, view.get()));
    {
        auto [ctx, graph, ctx_ptr] = make_context();
        ggml_tensor * input = make_input_1d(ctx, 512);
        ggml_tensor * output = ggml_scale(ctx, input, 3.0f);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        size_t measured = 0;
        ggml_backend_sched_reserve_size(sched.get(), graph, &measured);
        GGML_ASSERT(measured > 512);
        GGML_ASSERT(!ggml_backend_sched_alloc_graph(sched.get(), graph));
        GGML_ASSERT(!input->data && !output->data);
        ggml_backend_sched_reset(sched.get());
        GGML_ASSERT(ggml_backend_sched_set_buffer(sched.get(), backend_ptr, nullptr));
        GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
        GGML_ASSERT(input->buffer != parent.get());
        GGML_ASSERT(output->buffer != parent.get());
        ggml_backend_buffer_ptr owned_view(ggml_backend_buffer_view(input->buffer, 0, 512));
        GGML_ASSERT(owned_view);
        ggml_backend_sched_reset(sched.get());
        GGML_ASSERT(!ggml_backend_sched_set_buffer(sched.get(), backend_ptr, owned_view.get()));
    }
    sched.reset();
    view.reset();
    view_second.reset();
    for (size_t i = 0; i < data.size(); ++i) {
        if ((i < 128 || i >= 640) && (i < 768 || i >= 1280)) {
            GGML_ASSERT(data[i] == 0xa5);
        }
    }
}

// A plan under given chunk sizes says beforehand whether borrowed chunks can hold the graph, and what the last one needs.
static void test_scheduler_plan_fits_buffers() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t size) {
        ++((dummy_backend_context *) buft->context)->alloc_buffer_calls;
        return scheduler_copy_alloc_buffer(buft, size);
    };
    backend.context->backend.iface.graph_compute = scheduler_copy_graph_compute;
    scheduler_copy_state state;
    backend.context->backend.context = &state;
    ggml_backend_t backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft = &backend.buffer_type;
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 48, false, false));
    auto [ctx, graph, ctx_ptr] = make_context();
    // two tensors of 384 bytes live at once, both larger than the 128-byte chunks
    ggml_tensor * input_a = make_input_1d(ctx, 96);
    ggml_tensor * input_b = make_input_1d(ctx, 96);
    ggml_tensor * output = ggml_add(ctx, input_a, input_b);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);

    size_t limits[3] = { 128, 128, 512 };
    size_t used[3] = {};
    int n_used = 0;
    GGML_ASSERT(!ggml_backend_sched_plan_fits_buffers(sched.get(), backend_ptr, limits, 3, used, &n_used)); // no graph yet
    size_t measured = 0;
    ggml_backend_sched_reserve_size(sched.get(), graph, &measured);
    GGML_ASSERT(!ggml_backend_sched_plan_fits_buffers(sched.get(), backend_ptr, limits, 3, used, &n_used));
    GGML_ASSERT(n_used > 3);
    limits[2] = 4096;
    GGML_ASSERT(ggml_backend_sched_plan_fits_buffers(sched.get(), backend_ptr, limits, 3, used, &n_used));
    GGML_ASSERT(n_used == 3 && used[2] >= 768 && used[2] < 4096);
    const size_t need = used[2];
    limits[2] = need + 8;
    GGML_ASSERT(ggml_backend_sched_plan_fits_buffers(sched.get(), backend_ptr, limits, 3, used, &n_used));
    GGML_ASSERT(used[2] == need);
    GGML_ASSERT(backend.context->alloc_buffer_calls == 0);
    ggml_backend_sched_reset(sched.get());

    // the reserve agrees with the plan: too small fails, the planned size holds
    ggml_backend_buffer_ptr parent(ggml_backend_buft_alloc_buffer(buft, 256));
    ggml_backend_buffer_ptr first(ggml_backend_buffer_view(parent.get(), 0, 128));
    ggml_backend_buffer_ptr second(ggml_backend_buffer_view(parent.get(), 128, 128));
    for (size_t size : { (size_t) 512, need + 8 }) {
        ggml_backend_buffer_ptr owned(ggml_backend_buft_alloc_buffer(buft, size));
        ggml_backend_buffer_t chunks[] = { first.get(), second.get(), owned.get() };
        GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, chunks, 3));
        GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph) == (size > 512));
        ggml_backend_sched_reset(sched.get());
        GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, nullptr, 0));
    }

    // a declined plan leaves the limits as they were: the graph still gets a buffer of its own
    limits[2] = 512;
    ggml_backend_sched_reserve_size(sched.get(), graph, &measured);
    GGML_ASSERT(!ggml_backend_sched_plan_fits_buffers(sched.get(), backend_ptr, limits, 3, used, &n_used));
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_buffer_size(sched.get(), backend_ptr) == measured);
}

static void test_scheduler_borrowed_preflight() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer = [](ggml_backend_buffer_type_t buft, size_t size) {
        ++((dummy_backend_context *) buft->context)->alloc_buffer_calls;
        return scheduler_copy_alloc_buffer(buft, size);
    };
    backend.context->backend.iface.graph_compute = scheduler_copy_graph_compute;
    scheduler_copy_state state;
    backend.context->backend.context = &state;
    ggml_backend_t backend_ptr = &backend.context->backend;
    ggml_backend_buffer_type_t buft = &backend.buffer_type;
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(&backend_ptr, &buft, 1, 48, false, false));
    auto [ctx, graph, ctx_ptr] = make_context();
    ggml_tensor * input_a = make_input_1d(ctx, 96);
    ggml_tensor * input_b = make_input_1d(ctx, 96);
    ggml_tensor * output = ggml_add(ctx, input_a, input_b);
    ggml_set_output(output);
    ggml_build_forward_expand(graph, output);
    size_t measured = 0;
    ggml_backend_sched_reserve_size(sched.get(), graph, &measured);
    GGML_ASSERT(measured > 512 && backend.context->alloc_buffer_calls == 0);
    ggml_backend_sched_reset(sched.get());

    ggml_backend_buffer_ptr parent(ggml_backend_buft_alloc_buffer(buft, 4096));
    ggml_backend_buffer_ptr owned(ggml_backend_buft_alloc_buffer(buft, 512));
    ggml_backend_buffer_ptr first(ggml_backend_buffer_view(parent.get(), 128, 512));
    ggml_backend_buffer_ptr second(ggml_backend_buffer_view(parent.get(), 768, 512));
    ggml_backend_buffer_clear(parent.get(), 0xa5);
    ggml_backend_buffer_t chunks[] = { first.get(), second.get(), owned.get() };
    GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, chunks, 3));
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
    GGML_ASSERT(backend.context->alloc_buffer_calls == 2);
    auto & data = *(std::vector<uint8_t> *) parent->context;
    for (uint8_t value : data) { GGML_ASSERT(value == 0xa5); }

    // Return preflight views before any cache writer uses those cells.
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, nullptr, 0));
    ggml_backend_buffer_clear(first.get(), 0x77);
    first.reset();
    owned.reset();
    owned.reset(ggml_backend_buft_alloc_buffer(buft, 1024));
    ggml_backend_buffer_t next[] = { second.get(), owned.get() };
    GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, next, 2));
    GGML_ASSERT(ggml_backend_sched_reserve(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(backend.context->alloc_buffer_calls == 3);
    float values[96];
    for (int i = 0; i < 96; ++i) { values[i] = i + 1; }
    ggml_backend_tensor_set(input_a, values, 0, sizeof(values));
    ggml_backend_tensor_set(input_b, values, 0, sizeof(values));
    GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
    float actual[96];
    ggml_backend_tensor_get(output, actual, 0, sizeof(actual));
    for (int i = 0; i < 96; ++i) { GGML_ASSERT(actual[i] == 2.0f * values[i]); }
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(ggml_backend_sched_set_buffers(sched.get(), backend_ptr, nullptr, 0));
    ggml_backend_buffer_clear(second.get(), 0);
    for (size_t i = 0; i < data.size(); ++i) {
        GGML_ASSERT(data[i] == (i >= 128 && i < 640 ? 0x77 : i >= 768 && i < 1280 ? 0 : 0xa5));
    }
}

static bool scheduler_copy_input(ggml_backend_t, const ggml_tensor * src, ggml_tensor * dst, void * user_data) {
    auto & state = *(scheduler_copy_state *) user_data;
    GGML_ASSERT(src == state.input || src == state.activation);
    GGML_ASSERT(ggml_backend_buffer_get_usage(src->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    GGML_ASSERT(state.weight_calls == 0);
    ++state.input_calls;
    if (state.mode == 1) {
        return false;
    }
    state.snapshots.emplace_back(ggml_nbytes(src));
    auto & snapshot = state.snapshots.back();
    ggml_backend_tensor_get(src, snapshot.data(), 0, snapshot.size());
    state.queued.push_back({ dst, snapshot.data(), snapshot.size() });
    // Reuse the CPU input before the queued destination upload consumes its snapshot.
    const float overwritten[] = { -1000, -1000, -1000, -1000 };
    ggml_backend_tensor_set(src == state.input ? state.input : state.activation, overwritten, 0, sizeof(overwritten));
    return true;
}

static bool scheduler_copy_weight(ggml_backend_t, const ggml_tensor * src, ggml_tensor *, ggml_cgraph *, void * user_data) {
    auto & state = *(scheduler_copy_state *) user_data;
    GGML_ASSERT(src == state.weight);
    GGML_ASSERT(ggml_backend_buffer_get_usage(src->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    GGML_ASSERT(state.input_calls == (state.mode == 0 ? 0 : 2));
    ++state.weight_calls;
    return false;
}

static void test_scheduler_input_copy() {
    // Exclusive dummy buffer types force transfers that two ordinary CPU backends elide.
    dummy_backend source = dummy_backend_init(SIZE_MAX);
    dummy_backend destination = dummy_backend_init(SIZE_MAX);
    scheduler_copy_state state;
    for (dummy_backend * backend : { &source, &destination }) {
        backend->buffer_type.iface.alloc_buffer = scheduler_copy_alloc_buffer;
        backend->context->backend.iface.graph_compute = scheduler_copy_graph_compute;
        backend->context->backend.context = &state;
    }
    auto [ctx, graph, ctx_ptr] = make_context();
    state.input = make_input_1d(ctx, 4);
    state.activation = ggml_scale(ctx, state.input, 2.0f);
    state.weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4);
    ggml_tensor * combined = ggml_add(ctx, state.weight, state.activation);
    ggml_tensor * out = ggml_add(ctx, combined, state.input);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);

    ggml_backend_buffer_ptr weights(ggml_backend_buft_alloc_buffer(&source.buffer_type, ggml_nbytes(state.weight)));
    ggml_tallocr allocator = ggml_tallocr_new(weights.get());
    ggml_tallocr_alloc(&allocator, state.weight);
    ggml_backend_buffer_set_usage(weights.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    const float weight[] = { 3, 5, 7, 11 };
    ggml_backend_tensor_set(state.weight, weight, 0, sizeof(weight));

    ggml_backend_t backends[] = { &destination.context->backend, &source.context->backend };
    ggml_backend_buffer_type_t bufts[] = { &destination.buffer_type, &source.buffer_type };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, bufts, 2, 48, false, false));
    for (ggml_tensor * tensor : { state.input, state.activation, state.weight }) {
        ggml_backend_sched_set_tensor_backend(sched.get(), tensor, backends[1]);
    }
    for (ggml_tensor * tensor : { combined, out }) {
        ggml_backend_sched_set_tensor_backend(sched.get(), tensor, backends[0]);
    }
    GGML_ASSERT(ggml_backend_dev_type(ggml_backend_get_device(backends[1])) == GGML_BACKEND_DEVICE_TYPE_CPU);
    ggml_backend_sched_set_copy_callback(sched.get(), scheduler_copy_weight, &state);
    GGML_ASSERT(ggml_backend_sched_alloc_graph(sched.get(), graph));
    GGML_ASSERT(ggml_backend_sched_get_n_splits(sched.get()) == 2);
    for (int mode : { 0, 1, 2, 0 }) {
        state.mode = mode;
        state.input_calls = state.weight_calls = state.consumed = 0;
        state.snapshots.clear();
        ggml_backend_sched_set_input_copy_callback(sched.get(), mode ? scheduler_copy_input : nullptr, &state);
        const float input[] = { 1.0f + mode, 2.0f + mode, 3.0f + mode, 4.0f + mode };
        ggml_backend_tensor_set(state.input, input, 0, sizeof(input));
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched.get(), graph) == GGML_STATUS_SUCCESS);
        float actual[4];
        ggml_backend_tensor_get(out, actual, 0, sizeof(actual));
        for (int i = 0; i < 4; ++i) {
            GGML_ASSERT(actual[i] == 3 * input[i] + weight[i]);
        }
        GGML_ASSERT(state.input_calls == (mode == 0 ? 0 : 2));
        GGML_ASSERT(state.weight_calls == 1);
        GGML_ASSERT(state.consumed == (mode == 2 ? 2 : 0));
        GGML_ASSERT(state.queued.empty());
    }
}

// Check that the size reported by ggml_backend_alloc_ctx_tensors_from_buft_size
// matches the actual size of the buffer allocated for the ctx tensors
static ggml_backend_buffer_ptr check_size_matches(ggml_backend_buffer_type_t buft, ggml_context * ctx) {
    std::vector<ggml_tensor *> tensors;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors.push_back(t);
    }

    const size_t expected_size = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, buft);
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(buft, tensors.data(), (int) tensors.size()) == expected_size);

    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
    GGML_ASSERT((buffer != nullptr) == (expected_size != 0));
    if (buffer) {
        GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == expected_size);
    }
    return buffer;
}

// Check that all tensors are placed in a single buffer when they fit within the
// backend's max size
static void test_buft_alloc_buffer_n_single_buffer() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[3];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = ggml_add(ctx, x[0], x[1]);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { x[0], x[1], x[2] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(!ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
    for (ggml_tensor * t : tensors) {
        GGML_ASSERT(t->buffer == buffer.get());
        GGML_ASSERT(t->data != nullptr);
    }
    for (int i = 0; i < 3; i++) {
        for (int j = i + 1; j < 3; j++) {
            GGML_ASSERT(!memory_overlap(tensors[i], tensors[j]));
        }
    }
}

// Check that tensors are split across multiple underlying buffers when they don't
// fit within the backend's max size
static void test_buft_alloc_buffer_n_multi_buffer() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[4] = { x[0], x[1], x[2], x[3] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 4));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
    for (ggml_tensor * t : tensors) {
        GGML_ASSERT(t->buffer != nullptr);
        GGML_ASSERT(t->data != nullptr);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = i + 1; j < 4; j++) {
            GGML_ASSERT(!memory_overlap(tensors[i], tensors[j]));
        }
    }
}

// Check that allocating tensors with zero total size returns nullptr
static void test_buft_alloc_buffer_n_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_1d(ctx, 0);
    x[1] = make_input_1d(ctx, 0);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2) == nullptr);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type) == nullptr);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 0);
}

// Check that tensors already allocated to a buffer are left in place, and only the
// remaining tensors are allocated to a new buffer
static void test_buft_alloc_buffer_n_already_allocated() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx, 8);
    a[1] = make_input_with_size(ctx, 8);
    assign_names(ctx, "a");

    ggml_backend_buffer_ptr buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buf_a != nullptr);

    ggml_tensor * b = make_input_with_size(ctx, 8);
    assign_names(ctx, "b");

    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 8);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, a, 2) == nullptr);

    ggml_tensor * tensors[3] = { a[0], a[1], b };
    ggml_backend_buffer_ptr buf_b(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buf_b != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(a[0]->buffer == buf_a.get());
    GGML_ASSERT(a[1]->buffer == buf_a.get());
    GGML_ASSERT(b->buffer == buf_b.get());
    GGML_ASSERT(ggml_backend_buffer_get_size(buf_b.get()) == 8);
    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type) == nullptr);
}

// Check that views don't require any extra memory and share the base tensor's data
static void test_buft_alloc_buffer_n_views() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * base  = make_input_1d(ctx, 4);
    ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
    ggml_tensor * extra = make_input_1d(ctx, 2);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { base, view, extra };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
    GGML_ASSERT(base->buffer == buffer.get());
    GGML_ASSERT(view->buffer == buffer.get());
    GGML_ASSERT(extra->buffer == buffer.get());
    GGML_ASSERT(view->data == base->data);
}

// Check that the reported size matches the allocated size in various scenarios:
// single buffer, multi buffer, and views
static void test_alloc_ctx_tensors_from_buft_size_matches() {
    {
        dummy_backend backend      = dummy_backend_init(SIZE_MAX, 8);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * x[3];
        x[0] = make_input_with_size(ctx, 4);
        x[1] = make_input_with_size(ctx, 4);
        x[2] = make_input_with_size(ctx, 8);
        assign_names(ctx);

        GGML_UNUSED(x);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 24);
    }
    {
        dummy_backend backend      = dummy_backend_init(16);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * x[4];
        x[0] = make_input_with_size(ctx, 8);
        x[1] = make_input_with_size(ctx, 8);
        x[2] = make_input_with_size(ctx, 8);
        x[3] = make_input_with_size(ctx, 8);
        assign_names(ctx);

        GGML_UNUSED(x);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 32);
    }
    {
        dummy_backend backend      = dummy_backend_init(SIZE_MAX);
        auto [ctx, graph, ctx_ptr] = make_context();

        ggml_tensor * base  = make_input_1d(ctx, 4);
        ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
        ggml_tensor * extra = make_input_1d(ctx, 2);
        assign_names(ctx);

        GGML_UNUSED(view);
        GGML_UNUSED(extra);

        ggml_backend_buffer_ptr buffer = check_size_matches(&backend.buffer_type, ctx);
        GGML_ASSERT(buffer != nullptr);
        GGML_ASSERT(backend.context->allocated_total() == 24);
    }
}

// Check that a backend-provided alloc_buffer_n implementation takes precedence over
// the default one
static void test_buft_alloc_buffer_n_custom_override() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer_n = dummy_backend_buffer_type_alloc_buffer_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->custom_alloc_buffer_n_called);
    GGML_ASSERT(backend.context->buffers.size() == 1);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 64);
    GGML_ASSERT(x[0]->buffer == buffer.get());
    GGML_ASSERT(x[1]->buffer == buffer.get());
}

// Check that get_alloc_size_n predicts a single buffer allocation
static void test_buft_get_alloc_size_n_single_buffer() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 16);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 16);
}

// Check that get_alloc_size_n accounts for splitting into multiple buffers
static void test_buft_get_alloc_size_n_multi_buffer() {
    dummy_backend backend      = dummy_backend_init(16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[4];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    x[2] = make_input_with_size(ctx, 8);
    x[3] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[4] = { x[0], x[1], x[2], x[3] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 4) == 32);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 4));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_multi_buffer(buffer.get()));
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
}

// Check that a tensor larger than max_size is still accounted for
static void test_buft_get_alloc_size_n_single_tensor_exceeds_max() {
    dummy_backend backend      = dummy_backend_init(8);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x = make_input_with_size(ctx, 16);
    assign_names(ctx);

    ggml_tensor * tensors[1] = { x };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 1) == 16);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 1));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 16);
}

// Check that zero-size tensors report a total allocation size of 0
static void test_buft_get_alloc_size_n_zero_size() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_1d(ctx, 0);
    x[1] = make_input_1d(ctx, 0);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 0);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2) == nullptr);
}

// Check that already-allocated tensors are not counted again
static void test_buft_get_alloc_size_n_already_allocated() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * a[2];
    a[0] = make_input_with_size(ctx, 8);
    a[1] = make_input_with_size(ctx, 8);
    assign_names(ctx, "a");

    ggml_backend_buffer_ptr buf_a(ggml_backend_alloc_ctx_tensors_from_buft(ctx, &backend.buffer_type));
    GGML_ASSERT(buf_a != nullptr);

    ggml_tensor * b = make_input_with_size(ctx, 8);
    assign_names(ctx, "b");

    ggml_tensor * tensors[3] = { a[0], a[1], b };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 3) == 8);

    ggml_backend_buffer_ptr buf_b(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buf_b != nullptr);
    GGML_ASSERT(backend.context->buffers.size() == 2);
    GGML_ASSERT(a[0]->buffer == buf_a.get());
    GGML_ASSERT(a[1]->buffer == buf_a.get());
    GGML_ASSERT(b->buffer == buf_b.get());
    GGML_ASSERT(ggml_backend_buffer_get_size(buf_b.get()) == 8);
}

// Check that views do not add to the projected allocation size
static void test_buft_get_alloc_size_n_views() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * base  = make_input_1d(ctx, 4);
    ggml_tensor * view  = ggml_view_1d(ctx, base, 2, 0);
    ggml_tensor * extra = make_input_1d(ctx, 2);
    assign_names(ctx);

    ggml_tensor * tensors[3] = { base, view, extra };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 3) == 24);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 3));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 24);
}

// Check that n_tensors == 0 is handled
static void test_buft_get_alloc_size_n_n_tensors_zero() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, nullptr, 0) == 0);
    GGML_ASSERT(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, nullptr, 0) == nullptr);
}

// Check that get_alloc_size_n respects the backend alignment
static void test_buft_get_alloc_size_n_alignment() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX, 16);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 4);
    x[1] = make_input_with_size(ctx, 4);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 32);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 32);
}

// Check that a backend-provided get_alloc_size_n implementation takes precedence over
// the default one
static void test_buft_get_alloc_size_n_custom_override() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.alloc_buffer_n   = dummy_backend_buffer_type_alloc_buffer_n_custom;
    backend.buffer_type.iface.get_alloc_size_n = dummy_backend_buffer_type_get_alloc_size_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 64);
    GGML_ASSERT(backend.context->custom_get_alloc_size_n_called);

    ggml_backend_buffer_ptr buffer(ggml_backend_buft_alloc_buffer_n(&backend.buffer_type, tensors, 2));
    GGML_ASSERT(buffer != nullptr);
    GGML_ASSERT(backend.context->custom_alloc_buffer_n_called);
    GGML_ASSERT(ggml_backend_buffer_get_size(buffer.get()) == 64);
}

// Check that the custom get_alloc_size_n override is used by the context size helper
static void test_buft_get_alloc_size_n_custom_override_ctx_size() {
    dummy_backend backend = dummy_backend_init(SIZE_MAX);
    backend.buffer_type.iface.get_alloc_size_n = dummy_backend_buffer_type_get_alloc_size_n_custom;

    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    GGML_UNUSED(x);

    GGML_ASSERT(ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, &backend.buffer_type) == 64);
}

// Check that querying the projected allocation size does not allocate anything
static void test_buft_get_alloc_size_n_does_not_allocate() {
    dummy_backend backend      = dummy_backend_init(SIZE_MAX);
    auto [ctx, graph, ctx_ptr] = make_context();

    ggml_tensor * x[2];
    x[0] = make_input_with_size(ctx, 8);
    x[1] = make_input_with_size(ctx, 8);
    assign_names(ctx);

    ggml_tensor * tensors[2] = { x[0], x[1] };
    GGML_ASSERT(ggml_backend_buft_get_alloc_size_n(&backend.buffer_type, tensors, 2) == 16);
    GGML_ASSERT(backend.context->buffers.empty());
    GGML_ASSERT(x[0]->data == nullptr);
    GGML_ASSERT(x[1]->data == nullptr);
}

static void run(const char * name, void (*f)()) {
    printf("%s ", name);
    fflush(stdout);
    f();
    printf("PASSED\n");
}

int main() {
    run("test_max_size_too_many_tensors", test_max_size_too_many_tensors);
    run("test_max_size_tensor_too_large", test_max_size_tensor_too_large);
    run("test_tensor_larger_than_max_size", test_tensor_larger_than_max_size);
    run("test_not_enough_chunks", test_not_enough_chunks);
    run("test_fill_leftover_space", test_fill_leftover_space);
    run("test_view_inplace", test_view_inplace);
    run("test_reuse_and_free", test_reuse_and_free);
    run("test_merge_free_block(32)", []() { test_merge_free_block(32); });
    run("test_merge_free_block(SIZE_MAX)", []() { test_merge_free_block(SIZE_MAX); });
    run("test_free_zero_size", test_free_zero_size);
    run("test_prefer_already_allocated_memory", test_prefer_already_allocated_memory);
    run("test_multiple_buffer_types", test_multiple_buffer_types);
    run("test_buffer_size_zero", test_buffer_size_zero);
    run("test_reallocation", test_reallocation);
    run("test_measure_then_allocate", test_measure_then_allocate);
    run("test_graph_optimize_alloc_dep", test_graph_optimize_alloc_dep);
    run("test_scheduler_input_copy", test_scheduler_input_copy);
    run("test_scheduler_borrowed_buffer", test_scheduler_borrowed_buffer);
    run("test_scheduler_borrowed_preflight", test_scheduler_borrowed_preflight);
    run("test_scheduler_plan_fits_buffers", test_scheduler_plan_fits_buffers);
    run("test_borrowed_arena", test_borrowed_arena);
    run("test_buft_alloc_buffer_n_single_buffer", test_buft_alloc_buffer_n_single_buffer);
    run("test_buft_alloc_buffer_n_multi_buffer", test_buft_alloc_buffer_n_multi_buffer);
    run("test_buft_alloc_buffer_n_zero_size", test_buft_alloc_buffer_n_zero_size);
    run("test_buft_alloc_buffer_n_already_allocated", test_buft_alloc_buffer_n_already_allocated);
    run("test_buft_alloc_buffer_n_views", test_buft_alloc_buffer_n_views);
    run("test_alloc_ctx_tensors_from_buft_size_matches", test_alloc_ctx_tensors_from_buft_size_matches);
    run("test_buft_alloc_buffer_n_custom_override", test_buft_alloc_buffer_n_custom_override);
    run("test_buft_get_alloc_size_n_single_buffer", test_buft_get_alloc_size_n_single_buffer);
    run("test_buft_get_alloc_size_n_multi_buffer", test_buft_get_alloc_size_n_multi_buffer);
    run("test_buft_get_alloc_size_n_single_tensor_exceeds_max", test_buft_get_alloc_size_n_single_tensor_exceeds_max);
    run("test_buft_get_alloc_size_n_zero_size", test_buft_get_alloc_size_n_zero_size);
    run("test_buft_get_alloc_size_n_already_allocated", test_buft_get_alloc_size_n_already_allocated);
    run("test_buft_get_alloc_size_n_views", test_buft_get_alloc_size_n_views);
    run("test_buft_get_alloc_size_n_n_tensors_zero", test_buft_get_alloc_size_n_n_tensors_zero);
    run("test_buft_get_alloc_size_n_alignment", test_buft_get_alloc_size_n_alignment);
    run("test_buft_get_alloc_size_n_custom_override", test_buft_get_alloc_size_n_custom_override);
    run("test_buft_get_alloc_size_n_custom_override_ctx_size", test_buft_get_alloc_size_n_custom_override_ctx_size);
    run("test_buft_get_alloc_size_n_does_not_allocate", test_buft_get_alloc_size_n_does_not_allocate);
    return 0;
}
