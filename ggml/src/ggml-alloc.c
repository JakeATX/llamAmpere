#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_CLAMP:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

// fork (Q4ARCH-G4): keep the default 16-chunk budget/last-chunk rule for all existing callers; capacity 32 is only
// activated when ggml_gallocr_set_buffers passes >16 external chunks (Qwen4 MTP mixed KV-tail loan).
#define GGML_VBUFFER_DEFAULT_CHUNKS 16
#define GGML_VBUFFER_MAX_CHUNKS 32

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    size_t chunk_limits[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunk_limits;
    int max_chunks;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks - 1; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= alloc->max_chunks) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = alloc->n_chunk_limits ? SIZE_MAX/2 : MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == alloc->max_chunks - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    // a zero-size alloc takes no space; an empty block inserted inside a free block would stop it from merging with its neighbours
    if (size == 0) {
        return;
    }

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;
    // fork: seed each borrowed chunk with its own capacity. An extra virtual chunk reports overflow without writes.
    for (int i = 0; i < alloc->n_chunk_limits; ++i) {
        struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
        chunk->n_free_blocks = 1;
        chunk->free_blocks[0].size = i == alloc->max_chunks - 1 ? SIZE_MAX/2 : alloc->chunk_limits[i];
        alloc->chunks[alloc->n_chunks++] = chunk;
    }

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunk_limits   = */ {0},
        /*.n_chunk_limits = */ 0,
        /*.max_chunks     = */ GGML_VBUFFER_DEFAULT_CHUNKS,
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_max_size(const struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
    int refs; // allocators sharing this buffer (see ggml_gallocr_set_donor)
    bool borrowed;
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    if (--buf->refs > 0) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        if (!buf->borrowed) {
            ggml_backend_buffer_free(buf->chunks[i]);
        }
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }
    buf->refs = 1;

    for (int n = 0; n < talloc->n_chunks; n++) {
        size_t chunk_size = talloc->chunks[n]->max_size;
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

// a buffer whose every chunk is the larger of the donor's chunk and the chunk this allocator needs (grown donor)
static struct vbuffer * ggml_vbuffer_alloc_max(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc,
        struct vbuffer * donor, enum ggml_backend_buffer_usage usage) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }
    buf->refs = 1;

    for (int n = 0; n < GGML_VBUFFER_MAX_CHUNKS; n++) {
        const size_t need = n < talloc->n_chunks ? talloc->chunks[n]->max_size : 0;
        const size_t cap  = ggml_vbuffer_chunk_size(donor, n);
        if (n >= talloc->n_chunks && donor->chunks[n] == NULL) {
            break;
        }
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, need > cap ? need : cap);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
    }
    return buf;
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}


/////////////////////////////////////

// graph allocator

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

#define GALLOC_PEAK_BUFS 8
struct galloc_peak_ent { const struct ggml_tensor * t; size_t size; int buf; };

struct ggml_gallocr {
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct vbuffer ** buffers; // [n_buffers]
    ggml_backend_buffer_t * external_buffers; // [n_buffers], caller-owned
    struct ggml_gallocr * donor; // optional: adopt this allocator's buffers when they are large enough
    bool donor_skip_host; // when true, keep host compute buffers private even when sharing a donor
    uint64_t epoch; // bumped when a recipient replaces this allocator's buffers (grown donor): its allocated graphs are stale
    bool epoch_on_realloc; // fork ROUNDPREP: also bump the epoch when this allocator replaces its own buffers (plan slots)
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct node_alloc * node_allocs; // [n_nodes]
    int n_nodes;

    struct leaf_alloc * leaf_allocs; // [n_leafs]
    int n_leafs;

    // fork: GGML_ALLOC_PEAK_REPORT=N (diagnosis only) logs the N largest tensors live at each buffer's peak
    struct galloc_peak_ent * pk_live; int pk_n, pk_cap;
    struct galloc_peak_ent * pk_snap[GALLOC_PEAK_BUFS]; int pk_snap_n[GALLOC_PEAK_BUFS], pk_snap_cap[GALLOC_PEAK_BUFS];
    size_t pk_cur[GALLOC_PEAK_BUFS], pk_peak[GALLOC_PEAK_BUFS];
    const struct ggml_tensor * pk_at[GALLOC_PEAK_BUFS];
};

static int galloc_peak_top(void) {
    static int top = -1;
    if (top < 0) { const char * e = getenv("GGML_ALLOC_PEAK_REPORT"); top = e ? atoi(e) : 0; if (top < 0) { top = 0; } }
    return top;
}

static void galloc_peak_add(struct ggml_gallocr * g, const struct ggml_tensor * t, size_t size, int buf) {
    if (!galloc_peak_top() || buf < 0 || buf >= GALLOC_PEAK_BUFS) { return; }
    if (g->pk_n == g->pk_cap) {
        g->pk_cap = g->pk_cap ? 2*g->pk_cap : 256;
        g->pk_live = realloc(g->pk_live, g->pk_cap * sizeof(*g->pk_live));
        GGML_ASSERT(g->pk_live != NULL);
    }
    g->pk_live[g->pk_n++] = (struct galloc_peak_ent) { t, size, buf };
    g->pk_cur[buf] += size;
    if (g->pk_cur[buf] <= g->pk_peak[buf]) { return; }
    g->pk_peak[buf] = g->pk_cur[buf];
    g->pk_at[buf] = t;
    if (g->pk_snap_cap[buf] < g->pk_n) {
        g->pk_snap_cap[buf] = g->pk_cap;
        g->pk_snap[buf] = realloc(g->pk_snap[buf], g->pk_snap_cap[buf] * sizeof(*g->pk_live));
        GGML_ASSERT(g->pk_snap[buf] != NULL);
    }
    int n = 0;
    for (int i = 0; i < g->pk_n; ++i) { if (g->pk_live[i].buf == buf) { g->pk_snap[buf][n++] = g->pk_live[i]; } }
    g->pk_snap_n[buf] = n;
}

// in-place reuse: the node takes over its parent's bytes
static void galloc_peak_move(struct ggml_gallocr * g, const struct ggml_tensor * from, const struct ggml_tensor * to) {
    for (int i = 0; galloc_peak_top() && i < g->pk_n; ++i) { if (g->pk_live[i].t == from) { g->pk_live[i].t = to; return; } }
}

static void galloc_peak_del(struct ggml_gallocr * g, const struct ggml_tensor * t) {
    for (int i = 0; galloc_peak_top() && i < g->pk_n; ++i) {
        if (g->pk_live[i].t == t) { g->pk_cur[g->pk_live[i].buf] -= g->pk_live[i].size; g->pk_live[i] = g->pk_live[--g->pk_n]; return; }
    }
}

static int galloc_peak_cmp(const void * a, const void * b) {
    const size_t x = ((const struct galloc_peak_ent *) a)->size, y = ((const struct galloc_peak_ent *) b)->size;
    return x < y ? 1 : x > y ? -1 : 0;
}

static void galloc_peak_report(struct ggml_gallocr * g, const struct ggml_cgraph * graph) {
    const int n_nodes = graph->n_nodes;
    const int top = galloc_peak_top();
    if (!top) { return; }
    static long min_mib = -1;
    if (min_mib < 0) { const char * e = getenv("GGML_ALLOC_PEAK_MIN_MB"); min_mib = e ? atol(e) : 512; }
    for (int b = 0; b < g->n_buffers && b < GALLOC_PEAK_BUFS; ++b) {
        if (g->pk_peak[b] < ((size_t) min_mib << 20)) { continue; }
        qsort(g->pk_snap[b], g->pk_snap_n[b], sizeof(*g->pk_live), galloc_peak_cmp);
        char line[4096];
        int off = snprintf(line, sizeof(line), "[alloc-peak] %s nodes %d: peak live %.1f MiB in %d tensors, set by %s (%s); top:",
                ggml_backend_buft_name(g->bufts[b]), n_nodes, g->pk_peak[b] / 1048576.0, g->pk_snap_n[b],
                g->pk_at[b] ? g->pk_at[b]->name : "?", g->pk_at[b] ? ggml_op_desc(g->pk_at[b]) : "?");
        for (int i = 0; i < g->pk_snap_n[b] && i < top && off > 0 && off < (int) sizeof(line) - 128; ++i) {
            const struct ggml_tensor * t = g->pk_snap[b][i].t;
            off += snprintf(line + off, sizeof(line) - off, " %s(%s)=%.1f", t->name, ggml_op_desc(t), g->pk_snap[b][i].size / 1048576.0);
            // readers of this tensor (direct or through a view): a second reader is what blocks in-place reuse
            int nr = 0;
            for (int k = 0; k < n_nodes && off > 0 && off < (int) sizeof(line) - 128; ++k) {
                const struct ggml_tensor * nd = graph->nodes[k];
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    const struct ggml_tensor * sj = nd->src[j];
                    if (sj && (sj == t || sj->view_src == t)) {
                        off += snprintf(line + off, sizeof(line) - off, "%s%s:%s%s", nr++ ? "," : "<", nd->name, ggml_op_desc(nd),
                                sj == t ? "" : "/v");
                        break;
                    }
                }
                if (nr >= 4) { break; }
            }
            if (nr && off > 0 && off < (int) sizeof(line) - 2) { off += snprintf(line + off, sizeof(line) - off, ">"); }
        }
        GGML_LOG_WARN("%s\n", line);
    }
}

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(galloc->buffers != NULL);

    galloc->external_buffers = calloc(n_bufs, sizeof(ggml_backend_buffer_t));
    GGML_ASSERT(galloc->external_buffers != NULL);

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];
        galloc->buffers[i] = NULL;

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buffers[j] == galloc->buffers[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_vbuffer_free(galloc->buffers[i]);
            }
        }
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->pk_live);
    for (int b = 0; b < GALLOC_PEAK_BUFS; ++b) { free(galloc->pk_snap[b]); }
    free(galloc->hash_values);
    free(galloc->bufts);
    free(galloc->buffers);
    free(galloc->external_buffers);
    free(galloc->buf_tallocs);
    free(galloc->node_allocs);
    free(galloc->leaf_allocs);
    free(galloc);
}

void ggml_gallocr_set_donor(ggml_gallocr_t galloc, ggml_gallocr_t donor) {
    if (galloc == NULL) {
        return;
    }
    if (donor != NULL) {
        GGML_ASSERT(donor != galloc);
        GGML_ASSERT(donor->n_buffers == galloc->n_buffers);
        for (int i = 0; i < galloc->n_buffers; i++) {
            GGML_ASSERT(donor->bufts[i] == galloc->bufts[i]);
        }
    }
    galloc->donor = donor;
}

void ggml_gallocr_set_donor_skip_host(ggml_gallocr_t galloc, bool skip_host) {
    if (galloc != NULL) {
        galloc->donor_skip_host = skip_host;
    }
}

uint64_t ggml_gallocr_get_epoch(ggml_gallocr_t galloc) {
    return galloc != NULL ? galloc->epoch : 0;
}

void ggml_gallocr_set_epoch_on_realloc(ggml_gallocr_t galloc, bool enable) {
    if (galloc != NULL) {
        galloc->epoch_on_realloc = enable;
    }
}

bool ggml_gallocr_shares_buffer(ggml_gallocr_t galloc, int buffer_id) {
    return galloc != NULL && galloc->buffers[buffer_id] != NULL && galloc->buffers[buffer_id]->refs > 1;
}

bool ggml_gallocr_set_buffer(ggml_gallocr_t galloc, int buffer_id, ggml_backend_buffer_t buffer) {
    return ggml_gallocr_set_buffers(galloc, buffer_id, buffer != NULL ? &buffer : NULL, buffer != NULL ? 1 : 0);
}

bool ggml_gallocr_set_buffers(ggml_gallocr_t galloc, int buffer_id, ggml_backend_buffer_t * buffers, int n_buffers) {
    if (galloc == NULL || buffer_id < 0 || buffer_id >= galloc->n_buffers || n_buffers < 0 ||
            n_buffers > GGML_VBUFFER_MAX_CHUNKS || (n_buffers > 0 && buffers == NULL)) {
        return false;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(galloc->bufts[buffer_id]);
    size_t max_chunk_size = ggml_backend_buft_get_max_size(galloc->bufts[buffer_id]);
    for (int i = 0; i < n_buffers; i++) {
        if (buffers[i] == NULL || ggml_backend_buffer_get_type(buffers[i]) != galloc->bufts[buffer_id] ||
                ggml_backend_buffer_get_base(buffers[i]) == NULL ||
                (uintptr_t) ggml_backend_buffer_get_base(buffers[i]) % alignment != 0) {
            return false;
        }
        const size_t size = ggml_backend_buffer_get_size(buffers[i]);
        const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(buffers[i]);
        for (int j = 0; j < i; j++) {
            const uintptr_t other = (uintptr_t) ggml_backend_buffer_get_base(buffers[j]);
            const size_t other_size = ggml_backend_buffer_get_size(buffers[j]);
            if ((base >= other && base - other < other_size) || (other >= base && other - base < size)) {
                return false;
            }
        }
        struct vbuffer * current = galloc->buffers[buffer_id];
        if (current != NULL && !current->borrowed) {
            for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS && current->chunks[c] != NULL; c++) {
                const uintptr_t other = (uintptr_t) ggml_backend_buffer_get_base(current->chunks[c]);
                const size_t other_size = ggml_backend_buffer_get_size(current->chunks[c]);
                if ((base >= other && base - other < other_size) || (other >= base && other - base < size)) {
                    return false;
                }
            }
        }
        max_chunk_size = size < max_chunk_size ? size : max_chunk_size;
    }
    struct vbuffer * replacement = NULL;
    if (n_buffers > 0) {
        replacement = calloc(1, sizeof(struct vbuffer));
        if (replacement == NULL) {
            return false;
        }
        memcpy(replacement->chunks, buffers, n_buffers * sizeof(ggml_backend_buffer_t));
        replacement->refs = 1;
        replacement->borrowed = true;
    }
    ggml_vbuffer_free(galloc->buffers[buffer_id]);
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buf_tallocs[i] == galloc->buf_tallocs[buffer_id]) {
            galloc->buffers[i] = replacement;
            galloc->external_buffers[i] = n_buffers > 0 ? buffers[0] : NULL;
        }
    }
    struct ggml_dyn_tallocr * talloc = galloc->buf_tallocs[buffer_id];
    talloc->max_chunk_size = max_chunk_size < SIZE_MAX/2 ? max_chunk_size : SIZE_MAX/2;
    talloc->n_chunk_limits = n_buffers;
    // fork (Q4ARCH-G4): keep the 16-chunk budget/last-chunk rule unless >16 external chunks are passed
    talloc->max_chunks = n_buffers > GGML_VBUFFER_DEFAULT_CHUNKS ? GGML_VBUFFER_MAX_CHUNKS : GGML_VBUFFER_DEFAULT_CHUNKS;
    for (int i = 0; i < n_buffers; ++i) {
        talloc->chunk_limits[i] = ggml_backend_buffer_get_size(buffers[i]);
    }
    galloc->n_nodes = 0;
    galloc->n_leafs = 0;
    galloc->epoch++;
    return true;
}

static bool ggml_gallocr_external_fits(ggml_gallocr_t galloc, int buffer_id) {
    if (galloc->external_buffers[buffer_id] == NULL) {
        return true;
    }
    struct ggml_dyn_tallocr * talloc = galloc->buf_tallocs[buffer_id];
    struct vbuffer * buffer = galloc->buffers[buffer_id];
    for (int c = 0; c < talloc->n_chunks; c++) {
        const size_t need = ggml_dyn_tallocr_max_size(talloc, c);
        const size_t capacity = ggml_vbuffer_chunk_size(buffer, c);
        if (need > capacity || buffer->chunks[c] == NULL) {
            GGML_LOG_ERROR("%s: borrowed %s chunk %d too small (%zu bytes, %zu bytes needed)\n", __func__,
                    ggml_backend_buft_name(galloc->bufts[buffer_id]), c, capacity, need);
            return false;
        }
    }
    return true;
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

// a node the backend computes inside its consumer's launch (GGML_TENSOR_FLAG_FUSED_ELIDED): it gets no memory
static bool ggml_gallocr_is_elided(const struct ggml_tensor * t) {
    return (t->flags & GGML_TENSOR_FLAG_FUSED_ELIDED) != 0 &&
           (t->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0 &&
           t->view_src == NULL && t->data == NULL && t->buffer == NULL;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

    GGML_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (ggml_gallocr_is_elided(node)) {
        return;
    }

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op) ||
            (node->op == GGML_OP_MOE_OG_SLOTS && ggml_get_op_params_i32(node, 5) == 8)) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && view_src->data == parent->data) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            assert(view_src_hn->addr.chunk == p_hn->addr.chunk && view_src_hn->addr.offset == p_hn->addr.offset);
                            hn->buffer_id = p_hn->buffer_id;
                            hn->addr = p_hn->addr;
                            p_hn->allocated = false; // avoid freeing the parent
                            view_src_hn->allocated = false;
                            galloc_peak_move(galloc, view_src, node);
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        p_hn->allocated = false; // avoid freeing the parent
                        galloc_peak_move(galloc, parent, node);
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
        galloc_peak_add(galloc, node, size, buffer_id);
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_backend_buft_get_alloc_size(buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
    galloc_peak_del(galloc, node);
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);
    galloc->pk_n = 0;
    for (int b = 0; b < GALLOC_PEAK_BUFS; ++b) { galloc->pk_cur[b] = galloc->pk_peak[b] = 0; galloc->pk_snap_n[b] = 0; galloc->pk_at[b] = NULL; }

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i));
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i));
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i));
            }
        }
    }

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id);

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_free_node(galloc, view_src);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_free_node(galloc, parent);
                }
            }
            AT_PRINTF("\n");
        }
    }
    galloc_peak_report(galloc, graph);
}

// plan the graph: tensor offsets per buffer and the size each buffer chunk needs; no buffer is touched
static void ggml_gallocr_plan_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_values != NULL);
    }

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    // set the node_allocs from the hash table
    if (galloc->n_nodes < graph->n_nodes) {
        free(galloc->node_allocs);
        galloc->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(galloc->node_allocs != NULL);
    }
    galloc->n_nodes = graph->n_nodes;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        if (node->view_src || node->data || ggml_gallocr_is_elided(node)) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data || ggml_gallocr_is_elided(src)) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    if (galloc->n_leafs < graph->n_leafs) {
        free(galloc->leaf_allocs);
        galloc->leaf_allocs = calloc(graph->n_leafs, sizeof(galloc->leaf_allocs[0]));
        GGML_ASSERT(galloc->leaf_allocs != NULL);
    }
    galloc->n_leafs = graph->n_leafs;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            galloc->leaf_allocs[i].leaf.buffer_id = -1;
            galloc->leaf_allocs[i].leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            galloc->leaf_allocs[i].leaf.size_max = 0;
        } else {
            galloc->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            galloc->leaf_allocs[i].leaf.addr = hn->addr;
            galloc->leaf_allocs[i].leaf.size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }

}

// back the planned graph: grow or replace each buffer its plan does not fit
static bool ggml_gallocr_reserve_buffers_impl(ggml_gallocr_t galloc) {
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (!ggml_gallocr_external_fits(galloc, i)) {
            return false;
        }
    }

    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                break;
            }
        }

        if (galloc->external_buffers[i] != NULL) {
            continue;
        }

        // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
        bool realloc = galloc->buffers[i] == NULL;
        size_t new_size = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
            size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
            new_size += new_chunk_size;
            if (new_chunk_size > cur_chunk_size) {
                realloc = true;
            }
        }
        if (realloc) {
            // GGML_ALLOC_REALLOC_LOG=1 (diagnostic): one line per compute buffer reallocation with its host time; a
            // buffer that grows every prompt ubatch frees and re-allocates device memory each time.
            // GGML_ALLOC_GROW_PCT=N (opt-in, 1..100): a buffer that already existed is re-allocated N% larger than the
            // graph needs, so a size that creeps up with KV depth reallocates a few times instead of every ubatch.
            // Not applied to borrowed (lent) chunks or donor-shared buffers; on allocation failure the exact size is used.
            static int  realloc_log = -1;
            static long grow_pct    = -1;
            if (realloc_log < 0) {
                const char * e = getenv("GGML_ALLOC_REALLOC_LOG");
                realloc_log = e && *e ? atoi(e) : 0;
                e = getenv("GGML_ALLOC_GROW_PCT");
                const long v = e && *e ? strtol(e, NULL, 10) : 0;
                grow_pct = v < 0 ? 0 : (v > 100 ? 100 : v);
            }
            const size_t old_total = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
            const int64_t realloc_t0 = realloc_log ? ggml_time_us() : 0;
            size_t exact_max[GGML_VBUFFER_MAX_CHUNKS] = {0};
            bool grown = false;
            if (grow_pct > 0 && old_total > 0 && galloc->donor == NULL && galloc->buf_tallocs[i]->n_chunk_limits == 0) {
                struct ggml_dyn_tallocr * t = galloc->buf_tallocs[i];
                for (int c = 0; c < t->n_chunks; c++) {
                    const size_t m = t->chunks[c]->max_size;
                    exact_max[c] = m;
                    size_t extra = m / 100 * (size_t) grow_pct;
                    if (extra > t->max_chunk_size - m) {
                        extra = m < t->max_chunk_size ? t->max_chunk_size - m : 0;
                    }
                    t->chunks[c]->max_size = m + (extra / t->alignment) * t->alignment;
                }
                grown = true;
            }
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            if (galloc->epoch_on_realloc) {
                // fork ROUNDPREP: a graph kept allocated in another scheduler plan slot points into the old buffer
                galloc->epoch++;
            }
            ggml_vbuffer_free(galloc->buffers[i]);
            galloc->buffers[i] = NULL;
            if (galloc->donor != NULL && galloc->donor->buffers[i] != NULL && !galloc->donor->buffers[i]->borrowed &&
                    !(galloc->donor_skip_host && ggml_backend_buft_is_host(galloc->bufts[i]))) {
                // adopt the donor's buffer when every chunk is large enough (the graphs never run concurrently)
                struct vbuffer * db = galloc->donor->buffers[i];
                bool fits = true;
                size_t need_total = 0;
                size_t cap_total  = 0;
                for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
                    const size_t need = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
                    const size_t cap  = ggml_vbuffer_chunk_size(db, c);
                    need_total += need;
                    cap_total  += cap;
                    if (need > cap) {
                        fits = false;
                    }
                }
                // Structured donor-arena record (P1a). One line per reserve that consults the donor:
                // capacity of the donor buffer, bytes this graph needs, and the private fallback size.
                // Grep for "donor_arena:" to read it; the cliff seen at 220K is need > cap by one row.
                GGML_LOG_INFO("donor_arena: buft=%s chunks=%d cap_bytes=%zu need_bytes=%zu fits=%d private_bytes=%zu cap_mib=%.2f need_mib=%.2f\n",
                    ggml_backend_buft_name(galloc->bufts[i]), galloc->buf_tallocs[i]->n_chunks, cap_total, need_total, fits ? 1 : 0,
                    fits ? (size_t) 0 : new_size, cap_total / 1024.0 / 1024.0, need_total / 1024.0 / 1024.0);
                if (fits) {
                    db->refs++;
                    galloc->buffers[i] = db;
                    GGML_LOG_INFO("%s: sharing the %s compute buffer of the donor context (%.02f MiB)\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), ggml_vbuffer_size(db) / 1024.0 / 1024.0);
                } else {
                    // Grow the donor instead of allocating a second, private buffer: one buffer sized to the larger of
                    // the two needs replaces the donor's and both allocators share it (the graphs never run
                    // concurrently). The donor's graphs that were allocated in the old buffer are stale from here on:
                    // its next alloc_graph re-initializes them against the new base, and the epoch bump tells callers
                    // that reuse an allocated graph without alloc_graph (llama graph reuse) to allocate again.
                    // The old buffer is freed only when no other allocator still references it.
                    // GGML_ALLOC_DONOR_REGROW=0 (kill switch, default on): when only the donor holds the old buffer and
                    // there is no room for both the old and grown buffers simultaneously, release the old buffer first
                    // and allocate the grown one in its place (matching --fit's incremental compute-growth accounting).
                    const char * regrow_env = getenv("GGML_ALLOC_DONOR_REGROW");
                    const bool regrow_in_place = !(regrow_env != NULL && regrow_env[0] != '\0' && atoi(regrow_env) == 0);
                    const size_t old_size = ggml_vbuffer_size(db);
                    size_t grown_size = 0;
                    for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
                        const size_t need = c < galloc->buf_tallocs[i]->n_chunks ? ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c) : 0;
                        const size_t cap  = ggml_vbuffer_chunk_size(db, c);
                        if (c >= galloc->buf_tallocs[i]->n_chunks && db->chunks[c] == NULL) {
                            break;
                        }
                        const size_t chunk_sz = need > cap ? need : cap;
                        grown_size = chunk_sz > SIZE_MAX - grown_size ? SIZE_MAX : grown_size + chunk_sz;
                    }
                    bool have_dev_mem = false;
                    bool fits_with_release = true;
                    bool skip_simultaneous = false;
                    if (regrow_in_place && db->refs == 1 && old_size > 0 && !ggml_backend_buft_is_host(galloc->bufts[i])) {
                        ggml_backend_dev_t dev = ggml_backend_buft_get_device(galloc->bufts[i]);
                        if (dev != NULL) {
                            size_t dev_free = 0, dev_total = 0;
                            ggml_backend_dev_memory(dev, &dev_free, &dev_total);
                            if (dev_total > 0) {
                                have_dev_mem = true;
                                const size_t margin = (size_t) 64 << 20;
                                const bool tight = dev_free < margin || dev_free - margin < grown_size;
                                fits_with_release = old_size >= grown_size || dev_free >= grown_size - old_size;
                                if (tight && fits_with_release) {
                                    skip_simultaneous = true;
                                }
                            }
                        }
                    }
                    struct vbuffer * nb = skip_simultaneous ? NULL : ggml_vbuffer_alloc_max(galloc->bufts[i], galloc->buf_tallocs[i], db, GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                    if (nb == NULL && db->refs == 1 && regrow_in_place && old_size > 0 && (!have_dev_mem || fits_with_release)) {
                        // no room for the old and the grown buffer at once (a nearly full card): when only the donor
                        // holds the old buffer, release it first and allocate the grown one in its place. The
                        // donor's graphs are stale either way (epoch bump below); its contents are scratch.
                        size_t caps[GGML_VBUFFER_MAX_CHUNKS] = {0};
                        int n_caps = 0;
                        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS && db->chunks[c] != NULL; c++) {
                            caps[c] = ggml_vbuffer_chunk_size(db, c);
                            n_caps  = c + 1;
                        }
                        bool donor_slot[64] = {false};
                        GGML_ASSERT(galloc->donor->n_buffers <= 64);
                        for (int j = 0; j < galloc->donor->n_buffers; j++) {
                            if (galloc->donor->buffers[j] == db) {
                                galloc->donor->buffers[j] = NULL;
                                donor_slot[j] = true;
                            }
                        }
                        galloc->donor->epoch++;
                        ggml_vbuffer_free(db);
                        db = NULL;
                        nb = (struct vbuffer *) calloc(1, sizeof(struct vbuffer));
                        if (nb != NULL) {
                            nb->refs = 1;
                            for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS; c++) {
                                const size_t need = c < galloc->buf_tallocs[i]->n_chunks ? ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c) : 0;
                                if (c >= galloc->buf_tallocs[i]->n_chunks && c >= n_caps) {
                                    break;
                                }
                                nb->chunks[c] = ggml_backend_buft_alloc_buffer(galloc->bufts[i], need > caps[c] ? need : caps[c]);
                                if (nb->chunks[c] == NULL) {
                                    ggml_vbuffer_free(nb);
                                    nb = NULL;
                                    break;
                                }
                                ggml_backend_buffer_set_usage(nb->chunks[c], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                            }
                        }
                        if (nb != NULL) {
                            bool linked_donor = false;
                            for (int j = 0; j < galloc->donor->n_buffers; j++) {
                                if (donor_slot[j]) {
                                    galloc->donor->buffers[j] = nb;
                                    linked_donor = true;
                                }
                            }
                            if (linked_donor) {
                                nb->refs++;
                            }
                            galloc->buffers[i] = nb;
                            GGML_LOG_INFO("%s: donor %s compute buffer too small (%.02f MiB < %.02f MiB needed): released and regrown to %.02f MiB, shared\n",
                                __func__, ggml_backend_buft_name(galloc->bufts[i]), old_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0,
                                ggml_vbuffer_size(nb) / 1024.0 / 1024.0);
                        } else {
                            GGML_LOG_WARN("%s: donor %s compute buffer released but the grown buffer (%.02f MiB) could not be allocated\n",
                                __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size / 1024.0 / 1024.0);
                            // best-effort restore of the donor's original buffer so caller fallbacks keep donor sharing intact
                            struct vbuffer * restored = (struct vbuffer *) calloc(1, sizeof(struct vbuffer));
                            if (restored != NULL) {
                                restored->refs = 1;
                                for (int c = 0; c < n_caps; c++) {
                                    restored->chunks[c] = ggml_backend_buft_alloc_buffer(galloc->bufts[i], caps[c]);
                                    if (restored->chunks[c] == NULL) {
                                        ggml_vbuffer_free(restored);
                                        restored = NULL;
                                        break;
                                    }
                                    ggml_backend_buffer_set_usage(restored->chunks[c], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                                }
                            }
                            if (restored != NULL) {
                                bool linked_restore = false;
                                for (int j = 0; j < galloc->donor->n_buffers; j++) {
                                    if (donor_slot[j]) {
                                        galloc->donor->buffers[j] = restored;
                                        linked_restore = true;
                                    }
                                }
                                if (linked_restore) {
                                    db = restored;
                                } else {
                                    ggml_vbuffer_free(restored);
                                }
                            } else {
                                // donor buffer slot is NULL: invalidate donor's cached graph plan so next alloc_graph re-reserves,
                                // and fail cleanly rather than stealing VRAM for a private recipient buffer
                                galloc->donor->n_nodes = 0;
                                galloc->donor->n_leafs = 0;
                                GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu after releasing donor buffer\n",
                                    __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                                return false;
                            }
                        }
                    }
                    if (db == NULL) {
                        // released and regrown above (galloc->buffers[i] == nb)
                    } else if (nb != NULL) {
                        for (int j = 0; j < galloc->donor->n_buffers; j++) {
                            if (galloc->donor->buffers[j] == db) {
                                galloc->donor->buffers[j] = nb;
                            }
                        }
                        galloc->donor->epoch++;
                        ggml_vbuffer_free(db); // the donor's reference
                        nb->refs++;
                        galloc->buffers[i] = nb;
                        GGML_LOG_INFO("%s: donor %s compute buffer too small (%.02f MiB < %.02f MiB needed): grown to %.02f MiB and shared\n",
                            __func__, ggml_backend_buft_name(galloc->bufts[i]), old_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0,
                            ggml_vbuffer_size(nb) / 1024.0 / 1024.0);
                    } else {
                        GGML_LOG_WARN("%s: donor %s compute buffer too small (%.02f MiB < %.02f MiB needed) and could not be grown, allocating privately\n",
                            __func__, ggml_backend_buft_name(galloc->bufts[i]), ggml_vbuffer_size(db) / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                    }
                }
            }
            if (galloc->buffers[i] == NULL) {
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                if (galloc->buffers[i] == NULL && grown) {
                    struct ggml_dyn_tallocr * t = galloc->buf_tallocs[i];
                    for (int c = 0; c < t->n_chunks; c++) {
                        t->chunks[c]->max_size = exact_max[c];
                    }
                    grown = false;
                    galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i], GGML_BACKEND_BUFFER_USAGE_COMPUTE);
                }
                if (galloc->buffers[i] == NULL) {
                    GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                    return false;
                }
            }
            if (realloc_log) {
                static int n_realloc = 0;
                GGML_LOG_INFO("[ALLOC] realloc #%d buft=%s %.2f -> %.2f MiB (need %.2f MiB%s) ms=%.3f\n", ++n_realloc,
                    ggml_backend_buft_name(galloc->bufts[i]), old_total / 1024.0 / 1024.0,
                    ggml_vbuffer_size(galloc->buffers[i]) / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0,
                    grown ? ", grown" : "", (ggml_time_us() - realloc_t0) / 1000.0);
            }
        }
    }

    return true;
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    ggml_gallocr_plan_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    // A size query must leave existing backing buffers intact, including when
    // the measured graph is larger and a later real reserve will grow them.
    if (no_alloc) {
        return true;
    }
    return ggml_gallocr_reserve_buffers_impl(galloc);
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
    // Measuring replaces the tensor assignments but does not allocate their
    // backing buffers. Do not let alloc_graph reuse this unbacked plan merely
    // because the next graph has the same topology and tensor sizes.
    galloc->n_nodes = 0;
    galloc->n_leafs = 0;
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

bool ggml_gallocr_plan_fits(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    ggml_gallocr_plan_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    if (galloc->donor != NULL) {
        return false;
    }
    for (int i = 0; i < galloc->n_buffers; i++) {
        struct vbuffer * b = galloc->buffers[i];
        if (b == NULL || b->refs > 1) {
            return false;
        }
        const struct ggml_dyn_tallocr * t = galloc->buf_tallocs[i];
        for (int c = 0; c < t->n_chunks; c++) {
            const size_t need = ggml_dyn_tallocr_max_size(t, c);
            if (need > ggml_vbuffer_chunk_size(b, c) || (need > 0 && b->chunks[c] == NULL)) {
                return false;
            }
        }
    }
    return true;
}

bool ggml_gallocr_plan_fits_limits(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids,
        int buffer_id, const size_t * chunk_limits, int n_chunks, size_t * chunk_used, int * n_chunks_used) {
    if (galloc == NULL || graph == NULL || buffer_id < 0 || buffer_id >= galloc->n_buffers ||
            chunk_limits == NULL || n_chunks <= 0 || n_chunks > GGML_VBUFFER_MAX_CHUNKS) {
        return false;
    }
    struct ggml_dyn_tallocr * talloc = galloc->buf_tallocs[buffer_id];
    const size_t saved_max_chunk_size = talloc->max_chunk_size;
    const int saved_n_chunk_limits = talloc->n_chunk_limits;
    const int saved_max_chunks = talloc->max_chunks;
    size_t saved_chunk_limits[GGML_VBUFFER_MAX_CHUNKS];
    memcpy(saved_chunk_limits, talloc->chunk_limits, sizeof(saved_chunk_limits));

    size_t max_chunk_size = ggml_backend_buft_get_max_size(galloc->bufts[buffer_id]);
    for (int i = 0; i < n_chunks; ++i) {
        talloc->chunk_limits[i] = chunk_limits[i];
        if (chunk_limits[i] < max_chunk_size) {
            max_chunk_size = chunk_limits[i];
        }
    }
    talloc->max_chunk_size = max_chunk_size < SIZE_MAX/2 ? max_chunk_size : SIZE_MAX/2;
    talloc->n_chunk_limits = n_chunks;
    talloc->max_chunks = n_chunks > GGML_VBUFFER_DEFAULT_CHUNKS ? GGML_VBUFFER_MAX_CHUNKS : GGML_VBUFFER_DEFAULT_CHUNKS;

    ggml_gallocr_plan_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    const int used_n = talloc->n_chunks;
    bool fits = used_n <= n_chunks;
    for (int c = 0; c < used_n; ++c) {
        const size_t need = ggml_dyn_tallocr_max_size(talloc, c);
        if (chunk_used != NULL && c < n_chunks) {
            chunk_used[c] = need;
        }
        if (c < n_chunks && need > chunk_limits[c]) {
            fits = false;
        }
    }
    if (chunk_used != NULL) {
        for (int c = used_n; c < n_chunks; ++c) {
            chunk_used[c] = 0;
        }
    }
    if (n_chunks_used != NULL) {
        *n_chunks_used = used_n;
    }

    talloc->max_chunk_size = saved_max_chunk_size;
    talloc->n_chunk_limits = saved_n_chunk_limits;
    talloc->max_chunks = saved_max_chunks;
    memcpy(talloc->chunk_limits, saved_chunk_limits, sizeof(saved_chunk_limits));
    ggml_dyn_tallocr_reset(talloc);
    galloc->n_nodes = 0;
    galloc->n_leafs = 0;
    return fits;
}

bool ggml_gallocr_reserve_planned(ggml_gallocr_t galloc) {
    return ggml_gallocr_reserve_buffers_impl(galloc);
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    if (ggml_gallocr_is_elided(tensor)) {
        return;
    }
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

static bool ggml_gallocr_node_needs_realloc(ggml_gallocr_t galloc, struct ggml_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (ggml_gallocr_is_elided(node)) {
        return true;
    }
    if (!node->data && !node->view_src) {
        // If we previously had data (or a backing buffer) but don't now then reallocate
        if (talloc->buffer_id < 0 || galloc->buffers[talloc->buffer_id] == NULL) {
            return false;
        }
        node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return true;
    }

    if (galloc->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return true;
    }

    for (int i = 0; i < graph->n_leafs; i++) {
        if (!ggml_gallocr_node_needs_realloc(galloc, graph->leafs[i], &galloc->leaf_allocs[i].leaf)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: leaf %s is not valid\n", __func__, graph->leafs[i]->name);
#endif
            return true;
        }
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return true;
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!ggml_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
        if (galloc->n_buffers == 1) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (!ggml_gallocr_external_fits(galloc, i)) {
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
        }
    }

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

// utils

static struct ggml_tensor ** ggml_backend_alloc_ctx_tensors_from_buft_collect(
        struct ggml_context * ctx, int * n_tensors) {
    int n = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        n++;
    }
    *n_tensors = n;
    if (n == 0) {
        return NULL;
    }

    struct ggml_tensor ** tensors = (struct ggml_tensor **) malloc(n * sizeof(struct ggml_tensor *));
    if (tensors == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %zu bytes\n", __func__, n * sizeof(struct ggml_tensor *));
        return NULL;
    }
    int i = 0;
    for (struct ggml_tensor * t = ggml_get_first_tensor(ctx); t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        tensors[i++] = t;
    }
    return tensors;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return NULL;
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, n_tensors);
    free(tensors);
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    int n_tensors = 0;
    struct ggml_tensor ** tensors = ggml_backend_alloc_ctx_tensors_from_buft_collect(ctx, &n_tensors);
    if (tensors == NULL) {
        return 0;
    }

    size_t nbytes_total = ggml_backend_buft_get_alloc_size_n(buft, tensors, n_tensors);
    free(tensors);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
