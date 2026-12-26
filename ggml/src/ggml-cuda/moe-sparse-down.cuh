#pragma once

// Exact-zero activation-sparse MoE down projection (gate-less ReLU^2 experts, MXFP4 and Q4_0).
//
// Channel-major slot layout (same size as the row-major slot, a byte permutation of it):
// for each 32-input block g of an expert with M output rows,
//   MXFP4: [ e plane (M B) | 16 nibble-pair planes (M B each) ]          = 17 * M bytes
//   Q4_0 : [ d plane (M x 2 B) | 16 nibble-pair planes (M B each) ]      = 18 * M bytes
// Plane p holds qs[p] of every row: its low nibble weights input 32*g + p, its high nibble
// input 32*g + p + 16. A warp reads one plane of 128 rows with one 32-bit load per lane, so an
// input pair that is zero for every token of a route chunk costs no weight traffic at all.
//
// Per output row the kernel computes, for 8 contiguous block slices w (warp w of the CTA):
//   s_g    = fma chain over active pairs p ascending: fma(w_lo, h[32g+p], .), fma(w_hi, h[32g+p+16], .)
//   part_w = fma chain over active blocks g ascending: fma(scale_g, s_g, .)
//   out    = ((part_0 + part_1) + ... + part_7) + 0.0f
// in IEEE round-to-nearest (immune to -use_fast_math). The weights are integers (doubled E2M1 for
// MXFP4, q - 8 for Q4_0), so s_g is never -0 and skipping zero pairs or blocks changes at most
// the sign of a zero result, which the final + 0.0f removes: the output is bit-identical to the
// dense sequence over every pair (for finite scales).

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

enum ggml_cuda_msd_format {
    GGML_CUDA_MSD_MXFP4 = 0,
    GGML_CUDA_MSD_Q4_0  = 1,
};

// value of the device layout flag of a bank in channel-major layout (anything else = row-major)
static constexpr int GGML_CUDA_MSD_LAYOUT_CM = 1;

static constexpr int GGML_CUDA_MSD_MAX_TOKENS = 16;
static constexpr int GGML_CUDA_MSD_MAX_K      = 32768;

// bytes of one 32-input block of one row (17 or 18) and of one expert slot
size_t ggml_cuda_msd_block_bytes(int fmt);
size_t ggml_cuda_msd_slot_bytes(int fmt, int64_t M, int64_t K);

// Layout conversion of n slots between distinct buffers (row-major -> channel-major, or back with
// to_rows). Slot i of src goes to slot i of dst, or with fills (device array of n (src, dst) slot
// pairs) slot fills[i].x of src goes to slot fills[i].y of dst.
void ggml_cuda_msd_pack(int fmt, const void * src, size_t src_stride, void * dst, size_t dst_stride,
                        int64_t M, int64_t K, int n, const int2 * fills, bool to_rows, cudaStream_t stream);

// In-place conversion of slots [0, n_slots) of a bank through a scratch of one slot.
void ggml_cuda_msd_flip(int fmt, void * bank, size_t slot_stride, int64_t M, int64_t K, int n_slots,
                        void * scratch, bool to_rows, cudaStream_t stream);

struct ggml_cuda_msd_args {
    int             fmt        = GGML_CUDA_MSD_MXFP4;
    bool            bf16       = false;   // h and dst are BF16 instead of FP32
    bool            dense      = false;   // treat every input pair as active (reference / benchmark)
    const void *    bank       = nullptr; // n_slots slots of slot_stride bytes
    size_t          slot_stride = 0;
    int             n_slots    = 0;
    const int *     layout     = nullptr; // device flag read at run time; nullptr = always channel-major
    int64_t         M          = 0;       // output rows
    int64_t         K          = 0;       // inputs (multiple of 32)
    const void *    h          = nullptr; // activation of route (k, t) at h + k*h_s1 + t*h_s2 elements
    int64_t         h_s1       = 0;
    int64_t         h_s2       = 0;
    const int32_t * ids        = nullptr; // slot of route (k, t) at ids[k + t*ids_s1]; out of range -> 0 output
    int64_t         ids_s1     = 0;
    int             n_used     = 0;
    int             n_tokens   = 0;
    void *          dst        = nullptr; // route (k, t) row r at dst + r + k*d_s1 + t*d_s2 elements
    int64_t         d_s1       = 0;
    int64_t         d_s2       = 0;
};

// Shape and alignment check for ggml_cuda_msd_launch.
bool ggml_cuda_msd_supported(const ggml_cuda_msd_args & a);

// Sparse down for n_tokens in [1, 16]. Tokens run in chunks of 4; routes of one chunk that select
// the same slot share each weight load (up to 4 per pass). Returns false if unsupported.
bool ggml_cuda_msd_launch(const ggml_cuda_msd_args & a, cudaStream_t stream);

// ggml integration (moe-sparse-down-bank.cu). Every function is a no-op unless
// LLAMA_CUDA_MOE_SPARSE_DOWN is on (default 1; 0 or LLAMA_DEFAULTS=legacy disables).
struct ggml_tensor;
struct ggml_cgraph;
struct ggml_backend_buffer;
struct ggml_backend_cuda_context;

bool ggml_cuda_moe_sparse_down_enabled();
// True once some bank is registered (cheap gate for the per-graph hooks).
bool ggml_cuda_moe_sparse_down_active();
// True if dst is a tagged MUL_MAT_ID that ggml_cuda_moe_sparse_down_try will run; no fused launch may include it.
bool ggml_cuda_moe_sparse_down_owns(const ggml_tensor * dst);
// Index of the first node >= i that ggml_cuda_moe_sparse_down_owns, or cgraph->n_nodes.
int  ggml_cuda_moe_sparse_down_next_owned(const ggml_cgraph * cgraph, int i);
bool ggml_cuda_moe_sparse_down_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// Before a graph runs (outside capture): register tagged banks and switch each bank the graph reads to the
// layout all of its readers need.
void ggml_cuda_moe_sparse_down_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
// Buffer coherence: true if tensor lies in a channel-major bank; ensure_rows puts such a bank back in
// row-major layout for good before the tensor is read or written through the buffer interface.
bool ggml_cuda_moe_sparse_down_is_cm(const ggml_tensor * tensor);
void ggml_cuda_moe_sparse_down_ensure_rows(const ggml_tensor * tensor);
void ggml_cuda_moe_sparse_down_on_buffer_free(ggml_backend_buffer * buffer);
