#pragma once
// [Q8P] Row-local plane index bijections shared by q8p-kern.cuh and mmq-load-tiles.cuh.

// Exact bijection for int32 word kqs (0..7) of Q8_0 block ib (0..nb-1) inside a planar row (ni = nb / 8).
// Each pair of consecutive k_q8a16 iterations (2*p, 2*p+1) occupies 512 bytes (128 int32 words):
// lane l = (b0 << 2) | iq owns a 16-byte aligned uint4 at offset 512*p + 16*l holding iteration 2*p (.x, .y)
// followed by iteration 2*p+1 (.z, .w). An odd trailing iteration occupies 256 bytes (8-byte uint2 per lane).
static __device__ __host__ __forceinline__ int q8p_qs_word_idx(const int ib, const int kqs, const int ni) {
    const int i    = ib >> 3;
    const int b0   = ib & 7;
    const int iq   = kqs >> 1;
    const int w    = kqs & 1;
    const int lane = (b0 << 2) | iq;
    const int n2   = ni & ~1;
    if (i < n2) {
        return ((i >> 1) << 7) + (lane << 2) + ((i & 1) << 1) + w;
    }
    return (n2 << 6) + (lane << 1) + w;
}

// Exact bijection for the fp16 scale of Q8_0 block ib (0..nb-1) inside a planar row's scale plane (ni = nb / 8).
// Groups of 8 iterations (64 blocks = 128 B) store 8 consecutive fp16 scales per b0 (16 B = one uint4 per b0).
// Remaining pairs store half2 per b0 (4 B = one uint32_t per b0); any odd trailing iteration stores 1 half per b0.
static __device__ __host__ __forceinline__ int q8p_d_idx(const int ib, const int ni) {
    const int i  = ib >> 3;
    const int b0 = ib & 7;
    const int n8 = ni & ~7;
    if (i < n8) {
        return ((i >> 3) << 6) + (b0 << 3) + (i & 7);
    }
    const int n2 = ni & ~1;
    if (i < n2) {
        return (n8 << 3) + (((i - n8) >> 1) << 4) + (b0 << 1) + (i & 1);
    }
    return (n2 << 3) + b0;
}
