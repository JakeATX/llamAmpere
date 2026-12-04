#pragma once
// [Q8P] Row-local natural plane index helpers shared by q8p-kern.cuh and mmq-load-tiles.cuh.
//
// Each eligible Q8_0 row (nb = K / 32, nb % 8 == 0, row_bytes = 34 * nb, 16-byte aligned) is stored in place as:
//   - bytes [0, 32*nb):     int8 weight plane in natural block-linear order (block ib, int32 word kqs at ib*8 + kqs).
//                           One 8-block iteration (256 weights) is 256 contiguous 16-byte aligned bytes (2 cache lines):
//                           decode warp reads uint2/lane (256B coalesced); MMQ prefill reads 16 threads/row x uint4.
//   - bytes [32*nb, 34*nb): fp16 scale plane in natural block-linear order (block ib at d[ib], 16-byte aligned).
//                           One 8-block iteration is 16 contiguous bytes; 8 iterations (64 blocks) are 128 bytes
//                           (1 cache line: decode warp reads 1 uint32/lane = 1 reg/row and broadcasts via __shfl_sync;
//                           MMQ prefill reads 2 threads/row x uint2 -> float4 STS.128).

static __device__ __host__ __forceinline__ int q8p_qs_word_idx(const int ib, const int kqs, const int ni) {
    (void) ni;
    return (ib << 3) + kqs;
}

static __device__ __host__ __forceinline__ int q8p_d_idx(const int ib, const int ni) {
    (void) ni;
    return ib;
}
