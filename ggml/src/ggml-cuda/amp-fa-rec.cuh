#pragma once
// Key tiles (64 cells) of one 128-wide head out of the records of an SJ-KVaRN 4/4 cache of paired heads, for the attention of amp-fa-kernel.cuh. Every warp has the
// 4-bit words of 16 of the channels: it loads them into registers while the tensor cores work, and behind its P V, when nobody waits for it, it writes them as F16 rows
// over an older tile. Same values as k_ink_sj_d128_expand, which writes the whole cache as F16 first.
#include "common.cuh"

namespace amp_fa {

static __device__ __forceinline__ half2    u2h(const uint32_t u) { half2 h; memcpy(&h, &u, sizeof(h)); return h; }
static __device__ __forceinline__ uint32_t h2u(const half2 h)    { uint32_t u; memcpy(&u, &h, sizeof(u)); return u; }

constexpr int REC_G = 128, REC_D = 256; // cells and channels of a record

struct rec_cache { // one head of a cache
    const char *    recs;
    const int32_t * table;
    size_t          stride;
    int             side, first, last; // half of the pair, key tiles [first, last) lie in records
    int             cap, end;          // rows of the ring behind the first cells, cells of the cache
    __device__ __forceinline__ rec_cache() {}
    __device__ __forceinline__ rec_cache(const char * body, const int32_t * desc, const int hkv) {
        const int size = __ldg(desc + GGML_SJKVARN_DESC_RECBYTES);
        recs   = body + (size_t) (hkv >> 1)*size;
        stride = (size_t) __ldg(desc + GGML_SJKVARN_DESC_HKV)*size;
        table  = __ldg(desc + GGML_SJKVARN_DESC_TABLE) ? desc + GGML_SJKVARN_DESC_N_ENTRIES : nullptr;
        side   = hkv & 1;
        first  = __ldg(desc + GGML_SJKVARN_DESC_S)/64;
        last   = __ldg(desc + GGML_SJKVARN_DESC_B)/64;
        cap    = __ldg(desc + GGML_SJKVARN_DESC_CAP);
        end    = __ldg(desc + GGML_SJKVARN_DESC_N);
    }
    __device__ __forceinline__ bool has(const int j) const { return j >= first && j < last; }
    // the other tiles come as F16 rows without the gap between them (k_ink_sj_d128_rest)
    __device__ __forceinline__ int rest(const int j) const { return j < first ? j : j - (last - first); }
    // or from the q8_0 rows of the cache: row of the first cell of tile j. S and the ring are whole tiles
    __device__ __forceinline__ int row(const int j) const { return j < first ? 64*j : 64*first + (64*(j - first))%cap; }
};

// a thread's share of a tile of K or V: channels 16c to 16c + 15, c = warp
struct rec_tile {
    uint32_t w[4];
    uint32_t a[2];  // K: scales and zero points of its channels, V: scales
    uint32_t b[2];
    uint16_t s[2];  // K: factors of its cells, V: scales. Four lanes want the same eight, each of them keeps two
    uint16_t z[2];  // V: zero points

    __device__ __forceinline__ void load(const rec_cache & kv, const int v, const int j, const int warp, const int lane) {
        constexpr int payload = REC_D/2*REC_G, scale = 2*payload, zero = scale + 2*REC_D, tok = zero + 2*REC_D, vch = tok + 2*REC_G, vs = vch + 2*REC_D, vz = vs + 2*REC_G;
        const int in = j - kv.first, g = in >> 1, s0 = 4*(in & 1), r = lane >> 2, q = lane & 3;
        const char * rec = kv.recs + (size_t) (kv.table ? __ldg(kv.table + g) : g)*kv.stride;
        const uint32_t * word = (const uint32_t *) (rec + (v ? payload : 0)) + (s0*(REC_D/16) + 8*kv.side + warp)*32 + lane;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            w[n] = __ldg(word + n*(REC_D/16)*32);
        }
        const int c = 8*kv.side + warp;
        if (v) { // pairs of channels (r & ~1, r | 1), 8 more
            const uint32_t * p = (const uint32_t *) (rec + vch) + c;
            a[0] = __ldg(p + (r & ~1)*(REC_D/16));
            a[1] = __ldg(p + (r |  1)*(REC_D/16));
        } else {
            const uint2 x = __ldg((const uint2 *) (rec + scale) + q*(REC_D/16) + c), y = __ldg((const uint2 *) (rec + zero) + q*(REC_D/16) + c);
            a[0] = x.x;
            a[1] = x.y;
            b[0] = y.x;
            b[1] = y.y;
        }
        const int at = 16*s0 + (v ? 2*q + (r & 1) + 16*(r >> 1) : r + 16*q);
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            s[n] = __ldg((const uint16_t *) (rec + (v ? vs : tok)) + at + 8*n);
            if (v) {
                z[n] = __ldg((const uint16_t *) (rec + vz) + at + 8*n);
            }
        }
    }

    // The same for a tile that is not sealed: `rows` = its first q8_0 row (256 channels, 8 blocks of 32), nb bytes from row to row. w, a, b: words of the cells 8 n + r,
    // from a multiple of 4 on, 2 bytes early in every other block; s: scales and z: the last two channels then missing, of the cells 8 (2 q + n) + r
    __device__ __forceinline__ uint32_t & word(const int n) { return n < 4 ? w[n] : n < 6 ? a[n - 4] : b[n - 6]; }
    __device__ __forceinline__ void load_rows(const char * rows, const size_t nb, const int side, const int warp, const int lane) {
        const int r = lane >> 2, q = lane & 3;
        const char * block = rows + r*nb + 34*(4*side + (warp >> 1)), * at = block + 2 + 16*(warp & 1);
        const char * p = at + 4*q - ((warp & 2) ? 0 : 2);
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            word(n) = __ldg((const uint32_t *) (p + 8*n*nb));
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
            s[n] = __ldg((const uint16_t *) (block + 8*(2*q + n)*nb));
            z[n] = __ldg((const uint16_t *) (at + 14 + 8*(2*q + n)*nb));
        }
    }
    // visible: cells of the tile in front of the end of the cache, the others become zeros (the mask does not hide a NaN in K)
    __device__ __forceinline__ void put_rows(char * to, const int k_row, const int visible, const int warp, const int lane) const {
        const int  r = lane >> 2, q = lane & 3;
        const bool early = (warp & 2) == 0;
        const half2 m1152 = make_half2(1152.0f, 1152.0f);
        const int c0 = early ? (q ? 2*q - 1 : 7) : 2*q, c1 = early ? 2*q : 2*q + 1; // pairs of channels
#pragma unroll
        for (int n = 0; n < 8; ++n) {
            const int from = 4*r + (n >> 1), cell = 8*n + r;
            uint32_t x = const_cast<rec_tile *>(this)->word(n);
            const uint32_t o = __shfl_sync(0xFFFFFFFFu, (uint32_t) z[n & 1], from), d = __shfl_sync(0xFFFFFFFFu, (uint32_t) s[n & 1], from);
            x = (early && q == 0 ? (x & 0xFFFF0000u) | o : x) ^ 0x80808080u;
            const half2 f = u2h(cell < visible ? d*0x00010001u : 0u);
            uint32_t * row = (uint32_t *) (to + cell*k_row) + 8*warp;
            row[c0] = h2u(__hmul2(__hsub2(u2h((x & 0xFFu) | ((x & 0xFF00u) << 8)  | 0x64006400u), m1152), f)); // 1024 + 128 + v is exact
            row[c1] = h2u(__hmul2(__hsub2(u2h(((x >> 16) & 0xFFu) | ((x >> 8) & 0xFF0000u) | 0x64006400u), m1152), f));
        }
    }

    // four pairs of 4-bit values as F16
    static __device__ __forceinline__ void pairs(const uint32_t x, half2 (&q)[4]) {
        const half2 m1024 = make_half2(1024.0f, 1024.0f), c16 = make_half2(0.0625f, 0.0625f), m64 = make_half2(-64.0f, -64.0f);
        const uint32_t y = x >> 8;
        q[0] = __hsub2(u2h((x & 0x000F000Fu) | 0x64006400u), m1024);
        q[1] = __hfma2(u2h((x & 0x00F000F0u) | 0x64006400u), c16, m64);
        q[2] = __hsub2(u2h((y & 0x000F000Fu) | 0x64006400u), m1024);
        q[3] = __hfma2(u2h((y & 0x00F000F0u) | 0x64006400u), c16, m64);
    }
    static __device__ __forceinline__ half2 both(const uint16_t x) { return u2h(x*0x00010001u); }
    // the pair of strip n: K from lane 4r + n, V from lane 4(2n + (r & 1)) + q
    static __device__ __forceinline__ half2 of(const uint16_t x, const int v, const int n, const int r, const int q) {
        return both(__shfl_sync(0xFFFFFFFFu, (uint32_t) x, v ? 4*(2*n + (r & 1)) + q : 4*r + n));
    }

    // rows of k_row bytes at `to`
    __device__ __forceinline__ void put(const int v, char * to, const int k_row, const int warp, const int lane) const {
        const int r = lane >> 2, q = lane & 3;
        half2 f[2] = {}, g[2] = {};
        if (v) { // scales of channels r & ~1, r | 1, and 8 further
            f[0] = u2h((a[0] & 0xFFFFu) | (a[1] << 16));
            f[1] = u2h((a[0] >> 16) | (a[1] & 0xFFFF0000u));
        } else {
            f[0] = u2h(a[0]);
            f[1] = u2h(a[1]);
            g[0] = u2h(b[0]);
            g[1] = u2h(b[1]);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const half2 sn[2] = { of(s[0], v, n, r, q), of(s[1], v, n, r, q) };
            const half2 zn[2] = { v ? of(z[0], v, n, r, q) : half2{}, v ? of(z[1], v, n, r, q) : half2{} };
            uint32_t x = w[n];
            if (v) { // a word has pairs of cells of channel r: with the lane of the neighbour channel they become pairs of channels of one cell
                const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, x, 4);
                x = r & 1 ? (o >> 16) | (x & 0xFFFF0000u) : (x & 0xFFFFu) | (o << 16);
            }
            half2 p[4];
            pairs(x, p);
            uint32_t * row = (uint32_t *) (to + (16*n + (v ? 2*q + (r & 1) : r))*k_row) + 8*warp;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                // K: l & 1 the cell 8 further, l >> 1 the channels 8 further; V the other way round
                const int cell = v ? l >> 1 : l & 1, ch = v ? l & 1 : l >> 1;
                const half2 y = v ? __hmul2(__hfma2(p[l], sn[cell], zn[cell]), f[ch]) : __hmul2(__hfma2(p[l], f[ch], g[ch]), sn[cell]);
                *(uint32_t *) ((char *) (row + 4*ch + (v ? r >> 1 : q)) + 8*cell*k_row) = h2u(y);
            }
        }
    }
};

} // namespace amp_fa
