// Host checks for the sm_86 MoE helpers (no CUDA runtime needed):
//   - moe-smem-compact.cuh: the replay of the device bitonic compaction network matches the std::sort definition,
//     every (token, rank) pair lands in exactly one group, groups never exceed MOE_GROUP_MAX_ROUTES
//   - mxfp4-ampere.cuh: the 4-PRMT and 6-PRMT E2M1 decodes equal the table decode for all 65536 16-bit nibble patterns,
//     in both the swizzled (MoE kernels) and planar (block_mxfp4 / vec_dot) orders, mxfp4_load_qs8 returns the 8 qs
//     bytes at every address alignment, and the biased-float conversion is exact for every block sum in
//     [-49152, 49152] plus the ends of its valid range

#include "mmid-mxfp4-down-common.h"
#include "moe-smem-compact.cuh"
#include "mxfp4-ampere.cuh"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

uint64_t g_state = 0x6a09e667f3bcc909ull;

uint32_t rnd() {
    g_state ^= g_state << 13;
    g_state ^= g_state >> 7;
    g_state ^= g_state << 17;
    return (uint32_t) (g_state >> 16);
}

int g_fail = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        if (g_fail < 20) {
            fprintf(stderr, "FAIL: %s\n", what);
        }
        ++g_fail;
    }
}

bool same_group(const moe_route_group & a, const moe_route_group & b) {
    return memcmp(&a, &b, sizeof(a)) == 0;
}

// Runs one shape; returns the number of groups.
int run_case(int n_ids, int n_tok, int n_exp, int ids_stride, int mask_pct) {
    const int n_pairs = n_ids * n_tok;
    std::vector<int32_t> ids((size_t) ids_stride * n_tok, 0x7f7f7f7f);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < n_ids; ++r) {
            int32_t e = (int32_t) (rnd() % (uint32_t) n_exp);
            const uint32_t m = rnd() % 100;
            if ((int) m < mask_pct) {
                e = (m & 1) ? -1 : n_exp + (int32_t) (rnd() % 4);
            }
            ids[(size_t) t * ids_stride + r] = e;
        }
    }
    const int max_groups = n_pairs;
    std::vector<moe_route_group> ref(max_groups), emu(max_groups);
    const int n_ref = moe_compact_reference(ids.data(), n_ids, n_tok, ids_stride, n_exp, ref.data(), max_groups);
    const int n_emu = moe_compact_emulate(ids.data(), n_ids, n_tok, ids_stride, n_exp, emu.data(), max_groups);

    char what[160];
    snprintf(what, sizeof(what), "group count n_ids=%d n_tok=%d n_exp=%d (%d vs %d)", n_ids, n_tok, n_exp, n_ref, n_emu);
    check(n_ref == n_emu, what);
    for (int g = 0; g < max_groups; ++g) {
        snprintf(what, sizeof(what), "group %d differs n_ids=%d n_tok=%d n_exp=%d", g, n_ids, n_tok, n_exp);
        check(same_group(ref[g], emu[g]), what);
    }

    std::vector<int> seen(n_pairs, 0);
    for (int g = 0; g < n_ref; ++g) {
        const moe_route_group & G = ref[g];
        check(G.n_routes >= 1 && G.n_routes <= MOE_GROUP_MAX_ROUTES, "group size out of range");
        for (int j = 0; j < G.n_routes; ++j) {
            const int t = G.tok[j];
            const int r = G.rank[j];
            if (t >= n_tok || r >= n_ids) {
                check(false, "route index out of range");
                continue;
            }
            const int32_t e = ids[(size_t) t * ids_stride + r];
            const bool valid = e >= 0 && e < n_exp;
            check(valid ? G.expert == e : G.expert == -1, "route expert mismatch");
            ++seen[t * n_ids + r];
        }
    }
    for (int p = 0; p < n_pairs; ++p) {
        check(seen[p] == 1, "route not covered exactly once");
    }
    for (int g = n_ref; g < max_groups; ++g) {
        check(ref[g].n_routes == 0 && ref[g].expert == -1, "sentinel expected");
    }
    return n_ref;
}

void test_compaction() {
    int n_cases = 0;
    long long n_groups = 0;
    const int exps[] = { 1, 3, 8, 64, 512 };
    for (int n_tok = 1; n_tok <= 16; ++n_tok) {
        for (int n_ids = 1; n_ids <= 16; ++n_ids) {
            if (!moe_compact_shape_ok(n_ids, n_tok)) {
                continue;
            }
            for (int n_exp : exps) {
                for (int mask_pct : { 0, 10, 100 }) {
                    for (int rep = 0; rep < 3; ++rep) {
                        const int stride = n_ids + (int) (rnd() % 3);
                        n_groups += run_case(n_ids, n_tok, n_exp, stride, mask_pct);
                        ++n_cases;
                    }
                }
            }
        }
    }
    // the decode / verify shapes of the target model and the largest map
    for (int n_tok : { 2, 8, 9, 16, 25 }) {
        for (int rep = 0; rep < 50; ++rep) {
            n_groups += run_case(10, n_tok, 512, 10, rep % 5 == 0 ? 5 : 0);
            ++n_cases;
        }
    }
    for (int rep = 0; rep < 50; ++rep) {
        n_groups += run_case(16, 16, 4, 16, 0);
        n_groups += run_case(8, 32, 2, 8, 0);
        n_cases += 2;
    }
    printf("compaction: %d cases, %lld groups\n", n_cases, n_groups);
}

int32_t e2m1(uint32_t nib) {
    static const int8_t v[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
    return v[nib & 15];
}

uint32_t pack4(int32_t a, int32_t b, int32_t c, int32_t d) {
    return (uint32_t) (uint8_t) a | ((uint32_t) (uint8_t) b << 8) | ((uint32_t) (uint8_t) c << 16) | ((uint32_t) (uint8_t) d << 24);
}

void test_decode() {
    int n = 0;
    for (uint32_t lo = 0; lo < 65536; ++lo) {
        // the upper half gets an independent pattern so both lanes of the pair are covered
        const uint32_t hi = (lo * 40503u + 0x9e37u) & 0xFFFFu;
        const uint32_t q4 = lo | (hi << 16);
        uint8_t b[4];
        memcpy(b, &q4, 4);

        const mxfp4_amp_i2 sw = mxfp4_decode_swizzled_pair(q4);
        check((uint32_t) sw.x == pack4(e2m1(b[0]), e2m1(b[0] >> 4), e2m1(b[1]), e2m1(b[1] >> 4)), "swizzled .x vs table");
        check((uint32_t) sw.y == pack4(e2m1(b[2]), e2m1(b[2] >> 4), e2m1(b[3]), e2m1(b[3] >> 4)), "swizzled .y vs table");

        uint32_t old_x, old_y;
        mmid_mxfp4_down_host_decode_interleaved(q4, old_x, old_y);
        check((uint32_t) sw.x == old_x && (uint32_t) sw.y == old_y, "swizzled vs previous 6-PRMT decoder");

        const mxfp4_amp_i2 pl = mxfp4_decode_planar_pair(q4);
        check((uint32_t) pl.x == pack4(e2m1(b[0]), e2m1(b[1]), e2m1(b[2]), e2m1(b[3])), "planar .x vs table");
        check((uint32_t) pl.y == pack4(e2m1(b[0] >> 4), e2m1(b[1] >> 4), e2m1(b[2] >> 4), e2m1(b[3] >> 4)), "planar .y vs table");

        const mxfp4_amp_i2 sw6 = mxfp4_decode_swizzled_pair_6prmt(q4);
        check(sw6.x == sw.x && sw6.y == sw.y, "swizzled 6-PRMT vs 4-PRMT");
        const mxfp4_amp_i2 pl6 = mxfp4_decode_planar_pair_6prmt(q4);
        check(pl6.x == pl.x && pl6.y == pl.y, "planar 6-PRMT vs 4-PRMT");
        ++n;
    }
    printf("decode: %d patterns\n", n);
}

void test_load_qs8() {
    // 64 block_mxfp4 (17 bytes) in a word-aligned buffer; the tail pad covers the last word a load may touch
    alignas(16) uint8_t buf[64 * MMID_MXFP4_DOWN_BLK_BYTES + 16];
    for (auto & v : buf) {
        v = (uint8_t) rnd();
    }
    int n = 0;
    int seen[4] = { 0, 0, 0, 0 };
    for (int blk = 0; blk < 64; ++blk) {
        for (int half = 0; half < 2; ++half) {
            const uint8_t * p = buf + blk * MMID_MXFP4_DOWN_BLK_BYTES + 1 + 8 * half;
            const mxfp4_amp_u2 r = mxfp4_load_qs8(p);
            uint32_t x, y;
            memcpy(&x, p,     4);
            memcpy(&y, p + 4, 4);
            check(r.x == x && r.y == y, "mxfp4_load_qs8 vs byte loads");
            ++seen[(uintptr_t) p & 3];
            ++n;
        }
    }
    check(seen[0] > 0 && seen[1] > 0 && seen[2] > 0 && seen[3] > 0, "mxfp4_load_qs8 covers all 4 alignments");
    printf("load_qs8: %d loads (alignment 0/1/2/3: %d/%d/%d/%d)\n", n, seen[0], seen[1], seen[2], seen[3]);
}

void test_zero_i2f() {
    int n = 0;
    for (int32_t s = -49152; s <= 49152; ++s) {
        const float f = mxfp4_zero_i2f(MXFP4_ZERO_I2F_BIAS_I32 + s);
        const float r = (float) s;
        check(memcmp(&f, &r, sizeof(f)) == 0, "zero-i2f in block range");
        ++n;
    }
    for (int32_t s : { -MXFP4_ZERO_I2F_MAX_ABS, -MXFP4_ZERO_I2F_MAX_ABS + 1, MXFP4_ZERO_I2F_MAX_ABS - 1, MXFP4_ZERO_I2F_MAX_ABS }) {
        const float f = mxfp4_zero_i2f(MXFP4_ZERO_I2F_BIAS_I32 + s);
        check(f == (float) s, "zero-i2f at the range ends");
        ++n;
    }
    // sum of a full block: 32 products of an E2M1 value and an int8, seeded with the bias the kernels use
    for (int rep = 0; rep < 100000; ++rep) {
        int32_t acc = MXFP4_ZERO_I2F_BIAS_I32;
        int32_t s = 0;
        for (int k = 0; k < 32; ++k) {
            const int32_t w = e2m1(rnd());
            const int32_t x = (int32_t) (int8_t) rnd();
            acc += w * x;
            s   += w * x;
        }
        check(mxfp4_zero_i2f(acc) == (float) s, "zero-i2f on random block sums");
        ++n;
    }
    printf("zero-i2f: %d values\n", n);
}

} // namespace

int main() {
    test_compaction();
    test_decode();
    test_load_qs8();
    test_zero_i2f();
    if (g_fail != 0) {
        fprintf(stderr, "test-moe-smem-compact: %d failures\n", g_fail);
        return 1;
    }
    printf("test-moe-smem-compact: OK\n");
    return 0;
}
