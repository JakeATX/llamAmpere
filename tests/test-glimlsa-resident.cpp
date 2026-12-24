// GLIMLSA-RES: CPU checks for the Muse Glimmer 1.5 LSA residency fix.
//   1. SJKV128-HALF follower marker (ggml-inksj.h): side survives, follower is distinct from the first sub-node, the
//      pair-packed INKSJ marker and INKREL are never read as a half node.
//   2. Resident block pick (llama_lsa_cfg_from_env): explicit LLAMA_LSA_RESIDENT=<pct> / _MIB with no LLAMA_LSA_BLOCK
//      picks whole 128-cell blocks ranked by the block logsumexp (blk_lse); an explicit LLAMA_LSA_BLOCK,
//      LLAMA_LSA_RESIDENT_BLOCK=0, =auto residency and no residency keep the old pick; an explicit LLAMA_LSA_BLK_LSE or
//      LLAMA_LSA_REC_BLK keeps the user's block score.

#include "llama-lsa.h"
#include "ggml.h"
#include "ggml-inksj.h"
#include "ggml-inkrel.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <utility>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

#if defined(_WIN32)
static void set_env(const char * k, const char * v) { _putenv_s(k, v ? v : ""); }
#else
static void set_env(const char * k, const char * v) { if (v) { setenv(k, v, 1); } else { unsetenv(k); } }
#endif

static const char * const k_env[] = {
    "LLAMA_LSA_MODE", "LLAMA_LSA_BLOCK", "LLAMA_LSA_RESIDENT", "LLAMA_LSA_RESIDENT_MIB", "LLAMA_LSA_RESIDENT_BLOCK",
    "LLAMA_LSA_BLK_LSE", "LLAMA_LSA_REC_BLK",
};

static llama_lsa_config cfg_with(std::initializer_list<std::pair<const char *, const char *>> kv) {
    for (const char * k : k_env) {
        set_env(k, nullptr);
    }
    set_env("LLAMA_LSA_MODE", "key");
    for (const auto & p : kv) {
        set_env(p.first, p.second);
    }
    return llama_lsa_cfg_from_env();
}

static void test_half_marker() {
    ggml_tensor q = {}, k = {}, v = {}, body = {}, desc = {}, node = {};
    q.ne[0] = k.ne[0] = v.ne[0] = 256;
    node.op     = GGML_OP_FLASH_ATTN_EXT;
    node.src[0] = &q;
    node.src[1] = &k;
    node.src[2] = &v;
    node.src[5] = &body;
    node.src[6] = &desc;

    CHECK(ggml_flash_attn_ext_sj_half(&node) == -1);
    CHECK(!ggml_flash_attn_ext_sj_half_follower(&node));

    for (int side = 0; side < 2; ++side) {
        ggml_tensor n = node;
        ggml_flash_attn_ext_set_sj_half(&n, side);
        CHECK(ggml_flash_attn_ext_sj_half(&n) == side);
        CHECK(!ggml_flash_attn_ext_sj_half_follower(&n));
        ggml_flash_attn_ext_set_sj_half_follower(&n);
        CHECK(ggml_flash_attn_ext_sj_half(&n) == side); // the half kernels still see their half
        CHECK(ggml_flash_attn_ext_sj_half_follower(&n));
        CHECK(!ggml_flash_attn_ext_is_inksj(&n));
        CHECK(!ggml_flash_attn_ext_is_inkrel(&n));
    }

    // other users of the slot never read as a half node or a follower
    {
        ggml_tensor n = node;
        n.op_params[GGML_INKSJ_PARAM] = GGML_INKSJ_MAGIC;
        CHECK(ggml_flash_attn_ext_sj_half(&n) == -1 && !ggml_flash_attn_ext_sj_half_follower(&n));
        n.op_params[GGML_INKSJ_PARAM] = GGML_INKREL_MAGIC;
        CHECK(ggml_flash_attn_ext_sj_half(&n) == -1 && !ggml_flash_attn_ext_sj_half_follower(&n));
        n.op_params[GGML_INKSJ_PARAM] = GGML_INKSJ_HALF_MAGIC + 4;
        CHECK(ggml_flash_attn_ext_sj_half(&n) == -1 && !ggml_flash_attn_ext_sj_half_follower(&n));
        n.op_params[GGML_INKSJ_PARAM] = GGML_INKSJ_HALF_MAGIC - 1;
        CHECK(ggml_flash_attn_ext_sj_half(&n) == -1 && !ggml_flash_attn_ext_sj_half_follower(&n));
    }

    // a node without the SJ-KVaRN descriptor is never a half node
    {
        ggml_tensor n = node;
        n.op_params[GGML_INKSJ_PARAM] = GGML_INKSJ_HALF_MAGIC + GGML_INKSJ_HALF_FOLLOW;
        n.src[6] = nullptr;
        CHECK(ggml_flash_attn_ext_sj_half(&n) == -1 && !ggml_flash_attn_ext_sj_half_follower(&n));
    }
    printf("half marker: ok\n");
}

static void test_resident_block() {
    llama_lsa_config c;

    c = cfg_with({});
    CHECK(c.block == 0 && !c.resident_block_auto && !c.blk_lse);

    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}});
    CHECK(c.block == 128 && c.resident_block_auto && c.resident == 20.0 && c.blk_lse && !c.rec_blk);

    c = cfg_with({{"LLAMA_LSA_RESIDENT_MIB", "300"}});
    CHECK(c.block == 128 && c.resident_block_auto && c.blk_lse);

    // an explicit block score choice wins over the auto logsumexp ranking
    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}, {"LLAMA_LSA_BLK_LSE", "0"}});
    CHECK(c.block == 128 && c.resident_block_auto && !c.blk_lse);
    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}, {"LLAMA_LSA_REC_BLK", "1"}});
    CHECK(c.block == 128 && c.resident_block_auto && !c.blk_lse && c.rec_blk);

    // explicit LLAMA_LSA_BLOCK (any value): the old pick, no auto ranking
    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}, {"LLAMA_LSA_BLOCK", "0"}});
    CHECK(c.block == 0 && !c.resident_block_auto && !c.blk_lse);
    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}, {"LLAMA_LSA_BLOCK", "128"}});
    CHECK(c.block == 128 && !c.resident_block_auto && !c.blk_lse);
    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}, {"LLAMA_LSA_BLOCK", "64"}});
    CHECK(c.block == 64 && !c.resident_block_auto && !c.blk_lse);

    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}, {"LLAMA_LSA_RESIDENT_BLOCK", "0"}});
    CHECK(c.block == 0 && !c.resident_block_auto && !c.blk_lse);

    c = cfg_with({{"LLAMA_LSA_RESIDENT", "auto"}});
    CHECK(c.block == 0 && !c.resident_block_auto && c.resident_auto && !c.blk_lse);

    c = cfg_with({{"LLAMA_LSA_RESIDENT", "0"}});
    CHECK(c.block == 0 && !c.resident_block_auto && !c.blk_lse);

    // the ring stays whole blocks of the resolved block size
    c = cfg_with({{"LLAMA_LSA_RESIDENT", "20"}});
    CHECK(c.ring_rows % 128 == 0 && c.ring_rows >= 2*128);

    for (const char * k : k_env) {
        set_env(k, nullptr);
    }
    printf("resident block pick: ok\n");
}

int main() {
    test_half_marker();
    test_resident_block();
    printf("test-glimlsa-resident: all passed\n");
    return 0;
}
