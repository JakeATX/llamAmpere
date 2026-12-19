// Pure-CPU verification harness for NANO-CLIMB Unit B (LLAMA_NANO_FUSE_TAIL) host/matcher helpers.
// Strictly CPU-only: NO CUDA runtime, NO device allocation, NO GPU interaction.

#include "ggml.h"
#include "nano-hc-tail-common.h"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                 \
            return 1;                                                                       \
        }                                                                                   \
    } while (0)

namespace {

static std::string build_nano_prompt_cache_suffix(const char * fuse_env, const char * vec_env) {
    std::string k;
    auto add = [&](const char * name, const char * val) {
        k += name;
        k += '=';
        k += val;
        k += ';';
    };
    if (nano_hc_parse_flag(fuse_env)) {
        add("LLAMA_NANO_FUSE_TAIL", "1");
        if (nano_hc_rms_norm_vec_parse(vec_env)) {
            add("GGML_CUDA_RMS_NORM_VEC", "1");
        }
    }
    return k;
}

struct nano_hparams_stub {
    uint32_t n_embd          = 3072;
    uint32_t n_layer         = 40;
    uint32_t n_head          = 16;
    uint32_t n_embd_head_k   = 256;
    uint32_t dsv4_hc_mult    = 3;
    uint32_t indexer_n_head  = 4;
    uint32_t ssm_n_group     = 24;
    uint32_t ssm_d_inner     = 1536;
    uint32_t moe_latent_size = 768;
    uint32_t n_expert        = 512;
};

static bool is_nano_variant_stub(const nano_hparams_stub & h) {
    return h.n_embd == 3072 &&
           h.n_layer == 40 &&
           h.n_head == 16 &&
           h.n_embd_head_k == 256 &&
           h.dsv4_hc_mult == 3 &&
           h.indexer_n_head == 4 &&
           h.ssm_n_group == 24 &&
           h.ssm_d_inner == 1536 &&
           h.moe_latent_size == 768 &&
           h.n_expert == 512;
}

static int test_flag_parsing() {
    CHECK(!nano_hc_parse_flag(nullptr));
    CHECK(!nano_hc_parse_flag(""));
    CHECK(!nano_hc_parse_flag("0"));
    CHECK(!nano_hc_parse_flag("false"));
    CHECK(!nano_hc_parse_flag("FALSE"));
    CHECK(!nano_hc_parse_flag("off"));
    CHECK(!nano_hc_parse_flag("no"));
    CHECK(!nano_hc_parse_flag("garbage"));
    CHECK(!nano_hc_parse_flag("1x"));

    CHECK(nano_hc_parse_flag("1"));
    CHECK(nano_hc_parse_flag("2"));
    CHECK(nano_hc_parse_flag("-1"));
    CHECK(nano_hc_parse_flag("true"));
    CHECK(nano_hc_parse_flag("TRUE"));
    CHECK(nano_hc_parse_flag("Yes"));
    CHECK(nano_hc_parse_flag("ON"));

    CHECK(!nano_hc_rms_norm_vec_parse(nullptr));
    CHECK(!nano_hc_rms_norm_vec_parse(""));
    CHECK(!nano_hc_rms_norm_vec_parse("0"));
    CHECK(nano_hc_rms_norm_vec_parse("1"));
    CHECK(nano_hc_rms_norm_vec_parse("2"));
    return 0;
}

static int test_view_chain_provenance_and_transitions() {
    ggml_init_params p = { ggml_tensor_overhead() * 64, NULL, true };
    ggml_context * ctx = ggml_init(p);
    CHECK(ctx != nullptr);

    ggml_tensor * root = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3076);
    ggml_tensor * mid  = ggml_view_1d(ctx, root, 3074, sizeof(float));
    ggml_tensor * leaf = ggml_view_1d(ctx, mid,  3072, sizeof(float));
    // Verify GGML indeed flattened view_src while keeping logical src[0]
    CHECK(leaf->view_src == root);
    CHECK(leaf->src[0]   == mid);

    // Unmarked initially
    CHECK(!nano_hc_weight_marked(root));
    CHECK(!nano_hc_weight_marked(leaf));
    CHECK(!ggml_is_nano_hc_tail(leaf));
    const uint32_t st_unmarked = nano_hc_weight_provenance_state(leaf);

    // Mark root -> propagates through multi-level views
    ggml_set_nano_hc_tail(root);
    CHECK(nano_hc_weight_marked(root));
    CHECK(nano_hc_weight_marked(mid));
    CHECK(nano_hc_weight_marked(leaf));
    CHECK(ggml_is_nano_hc_tail(leaf));
    const uint32_t st_marked = nano_hc_weight_provenance_state(leaf);
    CHECK(st_marked != st_unmarked);

    // Set draft role on root -> rejected even with Nano marker set
    ggml_set_weight_role(root, GGML_WEIGHT_ROLE_NONE, true);
    CHECK(!nano_hc_weight_marked(root));
    CHECK(!nano_hc_weight_marked(leaf));
    CHECK(!ggml_is_nano_hc_tail(leaf));
    const uint32_t st_draft_root = nano_hc_weight_provenance_state(leaf);
    CHECK(st_draft_root != st_marked);
    CHECK(st_draft_root != st_unmarked);

    // Clear draft on root, set draft on intermediate view -> still rejected
    ggml_set_weight_role(root, GGML_WEIGHT_ROLE_NONE, false);
    ggml_set_weight_role(mid,  GGML_WEIGHT_ROLE_NONE, true);
    CHECK(nano_hc_weight_marked(root));
    CHECK(!nano_hc_weight_marked(mid));
    CHECK(!nano_hc_weight_marked(leaf));
    CHECK(!ggml_is_nano_hc_tail(leaf));
    CHECK(nano_hc_weight_provenance_state(leaf) == st_draft_root);

    // Clear intermediate draft -> back to marked
    ggml_set_weight_role(mid, GGML_WEIGHT_ROLE_NONE, false);
    CHECK(nano_hc_weight_marked(leaf));
    CHECK(ggml_is_nano_hc_tail(leaf));
    CHECK(nano_hc_weight_provenance_state(leaf) == st_marked);

    // Multi-level view + reshape chain (mirrors w2 = reshape_2d(view(view(ws_root)), 1, 3))
    ggml_tensor * w_root = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 5);
    ggml_tensor * w_mid  = ggml_view_1d(ctx, w_root, 4, sizeof(float));
    ggml_tensor * w_leaf = ggml_view_1d(ctx, w_mid,  3, sizeof(float));
    ggml_tensor * w_rsh  = ggml_reshape_2d(ctx, w_leaf, 1, 3);
    ggml_set_nano_hc_tail(w_root);
    CHECK(nano_hc_weight_marked(w_rsh));
    CHECK(ggml_is_nano_hc_tail(w_rsh));
    // Draft on intermediate w_mid must veto w_rsh despite flattened view_src == w_root
    ggml_set_weight_role(w_mid, GGML_WEIGHT_ROLE_NONE, true);
    CHECK(!nano_hc_weight_marked(w_rsh));
    CHECK(!ggml_is_nano_hc_tail(w_rsh));
    ggml_set_weight_role(w_mid, GGML_WEIGHT_ROLE_NONE, false);
    CHECK(nano_hc_weight_marked(w_rsh));
    // Draft on w_leaf must also veto w_rsh
    ggml_set_weight_role(w_leaf, GGML_WEIGHT_ROLE_NONE, true);
    CHECK(!nano_hc_weight_marked(w_rsh));
    ggml_set_weight_role(w_leaf, GGML_WEIGHT_ROLE_NONE, false);
    CHECK(nano_hc_weight_marked(w_rsh));

    ggml_set_weight_role(mid, GGML_WEIGHT_ROLE_NONE, true);
    for (ggml_tensor * parent : { root, mid, ggml_scale_inplace(ctx, root, 2.0f) }) {
        ggml_tensor * raw = ggml_view_tensor(ctx, parent);
        CHECK(raw->op == GGML_OP_NONE && !raw->src[0] && raw->view_src == root);
        CHECK(!nano_hc_weight_marked(raw));
        CHECK(!ggml_is_nano_hc_tail(raw));
        ggml_set_nano_hc_tail(raw);
        ggml_tensor * nested = ggml_view_1d(ctx, raw, 3072, 0);
        CHECK(!nano_hc_weight_marked(nested));
        CHECK(!ggml_is_nano_hc_tail(nested));
    }
    ggml_set_weight_role(mid, GGML_WEIGHT_ROLE_NONE, false);

    // Non-leaf compute tensor must NEVER be accepted even if Nano flag is set
    ggml_tensor * comp = ggml_dup(ctx, root);
    ggml_set_nano_hc_tail(comp);
    CHECK(!nano_hc_weight_marked(comp));
    CHECK(!ggml_is_nano_hc_tail(comp));
    ggml_tensor * comp_view = ggml_view_1d(ctx, comp, 3072, 0);
    CHECK(!nano_hc_weight_marked(comp_view));
    CHECK(!ggml_is_nano_hc_tail(comp_view));

    // In-place compute aliases (scale_inplace, add_inplace, cpy) set view_src == root,
    // and views over them flatten view_src == root too; ALL must be rejected!
    ggml_tensor * sc_in  = ggml_scale_inplace(ctx, root, 2.0f);
    CHECK(sc_in->view_src == root);
    CHECK(!nano_hc_weight_marked(sc_in));
    CHECK(!ggml_is_nano_hc_tail(sc_in));
    ggml_tensor * sc_view = ggml_view_1d(ctx, sc_in, 3072, 0);
    CHECK(sc_view->view_src == root);
    CHECK(!nano_hc_weight_marked(sc_view));
    CHECK(!ggml_is_nano_hc_tail(sc_view));

    ggml_tensor * other   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3076);
    ggml_tensor * add_in  = ggml_add_inplace(ctx, root, other);
    CHECK(add_in->view_src == root);
    CHECK(!nano_hc_weight_marked(add_in));
    ggml_tensor * add_view = ggml_view_1d(ctx, add_in, 3072, 0);
    CHECK(!nano_hc_weight_marked(add_view));

    ggml_tensor * cpy_dst = ggml_cpy(ctx, other, root);
    CHECK(cpy_dst->view_src == root);
    CHECK(!nano_hc_weight_marked(cpy_dst));
    ggml_tensor * cpy_view = ggml_view_1d(ctx, cpy_dst, 3072, 0);
    CHECK(!nano_hc_weight_marked(cpy_view));

    ggml_free(ctx);
    return 0;
}

static int test_dual_rms_norm_edge_guards() {
    CHECK(!nano_hc_dual_rms_norm_width_ok(0));
    CHECK(!nano_hc_dual_rms_norm_width_ok(1023));
    CHECK(nano_hc_dual_rms_norm_width_ok(1024));
    CHECK(nano_hc_dual_rms_norm_width_ok(3072));
    CHECK(nano_hc_dual_rms_norm_width_ok(NANO_HC_DUAL_RMS_NORM_MAX_COLS));
    CHECK(!nano_hc_dual_rms_norm_width_ok(NANO_HC_DUAL_RMS_NORM_MAX_COLS + 1));
    CHECK(!nano_hc_dual_rms_norm_width_ok((int64_t) INT_MAX));
    CHECK(!nano_hc_dual_rms_norm_width_ok((int64_t) INT_MAX + 1));

    const void * base[6] = {
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x1000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x2000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x3000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x4000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x5000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x6000u)),
    };
    CHECK(nano_hc_dual_rms_norm_ptrs_aligned(base[0], base[1], base[2], base[3], base[4], base[5]));
    // +4B offset gamma views remain supported
    CHECK(nano_hc_dual_rms_norm_ptrs_aligned(
            base[0], reinterpret_cast<const void *>(static_cast<uintptr_t>(0x2004u)), base[2],
            base[3], reinterpret_cast<const void *>(static_cast<uintptr_t>(0x5004u)), base[5]));
    // nullptr and +1B/+2B/+3B misaligned pointers on any operand must be rejected
    for (int k = 0; k < 6; ++k) {
        for (uintptr_t off : { static_cast<uintptr_t>(1u), static_cast<uintptr_t>(2u), static_cast<uintptr_t>(3u) }) {
            const void * p[6] = { base[0], base[1], base[2], base[3], base[4], base[5] };
            p[k] = reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(base[k]) + off);
            CHECK(!nano_hc_dual_rms_norm_ptrs_aligned(p[0], p[1], p[2], p[3], p[4], p[5]));
        }
        const void * pn[6] = { base[0], base[1], base[2], base[3], base[4], base[5] };
        pn[k] = nullptr;
        CHECK(!nano_hc_dual_rms_norm_ptrs_aligned(pn[0], pn[1], pn[2], pn[3], pn[4], pn[5]));
    }
    return 0;
}

static int test_prompt_cache_isolation() {
    // Flag OFF: zero keys emitted regardless of GGML_CUDA_RMS_NORM_VEC (byte-identical to base)
    CHECK(build_nano_prompt_cache_suffix(nullptr, nullptr).empty());
    CHECK(build_nano_prompt_cache_suffix("0",     "1").empty());
    CHECK(build_nano_prompt_cache_suffix("false", "1").empty());
    CHECK(build_nano_prompt_cache_suffix("",      "1").empty());

    // Flag ON + scalar RMS: normalized single key
    const std::string k_on_scalar = build_nano_prompt_cache_suffix("1", nullptr);
    CHECK(k_on_scalar == "LLAMA_NANO_FUSE_TAIL=1;");
    CHECK(build_nano_prompt_cache_suffix("true", "0") == k_on_scalar);
    CHECK(build_nano_prompt_cache_suffix("YES",  "")  == k_on_scalar);

    // Flag ON + vector RMS: isolated distinct key
    const std::string k_on_vec = build_nano_prompt_cache_suffix("1", "1");
    CHECK(k_on_vec == "LLAMA_NANO_FUSE_TAIL=1;GGML_CUDA_RMS_NORM_VEC=1;");
    CHECK(k_on_vec != k_on_scalar);
    CHECK(build_nano_prompt_cache_suffix("on", "2") == k_on_vec);
    return 0;
}

static int test_nano_variant_predicate() {
    nano_hparams_stub nano;
    CHECK(is_nano_variant_stub(nano));

    auto check_reject = [&](auto mutator) {
        nano_hparams_stub h = nano;
        mutator(h);
        return !is_nano_variant_stub(h);
    };
    CHECK(check_reject([](nano_hparams_stub & h) { h.indexer_n_head  = 8;    })); // Flash
    CHECK(check_reject([](nano_hparams_stub & h) { h.n_embd          = 4096; })); // wider variant
    CHECK(check_reject([](nano_hparams_stub & h) { h.n_embd          = 5120; }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.n_layer         = 48;   }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.n_head          = 32;   }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.n_embd_head_k   = 128;  }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.dsv4_hc_mult    = 4;    }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.ssm_n_group     = 32;   }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.ssm_d_inner     = 2048; }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.moe_latent_size = 512;  }));
    CHECK(check_reject([](nano_hparams_stub & h) { h.n_expert        = 256;  }));
    return 0;
}

} // namespace

int main() {
    if (test_flag_parsing() != 0)                         { return 1; }
    if (test_view_chain_provenance_and_transitions() != 0) { return 1; }
    if (test_dual_rms_norm_edge_guards() != 0)            { return 1; }
    if (test_prompt_cache_isolation() != 0)               { return 1; }
    if (test_nano_variant_predicate() != 0)               { return 1; }
    printf("test-nano-hc-tail-cpu: ALL PASS\n");
    return 0;
}
