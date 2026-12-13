// Unit and 2-GPU integration tests for Meta-backend custom per-device buffer types
// and 2-card tensor-split resident KV cache residency (Dynamic Tiered KV Phase 1).

#include "ggml.h"
#include "ggml-backend.h"
#include "../src/llama-split-buft.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, #cond); \
        return 1; \
    } \
} while (0)

struct test_split_ud {
    size_t n_devs = 2;
};

static struct ggml_backend_meta_split_state test_get_split_state(const struct ggml_tensor * tensor, void * userdata) {
    const auto * ud = static_cast<const test_split_ud *>(userdata);
    ggml_backend_meta_split_state ss{};
    ss.n_segments = 1;
    ss.nr[0] = 1;
    if (tensor != nullptr && strncmp(tensor->name, "cache_sj_kvarn_split", 20) == 0) {
        ss.axis = GGML_BACKEND_SPLIT_AXIS_0;
        const int64_t half = tensor->ne[0] / (int64_t) ud->n_devs;
        for (size_t d = 0; d < ud->n_devs; ++d) {
            ss.ne[d] = half;
        }
        return ss;
    }
    ss.axis = GGML_BACKEND_SPLIT_AXIS_MIRRORED;
    return ss;
}

static int verify_roundtrip(ggml_backend_buffer_type_t meta_buft, const char * tensor_name,
        int64_t ne0, int64_t ne1, bool is_2d, uint8_t seed) {
    ggml_init_params params = { 4 * ggml_tensor_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    CHECK(ctx != nullptr);

    ggml_tensor * t = is_2d
        ? ggml_new_tensor_2d(ctx, GGML_TYPE_I8, ne0, ne1)
        : ggml_new_tensor_1d(ctx, GGML_TYPE_I8, ne0 * ne1);
    ggml_set_name(t, tensor_name);

    const size_t est = ggml_backend_alloc_ctx_tensors_from_buft_size(ctx, meta_buft);
    CHECK(est > 0);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, meta_buft);
    CHECK(buf != nullptr);

    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> src(nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        src[i] = static_cast<uint8_t>((i * 131u + seed * 17u + (i >> 11)) & 0xffu);
    }
    ggml_backend_tensor_set(t, src.data(), 0, nbytes);

    std::vector<uint8_t> dst(nbytes, 0);
    ggml_backend_tensor_get(t, dst.data(), 0, nbytes);
    CHECK(memcmp(src.data(), dst.data(), nbytes) == 0);

    // Partial-range set/get (record slice [1, ne1-1)) matching state_write/read_sj_kvarn access patterns
    if (is_2d && ne1 >= 4) {
        const size_t row_bytes = (size_t) ne0;
        const size_t part_off  = row_bytes;
        const size_t part_size = (size_t) (ne1 - 2) * row_bytes;
        std::vector<uint8_t> patch(part_size);
        for (size_t i = 0; i < part_size; ++i) {
            patch[i] = static_cast<uint8_t>((i * 73u + seed * 31u + 0x5au) & 0xffu);
        }
        ggml_backend_tensor_set(t, patch.data(), part_off, part_size);

        // Partial read of the patched slice must match patch bit-for-bit
        std::vector<uint8_t> part_out(part_size, 0);
        ggml_backend_tensor_get(t, part_out.data(), part_off, part_size);
        CHECK(memcmp(patch.data(), part_out.data(), part_size) == 0);

        // Full read must show untouched border records + patched middle records
        std::vector<uint8_t> expected = src;
        memcpy(expected.data() + part_off, patch.data(), part_size);
        ggml_backend_tensor_get(t, dst.data(), 0, nbytes);
        CHECK(memcmp(expected.data(), dst.data(), nbytes) == 0);
    }

    // Clear and verify zeroing across every backing simple buffer
    ggml_backend_buffer_clear(buf, 0);
    ggml_backend_tensor_get(t, dst.data(), 0, nbytes);
    for (size_t i = 0; i < nbytes; ++i) {
        if (dst[i] != 0) {
            fprintf(stderr, "FAIL: buffer_clear did not zero byte %zu (got %u)\n", i, dst[i]);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return 1;
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return 0;
}

static int test_cpu_meta_api() {
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    CHECK(cpu_dev != nullptr);

    // Non-meta and null queries must return 0 / nullptr safely
    CHECK(ggml_backend_meta_dev_n_devs(nullptr) == 0);
    CHECK(ggml_backend_meta_dev_simple_dev(nullptr, 0) == nullptr);
    CHECK(ggml_backend_meta_dev_n_devs(cpu_dev) == 0);
    CHECK(ggml_backend_meta_dev_simple_dev(cpu_dev, 0) == nullptr);
    CHECK(ggml_backend_meta_buft_n_bufts(nullptr) == 0);
    CHECK(ggml_backend_meta_buft_simple_buft(nullptr, 0) == nullptr);
    CHECK(ggml_backend_meta_buft_n_bufts(ggml_backend_cpu_buffer_type()) == 0);
    CHECK(ggml_backend_meta_buft_simple_buft(ggml_backend_cpu_buffer_type(), 0) == nullptr);

    // Negative checks on non-meta device
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_dev_buffer_type(cpu_dev);
    CHECK(ggml_backend_meta_buffer_type_from_simple(nullptr, &cpu_buft, 1) == nullptr);
    CHECK(ggml_backend_meta_buffer_type_from_simple(cpu_dev, &cpu_buft, 1) == nullptr);

    // Build a 2-device Meta device over CPU devices for pure host verification
    test_split_ud ud{ 2 };
    ggml_backend_dev_t devs[2] = { cpu_dev, cpu_dev };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, test_get_split_state, &ud);
    CHECK(meta_dev != nullptr);

    CHECK(ggml_backend_meta_dev_n_devs(meta_dev) == 2);
    CHECK(ggml_backend_meta_dev_simple_dev(meta_dev, 0) == cpu_dev);
    CHECK(ggml_backend_meta_dev_simple_dev(meta_dev, 1) == cpu_dev);
    CHECK(ggml_backend_meta_dev_simple_dev(meta_dev, 2) == nullptr);
    // Regression check (B1): Meta device name must enumerate simple devices, never empty "Meta()"
    CHECK(strcmp(ggml_backend_dev_name(meta_dev), "Meta()") != 0);
    CHECK(strstr(ggml_backend_dev_name(meta_dev), ggml_backend_dev_name(cpu_dev)) != nullptr);

    // Validation failures
    ggml_backend_buffer_type_t one[1] = { cpu_buft };
    ggml_backend_buffer_type_t three[3] = { cpu_buft, cpu_buft, cpu_buft };
    ggml_backend_buffer_type_t with_null[2] = { cpu_buft, nullptr };
    CHECK(ggml_backend_meta_buffer_type_from_simple(meta_dev, nullptr, 2) == nullptr);
    CHECK(ggml_backend_meta_buffer_type_from_simple(meta_dev, one, 1) == nullptr);
    CHECK(ggml_backend_meta_buffer_type_from_simple(meta_dev, three, 3) == nullptr);
    CHECK(ggml_backend_meta_buffer_type_from_simple(meta_dev, with_null, 2) == nullptr);

    // Default buffer type interning parity
    ggml_backend_buffer_type_t pair[2] = { cpu_buft, cpu_buft };
    ggml_backend_buffer_type_t mb1 = ggml_backend_meta_buffer_type_from_simple(meta_dev, pair, 2);
    ggml_backend_buffer_type_t mb2 = ggml_backend_meta_buffer_type_from_simple(meta_dev, pair, 2);
    ggml_backend_buffer_type_t mb_def = ggml_backend_dev_buffer_type(meta_dev);
    CHECK(mb1 != nullptr);
    CHECK(mb1 == mb2);
    CHECK(mb1 == mb_def);
    // Regression check (B1): Meta buffer type name must enumerate simple buffer types, never empty "Meta()"
    CHECK(strcmp(ggml_backend_buft_name(mb1), "Meta()") != 0);
    CHECK(strstr(ggml_backend_buft_name(mb1), ggml_backend_buft_name(cpu_buft)) != nullptr);
    CHECK(ggml_backend_dev_supports_buft(meta_dev, mb1));
    CHECK(ggml_backend_meta_buft_n_bufts(mb1) == 2);
    CHECK(ggml_backend_meta_buft_simple_buft(mb1, 0) == cpu_buft);
    CHECK(ggml_backend_meta_buft_simple_buft(mb1, 1) == cpu_buft);
    CHECK(ggml_backend_meta_buft_simple_buft(mb1, 2) == nullptr);
    CHECK(!llama_buft_is_split_body(mb1));

    // Roundtrip split 2D and mirrored 1D tensors on CPU Meta buffer
    CHECK(verify_roundtrip(mb1, "cache_sj_kvarn_split_l0", 1024 * 4, 4, true, 1) == 0);
    CHECK(verify_roundtrip(mb1, "cache_sj_kvarn_mirr_l1",  1024 * 4, 4, false, 2) == 0);

    printf("PASS: test_cpu_meta_api\n");
    return 0;
}

static int test_cuda_2card_meta_resident() {
    using strip_fn        = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t);
    using page_fn         = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t, uint32_t);
    using resident_fn     = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t, size_t, uint32_t);
    using stage_dev_fn    = void (*)(ggml_backend_dev_t, uint32_t);
    using shared_bytes_fn = size_t (*)(ggml_backend_buffer_type_t, const ggml_context *);

    std::vector<ggml_backend_dev_t> cuda_devs;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        auto * reg = ggml_backend_dev_backend_reg(d);
        if (ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_qsa_strip_buffer_type") != nullptr) {
            cuda_devs.push_back(d);
        }
    }
    if (cuda_devs.size() < 2) {
        printf("SKIP: test_cuda_2card_meta_resident (found %zu CUDA devices; need >= 2)\n", cuda_devs.size());
        return 0;
    }

    ggml_backend_dev_t d0 = cuda_devs[0];
    ggml_backend_dev_t d1 = cuda_devs[1];
    auto * reg0 = ggml_backend_dev_backend_reg(d0);
    auto * reg1 = ggml_backend_dev_backend_reg(d1);

    auto * get_strip0 = reinterpret_cast<strip_fn>(ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_qsa_strip_buffer_type"));
    auto * get_strip1 = reinterpret_cast<strip_fn>(ggml_backend_reg_get_proc_address(reg1, "ggml_backend_cuda_qsa_strip_buffer_type"));
    auto * get_page0  = reinterpret_cast<page_fn>(ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_qsa_page_buffer_type"));
    auto * get_page1  = reinterpret_cast<page_fn>(ggml_backend_reg_get_proc_address(reg1, "ggml_backend_cuda_qsa_page_buffer_type"));
    auto * get_qsa0   = reinterpret_cast<resident_fn>(ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_qsa_resident_buffer_type"));
    auto * get_qsa1   = reinterpret_cast<resident_fn>(ggml_backend_reg_get_proc_address(reg1, "ggml_backend_cuda_qsa_resident_buffer_type"));
    auto * set_st_d0  = reinterpret_cast<stage_dev_fn>(ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_lsa_resident_set_stage_dev"));
    auto * set_st_d1  = reinterpret_cast<stage_dev_fn>(ggml_backend_reg_get_proc_address(reg1, "ggml_backend_cuda_lsa_resident_set_stage_dev"));
    auto * shared_b0  = reinterpret_cast<shared_bytes_fn>(ggml_backend_reg_get_proc_address(reg0, "ggml_backend_cuda_qsa_resident_shared_bytes"));
    auto * shared_b1  = reinterpret_cast<shared_bytes_fn>(ggml_backend_reg_get_proc_address(reg1, "ggml_backend_cuda_qsa_resident_shared_bytes"));
    CHECK(get_strip0 && get_strip1 && get_page0 && get_page1 && get_qsa0 && get_qsa1 && set_st_d0 && set_st_d1 && shared_b0 && shared_b1);

    test_split_ud ud{ 2 };
    ggml_backend_dev_t devs[2] = { d0, d1 };
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs, 2, test_get_split_state, &ud);
    CHECK(meta_dev != nullptr);
    CHECK(ggml_backend_meta_dev_n_devs(meta_dev) == 2);
    CHECK(ggml_backend_meta_dev_simple_dev(meta_dev, 0) == d0);
    CHECK(ggml_backend_meta_dev_simple_dev(meta_dev, 1) == d1);

    constexpr size_t rb_44 = 128 * 256 + 2 * (3 * 256 + 3 * 128); // 35,072 bytes per head
    constexpr uint32_t h_full = 4;
    constexpr uint32_t h_local = 2;
    constexpr int64_t n_groups = 6;

    // 1. Asymmetric per-card 16-cell LSA strip slots (3 groups on card 0, 5 groups on card 1) with head-split stride
    ggml_backend_buffer_type_t s0 = get_strip0(d0, rb_44 * h_local, 3);
    ggml_backend_buffer_type_t s1 = get_strip1(d1, rb_44 * h_local, 5);
    CHECK(s0 != nullptr && s1 != nullptr);

    // Mismatched device order MUST be rejected
    ggml_backend_buffer_type_t swapped[2] = { s1, s0 };
    CHECK(ggml_backend_meta_buffer_type_from_simple(meta_dev, swapped, 2) == nullptr);

    ggml_backend_buffer_type_t strip_pair[2] = { s0, s1 };
    ggml_backend_buffer_type_t meta_strip = ggml_backend_meta_buffer_type_from_simple(meta_dev, strip_pair, 2);
    CHECK(meta_strip != nullptr);
    CHECK(meta_strip == ggml_backend_meta_buffer_type_from_simple(meta_dev, strip_pair, 2)); // interned
    // Regression check (B1): custom Meta buft name must differ from default Meta buft name and include CUDA_LSA_Strip_
    CHECK(strcmp(ggml_backend_buft_name(meta_strip), ggml_backend_buft_name(ggml_backend_dev_buffer_type(meta_dev))) != 0);
    CHECK(strstr(ggml_backend_buft_name(meta_strip), "CUDA_LSA_Strip_") != nullptr);
    CHECK(ggml_backend_dev_supports_buft(meta_dev, meta_strip));
    CHECK(llama_buft_is_split_body(meta_strip));
    CHECK(llama_buft_is_lsa_strip(meta_strip));
    CHECK(!llama_buft_is_lsa_page(meta_strip));
    CHECK(!llama_buft_is_qsa_split(meta_strip));
    CHECK(verify_roundtrip(meta_strip, "cache_sj_kvarn_split_l0", (int64_t) (rb_44 * h_full), n_groups, true, 11) == 0);

    // Helper to build a fully valid GGML_OP_LSA_R2_MASS op (accepted on ordinary Ampere CUDA Meta storage,
    // rejected whenever any simple card wraps a resident/strip/clock buffer type).
    auto make_valid_r2_probe = [&](ggml_context * ctx, ggml_tensor * body) -> ggml_tensor * {
        body->op_params[7] = GGML_TYPE_F32;
        ggml_tensor * probe_k    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 256, 128, h_full);
        ggml_tensor * probe_q    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, h_full * 2, 1);
        ggml_tensor * probe_msk  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 1);
        ggml_tensor * probe_desc = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 64);
        ggml_tensor * probe_r2   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 1, 1);
        probe_r2->op = GGML_OP_LSA_R2_MASS;
        probe_r2->src[0] = probe_k;
        probe_r2->src[1] = probe_q;
        probe_r2->src[2] = probe_msk;
        probe_r2->src[3] = body;
        probe_r2->src[4] = probe_desc;
        probe_r2->op_params[0] = (int32_t) h_full;
        probe_r2->op_params[2] = (4 << 8) | 4;
        probe_r2->op_params[3] = GGML_TYPE_F32;
        probe_r2->op_params[4] = 256;
        return probe_r2;
    };

    // Positive control (L1): when both underlying CUDA devices support GGML_OP_LSA_R2_MASS on ordinary storage
    // (Ampere+ with sufficient shared memory and no disabling live-walk env vars), ordinary Meta(CUDA0,CUDA1) storage
    // must ALSO accept it, proving subsequent rejections on meta_strip / no_alloc / meta_mixed / meta_dev_other are non-vacuous.
    bool r2_supported_on_cards = false;
    {
        ggml_init_params params = { 10 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        CHECK(ctx != nullptr);
        ggml_tensor * body = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) (rb_44 * h_full), n_groups);
        ggml_set_name(body, "cache_sj_kvarn_split_plain_ctrl");
        ggml_backend_buffer_t plain_buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_dev_buffer_type(meta_dev));
        CHECK(plain_buf != nullptr);
        ggml_tensor * probe_r2 = make_valid_r2_probe(ctx, body);
        ggml_tensor * st0 = ggml_backend_meta_buffer_get_simple_tensor(body, 0, false);
        ggml_tensor * st1 = ggml_backend_meta_buffer_get_simple_tensor(body, 1, false);
        CHECK(st0 != nullptr && st1 != nullptr);
        st0->op_params[7] = GGML_TYPE_F32;
        st1->op_params[7] = GGML_TYPE_F32;
        probe_r2->src[3] = st0;
        const bool d0_ok = ggml_backend_dev_supports_op(d0, probe_r2);
        probe_r2->src[3] = st1;
        const bool d1_ok = ggml_backend_dev_supports_op(d1, probe_r2);
        probe_r2->src[3] = body;
        r2_supported_on_cards = d0_ok && d1_ok;
        if (r2_supported_on_cards) {
            CHECK(ggml_backend_dev_supports_op(meta_dev, probe_r2));
        } else {
            printf("NOTE: GGML_OP_LSA_R2_MASS unsupported on plain CUDA cards (d0=%d, d1=%d); skipping positive control\n",
                (int) d0_ok, (int) d1_ok);
        }
        ggml_backend_buffer_free(plain_buf);
        ggml_free(ctx);
    }

    // Verify per-card simple tensors and supports_op unwrapping on allocated Meta strip buffer
    {
        ggml_init_params params = { 12 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        CHECK(ctx != nullptr);
        ggml_tensor * body = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) (rb_44 * h_full), n_groups);
        ggml_set_name(body, "cache_sj_kvarn_split_l0");
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, meta_strip);
        CHECK(buf != nullptr);

        ggml_tensor * st0 = ggml_backend_meta_buffer_get_simple_tensor(body, 0, false);
        ggml_tensor * st1 = ggml_backend_meta_buffer_get_simple_tensor(body, 1, false);
        CHECK(st0 != nullptr && st1 != nullptr);
        CHECK(st0->ne[0] == (int64_t) (rb_44 * h_local) && st0->ne[1] == n_groups);
        CHECK(st1->ne[0] == (int64_t) (rb_44 * h_local) && st1->ne[1] == n_groups);
        CHECK(ggml_backend_buffer_get_type(st0->buffer) == s0);
        CHECK(ggml_backend_buffer_get_type(st1->buffer) == s1);

        // An op disallowed on resident bodies (GGML_OP_LSA_R2_MASS with body at src[3]) must be rejected by meta supports_op
        ggml_tensor * probe_r2 = make_valid_r2_probe(ctx, body);
        CHECK(!ggml_backend_dev_supports_op(meta_dev, probe_r2));

        // Regression check (H2): GGML_OP_LSA_PREFETCH must be rejected on Meta devices
        ggml_tensor * probe_pf = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        probe_pf->op = GGML_OP_LSA_PREFETCH;
        probe_pf->src[0] = probe_r2->src[2];
        probe_pf->src[1] = body;
        CHECK(!ggml_backend_dev_supports_op(meta_dev, probe_pf));

        ggml_backend_buffer_free(buf);

        // no_alloc placeholder Meta buffer (alloc_buffer(..., 0)) must also unwrap custom sbufts in supports_op
        ggml_backend_buffer_t no_alloc_buf = ggml_backend_buft_alloc_buffer(meta_strip, 0);
        CHECK(no_alloc_buf != nullptr);
        body->buffer = no_alloc_buf;
        CHECK(!ggml_backend_dev_supports_op(meta_dev, probe_r2));
        ggml_backend_buffer_free(no_alloc_buf);

        ggml_free(ctx);
    }

    // 2. Mixed asymmetric residency: card 0 full-VRAM (default CUDA0), card 1 resident strips
    ggml_backend_buffer_type_t mixed_pair[2] = { ggml_backend_dev_buffer_type(d0), s1 };
    ggml_backend_buffer_type_t meta_mixed = ggml_backend_meta_buffer_type_from_simple(meta_dev, mixed_pair, 2);
    CHECK(meta_mixed != nullptr);
    CHECK(ggml_backend_dev_supports_buft(meta_dev, meta_mixed));
    CHECK(llama_buft_is_split_body(meta_mixed));
    CHECK(llama_buft_is_lsa_strip(meta_mixed));
    CHECK(verify_roundtrip(meta_mixed, "cache_sj_kvarn_split_l2", (int64_t) (rb_44 * h_full), n_groups, true, 22) == 0);

    // Mixed asymmetric supports_op: R2_MASS rejected (card 1 is resident strip), SJKVARN_SEAL accepted
    {
        ggml_init_params params = { 12 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(params);
        CHECK(ctx != nullptr);
        ggml_tensor * body = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) (rb_44 * h_full), n_groups);
        ggml_set_name(body, "cache_sj_kvarn_split_l2");
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, meta_mixed);
        CHECK(buf != nullptr);

        ggml_tensor * probe_r2 = make_valid_r2_probe(ctx, body);
        CHECK(!ggml_backend_dev_supports_op(meta_dev, probe_r2));

        ggml_tensor * probe_seal = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, 64);
        probe_seal->op = GGML_OP_SJKVARN_SEAL;
        probe_seal->src[0] = probe_r2->src[0];
        probe_seal->src[1] = probe_r2->src[0];
        probe_seal->src[2] = body;
        probe_seal->op_params[0] = 256;
        probe_seal->op_params[1] = 128;
        probe_seal->op_params[2] = 4;
        probe_seal->op_params[3] = 4;
        probe_seal->op_params[7] = GGML_TYPE_F32;
        CHECK(ggml_backend_dev_supports_op(meta_dev, probe_seal));

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 3. Low-bit 128-cell LSA record pages with head-split stride (16-byte aligned head slice)
    constexpr size_t rb_low = 24064;
    ggml_backend_buffer_type_t p0 = get_page0(d0, rb_low * h_local, 4, h_local);
    ggml_backend_buffer_type_t p1 = get_page1(d1, rb_low * h_local, 4, h_local);
    CHECK(p0 != nullptr && p1 != nullptr);
    // Distinct head counts with the same stride must produce distinct buffer types AND distinct names
    ggml_backend_buffer_type_t p0_alt = get_page0(d0, rb_low * h_local, 4, h_local * 2);
    CHECK(p0_alt != nullptr && p0_alt != p0);
    CHECK(strcmp(ggml_backend_buft_name(p0), ggml_backend_buft_name(p0_alt)) != 0);
    // Per-device auto-stage setter must isolate devices, match exact shared_bytes (accounting for all stage env knobs),
    // and reflect exact live allocated bytes even if the global setter later changes.
    set_st_d0(d0, 2);
    set_st_d1(d1, 0);
    {
        const char * sa_env = getenv("GGML_CUDA_LSA_RESIDENT_STAGE_ALL");
        const bool stage_all_on = sa_env != nullptr && atoi(sa_env) > 0;
        const char * st_env = getenv("GGML_CUDA_LSA_RESIDENT_STAGE");
        const int64_t explicit_stage = st_env ? (int64_t) std::max(0, atoi(st_env)) : -1;
        const char * ahead_env = getenv("GGML_CUDA_LSA_STAGE_AHEAD");
        const bool ahead_on = ahead_env == nullptr || atoi(ahead_env) > 0;
        const char * pf_env = getenv("GGML_CUDA_LSA_PREFETCH");
        const bool prefetch_on = pf_env != nullptr && atoi(pf_env) > 0;
        const size_t copies = (!stage_all_on && ahead_on && !prefetch_on) ? 2u : 1u;

        ggml_init_params pp = { 4 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * pctx = ggml_init(pp);
        CHECK(pctx != nullptr);
        ggml_new_tensor_2d(pctx, GGML_TYPE_I8, (int64_t) (rb_low * h_local), n_groups);
        const size_t sb_d0 = shared_b0(p0, pctx);
        const size_t sb_d1 = shared_b1(p1, pctx);
        if (!stage_all_on) {
            const size_t exp_d0 = (explicit_stage >= 0 ? (size_t) explicit_stage : 2u) * rb_low * h_local * copies;
            const size_t exp_d1 = (explicit_stage >= 0 ? (size_t) explicit_stage : 0u) * rb_low * h_local * copies;
            CHECK(sb_d0 == exp_d0);
            CHECK(sb_d1 == exp_d1);
        } else {
            CHECK(sb_d0 >= (size_t) n_groups * rb_low * h_local);
            CHECK(sb_d1 == sb_d0);
        }
        ggml_free(pctx);

        // Live buffer snapshot must stay immune to subsequent setter changes
        ggml_context * lctx = ggml_init(pp);
        CHECK(lctx != nullptr);
        ggml_new_tensor_2d(lctx, GGML_TYPE_I8, (int64_t) (rb_low * h_local), n_groups);
        ggml_backend_buffer_t lbuf = ggml_backend_alloc_ctx_tensors_from_buft(lctx, p0);
        CHECK(lbuf != nullptr);
        set_st_d0(d0, 0);
        CHECK(shared_b0(p0, lctx) == sb_d0);
        ggml_backend_buffer_free(lbuf);
        ggml_free(lctx);
    }

    // Compatible distinct Meta device (same ordered simple_devs, distinct userdata) must support meta_strip and unwrap supports_op
    {
        test_split_ud ud_other{ 2 };
        ggml_backend_dev_t meta_dev_other = ggml_backend_meta_device(devs, 2, test_get_split_state, &ud_other);
        CHECK(meta_dev_other != nullptr && meta_dev_other != meta_dev);
        CHECK(ggml_backend_dev_supports_buft(meta_dev_other, meta_strip));

        // Positive control on meta_dev_other with ordinary Meta storage
        if (r2_supported_on_cards) {
            ggml_init_params pp = { 10 * ggml_tensor_overhead(), nullptr, true };
            ggml_context * pctx = ggml_init(pp);
            CHECK(pctx != nullptr);
            ggml_tensor * plain_body = ggml_new_tensor_2d(pctx, GGML_TYPE_I8, (int64_t) (rb_44 * h_full), n_groups);
            ggml_set_name(plain_body, "cache_sj_kvarn_split_other_ctrl");
            ggml_backend_buffer_t plain_buf = ggml_backend_alloc_ctx_tensors_from_buft(pctx, ggml_backend_dev_buffer_type(meta_dev_other));
            CHECK(plain_buf != nullptr);
            ggml_tensor * probe_plain = make_valid_r2_probe(pctx, plain_body);
            CHECK(ggml_backend_dev_supports_op(meta_dev_other, probe_plain));
            ggml_backend_buffer_free(plain_buf);
            ggml_free(pctx);
        }

        ggml_init_params pp = { 12 * ggml_tensor_overhead(), nullptr, true };
        ggml_context * ctx = ggml_init(pp);
        CHECK(ctx != nullptr);
        ggml_tensor * body = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, (int64_t) (rb_44 * h_full), n_groups);
        ggml_set_name(body, "cache_sj_kvarn_split_l0");
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, meta_strip);
        CHECK(buf != nullptr);

        ggml_tensor * probe_r2 = make_valid_r2_probe(ctx, body);
        CHECK(!ggml_backend_dev_supports_op(meta_dev_other, probe_r2));

        // Custom Meta buffer async transfer fallback must round-trip without asserting ordinary CUDA ownership
        ggml_backend_t meta_backend = ggml_backend_dev_init(meta_dev, nullptr);
        CHECK(meta_backend != nullptr);
        const size_t nbytes = ggml_nbytes(body);
        std::vector<uint8_t> src(nbytes, 0x3cu);
        std::vector<uint8_t> dst(nbytes, 0x00u);
        ggml_backend_tensor_set_async(meta_backend, body, src.data(), 0, nbytes);
        ggml_backend_tensor_get_async(meta_backend, body, dst.data(), 0, nbytes);
        ggml_backend_synchronize(meta_backend);
        CHECK(memcmp(src.data(), dst.data(), nbytes) == 0);
        ggml_backend_free(meta_backend);

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_buffer_type_t page_pair[2] = { p0, p1 };
    ggml_backend_buffer_type_t meta_page = ggml_backend_meta_buffer_type_from_simple(meta_dev, page_pair, 2);
    CHECK(meta_page != nullptr);
    CHECK(llama_buft_is_split_body(meta_page));
    CHECK(llama_buft_is_lsa_page(meta_page));
    CHECK(!llama_buft_is_lsa_strip(meta_page));
    CHECK(verify_roundtrip(meta_page, "cache_sj_kvarn_split_l3", (int64_t) (rb_low * h_full), n_groups, true, 33) == 0);
    set_st_d0(d0, 0);
    set_st_d1(d1, 0);

    // 4. QSA CLOCK 4-cell pages wrapped in Meta buft (both head-split 2D and mirrored 1D)
    ggml_backend_buffer_type_t q0 = get_qsa0(d0, rb_44 * h_local, 4);
    ggml_backend_buffer_type_t q1 = get_qsa1(d1, rb_44 * h_local, 4);
    CHECK(q0 != nullptr && q1 != nullptr);
    ggml_backend_buffer_type_t qsa_pair[2] = { q0, q1 };
    ggml_backend_buffer_type_t meta_qsa = ggml_backend_meta_buffer_type_from_simple(meta_dev, qsa_pair, 2);
    CHECK(meta_qsa != nullptr);
    CHECK(llama_buft_is_split_body(meta_qsa));
    CHECK(llama_buft_is_qsa_split(meta_qsa));
    CHECK(verify_roundtrip(meta_qsa, "cache_sj_kvarn_split_l4", (int64_t) (rb_44 * h_full), n_groups, true, 44) == 0);

    ggml_backend_buffer_type_t qm0 = get_qsa0(d0, rb_44 * h_full, 4);
    ggml_backend_buffer_type_t qm1 = get_qsa1(d1, rb_44 * h_full, 4);
    CHECK(qm0 != nullptr && qm1 != nullptr);
    ggml_backend_buffer_type_t qsa_mirr_pair[2] = { qm0, qm1 };
    ggml_backend_buffer_type_t meta_qsa_mirr = ggml_backend_meta_buffer_type_from_simple(meta_dev, qsa_mirr_pair, 2);
    CHECK(meta_qsa_mirr != nullptr);
    CHECK(verify_roundtrip(meta_qsa_mirr, "cache_sj_kvarn_mirr_l5", (int64_t) (rb_44 * h_full), n_groups, false, 55) == 0);

    printf("PASS: test_cuda_2card_meta_resident\n");
    return 0;
}

int main() {
    ggml_backend_load_all();
    if (test_cpu_meta_api() != 0) {
        return 1;
    }
    if (test_cuda_2card_meta_resident() != 0) {
        return 1;
    }
    printf("ALL PASS: test-meta-resident-buft\n");
    return 0;
}
