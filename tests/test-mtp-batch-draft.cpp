// Unit & parity test for batched multi-slot chained MTP drafting (LLAMA_MTP_BATCH_DRAFT=1).
//
// Verifies that slicing a batched [n_vocab, S] logits matrix per slot and packing outputs step-major
// across n_chain steps (the exact graph topology used in qwen35.cpp for S >= 2 active slots):
//   1. Produces bit-exact parity with S independent serial 1-slot graphs for both argmax (chain_k=0)
//      and sampled (chain_k > 0, top_k -> top_p -> min_p -> temp) modes, with and without a draft vocab id_map.
//   2. Has zero cross-slot contamination: perturbing peer slots' logits to extreme values leaves slot 0's
//      drawn token ids, probabilities, and re-derived q distributions unchanged.
// Runs on CPU always, and on CUDA when available. No model file is required.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "llama.h"

#include "../src/llama-mtp-chain-sample.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

struct batch_eval_out {
    bool                 supported = true;
    std::vector<float>   rows; // [n_chain * S * W]
    std::vector<int32_t> ids;  // [n_chain * S]
};

static batch_eval_out run_chain_graph(
        ggml_backend_t               backend,
        bool                         require_support,
        int32_t                      n_vocab,
        int32_t                      n_chain,
        int32_t                      S,
        int32_t                      chain_k,
        bool                         use_map,
        const std::vector<float>   & all_logits, // [n_chain][S][n_vocab]
        const std::vector<int32_t> & id_map_data,
        const float                * samp_data,
        const std::vector<float>   & u_data) {
    const int32_t W = chain_k > 0 ? LLAMA_MTP_CHAIN_ROW(chain_k) : 2;
    const size_t max_tensors = (size_t) (256 + n_chain * S * 96);
    ggml_init_params pg = { ggml_tensor_overhead() * max_tensors + ggml_graph_overhead_custom(8192, false), nullptr, true };
    ggml_context * ctx = ggml_init(pg);
    GGML_ASSERT(ctx != nullptr);

    ggml_tensor * logits_in = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_vocab, S, n_chain);
    ggml_set_input(logits_in);

    ggml_tensor * id_map = nullptr;
    if (use_map) {
        id_map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_vocab);
        ggml_set_input(id_map);
    }

    ggml_tensor * chain_samp = nullptr;
    ggml_tensor * chain_u    = nullptr;
    if (chain_k > 0) {
        chain_samp = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, LLAMA_MTP_CHAIN_SAMP_N);
        chain_u    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_chain * S);
        ggml_set_input(chain_samp);
        ggml_set_input(chain_u);
    }

    ggml_tensor * logits_all = nullptr;
    ggml_tensor * ids_all    = nullptr;

    for (int32_t j = 0; j < n_chain; ++j) {
        ggml_tensor * logits_j = ggml_view_2d(ctx, logits_in, n_vocab, S,
                logits_in->nb[1], (size_t) j * logits_in->nb[2]);

        ggml_tensor * id_j  = nullptr;
        ggml_tensor * out_j = nullptr;
        for (int32_t s = 0; s < S; ++s) {
            ggml_tensor * logits_js = ggml_view_2d(ctx, logits_j, n_vocab, 1,
                    logits_j->nb[1], (size_t) s * logits_j->nb[1]);
            ggml_tensor * id_js  = nullptr;
            ggml_tensor * out_js = nullptr;
            if (chain_k > 0) {
                ggml_tensor * u_js = ggml_view_1d(ctx, chain_u, 1, (size_t) (j * S + s) * chain_u->nb[0]);
                out_js = llama_mtp_chain_sample_graph(ctx, logits_js, chain_k, chain_samp, u_js, id_map, &id_js);
            } else {
                ggml_tensor * pos_js   = ggml_argmax(ctx, logits_js);
                ggml_tensor * probs_js = ggml_soft_max(ctx, logits_js);
                ggml_tensor * p_js     = ggml_get_rows(ctx, ggml_reshape_2d(ctx, probs_js, 1, n_vocab), pos_js);
                p_js = ggml_reshape_2d(ctx, p_js, 1, 1);
                id_js = id_map == nullptr ? pos_js
                    : ggml_reshape_1d(ctx, ggml_get_rows(ctx, ggml_reshape_2d(ctx, id_map, 1, id_map->ne[0]), pos_js), 1);
                ggml_tensor * id_f = ggml_cast(ctx, ggml_reshape_2d(ctx, id_js, 1, 1), GGML_TYPE_F32);
                out_js = ggml_concat(ctx, id_f, p_js, 0);
            }
            id_j  = id_j  == nullptr ? id_js  : ggml_concat(ctx, id_j,  id_js,  0);
            out_j = out_j == nullptr ? out_js : ggml_concat(ctx, out_j, out_js, 1);
        }
        logits_all = logits_all == nullptr ? out_j : ggml_concat(ctx, logits_all, out_j, 1);
        ids_all    = ids_all    == nullptr ? id_j  : ggml_concat(ctx, ids_all,    id_j,  0);
    }

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 8192, false);
    ggml_set_output(logits_all);
    ggml_set_output(ids_all);
    ggml_build_forward_expand(gf, logits_all);
    ggml_build_forward_expand(gf, ids_all);

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            GGML_ASSERT(!require_support && "CPU backend must support all batched MTP chain ops");
            ggml_free(ctx);
            batch_eval_out unsupported;
            unsupported.supported = false;
            return unsupported;
        }
    }

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(galloc, gf));

    ggml_backend_tensor_set(logits_in, all_logits.data(), 0, all_logits.size() * sizeof(float));
    if (use_map) {
        ggml_backend_tensor_set(id_map, id_map_data.data(), 0, id_map_data.size() * sizeof(int32_t));
    }
    if (chain_k > 0) {
        ggml_backend_tensor_set(chain_samp, samp_data, 0, LLAMA_MTP_CHAIN_SAMP_N * sizeof(float));
        ggml_backend_tensor_set(chain_u, u_data.data(), 0, u_data.size() * sizeof(float));
    }

    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

    batch_eval_out res;
    res.rows.resize((size_t) n_chain * S * W);
    res.ids.resize((size_t) n_chain * S);
    ggml_backend_tensor_get(logits_all, res.rows.data(), 0, res.rows.size() * sizeof(float));
    ggml_backend_tensor_get(ids_all,    res.ids.data(),  0, res.ids.size()  * sizeof(int32_t));

    ggml_gallocr_free(galloc);
    ggml_free(ctx);
    return res;
}

static bool test_backend(ggml_backend_t backend, const char * name, bool require_support) {
    constexpr int32_t n_vocab = 256;
    constexpr int32_t n_chain = 5;
    std::mt19937 rng(20261213u);
    std::normal_distribution<float> norm(0.0f, 3.0f);
    std::uniform_real_distribution<float> unif(0.0f, 1.0f);

    std::vector<int32_t> id_map(n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        id_map[i] = 1000 + i * 7;
    }

    int n_cases_ran = 0;

    for (int32_t S : { 2, 4 }) {
        for (int32_t chain_k : { 0, 20 }) {
            for (bool use_map : { false, true }) {
                const int32_t W = chain_k > 0 ? LLAMA_MTP_CHAIN_ROW(chain_k) : 2;
                float samp[LLAMA_MTP_CHAIN_SAMP_N] = {};
                if (chain_k > 0) {
                    llama_mtp_chain_samp_pack(1.0f, 0.95f, 0.0f, samp);
                }

                std::vector<float> batched_logits((size_t) n_chain * S * n_vocab);
                std::vector<float> batched_u((size_t) n_chain * S);
                for (auto & x : batched_logits) { x = norm(rng); }
                for (auto & x : batched_u)      { x = unif(rng); }

                const auto batched = run_chain_graph(
                        backend, require_support, n_vocab, n_chain, S, chain_k, use_map,
                        batched_logits, id_map, samp, batched_u);
                if (!batched.supported) {
                    std::printf("SKIP [%s]: unsupported op for S=%d k=%d map=%d\n", name, S, chain_k, (int) use_map);
                    continue;
                }

                // Compare each slot s against an independent serial S=1 run
                for (int32_t s = 0; s < S; ++s) {
                    std::vector<float> serial_logits((size_t) n_chain * n_vocab);
                    std::vector<float> serial_u((size_t) n_chain);
                    for (int32_t j = 0; j < n_chain; ++j) {
                        std::memcpy(
                                serial_logits.data() + (size_t) j * n_vocab,
                                batched_logits.data() + ((size_t) j * S + s) * n_vocab,
                                (size_t) n_vocab * sizeof(float));
                        serial_u[j] = batched_u[(size_t) j * S + s];
                    }

                    const auto serial = run_chain_graph(
                            backend, require_support, n_vocab, n_chain, 1, chain_k, use_map,
                            serial_logits, id_map, samp, serial_u);
                    if (!serial.supported) {
                        continue;
                    }

                    for (int32_t j = 0; j < n_chain; ++j) {
                        const size_t b_idx = (size_t) j * S + s;
                        if (batched.ids[b_idx] != serial.ids[j]) {
                            std::fprintf(stderr, "FAIL [%s] S=%d k=%d map=%d slot=%d step=%d: id %d != %d\n",
                                    name, S, chain_k, (int) use_map, s, j, batched.ids[b_idx], serial.ids[j]);
                            return false;
                        }
                        const float * b_row = batched.rows.data() + b_idx * W;
                        const float * s_row = serial.rows.data()  + (size_t) j * W;
                        for (int32_t c = 0; c < W; ++c) {
                            if (!std::isfinite(b_row[c]) || !std::isfinite(s_row[c]) ||
                                    std::memcmp(&b_row[c], &s_row[c], sizeof(float)) != 0) {
                                std::fprintf(stderr, "FAIL [%s] S=%d k=%d map=%d slot=%d step=%d col=%d: %.7g != %.7g\n",
                                        name, S, chain_k, (int) use_map, s, j, c, b_row[c], s_row[c]);
                                return false;
                            }
                        }
                        if (chain_k > 0) {
                            std::vector<llama_token_data> qb, qs;
                            const int32_t pb = llama_mtp_chain_rederive(b_row, chain_k, 1.0f, 0.95f, 0.0f, batched_u[b_idx], 100000, qb);
                            const int32_t ps = llama_mtp_chain_rederive(s_row, chain_k, 1.0f, 0.95f, 0.0f, serial_u[j],      100000, qs);
                            if (pb < 0 || pb != ps || qb.size() != qs.size()) {
                                std::fprintf(stderr, "FAIL [%s] rederive mismatch S=%d k=%d slot=%d step=%d\n",
                                        name, S, chain_k, s, j);
                                return false;
                            }
                            for (size_t q_i = 0; q_i < qb.size(); ++q_i) {
                                if (qb[q_i].id != qs[q_i].id || !std::isfinite(qb[q_i].p) ||
                                        std::fabs(qb[q_i].p - qs[q_i].p) > 1e-7f) {
                                    std::fprintf(stderr, "FAIL [%s] q mismatch S=%d k=%d slot=%d step=%d idx=%zu\n",
                                            name, S, chain_k, s, j, q_i);
                                    return false;
                                }
                            }
                        }
                    }
                }

                // Cross-slot isolation check: overwrite peer slots' logits with extreme values and re-check slot 0
                std::vector<float> perturbed = batched_logits;
                for (int32_t j = 0; j < n_chain; ++j) {
                    for (int32_t s = 1; s < S; ++s) {
                        float * dst = perturbed.data() + ((size_t) j * S + s) * n_vocab;
                        for (int32_t v = 0; v < n_vocab; ++v) {
                            dst[v] = (v == (j + s) % n_vocab) ? 50.0f : -50.0f;
                        }
                    }
                }
                const auto iso = run_chain_graph(
                        backend, require_support, n_vocab, n_chain, S, chain_k, use_map,
                        perturbed, id_map, samp, batched_u);
                if (!iso.supported) {
                    continue;
                }
                for (int32_t j = 0; j < n_chain; ++j) {
                    const size_t idx0 = (size_t) j * S;
                    if (iso.ids[idx0] != batched.ids[idx0] ||
                            std::memcmp(iso.rows.data() + idx0 * W, batched.rows.data() + idx0 * W, (size_t) W * sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL [%s] cross-slot contamination S=%d k=%d map=%d step=%d\n",
                                name, S, chain_k, (int) use_map, j);
                        return false;
                    }
                }
                ++n_cases_ran;
            }
        }
    }

    if (n_cases_ran == 0) {
        GGML_ASSERT(!require_support && "mandatory backend ran 0 cases");
        std::printf("SKIP [%s]: 0 cases supported on this GPU backend\n", name);
        return true;
    }
    std::printf("PASS [%s]: %d batched multi-slot MTP chain parity & isolation cases (S=2,4; argmax & sampled; map on/off)\n",
            name, n_cases_ran);
    return true;
}

int main() {
    ggml_backend_load_all();

    bool ok = true;
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(cpu != nullptr);
    ok = ok && test_backend(cpu, "CPU", /*require_support=*/ true);
    ggml_backend_free(cpu);

    ggml_backend_t gpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
    if (gpu != nullptr) {
        ok = ok && test_backend(gpu, ggml_backend_name(gpu), /*require_support=*/ false);
        ggml_backend_free(gpu);
    }

    return ok ? 0 : 1;
}
