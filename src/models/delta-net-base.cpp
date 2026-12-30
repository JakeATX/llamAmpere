#include "models.h"

#include "ggml-tree1seq.h"
#include "llama-impl.h"
#include "llama-memory-recurrent.h"

#include <atomic>

// utility to get one slice from the third dimension
// input dim:  [x, y, c, b]
// output dim: [x, y, 1, b]
static ggml_tensor * get_slice_2d(ggml_context * ctx0, ggml_tensor * t, int64_t c) {
    return ggml_view_4d(ctx0, t, t->ne[0], t->ne[1], 1, t->ne[3],
        t->nb[1], t->nb[2], t->nb[3], t->nb[2] * c);
}

llm_build_delta_net_base::llm_build_delta_net_base(const llm_graph_params & params) : llm_graph_context(params) {}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_chunking(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];
    const bool kda = (g->ne[0] == S_k && g->ne[1] == H_k);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = ggml_scale(ctx0, q, scale);

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]
    g = ggml_permute(ctx0, g, 0, 2, 1, 3); // [g_0, n_tokens, H_v, n_seqs]
    b = ggml_permute(ctx0, b, 0, 2, 1, 3); // [  1, n_tokens, H_v, n_seqs]

    const int CS = kda ? 16 : 64; // chunk size

    const int pad = (CS - n_tokens % CS) % CS;
    const int n_chunks = (n_tokens + pad) / CS;

    q = ggml_pad(ctx0, q, 0, pad, 0, 0);
    k = ggml_pad(ctx0, k, 0, pad, 0, 0);
    v = ggml_pad(ctx0, v, 0, pad, 0, 0);
    g = ggml_pad(ctx0, g, 0, pad, 0, 0);
    b = ggml_pad(ctx0, b, 0, pad, 0, 0);

    ggml_tensor * v_b = ggml_mul(ctx0, v, b);
    ggml_tensor * k_b = ggml_mul(ctx0, k, b);

    cb(v_b, "v_b", il);
    cb(k_b, "k_b", il);

    q   = ggml_reshape_4d(ctx0, q,   S_k, CS, n_chunks, H_k * n_seqs);
    k   = ggml_reshape_4d(ctx0, k,   S_k, CS, n_chunks, H_k * n_seqs);
    k_b = ggml_reshape_4d(ctx0, k_b, S_k, CS, n_chunks, H_v * n_seqs);
    v   = ggml_reshape_4d(ctx0, v,   S_v, CS, n_chunks, H_v * n_seqs);
    v_b = ggml_reshape_4d(ctx0, v_b, S_v, CS, n_chunks, H_v * n_seqs);

    g = ggml_reshape_4d(ctx0, g, g->ne[0], CS, n_chunks, H_v * n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        CS, n_chunks, H_v * n_seqs);

    // [CS, g_0, n_chunks, H_v * n_seqs]
    // TODO: extend ggml_cumsum with axis parameter to avoid transpose
    ggml_tensor * g_cs = ggml_cumsum(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, g)));
    cb(g_cs, "g_cs", il);

    ggml_tensor * kb = nullptr;
    ggml_tensor * kq = nullptr;
    if (kda) {
        const int64_t CHB = n_chunks * H_k * n_seqs;

        ggml_tensor * g_cs_i = ggml_reshape_4d(ctx0, g_cs, CS, 1, S_k, CHB);  // [chunk_size, 1, S_k, CHB]
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB]

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, S_k, CHB);  // [1, chunk_size, S_k, CHB] -> [chunk_size, chunk_size, S_k, CHB]

        // decay_mask [chunk_size,chunk_size,S_k,CHB]
        ggml_tensor * decay_mask;
        decay_mask = ggml_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG);
        decay_mask = ggml_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // decay_mask [S_k,BT_j,BT_i,CHB] *Note* second and third chunk_sizes are switched
        decay_mask = ggml_cont_4d(ctx0, ggml_permute(ctx0, decay_mask, 2, 1, 0, 3), S_k, CS, CS, CHB);

        ggml_tensor * k_b_i = ggml_reshape_4d(ctx0, k_b, S_k, CS,  1, CHB);
        ggml_tensor * k_j   = ggml_reshape_4d(ctx0, k,   S_k,  1, CS, CHB);
        ggml_tensor * q_i   = ggml_reshape_4d(ctx0, q,   S_k, CS,  1, CHB);

        ggml_tensor * decay_k_b_i = ggml_mul(ctx0, decay_mask, k_b_i);
        ggml_tensor * decay_q_i   = ggml_mul(ctx0, decay_mask, q_i);

        // decay_k_b_i [S,BT,BT,CHB] @ k_j [S,1,BT,CHB] = Akk [BT,1,BT,CHB]
        kb = ggml_mul_mat(ctx0, decay_k_b_i, k_j);
        kq = ggml_mul_mat(ctx0, decay_q_i,   k_j);

        kb = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kb, CS, CS, n_chunks, H_v * n_seqs)));
        kq = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, kq, CS, CS, n_chunks, H_v * n_seqs)));
    } else {
        ggml_tensor * g_cs_i = g_cs;
        ggml_tensor * g_cs_j = ggml_reshape_4d(ctx0, g_cs, 1, CS, n_chunks, H_v * n_seqs);

        g_cs_j = ggml_repeat_4d(ctx0, g_cs_j, CS, CS, n_chunks, H_v * n_seqs);

        // [CS, CS, n_chunks, H_v * n_seqs]
        ggml_tensor * decay_mask;
        decay_mask = ggml_sub(ctx0, g_cs_j, g_cs_i);
        decay_mask = ggml_tri(ctx0, decay_mask, GGML_TRI_TYPE_LOWER_DIAG);
        decay_mask = ggml_exp(ctx0, decay_mask);
        cb(decay_mask, "decay_mask", il);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kb = ggml_mul_mat(ctx0, k,  k_b);
        kb = ggml_mul    (ctx0, kb, decay_mask);

        // [CS, CS, n_chunks, H_k * n_seqs]
        kq = ggml_mul_mat(ctx0, k, q);
        kq = ggml_mul(ctx0, kq, decay_mask);
    }

    kq = ggml_tri(ctx0, kq, GGML_TRI_TYPE_LOWER_DIAG);
    cb(kq, "kq", il);

    // [CS, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * attn;
    attn = ggml_tri(ctx0, kb, GGML_TRI_TYPE_LOWER);
    cb(attn, "attn", il);

    ggml_tensor * identity;
    identity = ggml_view_1d(ctx0, attn, CS, 0);
    identity = ggml_fill   (ctx0, identity, 1.0f);
    identity = ggml_diag   (ctx0, identity);

    ggml_tensor * lhs = ggml_add(ctx0, attn, identity);
    cb(lhs, "dnet_add_ch_lhs", il);

    attn = ggml_neg(ctx0, attn);
    cb(attn, "attn_pre_solve", il);

    ggml_tensor * lin_solve = ggml_solve_tri(ctx0, lhs, attn, true, true, false);
    attn = ggml_add(ctx0, lin_solve, identity);
    cb(attn, "dnet_add_ch_attn_solved", il); // [CS, CS, n_chunks, H_k * n_seqs]

    // [S_v, CS, n_chunks, H_v * n_seqs]
    v = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, v_b)), attn);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_exp = ggml_exp(ctx0, g_cs);

    k_b = ggml_cont(ctx0, ggml_transpose(ctx0, k_b));

    // [CS, S_k, n_chunks, H_k * n_seqs]
    ggml_tensor * kbg = ggml_mul(ctx0, k_b, g_exp);
    cb(kbg, "k_beta_g_exp", il);

    // [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * k_cd = ggml_mul_mat(ctx0, kbg, attn);
    cb(k_cd, "k_cumdecay", il);

    // [1, CS, n_chunks, H_k * n_seqs] KDA: [S_k, CS, n_chunks, H_k * n_seqs]
    ggml_tensor * g_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, g_exp));
    ggml_tensor * q_g_exp = ggml_mul(ctx0, q, g_exp_t);

    // vectorized calculation of key_gdiff
    // improved from the chunked version:
    //   g_last = torch.clamp(g_cum[:, :, -1], max=50.0).exp().unsqueeze(-1).unsqueeze(-1)
    //   g_diff = torch.clamp(g_cum[:, :, -1:] - g_cum, max=50.0).exp()
    //   key_gdiff = key * g_diff.unsqueeze(-1)
    //   kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
    //   last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew

    // get last element in g_cumsum along CS dimension (ne0)
    // example: [[x, y, z, ..., last], ...] -> [[last], ...]
    // [1, 1, n_chunks, H_v * n_seqs] KDA: [1, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last = ggml_view_4d(ctx0, g_cs, 1, g_cs->ne[1], g_cs->ne[2], g_cs->ne[3],
            g_cs->nb[1],
            g_cs->nb[2],
            g_cs->nb[3],
            ggml_row_size(g_cs->type, g_cs->ne[0] - 1));
    cb(g_last, "g_last", il);

    // [1, 1, n_chunks, H_v * n_seqs] KDA: [S_k, 1, n_chunks, H_v * n_seqs]
    ggml_tensor * g_last_exp_t = ggml_transpose(ctx0, ggml_exp(ctx0, g_last));
    cb(g_last_exp_t, "g_last_exp_t", il);

    // [CS, 1, n_chunks, H_v * n_seqs] KDA: [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * g_diff = ggml_neg(ctx0, ggml_sub(ctx0, g_cs, g_last));
    cb(g_diff, "g_diff", il);

    ggml_tensor * g_diff_exp_t = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_exp(ctx0, g_diff)));

    // [S_k, CS, n_chunks, H_v * n_seqs]
    ggml_tensor * kg = ggml_mul(ctx0, k, g_diff_exp_t);
    cb(kg, "key_gdiff", il);

    // [CS, S_k, n_chunks, H_v * n_seqs]
    ggml_tensor * kg_t = ggml_cont(ctx0, ggml_transpose(ctx0, kg));
    cb(kg_t, "key_gdiff_t", il);

    s = ggml_reshape_4d(ctx0, s, S_v, S_v, 1, H_v * n_seqs);
    cb(s, "dnet_add_ch_state", il);

    // [CS, S_v, n_chunks, H_v * n_seqs]
    ggml_tensor * v_t = ggml_cont(ctx0, ggml_transpose(ctx0, v));

    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        ggml_tensor * ch_k_cd    = get_slice_2d(ctx0, k_cd,    chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_v_t     = get_slice_2d(ctx0, v_t,     chunk); // [ CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * ch_kq      = get_slice_2d(ctx0, kq,      chunk); // [ CS,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_q_g_exp = get_slice_2d(ctx0, q_g_exp, chunk); // [S_k,  CS, 1, H_k * n_seqs]
        ggml_tensor * ch_kg_t    = get_slice_2d(ctx0, kg_t,    chunk); // [ CS, S_k, 1, H_v * n_seqs]

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_p = ggml_mul_mat(ctx0, ch_k_cd, s);
        cb(v_t_p, "v_prime", il);

        // [CS, S_v, 1, H_v * n_seqs]
        ggml_tensor * v_t_new = ggml_sub(ctx0, ch_v_t, v_t_p);
        cb(v_t_new, "v_t_new", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * v_attn = ggml_mul_mat(ctx0, v_t_new, ch_kq);
        cb(v_attn, "v_attn", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * attn_inter = ggml_mul_mat(ctx0, s, ch_q_g_exp);
        cb(attn_inter, "attn_inter", il);

        // [S_v, CS, 1, H_v * n_seqs]
        ggml_tensor * o_ch = ggml_add(ctx0, attn_inter, v_attn);
        cb(o_ch, "dnet_add_ch_attn_out", il);

        v = ggml_set_inplace(ctx0, v, o_ch, v->nb[1], v->nb[2], v->nb[3], chunk * v->nb[2]);

        // kgdmulvnew = (key_gdiff).transpose(-1, -2) @ v_new
        // TODO: head broadcast might not work here - probably will need a transpose
        ggml_tensor * kgv = ggml_mul_mat(ctx0, ch_kg_t, v_t_new); // [S_k, S_v, 1, H_k * n_seqs]

        // last_recurrent_state = last_recurrent_state * g_last + kgdmulvnew
        ggml_tensor * ch_g_last_exp_t = get_slice_2d(ctx0, g_last_exp_t, chunk);

        s = ggml_mul(ctx0, s, ch_g_last_exp_t);
        s = ggml_add(ctx0, s, kgv);
        cb(s, "dnet_add_ch_state", il);
    }

    // truncate padded tokens
    ggml_tensor * o = ggml_view_4d(ctx0, v,
            S_v, n_tokens, H_v, n_seqs,
            ggml_row_size(v->type, S_v),
            ggml_row_size(v->type, S_v * CS * n_chunks),
            ggml_row_size(v->type, S_v * CS * n_chunks * H_v), 0);
    o = ggml_permute  (ctx0, o, 0, 2, 1, 3); // [S_v, H_v, n_tokens, n_seqs]
    s = ggml_reshape_4d(ctx0, s, S_v, S_v, H_v, n_seqs);
    cb(s, "output_state", il);

    return {o, s};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_autoregressive(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b, // beta
        ggml_tensor * s, // state
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(n_tokens == 1);

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    const float scale = 1.0f / sqrtf(S_k);

    q = ggml_scale(ctx0, q, scale);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    k = ggml_permute(ctx0, k, 0, 2, 1, 3); // [S_k, n_tokens, H_k, n_seqs]
    v = ggml_permute(ctx0, v, 0, 2, 1, 3); // [S_v, n_tokens, H_v, n_seqs]

    cb(q, "q_in", il);
    cb(k, "k_in", il);
    cb(v, "v_in", il);
    cb(b, "b_in", il);
    cb(g, "g_in", il);

    // GDA: [1,  1,  H_v, n_seqs]
    // KDA: [1, S_k, H_v, n_seqs]
    g = ggml_reshape_4d(ctx0, g, 1, g->ne[0], H_v, n_seqs);
    b = ggml_reshape_4d(ctx0, b, 1,        1, H_v, n_seqs);

    // [S_v, S_v, H_v, n_seqs]
    g = ggml_exp(ctx0, g);
    s = ggml_mul(ctx0, s, g);

    // [1, S_v, H_v, n_seqs]
    ggml_tensor * sk;
    sk = ggml_mul     (ctx0, s, k);
    sk = ggml_sum_rows(ctx0, sk);

    // [S_v, 1, H_v, n_seqs]
    ggml_tensor * d;
    d = ggml_sub(ctx0, v, ggml_transpose(ctx0, sk));
    d = ggml_mul(ctx0, d, b);

    // [1, S_v, H_v, n_seqs]
    ggml_tensor * d_t;
    d_t = ggml_transpose(ctx0, d);

    // [S_v, S_v, H_v, n_seqs]
    ggml_tensor * kd;
    k  = ggml_repeat(ctx0, k, s);
    kd = ggml_mul   (ctx0, k, d_t);

    s = ggml_add(ctx0, s, kd);

    cb(s, "dnet_add_ar_state", il);

    ggml_tensor * s_q = ggml_mul     (ctx0, s, q);
    ggml_tensor * o   = ggml_sum_rows(ctx0, s_q);

    o = ggml_permute  (ctx0, o, 2, 0, 1, 3); // [S_v, H_v, n_tokens, n_seqs]

    return {o, s};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net_fused(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t S_k      = q->ne[0];
    const int64_t H_k      = q->ne[1];
    const int64_t n_tokens = q->ne[2];
    const int64_t n_seqs   = q->ne[3];

    const int64_t S_v = v->ne[0];
    const int64_t H_v = v->ne[1];

    GGML_ASSERT(S_k == S_v);
    GGML_ASSERT(H_v % H_k == 0);

    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] == H_k && q->ne[2] == n_tokens && q->ne[3] == n_seqs);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == H_k && k->ne[2] == n_tokens && k->ne[3] == n_seqs);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H_v && v->ne[2] == n_tokens && v->ne[3] == n_seqs);

    GGML_ASSERT(g->ne[0] == 1   || g->ne[0] == S_v);
    GGML_ASSERT(                   g->ne[1] == H_v && g->ne[2] == n_tokens && g->ne[3] == n_seqs);
    GGML_ASSERT(b->ne[0] == 1   && b->ne[1] == H_v && b->ne[2] == n_tokens && b->ne[3] == n_seqs);
    GGML_ASSERT(s->ne[0] == S_v && s->ne[1] == S_v && s->ne[2] == H_v      && s->ne[3] == n_seqs);

    // K=1: output carries the final state only. state s is 4D [S_v, S_v, H_v, n_seqs].
    ggml_tensor * result = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, /*K=*/1, /*emit_mode=*/0);
    if (n_tokens == 1) {
        res->add_fused_node({LLM_FUSED_OP_GDN_AR, result, il});
    } else {
        res->add_fused_node({LLM_FUSED_OP_GDN_CH, result, il});
    }

    ggml_tensor * output = ggml_view_4d(ctx0, result,
            S_v, H_v, n_tokens, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens), 0);

    ggml_tensor * new_state = ggml_view_4d(ctx0, result,
            S_v, S_v, H_v, n_seqs,
            ggml_row_size(result->type, S_v),
            ggml_row_size(result->type, S_v * S_v),
            ggml_row_size(result->type, S_v * S_v * H_v),
            ggml_row_size(result->type, S_v * H_v * n_tokens * n_seqs));

    return {output, new_state};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_delta_net_base::build_delta_net(
        ggml_tensor * q,
        ggml_tensor * k,
        ggml_tensor * v,
        ggml_tensor * g,
        ggml_tensor * b,
        ggml_tensor * s,
        int           il) {
    const int64_t n_seq_tokens = q->ne[2];

    if (n_seq_tokens == 1) {
        if (cparams.fused_gdn_ar) {
            return build_delta_net_fused(q, k, v, g, b, s, il);
        }
        return build_delta_net_autoregressive(q, k, v, g, b, s, il);
    }

    if (cparams.fused_gdn_ch) {
        return build_delta_net_fused(q, k, v, g, b, s, il);
    }

    return build_delta_net_chunking(q, k, v, g, b, s, il);
}

// [TAG_RECURRENT_ROLLBACK_SHIFT] Move the older snapshot groups of the ubatch's sequences back by
// n_seq_tokens so that group g keeps meaning "the state g tokens behind the head" after a ubatch
// shorter than the group count K. The op writes only the newest min(n, K) groups (ggml.h,
// emit_mode == 0), so groups [n, K) would otherwise still describe the head BEFORE this ubatch.
// Group g of the logical state is plane (plane0 + g) of `all`, read through the same s_copy
// gather as the state itself (so a relocated or seq_cp'd cell reads its source): plane0 is the
// pending rollback in replay mode (rs_idx stays 0 there, replay_len selects the conv group), and
// 0 otherwise, since s_copy already carries rs_idx * mem_size. All gathers are materialized before
// any write (gather() then write()) because the source planes overlap the destinations.
void snapshot_shift_gather(ggml_context * ctx0, ggml_cgraph * gf, const llm_graph_input_rs * inp,
        ggml_tensor * all, int64_t row_elems, uint32_t plane0, uint32_t mem_size,
        std::vector<ggml_tensor *> & gathered) {
    gathered.clear();
    if (inp->snap_shift == 0) {
        return;
    }
    // one gather for all snap_shift groups: rows [plane0*mem_size, (plane0+snap_shift)*mem_size) of `all`
    // indexed by s_copy_shift (j * mem_size + source cell), result [row_elems, snap_shift * n_seqs] with the
    // groups back to back. One op per plane instead of snap_shift: with 49 GDN layers and a 7-deep ring the
    // per-group form cost ~9 ms of launches per short ubatch (V04_ngram_rs_fix phase A).
    // The view runs to the end of `all` (not just snap_shift planes): s_copy_shift entries carry
    // the rollback group offset rs_idx * mem_size, so group j may read plane plane0 + j + rs_idx.
    GGML_ASSERT(inp->s_copy_shift != nullptr);
    // replay mode's plane0 (the pending rollback) is folded into s_copy_shift (set_input_shift), so the
    // graph does not depend on it
    GGML_UNUSED(plane0);
    const size_t rows_off = 0;
    GGML_ASSERT(rows_off + (size_t) inp->snap_shift * mem_size <= (size_t) all->ne[1]);
    ggml_tensor * planes = ggml_view_2d(ctx0, all, row_elems, all->ne[1] - (int64_t) rows_off, all->nb[1], rows_off * all->nb[1]);
    ggml_tensor * g = ggml_get_rows(ctx0, planes, inp->s_copy_shift);
    ggml_format_name(g, "rs_shift_gather-%s", all->name); // one per state tensor and graph (test-visible)
    ggml_build_forward_expand(gf, g);
    gathered.push_back(g);
}

void snapshot_shift_write(ggml_context * ctx0, ggml_cgraph * gf, const llm_graph_input_rs * inp,
        ggml_tensor * all, int64_t row_elems, int64_t n_seq_tokens, uint32_t kv_head, uint32_t mem_size,
        const std::vector<ggml_tensor *> & gathered) {
    if (gathered.empty()) {
        return;
    }
    // gathered[0] holds snap_shift groups of n_seqs rows back to back; group j goes to rows
    // (n_seq_tokens + j) * mem_size + kv_head .. + n_seqs, i.e. a [row_elems, n_seqs, snap_shift] view of
    // `all` with a group stride of mem_size rows -- one strided copy per plane.
    ggml_tensor * src = gathered[0];
    GGML_ASSERT(inp->snap_shift > 0 && src->ne[1] % inp->snap_shift == 0);
    const int64_t n_seqs = src->ne[1] / inp->snap_shift;
    const size_t rows_off = (size_t) n_seq_tokens * mem_size + kv_head;
    GGML_ASSERT(rows_off + (size_t) (inp->snap_shift - 1) * mem_size + n_seqs <= (size_t) all->ne[1]);
    ggml_tensor * src3 = ggml_reshape_3d(ctx0, src, row_elems, n_seqs, inp->snap_shift);
    ggml_tensor * dst  = ggml_view_3d(ctx0, all, row_elems, n_seqs, inp->snap_shift,
            all->nb[1], (size_t) mem_size * all->nb[1], rows_off * all->nb[1]);
    ggml_tensor * w = ggml_cpy(ctx0, src3, dst);
    ggml_format_name(w, "rs_shift_write-%s", all->name);
    ggml_build_forward_expand(gf, w);
}

ggml_tensor * llm_build_delta_net_base::build_conv_state(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        qkv_mixed,
        int64_t              conv_kernel_size,
        int64_t              conv_channels,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const auto kv_head  = inp->head_eff(); // [HYDRA] moved by the seqs before a data-parallel pass
    const auto mem_size = mctx_cur->get_size();

    const int64_t n_seqs = n_seqs_eff();

    // gdn_replay rolls the GDN recurrent state back by replaying ingredients, so seq_rm records
    // replay_len INSTEAD of calling set_rs_idx (llama-memory-recurrent.cpp) -- rs_idx stays pinned
    // at 0 for the whole run. The conv state has no replay path: it still keeps its (1 + n_rs_seq)
    // rollback groups and is selected purely by rs_idx through s_copy_idx(). With rs_idx stuck at
    // 0, build_rs would always hand back the OPTIMISTIC group 0, i.e. a convolution window that
    // still contains the rejected draft tokens, while the recurrent state around it was correctly
    // rewound. The wanted depth is the very same `rollback` value seq_rm saw, so select the group
    // explicitly here.
    ggml_tensor * conv_src = conv_states_all;

    const uint32_t conv_rollback = inp->s_copy_conv != nullptr ? 0 : mctx_cur->get_replay_len(); // else s_copy_conv carries it
    if (conv_rollback > 0) {
        GGML_ASSERT((uint32_t) conv_states_all->ne[1] >= (conv_rollback + 1) * mem_size);
        conv_src = ggml_view_2d(ctx0, conv_states_all,
                conv_states_all->ne[0], mem_size,
                conv_states_all->nb[1],
                (size_t) conv_rollback * mem_size * conv_states_all->nb[1]);
    }

    // the older groups are read before build_rs writes the extra and the cleared cells: one of those can be the cell a seq
    // of this ubatch comes from (written back below; no groups when n_seq_tokens >= K, in a ring or in a tree pass)
    std::vector<ggml_tensor *> older;
    snapshot_shift_gather(ctx0, gf, inp, conv_states_all, hparams.n_embd_r(il), conv_rollback, mem_size, older);

    // short batches of two or more sequences, each in its own cell: the fused convolution kernel of the CUDA backend reads and updates the rows
    // of the cache. The only write to them depends on the concat below, so the unfused graph is right as well.
    const bool conv_in_place = qkv_mixed->ne[1] <= 8 && inp->s_copy_conv == nullptr && conv_src == conv_states_all;
    ggml_tensor * conv_states = conv_in_place ? build_rs_gdn(inp, conv_src, hparams.n_embd_r(il), n_seqs) :
            build_rs_conv(inp, conv_src, hparams.n_embd_r(il), n_seqs);
    cb(conv_states, "conv_states", il);

    conv_states = ggml_reshape_3d(ctx0, conv_states, conv_kernel_size - 1, conv_channels, n_seqs);
    cb(conv_states, "conv_states_reshaped", il);

    qkv_mixed = ggml_transpose(ctx0, qkv_mixed);
    cb(qkv_mixed, "qkv_mixed_transposed", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, qkv_mixed, 0);
    cb(conv_input, "conv_input", il);

    // TREE1SEQ N2: stage [d_conv - 1 + n_t, conv_channels] for llama_tree1seq_commit()
    // without touching committed r_l[il].
    if (inp->tree_parent != nullptr) {
        GGML_ASSERT(n_seqs == 1);
        ggml_tensor * r_tree = mctx_cur->get_r_tree_l(il);
        GGML_ASSERT(r_tree != nullptr);
        GGML_ASSERT(r_tree->ne[0] >= conv_input->ne[0] && r_tree->ne[1] == conv_channels);
        ggml_tensor * r_src = ggml_reshape_2d(ctx0, conv_input, conv_input->ne[0], conv_channels);
        ggml_tensor * r_dst = ggml_view_2d(ctx0, r_tree, conv_input->ne[0], conv_channels, r_tree->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, r_src, r_dst));
        return conv_input;
    }

    const int64_t row_count = (conv_kernel_size - 1) * conv_channels;

    const size_t row_size  = ggml_row_size(conv_states_all->type, row_count);

    if (cparams.n_rs_seq == 0 || mctx_cur->get_gdp_tapefold()) {
        const int64_t s_idx  = conv_input->ne[0] - conv_states->ne[0];
        const int64_t s_slot = 0;

        ggml_tensor * conv_state_last =
            ggml_view_3d(ctx0, conv_input,
                    conv_kernel_size - 1, conv_channels, n_seqs,
                    conv_input->nb[1], conv_input->nb[2],
                    ggml_row_size(conv_input->type, s_idx));
        cb(conv_state_last, "conv_state_last", il);

        ggml_tensor * conv_state_update =
            ggml_view_2d(ctx0, conv_states_all,
                    row_count, n_seqs, conv_states_all->nb[1],
                    (s_slot * mem_size + kv_head) * row_size);
        cb(conv_state_update, "conv_state_update", il);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_state_last, conv_state_update));
    } else {
        // [TAG_RECURRENT_ROLLBACK_SPLITS]
        // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
        //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument

        const int64_t K = (int64_t) cparams.n_rs_seq + 1;

        // tokens of this sequence in the ubatch
        const int64_t n_seq_tokens = conv_input->ne[0] - conv_states->ne[0];

        // only the newest min(n_seq_tokens, K) snapshots can be produced from this ubatch; the older
        // slots are caller-owned and must be left untouched -- the same convention the delta-net
        // state snapshots follow (ggml_gated_delta_net emit_mode 0: "when n_tokens < K only slots
        // 0..n_tokens-1 are written; older slots are caller-owned").
        // Writing them anyway with s_idx clamped to 0 overwrites every older conv snapshot with the
        // pre-ubatch window, which destroys the rollback history of a sequence that is decoded one
        // token at a time and makes a later rollback restore a state that never existed.
        const int64_t n_written = inp->rs_wr != nullptr ? (int64_t) inp->n_written : (int64_t) mctx_cur->get_n_groups(n_seq_tokens);

        if (inp->rs_wr != nullptr) {
            // [TAG_RECURRENT_ROLLBACK_RING] a ubatch shorter than the ring: groups live at ring planes
            // chosen by the memory (inp->rs_wr_conv, oldest written group first): one set_rows of the last
            // n_written conv windows, no shift. Source: the [k-1, channels, n_seqs, n_written] window view
            // of conv_input starting at token n_seq_tokens - (n_written - 1), each later window one
            // token further (element stride along dim 3), made contiguous first.
            // A ubatch that fills the ring (n_seq_tokens >= K) resets the ring base to 0, so group g sits
            // at plane g -- the static layout the copies below write (no ring inputs, fewer nodes).
            GGML_ASSERT((int64_t) inp->rs_wr_conv.size() == n_written && (int64_t) inp->n_written == n_written);
            // the windows overlap (one token apart), so no single strided view of conv_input can
            // express them: gather each slot's window (one small cont, as the shift path's cpy did)
            // and scatter it straight into its ring plane with set_rows over that slot's row indices.
            // The cont goes straight to the 2D [row_count, n_seqs] shape: a same-shape cont of the
            // window is a cudaMemcpy2DAsync of 12-byte rows in the CUDA backend (~9 us each, 1.45 ms
            // per MTP-3 verify on the 3090 Ti, nsys 2026-09-24), the reshaping copy is the scalar
            // copy kernel (~2 us), as in the static path's ggml_cpy below.
            ggml_tensor * states2d = ggml_reshape_2d(ctx0, conv_states_all, row_count, conv_states_all->ne[1]);
            for (int64_t j = 0; j < n_written; ++j) {
                const int64_t s_idx = n_seq_tokens - (n_written - 1) + j; // window ending at token n_seq_tokens - g, g = n_written - 1 - j
                ggml_tensor * win = ggml_view_3d(ctx0, conv_input,
                        conv_kernel_size - 1, conv_channels, n_seqs,
                        conv_input->nb[1], conv_input->nb[2],
                        ggml_row_size(conv_input->type, s_idx));
                win = ggml_cont_2d(ctx0, win, row_count, n_seqs);
                ggml_tensor * rows_j = inp->rs_wr_conv[j];
                ggml_build_forward_expand(gf, ggml_set_rows(ctx0, states2d, win, rows_j));
            }
            return conv_input;
        }

        for (int64_t t = K - n_written + 1; t <= K; ++t) {
            const int64_t s_idx  = n_seq_tokens - K + t; // >= 0 by construction
            const int64_t s_slot = K - t;

            ggml_tensor * conv_state_last =
                ggml_view_3d(ctx0, conv_input,
                        conv_kernel_size - 1, conv_channels, n_seqs,
                        conv_input->nb[1], conv_input->nb[2],
                        ggml_row_size(conv_input->type, s_idx));

            ggml_tensor * conv_state_update =
                ggml_view_2d(ctx0,
                        conv_states_all, row_count, n_seqs,
                        conv_states_all->nb[1],
                        (s_slot * mem_size + kv_head) * row_size);

            ggml_build_forward_expand(gf, ggml_cpy(ctx0, conv_state_last, conv_state_update));
        }

        // ... and the older groups move back by n_seq_tokens (no-op when n_seq_tokens >= K)
        snapshot_shift_write(ctx0, gf, inp, conv_states_all, row_count, n_seq_tokens, kv_head, mem_size, older);
    }

    return conv_input;
}

ggml_tensor * llm_build_delta_net_base::build_recurrent_attn(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il) {
    const auto * mctx_cur   = inp->mctx;
    const auto   kv_head    = inp->head_eff(); // [HYDRA]
    const uint32_t mem_size = mctx_cur->get_size();

    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_seq_tokens = q->ne[2];

    // TREE1SEQ N1: parent-indexed GDN tree recurrence. Leaves committed s_l/ingr_l/s_ckpt_l untouched
    // and stages per-column compact ingredients (plus S_base when needed) for llama_tree1seq_commit().
    if (inp->tree_parent != nullptr) {
        const int64_t n_cols = inp->tree_parent->ne[0];
        GGML_ASSERT(n_seqs == 1 && n_seq_tokens >= n_cols);

        ggml_tensor * base_state = s;
        ggml_tensor * ingr_all   = mctx_cur->get_ingr_l(il);
        if (ingr_all != nullptr) {
            const uint32_t r     = mctx_cur->get_replay_len();
            const uint32_t S     = mctx_cur->get_ckpt_span();
            const bool     stale = mctx_cur->get_s_stale();
            if (r > 0 || stale) {
                GGML_ASSERT(r <= S);
                const uint32_t m = S - r;
                ggml_tensor * ckpt_all = mctx_cur->get_s_ckpt_l(il);
                GGML_ASSERT(ckpt_all != nullptr);
                ggml_tensor * s_ckpt = build_rs(inp, ckpt_all, hparams.n_embd_s(il), n_seqs);
                s_ckpt = ggml_reshape_4d(ctx0, s_ckpt, S_v, S_v, H_v, n_seqs);
                if (m == 0) {
                    base_state = s_ckpt;
                } else {
                    const uint32_t K_ring       = cparams.n_rs_seq;
                    const size_t   ingr_es      = ggml_element_size(ingr_all);
                    const size_t   ingr_r_row   = (size_t) hparams.n_embd_s_ingredient(il);
                    const int32_t  ingr_r_mode  = (int64_t) ingr_r_row == 4 * S_v * H_v ? 1 : llama_gdn_ingr_emit_mode();
                    const int64_t  ingr_r_w     = ggml_gated_delta_net_ingr_width(S_v, g->ne[0], ingr_r_mode);
                    const int64_t  ingr_r_off_b = ingr_r_mode == 1 ? 3 * S_v : 2 * S_v + g->ne[0];
                    const bool     kda          = (g->ne[0] == S_v);
                    ggml_tensor * ring = build_rs(inp, ingr_all, (int32_t) (ingr_r_row * K_ring), n_seqs);
                    auto comp = [&](int64_t ne0, int64_t off) {
                        return ggml_cont(ctx0, ggml_view_4d(ctx0, ring, ne0, H_v, m, n_seqs,
                            ingr_r_w * ingr_es, ingr_r_row * ingr_es, ring->nb[1], (size_t) off * ingr_es));
                    };
                    ggml_tensor * k_b = comp(S_v, 0);
                    ggml_tensor * v_b = comp(S_v, S_v);
                    ggml_tensor * g_b = comp(kda ? S_v : 1, 2 * S_v);
                    ggml_tensor * b_b = comp(1, ingr_r_off_b);
                    ggml_tensor * out_r = ggml_gated_delta_net(ctx0, k_b, k_b, v_b, g_b, b_b, s_ckpt, /*K=*/1, /*emit_mode=*/0);
                    const int64_t attn_r = S_v * H_v * m * n_seqs;
                    base_state = ggml_view_4d(ctx0, out_r, S_v, S_v, H_v, n_seqs,
                        ggml_row_size(out_r->type, S_v),
                        ggml_row_size(out_r->type, S_v * S_v),
                        ggml_row_size(out_r->type, S_v * S_v * H_v),
                        attn_r * ggml_element_size(out_r));
                }
            }
        }

        ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, base_state, n_cols, /*emit_mode=*/2);
        ggml_gated_delta_net_set_tree_parent(gdn_out, inp->tree_parent);
        res->add_fused_node({LLM_FUSED_OP_GDN_CH, gdn_out, il});

        const int64_t attn_score_elems = S_v * H_v * n_seq_tokens * n_seqs;
        ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
            S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(gdn_out->type, S_v),
            ggml_row_size(gdn_out->type, S_v * H_v),
            ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
            0);
        cb(output, "attn_output", il);

        ggml_tensor * ingr_tree = mctx_cur->get_ingr_tree_l(il);
        GGML_ASSERT(ingr_tree != nullptr && ingr_tree->ne[1] >= n_cols);
        const int64_t ingr_w   = ggml_gated_delta_net_ingr_width(S_v, g->ne[0], /*emit_mode=*/2);
        const int64_t ingr_row = ingr_w * H_v;
        GGML_ASSERT(ingr_tree->ne[0] == ingr_row);

        ggml_tensor * ingr_src = ggml_view_2d(ctx0, gdn_out,
            ingr_row, n_cols,
            ggml_row_size(gdn_out->type, ingr_row),
            attn_score_elems * ggml_element_size(gdn_out));
        ggml_tensor * ingr_dst = ggml_view_2d(ctx0, ingr_tree,
            ingr_row, n_cols,
            ingr_tree->nb[1], 0);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ingr_src, ingr_dst));

        if (inp->tree1seq_need_s) {
            ggml_tensor * s_base_dst = mctx_cur->get_s_tree_base_l(il);
            GGML_ASSERT(s_base_dst != nullptr);
            ggml_tensor * s_base_src = nullptr;
            if (n_seq_tokens > n_cols) {
                const int64_t ingr_region = ggml_gated_delta_net_ingr_region(S_v, g->ne[0], H_v, n_seqs, n_cols, /*emit_mode=*/2);
                s_base_src = ggml_view_1d(ctx0, gdn_out, hparams.n_embd_s(il),
                    (attn_score_elems + ingr_region + S_v * S_v * H_v * n_seqs) * ggml_element_size(gdn_out));
            } else {
                s_base_src = ggml_reshape_1d(ctx0, base_state, hparams.n_embd_s(il));
            }
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, s_base_src, ggml_reshape_1d(ctx0, s_base_dst, hparams.n_embd_s(il))));
        }

        return output;
    }

    const bool keep = cparams.n_rs_seq > 0;

    if (!keep) {
        auto attn_out = build_delta_net(q, k, v, g, b, s, il);
        ggml_tensor * output    = attn_out.first;
        ggml_tensor * new_state = attn_out.second;
        cb(output, "attn_output", il);
        cb(new_state, "new_state", il);

        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, new_state,
                    ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(il), n_seqs, ssm_states_all->nb[1],
                        kv_head * ggml_row_size(ssm_states_all->type, hparams.n_embd_s(il)))));

        return output;
    }

    ggml_tensor * ingr_all = mctx_cur->get_ingr_l(il);
    const bool gdn_replay = ingr_all != nullptr;

    // helper: extract the [S_v,S_v,H_v,n_seqs] final-state block from a K=1, emit_mode=0
    // gated_delta_net output computed over `ntok` tokens.
    auto extract_state_k1 = [&](ggml_tensor * out, int64_t ntok) {
        const int64_t attn_elems = S_v * H_v * ntok * n_seqs;
        return ggml_view_4d(ctx0, out, S_v, S_v, H_v, n_seqs,
            ggml_row_size(out->type, S_v),
            ggml_row_size(out->type, S_v * S_v),
            ggml_row_size(out->type, S_v * S_v * H_v),
            attn_elems * ggml_element_size(out));
    };

    if (!gdn_replay) {
        const int64_t D = S_v * S_v * H_v;
        const int64_t K = cparams.n_rs_seq + 1;

        if (inp->fast_verify && inp->fast_s_wr != nullptr && n_seqs == 1 && S_v == 128 &&
                g->ne[0] == 1 && n_seq_tokens >= 2 &&
                n_seq_tokens <= std::min<int64_t>((int64_t) cparams.n_rs_seq + 1, 8)) {
            ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, n_seq_tokens, /*emit_mode=*/2);
            res->add_fused_node({LLM_FUSED_OP_GDN_CH, gdn_out, il});

            const int64_t attn_score_elems = S_v * H_v * n_seq_tokens * n_seqs;
            ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
                S_v, H_v, n_seq_tokens, n_seqs,
                ggml_row_size(gdn_out->type, S_v),
                ggml_row_size(gdn_out->type, S_v * H_v),
                ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
                0);
            cb(output, "attn_output", il);

            const int64_t ingr_w      = ggml_gated_delta_net_ingr_width(S_v, 1, /*emit_mode=*/2);
            const int64_t ingr_row    = ingr_w * H_v;
            const int64_t ingr_region = ggml_gated_delta_net_ingr_region(S_v, 1, H_v, n_seqs, n_seq_tokens, /*emit_mode=*/2);
            const size_t  es          = ggml_element_size(gdn_out);
            const size_t  row_size    = ggml_row_size(ssm_states_all->type, hparams.n_embd_s(il));
            GGML_ASSERT(ingr_row * n_seq_tokens <= D);

            ggml_tensor * fin_src = ggml_view_2d(ctx0, gdn_out, D, n_seqs,
                ggml_row_size(gdn_out->type, D),
                (size_t) (attn_score_elems + ingr_region) * es);
            // Restrict SET_ROWS target strictly to ping-pong planes [0, 2 * mem_size) so
            // plane 2+ ingredients (ingr_dst) occupy a physically disjoint byte range.
            GGML_ASSERT(ssm_states_all->ne[1] >= 3 * (int64_t) mem_size);
            ggml_tensor * all2d = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(il),
                2 * (int64_t) mem_size, ssm_states_all->nb[1], 0);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, all2d, fin_src, inp->fast_s_wr));

            ggml_tensor * ingr_src = ggml_view_2d(ctx0, gdn_out,
                ingr_row, n_seq_tokens,
                ggml_row_size(gdn_out->type, ingr_row),
                (size_t) attn_score_elems * es);
            ggml_tensor * ingr_dst = ggml_view_2d(ctx0, ssm_states_all,
                ingr_row, n_seq_tokens,
                (size_t) ingr_row * sizeof(float),
                (2 * (size_t) mem_size + kv_head) * row_size);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, ingr_src, ingr_dst));

            return output;
        }

        // state s is 4D [S_v, S_v, H_v, n_seqs]; K snapshot slots are written into the output (K - 1 when the last plane
        // keeps the state before the ubatch, so that the snapshots still go straight into the cache).
        ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, s, inp->keep_base ? K - 1 : K, /*emit_mode=*/0);
        if (inp->rs_own_cells && inp->hydra_full == nullptr && inp->hydra_ns < 0) {
            // group g of sequence s goes to row plane(g) * mem_size + kv_head + s
            gdn_out->op_params[4] |= GGML_GDN_FLAG_OWN_ROWS;
        }
        if (n_seq_tokens > 1) {
            res->add_fused_node({LLM_FUSED_OP_GDN_CH, gdn_out, il});
        } else {
            res->add_fused_node({LLM_FUSED_OP_GDN_AR, gdn_out, il});
        }

        const int64_t attn_score_elems    = S_v * H_v * n_seq_tokens * n_seqs;
        const int64_t state_size_per_snap = S_v * S_v * H_v * n_seqs;

        ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
            S_v, H_v, n_seq_tokens, n_seqs,
            ggml_row_size(gdn_out->type, S_v),
            ggml_row_size(gdn_out->type, S_v * H_v),
            ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
            0);
        cb(output, "attn_output", il);

        const size_t row_size = ggml_row_size(ssm_states_all->type, hparams.n_embd_s(il));

        // op writes the last min(n_seq_tokens, K) snapshots; trailing slots are left unwritten
        const int64_t n_written = inp->rs_wr != nullptr ? (int64_t) inp->n_written : (int64_t) mctx_cur->get_n_groups(n_seq_tokens);

        if (inp->rs_wr != nullptr) {
            // [TAG_RECURRENT_ROLLBACK_RING] a ubatch shorter than the ring: snapshot slot g -> cache row
            // inp->rs_wr[g * n_seqs + s] (ring plane (base' + g) mod K of the seq's cell): one set_rows,
            // no shift. The CUDA backend fuses gated_delta_net + this set_rows
            // (ggml_cuda_try_gdn_cache_fusion) and writes the snapshots straight into those rows.
            // A ubatch that fills the ring takes the static copy below (base' = 0, group g at plane g).
            GGML_ASSERT(inp->rs_wr != nullptr && (int64_t) inp->n_written == n_written);
            ggml_tensor * src = ggml_view_2d(ctx0, gdn_out, D, n_seqs * n_written,
                ggml_row_size(gdn_out->type, D),
                ggml_row_size(gdn_out->type, attn_score_elems));
            ggml_tensor * all2d = ggml_reshape_2d(ctx0, ssm_states_all, hparams.n_embd_s(il), ssm_states_all->ne[1]);
            ggml_build_forward_expand(gf, ggml_set_rows(ctx0, all2d, src, inp->rs_wr));
            return output;
        }

        // the older groups move back by n_seq_tokens (see snapshot_shift_gather; no-op for n >= K)
        std::vector<ggml_tensor *> older;
        snapshot_shift_gather(ctx0, gf, inp, ssm_states_all, hparams.n_embd_s(il), 0, mem_size, older);

        // write the produced snapshots into the recurrent cache (snapshot slot i -> rollback group i)
        ggml_tensor * src = ggml_view_3d(ctx0, gdn_out,
            D, n_seqs, n_written,
            ggml_row_size(gdn_out->type, D),
            ggml_row_size(gdn_out->type, state_size_per_snap),
            ggml_row_size(gdn_out->type, attn_score_elems));

        ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all,
            D, n_seqs, n_written,
            ssm_states_all->nb[1],
            (size_t) mem_size * row_size,
            (size_t) kv_head * row_size);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));

        snapshot_shift_write(ctx0, gf, inp, ssm_states_all, hparams.n_embd_s(il), n_seq_tokens, kv_head, mem_size, older);

        return output;
    }

    // --- DRC phase 2: gdn_replay path ---
    //
    // Bookkeeping (llama_memory_recurrent::ckpt_span): s_ckpt is a checkpoint state, the ring
    // holds the ingredients of the S = ckpt_span tokens decoded after it (slot 0 = oldest,
    // chronological), and the logical state of the sequence is s_ckpt advanced by the accepted
    // prefix of m = S - r slots, r = replay_len being the rollback pending for this decode. `s`
    // (the optimistic state) is the checkpoint advanced by all S slots, so it IS the logical
    // state exactly when nothing is pending (r == 0) and it is not stale (a state restore leaves
    // s_l holding the writer's optimistic state, with the checkpoint and the ring carrying the
    // truth). The delta-net rank-1 update is not stably invertible (Sherman-Morrison's
    // denominator 1 - beta*|k|^2 sits near zero for normalized k and beta near 1), so a rollback
    // is never undone from s: the state is re-derived by replaying forward from the checkpoint.
    //
    // After this ubatch of n tokens the ring must hold the last min(m + n, K) tokens behind a
    // checkpoint that precedes them, K = n_rs_seq being the ring capacity:
    //   m + n <= K : room left -- keep the checkpoint, carry the accepted prefix, append n.
    //   n >= K     : the ubatch alone fills the ring -- the checkpoint moves to K tokens before
    //                its end (the op emits that state as a trailing block when n > K; it is the
    //                base state itself when n == K).
    //   otherwise  : short ubatch on a full ring -- advance the checkpoint by e = m + n - K
    //                accepted slots (one replay call over slots [0, e)), carry slots [e, m) and
    //                append n. This is the only shape that costs an extra kernel launch, and it
    //                never occurs on the speculative verify path, whose batches are n_draft + 1
    //                > K = n_draft tokens long.
    // build_rs_inp_impl computes the same span_new = min(m + n, K) and hands it back to the
    // memory once the graph has run.
    ggml_tensor * ckpt_all = mctx_cur->get_s_ckpt_l(il);
    GGML_ASSERT(ckpt_all != nullptr);

    const uint32_t K     = cparams.n_rs_seq;
    const uint32_t r     = mctx_cur->get_replay_len();
    const uint32_t S     = mctx_cur->get_ckpt_span();
    const bool     stale = mctx_cur->get_s_stale();
    GGML_ASSERT(r <= S && S <= K);
    const uint32_t m         = S - r;                   // accepted prefix, in ring slots
    const uint32_t n         = (uint32_t) n_seq_tokens;
    const bool     need_base = r > 0 || stale;          // s is not the logical state

    const bool kda = (g->ne[0] == S_v);

    // [#63] the ring's slot layout: emit_mode 1 (k, v, g, beta each S_v wide) or 2 (compact: g and
    // beta once per head), as llama_gdn_ingr_emit_mode() sized the ring
    const size_t  ingr_elemsize   = ggml_element_size(ingr_all);
    const size_t  ingr_row        = (size_t) hparams.n_embd_s_ingredient(il); // elements per slot
    const size_t  ring_row        = ingr_row * K;                            // elements per cell
    const size_t  state_row_bytes = ggml_row_size(ssm_states_all->type, hparams.n_embd_s(il));
    const int32_t ingr_mode       = (int64_t) ingr_row == 4 * S_v * H_v ? 1 : llama_gdn_ingr_emit_mode();
    const int64_t ingr_w          = ggml_gated_delta_net_ingr_width(S_v, g->ne[0], ingr_mode); // per head
    GGML_ASSERT((int64_t) ingr_row == ingr_w * H_v); // the op's per-slot ingredient block
    const int64_t ingr_off_g      = 2 * S_v;
    const int64_t ingr_off_b      = ingr_mode == 1 ? 3 * S_v : 2 * S_v + g->ne[0];

    // the rollback-independent verify graph (see below) has the checkpoint rows gathered into `s`
    // already, through the state/checkpoint pair, and never reads s_ckpt
    const bool replay_static = inp->replay_w != nullptr; // n >= K, or a short round under LLAMA_GDN_REPLAY_SHORT=1
    // [GDNONE] the state rows are the checkpoint rows: every width is static, the state after the ubatch is not kept
    const bool one = mctx_cur->get_replay_one();
    GGML_ASSERT(!one || replay_static);
    ggml_tensor * s_ckpt = nullptr;
    // LLAMA_GDN_REPLAY_LAZY=1 (off until measured): gather only the rows the branches below read. The graph allocator frees a
    // tensor after its last reader, so a gather without a reader stays allocated to the end of the graph, once per layer. The
    // reserve graph (nothing pending) read neither the checkpoint nor the ring: 162 MiB per sequence on a 48-layer 27B.
    // The cleared row and the extra states of moved cells are written either way.
    const auto no_rows = [](ggml_context * ctx, ggml_tensor * states, ggml_tensor *) {
        return ggml_view_2d(ctx, states, states->ne[0], 0, states->nb[1], 0);
    };
    static const bool lazy = [] { const char * e = getenv("LLAMA_GDN_REPLAY_LAZY"); return e != nullptr && atoi(e) != 0; }();
    const bool ckpt_read = !lazy || need_base || (m + n <= K ? inp->cells_moved : n < K);
    const bool ring_read = !lazy || (replay_static ? n <= 2 * K || (one && n < 64) || !inp->replay_noprefix :
            m + n <= K ? m > 0 : n < K || (need_base && m > 0));
    if (!replay_static) {
        if (ckpt_read) {
            s_ckpt = build_rs(inp, ckpt_all, hparams.n_embd_s(il), n_seqs);
            s_ckpt = ggml_reshape_4d(ctx0, s_ckpt, S_v, S_v, H_v, n_seqs);
        } else {
            ggml_build_forward_expand(gf, build_rs(inp, ckpt_all, hparams.n_embd_s(il), n_seqs, no_rows));
        }
    }

    // the whole ring of every sequence in the ubatch, gathered (and, after seq_cp or a cell
    // move, relocated) by the same s_copy mechanism as the state itself: [ring_row, n_seqs]
    ggml_tensor * ring = ring_read ? build_rs(inp, ingr_all, (int32_t) ring_row, n_seqs) : build_rs(inp, ingr_all, (int32_t) ring_row, n_seqs, no_rows);

    // replay ring slots [first, first + count) forward from state4d in ONE batched K=1 call --
    // the slots are chronological, so the accepted prefix is a plain forward-order view -- and
    // return the resulting state. ggml_gated_delta_net needs g/beta (and, through q_dummy, q)
    // fully contiguous, so the strided views into the packed ring are materialized.
    auto replay_from = [&](ggml_tensor * state4d, uint32_t first, uint32_t count) -> ggml_tensor * {
        GGML_ASSERT(count > 0);
        auto comp = [&](int64_t ne0, int64_t off) {
            return ggml_cont(ctx0, ggml_view_4d(ctx0, ring, ne0, H_v, count, n_seqs,
                ingr_w * ingr_elemsize, ingr_row * ingr_elemsize, ring->nb[1],
                ((size_t) first * ingr_row + (size_t) off) * ingr_elemsize));
        };
        ggml_tensor * k_b = comp(S_v, 0);
        ggml_tensor * v_b = comp(S_v, S_v);
        ggml_tensor * g_b = comp(kda ? S_v : 1, ingr_off_g);
        ggml_tensor * b_b = comp(1, ingr_off_b);
        ggml_tensor * q_dummy = ggml_scale(ctx0, k_b, 0.0f); // q only shapes the (discarded) attn output
        ggml_tensor * out = ggml_gated_delta_net(ctx0, q_dummy, k_b, v_b, g_b, b_b, state4d, /*K=*/1, /*emit_mode=*/0);
        return extract_state_k1(out, (int64_t) count);
    };

    ggml_tensor * base_state = s;
    ggml_tensor * ckpt_new   = nullptr; // when set, the checkpoint row is rewritten with it
    bool          ckpt_from_op = false; // ckpt_new comes from the main call's trailing block
    uint32_t      keep_first = 0;       // gathered ring slots [keep_first, keep_first + keep_count)
    uint32_t      keep_count = 0;       //   are carried over into ring slots [0, keep_count)
    uint32_t      new_first  = 0;       // this ubatch's ingredients land in slots [new_first, new_first + n_new)
    const uint32_t n_new     = std::min(n, K); // the op emits the last min(n, K) tokens
    bool          replay_fold = false;  // the replay runs as the main call's masked ring prefix

    if (replay_static) {
        // rollback-independent form: one graph for every verify round (the branches below
        // depend on r, S and staleness, which cost a graph rebuild per round). Checked first:
        // m + n <= K also holds for n == K, m == 0, and that topology would be reused for
        // m > 0. `s` holds the replay base, gathered from the state/checkpoint pair by
        // s_copy_pair: the checkpoint when the logical state needs the replay, else the state
        // row. Replay all K slots from it with g and beta zeroed by the slot mask (accepted
        // prefix, or nothing): a token with g = 0 and beta = 0 leaves the state bit-exact
        // (s = expf(0) * s + k * 0), so the result is the logical state either way.
        GGML_ASSERT(inp->rs_old_src == nullptr); // else build_rs gathered s without the pair
        // n >= K (every verify round, n == K when the drafter stops one short): the masked slots run
        // inside the main call as a prefix (ggml_gated_delta_net_set_prefix below), so the base state
        // is never materialized. n == K needs it as the new checkpoint, and with a prefix the op
        // emits it as the checkpoint block (the state after the prefix).
        static const bool fold_env = [] {
            const char * e = getenv("LLAMA_GDN_REPLAY_FOLD"); // =0: separate K=1 replay call (A/B)
            return e == nullptr || strcmp(e, "0") != 0;
        }();
        // verify widths only (n <= 2K): a prompt ubatch also takes this graph, and its main call
        // must keep the chunked tensor-core prompt kernel, which the prefix would bypass. A short
        // round (n < K) re-bases the checkpoint to the start of the ubatch like n == K does: the op
        // emits the state after the prefix as the checkpoint block and the ring keeps only the n new
        // slots (replay_span_new returns n).
        // [FOLDAHEAD] W-CINF-2B F1: a prefix-free round ([FOLDAHEAD], every lane's mask all zero) keeps the folded
        // form. The op skips masked slots (w == 0: the state stays bit-exact), so the all-zero prefix costs only the
        // mask reads (plus the ring gather the baseline form has too), while the node keeps its prefix count K: the default-on [GDNDIRECT] direct stores and the
        // [#87] single-consumer state read still plan it, and n <= K still takes the checkpoint block from the op.
        // Dropping the prefix here cost those two paths on every GDN layer. Only the separate-replay form
        // (LLAMA_GDN_REPLAY_FOLD=0) still skips its masked replay call below.
        // [GDNONE] every follow-up has a pending replay: below 64 tokens the main call takes the token-by-token kernels
        // anyway (the chunked one starts at 64), so the slots go into it and save the launch in front of it
        replay_fold = fold_env && (n <= 2 * K || (one && n < 64));
        if (inp->replay_noprefix && !replay_fold) {
            // [FOLDAHEAD] every lane's mask is all zero (the accepted prefix was folded into the checkpoint ahead of
            // this round, or nothing is pending): the masked replay would return `s` bit-exact, so it is skipped and
            // `s` (state row or checkpoint row, as s_copy_pair picked it) is the base. n == K: it is also the new
            // checkpoint (ckpt_new = base_state below); n > K: the op emits the checkpoint block as before.
        } else if (!replay_fold) {
            ggml_tensor * w      = inp->replay_w;
            // [TAG_GDN_REPLAY_LANES] a 2-D w ([K, n_seqs]) gives each lane its own mask through the mul's broadcast
            ggml_tensor * w_slot = ggml_view_4d(ctx0, w, 1, 1, K, w->ne[1], w->nb[0], w->nb[0], w->nb[0] * K, 0);
            auto comp = [&](int64_t ne0, int64_t off) {
                return ggml_view_4d(ctx0, ring, ne0, H_v, K, n_seqs,
                    ingr_w * ingr_elemsize, ingr_row * ingr_elemsize, ring->nb[1], (size_t) off * ingr_elemsize);
            };
            // k and v stay strided views into the ring (the op reads rows by stride; q only has to
            // share k's strides and shapes the discarded attention output, so k doubles as q), and
            // the masking mul writes g and beta out contiguous -- no conts, no q scale.
            ggml_tensor * k_b = comp(S_v, 0);
            ggml_tensor * v_b = comp(S_v, S_v);
            ggml_tensor * g_b = ggml_mul(ctx0, comp(kda ? S_v : 1, ingr_off_g), w_slot);
            ggml_tensor * b_b = ggml_mul(ctx0, comp(1, ingr_off_b), w_slot);
            base_state = extract_state_k1(
                ggml_gated_delta_net(ctx0, k_b, k_b, v_b, g_b, b_b, s, /*K=*/1, /*emit_mode=*/0), (int64_t) K);
        }
        // the checkpoint rows' own bookkeeping (cleared row, extra states of moved cells), without
        // gathering the ubatch's rows: the getter hands back an empty view. [GDNONE] `s` came from these rows, done there
        if (!one) ggml_build_forward_expand(gf, build_rs(inp, ckpt_all, hparams.n_embd_s(il), n_seqs,
            [](ggml_context * ctx, ggml_tensor * states, ggml_tensor *) {
                return ggml_view_2d(ctx, states, states->ne[0], 0, states->nb[1], 0);
            }));
        ckpt_from_op = n > K || replay_fold;
        ckpt_new     = ckpt_from_op ? nullptr : base_state;
        keep_count   = 0;
        new_first    = 0;
    } else if (m + n <= K) {
        if (need_base) {
            base_state = m == 0 ? s_ckpt : replay_from(s_ckpt, 0, m);
        }
        if (inp->cells_moved) {
            ckpt_new = s_ckpt; // the same checkpoint, in the cell the seq has now (find_slot)
        }
        keep_first = 0;
        keep_count = m;
        new_first  = m;
    } else if (n >= K) {
        if (need_base) {
            base_state = m == 0 ? s_ckpt : replay_from(s_ckpt, 0, m);
        }
        ckpt_from_op = n > K;
        ckpt_new     = ckpt_from_op ? nullptr : base_state;
        keep_count   = 0;
        new_first    = 0;
    } else {
        const uint32_t e = m + n - K; // 1 <= e < m
        ckpt_new = replay_from(s_ckpt, 0, e);
        if (need_base) {
            base_state = replay_from(ckpt_new, e, m - e); // m - e == K - n >= 1
        }
        keep_first = e;
        keep_count = m - e;
        new_first  = K - n;
    }
    GGML_ASSERT(keep_count + n_new <= K && new_first == keep_count);

    // main call: emit_mode=1 records ingredients (+ the trailing final-state block, + the
    // before-the-window block when n > K) instead of K full snapshots.
    ggml_tensor * gdn_out = ggml_gated_delta_net(ctx0, q, k, v, g, b, base_state, K, ingr_mode);
    if (replay_fold) {
        ggml_gated_delta_net_set_prefix(gdn_out, ring, inp->replay_w, ingr_mode);
    }
    if (n_seq_tokens > 1) {
        res->add_fused_node({LLM_FUSED_OP_GDN_CH, gdn_out, il});
    } else {
        res->add_fused_node({LLM_FUSED_OP_GDN_AR, gdn_out, il});
    }

    ggml_tensor * output = ggml_view_4d(ctx0, gdn_out,
        S_v, H_v, n_seq_tokens, n_seqs,
        ggml_row_size(gdn_out->type, S_v),
        ggml_row_size(gdn_out->type, S_v * H_v),
        ggml_row_size(gdn_out->type, S_v * H_v * n_seq_tokens),
        0);
    cb(output, "attn_output", il);

    const int64_t attn_score_elems   = S_v * H_v * n_seq_tokens * n_seqs;
    const int64_t ingr_size_per_snap = (int64_t) ingr_row * n_seqs;
    // the slots plus emit_mode 2's padding: where the trailing blocks start
    const int64_t ingr_elems_total   = ggml_gated_delta_net_ingr_region(S_v, g->ne[0], H_v, n_seqs, K, ingr_mode);
    const size_t  ring_row_bytes     = ingr_all->nb[1];

    // ring, carried slots: gathered [keep_first, keep_first + keep_count) -> head cells [0, keep_count)
    if (keep_count > 0) {
        ggml_tensor * keep_src = ggml_view_3d(ctx0, ring,
            ingr_row, keep_count, n_seqs,
            ingr_row * ingr_elemsize, ring->nb[1],
            (size_t) keep_first * ingr_row * ingr_elemsize);
        ggml_tensor * keep_dst = ggml_view_3d(ctx0, ingr_all,
            ingr_row, keep_count, n_seqs,
            ingr_row * ingr_elemsize, ring_row_bytes,
            (size_t) kv_head * ring_row_bytes);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, keep_src, keep_dst));
    }

    // ring, new slots: the op's slots [K - n_new, K) (right-aligned, chronological; see the
    // emit_mode == 1 contract in ggml.h) -> head cells [new_first, new_first + n_new)
    {
        ggml_tensor * ingr_src = ggml_view_3d(ctx0, gdn_out,
            ingr_row, n_seqs, n_new,
            ggml_row_size(gdn_out->type, ingr_row),
            ggml_row_size(gdn_out->type, ingr_size_per_snap),
            (attn_score_elems + (int64_t) (K - n_new) * ingr_size_per_snap) * ggml_element_size(gdn_out));
        ggml_tensor * ingr_dst = ggml_view_3d(ctx0, ingr_all,
            ingr_row, n_seqs, n_new,
            ring_row_bytes,
            ingr_row * ingr_elemsize,
            (size_t) kv_head * ring_row_bytes + (size_t) new_first * ingr_row * ingr_elemsize);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, ingr_src, ingr_dst));
    }

    // [CPYNODE] LLAMA_GDN_STATE_DST=1 (default off): the op stores the final state (and its own checkpoint block) in the
    // cache rows itself (ggml_gated_delta_net_set_state_dst, CPU and CUDA), so the graph has no copy nodes for them;
    // an F32 state cache only (the copy nodes convert otherwise)
    static const bool state_dst_on = [] {
        const char * e = getenv("LLAMA_GDN_STATE_DST");
        return e != nullptr && atoi(e) != 0;
    }();
    // writes through src[8]/src[9] are invisible to dependency analysis: turn off under concurrent streams or pipelining
    static const bool cuda_graph_opt_on = [] {
        const char * e = getenv("GGML_CUDA_GRAPH_OPT");
        return e != nullptr && atoi(e) != 0;
    }();
    const char * reorder_reason = cuda_graph_opt_on ? "concurrent CUDA streams (GGML_CUDA_GRAPH_OPT)" :
        cparams.pipeline_parallel ? "pipeline parallelism (pipeline_parallel)" : nullptr;
    const bool real_build = !model.no_alloc() && !is_reserve && gdn_state_dst != nullptr;
    if (state_dst_on && reorder_reason != nullptr && real_build && !gdn_state_dst->guard_logged.exchange(true)) {
        LLAMA_LOG_WARN("%s: [GDNSTATEDST] disabled: %s may reorder invisible src[8]/src[9] state writes, falling back to explicit state copy nodes\n",
                __func__, reorder_reason);
    }
    // the op must run where the cache rows live: a state dst on a host buffer (--no-kv-offload, or a layer left on the
    // CPU by partial offload) would make the scheduler hand a GPU op a copy of the rows, and the store would be lost
    // (and not split across cards: -sm tensor hands each card a slice of the rows, the op's srcs 8/9 are not split)
    const bool cache_on_gpu = cparams.offload_kqv && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
        ssm_states_all->buffer != nullptr && !ggml_backend_buffer_is_host(ssm_states_all->buffer) &&
        ckpt_all->buffer != nullptr && !ggml_backend_buffer_is_host(ckpt_all->buffer);
    const bool state_dst = state_dst_on && !one && reorder_reason == nullptr && cache_on_gpu &&
        ssm_states_all->type == GGML_TYPE_F32 && ckpt_all->type == GGML_TYPE_F32 &&
        ggml_row_size(ssm_states_all->type, hparams.n_embd_s(il)) == ssm_states_all->nb[1] &&
        ssm_states_all->nb[1] == ckpt_all->nb[1] && hparams.n_embd_s(il) == S_v * S_v * H_v;

    // the trailing final-state block -> s_l (single row, no widening).
    ggml_tensor * final_dst = ggml_view_2d(ctx0, ssm_states_all, hparams.n_embd_s(il), n_seqs,
        ssm_states_all->nb[1], (size_t) kv_head * state_row_bytes);
    if (one) {
        // nothing: ckpt_new below is all there is to store
    } else if (state_dst) {
        ggml_tensor * ckpt_dst = ckpt_from_op ? ggml_view_2d(ctx0, ckpt_all, hparams.n_embd_s(il), n_seqs,
            ckpt_all->nb[1], (size_t) kv_head * state_row_bytes) : nullptr;
        // gdn_out can already be in gf here (the ingredient-ring copy above reads a view of it). Expanding it again after
        // src[8]/src[9] are set would visit the two new dst views through the compute-flag path and append them after
        // gdn_out, tripping ggml_build_forward_impl's "last node == tensor" assert (seen in the --fit reserve build).
        // Expand the dst views first so the later expand of gdn_out adds nothing, or adds gdn_out itself last.
        ggml_build_forward_expand(gf, final_dst);
        if (ckpt_dst != nullptr) {
            ggml_build_forward_expand(gf, ckpt_dst);
        }
        ggml_gated_delta_net_set_state_dst(gdn_out, final_dst, ckpt_dst);
        // log once per real context (never for no_alloc fit or reserve/sizing builds) and count engaged builds
        if (real_build) {
            if (!gdn_state_dst->logged.exchange(true)) {
                LLAMA_LOG_INFO("%s: [GDNSTATEDST] engaged: the gdn op stores the final state%s in the cache rows (LLAMA_GDN_STATE_DST=1), layer %d, n_seqs %d\n",
                        __func__, ckpt_dst ? " and its checkpoint" : "", il, (int) n_seqs);
            }
            if (!gdn_state_dst_counted) {
                gdn_state_dst_counted = true;
                gdn_state_dst->builds.fetch_add(1, std::memory_order_relaxed);
                gdn_state_dst->builds_since_reset.fetch_add(1, std::memory_order_relaxed);
            }
            gdn_state_dst->nodes.fetch_add(1, std::memory_order_relaxed);
        }
        // the gdn writes the cache rows: keep it in the graph even though no node reads those blocks
        ggml_build_forward_expand(gf, gdn_out);
        if (ckpt_from_op) {
            return output;
        }
    } else {
        ggml_tensor * final_state = ggml_view_2d(ctx0, gdn_out, S_v * H_v, S_v * n_seqs,
            ggml_row_size(gdn_out->type, S_v * H_v),
            (attn_score_elems + ingr_elems_total) * ggml_element_size(gdn_out));
        ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, ggml_reshape_2d(ctx0, final_state, hparams.n_embd_s(il), n_seqs), final_dst));
    }

    // the checkpoint for the NEXT decode's replay base.
    //
    // Perf note: n > K is the common shape, not the rare one -- the verify batch is one token
    // longer than the retained window by construction (n_draft + 1 vs n_rs_seq = n_draft), so
    // it fires on every speculative decode. The main call captures the before-the-window state
    // as a trailing block (ggml.h's emit_mode == 1 contract), so extracting it is a view, not a
    // second launch; an earlier version recomputed it with a second K=1 call and measured as a
    // +0.6 to +2.0 ms/round regression across --spec-chain 2/4/6/8 on the real model.
    if (ckpt_from_op) {
        ckpt_new = ggml_view_2d(ctx0, gdn_out, S_v * H_v, S_v * n_seqs,
            ggml_row_size(gdn_out->type, S_v * H_v),
            (attn_score_elems + ingr_elems_total + S_v * S_v * H_v * n_seqs) * ggml_element_size(gdn_out));
    }
    if (ckpt_new != nullptr) {
        ggml_tensor * ckpt_dst = ggml_view_2d(ctx0, ckpt_all, hparams.n_embd_s(il), n_seqs,
            ckpt_all->nb[1], (size_t) kv_head * state_row_bytes);
        ggml_build_forward_expand(gf,
            ggml_cpy(ctx0, ggml_reshape_2d(ctx0, ckpt_new, hparams.n_embd_s(il), n_seqs), ckpt_dst));
    }

    return output;
}

// [M5-PORT] NemoChonk: n_upd chained delta-rule updates per token, per-token rollback snapshots.
//
// q/k/v/g/b hold n_upd * n_seq_tokens steps per sequence, token-major (steps of one token are adjacent), and the decay of a
// token sits on its first update only (the caller zeroes the other g), the read q on its last one. The fused delta-net op
// counts snapshots per step, so the plain-op form chains one op call per kept token instead:
//   bulk   : the first n_seq_tokens - n_written + 1 tokens in ONE call (all steps chunked, as in prefill)
//   singles: each of the last n_written - 1 tokens in its own call, so the state after every kept token is a graph node
// The snapshot of group g (g tokens behind the head, group 0 = the head) is the state after token n_seq_tokens - 1 - g, written
// with the same cache layout the single-update path uses (ring rows or shift layout), so llama_memory_recurrent rolls back
// whole tokens. A later fused op (ggml_gdp_net, lane M5-GDP) replaces the chain: same inputs, same snapshot rows.
// UNCOMPILED.
ggml_tensor * llm_build_delta_net_base::build_recurrent_attn_upd(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        q,
        ggml_tensor *        k,
        ggml_tensor *        v,
        ggml_tensor *        g,
        ggml_tensor *        b,
        ggml_tensor *        s,
        int                  il,
        int64_t              n_upd) {
    GGML_ASSERT(n_upd >= 1);
    GGML_ASSERT(inp->tree_parent == nullptr && "delta-product layers have no tree recurrence");
    // a requested --gdn-replay is cleared for this arch at context init (llama-context.cpp) and the memory vetoes it
    // (n_embd_s_ingredient() == 0), so the snapshot layout below is the only one that can be allocated

    // LLAMA_M5_GDN_PLAIN=1: always the unfused chunking / autoregressive builders (test of the layout the fused op hides)
    const char * plain_env = getenv("LLAMA_M5_GDN_PLAIN"); // read per graph build, the test toggles it
    const bool plain_only = plain_env && plain_env[0] && strcmp(plain_env, "0") != 0;
    auto delta = [&](ggml_tensor * q_, ggml_tensor * k_, ggml_tensor * v_, ggml_tensor * g_, ggml_tensor * b_, ggml_tensor * s_) {
        if (!plain_only) {
            return build_delta_net(q_, k_, v_, g_, b_, s_, il);
        }
        return q_->ne[2] == 1 ? build_delta_net_autoregressive(q_, k_, v_, g_, b_, s_, il)
                              : build_delta_net_chunking(q_, k_, v_, g_, b_, s_, il);
    };
    // the chunking builder returns a permuted view of chunk-padded storage: only a contiguous tensor has the real
    // (S_v, H_v, steps, n_seqs) sequence stride that the callers index with
    auto contiguous = [&](ggml_tensor * x) { return ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x); };

    const auto   kv_head    = inp->head_eff(); // [HYDRA]
    const int64_t S_v          = s->ne[0];
    const int64_t H_v          = s->ne[2];
    const int64_t n_seqs       = s->ne[3];
    const int64_t n_steps      = q->ne[2];
    GGML_ASSERT(n_steps % n_upd == 0);
    const int64_t n_seq_tokens = n_steps / n_upd;
    const int64_t D            = hparams.n_embd_s(il);
    GGML_ASSERT(D == S_v * S_v * H_v);

    if (cparams.n_rs_seq == 0) {
        auto attn_out = delta(q, k, v, g, b, s);
        cb(attn_out.first,  "attn_output", il);
        cb(attn_out.second, "new_state", il);
        ggml_build_forward_expand(gf,
                ggml_cpy(ctx0, contiguous(attn_out.second),
                    ggml_view_2d(ctx0, ssm_states_all, D, n_seqs, ssm_states_all->nb[1],
                        kv_head * ggml_row_size(ssm_states_all->type, D))));
        return contiguous(attn_out.first);
    }

    const int64_t K         = (int64_t) cparams.n_rs_seq + 1;
    const int64_t n_written = inp->rs_wr != nullptr ? (int64_t) inp->n_written : std::min<int64_t>(n_seq_tokens, K);
    GGML_ASSERT(n_written >= 1 && n_written <= n_seq_tokens);

    // tokens [t0, t0 + nt) of every sequence, steps still token-major
    auto piece = [&](ggml_tensor * x, int64_t t0, int64_t nt) {
        ggml_tensor * view = ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], nt * n_upd, n_seqs,
                x->nb[1], x->nb[2], x->nb[3], (size_t) (t0 * n_upd) * x->nb[2]);
        return ggml_is_contiguous(view) ? view : ggml_cont(ctx0, view);
    };

    // fork: keep the same per-token delta calls. Place each state directly in its newest-first rollback row.
    const char * direct = getenv("LLAMA_NANO_DIRECT_RS");
    if (direct && strcmp(direct, "1") == 0 && n_seq_tokens > 1 && n_seq_tokens <= 8 && n_written == n_seq_tokens &&
            n_upd == 3 && !plain_only && cparams.fused_gdn_ch) {
        const uint32_t mem_size = inp->mctx->get_size();
        const bool f32 = ssm_states_all->type == GGML_TYPE_F32;
        std::vector<ggml_tensor *> older;
        if (!inp->rs_wr) {
            snapshot_shift_gather(ctx0, gf, inp, ssm_states_all, D, 0, mem_size, older);
        }

        ggml_tensor * state = s;
        ggml_tensor * output = nullptr;
        for (int64_t i = 0; i < n_written; ++i) {
            const int64_t group = n_written - 1 - i;
            auto step = delta(piece(q, i, 1), piece(k, i, 1), piece(v, i, 1), piece(g, i, 1), piece(b, i, 1), state);
            ggml_tensor * result = step.second->view_src;
            GGML_ASSERT(result && result->op == GGML_OP_GATED_DELTA_NET);
            // A lower-precision cache must never feed a rounded snapshot back into the next update.
            auto * src = f32 ? ggml_view_2d(ctx0, result, D, n_seqs, D*sizeof(float), step.second->view_offs)
                             : ggml_reshape_2d(ctx0, step.second, D, n_seqs);
            state = step.second;
            if (inp->rs_wr) {
                auto * rows = ggml_view_1d(ctx0, inp->rs_wr, n_seqs, group*n_seqs*sizeof(int32_t));
                auto * all = ggml_reshape_2d(ctx0, ssm_states_all, D, ssm_states_all->ne[1]);
                auto * written = ggml_set_rows(ctx0, all, src, rows);
                if (f32) {
                    result->op_params[4] |= GGML_GDN_FLAG_RING_FINAL;
                    if (group > 0) {
                        state = ggml_reshape_4d(ctx0, ggml_get_rows(ctx0, written, rows), S_v, S_v, H_v, n_seqs);
                    }
                }
                ggml_build_forward_expand(gf, written);
            } else {
                auto * dst = ggml_view_3d(ctx0, ssm_states_all, D, n_seqs, 1, ssm_states_all->nb[1],
                        mem_size*ssm_states_all->nb[1], (group*mem_size + kv_head)*ssm_states_all->nb[1]);
                auto * written = ggml_cpy(ctx0, src, dst);
                if (f32 && group > 0) {
                    state = ggml_reshape_4d(ctx0, written, S_v, S_v, H_v, n_seqs);
                }
                ggml_build_forward_expand(gf, written);
            }
            output = i == 0 ? ggml_pad(ctx0, step.first, 0, 0, n_steps - n_upd, 0)
                            : ggml_set_inplace(ctx0, output, step.first, output->nb[1], output->nb[2], output->nb[3], i*n_upd*output->nb[2]);
            ggml_build_forward_expand(gf, output);
        }
        if (!inp->rs_wr) {
            snapshot_shift_write(ctx0, gf, inp, ssm_states_all, D, n_seq_tokens, kv_head, mem_size, older);
        }
        cb(output, "attn_output", il);
        return output;
    }

    std::vector<ggml_tensor *> outs;
    std::vector<ggml_tensor *> states; // state after each piece, oldest first
    ggml_tensor * state = s;
    int64_t t0 = 0;
    for (int64_t i = 0; i < n_written; ++i) {
        const int64_t nt = i == 0 ? n_seq_tokens - n_written + 1 : 1;
        auto res_p = delta(piece(q, t0, nt), piece(k, t0, nt), piece(v, t0, nt),
                piece(g, t0, nt), piece(b, t0, nt), state);
        outs.push_back(contiguous(res_p.first));
        state = contiguous(res_p.second);
        states.push_back(state);
        t0 += nt;
    }
    GGML_ASSERT(t0 == n_seq_tokens);

    ggml_tensor * output = outs[0];
    for (size_t i = 1; i < outs.size(); ++i) {
        output = ggml_concat(ctx0, output, outs[i], 2);
    }
    cb(output, "attn_output", il);

    // group g = the state g tokens behind the head
    ggml_tensor * snaps = nullptr;
    for (int64_t gi = 0; gi < n_written; ++gi) {
        ggml_tensor * st = ggml_reshape_3d(ctx0, states[n_written - 1 - gi], D, n_seqs, 1);
        snaps = snaps ? ggml_concat(ctx0, snaps, st, 2) : st;
    }
    cb(snaps, "new_state_snapshots", il);

    write_state_snapshots(inp, ssm_states_all, snaps, n_seq_tokens, il);
    return output;
}

void llm_build_delta_net_base::write_state_snapshots(
        llm_graph_input_rs * inp,
        ggml_tensor *        ssm_states_all,
        ggml_tensor *        snaps,
        int64_t              n_seq_tokens,
        int                  il) {
    const auto     kv_head  = inp->head_eff();
    const uint32_t mem_size = inp->mctx->get_size();
    const int64_t  D         = snaps->ne[0];
    const int64_t  n_seqs    = snaps->ne[1];
    const int64_t  n_written = snaps->ne[2];
    GGML_ASSERT(D == (int64_t) hparams.n_embd_s(il));
    const size_t row_size = ggml_row_size(ssm_states_all->type, D);

    if (inp->rs_wr != nullptr) {
        // [TAG_RECURRENT_ROLLBACK_RING] snapshot slot g -> cache row inp->rs_wr[g * n_seqs + s]
        ggml_tensor * src   = ggml_reshape_2d(ctx0, snaps, D, n_seqs * n_written);
        ggml_tensor * all2d = ggml_reshape_2d(ctx0, ssm_states_all, D, ssm_states_all->ne[1]);
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, all2d, src, inp->rs_wr));
        return;
    }

    // the older groups move back by n_seq_tokens (snapshot_shift_gather; no-op for n >= K and under rs_shift_skip)
    std::vector<ggml_tensor *> older;
    snapshot_shift_gather(ctx0, gf, inp, ssm_states_all, D, 0, mem_size, older);

    ggml_tensor * dst = ggml_view_3d(ctx0, ssm_states_all, D, n_seqs, n_written,
            ssm_states_all->nb[1], (size_t) mem_size * row_size, (size_t) kv_head * row_size);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, snaps, dst));

    snapshot_shift_write(ctx0, gf, inp, ssm_states_all, D, n_seq_tokens, kv_head, mem_size, older);
}
