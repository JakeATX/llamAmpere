// INKNVFP4K Q8TC: host side (see q8tc-kern.cuh)
#include "q8tc.cuh"
#include "q8p.cuh"
#include "q8tc-db.cuh"
#include "q8tc-sk.cuh"
#include "q8tc-wide.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "q8tc-kern.cuh"
#endif

#include <atomic>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <vector>

#define Q8TC_MAX_ROWS 16384

int ggml_cuda_q8tc_mode() {
    // off unless set: the per-arch defaults table sets GGML_CUDA_Q8TC (0.7.5 Inkling: 2 = hi/lo; E21 ub5 KLD -4.4e-5)
    static const int m = [] { const char * e = getenv("GGML_CUDA_Q8TC"); const int v = e ? atoi(e) : 0; return v == 1 || v == 2 ? v : 0; }();
    return m;
}

int ggml_cuda_q8tc_min_t() {
    static const int m = [] { const char * e = getenv("GGML_CUDA_Q8TC_MINT"); const int v = e ? atoi(e) : 4; return v < 2 ? 2 : v; }();
    return m;
}

// Q8TC-PT: GGML_CUDA_Q8TC_M1 = comma list of "<kind><first>-<last>" (layer from the weight name blk.N.) that run mode 1
// while GGML_CUDA_Q8TC=2; a kind alone = all layers. The Inkling defaults table sets "g"; GGML_CUDA_Q8TC_M1=0 (any value
// with no valid entry) keeps every tensor on mode 2. Kinds:
//   g = grouped launch (INKGLUE verify-width group; unchanged, the gated default)
//   o = weight role attention output of the main model (role tag set by the model loader, any launch, any T)
//   q = weight role attention QKV of the main model, f = weight role FFN of the main model, d = drafter-model FFN
// Role kinds never match an untagged weight; before the role tag, o meant "any ungrouped launch" (review q8tc-pt-o F1).
static bool q8tc_kind_ok(char k) { return k == 'g' || k == 'o' || k == 'q' || k == 'f' || k == 'd'; }
struct q8tc_sel { char kind; int lo, hi; };
static const std::vector<q8tc_sel> & q8tc_m1_sel() {
    static const std::vector<q8tc_sel> v = [] {
        std::vector<q8tc_sel> r;
        const char * e = getenv("GGML_CUDA_Q8TC_M1");
        if (!e || !*e) {
            return r;
        }
        for (const char * p = e; *p; ) {
            while (*p == ',' || *p == ' ' || *p == '\t') { ++p; }
            if (!*p) { break; }
            const char * tok = p;
            q8tc_sel s{*p++, 0, 1 << 30};
            if (*p >= '0' && *p <= '9') {
                char * q = nullptr;
                s.lo = s.hi = (int) strtol(p, &q, 10);
                p = q;
                if (*p == '-') { const char * h = p + 1; s.hi = (int) strtol(h, &q, 10); s.hi = q == h ? 1 << 30 : s.hi; p = q; }   // "g5-" = 5..last
            }
            while (*p == ' ' || *p == '\t') { ++p; }
            if (q8tc_kind_ok(s.kind) && s.lo <= s.hi && (*p == '\0' || *p == ',')) {
                r.push_back(s);
            } else {
                GGML_LOG_WARN("q8tc: ignoring bad GGML_CUDA_Q8TC_M1 token near '%s'\n", tok);
                while (*p && *p != ',') { ++p; }
            }
            if (*p == ',') { ++p; }
        }
        if (r.empty()) {
            GGML_LOG_WARN("q8tc: GGML_CUDA_Q8TC_M1='%s' parsed 0 valid selectors (expected g/o/q/f/d[lo[-hi]])\n", e);
        }
        return r;
    }();
    return v;
}

static int q8tc_tensor_mode(int mode, const ggml_tensor * w, bool group) {
    const auto & sel = q8tc_m1_sel();
    if (sel.empty() || w == nullptr) {
        return mode;
    }
    if (mode != 2) {
        static const bool warned = [&] {
            GGML_LOG_WARN("q8tc: GGML_CUDA_Q8TC_M1 is set but GGML_CUDA_Q8TC=%d (requires 2); ignored\n", mode);
            return true;
        }();
        GGML_UNUSED(warned);
        return mode;
    }
    int il = -1;
    if (strncmp(w->name, "blk.", 4) == 0 && w->name[4] >= '0' && w->name[4] <= '9') { il = atoi(w->name + 4); }
    const ggml_weight_role role  = ggml_get_weight_role(w);
    const bool             draft = ggml_weight_role_is_draft(w);
    char rkind = 0;   // the role kind of this weight
    if (draft) {
        rkind = role == GGML_WEIGHT_ROLE_FFN ? 'd' : 0;
    } else if (role == GGML_WEIGHT_ROLE_ATTN_OUT) {
        rkind = 'o';
    } else if (role == GGML_WEIGHT_ROLE_ATTN_QKV) {
        rkind = 'q';
    } else if (role == GGML_WEIGHT_ROLE_FFN) {
        rkind = 'f';
    }
    for (const q8tc_sel & s : sel) {
        if (il < s.lo || il > s.hi) { continue; }
        if (s.kind == 'g' ? group : (rkind != 0 && s.kind == rkind)) { return 1; }
    }
    return mode;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

// tuned on a 3090 (300 W) at the NQ shapes: K = 2304 (9 chunks) -> 3 warps, 4 CTAs/SM; K = 3072 (12 chunks) -> 6 warps, 2 CTAs/SM
// GGML_CUDA_Q8TC_IA=1 (Q8TC-HLF): mode 2 sums its hi / lo and k-step mmas in independent accumulators (no dependent
// mma chain; closer to the f32 path, not bit-exact vs IA=0). Default 0 until gated.
bool ggml_cuda_q8tc_ia() {
    static const bool p = [] { const char * e = getenv("GGML_CUDA_Q8TC_IA"); return e && atoi(e) == 1; }();
    return p;
}

// GGML_CUDA_Q8TC_PIPE=1 (Q8TC-HLF PIPE): double-buffered chunk copies, same arithmetic (bit-exact); measured slower
// (+5..+22%), default off. Not combined with IA (IA wins when both are set).
bool ggml_cuda_q8tc_pipe() {
    static const bool p = [] { const char * e = getenv("GGML_CUDA_Q8TC_PIPE"); return e && atoi(e) == 1; }();
    return p;
}

template <int NW, bool HILO, int MINB>
static void q8tc_launch(const q8a16_args & a, int T, int nb, cudaStream_t st) {
    if (ggml_cuda_q8tc_pipe() && !(HILO && ggml_cuda_q8tc_ia())) {
        const size_t sm = 2*NW*16*68*sizeof(uint32_t);   // 52 KB at NW = 6: over the 48 KB default
        static bool raised[GGML_CUDA_MAX_DEVICES] = {false};   // per device, like mmq
        const int id = ggml_cuda_get_device();
        if (!raised[id]) {
            CUDA_CHECK(cudaFuncSetAttribute(k_q8tc3<NW, HILO, MINB, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm));
            raised[id] = true;
        }
        k_q8tc3<NW, HILO, MINB, false, true><<<a.blk_end[a.n - 1], 32*NW, sm, st>>>(a, nb, T);
        return;
    }
    if constexpr (HILO) {
        if (ggml_cuda_q8tc_ia()) {
            k_q8tc3<NW, HILO, MINB, true><<<a.blk_end[a.n - 1], 32*NW, NW*16*68*sizeof(uint32_t), st>>>(a, nb, T);
            return;
        }
    }
    k_q8tc3<NW, HILO, MINB><<<a.blk_end[a.n - 1], 32*NW, NW*16*68*sizeof(uint32_t), st>>>(a, nb, T);
}

int ggml_cuda_q8tc_prep(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, const ggml_tensor * w, bool group) {
    const int base_mode = ggml_cuda_q8tc_mode();
    const int mode = q8tc_tensor_mode(base_mode, w, group);
    // IA acts on mode-2 launches only. With GGML_CUDA_Q8TC_M1 (the Inkling table sets "g") the selected launches run
    // mode 1 under a mode-2 base while the rest keep mode 2 + IA: warn "inactive" only when the base mode is not 2,
    // and print the IA engage line at the first launch that really runs mode 2 with IA (below).
    if (base_mode != 2 && ggml_cuda_q8tc_ia()) {
        static std::atomic<bool> warned_ia{false};
        if (!warned_ia.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_WARN("[Q8TC] GGML_CUDA_Q8TC_IA=1 requires GGML_CUDA_Q8TC=2 (got %d); IA inactive\n", base_mode);
        }
    }
    if (mode == 0 || T < ggml_cuda_q8tc_min_t() || T > 8 || nb < 8 || nb % 8 != 0 || a.ids != nullptr || a.n < 1 ||
            !ampere_mma_available(ggml_cuda_info().devices[ctx.device].cc)) { // compiled sm_80+ code, not only the card
        return 0;
    }
    for (int k = 0; k < a.n; ++k) {
        // 16-byte aligned rows (cp.async chunks), float4 activation reads, no head-sized members
        if (a.srow[k] % 16 != 0 || (uintptr_t) a.vx[k] % 16 != 0 || (uintptr_t) a.x[k] % 16 != 0 || a.sx[k] % 4 != 0 ||
                a.nrows[k] < 1 || a.nrows[k] > Q8TC_MAX_ROWS) {
            return 0;
        }
    }
    if (base_mode == 2 && mode == 1) {
        // one line per (group, role, draft) class, so a test can prove which roles switched to mode 1
        static std::atomic<uint32_t> seen{0};
        const int role = w ? (int) ggml_get_weight_role(w) : 0;
        const int drf  = w ? (int) ggml_weight_role_is_draft(w) : 0;
        const uint32_t bit = 1u << ((group ? 16 : 0) + (drf ? 8 : 0) + (role & 7));
        if ((seen.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
            GGML_LOG_WARN("q8tc: GGML_CUDA_Q8TC_M1 ENGAGED (first switched launch of class group=%d role=%d draft=%d: %s, T=%d, n=%d)\n",
                    (int) group, role, drf, w ? w->name : "?", T, a.n);
        }
    }
    uint32_t blk = 0;
    for (int k = 0; k < a.n; ++k) {
        blk += (uint32_t) ((a.nrows[k] + 15) / 16);
        a.blk_end[k] = blk;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("[Q8TC] engaged (mode=%d, ia=%d, min_t=%d, T=%d, nb=%d)\n",
                mode, (mode == 2 && ggml_cuda_q8tc_ia()) ? 1 : 0, ggml_cuda_q8tc_min_t(), T, nb);
    }
    if (mode == 2 && ggml_cuda_q8tc_ia()) {
        static std::atomic<bool> logged_ia{false};
        if (!logged_ia.exchange(true, std::memory_order_relaxed)) {
            GGML_LOG_INFO("[Q8TC] IA ENGAGED (first mode-2 IA launch: %s, group=%d, T=%d, n=%d)\n",
                    w ? w->name : "?", (int) group, T, a.n);
        }
    }
    return mode;
}

bool ggml_cuda_q8tc_try(ggml_backend_cuda_context & ctx, q8a16_args & a, int T, int nb, const ggml_tensor * w, bool group) {
    if (w && ggml_cuda_q8p_touches(w)) {
        return false;
    }
    // [INK180] opt-in evict-hint kernel (GGML_CUDA_Q8TC_DB=1, default off), on this tensor's Q8TC mode (Q8TC_M1 kept)
    if (ggml_cuda_q8tc_db_try(ctx, a, T, nb, q8tc_tensor_mode(ggml_cuda_q8tc_mode(), w, group))) {
        ctx.fusion_stats.verify_q8tc++;
        return true;
    }
    if (ggml_cuda_q8tc_sk_try(ctx, a, T, nb, w, group)) {
        ctx.fusion_stats.verify_q8tc_sk++;
        return true;
    }
    const int mode = ggml_cuda_q8tc_prep(ctx, a, T, nb, w, group);
    if (mode == 0) {
        return false;
    }
    cudaStream_t st = ctx.stream();
    const bool few = nb/8 <= 9;
    if (mode == 1) {
        few ? q8tc_launch<3, false, 4>(a, T, nb, st) : q8tc_launch<6, false, 2>(a, T, nb, st);
    } else {
        few ? q8tc_launch<3, true, 4>(a, T, nb, st) : q8tc_launch<6, true, 2>(a, T, nb, st);
    }
    CUDA_CHECK(cudaGetLastError());
    ctx.fusion_stats.verify_q8tc++;
    return true;
}

// Q8TC-MU: GGML_CUDA_Q8TC_MU=1 (default off) runs a plain Q8_0 x f32 mul_mat of 9..32 columns (multi-slot draft verify)
// as ceil(T/8) Q8TC launches of near-equal column slices (4..8 columns each), instead of an MMQ tile over q8_1 activations.
static bool q8tc_mu() {
    static const bool p = [] { const char * e = getenv("GGML_CUDA_Q8TC_MU"); return e && atoi(e) == 1; }();
    return p;
}

static bool q8tc_wide_shape_ok(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    if (src0->type != GGML_TYPE_Q8_0 || ggml_cuda_q8p_touches(src0)) {
        return false;
    }
    const int64_t T = src1->ne[1];
    return T >= 9 && T <= 32 && src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
        src0->nb[0] == ggml_type_size(GGML_TYPE_Q8_0) && src0->ne[0] >= 8*QK8_0 && src0->ne[0] % (8*QK8_0) == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src0->nb[1] == (size_t) (src0->ne[0]/QK8_0)*sizeof(block_q8_0) &&
        src0->ne[1] >= 1 && src0->ne[1] <= Q8TC_MAX_ROWS &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 && src1->ne[0] == src0->ne[0] &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[0] == src0->ne[1] && dst->ne[1] == T && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && dst->nb[1] % sizeof(float) == 0 &&
        src0->data && src1->data && (uintptr_t) src0->data % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
        ampere_mma_available(cc);
}

bool ggml_cuda_q8tc_wide_takes(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, int cc) {
    // [MUSPEED Q8TC-W32] GGML_CUDA_Q8TC_W32=1 takes the same products as one launch (q8tc-wide.cu)
    const bool w32 = ggml_cuda_q8tc_w32_on() && !ggml_cuda_q8tc_ia() && !ggml_cuda_q8tc_pipe();
    const bool mu  = q8tc_mu();
    if (!(mu || w32) || ggml_cuda_q8tc_mode() == 0 || !q8tc_wide_shape_ok(src0, src1, dst, cc)) {
        return false;
    }
    if (w32 && 8 >= ggml_cuda_q8tc_min_t()) {
        return true;
    }
    if (!mu) {
        return false;
    }
    const int64_t T = src1->ne[1];
    const int ns = (int) ((T + 7)/8);
    // slices differ only in the column offset (sx % 4 == 0 keeps x 16-byte aligned), so the narrowest one is the only
    // extra condition: when it is below MINT nothing is launched and the MMQ route runs the whole product
    return (int) (T/ns) >= ggml_cuda_q8tc_min_t();
}

bool ggml_cuda_q8tc_w32_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!ggml_cuda_q8tc_w32_on()) {
        return false;
    }
    if (ggml_cuda_q8tc_mode() == 0) {
        if (src0->type == GGML_TYPE_Q8_0 && src1->ne[1] >= 9 && src1->ne[1] <= 32) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_WARN("%s: [Q8TC-W32] GGML_CUDA_Q8TC_W32=1 ignored because GGML_CUDA_Q8TC is 0 (set GGML_CUDA_Q8TC=2 to engage)\n", __func__);
            }
        }
        return false;
    }
    if (ggml_cuda_q8tc_ia() || ggml_cuda_q8tc_pipe()) {
        if (src0->type == GGML_TYPE_Q8_0 && src1->ne[1] >= 9 && src1->ne[1] <= 32) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_WARN("%s: [Q8TC-W32] GGML_CUDA_Q8TC_W32=1 ignored because GGML_CUDA_Q8TC_IA or GGML_CUDA_Q8TC_PIPE is 1\n", __func__);
            }
        }
        return false;
    }
    if (!q8tc_wide_shape_ok(src0, src1, dst, ggml_cuda_info().devices[ctx.device].cc) || 8 < ggml_cuda_q8tc_min_t()) {
        return false;
    }
    const int64_t T = src1->ne[1];
    q8a16_args a{};
    a.n = 1;
    a.vx[0] = (const char *) src0->data;
    a.x[0] = (const float *) src1->data;
    a.dst[0] = (float *) dst->data;
    a.srow[0] = (int64_t) src0->nb[1];
    a.nrows[0] = (int) src0->ne[1];
    a.sx[0] = (int64_t) (src1->nb[1]/sizeof(float));
    a.sd[0] = (int64_t) (dst->nb[1]/sizeof(float));
    return ggml_cuda_q8tc_w32_try(ctx, a, (int) T, (int) (src0->ne[0]/QK8_0), src0, false);
}

bool ggml_cuda_q8tc_wide(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (!q8tc_mu()) {
        return false;
    }
    if (ggml_cuda_q8tc_mode() == 0) {
        if (src0->type == GGML_TYPE_Q8_0 && src1->ne[1] >= 9 && src1->ne[1] <= 32) {
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true, std::memory_order_relaxed)) {
                GGML_LOG_WARN("%s: [Q8TC-MU] GGML_CUDA_Q8TC_MU=1 ignored because GGML_CUDA_Q8TC is 0 (set GGML_CUDA_Q8TC=2 to engage)\n", __func__);
            }
        }
        return false;
    }
    if (!q8tc_wide_shape_ok(src0, src1, dst, ggml_cuda_info().devices[ctx.device].cc)) {
        return false;
    }
    const int64_t T = src1->ne[1];
    const int ns = (int) ((T + 7)/8);
    if ((int) (T/ns) < ggml_cuda_q8tc_min_t()) {
        return false;
    }
    const int64_t sx = (int64_t) (src1->nb[1]/sizeof(float)), sd = (int64_t) (dst->nb[1]/sizeof(float));
    const int nb = (int) (src0->ne[0]/QK8_0);
    for (int s = 0, c0 = 0; s < ns; ++s) {
        const int w = (int) (T/ns) + (s < T % ns ? 1 : 0);
        q8a16_args a{};
        a.n = 1;
        a.vx[0] = (const char *) src0->data;
        a.x[0] = (const float *) src1->data + c0*sx;
        a.dst[0] = (float *) dst->data + c0*sd;
        a.srow[0] = (int64_t) src0->nb[1];
        a.nrows[0] = (int) src0->ne[1];
        a.sx[0] = sx;
        a.sd[0] = sd;
        if (!ggml_cuda_q8tc_try(ctx, a, w, nb, src0, false)) {
            GGML_ASSERT(s == 0 && "q8tc wide: a later slice was refused after the first was taken");
            return false;
        }
        c0 += w;
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("%s: [Q8TC-MU] engaged (mode=%d, T=%lld -> %d slices, M=%lld, K=%lld)\n",
                      __func__, ggml_cuda_q8tc_mode(), (long long) T, ns, (long long) src0->ne[1], (long long) src0->ne[0]);
    }
    return true;
}

#else

bool ggml_cuda_q8tc_try(ggml_backend_cuda_context &, q8a16_args &, int, int, const ggml_tensor *, bool) { return false; }
bool ggml_cuda_q8tc_wide_takes(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) { return false; }
bool ggml_cuda_q8tc_wide(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_q8tc_w32_mul_mat(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) { return false; }
bool ggml_cuda_q8tc_ia() { return false; }
bool ggml_cuda_q8tc_pipe() { return false; }
int ggml_cuda_q8tc_prep(ggml_backend_cuda_context &, q8a16_args &, int, int, const ggml_tensor *, bool) { return 0; }

#endif
