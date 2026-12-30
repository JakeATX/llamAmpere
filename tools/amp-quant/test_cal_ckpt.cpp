// llama-amp-cal checkpoint / resume tests (CPU only, tiny 4-expert top-2 model, byte-level tokenizer). Kill = a forked child that _Exit(137)s right
// after its Nth checkpoint (AMP_CAL_TEST_DIE_AFTER_CKPT), i.e. what a SIGKILL between two checkpoints leaves behind.
#include "amp_cal_engine.h"
#include "amp_cal_format.h"
#include "amp_cal_ckpt.h"
#include "amp_hessdown.h"
#include "amp_portability.h"

#include "common.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <type_traits>
#include <vector>
#ifndef _WIN32
#  include <csignal>
#  include <spawn.h>
#  include <sys/wait.h>
#  include <unistd.h>
#endif

namespace fs = std::filesystem;
static int g_failures = 0;
static void test_setenv(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v);
#else
    setenv(k, v, 1);
#endif
}
static void test_unsetenv(const char * k) {
#ifdef _WIN32
    _putenv_s(k, "");
#else
    unsetenv(k);
#endif
}
static bool g_ladder_had = false, g_rel_had = false;
static std::string g_ladder_old, g_rel_old;
#define CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, msg); ++g_failures; } } while (0)

static void make_model(const fs::path & f_moe) {
    const int64_t D = 1024, M_q = 2048, M_kv = 128, FF = 1024, E = 4, V = 260;
    {
        ggml_init_params mp = { 160u * 1024u * 1024u, nullptr, false };
        ggml_context * ctx = ggml_init(mp);
        std::mt19937 rng(20261218u);
        std::normal_distribution<float> nd(0.0f, 0.04f);
        auto mk = [&](const char * nm, int64_t n0, int64_t n1, int64_t n2) {
            ggml_tensor * t = (n2 > 1) ? ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2)
                                       : ((n1 > 1) ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0));
            ggml_set_name(t, nm);
            float * p = reinterpret_cast<float *>(t->data);
            for (int64_t i = 0; i < ggml_nelements(t); ++i) p[i] = (n1 == 1 && n2 == 1) ? 1.0f : nd(rng);
            return t;
        };
        gguf_context * gf = gguf_init_empty();
        gguf_set_val_str(gf, "general.architecture", "qwen3moe");
        gguf_set_val_u32(gf, "general.file_type", LLAMA_FTYPE_ALL_F32);
        gguf_set_val_str(gf, "tokenizer.ggml.model", "llama");
        gguf_set_val_u32(gf, "qwen3moe.context_length", 512u);
        gguf_set_val_u32(gf, "qwen3moe.embedding_length", (uint32_t) D);
        gguf_set_val_u32(gf, "qwen3moe.feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "qwen3moe.expert_feed_forward_length", (uint32_t) FF);
        gguf_set_val_u32(gf, "qwen3moe.block_count", 1u);
        gguf_set_val_u32(gf, "qwen3moe.attention.head_count", 32u);
        gguf_set_val_u32(gf, "qwen3moe.attention.head_count_kv", 2u);
        gguf_set_val_u32(gf, "qwen3moe.attention.key_length", 64u);
        gguf_set_val_u32(gf, "qwen3moe.attention.value_length", 64u);
        gguf_set_val_u32(gf, "qwen3moe.rope.dimension_count", 64u);
        gguf_set_val_f32(gf, "qwen3moe.attention.layer_norm_rms_epsilon", 1e-5f);
        gguf_set_val_u32(gf, "qwen3moe.expert_count", (uint32_t) E);
        gguf_set_val_u32(gf, "qwen3moe.expert_used_count", 2u);
        std::vector<std::string> toks = { "<unk>", "<s>", "</s>", "<|endoftext|>" };
        std::vector<int32_t> ttypes = { 2, 3, 3, 3 };
        for (int b = 0; b < 256; ++b) { char bn[16]; std::snprintf(bn, sizeof(bn), "<0x%02X>", b); toks.emplace_back(bn); ttypes.push_back(6); }
        std::vector<const char *> tc; for (const auto & x : toks) tc.push_back(x.c_str());
        std::vector<float> tscores(toks.size(), 0.0f);
        gguf_set_arr_str(gf, "tokenizer.ggml.tokens", tc.data(), tc.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, ttypes.data(), ttypes.size());
        gguf_set_arr_data(gf, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, tscores.data(), tscores.size());
        gguf_set_val_u32(gf, "tokenizer.ggml.unknown_token_id", 0u);
        gguf_set_val_u32(gf, "tokenizer.ggml.bos_token_id", 1u);
        gguf_set_val_u32(gf, "tokenizer.ggml.eos_token_id", 2u);
        gguf_set_val_bool(gf, "tokenizer.ggml.add_bos_token", true);
        gguf_add_tensor(gf, mk("token_embd.weight", D, V, 1));
        gguf_add_tensor(gf, mk("output_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("output.weight", D, V, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q.weight", D, M_q, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_k.weight", D, M_kv, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_v.weight", D, M_kv, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_output.weight", M_q, D, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_q_norm.weight", 64, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.attn_k_norm.weight", 64, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_norm.weight", D, 1, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate_inp.weight", D, E, 1));
        gguf_add_tensor(gf, mk("blk.0.ffn_gate_exps.weight", D, FF, E));
        gguf_add_tensor(gf, mk("blk.0.ffn_up_exps.weight", D, FF, E));
        gguf_add_tensor(gf, mk("blk.0.ffn_down_exps.weight", FF, D, E));
        gguf_write_to_file(gf, f_moe.string().c_str(), false);
        gguf_free(gf); ggml_free(ctx);
    }
}

static void make_text(const fs::path & f, int ndocs, int salt) {
    std::ofstream o(f, std::ios::binary | std::ios::trunc);
    for (int r = 0; r < ndocs; ++r) o << "document " << salt << " alpha sequence " << r << " verifying token parity " << (r * 31 % 97) << "<|endoftext|>second segment " << (r * 7) << "\n\n\n";
}

static amp::AmpCalOptions base_opts(const fs::path & model, const fs::path & txt, const fs::path & out) {
    amp::AmpCalOptions co;
    co.model_path = model.string(); co.out_path = out.string(); co.calib_text_path = txt.string();
    co.n_tokens = 2400; co.chunk_size = 64; co.legacy_mix = true; co.run_probe = false; co.cpu_only = true; co.n_threads = 2;
    co.ckpt_every_tokens = 300; co.ckpt_every_sec = 0.0;
    return co;
}

// ---- evidence comparator (the acceptance gate itself must not be able to pass invalid results) ----
// Integers, structure and metadata: exact. Floating point: every value must be FINITE; equal values (+0 == -0) are identical; any other difference
// is measured as a relative error that the caller bounds. Bytes that differ with equal values (signed zero) are only counted.
struct CmpAcc { bool ok = true; double max_rel = 0.0; bool value_identical = true; size_t byte_only = 0; std::string why; };
static void cmp_fail(CmpAcc & c, const std::string & w) { if (c.ok) c.why = w; c.ok = false; }
template <typename T>
static void cmp_vec(CmpAcc & c, const char * what, const std::vector<T> & x, const std::vector<T> & y) {
    if (x.size() != y.size()) { cmp_fail(c, std::string(what) + ": size " + std::to_string(x.size()) + " vs " + std::to_string(y.size())); return; }
    for (size_t i = 0; i < x.size(); ++i) {
        if constexpr (std::is_integral<T>::value) {
            if (x[i] != y[i]) { cmp_fail(c, std::string(what) + "[" + std::to_string(i) + "]: " + std::to_string((unsigned long long) x[i]) + " vs " + std::to_string((unsigned long long) y[i])); c.value_identical = false; return; }
        } else {
            const double p = (double) x[i], q = (double) y[i];
            if (!std::isfinite(p) || !std::isfinite(q)) { cmp_fail(c, std::string(what) + "[" + std::to_string(i) + "]: non-finite value (" + std::to_string(p) + " vs " + std::to_string(q) + ")"); c.value_identical = false; return; }
            if (p != q) { c.value_identical = false; c.max_rel = std::max(c.max_rel, std::fabs(p - q) / std::max(1e-30, std::max(std::fabs(p), std::fabs(q)))); }
            else if (std::memcmp(&x[i], &y[i], sizeof(T)) != 0) ++c.byte_only;
        }
    }
}
static void cmp_scalar(CmpAcc & c, const char * what, double p, double q) {
    if (!std::isfinite(p) || !std::isfinite(q)) { cmp_fail(c, std::string(what) + ": non-finite"); c.value_identical = false; return; }
    if (p != q) { c.value_identical = false; c.max_rel = std::max(c.max_rel, std::fabs(p - q) / std::max(1e-30, std::max(std::fabs(p), std::fabs(q)))); }
}
static void compare_groups(CmpAcc & c, const amp::AmpHessGroupData & a, const amp::AmpHessGroupData & b) {
    if (a.group_id != b.group_id || a.rep_name != b.rep_name || a.K != b.K || a.n_experts != b.n_experts || a.kind != b.kind) { cmp_fail(c, "group identity/shape differs for '" + a.rep_name + "'"); c.value_identical = false; return; }
    if (a.has_gate_mass != b.has_gate_mass || a.raw_counts_substituted != b.raw_counts_substituted) cmp_fail(c, "gate-mass flags differ for '" + a.rep_name + "'");
    cmp_scalar(c, "shared_ntok", a.shared_ntok, b.shared_ntok);
    cmp_vec(c, "shared_triu_f32", a.shared_triu_f32, b.shared_triu_f32); cmp_vec(c, "diag_f64", a.diag_f64, b.diag_f64);
    cmp_vec(c, "expert_counts", a.expert_counts, b.expert_counts); cmp_vec(c, "raw_expert_counts", a.raw_expert_counts, b.raw_expert_counts);
    cmp_vec(c, "subset_ids", a.subset_ids, b.subset_ids);
    cmp_vec(c, "expert_triu_f32", a.expert_triu_f32, b.expert_triu_f32); cmp_vec(c, "gate_sum", a.gate_sum, b.gate_sum); cmp_vec(c, "gate_sq", a.gate_sq, b.gate_sq);
}

// Comparison of two .ampcal files; returns false on any structural, integer or non-finite mismatch (reason on stderr).
static bool compare_cal(const std::string & a, const std::string & b, bool & bit_identical, double & max_rel) {
    amp::AmpCalReader ra, rb; std::string e;
    if (!ra.open(a, &e) || !rb.open(b, &e)) { fprintf(stderr, "open: %s\n", e.c_str()); return false; }
    CmpAcc c;
    const auto & ma = ra.meta(); const auto & mb = rb.meta();
    if (ma.n_tokens_cal != mb.n_tokens_cal || ma.n_chunks != mb.n_chunks || ma.degraded != mb.degraded || ma.arch != mb.arch || ma.n_layers != mb.n_layers ||
        ma.hess_toc.size() != mb.hess_toc.size() || ma.probes.size() != mb.probes.size() || ma.topology.tensors.size() != mb.topology.tensors.size()) cmp_fail(c, "metadata differs (tokens/chunks/degraded/arch/layers/group, probe or tensor counts)");
    for (size_t i = 0; c.ok && i < ma.probes.size(); ++i) {
        if (ma.probes[i].tensor_name != mb.probes[i].tensor_name || ma.probes[i].layer_idx != mb.probes[i].layer_idx || ma.probes[i].probe_tokens != mb.probes[i].probe_tokens) cmp_fail(c, "probe record " + std::to_string(i) + " identity differs");
        else { cmp_scalar(c, "probe delta_kld", ma.probes[i].delta_kld, mb.probes[i].delta_kld); cmp_scalar(c, "probe_rel_mse", ma.probes[i].probe_rel_mse, mb.probes[i].probe_rel_mse);
               if (ma.probes[i].is_measured != mb.probes[i].is_measured) cmp_fail(c, "probe is_measured differs"); }
    }
    for (size_t i = 0; c.ok && i < ma.topology.tensors.size(); ++i)
        {   const auto & ta = ma.topology.tensors[i]; const auto & tb = mb.topology.tensors[i];
            if (ta.name != tb.name || ta.hess_group_id != tb.hess_group_id || ta.ggml_type != tb.ggml_type || ta.layer_idx != tb.layer_idx || ta.role_flags != tb.role_flags || ta.is_moe_3d != tb.is_moe_3d ||
                std::memcmp(ta.ne, tb.ne, sizeof(ta.ne)) != 0) cmp_fail(c, "topology differs at tensor " + std::to_string(i)); }
    if (c.ok && (ma.topology.pis_groups.size() != mb.topology.pis_groups.size() || ma.topology.swiglu_triplets.size() != mb.topology.swiglu_triplets.size() || ma.topology.head_norm_folds.size() != mb.topology.head_norm_folds.size() ||
                 ma.model_sha256 != mb.model_sha256 || ma.ple_sha256 != mb.ple_sha256)) cmp_fail(c, "topology groups (PIS/SwiGLU/head folds) or model identity differ");
    for (size_t i = 0; c.ok && i < ma.hess_toc.size(); ++i) {
        amp::AmpHessGroupData ga, gb;
        if (!ra.load_hess_group(ma.hess_toc[i].group_id, ga, &e) || !rb.load_hess_group(ma.hess_toc[i].group_id, gb, &e)) { fprintf(stderr, "load group: %s\n", e.c_str()); return false; }
        compare_groups(c, ga, gb);
    }
    if (!c.ok) fprintf(stderr, "  COMPARE FAIL: %s\n", c.why.c_str());
    if (c.byte_only) fprintf(stderr, "  note: %zu element(s) equal in value but different in bytes (signed zero)\n", c.byte_only);
    bit_identical = c.ok && c.value_identical; max_rel = c.max_rel;
    return c.ok;
}

// Children are fresh processes (posix_spawn of this very binary in --child mode), never fork() of this process: after the first calibration here has
// run, this process holds ggml/OpenMP worker threads and a forked copy deadlocks on a futex (seen on the OFFLOAD box).
#ifndef _WIN32
extern char ** environ;
static std::string g_self;   // path of this executable
static pid_t spawn_child(const fs::path & model, const fs::path & txt, const fs::path & out, int64_t n_tokens, int64_t every, int die_after, const std::string & extra_env = std::string()) {
    const std::string nt = std::to_string((long long) n_tokens), ev = std::to_string((long long) every), da = std::to_string(die_after);
    std::vector<std::string> env_s;
    for (char ** e = environ; e && *e; ++e) if (std::strncmp(*e, "AMP_CAL_TEST_DIE_AFTER_CKPT=", 28) != 0) env_s.emplace_back(*e);
    if (die_after > 0) env_s.push_back("AMP_CAL_TEST_DIE_AFTER_CKPT=" + da);
    if (!extra_env.empty()) env_s.push_back(extra_env);
    std::vector<char *> envp; for (auto & e : env_s) envp.push_back(e.data()); envp.push_back(nullptr);
    std::vector<std::string> args = { g_self, "--child", model.string(), txt.string(), out.string(), nt, ev };
    std::vector<char *> argv; for (auto & a : args) argv.push_back(a.data()); argv.push_back(nullptr);
    fflush(stdout); fflush(stderr);
    pid_t pid = -1;
    if (posix_spawn(&pid, g_self.c_str(), nullptr, nullptr, argv.data(), envp.data()) != 0) return -1;
    return pid;
}
// Runs the calibration in a child that dies (exit 137) after its Nth checkpoint. Returns true when the child died that way.
static bool run_and_die(const fs::path & model, const fs::path & txt, const fs::path & out, int die_after) {
    const pid_t pid = spawn_child(model, txt, out, 2400, 300, die_after);
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid) return false;
    return WIFEXITED(st) && WEXITSTATUS(st) == 137;
}
#else
static bool run_and_die(const fs::path &, const fs::path &, const fs::path &, int) { return false; }
#endif

static uint64_t file_fingerprint(const fs::path & p) {
    std::ifstream f(p, std::ios::binary); uint64_t h = 1469598103934665603ull; char b[65536];
    while (f.read(b, sizeof(b)) || f.gcount() > 0) { for (std::streamsize i = 0; i < f.gcount(); ++i) h = (h ^ (uint8_t) b[i]) * 1099511628211ull; }
    return h;
}

int main(int argc, char ** argv) {
#ifndef _WIN32
    if (argc >= 7 && std::strcmp(argv[1], "--child") == 0) {   // child mode: one calibration, exit code 0 ok / 3 failed (137 = test hook death)
        auto co = base_opts(argv[2], argv[3], argv[4]);
        co.n_tokens = std::atoll(argv[5]); co.ckpt_every_tokens = std::atoll(argv[6]);
        if (const char * hs = std::getenv("AMP_CAL_TEST_HESSDOWN_SEL")) { co.hessdown_select_path = hs; }   // HESSDOWN kill/resume children
        const auto r = amp::amp_run_calibration(co);
        if (!r.ok) fprintf(stderr, "child failed: %s\n", r.error_msg.c_str());
        return r.ok ? 0 : 3;
    }
    {   char self[4096]; const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1); g_self = n > 0 ? std::string(self, (size_t) n) : std::string(argv[0]); }
#else
    (void) argc; (void) argv;
#endif
    printf("=== test-cal-ckpt ===\n");
    g_ladder_had = std::getenv("LLAMA_DEEPCTX_LADDER") != nullptr; if (g_ladder_had) g_ladder_old = std::getenv("LLAMA_DEEPCTX_LADDER");
    g_rel_had = std::getenv("LLAMA_MOE_CACHE_RELEASE_PROMPT") != nullptr; if (g_rel_had) g_rel_old = std::getenv("LLAMA_MOE_CACHE_RELEASE_PROMPT");
    std::random_device rd;
    const fs::path work = fs::temp_directory_path() / ("cal_ckpt_" + std::to_string(rd()) + "_" + std::to_string(rd()));
    fs::create_directories(work);
    const fs::path model = work / "tiny_moe.gguf", txt = work / "cal.txt", txt2 = work / "cal_other.txt";
    {   // the comparator must itself reject what it is supposed to reject
        amp::AmpHessGroupData g; g.group_id = 0; g.rep_name = "t"; g.K = 2; g.n_experts = 2; g.kind = amp::AMP_HESS_DIAG_ONLY;
        g.diag_f64 = { 1.0, 2.0, 3.0, 4.0 }; g.expert_counts = { 5, 6 }; g.raw_expert_counts = { 5, 6 }; g.shared_ntok = 11.0;
        const auto run = [&](const amp::AmpHessGroupData & h) { CmpAcc c; compare_groups(c, g, h); return c; };
        { CmpAcc c = run(g); CHECK(c.ok && c.value_identical, "comparator: equal groups pass"); }
        { auto h = g; h.diag_f64[0] = -0.0; auto g0 = g; g0.diag_f64[0] = 0.0; CmpAcc c; compare_groups(c, g0, h); CHECK(c.ok && c.value_identical && c.byte_only == 1, "comparator: signed zeros are equal values, counted as byte-only"); }
        { auto h = g; h.diag_f64[1] = std::nan(""); CmpAcc c = run(h); CHECK(!c.ok, "comparator: NaN is rejected"); auto g2 = h; CmpAcc c2; compare_groups(c2, h, g2); CHECK(!c2.ok, "comparator: identical NaNs are still rejected"); }
        { auto h = g; h.diag_f64[1] = INFINITY; CmpAcc c = run(h); CHECK(!c.ok, "comparator: infinity versus finite is rejected"); }
        { auto h = g; h.expert_counts[1] = 7; CmpAcc c = run(h); CHECK(!c.ok && !c.value_identical, "comparator: unequal integer counts are rejected"); }
        { auto h = g; h.rep_name = "u"; CmpAcc c = run(h); CHECK(!c.ok, "comparator: a different group name is rejected"); }
        { auto h = g; h.kind = amp::AMP_HESS_FULL_TRIU; CmpAcc c = run(h); CHECK(!c.ok, "comparator: a different group kind is rejected"); }
        { auto h = g; h.diag_f64[2] = 3.0000001; CmpAcc c = run(h); CHECK(c.ok && !c.value_identical && c.max_rel > 0 && c.max_rel < 1e-6, "comparator: a small float difference is measured, not hidden"); }
    }
    {   // per-expert Hessian diagonals drive the probe tilt (Nano's MOE_PER_EXPERT_FULL up-projections carry no separate diagonal)
        const int64_t K = 4, E = 3; const size_t tri = (size_t) (K * (K + 1) / 2);
        std::vector<float> t((size_t) E * tri, 0.0f);
        for (int64_t e = 0; e < E; ++e) { size_t off = 0; for (int64_t i = 0; i < K; ++i) { for (int64_t j = i; j < K; ++j) t[(size_t) e * tri + off + (size_t) (j - i)] = (float) (100 * e + 10 * i + j); off += (size_t) (K - i); } }
        const auto d = amp::amp_expert_diag_from_packed_triu_f32(t.data(), K, E);
        bool ok = d.size() == (size_t) (E * K);
        for (int64_t e = 0; ok && e < E; ++e) for (int64_t i = 0; i < K; ++i) if (d[(size_t) (e * K + i)] != (double) (100 * e + 11 * i)) ok = false;
        CHECK(ok, "expert diagonals are read from the packed upper triangles (row start i*K - i*(i-1)/2)");
        // the perturbation of an expert tensor must depend on its diagonal
        const int64_t Kc = 64, M = 4, Ec = 2; std::mt19937 rg(7); std::normal_distribution<float> nd(0.f, 0.05f);
        std::vector<float> w((size_t) (Kc * M * Ec)); for (auto & x : w) x = nd(rg);
        std::vector<uint8_t> clean(w.size() * sizeof(float)); std::memcpy(clean.data(), w.data(), clean.size());
        std::vector<double> da((size_t) (Ec * Kc), 1.0), db = da; for (int64_t c = 0; c < Kc; c += 2) db[(size_t) (Kc + c)] = 50.0;   // expert 1 differs
        std::vector<uint8_t> na, nb, nu;
        const bool a_ok = amp::amp_cal_perturb_raw_tensor(0, "blk.0.ffn_up_exps.weight", Kc, M, Ec, 1, clean, &da, 0.015, na);
        const bool b_ok = amp::amp_cal_perturb_raw_tensor(0, "blk.0.ffn_up_exps.weight", Kc, M, Ec, 1, clean, &db, 0.015, nb);
        const bool u_ok = amp::amp_cal_perturb_raw_tensor(0, "blk.0.ffn_up_exps.weight", Kc, M, Ec, 1, clean, nullptr, 0.015, nu);
        CHECK(a_ok && b_ok && u_ok && na != nb, "changing one expert's diagonal changes that tensor's perturbation");
        CHECK(a_ok && u_ok && na == nu, "an all-ones diagonal is the uniform tilt: identical to the no-diagonal perturbation (normalised tilt is exactly 1)");
        CHECK(b_ok && u_ok && nb != nu, "a non-uniform diagonal differs from the uniform fallback");
        { const size_t half = clean.size() / 2; CHECK(std::memcmp(na.data(), nb.data(), half) == 0 && std::memcmp(na.data() + half, nb.data() + half, half) != 0, "only the expert whose diagonal changed is perturbed differently"); }
    }
    {   // first-generation publication never overwrites a checkpoint that appeared meanwhile; later generations replace atomically
        const fs::path d = fs::temp_directory_path() / ("cal_ckpt_norepl_" + std::to_string((unsigned long long) std::random_device{}()));
        fs::create_directories(d);
        const std::string pth = (d / "x.ckpt").string();
        amp::CkptHeader h; h.cfg = "A"; h.arch = "t";
        std::string e; double secs = 0; uint64_t bytes = 0;
        CHECK(amp::ckpt_write(pth, h, {}, &secs, &bytes, &e, true), "no-replace publication succeeds when the path is free");
        const uint64_t f1 = file_fingerprint(pth);
        amp::CkptHeader h2; h2.cfg = "B"; h2.arch = "t";
        CHECK(!amp::ckpt_write(pth, h2, {}, &secs, &bytes, &e, true) && e.find("NOT overwritten") != std::string::npos && file_fingerprint(pth) == f1 && !fs::exists(pth + ".tmp"), "no-replace publication refuses to overwrite an existing generation and cleans up");
        CHECK(amp::ckpt_write(pth, h2, {}, &secs, &bytes, &e, false) && file_fingerprint(pth) != f1, "an owned generation is replaced atomically");
        fs::remove_all(d);
    }
    {   // no-replace rename: refuses an existing target (both files untouched), moves to a free name
        const fs::path d = fs::temp_directory_path() / ("cal_ckpt_nrr_" + std::to_string((unsigned long long) std::random_device{}()));
        fs::create_directories(d);
        { std::ofstream(d / "a") << "A"; std::ofstream(d / "b") << "B"; }
        int en = 0; bool al = false;
        CHECK(!amp::amp_rename_noreplace((d / "a").string(), (d / "b").string(), &en, &al) && en == EEXIST && !al, "no-replace rename refuses an existing target with EEXIST");
        std::string ca, cb; { std::ifstream(d / "a") >> ca; std::ifstream(d / "b") >> cb; }
        CHECK(ca == "A" && cb == "B", "...and leaves both files untouched");
        CHECK(amp::amp_rename_noreplace((d / "a").string(), (d / "c").string(), &en, &al) && !fs::exists(d / "a") && fs::exists(d / "c"), "no-replace rename moves to a free name");
        fs::remove_all(d);
    }
    {   // dynamic CPU sizing: physical cores in the affinity mask, never more than the logical CPUs in it
        const amp::AmpCpuInfo ci = amp::amp_cpu_info();
        printf("  cpu: %d physical / %d logical in mask, %d physical on machine\n", ci.physical_in_mask, ci.logical_in_mask, ci.physical_system);
        CHECK(ci.physical_in_mask >= 1 && ci.physical_in_mask <= std::max(1, ci.logical_in_mask) && ci.physical_in_mask <= ci.physical_system, "default threads = physical cores in the affinity mask");
    }
    {   // default checkpoint trigger policy: wall-clock 30 min + <=5% write overhead floor; no 10%-of-tokens thrashing
        amp::AmpCalOptions def;
        CHECK(def.ckpt_every_tokens == 0 && def.ckpt_every_sec == 1800.0 && !def.ckpt_every_sec_explicit, "default policy: token trigger off, wall-clock 30 min");
        CHECK(!amp::amp_ckpt_is_due(500000u, 8192u, 60.0, 0.0, def.ckpt_every_tokens, def.ckpt_every_sec, def.ckpt_every_sec_explicit), "default policy does not fire at 60s regardless of token count");
        CHECK(!amp::amp_ckpt_is_due(500000u, 8192u, 1799.0, 45.0, def.ckpt_every_tokens, def.ckpt_every_sec, def.ckpt_every_sec_explicit), "default policy waits until 1800s");
        CHECK(amp::amp_ckpt_is_due(100u, 0u, 1800.0, 45.0, def.ckpt_every_tokens, def.ckpt_every_sec, def.ckpt_every_sec_explicit), "default policy fires at 1800s when write time <= 90s");
        CHECK(!amp::amp_ckpt_is_due(100u, 0u, 2000.0, 120.0, def.ckpt_every_tokens, def.ckpt_every_sec, def.ckpt_every_sec_explicit), "slow 120s write floors default interval to 2400s (<=5% overhead)");
        CHECK(amp::amp_ckpt_is_due(100u, 0u, 2400.0, 120.0, def.ckpt_every_tokens, def.ckpt_every_sec, def.ckpt_every_sec_explicit), "slow 120s write fires at 2400s");
        CHECK(amp::amp_ckpt_is_due(100u, 0u, 60.0, 10.0, 0, 60.0, /*explicit=*/true), "explicit --ckpt-every-min honors requested interval without 20x override");
        CHECK(!amp::amp_ckpt_is_due(200u, 100u, 0.0, 0.0, 300, 0.0, true), "explicit --ckpt-every-tokens waits until tokens_since + upcoming > N");
        CHECK(amp::amp_ckpt_is_due(200u, 101u, 0.0, 0.0, 300, 0.0, true), "explicit --ckpt-every-tokens triggers once tokens_since + upcoming > N");
        CHECK(!amp::amp_ckpt_is_due(1000000u, 8192u, 999999.0, 0.0, 0, 0.0, true), "both triggers 0 disables periodic checkpoints");
    }
    make_model(model); make_text(txt, 80, 1); make_text(txt2, 80, 2);

#ifndef _WIN32
    // ---- children first (before this process initialises llama): kill after checkpoint 1 and after checkpoint 3 ----
    const fs::path outk1 = work / "k1.ampcal", outk3 = work / "k3.ampcal";
    CHECK(run_and_die(model, txt, outk1, 1), "child dies right after its first checkpoint");
    CHECK(run_and_die(model, txt, outk3, 3), "child dies right after its third checkpoint");
    CHECK(fs::exists(outk1.string() + ".ckpt") && fs::exists(outk3.string() + ".ckpt"), "checkpoint written next to the output");
    // immutable copies: the successful resumes below delete <out>.ckpt, later tests need the originals
    const fs::path fix1 = work / "fix_k1.ckpt", fix3 = work / "fix_k3.ckpt";
    fs::copy_file(outk1.string() + ".ckpt", fix1); fs::copy_file(outk3.string() + ".ckpt", fix3);
    CHECK(!fs::exists(outk1) && !fs::exists(outk3), "no final .ampcal from a killed run");
    CHECK(!fs::exists(outk3.string() + ".ckpt.tmp"), "no temp file left by a completed checkpoint");
    {
        amp::CkptHeader h1, h3; std::string e;
        CHECK(amp::ckpt_read_header(outk1.string() + ".ckpt", h1, nullptr, &e) && amp::ckpt_read_header(outk3.string() + ".ckpt", h3, nullptr, &e), "checkpoint headers parse");
        CHECK(h1.total_toks > 0 && h3.total_toks > h1.total_toks && h3.total_toks < 2400, "progress advances between checkpoints and is mid-run");
        printf("  ckpt1 at %llu tok, ckpt3 at %llu tok, %.1f KiB\n", (unsigned long long) h1.total_toks, (unsigned long long) h3.total_toks, (double) fs::file_size(outk3.string() + ".ckpt") / 1024.0);
    }
    // a second, stale checkpoint must be refused rather than overwritten when the options differ
    const fs::path outx = work / "x.ampcal";
    fs::copy_file(outk3.string() + ".ckpt", outx.string() + ".ckpt");
    const uint64_t fp_before = file_fingerprint(outx.string() + ".ckpt");
    {
        auto co = base_opts(model, txt, outx); co.n_tokens = 2000;
        const auto r = amp::amp_run_calibration(co);
        CHECK(!r.ok && r.error_msg.find("different calibration") != std::string::npos && r.error_msg.find("n_tokens") != std::string::npos, "different --tokens is refused with a clear error");
        auto c2 = base_opts(model, txt, outx); c2.chunk_size = 32;
        const auto r2 = amp::amp_run_calibration(c2);
        CHECK(!r2.ok && r2.error_msg.find("options differ") != std::string::npos, "different --chunk is refused");
        auto c3 = base_opts(model, txt2, outx);
        const auto r3 = amp::amp_run_calibration(c3);
        CHECK(!r3.ok && r3.error_msg.find("corpus") != std::string::npos, "a different calibration corpus is refused");
        auto c4 = base_opts(model, txt, outx); c4.structural_token_weight = 4.0; c4.high_entropy_weight = 3.0;
        const auto r4 = amp::amp_run_calibration(c4);
        CHECK(!r4.ok && r4.error_msg.find("options differ") != std::string::npos, "different --agentic-weight is refused");
        auto c5 = base_opts(model, txt, work / "m.ampcal"); c5.resume_path = (work / "nope.ckpt").string();
        const auto r5 = amp::amp_run_calibration(c5);
        CHECK(!r5.ok && r5.error_msg.find("cannot resume") != std::string::npos, "--resume of a missing file is an error");
        auto c6 = base_opts(model, txt, outx); c6.resume_path = (work / "nope.ckpt").string();
        const auto r6 = amp::amp_run_calibration(c6);
        CHECK(!r6.ok && r6.error_msg.find("conflicts") != std::string::npos, "an explicit --resume next to a different existing <out>.ckpt is refused as a conflict");
        CHECK(file_fingerprint(outx.string() + ".ckpt") == fp_before && !fs::exists(outx), "refusals leave the checkpoint byte-identical and write nothing");
    }
    {   // truncated checkpoint
        const fs::path outt = work / "t.ampcal";
        fs::copy_file(outk3.string() + ".ckpt", outt.string() + ".ckpt");
        fs::resize_file(outt.string() + ".ckpt", fs::file_size(outt.string() + ".ckpt") / 2);
        const auto r = amp::amp_run_calibration(base_opts(model, txt, outt));
        CHECK(!r.ok && r.error_msg.find("truncated") != std::string::npos, "a truncated checkpoint is refused");
    }
    {   // bit rot inside the payload: caught by the integrity hash, accumulators never used
        const fs::path outr = work / "r.ampcal";
        fs::copy_file(outk3.string() + ".ckpt", outr.string() + ".ckpt");
        { std::fstream f(outr.string() + ".ckpt", std::ios::in | std::ios::out | std::ios::binary); const std::streamoff off = (std::streamoff) (fs::file_size(outr.string() + ".ckpt") - 40); f.seekg(off); char c = 0; f.read(&c, 1); c = (char) (c ^ 0x10); f.seekp(off); f.write(&c, 1); }
        const auto r = amp::amp_run_calibration(base_opts(model, txt, outr));
        CHECK(!r.ok && r.error_msg.find("integrity") != std::string::npos, "a corrupted checkpoint is refused by its hash");
    }
#endif

    // ---- uninterrupted reference (checkpointing on: also proves the periodic writes do not change the result) and cleanup on success ----
    const fs::path ref = work / "ref.ampcal", ref_nockpt = work / "ref_nockpt.ampcal";
    const auto sr = amp::amp_run_calibration(base_opts(model, txt, ref));
    if (!sr.ok) fprintf(stderr, "  reference error: %s\n", sr.error_msg.c_str());
    {   const char * now = std::getenv("LLAMA_DEEPCTX_LADDER");
        CHECK((now == nullptr) == !g_ladder_had && (now == nullptr || g_ladder_old == now), "the fixed-microbatch switch is restored to its original presence and value");
        const char * rp = std::getenv("LLAMA_MOE_CACHE_RELEASE_PROMPT");
        CHECK((rp == nullptr) == !g_rel_had && (rp == nullptr || g_rel_old == rp), "the prompt-release switch is restored too"); }
    CHECK(sr.ok && sr.n_ckpts_written >= 5, "uninterrupted run with checkpointing succeeds and wrote several checkpoints");
    CHECK(!fs::exists(ref.string() + ".ckpt") && !fs::exists(ref.string() + ".ckpt.tmp"), "checkpoint is removed once the final .ampcal is written");
    {
        auto co = base_opts(model, txt, ref_nockpt); co.ckpt_enable = false;
        const auto s2 = amp::amp_run_calibration(co);
        CHECK(s2.ok && s2.n_ckpts_written == 0 && !fs::exists(ref_nockpt.string() + ".ckpt"), "--no-ckpt writes no checkpoint");
        bool bit = false; double mr = 0; CHECK(compare_cal(ref.string(), ref_nockpt.string(), bit, mr) && bit, "checkpointing does not change the result (bit identical to --no-ckpt)");
    }
    {   // default checkpoint policy on a short micro-cal run (--no-probe, 30-min default wall-clock, token trigger off) writes 0 checkpoints (no thrashing)
        const fs::path ref_def = work / "ref_default_ckpt.ampcal";
        auto co = base_opts(model, txt, ref_def);
        co.ckpt_every_tokens = 0;
        co.ckpt_every_sec = 1800.0;
        co.ckpt_every_sec_explicit = false;
        const auto sd = amp::amp_run_calibration(co);
        bool bit = false; double mr = 0;
        CHECK(sd.ok && sd.n_ckpts_written == 0 && !fs::exists(ref_def.string() + ".ckpt"), "default checkpoint policy writes 0 checkpoints on a short --no-probe run (no thrashing)");
        CHECK(compare_cal(ref_def.string(), ref_nockpt.string(), bit, mr) && bit, "default checkpoint policy output is bit-identical to --no-ckpt");
    }

#ifndef _WIN32
    for (const fs::path & k : { outk1, outk3 }) {
        const auto rs = amp::amp_run_calibration(base_opts(model, txt, k));   // auto-detects <out>.ckpt
        if (!rs.ok) fprintf(stderr, "  resume error: %s\n", rs.error_msg.c_str());
        CHECK(rs.ok && rs.resumed && rs.resumed_at_tokens > 0, "resume continues from the saved offset");
        bool bit = false; double mr = 0;
        const bool cmp_ok = compare_cal(k.string(), ref.string(), bit, mr);
        printf("  resume from %llu tok -> final == uninterrupted: bit_identical=%d max_rel_diff=%g\n", (unsigned long long) rs.resumed_at_tokens, (int) bit, mr);
        CHECK(cmp_ok && (bit || mr < 1e-6), "resumed final .ampcal equals the uninterrupted one");
        CHECK(!fs::exists(k.string() + ".ckpt"), "resumed run removes its checkpoint when done");
    }
    {   // explicit --resume
        const fs::path oute = work / "e.ampcal", ck = work / "elsewhere.ckpt";
        CHECK(run_and_die(model, txt, oute, 2), "child for explicit resume dies after checkpoint 2");
        fs::rename(oute.string() + ".ckpt", ck);
        auto co = base_opts(model, txt, oute); co.resume_path = ck.string();
        const auto rs = amp::amp_run_calibration(co);
        bool bit = false; double mr = 0;
        CHECK(rs.ok && rs.resumed && compare_cal(oute.string(), ref.string(), bit, mr) && (bit || mr < 1e-6), "--resume <file> continues and equals the uninterrupted run");
    }
#endif

    // ---- end-of-run check failure writes the result (flagged) and keeps the checkpoint; resume with the override then completes ----
    {
        const fs::path outd = work / "d.ampcal", txt_small = work / "cal_small.txt";
        make_text(txt_small, 16, 3);   // ~1,600 tokens
        auto co = base_opts(model, txt_small, outd); co.n_tokens = 6000;   // several times what the corpus holds -> repeats -> evidence check fails at the end
        const auto rd1 = amp::amp_run_calibration(co);
        CHECK(!rd1.ok && rd1.wrote_degraded && rd1.error_msg.find("repeats") != std::string::npos, "degraded evidence fails the run");
        CHECK(fs::exists(outd.string() + ".degraded") && !fs::exists(outd), "...but the result is written as <out>.degraded, not discarded");
        { amp::AmpCalReader r; std::string e; CHECK(r.open(outd.string() + ".degraded", &e) && r.meta().degraded && r.meta().n_tokens_cal == 6000, ".degraded file is a valid .ampcal flagged degraded in its header"); }
        CHECK(fs::exists(outd.string() + ".ckpt"), "the last checkpoint is kept after the failed end check");
        co.allow_degraded_cal = true;
        const auto rd2 = amp::amp_run_calibration(co);
        CHECK(rd2.ok && rd2.resumed && rd2.resumed_at_tokens == 6000 && fs::exists(outd) && !fs::exists(outd.string() + ".ckpt"), "re-run with the override resumes from the end-of-Pass-1 checkpoint and publishes");
        { amp::AmpCalReader r; std::string e; CHECK(r.open(outd.string(), &e) && r.meta().degraded, "an authorised degraded result is still FLAGGED degraded in its header"); }
    }
    {   // a checkpoint that cannot be written never ends the run
        const fs::path outw = work / "w.ampcal";
        fs::create_directories(outw.string() + ".ckpt.tmp/keep"); { std::ofstream k(outw.string() + ".ckpt.tmp/keep/x"); k << "x"; }
        const auto rw = amp::amp_run_calibration(base_opts(model, txt, outw));
        CHECK(rw.ok && rw.n_ckpts_written == 0 && fs::exists(outw), "unwritable checkpoint location: run completes, warning only");
    }


    // ---- Checkpoint/journal review fixes ----
    {   // --ckpt-strict: a checkpoint that cannot be written stops the run safely instead of carrying on unprotected
        const fs::path outs = work / "s.ampcal";
        fs::create_directories(outs.string() + ".ckpt.tmp/keep"); { std::ofstream k(outs.string() + ".ckpt.tmp/keep/x"); k << "x"; }
        auto co = base_opts(model, txt, outs); co.ckpt_strict = true;
        const auto rs = amp::amp_run_calibration(co);
        CHECK(!rs.ok && rs.error_msg.find("--ckpt-strict") != std::string::npos && !fs::exists(outs), "--ckpt-strict stops safely when a checkpoint cannot be written");
    }
#ifndef _WIN32
    {   // --no-ckpt leaves an existing checkpoint (and its .tmp) alone, byte for byte; an explicit --resume that conflicts with <out>.ckpt is refused
        const fs::path outn = work / "n.ampcal";
        fs::copy_file(fix3, outn.string() + ".ckpt");
        const uint64_t fpn = file_fingerprint(outn.string() + ".ckpt");
        auto co = base_opts(model, txt, outn); co.ckpt_enable = false;
        const auto rn = amp::amp_run_calibration(co);
        CHECK(rn.ok && !rn.resumed && fs::exists(outn.string() + ".ckpt") && file_fingerprint(outn.string() + ".ckpt") == fpn, "--no-ckpt ignores AND preserves an existing checkpoint");
        const fs::path outc = work / "c.ampcal";
        fs::copy_file(fix3, outc.string() + ".ckpt");
        fs::copy_file(fix1, work / "other.ckpt");
        auto cc = base_opts(model, txt, outc); cc.resume_path = (work / "other.ckpt").string();
        const auto rc = amp::amp_run_calibration(cc);
        CHECK(!rc.ok && rc.error_msg.find("conflicts") != std::string::npos, "--resume of another checkpoint next to an existing <out>.ckpt is refused");
    }
    {   // a REAL kill -9 INSIDE a replacement write: the stall hook holds the second checkpoint's temp file open while <out>.ckpt (generation 1) is in place
        const fs::path outk = work / "kill9.ampcal";
        const pid_t pid = spawn_child(model, txt, outk, 2400, 300, 0, "AMP_CAL_TEST_CKPT_STALL_MS=20000");
        CHECK(pid > 0, "spawn the kill -9 child");
        bool in_window = false;
        for (int i = 0; i < 12000 && !in_window; ++i) {   // up to 60 s
            std::error_code ec;
            if (fs::exists(outk.string() + ".ckpt", ec) && fs::exists(outk.string() + ".ckpt.tmp", ec)) { in_window = true; break; }
            usleep(5000);
        }
        if (in_window) kill(pid, SIGKILL);
        int st = 0; waitpid(pid, &st, 0);
        CHECK(pid > 0 && in_window && WIFSIGNALED(st) && WTERMSIG(st) == SIGKILL, "kill -9 landed while generation 2 was being written (tmp present, generation 1 in place)");
        if (in_window) {
            amp::CkptHeader h; std::string e;
            CHECK(amp::ckpt_read_header(outk.string() + ".ckpt", h, nullptr, &e) && h.total_toks > 0, "the previous generation survived the kill intact and holds real progress");
            const auto rs = amp::amp_run_calibration(base_opts(model, txt, outk));
            bool bit = false; double mr = 0;
            CHECK(rs.ok && rs.resumed && compare_cal(outk.string(), ref.string(), bit, mr) && (bit || mr < 1e-6), "resume after a kill inside a replacement write equals the uninterrupted run");
            CHECK(!fs::exists(outk.string() + ".ckpt.tmp"), "the orphaned temp file was cleaned up");
            printf("  kill -9 inside a checkpoint write, resumed from %llu tok: bit_identical=%d max_rel_diff=%g\n", (unsigned long long) rs.resumed_at_tokens, (int) bit, mr);
        }
    }
#endif

    {   // independent oracle: synthetic slices with unequal lengths and unequal expert populations, all four Hessian kinds, a zero-hit expert
        amp::AmpCalMetadata meta; meta.arch = "qwen3moe"; meta.model_file_size = 1; meta.n_layers = 1;
        const int64_t K = 3, E = 3; const size_t tri = (size_t) (K * (K + 1) / 2);
        struct Sl { double ntok; uint64_t cnt[3]; double hs; double hd; double he; };
        const Sl sl[2] = { { 100.0, { 10, 0, 30 }, 1.0, 2.0, 3.0 }, { 300.0, { 50, 20, 0 }, 5.0, 7.0, 11.0 } };
        const amp::AmpHessKind kinds[4] = { amp::AMP_HESS_FULL_TRIU, amp::AMP_HESS_MOE_SHARED_PLUS_DIAG, amp::AMP_HESS_MOE_PER_EXPERT_FULL, amp::AMP_HESS_DIAG_ONLY };
        std::string err;
        for (int si = 0; si < 2; ++si) {
            amp::AmpCalMetadata m = meta; m.n_tokens_cal = (uint64_t) sl[si].ntok; m.n_chunks = 1 + (uint32_t) si;
            const fs::path pth = work / ("syn" + std::to_string(si) + ".ampcal");
            amp::AmpCalWriter w; CHECK(w.open(pth.string(), m, &err), "synthetic writer");
            for (uint32_t k = 0; k < 4; ++k) {
                amp::AmpHessGroupData g; g.group_id = k; g.rep_name = "blk.0.syn" + std::to_string(k); g.K = K; g.kind = kinds[k];
                g.n_experts = (k == 0) ? 1 : E; g.shared_ntok = sl[si].ntok;
                g.shared_triu_f32.assign(tri, (float) sl[si].hs);
                if (k == 0) g.diag_f64.assign((size_t) K, sl[si].hd);
                if (k == 1 || k == 3) g.diag_f64.assign((size_t) (E * K), sl[si].hd);
                if (k == 2) g.expert_triu_f32.assign(tri * (size_t) E, (float) sl[si].he);
                if (k == 3) g.shared_triu_f32.clear();
                if (k != 0) { for (int e = 0; e < E; ++e) { g.expert_counts.push_back(sl[si].cnt[e]); g.raw_expert_counts.push_back(sl[si].cnt[e]); } g.has_gate_mass = 1; g.gate_sum.assign((size_t) E, 0.5 * (si + 1)); g.gate_sq.assign((size_t) E, 0.25 * (si + 1)); }
                CHECK(w.write_hess_group(g, &err), "synthetic group");
            }
            CHECK(w.finalize(m, &err), "synthetic finalize");
        }
        const fs::path sm = work / "syn_merged.ampcal";
        CHECK(amp::amp_merge_token_slices({ (work / "syn0.ampcal").string(), (work / "syn1.ampcal").string() }, sm.string(), &err), "synthetic slices merge");
        amp::AmpCalReader M; CHECK(M.open(sm.string(), &err), "open merged synthetic");
        const double wa = sl[0].ntok, wb = sl[1].ntok, tokmean_s = (wa * sl[0].hs + wb * sl[1].hs) / (wa + wb), tokmean_d = (wa * sl[0].hd + wb * sl[1].hd) / (wa + wb);
        for (uint32_t k = 0; k < 4; ++k) {
            amp::AmpHessGroupData m; CHECK(M.load_hess_group(k, m, &err), "load merged synthetic");
            CHECK(std::fabs(m.shared_ntok - (wa + wb)) < 1e-9, "synthetic shared_ntok adds");
            if (k != 3) for (float v : m.shared_triu_f32) CHECK(std::fabs((double) v - tokmean_s) < 1e-5, "shared triangle = token-weighted mean");
            if (k == 0) for (double v : m.diag_f64) CHECK(std::fabs(v - tokmean_d) < 1e-12, "dense diagonal = token-weighted mean");
            for (int e = 0; e < E && k != 0; ++e) {
                const double c0 = (double) sl[0].cnt[e], c1 = (double) sl[1].cnt[e];
                CHECK(m.raw_expert_counts[(size_t) e] == sl[0].cnt[e] + sl[1].cnt[e] && m.expert_counts[(size_t) e] == sl[0].cnt[e] + sl[1].cnt[e], "per-expert counts add");
                CHECK(std::fabs(m.gate_sum[(size_t) e] - 1.5) < 1e-12 && std::fabs(m.gate_sq[(size_t) e] - 0.75) < 1e-12, "gate sums add");
                const double expect_d = (c0 + c1 > 0) ? (c0 * sl[0].hd + c1 * sl[1].hd) / (c0 + c1) : sl[0].hd;
                const double expect_e = (c0 + c1 > 0) ? (c0 * sl[0].he + c1 * sl[1].he) / (c0 + c1) : sl[0].he;
                if (k == 1 || k == 3) CHECK(std::fabs(m.diag_f64[(size_t) e * (size_t) K] - expect_d) < 1e-12, "per-expert diagonal weighted by that expert's count (zero-hit slices excluded)");
                if (k == 2) CHECK(std::fabs((double) m.expert_triu_f32[(size_t) e * tri] - expect_e) < 1e-5, "per-expert triangle weighted by that expert's count");
            }
        }
    }
    {   // v5 exact weighted token-slice merge: sum(w) weighting and global Kish n_eff recomputation
        const int64_t K = 4, E = 2;
        const size_t tri = (size_t) (K * (K + 1) / 2);
        struct WSlice {
            double w1[2], w2[2], hd[2], he[2];
            uint64_t raw[2];
        };
        const WSlice wsl[2] = {
            { { 10.0, 4.0 }, { 40.0, 4.0 }, { 1.0, 2.0 }, { 10.0, 20.0 }, { 5, 4 } },
            { { 30.0, 12.0 }, { 120.0, 36.0 }, { 5.0, 6.0 }, { 50.0, 60.0 }, { 15, 6 } },
        };
        amp::AmpCalReader ref_r; std::string err;
        CHECK(ref_r.open((work / "syn0.ampcal").string(), &err), "open syn0 template");
        for (int si = 0; si < 2; ++si) {
            amp::AmpCalMetadata m = ref_r.meta(); m.n_tokens_cal = 100 + si; m.n_chunks = 1; m.hess_toc.clear(); m.topology.tensors.clear();
            amp::AmpTensorRecord tr; tr.name = "blk.0.wexps"; tr.ne[0] = K; tr.ne[1] = K; tr.ne[2] = E; tr.layer_idx = 0; tr.hess_group_id = 0; tr.is_moe_3d = 1;
            m.topology.tensors.push_back(tr);
            amp::AmpCalWriter w;
            CHECK(w.open((work / ("wsyn" + std::to_string(si) + ".ampcal")).string(), m, &err), "open weighted slice");
            amp::AmpHessGroupData g; g.group_id = 0; g.rep_name = tr.name; g.K = K; g.n_experts = E; g.kind = amp::AMP_HESS_DIAG_ONLY; g.shared_ntok = 100.0;
            g.has_gate_mass = 1; g.gate_sum.assign((size_t) E, 1.0); g.gate_sq.assign((size_t) E, 0.5);
            g.has_weight_sums = 1;
            for (int e = 0; e < E; ++e) {
                const double n_eff = (wsl[si].w1[e] * wsl[si].w1[e]) / wsl[si].w2[e];
                g.expert_counts.push_back((uint64_t) std::llround(n_eff));
                g.raw_expert_counts.push_back(wsl[si].raw[e]);
                g.expert_w_sum.push_back(wsl[si].w1[e]);
                g.expert_w2_sum.push_back(wsl[si].w2[e]);
                for (int c = 0; c < K; ++c) g.diag_f64.push_back(wsl[si].hd[e]);
            }
            CHECK(w.write_hess_group(g, &err) && w.finalize(m, &err), "write weighted v5 slice");
        }
        const fs::path wsm = work / "wsyn_merged.ampcal";
        CHECK(amp::amp_merge_token_slices({ (work / "wsyn0.ampcal").string(), (work / "wsyn1.ampcal").string() }, wsm.string(), &err), "weighted v5 slices merge");
        amp::AmpCalReader WM; CHECK(WM.open(wsm.string(), &err) && WM.version() == amp::AMPCAL_VERSION_V5, "merged weighted slice is v5");
        amp::AmpHessGroupData mg; CHECK(WM.load_hess_group(0, mg, &err) && mg.has_weight_sums == 1, "load merged v5 group");
        amp::AmpHessGroupData mgc; CHECK(WM.load_hess_group_counts(0, mgc, &err) && mgc.has_weight_sums == 1 && mgc.expert_w_sum == mg.expert_w_sum, "counts-only read preserves v5 weight sums");
        for (int e = 0; e < E; ++e) {
            const double w1_tot = wsl[0].w1[e] + wsl[1].w1[e];
            const double w2_tot = wsl[0].w2[e] + wsl[1].w2[e];
            const double expect_hd = (wsl[0].w1[e] * wsl[0].hd[e] + wsl[1].w1[e] * wsl[1].hd[e]) / w1_tot;
            const uint64_t expect_neff = (uint64_t) std::llround((w1_tot * w1_tot) / w2_tot);
            CHECK(std::fabs(mg.expert_w_sum[(size_t) e] - w1_tot) < 1e-12, "merged sum(w) adds");
            CHECK(std::fabs(mg.expert_w2_sum[(size_t) e] - w2_tot) < 1e-12, "merged sum(w^2) adds");
            CHECK(mg.expert_counts[(size_t) e] == expect_neff, "merged Kish n_eff recomputed globally");
            CHECK(std::fabs(mg.diag_f64[(size_t) e * (size_t) K] - expect_hd) < 1e-12, "merged weighted diag uses exact sum(w)");
        }
        // Expert 1 specifically has non-additive Kish counts (4 + 4 = 8 != llround(16^2/40) = 6) and Kish weights differ from sum(w) weights!
        CHECK(mg.expert_counts[1] == 6u, "non-additive Kish count check: expert 1 gives 6 (not 4+4=8)");
        // Mixing v5 weight sums with legacy v4 (no weight sums) is rejected
        amp::AmpCalMetadata m4 = ref_r.meta(); m4.n_tokens_cal = 102; m4.n_chunks = 1; m4.hess_toc.clear(); m4.topology.tensors.clear();
        amp::AmpTensorRecord tr4; tr4.name = "blk.0.wexps"; tr4.ne[0] = K; tr4.ne[1] = K; tr4.ne[2] = E; tr4.layer_idx = 0; tr4.hess_group_id = 0; tr4.is_moe_3d = 1;
        m4.topology.tensors.push_back(tr4);
        amp::AmpCalWriter w4; CHECK(w4.open((work / "wsyn_v4.ampcal").string(), m4, &err), "open legacy v4 slice");
        amp::AmpHessGroupData g4; g4.group_id = 0; g4.rep_name = tr4.name; g4.K = K; g4.n_experts = E; g4.kind = amp::AMP_HESS_DIAG_ONLY; g4.shared_ntok = 100.0;
        g4.diag_f64.assign((size_t) (E * K), 1.0); g4.expert_counts = { 3, 4 }; g4.raw_expert_counts = { 5, 4 };
        g4.has_gate_mass = 1; g4.gate_sum.assign((size_t) E, 1.0); g4.gate_sq.assign((size_t) E, 0.5);
        CHECK(w4.write_hess_group(g4, &err) && w4.finalize(m4, &err), "write legacy v4 slice");
        CHECK(!amp::amp_merge_token_slices({ (work / "wsyn0.ampcal").string(), (work / "wsyn_v4.ampcal").string() }, (work / "wmix.ampcal").string(), &err) &&
              err.find("weight-sum") != std::string::npos, "mixing v5 and legacy v4 slices is refused cleanly");
        (void) tri;
    }
    {   // token-slice merge: two calibrations of different token ranges (different corpora) -> counts add, Hessians are token-weighted means
        const fs::path sa = work / "sa.ampcal", sb = work / "sb.ampcal", sm = work / "sm.ampcal";
        const auto ra = amp::amp_run_calibration(base_opts(model, txt, sa));
        const auto rb = amp::amp_run_calibration(base_opts(model, txt2, sb));
        std::string e;
        CHECK(ra.ok && rb.ok && amp::amp_merge_token_slices({ sa.string(), sb.string() }, sm.string(), &e), "token slices merge");
        amp::AmpCalReader A, B, M;
        if (A.open(sa.string(), &e) && B.open(sb.string(), &e) && M.open(sm.string(), &e)) {
            CHECK(M.meta().n_tokens_cal == A.meta().n_tokens_cal + B.meta().n_tokens_cal && M.meta().n_chunks == A.meta().n_chunks + B.meta().n_chunks, "merged token / chunk totals add");
            double worst = 0.0; uint64_t cnt_bad = 0; size_t groups_checked = 0;
            for (const auto & te : M.meta().hess_toc) {
                amp::AmpHessGroupData a, b, m;
                CHECK(A.load_hess_group(te.group_id, a, &e) && B.load_hess_group(te.group_id, b, &e) && M.load_hess_group(te.group_id, m, &e), "load slice groups");
                const double wa = a.shared_ntok, wb = b.shared_ntok;
                CHECK(std::fabs(m.shared_ntok - (wa + wb)) <= 1e-9 * (wa + wb + 1.0), "shared token counts add");
                for (size_t k = 0; k < m.shared_triu_f32.size() && wa + wb > 0; ++k) {
                    const double ref_v = (wa * (double) a.shared_triu_f32[k] + wb * (double) b.shared_triu_f32[k]) / (wa + wb);
                    worst = std::max(worst, std::fabs(ref_v - (double) m.shared_triu_f32[k]) / std::max(1e-12, std::fabs(ref_v)));
                }
                for (size_t k = 0; k < m.raw_expert_counts.size(); ++k) if (m.raw_expert_counts[k] != a.raw_expert_counts[k] + b.raw_expert_counts[k]) ++cnt_bad;
                for (size_t k = 0; k < m.gate_sum.size(); ++k) if (std::fabs(m.gate_sum[k] - (a.gate_sum[k] + b.gate_sum[k])) > 1e-9 * (1.0 + std::fabs(m.gate_sum[k]))) ++cnt_bad;
                ++groups_checked;
            }
            printf("  slice merge: %zu groups, worst relative error of the weighted Hessian mean %g, count/gate mismatches %llu\n", groups_checked, worst, (unsigned long long) cnt_bad);
            CHECK(groups_checked > 0 && worst < 2e-6 && cnt_bad == 0, "merged Hessians are token-weighted means; routing counts and gate sums are added");
        } else CHECK(false, "open slice files");
        CHECK(!amp::amp_merge_token_slices({ sa.string() }, (work / "x1.ampcal").string(), &e), "a single input is refused");
        CHECK(!amp::amp_merge_token_slices({ sa.string(), sa.string() }, (work / "x2.ampcal").string(), &e) && e.find("identical") != std::string::npos, "merging a slice with itself is refused");
    }

    {   // probe journal: explicit REUSE assertions (a second full recomputation would also give equal tables, so equality alone proves nothing)
        const fs::path outp = work / "pj.ampcal";
        auto co = base_opts(model, txt, outp); co.run_probe = true; co.probe_tokens = 512; co.probe_chunk = 128; co.ckpt_keep = true;
        const auto r1 = amp::amp_run_calibration(co);
        CHECK(r1.ok && fs::exists(outp) && fs::exists(outp.string() + ".ckpt") && fs::exists(outp.string() + ".probes"), "probe run keeps checkpoint + journal with --keep-ckpt");
        std::vector<std::string> jl; { std::ifstream jf(outp.string() + ".probes"); std::string l; while (std::getline(jf, l)) jl.push_back(l); }
        CHECK(jl.size() >= 4 && jl[0].rfind("AMPPROBES2 ", 0) == 0 && jl[1].rfind("B\t", 0) == 0, "journal v2: header, one baseline line, then one record per probed tensor");
        if (jl.size() < 4) { fprintf(stderr, "FATAL: probe journal prerequisite failed (%zu lines), stopping here\n", jl.size()); printf("FAILURES: %d\n", g_failures + 1); return 1; }
        const size_t nrec = jl.size() - 2, keep = std::max<size_t>(1, nrec / 2);
        CHECK(r1.probes_reused == 0 && r1.probes_measured == nrec, "first run measured every tensor, reused none");
        const fs::path first = work / "pj_first.ampcal"; fs::copy_file(outp, first, fs::copy_options::overwrite_existing);
        const auto write_journal = [&](size_t nrecs, const std::string & tail) {   // header + baseline + first `nrecs` records (+ optional torn tail), as a kill after that many durable outcomes leaves it
            std::ofstream o(outp.string() + ".probes", std::ios::binary | std::ios::trunc);
            for (size_t i = 0; i < 2 + nrecs; ++i) o << jl[i] << "\n";
            o << tail;
        };
        write_journal(keep, "R\tsome.tensor\t0.00");   // killed mid-write: torn tail without a newline
        fs::remove(outp);
        const auto r2 = amp::amp_run_calibration(co);
        bool bit = false; double mr = 0;
        CHECK(r2.ok && r2.resumed && r2.resumed_at_tokens == 2400, "phase-3 resume skips Pass 1");
        CHECK(r2.probes_reused == keep && r2.probes_measured == nrec - keep, "exactly the journalled tensors were reused and only the rest measured");
        CHECK(compare_cal(first.string(), outp.string(), bit, mr) && (bit || mr < 1e-6), "the table assembled from journal + new measurements equals the all-fresh one");
        std::vector<std::string> jl2; { std::ifstream jf(outp.string() + ".probes"); std::string l; while (std::getline(jf, l)) jl2.push_back(l); }
        bool all_valid = jl2.size() == jl.size(); for (const auto & l : jl2) if (l.find("some.tensor") != std::string::npos) all_valid = false;
        CHECK(all_valid, "the torn tail was cut off before appending (no glued line) and the journal is complete again");
        // a full journal: nothing left to measure
        fs::remove(outp);
        const auto r3 = amp::amp_run_calibration(co);
        CHECK(r3.ok && r3.probes_reused == nrec && r3.probes_measured == 0, "a complete journal is reused entirely");
        // different evidence: another probe setting must NOT reuse anything and the old journal is kept aside
        fs::remove(outp);
        auto co4 = co; co4.probe_rel_mse = 0.02;
        const auto r4 = amp::amp_run_calibration(co4);
        CHECK(r4.ok && r4.probes_reused == 0 && fs::exists(outp.string() + ".probes.stale"), "a journal for other settings is never reused (moved to .stale)");
        // a corrupt record line stops the reuse at that line
        write_journal(nrec, ""); { std::fstream f(outp.string() + ".probes", std::ios::in | std::ios::out | std::ios::binary); std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>()); const size_t pos = all.find("\nR\t", all.find("\nR\t") + 1); if (pos != std::string::npos) { all[pos + 8] = (all[pos + 8] == '1' ? '2' : '1'); f.seekp(0); f.write(all.data(), (std::streamsize) all.size()); } }
        fs::remove(outp);
        const auto r5 = amp::amp_run_calibration(co);
        CHECK(r5.ok && r5.probes_reused == 1, "a checksum-corrupt journal line ends the reusable prefix");
        {   // a failed repeatability (noise floor) measurement must neither open nor change the journal, and must not be remembered
            write_journal(nrec, "");
            uint64_t fp_j = 0; { std::ifstream jf(outp.string() + ".probes", std::ios::binary); std::string all((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>()); for (unsigned char ch : all) fp_j = (fp_j ^ ch) * 1099511628211ull; }
            fs::remove(outp);
            test_setenv("AMP_CAL_TEST_FAIL_REPEAT", "1");
            auto cs = co; cs.ckpt_strict = true;
            const auto rf = amp::amp_run_calibration(cs);
            test_unsetenv("AMP_CAL_TEST_FAIL_REPEAT");
            uint64_t fp_j2 = 0; { std::ifstream jf(outp.string() + ".probes", std::ios::binary); std::string all((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>()); for (unsigned char ch : all) fp_j2 = (fp_j2 ^ ch) * 1099511628211ull; }
            CHECK(!rf.ok && rf.error_msg.find("probe incomplete") != std::string::npos && fs::exists(outp.string() + ".degraded"), "strict: a failed repeatability measurement fails the run (result kept as .degraded)");
            CHECK(fp_j == fp_j2, "...and the existing journal is byte-identical afterwards (no zero baseline, nothing added)");
            fs::remove(outp.string() + ".degraded");
            const auto rg = amp::amp_run_calibration(co);   // healthy restart reuses the untouched journal
            CHECK(rg.ok && rg.probes_reused == nrec && rg.probes_measured == 0, "a healthy restart afterwards reuses the whole journal");
        }
        printf("  probe journal: %zu records; partial restart reused %zu measured %zu; full reuse %u; corrupt-line reuse %u\n", nrec, (size_t) r2.probes_reused, (size_t) r2.probes_measured, (unsigned) r3.probes_reused, (unsigned) r5.probes_reused);
    }

    // ---- HESSDOWN targeted pass: full fp32 Grams for selected ffn_down_exps experts only ----
    {
        const fs::path sel = work / "hd.hdsel", outh = work / "hd.ampcal", outh_nock = work / "hd_nock.ampcal", outh_k = work / "hd_k.ampcal";
        amp::AmpCalReader source;
        CHECK(source.open(ref.string(), nullptr), "open ranking calibration");
        amp::HdSelection hs;
        hs.model_hex = amp::Sha256::to_hex(source.meta().model_sha256);
        hs.cal_hex = amp::Sha256::to_hex(source.meta_toc_sha256());
        hs.K = 1024;
        hs.entries = { { 0, 3, 2.0 }, { 0, 1, 1.0 } };
        std::string e;
        CHECK(amp::hd_write_selection(sel.string(), hs, &e), "write HESSDOWN selection");
        auto co = base_opts(model, txt, outh); co.hessdown_select_path = sel.string();
        auto wrong = hs;
        wrong.model_hex = std::string(64, '0');
        auto bad = co;
        bad.hessdown_select_path = (work / "wrong.hdsel").string();
        CHECK(amp::hd_write_selection(bad.hessdown_select_path, wrong, &e), "write wrong model selection");
        const auto mismatch = amp::amp_run_calibration(bad);
        CHECK(!mismatch.ok && mismatch.error_msg.find("different model") != std::string::npos, "selection bound to model");
        const auto rh = amp::amp_run_calibration(co);
        if (!rh.ok) fprintf(stderr, "  hessdown error: %s\n", rh.error_msg.c_str());
        CHECK(rh.ok && rh.n_ckpts_written >= 5, "HESSDOWN pass succeeds with periodic checkpoints");
        auto cn = co; cn.out_path = outh_nock.string(); cn.ckpt_enable = false;
        const auto rn = amp::amp_run_calibration(cn);
        bool bit = false; double mr = 0;
        CHECK(rn.ok && compare_cal(outh.string(), outh_nock.string(), bit, mr) && bit, "HESSDOWN: checkpointing does not change the result (bit identical; pending row buffers are saved, not flushed)");
        amp::AmpCalReader rh_r, rr; std::string e2;
        CHECK(rh_r.open(outh.string(), &e2) && rr.open(ref.string(), &e2), "open HESSDOWN + reference outputs");
        const std::vector<std::string> overlays = { outh.string(), outh_nock.string() };
        const auto merged = (work / "merged-hd.ampcal").string();
        CHECK(!amp::amp_merge_token_slices(overlays, merged, &e2) && e2.find("HESSDOWN") != std::string::npos, "token merge rejects overlays before payload reads");
        CHECK(!amp::amp_merge_calibrations(overlays, merged, &e2) && e2.find("HESSDOWN") != std::string::npos, "layer merge rejects overlays");
        size_t n5 = 0;
        for (const auto & te : rh_r.meta().hess_toc) {
            if (te.kind != amp::AMP_HESS_MOE_SUBSET_FULL) continue;
            ++n5;
            amp::AmpHessGroupData g, gr;
            CHECK(rh_r.load_hess_group(te.group_id, g, &e2) && rr.load_hess_group(rr.find_group_for_tensor(g.rep_name), gr, &e2), "load subset + reference down group");
            CHECK(g.rep_name.find("ffn_down_exps") != std::string::npos && g.subset_ids == std::vector<int32_t>({ 1, 3 }) && g.expert_triu_f32.size() == 2u * 1024u * 1025u / 2u, "subset group holds experts 1 and 3 of the down projection");
            CHECK(g.raw_expert_counts == gr.raw_expert_counts && g.expert_counts == gr.expert_counts, "routing counts equal the normal calibration's (every event counted)");
            // the subset Gram must equal the normal run's own measurement of the same expert (fp32 rank-k vs fp64 sums):
            // K=1024 here, so the normal run keeps a full per-expert Gram (PER_EXPERT_FULL); otherwise its diagonal (DIAG_ONLY)
            const size_t tri = 1024u * 1025u / 2u;
            double worst = 0.0, scale = 0.0;
            const bool ref_full = gr.kind == amp::AMP_HESS_MOE_PER_EXPERT_FULL;
            CHECK(ref_full || gr.kind == amp::AMP_HESS_DIAG_ONLY, "reference down group is per-expert full or diagonal");
            for (int s2 = 0; s2 < 2; ++s2) {
                const int64_t ex = g.subset_ids[(size_t) s2];
                for (size_t i = 0; i < tri; ++i) scale = std::max(scale, (double) std::fabs(g.expert_triu_f32[(size_t) s2 * tri + i]));
                size_t idx = 0;
                for (int64_t r = 0; r < 1024; ++r) {
                    for (int64_t c2 = r; c2 < 1024; ++c2, ++idx) {
                        if (!ref_full && c2 != r) continue;
                        const double dv = g.expert_triu_f32[(size_t) s2 * tri + idx];
                        const double rv = ref_full ? (double) gr.expert_triu_f32[(size_t) ex * tri + idx] : gr.diag_f64[(size_t) ex * 1024u + (size_t) r];
                        worst = std::max(worst, std::fabs(dv - rv));
                    }
                }
            }
            worst /= std::max(1e-30, scale);
            printf("  HESSDOWN: subset Gram vs the normal run's %s: max abs diff / max entry = %.3g\n", ref_full ? "per-expert full Gram" : "diagonal", worst);
            CHECK(scale > 0.0 && worst < 1e-4, "subset Gram equals the normal calibration's measurement of the same experts");
            std::vector<double> H, d;
            CHECK(amp::AmpCalReader::reconstruct_subset_full(g, 3, 1.0, H, d) && H.size() == 1024u * 1024u, "the overlay reconstructs a full Hessian for expert 3");
        }
        CHECK(n5 == 1u && rh_r.meta().hess_toc.size() == 1u, "a HESSDOWN file holds only the selected subset group");
        { auto cb = co; cb.out_path = (work / "hd_bad.ampcal").string(); cb.run_probe = true; const auto rb = amp::amp_run_calibration(cb); CHECK(!rb.ok && rb.error_msg.find("--no-probe") != std::string::npos, "HESSDOWN refuses the probe"); }
        { amp::HdSelection b2 = hs; b2.entries.push_back({ 5, 0, 0.5 }); const fs::path s2 = work / "hd2.hdsel"; amp::hd_write_selection(s2.string(), b2, &e);
          auto cb = co; cb.out_path = (work / "hd_bad2.ampcal").string(); cb.hessdown_select_path = s2.string(); const auto rb = amp::amp_run_calibration(cb);
          CHECK(!rb.ok && rb.error_msg.find("layer 5") != std::string::npos, "HESSDOWN refuses a layer the model does not have"); }
        { amp::HdSelection b3 = hs; b3.entries.push_back({ 0, 4, 0.5 }); const fs::path s3 = work / "hd3.hdsel"; amp::hd_write_selection(s3.string(), b3, &e);
          auto cb = co; cb.out_path = (work / "hd_bad3.ampcal").string(); cb.hessdown_select_path = s3.string(); const auto rb = amp::amp_run_calibration(cb);
          CHECK(!rb.ok && rb.error_msg.find("out of range") != std::string::npos, "HESSDOWN refuses an expert id >= n_experts"); }
        {   // shard 1/2 keeps only rank 1 (expert 1)
            auto cs = co; cs.out_path = (work / "hd_s1.ampcal").string(); cs.hessdown_shard_i = 1; cs.hessdown_shard_n = 2;
            const auto rs = amp::amp_run_calibration(cs);
            amp::AmpCalReader r1; amp::AmpHessGroupData g1;
            CHECK(rs.ok && r1.open(cs.out_path, &e2) && r1.load_hess_group(r1.meta().hess_toc[0].group_id, g1, &e2) && g1.subset_ids == std::vector<int32_t>({ 1 }), "shard 1/2 holds rank-1 expert only");
            amp::HdOverlay ov; std::vector<double> H, d;
            CHECK(ov.open({ outh.string(), cs.out_path }, rh_r.meta().model_sha256, &e2) && ov.lookup(g1.rep_name, 1024, 4, 1, 1.0, H, d, &e2) == -1, "an expert in two overlay files is an error");
        }
#ifndef _WIN32
        {   // kill after checkpoint 2, then resume: equal to the uninterrupted HESSDOWN run
            const pid_t pid = spawn_child(model, txt, outh_k, 2400, 300, 2, "AMP_CAL_TEST_HESSDOWN_SEL=" + sel.string());
            int st = 0;
            CHECK(pid > 0 && waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 137, "HESSDOWN child dies after checkpoint 2");
            auto cr = co; cr.out_path = outh_k.string();
            auto changed = hs;
            changed.entries[0].expert = 2;
            auto other = cr;
            other.hessdown_select_path = (work / "changed.hdsel").string();
            CHECK(amp::hd_write_selection(other.hessdown_select_path, changed, &e), "write changed selection");
            const auto rejected = amp::amp_run_calibration(other);
            CHECK(!rejected.ok && rejected.error_msg.find("options differ") != std::string::npos, "same-size selection change refuses resume");
            other = cr;
            other.hessdown_buf_rows = 64;
            const auto resized = amp::amp_run_calibration(other);
            CHECK(!resized.ok && resized.error_msg.find("options differ") != std::string::npos, "buffer size change refuses resume");
            const auto rr2 = amp::amp_run_calibration(cr);
            if (!rr2.ok) fprintf(stderr, "  hessdown resume error: %s\n", rr2.error_msg.c_str());
            bool b2 = false; double m2 = 0;
            CHECK(rr2.ok && rr2.resumed && compare_cal(outh_k.string(), outh.string(), b2, m2) && (b2 || m2 < 1e-6), "HESSDOWN resume equals the uninterrupted run");
        }
#endif
    }

    {   // Double-buffered async checkpoint writer: mutate live buffer immediately after submit, verify bit-exact recovery.
        const fs::path ap = work / "async_db.ampcal.ckpt";
        std::vector<double> buf(1024 * 64, 0.0);
        for (size_t i = 0; i < buf.size(); ++i) buf[i] = (double) i * 0.25 + 1.0;
        amp::CkptHeader h;
        h.arch = "test"; h.total_toks = 1234; h.phase = 0;
        amp::CkptGroup g;
        g.gid = 0; g.kind = 1; g.K = 8; g.n_experts = 1; g.rep_name = "blk.0.attn_q.weight";
        g.n_triu = buf.size();
        h.groups.push_back(g);
        amp::AmpAsyncCkptWriter aw;
        amp::AmpAsyncCkptResult r_prev, r_sync;
        const std::vector<amp::CkptSpan> sp = { { buf.data(), buf.size() * sizeof(double) } };
        const bool ok1 = aw.submit(ap.string(), h, sp, /*no_replace=*/true, /*allow_async=*/true, &r_prev, &r_sync, /*min_headroom_bytes=*/64ULL << 20);
        CHECK(ok1, "async checkpoint submit #1 succeeded");
        // Immediately mutate the live buffer (simulating Pass-1 continuing compute while disk write runs).
        std::fill(buf.begin(), buf.end(), -999.0);
        amp::AmpAsyncCkptResult r_fin;
        CHECK(aw.flush(&r_fin) && r_fin.ok, "async checkpoint flush #1 succeeded");
        amp::CkptReader rr;
        amp::CkptHeader hr;
        std::string re;
        CHECK(rr.open(ap.string(), hr, &re), "async checkpoint opens cleanly");
        std::vector<double> got(buf.size(), 0.0);
        CHECK(rr.read_payload(hr, { { got.data(), got.size() * sizeof(double) } }, &re), "async checkpoint payload reads cleanly");
        bool exact = true;
        for (size_t i = 0; i < got.size(); ++i) {
            if (got[i] != (double) i * 0.25 + 1.0) { exact = false; break; }
        }
        CHECK(exact, "async checkpoint preserved pre-mutation snapshot bit-for-bit");
        rr.close();
        // Verify explicit sync fallback when allow_async=false.
        h.total_toks = 5678;
        const bool ok2 = aw.submit(ap.string(), h, sp, /*no_replace=*/false, /*allow_async=*/false, &r_prev, &r_sync);
        CHECK(ok2 && !r_sync.submitted_async && r_sync.ok, "sync checkpoint fallback overwrote cleanly");
        CHECK(aw.flush(nullptr), "async writer clean flush on exit");
    }

    fs::remove_all(work);
    printf(g_failures == 0 ? "ALL PASSED\n" : "FAILURES: %d\n", g_failures);
    return g_failures == 0 ? 0 : 1;
}
