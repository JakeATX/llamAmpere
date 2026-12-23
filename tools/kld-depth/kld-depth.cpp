// llama-kld-depth: position-resolved KL divergence of one KV-cache configuration against a base.
//
// The stock `llama-perplexity --kl-divergence` scores only the second half of every chunk and stores a
// dense uint16 log-prob record per position, which at 150K tokens x 248K vocabulary is tens of GB. This
// tool feeds ONE long sequence (the file, truncated to -c tokens) through the model in -b sized batches,
// scores every KLD_STRIDE-th position as it goes, and buckets the results by absolute position so the
// error of a quantized cache can be read off at 10K / 25K / 50K / ... depth.
//
// Base records are sparse: for each scored position the tokens whose base log-prob is above -16 (the same
// cutoff the perplexity tool applies inside its KLD sum), plus the base NLL of the actual next token and the
// base argmax. This truncated sum follows the perplexity cutoff, but is not full-vocabulary KL.
// KLD_FULL_VOCAB=1 stores dense double log-probabilities without a cutoff.
//
// All ordinary flags are the perplexity tool's (-m -f -c -b -ub -t -tb -ngl -fa -ctk -ctv ...). Extras via env:
//   KLD_MODE=write|read   write the base file (default read)
//   KLD_BASE=<path>       base record file (required)
//   KLD_STRIDE=<n>        score every n-th position (default 1); must match between write and read
//   KLD_SCORE_BATCH=<w>   from the first scored position on, decode in batches of w tokens (default 0 = n_batch
//                         throughout): the prefix prefills at -b/-ub, the scored region runs at a serving-like verify
//                         width (e.g. 8 = drafter round, 33 = copy round), so width effects show at a deep prefix
//   KLD_OUT=<csv>         per-position CSV (read mode)
//   KLD_BINS=a,b,c,...    bin upper edges in tokens (default 10240,25600,51200,76800,102400,128000,153600)
//   KLD_SJKVARN_IDLE_EVERY=n compress adaptive SJ-KVaRN after every n input tokens (default 0/off)
//   KLD_FULL_VOCAB=1     dense double log-probabilities, exact token/config validation
//   KLD_TOP10_AGREE=1     full mode, read: also AGREE@10 (base/q top-10 set overlap) per position (CSV column agree10
//                         after ear) and a second per-bin table of mean KL@10, EAR@10, AGREE@10, EAR. Unset = the
//                         output is unchanged.
//   KLD_EAR_METRICS=1     full mode, read: also report EAR@50, KL@50, sampler-aware EAR (independent top-k/temp/top-p/min-p
//                         on base and student), and AGREE@20 (CSV columns kl50,ear50,ear_sampler,agree20 + summary table).
//                         Sampler defaults: KLD_SAMPLER_TOPK=20, KLD_SAMPLER_TEMP=1.0, KLD_SAMPLER_TOPP=0.95, KLD_SAMPLER_MINP=0.0.
//                         Unset = output is unchanged.
//   KLD_FLIP_DIAG=1       read: append CSV columns base_p_top,flip_p90,base_margin,base_margin_is_lb (trimmed 1%% KLD & flip_p90%% always print in bin table).
//   KLD_MASS_METRICS=1    full mode, read: append tail-lumped mass-clipped KL columns kl_top20,kl_top100,kl_p95,kl_p99
//                         (non-renormalized: penalizes mass leaking outside reference top-K / nucleus support) + summary table.
//                         Unset = output is unchanged.
//   KLD_CONTRACT=<text>   required in full mode; caller model/config identity (exclude cache type)
//   KLD_MAX_TOKENS=<n>    use at most n tokens of the file (default: the context size)
//   KLD_INPUT_IDS=<path>  read the sequence as raw int32 token IDs instead of tokenizing -f (exact replay of a
//                         recorded trajectory, e.g. tokens.i32)
//   KLD_SCORE_MASK=<path> one uint8 (0/1) per input token: position i is scored only if mask[i] = 1 (position i
//                         predicts token i+1, so a trajectory's score_mask.u8 selects the generated region);
//                         must have the same length as the input before KLD_MAX_TOKENS truncation

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "kld-topk.h"
#include "../../src/llama-ext.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <cerrno>
#include <climits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static const char * KLD_MAGIC = "KLDDPTH1";
static const float  KLD_LOGP_CUTOFF = -16.0f;

struct base_header {
    char    magic[8];
    int32_t n_vocab;
    int32_t stride;
    int32_t n_tokens;
    int32_t n_records;
};

struct sparse_record {
    int32_t pos;        // position whose NEXT token is predicted
    int32_t tok;        // that next token
    float   nll;        // -log p_base(tok)
    int32_t top;        // base argmax
    std::vector<int32_t> ids;
    std::vector<float>   logp;
    std::vector<double> full_logp;
};

struct pos_result {
    int32_t pos;
    int32_t tok;
    float   kld;
    float   p_diff;     // p_q(tok) - p_base(tok)
    float   nll;        // -log p_q(tok)
    float   nll_base;
    int     same_top;
    float   base_p_top        = 0.0f;
    float   base_margin       = NAN;
    int     base_margin_is_lb = 0;
    int     flip_p90          = 0;
    double  kl10 = NAN; // full mode only (kld-topk.h)
    double  ear10 = NAN;
    double  ear = NAN;
    double  agree10 = NAN; // KLD_TOP10_AGREE=1 only
    double  kl50 = NAN;        // KLD_EAR_METRICS=1 only
    double  ear50 = NAN;       // KLD_EAR_METRICS=1 only
    double  ear_sampler = NAN; // KLD_EAR_METRICS=1 only
    double  agree20 = NAN;     // KLD_EAR_METRICS=1 only
    double  kl_top20 = NAN;    // KLD_MASS_METRICS=1 only
    double  kl_top100 = NAN;   // KLD_MASS_METRICS=1 only
    double  kl_p95 = NAN;      // KLD_MASS_METRICS=1 only
    double  kl_p99 = NAN;      // KLD_MASS_METRICS=1 only
};

static bool kld_top10_agree() {
    static const bool on = [] {
        const char * e = getenv("KLD_TOP10_AGREE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static bool kld_ear_metrics() {
    static const bool on = [] {
        const char * e = getenv("KLD_EAR_METRICS");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static bool kld_flip_diag() {
    static const bool on = [] {
        const char * e = getenv("KLD_FLIP_DIAG");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static bool kld_mass_metrics() {
    static const bool on = [] {
        const char * e = getenv("KLD_MASS_METRICS");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static double double_env(const char * name, double fallback) {
    const char * value = getenv(name);
    if (!value || !*value) return fallback;
    char * end = nullptr;
    errno = 0;
    const double result = strtod(value, &end);
    if (errno || !end || *end || !std::isfinite(result)) {
        LOG_ERR("%s must be a finite number\n", name);
        exit(1);
    }
    return result;
}

static kld_topk::sampler_params kld_sampler_params() {
    static const kld_topk::sampler_params sp = [] {
        kld_topk::sampler_params s;
        const char * ek = getenv("KLD_SAMPLER_TOPK");
        if (ek && *ek) {
            s.top_k = atoi(ek);
            if (s.top_k < 1) s.top_k = 1;
            if (s.top_k > kld_topk::MAX_SAMPLER_K) s.top_k = kld_topk::MAX_SAMPLER_K;
        }
        s.temp  = double_env("KLD_SAMPLER_TEMP", 1.0);
        s.top_p = double_env("KLD_SAMPLER_TOPP", 0.95);
        s.min_p = double_env("KLD_SAMPLER_MINP", 0.0);
        return s;
    }();
    return sp;
}

static int integer_env(const char * name, int fallback, int minimum = 1) {
    const char * value = getenv(name);
    if (!value) return fallback;
    char * end = nullptr;
    errno = 0;
    const long result = strtol(value, &end, 10);
    if (errno || !*value || *end || result < minimum || result > INT_MAX) {
        LOG_ERR("%s must be an integer in [%d, %d]\n", name, minimum, INT_MAX);
        exit(1);
    }
    return (int) result;
}

static std::vector<int> parse_bins(const char * s) {
    std::vector<int> bins;
    if (!s || !*s) {
        bins = {10240, 25600, 51200, 76800, 102400, 128000, 153600};
        return bins;
    }
    std::string str(s);
    size_t start = 0;
    while (start < str.size()) {
        size_t comma = str.find(',', start);
        if (comma == std::string::npos) comma = str.size();
        bins.push_back(atoi(str.substr(start, comma - start).c_str()));
        start = comma + 1;
    }
    return bins;
}

// log-softmax pieces for one row
static void row_max_lse(const float * logits, int n_vocab, float & max_logit, int & imax, double & lse, bool full = false) {
    max_logit = logits[0];
    imax = 0;
    for (int i = 0; i < n_vocab; ++i) {
        if (!std::isfinite(logits[i])) {
            max_logit = NAN; lse = NAN; return;
        }
        if (logits[i] > max_logit) { max_logit = logits[i]; imax = i; }
    }
    double sum_exp = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        sum_exp += full ? exp((double) logits[i] - max_logit) : expf(logits[i] - max_logit);
    }
    lse = log(sum_exp);
}

static void make_record(const float * logits, int n_vocab, int32_t pos, int32_t tok, sparse_record & rec, bool full) {
    float max_logit; int imax; double lse;
    row_max_lse(logits, n_vocab, max_logit, imax, lse, full);
    const float shift = (float) (max_logit + lse);
    rec.pos = pos;
    rec.tok = tok;
    rec.nll = shift - logits[tok];
    rec.top = imax;
    if (full) {
        const double shift_full = (double) max_logit + lse;
        rec.nll = shift_full - logits[tok];
        rec.full_logp.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) rec.full_logp[i] = (double) logits[i] - shift_full;
        return;
    }
    rec.ids.clear();
    rec.logp.clear();
    for (int i = 0; i < n_vocab; ++i) {
        const float lp = logits[i] - shift;
        if (lp > KLD_LOGP_CUTOFF) {
            rec.ids.push_back(i);
            rec.logp.push_back(lp);
        }
    }
}

static pos_result score_record(const float * logits, int n_vocab, const sparse_record & rec, bool full) {
    float max_logit; int imax; double lse;
    row_max_lse(logits, n_vocab, max_logit, imax, lse, full);
    const float shift = (float) (max_logit + lse);
    double kld = 0.0;
    for (size_t k = 0; k < rec.ids.size(); ++k) {
        const float lp_base = rec.logp[k];
        const float lp_q    = logits[rec.ids[k]] - shift;
        kld += expf(lp_base) * (double) (lp_base - lp_q);
    }
    double ear = NAN, kl10 = NAN, ear10 = NAN, agree10 = NAN;
    double kl50 = NAN, ear50 = NAN, ear_sampler = NAN, agree20 = NAN;
    double kl_top20 = NAN, kl_top100 = NAN, kl_p95 = NAN, kl_p99 = NAN;
    float base_margin = NAN;
    int   base_margin_is_lb = 0;
    if (full) {
        const double shift_full = (double) max_logit + lse;
        kld_topk::top_k top, qtop;
        const bool want_agree = kld_top10_agree();
        const bool want_ear   = kld_ear_metrics();
        const bool want_mass  = kld_mass_metrics();
        kld_topk::top_k_n<50> top50;
        kld_topk::top_k_n<20> ptop20, qtop20;
        std::vector<double> lq_full;
        if (want_mass) {
            lq_full.resize(n_vocab);
        }
        double top1_lp = -INFINITY, top2_lp = -INFINITY;
        ear = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            const double lp = rec.full_logp[i];
            const double lq = (double) logits[i] - shift_full;
            if (want_mass) {
                lq_full[i] = lq;
            }
            kld += exp(lp) * (lp - lq);
            ear += exp(lp < lq ? lp : lq);
            if (i == rec.top) {
                top1_lp = lp;
            } else if (lp > top2_lp) {
                top2_lp = lp;
            }
            top.push(i, (float) lp);
            if (want_agree) {
                qtop.push(i, (float) lq);
            }
            if (want_ear) {
                top50.push(i, (float) lp);
                ptop20.push(i, (float) lp);
                qtop20.push(i, (float) lq);
            }
        }
        if (want_agree) {
            agree10 = kld_topk::agree(top, qtop);
        }
        float tq[kld_topk::K];
        for (int k = 0; k < top.n; ++k) tq[k] = (float) ((double) logits[top.id[k]] - shift_full);
        const kld_topk::result t = kld_topk::over(top.lp, tq, top.n);
        kl10 = t.kl; ear10 = t.ear;
        if (want_ear) {
            float tq50[50];
            for (int k = 0; k < top50.n; ++k) tq50[k] = (float) ((double) logits[top50.id[k]] - shift_full);
            const kld_topk::result t50 = kld_topk::over(top50.lp, tq50, top50.n);
            kl50 = t50.kl;
            ear50 = t50.ear;
            agree20 = kld_topk::agree_n<20>(ptop20, qtop20);
            const kld_topk::sampler_params sp = kld_sampler_params();
            const kld_topk::sampler_dist dp = (sp.top_k <= 20)
                ? kld_topk::apply_sampler_from_topk(ptop20, sp)
                : kld_topk::apply_sampler(rec.full_logp.data(), n_vocab, sp);
            const kld_topk::sampler_dist dq = (sp.top_k <= 20)
                ? kld_topk::apply_sampler_from_topk(qtop20, sp)
                : kld_topk::apply_sampler(logits, n_vocab, sp);
            ear_sampler = kld_topk::sampler_ear(dp, dq);
        }
        if (want_mass) {
            const kld_topk::mass_kl_result mk = kld_topk::compute_mass_kl(rec.full_logp.data(), lq_full.data(), n_vocab);
            kl_top20  = mk.kl_top20;
            kl_top100 = mk.kl_top100;
            kl_p95    = mk.kl_p95;
            kl_p99    = mk.kl_p99;
        }
        if (std::isfinite(top1_lp) && std::isfinite(top2_lp)) {
            base_margin = (float) std::max(0.0, top1_lp - top2_lp);
        }
    } else {
        bool found_top1 = false, found_top2 = false;
        float top1_lp = -INFINITY, top2_lp = -INFINITY;
        for (size_t k = 0; k < rec.ids.size(); ++k) {
            if (rec.ids[k] == rec.top) {
                found_top1 = true;
                top1_lp = rec.logp[k];
            } else if (!found_top2 || rec.logp[k] > top2_lp) {
                found_top2 = true;
                top2_lp = rec.logp[k];
            }
        }
        if (found_top1) {
            base_margin = found_top2
                ? std::max(0.0f, top1_lp - top2_lp)
                : std::max(0.0f, top1_lp - (float) KLD_LOGP_CUTOFF);
            base_margin_is_lb = found_top2 ? 0 : 1;
        }
    }
    pos_result r;
    r.kl10 = kl10; r.ear10 = ear10; r.ear = ear; r.agree10 = agree10;
    r.kl50 = kl50; r.ear50 = ear50; r.ear_sampler = ear_sampler; r.agree20 = agree20;
    r.kl_top20 = kl_top20; r.kl_top100 = kl_top100; r.kl_p95 = kl_p95; r.kl_p99 = kl_p99;
    r.pos               = rec.pos;
    r.tok               = rec.tok;
    r.kld               = (float) kld;
    r.nll               = (full ? (double) max_logit + lse : shift) - logits[rec.tok];
    r.nll_base          = rec.nll;
    r.p_diff            = expf(-r.nll) - expf(-r.nll_base);
    r.same_top          = imax == rec.top ? 1 : 0;
    r.base_margin       = base_margin;
    r.base_margin_is_lb = base_margin_is_lb;
    float base_p_top = 0.0f;
    if (full) {
        if (rec.top >= 0 && rec.top < (int32_t) rec.full_logp.size()) {
            base_p_top = (float) exp(rec.full_logp[(size_t) rec.top]);
        }
    } else {
        const auto it = std::lower_bound(rec.ids.begin(), rec.ids.end(), rec.top);
        if (it != rec.ids.end() && *it == rec.top) {
            base_p_top = expf(rec.logp[(size_t) (it - rec.ids.begin())]);
        }
    }
    r.base_p_top = base_p_top;
    r.flip_p90   = (base_p_top >= 0.90f && imax != rec.top) ? 1 : 0;
    return r;
}

static void write_record(std::ofstream & out, const sparse_record & rec, bool full) {
    const int32_t n = full ? (int32_t) rec.full_logp.size() : (int32_t) rec.ids.size();
    out.write((const char *) &rec.pos, sizeof(rec.pos));
    out.write((const char *) &rec.tok, sizeof(rec.tok));
    out.write((const char *) &rec.nll, sizeof(rec.nll));
    out.write((const char *) &rec.top, sizeof(rec.top));
    out.write((const char *) &n, sizeof(n));
    if (full) {
        out.write((const char *) rec.full_logp.data(), n * sizeof(double));
        return;
    }
    out.write((const char *) rec.ids.data(),  n * sizeof(int32_t));
    out.write((const char *) rec.logp.data(), n * sizeof(float));
}

static bool read_record(std::ifstream & in, sparse_record & rec, int n_vocab, bool full) {
    int32_t n = 0;
    if (!in.read((char *) &rec.pos, sizeof(rec.pos))) return false;
    in.read((char *) &rec.tok, sizeof(rec.tok));
    in.read((char *) &rec.nll, sizeof(rec.nll));
    in.read((char *) &rec.top, sizeof(rec.top));
    in.read((char *) &n, sizeof(n));
    if (!in || n < 0 || n > n_vocab || rec.tok < 0 || rec.tok >= n_vocab ||
        rec.top < 0 || rec.top >= n_vocab || !std::isfinite(rec.nll)) return false;
    if (full) {
        if (n != n_vocab) return false;
        rec.full_logp.resize(n);
        in.read((char *) rec.full_logp.data(), n * sizeof(double));
        for (double lp : rec.full_logp) if (!std::isfinite(lp) || lp > 0) return false;
        return (bool) in;
    }
    rec.ids.resize(n);
    rec.logp.resize(n);
    in.read((char *) rec.ids.data(),  n * sizeof(int32_t));
    in.read((char *) rec.logp.data(), n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        if (rec.ids[i] < 0 || rec.ids[i] >= n_vocab || !std::isfinite(rec.logp[i]) ||
            (i > 0 && rec.ids[i] <= rec.ids[i - 1])) return false;
    }
    return (bool) in;
}

static double quantile(std::vector<float> & v, double q) {
    if (v.empty()) return 0.0;
    const size_t k = std::min(v.size() - 1, (size_t) (q * (v.size() - 1) + 0.5));
    return v[k];
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_ctx   = 153600;
    params.n_batch = 4096;
    params.n_ubatch = 1024;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_PERPLEXITY)) {
        return 1;
    }

    common_init();

    const char * env_mode   = getenv("KLD_MODE");
    const char * env_base   = getenv("KLD_BASE");
    const char * env_out    = getenv("KLD_OUT");
    const char * env_bins   = getenv("KLD_BINS");

    const bool full = getenv("KLD_FULL_VOCAB") && strcmp(getenv("KLD_FULL_VOCAB"), "1") == 0;
    const char * contract_env = getenv("KLD_CONTRACT");
    const std::string contract = contract_env ? contract_env : "";
    if (full && (contract.empty() || contract.size() > 65536)) {
        LOG_ERR("full mode requires KLD_CONTRACT of 1..65536 bytes\n"); return 1;
    }
    if (env_mode && strcmp(env_mode, "write") && strcmp(env_mode, "read")) {
        LOG_ERR("KLD_MODE must be write or read\n"); return 1;
    }
    const char * magic = full ? "KLDDPTH2" : KLD_MAGIC;
    const bool write_mode = env_mode && strcmp(env_mode, "write") == 0;
    if (!env_base || !*env_base) {
        LOG_ERR("KLD_BASE is required\n");
        return 1;
    }
    const int stride = integer_env("KLD_STRIDE", 1);
    const std::vector<int> bins = parse_bins(env_bins);
    const int idle_every = integer_env("KLD_SJKVARN_IDLE_EVERY", 0, 0);
    if (idle_every && (params.n_batch <= 0 || idle_every % params.n_batch != 0)) {
        LOG_ERR("KLD_SJKVARN_IDLE_EVERY must be a multiple of batch size\n"); return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (!model || !ctx) {
        LOG_ERR("failed to load model / create context\n");
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_ctx   = llama_n_ctx(ctx);
    const bool add_bos = llama_vocab_get_add_bos(vocab);

    std::vector<llama_token> tokens;
    if (const char * input_ids = getenv("KLD_INPUT_IDS")) {
        std::ifstream input(input_ids, std::ios::binary | std::ios::ate);
        const auto bytes = input ? (long long) input.tellg() : -1;
        if (bytes < 2*(long long) sizeof(llama_token) || bytes > 64ll*1024*1024 || bytes % sizeof(llama_token) != 0) {
            LOG_ERR("invalid input token file %s\n", input_ids); return 1;
        }
        tokens.resize((size_t) bytes / sizeof(llama_token));
        input.seekg(0);
        input.read((char *) tokens.data(), bytes);
        if (!input || std::any_of(tokens.begin(), tokens.end(), [n_vocab](llama_token t) { return t < 0 || t >= n_vocab; })) {
            LOG_ERR("invalid input token IDs in %s\n", input_ids); return 1;
        }
    } else {
        tokens = common_tokenize(ctx, params.prompt, add_bos, true);
    }
    std::vector<unsigned char> score_mask(tokens.size(), 1);
    if (const char * mask_path = getenv("KLD_SCORE_MASK")) {
        std::ifstream mask_in(mask_path, std::ios::binary | std::ios::ate);
        if (!mask_in || (long long) mask_in.tellg() != (long long) tokens.size()) {
            LOG_ERR("score mask %s length does not match the %zu input tokens\n", mask_path, tokens.size()); return 1;
        }
        mask_in.seekg(0);
        mask_in.read((char *) score_mask.data(), (std::streamsize) score_mask.size());
        if (!mask_in || std::any_of(score_mask.begin(), score_mask.end(), [](unsigned char x) { return x > 1; })) {
            LOG_ERR("invalid score mask %s\n", mask_path); return 1;
        }
    }
    int n_tokens = (int) tokens.size();
    const int max_tokens = integer_env("KLD_MAX_TOKENS", n_ctx);
    if (n_tokens > std::min(n_ctx, max_tokens)) {
        n_tokens = std::min(n_ctx, max_tokens);
        tokens.resize(n_tokens);
        score_mask.resize(n_tokens);
    }
    LOG_INF("%s: n_vocab=%d n_ctx=%d file tokens used=%d stride=%d mode=%s base=%s\n", __func__,
            n_vocab, n_ctx, n_tokens, stride, write_mode ? "write" : "read", env_base);
    if (n_tokens < 2) {
        LOG_ERR("not enough tokens\n");
        return 1;
    }

    std::ofstream base_out;
    std::ifstream base_in;
    base_header hdr;
    if (write_mode) {
        base_out.open(env_base, std::ios::binary);
        if (!base_out) { LOG_ERR("cannot open %s for writing\n", env_base); return 1; }
        memset(&hdr, 0, sizeof(hdr));
        memcpy(hdr.magic, magic, 8);
        hdr.n_vocab = n_vocab; hdr.stride = stride; hdr.n_tokens = n_tokens; hdr.n_records = 0;
        base_out.write((const char *) &hdr, sizeof(hdr));
    } else {
        base_in.open(env_base, std::ios::binary);
        if (!base_in) { LOG_ERR("cannot open %s\n", env_base); return 1; }
        base_in.read((char *) &hdr, sizeof(hdr));
        if (!base_in || memcmp(hdr.magic, magic, 8) != 0) { LOG_ERR("bad base file\n"); return 1; }
        if (hdr.n_vocab != n_vocab || hdr.stride != stride || hdr.n_tokens != n_tokens) {
            LOG_ERR("base mismatch: n_vocab %d/%d stride %d/%d n_tokens %d/%d\n",
                    hdr.n_vocab, n_vocab, hdr.stride, stride, hdr.n_tokens, n_tokens);
            return 1;
        }
    }

    int32_t expected_records = 0;
    for (int i = 0; i + 1 < n_tokens; ++i) { expected_records += (i % stride == 0 && score_mask[i]); }
    if (!write_mode && hdr.n_records != expected_records) {
        LOG_ERR("base record count mismatch or incomplete file\n"); return 1;
    }
    if (full) {
        const int32_t config[4] = {(int32_t) llama_n_batch(ctx), (int32_t) llama_n_ubatch(ctx),
                                  n_ctx, (int32_t) contract.size()};
        if (write_mode) {
            base_out.write((const char *) config, sizeof(config));
            base_out.write(contract.data(), contract.size());
            base_out.write((const char *) tokens.data(), tokens.size() * sizeof(llama_token));
        } else {
            int32_t saved[4];
            base_in.read((char *) saved, sizeof(saved));
            // INKE21: KLD_STUDENT_UB_ANY=1 lets the student run a different -ub than the teacher (batch/context/contract still checked)
            static const bool ub_any = getenv("KLD_STUDENT_UB_ANY") && atoi(getenv("KLD_STUDENT_UB_ANY")) != 0;
            if (ub_any && saved[1] != config[1]) {
                LOG_INF("KLD_STUDENT_UB_ANY: student -ub %d vs teacher -ub %d waived (batch, context, contract, token stream still checked)\n", config[1], saved[1]);
                saved[1] = config[1];
            }
            // UBSTEP: KLD_STUDENT_BATCH_ANY=1 also lets the student run a different -b (prompt ubatches above the teacher's
            // -b, e.g. -b 4096 -ub 1536 against a -b 512 teacher); the token stream, context and contract stay checked
            static const bool batch_any = getenv("KLD_STUDENT_BATCH_ANY") && atoi(getenv("KLD_STUDENT_BATCH_ANY")) != 0;
            if (batch_any && saved[0] != config[0]) {
                LOG_INF("KLD_STUDENT_BATCH_ANY: student -b %d vs teacher -b %d waived (context, contract, token stream still checked)\n", config[0], saved[0]);
                saved[0] = config[0];
            }
            if (!base_in || memcmp(config, saved, sizeof(config))) {
                LOG_ERR("base batch/ubatch/context/contract length mismatch\n"); return 1;
            }
            std::string saved_contract(contract.size(), '\0');
            std::vector<llama_token> saved_tokens(tokens.size());
            base_in.read(&saved_contract[0], saved_contract.size());
            base_in.read((char *) saved_tokens.data(), saved_tokens.size() * sizeof(llama_token));
            if (!base_in || saved_contract != contract || saved_tokens != tokens) {
                LOG_ERR("base model/config contract or exact token stream mismatch\n"); return 1;
            }
        }
    }

    const int n_batch = params.n_batch;
    llama_batch batch = llama_batch_init(n_batch, 0, 1);
    llama_memory_clear(llama_get_memory(ctx), true);

    const int n_threads = std::max(1, params.cpuparams.n_threads > 0 ? params.cpuparams.n_threads : 8);
    std::vector<pos_result> results;
    int32_t n_records = 0;
    const auto t_start = ggml_time_us();

    // KLD_SCORE_BATCH: the scored region decodes w tokens per batch (the prefix keeps n_batch)
    const int score_batch = std::min(n_batch, integer_env("KLD_SCORE_BATCH", 0, 0));
    int first_scored = n_tokens;
    for (int i = 0; i < n_tokens; ++i) {
        if (score_mask[i]) { first_scored = i; break; }
    }
    if (score_batch > 0 && score_batch > (int) params.n_ubatch) {
        LOG_WRN("KLD_SCORE_BATCH=%d is wider than -ub %d: the scored batches split at -ub\n", score_batch, (int) params.n_ubatch);
    }
    if (score_batch > 0 && idle_every > 0) {
        LOG_ERR("KLD_SCORE_BATCH and KLD_SJKVARN_IDLE_EVERY do not combine (batch ends no longer meet the idle grid)\n");
        return 1;
    }
    if (score_batch > 0) {
        LOG_INF("KLD_SCORE_BATCH=%d: prefix of %d tokens at -b %d, then batches of %d\n", score_batch, first_scored, n_batch, score_batch);
    }

    const bool decode_tag = integer_env("KLD_DECODE_TAG", 0, 0) == 1;
    if (decode_tag && score_batch <= 0) {
        LOG_ERR("KLD_DECODE_TAG=1 needs KLD_SCORE_BATCH > 0 (only the scored-region batches are tagged): refusing to run an untagged measurement\n");
        return 1;
    }
    if (decode_tag && score_batch > 8) {
        LOG_WRN("KLD_SCORE_BATCH=%d > 8: the Cache-Prior only applies to calls of 1..8 rows, these tagged batches will not get it\n", score_batch);
    }
    int n_tagged = 0, n_tagged_eligible = 0;
    if (decode_tag) {
        LOG_INF("KLD_DECODE_TAG=1: scored batches are tagged GENERATION (use the same setting in every arm)\n");
    } else if (getenv("LLAMA_MOE_CACHE_PRIOR_BONUS") != nullptr || getenv("LLAMA_MOE_CACHE_PRIOR_RAM_BONUS") != nullptr) {
        LOG_WRN("Cache-Prior env set but KLD_DECODE_TAG is not 1: scored batches are untagged, the prior never applies here\n");
    }
    for (int start = 0, end = 0; start < n_tokens; start = end) {
        if (score_batch > 0 && start >= first_scored) {
            end = std::min(n_tokens, start + score_batch);
        } else if (score_batch > 0) {
            end = std::min({n_tokens, start + n_batch, first_scored});
        } else {
            end = std::min(n_tokens, start + n_batch);
        }
        common_batch_clear(batch);
        std::vector<int> scored_idx;   // index within the batch
        for (int i = start; i < end; ++i) {
            const bool want = (i % stride == 0) && (i + 1 < n_tokens) && score_mask[i];
            // a tagged scored batch requests logits for EVERY row (the router needs n_tokens == n_outputs to take the prior);
            // only the masked rows are scored
            const bool tagged_batch = decode_tag && score_batch > 0 && start >= first_scored;
            common_batch_add(batch, tokens[i], i, {0}, want || tagged_batch);
            if (want) scored_idx.push_back(i - start);
        }
        // KLD_DECODE_TAG=1: scored batches are teacher-forced decode steps, tagged GENERATION (the prefix never is). The tag
        // does not depend on any Cache-Prior env: set it identically for baseline and candidate arms, because GENERATION
        // also arms other decode-only features (the lossy --moe-keep-map trunk keep) and the arms must differ only in the prior.
        if (score_batch > 0 && start >= first_scored && decode_tag) {
            llama_set_next_decode_phase(ctx, LLAMA_DECODE_PHASE_GENERATION);
            n_tagged++;
            if (end - start <= 64) {
                n_tagged_eligible++;
            }
        }
        if (llama_decode(ctx, batch) != 0) {
            LOG_ERR("llama_decode failed at start=%d\n", start);
            return 1;
        }
        // The getter synchronizes and reorders shared context state. Call it only
        // on this thread; the returned rows stay valid until the next decode.
        const int n_scored = (int) scored_idx.size();
        std::vector<const float *> scored_logits(n_scored);
        for (int k = 0; k < n_scored; ++k) {
            scored_logits[k] = llama_get_logits_ith(ctx, scored_idx[k]);
            if (!scored_logits[k]) {
                LOG_ERR("missing logits at pos=%d\n", start + scored_idx[k]); return 1;
            }
        }
        if (write_mode) {
            std::vector<sparse_record> recs(n_scored);
            std::mutex m; int counter = 0;
            auto work = [&]() {
                while (true) {
                    int k;
                    { std::lock_guard<std::mutex> lock(m); k = counter++; }
                    if (k >= n_scored) break;
                    const int bi = scored_idx[k];
                    const float * logits = scored_logits[k];
                    make_record(logits, n_vocab, start + bi, tokens[start + bi + 1], recs[k], full);
                }
            };
            std::vector<std::thread> th;
            for (int t = 1; t < n_threads; ++t) th.emplace_back(work);
            work();
            for (auto & t : th) t.join();
            for (auto & r : recs) {
                if (!std::isfinite(r.nll) || (full && !std::all_of(r.full_logp.begin(), r.full_logp.end(),
                        [](double lp) { return std::isfinite(lp) && lp <= 0; }))) {
                    LOG_ERR("non-finite reference distribution at pos=%d\n", r.pos); return 1;
                }
                write_record(base_out, r, full);
                ++n_records;
            }
        } else {
            std::vector<sparse_record> recs(n_scored);
            for (int k = 0; k < n_scored; ++k) {
                if (!read_record(base_in, recs[k], n_vocab, full)) { LOG_ERR("base file ended early at record %d\n", n_records + k); return 1; }
                if (recs[k].pos != start + scored_idx[k] || recs[k].tok != tokens[start + scored_idx[k] + 1]) {
                    LOG_ERR("base record pos %d != %d\n", recs[k].pos, start + scored_idx[k]); return 1;
                }
            }
            std::vector<pos_result> out(n_scored);
            std::mutex m; int counter = 0;
            auto work = [&]() {
                while (true) {
                    int k;
                    { std::lock_guard<std::mutex> lock(m); k = counter++; }
                    if (k >= n_scored) break;
                    const float * logits = scored_logits[k];
                    out[k] = score_record(logits, n_vocab, recs[k], full);
                }
            };
            std::vector<std::thread> th;
            for (int t = 1; t < n_threads; ++t) th.emplace_back(work);
            work();
            for (auto & t : th) t.join();
            for (const auto & r : out) {
                if (!std::isfinite(r.kld) || !std::isfinite(r.nll)) {
                    LOG_ERR("non-finite candidate distribution at pos=%d\n", r.pos); return 1;
                }
            }
            results.insert(results.end(), out.begin(), out.end());
            n_records += n_scored;
        }
        if (idle_every && end % idle_every == 0) {
            // All logits have been consumed. Teacher forcing has no speculative suffix or checkpoints.
            const int32_t before = llama_sj_kvarn_sealed_end(ctx);
            const int32_t status = llama_sj_kvarn_compress_idle(ctx, 0, end);
            const int32_t after = llama_sj_kvarn_sealed_end(ctx);
            LOG_INF("kld_idle: accepted_end=%d status=%d sealed_before=%d sealed_after=%d\n",
                    end, status, before, after);
            if (status < 0) { LOG_ERR("SJ-KVaRN idle compression failed\n"); return 1; }
        }
        if (write_mode && !base_out) { LOG_ERR("base write failed\n"); return 1; }
        const double el = (ggml_time_us() - t_start) / 1e6;
        LOG_INF("progress: %d / %d tokens, %d records, %.1f s (%.0f tok/s)\n", end, n_tokens, n_records, el, end / el);
    }

    if (write_mode) {
        hdr.n_records = n_records;
        base_out.seekp(0);
        base_out.write((const char *) &hdr, sizeof(hdr));
        base_out.close();
        if (!base_out) { LOG_ERR("base finalization failed\n"); return 1; }
        LOG_INF("wrote %d records to %s\n", n_records, env_base);
    } else {
        if (base_in.peek() != std::ifstream::traits_type::eof()) {
            LOG_ERR("unexpected trailing base records\n"); return 1;
        }
        if (env_out && *env_out) {
            std::ofstream csv(env_out);
            csv << std::setprecision(9);
            const bool agree = kld_top10_agree();
            const bool want_ear = kld_ear_metrics();
            const bool want_flip = kld_flip_diag();
            const bool want_mass = kld_mass_metrics();
            csv << "pos,tok,kld,p_diff,nll_q,nll_base,same_top,kl10,ear10,ear"
                << (agree ? ",agree10" : "")
                << (want_ear ? ",kl50,ear50,ear_sampler,agree20" : "")
                << (want_flip ? ",base_p_top,flip_p90,base_margin,base_margin_is_lb" : "")
                << (want_mass ? ",kl_top20,kl_top100,kl_p95,kl_p99" : "")
                << "\n";
            for (const auto & r : results) {
                csv << r.pos << "," << r.tok << "," << r.kld << "," << r.p_diff << "," << r.nll << "," << r.nll_base << "," << r.same_top << "," << r.kl10 << "," << r.ear10 << "," << r.ear;
                if (agree) {
                    csv << "," << r.agree10;
                }
                if (want_ear) {
                    csv << "," << r.kl50 << "," << r.ear50 << "," << r.ear_sampler << "," << r.agree20;
                }
                if (want_flip) {
                    csv << "," << r.base_p_top << "," << r.flip_p90 << "," << r.base_margin << "," << r.base_margin_is_lb;
                }
                if (want_mass) {
                    csv << "," << r.kl_top20 << "," << r.kl_top100 << "," << r.kl_p95 << "," << r.kl_p99;
                }
                csv << "\n";
            }
            csv.close();
            if (!csv) { LOG_ERR("CSV write failed\n"); return 1; }
        }
        // per-bin summary
        printf("\n== KLD by position bin (records every %d tokens, %d total) ==\n", stride, (int) results.size());
        printf("%-16s %8s %12s %10s %10s %10s %10s %10s %10s %8s %9s %9s %9s %12s %9s %8s\n",
               "bin", "n", "mean_kld", "sem", "median", "p90", "p99", "p99.9", "max", "top1%", "nll_base", "nll_q", "ppl_ratio",
               "trim1_kld", "flip_p90%", "n_p90");
        int lo = 0;
        std::vector<std::pair<int,int>> ranges;
        for (int hi : bins) { ranges.push_back({lo, hi}); lo = hi; }
        ranges.push_back({0, 1 << 30});
        for (size_t b = 0; b < ranges.size(); ++b) {
            const bool all = b + 1 == ranges.size();
            std::vector<float> k; double sk = 0, sk2 = 0, snb = 0, snq = 0; long same = 0, n_p90 = 0, flips_p90 = 0;
            for (const auto & r : results) {
                if (r.pos < ranges[b].first || r.pos >= ranges[b].second) continue;
                k.push_back(r.kld); sk += r.kld; sk2 += (double) r.kld * r.kld; snb += r.nll_base; snq += r.nll; same += r.same_top;
                if (r.base_p_top >= 0.90f) { ++n_p90; flips_p90 += r.flip_p90; }
            }
            if (k.empty()) continue;
            std::sort(k.begin(), k.end());
            const size_t keep_trim = std::max<size_t>(1u, k.size() - k.size() / 100u);
            double sk_trim = 0.0;
            for (size_t i = 0; i < keep_trim; ++i) sk_trim += k[i];
            const double trim1_kld = sk_trim / (double) keep_trim;
            char flip_p90_buf[24];
            if (n_p90 > 0) {
                snprintf(flip_p90_buf, sizeof(flip_p90_buf), "%.3f", 100.0 * (double) flips_p90 / (double) n_p90);
            } else {
                snprintf(flip_p90_buf, sizeof(flip_p90_buf), "N/A");
            }
            const double n = (double) k.size();
            const double mean = sk / n;
            const double var  = std::max(0.0, sk2 / n - mean * mean);
            char name[32];
            if (all) snprintf(name, sizeof(name), "ALL");
            else     snprintf(name, sizeof(name), "%d-%d", ranges[b].first, ranges[b].second);
            printf("%-16s %8zu %12.6f %10.6f %10.6f %10.6f %10.6f %10.6f %10.4f %8.3f %9.4f %9.4f %9.4f %12.6f %9s %8ld\n",
                   name, k.size(), mean, sqrt(var / n), quantile(k, 0.5), quantile(k, 0.9), quantile(k, 0.99), quantile(k, 0.999), (double) k.back(),
                   100.0 * same / n, snb / n, snq / n, exp(snq / n - snb / n), trim1_kld, flip_p90_buf, n_p90);
        }
        if (kld_top10_agree()) {
            if (!full) {
                LOG_WRN("KLD_TOP10_AGREE=1 needs KLD_FULL_VOCAB=1: no top-10 table\n");
            } else {
                printf("\n== top-10 by position bin (KL@10 / EAR@10 renormalized over the base top 10, AGREE@10 set overlap) ==\n");
                printf("%-16s %8s %12s %10s %10s %10s %10s\n", "bin", "n", "mean_kl10", "sem", "ear10", "agree10", "ear");
                for (size_t b = 0; b < ranges.size(); ++b) {
                    double s = 0, s2 = 0, se = 0, sa = 0, sf = 0; size_t n = 0;
                    for (const auto & r : results) {
                        if (r.pos < ranges[b].first || r.pos >= ranges[b].second) continue;
                        s += r.kl10; s2 += r.kl10 * r.kl10; se += r.ear10; sa += r.agree10; sf += r.ear; n++;
                    }
                    if (n == 0) continue;
                    const double m = s / n, var = std::max(0.0, s2 / n - m * m);
                    char name[32];
                    if (b + 1 == ranges.size()) snprintf(name, sizeof(name), "ALL");
                    else                        snprintf(name, sizeof(name), "%d-%d", ranges[b].first, ranges[b].second);
                    printf("%-16s %8zu %12.6f %10.6f %10.6f %10.6f %10.6f\n", name, n, m, sqrt(var / n), se / n, sa / n, sf / n);
                }
            }
        }
        if (kld_ear_metrics()) {
            if (!full) {
                LOG_WRN("KLD_EAR_METRICS=1 needs KLD_FULL_VOCAB=1: no EAR@50/sampler-EAR table\n");
            } else {
                const kld_topk::sampler_params sp = kld_sampler_params();
                printf("\n== EAR@50 & sampler-aware EAR by position bin (top_k=%d temp=%.2f top_p=%.2f min_p=%.3f) ==\n",
                       sp.top_k, sp.temp, sp.top_p, sp.min_p);
                printf("%-16s %8s %10s %10s %12s %10s %10s\n",
                       "bin", "n", "ear50%", "ear_samp%", "mean_kl50", "agree20%", "ear_full%");
                for (size_t b = 0; b < ranges.size(); ++b) {
                    double se50 = 0, ses = 0, sk50 = 0, sa20 = 0, sf = 0; size_t n = 0;
                    for (const auto & r : results) {
                        if (r.pos < ranges[b].first || r.pos >= ranges[b].second) continue;
                        se50 += r.ear50; ses += r.ear_sampler; sk50 += r.kl50; sa20 += r.agree20; sf += r.ear; n++;
                    }
                    if (n == 0) continue;
                    char name[32];
                    if (b + 1 == ranges.size()) snprintf(name, sizeof(name), "ALL");
                    else                        snprintf(name, sizeof(name), "%d-%d", ranges[b].first, ranges[b].second);
                    printf("%-16s %8zu %10.3f %10.3f %12.6f %10.3f %10.3f\n",
                           name, n, 100.0 * se50 / n, 100.0 * ses / n, sk50 / n, 100.0 * sa20 / n, 100.0 * sf / n);
                }
            }
        }
        if (kld_mass_metrics()) {
            if (!full) {
                LOG_WRN("KLD_MASS_METRICS=1 needs KLD_FULL_VOCAB=1: no mass-clipped KL table\n");
            } else {
                printf("\n== tail-lumped mass-clipped KL by position bin (non-renormalized, penalizes tail leakage) ==\n");
                printf("%-16s %8s %12s %12s %12s %12s %12s\n",
                       "bin", "n", "kl_top20", "kl_top100", "kl_p95", "kl_p99", "kl_full");
                for (size_t b = 0; b < ranges.size(); ++b) {
                    double s20 = 0, s100 = 0, sp95 = 0, sp99 = 0, sf = 0; size_t n = 0;
                    for (const auto & r : results) {
                        if (r.pos < ranges[b].first || r.pos >= ranges[b].second) continue;
                        s20 += r.kl_top20; s100 += r.kl_top100; sp95 += r.kl_p95; sp99 += r.kl_p99; sf += r.kld; n++;
                    }
                    if (n == 0) continue;
                    char name[32];
                    if (b + 1 == ranges.size()) snprintf(name, sizeof(name), "ALL");
                    else                        snprintf(name, sizeof(name), "%d-%d", ranges[b].first, ranges[b].second);
                    printf("%-16s %8zu %12.6f %12.6f %12.6f %12.6f %12.6f\n",
                           name, n, s20 / n, s100 / n, sp95 / n, sp99 / n, sf / n);
                }
            }
        }
    }

    llama_batch_free(batch);
    llama_perf_context_print(ctx);
    llama_backend_free();
    if (decode_tag) {
        LOG_INF("KLD_DECODE_TAG: %d scored batches tagged GENERATION, %d of them 1..64 rows (prior-eligible); a prior arm with 0 here measured nothing\n",
                n_tagged, n_tagged_eligible);
    }
    return 0;
}
