#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

static constexpr char     AMPCAL_MAGIC[8]   = { 'A', 'M', 'P', 'C', 'A', 'L', '0', '1' };
static constexpr uint32_t AMPCAL_VERSION_V2 = 2u;          // v2: little-endian marker + per-group & meta/TOC SHA-256
static constexpr uint32_t AMPCAL_VERSION_V3 = 3u;          // v3: adds PLE full SHA-256 identity + raw_expert_counts separate from Kish n_eff
static constexpr uint32_t AMPCAL_VERSION    = 4u;          // v4: per MoE group a gate-mass block (flag + sum and sum of squares of the final normalised+scaled router weights per expert)
static constexpr uint32_t AMPCAL_VERSION_V5 = 5u;          // v5: backward-compatible extension adding optional tail flag bit 2 (per-expert sum(w) and sum(w^2) f64[E] for exact weighted slice merges)
static constexpr uint32_t AMPCAL_ENDIAN_LE  = 0x01020304u; // little-endian format contract
static constexpr int64_t  AMPCAL_MAX_K      = (1LL << 20); // 1,048,576 columns hard safety cap
static constexpr int64_t  AMPCAL_MAX_EXPS   = (1LL << 16); // 65,536 experts hard safety cap
static constexpr uint64_t AMPCAL_MAX_GROUPS = 1000000ULL;
static constexpr uint64_t AMPCAL_HDR_DEGRADED = 1ULL; // header `reserved` bit 0: written by a run whose end-of-run checks failed (evidence degraded / routed coverage); kept instead of discarded

enum AmpHessKind : uint32_t {
    AMP_HESS_NONE                  = 0,
    AMP_HESS_FULL_TRIU             = 1, // Dense [K*(K+1)/2] packed upper-tri f32 + diag f64 [K] + ntok f64
    AMP_HESS_MOE_SHARED_PLUS_DIAG  = 2, // Shared [K*(K+1)/2] upper-tri f32 + shared_ntok f64 + per-exp diag f64 [E*K] + counts u64 [E]
    AMP_HESS_MOE_PER_EXPERT_FULL   = 3, // Pooled [K*(K+1)/2] f32 + pooled_ntok f64 + E * [K*(K+1)/2] f32 + counts u64 [E]
    AMP_HESS_DIAG_ONLY             = 4, // Per-slice diag f64 [E*K] + counts u64 [E]
    // HESSDOWN: full per-expert Hessians for a SELECTED subset of experts only (e.g. the cold ffn_down_exps experts whose
    // K=4096 makes full H for all 512 experts ~17 GB per layer). u32 n_sel + i32 ids [n_sel] (strictly ascending ORIGINAL expert ids)
    // + n_sel * [K*(K+1)/2] f32 + counts u64 [E] + raw counts u64 [E] (+ v4 gate tail). Experts outside the subset have NO Hessian here:
    // the file is an overlay next to a full .ampcal, never a replacement for it.
    AMP_HESS_MOE_SUBSET_FULL       = 5,
};

enum AmpRoleFlags : uint32_t {
    AMP_ROLE_NONE       = 0u,
    AMP_ROLE_OUTPUT     = 1u << 0,
    AMP_ROLE_EMBED      = 1u << 1,
    AMP_ROLE_MOE_EXPERT = 1u << 2,
    AMP_ROLE_MOE_ROUTER = 1u << 3,
    AMP_ROLE_SHARED_EXP = 1u << 4,
    AMP_ROLE_MTP        = 1u << 5,
    AMP_ROLE_STRUCTURAL = 1u << 6, // hyper-connections, indexers, convs, tiny projections
    AMP_ROLE_ATTN           = 1u << 7,
    AMP_ROLE_FFN            = 1u << 8,
    AMP_ROLE_SSM_GDN        = 1u << 9,
    AMP_ROLE_MOE_BOTTLENECK = 1u << 10, // Shared projection entering routed MoE fan-out or leaving routed reduction (e.g. ffn_latent_down/up)
};

struct AmpTensorRecord {
    std::string name;
    int64_t     ne[4]         = { 0, 0, 1, 1 };
    int32_t     ggml_type     = 0;
    int32_t     layer_idx     = -1;
    uint32_t    hess_group_id = UINT32_MAX;
    uint32_t    role_flags    = AMP_ROLE_NONE;
    uint8_t     is_moe_3d     = 0;
};

struct AmpPisGroup {
    std::string              norm_name;
    std::vector<std::string> consumer_names;
    int64_t                  K = 0;
};

struct AmpSwiGluTriplet {
    std::string gate_name;
    std::string up_name;
    std::string down_name;
    uint8_t     up_has_bias = 0;
    uint8_t     is_moe_3d   = 0;
};

struct AmpHeadNormFold {
    std::string norm_name;
    std::string consumer_name;
    int64_t     head_dim = 0;
};

struct AmpTopology {
    std::vector<AmpTensorRecord>  tensors;
    std::vector<AmpPisGroup>      pis_groups;
    std::vector<AmpSwiGluTriplet> swiglu_triplets;
    std::vector<AmpHeadNormFold>  head_norm_folds;
};

// Probe-evidence status stored in AmpProbeRecord::is_measured (wire-compatible 1-byte uint8_t):
// 0 = unmeasured (legacy / absent), 1 = measured above noise floor, 2 = below noise floor (measured at floor),
// 3 = skipped_ram, 4 = skipped_stride, 5 = perturb_fail.
enum AmpProbeStatus : uint8_t {
    AMP_PROBE_UNMEASURED     = 0,
    AMP_PROBE_MEASURED       = 1,
    AMP_PROBE_BELOW_FLOOR    = 2,
    AMP_PROBE_SKIPPED_RAM    = 3,
    AMP_PROBE_SKIPPED_STRIDE = 4,
    AMP_PROBE_PERTURB_FAIL   = 5,
};

inline const char * amp_probe_status_name(uint8_t st) {
    switch (st) {
        case AMP_PROBE_UNMEASURED:     return "unmeasured";
        case AMP_PROBE_MEASURED:       return "measured";
        case AMP_PROBE_BELOW_FLOOR:    return "below_floor";
        case AMP_PROBE_SKIPPED_RAM:    return "skipped_ram";
        case AMP_PROBE_SKIPPED_STRIDE: return "skipped_stride";
        case AMP_PROBE_PERTURB_FAIL:   return "perturb_fail";
        default:                       return "unknown";
    }
}

struct AmpProbeRecord {
    std::string tensor_name;
    double      probe_rel_mse = 0.0;
    double      delta_kld     = 0.0;
    uint64_t    probe_tokens  = 0;
    int32_t     layer_idx     = -1;
    uint8_t     is_measured   = 0; // AmpProbeStatus (1 or 2 => measured numeric sensitivity; 3..5 => explicit skip/fail record)

    bool is_measured_ok() const {
        return is_measured == AMP_PROBE_MEASURED || is_measured == AMP_PROBE_BELOW_FLOOR;
    }
    bool has_status_record() const {
        return is_measured >= AMP_PROBE_MEASURED && is_measured <= AMP_PROBE_PERTURB_FAIL;
    }
};

// Where a reconstructed per-expert Hessian slice really comes from . reconstruct_slice_* returns a usable matrix in every
// case; this says whether it was measured or imputed, so encoders can report it instead of calling everything "full/diag Hessian".
enum AmpSliceProv : uint32_t {
    AMP_PROV_MEASURED  = 0, // the expert's own statistics dominate (shrinkage weight on the prior < 0.5)
    AMP_PROV_SHRUNK    = 1, // measured but the pooled / isotropic prior carries >= half the weight (few effective samples)
    AMP_PROV_POOLED    = 2, // zero effective samples: the pooled (cross-expert) Hessian stands in
    AMP_PROV_ISOTROPIC = 3, // zero effective samples on an unaligned tensor (ffn_down): a constant diagonal stands in
    AMP_PROV_COUNT     = 4,
};

struct AmpHessGroupData {
    uint32_t              group_id    = 0;
    std::string           rep_name;
    int64_t               K           = 0;
    int64_t               n_experts   = 1;
    AmpHessKind           kind        = AMP_HESS_NONE;
    double                shared_ntok = 0.0;
    std::vector<float>    shared_triu_f32;
    std::vector<double>   diag_f64;
    std::vector<uint64_t> expert_counts;     // Kish effective sample counts n_eff for shrinkage & rare-damp
    std::vector<uint64_t> raw_expert_counts; // Raw unweighted routing hit counts per expert (popularity / telemetry)
    std::vector<float>    expert_triu_f32;   // PER_EXPERT_FULL: E slices; MOE_SUBSET_FULL: one slice per subset_ids entry
    std::vector<int32_t>  subset_ids;        // MOE_SUBSET_FULL only: ORIGINAL expert id of each expert_triu_f32 slice, strictly ascending
    // v4: final normalised+scaled router gate weights summed per ORIGINAL expert id (same events as raw_expert_counts).
    // has_gate_mass == 0 means the file (v2/v3) or the producer recorded none; gate_sum / gate_sq are then empty.
    uint8_t               has_gate_mass = 0;
    // 1 when raw_expert_counts is NOT a measurement: a v2 file (no raw vector) or a producer that gave none, so it holds the Kish n_eff
    // copy. Preserved through load / merge / write (v4 flag byte bit 1). Usage-based ranking must refuse such groups.
    uint8_t               raw_counts_substituted = 0;
    std::vector<double>   gate_sum;
    std::vector<double>   gate_sq;
    // v5 optional exact token-weight statistics (present when has_weight_sums == 1, tail flag bit 2):
    // expert_w_sum[e] = sum(w), expert_w2_sum[e] = sum(w^2) for exact weighted token-slice merging.
    uint8_t               has_weight_sums = 0;
    std::vector<double>   expert_w_sum;
    std::vector<double>   expert_w2_sum;
};

// TOC entry allowing O(1) random-access seek + per-group SHA-256 verification.
struct AmpHessTocEntry {
    uint32_t                group_id  = 0;
    std::string             rep_name;
    int64_t                 K         = 0;
    int64_t                 n_experts = 1;
    AmpHessKind             kind      = AMP_HESS_NONE;
    uint64_t                file_off  = 0;
    uint64_t                byte_size = 0;
    std::array<uint8_t, 32> group_sha256{};
};

struct AmpCalMetadata {
    std::array<uint8_t, 32>      model_sha256{}; // Sampled structural+payload GGUF fingerprint
    uint64_t                     model_file_size = 0;
    std::array<uint8_t, 32>      ple_sha256{};   // Full streaming SHA-256 of optional external --ple GGUF (zeros if unused)
    uint64_t                     ple_file_size   = 0;
    std::string                  arch;
    uint64_t                     n_tokens_cal    = 0;
    uint32_t                     n_chunks        = 0;
    uint32_t                     n_layers        = 0;
    AmpTopology                  topology;
    std::vector<AmpProbeRecord>  probes;
    std::vector<AmpHessTocEntry> hess_toc;
    bool                         degraded = false; // header flag AMPCAL_HDR_DEGRADED (not part of the metadata blob)
};

// Streaming little-endian writer: streams Hessian groups first, then writes metadata + TOC,
// then backpatches header (with meta+TOC SHA-256) and atomically fsyncs + renames into place.
class AmpCalWriter {
public:
    AmpCalWriter() = default;
    ~AmpCalWriter();

    AmpCalWriter(const AmpCalWriter &) = delete;
    AmpCalWriter & operator=(const AmpCalWriter &) = delete;

    // Output layout: AMPCAL_VERSION (default) or AMPCAL_VERSION_V3 (no gate-mass block; a group carrying gate mass is then refused). Call before open().
    void set_output_version(uint32_t v) { out_version_ = v; }
    bool open(const std::string & out_path, const AmpCalMetadata & meta_init, std::string * err = nullptr);
    bool write_hess_group(const AmpHessGroupData & g, std::string * err = nullptr);
    bool finalize(const AmpCalMetadata & meta_final, std::string * err = nullptr);

private:
    std::string                  final_path_;
    std::string                  tmp_path_;
    std::vector<AmpHessTocEntry> toc_;
    void *                       fp_ = nullptr; // std::ofstream*
    bool                         finalized_ = false;
    uint32_t                     out_version_ = AMPCAL_VERSION;
};

// Validating random-access reader: checks file bounds, endianness, meta+TOC SHA-256 on open(),
// and validates TOC/header cross-checks + per-group SHA-256 on every load_hess_group() call.
class AmpCalReader {
public:
    AmpCalReader() = default;
    ~AmpCalReader();

    AmpCalReader(const AmpCalReader &) = delete;
    AmpCalReader & operator=(const AmpCalReader &) = delete;

    bool open(const std::string & path, std::string * err = nullptr);
    void close();

    const AmpCalMetadata & meta() const { return meta_; }
    uint32_t version() const { return version_; }
    const std::array<uint8_t, 32> & meta_toc_sha256() const { return meta_toc_sha256_; }

    bool has_subset_groups() const {
        for (const auto & te : meta_.hess_toc) if (te.kind == AMP_HESS_MOE_SUBSET_FULL) return true;
        return false;
    }

    uint32_t find_group_for_tensor(const std::string & tensor_name) const;
    bool load_hess_group(uint32_t group_id, AmpHessGroupData & out, std::string * err = nullptr) const;
    // Fast counts-only reader: seeks past large Hessian triangle/diag payloads and reads only
    // header metadata, expert_counts, raw_expert_counts, and optional v4 gate_sum/gate_sq.
    bool load_hess_group_counts(uint32_t group_id, AmpHessGroupData & out, std::string * err = nullptr) const;
    // Fast subset-IDs-only reader for MOE_SUBSET_FULL groups (reads group header + subset_ids without touching triangles).
    bool load_hess_subset_ids(uint32_t group_id, std::vector<int32_t> & ids_out, std::string * err = nullptr) const;

    static bool unpack_triu_to_f64(const float * triu, int64_t K, std::vector<double> & H_full_out);

    static bool reconstruct_slice_hess(
            const AmpHessGroupData & g,
            int64_t expert_idx,
            std::vector<double> & H_full_out,
            std::vector<double> & h_diag_out);

    // Provenance of the slice reconstruct_slice_hess / reconstruct_slice_diag would return for this expert (same counts, same rules).
    static AmpSliceProv slice_provenance(const AmpHessGroupData & g, int64_t expert_idx);

    static bool reconstruct_slice_diag(
            const AmpHessGroupData & g,
            int64_t expert_idx,
            std::vector<double> & h_diag_out);

    // MOE_SUBSET_FULL: index of `expert_idx` in g.subset_ids, -1 when the expert is not in the subset (or g is another kind).
    static int64_t subset_slot(const AmpHessGroupData & g, int64_t expert_idx);

    // MOE_SUBSET_FULL: the expert's full Hessian with its off-diagonal part shrunk toward its own measured diagonal:
    // H = D + w (H_e - D), w = n / (n + alpha K), n = Kish count of the expert (alpha = 0: raw H_e). The diagonal is never shrunk:
    // it is the best-measured part and the diagonal-only path uses the same numbers. False when the expert is not in the subset,
    // has no samples, or the slice is non-finite / non-positive on the diagonal.
    static bool reconstruct_subset_full(
            const AmpHessGroupData & g,
            int64_t expert_idx,
            double shrink_alpha,
            std::vector<double> & H_full_out,
            std::vector<double> & h_diag_out,
            double ridge_rel = 0.0);

private:
    uint32_t                                  version_ = 0;
    std::string                               path_;
    uint64_t                                  file_size_ = 0;
    AmpCalMetadata                            meta_;
    std::array<uint8_t, 32>                   meta_toc_sha256_{};
    std::unordered_map<std::string, uint32_t> tensor_to_group_;
    std::unordered_map<uint32_t, size_t>      group_to_toc_idx_;
};

// True for 3D MoE tensor roles whose input basis is arbitrarily permuted per expert (e.g. ffn_down_exps),
// meaning cross-expert pooling of off-diagonal Hessians (H_pool) or coordinate-specific diagonals is invalid.
inline bool amp_is_unaligned_moe_name(const std::string & name) {
    return name.find("ffn_down_exps") != std::string::npos ||
           name.find("ffn_down_exp.") != std::string::npos ||
           name.find(".down_exps.")   != std::string::npos ||
           name.find(".w2_exps.")     != std::string::npos;
}

// ---- --expert-id-map helpers  -------------------------------------------------------------------
// ids[i] = ORIGINAL expert id of local expert i of a subset / permuted routed tensor; n_group = experts of the calibration group.
bool amp_validate_expert_map(const std::vector<int64_t> & ids, int64_t e_local, int64_t n_group, std::string * err);
// A routed tensor whose expert count differs from its calibration group's (a singleton subset included) cannot use its local index as the original id.
inline bool amp_expert_map_required(int64_t e_local, int64_t n_group) { return n_group > 1 && e_local != n_group; }
// Adaptive rare-expert damping applies to every routed expert, a mapped singleton subset included; the shard hash must use the same predicate.
inline bool amp_moe_damp_applies(int64_t e_tensor, bool has_expert_map) { return e_tensor > 1 || has_expert_map; }
// Canonical text of all maps (part of the shard config hashes: a different map never resumes old shards).
std::string amp_expert_map_canon(const std::map<int, std::vector<int64_t>> & maps);
// Popularity of each local expert, read through the map (identity when map == nullptr). Fails on an out-of-range id or a size mismatch.
bool amp_gather_expert_scores(const std::vector<uint64_t> & counts, const std::vector<int64_t> * map, int64_t e_local, std::vector<double> & out, std::string * err);

uint32_t amp_classify_tensor_role(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2);
// True only for tensors whose NAME explicitly marks them structural (hc_*, indexers, routers, ssm alpha/beta/conv, etc.),
// excluding size-derived (<2M elem) structural classification so bottleneck role toggling can clear/restore size-derived flags cleanly.
bool     amp_is_named_structural_tensor(const std::string & name);
bool     amp_is_small_tensor(int64_t ne0, int64_t ne1, int64_t ne2);
bool     amp_is_attention_projection(const std::string & name);
bool     amp_is_host_table(const std::string & name, bool host_embd);
int32_t  amp_parse_layer_idx(const std::string & name);

double   amp_initial_damp(const std::vector<double> & h_diag);
// Adaptive initial Tikhonov damping for under-sampled MoE experts (returns base_init_d when disabled or well-sampled).
double   amp_moe_expert_init_damp(double base_init_d, uint64_t expert_count, int64_t K, bool enable_rare_damp);

// Undamped spectral participation ratio PR(H) = tr(H)^2 / ||H||_F^2 for a symmetric D x D matrix H.
// Returns D for identity, 1 for rank-1, 0 if empty/zero/non-finite.
double   amp_matrix_participation_ratio(const double * H, int64_t D);

// Per-expert full-Hessian eligibility gate based on Kish effective sample count n_eff, input width K,
// undamped spectral participation ratio PR(H)/K, and document diversity.
enum AmpExpertHessAction : uint8_t {
    AMP_EXPERT_HESS_PRIOR           = 0, // zero observations -> pooled (aligned) or isotropic (unaligned) prior
    AMP_EXPERT_HESS_RANK_DEFICIENT  = 1, // 0 < n_eff < K -> reject individual full H
    AMP_EXPERT_HESS_SHRUNK_OR_POOL  = 2, // K <= n_eff < 4K -> shrunk diagonal or validated shared pooled H
    AMP_EXPERT_HESS_ELIGIBLE_FULL   = 3, // n_eff >= 4K and PR/K >= 0.10 and doc diversity passes
    AMP_EXPERT_HESS_LOW_PR          = 4, // PR(H)/K < 0.10 -> retain cheaper estimator unless validated
    AMP_EXPERT_HESS_LOW_DOC_DIV     = 5, // < 32 docs or single doc > 10% weight -> reject automatic promotion
};

struct AmpExpertHessEligibility {
    AmpExpertHessAction action                = AMP_EXPERT_HESS_PRIOR;
    bool                allow_individual_full = false;
    double              offdiag_shrink_w      = 0.0; // n_eff / (n_eff + K)
    std::string         reason;
};

AmpExpertHessEligibility amp_check_expert_full_h_eligibility(
        uint64_t n_eff,
        int64_t K,
        double pr_ratio = -1.0,
        uint32_t n_docs = 0,
        double max_doc_share = 0.0,
        bool is_aligned = false);

// Shared degraded-calibration acceptance policy for encoder, planner, HESSDOWN overlay, ranker, and slice bench.
// Returns true if acceptable (not degraded, or allow_degraded is true with a warning banner); false with *err otherwise.
bool     amp_check_degraded_cal(
        const AmpCalMetadata & meta,
        const std::string & path,
        const char * role,
        bool allow_degraded,
        std::string * err = nullptr);

} // namespace amp
