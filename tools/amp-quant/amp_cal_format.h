#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

static constexpr char     AMPCAL_MAGIC[8] = { 'A', 'M', 'P', 'C', 'A', 'L', '0', '1' };
static constexpr uint32_t AMPCAL_VERSION  = 1u;

enum AmpHessKind : uint32_t {
    AMP_HESS_NONE                  = 0,
    AMP_HESS_FULL_TRIU             = 1, // Dense [K*(K+1)/2] packed upper-tri f32 + diag f64 [K] + ntok f64
    AMP_HESS_MOE_SHARED_PLUS_DIAG  = 2, // Shared [K*(K+1)/2] upper-tri f32 + shared_ntok f64 + per-exp diag f64 [E*K] + counts u64 [E]
    AMP_HESS_MOE_PER_EXPERT_FULL   = 3, // Pooled [K*(K+1)/2] f32 + pooled_ntok f64 + E * [K*(K+1)/2] f32 + counts u64 [E]
    AMP_HESS_DIAG_ONLY             = 4, // Per-slice diag f64 [E*K] + counts u64 [E]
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
    AMP_ROLE_ATTN       = 1u << 7,
    AMP_ROLE_FFN        = 1u << 8,
    AMP_ROLE_SSM_GDN    = 1u << 9,
};

struct AmpTensorRecord {
    std::string name;
    int64_t     ne[4]         = { 0, 0, 1, 1 };
    int32_t     ggml_type     = 0;
    int32_t     layer_idx     = -1; // -1 if non-layer (e.g. output.weight, token_embd.weight)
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

struct AmpProbeRecord {
    std::string tensor_name;
    double      probe_rel_mse = 0.0;
    double      delta_kld     = 0.0;
    uint64_t    probe_tokens  = 0;
    int32_t     layer_idx     = -1;
    uint8_t     is_measured   = 0; // 1 = direct probe, 0 = interpolated/fallback
};

// In-memory payload for a single Hessian group (either dense or MoE).
struct AmpHessGroupData {
    uint32_t             group_id    = 0;
    std::string          rep_name;
    int64_t              K           = 0;
    int64_t              n_experts   = 1;
    AmpHessKind          kind        = AMP_HESS_NONE;
    double               shared_ntok = 0.0;
    std::vector<float>   shared_triu_f32;  // [K*(K+1)/2] upper triangle row-major (for FULL_TRIU, SHARED_PLUS_DIAG, PER_EXPERT_FULL pooled)
    std::vector<double>  diag_f64;         // [K] (dense) or [E*K] (MoE)
    std::vector<uint64_t> expert_counts;   // [1] or [E]
    std::vector<float>   expert_triu_f32;  // [E * K*(K+1)/2] (only when kind == AMP_HESS_MOE_PER_EXPERT_FULL)
};

// TOC entry allowing O(1) random-access seek to a single Hessian group without loading the entire .ampcal into RAM.
struct AmpHessTocEntry {
    uint32_t    group_id  = 0;
    std::string rep_name;
    int64_t     K         = 0;
    int64_t     n_experts = 1;
    AmpHessKind kind      = AMP_HESS_NONE;
    uint64_t    file_off  = 0;
    uint64_t    byte_size = 0;
};

struct AmpCalMetadata {
    std::array<uint8_t, 32> model_sha256{};
    uint64_t                model_file_size = 0;
    std::string             arch;
    uint64_t                n_tokens_cal    = 0;
    uint32_t                n_chunks        = 0;
    uint32_t                n_layers        = 0;
    AmpTopology             topology;
    std::vector<AmpProbeRecord> probes;
    std::vector<AmpHessTocEntry> hess_toc;
};

// Streaming writer: writes metadata + topology + probes, then streams Hessian groups one-by-one, then backpatches TOC.
class AmpCalWriter {
public:
    AmpCalWriter() = default;
    ~AmpCalWriter();

    AmpCalWriter(const AmpCalWriter &) = delete;
    AmpCalWriter & operator=(const AmpCalWriter &) = delete;

    bool open(const std::string & out_path, const AmpCalMetadata & meta_init, std::string * err = nullptr);
    bool write_hess_group(const AmpHessGroupData & g, std::string * err = nullptr);
    bool finalize(const AmpCalMetadata & meta_final, std::string * err = nullptr);

private:
    std::string                  final_path_;
    std::string                  tmp_path_;
    std::vector<AmpHessTocEntry> toc_;
    void *                       fp_ = nullptr; // std::ofstream*
    bool                         finalized_ = false;
};

// Random-access reader: loads metadata + topology + probes + TOC into RAM, and reads individual Hessian groups on demand.
class AmpCalReader {
public:
    AmpCalReader() = default;
    ~AmpCalReader();

    AmpCalReader(const AmpCalReader &) = delete;
    AmpCalReader & operator=(const AmpCalReader &) = delete;

    bool open(const std::string & path, std::string * err = nullptr);
    void close();

    const AmpCalMetadata & meta() const { return meta_; }

    // Find Hessian group ID for a tensor name (returns UINT32_MAX if not found).
    uint32_t find_group_for_tensor(const std::string & tensor_name) const;

    // Load a single Hessian group by group_id from disk on demand.
    bool load_hess_group(uint32_t group_id, AmpHessGroupData & out, std::string * err = nullptr) const;

    // Expand upper-triangle packed f32 [K*(K+1)/2] into full symmetric row-major f64 [K*K].
    static bool unpack_triu_to_f64(const float * triu, int64_t K, std::vector<double> & H_full_out);

    // Reconstruct effective [K*K] f64 Hessian for a dense tensor or specific MoE expert slice (with empirical Bayes shrinkage).
    static bool reconstruct_slice_hess(
            const AmpHessGroupData & g,
            int64_t expert_idx,
            std::vector<double> & H_full_out,
            std::vector<double> & h_diag_out);

private:
    std::string                             path_;
    AmpCalMetadata                          meta_;
    std::unordered_map<std::string, uint32_t> tensor_to_group_;
    std::unordered_map<uint32_t, size_t>    group_to_toc_idx_;
};

// Helper: classify role flags from tensor name & dims (architecture-agnostic heuristics).
uint32_t amp_classify_tensor_role(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2);

// Helper: parse layer index from "blk.<L>.*" (returns -1 if none).
int32_t amp_parse_layer_idx(const std::string & name);

} // namespace amp
