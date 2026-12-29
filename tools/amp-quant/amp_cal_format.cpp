#include "amp_cal_format.h"
#include "amp_portability.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>

namespace fs = std::filesystem;

namespace amp {

namespace {

static constexpr uint64_t AMPCAL_HEADER_SIZE = 96u;

struct FileHeaderRaw {
    char     magic[8];
    uint32_t version;
    uint32_t endian_magic; // AMPCAL_ENDIAN_LE (little-endian contract)
    uint64_t meta_off;
    uint64_t meta_size;
    uint64_t toc_off;
    uint64_t toc_size;
    uint64_t toc_count;
    uint8_t  meta_toc_sha256[32]; // SHA-256 over [meta_off .. meta_off+meta_size) || [toc_off .. toc_off+toc_size)
    uint64_t reserved;
};
static_assert(sizeof(FileHeaderRaw) == AMPCAL_HEADER_SIZE, "FileHeaderRaw size mismatch");

template <typename T>
static bool write_pod(std::ostream & os, const T & v) {
    os.write(reinterpret_cast<const char *>(&v), (std::streamsize) sizeof(T));
    return os.good();
}

template <typename T>
static bool read_pod(std::istream & is, T & v) {
    is.read(reinterpret_cast<char *>(&v), (std::streamsize) sizeof(T));
    return (size_t) is.gcount() == sizeof(T);
}

static bool write_str(std::ostream & os, const std::string & s) {
    const uint32_t len = (uint32_t) s.size();
    if (!write_pod(os, len)) return false;
    if (len > 0) {
        os.write(s.data(), (std::streamsize) len);
    }
    return os.good();
}

static bool read_str(std::istream & is, std::string & s, uint32_t max_len = 65536u) {
    uint32_t len = 0;
    if (!read_pod(is, len) || len > max_len) return false;
    s.resize(len);
    if (len > 0) {
        is.read(s.data(), (std::streamsize) len);
        if ((size_t) is.gcount() != len) return false;
    }
    return true;
}

static bool compute_triu_len_checked(int64_t K, size_t & n_tri_out) {
    if (K <= 0 || K > AMPCAL_MAX_K) return false;
    const uint64_t ku = (uint64_t) K;
    const uint64_t tri = (ku % 2u == 0u) ? ((ku / 2u) * (ku + 1u)) : (ku * ((ku + 1u) / 2u));
    if (tri > (uint64_t) std::numeric_limits<size_t>::max()) return false;
    n_tri_out = (size_t) tri;
    return true;
}

static bool write_metadata_blob(std::ostream & os, const AmpCalMetadata & m) {
    os.write(reinterpret_cast<const char *>(m.model_sha256.data()), 32);
    if (!write_pod(os, m.model_file_size)) return false;
    if (!write_str(os, m.arch)) return false;
    if (!write_pod(os, m.n_tokens_cal)) return false;
    if (!write_pod(os, m.n_chunks)) return false;
    if (!write_pod(os, m.n_layers)) return false;

    const uint32_t n_tensors = (uint32_t) m.topology.tensors.size();
    if (!write_pod(os, n_tensors)) return false;
    for (const auto & t : m.topology.tensors) {
        if (!write_str(os, t.name)) return false;
        for (int d = 0; d < 4; ++d) {
            if (!write_pod(os, t.ne[d])) return false;
        }
        if (!write_pod(os, t.ggml_type)) return false;
        if (!write_pod(os, t.layer_idx)) return false;
        if (!write_pod(os, t.hess_group_id)) return false;
        if (!write_pod(os, t.role_flags)) return false;
        if (!write_pod(os, t.is_moe_3d)) return false;
    }

    const uint32_t n_pis = (uint32_t) m.topology.pis_groups.size();
    if (!write_pod(os, n_pis)) return false;
    for (const auto & g : m.topology.pis_groups) {
        if (!write_str(os, g.norm_name)) return false;
        if (!write_pod(os, g.K)) return false;
        const uint32_t nc = (uint32_t) g.consumer_names.size();
        if (!write_pod(os, nc)) return false;
        for (const auto & cn : g.consumer_names) {
            if (!write_str(os, cn)) return false;
        }
    }

    const uint32_t n_sw = (uint32_t) m.topology.swiglu_triplets.size();
    if (!write_pod(os, n_sw)) return false;
    for (const auto & s : m.topology.swiglu_triplets) {
        if (!write_str(os, s.gate_name)) return false;
        if (!write_str(os, s.up_name)) return false;
        if (!write_str(os, s.down_name)) return false;
        if (!write_pod(os, s.up_has_bias)) return false;
        if (!write_pod(os, s.is_moe_3d)) return false;
    }

    const uint32_t n_hn = (uint32_t) m.topology.head_norm_folds.size();
    if (!write_pod(os, n_hn)) return false;
    for (const auto & h : m.topology.head_norm_folds) {
        if (!write_str(os, h.norm_name)) return false;
        if (!write_str(os, h.consumer_name)) return false;
        if (!write_pod(os, h.head_dim)) return false;
    }

    const uint32_t n_pr = (uint32_t) m.probes.size();
    if (!write_pod(os, n_pr)) return false;
    for (const auto & p : m.probes) {
        if (!write_str(os, p.tensor_name)) return false;
        if (!write_pod(os, p.probe_rel_mse)) return false;
        if (!write_pod(os, p.delta_kld)) return false;
        if (!write_pod(os, p.probe_tokens)) return false;
        if (!write_pod(os, p.layer_idx)) return false;
        if (!write_pod(os, p.is_measured)) return false;
    }

    os.write(reinterpret_cast<const char *>(m.ple_sha256.data()), 32);
    if (!write_pod(os, m.ple_file_size)) return false;

    return os.good();
}

static bool read_metadata_blob(std::istream & is, AmpCalMetadata & m, uint32_t version) {
    is.read(reinterpret_cast<char *>(m.model_sha256.data()), 32);
    if (is.gcount() != 32) return false;
    if (!read_pod(is, m.model_file_size)) return false;
    if (!read_str(is, m.arch)) return false;
    if (!read_pod(is, m.n_tokens_cal)) return false;
    if (!read_pod(is, m.n_chunks)) return false;
    if (!read_pod(is, m.n_layers)) return false;

    uint32_t n_tensors = 0;
    if (!read_pod(is, n_tensors) || n_tensors > 1000000u) return false;
    m.topology.tensors.resize(n_tensors);
    for (auto & t : m.topology.tensors) {
        if (!read_str(is, t.name)) return false;
        for (int d = 0; d < 4; ++d) {
            if (!read_pod(is, t.ne[d])) return false;
        }
        if (!read_pod(is, t.ggml_type)) return false;
        if (!read_pod(is, t.layer_idx)) return false;
        if (!read_pod(is, t.hess_group_id)) return false;
        if (!read_pod(is, t.role_flags)) return false;
        if (!read_pod(is, t.is_moe_3d)) return false;
    }

    uint32_t n_pis = 0;
    if (!read_pod(is, n_pis) || n_pis > 100000u) return false;
    m.topology.pis_groups.resize(n_pis);
    for (auto & g : m.topology.pis_groups) {
        if (!read_str(is, g.norm_name)) return false;
        if (!read_pod(is, g.K)) return false;
        uint32_t nc = 0;
        if (!read_pod(is, nc) || nc > 1000u) return false;
        g.consumer_names.resize(nc);
        for (auto & cn : g.consumer_names) {
            if (!read_str(is, cn)) return false;
        }
    }

    uint32_t n_sw = 0;
    if (!read_pod(is, n_sw) || n_sw > 100000u) return false;
    m.topology.swiglu_triplets.resize(n_sw);
    for (auto & s : m.topology.swiglu_triplets) {
        if (!read_str(is, s.gate_name)) return false;
        if (!read_str(is, s.up_name)) return false;
        if (!read_str(is, s.down_name)) return false;
        if (!read_pod(is, s.up_has_bias)) return false;
        if (!read_pod(is, s.is_moe_3d)) return false;
    }

    uint32_t n_hn = 0;
    if (!read_pod(is, n_hn) || n_hn > 100000u) return false;
    m.topology.head_norm_folds.resize(n_hn);
    for (auto & h : m.topology.head_norm_folds) {
        if (!read_str(is, h.norm_name)) return false;
        if (!read_str(is, h.consumer_name)) return false;
        if (!read_pod(is, h.head_dim)) return false;
    }

    uint32_t n_pr = 0;
    if (!read_pod(is, n_pr) || n_pr > 1000000u) return false;
    m.probes.resize(n_pr);
    for (auto & p : m.probes) {
        if (!read_str(is, p.tensor_name)) return false;
        if (!read_pod(is, p.probe_rel_mse)) return false;
        if (!read_pod(is, p.delta_kld)) return false;
        if (!read_pod(is, p.probe_tokens)) return false;
        if (!read_pod(is, p.layer_idx)) return false;
        if (!read_pod(is, p.is_measured)) return false;
    }

    if (version >= AMPCAL_VERSION_V3) {
        is.read(reinterpret_cast<char *>(m.ple_sha256.data()), 32);
        if (is.gcount() != 32) return false;
        if (!read_pod(is, m.ple_file_size)) return false;
    } else {
        m.ple_sha256.fill(0u);
        m.ple_file_size = 0;
    }

    return true;
}

static bool has_substr(const std::string & s, const char * sub) {
    return s.find(sub) != std::string::npos;
}

static bool has_suffix(const std::string & s, const char * suf) {
    const size_t sl = std::strlen(suf);
    return s.size() >= sl && s.compare(s.size() - sl, sl, suf) == 0;
}

} // namespace

int32_t amp_parse_layer_idx(const std::string & name) {
    if (name.rfind("blk.", 0) != 0) return -1;
    size_t pos = 4;
    int32_t val = 0;
    size_t digits = 0;
    while (pos < name.size() && std::isdigit((unsigned char) name[pos])) {
        if (++digits > 9) return -1; // cap at 9 digits to prevent signed int32 overflow
        val = val * 10 + (name[pos] - '0');
        ++pos;
    }
    if (digits == 0 || pos >= name.size() || name[pos] != '.') return -1;
    return val;
}

bool amp_is_host_table(const std::string & name, bool host_embd) {
    return (host_embd && name == "token_embd.weight") ||
           name == "per_layer_token_embd.weight" || name == "per_layer_tok_embd.weight";
}

bool amp_is_small_tensor(int64_t ne0, int64_t ne1, int64_t ne2) {
    return ne0 > 0 && ne0 <= 1999999 / std::max<int64_t>(1, ne1) / std::max<int64_t>(1, ne2);
}

bool amp_is_attention_projection(const std::string & name) {
    if (name.size() <= 7 || !has_suffix(name, ".weight") || amp_is_named_structural_tensor(name)) return false;
    const size_t end = name.size() - 7;
    const size_t dot = name.rfind('.', end - 1);
    const size_t start = dot == std::string::npos ? 0 : dot + 1;
    const std::string proj = name.substr(start, end - start);
    return proj == "attn_q" || proj == "attn_k" || proj == "attn_v" || proj == "attn_output" ||
           proj == "attn_gate" || proj == "attn_qkv" || proj == "attn_qkv_gate" ||
           proj == "attn_q_a" || proj == "attn_q_b" || proj == "attn_kv_a_mqa" || proj == "attn_kv_b";
}

bool amp_is_named_structural_tensor(const std::string & name) {
    return has_substr(name, "ffn_gate_inp") || has_substr(name, "router") ||
           has_substr(name, "hc_") || has_substr(name, "index_") || has_substr(name, "indexer_") ||
           has_substr(name, "indexer.") ||
           has_substr(name, "ple_") || has_substr(name, "ssm_beta") || has_substr(name, "ssm_alpha") ||
           has_substr(name, "ssm_ba") || has_substr(name, "ssm_conv") || has_substr(name, "conv_proj") ||
           has_substr(name, "attn_sink") || has_substr(name, "attn_rel") || has_substr(name, "res_query") ||
           has_substr(name, "loop_msg");
}

uint32_t amp_classify_tensor_role(const std::string & name, int64_t ne0, int64_t ne1, int64_t ne2) {
    uint32_t r = AMP_ROLE_NONE;
    if (name == "output.weight" || has_substr(name, "shared_head_head.weight") || has_substr(name, "lm_head")) {
        r |= AMP_ROLE_OUTPUT;
    }
    if (name == "token_embd.weight" || has_suffix(name, "embd.weight") || has_substr(name, "per_layer_tok_embd")) {
        r |= AMP_ROLE_EMBED;
    }
    if (has_substr(name, "nextn.") || has_substr(name, ".mtp.")) {
        r |= AMP_ROLE_MTP;
    }
    if (ne2 > 1 && has_substr(name, "_exps")) {
        r |= AMP_ROLE_MOE_EXPERT;
    }
    if (has_substr(name, "ffn_gate_inp") || has_substr(name, "router")) {
        r |= AMP_ROLE_MOE_ROUTER | AMP_ROLE_STRUCTURAL;
    }
    if (has_substr(name, "_shexp")) {
        r |= AMP_ROLE_SHARED_EXP;
    }
    // Restrict name-based bottleneck fallback strictly to supported 2D weight stems (never biases or 1D norms).
    if (ne0 > 1 && ne1 > 1 && ne2 <= 1 &&
        (has_suffix(name, ".ffn_latent_up.weight")   || has_suffix(name, ".ffn_latent_down.weight") ||
         has_suffix(name, ".moe_latent_up.weight")   || has_suffix(name, ".moe_latent_down.weight") ||
         has_suffix(name, ".ffn_routed_up.weight")   || has_suffix(name, ".ffn_routed_down.weight") ||
         has_suffix(name, ".ffn_routed_proj.weight"))) {
        r |= AMP_ROLE_MOE_BOTTLENECK;
    }
    if (amp_is_named_structural_tensor(name)) {
        r |= AMP_ROLE_STRUCTURAL;
    }
    if (has_substr(name, "attn_")) {
        r |= AMP_ROLE_ATTN;
    }
    if (has_substr(name, "ffn_")) {
        r |= AMP_ROLE_FFN;
    }
    if (has_substr(name, "ssm_")) {
        r |= AMP_ROLE_SSM_GDN;
    }
    const bool small_elems = amp_is_small_tensor(ne0, ne1, ne2);
    // A routed-expert 3D tensor or shared MoE bottleneck is never a "tiny structural" tensor.
    const bool routed_experts_3d = ne2 > 1 && has_substr(name, "_exps");
    if (small_elems && !routed_experts_3d && !(ne0 > 1 && ne1 > 1 && amp_is_attention_projection(name)) &&
        !(r & (AMP_ROLE_OUTPUT | AMP_ROLE_EMBED | AMP_ROLE_MOE_BOTTLENECK))) {
        r |= AMP_ROLE_STRUCTURAL;
    }
    return r;
}

AmpCalWriter::~AmpCalWriter() {
    if (fp_) {
        auto * ofs = reinterpret_cast<std::ofstream *>(fp_);
        ofs->close();
        delete ofs;
        fp_ = nullptr;
        if (!finalized_ && !tmp_path_.empty()) {
            std::error_code ec;
            fs::remove(tmp_path_, ec);
        }
    }
}

bool AmpCalWriter::open(const std::string & out_path, const AmpCalMetadata & meta_init, std::string * err) {
    (void) meta_init;
    final_path_ = out_path;
    tmp_path_   = make_unique_tmp_path(fs::path(out_path)).string();
    toc_.clear();
    finalized_ = false;

    std::error_code ec;
    const fs::path p(tmp_path_);
    if (p.has_parent_path()) {
        fs::create_directories(p.parent_path(), ec);
    }

    auto * ofs = new std::ofstream(p, std::ios::binary | std::ios::trunc);
    if (!ofs->is_open()) {
        delete ofs;
        if (err) *err = "failed to open '" + tmp_path_ + "' for writing";
        return false;
    }

    FileHeaderRaw hdr{};
    std::memcpy(hdr.magic, AMPCAL_MAGIC, 8);
    hdr.version      = out_version_;
    hdr.endian_magic = AMPCAL_ENDIAN_LE;
    if (!write_pod(*ofs, hdr)) {
        ofs->close();
        delete ofs;
        fs::remove(p, ec);
        if (err) *err = "failed to write AMPCAL header placeholder";
        return false;
    }
    fp_ = ofs;
    return true;
}

bool AmpCalWriter::write_hess_group(const AmpHessGroupData & g, std::string * err) {
    if (!fp_) {
        if (err) *err = "AmpCalWriter not open";
        return false;
    }
    auto * ofs = reinterpret_cast<std::ofstream *>(fp_);
    const uint64_t start_off = (uint64_t) ofs->tellp();

    size_t n_tri = 0;
    if (!compute_triu_len_checked(g.K, n_tri) || g.n_experts <= 0 || g.n_experts > AMPCAL_MAX_EXPS) {
        if (err) *err = "invalid Hessian group dimensions for '" + g.rep_name + "'";
        return false;
    }

    if (g.kind == AMP_HESS_MOE_SUBSET_FULL && (out_version_ < AMPCAL_VERSION ||
            g.raw_expert_counts.size() != (size_t) g.n_experts || g.raw_counts_substituted || g.has_gate_mass > 1 ||
            (!g.has_gate_mass && (!g.gate_sum.empty() || !g.gate_sq.empty())))) {
        if (err) *err = "MOE_SUBSET_FULL requires v4+, original routing counts and a consistent gate block";
        return false;
    }
    if (g.has_weight_sums > 1u) {
        if (err) *err = "invalid has_weight_sums flag in group '" + g.rep_name + "'";
        return false;
    }
    if (g.has_weight_sums) {
        if (out_version_ < AMPCAL_VERSION) {
            if (err) *err = "weight-sum block requires AMPCAL v4/v5 output (cannot write to v3)";
            return false;
        }
        if (g.kind != AMP_HESS_FULL_TRIU &&
            (g.expert_w_sum.size() != (size_t) g.n_experts || g.expert_w2_sum.size() != (size_t) g.n_experts)) {
            if (err) *err = "weight-sum vectors of the wrong length in group '" + g.rep_name + "'";
            return false;
        }
        if (g.kind != AMP_HESS_FULL_TRIU && out_version_ < AMPCAL_VERSION_V5) {
            out_version_ = AMPCAL_VERSION_V5; // auto-upgrade only when a group actually carries v5 weight sums
        }
    }

    // Hash the exact serialized group bytes incrementally into group_sha256.
    Sha256 sha;
    auto write_and_hash = [&](const void * ptr, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        sha.update(ptr, nbytes);
        ofs->write(reinterpret_cast<const char *>(ptr), (std::streamsize) nbytes);
        return ofs->good();
    };
    auto write_pod_h = [&](const auto & v) -> bool {
        return write_and_hash(&v, sizeof(v));
    };
    auto write_str_h = [&](const std::string & s) -> bool {
        const uint32_t len = (uint32_t) s.size();
        if (!write_pod_h(len)) return false;
        return write_and_hash(s.data(), len);
    };

    const uint32_t kind_u32 = (uint32_t) g.kind;
    if (!write_pod_h(g.group_id) ||
        !write_str_h(g.rep_name) ||
        !write_pod_h(g.K) ||
        !write_pod_h(g.n_experts) ||
        !write_pod_h(kind_u32) ||
        !write_pod_h(g.shared_ntok)) {
        if (err) *err = "failed writing Hessian group header";
        return false;
    }

    const std::vector<uint64_t> * raw_cnt_ptr =
        (g.raw_expert_counts.size() == (size_t) g.n_experts) ? &g.raw_expert_counts : &g.expert_counts;

    // v4/v5 tail of every MoE group: u8 flags (bit0=gate_mass, bit1=raw_substituted, bit2=weight_sums[v5]),
    // followed by gate_sum/gate_sq f64[E] (if bit0) and expert_w_sum/expert_w2_sum f64[E] (if bit2).
    const bool raw_given = (g.raw_expert_counts.size() == (size_t) g.n_experts);
    const uint8_t tail_flag = (uint8_t) ((g.has_gate_mass ? 1u : 0u) |
                                         ((!raw_given || g.raw_counts_substituted) ? 2u : 0u) |
                                         (g.has_weight_sums ? 4u : 0u));
    const bool gate_ok = !g.has_gate_mass ||
        (g.gate_sum.size() == (size_t) g.n_experts && g.gate_sq.size() == (size_t) g.n_experts);
    auto write_gate_tail = [&]() -> bool {
        if (out_version_ < AMPCAL_VERSION) return !g.has_gate_mass && !g.has_weight_sums; // v3 layout has no gate/weight block
        if (!write_pod_h(tail_flag)) return false;
        if (g.has_gate_mass) {
            if (!write_and_hash(g.gate_sum.data(), (size_t) g.n_experts * sizeof(double)) ||
                !write_and_hash(g.gate_sq.data(), (size_t) g.n_experts * sizeof(double))) {
                return false;
            }
        }
        if (g.has_weight_sums) {
            if (!write_and_hash(g.expert_w_sum.data(), (size_t) g.n_experts * sizeof(double)) ||
                !write_and_hash(g.expert_w2_sum.data(), (size_t) g.n_experts * sizeof(double))) {
                return false;
            }
        }
        return true;
    };
    if (g.kind != AMP_HESS_FULL_TRIU && !gate_ok) {
        if (err) *err = "gate-mass vectors of the wrong length in group '" + g.rep_name + "'";
        return false;
    }

    if (g.kind == AMP_HESS_FULL_TRIU) {
        if (g.shared_triu_f32.size() != n_tri || g.diag_f64.size() != (size_t) g.K) {
            if (err) *err = "size mismatch in FULL_TRIU group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.shared_triu_f32.data(), n_tri * sizeof(float)) ||
            !write_and_hash(g.diag_f64.data(), (size_t) g.K * sizeof(double))) {
            if (err) *err = "I/O error writing FULL_TRIU group '" + g.rep_name + "'";
            return false;
        }
    } else if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        size_t n_ed = 0;
        if (!safe_mul_size((size_t) g.n_experts, (size_t) g.K, n_ed) ||
            g.shared_triu_f32.size() != n_tri || g.diag_f64.size() != n_ed || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in MOE_SHARED_PLUS_DIAG group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.shared_triu_f32.data(), n_tri * sizeof(float)) ||
            !write_and_hash(g.diag_f64.data(), n_ed * sizeof(double)) ||
            !write_and_hash(g.expert_counts.data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_and_hash(raw_cnt_ptr->data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_gate_tail()) {
            if (err) *err = "I/O error writing MOE_SHARED_PLUS_DIAG group '" + g.rep_name + "'";
            return false;
        }
    } else if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        size_t n_et = 0;
        if (!safe_mul_size((size_t) g.n_experts, n_tri, n_et) ||
            g.shared_triu_f32.size() != n_tri || g.expert_triu_f32.size() != n_et || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in MOE_PER_EXPERT_FULL group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.shared_triu_f32.data(), n_tri * sizeof(float)) ||
            !write_and_hash(g.expert_triu_f32.data(), n_et * sizeof(float)) ||
            !write_and_hash(g.expert_counts.data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_and_hash(raw_cnt_ptr->data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_gate_tail()) {
            if (err) *err = "I/O error writing MOE_PER_EXPERT_FULL group '" + g.rep_name + "'";
            return false;
        }
    } else if (g.kind == AMP_HESS_DIAG_ONLY) {
        size_t n_ed = 0;
        if (!safe_mul_size((size_t) g.n_experts, (size_t) g.K, n_ed) ||
            g.diag_f64.size() != n_ed || g.expert_counts.size() != (size_t) g.n_experts) {
            if (err) *err = "size mismatch in DIAG_ONLY group '" + g.rep_name + "'";
            return false;
        }
        if (!write_and_hash(g.diag_f64.data(), n_ed * sizeof(double)) ||
            !write_and_hash(g.expert_counts.data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_and_hash(raw_cnt_ptr->data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_gate_tail()) {
            if (err) *err = "I/O error writing DIAG_ONLY group '" + g.rep_name + "'";
            return false;
        }
    } else if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
        const size_t n_sel = g.subset_ids.size();
        size_t n_st = 0;
        bool ids_ok = n_sel >= 1 && n_sel <= (size_t) g.n_experts && n_sel <= (size_t) UINT32_MAX;
        for (size_t i = 0; ids_ok && i < n_sel; ++i) {
            ids_ok = g.subset_ids[i] >= 0 && g.subset_ids[i] < g.n_experts && (i == 0 || g.subset_ids[i] > g.subset_ids[i - 1]);
        }
        if (!ids_ok || !safe_mul_size(n_sel, n_tri, n_st) || g.expert_triu_f32.size() != n_st ||
            g.expert_counts.size() != (size_t) g.n_experts || !g.shared_triu_f32.empty() || !g.diag_f64.empty()) {
            if (err) *err = "size mismatch / bad subset ids in MOE_SUBSET_FULL group '" + g.rep_name + "'";
            return false;
        }
        const uint32_t n_sel_u32 = (uint32_t) n_sel;
        if (!write_pod_h(n_sel_u32) ||
            !write_and_hash(g.subset_ids.data(), n_sel * sizeof(int32_t)) ||
            !write_and_hash(g.expert_triu_f32.data(), n_st * sizeof(float)) ||
            !write_and_hash(g.expert_counts.data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_and_hash(raw_cnt_ptr->data(), (size_t) g.n_experts * sizeof(uint64_t)) ||
            !write_gate_tail()) {
            if (err) *err = "I/O error writing MOE_SUBSET_FULL group '" + g.rep_name + "'";
            return false;
        }
    } else {
        if (err) *err = "unsupported AmpHessKind in write_hess_group";
        return false;
    }

    const uint64_t end_off = (uint64_t) ofs->tellp();
    AmpHessTocEntry te;
    te.group_id     = g.group_id;
    te.rep_name     = g.rep_name;
    te.K            = g.K;
    te.n_experts    = g.n_experts;
    te.kind         = g.kind;
    te.file_off     = start_off;
    te.byte_size    = end_off - start_off;
    te.group_sha256 = sha.finish();
    toc_.push_back(std::move(te));
    return true;
}

bool AmpCalWriter::finalize(const AmpCalMetadata & meta_final, std::string * err) {
    if (!fp_) {
        if (err) *err = "AmpCalWriter not open";
        return false;
    }
    auto * ofs = reinterpret_cast<std::ofstream *>(fp_);

    std::ostringstream meta_ss(std::ios::binary);
    if (!write_metadata_blob(meta_ss, meta_final)) {
        if (err) *err = "failed serializing metadata section";
        return false;
    }
    const std::string meta_bytes = meta_ss.str();

    std::ostringstream toc_ss(std::ios::binary);
    for (const auto & te : toc_) {
        if (!write_pod(toc_ss, te.group_id) ||
            !write_str(toc_ss, te.rep_name) ||
            !write_pod(toc_ss, te.K) ||
            !write_pod(toc_ss, te.n_experts) ||
            !write_pod(toc_ss, (uint32_t) te.kind) ||
            !write_pod(toc_ss, te.file_off) ||
            !write_pod(toc_ss, te.byte_size)) {
            if (err) *err = "failed serializing TOC section";
            return false;
        }
        toc_ss.write(reinterpret_cast<const char *>(te.group_sha256.data()), 32);
    }
    const std::string toc_bytes = toc_ss.str();

    Sha256 mt_sha;
    mt_sha.update(meta_bytes.data(), meta_bytes.size());
    mt_sha.update(toc_bytes.data(), toc_bytes.size());
    const auto mt_digest = mt_sha.finish();

    const uint64_t meta_off = (uint64_t) ofs->tellp();
    ofs->write(meta_bytes.data(), (std::streamsize) meta_bytes.size());
    const uint64_t toc_off = (uint64_t) ofs->tellp();
    ofs->write(toc_bytes.data(), (std::streamsize) toc_bytes.size());
    if (!ofs->good()) {
        if (err) *err = "failed writing metadata/TOC sections";
        return false;
    }

    FileHeaderRaw hdr{};
    std::memcpy(hdr.magic, AMPCAL_MAGIC, 8);
    hdr.version      = out_version_;
    hdr.endian_magic = AMPCAL_ENDIAN_LE;
    hdr.meta_off     = meta_off;
    hdr.meta_size    = (uint64_t) meta_bytes.size();
    hdr.toc_off      = toc_off;
    hdr.toc_size     = (uint64_t) toc_bytes.size();
    hdr.toc_count    = (uint64_t) toc_.size();
    hdr.reserved     = meta_final.degraded ? AMPCAL_HDR_DEGRADED : 0ull;   // not covered by the meta/TOC hash: readers older than this flag ignore it
    std::memcpy(hdr.meta_toc_sha256, mt_digest.data(), 32);

    ofs->seekp(0, std::ios::beg);
    if (!write_pod(*ofs, hdr)) {
        if (err) *err = "failed backpatching AMPCAL header";
        return false;
    }
    ofs->flush();
    ofs->close();
    const bool ok = !ofs->fail();   // after close(): a failed close/flush is only visible here
    delete ofs;
    fp_ = nullptr;

    if (!ok) {
        std::error_code ec;
        fs::remove(tmp_path_, ec);
        if (err) *err = "flush failed on '" + tmp_path_ + "'";
        return false;
    }

    if (!atomic_replace_file(fs::path(tmp_path_), fs::path(final_path_), err)) {
        std::error_code ec;
        fs::remove(tmp_path_, ec);
        return false;
    }
    finalized_ = true;
    return true;
}

AmpCalReader::~AmpCalReader() {
    close();
}

void AmpCalReader::close() {
    version_ = 0;
    path_.clear();
    file_size_ = 0;
    meta_ = AmpCalMetadata{};
    tensor_to_group_.clear();
    group_to_toc_idx_.clear();
}

bool AmpCalReader::open(const std::string & path, std::string * err) {
    close();
    std::error_code ec;
    const uint64_t fsz = (uint64_t) fs::file_size(fs::path(path), ec);
    if (ec || fsz < AMPCAL_HEADER_SIZE) {
        if (err) *err = "cannot stat or truncated AMPCAL file '" + path + "'";
        return false;
    }

    std::ifstream ifs(fs::path(path), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open AMPCAL file '" + path + "'";
        return false;
    }

    FileHeaderRaw hdr{};
    if (!read_pod(ifs, hdr)) {
        if (err) *err = "truncated AMPCAL header in '" + path + "'";
        return false;
    }
    if (std::memcmp(hdr.magic, AMPCAL_MAGIC, 8) != 0) {
        if (err) *err = "invalid AMPCAL magic in '" + path + "'";
        return false;
    }
    if (hdr.version != AMPCAL_VERSION_V2 && hdr.version != AMPCAL_VERSION_V3 &&
        hdr.version != AMPCAL_VERSION && hdr.version != AMPCAL_VERSION_V5) {
        if (err) *err = "unsupported AMPCAL version " + std::to_string(hdr.version);
        return false;
    }
    if (hdr.endian_magic != AMPCAL_ENDIAN_LE) {
        if (err) *err = "incompatible AMPCAL byte order";
        return false;
    }
    // Strict file-bounds validation before allocating a single byte!
    if (hdr.meta_off < AMPCAL_HEADER_SIZE || hdr.meta_off > fsz ||
        hdr.meta_size > fsz - hdr.meta_off || hdr.meta_size > (512ULL << 20) ||
        hdr.toc_off < AMPCAL_HEADER_SIZE || hdr.toc_off > fsz ||
        hdr.toc_size > fsz - hdr.toc_off || hdr.toc_size > (512ULL << 20) ||
        hdr.toc_count > AMPCAL_MAX_GROUPS) {
        if (err) *err = "corrupt AMPCAL header bounds or excessive section sizes";
        return false;
    }

    // Read meta & TOC blobs and verify cryptographic SHA-256 before parsing!
    std::string meta_bytes((size_t) hdr.meta_size, '\0');
    ifs.seekg((std::streamoff) hdr.meta_off, std::ios::beg);
    ifs.read(meta_bytes.data(), (std::streamsize) hdr.meta_size);
    if ((uint64_t) ifs.gcount() != hdr.meta_size) {
        if (err) *err = "short read on AMPCAL metadata";
        return false;
    }

    std::string toc_bytes((size_t) hdr.toc_size, '\0');
    ifs.seekg((std::streamoff) hdr.toc_off, std::ios::beg);
    ifs.read(toc_bytes.data(), (std::streamsize) hdr.toc_size);
    if ((uint64_t) ifs.gcount() != hdr.toc_size) {
        if (err) *err = "short read on AMPCAL TOC";
        return false;
    }

    Sha256 mt_sha;
    mt_sha.update(meta_bytes.data(), meta_bytes.size());
    mt_sha.update(toc_bytes.data(), toc_bytes.size());
    const auto got_mt = mt_sha.finish();
    if (std::memcmp(got_mt.data(), hdr.meta_toc_sha256, 32) != 0) {
        if (err) *err = "AMPCAL metadata/TOC SHA-256 checksum mismatch (file corrupted)";
        return false;
    }
    meta_toc_sha256_ = got_mt;

    std::istringstream meta_is(meta_bytes, std::ios::binary);
    if (!read_metadata_blob(meta_is, meta_, hdr.version) || meta_is.peek() != std::char_traits<char>::eof()) {
        if (err) *err = "failed parsing AMPCAL metadata blob (or trailing bytes)";
        return false;
    }

    std::istringstream toc_is(toc_bytes, std::ios::binary);
    meta_.hess_toc.resize((size_t) hdr.toc_count);
    for (uint64_t i = 0; i < hdr.toc_count; ++i) {
        auto & te = meta_.hess_toc[(size_t) i];
        uint32_t kind_u32 = 0;
        if (!read_pod(toc_is, te.group_id) ||
            !read_str(toc_is, te.rep_name) ||
            !read_pod(toc_is, te.K) ||
            !read_pod(toc_is, te.n_experts) ||
            !read_pod(toc_is, kind_u32) ||
            !read_pod(toc_is, te.file_off) ||
            !read_pod(toc_is, te.byte_size)) {
            if (err) *err = "failed parsing AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        toc_is.read(reinterpret_cast<char *>(te.group_sha256.data()), 32);
        if (toc_is.gcount() != 32) {
            if (err) *err = "truncated SHA-256 in AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        if (kind_u32 != (uint32_t) AMP_HESS_NONE &&
            kind_u32 != (uint32_t) AMP_HESS_FULL_TRIU &&
            kind_u32 != (uint32_t) AMP_HESS_MOE_SHARED_PLUS_DIAG &&
            kind_u32 != (uint32_t) AMP_HESS_MOE_PER_EXPERT_FULL &&
            kind_u32 != (uint32_t) AMP_HESS_DIAG_ONLY &&
            kind_u32 != (uint32_t) AMP_HESS_MOE_SUBSET_FULL) {
            if (err) *err = "unknown AmpHessKind " + std::to_string(kind_u32) + " in AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        te.kind = (AmpHessKind) kind_u32;
        if (te.kind == AMP_HESS_MOE_SUBSET_FULL && hdr.version < AMPCAL_VERSION) {
            if (err) *err = "MOE_SUBSET_FULL requires AMPCAL v4+";
            return false;
        }
        if (te.K <= 0 || te.K > AMPCAL_MAX_K || te.n_experts <= 0 || te.n_experts > AMPCAL_MAX_EXPS ||
            te.file_off < AMPCAL_HEADER_SIZE || te.file_off > fsz || te.byte_size > fsz - te.file_off) {
            if (err) *err = "invalid bounds in AMPCAL TOC entry " + std::to_string(i);
            return false;
        }
        if (group_to_toc_idx_.count(te.group_id)) {
            if (err) *err = "duplicate group_id " + std::to_string(te.group_id) + " in AMPCAL TOC";
            return false;
        }
        group_to_toc_idx_[te.group_id] = (size_t) i;
    }
    if (toc_is.peek() != std::char_traits<char>::eof()) {
        if (err) *err = "unexpected trailing bytes in AMPCAL TOC";
        return false;
    }

    for (const auto & tr : meta_.topology.tensors) {
        if (tr.hess_group_id != UINT32_MAX) {
            tensor_to_group_[tr.name] = tr.hess_group_id;
        }
    }

    meta_.degraded = (hdr.reserved & AMPCAL_HDR_DEGRADED) != 0ull;
    version_   = hdr.version;
    path_      = path;
    file_size_ = fsz;
    return true;
}

uint32_t AmpCalReader::find_group_for_tensor(const std::string & tensor_name) const {
    auto it = tensor_to_group_.find(tensor_name);
    if (it != tensor_to_group_.end()) return it->second;
    return UINT32_MAX;
}

bool AmpCalReader::load_hess_group(uint32_t group_id, AmpHessGroupData & out, std::string * err) const {
    auto it = group_to_toc_idx_.find(group_id);
    if (it == group_to_toc_idx_.end()) {
        if (err) *err = "Hessian group_id " + std::to_string(group_id) + " not found in TOC";
        return false;
    }
    const auto & te = meta_.hess_toc[it->second];
    if (te.file_off > file_size_ || te.byte_size > file_size_ - te.file_off) {
        if (err) *err = "Hessian group TOC range exceeds file size";
        return false;
    }

    std::ifstream ifs(fs::path(path_), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open '" + path_ + "' to read Hessian group";
        return false;
    }
    ifs.seekg((std::streamoff) te.file_off, std::ios::beg);
    if (!ifs) {
        if (err) *err = "seek failed reading Hessian group " + std::to_string(group_id);
        return false;
    }

    // Stream-read and hash the group payload so we catch any bitflip or truncation before trusting a single float.
    Sha256 sha;
    uint64_t bytes_read = 0;
    auto read_and_hash = [&](void * dst, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        if (bytes_read > te.byte_size || (uint64_t) nbytes > te.byte_size - bytes_read) return false;
        ifs.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
        if ((size_t) ifs.gcount() != nbytes) return false;
        sha.update(dst, nbytes);
        bytes_read += (uint64_t) nbytes;
        return true;
    };
    auto read_pod_h = [&](auto & v) -> bool {
        return read_and_hash(&v, sizeof(v));
    };
    auto read_str_h = [&](std::string & s, uint32_t max_len = 65536u) -> bool {
        uint32_t len = 0;
        if (!read_pod_h(len) || len > max_len) return false;
        s.resize(len);
        return read_and_hash(s.data(), len);
    };

    out = AmpHessGroupData{};
    uint32_t kind_u32 = 0;
    if (!read_pod_h(out.group_id) ||
        !read_str_h(out.rep_name) ||
        !read_pod_h(out.K) ||
        !read_pod_h(out.n_experts) ||
        !read_pod_h(kind_u32) ||
        !read_pod_h(out.shared_ntok)) {
        if (err) *err = "failed reading Hessian group header";
        return false;
    }
    out.kind = (AmpHessKind) kind_u32;

    // Cross-check group header against verified TOC entry!
    if (out.group_id != te.group_id || out.K != te.K || out.n_experts != te.n_experts || out.kind != te.kind || out.rep_name != te.rep_name) {
        if (err) *err = "Hessian group header disagrees with TOC metadata";
        return false;
    }

    size_t n_tri = 0;
    if (!compute_triu_len_checked(out.K, n_tri)) {
        if (err) *err = "invalid K in Hessian group";
        return false;
    }

    const uint64_t rem_bytes = (te.byte_size >= bytes_read) ? (te.byte_size - bytes_read) : 0u;

    const bool has_raw_cnts = (version_ >= AMPCAL_VERSION_V3);
    const bool has_gate_blk = (version_ >= AMPCAL_VERSION);
    const bool allow_wsum_blk = (version_ >= AMPCAL_VERSION_V5);
    // bytes left after the fixed part must be exactly the count vectors (+ for v4: flag + optional gate 2*E*f64; + for v5: optional wsum 2*E*f64)
    auto tail_len_ok = [&](uint64_t rem, uint64_t cnt_bytes, size_t one_u64_vec) -> bool {
        if (!has_gate_blk) return rem == cnt_bytes;
        const uint64_t base = cnt_bytes + 1u;
        const uint64_t blk2 = 2u * (uint64_t) one_u64_vec;
        if (rem == base || rem == base + blk2) return true;
        return allow_wsum_blk && rem == base + 2u * blk2;
    };
    auto read_gate_tail = [&]() -> bool {
        if (!has_gate_blk) return true;
        uint8_t fl = 0;
        const uint8_t max_fl = allow_wsum_blk ? 7u : 3u;
        if (!read_pod_h(fl) || fl > max_fl) return false;
        out.has_gate_mass = (uint8_t) (fl & 1u);
        out.raw_counts_substituted = (uint8_t) ((fl >> 1) & 1u);
        out.has_weight_sums = (uint8_t) ((fl >> 2) & 1u);
        if (out.has_gate_mass) {
            out.gate_sum.resize((size_t) out.n_experts);
            out.gate_sq.resize((size_t) out.n_experts);
            if (!read_and_hash(out.gate_sum.data(), (size_t) out.n_experts * sizeof(double)) ||
                !read_and_hash(out.gate_sq.data(), (size_t) out.n_experts * sizeof(double))) {
                return false;
            }
        }
        if (out.has_weight_sums) {
            out.expert_w_sum.resize((size_t) out.n_experts);
            out.expert_w2_sum.resize((size_t) out.n_experts);
            if (!read_and_hash(out.expert_w_sum.data(), (size_t) out.n_experts * sizeof(double)) ||
                !read_and_hash(out.expert_w2_sum.data(), (size_t) out.n_experts * sizeof(double))) {
                return false;
            }
        }
        return true;
    };
    if (out.kind == AMP_HESS_FULL_TRIU) {
        size_t tri_b = 0, d_b = 0;
        if (!safe_mul_size(n_tri, sizeof(float), tri_b) || !safe_mul_size((size_t) out.K, sizeof(double), d_b) ||
            (uint64_t) tri_b > rem_bytes || (uint64_t) d_b != rem_bytes - (uint64_t) tri_b) {
            if (err) *err = "size mismatch/overflow sizing FULL_TRIU group vs TOC";
            return false;
        }
        out.shared_triu_f32.resize(n_tri);
        out.diag_f64.resize((size_t) out.K);
        if (!read_and_hash(out.shared_triu_f32.data(), tri_b) || !read_and_hash(out.diag_f64.data(), d_b)) {
            if (err) *err = "short read on FULL_TRIU group";
            return false;
        }
    } else if (out.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        size_t n_ed = 0, tri_b = 0, d_b = 0, c_b = 0;
        const uint64_t mult_c = has_raw_cnts ? 2u : 1u;
        if (!safe_mul_size((size_t) out.n_experts, (size_t) out.K, n_ed) ||
            !safe_mul_size(n_tri, sizeof(float), tri_b) ||
            !safe_mul_size(n_ed, sizeof(double), d_b) ||
            !safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b) ||
            (uint64_t) tri_b > rem_bytes ||
            (uint64_t) d_b > rem_bytes - (uint64_t) tri_b ||
            !tail_len_ok(rem_bytes - (uint64_t) tri_b - (uint64_t) d_b, (uint64_t) c_b * mult_c, c_b)) {
            if (err) *err = "size mismatch/overflow sizing MOE_SHARED_PLUS_DIAG group vs TOC";
            return false;
        }
        out.shared_triu_f32.resize(n_tri);
        out.diag_f64.resize(n_ed);
        out.expert_counts.resize((size_t) out.n_experts);
        if (!read_and_hash(out.shared_triu_f32.data(), tri_b) ||
            !read_and_hash(out.diag_f64.data(), d_b) ||
            !read_and_hash(out.expert_counts.data(), c_b)) {
            if (err) *err = "short read on MOE_SHARED_PLUS_DIAG group";
            return false;
        }
        if (has_raw_cnts) {
            out.raw_expert_counts.resize((size_t) out.n_experts);
            if (!read_and_hash(out.raw_expert_counts.data(), c_b)) {
                if (err) *err = "short read on MOE_SHARED_PLUS_DIAG raw counts";
                return false;
            }
        } else {
            out.raw_expert_counts = out.expert_counts;
            out.raw_counts_substituted = 1;   // v2 file: there never was a raw vector
        }
        if (!read_gate_tail()) {
            if (err) *err = "short read on MOE_SHARED_PLUS_DIAG gate-mass block";
            return false;
        }
    } else if (out.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        size_t n_et = 0, tri_b = 0, et_b = 0, c_b = 0;
        const uint64_t mult_c = has_raw_cnts ? 2u : 1u;
        if (!safe_mul_size((size_t) out.n_experts, n_tri, n_et) ||
            !safe_mul_size(n_tri, sizeof(float), tri_b) ||
            !safe_mul_size(n_et, sizeof(float), et_b) ||
            !safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b) ||
            (uint64_t) tri_b > rem_bytes ||
            (uint64_t) et_b > rem_bytes - (uint64_t) tri_b ||
            !tail_len_ok(rem_bytes - (uint64_t) tri_b - (uint64_t) et_b, (uint64_t) c_b * mult_c, c_b)) {
            if (err) *err = "size mismatch/overflow sizing MOE_PER_EXPERT_FULL group vs TOC";
            return false;
        }
        out.shared_triu_f32.resize(n_tri);
        out.expert_triu_f32.resize(n_et);
        out.expert_counts.resize((size_t) out.n_experts);
        if (!read_and_hash(out.shared_triu_f32.data(), tri_b) ||
            !read_and_hash(out.expert_triu_f32.data(), et_b) ||
            !read_and_hash(out.expert_counts.data(), c_b)) {
            if (err) *err = "short read on MOE_PER_EXPERT_FULL group";
            return false;
        }
        if (has_raw_cnts) {
            out.raw_expert_counts.resize((size_t) out.n_experts);
            if (!read_and_hash(out.raw_expert_counts.data(), c_b)) {
                if (err) *err = "short read on MOE_PER_EXPERT_FULL raw counts";
                return false;
            }
        } else {
            out.raw_expert_counts = out.expert_counts;
            out.raw_counts_substituted = 1;   // v2 file: there never was a raw vector
        }
        if (!read_gate_tail()) {
            if (err) *err = "short read on MOE_PER_EXPERT_FULL gate-mass block";
            return false;
        }
    } else if (out.kind == AMP_HESS_DIAG_ONLY) {
        size_t n_ed = 0, d_b = 0, c_b = 0;
        const uint64_t mult_c = has_raw_cnts ? 2u : 1u;
        if (!safe_mul_size((size_t) out.n_experts, (size_t) out.K, n_ed) ||
            !safe_mul_size(n_ed, sizeof(double), d_b) ||
            !safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b) ||
            (uint64_t) d_b > rem_bytes ||
            !tail_len_ok(rem_bytes - (uint64_t) d_b, (uint64_t) c_b * mult_c, c_b)) {
            if (err) *err = "size mismatch/overflow sizing DIAG_ONLY group vs TOC";
            return false;
        }
        out.diag_f64.resize(n_ed);
        out.expert_counts.resize((size_t) out.n_experts);
        if (!read_and_hash(out.diag_f64.data(), d_b) || !read_and_hash(out.expert_counts.data(), c_b)) {
            if (err) *err = "short read on DIAG_ONLY group";
            return false;
        }
        if (has_raw_cnts) {
            out.raw_expert_counts.resize((size_t) out.n_experts);
            if (!read_and_hash(out.raw_expert_counts.data(), c_b)) {
                if (err) *err = "short read on DIAG_ONLY raw counts";
                return false;
            }
        } else {
            out.raw_expert_counts = out.expert_counts;
            out.raw_counts_substituted = 1;   // v2 file: there never was a raw vector
        }
        if (!read_gate_tail()) {
            if (err) *err = "short read on DIAG_ONLY gate-mass block";
            return false;
        }
    } else if (out.kind == AMP_HESS_MOE_SUBSET_FULL) {
        uint32_t n_sel = 0;
        if (!read_pod_h(n_sel) || n_sel == 0u || (int64_t) n_sel > out.n_experts) {
            if (err) *err = "bad subset size in MOE_SUBSET_FULL group";
            return false;
        }
        size_t n_st = 0, ids_b = 0, st_b = 0, c_b = 0;
        const uint64_t rem2 = rem_bytes - 4u;   // rem_bytes was taken before the n_sel word
        if (!has_raw_cnts || !has_gate_blk ||
            !safe_mul_size((size_t) n_sel, n_tri, n_st) ||
            !safe_mul_size((size_t) n_sel, sizeof(int32_t), ids_b) ||
            !safe_mul_size(n_st, sizeof(float), st_b) ||
            !safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b) ||
            (uint64_t) ids_b > rem2 || (uint64_t) st_b > rem2 - (uint64_t) ids_b ||
            !tail_len_ok(rem2 - (uint64_t) ids_b - (uint64_t) st_b, (uint64_t) c_b * 2u, c_b)) {
            if (err) *err = "size mismatch/overflow sizing MOE_SUBSET_FULL group vs TOC";
            return false;
        }
        out.subset_ids.resize((size_t) n_sel);
        if (!read_and_hash(out.subset_ids.data(), ids_b)) {
            if (err) *err = "short read on MOE_SUBSET_FULL ids";
            return false;
        }
        for (size_t i = 0; i < out.subset_ids.size(); ++i) {
            const int32_t id = out.subset_ids[i];
            if (id < 0 || id >= out.n_experts || (i > 0 && id <= out.subset_ids[i - 1])) {
                if (err) *err = "MOE_SUBSET_FULL group '" + out.rep_name + "': subset ids not strictly ascending in [0, E)";
                return false;
            }
        }
        out.expert_triu_f32.resize(n_st);
        out.expert_counts.resize((size_t) out.n_experts);
        out.raw_expert_counts.resize((size_t) out.n_experts);
        if (!read_and_hash(out.expert_triu_f32.data(), st_b) ||
            !read_and_hash(out.expert_counts.data(), c_b) ||
            !read_and_hash(out.raw_expert_counts.data(), c_b) ||
            !read_gate_tail() || out.raw_counts_substituted) {
            if (err) *err = "short read or substituted counts in MOE_SUBSET_FULL group";
            return false;
        }
    } else {
        if (err) *err = "unknown AmpHessKind in file";
        return false;
    }

    if (bytes_read != te.byte_size) {
        if (err) *err = "Hessian group byte length mismatch vs TOC";
        return false;
    }
    const auto got_sha = sha.finish();
    if (std::memcmp(got_sha.data(), te.group_sha256.data(), 32) != 0) {
        if (err) *err = "Hessian group SHA-256 checksum mismatch for '" + out.rep_name + "'";
        return false;
    }
    return true;
}

bool AmpCalReader::load_hess_group_counts(uint32_t group_id, AmpHessGroupData & out, std::string * err) const {
    auto it = group_to_toc_idx_.find(group_id);
    if (it == group_to_toc_idx_.end()) {
        if (err) *err = "Hessian group_id " + std::to_string(group_id) + " not found in TOC";
        return false;
    }
    const auto & te = meta_.hess_toc[it->second];
    if (te.file_off > file_size_ || te.byte_size > file_size_ - te.file_off) {
        if (err) *err = "Hessian group TOC range exceeds file size";
        return false;
    }

    std::ifstream ifs(fs::path(path_), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open '" + path_ + "' to read Hessian group counts";
        return false;
    }
    ifs.seekg((std::streamoff) te.file_off, std::ios::beg);
    if (!ifs) {
        if (err) *err = "seek failed reading Hessian group counts " + std::to_string(group_id);
        return false;
    }

    uint64_t bytes_pos = 0;
    auto read_raw = [&](void * dst, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        if (bytes_pos > te.byte_size || (uint64_t) nbytes > te.byte_size - bytes_pos) return false;
        ifs.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
        if ((size_t) ifs.gcount() != nbytes) return false;
        bytes_pos += (uint64_t) nbytes;
        return true;
    };
    auto read_pod_c = [&](auto & v) -> bool { return read_raw(&v, sizeof(v)); };
    auto read_str_c = [&](std::string & s, uint32_t max_len = 65536u) -> bool {
        uint32_t len = 0;
        if (!read_pod_c(len) || len > max_len) return false;
        s.resize(len);
        return read_raw(s.data(), len);
    };

    out = AmpHessGroupData{};
    uint32_t kind_u32 = 0;
    if (!read_pod_c(out.group_id) ||
        !read_str_c(out.rep_name) ||
        !read_pod_c(out.K) ||
        !read_pod_c(out.n_experts) ||
        !read_pod_c(kind_u32) ||
        !read_pod_c(out.shared_ntok)) {
        if (err) *err = "failed reading Hessian group header";
        return false;
    }
    out.kind = (AmpHessKind) kind_u32;
    if (out.group_id != te.group_id || out.K != te.K || out.n_experts != te.n_experts || out.kind != te.kind || out.rep_name != te.rep_name) {
        if (err) *err = "Hessian group header disagrees with TOC metadata";
        return false;
    }
    if (out.kind == AMP_HESS_FULL_TRIU || out.kind == AMP_HESS_NONE) {
        return true;
    }

    size_t n_tri = 0;
    if (!compute_triu_len_checked(out.K, n_tri)) {
        if (err) *err = "invalid K in Hessian group";
        return false;
    }
    const uint64_t rem_bytes = (te.byte_size >= bytes_pos) ? (te.byte_size - bytes_pos) : 0u;
    const bool has_raw_cnts = (version_ >= AMPCAL_VERSION_V3);
    const bool has_gate_blk = (version_ >= AMPCAL_VERSION);
    const bool allow_wsum_blk = (version_ >= AMPCAL_VERSION_V5);

    uint64_t skip_bytes = 0;
    size_t c_b = 0;
    if (!safe_mul_size((size_t) out.n_experts, sizeof(uint64_t), c_b)) {
        if (err) *err = "overflow sizing expert counts";
        return false;
    }
    const uint64_t mult_c = has_raw_cnts ? 2u : 1u;
    if (out.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        size_t n_ed = 0, tri_b = 0, d_b = 0;
        if (!safe_mul_size((size_t) out.n_experts, (size_t) out.K, n_ed) ||
            !safe_mul_size(n_tri, sizeof(float), tri_b) ||
            !safe_mul_size(n_ed, sizeof(double), d_b) ||
            (uint64_t) tri_b > rem_bytes || (uint64_t) d_b > rem_bytes - (uint64_t) tri_b) {
            if (err) *err = "size mismatch/overflow skipping MOE_SHARED_PLUS_DIAG payload";
            return false;
        }
        skip_bytes = (uint64_t) tri_b + (uint64_t) d_b;
    } else if (out.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        size_t n_et = 0, tri_b = 0, et_b = 0;
        if (!safe_mul_size((size_t) out.n_experts, n_tri, n_et) ||
            !safe_mul_size(n_tri, sizeof(float), tri_b) ||
            !safe_mul_size(n_et, sizeof(float), et_b) ||
            (uint64_t) tri_b > rem_bytes || (uint64_t) et_b > rem_bytes - (uint64_t) tri_b) {
            if (err) *err = "size mismatch/overflow skipping MOE_PER_EXPERT_FULL payload";
            return false;
        }
        skip_bytes = (uint64_t) tri_b + (uint64_t) et_b;
    } else if (out.kind == AMP_HESS_DIAG_ONLY) {
        size_t n_ed = 0, d_b = 0;
        if (!safe_mul_size((size_t) out.n_experts, (size_t) out.K, n_ed) ||
            !safe_mul_size(n_ed, sizeof(double), d_b) ||
            (uint64_t) d_b > rem_bytes) {
            if (err) *err = "size mismatch/overflow skipping DIAG_ONLY payload";
            return false;
        }
        skip_bytes = (uint64_t) d_b;
    } else if (out.kind == AMP_HESS_MOE_SUBSET_FULL) {
        uint32_t n_sel = 0;
        if (version_ < AMPCAL_VERSION || !read_pod_c(n_sel) || n_sel < 1u || (int64_t) n_sel > out.n_experts) {
            if (err) *err = "invalid MOE_SUBSET_FULL header in counts load";
            return false;
        }
        size_t ids_b = 0, n_st = 0, st_b = 0;
        const uint64_t post_hdr_rem = (te.byte_size >= bytes_pos) ? (te.byte_size - bytes_pos) : 0u;
        if (!safe_mul_size((size_t) n_sel, sizeof(int32_t), ids_b) ||
            !safe_mul_size((size_t) n_sel, n_tri, n_st) ||
            !safe_mul_size(n_st, sizeof(float), st_b) ||
            (uint64_t) ids_b > post_hdr_rem || (uint64_t) st_b > post_hdr_rem - (uint64_t) ids_b) {
            if (err) *err = "size mismatch/overflow skipping MOE_SUBSET_FULL payload";
            return false;
        }
        skip_bytes = (uint64_t) ids_b + (uint64_t) st_b;
    } else {
        if (err) *err = "unknown AmpHessKind in file";
        return false;
    }

    const uint64_t cur_rem = (te.byte_size >= bytes_pos) ? (te.byte_size - bytes_pos) : 0u;
    const uint64_t tail_rem = cur_rem - skip_bytes;
    const uint64_t cnt_bytes = (uint64_t) c_b * mult_c;
    const uint64_t blk2 = 2u * (uint64_t) c_b;
    const bool tail_ok = !has_gate_blk
        ? (tail_rem == cnt_bytes)
        : (tail_rem == cnt_bytes + 1u || tail_rem == cnt_bytes + 1u + blk2 ||
           (allow_wsum_blk && tail_rem == cnt_bytes + 1u + 2u * blk2));
    if (!tail_ok) {
        if (err) *err = "counts tail length mismatch vs TOC";
        return false;
    }

    ifs.seekg((std::streamoff) (te.file_off + bytes_pos + skip_bytes), std::ios::beg);
    if (!ifs) {
        if (err) *err = "seek failed skipping Hessian payload for counts";
        return false;
    }
    bytes_pos += skip_bytes;

    out.expert_counts.resize((size_t) out.n_experts);
    if (!read_raw(out.expert_counts.data(), c_b)) {
        if (err) *err = "short read on expert_counts";
        return false;
    }
    if (has_raw_cnts) {
        out.raw_expert_counts.resize((size_t) out.n_experts);
        if (!read_raw(out.raw_expert_counts.data(), c_b)) {
            if (err) *err = "short read on raw_expert_counts";
            return false;
        }
    } else {
        out.raw_expert_counts = out.expert_counts;
        out.raw_counts_substituted = 1;
    }
    if (has_gate_blk) {
        uint8_t fl = 0;
        const uint8_t max_fl = allow_wsum_blk ? 7u : 3u;
        if (!read_pod_c(fl) || fl > max_fl) {
            if (err) *err = "invalid gate-mass flag byte in counts tail";
            return false;
        }
        out.has_gate_mass = (uint8_t) (fl & 1u);
        out.raw_counts_substituted = (uint8_t) ((fl >> 1) & 1u);
        out.has_weight_sums = (uint8_t) ((fl >> 2) & 1u);
        if (out.has_gate_mass) {
            out.gate_sum.resize((size_t) out.n_experts);
            out.gate_sq.resize((size_t) out.n_experts);
            if (!read_raw(out.gate_sum.data(), (size_t) out.n_experts * sizeof(double)) ||
                !read_raw(out.gate_sq.data(), (size_t) out.n_experts * sizeof(double))) {
                if (err) *err = "short read on gate-mass block";
                return false;
            }
        }
        if (out.has_weight_sums) {
            out.expert_w_sum.resize((size_t) out.n_experts);
            out.expert_w2_sum.resize((size_t) out.n_experts);
            if (!read_raw(out.expert_w_sum.data(), (size_t) out.n_experts * sizeof(double)) ||
                !read_raw(out.expert_w2_sum.data(), (size_t) out.n_experts * sizeof(double))) {
                if (err) *err = "short read on weight-sum block";
                return false;
            }
        }
    }
    if (bytes_pos != te.byte_size) {
        if (err) *err = "counts-only read byte length mismatch vs TOC";
        return false;
    }
    return true;
}

bool AmpCalReader::load_hess_subset_ids(uint32_t group_id, std::vector<int32_t> & ids_out, std::string * err) const {
    ids_out.clear();
    auto it = group_to_toc_idx_.find(group_id);
    if (it == group_to_toc_idx_.end()) {
        if (err) *err = "Hessian group_id " + std::to_string(group_id) + " not found in TOC";
        return false;
    }
    const auto & te = meta_.hess_toc[it->second];
    if (te.kind != AMP_HESS_MOE_SUBSET_FULL || version_ < AMPCAL_VERSION) {
        if (err) *err = "group_id " + std::to_string(group_id) + " is not a MOE_SUBSET_FULL group";
        return false;
    }
    if (te.file_off > file_size_ || te.byte_size > file_size_ - te.file_off) {
        if (err) *err = "Hessian group TOC range exceeds file size";
        return false;
    }
    std::ifstream ifs(fs::path(path_), std::ios::binary);
    if (!ifs) {
        if (err) *err = "cannot open '" + path_ + "' to read subset ids";
        return false;
    }
    ifs.seekg((std::streamoff) te.file_off, std::ios::beg);
    if (!ifs) {
        if (err) *err = "seek failed reading subset ids for group " + std::to_string(group_id);
        return false;
    }
    uint64_t bytes_pos = 0;
    auto read_raw = [&](void * dst, size_t nbytes) -> bool {
        if (nbytes == 0) return true;
        if (bytes_pos > te.byte_size || (uint64_t) nbytes > te.byte_size - bytes_pos) return false;
        ifs.read(reinterpret_cast<char *>(dst), (std::streamsize) nbytes);
        if ((size_t) ifs.gcount() != nbytes) return false;
        bytes_pos += (uint64_t) nbytes;
        return true;
    };
    auto read_pod_s = [&](auto & v) -> bool { return read_raw(&v, sizeof(v)); };
    auto read_str_s = [&](std::string & s, uint32_t max_len = 65536u) -> bool {
        uint32_t len = 0;
        if (!read_pod_s(len) || len > max_len) return false;
        s.resize(len);
        return read_raw(s.data(), len);
    };
    uint32_t gid = 0, kind_u32 = 0;
    std::string rep_name;
    int64_t K = 0, n_experts = 0;
    double shared_ntok = 0.0;
    uint32_t n_sel = 0;
    if (!read_pod_s(gid) || !read_str_s(rep_name) || !read_pod_s(K) || !read_pod_s(n_experts) ||
        !read_pod_s(kind_u32) || !read_pod_s(shared_ntok) || !read_pod_s(n_sel) ||
        gid != te.group_id || rep_name != te.rep_name || K != te.K || n_experts != te.n_experts ||
        (AmpHessKind) kind_u32 != te.kind || n_sel == 0u || (int64_t) n_sel > n_experts) {
        if (err) *err = "MOE_SUBSET_FULL header disagrees with TOC for group " + std::to_string(group_id);
        return false;
    }
    ids_out.resize((size_t) n_sel);
    if (!read_raw(ids_out.data(), (size_t) n_sel * sizeof(int32_t))) {
        ids_out.clear();
        if (err) *err = "short read on MOE_SUBSET_FULL subset ids";
        return false;
    }
    for (size_t i = 0; i < ids_out.size(); ++i) {
        if (ids_out[i] < 0 || ids_out[i] >= n_experts || (i > 0 && ids_out[i] <= ids_out[i - 1])) {
            ids_out.clear();
            if (err) *err = "MOE_SUBSET_FULL subset ids not strictly ascending in [0, E)";
            return false;
        }
    }
    return true;
}

bool AmpCalReader::unpack_triu_to_f64(const float * triu, int64_t K, std::vector<double> & H_full_out) {
    if (!triu || K <= 0 || K > AMPCAL_MAX_K) return false;
    size_t kk = 0;
    if (!safe_mul_size((size_t) K, (size_t) K, kk)) return false;
    H_full_out.resize(kk);
    std::atomic<bool> bad{false};
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 16)
#endif
    for (int64_t r = 0; r < K; ++r) {
        if (bad.load(std::memory_order_relaxed)) continue;
        const size_t tri_prefix = (r == 0) ? 0u : ((size_t) r * (size_t) (r - 1)) / 2u;
        const size_t pos = (size_t) r * (size_t) K - tri_prefix;
        const size_t len = (size_t) (K - r);
        double * row_r = H_full_out.data() + (size_t) r * (size_t) K;
        for (size_t d = 0; d < len; ++d) {
            const double v = (double) triu[pos + d];
            if (!std::isfinite(v)) {
                bad.store(true, std::memory_order_relaxed);
                break;
            }
            const int64_t c = r + (int64_t) d;
            row_r[(size_t) c] = v;
            H_full_out[(size_t) c * (size_t) K + (size_t) r] = v;
        }
    }
    if (bad.load(std::memory_order_relaxed)) {
        H_full_out.clear();
        return false;
    }
    return true;
}

namespace {

static double extract_triu_diag_into(const float * triu, int64_t K, std::vector<double> & d_out) {
    d_out.assign((size_t) K, 0.0);
    if (!triu || K <= 0) return 0.0;
    size_t pos = 0;
    double sum = 0.0;
    for (int64_t r = 0; r < K; ++r) {
        const float raw = triu[pos];
        const double v = (double) raw;
        d_out[(size_t) r] = v;
        sum += v;
        pos += (size_t) (K - r);
    }
    return sum / (double) K;
}

static bool validate_diag_slice(const double * d, int64_t n) {
    if (!d || n <= 0) return false;
    double sum = 0.0;
    for (int64_t c = 0; c < n; ++c) {
        const double v = d[(size_t) c];
        if (!std::isfinite(v) || v < 0.0) return false;
        sum += v;
    }
    return std::isfinite(sum) && sum > 0.0;
}

struct CacheHash128 {
    uint64_t h1 = 0x9e3779b97f4a7c15ULL;
    uint64_t h2 = 0xd6e8feb86659fd93ULL;

    void mix_u64(uint64_t v) {
        h1 ^= v;
        h1 *= 0xbf58476d1ce4e5b9ULL;
        h1 ^= h1 >> 30;
        h2 ^= v + 0x9e3779b97f4a7c15ULL + (h2 << 6) + (h2 >> 2);
        h2 *= 0x94d049bb133111ebULL;
        h2 ^= h2 >> 31;
    }

    void mix_bytes(const void * ptr, size_t nbytes) {
        mix_u64((uint64_t) nbytes);
        if (!ptr || nbytes == 0) return;
        const auto * p = reinterpret_cast<const uint8_t *>(ptr);
        size_t off = 0;
        while (off + 8u <= nbytes) {
            uint64_t w = 0;
            std::memcpy(&w, p + off, 8u);
            mix_u64(w);
            off += 8u;
        }
        if (off < nbytes) {
            uint64_t tail = 0;
            std::memcpy(&tail, p + off, nbytes - off);
            mix_u64(tail);
        }
    }

    bool operator==(const CacheHash128 & o) const { return h1 == o.h1 && h2 == o.h2; }
};

static CacheHash128 hash_triu_diag(const float * triu, int64_t K) {
    CacheHash128 h;
    h.mix_u64((uint64_t) K);
    if (!triu || K <= 0) return h;
    size_t pos = 0;
    for (int64_t r = 0; r < K; ++r) {
        uint32_t bits = 0;
        std::memcpy(&bits, triu + pos, sizeof(bits));
        h.mix_u64((uint64_t) bits);
        pos += (size_t) (K - r);
    }
    return h;
}

struct PooledDiagCacheKey {
    uint32_t     group_id    = 0;
    AmpHessKind  kind        = AMP_HESS_NONE;
    int64_t      K           = 0;
    int64_t      n_experts   = 0;
    const void * shared_ptr  = nullptr;
    size_t       shared_sz   = 0;
    CacheHash128 shared_diag_hash;
    bool         used_shared = false;
    const void * counts_ptr  = nullptr;
    size_t       counts_sz   = 0;
    CacheHash128 counts_hash;
    const void * data_ptr    = nullptr;
    size_t       data_sz     = 0;
    CacheHash128 data_hash;
};

struct PooledDiagCacheEntry {
    PooledDiagCacheKey                   key;
    std::shared_ptr<const std::vector<double>> pooled;
    double                               scalar_mean = 0.0;
};

struct PooledDiagCacheState {
    std::mutex mu;
    PooledDiagCacheEntry slots[2];
    uint8_t next_slot = 0;
};

static PooledDiagCacheState & pooled_diag_cache() {
    static PooledDiagCacheState st;
    return st;
}

struct UnpackedTriuCacheEntry {
    int64_t                              K         = 0;
    const void *                         triu_ptr  = nullptr;
    size_t                               triu_sz   = 0;
    CacheHash128                         triu_hash;
    std::shared_ptr<const std::vector<double>> full;
};

struct UnpackedTriuCacheState {
    std::mutex mu;
    UnpackedTriuCacheEntry entry;
};

static UnpackedTriuCacheState & unpacked_triu_cache() {
    static UnpackedTriuCacheState st;
    return st;
}

// Cap cached unpacked H_pool at 128 MiB host RAM (K <= 4096 in FP64).
static constexpr size_t AMPCAL_MAX_CACHED_FULL_BYTES = 128u * 1024u * 1024u;

static std::shared_ptr<const std::vector<double>> get_cached_unpacked_triu(
        const std::vector<float> & triu,
        int64_t K) {
    size_t n_tri = 0;
    if (K <= 0 || K > AMPCAL_MAX_K || !compute_triu_len_checked(K, n_tri) || triu.size() < n_tri) {
        return nullptr;
    }
    size_t kk = 0;
    if (!safe_mul_size((size_t) K, (size_t) K, kk)) return nullptr;
    size_t full_bytes = 0;
    const bool cacheable = safe_mul_size(kk, sizeof(double), full_bytes) && full_bytes <= AMPCAL_MAX_CACHED_FULL_BYTES;
    if (!cacheable) {
        auto out = std::make_shared<std::vector<double>>();
        if (!AmpCalReader::unpack_triu_to_f64(triu.data(), K, *out)) return nullptr;
        return out;
    }

    CacheHash128 h;
    h.mix_u64((uint64_t) K);
    h.mix_bytes(triu.data(), n_tri * sizeof(float));

    auto & st = unpacked_triu_cache();
    {
        std::lock_guard<std::mutex> lk(st.mu);
        if (st.entry.full &&
            st.entry.K == K &&
            st.entry.triu_ptr == triu.data() &&
            st.entry.triu_sz == triu.size() &&
            st.entry.triu_hash == h) {
            return st.entry.full;
        }
    }

    auto out = std::make_shared<std::vector<double>>();
    if (!AmpCalReader::unpack_triu_to_f64(triu.data(), K, *out)) return nullptr;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.entry.K         = K;
        st.entry.triu_ptr  = triu.data();
        st.entry.triu_sz   = triu.size();
        st.entry.triu_hash = h;
        st.entry.full      = out;
    }
    return out;
}

static bool compute_moe_pooled_diag(
        const AmpHessGroupData & g,
        int64_t K,
        std::vector<double> & pooled_out,
        double & scalar_mean_out) {
    pooled_out.clear();
    scalar_mean_out = 0.0;
    if (K <= 0 || K > AMPCAL_MAX_K || g.n_experts <= 0) return false;

    size_t n_tri = 0;
    const bool have_tri_len = compute_triu_len_checked(K, n_tri);
    const bool shared_present = !g.shared_triu_f32.empty() && have_tri_len && g.shared_triu_f32.size() >= n_tri;
    const CacheHash128 shared_dh = shared_present ? hash_triu_diag(g.shared_triu_f32.data(), K) : CacheHash128{};

    auto & cache = pooled_diag_cache();
    if (shared_present) {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const auto & slot : cache.slots) {
            if (slot.pooled && slot.key.used_shared &&
                slot.key.group_id == g.group_id &&
                slot.key.kind == g.kind &&
                slot.key.K == K &&
                slot.key.n_experts == g.n_experts &&
                slot.key.shared_ptr == g.shared_triu_f32.data() &&
                slot.key.shared_sz == g.shared_triu_f32.size() &&
                slot.key.shared_diag_hash == shared_dh) {
                pooled_out = *slot.pooled;
                scalar_mean_out = slot.scalar_mean;
                return true;
            }
        }
    }

    if (shared_present) {
        std::vector<double> tmp;
        const double ms = extract_triu_diag_into(g.shared_triu_f32.data(), K, tmp);
        if (ms > 0.0 && std::isfinite(ms) && validate_diag_slice(tmp.data(), K)) {
            auto sp = std::make_shared<std::vector<double>>(tmp);
            {
                std::lock_guard<std::mutex> lk(cache.mu);
                PooledDiagCacheEntry & slot = cache.slots[cache.next_slot & 1u];
                cache.next_slot ^= 1u;
                slot.key = {};
                slot.key.group_id         = g.group_id;
                slot.key.kind             = g.kind;
                slot.key.K                = K;
                slot.key.n_experts        = g.n_experts;
                slot.key.shared_ptr       = g.shared_triu_f32.data();
                slot.key.shared_sz        = g.shared_triu_f32.size();
                slot.key.shared_diag_hash = shared_dh;
                slot.key.used_shared      = true;
                slot.pooled               = sp;
                slot.scalar_mean          = ms;
            }
            pooled_out = std::move(tmp);
            scalar_mean_out = ms;
            return true;
        }
    }

    // Fallback: content-addressed cache over the exact expert counts + active slice diagonals read below.
    CacheHash128 counts_h;
    counts_h.mix_bytes(g.expert_counts.data(), g.expert_counts.size() * sizeof(uint64_t));
    const bool is_diag_src = (g.kind == AMP_HESS_DIAG_ONLY || g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG);
    const bool is_tri_src  = (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL && have_tri_len);
    const void * data_ptr = is_diag_src ? static_cast<const void *>(g.diag_f64.data())
                          : is_tri_src  ? static_cast<const void *>(g.expert_triu_f32.data())
                          : nullptr;
    const size_t data_sz  = is_diag_src ? g.diag_f64.size()
                          : is_tri_src  ? g.expert_triu_f32.size()
                          : 0u;
    CacheHash128 data_h;
    if (is_diag_src) {
        for (int64_t e = 0; e < g.n_experts; ++e) {
            const uint64_t cnt = ((size_t) e < g.expert_counts.size()) ? g.expert_counts[(size_t) e] : 1u;
            if (!g.expert_counts.empty() && cnt == 0u) continue;
            if ((size_t) (e + 1) * (size_t) K <= g.diag_f64.size()) {
                data_h.mix_u64((uint64_t) e);
                data_h.mix_bytes(g.diag_f64.data() + (size_t) e * (size_t) K, (size_t) K * sizeof(double));
            }
        }
    } else if (is_tri_src) {
        for (int64_t e = 0; e < g.n_experts; ++e) {
            const uint64_t cnt = ((size_t) e < g.expert_counts.size()) ? g.expert_counts[(size_t) e] : 1u;
            if (!g.expert_counts.empty() && cnt == 0u) continue;
            if ((size_t) (e + 1) * n_tri <= g.expert_triu_f32.size()) {
                data_h.mix_u64((uint64_t) e);
                const CacheHash128 edh = hash_triu_diag(g.expert_triu_f32.data() + (size_t) e * n_tri, K);
                data_h.mix_u64(edh.h1);
                data_h.mix_u64(edh.h2);
            }
        }
    }

    if (data_ptr) {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const auto & slot : cache.slots) {
            if (slot.pooled && !slot.key.used_shared &&
                slot.key.group_id == g.group_id &&
                slot.key.kind == g.kind &&
                slot.key.K == K &&
                slot.key.n_experts == g.n_experts &&
                slot.key.shared_ptr == g.shared_triu_f32.data() &&
                slot.key.shared_sz == g.shared_triu_f32.size() &&
                slot.key.shared_diag_hash == shared_dh &&
                slot.key.counts_ptr == g.expert_counts.data() &&
                slot.key.counts_sz == g.expert_counts.size() &&
                slot.key.counts_hash == counts_h &&
                slot.key.data_ptr == data_ptr &&
                slot.key.data_sz == data_sz &&
                slot.key.data_hash == data_h) {
                pooled_out = *slot.pooled;
                scalar_mean_out = slot.scalar_mean;
                return true;
            }
        }
    }

    pooled_out.assign((size_t) K, 0.0);
    double w_sum = 0.0;
    std::vector<double> tmp_d;
    for (int64_t e = 0; e < g.n_experts; ++e) {
        const uint64_t cnt = ((size_t) e < g.expert_counts.size()) ? g.expert_counts[(size_t) e] : 1u;
        if (!g.expert_counts.empty() && cnt == 0u) continue;
        const double w = (double) std::max<uint64_t>(1u, cnt);
        if (is_diag_src && (size_t) (e + 1) * (size_t) K <= g.diag_f64.size()) {
            const double * de = g.diag_f64.data() + (size_t) e * (size_t) K;
            if (validate_diag_slice(de, K)) {
                w_sum += w;
                for (int64_t c = 0; c < K; ++c) pooled_out[(size_t) c] += w * de[(size_t) c];
            }
        } else if (is_tri_src && (size_t) (e + 1) * n_tri <= g.expert_triu_f32.size()) {
            const double ms = extract_triu_diag_into(g.expert_triu_f32.data() + (size_t) e * n_tri, K, tmp_d);
            if (ms > 0.0 && std::isfinite(ms) && validate_diag_slice(tmp_d.data(), K)) {
                w_sum += w;
                for (int64_t c = 0; c < K; ++c) pooled_out[(size_t) c] += w * tmp_d[(size_t) c];
            }
        }
    }
    if (w_sum > 0.0) {
        const double inv_w = 1.0 / w_sum;
        double sum = 0.0;
        for (int64_t c = 0; c < K; ++c) {
            pooled_out[(size_t) c] *= inv_w;
            sum += pooled_out[(size_t) c];
        }
        scalar_mean_out = sum / (double) K;
        if (validate_diag_slice(pooled_out.data(), K)) {
            if (data_ptr) {
                auto sp = std::make_shared<std::vector<double>>(pooled_out);
                std::lock_guard<std::mutex> lk(cache.mu);
                PooledDiagCacheEntry & slot = cache.slots[cache.next_slot & 1u];
                cache.next_slot ^= 1u;
                slot.key = {};
                slot.key.group_id         = g.group_id;
                slot.key.kind             = g.kind;
                slot.key.K                = K;
                slot.key.n_experts        = g.n_experts;
                slot.key.shared_ptr       = g.shared_triu_f32.data();
                slot.key.shared_sz        = g.shared_triu_f32.size();
                slot.key.shared_diag_hash = shared_dh;
                slot.key.used_shared      = false;
                slot.key.counts_ptr       = g.expert_counts.data();
                slot.key.counts_sz        = g.expert_counts.size();
                slot.key.counts_hash      = counts_h;
                slot.key.data_ptr         = data_ptr;
                slot.key.data_sz          = data_sz;
                slot.key.data_hash        = data_h;
                slot.pooled               = sp;
                slot.scalar_mean          = scalar_mean_out;
            }
            return true;
        }
    }
    pooled_out.clear();
    scalar_mean_out = 0.0;
    return false;
}

} // namespace

bool AmpCalReader::reconstruct_slice_diag(
        const AmpHessGroupData & g,
        int64_t expert_idx,
        std::vector<double> & h_diag_out) {
    h_diag_out.clear();
    const int64_t K = g.K;
    if (K <= 0 || K > AMPCAL_MAX_K || g.n_experts <= 0 || g.n_experts > AMPCAL_MAX_EXPS) return false;
    const bool is_unaligned = (g.n_experts > 1) && amp_is_unaligned_moe_name(g.rep_name);

    if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {   // only the subset's own measured diagonals exist here; no pooling, no prior
        const int64_t slot = subset_slot(g, expert_idx);
        size_t n_tri = 0;
        if (slot < 0 || !compute_triu_len_checked(K, n_tri) || (size_t) slot >= g.expert_triu_f32.size() / n_tri ||
            (size_t) expert_idx >= g.expert_counts.size() || g.expert_counts[(size_t) expert_idx] == 0u) return false;
        extract_triu_diag_into(g.expert_triu_f32.data() + (size_t) slot * n_tri, K, h_diag_out);
        if (!validate_diag_slice(h_diag_out.data(), K)) { h_diag_out.clear(); return false; }
        return true;
    }

    if (g.kind == AMP_HESS_FULL_TRIU) {
        if ((int64_t) g.diag_f64.size() == K) {
            if (!validate_diag_slice(g.diag_f64.data(), K)) return false;
            h_diag_out = g.diag_f64;
            return true;
        }
        size_t n_tri = 0;
        if (compute_triu_len_checked(K, n_tri) && g.shared_triu_f32.size() >= n_tri) {
            extract_triu_diag_into(g.shared_triu_f32.data(), K, h_diag_out);
            if (!validate_diag_slice(h_diag_out.data(), K)) {
                h_diag_out.clear();
                return false;
            }
            return true;
        }
        return false;
    }

    // Strict expert-index bounds enforcement (never silently wrap OOB experts to expert 0 or pooled!).
    if (g.n_experts > 1) {
        if (g.kind == AMP_HESS_DIAG_ONLY) {
            if (expert_idx < 0 || expert_idx >= g.n_experts) return false;
        } else {
            if (expert_idx >= g.n_experts) return false;
        }
    } else {
        if (expert_idx != -1 && expert_idx != 0) return false;
        expert_idx = 0;
    }

    std::vector<double> pooled_diag;
    double d_pool_scalar = 0.0;
    const bool have_pool = compute_moe_pooled_diag(g, K, pooled_diag, d_pool_scalar);

    const bool valid_exp_idx = (expert_idx >= 0 && expert_idx < g.n_experts);
    const uint64_t cnt_u64 = (valid_exp_idx && (size_t) expert_idx < g.expert_counts.size())
        ? g.expert_counts[(size_t) expert_idx]
        : (valid_exp_idx && g.expert_counts.empty() ? 1u : 0u);
    const double cnt = (double) cnt_u64;

    if (g.kind == AMP_HESS_DIAG_ONLY) {
        if ((size_t) (expert_idx + 1) * (size_t) K > g.diag_f64.size()) return false;
        const double * de = g.diag_f64.data() + (size_t) expert_idx * (size_t) K;
        // Reject corrupted (NaN/Inf/negative) target slice rather than silently masking corruption.
        for (int64_t c = 0; c < K; ++c) {
            if (!std::isfinite(de[(size_t) c]) || de[(size_t) c] < 0.0) return false;
        }
        const bool slice_ok = (cnt_u64 > 0u) && validate_diag_slice(de, K);
        if (!slice_ok) {
            if (!have_pool) return false;
            h_diag_out = is_unaligned ? std::vector<double>((size_t) K, std::max(d_pool_scalar, 1e-12)) : pooled_diag;
            return true;
        }
        if (g.n_experts == 1) {
            h_diag_out.assign(de, de + K);
            return true;
        }
        double esum = 0.0;
        for (int64_t c = 0; c < K; ++c) esum += de[(size_t) c];
        const double d_e_mean = esum / (double) K;
        const double lam = 64.0 / (cnt + 64.0);
        const double d_iso = (have_pool && d_pool_scalar > 0.0)
            ? ((cnt * d_e_mean + 64.0 * d_pool_scalar) / (cnt + 64.0))
            : d_e_mean;
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) {
            const double prior_c = (is_unaligned || !have_pool) ? d_iso : pooled_diag[(size_t) c];
            h_diag_out[(size_t) c] = (1.0 - lam) * de[(size_t) c] + lam * prior_c;
        }
        return validate_diag_slice(h_diag_out.data(), K);
    }

    if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        if (!valid_exp_idx || cnt_u64 == 0u || (size_t) (expert_idx + 1) * (size_t) K > g.diag_f64.size()) {
            if (!have_pool) return false;
            h_diag_out = is_unaligned ? std::vector<double>((size_t) K, std::max(d_pool_scalar, 1e-12)) : pooled_diag;
            return true;
        }
        const double * de = g.diag_f64.data() + (size_t) expert_idx * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            if (!std::isfinite(de[(size_t) c]) || de[(size_t) c] < 0.0) return false;
        }
        if (!validate_diag_slice(de, K)) {
            if (!have_pool) return false;
            h_diag_out = is_unaligned ? std::vector<double>((size_t) K, std::max(d_pool_scalar, 1e-12)) : pooled_diag;
            return true;
        }
        double esum = 0.0;
        for (int64_t c = 0; c < K; ++c) esum += de[(size_t) c];
        const double d_e_mean = esum / (double) K;
        const double lam = 64.0 / (cnt + 64.0);
        const double d_iso = (have_pool && d_pool_scalar > 0.0)
            ? ((cnt * d_e_mean + 64.0 * d_pool_scalar) / (cnt + 64.0))
            : d_e_mean;
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) {
            const double prior_c = (is_unaligned || !have_pool) ? d_iso : pooled_diag[(size_t) c];
            h_diag_out[(size_t) c] = (1.0 - lam) * de[(size_t) c] + lam * prior_c;
        }
        return validate_diag_slice(h_diag_out.data(), K);
    }

    if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        size_t n_tri = 0;
        if (!compute_triu_len_checked(K, n_tri)) return false;
        if (!valid_exp_idx || cnt_u64 == 0u) {
            if (!have_pool) return false;
            h_diag_out = is_unaligned ? std::vector<double>((size_t) K, std::max(d_pool_scalar, 1e-12)) : pooled_diag;
            return true;
        }
        if ((size_t) (expert_idx + 1) * n_tri > g.expert_triu_f32.size()) return false;
        std::vector<double> d_e;
        const double d_e_mean = extract_triu_diag_into(g.expert_triu_f32.data() + (size_t) expert_idx * n_tri, K, d_e);
        if (!validate_diag_slice(d_e.data(), K)) {
            if (!have_pool) return false;
            h_diag_out = is_unaligned ? std::vector<double>((size_t) K, std::max(d_pool_scalar, 1e-12)) : pooled_diag;
            return true;
        }
        const double lam = (double) K / (cnt + (double) K);
        const double d_iso = (have_pool && d_pool_scalar > 0.0)
            ? ((cnt * d_e_mean + 64.0 * d_pool_scalar) / (cnt + 64.0))
            : d_e_mean;
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) {
            const double prior_c = (is_unaligned || !have_pool) ? d_iso : pooled_diag[(size_t) c];
            h_diag_out[(size_t) c] = (1.0 - lam) * d_e[(size_t) c] + lam * prior_c;
        }
        return validate_diag_slice(h_diag_out.data(), K);
    }

    return false;
}

bool amp_validate_expert_map(const std::vector<int64_t> & ids, int64_t e_local, int64_t n_group, std::string * err) {
    if ((int64_t) ids.size() != e_local) {
        if (err) *err = "--expert-id-map has " + std::to_string(ids.size()) + " ids for a tensor with " + std::to_string(e_local) + " experts";
        return false;
    }
    std::vector<uint8_t> seen((size_t) std::max<int64_t>(0, n_group), 0u);
    for (int64_t id : ids) {
        if (id < 0 || id >= n_group || seen[(size_t) id]) {
            if (err) *err = "--expert-id-map id " + std::to_string(id) + " is out of range [0, " + std::to_string(n_group) + ") or repeated";
            return false;
        }
        seen[(size_t) id] = 1u;
    }
    return true;
}

std::string amp_expert_map_canon(const std::map<int, std::vector<int64_t>> & maps) {
    std::string o;
    for (const auto & kv : maps) {
        o += std::to_string(kv.first) + ":";
        for (int64_t v : kv.second) o += std::to_string(v) + ",";
        o += ";";
    }
    return o;
}

bool amp_gather_expert_scores(const std::vector<uint64_t> & counts, const std::vector<int64_t> * map, int64_t e_local, std::vector<double> & out, std::string * err) {
    out.assign((size_t) std::max<int64_t>(0, e_local), 0.0);
    if (!map) {
        if ((int64_t) counts.size() != e_local) { if (err) *err = "calibration has " + std::to_string(counts.size()) + " experts, the tensor " + std::to_string(e_local) + " (needs --expert-id-map)"; return false; }
        for (int64_t e = 0; e < e_local; ++e) out[(size_t) e] = (double) counts[(size_t) e];
        return true;
    }
    if (!amp_validate_expert_map(*map, e_local, (int64_t) counts.size(), err)) return false;
    for (int64_t e = 0; e < e_local; ++e) out[(size_t) e] = (double) counts[(size_t) (*map)[(size_t) e]];
    return true;
}

AmpSliceProv AmpCalReader::slice_provenance(const AmpHessGroupData & g, int64_t expert_idx) {
    if (g.kind == AMP_HESS_FULL_TRIU || g.n_experts <= 1) return AMP_PROV_MEASURED;
    const bool valid = (expert_idx >= 0 && expert_idx < g.n_experts);
    const uint64_t cnt = (valid && (size_t) expert_idx < g.expert_counts.size()) ? g.expert_counts[(size_t) expert_idx]
                       : ((valid && g.expert_counts.empty()) ? 1u : 0u);
    if (cnt == 0u) return amp_is_unaligned_moe_name(g.rep_name) ? AMP_PROV_ISOTROPIC : AMP_PROV_POOLED;
    const double k = (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL || g.kind == AMP_HESS_MOE_SUBSET_FULL) ? (double) g.K : 64.0;
    const double lam = k / ((double) cnt + k);
    return lam >= 0.5 ? AMP_PROV_SHRUNK : AMP_PROV_MEASURED;
}

bool AmpCalReader::reconstruct_slice_hess(
        const AmpHessGroupData & g,
        int64_t expert_idx,
        std::vector<double> & H_full_out,
        std::vector<double> & h_diag_out) {
    H_full_out.clear();
    h_diag_out.clear();
    const int64_t K = g.K;
    if (K <= 0 || K > AMPCAL_MAX_K || g.n_experts <= 0 || g.n_experts > AMPCAL_MAX_EXPS) return false;
    const bool is_unaligned = (g.n_experts > 1) && amp_is_unaligned_moe_name(g.rep_name);

    if (g.kind == AMP_HESS_MOE_SUBSET_FULL) {
        return reconstruct_subset_full(g, expert_idx, 1.0, H_full_out, h_diag_out);
    }

    if (g.kind == AMP_HESS_FULL_TRIU) {
        const auto H_shared_ptr = get_cached_unpacked_triu(g.shared_triu_f32, K);
        if (!H_shared_ptr) return false;
        H_full_out = *H_shared_ptr;
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) h_diag_out[(size_t) c] = H_full_out[(size_t) c * (size_t) K + (size_t) c];
        if (!validate_diag_slice(h_diag_out.data(), K)) {
            H_full_out.clear();
            h_diag_out.clear();
            return false;
        }
        return true;
    }

    if (g.kind == AMP_HESS_DIAG_ONLY) {
        return reconstruct_slice_diag(g, expert_idx, h_diag_out);
    }

    if (g.n_experts > 1 && expert_idx >= g.n_experts) return false;

    if (g.kind == AMP_HESS_MOE_SHARED_PLUS_DIAG) {
        if (is_unaligned) {
            // Unaligned expert intermediate spaces (ffn_down_exps) MUST NEVER inherit cross-expert off-diagonals
            // from shared H_pool! Return diagonal-only empirical-Bayes shrinkage with H_full_out kept empty.
            return reconstruct_slice_diag(g, expert_idx, h_diag_out);
        }
        const auto H_shared_ptr = get_cached_unpacked_triu(g.shared_triu_f32, K);
        if (!H_shared_ptr) return false;
        H_full_out = *H_shared_ptr;
        {
            std::vector<double> sh_d((size_t) K);
            for (int64_t c = 0; c < K; ++c) sh_d[(size_t) c] = H_full_out[(size_t) c * (size_t) K + (size_t) c];
            if (!validate_diag_slice(sh_d.data(), K)) {
                H_full_out.clear();
                return false;
            }
        }
        if (!reconstruct_slice_diag(g, expert_idx, h_diag_out)) {
            H_full_out.clear();
            return false;
        }
        if (expert_idx >= 0 && expert_idx < g.n_experts &&
            (g.expert_counts.empty() || ((size_t) expert_idx < g.expert_counts.size() && g.expert_counts[(size_t) expert_idx] > 0u))) {
            double mean_sh = 0.0;
            for (int64_t c = 0; c < K; ++c) mean_sh += std::max(0.0, H_full_out[(size_t) c * (size_t) K + (size_t) c]);
            mean_sh /= (double) K;
            const double eps = std::max(1e-12, 1e-6 * mean_sh);

            std::vector<double> scale((size_t) K, 1.0);
            for (int64_t c = 0; c < K; ++c) {
                const double ds = std::max(0.0, H_full_out[(size_t) c * (size_t) K + (size_t) c]);
                scale[(size_t) c] = std::clamp(std::sqrt((h_diag_out[(size_t) c] + eps) / (ds + eps)), 0.25, 4.0);
            }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
            for (int64_t r = 0; r < K; ++r) {
                const double sr = scale[(size_t) r];
                double * row = H_full_out.data() + (size_t) r * (size_t) K;
                for (int64_t c = 0; c < K; ++c) {
                    row[(size_t) c] *= sr * scale[(size_t) c];
                }
            }
            for (int64_t c = 0; c < K; ++c) {
                h_diag_out[(size_t) c] = H_full_out[(size_t) c * (size_t) K + (size_t) c];
            }
            if (!validate_diag_slice(h_diag_out.data(), K)) {
                H_full_out.clear();
                h_diag_out.clear();
                return false;
            }
        }
        return true;
    }

    if (g.kind == AMP_HESS_MOE_PER_EXPERT_FULL) {
        size_t n_tri = 0;
        if (!compute_triu_len_checked(K, n_tri)) return false;
        const bool valid_exp = (expert_idx >= 0 && expert_idx < g.n_experts &&
            (size_t) expert_idx < g.expert_counts.size() && g.expert_counts[(size_t) expert_idx] > 0u);

        if (is_unaligned) {
            std::vector<double> pooled_diag;
            double d_pool_scalar = 0.0;
            const bool have_pool = compute_moe_pooled_diag(g, K, pooled_diag, d_pool_scalar);
            if (!valid_exp) {
                if (!have_pool) return false;
                const double d_prior_s = std::max(d_pool_scalar, 1e-12);
                H_full_out.assign((size_t) K * (size_t) K, 0.0);
                h_diag_out.assign((size_t) K, d_prior_s);
                for (int64_t c = 0; c < K; ++c) {
                    H_full_out[(size_t) c * (size_t) K + (size_t) c] = d_prior_s;
                }
                return true;
            }
            if ((size_t) (expert_idx + 1) * n_tri > g.expert_triu_f32.size()) return false;
            if (!unpack_triu_to_f64(g.expert_triu_f32.data() + (size_t) expert_idx * n_tri, K, H_full_out)) {
                return false;
            }
            double d_e_sum = 0.0;
            for (int64_t c = 0; c < K; ++c) {
                const double dv = H_full_out[(size_t) c * (size_t) K + (size_t) c];
                if (!std::isfinite(dv) || dv < 0.0) {
                    H_full_out.clear();
                    return false;
                }
                d_e_sum += dv;
            }
            const double d_e_mean = d_e_sum / (double) K;
            const double cnt = (double) g.expert_counts[(size_t) expert_idx];
            const double lam = (double) K / (cnt + (double) K);
            const double w_e = 1.0 - lam;
            const double d_iso = (have_pool && d_pool_scalar > 0.0)
                ? ((cnt * d_e_mean + 64.0 * d_pool_scalar) / (cnt + 64.0))
                : d_e_mean;
            for (size_t i = 0; i < H_full_out.size(); ++i) {
                H_full_out[i] *= w_e;
            }
            h_diag_out.resize((size_t) K);
            for (int64_t c = 0; c < K; ++c) {
                double & diag_v = H_full_out[(size_t) c * (size_t) K + (size_t) c];
                diag_v = diag_v + lam * d_iso;
                h_diag_out[(size_t) c] = diag_v;
            }
            if (!validate_diag_slice(h_diag_out.data(), K)) {
                H_full_out.clear();
                h_diag_out.clear();
                return false;
            }
            return true;
        }

        const auto H_pool_ptr = get_cached_unpacked_triu(g.shared_triu_f32, K);
        if (!H_pool_ptr) return false;
        if (!valid_exp) {
            H_full_out = *H_pool_ptr;
        } else {
            if ((size_t) (expert_idx + 1) * n_tri > g.expert_triu_f32.size()) return false;
            std::vector<double> H_e;
            if (!unpack_triu_to_f64(g.expert_triu_f32.data() + (size_t) expert_idx * n_tri, K, H_e)) {
                return false;
            }
            const double cnt = (double) g.expert_counts[(size_t) expert_idx];
            const double lam = (double) K / (cnt + (double) K);
            const double w_e = 1.0 - lam;
            const std::vector<double> & H_pool = *H_pool_ptr;
            H_full_out.resize(H_pool.size());
            for (size_t i = 0; i < H_full_out.size(); ++i) {
                H_full_out[i] = w_e * H_e[i] + lam * H_pool[i];
            }
        }
        h_diag_out.resize((size_t) K);
        for (int64_t c = 0; c < K; ++c) h_diag_out[(size_t) c] = H_full_out[(size_t) c * (size_t) K + (size_t) c];
        if (!validate_diag_slice(h_diag_out.data(), K)) {
            H_full_out.clear();
            h_diag_out.clear();
            return false;
        }
        return true;
    }

    return false;
}

double amp_initial_damp(const std::vector<double> & h_diag) {
    std::vector<double> pos;
    pos.reserve(h_diag.size());
    for (double v : h_diag) if (std::isfinite(v) && v > 0.0) pos.push_back(v);
    if (pos.empty()) return 0.05;
    std::nth_element(pos.begin(), pos.begin() + pos.size() / 2, pos.end());
    const double med = pos[pos.size() / 2];
    const double mx  = *std::max_element(pos.begin(), pos.end());
    return mx / med <= 500.0 ? 0.025 : 0.05;
}

int64_t AmpCalReader::subset_slot(const AmpHessGroupData & g, int64_t expert_idx) {
    if (g.kind != AMP_HESS_MOE_SUBSET_FULL || expert_idx < 0 || expert_idx > (int64_t) INT32_MAX) return -1;
    const auto it = std::lower_bound(g.subset_ids.begin(), g.subset_ids.end(), (int32_t) expert_idx);
    if (it == g.subset_ids.end() || *it != (int32_t) expert_idx) return -1;
    return (int64_t) (it - g.subset_ids.begin());
}

bool AmpCalReader::reconstruct_subset_full(
        const AmpHessGroupData & g,
        int64_t expert_idx,
        double shrink_alpha,
        std::vector<double> & H_full_out,
        std::vector<double> & h_diag_out,
        double ridge_rel) {
    H_full_out.clear();
    h_diag_out.clear();
    const int64_t K = g.K;
    if (K <= 0 || K > AMPCAL_MAX_K || !(shrink_alpha >= 0.0) || !std::isfinite(shrink_alpha) ||
        !(ridge_rel >= 0.0) || !std::isfinite(ridge_rel)) return false;
    const int64_t slot = subset_slot(g, expert_idx);
    if (slot < 0 || (size_t) expert_idx >= g.expert_counts.size()) return false;
    size_t n_tri = 0;
    if (!compute_triu_len_checked(K, n_tri) || (size_t) slot >= g.expert_triu_f32.size() / n_tri) return false;
    const uint64_t cnt_u = g.expert_counts[(size_t) expert_idx];
    if (cnt_u == 0u) return false;
    if (!unpack_triu_to_f64(g.expert_triu_f32.data() + (size_t) slot * n_tri, K, H_full_out)) return false;
    h_diag_out.resize((size_t) K);
    double diag_sum = 0.0;
    for (int64_t c = 0; c < K; ++c) {
        const double dv = H_full_out[(size_t) c * (size_t) K + (size_t) c];
        h_diag_out[(size_t) c] = dv;
        diag_sum += dv;
    }
    if (!validate_diag_slice(h_diag_out.data(), K)) {
        H_full_out.clear();
        h_diag_out.clear();
        return false;
    }
    const double n = (double) cnt_u;
    const double w = (shrink_alpha > 0.0) ? n / (n + shrink_alpha * (double) K) : 1.0;
    const double ridge_add = (ridge_rel > 0.0) ? (ridge_rel * (diag_sum / (double) K)) : 0.0;
    for (int64_t r = 0; r < K; ++r) {
        double * row = H_full_out.data() + (size_t) r * (size_t) K;
        for (int64_t c = 0; c < K; ++c) {
            if (c != r) row[c] *= w;
            else if (ridge_add > 0.0) {
                row[c] += ridge_add;
                h_diag_out[(size_t) r] = row[c];
            }
            if (!std::isfinite(row[c])) {
                H_full_out.clear();
                h_diag_out.clear();
                return false;
            }
        }
    }
    return true;
}

double amp_matrix_participation_ratio(const double * H, int64_t D) {
    if (!H || D <= 0) return 0.0;
    double tr = 0.0;
    double frob2 = 0.0;
    for (int64_t r = 0; r < D; ++r) {
        const double * row = H + (size_t) r * (size_t) D;
        const double diag = row[r];
        if (!std::isfinite(diag)) return 0.0;
        tr += std::max(0.0, diag);
        for (int64_t c = 0; c < D; ++c) {
            const double v = row[c];
            if (!std::isfinite(v)) return 0.0;
            frob2 += v * v;
        }
    }
    if (!(tr > 0.0) || !(frob2 > 0.0) || !std::isfinite(tr) || !std::isfinite(frob2)) return 0.0;
    return std::clamp((tr * tr) / frob2, 1.0, (double) D);
}

AmpExpertHessEligibility amp_check_expert_full_h_eligibility(
        uint64_t n_eff,
        int64_t K,
        double pr_ratio,
        uint32_t n_docs,
        double max_doc_share,
        bool is_aligned) {
    AmpExpertHessEligibility res;
    if (K <= 0 || n_eff == 0u) {
        res.action = AMP_EXPERT_HESS_PRIOR;
        res.allow_individual_full = false;
        res.offdiag_shrink_w = 0.0;
        res.reason = is_aligned ? "zero observations: use layer-pooled prior"
                                : "zero observations: use isotropic diagonal prior";
        return res;
    }
    const double n_d = (double) n_eff;
    const double k_d = (double) K;
    res.offdiag_shrink_w = n_d / (n_d + k_d);
    if (n_eff < (uint64_t) K) {
        res.action = AMP_EXPERT_HESS_RANK_DEFICIENT;
        res.allow_individual_full = false;
        res.reason = "n_eff < K (rank-deficient): reject individual full H";
        return res;
    }
    if (n_eff < 4u * (uint64_t) K) {
        res.action = AMP_EXPERT_HESS_SHRUNK_OR_POOL;
        res.allow_individual_full = false;
        res.reason = is_aligned ? "K <= n_eff < 4K: use layer-pooled shared H with expert diagonal rescaling"
                                : "K <= n_eff < 4K: use shrunk diagonal H";
        return res;
    }
    if (pr_ratio >= 0.0 && std::isfinite(pr_ratio) && pr_ratio < 0.10) {
        res.action = AMP_EXPERT_HESS_LOW_PR;
        res.allow_individual_full = false;
        res.reason = "PR(H)/K < 0.10 (spectrally concentrated): retain cheaper estimator unless validated";
        return res;
    }
    if (n_docs > 0u && (n_docs < 32u || (std::isfinite(max_doc_share) && max_doc_share > 0.10))) {
        res.action = AMP_EXPERT_HESS_LOW_DOC_DIV;
        res.allow_individual_full = false;
        res.reason = "low document diversity (< 32 docs or single doc > 10% weight): reject automatic full-H promotion";
        return res;
    }
    res.action = AMP_EXPERT_HESS_ELIGIBLE_FULL;
    res.allow_individual_full = true;
    res.reason = "eligible for individual full H (n_eff >= 4K, spectral & document checks passed)";
    return res;
}

double amp_moe_expert_init_damp(double base_init_d, uint64_t expert_count, int64_t K, bool enable_rare_damp) {
    if (!enable_rare_damp || !std::isfinite(base_init_d) || K <= 0 || expert_count >= (uint64_t) K) {
        return base_init_d;
    }
    const double frac = std::clamp((double) ((uint64_t) K - expert_count) / (double) K, 0.0, 1.0);
    const double target_max = std::max(base_init_d, 0.10);
    return base_init_d + (target_max - base_init_d) * frac;
}

bool amp_check_degraded_cal(
        const AmpCalMetadata & meta,
        const std::string & path,
        const char * role,
        bool allow_degraded,
        std::string * err) {
    if (!meta.degraded) return true;
    const char * what = (role && role[0]) ? role : "calibration";
    if (!allow_degraded) {
        if (err) {
            *err = std::string(what) + " '" + path +
                   "' carries the DEGRADED flag (its run failed an end-of-run check); refusing it (pass --allow-degraded-cal to accept knowingly)";
        }
        return false;
    }
    fprintf(stderr, "WARNING: accepting DEGRADED %s '%s' due to explicit --allow-degraded-cal (output is not release-eligible)\n",
            what, path.c_str());
    return true;
}

} // namespace amp
