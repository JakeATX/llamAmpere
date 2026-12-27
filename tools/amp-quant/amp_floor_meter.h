#pragma once

// Rate-distortion floor meter + scalar-sketch type map for llama-amp-quantize plans.
//
// The meter answers, before any multi-hour trellis encode starts:
//   * how close each tensor's format gets to the Gaussian rate-distortion floor D(R) = 4^-R at its bit rate
//     ("% to floor" = floor MSE / format MSE);
//   * how the projected model error splits across tensors and projection groups (ffn_up, attn_q, ...);
//   * how much error the same bytes would give if they were spread optimally (reverse water-filling), so a plan
//     that starves one group while another sits several bits higher is flagged before the encode.
//
// Error model: projected error of tensor i = s_i * N_i * D(type_i), where N_i = weight count, D = normalized MSE of
// the format measured on i.i.d. Gaussian rows (the AI formats rotate with a Hadamard first, so real weights land
// within ~0.1 dB of the Gaussian numbers), and s_i = per-weight sensitivity. Default s_i are per-projection priors
// fitted to one measured 52-layer error-attribution map; pass a sensitivity file (or measured probes) for anything
// that matters. The units are relative; only shares and ratios are meaningful unless a measured total is supplied.

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

struct AmpFloorFmt {
    double bpw      = 16.0;  // stored bits per weight (scales and headers included)
    double sqnr_db  = 0.0;   // measured SQNR on i.i.d. N(0,1) rows (dB), unweighted encode
    bool   measured = false; // false: estimated from bpw with a generic scalar gap
    bool   trellis  = false; // trellis / lattice encoder (slow to encode)
};

// Format table. Unknown quantized types get a 4.5 dB scalar gap (measured = false).
AmpFloorFmt amp_floor_fmt(ggml_type type);
// Normalized MSE (error energy / signal energy) of the format on Gaussian data.
double amp_floor_rel_mse(ggml_type type);
// Percent of the Gaussian rate-distortion floor reached at the format's own bit rate (100 = at the floor).
double amp_floor_pct(ggml_type type);

// Projection group of a tensor name: "ffn_up", "ffn_gate", "ffn_down", "attn_q", "attn_k", "attn_v", "attn_output",
// "attn_gate", "attn_qkv", "ffn_*_exps", "ssm_*", "output", "token_embd", or "other".
std::string amp_floor_group(const std::string & name);
// Per-weight sensitivity prior for a group (ffn_gate/ffn_up = 1).
double amp_floor_default_sens(const std::string & group);

// Fast scalar stand-in for a slow trellis/lattice type (AITk / AIF -> k-quant of nearly equal Gaussian SQNR), or
// GGML_TYPE_COUNT when the type is already fast or no stand-in fits K (K-quants need K % 256 == 0).
ggml_type amp_scalar_sketch_twin(ggml_type type, int64_t K);

struct AmpFloorTensor {
    std::string name;
    std::string group;   // empty: derived from name
    double      params = 0.0;
    double      bytes  = 0.0; // exact stored bytes (0: params * bpw / 8)
    ggml_type   type   = GGML_TYPE_COUNT;
    double      sens   = -1.0; // < 0: group prior (or sensitivity file)
    // HiLo row split: type is the .hi type, type_lo the .lo type (COUNT or == type: not split).
    ggml_type   type_lo       = GGML_TYPE_COUNT;
    double      hi_frac       = 0.0;  // M_hi / M_logical
    double      hi_sens_share = -1.0; // S_hi, share of the row sensitivity in .hi rows; < 0: hi_frac (uniform rows)
};

bool amp_floor_is_hilo(const AmpFloorTensor & t);
// Normalized MSE of the tensor's format(s): S_hi * D(hi) + (1 - S_hi) * D(lo) for a HiLo split.
double amp_floor_tensor_rel_mse(const AmpFloorTensor & t);
// Stored bpw: 8 * bytes / params when bytes are known, else the formats' bpw (row-weighted for a HiLo split).
double amp_floor_tensor_bpw(const AmpFloorTensor & t);
// Percent of the Gaussian floor at the tensor's stored rate.
double amp_floor_tensor_pct(const AmpFloorTensor & t);
// "ai65nl" or "hilo(ai65nl:ait5v_u2_512@25%)".
std::string amp_floor_type_str(const AmpFloorTensor & t);

struct AmpFloorGroupRow {
    std::string group;
    int         n          = 0;
    double      params     = 0.0;
    double      bytes      = 0.0;
    double      bpw        = 0.0;
    double      min_bpw    = 0.0;
    double      max_bpw    = 0.0;
    double      pct_floor  = 0.0; // param-weighted % to floor of the group's formats
    double      err        = 0.0; // projected error units
    double      err_share  = 0.0; // fraction of the model total
    double      wf_bpw     = 0.0; // water-filled bpw at the same total bytes (floor efficiency)
    std::string types;            // "ait4_u2_512 x52, ai65nl x0..."
};

struct AmpFloorOptions {
    std::unordered_map<std::string, double> sens_override; // exact tensor name or group name -> per-weight sensitivity
    double imbalance_ratio  = 4.0;  // warn when per-weight error rates of two big groups differ by more than this
    double big_group_frac   = 0.02; // groups below this share of params are not used for imbalance warnings
    double practical_gap_db = 0.86; // best measured trellis gap to the floor (AIT4_U2_512 on Gaussian rows)
    double measured_total   = 0.0;  // > 0: measured model KLD of this exact plan; scales the projection to absolute units
    bool   skip_token_embd  = true; // host-RAM lookup table: kept out of the shares and the byte budget
};

struct AmpFloorReport {
    std::vector<AmpFloorTensor>   tensors;   // resolved (group + sens filled)
    std::vector<double>           err;       // per tensor projected error units
    std::vector<double>           wf_bpw;    // per tensor water-filled bpw
    std::vector<AmpFloorGroupRow> groups;    // sorted by error share, descending
    double params           = 0.0;
    double bytes            = 0.0;
    double bpw              = 0.0;
    double total_err        = 0.0;           // projected error units of the plan
    double wf_err_floor     = 0.0;           // same bytes, optimal spread, formats AT the Gaussian floor
    double wf_err_practical = 0.0;           // same bytes, optimal spread, formats at practical_gap_db above the floor
    double pct_to_floor     = 0.0;           // 100 * wf_err_floor / total_err
    double pct_to_practical = 0.0;           // 100 * wf_err_practical / total_err
    double unit_scale       = 0.0;           // > 0: absolute = units * unit_scale (from measured_total)
    double practical_gap_db = 0.86;
    std::vector<std::string> warnings;
};

AmpFloorReport amp_floor_meter(const std::vector<AmpFloorTensor> & tensors, const AmpFloorOptions & opts);

// Projected error ratio of plan B over plan A for the same tensor list (types differ), e.g. trellis plan / sketch plan.
double amp_floor_plan_ratio(const std::vector<AmpFloorTensor> & a, const std::vector<AmpFloorTensor> & b,
                            const AmpFloorOptions & opts);

void amp_floor_print(const AmpFloorReport & rep, FILE * out, bool per_tensor, const char * tag = "floor-meter");

// Sensitivity file: one "<tensor-or-group-name> <per-weight sensitivity>" per line; '#' comments.
bool amp_floor_load_sens(const std::string & path, std::unordered_map<std::string, double> & out, std::string * err);

} // namespace amp
