#pragma once

// [HILO] encoder side of the within-tensor high/low row split (src/llama-hilo.h holds the file format and the checks
// shared with the loader): row ranking, the partition into .hi / .lo / .row_perm, the hilo:<hi>:<rows>:<lo> spec and
// the GGUF validator.

#include "ggml.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace amp {

// case-insensitive ggml type name; GGML_TYPE_COUNT when unknown
ggml_type amp_hilo_parse_type(const std::string & s);

struct AmpHiloSpec {
    ggml_type type_hi = GGML_TYPE_COUNT;
    ggml_type type_lo = GGML_TYPE_COUNT;
    int64_t   m_hi    = -1;   // rows (when >= 0)
    double    pct     = -1.0; // else percent of the logical rows
};

// "hilo:<type_hi>:<M_hi|pct%>:<type_lo>"
bool amp_hilo_parse_spec(const std::string & s, AmpHiloSpec & out, std::string * err = nullptr);
std::string amp_hilo_spec_str(ggml_type type_hi, int64_t m_hi, ggml_type type_lo);

// M_hi of a spec for M_logical rows, snapped to 16 rows and kept in [16, M_packed - 16]; 0 when no split fits
int64_t amp_hilo_spec_rows(const AmpHiloSpec & spec, int64_t M_logical);

enum AmpHiloRankSource {
    AMP_HILO_RANK_MEASURED = 0, // per-row sensitivity from calibration / --row-sens-file
    AMP_HILO_RANK_HESSIAN  = 1, // diag(W H W^T): the output variance of each row under the input Hessian
    AMP_HILO_RANK_ROW_NORM = 2, // ||W_r||^2
    AMP_HILO_RANK_CURVATURE = 3, // a_r * sum_j W_rj^2 h_j: output curvature times input-Hessian-weighted row energy
};
const char * amp_hilo_rank_source_name(AmpHiloRankSource s);

// Row scores of one [M, K] slice (row-major f32). Priority: row_sens [M] when given, else the input Hessian (H_full
// [K, K] row-major, or h_diag [K]) when given, else the squared row norm.
std::vector<double> amp_hilo_rank_rows_2d(const float * W, int64_t K, int64_t M, const double * row_sens,
        const double * H_full, const double * h_diag, AmpHiloRankSource * src_out = nullptr, int n_threads = 1);

// Curvature scores of one [M, K] slice: a_diag[r] * sum_j W[r, j]^2 * h_diag[j]. A missing side counts as 1; with both
// missing this is the squared row norm.
std::vector<double> amp_hilo_rank_rows_curvature(const float * W, int64_t K, int64_t M, const double * h_diag, const double * a_diag,
        AmpHiloRankSource * src_out = nullptr);

// Scores of a [K, M, E] tensor W ([E][M][K] f32). Shared map: [M], the per-expert scores of each row summed over the
// experts, each expert normalized to unit total first. Per-expert maps: [E * M] (expert-major). row_sens: [M] (shared
// by every expert) or [E * M]; H_full / h_diag: one per expert (stride K*K / K) when h_stride_e, else shared.
std::vector<double> amp_hilo_rank_rows_3d(const float * W, int64_t K, int64_t M, int64_t E, bool per_expert,
        const double * row_sens, size_t n_row_sens, const double * H_full, const double * h_diag, bool h_per_expert,
        AmpHiloRankSource * src_out = nullptr, int n_threads = 1);

struct AmpHiloPartition {
    int64_t K          = 0;
    int64_t M_logical  = 0;
    int64_t M_packed   = 0;
    int64_t m_hi       = 0;
    int64_t m_lo       = 0;
    int64_t E          = 1;
    bool    per_expert = false;
    std::vector<int32_t> row_perm; // [M_packed] or [E][M_packed]
};

// The top m_hi rows by score go to .hi (ties: lower row first); each tier is sorted ascending and the padding
// sentinels (-1) come last. scores: [M_logical] for a shared map, [E * M_logical] for per-expert maps.
bool amp_hilo_build_partition(const std::vector<double> & scores, int64_t K, int64_t M_logical, int64_t E, bool per_expert,
        int64_t m_hi, AmpHiloPartition & out, std::string * err = nullptr);

// One expert slice: W [M_logical][K] -> W_hi [m_hi][K], W_lo [m_lo][K] (padding rows zero)
void amp_hilo_pack_slice(const AmpHiloPartition & p, int64_t e, const float * W, float * W_hi, float * W_lo);
// Per-row values of one expert slice ([M_logical]) in packed order; padding rows get pad_value
void amp_hilo_pack_row_values(const AmpHiloPartition & p, int64_t e, const float * v, float pad_value, float * v_hi, float * v_lo);

// Output-curvature factor of each tier in packed row order. Full (E = 1): the principal submatrices A[perm[i], perm[j]] of a
// row-major symmetric A [M_logical, M_logical]. Diagonal: a [n_slices, M_logical] -> [n_slices, m_hi] and
// [n_slices, m_lo], where slice e uses the row map of expert e. Padding rows couple to nothing and get the mean diagonal of the
// logical rows in their tier, so they change neither its normalization nor its definiteness. False on a shape mismatch.
bool amp_hilo_slice_output_full(const AmpHiloPartition & p, const std::vector<double> & A, std::vector<double> & A_hi, std::vector<double> & A_lo);
bool amp_hilo_slice_output_diag(const AmpHiloPartition & p, const std::vector<float> & a, int64_t n_slices, std::vector<float> & a_hi, std::vector<float> & a_lo);

// share of the score mass in the .hi rows (scores as returned by the rankers)
double amp_hilo_partition_share(const AmpHiloPartition & p, const std::vector<double> & scores);

// inv[logical row] = packed row
bool amp_hilo_invert_perm(const int32_t * row_perm, int64_t M_packed, int64_t M_logical, int32_t * inv_perm);

// --scalar-sketch: the scalar twins of a split (each tier's own type when it is already fast). False when both twins
// are one type: the sketch then writes the tensor monolithic in *mono.
bool amp_hilo_sketch_twins(ggml_type type_hi, ggml_type type_lo, int64_t K, ggml_type & twin_hi, ggml_type & twin_lo, ggml_type & mono);

// --row-sens-file: "<tensor> <expert|-1> <row> <score>" lines ('#' comments). Out: tensor -> [M] (expert -1) or [E*M].
bool amp_hilo_load_row_sens(const std::string & path, std::unordered_map<std::string, std::vector<double>> & out,
        std::string * err = nullptr);

struct AmpHiloGgufTensor {
    std::string base;
    ggml_type   type_hi   = GGML_TYPE_COUNT;
    ggml_type   type_lo   = GGML_TYPE_COUNT;
    int64_t     K         = 0;
    int64_t     m_hi      = 0;
    int64_t     m_lo      = 0;
    int64_t     E         = 1;
    int64_t     m_logical = 0;
    bool        per_expert = false;
    bool        sorted     = false;
};

// Checks every HiLo triple of a GGUF file (shapes, types, metadata and the row_perm contents) with the loader's checks.
bool amp_hilo_validate_gguf(const std::string & path, std::vector<AmpHiloGgufTensor> * out, std::string * err);

} // namespace amp
