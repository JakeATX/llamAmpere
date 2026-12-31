// FITQ 2.0 tensors in ggml: blob layout, code table, CPU reference decoder.
// Plain C, no dependencies beyond <stdint.h>/<stddef.h>, so every backend can include it.
//
// A ggml tensor of type GGML_TYPE_FITQ (matrix for MUL_MAT / MUL_MAT_ID) or GGML_TYPE_FITQ_ROWS
// (table for GET_ROWS) has ne = {K, N, n_experts, units}: its data is exactly units*256 bytes,
// whatever K, N and the codes are (see ggml_nbytes()).
//
//   data    = table | record 0 | record 1 | ...          (table and records padded to 256 bytes)
//   table   = struct ggml_fitq_table, then uint64 off[n_records] (byte offsets from data)
//   record  = struct ggml_fitq_hdr, then its parts, each at a 256-byte aligned offset from the record
//   n_records = n_experts (1 for a dense matrix); every record has its own code and unit
//
// Parts of a record (all little-endian, exactly as in the source files):
//   PACKED    streams u32 [K/16][N/16][W] (input-major), s_row f32 [N],
//             sign_in u32 [ceil(K/32)] if rot_in > 1, out_signs u32 [ceil(N/32)] if rot_out > 1
//   PLAIN8    streams u8 [N][K] (value = u8 - 128), s_row, sign_in, out_signs as PACKED
//   PACKEDROW streams u32 [N][W], W = words of one row, s_row = scales f16 [N]
//   INT8ROW   streams u8 [N][K] (value = u8 - 128), s_row = scales f16 [N]
#ifndef GGML_FITQ_H
#define GGML_FITQ_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(GGML_SHARED)
#    ifdef GGML_BUILD
#        define GGML_FITQ_API __declspec(dllexport) extern
#    else
#        define GGML_FITQ_API __declspec(dllimport) extern
#    endif
#elif defined(__GNUC__)
#    define GGML_FITQ_API __attribute__ ((visibility ("default"))) extern
#else
#    define GGML_FITQ_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_FITQ_MAGIC       0x31514641u // "AFQ1"
#define GGML_FITQ_TABLE_MAGIC 0x54514641u // "AFQT"
#define GGML_FITQ_ALIGN       256
#define GGML_FITQ_CODE_NONE   255

enum ggml_fitq_kind {
    GGML_FITQ_PACKED    = 1,
    GGML_FITQ_PLAIN8    = 2,
    GGML_FITQ_PACKEDROW = 3,
    GGML_FITQ_INT8ROW   = 4,
};

struct ggml_fitq_hdr { // 64 bytes
    uint32_t magic;
    uint8_t  kind;          // enum ggml_fitq_kind
    uint8_t  code;          // index into the code table, GGML_FITQ_CODE_NONE for PLAIN8/INT8ROW
    uint16_t a8_block;      // activation quantization block, 0 = whole vector; unused when rot_in == 1
    uint32_t N;             // rows (outputs)
    uint32_t K;             // columns (inputs)
    float    unit;
    float    centre;        // of the stored unsigned values
    uint16_t rot_in;        // 1 = no rotation, activations stay 16-bit/float
    uint16_t rot_out;
    uint32_t W;             // u32 words per 16x16 tile (PACKED) or per row (PACKEDROW)
    uint32_t off_streams;   // byte offsets from the record start, 0 = part absent
    uint32_t off_srow;
    uint32_t off_sign_in;
    uint32_t off_out_signs;
    uint32_t bytes;         // record size including padding
    uint32_t reserved[3];
};

struct ggml_fitq_table { // 16 bytes + uint64_t off[n_records]
    uint32_t magic;
    uint32_t n_records;
    uint32_t reserved[2];
};

struct ggml_fitq_code {
    const char * name;
    uint8_t  V, L, kS, f_bits, sc, delta, W;
    uint8_t  family;        // enum ggml_fitq_family
    float    centre;
};

enum ggml_fitq_family {
    GGML_FITQ_V16_LIN, GGML_FITQ_V16_TERN, GGML_FITQ_U4_V8, GGML_FITQ_Q2, GGML_FITQ_Q3, GGML_FITQ_Q4,
    GGML_FITQ_HASH1, // FITQ 1.0 t2, t2p5, t3: one hash per step, byte values
};

// 0..14: the 2.0 codes fq*. 15..18: the 1.0 codes t2, t2p5, t3, t6 (1.0 t3p5, t4, t5 are fq3p5, fq4, fq5)
#define GGML_FITQ_N_CODES_20 15
#define GGML_FITQ_N_CODES    19
// hash constants, indexed by (step & 3)
#define GGML_FITQ_K0 { 0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u }
#define GGML_FITQ_K1 { 0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u }
#define GGML_FITQ_KT { 0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu } // GGML_FITQ_HASH1

GGML_FITQ_API const struct ggml_fitq_code * ggml_fitq_code_get(int code);          // NULL if unknown
GGML_FITQ_API int ggml_fitq_code_by_name(const char * name);                       // -1 if unknown

// words of a ring of n_vals values (a tile has 256), 0 if this code cannot hold such a ring
GGML_FITQ_API int ggml_fitq_ring_words(int code, int n_vals);
// words of one PACKEDROW row of d values, 0 if not representable
GGML_FITQ_API int ggml_fitq_row_words(int code, int d);
// ring of n_vals values -> n_vals unsigned code values; returns 0, or -1 if unused bits are not zero
GGML_FITQ_API int ggml_fitq_decode_ring(int code, const uint32_t * w, int n_vals, uint8_t * q);

// write a record header with its offsets into rec (NULL = size only); parts are zeroed, the
// caller copies them in. Returns the record size, 0 if the shape or code is invalid.
GGML_FITQ_API size_t ggml_fitq_record_init(void * rec, int kind, int code, uint32_t N, uint32_t K, float unit,
                             int rot_in, int rot_out, int a8_block);
// bytes of the table for n records (padded)
GGML_FITQ_API size_t ggml_fitq_table_bytes(uint32_t n_records);
GGML_FITQ_API void   ggml_fitq_table_init(void * data, uint32_t n_records);        // offsets are set by the caller
GGML_FITQ_API void   ggml_fitq_table_set(void * data, uint32_t i, uint64_t off);
GGML_FITQ_API uint32_t ggml_fitq_n_records(const void * data);                     // 0 if not a FITQ blob
GGML_FITQ_API const struct ggml_fitq_hdr * ggml_fitq_record(const void * data, uint32_t i);
// NULL if the blob is consistent, else a message. rows != 0 for a row table (GET_ROWS), 0 for a matrix.
GGML_FITQ_API const char * ggml_fitq_check(const void * data, size_t nbytes, uint32_t K, uint32_t N, uint32_t n_experts, int rows);

// CPU reference decoder. out: N*K floats row-major.
// rotated != 0 gives the stored (rotated) matrix, else the matrix in the original basis.
GGML_FITQ_API void ggml_fitq_record_to_float(const struct ggml_fitq_hdr * h, float * out, int rotated);
// row r of a PACKEDROW / INT8ROW record, K floats
GGML_FITQ_API void ggml_fitq_record_row(const struct ggml_fitq_hdr * h, int64_t r, float * out);
GGML_FITQ_API float ggml_fitq_f16(uint16_t v);

// CPU product y[M][N] = x[M][K] * W^T (strides in floats). The work splits into
// ggml_fitq_mul_blocks() independent output blocks; blk0..blk1 is one thread's share.
// work: ggml_fitq_mul_work_size() bytes per thread. Not for the ROWS kinds.
GGML_FITQ_API uint32_t ggml_fitq_mul_blocks(const struct ggml_fitq_hdr * h);
GGML_FITQ_API size_t ggml_fitq_mul_work_size(const struct ggml_fitq_hdr * h, int64_t M);
GGML_FITQ_API void ggml_fitq_record_mul(const struct ggml_fitq_hdr * h, const float * x, int64_t M, size_t x_stride,
                          float * y, size_t y_stride, uint32_t blk0, uint32_t blk1, void * work);

#ifdef __cplusplus
}
#endif
#endif
