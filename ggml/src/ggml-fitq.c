#include "ggml-fitq.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const struct ggml_fitq_code CODES[GGML_FITQ_N_CODES] = {
    //  name      V   L  kS  f sc  d   W  family               centre
    { "fq0p5",  16, 32,  8, 0, 1, 0,  4, GGML_FITQ_V16_LIN,    1.5f },
    { "fq0p75", 16, 32, 12, 0, 1, 0,  6, GGML_FITQ_V16_TERN,   1.0f },
    { "fq1",     8, 32,  8, 0, 1, 0,  8, GGML_FITQ_U4_V8,      7.5f },
    { "fq1p25",  8, 32, 10, 0, 1, 0, 10, GGML_FITQ_Q2,        15.0f },
    { "fq1p5",   8, 32, 12, 0, 1, 0, 12, GGML_FITQ_Q2,        15.0f },
    { "fq1p75",  4, 32,  7, 0, 1, 0, 14, GGML_FITQ_Q2,        15.0f },
    { "fq2",     4, 32,  8, 0, 1, 0, 16, GGML_FITQ_Q3,        22.5f },
    { "fq2p5",   4, 32, 10, 0, 1, 0, 20, GGML_FITQ_Q3,        22.5f },
    { "fq3",     4, 32,  8, 1, 1, 8, 24, GGML_FITQ_Q2,        19.0f },
    { "fq3p5",   4, 24,  6, 2, 1, 4, 28, GGML_FITQ_Q2,        21.0f },
    { "fq4",     4, 32,  8, 2, 1, 4, 32, GGML_FITQ_Q3,        28.5f },
    { "fq4p5",   4, 32, 10, 2, 1, 4, 36, GGML_FITQ_Q3,        28.5f },
    { "fq5",     4, 32,  8, 3, 4, 7, 40, GGML_FITQ_Q3,       114.5f },
    { "fq5p5",   4, 24,  6, 4, 3, 4, 44, GGML_FITQ_Q3,        97.5f },
    { "fq6",     4, 32,  8, 4, 3, 4, 48, GGML_FITQ_Q4,       120.0f },
    { "t2",      4, 32,  8, 0, 1, 0, 16, GGML_FITQ_HASH1,    32347.0f/256 },
    { "t2p5",    4, 32, 10, 0, 1, 0, 20, GGML_FITQ_HASH1,    32347.0f/256 },
    { "t3",      4, 32, 12, 0, 1, 0, 24, GGML_FITQ_HASH1,    32347.0f/256 },
    { "t6",      4, 32,  8, 4, 4, 3, 48, GGML_FITQ_Q3,       112.5f },
};

const struct ggml_fitq_code * ggml_fitq_code_get(int code) {
    return code >= 0 && code < GGML_FITQ_N_CODES ? &CODES[code] : NULL;
}

int ggml_fitq_code_by_name(const char * name) {
    // 1.0 names of codes that are the same as a 2.0 code
    if (strcmp(name, "t3p5") == 0 || strcmp(name, "t4") == 0 || strcmp(name, "t5") == 0) {
        name = name[1] == '4' ? "fq4" : name[1] == '5' ? "fq5" : "fq3p5";
    }
    for (int i = 0; i < GGML_FITQ_N_CODES; i++) {
        if (strcmp(CODES[i].name, name) == 0) {
            return i;
        }
    }
    return -1;
}

static int fine_words(int f_bits, int n_steps) {
    switch (f_bits) {
        case 1:  return (n_steps + 7)/8;
        case 2:  return n_steps/4;
        case 3:  return (3*n_steps + 7)/8;
        case 4:  return n_steps/2;
        default: return 0;
    }
}

int ggml_fitq_ring_words(int code, int n_vals) {
    const struct ggml_fitq_code * c = ggml_fitq_code_get(code);
    if (!c || n_vals <= 0 || n_vals > 256 || n_vals % 32 != 0 || (c->V == 16 && n_vals % 64 != 0)) {
        return 0;
    }
    const int n_steps = n_vals/c->V;
    if (n_steps % 4 != 0 || n_steps*c->kS < c->L) {
        return 0;
    }
    return (n_steps*c->kS + 31)/32 + fine_words(c->f_bits, n_steps);
}

int ggml_fitq_row_words(int code, int d) {
    const struct ggml_fitq_code * c = ggml_fitq_code_get(code);
    if (!c || d <= 0 || d % 32 != 0 || (c->V == 16 && d % 64 != 0)) {
        return 0;
    }
    int words = (d/256)*c->W;
    if (d % 256) {
        const int tail = ggml_fitq_ring_words(code, d % 256);
        if (!tail) {
            return 0;
        }
        words += tail;
    }
    return words;
}

// fine value of every step: byte e of fw[t] belongs to lane e
static int unpack_fine(int f_bits, const uint32_t * p, int n_steps, uint32_t * fw) {
    int bad = 0;
    for (int t = 0; t < n_steps; t++) {
        fw[t] = 0;
    }
    if (f_bits == 1) {
        for (int t = 0; t < n_steps; t++) {
            fw[t] = (p[t/8] >> (t & 7)) & 0x01010101u;
        }
        if (n_steps % 8 == 4) {
            bad |= (p[n_steps/8] & 0xF0F0F0F0u) != 0;
        }
    } else if (f_bits == 2) {
        for (int t = 0; t < n_steps; t++) {
            fw[t] = (p[t/4] >> (2*(t & 3))) & 0x03030303u;
        }
    } else if (f_bits == 3) {
        for (int g = 0; g < (n_steps + 7)/8; g++) {
            const int full = 8*g + 8 <= n_steps;
            const uint32_t * u = p + 3*g;
            for (int s = 0; s < 6 && 8*g + s < n_steps; s++) {
                fw[8*g + s] = (u[s/2] >> (3*(s & 1))) & 0x07070707u;
            }
            if (full) {
                fw[8*g + 6] = ((u[0] >> 6) & 0x03030303u) | ((u[1] >> 4) & 0x04040404u);
                fw[8*g + 7] = ((u[1] >> 7) & 0x01010101u) | ((u[2] >> 5) & 0x06060606u);
            } else {
                bad |= ((u[0] | u[1]) & 0xC0C0C0C0u) != 0;
            }
        }
    } else if (f_bits == 4) {
        for (int t = 0; t < n_steps; t++) {
            fw[t] = (p[t/2] >> (4*(t & 1))) & 0x0F0F0F0Fu;
        }
    }
    return bad;
}

int ggml_fitq_decode_ring(int code, const uint32_t * w, int n_vals, uint8_t * q) {
    static const uint32_t K0[4] = GGML_FITQ_K0;
    static const uint32_t K1[4] = GGML_FITQ_K1;
    static const uint32_t KT[4] = GGML_FITQ_KT;

    const struct ggml_fitq_code * c = &CODES[code];
    const int n_steps = n_vals/c->V;
    const int n_bits  = n_steps*c->kS;
    const int w_c     = (n_bits + 31)/32;

    int bad = 0;
    if (32*w_c > n_bits) {
        bad |= (w[w_c - 1] & ((1u << (32*w_c - n_bits)) - 1u)) != 0;
    }
    uint32_t fw[64];
    bad |= unpack_fine(c->f_bits, w + w_c, n_steps, fw);

    const uint32_t mask = c->L >= 32 ? 0xFFFFFFFFu : (1u << c->L) - 1u;

    // the coarse ring is MSB-first and circular: start with the last L bits, then shift in kS per step
    uint32_t s = 0;
    for (int pos = n_bits - c->L; pos < n_bits; pos++) {
        s = (s << 1) | ((w[pos >> 5] >> (31 - (pos & 31))) & 1u);
    }
    int pos = 0;
    for (int t = 0; t < n_steps; t++) {
        {   // next kS bits (never past the last coarse word)
            const int i = pos >> 5, o = pos & 31;
            uint64_t two = (uint64_t) w[i] << 32;
            if (o + c->kS > 32) {
                two |= w[i + 1];
            }
            s = ((s << c->kS) | (uint32_t) ((two << o) >> (64 - c->kS))) & mask;
            pos += c->kS;
        }
        const uint32_t A = s*K0[t & 3];
        const uint32_t B = s*K1[t & 3];
        for (int quad = 0; quad < c->V/4; quad++) {
            const uint32_t X = quad == 0 ? A : B;
            uint32_t cw = 0;
            switch (c->family) {
                case GGML_FITQ_V16_LIN:  cw = (A >> (2*quad)) & 0x03030303u; break;
                case GGML_FITQ_V16_TERN: cw = ((A - ((A >> 1) & 0x55555555u)) >> (2*quad)) & 0x03030303u; break;
                case GGML_FITQ_U4_V8:    cw = (A >> (4*quad)) & 0x0F0F0F0Fu; break;
                case GGML_FITQ_Q2:       cw = X - 15u*((X >> 4) & 0x0F0F0F0Fu); break;
                case GGML_FITQ_Q3:       cw = (A - 15u*((A >> 4) & 0x0F0F0F0Fu)) + (B & 0x0F0F0F0Fu); break;
                case GGML_FITQ_HASH1:    { const uint32_t r = s*KT[t & 3]; cw = (r & 0x87878787u)*0x11u + r; } break;
                case GGML_FITQ_Q4:       cw = (A - 15u*((A >> 4) & 0x0F0F0F0Fu)) + (B - 15u*((B >> 4) & 0x0F0F0F0Fu)); break;
            }
            for (int e = 0; e < 4; e++) {
                unsigned v = (cw >> (8*e)) & 0xFFu;
                if (c->f_bits) {
                    v = c->sc*v + c->delta*((fw[t] >> (8*e)) & 0xFFu);
                }
                q[t*c->V + 4*quad + e] = (uint8_t) v;
            }
        }
    }
    return bad ? -1 : 0;
}

static size_t pad256(size_t n) {
    return (n + (GGML_FITQ_ALIGN - 1)) & ~(size_t) (GGML_FITQ_ALIGN - 1);
}

static int is_pow2(int x) {
    return x > 0 && (x & (x - 1)) == 0;
}

#define FITQ_MAX_RECORD 0xFFFFFF00u // part offsets and the record size are 32-bit

// the header of a record of this shape, with its part offsets; returns the record size, 0 if not valid
static size_t record_layout(struct ggml_fitq_hdr * out, int kind, int code, uint32_t N, uint32_t K, float unit,
                            int rot_in, int rot_out, int a8_block) {
    struct ggml_fitq_hdr h;
    memset(&h, 0, sizeof(h));
    if (N == 0 || K == 0 || N > INT32_MAX || K > INT32_MAX) {
        return 0;
    }
    const struct ggml_fitq_code * c = ggml_fitq_code_get(code);
    const int linear = kind == GGML_FITQ_PACKED || kind == GGML_FITQ_PLAIN8;
    if (linear) {
        if (N % 16 || K % 16 || !is_pow2(rot_in) || !is_pow2(rot_out) || rot_in > 32768 || rot_out > 32768 ||
                K % (uint32_t) rot_in || N % (uint32_t) rot_out) {
            return 0;
        }
        if (a8_block != 0 && (!is_pow2(a8_block) || a8_block < 16 || a8_block > 32768)) {
            return 0;
        }
    } else {
        rot_in  = 1;
        rot_out = 1;
    }

    // count x width first, so that no product below can overflow
    uint64_t count = 0, width = 0;
    switch (kind) {
        case GGML_FITQ_PACKED:    if (!c) return 0; h.W = c->W; count = (uint64_t) (K/16)*(N/16); width = (uint64_t) c->W*4; break;
        case GGML_FITQ_PACKEDROW: if (!c || !ggml_fitq_row_words(code, (int) K)) return 0;
                                  h.W = ggml_fitq_row_words(code, (int) K); count = N; width = (uint64_t) h.W*4; break;
        case GGML_FITQ_PLAIN8:
        case GGML_FITQ_INT8ROW:   c = NULL; count = N; width = K; break;
        default: return 0;
    }
    if (width == 0 || count > FITQ_MAX_RECORD/width) {
        return 0;
    }

    uint64_t off = pad256(sizeof(h));
    const uint64_t streams = off; off += pad256((size_t) (count*width));
    const uint64_t srow    = off; off += ((uint64_t) N*(linear ? 4 : 2) + 255) & ~(uint64_t) 255;
    uint64_t sign_in = 0, out_signs = 0;
    if (rot_in > 1) {
        sign_in = off; off += pad256((size_t) ((K + 31)/32)*4);
    }
    if (rot_out > 1) {
        out_signs = off; off += pad256((size_t) ((N + 31)/32)*4);
    }
    if (off > FITQ_MAX_RECORD) {
        return 0;
    }

    h.magic         = GGML_FITQ_MAGIC;
    h.kind          = (uint8_t) kind;
    h.code          = c ? (uint8_t) code : GGML_FITQ_CODE_NONE;
    h.a8_block      = (uint16_t) a8_block;
    h.N             = N;
    h.K             = K;
    h.unit          = c ? unit : 1.0f;
    h.centre        = c ? c->centre : 128.0f;
    h.rot_in        = (uint16_t) rot_in;
    h.rot_out       = (uint16_t) rot_out;
    h.off_streams   = (uint32_t) streams;
    h.off_srow      = (uint32_t) srow;
    h.off_sign_in   = (uint32_t) sign_in;
    h.off_out_signs = (uint32_t) out_signs;
    h.bytes         = (uint32_t) off;
    *out = h;
    return (size_t) off;
}

size_t ggml_fitq_record_init(void * rec, int kind, int code, uint32_t N, uint32_t K, float unit,
                             int rot_in, int rot_out, int a8_block) {
    struct ggml_fitq_hdr h;
    const size_t size = record_layout(&h, kind, code, N, K, unit, rot_in, rot_out, a8_block);
    if (size && rec) {
        memset(rec, 0, size);
        memcpy(rec, &h, sizeof(h));
    }
    return size;
}

size_t ggml_fitq_table_bytes(uint32_t n_records) {
    return pad256(sizeof(struct ggml_fitq_table) + (size_t) n_records*8);
}

void ggml_fitq_table_init(void * data, uint32_t n_records) {
    memset(data, 0, ggml_fitq_table_bytes(n_records));
    const struct ggml_fitq_table t = { GGML_FITQ_TABLE_MAGIC, n_records, { 0, 0 } };
    memcpy(data, &t, sizeof(t));
}

void ggml_fitq_table_set(void * data, uint32_t i, uint64_t off) {
    memcpy((char *) data + sizeof(struct ggml_fitq_table) + (size_t) i*8, &off, 8);
}

uint32_t ggml_fitq_n_records(const void * data) {
    const struct ggml_fitq_table * t = (const struct ggml_fitq_table *) data;
    return t->magic == GGML_FITQ_TABLE_MAGIC ? t->n_records : 0;
}

const struct ggml_fitq_hdr * ggml_fitq_record(const void * data, uint32_t i) {
    uint64_t off;
    memcpy(&off, (const char *) data + sizeof(struct ggml_fitq_table) + (size_t) i*8, 8);
    return (const struct ggml_fitq_hdr *) ((const char *) data + off);
}

const char * ggml_fitq_check(const void * data, size_t nbytes, uint32_t K, uint32_t N, uint32_t n_experts, int rows) {
    if (nbytes < GGML_FITQ_ALIGN || n_experts == 0 || ggml_fitq_n_records(data) != n_experts) {
        return "bad FITQ table (wrong record count or magic)";
    }
    if (n_experts > (nbytes - sizeof(struct ggml_fitq_table))/8 || ggml_fitq_table_bytes(n_experts) > nbytes) {
        return "bad FITQ table (offsets do not fit)";
    }
    const size_t table = ggml_fitq_table_bytes(n_experts);
    for (uint32_t i = 0; i < n_experts; i++) {
        uint64_t off;
        memcpy(&off, (const char *) data + sizeof(struct ggml_fitq_table) + (size_t) i*8, 8);
        if (off % GGML_FITQ_ALIGN || off < table || off > nbytes || nbytes - off < sizeof(struct ggml_fitq_hdr)) {
            return "bad FITQ record offset";
        }
        const struct ggml_fitq_hdr * h = ggml_fitq_record(data, i);
        if (h->magic != GGML_FITQ_MAGIC || h->N != N || h->K != K || h->bytes > nbytes - off) {
            return "bad FITQ record header";
        }
        const int row_kind = h->kind == GGML_FITQ_PACKEDROW || h->kind == GGML_FITQ_INT8ROW;
        if (row_kind != (rows != 0)) {
            return "FITQ record of the wrong kind for its tensor";
        }
        // every field, the part offsets included, must be what our own writer makes for this shape
        struct ggml_fitq_hdr want;
        // no published vector covers these sizes, and the CPU product and the card disagreed on them
        if (h->rot_out == 2 || h->rot_out == 4 || h->rot_out == 8) {
            return "FITQ output rotation of size 2, 4 or 8 is not supported";
        }
        if (!record_layout(&want, h->kind, h->code, h->N, h->K, h->unit, h->rot_in, h->rot_out, h->a8_block)) {
            return "unsupported FITQ shape, rotation or code";
        }
        if (!isfinite(h->unit) || memcmp(&want, h, sizeof(want)) != 0) {
            return "inconsistent FITQ record";
        }
    }
    return NULL;
}

float ggml_fitq_f16(uint16_t v) {
    const int e = (v >> 10) & 31;
    const int m = v & 1023;
    float r = e == 31 ? (m ? NAN : INFINITY) : e ? ldexpf((float) (m + 1024), e - 25) : ldexpf((float) m, -24);
    return (v & 0x8000) ? -r : r;
}

static const uint32_t * part_u32(const struct ggml_fitq_hdr * h, uint32_t off) {
    return (const uint32_t *) ((const char *) h + off);
}

// in place: x[0..b) = H_b x / sqrt(b)
static void hadamard(double * x, int b, size_t stride) {
    for (int half = 1; half < b; half *= 2) {
        for (int i = 0; i < b; i += 2*half) {
            for (int j = i; j < i + half; j++) {
                const double u = x[j*stride], v = x[(j + half)*stride];
                x[j*stride]          = u + v;
                x[(j + half)*stride] = u - v;
            }
        }
    }
    const double s = 1.0/sqrt((double) b);
    for (int i = 0; i < b; i++) {
        x[i*stride] *= s;
    }
}

static int neg(const uint32_t * bits, size_t i) {
    return (bits[i/32] >> (i%32)) & 1;
}

void ggml_fitq_record_to_float(const struct ggml_fitq_hdr * h, float * out, int rotated) {
    const size_t N = h->N, K = h->K;
    const float * s_row = (const float *) part_u32(h, h->off_srow);
    if (h->kind == GGML_FITQ_PLAIN8) {
        const uint8_t * u = (const uint8_t *) part_u32(h, h->off_streams);
        for (size_t n = 0; n < N; n++) {
            for (size_t k = 0; k < K; k++) {
                out[n*K + k] = s_row[n]*(float) ((int) u[n*K + k] - 128);
            }
        }
    } else {
        const uint32_t * w = part_u32(h, h->off_streams);
        uint8_t q[256];
        for (size_t kt = 0; kt < K/16; kt++) {
            for (size_t nt = 0; nt < N/16; nt++) {
                ggml_fitq_decode_ring(h->code, w + (kt*(N/16) + nt)*h->W, 256, q);
                for (int r = 0; r < 16; r++) {
                    const size_t n = nt*16 + r;
                    for (int k = 0; k < 16; k++) {
                        const float a = (float) q[16*r + k] - h->centre;
                        const float b = a*h->unit;
                        out[n*K + kt*16 + k] = b*s_row[n];
                    }
                }
            }
        }
    }
    if (rotated || (h->rot_in == 1 && h->rot_out == 1)) {
        return;
    }
    // W = diag(s_out) H_out W~ H_in diag(s_in), in double, rounded once
    double * d = (double *) malloc(N*K*sizeof(double));
    for (size_t i = 0; i < N*K; i++) {
        d[i] = out[i];
    }
    if (h->rot_in > 1) {
        const uint32_t * s_in = part_u32(h, h->off_sign_in);
        for (size_t n = 0; n < N; n++) {
            for (size_t k = 0; k < K; k += h->rot_in) {
                hadamard(d + n*K + k, h->rot_in, 1);
            }
            for (size_t k = 0; k < K; k++) {
                if (neg(s_in, k)) d[n*K + k] = -d[n*K + k];
            }
        }
    }
    if (h->rot_out > 1) {
        const uint32_t * s_out = part_u32(h, h->off_out_signs);
        for (size_t k = 0; k < K; k++) {
            for (size_t n = 0; n < N; n += h->rot_out) {
                hadamard(d + n*K + k, h->rot_out, K);
            }
            for (size_t n = 0; n < N; n++) {
                if (neg(s_out, n)) d[n*K + k] = -d[n*K + k];
            }
        }
    }
    for (size_t i = 0; i < N*K; i++) {
        out[i] = (float) d[i];
    }
    free(d);
}

void ggml_fitq_record_row(const struct ggml_fitq_hdr * h, int64_t r, float * out) {
    const float scale = ggml_fitq_f16(((const uint16_t *) part_u32(h, h->off_srow))[r]);
    const size_t d = h->K;
    if (h->kind == GGML_FITQ_INT8ROW) {
        const uint8_t * u = (const uint8_t *) part_u32(h, h->off_streams) + (size_t) r*d;
        for (size_t k = 0; k < d; k++) {
            out[k] = scale*(float) ((int) u[k] - 128);
        }
        return;
    }
    const uint32_t * w = part_u32(h, h->off_streams) + (size_t) r*h->W;
    uint8_t q[256];
    for (size_t k = 0; k < d; k += 256) {
        const int n = d - k >= 256 ? 256 : (int) (d - k);
        ggml_fitq_decode_ring(h->code, w, n, q);
        w += ggml_fitq_ring_words(h->code, n);
        for (int i = 0; i < n; i++) {
            const float a = (float) q[i] - h->centre;
            const float b = a*h->unit;
            out[k + i] = b*scale;
        }
    }
}

// largest block the activation quantizer may use for K inputs
static size_t a8_len(const struct ggml_fitq_hdr * h) {
    const size_t p2 = h->K & (~h->K + 1u);
    return h->a8_block == 0 ? h->K : (h->a8_block < p2 ? h->a8_block : p2);
}

static size_t out_block(const struct ggml_fitq_hdr * h) {
    return h->rot_out > 16 ? h->rot_out : 16;
}

uint32_t ggml_fitq_mul_blocks(const struct ggml_fitq_hdr * h) {
    return (uint32_t) ((h->N + out_block(h) - 1)/out_block(h));
}

size_t ggml_fitq_mul_work_size(const struct ggml_fitq_hdr * h, int64_t M) {
    const size_t K = h->K, B = out_block(h);
    const size_t n_a8 = h->rot_in > 1 ? K/a8_len(h) : 1;
    // x (float), block scales, block sums, K rows of doubles for rotation, q of one row block, y of one row block
    return (size_t) M*K*sizeof(float) + (size_t) M*n_a8*2*sizeof(double) + K*sizeof(double) + B*K + (size_t) M*B*sizeof(double) + 64;
}

void ggml_fitq_record_mul(const struct ggml_fitq_hdr * h, const float * x, int64_t M, size_t x_stride,
                          float * y, size_t y_stride, uint32_t blk0, uint32_t blk1, void * work) {
    const size_t N = h->N, K = h->K, B = out_block(h);
    const int quant = h->rot_in > 1;
    const size_t la = quant ? a8_len(h) : K;
    const size_t n_a8 = K/la;

    double * scale = (double *) work;                 // [M][n_a8]
    double * asum  = scale + (size_t) M*n_a8;         // [M][n_a8]
    double * tmp   = asum  + (size_t) M*n_a8;         // [K]
    double * yr    = tmp + K;                         // [B][M]
    float  * a     = (float *) (yr + (size_t) M*B);   // [M][K]
    uint8_t * q    = (uint8_t *) (a + (size_t) M*K);  // [B][K]

    // activations: signs, Hadamard, then INT8 per block (round half to even); unrotated ones stay float
    for (int64_t m = 0; m < M; m++) {
        const float * xm = x + (size_t) m*x_stride;
        float * am = a + (size_t) m*K;
        if (!quant) {
            double sum = 0.0;
            for (size_t k = 0; k < K; k++) {
                am[k] = xm[k];
                sum += xm[k];
            }
            scale[m] = 1.0;
            asum[m]  = sum;
            continue;
        }
        const uint32_t * s_in = part_u32(h, h->off_sign_in);
        for (size_t k = 0; k < K; k++) {
            tmp[k] = neg(s_in, k) ? -(double) xm[k] : (double) xm[k];
        }
        for (size_t k = 0; k < K; k += h->rot_in) {
            hadamard(tmp + k, h->rot_in, 1);
        }
        for (size_t j = 0; j < n_a8; j++) {
            float amax = 1e-8f;
            int finite = 1; // a NaN or Inf activation must reach the output, not be turned into a number
            for (size_t i = j*la; i < (j + 1)*la; i++) {
                amax = fmaxf(amax, fabsf((float) tmp[i]));
                finite &= isfinite((float) tmp[i]) != 0;
            }
            const float inv = 127.0f/amax;
            double sum = 0.0;
            for (size_t i = j*la; i < (j + 1)*la; i++) {
                float v = finite ? nearbyintf((float) tmp[i]*inv) : 0.0f;
                v = v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v;
                am[i] = v;
                sum += v;
            }
            scale[(size_t) m*n_a8 + j] = finite ? (double) (amax/127.0f) : (double) NAN;
            asum[(size_t) m*n_a8 + j]  = sum;
        }
    }

    const float * s_row = (const float *) part_u32(h, h->off_srow);
    const int plain = h->kind == GGML_FITQ_PLAIN8;
    const double unit   = plain ? 1.0 : (double) h->unit;
    const double centre = plain ? 128.0 : (double) h->centre;

    for (uint32_t blk = blk0; blk < blk1; blk++) {
        const size_t n0 = blk*B;
        const size_t nn = N - n0 < B ? N - n0 : B;
        const uint8_t * rows;
        if (plain) {
            rows = (const uint8_t *) part_u32(h, h->off_streams) + n0*K;
        } else {
            const uint32_t * w = part_u32(h, h->off_streams);
            uint8_t tile[256];
            for (size_t kt = 0; kt < K/16; kt++) {
                for (size_t nt = 0; nt < nn/16; nt++) {
                    ggml_fitq_decode_ring(h->code, w + (kt*(N/16) + n0/16 + nt)*h->W, 256, tile);
                    for (int r = 0; r < 16; r++) {
                        memcpy(q + (nt*16 + r)*K + kt*16, tile + 16*r, 16);
                    }
                }
            }
            rows = q;
        }
        for (size_t r = 0; r < nn; r++) {
            const uint8_t * qr = rows + r*K;
            for (int64_t m = 0; m < M; m++) {
                const float * am = a + (size_t) m*K;
                double acc = 0.0, sum = 0.0;
                for (size_t j = 0; j < n_a8; j++) {
                    double d = 0.0;
                    if (quant) {
                        int32_t di = 0;
                        for (size_t i = j*la; i < (j + 1)*la; i++) {
                            di += (int32_t) qr[i]*(int32_t) am[i];
                        }
                        d = di;
                    } else {
                        for (size_t i = 0; i < K; i++) {
                            d += (double) qr[i]*am[i];
                        }
                    }
                    acc += d*scale[(size_t) m*n_a8 + j];
                    sum += asum[(size_t) m*n_a8 + j]*scale[(size_t) m*n_a8 + j];
                }
                yr[r*M + m] = (double) (float) ((double) s_row[n0 + r]*unit*(acc - centre*sum));
            }
        }
        for (int64_t m = 0; m < M; m++) {
            if (h->rot_out > 1) {
                const uint32_t * s_out = part_u32(h, h->off_out_signs);
                hadamard(yr + m, h->rot_out, (size_t) M);
                for (size_t r = 0; r < nn; r++) {
                    if (neg(s_out, n0 + r)) {
                        yr[r*M + m] = -yr[r*M + m];
                    }
                }
            }
            for (size_t r = 0; r < nn; r++) {
                y[(size_t) m*y_stride + n0 + r] = (float) yr[r*M + m];
            }
        }
    }
}
