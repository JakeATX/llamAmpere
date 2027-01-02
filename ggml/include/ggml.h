#pragma once

#ifdef GGML_SHARED
#    if defined(_WIN32) && !defined(__MINGW32__)
#        ifdef GGML_BUILD
#            define GGML_API __declspec(dllexport) extern
#        else
#            define GGML_API __declspec(dllimport) extern
#        endif
#    else
#        define GGML_API __attribute__ ((visibility ("default"))) extern
#    endif
#else
#    define GGML_API extern
#endif

// TODO: support for clang
#ifdef __GNUC__
#    define GGML_DEPRECATED(func, hint) func __attribute__((deprecated(hint)))
#elif defined(_MSC_VER)
#    define GGML_DEPRECATED(func, hint) __declspec(deprecated(hint)) func
#else
#    define GGML_DEPRECATED(func, hint) func
#endif

#ifndef __GNUC__
#    define GGML_ATTRIBUTE_FORMAT(...)
#elif defined(__MINGW32__) && !defined(__clang__)
#    define GGML_ATTRIBUTE_FORMAT(...) __attribute__((format(gnu_printf, __VA_ARGS__)))
#else
#    define GGML_ATTRIBUTE_FORMAT(...) __attribute__((format(printf, __VA_ARGS__)))
#endif

#if defined(_WIN32) && !defined(_WIN32_WINNT)
#    define _WIN32_WINNT 0x0A00
#endif

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#define GGML_FILE_MAGIC         0x67676d6c // "ggml"
#define GGML_FILE_VERSION       2

#define GGML_QNT_VERSION        2    // bump this on quantization format changes
#define GGML_QNT_VERSION_FACTOR 1000 // do not change this

#define GGML_MAX_DIMS           4
#define GGML_MAX_PARAMS         2048
#define GGML_MAX_SRC            12 // [UPSYNC] 10 + upstream FA bias/bias_idxs at src[10]/[11]
#define GGML_MAX_N_THREADS      512
#define GGML_MAX_OP_PARAMS      64

#ifndef GGML_MAX_NAME
#   define GGML_MAX_NAME        64
#endif

#define GGML_DEFAULT_N_THREADS  4
#define GGML_DEFAULT_GRAPH_SIZE 2048

#if UINTPTR_MAX == 0xFFFFFFFF
    #define GGML_MEM_ALIGN 4
#elif defined(__EMSCRIPTEN__)
// emscripten uses max_align_t == 8, so we need GGML_MEM_ALIGN == 8 for 64-bit wasm.
// (for 32-bit wasm, the first conditional is true and GGML_MEM_ALIGN stays 4.)
// ref: https://github.com/ggml-org/llama.cpp/pull/18628
    #define GGML_MEM_ALIGN 8
#else
    #define GGML_MEM_ALIGN 16
#endif

#define GGML_EXIT_SUCCESS 0
#define GGML_EXIT_ABORTED 1

// TODO: convert to enum https://github.com/ggml-org/llama.cpp/pull/16187#discussion_r2388538726
#define GGML_ROPE_TYPE_NORMAL 0
#define GGML_ROPE_TYPE_NEOX   2
#define GGML_ROPE_TYPE_MROPE  8
#define GGML_ROPE_TYPE_VISION 24
#define GGML_ROPE_TYPE_IMROPE 40 // binary: 101000

#define GGML_MROPE_SECTIONS   4

#define GGML_UNUSED(x) (void)(x)
#ifdef __CUDACC__
template<typename... Args>
__host__ __device__ constexpr inline void ggml_unused_vars_impl(Args&&...) noexcept {}
#define GGML_UNUSED_VARS(...) ggml_unused_vars_impl(__VA_ARGS__)
#else
#define GGML_UNUSED_VARS(...) do { (void)sizeof((__VA_ARGS__, 0)); } while(0)
#endif // __CUDACC__

#define GGML_PAD(x, n) (((x) + (n) - 1) & ~((n) - 1))

#ifndef NDEBUG
#   define GGML_UNREACHABLE() do { fprintf(stderr, "statement should be unreachable\n"); abort(); } while(0)
#elif defined(__GNUC__)
#   define GGML_UNREACHABLE() __builtin_unreachable()
#elif defined(_MSC_VER)
#   define GGML_UNREACHABLE() __assume(0)
#else
#   define GGML_UNREACHABLE() ((void) 0)
#endif

#ifdef __cplusplus
#   define GGML_NORETURN [[noreturn]]
#elif defined(_MSC_VER)
#   define GGML_NORETURN __declspec(noreturn)
#else
#   define GGML_NORETURN _Noreturn
#endif

#define GGML_ABORT(...) ggml_abort(__FILE__, __LINE__, __VA_ARGS__)
#define GGML_ASSERT(x) if (!(x)) GGML_ABORT("GGML_ASSERT(%s) failed", #x)

// used to copy the number of elements and stride in bytes of tensors into local variables.
// main purpose is to reduce code duplication and improve readability.
//
// example:
//
//    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
//    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb);
//
#define GGML_TENSOR_LOCALS_1(type, prefix, pointer, array) \
    const type prefix##0 = (pointer) ? (pointer)->array[0] : 0; \
    GGML_UNUSED(prefix##0);
#define GGML_TENSOR_LOCALS_2(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_1    (type, prefix, pointer, array) \
    const type prefix##1 = (pointer) ? (pointer)->array[1] : 0; \
    GGML_UNUSED(prefix##1);
#define GGML_TENSOR_LOCALS_3(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_2    (type, prefix, pointer, array) \
    const type prefix##2 = (pointer) ? (pointer)->array[2] : 0; \
    GGML_UNUSED(prefix##2);
#define GGML_TENSOR_LOCALS(type, prefix, pointer, array) \
    GGML_TENSOR_LOCALS_3  (type, prefix, pointer, array) \
    const type prefix##3 = (pointer) ? (pointer)->array[3] : 0; \
    GGML_UNUSED(prefix##3);

#define GGML_TENSOR_UNARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_BINARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_TERNARY_OP_LOCALS \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne2, src2, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb2, src2, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne,  dst,  ne) \
    GGML_TENSOR_LOCALS(size_t,  nb,  dst,  nb)

#define GGML_TENSOR_BINARY_OP_LOCALS01 \
    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb0, src0, nb) \
    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne) \
    GGML_TENSOR_LOCALS(size_t,  nb1, src1, nb)

#ifdef  __cplusplus
extern "C" {
#endif

    // Function type used in fatal error callbacks
    typedef void (*ggml_abort_callback_t)(const char * error_message);

    // Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
    // Returns the old callback for chaining
    GGML_API ggml_abort_callback_t ggml_set_abort_callback(ggml_abort_callback_t callback);

    GGML_NORETURN GGML_ATTRIBUTE_FORMAT(3, 4)
    GGML_API void ggml_abort(const char * file, int line, const char * fmt, ...);

    enum ggml_status {
        GGML_STATUS_ALLOC_FAILED = -2,
        GGML_STATUS_FAILED = -1,
        GGML_STATUS_SUCCESS = 0,
        GGML_STATUS_ABORTED = 1,
    };

    // get ggml_status name string
    GGML_API const char * ggml_status_to_string(enum ggml_status status);

    // ieee 754-2008 half-precision float16
    // todo: make this not an integral type
    typedef uint16_t ggml_fp16_t;
    GGML_API float       ggml_fp16_to_fp32(ggml_fp16_t);
    GGML_API ggml_fp16_t ggml_fp32_to_fp16(float);
    GGML_API void        ggml_fp16_to_fp32_row(const ggml_fp16_t *, float *, int64_t);
    GGML_API void        ggml_fp32_to_fp16_row(const float *, ggml_fp16_t *, int64_t);

    // google brain half-precision bfloat16
    typedef struct { uint16_t bits; } ggml_bf16_t;
    GGML_API ggml_bf16_t ggml_fp32_to_bf16(float);
    GGML_API float       ggml_bf16_to_fp32(ggml_bf16_t);  // consider just doing << 16
    GGML_API void        ggml_bf16_to_fp32_row(const ggml_bf16_t *, float *, int64_t);
    GGML_API void        ggml_fp32_to_bf16_row_ref(const float *, ggml_bf16_t *, int64_t);
    GGML_API void        ggml_fp32_to_bf16_row(const float *, ggml_bf16_t *, int64_t);

    typedef struct { uint8_t bits; } ggml_fp8_e4m3_t;

    struct ggml_object;
    struct ggml_context;
    struct ggml_cgraph;

    // note: always add types at the end of the enum to keep backward compatibility
    enum ggml_type {
        GGML_TYPE_F32     = 0,
        GGML_TYPE_F16     = 1,
        GGML_TYPE_Q4_0    = 2,
        GGML_TYPE_Q4_1    = 3,
        // GGML_TYPE_Q4_2 = 4, support has been removed
        // GGML_TYPE_Q4_3 = 5, support has been removed
        GGML_TYPE_Q5_0    = 6,
        GGML_TYPE_Q5_1    = 7,
        GGML_TYPE_Q8_0    = 8,
        GGML_TYPE_Q8_1    = 9,
        GGML_TYPE_Q2_K    = 10,
        GGML_TYPE_Q3_K    = 11,
        GGML_TYPE_Q4_K    = 12,
        GGML_TYPE_Q5_K    = 13,
        GGML_TYPE_Q6_K    = 14,
        GGML_TYPE_Q8_K    = 15,
        GGML_TYPE_IQ2_XXS = 16,
        GGML_TYPE_IQ2_XS  = 17,
        GGML_TYPE_IQ3_XXS = 18,
        GGML_TYPE_IQ1_S   = 19,
        GGML_TYPE_IQ4_NL  = 20,
        GGML_TYPE_IQ3_S   = 21,
        GGML_TYPE_IQ2_S   = 22,
        GGML_TYPE_IQ4_XS  = 23,
        GGML_TYPE_I8      = 24,
        GGML_TYPE_I16     = 25,
        GGML_TYPE_I32     = 26,
        GGML_TYPE_I64     = 27,
        GGML_TYPE_F64     = 28,
        GGML_TYPE_IQ1_M   = 29,
        GGML_TYPE_BF16    = 30,
        // GGML_TYPE_Q4_0_4_4 = 31, support has been removed from gguf files
        // GGML_TYPE_Q4_0_4_8 = 32,
        // GGML_TYPE_Q4_0_8_8 = 33,
        GGML_TYPE_TQ1_0   = 34,
        GGML_TYPE_TQ2_0   = 35,
        // GGML_TYPE_IQ4_NL_4_4 = 36,
        // GGML_TYPE_IQ4_NL_4_8 = 37,
        // GGML_TYPE_IQ4_NL_8_8 = 38,
        GGML_TYPE_MXFP4   = 39, // MXFP4 (1 block)
        GGML_TYPE_NVFP4   = 40, // NVFP4 (4 blocks, E4M3 scale)
        GGML_TYPE_Q1_0    = 41,
        GGML_TYPE_Q2_0    = 42,
        GGML_TYPE_TURBO2_0 = 43, // TurboQuant 2-bit KV cache: WHT + 2-bit PolarQuant (runtime-only KV type)
        GGML_TYPE_TURBO3_0 = 44, // TurboQuant 3-bit KV cache: WHT + 3-bit PolarQuant (runtime-only KV type)
        GGML_TYPE_TQ3_1S  = 45, // TurboQuant 3-bit weight: WHT-rotated 8-level Lloyd-Max, block_size=32
        GGML_TYPE_TQ4_1S  = 46, // TurboQuant 4-bit weight: WHT-rotated 16-level Lloyd-Max, block_size=32
        GGML_TYPE_TURBO4_0 = 47, // TurboQuant 4-bit KV cache: WHT + 4-bit PolarQuant (runtime-only KV type)
        GGML_TYPE_Q8_CR   = 48, // Q8_0 blocks of a ConvRot-rotated tensor
        GGML_TYPE_Q5_CR   = 49, // Q5_0 blocks of a ConvRot-rotated tensor
        GGML_TYPE_Q6_CR   = 50, // Q6_K blocks of a ConvRot-rotated tensor
        // EXL3 (exllamav3) trellis-coded weights, b bits/weight. Block = one 16x16 tile (256 weights, 32*b bytes).
        // NOT row-addressable: the bytes of a [K, N] tensor are the native exllamav3 trellis order
        // [K/16][N/16][16*b] int16 (k-tile major), so to_float/from_float are NULL and only whole-tensor
        // mul_mat paths exist (ggml_exl3_dequantize_row_group). Side vectors .suh/.svh and the 128-block
        // Hadamard are applied by the graph (see llama build_lora_mm).
        GGML_TYPE_EXL3_2  = 51,
        GGML_TYPE_EXL3_3  = 52,
        GGML_TYPE_EXL3_4  = 53,
        GGML_TYPE_EXL3_5  = 54,
        GGML_TYPE_EXL3_6  = 55,
        GGML_TYPE_EXL3_7  = 56,
        GGML_TYPE_EXL3_8  = 57,
        GGML_TYPE_TQ6_0   = 58, // TurboQuant 6-bit KV cache: WHT + 6-bit PolarQuant (runtime-only KV type)
        GGML_TYPE_TQ5_0   = 59, // TurboQuant 5-bit KV cache: WHT + 5-bit PolarQuant (runtime-only KV type)
        // AI+ tile layout (AITk, k = 2/3/4; ggml/src/ggml-ait.h): the 1MAD 16-bit trellis in IMMA-fragment tiles of
        // 32 rows x 8 K, chunks of 32 rows x 512 K = [2048k trellis bytes][16 fp16 row scales][16 fp16 col scales],
        // model w' = level * rs[row][K/1024] * cs[K] / 64 in the AI+ H256 rotated basis. blck 512, 64k + 2 bytes per row
        // and 512 K (k + 0.03125 bpw). Whole-tensor type (to_float NULL): M % 32 == 0, M >= 1024, K % 1024 == 0, CUDA only.
        GGML_TYPE_AIT2    = 110,
        GGML_TYPE_AIT3    = 111,
        GGML_TYPE_AIT4    = 112,
        // AIT2P: AIT2 bytes (k = 2) with the pair-table level map (20-bit window per weight pair -> 1024 x 2 int8 table)
        GGML_TYPE_AIT2P   = 113,
        // AI+ unit layout (AITk_U, k = 2..5): 16 rows x 128 K units = [fp16 d[16]][16 tiles of 16k bytes], 32 + 256k bytes
        // per unit (k + 0.125 bpw), any K % 128 == 0 (expert stacks too), H256 rotation when K % 256 == 0 else H128.
        // Decoder constants by rate: 0xC3CCD12D (k = 2), 0x87D8D12D (k = 3), 0xAA73876B (k = 4 / 5).
        GGML_TYPE_AIT5_U  = 114,
        GGML_TYPE_AIT2_U  = 115,
        GGML_TYPE_AIT3_U  = 116,
        GGML_TYPE_AIT4_U  = 117,
        GGML_TYPE_AIT2P_U = 121, // AIT2_U bytes and units, AIT2P pair-table level map (ggml-ai4.h)
        // Fractional computed pair: 5 bits per two weights + fp16/128 scale = 2.625 bpw.
        // Whole-tensor 16-row units; CUDA dense matmul only. No row-wise embedding lookup.
        GGML_TYPE_AIF25_U = 118,
        // AITk_U2 (k = 2/3/4), expert unit layout v2: same 128-weight tiles, constants and level rule as AITk_U, but ONE fp16
        // scale per row per 640 K (block = 16 rows x 640 K = [16 fp16 scales][5 chunks x 16 tiles x 16k bytes], 80k + 2 bytes
        // per row and block, k + 0.025 bpw instead of k + 0.125). K % 640 == 0 (Flash-Next experts 2560 / 640). k = 2/3 are
        // ggml_ai4_is_unit types with CUDA kernels; k = 4 (124) has the dense MUL_MAT kernels (ggml_ai4_rate 4) and no expert-bank table.
        GGML_TYPE_AIT2_U2 = 122,
        GGML_TYPE_AIT3_U2 = 123,
        GGML_TYPE_AIT4_U2 = 124,
        // Five 640-byte pair-stream chunks share 16 FP16 row scales: 3232 bytes per 16x640 block.
        GGML_TYPE_AIF25_U2 = 125,
        // Alternating 3/4-bit pairs, one FP16 row scale per 512 columns: 1.78125 bpw.
        GGML_TYPE_AIF175_U2 = 126,
        // AIF25_U2 with one FP16 row scale per 512 columns: four 640-byte pair-stream chunks share 16 row scales,
        // 2592 bytes per 16x512 block (2.53125 bpw). For matrix widths that divide by 512 but not by 640.
        GGML_TYPE_AIF25_U2_512 = 127,
        // AITk_U2 (k = 2/3/4) with one fp16 row scale per 512 K: block = 16 rows x 512 K = [16 fp16 scales][4 chunks x 16 tiles x 16k bytes],
        // 64k + 2 bytes per row and block, k + 0.03125 bpw. Same tiles, constants and level rule as AITk_U2. For matrix widths that
        // divide by 512 (both dense MUL_MAT and 3D MoE MUL_MAT_ID).
        GGML_TYPE_AIT2_U2_512 = 128,
        GGML_TYPE_AIT3_U2_512 = 129,
        GGML_TYPE_AIT4_U2_512 = 130, // the 4-bit sibling: 258 bytes per row and block, 4.03125 bpw
        // AI6.5NL (Base-45 sign-magnitude paired non-linear INT8, SPAN=128): 16 rows x 128 K units = [fp16 d[16]][words[2][13][16]],
        // 1,696 bytes per unit (106 bytes/row equiv, 6.625 bpw), universal K % 128 == 0, H256 rotation when K % 256 == 0 else H128.
        GGML_TYPE_AI65NL = 131,
        // AIT5V_U2_512 (Ampere-native 5.0-bit coarse+fine vernier trellis, L=32, V=4, IH4 + 3-bit planar fine, sc=3, delta=8):
        // 16 rows x 512 K blocks = [fp16 d[16]][2 x (16x256 ring: 1024 B coarse + 1536 B fine)] = 5,152 bytes (322 B/row, 5.03125 bpw), K % 512 == 0, H256.
        GGML_TYPE_AIT5V_U2_512 = 132,
        // AIT4V_U2_512 (4.0-bit coarse+fine vernier trellis, same coarse ring as AIT5V_U2_512 with 2-bit planar fine, sc=3, delta=16):
        // 16 rows x 512 K blocks = [fp16 d[16]][2048 B coarse][2048 B fine] = 4,128 bytes (258 B/row, 4.03125 bpw), K % 512 == 0, H256.
        GGML_TYPE_AIT4V_U2_512 = 133,
        // Next-gen Vernier low-bit formats (ggml-aitvl.h, K % 256 == 0, M % 16 == 0, H256, per-16-row slab):
        GGML_TYPE_AIT2V  = 134, // 2.002 bpw linear row-stream IH4_ROT_0C (row_size = K/4 + 6 B)
        GGML_TYPE_AIT25V = 135, // 2.508 bpw tail-biting V=2,k=5 IH4 trellis, R=512/256, L=16 (row_size = 5K/16 + ceil(K/2048)*2 B)
        GGML_TYPE_AIT3V  = 136, // 3.001 bpw 2+1 Vernier IH4 + 1b planar fine, R=512/256 (row_size = 3K/8 + 2 B)
        GGML_TYPE_AIT35V  = 137, // 3.502 bpw exact V=2,k=7 IH4_4b trellis, R=512/256, L=18 (row_size = 7K/16 + 4 B)
        GGML_TYPE_AIT175V = 138, // 1.752 bpw linear-stream IH3_4BIT_D16 (gen_id=0, L=20, row_size = 7K/32 + 6 B)
        GGML_TYPE_AIT3V2  = 139, // 3.001 bpw unified V=1,k=3 full-range u8 [0..252] trellis, R=512/256, L=18 (row_size = 3K/8 + 2 B)
        GGML_TYPE_AIT35V2 = 140, // 3.502 bpw exact V=2,k=7 IH8 [0..120] trellis, R=512/256, L=20 (row_size = 7K/16 + 4 B)
        GGML_TYPE_AIT25V2 = 141, // 2.502 bpw tail-biting V=2,k=5 IH4_ALT trellis, R=512/256, L=20 (row_size = 5K/16 + 4 B)
        GGML_TYPE_PQ2_0   = 142, // Prism group-128 ternary weights
        GGML_TYPE_PTQ1_0  = 143, // Prism packed group-128 ternary weights
        GGML_TYPE_AIT1V     = 144, // LEGACY/RETIRED: may hold IH4_ROT_0C [0..60] or pre-split TRI-2B (refused on load; re-encode as AIT1V_T2B = 145)
        GGML_TYPE_AIT1V_T2B = 145, // 1.004 bpw tail-biting V=4,k=4 TRI-2B (sum of two u8 bytes, [0..510], centre 255.0) trellis, R=512/256, L=18 (row_size = K/8 + 2 B)
        // FP8 E4M3 weights/KV (upstream ggml 68d20b884 uses 43, which is our TURBO2_0 - local ID 60 here;
        // an unstamped upstream F8_E4M3 GGUF has 43 on disk and is read as this type, see gguf.cpp [TYPEMAP])
        GGML_TYPE_F8_E4M3 = 60,
        // Native safetensors EXL3 (exllamav3) trellis-coded weights (n-tile-major 16x16 tiles,
        // F16 svh/suh side vectors, ported from spiritbuun/buun-llama-cpp, MIT License).
        // Slots 61..102 coexist cleanly with GGUF-native k-tile-major EXL3_2..8 (51..57).
        GGML_TYPE_EXL3B_1 = 61,
        GGML_TYPE_EXL3B_2 = 62,
        GGML_TYPE_EXL3B_3 = 63,
        GGML_TYPE_EXL3B_4 = 64,
        GGML_TYPE_EXL3B_5 = 65,
        GGML_TYPE_EXL3B_6 = 66,
        GGML_TYPE_EXL3B_7 = 67,
        GGML_TYPE_EXL3B_8 = 68,
        // same tiles with the "mcg" codebook (exllamav3 < 0.0.x checkpoints) ...
        GGML_TYPE_EXL3M_1 = 69,
        GGML_TYPE_EXL3M_2 = 70,
        GGML_TYPE_EXL3M_3 = 71,
        GGML_TYPE_EXL3M_4 = 72,
        GGML_TYPE_EXL3M_5 = 73,
        GGML_TYPE_EXL3M_6 = 74,
        GGML_TYPE_EXL3M_7 = 75,
        GGML_TYPE_EXL3M_8 = 76,
        // ... and the original "3inst" codebook
        GGML_TYPE_EXL3T_1 = 77,
        GGML_TYPE_EXL3T_2 = 78,
        GGML_TYPE_EXL3T_3 = 79,
        GGML_TYPE_EXL3T_4 = 80,
        GGML_TYPE_EXL3T_5 = 81,
        GGML_TYPE_EXL3T_6 = 82,
        GGML_TYPE_EXL3T_7 = 83,
        GGML_TYPE_EXL3T_8 = 84,
        // mul1 half-integer EXL3 rates (MASK=0xAAAA): 2.5 bpw (80 B/tile), 3.5 bpw (112 B/tile)
        GGML_TYPE_EXL3_2_5 = 85,
        GGML_TYPE_EXL3_3_5 = 86,
        // mixed-K mul1 EXL3 expert stack: 1D byte buffer starting with 128-byte-aligned
        // ggml_exl3_mix_header + entries[n_expert] followed by tightly packed expert tiles
        GGML_TYPE_EXL3_MIX = 87,
        // exllamav3 n-gram embedding rows (exl3_ngram_trellis): 160-element rows, K bits each,
        // fp16 row scale in word 0 (rows are independent, so the CPU can gather them)
        GGML_TYPE_EXL3N_2 = 88,
        GGML_TYPE_EXL3N_3 = 89,
        GGML_TYPE_EXL3N_4 = 90,
        GGML_TYPE_EXL3N_5 = 91,
        GGML_TYPE_EXL3N_6 = 92,
        GGML_TYPE_EXL3N_7 = 93,
        GGML_TYPE_EXL3N_8 = 94,
        // exllamav3 n-gram embedding rows for 128-wide heads (Qwen4-35B PLE)
        GGML_TYPE_EXL3N128_2 = 95,
        GGML_TYPE_EXL3N128_3 = 96,
        GGML_TYPE_EXL3N128_4 = 97,
        GGML_TYPE_EXL3N128_5 = 98,
        GGML_TYPE_EXL3N128_6 = 99,
        GGML_TYPE_EXL3N128_7 = 100,
        GGML_TYPE_EXL3N128_8 = 101,
        // OCP MX E8M0 power-of-two scale (2^(x-127)), one byte per element
        GGML_TYPE_F8_E8M0 = 102,
        // ---- GGML_TYPE_*_TEST range (150..159): test integration branch only ----
        // Placeholder numbers for formats that are still being refined. They are NOT assigned format numbers: the final
        // numbers are decided at release, and files written with a TEST number are for tests only (they may stop loading).
        // 150 (AI6.5NL-s32i4 test layout) is retired: AI6.5NL is the approved v8 layout, type 131 above.
        GGML_TYPE_AI8H_TEST   = 151, // Hadamard-rotated 8-bit integer with 4-bit /32 sub-scales (SPAN=128, 16-row slabs, 8.250 bpw)
        GGML_TYPE_AI8H        = GGML_TYPE_AI8H_TEST,
        GGML_TYPE_S4G64_TEST  = 152, // Native signed INT4 tensor-core format (SPAN=64, D*H64 rotation, 16-row slabs, 4.250 bpw)
        GGML_TYPE_S4G64       = GGML_TYPE_S4G64_TEST,
        // AIF25_V3 (IH3-4b, zero-SMEM zero-table packed 4-way SIMD Irwin-Hall 2.5-bit):
        GGML_TYPE_AIF25_V3     = 155, // SPAN=256 (H256), 1,312 B per 16x256 slab (82 B/row, 2.5625 bpw), K % 256 == 0
        GGML_TYPE_AIF25_V3_128 = 156, // SPAN=128 (H128),   672 B per 16x128 slab (42 B/row, 2.6250 bpw), K % 128 == 0
        // AIF35_V3 (IH4-4b, zero-SMEM zero-table packed 4-way SIMD Irwin-Hall 3.5-bit, 7 bits/pair):
        GGML_TYPE_AIF35_V3     = 157, // SPAN=256 (H256), 1,824 B per 16x256 slab (114 B/row, 3.5625 bpw), K % 256 == 0
        GGML_TYPE_AIF35_V3_128 = 158, // SPAN=128 (H128),   928 B per 16x128 slab ( 58 B/row, 3.6250 bpw), K % 128 == 0
        // [TYPEMAP] NVIDIA PRQ weights: upstream (proposed) IDs 44..49, which are ours here. Recognised only, so that a
        // PRQ file is refused by name: no to_float, from_float, vec_dot or backend support.
        GGML_TYPE_PRQ2     = 160,
        GGML_TYPE_PRQ2_G32 = 161,
        GGML_TYPE_PRQ2_G16 = 162,
        GGML_TYPE_PRQ1     = 163,
        GGML_TYPE_PRQ3     = 164,
        GGML_TYPE_PRQ3_G16 = 165,
        // FITQ 2.0 (ggml/src/ggml-fitq.h): self-describing blobs, ne = {K, N, n_experts, units of 256 bytes}
        GGML_TYPE_FITQ      = 166, // matrix (MUL_MAT / MUL_MAT_ID)
        GGML_TYPE_FITQ_ROWS = 167, // row lookup table (GET_ROWS)
        GGML_TYPE_COUNT        = 168,
    };

    // [TAG_GGML_PREC]
    // this enum is used to declare the allowed numerical precision/data-types types that can be used during the compute of an op
    // the declared types can be:
    //  - result accumulation type
    //  - source tensor data representation type
    //  - etc.
    // the precision parameters are stored as ggml_tensor.op_params to the respective ops
    enum ggml_prec {
        GGML_PREC_UNDEFINED = 0,
        GGML_PREC_F32       = 10,
        GGML_PREC_BF16      = 15,
        GGML_PREC_F16       = 20,
        GGML_PREC_Q8        = 30,
        GGML_PREC_Q4        = 40,
    };

    // op hint
    enum ggml_op_hint {
        GGML_HINT_NONE             = 0,
        GGML_HINT_SRC0_IS_HADAMARD = 1,
    };

    // model file types
    // [DEPRECATED] will be removed in v2 [TAG_GGML_VERSION_MAJOR_UPDATE]
    enum ggml_ftype {
        GGML_FTYPE_UNKNOWN        = -1,
        GGML_FTYPE_ALL_F32        = 0,
        GGML_FTYPE_MOSTLY_F16     = 1,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_0    = 2,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_1    = 3,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_1_SOME_F16 = 4, // tok_embeddings.weight and output.weight are F16
        GGML_FTYPE_MOSTLY_Q8_0    = 7,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_0    = 8,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_1    = 9,  // except 1d tensors
        GGML_FTYPE_MOSTLY_Q2_K    = 10, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q3_K    = 11, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q4_K    = 12, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_K    = 13, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q6_K    = 14, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_XXS = 15, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_XS  = 16, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ3_XXS = 17, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ1_S   = 18, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ4_NL  = 19, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ3_S   = 20, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ2_S   = 21, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ4_XS  = 22, // except 1d tensors
        GGML_FTYPE_MOSTLY_IQ1_M   = 23, // except 1d tensors
        GGML_FTYPE_MOSTLY_BF16    = 24, // except 1d tensors
        GGML_FTYPE_MOSTLY_MXFP4   = 25, // except 1d tensors
        GGML_FTYPE_MOSTLY_NVFP4   = 26, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q1_0    = 27, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q2_0    = 28, // except 1d tensors
        GGML_FTYPE_MOSTLY_PQ2_0  = 128, // except 1d tensors
        GGML_FTYPE_MOSTLY_PTQ1_0 = 129, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q8_CR   = 29, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q5_CR   = 30, // except 1d tensors
        GGML_FTYPE_MOSTLY_Q6_CR   = 31, // except 1d tensors
        GGML_FTYPE_MOSTLY_F8_E4M3  = 32, // except 1d tensors (upstream uses 29 = our Q8_CR)
        GGML_FTYPE_MOSTLY_AI8H     = 33, // except 1d tensors (Hadamard-rotated 8-bit slabs)
        GGML_FTYPE_MOSTLY_S4G64    = 34, // except 1d tensors (Signed INT4 group-64 rotated slabs)
        GGML_FTYPE_MOSTLY_AIF25_V3 = 59, // 2.5-bit zero-SMEM Irwin-Hall slabs (SPAN=256/128), except 1d/embd tensors
        GGML_FTYPE_MOSTLY_AIF35_V3 = 60, // 3.5-bit zero-SMEM Irwin-Hall slabs (SPAN=256/128), except 1d/embd tensors
    };

    // available tensor operations:
    // note: add new entries at the end of the enum. reorder (if needed) upon major version bumps [TAG_GGML_VERSION_MAJOR_UPDATE]
    enum ggml_op {
        GGML_OP_NONE = 0,

        GGML_OP_DUP,
        GGML_OP_ADD,
        GGML_OP_ADD_ID,
        GGML_OP_ACC,
        GGML_OP_SUB,
        GGML_OP_MUL,
        GGML_OP_DIV,
        GGML_OP_SQR,
        GGML_OP_SQRT,
        GGML_OP_LOG,
        GGML_OP_SIN,
        GGML_OP_COS,
        GGML_OP_SUM,
        GGML_OP_SUM_ROWS,
        GGML_OP_CUMSUM,
        GGML_OP_MEAN,
        GGML_OP_ARGMAX,
        GGML_OP_COUNT_EQUAL,
        GGML_OP_REPEAT,
        GGML_OP_REPEAT_BACK,
        GGML_OP_CONCAT,
        GGML_OP_SILU_BACK,
        GGML_OP_NORM, // normalize
        GGML_OP_RMS_NORM,
        GGML_OP_RMS_NORM_BACK,
        GGML_OP_GROUP_NORM,
        GGML_OP_L2_NORM,

        GGML_OP_MUL_MAT,
        GGML_OP_MUL_MAT_ID,
        GGML_OP_OUT_PROD,

        GGML_OP_SCALE,
        GGML_OP_SET,
        GGML_OP_CPY,
        GGML_OP_CONT,
        GGML_OP_RESHAPE,
        GGML_OP_VIEW,
        GGML_OP_PERMUTE,
        GGML_OP_TRANSPOSE,
        GGML_OP_GET_ROWS,
        GGML_OP_GET_ROWS_BACK,
        GGML_OP_SET_ROWS,
        GGML_OP_DIAG,
        GGML_OP_SOFT_MAX,
        GGML_OP_SOFT_MAX_BACK,
        GGML_OP_ROPE,
        GGML_OP_ROPE_BACK,
        GGML_OP_CLAMP,
        GGML_OP_CONV_TRANSPOSE_1D,
        GGML_OP_IM2COL,
        GGML_OP_IM2COL_BACK,
        GGML_OP_IM2COL_3D,
        GGML_OP_COL2IM_1D,
        GGML_OP_CONV_2D,
        GGML_OP_CONV_3D,
        GGML_OP_CONV_2D_DW,
        GGML_OP_CONV_TRANSPOSE_2D,
        GGML_OP_POOL_1D,
        GGML_OP_POOL_2D,
        GGML_OP_POOL_2D_BACK,
        GGML_OP_UPSCALE,
        GGML_OP_PAD,
        GGML_OP_PAD_REFLECT_1D,
        GGML_OP_ROLL,
        GGML_OP_ARANGE,
        GGML_OP_TIMESTEP_EMBEDDING,
        GGML_OP_ARGSORT,
        GGML_OP_TOP_K,
        GGML_OP_LEAKY_RELU,
        GGML_OP_TRI,
        GGML_OP_FILL,

        GGML_OP_FLASH_ATTN_EXT,
        GGML_OP_FLASH_ATTN_BACK,
        GGML_OP_SSM_CONV,
        GGML_OP_SSM_SCAN,
        GGML_OP_WIN_PART,
        GGML_OP_WIN_UNPART,
        GGML_OP_GET_REL_POS,
        GGML_OP_ADD_REL_POS,
        GGML_OP_RWKV_WKV6,
        GGML_OP_GATED_LINEAR_ATTN,
        GGML_OP_RWKV_WKV7,
        GGML_OP_SOLVE_TRI,
        GGML_OP_GATED_DELTA_NET,
        GGML_OP_TURBO_WHT,
        GGML_OP_LIGHTNING_INDEXER,
        GGML_OP_SJKVARN_SEAL,
        GGML_OP_DSV4_HC_COMB,
        GGML_OP_DSV4_HC_PRE,
        GGML_OP_DSV4_HC_POST,
        GGML_OP_DSV4_HC_DOWN,
        GGML_OP_DSV4_HC_UP,
        GGML_OP_TOP_K_MASK,
        GGML_OP_LSA_BLOCK_SELECT,
        GGML_OP_LSA_COMP_MERGE,
        GGML_OP_LSA_UNIT_LSE,
        GGML_OP_LSA_PREFETCH,
        GGML_OP_LSA_R2_MASS,
        GGML_OP_DEPTH_MIX,
        GGML_OP_LOOP_GATE,
        GGML_OP_QSA_POOL_UPDATE,
        GGML_OP_TOP_K_ROWS_PACKED,
        GGML_OP_QWEN4_ATTN_GATE_MUL,
        GGML_OP_QWEN4_MTP_COMB,
        GGML_OP_DFLASH2_CONV,

        GGML_OP_UNARY,

        GGML_OP_MAP_CUSTOM1,
        GGML_OP_MAP_CUSTOM2,
        GGML_OP_MAP_CUSTOM3,

        GGML_OP_CUSTOM,

        GGML_OP_CROSS_ENTROPY_LOSS,
        GGML_OP_CROSS_ENTROPY_LOSS_BACK,
        GGML_OP_OPT_STEP_ADAMW,
        GGML_OP_OPT_STEP_SGD,

        GGML_OP_GLU,

        GGML_OP_MOE_OG_SLOTS, // fork (ONEGRAPH): GPU-anchored MoE cache lookup, ggml-moe-onegraph.h
        GGML_OP_SLEEP,

        GGML_OP_SIGMOID_BACK,

        GGML_OP_GDP_NET, // appended last: existing op ids (sent as numbers over RPC) do not move

        GGML_OP_SPARSE_MQA, // appended last: existing op ids (sent as numbers over RPC) do not move

        GGML_OP_M5_RES, // [M5-RES] Mistral 5 Nano three-stream residual: write of one sublayer + read and RMS norm of the next

        GGML_OP_M5_MOE, // appended last: no existing opcode moves (RPC); GDP / ATTN / RES do the same, renumbered at merge

        GGML_OP_GUMBEL_SAMPLE, // [SAMPLER-SPLIT-GUMBEL] categorical sample per row via Gumbel-max, appended last (RPC ids do not move)

        GGML_OP_MUL_MAT_HILO,    // [HILO] row-split weight (.hi/.lo tiers + row_perm scatter), appended last (RPC ids do not move)
        GGML_OP_MUL_MAT_HILO_ID, // [HILO] routed-expert form of GGML_OP_MUL_MAT_HILO

        GGML_OP_COUNT,
    };

    enum ggml_unary_op {
        GGML_UNARY_OP_ABS,
        GGML_UNARY_OP_SGN,
        GGML_UNARY_OP_NEG,
        GGML_UNARY_OP_STEP,
        GGML_UNARY_OP_TANH,
        GGML_UNARY_OP_ELU,
        GGML_UNARY_OP_RELU,
        GGML_UNARY_OP_SIGMOID,
        GGML_UNARY_OP_GELU,
        GGML_UNARY_OP_GELU_QUICK,
        GGML_UNARY_OP_SILU,
        GGML_UNARY_OP_HARDSWISH,
        GGML_UNARY_OP_HARDSIGMOID,
        GGML_UNARY_OP_EXP,
        GGML_UNARY_OP_EXPM1,
        GGML_UNARY_OP_SOFTPLUS,
        GGML_UNARY_OP_GELU_ERF,
        GGML_UNARY_OP_XIELU,
        GGML_UNARY_OP_FLOOR,
        GGML_UNARY_OP_CEIL,
        GGML_UNARY_OP_ROUND,
        GGML_UNARY_OP_TRUNC,

        GGML_UNARY_OP_COUNT,
    };

    enum ggml_glu_op {
        GGML_GLU_OP_REGLU,
        GGML_GLU_OP_GEGLU,
        GGML_GLU_OP_SWIGLU,
        GGML_GLU_OP_SWIGLU_OAI,
        GGML_GLU_OP_GEGLU_ERF,
        GGML_GLU_OP_GEGLU_QUICK,
        GGML_GLU_OP_SWIGLU_CLAMP,

        GGML_GLU_OP_COUNT,
    };

    enum ggml_object_type {
        GGML_OBJECT_TYPE_TENSOR,
        GGML_OBJECT_TYPE_GRAPH,
        GGML_OBJECT_TYPE_WORK_BUFFER
    };

    enum ggml_log_level {
        GGML_LOG_LEVEL_NONE  = 0,
        GGML_LOG_LEVEL_DEBUG = 1,
        GGML_LOG_LEVEL_INFO  = 2,
        GGML_LOG_LEVEL_WARN  = 3,
        GGML_LOG_LEVEL_ERROR = 4,
        GGML_LOG_LEVEL_CONT  = 5, // continue previous log
    };

    // this tensor...
    enum ggml_tensor_flag {
        GGML_TENSOR_FLAG_INPUT   =  1, // ...is an input for the GGML compute graph
        GGML_TENSOR_FLAG_OUTPUT  =  2, // ...is an output for the GGML compute graph
        GGML_TENSOR_FLAG_PARAM   =  4, // ...contains trainable parameters
        GGML_TENSOR_FLAG_LOSS    =  8, // ...defines loss for numerical optimization (multiple loss tensors add up)
        GGML_TENSOR_FLAG_COMPUTE = 16, // ...must be computed
    };

    enum ggml_tri_type {
        GGML_TRI_TYPE_UPPER_DIAG = 0,
        GGML_TRI_TYPE_UPPER      = 1,
        GGML_TRI_TYPE_LOWER_DIAG = 2,
        GGML_TRI_TYPE_LOWER      = 3,
    };

    struct ggml_init_params {
        // memory pool
        size_t mem_size;   // bytes
        void * mem_buffer; // if NULL, memory will be allocated internally
        bool   no_alloc;   // don't allocate memory for the tensor data
    };

    // n-dimensional tensor
    struct ggml_tensor {
        enum ggml_type type;

        struct ggml_backend_buffer * buffer;

        int64_t ne[GGML_MAX_DIMS]; // number of elements
        size_t  nb[GGML_MAX_DIMS]; // stride in bytes:
                                   // nb[0] = ggml_type_size(type)
                                   // nb[1] = nb[0]   * (ne[0] / ggml_blck_size(type)) + padding
                                   // nb[i] = nb[i-1] * ne[i-1]

        // compute data
        enum ggml_op op;

        // op params - allocated as int32_t for alignment
        int32_t op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)];

        int32_t flags;

        struct ggml_tensor * src[GGML_MAX_SRC];

        // source tensor and offset for views
        struct ggml_tensor * view_src;
        size_t               view_offs;

        void * data;

        char name[GGML_MAX_NAME];

        void * extra; // extra things e.g. for ggml-cuda.cu

        char padding[8];
    };

    static const size_t GGML_TENSOR_SIZE = sizeof(struct ggml_tensor);

    typedef struct ggml_tensor * ggml_tensor_t;

    // Abort callback
    // If not NULL, called before ggml computation
    // If it returns true, the computation is aborted
    typedef bool (*ggml_abort_callback)(void * data);


    //
    // GUID
    //

    // GUID types
    typedef uint8_t ggml_guid[16];
    typedef ggml_guid * ggml_guid_t;

    GGML_API bool ggml_guid_matches(ggml_guid_t guid_a, ggml_guid_t guid_b);

    // misc

    GGML_API const char * ggml_version(void);
    GGML_API const char * ggml_commit(void);

    GGML_API void    ggml_time_init(void); // call this once at the beginning of the program
    GGML_API int64_t ggml_time_ms(void);
    GGML_API int64_t ggml_time_us(void);
    GGML_API int64_t ggml_cycles(void);
    GGML_API int64_t ggml_cycles_per_ms(void);

    // accepts a UTF-8 path, even on Windows
    GGML_API FILE *  ggml_fopen(const char * fname, const char * mode);

    GGML_API void    ggml_print_object (const struct ggml_object * obj);
    GGML_API void    ggml_print_objects(const struct ggml_context * ctx);

    GGML_API int64_t ggml_nelements (const struct ggml_tensor * tensor);
    GGML_API int64_t ggml_nrows     (const struct ggml_tensor * tensor);
    GGML_API size_t  ggml_nbytes    (const struct ggml_tensor * tensor);
    GGML_API size_t  ggml_nbytes_pad(const struct ggml_tensor * tensor); // same as ggml_nbytes() but padded to GGML_MEM_ALIGN

    GGML_API int64_t ggml_blck_size(enum ggml_type type);
    GGML_API size_t  ggml_type_size(enum ggml_type type);             // size in bytes for all elements in a block
    GGML_API size_t  ggml_row_size (enum ggml_type type, int64_t ne); // size in bytes for all elements in a row

    GGML_API const char * ggml_type_name(enum ggml_type type);
    GGML_API const char * ggml_op_name  (enum ggml_op   op);
    GGML_API const char * ggml_op_symbol(enum ggml_op   op);

    GGML_API const char * ggml_unary_op_name(enum ggml_unary_op op);
    GGML_API const char * ggml_glu_op_name(enum ggml_glu_op op);
    GGML_API const char * ggml_op_desc(const struct ggml_tensor * t); // unary or op name

    GGML_API size_t  ggml_element_size(const struct ggml_tensor * tensor);

    GGML_API bool    ggml_is_quantized(enum ggml_type type);
    // AI+ unit types (ggml-ai4.h): trellis rate k for GGML_TYPE_AIT2_U..AIT5_U, 0 otherwise. ggml_ai4_is_unit: the
    // unit-128 layout. ggml_ai4_layout: 1 = unit-128, -1 = not an AI+ unit type. ggml_ai4_trellis_mul /
    // ggml_ai4_scale_mul: the type's decoder constant and the encoder's scale-seed multiplier (0 for other types).
    GGML_API int      ggml_ai4_rate       (enum ggml_type type);
    // AI+ tile layout: trellis rate k for GGML_TYPE_AIT2..AIT4, 0 otherwise (ggml_ai4_rate is 0 for these types)
    GGML_API int      ggml_ait_rate       (enum ggml_type type);
    // AI+ level code: 0 = 1MAD (AIT2/3/4), 1 = pair table (AIT2P); -1 for non-AIT types
    GGML_API int      ggml_ait_code       (enum ggml_type type);
    GGML_API bool     ggml_ai4_is_unit    (enum ggml_type type);
    GGML_API int      ggml_ai4_layout     (enum ggml_type type);
    GGML_API uint32_t ggml_ai4_trellis_mul(enum ggml_type type);
    // AI+ unit level map: 0 = 1MAD (trellis_mul), 1 = AIT2P pair table (GGML_TYPE_AIT2P_U, trellis_mul 0), -1 = not a unit type
    GGML_API int      ggml_ai4_code       (enum ggml_type type);
    GGML_API float    ggml_ai4_scale_mul  (enum ggml_type type);
    // AITk_U2 expert layout v2: trellis rate k for GGML_TYPE_AIT2_U2..AIT4_U2, 0 otherwise (decoder constants = those of the AITk_U type)
    GGML_API int      ggml_ai4v2_rate     (enum ggml_type type);
    GGML_API uint32_t ggml_ai4v2_trellis_mul(enum ggml_type type);
    // 128-K chunks that share one row-scale header: 5 (640 K) for AITk_U2, 4 (512 K) for AITk_U2_512 (k = 2/3/4), 0 for every other type
    GGML_API int      ggml_ai4v2_chunks   (enum ggml_type type);

    GGML_API int     ggml_exl3_bits   (enum ggml_type type); // bits/weight for GGUF-native k-tile-major GGML_TYPE_EXL3_2..8, 0 otherwise

    // Native safetensors EXL3 (n-tile-major, mul1/mcg/3inst, fractional 2.5/3.5, EXL3_MIX, n-gram PLE)
    // Ported from spiritbuun/buun-llama-cpp (MIT License).
    #define GGML_EXL3_MIX_MAGIC 0x334C5845u // "EXL3"
    struct ggml_exl3_mix_header {
        uint32_t magic;
        uint32_t n_expert;
        uint32_t k;
        uint32_t n;
        // followed immediately by uint64_t entries[n_expert]:
        //   entry = (byte_offset << 8) | half_bits
        // where byte_offset is 128-byte aligned from buffer start and half_bits = 2*K.
    };
    static inline size_t ggml_exl3_mix_header_bytes(uint32_t n_expert) {
        const size_t raw = sizeof(struct ggml_exl3_mix_header) + (size_t) n_expert * sizeof(uint64_t);
        return (raw + 127u) & ~(size_t) 127u;
    }
    static inline bool ggml_type_is_exl3_mixed(enum ggml_type type) {
        return type == GGML_TYPE_EXL3_MIX;
    }
    static inline bool ggml_type_is_exl3_nt(enum ggml_type type) {
        return (type >= GGML_TYPE_EXL3B_1 && type <= GGML_TYPE_EXL3T_8) ||
               type == GGML_TYPE_EXL3_2_5 || type == GGML_TYPE_EXL3_3_5 ||
               type == GGML_TYPE_EXL3_MIX;
    }
    static inline int ggml_exl3_nt_half_bits(enum ggml_type type) {
        if (type == GGML_TYPE_EXL3_2_5) return 5;
        if (type == GGML_TYPE_EXL3_3_5) return 7;
        return (((int) type - (int) GGML_TYPE_EXL3B_1) % 8 + 1) * 2;
    }
    static inline int ggml_exl3_nt_bits(enum ggml_type type) {
        return ggml_exl3_nt_half_bits(type) / 2;
    }
    // 2 = mul1, 1 = mcg, 0 = 3inst
    static inline int ggml_exl3_nt_codebook(enum ggml_type type) {
        if (type == GGML_TYPE_EXL3_2_5 || type == GGML_TYPE_EXL3_3_5 || type == GGML_TYPE_EXL3_MIX) {
            return 2;
        }
        const int family = ((int) type - (int) GGML_TYPE_EXL3B_1) / 8;
        return family == 0 ? 2 : family == 1 ? 1 : 0;
    }
    static inline bool ggml_type_is_exl3_ngram(enum ggml_type type) {
        return (type >= GGML_TYPE_EXL3N_2 && type <= GGML_TYPE_EXL3N_8) ||
               (type >= GGML_TYPE_EXL3N128_2 && type <= GGML_TYPE_EXL3N128_8);
    }
    static inline int ggml_exl3_ngram_bits(enum ggml_type type) {
        if (type >= GGML_TYPE_EXL3N128_2 && type <= GGML_TYPE_EXL3N128_8) {
            return (int) type - (int) GGML_TYPE_EXL3N128_2 + 2;
        }
        return (int) type - (int) GGML_TYPE_EXL3N_2 + 2;
    }
    static inline enum ggml_type ggml_exl3_nt_type(int bits, int codebook) {
        const int family = codebook == 2 ? 0 : codebook == 1 ? 1 : 2;
        return (enum ggml_type) ((int) GGML_TYPE_EXL3B_1 + family * 8 + bits - 1);
    }
    static inline enum ggml_type ggml_exl3_nt_type_half_bits(int half_bits, int codebook) {
        if (half_bits == 5) return GGML_TYPE_EXL3_2_5;
        if (half_bits == 7) return GGML_TYPE_EXL3_3_5;
        return ggml_exl3_nt_type(half_bits / 2, codebook);
    }
    // EXL3 reference decode of trellis rows 16*g .. 16*g+15 of a [K, N] EXL3 tensor (bits 2..8) into y[16][K]
    // (row-major, y[col*K + k]); the rows stay in the trellis domain (suh/svh and both Hadamards not applied)
    GGML_API void    ggml_exl3_dequantize_row_group(const void * data, int64_t K, int64_t N, int bits, int64_t g, float * y);
    GGML_API bool    ggml_needs_scale(enum ggml_type type);

    static inline bool ggml_type_is_fitq(enum ggml_type type) {
        return type == GGML_TYPE_FITQ || type == GGML_TYPE_FITQ_ROWS;
    }

    static inline bool ggml_type_is_prq(enum ggml_type type) {
        return type >= GGML_TYPE_PRQ2 && type <= GGML_TYPE_PRQ3_G16;
    }

    // TODO: temporary until model loading of ggml examples is refactored
    GGML_API enum ggml_type ggml_ftype_to_ggml_type(enum ggml_ftype ftype);

    GGML_API bool ggml_is_transposed(const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_permuted  (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_empty     (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_view      (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_scalar    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_vector    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_matrix    (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_3d        (const struct ggml_tensor * tensor);
    GGML_API int  ggml_n_dims       (const struct ggml_tensor * tensor); // returns 1 for scalars

    // returns whether the tensor elements can be iterated over with a flattened index (no gaps, no permutation)
    GGML_API bool ggml_is_contiguous  (const struct ggml_tensor * tensor);
    GGML_API bool ggml_is_contiguous_0(const struct ggml_tensor * tensor); // same as ggml_is_contiguous()
    GGML_API bool ggml_is_contiguous_1(const struct ggml_tensor * tensor); // contiguous for dims >= 1
    GGML_API bool ggml_is_contiguous_2(const struct ggml_tensor * tensor); // contiguous for dims >= 2

    GGML_API bool ggml_is_contiguous_to_1(const struct ggml_tensor * tensor); // contiguous for dims < 1
    GGML_API bool ggml_is_contiguous_to_2(const struct ggml_tensor * tensor); // contiguous for dims < 2
    GGML_API bool ggml_is_contiguous_to_3(const struct ggml_tensor * tensor); // contiguous for dims < 3

    // returns whether the tensor elements are allocated as one contiguous block of memory (no gaps, but permutation ok)
    GGML_API bool ggml_is_contiguously_allocated(const struct ggml_tensor * tensor);

    // true for tensor that is stored in memory as CxWxHxN and has been permuted to WxHxCxN
    GGML_API bool ggml_is_contiguous_channels(const struct ggml_tensor * tensor);

    // true if the elements in dimension 0 are contiguous, or there is just 1 block of elements
    GGML_API bool ggml_is_contiguous_rows(const struct ggml_tensor * tensor);

    GGML_API bool ggml_are_same_shape (const struct ggml_tensor * t0, const struct ggml_tensor * t1);
    GGML_API bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1);

    GGML_API bool ggml_can_repeat(const struct ggml_tensor * t0, const struct ggml_tensor * t1);

    // use this to compute the memory overhead of a tensor
    GGML_API size_t ggml_tensor_overhead(void);

    GGML_API bool ggml_validate_row_data(enum ggml_type type, const void * data, size_t nbytes);

    // main

    GGML_API struct ggml_context * ggml_init (struct ggml_init_params params);
    GGML_API void                  ggml_reset(struct ggml_context * ctx);
    GGML_API void                  ggml_free (struct ggml_context * ctx);

    GGML_API size_t  ggml_used_mem(const struct ggml_context * ctx);

    GGML_API bool    ggml_get_no_alloc(struct ggml_context * ctx);
    GGML_API void    ggml_set_no_alloc(struct ggml_context * ctx, bool no_alloc);

    GGML_API void *  ggml_get_mem_buffer     (const struct ggml_context * ctx);
    GGML_API size_t  ggml_get_mem_size       (const struct ggml_context * ctx);
    GGML_API size_t  ggml_get_max_tensor_size(const struct ggml_context * ctx);

    GGML_API struct ggml_tensor * ggml_new_tensor(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int    n_dims,
            const int64_t *ne);

    GGML_API struct ggml_tensor * ggml_new_tensor_1d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0);

    GGML_API struct ggml_tensor * ggml_new_tensor_2d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1);

    GGML_API struct ggml_tensor * ggml_new_tensor_3d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2);

    GGML_API struct ggml_tensor * ggml_new_tensor_4d(
            struct ggml_context * ctx,
            enum   ggml_type type,
            int64_t ne0,
            int64_t ne1,
            int64_t ne2,
            int64_t ne3);

    GGML_API void * ggml_new_buffer(struct ggml_context * ctx, size_t nbytes);

    GGML_API struct ggml_tensor * ggml_dup_tensor (struct ggml_context * ctx, const struct ggml_tensor * src);
    GGML_API struct ggml_tensor * ggml_view_tensor(struct ggml_context * ctx, struct ggml_tensor * src);

    // Context tensor enumeration and lookup
    GGML_API struct ggml_tensor * ggml_get_first_tensor(const struct ggml_context * ctx);
    GGML_API struct ggml_tensor * ggml_get_next_tensor (const struct ggml_context * ctx, struct ggml_tensor * tensor);
    GGML_API struct ggml_tensor * ggml_get_tensor(struct ggml_context * ctx, const char * name);

    // Converts a flat index into coordinates
    GGML_API void ggml_unravel_index(const struct ggml_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3);

    GGML_API enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * tensor);
    GGML_API enum ggml_glu_op ggml_get_glu_op(const struct ggml_tensor * tensor);

    GGML_API void *  ggml_get_data    (const struct ggml_tensor * tensor);
    GGML_API float * ggml_get_data_f32(const struct ggml_tensor * tensor);

    GGML_API const char *         ggml_get_name   (const struct ggml_tensor * tensor);
    GGML_API struct ggml_tensor * ggml_set_name   (      struct ggml_tensor * tensor, const char * name);
    GGML_ATTRIBUTE_FORMAT(2, 3)
    GGML_API struct ggml_tensor * ggml_format_name(      struct ggml_tensor * tensor, const char * fmt, ...);

    // Tensor flags
    GGML_API void ggml_set_input(struct ggml_tensor * tensor);
    GGML_API void ggml_set_output(struct ggml_tensor * tensor);
    GGML_API void ggml_set_param(struct ggml_tensor * tensor);

    // [Q8TC-PT] weight role tag (bits 24..28 of tensor->flags; bits 29..30 are the CUDA Q8P flags). Set by the model
    // loader from the tensor kind of the graph (attention QKV / attention output / FFN), plus a bit for drafter-model
    // weights. Kernels may read it to pick a variant per role; 0 = untagged. Never changes the math by itself.
    enum ggml_weight_role {
        GGML_WEIGHT_ROLE_NONE     = 0,
        GGML_WEIGHT_ROLE_ATTN_QKV = 1, // q, k, v, qkv, gate, rel, sink and conv projections of attention
        GGML_WEIGHT_ROLE_ATTN_OUT = 2, // attention output projection
        GGML_WEIGHT_ROLE_FFN      = 3, // dense FFN and shared-expert gate / up / down
    };
#define GGML_WEIGHT_ROLE_SHIFT 24
#define GGML_WEIGHT_ROLE_MASK  (0xF << GGML_WEIGHT_ROLE_SHIFT)
#define GGML_WEIGHT_ROLE_DRAFT (1 << 28)   // the weight belongs to a drafter model (e.g. DSpark)
    static inline void ggml_set_weight_role(struct ggml_tensor * t, enum ggml_weight_role role, bool draft) {
        t->flags = (t->flags & ~(GGML_WEIGHT_ROLE_MASK | GGML_WEIGHT_ROLE_DRAFT)) |
                   (((int32_t) role << GGML_WEIGHT_ROLE_SHIFT) & GGML_WEIGHT_ROLE_MASK) | (draft ? GGML_WEIGHT_ROLE_DRAFT : 0);
    }
    static inline enum ggml_weight_role ggml_get_weight_role(const struct ggml_tensor * t) {
        return (enum ggml_weight_role) ((t->flags & GGML_WEIGHT_ROLE_MASK) >> GGML_WEIGHT_ROLE_SHIFT);
    }
    static inline bool ggml_weight_role_is_draft(const struct ggml_tensor * t) {
        return (t->flags & GGML_WEIGHT_ROLE_DRAFT) != 0;
    }
    GGML_API void ggml_set_loss(struct ggml_tensor * tensor);

    // (fork) set by a backend's graph_optimize on an intermediate whose only consumer computes it in the same launch
    // (e.g. a lightning indexer score matrix read only by its top-k): the graph allocator gives it no memory and its
    // data stays NULL. Never set on graph inputs, outputs or views.
#define GGML_TENSOR_FLAG_FUSED_ELIDED (1 << 19)

    // [NANO-CLIMB Unit B] Provenance marker (bit 20 of tensor->flags) set by the NemoChonk Nano loader
    // only when LLAMA_NANO_FUSE_TAIL=1 is active, gating the N=1 hyper-connection write_add and dual_rms_norm
    // CUDA matchers to verified Nano trunk weights (excludes Flash, MTP/draft models, and unmarked graphs).
#define GGML_TENSOR_FLAG_NANO_HC_TAIL (1 << 20)
    static inline void ggml_set_nano_hc_tail(struct ggml_tensor * t) {
        if (t != NULL) {
            t->flags |= GGML_TENSOR_FLAG_NANO_HC_TAIL;
        }
    }
    static inline bool ggml_is_nano_hc_tail(const struct ggml_tensor * t) {
        if (t == NULL) {
            return false;
        }
        bool has_nano  = false;
        bool has_draft = false;
        const struct ggml_tensor * root = NULL;
        const struct ggml_tensor * p    = t;
        for (int depth = 0; p != NULL && depth < 64; ++depth) {
            if ((p->flags & GGML_TENSOR_FLAG_NANO_HC_TAIL) != 0) {
                has_nano = true;
            }
            if (ggml_weight_role_is_draft(p)) {
                has_draft = true;
            }
            if (p->op == GGML_OP_NONE) {
                // A raw view has lost its logical parent, including any draft or compute ancestry.
                if (p->src[0] != NULL || p->view_src != NULL) {
                    return false;
                }
                root = p;
                break;
            }
            if (p->op == GGML_OP_VIEW || p->op == GGML_OP_RESHAPE ||
                    p->op == GGML_OP_PERMUTE || p->op == GGML_OP_TRANSPOSE) {
                if (p->src[0] == NULL || p->view_src == NULL || p->src[0] == p) {
                    return false;
                }
                p = p->src[0];
                continue;
            }
            return false;
        }
        if (root == NULL || root->op != GGML_OP_NONE || root->view_src != NULL) {
            return false;
        }
        if (t->view_src != NULL) {
            const struct ggml_tensor * sr = t->view_src;
            for (int depth = 0; sr != NULL && sr->view_src != NULL && depth < 64; ++depth) {
                if ((sr->flags & GGML_TENSOR_FLAG_NANO_HC_TAIL) != 0) {
                    has_nano = true;
                }
                if (ggml_weight_role_is_draft(sr)) {
                    has_draft = true;
                }
                if (sr->view_src == sr) {
                    return false;
                }
                sr = sr->view_src;
            }
            if (sr != root) {
                return false;
            }
        }
        return has_nano && !has_draft;
    }

    //
    // operations on tensors with backpropagation
    //

    GGML_API struct ggml_tensor * ggml_dup(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_dup_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_add(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_add_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_add_cast(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            enum   ggml_type      type);

    // dst[i0, i1, i2] = a[i0, i1, i2] + b[i0, ids[i1, i2]]
    // an id of -1 adds nothing: dst[i0, i1, i2] = a[i0, i1, i2]
    GGML_API struct ggml_tensor * ggml_add_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids);

    // dst = a
    // view(dst, nb1, nb2, nb3, offset) += b
    // return dst
    GGML_API struct ggml_tensor * ggml_acc(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_acc_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_sub(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_sub_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_mul(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_mul_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_div(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_div_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_sqr(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqr_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqrt(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sqrt_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_log(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_log_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_expm1(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_expm1_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_softplus(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_softplus_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sin(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sin_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cos_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // return scalar
    GGML_API struct ggml_tensor * ggml_sum(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // sums along rows, with input shape [a,b,c,d] return shape [1,b,c,d]
    GGML_API struct ggml_tensor * ggml_sum_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_cumsum(
        struct ggml_context * ctx,
        struct ggml_tensor  * a);

    // mean along rows
    GGML_API struct ggml_tensor * ggml_mean(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // argmax along rows
    // note: on ties the returned index is implementation-dependent
    GGML_API struct ggml_tensor * ggml_argmax(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // count number of equal elements in a and b
    GGML_API struct ggml_tensor * ggml_count_equal(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // if a is the same shape as b, and a is not parameter, return a
    // otherwise, return a new tensor: repeat(a) to fit in b
    GGML_API struct ggml_tensor * ggml_repeat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // repeat a to the specified shape
    GGML_API struct ggml_tensor * ggml_repeat_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
                       int64_t    ne0,
                       int64_t    ne1,
                       int64_t    ne2,
                       int64_t    ne3);

    // sums repetitions in a into shape of b
    GGML_API struct ggml_tensor * ggml_repeat_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b); // sum up values that are adjacent in dims > 0 instead of repeated with same stride

    // concat a and b along dim
    // used in stable-diffusion
    GGML_API struct ggml_tensor * ggml_concat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   dim);

    GGML_API struct ggml_tensor * ggml_abs(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_abs_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sgn(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sgn_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_neg(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_neg_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_step(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_step_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_tanh(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_tanh_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_elu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_elu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_relu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_leaky_relu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a, float negative_slope, bool inplace);

    GGML_API struct ggml_tensor * ggml_relu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sigmoid(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_sigmoid_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // GELU using erf (error function) when possible
    // some backends may fallback to approximation based on Abramowitz and Stegun formula
    GGML_API struct ggml_tensor * ggml_gelu_erf(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_erf_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_quick(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_gelu_quick_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_silu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_silu_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // a - dy
    // b - x
    GGML_API struct ggml_tensor * ggml_silu_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // a - dy
    // b - x
    GGML_API struct ggml_tensor * ggml_sigmoid_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // hardswish(x) = x * relu6(x + 3) / 6
    GGML_API struct ggml_tensor * ggml_hardswish(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // hardsigmoid(x) = relu6(x + 3) / 6
    GGML_API struct ggml_tensor * ggml_hardsigmoid(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_exp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_exp_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_floor(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_floor_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_ceil(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_ceil_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_round(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_round_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

     /**
     * Truncates the fractional part of each element in the tensor (towards zero).
     * For example: trunc(3.7) = 3.0, trunc(-2.9) = -2.0
     * Similar to std::trunc in C/C++.
     */

    GGML_API struct ggml_tensor * ggml_trunc(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_trunc_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);



    // xIELU activation function
    // x = x * (c_a(alpha_n) + c_b(alpha_p, beta) * sigmoid(beta * x)) + eps * (x > 0)
    // where c_a = softplus and c_b(a, b) = softplus(a) + b are constraining functions
    // that constrain the positive and negative source alpha values respectively
    GGML_API struct ggml_tensor * ggml_xielu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float alpha_n,
            float alpha_p,
            float beta,
            float eps);

    // gated linear unit ops
    // A: n columns, r rows,
    // result is n / 2 columns, r rows,
    // expects gate in second half of row, unless swapped is true
    GGML_API struct ggml_tensor * ggml_glu(
            struct ggml_context * ctx,
             struct ggml_tensor * a,
             enum ggml_glu_op     op,
             bool                 swapped);

    GGML_API struct ggml_tensor * ggml_reglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_reglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_swiglu(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_swiglu_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_erf(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_erf_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_quick(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    GGML_API struct ggml_tensor * ggml_geglu_quick_swapped(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // A: n columns, r rows,
    // B: n columns, r rows,
    GGML_API struct ggml_tensor * ggml_glu_split(
            struct ggml_context * ctx,
             struct ggml_tensor * a,
             struct ggml_tensor * b,
             enum ggml_glu_op     op);

    GGML_API struct ggml_tensor * ggml_reglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_swiglu_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_erf_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_geglu_quick_split(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    GGML_API struct ggml_tensor * ggml_swiglu_oai(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 alpha,
            float                 limit);

    GGML_API struct ggml_tensor * ggml_swiglu_clamp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 limit);

    // normalize along rows
    GGML_API struct ggml_tensor * ggml_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_rms_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_rms_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    // group normalize along ne0*ne1*n_groups
    // used in stable-diffusion
    GGML_API struct ggml_tensor * ggml_group_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   n_groups,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_group_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   n_groups,
            float                 eps);

    // l2 normalize along rows
    // used in rwkv v7
    GGML_API struct ggml_tensor * ggml_l2_norm(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    GGML_API struct ggml_tensor * ggml_l2_norm_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 eps);

    // a - x
    // b - dy
    GGML_API struct ggml_tensor * ggml_rms_norm_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 eps);

    // [TAG_GGML_PREC]
    // set the minimum required accumulator type for the implementation to use during the compute
    // for example:
    //  - GGML_PREC_F32  - requires accumulation of the results in F32
    //  - GGML_PREC_BF16 - can accumulate the results in BF16, F32
    //  - GGML_PREC_F16  - can accumulate the results in F16, F32
    //  - GGML_PREC_Q8   - not allowed
    //  - GGML_PREC_Q4   - not allowed
    //
    // return false on faliure
    GGML_API bool ggml_prec_set_acc(
            struct ggml_tensor * a,
            enum ggml_prec       prec);

    // [TAG_GGML_PREC]
    // set the smallest rank that the implementation can use to internally convert the src[idx] data to
    // ranks in decreasing order:
    //  - GGML_PREC_F32  - GGML_TYPE_F32
    //  - GGML_PREC_BF16 - GGML_TYPE_BF16
    //  - GGML_PREC_F16  - GGML_TYPE_F16,
    //  - GGML_PREC_Q8   - GGML_TYPE_Q8_0, GGML_TYPE_Q8_1, GGML_TYPE_Q8_K, etc.
    //  - GGML_PREC_Q4   - GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_K, GGML_TYPE_NVFP4, GGML_TYPE_MXFP4, etc.
    //
    // for example:
    //   - ggml_prec_set_src(a, GGML_PREC_Q8, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to GGML_TYPE_Q8_0
    //     - cannot quantize it down to GGML_TYPE_Q4_0 or GGML_TYPE_NVFP4
    //   - ggml_prec_set_src(a, GGML_PREC_Q4, 1):
    //     - allows the implementation to quantize F32, BF16, F16 data of src[1] down to 4-bit datatypes such as GGML_TYPE_Q4_K, GGML_TYPE_NVFP4 etc.
    //
    // return false on faliure
    GGML_API bool ggml_prec_set_src(
            struct ggml_tensor * a,
            enum ggml_prec       prec,
            int                  idx);

    // [TAG_GGML_PREC]
    // get the accumulator / src[idx] precision set by the functions above
    // return GGML_PREC_UNDEFINED when the op does not carry the requested precision
    GGML_API enum ggml_prec ggml_prec_get_acc(
            const struct ggml_tensor * a);

    GGML_API enum ggml_prec ggml_prec_get_src(
            const struct ggml_tensor * a,
            int                        idx);

    // A: k columns, n rows => [ne03, ne02, n, k]
    // B: k columns, m rows  (i.e. we transpose it internally) => [ne03 * x, ne02 * y, m, k]
    // result is n columns, m rows => [ne03 * x, ne02 * y, m, n]
    GGML_API struct ggml_tensor * ggml_mul_mat(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // matrix multiplication with optional quantization scales
    // scale_weight is F32, either a scalar or one value per output channel.
    // scale_activations is an optional F32 scalar, the quantization scale of b.
    // Divide b by the scale before quantization, then multiply the matmul result by the scale.
    GGML_API struct ggml_tensor * ggml_mul_mat_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * scale_weight,
            struct ggml_tensor  * scale_activations);

    // change the hint of a matrix multiplication
    GGML_API void ggml_mul_mat_set_hint(
            struct ggml_tensor * a,
            enum ggml_op_hint    hint);

    // indirect matrix multiplication
    // an id of -1 skips the slot and zeroes the matching row of the result
    GGML_API struct ggml_tensor * ggml_mul_mat_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * as,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids);

    // [HILO] row-split matrix multiplication: the rows of one logical weight stored as two tiers in their own types,
    // w_hi [K, M_hi, ne2, ne3] and w_lo [K, M_lo, ne2, ne3], plus row_perm I32 [M_hi + M_lo] mapping packed row p
    // (tier rows laid end to end) to logical output row row_perm[p] (-1: padding row, never written).
    // result: F32 [m_logical, x->ne[1], x->ne[2], x->ne[3]]; m_logical <= 0 means M_hi + M_lo
    // flags: GGML_HILO_FLAG_* (hints only, the result does not depend on them)
    #define GGML_HILO_FLAG_FP32_ACC 1
    #define GGML_HILO_FLAG_SORTED   2
    GGML_API struct ggml_tensor * ggml_mul_mat_hilo(
            struct ggml_context * ctx,
            struct ggml_tensor  * w_hi,
            struct ggml_tensor  * w_lo,
            struct ggml_tensor  * x,
            struct ggml_tensor  * row_perm,
            int32_t               m_logical,
            int32_t               flags);

    // [HILO] routed-expert form: w_hi [K, M_hi, E], w_lo [K, M_lo, E], x [K, ne1 (1 or n_used), T], ids I32 [n_used, T]
    // (< 0: the slot is skipped and its result rows are 0), row_perm I32 [M_hi + M_lo] (shared by all experts) or
    // [M_hi + M_lo, E] (one map per expert). result: F32 [m_logical, n_used, T]
    GGML_API struct ggml_tensor * ggml_mul_mat_hilo_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * w_hi,
            struct ggml_tensor  * w_lo,
            struct ggml_tensor  * x,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * row_perm,
            int32_t               m_logical,
            int32_t               flags);

    // indirect matrix multiplication with optional quantization scales
    // scale_weight: F32, [1], [n_as] or [n_out, n_as], selected by ids
    // scale_activations:  F32, [1] or [n_as], selected by ids
    GGML_API struct ggml_tensor * ggml_mul_mat_id_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * as,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * scale_weight,
            struct ggml_tensor  * scale_activations);

    // A: m columns, n rows,
    // B: p columns, n rows,
    // result is m columns, p rows
    GGML_API struct ggml_tensor * ggml_out_prod(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    //
    // operations on tensors without backpropagation
    //

    GGML_API struct ggml_tensor * ggml_scale(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 s);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_scale_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 s);

    // x = s * a + b
    GGML_API struct ggml_tensor * ggml_scale_bias(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b);

    GGML_API struct ggml_tensor * ggml_scale_bias_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b);

    // b -> view(a,offset,nb1,nb2,3), return modified a
    GGML_API struct ggml_tensor * ggml_set(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    GGML_API struct ggml_tensor * ggml_set_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                nb2,
            size_t                nb3,
            size_t                offset); // in bytes

    GGML_API struct ggml_tensor * ggml_set_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                offset); // in bytes

    GGML_API struct ggml_tensor * ggml_set_1d_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return modified a
    GGML_API struct ggml_tensor * ggml_set_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // b -> view(a,offset,nb1,nb2,3), return view(a)
    GGML_API struct ggml_tensor * ggml_set_2d_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            size_t                nb1,
            size_t                offset); // in bytes

    // a -> b, return view(b)
    GGML_API struct ggml_tensor * ggml_cpy(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // note: casting from f32 to i32 will discard the fractional part
    GGML_API struct ggml_tensor * ggml_cast(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum   ggml_type      type);

    // make contiguous
    GGML_API struct ggml_tensor * ggml_cont(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // make contiguous, with new shape
    GGML_API struct ggml_tensor * ggml_cont_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0);

    GGML_API struct ggml_tensor * ggml_cont_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    GGML_API struct ggml_tensor * ggml_cont_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    GGML_API struct ggml_tensor * ggml_cont_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // return view(a), b specifies the new shape
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0);

    GGML_API struct ggml_tensor * ggml_reshape_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1);

    // return view(a)
    // TODO: when we start computing gradient, make a copy instead of view
    GGML_API struct ggml_tensor * ggml_reshape_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2);

    GGML_API struct ggml_tensor * ggml_reshape_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3);

    // offset in bytes
    GGML_API struct ggml_tensor * ggml_view_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            size_t                nb1, // row stride in bytes
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_view_4d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            size_t                nb1, // row   stride in bytes
            size_t                nb2, // slice stride in bytes
            size_t                nb3,
            size_t                offset);

    GGML_API struct ggml_tensor * ggml_permute(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   axis0,
            int                   axis1,
            int                   axis2,
            int                   axis3);

    // alias for ggml_permute(ctx, a, 1, 0, 2, 3)
    GGML_API struct ggml_tensor * ggml_transpose(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // supports 4D a:
    // a     [n_embd, ne1, ne2, ne3]
    // b I32 [n_rows, ne2, ne3, 1]
    //
    // return [n_embd, n_rows, ne2, ne3]
    GGML_API struct ggml_tensor * ggml_get_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // data
            struct ggml_tensor  * b); // row indices

    GGML_API struct ggml_tensor * ggml_get_rows_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // gradients of ggml_get_rows result
            struct ggml_tensor  * b,  // row indices
            struct ggml_tensor  * c); // data for ggml_get_rows, only used for its shape

    // a TD  [n_embd, ne1,    ne2,    ne3]
    // b TS  [n_embd, n_rows, ne02,   ne03] | ne02 == ne2, ne03 == ne3
    // c I64 [n_rows, ne11,   ne12,   1]    | c[i] in [0, ne1)
    //
    // undefined behavior if destination rows overlap
    //
    // broadcast:
    //   ne2 % ne11 == 0
    //   ne3 % ne12 == 0
    //
    // return view(a)
    GGML_API struct ggml_tensor * ggml_set_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // destination
            struct ggml_tensor  * b,  // source
            struct ggml_tensor  * c); // row indices

    // SJ-KVaRN fused write rotation (llamAmpere #139, GGML_SJKVARN_FUSED_ROT): like ggml_set_rows_tq6_rotated,
    // but the op first applies the SJ-KVaRN rotation to every group of src elements, so the graph needs no
    // separate GGML_OP_TURBO_WHT on K/V. group 256 = plain orthonormal Sylvester H_256 (SJ-KVaRN body),
    // group 128 = the signed turbo WHT (turbo4 body). The stored bytes equal
    // ggml_set_rows_tq6_rotated(a, ggml_turbo_wht(b, 0, group, NULL), c). dst must be TQ6_0, src F32.
    // A f16 sink mirror (op_params 2/3) receives the rotated rows, as on the unfused path.
#define GGML_SET_ROWS_SJKVARN_ROT256 2
#define GGML_SET_ROWS_SJKVARN_ROT128 3
    GGML_API struct ggml_tensor * ggml_set_rows_sj_kvarn_rot(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // destination (TQ6_0)
            struct ggml_tensor  * b,  // source (F32, ne0 % group == 0)
            struct ggml_tensor  * c,  // row indices
            int                   group);

    // TQ6 packing in the input basis, without WHT or InnerQ (CPU and CUDA).
    GGML_API struct ggml_tensor * ggml_set_rows_tq6_rotated(
            struct ggml_context * ctx, struct ggml_tensor * a,
            struct ggml_tensor * b, struct ggml_tensor * c);

    GGML_API struct ggml_tensor * ggml_diag(
        struct ggml_context     * ctx,
        struct ggml_tensor      * a);

    GGML_API struct ggml_tensor * ggml_clamp(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 min,
            float                 max);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_clamp_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 min,
            float                 max);

    GGML_API struct ggml_tensor * ggml_soft_max(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_soft_max_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a);

    // a    [ne0, ne01, ne02, ne03]
    // mask [ne0, ne11, ne12, ne13] | ne11 >= ne01, F16 or F32, optional
    //
    // broadcast:
    //   ne02 % ne12 == 0
    //   ne03 % ne13 == 0
    //
    // fused soft_max(a*scale + mask*(ALiBi slope))
    // max_bias = 0.0f for no ALiBi
    GGML_API struct ggml_tensor * ggml_soft_max_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias);

    GGML_API struct ggml_tensor * ggml_soft_max_ext_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias);

    GGML_API void ggml_soft_max_add_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks);

    GGML_API struct ggml_tensor * ggml_soft_max_ext_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 scale,
            float                 max_bias);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_soft_max_ext_back_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            float                 scale,
            float                 max_bias);

    // rotary position embedding
    // if (mode & 1) - skip n_past elements (NOT SUPPORTED)
    // if (mode & GGML_ROPE_TYPE_NEOX) - GPT-NeoX style
    //
    // b is an int32 vector with size a->ne[2], it contains the positions
    GGML_API struct ggml_tensor * ggml_rope(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   n_dims,
            int                   mode);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_rope_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   n_dims,
            int                   mode);

    // RoPE operations with extended options
    // a is the input tensor to apply RoPE to, shape [n_embd, n_head, n_token]
    // b is an int32 vector with size n_token
    // c is freq factors (e.g. phi3-128k), (optional)
    // mode can be GGML_ROPE_TYPE_NORMAL or NEOX; for MROPE and VISION mode, use ggml_rope_multi
    //
    // pseudo-code for computing theta:
    //   for i in [0, n_dims/2):
    //     theta[i] = b[i] * powf(freq_base, -2.0 * i / n_dims);
    //     theta[i] = theta[i] / c[i];  # if c is provided, divide theta by c
    //     theta[i] = rope_yarn(theta[i], ...);  # note: theta = theta * freq_scale is applied here
    //
    // other params are used by YaRN RoPE scaling, these default values will disable YaRN:
    //   freq_scale  = 1.0f
    //   ext_factor  = 0.0f
    //   attn_factor = 1.0f
    //   beta_fast   = 0.0f
    //   beta_slow   = 0.0f
    //
    // example:
    //   (marking: c = cos, s = sin, 0 = unrotated)
    //   given a single head with size = 8 --> [00000000]
    //   GGML_ROPE_TYPE_NORMAL  n_dims = 4 --> [cscs0000]
    //   GGML_ROPE_TYPE_NORMAL  n_dims = 8 --> [cscscscs]
    //   GGML_ROPE_TYPE_NEOX    n_dims = 4 --> [ccss0000]
    //   GGML_ROPE_TYPE_NEOX    n_dims = 8 --> [ccccssss]
    GGML_API struct ggml_tensor * ggml_rope_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // multi-dimensional RoPE, for Qwen-VL and similar vision models
    // mode can be either VISION, MROPE, IMROPE, cannot be combined with NORMAL or NEOX
    // sections specify how many dimensions to rotate in each section:
    //   section length is equivalent to number of cos/sin pairs, NOT the number of dims
    //   (i.e. sum of 4 sections are expected to be n_dims/2)
    //   last sections can be 0, means ignored
    // all other options are identical to ggml_rope_ext
    //
    // important note:
    //   - NEOX ordering is automatically applied and cannot be disabled for MROPE and VISION
    //     if you need normal ordering, there are 2 methods:
    //     (1) split the tensor manually using ggml_view
    //     (2) permute the weight upon conversion
    //   - for VISION, n_dims must be head_size/2
    //
    // example M-RoPE:
    //  given sections = [t=4, y=2, x=2, 0]
    //  given a single head with size = 18 --> [000000000000000000]
    //  GGML_ROPE_TYPE_MROPE   n_dims = 16 --> [ttttyyxxttttyyxx00] (cos/sin are applied in NEOX ordering)
    //  GGML_ROPE_TYPE_IMROPE  n_dims = 16 --> [ttyxttyxttyxttyx00] (interleaved M-RoPE, still NEOX ordering)
    //  note: the theta for each dim is computed the same way as ggml_rope_ext, no matter the section
    //        in other words, idx used for theta: [0123456789... until n_dims/2], not reset for each section
    //
    // example vision RoPE:
    //  given sections = [y=4, x=4, 0, 0] (last 2 sections are ignored)
    //  given a single head with size = 8 --> [00000000]
    //  GGML_ROPE_TYPE_VISION  n_dims = 4 --> [yyyyxxxx]
    //  other values of n_dims are untested and is undefined behavior
    //  note: unlike MROPE, the theta for each dim is computed differently for each section
    //        in other words, idx used for theta: [0123] for y section, then [0123] for x section
    GGML_API struct ggml_tensor * ggml_rope_multi(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[GGML_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // in-place, returns view(a)
    GGML_API struct ggml_tensor * ggml_rope_ext_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    GGML_API struct ggml_tensor * ggml_rope_multi_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[GGML_MROPE_SECTIONS],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // rotary position embedding backward, i.e compute dx from dy
    // a - dy
    GGML_API struct ggml_tensor * ggml_rope_ext_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a, // gradients of ggml_rope result
            struct ggml_tensor  * b, // positions
            struct ggml_tensor  * c, // freq factors
            int                   n_dims,
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    GGML_API struct ggml_tensor * ggml_rope_multi_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            int                   n_dims,
            int                   sections[4],
            int                   mode,
            int                   n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow);

    // set the offset dims for RoPE
    // a must be GGML_OP_ROPE or GGML_OP_ROPE_BACK
    // vision RoPE is not supported
    // example: (marking: x = rotated, 0 = unrotated)
    //     n_embd = 10, n_dims = 4, offset = 2 --> [00xxxx0000]
    GGML_API struct ggml_tensor * ggml_rope_set_offset(
            struct ggml_tensor  * a,
            int                   n_offs);

    // control rounding of YaRN correction bounds (default: true)
    GGML_API struct ggml_tensor * ggml_rope_set_truncate(
            struct ggml_tensor * a,
            bool                 truncate);

    // im2col
    // converts data into a format that effectively results in a convolution when combined with matrix multiplication
    GGML_API struct ggml_tensor * ggml_im2col(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                   s0, // stride dimension 0
            int                   s1, // stride dimension 1
            int                   p0, // padding dimension 0
            int                   p1, // padding dimension 1
            int                   d0, // dilation dimension 0
            int                   d1, // dilation dimension 1
            bool                  is_2D,
            enum ggml_type        dst_type);

    GGML_API struct ggml_tensor * ggml_im2col_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,  // convolution kernel
        struct ggml_tensor  * b,  // gradient of im2col output
        int64_t             * ne, // shape of im2col input
        int                   s0, // stride dimension 0
        int                   s1, // stride dimension 1
        int                   p0, // padding dimension 0
        int                   p1, // padding dimension 1
        int                   d0, // dilation dimension 0
        int                   d1, // dilation dimension 1
        bool                  is_2D);

    // col2im_1d: scatter-add GEMM columns back to 1D signal
    // a: [K*OC, T_in]  (columns from matmul, K = a->ne[0]/OC)
    // result: [T_out, OC]  where T_out = (T_in - 1)*s0 + K - 2*p0
    GGML_API struct ggml_tensor * ggml_col2im_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,   // columns [K*OC, T_in]
        int                   s0,  // stride
        int                   oc,  // output channels
        int                   p0); // padding to crop from both sides

    GGML_API struct ggml_tensor * ggml_conv_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    // conv_1d with padding = half
    // alias for ggml_conv_1d(a, b, s, a->ne[0]/2, d)
    GGML_API struct ggml_tensor* ggml_conv_1d_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                   s,  // stride
            int                   d); // dilation

    // depthwise
    // TODO: this is very likely wrong for some cases! - needs more testing
    GGML_API struct ggml_tensor * ggml_conv_1d_dw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_1d_dw_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_transpose_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride
            int                   p0,  // padding
            int                   d0); // dilation

    GGML_API struct ggml_tensor * ggml_conv_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel
            struct ggml_tensor  * b,   // data
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    GGML_API struct ggml_tensor * ggml_im2col_3d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int64_t               IC,
            int                   s0, // stride width
            int                   s1, // stride height
            int                   s2, // stride depth
            int                   p0, // padding width
            int                   p1, // padding height
            int                   p2, // padding depth
            int                   d0, // dilation width
            int                   d1, // dilation height
            int                   d2, // dilation depth
            enum ggml_type        dst_type);

    // a: [OC*IC, KD, KH, KW]
    // b: [N*IC, ID, IH, IW]
    // result: [N*OC, OD, OH, OW]
    GGML_API struct ggml_tensor * ggml_conv_3d(
                struct ggml_context * ctx,
                struct ggml_tensor  * a,
                struct ggml_tensor  * b,
                int64_t               IC,
                int                   s0, // stride width
                int                   s1, // stride height
                int                   s2, // stride depth
                int                   p0, // padding width
                int                   p1, // padding height
                int                   p2, // padding depth
                int                   d0, // dilation width
                int                   d1, // dilation height
                int                   d2  // dilation depth
        );

    // kernel size is a->ne[0] x a->ne[1]
    // stride is equal to kernel size
    // padding is zero
    // example:
    // a:     16   16    3  768
    // b:   1024 1024    3    1
    // res:   64   64  768    1
    // used in sam
    GGML_API struct ggml_tensor * ggml_conv_2d_sk_p0(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // kernel size is a->ne[0] x a->ne[1]
    // stride is 1
    // padding is half
    // example:
    // a:      3    3    256  256
    // b:     64   64    256    1
    // res:   64   64    256    1
    // used in sam
    GGML_API struct ggml_tensor * ggml_conv_2d_s1_ph(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b);

    // depthwise (via im2col and mul_mat)
    GGML_API struct ggml_tensor * ggml_conv_2d_dw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // convolution kernel
            struct ggml_tensor  * b,  // data
            int                  s0,  // stride dimension 0
            int                  s1,  // stride dimension 1
            int                  p0,  // padding dimension 0
            int                  p1,  // padding dimension 1
            int                  d0,  // dilation dimension 0
            int                  d1); // dilation dimension 1

    // Depthwise 2D convolution
    // may be faster than ggml_conv_2d_dw, but not available in all backends
    // a:   KW    KH    1    C    convolution kernel
    // b:   W     H     C    N    input data
    // res: W_out H_out C    N
    GGML_API struct ggml_tensor * ggml_conv_2d_dw_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   stride0,
            int                   stride1,
            int                   pad0,
            int                   pad1,
            int                   dilation0,
            int                   dilation1);

    GGML_API struct ggml_tensor * ggml_conv_transpose_2d_p0(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            int                   stride);

    GGML_API struct ggml_tensor * ggml_conv_2d_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
            struct ggml_tensor  * b,   // input data [W, H, C, N]
            int                   s0,  // stride dimension 0
            int                   s1,  // stride dimension 1
            int                   p0,  // padding dimension 0
            int                   p1,  // padding dimension 1
            int                   d0,  // dilation dimension 0
            int                   d1); // dilation dimension 1

    GGML_API struct ggml_tensor * ggml_conv_3d_direct(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // kernel [KW, KH, KD, IC * OC]
            struct ggml_tensor  * b,   // input  [W, H, D, C * N]
            int                   s0,  // stride
            int                   s1,
            int                   s2,
            int                   p0,  // padding
            int                   p1,
            int                   p2,
            int                   d0,  // dilation
            int                   d1,
            int                   d2,
            int                   n_channels,
            int                   n_batch,
            int                   n_channels_out);

    enum ggml_op_pool {
        GGML_OP_POOL_MAX,
        GGML_OP_POOL_AVG,
        GGML_OP_POOL_COUNT,
    };

    GGML_API struct ggml_tensor * ggml_pool_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_op_pool     op,
            int                   k0, // kernel size
            int                   s0, // stride
            int                   p0); // padding

    // the result will have 2*p0 padding for the first dimension
    // and 2*p1 padding for the second dimension
    GGML_API struct ggml_tensor * ggml_pool_2d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    GGML_API struct ggml_tensor * ggml_pool_2d_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * af, // "a"/input used in forward pass
            enum ggml_op_pool     op,
            int                   k0,
            int                   k1,
            int                   s0,
            int                   s1,
            float                 p0,
            float                 p1);

    enum ggml_scale_mode {
        GGML_SCALE_MODE_NEAREST  = 0,
        GGML_SCALE_MODE_BILINEAR = 1,
        GGML_SCALE_MODE_BICUBIC  = 2,

        GGML_SCALE_MODE_COUNT = 3
    };

    enum ggml_scale_flag {
        GGML_SCALE_FLAG_ALIGN_CORNERS = (1 << 8),
        GGML_SCALE_FLAG_ANTIALIAS     = (1 << 9),
    };

    // interpolate
    // multiplies ne0 and ne1 by scale factor
    GGML_API struct ggml_tensor * ggml_upscale(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   scale_factor,
            enum ggml_scale_mode  mode);

    // Up- or downsamples the input to the specified size.
    // 2D scale modes (eg. bilinear) are applied to the first two dimensions.
    GGML_API struct ggml_tensor * ggml_interpolate(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            uint32_t              mode); // ggml_scale_mode [ | ggml_scale_flag...]

    // pad each dimension with zeros: [x, ..., x] -> [x, ..., x, 0, ..., 0]
    GGML_API struct ggml_tensor * ggml_pad(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  p0,
            int                  p1,
            int                  p2,
            int                  p3);

    // pad each dimension with values on the other side of the torus (looping around)
    GGML_API struct ggml_tensor * ggml_pad_circular(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   p0,
            int                   p1,
            int                   p2,
            int                   p3);

    GGML_API struct ggml_tensor * ggml_pad_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            );

    // pad each dimension with values on the other side of the torus (looping around)
    GGML_API struct ggml_tensor * ggml_pad_ext_circular(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   lp0,
            int                   rp0,
            int                   lp1,
            int                   rp1,
            int                   lp2,
            int                   rp2,
            int                   lp3,
            int                   rp3);

    // pad each dimension with reflection: [a, b, c, d] -> [b, a, b, c, d, c]
    GGML_API struct ggml_tensor * ggml_pad_reflect_1d(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   p0,
            int                   p1);

    // Move tensor elements by an offset given for each dimension. Elements that
    // are shifted beyond the last position are wrapped around to the beginning.
    GGML_API struct ggml_tensor * ggml_roll(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   shift0,
            int                   shift1,
            int                   shift2,
            int                   shift3);

    // Convert matrix into a triangular one (upper, strict upper, lower or strict lower) by writing
    // zeroes everywhere outside the masked area
    GGML_API struct ggml_tensor * ggml_tri(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_tri_type    type);

    // Fill tensor a with constant c
    GGML_API struct ggml_tensor * ggml_fill(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 c);

    GGML_API struct ggml_tensor * ggml_fill_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 c);

    // Ref: https://github.com/CompVis/stable-diffusion/blob/main/ldm/modules/diffusionmodules/util.py#L151
    // timesteps: [N,]
    // return: [N, dim]
    GGML_API struct ggml_tensor * ggml_timestep_embedding(
            struct ggml_context * ctx,
            struct ggml_tensor  * timesteps,
            int                   dim,
            int                   max_period);

    // sort rows
    enum ggml_sort_order {
        GGML_SORT_ORDER_ASC,
        GGML_SORT_ORDER_DESC,
    };

    GGML_API struct ggml_tensor * ggml_argsort(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_sort_order  order);

    // similar to ggml_top_k but implemented as `argsort` + `view`
    GGML_API struct ggml_tensor * ggml_argsort_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    // top k elements per row
    // note: the resulting top k indices are in no particular order
    GGML_API struct ggml_tensor * ggml_top_k(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   k);

    // fork (LSA block pick, opt-in): one op for "rank the 128-cell blocks, take the best kb per row".
    // a: block scores F32 [nbs, T]; cell_pos: F32 [n_kv] (n_kv >= nbs*B) cell positions; q_pos: F32 [T] row positions.
    // Block b (first cell position p = cell_pos[b*B]) may not take a pick when it lies in row t's window
    // (p - q_pos[t] + window - 0.5 > 0, also future/empty cells) or wholly in the sinks (sinks - B + 0.5 - p > 0).
    // Each row selects the min(kb, eligible) eligible blocks with the highest score, ties to the lower block index.
    // shared (T > 1): 0 = per row; 1 = the score summed over all rows; 2 = max over rows r of a[r][b] - lse_r, lse_r =
    // logsumexp of row r over all blocks (rows whose lse is -inf skipped): one pick for every row in which a block one
    // row needs strongly stays in. Result F32 [nbs, T]: 1 selected, 0 not.
    GGML_API struct ggml_tensor * ggml_lsa_block_select(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * cell_pos,
            struct ggml_tensor  * q_pos,
            int                   B,
            int                   window,
            int                   sinks,
            int                   kb,
            int                   shared);

    // same pick from per-cell scores s: F32 [n_kv, T] (+ mask F16/F32 [n_kv, T], may be NULL): block b covers cells
    // [b*B, min((b+1)*B, n_kv)) and scores logsumexp(tau*s + mask) over them (the row's softmax normalizer is common to
    // every block, so this ranks like the log of the block's softmax share). Result F32 [ceil(n_kv/B), T].
    GGML_API struct ggml_tensor * ggml_lsa_block_select_cells(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * cell_pos,
            struct ggml_tensor  * q_pos,
            int                   B,
            float                 tau,
            int                   window,
            int                   sinks,
            int                   kb,
            int                   shared);

    // same pick from per-block summaries (LLAMA_LSA_SUM_OP): q F32 [d, T] contiguous query index rows; smx, smn F16
    // [d, >= nbs] (nb[0] = 2, same nb[1]) the two summary planes of each block. Block score of row t:
    // sum_mode 1: sum_c max(q_c*smx_c, q_c*smn_c) (upper bound of the cells' dot products from channel max / min);
    // sum_mode 2: tau*(q.smx) + tau^2/2*((q*q).smn) (Gaussian log-mass estimate from channel mean / variance).
    // The scores are computed inside the select (no [nbs, T] score tensor). Result F32 [nbs, T].
    GGML_API struct ggml_tensor * ggml_lsa_block_select_sum(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * smx,
            struct ggml_tensor  * smn,
            struct ggml_tensor  * cell_pos,
            struct ggml_tensor  * q_pos,
            int                   nbs,
            int                   B,
            float                 tau,
            int                   sum_mode,
            int                   window,
            int                   sinks,
            int                   kb,
            int                   shared);

    // two-stage (refine) pick: same as ggml_lsa_block_select_cells with units of B cells, plus a gate: unit u of row t
    // may take a pick only if gate[t][u/gate_div] > 0.5 (gate F32 [>= ceil(nunits/gate_div), T], e.g. the 0/1 output
    // of a coarser block select). Not shared. Result F32 [ceil(n_kv/B), T].
    GGML_API struct ggml_tensor * ggml_lsa_block_select_cells_gated(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * cell_pos,
            struct ggml_tensor  * q_pos,
            int                   B,
            float                 tau,
            int                   window,
            int                   sinks,
            int                   kb,
            struct ggml_tensor  * gate,
            int                   gate_div);

    // same with a shared mode (as ggml_lsa_block_select_cells): with a gate that is equal for every row (e.g. the output
    // of a shared coarse select) every row gets the same unit pick
    GGML_API struct ggml_tensor * ggml_lsa_block_select_cells_gated_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * cell_pos,
            struct ggml_tensor  * q_pos,
            int                   B,
            float                 tau,
            int                   window,
            int                   sinks,
            int                   kb,
            struct ggml_tensor  * gate,
            int                   gate_div,
            int                   shared);

    // fork (LSA fast compensation, opt-in): merge the masked attention output with the dropped blocks' stand-ins.
    // o_kept: F32 [Dv*H, T] masked FA output; lse: F32 [H, T] its row log-sum-exp; q: F32 [D, H, T] (unscaled);
    // kmv/vmv: F16/Q8_0 [D*H_kv, >= nbs] / [Dv*H_kv, >= nbs] block mean K/V; nd: F32 [nbs, T] dropped cells per block.
    // Per row t and head h (kv head g = h/(H/H_kv)): s_b = scale*q.Kmean_b + log(nd_b) + bias for nd_b >= 0.5 (else
    // left out), P = softmax([s_b | lse]), out = P_lse*o_kept + sum_b P_b*Vmean_b. Result F32 [Dv*H, T].
    GGML_API struct ggml_tensor * ggml_lsa_comp_merge(
            struct ggml_context * ctx,
            struct ggml_tensor  * o_kept,
            struct ggml_tensor  * lse,
            struct ggml_tensor  * q,
            struct ggml_tensor  * kmv,
            struct ggml_tensor  * vmv,
            struct ggml_tensor  * nd,
            int                   H_kv,
            float                 scale,
            float                 bias);

    // fork (LSA pick, opt-in LLAMA_LSA_UNIT_OP): index scoring and unit logsumexp in one op, so the [n_kv, T] score
    // tensor is never written. k: F16/F32 [d, n_kv] index keys (rows may be strided); q: F32 [d, T] query latents;
    // mask: F16/F32 [n_kv, >= T] or NULL. x_c = tau*dot(k_c, q_t) + mask[t][c]; result F32 [n_kv/F, T] with
    // out[t][u] = logsumexp over the F cells of unit u of x (-inf if all -inf). F: power of 2, 1..128, divides n_kv.
    GGML_API struct ggml_tensor * ggml_lsa_unit_lse(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * q,
            struct ggml_tensor  * mask,
            int                   F,
            float                 tau);

    // fork (LSA R2 fused rerank, opt-in LLAMA_LSA_R2_FUSED): head-summed attention probability on a shortlist, with
    // exact q.k on shortlisted cells only. k: F16/F32/Q8_0 [D*H_kv, n_kv] plain K cache rows (rows may be strided);
    // q: F32 [D, H, T] contiguous; msk: F32 [n_kv, T] contiguous (> -1e29 = cell in row t's shortlist).
    // Result F32 [n_kv, T]: sum_h exp(l(t,h,c) - lse(t,h)) on shortlisted cells (lse over row t's shortlist), -1e30 outside.
    GGML_API struct ggml_tensor * ggml_lsa_r2_mass(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * q,
            struct ggml_tensor  * msk,
            int                   n_head_kv,
            float                 scale);

    // fork (LSA R2 SJ-KVaRN 4/4 K-only rerank, opt-in LLAMA_LSA_R2_SJ): same output as ggml_lsa_r2_mass,
    // scoring K from an SJ-KVaRN record stream (body + desc) and exact sink/ring view k_ring [D, rows, H_kv, 1].
    // rot_group: 0 if q is already in the cache basis, 256 to apply plain H256/16 to q before scoring.
    GGML_API struct ggml_tensor * ggml_lsa_r2_mass_sj(
            struct ggml_context * ctx,
            struct ggml_tensor  * k_ring,
            struct ggml_tensor  * q,
            struct ggml_tensor  * msk,
            struct ggml_tensor  * body,
            struct ggml_tensor  * desc,
            int                   n_head_kv,
            float                 scale,
            int                   bits_k,
            int                   bits_v,
            int                   rot_group);

    // fork (INKFLAGS, Inkling 2 attention over depth, LLAMA_INKLING2_MIX_FUSED): states = the rows of stack (F32 [n, k, T],
    // already normed, newest first; NULL when k = 0) then rms_norm(cur) (cur F32 [n, T], eps, no weight);
    // p[j, q, t] = softmax_j(scale * dot(states[:, j, t], query[:, q])), query F32 [n, nq];
    // result F32 [n, nq, T] = sum_j p[j, q, t] * states[:, j, t]
    GGML_API struct ggml_tensor * ggml_depth_mix(
            struct ggml_context * ctx,
            struct ggml_tensor  * stack,
            struct ggml_tensor  * cur,
            struct ggml_tensor  * query,
            float                 eps,
            float                 scale);

    // fork (INKFLAGS, Inkling 2 loop gate, LLAMA_INKLING2_GATE_FUSED): x, m F32 [n, T] (rows may be strided);
    // down [2n, R], gain and forget [R, n], F32/F16/BF16. g = down . concat(rms_norm(x), rms_norm(m)) (eps, no weight);
    // result F32 [n, T] = x - tanh(forget . g)*x + tanh(gain . g)*m
    GGML_API struct ggml_tensor * ggml_loop_gate(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * m,
            struct ggml_tensor  * down,
            struct ggml_tensor  * gain,
            struct ggml_tensor  * forget,
            float                 eps);

    // LLAMA_LSA_J3 (opt-in): side-stream prefetch into the record-page slots of a later LSA layer's resident SJ-KVaRN
    // body. desc: that layer's SJ-KVaRN descriptor (I32); body: its body tensor; units: F32 [n_units, rows] 0/1
    // prediction over unit-cell groups of the cell axis (1 = predicted read), or NULL. flags: GGML_LSA_PREFETCH_*.
    // src: per-source scratch index, 0..GGML_LSA_PREFETCH_SOURCES-1 (even: look-ahead, odd: ahead-1 top-up; LLAMA_LSA_MULTI
    // adds 2*stream). Result: F32 [1] set to 0. Only the slot map changes, never what attention reads (a record or strip
    // without a slot is read from the master), so output does not depend on it. On 16-cell strip slots only the units
    // are used. Backends without record-page or strip slots treat it as a no-op.
    // op_params set by the caller: [3] > 0: units are scores, not 0/1, and [3] is the pick size. LLAMA_LSA_J3_XLAYER:
    // [4] > 0 most strips to stage, [5] stage slots to keep free, [6] f32 score margin; units <= -1e30 are never staged.
#define GGML_LSA_PREFETCH_UNITS        1 // mark the records the units predict
#define GGML_LSA_PREFETCH_PREV         2 // also mark the records the layer's previous own resolve picked
#define GGML_LSA_PREFETCH_PROTECT_PREV 4 // never evict the previous own pick's slots for a prefetch
#define GGML_LSA_PREFETCH_SOURCES      16
    GGML_API struct ggml_tensor * ggml_lsa_prefetch(
            struct ggml_context * ctx,
            struct ggml_tensor  * desc,
            struct ggml_tensor  * body,
            struct ggml_tensor  * units,
            int                   unit,
            int                   flags,
            int                   src);

    // fork (ONEGRAPH, ggml-moe-onegraph.h): slots of the experts ids [n_ids] (I32) in the device slot map row `row`
    // of map (I32 [n_expert, n_rows]); misses are slots >= n_slots. Publishes the ids to the host ring (pinned, mapped
    // memory the GPU can address) and waits on ctrl (device, GGML_MOE_OG_CTRL_BYTES) for the host to fill the misses.
    // Result: I32 [n_ids]. CUDA only.
    GGML_API struct ggml_tensor * ggml_moe_og_slots(
            struct ggml_context * ctx,
            struct ggml_tensor  * ids,
            struct ggml_tensor  * map,
            struct ggml_tensor  * ctrl,
            void                * ring,
            int                   row,
            int                   layer,
            int                   n_slots,
            int                   n_used,
            int                   timeout_ms);

    // fork (ONEGRAPH skip, LLAMA_MOE_OG_SKIP=1): make the lookup `slots` (from ggml_moe_og_slots) drop low-weight COLD routes on the device: per token,
    // rank the routes by `weights` (F32, one per id, same order as the ids), protect the top `rank_floor`, and drop resident-miss routes from the
    // lowest rank up while their summed weight stays within `budget` x the token's total (the host SSD-skip rule). A dropped route becomes the masked
    // id -1 (no miss, no host record, exact-zero expert output, weights not renormalised). No host sync, one graph for every token.
    GGML_API struct ggml_tensor * ggml_moe_og_slots_skip(
            struct ggml_context * ctx,
            struct ggml_tensor  * slots,
            struct ggml_tensor  * weights,
            float                 budget,
            int                   rank_floor);

    GGML_API struct ggml_tensor * ggml_arange(
            struct ggml_context * ctx,
            float                 start,
            float                 stop,
            float                 step);

    // q:    [n_embd_k, n_batch, n_head,    ne3 ]
    // k:    [n_embd_k, n_kv,    n_head_kv, ne3 ]
    // v:    [n_embd_v, n_kv,    n_head_kv, ne3 ] !! not transposed !!
    // mask: [n_kv,     n_batch, ne32,      ne33]
    // res:  [n_embd_v, n_head,  n_batch,   ne3 ] !! permuted !!
    //
    // packed mask: an I32 mask of shape [ceil(n_kv/32), n_batch, ne32, ne33] holds one bit per KV position,
    // bit (i % 32) of word i/32 of a row: 1 = visible (mask value 0), 0 = masked (-INF). It replaces the
    // n_kv x n_batch F16 mask when the mask is binary (no ALiBi, max_bias == 0); see ggml_flash_attn_ext_mask_packed.
    //
    // broadcast:
    //   n_head % n_head_kv == 0
    //   n_head % ne32      == 0
    //   ne3    % ne33      == 0
    //
    // CPU also accepts I64 [1, n_batch, 1, ne33] visible-prefix lengths: KV index < L_j is visible.
    // Prefix masks require max_bias == 0; unsupported backends must reject the operation.
    //
    // true when the mask of a FLASH_ATTN_EXT node is the one-bit packed mask (see above)
    GGML_API bool ggml_flash_attn_ext_mask_packed(const struct ggml_tensor * mask);

    GGML_API struct ggml_tensor * ggml_flash_attn_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * mask,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // same as ggml_flash_attn_ext, but each q slice attends to its own list of K/V rows
    // q:       [n_embd_k, n_batch, n_head,    ne3]
    // k:       [n_embd_k, n_rows,  n_head_kv, 1  ] shared by all q slices
    // v:       [n_embd_v, n_rows,  n_head_kv, 1  ]
    // mask:    [n_kv,     n_batch, ne32,      ne3]
    // kv_rows: [n_kv,     ne3] I32, mask column i of slice i3 uses row kv_rows[i, i3] of k and v
    // negative rows are padding; their mask entries (if a mask is present) must be -inf
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * kv_rows,
            float                 scale,
            float                 max_bias,
            float                 logit_softcap);

    // Attach optional per-slice live row counts [ne3] (I32, contiguous, each <= kv_rows->ne[0])
    // to a kv_rows FLASH_ATTN_EXT node (stored in src[8]). Kernels skip tiles beyond counts[seq].
    GGML_API void ggml_flash_attn_ext_set_kv_rows_counts(
            struct ggml_tensor * a,
            struct ggml_tensor * counts);

    GGML_API struct ggml_tensor * ggml_flash_attn_ext_get_kv_rows_counts(
            const struct ggml_tensor * a);

    GGML_API enum ggml_prec ggml_flash_attn_ext_get_prec(
            const struct ggml_tensor * a);

    // Use finite mask entries as a sparse K/V set. Set 0 to disable.
    // n_kv_max must bound the number of finite entries in every mask row.
    GGML_API void ggml_flash_attn_ext_set_n_kv_max(
            struct ggml_tensor * a,
            int32_t              n_kv_max);

    GGML_API void ggml_flash_attn_ext_set_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks);

    // SJ-KVaRN-style region-aware attention (see ggml_sj_kvarn_seal for the record format).
    // k and v (src[1], src[2]) are the EXACT fp16 rows (sink + ring), body is the pool of sealed
    // records for this layer (I8/U8, contiguous), desc is an I32 input tensor of GGML_SJKVARN_DESC_N
    // entries laid out per ggml_sj_kvarn_desc. With a mask (F16, ne[0] >= n_kv_pad, -INF for p >= N) the mask
    // decides visibility exactly as in plain flash attention; without one the CPU reference is causal by
    // position. The CUDA path requires a mask.
    // K/V position p resolves to: p < S -> k row p; S <= p < B -> record (p-S)/G row (p-S)%G;
    // p >= B -> k row S + (p-S)%cap. n_kv_pad bounds the KV loop (>= N, multiple of 64).
    GGML_API void ggml_flash_attn_ext_set_sj_kvarn(
            struct ggml_tensor * a,
            struct ggml_tensor * body,
            struct ggml_tensor * desc,
            int32_t              bits_k,
            int32_t              bits_v,
            int32_t              n_kv_pad);

    GGML_API bool ggml_flash_attn_ext_is_sj_kvarn(const struct ggml_tensor * a);

    // Multi-stream SJ-KVaRN (fork-only, S in [2..GGML_SJKVARN_MAX_STREAMS]): attaches per-stream attended
    // lengths n_kv_streams[0..n_streams-1] (each > 0, multiple of 64, <= n_kv_pad) to one FLASH_ATTN_EXT node
    // whose Q/K/V/mask/dst carry S on dim 3 and desc carries [desc_len, S]. Packed as 16-bit multiples of 64
    // interleaved across op_params[13, 9, 11, 14] (slots 13 and 9 are always non-zero for S >= 2, preventing
    // D128/LSA overwrites; setter asserts all four slots are 0 before writing; leaves op_params[10] = 0 for
    // LSE and op_params[12] untouched).
#define GGML_SJKVARN_MAX_STREAMS 8
    GGML_API void ggml_flash_attn_ext_set_sj_kvarn_streams(
            struct ggml_tensor * a,
            const int32_t      * n_kv_streams,
            int32_t              n_streams);

    // Returns S in [2..GGML_SJKVARN_MAX_STREAMS] and writes per-stream attended lengths into n_kv_streams
    // (if non-NULL), or returns 0 if the node is not a multi-stream SJ-KVaRN node.
    GGML_API int32_t ggml_flash_attn_ext_get_sj_kvarn_streams(
            const struct ggml_tensor * a,
            int32_t                  * n_kv_streams,
            int32_t                    max_streams);

    // SJ-KVaRN fused rotation (fork-only): with group == 256 the node takes Q and returns its output in the unrotated
    // basis and applies the plain 256-point Hadamard H/16 to Q and to the output itself (op_params[8]), replacing the
    // two GGML_OP_TURBO_WHT nodes around it. Bit-identical to the unfused graph. Only for the plain-256 body bases.
    GGML_API void ggml_flash_attn_ext_set_sj_kvarn_rot(struct ggml_tensor * a, int32_t group);

    // fork (LSA compensation, opt-in): the op also writes each output row's log-sum-exp (natural log of the softmax
    // denominator over scaled logits + mask) to lse, F32 [n_head, n_tokens, n_seq] contiguous (src[9]). Served by the
    // CPU reference and by CUDA launches that combine parallel KV blocks (not stream-k fixup launches).
    GGML_API void ggml_flash_attn_ext_set_lse(struct ggml_tensor * a, struct ggml_tensor * lse);
    // fork (LSA block list, opt-in, SJ-KVaRN decode): sel is F32 [nbs] contiguous, one block pick shared by all query
    // rows (src[8]); block = cells per pick block (power of two >= 16, op_params[9]). A mask entry equal to
    // GGML_LSA_MASK_SEL at position p means "visible iff sel[p / block] > 0.5" (blocks past nbs: hidden); every other
    // entry keeps its usual meaning. One layer-independent F16 mask then serves every LSA layer of the graph instead of a
    // per-layer full-width mask. Served by the CPU SJ-KVaRN reference and the CUDA SJ-KVaRN stream kernel (n_q <= 8).
#define GGML_LSA_MASK_SEL (-32768.0f)
    GGML_API void    ggml_flash_attn_ext_set_lsa_blocks(struct ggml_tensor * a, struct ggml_tensor * sel, int32_t block);
    GGML_API int32_t ggml_flash_attn_ext_get_lsa_block(const struct ggml_tensor * a);
    // Logging-only 16/128-cell predicted picks in an otherwise unused source; never consumed by attention.
    // Diagnostic picks [n_units, n_query_rows, 3 look-ahead horizons, 2 budgets (1.0x, 1.5x)].
    GGML_API void ggml_flash_attn_ext_set_lsa_spec_recall(struct ggml_tensor * a, struct ggml_tensor * sel);
    // fork (multi-user row groups, a hint only): bit r of groups set = query row r starts a new sequence (row 0 always
    // set when the hint is present; n_q <= 32; op_params[12], free on FA nodes). Backends may split the rows at these boundaries; the
    // result does not depend on the hint. 0 = no hint.
    GGML_API void     ggml_flash_attn_ext_set_row_groups(struct ggml_tensor * a, uint32_t groups);
    GGML_API uint32_t ggml_flash_attn_ext_get_row_groups(const struct ggml_tensor * a);
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_get_lsa_spec_recall(const struct ggml_tensor * a);
    // fork (LSA compensation as virtual keys, opt-in, SJ-KVaRN decode): replaces set_lsa_blocks + set_lse +
    // ggml_lsa_comp_merge with one FA call. ndsel is F32 [nbs, n_q] contiguous: entry (b, t) < 0.5 = block b picked
    // (its GGML_LSA_MASK_SEL cells are visible; every row holds the same pick, row 0 is read for it), else 1 + the number
    // of row t's visible cells dropped from block b. km/vm (src[7]/src[9]) are F16 [D*H_kv, >= nbs] block mean K/V rows in
    // the cache basis (rotated with the SJ-KVaRN cache). Each dropped block with n >= 0.5 enters row t's softmax as one
    // extra key: logit scale*q.Kmean_b + log(n) + bias, value Vmean_b. No LSE output (src[9] holds vm).
    GGML_API void    ggml_flash_attn_ext_set_lsa_vk(struct ggml_tensor * a, struct ggml_tensor * ndsel, int32_t block,
            struct ggml_tensor * km, struct ggml_tensor * vm, float bias);
    GGML_API bool    ggml_flash_attn_ext_get_lsa_vk(const struct ggml_tensor * a);
    // same with a finer pick than the mean blocks (LLAMA_LSA_REFINE units): ndsel is F32 [n_vk + nu, n_q]; entries
    // [0, n_vk) of row t = 1 + row t's visible cells dropped from mean block b (< 1.5: no extra key), entries
    // [n_vk, n_vk + nu) of row 0 = the unit pick (> 0.5 = picked; every row holds the same pick); unit = cells per unit
    // (power of two >= 16, the mask's GGML_LSA_MASK_SEL cells resolve by unit); km/vm hold >= n_vk mean rows.
    GGML_API void    ggml_flash_attn_ext_set_lsa_vk_units(struct ggml_tensor * a, struct ggml_tensor * ndsel, int32_t unit,
            int32_t n_vk, struct ggml_tensor * km, struct ggml_tensor * vm, float bias);
    // virtual-key mean blocks of a virtual-key node; offset (floats) of the pick in ndsel row 0 (0: the plane is the pick)
    GGML_API int32_t ggml_flash_attn_ext_get_lsa_vk_n(const struct ggml_tensor * a);
    GGML_API int32_t ggml_flash_attn_ext_get_lsa_sel_off(const struct ggml_tensor * a);
    // LSE output tensor of an FA node (src[9]) or NULL; NULL for a virtual-key node
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_get_lse(const struct ggml_tensor * a);
    // upstream kv_rows (I32, src[9]) of an FA node or NULL; NULL for an LSA LSE / virtual-key node (also src[9])
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_get_kv_rows(const struct ggml_tensor * a);
    // LSA virtual-key V means (F16, ggml_flash_attn_ext_set_lsa_vk), NULL when the node has none
    GGML_API struct ggml_tensor * ggml_flash_attn_ext_get_lsa_vk_vm(const struct ggml_tensor * a);
    // true when FLASH_ATTN_EXT src[9] holds anything (kv_rows, LSA LSE or LSA V means): backends that implement none
    // of the three refuse the node with this
    GGML_API bool ggml_flash_attn_ext_uses_src9(const struct ggml_tensor * a);
    GGML_API int32_t ggml_flash_attn_ext_get_sj_kvarn_rot(const struct ggml_tensor * a);
    // compile default GGML_SJKVARN_FUSED_ROT_DEFAULT (CMake GGML_SJKVARN_FUSED_ROT, ON), env GGML_SJKVARN_FUSED_ROT=0|1 overrides
    GGML_API bool ggml_sj_kvarn_fused_rot_enabled(void);
    // bit 0: the v_ch slot of sealed 4/4 scalar SJ-KVaRN records holds a mean per V channel to add instead of a factor. Nothing here writes
    // such records; GGML_SJKVARN_VCENTER=1 sets the bit to test that readers without support for them step aside
    GGML_API int ggml_sj_kvarn_vcenter_flags(void);
    GGML_DEPRECATED(GGML_API void ggml_flash_attn_ext_add_sinks(
            struct ggml_tensor * a,
            struct ggml_tensor * sinks),
            "use ggml_flash_attn_ext_set_sinks instead");

    // Add bias[bias_idxs[key, query], head, query] to the mask, in F32.
    // The bias is added after the KQ scaling.
    // Queries from all streams are flattened in stream order. Indices must be in [0, bias->ne[0]).
    // If bias_idxs is NULL, bias is a dense K*Q bias with shape [n_kv, n_batch, n_head_kv, n_stream].
    GGML_API void ggml_flash_attn_ext_set_bias(
            struct ggml_tensor * a,
            struct ggml_tensor * bias,
            struct ggml_tensor * bias_idxs);

    GGML_DEPRECATED(GGML_API bool ggml_flash_attn_ext_has_indexed_bias(const struct ggml_tensor * a),
            "use ggml_flash_attn_ext_bias_is_indexed instead");

    GGML_DEPRECATED(GGML_API void ggml_flash_attn_ext_add_indexed_bias(
            struct ggml_tensor * a,
            struct ggml_tensor * bias,
            struct ggml_tensor * bias_idxs),
            "use ggml_flash_attn_ext_set_bias instead");

    // TODO: needs to be adapted to ggml_flash_attn_ext
    GGML_API struct ggml_tensor * ggml_flash_attn_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * d,
            bool                  masked);

    GGML_API struct ggml_tensor * ggml_ssm_conv(
            struct ggml_context * ctx,
            struct ggml_tensor  * sx,
            struct ggml_tensor  * c);

    GGML_API struct ggml_tensor * ggml_ssm_scan(
            struct ggml_context * ctx,
            struct ggml_tensor  * s,
            struct ggml_tensor  * x,
            struct ggml_tensor  * dt,
            struct ggml_tensor  * A,
            struct ggml_tensor  * B,
            struct ggml_tensor  * C,
            struct ggml_tensor  * ids,
            int64_t               K);

    // partition into non-overlapping windows with padding if needed
    // example:
    // a:   768   64   64    1
    // w:    14
    // res: 768   14   14    25
    // used in sam
    GGML_API struct ggml_tensor * ggml_win_part(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   w);

    // reverse of ggml_win_part
    // used in sam
    GGML_API struct ggml_tensor * ggml_win_unpart(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   w0,
            int                   h0,
            int                   w);

    GGML_API struct ggml_tensor * ggml_unary(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_unary_op    op);

    GGML_API struct ggml_tensor * ggml_unary_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            enum ggml_unary_op    op);

    // used in sam
    GGML_API struct ggml_tensor * ggml_get_rel_pos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   qh,
            int                   kh);

    // used in sam
    GGML_API struct ggml_tensor * ggml_add_rel_pos(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * pw,
            struct ggml_tensor  * ph);

    GGML_API struct ggml_tensor * ggml_add_rel_pos_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * pw,
            struct ggml_tensor  * ph);

    GGML_API struct ggml_tensor * ggml_rwkv_wkv6(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * r,
            struct ggml_tensor  * tf,
            struct ggml_tensor  * td,
            struct ggml_tensor  * state);

    GGML_API struct ggml_tensor * ggml_gated_linear_attn(
            struct ggml_context * ctx,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * q,
            struct ggml_tensor  * g,
            struct ggml_tensor  * state,
            float scale);

    GGML_API struct ggml_tensor * ggml_rwkv_wkv7(
            struct ggml_context * ctx,
            struct ggml_tensor  * r,
            struct ggml_tensor  * w,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * state);

    /* Solves a specific equation of the form Ax=B, where A is a triangular matrix
    *  without zeroes on the diagonal (i.e. invertible).
    *  B can have any number of columns, but must have the same number of rows as A
    *  If A is [n, n] and B is [n, m], then the result will be [n, m] as well
    *  Has O(n^3) complexity (unlike most matrix ops out there), so use on cases
    *  where n > 100 sparingly, pre-chunk if necessary.
    *
    *  If left = false, solves xA=B instead
    *  If lower = false, assumes upper triangular instead
    *  If uni = true, assumes diagonal of A to be all ones (will override actual values)
    *
    *  TODO: currently only lower, right, non-unitriangular variant is implemented
    */
    GGML_API struct ggml_tensor * ggml_solve_tri(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            bool                  left,
            bool                  lower,
            bool                  uni);

    // TODO: add ggml_gated_delta_net_set_bcast() to be able to configure Q, K broadcast type: tiled vs interleaved [TAG_GGML_GDN_BCAST]
    // ref: https://github.com/ggml-org/llama.cpp/pull/19468#discussion_r2786394306
    //
    // tensor shapes (S_k == S_v, H_v % H_k == 0):
    //   q, k  : [S_k, H_k, n_tokens, n_seqs]
    //   v     : [S_v, H_v, n_tokens, n_seqs]
    //   g     : [1, H_v, n_tokens, n_seqs] (scalar gate) or [S_v, H_v, n_tokens, n_seqs] (KDA)
    //   beta  : [1, H_v, n_tokens, n_seqs]
    //   state : [S_v, S_v, H_v, n_seqs] -- initial recurrent state s0
    //
    // the output packs the attention scores [S_v, H_v, n_tokens, n_seqs] followed by K trailing
    // snapshots, most-recent first (slot 0 = final state, slot s = state s tokens back). K == 1
    // keeps only the final state; when n_tokens < K only slots 0..n_tokens-1 are written (the
    // remaining slots are left untouched -- they hold whatever the output buffer contained).
    //
    // emit_mode selects what a snapshot slot holds:
    //   0 (default) - a full recurrent state [S_v, S_v, H_v] per slot, as above.
    //   1 (ingredients) - the small per-token (k, v, g, beta) that produced that step's state,
    //     each broadcast/padded to width S_v, packed as 4 rows of [S_v, H_v] per slot (k, v, g,
    //     beta in that order). Unlike emit_mode == 0 the slots are CHRONOLOGICAL and right-aligned:
    //     slot K-1 is the newest token, slot K-1-s the token s steps before it, so when
    //     n_tokens < K only slots K-n_tokens..K-1 are written and slots 0..K-n_tokens-1 are left
    //     untouched. These are followed by ONE extra full [S_v, S_v, H_v] block (same layout as
    //     emit_mode == 0's slot 0) holding the true final state after all n_tokens -- a fixed
    //     once-per-call cost, not scaled by K. Replaying the K ingredients through another call to
    //     this op with K == 1, using the checkpoint state s tokens back as `state`, reconstructs
    //     the same state as that trailing final-state block (or as slot 0 of the emit_mode == 0
    //     output) -- at O(S_v) storage per retained step instead of O(S_v^2), since q is not
    //     needed to reconstruct state (only to produce attention output, which the replay caller
    //     is expected to discard). When n_tokens > K, ONE further extra full [S_v, S_v, H_v] block
    //     follows the final-state block: the state after processing the first (n_tokens - K)
    //     tokens, i.e. immediately before the K-token retained window starts -- also a fixed,
    //     once-per-call cost. This lets a caller replaying a partial-accept rollback start from
    //     "the state before the whole uncertain window" without a second op call to recompute it:
    //     the recurrence already passes through that exact intermediate value on its way to the
    //     final state, so capturing it here is free relative to a separate K=1 call over the same
    //     prefix. Omitted (and not counted in the output size) when n_tokens <= K.
    //   2 (compact ingredients) - as 1, but each head's slot stores g and beta once instead of
    //     broadcast to width S_v: k [S_v], v [S_v], g [g->ne[0]], beta [1], back to back, so a
    //     slot is 2*S_v + g->ne[0] + 1 floats per head (about half of 4*S_v for a scalar gate).
    //     The K slots are padded at their end to a whole number of output rows, and the trailing
    //     blocks follow that padding; ggml_gated_delta_net_ingr_width/_region give both sizes.
    GGML_API struct ggml_tensor * ggml_gated_delta_net(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * g,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * state,
            int64_t               K,
            int32_t               emit_mode);

    // emit_mode 1 or 2 only: before its n_tokens, `gdn` runs w->ne[0] prefix tokens read from `ring`,
    // [n_rows, n_seqs] rows of packed ingredient slots in the layout of emit_mode `ring_mode` (slot j
    // of seq s at row s, offset j * ingr_width * H, as this op emits them), with g and beta
    // multiplied by w[j] (w [P] for all seqs, or w[j, s] per seq with w [P, n_seqs]). A prefix token only advances the state: no attention output, no slot,
    // and it does not count towards the checkpoint block. w[j] == 0 leaves the state bit-exact,
    // so a masked ring prefix replays the accepted slots ahead of the batch in the same call.
    // With n_tokens <= K the output gains the checkpoint block: the state after the prefix.
    GGML_API void ggml_gated_delta_net_set_prefix(
            struct ggml_tensor  * gdn,
            struct ggml_tensor  * ring,
            struct ggml_tensor  * w,
            int32_t               ring_mode);

    // [CPYNODE] emit_mode 1 or 2 only: the op also stores its trailing final-state block (n_seqs states of S_v*S_v*H
    // floats) in final_dst and, when given, its checkpoint block in ckpt_dst (both F32, contiguous, the block's size:
    // e.g. views of the recurrent cache rows), so the graph needs no copy nodes for them. The trailing blocks of the
    // op's own output are then unspecified. Implemented by the CPU and CUDA backends.
    GGML_API void ggml_gated_delta_net_set_state_dst(
            struct ggml_tensor  * gdn,
            struct ggml_tensor  * final_dst,
            struct ggml_tensor  * ckpt_dst);

    // ggml_gated_delta_net emit_mode 1 and 2: floats per head in one ingredient slot (g_width = g->ne[0])
    GGML_API int64_t ggml_gated_delta_net_ingr_width(int64_t S_v, int64_t g_width, int32_t emit_mode);

    // ggml_gated_delta_net emit_mode 1 and 2: floats from the first ingredient slot to the trailing
    // final-state block (the K slots plus emit_mode 2's padding)
    GGML_API int64_t ggml_gated_delta_net_ingr_region(int64_t S_v, int64_t g_width, int64_t H, int64_t n_seqs, int64_t K, int32_t emit_mode);

    // op_params[4] bitmask flags for ggml_gated_delta_net
    #define GGML_GDN_FLAG_NO_RECORD 1
    #define GGML_GDN_FLAG_RING_FINAL 2 // fork: K=1 full state, use the destination row of a fused SET_ROWS
    #define GGML_GDN_FLAG_OWN_ROWS   4 // fork: the input state comes from GET_ROWS of the state cache, and no sequence
                                       // reads a row that the snapshots of ANOTHER sequence of the call are stored to

    // emit_mode 1 or 2 only: skip writing the K ingredient slots in the recurrence op (attention
    // output, final-state block and checkpoint block are unchanged) so an external recorder can
    // fill them separately. Flag off (0) is the default.
    GGML_API void ggml_gated_delta_net_set_no_record(struct ggml_tensor * gdn, bool no_record);
    GGML_API bool ggml_gated_delta_net_get_no_record(const struct ggml_tensor * gdn);

    // GDP linear attention (Mistral 5 Nano): R rank-1 delta-rule updates per token on one D x Dv state per head, in
    // one op (D = key width 128, Dv = value width 64, R = 3 updates). Per head and token n of a sequence:
    //   S <- exp(decay[h,n]) * S                 (decay only on the first update; decay is a log, <= 0)
    //   for a in 0..R-1:  S <- S + k_a ((v_a - S^T k_a) * beta_a)^T
    //   out = S^T q / sqrt(D)                    (q is read after the last update; only one q per token)
    // q and k are expected L2-normalised by the caller (the op does not normalise). Same maths as running
    // ggml_gated_delta_net R times per token on a zero-padded D x D state, without the padding (exact in real
    // arithmetic; see tests/gdp_net_ref.py and the CPU reference in ggml-cpu/gdp-net.cpp).
    //
    //   q     : [D, H, N]        N = n_seqs * T tokens, sequence-major (token n = seq * T + t); rows contiguous
    //   k     : [D, H, R, N]     update-minor within a token (the layout of the conv output split); rows contiguous
    //   v     : [Dv, H, R, N]    same; rows contiguous
    //   beta  : [H, R, N]        contiguous
    //   decay : [H, N]           contiguous, log of the decay factor
    //   state : [D, Dv, H, n_seqs]  initial state; element (i, j) at i + D*j: row j = column j of S, contiguous over the key index
    //
    // result [Dv*H, N + n_snap*D*n_seqs] F32: the attention rows [Dv, H, N] (index (n*H + h)*Dv + j), then n_snap
    // state snapshots of D*Dv*H*n_seqs floats each, most recent first: slot 0 = the state after the sequence's last
    // token, slot s = s tokens back. A sequence shorter than n_snap leaves its older slots untouched. Rollback of
    // rejected draft tokens = keep slot s. Same convention as ggml_gated_delta_net emit_mode 0.
    // ggml_gdp_net_set_seq_len gives each sequence its own length (<= T); tokens past it are skipped, their
    // attention rows are zero, and slots count back from the sequence's own last token.
    GGML_API struct ggml_tensor * ggml_gdp_net(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * beta,
            struct ggml_tensor  * decay,
            struct ggml_tensor  * state,
            int64_t               n_snap);

    // lens: I32 [n_seqs], 0 <= lens[s] <= T = N / n_seqs. Without it every sequence has T tokens.
    GGML_API void ggml_gdp_net_set_seq_len(struct ggml_tensor * gdp, struct ggml_tensor * lens);

    // limits enforced by the validator
    #define GGML_GDP_MAX_SNAP 64            // n_snap
    #define GGML_GDP_MAX_TOKENS_PER_SEQ (1 << 20) // T

    // Deferred tape-folding + single-kernel SMEM-fused GDP mode (op_params[1] on GGML_OP_GDP_NET).
    // Strictly bounded to verify/decode batches (0 <= T <= max_tape <= GGML_GDP_TAPE_MAX_TOK); T == 0 is flush-only.
    #define GGML_GDP_MODE_STANDARD       0
    #define GGML_GDP_MODE_TAPEFOLD       1
    #define GGML_GDP_TAPE_MAX_TOK        8
    #define GGML_GDP_TF_CTRL_STRIDE      8
    #define GGML_GDP_TF_FLAG_COMMIT_CUR  1
    #define GGML_GDP_TF_FLAG_WRITE_TAPE  2
    #define GGML_GDP_TF_TREE_MASK_BITS   0xFFu
    #define GGML_GDP_TF_TREE_PARENT_SH   8
    #define GGML_GDP_TF_TREE_PARENT_BIT  (1u << 29)

    // Compact per-token tape float count across all H heads: H * (D + R * (D + Dv) + R + 1).
    GGML_API int64_t ggml_gdp_tapefold_tape_elems_per_tok(int64_t H, int64_t D, int64_t Dv, int64_t R);

    // Fused deferred tape-fold GDP op (GGML_OP_GDP_NET with mode == GGML_GDP_MODE_TAPEFOLD):
    //   src[0]  = state       : F32 [D * Dv * H, mem_size]             (committed S_commit, updated in-place)
    //   src[1]  = conv_state  : F32 [(K_conv - 1) * C_conv, mem_size]  (committed R_commit, updated in-place)
    //   src[2]  = tape        : F32 [2 * max_tape * tape_tok, mem_size](2 ping-pong verify tape banks)
    //   src[3]  = conv_w      : F32 [K_conv, C_conv]                   (causal depthwise conv1d weights)
    //   src[4]  = ctrl        : I32 [GGML_GDP_TF_CTRL_STRIDE, S]       (per-seq control block)
    //   src[5]  = lparams     : F32 [Dv * H + 2 * H]                   (ssm_norm, dt_b, ssm_a; NULL when T == 0)
    //   src[6]  = raw_q       : F32 [D * H, N]                         (N = T * S; NULL when T == 0)
    //   src[7]  = raw_k       : F32 [D * H * R, N]                     (NULL when T == 0)
    //   src[8]  = raw_v       : F32 [Dv * H * R, N]                    (NULL when T == 0)
    //   src[9]  = raw_beta    : F32 [H * R, N]                         (NULL when T == 0)
    //   src[10] = raw_alpha   : F32 [H, N]                             (NULL when T == 0)
    //   src[11] = raw_wg      : F32 [Dv * H, N]                        (NULL when T == 0)
    // Result: F32 [Dv * H, N] gated-RMSNorm output when T > 0, or F32 [1] dummy when T == 0 (flush-only).
    GGML_API struct ggml_tensor * ggml_gdp_net_tapefold(
            struct ggml_context * ctx,
            struct ggml_tensor  * state,
            struct ggml_tensor  * conv_state,
            struct ggml_tensor  * tape,
            struct ggml_tensor  * conv_w,
            struct ggml_tensor  * ctrl,
            struct ggml_tensor  * lparams,
            struct ggml_tensor  * raw_q,
            struct ggml_tensor  * raw_k,
            struct ggml_tensor  * raw_v,
            struct ggml_tensor  * raw_beta,
            struct ggml_tensor  * raw_alpha,
            struct ggml_tensor  * raw_wg,
            int64_t               H,
            int64_t               D,
            int64_t               Dv,
            int64_t               R,
            int64_t               T,
            int64_t               max_tape,
            float                 l2_eps,
            float                 rms_eps,
            float                 decay_min);

    // The one shape / type / stride / output-size check, used by the constructor and by every backend's supports_op
    // (and so for nodes rebuilt from the wire): validates both GGML_GDP_MODE_STANDARD and GGML_GDP_MODE_TAPEFOLD.
    GGML_API bool ggml_gdp_net_valid(const struct ggml_tensor * op);

    // TurboQuant Walsh-Hadamard Transform (O(d log d) rotation for KV cache compression)
    // Applies WHT rotation to 128-element groups along ne[0]: sign1 → butterfly → sign2 → normalize
    // direction: 0 = forward (signs1 → WHT → signs2), 1 = inverse (signs2 → WHT → signs1)
    GGML_API struct ggml_tensor * ggml_turbo_wht(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                   direction,
            int                   group_size,    // 0 = auto (64 or 128 from ne[0])
            struct ggml_tensor  * scale);        // NULL = no InnerQ scaling

    // SJ-KVaRN-style sealed KV record (math: github.com/huawei-csl/KVarN; layout is this project's own).
    // One record = one (head, group of G tokens), head dim D, token-major bit-packed K and V payloads followed
    // by fp16 metadata: Kscale[D], Kzero[D], Ktok[G], Vch[D], Vscale[G], Vzero[G].
    //   K[t,d] = (qK[t,d]*Kscale[d] + Kzero[d]) * Ktok[t]
    //   V[t,d] = (qV[t,d]*Vscale[t] + Vzero[t]) * Vch[d]
    // Inputs are the rotated fp16 rows: k, v are [D*Hkv, n_groups*G] (row = token, all heads concatenated).
    // dst is I8 [rec_bytes*Hkv*n_groups]. Records are ordered (group, head).
    GGML_API size_t ggml_sj_kvarn_rec_bytes(int32_t D, int32_t G, int32_t bits_k, int32_t bits_v);

    GGML_API struct ggml_tensor * ggml_sj_kvarn_seal(
            struct ggml_context * ctx,
            struct ggml_tensor  * dst,        // I8 view of the body pool receiving the records
            struct ggml_tensor  * k,          // F16 [D*Hkv, n_groups*G]
            struct ggml_tensor  * v,          // F16 [D*Hkv, n_groups*G]
            int32_t               D,
            int32_t               G,
            int32_t               bits_k,
            int32_t               bits_v,
            int32_t               iters);     // variance-balancing iterations (16)

    // Descriptor-driven seal for the decode graph: k, v are the full ring tensors [D*Hkv, S+cap] (rows S..S+cap-1
    // hold position p at S + (p-S) % cap), dst is the whole body pool (I8, n_groups_pool*Hkv records). The op reads
    // desc (I32, ggml_sj_kvarn_desc) at run time and seals the groups covering positions [B_OLD, B) into records
    // (B_OLD-S)/G .. (B-S)/G - 1; the rest of the pool is left untouched. n_groups_max bounds the per-call work
    // (the launch size is static so the graph can be reused); (B - B_OLD)/G must not exceed it.
    GGML_API struct ggml_tensor * ggml_sj_kvarn_seal_dyn(
            struct ggml_context * ctx,
            struct ggml_tensor  * dst,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * desc,
            int32_t               D,
            int32_t               G,
            int32_t               bits_k,
            int32_t               bits_v,
            int32_t               iters,
            int32_t               n_groups_max);

    // descriptor entries for ggml_flash_attn_ext_set_sj_kvarn
    enum ggml_sj_kvarn_desc {
        GGML_SJKVARN_DESC_S        = 0,  // sink size (exact positions [0,S))
        GGML_SJKVARN_DESC_CAP      = 1,  // ring capacity (rows S..S+cap-1 of k/v)
        GGML_SJKVARN_DESC_B        = 2,  // sealed end (positions [S,B) are in body)
        GGML_SJKVARN_DESC_N        = 3,  // visible end (positions [0,N) exist)
        GGML_SJKVARN_DESC_QPOS0    = 4,  // position of the first query row
        GGML_SJKVARN_DESC_G        = 5,
        GGML_SJKVARN_DESC_D        = 6,
        GGML_SJKVARN_DESC_RECBYTES = 7,
        GGML_SJKVARN_DESC_HKV      = 8,
        GGML_SJKVARN_DESC_B_OLD    = 9,  // sealed end before this ubatch (ggml_sj_kvarn_seal_dyn seals [B_OLD, B))
        GGML_SJKVARN_DESC_TYPE_K   = 10, // sink/ring ggml_type
        GGML_SJKVARN_DESC_TYPE_V   = 11,
        GGML_SJKVARN_DESC_BODY_TYPE = 12, // 0 = SJ-KVaRN, TURBO4_0 = stored-domain Turbo4
        GGML_SJKVARN_DESC_SINK_TYPE = 13, // 0 inherits staging; F16 uses appended sink storage
        GGML_SJKVARN_DESC_TABLE    = 14, // 0: group g is body record g; 1: paged pool, group g is record desc[GGML_SJKVARN_DESC_N_ENTRIES + g]
        GGML_SJKVARN_DESC_N_ENTRIES = 16,
    };

    // DeepSeek V4 Lightning Indexer
    GGML_API struct ggml_tensor * ggml_lightning_indexer(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * weights,
            struct ggml_tensor  * mask);

    // Sparse multi-query attention over picked rows (Mistral 5 Nano "DSA" layers, lane M5-ATTN).
    // H query heads (16) of D (256) share ONE key/value head. No positional encoding. Each query token attends
    // only to the positions listed in its row of `indices`; nothing else is read.
    //   q        F32 [D, H, T, ns]   queries (already in the cache basis, e.g. after ggml_turbo_wht for SJ-KVaRN)
    //   k, v     F16/Q8_0/TQ6_0 [D, rows, 1, ns]  the EXACT rows of the SJ-KVaRN cache (sink + ring, see
    //            ggml_flash_attn_ext_set_sj_kvarn); with no body they are the whole cache (S = 0, cap = rows)
    //   indices  I32 [topk, T, 1, ns]  absolute positions, any order, -1 = unused; positions >= the query's
    //            causal bound min(N, QPOS0 + t + 1) are ignored (so the unused slots of ggml_top_k, which point at
    //            masked keys, need no -1 fix up)
    //   desc     I32 [desc_len, ns]  ggml_sj_kvarn_desc rows, one per stream (S, CAP, B, N, QPOS0, G, D, RECBYTES, ...)
    // dst F32 [D, H, T, ns]: softmax(scale * q.K[p]) over the valid picks, applied to V[p]. No valid pick -> zeros.
    // Picks are processed in ascending position order (result does not depend on the order top-k returned them).
    GGML_API struct ggml_tensor * ggml_sparse_mqa(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * v,
            struct ggml_tensor  * indices,
            struct ggml_tensor  * desc,
            float                 scale);

    // sealed body: positions S <= p < B live in SJ-KVaRN records of `body` (same pool, table and record layout as
    // ggml_flash_attn_ext_set_sj_kvarn); picks in the sink or the ring are read from k / v. group = G, the tokens per
    // record. The body format (scalar, trellis, Turbo) is read from body->op_params[7] as the cache sets it. The CUDA
    // kernel takes only scalar bodies, bits 4/4, G = 128, D = 256; the CPU reference takes scalar and trellis bodies.
    // A descriptor that disagrees with these parameters (G, D, record bytes, table length, record or ring bounds) makes
    // the stream's output zeros: nothing is read outside k, v, body or desc.
    GGML_API void ggml_sparse_mqa_set_sj_kvarn(
            struct ggml_tensor * a,
            struct ggml_tensor * body,
            int32_t              bits_k,
            int32_t              bits_v,
            int32_t              group);

    GGML_API bool ggml_sparse_mqa_is_sj_kvarn(const struct ggml_tensor * a);

    // The shape / type / stride / size check of the CPU reference (also its supports_op): types, shapes, element strides,
    // view offsets and base addresses aligned for scalar loads, K and V rows packed or strided but never overlapping, H = 16
    // and D = 256, topk in [1, 4096], T and ns in 64-bit (T, ns <= 65535, ns*T*next_pow2(topk) <= 2^28), desc length >=
    // GGML_SJKVARN_DESC_N_ENTRIES, a body only as a CONTIGUOUS I8 run of whole records (scalar or trellis format) with the
    // parameters set by ggml_sparse_mqa_set_sj_kvarn. CUDA adds 16-byte alignment, F16/Q8_0 rows, scalar 4/4, G = 128
    // (ggml-sparse-mqa.h, ggml_sparse_mqa_cuda_ok).
    GGML_API bool ggml_sparse_mqa_valid(const struct ggml_tensor * op);

    // Top-k selection for ggml_sparse_mqa, built from ggml_lightning_indexer (Q8_0 keys [128, 1, n_kv, ns] on CUDA take
    // the INT8 tensor-core scorer for >= 8 tokens and the DP4A scorer below that) + ggml_top_k. mask is the range mask of
    // ggml_lightning_indexer (I32 [2, T, 1, ns] = [0, causal bound)). The T tokens are scored in tiles so that a tile's
    // F32 scores [n_kv, tile, 1, ns] stay under max_score_bytes (0 = 512 MiB; at least one token's scores, 4*n_kv*ns bytes, or it asserts). Returns I32 [topk, T, 1, ns].
    GGML_API struct ggml_tensor * ggml_sparse_mqa_select(
            struct ggml_context * ctx,
            struct ggml_tensor  * q,
            struct ggml_tensor  * k,
            struct ggml_tensor  * weights,
            struct ggml_tensor  * mask,
            int32_t               topk,
            size_t                max_score_bytes);

    // Prefill batches: true when the per-query gather is expected to beat a masked tiled pass (flash attention over the
    // whole context with a top-k mask) at this context depth. The crossover is a measured setting: GGML_SMQA_XOVER
    // (tokens of depth, default 8192 = an ESTIMATE from arithmetic, 0 = always gather, -1 = never gather).
    GGML_API bool ggml_sparse_mqa_prefer_gather(int64_t depth, int64_t n_tokens, int64_t topk);

    // Fused QSA k-pool update: mean over kpool raw rows -> RMSNorm -> RoPE -> scatter into pooled cache.
    // Writes pooled rows in-place through the returned view tensor; skips entries with dst_rows[p] < 0.
    // true when the fused op can read a raw key history of type `raw` and write a pool of type `pooled` (F16 or Q8_0 each);
    // any other cache type (e.g. the exact F32 cache of the encoder's KL polish) must take the unfused pooling graph
    GGML_API bool ggml_qsa_pool_update_types_ok(enum ggml_type raw, enum ggml_type pooled);

    GGML_API struct ggml_tensor * ggml_qsa_pool_update(
            struct ggml_context * ctx,
            struct ggml_tensor  * pooled,
            struct ggml_tensor  * raw,
            struct ggml_tensor  * norm_w,
            struct ggml_tensor  * src_idxs,
            struct ggml_tensor  * dst_rows,
            struct ggml_tensor  * pos,
            struct ggml_tensor  * freq_factors,
            float                 eps_norm,
            int32_t               n_dims,
            int32_t               rope_mode,
            int32_t               n_ctx_orig,
            float                 freq_base,
            float                 freq_scale,
            float                 ext_factor,
            float                 attn_factor,
            float                 beta_fast,
            float                 beta_slow,
            const int32_t       * sections,
            int32_t               n_offs,
            bool                  truncate);

    // DeepSeek V4 hyper-connections (ref. https://arxiv.org/pdf/2512.24880)
    //
    // hc_comb: mixes [(2 + hc)*hc, n_tokens], scale [3], base [(2 + hc)*hc]
    //          -> [dst_hc, src_hc, n_tokens]
    // logits[dst, src, t] = mixes[2*hc + dst + hc*src, t]*scale[2]
    //                         + base[2*hc + dst + hc*src]
    // Softmax over dst, add eps, normalize over src, then repeat normalization
    // over dst followed by src for iterations 1 through n_iter - 1.
    GGML_API struct ggml_tensor * ggml_dsv4_hc_comb(
            struct ggml_context * ctx,
            struct ggml_tensor  * mixes,
            struct ggml_tensor  * scale,
            struct ggml_tensor  * base,
            float                 eps,
            int32_t               n_iter);

    // hc_pre: x [n_embd, hc, n_tokens], weights [hc, n_tokens] -> [n_embd, n_tokens]
    //   result[i, t] = sum_h x[i, h, t]*weights[h, t]
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * weights);

    // hc_pre with a per-element gate (Qwen3.8-Flash-Next): gate [n_embd, hc, n_tokens]
    //   result[i, t] = scale*sum_h x[i, h, t]*sigmoid(gate[i, h, t])
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_pre_gated(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * gate,
            float                 scale);

    // hc_post: x [n_embd, n_tokens], residual [n_embd, hc, n_tokens],
    //          post [hc, n_tokens], comb [dst_hc, src_hc, n_tokens]
    //          -> [n_embd, hc, n_tokens]
    //   result[i, dst, t] = x[i, t]*post[dst, t]
    //                       + sum_src residual[i, src, t]*comb[dst, src, t]
    //   comb == NULL uses the identity: result[i, dst, t] = x[i, t]*post[dst, t] + residual[i, dst, t]
    //
    GGML_API struct ggml_tensor * ggml_dsv4_hc_post(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * residual,
            struct ggml_tensor  * post,
            struct ggml_tensor  * comb);

    // [HCFUSED] Flash-Next hyper-connection mix in two ops (LLAMA_HC_FUSED=1 in the model, default off).
    // Same math as rms_norm(x)*w_norm -> W_down -> scale -> silu -> W_up -> gated mean, plus the W_inject scatter
    // weights, with the per-stream norm folded into the down pass and the gate folded into the up pass.
    //
    // hc_down: x [n_embd, hc, T] f32, w_norm [n_embd, hc] f32, w_down [hc*n_embd, R] bf16 or q8_0,
    //          w_inject [hc*n_embd, hc] bf16 or q8_0 or NULL  ->  1-D f32 of (R + hc_inj + hc)*T, hc_inj = w_inject ? hc : 0
    //   xn[s*n_embd + i, t] = x[i, s, t] * r[s, t] * w_norm[i, s],  r[s, t] = 1/sqrt(mean_i x[i, s, t]^2 + eps)
    //   segment 0, [R, T]:      act[k, t] = silu(lo_scale * sum_j w_down[j, k] * xn[j, t])
    //   segment 1, [hc_inj, T]: inj[h, t] = 2*sigmoid(inj_scale * sum_j w_inject[j, h] * xn[j, t])
    //   segment 2, [hc, T]:     r[s, t]
    GGML_API struct ggml_tensor * ggml_dsv4_hc_down(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * w_norm,
            struct ggml_tensor  * w_down,
            struct ggml_tensor  * w_inject,
            float                 eps,
            float                 lo_scale,
            float                 inj_scale);

    // hc_up: x, w_norm as above, down = the hc_down result, w_up [R, hc*n_embd] bf16, q8_0 or q6_K -> [n_embd, T] f32
    //   result[i, t] = out_scale * sum_s xn[s*n_embd + i, t] * sigmoid(sum_k w_up[k, s*n_embd + i] * act[k, t])
    GGML_API struct ggml_tensor * ggml_dsv4_hc_up(
            struct ggml_context * ctx,
            struct ggml_tensor  * x,
            struct ggml_tensor  * w_norm,
            struct ggml_tensor  * down,
            struct ggml_tensor  * w_up,
            float                 out_scale);
    // top-k sparse attention mask: keep the mask cells of the live picks and the extra cells, set the rest to -inf
    //
    // mask:   [n_kv,    m1,  m2,  m3]  f16 or f32, broadcast to the rows of top_k
    // top_k:  [n_top,   ne1, ne2, ne3] i32, picks of each row
    // score:  [n_pick,  ne1, ne2, ne3] f32, can be NULL: a pick is live when its score is above -inf, else every pick is live
    // blocks: [n_blk,   n_pick]        i32, can be NULL: the member cells of each pick, else a pick is a cell
    // extra:  [n_extra, ne1, ne2, ne3] i32, can be NULL: cells of each row kept without a pick
    // res:    [n_kv,    ne1, ne2, ne3] same type as mask
    //
    // res[c, i] = mask[c, i % m] when c is a cell of a live pick of row i or an extra cell of row i, else -inf
    // picks and cells out of range are skipped
    //
    GGML_API struct ggml_tensor * ggml_top_k_mask(
            struct ggml_context * ctx,
            struct ggml_tensor  * mask,
            struct ggml_tensor  * top_k,
            struct ggml_tensor  * score,
            struct ggml_tensor  * blocks,
            struct ggml_tensor  * extra);

    // Packed 1-bit top-k sparse attention mask from causal/range bounds (built on GGML_OP_TOP_K_MASK, op_params[0] = 3):
    // mrange: [2,      m1,  m2,  m3]  i32, per-row half-open visible cell range [lo, hi)
    // top_k:  [n_top,  ne1, ne2, ne3] i32, selected cell indices of each row
    // n_kv:   total KV cells (multiple of 32)
    // res:    [n_kv/32, ne1, ne2, ne3] i32, bit (c & 31) of word (c >> 5) is 1 iff c is in top_k and lo <= c < hi
    GGML_API struct ggml_tensor * ggml_top_k_mask_packed_mrange(
            struct ggml_context * ctx,
            struct ggml_tensor  * mrange,
            struct ggml_tensor  * top_k,
            int64_t               n_kv);

    // Packed 32-bit grammar bitmask apply (built on GGML_OP_TOP_K_MASK, op_params[0] = 1):
    // logits:  [n_vocab, n_rows] f32
    // bitmask: [(n_vocab + 31)/32, n_rows] i32 (bit b of word w == 1 keeps token 32*w+b, else -inf)
    // res:     [n_vocab, n_rows] f32
    GGML_API struct ggml_tensor * ggml_sampler_grammar_bitmask(
            struct ggml_context * ctx,
            struct ggml_tensor  * logits,
            struct ggml_tensor  * bitmask);

    // Multi-row exact sparse penalties apply (built on GGML_OP_TOP_K_MASK, op_params[0] = 2):
    // logits:     [n_vocab, n_rows] f32
    // step_meta:  [4, n_rows] i32 (row r: [step_add, step_evict, extra_id, hdr]; hdr[0]=n_base, hdr[1]=n_extra)
    // base_table: [2, cap_base] i32 (col i < n_base: [token_id, base_count])
    // res:        [n_vocab, n_rows] f32 (exact IEEE-754 F32 parity with llama_sampler_penalties_apply)
    GGML_API struct ggml_tensor * ggml_sampler_penalties_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * logits,
            struct ggml_tensor  * step_meta,
            struct ggml_tensor  * base_table,
            float                 penalty_repeat,
            float                 penalty_freq,
            float                 penalty_present);

    // Pack top-k pool/block cell selections + optional tail cells into per-group deduplicated,
    // ascending cell lists [n_res], optional 1-bit row masks [n_res/32, n_group], and exact
    // live counts [1] in a plane-major I32 buffer: [sel_rows | sel_bits? | counts].
    // Contract: callers that require lossless packing must choose n_res >= min(n_kv, n_group*(K*kpool + n_extra)).
    // If distinct selected cells exceed n_res, both CPU and CUDA truncate by keeping the smallest n_res cell ids.
    GGML_API struct ggml_tensor * ggml_top_k_rows_packed(
            struct ggml_context * ctx,
            struct ggml_tensor  * top_k,
            struct ggml_tensor  * score,
            struct ggml_tensor  * blocks,
            struct ggml_tensor  * extra,
            int64_t               n_kv,
            int64_t               n_res,
            int32_t               n_group,
            bool                  emit_bits);

    // Sample one index per row from softmax(logits): argmax_i (logits[i, r] + Gumbel(key[r], i)) with counter-based noise
    // (Philox4x32-10 keyed by keys[0..1, r], see ggml-gumbel-rng.h; CPU and CUDA draw identical noise).
    // logits: F32 [n, rows] contiguous; keys: I32 [2, rows] contiguous; result: I32 [1, rows]. NaN logits never win. Scores are formed in double, so large |logit| keeps its noise; ties go to the lowest index.
    // Exact in distribution (Gumbel-max trick), not the same token as the inverse-CDF sampler for the same random number.
    GGML_API struct ggml_tensor * ggml_gumbel_sample(
            struct ggml_context * ctx,
            struct ggml_tensor  * logits,
            struct ggml_tensor  * keys);

    GGML_API struct ggml_tensor * ggml_top_k_rows_packed_rows(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed);

    GGML_API struct ggml_tensor * ggml_top_k_rows_packed_bits(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed);

    GGML_API struct ggml_tensor * ggml_top_k_rows_packed_counts(
            struct ggml_context * ctx,
            struct ggml_tensor  * packed);

    // Fused Qwen4 strided attention gate: dst = cur * sigmoid(gate(q_full)),
    // where q_full holds interleaved [q_head(head_dim), gate_head(head_dim)] per head.
    GGML_API struct ggml_tensor * ggml_qwen4_attn_gate_mul(
            struct ggml_context * ctx,
            struct ggml_tensor  * cur,
            struct ggml_tensor  * q_full,
            int32_t               head_dim);

    // Fused Qwen4 MTP pre-eh_proj combiner: RMSNorm(token, w_enorm) repeated across hc streams
    // concatenated along dim 0 with per-stream RMSNorm(hidden, w_hnorm), with optional pre-Hadamard scale su_eh.
    GGML_API struct ggml_tensor * ggml_qwen4_mtp_comb(
            struct ggml_context * ctx,
            struct ggml_tensor  * token,
            struct ggml_tensor  * hidden,
            struct ggml_tensor  * w_enorm,
            struct ggml_tensor  * w_hnorm,
            struct ggml_tensor  * su_eh,
            float                 eps,
            int32_t               hc);

    // Fused DFlash2 per-block causal 1D grouped convolution with dynamic + base kernels.
    GGML_API struct ggml_tensor * ggml_dflash2_conv(
            struct ggml_context * ctx,
            struct ggml_tensor  * hidden,
            struct ggml_tensor  * dynamic,
            struct ggml_tensor  * base,
            int32_t               n_blocks,
            int32_t               kernel_size,
            int32_t               group_size,
            int32_t               side);

#define GGML_M5_RES_MAX_EMBD 8192 // widest n_embd the fused op accepts (Nano 3072)

    // [M5-RES] Mistral 5 Nano (NemoChonk) three-stream residual, fused: the WRITE of one sublayer and the READ + RMS norm of
    // the next one (up to two reads: the attention read and the shortcut-MoE read) in one op.
    //
    //   S' [s]  = sum_i mix[s, i]*S[i] + wscale[s]*u            (write; mix is the 3x3 retention matrix, in the GGUF diagonal)
    //   xn_j    = rms_norm(sum_s rd_j[s]*S'[s]) * gamma_j        (read j = 0, 1; RMS over n_embd, eps)
    //
    // streams: F32 [n_embd, 3, n_tokens]; any element strides (a stream-innermost [3, n_embd*n_tokens] tensor passes as the
    //          permuted view with nb = {12, 4, 12*n_embd}); the stream index is the second dimension
    // update:  F32 [n_embd, n_tokens] with nb[0] == 4, or NULL = read only (S' = S, nothing is written back)
    // mix:     F32 [3, 3] (ne exactly {3, 3, 1, 1}), mix[o*3 + i] = coefficient of input stream i in output stream o (ggml ne = {3 in, 3 out}); NULL if update is NULL
    // wscale:  F32 [3] (ne {3, 1, 1, 1}); NULL if update is NULL
    // rd0, rd1: F32 [3] read weights; gamma0, gamma1: F32 [n_embd] norm weights. rd1 and gamma1 are NULL or both set.
    //
    // result: F32 [n_embd, 3*(update != NULL) + n_read, n_tokens], contiguous. With an update, slots 0..2 are the new
    // streams S' and slots 3.. the normalized reads; without one, only the reads. Use ggml_m5_res_streams / ggml_m5_res_read.
    // No accumulation order is promised beyond sequential float adds (stream 0, 1, 2); the sum of squares is a block reduction.
    GGML_API struct ggml_tensor * ggml_m5_res(
            struct ggml_context * ctx,
            struct ggml_tensor  * streams,
            struct ggml_tensor  * update,
            struct ggml_tensor  * mix,
            struct ggml_tensor  * wscale,
            struct ggml_tensor  * rd0,
            struct ggml_tensor  * gamma0,
            struct ggml_tensor  * rd1,
            struct ggml_tensor  * gamma1,
            float                 eps);

    // views of a ggml_m5_res result: the new streams [n_embd, 3, n_tokens] and read j as [n_embd, n_tokens]
    GGML_API struct ggml_tensor * ggml_m5_res_streams(struct ggml_context * ctx, struct ggml_tensor * res);
    GGML_API struct ggml_tensor * ggml_m5_res_read   (struct ggml_context * ctx, struct ggml_tensor * res, int j);

    // true if op is a well-formed GGML_OP_M5_RES (types, shapes, strides, sizes); the CPU and CUDA supports_op use it
    GGML_API bool ggml_m5_res_valid(const struct ggml_tensor * op);

    // Mistral 5 Nano routed experts (M5-MOE): per route up (K1 -> F), clamped squared ReLU, down (F -> K1); NO gate matrix.
    //   act(z) = relu(limit * tanh(z / limit))^2          (limit = squared_relu_tanh_clamp_scale = 16; a soft clamp)
    // One op, three modes (op_params[0], ggml_m5_moe_mode); all F32 activations, contiguous. Maths and the plain-op equivalent: tests/m5_moe_ref.py.
    //
    // GGML_M5_MOE_EXPERTS: for every (route r, token t), unweighted: Y[:, r, t] = scale_dn * down_e . act(scale_up * up_e . x[:, t])
    //   with e = the route's id in its group; a route no group owns (id < 0 or >= E in every group) gets zeros. Up to two groups
    //   (the hot and the cold bucket of a layer), each with its own weights, ids and format; a route belongs to at most one group
    //   (group 0 wins). x [K1, T]; per group (struct ggml_m5_moe_group):
    //     ids  I32 [R, T]: expert ids; with `map` the LOGICAL ids of the router (the same tensor for both groups) and without it
    //          the group's own ids (bucket-local ids, or MoE-cache slots, -1 for a route another group owns)
    //     map  optional F32 [n_expert + 1]: logical id -> group-local slot, -1 for the other group's experts (the maps of
    //          llama-moe-bucket.h; entry n_expert is the -1 sentinel). Done inside the op: no remap nodes in the graph
    //     up [K1, F, E_g], down [F, K1, E_g]: any weight type the backend can read, expert stride from nb[2], so an MoE-cache
    //          bank with slot ids works exactly like for mul_mat_id
    //     rs   optional F32 [R, T, 2] per-route output scales gathered by the caller (row 0 multiplies the up output before the
    //          activation, row 1 the down output)
    //   Result Y [K1, R, T]: the layout of the mul_mat_id down output, so routes can be added to other passes.
    // GGML_M5_MOE_ACT: result = act(src) elementwise (the prefill path: plain mul_mat_id, this op, plain mul_mat_id).
    // GGML_M5_MOE_REDUCE: out[:, t] = norm(sum_r w[r, t] * (y0[:, r, t] + y1[:, r, t])), routes added in ascending order;
    //   norm = rms_norm(.., eps) * norm_w when norm_w is given. y1 and norm_w optional.
    enum ggml_m5_moe_mode { GGML_M5_MOE_EXPERTS = 0, GGML_M5_MOE_ACT = 1, GGML_M5_MOE_REDUCE = 2 };

    struct ggml_m5_moe_group {
        struct ggml_tensor * ids;
        struct ggml_tensor * map;   // optional
        struct ggml_tensor * up;
        struct ggml_tensor * down;
        struct ggml_tensor * rs;    // optional
    };

    // g1 may be NULL (one group)
    GGML_API struct ggml_tensor * ggml_m5_moe_experts(
            struct ggml_context            * ctx,
            struct ggml_tensor             * x,
            const struct ggml_m5_moe_group * g0,
            const struct ggml_m5_moe_group * g1,
            float                            limit);

    GGML_API struct ggml_tensor * ggml_m5_moe_act(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            float                 limit);

    GGML_API struct ggml_tensor * ggml_m5_moe_reduce(
            struct ggml_context * ctx,
            struct ggml_tensor  * y0,
            struct ggml_tensor  * y1,
            struct ggml_tensor  * wts,
            struct ggml_tensor  * norm_w,
            float                 eps);

    GGML_API int32_t ggml_m5_moe_mode(const struct ggml_tensor * t);

    // The one per-mode validator (sources present, types, dims > 0, layout, extents, destination shape). The constructors assert it
    // and every backend's supports_op calls it first: a graph that arrives without the constructors (RPC deserialisation) is checked too.
    GGML_API bool ggml_m5_moe_valid(const struct ggml_tensor * t);

    // custom operators

    typedef void (*ggml_custom1_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, int ith, int nth, void * userdata);
    typedef void (*ggml_custom2_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, const struct ggml_tensor * b, int ith, int nth, void * userdata);
    typedef void (*ggml_custom3_op_t)(struct ggml_tensor * dst , const struct ggml_tensor * a, const struct ggml_tensor * b, const struct ggml_tensor * c, int ith, int nth, void * userdata);

#define GGML_N_TASKS_MAX (-1)
    // n_tasks == GGML_N_TASKS_MAX means to use max number of tasks

    GGML_API struct ggml_tensor * ggml_map_custom1(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            ggml_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom1_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            ggml_custom1_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom2(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            ggml_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom2_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            ggml_custom2_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom3(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            ggml_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_map_custom3_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * c,
            ggml_custom3_op_t     fun,
            int                   n_tasks,
            void                * userdata);

    typedef void (*ggml_custom_op_t)(struct ggml_tensor * dst, int ith, int nth, void * userdata);

    // Internal ops
    //
    // With fun == NULL the node is an internal op: userdata must point to a null-terminated string that identifies
    // an op implemented in the backends (e.g. "ggml_internal_saxpy"). The string must outlive the graph.
    //
    // Internal ops work like the regular ops: the CPU backend implements all of them, the other backends report
    // the ones they implement in supports_op. They are not part of the API and can change or be removed at any time.

#define GGML_INTERNAL_OP_PARAMS 8
    // the params of an internal op are stored in the op_params of the node, starting at this index

    GGML_API struct ggml_tensor * ggml_custom_4d(
            struct ggml_context * ctx,
            enum ggml_type        type,
            int64_t               ne0,
            int64_t               ne1,
            int64_t               ne2,
            int64_t               ne3,
            struct ggml_tensor ** args,
            int                   n_args,
            ggml_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    GGML_API struct ggml_tensor * ggml_custom_inplace(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor ** args,
            int                   n_args,
            ggml_custom_op_t      fun,
            int                   n_tasks,
            void                * userdata);

    // Busy-wait operator for scheduling and backend testing.
    GGML_API struct ggml_tensor * ggml_sleep(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,   // wait after this tensor has executed, return value is simply a full view of this tensor
            int32_t               us); // amount of time to wait in microseconds

    // loss function

    GGML_API struct ggml_tensor * ggml_cross_entropy_loss(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // logits
            struct ggml_tensor  * b); // labels

    GGML_API struct ggml_tensor * ggml_cross_entropy_loss_back(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,  // logits
            struct ggml_tensor  * b,  // labels
            struct ggml_tensor  * c); // gradients of cross_entropy_loss result

    // AdamW optimizer step
    // Paper: https://arxiv.org/pdf/1711.05101v3.pdf
    // PyTorch: https://pytorch.org/docs/stable/generated/torch.optim.AdamW.html
    GGML_API struct ggml_tensor * ggml_opt_step_adamw(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * m,
            struct ggml_tensor  * v,
            struct ggml_tensor  * adamw_params); // parameters such as the learning rate

    // stochastic gradient descent step (with weight decay)
    GGML_API struct ggml_tensor * ggml_opt_step_sgd(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * grad,
            struct ggml_tensor  * sgd_params); // alpha, weight decay

    // build forward multiple tensors and select one of them for computing
    // this is useful for creating graphs that have constant topology but compute different things based on the input
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    //
    // nodes:
    //   | - build forward into the graph but do not compute
    //   c - build forward into the graph and compute
    //
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //    |  |  ...  c  ...  |
    //   [0  1  ... idx ...  n-1]        <-- ggml_build_forward_select(..., n, idx)
    //               c
    //               c
    //
    // example:
    //   struct ggml_tensor * curs[3];
    //
    //   curs[0]  = compute0(...);
    //   curs[1]  = compute1(...);
    //   curs[2]  = compute2(...);
    //
    //   int idx = select_branch(some_input);
    //
    //   struct ggml_tensor * out = ggml_build_forward_select(cgraph, curs, 3, idx);
    //
    GGML_API struct ggml_tensor * ggml_build_forward_select(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor ** tensors,
            int                   n_tensors,
            int                   idx);

    GGML_API void ggml_build_forward_expand(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor  * tensor);

    // add the tensor and its parents to the graph without marking them for compute
    // the flag is set later, when the tensor is reached from a node that computes
    GGML_API void ggml_build_forward_order(
            struct ggml_cgraph  * cgraph,
            struct ggml_tensor  * tensor);

    GGML_API void ggml_build_backward_expand(
            struct ggml_context *  ctx,        // context for gradient computation
            struct ggml_cgraph  *  cgraph,
            struct ggml_tensor  ** grad_accs);

    // graph allocation in a context
    GGML_API struct ggml_cgraph * ggml_new_graph       (struct ggml_context * ctx); // size = GGML_DEFAULT_GRAPH_SIZE, grads = false
    GGML_API struct ggml_cgraph * ggml_new_graph_custom(struct ggml_context * ctx, size_t size, bool grads);
    GGML_API struct ggml_cgraph * ggml_graph_dup       (struct ggml_context * ctx, struct ggml_cgraph * cgraph, bool force_grads);
    GGML_API void                 ggml_graph_cpy       (struct ggml_cgraph * src, struct ggml_cgraph * dst);
    GGML_API void                 ggml_graph_reset     (struct ggml_cgraph * cgraph); // set regular grads + optimizer momenta to 0, set loss grad to 1
    GGML_API void                 ggml_graph_clear     (struct ggml_cgraph * cgraph);
    // rebuild the leaf list, hash set and use counts from the current nodes (same order) after their sources were edited in place
    GGML_API void                 ggml_graph_rebuild   (struct ggml_cgraph * cgraph);

    GGML_API int                   ggml_graph_size   (struct ggml_cgraph * cgraph);
    GGML_API struct ggml_tensor *  ggml_graph_node   (struct ggml_cgraph * cgraph, int i); // if i < 0, returns nodes[n_nodes + i]
    GGML_API struct ggml_tensor ** ggml_graph_nodes  (struct ggml_cgraph * cgraph);
    GGML_API int                   ggml_graph_n_nodes(struct ggml_cgraph * cgraph);

    GGML_API void   ggml_graph_add_node(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor);

    GGML_API size_t ggml_graph_overhead(void);
    GGML_API size_t ggml_graph_overhead_custom(size_t size, bool grads);

    GGML_API struct ggml_tensor * ggml_graph_get_tensor  (const struct ggml_cgraph * cgraph, const char * name);
    GGML_API struct ggml_tensor * ggml_graph_get_grad    (const struct ggml_cgraph * cgraph, const struct ggml_tensor * node);
    GGML_API struct ggml_tensor * ggml_graph_get_grad_acc(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node);

    // print info and performance information for the graph
    GGML_API void ggml_graph_print(const struct ggml_cgraph * cgraph);

    // dump the graph into a file using the dot format
    GGML_API void ggml_graph_dump_dot(const struct ggml_cgraph * gb, const struct ggml_cgraph * cgraph, const char * filename);

    // TODO these functions were sandwiched in the old optimization interface, is there a better place for them?
    typedef void (*ggml_log_callback)(enum ggml_log_level level, const char * text, void * user_data);

    // Set callback for all future logging events.
    // If this is not called, or NULL is supplied, everything is output on stderr.
    GGML_API void ggml_log_get(ggml_log_callback * log_callback, void ** user_data);
    GGML_API void ggml_log_set(ggml_log_callback   log_callback, void *  user_data);

    // one-shot ("logged once") log lines: a muted trial pass (common --fit) starts a new epoch when it ends,
    // so a line first reached while muted prints again from the real run; log-only, never gate behaviour on it
    GGML_API int  ggml_log_once_epoch(void);
    GGML_API void ggml_log_once_new_epoch(void);

    GGML_API struct ggml_tensor * ggml_set_zero(struct ggml_tensor * tensor);

    //
    // quantization
    //

    // - ggml_quantize_init can be called multiple times with the same type
    //   it will only initialize the quantization tables for the first call or after ggml_quantize_free
    //   automatically called by ggml_quantize_chunk for convenience
    //
    // - ggml_quantize_free will free any memory allocated by ggml_quantize_init
    //   call this at the end of the program to avoid memory leaks
    //
    // note: these are thread-safe
    //
    GGML_API void ggml_quantize_init(enum ggml_type type);
    GGML_API void ggml_quantize_free(void);

    // some quantization type cannot be used without an importance matrix
    GGML_API bool ggml_quantize_requires_imatrix(enum ggml_type type);

    // calls ggml_quantize_init internally (i.e. can allocate memory)
    GGML_API size_t ggml_quantize_chunk(
            enum ggml_type   type,
               const float * src,
                      void * dst,
                   int64_t   start,
                   int64_t   nrows,
                   int64_t   n_per_row,
               const float * imatrix);

#ifdef __cplusplus
    // restrict not standard in C++
#    if defined(__GNUC__)
#        define GGML_RESTRICT __restrict__
#    elif defined(__clang__)
#        define GGML_RESTRICT __restrict
#    elif defined(_MSC_VER)
#        define GGML_RESTRICT __restrict
#    else
#        define GGML_RESTRICT
#    endif
#else
#    if defined (_MSC_VER) && (__STDC_VERSION__ < 201112L)
#        define GGML_RESTRICT __restrict
#    else
#        define GGML_RESTRICT restrict
#    endif
#endif
    typedef void (*ggml_to_float_t)  (const void  * GGML_RESTRICT x, float * GGML_RESTRICT y, int64_t k);
    typedef void (*ggml_from_float_t)(const float * GGML_RESTRICT x, void  * GGML_RESTRICT y, int64_t k);

    // TODO: deprecate struct definition from the public API, replace with functions [TAG_GGML_AVOID_PUBLIC_STRUCTS]
    struct ggml_type_traits {
        const char             * type_name;
        int64_t                  blck_size;
        int64_t                  blck_size_interleave; // interleave elements in blocks
        size_t                   type_size;
        bool                     is_quantized; // whether it's a block-quantized data-type
        //bool                     needs_scale; // add this flag in the next update [TAG_GGML_VERSION_MAJOR_UPDATE]
        ggml_to_float_t          to_float;
        ggml_from_float_t        from_float_ref;
    };

    GGML_API const struct ggml_type_traits * ggml_get_type_traits(enum ggml_type type);

    // ggml threadpool
    // TODO: currently, only a few functions are in the base ggml API, while the rest are in the CPU backend
    // the goal should be to create an API that other backends can use move everything to the ggml base

    // scheduling priorities
    enum ggml_sched_priority {
        GGML_SCHED_PRIO_LOW = -1,
        GGML_SCHED_PRIO_NORMAL,
        GGML_SCHED_PRIO_MEDIUM,
        GGML_SCHED_PRIO_HIGH,
        GGML_SCHED_PRIO_REALTIME
    };

    // threadpool params
    // Use ggml_threadpool_params_default() or ggml_threadpool_params_init() to populate the defaults
    // TODO: deprecate struct definition from the public API, replace with functions [TAG_GGML_AVOID_PUBLIC_STRUCTS]
    struct ggml_threadpool_params {
        bool                cpumask[GGML_MAX_N_THREADS]; // mask of cpu cores (all-zeros means use default affinity settings)
        int                 n_threads;                   // number of threads
        enum ggml_sched_priority prio;                   // thread priority
        uint32_t            poll;                        // polling level (0 - no polling, 100 - aggressive polling)
        bool                strict_cpu;                  // strict cpu placement
        bool                paused;                      // start in paused state
    };

    struct ggml_threadpool;     // forward declaration, see ggml.c

    typedef struct ggml_threadpool * ggml_threadpool_t;

    GGML_API struct ggml_threadpool_params ggml_threadpool_params_default(int n_threads);
    GGML_API void                          ggml_threadpool_params_init   (struct ggml_threadpool_params * p, int n_threads);
    GGML_API bool                          ggml_threadpool_params_match  (const struct ggml_threadpool_params * p0, const struct ggml_threadpool_params * p1);

    // MoE always-resident expert bank: per regular expert tensor (keyed by its data pointer), which experts are also
    // held in an always-on-device bank. The regular call leaves those rows out and the expert cache never plans them.
    // in_bank may be NULL (tensor registered for the resident census only). Registration happens at model load,
    // before any compute; n_expert must be <= 512.
    GGML_API void            ggml_moe_bank_register  (const void * weight_data, int32_t layer, int32_t n_expert, const uint8_t * in_bank);
    GGML_API void            ggml_moe_bank_unregister(const void * weight_data);
    // true once some registered tensor has bank experts (a model with hot-bank tensors is loaded)
    GGML_API bool            ggml_moe_bank_any       (void);
    GGML_API void            ggml_moe_bucket_split_add_ref(int delta);
    GGML_API bool            ggml_moe_bucket_split_any(void);
    // fork AIPFIX ONEPATH: true while the CUDA expert cache's device tables carry the bank rows of every banked tensor
    // (the one path computes bank routes from them); false before the tables exist, when they were refused, or after
    GGML_API void            ggml_moe_bank_onepath_set_live(bool live);
    GGML_API bool            ggml_moe_bank_onepath_live    (void);
    // flags of a registered tensor with a bank, NULL otherwise or when GGML_MOE_BANK_SKIP=0
    GGML_API const uint8_t * ggml_moe_bank_lookup    (const void * weight_data);
    // fork AIPFIX ONEPATH: where the bank rows of a registered tensor's bank experts live (the bank tensor's data,
    // type and expert stride; slot[e] = bank row of expert e or -1). Call after ggml_moe_bank_register. ggml_moe_bank_rows
    // is false for a tensor without them (or without a bank, or with GGML_MOE_BANK_SKIP=0).
    GGML_API void            ggml_moe_bank_register_rows(const void * weight_data, const void * bank_data, int32_t bank_type,
                                                         size_t bank_nb2, const int32_t * slot);
    GGML_API bool            ggml_moe_bank_rows      (const void * weight_data, const void ** bank_data, int32_t * bank_type,
                                                      size_t * bank_nb2, const int16_t ** slot);
    // enumerate every registered tensor (ignores GGML_MOE_BANK_SKIP); returns false past the end
    GGML_API bool            ggml_moe_bank_entry     (int index, const void ** weight_data, int32_t * layer, int32_t * n_expert, const uint8_t ** in_bank);
    // resident census over the registered layers: an expert counts once, as bank when it is in the bank, else as cache
    // when every registered tensor of its layer has it resident (resident() decides). both = cache copies of bank
    // experts. Returns false when nothing is registered.
    GGML_API bool            ggml_moe_bank_census    (bool (*resident)(void * user, const void * weight_data, int32_t expert), void * user,
                                                      int32_t * layer_min, int32_t * layer_max, size_t * cache, size_t * bank, size_t * both);

#ifdef  __cplusplus
}
#endif
