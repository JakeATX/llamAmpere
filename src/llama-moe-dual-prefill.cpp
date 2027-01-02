#include "llama-moe-dual-prefill.h"

#include "llama-b1.h"
#include "llama-context.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-bucket.h"
#include "llama-moe-cache.h"
#include "llama-moe-nvme.h"
#include "llama-moe-og-cpu-kernels.h"
#include "llama-moe-ram-tier.h"

#include "ggml-aif25v3.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <numeric>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#define DP_X86 1
#include <immintrin.h>
#if defined(_MSC_VER) && !defined(__clang__)
// MSVC accepts every intrinsic without a per-function target; noinline keeps the SIMD bodies behind the CPUID check in the dispatchers
#include <intrin.h>
#define DP_TGT_AVX2   __declspec(noinline)
#define DP_TGT_AVX512 __declspec(noinline)
#define DP_INL_AVX2
#else
#include <cpuid.h>
#define DP_TGT_AVX2   __attribute__((target("avx2,fma")))
#define DP_TGT_AVX512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512dq,avx512vnni")))
#define DP_INL_AVX2   DP_TGT_AVX2
#endif
#else
#define DP_X86 0
#endif

// Mirror GGML_MMID_HEUR_NEXP_PARAM from ggml/src/ggml-nano-mmid2.h (word 7):
// informs CUDA MUL_MAT_ID kernels of the active expert count inside a large MoE cache bank
// so Tensor Core tile-size heuristics see the true density instead of total bank slot count.
static constexpr int DUAL_PF_MMID_HEUR_NEXP_WORD = 7;

namespace {

using steady_clk = std::chrono::steady_clock;

static inline double elapsed_us(steady_clk::time_point t0, steady_clk::time_point t1) {
    return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

static inline size_t align_up_sz(size_t n, size_t a) {
    return (n + a - 1u) / a * a;
}

static inline int env_int_clamped(const char * name, int def, int lo, int hi) {
    const char * v = std::getenv(name);
    if (!v || !*v) {
        return def;
    }
    return std::clamp(std::atoi(v), lo, hi);
}

// Exact match to NemoChonk build_relu_clamp + ggml_sqr: relu(limit * tanh(x / limit))^2 (or relu^2 if limit <= 0).
static inline float clamp_relu2(float v, float clamp_lim) {
    if (v <= 0.0f) {
        return 0.0f;
    }
    const float c = (clamp_lim > 0.0f) ? (clamp_lim * std::tanh(v / clamp_lim)) : v;
    return c * c;
}

static inline float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t) (h & 0x8000u)) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            uint32_t m = mant;
            int e = -1;
            do {
                ++e;
                m <<= 1;
            } while ((m & 0x400u) == 0);
            u = sign | ((uint32_t) (127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

static inline uint16_t f32_to_fp16_bits(float f) {
    uint32_t w = 0;
    std::memcpy(&w, &f, 4);
    const uint32_t shl1_w = w + w;
    const uint32_t sign   = w & 0x80000000u;
    uint32_t bias         = shl1_w & 0xFF000000u;
    if (bias < 0x71000000u) {
        bias = 0x71000000u;
    }
    float base_f = 0.0f;
    const uint32_t base_u = (bias >> 1) + 0x07800000u;
    std::memcpy(&base_f, &base_u, 4);
    const float abs_scaled = (std::fabs(f) * 0x1.0p+112f) * 0x1.0p-110f;
    base_f += abs_scaled;
    uint32_t bits = 0;
    std::memcpy(&bits, &base_f, 4);
    const uint32_t nonsign = ((bits >> 13) & 0x00007C00u) + (bits & 0x00000FFFu);
    return (uint16_t) ((sign >> 16) | (shl1_w > 0xFF000000u ? 0x7E00u : nonsign));
}

// =================================================================================================
// Runtime Multi-ISA CPU Detection & Quantized MoE Kernels (AVX-512 VNNI / AVX2+FMA / Scalar)
// =================================================================================================

enum class cpu_isa_tier {
    SCALAR = 0,
    AVX2_FMA,
    AVX512_VNNI,
};

static bool detect_isa_supported(cpu_isa_tier tier) {
    if (tier == cpu_isa_tier::SCALAR) {
        return true;
    }
#if DP_X86
#if defined(_MSC_VER) && !defined(__clang__)
    int regs[4] = {};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuid(regs, 1);
    uint32_t ecx = (uint32_t) regs[2];
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
#endif
    const bool has_osxsave = (ecx & (1u << 27)) != 0;
    const bool has_fma     = (ecx & (1u << 12)) != 0;
    if (!has_osxsave) {
        return false;
    }
#if defined(_MSC_VER) && !defined(__clang__)
    const uint32_t xcr0_lo = (uint32_t) _xgetbv(0);
#else
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
#endif
    const bool ymm_ok = (xcr0_lo & 0x6u) == 0x6u;
    const bool zmm_ok = (xcr0_lo & 0xE6u) == 0xE6u;

#if defined(_MSC_VER) && !defined(__clang__)
    __cpuidex(regs, 7, 0);
    const uint32_t ebx = (uint32_t) regs[1];
    ecx = (uint32_t) regs[2];
#else
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) {
        return false;
    }
#endif
    const bool has_avx2 = ymm_ok && has_fma && ((ebx & (1u << 5)) != 0);
    if (tier == cpu_isa_tier::AVX2_FMA) {
        return has_avx2;
    }
    if (tier == cpu_isa_tier::AVX512_VNNI) {
        const bool avx512f    = (ebx & (1u << 16)) != 0;
        const bool avx512dq   = (ebx & (1u << 17)) != 0;
        const bool avx512bw   = (ebx & (1u << 30)) != 0;
        const bool avx512vl   = (ebx & (1u << 31)) != 0;
        const bool avx512vnni = (ecx & (1u << 11)) != 0;
        return zmm_ok && has_avx2 && avx512f && avx512dq && avx512bw && avx512vl && avx512vnni;
    }
#endif
    return false;
}

static cpu_isa_tier pick_cpu_isa() {
    const char * env = std::getenv("LLAMA_NANO_DUAL_PREFILL_CPU_ISA");
    if (env && *env) {
        if (std::strcmp(env, "scalar") == 0) {
            return cpu_isa_tier::SCALAR;
        }
        if (std::strcmp(env, "avx2") == 0 && detect_isa_supported(cpu_isa_tier::AVX2_FMA)) {
            return cpu_isa_tier::AVX2_FMA;
        }
        if (std::strcmp(env, "avx512") == 0 && detect_isa_supported(cpu_isa_tier::AVX512_VNNI)) {
            return cpu_isa_tier::AVX512_VNNI;
        }
    }
    if (detect_isa_supported(cpu_isa_tier::AVX512_VNNI)) {
        return cpu_isa_tier::AVX512_VNNI;
    }
    if (detect_isa_supported(cpu_isa_tier::AVX2_FMA)) {
        return cpu_isa_tier::AVX2_FMA;
    }
    return cpu_isa_tier::SCALAR;
}

static const char * isa_tier_cstr(cpu_isa_tier tier) {
    switch (tier) {
        case cpu_isa_tier::AVX512_VNNI: return "avx512_vnni";
        case cpu_isa_tier::AVX2_FMA:    return "avx2_fma";
        case cpu_isa_tier::SCALAR:      return "scalar";
    }
    return "scalar";
}

// Physical core count discovery (respects the process CPU affinity mask on Linux and Windows; never artificially capped at 8).
static int discover_physical_cores() {
    const int env_t = env_int_clamped("LLAMA_NANO_DUAL_PREFILL_THREADS", 0, 0, 256);
    if (env_t > 0) {
        return env_t;
    }
#if defined(__linux__)
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        std::set<std::pair<int, int>> phys_cores;
        int allowed_logical = 0;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &mask)) {
                continue;
            }
            ++allowed_logical;
            int pkg = 0, cid = cpu;
            {
                std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/physical_package_id");
                if (f) { f >> pkg; }
            }
            {
                std::ifstream f("/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/topology/core_id");
                if (f) { f >> cid; }
            }
            phys_cores.insert({ pkg, cid });
        }
        if (!phys_cores.empty()) {
            return std::max(1, (int) phys_cores.size());
        }
        if (allowed_logical > 0) {
            return std::max(1, allowed_logical);
        }
    }
#elif defined(_WIN32)
    // a process affinity spanning several processor groups reports 0: count every core then
    GROUP_AFFINITY cur;
    ZeroMemory(&cur, sizeof(cur));
    if (!GetThreadGroupAffinity(GetCurrentThread(), &cur)) {
        cur.Group = 0;
    }
    DWORD_PTR proc_mask = 0;
    DWORD_PTR sys_mask  = 0;
    if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
        proc_mask = 0;
    }
    DWORD len = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
    std::vector<char> buf(len);
    if (len && GetLogicalProcessorInformationEx(RelationProcessorCore, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) buf.data(), &len)) {
        int n_cores = 0;
        for (DWORD off = 0; off < len;) {
            const auto * e = (const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX *) (buf.data() + off);
            if (e->Relationship == RelationProcessorCore) {
                const GROUP_AFFINITY & ga = e->Processor.GroupMask[0];
                if (proc_mask == 0 || (ga.Group == cur.Group && (ga.Mask & (KAFFINITY) proc_mask) != 0)) {
                    ++n_cores;
                }
            }
            off += e->Size;
        }
        if (n_cores > 0) {
            return n_cores;
        }
    }
#endif
    const unsigned hc = std::thread::hardware_concurrency();
    return hc > 1 ? (int) std::max(1u, hc / 2u) : 1;
}

// External CPU kernel hook (optional integration point for Nano-1's runtime SIMD engine).
struct ext_cpu_kernel_hook {
    std::atomic<llama_dual_pf_cpu_kernel_fn> fn{nullptr};
    std::atomic<void *>                      ud{nullptr};
};
static ext_cpu_kernel_hook g_ext_cpu_kernel;

// Nano-1 shared runtime AVX-512 VBMI+VNNI / AVX2+FMA CPU kernel adapter for dual-prefill.
static bool nano1_dual_pf_type_ok(ggml_type t) {
    return t == GGML_TYPE_MXFP4 || ggml_is_aif25_v3(t) || t == GGML_TYPE_Q4_K || t == GGML_TYPE_IQ4_XS;
}

static llama_moe_cs_isa nano1_dual_pf_pick_isa() {
    const char * env = std::getenv("LLAMA_NANO_DUAL_PREFILL_CPU_ISA");
    if (env && *env) {
        return llama_moe_cs_isa_select("LLAMA_NANO_DUAL_PREFILL_CPU_ISA");
    }
    return llama_moe_cs_isa_select("GGML_MOE_CPU_SPLIT_ISA");
}

struct nano1_dual_pf_scratch {
    std::vector<float>                hidden;
    std::vector<float>                down_out;
    std::vector<int8_t>               q8_up_qs;
    std::vector<float>                q8_up_df;
    std::vector<int8_t>               q8_dn_qs;
    std::vector<float>                q8_dn_df;
    std::vector<int8_t>               aif_xq_up;
    std::vector<float>                aif_xd_up;
    std::vector<float>                aif_xs_up;
    std::vector<int8_t>               aif_xq_dn;
    std::vector<float>                aif_xd_dn;
    std::vector<float>                aif_xs_dn;
    std::vector<llama_moe_cs_q8k_blk> q8k_up;
    std::vector<llama_moe_cs_q8k_blk> q8k_dn;
};

static bool nano1_dual_pf_cpu_kernel(
        const llama_dual_pf_cpu_expert_task & task,
        const float                         * latent,
        int64_t                               L,
        int64_t                               Fx,
        float                                 relu_clamp,
        float                               * out_accum,
        void                                * /*user_data*/) {
    if (!nano1_dual_pf_type_ok(task.type_up) || !nano1_dual_pf_type_ok(task.type_down)) {
        return false;
    }
    if ((L & 31) != 0 || (Fx & 31) != 0) {
        return false;
    }
    if (ggml_is_aif25_v3(task.type_up) &&
            ((L % ggml_aif25_v3_span(task.type_up)) != 0 || (Fx % AIF25_V3_SLAB_ROWS) != 0)) {
        return false;
    }
    if (ggml_is_aif25_v3(task.type_down) &&
            ((Fx % ggml_aif25_v3_span(task.type_down)) != 0 || (L % AIF25_V3_SLAB_ROWS) != 0)) {
        return false;
    }
    if ((task.type_up == GGML_TYPE_Q4_K || task.type_up == GGML_TYPE_IQ4_XS) && (L & 255) != 0) {
        return false;
    }
    if ((task.type_down == GGML_TYPE_Q4_K || task.type_down == GGML_TYPE_IQ4_XS) && (Fx & 255) != 0) {
        return false;
    }

    thread_local nano1_dual_pf_scratch sc;
    const llama_moe_cs_isa isa = nano1_dual_pf_pick_isa();
    const float * e8m0_lut     = llama_moe_cs_e8m0_half_lut();
    constexpr int kMaxNt       = LLAMA_MOE_CS_MAX_NT; // 8

    const size_t need_h = (size_t) kMaxNt * (size_t) Fx;
    const size_t need_d = (size_t) kMaxNt * (size_t) L;
    if (sc.hidden.size() < need_h)   { sc.hidden.resize(need_h); }
    if (sc.down_out.size() < need_d) { sc.down_out.resize(need_d); }

    const bool up_aif = ggml_is_aif25_v3(task.type_up);
    const bool dn_aif = ggml_is_aif25_v3(task.type_down);
    const int64_t nb_up = L / 32;
    const int64_t nb_dn = Fx / 32;
    const int64_t ch_up = L / AIF25_V3_CHUNK_K;
    const int64_t ch_dn = Fx / AIF25_V3_CHUNK_K;

    if (task.type_up == GGML_TYPE_MXFP4) {
        if (sc.q8_up_qs.size() < (size_t) kMaxNt * (size_t) L)     { sc.q8_up_qs.resize((size_t) kMaxNt * (size_t) L); }
        if (sc.q8_up_df.size() < (size_t) kMaxNt * (size_t) nb_up) { sc.q8_up_df.resize((size_t) kMaxNt * (size_t) nb_up); }
    } else if (up_aif) {
        if (sc.aif_xq_up.size() < (size_t) kMaxNt * (size_t) L)     { sc.aif_xq_up.resize((size_t) kMaxNt * (size_t) L); }
        if (sc.aif_xd_up.size() < (size_t) kMaxNt * (size_t) ch_up) { sc.aif_xd_up.resize((size_t) kMaxNt * (size_t) ch_up); }
        if (sc.aif_xs_up.size() < (size_t) kMaxNt * (size_t) ch_up) { sc.aif_xs_up.resize((size_t) kMaxNt * (size_t) ch_up); }
    } else {
        const size_t nblk = (size_t) kMaxNt * (size_t) (L / 256);
        if (sc.q8k_up.size() < nblk) { sc.q8k_up.resize(nblk); }
    }

    if (task.type_down == GGML_TYPE_MXFP4) {
        if (sc.q8_dn_qs.size() < (size_t) kMaxNt * (size_t) Fx)    { sc.q8_dn_qs.resize((size_t) kMaxNt * (size_t) Fx); }
        if (sc.q8_dn_df.size() < (size_t) kMaxNt * (size_t) nb_dn) { sc.q8_dn_df.resize((size_t) kMaxNt * (size_t) nb_dn); }
    } else if (dn_aif) {
        if (sc.aif_xq_dn.size() < (size_t) kMaxNt * (size_t) Fx)    { sc.aif_xq_dn.resize((size_t) kMaxNt * (size_t) Fx); }
        if (sc.aif_xd_dn.size() < (size_t) kMaxNt * (size_t) ch_dn) { sc.aif_xd_dn.resize((size_t) kMaxNt * (size_t) ch_dn); }
        if (sc.aif_xs_dn.size() < (size_t) kMaxNt * (size_t) ch_dn) { sc.aif_xs_dn.resize((size_t) kMaxNt * (size_t) ch_dn); }
    } else {
        const size_t nblk = (size_t) kMaxNt * (size_t) (Fx / 256);
        if (sc.q8k_dn.size() < nblk) { sc.q8k_dn.resize(nblk); }
    }

    for (int p0 = 0; p0 < task.n_pairs; ) {
        const int nt = std::min(kMaxNt, task.n_pairs - p0);

        float * h_ptrs[kMaxNt];
        for (int t = 0; t < nt; ++t) {
            h_ptrs[t] = sc.hidden.data() + (size_t) t * (size_t) Fx;
        }

        // 1. Up projection using Nano-1's runtime SIMD kernels
        if (task.type_up == GGML_TYPE_MXFP4) {
            const int8_t * yq[kMaxNt];
            const float  * ydf[kMaxNt];
            for (int t = 0; t < nt; ++t) {
                const int32_t tok = task.pair_toks[p0 + t];
                int8_t * qs = sc.q8_up_qs.data() + (size_t) t * (size_t) L;
                float  * df = sc.q8_up_df.data() + (size_t) t * (size_t) nb_up;
                llama_moe_cs_quant_q8_0(isa, latent + (size_t) tok * (size_t) L, qs, df, L);
                yq[t]  = qs;
                ydf[t] = df;
            }
            llama_moe_cs_dot_mxfp4(isa, (const char *) task.w_up, task.row_nb_up, 0, Fx, L, nt,
                                   yq, ydf, e8m0_lut, h_ptrs, /*skip_zero=*/false);
        } else if (up_aif) {
            const int span = ggml_aif25_v3_span(task.type_up);
            const size_t slab_bytes = ggml_aif25_v3_slab_nbytes(task.type_up, L);
            const int8_t * xq_p[kMaxNt];
            const float  * xd_p[kMaxNt];
            const float  * xs_p[kMaxNt];
            for (int t = 0; t < nt; ++t) {
                const int32_t tok = task.pair_toks[p0 + t];
                int8_t * xq = sc.aif_xq_up.data() + (size_t) t * (size_t) L;
                float  * xd = sc.aif_xd_up.data() + (size_t) t * (size_t) ch_up;
                float  * xs = sc.aif_xs_up.data() + (size_t) t * (size_t) ch_up;
                llama_moe_cs_aif25_prep(isa, span, latent + (size_t) tok * (size_t) L, L, xq, xd, xs);
                xq_p[t] = xq;
                xd_p[t] = xd;
                xs_p[t] = xs;
            }
            const int64_t n_slabs = Fx / AIF25_V3_SLAB_ROWS;
            const uint8_t * base  = (const uint8_t *) task.w_up;
            for (int64_t g = 0; g < n_slabs; ++g) {
                float * dst_g[kMaxNt];
                for (int t = 0; t < nt; ++t) {
                    dst_g[t] = h_ptrs[t] + g * AIF25_V3_SLAB_ROWS;
                }
                llama_moe_cs_dot_aif25(isa, span, base + (size_t) g * slab_bytes, L, nt,
                                       xq_p, xd_p, xs_p, dst_g, /*skip_zero=*/false);
            }
        } else {
            const int64_t nblk = L / 256;
            const llama_moe_cs_q8k_blk * yp[kMaxNt];
            for (int t = 0; t < nt; ++t) {
                const int32_t tok = task.pair_toks[p0 + t];
                llama_moe_cs_q8k_blk * yb = sc.q8k_up.data() + (size_t) t * (size_t) nblk;
                llama_moe_cs_quant_q8_k(isa, latent + (size_t) tok * (size_t) L, yb, L);
                yp[t] = yb;
            }
            if (task.type_up == GGML_TYPE_Q4_K) {
                llama_moe_cs_dot_q4_k(isa, (const char *) task.w_up, task.row_nb_up, 0, Fx, L, nt, yp, h_ptrs, false);
            } else {
                llama_moe_cs_dot_iq4_xs(isa, (const char *) task.w_up, task.row_nb_up, 0, Fx, L, nt, yp, h_ptrs, false);
            }
        }

        // 2. Clamped ReLU^2 activation in-place
        for (int t = 0; t < nt; ++t) {
            llama_moe_cs_act_relu2_clamp(h_ptrs[t], Fx, relu_clamp);
        }

        // 3. Down projection with zero-block skipping
        float * d_ptrs[kMaxNt];
        for (int t = 0; t < nt; ++t) {
            d_ptrs[t] = sc.down_out.data() + (size_t) t * (size_t) L;
        }
        if (task.type_down == GGML_TYPE_MXFP4) {
            const int8_t * yq[kMaxNt];
            const float  * ydf[kMaxNt];
            for (int t = 0; t < nt; ++t) {
                int8_t * qs = sc.q8_dn_qs.data() + (size_t) t * (size_t) Fx;
                float  * df = sc.q8_dn_df.data() + (size_t) t * (size_t) nb_dn;
                llama_moe_cs_quant_q8_0(isa, h_ptrs[t], qs, df, Fx);
                yq[t]  = qs;
                ydf[t] = df;
            }
            llama_moe_cs_dot_mxfp4(isa, (const char *) task.w_down, task.row_nb_dn, 0, L, Fx, nt,
                                   yq, ydf, e8m0_lut, d_ptrs, /*skip_zero=*/true);
        } else if (dn_aif) {
            const int span = ggml_aif25_v3_span(task.type_down);
            const size_t slab_bytes = ggml_aif25_v3_slab_nbytes(task.type_down, Fx);
            const int8_t * xq_p[kMaxNt];
            const float  * xd_p[kMaxNt];
            const float  * xs_p[kMaxNt];
            for (int t = 0; t < nt; ++t) {
                int8_t * xq = sc.aif_xq_dn.data() + (size_t) t * (size_t) Fx;
                float  * xd = sc.aif_xd_dn.data() + (size_t) t * (size_t) ch_dn;
                float  * xs = sc.aif_xs_dn.data() + (size_t) t * (size_t) ch_dn;
                llama_moe_cs_aif25_prep(isa, span, h_ptrs[t], Fx, xq, xd, xs);
                xq_p[t] = xq;
                xd_p[t] = xd;
                xs_p[t] = xs;
            }
            const int64_t n_slabs = L / AIF25_V3_SLAB_ROWS;
            const uint8_t * base  = (const uint8_t *) task.w_down;
            for (int64_t g = 0; g < n_slabs; ++g) {
                float * dst_g[kMaxNt];
                for (int t = 0; t < nt; ++t) {
                    dst_g[t] = d_ptrs[t] + g * AIF25_V3_SLAB_ROWS;
                }
                llama_moe_cs_dot_aif25(isa, span, base + (size_t) g * slab_bytes, Fx, nt,
                                       xq_p, xd_p, xs_p, dst_g, /*skip_zero=*/true);
            }
        } else {
            const int64_t nblk = Fx / 256;
            const llama_moe_cs_q8k_blk * yp[kMaxNt];
            for (int t = 0; t < nt; ++t) {
                llama_moe_cs_q8k_blk * yb = sc.q8k_dn.data() + (size_t) t * (size_t) nblk;
                llama_moe_cs_quant_q8_k(isa, h_ptrs[t], yb, Fx);
                yp[t] = yb;
            }
            if (task.type_down == GGML_TYPE_Q4_K) {
                llama_moe_cs_dot_q4_k(isa, (const char *) task.w_down, task.row_nb_dn, 0, L, Fx, nt, yp, d_ptrs, true);
            } else {
                llama_moe_cs_dot_iq4_xs(isa, (const char *) task.w_down, task.row_nb_dn, 0, L, Fx, nt, yp, d_ptrs, true);
            }
        }

        // 4. Accumulate weighted expert outputs into thread-local out_accum[tok, 0..L)
        for (int t = 0; t < nt; ++t) {
            const float w = task.pair_wts[p0 + t];
            float * dst   = out_accum + (size_t) task.pair_toks[p0 + t] * (size_t) L;
            const float * src = d_ptrs[t];
            for (int64_t i = 0; i < L; ++i) {
                dst[i] += w * src[i];
            }
        }
        p0 += nt;
    }

    return true;
}

// =================================================================================================
// MXFP4 + Q8_0 Quantization & Multi-Token Dot Products
// =================================================================================================

struct alignas(1) dp_blk_mxfp4 {
    uint8_t e;
    uint8_t qs[16];
};
static_assert(sizeof(dp_blk_mxfp4) == 17, "MXFP4 wire size");

struct alignas(2) dp_blk_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
static_assert(sizeof(dp_blk_q8_0) == 34, "Q8_0 wire size");

static const float * dp_e8m0_half_lut() {
    static float lut[256];
    static const bool ready = [] {
        for (int i = 0; i < 256; ++i) {
            const uint32_t bits = (i < 2) ? (0x00200000u << i) : ((uint32_t) (i - 1) << 23);
            std::memcpy(&lut[i], &bits, sizeof(float));
        }
        return true;
    }();
    (void) ready;
    return lut;
}

static constexpr int8_t k_dp_fp4_signed[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

static constexpr uint8_t k_dp_fp4_biased[16] = {
    12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0
};

static void dp_quantize_q8_0_scalar(const float * x, dp_blk_q8_0 * y, float * y_df, int32_t * y_sum, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(xb[j]));
        }
        if (amax == 0.0f) {
            y[ib].d   = 0;
            y_df[ib]  = 0.0f;
            y_sum[ib] = 0;
            std::memset(y[ib].qs, 0, 32);
            continue;
        }
        const float d     = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        const uint16_t dh = f32_to_fp16_bits(d);
        y[ib].d  = dh;
        y_df[ib] = fp16_bits_to_f32(dh);
        int32_t s = 0;
        for (int j = 0; j < 32; ++j) {
            const int q = std::clamp((int) std::lrintf(xb[j] * inv_d), -127, 127);
            y[ib].qs[j] = (int8_t) q;
            s += q;
        }
        y_sum[ib] = s;
    }
}

#if DP_X86
DP_TGT_AVX2
static void dp_quantize_q8_0_avx2(const float * x, dp_blk_q8_0 * y, float * y_df, int32_t * y_sum, int64_t n) {
    const int64_t nb = n / 32;
    const __m256 absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256i v_ones = _mm256_set1_epi16(1);
    for (int64_t ib = 0; ib < nb; ++ib) {
        const float * xb = x + ib * 32;
        const __m256 v0 = _mm256_loadu_ps(xb +  0);
        const __m256 v1 = _mm256_loadu_ps(xb +  8);
        const __m256 v2 = _mm256_loadu_ps(xb + 16);
        const __m256 v3 = _mm256_loadu_ps(xb + 24);
        __m256 vm = _mm256_max_ps(
                _mm256_max_ps(_mm256_and_ps(v0, absm), _mm256_and_ps(v1, absm)),
                _mm256_max_ps(_mm256_and_ps(v2, absm), _mm256_and_ps(v3, absm)));
        __m128 m4 = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        const float amax = _mm_cvtss_f32(m4);
        if (amax == 0.0f) {
            y[ib].d   = 0;
            y_df[ib]  = 0.0f;
            y_sum[ib] = 0;
            std::memset(y[ib].qs, 0, 32);
            continue;
        }
        const float d     = amax / 127.0f;
        const float inv_d = 127.0f / amax;
        const uint16_t dh = f32_to_fp16_bits(d);
        y[ib].d  = dh;
        y_df[ib] = fp16_bits_to_f32(dh);
        const __m256 vid = _mm256_set1_ps(inv_d);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, vid), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m256i p01 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i0, i1), 0xD8);
        const __m256i p23 = _mm256_permute4x64_epi64(_mm256_packs_epi32(i2, i3), 0xD8);
        const __m256i b03 = _mm256_permute4x64_epi64(_mm256_packs_epi16(p01, p23), 0xD8);
        _mm256_storeu_si256((__m256i *) y[ib].qs, b03);
        // Sum 32 signed int8 bytes via maddubs(1, b03) -> 16 int16 -> madd_epi16(1) -> 8 int32
        const __m256i s16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), b03);
        const __m256i s32 = _mm256_madd_epi16(s16, v_ones);
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        s4 = _mm_hadd_epi32(s4, s4);
        s4 = _mm_hadd_epi32(s4, s4);
        y_sum[ib] = _mm_cvtsi128_si32(s4);
    }
}

template <int NT, bool SKIP_ZERO>
DP_TGT_AVX512
static void dp_mxfp4_rows_avx512_nt(
        const char * w_base, size_t row_nb, int64_t r0, int64_t r1, int nb,
        const dp_blk_q8_0 * const * y, const float * const * y_df, const int32_t * const * y_sum,
        const float * e8m0_lut, float * const * dst_ptrs) {
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) k_dp_fp4_biased);
    const __m128i m4     = _mm_set1_epi8(0x0F);

    for (int64_t r = r0; r < r1; ++r) {
        const dp_blk_mxfp4 * row = (const dp_blk_mxfp4 *) (w_base + (size_t) r * row_nb);
        float acc[NT] = {};
        int ib = 0;
        for (; ib + 1 < nb; ib += 2) {
            if constexpr (SKIP_ZERO) {
                bool nz = false;
                for (int t = 0; t < NT; ++t) {
                    if (y_df[t][ib] != 0.0f || y_df[t][ib + 1] != 0.0f) { nz = true; break; }
                }
                if (!nz) { continue; }
            }
            const __m128i q0  = _mm_loadu_si128((const __m128i *) row[ib].qs);
            const __m128i lo0 = _mm_shuffle_epi8(lut128, _mm_and_si128(q0, m4));
            const __m128i hi0 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q0, 4), m4));
            const __m256i w0  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo0), hi0, 1);

            const __m128i q1  = _mm_loadu_si128((const __m128i *) row[ib + 1].qs);
            const __m128i lo1 = _mm_shuffle_epi8(lut128, _mm_and_si128(q1, m4));
            const __m128i hi1 = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q1, 4), m4));
            const __m256i w1  = _mm256_inserti128_si256(_mm256_castsi128_si256(lo1), hi1, 1);

            const __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(w0), w1, 1);
            const float we0 = e8m0_lut[row[ib].e];
            const float we1 = e8m0_lut[row[ib + 1].e];

            for (int t = 0; t < NT; ++t) {
                const __m256i x0  = _mm256_loadu_si256((const __m256i *) y[t][ib].qs);
                const __m256i x1  = _mm256_loadu_si256((const __m256i *) y[t][ib + 1].qs);
                const __m512i x01 = _mm512_inserti64x4(_mm512_castsi256_si512(x0), x1, 1);
                const __m512i dp  = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w01, x01);
                // Lower 8 int32 lanes belong to block ib, upper 8 int32 lanes belong to block ib+1
                const __m256i dlo = _mm512_castsi512_si256(dp);
                const __m256i dhi = _mm512_extracti64x4_epi64(dp, 1);
                __m128i s0 = _mm_add_epi32(_mm256_castsi256_si128(dlo), _mm256_extracti128_si256(dlo, 1));
                s0 = _mm_hadd_epi32(s0, s0); s0 = _mm_hadd_epi32(s0, s0);
                __m128i s1 = _mm_add_epi32(_mm256_castsi256_si128(dhi), _mm256_extracti128_si256(dhi, 1));
                s1 = _mm_hadd_epi32(s1, s1); s1 = _mm_hadd_epi32(s1, s1);
                const int32_t dot0 = _mm_cvtsi128_si32(s0) - 12 * y_sum[t][ib];
                const int32_t dot1 = _mm_cvtsi128_si32(s1) - 12 * y_sum[t][ib + 1];
                acc[t] += (we0 * y_df[t][ib]) * (float) dot0 + (we1 * y_df[t][ib + 1]) * (float) dot1;
            }
        }
        for (; ib < nb; ++ib) {
            const float we = e8m0_lut[row[ib].e];
            for (int t = 0; t < NT; ++t) {
                if constexpr (SKIP_ZERO) {
                    if (y_df[t][ib] == 0.0f) { continue; }
                }
                int32_t s = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = row[ib].qs[j];
                    s += (int32_t) k_dp_fp4_signed[b & 0x0Fu] * (int32_t) y[t][ib].qs[j]
                       + (int32_t) k_dp_fp4_signed[b >> 4]    * (int32_t) y[t][ib].qs[j + 16];
                }
                acc[t] += (we * y_df[t][ib]) * (float) s;
            }
        }
        for (int t = 0; t < NT; ++t) {
            dst_ptrs[t][r - r0] = acc[t];
        }
    }
}

template <int NT, bool SKIP_ZERO>
DP_TGT_AVX2
static void dp_mxfp4_rows_avx2_nt(
        const char * w_base, size_t row_nb, int64_t r0, int64_t r1, int nb,
        const dp_blk_q8_0 * const * y, const float * const * y_df,
        const float * e8m0_lut, float * const * dst_ptrs) {
    const __m128i lut128 = _mm_loadu_si128((const __m128i *) k_dp_fp4_signed);
    const __m128i m4     = _mm_set1_epi8(0x0F);
    const __m256i v_one  = _mm256_set1_epi16(1);

    for (int64_t r = r0; r < r1; ++r) {
        const dp_blk_mxfp4 * row = (const dp_blk_mxfp4 *) (w_base + (size_t) r * row_nb);
        __m256 acc[NT];
        for (int t = 0; t < NT; ++t) { acc[t] = _mm256_setzero_ps(); }

        for (int ib = 0; ib < nb; ++ib) {
            if constexpr (SKIP_ZERO) {
                bool nz = false;
                for (int t = 0; t < NT; ++t) {
                    if (y_df[t][ib] != 0.0f) { nz = true; break; }
                }
                if (!nz) { continue; }
            }
            const __m128i q4  = _mm_loadu_si128((const __m128i *) row[ib].qs);
            const __m128i lo  = _mm_shuffle_epi8(lut128, _mm_and_si128(q4, m4));
            const __m128i hi  = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(q4, 4), m4));
            const __m256i q4b = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
            const __m256i aq4 = _mm256_sign_epi8(q4b, q4b);
            const float we    = e8m0_lut[row[ib].e];
            for (int t = 0; t < NT; ++t) {
                const __m256i xb  = _mm256_loadu_si256((const __m256i *) y[t][ib].qs);
                const __m256i sx  = _mm256_sign_epi8(xb, q4b);
                const __m256i p16 = _mm256_maddubs_epi16(aq4, sx);
                const __m256i p32 = _mm256_madd_epi16(p16, v_one);
                const __m256  sc  = _mm256_set1_ps(we * y_df[t][ib]);
                acc[t] = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p32), acc[t]);
            }
        }
        for (int t = 0; t < NT; ++t) {
            __m128 v4 = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
            v4 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
            v4 = _mm_add_ss(v4, _mm_movehdup_ps(v4));
            dst_ptrs[t][r - r0] = _mm_cvtss_f32(v4);
        }
    }
}
#endif

template <bool SKIP_ZERO>
static void dp_mxfp4_rows_scalar_nt(
        const char * w_base, size_t row_nb, int64_t r0, int64_t r1, int nb, int nt,
        const dp_blk_q8_0 * const * y, const float * const * y_df,
        const float * e8m0_lut, float * const * dst_ptrs) {
    for (int64_t r = r0; r < r1; ++r) {
        const dp_blk_mxfp4 * row = (const dp_blk_mxfp4 *) (w_base + (size_t) r * row_nb);
        float acc[8] = {};
        for (int ib = 0; ib < nb; ++ib) {
            if constexpr (SKIP_ZERO) {
                bool nz = false;
                for (int t = 0; t < nt; ++t) {
                    if (y_df[t][ib] != 0.0f) { nz = true; break; }
                }
                if (!nz) { continue; }
            }
            const float we = e8m0_lut[row[ib].e];
            for (int t = 0; t < nt; ++t) {
                int32_t s = 0;
                for (int j = 0; j < 16; ++j) {
                    const uint8_t b = row[ib].qs[j];
                    s += (int32_t) k_dp_fp4_signed[b & 0x0Fu] * (int32_t) y[t][ib].qs[j]
                       + (int32_t) k_dp_fp4_signed[b >> 4]    * (int32_t) y[t][ib].qs[j + 16];
                }
                acc[t] += (we * y_df[t][ib]) * (float) s;
            }
        }
        for (int t = 0; t < nt; ++t) {
            dst_ptrs[t][r - r0] = acc[t];
        }
    }
}

static void dp_mxfp4_dispatch(
        cpu_isa_tier isa, const char * w_base, size_t row_nb, int64_t r0, int64_t r1, int64_t K, int nt,
        const dp_blk_q8_0 * const * y, const float * const * y_df, const int32_t * const * y_sum,
        const float * e8m0_lut, float * const * dst_ptrs, bool skip_zero) {
    const int nb = (int) (K / 32);
#if DP_X86
    if (isa == cpu_isa_tier::AVX512_VNNI) {
        auto run512 = [&](auto skip_tag) {
            constexpr bool SZ = decltype(skip_tag)::value;
            switch (nt) {
                case 8: dp_mxfp4_rows_avx512_nt<8, SZ>(w_base, row_nb, r0, r1, nb, y, y_df, y_sum, e8m0_lut, dst_ptrs); return;
                case 4: dp_mxfp4_rows_avx512_nt<4, SZ>(w_base, row_nb, r0, r1, nb, y, y_df, y_sum, e8m0_lut, dst_ptrs); return;
                case 2: dp_mxfp4_rows_avx512_nt<2, SZ>(w_base, row_nb, r0, r1, nb, y, y_df, y_sum, e8m0_lut, dst_ptrs); return;
                case 1: dp_mxfp4_rows_avx512_nt<1, SZ>(w_base, row_nb, r0, r1, nb, y, y_df, y_sum, e8m0_lut, dst_ptrs); return;
                default: break;
            }
            for (int t = 0; t < nt; ++t) {
                dp_mxfp4_rows_avx512_nt<1, SZ>(w_base, row_nb, r0, r1, nb, &y[t], &y_df[t], &y_sum[t], e8m0_lut, &dst_ptrs[t]);
            }
        };
        if (skip_zero) { run512(std::true_type{}); } else { run512(std::false_type{}); }
        return;
    }
    if (isa == cpu_isa_tier::AVX2_FMA) {
        auto run2 = [&](auto skip_tag) {
            constexpr bool SZ = decltype(skip_tag)::value;
            switch (nt) {
                case 4: dp_mxfp4_rows_avx2_nt<4, SZ>(w_base, row_nb, r0, r1, nb, y, y_df, e8m0_lut, dst_ptrs); return;
                case 2: dp_mxfp4_rows_avx2_nt<2, SZ>(w_base, row_nb, r0, r1, nb, y, y_df, e8m0_lut, dst_ptrs); return;
                case 1: dp_mxfp4_rows_avx2_nt<1, SZ>(w_base, row_nb, r0, r1, nb, y, y_df, e8m0_lut, dst_ptrs); return;
                default: break;
            }
            int done = 0;
            while (done + 4 <= nt) {
                dp_mxfp4_rows_avx2_nt<4, SZ>(w_base, row_nb, r0, r1, nb, &y[done], &y_df[done], e8m0_lut, &dst_ptrs[done]);
                done += 4;
            }
            while (done < nt) {
                dp_mxfp4_rows_avx2_nt<1, SZ>(w_base, row_nb, r0, r1, nb, &y[done], &y_df[done], e8m0_lut, &dst_ptrs[done]);
                ++done;
            }
        };
        if (skip_zero) { run2(std::true_type{}); } else { run2(std::false_type{}); }
        return;
    }
#else
    (void) isa;
    (void) y_sum;
#endif
    if (skip_zero) {
        dp_mxfp4_rows_scalar_nt<true>(w_base, row_nb, r0, r1, nb, nt, y, y_df, e8m0_lut, dst_ptrs);
    } else {
        dp_mxfp4_rows_scalar_nt<false>(w_base, row_nb, r0, r1, nb, nt, y, y_df, e8m0_lut, dst_ptrs);
    }
}

// =================================================================================================
// AIF25_V3 / AIF25_V3_128 Multi-Token Slab Kernels (AVX-512 VNNI / AVX2+FMA / Scalar)
// =================================================================================================

static inline void dp_aif25_extract_t(int t, const uint32_t rp[10], uint32_t f[4]) {
    const int w_base  = (t * 5) >> 1;
    const uint32_t wa = rp[w_base];
    const uint32_t wb = rp[w_base + 1];
    const uint32_t wc = rp[w_base + 2];
    const uint32_t wd = rp[(w_base + 3 == 10) ? 0 : (w_base + 3)];
    if ((t & 1) == 0) {
        f[0] = wa;
        f[1] = (wa >> 20) | (wb << 12);
        f[2] = (wb >>  8) | (wc << 24);
        f[3] = (wb >> 28) | (wc <<  4);
    } else {
        f[0] = (wa >> 16) | (wb << 16);
        f[1] = (wb >>  4) | (wc << 28);
        f[2] = (wb >> 24) | (wc <<  8);
        f[3] = (wc >> 12) | (wd << 20);
    }
}

#if DP_X86
DP_INL_AVX2
static inline void dp_aif25_decode_128_avx2(const uint32_t rp[10], __m256i w_out[4]) {
    const __m256i v_mul    = _mm256_set1_epi32((int) AIF25_V3_IH3_MUL);
    const __m256i v_sh     = _mm256_setr_epi32(0, 5, 10, 15, 0, 5, 10, 15);
    const __m256i v_0xffff = _mm256_set1_epi32(0xFFFF);
    const __m256i v_0f     = _mm256_set1_epi8(0x0F);

    const __m256i shuf_32_lo = _mm256_setr_epi8(
         3,  2,  7,  6, 11, 10, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1,
         3,  2,  7,  6, 11, 10, 15, 14, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_32_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1,  3,  2,  7,  6, 11, 10, 15, 14,
        -1, -1, -1, -1, -1, -1, -1, -1,  3,  2,  7,  6, 11, 10, 15, 14);
    const __m256i shuf_b1_ev_lo = _mm256_setr_epi8(
         1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1,
         1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_b1_od_lo = _mm256_setr_epi8(
        -1,  1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1,
        -1,  1, -1,  5, -1,  9, -1, 13, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m256i shuf_b1_ev_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13, -1,
        -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13, -1);
    const __m256i shuf_b1_od_hi = _mm256_setr_epi8(
        -1, -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13,
        -1, -1, -1, -1, -1, -1, -1, -1, -1,  1, -1,  5, -1,  9, -1, 13);

    for (int t = 0; t < 4; ++t) {
        uint32_t f[4];
        dp_aif25_extract_t(t, rp, f);
        const __m256i vf01 = _mm256_setr_epi32((int) f[0], (int) f[0], (int) f[0], (int) f[0], (int) f[1], (int) f[1], (int) f[1], (int) f[1]);
        const __m256i vf23 = _mm256_setr_epi32((int) f[2], (int) f[2], (int) f[2], (int) f[2], (int) f[3], (int) f[3], (int) f[3], (int) f[3]);
        const __m256i s01  = _mm256_and_si256(_mm256_srlv_epi32(vf01, v_sh), v_0xffff);
        const __m256i s23  = _mm256_and_si256(_mm256_srlv_epi32(vf23, v_sh), v_0xffff);
        const __m256i p01  = _mm256_mullo_epi32(s01, v_mul);
        const __m256i p23  = _mm256_mullo_epi32(s23, v_mul);
        const __m256i lo01 = _mm256_and_si256(p01, v_0f);
        const __m256i hi01 = _mm256_and_si256(_mm256_srli_epi16(p01, 4), v_0f);
        const __m256i nb01 = _mm256_add_epi8(lo01, hi01);
        const __m256i lo23 = _mm256_and_si256(p23, v_0f);
        const __m256i hi23 = _mm256_and_si256(_mm256_srli_epi16(p23, 4), v_0f);
        const __m256i nb23 = _mm256_add_epi8(lo23, hi23);
        const __m256i w32  = _mm256_or_si256(_mm256_shuffle_epi8(nb01, shuf_32_lo), _mm256_shuffle_epi8(nb23, shuf_32_hi));
        const __m256i g01  = _mm256_or_si256(_mm256_shuffle_epi8(lo01, shuf_b1_ev_lo), _mm256_shuffle_epi8(hi01, shuf_b1_od_lo));
        const __m256i g23  = _mm256_or_si256(_mm256_shuffle_epi8(lo23, shuf_b1_ev_hi), _mm256_shuffle_epi8(hi23, shuf_b1_od_hi));
        w_out[t] = _mm256_add_epi8(w32, _mm256_or_si256(g01, g23));
    }
}

template <int NT, bool SKIP_ZERO>
DP_TGT_AVX512
static void dp_aif25_slab_avx512_nt(
        int span, const uint8_t * slab, int64_t K,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * dst_ptrs) {
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    float acc[NT][AIF25_V3_SLAB_ROWS] = {};

    for (int64_t sp = 0; sp < n_span; ++sp) {
        if constexpr (SKIP_ZERO) {
            bool any_nz = false;
            for (int ch = 0; ch < sc_n && !any_nz; ++ch) {
                const int64_t ch_idx = sp * sc_n + ch;
                for (int t = 0; t < NT; ++t) {
                    if (xd[t][ch_idx] != 0.0f) { any_nz = true; break; }
                }
            }
            if (!any_nz) { continue; }
        }
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        float d_row[AIF25_V3_SLAB_ROWS];
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            uint16_t hf = 0;
            std::memcpy(&hf, blk + (size_t) r * 2u, 2);
            d_row[r] = fp16_bits_to_f32(hf);
        }
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ch_idx = sp * sc_n + ch;
            if constexpr (SKIP_ZERO) {
                bool ch_nz = false;
                for (int t = 0; t < NT; ++t) {
                    if (xd[t][ch_idx] != 0.0f) { ch_nz = true; break; }
                }
                if (!ch_nz) { continue; }
            }
            const uint8_t * ch_base = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                const float d = d_row[r];
                if (d == 0.0f) { continue; }
                uint32_t rp[10];
                std::memcpy(rp, ch_base + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES, sizeof(rp));
                __m256i w256[4];
                dp_aif25_decode_128_avx2(rp, w256);
                const __m512i w01 = _mm512_inserti64x4(_mm512_castsi256_si512(w256[0]), w256[1], 1);
                const __m512i w23 = _mm512_inserti64x4(_mm512_castsi256_si512(w256[2]), w256[3], 1);
                for (int t = 0; t < NT; ++t) {
                    const int8_t * xp = xq[t] + (size_t) ch_idx * 128u;
                    const __m512i x01 = _mm512_loadu_si512((const void *) (xp +  0));
                    const __m512i x23 = _mm512_loadu_si512((const void *) (xp + 64));
                    __m512i dp = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w01, x01);
                    dp = _mm512_dpbusd_epi32(dp, w23, x23);
                    const int32_t dot = _mm512_reduce_add_epi32(dp);
                    acc[t][r] = std::fmaf(d, std::fmaf(xs[t][ch_idx], -AIF25_V3_IH3_BIAS, (float) dot * xd[t][ch_idx]), acc[t][r]);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            dst_ptrs[t][r] = acc[t][r];
        }
    }
}

template <int NT, bool SKIP_ZERO>
DP_TGT_AVX2
static void dp_aif25_slab_avx2_nt(
        int span, const uint8_t * slab, int64_t K,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * dst_ptrs) {
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    const __m256i v_ones = _mm256_set1_epi16(1);
    float acc[NT][AIF25_V3_SLAB_ROWS] = {};

    for (int64_t sp = 0; sp < n_span; ++sp) {
        if constexpr (SKIP_ZERO) {
            bool any_nz = false;
            for (int ch = 0; ch < sc_n && !any_nz; ++ch) {
                const int64_t ch_idx = sp * sc_n + ch;
                for (int t = 0; t < NT; ++t) {
                    if (xd[t][ch_idx] != 0.0f) { any_nz = true; break; }
                }
            }
            if (!any_nz) { continue; }
        }
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        float d_row[AIF25_V3_SLAB_ROWS];
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            uint16_t hf = 0;
            std::memcpy(&hf, blk + (size_t) r * 2u, 2);
            d_row[r] = fp16_bits_to_f32(hf);
        }
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ch_idx = sp * sc_n + ch;
            if constexpr (SKIP_ZERO) {
                bool ch_nz = false;
                for (int t = 0; t < NT; ++t) {
                    if (xd[t][ch_idx] != 0.0f) { ch_nz = true; break; }
                }
                if (!ch_nz) { continue; }
            }
            const uint8_t * ch_base = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                const float d = d_row[r];
                if (d == 0.0f) { continue; }
                uint32_t rp[10];
                std::memcpy(rp, ch_base + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES, sizeof(rp));
                __m256i wv[4];
                dp_aif25_decode_128_avx2(rp, wv);
                for (int t = 0; t < NT; ++t) {
                    const int8_t * xp = xq[t] + (size_t) ch_idx * 128u;
                    const __m256i p0  = _mm256_maddubs_epi16(wv[0], _mm256_loadu_si256((const __m256i *) (xp +  0)));
                    const __m256i p1  = _mm256_maddubs_epi16(wv[1], _mm256_loadu_si256((const __m256i *) (xp + 32)));
                    const __m256i p2  = _mm256_maddubs_epi16(wv[2], _mm256_loadu_si256((const __m256i *) (xp + 64)));
                    const __m256i p3  = _mm256_maddubs_epi16(wv[3], _mm256_loadu_si256((const __m256i *) (xp + 96)));
                    const __m256i s01 = _mm256_madd_epi16(_mm256_add_epi16(p0, p1), v_ones);
                    const __m256i s23 = _mm256_madd_epi16(_mm256_add_epi16(p2, p3), v_ones);
                    const __m256i sum = _mm256_add_epi32(s01, s23);
                    __m128i vl = _mm_add_epi32(_mm256_castsi256_si128(sum), _mm256_extracti128_si256(sum, 1));
                    vl = _mm_hadd_epi32(vl, vl);
                    vl = _mm_hadd_epi32(vl, vl);
                    const int32_t dot = _mm_cvtsi128_si32(vl);
                    acc[t][r] = std::fmaf(d, std::fmaf(xs[t][ch_idx], -AIF25_V3_IH3_BIAS, (float) dot * xd[t][ch_idx]), acc[t][r]);
                }
            }
        }
    }
    for (int t = 0; t < NT; ++t) {
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            dst_ptrs[t][r] = acc[t][r];
        }
    }
}
#endif

static void dp_aif25_slab_scalar_nt(
        int span, const uint8_t * slab, int64_t K, int nt,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * dst_ptrs, bool skip_zero) {
    static const int kg_ord[4] = { 0, 2, 1, 3 };
    const int sc_n       = span / AIF25_V3_CHUNK_K;
    const size_t blk_b   = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const int64_t n_span = K / span;
    float acc[8][AIF25_V3_SLAB_ROWS] = {};

    for (int64_t sp = 0; sp < n_span; ++sp) {
        const uint8_t * blk = slab + (size_t) sp * blk_b;
        float d_row[AIF25_V3_SLAB_ROWS];
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            uint16_t hf = 0;
            std::memcpy(&hf, blk + (size_t) r * 2u, 2);
            d_row[r] = fp16_bits_to_f32(hf);
        }
        for (int ch = 0; ch < sc_n; ++ch) {
            const int64_t ch_idx = sp * sc_n + ch;
            if (skip_zero) {
                bool nz = false;
                for (int t = 0; t < nt; ++t) {
                    if (xd[t][ch_idx] != 0.0f) { nz = true; break; }
                }
                if (!nz) { continue; }
            }
            const uint8_t * ch_base = blk + AIF25_V3_SCALE_BYTES + (size_t) ch * AIF25_V3_CHUNK_BYTES;
            for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                const float d = d_row[r];
                if (d == 0.0f) { continue; }
                uint32_t rp[10];
                std::memcpy(rp, ch_base + (size_t) r * AIF25_V3_ROW_CHUNK_BYTES, sizeof(rp));
                uint8_t w_u8[128];
                for (int tt = 0; tt < 4; ++tt) {
                    uint32_t f[4];
                    dp_aif25_extract_t(tt, rp, f);
                    for (int sl = 0; sl < 4; ++sl) {
                        const uint32_t fw = f[kg_ord[sl]];
                        uint8_t * wp = w_u8 + tt * 32 + sl * 8;
                        for (int j = 0; j < 4; ++j) {
                            ggml_aif25_v3_decode_state_u8((fw >> (5 * j)) & 0xFFFFu, &wp[2 * j + 0], &wp[2 * j + 1]);
                        }
                    }
                }
                for (int t = 0; t < nt; ++t) {
                    const int8_t * xp = xq[t] + (size_t) ch_idx * 128u;
                    int32_t dot = 0;
                    for (int k = 0; k < 128; ++k) {
                        dot += (int32_t) w_u8[k] * (int32_t) xp[k];
                    }
                    acc[t][r] = std::fmaf(d, std::fmaf(xs[t][ch_idx], -AIF25_V3_IH3_BIAS, (float) dot * xd[t][ch_idx]), acc[t][r]);
                }
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
            dst_ptrs[t][r] = acc[t][r];
        }
    }
}

static void dp_aif25_dispatch(
        cpu_isa_tier isa, int span, const uint8_t * slab, int64_t K, int nt,
        const int8_t * const * xq, const float * const * xd, const float * const * xs,
        float * const * dst_ptrs, bool skip_zero) {
#if DP_X86
    if (isa == cpu_isa_tier::AVX512_VNNI) {
        auto run512 = [&](auto skip_tag) {
            constexpr bool SZ = decltype(skip_tag)::value;
            switch (nt) {
                case 8: dp_aif25_slab_avx512_nt<8, SZ>(span, slab, K, xq, xd, xs, dst_ptrs); return;
                case 4: dp_aif25_slab_avx512_nt<4, SZ>(span, slab, K, xq, xd, xs, dst_ptrs); return;
                case 2: dp_aif25_slab_avx512_nt<2, SZ>(span, slab, K, xq, xd, xs, dst_ptrs); return;
                case 1: dp_aif25_slab_avx512_nt<1, SZ>(span, slab, K, xq, xd, xs, dst_ptrs); return;
                default: break;
            }
            for (int t = 0; t < nt; ++t) {
                dp_aif25_slab_avx512_nt<1, SZ>(span, slab, K, &xq[t], &xd[t], &xs[t], &dst_ptrs[t]);
            }
        };
        if (skip_zero) { run512(std::true_type{}); } else { run512(std::false_type{}); }
        return;
    }
    if (isa == cpu_isa_tier::AVX2_FMA) {
        auto run2 = [&](auto skip_tag) {
            constexpr bool SZ = decltype(skip_tag)::value;
            switch (nt) {
                case 4: dp_aif25_slab_avx2_nt<4, SZ>(span, slab, K, xq, xd, xs, dst_ptrs); return;
                case 2: dp_aif25_slab_avx2_nt<2, SZ>(span, slab, K, xq, xd, xs, dst_ptrs); return;
                case 1: dp_aif25_slab_avx2_nt<1, SZ>(span, slab, K, xq, xd, xs, dst_ptrs); return;
                default: break;
            }
            int done = 0;
            while (done + 4 <= nt) {
                dp_aif25_slab_avx2_nt<4, SZ>(span, slab, K, &xq[done], &xd[done], &xs[done], &dst_ptrs[done]);
                done += 4;
            }
            while (done < nt) {
                dp_aif25_slab_avx2_nt<1, SZ>(span, slab, K, &xq[done], &xd[done], &xs[done], &dst_ptrs[done]);
                ++done;
            }
        };
        if (skip_zero) { run2(std::true_type{}); } else { run2(std::false_type{}); }
        return;
    }
#else
    (void) isa;
#endif
    dp_aif25_slab_scalar_nt(span, slab, K, nt, xq, xd, xs, dst_ptrs, skip_zero);
}

// =================================================================================================
// Single-Expert CPU Evaluation (F32 / MXFP4 / AIF25_V3 / AIF25_V3_128, Batched Across Tokens)
// =================================================================================================

struct cpu_worker_scratch {
    std::vector<float>       hidden;    // [NT_MAX * Fx]
    std::vector<float>       down_out;  // [NT_MAX * L]
    std::vector<dp_blk_q8_0> q8_up;
    std::vector<float>       q8_up_df;
    std::vector<int32_t>     q8_up_sum;
    std::vector<dp_blk_q8_0> q8_dn;
    std::vector<float>       q8_dn_df;
    std::vector<int32_t>     q8_dn_sum;
    std::vector<int8_t>      aif_xq_up;
    std::vector<float>       aif_xd_up;
    std::vector<float>       aif_xs_up;
    std::vector<int8_t>      aif_xq_dn;
    std::vector<float>       aif_xd_dn;
    std::vector<float>       aif_xs_dn;
};

static void quantize_q8_0_dispatch(
        cpu_isa_tier isa, const float * x, dp_blk_q8_0 * y, float * y_df, int32_t * y_sum, int64_t n) {
#if DP_X86
    if (isa != cpu_isa_tier::SCALAR) {
        dp_quantize_q8_0_avx2(x, y, y_df, y_sum, n);
        return;
    }
#else
    (void) isa;
#endif
    dp_quantize_q8_0_scalar(x, y, y_df, y_sum, n);
}

static void eval_one_expert_cpu(
        cpu_isa_tier                         isa,
        const llama_dual_pf_cpu_expert_task & task,
        const float                        * latent,
        int64_t                              L,
        int64_t                              Fx,
        float                                relu_clamp,
        float                              * out_accum,
        cpu_worker_scratch                 & sc) {
    if (task.n_pairs <= 0 || !task.w_up || !task.w_down) {
        return;
    }

    // Allow optional external SIMD kernel (e.g., Nano-1) to handle the expert directly.
    if (auto ext_fn = g_ext_cpu_kernel.fn.load(std::memory_order_acquire)) {
        if (ext_fn(task, latent, L, Fx, relu_clamp, out_accum, g_ext_cpu_kernel.ud.load(std::memory_order_relaxed))) {
            return;
        }
    }

    const int max_nt = (isa == cpu_isa_tier::AVX512_VNNI) ? 8 : 4;
    if ((int64_t) sc.hidden.size() < (int64_t) max_nt * Fx) {
        sc.hidden.resize((size_t) max_nt * (size_t) Fx);
    }
    if ((int64_t) sc.down_out.size() < (int64_t) max_nt * L) {
        sc.down_out.resize((size_t) max_nt * (size_t) L);
    }

    const float * e8m0_lut = dp_e8m0_half_lut();
    const bool up_is_aif = ggml_is_aif25_v3(task.type_up);
    const bool dn_is_aif = ggml_is_aif25_v3(task.type_down);

    const int64_t nb_up = L / 32;
    const int64_t nb_dn = Fx / 32;
    const int64_t ch_up = L / AIF25_V3_CHUNK_K;
    const int64_t ch_dn = Fx / AIF25_V3_CHUNK_K;

    if (task.type_up == GGML_TYPE_MXFP4) {
        sc.q8_up.resize((size_t) max_nt * (size_t) nb_up);
        sc.q8_up_df.resize((size_t) max_nt * (size_t) nb_up);
        sc.q8_up_sum.resize((size_t) max_nt * (size_t) nb_up);
    } else if (up_is_aif) {
        sc.aif_xq_up.resize((size_t) max_nt * (size_t) L);
        sc.aif_xd_up.resize((size_t) max_nt * (size_t) ch_up);
        sc.aif_xs_up.resize((size_t) max_nt * (size_t) ch_up);
    }
    if (task.type_down == GGML_TYPE_MXFP4) {
        sc.q8_dn.resize((size_t) max_nt * (size_t) nb_dn);
        sc.q8_dn_df.resize((size_t) max_nt * (size_t) nb_dn);
        sc.q8_dn_sum.resize((size_t) max_nt * (size_t) nb_dn);
    } else if (dn_is_aif) {
        sc.aif_xq_dn.resize((size_t) max_nt * (size_t) Fx);
        sc.aif_xd_dn.resize((size_t) max_nt * (size_t) ch_dn);
        sc.aif_xs_dn.resize((size_t) max_nt * (size_t) ch_dn);
    }

    for (int p0 = 0; p0 < task.n_pairs; ) {
        const int rem = task.n_pairs - p0;
        int nt = 1;
        if (max_nt >= 8 && rem >= 8) { nt = 8; }
        else if (rem >= 4)           { nt = 4; }
        else if (rem >= 2)           { nt = 2; }

        // 1. Up projection: hidden[t, 0..Fx) = W_up * latent[tok_t, 0..L)
        float * h_ptrs[8];
        for (int t = 0; t < nt; ++t) {
            h_ptrs[t] = sc.hidden.data() + (size_t) t * (size_t) Fx;
        }

        if (task.type_up == GGML_TYPE_MXFP4) {
            const dp_blk_q8_0 * y_p[8];
            const float       * df_p[8];
            const int32_t     * sm_p[8];
            for (int t = 0; t < nt; ++t) {
                const int32_t tok = task.pair_toks[p0 + t];
                dp_blk_q8_0 * y  = sc.q8_up.data()     + (size_t) t * (size_t) nb_up;
                float       * df = sc.q8_up_df.data()  + (size_t) t * (size_t) nb_up;
                int32_t     * sm = sc.q8_up_sum.data() + (size_t) t * (size_t) nb_up;
                quantize_q8_0_dispatch(isa, latent + (size_t) tok * (size_t) L, y, df, sm, L);
                y_p[t]  = y;
                df_p[t] = df;
                sm_p[t] = sm;
            }
            dp_mxfp4_dispatch(isa, (const char *) task.w_up, task.row_nb_up, 0, Fx, L, nt,
                              y_p, df_p, sm_p, e8m0_lut, h_ptrs, /*skip_zero=*/false);
        } else if (up_is_aif) {
            const int span = ggml_aif25_v3_span(task.type_up);
            const size_t slab_bytes = ggml_aif25_v3_slab_nbytes(task.type_up, L);
            const int8_t * xq_p[8];
            const float  * xd_p[8];
            const float  * xs_p[8];
            for (int t = 0; t < nt; ++t) {
                const int32_t tok = task.pair_toks[p0 + t];
                int8_t * xq = sc.aif_xq_up.data() + (size_t) t * (size_t) L;
                float  * xd = sc.aif_xd_up.data() + (size_t) t * (size_t) ch_up;
                float  * xs = sc.aif_xs_up.data() + (size_t) t * (size_t) ch_up;
                ggml_aif25_v3_rotate_pack_x_q8_1(task.type_up, latent + (size_t) tok * (size_t) L, L, xq, xd, xs);
                xq_p[t] = xq;
                xd_p[t] = xd;
                xs_p[t] = xs;
            }
            const int64_t n_slabs = Fx / AIF25_V3_SLAB_ROWS;
            const uint8_t * base  = (const uint8_t *) task.w_up;
            for (int64_t g = 0; g < n_slabs; ++g) {
                float * dst_g[8];
                for (int t = 0; t < nt; ++t) {
                    dst_g[t] = h_ptrs[t] + g * AIF25_V3_SLAB_ROWS;
                }
                dp_aif25_dispatch(isa, span, base + (size_t) g * slab_bytes, L, nt,
                                  xq_p, xd_p, xs_p, dst_g, /*skip_zero=*/false);
            }
        } else if (task.type_up == GGML_TYPE_F32) {
            const char * w_base = (const char *) task.w_up;
            for (int64_t r = 0; r < Fx; ++r) {
                const float * wr = (const float *) (w_base + (size_t) r * task.row_nb_up);
                for (int t = 0; t < nt; ++t) {
                    const float * xt = latent + (size_t) task.pair_toks[p0 + t] * (size_t) L;
                    float s = 0.0f;
                    for (int64_t k = 0; k < L; ++k) {
                        s = std::fmaf(wr[k], xt[k], s);
                    }
                    h_ptrs[t][r] = s;
                }
            }
        } else {
            GGML_ABORT("dual-prefill: unsupported CPU up weight type %s", ggml_type_name(task.type_up));
        }

        // 2. Fused clamped ReLU^2 activation in-place (L1/L2 resident)
        for (int t = 0; t < nt; ++t) {
            float * hp = h_ptrs[t];
            for (int64_t i = 0; i < Fx; ++i) {
                hp[i] = clamp_relu2(hp[i], relu_clamp);
            }
        }

        // 3. Down projection: down_out[t, 0..L) = W_down * hidden[t, 0..Fx) (zero-block skipping ON)
        float * d_ptrs[8];
        for (int t = 0; t < nt; ++t) {
            d_ptrs[t] = sc.down_out.data() + (size_t) t * (size_t) L;
        }

        if (task.type_down == GGML_TYPE_MXFP4) {
            const dp_blk_q8_0 * y_p[8];
            const float       * df_p[8];
            const int32_t     * sm_p[8];
            for (int t = 0; t < nt; ++t) {
                dp_blk_q8_0 * y  = sc.q8_dn.data()     + (size_t) t * (size_t) nb_dn;
                float       * df = sc.q8_dn_df.data()  + (size_t) t * (size_t) nb_dn;
                int32_t     * sm = sc.q8_dn_sum.data() + (size_t) t * (size_t) nb_dn;
                quantize_q8_0_dispatch(isa, h_ptrs[t], y, df, sm, Fx);
                y_p[t]  = y;
                df_p[t] = df;
                sm_p[t] = sm;
            }
            dp_mxfp4_dispatch(isa, (const char *) task.w_down, task.row_nb_dn, 0, L, Fx, nt,
                              y_p, df_p, sm_p, e8m0_lut, d_ptrs, /*skip_zero=*/true);
        } else if (dn_is_aif) {
            const int span = ggml_aif25_v3_span(task.type_down);
            const size_t slab_bytes = ggml_aif25_v3_slab_nbytes(task.type_down, Fx);
            const int8_t * xq_p[8];
            const float  * xd_p[8];
            const float  * xs_p[8];
            for (int t = 0; t < nt; ++t) {
                int8_t * xq = sc.aif_xq_dn.data() + (size_t) t * (size_t) Fx;
                float  * xd = sc.aif_xd_dn.data() + (size_t) t * (size_t) ch_dn;
                float  * xs = sc.aif_xs_dn.data() + (size_t) t * (size_t) ch_dn;
                ggml_aif25_v3_rotate_pack_x_q8_1(task.type_down, h_ptrs[t], Fx, xq, xd, xs);
                xq_p[t] = xq;
                xd_p[t] = xd;
                xs_p[t] = xs;
            }
            const int64_t n_slabs = L / AIF25_V3_SLAB_ROWS;
            const uint8_t * base  = (const uint8_t *) task.w_down;
            for (int64_t g = 0; g < n_slabs; ++g) {
                float * dst_g[8];
                for (int t = 0; t < nt; ++t) {
                    dst_g[t] = d_ptrs[t] + g * AIF25_V3_SLAB_ROWS;
                }
                dp_aif25_dispatch(isa, span, base + (size_t) g * slab_bytes, Fx, nt,
                                  xq_p, xd_p, xs_p, dst_g, /*skip_zero=*/true);
            }
        } else if (task.type_down == GGML_TYPE_F32) {
            const char * w_base = (const char *) task.w_down;
            for (int64_t r = 0; r < L; ++r) {
                const float * wr = (const float *) (w_base + (size_t) r * task.row_nb_dn);
                for (int t = 0; t < nt; ++t) {
                    const float * ht = h_ptrs[t];
                    float s = 0.0f;
                    for (int64_t k = 0; k < Fx; ++k) {
                        s = std::fmaf(wr[k], ht[k], s);
                    }
                    d_ptrs[t][r] = s;
                }
            }
        } else {
            GGML_ABORT("dual-prefill: unsupported CPU down weight type %s", ggml_type_name(task.type_down));
        }

        // 4. Weighted scatter-add into thread-local out_accum[tok_t, 0..L)
        for (int t = 0; t < nt; ++t) {
            const int32_t tok = task.pair_toks[p0 + t];
            const float   wt  = task.pair_wts[p0 + t];
            float       * dst = out_accum + (size_t) tok * (size_t) L;
            const float * src = d_ptrs[t];
            for (int64_t k = 0; k < L; ++k) {
                dst[k] += wt * src[k];
            }
        }

        p0 += nt;
    }
}

// =================================================================================================
// Persistent All-Physical-Core Worker Pool (Async Dispatch + Zero Idle Burn)
// =================================================================================================

class dual_pf_worker_pool {
public:
    explicit dual_pf_worker_pool(int n_threads) : n_thr(std::max(1, n_threads)) {
        if (n_thr > 1) {
            workers.reserve((size_t) n_thr);
            for (int tid = 0; tid < n_thr; ++tid) {
                workers.emplace_back([this, tid]() { worker_loop(tid); });
            }
        }
    }

    ~dual_pf_worker_pool() {
        wait();
        {
            std::lock_guard<std::mutex> lk(mu);
            stopping = true;
            ++epoch;
        }
        cv_work.notify_all();
        for (auto & th : workers) {
            if (th.joinable()) {
                th.join();
            }
        }
    }

    int num_threads() const { return n_thr; }

    // Asynchronous dynamic-work-stealing dispatch: invokes fn(tid, item_idx) for item_idx in [0, n_items).
    // Returns immediately so the caller can drive GPU / PCIe DMA concurrently!
    void launch_async(int n_items, std::function<void(int tid, int item_idx)> fn) {
        wait();
        if (n_items <= 0) {
            return;
        }
        if (n_thr == 1) {
            for (int i = 0; i < n_items; ++i) {
                fn(0, i);
            }
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            cur_fn      = std::move(fn);
            cur_items   = n_items;
            next_item.store(0, std::memory_order_relaxed);
            active_left = n_thr;
            busy        = true;
            ++epoch;
        }
        cv_work.notify_all();
    }

    void wait() {
        if (n_thr == 1) {
            return;
        }
        std::unique_lock<std::mutex> lk(mu);
        cv_done.wait(lk, [this]() { return !busy; });
    }

private:
    void worker_loop(int tid) {
        uint64_t seen = 0;
        while (true) {
            std::unique_lock<std::mutex> lk(mu);
            cv_work.wait(lk, [&]() { return stopping || epoch != seen; });
            if (stopping) {
                return;
            }
            seen = epoch;
            const int total = cur_items;
            auto fn_copy = cur_fn;
            lk.unlock();

            while (true) {
                const int idx = next_item.fetch_add(1, std::memory_order_relaxed);
                if (idx >= total) {
                    break;
                }
                fn_copy(tid, idx);
            }

            lk.lock();
            if (--active_left == 0) {
                busy = false;
                cv_done.notify_one();
            }
        }
    }

    int n_thr = 1;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::function<void(int, int)> cur_fn;
    int cur_items = 0;
    std::atomic<int> next_item{0};
    int active_left = 0;
    uint64_t epoch = 0;
    bool busy = false;
    bool stopping = false;
};

static bool dual_pf_weight_type_ok(ggml_type t) {
    return t == GGML_TYPE_MXFP4 || t == GGML_TYPE_AIF25_V3 || t == GGML_TYPE_AIF25_V3_128 || t == GGML_TYPE_F32;
}

static size_t compact_expert_bytes(const ggml_tensor * w) {
    return (size_t) w->nb[1] * (size_t) w->ne[1];
}

// =================================================================================================
// Reusable GPU Chunk Runner (Compact Pair-Gathered MUL_MAT_ID -> ReLU^2 -> MUL_MAT_ID -> SET_ROWS)
// =================================================================================================

struct gpu_ring_bank {
    // Pinned host staging + device staging for up + down weights of `bank_exp` experts.
    ggml_backend_buffer_ptr host_buf;
    ggml_backend_buffer_ptr dev_buf;
    uint8_t               * host_ptr = nullptr;
    ggml_context_ptr        raw_ctx;
    ggml_tensor           * dev_raw  = nullptr; // I8 [bank_bytes] for async H2D target

    // Per-bank pinned host + device metadata buffers (100% async non-blocking DMA, zero host stall)
    ggml_backend_buffer_ptr meta_host_buf;
    int32_t               * tok_ids_h      = nullptr; // [max_chunk_pairs]
    int32_t               * exp_slots_h    = nullptr; // [max_chunk_pairs]
    int64_t               * route_idxs_h   = nullptr; // [max_chunk_pairs]
    ggml_context_ptr        meta_ctx;
    ggml_backend_buffer_ptr meta_buf;
    ggml_tensor           * tok_ids_dev    = nullptr; // I32 [max_chunk_pairs]
    ggml_tensor           * exp_slots_dev  = nullptr; // I32 [1, max_chunk_pairs]
    ggml_tensor           * route_idxs_dev = nullptr; // I64 [max_chunk_pairs]

    ggml_backend_event_t    ev_h2d_done = nullptr;
    ggml_backend_event_t    ev_gpu_done = nullptr;
};

struct gpu_chunk_workspace {
    ggml_backend_t            backend_gpu  = nullptr;
    ggml_backend_t            backend_copy = nullptr;
    ggml_backend_dev_t        dev          = nullptr;
    ggml_backend_buffer_type_t buft_dev    = nullptr;
    ggml_backend_buffer_type_t buft_host   = nullptr;

    int64_t L               = 0;
    int64_t Fx              = 0;
    int64_t R               = 0;
    int64_t max_T           = 0;
    int64_t max_chunk_pairs = 0;
    int     n_banks         = 0;
    int     bank_exp        = 0;
    size_t  bank_bytes      = 0;

    // Shared GPU tensors for the active layer
    ggml_context_ptr        ws_ctx;
    ggml_backend_buffer_ptr ws_buf;
    ggml_tensor           * latent_dev    = nullptr; // F32 [L, max_T]
    ggml_tensor           * weights_dev   = nullptr; // F32 [1, R, max_T]
    ggml_tensor           * route_out_dev = nullptr; // F32 [L, R * max_T]
    ggml_tensor           * gpu_out_dev   = nullptr; // F32 [L, max_T]

    // Shared metadata buffers for Partition A (VRAM in-place chunks)
    ggml_tensor           * vram_tok_ids_dev    = nullptr; // I32 [max_chunk_pairs]
    ggml_tensor           * vram_exp_slots_dev  = nullptr; // I32 [1, max_chunk_pairs]
    ggml_tensor           * vram_route_idxs_dev = nullptr; // I64 [max_chunk_pairs]

    std::vector<gpu_ring_bank> banks;

    ggml_gallocr_t          galloc = nullptr;
    std::vector<uint8_t>    graph_mem; // reusable host arena for ggml_context per sub-graph

    bool ready = false;

    void release() {
        if (backend_copy) {
            ggml_backend_synchronize(backend_copy);
        }
        if (backend_gpu) {
            ggml_backend_synchronize(backend_gpu);
        }
        for (auto & b : banks) {
            if (b.ev_h2d_done) { ggml_backend_event_free(b.ev_h2d_done); b.ev_h2d_done = nullptr; }
            if (b.ev_gpu_done) { ggml_backend_event_free(b.ev_gpu_done); b.ev_gpu_done = nullptr; }
            b.meta_buf.reset();
            b.meta_ctx.reset();
            b.meta_host_buf.reset();
            b.tok_ids_h    = nullptr;
            b.exp_slots_h  = nullptr;
            b.route_idxs_h = nullptr;
            b.dev_buf.reset();
            b.host_buf.reset();
            b.raw_ctx.reset();
            b.host_ptr = nullptr;
            b.dev_raw  = nullptr;
        }
        banks.clear();
        if (galloc) {
            ggml_gallocr_free(galloc);
            galloc = nullptr;
        }
        ws_buf.reset();
        ws_ctx.reset();
        latent_dev          = nullptr;
        weights_dev         = nullptr;
        route_out_dev       = nullptr;
        gpu_out_dev         = nullptr;
        vram_tok_ids_dev    = nullptr;
        vram_exp_slots_dev  = nullptr;
        vram_route_idxs_dev = nullptr;
        if (backend_copy) {
            ggml_backend_free(backend_copy);
            backend_copy = nullptr;
        }
        ready = false;
    }

    ~gpu_chunk_workspace() {
        release();
    }

    bool init(ggml_backend_t gpu, int64_t l_dim, int64_t fx_dim, int64_t r_used,
              int64_t want_max_T, size_t max_exp_pair_bytes, int want_banks, int want_bank_exp) {
        if (ready && backend_gpu == gpu && L == l_dim && Fx == fx_dim && R == r_used &&
                max_T >= want_max_T && bank_bytes >= align_up_sz(max_exp_pair_bytes * (size_t) want_bank_exp + 1024u, 512u)) {
            return true;
        }
        release();
        if (!gpu) {
            return false;
        }
        backend_gpu = gpu;
        dev = ggml_backend_get_device(gpu);
        if (!dev) {
            return false;
        }
        buft_dev  = ggml_backend_dev_buffer_type(dev);
        buft_host = ggml_backend_dev_host_buffer_type(dev);
        if (!buft_dev) {
            return false;
        }
        if (!buft_host) {
            buft_host = ggml_backend_cpu_buffer_type();
        }

        // Check free VRAM and size workspace conservatively respecting the 24 GB (23,552 MiB) hard cap.
        size_t free_mem = 0, total_mem = 0;
        ggml_backend_dev_memory(dev, &free_mem, &total_mem);
        size_t avail_mem = free_mem;
        const size_t cap_24g = (size_t) 23552 << 20;
        if (total_mem > cap_24g) {
            const size_t used_mem = (total_mem > free_mem) ? (total_mem - free_mem) : 0;
            avail_mem = (cap_24g > used_mem) ? (cap_24g - used_mem) : 0;
        }
        const size_t safety_margin = (size_t) 384 << 20;

        L = l_dim;
        Fx = fx_dim;
        R = r_used;
        max_T = std::max<int64_t>(128, want_max_T);
        n_banks  = std::clamp(want_banks, 2, 6);
        bank_exp = std::clamp(want_bank_exp, 2, 16);
        max_chunk_pairs = std::min<int64_t>(2048, std::max<int64_t>(512, max_T));

        // Each bank stores up_weights [bank_exp] (512-byte aligned) + down_weights [bank_exp]
        bank_bytes = align_up_sz(max_exp_pair_bytes * (size_t) bank_exp + 1024u, 512u);

        auto est_vram = [&]() -> size_t {
            const size_t ring_sz    = (size_t) n_banks * bank_bytes;
            const size_t route_sz   = (size_t) L * (size_t) R * (size_t) max_T * sizeof(float);
            const size_t io_sz      = (size_t) L * (size_t) max_T * sizeof(float) * 2u + (size_t) R * (size_t) max_T * sizeof(float);
            const size_t chunk_scr  = (size_t) Fx * (size_t) max_chunk_pairs * sizeof(float) * 2u + (size_t) L * (size_t) max_chunk_pairs * sizeof(float) * 2u;
            return ring_sz + route_sz + io_sz + chunk_scr;
        };

        if (free_mem > 0) {
            while (max_chunk_pairs > 512 && est_vram() + safety_margin > avail_mem) {
                max_chunk_pairs /= 2;
            }
            while (n_banks > 2 && est_vram() + safety_margin > avail_mem) {
                --n_banks;
            }
            while (bank_exp > 4 && est_vram() + safety_margin > avail_mem) {
                bank_exp /= 2;
                bank_bytes = align_up_sz(max_exp_pair_bytes * (size_t) bank_exp + 1024u, 512u);
            }
            if (est_vram() + (size_t(128) << 20) > avail_mem) {
                LLAMA_LOG_WARN("%s: [NANO-DUAL-PF] insufficient cap-budget VRAM (%.1f MiB avail under cap, %.1f MiB free, need %.1f MiB): declining\n",
                        __func__, avail_mem / 1048576.0, free_mem / 1048576.0, est_vram() / 1048576.0);
                return false;
            }
        }

        // Dedicated hardware copy stream for overlapped H2D PCIe DMA
        backend_copy = ggml_backend_dev_init(dev, nullptr);
        if (!backend_copy) {
            LLAMA_LOG_WARN("%s: [NANO-DUAL-PF] cannot create copy backend\n", __func__);
            return false;
        }
        ggml_backend_synchronize(backend_copy);

        // Allocate shared workspace tensors on GPU
        {
            ggml_init_params p = { 16u * ggml_tensor_overhead(), nullptr, true };
            ws_ctx.reset(ggml_init(p));
            if (!ws_ctx) { release(); return false; }
            latent_dev          = ggml_new_tensor_2d(ws_ctx.get(), GGML_TYPE_F32, L, max_T);
            weights_dev         = ggml_new_tensor_3d(ws_ctx.get(), GGML_TYPE_F32, 1, R, max_T);
            route_out_dev       = ggml_new_tensor_2d(ws_ctx.get(), GGML_TYPE_F32, L, R * max_T);
            gpu_out_dev         = ggml_new_tensor_2d(ws_ctx.get(), GGML_TYPE_F32, L, max_T);
            vram_tok_ids_dev    = ggml_new_tensor_1d(ws_ctx.get(), GGML_TYPE_I32, max_chunk_pairs);
            vram_exp_slots_dev  = ggml_new_tensor_2d(ws_ctx.get(), GGML_TYPE_I32, 1, max_chunk_pairs);
            vram_route_idxs_dev = ggml_new_tensor_1d(ws_ctx.get(), GGML_TYPE_I64, max_chunk_pairs);
            ws_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ws_ctx.get(), buft_dev));
            if (!ws_buf) { release(); return false; }
        }

        // Allocate multi-bank pinned host + VRAM staging ring + hardware events
        banks.resize((size_t) n_banks);
        for (int b = 0; b < n_banks; ++b) {
            auto & bk = banks[(size_t) b];
            bk.host_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, bank_bytes));
            if (!bk.host_buf) { release(); return false; }
            bk.host_ptr = (uint8_t *) ggml_backend_buffer_get_base(bk.host_buf.get());

            ggml_init_params rp = { 4u * ggml_tensor_overhead(), nullptr, true };
            bk.raw_ctx.reset(ggml_init(rp));
            if (!bk.raw_ctx) { release(); return false; }
            bk.dev_raw = ggml_new_tensor_1d(bk.raw_ctx.get(), GGML_TYPE_I8, (int64_t) bank_bytes);
            bk.dev_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(bk.raw_ctx.get(), buft_dev));
            if (!bk.dev_buf) { release(); return false; }

            const size_t tok_b  = align_up_sz((size_t) max_chunk_pairs * sizeof(int32_t), 64u);
            const size_t ridx_b = align_up_sz((size_t) max_chunk_pairs * sizeof(int64_t), 64u);
            bk.meta_host_buf.reset(ggml_backend_buft_alloc_buffer(buft_host, tok_b * 2u + ridx_b));
            if (!bk.meta_host_buf) { release(); return false; }
            uint8_t * mh = (uint8_t *) ggml_backend_buffer_get_base(bk.meta_host_buf.get());
            bk.tok_ids_h    = (int32_t *) (mh);
            bk.exp_slots_h  = (int32_t *) (mh + tok_b);
            bk.route_idxs_h = (int64_t *) (mh + tok_b * 2u);

            ggml_init_params mp = { 8u * ggml_tensor_overhead(), nullptr, true };
            bk.meta_ctx.reset(ggml_init(mp));
            if (!bk.meta_ctx) { release(); return false; }
            bk.tok_ids_dev    = ggml_new_tensor_1d(bk.meta_ctx.get(), GGML_TYPE_I32, max_chunk_pairs);
            bk.exp_slots_dev  = ggml_new_tensor_2d(bk.meta_ctx.get(), GGML_TYPE_I32, 1, max_chunk_pairs);
            bk.route_idxs_dev = ggml_new_tensor_1d(bk.meta_ctx.get(), GGML_TYPE_I64, max_chunk_pairs);
            bk.meta_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(bk.meta_ctx.get(), buft_dev));
            if (!bk.meta_buf) { release(); return false; }

            bk.ev_h2d_done = ggml_backend_event_new(dev);
            bk.ev_gpu_done = ggml_backend_event_new(dev);
            if (!bk.ev_h2d_done || !bk.ev_gpu_done) { release(); return false; }
        }

        galloc = ggml_gallocr_new(buft_dev);
        if (!galloc) { release(); return false; }

        graph_mem.resize(256u * 1024u);
        ready = true;
        return true;
    }

    // Launch one compact chunk [0..n_pairs) on backend_gpu:
    //   x_chunk = get_rows(latent_dev, tok_ids_dev)
    //   u       = mul_mat_id(w_up, x_chunk, exp_slots_dev)       [with op_params[7] = n_active_exp]
    //   a       = sqr(clamp(u, 0, relu_clamp))
    //   d       = mul_mat_id(w_down, a, exp_slots_dev)           [with op_params[7] = n_active_exp]
    //   route_out_dev[route_idxs_dev] = d
    bool launch_chunk(
            const ggml_tensor * w_up,
            const ggml_tensor * w_down,
            ggml_tensor       * tok_ids_buf,
            ggml_tensor       * exp_slots_buf,
            ggml_tensor       * route_idxs_buf,
            int64_t             n_pairs,
            int32_t             n_active_exp,
            int64_t             T_cur,
            float               relu_clamp) {
        if (n_pairs <= 0) {
            return true;
        }
        ggml_init_params gp = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * gctx = ggml_init(gp);
        if (!gctx) {
            return false;
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 64, false);

        ggml_tensor * lat_v  = ggml_view_2d(gctx, latent_dev, L, T_cur, latent_dev->nb[1], 0);
        ggml_tensor * rout_v = ggml_view_2d(gctx, route_out_dev, L, R * T_cur, route_out_dev->nb[1], 0);
        ggml_tensor * tok_v  = ggml_view_1d(gctx, tok_ids_buf, n_pairs, 0);
        ggml_tensor * slot_v = ggml_view_2d(gctx, exp_slots_buf, 1, n_pairs, exp_slots_buf->nb[1], 0);
        ggml_tensor * ridx_v = ggml_view_1d(gctx, route_idxs_buf, n_pairs, 0);

        ggml_tensor * x_g = ggml_get_rows(gctx, lat_v, tok_v);                // [L, n_pairs]
        ggml_tensor * x3  = ggml_reshape_3d(gctx, x_g, L, 1, n_pairs);        // [L, 1, n_pairs]
        ggml_tensor * up  = ggml_mul_mat_id(gctx, const_cast<ggml_tensor *>(w_up), x3, slot_v);
        up->op_params[DUAL_PF_MMID_HEUR_NEXP_WORD] = n_active_exp;

        ggml_tensor * act = up;
        if (relu_clamp > 0.0f) {
            act = ggml_scale(gctx, ggml_tanh(gctx, ggml_scale(gctx, act, 1.0f / relu_clamp)), relu_clamp);
        }
        act = ggml_sqr(gctx, ggml_relu(gctx, act));

        ggml_tensor * dn = ggml_mul_mat_id(gctx, const_cast<ggml_tensor *>(w_down), act, slot_v);
        dn->op_params[DUAL_PF_MMID_HEUR_NEXP_WORD] = n_active_exp;

        ggml_tensor * dn2 = ggml_reshape_2d(gctx, dn, L, n_pairs);
        ggml_tensor * sc  = ggml_set_rows(gctx, rout_v, dn2, ridx_v);
        ggml_build_forward_expand(gf, sc);

        const bool alloc_ok = ggml_gallocr_alloc_graph(galloc, gf);
        if (!alloc_ok) {
            ggml_free(gctx);
            return false;
        }
        const ggml_status st = ggml_backend_graph_compute_async(backend_gpu, gf);
        ggml_free(gctx);
        return st == GGML_STATUS_SUCCESS;
    }

    // Reduce route_out_dev [L, R * T_cur] weighted by weights_dev [1, R, T_cur] into gpu_out_dev [L, T_cur].
    bool launch_reduce(int64_t T_cur) {
        ggml_init_params gp = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * gctx = ggml_init(gp);
        if (!gctx) {
            return false;
        }
        ggml_cgraph * gf = ggml_new_graph_custom(gctx, 32, false);

        ggml_tensor * r3   = ggml_view_3d(gctx, route_out_dev, L, R, T_cur,
                                          route_out_dev->nb[1], route_out_dev->nb[1] * (size_t) R, 0);
        ggml_tensor * w3   = ggml_view_3d(gctx, weights_dev, 1, R, T_cur,
                                          weights_dev->nb[1], weights_dev->nb[2], 0);
        ggml_tensor * prod = ggml_mul(gctx, r3, w3);
        ggml_tensor * perm = ggml_cont(gctx, ggml_permute(gctx, prod, 1, 0, 2, 3)); // [R, L, T_cur]
        ggml_tensor * sum  = ggml_sum_rows(gctx, perm);                             // [1, L, T_cur]
        ggml_tensor * out2 = ggml_reshape_2d(gctx, sum, L, T_cur);
        ggml_tensor * dstv = ggml_view_2d(gctx, gpu_out_dev, L, T_cur, gpu_out_dev->nb[1], 0);
        ggml_tensor * cpy  = ggml_cpy(gctx, out2, dstv);
        ggml_build_forward_expand(gf, cpy);

        const bool alloc_ok = ggml_gallocr_alloc_graph(galloc, gf);
        if (!alloc_ok) {
            ggml_free(gctx);
            return false;
        }
        const ggml_status st = ggml_backend_graph_compute_async(backend_gpu, gf);
        ggml_free(gctx);
        return st == GGML_STATUS_SUCCESS;
    }
};

// Execute Partition A (VRAM-resident in-place) + Partition B (multi-bank PCIe DMA ring -> GPU) +
// Partition C (all-core CPU parallel) concurrently for a single bucket (or a list of buckets).
struct bucket_exec_input {
    const ggml_tensor * w_up_host      = nullptr;
    const ggml_tensor * w_down_host    = nullptr;
    const ggml_tensor * bank_up_vram   = nullptr;
    const ggml_tensor * bank_down_vram = nullptr;
    llama_dual_pf_bucket_plan plan;
};

static bool execute_buckets_dual_engine(
        gpu_chunk_workspace              * gpu_ws,      // may be nullptr for pure-CPU fallback
        dual_pf_worker_pool              & cpu_pool,
        cpu_isa_tier                       cpu_isa,
        std::vector<cpu_worker_scratch>  & thr_scratch,
        std::vector<std::vector<float>>  & thr_out,
        std::vector<float>               & gpu_out_host,
        const std::vector<bucket_exec_input> & buckets,
        const float                      * latent_host, // [L, T]
        const float                      * weights_host,// [R, T]
        int64_t                            L,
        int64_t                            Fx,
        int64_t                            R,
        int64_t                            T,
        float                              relu_clamp,
        float                            * dst_out,     // [L, T]
        uint64_t                         * out_vram_exps = nullptr,
        uint64_t                         * out_ring_exps = nullptr,
        uint64_t                         * out_cpu_exps  = nullptr) {
    // 1. Collect all CPU tasks across all buckets (LPT-sorted descending by pair count so heaviest start first).
    std::vector<llama_dual_pf_cpu_expert_task> cpu_tasks;
    size_t n_gpu_vram_exps  = 0;
    size_t n_gpu_stage_exps = 0;

    for (const auto & bk : buckets) {
        n_gpu_vram_exps  += bk.plan.vram_exps.size();
        n_gpu_stage_exps += bk.plan.stage_exps.size();
        const size_t up_row_nb = bk.w_up_host->nb[1];
        const size_t dn_row_nb = bk.w_down_host->nb[1];
        const uint8_t * up_base = (const uint8_t *) bk.w_up_host->data;
        const uint8_t * dn_base = (const uint8_t *) bk.w_down_host->data;

        for (const auto & ce : bk.plan.cpu_exps) {
            llama_dual_pf_cpu_expert_task task;
            task.w_up      = up_base + (size_t) ce.local_id * bk.w_up_host->nb[2];
            task.w_down    = dn_base + (size_t) ce.local_id * bk.w_down_host->nb[2];
            task.type_up   = bk.w_up_host->type;
            task.type_down = bk.w_down_host->type;
            task.row_nb_up = up_row_nb;
            task.row_nb_dn = dn_row_nb;
            task.pair_toks = bk.plan.pair_tok.data() + ce.pair_beg;
            task.pair_wts  = bk.plan.pair_wt.data()  + ce.pair_beg;
            task.n_pairs   = ce.n_pairs;
            cpu_tasks.push_back(task);
        }
    }

    if (out_vram_exps) { *out_vram_exps += (uint64_t) n_gpu_vram_exps; }
    if (out_ring_exps) { *out_ring_exps += (uint64_t) n_gpu_stage_exps; }
    if (out_cpu_exps)  { *out_cpu_exps  += (uint64_t) cpu_tasks.size(); }

    const bool has_gpu_work = (n_gpu_vram_exps + n_gpu_stage_exps) > 0 && gpu_ws != nullptr && gpu_ws->ready;
    const bool has_cpu_work = !cpu_tasks.empty();

    // If GPU workspace isn't available (e.g., pure-CPU test emulation), route any GPU partitions cleanly to CPU.
    if ((n_gpu_vram_exps + n_gpu_stage_exps) > 0 && !has_gpu_work) {
        for (const auto & bk : buckets) {
            const size_t up_row_nb = bk.w_up_host->nb[1];
            const size_t dn_row_nb = bk.w_down_host->nb[1];
            const uint8_t * up_base = (const uint8_t *) bk.w_up_host->data;
            const uint8_t * dn_base = (const uint8_t *) bk.w_down_host->data;
            auto append_list = [&](const std::vector<llama_dual_pf_bucket_plan::active_exp> & lst) {
                for (const auto & ae : lst) {
                    llama_dual_pf_cpu_expert_task task;
                    task.w_up      = up_base + (size_t) ae.local_id * bk.w_up_host->nb[2];
                    task.w_down    = dn_base + (size_t) ae.local_id * bk.w_down_host->nb[2];
                    task.type_up   = bk.w_up_host->type;
                    task.type_down = bk.w_down_host->type;
                    task.row_nb_up = up_row_nb;
                    task.row_nb_dn = dn_row_nb;
                    task.pair_toks = bk.plan.pair_tok.data() + ae.pair_beg;
                    task.pair_wts  = bk.plan.pair_wt.data()  + ae.pair_beg;
                    task.n_pairs   = ae.n_pairs;
                    cpu_tasks.push_back(task);
                }
            };
            append_list(bk.plan.vram_exps);
            append_list(bk.plan.stage_exps);
        }
    }

    const int n_thr = cpu_pool.num_threads();
    const size_t out_elems = (size_t) L * (size_t) T;

    // 2. Fire CPU Partition C ASYNCHRONOUSLY across all physical cores BEFORE GPU/DMA starts!
    if (!cpu_tasks.empty()) {
        std::sort(cpu_tasks.begin(), cpu_tasks.end(),
                  [](const llama_dual_pf_cpu_expert_task & a, const llama_dual_pf_cpu_expert_task & b) {
                      return a.n_pairs > b.n_pairs; // LPT ordering minimizes straggler tail
                  });
        if ((int) thr_scratch.size() < n_thr) { thr_scratch.resize((size_t) n_thr); }
        if ((int) thr_out.size() < n_thr)     { thr_out.resize((size_t) n_thr); }
        for (int tid = 0; tid < n_thr; ++tid) {
            thr_out[(size_t) tid].assign(out_elems, 0.0f);
        }
        cpu_pool.launch_async((int) cpu_tasks.size(), [&](int tid, int idx) {
            eval_one_expert_cpu(cpu_isa, cpu_tasks[(size_t) idx], latent_host, L, Fx, relu_clamp,
                                thr_out[(size_t) tid].data(), thr_scratch[(size_t) tid]);
        });
    }

    // 3. Simultaneously drive GPU Partition A (VRAM in-place) + Partition B (Multi-Bank PCIe DMA Ring)!
    bool gpu_ok = true;
    if (has_gpu_work) {
        const size_t lat_bytes   = out_elems * sizeof(float);
        const size_t wt_bytes    = (size_t) R * (size_t) T * sizeof(float);
        const size_t route_bytes = (size_t) L * (size_t) R * (size_t) T * sizeof(float);

        ggml_backend_tensor_memset(gpu_ws->route_out_dev, 0, 0, route_bytes);
        ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->latent_dev,  latent_host,  0, lat_bytes);
        ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->weights_dev, weights_host, 0, wt_bytes);

        std::vector<int32_t> chunk_tok;
        std::vector<int32_t> chunk_slot;
        std::vector<int64_t> chunk_ridx;
        chunk_tok.reserve((size_t) gpu_ws->max_chunk_pairs);
        chunk_slot.reserve((size_t) gpu_ws->max_chunk_pairs);
        chunk_ridx.reserve((size_t) gpu_ws->max_chunk_pairs);

        // 3a. Partition A: VRAM-resident experts IN-PLACE (zero PCIe weight transfer, zero cache eviction!)
        // Pack active VRAM experts into chunks <= max_chunk_pairs so every VRAM expert is read at most once.
        for (const auto & bk : buckets) {
            if (bk.plan.vram_exps.empty() || !bk.bank_up_vram || !bk.bank_down_vram) {
                continue;
            }
            const auto & vexps = bk.plan.vram_exps;
            size_t ei = 0;
            while (ei < vexps.size() && gpu_ok) {
                chunk_tok.clear();
                chunk_slot.clear();
                chunk_ridx.clear();
                int32_t chunk_n_exp = 0;

                while (ei < vexps.size()) {
                    const auto & ve = vexps[ei];
                    const int64_t add_p = ve.n_pairs;
                    if (!chunk_tok.empty() && (int64_t) chunk_tok.size() + add_p > gpu_ws->max_chunk_pairs) {
                        break;
                    }
                    // Handle an individual ultra-hot expert whose pair count exceeds max_chunk_pairs by sub-slicing it.
                    if (add_p > gpu_ws->max_chunk_pairs) {
                        for (int32_t off = 0; off < ve.n_pairs && gpu_ok; off += (int32_t) gpu_ws->max_chunk_pairs) {
                            const int32_t cnt = std::min<int32_t>(ve.n_pairs - off, (int32_t) gpu_ws->max_chunk_pairs);
                            chunk_tok.resize((size_t) cnt);
                            chunk_slot.assign((size_t) cnt, ve.vram_slot);
                            chunk_ridx.resize((size_t) cnt);
                            for (int32_t j = 0; j < cnt; ++j) {
                                const int32_t p = ve.pair_beg + off + j;
                                chunk_tok[(size_t) j]  = bk.plan.pair_tok[(size_t) p];
                                chunk_ridx[(size_t) j] = (int64_t) bk.plan.pair_route[(size_t) p];
                            }
                            ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->vram_tok_ids_dev,    chunk_tok.data(),  0, (size_t) cnt * sizeof(int32_t));
                            ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->vram_exp_slots_dev,  chunk_slot.data(), 0, (size_t) cnt * sizeof(int32_t));
                            ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->vram_route_idxs_dev, chunk_ridx.data(), 0, (size_t) cnt * sizeof(int64_t));
                            gpu_ok = gpu_ws->launch_chunk(bk.bank_up_vram, bk.bank_down_vram,
                                                          gpu_ws->vram_tok_ids_dev, gpu_ws->vram_exp_slots_dev, gpu_ws->vram_route_idxs_dev,
                                                          cnt, 1, T, relu_clamp);
                        }
                        chunk_tok.clear();
                        chunk_slot.clear();
                        chunk_ridx.clear();
                        ++ei;
                        continue;
                    }
                    for (int32_t j = 0; j < ve.n_pairs; ++j) {
                        const int32_t p = ve.pair_beg + j;
                        chunk_tok.push_back(bk.plan.pair_tok[(size_t) p]);
                        chunk_slot.push_back(ve.vram_slot);
                        chunk_ridx.push_back((int64_t) bk.plan.pair_route[(size_t) p]);
                    }
                    ++chunk_n_exp;
                    ++ei;
                }
                if (!chunk_tok.empty() && gpu_ok) {
                    const int64_t cnt = (int64_t) chunk_tok.size();
                    ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->vram_tok_ids_dev,    chunk_tok.data(),  0, (size_t) cnt * sizeof(int32_t));
                    ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->vram_exp_slots_dev,  chunk_slot.data(), 0, (size_t) cnt * sizeof(int32_t));
                    ggml_backend_tensor_set_async(gpu_ws->backend_gpu, gpu_ws->vram_route_idxs_dev, chunk_ridx.data(), 0, (size_t) cnt * sizeof(int64_t));
                    gpu_ok = gpu_ws->launch_chunk(bk.bank_up_vram, bk.bank_down_vram,
                                                  gpu_ws->vram_tok_ids_dev, gpu_ws->vram_exp_slots_dev, gpu_ws->vram_route_idxs_dev,
                                                  cnt, chunk_n_exp, T, relu_clamp);
                }
            }
        }

        // 3b. Partition B: Heaviest k RAM experts streamed over multi-bank pinned PCIe DMA ring!
        // Hardware events (ev_h2d_done / ev_gpu_done) overlap H2D weight DMA on backend_copy with
        // Tensor Core MMQ compute on backend_gpu with zero host sync bubbles until ring wrap.
        int ring_step = 0;
        for (const auto & bk : buckets) {
            if (bk.plan.stage_exps.empty() || !gpu_ok) {
                continue;
            }
            const auto & sexps      = bk.plan.stage_exps;
            const size_t up_exp_b   = compact_expert_bytes(bk.w_up_host);
            const size_t dn_exp_b   = compact_expert_bytes(bk.w_down_host);
            const uint8_t * up_base = (const uint8_t *) bk.w_up_host->data;
            const uint8_t * dn_base = (const uint8_t *) bk.w_down_host->data;

            size_t si = 0;
            while (si < sexps.size() && gpu_ok) {
                const int bank_idx = ring_step % gpu_ws->n_banks;
                const bool wrapped = ring_step >= gpu_ws->n_banks;
                auto & rbank = gpu_ws->banks[(size_t) bank_idx];

                // Pack up to bank_exp experts whose combined pairs fit within max_chunk_pairs
                // (if a single expert has > max_chunk_pairs, stage it alone and sub-chunk its pairs).
                int bc = 0;
                int64_t batch_pairs = 0;
                while (si + (size_t) bc < sexps.size() && bc < gpu_ws->bank_exp) {
                    const int64_t ep = sexps[si + (size_t) bc].n_pairs;
                    if (bc > 0 && batch_pairs + ep > gpu_ws->max_chunk_pairs) {
                        break;
                    }
                    batch_pairs += ep;
                    ++bc;
                    if (batch_pairs >= gpu_ws->max_chunk_pairs) {
                        break;
                    }
                }

                if (wrapped) {
                    // Wait ONLY for PCIe DMA to finish reading rbank.host_ptr (never stalls on GPU compute!).
                    ggml_backend_event_synchronize(rbank.ev_h2d_done);
                    // Hardware GPU stream-wait: DMA waits for prior compute on rbank.dev_raw without host bubble.
                    ggml_backend_event_wait(gpu_ws->backend_copy, rbank.ev_gpu_done);
                }

                const size_t up_total = (size_t) bc * up_exp_b;
                const size_t dn_off   = align_up_sz(up_total, 512u);
                const size_t dn_total = (size_t) bc * dn_exp_b;
                GGML_ASSERT(dn_off + dn_total <= gpu_ws->bank_bytes);

                // Stage bc experts into pinned host ring bank
                for (int i = 0; i < bc; ++i) {
                    const int32_t eid = sexps[si + (size_t) i].local_id;
                    std::memcpy(rbank.host_ptr + (size_t) i * up_exp_b,
                                up_base + (size_t) eid * bk.w_up_host->nb[2], up_exp_b);
                    std::memcpy(rbank.host_ptr + dn_off + (size_t) i * dn_exp_b,
                                dn_base + (size_t) eid * bk.w_down_host->nb[2], dn_exp_b);
                }

                // Async H2D weight transfer on dedicated copy stream
                ggml_backend_tensor_set_async(gpu_ws->backend_copy, rbank.dev_raw, rbank.host_ptr, 0, dn_off + dn_total);

                // Build bank-local typed weight tensors backed directly by rbank.dev_raw (zero view type mismatch)
                ggml_init_params vp = { 8u * ggml_tensor_overhead(), nullptr, true };
                ggml_context_ptr vctx(ggml_init(vp));
                ggml_tensor * dev_up = ggml_new_tensor_3d(vctx.get(), bk.w_up_host->type, L, Fx, bc);
                dev_up->buffer = rbank.dev_raw->buffer;
                dev_up->data   = (char *) rbank.dev_raw->data;
                GGML_ASSERT(dev_up->nb[1] == bk.w_up_host->nb[1] && dev_up->nb[2] == up_exp_b);

                ggml_tensor * dev_dn = ggml_new_tensor_3d(vctx.get(), bk.w_down_host->type, Fx, L, bc);
                dev_dn->buffer = rbank.dev_raw->buffer;
                dev_dn->data   = (char *) rbank.dev_raw->data + dn_off;
                GGML_ASSERT(dev_dn->nb[1] == bk.w_down_host->nb[1] && dev_dn->nb[2] == dn_exp_b);

                if (batch_pairs <= gpu_ws->max_chunk_pairs) {
                    int64_t cnt = 0;
                    for (int i = 0; i < bc; ++i) {
                        const auto & se = sexps[si + (size_t) i];
                        for (int32_t j = 0; j < se.n_pairs; ++j) {
                            const int32_t p = se.pair_beg + j;
                            rbank.tok_ids_h[cnt]    = bk.plan.pair_tok[(size_t) p];
                            rbank.exp_slots_h[cnt]  = i;
                            rbank.route_idxs_h[cnt] = (int64_t) bk.plan.pair_route[(size_t) p];
                            ++cnt;
                        }
                    }
                    ggml_backend_tensor_set_async(gpu_ws->backend_copy, rbank.tok_ids_dev,    rbank.tok_ids_h,    0, (size_t) cnt * sizeof(int32_t));
                    ggml_backend_tensor_set_async(gpu_ws->backend_copy, rbank.exp_slots_dev,  rbank.exp_slots_h,  0, (size_t) cnt * sizeof(int32_t));
                    ggml_backend_tensor_set_async(gpu_ws->backend_copy, rbank.route_idxs_dev, rbank.route_idxs_h, 0, (size_t) cnt * sizeof(int64_t));
                    ggml_backend_event_record(rbank.ev_h2d_done, gpu_ws->backend_copy);

                    // Compute stream waits in hardware for H2D bank readiness
                    ggml_backend_event_wait(gpu_ws->backend_gpu, rbank.ev_h2d_done);
                    gpu_ok = gpu_ws->launch_chunk(dev_up, dev_dn,
                                                  rbank.tok_ids_dev, rbank.exp_slots_dev, rbank.route_idxs_dev,
                                                  cnt, bc, T, relu_clamp);
                    ggml_backend_event_record(rbank.ev_gpu_done, gpu_ws->backend_gpu);
                } else {
                    // Single ultra-hot staged expert exceeding max_chunk_pairs: sub-chunk pairs on compute stream.
                    ggml_backend_event_record(rbank.ev_h2d_done, gpu_ws->backend_copy);
                    ggml_backend_event_wait(gpu_ws->backend_gpu, rbank.ev_h2d_done);
                    const auto & se = sexps[si];
                    for (int32_t off = 0; off < se.n_pairs && gpu_ok; off += (int32_t) gpu_ws->max_chunk_pairs) {
                        const int32_t cnt = std::min<int32_t>(se.n_pairs - off, (int32_t) gpu_ws->max_chunk_pairs);
                        chunk_tok.resize((size_t) cnt);
                        chunk_slot.assign((size_t) cnt, 0);
                        chunk_ridx.resize((size_t) cnt);
                        for (int32_t j = 0; j < cnt; ++j) {
                            const int32_t p = se.pair_beg + off + j;
                            chunk_tok[(size_t) j]  = bk.plan.pair_tok[(size_t) p];
                            chunk_ridx[(size_t) j] = (int64_t) bk.plan.pair_route[(size_t) p];
                        }
                        ggml_backend_tensor_set_async(gpu_ws->backend_gpu, rbank.tok_ids_dev,    chunk_tok.data(),  0, (size_t) cnt * sizeof(int32_t));
                        ggml_backend_tensor_set_async(gpu_ws->backend_gpu, rbank.exp_slots_dev,  chunk_slot.data(), 0, (size_t) cnt * sizeof(int32_t));
                        ggml_backend_tensor_set_async(gpu_ws->backend_gpu, rbank.route_idxs_dev, chunk_ridx.data(), 0, (size_t) cnt * sizeof(int64_t));
                        gpu_ok = gpu_ws->launch_chunk(dev_up, dev_dn,
                                                      rbank.tok_ids_dev, rbank.exp_slots_dev, rbank.route_idxs_dev,
                                                      cnt, 1, T, relu_clamp);
                    }
                    ggml_backend_event_record(rbank.ev_gpu_done, gpu_ws->backend_gpu);
                }

                si += (size_t) bc;
                ++ring_step;
            }
        }

        // 3c. Final GPU weighted reduction + async D2H of gpu_out [L, T]
        if (gpu_ok) {
            gpu_ok = gpu_ws->launch_reduce(T);
        }
        if (gpu_ok) {
            if (gpu_out_host.size() < out_elems) {
                gpu_out_host.resize(out_elems);
            }
            ggml_backend_tensor_get_async(gpu_ws->backend_gpu, gpu_ws->gpu_out_dev,
                                          gpu_out_host.data(), 0, out_elems * sizeof(float));
        }
        ggml_backend_synchronize(gpu_ws->backend_gpu);
        if (ring_step > 0) {
            ggml_backend_synchronize(gpu_ws->backend_copy);
        }
    }

    // 4. Join CPU Partition C and merge GPU + CPU partial sums cleanly into dst_out [L, T].
    if (!cpu_tasks.empty()) {
        cpu_pool.wait();
    }

    if (!gpu_ok) {
        return false;
    }

    if (has_gpu_work) {
        std::memcpy(dst_out, gpu_out_host.data(), out_elems * sizeof(float));
    } else {
        std::memset(dst_out, 0, out_elems * sizeof(float));
    }

    if (!cpu_tasks.empty()) {
        for (int tid = 0; tid < n_thr; ++tid) {
            const float * src = thr_out[(size_t) tid].data();
            for (size_t i = 0; i < out_elems; ++i) {
                dst_out[i] += src[i];
            }
        }
    }

    (void) has_cpu_work;
    return true;
}

} // namespace

// =================================================================================================
// Public Pure Helpers & Registration
// =================================================================================================

void llama_dual_pf_register_cpu_kernel(llama_dual_pf_cpu_kernel_fn fn, void * user_data) {
    g_ext_cpu_kernel.ud.store(user_data, std::memory_order_relaxed);
    g_ext_cpu_kernel.fn.store(fn, std::memory_order_release);
}

const char * llama_dual_pf_cpu_isa_name() {
    return isa_tier_cstr(pick_cpu_isa());
}

void llama_dual_pf_plan_bucket(
        const int32_t * ids,
        const float   * weights,
        int64_t         R,
        int64_t         T,
        int32_t         n_exp_bucket,
        const int32_t * logical_to_local,
        int32_t         n_expert_total,
        const int32_t * vram_slot_of_local,
        const llama_dual_pf_cost_params & cost,
        int             force_mode,
        llama_dual_pf_bucket_plan & out) {
    out.vram_exps.clear();
    out.stage_exps.clear();
    out.cpu_exps.clear();
    out.pair_tok.clear();
    out.pair_route.clear();
    out.pair_wt.clear();
    out.pair_vram_slot.clear();
    out.split = {};

    if (!ids || !weights || R <= 0 || T <= 0 || n_exp_bucket <= 0) {
        return;
    }

    // Pass 1: count active token-pairs per bucket-local expert
    std::vector<int32_t> counts((size_t) n_exp_bucket, 0);
    const int64_t n_total_routes = R * T;
    for (int64_t p = 0; p < n_total_routes; ++p) {
        const int32_t raw_id = ids[p];
        if (raw_id < 0) {
            continue;
        }
        int32_t loc = raw_id;
        if (logical_to_local) {
            if (raw_id >= n_expert_total) {
                continue;
            }
            loc = logical_to_local[raw_id];
        }
        if (loc < 0 || loc >= n_exp_bucket) {
            continue;
        }
        counts[(size_t) loc]++;
    }

    // Pass 2: separate active VRAM-resident vs RAM-resident experts
    std::vector<int32_t> ram_eids;
    std::vector<int32_t> vram_eids;
    ram_eids.reserve((size_t) n_exp_bucket);
    vram_eids.reserve((size_t) n_exp_bucket);
    int32_t total_active_pairs = 0;

    for (int32_t e = 0; e < n_exp_bucket; ++e) {
        if (counts[(size_t) e] <= 0) {
            continue;
        }
        total_active_pairs += counts[(size_t) e];
        const int32_t vslot = vram_slot_of_local ? vram_slot_of_local[e] : -1;
        if (vslot >= 0) {
            vram_eids.push_back(e);
        } else {
            ram_eids.push_back(e);
        }
    }

    if (total_active_pairs == 0) {
        return;
    }

    // Sort active RAM experts descending by token-pair count (tie-break by local_id ascending for determinism)
    std::sort(ram_eids.begin(), ram_eids.end(), [&](int32_t a, int32_t b) {
        return counts[(size_t) a] != counts[(size_t) b]
                ? (counts[(size_t) a] > counts[(size_t) b])
                : (a < b);
    });

    // Solve minimax split over descending RAM expert pair counts
    const int n_ram = (int) ram_eids.size();
    std::vector<int32_t> desc_cnts((size_t) n_ram);
    for (int i = 0; i < n_ram; ++i) {
        desc_cnts[(size_t) i] = counts[(size_t) ram_eids[(size_t) i]];
    }

    llama_dual_pf_split_result split;
    if (force_mode == 1) {
        // Force all RAM experts on CPU
        split.n_gpu_stage = 0;
        split.n_cpu_tail  = n_ram;
    } else if (force_mode == 2) {
        // Force all RAM experts on PCIe DMA ring -> GPU
        split.n_gpu_stage = n_ram;
        split.n_cpu_tail  = 0;
    } else {
        split = llama_dual_pf_solve_minimax_split(desc_cnts.data(), n_ram, cost);
    }
    out.split = split;

    // Assign compact offset ranges in pair_* arrays for every active expert
    std::vector<int32_t> write_pos((size_t) n_exp_bucket, -1);
    int32_t cursor = 0;

    out.vram_exps.reserve(vram_eids.size());
    for (int32_t e : vram_eids) {
        llama_dual_pf_bucket_plan::active_exp ae;
        ae.local_id  = e;
        ae.vram_slot = vram_slot_of_local[e];
        ae.n_pairs   = counts[(size_t) e];
        ae.pair_beg  = cursor;
        write_pos[(size_t) e] = cursor;
        cursor += ae.n_pairs;
        out.vram_exps.push_back(ae);
    }

    out.stage_exps.reserve((size_t) split.n_gpu_stage);
    for (int i = 0; i < split.n_gpu_stage; ++i) {
        const int32_t e = ram_eids[(size_t) i];
        llama_dual_pf_bucket_plan::active_exp ae;
        ae.local_id  = e;
        ae.vram_slot = -1;
        ae.n_pairs   = counts[(size_t) e];
        ae.pair_beg  = cursor;
        write_pos[(size_t) e] = cursor;
        cursor += ae.n_pairs;
        out.stage_exps.push_back(ae);
    }

    out.cpu_exps.reserve((size_t) split.n_cpu_tail);
    for (int i = split.n_gpu_stage; i < n_ram; ++i) {
        const int32_t e = ram_eids[(size_t) i];
        llama_dual_pf_bucket_plan::active_exp ae;
        ae.local_id  = e;
        ae.vram_slot = -1;
        ae.n_pairs   = counts[(size_t) e];
        ae.pair_beg  = cursor;
        write_pos[(size_t) e] = cursor;
        cursor += ae.n_pairs;
        out.cpu_exps.push_back(ae);
    }

    GGML_ASSERT(cursor == total_active_pairs);

    // Pass 3: scatter routes into expert-grouped compact pair arrays
    out.pair_tok.resize((size_t) total_active_pairs);
    out.pair_route.resize((size_t) total_active_pairs);
    out.pair_wt.resize((size_t) total_active_pairs);
    out.pair_vram_slot.resize((size_t) total_active_pairs);

    for (int64_t t = 0; t < T; ++t) {
        for (int64_t r = 0; r < R; ++r) {
            const int64_t p      = t * R + r;
            const int32_t raw_id = ids[p];
            if (raw_id < 0) {
                continue;
            }
            int32_t loc = raw_id;
            if (logical_to_local) {
                if (raw_id >= n_expert_total) {
                    continue;
                }
                loc = logical_to_local[raw_id];
            }
            if (loc < 0 || loc >= n_exp_bucket) {
                continue;
            }
            const int32_t dst_idx = write_pos[(size_t) loc]++;
            out.pair_tok[(size_t) dst_idx]       = (int32_t) t;
            out.pair_route[(size_t) dst_idx]     = (int32_t) p;
            out.pair_wt[(size_t) dst_idx]        = weights[p];
            out.pair_vram_slot[(size_t) dst_idx] = vram_slot_of_local ? vram_slot_of_local[loc] : -1;
        }
    }
}

void llama_dual_pf_eval_cpu_tasks(
        const llama_dual_pf_cpu_expert_task * tasks,
        int                                   n_tasks,
        const float                         * latent,
        int64_t                               L,
        int64_t                               Fx,
        int64_t                               T,
        float                                 relu_clamp,
        float                               * out_routed,
        int                                   n_threads) {
    const size_t out_elems = (size_t) L * (size_t) T;
    std::memset(out_routed, 0, out_elems * sizeof(float));
    if (!tasks || n_tasks <= 0 || T <= 0) {
        return;
    }
    const cpu_isa_tier isa = pick_cpu_isa();
    const int use_thr = n_threads > 0 ? n_threads : std::min(n_tasks, discover_physical_cores());
    if (use_thr <= 1) {
        cpu_worker_scratch sc;
        for (int i = 0; i < n_tasks; ++i) {
            eval_one_expert_cpu(isa, tasks[i], latent, L, Fx, relu_clamp, out_routed, sc);
        }
        return;
    }
    dual_pf_worker_pool pool(use_thr);
    std::vector<cpu_worker_scratch> scs((size_t) use_thr);
    std::vector<std::vector<float>> outs((size_t) use_thr, std::vector<float>(out_elems, 0.0f));
    pool.launch_async(n_tasks, [&](int tid, int idx) {
        eval_one_expert_cpu(isa, tasks[idx], latent, L, Fx, relu_clamp, outs[(size_t) tid].data(), scs[(size_t) tid]);
    });
    pool.wait();
    for (int tid = 0; tid < use_thr; ++tid) {
        const float * s = outs[(size_t) tid].data();
        for (size_t i = 0; i < out_elems; ++i) {
            out_routed[i] += s[i];
        }
    }
}

// =================================================================================================
// llama_moe_dual_prefill Implementation
// =================================================================================================

struct llama_moe_dual_prefill::impl {
    struct bucket_desc {
        const ggml_tensor    * w_up   = nullptr;
        const ggml_tensor    * w_down = nullptr;
        int32_t                n_exp  = 0;
        std::vector<int32_t>   logical_to_local; // empty for monolithic single-bucket
        llama_dual_pf_cost_params cost;
    };

    struct layer_desc {
        int                      il        = -1;
        bool                     supported = false;
        int64_t                  L         = 0;
        int64_t                  Fx        = 0;
        int32_t                  n_expert  = 0;
        std::vector<bucket_desc> buckets; // 1 (monolithic) or 2 (B2 hot + cold)
    };

    struct custom_op_cookie {
        impl * self = nullptr;
        int    il   = -1;
    };

    const llama_model     & model;
    ggml_backend_t          backend_gpu = nullptr;
    const llama_moe_cache * moe_cache   = nullptr;

    bool                    init_ok     = false;
    bool                    calibrated  = false;
    bool                    engaged_log = false;
    double                  pcie_gbps   = 18.0; // analytical fallback before first probe
    float                   relu_clamp  = 16.0f;
    int64_t                 max_L       = 0;
    int64_t                 max_Fx      = 0;
    int64_t                 max_R       = 0;
    size_t                  max_exp_pair_bytes = 0;
    int                     force_mode  = 0; // 0=auto, 1=cpu, 2=gpu_ring
    uint32_t                max_ub_tok  = 2048;

    cpu_isa_tier            cpu_isa     = cpu_isa_tier::SCALAR;
    std::unique_ptr<dual_pf_worker_pool> cpu_pool;
    std::vector<cpu_worker_scratch>      thr_scratch;
    std::vector<std::vector<float>>      thr_out;
    std::vector<float>                   gpu_out_host;

    gpu_chunk_workspace     gpu_ws;

    std::vector<layer_desc>       layers;
    std::vector<custom_op_cookie> cookies;

    std::atomic<uint64_t> stat_calls{0};
    std::atomic<uint64_t> stat_tokens{0};
    std::atomic<uint64_t> stat_vram_exps{0};
    std::atomic<uint64_t> stat_ring_exps{0};
    std::atomic<uint64_t> stat_cpu_exps{0};

    impl(const llama_model & m, ggml_backend_t gpu, const llama_moe_cache * mc)
        : model(m), backend_gpu(gpu), moe_cache(mc) {
        if (!gpu) {
            return;
        }
        const auto & hp = model.hparams;
        relu_clamp = hp.relu_clamp > 0.0f ? hp.relu_clamp : 16.0f;
        max_ub_tok = llama_moe_dual_prefill::max_ubatch_cfg();
        cpu_isa    = pick_cpu_isa();

        if (env_int_clamped("LLAMA_NANO_DUAL_PREFILL_FORCE_CPU_ONLY", 0, 0, 1) != 0) {
            force_mode = 1;
        } else if (env_int_clamped("LLAMA_NANO_DUAL_PREFILL_FORCE_GPU_ONLY", 0, 0, 1) != 0) {
            force_mode = 2;
        }

        const int n_layer = (int) hp.n_layer();
        layers.resize((size_t) n_layer);
        cookies.resize((size_t) n_layer);

        int n_supported = 0;
        for (int il = 0; il < n_layer; ++il) {
            cookies[(size_t) il] = { this, il };
            auto & ld = layers[(size_t) il];
            ld.il = il;

            const auto & ml = model.layers[(size_t) il];
            const int32_t n_exp_total = (int32_t) hp.n_expert;
            if (n_exp_total <= 0 || hp.n_expert_used(il) <= 0) {
                continue;
            }
            if (ml.ffn_gate_exps != nullptr || ml.ffn_gate_up_exps != nullptr) {
                continue; // gate-less ReLU^2 MoE only
            }

            if (ml.has_moe_bucket_split()) {
                if (!ml.ffn_up_exps_hot || !ml.ffn_down_exps_hot ||
                        !ml.ffn_up_exps_cold || !ml.ffn_down_exps_cold || !ml.ffn_exps_perm) {
                    continue;
                }
                if (!dual_pf_weight_type_ok(ml.ffn_up_exps_hot->type) ||
                        !dual_pf_weight_type_ok(ml.ffn_down_exps_hot->type) ||
                        !dual_pf_weight_type_ok(ml.ffn_up_exps_cold->type) ||
                        !dual_pf_weight_type_ok(ml.ffn_down_exps_cold->type)) {
                    continue;
                }
                // Both buckets must live in host RAM (or permanent VRAM); skip if no host data
                if (!ml.ffn_up_exps_hot->data || !ml.ffn_down_exps_hot->data ||
                        !ml.ffn_up_exps_cold->data || !ml.ffn_down_exps_cold->data) {
                    continue;
                }
                if (!ggml_backend_buffer_is_host(ml.ffn_up_exps_hot->buffer) &&
                        !ggml_backend_buffer_is_host(ml.ffn_up_exps_cold->buffer)) {
                    continue; // already 100% resident in VRAM, normal path is optimal
                }
                std::vector<uint16_t> perm((size_t) n_exp_total);
                ggml_backend_tensor_get(ml.ffn_exps_perm, perm.data(), 0, (size_t) n_exp_total * sizeof(uint16_t));

                ld.L        = ml.ffn_up_exps_hot->ne[0];
                ld.Fx       = ml.ffn_up_exps_hot->ne[1];
                ld.n_expert = n_exp_total;
                ld.buckets.resize(2);

                ld.buckets[0].w_up   = ml.ffn_up_exps_hot;
                ld.buckets[0].w_down = ml.ffn_down_exps_hot;
                ld.buckets[0].n_exp  = (int32_t) ml.ffn_up_exps_hot->ne[2];
                ld.buckets[0].logical_to_local.assign((size_t) n_exp_total, -1);

                ld.buckets[1].w_up   = ml.ffn_up_exps_cold;
                ld.buckets[1].w_down = ml.ffn_down_exps_cold;
                ld.buckets[1].n_exp  = (int32_t) ml.ffn_up_exps_cold->ne[2];
                ld.buckets[1].logical_to_local.assign((size_t) n_exp_total, -1);

                for (int32_t e = 0; e < n_exp_total; ++e) {
                    const uint16_t pv = perm[(size_t) e];
                    const int32_t loc = (int32_t) llama_moe_bucket_slot(pv);
                    if (!llama_moe_bucket_is_cold(pv)) {
                        ld.buckets[0].logical_to_local[(size_t) e] = loc;
                    } else {
                        ld.buckets[1].logical_to_local[(size_t) e] = loc;
                    }
                }
                ld.supported = true;
            } else if (ml.ffn_up_exps && ml.ffn_down_exps) {
                if (!dual_pf_weight_type_ok(ml.ffn_up_exps->type) ||
                        !dual_pf_weight_type_ok(ml.ffn_down_exps->type) ||
                        !ml.ffn_up_exps->data || !ml.ffn_down_exps->data ||
                        !ggml_backend_buffer_is_host(ml.ffn_up_exps->buffer)) {
                    continue;
                }
                ld.L        = ml.ffn_up_exps->ne[0];
                ld.Fx       = ml.ffn_up_exps->ne[1];
                ld.n_expert = (int32_t) ml.ffn_up_exps->ne[2];
                ld.buckets.resize(1);
                ld.buckets[0].w_up   = ml.ffn_up_exps;
                ld.buckets[0].w_down = ml.ffn_down_exps;
                ld.buckets[0].n_exp  = ld.n_expert;
                ld.supported = true;
            }

            if (ld.supported) {
                ++n_supported;
                max_L  = std::max(max_L, ld.L);
                max_Fx = std::max(max_Fx, ld.Fx);
                max_R  = std::max<int64_t>(max_R, hp.n_expert_used(il));
                for (const auto & bk : ld.buckets) {
                    const size_t pair_b = compact_expert_bytes(bk.w_up) + compact_expert_bytes(bk.w_down);
                    max_exp_pair_bytes = std::max(max_exp_pair_bytes, pair_b);
                }
            }
        }

        if (n_supported == 0) {
            return;
        }

        const int n_thr = discover_physical_cores();
        cpu_pool = std::make_unique<dual_pf_worker_pool>(n_thr);
        // Bind Nano-1's shared runtime AVX-512 VBMI+VNNI / AVX2 kernels via the external CPU kernel hook
        // if no custom hook has been installed by a caller/test.
        if (g_ext_cpu_kernel.fn.load(std::memory_order_acquire) == nullptr) {
            llama_dual_pf_register_cpu_kernel(&nano1_dual_pf_cpu_kernel, nullptr);
        }
        init_ok  = true;
    }

    // Load-time hardware calibration (runs once on first interactive prefill, <15 ms, frozen for session).
    void calibrate_once(int first_il) {
        if (calibrated) {
            return;
        }
        calibrated = true;

        const auto & ld = layers[(size_t) first_il];
        const int ring_cap = gpu_ws.ready ? (gpu_ws.n_banks * gpu_ws.bank_exp) : 24;
        const int bat_exp  = gpu_ws.ready ? gpu_ws.bank_exp : 8;

        // 1. Measure actual pinned H2D PCIe bandwidth using staging bank 0 (2 iterations)
        if (gpu_ws.ready && !gpu_ws.banks.empty() && gpu_ws.bank_bytes > 0) {
            auto & bk0 = gpu_ws.banks[0];
            std::memset(bk0.host_ptr, 0, gpu_ws.bank_bytes);
            // Warmup transfer
            ggml_backend_tensor_set_async(gpu_ws.backend_copy, bk0.dev_raw, bk0.host_ptr, 0, gpu_ws.bank_bytes);
            ggml_backend_synchronize(gpu_ws.backend_copy);

            const auto t0 = steady_clk::now();
            constexpr int kReps = 3;
            for (int r = 0; r < kReps; ++r) {
                ggml_backend_tensor_set_async(gpu_ws.backend_copy, bk0.dev_raw, bk0.host_ptr, 0, gpu_ws.bank_bytes);
            }
            ggml_backend_synchronize(gpu_ws.backend_copy);
            const double us = std::max(1.0, elapsed_us(t0, steady_clk::now()));
            const double bytes_total = (double) gpu_ws.bank_bytes * (double) kReps;
            pcie_gbps = std::clamp((bytes_total / 1e9) / (us / 1e6), 4.0, 64.0);
        }

        // 2. Measure two-point CPU linear cost per distinct bucket type using real layer weights
        std::vector<float> probe_lat((size_t) ld.L * 64u, 0.05f);
        std::vector<float> probe_out((size_t) ld.L * 64u, 0.0f);
        std::vector<int32_t> toks_lo(8), toks_hi(64);
        std::vector<float>   wts_lo(8, 0.1f), wts_hi(64, 0.1f);
        std::iota(toks_lo.begin(), toks_lo.end(), 0);
        std::iota(toks_hi.begin(), toks_hi.end(), 0);

        for (size_t bi = 0; bi < ld.buckets.size(); ++bi) {
            const auto & ref_bk = ld.buckets[bi];
            const size_t exp_bytes = compact_expert_bytes(ref_bk.w_up) + compact_expert_bytes(ref_bk.w_down);
            const double dma_us = ((double) exp_bytes / (pcie_gbps * 1e9)) * 1e6;

            // Analytical GPU Tensor Core baseline scaled by format bitrate, refined if needed
            const double tc_us = std::max(25.0, dma_us * 0.42);

            double cpu_fixed_us = 35.0;
            double cpu_pair_us  = 1.2;

            if (ggml_backend_buffer_is_host(ref_bk.w_up->buffer) && ref_bk.n_exp >= 4) {
                const int n_probe = std::min(ref_bk.n_exp, std::max(4, cpu_pool->num_threads()));
                auto run_probe = [&](const int32_t * toks, const float * wts, int pairs_per_exp) -> double {
                    std::vector<llama_dual_pf_cpu_expert_task> ptasks((size_t) n_probe);
                    const uint8_t * ub = (const uint8_t *) ref_bk.w_up->data;
                    const uint8_t * db = (const uint8_t *) ref_bk.w_down->data;
                    for (int e = 0; e < n_probe; ++e) {
                        ptasks[(size_t) e] = {
                            ub + (size_t) e * ref_bk.w_up->nb[2],
                            db + (size_t) e * ref_bk.w_down->nb[2],
                            ref_bk.w_up->type, ref_bk.w_down->type,
                            ref_bk.w_up->nb[1], ref_bk.w_down->nb[1],
                            toks, wts, pairs_per_exp
                        };
                    }
                    const auto t0 = steady_clk::now();
                    if ((int) thr_scratch.size() < cpu_pool->num_threads()) {
                        thr_scratch.resize((size_t) cpu_pool->num_threads());
                    }
                    if ((int) thr_out.size() < cpu_pool->num_threads()) {
                        thr_out.resize((size_t) cpu_pool->num_threads());
                    }
                    for (int tid = 0; tid < cpu_pool->num_threads(); ++tid) {
                        thr_out[(size_t) tid].assign((size_t) ld.L * 64u, 0.0f);
                    }
                    cpu_pool->launch_async(n_probe, [&](int tid, int idx) {
                        eval_one_expert_cpu(cpu_isa, ptasks[(size_t) idx], probe_lat.data(),
                                            ld.L, ld.Fx, relu_clamp,
                                            thr_out[(size_t) tid].data(), thr_scratch[(size_t) tid]);
                    });
                    cpu_pool->wait();
                    return elapsed_us(t0, steady_clk::now());
                };

                // Warmup + two-point timing (c_lo = 8 pairs/exp vs c_hi = 64 pairs/exp)
                (void) run_probe(toks_lo.data(), wts_lo.data(), 4);
                const double t_lo = run_probe(toks_lo.data(), wts_lo.data(), 8);
                const double t_hi = run_probe(toks_hi.data(), wts_hi.data(), 64);
                llama_dual_pf_calibrate_cpu_linear(
                        n_probe, n_probe * 8, t_lo, n_probe * 64, t_hi,
                        cpu_fixed_us, cpu_pair_us);
            }

            // Apply calibrated cost model to matching buckets across all supported layers
            for (auto & other_ld : layers) {
                if (!other_ld.supported || bi >= other_ld.buckets.size()) {
                    continue;
                }
                auto & c = other_ld.buckets[bi].cost;
                c.pcie_us_per_exp   = dma_us;
                c.gpu_tc_us_per_exp = tc_us;
                c.cpu_fixed_us_exp  = cpu_fixed_us;
                c.cpu_us_per_pair   = cpu_pair_us;
                c.ring_capacity     = ring_cap;
                c.batch_experts     = bat_exp;
                c.min_stage_experts = 2;
            }
        }

        if (!engaged_log) {
            engaged_log = true;
            const auto & c0 = ld.buckets[0].cost;
            LLAMA_LOG_WARN("%s: [NANO-DUAL-PF] calibrated & engaged: pcie=%.1f GB/s, cpu_threads=%d (isa=%s, ext_cpu=%s), "
                           "ring=%dx%d, b0(dma=%.0fus tc=%.0fus cpu_exp=%.0fus cpu_pair=%.2fus), "
                           "regime=[%lld..%lld), max_ub=%u\n",
                    __func__, pcie_gbps, cpu_pool->num_threads(), isa_tier_cstr(cpu_isa),
                    g_ext_cpu_kernel.fn.load(std::memory_order_acquire) == &nano1_dual_pf_cpu_kernel
                        ? llama_moe_cs_isa_label(nano1_dual_pf_pick_isa())
                        : (g_ext_cpu_kernel.fn.load(std::memory_order_acquire) ? "custom" : "builtin"),
                    gpu_ws.n_banks, gpu_ws.bank_exp,
                    c0.pcie_us_per_exp, c0.gpu_tc_us_per_exp, c0.cpu_fixed_us_exp, c0.cpu_us_per_pair,
                    (long long) llama_moe_dual_prefill::min_tokens(),
                    (long long) llama_moe_dual_prefill::max_tokens(),
                    max_ub_tok);
        }
    }

    void execute_layer_cb(ggml_tensor * dst, int il) {
        const ggml_tensor * t_lat = dst->src[0]; // F32 [L, T]
        const ggml_tensor * t_ids = dst->src[1]; // I32 [R, T]
        const ggml_tensor * t_wts = dst->src[2]; // F32 [1, R, T]

        const auto & ld = layers[(size_t) il];
        const int64_t L = t_lat->ne[0];
        const int64_t T = t_lat->ne[1];
        const int64_t R = t_ids->ne[0];

        GGML_ASSERT(ld.supported && L == ld.L && t_ids->ne[1] == T);

        // Lazily initialize compact GPU staging ring + workspace sized for this chunk
        if (!gpu_ws.ready || gpu_ws.max_T < T) {
            const int64_t alloc_T = std::min<int64_t>(std::max<int64_t>(T, 512), max_ub_tok);
            gpu_ws.init(backend_gpu, max_L, max_Fx, max_R, alloc_T, max_exp_pair_bytes,
                        llama_moe_dual_prefill::ring_banks_cfg(),
                        llama_moe_dual_prefill::bank_experts_cfg());
        }

        calibrate_once(il);

        const float   * lat_host = (const float *)   t_lat->data;
        const int32_t * ids_host = (const int32_t *) t_ids->data;
        const float   * wts_host = (const float *)   t_wts->data;

        // Snapshot VRAM-resident experts for each bucket of this layer (zero eviction, zero LRU mutation!)
        std::vector<bucket_exec_input> exec_buckets(ld.buckets.size());
        std::vector<llama_moe_cache_vram_view> vram_views(ld.buckets.size());

        // First compute total VRAM-resident expert count across buckets to estimate GPU head-start overlap window
        size_t total_vram_hits = 0;
        for (size_t bi = 0; bi < ld.buckets.size(); ++bi) {
            const auto & bd = ld.buckets[bi];
            auto & eb       = exec_buckets[bi];
            eb.w_up_host    = bd.w_up;
            eb.w_down_host  = bd.w_down;

            const bool perm_vram = !ggml_backend_buffer_is_host(bd.w_up->buffer) &&
                                   !ggml_backend_buffer_is_host(bd.w_down->buffer);
            if (perm_vram) {
                eb.bank_up_vram   = bd.w_up;
                eb.bank_down_vram = bd.w_down;
                vram_views[bi].slot_of_expert.resize((size_t) bd.n_exp);
                std::iota(vram_views[bi].slot_of_expert.begin(), vram_views[bi].slot_of_expert.end(), 0);
                total_vram_hits += (size_t) bd.n_exp;
            } else if (moe_cache != nullptr && moe_cache->snapshot_vram_experts(bd.w_up, bd.w_down, vram_views[bi])) {
                eb.bank_up_vram   = vram_views[bi].bank_up;
                eb.bank_down_vram = vram_views[bi].bank_down;
                for (int32_t s : vram_views[bi].slot_of_expert) {
                    if (s >= 0) { ++total_vram_hits; }
                }
            }
        }

        // Partition each bucket via load-time calibrated minimax solver
        const double headstart_us = (double) total_vram_hits * 22.0; // VRAM in-place Tensor Core window
        for (size_t bi = 0; bi < ld.buckets.size(); ++bi) {
            const auto & bd = ld.buckets[bi];
            auto & eb       = exec_buckets[bi];
            llama_dual_pf_cost_params cost = bd.cost;
            cost.vram_headstart_us = headstart_us;

            const int32_t * log_to_loc = bd.logical_to_local.empty() ? nullptr : bd.logical_to_local.data();
            const int32_t * vslots     = vram_views[bi].slot_of_expert.empty() ? nullptr : vram_views[bi].slot_of_expert.data();
            // If GPU workspace couldn't initialize (extreme VRAM pressure), route RAM experts cleanly to CPU
            const int eff_force = gpu_ws.ready ? force_mode : 1;

            llama_dual_pf_plan_bucket(
                    ids_host, wts_host, R, T, bd.n_exp,
                    log_to_loc, ld.n_expert, vslots,
                    cost, eff_force, eb.plan);
        }

        uint64_t v_cnt = 0, r_cnt = 0, c_cnt = 0;
        const bool ok = execute_buckets_dual_engine(
                gpu_ws.ready ? &gpu_ws : nullptr,
                *cpu_pool, cpu_isa, thr_scratch, thr_out, gpu_out_host,
                exec_buckets, lat_host, wts_host, L, ld.Fx, R, T, relu_clamp,
                (float *) dst->data, &v_cnt, &r_cnt, &c_cnt);

        if (!ok) {
            // Safe fallback: if GPU sub-graph allocation failed unexpectedly, complete cleanly on CPU
            LLAMA_LOG_WARN("%s: [NANO-DUAL-PF] layer %d GPU chunk failed; falling back to CPU evaluation\n", __func__, il);
            execute_buckets_dual_engine(
                    nullptr, *cpu_pool, cpu_isa, thr_scratch, thr_out, gpu_out_host,
                    exec_buckets, lat_host, wts_host, L, ld.Fx, R, T, relu_clamp,
                    (float *) dst->data, nullptr, nullptr, nullptr);
        }

        stat_calls.fetch_add(1, std::memory_order_relaxed);
        stat_tokens.fetch_add((uint64_t) T, std::memory_order_relaxed);
        stat_vram_exps.fetch_add(v_cnt, std::memory_order_relaxed);
        stat_ring_exps.fetch_add(r_cnt, std::memory_order_relaxed);
        stat_cpu_exps.fetch_add(c_cnt, std::memory_order_relaxed);
    }

    static void custom_op_thunk(ggml_tensor * dst, int ith, int nth, void * userdata) {
        (void) nth;
        if (ith != 0) {
            return;
        }
        auto * ck = static_cast<custom_op_cookie *>(userdata);
        ck->self->execute_layer_cb(dst, ck->il);
    }
};

bool llama_moe_dual_prefill::eligible(const llama_model & model, const llama_cparams & cparams) {
    if (!enabled()) {
        return false;
    }
    if (!eligible_for_tier(llama_moe_ram_tier_global() != nullptr, llama_moe_nvme_enabled())) {
        return false;
    }
    if (!llama_arch_is_nano(model.graph_family(), model.hparams.indexer_n_head)) {
        return false;
    }
    if (!llama_b1::nano_model_single_gpu(model) || llama_model_host_expert_bytes(&model) == 0) {
        return false;
    }
    if (!cparams.op_offload || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            !cparams.causal_attn || cparams.embeddings || cparams.training) {
        return false;
    }
    return true;
}

llama_moe_dual_prefill::llama_moe_dual_prefill(
        const llama_model & model, ggml_backend_t backend_gpu, const llama_moe_cache * moe_cache)
    : pimpl(std::make_unique<impl>(model, backend_gpu, moe_cache)) {}

llama_moe_dual_prefill::~llama_moe_dual_prefill() = default;

bool llama_moe_dual_prefill::ok() const {
    return pimpl && pimpl->init_ok;
}

void llama_moe_dual_prefill::set_moe_cache(const llama_moe_cache * moe_cache) {
    if (pimpl) {
        pimpl->moe_cache = moe_cache;
    }
}

bool llama_moe_dual_prefill::should_handle_call(int64_t n_tokens_all) const {
    if (!ok() || !enabled()) {
        return false;
    }
    const int64_t lo = min_tokens();
    const int64_t hi = b1_crossover_tokens(llama_b1::nano_min_tokens());
    return n_tokens_all >= lo && n_tokens_all < hi;
}

bool llama_moe_dual_prefill::active_for_ubatch(int64_t ubatch_tokens, bool is_b1_slice, bool call_active) const {
    if (!ok() || !enabled() || is_b1_slice) {
        return false;
    }
    if (ubatch_tokens >= min_tokens() && ubatch_tokens < b1_crossover_tokens(llama_b1::nano_min_tokens())) {
        return true;
    }
    // Cover non-trivial tail ubatches (17..127 tokens) of an active dual-prefill call so ggml_backend_sched
    // never triggers a 1.63 GiB full-layer host-expert GPU offload copy while moe_cache stays warm.
    return call_active && ubatch_tokens > 16;
}

uint32_t llama_moe_dual_prefill::max_ubatch_tokens() const {
    return pimpl ? pimpl->max_ub_tok : max_ubatch_cfg();
}

bool llama_moe_dual_prefill::layer_supported(int il, int64_t n_tokens, int64_t n_expert_used) const {
    if (!ok() || il < 0 || (size_t) il >= pimpl->layers.size() || n_tokens <= 16 || n_expert_used <= 0) {
        return false;
    }
    return pimpl->layers[(size_t) il].supported;
}

ggml_tensor * llama_moe_dual_prefill::build_layer_node(
        ggml_context       * ctx0,
        ggml_cgraph        * gf,
        ggml_backend_sched_t sched,
        ggml_backend_t       backend_cpu,
        ggml_tensor        * latent,
        ggml_tensor        * selected_experts,
        ggml_tensor        * weights,
        int                  il) {
    if (!ok() || !backend_cpu || il < 0 || (size_t) il >= pimpl->layers.size() || !pimpl->layers[(size_t) il].supported) {
        return nullptr;
    }
    ggml_tensor * lat_c = ggml_is_contiguous(latent) ? latent : ggml_cont(ctx0, latent);
    ggml_tensor * ids_c = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
    ggml_tensor * wts_c = ggml_is_contiguous(weights) ? weights : ggml_cont(ctx0, weights);

    ggml_tensor * args[3] = { lat_c, ids_c, wts_c };
    ggml_tensor * out = ggml_custom_4d(
            ctx0, GGML_TYPE_F32,
            lat_c->ne[0], lat_c->ne[1], 1, 1,
            args, 3,
            impl::custom_op_thunk,
            /*n_tasks=*/1,
            &pimpl->cookies[(size_t) il]);
    ggml_backend_sched_set_tensor_backend(sched, out, backend_cpu);
    ggml_build_forward_expand(gf, out);
    return out;
}

void llama_moe_dual_prefill::release_vram() {
    if (pimpl) {
        pimpl->gpu_ws.release();
    }
}

llama_moe_dual_prefill::telemetry llama_moe_dual_prefill::get_telemetry() const {
    telemetry t;
    if (pimpl) {
        t.calls            = pimpl->stat_calls.load(std::memory_order_relaxed);
        t.tokens           = pimpl->stat_tokens.load(std::memory_order_relaxed);
        t.vram_experts     = pimpl->stat_vram_exps.load(std::memory_order_relaxed);
        t.gpu_ring_experts = pimpl->stat_ring_exps.load(std::memory_order_relaxed);
        t.cpu_experts      = pimpl->stat_cpu_exps.load(std::memory_order_relaxed);
        t.pcie_gbps        = pimpl->pcie_gbps;
    }
    return t;
}

bool llama_moe_dual_prefill::execute_synthetic_split_for_test(
        ggml_backend_t        backend_gpu,
        const ggml_tensor   * w_up_host,
        const ggml_tensor   * w_down_host,
        const ggml_tensor   * bank_up_vram,
        const ggml_tensor   * bank_down_vram,
        const int32_t       * vram_slot_of_exp,
        const float         * latent_host,
        const int32_t       * ids_host,
        const float         * weights_host,
        int64_t               R,
        int64_t               T,
        float                 relu_clamp,
        const llama_dual_pf_cost_params & cost,
        int                   force_mode,
        float               * out_routed,
        llama_dual_pf_split_result * out_split) {
    if (!w_up_host || !w_down_host || !latent_host || !ids_host || !weights_host || !out_routed || R <= 0 || T <= 0) {
        return false;
    }
    const int64_t L  = w_up_host->ne[0];
    const int64_t Fx = w_up_host->ne[1];
    const int32_t E  = (int32_t) w_up_host->ne[2];

    std::vector<bucket_exec_input> buckets(1);
    buckets[0].w_up_host      = w_up_host;
    buckets[0].w_down_host    = w_down_host;
    buckets[0].bank_up_vram   = bank_up_vram;
    buckets[0].bank_down_vram = bank_down_vram;

    llama_dual_pf_plan_bucket(
            ids_host, weights_host, R, T, E,
            nullptr, E, vram_slot_of_exp,
            cost, force_mode, buckets[0].plan);
    if (out_split) {
        *out_split = buckets[0].plan.split;
    }

    gpu_chunk_workspace ws;
    gpu_chunk_workspace * ws_ptr = nullptr;
    if (backend_gpu != nullptr) {
        const size_t pair_b = compact_expert_bytes(w_up_host) + compact_expert_bytes(w_down_host);
        if (!ws.init(backend_gpu, L, Fx, R, std::max<int64_t>(T, 128), pair_b, 3, std::min<int>(8, std::max(2, E)))) {
            return false;
        }
        ws_ptr = &ws;
    }

    const int n_thr = std::min(4, discover_physical_cores());
    dual_pf_worker_pool pool(n_thr);
    std::vector<cpu_worker_scratch> scs((size_t) n_thr);
    std::vector<std::vector<float>> outs((size_t) n_thr);
    std::vector<float> gpu_out_h;

    return execute_buckets_dual_engine(
            ws_ptr, pool, pick_cpu_isa(), scs, outs, gpu_out_h,
            buckets, latent_host, weights_host, L, Fx, R, T, relu_clamp, out_routed);
}
