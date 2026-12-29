// The tile kernels of mmq.cuh for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S with the codebook in shared memory.
//
// The common kernels look the values up in the memory of their module, in IQ3_S 32 times per lane and 256 columns of the
// weights. How long that takes depends on where the driver puts the module, and so on which kernels were loaded before it:
// tiles of 16 columns in IQ3_S (2048 x 512, 256 experts, 512 tokens, RTX 3090 Ti) took 412 to 420 us in 271 of 280 starts,
// 600 us in the three where the 2 KiB of the codebook lay across a border of 64 KiB, and 630 us in six others. The driver
// does not keep an alignment above 2 KiB. From shared memory they took 340 to 342 us in 250 of 250 starts. The results have
// the same bits.
//
// Every block has to copy the codebook first. The two larger ones (IQ2_XS, IQ2_S) do not get that back in all tile widths,
// see mmq_tab_pays.
#include "mmq.cuh"
#include "mmq-tab.cuh"

#include "ggml-defaults.h"

#include <atomic>
#include <cstdlib>

// template-instances/mmq-tab-instance-*.cu
template <ggml_type type, ggml_prec prec_src1>
void mul_mat_q_case_tab(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream);

// GGML_CUDA_MMQ_TAB: 0 = off, 1 = the tile widths that gain (default), 2 = all
static int mmq_tab_level() {
    static const int level = [] {
        const char * e = getenv("GGML_CUDA_MMQ_TAB");
        return e && *e ? atoi(e) : !ggml_defaults_legacy();
    }();
    return level;
}

// Against the fastest starts of the common kernels, RTX 3090 Ti: IQ2_XS +16 % at 16 columns, +1.5 % at 128; IQ2_S +14 % at
// 16, 0 to +6 % from 48 on (-1 % at 96). The other widths of these two gain up to 15 %, the other types gain in all, up to 48 %.
static bool mmq_tab_pays(const ggml_type type, const int cols) {
    switch (type) {
        case GGML_TYPE_IQ2_XS: return cols != 16 && cols != 128;
        case GGML_TYPE_IQ2_S:  return cols != 16 && cols <= 40;
        default:               return true;
    }
}

bool ggml_cuda_mmq_tab(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream) {
    const int level = mmq_tab_level();
    if (level <= 0 || (level == 1 && !mmq_tab_pays(args.type_x, args.J_best))) {
        return false;
    }
    switch (args.type_x) {
        case GGML_TYPE_IQ2_XXS: mul_mat_q_case_tab<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream); break;
        case GGML_TYPE_IQ2_XS:  mul_mat_q_case_tab<GGML_TYPE_IQ2_XS,  GGML_PREC_Q8>(ctx, args, stream); break;
        case GGML_TYPE_IQ2_S:   mul_mat_q_case_tab<GGML_TYPE_IQ2_S,   GGML_PREC_Q8>(ctx, args, stream); break;
        case GGML_TYPE_IQ3_XXS: mul_mat_q_case_tab<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream); break;
        case GGML_TYPE_IQ3_S:   mul_mat_q_case_tab<GGML_TYPE_IQ3_S,   GGML_PREC_Q8>(ctx, args, stream); break;
        default:                return false;
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[MMQ_TAB] prompt products with their codebook in shared memory (first: %s); GGML_CUDA_MMQ_TAB=0 turns it off\n",
                ggml_type_name(args.type_x));
    }
    return true;
}
