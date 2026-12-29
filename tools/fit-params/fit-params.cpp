#include "llama.h"

#include "arch-defaults.h"
#include "arg.h"
#include "common.h"
#include "fit.h"
#include "log.h"

#include <cinttypes>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

// satisfies -Wmissing-declarations
int llama_fit_params(int argc, char ** argv);

int llama_fit_params(int argc, char ** argv) {
    common_params params;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_FIT_PARAMS)) {
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    // fork DEFSYNC: the arch defaults table's env values before the fit (they change the graph: LLAMA_INKFA_RELF, ...),
    // so the fit here matches the fit inside common_init
    common_arch_defaults_apply(params);
    common_sjkvarn_tail_default_apply(params); // SJTAIL: Gemma 4 q8_0 tail, as common_init_result

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (params.n_cpu_moe_auto) {
        mparams.n_gpu_layers = -1; // --n-cpu-moe auto: the fit picks the layers, no MoE-cache placement (as common_init_result)
    }

    if (!params.fit_params_print) {
        common_fit_moe_placement moe_placement;
        const auto moe_mode = params.n_cpu_moe_auto ? COMMON_FIT_MOE_AUTO :
            params.n_cpu_moe_set ? COMMON_FIT_MOE_EXPLICIT : COMMON_FIT_MOE_DEFAULT;
        struct may_leave_scope {
            may_leave_scope() { common_fit_set_draft_may_leave(true); }
            ~may_leave_scope() { common_fit_set_draft_may_leave(false); }
        } scope; // as the last pass of a server start: the draft layer goes last, but it may go to preserve ctx
        const common_params_fit_status status = common_fit_params(params.model.get_paths(), &mparams, &cparams,
                params.tensor_split, params.tensor_buft_overrides.data(), &params.moe_cache,
                params.fit_params_target.data(), params.fit_params_min_ctx,
                nullptr,
                params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR,
                nullptr, 0, false, nullptr, nullptr, true, moe_mode, &moe_placement, params.kv_gpu_tokens_explicit, params.op_offload_explicit);
        if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            LOG_ERR("%s: failed to fit CLI arguments to free memory, exiting...\n", __func__);
            exit(1);
        }

        moe_placement.log();
        LOG_INF("%s: printing fitted CLI arguments to stdout...\n", __func__);
        common_log_flush(common_log_main());
        printf("-c %" PRIu32 " -ngl %" PRIi32, cparams.n_ctx, mparams.n_gpu_layers);
        if (moe_placement.n_cpu_moe > 0 || (params.n_cpu_moe_auto && cparams.moe_cache_size == SIZE_MAX)) {
            printf(" --moe-arena off --moe-cache off --moe-cache-mib 0");
        }
        if (cparams.kv_gpu_tokens != params.kv_gpu_tokens) {
            printf(" --kv-gpu-tokens %" PRIu32, cparams.kv_gpu_tokens);
        }
        if (!params.op_offload_explicit && !cparams.op_offload && !params.no_op_offload) {
            printf(" --no-op-offload");
        }

        if (params.moe_cache.fit_selected) {
            if (params.moe_cache.budget_mib > 0) {
                printf(" --moe-cache %zu", params.moe_cache.budget_mib);
            } else {
                printf(" --moe-cache %s", params.moe_cache.mode == COMMON_MOE_CACHE_MODE_AUTO ? "auto" : "on");
            }
            if (!mparams.use_extra_bufts) {
                printf(" --no-repack");
            }
        }

        size_t nd = llama_max_devices();
        while (nd > 1 && mparams.tensor_split[nd - 1] == 0.0f) {
            nd--;
        }
        if (nd > 1) {
            for (size_t id = 0; id < nd; id++) {
                if (id == 0) {
                    printf(" -ts ");
                }
                printf("%s%" PRIu32, id > 0 ? "," : "", uint32_t(mparams.tensor_split[id]));
            }
        }

        const size_t ntbo = llama_max_tensor_buft_overrides();
        bool any_tbo = false;
        for (size_t itbo = 0; itbo < ntbo && mparams.tensor_buft_overrides[itbo].pattern != nullptr; itbo++) {
            if (itbo == 0) {
                printf(" -ot \"");
            }
            printf("%s%s=%s", itbo > 0 ? "," : "", mparams.tensor_buft_overrides[itbo].pattern, ggml_backend_buft_name(mparams.tensor_buft_overrides[itbo].buft));
            any_tbo = true;
        }
        printf("%s\n", any_tbo ? "\"" : "");
    } else {
        LOG_INF("%s: printing estimated memory in MiB to stdout (device, model, context, compute) ...\n", __func__);
        common_log_flush(common_log_main());

        common_fit_print(params.model.get_paths(), &mparams, &cparams);
    }

    return 0;
}
