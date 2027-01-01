#include "llama-ink-stream.h"
#include "llama-ext.h"
#include "llama-ink-admit.h"
#include "llama-ink-host.h"
#include "llama-moe-cache.h"

#include "ggml-aif25v3.h"
#include "ggml-aif35v3.h"
#include "ggml-ait5v.h"
#include "ggml-defaults.h"
#include "ggml-aitvl.h"
#include "ggml-cpp.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-nvme.h"
#include "llama-moe-ram-tier.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>

static bool ink_stream_host_weight(const ggml_tensor * t) {
    if (t->buffer == nullptr || t->data == nullptr || t->view_src != nullptr || t->extra != nullptr ||
            ggml_backend_buffer_get_usage(t->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
            !ggml_backend_buffer_is_host(t->buffer) ||
            !(ggml_is_contiguous(t) ||
              (ggml_is_contiguous_to_2(t) && t->ne[2] > 0 && t->ne[3] == 1 &&
               (size_t) t->nb[2] >= (size_t) t->nb[1] * (size_t) t->ne[1]))) {
        return false;
    }
    // repacked CPU layouts differ from the device layout
    const char * bname = ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer));
    return !strstr(bname, "REPACK") && !strstr(bname, "AMX") && !strstr(bname, "KLEIDI");
}

static bool ink_stream_supports_interleaved_nb2(const ggml_tensor * t) {
    return ggml_ai4_rate(t->type) != 0 ||
            t->type == GGML_TYPE_AI65NL || t->type == GGML_TYPE_S4G64 || ggml_is_aif25_v3(t->type) || ggml_is_aif35_v3(t->type) || ggml_is_aitv(t->type) || ggml_is_aitvl(t->type);
}

static size_t ink_stream_packed_bytes(const ggml_tensor * t) {
    return (size_t) t->nb[1] * (size_t) t->ne[1] * (size_t) t->ne[2];
}

static int ink_stream_env(const char * name, int def) {
    const char * v = getenv(name);
    return v && *v ? atoi(v) : def;
}

static bool ink_stream_named_family(const llama_model & model) {
    return model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP || model.graph_family() == LLM_ARCH_QWEN4EXP;
}

bool llama_ink_stream::wanted(const llama_model & model) {
    if (ink_stream_env("LLAMA_INK_STREAM", 1) == 0 || model.has_moe_bucket_splits) {
        return false;
    }
    return ink_stream_named_family(model) || by_structure(model);
}

// fork (MOESTREAM, LLAMA_MOE_STREAM_ANY=1): any other MoE model whose experts sit in host memory. The weights must
// exist (before that the answer is no); the constructor still checks every tensor and a refusal there keeps today's start.
bool llama_ink_stream::by_structure(const llama_model & model) {
    if (!llama_ink_admit_enabled(getenv("LLAMA_MOE_STREAM_ANY"), ggml_defaults_legacy()) ||
            ink_stream_env("LLAMA_INK_STREAM", 1) == 0 || ink_stream_named_family(model) || model.hparams.n_expert == 0) {
        return false;
    }
    // the same questions the constructor asks, so that a refusal there is left to allocation failures
    if (model.devices.size() != 1 || ggml_backend_dev_type(model.devices[0].dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return false;
    }
    const ggml_backend_dev_t dev = model.devices[0].dev;
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.events || !props.caps.async) {
        return false;
    }
    const int n_trunk = std::min((int) model.layers.size(), (int) model.hparams.n_layer());
    std::vector<llama_ink_admit_layer> layers;
    for (int il = 0; il < n_trunk; ++il) {
        const auto & l = model.layers[il];
        layers.push_back({ l.ffn_gate_up_exps, l.ffn_gate_exps, l.ffn_up_exps, l.ffn_down_exps });
    }
    const bool no_alloc = model.no_alloc(); // the fit's dry run has no weight data to look at
    const auto is_host = [no_alloc](const ggml_tensor * t) {
        if (ggml_type_is_fitq(t->type)) {
            return false;
        }
        return no_alloc ? t->buffer != nullptr && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                ggml_backend_buffer_is_host(t->buffer) : ink_stream_host_weight(t);
    };
    // one MUL_MAT_ID per tensor, shaped as the graph asks for it (the expert cache asks the same per layer)
    const auto supported = [&](size_t il, size_t role, const ggml_tensor * t) {
        const ggml_init_params params = { 4*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }
        const int64_t n_used = std::max<int64_t>(1, model.hparams.n_expert_used((uint32_t) il));
        ggml_tensor * w   = ggml_new_tensor_3d(ctx.get(), t->type, t->ne[0], t->ne[1], n_used);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, t->ne[0], role == 3 ? n_used : 1, 1); // 3: down
        ggml_tensor * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_used, 1);
        return ggml_backend_dev_supports_op(dev, ggml_mul_mat_id(ctx.get(), w, b, ids));
    };
    return llama_ink_admit_refusal(layers, is_host, supported, 1, model.has_moe_bucket_splits) == nullptr;
}

bool llama_model_moe_stream_by_structure(const llama_model * model) {
    return llama_ink_stream::by_structure(*model);
}

llama_ink_stream::llama_ink_stream(const llama_model & model, ggml_backend_t backend_gpu) : backend_gpu(backend_gpu) {
    dev = ggml_backend_get_device(backend_gpu);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU ||
            model.devices.size() != 1 || model.devices[0].dev != dev) {
        return; // one GPU: every visit computes on it
    }
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.events || !props.caps.async) {
        LLAMA_LOG_WARN("%s: [INKSTREAM] the device has no events or async copies, the streamer is off\n", __func__);
        return;
    }
    buft_dev = ggml_backend_dev_buffer_type(dev);
    const size_t align = std::max<size_t>(256, ggml_backend_buft_get_alignment(buft_dev));

    const int n_layer = (int) model.layers.size();
    const int n_trunk = std::min(n_layer, (int) model.hparams.n_layer());
    visits.resize(n_layer);
    view_of.resize(n_layer);
    size_t n_views = 0;
    for (int il = 0; il < n_trunk; ++il) {
        if (model.layers[il].has_moe_bucket_split()) {
            continue; // [B2] static 2-bucket layers emit negative skipped IDs; excluded from INKSTREAM
        }
        auto experts = llama_ink_host_layer_experts(model.layers[il]);
        if (experts.empty() || !std::all_of(experts.begin(), experts.end(), ink_stream_host_weight)) {
            continue; // resident (or no) experts: the normal path
        }
        bool ok = true;
        for (const ggml_tensor * t : experts) {
            const char * tname = ggml_type_name(t->type);
            // these types are converted on upload, so their device bytes differ from the host bytes
            ok = ok && strncmp(tname, "tq", 2) != 0 && strncmp(tname, "turbo", 5) != 0;
        }
        if (!ok) {
            continue;
        }
        visit & v = visits[il];
        const size_t stride0 = (size_t) experts[0]->nb[2];
        const int64_t ne2_0  = experts[0]->ne[2];
        const bool any_strided = std::any_of(experts.begin(), experts.end(), [](const ggml_tensor * t) {
            return (size_t) t->nb[2] > (size_t) t->nb[1] * (size_t) t->ne[1];
        });
        bool can_interleave = any_strided && ne2_0 > 0 && stride0 >= 16 && (stride0 % 16) == 0 &&
                (size_t) ne2_0 <= SIZE_MAX / stride0 &&
                std::all_of(experts.begin(), experts.end(), [&](const ggml_tensor * t) {
            return t->buffer == experts[0]->buffer &&
                    (size_t) t->nb[2] == stride0 && t->ne[2] == ne2_0 && t->ne[3] == 1 &&
                    (size_t) t->nb[3] == stride0 * (size_t) ne2_0 &&
                    ink_stream_supports_interleaved_nb2(t);
        });
        const char * min_base = (const char *) experts[0]->data;
        if (can_interleave) {
            for (const ggml_tensor * t : experts) {
                if ((uintptr_t) t->data < (uintptr_t) min_base) {
                    min_base = (const char *) t->data;
                }
            }
            if (((uintptr_t) min_base % 16) != 0) {
                can_interleave = false;
            }
            std::vector<std::pair<size_t, size_t>> ranges;
            ranges.reserve(experts.size());
            size_t max_end   = 0;
            size_t max_extra = 0;
            for (size_t idx = 0; can_interleave && idx < experts.size(); ++idx) {
                const ggml_tensor * t = experts[idx];
                const size_t off   = (size_t) ((const char *) t->data - min_base);
                const size_t slice = (size_t) t->nb[1] * (size_t) t->ne[1];
                if ((uintptr_t) t->data < (uintptr_t) min_base || off >= stride0 || slice > stride0 - off || (off % 16) != 0) {
                    can_interleave = false;
                    break;
                }
                ranges.emplace_back(off, off + slice);
                max_end = std::max(max_end, off + slice);
                ggml_tensor tmp = *t;
                tmp.nb[2] = (size_t) t->nb[1] * (size_t) t->ne[1];
                tmp.nb[3] = tmp.nb[2] * (size_t) t->ne[2];
                const size_t packed = ink_stream_packed_bytes(t);
                const size_t alloc_compact = ggml_backend_buft_get_alloc_size(buft_dev, &tmp);
                if (alloc_compact > packed) {
                    max_extra = std::max(max_extra, alloc_compact - packed);
                }
            }
            if (can_interleave) {
                const size_t base_span = (size_t) (ne2_0 - 1) * stride0;
                if (max_end > SIZE_MAX - base_span) {
                    can_interleave = false;
                }
            }
            if (can_interleave) {
                std::sort(ranges.begin(), ranges.end());
                for (size_t i = 1; i < ranges.size(); ++i) {
                    if (ranges[i].first < ranges[i - 1].second) {
                        can_interleave = false;
                        break;
                    }
                }
            }
            if (can_interleave) {
                v.interleaved      = true;
                v.interleaved_base = min_base;
                v.interleaved_span = (size_t) (ne2_0 - 1) * stride0 + max_end;
                v.interleaved_tail = std::max<size_t>(512, max_extra);
                for (const ggml_tensor * t : experts) {
                    v.host.push_back(t);
                    v.offs.push_back((size_t) ((const char *) t->data - min_base));
                    v.tails.push_back(0);
                }
                slot_size = std::max(slot_size, GGML_PAD(v.interleaved_span + v.interleaved_tail, align));
            }
        }
        if (!v.interleaved) {
            llama_ink_host_layer_layout layout;
            llama_ink_host_layout_layer(experts, buft_dev, align, layout);
            if (layout.span == 0 || layout.offs.size() != experts.size() || layout.tails.size() != experts.size()) {
                continue;
            }
            for (const ggml_tensor * t : experts) {
                v.host.push_back(t);
            }
            v.offs  = std::move(layout.offs);
            v.tails = std::move(layout.tails);
            slot_size = std::max(slot_size, GGML_PAD(layout.span, align));
        }
        order.push_back(il);
        n_views += experts.size();
    }
    // graph order of the visits. A looped model (Inkling 2 loop) repeats its core layers [start, end) after the physical
    // layers [0, n_phys): the graph runs [0, end), then the repeats (il >= n_phys), then the coda [end, n_phys). Repeats
    // share the expert tensors of their physical layer, which is how they are found here.
    {
        int n_phys = n_layer, start = n_layer, end = -1;
        for (int il = 0; il < n_layer && n_phys == n_layer; ++il) {
            for (int j = 0; j < il; ++j) {
                if (model.layers[il].ffn_down_exps && model.layers[il].ffn_down_exps == model.layers[j].ffn_down_exps) {
                    n_phys = il;
                    break;
                }
            }
        }
        for (int il = n_phys; il < n_layer; ++il) {
            for (int j = 0; j < n_phys; ++j) {
                if (model.layers[il].ffn_down_exps && model.layers[il].ffn_down_exps == model.layers[j].ffn_down_exps) {
                    start = std::min(start, j);
                    end   = std::max(end, j + 1);
                }
            }
        }
        if (n_phys < n_layer && end > start) {
            auto rank = [&](int il) {
                return il < end ? il : il >= n_phys ? end + (il - n_phys) : end + (n_layer - n_phys) + (il - end);
            };
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return rank(a) < rank(b); });
        }
        for (size_t i = 0; i < order.size(); ++i) {
            visits[order[i]].pos = (int) i;
        }
    }
    if (order.size() < 2) {
        if (!order.empty()) {
            LLAMA_LOG_WARN("%s: [INKSTREAM] only one visit has host experts, the streamer is off\n", __func__);
        }
        return;
    }
    // a slot is fixed per visit, alternating in graph order; an odd count wraps two same-slot visits, handled in copy()
    for (int il : order) {
        visits[il].slot = visits[il].pos % 2;
    }
    // CORERES: the visits that share their host experts (a looped model's core layers), one group per physical layer in
    // graph order of its first visit
    {
        std::unordered_map<const ggml_tensor *, int> n_vis, grp_of;
        for (int il : order) {
            n_vis[visits[il].host[0]]++;
        }
        for (int il : order) {
            const ggml_tensor * k = visits[il].host[0];
            if (n_vis[k] < 2) {
                continue;
            }
            auto it = grp_of.find(k);
            if (it == grp_of.end()) {
                it = grp_of.emplace(k, n_core++).first;
            }
            visits[il].grp = it->second;
        }
        res_want = std::clamp(ink_stream_env("LLAMA_INK_CORERES", 0), 0, n_core);
        res_region.assign(n_core, -1);
    }

    {
        ggml_init_params params = { (n_views + 2 + n_core)*ggml_tensor_overhead(), nullptr, true };
        ctx_meta = ggml_init(params);
        ggml_init_params mparams = { order.size()*ggml_tensor_overhead(), nullptr, true };
        ctx_map = ggml_init(mparams);
    }
    if (!ctx_meta || !ctx_map) {
        return;
    }
    const int64_t n_expert = visits[order[0]].host[0]->ne[2];
    for (int il : order) {
        visit & v = visits[il];
        for (const ggml_tensor * t : v.host) {
            if (t->ne[2] != n_expert) {
                return;
            }
            ggml_tensor * view = ggml_new_tensor(ctx_meta, t->type, GGML_MAX_DIMS, t->ne);
            if (v.interleaved) {
                view->nb[2] = t->nb[2];
                view->nb[3] = t->nb[3];
            }
            GGML_ASSERT(view->nb[1] == t->nb[1] && (v.interleaved ? view->nb[2] == t->nb[2] : (size_t) view->nb[2] == (size_t) t->nb[1] * (size_t) t->ne[1]));
            ggml_format_name(view, "ink_stream.%d.%s", il, t->name);
            v.views.push_back(view);
            view_of[il][t] = view;
        }
        v.map = ggml_new_tensor_2d(ctx_map, GGML_TYPE_I32, 1, n_expert);
        ggml_format_name(v.map, "ink_stream.map-%d", il);
        map_visit[v.map] = il;
    }
    raw.assign(2 + n_core, nullptr);
    issued.assign(2 + n_core, -1);
    for (int s = 0; s < 2 + n_core; ++s) {
        raw[s] = ggml_new_tensor_1d(ctx_meta, GGML_TYPE_I8, (int64_t) slot_size);
        ggml_format_name(raw[s], s < 2 ? "ink_stream.slot%d" : "ink_stream.res%d", s < 2 ? s : s - 2);
    }
    buf_map = ggml_backend_alloc_ctx_tensors_from_buft(ctx_map, ggml_backend_cpu_buffer_type());
    if (!buf_map) {
        return;
    }
    // a host weight: the scheduler starts a split at its lookup and copies it with the copy callback
    ggml_backend_buffer_set_usage(buf_map, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (int il : order) {
        int32_t * d = (int32_t *) visits[il].map->data;
        for (int64_t e = 0; e < n_expert; ++e) {
            d[e] = (int32_t) e;
        }
    }

    const char * direct_env = getenv("LLAMA_INK_STREAM_DIRECT");
    const int direct_def = model.graph_family() == LLM_ARCH_QWEN4EXP ? 1 : 0;
    direct_on = (direct_env && direct_env[0] ? atoi(direct_env) : direct_def) != 0;
    n_workers = std::clamp(ink_stream_env("LLAMA_INK_STREAM_THREADS", 4), 1, 32);
    piece_max = (size_t) std::clamp(ink_stream_env("LLAMA_INK_STREAM_PIECE_MIB", 8), 1, 256) << 20;
    init_ok = true;
    LLAMA_LOG_INFO("%s: [INKSTREAM] %zu of %d visits stream their experts through 2 slots of %.1f MiB (%d copy workers)\n",
            __func__, order.size(), n_layer, slot_size/1048576.0, n_workers);
}

llama_ink_stream::~llama_ink_stream() {
    disarm();
    free_pipeline();
    if (buf_map) {
        ggml_backend_buffer_free(buf_map);
    }
    if (ctx_meta) {
        ggml_free(ctx_meta);
    }
    if (ctx_map) {
        ggml_free(ctx_map);
    }
    if (ctx_d2d) {
        ggml_free(ctx_d2d);
    }
}

void llama_ink_stream::set_cache(const llama_moe_cache * c) {
    cache = c;
    if (!c || !init_ok) {
        return;
    }
    if (!ctx_d2d) {
        size_t n_host = 0;
        for (int il : order) {
            n_host = std::max(n_host, visits[il].host.size());
        }
        // a source and a destination view per run, at most one run per expert
        const size_t n = 2*n_host*(size_t) visits[order[0]].host[0]->ne[2] + 8;
        ggml_init_params params = { n*ggml_tensor_overhead(), nullptr, true };
        ctx_d2d = ggml_init(params);
    }
    elastic_buft_lookup();
}

void llama_ink_stream::elastic_buft_lookup() {
    if (!buft_elastic && dev) {
        using buft_fn = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
        auto fn = (buft_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_elastic_buffer_type");
        buft_elastic = fn ? fn(dev) : nullptr;
    }
}

void llama_ink_stream::free_pipeline() {
    if (!threads.empty()) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_all();
        for (auto & t : threads) {
            t.join();
        }
        threads.clear();
    }
    if (backend_copy) {
        ggml_backend_synchronize(backend_copy);
    }
    if (buf_zeros) {
        ggml_backend_buffer_free(buf_zeros);
        buf_zeros = nullptr;
    }
    for (auto & w : wst) {
        for (int b = 0; b < 2; ++b) {
            if (w.ev[b]) { ggml_backend_event_free(w.ev[b]); }
            if (w.buf[b]) { ggml_backend_buffer_free(w.buf[b]); }
        }
    }
    wst.clear();
    for (auto & e : ev_free)  { if (e) { ggml_backend_event_free(e); e = nullptr; } }
    for (auto & e : ev_ready) { if (e) { ggml_backend_event_free(e); e = nullptr; } }
    if (ev_list) { ggml_backend_event_free(ev_list); ev_list = nullptr; }
    if (backend_copy) {
        ggml_backend_free(backend_copy);
        backend_copy = nullptr;
    }
    pipeline_ok = false;
}

void llama_ink_stream::free_slots() {
    if (buf_slot) {
        ggml_backend_buffer_free(buf_slot);
        buf_slot = nullptr;
    }
    if (buf_res) {
        ggml_backend_buffer_free(buf_res);
        buf_res = nullptr;
    }
    n_res = 0;
    std::fill(res_region.begin(), res_region.end(), -1);
    // the views and raw slots point into the freed buffer: detach them so arm() can place them again
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_meta); t; t = ggml_get_next_tensor(ctx_meta, t)) {
        t->data   = nullptr;
        t->buffer = nullptr;
    }
    std::fill(issued.begin(), issued.end(), -1);
}

// copy stream, events, pinned staging and the workers: made once, kept between prompts (no VRAM of note)
bool llama_ink_stream::prepare() {
    if (!init_ok) {
        return false;
    }
    if (pipeline_ok) {
        return true;
    }
    backend_copy = ggml_backend_dev_init(dev, nullptr);
    bool ok = backend_copy != nullptr;
    ev_free.assign(2 + n_core, nullptr);
    ev_ready.assign(2 + n_core, nullptr);
    for (int s = 0; s < 2 + n_core && ok; ++s) {
        ev_free[s]  = ggml_backend_event_new(dev);
        ev_ready[s] = ggml_backend_event_new(dev);
        ok = ev_free[s] && ev_ready[s];
    }
    ev_list = ok ? ggml_backend_event_new(dev) : nullptr;
    ok = ok && ev_list != nullptr;
    // pinned staging: two pieces per worker
    ggml_backend_buffer_type_t buft_host = ok ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    ok = ok && buft_host != nullptr;
    wst.resize(ok ? n_workers : 0);
    for (auto & w : wst) {
        for (int b = 0; b < 2 && ok; ++b) {
            w.buf[b] = ggml_backend_buft_alloc_buffer(buft_host, piece_max);
            w.ev[b]  = w.buf[b] ? ggml_backend_event_new(dev) : nullptr;
            ok = w.buf[b] && w.ev[b];
            if (ok) {
                w.data[b] = (char *) ggml_backend_buffer_get_base(w.buf[b]);
            }
        }
    }
    // fork (INKB1): a visit computed again (the next ubatch of a layer-major group) does not wait for the other slot's
    // upload (same values, the host only waits less). Port: LLAMA_INK_STREAM_REUSE_NOWAIT=1 on, 0 off; unset follows
    // LLAMA_INK_B1 (part of the gated layer-major config), so with INKB1 off the wait is the cand base's.
    layer_major_reuse = ink_stream_env("LLAMA_INK_STREAM_REUSE_NOWAIT", ink_stream_env("LLAMA_INK_B1", 0) != 0 ? 1 : 0) != 0;
    if (!ok) {
        LLAMA_LOG_WARN("%s: [INKSTREAM] cannot set up the copy pipeline, the streamer is off\n", __func__);
        free_pipeline();
        init_ok = false; // do not retry on every prompt
        return false;
    }
    // fork (INKMISS, GS11): visits whose host experts are page-locked (LLAMA_INK_HOST_PIN) skip the staging memcpy and the
    // workers; in the arena (LLAMA_INK_HOST_ARENA) a visit's tensors sit at its slot offsets with zeroed tails: one copy
    if (direct_on) {
        size_t max_tail = 0;
        for (int il : order) {
            visit & v = visits[il];
            if (v.interleaved) {
                const bool pinned = llama_ink_host_pinned(v.interleaved_base, v.interleaved_span);
                v.direct      = pinned;
                v.direct_span = pinned ? v.interleaved_span : 0;
                max_tail = std::max(max_tail, v.interleaved_tail);
            } else {
                bool pinned = true;
                bool compact = true;
                for (size_t i = 0; i < v.host.size(); ++i) {
                    const ggml_tensor * t = v.host[i];
                    const size_t slice  = (size_t) t->nb[1] * (size_t) t->ne[1];
                    const size_t packed = slice * (size_t) t->ne[2];
                    compact = compact && (size_t) t->nb[2] == slice;
                    pinned  = pinned && compact && llama_ink_host_pinned(t->data, packed);
                    max_tail = std::max(max_tail, v.tails[i]);
                }
                v.direct = pinned;
                v.direct_span = 0;
                const size_t span = pinned ? llama_ink_host_layer_span(v.host[0]->data, buft_dev) : 0;
                bool same = span > 0 && v.offs[0] == 0 && span == v.offs.back() + ink_stream_packed_bytes(v.host.back()) + v.tails.back() &&
                        span <= slot_size && llama_ink_host_pinned(v.host[0]->data, span);
                for (size_t i = 0; i < v.host.size() && same; ++i) {
                    same = (size_t) ((const char *) v.host[i]->data - (const char *) v.host[0]->data) == v.offs[i];
                }
                v.direct_span = same ? span : 0;
            }
            n_direct      += v.direct ? 1 : 0;
            n_direct_span += v.direct_span ? 1 : 0;
        }
        if (n_direct > 0) {
            buf_zeros = ggml_backend_buft_alloc_buffer(buft_host, std::max<size_t>(max_tail, 4096));
            if (buf_zeros) {
                memset(ggml_backend_buffer_get_base(buf_zeros), 0, ggml_backend_buffer_get_size(buf_zeros));
            } else {
                for (int il : order) {
                    visits[il].direct = false;
                    visits[il].direct_span = 0;
                }
                n_direct = n_direct_span = 0;
            }
        }
        LLAMA_LOG_WARN("%s: [INKSTREAM] direct uploads (LLAMA_INK_STREAM_DIRECT): %zu of %zu visits from page-locked experts, "
                "%zu of them as one copy\n", __func__, n_direct, order.size(), n_direct_span);
    }
    stop = false;
    n_busy = 0;
    req_gen = done_gen = 0;
    req_slot = -1;
    pieces.clear();
    for (int w = 0; w < n_workers; ++w) {
        threads.emplace_back(&llama_ink_stream::worker, this, w);
    }
    pipeline_ok = true;
    return true;
}

bool llama_ink_stream::arm() {
    if (is_armed) {
        return true;
    }
    if (!prepare()) {
        return false;
    }
    buf_slot = ggml_backend_buft_alloc_buffer(buft_dev, 2*slot_size);
    if (!buf_slot) {
        LLAMA_LOG_WARN("%s: [INKSTREAM] cannot allocate 2 x %.1f MiB of expert slots\n", __func__, slot_size/1048576.0);
        free_slots();
        return false;
    }
    ggml_backend_buffer_clear(buf_slot, 0); // the padding after each expert tensor starts zero
    ggml_backend_buffer_set_usage(buf_slot, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    char * base = (char *) ggml_backend_buffer_get_base(buf_slot);
    bool ok = true;
    for (int s = 0; s < 2 && ok; ++s) {
        ok = ggml_backend_tensor_alloc(buf_slot, raw[s], base + s*slot_size) == GGML_STATUS_SUCCESS;
    }
    // CORERES regions come later, per decode call (place_residents)
    std::fill(issued.begin(), issued.end(), -1);
    assign_slots();
    for (int il : order) {
        visit & v = visits[il];
        if (res_want > 0 || v.interleaved) {
            ok = ok && place_views(il);
        } else {
            // port: without CORERES the views are allocated as in the cand base (ggml_backend_tensor_alloc, init_tensor)
            for (size_t i = 0; i < v.views.size() && ok; ++i) {
                ok = ggml_backend_tensor_alloc(buf_slot, v.views[i], base + v.slot*slot_size + v.offs[i]) == GGML_STATUS_SUCCESS;
            }
        }
    }
    if (!ok) {
        LLAMA_LOG_WARN("%s: [INKSTREAM] cannot place the expert views\n", __func__);
        free_slots();
        return false;
    }
    // the clear is a memset on the legacy default stream, which the non-blocking copy and compute streams do not wait
    // for: a read on the per-thread stream orders after it and returns once it is done. Port: LLAMA_INK_STREAM_CLEAR_SYNC=1
    // on, 0 off; unset follows LLAMA_INK_B1 (part of the gated layer-major config), so with INKB1 off arm() is the cand base's
    const bool clear_sync = ink_stream_env("LLAMA_INK_STREAM_CLEAR_SYNC", ink_stream_env("LLAMA_INK_B1", 0) != 0 ? 1 : 0) != 0;
    if (clear_sync) {
        uint8_t b;
        ggml_backend_tensor_get(raw[0], &b, 0, 1);
    }
    ggml_backend_synchronize(backend_gpu); // the cleared slots are visible to both streams
    is_armed = true;
    return true;
}

void llama_ink_stream::assign_slots() {
    const int first = order[0];
    int k = issued[1] == first ? 1 : 0;
    for (int il : order) {
        visit & v = visits[il];
        const int r = v.grp >= 0 ? res_region[v.grp] : -1;
        v.slot = r >= 0 ? 2 + r : k++ % 2;
    }
}

// point the views of visit il at its slot or resident region. Plain pointer moves: no init_tensor (whose padding memset
// would run on the legacy stream), the tails are uploaded as zeros with every visit
bool llama_ink_stream::place_views(int il) {
    visit & v = visits[il];
    ggml_backend_buffer_t buf = v.slot >= 2 ? buf_res : buf_slot;
    if (!buf) {
        return false;
    }
    char * base    = (char *) ggml_backend_buffer_get_base(buf) + (size_t) (v.slot >= 2 ? v.slot - 2 : v.slot)*slot_size;
    char * buf_end = (char *) ggml_backend_buffer_get_base(buf) + ggml_backend_buffer_get_size(buf);
    if (v.interleaved) {
        if (base + v.interleaved_span + v.interleaved_tail > buf_end) {
            return false;
        }
        for (size_t i = 0; i < v.views.size(); ++i) {
            ggml_tensor * t = v.views[i];
            const size_t extent = t->ne[2] > 0 ? (size_t) (t->ne[2] - 1) * (size_t) t->nb[2] + (size_t) t->nb[1] * (size_t) t->ne[1] : 0;
            if (v.offs[i] + extent > v.interleaved_span) {
                return false;
            }
            t->buffer = buf;
            t->data   = base + v.offs[i];
        }
        return true;
    }
    for (size_t i = 0; i < v.views.size(); ++i) {
        ggml_tensor * t = v.views[i];
        char * d = base + v.offs[i];
        if (d + ink_stream_packed_bytes(t) + v.tails[i] > buf_end) {
            return false;
        }
        t->buffer = buf;
        t->data   = d;
    }
    return true;
}

int llama_ink_stream::place_residents(size_t keep) {
    if (!is_armed || res_want == 0 || n_res > 0) {
        return n_res;
    }
    wait_issued(); // issued[] is final
    // a core layer whose visit already sits in a streamed slot (none at a call start in practice) keeps streaming
    std::vector<char> busy(n_core, 0);
    for (int s = 0; s < 2; ++s) {
        if (issued[s] >= 0 && visits[issued[s]].grp >= 0) {
            busy[visits[issued[s]].grp] = 1;
        }
    }
    int n_free = 0;
    for (int g = 0; g < n_core; ++g) {
        n_free += !busy[g];
    }
    size_t free = 0, total = 0;
    ggml_backend_dev_memory(dev, &free, &total);
    const size_t free0 = free;
    int n = free > keep ? (int) std::min<size_t>((free - keep)/slot_size, (size_t) std::min(res_want, n_free)) : 0;
    for (; n > 0; --n) {
        buf_res = ggml_backend_buft_alloc_buffer(buft_dev, (size_t) n*slot_size);
        if (buf_res) {
            ggml_backend_dev_memory(dev, &free, &total); // a VRAM cap may count more than the request
            if (free >= keep) {
                break;
            }
            ggml_backend_buffer_free(buf_res);
            buf_res = nullptr;
        }
    }
    static int n_log = 0;
    if (n_log++ < 16) {
        LLAMA_LOG_WARN("%s: [INKSTREAM] CORERES: %d of %d core layers resident for this call (%d asked, %.0f MiB free before, "
                "keep %.0f)\n", __func__, n, n_core, res_want, free0/1048576.0, keep/1048576.0);
    }
    if (n == 0) {
        return 0;
    }
    ggml_backend_buffer_set_usage(buf_res, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    char * base = (char *) ggml_backend_buffer_get_base(buf_res);
    int r = 0;
    for (int g = 0; g < n_core && r < n; ++g) {
        if (!busy[g]) {
            res_region[g] = r++;
        }
    }
    for (int i = 0; i < n; ++i) {
        raw[2 + i]->buffer = buf_res;
        raw[2 + i]->data   = base + (size_t) i*slot_size;
    }
    for (int s = 2; s < 2 + n_core; ++s) {
        issued[s] = -1;
    }
    n_res = n;
    assign_slots();
    bool ok = true;
    for (int il : order) {
        ok = ok && place_views(il);
    }
    GGML_ASSERT(ok);
    return n_res;
}

void llama_ink_stream::drop_residents() {
    if (!is_armed || n_res == 0) {
        return;
    }
    wait_issued();
    ggml_backend_synchronize(backend_copy);
    ggml_backend_synchronize(backend_gpu); // nothing reads a region any more
    n_res = 0;
    std::fill(res_region.begin(), res_region.end(), -1);
    for (int s = 2; s < 2 + n_core; ++s) {
        issued[s] = -1;
        raw[s]->buffer = nullptr;
        raw[s]->data   = nullptr;
    }
    assign_slots();
    bool ok = true;
    for (int il : order) {
        ok = ok && place_views(il);
    }
    GGML_ASSERT(ok);
    ggml_backend_buffer_free(buf_res);
    buf_res = nullptr;
}

void llama_ink_stream::disarm() {
    if (!is_armed) {
        return;
    }
    wait_issued(); // the speculative upload of the next ubatch is queued
    ggml_backend_synchronize(backend_copy);
    ggml_backend_synchronize(backend_gpu);
    free_slots();
    is_armed = false;
}

ggml_tensor * llama_ink_stream::get_map(int il) const {
    if (!is_armed || il < 0 || il >= (int) visits.size() || visits[il].slot < 0) {
        return nullptr;
    }
    return visits[il].map;
}

ggml_tensor * llama_ink_stream::get_experts(const ggml_tensor * w, int il) const {
    if (!is_armed || il < 0 || il >= (int) visits.size()) {
        return nullptr;
    }
    const auto it = view_of[il].find(w);
    return it != view_of[il].end() ? it->second : nullptr;
}

bool llama_ink_stream::has_lora(const llama_adapter_loras & loras) const {
    if (loras.empty()) {
        return false;
    }
    for (int il : order) {
        for (const ggml_tensor * w : visits[il].host) {
            for (const auto & lora : loras) {
                if (lora.first != nullptr && lora.first->has_weight(w)) {
                    return true;
                }
            }
        }
    }
    return false;
}

llama_ink_stream_stats llama_ink_stream::take_stats() {
    llama_ink_stream_stats res = st;
    st = {};
    return res;
}

// queue the upload of visit il into its slot; no request is in flight here (copy() waits for each before the next)
void llama_ink_stream::issue(int il, ggml_backend_t backend) {
    const visit & v = visits[il];
    const int s = v.slot;
    // the compute stream has queued every read of this slot by its previous visit
    ggml_backend_event_record(ev_free[s], backend);
    std::lock_guard<std::mutex> lk(mtx);
    GGML_ASSERT(done_gen == req_gen && n_busy == 0);
    {
        std::lock_guard<std::mutex> ls(mtx_stream);
        ggml_backend_event_wait(backend_copy, ev_free[s]);
    }
    pieces.clear();
    if (cache && ctx_d2d && cache->partial() && issue_kept(il)) {
        return; // fork (PLOAN): queued from the kept banks and the host
    }
    if (v.direct) {
        // fork (INKMISS, GS11): page-locked source, so these copies are DMA and return at once: no workers, no staging
        size_t bytes = 0;
        {
            std::lock_guard<std::mutex> ls(mtx_stream);
            if (v.direct_span > 0) {
                const void * src = v.interleaved ? (const void *) v.interleaved_base : v.host[0]->data;
                ggml_backend_tensor_set_async(backend_copy, raw[s], src, 0, v.direct_span);
                bytes = v.direct_span;
                if (v.interleaved && v.interleaved_tail > 0) {
                    const char * zeros = (const char *) ggml_backend_buffer_get_base(buf_zeros);
                    ggml_backend_tensor_set_async(backend_copy, raw[s], zeros, v.direct_span, v.interleaved_tail);
                    bytes += v.interleaved_tail;
                }
            } else {
                const char * zeros = (const char *) ggml_backend_buffer_get_base(buf_zeros);
                for (size_t i = 0; i < v.host.size(); ++i) {
                    const size_t nb = ink_stream_packed_bytes(v.host[i]);
                    ggml_backend_tensor_set_async(backend_copy, raw[s], v.host[i]->data, v.offs[i], nb);
                    if (v.tails[i] > 0) {
                        ggml_backend_tensor_set_async(backend_copy, raw[s], zeros, v.offs[i] + nb, v.tails[i]);
                    }
                    bytes += nb + v.tails[i];
                }
            }
            ggml_backend_event_record(ev_ready[s], backend_copy);
        }
        req_slot = s;
        pieces_done = 0;
        next_piece.store(0);
        ++req_gen;
        done_gen = req_gen; // nothing for the workers: a worker that wakes sees the request done
        issued[s] = il;
        st.uploads++;
        st.bytes_h2d += bytes;
        return;
    }
    static const std::vector<char> zeros(64u << 10, 0);
    if (v.interleaved) {
        for (size_t o = 0; o < v.interleaved_span; o += piece_max) {
            pieces.push_back({ v.interleaved_base + o, o, std::min(piece_max, v.interleaved_span - o) });
        }
        for (size_t o = 0; o < v.interleaved_tail; o += zeros.size()) {
            pieces.push_back({ zeros.data(), v.interleaved_span + o, std::min(zeros.size(), v.interleaved_tail - o) });
        }
    } else {
        for (size_t i = 0; i < v.host.size(); ++i) {
            const ggml_tensor * t = v.host[i];
            const size_t slice  = (size_t) t->nb[1] * (size_t) t->ne[1];
            const size_t packed = slice * (size_t) t->ne[2];
            if ((size_t) t->nb[2] == slice) {
                for (size_t o = 0; o < packed; o += piece_max) {
                    pieces.push_back({ (const char *) t->data + o, v.offs[i] + o, std::min(piece_max, packed - o) });
                }
            } else if (slice <= piece_max) {
                const size_t k_per_piece = std::max<size_t>(1, piece_max / slice);
                for (int64_t e = 0; e < t->ne[2]; e += (int64_t) k_per_piece) {
                    const size_t n_exp = std::min<size_t>(k_per_piece, (size_t) (t->ne[2] - e));
                    pieces.push_back({
                        (const char *) t->data + (size_t) e * (size_t) t->nb[2],
                        v.offs[i] + (size_t) e * slice,
                        n_exp * slice,
                        nullptr,
                        slice,
                        (size_t) t->nb[2],
                    });
                }
            } else {
                for (int64_t e = 0; e < t->ne[2]; ++e) {
                    const char * src_e = (const char *) t->data + (size_t) e * (size_t) t->nb[2];
                    const size_t dst_e = v.offs[i] + (size_t) e * slice;
                    for (size_t o = 0; o < slice; o += piece_max) {
                        pieces.push_back({ src_e + o, dst_e + o, std::min(piece_max, slice - o) });
                    }
                }
            }
            for (size_t o = 0; o < v.tails[i]; o += zeros.size()) {
                pieces.push_back({ zeros.data(), v.offs[i] + packed + o, std::min(zeros.size(), v.tails[i] - o) });
            }
        }
    }
    req_slot = s;
    pieces_done = 0;
    next_piece.store(0);
    ++req_gen;
    issued[s] = il;
    st.uploads++;
    cv.notify_all();
}

// fork (PLOAN): issue() for a visit some of whose experts the MoE cache kept on the card (llama_moe_cache::suspend_keep).
// Runs of kept experts (consecutive experts in consecutive bank slots) are copied device to device on the copy stream,
// the other runs and the zero tails go as before (direct, one span with the kept ranges cut out, or staged pieces).
// Same bytes in the slot as a full upload. Called with mtx held, after the copy stream waits for ev_free.
bool llama_ink_stream::issue_kept(int il) {
    const visit & v = visits[il];
    if (v.interleaved) {
        return false; // MoE cache banks hold compact experts, not an interleaved layer stride
    }
    for (const ggml_tensor * w : v.host) {
        if ((size_t) w->nb[2] != (size_t) w->nb[1] * (size_t) w->ne[1]) {
            return false; // compact slot layout cannot take strided host nb[2] runs
        }
    }
    const int s = v.slot;
    struct run {
        int64_t e0;
        int64_t n;
        int32_t slot; // >= 0: bank slot of expert e0 (kept), -1: from the host
    };
    std::vector<std::vector<run>> runs(v.host.size());
    std::vector<ggml_tensor *> banks(v.host.size(), nullptr);
    size_t n_views = 0;
    for (size_t i = 0; i < v.host.size(); ++i) {
        const ggml_tensor * w = v.host[i];
        const int64_t n_exp = w->ne[2];
        ggml_tensor * bank = nullptr;
        int32_t n_keep = 0;
        const int32_t * slots = cache->kept_slots(w, &bank, &n_keep);
        if (!slots || !bank || !bank->buffer || !bank->data || bank->nb[2] != w->nb[2] || bank->nb[1] != w->nb[1] ||
                bank->type != w->type) {
            runs[i].push_back({ 0, n_exp, -1 });
            continue;
        }
        banks[i] = bank;
        auto kept = [&](int64_t e) { return slots[e] >= 0 && slots[e] < n_keep; };
        for (int64_t e = 0; e < n_exp; ) {
            int64_t n = 1;
            if (kept(e)) {
                while (e + n < n_exp && kept(e + n) && slots[e + n] == slots[e] + n) {
                    n++;
                }
                n_views += 2;
            } else {
                while (e + n < n_exp && !kept(e + n)) {
                    n++;
                }
            }
            runs[i].push_back({ e, n, kept(e) ? slots[e] : -1 });
            e += n;
        }
    }
    if (n_views == 0 || n_views > ggml_get_mem_size(ctx_d2d)/ggml_tensor_overhead()) {
        return false;
    }
    size_t d2d = 0;
    size_t h2d = 0;
    {
        std::lock_guard<std::mutex> ls(mtx_stream);
        ggml_reset(ctx_d2d);
        for (size_t i = 0; i < v.host.size(); ++i) {
            ggml_tensor * bank = banks[i];
            ggml_tensor * dst  = v.views[i];
            for (const run & r : runs[i]) {
                if (r.slot < 0) {
                    continue;
                }
                ggml_tensor * src_view = ggml_view_3d(ctx_d2d, bank, bank->ne[0], bank->ne[1], r.n, bank->nb[1], bank->nb[2], (size_t) r.slot*bank->nb[2]);
                ggml_tensor * dst_view = ggml_view_3d(ctx_d2d, dst,  dst->ne[0],  dst->ne[1],  r.n, dst->nb[1],  dst->nb[2],  (size_t) r.e0*dst->nb[2]);
                ggml_backend_view_init(src_view);
                ggml_backend_view_init(dst_view);
                ggml_backend_tensor_copy_async(backend_copy, backend_copy, src_view, dst_view);
                d2d += (size_t) r.n*bank->nb[2];
            }
        }
        if (v.direct) {
            if (v.direct_span > 0) {
                // the arena holds the visit at its slot offsets: one copy per gap between the kept ranges
                const char * src = (const char *) v.host[0]->data;
                size_t pos = 0;
                auto put = [&](size_t end) {
                    if (end > pos) {
                        ggml_backend_tensor_set_async(backend_copy, raw[s], src + pos, pos, end - pos);
                        h2d += end - pos;
                    }
                };
                for (size_t i = 0; i < v.host.size(); ++i) {
                    const size_t nb2 = v.host[i]->nb[2];
                    for (const run & r : runs[i]) {
                        if (r.slot >= 0) {
                            put(v.offs[i] + r.e0*nb2);
                            pos = v.offs[i] + (r.e0 + r.n)*nb2;
                        }
                    }
                }
                put(v.direct_span);
            } else {
                const char * zeros = (const char *) ggml_backend_buffer_get_base(buf_zeros);
                for (size_t i = 0; i < v.host.size(); ++i) {
                    const size_t nb  = ggml_nbytes(v.host[i]);
                    const size_t nb2 = v.host[i]->nb[2];
                    for (const run & r : runs[i]) {
                        if (r.slot < 0) {
                            ggml_backend_tensor_set_async(backend_copy, raw[s], (const char *) v.host[i]->data + r.e0*nb2,
                                    v.offs[i] + r.e0*nb2, r.n*nb2);
                            h2d += r.n*nb2;
                        }
                    }
                    if (v.tails[i] > 0) {
                        ggml_backend_tensor_set_async(backend_copy, raw[s], zeros, v.offs[i] + nb, v.tails[i]);
                        h2d += v.tails[i];
                    }
                }
            }
            ggml_backend_event_record(ev_ready[s], backend_copy);
        }
    }
    st.bytes_d2d += d2d;
    st.uploads++;
    issued[s] = il;
    req_slot = s;
    pieces_done = 0;
    next_piece.store(0);
    if (v.direct) {
        ++req_gen;
        done_gen = req_gen;
        st.bytes_h2d += h2d;
        return true;
    }
    static const std::vector<char> zeros(64u << 10, 0);
    for (size_t i = 0; i < v.host.size(); ++i) {
        const ggml_tensor * t = v.host[i];
        const size_t nb  = ggml_nbytes(t);
        const size_t nb2 = t->nb[2];
        for (const run & r : runs[i]) {
            if (r.slot >= 0) {
                continue;
            }
            const size_t b = r.e0*nb2, e = (r.e0 + r.n)*nb2;
            for (size_t o = b; o < e; o += piece_max) {
                pieces.push_back({ (const char *) t->data + o, v.offs[i] + o, std::min(piece_max, e - o) });
            }
        }
        for (size_t o = 0; o < v.tails[i]; o += zeros.size()) {
            pieces.push_back({ zeros.data(), v.offs[i] + nb + o, std::min(zeros.size(), v.tails[i] - o) });
        }
    }
    ++req_gen;
    if (pieces.empty()) {
        // all kept and no tails: nothing for the workers
        {
            std::lock_guard<std::mutex> ls(mtx_stream);
            ggml_backend_event_record(ev_ready[s], backend_copy);
        }
        done_gen = req_gen;
        return true;
    }
    cv.notify_all();
    return true;
}

void llama_ink_stream::wait_issued() {
    std::unique_lock<std::mutex> lk(mtx);
    cv.wait(lk, [&] { return done_gen == req_gen && n_busy == 0; });
}

void llama_ink_stream::worker(int w) {
    worker_state & ws = wst[w];
    uint64_t seen = 0;
    // fork (NVMETIER / MOE-RAM-TIER): pieces are read through the bounded RAM tier / model file; nullptr = memcpy
    llama_moe_nvme_tier * nvme = llama_moe_nvme_global();
    // The reference keeps the tier alive when a second model with a tier of its own replaces the global one.
    const std::shared_ptr<llama_moe_ram_tier> ram_tier_ref = llama_moe_ram_tier_global_shared();
    llama_moe_ram_tier * ram_tier = ram_tier_ref.get();
    for (;;) {
        size_t n;
        int s;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return stop || req_gen != seen; });
            if (stop) {
                return;
            }
            // issue() changes the request only when no worker is busy, so this snapshot stays valid
            seen = req_gen;
            if (done_gen == req_gen) {
                continue; // woke after the others finished it: never join a done request (issue() may be rewriting it)
            }
            n    = pieces.size();
            s    = req_slot;
            n_busy++;
        }
        size_t mine = 0;
        for (size_t i = next_piece.fetch_add(1); i < n; i = next_piece.fetch_add(1)) {
            const piece & p = pieces[i];
            const int b = ws.next;
            ws.next ^= 1;
            if (ws.used[b]) {
                ggml_backend_event_synchronize(ws.ev[b]); // the previous upload from this staging buffer is done
            }
            if (p.src_stride > 0) {
                const char * src_ptr = p.src;
                for (size_t o = 0; o < p.len; o += p.slice_bytes, src_ptr += p.src_stride) {
                    if (ram_tier == nullptr || !ram_tier->read(src_ptr, p.slice_bytes, ws.data[b] + o)) {
                        memcpy(ws.data[b] + o, src_ptr, p.slice_bytes);
                    }
                }
            } else if ((ram_tier == nullptr || !ram_tier->read(p.src, p.len, ws.data[b])) &&
                       (nvme == nullptr || !nvme->read(p.src, p.len, ws.data[b]))) {
                memcpy(ws.data[b], p.src, p.len);
            }
            {
                std::lock_guard<std::mutex> ls(mtx_stream);
                ggml_backend_tensor_set_async(backend_copy, p.dst ? p.dst : raw[s], ws.data[b], p.dst_offs, p.len);
                ggml_backend_event_record(ws.ev[b], backend_copy);
            }
            ws.used[b] = true;
            ++mine;
        }
        std::lock_guard<std::mutex> lk(mtx);
        pieces_done += mine;
        if (pieces_done == n && done_gen != seen) {
            // every piece is on the copy stream: the slot is ready when the stream reaches this event
            {
                std::lock_guard<std::mutex> ls(mtx_stream);
                ggml_backend_event_record(s >= 0 ? ev_ready[s] : ev_list, backend_copy);
            }
            for (const piece & p : pieces) {
                st.bytes_h2d += s >= 0 ? p.len : 0; // upload_wait() lists are not prompt streaming
            }
            done_gen = seen;
        }
        n_busy--;
        cv.notify_all();
    }
}

bool llama_ink_stream::upload_wait(const std::vector<upload> & list) {
    if (is_armed || !prepare() || wst.empty()) {
        return false;
    }
    // the VMM buffer type was looked up only in set_cache() (LLAMA_INK_PLOAN=1), but the MoE cache banks are VMM
    // buffers whenever the KV tail is armed (KV-MoE lending, on by default), so the refill needs it without PLOAN too
    elastic_buft_lookup();
    for (const upload & u : list) {
        // the copy stream's async set takes the device's own buffer type only (like the slots)
        // fork (PLOAN): or the device's VMM buffer type (the banks with LLAMA_INK_PLOAN=1 or an armed KV tail)
        if (!u.dst || !u.dst->buffer || (!u.src && u.len > 0) ||
                (ggml_backend_buffer_get_type(u.dst->buffer) != buft_dev &&
                    (!buft_elastic || ggml_backend_buffer_get_type(u.dst->buffer) != buft_elastic)) ||
                u.dst_offs > ggml_nbytes(u.dst) || u.len > ggml_nbytes(u.dst) - u.dst_offs) {
            return false;
        }
    }
    if (list.empty()) {
        return true;
    }
    bool all_pinned = direct_on && llama_moe_ram_tier_global() == nullptr;
    for (size_t idx = 0; idx < list.size() && all_pinned; ++idx) {
        all_pinned = list[idx].len == 0 || llama_ink_host_pinned(list[idx].src, list[idx].len);
    }
    if (all_pinned) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            GGML_ASSERT(done_gen == req_gen && n_busy == 0);
        }
        {
            std::lock_guard<std::mutex> ls(mtx_stream);
            for (const upload & u : list) {
                if (u.len > 0) {
                    ggml_backend_tensor_set_async(backend_copy, u.dst, u.src, u.dst_offs, u.len);
                }
            }
            ggml_backend_event_record(ev_list, backend_copy);
        }
        ggml_backend_event_synchronize(ev_list);
        return true;
    }
    {
        std::lock_guard<std::mutex> lk(mtx);
        GGML_ASSERT(done_gen == req_gen && n_busy == 0);
        pieces.clear();
        for (const upload & u : list) {
            for (size_t o = 0; o < u.len; o += piece_max) {
                pieces.push_back({ (const char *) u.src + o, u.dst_offs + o, std::min(piece_max, u.len - o), u.dst });
            }
        }
        if (pieces.empty()) {
            return true;
        }
        req_slot = -1;
        pieces_done = 0;
        next_piece.store(0);
        ++req_gen;
    }
    cv.notify_all();
    wait_issued();
    ggml_backend_event_synchronize(ev_list);
    std::lock_guard<std::mutex> lk(mtx);
    pieces.clear();
    return true;
}

bool llama_ink_stream::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    const auto it = map_visit.find(src);
    if (it == map_visit.end()) {
        return false;
    }
    if (is_armed) {
        GGML_ASSERT(backend == backend_gpu);
        const int il = it->second;
        const visit & v = visits[il];
        const int64_t t0 = ggml_time_us();
        const bool resident = v.slot >= 2; // CORERES: on the card once uploaded, for every visit of its layer
        if (resident ? issued[v.slot] < 0 : issued[v.slot] != il) {
            wait_issued();
            issue(il, backend);
        }
        // its ready event is recorded. Requests run one at a time, so only the latest one (req_slot) can still be
        // queuing: when that is the other slot (a visit computed again for the next ubatch of a layer-major group
        // while the next visit uploads), this slot's event is already recorded and the graph goes on at once.
        if (req_slot == v.slot || !layer_major_reuse) {
            wait_issued();
        }
        st.t_wait_us += ggml_time_us() - t0;
        ggml_backend_event_wait(backend, ev_ready[v.slot]); // the compute stream waits for the slot
        // debug (LLAMA_INK_STREAM_VERIFY=1, slow): the slot holds this visit's host experts and zero tails
        static const bool verify = ink_stream_env("LLAMA_INK_STREAM_VERIFY", 0) != 0;
        if (verify) {
            static int n_bad = 0;
            static size_t n_ok = 0;
            ggml_backend_event_synchronize(ev_ready[v.slot]);
            std::vector<uint8_t> tmp;
            if (v.interleaved) {
                const size_t nb = v.interleaved_span;
                tmp.resize(nb + v.interleaved_tail);
                ggml_backend_tensor_get(raw[v.slot], tmp.data(), 0, nb + v.interleaved_tail);
                const uint8_t * h = (const uint8_t *) v.interleaved_base;
                size_t bad = SIZE_MAX;
                for (size_t o = 0; o < nb && bad == SIZE_MAX; o += 4096) {
                    if (memcmp(tmp.data() + o, h + o, std::min<size_t>(4096, nb - o)) != 0) {
                        bad = o;
                    }
                }
                for (size_t o = nb; o < nb + v.interleaved_tail && bad == SIZE_MAX; ++o) {
                    if (tmp[o] != 0) {
                        bad = o;
                    }
                }
                if (bad != SIZE_MAX) {
                    if (n_bad++ < 40) {
                        LLAMA_LOG_WARN("%s: [INKSTREAM] VERIFY mismatch (interleaved): visit %d (pos %d, slot %d) at %zu of %zu+%zu\n",
                                __func__, il, v.pos, v.slot, bad, nb, v.interleaved_tail);
                    }
                } else if (++n_ok % 500 == 0) {
                    LLAMA_LOG_WARN("%s: [INKSTREAM] VERIFY ok %zu checks, %d mismatches\n", __func__, n_ok, n_bad);
                }
            } else {
                for (size_t i = 0; i < v.host.size(); ++i) {
                    const ggml_tensor * ht = v.host[i];
                    const size_t slice = (size_t) ht->nb[1] * (size_t) ht->ne[1];
                    const size_t nb    = slice * (size_t) ht->ne[2];
                    tmp.resize(nb + v.tails[i]);
                    ggml_backend_tensor_get(raw[v.slot], tmp.data(), v.offs[i], nb + v.tails[i]);
                    size_t bad = SIZE_MAX;
                    for (int64_t e = 0; e < ht->ne[2] && bad == SIZE_MAX; ++e) {
                        const uint8_t * h = (const uint8_t *) ht->data + (size_t) e * (size_t) ht->nb[2];
                        const uint8_t * d = tmp.data() + (size_t) e * slice;
                        for (size_t o = 0; o < slice && bad == SIZE_MAX; o += 4096) {
                            if (memcmp(d + o, h + o, std::min<size_t>(4096, slice - o)) != 0) {
                                bad = (size_t) e * slice + o;
                            }
                        }
                    }
                    for (size_t o = nb; o < nb + v.tails[i] && bad == SIZE_MAX; ++o) {
                        if (tmp[o] != 0) {
                            bad = o;
                        }
                    }
                    if (bad != SIZE_MAX) {
                        if (n_bad++ < 40) {
                            LLAMA_LOG_WARN("%s: [INKSTREAM] VERIFY mismatch: visit %d (pos %d, slot %d, issued %d, req %d) tensor %zu (%s) at %zu of %zu+%zu\n",
                                    __func__, il, v.pos, v.slot, issued[v.slot], req_slot, i, v.host[i]->name, bad, nb, v.tails[i]);
                        }
                    } else if (++n_ok % 500 == 0) {
                        LLAMA_LOG_WARN("%s: [INKSTREAM] VERIFY ok %zu checks, %d mismatches\n", __func__, n_ok, n_bad);
                    }
                }
            }
        }
        // the next visit that needs an upload goes in while this one computes (wrapping into the next ubatch): a streamed
        // one into the other slot, or a resident layer not on the card yet; resident layers already there are skipped
        for (size_t k = 1; k < order.size(); ++k) {
            const int nx = order[(v.pos + k) % order.size()];
            const visit & x = visits[nx];
            if (x.slot >= 2) {
                if (issued[x.slot] >= 0) {
                    continue;
                }
            } else if ((!resident && x.slot == v.slot) || issued[x.slot] == nx) {
                break;
            }
            if (n_res > 0) {
                // an upload still queuing (a resident layer issued from an earlier call of this visit) is not waited for
                // here, which would hold this visit's graph; a later call issues the next one
                std::lock_guard<std::mutex> lk(mtx);
                if (done_gen != req_gen || n_busy != 0) {
                    break;
                }
            }
            wait_issued();
            issue(nx, backend);
            break;
        }
    }
    ggml_backend_tensor_set_async(backend, dst, src->data, 0, ggml_nbytes(src));
    return true;
}
