// fork (ONEGRAPH, backlog #101): see llama-moe-onegraph.h
#include "llama-moe-onegraph.h"
#include "llama-moe-og-exact.h"
#include "llama-moe-idle-prefetch.h"
#include "llama-moe-arena.h"

#include "llama-impl.h"

#include "ggml-cpp.h"

#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <iterator>

static int64_t og_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool llama_moe_og_nano_auto_wanted() {
    // default ON for Nano (gated 12-19: 32K/100K x plain/MTP, +20.7..+32.2%, 6-seed ABBA); kill switch LLAMA_NANO_OG_AUTO=0;
    // an explicit LLAMA_MOE_ONEGRAPH always wins
    const char * a = getenv("LLAMA_NANO_OG_AUTO");
    const char * e = getenv("LLAMA_MOE_ONEGRAPH");
    const bool off = a && a[0] && atoi(a) == 0;
    return !off && (!e || !e[0]);
}

int llama_moe_og::mode(bool default_on) {
    const char * e = getenv("LLAMA_MOE_ONEGRAPH");
    if (!e || !e[0]) {
        return default_on ? 1 : 0;
    }
    const int m = atoi(e);
    return m == 1 || m == 2 ? m : 0;
}

bool llama_moe_og::requested(bool default_on) {
    return mode(default_on) != 0;
}

bool llama_moe_og::is_explicit() {
    const char * e = getenv("LLAMA_MOE_ONEGRAPH");
    return e != nullptr && e[0] != '\0';
}

bool llama_moe_og::pin_room(const std::vector<std::pair<void *, size_t>> & pins) {
    // On Windows (WDDM) the first GPU work after pinning charges the pinned bytes to the commit limit. If the page file
    // has to grow at that moment the driver can report out of memory, and the CUDA context does not recover from it.
    size_t need = (size_t) 2 << 30;
    for (const auto & p : pins) {
        need += p.second;
    }
    if (llama_moe_arena::commit_room(need, 15000)) {
        return true;
    }
    LLAMA_LOG_WARN("%s: [ONEGRAPH] off: Windows cannot commit %.1f GiB more to page-lock the host experts; decode is slower. "
            "Free some RAM or allow a larger page file, then restart for full speed\n", __func__, need/1073741824.0);
    return false;
}

llama_moe_og * llama_moe_og::create(ggml_backend_t main, ggml_backend_buffer_type_t buft, int32_t n_expert, int32_t n_rows,
                                    const std::vector<std::pair<void *, size_t>> & pins, serve_fn serve, snapshot_fn snapshot,
                                    int mode_val, int32_t pf_k, int32_t pf_budget, bool pre_pinned, bool enable_exact_pf,
                                    bool enable_idle_pf, bool enable_cpu_split) {
    if (!main || (mode_val != 1 && mode_val != 2)) {
        return nullptr;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(main);
    if (!dev) {
        return nullptr;
    }
    std::unique_ptr<llama_moe_og> og(new llama_moe_og());
    og->main_backend = main;
    og->n_expert = n_expert;
    og->n_rows   = n_rows;
    og->mode_val = mode_val;
    og->serve    = std::move(serve);
    og->snapshot = std::move(snapshot);
    if (const char * t = getenv("LLAMA_MOE_ONEGRAPH_TIMEOUT_MS"); t && atoi(t) > 0) {
        og->timeout_ms = atoi(t);
    }

    // the GPU copies the missing experts from the host experts: page-lock them read-only and mapped
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto pin = (void * (*)(ggml_backend_t, void *, size_t, void **)) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_moe_og_pin_alias");
    og->unpin = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_unpin_token");
    auto host_alias = (void * (*)(ggml_backend_t, void *, size_t)) ggml_backend_reg_get_proc_address(reg,
            GGML_MOE_OG_HOST_ALIAS);
    auto host_alias_v2 = (void * (*)(ggml_backend_t, void *, size_t, uint32_t, size_t, size_t, size_t, size_t))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_host_alias_v2");
    og->v2_unbind = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_moe_og_v2_unbind");
    og->pf_bind = (void (*)(void *, void *)) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_moe_og_pf_bind");
    og->exact_sync = (void (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg,
            "ggml_backend_cuda_moe_og_exact_sync");
    if ((!pre_pinned && (!pin || !og->unpin)) || ((mode_val == 1 || pre_pinned) && !host_alias)) {
        LLAMA_LOG_WARN("%s: [ONEGRAPH] off: the backend cannot register host memory\n", __func__);
        return nullptr;
    }
    if (!pre_pinned) {
        if (!pin_room(pins)) {
            return nullptr;
        }
        og->pinned.reserve(pins.size());
    }
    og->aliases.reserve(pins.size());
    size_t pinned_bytes = 0;
    for (const auto & p : pins) {
        void * dev_ptr = nullptr;
        if (pre_pinned) {
            dev_ptr = host_alias(main, p.first, p.second);
            if (dev_ptr == nullptr) {
                LLAMA_LOG_WARN("%s: [ONEGRAPH] off: pre-pinned host experts (%.1f MiB at %p) have no device alias on %s\n",
                        __func__, p.second/1048576.0, p.first, ggml_backend_dev_name(dev));
                return nullptr;
            }
        } else {
            void * token = pin(main, p.first, p.second, &dev_ptr);
            if (!token || dev_ptr == nullptr) {
                LLAMA_LOG_WARN("%s: [ONEGRAPH] off: cannot page-lock the host experts (%.1f MiB at %p; a read-only file "
                        "mapping needs a driver with read-only registration, else use --load-mode none)\n", __func__,
                        p.second/1048576.0, p.first);
                return nullptr; // the destructor unpins the ranges pinned so far
            }
            og->pinned.push_back(token);
        }
        og->aliases.push_back({ (uintptr_t) p.first, (uintptr_t) p.first + p.second, (uintptr_t) dev_ptr });
        pinned_bytes += p.second;
    }
    // the worker reads this table without a lock: it is immutable after create
    std::sort(og->aliases.begin(), og->aliases.end(), [](const og_alias & a, const og_alias & b) {
        return a.host_begin < b.host_begin;
    });
    for (size_t i = 1; i < og->aliases.size(); ++i) {
        if (og->aliases[i].host_begin < og->aliases[i - 1].host_end) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] off: overlapping host expert ranges\n", __func__);
            return nullptr;
        }
    }
    if (mode_val == 2) {
        LLAMA_LOG_WARN("%s: [ONEGRAPH] pin only (LLAMA_MOE_ONEGRAPH=2, diagnostic): %.0f MiB host experts page-locked, regular lookups\n",
                __func__, pinned_bytes/1048576.0);
        return og.release();
    }

    {
        auto proto_info_v2 = (void (*)(uint32_t *, size_t *, size_t *, size_t *, size_t *, size_t *))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_proto_info_v2");
        auto proto_info_v1 = (void (*)(uint32_t *, size_t *, size_t *, size_t *))
            ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_og_proto_info");
        if (proto_info_v2) {
            uint32_t be_ver = 0;
            size_t be_rec = 0, be_ring = 0, be_ext = 0, be_ctrl_leg = 0, be_ctrl_ex = 0;
            proto_info_v2(&be_ver, &be_rec, &be_ring, &be_ext, &be_ctrl_leg, &be_ctrl_ex);
            const bool base_ok = ggml_moe_og_proto_compatible(be_ver, be_rec, be_ring, be_ctrl_leg);
            const bool v2_ok   = ggml_moe_og_proto_v2_compatible(be_ver, be_rec, be_ring, be_ext, be_ctrl_leg, be_ctrl_ex) != 0;
            if (!base_ok || (enable_exact_pf && !v2_ok)) {
                LLAMA_LOG_WARN("%s: [ONEGRAPH] off: protocol mismatch between libllama (v%u, rec=%zu, ring=%zu, ext=%zu, ctrl=%zu/%zu) "
                        "and CUDA backend (v%u, rec=%zu, ring=%zu, ext=%zu, ctrl=%zu/%zu)\n",
                        __func__,
                        (unsigned) GGML_MOE_OG_PROTO_VERSION, sizeof(ggml_moe_og_rec), sizeof(ggml_moe_og_ring),
                        sizeof(ggml_moe_og_exact_ext), (size_t) GGML_MOE_OG_CTRL_BYTES, (size_t) GGML_MOE_OG_CTRL_BYTES_EXACT,
                        (unsigned) be_ver, be_rec, be_ring, be_ext, be_ctrl_leg, be_ctrl_ex);
                return nullptr;
            }
        } else if (enable_exact_pf) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] off: backend is missing ONEGRAPH v2 protocol handshake (mixed old/new binaries; expected proto v%u)\n",
                    __func__, (unsigned) GGML_MOE_OG_PROTO_VERSION);
            return nullptr;
        } else if (proto_info_v1) {
            uint32_t be_ver = 0;
            size_t be_rec = 0, be_ring = 0, be_ctrl = 0;
            proto_info_v1(&be_ver, &be_rec, &be_ring, &be_ctrl);
            if (!ggml_moe_og_proto_compatible(be_ver, be_rec, be_ring, be_ctrl)) {
                LLAMA_LOG_WARN("%s: [ONEGRAPH] off: legacy protocol layout mismatch between libllama (rec=%zu, ring=%zu, ctrl=%zu) "
                        "and CUDA backend (v%u, rec=%zu, ring=%zu, ctrl=%zu)\n",
                        __func__, sizeof(ggml_moe_og_rec), sizeof(ggml_moe_og_ring), (size_t) GGML_MOE_OG_CTRL_BYTES,
                        (unsigned) be_ver, be_rec, be_ring, be_ctrl);
                return nullptr;
            }
        } else {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] off: missing ring protocol information\n", __func__);
            return nullptr;
        }
        if (enable_exact_pf && (!host_alias_v2 || !og->v2_unbind)) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] off: backend is missing versioned v2 ring registration entry point\n", __func__);
            return nullptr;
        }
    }

    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (!host_buft) {
        LLAMA_LOG_WARN("%s: [ONEGRAPH] off: the device has no pinned host buffer type\n", __func__);
        return nullptr;
    }

    // The CUDA host buffer type maps the pinned ring into the device address space. A
    // fallback to plain host memory (GGML_CUDA_NO_PINNED) is refused
    og->buf_ring = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_ring));
    if (!og->buf_ring || ggml_backend_buffer_get_type(og->buf_ring) != host_buft) {
        LLAMA_LOG_WARN("%s: [ONEGRAPH] off: no pinned host memory for the ring\n", __func__);
        return nullptr;
    }
    og->ring = (ggml_moe_og_ring *) ggml_backend_buffer_get_base(og->buf_ring);
    memset(og->ring, 0, sizeof(ggml_moe_og_ring));
    {
        void * ring_dev = nullptr;
        if (enable_exact_pf && mode_val == 1) {
            ring_dev = host_alias_v2(main, og->ring, sizeof(ggml_moe_og_ring),
                    GGML_MOE_OG_PROTO_VERSION, sizeof(ggml_moe_og_rec), sizeof(ggml_moe_og_ring),
                    sizeof(ggml_moe_og_exact_ext), GGML_MOE_OG_CTRL_BYTES_EXACT);
        } else {
            ring_dev = host_alias(main, og->ring, sizeof(ggml_moe_og_ring));
        }
        if (ring_dev == nullptr) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] off: the ring has no device address (or failed v2 protocol registration)\n", __func__);
            return nullptr;
        }
        og->ring_dev = (ggml_moe_og_ring *) ring_dev;
        LLAMA_LOG_WARN("%s: [ONEGRAPH] ring host %p, device %p (%s)\n", __func__, (void *) og->ring, ring_dev,
                ring_dev == (void *) og->ring ? "same address" : "mapped alias");
    }

    if (enable_exact_pf && mode_val == 1) {
        og->buf_exact_ext = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_exact_ext));
        if (og->buf_exact_ext && ggml_backend_buffer_get_type(og->buf_exact_ext) == host_buft) {
            auto * ext_host = (ggml_moe_og_exact_ext *) ggml_backend_buffer_get_base(og->buf_exact_ext);
            void * ext_dev  = host_alias(main, ext_host, sizeof(ggml_moe_og_exact_ext));
            if (ext_dev != nullptr) {
                memset(ext_host, 0, sizeof(ggml_moe_og_exact_ext));
                ext_host->proto_tag     = GGML_MOE_OG_PROTO_TAG_V2;
                og->exact_ext           = ext_host;
                og->ring->proto_tag     = GGML_MOE_OG_PROTO_TAG_V2;
                og->ring->exact_ext_ptr = (uint64_t) (uintptr_t) ext_dev;
                og->exact_pf_on = true;
                LLAMA_LOG_WARN("%s: [NANO-EXACT-PF] on: exact router-first overlapped miss copy (N=1, unified demand+prefetch, proj_pipe=%d, copy_blocks=%d, profile=%d, zero tail slots)\n",
                        __func__, llama_moe_og_exact_proj_enabled() ? 1 : 0, llama_moe_og_exact_blocks(),
                        llama_moe_og_exact_profile_enabled() ? 1 : 0);
            } else {
                ggml_backend_buffer_free(og->buf_exact_ext);
                og->buf_exact_ext = nullptr;
                if (og->v2_unbind && og->ring_dev) {
                    og->v2_unbind(og->ring_dev);
                }
                LLAMA_LOG_WARN("%s: [NANO-EXACT-PF] off: exact sidecar buffer has no device address\n", __func__);
            }
        } else {
            if (og->buf_exact_ext) {
                ggml_backend_buffer_free(og->buf_exact_ext);
                og->buf_exact_ext = nullptr;
            }
            if (og->v2_unbind && og->ring_dev) {
                og->v2_unbind(og->ring_dev);
            }
            LLAMA_LOG_WARN("%s: [NANO-EXACT-PF] off: no pinned host memory for exact sidecar\n", __func__);
        }
    }

    if (!og->exact_pf_on && pf_k > 0 && n_rows <= GGML_MOE_OG_PF_MAX_LAYERS) {
        og->buf_pf_ring = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_pf_ring));
        if (og->buf_pf_ring && ggml_backend_buffer_get_type(og->buf_pf_ring) == host_buft) {
            auto * pf_host = (ggml_moe_og_pf_ring *) ggml_backend_buffer_get_base(og->buf_pf_ring);
            void * pf_dev  = host_alias(main, pf_host, sizeof(ggml_moe_og_pf_ring));
            if (pf_dev != nullptr && og->pf_bind != nullptr) {
                og->pf_ring = pf_host;
                memset(og->pf_ring, 0, sizeof(ggml_moe_og_pf_ring));
                og->pf_k_val      = std::min<int32_t>(pf_k, GGML_MOE_OG_PF_MAX_K);
                og->pf_budget_val = pf_budget > 0 ? std::min<int32_t>(pf_budget, og->pf_k_val) : og->pf_k_val;
                og->pf_ring->k_pf     = og->pf_k_val;
                og->pf_ring->budget   = og->pf_budget_val;
                og->pf_ring->n_layers = n_rows;
                if (enable_idle_pf) {
                    og->pf_ring->idle_mode        = 1;
                    og->pf_ring->idle_chunk_bytes = (uint64_t) llama_moe_idle_prefetch_chunk_bytes();
                    LLAMA_LOG_WARN("%s: [IDLE-PF] on: idle-window preemptible staging prefetch (slots=%d sets=%d budget=%d k=%d chunk=%zu KiB)\n",
                            __func__, GGML_MOE_OG_PF_SETS * og->pf_budget_val, GGML_MOE_OG_PF_SETS,
                            og->pf_budget_val, og->pf_k_val, (size_t) (og->pf_ring->idle_chunk_bytes / 1024u));
                }
                og->ring->pf_ring_ptr = (uint64_t) (uintptr_t) pf_dev;
                og->pf_bind(og->ring_dev, og->pf_ring);
            } else {
                ggml_backend_buffer_free(og->buf_pf_ring);
                og->buf_pf_ring = nullptr;
                LLAMA_LOG_WARN("%s: [ONEGRAPH-PF] off: prefetch ring has no device address\n", __func__);
            }
        } else {
            if (og->buf_pf_ring) {
                ggml_backend_buffer_free(og->buf_pf_ring);
                og->buf_pf_ring = nullptr;
            }
            LLAMA_LOG_WARN("%s: [ONEGRAPH-PF] off: no pinned host memory for prefetch ring\n", __func__);
        }
    }

    if (enable_cpu_split && mode_val == 1) {
        og->buf_cs_ring = ggml_backend_buft_alloc_buffer(host_buft, sizeof(ggml_moe_og_cs_ring));
        if (og->buf_cs_ring && ggml_backend_buffer_get_type(og->buf_cs_ring) == host_buft) {
            auto * cs_host = (ggml_moe_og_cs_ring *) ggml_backend_buffer_get_base(og->buf_cs_ring);
            void * cs_dev  = host_alias(main, cs_host, sizeof(ggml_moe_og_cs_ring));
            if (cs_dev != nullptr) {
                memset(cs_host, 0, sizeof(ggml_moe_og_cs_ring));
                const char * ta = getenv("GGML_MOE_CPU_SPLIT_TIMEOUT_ABORT");
                cs_host->timeout_abort = (ta && atoi(ta) != 0) ? 1 : 0;
                cs_host->enabled       = 1;
                og->cs_ring            = cs_host;
                og->ring->cs_ring_ptr  = (uint64_t) (uintptr_t) cs_dev;
            } else {
                ggml_backend_buffer_free(og->buf_cs_ring);
                og->buf_cs_ring = nullptr;
                LLAMA_LOG_WARN("%s: [ONEGRAPH-CPU-SPLIT] off: sidecar ring has no device address\n", __func__);
            }
        } else {
            if (og->buf_cs_ring) {
                ggml_backend_buffer_free(og->buf_cs_ring);
                og->buf_cs_ring = nullptr;
            }
            LLAMA_LOG_WARN("%s: [ONEGRAPH-CPU-SPLIT] off: no pinned host memory for sidecar ring\n", __func__);
        }
    }

    const size_t n_dev_tensors = (og->pf_ring ? 4 : (og->exact_pf_on ? 3 : 2)) + (og->cs_ring ? 1 : 0);
    const int64_t ctrl_bytes = og->exact_pf_on ? GGML_MOE_OG_CTRL_BYTES_EXACT : GGML_MOE_OG_CTRL_BYTES;
    ggml_init_params params = { n_dev_tensors * ggml_tensor_overhead(), nullptr, true };
    og->ctx_dev = ggml_init(params);
    og->map  = ggml_new_tensor_2d(og->ctx_dev, GGML_TYPE_I32, n_expert, n_rows);
    og->ctrl = ggml_new_tensor_1d(og->ctx_dev, GGML_TYPE_I32, ctrl_bytes / 4);
    ggml_set_name(og->map,  "moe_og.map");
    ggml_set_name(og->ctrl, "moe_og.ctrl");
    if (og->exact_pf_on) {
        og->exact_stats_dev = ggml_new_tensor_1d(og->ctx_dev, GGML_TYPE_I8, (int64_t) sizeof(ggml_moe_og_exact_stats));
        ggml_set_name(og->exact_stats_dev, "moe_og.exact_stats");
    }
    if (og->pf_ring) {
        og->pf_tags  = ggml_new_tensor_1d(og->ctx_dev, GGML_TYPE_I64, (int64_t) GGML_MOE_OG_PF_MAX_LAYERS * GGML_MOE_OG_PF_MAX_K);
        og->pf_stamp = ggml_new_tensor_1d(og->ctx_dev, GGML_TYPE_I64, (int64_t) GGML_MOE_OG_PF_MAX_LAYERS);
        ggml_set_name(og->pf_tags,  "moe_og.pf_tags");
        ggml_set_name(og->pf_stamp, "moe_og.pf_stamp");
    }
    if (og->cs_ring) {
        og->cs_layer_seq = ggml_new_tensor_1d(og->ctx_dev, GGML_TYPE_I64, (int64_t) GGML_MOE_OG_PF_MAX_LAYERS);
        ggml_set_name(og->cs_layer_seq, "moe_og.cs_layer_seq");
    }
    og->buf_dev = ggml_backend_alloc_ctx_tensors_from_buft(og->ctx_dev, buft);
    if (!og->buf_dev) {
        LLAMA_LOG_WARN("%s: [ONEGRAPH] off: no device memory for the slot table\n", __func__);
        return nullptr;
    }
    ggml_backend_buffer_clear(og->buf_dev, 0);
    ggml_backend_buffer_set_usage(og->buf_dev, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    if (og->exact_pf_on && og->exact_stats_dev && og->exact_stats_dev->data) {
        // Should-Fix #3: stats live in GPU VRAM (zero per-layer PCIe traffic / system fences); read back once at teardown.
        og->ring->exact_stats_ptr = (uint64_t) (uintptr_t) og->exact_stats_dev->data;
    }
    if (og->pf_ring && og->pf_tags && og->pf_stamp) {
        ggml_moe_og_store_rel(&og->pf_ring->d_tags_ptr,  (uint64_t) (uintptr_t) og->pf_tags->data);
        ggml_moe_og_store_rel(&og->pf_ring->d_stamp_ptr, (uint64_t) (uintptr_t) og->pf_stamp->data);
    }
    if (og->cs_ring && og->cs_layer_seq && og->cs_layer_seq->data) {
        ggml_moe_og_store_rel(&og->cs_ring->d_layer_seq_ptr, (uint64_t) (uintptr_t) og->cs_layer_seq->data);
    }

    og->table.assign((size_t) n_expert*n_rows, 0);
    og->worker = std::thread([p = og.get()] { p->run(); });
    LLAMA_LOG_WARN("%s: [ONEGRAPH] on: decode lookups (<= 8 rows) on the GPU, misses copied by the GPU on the host worker's answer "
            "(%d rows x %d experts, timeout %d ms, %.0f MiB host experts page-locked)\n", __func__, n_rows, n_expert, og->timeout_ms,
            pinned_bytes/1048576.0);
    return og.release();
}

llama_moe_og::~llama_moe_og() {
    if (main_backend) {
        ggml_backend_synchronize(main_backend);
        if (exact_sync) {
            exact_sync(main_backend);
        }
    }
    if (exact_stats_dev != nullptr && exact_stats_dev->data != nullptr && buf_dev != nullptr) {
        ggml_moe_og_exact_stats st = {};
        ggml_backend_tensor_get(exact_stats_dev, &st, 0, sizeof(st));
        llama_moe_og_exact_log_summary(&st);
    }
    if (pf_ring) {
        ggml_moe_og_store_rel(&pf_ring->enabled, 0);
        if (ggml_moe_og_load_acq(&pf_ring->worker_started) != 0) {
            ggml_moe_og_store_rel(&pf_ring->stop_req, 1);
            const int64_t t0 = og_now_us();
            while (!ggml_moe_og_load_acq(&pf_ring->stopped)) {
                if (og_now_us() - t0 > 15000000) {
                    GGML_ABORT("[ONEGRAPH-PF] prefetch worker did not stop before teardown");
                }
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
        if (pf_ring->stat_submitted > 0 || pf_ring->stat_hits > 0 || pf_ring->stat_copied_experts > 0) {
            const uint64_t total_miss = pf_ring->stat_hits + pf_ring->stat_demand_misses;
            LLAMA_LOG_WARN("llama_moe_og: [ONEGRAPH-PF] submitted=%llu copied_experts=%llu (%.1f MiB) aborted_late=%llu "
                    "pf_hits=%llu/%llu (%.1f%% of cold misses) errors=%llu\n",
                    (unsigned long long) pf_ring->stat_submitted,
                    (unsigned long long) pf_ring->stat_copied_experts,
                    (double) pf_ring->stat_copied_bytes / 1048576.0,
                    (unsigned long long) pf_ring->stat_aborted_late,
                    (unsigned long long) pf_ring->stat_hits,
                    (unsigned long long) total_miss,
                    total_miss ? 100.0 * (double) pf_ring->stat_hits / (double) total_miss : 0.0,
                    (unsigned long long) pf_ring->stat_errors);
        }
    }
    if (pf_bind && ring_dev) {
        pf_bind(ring_dev, nullptr);
    }
    if (v2_unbind && ring_dev) {
        v2_unbind(ring_dev);
    }
    if (worker.joinable()) {
        stop = true;
        cv.notify_all();
        worker.join();
    }
    llama_moe_og_verify_log_summary(verify_stats);
    if (n_records.load() > 0) {
        const uint64_t n_skip_drop = ring ? ggml_moe_og_load_acq(&ring->n_skip_dropped) : 0;
        LLAMA_LOG_INFO("llama_moe_og: [ONEGRAPH] %llu lookups served, %llu released a waiting GPU, %llu reader lags, %llu of %llu routes masked (cross-bucket, prefetch, or skip), %llu dropped by OG skip\n",
                (unsigned long long) n_records.load(), (unsigned long long) n_waits.load(), (unsigned long long) n_lag.load(),
                (unsigned long long) n_masked, (unsigned long long) n_routes,
                (unsigned long long) n_skip_drop);
    }
    for (void * p : pinned) {
        unpin(p);
    }
    if (pf_remap != nullptr) {
        pf_log_counters("final");
    }
    if (buf_remap)     { ggml_backend_buffer_free(buf_remap); }
    if (ctx_remap)     { ggml_free(ctx_remap); }
    if (buf_dev)       { ggml_backend_buffer_free(buf_dev); }
    if (buf_pf_ring)   { ggml_backend_buffer_free(buf_pf_ring); }
    if (buf_exact_ext) { ggml_backend_buffer_free(buf_exact_ext); }
    if (buf_cs_ring)   { ggml_backend_buffer_free(buf_cs_ring); }
    if (buf_ring)      { ggml_backend_buffer_free(buf_ring); }
    if (ctx_dev)       { ggml_free(ctx_dev); }
}

ggml_tensor * llama_moe_og::slots(ggml_context * ctx, ggml_tensor * ids, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used,
        ggml_tensor * x_latent) const {
    ggml_tensor * node = ggml_moe_og_slots(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms);
    if (node && x_latent && cs_ring) {
        node->src[4] = x_latent;
        node->src[5] = cs_layer_seq;
    }
    return node;
}

ggml_tensor * llama_moe_og::cpu_join(ggml_context * ctx, ggml_tensor * experts, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used) const {
    if (!cs_ring || !cs_layer_seq || !ring_dev || !experts || experts->type != GGML_TYPE_F32 || !ggml_is_contiguous(experts)) {
        return nullptr;
    }
    ggml_tensor * node = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, experts->ne[0], experts->ne[1], experts->ne[2]);
    int32_t op_p[8] = { row, layer, n_slots, n_used, timeout_ms, GGML_MOE_OG_MODE_CPU_JOIN, 0, 0 };
    const int64_t ring_i = (int64_t) (intptr_t) ring_dev;
    memcpy(op_p + 6, &ring_i, sizeof(ring_i));
    memcpy(node->op_params, op_p, sizeof(op_p));
    node->op     = GGML_OP_MOE_OG_SLOTS;
    node->src[0] = experts;
    node->src[1] = map;
    node->src[2] = ctrl;
    node->src[3] = cs_layer_seq;
    return node;
}

ggml_tensor * llama_moe_og::exact_begin(ggml_context * ctx, ggml_tensor * ids, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used,
        ggml_tensor * down_bank, ggml_tensor * up_bank, ggml_tensor * gate_bank, bool proj_pipe) const {
    if (!exact_pf_active()) {
        return nullptr;
    }
    return llama_moe_og_exact_build_begin(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms,
            down_bank, up_bank, gate_bank, proj_pipe);
}

ggml_tensor * llama_moe_og::exact_wait(ggml_context * ctx, ggml_tensor * begin_slots, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, ggml_tensor * ids_keep) const {
    if (!exact_pf_active()) {
        return nullptr;
    }
    return llama_moe_og_exact_build_wait(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, ids_keep);
}

ggml_tensor * llama_moe_og::exact_wait_up(ggml_context * ctx, ggml_tensor * begin_slots, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, ggml_tensor * ids_keep) const {
    if (!exact_pf_active()) {
        return nullptr;
    }
    return llama_moe_og_exact_build_wait_up(ctx, begin_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, ids_keep);
}

ggml_tensor * llama_moe_og::exact_wait_down(ggml_context * ctx, ggml_tensor * up_slots, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used) const {
    if (!exact_pf_active()) {
        return nullptr;
    }
    return llama_moe_og_exact_build_wait_down(ctx, up_slots, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms);
}

void llama_moe_og::set_verify_serve(int32_t n_vstage, verify_serve_fn fn) {
    std::lock_guard<std::mutex> lock(mu);
    vstage_slots = n_vstage > 0 ? n_vstage : 0;
    verify_serve = std::move(fn);
    if (exact_ext != nullptr) {
        exact_ext->vstage_slots = (uint64_t) vstage_slots;
    }
}

void llama_moe_og::set_ram_src_resolver(ram_src_fn fn) {
    std::lock_guard<std::mutex> lock(mu);
    ram_src_resolver = std::move(fn);
}

void llama_moe_og::set_layer_geoms(std::vector<llama_moe_og_layer_geom> geoms, bool lock_mu) {
    for (auto & lg : geoms) {
        for (int32_t p = 0; p < lg.n_proj && p < LLAMA_MOE_OG_EXACT_MAX_BANKS; ++p) {
            auto & pr = lg.proj[p];
            if (pr.ram_tier) {
                pr.host_base          = 0ULL;
                pr.host_alias_invalid = false;
                continue;
            }
            if (pr.host_base != 0ULL && pr.host_stride > 0ULL && pr.host_bytes > 0ULL) {
                void * dev_h = map_alias(pr.host_base, pr.host_bytes);
                if (dev_h != nullptr) {
                    pr.host_base          = (uint64_t) (uintptr_t) dev_h;
                    pr.host_alias_invalid = false;
                } else {
                    pr.host_base          = 0ULL;
                    pr.host_alias_invalid = true; // Blocker #2: fail closed, never silently skip source check
                }
            } else {
                pr.host_base          = 0ULL;
                pr.host_alias_invalid = true;
            }
        }
    }
    auto publish_meta = [&]() {
        layer_geoms = std::move(geoms);
        if (exact_ext != nullptr) {
            memset(exact_ext->layers, 0, sizeof(exact_ext->layers));
            const size_t n_lim = std::min<size_t>(layer_geoms.size(), GGML_MOE_OG_PF_MAX_LAYERS);
            for (size_t il = 0; il < n_lim; ++il) {
                const llama_moe_og_layer_geom & lg = layer_geoms[il];
                if (lg.n_proj <= 0) {
                    continue;
                }
                ggml_moe_og_exact_layer_meta & dm = exact_ext->layers[il];
                dm.group_row_mask[0] = lg.group_row_mask[0];
                dm.group_row_mask[1] = lg.group_row_mask[1];
                int32_t next_non_down = 1;
                for (int32_t p = 0; p < lg.n_proj && p < LLAMA_MOE_OG_EXACT_MAX_BANKS; ++p) {
                    const llama_moe_og_proj_geom & pr = lg.proj[p];
                    int32_t k = pr.bank_slot_idx;
                    if (k < 0 || k >= 3) {
                        if (pr.is_down && dm.src_mode[0] == GGML_MOE_OG_EXACT_SRC_NONE) {
                            k = 0;
                        } else if (next_non_down < 3) {
                            k = next_non_down++;
                        } else {
                            continue;
                        }
                    }
                    if (pr.ram_tier) {
                        dm.host_base[k]   = 0ULL;
                        dm.host_stride[k] = 0ULL;
                        dm.src_mode[k]    = GGML_MOE_OG_EXACT_SRC_RAM;
                    } else if (!pr.host_alias_invalid && pr.host_base != 0ULL && pr.host_stride != 0ULL) {
                        dm.host_base[k]   = pr.host_base;
                        dm.host_stride[k] = pr.host_stride;
                        dm.src_mode[k]    = GGML_MOE_OG_EXACT_SRC_DIRECT;
                    } else {
                        dm.host_base[k]   = 0ULL;
                        dm.host_stride[k] = 0ULL;
                        dm.src_mode[k]    = GGML_MOE_OG_EXACT_SRC_NONE;
                    }
                }
            }
        }
    };
    if (lock_mu) {
        std::lock_guard<std::mutex> lock(mu);
        publish_meta();
    } else {
        publish_meta();
    }
}

void llama_moe_og::record_verify_commit(uint64_t rounds, uint64_t accepted_rows, uint64_t rejected_rows,
                                        uint64_t reconciled_slots, uint64_t reconciled_bytes) {
    // Caller already holds mu via og_hold(...).
    verify_stats.committed_rounds += rounds;
    verify_stats.committed_rows   += accepted_rows;
    verify_stats.rejected_rows    += rejected_rows;
    verify_stats.reconciled_slots += reconciled_slots;
    verify_stats.reconciled_bytes += reconciled_bytes;
}

void llama_moe_og::record_verify_unsupported(int32_t reason) {
    std::lock_guard<std::mutex> lock(mu);
    if (reason == LLAMA_MOE_VR_WIDTH) {
        verify_stats.unsupported_width++;
    } else if (reason == LLAMA_MOE_VR_VSTAGE) {
        verify_stats.unsupported_vstage++;
    } else if (reason == LLAMA_MOE_VR_GRAPH) {
        verify_stats.unsupported_graph++;
    } else if (reason != LLAMA_MOE_VR_NONE) {
        verify_stats.unsupported_other++;
    }
}

bool llama_moe_og::get_exact_stats(ggml_moe_og_exact_stats & out) const {
    if (exact_stats_dev == nullptr || exact_stats_dev->data == nullptr || buf_dev == nullptr) {
        return false;
    }
    if (main_backend != nullptr) {
        ggml_backend_synchronize(main_backend);
        if (exact_sync) {
            exact_sync(main_backend);
        }
    }
    memset(&out, 0, sizeof(out));
    ggml_backend_tensor_get(exact_stats_dev, &out, 0, sizeof(out));
    return true;
}

llama_moe_og_verify_stats llama_moe_og::get_verify_stats() {
    std::lock_guard<std::mutex> lock(mu);
    return verify_stats;
}

ggml_tensor * llama_moe_og::exact_verify(ggml_context * ctx, ggml_tensor * ids, int32_t row, int32_t layer, int32_t n_slots, int32_t n_used, int32_t n_guaranteed,
        ggml_tensor * down_bank, ggml_tensor * up_bank, ggml_tensor * gate_bank,
        int32_t n_skip_prefix, bool is_replay) const {
    if (!exact_verify_active()) {
        return nullptr;
    }
    return llama_moe_og_exact_build_verify(ctx, ids, map, ctrl, ring_dev, row, layer, n_slots, n_used, timeout_ms, n_guaranteed,
            down_bank, up_bank, gate_bank, n_skip_prefix, is_replay);
}

ggml_tensor * llama_moe_og::prefetch(ggml_context * ctx, ggml_tensor * pred_ids, int32_t tgt_row, int32_t tgt_layer, int32_t n_slots) const {
    if (!pf_ring || !ring_dev || pf_k_val <= 0 || !pred_ids || !ggml_is_contiguous(pred_ids) ||
            tgt_row < 0 || tgt_row >= n_rows || tgt_layer < 0 || tgt_layer >= n_rows || tgt_layer >= GGML_MOE_OG_PF_MAX_LAYERS || n_slots <= 0) {
        return nullptr;
    }
    // PFPRIOR: a row of a split hot/cold bank takes router scores (n_route wide) through the remap table only
    const bool row_remap = tgt_row < (int32_t) pf_needs_remap.size() && pf_needs_remap[tgt_row] != 0;
    const bool use_remap = row_remap && pf_remap != nullptr && pred_ids->type == GGML_TYPE_F32 && pred_ids->ne[0] == pf_remap->ne[0];
    if (row_remap && !use_remap) {
        return nullptr;
    }
    const bool is_f32_scores = pred_ids->type == GGML_TYPE_F32 &&
            map->ne[0] <= INT16_MAX + 1 && pred_ids->ne[0] > 0 && (use_remap || pred_ids->ne[0] == map->ne[0]) && pred_ids->ne[0] <= 512 && pred_ids->ne[1] >= 1 && pred_ids->ne[1] <= 8 &&
            pred_ids->ne[2] == 1 && pred_ids->ne[3] == 1;
    const bool is_i32_ids = !row_remap && pred_ids->type == GGML_TYPE_I32 && ggml_nelements(pred_ids) <= GGML_MOE_OG_MAX_IDS;
    if (!is_f32_scores && !is_i32_ids) {
        return nullptr;
    }
    ggml_tensor * node = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    int32_t op_p[8] = { tgt_row, tgt_layer, n_slots, pf_k_val, timeout_ms, 1, 0, 0 };
    const int64_t ring_i = (int64_t) (intptr_t) ring_dev;
    memcpy(op_p + 6, &ring_i, sizeof(ring_i));
    memcpy(node->op_params, op_p, sizeof(op_p));
    node->op     = GGML_OP_MOE_OG_SLOTS;
    node->src[0] = pred_ids;
    node->src[1] = map;
    node->src[2] = ctrl;
    node->src[3] = use_remap ? pf_remap : nullptr;
    return node;
}

bool llama_moe_og::set_pf_remap(ggml_backend_buffer_type_t buft, int32_t n_route, const std::vector<int32_t> & table,
        const std::vector<uint8_t> & needs_remap) {
    if (!pf_ring || pf_remap != nullptr || n_route <= 0 || n_route > 512 || (int64_t) table.size() != (int64_t) n_route * n_rows ||
            (int32_t) needs_remap.size() != n_rows) {
        return false;
    }
    // A mixed model can have a full-width map even on a split row. Never fall back to router ids if upload fails.
    pf_needs_remap = needs_remap;
    for (int32_t v : table) {
        if (v < -1 || v >= n_expert) {
            LLAMA_LOG_WARN("llama_moe_og: [PFPRIOR] remap table has an id out of range (%d, bank map %d wide): prefetch stays off on split banks\n",
                    v, n_expert);
            return false;
        }
    }
    ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
    ctx_remap = ggml_init(params);
    if (!ctx_remap) {
        return false;
    }
    ggml_tensor * t = ggml_new_tensor_2d(ctx_remap, GGML_TYPE_I32, n_route, n_rows);
    ggml_set_name(t, "moe_og.pf_remap");
    buf_remap = ggml_backend_alloc_ctx_tensors_from_buft(ctx_remap, buft);
    if (!buf_remap) {
        ggml_free(ctx_remap);
        ctx_remap = nullptr;
        return false;
    }
    ggml_backend_buffer_set_usage(buf_remap, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(t, table.data(), 0, ggml_nbytes(t));
    pf_remap = t;
    return true;
}

void llama_moe_og::pf_log_counters(const char * where) const {
    if (!pf_ring) {
        return;
    }
    const uint64_t sub    = ggml_moe_og_load_acq(&pf_ring->last);
    const uint64_t polled = ggml_moe_og_load_acq(&pf_ring->stat_submitted);
    const uint64_t copied = ggml_moe_og_load_acq(&pf_ring->stat_copied_experts);
    const uint64_t used   = ggml_moe_og_load_acq(&pf_ring->stat_used_copies);
    const uint64_t hits   = ggml_moe_og_load_acq(&pf_ring->stat_hits);
    const uint64_t dmiss  = ggml_moe_og_load_acq(&pf_ring->stat_demand_misses);
    const uint64_t late   = ggml_moe_og_load_acq(&pf_ring->stat_aborted_late);
    const uint64_t bytes  = ggml_moe_og_load_acq(&pf_ring->stat_copied_bytes);
    const uint64_t errors = ggml_moe_og_load_acq(&pf_ring->stat_errors);
    LLAMA_LOG_WARN("llama_moe_og: [PFPRIOR] %s: prefetch submitted=%llu polled=%llu copied_experts=%llu (%.1f MiB) pf_hits=%llu "
            "demand_misses=%llu (hits %.1f%% of non-resident routes) used_copies=%llu wasted_copies=%llu aborted_late=%llu errors=%llu\n", where,
            (unsigned long long) sub, (unsigned long long) polled, (unsigned long long) copied, (double) bytes / 1048576.0,
            (unsigned long long) hits, (unsigned long long) dmiss, hits + dmiss ? 100.0 * (double) hits / (double) (hits + dmiss) : 0.0,
            (unsigned long long) used, (unsigned long long) (copied > used ? copied - used : 0), (unsigned long long) late, (unsigned long long) errors);
    if (ggml_moe_og_load_acq(&pf_ring->idle_mode) != 0) {
        const uint64_t issued         = ggml_moe_og_load_acq(&pf_ring->stat_idle_issued);
        const uint64_t taken          = used;
        const uint64_t wasted         = issued > taken ? issued - taken : 0;
        const uint64_t preempted      = ggml_moe_og_load_acq(&pf_ring->stat_idle_preempted);
        const uint64_t chunks         = ggml_moe_og_load_acq(&pf_ring->stat_idle_chunks);
        const uint64_t aborted_chunks = ggml_moe_og_load_acq(&pf_ring->stat_idle_aborted_chunks);
        LLAMA_LOG_WARN("llama_moe_og: [IDLE-PF] %s: issued=%llu taken=%llu wasted=%llu preempted=%llu "
                "(chunks=%llu aborted=%llu copied=%.1f MiB hit=%.1f%% errors=%llu)\n",
                where,
                (unsigned long long) issued,
                (unsigned long long) taken,
                (unsigned long long) wasted,
                (unsigned long long) preempted,
                (unsigned long long) chunks,
                (unsigned long long) aborted_chunks,
                (double) bytes / 1048576.0,
                issued ? 100.0 * (double) taken / (double) issued : 0.0,
                (unsigned long long) errors);
    }
}

void llama_moe_og::pf_pause() {
    if (!pf_ring) {
        return;
    }
    ggml_moe_og_store_rel(&pf_ring->enabled, 0);
    if (ggml_moe_og_load_acq(&pf_ring->worker_started) == 0 || ggml_moe_og_load_acq(&pf_ring->stopped) != 0) {
        return;
    }
    ggml_moe_og_store_rel(&pf_ring->pause_req, 1);
    const int64_t t0 = og_now_us();
    while (!ggml_moe_og_load_acq(&pf_ring->paused) && !ggml_moe_og_load_acq(&pf_ring->stopped)) {
        if (og_now_us() - t0 > 15000000) {
            GGML_ABORT("[ONEGRAPH-PF] prefetch worker did not pause before bank transition");
        }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}

void llama_moe_og::pf_set_layers(const std::vector<ggml_moe_og_pf_layer> & layers, bool enable) {
    if (!pf_ring) {
        return;
    }
    pf_pause();
    const int32_t n = std::min<int32_t>((int32_t) layers.size(), GGML_MOE_OG_PF_MAX_LAYERS);
    memset(pf_ring->layers, 0, sizeof(pf_ring->layers));
    for (int32_t i = 0; i < n; ++i) {
        pf_ring->layers[i] = layers[i];
    }
    pf_ring->n_layers = n;
    const bool stopped = ggml_moe_og_load_acq(&pf_ring->stopped) != 0;
    ggml_moe_og_store_rel(&pf_ring->enabled, (enable && !stopped) ? 1 : 0);
    if (ggml_moe_og_load_acq(&pf_ring->worker_started) != 0 && !stopped) {
        ggml_moe_og_store_rel(&pf_ring->pause_req, 0);
        const int64_t t0 = og_now_us();
        while (ggml_moe_og_load_acq(&pf_ring->paused) && !ggml_moe_og_load_acq(&pf_ring->stopped)) {
            if (og_now_us() - t0 > 15000000) {
                GGML_ABORT("[ONEGRAPH-PF] prefetch worker did not resume");
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }
}

void llama_moe_og::report_error(uint64_t err) {
        ggml_backend_synchronize(main_backend);
        if (exact_sync) {
            exact_sync(main_backend);
        }
        uint64_t ctrl_w[3] = {};
        if (ctrl) {
            ggml_backend_tensor_get(ctrl, ctrl_w, 0, sizeof(ctrl_w));
        }
        std::vector<int32_t> gpu_map((size_t) n_expert * n_rows, 0);
        std::vector<int32_t> lru_snap((size_t) n_expert * n_rows, 0);
        if (map && ggml_nbytes(map) == gpu_map.size() * sizeof(int32_t)) {
            ggml_backend_tensor_get(map, gpu_map.data(), 0, ggml_nbytes(map));
        }
        std::unique_lock<std::mutex> lock(mu, std::try_to_lock);
        const bool have_lock = lock.owns_lock();
        if (have_lock) {
            snapshot(lru_snap.data());
        }
        size_t diff_gpu_tbl = 0, diff_gpu_lru = 0, diff_tbl_lru = 0;
        int32_t first_idx = -1;
        for (size_t i = 0; have_lock && i < table.size(); ++i) {
            const bool a = gpu_map[i] != table[i];
            const bool b = gpu_map[i] != lru_snap[i];
            const bool c = table[i]   != lru_snap[i];
            diff_gpu_tbl += a ? 1 : 0;
            diff_gpu_lru += b ? 1 : 0;
            diff_tbl_lru += c ? 1 : 0;
            if (first_idx < 0 && (a || b || c)) {
                first_idx = (int32_t) i;
            }
        }
        const volatile ggml_moe_og_rec & rrec = ring->rec[err % GGML_MOE_OG_RING];
        const bool host_orig = have_lock && diag.seq == err;
        const int32_t row = host_orig ? diag.row : rrec.row;
        const int32_t n_ids = host_orig ? diag.n_ids : rrec.n_ids;
        const int32_t layer = host_orig ? diag.layer : rrec.layer;
        const int32_t n_slots = host_orig ? diag.n_slots : rrec.n_slots;
        std::string id_str;
        for (int32_t i = 0; i < std::min<int32_t>(n_ids, 16); ++i) {
            const int32_t e = host_orig ? diag.ids[i] : rrec.ids[i];
            const size_t idx = (row >= 0 && row < n_rows && e >= 0 && e < n_expert) ? (size_t) row * n_expert + e : 0;
            char buf[96];
            if (row >= 0 && row < n_rows && e >= 0 && e < n_expert) {
                snprintf(buf, sizeof(buf), "%s%d(g=%d,t=%d,l=%d,pre=%d)", i ? "," : "", e,
                        gpu_map[idx], have_lock ? table[idx] : -1, have_lock ? lru_snap[idx] : -1,
                        host_orig ? diag.table_slots[i] : -1);
            } else {
                snprintf(buf, sizeof(buf), "%s%d(oob)", i ? "," : "", e);
            }
            id_str += buf;
        }
        LLAMA_LOG_ERROR("[ONEGRAPH-FORENSIC] err=%llu origin=%s lock=%d reason=0x%x layer=%d row=%d n_slots=%d n_ids=%d need=%d changed=%d "
                "copies=%zu raw_upd=%zu upd=%zu bad_kv=(%d,%d) snap_diffs=%zu | last=%llu processed=%llu ctrl=(%llu,%llu,%llu) rec_seq=%llu done=%llu | "
                "diffs(gpu!=tbl=%zu gpu!=lru=%zu tbl!=lru=%zu first=%d[%d,%d,%d]) | ids=[%s]\n",
                (unsigned long long) err, host_orig ? "host" : "gpu-timeout-or-other", (int) have_lock,
                have_lock ? diag.reason : -1,
                layer, row, n_slots, n_ids, host_orig ? diag.need : rrec.need, have_lock ? diag.changed : -1,
                have_lock ? diag.n_copies : 0, have_lock ? diag.n_raw_upd : 0, have_lock ? diag.n_upd : 0,
                have_lock ? diag.bad_k : -1, have_lock ? diag.bad_v : 0, have_lock ? diag.snap_diffs : 0,
                (unsigned long long) ggml_moe_og_load_acq(&ring->last),
                (unsigned long long) processed.load(std::memory_order_acquire),
                (unsigned long long) ctrl_w[0], (unsigned long long) ctrl_w[1], (unsigned long long) ctrl_w[2],
                (unsigned long long) rrec.seq, (unsigned long long) rrec.done,
                diff_gpu_tbl, diff_gpu_lru, diff_tbl_lru, first_idx,
                first_idx >= 0 ? gpu_map[first_idx] : -1,
                (have_lock && first_idx >= 0) ? table[first_idx] : -1,
                (have_lock && first_idx >= 0) ? lru_snap[first_idx] : -1,
                id_str.c_str());
        GGML_ABORT("[ONEGRAPH] lookup %llu was not served in time (or broke the protocol): results of that step are invalid",
                (unsigned long long) err);
}

// the result boundary of a submitted graph: a lookup that timed out let the GPU go on with slot 0 for an unresolved expert, so the
// logits / tokens of that step are invalid; check the sticky error before they are exposed (one load, no per-layer sync)
void llama_moe_og::check_result() {
    if (!ring) {
        return;
    }
    // S2: the GPU finishing does not mean the host worker has consumed every published record (all-hit records let the GPU go on):
    // wait for the worker's watermark first, so a protocol error it detects is in ring->error before it is read (no backend sync here)
    {
        const int64_t t0 = og_now_us();
        const uint64_t target = ggml_moe_og_load_acq(&ring->last); // R4: the records published up to now, not a moving target
        while (processed.load(std::memory_order_acquire) < target) {
            if (ggml_moe_og_load_acq(&ring->error) != 0) {
                break; // an error is already published: report it now
            }
            active_until_us = og_now_us() + 20000;
            cv.notify_one();
            if (og_now_us() - t0 > (int64_t) timeout_ms*1000) {
                GGML_ABORT("[ONEGRAPH] host worker stalled at a result boundary");
            }
            std::this_thread::yield();
        }
    }
    const uint64_t err = ggml_moe_og_load_acq(&ring->error);
    if (err != 0) {
        report_error(err);
    }
    // Graph reservation alone does not prove that a remapped submit executed.
    if (pf_remap && !pf_remap_logged.load() && ggml_moe_og_load_acq(&pf_ring->stat_remapped) && !pf_remap_logged.exchange(true)) {
        LLAMA_LOG_WARN("llama_moe_og: [PFPRIOR] prefetch ENGAGED on split hot/cold banks: router scores %lld wide -> bank map %lld wide (k=%d)\n",
                (long long) pf_remap->ne[0], (long long) map->ne[0], pf_k_val);
    }
}

void llama_moe_og::prepare() {
    if (!ring) {
        return;
    }
    const uint64_t err = ggml_moe_og_load_acq(&ring->error);
    if (err != 0) {
        report_error(err);
    }
    if (dirty.exchange(false)) {
        // no lookup of this context runs now (the maps changed on the regular path or at a resize/resume, which
        // quiesce first)
        std::lock_guard<std::mutex> lock(mu);
        snapshot(table.data());
        ggml_backend_tensor_set(map, table.data(), 0, ggml_nbytes(map));
    }
    active_until_us = og_now_us() + 20000;
    cv.notify_one();
}

void llama_moe_og::quiesce() {
    if (!ring) {
        return;
    }
    ggml_backend_synchronize(main_backend);
    if (exact_sync) {
        exact_sync(main_backend);
    }
    const int64_t t0 = og_now_us();
    while (processed.load(std::memory_order_acquire) < ggml_moe_og_load_acq(&ring->last)) {
        active_until_us = og_now_us() + 20000;
        cv.notify_one();
        if (og_now_us() - t0 > (int64_t) timeout_ms*1000) {
            GGML_ABORT("[ONEGRAPH] host worker stalled");
        }
        std::this_thread::yield();
    }
}

void * llama_moe_og::map_alias(uint64_t src, uint64_t bytes) const {
    const uintptr_t s = (uintptr_t) src;
    const auto it = std::upper_bound(aliases.begin(), aliases.end(), s,
            [](uintptr_t v, const og_alias & a) { return v < a.host_begin; });
    if (it == aliases.begin()) {
        return nullptr;
    }
    const og_alias & a = *std::prev(it);
    if (s < a.host_begin || s >= a.host_end || bytes > a.host_end - s) {
        return nullptr;
    }
    return (void *) (a.dev_begin + (s - a.host_begin));
}

void llama_moe_og::run() {
    static const bool check_table_env = [] {
        const char * e = getenv("LLAMA_MOE_ONEGRAPH_CHECK");
        return e != nullptr && atoi(e) != 0;
    }();
    static const uint64_t fault_stall_seq = [] {
        const char * e = getenv("LLAMA_MOE_ONEGRAPH_FAULT_STALL");
        if (!e || !e[0]) { return 0ull; }
        char * end = nullptr;
        const unsigned long long v = strtoull(e, &end, 10);
        return (end != e && *end == '\0' && e[0] != '-') ? (uint64_t) v : 0ull; // a complete positive decimal only
    }();
    uint64_t next = 1;
    uint32_t idle_spins = 0;
    ggml_moe_og_rec rec = {};
    ggml_moe_og_rec_ext rec_ext = {};
    while (!stop.load(std::memory_order_relaxed)) {
        const uint64_t s = ggml_moe_og_poll_ext(ring, exact_ext, next, &rec, &rec_ext);
        if (s != 0) {
            idle_spins = 0;
            if (s != next) {
                n_lag++;
            }
            ggml_moe_og_rec     * out     = &ring->rec[s % GGML_MOE_OG_RING];
            ggml_moe_og_rec_ext * out_ext = exact_ext != nullptr ? &exact_ext->rec[s % GGML_MOE_OG_RING] : nullptr;
            int changed = 0;
            bool bad = false;
            int32_t has_out_slots = 0;
            int32_t out_slots_buf[GGML_MOE_OG_MAX_IDS] = {};
            const int32_t n_id_save = std::max<int32_t>(0, std::min<int32_t>(rec.n_ids, GGML_MOE_OG_RECORD_IDS));
            {
                std::lock_guard<std::mutex> lock(mu);
                ++n_visits;
                n_routes += (uint64_t) n_id_save;
                for (int32_t i = 0; i < n_id_save; ++i) {
                    n_masked += rec.ids[i] < 0 ? 1 : 0;
                }
                copies.clear();
                raw_upd.clear();
                int32_t pre_slots[GGML_MOE_OG_RECORD_IDS] = {};
                const bool have_row = rec.row >= 0 && rec.row < n_rows;
                for (int32_t i = 0; i < n_id_save; ++i) {
                    const int32_t e = rec.ids[i];
                    pre_slots[i] = (have_row && e >= 0 && e < n_expert) ? table[(size_t) rec.row * n_expert + e] : -1;
                }
                if ((rec_ext.flags & GGML_MOE_OG_REC_VERIFY) != 0 && verify_serve) {
                    cur_serve_exact = false;
                    const bool rec_is_replay = (rec_ext.flags & GGML_MOE_OG_REC_REPLAY) != 0;
                    changed = verify_serve(rec, rec_ext.n_guaranteed, rec_ext.n_skip_prefix, rec_is_replay,
                            copies, raw_upd, out_slots_buf, has_out_slots, &verify_stats);
                } else {
                    cur_serve_exact = exact_pf_on && ((rec_ext.flags & GGML_MOE_OG_REC_EXACT) != 0);
                    ggml_moe_og_cs_slot * cs_slot = (cs_ring != nullptr && rec.need != 0 && !cur_serve_exact)
                        ? &cs_ring->slot[s % GGML_MOE_OG_CS_RING] : nullptr;
                    changed = serve(rec, copies, raw_upd, cs_slot);
                    cur_serve_exact = false;
                }
                upd.clear();
                int32_t reason = 0;
                int32_t bad_k = -1, bad_v = 0;
                bool mapped = true;
                for (auto & c : copies) {
                    if (c.src == 0 || c.dst == 0 || c.bytes == 0) {
                        LLAMA_LOG_ERROR("%s: [ONEGRAPH] invalid copy source\n", __func__);
                        copies.clear();
                        mapped = false;
                        break;
                    }
                    void * dev = map_alias(c.src, c.bytes);
                    if (dev == nullptr) {
                        LLAMA_LOG_ERROR("%s: [ONEGRAPH] copy source %p (%llu bytes) is not in a pinned expert range\n", __func__,
                                (const void *) (uintptr_t) c.src, (unsigned long long) c.bytes);
                        copies.clear();
                        mapped = false;
                        break;
                    }
                    c.src = (uint64_t) (uintptr_t) dev;
                }
                if (!mapped) {
                    bad = true;
                    reason |= 32;
                }
                if (changed && !rec.need) {
                    bad = true;
                    reason |= 2;
                }
                const bool exact_record = exact_pf_on && (rec_ext.flags & (GGML_MOE_OG_REC_EXACT | GGML_MOE_OG_REC_VERIFY));
                if (!bad && exact_record) {
                    const bool is_verify = (rec_ext.flags & GGML_MOE_OG_REC_VERIFY) != 0;
                    const llama_moe_og_layer_geom * lg_ptr =
                            (rec.layer >= 0 && rec.layer < (int32_t) layer_geoms.size() && layer_geoms[rec.layer].n_proj > 0)
                            ? &layer_geoms[rec.layer] : nullptr;
                    llama_moe_og_expected_fill ram_fills[GGML_MOE_OG_MAX_IDS];
                    int32_t n_ram_fills = 0;
                    if (rec.need && lg_ptr != nullptr && have_row) {
                        bool any_ram = false;
                        for (int32_t p = 0; p < lg_ptr->n_proj; ++p) {
                            if (lg_ptr->proj[p].ram_tier) { any_ram = true; break; }
                        }
                        if (any_ram) {
                            for (int32_t i = 0; i < n_id_save && !bad; ++i) {
                                const int32_t e = rec.ids[i];
                                if (e < 0 || e >= n_expert || pre_slots[i] < 0 || pre_slots[i] < rec.n_slots) {
                                    continue;
                                }
                                bool dup_e = false;
                                for (int32_t j = 0; j < n_ram_fills; ++j) {
                                    if (ram_fills[j].expert == e) { dup_e = true; break; }
                                }
                                if (dup_e) { continue; }
                                int32_t dst_s = -1;
                                if (is_verify && has_out_slots) {
                                    dst_s = i < GGML_MOE_OG_MAX_IDS ? out_slots_buf[i] : -1;
                                } else {
                                    const int32_t my_key = rec.row * n_expert + e;
                                    for (const auto & u : raw_upd) {
                                        if (u.first == my_key) { dst_s = u.second; break; }
                                    }
                                }
                                llama_moe_og_expected_fill rf;
                                rf.expert = e;
                                rf.slot   = dst_s;
                                for (int32_t p = 0; p < lg_ptr->n_proj; ++p) {
                                    if (!lg_ptr->proj[p].ram_tier) { continue; }
                                    if (!ram_src_resolver) {
                                        bad = true; reason |= 128; break;
                                    }
                                    const void * hsrc = ram_src_resolver(rec.layer, p, e, (size_t) lg_ptr->proj[p].bank_stride);
                                    void * dsrc = hsrc ? map_alias((uint64_t) (uintptr_t) hsrc, lg_ptr->proj[p].bank_stride) : nullptr;
                                    if (!dsrc) {
                                        bad = true; reason |= 128; break;
                                    }
                                    const int k = lg_ptr->proj[p].bank_slot_idx;
                                    if (k < 0 || k >= 3 || n_ram_fills >= GGML_MOE_OG_MAX_IDS) {
                                        bad = true; reason |= 128; break;
                                    }
                                    rf.expected_src[p] = (uint64_t) (uintptr_t) dsrc;
                                    exact_ext->ram[s % GGML_MOE_OG_RING].src[n_ram_fills][k] = rf.expected_src[p];
                                }
                                if (!bad && n_ram_fills < GGML_MOE_OG_MAX_IDS) {
                                    ram_fills[n_ram_fills++] = rf;
                                }
                            }
                        }
                    }
                    if (!bad) {
                        if (rec.need && !changed) {
                            bad = true;
                            reason |= 64;
                        } else {
                            int32_t v_reason = 0, v_bk = -1, v_bv = 0;
                            if (!llama_moe_og_validate_response(
                                    rec, is_verify, vstage_slots, n_expert, n_rows, table.data(), lg_ptr,
                                    raw_upd.data(), raw_upd.size(), has_out_slots, out_slots_buf,
                                    copies.data(), copies.size(),
                                    n_ram_fills > 0 ? ram_fills : nullptr, n_ram_fills,
                                    v_reason, v_bk, v_bv)) {
                                bad = true;
                                reason |= v_reason;
                                bad_k = v_bk;
                                bad_v = v_bv;
                            } else if (n_ram_fills > 0) {
                                exact_ext->ram[s % GGML_MOE_OG_RING].seq = s;
                            }
                        }
                    }
                }
                if (!bad && changed && mapped) {
                    for (const auto & u : raw_upd) {
                        if (u.first < 0 || (size_t) u.first >= table.size()) {
                            bad = true;
                            reason |= 1;
                            bad_k = u.first;
                            bad_v = u.second;
                            break;
                        }
                        // Legacy records coalesce repeated writes to the same map key.
                        if (!exact_record) {
                            auto it = std::find_if(upd.begin(), upd.end(), [&](const auto & prev) { return prev.first == u.first; });
                            if (it != upd.end()) {
                                it->second = u.second;
                                continue;
                            }
                        }
                        upd.push_back(u);
                    }
                    if (!bad) {
                        size_t count = 0;
                        for (const auto & u : upd) {
                            if (table[u.first] != u.second) {
                                n_evictions += table[u.first] < rec.n_slots && u.second >= rec.n_slots;
                                table[u.first] = u.second;
                                upd[count++] = u;
                            }
                        }
                        upd.resize(count);
                    }
                }
                if (copies.size() > GGML_MOE_OG_MAX_COPY) {
                    bad = true;
                    reason |= 4;
                }
                if (upd.size() > GGML_MOE_OG_MAX_UPD) {
                    bad = true;
                    reason |= 8;
                }
                size_t snap_diffs = 0;
                if (bad || check_table_env) {
                    check_table.assign(table.size(), 0);
                    snapshot(check_table.data());
                    for (size_t i = 0; i < table.size(); ++i) {
                        if (table[i] != check_table[i]) {
                            if (bad_k < 0) {
                                bad_k = (int32_t) i;
                                bad_v = check_table[i];
                            }
                            snap_diffs++;
                        }
                    }
                    if (snap_diffs > 0) {
                        bad = true;
                        reason |= 16;
                    }
                }
                if (bad && diag.seq == 0) {
                    diag.seq        = s;
                    diag.layer      = rec.layer;
                    diag.row        = rec.row;
                    diag.n_slots    = rec.n_slots;
                    diag.n_ids      = rec.n_ids;
                    diag.n_used     = rec.n_used;
                    diag.need       = rec.need;
                    diag.changed    = changed;
                    diag.reason     = reason;
                    diag.n_copies   = copies.size();
                    diag.n_raw_upd  = raw_upd.size();
                    diag.n_upd      = upd.size();
                    diag.bad_k      = bad_k;
                    diag.bad_v      = bad_v;
                    diag.snap_diffs = snap_diffs;
                    for (int32_t i = 0; i < n_id_save; ++i) {
                        diag.ids[i]         = rec.ids[i];
                        diag.table_slots[i] = pre_slots[i];
                        const int32_t e = rec.ids[i];
                        diag.snap_slots[i] = (!check_table.empty() && have_row && e >= 0 && e < n_expert)
                            ? check_table[(size_t) rec.row * n_expert + e] : -1;
                    }
                }
            }
            if (bad) {
                ggml_moe_og_set_if_zero(&ring->error, s);
            }
            if (rec.need) {
                const size_t nc = bad ? 0 : std::min(copies.size(), (size_t) GGML_MOE_OG_MAX_COPY);
                const size_t nu = bad ? 0 : std::min(upd.size(),    (size_t) GGML_MOE_OG_MAX_UPD);
                for (size_t i = 0; i < nc; ++i) {
                    out->copy[i] = copies[i];
                }
                for (size_t i = 0; i < nu; ++i) {
                    out->upd[i][0] = upd[i].first;
                    out->upd[i][1] = upd[i].second;
                }
                if (out_ext != nullptr) {
                    out_ext->has_out_slots = (!bad && has_out_slots) ? 1 : 0;
                    if (out_ext->has_out_slots) {
                        for (int32_t i = 0; i < std::min<int32_t>(n_id_save, GGML_MOE_OG_MAX_IDS); ++i) {
                            out_ext->out_slots[i] = out_slots_buf[i];
                        }
                    }
                }
                out->n_copy = (int32_t) nc;
                out->n_upd  = (int32_t) nu;
                // test only (LLAMA_MOE_ONEGRAPH_FAULT_STALL=<seq>): never answer the lookup with that sequence number, so the GPU times out
                if (fault_stall_seq != 0 && s == fault_stall_seq) {
                    LLAMA_LOG_WARN("%s: [ONEGRAPH] FAULT INJECTION: lookup %llu is not answered\n", __func__, (unsigned long long) s);
                } else {
                    ggml_moe_og_answer(out, s);
                }
                n_waits++;
            }
            processed.store(s, std::memory_order_release); // before the periodic log: a blocked log callback must not hold a finished record
            if (++n_records % 65536 == 0) {
                LLAMA_LOG_WARN("llama_moe_og: [ONEGRAPH] %llu lookups served, %llu waited for a miss, %llu reader lags\n",
                        (unsigned long long) n_records.load(), (unsigned long long) n_waits.load(), (unsigned long long) n_lag.load());
                if (pf_remap_logged.load()) {
                    pf_log_counters("periodic");
                }
            }
            next = s + 1;
            active_until_us = og_now_us() + 20000;
            continue;
        }
        if (og_now_us() < active_until_us.load(std::memory_order_relaxed)) {
            if (exact_pf_on && (++idle_spins & 63u) != 0u) {
                // Finding G: user-space pause avoids per-poll sched_yield() syscall jitter (~2-5 us response).
                llama_moe_og_exact_cpu_pause();
            } else {
                std::this_thread::yield();
            }
            continue;
        }
        idle_spins = 0;
        std::unique_lock<std::mutex> lk(cv_mu);
        cv.wait_for(lk, std::chrono::milliseconds(1));
    }
}
