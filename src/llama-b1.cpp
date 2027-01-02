#include "llama-b1.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include <cmath>

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-arena.h"
#include "llama-moe-nvme.h"
#include "llama-moe-ram-tier.h"
#include "../ggml/src/ggml-backend-moe-cache.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>

#ifndef _WIN32
#include <unistd.h>
#endif

static int64_t b1_env_int(const char * name, int64_t def) {
    const char * e = getenv(name);
    return e && *e ? atoll(e) : def;
}

static size_t b1_align_up(size_t x, size_t a) {
    return (x + a - 1) / a * a;
}

bool llama_b1::nano_prefill_eligible(const llama_model & model, const llama_cparams & cparams) {
    if (!llama_arch_is_nano(model.graph_family(), model.hparams.indexer_n_head) || !nano_prefill_enabled()) {
        return false;
    }
    return nano_prefill_eligible_raw(
        true,
        nano_model_single_gpu(model),
        llama_model_host_expert_bytes(&model) > 0,
        cparams.op_offload,
        cparams.ctx_type,
        cparams.causal_attn,
        cparams.embeddings,
        cparams.training,
        cparams.n_seq_max,
        nano_mu_enabled(),
        llama_moe_ram_tier_global() != nullptr || llama_moe_nvme_enabled());
}

bool llama_model_nano_b1_eligible(const struct llama_model * model, const struct llama_context_params * cparams) {
    if (model == nullptr || cparams == nullptr ||
            !llama_arch_is_nano(model->graph_family(), model->hparams.indexer_n_head) ||
            !llama_b1::nano_prefill_enabled()) {
        return false;
    }
    return llama_b1::nano_prefill_eligible_raw(
        true,
        llama_b1::nano_model_single_gpu(*model),
        llama_model_host_expert_bytes(model) > 0,
        cparams->op_offload,
        cparams->ctx_type,
        cparams->attention_type != LLAMA_ATTENTION_TYPE_NON_CAUSAL,
        cparams->embeddings,
        /*training=*/false,
        cparams->n_seq_max,
        llama_b1::nano_mu_enabled(),
        llama_moe_ram_tier_global() != nullptr || llama_moe_nvme_enabled());
}

bool llama_nano_b1_mu_enabled() {
    return llama_b1::nano_mu_enabled();
}

int64_t llama_nano_b1_mu_min_tokens() {
    return llama_b1::nano_mu_min_tokens();
}

int64_t llama_nano_b1_mu_writer_min_tokens() {
    return llama_b1::nano_mu_writer_min_tokens();
}

int64_t llama_nano_b1_mu_pass_tokens(int64_t remaining) {
    return llama_b1::nano_mu_pass_tokens(remaining);
}

int64_t llama_nano_b1_tail_tokens() {
    return llama_b1::nano_tail_tokens();
}

bool llama_nano_b1_full_tail_enabled() {
    return llama_b1::full_tail_enabled();
}

bool llama_nano_b1_full_tail_sweep(bool b1_eligible, bool ckpt_reply, bool need_embd, bool warm,
        int64_t eval_cache_end, int64_t call_tokens) {
    return llama_b1::should_sweep_full_tail(b1_eligible, llama_b1::full_tail_enabled(), ckpt_reply, need_embd, warm,
            eval_cache_end, call_tokens, llama_b1::nano_min_tokens());
}

bool llama_nano_b1_mu_yield_writers() {
    return llama_b1::nano_mu_yield_writers();
}

// Saturate the final loan, not free-minus-keep: a full expert cache may
// leave less free memory than the reserve before any prompt scratch exists.
static size_t b1_borrow_deficit(size_t required, size_t keep, size_t free_mem) {
    const size_t available = free_mem > keep ? free_mem - keep : 0;
    const size_t scratch_shortfall = required > available ? required - available : 0;
    const size_t keep_shortfall = keep > free_mem ? keep - free_mem : 0;
    return scratch_shortfall > SIZE_MAX - keep_shortfall ? SIZE_MAX : scratch_shortfall + keep_shortfall;
}

static bool b1_read_file(int fd, void * dst, size_t offs, size_t len, size_t alignment = 1, void * scratch = nullptr) {
#ifndef _WIN32
    const size_t skip = offs % alignment;
    const size_t needed = skip + len;
    const size_t read_size = b1_align_up(needed, alignment);
    // alignment > 1 means an O_DIRECT descriptor: its reads must never land in pinned or cudaHostRegister'ed pages
    // (UVM in HMM mode can panic the PC), so they go to a plain per-thread malloc bounce buffer and are copied out
    struct bounce_t { void * p = nullptr; size_t n = 0; ~bounce_t() { llama_aligned_free(p); } };
    thread_local bounce_t bounce;
    char * p = (char *) (scratch ? scratch : dst);
    if (alignment > 1) {
        if (bounce.n < read_size) {
            llama_aligned_free(bounce.p);
            bounce.p = llama_aligned_alloc(alignment, read_size);
            bounce.n = 0;
            if (!bounce.p) {
                return false;
            }
            bounce.n = read_size;
        }
        p = (char *) bounce.p;
    }
    offs -= skip;
    size_t got = 0;
    while (got < read_size) {
        const ssize_t n = pread(fd, p + got, read_size - got, (off_t) (offs + got));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n <= 0) {
            break;
        }
        got += (size_t) n;
        // A final direct read may include padding beyond EOF.
        if (got >= needed) { break; }
    }
    if (got < needed) { return false; }
    if (p + skip != dst) { memcpy(dst, p + skip, len); }
    return true;
#else
    GGML_UNUSED_VARS(fd, dst, offs, len, alignment, scratch);
    return false;
#endif
}

// RAM the page cache can still use, in bytes (the shared cgroup-aware reader; LLAMA_B1_RAM_AVAIL_MIB overrides
// it). -1 if unknown.
static int64_t b1_ram_available() {
    const int64_t fake = b1_env_int("LLAMA_B1_RAM_AVAIL_MIB", -1);
    if (fake >= 0) {
        return fake << 20;
    }
    // Linux and Windows readers; 0 (unknown, e.g. macOS) gives -1
    const size_t avail = llama_moe_arena::available_memory();
    return avail > 0 ? (int64_t) std::min<size_t>(avail, INT64_MAX) : -1;
}

// true when the address lies in a file mapping (mmap'd model pages live in the page cache); true when unknown
static bool b1_file_backed(const void * p) {
    bool res = true;
    if (FILE * f = fopen("/proc/self/maps", "r")) {
        char line[512];
        const unsigned long long a = (unsigned long long) (uintptr_t) p;
        while (fgets(line, sizeof(line), f)) {
            unsigned long long lo = 0, hi = 0, off = 0, inode = 0;
            unsigned dmaj = 0, dmin = 0;
            char perms[8];
            if (sscanf(line, "%llx-%llx %7s %llx %x:%x %llu", &lo, &hi, perms, &off, &dmaj, &dmin, &inode) == 7 &&
                    a >= lo && a < hi) {
                res = inode != 0;
                break;
            }
        }
        fclose(f);
    }
    return res;
}

llama_b1::llama_b1(const llama_model & model, ggml_backend_t backend_gpu, int lo, int hi) : model(model), backend_gpu(backend_gpu) {
    dev = ggml_backend_get_device(backend_gpu);
    if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        LLAMA_LOG_WARN("%s: [B1] the compute backend is not a GPU, B1 is off\n", __func__);
        return;
    }
    buft_dev = ggml_backend_dev_buffer_type(dev);

    const auto & hp = model.hparams;
    n_layer = (int) hp.n_layer();
    n_embd  = hp.n_embd;
    n_hc    = hp.dsv4_hc_mult > 0 ? hp.dsv4_hc_mult : 1;
    layers.resize(n_layer);
    lo_ = lo;
    hi_ = hi < 0 ? n_layer : hi;
    for (int il = 0; il < n_layer && il < (int) model.layers.size(); ++il) {
        if (const ggml_tensor * up = model.layers[il].ffn_up_shexp) {
            shexp_width = std::max<int64_t>(shexp_width, up->ne[1]);
        }
    }

    for (const auto & [name, t] : model.tensors_by_name) {
        int il = -1;
        int n  = 0;
        if (sscanf(name.c_str(), "blk.%d.%n", &il, &n) != 1 || n <= 0) {
            continue;
        }
        if (name.find("_exps") == std::string::npos || il < lo_ || il >= hi_) {
            continue; // not an expert tensor, or a layer the prefill does not run (MTP)
        }
        if (model.graph_family() == LLM_ARCH_NEMOCHONK &&
                (name.find("_exps_perm") != std::string::npos ||
                 name.find("_map") != std::string::npos ||
                 name.find("_slot") != std::string::npos ||
                 name.find(".scale") != std::string::npos)) {
            continue; // skip non-weight expert metadata tensors on NemoChonk
        }

        ggml_backend_buffer_t buf = t->buffer;
        const char * tname = ggml_type_name(t->type);
        if (buf == nullptr || t->view_src != nullptr || t->extra != nullptr || t->data == nullptr) {
            LLAMA_LOG_WARN("%s: [B1] %s is not a plain allocated tensor, B1 is off\n", __func__, name.c_str());
            return;
        }
        if (strncmp(tname, "tq", 2) == 0 || strncmp(tname, "turbo", 5) == 0) {
            // these types are converted on upload (set_tensor), so their GPU bytes differ from the host bytes
            LLAMA_LOG_WARN("%s: [B1] %s has type %s, B1 is off\n", __func__, name.c_str(), tname);
            return;
        }

        exps_tensor e;
        e.t         = t;
        e.home_nb2  = t->nb[2];
        ggml_tensor compact = *t;
        compact.nb[2] = compact.nb[1] * compact.ne[1];
        compact.nb[3] = compact.nb[2] * compact.ne[2];
        e.nbytes    = ggml_nbytes(&compact);
        e.alloc     = ggml_backend_buft_get_alloc_size(buft_dev, &compact);
        e.home_buf  = buf;
        e.home_data = t->data;
        e.resident  = !ggml_backend_buffer_is_host(buf) && ggml_backend_buffer_get_type(buf) == buft_dev;

        if (!e.resident) {
            const char * bname = ggml_backend_buft_name(ggml_backend_buffer_get_type(buf));
            if (!ggml_backend_buffer_is_host(buf) || strstr(bname, "REPACK") || strstr(bname, "AMX") || strstr(bname, "KLEIDI")) {
                LLAMA_LOG_WARN("%s: [B1] %s lives in buffer type %s, B1 is off\n", __func__, name.c_str(), bname);
                return;
            }
        }

        const auto it = model.b1_src.find(name);
        if (it != model.b1_src.end()) {
            e.src = it->second;
        }

        const std::string role = name.substr((size_t) n);
        auto rit = std::find(roles.begin(), roles.end(), role);
        if (rit == roles.end()) {
            roles.push_back(role);
            role_max.push_back(0);
            rit = roles.end() - 1;
        }
        e.role = (int) (rit - roles.begin());
        role_max[e.role] = std::max(role_max[e.role], e.alloc);

        layers[il].tensors.push_back((int) exps.size());
        layers[il].bytes += e.alloc;
        exps.push_back(e);
    }

    if (exps.empty()) {
        LLAMA_LOG_WARN("%s: [B1] the model has no expert tensors, B1 is off\n", __func__);
        return;
    }

    int n_res = 0;
    for (auto & L : layers) {
        L.resident = !L.tensors.empty();
        for (int ti : L.tensors) {
            L.resident = L.resident && exps[ti].resident;
            L.res_bytes += exps[ti].resident ? exps[ti].alloc : 0;
        }
        n_res += L.resident;
    }

    backend_copy = ggml_backend_dev_init(dev, nullptr);
    if (backend_copy == nullptr) {
        LLAMA_LOG_WARN("%s: [B1] cannot create the copy backend, B1 is off\n", __func__);
        return;
    }
    // create the copy stream now, on this thread
    ggml_backend_synchronize(backend_copy);

    for (int i = 0; i < 2; ++i) {
        ev_ready[i] = ggml_backend_event_new(dev);
        ev_free[i]  = ggml_backend_event_new(dev);
        if (ev_ready[i] == nullptr || ev_free[i] == nullptr) {
            LLAMA_LOG_WARN("%s: [B1] the device has no events, B1 is off\n", __func__);
            return;
        }
    }

    ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(dev);
    if (buft_host == nullptr) {
        LLAMA_LOG_WARN("%s: [B1] the device has no pinned host buffer type, B1 is off\n", __func__);
        return;
    }

    n_workers   = (int) std::clamp<int64_t>(b1_env_int("LLAMA_B1_THREADS", 8), 1, 64);
    piece_bytes = (size_t) std::clamp<int64_t>(b1_env_int("LLAMA_B1_PIECE_MIB", 16), 1, 256) << 20;
    if (model.moe_arena_size()) {
        // Arena uploads stop at each expert's role boundary. Reserving a full
        // 16 MiB per staging slot wastes pinned RAM when no piece can use it.
        size_t largest_role = 0;
        for (const auto & e : exps) {
            largest_role = std::max(largest_role, e.t->nb[1] * e.t->ne[1]);
        }
        bank_stage   = b1_env_int("LLAMA_B1_BANK_STAGE", 0) != 0;
        if (!bank_stage) {
            piece_bytes = std::min(piece_bytes, largest_role);
        }
        direct       = b1_env_int("LLAMA_B1_DIRECT", 0) != 0;
        direct_piece = (size_t) std::clamp<int64_t>(b1_env_int("LLAMA_B1_DIRECT_PIECE_MIB", 64), 1, 1024) << 20;
    }

    // fork: allow larger staging pieces even when arena expert roles are small.
    const int64_t stage_mib = b1_env_int("LLAMA_B1_STAGE_MIB", 0);
    if (stage_mib > 0) {
        piece_bytes = (size_t) std::clamp<int64_t>(stage_mib, 1, 16) << 20;
    }

    size_t staging_alignment = 1;
    for (const auto & e : exps) { staging_alignment = std::max(staging_alignment, e.src.alignment); }
    zero_size = 4096;
    for (const auto & e : exps) {
        zero_size = std::max(zero_size, b1_align_up(e.alloc - e.nbytes, 4096));
    }
    if (model.ram_fit_enabled()) {
        const bool explicit_size = staging_explicit();
        const size_t available = llama_moe_arena::available_memory();
        if (explicit_size && staging_floor_unmet(available, n_workers, piece_bytes, staging_alignment, zero_size)) {
            LLAMA_LOG_WARN("RAM fit: explicit prefill staging sizes were kept, but available RAM cannot guarantee 5 GiB free\n");
        }
        const size_t fitted = fit_staging_piece(available, n_workers, piece_bytes, staging_alignment,
                zero_size, true, explicit_size);
        if (!fitted) {
            LLAMA_LOG_INFO("RAM fit: prefill staging disabled because RAM cannot cover its buffers while leaving 5 GiB free\n");
            return;
        }
        if (fitted < piece_bytes) {
            LLAMA_LOG_INFO("RAM fit: prefill staging reduced to %.2f MiB per slot to leave 5 GiB free and reserve RAM for other caches\n", fitted / 1048576.0);
        }
        piece_bytes = fitted;
    }
    stg.resize(n_workers);
    for (auto & w : stg) {
        w.resize(2);
        for (auto & s : w) {
            s.buf = ggml_backend_buft_alloc_buffer(buft_host, piece_bytes + 3 * staging_alignment);
            s.ev  = ggml_backend_event_new(dev);
            if (s.buf == nullptr || s.ev == nullptr) {
                LLAMA_LOG_WARN("%s: [B1] cannot allocate the pinned staging buffers, B1 is off\n", __func__);
                return;
            }
            s.data = (char *) b1_align_up((uintptr_t) ggml_backend_buffer_get_base(s.buf), staging_alignment);
        }
    }

    zero_buf = ggml_backend_buft_alloc_buffer(buft_host, zero_size);
    if (zero_buf == nullptr) {
        LLAMA_LOG_WARN("%s: [B1] cannot allocate the pinned zero buffer, B1 is off\n", __func__);
        return;
    }
    zero_data = (char *) ggml_backend_buffer_get_base(zero_buf);
    memset(zero_data, 0, zero_size);

    verified.assign(exps.size(), false);
    dirty_flag.assign(exps.size(), false);

    size_t slot_bytes = 0;
    for (size_t r = 0; r < roles.size(); ++r) {
        slot_bytes += role_max[r];
    }
    LLAMA_LOG_WARN("%s: [B1] layer-major prefill ready: %zu expert tensors in %zu roles, %d of %d layers resident, "
            "slot %.1f MiB, %d copy threads x 2 x %.2f MiB pinned%s, %zu resident tensors lendable\n", __func__,
            exps.size(), roles.size(), n_res, n_layer, slot_bytes/1048576.0, n_workers, piece_bytes/1048576.0,
            direct ? " (arena pieces copied direct, LLAMA_B1_DIRECT)" : "",
            (size_t) std::count_if(exps.begin(), exps.end(), [](const exps_tensor & e) { return e.resident && e.src.fd >= 0; }));

    init_ok = true;
}

llama_b1::~llama_b1() {
    next.reset();
    wait_restore();
    stop_threads();
    if (backend_copy) {
        ggml_backend_synchronize(backend_copy);
    }
    if (init_ok && !dirty_tensors.empty()) {
        // give the model its weights back, another context may use it after this one
        refill_one();
    }
    release_plan();
    drop_carry_spare();
    for (auto & w : stg) {
        for (auto & s : w) {
            if (s.ev) {
                ggml_backend_event_free(s.ev);
            }
            if (s.buf) {
                ggml_backend_buffer_free(s.buf);
            }
        }
    }
    if (zero_buf) {
        ggml_backend_buffer_free(zero_buf);
    }
    for (int i = 0; i < 2; ++i) {
        if (ev_ready[i]) {
            ggml_backend_event_free(ev_ready[i]);
        }
        if (ev_free[i]) {
            ggml_backend_event_free(ev_free[i]);
        }
    }
    if (backend_copy) {
        ggml_backend_free(backend_copy);
    }
}

std::vector<ggml_backend_buffer_ptr> llama_b1::spare_views(size_t min_bytes, size_t max_views) const {
    struct span { ggml_backend_buffer_t buf; size_t offs; size_t size; };
    std::vector<span> spans;
    const size_t n_lent = regions.size() - (fresh_buf ? 1 : 0);
    const size_t n_roles = roles.size();
    const size_t align = buft_dev ? ggml_backend_buft_get_alignment(buft_dev) : 0;
    if (!align || slot_place.size() != 2*n_roles || carry_place.size() != (carry_host ? n_host_slots() : g_ub)) {
        return {};
    }
    for (size_t r = 0; r < n_lent; ++r) {
        const region & rg = regions[r];
        std::vector<std::pair<size_t, size_t>> used; // [begin, end) within the region
        for (size_t i = 0; i < slot_place.size(); ++i) {
            if (slot_place[i].region == (int) r) {
                used.push_back({ slot_place[i].offs, slot_place[i].offs + role_max[i % n_roles] });
            }
        }
        for (size_t j = 0; j < carry_place.size(); ++j) {
            if (carry_place[j].region != (int) r) {
                continue;
            }
            uint32_t tokens = 0;
            for (size_t u = j; u < ub_n.size(); u += (carry_host ? 1 : g_ub)) {
                tokens = std::max(tokens, ub_n[u]);
            }
            used.push_back({ carry_place[j].offs, carry_place[j].offs + (size_t) tokens * n_embd * n_hc * sizeof(float) });
        }
        std::sort(used.begin(), used.end());
        used.push_back({ rg.size, rg.size });
        const size_t base = rg.base - (char *) ggml_backend_buffer_get_base(rg.buf);
        size_t at = 0;
        for (const auto & u : used) {
            const size_t begin = (base + at + align - 1) / align * align;
            const size_t end   = (base + std::min(u.first, rg.size)) / align * align;
            if (end > begin && end - begin >= min_bytes) {
                spans.push_back({ rg.buf, begin, end - begin });
            }
            at = std::max(at, u.second);
        }
    }
    std::sort(spans.begin(), spans.end(), [](const span & a, const span & b) { return a.size > b.size; });
    if (spans.size() > max_views) {
        spans.resize(max_views);
    }
    std::vector<ggml_backend_buffer_ptr> out;
    for (const auto & sp : spans) {
        ggml_backend_buffer_ptr v(ggml_backend_buffer_view(sp.buf, sp.offs, sp.size));
        if (v) {
            out.push_back(std::move(v));
        }
    }
    return out;
}

void llama_b1::drop_carry_spare() {
    if (carry_pin_spare) {
        ggml_backend_buffer_free(carry_pin_spare);
        carry_pin_spare = nullptr;
    }
    carry_chunk_free(carry_chunk_spare);
}

// [PINCH] plain RAM + a helper thread that page-locks it chunk by chunk from the front (the order layer 0 stores the
// ubatches) along exact whole-slot boundaries so no carry tensor ever straddles two cudaHostRegister regions;
// false = no pin entry point or no memory, the caller pins the whole buffer up front as before
bool llama_b1::carry_chunk_alloc(size_t bytes, std::vector<std::pair<size_t, size_t>> chunks) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto pin   = (bool (*)(void *, size_t)) (reg ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_pin")   : nullptr);
    auto unpin = (void (*)(void *))         (reg ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_host_unpin") : nullptr);
    if (!pin || !unpin || bytes == 0 || chunks.empty()) {
        return false;
    }
    const size_t align = 2u << 20;
    auto c = std::make_unique<carry_chunk_pin>();
    c->size = (bytes + align - 1) / align * align;
    c->ptr = llama_aligned_alloc(align, c->size);
    if (!c->ptr) {
        return false;
    }
    c->buf = ggml_backend_cpu_buffer_from_ptr(c->ptr, c->size);
    if (!c->buf) {
        llama_aligned_free(c->ptr);
        return false;
    }
    c->unpin  = unpin;
    c->chunks = std::move(chunks);
    carry_chunk_pin * cp = c.get();
    c->th = std::thread([cp, pin]() {
        const int64_t t0 = ggml_time_us();
        bool ok = true;
        for (const auto & rg : cp->chunks) {
            if (cp->stop.load(std::memory_order_relaxed)) {
                break;
            }
            const size_t off = rg.first;
            const size_t end = std::min(rg.second, cp->size);
            if (end <= off) {
                continue;
            }
            const size_t n = end - off;
            void * p = (char *) cp->ptr + off;
            if (ok && pin(p, n)) {
                cp->pinned.push_back(p);
            } else if (ok) {
                ok = false; // the rest stays pageable: copies stay correct, only slower
                LLAMA_LOG_WARN("[B1] chunked carry pin: page-lock failed at %.1f of %.1f MiB; the rest stays pageable\n",
                        off/1048576.0, cp->size/1048576.0);
            }
            {
                std::lock_guard<std::mutex> lk(cp->mu);
                cp->done.store(end, std::memory_order_release);
            }
            cp->cv.notify_all();
        }
        {
            std::lock_guard<std::mutex> lk(cp->mu);
            cp->pin_us = ggml_time_us() - t0;
            cp->done.store(cp->size, std::memory_order_release);
        }
        cp->cv.notify_all();
    });
    carry_chunk = std::move(c);
    return true;
}

void llama_b1::carry_chunk_free(std::unique_ptr<carry_chunk_pin> & c) {
    if (!c) {
        return;
    }
    c->stop.store(true);
    if (c->th.joinable()) {
        c->th.join();
    }
    LLAMA_LOG_WARN("[B1] chunked carry pin: %zu chunk(s), %.1f MiB pinned in %.0f ms on the helper thread, copies waited %.0f ms\n",
            c->pinned.size(), c->size/1048576.0, c->pin_us/1000.0, c->wait_us/1000.0);
    for (void * p : c->pinned) {
        c->unpin(p);
    }
    if (c->buf) {
        ggml_backend_buffer_free(c->buf);
    }
    llama_aligned_free(c->ptr);
    c.reset();
}

void llama_b1::carry_pin_wait(size_t ub) {
    carry_chunk_pin * c = carry_chunk.get();
    if (!c) {
        return;
    }
    const size_t end = carry_host_offs[ub] + ggml_nbytes(carries[ub]);
    if (c->done.load(std::memory_order_acquire) >= end) {
        return;
    }
    const int64_t t0 = ggml_time_us();
    std::unique_lock<std::mutex> lk(c->mu);
    c->cv.wait(lk, [&] { return c->done.load(std::memory_order_acquire) >= end; });
    c->wait_us += ggml_time_us() - t0;
}

void llama_b1::release_plan() {
    GGML_ASSERT(workers.empty() && !coord.joinable());
    // fork: only an explicit keep request may retain clean pageable bank weights.
    const bool release_kept = !b1_env_int("LLAMA_B1_KEEP_BANK_RAM", 0) ||
                              b1_env_int("LLAMA_B1_RELEASE_BANK_RAM", 0) != 0;
    size_t kept_bytes = 0;
    size_t freed_bytes = 0;
    for (size_t ti = 0; ti < exps.size(); ++ti) {
        auto & kept = exps[ti].kept;
        if (kept.empty()) {
            continue;
        }
        GGML_ASSERT(ti < dirty_flag.size());
        if (release_kept && !dirty_flag[ti]) {
            // fork: joined workers no longer read this pageable copy; VRAM holds the weights.
            freed_bytes += kept.size();
            std::vector<char>().swap(kept);
        }
        kept_bytes += kept.size();
    }
    LLAMA_LOG_INFO("%s: [B1] bank RAM: released %zu bytes, retained %zu bytes\n", __func__, freed_bytes, kept_bytes);
    reserve_layer_restore();
    ffn_release();
    carry_async_free();
    if (carry_host_buf) {
        ggml_backend_synchronize(backend_gpu); // the staging copies read and write this RAM on the compute stream
        if (carry_chunk) {
            if (carry_pin_hold && b1_env_int("LLAMA_B1_CARRY_PIN_REUSE", 1) > 0) {
                drop_carry_spare();
                carry_chunk_spare = std::move(carry_chunk); // [PINCH] buffer and helper thread carry over to the re-plan
            } else {
                carry_chunk_free(carry_chunk); // frees carry_host_buf too
            }
        } else if (carry_pin_hold && b1_env_int("LLAMA_B1_CARRY_PIN_REUSE", 1) > 0) {
            drop_carry_spare();
            carry_pin_spare = carry_host_buf; // [PINRE] the re-plan's begin() may reuse it
        } else {
            ggml_backend_buffer_free(carry_host_buf);
        }
        carry_host_buf = nullptr;
    }
    carry_host_offs.clear();
    carry_host = false;
    carry_async = false;
    one_slot = false;
    if (fresh_buf) {
        ggml_backend_buffer_free(fresh_buf);
        fresh_buf = nullptr;
    }
    if (ctx_meta) {
        ggml_free(ctx_meta);
        ctx_meta = nullptr;
    }
    regions.clear();
    slot_place.clear();
    carry_place.clear();
    carries.clear();
    steps.clear();
    lent_layer.assign(n_layer, false);
    final_home_ = false;
    queue.clear();
    queue_head      = 0;
    pieces_left     = 0;
    n_ready         = 0;
    n_freed         = 0;
    step_next_begin = 0;
    cur_step        = -1;
    t_first_begin_us = 0;
}

// first-fit decreasing of items into the free tails of regs; returns the items that did not fit
static std::vector<size_t> b1_pack(const std::vector<size_t> & items, size_t align,
        std::vector<std::pair<size_t, size_t>> & regs /* (size, used) */, std::vector<std::pair<int, size_t>> & out) {
    std::vector<size_t> order(items.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return items[a] > items[b]; });

    out.assign(items.size(), { -1, 0 });
    std::vector<size_t> left;
    for (size_t i : order) {
        bool placed = false;
        for (size_t r = 0; r < regs.size(); ++r) {
            const size_t offs = b1_align_up(regs[r].second, align);
            if (offs + items[i] <= regs[r].first) {
                out[i] = { (int) r, offs };
                regs[r].second = offs + items[i];
                placed = true;
                break;
            }
        }
        if (!placed) {
            left.push_back(i);
        }
    }
    return left;
}

size_t llama_b1::scratch_bytes(const std::vector<uint32_t> & ub_tokens, uint32_t group_ub) const {
    if (ub_tokens.empty()) {
        return 0;
    }
    const size_t align = std::max<size_t>(256, ggml_backend_buft_get_alignment(buft_dev));
    const size_t group = group_ub ? std::min<size_t>(group_ub, ub_tokens.size()) : ub_tokens.size();
    size_t bytes = 0;
    for (size_t lane = 0; lane < group; ++lane) {
        uint32_t tokens = 0;
        for (size_t u = lane; u < ub_tokens.size(); u += group) {
            tokens = std::max(tokens, ub_tokens[u]);
        }
        bytes += b1_align_up((size_t) tokens * n_embd * n_hc * sizeof(float), align);
    }
    for (size_t role : role_max) {
        bytes += 2 * b1_align_up(role, align);
    }
    return bytes;
}

void llama_b1::attach(std::unique_ptr<llama_b1> upper) {
    if (next) {
        next->attach(std::move(upper));
        return;
    }
    next = std::move(upper);
}

// drop a plan that never streamed: nothing was written, so the layers it meant to lend are still clean
void llama_b1::abort_plan(size_t n_dirty_before) {
    GGML_ASSERT(workers.empty() && !coord.joinable());
    for (size_t i = n_dirty_before; i < dirty_tensors.size(); ++i) {
        dirty_flag[dirty_tensors[i]] = false;
    }
    dirty_tensors.resize(n_dirty_before);
    release_plan();
}

void llama_b1::abort() {
    if (next) {
        next->abort();
    }
    if (has_own_plan()) {
        abort_plan(n_dirty_before);
    }
}

bool llama_b1::begin(const std::vector<uint32_t> & ub_tokens, uint32_t group_ub_req, size_t lend_cap, bool final_home, size_t * borrow_bytes, bool defer_streaming) {
    for (llama_b1 * p = this; p; p = p->next.get()) {
        p->wait_restore();
    }
    if (!next) {
        return begin_one(ub_tokens, group_ub_req, lend_cap, final_home, borrow_bytes, defer_streaming);
    }
    if (borrow_bytes) {
        *borrow_bytes = 0;
    }
    std::vector<llama_b1 *> parts;
    for (llama_b1 * p = this; p; p = p->next.get()) {
        parts.push_back(p);
    }
    std::vector<size_t> n_dirty(parts.size());
    std::vector<bool>   planned(parts.size(), false);
    for (size_t i = 0; i < parts.size(); ++i) {
        parts[i]->chain_part = true;
        parts[i]->stop_threads();
        parts[i]->release_plan();
        n_dirty[i] = parts[i]->dirty_tensors.size();
    }
    const size_t want = group_ub_req ? std::min<size_t>(group_ub_req, ub_tokens.size()) : ub_tokens.size();
    const size_t g = agree_group(parts.size(), want, [&](size_t i, size_t cap) -> size_t {
        if (planned[i]) {
            parts[i]->abort_plan(n_dirty[i]);
        }
        planned[i] = parts[i]->begin_one(ub_tokens, (uint32_t) cap, lend_cap, final_home, nullptr, true);
        return planned[i] ? parts[i]->g_ub : 0;
    });
    bool streams = false;
    for (const llama_b1 * p : parts) {
        streams = streams || !p->steps.empty();
    }
    if (g == 0 || !streams) {
        for (size_t i = 0; i < parts.size(); ++i) {
            parts[i]->abort_plan(n_dirty[i]);
        }
        LLAMA_LOG_WARN("%s: [B1SPLIT] %s; using the normal prefill\n", __func__,
                g == 0 ? "the GPUs have no common group that fits" : "no expert layer needs streaming");
        return false;
    }
    LLAMA_LOG_WARN("%s: [B1SPLIT] layer-major prompt on %zu GPUs, one after the other, group of %zu ubatches\n",
            __func__, parts.size(), g);
    if (!defer_streaming) {
        start_streaming();
    }
    return true;
}

bool llama_b1::begin_one(const std::vector<uint32_t> & ub_tokens, uint32_t group_ub_req, size_t lend_cap, bool final_home, size_t * borrow_bytes, bool defer_streaming) {
    GGML_ASSERT(init_ok);
    if (borrow_bytes) {
        *borrow_bytes = 0;
    }
    stop_threads();
    release_plan();
    n_dirty_before = dirty_tensors.size();
    st = {};
    final_home_ = final_home;

    ub_n = ub_tokens;
    const size_t nub = ub_n.size();
    if (nub == 0) {
        return false;
    }

    const size_t align = std::max<size_t>(256, ggml_backend_buft_get_alignment(buft_dev));
    const uint32_t max_tok = *std::max_element(ub_n.begin(), ub_n.end());
    const size_t carry_bytes = b1_align_up((size_t) max_tok * n_embd * n_hc * sizeof(float), align);
    const size_t n_roles = roles.size();

    size_t free_mem = 0;
    size_t total_mem = 0;
    ggml_backend_dev_memory(dev, &free_mem, &total_mem);
    size_t phase_scratch = ffn_requested ? (size_t) 4096 << 20 : 0;
    if (ffn_requested && b1_env_int("LLAMA_B1_FFN_MMID", 1) != 0) {
        const size_t rows = (size_t) std::clamp<int64_t>(b1_env_int("LLAMA_B1_FFN_ROUTED_ROWS", 32768), 8192, 65536);
        uint32_t hidden = 0;
        for (int il = 0; il < n_layer; ++il) {
            hidden = std::max(hidden, model.hparams.n_ff_exp(il));
        }
        // Bound gathered input/output, transform copies, gate/up/GLU temporaries,
        // scalar scales and MMQ quantization storage before borrowing the cache.
        phase_scratch = std::max(phase_scratch, rows * (4*n_embd + 8*hidden + 512) * sizeof(float));
    }
    const size_t keep_default = ffn_requested ? phase_scratch >> 20 : (size_t) std::max<int64_t>(0, default_keep_free_mib(nano_prefill));
    const size_t keep = std::max(phase_scratch, (size_t) std::max<int64_t>(0,
            keep_override_mib >= 0 ? keep_override_mib : (ffn_requested ? b1_env_int("LLAMA_B1_KEEP_FREE_MIB", keep_default) : (int64_t) keep_default)) << 20);

    // [B1-SHX] Stream-1 scratch of one ubatch's shared expert (its input converted for the GEMM, the cuBLAS workspace),
    // reserved out of the free VRAM before the plan takes it; without that headroom the shared expert stays in order.
    shared_overlap_on = false;
    size_t overlap_need = 0;
    if (shared_overlap_enabled() && shexp_width > 0) {
        overlap_need = (size_t) max_tok * (size_t) std::max<int64_t>(n_embd, shexp_width) * sizeof(float) + ((size_t) 8 << 20);
        if (free_mem >= keep + extra_keep + 2 * overlap_need) {
            shared_overlap_on   = true;
            shared_overlap_rows = max_tok;
        }
        LLAMA_LOG_INFO("%s: [B1-SHX] shared-expert side-stream overlap %s (rows %u, scratch %.1f MiB, free %.1f MiB, keep %.1f MiB; LLAMA_B1_SHARED_OVERLAP=0 disables)\n",
                __func__, shared_overlap_on ? "enabled" : "declined: not enough free VRAM", max_tok,
                overlap_need / 1048576.0, free_mem / 1048576.0, (keep + extra_keep) / 1048576.0);
        if (!shared_overlap_on) {
            overlap_need = 0;
        }
    }
    const size_t fresh_avail = std::min(fresh_cap, free_mem > keep + extra_keep + overlap_need ? free_mem - keep - extra_keep - overlap_need : 0);

    // page-cache budget: every pass reads the streamed experts in the same fixed order, the experts kept in RAM from
    // the mmap and the lent layers from the file. When that loop is larger than the RAM free for the page cache,
    // almost every read misses and goes to the disk. So lend only what fits next to the experts kept in RAM (they
    // count only when they are mmap'd file pages). If even those do not fit, the loop misses anyway and fewer passes
    // read less, so there is no cap. Off by default (measured at about 37 GiB MemAvailable: the capped lend split
    // the call into one-ubatch passes and read as much from the disk as the uncapped lend); LLAMA_B1_RAM_MARGIN_MIB
    // >= 0 turns it on with that margin.
    const int64_t ram_margin = b1_env_int("LLAMA_B1_RAM_MARGIN_MIB", -1);
    const int64_t ram_avail  = ram_margin >= 0 ? b1_ram_available() : -1;
    int64_t ram_cap = -1;
    if (ram_avail >= 0) {
        int64_t host_bytes = 0;
        int     paged      = -1; // all host experts come from the same loader: test the first one only
        for (const auto & e : exps) {
            if (!e.resident) {
                paged = paged < 0 ? (int) b1_file_backed(e.home_data) : paged;
                host_bytes += paged ? (int64_t) e.nbytes : 0;
            }
        }
        const int64_t room = ram_avail - (ram_margin << 20) - host_bytes;
        if (room >= 0) {
            ram_cap  = room;
            lend_cap = std::min(lend_cap, (size_t) room);
        }
    }

    // lendable layers, highest first; a layer still holding borrowed data is always lent. A layer lends its
    // VRAM-resident exps tensors only (a mixed layer, such as RAM experts plus an always-on VRAM bank, lends the bank);
    // its RAM tensors stream from RAM as before.
    // Mixed layers lend only with an expert bank loaded or LLAMA_B1_LEND_MIXED=1; otherwise only fully resident
    // layers lend, as before.
    const bool lend_mixed = ggml_moe_bank_any() || b1_env_int("LLAMA_B1_LEND_MIXED", 0) != 0;
    std::vector<int> forced;
    std::vector<int> order;
    for (int il = n_layer - 1; il >= 0; --il) {
        const auto & L = layers[il];
        if (L.res_bytes == 0 || (!L.resident && !lend_mixed)) {
            continue;
        }
        bool any_dirty = false;
        bool lendable  = true;
        for (int ti : L.tensors) {
            if (!exps[ti].resident) {
                continue;
            }
            any_dirty = any_dirty || dirty_flag[ti];
            lendable  = lendable && exps[ti].src.fd >= 0;
        }
        if (any_dirty) {
            forced.push_back(il);
        } else if (lendable) {
            order.push_back(il);
        }
    }

    // group picker: find the largest group that fits (lending allowed up to the cap), then spread the ubatches evenly
    // over the passes that group size needs, and lend as little as that even group size requires. A group larger than
    // the even size takes the same number of passes but carries more ubatches and lends (and later refills) more.
    size_t g_max = group_ub_req == 0 ? nub : std::min<size_t>(group_ub_req, nub);
    const bool adaptive_passes = !ffn_requested && adaptive_passes_enabled(small_card);
    if (adaptive_passes) {
        g_max = cap_pass_group(g_max, max_tok, small_card);
        if (g_max == 0) {
            LLAMA_LOG_WARN("%s: [B1] no ubatch fits the prompt pass cap; using the normal prefill\n", __func__);
            return false;
        }
    }
    bool bounded_host_carry = false;
    step_carry_bytes = carry_bytes;
    step_slot_bytes  = 0;
    for (size_t role : role_max) {
        step_slot_bytes += b1_align_up(role, align);
    }
    bool   found = false;
    size_t g_sel = 0;
    std::vector<int> lent_sel;
    std::vector<std::pair<int, size_t>> place_sel; // per item: (region, offs); region == n_lent_regions -> fresh
    std::vector<std::pair<char *, std::pair<ggml_backend_buffer_t, size_t>>> regs_sel; // base, (buf, size)
    size_t fresh_sel = 0;
    size_t minimum_fresh = SIZE_MAX;

    // the smallest lend (fewest layers, highest first) that fits g ubatches per group; false when none does
    auto try_group = [&](size_t g) -> bool {
        std::vector<size_t> items;
        for (size_t s = 0; s < n_exp_slots(); ++s) {
            for (size_t r = 0; r < n_roles; ++r) {
                items.push_back(role_max[r]);
            }
        }
        if (carry_host) {
            for (size_t j = 0; j < n_host_slots(); ++j) {
                items.push_back(carry_bytes); // [PP12] one VRAM slot (two with [PP12A]); the carries live in pinned host RAM
            }
        } else {
            for (size_t j = 0; j < g; ++j) {
                uint32_t tokens = 0;
                for (size_t u = j; u < nub; u += g) {
                    tokens = std::max(tokens, ub_n[u]);
                }
                items.push_back(b1_align_up((size_t) tokens * n_embd * n_hc * sizeof(float), align));
            }
        }

        size_t ffn_bytes = 0;
        if (ffn_requested && g == nub) {
            size_t tokens = 0;
            for (uint32_t n : ub_n) {
                tokens += n;
            }
            ffn_bytes = 2 * b1_align_up(tokens * n_embd * sizeof(float), align) +
                b1_align_up(tokens * (n_hc + 2 * model.hparams.n_expert_used()) * sizeof(float), align);
        }

        for (size_t k = 0; k <= order.size(); ++k) {
            std::vector<int> lent = forced;
            size_t lent_bytes = 0;
            for (int il : forced) {
                lent_bytes += layers[il].res_bytes;
            }
            bool over_cap = false;
            for (size_t i = 0; i < k; ++i) {
                lent_bytes += layers[order[i]].res_bytes;
                over_cap = over_cap || lent_bytes > lend_cap;
                lent.push_back(order[i]);
            }
            if (over_cap && k > 0) {
                break; // layers still holding borrowed data are lent whatever the cap; new ones only within it
            }

            // the lent spans, merged where they touch (the gap is the previous tensor's own alignment padding)
            std::vector<std::pair<char *, std::pair<ggml_backend_buffer_t, size_t>>> spans;
            for (int il : lent) {
                for (int ti : layers[il].tensors) {
                    const auto & e = exps[ti];
                    if (!e.resident) {
                        continue;
                    }
                    const size_t balign = ggml_backend_buft_get_alignment(ggml_backend_buffer_get_type(e.home_buf));
                    spans.push_back({ (char *) e.home_data, { e.home_buf, b1_align_up(e.alloc, balign) } });
                }
            }
            std::sort(spans.begin(), spans.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
            std::vector<std::pair<char *, std::pair<ggml_backend_buffer_t, size_t>>> merged;
            for (const auto & sp : spans) {
                if (!merged.empty() && merged.back().second.first == sp.second.first &&
                        merged.back().first + merged.back().second.second == sp.first) {
                    merged.back().second.second += sp.second.second;
                } else {
                    merged.push_back(sp);
                }
            }

            std::vector<std::pair<size_t, size_t>> regs;
            for (const auto & m : merged) {
                // a region base must keep the slot alignment
                const size_t skew = (size_t) ((uintptr_t) m.first % align);
                const size_t pad  = skew ? align - skew : 0;
                regs.push_back({ m.second.second > pad ? m.second.second - pad : 0, 0 });
            }
            std::vector<std::pair<int, size_t>> place;
            const std::vector<size_t> left = b1_pack(items, align, regs, place);

            size_t fresh = 0;
            for (size_t i : left) {
                place[i] = { (int) merged.size(), fresh };
                fresh = b1_align_up(fresh + items[i], align);
            }

            minimum_fresh = std::min(minimum_fresh, fresh + ffn_bytes);
            if (fresh <= fresh_avail && ffn_bytes <= fresh_avail - fresh) {
                g_sel     = g;
                lent_sel  = lent;
                place_sel = place;
                regs_sel  = merged;
                fresh_sel = fresh;
                return true;
            }
        }
        return false;
    };

    size_t g_fit = 0;
    one_slot = false;
    // [PP12] host carry: keep one pass over the experts when only the carries keep the whole group out of VRAM.
    // RAM rule: adaptive carries use half the RAM above 5 GiB; the control keeps its 80% budget.
    const char * hc_env = getenv("LLAMA_B1_HOST_CARRY");
    const int64_t host_carry_mode = ffn_requested || chain_part ? 0 :
            (hc_env && *hc_env ? atoll(hc_env) : (nano_prefill ? 1 : 0));
    const size_t host_align = std::max<size_t>(align, (size_t) 65536);
    const size_t host_carry_slot_bytes = b1_align_up(carry_bytes, host_align);
    size_t host_carry_total = 0;
    size_t host_carry_budget = SIZE_MAX;
    for (uint32_t n : ub_n) {
        host_carry_total += b1_align_up((size_t) n * n_embd * n_hc * sizeof(float), host_align);
    }

    // For Nano wide-residual (3 x n_embd F32 = 36 KiB/tok), VRAM macro-chunking (>= 16K tok/pass)
    // eliminates ~2.09 MB/tok of carry PCIe traffic and needs 0 pinned host carry RAM.
    // Fall back to bounded async host carry when free VRAM cannot fit >= 16K tok alongside 2 expert slots,
    // or when LLAMA_B1_HOST_CARRY=2 explicitly forces host carry.
    if (nano_prefill && nub > 1) {
        size_t vram_g_fit = 0;
        std::tuple<size_t, std::vector<int>, std::vector<std::pair<int, size_t>>,
                std::vector<std::pair<char *, std::pair<ggml_backend_buffer_t, size_t>>>, size_t> vram_best;
        if (host_carry_mode < 2) {
            for (size_t g = g_max; g >= 1; --g) {
                if (try_group(g)) {
                    vram_g_fit = g;
                    vram_best  = std::make_tuple(g_sel, lent_sel, place_sel, regs_sel, fresh_sel);
                    break;
                }
            }
        }
        const bool vram_good = vram_g_fit > 0 &&
                (vram_g_fit == g_max || (size_t) vram_g_fit * max_tok >= nano_vram_carry_min_tokens());
        if (vram_good) {
            g_fit = vram_g_fit;
        } else if (host_carry_mode > 0) {
            const int64_t ram_now = b1_ram_available();
            const int64_t ram = ram_now + (carry_pin_spare ? (int64_t) ggml_backend_buffer_get_size(carry_pin_spare) : 0) +
                    (carry_chunk_spare ? (int64_t) carry_chunk_spare->done.load(std::memory_order_acquire) : 0);
            const size_t max_carry = nano_carry_max_bytes();
            const size_t fit = nano_fit_host_carry_group(ram > 0 ? (uint64_t) ram : 0, host_carry_slot_bytes, max_carry, g_max);
            if (fit == 0) {
                LLAMA_LOG_WARN("%s: [NANO-B1] host carry needs at least %.1f MiB pinned RAM (MemAvailable %.1f MiB, 5 GiB floor); "
                        "staying with VRAM carry\n", __func__, host_carry_slot_bytes / 1048576.0, ram / 1048576.0);
            } else {
                const size_t hc_g = fit;
                host_carry_budget = hc_g * host_carry_slot_bytes;
                if (hc_g < nub) {
                    host_carry_total = hc_g * host_carry_slot_bytes;
                    bounded_host_carry = true;
                }
                carry_host = true;
                const char * async_env = getenv("LLAMA_B1_HOST_CARRY_ASYNC");
                const bool want_async  = async_env && *async_env ? (atoll(async_env) > 0) : true;
                const int64_t one_mode = b1_env_int("LLAMA_B1_HOST_CARRY_ONE_SLOT", 1);
                // On Nano wide-residual, async host-carry overlap strictly beats a 2nd expert slot:
                // prefer (2 slots, async) -> (1 slot, async) -> (2 slots, sync) -> (1 slot, sync).
                static constexpr int k_pass_order[4][2] = { {0, 1}, {1, 1}, {0, 0}, {1, 0} };
                for (int idx = 0; g_fit == 0 && idx < 4; ++idx) {
                    const bool try_one   = k_pass_order[idx][0] != 0;
                    const bool try_async = k_pass_order[idx][1] != 0;
                    if ((try_one && one_mode <= 0) || (!try_one && one_mode >= 2)) {
                        continue;
                    }
                    if (try_async && !want_async) {
                        continue;
                    }
                    one_slot    = try_one;
                    carry_async = try_async;
                    if (try_group(hc_g)) {
                        g_fit = hc_g;
                    }
                }
                if (g_fit == 0 || (vram_g_fit >= g_fit && host_carry_mode < 2)) {
                    carry_async = false;
                    carry_host  = false;
                    one_slot    = false;
                    bounded_host_carry = false;
                    if (vram_g_fit > 0) {
                        g_fit = vram_g_fit;
                        std::tie(g_sel, lent_sel, place_sel, regs_sel, fresh_sel) = vram_best;
                    } else {
                        g_fit = 0;
                    }
                }
            }
        }
        if (g_fit == 0 && vram_g_fit > 0) {
            g_fit = vram_g_fit;
            std::tie(g_sel, lent_sel, place_sel, regs_sel, fresh_sel) = vram_best;
        }
    } else if (host_carry_mode > 0 && nub > 1) {
        if (host_carry_mode < 2 && try_group(g_max)) {
            g_fit = g_max;
        } else {
            // fork: a chunked spare may still have untouched pages; free it before sampling RAM.
            if (adaptive_passes) {
                drop_carry_spare();
            }
            const int64_t ram_now = b1_ram_available();
            const int64_t ram = adaptive_passes ? ram_now : ram_now + (carry_pin_spare ? (int64_t) ggml_backend_buffer_get_size(carry_pin_spare) : 0) +
                    (carry_chunk_spare ? (int64_t) carry_chunk_spare->done.load(std::memory_order_acquire) : 0);
            const int64_t room = adaptive_passes ? int64_t(carry_ram_budget(ram > 0 ? uint64_t(ram) : 0)) :
                    (ram > (5LL << 30) ? (ram - (5LL << 30)) / 5 * 4 : 0);
            size_t fit = g_max;
            if (adaptive_passes) {
                fit = fit_carry_group(ram > 0 ? uint64_t(ram) : 0, host_carry_slot_bytes, g_max, max_tok, small_card);
                host_carry_budget = fit * host_carry_slot_bytes;
                if (fit > 0 && fit < nub) {
                    g_max = fit;
                    host_carry_total = g_max * host_carry_slot_bytes;
                    bounded_host_carry = true;
                }
            }
            if ((int64_t) host_carry_total > room || fit == 0) {
                LLAMA_LOG_WARN("%s: [B1] host carry needs %.1f MiB of pinned RAM, only %.1f MiB allowed (MemAvailable %.1f MiB); "
                        "not used\n", __func__, host_carry_total/1048576.0, room/1048576.0, ram/1048576.0);
            } else {
                carry_host = true;
                // [PP12H] LLAMA_B1_HOST_CARRY_ONE_SLOT: 0 = never, 1 = only when two expert slots do not fit, 2 = always.
                // Try (two expert slots, async carry) -> (two, sync) -> (one, async) -> (one, sync); same bytes either way.
                const int64_t one_mode = b1_env_int("LLAMA_B1_HOST_CARRY_ONE_SLOT", 1);
                const bool want_async  = b1_env_int("LLAMA_B1_HOST_CARRY_ASYNC", 0) > 0;
                for (int pass = one_mode >= 2 ? 2 : 0; g_fit == 0 && pass < (one_mode > 0 ? 4 : 2); ++pass) {
                    one_slot    = pass >= 2;
                    carry_async = want_async && pass % 2 == 0;
                    if (!want_async && pass % 2 == 0) {
                        continue;
                    }
                    if (try_group(g_max)) {
                        g_fit = g_max;
                    }
                }
                if (g_fit == 0) {
                    carry_async = false;
                    carry_host = false;
                    one_slot = false;
                    LLAMA_LOG_WARN("%s: [B1] host carry: the expert slots alone do not fit (%.1f MiB free, keeping %zu MiB); "
                            "not used\n", __func__, free_mem/1048576.0, keep >> 20);
                } else {
                    if (want_async && !carry_async) {
                        LLAMA_LOG_WARN("%s: [B1] host carry: no room for a second carry slot; async staging off\n", __func__);
                    }
                    if (one_slot) {
                        LLAMA_LOG_WARN("%s: [B1] host carry: one expert slot (%s); copies wait for the previous layer\n",
                                __func__, one_mode >= 2 ? "forced" : "two do not fit");
                    }
                }
            }
        }
    }
    for (size_t g = g_max; g_fit == 0 && g >= 1; --g) {
        if (try_group(g)) {
            g_fit = g;
            break;
        }
        // fork: ask the cache only for space the full group cannot borrow from resident weights.
        if (borrow_bytes && !adaptive_passes && g == g_max && minimum_fresh != SIZE_MAX) {
            *borrow_bytes = b1_borrow_deficit(minimum_fresh, keep, free_mem);
            if (*borrow_bytes > 0) {
                return false;
            }
        }
    }
    size_t passes = 0;
    if (g_fit > 0) {
        found  = true;
        passes = (nub + g_fit - 1)/g_fit;
        const size_t g_even = (nub + passes - 1)/passes;
        if (g_even < g_fit && !adaptive_passes) {
            // keep the g_fit selection if the smaller group unexpectedly does not pack (first-fit is not monotone)
            const auto keep = std::make_tuple(g_sel, lent_sel, place_sel, regs_sel, fresh_sel);
            if (!try_group(g_even)) {
                std::tie(g_sel, lent_sel, place_sel, regs_sel, fresh_sel) = keep;
            }
        }
    }

    if (!found) {
        if (adaptive_passes && borrow_bytes && minimum_fresh != SIZE_MAX) {
            *borrow_bytes = b1_borrow_deficit(minimum_fresh, keep, free_mem);
        }
        LLAMA_LOG_WARN("%s: [B1] no plan fits: %.1f MiB free VRAM (keeping %zu MiB), carry %.1f MiB per ubatch, "
                "lend cap %.1f MiB; using the normal prefill\n", __func__, free_mem/1048576.0, keep >> 20,
                carry_bytes/1048576.0, lend_cap/1048576.0);
        return false;
    }
    if ((bounded_host_carry || (nano_prefill && g_sel < nub)) && carry_host) {
        bounded_host_carry = bounded_host_carry || (nano_prefill && g_sel < nub);
        host_carry_total = g_sel * host_carry_slot_bytes;
    }
    if (adaptive_passes) {
        size_t pass_tokens = 0;
        for (size_t u = 0; u < g_sel; ++u) { pass_tokens += ub_n[u]; }
        LLAMA_LOG_INFO("%s: [B1] adaptive passes: pass_tokens=%zu ubatches=%zu passes=%zu carry=%s host_MiB=%.1f floor_MiB=5120\n",
                __func__, pass_tokens, g_sel, (nub + g_sel - 1) / g_sel, carry_host ? "host" : "device",
                carry_host ? host_carry_total / 1048576.0 : 0.0);
        if (bounded_host_carry && carry_host) {
            LLAMA_LOG_INFO("%s: [FNGUARD] prompt passes capped at %zu tokens to fit RAM (5 GiB floor)\n",
                    __func__, pass_tokens);
        }
    }

    // check that the borrowed tensors hold their file bytes before overwriting them: the refill copies the file back
    for (int il : lent_sel) {
        for (int ti : layers[il].tensors) {
            auto & e = exps[ti];
            if (!e.resident || verified[ti] || dirty_flag[ti]) {
                continue;
            }
            const size_t n = std::min<size_t>(e.nbytes, 1u << 16);
            std::vector<uint8_t> a(n);
            std::vector<uint8_t> b(n);
            ggml_backend_tensor_get(e.t, a.data(), e.nbytes - n, n);
            if (stg[0][0].used) { ggml_backend_event_synchronize(stg[0][0].ev); }
            if (!b1_read_file(e.src.fd, b.data(), e.src.offs + e.nbytes - n, n, e.src.alignment, stg[0][0].data) || memcmp(a.data(), b.data(), n) != 0) {
                LLAMA_LOG_WARN("%s: [B1] %s: VRAM bytes differ from the file, it cannot be lent; using the normal prefill\n",
                        __func__, ggml_get_name(e.t));
                return false;
            }
            verified[ti] = true;
        }
    }

    // fork: opt in to pageable bank copies; the default uses the file and bounded staging.
    if (b1_env_int("LLAMA_B1_KEEP_BANK_RAM", 0)) {
        size_t kept_bytes = 0;
        for (int il : lent_sel) {
            for (int ti : layers[il].tensors) {
                auto & e = exps[ti];
                if (!e.resident || !e.kept.empty()) {
                    continue;
                }
                const int64_t available = b1_ram_available();
                constexpr int64_t reserve = 16LL << 30;
                if (available < reserve || e.nbytes > (uint64_t) (available - reserve)) {
                    LLAMA_LOG_WARN("%s: [B1] RAM reserve prevents keeping %s; using file reads\n", __func__, ggml_get_name(e.t));
                    continue;
                }
                try {
                    e.kept.resize(e.nbytes);
                } catch (const std::bad_alloc &) {
                    LLAMA_LOG_WARN("%s: [B1] cannot keep %s in RAM; using file reads\n", __func__, ggml_get_name(e.t));
                    continue;
                }
                // Dirty homes hold scratch, so recover their immutable bytes from the file.
                if (dirty_flag[ti]) {
                    if (!b1_read_file(e.src.fd, e.kept.data(), e.src.offs, e.nbytes, e.src.alignment)) {
                        std::vector<char>().swap(e.kept);
                        release_plan();
                        return false;
                    }
                } else {
                    ggml_backend_tensor_get(e.t, e.kept.data(), 0, e.nbytes);
                }
                kept_bytes += e.nbytes;
            }
        }
        LLAMA_LOG_INFO("%s: [B1] kept %.2f GiB of lent weights in pageable RAM\n", __func__, kept_bytes/1073741824.0);
    }

    if (fresh_sel > 0) {
        fresh_buf = ggml_backend_buft_alloc_buffer(buft_dev, fresh_sel);
        if (fresh_buf == nullptr) {
            LLAMA_LOG_WARN("%s: [B1] cannot allocate %.1f MiB of VRAM; using the normal prefill\n", __func__, fresh_sel/1048576.0);
            release_plan();
            return false;
        }
        ggml_backend_buffer_set_usage(fresh_buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }

    g_ub = g_sel;
    const size_t n_regions = regs_sel.size() + (fresh_buf ? 1 : 0);

    ggml_init_params ip = {
        /*.mem_size   =*/ (n_regions + 7*nub + 20) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_meta = ggml_init(ip);
    GGML_ASSERT(ctx_meta != nullptr);

    regions.resize(n_regions);
    for (size_t r = 0; r < regs_sel.size(); ++r) {
        const size_t skew = (size_t) ((uintptr_t) regs_sel[r].first % align);
        const size_t pad  = skew ? align - skew : 0;
        regions[r].buf  = regs_sel[r].second.first;
        regions[r].base = regs_sel[r].first + pad;
        regions[r].size = regs_sel[r].second.second > pad ? regs_sel[r].second.second - pad : 0;
    }
    if (fresh_buf) {
        regions.back().buf  = fresh_buf;
        regions.back().base = (char *) ggml_backend_buffer_get_base(fresh_buf);
        regions.back().size = fresh_sel;
    }
    for (auto & rg : regions) {
        rg.raw = ggml_new_tensor_1d(ctx_meta, GGML_TYPE_I8, (int64_t) std::max<size_t>(rg.size, 1));
        rg.raw->buffer = rg.buf;
        rg.raw->data   = rg.base;
    }

    slot_place.assign(2*n_roles, {});
    carry_place.assign(carry_host ? n_host_slots() : g_sel, {});
    for (size_t i = 0; i < place_sel.size(); ++i) {
        const placement p = { place_sel[i].first, place_sel[i].second };
        GGML_ASSERT(p.region >= 0 && (size_t) p.region < regions.size());
        const size_t n_slot_items = n_exp_slots()*n_roles;
        if (i < n_slot_items) {
            slot_place[i] = p;
            if (one_slot) {
                slot_place[i + n_roles] = p; // [PP12H] slot 1 aliases slot 0; steps only use slot 0
            }
        } else if (i < n_slot_items + carry_place.size()) {
            carry_place[i - n_slot_items] = p;
        }
    }

    carries.resize(nub);
    for (size_t u = 0; u < nub; ++u) {
        const placement & p = carry_place[carry_host ? u % n_host_slots() : u % g_sel];
        ggml_tensor * t = model.graph_family() == LLM_ARCH_NEMOCHONK
            ? ggml_new_tensor_2d(ctx_meta, GGML_TYPE_F32, n_hc, n_embd * ub_n[u])
            : ggml_new_tensor_3d(ctx_meta, GGML_TYPE_F32, n_embd, n_hc, ub_n[u]);
        t->buffer = regions[p.region].buf;
        t->data   = regions[p.region].base + p.offs;
        ggml_format_name(t, "b1_carry_%zu", u);
        carries[u] = t;
    }

    if (carry_host) {
        const int64_t t_alloc0 = ggml_time_us();
        carry_host_offs.resize(nub);
        std::vector<size_t> carry_ub_nbytes(nub);
        std::vector<size_t> unique_slot_sizes;
        if (bounded_host_carry) {
            unique_slot_sizes.assign(g_sel, host_carry_slot_bytes);
            for (size_t u = 0; u < nub; ++u) {
                carry_ub_nbytes[u] = (size_t) ub_n[u] * n_embd * n_hc * sizeof(float);
                carry_host_offs[u] = (u % g_sel) * host_carry_slot_bytes;
            }
        } else {
            unique_slot_sizes.reserve(nub);
            size_t offs = 0;
            for (size_t u = 0; u < nub; ++u) {
                const size_t nb = (size_t) ub_n[u] * n_embd * n_hc * sizeof(float);
                const size_t sz = b1_align_up(nb, host_align);
                carry_ub_nbytes[u] = nb;
                carry_host_offs[u] = offs;
                unique_slot_sizes.push_back(sz);
                offs += sz;
            }
        }
        ggml_backend_buffer_type_t buft_host = ggml_backend_dev_host_buffer_type(dev);
        bool reused = false;
        const char * chunked_env = getenv("LLAMA_B1_CARRY_PIN_CHUNKED");
        const bool chunked = chunked_env && *chunked_env ? (atoll(chunked_env) > 0) : nano_prefill;
        const size_t pin_chunk_target = (size_t) std::clamp<int64_t>(b1_env_int("LLAMA_B1_CARRY_PIN_CHUNK_MB", 32), 2, 1024) << 20;
        if (chunked && carry_chunk_spare && carry_chunk_spare->size >= host_carry_total &&
                carry_chunk_spare->size <= host_carry_budget &&
                carry_pin_chunks_cover(carry_chunk_spare->chunks, carry_host_offs, carry_ub_nbytes)) {
            carry_chunk     = std::move(carry_chunk_spare); // [PINCH] same call; its helper may still be pinning
            carry_host_buf  = carry_chunk->buf;
            reused = true;
        } else if (carry_pin_spare && ggml_backend_buffer_get_size(carry_pin_spare) >= host_carry_total &&
                ggml_backend_buffer_get_size(carry_pin_spare) <= host_carry_budget &&
                ggml_backend_buffer_get_type(carry_pin_spare) == buft_host) {
            carry_host_buf  = carry_pin_spare; // [PINRE] same call, already pinned
            carry_pin_spare = nullptr;
            reused = true;
        } else {
            drop_carry_spare();
            auto pin_chunks = chunked ? plan_carry_pin_chunks(unique_slot_sizes, pin_chunk_target) : std::vector<std::pair<size_t, size_t>>{};
            if (chunked && buft_host && carry_chunk_alloc(host_carry_total, std::move(pin_chunks))) {
                carry_host_buf = carry_chunk->buf;
            } else {
                carry_host_buf = buft_host ? ggml_backend_buft_alloc_buffer(buft_host, host_carry_total) : nullptr;
            }
        }
        if (carry_host_buf == nullptr) {
            LLAMA_LOG_WARN("%s: [B1] cannot pin %.1f MiB of host RAM for the carries; using the normal prefill\n",
                    __func__, host_carry_total/1048576.0);
            release_plan();
            return false;
        }
        st.bytes_carry_host = host_carry_total;
        carry_pend[0] = carry_pend[1] = SIZE_MAX;
        if (carry_async) {
            backend_carry = ggml_backend_dev_init(dev, nullptr);
            bool ok = backend_carry != nullptr;
            for (int i = 0; ok && i < 2; ++i) {
                ev_cload[i]  = ggml_backend_event_new(dev);
                ev_cdone[i]  = ggml_backend_event_new(dev);
                ev_cstore[i] = ggml_backend_event_new(dev);
                ok = ev_cload[i] && ev_cdone[i] && ev_cstore[i];
            }
            if (!ok) {
                LLAMA_LOG_WARN("%s: [B1] host carry: cannot create the carry stream/events; using the normal prefill\n", __func__);
                release_plan();
                return false;
            }
            ggml_backend_synchronize(backend_carry); // create the stream on this thread
        }
        LLAMA_LOG_WARN("%s: [B1] host carry: %.1f MiB pinned for %zu ubatches in %.0f ms%s, %zu VRAM carry slot(s) of %.1f MiB%s "
                "(total host carry pool %.1f MiB)\n", __func__, host_carry_total/1048576.0, nub,
                (ggml_time_us() - t_alloc0)/1000.0,
                reused ? " (reused from the previous plan)" : carry_chunk ? " (chunked pin running on a helper thread)" : "",
                n_host_slots(), carry_bytes/1048576.0,
                carry_async ? ", async staging stream" : "", host_carry_total/1048576.0);
    }

    if (ffn_requested && g_sel == nub) {
        uint32_t tokens = 0;
        for (uint32_t n : ub_n) {
            tokens += n;
        }
        const uint32_t used = model.hparams.n_expert_used();
        const size_t sizes[] = {
            b1_align_up((size_t) tokens * n_embd * sizeof(float), align),
            b1_align_up((size_t) tokens * n_embd * sizeof(float), align),
            b1_align_up((size_t) tokens * (n_hc + 2*used) * sizeof(float), align),
        };
        for (size_t bytes : sizes) {
            auto * buf = ggml_backend_buft_alloc_buffer(buft_dev, bytes);
            if (!buf) {
                LLAMA_LOG_WARN("%s: [B1] packed FFN allocation failed; use normal prefill\n", __func__);
                release_plan();
                return false;
            }
            ffn_buffers.push_back(buf);
            st.bytes_fresh += bytes;
        }
        ffn_all = std::make_unique<llm_b1_ffn>();
        auto make = [&](ggml_type type, int64_t d0, int64_t d1, size_t item, size_t offset) {
            auto * t = ggml_new_tensor_2d(ctx_meta, type, d0, d1);
            t->buffer = ffn_buffers[item];
            t->data = (char *) ggml_backend_buffer_get_base(t->buffer) + offset;
            return t;
        };
        ffn_all->input = make(GGML_TYPE_F32, n_embd, tokens, 0, 0);
        ffn_all->output = make(GGML_TYPE_F32, n_embd, tokens, 1, 0);
        ffn_all->inject = make(GGML_TYPE_F32, n_hc, tokens, 2, 0);
        ffn_all->ids = make(GGML_TYPE_I32, used, tokens, 2, (size_t) tokens * n_hc * sizeof(float));
        ffn_all->weights = make(GGML_TYPE_F32, used, tokens, 2, (size_t) tokens * (n_hc + used) * sizeof(float));
        ffn_all->max_rows = (uint32_t) std::clamp<int64_t>(b1_env_int("LLAMA_B1_FFN_MAX_ROWS", 8192), 256, 16384);
        ffn_all->grouped_mmid = b1_env_int("LLAMA_B1_FFN_MMID", 1) != 0 && model.hparams.n_expert <= 1024;
        ffn_all->routed_rows = (uint32_t) std::clamp<int64_t>(b1_env_int("LLAMA_B1_FFN_ROUTED_ROWS", 32768), 8192, 65536);
        uint32_t offset = 0;
        for (uint32_t n : ub_n) {
            auto view = std::make_unique<llm_b1_ffn>();
            auto slice = [&](ggml_tensor * base) {
                auto * t = ggml_new_tensor_2d(ctx_meta, base->type, base->ne[0], n);
                t->buffer = base->buffer;
                t->data = (char *) base->data + offset * base->nb[1];
                return t;
            };
            view->input = slice(ffn_all->input);
            view->output = slice(ffn_all->output);
            view->inject = slice(ffn_all->inject);
            view->ids = slice(ffn_all->ids);
            view->weights = slice(ffn_all->weights);
            ffn_views.push_back(std::move(view));
            offset += n;
        }
        LLAMA_LOG_INFO("%s: [B1] whole-prompt expert GEMMs enabled: %u tokens, %.1f MiB routing scratch, max %u rows per expert piece\n",
                __func__, tokens, (double) tokens * (2*n_embd + n_hc + 2*used) * sizeof(float) / 1048576.0, ffn_all->max_rows);
    }

    // [B1SPLIT] nothing is saved when memory is lent (the model file holds the bytes). On several GPUs only the
    // tensors a slot or a carry of this plan lands on turn dirty: the others keep their bytes and need no restore.
    // Not with LLAMA_B1_LEND_SCRATCH, which lets the layer graph write anywhere else in the lent regions.
    const bool by_range = chain_part && b1_env_int("LLAMA_B1_LEND_SCRATCH", 0) == 0;
    std::vector<std::pair<uintptr_t, size_t>> written;
    if (by_range) {
        for (size_t i = 0; i < slot_place.size(); ++i) {
            const placement & p = slot_place[i];
            written.push_back({ (uintptr_t) regions[p.region].base + p.offs, role_max[i % n_roles] });
        }
        for (const placement & p : carry_place) {
            written.push_back({ (uintptr_t) regions[p.region].base + p.offs, carry_bytes });
        }
    }

    lent_layer.assign(n_layer, false);
    for (int il : lent_sel) {
        lent_layer[il] = true;
        for (int ti : layers[il].tensors) {
            if (!exps[ti].resident) {
                continue;
            }
            if (!dirty_flag[ti] &&
                    (!by_range || range_overwritten((uintptr_t) exps[ti].home_data, exps[ti].alloc, written))) {
                dirty_flag[ti] = true;
                dirty_tensors.push_back(ti);
            }
            st.bytes_lent += exps[ti].alloc;
        }
    }
    st.bytes_fresh += fresh_sel;
    fresh_last = fresh_sel;
    for (size_t j = 0; j < (carry_host ? n_host_slots() : g_sel); ++j) {
        uint32_t tokens = 0;
        for (size_t u = j; u < nub; u += g_sel) {
            tokens = std::max(tokens, ub_n[u]);
        }
        st.bytes_carry += b1_align_up((size_t) tokens * n_embd * n_hc * sizeof(float), align);
    }

    // the streamed layers in call order
    const size_t n_grp = (nub + g_sel - 1)/g_sel;
    grp_first.clear();
    for (size_t g = 0; g < n_grp; ++g) {
        grp_first.push_back(g*g_sel);
        for (int il = 0; il < n_layer; ++il) {
            if (own_streamed(il)) {
                steps.push_back({ il, one_slot ? 0 : (int) (steps.size() % 2) });
            }
        }
    }

    if (!chain_part && (steps.empty() || final_l0() == 0)) {
        LLAMA_LOG_WARN("%s: [B1] no expert layer needs streaming; using the normal prefill\n", __func__);
        release_plan();
        return false;
    }

    LLAMA_LOG_WARN("%s: [B1] plan: %zu ubatches (max %u tokens), largest fitting group %zu (asked %zu) -> %zu passes "
            "of g = %zu, %zu layer streams, lent %zu layers (%.1f MiB, cap %.1f MiB), fresh %.1f MiB, carry %.1f MiB, "
            "free before %.1f MiB, RAM free %.1f MiB, RAM lend cap %.1f MiB, last layer %s\n", __func__,
            nub, max_tok, g_fit, g_max, n_grp, g_sel, steps.size(), lent_sel.size(), st.bytes_lent/1048576.0,
            lend_cap == SIZE_MAX ? -1.0 : lend_cap/1048576.0, fresh_sel/1048576.0, st.bytes_carry/1048576.0,
            free_mem/1048576.0, ram_avail < 0 ? -1.0 : ram_avail/1048576.0, ram_cap < 0 ? -1.0 : ram_cap/1048576.0,
            own_streamed(hi_ - 1) ? "streamed" : "not streamed");

    if (b1_env_int("LLAMA_B1_CHECK_COPY", 0)) {
        // The untimed checker must cover the whole plan, not just one positive read.
        for (size_t k = 0; k < steps.size(); ++k) {
            const int il = steps[k].il;
            size_t bytes = 0;
            for (int ti : layers[il].tensors) {
                if (tensor_streamed(il, exps[ti])) { bytes += exps[ti].nbytes; }
            }
            LLAMA_LOG_WARN("%s: [B1] copy expected: layer=%d step=%zu bytes=%zu\n", __func__, il, k, bytes);
        }
    }

    pass_start_us.assign(n_grp, 0);
    pass_wall_us.assign(n_grp, 0);
    pass_compute_us.assign(n_grp, 0);
    pass_copy_ms.assign(n_grp, 0);
    pass_wait_ms.assign(n_grp, 0);
    pass_bytes.assign(n_grp, 0);
    if (!defer_streaming) {
        start_streaming();
    }
    return true;
}

void llama_b1::start_streaming() {
    if (next) {
        next->start_streaming();
    }
    if (chain_part && steps.empty()) {
        return; // every layer of this GPU stays resident
    }
    GGML_ASSERT(reserve_layer < 0 && cur_step < 0 && workers.empty() && !coord.joinable());
    GGML_ASSERT(!steps.empty());
    stop = false;
    io_error = false;
    for (int w = 0; w < n_workers; ++w) {
        workers.emplace_back(&llama_b1::worker, this, w);
        llama_thread_off_caller_cpu(workers.back());
    }
    coord = std::thread(&llama_b1::coordinator, this);
    llama_thread_off_caller_cpu(coord);
}

void llama_b1::reserve_layer_bind(int il) {
    GGML_ASSERT(il >= 0 && il < n_layer && reserve_layer < 0 && cur_step < 0);
    GGML_ASSERT(workers.empty() && !coord.joinable());
    reserve_layer = il;
    for (int ti : layers[il].tensors) {
        auto & e = exps[ti];
        if (tensor_streamed(il, e) && layer_streamed(il)) {
            const placement & p = slot_place[e.role]; // real slot zero, contents are never read
            e.t->buffer = regions[p.region].buf;
            e.t->data = regions[p.region].base + p.offs;
            e.t->nb[2] = e.t->nb[1] * e.t->ne[1];
            e.t->nb[3] = e.t->nb[2] * e.t->ne[2];
        }
    }
}

void llama_b1::reserve_layer_restore() {
    if (reserve_layer >= 0) {
        for (int ti : layers[reserve_layer].tensors) {
            auto & e = exps[ti];
            e.t->buffer = e.home_buf;
            e.t->data = e.home_data;
            e.t->nb[2] = e.home_nb2;
            e.t->nb[3] = e.home_nb2 * e.t->ne[2];
        }
        reserve_layer = -1;
    }
}

bool llama_b1::layer_streamed(int il) const {
    return next && il >= hi_ ? next->layer_streamed(il) : own_streamed(il);
}

bool llama_b1::own_streamed(int il) const {
    if (il < 0 || il >= n_layer || layers[il].tensors.empty()) {
        return false;
    }
    if (lent_layer[il]) {
        return true;
    }
    // the last layer's FFN runs on the output rows only; with few of them the normal path computes its RAM experts
    // on the CPU, so they stay home and the layer is not streamed
    return !layers[il].resident && !(final_home_ && il == n_layer - 1);
}

bool llama_b1::host_rows_on_gpu(int64_t rows) const {
    for (const auto & e : exps) {
        if (e.resident) {
            continue;
        }
        // the batch size the device's offload test reads from a MUL_MAT_ID node: ne[2] rows
        ggml_tensor op = {};
        op.op     = GGML_OP_MUL_MAT_ID;
        op.type   = GGML_TYPE_F32;
        op.ne[0]  = e.t->ne[1];
        op.ne[1]  = 1;
        op.ne[2]  = rows;
        op.ne[3]  = 1;
        op.src[0] = e.t;
        return ggml_backend_dev_offload_op(dev, &op);
    }
    return true;
}

void llama_b1::ubatch_home(int il, bool home) {
    if (next && il >= hi_) {
        next->ubatch_home(il, home);
        return;
    }
    if (cur_step < 0 || steps[cur_step].il != il) {
        return;
    }
    const int    slot    = steps[cur_step].slot;
    const size_t n_roles = roles.size();
    for (int ti : layers[il].tensors) {
        auto & e = exps[ti];
        // a lent tensor's home VRAM holds scratch now; its slot copy runs the same kernels the home copy would
        if (e.resident) {
            continue;
        }
        if (home) {
            e.t->buffer = e.home_buf;
            e.t->data   = e.home_data;
            e.t->nb[2] = e.home_nb2;
            e.t->nb[3] = e.home_nb2 * e.t->ne[2];
        } else {
            const placement & p = slot_place[slot*n_roles + e.role];
            e.t->buffer = regions[p.region].buf;
            e.t->data   = regions[p.region].base + p.offs;
            e.t->nb[2] = e.t->nb[1] * e.t->ne[1];
            e.t->nb[3] = e.t->nb[2] * e.t->ne[2];
        }
    }
}

int32_t llama_b1::final_l0() const {
    if (next) {
        return next->final_l0();
    }
    int32_t l0 = n_layer - 1;
    while (l0 > lo_ && !layer_streamed(l0) && !layer_streamed(l0 - 1)) {
        --l0;
    }
    return l0;
}

int32_t llama_b1::range_end(int32_t l0) const {
    if (next && l0 >= hi_) {
        return next->range_end(l0);
    }
    if (ffn_enabled() || layer_streamed(l0)) {
        return l0 + 1;
    }
    const int32_t lf = next ? hi_ : final_l0();
    int32_t l1 = l0 + 1;
    while (l1 < lf && !layer_streamed(l1)) {
        ++l1;
    }
    return l1;
}

ggml_tensor * llama_b1::carry(size_t ub) {
    return next ? next->carry(ub) : own_carry(ub);
}

void llama_b1::hand_over(int32_t l, size_t ub0, size_t ub1) {
    if (!next) {
        return;
    }
    if (l != hi_) {
        next->hand_over(l, ub0, ub1);
        return;
    }
    // this GPU's layers wrote the carries: wait for them, copy, and wait again before the next GPU reads them
    ggml_backend_synchronize(backend_gpu);
    ggml_backend_synchronize(next->backend_gpu); // it may still be reading the previous group's carries
    for (size_t u = ub0; u < ub1; ++u) {
        ggml_backend_tensor_copy(own_carry(u), next->own_carry(u));
    }
    ggml_backend_synchronize(next->backend_gpu);
    if (ub1 == ub_n.size() && prompt_end) {
        pass_wall_us.back() = ggml_time_us() - pass_start_us.back(); // this GPU's part of the last pass ends here
        end_one(false); // this GPU has no prompt work left
        start_restore();
    }
}

ggml_tensor * llama_b1::own_carry(size_t ub) {
    GGML_ASSERT(ub < carries.size());
    return carries[ub];
}

void llama_b1::carry_load(size_t ub) {
    GGML_ASSERT(carry_host && carry_host_buf && ub < carries.size() && ub < carry_host_offs.size());
    if (carry_async) {
        const size_t s = ub % 2;
        if (carry_pend[s] != ub) {
            carry_fetch(ub);
        }
        carry_pend[s] = SIZE_MAX;
        ggml_backend_event_wait(backend_gpu, ev_cload[s]);
        return;
    }
    const size_t n = ggml_nbytes(carries[ub]);
    carry_pin_wait(ub);
    ggml_backend_tensor_set_async(backend_gpu, carries[ub],
            (const char *) ggml_backend_buffer_get_base(carry_host_buf) + carry_host_offs[ub], 0, n);
    st.bytes_carry_h2d += n;
}

void llama_b1::carry_fetch(size_t ub) {
    const size_t s = ub % 2;
    const size_t n = ggml_nbytes(carries[ub]);
    ggml_backend_event_wait(backend_carry, ev_cdone[s]); // the graphs that used the slot are done with it
    carry_pin_wait(ub);
    ggml_backend_tensor_set_async(backend_carry, carries[ub],
            (const char *) ggml_backend_buffer_get_base(carry_host_buf) + carry_host_offs[ub], 0, n);
    ggml_backend_event_record(ev_cload[s], backend_carry);
    carry_pend[s] = ub;
    st.bytes_carry_h2d += n;
}

void llama_b1::carry_prefetch(size_t ub) {
    if (!carry_host || !carry_async || ub >= carries.size()) {
        return;
    }
    const size_t s = ub % 2;
    if (carry_pend[s] != SIZE_MAX) {
        return; // already issued (or an unconsumed load still owns the slot)
    }
    carry_fetch(ub);
}

void llama_b1::carry_write_begin(size_t ub) {
    if (!carry_host || !carry_async) {
        return;
    }
    // the graph overwrites the slot: wait until the slot's previous ubatch reached host RAM
    ggml_backend_event_wait(backend_gpu, ev_cstore[ub % 2]);
}

void llama_b1::carry_load_final(size_t ub) {
    if (carry_async) {
        const size_t first = ub - ub % g_ub;
        const size_t end   = group_end(ub);
        if (ub > first) {
            ggml_backend_event_record(ev_cdone[(ub - 1) % 2], backend_gpu); // ubatch ub-1's final graph is submitted
        }
        if (ub + 1 < end) {
            carry_prefetch(ub + 1); // the slot ub-1 used
        }
    }
    carry_load(ub);
}

void llama_b1::carry_async_free() {
    if (backend_carry) {
        ggml_backend_synchronize(backend_carry);
    }
    for (int i = 0; i < 2; ++i) {
        for (auto * e : { &ev_cload[i], &ev_cdone[i], &ev_cstore[i] }) {
            if (*e) {
                ggml_backend_event_free(*e);
                *e = nullptr;
            }
        }
        carry_pend[i] = SIZE_MAX;
    }
    if (backend_carry) {
        ggml_backend_free(backend_carry);
        backend_carry = nullptr;
    }
}

void llama_b1::carry_store(size_t ub) {
    GGML_ASSERT(carry_host && carry_host_buf && ub < carries.size() && ub < carry_host_offs.size());
    if (carry_async) {
        const size_t s = ub % 2;
        const size_t n = ggml_nbytes(carries[ub]);
        ggml_backend_event_record(ev_cdone[s], backend_gpu);
        ggml_backend_event_wait(backend_carry, ev_cdone[s]);
        carry_pin_wait(ub);
        ggml_backend_tensor_get_async(backend_carry, carries[ub],
                (char *) ggml_backend_buffer_get_base(carry_host_buf) + carry_host_offs[ub], 0, n);
        ggml_backend_event_record(ev_cstore[s], backend_carry);
        st.bytes_carry_d2h += n;
        return;
    }
    const size_t n = ggml_nbytes(carries[ub]);
    carry_pin_wait(ub);
    ggml_backend_tensor_get_async(backend_gpu, carries[ub],
            (char *) ggml_backend_buffer_get_base(carry_host_buf) + carry_host_offs[ub], 0, n);
    st.bytes_carry_d2h += n;
}

bool llama_b1::tensor_streamed(int il, const exps_tensor & e) const {
    return !e.resident || lent_layer[il];
}

void llama_b1::push_tensor_pieces(std::vector<piece> & ps, const exps_tensor & e, region * dst, size_t dst_offs, bool from_file) const {
    const size_t expert_bytes = e.t->nb[1] * e.t->ne[1];
    size_t n_holes = 0;
    (void) ggml_moe_bank_holes(&n_holes);
    // Bulk hole uploads already split cold spans from zero-filled bank bytes in resident_copy.
    // Let them span experts to avoid one worker/registry/stream-lock round trip per expert.
    // Permanent GPU spans still need expert boundaries for resident_lookup; strided sources do too.
    const bool bulk_holes = n_holes > 0 && (bank_stage || b1_env_int("GGML_MOE_BANK_HOLES_BULK", 0) == 1);
    const bool permanent = !from_file && (ggml_moe_cache_has_residents() || (n_holes > 0 && !bulk_holes) ||
            b1_env_int("LLAMA_PP_KEEP_EXPERTS", 0) != 0);
    for (size_t off = 0; off < e.nbytes;) {
        piece p;
        const bool strided = !from_file && e.home_nb2 != expert_bytes;
        // per-expert pieces: a resident or dropped bank expert is then one whole piece for the device-side copy
        const size_t source_off = strided ? (off / expert_bytes) * e.home_nb2 + off % expert_bytes : off;
        p.src_host = from_file ? nullptr : (const char *) e.home_data + source_off;
        p.src_kept = from_file && !e.kept.empty() ? e.kept.data() + off : nullptr;
        p.fd       = e.src.fd;
        p.alignment = e.src.alignment;
        p.src_offs = e.src.offs + off;
        p.dst      = dst;
        p.dst_offs = dst_offs + off;
        p.len      = std::min(direct && !from_file && !bulk_holes ? direct_piece : piece_bytes, e.nbytes - off);
        if (strided || permanent) { p.len = std::min(p.len, expert_bytes - off % expert_bytes); }
        ps.push_back(p);
        off += p.len;
    }
}

bool llama_b1::run_pieces(std::vector<piece> && ps) {
    {
        std::lock_guard<std::mutex> lk(mtx);
        queue       = std::move(ps);
        queue_head  = 0;
        pieces_left = queue.size();
    }
    cv.notify_all();
    std::unique_lock<std::mutex> lk(mtx);
    cv.wait(lk, [&] { return stop || pieces_left == 0; });
    return !stop && !io_error;
}

void llama_b1::coordinator() {
    const size_t n_roles = roles.size();
    for (size_t k = 0; k < steps.size(); ++k) {
        {
            std::unique_lock<std::mutex> lk(mtx);
            // the slot of step k is free once step k - n_exp_slots() ran (k-2 with two slots, k-1 with one)
            cv.wait(lk, [&] { return stop || k < n_exp_slots() || n_freed + n_exp_slots() >= k + 1; });
            if (stop) {
                return;
            }
        }

        const int il   = steps[k].il;
        const int slot = steps[k].slot;
        if (k >= n_exp_slots()) {
            std::lock_guard<std::mutex> ls(mtx_stream);
            ggml_backend_event_wait(backend_copy, ev_free[slot]);
        }

        std::vector<piece> ps;
        for (int ti : layers[il].tensors) {
            const auto & e = exps[ti];
            if (!tensor_streamed(il, e)) {
                continue;
            }
            const placement & p = slot_place[slot*n_roles + e.role];
            push_tensor_pieces(ps, e, &regions[p.region], p.offs, lent_layer[il] && e.resident);
        }
        const size_t pass = k / (steps.size() / grp_first.size());
        for (const auto & piece : ps) {
            pass_bytes[pass] += piece.len;
        }
        const int64_t t_copy0 = ggml_time_us();
        if (!run_pieces(std::move(ps))) {
            std::lock_guard<std::mutex> lk(mtx);
            io_error = true;
            cv.notify_all();
            return;
        }

        const double copy_ms = (ggml_time_us() - t_copy0) / 1000.0;
        st.t_copy_submit_ms += copy_ms;
        pass_copy_ms[pass] += copy_ms;
        {
            std::lock_guard<std::mutex> ls(mtx_stream);
            for (int ti : layers[il].tensors) {
                const auto & e = exps[ti];
                if (!tensor_streamed(il, e) || e.alloc <= e.nbytes) {
                    continue;
                }
                // the row padding past the data must read as zeros (see init_tensor of the CUDA buffer)
                const placement & p = slot_place[slot*n_roles + e.role];
                ggml_backend_tensor_set_async(backend_copy, regions[p.region].raw, zero_data, p.offs + e.nbytes, e.alloc - e.nbytes);
            }
            ggml_backend_event_record(ev_ready[slot], backend_copy);
        }

        {
            std::lock_guard<std::mutex> lk(mtx);
            n_ready = k + 1;
        }
        cv.notify_all();
    }
}

static const ggml_moe_bank_hole * b1_first_hole(uintptr_t begin, const ggml_moe_bank_hole ** end) {
    size_t n = 0;
    const ggml_moe_bank_hole * holes = ggml_moe_bank_holes(&n);
    *end = holes ? holes + n : nullptr;
    return holes ? std::lower_bound(holes, holes + n, begin,
            [](const ggml_moe_bank_hole & h, uintptr_t v) { return h.end <= v; }) : nullptr;
}

static bool b1_touches_holes(const char * src, size_t len) {
    const ggml_moe_bank_hole * end = nullptr;
    const ggml_moe_bank_hole * it = b1_first_hole((uintptr_t) src, &end);
    return it && it != end && it->begin < (uintptr_t) src + len;
}

static void b1_gather_holes(char * dst, const char * src, size_t len) {
    const uintptr_t begin = (uintptr_t) src, last = begin + len;
    const ggml_moe_bank_hole * end = nullptr;
    uintptr_t cursor = begin;
    for (const ggml_moe_bank_hole * it = b1_first_hole(begin, &end); it && it != end && it->begin < last; ++it) {
        const uintptr_t first = std::max(begin, it->begin), stop = std::min(last, it->end);
        if (cursor < first) { memcpy(dst + (cursor - begin), (const void *) cursor, first - cursor); }
        memset(dst + (first - begin), 0, stop - first);
        cursor = stop;
    }
    if (cursor < last) { memcpy(dst + (cursor - begin), (const void *) cursor, last - cursor); }
}

void llama_b1::worker(int w) {
    int b = 0;
    while (true) {
        piece p;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&] { return stop || queue_head < queue.size(); });
            if (stop) {
                return;
            }
            p = queue[queue_head++];
        }

        if (p.src_host && bank_stage && p.len <= piece_bytes && b1_touches_holes(p.src_host, p.len)) {
            auto & s = stg[w][b];
            b ^= 1;
            if (s.used) {
                ggml_backend_event_synchronize(s.ev);
            }
            // read only the kept bytes (dropped ranges were released) and zero the rest, outside the stream lock
            b1_gather_holes(s.data, p.src_host, p.len);
            {
                std::lock_guard<std::mutex> ls(mtx_stream);
                ggml_backend_tensor_set_async(backend_copy, p.dst->raw, s.data, p.dst_offs, p.len);
                ggml_backend_event_record(s.ev, backend_copy);
                s.used = true;
            }
            std::lock_guard<std::mutex> lk(mtx);
            st.bytes_h2d += p.len;
            if (--pieces_left == 0) { cv.notify_all(); }
            continue;
        }

        if (p.src_host) {
            std::lock_guard<std::mutex> ls(mtx_stream);
            if (ggml_moe_cache_resident_copy(backend_copy, p.dst->raw, p.dst_offs, p.src_host, p.len)) {
                std::lock_guard<std::mutex> lk(mtx);
                st.bytes_d2d += p.len;
                if (--pieces_left == 0) { cv.notify_all(); }
                continue;
            }
        }

        if (p.src_host && direct) {
            // the arena is registered with CUDA: the DMA engine reads it in place
            ggml_moe_cache_host_restore(p.src_host, p.len);
            {
                std::lock_guard<std::mutex> ls(mtx_stream);
                ggml_backend_tensor_set_async(backend_copy, p.dst->raw, p.src_host, p.dst_offs, p.len);
            }
            std::lock_guard<std::mutex> lk(mtx);
            st.bytes_h2d += p.len;
            if (--pieces_left == 0) { cv.notify_all(); }
            continue;
        }

        auto & s = stg[w][b];
        b ^= 1;
        if (s.used) {
            ggml_backend_event_synchronize(s.ev);
        }

        bool ok = true;
        if (p.src_kept) {
            memcpy(s.data, p.src_kept, p.len);
        } else if (p.src_host) {
            ggml_moe_cache_host_restore(p.src_host, p.len);
            memcpy(s.data, p.src_host, p.len);
        } else {
            ok = p.fd >= 0 && b1_read_file(p.fd, s.data, p.src_offs, p.len, p.alignment);
        }

        if (ok) {
            std::lock_guard<std::mutex> ls(mtx_stream);
            ggml_backend_tensor_set_async(backend_copy, p.dst->raw, s.data, p.dst_offs, p.len);
            ggml_backend_event_record(s.ev, backend_copy);
            s.used = true;
        }

        {
            std::lock_guard<std::mutex> lk(mtx);
            if (ok) {
                st.bytes_h2d += p.len;
            } else {
                io_error = true;
            }
            if (--pieces_left == 0 || !ok) {
                cv.notify_all();
            }
        }
    }
}

void llama_b1::stop_threads() {
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop = true;
    }
    cv.notify_all();
    if (coord.joinable()) {
        coord.join();
    }
    for (auto & t : workers) {
        if (t.joinable()) {
            t.join();
        }
    }
    workers.clear();
    {
        std::lock_guard<std::mutex> lk(mtx);
        stop = false;
    }
}

bool llama_b1::layer_begin(int il) {
    if (next && il >= hi_) {
        return next->layer_begin(il);
    }
    if (step_next_begin >= steps.size() || steps[step_next_begin].il != il) {
        return true; // resident and not lent: nothing to stream
    }
    const size_t k = step_next_begin;
    const int slot = steps[k].slot;

    const int64_t t0 = ggml_time_us();
    if (t_first_begin_us == 0) {
        t_first_begin_us = t0;
    }
    {
        std::unique_lock<std::mutex> lk(mtx);
        cv.wait(lk, [&] { return io_error || n_ready > k; });
        if (io_error) {
            LLAMA_LOG_ERROR("%s: [B1] reading the experts of layer %d failed\n", __func__, il);
            return false;
        }
    }
    const double wait_ms = (ggml_time_us() - t0)/1000.0;
    st.t_wait_ms += wait_ms;
    pass_wait_ms[k / (steps.size() / grp_first.size())] += wait_ms;

    ggml_backend_event_wait(backend_gpu, ev_ready[slot]);

    const size_t n_roles = roles.size();
    // fork: untimed copy checks cover pieces that span bank holes and expert boundaries.
    if (b1_env_int("LLAMA_B1_CHECK_COPY", 0)) {
        ggml_backend_event_synchronize(ev_ready[slot]);
        std::vector<uint8_t> actual(1u << 20), expected(actual.size());
        size_t checked = 0;
        for (int ti : layers[il].tensors) {
            const auto & e = exps[ti];
            if (!tensor_streamed(il, e)) { continue; }
            if (e.src.fd < 0) {
                LLAMA_LOG_ERROR("%s: [B1] copy check needs file bytes for %s\n", __func__, ggml_get_name(e.t));
                return false;
            }
            const placement & p = slot_place[slot*n_roles + e.role];
            const size_t expert_bytes = e.t->nb[1] * e.t->ne[1];
            for (size_t off = 0; off < e.nbytes;) {
                const size_t n = std::min({actual.size(), e.nbytes - off, expert_bytes - off % expert_bytes});
                if (!b1_read_file(e.src.fd, expected.data(), e.src.offs + off, n, e.src.alignment)) {
                    LLAMA_LOG_ERROR("%s: [B1] copy check cannot read %s at %zu\n", __func__, ggml_get_name(e.t), off);
                    return false;
                }
                if (!e.resident) {
                    const uintptr_t begin = (uintptr_t) e.home_data + (off / expert_bytes)*e.home_nb2 + off % expert_bytes;
                    const uintptr_t last = begin + n;
                    const ggml_moe_bank_hole * end = nullptr;
                    for (const auto * h = b1_first_hole(begin, &end); h && h != end && h->begin < last; ++h) {
                        const uintptr_t first = std::max(begin, h->begin), stop = std::min(last, h->end);
                        memset(expected.data() + (first - begin), 0, stop - first);
                    }
                }
                ggml_backend_tensor_get(regions[p.region].raw, actual.data(), p.offs + off, n);
                if (memcmp(actual.data(), expected.data(), n) != 0) {
                    LLAMA_LOG_ERROR("%s: [B1] copy check mismatch: %s offset=%zu bytes=%zu\n", __func__, ggml_get_name(e.t), off, n);
                    return false;
                }
                off += n;
                checked += n;
            }
        }
        LLAMA_LOG_WARN("%s: [B1] copy check PASS: layer=%d step=%zu bytes=%zu piece_bytes=%zu\n", __func__, il, k, checked, piece_bytes);
    }
    for (int ti : layers[il].tensors) {
        auto & e = exps[ti];
        if (!tensor_streamed(il, e)) {
            continue;
        }
        const placement & p = slot_place[slot*n_roles + e.role];
        e.t->buffer = regions[p.region].buf;
        e.t->data   = regions[p.region].base + p.offs;
        e.t->nb[2] = e.t->nb[1] * e.t->ne[1];
        e.t->nb[3] = e.t->nb[2] * e.t->ne[2];
    }
    cur_step = (int) k;
    return true;
}

void llama_b1::restore_step(int k) {
    const int il = steps[k].il;
    for (int ti : layers[il].tensors) {
        auto & e = exps[ti];
        e.t->buffer = e.home_buf;
        e.t->data   = e.home_data;
        e.t->nb[2] = e.home_nb2;
        e.t->nb[3] = e.home_nb2 * e.t->ne[2];
    }
}

void llama_b1::layer_end(int il) {
    if (next && il >= hi_) {
        next->layer_end(il);
        return;
    }
    if (cur_step < 0 || steps[cur_step].il != il) {
        return;
    }
    const int k = cur_step;
    restore_step(k);
    // the kernels of the layer's graphs captured the slot pointers at launch; the slot is free once they ran
    ggml_backend_event_record(ev_free[steps[k].slot], backend_gpu);
    {
        std::lock_guard<std::mutex> lk(mtx);
        n_freed = (size_t) k + 1;
    }
    cv.notify_all();
    step_next_begin = (size_t) k + 1;
    cur_step = -1;
}

void llama_b1::pass_begin(size_t ub) {
    if (next) {
        next->pass_begin(ub);
    }
    pass_start_us[ub / g_ub] = ggml_time_us();
}

void llama_b1::pass_compute(size_t ub, int64_t host_us) {
    if (next) {
        next->pass_compute(ub, host_us);
    }
    pass_compute_us[ub / g_ub] += host_us;
}

void llama_b1::pass_end(size_t ub) {
    if (next) {
        next->pass_end(ub);
    }
    ggml_backend_synchronize(backend_gpu);
    // fork: the next pass may reuse the same host carry rows and async carry slots.
    if (carry_host && g_ub < ub_n.size() && backend_carry && (adaptive_passes_enabled(small_card) || nano_prefill)) {
        ggml_backend_synchronize(backend_carry);
        if (nano_prefill) {
            carry_pend[0] = carry_pend[1] = SIZE_MAX;
        }
    }
    pass_wall_us[ub / g_ub] = ggml_time_us() - pass_start_us[ub / g_ub];
}

void llama_b1::shared_overlap_begin() {
    if (!shared_overlap_on || shared_overlap_set) {
        return;
    }
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto set_rows = (void (*)(ggml_backend_t, int64_t)) (reg ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_b1_shexp_max_rows") : nullptr);
    if (set_rows == nullptr) {
        shared_overlap_on = false;
        return;
    }
    set_rows(backend_gpu, shared_overlap_rows);
    shared_overlap_set = true;
}

void llama_b1::shared_overlap_end() {
    if (!shared_overlap_set) {
        return;
    }
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto set_rows = (void (*)(ggml_backend_t, int64_t)) (reg ? ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_b1_shexp_max_rows") : nullptr);
    if (set_rows != nullptr) {
        set_rows(backend_gpu, 0);
    }
    shared_overlap_set = false;
}

void llama_b1::end(bool failed) {
    if (next) {
        next->end(failed);
    }
    end_one(failed);
    if (!failed && prompt_end && split_enabled()) {
        start_restore(); // no-op when nothing is dirty or it already runs
    }
}

void llama_b1::start_restore() {
    if (restore_thread.joinable() || dirty_tensors.empty()) {
        return;
    }
    LLAMA_LOG_WARN("%s: [B1SPLIT] restoring %zu lent tensors in the background\n", __func__, dirty_tensors.size());
    restore_thread = std::thread([this] {
        try {
            refill_one();
        } catch (const std::exception & e) {
            LLAMA_LOG_ERROR("%s: [B1SPLIT] background restore failed: %s\n", __func__, e.what());
            stop_threads(); // its copy workers must be gone before the next release_plan()
        }
    });
}

void llama_b1::end_one(bool failed) {
    if (restore_thread.joinable() || (chain_part && !has_own_plan())) {
        return;
    }
    shared_overlap_end();
    if (cur_step >= 0) {
        restore_step(cur_step);
        cur_step = -1;
    }
    stop_threads();
    ggml_backend_synchronize(backend_copy);
    ggml_backend_synchronize(backend_gpu);

    st.t_stream_us = t_first_begin_us ? ggml_time_us() - t_first_begin_us : 0;
    const double s = st.t_stream_us/1e6;
    LLAMA_LOG_WARN("%s: [B1] %s: %zu groups of %zu ubatches, streamed %.2f GiB (%.1f GB/s over %.2f s), waited %.0f ms for "
            "copies, lent %.1f MiB, fresh %.1f MiB, carry %.1f MiB\n", __func__, failed ? "FAILED" : "done",
            grp_first.size(), g_ub, st.bytes_h2d/1073741824.0, s > 0 ? st.bytes_h2d/1e9/s : 0.0, s, st.t_wait_ms,
            st.bytes_lent/1048576.0, st.bytes_fresh/1048576.0, st.bytes_carry/1048576.0);

    if (st.bytes_carry_host) {
        LLAMA_LOG_WARN("%s: [B1] host carry: %.1f MiB pinned, staged %.2f GiB to VRAM and %.2f GiB back\n", __func__,
                st.bytes_carry_host/1048576.0, st.bytes_carry_h2d/1073741824.0, st.bytes_carry_d2h/1073741824.0);
    }
    LLAMA_LOG_INFO("%s: [B1] permanent expert copies: D2D_bytes=%llu H2D_bytes=%llu\n", __func__,
            (unsigned long long)st.bytes_d2d, (unsigned long long)st.bytes_h2d);
    LLAMA_LOG_INFO("%s: [B1] pass timing: pipeline wall %.3f ms, overlapped copy submission %.3f ms, exposed host copy waits %.3f ms; overlapping times are not additive\n",
            __func__, st.t_stream_us / 1000.0, st.t_copy_submit_ms, st.t_wait_ms);
    for (size_t pass = 0; pass < grp_first.size(); ++pass) {
        uint64_t tokens = 0;
        const size_t first = grp_first[pass], last = group_end(first);
        for (size_t u = first; u < last; ++u) {
            tokens += ub_n[u];
        }
        LLAMA_LOG_INFO("%s: [B1] pass %zu/%zu: %llu tokens, %zu ubatches, %.3f GiB streamed; start_us=%lld end_us=%lld, pipeline wall %.3f ms, graph-call host %.3f ms, copy-pipeline host %.3f ms, exposed copy wait %.3f ms; overlap is not additive, graph-call time is not pure GPU compute\n",
                __func__, pass + 1, grp_first.size(), (unsigned long long) tokens, last - first,
                pass_bytes[pass] / 1073741824.0, (long long) pass_start_us[pass], (long long) (pass_start_us[pass] + pass_wall_us[pass]),
                pass_wall_us[pass] / 1000.0, pass_compute_us[pass] / 1000.0,
                pass_copy_ms[pass], pass_wait_ms[pass]);
    }
    release_plan();
}

bool llama_b1::refill() {
    wait_restore();
    if (!next) {
        return refill_one();
    }
    // every GPU copies on its own stream at the same time
    bool upper = false;
    std::thread other([&] { upper = next->refill(); });
    const bool own = refill_one();
    other.join();
    return own && upper;
}

bool llama_b1::refill_one() {
    if (dirty_tensors.empty()) {
        return true;
    }
    // debug: LLAMA_B1_DEBUG_FAIL_RESTORE=1 makes the first restore of the process fail like a read error
    static std::atomic<int> injected{0};
    if (b1_env_int("LLAMA_B1_DEBUG_FAIL_RESTORE", 0) != 0 && injected++ == 0) {
        LLAMA_LOG_ERROR("%s: [B1] injected restore failure, %zu tensors stay dirty\n", __func__, dirty_tensors.size());
        return false;
    }
    const int64_t t0 = ggml_time_us();

    stop_threads();
    release_plan();

    ggml_init_params ip = {
        /*.mem_size   =*/ (dirty_tensors.size() + 4) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_meta = ggml_init(ip);
    GGML_ASSERT(ctx_meta != nullptr);

    // each borrowed tensor's home is its own region
    regions.resize(dirty_tensors.size());
    std::vector<piece> ps;
    size_t bytes = 0;
    for (size_t i = 0; i < dirty_tensors.size(); ++i) {
        const auto & e = exps[dirty_tensors[i]];
        auto & rg = regions[i];
        rg.buf  = e.home_buf;
        rg.base = (char *) e.home_data;
        rg.size = e.alloc;
        rg.raw  = ggml_new_tensor_1d(ctx_meta, GGML_TYPE_I8, (int64_t) e.alloc);
        rg.raw->buffer = rg.buf;
        rg.raw->data   = rg.base;
        push_tensor_pieces(ps, e, &rg, 0, true);
        bytes += e.nbytes;
    }

    stop     = false;
    io_error = false;
    for (int w = 0; w < n_workers; ++w) {
        workers.emplace_back(&llama_b1::worker, this, w);
    }
    const uint64_t h2d0 = st.bytes_h2d;
    const bool ok = run_pieces(std::move(ps));
    {
        std::lock_guard<std::mutex> ls(mtx_stream);
        for (size_t i = 0; i < dirty_tensors.size(); ++i) {
            const auto & e = exps[dirty_tensors[i]];
            if (e.alloc > e.nbytes) {
                ggml_backend_tensor_set_async(backend_copy, regions[i].raw, zero_data, e.nbytes, e.alloc - e.nbytes);
            }
        }
    }
    stop_threads();
    ggml_backend_synchronize(backend_copy);
    GGML_UNUSED(h2d0);

    const double ms = (ggml_time_us() - t0)/1000.0;
    if (!ok) {
        LLAMA_LOG_ERROR("%s: [B1] refill of %zu lent tensors FAILED after %.0f ms (I/O error)\n", __func__, dirty_tensors.size(), ms);
        release_plan();
        return false;
    }
    LLAMA_LOG_WARN("%s: [B1] refill: %zu lent tensors, %.2f GiB in %.0f ms (%.1f GB/s)\n", __func__,
            dirty_tensors.size(), bytes/1073741824.0, ms, ms > 0 ? bytes/1e6/ms : 0.0);

    for (int ti : dirty_tensors) {
        dirty_flag[ti] = false;
    }
    dirty_tensors.clear();
    release_plan();
    return true;
}

llm_b1_ffn * llama_b1::ffn(size_t ub) {
    return ub < ffn_views.size() ? ffn_views[ub].get() : nullptr;
}

bool llama_b1::ffn_gather() {
    if (!ffn_all) {
        return false;
    }
    ggml_backend_synchronize(backend_gpu);
    const uint32_t tokens = (uint32_t) ffn_all->ids->ne[1];
    const uint32_t used = (uint32_t) ffn_all->ids->ne[0];
    const uint32_t experts = model.hparams.n_expert;
    std::vector<int32_t> ids((size_t) tokens * used);
    std::vector<float> weights(ids.size());
    ggml_backend_tensor_get(ffn_all->ids, ids.data(), 0, ids.size() * sizeof(int32_t));
    ggml_backend_tensor_get(ffn_all->weights, weights.data(), 0, weights.size() * sizeof(float));
    const bool hot_bank = std::any_of(model.layers.begin(), model.layers.end(),
            [](const llama_layer & layer) { return layer.ffn_exps_hot_map != nullptr; });
    ffn_all->expert_rows.assign(experts, {});
    ffn_all->expert_weights.assign(experts, {});
    for (uint32_t t = 0; t < tokens; ++t) {
        for (uint32_t k = 0; k < used; ++k) {
            const size_t i = (size_t) t * used + k;
            const int32_t e = ids[i];
            if (e < 0 || (uint32_t) e >= experts || !std::isfinite(weights[i])) {
                return false;
            }
            // Each token may select an expert at most once; SET_ROWS relies on unique row indices.
            for (uint32_t j = 0; j < k; ++j) {
                if (ids[(size_t) t * used + j] == e) {
                    return false;
                }
            }
            // a hot-bank expert in the cold bank is routed with weight exactly 0 and adds nothing: skip its GEMM row
            if (hot_bank && weights[i] == 0.0f) {
                continue;
            }
            ffn_all->expert_rows[e].push_back((int32_t) t);
            ffn_all->expert_weights[e].push_back(weights[i]);
        }
    }
    ffn_all->buckets.clear();
    if (ffn_all->grouped_mmid) {
        const size_t cap = ffn_all->routed_rows;
        for (size_t e = 0; e < experts; ++e) {
            const auto & rows = ffn_all->expert_rows[e];
            const auto & weights = ffn_all->expert_weights[e];
            for (size_t offset = 0; offset < rows.size(); ) {
                const size_t count = std::min(cap, rows.size() - offset);
                if (ffn_all->buckets.empty() || ffn_all->buckets.back().rows.size() + count > cap ||
                        ffn_all->buckets.back().spans.size() >= 256) {
                    ffn_all->buckets.emplace_back();
                }
                auto & bucket = ffn_all->buckets.back();
                bucket.spans.push_back({bucket.rows.size(), count});
                bucket.rows.insert(bucket.rows.end(), rows.begin() + offset, rows.begin() + offset + count);
                bucket.weights.insert(bucket.weights.end(), weights.begin() + offset, weights.begin() + offset + count);
                bucket.experts.insert(bucket.experts.end(), count, (int32_t) e);
                offset += count;
            }
        }
    }
    return true;
}

void llama_b1::ffn_release() {
    if (ffn_buffers.empty()) {
        return;
    }
    ggml_backend_synchronize(backend_gpu);
    ffn_views.clear();
    ffn_all.reset();
    for (auto * buffer : ffn_buffers) {
        ggml_backend_buffer_free(buffer);
    }
    ffn_buffers.clear();
}
