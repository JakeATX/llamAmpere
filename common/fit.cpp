#include "fit.h"

#include "arch-defaults.h"
#include "common.h"
#include "ggml-aif25v3.h"
#include "ggml-defaults.h"
#include "json.h"
#include "llama-cpp.h"
#include "log.h"

#include "../ggml/src/ggml-backend-impl.h"
#include "../ggml/src/ggml-backend-moe-cache.h"
#include "../src/llama-ext.h"
#include "../src/llama-kv-tier.h"
#include "../src/llama-moe-reserve.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#if !defined(_WIN32)
extern char ** environ;
#endif

// [MC09-MTPGPU] number of NextN (MTP) layers of the model the fit last measured (set where hp_ngl is read) and the last "experts do not
// fit" startup warning of the fit (cleared at every fit start, printed again by the server after the other startup guards).
static std::atomic<uint32_t> g_fit_nextn_layers{0};
// #308: see common_fit_set_draft_may_leave
static thread_local bool g_fit_draft_may_leave  = false;
static thread_local bool g_fit_draft_needs_host = false;
static std::mutex            g_fit_slow_mu;
static std::string           g_fit_slow_warning;
static std::string           g_fit_slow_last;   // the text last built (the build is deduplicated per (ctx, slots), the publish is not)
const std::string common_fit_moe_slow_warning() {
    std::lock_guard<std::mutex> lk(g_fit_slow_mu);
    return g_fit_slow_warning;
}

common_fit_ram_result common_fit_ram_plan(uint64_t available,
        const std::array<common_fit_ram_request, COMMON_FIT_RAM_COUNT> & requests) {
    constexpr uint64_t MiB = 1ull << 20;
    static const unsigned shares[COMMON_FIT_RAM_COUNT] = {50, 10, 10, 20, 5, 5};
    common_fit_ram_result result;
    result.available = available;
    result.floor_met = available >= result.floor;
    uint64_t spare = result.floor_met ? available - result.floor : 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        if (!requests[i].explicit_size) {
            continue;
        }
        result.bytes[i] = requests[i].bytes;
        if (requests[i].bytes > spare) {
            result.floor_met = false;
            spare = 0;
        } else {
            spare -= requests[i].bytes;
        }
    }
    if (!result.floor_met) {
        return result;
    }

    // Keep a fifth of the spare RAM for later allocations. Work in MiB to avoid overflow.
    const uint64_t spare_mib = spare / MiB;
    const uint64_t budget_mib = (spare_mib / 5) * 4 + (spare_mib % 5) * 4 / 5;
    result.automatic_budget = budget_mib * MiB;
    uint64_t carry_mib = 0;
    for (size_t i = 0; i < requests.size(); ++i) {
        const uint64_t quota_mib = (budget_mib / 100) * shares[i] + (budget_mib % 100) * shares[i] / 100;
        carry_mib += quota_mib;
        if (!requests[i].explicit_size) {
            const uint64_t assigned_mib = std::min(carry_mib, requests[i].bytes / MiB);
            result.bytes[i] = assigned_mib * MiB;
            carry_mib -= assigned_mib;
        }
    }
    return result;
}

int32_t common_fit_mmproj_cache_mib(uint64_t available, uint64_t prompt_cache_bytes, uint64_t floor_bytes) {
    constexpr uint64_t min_mib = 128;
    const uint64_t taken = prompt_cache_bytes > UINT64_MAX - floor_bytes ? UINT64_MAX : prompt_cache_bytes + floor_bytes;
    const uint64_t mib   = available > taken ? ((available - taken) / 2) >> 20 : 0;
    return mib < min_mib ? 0 : (int32_t) std::min<uint64_t>(mib, COMMON_MMPROJ_CACHE_MAX_MIB);
}

int32_t common_fit_prompt_cache_ram_mib(uint64_t total, uint64_t available,
        int32_t requested_mib, bool fit, std::string & why, uint64_t explicit_free) {
    constexpr uint64_t MiB = 1ull << 20;
    if (requested_mib != COMMON_CACHE_RAM_AUTO) {
        // Keep the CPU backend query and 8192 MiB fallback used by explicit -1.
        const int32_t resolved = requested_mib < 0 ? (explicit_free > 0 ?
            (int32_t) std::min<uint64_t>(explicit_free / (2 * MiB), INT32_MAX) : 8192) : requested_mib;
        why = requested_mib < 0 ? (explicit_free > 0 ? "explicit half of backend-reported free RAM" :
            "explicit limit uses the 8192 MiB fallback") : "explicit cache limit";
        if (fit && (available < (5ull << 30) || uint64_t(resolved) * MiB > available - (5ull << 30))) {
            why += "; cannot leave 5 GiB free with this explicit setting";
        }
        return resolved;
    }
    const int32_t tier = common_prompt_cache_ram_auto_mib(total, available, why);
    if (!fit) {
        return tier;
    }
    std::array<common_fit_ram_request, COMMON_FIT_RAM_COUNT> requests = {};
    requests[COMMON_FIT_RAM_PROMPT].bytes = uint64_t(tier) * MiB;
    const auto plan = common_fit_ram_plan(available, requests);
    const int32_t resolved = (int32_t) (plan.bytes[COMMON_FIT_RAM_PROMPT] / MiB);
    why += (resolved < tier || !plan.floor_met) ?
        "; prompt cache reduced to leave 5 GiB free and retain the RAM fit reserve" :
        "; within the RAM fit budget after model and context allocations";
    return resolved;
}

size_t common_fit_vram_floor(bool display_attached) {
    return (display_attached ? 800u : 300u) * size_t(1024 * 1024);
}

size_t common_fit_vram_margin_auto(size_t floor) {
    return std::max(floor, size_t(500) << 20);
}

bool common_fit_display_card_on(const char * value) {
    return value != nullptr && std::atoi(value) != 0;
}

// "0000:0a:00.0" for every way to write a PCI address, "" if it is none
static std::string common_pci_address(const std::string & text) {
    unsigned domain = 0, bus = 0, dev = 0, fn = 0;
    if (std::sscanf(text.c_str(), "%x:%x:%x.%x", &domain, &bus, &dev, &fn) != 4) {
        return "";
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", domain, bus, dev, fn);
    return buf;
}

// The outputs of one card in /sys/class/drm: 1 = a screen is connected, 0 = it has outputs and none is, -1 = can't tell.
// An output whose card is not known counts for every card, and with an empty address every output does.
static int common_drm_display(const std::string & drm_root, const std::string & gpu) {
    std::error_code ec;
    std::filesystem::directory_iterator it(drm_root, ec), end;
    bool seen = false, unclear = false;
    for (; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        std::error_code   ec_path;
        const bool exists = std::filesystem::exists(it->path() / "status", ec_path);
        if (!exists && (name.compare(0, 4, "card") != 0 || name.find('-') == std::string::npos)) {
            unclear = unclear || (bool) ec_path;
            continue;
        }
        // card1-DP-1/device is card1, its device is the PCI device
        const auto        pci_dir = std::filesystem::canonical(it->path() / "device" / "device", ec_path);
        const std::string owner   = ec_path ? "" : common_pci_address(pci_dir.filename().string());
        if (!gpu.empty() && !owner.empty() && owner != gpu) {
            continue;
        }
        std::ifstream file(it->path() / "status");
        std::string   status;
        file >> status;
        if (status == "connected" && (gpu.empty() || !owner.empty())) {
            return 1;
        }
        unclear = unclear || status != "disconnected";
        seen    = seen    || gpu.empty() || !owner.empty();
    }
    return ec || unclear || !seen ? -1 : 0;
}

size_t common_fit_vram_floor_detect(const std::string & drm_root, bool display_session,
        const std::vector<std::string> & gpus, const std::function<int(const std::string &)> & display_active) {
    std::vector<std::string> cards;
    for (const auto & gpu : gpus) {
        const std::string pci = common_pci_address(gpu);
        if (pci.empty()) {
            cards.clear(); // one card without an address: every output of the machine counts
            break;
        }
        cards.push_back(pci);
    }
    if (cards.empty()) {
        cards.push_back("");
    }
    for (const auto & card : cards) {
        const int drm = drm_root.empty() ? -1 : common_drm_display(drm_root, card);
        // The driver is always asked: a desktop can use a card without a screen of its own, also when the server was started by ssh
        // or as a service, and a sleeping screen can look unplugged. If it can't tell, unplugged outputs are enough, but not in a session.
        const int  driver    = drm != 1 && !card.empty() && display_active ? display_active(card) : -1;
        const bool no_screen = drm != 1 && (driver == 0 || (driver < 0 && drm == 0 && !display_session));
        if (!no_screen) {
            return common_fit_vram_floor(true);
        }
    }
    return common_fit_vram_floor(false);
}

size_t common_fit_preset_target(size_t total, size_t free, size_t margin) {
    const size_t occupied = total - std::min(total, free);
    return margin - std::min(margin, occupied);
}

bool common_fit_screen_line_on() {
    static const bool on = [] {
        const char * sw = std::getenv("LLAMA_FIT_SCREEN_LINE");
        return sw != nullptr && std::atoi(sw) != 0 && common_fit_display_card_on(std::getenv("LLAMA_FIT_DISPLAY_CARD")) &&
            std::getenv("LLAMA_KV_TIER_RESERVE_MIB") == nullptr && std::getenv("LLAMA_KV_TIER_HEADLESS") == nullptr;
    }();
    return on;
}

size_t common_fit_vram_margin_screen(size_t total, size_t free) {
    // The server's own CUDA context is in use already, but belongs to the server: 225 to 291 MiB on RTX 3080 and 3080 Ti. The most is
    // taken off, so what others use never comes out too large and at most 66 MiB too much stays free.
    const size_t own    = size_t(291) << 20;
    const size_t used   = total - std::min(total, free);
    const size_t others = used - std::min(used, own);
    return std::max(common_fit_preset_target(total, total - others, size_t(1024) << 20), size_t(500) << 20);
}

bool common_fit_verify_compact_margins(bool verified, const std::vector<size_t> & margins, size_t floor, bool preset_total_margin, size_t verified_free_min) {
    if (!verified || (preset_total_margin && verified_free_min < floor)) {
        return false;
    }
    for (size_t margin : margins) {
        if (margin < floor) {
            return false;
        }
    }
    return true;
}

std::vector<size_t> common_fit_vram_targets(const common_params & params, size_t floor, uint32_t n_seq_max) {
    auto targets = params.fit_params_target;
    if ((!params.fit_params && !params.n_cpu_moe_auto) || params.fit_params_target_explicit ||
            (n_seq_max > 1 && params.card_preset_fit_target)) {
        return targets;
    }
    constexpr size_t stock_margin = size_t(1024) << 20;
    // The shared elastic SJ-KVaRN pool (--kv-unified with several slots) also keeps the fit margin as its runtime reserve
    // (LLAMA_ELASTIC_KV_KEEP_MIB); the 1024 MiB floor stays there too, because the fit cannot tell whether the pool starts.
    if (n_seq_max > 1) {
        // 4u x64K SJ fit with 465 MiB left and peaked at 23,848 MiB. T88-ASYM-4U100K-24ink/u4.d100k.B.p1 fit with 529 MiB left and peaked at 23,765 MiB.
        // Leave at least 1024 MiB per device to target a peak at or below 23,552 MiB on a 24 GiB card.
        // LLAMA_FIT_COUNT_GROWTH=2: the whole cache is counted and taken at the start. What comes after the fit, beside the line of a card without
        // a screen: 27B on an RTX 3090, all slots filled: 236 MiB with two users, 304 with four (about 55 of them during the start).
        const char * covered = std::getenv("LLAMA_FIT_COUNT_COVERED_MIB");
        if (covered != nullptr && std::atoi(covered) < 0 && floor <= common_fit_vram_floor(false)) {
            const size_t whole = (size_t(500) + 192 + 48*size_t(n_seq_max)) << 20;
            for (size_t & target : targets) {
                target = target == stock_margin ? whole : std::max(target, whole);
            }
            return targets;
        }
        for (size_t & target : targets) {
            target = std::max(target, stock_margin);
        }
        return targets;
    }
    // GEMDEF (COORD 12-11): the Gemma 4 31B one-slot default grows its context until the fit target; with the headless
    // floor (300 MiB) it peaked at 23,946 MiB on a 24 GB card (HOME 3090 Ti). Default runs must fit a headed desktop, so
    // the row's fit_target_mib (headed line: total - 1,024 MiB) replaces the floor. An explicit --fit-target (returned
    // above) or -c N / -c 0 (the fit then does not size the context) keeps the old floor rule; LLAMA_GEMMA4_ONE_SLOT=0
    // turns it off for auto slots (an explicit -np 1 keeps it), LLAMA_ARCH_DEFAULTS=0 turns it off everywhere.
    size_t row_target = 0;
    if (params.n_ctx <= 0 && (uint32_t) params.fit_params_min_ctx != UINT32_MAX && params.card_preset.empty() &&
            common_gemma4_one_slot_default(params)) {
        row_target = (size_t) common_arch_fit_target_mib("gemma4") << 20;
    }
    // What the server takes while it works (temporary pool, kernels, CUDA context) is not in the fit's sum. With 300 MiB kept
    // on a card without a display, Gemma 31B at 221,184 tokens had 182 MiB left at its lowest point (3090 Ti).
    const size_t margin = common_fit_vram_margin_auto(floor);
    // fork: retain programmatic overrides that differ from the stock margin.
    for (size_t & target : targets) {
        if (target == stock_margin) {
            target = std::max(margin, row_target);
        }
    }
    if (row_target > margin) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            LOG_INF("%s: Gemma 4 31B default: fit target %zu MiB free per GPU (headed line, arch-defaults fit_target_mib; "
                    "--fit-target or -c overrides, was the %zu MiB floor)\n", __func__, row_target >> 20, margin >> 20);
        }
    }
    return targets;
}

uint64_t common_fit_eval_cache_ram_bytes(uint64_t available, bool fit) {
    if (!fit) {
        return UINT64_MAX;
    }
    std::array<common_fit_ram_request, COMMON_FIT_RAM_COUNT> requests = {};
    // Other optional caches can still grow into their shares after this read.
    for (auto & request : requests) {
        request.bytes = UINT64_MAX;
    }
    return common_fit_ram_plan(available, requests).bytes[COMMON_FIT_RAM_EVAL];
}

uint64_t common_fit_eval_cache_load_bytes(uint64_t available, bool fit, uint64_t n_tokens) {
    if (!fit) {
        return UINT64_MAX;
    }
    const uint64_t budget = common_fit_eval_cache_ram_bytes(available, true);
    if (n_tokens > budget / sizeof(llama_token)) {
        return 0;
    }
    // State-load validation needs one token buffer beside the parsed record.
    return budget - n_tokens * sizeof(llama_token);
}

bool common_fit_eval_cache_save_fits(uint64_t available, bool fit, uint64_t n_tokens, uint64_t spec_bytes) {
    if (!fit) {
        return true;
    }
    const uint64_t budget = common_fit_eval_cache_ram_bytes(available, true);
    constexpr uint64_t scratch = 65536;
    if (budget < scratch || spec_bytes > budget - scratch) {
        return false;
    }
    return n_tokens <= (budget - scratch - spec_bytes) / sizeof(llama_token);
}

void common_fit_ngram_cache_load_limits(uint64_t available, bool fit, common_params_speculative_ngram_cache & params, uint32_t n_seq) {
    params.load_max_entries_static = params.load_max_continuations_static = UINT64_MAX;
    params.load_max_entries_dynamic = params.load_max_continuations_dynamic = UINT64_MAX;
    params.max_entries_context = params.max_continuations_context = UINT64_MAX;
    const bool use_static = !params.lookup_cache_static.empty();
    const bool use_dynamic = !params.lookup_cache_dynamic.empty() && !params.max_ngrams_dynamic_explicit;
    // fork: checkpoints can hold the live cache, two deltas and the loaded/merged cache together.
    const uint64_t copies_dynamic = !use_dynamic ? 0 : !params.save_dynamic ? 1 :
        params.save_dynamic_interval > 0 ? 4 : 3;
    const uint64_t count = uint64_t(use_static) + copies_dynamic + n_seq;
    if (!fit || count == 0) {
        return;
    }
    std::array<common_fit_ram_request, COMMON_FIT_RAM_COUNT> requests = {};
    for (auto & request : requests) {
        request.bytes = UINT64_MAX;
    }
    const uint64_t bytes = common_fit_ram_plan(available, requests).bytes[COMMON_FIT_RAM_NGRAM] / count;
    const uint64_t payload = bytes > 8192 ? bytes - 8192 : 0;
    // Count admission estimates map overhead; this is not allocator byte accounting.
    const uint64_t entries = payload / 2 / 512;
    const uint64_t continuations = payload / 2 / 128;
    params.max_entries_context = n_seq > 0 ? entries : 0;
    params.max_continuations_context = n_seq > 0 ? continuations : 0;
    if (use_static) {
        params.load_max_entries_static = entries;
        params.load_max_continuations_static = continuations;
    }
    if (use_dynamic) {
        params.load_max_entries_dynamic = entries;
        params.load_max_continuations_dynamic = continuations;
    }
}

// this enum is only used in llama_params_fit_impl but needs to be defined outside of it to fix a Windows compilation issue
// enum to identify part of a layer for distributing its tensors:
enum common_layer_fraction_t {
    LAYER_FRACTION_NONE = 0, // nothing
    LAYER_FRACTION_ATTN = 1, // attention
    LAYER_FRACTION_UP   = 2, // attention + up
    LAYER_FRACTION_GATE = 3, // attention + up + gate
    LAYER_FRACTION_MOE  = 4, // everything but sparse MoE weights
};

class common_params_fit_exception : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

// no placement can fit: even with no layers on a device, its compute buffers and caches exceed its free memory
class common_params_fit_no_room : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

int64_t common_fit_vram_margin_surplus(int64_t free_bytes, const std::vector<int64_t> & margins) {
    for (int64_t margin : margins) {
        // Keep the deficit negatable for logging and context reduction.
        if (margin < 0 || free_bytes < -INT64_MAX + margin) {
            throw common_params_fit_exception("requested free memory margins exceed the supported total size");
        }
        free_bytes -= margin;
    }
    return free_bytes;
}

const char * common_moe_cache_tensor_override_pattern() {
    return "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps(_cold|_b[0-7])?\\.";
}

const char * common_moe_cache_all_exps_override_pattern() {
    return "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps(_hot|_cold|_b[0-7])?\\.";
}

bool common_fit_should_offload_hot_exps(int64_t cold_only_surplus, int64_t all_exps_surplus) {
    return cold_only_surplus <= 0 && all_exps_surplus > cold_only_surplus;
}

common_fit_vram_layer_result common_fit_vram_layer_step(uint32_t delta, int64_t low, int64_t high, int64_t target, int64_t free_bytes) {
    if (free_bytes < 0 || low > free_bytes) {
        return {COMMON_PARAMS_FIT_STATUS_NO_ROOM, 0};
    }
    if (delta <= 1 || low < 0 || low > target || target >= high) {
        return {COMMON_PARAMS_FIT_STATUS_FAILURE, 0};
    }
    // This is only a guess; both measured bounds stay authoritative. Avoid an overflowing integer product.
    const double fraction = double(target - low) / double(high - low);
    const uint32_t step = uint32_t(double(delta) * fraction);
    return {COMMON_PARAMS_FIT_STATUS_SUCCESS, std::max(uint32_t(1), std::min(step, delta - 1))};
}

uint32_t common_fit_ctx_binary_search(
        uint32_t lo_ctx,
        uint32_t hi_ctx,
        uint32_t align,
        const std::function<bool(uint32_t)> & fits,
        bool hi_known_fail,
        const std::function<int64_t(uint32_t)> & left,
        uint32_t guess) {
    if (align == 0) {
        align = 1;
    }
    if (lo_ctx >= hi_ctx) {
        return lo_ctx;
    }
    if (!fits(lo_ctx)) {
        return lo_ctx;
    }
    uint32_t best = lo_ctx;
    const uint64_t lo_u_min = (uint64_t(lo_ctx) + align - 1) / align;
    uint64_t hi_u = uint64_t(hi_ctx) / align;
    if (hi_known_fail && hi_u * align == uint64_t(hi_ctx)) {
        if (hi_u == 0) {
            return best;
        }
        --hi_u;
    }
    if (lo_u_min > hi_u) {
        return best;
    }
    uint64_t lo_u = lo_u_min;
    if (!left && lo_u * align > uint64_t(lo_ctx)) {
        if (!fits(uint32_t(lo_u * align))) {
            return best;
        }
        best = uint32_t(lo_u * align);
    }
    if (left && lo_u * align > uint64_t(lo_ctx)) {
        --lo_u; // lo_ctx itself is not on a step: every step of the range is still open
    }
    uint32_t fail = hi_known_fail ? hi_ctx : 0; // smallest context known not to fit, 0 = none yet
    int slow = 0;                               // reads of the line in a row that left more than half of the range
    int n_guess = left && guess > lo_ctx && guess < hi_ctx ? 2 : 0; // the caller's guess and the step above it come first
    while (lo_u < hi_u) {
        uint64_t mid = lo_u + (hi_u - lo_u + 1) / 2;
        const int64_t l_ok   = left ? left(best) : INT64_MIN;
        const int64_t l_fail = left && fail > 0 ? left(fail) : INT64_MIN;
        const bool line = l_ok >= 0 && l_fail != INT64_MIN && l_fail < 0 && slow < 2;
        if (n_guess > 0) {
            mid = std::min(hi_u, std::max(lo_u + 1, uint64_t(guess / align) + (n_guess == 1)));
            n_guess = n_guess == 2 ? 1 : 0;
        } else if (line) {
            // the context at which a straight line through both measured ends leaves nothing: tried first, then its neighbour
            const double at = best + double(fail - best) * (double(l_ok) / (double(l_ok) - double(l_fail)));
            mid = std::min(hi_u, std::max(lo_u + 1, uint64_t(at / align)));
        }
        const uint64_t range = hi_u - lo_u;
        if (fits(uint32_t(mid * align))) {
            lo_u = mid;
            best = uint32_t(mid * align);
        } else {
            hi_u = mid - 1;
            fail = uint32_t(mid * align);
            n_guess = 0;
        }
        slow = line && hi_u - lo_u > range / 2 ? slow + 1 : 0;
    }
    return best;
}

uint32_t common_fit_ctx_all_layers(uint32_t n_asked, uint32_t n_min, uint32_t step, const std::function<int64_t(uint32_t)> & left,
        const std::function<bool(bool refined)> & enough) {
    step  = std::max<uint32_t>(1, step);
    n_min = std::max(step, (n_min + step - 1) / step * step);
    std::map<uint32_t, int64_t> seen;
    const auto at = [&](uint32_t n) {
        const auto it = seen.find(n);
        return it != seen.end() ? it->second : seen[n] = left(n);
    };
    // halve until all layers stay
    uint32_t hi = n_asked;
    uint32_t lo = 0;
    while (lo == 0) {
        const uint32_t n = std::max(n_min, hi / 2 / step * step);
        if (n >= hi || (enough && enough(false))) {
            return 0;
        }
        if (at(n) >= 0) {
            lo = n;
        } else {
            hi = n;
        }
    }
    // a cache grows evenly with the context: a second measurement below gives the bytes for each token, and with them the place to look
    const uint32_t lo2   = std::max(n_min, lo / 2 / step * step);
    const double   slope = lo2 < lo && !(enough && enough(false)) && at(lo2) > at(lo) ? double(at(lo2) - at(lo)) / (lo - lo2) : 0.0;
    bool refined = false;
    const auto fits = [&](uint32_t n) {
        if (seen.count(n) == 0 && enough && enough(refined)) {
            return false; // not measured: the best one so far stands
        }
        const bool ok = at(n) >= 0;
        refined |= ok && n > lo;
        return ok;
    };
    return common_fit_ctx_binary_search(lo, hi, step, fits, /*hi_known_fail=*/true, [&](uint32_t n) -> int64_t {
        const auto it = seen.find(n);
        if (it != seen.end() && it->second >= 0) {
            return it->second;
        }
        return slope > 0 ? int64_t(double(at(lo)) - slope * (double(n) - lo)) : INT64_MIN; // how much was missing is not measured
    });
}

std::string common_fit_layers_off_text(uint32_t n_ctx, bool full, int32_t n_gpu_layers, uint32_t n_layer, uint32_t n_ctx_keep) {
    // the output layer counts as one, as in "offloaded 33/61 layers to GPU"
    const std::string what = n_layer > 0 && n_gpu_layers >= 0 && (uint32_t) n_gpu_layers <= n_layer
        ? string_format("only %d of %u layers fit on the GPU", n_gpu_layers, n_layer + 1)
        : std::string("a part of the layers does not fit on the GPU");
    return string_format("fit: at %s %u %s: replies will be much slower. -c %u or less keeps all layers on the GPU\n",
            full ? "the full context of" : "-c", n_ctx, what.c_str(), n_ctx_keep);
}

struct common_moe_cache_fit_pool {
    ggml_type type = GGML_TYPE_COUNT;
    size_t expert_size = 0;
    size_t pool_bytes = 0;
    size_t tensor_bytes = 0;
    size_t scratch_bytes = 0;
};

common_moe_cache_fit_result common_moe_cache_plan_fit(
        const std::vector<common_moe_cache_fit_device_input> & device_inputs,
        const std::vector<common_moe_cache_fit_shape_input> & shapes,
        size_t reserve_bytes,
        size_t budget_bytes,
        int min_devices,
        size_t minimum_slab_bytes) {
    common_moe_cache_fit_result result;

    for (const common_moe_cache_fit_device_input & input : device_inputs) {
        if (input.physical_device < 0 || input.free_bytes < 0 || input.used_bytes > INT64_MAX) {
            result.reason = "device memory accounting overflowed";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }

        size_t device_index = result.devices.size();
        for (size_t candidate = 0; candidate < result.devices.size(); candidate++) {
            if (result.devices[candidate].physical_device == input.physical_device) {
                device_index = candidate;
                break;
            }
        }
        if (device_index == result.devices.size()) {
            common_moe_cache_fit_device device;
            device.physical_device = input.physical_device;
            device.compute_capability = input.compute_capability;
            device.free_bytes = input.free_bytes;
            result.devices.push_back(device);
        }

        common_moe_cache_fit_device & device = result.devices[device_index];
        device.free_bytes = std::min(device.free_bytes, input.free_bytes);
        device.compute_capability = std::min(device.compute_capability, input.compute_capability);
        // fork: the fit floor and cache reserve protect the same free device memory.
        device.reserve_bytes = std::max(device.reserve_bytes, std::max(reserve_bytes, input.margin_bytes));
        if ((int64_t)input.used_bytes > INT64_MAX - device.used_bytes) {
            result.reason = "device memory accounting overflowed";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        device.used_bytes += (int64_t)input.used_bytes;
    }
    if (result.devices.empty()) {
        result.reason = "no selected device satisfies the cache hardware policy";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    for (common_moe_cache_fit_device & device : result.devices) {
        const int64_t projected_free = device.free_bytes - device.used_bytes;
        if (projected_free <= 0 || (uint64_t)projected_free <= device.reserve_bytes) {
            continue;
        }
        device.cache_bytes = (size_t)projected_free - device.reserve_bytes;
        if (budget_bytes > 0) {
            device.cache_bytes = std::min(device.cache_bytes, budget_bytes);
        }
    }

    std::vector<common_moe_cache_fit_pool> pools;
    for (const common_moe_cache_fit_shape_input & shape : shapes) {
        if (shape.tensor_bytes == 0 || shape.tensor_bytes > SIZE_MAX - result.expert_bytes) {
            result.reason = "the routed expert tensor inventory overflowed";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        result.expert_bytes += shape.tensor_bytes;
        if (!shape.cacheable) {
            continue;
        }
        bool found = false;
        for (common_moe_cache_fit_pool & pool : pools) {
            if (pool.type == shape.type && pool.expert_size == shape.expert_size) {
                pool.pool_bytes = std::max(pool.pool_bytes, shape.pool_bytes);
                pool.tensor_bytes += shape.tensor_bytes;
                pool.scratch_bytes = std::max(pool.scratch_bytes, shape.scratch_bytes);
                found = true;
                break;
            }
        }
        if (!found) {
            pools.push_back({shape.type, shape.expert_size, shape.pool_bytes,
                    shape.tensor_bytes, shape.scratch_bytes});
        }
    }

    size_t scratch_bytes = 0;
    size_t supported_bytes = 0;
    size_t small_bytes = 0; // pools with fewer experts than the cache needs slots
    for (const common_moe_cache_fit_pool & pool : pools) {
        if (pool.tensor_bytes < pool.pool_bytes) {
            small_bytes += pool.tensor_bytes;
            continue;
        }
        supported_bytes += pool.tensor_bytes;
        scratch_bytes = std::max(scratch_bytes, pool.scratch_bytes);
    }
    if (supported_bytes == 0) {
        result.reason = "no routed expert shape is cacheable";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }
    // The cache leaves out such a pool alone. A few experts (a small tier of a type of its own) must not cost the others their cache
    if (small_bytes > 0 && small_bytes <= result.expert_bytes/20) {
        LOG_INF("%s: MoE cache fit: %.1f MiB of routed experts in types with too few experts for a pool stay out of the cache\n",
                __func__, small_bytes/1048576.0);
        supported_bytes += small_bytes;
    }
    if (supported_bytes != result.expert_bytes) {
        result.reason = "some routed expert weights would remain permanently uncached";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    size_t minimum_pool_bytes = 0;
    for (const common_moe_cache_fit_pool & pool : pools) {
        if (pool.tensor_bytes < pool.pool_bytes) {
            continue;
        }
        if (pool.pool_bytes > SIZE_MAX - minimum_pool_bytes) {
            result.reason = "the minimum cache pool inventory overflowed";
            return result;
        }
        minimum_pool_bytes += pool.pool_bytes;
    }
    minimum_pool_bytes = std::max(minimum_pool_bytes, minimum_slab_bytes);
    if (minimum_pool_bytes > SIZE_MAX - scratch_bytes) {
        result.reason = "the minimum cache pool inventory overflowed";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }
    result.minimum_device_bytes = scratch_bytes + minimum_pool_bytes;

    int useful_devices = 0;
    for (const common_moe_cache_fit_device & device : result.devices) {
        if (device.cache_bytes < result.minimum_device_bytes) {
            continue;
        }
        useful_devices++;
        if (device.cache_bytes > SIZE_MAX - result.cache_bytes) {
            result.cache_bytes = SIZE_MAX;
        } else {
            result.cache_bytes += device.cache_bytes;
        }
    }
    if (useful_devices < min_devices) {
        result.reason = "too few devices can hold the minimum expert pools";
        LOG_INF("%s: MoE cache fit: %s (useful=%d, min=%d, min_device_bytes=%zu MiB)\n", __func__,
                result.reason.c_str(), useful_devices, min_devices,
                result.minimum_device_bytes >> 20);
        return result;
    }

    result.feasible = true;
    result.reason = "cache pools are feasible";
    return result;
}

std::vector<uint32_t> common_moe_cache_plan_layer_split(
        uint32_t total_layers,
        const std::vector<int64_t> & spare_weights) {
    const size_t nd = spare_weights.size();
    if (nd == 0 || total_layers == 0) {
        return {};
    }
    double wsum = 0.0;
    std::vector<size_t> active;
    active.reserve(nd);
    for (size_t id = 0; id < nd; ++id) {
        if (spare_weights[id] > 0) {
            wsum += (double) spare_weights[id];
            active.push_back(id);
        }
    }
    if (active.empty() || wsum <= 0.0) {
        return {};
    }

    std::vector<uint32_t> layers(nd, 0);
    std::vector<double> frac(nd, 0.0);
    uint64_t assigned = 0;
    for (size_t id : active) {
        const double exact = (double) total_layers * ((double) spare_weights[id] / wsum);
        const uint32_t base = (uint32_t) std::floor(exact);
        layers[id] = base;
        frac[id]   = exact - (double) base;
        assigned  += base;
    }
    // Ensure every active GPU gets at least 1 layer when total_layers >= active.size(), taking from the largest floors if needed.
    if (total_layers >= active.size()) {
        for (size_t id : active) {
            if (layers[id] == 0) {
                layers[id] = 1;
                frac[id]   = -1.0;
                assigned++;
            }
        }
        while (assigned > total_layers) {
            size_t donor = active[0];
            for (size_t id : active) {
                if (layers[id] > layers[donor] || (layers[id] == layers[donor] && frac[id] < frac[donor])) {
                    donor = id;
                }
            }
            if (layers[donor] <= 1) {
                break;
            }
            layers[donor]--;
            assigned--;
        }
    }
    // Distribute remaining layers by largest fractional remainder (ties broken by larger spare weight, then lower index).
    while (assigned < total_layers) {
        size_t best = active[0];
        for (size_t id : active) {
            if (frac[id] > frac[best] ||
                (frac[id] == frac[best] && (spare_weights[id] > spare_weights[best] ||
                                            (spare_weights[id] == spare_weights[best] && id < best)))) {
                best = id;
            }
        }
        layers[best]++;
        frac[best] = -2.0;
        assigned++;
    }
    return layers;
}

bool common_moe_cache_snap_dsv41_layer_split(
        std::vector<uint32_t> & layers,
        uint32_t n_model_layers) {
    if (n_model_layers != 40 || layers.size() < 2) {
        return false;
    }
    std::vector<size_t> active;
    uint64_t sum = 0;
    for (size_t id = 0; id < layers.size(); ++id) {
        if (layers[id] > 0) {
            active.push_back(id);
            sum += layers[id];
        }
    }
    // DeepSeek-V4.1 (40 layers + output = 41): L0..19 share KV group 0, L20..39 share KV group 1.
    // Snapping the 2-GPU boundary to 20 (L0..19 on first active GPU, L20..39 + output on second)
    // eliminates cross-GPU compressed KV mirrors without leaving either card unbalanced.
    if (active.size() != 2 || sum != (uint64_t) n_model_layers + 1) {
        return false;
    }
    const size_t g0 = active[0];
    const size_t g1 = active[1];
    if (layers[g0] == 20 && layers[g1] == 21) {
        return false;
    }
    layers[g0] = 20;
    layers[g1] = 21;
    return true;
}

static common_moe_cache_fit_result common_moe_cache_evaluate_fit(
        const common_moe_cache_params * params,
        const std::vector<llama_moe_tensor_info> & tensors,
        const std::vector<ggml_backend_dev_t> & devices,
        const std::vector<llama_device_memory_data> & memory,
        const std::vector<int64_t> & margins) {
    common_moe_cache_fit_result result;
    if (!params || params->mode == COMMON_MOE_CACHE_MODE_OFF) {
        result.reason = "disabled";
        return result;
    }
    // Probe the provider that owns the fitted devices; fall back to the
    // thread's active provider (first registered) when no device is given.
    ggml_moe_cache_api api = ggml_moe_cache_active();
    if (!devices.empty()) {
        const ggml_moe_cache_api owned =
            ggml_moe_cache_get(ggml_backend_dev_backend_reg(devices[0]));
        if (owned.owner) {
            api = owned;
        }
    }
    if (!api.query_config || !api.query_device || !api.query_shape) {
        result.reason = "no cache provider is loaded";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    int automatic = -1;
    if (params->mode_explicit) {
        automatic = params->mode == COMMON_MOE_CACHE_MODE_AUTO ? 1 : 0;
    }
    ggml_moe_cache_config config = {};
    if (!api.query_config(automatic, params->budget_mib, &config)) {
        result.reason = "the cache provider is disabled";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }
    if (tensors.empty()) {
        result.reason = "the model has no routed expert weight tensors";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }
    if (memory.size() != devices.size() + 1 || margins.size() != devices.size()) {
        result.reason = "the fitted device inventory changed";
        LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
        return result;
    }

    std::vector<common_moe_cache_fit_device_input> device_inputs;
    size_t min_expert_bytes = 0;
    bool   all_cuda         = false;
    for (size_t index = 0; index < devices.size(); index++) {
        ggml_moe_cache_device_caps caps = {};
        if (!api.query_device(devices[index], &config, &caps)) {
            continue;
        }
        if (margins[index] < 0 || memory[index].free < margins[index]) {
            result.reason = "the fitted device margin exceeds free memory";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        ggml_backend_reg_t reg = devices[index] ? ggml_backend_dev_backend_reg(devices[index]) : nullptr;
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
        const bool is_cuda = reg_name != nullptr && std::strcmp(reg_name, "CUDA") == 0;
        all_cuda = device_inputs.empty() ? is_cuda : (all_cuda && is_cuda);
        device_inputs.push_back({caps.physical_device, caps.compute_capability,
                memory[index].free, memory[index].mb.total(), (size_t) margins[index]});
        min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
    }

    std::vector<common_moe_cache_fit_shape_input> shape_inputs;
    shape_inputs.reserve(tensors.size());
    for (const llama_moe_tensor_info & tensor : tensors) {
        if (tensor.n_expert <= 0 || tensor.expert_size == 0 ||
            (uint64_t)tensor.n_expert > SIZE_MAX / tensor.expert_size) {
            result.reason = "the model has an invalid routed expert tensor size";
            LOG_INF("%s: MoE cache fit: %s\n", __func__, result.reason.c_str());
            return result;
        }
        const size_t tensor_bytes = (size_t)tensor.n_expert * tensor.expert_size;
        ggml_moe_cache_shape_caps caps = {};
        const bool min_ok = (!config.min_expert_explicit && all_cuda &&
                             ggml_moe_cache_wtype_waives_min_expert_bytes((int)tensor.type)) ||
                            tensor.expert_size >= min_expert_bytes;
        const bool cacheable = min_ok &&
            api.query_shape(tensor.type, tensor.n_input, tensor.n_output,
                    tensor.n_expert, tensor.expert_size, &caps);
        shape_inputs.push_back({tensor.type, tensor.expert_size, tensor_bytes,
                caps.scratch_bytes, caps.pool_bytes, cacheable});
    }

    return common_moe_cache_plan_fit(
            device_inputs, shape_inputs, config.reserve_bytes, config.budget_bytes,
            config.min_devices, config.minimum_slab_bytes);
}

struct common_fit_logger_guard {
    ggml_log_callback original_callback;
    void * original_user_data;
    ggml_log_level min_level;

    explicit common_fit_logger_guard(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&original_callback, &original_user_data);
        llama_log_set(callback, this);
    }

    ~common_fit_logger_guard() {
        llama_log_set(original_callback, original_user_data);
        ggml_log_once_new_epoch(); // one-shot lines used up while muted print again from the real run
    }

    static void callback(ggml_log_level level, const char * text, void * user_data) {
        const common_fit_logger_guard * guard = (const common_fit_logger_guard *) user_data;
        const ggml_log_level level_eff = level >= guard->min_level ? level : GGML_LOG_LEVEL_DEBUG;
        guard->original_callback(level_eff, text, guard->original_user_data);
    }
};

// RAII: send llama logs below min_level to the debug log
struct common_fit_log_scope {
    common_fit_log_scope(ggml_log_level min_level) : min_level(min_level) {
        llama_log_get(&original_logger.callback, &original_logger.user_data);
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            const common_fit_log_scope * self = (const common_fit_log_scope *) user_data;
            const ggml_log_level level_eff = level >= self->min_level ? level : GGML_LOG_LEVEL_DEBUG;
            self->original_logger.callback(level_eff, text, self->original_logger.user_data);
        }, this);
    }

    ~common_fit_log_scope() {
        llama_log_set(original_logger.callback, original_logger.user_data);
        ggml_log_once_new_epoch(); // one-shot lines used up while muted print again from the real run
    }

    common_fit_log_scope(const common_fit_log_scope &) = delete;
    common_fit_log_scope & operator=(const common_fit_log_scope &) = delete;

private:
    struct {
        ggml_log_callback callback;
        void * user_data;
    } original_logger;
    ggml_log_level min_level;
};

void common_fit_count_held(llama_device_memory_data & d, size_t held) {
    d.mb.context += held;
    d.free       += int64_t(held);
}

size_t common_fit_scratch_bytes(const char * value, size_t compute_bytes) {
    if (value == nullptr || value[0] == '\0') {
        return 0;
    }
    if (std::strcmp(value, "auto") == 0) {
        return compute_bytes;
    }
    char * end = nullptr;
    const double mib = std::strtod(value, &end);
    if (end == value || *end != '\0' || !(mib > 0.0) || mib > 4096.0) {
        return 0;
    }
    return (size_t) std::ceil(mib * 1024.0 * 1024.0);
}

// One start measures the same models many times (Qwen4 with 4 slots: 120 loads of a 250K vocabulary, 90 s). While a common_fit_probe_scope
// lives, the no_alloc models and the results are kept by everything they depend on: paths, parameters, the environment, and the free
// device memory in steps of 32 MiB. LLAMA_FIT_PROBE_CACHE: 0 default, load and measure every time; 1 = keep them; 2 = do both and report differences
namespace {
struct fit_probe_result {
    std::vector<llama_device_memory_data> mem;
    std::vector<size_t>                   unmapped;
    std::vector<ggml_backend_dev_t>       devs;
    std::vector<llama_moe_tensor_info>    moe;
    uint32_t ngl = 0, ngl_skip = 0, n_ctx_train = 0, n_expert = 0;
    uint32_t n_nextn           = 0; // what g_fit_nextn_layers held after this measurement
    size_t   host_expert_bytes = 0;
    bool     cpu_unsupported   = false;
};
struct fit_probe_model_kept {
    std::string                  key;
    std::shared_ptr<llama_model> model;
    bool                         cpu_unsupported;
};
struct fit_probe_cache {
    std::vector<fit_probe_model_kept> models; // least recently used first
    std::map<std::string, fit_probe_result> results;
    std::string                  ctx_key; // the target context measured last: the parent of the drafter measured next
    std::shared_ptr<llama_model> ctx_model;
    llama_context_ptr            ctx;
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ctx_found; // what the context search of the same range gave last
    std::map<std::pair<uint32_t, uint32_t>, uint32_t> ctx_found_experts; // the same for the search that keeps every expert on the GPU
    size_t n_load = 0, n_kept = 0, n_ctx = 0, n_hit = 0;

    void drop_ctx() {
        ctx.reset();
        ctx_model.reset();
        ctx_key.clear();
    }
    ~fit_probe_cache() { drop_ctx(); }
};
thread_local std::unique_ptr<fit_probe_cache> g_fit_probe;
thread_local int                              g_fit_probe_depth = 0;
// llama_model_take_cpu_unsupported_measured() tells it once per load; a kept model or result says it again
thread_local bool                             g_fit_cpu_unsupported = false;

bool fit_take_cpu_unsupported() {
    return llama_model_take_cpu_unsupported_measured() | std::exchange(g_fit_cpu_unsupported, false);
}

template <typename T> void fit_key_add(std::string & key, const T & v) {
    key.append(reinterpret_cast<const char *>(&v), sizeof(v));
}
void fit_key_str(std::string & key, const char *& s) {
    if (s) {
        key += s;
    }
    key += '\1';
    s = nullptr;
}
template <typename T> void fit_key_struct(std::string & key, T & v) {
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11
    __builtin_clear_padding(&v); // elsewhere unequal padding only costs a hit
#endif
    fit_key_add(key, v);
}
void fit_key_env(std::string & key) {
#if defined(_WIN32)
    char ** env = _environ;
#else
    char ** env = environ;
#endif
    std::vector<std::string> vars;
    for (; env && *env; ++env) {
        if (!strncmp(*env, "LLAMA_", 6) || !strncmp(*env, "GGML_", 5) || !strncmp(*env, "CUDA_", 5)) {
            vars.push_back(*env);
        }
    }
    std::sort(vars.begin(), vars.end());
    for (const auto & v : vars) {
        key += v;
        key += '\1';
    }
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            fit_key_add(key, free >> 25);
        }
    }
}
std::string fit_key_model(const std::vector<std::string> & paths, llama_model_params mp) {
    std::string key;
    for (const auto & p : paths) {
        key += p + '\1';
    }
    for (auto * d = mp.devices; d && *d; ++d) {
        fit_key_add(key, *d);
    }
    key += '\2';
    for (auto * t = mp.tensor_buft_overrides; t && t->pattern; ++t) {
        key += t->pattern;
        fit_key_add(key, t->buft);
    }
    key += '\2';
    for (size_t i = 0; mp.tensor_split && i < llama_max_devices(); i++) {
        fit_key_add(key, mp.tensor_split[i]);
    }
    key += '\2';
    for (auto * o = mp.kv_overrides; o && o->key[0]; ++o) {
        key += o->key;
        fit_key_add(key, o->tag);
        if (o->tag == LLAMA_KV_OVERRIDE_TYPE_STR) {
            key += o->val_str;
        } else if (o->tag == LLAMA_KV_OVERRIDE_TYPE_BOOL) {
            fit_key_add(key, o->val_bool);
        } else {
            fit_key_add(key, o->val_i64);
        }
    }
    key += '\2';
    fit_key_str(key, mp.repack_cache);
    fit_key_str(key, mp.moe_mirror_dir);
    mp.devices               = nullptr;
    mp.tensor_buft_overrides = nullptr;
    mp.tensor_split          = nullptr;
    mp.kv_overrides          = nullptr;
    fit_key_struct(key, mp);
    return key;
}
std::string fit_key_ctx(llama_context_params cp) {
    std::string key;
    fit_key_str(key, cp.moe_keep_map);
    fit_key_str(key, cp.sj_kvarn_transform);
    fit_key_str(key, cp.draft_vocab_map);
    fit_key_struct(key, cp);
    return key;
}
llama_model_params fit_probe_mparams(llama_model_params mp) {
    mp.no_alloc  = true;
    mp.load_mode = LLAMA_LOAD_MODE_NONE;
    return mp;
}
std::string fit_key_target(const std::vector<std::string> & paths, const llama_model_params & mp, const llama_context_params & cp, char role) {
    std::string key;
    fit_key_env(key);
    return key + role + fit_key_model(paths, fit_probe_mparams(mp)) + fit_key_ctx(cp);
}
void fit_probe_compare(const fit_probe_result & a, const fit_probe_result & b, const char * what, uint32_t n_ctx) {
    bool same = a.mem.size() == b.mem.size() && a.devs == b.devs && a.unmapped == b.unmapped && a.moe.size() == b.moe.size() && a.ngl == b.ngl &&
        a.ngl_skip == b.ngl_skip && a.n_ctx_train == b.n_ctx_train && a.n_expert == b.n_expert && a.host_expert_bytes == b.host_expert_bytes &&
        a.cpu_unsupported == b.cpu_unsupported;
    int64_t diff = 0;
    for (size_t i = 0; same && i < a.mem.size(); i++) {
        const auto & x = a.mem[i].mb;
        const auto & y = b.mem[i].mb;
        if (x.model != y.model || x.context != y.context || x.compute != y.compute) {
            same = false;
            diff = int64_t(x.total()) - int64_t(y.total());
        }
    }
    LOG_INF("fit: kept %s at ctx %u %s (%+" PRId64 " bytes)\n", what, n_ctx, same ? "equals a new one" : "DIFFERS from a new one", diff);
}
int fit_probe_mode() {
    const char * e = std::getenv("LLAMA_FIT_PROBE_CACHE");
    return e && *e ? std::atoi(e) : 0;
}
// role: a drafter marks the target it borrows from, so a model measured as a parent is not the one measured alone
std::shared_ptr<llama_model> fit_probe_model(const std::vector<std::string> & paths, const llama_model_params & mp, char role) {
    std::string key;
    if (g_fit_probe && mp.tensor_borrow_from == nullptr) {
        fit_key_env(key);
        key += role + fit_key_model(paths, mp);
        auto & kept = g_fit_probe->models;
        for (size_t i = 0; i < kept.size(); i++) {
            if (kept[i].key == key) {
                std::rotate(kept.begin() + i, kept.begin() + i + 1, kept.end());
                g_fit_probe->n_kept++;
                g_fit_cpu_unsupported |= kept.back().cpu_unsupported;
                return kept.back().model;
            }
        }
    }
    const bool before = fit_take_cpu_unsupported();
    std::shared_ptr<llama_model> model(common_model_load(paths, mp), llama_model_deleter());
    const bool cpu_unsupported = llama_model_take_cpu_unsupported_measured();
    g_fit_cpu_unsupported = before || cpu_unsupported;
    if (g_fit_probe) {
        g_fit_probe->n_load++;
        if (model && !key.empty()) {
            if (g_fit_probe->models.size() >= 6) {
                g_fit_probe->models.erase(g_fit_probe->models.begin());
            }
            g_fit_probe->models.push_back({ std::move(key), model, cpu_unsupported });
        }
    }
    return model;
}
} // namespace

bool common_fit_probe_on() {
    return g_fit_probe != nullptr;
}

common_fit_probe_scope::common_fit_probe_scope() {
    if (g_fit_probe_depth++ == 0 && fit_probe_mode() != 0) {
        g_fit_probe = std::make_unique<fit_probe_cache>();
    }
}

common_fit_probe_scope::~common_fit_probe_scope() {
    if (--g_fit_probe_depth == 0 && g_fit_probe) {
        LOG_TRC("fit: %zu models loaded and %zu reused, %zu contexts built, %zu measurements reused (LLAMA_FIT_PROBE_CACHE=0 disables)\n",
                g_fit_probe->n_load, g_fit_probe->n_kept, g_fit_probe->n_ctx, g_fit_probe->n_hit);
        g_fit_probe.reset();
    }
}

// free and total memory of every device, host last
static void fit_read_free(std::vector<llama_device_memory_data> & ret, const std::vector<ggml_backend_dev_t> & devs) {
    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev == nullptr) {
            throw std::runtime_error("no CPU backend found");
        }
        size_t free;
        size_t total;
        ggml_backend_dev_memory(cpu_dev, &free, &total);
        ret.back().free  = free;
        ret.back().total = total;
    }
    for (size_t i = 0; i < devs.size(); i++) {
        ggml_backend_dev_t dev = devs[i];

        size_t free;
        size_t total;
        ggml_backend_dev_memory(dev, &free, &total);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_META) {
            // tensor split: the meta buffers report their largest per-device slice, so compare against the smallest card
            ggml_backend_meta_device_get_memory_min(dev, &free, &total);
        }

        // Some non-GPU accelerator backends, such as BLAS, report 0/0 and rely on
        // the host-memory fallback. For GPU-like backends, keep 0/0 so --fit does
        // not assign anything to a device with an unknown memory budget.
        if (free == 0 && total == 0) {
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                LOG_WRN("%s: device %s did not report memory; --fit will not use it\n",
                        __func__, ggml_backend_dev_name(dev));
            } else {
                free  = ret.back().free;
                total = ret.back().total;
            }
        }
        ret[i].free  = free;
        ret[i].total = total;
    }
}

static std::vector<llama_device_memory_data> common_measure_device_memory(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        std::vector<llama_moe_tensor_info> * moe_tensors = nullptr,
        llama_context * ctx_parent = nullptr,
        bool count_scratch = true,
        size_t * host_expert_bytes = nullptr,
        std::vector<size_t> * kv_tier_unmapped_out = nullptr) {
    common_fit_logger_guard logger_guard(log_level);

    const llama_model_params mparams_copy = fit_probe_mparams(*mparams);

    std::shared_ptr<llama_model> model = fit_probe_model(paths_model, mparams_copy, count_scratch ? 't' : 'd');
    if (model == nullptr) {
        const char * detail = llama_model_last_load_error();
        throw std::runtime_error(detail && detail[0] ? detail : "failed to load model");
    }

    llama_context_params cparams_copy = *cparams;
    if (ctx_parent != nullptr) {
        cparams_copy.ctx_other = ctx_parent;
    }

    if (g_fit_probe) {
        g_fit_probe->n_ctx++;
    }
    llama_context_ptr ctx(llama_init_from_model(model.get(), cparams_copy));
    if (ctx == nullptr) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    const size_t nd = llama_model_n_devices(model.get());
    std::vector<llama_device_memory_data> ret(nd + 1);
    if (kv_tier_unmapped_out) {
        kv_tier_unmapped_out->assign(nd + 1, 0);
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx.get());
    if (kv_tier_unmapped_out) {
        const auto unmapped = llama_get_kv_tier_unmapped_growth(ctx.get());
        for (const auto & [buft, bytes] : unmapped) {
            if (bytes == 0 || ggml_backend_buft_is_host(buft)) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            if (!dev) {
                continue;
            }
            bool matched = false;
            for (size_t i = 0; i < nd; i++) {
                if (dev == llama_model_get_device(model.get(), i)) {
                    (*kv_tier_unmapped_out)[i] += bytes;
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                for (size_t i = 0; i < nd; i++) {
                    ggml_backend_dev_t mdev = llama_model_get_device(model.get(), i);
                    if (ggml_backend_dev_type(mdev) != GGML_BACKEND_DEVICE_TYPE_META) {
                        continue;
                    }
                    const size_t n_sub = ggml_backend_meta_device_n_devs(mdev);
                    for (size_t j = 0; j < n_sub; ++j) {
                        if (ggml_backend_meta_device_simple_dev(mdev, j) == dev) {
                            (*kv_tier_unmapped_out)[i] += bytes;
                            matched = true;
                            break;
                        }
                    }
                    if (matched) {
                        break;
                    }
                }
            }
        }
    }

    for (const auto & [buft, mb] : memory_breakdown) {
        if (ggml_backend_buft_is_host(buft)) {
            ret.back().mb.model   += mb.model;
            ret.back().mb.context += mb.context;
            ret.back().mb.compute += mb.compute;
            continue;
        }

        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (!dev) {
            continue;
        }
        bool matched = false;
        for (size_t i = 0; i < nd; i++) {
            if (dev == llama_model_get_device(model.get(), i)) {
                ret[i].mb.model   += mb.model;
                ret[i].mb.context += mb.context;
                ret[i].mb.compute += mb.compute;
                matched = true;
                break;
            }
        }
        const std::string td1c_s = common_get_env("GGML_TS_DRAFT_ONE_CARD");
        const bool td1c_off = td1c_s == "off" || td1c_s == "-1";
        if (!matched && !td1c_off) {
            // single-card drafter buffers (GGML_TS_DRAFT_ONE_CARD) live on a simple GPU behind a Meta device:
            // fold context-owned mirrored weights (mb.model) into fixed compute so shares_model does not zero
            // them and n_ctx scaling does not distort them
            for (size_t i = 0; i < nd; i++) {
                ggml_backend_dev_t mdev = llama_model_get_device(model.get(), i);
                if (ggml_backend_dev_type(mdev) != GGML_BACKEND_DEVICE_TYPE_META) {
                    continue;
                }
                const size_t n_sub = ggml_backend_meta_device_n_devs(mdev);
                for (size_t j = 0; j < n_sub; ++j) {
                    if (ggml_backend_meta_device_simple_dev(mdev, j) == dev) {
                        ret[i].mb.context += mb.context;
                        ret[i].mb.compute += mb.compute + mb.model;
                        matched = true;
                        break;
                    }
                }
                if (matched) {
                    break;
                }
            }
        }
    }

    // fork (FIT-SCRATCH): LLAMA_FIT_COUNT_SCRATCH=<MiB>|auto (opt-in; unset or 0 = off, the fit is unchanged). The fit
    // measures weights + KV + the boot compute reserve of a no_alloc context. On the 8 GB dense preset the real peak
    // sat one writing scratch above that (146.68 MiB at -ub 256: RTX 3070, 7,819 MiB at -c 204800 against the 7,692
    // line the fit had proven). With the flag every measurement of the target (never of a drafter / MTP context, which
    // has a parent or passes count_scratch = false) carries that much more on each non-CPU device that holds a compute
    // buffer, so the fitted context, the preset line proof and the expert-cache floor all see it. It is stored with the
    // context bytes: the shared-compute rule (common_fit_extra_memory_at) compares compute buffers and must not see it.
    if (ctx_parent == nullptr && count_scratch) {
        const char * scratch_env = std::getenv("LLAMA_FIT_COUNT_SCRATCH");
        if (scratch_env != nullptr && scratch_env[0] != '\0') {
            for (size_t i = 0; i < nd; i++) {
                if (ret[i].mb.compute == 0 ||
                        ggml_backend_dev_type(llama_model_get_device(model.get(), i)) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    continue;
                }
                const size_t scratch = common_fit_scratch_bytes(scratch_env, ret[i].mb.compute);
                ret[i].mb.context += scratch;
                static bool logged = false;
                if (scratch > 0 && !logged) {
                    logged = true;
                    LOG_INF("%s: fit counts %.2f MiB of writing scratch on %s (LLAMA_FIT_COUNT_SCRATCH=%s)\n", __func__,
                            scratch / 1048576.0, ggml_backend_dev_name(llama_model_get_device(model.get(), i)), scratch_env);
                }
            }
        }
    }

    // room kept for larger prompt batches: their routed expert products take more than the compute buffer. With the context
    // bytes, as the scratch above
    if (ctx_parent == nullptr && count_scratch) {
        if (const size_t pool = llama_get_ub_reserve_pool_bytes(ctx.get()); pool > 0) {
            for (size_t i = 0; i < nd; i++) {
                if (ret[i].mb.compute > 0 && ggml_backend_dev_type(llama_model_get_device(model.get(), i)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                    ret[i].mb.context += pool;
                }
            }
        }
    }

    // [T5-IDLE] H1: account for target's layer_inp_dev buffer (n_extract * n_embd_tgt * n_batch_tgt * 4 B, ~144 MiB at -b 4096)
    // when fitting a DFlash/DSpark drafter alongside its target model so 8/10/12 GB cards budget it before --fit finishes.
    // Stored in mb.compute (not mb.context) because it scales with n_batch, not n_ctx (see common_fit_extra_memory_at).
    if (ctx_parent != nullptr && nd > 0) {
        const char * dev_inject_e = std::getenv("LLAMA_DSPARK_DEV_INJECT");
        const bool   dev_inject   = dev_inject_e == nullptr || std::atoi(dev_inject_e) != 0;
        const uint32_t n_extract  = llama_model_target_layer_ids_n(model.get());
        if (dev_inject && n_extract > 0) {
            const llama_model * model_parent = llama_get_model(ctx_parent);
            const size_t layer_inp_bytes =
                (size_t) n_extract * (size_t) llama_model_n_embd(model_parent) * (size_t) llama_n_batch(ctx_parent) * sizeof(float);
            // Output device of the parent (where layer_inp_dev is allocated); fall back to draft's primary GPU device 0.
            size_t target_idx = 0;
            const uint32_t n_parent_devs = (uint32_t) llama_model_n_devices(model_parent);
            if (n_parent_devs > 0) {
                ggml_backend_dev_t parent_last = llama_model_get_device(model_parent, n_parent_devs - 1);
                for (size_t i = 0; i < nd; ++i) {
                    if (llama_model_get_device(model.get(), i) == parent_last) {
                        target_idx = i;
                        break;
                    }
                }
            }
            if (ggml_backend_dev_type(llama_model_get_device(model.get(), target_idx)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                ret[target_idx].mb.compute += layer_inp_bytes;
            }
        }
    }

    devs.clear();
    for (int i = 0; i < llama_model_n_devices(model.get()); i++) {
        devs.push_back(llama_model_get_device(model.get(), i));
    }
    fit_read_free(ret, devs);
    if (llama_fit_count_growth()) {
        // the parent of a drafter is alive as well: its index lowers the free memory, but it is counted with the parent
        for (const llama_context * c : { (const llama_context *) ctx.get(), (const llama_context *) ctx_parent }) {
            for (const auto & [buft, bytes] : llama_get_lsa_held_bytes(c)) {
                for (size_t i = 0; i < devs.size(); i++) {
                    if (ggml_backend_buft_get_device(buft) != devs[i]) {
                        continue;
                    }
                    common_fit_count_held(ret[i], bytes);
                    if (c != ctx.get()) {
                        ret[i].mb.context -= bytes;
                    }
                }
            }
        }
    }

    bool eff_load_mtp = mparams->load_mtp;
    if (eff_load_mtp) {
        const char * skip_mtp = getenv("LLAMA_NANO_SKIP_MTP_LOAD");
        char arch_buf[64] = {};
        if (skip_mtp != nullptr && skip_mtp[0] != '\0' &&
                llama_model_meta_val_str(model.get(), "general.architecture", arch_buf, sizeof(arch_buf)) >= 0 &&
                strcmp(arch_buf, "nemochonk") == 0) {
            std::string val(skip_mtp);
            std::transform(val.begin(), val.end(), val.begin(), [](unsigned char c) { return (char) std::tolower(c); });
            if (val != "0" && val != "false" && val != "off" && val != "no") {
                eff_load_mtp = false;
            }
        }
    }
    hp_ngl         = llama_model_n_layer(model.get());
    g_fit_nextn_layers.store(eff_load_mtp ? llama_model_n_layer_nextn(model.get()) : 0);
    if (eff_load_mtp) {
        hp_ngl    += llama_model_n_layer_nextn(model.get());
    }
    // without MTP the NextN layers hold no weights but the model loader still counts them for n_gpu_layers
    hp_ngl_skip    = eff_load_mtp ? 0 : llama_model_n_layer_nextn(model.get());
    hp_n_ctx_train = llama_model_n_ctx_train(model.get());
    hp_n_expert    = llama_model_n_expert(model.get());

    if (moe_tensors) {
        const size_t count = llama_model_get_moe_tensor_info(model.get(), nullptr, 0);
        moe_tensors->resize(count);
        const size_t written = llama_model_get_moe_tensor_info(model.get(), moe_tensors->data(), moe_tensors->size());
        GGML_ASSERT(written == count);
    }
    if (host_expert_bytes) {
        *host_expert_bytes = llama_model_host_expert_bytes(model.get());
    }

    common_memory_breakdown_print(ctx.get());

    if (g_fit_probe && ctx_parent == nullptr && count_scratch) {
        g_fit_probe->ctx       = std::move(ctx);
        g_fit_probe->ctx_model = model;
    }
    return ret;
}

// as common_measure_device_memory, or the kept result of the same measurement with the free memory of now
static std::vector<llama_device_memory_data> common_get_device_memory_data_impl(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        std::vector<llama_moe_tensor_info> * moe_tensors = nullptr,
        llama_context * ctx_parent = nullptr,
        bool count_scratch = true,
        size_t * host_expert_bytes = nullptr,
        std::vector<size_t> * kv_tier_unmapped_out = nullptr) {
    if (g_fit_probe && count_scratch) {
        g_fit_probe->drop_ctx(); // free memory is read without it
    }
    std::string key;
    if (g_fit_probe && ctx_parent == nullptr && mparams->tensor_borrow_from == nullptr) {
        key = fit_key_target(paths_model, *mparams, *cparams, count_scratch ? 't' : 'd');
    }
    fit_probe_result r;
    const auto kept  = key.empty() ? decltype(g_fit_probe->results.find(key)){} : g_fit_probe->results.find(key);
    const bool found = !key.empty() && kept != g_fit_probe->results.end();
    if (found) {
        r = kept->second;
        g_fit_probe->n_hit++;
        g_fit_cpu_unsupported |= r.cpu_unsupported;
    }
    if (!found || fit_probe_mode() == 2) {
        fit_probe_result m;
        const bool before = fit_take_cpu_unsupported();
        std::unique_ptr<fit_probe_cache> held;
        if (found) {
            held.swap(g_fit_probe); // measure as if nothing had been kept
        }
        m.mem = common_measure_device_memory(paths_model, mparams, cparams, m.devs, m.ngl, m.ngl_skip, m.n_ctx_train, m.n_expert, log_level,
                &m.moe, ctx_parent, count_scratch, &m.host_expert_bytes, &m.unmapped);
        m.n_nextn             = g_fit_nextn_layers.load();
        m.cpu_unsupported     = fit_take_cpu_unsupported();
        g_fit_cpu_unsupported = before || m.cpu_unsupported;
        if (found) {
            held.swap(g_fit_probe);
            fit_probe_compare(r, m, "measurement", cparams->n_ctx);
        } else if (!key.empty()) {
            g_fit_probe->results[key] = m;
            if (g_fit_probe->ctx) {
                g_fit_probe->ctx_key = key;
            }
        }
        r = std::move(m);
    } else {
        fit_read_free(r.mem, r.devs);
    }
    devs           = r.devs;
    hp_ngl         = r.ngl;
    hp_ngl_skip    = r.ngl_skip;
    hp_n_ctx_train = r.n_ctx_train;
    hp_n_expert    = r.n_expert;
    g_fit_nextn_layers.store(r.n_nextn); // a kept result did not measure, the global is from another model then
    if (moe_tensors) {
        *moe_tensors = std::move(r.moe);
    }
    if (host_expert_bytes) {
        *host_expert_bytes = r.host_expert_bytes;
    }
    if (kv_tier_unmapped_out) {
        *kv_tier_unmapped_out = std::move(r.unmapped);
    }
    return r.mem;
}

std::vector<common_memory_breakdown_row> common_fit_measure(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        uint32_t * n_ctx_train,
        uint32_t * n_ctx,
        ggml_log_level log_level) {
    common_fit_log_scope log_scope(log_level);

    llama_model_params mparams_copy = *mparams;
    mparams_copy.no_alloc  = true;
    mparams_copy.load_mode = LLAMA_LOAD_MODE_NONE;

    llama_model_ptr model(common_model_load(paths_model, mparams_copy));
    if (!model) {
        const char * detail = llama_model_last_load_error();
        throw std::runtime_error(detail && detail[0] ? detail : "failed to load model");
    }

    llama_context_ptr ctx(llama_init_from_model(model.get(), *cparams));
    if (!ctx) {
        throw std::runtime_error("failed to create llama_context from model");
    }

    if (n_ctx_train) {
        *n_ctx_train = llama_model_n_ctx_train(model.get());
    }
    if (n_ctx) {
        *n_ctx = llama_n_ctx(ctx.get());
    }

    return common_memory_breakdown_rows(ctx.get());
}

common_memory_reports common_measure_memory(common_params & params) {
    common_sjkvarn_tail_default_apply(params); // SJTAIL: router memory probe sees the Gemma q8_0 tail too
    const ggml_log_level log_level = params.verbosity >= LOG_LEVEL_DEBUG ? GGML_LOG_LEVEL_DEBUG : GGML_LOG_LEVEL_ERROR;
    const std::vector<std::string> paths_model = params.model.get_paths();

    common_memory_reports res;

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    struct moe_arena_restore {
        const std::string before = common_get_env("LLAMA_MOE_ARENA");

        ~moe_arena_restore() {
            if (common_get_env("LLAMA_MOE_ARENA") != before) {
                common_set_env("LLAMA_MOE_ARENA", before);
            }
        }
    } restore_arena;

    // max: what --fit picks now, no-op with -fit off
    {
        // Keep fitted overrides alive for the max measurement and out of subsequent fits.
        auto params_fit = params;
        auto mparams_fit = common_model_params_to_llama(params_fit);
        auto cparams_fit = cparams;
        common_fit_apply(params_fit, mparams_fit, cparams_fit);
        res.info_max = common_fit_measure(paths_model, &mparams_fit, &cparams_fit, &res.n_ctx_train, &res.n_ctx_max, log_level);
    }

    // min: the smallest context --fit may pick (--fit only changes n_ctx when it is 0)
    uint32_t n_ctx_min = cparams.n_ctx;
    if (n_ctx_min == 0 && params.fit_params) {
        const uint32_t n_streams = cparams.kv_unified ? 1 : std::max<uint32_t>(1, cparams.n_seq_max);
        // -c 0 sets fit_params_min_ctx to UINT32_MAX, cap at n_ctx_train like --fit
        n_ctx_min = (uint32_t) std::min<uint64_t>(
            uint64_t(params.fit_params_min_ctx) * n_streams,
            uint64_t(res.n_ctx_train) * n_streams);
    }
    if (n_ctx_min == 0 || n_ctx_min >= res.n_ctx_max) {
        // nothing to reduce, or -fit off with the trained context
        res.n_ctx_min = res.n_ctx_max;
        res.info_min  = res.info_max;
    } else {
        cparams.n_ctx = n_ctx_min;
        res.info_min  = common_fit_measure(paths_model, &mparams, &cparams, nullptr, &res.n_ctx_min, log_level);
    }

    return res;
}

common_device_memory_data_vec common_get_device_memory_data(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level) {
    std::vector<llama_device_memory_data> impl = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_ngl_skip, hp_n_ctx_train, hp_n_expert, log_level);

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    return ret;
}

static fit_probe_result common_measure_with_parent(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        const std::vector<std::string> & paths_parent,
        const llama_model_params * mparams_parent,
        const llama_context_params * cparams_parent,
        ggml_log_level log_level) {
    common_fit_logger_guard logger_guard(log_level);

    // the target was measured just before with the same parameters: its context is the parent
    std::shared_ptr<llama_model> model_parent;
    llama_context_ptr            ctx_parent;
    const llama_model_params mparams_parent_copy = fit_probe_mparams(*mparams_parent);
    if (g_fit_probe && g_fit_probe->ctx && g_fit_probe->ctx_key == fit_key_target(paths_parent, *mparams_parent, *cparams_parent, 't')) {
        model_parent = g_fit_probe->ctx_model;
        ctx_parent   = std::move(g_fit_probe->ctx);
    }
    if (g_fit_probe) {
        g_fit_probe->drop_ctx();
    }
    if (ctx_parent == nullptr) {
        model_parent = fit_probe_model(paths_parent, mparams_parent_copy, 't');
        if (model_parent == nullptr) {
            throw std::runtime_error("failed to load parent model");
        }
        if (g_fit_probe) {
            g_fit_probe->n_ctx++;
        }
        ctx_parent.reset(llama_init_from_model(model_parent.get(), *cparams_parent));
        if (ctx_parent == nullptr) {
            throw std::runtime_error("failed to create parent llama_context");
        }
    }

    // W-MU-1 F2: the draft probe gets the cell count the runtime gives it (common/speculative.cpp, SJ-KVaRN shared pool:
    // a plain unified draft KV of n_ctx + n_seq x (sink + ring) cells), else --fit under-measures it when nothing clamps
    // the draft KV to a window (DRAFTCAP default window = the slot ctx). Same condition as the runtime; a no-op for one slot.
    llama_context_params cparams_draft = *cparams;
    if (cparams_draft.kv_unified && cparams_draft.n_seq_max > 1 && cparams_draft.sj_kvarn_bits_k == 0 &&
        llama_sj_kvarn_sealed_end(ctx_parent.get()) >= 0 && llama_n_ctx_seq(ctx_parent.get()) == llama_n_ctx(ctx_parent.get())) {
        const uint32_t unsealed = (uint32_t) std::max(0, llama_sj_kvarn_seq_unsealed_max(ctx_parent.get()));
        cparams_draft.n_ctx = GGML_PAD(llama_n_ctx(ctx_parent.get()) + cparams_draft.n_seq_max*unsealed, 256);
    }

    fit_probe_result r;
    r.mem = common_get_device_memory_data_impl(
            paths_model, mparams, &cparams_draft, r.devs, r.ngl, r.ngl_skip, r.n_ctx_train, r.n_expert,
            log_level, nullptr, ctx_parent.get(), false, nullptr, &r.unmapped);
    return r;
}

common_device_memory_data_vec common_get_device_memory_data_with_parent(
        const std::vector<std::string> & paths_model,
        const llama_model_params * mparams,
        const llama_context_params * cparams,
        const std::vector<std::string> & paths_parent,
        const llama_model_params * mparams_parent,
        const llama_context_params * cparams_parent,
        std::vector<ggml_backend_dev_t> & devs,
        uint32_t & hp_ngl,
        uint32_t & hp_ngl_skip,
        uint32_t & hp_n_ctx_train,
        uint32_t & hp_n_expert,
        ggml_log_level log_level,
        std::vector<size_t> * kv_tier_unmapped_out) {
    std::string key;
    if (g_fit_probe && mparams->tensor_borrow_from == nullptr && mparams_parent->tensor_borrow_from == nullptr) {
        key = fit_key_target(paths_parent, *mparams_parent, *cparams_parent, 'p') + fit_key_model(paths_model, fit_probe_mparams(*mparams)) + fit_key_ctx(*cparams);
    }
    fit_probe_result r;
    const auto kept = key.empty() ? decltype(g_fit_probe->results.find(key)){} : g_fit_probe->results.find(key);
    if (!key.empty() && kept != g_fit_probe->results.end()) {
        r = kept->second;
        g_fit_probe->n_hit++;
    } else {
        r = common_measure_with_parent(paths_model, mparams, cparams, paths_parent, mparams_parent, cparams_parent, log_level);
        if (!key.empty()) {
            g_fit_probe->results[key] = r;
        }
    }
    if (g_fit_probe && fit_probe_mode() == 2) {
        std::unique_ptr<fit_probe_cache> held;
        held.swap(g_fit_probe);
        const fit_probe_result m = common_measure_with_parent(paths_model, mparams, cparams, paths_parent, mparams_parent, cparams_parent, log_level);
        held.swap(g_fit_probe);
        fit_probe_compare(r, m, "drafter measurement", cparams->n_ctx);
    }
    devs           = r.devs;
    hp_ngl         = r.ngl;
    hp_ngl_skip    = r.ngl_skip;
    hp_n_ctx_train = r.n_ctx_train;
    hp_n_expert    = r.n_expert;
    if (kv_tier_unmapped_out) {
        *kv_tier_unmapped_out = r.unmapped;
    }
    const auto & impl = r.mem;

    common_device_memory_data_vec ret(impl.size());
    for (size_t i = 0; i < impl.size(); i++) {
        ret[i].total   = impl[i].total;
        ret[i].free    = impl[i].free;
        ret[i].model   = impl[i].mb.model;
        ret[i].context = impl[i].mb.context;
        ret[i].compute = impl[i].mb.compute;
    }
    return ret;
}

common_fit_extra_memory common_fit_extra_memory_at(
        const common_fit_extra_memory & measured, uint32_t n_ctx_measured, uint32_t n_ctx, size_t compute_main, bool shares_compute) {
    common_fit_extra_memory ret = measured;
    if (n_ctx != n_ctx_measured && n_ctx_measured > 0) {
        ret.context = (size_t) std::ceil((double) measured.context * n_ctx / n_ctx_measured);
    }
    if (shares_compute) {
        // the shared buffer is grown to the larger of the two graphs (ggml_gallocr donor rule): only the growth is new
        ret.compute = measured.compute > compute_main ? measured.compute - compute_main : 0;
    }
    return ret;
}

common_params_fit_status common_fit_vram_margin_status(int64_t free_bytes, size_t used_bytes, size_t margin_bytes) {
    if (free_bytes < 0 || used_bytes > (uint64_t)free_bytes) {
        return COMMON_PARAMS_FIT_STATUS_NO_ROOM;
    }
    return (uint64_t)free_bytes - used_bytes >= margin_bytes ?
        COMMON_PARAMS_FIT_STATUS_SUCCESS : COMMON_PARAMS_FIT_STATUS_FAILURE;
}

bool common_fit_verify_compact_safe(bool complete, const std::vector<int64_t> & headroom, const std::vector<int64_t> & margins, int64_t floor) {
    if (!complete || headroom.empty() || headroom.size() != margins.size()) {
        return false;
    }
    const int64_t min_margin = std::max<int64_t>(floor, 300ll * 1024 * 1024);
    for (size_t i = 0; i < margins.size(); i++) {
        if (margins[i] < min_margin || headroom[i] < margins[i]) {
            return false;
        }
    }
    return true;
}

static bool common_q4p_kvfit_enabled() {
    const char * v = std::getenv("LLAMA_Q4P_KVFIT");
    if (v == nullptr || v[0] == '\0') {
        return false;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "OFF") == 0 ||
        std::strcmp(v, "false") == 0 || std::strcmp(v, "FALSE") == 0 ||
        std::strcmp(v, "no") == 0 || std::strcmp(v, "NO") == 0) {
        return false;
    }
    return true;
}

static void common_params_fit_impl(
        const std::vector<std::string> & paths_model, struct llama_model_params * mparams, struct llama_context_params * cparams,
        float * tensor_split, struct llama_model_tensor_buft_override * tensor_buft_overrides,
        common_moe_cache_params * moe_cache, const size_t * margins_s, uint32_t n_ctx_min,
        const common_fit_extra_model * extra, enum ggml_log_level log_level, bool * margins_verified, uint32_t n_ctx_preset_max,
        bool preset_total_margin, size_t * verified_free_min, size_t * extra_device_bytes, bool allow_kv_share_stepdown,
        size_t * elastic_keep_bytes, common_fit_moe_mode moe_mode, common_fit_moe_placement & moe_placement,
        bool kv_gpu_tokens_explicit, bool op_offload_explicit, size_t * verified_full_kv_past_margin,
        std::vector<std::pair<std::string, size_t>> * extra_device_bytes_by_name,
        bool ctx_left_to_fit, bool users_rule) {
    // tensor split: every device holds a slice of every layer, so the only free variable is the context. The model is one
    // meta device whose buffers report their largest per-device slice and whose memory is that of the smallest card
    // (common_get_device_memory_data_impl), so the single-device context fit applies. LLAMA_FIT_SM_TENSOR=0: old refusal.
    const bool sm_tensor = mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR;
    // under tensor split every model load (the measurement loads, the drafter) makes its own meta device: match those by
    // type, and also match a single-card / non-tensor-split drafter device (GGML_TS_DRAFT_ONE_CARD or -devd / DFlash 2)
    // against its parent meta device so fit accounts for drafter VRAM on sub-devices accurately
    const std::string td1c_env = common_get_env("GGML_TS_DRAFT_ONE_CARD");
    const bool td1c_off = td1c_env == "off" || td1c_env == "-1";
    const bool td1c_on = !td1c_env.empty() && !td1c_off;
    const bool ts_draft_one_card = td1c_on || (extra != nullptr && extra->cparams != nullptr &&
            extra->cparams->ctx_type == LLAMA_CONTEXT_TYPE_MTP && !td1c_off);
    const bool single_gpu_extra  = extra != nullptr && extra->mparams != nullptr &&
            extra->mparams->split_mode != LLAMA_SPLIT_MODE_TENSOR;
    const bool allow_meta_subdev = ts_draft_one_card || single_gpu_extra;
    auto meta_contains = [](ggml_backend_dev_t meta_dev, ggml_backend_dev_t simple_dev) {
        if (ggml_backend_dev_type(meta_dev) != GGML_BACKEND_DEVICE_TYPE_META) {
            return false;
        }
        const size_t n_sub = ggml_backend_meta_device_n_devs(meta_dev);
        for (size_t j = 0; j < n_sub; ++j) {
            if (ggml_backend_meta_device_simple_dev(meta_dev, j) == simple_dev) {
                return true;
            }
        }
        return false;
    };
    auto same_dev = [&](ggml_backend_dev_t a, ggml_backend_dev_t b) {
        return a == b || (sm_tensor && (
                (ggml_backend_dev_type(a) == GGML_BACKEND_DEVICE_TYPE_META &&
                 ggml_backend_dev_type(b) == GGML_BACKEND_DEVICE_TYPE_META) ||
                (allow_meta_subdev && (meta_contains(b, a) || meta_contains(a, b)))));
    };
    if (sm_tensor && common_get_env("LLAMA_FIT_SM_TENSOR") == "0") {
        throw common_params_fit_exception("llama_params_fit is not implemented for SPLIT_MODE_TENSOR, abort");
    }
    constexpr int64_t MiB = 1024*1024;
    typedef std::vector<llama_device_memory_data> dmds_t;
    const llama_model_params default_mparams = llama_model_default_params();

    { std::lock_guard<std::mutex> lk(g_fit_slow_mu); g_fit_slow_warning.clear(); } // [MC09-MTPGPU] each fit run re-decides

    std::vector<ggml_backend_dev_t> devs;
    g_fit_draft_needs_host = false;
    cparams->n_ubatch_reserve = 0; // set below, by a partial expert placement that keeps room for larger prompt batches
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert
    uint32_t fit_main_nextn = 0; // the model's own draft layers, the last ones of hp_ngl
    std::vector<llama_moe_tensor_info> moe_tensors;

    if (moe_cache) {
        moe_cache->fit_selected = false;
    }

    // with non-unified kv, we need to take into account n_streams
    // for example, if memory can hold more than model's trained context size, we must extend the n_ctx to hold enough n_streams
    const uint32_t n_streams  = cparams->kv_unified ? 1 : std::max<uint32_t>(1, cparams->n_seq_max);
    const bool     n_ctx_auto = cparams->n_ctx == 0 || n_ctx_preset_max != 0;

    dmds_t   dmds_extra;       // memory of the extra model, laid out on the devices of the main model
    std::vector<std::pair<std::string, llama_memory_breakdown_data>> dmds_extra_phys; // per physical draft GPU breakdown
    std::vector<size_t> dmds_extra_unmapped; // unmapped Stage 1 KV-tier growth of the extra model per device
    uint32_t n_ctx_extra = 0;  // context that memory was measured at
    bool extra_complete = true;
    size_t   extra_added_bytes = 0;
    uint32_t extra_added_ctx   = 0;
    bool     extra_added_valid = false;
    std::vector<int64_t> preset_free;
    std::vector<size_t> preset_lines;
    std::vector<size_t> preset_targets;

    // fork (DFIT): report what the extra model (a separate drafter or built-in MTP context) takes on the GPUs at the
    // fitted context, so the MoE cache auto-size (sized after the fit) can leave at least that much free
    struct extra_report_t {
        std::function<void()> fn;
        ~extra_report_t() { fn(); }
    } extra_report { [&] {
        if (!extra_device_bytes || !extra || !extra_complete || dmds_extra.empty()) {
            return;
        }
        if (extra->shares_compute) {
            if (extra_added_valid && extra_added_ctx == cparams->n_ctx) {
                *extra_device_bytes = extra_added_bytes;
            }
            return;
        }
        size_t sum = 0;
        for (size_t id = 0; id < devs.size() && id < dmds_extra.size(); id++) {
            const llama_memory_breakdown_data & mb = dmds_extra[id].mb;
            const common_fit_extra_memory mem = common_fit_extra_memory_at(
                {mb.model, mb.context, mb.compute}, n_ctx_extra, cparams->n_ctx, 0, false);
            sum += mem.model + mem.context + mem.compute;
        }
        *extra_device_bytes = sum;
        if (extra_device_bytes_by_name && !dmds_extra_phys.empty()) {
            extra_device_bytes_by_name->clear();
            for (const auto & [dname, mb] : dmds_extra_phys) {
                const common_fit_extra_memory mem = common_fit_extra_memory_at(
                    {mb.model, mb.context, mb.compute}, n_ctx_extra, cparams->n_ctx, 0, false);
                extra_device_bytes_by_name->emplace_back(dname, mem.model + mem.context + mem.compute);
            }
        }
    } };

    // the extra model competes for the same memory as the main model, add it to every measurement
    // its memory is measured again whenever the context it follows changes: both its KV cache and its compute graph
    // depend on the context (flash-attention workspace grows with n_kv), so it is measured at the probed context itself
    // a context that shares the compute buffers of the main context (MTP, single device) adds its KV cache and only the
    // growth of the shared compute buffer beyond the main context's own need (common_fit_extra_memory_at)
    auto add_extra_memory = [&](dmds_t & dmds, const llama_model_params * placement = nullptr,
            std::vector<size_t> * kv_tier_unmapped_out = nullptr) {
        // fork: a dry-run probe must not raise the preset's initial memory budget.
        for (size_t id = 0; id < preset_free.size(); ++id) {
            dmds[id].free = std::min(dmds[id].free, preset_free[id]);
        }
        if (extra == nullptr) {
            return;
        }

        // tensor split never shares the compute buffers between the target and the draft context (llama-context.cpp)
        const bool shares_compute = extra->shares_compute && devs.size() == 1 && !sm_tensor;

        const uint32_t n_ctx_measure = cparams->n_ctx;

        if (dmds_extra.empty() || n_ctx_extra != n_ctx_measure) {
            std::vector<ggml_backend_dev_t> devs_extra;
            uint32_t ngl_extra = 0;
            uint32_t nsk_extra = 0;
            uint32_t nct_extra = 0;
            uint32_t nex_extra = 0;

            llama_context_params cparams_placement;
            auto * cparams_extra = extra->cparams;
            const auto * mparams_main = placement ? placement : mparams;
            const auto * mparams_extra = placement && extra->shares_model ? placement : extra->mparams;
            if (placement) {
                cparams_placement = *cparams_extra;
                cparams_placement.moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
                cparams_extra = &cparams_placement;
            }
            cparams_extra->n_ctx = n_ctx_measure;

            LOG_TRC("%s: getting device memory data for the extra model at a context size of %" PRIu32 ":\n",
                __func__, n_ctx_measure);

            dmds_t measured;
            std::vector<size_t> measured_unmapped;
            try {
                if (shares_compute || (placement && cparams_extra->ctx_type == LLAMA_CONTEXT_TYPE_MTP)) {
                    // Use the same serialized target/drafter relationship as real startup. An
                    // isolated MTP probe cannot attach the shared expert cache or compute donor.
                    const auto data = common_get_device_memory_data_with_parent(
                        extra->paths_model, mparams_extra, cparams_extra, paths_model, mparams_main, cparams,
                        devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, log_level, &measured_unmapped);
                    measured.resize(data.size());
                    for (size_t i = 0; i < data.size(); ++i) {
                        measured[i].mb.model   = data[i].model;
                        measured[i].mb.context = data[i].context;
                        measured[i].mb.compute = data[i].compute;
                    }
                } else {
                    common_fit_log_scope quiet_probe(GGML_LOG_LEVEL_NONE);
                    try {
                        measured = common_get_device_memory_data_impl(
                            extra->paths_model, mparams_extra, cparams_extra, devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, log_level,
                            nullptr, nullptr, false, nullptr, &measured_unmapped);
                    } catch (const std::runtime_error &) {
                        // fork: a drafter that borrows the target's embedding/head (DFlash/DSpark without tok_embd)
                        // needs a parent context to be created; measure it next to a no_alloc parent instead
                        devs_extra.clear();
                        measured_unmapped.clear();
                        const auto data = common_get_device_memory_data_with_parent(
                            extra->paths_model, mparams_extra, cparams_extra, paths_model, mparams_main, cparams,
                            devs_extra, ngl_extra, nsk_extra, nct_extra, nex_extra, log_level, &measured_unmapped);
                        measured.resize(data.size());
                        for (size_t i = 0; i < data.size(); ++i) {
                            measured[i].mb.model   = data[i].model;
                            measured[i].mb.context = data[i].context;
                            measured[i].mb.compute = data[i].compute;
                        }
                    }
                }
            } catch (const std::runtime_error & e) {
                // the extra model is optional, fit the main model alone rather than giving up
                LOG_WRN("%s: failed to measure the memory of the extra model, fitting without it: %s\n", __func__, e.what());
                extra_complete = false;
                dmds_extra = dmds_t(devs.size() + 1);
                dmds_extra_phys.clear();
                dmds_extra_unmapped.assign(devs.size(), 0);
                n_ctx_extra = n_ctx_measure;
                return;
            }

            dmds_extra = dmds_t(devs.size() + 1);
            dmds_extra_phys.clear();
            dmds_extra_unmapped.assign(devs.size(), 0);
            dmds_extra.back().mb = measured.back().mb;
            for (size_t je = 0; je < devs_extra.size(); je++) {
                bool found = false;
                for (size_t id = 0; id < devs.size(); id++) {
                    if (same_dev(devs_extra[je], devs[id])) {
                        found = true;
                        dmds_extra[id].mb.model   += measured[je].mb.model;
                        dmds_extra[id].mb.context += measured[je].mb.context;
                        dmds_extra[id].mb.compute += measured[je].mb.compute;
                        if (je < measured_unmapped.size()) {
                            dmds_extra_unmapped[id] += measured_unmapped[je];
                        }
                        break;
                    }
                }
                if (found && devs_extra[je] != nullptr && ggml_backend_dev_name(devs_extra[je]) != nullptr) {
                    llama_memory_breakdown_data pmb = measured[je].mb;
                    if (extra->shares_model) {
                        pmb.model = 0;
                    }
                    dmds_extra_phys.emplace_back(ggml_backend_dev_name(devs_extra[je]), pmb);
                }
                if (!found) {
                    extra_complete = false;
                }
            }
            if (extra->shares_model) {
                for (llama_device_memory_data & dmd : dmds_extra) {
                    dmd.mb.model = 0;
                }
            }

            n_ctx_extra = n_ctx_measure;
        }

        size_t added_sum = 0;
        for (size_t id = 0; id < dmds.size(); id++) {
            const llama_memory_breakdown_data & mb = dmds_extra[id].mb;
            const common_fit_extra_memory mem = common_fit_extra_memory_at(
                {mb.model, mb.context, mb.compute}, n_ctx_extra, cparams->n_ctx, dmds[id].mb.compute, shares_compute);
            if (shares_compute && id < devs.size()) {
                LOG_TRC("%s: extra model at a context size of %" PRIu32 " on %s: KV cache %" PRId64 " MiB, compute %" PRId64
                    " MiB next to the main context's %" PRId64 " MiB -> shared buffer grows by %" PRId64 " MiB\n", __func__,
                    cparams->n_ctx, ggml_backend_dev_name(devs[id]), int64_t(mem.context/MiB), int64_t(mb.compute/MiB),
                    int64_t(dmds[id].mb.compute/MiB), int64_t(mem.compute/MiB));
            }
            if (id < devs.size()) {
                added_sum += mem.model + mem.context + mem.compute;
            }
            dmds[id].mb.model   += mem.model;
            dmds[id].mb.context += mem.context;
            dmds[id].mb.compute += mem.compute;
        }
        if (kv_tier_unmapped_out != nullptr && !dmds_extra_unmapped.empty()) {
            if (kv_tier_unmapped_out->size() < devs.size()) {
                kv_tier_unmapped_out->resize(devs.size(), 0);
            }
            for (size_t id = 0; id < devs.size() && id < dmds_extra_unmapped.size(); id++) {
                const size_t u = dmds_extra_unmapped[id];
                (*kv_tier_unmapped_out)[id] = (u > SIZE_MAX - (*kv_tier_unmapped_out)[id])
                        ? SIZE_MAX
                        : ((*kv_tier_unmapped_out)[id] + u);
            }
        }
        if (extra_complete) {
            extra_added_bytes = added_sum;
            extra_added_ctx   = cparams->n_ctx;
            extra_added_valid = true;
        } else {
            extra_added_valid = false;
        }
    };

    // A tiered KV cache (--kv-tier) maps only its first records at boot, so what a probe leaves free is not all spare: say how
    // much the cache still grows and how much of that the card cannot hold (its oldest records then live in host memory)
    auto log_kv_growth = [&](int64_t left, size_t unmapped, size_t margin) {
        if (unmapped == 0) {
            return;
        }
        static std::atomic<uint64_t> last_sig{0}; // the fit runs several times per boot
        const uint64_t sig = (uint64_t(cparams->n_ctx) << 32) | uint64_t(unmapped/MiB);
        if (last_sig.exchange(sig, std::memory_order_relaxed) == sig) {
            return;
        }
        const int64_t over = int64_t(unmapped) - (left - int64_t(margin));
        if (over <= 0) {
            LOG_INF("%s: the KV cache grows by up to %zu MiB of the %" PRId64 " MiB left, all of it fits on the GPU\n", __func__,
                unmapped/MiB, left/MiB);
        } else {
            LOG_INF("%s: of the %" PRId64 " MiB left the KV cache at ctx %" PRIu32 " needs up to %zu MiB as it fills: %" PRId64 " MiB more than "
                "the GPU holds next to the margin of %zu MiB, the oldest cells then go to host memory and replies get slower "
                "(a smaller -c keeps all on the GPU)\n", __func__, left/MiB, cparams->n_ctx, unmapped/MiB, over/MiB, margin/MiB);
        }
    };

    // #308: do the experts of the model's own draft layers stay on the GPU for as long as others can move?
    const auto draft_expert_bytes = [&] {
        return common_fit_moe_draft_expert_bytes(moe_tensors, hp_ngl - std::min(hp_ngl, fit_main_nextn), hp_ngl);
    };
    const auto keep_draft_layers = [&](uint64_t bytes) {
        return common_fit_moe_keep_draft_layers(mparams->load_mtp, mparams->compact_draft_moe_mode, bytes,
                common_get_env("LLAMA_MTP_KEEP_GPU").c_str(), common_get_env("GGML_MOE_CACHE_MTP_SHARED").c_str());
    };
    // Layers that are placed one by one: the draft layer goes last, but on a card that is too small it goes (the start says so)
    const auto draft_layer_in_host = [&] {
        if (hp_nex == 0 || mparams->tensor_buft_overrides == nullptr || !keep_draft_layers(0)) {
            return false;
        }
        for (const auto * o = mparams->tensor_buft_overrides; o->pattern != nullptr; o++) {
            if (!ggml_backend_buft_is_host(o->buft)) {
                continue;
            }
            const std::regex re(o->pattern);
            // every pattern of the fit that takes a part of the experts takes this tensor
            const auto takes = [&](uint32_t il) { return std::regex_search("blk." + std::to_string(il) + ".ffn_down_exps.weight", re); };
            if (takes(UINT32_MAX)) {
                continue; // names no layer (--cpu-moe): the loader keeps the draft layer on the GPU
            }
            for (uint32_t il = hp_ngl - std::min(hp_ngl, fit_main_nextn); il < hp_ngl; il++) {
                if (takes(il)) {
                    return true;
                }
            }
        }
        return false;
    };

    const auto note_draft_layer = [&] {
        const bool     draft_host  = draft_layer_in_host();
        const uint64_t draft_bytes = draft_host ? draft_expert_bytes() : 0;
        moe_placement.draft_in_host      = draft_host && keep_draft_layers(draft_bytes);
        moe_placement.draft_host_by_size = draft_host && !moe_placement.draft_in_host ? draft_bytes : 0;
    };

    auto verify_final_fit = [&] {
        note_draft_layer();
        if (!margins_verified) {
            return;
        }
        try {
            std::vector<llama_moe_tensor_info> final_tensors;
            size_t final_host_expert_bytes = 0;
            std::vector<size_t> final_kv_tier_unmapped;
            const auto expected_devs = devs;
            dmds_t final_memory = common_get_device_memory_data_impl(
                paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level,
                &final_tensors, nullptr, true, &final_host_expert_bytes, &final_kv_tier_unmapped);
            bool devs_same = devs.size() == expected_devs.size();
            for (size_t id = 0; devs_same && id < devs.size(); id++) {
                devs_same = same_dev(devs[id], expected_devs[id]);
            }
            if (devs.empty() || !devs_same || final_memory.size() != devs.size() + 1) {
                return;
            }
            // Probe the drafter again against the final target placement, even at the same context size.
            dmds_extra.clear();
            dmds_extra_phys.clear();
            dmds_extra_unmapped.clear();
            const dmds_t main_memory = final_memory;
            add_extra_memory(final_memory, nullptr, &final_kv_tier_unmapped);
            size_t compute = 0;
            for (size_t id = 0; id < devs.size(); id++) {
                compute = std::max(compute, final_memory[id].mb.total() - (main_memory[id].mb.model + main_memory[id].mb.context));
            }
            std::vector<int64_t> headroom;
            std::vector<size_t>  full_kv_past_margin;
            std::vector<int64_t> targets;
            for (size_t id = 0; id < devs.size(); id++) {
                const int64_t h = final_memory[id].free - int64_t(final_memory[id].mb.total());
                headroom.push_back(h);
                targets.push_back(margins_s[id]);
                const size_t unmapped = id < final_kv_tier_unmapped.size() ? final_kv_tier_unmapped[id] : 0;
                const size_t h_pos = h > 0 ? size_t(h) : 0;
                if (devs.size() == 1) {
                    log_kv_growth(h, unmapped, margins_s[id]);
                    moe_placement.kv_grow = int64_t(unmapped);
                    // beside the margin and the prompt's work memory, and above the line where the running cache starts to move cells; both
                    // beside what the driver takes late
                    moe_placement.left    = h - int64_t(LLAMA_LATE_DRIVER_BYTES) - std::max(int64_t(margins_s[id]) + COMMON_FIT_CELLS_WORK_BYTES, int64_t(llama_kv_tier_spill_line(final_memory[id].total, common_fit_screen_line_on() ? devs[id] : nullptr)));
                    moe_placement.kv_over = unmapped > 0 ? int64_t(unmapped) - (h - int64_t(margins_s[id])) : std::min<int64_t>(0, int64_t(margins_s[id]) - h);
                }
                full_kv_past_margin.push_back(llama_kv_tier_fit_headroom(h_pos, margins_s[id], unmapped));
            }
            if (!extra_complete) {
                return;
            }
            for (size_t id = 0; id < devs.size(); id++) {
                if (headroom[id] < targets[id]) {
                    return;
                }
            }
            // Only enforce the ggml-cuda provider pool's reserve/minimum-slab floor when fit selected a split
            // placement or the user explicitly demanded --moe-cache; in implicit AUTO with host-arena experts
            // (e.g. small-card *qwen4 presets), llama_context auto-sizes llama_moe_cache post-fit cleanly.
            const bool moe_cache_required = moe_cache &&
                (moe_cache->fit_selected || moe_cache->mode_explicit || moe_cache->budget_mib > 0) &&
                moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF;
            if (moe_cache_required && !final_tensors.empty() &&
                !common_moe_cache_evaluate_fit(moe_cache, final_tensors, devs, final_memory, targets).feasible) {
                return;
            }
            if (verified_free_min) {
                *verified_free_min = size_t(std::max(int64_t(0), *std::min_element(headroom.begin(), headroom.end())));
            }
            if (verified_full_kv_past_margin) {
                *verified_full_kv_past_margin = full_kv_past_margin.empty()
                        ? 0 : *std::min_element(full_kv_past_margin.begin(), full_kv_past_margin.end());
            }
            moe_placement.host_expert_bytes = final_host_expert_bytes;
            moe_placement.has_moe_experts   = hp_nex > 0;
            llama_kv_tier_set_compute(compute);
            *margins_verified = true;
        } catch (const std::runtime_error & e) {
            LOG_WRN("%s: cannot verify final memory margins: %s\n", __func__, e.what());
        }
    };

    // [Q4P_KVFIT] Opt-in (LLAMA_Q4P_KVFIT=1, default off): when SJ-KVaRN KV for the full context fits on the GPU
    // alongside all experts, default --kv-gpu-tokens to 0 instead of 32768 (which forces host CLOCK paging).
    const common_gguf_info kvfit_info = paths_model.empty() ? common_gguf_info{} : common_get_gguf_info(paths_model.front());
    const std::string & kvfit_arch = kvfit_info.family;
    const bool inkling_arch = kvfit_arch == "inkling2" || kvfit_arch == "inkling2_loop";
    auto has_cpu_ffn_override = [](const llama_model_tensor_buft_override * tbo) {
        for (; tbo && (tbo->pattern || tbo->buft); ++tbo) {
            if (tbo->pattern &&
                (std::strstr(tbo->pattern, "ffn") != nullptr || std::strstr(tbo->pattern, "exps") != nullptr) &&
                tbo->buft && ggml_backend_buft_is_host(tbo->buft)) {
                return true;
            }
        }
        return false;
    };
    auto apply_inkling_op_offload = [&](const llama_model_params & mp, llama_context_params & cp) {
        if (inkling_arch && !op_offload_explicit && cp.op_offload && has_cpu_ffn_override(mp.tensor_buft_overrides)) {
            // Inkling with CPU experts streams/caches experts cleanly only with op_offload disabled; keeping op_offload=true
            // tries to stage every host expert tensor in a multi-GiB CUDA compute buffer and OOMs before boot.
            cp.op_offload = false;
        }
    };
    apply_inkling_op_offload(*mparams, *cparams);
    const bool kvfit_qsa_arch = common_gguf_qsa_clock_capable(kvfit_info);
    const bool kvfit_eligible = common_q4p_kvfit_enabled() && !kv_gpu_tokens_explicit && kvfit_qsa_arch &&
            cparams->kv_gpu_tokens > 0 && cparams->sj_kvarn_bits_k == 4 && cparams->sj_kvarn_bits_v == 4 &&
            (cparams->sj_kvarn_body_type == GGML_TYPE_F32 || cparams->sj_kvarn_body_type == GGML_TYPE_COUNT);
    if (kvfit_eligible && cparams->n_seq_max > 1) {
        const char * clock_env = std::getenv("GGML_CUDA_QSA_RESIDENT_CLOCK");
        const bool clock_ok = !clock_env || std::atoi(clock_env) != 0;
        if (!clock_ok) {
            const uint32_t prev = cparams->kv_gpu_tokens;
            cparams->kv_gpu_tokens = 0;
            static std::atomic<bool> logged_kvfit_ms{false};
            if (!logged_kvfit_ms.exchange(true, std::memory_order_relaxed)) {
                LOG_INF("%s: [Q4P_KVFIT] multi-stream SJ-KVaRN (n_seq_max=%" PRIu32 ") without CLOCK requires full GPU KV: "
                    "defaulting --kv-gpu-tokens 0 (was %" PRIu32 ")\n", __func__, cparams->n_seq_max, prev);
            }
        }
    }

    // step 1: get data for default parameters and check whether any changes are necessary in the first place

    LOG_TRC("%s: getting device memory data for initial parameters:\n", __func__);
    dmds_t dmds_full = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, &moe_tensors);
    // [MC09-MTPGPU] the main model's NextN count, read right after the main-model probe (the drafter probes overwrite the global later)
    fit_main_nextn = g_fit_nextn_layers.load();
    const uint32_t n_layer_main = hp_ngl - std::min(hp_ngl, fit_main_nextn); // the layers without the model's own draft layers

    if (preset_total_margin) {
        for (size_t id = 0; id < devs.size(); ++id) {
            const auto & memory = dmds_full[id];
            if (memory.free < 0 || memory.total < 0) {
                throw common_params_fit_exception("invalid device memory for preset line");
            }
            const size_t margin = margins_s[id];
            preset_free.push_back(memory.free);
            preset_lines.push_back(size_t(memory.total) - std::min(size_t(memory.total), margin));
            preset_targets.push_back(common_fit_preset_target(memory.total, memory.free, margin));
            const bool margin_used_up = preset_targets.back() == 0 && margin > 0;
            // fork (INKSMALL2): a preset whose expert cache is sized from what the fit leaves free (*ink) keeps at
            // least this much above weights + KV + compute, so a busy desktop lowers ctx before it starves the cache
            if (const char * mf = std::getenv("LLAMA_FIT_PRESET_MIN_FREE_MIB")) {
                preset_targets.back() = std::max(preset_targets.back(), size_t(std::max(0, atoi(mf))) * MiB);
            }
            LOG_INF("preset line %zu MiB = total %zu - margin %zu on %s; free target %zu MiB\n",
                preset_lines.back()/MiB, size_t(memory.total)/MiB, margin/MiB,
                ggml_backend_dev_name(devs[id]), preset_targets.back()/MiB);
            if (margin_used_up) {
                LOG_WRN("%s: other programs already use %zu MiB of %s, at or over the preset margin of %zu MiB: "
                    "the fit keeps no spare memory and the server may run out of memory while writing; "
                    "close them or pass a smaller --ctx-size\n", __func__,
                    (size_t(memory.total) - std::min(size_t(memory.total), size_t(memory.free)))/MiB,
                    ggml_backend_dev_name(devs[id]), margin/MiB);
            }
        }
        // fork: keep the requested margins for the caller's compact verification gate.
        if (!preset_targets.empty()) {
            margins_s = preset_targets.data();
        }
    }
    // fork (ELASTICMEM): report the fit's actual free target on a single GPU (preset_targets[0] or margins[0])
    if (elastic_keep_bytes != nullptr && margins_s != nullptr && devs.size() == 1 && !sm_tensor &&
            ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        *elastic_keep_bytes = margins_s[0];
    }

    // saturate instead of overflowing, this also preserves the UINT32_MAX sentinel of n_ctx_min:
    const uint32_t n_ctx_max       = n_ctx_preset_max ? n_ctx_preset_max : (uint32_t) std::min<uint64_t>(uint64_t(hp_nct) * n_streams, UINT32_MAX);
    const uint32_t n_ctx_min_total = (uint32_t) std::min<uint64_t>(uint64_t(n_ctx_min) * n_streams, UINT32_MAX);

    // llama_context would use only hp_nct in total for n_ctx == 0, resolve the context before measuring anything else:
    if (n_ctx_auto) {
        cparams->n_ctx = n_ctx_max;
        if (n_streams > 1) {
            LOG_TRC("%s: context size unset and KV cache not unified -> using %" PRIu32 " for %" PRIu32 " sequences:\n",
                __func__, n_ctx_max, n_streams);
            dmds_full = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, &moe_tensors);
        }
    }

    const bool arena_set_by_user = std::getenv("LLAMA_MOE_ARENA") != nullptr; // read before the probes below switch it
    mparams->moe_lock_host_experts = false;
    // fork (MOEPLACE): keep stock GPU placement when it fits. On one device, try stock CPU expert overrides before the arena.
    const bool explicit_auto = moe_mode == COMMON_FIT_MOE_AUTO && hp_nex > 0 && !sm_tensor;
    if (moe_mode == COMMON_FIT_MOE_AUTO && sm_tensor) {
        moe_cache = nullptr; // tensor split keeps its existing fit and cache policy
    }
    const bool try_stock = hp_nex > 0 && !devs.empty() && std::getenv("LLAMA_MOE_ARENA") == nullptr && common_get_env("LLAMA_MOEPLACE") != "0" &&
            (!mparams->tensor_buft_overrides || !mparams->tensor_buft_overrides[0].pattern) &&
            (mparams->n_gpu_layers < 0 || mparams->n_gpu_layers >= int32_t(hp_ngl)) &&
            (!moe_cache || !moe_cache->mode_explicit || moe_cache->mode == COMMON_MOE_CACHE_MODE_OFF);
    // fork (ELASTICMEM): with the shared elastic SJ-KVaRN pool (--kv-unified, several slots) the fit keeps the RC's order
    // (stock probe, then the pool's boot-share step-down); partial expert placement is not combined with the pool yet
    const uint32_t n_par_elastic = cparams->n_parallel > 0 ? cparams->n_parallel : cparams->n_seq_max;
    const bool elastic_pool = cparams->kv_unified && n_par_elastic > 1 && cparams->sj_kvarn_bits_k > 0 &&
            cparams->sj_kvarn_bits_v > 0 && llama_elastic_kv_mu_enabled();
    const bool try_partial = !sm_tensor && devs.size() == 1 && tensor_buft_overrides && !elastic_pool && (explicit_auto ||
            (try_stock && moe_mode == COMMON_FIT_MOE_DEFAULT && (!moe_cache || !moe_cache->mode_explicit) &&
             cparams->moe_cache_mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED && cparams->moe_cache_size == 0 &&
             (mparams->n_gpu_layers < 0 || uint64_t(mparams->n_gpu_layers) >= uint64_t(hp_ngl) + hp_nsk + 1)));
    auto disable_moe_cache = [&] {
        if (moe_cache) {
            moe_cache->mode = COMMON_MOE_CACHE_MODE_OFF;
            moe_cache->mode_explicit = true;
        }
        cparams->moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
    };
    bool extra_added = false;
    // [Q4P_KVFIT] (opt-in LLAMA_Q4P_KVFIT=1): probe full GPU-resident QSA SJ-KVaRN KV with all experts first.
    bool stock_kept = false;
    const bool all_layers_gpu = !devs.empty() &&
            (!mparams->tensor_buft_overrides || !mparams->tensor_buft_overrides[0].pattern) &&
            (mparams->n_gpu_layers < 0 || mparams->n_gpu_layers >= int32_t(hp_ngl));
    const bool can_moe_stock = try_stock;
    if (kvfit_eligible && cparams->kv_gpu_tokens > 0 && all_layers_gpu) {
        const char * arena_env = std::getenv("LLAMA_MOE_ARENA");
        const bool arena_already_off = arena_env != nullptr && std::strcmp(arena_env, "off") == 0;
        const bool all_experts_possible = (hp_nex == 0) || can_moe_stock || arena_already_off;
        static std::atomic<int64_t> last_kvfit_sig{-1};
        if (all_experts_possible) {
            const uint32_t kv_gpu_tokens_orig = cparams->kv_gpu_tokens;
            const bool set_arena_off = can_moe_stock;
            if (set_arena_off) {
                common_set_env("LLAMA_MOE_ARENA", "off");
            }
            cparams->kv_gpu_tokens = 0;
            dmds_extra.clear();
            dmds_extra_phys.clear();
            extra_complete = true;
            dmds_t dmds_kv0 = common_get_device_memory_data_impl(
                paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
            add_extra_memory(dmds_kv0);
            bool fits = extra_complete;
            int64_t free_min = INT64_MAX;
            int64_t margin_ref = 0;
            for (size_t id = 0; id < devs.size(); id++) {
                const int64_t left = dmds_kv0[id].free - int64_t(dmds_kv0[id].mb.total());
                if (left < free_min) {
                    free_min   = left;
                    margin_ref = int64_t(margins_s[id]);
                }
                fits = fits && left >= int64_t(margins_s[id]);
            }
            const int64_t sig = (int64_t(cparams->n_ctx) << 2) | (fits ? 1 : 2);
            if (fits) {
                dmds_full = std::move(dmds_kv0);
                extra_added = true;
                if (can_moe_stock) {
                    stock_kept = true;
                    if (moe_cache) {
                        moe_cache->mode          = COMMON_MOE_CACHE_MODE_OFF;
                        moe_cache->mode_explicit = true;
                    }
                    cparams->moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
                }
                if (last_kvfit_sig.exchange(sig, std::memory_order_relaxed) != sig) {
                    LOG_INF("%s: [Q4P_KVFIT] full SJ-KVaRN KV at ctx %" PRIu32 " fits on GPU with all experts "
                        "(%" PRId64 " MiB left >= %" PRId64 " MiB margin): defaulting --kv-gpu-tokens 0 (was %" PRIu32 ")\n",
                        __func__, cparams->n_ctx, free_min/MiB, margin_ref/MiB, kv_gpu_tokens_orig);
                }
            } else {
                cparams->kv_gpu_tokens = kv_gpu_tokens_orig;
                if (set_arena_off) {
                    common_set_env("LLAMA_MOE_ARENA", "");
                }
                dmds_extra.clear();
            dmds_extra_phys.clear();
                extra_complete = true;
                if (last_kvfit_sig.exchange(sig, std::memory_order_relaxed) != sig) {
                    LOG_INF("%s: [Q4P_KVFIT] full SJ-KVaRN KV at ctx %" PRIu32 " does not fit on GPU with all experts "
                        "(%" PRId64 " MiB left < %" PRId64 " MiB margin): keeping --kv-gpu-tokens %" PRIu32 "\n",
                        __func__, cparams->n_ctx, free_min/MiB, margin_ref/MiB, kv_gpu_tokens_orig);
                }
            }
        } else {
            const int64_t sig = (int64_t(cparams->n_ctx) << 2) | 3;
            if (last_kvfit_sig.exchange(sig, std::memory_order_relaxed) != sig) {
                LOG_INF("%s: [Q4P_KVFIT] experts are forced off GPU at ctx %" PRIu32 ": keeping --kv-gpu-tokens %" PRIu32 "\n",
                    __func__, cparams->n_ctx, cparams->kv_gpu_tokens);
            }
        }
    }
    if (!stock_kept && (try_stock || explicit_auto)) {
        common_set_env("LLAMA_MOE_ARENA", "off");
        if (explicit_auto) {
            disable_moe_cache();
            cparams->moe_cache_size = SIZE_MAX;
        }
        std::vector<size_t> stock_unmapped;
        dmds_t dmds_stock = common_get_device_memory_data_impl(
            paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, nullptr, nullptr, true, nullptr, &stock_unmapped);
        add_extra_memory(dmds_stock, nullptr, &stock_unmapped);
        bool fits = extra_complete && (!explicit_auto || !devs.empty());
        int64_t free_min = INT64_MAX;
        for (size_t id = 0; id < devs.size(); id++) {
            const auto & memory = dmds_stock[id];
            if (memory.free < 0 || memory.mb.total() > INT64_MAX || margins_s[id] > INT64_MAX) {
                throw common_params_fit_exception("device memory accounting exceeds the supported size");
            }
            const int64_t left = memory.free - int64_t(memory.mb.total());
            free_min = std::min(free_min, left);
            fits = fits && left >= int64_t(margins_s[id]);
        }
        // fork (MOEPLACE-CTX): routed experts in a type without a fast CPU kernel (the fork's AIT/AI+ formats) make even one
        // spilled layer slow (24gb_hq 3 users: one AIT4_U layer on the CPU, ~250-290 ms per draft round vs ~15-30 ms at 2 users), and several slots
        // pay that for every user. When the fit owns the context, shrink it (not below 64K tokens per slot or --fit-ctx; -c 0 never shrinks) to keep every
        // expert on the GPU before partial placement. An explicit -c is kept; the log says which -c would keep them.
        bool slow_cpu_experts = false;
        for (const auto & t : moe_tensors) {
            const ggml_type ty = t.type;
            // stock ggml types with CPU kernels; the fork's AI*/AIT* expert formats sit above them without fast CPU paths
            const bool fast = ty == GGML_TYPE_F32 || ty == GGML_TYPE_F16 || ty == GGML_TYPE_BF16 || (ty >= GGML_TYPE_Q4_0 && ty <= GGML_TYPE_MXFP4) ||
                ty == GGML_TYPE_NVFP4 || ty == GGML_TYPE_Q1_0 || ty == GGML_TYPE_Q2_0 || ty == GGML_TYPE_F8_E4M3;
            slow_cpu_experts = slow_cpu_experts || !fast;
        }
        // --moe auto (explicit_auto) has its own all-or-arena policy and is left alone; so are multi-device fits.
        if (!fits && !explicit_auto && slow_cpu_experts && devs.size() == 1) {
            const uint32_t n_seq_ctx = std::max<uint32_t>(1, cparams->n_seq_max);
            const uint32_t step      = 1024u * n_seq_ctx;
            const auto     dmds_extra_ctx0     = dmds_extra;
            const bool     extra_complete_ctx0 = extra_complete;
            const uint32_t n_ctx_extra_ctx0    = n_ctx_extra;
            // put dmds_extra / extra_complete back to the measurement at the current ctx (dmds_stock itself is untouched)
            auto restore_extra = [&] {
                dmds_extra     = dmds_extra_ctx0;
                extra_complete = extra_complete_ctx0;
                n_ctx_extra    = n_ctx_extra_ctx0;
            };
            auto pp_headroom = [&](uint32_t n_ctx) -> int64_t {
                const int64_t ub   = std::min<int64_t>(std::max<uint32_t>(cparams->n_ubatch, 512), 2048);
                const int64_t slot = cparams->kv_unified ? n_ctx : n_ctx / n_seq_ctx; // a unified cache lets one sequence see all of it
                return ub * slot * 2 * 11 / 8; // scaled like an f16 ubatch x slot mask, x 1.375 to meet the 1,023 MiB point
            };
            auto stock_fits_at = [&](uint32_t n_ctx, dmds_t & out, int64_t & left_min) {
                const uint32_t saved = cparams->n_ctx;
                cparams->n_ctx = n_ctx;
                extra_complete = true;
                out = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level,
                    nullptr, nullptr, true, nullptr, &stock_unmapped);
                add_extra_memory(out, nullptr, &stock_unmapped);
                bool ok = extra_complete;
                left_min = INT64_MAX;
                for (size_t id = 0; id < devs.size(); id++) {
                    const int64_t left = out[id].free - int64_t(out[id].mb.total());
                    left_min = std::min(left_min, left);
                    // + pp headroom: an empirical bound, not a measured buffer model. 24gb_hq -np 2 at 197,632 per slot left 1,039 MiB
                    // by this count and then failed a 1,023 MiB prompt buffer in the MTP ubatch handoff; the term below is 1,061 MiB
                    // there. It is fitted to that one point and unverified at -np >= 3 or above 197K per slot (-np 1 at 1M per slot
                    // ran on the plain fit with ~1.5 GiB over the margin, so it likely reserves too much at large slots).
                    ok = ok && left >= int64_t(margins_s[id]) + pp_headroom(n_ctx);
                }
                cparams->n_ctx = saved;
                return ok;
            };
            // largest multiple of step in [lo_units, hi_units] where stock placement fits, 0 if none
            auto search = [&](uint32_t lo_units, uint32_t hi_units) -> uint32_t {
                dmds_t dm; int64_t lm = 0;
                if (lo_units == 0 || lo_units > hi_units) {
                    return 0;
                }
                if (g_fit_probe) { // the same result from fewer measurements
                    std::map<uint32_t, std::pair<bool, int64_t>> seen; // context: fits, bytes past margin and headroom
                    const uint32_t hi_ctx = (hi_units + 1) * step;     // a multiple of step at or above the current context, which does not fit
                    const auto past = [&](uint32_t n_ctx, int64_t left) { return left - int64_t(margins_s[0]) - pp_headroom(n_ctx); };
                    if (hi_ctx == cparams->n_ctx) {
                        seen[hi_ctx] = { false, past(hi_ctx, free_min) };
                    }
                    const auto fits_at = [&](uint32_t n_ctx) {
                        const auto it = seen.find(n_ctx);
                        if (it != seen.end()) {
                            return it->second.first;
                        }
                        const bool ok = stock_fits_at(n_ctx, dm, lm);
                        seen[n_ctx] = { ok, past(n_ctx, lm) };
                        return ok;
                    };
                    uint32_t & found = g_fit_probe->ctx_found_experts[{hi_units, step}];
                    if (found > lo_units * step && found < hi_ctx && fits_at(found)) {
                        seen[lo_units * step] = { true, seen[found].second }; // what the last search found fits: then so does the smallest one
                    } else if (!fits_at(lo_units * step)) {
                        return 0;
                    }
                    found = common_fit_ctx_binary_search(lo_units * step, hi_ctx, step, fits_at, /*hi_known_fail=*/true, [&](uint32_t n_ctx) {
                        const auto it = seen.find(n_ctx);
                        return it == seen.end() ? INT64_MIN : it->second.second;
                    }, found);
                    return found / step;
                }
                if (!stock_fits_at(lo_units * step, dm, lm)) {
                    return 0;
                }
                while (lo_units < hi_units) {
                    const uint32_t mid = lo_units + (hi_units - lo_units + 1) / 2;
                    if (stock_fits_at(mid * step, dm, lm)) { lo_units = mid; } else { hi_units = mid - 1; }
                }
                return lo_units;
            };
            const uint32_t hi_units = (cparams->n_ctx - 1) / step;
            // never below the user's minimum (--fit-ctx); n_ctx_min == UINT32_MAX (-c 0) means "full context, never reduce"
            const bool may_shrink = n_ctx_auto && n_ctx_min != UINT32_MAX;
            if (may_shrink) {
                const uint64_t floor_tok = std::max<uint64_t>(65536ull * n_seq_ctx, n_ctx_min_total);
                const uint32_t lo_units  = (uint32_t) std::min<uint64_t>((floor_tok + step - 1) / step, UINT32_MAX);
                const uint32_t best      = search(lo_units, hi_units);
                if (best > 0 && stock_fits_at(best * step, dmds_stock, free_min)) {
                    LOG_INF("%s: MoE placement: ctx %" PRIu32 " -> %" PRIu32 " (%" PRIu32 " per slot) keeps every expert on the GPU"
                        " (the expert type has no fast CPU kernel)\n", __func__, cparams->n_ctx, best * step, best * step / n_seq_ctx);
                    cparams->n_ctx = best * step;
                    fits = true;
                } else {
                    restore_extra();
                }
            } else {
                // the fit runs several times per boot (KVGPU, DRAFTCAP refits): search and warn once per (ctx, slots)
                static std::atomic<int64_t> last_hint_sig{-1};
                static std::atomic<int64_t> keep_sig{-1};   // [MC09-USERC] cache of the 'keep' search for the policy below
                static std::atomic<uint32_t> keep_units{0};
                const int64_t hint_sig = (int64_t(cparams->n_ctx) << 16) | n_seq_ctx;
                // [MC09-USERC] LLAMA_FIT_USER_C_EXPERTS = keep (default, old behaviour: honour -c, spill expert layers, warn) | shrink (lower
                // the user's -c to the largest value that keeps every expert on the GPU, warn) | refuse (stop with the -c that would fit).
                // Only acts when -c is set by the user, the expert type has no fast CPU kernel and the stock placement does not fit.
                const std::string user_c_policy = common_get_env("LLAMA_FIT_USER_C_EXPERTS");
                if (!n_ctx_auto && (user_c_policy == "shrink" || user_c_policy == "refuse")) {  // only a user-set -c (not -c 0 / auto)
                    uint32_t k = keep_units.load();
                    if (keep_sig.load() != hint_sig) {
                        k = search(std::max<uint32_t>(1, (uint32_t) std::min<uint64_t>(((uint64_t) std::max<uint64_t>(8192ull * n_seq_ctx, n_ctx_min_total) + step - 1) / step, UINT32_MAX)), hi_units);  // floor: 8192/slot and --fit-ctx
                        keep_units.store(k); keep_sig.store(hint_sig);
                    }
                    if (user_c_policy == "refuse") {
                        restore_extra();
                        throw common_params_fit_no_room(string_format("-c %" PRIu32 " (%" PRIu32 " slots) leaves no room for every expert on the GPU and "
                            "LLAMA_FIT_USER_C_EXPERTS=refuse; %s (LLAMA_FIT_USER_C_EXPERTS=keep spills expert layers to system RAM, much slower)",
                            cparams->n_ctx, n_seq_ctx, k ? string_format("use -c %u or less (about %u tokens per slot) or fewer slots (-np)", k * step, k * step / std::max<uint32_t>(1, n_seq_ctx)).c_str()
                                                         : "use a smaller -c or fewer slots (-np)"));
                    }
                    if (k > 0 && stock_fits_at(k * step, dmds_stock, free_min)) {
                        LOG_WRN("%s: MoE placement: -c %" PRIu32 " lowered to %" PRIu32 " (%" PRIu32 " per slot) so every expert stays on the GPU "
                            "(LLAMA_FIT_USER_C_EXPERTS=shrink; a prompt longer than the per-slot context will be refused)\n", __func__, cparams->n_ctx, k * step, k * step / n_seq_ctx);
                        cparams->n_ctx = k * step;
                        fits = true;
                    } else {
                        restore_extra();
                    }
                }
                if (!fits && last_hint_sig.exchange(hint_sig, std::memory_order_relaxed) != hint_sig) {
                    const uint32_t keep = search(std::max<uint32_t>(1, (8192u * n_seq_ctx + step - 1) / step), hi_units);
                    restore_extra();
                    LOG_WRN("%s: MoE placement: ctx %" PRIu32 " (%s) does not leave room for every expert on the GPU, and this model's expert "
                        "type has no fast CPU kernel, so each expert layer left in system RAM is slow%s\n", __func__, cparams->n_ctx,
                        n_ctx_auto ? "full context requested" : "set by -c",
                        keep ? string_format(" (-c %u or less keeps every expert on the GPU)", keep * step).c_str() : "");
                    {   // [MC09-MTPGPU] loud startup warning (also re-printed by the server after the startup guards)
                        std::string w = string_format("SLOW PATH: -c %" PRIu32 " (%" PRIu32 " slots) leaves no room for every expert on the GPU; the layers left in system RAM run "
                            "much slower (decode and prefill). ", cparams->n_ctx, n_seq_ctx);
                        w += keep ? string_format("Use -c %u or less (about %u tokens per slot) to keep every expert on the GPU, or fewer slots (-np).", keep * step, keep * step / std::max<uint32_t>(1, n_seq_ctx))
                                  : std::string("Use a smaller -c or fewer slots (-np).");
                        std::lock_guard<std::mutex> lk(g_fit_slow_mu);
                        g_fit_slow_last = w;
                    }
                }
                if (!fits) { std::lock_guard<std::mutex> lk(g_fit_slow_mu); g_fit_slow_warning = g_fit_slow_last; }
            }
        }
        if (fits) {
            disable_moe_cache();
            LOG_INF("%s: MoE placement: all experts, weights and KV at ctx %" PRIu32 " fit on the GPU (%" PRId64
                " MiB left): stock GPU placement, expert arena and MoE cache off%s\n",
                __func__, cparams->n_ctx, free_min/MiB, explicit_auto ? "" : " (LLAMA_MOEPLACE=0 restores them)");
            if (devs.size() == 1 && !stock_unmapped.empty()) {
                log_kv_growth(free_min, stock_unmapped[0], margins_s[0]);
            }
        } else if (try_partial && common_fit_moe_partial_probe_mode(explicit_auto, slow_cpu_experts,
                    moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF, n_ctx_auto) != COMMON_FIT_MOE_PROBE_NONE) {
            const bool all_host = common_fit_moe_partial_probe_mode(explicit_auto, slow_cpu_experts,
                    moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF, n_ctx_auto) == COMMON_FIT_MOE_PROBE_ALL_HOST;
            const auto cparams_stock = *cparams;
            const auto dmds_extra_stock = dmds_extra;
            const auto dmds_extra_unmapped_stock = dmds_extra_unmapped;
            const bool extra_complete_stock = extra_complete;
            cparams->moe_cache_mode = LLAMA_MOE_CACHE_MODE_OFF;
            cparams->moe_cache_size = SIZE_MAX;
            std::vector<uint32_t> expert_layers;
            for (const auto & tensor : moe_tensors) {
                if (tensor.layer >= 0 && tensor.layer < hp_ngl) {
                    expert_layers.push_back(tensor.layer);
                }
            }
            std::sort(expert_layers.begin(), expert_layers.end());
            expert_layers.erase(std::unique(expert_layers.begin(), expert_layers.end()), expert_layers.end());
            // #308: a draft layer in host RAM slows every draft step down, so it goes last, and only if the others are not enough
            const bool     keep_draft     = keep_draft_layers(draft_expert_bytes());
            const uint32_t n_expert_main  = common_fit_moe_main_layers(expert_layers, n_layer_main, keep_draft);

            const uint32_t max_prefix = std::min<size_t>(hp_ngl, llama_max_tensor_buft_overrides() - 1);
            std::vector<std::string> patterns;
            patterns.reserve(max_prefix);
            for (uint32_t layer = 0; layer < max_prefix; ++layer) {
                patterns.push_back(llm_ffn_block_regex(layer, LLM_FFN_EXPS_REGEX));
            }
            std::vector<llama_model_tensor_buft_override> overrides(max_prefix + 1, {nullptr, nullptr});
            llama_model_params candidate = *mparams;
            candidate.tensor_buft_overrides = overrides.data();
            const auto cpu_buft = ggml_backend_cpu_buffer_type();
            common_fit_moe_placement best;
            size_t best_kv_tier_unmapped = 0;
            dmds_t dmds_extra_best;
            std::vector<size_t> dmds_extra_unmapped_best;
            const size_t last_prefix = std::lower_bound(expert_layers.begin(), expert_layers.end(), max_prefix) - expert_layers.begin();

            // SPEED/VRAM CASE
            // Qwen4-35B-A3B UD-IQ4_XS on a 3090 Ti at -np 3 -c 344064 with SJ-KVaRN 4/4 had 121 MiB of stock headroom and spilled all 40 MoE layers to the arena.
            // Expect peak VRAM <= 23,552 MiB and N=2-3 spilled layers with the 1024 MiB margin. At ~416 MiB/layer, three cover the 903 MiB gap before staging. Two need at least 71 MiB of savings elsewhere plus any extra staging.
            // At T<=16 the spilled experts run on CPU. With 3 users x 4 rows x 8 routes x ~1.6 MiB per expert, a step reads up to ~156 MiB per spilled layer (~3 ms at 50-60 GB/s).
            // All-GPU references measured 57-70 decode tok/s/user (4u x64K and 2u x100K). At 60 tok/s/user and ~2 emitted tokens/user/step, the baseline step takes 2/60 s = 33 ms.
            // Adding ~3-10 ms/step for CPU experts and sync gives ~36-43 ms/step, or ~46-55 decode tok/s/user.
            // All-arena prefill measured 558/1529 tok/s at -ub 512/2048 and copied 10-14 GiB/ubatch. Spilling 2-3 of 40 layers projects ~0.5-1.1 GiB/ubatch.
            // If PCIe transfers mostly serialize at ~25 GB/s, saving ~11 GiB of a 12 GiB baseline cuts ~0.47 s/ubatch. That leaves ~0.45/0.87 s per 512/2048 tokens, or ~1150/2350 tok/s.
            // Each prefix probe re-measures the MTP draft model (~0.3 s/probe measured). Expect 5-6 probes for 40 layers (~1.5-1.8 s per fit) and ~5-12 s extra boot with DRAFTCAP's old-window and current-window refits and any KVGPU refits.
            // In the same cell, peak VRAM above 23,552 MiB, median decode below 45 tok/s/user or median prefill below 1080/2160 tok/s at -ub 512/2048 falsifies the corresponding estimate.

            // Room for larger prompt batches and for the whole context comes first: the expert layers they push out go to host RAM,
            // the context stays. A rule that would leave no expert layer on the card, or move the model's own draft layer,
            // is not worth it: the next one.
            const bool cache_off = moe_cache && moe_cache->mode == COMMON_MOE_CACHE_MODE_OFF;
            const auto tries = all_host ? std::vector<common_fit_moe_try>{{}} : common_fit_moe_tries(
                    common_fit_moe_room_rows(std::getenv("LLAMA_MOEPLACE_UB"), std::getenv("LLAMA_UB_FIT_ROWS"), std::min(cparams->n_ubatch, cparams->n_batch),
                            ggml_defaults_legacy()),
                    std::getenv("LLAMA_MOEPLACE_CTX"), ggml_defaults_legacy());
            // slow CPU experts behind the cache: no layer is worth leaving on the CPU path, only try all of them
            const size_t first_prefix = all_host ? std::min<size_t>(last_prefix, n_expert_main) : 1;
            // VRAM use is monotone across prefixes, and only an added expert layer changes placement.
            const auto probe = [&](const common_fit_moe_try & rule, size_t mid) {
                const uint32_t n = expert_layers[mid - 1] + 1;
                for (uint32_t layer = 0; layer < n; ++layer) {
                    overrides[layer] = {patterns[layer].c_str(), cpu_buft};
                }
                overrides[n] = {nullptr, nullptr};
                llama_context_params cparams_cand = *cparams;
                apply_inkling_op_offload(candidate, cparams_cand);
                std::vector<ggml_backend_dev_t> candidate_devs;
                size_t cand_host_expert_bytes = 0;
                std::vector<size_t> cand_kv_tier_unmapped;
                dmds_t memory;
                try {
                    memory = common_get_device_memory_data_impl(paths_model, &candidate, &cparams_cand, candidate_devs,
                            hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, nullptr, nullptr, true, &cand_host_expert_bytes, &cand_kv_tier_unmapped);
                } catch (const std::runtime_error & e) {
                    LOG_TRC("%s: cannot measure CPU expert prefix %" PRIu32 ": %s\n", __func__, n, e.what());
                    return COMMON_FIT_MOE_STOP;
                }
                if (candidate_devs != devs) {
                    return COMMON_FIT_MOE_STOP;
                }
                dmds_extra.clear();
                dmds_extra_phys.clear();
                dmds_extra_unmapped.clear();
                extra_complete = true;
                add_extra_memory(memory, &candidate, &cand_kv_tier_unmapped);
                if (!extra_complete) {
                    return COMMON_FIT_MOE_STOP;
                }
                const auto & device = memory[0];
                const size_t kv_growth = !cand_kv_tier_unmapped.empty() ? cand_kv_tier_unmapped[0] : 0;
                if (common_fit_vram_margin_status(device.free, device.mb.total(), common_fit_moe_need(margins_s[0], kv_growth,
                            llama_kv_tier_spill_line(device.total, common_fit_screen_line_on() && !devs.empty() ? devs[0] : nullptr), rule.full_ctx)) != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
                    return COMMON_FIT_MOE_NO_ROOM;
                }

                const size_t free_bytes = device.free - device.mb.total();
                const bool draft_host = mid > n_expert_main;
                best = {n, uint32_t(mid), draft_host ? uint32_t(expert_layers.size()) : n_expert_main, free_bytes, n_ctx_auto, cand_host_expert_bytes,
                        /*.kv_over =*/ 0, hp_nex > 0, draft_host};
                best.room_rows = rule.room_rows;
                best.full_ctx  = rule.full_ctx;
                best_kv_tier_unmapped = kv_growth;
                dmds_extra_best = std::move(dmds_extra);
                dmds_extra_unmapped_best = std::move(dmds_extra_unmapped);
                return COMMON_FIT_MOE_FITS;
            };
            const auto pick = common_fit_moe_pick_prefix(tries, first_prefix, last_prefix, [&](const common_fit_moe_try & rule) {
                cparams->n_ubatch_reserve = rule.room_rows;
                best = {};
            }, probe, [&](const common_fit_moe_try & rule, size_t) {
                if (!best.draft_in_host && (cache_off ||
                        common_fit_moe_partial_cache(best.n_host, best.n_layers, explicit_auto) == COMMON_FIT_MOE_PARTIAL_CACHE_OFF)) {
                    return true;
                }
                LOG_INF("%s: MoE placement: no expert layer could stay on the GPU with room for prompt batches of %" PRIu32 " rows%s\n", __func__,
                        rule.room_rows ? rule.room_rows : 512, rule.full_ctx ? " and the whole context" : "");
                return false;
            });

            // no context given, most expert layers in host memory anyway: an expert cache over all of them, in the
            // room the few resident layers would take. common_fit_users_decide asks for it (users_rule) and keeps it only with a cache
            const bool partial = pick.prefix > 0 && !cache_off && !best.draft_in_host;
            const bool resident_majority = partial && common_fit_users_cache_over_resident(
                    ctx_left_to_fit, explicit_auto, best.n_host, best.n_layers);
            // one user's rule takes any layer left in host memory, common_fit_users_decide has asked for the shorter context then
            const bool move_all = users_rule && (resident_majority || (partial && cparams->n_seq_max <= 1 && ctx_left_to_fit &&
                    !explicit_auto && best.n_host < best.n_layers));
            if (move_all) {
                const common_fit_moe_placement kept = best;
                const uint32_t kept_rows = cparams->n_ubatch_reserve;
                cparams->n_ubatch_reserve = 0;
                if (probe(common_fit_moe_try{}, n_expert_main) != COMMON_FIT_MOE_FITS) {
                    best = kept;
                    cparams->n_ubatch_reserve = kept_rows;
                } else {
                    LOG_INF("%s: %" PRIu32 " users: experts of %" PRIu32 " of %" PRIu32 " layers would be in host memory without a cache: "
                            "trying all of them behind the expert cache (-c sets the context)\n", __func__, cparams->n_seq_max,
                            kept.n_host, kept.n_layers);
                }
            }
            const bool users_all_host = (resident_majority || move_all) && best.n_host == best.n_layers;

            if (best.draft_in_host && !g_fit_draft_may_leave) {
                g_fit_draft_needs_host = true; // the caller tries everything else first
                best = {};
            }

            // An incomplete probe leaves the minimum unverified.
            if (pick.prefix > 0 && best.n_cpu_moe > 0) {
                overrides.clear();
                llm_add_n_cpu_ffn_overrides(best.n_cpu_moe, LLM_FFN_EXPS_REGEX, overrides);
                std::copy(overrides.begin(), overrides.end(), tensor_buft_overrides);
                tensor_buft_overrides[best.n_cpu_moe] = {nullptr, nullptr};
                mparams->tensor_buft_overrides = tensor_buft_overrides;
                apply_inkling_op_offload(*mparams, *cparams);
                if (common_fit_moe_partial_cache(best.n_host, best.n_layers, explicit_auto) == COMMON_FIT_MOE_PARTIAL_CACHE_OFF ||
                        (moe_cache && moe_cache->mode == COMMON_MOE_CACHE_MODE_OFF)) {
                    disable_moe_cache();
                    // LLAMA_MOEPLACE_LOCK=1 (default off): page-lock the experts that stay in host RAM, unless the user set the arena
                    const char * lock = std::getenv("LLAMA_MOEPLACE_LOCK");
                    mparams->moe_lock_host_experts = !arena_set_by_user && lock && *lock && std::strcmp(lock, "0") != 0;
                } else {
                    *cparams = cparams_stock;                 // the probes above had the cache off
                    apply_inkling_op_offload(*mparams, *cparams);
                    common_set_env("LLAMA_MOE_ARENA", "");    // as before the fit (the --cpu-moe path)
                    LOG_INF("%s: MoE placement: no expert layer would stay on the GPU: context kept, expert cache on for "
                            "what the context's reserve leaves of %zu MiB\n", __func__, best.free_bytes >> 20);
                }
                moe_placement = best;
                moe_placement.users_resident_majority = resident_majority;
                moe_placement.users_all_host          = users_all_host;
                note_draft_layer();
                dmds_extra = std::move(dmds_extra_best);
                dmds_extra_unmapped = std::move(dmds_extra_unmapped_best);
                if (margins_verified) {
                    *margins_verified = true;
                }
                if (verified_free_min) {
                    *verified_free_min = best.free_bytes;
                }
                if (verified_full_kv_past_margin) {
                    *verified_full_kv_past_margin = llama_kv_tier_fit_headroom(best.free_bytes, margins_s[0], best_kv_tier_unmapped);
                }
                return;
            }
            *cparams = cparams_stock;
            dmds_extra = dmds_extra_stock;
            dmds_extra_unmapped = dmds_extra_unmapped_stock;
            extra_complete = extra_complete_stock;
        }
        if (fits || explicit_auto) {
            extra_added = true;
            dmds_full = std::move(dmds_stock);
        } else {
            common_set_env("LLAMA_MOE_ARENA", "");
            dmds_extra.clear();
            dmds_extra_phys.clear();
            extra_complete = true;
            LOG_INF("%s: MoE placement: experts do not fit on the GPU at ctx %" PRIu32 " (%" PRId64
                " MiB left): expert arena placement kept\n", __func__, cparams->n_ctx, free_min/MiB);
        }
    }
    if (!extra_added) {
        add_extra_memory(dmds_full);
    }

    const size_t nd = devs.size(); // number of devices

    auto log_stock_fit = [&] {
        if (moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF &&
            !moe_tensors.empty() &&
            (!mparams->tensor_buft_overrides || !mparams->tensor_buft_overrides[0].pattern)) {
            const char * arena = std::getenv("LLAMA_MOE_ARENA");
            LOG_INF("%s: MoE cache fit: the model meets the fit targets %s\n", __func__, arena && strcmp(arena, "off") == 0 ?
                "with stock placement" : "with routed experts in the host expert arena (not on the GPU)");
        }
    };

    std::vector<int64_t> margins; // this function uses int64_t rather than size_t for memory sizes to more conveniently handle deficits
    margins.reserve(nd);
    for (size_t id = 0; id < std::max(size_t(1), nd); id++) {
        if (margins_s[id] > INT64_MAX) {
            throw common_params_fit_exception("requested free memory margin exceeds the supported size");
        }
    }
    if (nd == 0) {
        margins.push_back(margins_s[0]);
    } else {
        for (size_t id = 0; id < nd; id++) {
            margins.push_back(margins_s[id]);
        }
    }

    std::vector<std::string> dev_names;
    {
        dev_names.reserve(nd);
        size_t max_length = 0;
        for (const auto & dev : devs) {
            std::string name = ggml_backend_dev_name(dev);
            name += " (";
            name += ggml_backend_dev_description(dev);
            name += ")";
            dev_names.push_back(name);
            max_length = std::max(max_length, name.length());
        }
        for (std::string & dn : dev_names) {
            dn.insert(dn.end(), max_length - dn.length(), ' ');
        }
    }

    int64_t sum_free            = 0;
    int64_t sum_projected_free  = 0;
    int64_t sum_projected_used  = 0;
    int64_t sum_projected_model = 0;
    std::vector<int64_t> projected_free_per_device;
    projected_free_per_device.reserve(nd);

    if (nd == 0) {
        sum_projected_used = dmds_full.back().mb.total();
        sum_free           = dmds_full.back().total;
        sum_projected_free = sum_free - sum_projected_used;
        LOG_TRC("%s: projected to use %" PRId64 " MiB of host memory vs. %" PRId64 " MiB of total host memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (sum_projected_free >= margins[0]) {
            LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of system memory, no changes needed\n",
                __func__, sum_projected_free/MiB, margins[0]/MiB);
            verify_final_fit();
            return;
        }
    } else {
        if (nd > 1) {
            LOG_TRC("%s: projected memory use with initial parameters [MiB]:\n", __func__);
        }
        for (size_t id = 0; id < nd; id++) {
            const llama_device_memory_data & dmd = dmds_full[id];

            const int64_t projected_used = dmd.mb.total();
            const int64_t projected_free = dmd.free - projected_used;
            projected_free_per_device.push_back(projected_free);

            sum_free            += dmd.free;
            sum_projected_used  += projected_used;
            sum_projected_free  += projected_free;
            sum_projected_model += dmd.mb.model;

            if (nd > 1) {
                LOG_TRC("%s:   - %s: %6" PRId64 " total, %6" PRId64 " used, %6" PRId64 " free vs. target of %6" PRId64 "\n",
                    __func__, dev_names[id].c_str(), dmd.total/MiB, projected_used/MiB, projected_free/MiB, margins[id]/MiB);
            }
        }
        assert(sum_free >= 0 && sum_projected_used >= 0);
        LOG_TRC("%s: projected to use %" PRId64 " MiB of device memory vs. %" PRId64 " MiB of free device memory\n",
            __func__, sum_projected_used/MiB, sum_free/MiB);
        if (nd == 1) {
            if (projected_free_per_device[0] >= margins[0]) {
                LOG_TRC("%s: will leave %" PRId64 " >= %" PRId64 " MiB of free device memory, no changes needed\n",
                    __func__, projected_free_per_device[0]/MiB, margins[0]/MiB);
                log_stock_fit();
                verify_final_fit();
                return;
            }
        } else {
            bool changes_needed = false;
            for (size_t id = 0; id < nd; id++) {
                if (projected_free_per_device[id] < margins[id]) {
                    changes_needed = true;
                    break;
                }
            }
            if (!changes_needed) {
                LOG_TRC("%s: targets for free memory can be met on all devices, no changes needed\n", __func__);
                log_stock_fit();
                verify_final_fit();
                return;
            }
        }
    }

    // fork (KVMU27): a dense model has nothing that lends the unmapped part of the shared KV pool back, so a boot share
    // below 100% only moves the promise: the context is kept but the pool can never serve it (27B, -np 4, -c 425984 on
    // 24 GB: the pool stopped at 72% and the 4th 96K user got a 503). Fit the context instead: the largest context whose
    // whole pool (100% share) keeps the margin. A model with experts keeps the share step-down below (its expert cache
    // lends the unmapped part and gives it back).
    {
        const uint32_t eff_np = cparams->n_parallel > 0 ? cparams->n_parallel : cparams->n_seq_max;
        if (nd == 1 && !sm_tensor && allow_kv_share_stepdown && cparams->offload_kqv &&
                cparams->ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams->ctx_other == nullptr &&
                cparams->kv_unified && eff_np > 1 && cparams->sj_kvarn_bits_k > 0 && cparams->sj_kvarn_bits_v > 0 &&
                ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                !llama_kv_pool_share_can_regrow(hp_nex) && llama_elastic_kv_mu_enabled() &&
                common_get_env("LLAMA_KVMU_CTX_FIT") != "0") {
            const std::string orig_pct = common_get_env("LLAMA_ELASTIC_KV_MU_PCT");
            const uint32_t hi    = cparams->n_ctx;
            const uint32_t align = 256 * n_streams;
            const uint32_t lo    = std::max<uint32_t>(n_ctx_min_total, (hi / 2 / align) * align);
            // the runtime keep line (elastic_kv_prepare) is the fit margin counted from the free memory the process sees; the
            // preset's target counts it from the card total, so the fit leaves total-free (155 MiB here) less than runtime
            // keeps. The pool must reach full under the runtime line, so that difference is added back.
            // LLAMA_KVMU_FIT_EXTRA_MIB (default 270) is what the runtime takes after the fit and the measurement does not show: measured
            // 27B -np 4 (r2a): free 2028 MiB after boot, pool grew 800 MiB, free bottomed at 1040 instead of 1228 (188 MiB: graphs,
            // checkpoints, scratch), and the pool then stopped 126 groups (271 MiB) short of its promise (one 128-group step).
            const std::string post_fit_env = common_get_env("LLAMA_KVMU_FIT_EXTRA_MIB");
            const int64_t post_fit_mib = std::max<int64_t>(0, post_fit_env.empty() ? 270 : std::atoll(post_fit_env.c_str()));
            auto surplus_full = [&](uint32_t c, bool & ok) -> int64_t {
                cparams->n_ctx = c;
                common_set_env("LLAMA_ELASTIC_KV_MU_PCT", "100");
                extra_complete = true;
                dmds_t d = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
                add_extra_memory(d);
                ok = d.size() > 1 && extra_complete;
                const int64_t pool_margin = llama_kv_pool_margin(margins[0], int64_t(d[0].total), int64_t(d[0].free), preset_total_margin, post_fit_mib * MiB);
                return ok ? d[0].free - int64_t(d[0].mb.total()) - pool_margin : 0;
            };
            bool ok_lo = false, ok_hi = false;
            const int64_t s_hi = surplus_full(hi, ok_hi);
            int64_t s_lo = 0;
            uint32_t pick = 0;
            if (ok_hi && s_hi < 0 && hi > lo) {
                s_lo = surplus_full(lo, ok_lo);
                if (ok_lo) {
                    pick = llama_kv_pool_ctx_from_surplus(lo, s_lo, hi, s_hi, align);
                }
                for (int it = 0; pick > 0 && it < 12; ++it) {
                    bool ok = false;
                    const int64_t s = surplus_full(pick, ok);
                    if (ok && s >= 0) { break; }
                    if (pick <= lo) { pick = 0; break; }
                    pick = llama_kv_pool_ctx_step_down(pick, lo, align);
                }
            }
            common_set_env("LLAMA_ELASTIC_KV_MU_PCT", orig_pct);
            if (pick > 0 && pick < hi) {
                cparams->n_ctx = pick;
                LOG_WRN("%s: [KVMU27] the shared KV pool of this dense model cannot grow past what the card holds after the "
                        "margin: ctx %" PRIu32 " -> %" PRIu32 " (-np %" PRIu32 ", the whole pool fits with %" PRId64 " MiB margin; "
                        "a boot share below 100%% would have promised %" PRIu32 " cells the pool never reaches; LLAMA_KVMU_CTX_FIT=0 = old fit)\n",
                        preset_total_margin ? "card preset fit" : __func__, hi, pick, eff_np, margins[0]/MiB, hi);
                log_stock_fit();
                verify_final_fit();
                return;
            }
            cparams->n_ctx = hi; // no smaller context found: leave the old fit path as it was
        }
    }

    // fork (ELASTICMEM): step single-GPU elastic shared SJ-KVaRN pool boot share (user's LLAMA_ELASTIC_KV_MU_PCT or 80
    // -> ... -> LLAMA_ELASTIC_KV_FIT_MIN_PCT default 50) down before touching any slot context. Kept share stays as floor.
    const uint32_t eff_n_par = cparams->n_parallel > 0 ? cparams->n_parallel : cparams->n_seq_max;
    if (nd == 1 && !sm_tensor && allow_kv_share_stepdown && cparams->offload_kqv &&
            cparams->ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams->ctx_other == nullptr &&
            cparams->kv_unified && eff_n_par > 1 &&
            cparams->sj_kvarn_bits_k > 0 && cparams->sj_kvarn_bits_v > 0 &&
            ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        if (llama_elastic_kv_mu_enabled()) {
            const std::string orig_pct = common_get_env("LLAMA_ELASTIC_KV_MU_PCT");
            const std::string min_env  = common_get_env("LLAMA_ELASTIC_KV_FIT_MIN_PCT");
            int cur_pct = orig_pct.empty() ? 80 : std::clamp<int>(std::atoi(orig_pct.c_str()), 0, 100);
            const int min_pct = min_env.empty() ? 50 : std::clamp<int>(std::atoi(min_env.c_str()), 0, 100);
            bool stepped = false;
            while (cur_pct > min_pct) {
                const int next_pct = std::max(min_pct, cur_pct - 10);
                const size_t prev_ctx_b = dmds_full[0].mb.context;
                common_set_env("LLAMA_ELASTIC_KV_MU_PCT", std::to_string(next_pct));
                dmds_t dmds_next = common_get_device_memory_data_impl(
                        paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level, &moe_tensors);
                add_extra_memory(dmds_next);
                if (dmds_next.size() <= 1 || dmds_next[0].mb.context >= prev_ctx_b) {
                    common_set_env("LLAMA_ELASTIC_KV_MU_PCT", stepped ? std::to_string(cur_pct) : orig_pct);
                    break; // pool is not elastic (no VMM or non-elastic body): leave env untouched
                }
                LOG_INF("%s: KV pool boot share %d%% -> %d%% (ctx %" PRIu32 " kept)\n",
                        preset_total_margin ? "card preset fit" : __func__, cur_pct, next_pct, cparams->n_ctx);
                stepped = true; cur_pct = next_pct; dmds_full = std::move(dmds_next);
                sum_free = dmds_full[0].free; sum_projected_used = dmds_full[0].mb.total();
                sum_projected_free = sum_free - sum_projected_used; sum_projected_model = dmds_full[0].mb.model;
                projected_free_per_device[0] = sum_projected_free;
                if (projected_free_per_device[0] >= margins[0]) {
                    log_stock_fit();
                    verify_final_fit();
                    if (!margins_verified || *margins_verified || !extra_complete) { return; }
                }
            }
        }
    }

    // step 2: try reducing memory use by reducing the context size

    {
        const int64_t global_surplus = common_fit_vram_margin_surplus(sum_projected_free, margins);
        if (global_surplus < 0) {
            if (nd <= 1) {
                LOG_TRC("%s: cannot meet free memory target of %" PRId64 " MiB, need to reduce device memory by %" PRId64 " MiB\n",
                    __func__, margins[0]/MiB, -global_surplus/MiB);
            } else {
                LOG_TRC(
                    "%s: cannot meet free memory targets on all devices, need to use %" PRId64 " MiB less in total\n",
                    __func__, -global_surplus/MiB);
            }
            if (n_ctx_auto) {
                if (n_ctx_max > n_ctx_min_total) {
                    int64_t sum_used_target = common_fit_vram_margin_surplus(sum_free, margins);
                    if (nd > 1) {
                        // for multiple devices we need to be more conservative in terms of how much context we think can fit:
                        //   - for dense models only whole layers can be assigned to devices
                        //   - for MoE models only whole tensors can be assigned to devices, which we estimate to be <= 1/3 of a layer
                        //   - on average we expect a waste of 0.5 layers/tensors per device
                        //   - use slightly more than the expected average for nd devices to be safe
                        const int64_t model_per_layer = sum_projected_model / std::min(uint32_t(mparams->n_gpu_layers), hp_ngl);
                        if (model_per_layer < 0 || nd >= uint64_t(INT64_MAX) ||
                            model_per_layer > INT64_MAX / (int64_t(nd) + 1)) {
                            throw common_params_fit_exception("device memory accounting exceeds the supported total size");
                        }
                        sum_used_target = common_fit_vram_margin_surplus(sum_used_target,
                            {(int64_t(nd) + 1) * model_per_layer / (hp_nex == 0 ? 2 : 6)});
                    }

                    int64_t sum_projected_used_min_ctx = 0;
                    cparams->n_ctx = n_ctx_min_total;
                    dmds_t dmds_min_ctx = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
                    add_extra_memory(dmds_min_ctx);
                    if (preset_total_margin && mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
                        for (size_t id = 0; id < nd; ++id) {
                            if (dmds_min_ctx[id].mb.total() > INT64_MAX) {
                                throw common_params_fit_exception("device memory accounting exceeds the supported size");
                            }
                            const int64_t overage = -common_fit_vram_margin_surplus(dmds_min_ctx[id].free,
                                {int64_t(dmds_min_ctx[id].mb.total()), margins[id]});
                            if (overage > 0) {
                                throw common_params_fit_exception("preset line " + std::to_string(preset_lines[id]/MiB) +
                                    " MiB (or the LLAMA_FIT_PRESET_MIN_FREE_MIB expert-cache floor) exceeded by " +
                                    std::to_string((overage + MiB - 1)/MiB) +
                                    " MiB even at minimum context; close other GPU programs, lower -ub or change model/placement");
                            }
                        }
                    }
                    if (nd == 0) {
                        sum_projected_used_min_ctx = dmds_min_ctx.back().mb.total();
                    } else {
                        for (size_t id = 0; id < nd; id++) {
                            sum_projected_used_min_ctx += dmds_min_ctx[id].mb.total();
                        }
                    }
                    // round down context for CUDA backend, keep it divisible by the number of streams:
                    const uint32_t align = 256 * n_streams;
                    struct extra_state_t {
                        dmds_t   dmds;
                        uint32_t n_ctx       = 0;
                        bool     complete    = true;
                        size_t   added_bytes = 0;
                        uint32_t added_ctx   = 0;
                        bool     added_valid = false;
                    };
                    auto save_extra = [&]() -> extra_state_t {
                        return { dmds_extra, n_ctx_extra, extra_complete, extra_added_bytes, extra_added_ctx, extra_added_valid };
                    };
                    auto restore_extra = [&](const extra_state_t & s) {
                        dmds_extra        = s.dmds;
                        n_ctx_extra       = s.n_ctx;
                        extra_complete    = s.complete;
                        extra_added_bytes = s.added_bytes;
                        extra_added_ctx   = s.added_ctx;
                        extra_added_valid = s.added_valid;
                    };
                    if (nd <= 1) {
                        // fork (FIT-STEP-MIN): binary-halving search over [n_ctx_min_total, n_ctx_max] on aligned steps.
                        // Memory is non-linear in context (FA workspace caps, SJ-KVaRN record granularity, draft KV);
                        // linear interpolation + slope step-down could overshoot straight to n_ctx_min_total (4096) when
                        // intermediate contexts fit cleanly.
                        const bool require_extra = extra_complete;
                        extra_state_t best_extra = save_extra();
                        uint32_t best_extra_ctx  = n_ctx_min_total;
                        std::map<uint32_t, int64_t> left; // bytes above the margin at the measured contexts
                        const auto left_at = [&](uint32_t c) {
                            const auto it = left.find(c);
                            return it == left.end() ? INT64_MIN : it->second;
                        };
                        const auto note_left = [&](uint32_t c, const llama_device_memory_data & m) {
                            left[c] = int64_t(nd == 0 ? m.total : m.free) - int64_t(m.mb.total()) - int64_t(margins_s[0]);
                        };
                        note_left(n_ctx_max, nd == 0 ? dmds_full.back() : dmds_full[0]);
                        auto fits_ctx_single = [&](uint32_t cand) -> bool {
                            if (cand == n_ctx_min_total) {
                                const auto & memory = nd == 0 ? dmds_min_ctx.back() : dmds_min_ctx[0];
                                const int64_t free_bytes = nd == 0 ? memory.total : memory.free;
                                if (memory.mb.total() > INT64_MAX) {
                                    throw common_params_fit_exception("device memory accounting exceeds the supported size");
                                }
                                note_left(cand, memory);
                                return common_fit_vram_margin_status(free_bytes, memory.mb.total(), margins_s[0]) == COMMON_PARAMS_FIT_STATUS_SUCCESS;
                            }
                            cparams->n_ctx = cand;
                            extra_complete = true;
                            dmds_t dmds_chk = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
                            add_extra_memory(dmds_chk);
                            if (require_extra && !extra_complete) {
                                return false;
                            }
                            const auto & memory = nd == 0 ? dmds_chk.back() : dmds_chk[0];
                            if (memory.mb.total() > INT64_MAX) {
                                throw common_params_fit_exception("device memory accounting exceeds the supported size");
                            }
                            note_left(cand, memory);
                            const int64_t free_bytes = nd == 0 ? memory.total : memory.free;
                            const bool ok = common_fit_vram_margin_status(free_bytes, memory.mb.total(), margins_s[0]) == COMMON_PARAMS_FIT_STATUS_SUCCESS;
                            if (ok && cand >= best_extra_ctx) {
                                best_extra = save_extra();
                                best_extra.complete = require_extra && extra_complete;
                                best_extra_ctx = cand;
                            }
                            return ok;
                        };
                        if (fits_ctx_single(n_ctx_min_total)) {
                            const uint32_t best_ctx = common_fit_ctx_binary_search(
                                n_ctx_min_total, n_ctx_max, align, fits_ctx_single, /*hi_known_fail=*/true,
                                g_fit_probe ? left_at : std::function<int64_t(uint32_t)>(), g_fit_probe ? g_fit_probe->ctx_found[{n_ctx_max, align}] : 0);
                            if (g_fit_probe) {
                                g_fit_probe->ctx_found[{n_ctx_max, align}] = best_ctx;
                            }
                            restore_extra(best_extra);
                            cparams->n_ctx = best_ctx;
                            LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " via binary search\n",
                                __func__, n_ctx_max, cparams->n_ctx);
                            LOG_TRC("%s: entire model can be fit by reducing context\n", __func__);
                            verify_final_fit();
                            return;
                        }
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    } else if (sum_used_target > sum_projected_used_min_ctx) {
                        const bool require_extra = extra_complete;
                        extra_state_t best_extra = save_extra();
                        uint32_t best_extra_ctx  = n_ctx_min_total;
                        std::map<uint32_t, int64_t> left = {{n_ctx_max, sum_used_target - sum_projected_used},
                                                            {n_ctx_min_total, sum_used_target - sum_projected_used_min_ctx}};
                        const auto left_at = [&](uint32_t c) {
                            const auto it = left.find(c);
                            return it == left.end() ? INT64_MIN : it->second;
                        };
                        auto fits_ctx_multi = [&](uint32_t cand) -> bool {
                            if (cand == n_ctx_min_total) {
                                return sum_used_target >= sum_projected_used_min_ctx;
                            }
                            cparams->n_ctx = cand;
                            extra_complete = true;
                            dmds_t dmds_chk = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
                            add_extra_memory(dmds_chk);
                            if (require_extra && !extra_complete) {
                                return false;
                            }
                            int64_t used = 0;
                            for (size_t id = 0; id < nd; id++) {
                                if (dmds_chk[id].mb.total() > INT64_MAX || used > INT64_MAX - int64_t(dmds_chk[id].mb.total())) {
                                    throw common_params_fit_exception("device memory accounting exceeds the supported total size");
                                }
                                used += int64_t(dmds_chk[id].mb.total());
                            }
                            const bool ok = sum_used_target >= used;
                            left[cand] = sum_used_target - used;
                            if (ok && cand >= best_extra_ctx) {
                                best_extra = save_extra();
                                best_extra.complete = require_extra && extra_complete;
                                best_extra_ctx = cand;
                            }
                            return ok;
                        };
                        const uint32_t best_ctx = common_fit_ctx_binary_search(
                            n_ctx_min_total, n_ctx_max, align, fits_ctx_multi, /*hi_known_fail=*/true,
                            g_fit_probe ? left_at : std::function<int64_t(uint32_t)>());
                        restore_extra(best_extra);
                        cparams->n_ctx = best_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " via binary search\n",
                            __func__, n_ctx_max, cparams->n_ctx);
                        LOG_TRC("%s: entire model should be fit across devices by reducing context\n", __func__);
                    } else {
                        const int64_t memory_reduction = sum_projected_used - sum_projected_used_min_ctx;
                        LOG_TRC("%s: context size reduced from %" PRIu32 " to %" PRIu32 " -> need %" PRId64 " MiB less memory in total\n",
                            __func__, n_ctx_max, cparams->n_ctx, memory_reduction/MiB);
                    }
                } else {
                    if (n_ctx_min == UINT32_MAX) {
                        LOG_TRC("%s: user has requested full context size of %" PRIu32 " -> no change\n", __func__, n_ctx_max);
                    } else {
                        LOG_TRC("%s: default model context size is %" PRIu32 " which is <= the min. context size of %" PRIu32 " -> no change\n",
                            __func__, n_ctx_max, n_ctx_min_total);
                    }
                }
            } else {
                LOG_TRC("%s: context size set by user to %" PRIu32 " -> no change\n", __func__, cparams->n_ctx);
            }
        }
    }
    if (nd == 0) {
        throw common_params_fit_exception("was unable to fit model into system memory by reducing context, abort");
    }
    if (sm_tensor) {
        const std::string ep2_env = common_get_env("LLAMA_DSV41_EP2");
        const bool dsv41_ep2 = !ep2_env.empty() && std::atoi(ep2_env.c_str()) != 0 &&
                kvfit_arch == "deepseek41" && nd == 1 && devs[0] != nullptr &&
                ggml_backend_dev_type(devs[0]) == GGML_BACKEND_DEVICE_TYPE_META &&
                ggml_backend_meta_device_n_devs(devs[0]) == 2;
        if (dsv41_ep2) {
            for (const auto & t : moe_tensors) {
                if (!ggml_backend_meta_ep2_type_supported(t.type)) {
                    throw std::runtime_error(
                        std::string("LLAMA_DSV41_EP2=1 does not support expert weight type ") +
                        ggml_type_name(t.type) + "; unset LLAMA_DSV41_EP2 and use -sm layer");
                }
            }
        }
        if (dsv41_ep2 && hp_nex > 0 && tensor_buft_overrides != nullptr &&
                (!mparams->tensor_buft_overrides || !mparams->tensor_buft_overrides[0].pattern)) {
            const uint32_t saved_ctx = cparams->n_ctx;
            ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();

            auto probe_ep2_ctx = [&](uint32_t cand_ctx, int64_t & left_min_out) -> bool {
                cparams->n_ctx = cand_ctx;
                extra_complete = true;
                dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
                    paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
                add_extra_memory(dmds_cpu_moe);
                bool ok = (extra == nullptr) || extra_complete;
                left_min_out = INT64_MAX;
                for (size_t id = 0; id < nd; ++id) {
                    const int64_t left = dmds_cpu_moe[id].free - int64_t(dmds_cpu_moe[id].mb.total());
                    left_min_out = std::min(left_min_out, left);
                    ok = ok && left >= margins[id];
                }
                return ok;
            };

            auto run_ep2_fit_pass = [&](const char * pattern, int64_t & left_min_out) -> bool {
                cparams->n_ctx = saved_ctx;
                tensor_buft_overrides[0] = {pattern, cpu_buft};
                tensor_buft_overrides[1] = {nullptr, nullptr};
                mparams->tensor_buft_overrides = tensor_buft_overrides;

                const uint32_t want_ctx = n_ctx_auto ? n_ctx_max : saved_ctx;
                bool fits = probe_ep2_ctx(want_ctx, left_min_out);
                if (!fits && n_ctx_auto && n_ctx_min != UINT32_MAX && n_ctx_max > n_ctx_min_total) {
                    const uint32_t align = std::max<uint32_t>(1, 1024u * n_streams);
                    if (probe_ep2_ctx(n_ctx_min_total, left_min_out)) {
                        const uint32_t best_ctx = common_fit_ctx_binary_search(
                            n_ctx_min_total, n_ctx_max, align,
                            [&](uint32_t cand) { int64_t lm = 0; return probe_ep2_ctx(cand, lm); },
                            /*hi_known_fail=*/true);
                        fits = probe_ep2_ctx(best_ctx, left_min_out);
                    }
                }
                return fits;
            };

            LOG_TRC("%s: [EP2] tensor split: testing fit with routed experts in system memory:\n", __func__);
            int64_t left_min = 0;
            bool fits_dense = run_ep2_fit_pass(common_moe_cache_tensor_override_pattern(), left_min);
            if (!fits_dense) {
                LOG_TRC("%s: [EP2] tensor split: cold-only offload did not fit; retrying with hot+cold routed experts in system memory:\n", __func__);
                fits_dense = run_ep2_fit_pass(common_moe_cache_all_exps_override_pattern(), left_min);
            }
            if (fits_dense) {
                LOG_INF("%s: [EP2] tensor split fit: dense backbone + KV fit at ctx %" PRIu32 " on both cards (%" PRId64
                    " MiB free >= %" PRId64 " MiB margin); routed experts stay in host memory for EP2 MoE cache\n",
                    __func__, cparams->n_ctx, left_min / MiB, margins[0] / MiB);
                if (margins_verified) { *margins_verified = true; }
                if (verified_free_min && left_min >= 0) { *verified_free_min = (size_t) left_min; }
                return;
            }
            cparams->n_ctx = saved_ctx;
            tensor_buft_overrides[0] = {nullptr, nullptr};
            mparams->tensor_buft_overrides = nullptr;
        }
        throw common_params_fit_exception("tensor split: the model does not fit on every device at the minimum context; "
            "layer placement is not changed with SPLIT_MODE_TENSOR, abort");
    }

    auto locked_fit_detail = [&](const char * locked_why) -> std::pair<bool, std::string> {
        bool any_no_room = false;
        std::string msg = std::string(locked_why);
        for (size_t id = 0; id < nd && id < dmds_full.size(); ++id) {
            const auto & dmd = dmds_full[id];
            const int64_t used_mib = int64_t(dmd.mb.total() / MiB);
            const int64_t free_mib = dmd.free / MiB;
            const int64_t margin_mib = margins[id] / MiB;
            if (projected_free_per_device[id] < 0) {
                any_no_room = true;
            }
            if (id == 0) {
                msg += " (" + dev_names[id] + " needs " + std::to_string(used_mib) + " MiB at ctx " +
                    std::to_string(cparams->n_ctx) + " [weights " + std::to_string(dmd.mb.model / MiB) +
                    " + KV " + std::to_string(dmd.mb.context / MiB) + " + compute " + std::to_string(dmd.mb.compute / MiB) +
                    "] vs " + std::to_string(free_mib) + " MiB free, target margin " + std::to_string(margin_mib) + " MiB)";
            }
        }
        msg += "; lower -c/--ctx-size, remove -ngl/--cpu-moe, or close other GPU programs";
        if (common_gguf_qsa_clock_capable(kvfit_info) &&
                !(cparams->sj_kvarn_bits_k == 4 && cparams->sj_kvarn_bits_v == 4 &&
                  (cparams->sj_kvarn_body_type == GGML_TYPE_F32 || cparams->sj_kvarn_body_type == GGML_TYPE_COUNT))) {
            msg += " (use -ctk sjkvarn4 -ctv sjkvarn4 for QSA host KV paging)";
        }
        return {any_no_room, msg};
    };

    if (mparams->n_gpu_layers != default_mparams.n_gpu_layers) {
        const auto [over_free, msg] = locked_fit_detail(("n_gpu_layers locked by user/preset to " + std::to_string(mparams->n_gpu_layers)).c_str());
        if (over_free) {
            throw common_params_fit_no_room(msg);
        }
        throw common_params_fit_exception(msg);
    }
    if (nd > 1) {
        if (!tensor_split) {
            throw common_params_fit_exception("did not provide a buffer to write the tensor_split to, abort");
        }
        if (mparams->tensor_split) {
            for (size_t id = 0; id < nd; id++) {
                if (mparams->tensor_split[id] != 0.0f) {
                    throw common_params_fit_exception("model_params::tensor_split already set by user, abort");
                }
            }
        }
        if (mparams->split_mode == LLAMA_SPLIT_MODE_ROW) {
            throw common_params_fit_exception("changing weight allocation for LLAMA_SPLIT_MODE_ROW not implemented, abort");
        }
    }
    if (!tensor_buft_overrides) {
        throw common_params_fit_exception("did not provide buffer to set tensor_buft_overrides, abort");
    }
    if (mparams->tensor_buft_overrides && (mparams->tensor_buft_overrides->pattern || mparams->tensor_buft_overrides->buft)) {
        const auto [over_free, msg] = locked_fit_detail("tensor buffer overrides (--cpu-moe / -ot) locked by user");
        if (over_free) {
            throw common_params_fit_no_room(msg);
        }
        throw common_params_fit_exception(msg);
    }

    // step 3: iteratively fill the back to front with "dense" layers
    //   - for a dense model simply fill full layers, giving each device a contiguous slice of the model
    //   - for a MoE model, same as dense model but with all MoE tensors in system memory

    // [B2] On static 2-bucket models, keep _exps_hot. GPU-resident whenever it fits; fall back to offloading
    // both _exps_hot. and _exps_cold. when offloading _exps_cold. alone still exceeds device VRAM.
    bool offload_hot_exps = false;

    // utility function that returns a static C string matching the tensors for a specific layer index and layer fraction:
    auto get_overflow_pattern = [&](const size_t il, const common_layer_fraction_t lf) -> const char * {
        constexpr size_t n_strings = 1000;
        if (il >= n_strings) {
            throw std::runtime_error("at most " + std::to_string(n_strings) + " model layers are supported");
        }
        switch (lf) {
            case LAYER_FRACTION_ATTN: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|up|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_UP: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(gate|gate_up|down).*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_GATE: {
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_down.*";
                }
                return patterns[il].c_str();
            }
            case LAYER_FRACTION_MOE: {
                if (offload_hot_exps) {
                    static std::array<std::string, n_strings> patterns_all;
                    if (patterns_all[il].empty()) {
                        patterns_all[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps(_hot|_cold|_b[0-7])?\\.";
                    }
                    return patterns_all[il].c_str();
                }
                static std::array<std::string, n_strings> patterns;
                if (patterns[il].empty()) {
                    patterns[il] = "blk\\." + std::to_string(il) + "\\.ffn_(up|down|gate_up|gate)_(ch|)exps(_cold|_b[0-7])?\\.";
                }
                return patterns[il].c_str();
            }
            default:
                GGML_ABORT("fatal error");
        }
    };

    struct ngl_t {
        uint32_t n_layer = 0; // number of total layers
        uint32_t n_part  = 0; // number of partial layers, <= n_layer

        // for the first partial layer varying parts can overflow, all further layers use LAYER_FRACTION_MOE:
        common_layer_fraction_t overflow_type = LAYER_FRACTION_MOE;

        uint32_t n_full() const {
            assert(n_layer >= n_part);
            return n_layer - n_part;
        }
    };

    const size_t ntbo = llama_max_tensor_buft_overrides();

    // utility function to set n_gpu_layers and tensor_split
    auto set_ngl_tensor_split_tbo = [&](
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts,
            llama_model_params & mparams) {
        mparams.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            mparams.n_gpu_layers += ngl_per_device[id].n_layer;
            if (nd > 1) {
                tensor_split[id] = ngl_per_device[id].n_layer;
            }
        }
        assert(uint32_t(mparams.n_gpu_layers) <= hp_ngl + 1);
        uint32_t il0 = hp_ngl + 1 - mparams.n_gpu_layers; // start index for tensor buft overrides
        const uint32_t il_gpu_start = il0;                // first layer index that is not wholly on the CPU

        // the skipped NextN layers come right before the output layer, put them on the same device as the output layer
        // so that the layers assigned by the model loader match the layers above
        if (hp_nsk > 0 && mparams.n_gpu_layers > 0) {
            mparams.n_gpu_layers += hp_nsk;
            if (nd > 1) {
                // the last devices have no layers if not even the output layer fits
                size_t id_last = nd - 1;
                while (ngl_per_device[id_last].n_layer == 0) {
                    id_last--;
                }
                tensor_split[id_last] += hp_nsk;
            }
        }

        mparams.tensor_split = tensor_split;

        size_t itbo = 0;
        for (size_t id = 0; id < nd; id++) {
            il0 += ngl_per_device[id].n_full();
            // [MC09-MTPGPU] the overflow walks the LAST layers, which are the NextN/MTP layers. A drafter layer whose experts live on the
            // host stalls every draft step (3-4 per round) and the MTP prompt pass; a trunk layer is read once per round. So the overflow
            // never picks an MTP layer (single device, default ON, LLAMA_FIT_MTP_GPU=0 restores the old pick): each MTP layer in the range
            // is swapped for the highest trunk layer that is not already in the range and is not wholly on the CPU. Same bytes, no math change.
            std::vector<uint32_t> part_idx;
            for (uint32_t il = il0; il < il0 + ngl_per_device[id].n_part; il++) {
                part_idx.push_back(il);
            }
            const uint32_t n_nextn = fit_main_nextn;
            // a separate drafter file drafts instead of the model's own MTP layers: those are idle then and may stay on the host
            const bool own_drafter = extra == nullptr || extra->shares_model;
            if (nd == 1 && mparams.load_mtp && own_drafter && n_nextn > 0 && hp_ngl > n_nextn && common_get_env("LLAMA_FIT_MTP_GPU") != "0") {
                const uint32_t trunk_end = hp_ngl - n_nextn;
                uint32_t swapped = 0;
                uint32_t r_min = trunk_end;
                uint32_t r_max = 0;
                // a leading dense layer has no experts to give: taking it would only add the MTP experts to the card
                auto has_experts = [&](uint32_t r) {
                    return std::any_of(moe_tensors.begin(), moe_tensors.end(), [r](const llama_moe_tensor_info & t) { return t.layer == (int64_t) r; });
                };
                for (uint32_t & il : part_idx) {
                    if (il < trunk_end || il >= hp_ngl) {
                        continue; // trunk layer, or the output slot (no expert tensors)
                    }
                    for (uint32_t r = trunk_end; r-- > il_gpu_start; ) {
                        if (std::find(part_idx.begin(), part_idx.end(), r) == part_idx.end() && has_experts(r)) {
                            il = r;
                            r_min = std::min(r_min, r);
                            r_max = std::max(r_max, r);
                            swapped++;
                            break;
                        }
                    }
                }
                std::sort(part_idx.begin(), part_idx.end());
                if (swapped > 0) {
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true)) {
                        LOG_INF("%s: MTP-on-GPU: %u MTP layer(s) kept off the host overflow; the same expert bytes come from trunk layer(s) %u..%u (LLAMA_FIT_MTP_GPU=0 restores the old pick)\n",
                            __func__, swapped, r_min, r_max);
                    }
                }
            }
            for (size_t ip = 0; ip < part_idx.size(); ip++) {
                const uint32_t il = part_idx[ip];
                if (itbo + 1 >= ntbo) {
                    tensor_buft_overrides[itbo].pattern = nullptr;
                    tensor_buft_overrides[itbo].buft    = nullptr;
                    itbo++;
                    mparams.tensor_buft_overrides = tensor_buft_overrides;
                    throw common_params_fit_exception("llama_max_tensor_buft_overrides() == "
                        + std::to_string(ntbo) + " is insufficient for model");
                }
                tensor_buft_overrides[itbo].pattern = get_overflow_pattern(il, ip == 0 ? ngl_per_device[id].overflow_type : LAYER_FRACTION_MOE);
                tensor_buft_overrides[itbo].buft = ip == 0 ? overflow_bufts[id] : ggml_backend_cpu_buffer_type();
                itbo++;
            }
            il0 += ngl_per_device[id].n_part;
        }
        tensor_buft_overrides[itbo].pattern = nullptr;
        tensor_buft_overrides[itbo].buft    = nullptr;
        itbo++;
        mparams.tensor_buft_overrides = tensor_buft_overrides;
    };

    // utility function that returns the memory use per device for given numbers of layers per device
    auto get_memory_for_layers = [&](
            const char * func_name,
            const std::vector<ngl_t> & ngl_per_device,
            const std::vector<ggml_backend_buffer_type_t> & overflow_bufts) -> std::vector<int64_t> {
        llama_model_params mparams_copy = *mparams;
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, mparams_copy);
        llama_context_params cparams_layers = *cparams;
        apply_inkling_op_offload(mparams_copy, cparams_layers);

        dmds_t dmd_nl = common_get_device_memory_data_impl(
            paths_model, &mparams_copy, &cparams_layers, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
        add_extra_memory(dmd_nl);

        LOG_TRC("%s: memory for test allocation by device:\n", func_name);
        for (size_t id = 0; id < nd; id++) {
            const ngl_t & n = ngl_per_device[id];
            LOG_TRC(
                "%s: id=%zu, n_layer=%2" PRIu32 ", n_part=%2" PRIu32 ", overflow_type=%d, mem=%6" PRId64 " MiB\n",
                func_name, id, n.n_layer, n.n_part, int(n.overflow_type), dmd_nl[id].mb.total()/MiB);
        }

        std::vector<int64_t> ret;
        ret.reserve(nd);
        for (size_t id = 0; id < nd; id++) {
            if (dmd_nl[id].mb.total() > INT64_MAX) {
                throw common_params_fit_exception("device memory use exceeds the supported total size");
            }
            ret.push_back(dmd_nl[id].mb.total());
        }
        return ret;
    };

    auto set_cache_layer_split = [&](const std::vector<uint32_t> & layers,
            llama_model_params & candidate, float * split,
            llama_model_tensor_buft_override * overrides) {
        GGML_ASSERT(layers.size() == nd);
        std::fill(split, split + llama_max_devices(), 0.0f);
        candidate.n_gpu_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            if ((uint64_t)candidate.n_gpu_layers + layers[id] > INT32_MAX) {
                throw std::runtime_error("cache candidate layer count overflowed");
            }
            candidate.n_gpu_layers += layers[id];
            if (nd > 1) {
                split[id] = layers[id];
            }
        }
        // Match set_ngl_tensor_split_tbo(): skipped NextN layers sit right before the output layer
        // and are counted by the model loader's n_gpu_layers; include hp_nsk so blk.0 is not left on CPU.
        if (hp_nsk > 0 && candidate.n_gpu_layers > 0) {
            if ((uint64_t)candidate.n_gpu_layers + hp_nsk > INT32_MAX) {
                throw std::runtime_error("cache candidate layer count overflowed");
            }
            candidate.n_gpu_layers += hp_nsk;
            if (nd > 1) {
                size_t id_last = nd - 1;
                while (id_last > 0 && layers[id_last] == 0) {
                    id_last--;
                }
                split[id_last] += hp_nsk;
            }
        }
        candidate.tensor_split = split;
        overrides[0] = {
            offload_hot_exps ? common_moe_cache_all_exps_override_pattern() : common_moe_cache_tensor_override_pattern(),
            ggml_backend_cpu_buffer_type()
        };
        overrides[1] = {nullptr, nullptr};
        candidate.tensor_buft_overrides = overrides;
        candidate.use_extra_bufts = false;
    };

    auto get_cache_candidate_memory = [&](const std::vector<uint32_t> & layers,
            dmds_t & candidate_memory) {
        std::vector<float> candidate_split(llama_max_devices(), 0.0f);
        std::vector<llama_model_tensor_buft_override> candidate_overrides(ntbo, {nullptr, nullptr});
        llama_model_params candidate = *mparams;
        set_cache_layer_split(layers, candidate, candidate_split.data(), candidate_overrides.data());

        llama_context_params cparams_cache = *cparams;
        apply_inkling_op_offload(candidate, cparams_cache);
        std::vector<ggml_backend_dev_t> candidate_devs;
        uint32_t candidate_ngl = 0;
        uint32_t candidate_nsk = 0;
        uint32_t candidate_nct = 0;
        uint32_t candidate_nex = 0;
        candidate_memory = common_get_device_memory_data_impl(
                paths_model, &candidate, &cparams_cache, candidate_devs,
                candidate_ngl, candidate_nsk, candidate_nct, candidate_nex, log_level);
        if (candidate_devs != devs || candidate_memory.size() != nd + 1) {
            return false;
        }
        add_extra_memory(candidate_memory);
        if (!extra_complete) {
            return false;
        }
        for (size_t id = 0; id < nd; id++) {
            if (candidate_memory[id].mb.total() > INT64_MAX ||
                candidate_memory[id].free - (int64_t)candidate_memory[id].mb.total() < margins[id]) {
                return false;
            }
        }
        return true;
    };

    std::vector<uint32_t> cache_layers;
    dmds_t cache_memory;
    bool cache_candidate_valid = false;
    bool cache_candidate_main = false;
    bool cache_candidate_balanced = false;

    int64_t global_surplus_cpu_moe = 0;
    if (hp_nex > 0) {
        ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
        auto probe_cpu_moe_surplus = [&](const char * pattern) -> int64_t {
            tensor_buft_overrides[0] = {pattern, cpu_buft};
            tensor_buft_overrides[1] = {nullptr, nullptr};
            mparams->tensor_buft_overrides = tensor_buft_overrides;

            llama_context_params cparams_cpu_moe = *cparams;
            apply_inkling_op_offload(*mparams, cparams_cpu_moe);
            dmds_t dmds_cpu_moe = common_get_device_memory_data_impl(
                paths_model, mparams, &cparams_cpu_moe, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, log_level);
            add_extra_memory(dmds_cpu_moe);

            int64_t surplus = 0;
            for (size_t id = 0; id < nd; id++) {
                if (dmds_cpu_moe[id].free < 0 || (surplus > 0 &&
                    dmds_cpu_moe[id].free > INT64_MAX - surplus) ||
                    dmds_cpu_moe[id].mb.total() > INT64_MAX) {
                    throw common_params_fit_exception("device memory accounting exceeds the supported total size");
                }
                surplus += dmds_cpu_moe[id].free;
                surplus = common_fit_vram_margin_surplus(surplus,
                    {int64_t(dmds_cpu_moe[id].mb.total()), margins[id]});
            }
            return surplus;
        };

        LOG_TRC("%s: getting device memory data with all MoE tensors moved to system memory:\n", __func__);
        global_surplus_cpu_moe = probe_cpu_moe_surplus(common_moe_cache_tensor_override_pattern());
        if (global_surplus_cpu_moe <= 0) {
            const int64_t surplus_all = probe_cpu_moe_surplus(common_moe_cache_all_exps_override_pattern());
            if (common_fit_should_offload_hot_exps(global_surplus_cpu_moe, surplus_all)) {
                offload_hot_exps = true;
                global_surplus_cpu_moe = surplus_all;
                LOG_INF("%s: B2 2-bucket model: _exps_hot. exceeds VRAM; auto-fit will also offload _exps_hot. to host memory (surplus %" PRId64 " MiB)\n",
                    __func__, global_surplus_cpu_moe / MiB);
            }
        }

        if (global_surplus_cpu_moe > 0) {
            LOG_TRC("%s: with only dense weights in device memory there is a total surplus of %" PRId64 " MiB\n",
                __func__, global_surplus_cpu_moe/MiB);
        } else {
            LOG_TRC("%s: with only dense weights in device memory there is still a total deficit of %" PRId64 " MiB\n",
                __func__, -global_surplus_cpu_moe/MiB);
        }

        // reset
        tensor_buft_overrides[0] = {nullptr, nullptr};
        mparams->tensor_buft_overrides = tensor_buft_overrides;
    }

    std::vector<int64_t> targets; // maximum acceptable memory use per device
    targets.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        targets.push_back(dmds_full[id].free - margins[id]);
        LOG_TRC("%s: id=%zu, target=%" PRId64 " MiB\n", __func__, id, targets[id]/MiB);
    }

    std::vector<ggml_backend_buffer_type_t> overflow_bufts; // which bufts the first partial layer of a device overflows to:
    overflow_bufts.reserve(nd);
    for (size_t id = 0; id < nd; id++) {
        overflow_bufts.push_back(ggml_backend_cpu_buffer_type());
    }

    std::vector<ngl_t> ngl_per_device(nd);
    std::vector<int64_t> mem = get_memory_for_layers(__func__, ngl_per_device, overflow_bufts);

    // optimize the number of layers per device using the method of false position:
    //   - ngl_per_device has 0 layers for each device, lower bound
    //   - try a "high" configuration where a device is given all unassigned layers
    //   - interpolate the memory use / layer between low and high linearly to get a guess where it meets our target
    //   - check memory use of our guess, replace either the low or high bound
    //   - once we only have a difference of a single layer, stop and return the lower bound that just barely still fits
    //   - the last device has the output layer, which cannot be a partial layer
    if (hp_nex == 0) {
        LOG_TRC("%s: filling dense layers back-to-front:\n", __func__);
    } else {
        LOG_TRC("%s: filling dense-only layers back-to-front:\n", __func__);
    }
    for (int id = nd - 1; id >= 0; id--) {
        uint32_t n_unassigned = hp_ngl + 1;
        for (size_t jd = id + 1; jd < nd; ++jd) {
            assert(n_unassigned >= ngl_per_device[jd].n_layer);
            n_unassigned -= ngl_per_device[jd].n_layer;
        }

        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        ngl_per_device_high[id].n_layer = n_unassigned;
        if (hp_nex > 0) {
            ngl_per_device_high[id].n_part = size_t(id) < nd - 1 ? ngl_per_device_high[id].n_layer : ngl_per_device_high[id].n_layer - 1;
        }
        if (ngl_per_device_high[id].n_layer > 0) {
            std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);
            if (mem_high[id] > targets[id]) {
                assert(ngl_per_device_high[id].n_layer > ngl_per_device[id].n_layer);
                uint32_t delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                LOG_TRC("%s: start filling device %" PRIu32 ", delta=%" PRIu32 "\n", __func__, id, delta);
                while (delta > 1) {
                    const auto next = common_fit_vram_layer_step(delta, mem[id], mem_high[id], targets[id], dmds_full[id].free);
                    if (next.status == COMMON_PARAMS_FIT_STATUS_NO_ROOM) {
                        throw common_params_fit_no_room(dev_names[id] + " compute buffers and caches alone exceed free device memory; lower -ub, -b or -c");
                    }
                    if (next.status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
                        throw common_params_fit_exception("layer placement cannot meet the requested free memory margin");
                    }
                    const uint32_t step_size = next.step;

                    std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                    ngl_per_device_test[id].n_layer += step_size;
                    if (hp_nex) {
                        ngl_per_device_test[id].n_part += size_t(id) == nd - 1 && ngl_per_device_test[id].n_part == 0 ?
                            step_size - 1 : step_size; // the first layer is the output layer which must always be full
                    }
                    const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                    if (mem_test[id] <= targets[id]) {
                        ngl_per_device = ngl_per_device_test;
                        mem            = mem_test;
                        LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
                    } else {
                        ngl_per_device_high = ngl_per_device_test;
                        mem_high            = mem_test;
                        LOG_TRC("%s: set ngl_per_device_high[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device_high[id].n_layer);
                    }
                    delta = ngl_per_device_high[id].n_layer - ngl_per_device[id].n_layer;
                }
            } else {
                assert(ngl_per_device_high[id].n_layer == n_unassigned);
                ngl_per_device = ngl_per_device_high;
                mem            = mem_high;
                LOG_TRC("%s: set ngl_per_device[%d].n_layer=%" PRIu32 "\n", __func__, id, ngl_per_device[id].n_layer);
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers, %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, mem[id]/MiB, projected_margin/MiB);
        if (ngl_per_device[id].n_layer == 0 && projected_margin < 0) {
            throw common_params_fit_no_room(dev_names[id] + " would need " + std::to_string(mem[id]/MiB) +
                " MiB with every layer's weights in system memory, but has " + std::to_string(dmds_full[id].free/MiB) +
                " MiB free: the compute buffers and caches alone do not fit (a draft or MTP model counts too); lower -ub, -b or -c");
        }
        // fork: positive headroom can still miss the requested floor with no GPU layers.
        if (common_fit_vram_margin_status(dmds_full[id].free, mem[id], margins_s[id]) != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
            throw common_params_fit_exception(dev_names[id] + " cannot leave the requested free memory margin; lower -ub, -b or -c");
        }
    }

    if (hp_nex > 0 && global_surplus_cpu_moe > 0 && moe_cache &&
        moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF && !moe_tensors.empty()) {
        std::vector<uint32_t> dense_layers(nd, 0);
        uint64_t assigned_layers = 0;
        for (size_t id = 0; id < nd; id++) {
            dense_layers[id] = ngl_per_device[id].n_layer;
            assigned_layers += dense_layers[id];
        }

        const uint64_t required_layers = (uint64_t)hp_ngl + 1;
        if (assigned_layers == required_layers) {
            // Multi-GPU (issue #123): split dense layers across GPUs proportionally to their spare VRAM so each card
            // owns a slice of layers and pools its free VRAM into its own per-layer MoE expert cache bank.
            // Skip for looped-core architectures (crossing cards every loop pass without P2P is much slower) or when
            // disabled via LLAMA_MOE_CACHE_FIT_SPLIT=0.
            const bool allow_balanced_split = nd > 1 && kvfit_arch != "inkling2_loop" &&
                common_get_env("LLAMA_MOE_CACHE_FIT_SPLIT") != "0" && required_layers <= UINT32_MAX;
            if (allow_balanced_split) {
                std::vector<int64_t> spare_weights(nd, 0);
                for (size_t id = 0; id < nd; ++id) {
                    spare_weights[id] = std::max<int64_t>(0, dmds_full[id].free - margins[id]);
                }
                std::vector<uint32_t> balanced_layers = common_moe_cache_plan_layer_split((uint32_t) required_layers, spare_weights);
                size_t active_devs = 0;
                for (uint32_t nl : balanced_layers) {
                    active_devs += nl > 0 ? 1 : 0;
                }
                if (active_devs > 1 && kvfit_arch == "deepseek41" && common_get_env("LLAMA_DSV41_FIT_SNAP") != "0") {
                    std::vector<uint32_t> snapped_layers = balanced_layers;
                    if (common_moe_cache_snap_dsv41_layer_split(snapped_layers, hp_ngl) &&
                            get_cache_candidate_memory(snapped_layers, cache_memory)) {
                        LOG_INF("%s: DeepSeek-V4.1 multi-GPU fit: snapped layer split to L0..19 / L20..39+out (zero cross-GPU KV mirrors; LLAMA_DSV41_FIT_SNAP=0 disables)\n",
                                __func__);
                        cache_layers = std::move(snapped_layers);
                        cache_candidate_valid = true;
                        cache_candidate_balanced = true;
                    }
                }
                if (!cache_candidate_valid && active_devs > 1 && get_cache_candidate_memory(balanced_layers, cache_memory)) {
                    cache_layers = std::move(balanced_layers);
                    cache_candidate_valid = true;
                    cache_candidate_balanced = true;
                }
            }
            const int main_gpu = mparams->main_gpu;
            if (!cache_candidate_valid && main_gpu >= 0 && main_gpu < (int)nd && required_layers <= UINT32_MAX) {
                std::vector<uint32_t> main_layers(nd, 0);
                main_layers[main_gpu] = (uint32_t)required_layers;
                if (get_cache_candidate_memory(main_layers, cache_memory)) {
                    cache_layers = std::move(main_layers);
                    cache_candidate_valid = true;
                    cache_candidate_main = true;
                }
            }
            if (!cache_candidate_valid && get_cache_candidate_memory(dense_layers, cache_memory)) {
                cache_layers = std::move(dense_layers);
                cache_candidate_valid = true;
            }
        }
    }

    if (hp_nex == 0 || global_surplus_cpu_moe <= 0) {
        set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
        apply_inkling_op_offload(*mparams, *cparams);
        verify_final_fit();
        return;
    }

    // step 4: for a MoE model where all dense tensors fit,
    //     convert the dense-only layers in the back to full layers in the front until all devices are full
    // essentially the same procedure as for the dense-only layers except front-to-back
    // also, try fitting at least part of one more layer to reduce waste for "small" GPUs with e.g. 24 GiB VRAM

    size_t id_dense_start = nd;
    for (int id = nd - 1; id >= 0; id--) {
        if (ngl_per_device[id].n_layer > 0) {
            id_dense_start = id;
            continue;
        }
        break;
    }
    assert(id_dense_start < nd);

    LOG_TRC("%s: converting dense-only layers to full layers and filling them front-to-back with overflow to next device/system memory:\n", __func__);
    for (size_t id = 0; id <= id_dense_start && id_dense_start < nd; id++) {
        std::vector<ngl_t> ngl_per_device_high = ngl_per_device;
        for (size_t jd = id_dense_start; jd < nd; jd++) {
            const uint32_t n_layer_move = jd < nd - 1 ? ngl_per_device_high[jd].n_layer : ngl_per_device_high[jd].n_layer - 1;
            ngl_per_device_high[id].n_layer += n_layer_move;
            ngl_per_device_high[jd].n_layer -= n_layer_move;
            ngl_per_device_high[jd].n_part = 0;
        }
        size_t id_dense_start_high = nd - 1;
        std::vector<int64_t> mem_high = get_memory_for_layers(__func__, ngl_per_device_high, overflow_bufts);

        if (mem_high[id] > targets[id]) {
            assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
            uint32_t delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            while (delta > 1) {
                uint32_t step_size = int64_t(delta) * (targets[id] - mem[id]) / (mem_high[id] - mem[id]);
                step_size = std::max(step_size, uint32_t(1));
                step_size = std::min(step_size, delta - 1);

                std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
                size_t id_dense_start_test = id_dense_start;
                uint32_t n_converted_test = 0;
                for (;id_dense_start_test < nd; id_dense_start_test++) {
                    const uint32_t n_convert_jd = std::min(step_size - n_converted_test, ngl_per_device_test[id_dense_start_test].n_part);
                    ngl_per_device_test[id_dense_start_test].n_layer -= n_convert_jd;
                    ngl_per_device_test[id_dense_start_test].n_part -= n_convert_jd;
                    ngl_per_device_test[id].n_layer += n_convert_jd;
                    n_converted_test += n_convert_jd;

                    if (ngl_per_device_test[id_dense_start_test].n_part > 0) {
                        break;
                    }
                }
                const std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts);

                if (mem_test[id] <= targets[id]) {
                    ngl_per_device = ngl_per_device_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                } else {
                    ngl_per_device_high = ngl_per_device_test;
                    mem_high            = mem_test;
                    id_dense_start_high = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device_high[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start_high=%zu\n",
                        __func__, id, ngl_per_device_high[id].n_layer, ngl_per_device_high[id].n_part, id_dense_start_high);
                }
                assert(ngl_per_device_high[id].n_full() >= ngl_per_device[id].n_full());
                delta = ngl_per_device_high[id].n_full() - ngl_per_device[id].n_full();
            }
        } else {
            ngl_per_device = ngl_per_device_high;
            mem            = mem_high;
            id_dense_start = id_dense_start_high;
            LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part)=(%" PRIu32 ", %" PRIu32 "), id_dense_start=%zu\n",
                __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
        }

        // try to fit at least part of one more layer
        if (ngl_per_device[id_dense_start].n_layer > (id < nd - 1 ? 0 : 1)) {
            std::vector<ngl_t> ngl_per_device_test = ngl_per_device;
            size_t id_dense_start_test = id_dense_start;
            ngl_per_device_test[id_dense_start_test].n_layer--;
            ngl_per_device_test[id_dense_start_test].n_part--;
            ngl_per_device_test[id].n_layer++;
            ngl_per_device_test[id].n_part++;
            if (ngl_per_device_test[id_dense_start_test].n_part == 0) {
                id_dense_start_test++;
            }
            ngl_per_device_test[id].overflow_type = LAYER_FRACTION_UP;
            std::vector<ggml_backend_buffer_type_t> overflow_bufts_test = overflow_bufts;
            if (id < nd - 1) {
                overflow_bufts_test[id] = ggml_backend_dev_buffer_type(devs[id + 1]);
            }
            LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_UP\n", __func__);
            std::vector<int64_t> mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
            if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                ngl_per_device = ngl_per_device_test;
                overflow_bufts = overflow_bufts_test;
                mem            = mem_test;
                id_dense_start = id_dense_start_test;
                LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", UP), id_dense_start=%zu\n",
                    __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);

                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_GATE;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_GATE\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", GATE), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            } else {
                ngl_per_device_test[id].overflow_type = LAYER_FRACTION_ATTN;
                LOG_TRC("%s: trying to fit one extra layer with overflow_type=LAYER_FRACTION_ATTN\n", __func__);
                mem_test = get_memory_for_layers(__func__, ngl_per_device_test, overflow_bufts_test);
                if (mem_test[id] < targets[id] && (id + 1 == nd || mem_test[id + 1] < targets[id + 1])) {
                    ngl_per_device = ngl_per_device_test;
                    overflow_bufts = overflow_bufts_test;
                    mem            = mem_test;
                    id_dense_start = id_dense_start_test;
                    LOG_TRC("%s: set ngl_per_device[%zu].(n_layer, n_part, overflow_type)=(%" PRIu32 ", %" PRIu32 ", ATTN), id_dense_start=%zu\n",
                        __func__, id, ngl_per_device[id].n_layer, ngl_per_device[id].n_part, id_dense_start);
                }
            }
        }

        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    // print info for devices that were not changed during the conversion from dense only to full layers:
    for (size_t id = id_dense_start + 1; id < nd; id++) {
        const int64_t projected_margin = dmds_full[id].free - mem[id];
        LOG_TRC(
            "%s:   - %s: %2" PRIu32 " layers (%2" PRIu32 " overflowing), %6" PRId64 " MiB used, %6" PRId64 " MiB free\n",
            __func__, dev_names[id].c_str(), ngl_per_device[id].n_layer, ngl_per_device[id].n_part, mem[id]/MiB, projected_margin/MiB);
    }

    bool stock_spills_experts = false;
    for (const ngl_t & layers : ngl_per_device) {
        if (layers.n_part > 0) {
            stock_spills_experts = true;
            break;
        }
    }

    if (moe_cache && moe_cache->mode != COMMON_MOE_CACHE_MODE_OFF) {
        if (!stock_spills_experts) {
            LOG_INF("%s: MoE cache fit kept stock placement because all routed expert weights fit in VRAM\n", __func__);
        } else if (moe_cache->mode == COMMON_MOE_CACHE_MODE_SOFT) {
            // Step 1: try spare-VRAM (stock placement, no expert eviction)
            common_moe_cache_fit_result soft_fit = common_moe_cache_evaluate_fit(
                    moe_cache, moe_tensors, devs, dmds_full, margins);
            if (soft_fit.feasible) {
                moe_cache->fit_selected = true;

                const double coverage = soft_fit.expert_bytes > 0
                    ? 100.0 * (double)std::min(soft_fit.cache_bytes, soft_fit.expert_bytes) /
                        (double)soft_fit.expert_bytes
                    : 0.0;
                LOG_INF("%s: MoE cache soft mode selected stock placement with %" PRId64 " MiB projected cache capacity for %" PRId64 " MiB of routed expert weights (up to %.1f%% coverage, no expert eviction)\n",
                        __func__,
                        (int64_t)(soft_fit.cache_bytes / MiB), (int64_t)(soft_fit.expert_bytes / MiB), coverage);
                for (const common_moe_cache_fit_device & device : soft_fit.devices) {
                    LOG_INF("%s: MoE cache fit CUDA%d leaves %" PRId64 " MiB after reserve; minimum complete pool set is %" PRId64 " MiB\n",
                            __func__, device.physical_device, (int64_t)(device.cache_bytes / MiB),
                            (int64_t)(soft_fit.minimum_device_bytes / MiB));
                }
            } else if (cache_candidate_valid) {
                // Step 2: spare-VRAM insufficient, try partial expert eviction
                // Binary search for minimum evicted layers where cache pools fit
                LOG_INF("%s: MoE cache soft mode: spare-VRAM insufficient (%s), searching for minimum expert eviction\n",
                        __func__, soft_fit.reason.c_str());

                const int total_layers = (int)(hp_ngl + 1);
                static std::vector<std::string> pattern_strings;
                pattern_strings.clear();
                pattern_strings.reserve(total_layers);

                // Per-layer routed-expert bytes from tensor metadata. Evicting
                // layers in ascending footprint order makes the search minimize
                // the bytes evicted, not just the number of prefix layers.
                std::vector<int64_t> layer_bytes(total_layers, 0);
                for (const llama_moe_tensor_info & tensor : moe_tensors) {
                    if (tensor.layer >= 0 && tensor.layer < total_layers &&
                        tensor.n_expert > 0 && tensor.expert_size > 0 &&
                        (uint64_t)tensor.n_expert <= (uint64_t)(INT64_MAX / (int64_t)tensor.expert_size)) {
                        layer_bytes[tensor.layer] +=
                            (int64_t)tensor.n_expert * (int64_t)tensor.expert_size;
                    }
                }
                std::vector<int> order(total_layers);
                for (int i = 0; i < total_layers; i++) {
                    order[i] = i;
                }
                const bool keep_draft = keep_draft_layers(draft_expert_bytes());
                const auto is_draft = [&](int il) { return keep_draft && il >= (int) n_layer_main && il < (int) hp_ngl; };
                std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
                    if (is_draft(a) != is_draft(b)) {
                        return is_draft(b); // #308: the model's own draft layer goes last
                    }
                    return layer_bytes[a] != layer_bytes[b]
                        ? layer_bytes[a] < layer_bytes[b] : a < b;
                });

                int lo = 0, hi = total_layers;
                int best_n_evict = -1;
                int64_t best_evicted_bytes = 0;
                dmds_t best_memory;
                common_moe_cache_fit_result best_cache_fit;

                while (lo <= hi) {
                    const int mid = lo + (hi - lo) / 2;

                    // Build candidate: all layers on main GPU, the 'mid'
                    // smallest-footprint layers' experts moved to CPU
                    std::vector<float> candidate_split(llama_max_devices(), 0.0f);
                    std::vector<llama_model_tensor_buft_override> candidate_overrides(ntbo, {nullptr, nullptr});
                    llama_model_params candidate = *mparams;

                    candidate.n_gpu_layers = 0;
                    for (size_t id = 0; id < nd; id++) {
                        if ((uint64_t)candidate.n_gpu_layers + cache_layers[id] > INT32_MAX) break;
                        candidate.n_gpu_layers += cache_layers[id];
                        if (nd > 1) candidate_split[id] = (float)cache_layers[id];
                    }
                    candidate.tensor_split = candidate_split.data();

                    // Per-layer overrides: evict the chosen layers' experts to CPU
                    const char * soft_exps_regex = offload_hot_exps
                        ? "\\.ffn_(up|down|gate|gate_up)_(ch|)exps(_hot|_cold|_b[0-7])?\\."
                        : LLM_FFN_EXPS_REGEX;
                    pattern_strings.clear();
                    int n_overrides = 0;
                    for (int i = 0; i < mid && n_overrides < (int)ntbo - 1; i++) {
                        pattern_strings.push_back(llm_ffn_block_regex(order[i], soft_exps_regex));
                        candidate_overrides[n_overrides++] = {pattern_strings.back().c_str(), ggml_backend_cpu_buffer_type()};
                    }
                    candidate_overrides[n_overrides] = {nullptr, nullptr};
                    candidate.tensor_buft_overrides = candidate_overrides.data();
                    candidate.use_extra_bufts = false;

                    // Evaluate memory and cache for this candidate
                    llama_context_params cparams_cand = *cparams;
                    apply_inkling_op_offload(candidate, cparams_cand);
                    std::vector<ggml_backend_dev_t> candidate_devs;
                    uint32_t c_ngl = 0, c_nsk = 0, c_nct = 0, c_nex = 0;
                    dmds_t candidate_memory = common_get_device_memory_data_impl(
                            paths_model, &candidate, &cparams_cand, candidate_devs,
                            c_ngl, c_nsk, c_nct, c_nex, log_level);

                    bool candidate_valid = (candidate_devs == devs && candidate_memory.size() == nd + 1);
                    if (candidate_valid) {
                        for (size_t id = 0; id < nd; id++) {
                            if (candidate_memory[id].mb.total() > INT64_MAX ||
                                candidate_memory[id].free - (int64_t)candidate_memory[id].mb.total() < margins[id]) {
                                candidate_valid = false;
                                break;
                            }
                        }
                    }

                    if (candidate_valid) {
                        common_moe_cache_fit_result cf = common_moe_cache_evaluate_fit(
                                moe_cache, moe_tensors, devs, candidate_memory, margins);
                        if (cf.feasible) {
                            best_n_evict = mid;
                            best_evicted_bytes = 0;
                            for (int i = 0; i < mid; i++) {
                                best_evicted_bytes += layer_bytes[order[i]];
                            }
                            best_memory = std::move(candidate_memory);
                            best_cache_fit = cf;
                            hi = mid - 1;  // Try fewer evictions
                        } else {
                            lo = mid + 1;  // Need more evictions
                        }
                    } else {
                        lo = mid + 1;
                    }
                }

                if (best_n_evict >= 0) {
                    // Apply the best placement with minimal expert eviction
                    std::fill(tensor_split, tensor_split + llama_max_devices(), 0.0f);
                    mparams->n_gpu_layers = 0;
                    for (size_t id = 0; id < nd; id++) {
                        mparams->n_gpu_layers += cache_layers[id];
                        if (nd > 1) tensor_split[id] = (float)cache_layers[id];
                    }
                    mparams->tensor_split = tensor_split;

                    // Generate final per-layer overrides
                    const char * soft_exps_regex_final = offload_hot_exps
                        ? "\\.ffn_(up|down|gate|gate_up)_(ch|)exps(_hot|_cold|_b[0-7])?\\."
                        : LLM_FFN_EXPS_REGEX;
                    pattern_strings.clear();
                    int n_overrides = 0;
                    for (int i = 0; i < best_n_evict && n_overrides < (int)ntbo - 1; i++) {
                        pattern_strings.push_back(llm_ffn_block_regex(order[i], soft_exps_regex_final));
                        tensor_buft_overrides[n_overrides++] = {pattern_strings.back().c_str(), ggml_backend_cpu_buffer_type()};
                    }
                    tensor_buft_overrides[n_overrides] = {nullptr, nullptr};
                    mparams->tensor_buft_overrides = tensor_buft_overrides;
                    mparams->use_extra_bufts = false;
                    moe_cache->fit_selected = true;
                    apply_inkling_op_offload(*mparams, *cparams);

                    const int n_kept = total_layers - best_n_evict;
                    const double coverage = best_cache_fit.expert_bytes > 0
                        ? 100.0 * (double)std::min(best_cache_fit.cache_bytes, best_cache_fit.expert_bytes) /
                            (double)best_cache_fit.expert_bytes
                        : 0.0;
                    const int64_t kept_bytes = best_cache_fit.expert_bytes > (size_t)best_evicted_bytes
                        ? (int64_t)best_cache_fit.expert_bytes - best_evicted_bytes : 0;
                    LOG_INF("%s: MoE cache soft mode selected partial-eviction placement: %d/%d layers keep experts GPU-resident, "
                            "%" PRId64 " MiB of %" PRId64 " MiB routed expert bytes evicted (%" PRId64 " MiB kept), "
                            "%" PRId64 " MiB projected cache capacity (up to %.1f%% coverage)\n",
                            __func__, n_kept, total_layers,
                            (int64_t)(best_evicted_bytes / MiB), (int64_t)(best_cache_fit.expert_bytes / MiB),
                            (int64_t)(kept_bytes / MiB),
                            (int64_t)(best_cache_fit.cache_bytes / MiB), coverage);
                    for (const common_moe_cache_fit_device & device : best_cache_fit.devices) {
                        LOG_INF("%s: MoE cache fit CUDA%d leaves %" PRId64 " MiB after reserve; minimum complete pool set is %" PRId64 " MiB\n",
                                __func__, device.physical_device, (int64_t)(device.cache_bytes / MiB),
                                (int64_t)(best_cache_fit.minimum_device_bytes / MiB));
                    }
                    verify_final_fit();
                    return;
                }
                LOG_INF("%s: MoE cache soft mode kept stock placement (partial eviction could not fit cache pools)\n",
                        __func__);
            } else {
                LOG_INF("%s: MoE cache soft mode kept stock placement (spare-VRAM insufficient): %s\n",
                        __func__, soft_fit.reason.c_str());
            }
        } else if (!cache_candidate_valid) {
            LOG_INF("%s: MoE cache fit kept stock placement because canonical dense weights do not meet the fit targets\n", __func__);
        } else {
            common_moe_cache_fit_result cache_fit = common_moe_cache_evaluate_fit(
                    moe_cache, moe_tensors, devs, cache_memory, margins);
            if (cache_fit.feasible) {
                set_cache_layer_split(cache_layers, *mparams, tensor_split, tensor_buft_overrides);
                moe_cache->fit_selected = true;
                apply_inkling_op_offload(*mparams, *cparams);
                if (!moe_cache->mode_explicit && moe_cache->mode == COMMON_MOE_CACHE_MODE_AUTO) {
                    moe_cache->mode = COMMON_MOE_CACHE_MODE_ON;
                }
                if (cparams) {
                    cparams->moe_cache_mode = moe_cache->mode == COMMON_MOE_CACHE_MODE_OFF
                        ? LLAMA_MOE_CACHE_MODE_OFF
                        : LLAMA_MOE_CACHE_MODE_ON;
                }
                bool has_slow_cpu_experts = false;
                for (const llama_moe_tensor_info & t : moe_tensors) {
                    const ggml_type ty = t.type;
                    const bool fast = ty == GGML_TYPE_F32 || ty == GGML_TYPE_F16 || ty == GGML_TYPE_BF16 ||
                        (ty >= GGML_TYPE_Q4_0 && ty <= GGML_TYPE_MXFP4) ||
                        ty == GGML_TYPE_NVFP4 || ty == GGML_TYPE_Q1_0 || ty == GGML_TYPE_Q2_0 ||
                        ty == GGML_TYPE_F8_E4M3 || ggml_is_aif25_v3(ty);
                    if (!fast) {
                        has_slow_cpu_experts = true;
                        break;
                    }
                }
                if (has_slow_cpu_experts && std::getenv("GGML_MOE_CPU_SPLIT") == nullptr) {
                    common_set_env("GGML_MOE_CPU_SPLIT", "0");
                }

                const double coverage = cache_fit.expert_bytes > 0
                    ? 100.0 * (double)std::min(cache_fit.cache_bytes, cache_fit.expert_bytes) /
                        (double)cache_fit.expert_bytes
                    : 0.0;
                LOG_INF("%s: MoE cache fit selected %s dense placement with %" PRId64 " MiB projected cache capacity for %" PRId64 " MiB of routed expert weights (up to %.1f%% coverage)\n",
                        __func__, cache_candidate_balanced ? "balanced multi-GPU" : (cache_candidate_main ? "main-device" : "packed"),
                        (int64_t)(cache_fit.cache_bytes / MiB), (int64_t)(cache_fit.expert_bytes / MiB), coverage);
                for (const common_moe_cache_fit_device & device : cache_fit.devices) {
                    LOG_INF("%s: MoE cache fit CUDA%d leaves %" PRId64 " MiB after reserve; minimum complete pool set is %" PRId64 " MiB\n",
                            __func__, device.physical_device, (int64_t)(device.cache_bytes / MiB),
                            (int64_t)(cache_fit.minimum_device_bytes / MiB));
                }
                verify_final_fit();
                return;
            }
            LOG_INF("%s: MoE cache fit kept stock placement: %s\n", __func__, cache_fit.reason.c_str());
        }
    }

    set_ngl_tensor_split_tbo(ngl_per_device, overflow_bufts, *mparams);
    apply_inkling_op_offload(*mparams, *cparams);
    verify_final_fit();
}

// fork (ELASTICMEM): remember pre-first-fit user values of LLAMA_ELASTIC_KV_MU_PCT and LLAMA_ELASTIC_KV_KEEP_MIB
// so a later fit in the same process (model reload / draft ladder) starts from the user's setting (or 80% default),
// never from an earlier fit's stepped value, and propagates the fit's reserve margin to runtime KV mapping.
static bool        g_elastic_fit_env_inited = false;
static std::string g_elastic_mu_pct_user;
static std::string g_elastic_mu_pct_written;
static std::string g_elastic_keep_mib_user;
static std::string g_elastic_keep_mib_written;

void common_fit_set_elastic_keep_mib(const std::string & value) {
    common_set_env("LLAMA_ELASTIC_KV_KEEP_MIB", value);
    if (g_elastic_fit_env_inited) {
        g_elastic_keep_mib_written = value;
    }
}

common_fit_moe_probe common_fit_moe_partial_probe_mode(bool explicit_auto, bool slow_cpu_experts, bool cache_available, bool ctx_auto) {
    if (explicit_auto || !slow_cpu_experts || !cache_available) {
        return COMMON_FIT_MOE_PROBE_PREFIX;
    }
    // an explicit -c is never reduced, so the arena placement behind the cache stays as it was
    return ctx_auto ? COMMON_FIT_MOE_PROBE_ALL_HOST : COMMON_FIT_MOE_PROBE_NONE;
}

common_fit_moe_partial_choice common_fit_moe_partial_cache(uint32_t n_host, uint32_t n_layers, bool explicit_auto) {
    return explicit_auto || n_host < n_layers ? COMMON_FIT_MOE_PARTIAL_CACHE_OFF : COMMON_FIT_MOE_PARTIAL_CACHE_ON;
}

bool common_fit_users_cache_over_resident(bool ctx_left_to_fit, bool explicit_auto, uint32_t n_host, uint32_t n_layers) {
    return ctx_left_to_fit && !explicit_auto && n_host < n_layers && uint64_t(n_host) * 2 > n_layers;
}

size_t common_fit_users_cache_bytes(const common_fit_users_meas & m) {
    constexpr double MiB = 1024.0 * 1024.0;
    // the context's own formula (llama-context.cpp, one GPU): free memory less its reserve, and never more than what the fit's
    // compute buffer and margin leave. Its extra reserves for single architectures and KV tiers are not known here
    llama_moe_reserve::input in;
    in.n_ctx               = m.n_ctx;
    in.ub_for_reserve      = std::max<uint32_t>(512, m.n_ubatch);
    in.fit_margin_free_mib = double(m.margin) / MiB;
    in.extra               = double(m.drafter) / MiB;
    const int64_t by_formula = m.left + int64_t(m.compute) - int64_t(llama_moe_reserve::compute(in).reserve * MiB);
    const int64_t by_fit     = m.left - int64_t(m.margin + m.drafter);
    const int64_t all        = int64_t(m.host_experts) + int64_t(64 * MiB);
    return size_t(std::max<int64_t>(0, std::min(std::min(by_formula, by_fit), all)));
}

common_fit_users_meas common_fit_users_decide(const common_fit_users_opt & opt,
        const std::function<common_fit_users_meas(uint32_t ctx_try, bool rule)> & fit, std::string & refusal_note) {
    constexpr size_t MiB = 1024 * 1024;
    common_fit_users_meas m;
    uint32_t ctx_try    = 0;     // 0: the first, ordinary attempt
    bool     have_first = false; // a fit that stays within the card: a later attempt that fails goes back to it
    uint32_t first_try  = 0;
    bool     raise_done = false;
    int32_t  under_ngl  = -1;    // layers on the card before the floor attempt
    const bool may_move = opt.ctx_auto && opt.reducible;
    bool       went_back = false; // a later attempt failed: the first result stands, nothing else is tried
    const auto go_back = [&](const char * why) {
        LOG_WRN("%s: %s: back to the first fit\n", "common_fit_params", why);
        refusal_note.clear();
        went_back = true;
        ctx_try   = first_try;
        m = fit(first_try, false);
    };
    for (int attempt = 0; ; ++attempt) {
        try {
            m = fit(ctx_try, false);
        } catch (const std::exception & e) {
            if (!have_first) {
                throw;
            }
            go_back(e.what());
            break;
        }
        const uint32_t step = 256u * std::max<uint32_t>(1, m.n_users);
        if (m.cpu_unsupported) {
            if (have_first) {
                go_back("layers the CPU cannot run would stay on it");
                break;
            }
            ctx_try = m.n_ctx / 8 * 7 / step * step;
            if (!opt.ctx_auto || attempt >= 6 || ctx_try == 0 || ctx_try < opt.n_ctx_min) {
                throw std::runtime_error("the fit leaves layers on the CPU that hold weights the CPU cannot run; lower -c/--ctx-size");
            }
            LOG_INF("%s: layers would stay on the CPU with weights it cannot run: fitting again at ctx %" PRIu32 "\n", "common_fit_params", ctx_try);
            continue;
        }
        if (!have_first && m.left >= 0) {
            have_first = true;
            first_try  = ctx_try;
        }
        // LLAMA_FIT_USERS_CACHE_FIRST=1 (off until tested): above the floor the memory goes to the experts first
        if (opt.cache_first && may_move && !raise_done && m.n_users > 1 && m.experts_in_host && m.n_ctx > m.floor) {
            LOG_INF("%s: %" PRIu32 " users, experts in host memory: %" PRIu32 " tokens in all instead of %" PRIu32
                    ", the rest goes to the experts\n", "common_fit_params", m.n_users, m.floor, m.n_ctx);
            raise_done = true;
            ctx_try    = m.floor;
            continue;
        }
        // several users: the prompt buffer grows with their total context and can take what the automatic expert cache
        // counts on. One user is left as it was.
        if (m.n_users <= 1 || !m.cache_path || !may_move) {
            break;
        }
        // without -c: the context goes down until compute + margin + drafter + a cache of the minimum (or all host experts) fit
        const int64_t short_by = int64_t(m.margin + m.drafter + std::min<size_t>(COMMON_FIT_USERS_CACHE_MIN, m.host_experts)) - m.left;
        const std::string refusal = string_format("%u users do not fit at %u tokens in all; start with -np 1, "
                "or set a smaller context yourself (-c %u -np %u)", m.n_users, m.floor, 8192u * m.n_users, m.n_users);
        // small card, KV on the card, a floor the experts make room for: they leave it, never the context. Otherwise the floor is
        // kept only if no more layers leave than before (else one user would not reach it either)
        const bool keeps_floor = m.gpu_total_mib > 0 && m.gpu_total_mib < 15616 && m.kv_on_card && m.floor_holds;
        if (under_ngl >= 0 && !keeps_floor && m.ngl < under_ngl) {
            go_back("the floor would move more layers off the card");
            break;
        }
        if (!raise_done && m.n_ctx < m.floor) {
            LOG_INF("%s: %" PRIu32 " users: the fit went down to %" PRIu32 " tokens in all: fitting again at %" PRIu32
                    " (-c sets it)\n", "common_fit_params", m.n_users, m.n_ctx, m.floor);
            under_ngl    = m.ngl;
            ctx_try      = m.floor;
            raise_done   = true;
            refusal_note = refusal;
            continue;
        }
        if (short_by <= 0) {
            break;
        }
        if (m.left < 0 && m.n_ctx <= m.floor) {
            if (have_first) {
                go_back("no room for the users at the floor");
                break;
            }
            throw std::runtime_error(refusal);
        }
        if (attempt >= 6 || m.n_ctx <= m.floor) {
            LOG_WRN("%s: %" PRIu32 " users: %zu MiB short for the expert cache at ctx %" PRIu32 "; expect slow decode "
                    "(fewer users with -np)\n", "common_fit_params", m.n_users, size_t(short_by) / MiB, m.n_ctx);
            break;
        }
        ctx_try = short_by >= int64_t(m.compute) ? m.floor :
            std::max(m.floor, uint32_t(double(m.n_ctx) * double(int64_t(m.compute) - short_by) / double(m.compute)) / step * step);
        LOG_INF("%s: %" PRIu32 " users: the prompt buffer (%zu MiB) leaves no room for the expert cache: fitting again at ctx %"
                PRIu32 " (-c sets it)\n", "common_fit_params", m.n_users, m.compute / MiB, ctx_try);
        refusal_note = refusal;
    }

    // one user, small card, experts in host memory without a cache: a context above that of the card's class gives way, and the
    // experts go behind the cache. Taken only if no more layers leave the card for it
    if (opt.cache_ctx && !went_back && may_move && m.n_users <= 1 && !m.cpu_unsupported && m.left >= 0 && m.kv_on_card &&
            m.experts_in_host && !m.cache_path && m.cache_allowed && m.gpu_total_mib > 0 && m.gpu_total_mib < 23552) {
        const uint32_t most = std::max(common_fit_cells_ctx_min(m.gpu_total_mib, m.n_ctx_train, 256), opt.n_ctx_min);
        if (m.n_ctx > most) {
            const uint32_t was = m.n_ctx;
            try {
                const common_fit_users_meas t = fit(most, true);
                const bool cached = t.cache_path &&
                        common_fit_users_cache_bytes(t) >= std::min<size_t>(COMMON_FIT_USERS_CACHE_MIN, t.host_experts);
                if (!t.cpu_unsupported && t.left >= 0 && t.ngl >= m.ngl && (!t.experts_in_host || cached)) {
                    LOG_INF("%s: experts in host memory: context %" PRIu32 " (%" PRIu32 " without this) leaves room for the expert cache "
                            "(-c sets it, LLAMA_FIT_CACHE_CTX=0 = off)\n", "common_fit_params", t.n_ctx, was);
                    return t;
                }
                LOG_INF("%s: experts in host memory: no expert cache without moving layers at context %" PRIu32 ": the first fit stays\n",
                        "common_fit_params", t.n_ctx);
            } catch (const std::exception & e) {
                LOG_WRN("%s: %s\n", "common_fit_params", e.what());
            }
            return fit(ctx_try, false);
        }
    }

    // most expert layers in host memory without a cache: all of them behind it, but only if a cache of the minimum size then
    // results beside the context. The context goes down to the floor for that, never below; else the placement above stays
    if (went_back || !may_move || m.cpu_unsupported || !m.resident_majority || !m.cache_allowed || m.n_users <= 1 || m.left < 0 ||
            !opt.cache_ctx || m.gpu_total_mib >= 23552) {
        return m;
    }
    const uint32_t kept_try = ctx_try;
    const uint32_t floor    = m.floor;
    const uint32_t step     = 256u * m.n_users;
    uint32_t c = std::max(m.n_ctx, floor);
    for (int i = 0; i < 12; ++i) {
        common_fit_users_meas t;
        try {
            t = fit(c, true);
        } catch (const std::exception & e) {
            LOG_WRN("%s: %s\n", "common_fit_params", e.what());
            break;
        }
        const size_t want  = std::min<size_t>(COMMON_FIT_USERS_CACHE_MIN, t.host_experts);
        const size_t cache = t.all_behind ? common_fit_users_cache_bytes(t) : 0;
        if (!t.cpu_unsupported && t.all_behind && t.left >= 0 && cache >= want) {
            LOG_INF("%s: %" PRIu32 " users: all experts behind a cache of about %zu MiB at %" PRIu32 " tokens in all\n",
                    "common_fit_params", t.n_users, cache / MiB, t.n_ctx);
            return t;
        }
        if (c <= floor) {
            break;
        }
        // small steps first, so that little context is lost; then larger ones. The last try is the floor
        c = i >= 10 ? floor : std::max(floor, (i < 4 ? c / 8 * 7 : c / 4 * 3) / step * step);
    }
    LOG_WRN("%s: %" PRIu32 " users: no cache of %zu MiB beside the context even at %" PRIu32 " tokens: experts stay as placed\n",
            "common_fit_params", m.n_users, COMMON_FIT_USERS_CACHE_MIN / MiB, floor);
    return fit(kept_try, false);
}

common_fit_users_ctx_kind common_fit_users_ctx_rule(const common_fit_users_ctx_opt & opt) {
    if (!opt.enabled || opt.n_users <= 1 || opt.ctx_given || !opt.fit_on || opt.kv_unified) {
        return COMMON_FIT_USERS_CTX_AS_BEFORE;
    }
    if (opt.lsa_on || opt.sparse_arch) {
        // without the tier nothing takes what the card cannot hold
        return opt.tier_off ? COMMON_FIT_USERS_CTX_CARD : COMMON_FIT_USERS_CTX_SPARSE;
    }
    // a tier the user chose stays as chosen
    return opt.tier_chosen ? COMMON_FIT_USERS_CTX_AS_BEFORE : COMMON_FIT_USERS_CTX_CARD;
}

bool common_fit_kv_tier_off(int32_t mode, const std::string & env) {
    if (mode >= 0) {
        return mode == 2;
    }
    std::string e = env;
    for (char & c : e) {
        c = (char) std::tolower((unsigned char) c);
    }
    return e == "off" || e == "false" || e == "0";
}

uint32_t common_fit_users_ctx_least(common_fit_users_ctx_kind kind, size_t gpu_total_mib, uint32_t n_ctx_train, uint32_t n_ctx_min, uint32_t n_users) {
    const bool asked = n_ctx_min != 4096; // --fit-ctx was given
    if (kind == COMMON_FIT_USERS_CTX_SPARSE && !asked) {
        return 0;
    }
    if (asked || (gpu_total_mib > 0 && gpu_total_mib < 15616)) {
        return common_fit_users_ctx_floor(gpu_total_mib, n_ctx_train, n_ctx_min, n_users, false);
    }
    const uint32_t step = 256u * std::max<uint32_t>(1, n_users);
    const uint32_t n    = (32768 + step - 1) / step * step;
    return n_ctx_train > 0 && n > n_ctx_train ? std::max<uint32_t>(1, n_ctx_train / step) * step : n;
}

uint32_t common_fit_users_ctx_sparse_want(uint32_t n_users, uint32_t n_ctx_train, uint32_t floor) {
    const uint32_t step = 256u * std::max<uint32_t>(1, n_users);
    const uint32_t slot = n_ctx_train > 0 ? std::min(n_ctx_train, COMMON_FIT_USERS_CTX_SPARSE_SLOT) : COMMON_FIT_USERS_CTX_SPARSE_SLOT;
    return std::max(floor, std::max<uint32_t>(1, slot / 256) * step);
}

bool common_fit_lsa_on(const std::string & mode, bool map_readable) {
    if (mode == "quest" || mode == "lsa-quest") {
        return true;
    }
    return map_readable && (mode == "key" || mode == "lsa" || mode == "1" || mode == "pos" || mode == "lsa-pos" ||
        mode == "oracle" || mode == "lsa-oracle" || mode == "mass" || mode == "lsa-mass");
}

bool common_fit_sparse_arch(uint32_t indexer_top_k, uint32_t indexer_n_head, bool has_qsa_clock_pool) {
    return indexer_top_k > 0 || indexer_n_head > 0 || has_qsa_clock_pool;
}

bool common_fit_users_ctx_pick(common_fit_users_ctx_kind kind, uint32_t n_users, uint32_t n_ctx_train, uint32_t floor, uint32_t now,
        const std::function<uint32_t(uint32_t n_ctx, bool whole_cache)> & fit, bool experts_stay) {
    const uint32_t step = 256u * std::max<uint32_t>(1, n_users);
    if (kind == COMMON_FIT_USERS_CTX_SPARSE) {
        const uint32_t want = common_fit_users_ctx_sparse_want(n_users, n_ctx_train, floor);
        if (want == now) {
            return false;
        }
        if (fit(want, false) != 0) {
            return true;
        }
        const uint32_t less = COMMON_FIT_USERS_CTX_SPARSE_SLOT / 2 / 256 * step;
        // never under --fit-ctx, and no raise that ends under the first fit
        return experts_stay && less < want && less >= floor && (want < now || less > now) && fit(less, false) != 0;
    }
    if (kind != COMMON_FIT_USERS_CTX_CARD || now <= floor) {
        return false;
    }
    const auto holds = [&](uint32_t got) { return got >= floor && got <= now; };
    if (holds(fit(0, true))) {
        return true;
    }
    // the fit moved weights off the card rather than give up context: search for the context, with the placement kept
    if (!holds(fit(floor, true))) {
        return holds(fit(floor, false)); // not even the floor: the tiered cache takes the rest
    }
    uint32_t lo = floor, hi = now;
    bool last_ok = true;
    for (int i = 0; i < 3; ++i) {
        const uint32_t mid = (lo + (hi - lo) / 2) / step * step;
        if (mid <= lo) {
            break;
        }
        last_ok = holds(fit(mid, true));
        (last_ok ? lo : hi) = mid;
    }
    return last_ok || holds(fit(lo, true));
}

const char * common_fit_load_refusal(bool fit_ok, uint32_t n_users, const std::vector<std::string> & errors) {
    // one user loads as before, whatever the fits said
    if (fit_ok || n_users <= 1) {
        return nullptr;
    }
    for (const std::string & err : errors) {
        if (err.find("weights the CPU cannot run") != std::string::npos) {
            return "the model does not fit on the card with these settings, not loading it; start with -np 1, or a smaller context (-c)";
        }
        if (err.find("users do not fit at") != std::string::npos) {
            return err.c_str();
        }
    }
    return nullptr;
}

std::vector<uint32_t> common_fit_moe_room_rows(const char * room_env, const char * fit_rows_env, uint32_t n_ubatch, bool legacy) {
    std::vector<uint32_t> rows;
    const long most = fit_rows_env && *fit_rows_env ? 0 : room_env && *room_env ? std::strtol(room_env, nullptr, 10) : legacy ? 0 : 4096;
    for (uint32_t r = 4096; r > 512; r /= 2) {
        if (most >= long(r) && n_ubatch >= r) {
            rows.push_back(r);
        }
    }
    rows.push_back(0);
    return rows;
}

std::vector<common_fit_moe_try> common_fit_moe_tries(const std::vector<uint32_t> & room_rows, const char * ctx_env, bool legacy) {
    std::vector<common_fit_moe_try> tries;
    if (ctx_env && *ctx_env ? std::atoi(ctx_env) != 0 : !legacy) {
        for (const uint32_t room : room_rows) {
            tries.push_back({room, true});
        }
    }
    for (const uint32_t room : room_rows) {
        tries.push_back({room, false});
    }
    return tries;
}

size_t common_fit_moe_need(size_t margin, size_t kv_growth, size_t spill_line, bool full_ctx) {
    if (!full_ctx || kv_growth == 0) {
        return margin;
    }
    const size_t base = std::max(margin, spill_line);
    return kv_growth > SIZE_MAX - base ? SIZE_MAX : base + kv_growth;
}

common_fit_moe_pick common_fit_moe_pick_prefix(const std::vector<common_fit_moe_try> & tries, size_t first, size_t last,
        const std::function<void(const common_fit_moe_try &)> & begin,
        const std::function<common_fit_moe_probe_result(const common_fit_moe_try &, size_t)> & probe,
        const std::function<bool(const common_fit_moe_try &, size_t)> & accept) {
    for (const auto & rule : tries) {
        begin(rule);
        size_t lo = first, hi = last, best = 0;
        bool measured = true;
        while (lo <= hi) {
            const size_t mid = lo + (hi - lo) / 2;
            const auto result = probe(rule, mid);
            if (result == COMMON_FIT_MOE_STOP) {
                measured = false;
                break;
            }
            if (result == COMMON_FIT_MOE_FITS) {
                best = mid;
                hi   = mid - 1;
            } else {
                lo = mid + 1;
            }
        }
        if (measured && best > 0 && ((rule.room_rows == 0 && !rule.full_ctx) || accept(rule, best))) {
            return {best, rule};
        }
    }
    return {};
}

void common_fit_set_draft_may_leave(bool may_leave) {
    g_fit_draft_may_leave = may_leave;
}

bool common_fit_draft_needs_host() {
    return g_fit_draft_needs_host;
}

uint64_t common_fit_moe_draft_expert_bytes(const std::vector<llama_moe_tensor_info> & moe_tensors, uint32_t n_layer_main, uint32_t n_layer) {
    uint64_t res = 0;
    for (const auto & t : moe_tensors) {
        if (t.layer >= 0 && (uint32_t) t.layer >= n_layer_main && (uint32_t) t.layer < n_layer) {
            res += (uint64_t) t.n_expert * t.expert_size;
        }
    }
    return res;
}

bool common_fit_moe_keep_draft_layers(bool load_mtp, int compact_draft_moe_mode, uint64_t draft_expert_bytes, const char * keep_env, const char * shared_env) {
    const bool compact_host = compact_draft_moe_mode == 1 || compact_draft_moe_mode == 5; // the compact drafter wants its experts in host RAM
    return load_mtp && !compact_host &&
        (keep_env && *keep_env ? std::atoi(keep_env) != 0 : draft_expert_bytes <= COMMON_FIT_DRAFT_KEEP_MAX_BYTES) &&
        (!shared_env || std::strcmp(shared_env, "1") != 0);
}

uint32_t common_fit_moe_main_layers(const std::vector<uint32_t> & expert_layers, uint32_t n_layer_main, bool keep_draft) {
    const size_t n_main = std::lower_bound(expert_layers.begin(), expert_layers.end(), n_layer_main) - expert_layers.begin();
    return uint32_t(keep_draft && n_main > 0 ? n_main : expert_layers.size());
}

void common_fit_moe_placement::log() const {
    if (n_cpu_moe > 0) {
        LOG_INF("MoE placement: partial: experts of %" PRIu32 " of %" PRIu32 " layers in host RAM, %" PRIu32 " resident (%zu MiB left)%s\n",
                n_host, n_layers, n_layers - n_host, free_bytes >> 20,
                kept_default_ctx ? ". Spilled experts first to keep the default context" : "");
        if (room_rows > 0) {
            LOG_INF("MoE placement: room kept for prompt batches of %" PRIu32 " rows (LLAMA_MOEPLACE_UB=0 turns this off)\n", room_rows);
        }
        if (full_ctx) {
            LOG_INF("MoE placement: the whole context has room on the GPU (LLAMA_MOEPLACE_CTX=0 turns this off)\n");
        }
    }
    if (draft_in_host) {
        LOG_WRN("MoE placement: the model's own draft layer is in host RAM too, there is not enough free GPU memory for it at this context: "
                "drafting is slower. More free GPU memory, a smaller -c or fewer users (-np) can put it back on the GPU\n");
    }
    if (draft_host_by_size > 0) {
        LOG_INF("MoE placement: the model's own draft layer is in host RAM too, its experts are large (%" PRIu64 " MiB) and the expert cache gets the room "
                "(LLAMA_MTP_KEEP_GPU=1 keeps them on the GPU)\n", draft_host_by_size >> 20);
    }
}

static thread_local std::string g_fit_last_error;

uint32_t common_fit_users_ctx_floor(size_t gpu_total_mib, uint32_t n_ctx_train, uint32_t n_ctx_min, uint32_t n_slots, bool kv_unified) {
    const uint32_t step = 256u * std::max<uint32_t>(1, n_slots);
    if (n_ctx_min != 4096) { // --fit-ctx was given (4096 is its default): it is followed, per slot where each slot has its own KV
        const uint64_t n = uint64_t(n_ctx_min) * (kv_unified ? 1u : std::max<uint32_t>(1, n_slots));
        return (uint32_t) std::min<uint64_t>((n + step - 1) / step * step, UINT32_MAX / step * step);
    }
    return common_fit_cells_ctx_min(gpu_total_mib, n_ctx_train, step);
}

common_fit_kept_state::common_fit_kept_state() :
        pct_user(g_elastic_mu_pct_user), pct_written(g_elastic_mu_pct_written),
        keep_user(g_elastic_keep_mib_user), keep_written(g_elastic_keep_mib_written),
        last_error(g_fit_last_error), nextn_layers(g_fit_nextn_layers.load()), moe_keep_free(llama_moe_cache_get_auto_keep_free()) {
    std::lock_guard<std::mutex> lk(g_fit_slow_mu);
    slow_warning = g_fit_slow_warning;
    slow_last    = g_fit_slow_last;
}

common_fit_kept_state::~common_fit_kept_state() {
    g_elastic_mu_pct_user      = pct_user;
    g_elastic_mu_pct_written   = pct_written;
    g_elastic_keep_mib_user    = keep_user;
    g_elastic_keep_mib_written = keep_written;
    g_fit_last_error           = last_error;
    g_fit_nextn_layers.store(nextn_layers);
    llama_moe_cache_set_auto_keep_free(moe_keep_free);
    std::lock_guard<std::mutex> lk(g_fit_slow_mu);
    g_fit_slow_warning = slow_warning;
    g_fit_slow_last    = slow_last;
}

const char * common_fit_last_error() {
    return g_fit_last_error.c_str();
}

uint32_t common_fit_swa_ubatch(uint32_t ub_max, int64_t layers_max, const std::function<int64_t(uint32_t)> & layers_at) {
    if (ub_max <= 512) {
        return ub_max;
    }
    const int64_t floor_layers = layers_at(512);
    if (floor_layers <= layers_max) {
        return ub_max;
    }
    for (uint32_t ub = ub_max / 2; ub > 512; ub /= 2) {
        if (layers_at(ub) >= floor_layers) {
            return ub;
        }
    }
    return 512;
}

bool common_fit_swa_keep_ubatch(uint32_t n_slots, uint32_t ctx_high, uint32_t ctx_low, uint32_t ctx_full, bool shared) {
    if (ctx_high >= ctx_low) {
        return true;
    }
    if (uint64_t(ctx_high)*4 <= uint64_t(ctx_low)*3) {
        return false;
    }
    if (shared) {
        return true;
    }
    // the memory of n slots split over n + 1 gives each at most n/(n + 1) of the context, unless the model's limit cut it
    return ctx_low < ctx_full && uint64_t(ctx_high)*(uint64_t(n_slots) + 1) >= uint64_t(ctx_low)*n_slots;
}

enum common_params_fit_status common_fit_params(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams,
        float * tensor_split,
        llama_model_tensor_buft_override * tensor_buft_overrides,
        common_moe_cache_params * moe_cache,
        const size_t * margins,
        uint32_t n_ctx_min,
        const common_fit_extra_model * extra,
        ggml_log_level log_level, bool * margins_verified, uint32_t n_ctx_preset_max, bool preset_total_margin,
        size_t * verified_free_min, size_t * extra_device_bytes, bool allow_kv_share_stepdown, common_fit_moe_mode moe_mode,
        common_fit_moe_placement * moe_placement, bool kv_gpu_tokens_explicit, bool op_offload_explicit,
        size_t * verified_full_kv_past_margin,
        std::vector<std::pair<std::string, size_t>> * extra_device_bytes_by_name) {
    const int64_t t0_us = llama_time_us();
    // what a fit reports: nothing of an earlier one may stay
    const auto clear_outputs = [&] {
        llama_kv_tier_set_compute(0);
        if (margins_verified) {
            *margins_verified = false;
        }
        if (extra_device_bytes) {
            *extra_device_bytes = 0;
        }
        if (extra_device_bytes_by_name) {
            extra_device_bytes_by_name->clear();
        }
        if (verified_free_min) {
            *verified_free_min = 0;
        }
        if (verified_full_kv_past_margin) {
            *verified_full_kv_past_margin = 0;
        }
    };
    clear_outputs();
    if (cparams->ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
        llama_moe_cache_set_auto_keep_free(0);
    }
    const std::string cur_pct_env  = common_get_env("LLAMA_ELASTIC_KV_MU_PCT");
    const std::string cur_keep_env = common_get_env("LLAMA_ELASTIC_KV_KEEP_MIB");
    if (!g_elastic_fit_env_inited) {
        g_elastic_mu_pct_user      = cur_pct_env;
        g_elastic_mu_pct_written   = cur_pct_env;
        g_elastic_keep_mib_user    = cur_keep_env;
        g_elastic_keep_mib_written = cur_keep_env;
        g_elastic_fit_env_inited   = true;
    } else {
        if (cur_pct_env != g_elastic_mu_pct_written) {
            g_elastic_mu_pct_user = cur_pct_env;
        }
        if (cur_keep_env != g_elastic_keep_mib_written) {
            g_elastic_keep_mib_user = cur_keep_env;
        }
    }
    common_set_env("LLAMA_ELASTIC_KV_MU_PCT", g_elastic_mu_pct_user);
    g_elastic_mu_pct_written = g_elastic_mu_pct_user;
    common_set_env("LLAMA_ELASTIC_KV_KEEP_MIB", g_elastic_keep_mib_user);
    g_elastic_keep_mib_written = g_elastic_keep_mib_user;
    size_t fit_keep_bytes = SIZE_MAX;
    std::string users_refusal; // set while another context for several users is being tried
    common_fit_moe_placement placement;
    common_params_fit_status status = COMMON_PARAMS_FIT_STATUS_SUCCESS;
    // the environment as this call found it: a fit sets variables for its own placement (LLAMA_MOE_ARENA, the KV pool share), which
    // every later fit and every failed call must not see. The values of the last fit stay with its placement
    struct fit_env_scope {
        common_fit_env_snapshot snap;
        bool keep = false;
        fit_env_scope() { snap.save(); }
        ~fit_env_scope() {
            if (!keep) {
                snap.restore();
            }
        }
    } env_scope;
    g_fit_last_error.clear();
    try {
        const llama_model_params   mparams_in   = *mparams;
        const llama_context_params cparams_in   = *cparams;
        const common_moe_cache_params moe_cache_in = moe_cache ? *moe_cache : common_moe_cache_params{};
        const bool     ctx_auto = cparams_in.n_ctx == 0 || n_ctx_preset_max != 0;
        // the caller's buffers, which a fit writes into: --tensor-split, and -ot, --cpu-moe or --n-cpu-moe
        std::vector<float> split_in;
        if (tensor_split) {
            split_in.assign(tensor_split, tensor_split + llama_max_devices());
        }
        std::vector<llama_model_tensor_buft_override> tbo_in;
        if (tensor_buft_overrides) {
            tbo_in.assign(tensor_buft_overrides, tensor_buft_overrides + llama_max_tensor_buft_overrides());
        }
        const auto start_over = [&](uint32_t n_ctx) {
            *mparams = mparams_in;
            *cparams = cparams_in;
            cparams->n_ctx = n_ctx;
            if (moe_cache) {
                *moe_cache = moe_cache_in;
            }
            if (tensor_split) {
                std::copy(split_in.begin(), split_in.end(), tensor_split);
            }
            if (tensor_buft_overrides) {
                std::copy(tbo_in.begin(), tbo_in.end(), tensor_buft_overrides);
            }
        };
        bool first_call = true;
        common_gguf_info info;
        bool info_read = false;
        // one fit at ctx_try (0 = as asked) and what it gives
        const auto fit_once = [&](uint32_t ctx_try, bool rule) {
            if (!first_call) {
                llama_moe_cache_set_auto_keep_free(0);
                placement = {};
                env_scope.snap.restore();
                clear_outputs();
                fit_keep_bytes = SIZE_MAX;
                start_over(ctx_try ? ctx_try : cparams_in.n_ctx);
            }
            first_call = false;
            common_params_fit_impl(paths_model, mparams, cparams, tensor_split, tensor_buft_overrides, moe_cache, margins, n_ctx_min, extra, log_level, margins_verified, ctx_try ? 0 : n_ctx_preset_max, preset_total_margin, verified_free_min, extra_device_bytes, allow_kv_share_stepdown, &fit_keep_bytes, moe_mode, placement, kv_gpu_tokens_explicit, op_offload_explicit, verified_full_kv_past_margin, extra_device_bytes_by_name,
                    // no context from the user or a preset; a later attempt at another context is still such a start
                    cparams_in.n_ctx == 0 && n_ctx_preset_max == 0 && n_ctx_min != UINT32_MAX, rule);
            common_fit_users_meas m;
            // the fit may leave layers on the CPU; a model with weights the CPU cannot run must get a smaller context instead
            fit_take_cpu_unsupported();
            std::vector<ggml_backend_dev_t> devs;
            uint32_t hp_ngl = 0, hp_nsk = 0, hp_nct = 0, hp_nex = 0;
            size_t host_expert_bytes = 0;
            const auto memory = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex,
                    log_level, nullptr, nullptr, true, &host_expert_bytes);
            m.cpu_unsupported = fit_take_cpu_unsupported();
            m.n_ctx   = cparams->n_ctx;
            m.n_users = cparams->n_seq_max;
            if (m.cpu_unsupported || cparams->ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
                    devs.size() != 1 || mparams->split_mode == LLAMA_SPLIT_MODE_TENSOR) {
                return m;
            }
            constexpr size_t MiB = 1024 * 1024;
            const char * cache_env   = std::getenv("LLAMA_MOE_CACHE_AUTO");
            const char * drafter_env = std::getenv("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB");
            const bool env_off = cache_env && std::strcmp(cache_env, "0") == 0;
            // layers on the card, -1 = all of them
            m.ngl             = mparams->n_gpu_layers < 0 ? (int32_t) hp_ngl + 1 : std::min(mparams->n_gpu_layers, (int32_t) hp_ngl + 1);
            m.experts_in_host = host_expert_bytes > 0;
            m.cache_path      = host_expert_bytes > 0 && cparams->moe_cache_size == 0 && cparams->moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF && !env_off;
            m.cache_allowed   = !env_off && cparams_in.moe_cache_size == 0 && cparams_in.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF &&
                    (!moe_cache || moe_cache_in.mode != COMMON_MOE_CACHE_MODE_OFF);
            m.resident_majority = placement.users_resident_majority;
            m.all_behind        = placement.users_all_host;
            m.kv_on_card        = cparams->offload_kqv;
            m.gpu_total_mib     = memory[0].total >> 20;
            m.n_ubatch          = cparams->n_ubatch;
            m.left              = int64_t(memory[0].free) - int64_t(memory[0].mb.total());
            m.margin            = fit_keep_bytes != SIZE_MAX ? fit_keep_bytes : margins ? margins[0] : 1024*MiB;
            m.compute           = memory[0].mb.compute;
            m.drafter           = size_t(std::max(0.0, drafter_env ? atof(drafter_env) : 0.0)) * MiB;
            m.host_experts      = host_expert_bytes;
            if (!info_read && !paths_model.empty()) {
                info = common_get_gguf_info(paths_model.front());
                info_read = true;
            }
            // never under the fixed contexts, as the total of all users; the expert cache gives way instead
            m.n_ctx_train = info.n_ctx_train;
            m.floor = common_fit_users_ctx_floor(m.gpu_total_mib, info.n_ctx_train, n_ctx_min, cparams->n_seq_max, cparams->kv_unified);
            // the small-card floor of this file's shapes (common_fit_ctx_floor): there the experts can give way
            m.floor_holds = common_fit_ctx_floor(info, cparams->sj_kvarn_bits_k == 4 && cparams->sj_kvarn_bits_v == 4, m.gpu_total_mib,
                    cparams->n_seq_max) >= std::min(m.floor, common_fit_cells_ctx_min(m.gpu_total_mib, info.n_ctx_train, 256u * cparams->n_seq_max));
            return m;
        };
        const char * first_env = std::getenv("LLAMA_FIT_USERS_CACHE_FIRST");
        common_fit_users_opt opt;
        opt.ctx_auto    = ctx_auto;
        opt.reducible   = n_ctx_preset_max == 0 && n_ctx_min != UINT32_MAX;
        opt.cache_first = first_env && std::strcmp(first_env, "1") == 0;
        opt.n_ctx_min   = n_ctx_min;
        // LLAMA_FIT_CACHE_CTX=0 (or LLAMA_DEFAULTS=legacy): no context or resident layer is given up for the expert cache
        const char * cache_ctx_env = std::getenv("LLAMA_FIT_CACHE_CTX");
        opt.cache_ctx   = cache_ctx_env && *cache_ctx_env ? std::strcmp(cache_ctx_env, "0") != 0 : !ggml_defaults_legacy();
        const common_fit_users_meas got = common_fit_users_decide(opt, fit_once, users_refusal);
        llama_moe_cache_set_auto_keep_free(got.cache_path && got.n_users > 1 ? got.compute + got.margin : 0);
        env_scope.keep = true;
        LOG_TRC("%s: successfully fit params to free device memory\n", __func__);
        if (ctx_auto && cparams->ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            if (cparams->n_seq_max > 1) {
                LOG_INF("%s: %" PRIu32 " tokens of context in all for %" PRIu32 " users\n", __func__, cparams->n_ctx, cparams->n_seq_max);
            } else {
                LOG_TRC("%s: %" PRIu32 " tokens of context in all for 1 user\n", __func__, cparams->n_ctx);
            }
        }
    } catch (const common_params_fit_no_room & e) {
        g_fit_last_error = e.what();
        if (!users_refusal.empty()) {
            LOG_ERR("%s: %s\n", __func__, users_refusal.c_str());
        }
        LOG_ERR("%s: no placement fits in device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_NO_ROOM;
    } catch (const common_params_fit_exception & e) {
        g_fit_last_error = e.what();
        LOG_WRN("%s: failed to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_FAILURE;
    } catch (const std::runtime_error & e) {
        g_fit_last_error = e.what();
        LOG_ERR("%s: encountered an error while trying to fit params to free device memory: %s\n", __func__, e.what());
        status = COMMON_PARAMS_FIT_STATUS_ERROR;
    }
    if (status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        common_set_env("LLAMA_ELASTIC_KV_MU_PCT", g_elastic_mu_pct_user);
        g_elastic_mu_pct_written = g_elastic_mu_pct_user;
        common_set_env("LLAMA_ELASTIC_KV_KEEP_MIB", g_elastic_keep_mib_user);
        g_elastic_keep_mib_written = g_elastic_keep_mib_user;
    } else {
        g_elastic_mu_pct_written = common_get_env("LLAMA_ELASTIC_KV_MU_PCT");
        const bool mu_on = llama_elastic_kv_mu_enabled();
        const uint32_t eff_n_par = cparams != nullptr ? (cparams->n_parallel > 0 ? cparams->n_parallel : cparams->n_seq_max) : 0;
        if (g_elastic_keep_mib_user.empty() && fit_keep_bytes != SIZE_MAX && margins != nullptr && mu_on && cparams != nullptr &&
                cparams->ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams->ctx_other == nullptr &&
                cparams->kv_unified && eff_n_par > 1 && cparams->sj_kvarn_bits_k > 0 && cparams->sj_kvarn_bits_v > 0) {
            // fork (ELASTICMEM): pass the fit's free target (preset free target when preset_total_margin is on), not the total-relative margin
            const size_t keep_mib = fit_keep_bytes == 0 ? 0 : (fit_keep_bytes + (size_t(1) << 20) - 1) >> 20;
            const std::string keep_str = std::to_string(keep_mib);
            common_set_env("LLAMA_ELASTIC_KV_KEEP_MIB", keep_str);
            g_elastic_keep_mib_written = keep_str;
        }
        if (fit_keep_bytes != SIZE_MAX && margins != nullptr && cparams != nullptr &&
                cparams->ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && cparams->ctx_other == nullptr) {
            const size_t keep_mib = fit_keep_bytes == 0 ? 0 : (fit_keep_bytes + (size_t(1) << 20) - 1) >> 20;
            cparams->fit_margin_free_mib = (uint32_t) std::min<size_t>(UINT32_MAX, keep_mib);
        }
    }
    if (extra_device_bytes && status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        *extra_device_bytes = 0;
    }
    if (extra_device_bytes_by_name && status != COMMON_PARAMS_FIT_STATUS_SUCCESS) {
        extra_device_bytes_by_name->clear();
    }
    if (moe_placement) {
        *moe_placement = placement;
    } else {
        placement.log();
    }
    if (g_fit_probe) {
        g_fit_probe->drop_ctx();
    }
    const int64_t t1_us = llama_time_us();
    LOG_TRC("%s: fitting params to free memory took %.2f seconds\n", __func__, (t1_us - t0_us) * 1e-6);
    return status;
}

std::vector<common_memory_breakdown_row> common_memory_breakdown_rows(const struct llama_context * ctx) {
    const auto * model = llama_get_model(ctx);

    std::vector<ggml_backend_dev_t> devices;
    for (int i = 0; i < llama_model_n_devices(model); i++) {
        devices.push_back(llama_model_get_device(model, i));
    }

    llama_memory_breakdown memory_breakdown = llama_get_memory_breakdown(ctx);

    const std::vector<std::string> desc_prefixes_strip = {"NVIDIA ", "GeForce ", "Tesla ", "AMD ", "Radeon ", "Instinct "};

    // track seen buffer types to avoid double counting:
    std::set<ggml_backend_buffer_type_t> seen_buffer_types;

    // accumulative memory breakdown for each device and for host:
    std::vector<llama_memory_breakdown_data> mb_dev(devices.size());
    llama_memory_breakdown_data              mb_host;

    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (ggml_backend_buft_is_host(buft)) {
            mb_host.model   += mb.model;
            mb_host.context += mb.context;
            mb_host.compute += mb.compute;
            seen_buffer_types.insert(buft);
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev) {
            int i_dev = -1;
            for (size_t i = 0; i < devices.size(); i++) {
                if (devices[i] == dev) {
                    i_dev = i;
                    break;
                }
            }
            if (i_dev != -1) {
                mb_dev[i_dev].model   += mb.model;
                mb_dev[i_dev].context += mb.context;
                mb_dev[i_dev].compute += mb.compute;
                seen_buffer_types.insert(buft);
                continue;
            }
        }
    }

    std::vector<common_memory_breakdown_row> rows;
    rows.reserve(devices.size() + 1 + memory_breakdown.size());

    for (size_t i = 0; i < devices.size(); i++) {
        ggml_backend_dev_t dev = devices[i];

        common_memory_breakdown_row row;
        row.kind        = common_memory_breakdown_row::DEVICE;
        row.name        = ggml_backend_dev_name(dev);
        row.description = ggml_backend_dev_description(dev);
        for (const std::string & prefix : desc_prefixes_strip) {
            if (row.description.length() >= prefix.length() && row.description.substr(0, prefix.length()) == prefix) {
                row.description = row.description.substr(prefix.length());
            }
        }

        size_t free, total;
        ggml_backend_dev_memory(dev, &free, &total);
        row.total   = total;
        row.free    = free;
        row.model   = mb_dev[i].model;
        row.context = mb_dev[i].context;
        row.compute = mb_dev[i].compute;
        rows.push_back(std::move(row));
    }

    {
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::HOST;
        row.name    = "Host";
        row.model   = mb_host.model;
        row.context = mb_host.context;
        row.compute = mb_host.compute;
        rows.push_back(std::move(row));
    }

    // all remaining buffer types:
    for (const auto & buft_mb : memory_breakdown) {
        ggml_backend_buffer_type_t          buft = buft_mb.first;
        const llama_memory_breakdown_data & mb   = buft_mb.second;
        if (seen_buffer_types.count(buft) == 1) {
            continue;
        }
        common_memory_breakdown_row row;
        row.kind    = common_memory_breakdown_row::BUFFER_TYPE;
        row.name    = ggml_backend_buft_name(buft);
        row.model   = mb.model;
        row.context = mb.context;
        row.compute = mb.compute;
        rows.push_back(std::move(row));

        seen_buffer_types.insert(buft);
    }

    return rows;
}

void common_memory_breakdown_print(const struct llama_context * ctx) {
    const std::vector<common_memory_breakdown_row> rows = common_memory_breakdown_rows(ctx);

    std::vector<std::array<std::string, 9>> table_data;
    table_data.reserve(rows.size() + 1);

    // same data as the table below, for --log-jsonl consumers
    common_json json_rows = common_json::array();
    const std::string template_header = "%s: | %s | %s   %s    %s   %s   %s   %s    %s |\n";
    const std::string template_gpu    = "%s: | %s | %s = %s + (%s = %s + %s + %s) + %s |\n";
    const std::string template_other  = "%s: | %s | %s   %s    %s = %s + %s + %s    %s |\n";

    table_data.push_back({template_header, "memory breakdown [MiB]", "total", "free", "self", "model", "context", "compute", "unaccounted"});

    constexpr size_t MiB = 1024 * 1024;

    for (const auto & row : rows) {
        const size_t self = row.model + row.context + row.compute;

        if (row.kind == common_memory_breakdown_row::DEVICE) {
            const int64_t unaccounted = row.total - row.free - static_cast<int64_t>(self);

            table_data.push_back({
                template_gpu,
                "  - " + row.name + " (" + row.description + ")",
                std::to_string(row.total / MiB),
                std::to_string(row.free / MiB),
                std::to_string(self / MiB),
                std::to_string(row.model / MiB),
                std::to_string(row.context / MiB),
                std::to_string(row.compute / MiB),
                std::to_string(unaccounted / static_cast<int64_t>(MiB))});

            json_rows.push_back({
                {"kind",        "device"},
                {"name",        row.name},
                {"description", row.description},
                {"total",       row.total / MiB},
                {"free",        row.free / MiB},
                {"self",        self / MiB},
                {"model",       row.model / MiB},
                {"context",     row.context / MiB},
                {"compute",     row.compute / MiB},
                {"unaccounted", unaccounted / static_cast<int64_t>(MiB)},
            });
            continue;
        }

        table_data.push_back({
            template_other,
            "  - " + row.name,
            "", // total
            "", // free
            std::to_string(self / MiB),
            std::to_string(row.model / MiB),
            std::to_string(row.context / MiB),
            std::to_string(row.compute / MiB),
            ""}); // unaccounted

        json_rows.push_back({
            {"kind",    row.kind == common_memory_breakdown_row::HOST ? "host" : "buffer_type"},
            {"name",    row.name},
            {"self",    self / MiB},
            {"model",   row.model / MiB},
            {"context", row.context / MiB},
            {"compute", row.compute / MiB},
        });
    }

    for (size_t j = 1; j < table_data[0].size(); j++) {
        size_t max_len = 0;
        for (const auto & td : table_data) {
            max_len = std::max(max_len, td[j].length());
        }
        for (auto & td : table_data) {
            td[j].insert(j == 1 ? td[j].length() : 0, max_len - td[j].length(), ' ');
        }
    }
    for (const auto & td : table_data) {
        LOG_TRC(td[0].c_str(),
            __func__, td[1].c_str(), td[2].c_str(), td[3].c_str(), td[4].c_str(), td[5].c_str(),
            td[6].c_str(), td[7].c_str(), td[8].c_str());
    }

    LOG_JSON("fit_memory_breakdown", common_json({
        {"unit", "MiB"},
        {"rows", json_rows},
    }));
}

void common_fit_print(
        const std::vector<std::string> & paths_model,
        llama_model_params * mparams,
        llama_context_params * cparams) {
    std::vector<ggml_backend_dev_t> devs;
    uint32_t hp_ngl = 0; // hparams.n_gpu_layers
    uint32_t hp_nsk = 0; // number of skipped NextN layers, counted by the model loader but not by hp_ngl
    uint32_t hp_nct = 0; // hparams.n_ctx_train
    uint32_t hp_nex = 0; // hparams.n_expert

    auto dmd = common_get_device_memory_data_impl(paths_model, mparams, cparams, devs, hp_ngl, hp_nsk, hp_nct, hp_nex, GGML_LOG_LEVEL_ERROR);
    GGML_ASSERT(dmd.size() == devs.size() + 1);

    for (size_t id = 0; id < devs.size(); id++) {
        printf("%s ",  ggml_backend_dev_name(devs[id]));
        printf("%zu ", dmd[id].mb.model/1024/1024);
        printf("%zu ", dmd[id].mb.context/1024/1024);
        printf("%zu ", dmd[id].mb.compute/1024/1024);
        printf("\n");
    }

    printf("Host ");
    printf("%zu ", dmd.back().mb.model/1024/1024);
    printf("%zu ", dmd.back().mb.context/1024/1024);
    printf("%zu ", dmd.back().mb.compute/1024/1024);
    printf("\n");
}
