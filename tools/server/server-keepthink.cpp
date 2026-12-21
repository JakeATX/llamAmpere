#include "server-keepthink.h"

#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <set>

bool server_keepthink_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_SERVER_KEEP_THINKING");
        return e != nullptr && *e != '\0' && atoi(e) != 0;
    }();
    return on;
}

uint64_t keepthink_hash(const llama_token * toks, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) {
        uint32_t v = (uint32_t) toks[i];
        for (int b = 0; b < 4; ++b) {
            h ^= (v >> (8 * b)) & 0xffu;
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static std::string keepthink_canon_args(const std::string & args) {
    try {
        return nlohmann::json::parse(args).dump(); // sorted keys: a client may re-serialize in any order
    } catch (...) {
        return args;
    }
}

std::string keepthink_msg_key(const common_chat_msg & msg) {
    if (msg.role != "assistant") {
        return "";
    }
    std::string text = msg.content;
    for (const auto & part : msg.content_parts) {
        if (part.type != "text") {
            return ""; // media or a tool reference: never matched
        }
        text += part.text;
    }
    if (text.empty() && msg.tool_calls.empty()) {
        return "";
    }
    std::string key = "c:" + std::to_string(text.size()) + ":" + text;
    for (const auto & tc : msg.tool_calls) {
        const std::string args = keepthink_canon_args(tc.arguments);
        key += "|t:" + std::to_string(tc.id.size()) + ":" + tc.id + std::to_string(tc.name.size()) + ":" + tc.name +
               std::to_string(args.size()) + ":" + args;
    }
    return key;
}

void keepthink_store::record(int id_slot, int id_task, int n_ctx, int64_t gen_start, uint64_t prefix_hash,
                             llama_tokens head) {
    std::lock_guard<std::mutex> lk(mtx);
    // a slot reused for a new task id never shares an id with a live pending entry; drop a stale one anyway
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [&](const entry & e) { return e.id_slot == id_slot && e.id_task == id_task; }),
                  entries.end());
    entry e;
    e.seq         = next_seq++;
    e.id_slot     = id_slot;
    e.id_task     = id_task;
    e.n_ctx       = n_ctx;
    e.gen_start   = gen_start;
    e.prefix_hash = prefix_hash;
    e.head        = std::move(head);
    entries.push_back(std::move(e));
    trim_locked();
}

bool keepthink_store::attach(int id_slot, int id_task, const common_chat_msg & msg) {
    std::lock_guard<std::mutex> lk(mtx);
    for (auto it = entries.begin(); it != entries.end(); ++it) {
        if (it->id_slot != id_slot || it->id_task != id_task || it->attached) {
            continue;
        }
        common_chat_msg m = msg;
        m.role            = "assistant";
        const std::string key = keepthink_msg_key(m);
        if (msg.reasoning_content.empty() || key.empty()) {
            entries.erase(it);
            return false;
        }
        it->attached  = true;
        it->key       = key;
        it->reasoning = msg.reasoning_content;
        return true;
    }
    return false;
}

size_t keepthink_store::revalidate(int id_slot, size_t n, const std::function<llama_token(size_t)> & tok) {
    std::lock_guard<std::mutex> lk(mtx);
    std::vector<size_t> idx;
    for (size_t i = 0; i < entries.size(); ++i) {
        if (entries[i].id_slot == id_slot) {
            idx.push_back(i);
        }
    }
    if (idx.empty()) {
        return 0;
    }
    std::sort(idx.begin(), idx.end(), [&](size_t a, size_t b) { return entries[a].gen_start < entries[b].gen_start; });
    std::vector<char> keep(entries.size(), 1);
    uint64_t h   = keepthink_hash(nullptr, 0);
    size_t   pos = 0;
    for (size_t i : idx) {
        const entry & e   = entries[i];
        const size_t  end = (size_t) e.gen_start + e.head.size();
        if (e.gen_start < 0 || end > n) {
            keep[i] = 0;
            continue;
        }
        for (; pos < (size_t) e.gen_start; ++pos) {
            const llama_token t = tok(pos);
            h = keepthink_hash(&t, 1, h);
        }
        bool ok = h == e.prefix_hash;
        for (size_t j = 0; ok && j < e.head.size(); ++j) {
            ok = tok((size_t) e.gen_start + j) == e.head[j];
        }
        keep[i] = ok ? 1 : 0;
    }
    size_t n_drop = 0;
    std::vector<entry> kept;
    kept.reserve(entries.size());
    for (size_t i = 0; i < entries.size(); ++i) {
        if (keep[i]) {
            kept.push_back(std::move(entries[i]));
        } else {
            n_drop++;
        }
    }
    entries = std::move(kept);
    return n_drop;
}

std::vector<keepthink_match> keepthink_store::lookup(const std::vector<common_chat_msg> & msgs,
                                                     keepthink_stats & st) const {
    std::vector<keepthink_match> out;
    {
        std::lock_guard<std::mutex> lk(mtx);
        for (size_t i = 0; i < msgs.size(); ++i) {
            const auto & m = msgs[i];
            if (m.role != "assistant" || !m.reasoning_content.empty()) {
                continue; // the client sent the reasoning itself (or it is not a reply): leave it alone
            }
            const std::string key = keepthink_msg_key(m);
            if (key.empty()) {
                continue;
            }
            st.n_candidates++;
            const entry *         best = nullptr;
            std::set<std::string> texts;
            for (const auto & e : entries) {
                if (e.attached && e.key == key) {
                    texts.insert(e.reasoning);
                    if (best == nullptr || e.seq > best->seq) {
                        best = &e;
                    }
                }
            }
            if (best == nullptr) {
                st.n_missing++;
                continue;
            }
            if (texts.size() > 1) {
                st.n_ambiguous++;
                continue;
            }
            keepthink_match mt;
            mt.msg_idx     = i;
            mt.seq         = best->seq;
            mt.id_slot     = best->id_slot;
            mt.n_ctx       = best->n_ctx;
            mt.gen_start   = best->gen_start;
            mt.prefix_hash = best->prefix_hash;
            mt.head        = best->head;
            mt.reasoning   = best->reasoning;
            out.push_back(std::move(mt));
        }
    }
    // one generation matched by two replies: the history repeats a reply, skip all of them
    std::map<uint64_t, int> n_by_seq;
    for (const auto & m : out) {
        n_by_seq[m.seq]++;
    }
    std::vector<keepthink_match> uniq;
    for (auto & m : out) {
        if (n_by_seq[m.seq] > 1) {
            st.n_ambiguous++;
        } else {
            uniq.push_back(std::move(m));
        }
    }
    if (uniq.empty()) {
        return uniq;
    }
    // one slot: the one holding the newest matched reply
    const int slot = uniq.back().id_slot;
    std::vector<keepthink_match> res;
    int64_t last = -1;
    for (auto & m : uniq) {
        if (m.id_slot != slot) {
            st.n_other_slot++;
            continue;
        }
        if (m.gen_start <= last) {
            st.n_order++;
            continue;
        }
        last = m.gen_start;
        res.push_back(std::move(m));
    }
    st.n_found = (int) res.size();
    return res;
}

size_t keepthink_store::size() const {
    std::lock_guard<std::mutex> lk(mtx);
    return entries.size();
}

void keepthink_store::clear() {
    std::lock_guard<std::mutex> lk(mtx);
    entries.clear();
}

void keepthink_store::trim_locked() {
    if (entries.size() > cap) {
        entries.erase(entries.begin(), entries.begin() + (entries.size() - cap));
    }
}

keepthink_store & server_keepthink_store() {
    static keepthink_store store;
    return store;
}

bool keepthink_client_opted_out(const std::map<std::string, std::string> & kwargs, bool body_keep_thinking_false) {
    if (body_keep_thinking_false) {
        return true;
    }
    auto it = kwargs.find("preserve_thinking");
    if (it != kwargs.end() && it->second == "false") {
        return true;
    }
    it = kwargs.find("clear_thinking");
    if (it != kwargs.end() && it->second == "true") {
        return true;
    }
    return false;
}

static std::vector<common_chat_msg> keepthink_with(const std::vector<common_chat_msg> &   msgs,
                                                   const std::vector<keepthink_match> & ms) {
    std::vector<common_chat_msg> r = msgs;
    for (const auto & m : ms) {
        r[m.msg_idx].reasoning_content = m.reasoning;
    }
    return r;
}

// index of the first match the rendered tokens do not reproduce (prefix hash + first generated tokens), or ms.size()
static size_t keepthink_first_bad(const llama_tokens & toks, const std::vector<keepthink_match> & ms) {
    uint64_t h   = keepthink_hash(nullptr, 0);
    size_t   pos = 0;
    for (size_t k = 0; k < ms.size(); ++k) {
        const auto & m   = ms[k];
        const size_t end = (size_t) m.gen_start + m.head.size();
        if (m.gen_start < (int64_t) pos || end > toks.size()) {
            return k;
        }
        h   = keepthink_hash(toks.data() + pos, (size_t) m.gen_start - pos, h);
        pos = (size_t) m.gen_start;
        if (h != m.prefix_hash || !std::equal(m.head.begin(), m.head.end(), toks.begin() + m.gen_start)) {
            return k;
        }
    }
    return ms.size();
}

keepthink_result keepthink_apply(std::vector<common_chat_msg> &       msgs,
                                 std::map<std::string, std::string> & kwargs,
                                 const std::string &                  tmpl_src,
                                 int                                  n_predict,
                                 const keepthink_store &              store,
                                 const keepthink_render_fn &          render,
                                 const keepthink_tokenize_fn &        tokenize) {
    keepthink_result r;
    std::vector<keepthink_match> ms = store.lookup(msgs, r.st);
    if (ms.empty()) {
        r.why = r.st.n_candidates == 0 ? "no assistant reply without reasoning" : "no live match";
        return r;
    }

    std::map<std::string, std::string> kw = kwargs;
    if (tmpl_src.find("preserve_thinking") != std::string::npos && kw.find("preserve_thinking") == kw.end()) {
        kw["preserve_thinking"] = "true";
        r.forced_preserve       = true;
    }

    // 1. the render must reproduce each generation's prefix and first tokens; drop the first that does not and all
    //    later ones (they sit behind the divergence)
    std::string  prompt_with;
    llama_tokens toks_with;
    while (!ms.empty()) {
        prompt_with = render(keepthink_with(msgs, ms), kw);
        toks_with   = tokenize(prompt_with);
        const size_t bad = keepthink_first_bad(toks_with, ms);
        if (bad == ms.size()) {
            break;
        }
        r.st.n_prefix += (int) (ms.size() - bad);
        ms.resize(bad);
    }
    if (ms.empty()) {
        r.why = "render does not reproduce the cached generation (edited history or re-tokenized boundary)";
        return r;
    }

    // 2. n_ctx: never push the prompt past the slot size minus the reply reserve; drop the oldest first
    r.n_ctx           = ms.back().n_ctx;
    const int reserve = n_predict > 0 ? n_predict : std::min(4096, r.n_ctx / 8);
    std::string prompt_without = render(msgs, kwargs);
    llama_tokens toks_without  = tokenize(prompt_without);
    if (r.n_ctx > 0) {
        while (!ms.empty() && (int64_t) toks_with.size() + reserve > r.n_ctx) {
            const int before = (int) toks_with.size();
            const auto dropped = ms.front();
            ms.erase(ms.begin());
            if (ms.empty()) {
                toks_with   = toks_without;
                prompt_with = prompt_without;
            } else {
                prompt_with = render(keepthink_with(msgs, ms), kw);
                toks_with   = tokenize(prompt_with);
            }
            r.st.n_dropped_ctx++;
            r.st.n_tokens_dropped_ctx += before - (int) toks_with.size();
            LOG_WRN("[KEEPTHINK] n_ctx %d: dropped the oldest re-inserted reasoning (message %zu, %d tokens) to keep "
                    "%d tokens for the reply\n",
                    r.n_ctx, dropped.msg_idx, before - (int) toks_with.size(), reserve);
        }
        if (ms.empty()) {
            r.why = "re-inserted reasoning does not fit n_ctx";
            return r;
        }
    }

    if (prompt_with == prompt_without) {
        r.why = "template drops the reasoning of these replies";
        return r;
    }

    size_t d = 0;
    while (d < toks_with.size() && d < toks_without.size() && toks_with[d] == toks_without[d]) {
        d++;
    }

    for (const auto & m : ms) {
        msgs[m.msg_idx].reasoning_content = m.reasoning;
        r.msg_idx.push_back(m.msg_idx);
    }
    kwargs             = kw;
    r.engaged          = true;
    r.n_reinserted     = (int) ms.size();
    r.id_slot          = ms.back().id_slot;
    r.n_tokens_with    = (int) toks_with.size();
    r.n_tokens_without = (int) toks_without.size();
    r.n_diverge        = (int) d;
    return r;
}
