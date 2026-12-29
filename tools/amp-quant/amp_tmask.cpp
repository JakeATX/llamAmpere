#include "amp_tmask.h"

#include "common.h"

#include <algorithm>
#include <cstring>

namespace amp {

bool amp_tmask_text_has_markers(const std::string & text) {
    return text.find(AMP_TMASK_DOC) != std::string::npos ||
           text.find(AMP_TMASK_ON)  != std::string::npos ||
           text.find(AMP_TMASK_OFF) != std::string::npos;
}

static bool is_blank(const std::string & s) {
    return s.find_first_not_of(" \t\r\n") == std::string::npos;
}

std::vector<std::string> amp_tmask_split_docs(const std::string & text) {
    std::vector<std::string> out;
    const std::string sep = AMP_TMASK_DOC;
    size_t start = 0;
    while (start <= text.size()) {
        const size_t p = text.find(sep, start);
        const size_t end = (p == std::string::npos) ? text.size() : p;
        std::string piece = text.substr(start, end - start);
        if (!is_blank(piece)) out.push_back(std::move(piece));
        if (p == std::string::npos) break;
        start = p + sep.size();
    }
    return out;
}

bool amp_tmask_parse_doc(const std::string & doc, std::vector<AmpTmaskSpan> & out, std::string * err) {
    out.clear();
    const std::string on  = AMP_TMASK_ON;
    const std::string off = AMP_TMASK_OFF;
    bool in_tgt = false;
    size_t pos = 0;
    auto emit = [&](size_t a, size_t b, bool tgt) {
        if (b > a) out.push_back({ doc.substr(a, b - a), tgt });
    };
    while (pos < doc.size()) {
        const size_t p_on  = doc.find(on, pos);
        const size_t p_off = doc.find(off, pos);
        if (p_on == std::string::npos && p_off == std::string::npos) {
            emit(pos, doc.size(), in_tgt);
            pos = doc.size();
            break;
        }
        const bool next_is_on = (p_off == std::string::npos) || (p_on != std::string::npos && p_on < p_off);
        if (next_is_on) {
            if (in_tgt) {
                if (err) *err = "tmask: nested " + on + " at byte " + std::to_string(p_on);
                return false;
            }
            emit(pos, p_on, false);
            in_tgt = true;
            pos = p_on + on.size();
        } else {
            if (!in_tgt) {
                if (err) *err = "tmask: " + off + " without an open span at byte " + std::to_string(p_off);
                return false;
            }
            emit(pos, p_off, true);
            in_tgt = false;
            pos = p_off + off.size();
        }
    }
    if (in_tgt) {
        if (err) *err = "tmask: " + on + " span left open at end of document";
        return false;
    }
    return true;
}

bool amp_tmask_tokenize_corpus(
        const std::string & text,
        const AmpTmaskTokenizeFn & tokenize,
        AmpTmaskCorpus & out,
        std::string * err) {
    out = AmpTmaskCorpus();
    if (!tokenize) {
        if (err) *err = "tmask: no tokenizer";
        return false;
    }
    if (!amp_tmask_text_has_markers(text)) {
        if (err) *err = std::string("tmask: --tmask is on but the calibration text has no ") + AMP_TMASK_ON +
                        " / " + AMP_TMASK_DOC + " markers (build it with tools/amp-quant/tmask_build.py)";
        return false;
    }
    const std::vector<std::string> docs = amp_tmask_split_docs(text);
    std::vector<AmpTmaskSpan> spans;
    for (size_t di = 0; di < docs.size(); ++di) {
        std::string perr;
        if (!amp_tmask_parse_doc(docs[di], spans, &perr)) {
            if (err) *err = perr + " (document " + std::to_string(di) + ")";
            return false;
        }
        std::vector<llama_token> dt;
        std::vector<uint8_t> df;
        for (const auto & sp : spans) {
            const std::vector<llama_token> st = tokenize(sp.text);
            dt.insert(dt.end(), st.begin(), st.end());
            df.insert(df.end(), st.size(), sp.target ? 1u : 0u);
        }
        if (dt.empty()) continue;
        // The first token of a session has no in-session predictor (the previous session's last token would
        // otherwise "predict" it in the flat pool), so it is never a target.
        df[0] = 0u;
        out.flat.insert(out.flat.end(), dt.begin(), dt.end());
        out.flat_tgt.insert(out.flat_tgt.end(), df.begin(), df.end());
        out.docs.push_back(std::move(dt));
        out.docs_tgt.push_back(std::move(df));
    }
    out.n_tokens = out.flat.size();
    out.n_target = (uint64_t) std::count(out.flat_tgt.begin(), out.flat_tgt.end(), (uint8_t) 1u);
    if (out.n_target == 0) {
        if (err) *err = "tmask: corpus has no model-written (target) tokens";
        return false;
    }
    return true;
}

bool amp_tmask_tokenize_corpus_vocab(
        const llama_vocab * vocab,
        const std::string & text,
        AmpTmaskCorpus & out,
        std::string * err) {
    if (!vocab) {
        if (err) *err = "tmask: null vocab";
        return false;
    }
    return amp_tmask_tokenize_corpus(text, [vocab](const std::string & s) {
        return common_tokenize(vocab, s, /*add_special=*/false, /*parse_special=*/true);
    }, out, err);
}

std::vector<uint8_t> amp_tmask_logit_mask(const std::vector<uint8_t> & tok_tgt) {
    std::vector<uint8_t> m(tok_tgt.size(), 0u);
    for (size_t i = 0; i + 1 < tok_tgt.size(); ++i) m[i] = tok_tgt[i + 1] ? 1u : 0u;
    return m;
}

void amp_tmask_repeat_to(std::vector<llama_token> & toks, std::vector<uint8_t> & flags, size_t min_len) {
    if (toks.empty() || toks.size() != flags.size() || toks.size() >= min_len) return;
    const std::vector<llama_token> bt = toks;
    const std::vector<uint8_t> bf = flags;
    toks.reserve(min_len);
    flags.reserve(min_len);
    while (toks.size() < min_len) {
        const size_t n = std::min(bt.size(), min_len - toks.size());
        toks.insert(toks.end(), bt.begin(), bt.begin() + (ptrdiff_t) n);
        flags.insert(flags.end(), bf.begin(), bf.begin() + (ptrdiff_t) n);
    }
}

uint64_t amp_tmask_count(const std::vector<uint8_t> & logit_mask, size_t start, size_t len) {
    if (start >= logit_mask.size()) return 0;
    const size_t end = std::min(logit_mask.size(), start + len);
    uint64_t n = 0;
    for (size_t i = start; i < end; ++i) n += logit_mask[i] ? 1u : 0u;
    return n;
}

std::vector<size_t> amp_tmask_probe_chunk_starts(
        size_t pool_off,
        size_t pool_len,
        int32_t p_chunk,
        int64_t want_chunks,
        const std::vector<uint8_t> & logit_mask) {
    std::vector<size_t> all;
    if (p_chunk <= 0 || want_chunks <= 0) return all;
    const size_t pool_end = pool_off + pool_len;
    for (size_t st = pool_off; st < pool_end; st += (size_t) p_chunk) {
        const size_t len = std::min<size_t>((size_t) p_chunk, pool_end - st);
        if (len < 4) break;
        if (amp_tmask_count(logit_mask, st, len) > 0) all.push_back(st);
    }
    if ((int64_t) all.size() <= want_chunks) return all;
    std::vector<size_t> out;
    out.reserve((size_t) want_chunks);
    const int64_t n = (int64_t) all.size();
    for (int64_t ci = 0; ci < want_chunks; ++ci) {
        out.push_back(all[(size_t) ((ci * n) / want_chunks)]);
    }
    return out;
}

std::vector<size_t> amp_tmask_window_starts(
        size_t pool_len,
        int32_t win_len,
        const std::vector<uint8_t> & logit_mask,
        uint64_t * n_target_out) {
    std::vector<size_t> out;
    uint64_t nt = 0;
    if (win_len > 0) {
        for (size_t st = 0; st + (size_t) win_len <= pool_len; st += (size_t) win_len) {
            const uint64_t c = amp_tmask_count(logit_mask, st, (size_t) win_len);
            if (c > 0) {
                out.push_back(st);
                nt += c;
            }
        }
    }
    if (n_target_out) *n_target_out = nt;
    return out;
}

AmpProbeSchedule amp_plan_probe_schedule_masked(
        const std::vector<size_t> & chunk_starts,
        int32_t chunk_len,
        size_t pool_end_off,
        int32_t min_stride,
        int64_t max_pos_budget,
        const std::vector<uint8_t> & logit_mask) {
    AmpProbeSchedule sched;
    if (chunk_starts.empty() || chunk_len < 4 || max_pos_budget <= 0) return sched;
    const int64_t hard_budget = std::min<int64_t>(16384LL, max_pos_budget);
    const int32_t stride_eff  = std::max<int32_t>(1, min_stride);

    // Per chunk: target positions, thinned greedily to >= stride_eff apart.
    std::vector<std::pair<size_t, std::vector<int32_t>>> valid;
    for (size_t st : chunk_starts) {
        const int32_t cur_len = (int32_t) std::min<size_t>((size_t) chunk_len, (pool_end_off > st) ? (pool_end_off - st) : 0u);
        if (cur_len < 4) continue;
        std::vector<int32_t> cand;
        int32_t last = -stride_eff;
        for (int32_t k = 0; k < cur_len; ++k) {
            const size_t gi = st + (size_t) k;
            if (gi < logit_mask.size() && logit_mask[gi] && k - last >= stride_eff) {
                cand.push_back(k);
                last = k;
            }
        }
        if (!cand.empty()) valid.push_back({ st, std::move(cand) });
    }
    if (valid.empty()) return sched;

    std::vector<size_t> pick;
    if ((int64_t) valid.size() > hard_budget) {
        const size_t vn = valid.size();
        for (int64_t i = 0; i < hard_budget; ++i) pick.push_back((size_t) ((i * (int64_t) vn) / hard_budget));
    } else {
        for (size_t i = 0; i < valid.size(); ++i) pick.push_back(i);
    }
    const int64_t n_c = (int64_t) pick.size();
    for (int64_t ci = 0; ci < n_c; ++ci) {
        const int64_t q0 = (ci * hard_budget) / n_c;
        const int64_t q1 = ((ci + 1) * hard_budget) / n_c;
        const auto & v = valid[pick[(size_t) ci]];
        const int64_t avail = (int64_t) v.second.size();
        const int64_t take = std::min<int64_t>(q1 - q0, avail);
        if (take <= 0) continue;
        std::vector<int32_t> pos_list;
        pos_list.reserve((size_t) take);
        for (int64_t j = 0; j < take; ++j) pos_list.push_back(v.second[(size_t) ((j * avail) / take)]);
        sched.chunk_starts.push_back(v.first);
        sched.total_positions += (int64_t) pos_list.size();
        sched.chunk_positions.push_back(std::move(pos_list));
    }
    return sched;
}

AmpTmaskStats amp_tmask_stats(const AmpTmaskCorpus & c) {
    AmpTmaskStats s;
    s.n_docs   = c.docs.size();
    s.n_tokens = c.n_tokens;
    s.n_target = c.n_target;
    for (const auto & df : c.docs_tgt) {
        uint8_t prev = 0;
        for (uint8_t f : df) {
            if (f && !prev) ++s.n_spans;
            prev = f;
        }
    }
    s.target_frac = s.n_tokens ? (double) s.n_target / (double) s.n_tokens : 0.0;
    return s;
}

const char * amp_tmask_off_warning() {
    return "WARNING: calibration text contains <|amp_tgt|>/<|amp_doc|> markers but --tmask is off: the markers are "
           "tokenized as plain text and every position is scored. Pass --tmask to score only model-written tokens.";
}

} // namespace amp
