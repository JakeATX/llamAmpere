#include "amp_depth_sched.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdlib>

namespace amp {

static bool parse_depth_num(const std::string & raw, int64_t & out) {
    std::string s;
    for (char c : raw) {
        if (!std::isspace((unsigned char) c) && c != '_' && c != ',') s.push_back(c);
    }
    if (s.empty()) return false;
    int64_t mul = 1;
    if (s.back() == 'k' || s.back() == 'K') {
        mul = 1000;
        s.pop_back();
    }
    if (s.empty()) return false;
    for (char c : s) {
        if (!std::isdigit((unsigned char) c)) return false;
    }
    errno = 0;
    char * endp = nullptr;
    const long long v = std::strtoll(s.c_str(), &endp, 10);
    if (errno == ERANGE || !endp || *endp != '\0' || v < 0) return false;
    if (v > (long long) INT32_MAX / mul) return false;
    out = (int64_t) v * mul;
    return true;
}

bool amp_parse_depth_schedule(const std::string & spec, AmpDepthSchedule & out, std::string * err) {
    AmpDepthSchedule s;
    if (spec.empty() || spec == "off" || spec == "none" || spec == "0") {
        out = s;
        return true;
    }
    const size_t colon = spec.find(':');
    int64_t lo = 0, hi = 0;
    if (!parse_depth_num(spec.substr(0, colon), lo)) {
        if (err) *err = "depth schedule: bad MIN in '" + spec + "' (want MIN:MAX, e.g. 50000:100000 or 50k:100k)";
        return false;
    }
    if (colon != std::string::npos) {
        const std::string rest = spec.substr(colon + 1);
        if (rest.find(':') != std::string::npos) {
            if (err) *err = "depth schedule: too many ':' in '" + spec + "'";
            return false;
        }
        if (!rest.empty() && !parse_depth_num(rest, hi)) {
            if (err) *err = "depth schedule: bad MAX in '" + spec + "'";
            return false;
        }
    }
    if (hi != 0 && hi <= lo) {
        if (err) *err = "depth schedule: MAX must be > MIN in '" + spec + "'";
        return false;
    }
    s.enabled = true;
    s.min_pos = (int32_t) lo;
    s.max_pos = (int32_t) hi;
    out = s;
    return true;
}

std::string amp_depth_schedule_str(const AmpDepthSchedule & s) {
    if (!s.enabled) return "off";
    return std::to_string(s.min_pos) + ":" + (s.max_pos > 0 ? std::to_string(s.max_pos) : std::string("end"));
}

bool amp_depth_pos_in_band(int64_t pos, const AmpDepthSchedule & s) {
    if (!s.enabled) return false;
    if (pos < (int64_t) s.min_pos) return false;
    if (s.max_pos > 0 && pos >= (int64_t) s.max_pos) return false;
    return true;
}

int64_t amp_depth_band_end(int64_t doc_len, const AmpDepthSchedule & s) {
    if (doc_len <= 0) return 0;
    return (s.max_pos > 0) ? std::min<int64_t>(doc_len, (int64_t) s.max_pos) : doc_len;
}

int64_t amp_depth_doc_capacity(int64_t doc_len, int32_t win_len, const AmpDepthSchedule & s) {
    if (!s.enabled || win_len <= 0) return 0;
    const int64_t be = amp_depth_band_end(doc_len, s);
    if (be <= (int64_t) s.min_pos) return 0;
    return (be - (int64_t) s.min_pos) / (int64_t) win_len;
}

std::vector<AmpDepthPlanEntry> amp_plan_depth_windows(
        const std::vector<size_t> & doc_lens,
        int32_t win_len,
        const AmpDepthSchedule & s,
        int64_t token_budget,
        bool contiguous,
        size_t max_docs) {
    std::vector<AmpDepthPlanEntry> plan;
    if (!s.enabled || win_len <= 0 || token_budget <= 0) return plan;

    std::vector<size_t> elig;
    for (size_t d = 0; d < doc_lens.size(); ++d) {
        if (amp_depth_doc_capacity((int64_t) doc_lens[d], win_len, s) >= 1) elig.push_back(d);
    }
    if (elig.empty()) return plan;
    if (max_docs > 0 && elig.size() > max_docs) {
        std::vector<size_t> sub;
        sub.reserve(max_docs);
        for (size_t i = 0; i < max_docs; ++i) sub.push_back(elig[(i * elig.size()) / max_docs]);
        elig.swap(sub);
    }

    const size_t n = elig.size();
    std::vector<int64_t> cap(n), quota(n, 0);
    int64_t total_cap = 0;
    for (size_t i = 0; i < n; ++i) {
        cap[i] = amp_depth_doc_capacity((int64_t) doc_lens[elig[i]], win_len, s);
        total_cap += cap[i];
    }
    int64_t want = (token_budget + (int64_t) win_len - 1) / (int64_t) win_len;
    want = std::min<int64_t>(want, total_cap);

    // Water-filling: equal share per doc, docs that saturate give their remainder to the others.
    int64_t remaining = want;
    while (remaining > 0) {
        size_t n_open = 0;
        for (size_t i = 0; i < n; ++i) if (quota[i] < cap[i]) ++n_open;
        if (n_open == 0) break;
        const int64_t share = std::max<int64_t>(1, remaining / (int64_t) n_open);
        for (size_t i = 0; i < n && remaining > 0; ++i) {
            if (quota[i] >= cap[i]) continue;
            const int64_t give = std::min<int64_t>({ share, cap[i] - quota[i], remaining });
            quota[i]  += give;
            remaining -= give;
        }
    }

    size_t used_rank = 0, n_used = 0;
    for (size_t i = 0; i < n; ++i) if (quota[i] > 0) ++n_used;
    for (size_t i = 0; i < n; ++i) {
        const int64_t q = quota[i];
        if (q <= 0) continue;
        AmpDepthPlanEntry e;
        e.doc = elig[i];
        e.starts.reserve((size_t) q);
        const int64_t C = cap[i];
        if (contiguous) {
            const int64_t slack = C - q;
            const int64_t off = (n_used <= 1) ? (slack / 2) : ((slack * (int64_t) used_rank) / (int64_t) (n_used - 1));
            for (int64_t j = 0; j < q; ++j) {
                e.starts.push_back((int32_t) ((int64_t) s.min_pos + (off + j) * (int64_t) win_len));
            }
        } else {
            for (int64_t j = 0; j < q; ++j) {
                const int64_t slot = (j * C) / q; // strictly increasing because q <= C
                e.starts.push_back((int32_t) ((int64_t) s.min_pos + slot * (int64_t) win_len));
            }
        }
        ++used_rank;
        plan.push_back(std::move(e));
    }
    return plan;
}

int64_t amp_depth_plan_tokens(const std::vector<AmpDepthPlanEntry> & plan, int32_t win_len) {
    int64_t t = 0;
    for (const auto & e : plan) t += (int64_t) e.starts.size() * (int64_t) std::max<int32_t>(0, win_len);
    return t;
}

std::vector<uint8_t> amp_depth_doc_mask(const AmpDepthPlanEntry & e, int32_t win_len) {
    std::vector<uint8_t> m;
    if (e.starts.empty() || win_len <= 0) return m;
    m.assign((size_t) e.starts.back() + (size_t) win_len, 0u);
    for (int32_t st : e.starts) {
        std::fill(m.begin() + st, m.begin() + st + win_len, (uint8_t) 1u);
    }
    return m;
}

} // namespace amp
