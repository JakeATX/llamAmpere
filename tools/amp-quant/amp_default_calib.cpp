#include "amp_default_calib.h"

#include <cstdint>
#include <sstream>
#include <vector>

namespace amp {

namespace {

// Permissive, self-authored multi-domain calibration excerpts covering the four core operating
// regimes of modern LLMs: systems/application code, structured JSON/agentic tool execution,
// technical documentation/RAG synthesis, and analytical mathematics/logic.
static const char * kCodeSeeds[] = {
    R"(// Lock-free ring buffer for streaming fixed-size telemetry frames across producer/consumer threads.
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <array>

template <typename T, size_t Capacity>
class SpscRingBuffer {
    static_assert((Capacity & (Capacity - 1)) == 0, "Capacity must be power of two");
public:
    bool try_push(const T & item) noexcept {
        const size_t head = head_.load(std::memory_order_relaxed);
        const size_t next = (head + 1u) & (Capacity - 1u);
        if (next == tail_.load(std::memory_order_acquire)) {
            return false;
        }
        slots_[head] = item;
        head_.store(next, std::memory_order_release);
        return true;
    }

    bool try_pop(T & out) noexcept {
        const size_t tail = tail_.load(std::memory_order_relaxed);
        if (tail == head_.load(std::memory_order_acquire)) {
            return false;
        }
        out = slots_[tail];
        tail_.store((tail + 1u) & (Capacity - 1u), std::memory_order_release);
        return true;
    }

private:
    alignas(64) std::atomic<size_t> head_{0};
    alignas(64) std::atomic<size_t> tail_{0};
    std::array<T, Capacity> slots_{};
};
)",
    R"(import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

@dataclass
class Interval:
    start: int
    end: int
    weight: float
    tag: str

def merge_weighted_intervals(items: List[Interval]) -> List[Interval]:
    if not items:
        return []
    ordered = sorted(items, key=lambda x: (x.start, x.end))
    merged: List[Interval] = [ordered[0]]
    for cur in ordered[1:]:
        prev = merged[-1]
        if cur.start <= prev.end:
            span_prev = max(1, prev.end - prev.start)
            span_cur = max(1, cur.end - cur.start)
            avg_w = (prev.weight * span_prev + cur.weight * span_cur) / (span_prev + span_cur)
            merged[-1] = Interval(prev.start, max(prev.end, cur.end), avg_w, f"{prev.tag}+{cur.tag}")
        else:
            merged.append(cur)
    return merged

def weighted_quantile(values: List[float], weights: List[float], q: float) -> float:
    pairs = sorted(zip(values, weights), key=lambda kv: kv[0])
    total = sum(w for _, w in pairs)
    if total <= 0.0:
        return 0.0
    target = max(0.0, min(1.0, q)) * total
    acc = 0.0
    for val, w in pairs:
        acc += w
        if acc >= target:
            return val
    return pairs[-1][0]
)",
    R"(pub struct PrefixTrie {
    children: Vec<Vec<(u8, usize)>>,
    terminal: Vec<bool>,
}

impl PrefixTrie {
    pub fn new() -> Self {
        Self { children: vec![Vec::new()], terminal: vec![false] }
    }

    pub fn insert(&mut self, word: &[u8]) {
        let mut node = 0usize;
        for &b in word {
            if let Some(&(_, nxt)) = self.children[node].iter().find(|&&(ch, _)| ch == b) {
                node = nxt;
            } else {
                let nxt = self.children.len();
                self.children[node].push((b, nxt));
                self.children.push(Vec::new());
                self.terminal.push(false);
                node = nxt;
            }
        }
        self.terminal[node] = true;
    }

    pub fn longest_prefix(&self, text: &[u8]) -> usize {
        let mut node = 0usize;
        let mut best = 0usize;
        for (idx, &b) in text.iter().enumerate() {
            match self.children[node].iter().find(|&&(ch, _)| ch == b) {
                Some(&(_, nxt)) => {
                    node = nxt;
                    if self.terminal[node] {
                        best = idx + 1;
                    }
                }
                None => break,
            }
        }
        best
    }
}
)",
    R"(-- Rolling 7-day active user retention query with cohort normalization and latency percentiles.
WITH daily_events AS (
    SELECT
        user_id,
        DATE_TRUNC('day', created_at) AS event_day,
        PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY duration_ms) AS p95_ms,
        COUNT(*) AS request_count
    FROM api_audit_logs
    WHERE status_code BETWEEN 200 AND 299
      AND created_at >= CURRENT_DATE - INTERVAL '30 days'
    GROUP BY user_id, DATE_TRUNC('day', created_at)
),
cohorts AS (
    SELECT user_id, MIN(event_day) AS cohort_day
    FROM daily_events
    GROUP BY user_id
)
SELECT
    c.cohort_day,
    EXTRACT(DAY FROM (d.event_day - c.cohort_day)) AS day_offset,
    COUNT(DISTINCT d.user_id) AS active_users,
    ROUND(AVG(d.p95_ms)::numeric, 2) AS avg_p95_ms
FROM cohorts c
JOIN daily_events d ON d.user_id = c.user_id
WHERE d.event_day <= c.cohort_day + INTERVAL '14 days'
GROUP BY c.cohort_day, day_offset
ORDER BY c.cohort_day DESC, day_offset ASC;
)",
};

static const char * kAgenticSeeds[] = {
    R"(User: Inspect the repository build failure in the CUDA matrix multiplication test, identify the root cause, and propose a minimal patch.
Assistant: I will inspect the failing test output and the kernel launch configuration first.
<tool_call>{"name": "run_command", "arguments": {"cmd": "ctest --output-on-failure -R test_gemm_tiled"}}</tool_call>
<tool_result>{"exit_code": 1, "stdout": "FAIL: mismatch at row=129 col=412 expected=0.148291 got=0.000000 (M=257, N=512, K=1024)\n"}</tool_result>
Assistant: Notice the failure occurs at row 129 when M=257 is not divisible by the tile height 128. Let me inspect the grid calculation in `src/gemm_tiled.cu`.
<tool_call>{"name": "read_file", "arguments": {"path": "src/gemm_tiled.cu", "start_line": 40, "end_line": 75}}</tool_call>
<tool_result>{"content": "dim3 grid(M / 128, (N + 127) / 128);\ndim3 block(256);\ngemm_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);\n"}</tool_result>
Assistant: Found the bug: `grid.x` uses truncating integer division `M / 128` instead of `(M + 127) / 128`, dropping the final partial tile when `M % 128 != 0`. The fix is to change `grid.x` to `(M + 127) / 128` and keep the existing bounds guard `if (row < M && col < N)` inside the epilogue store.
)",
    R"(User: Compare the three storage nodes in the cluster inventory and draft a JSON migration plan moving shards off any node above 85% utilization.
Assistant: Fetching current disk metrics across storage nodes.
<tool_call>{"name": "query_metrics", "arguments": {"service": "shard-store", "metrics": ["disk_used_pct", "iops_p99", "free_gib"]}}</tool_call>
<tool_result>{"nodes": [{"id": "nvme-01", "disk_used_pct": 91.4, "free_gib": 312, "shards": ["s00", "s04", "s09", "s12"]}, {"id": "nvme-02", "disk_used_pct": 54.2, "free_gib": 1680, "shards": ["s01", "s05"]}, {"id": "nvme-03", "disk_used_pct": 48.7, "free_gib": 1890, "shards": ["s02", "s06"]}]}</tool_result>
Assistant: Here is the balanced migration plan keeping every node below 75% utilization:
```json
{
  "plan_version": 2,
  "moves": [
    {"shard": "s09", "from": "nvme-01", "to": "nvme-03", "verify_sha256": true},
    {"shard": "s12", "from": "nvme-01", "to": "nvme-02", "verify_sha256": true}
  ],
  "post_check": {"max_disk_used_pct": 75.0, "require_zero_dropped_reads": true}
}
```
)",
    R"(User: Summarize the incident timeline from the attached deployment logs and list concrete preventive controls.
Assistant: Reviewing the service logs from 14:00 to 15:30 UTC:
1. 14:12 UTC — Canary rollout of worker image v4.18.2 increased connection pool timeout from 2s to 30s without raising upstream max_connections.
2. 14:19 UTC — Queue depth grew from 18 to 4,200 pending requests as stalled workers held idle database sockets open.
3. 14:24 UTC — Health check probe timed out on 6 of 12 pods; load balancer began shedding traffic with HTTP 503.
4. 14:31 UTC — Rollback to v4.18.1 restored p99 latency to 42 ms within 90 seconds.

Preventive controls:
- Enforce a CI invariant checking `worker_replicas * pool_max_size <= 0.8 * db_max_connections`.
- Split liveness probes (process responsive) from readiness probes (downstream pool saturation).
- Cap queue wait latency at 1,500 ms with explicit backpressure rather than unbounded socket accumulation.
)",
};

static const char * kProseAndRagSeeds[] = {
    R"(Distributed consensus protocols such as Raft separate leader election, log replication, and safety invariants into distinct, auditable subproblems. Every server operates in one of three states: follower, candidate, or leader. Time is partitioned into monotonically increasing terms that act as a logical clock. When a follower stops receiving heartbeats within its randomized election timeout, it increments its term, transitions to candidate, votes for itself, and broadcasts RequestVote RPCs. A candidate wins leadership only after obtaining votes from a strict majority of cluster members, ensuring that at most one leader can be elected in any given term. Once elected, the leader appends client commands to its local log and replicates them via AppendEntries RPCs; an entry is committed once stored on a majority of servers, and the Leader Completeness Property guarantees that every future leader contains all committed entries.
)",
    R"(Modern GPU memory hierarchies require balancing arithmetic intensity against global memory bandwidth. A matrix-vector multiplication at batch size one reads every weight element once per token, making decoding strictly memory-bandwidth bound. By contrast, prompt prefill multiplies weights against hundreds or thousands of token activations simultaneously, exposing high reuse in on-chip SRAM and tensor cores. Quantizing weights from 16-bit floating point to 3-bit or 4-bit block formats reduces global memory traffic by four to five times, directly accelerating single-user generation speed while freeing gigabytes of video memory for extended key-value caches. Preserving model accuracy at low bit-widths depends on capturing the second-order sensitivity of activations: channels with large activation variance or strong cross-channel correlation carry disproportionate weight in the output distribution and must be protected through pre-quantization orthogonal rotation and Hessian-aware error compensation.
)",
    R"(The geological history of sedimentary basins records both tectonic subsidence and climatic cycles across tens of millions of years. Coarse-grained alluvial fans accumulate along active fault scarps where steep gradients transport cobbles and sand during seasonal flash floods. Further down-basin, braided rivers transition into meandering floodplains characterized by point-bar sand bodies encased in fine overbank mudstones. When relative sea level rises faster than sediment supply, marine transgressions blanket coastal plains with organic-rich shales and carbonate platforms. Stratigraphic correlation combines biostratigraphy, magnetostratigraphy, radiometric ash-bed dating, and seismic reflection profiles to reconstruct paleogeography and predict subsurface reservoir geometry.
)",
    R"(In precision optical metrology, interferometers measure sub-nanometer surface deviations by splitting a coherent beam into reference and test paths and recombining them on a detector array. Phase-shifting interferometry steps the reference mirror by known fractions of a wavelength—typically pi/2 radians per frame—allowing pixel-wise phase unwrapping immune to static intensity variations. Environmental isolation is equally critical: air turbulence introduces refractive index fluctuations along the optical path, while acoustic vibration blurs fringe contrast. Enclosing the cavity in a damped granite housing and averaging multiple fast exposures routinely achieves repeatability better than lambda/200 across 300-millimeter optics.
)",
};

static const char * kMathSeeds[] = {
    R"(Theorem (Block Reverse Cholesky for Optimal Error Feedback): Let H in R^{K x K} be a symmetric positive definite activation covariance matrix H = X^T X + lambda I, partitioned into B contiguous column blocks of size b. We seek an upper block-unit-triangular matrix U and block-diagonal Schur complements S = diag(S_1, ..., S_B) such that H = U S U^T. Processing blocks in reverse order from k = B down to 1:
  1. The current trailing principal submatrix H_{k,k} defines the exact Schur complement S_k = H_{k,k}.
  2. The optimal linear predictor of block k's quantization error onto earlier blocks j < k satisfies U_{j,k} = H_{j,k} S_k^{-1}.
  3. Eliminating block k updates the leading submatrix by the symmetric rank-b downdate H_{1:k-1, 1:k-1} <- H_{1:k-1, 1:k-1} - U_{1:k-1, k} H_{k, 1:k-1}.
Because every intermediate Schur complement remains symmetric positive definite, minimizing tr((W - Q) H (W - Q)^T) sequentially from block B to block 1 decouples across blocks: each block k quantizes the compensated target W_k + sum_{m > k} (W_m - Q_m) U_{k,m}^T under its local quadratic metric S_k.
)",
    R"(Problem: A manufacturing line produces components whose lengths follow a normal distribution with mean mu = 25.00 mm and standard deviation sigma = 0.04 mm. Specifications require lengths within [24.90, 25.10] mm.
Solution:
1. Compute the standardized z-score for the tolerance limits:
   z = (25.10 - 25.00) / 0.04 = 0.10 / 0.04 = 2.50.
2. Using the standard normal cumulative distribution function Phi(2.50) = 0.99379, the probability a randomly selected part falls inside tolerance is:
   P(|X - mu| <= 0.10) = 2 * Phi(2.50) - 1 = 2 * 0.99379 - 1 = 0.98758 (98.76%).
3. The expected defect rate is 1 - 0.98758 = 0.01242, or approximately 12.4 parts per thousand.
4. Process capability index Cp = (USL - LSL) / (6 * sigma) = 0.20 / 0.24 = 0.833. To achieve Six Sigma capability (Cp >= 1.33), sigma must be reduced to at most 0.20 / (6 * 1.33) = 0.025 mm.
)",
    R"(Derivation of Kullback-Leibler Divergence under Small Logit Perturbations:
Let p_i = softmax(z)_i be the teacher next-token distribution over vocabulary V, and let q_i = softmax(z + delta)_i be the quantized student distribution for a small logit error vector delta in R^V.
Expanding log q_i = (z_i + delta_i) - log sum_j exp(z_j + delta_j) to second order around delta = 0:
  log sum_j exp(z_j + delta_j) = log Z + E_p[delta] + (1/2) Var_p(delta) + O(||delta||^3).
Therefore:
  D_KL(p || q) = sum_i p_i (log p_i - log q_i)
               = (1/2) Var_p(delta) + O(||delta||^3)
               = (1/2) delta^T (diag(p) - p p^T) delta + O(||delta||^3).
This confirms that near the teacher distribution, next-token KL divergence equals one-half the Fisher information quadratic form of the logit error, and scales quadratically with the RMS weight quantization error of each layer.
)",
};

} // namespace

std::string build_default_calibration_corpus(size_t min_bytes) {
    constexpr size_t n_code  = sizeof(kCodeSeeds) / sizeof(kCodeSeeds[0]);
    constexpr size_t n_agent = sizeof(kAgenticSeeds) / sizeof(kAgenticSeeds[0]);
    constexpr size_t n_prose = sizeof(kProseAndRagSeeds) / sizeof(kProseAndRagSeeds[0]);
    constexpr size_t n_math  = sizeof(kMathSeeds) / sizeof(kMathSeeds[0]);

    static const char * kTopics[] = {
        "memory allocator", "query planner", "distributed consensus", "kernel scheduler",
        "quantization pipeline", "graph compiler", "tensor storage", "network proxy",
        "cache eviction", "index compaction", "checkpoint recovery", "stream parser",
        "numerical solver", "telemetry aggregator", "packet router", "build orchestration",
    };
    constexpr size_t n_topics = sizeof(kTopics) / sizeof(kTopics[0]);

    std::string out;
    out.reserve(min_bytes + 8192u);

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    auto next_u64 = [&]() -> uint64_t {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        return rng * 2685821657736338717ULL;
    };

    size_t round = 0;
    while (out.size() < min_bytes) {
        const size_t t_idx = (round + (size_t) (next_u64() % n_topics)) % n_topics;
        const uint32_t id  = (uint32_t) (1000u + (next_u64() % 9000u));
        const uint32_t ver = (uint32_t) (1u + (round % 19u));

        // Interleave all 4 domains cleanly with varied contextual headers and parameters so
        // activations span coding, JSON/tool-use, technical prose, and math evenly across chunks.
        out += "\n### Section " + std::to_string(round + 1) + " — " + kTopics[t_idx] +
               " (rev " + std::to_string(ver) + ", ref #" + std::to_string(id) + ")\n\n";
        out += kCodeSeeds[(round + (size_t) (next_u64() % n_code)) % n_code];
        out += "\n";
        out += kAgenticSeeds[(round + (size_t) (next_u64() % n_agent)) % n_agent];
        out += "\n";
        out += kProseAndRagSeeds[(round + (size_t) (next_u64() % n_prose)) % n_prose];
        out += "\n";
        out += kMathSeeds[(round + (size_t) (next_u64() % n_math)) % n_math];
        out += "\n";
        ++round;
    }

    return out;
}

} // namespace amp
