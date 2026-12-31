#include "amp_default_calib.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace amp {

namespace {

// =================================================================================================
// 1. Coding Domain Seeds (40% target share): C++20/CUDA, Python, Rust, Go, TypeScript, SQL, Diffs
// =================================================================================================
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
    R"(package scheduler

import (
    "context"
    "errors"
    "sync"
    "time"
)

type Job struct {
    ID       string
    Priority int
    Run      func(context.Context) error
}

type BoundedPool struct {
    mu      sync.Mutex
    sem     chan struct{}
    pending map[string]time.Time
}

func NewBoundedPool(maxConcurrent int) *BoundedPool {
    if maxConcurrent < 1 {
        maxConcurrent = 1
    }
    return &BoundedPool{
        sem:     make(chan struct{}, maxConcurrent),
        pending: make(map[string]time.Time),
    }
}

func (p *BoundedPool) Submit(ctx context.Context, job Job) error {
    p.mu.Lock()
    if _, exists := p.pending[job.ID]; exists {
        p.mu.Unlock()
        return errors.New("duplicate job id: " + job.ID)
    }
    p.pending[job.ID] = time.Now()
    p.mu.Unlock()

    select {
    case p.sem <- struct{}{}:
        defer func() {
            <-p.sem
            p.mu.Lock()
            delete(p.pending, job.ID)
            p.mu.Unlock()
        }()
        return job.Run(ctx)
    case <-ctx.Done():
        p.mu.Lock()
        delete(p.pending, job.ID)
        p.mu.Unlock()
        return ctx.Err()
    }
}
)",
    R"(// TypeScript incremental dependency graph topological sorter with cycle diagnostics.
export interface BuildNode {
  readonly id: string;
  readonly deps: readonly string[];
  readonly contentHash: string;
}

export function resolveBuildOrder(nodes: readonly BuildNode[]): string[] {
  const byId = new Map<string, BuildNode>(nodes.map((n) => [n.id, n]));
  const state = new Map<string, 0 | 1 | 2>();
  const order: string[] = [];
  const stack: string[] = [];

  const visit = (id: string): void => {
    const st = state.get(id) ?? 0;
    if (st === 2) return;
    if (st === 1) {
      const idx = stack.indexOf(id);
      const cycle = [...stack.slice(idx), id].join(" -> ");
      throw new Error(`Dependency cycle detected: ${cycle}`);
    }
    state.set(id, 1);
    stack.push(id);
    const node = byId.get(id);
    if (!node) throw new Error(`Unknown build target: ${id}`);
    for (const dep of node.deps) {
      visit(dep);
    }
    stack.pop();
    state.set(id, 2);
    order.push(id);
  };

  for (const n of nodes) {
    visit(n.id);
  }
  return order;
}
)",
    R"(--- a/src/cache/page_pool.cpp
+++ b/src/cache/page_pool.cpp
@@ -142,14 +142,19 @@ PageHandle PagePool::acquire(uint32_t seq_id, uint32_t logical_page) {
     std::lock_guard<std::mutex> lock(mu_);
     if (free_list_.empty()) {
         if (!evict_lru_unpinned()) {
-            return PageHandle::invalid();
+            ++stats_.oom_rejections;
+            return PageHandle::invalid();
         }
     }
     const uint32_t phys = free_list_.back();
     free_list_.pop_back();
-    entries_[phys] = {seq_id, logical_page, 1u, ++clock_tick_};
+    PageEntry & e = entries_[phys];
+    e.seq_id       = seq_id;
+    e.logical_page = logical_page;
+    e.pin_count    = 1u;
+    e.last_tick    = ++clock_tick_;
+    lookup_[{seq_id, logical_page}] = phys;
     ++stats_.active_pages;
     return PageHandle{phys};
 }
)",
    R"(// Warp-level row RMS normalization kernel in CUDA with vectorized float4 loads.
#include <cuda_runtime.h>
#include <math.h>

__global__ void rms_norm_f32_kernel(
        const float * __restrict__ x,
        const float * __restrict__ weight,
        float * __restrict__ y,
        int n_cols,
        float eps) {
    const int row = blockIdx.x;
    const float * xr = x + (size_t) row * n_cols;
    float * yr       = y + (size_t) row * n_cols;

    float sum_sq = 0.0f;
    for (int c = threadIdx.x; c < n_cols; c += blockDim.x) {
        const float v = xr[c];
        sum_sq = fmaf(v, v, sum_sq);
    }
    __shared__ float smem[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
    }
    if (lane == 0) smem[warp] = sum_sq;
    __syncthreads();

    float total = 0.0f;
    if (threadIdx.x < (blockDim.x >> 5)) total = smem[threadIdx.x];
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_xor_sync(0xffffffffu, total, off);
    }
    const float inv_rms = rsqrtf(total / (float) n_cols + eps);
    for (int c = threadIdx.x; c < n_cols; c += blockDim.x) {
        yr[c] = xr[c] * inv_rms * weight[c];
    }
}
)",
};

// =================================================================================================
// 2. Agentic Domain Seeds (25% target share): <think> planning, tool calls, diffs, multi-model traces
// =================================================================================================
static const char * kAgenticSeeds[] = {
    R"(User: Inspect the repository build failure in the CUDA matrix multiplication test, identify the root cause, and propose a minimal patch.
Agent: <think>
Let's reproduce the exact failing test first and capture the row/col index where the mismatch happens. A zero output at row 129 with M=257 strongly hints at a truncated grid dimension when M is not a multiple of the tile height (128). I should run ctest and then inspect the kernel launch grid.
</think>
I will inspect the failing test output and the kernel launch configuration first.
<tool_call>{"name": "run_command", "arguments": {"cmd": "ctest --output-on-failure -R test_gemm_tiled"}}</tool_call>
<tool_result>{"exit_code": 1, "stdout": "FAIL: mismatch at row=129 col=412 expected=0.148291 got=0.000000 (M=257, N=512, K=1024)\n"}</tool_result>
Agent: <think>
Row 129 got 0.0 while expected is 0.148291, and M=257 = 2*128 + 1. Let's inspect `src/gemm_tiled.cu` lines 40-75 to verify `grid.x`.
</think>
Notice the failure occurs at row 129 when M=257 is not divisible by the tile height 128. Let me inspect the grid calculation in `src/gemm_tiled.cu`.
<tool_call>{"name": "read_file", "arguments": {"path": "src/gemm_tiled.cu", "start_line": 40, "end_line": 75}}</tool_call>
<tool_result>{"content": "dim3 grid(M / 128, (N + 127) / 128);\ndim3 block(256);\ngemm_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);\n"}</tool_result>
Agent: Found the bug: `grid.x` uses truncating integer division `M / 128` instead of `(M + 127) / 128`, dropping the final partial tile when `M % 128 != 0`. The fix is to change `grid.x` to `(M + 127) / 128` and keep the existing bounds guard `if (row < M && col < N)` inside the epilogue store.
)",
    R"(User: Compare the three storage nodes in the cluster inventory and draft a JSON migration plan moving shards off any node above 85% utilization.
Agent: <think>
We need exact per-node disk utilization and shard inventory before planning moves. Once we identify nodes over 85%, we should balance destination nodes so no node exceeds 75% after migration and verify checksums on every move.
</think>
Fetching current disk metrics across storage nodes.
<tool_call>{"name": "query_metrics", "arguments": {"service": "shard-store", "metrics": ["disk_used_pct", "iops_p99", "free_gib"]}}</tool_call>
<tool_result>{"nodes": [{"id": "nvme-01", "disk_used_pct": 91.4, "free_gib": 312, "shards": ["s00", "s04", "s09", "s12"]}, {"id": "nvme-02", "disk_used_pct": 54.2, "free_gib": 1680, "shards": ["s01", "s05"]}, {"id": "nvme-03", "disk_used_pct": 48.7, "free_gib": 1890, "shards": ["s02", "s06"]}]}</tool_result>
Agent: Here is the balanced migration plan keeping every node below 75% utilization:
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
Agent: <think>
Let's extract timestamps in chronological order, separate proximate cause (connection pool timeout mismatch) from symptoms (queue buildup, health probe failures, HTTP 503), and tie each preventive control directly to a failure mechanism.
</think>
Reviewing the service logs from 14:00 to 15:30 UTC:
1. 14:12 UTC — Canary rollout of worker image v4.18.2 increased connection pool timeout from 2s to 30s without raising upstream max_connections.
2. 14:19 UTC — Queue depth grew from 18 to 4,200 pending requests as stalled workers held idle database sockets open.
3. 14:24 UTC — Health check probe timed out on 6 of 12 pods; load balancer began shedding traffic with HTTP 503.
4. 14:31 UTC — Rollback to v4.18.1 restored p99 latency to 42 ms within 90 seconds.

Preventive controls:
- Enforce a CI invariant checking `worker_replicas * pool_max_size <= 0.8 * db_max_connections`.
- Split liveness probes (process responsive) from readiness probes (downstream pool saturation).
- Cap queue wait latency at 1,500 ms with explicit backpressure rather than unbounded socket accumulation.
)",
    R"(User: Our asynchronous checkpoint writer occasionally leaves zero-byte files after a power loss. Audit the writer and patch it to be crash-safe on both Linux and Windows.
Agent: <think>
Zero-byte files after crash almost always happen when code truncates the target file directly instead of writing to a unique temp file in the same directory, flushing + fsyncing the file descriptor, closing it, atomically renaming over the destination, and fsyncing the parent directory on POSIX. Let's inspect the current implementation.
</think>
<tool_call>{"name": "read_file", "arguments": {"path": "src/io/checkpoint.cpp", "start_line": 1, "end_line": 60}}</tool_call>
<tool_result>{"content": "bool write_ckpt(const std::string & path, const void * data, size_t len) {\n  FILE * fp = fopen(path.c_str(), \"wb\");\n  if (!fp) return false;\n  fwrite(data, 1, len, fp);\n  fclose(fp);\n  return true;\n}\n"}</tool_result>
Agent: <think>
Confirmed: `fopen(..., "wb")` truncates the existing checkpoint immediately and never calls `fsync` or atomic rename. Patch steps:
1. Write to `path + ".tmp." + pid + "." + counter` in the same directory.
2. Check `fwrite` return count and `fflush(fp) == 0`.
3. Call `fsync(fileno(fp))` on POSIX or `_commit(_fileno(fp))` on Windows before `fclose`.
4. Atomically replace using `rename()` on POSIX or `MoveFileExW(..., MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)` on Windows.
</think>
<tool_call>{"name": "edit_file", "arguments": {"path": "src/io/checkpoint.cpp", "summary": "Write to unique temp file, flush+fsync, and atomically rename"}}</tool_call>
<tool_result>{"ok": true}</tool_result>
Patched `write_ckpt` to write to a sibling temporary file, verify full write + `fsync`/`_commit`, and perform an atomic replace so existing checkpoints are never truncated on crash.
)",
};

struct AgenticTurnSpec {
    const char * role;
    const char * content;
};

struct AgenticTraceSpec {
    const AgenticTurnSpec * turns;
    size_t n_turns;
};

// Multi-turn agentic tool-recovery traces (turns 5-20): error handling, JSON schema repair, retry, and verification.
static const AgenticTurnSpec kTraceToolSchemaRecovery[] = {
    { "user", "Run the distributed KV cache integrity check across shards 0..3 and repair any stale manifest entry." },
    { "assistant", "<think>\nLet's invoke check_shards on shards 0..3 first using JSON arguments.\n</think>\nI will check the shard manifests first.\n<tool_call>{\"name\": \"check_shards\", \"arguments\": {\"shards\": \"0-3\"}}</tool_call>" },
    { "user", "<tool_result>{\"error\": \"schema_validation_failed\", \"details\": \"field 'shards' must be array<int>, missing required field 'verify_crc' (bool)\"}</tool_result>" },
    { "assistant", "<think>\nThe schema requires 'shards' as an array of integers and boolean 'verify_crc'. Let's repair the JSON payload and retry.\n</think>\n<tool_call>{\"name\": \"check_shards\", \"arguments\": {\"shards\": [0, 1, 2, 3], \"verify_crc\": true}}</tool_call>" },
    { "user", "<tool_result>{\"status\": \"mismatch\", \"bad_shards\": [2], \"shard_2\": {\"expected_crc\": \"9f4a1c02\", \"actual_crc\": \"9f4a1c02\", \"manifest_state\": \"PENDING\"}}</tool_result>" },
    { "assistant", "<think>\nShard 2 CRC matches disk (9f4a1c02) cleanly, only manifest_state is stuck at PENDING after a restart. Let's inspect the lock status before updating.\n</think>\n<tool_call>{\"name\": \"inspect_manifest\", \"arguments\": {\"shard\": 2}}</tool_call>" },
    { "user", "<tool_result>{\"error\": \"timeout_ms\", \"message\": \"store lock busy (holder pid=48192 exited 42s ago); pass stale_lock_ttl_ms >= 10000\"}</tool_result>" },
    { "assistant", "<think>\nHolder pid exited 42s ago; pass stale_lock_ttl_ms=10000 to inspect_manifest safely.\n</think>\n<tool_call>{\"name\": \"inspect_manifest\", \"arguments\": {\"shard\": 2, \"stale_lock_ttl_ms\": 10000}}</tool_call>" },
    { "user", "<tool_result>{\"shard\": 2, \"bytes\": 4294967296, \"crc32c\": \"9f4a1c02\", \"manifest_state\": \"PENDING\"}</tool_result>" },
    { "assistant", "<think>\nAll 4 GiB and CRC 9f4a1c02 verified intact. Let's transition shard 2 to COMMITTED atomically.\n</think>\n<tool_call>{\"name\": \"commit_manifest\", \"arguments\": {\"shard\": 2, \"expected_crc\": \"9f4a1c02\", \"new_state\": \"COMMITTED\"}}</tool_call>" },
    { "user", "<tool_result>{\"ok\": true, \"shard\": 2, \"manifest_state\": \"COMMITTED\"}</tool_result>" },
    { "assistant", "<think>\nNow re-run check_shards across all four shards to confirm clean convergence.\n</think>\n<tool_call>{\"name\": \"check_shards\", \"arguments\": {\"shards\": [0, 1, 2, 3], \"verify_crc\": true}}</tool_call>" },
    { "user", "<tool_result>{\"status\": \"ok\", \"healthy_shards\": [0, 1, 2, 3]}</tool_result>" },
    { "assistant", "Verified shards 0..3 with CRC32C enabled. Shard 2 had a matching checksum (`9f4a1c02`) but an uncommitted manifest after a stale process exit; reclaimed the expired lock and transitioned shard 2 to `COMMITTED`. All 4 shards now pass verification." },
};

static const AgenticTurnSpec kTraceCompileAndPathRecovery[] = {
    { "user", "Fix the OutOfBounds error in the paged attention metadata packer and verify CPU + syntax tests pass." },
    { "assistant", "<think>\nFirst locate where paged attention metadata is packed. Let's search inside src/.\n</think>\n<tool_call>{\"name\": \"grep_search\", \"arguments\": {\"pattern\": \"pack_kv_block_table\", \"dir\": \"src/kv\"}}</tool_call>" },
    { "user", "<tool_result>{\"error\": \"enoent\", \"message\": \"directory 'src/kv' does not exist; try repo root '.'\"}</tool_result>" },
    { "assistant", "<think>\nPath src/kv didn't exist; widen search to '.'.\n</think>\n<tool_call>{\"name\": \"grep_search\", \"arguments\": {\"pattern\": \"pack_kv_block_table\", \"dir\": \".\"}}</tool_call>" },
    { "user", "<tool_result>{\"matches\": [{\"file\": \"src/llama-kv-cache.cpp\", \"line\": 418}]}</tool_result>" },
    { "assistant", "<think>\nFound at src/llama-kv-cache.cpp:418. Read lines 405..455.\n</think>\n<tool_call>{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/llama-kv-cache.cpp\", \"start_line\": 405, \"end_line\": 455}}</tool_call>" },
    { "user", "<tool_result>{\"content\": \"for (int b = 0; b <= n_blocks; ++b) {\\n  table[seq * max_blocks + b] = cells[b].block_id;\\n}\"}</tool_result>" },
    { "assistant", "<think>\nClassic off-by-one loop condition `b <= n_blocks` writing 1 element past `n_blocks` (and out of bounds when `n_blocks == max_blocks`). Let's apply a minimal edit.\n</think>\n<tool_call>{\"name\": \"edit_file\", \"arguments\": {\"path\": \"src/llama-kv-cache.cpp\", \"old\": \"b <= n_blocks\", \"new\": \"b < n_blocks\"}}</tool_call>" },
    { "user", "<tool_result>{\"ok\": true}</tool_result>" },
    { "assistant", "<think>\nRun test-kv-cache unit tests to verify the fix.\n</think>\n<tool_call>{\"name\": \"run_command\", \"arguments\": {\"cmd\": \"ctest --output-on-failure -R test-kv-cache\"}}</tool_call>" },
    { "user", "<tool_result>{\"exit_code\": 1, \"stderr\": \"error: test-kv-cache build target stale; run cmake --build build --target test-kv-cache first\"}</tool_result>" },
    { "assistant", "<think>\nRebuild test-kv-cache target before re-running ctest.\n</think>\n<tool_call>{\"name\": \"run_command\", \"arguments\": {\"cmd\": \"cmake --build build --target test-kv-cache -j8 && ./build/bin/test-kv-cache\"}}</tool_call>" },
    { "user", "<tool_result>{\"exit_code\": 0, \"stdout\": \"ALL 24 KV CACHE TESTS PASSED\\n\"}</tool_result>" },
    { "assistant", "Fixed the off-by-one loop bound (`b <= n_blocks` -> `b < n_blocks`) inside `pack_kv_block_table` in `src/llama-kv-cache.cpp:418`. Rebuilt `test-kv-cache` and confirmed all 24 tests pass." },
};

// Synthetic software-engineering agent traces featuring full JSON tool schemas, XML parameter tags,
// structured observations, and multi-step edit/test recovery (zero eval text, targets positions 64-256).
static const AgenticTurnSpec kTraceSchemaAndXmlShell[] = {
    { "system", R"(You are a software engineering assistant with access to the following tools.
Tools JSON schema:
[{"type":"function","function":{"name":"execute_bash","description":"Execute a shell command in the workspace and return stdout, stderr, and exit_code.","parameters":{"type":"object","properties":{"command":{"type":"string","description":"Bash command to execute."},"timeout_sec":{"type":"integer","description":"Optional timeout in seconds.","default":60}},"required":["command"]}}},{"type":"function","function":{"name":"str_replace_editor","description":"View, create, or replace exact unique text inside a file.","parameters":{"type":"object","properties":{"command":{"type":"string","enum":["view","create","str_replace","insert"]},"path":{"type":"string","description":"Absolute file path."},"view_range":{"type":"array","items":{"type":"integer"}},"old_str":{"type":"string"},"new_str":{"type":"string"},"file_text":{"type":"string"}},"required":["command","path"]}}},{"type":"function","function":{"name":"finish","description":"Complete the task and present a concise summary.","parameters":{"type":"object","properties":{"message":{"type":"string"}},"required":["message"]}}}]
When calling a tool, emit XML tags: <function=NAME><parameter=KEY>VALUE</parameter></function>.)" },
    { "user", "Investigate why parse_duration rejects '15m30s' in /workspace/pkg/timing.py and fix it with a regression test." },
    { "assistant", "<think>\nLet's view /workspace/pkg/timing.py and check existing tests using str_replace_editor and execute_bash.\n</think>\n<function=str_replace_editor><parameter=command>view</parameter><parameter=path>/workspace/pkg/timing.py</parameter><parameter=view_range>[1, 120]</parameter></function>" },
    { "user", "<observation>1\timport re\n2\t_UNIT = {'s': 1, 'm': 60, 'h': 3600}\n3\tdef parse_duration(text: str) -> int:\n4\t    m = re.fullmatch(r'(\\d+)([smh])', text.strip())\n5\t    if not m:\n6\t        raise ValueError(f'bad duration: {text}')\n7\t    return int(m.group(1)) * _UNIT[m.group(2)]\n</observation>" },
    { "assistant", "<think>\n`re.fullmatch(r'(\\d+)([smh])', ...)` accepts only a single unit component, so compound strings like '15m30s' raise ValueError. Replace with a compound parser that validates the entire string is consumed by non-empty (value, unit) pairs in descending unit order or arbitrary sum.\n</think>\n<function=str_replace_editor><parameter=command>str_replace</parameter><parameter=path>/workspace/pkg/timing.py</parameter><parameter=old_str>def parse_duration(text: str) -> int:\n    m = re.fullmatch(r'(\\d+)([smh])', text.strip())\n    if not m:\n        raise ValueError(f'bad duration: {text}')\n    return int(m.group(1)) * _UNIT[m.group(2)]</parameter><parameter=new_str>def parse_duration(text: str) -> int:\n    s = text.strip()\n    if not s or not re.fullmatch(r'(?:\\d+[smh])+', s):\n        raise ValueError(f'bad duration: {text}')\n    return sum(int(n) * _UNIT[u] for n, u in re.findall(r'(\\d+)([smh])', s))</parameter></function>" },
    { "user", "<observation>The file /workspace/pkg/timing.py has been edited successfully.</observation>" },
    { "assistant", "<think>\nNow run pytest to verify existing tests and exercise '15m30s' plus invalid inputs.\n</think>\n<function=execute_bash><parameter=command>python3 -m pytest -q tests/test_timing.py && python3 -c \"from pkg.timing import parse_duration; assert parse_duration('15m30s') == 930; print('ok')\"</parameter><parameter=timeout_sec>30</parameter></function>" },
    { "user", "<observation>6 passed in 0.14s\nok\n[Command finished with exit code 0]</observation>" },
    { "assistant", "<function=finish><parameter=message>Updated parse_duration in /workspace/pkg/timing.py to accept compound duration strings such as '15m30s' (930 s) while rejecting empty or malformed inputs. All 6 timing tests and assertion checks pass.</parameter></function>" },
};

static const AgenticTurnSpec kTraceJsonToolsSchemaPatch[] = {
    { "system", R"(Available functions (strict JSON Schema draft-07):
{"tools":[{"type":"function","function":{"name":"search_code","description":"Regex search over repository files.","parameters":{"type":"object","properties":{"query":{"type":"string"},"glob":{"type":"string"},"max_results":{"type":"integer","minimum":1,"maximum":100}},"required":["query"]}}},{"type":"function","function":{"name":"apply_patch","description":"Apply a unified diff patch to repository files.","parameters":{"type":"object","properties":{"patch":{"type":"string"},"dry_run":{"type":"boolean","default":false}},"required":["patch"]}}},{"type":"function","function":{"name":"run_tests","description":"Execute a targeted test suite.","parameters":{"type":"object","properties":{"target":{"type":"string"},"env":{"type":"object","additionalProperties":{"type":"string"}}},"required":["target"]}}}]})" },
    { "user", "Fix the retry backoff overflow in client/http_retry.py when attempt >= 40 and verify run_tests passes." },
    { "assistant", "<think>\nLet's locate the backoff formula in client/http_retry.py.\n</think>\n<tool_call>{\"name\":\"search_code\",\"arguments\":{\"query\":\"def compute_backoff\",\"glob\":\"client/*.py\",\"max_results\":10}}</tool_call>" },
    { "user", "<tool_response>{\"results\":[{\"path\":\"client/http_retry.py\",\"line\":28,\"text\":\"def compute_backoff(attempt: int, base: float = 0.25, cap: float = 30.0) -> float:\\n    return min(cap, base * (2 ** attempt))\"}]}</tool_response>" },
    { "assistant", "<think>\nRaising `2 ** attempt` when `attempt` is huge wastes work or overflows float conversion (`OverflowError: int too large to convert to float` when attempt >= 1024). Cap the exponent before exponentiating.\n</think>\n<tool_call>{\"name\":\"apply_patch\",\"arguments\":{\"patch\":\"--- a/client/http_retry.py\\n+++ b/client/http_retry.py\\n@@ -27,2 +27,4 @@\\n def compute_backoff(attempt: int, base: float = 0.25, cap: float = 30.0) -> float:\\n-    return min(cap, base * (2 ** attempt))\\n+    if attempt <= 0:\\n+        return min(cap, base)\\n+    return min(cap, base * (2 ** min(attempt, 30)))\\n\",\"dry_run\":false}}</tool_call>" },
    { "user", "<tool_response>{\"applied\":true,\"hunks\":1,\"files\":[\"client/http_retry.py\"]}</tool_response>" },
    { "assistant", "<think>\nExecute the retry test target and confirm zero failures.\n</think>\n<tool_call>{\"name\":\"run_tests\",\"arguments\":{\"target\":\"tests/test_http_retry.py\",\"env\":{\"PYTHONHASHSEED\":\"0\"}}}</tool_call>" },
    { "user", "<tool_response>{\"exit_code\":0,\"passed\":12,\"failed\":0,\"duration_ms\":184}</tool_response>" },
    { "assistant", "Clamped the exponent in `compute_backoff` (`client/http_retry.py:28`) to `min(attempt, 30)` and guarded `attempt <= 0`. `tests/test_http_retry.py` passed (12/12, 0 failed)." },
};

static const AgenticTraceSpec kAgenticMultiTurnTraces[] = {
    { kTraceToolSchemaRecovery,    sizeof(kTraceToolSchemaRecovery)    / sizeof(kTraceToolSchemaRecovery[0])    },
    { kTraceCompileAndPathRecovery, sizeof(kTraceCompileAndPathRecovery) / sizeof(kTraceCompileAndPathRecovery[0]) },
    { kTraceSchemaAndXmlShell,     sizeof(kTraceSchemaAndXmlShell)     / sizeof(kTraceSchemaAndXmlShell[0])     },
    { kTraceJsonToolsSchemaPatch,  sizeof(kTraceJsonToolsSchemaPatch)  / sizeof(kTraceJsonToolsSchemaPatch[0])  },
};

// =================================================================================================
// 3. General Knowledge & Math Seeds (20% target share): STEM, math derivations, biomed, physics
// =================================================================================================
static const char * kKnowledgeSeeds[] = {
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
    R"(Cellular oxidative phosphorylation couples electron transport across the inner mitochondrial membrane to adenosine triphosphate synthesis. NADH dehydrogenase (Complex I) transfers two electrons from NADH to ubiquinone while translocating four protons into the intermembrane space. Succinate dehydrogenase (Complex II) oxidizes succinate to fumarate without proton pumping, feeding additional electrons into the ubiquinone pool. Cytochrome bc1 (Complex III) executes the Q-cycle, transferring electrons to cytochrome c and pumping four protons per pair of electrons. Finally, cytochrome c oxidase (Complex IV) reduces molecular oxygen to water. The resulting electrochemical proton gradient—composed of both membrane potential and pH difference—drives rotary catalysis in F1F0-ATP synthase, yielding roughly 30 to 32 ATP molecules per completely oxidized glucose molecule.
)",
    R"(The geological history of sedimentary basins records both tectonic subsidence and climatic cycles across tens of millions of years. Coarse-grained alluvial fans accumulate along active fault scarps where steep gradients transport cobbles and sand during seasonal flash floods. Further down-basin, braided rivers transition into meandering floodplains characterized by point-bar sand bodies encased in fine overbank mudstones. When relative sea level rises faster than sediment supply, marine transgressions blanket coastal plains with organic-rich shales and carbonate platforms. Stratigraphic correlation combines biostratigraphy, magnetostratigraphy, radiometric ash-bed dating, and seismic reflection profiles to reconstruct paleogeography and predict subsurface reservoir geometry.
)",
    R"(In precision optical metrology, interferometers measure sub-nanometer surface deviations by splitting a coherent beam into reference and test paths and recombining them on a detector array. Phase-shifting interferometry steps the reference mirror by known fractions of a wavelength—typically pi/2 radians per frame—allowing pixel-wise phase unwrapping immune to static intensity variations. Environmental isolation is equally critical: air turbulence introduces refractive index fluctuations along the optical path, while acoustic vibration blurs fringe contrast. Enclosing the cavity in a damped granite housing and averaging multiple fast exposures routinely achieves repeatability better than lambda/200 across 300-millimeter optics.
)",
};

// =================================================================================================
// 4. RAG / Multi-Document Grounded Retrieval Seeds (15% target share)
// =================================================================================================
static const char * kRagSeeds[] = {
    R"([Document 1 — Distributed Consensus Architecture Note, rev 2025-09]
Distributed consensus protocols such as Raft separate leader election, log replication, and safety invariants into distinct, auditable subproblems. Every server operates in one of three states: follower, candidate, or leader. Time is partitioned into monotonically increasing terms that act as a logical clock. A candidate wins leadership only after obtaining votes from a strict majority of cluster members, ensuring at most one leader per term. Once elected, the leader appends client commands to its local log and replicates them via AppendEntries RPCs; an entry is committed once stored on a majority of servers.

[Document 2 — Cluster Quorum Operations Runbook, rev 2026-02]
For a 5-node Raft cluster, write availability requires at least 3 healthy voting members (quorum = floor(5/2) + 1 = 3). Replacing a failed node must be performed as a two-step joint-consensus membership change: add the replacement learner until its log lag is below 1,000 entries, promote it to voter, and only then remove the decommissioned peer. Never drop two voters simultaneously during maintenance windows.

Question: In a 5-node Raft cluster, what is the minimum number of healthy voters needed to commit writes, and what safe sequence should be followed to replace a failed node?
Answer: A 5-node Raft cluster requires at least 3 healthy voting members to commit writes [Document 2], matching Raft's strict majority rule for leader election and entry commitment [Document 1]. To replace a failed node safely, first join the replacement as a non-voting learner until its log lag falls below 1,000 entries, promote it to a voting member via joint consensus, and only then remove the failed peer [Document 2].
)",
    R"([Document A — GPU Memory Hierarchy Brief]
Modern GPU memory hierarchies require balancing arithmetic intensity against global memory bandwidth. A matrix-vector multiplication at batch size one reads every weight element once per token, making decoding strictly memory-bandwidth bound. By contrast, prompt prefill multiplies weights against hundreds or thousands of token activations simultaneously, exposing high reuse in on-chip SRAM and tensor cores. Quantizing weights from 16-bit floating point to 3-bit or 4-bit block formats reduces global memory traffic by four to five times, directly accelerating single-user generation speed while freeing gigabytes of video memory for extended key-value caches.

[Document B — Hardware Telemetry Sheet, Unit R3090]
Measured GDDR6X effective bandwidth: 936 GB/s at 300 W power cap; L2 cache capacity: 6 MB; FP16 Tensor Core peak (FP32 accumulate): 71 TFLOPS dense (142 TFLOPS sparse). Under 4-bit weight quantization (0.50 B/param), a 35B MoE model with 3.1B active parameters reads ~1.65 GB per decoded token, yielding a bandwidth ceiling near 560 tok/s before KV cache and attention overhead.

Question: Why does single-user decoding benefit proportionally from 4-bit weight quantization while long prompt prefill is governed differently? Cite both documents.
Answer: Single-user decoding executes matrix-vector multiplies at batch size one, reading every active weight once per token and making it strictly memory-bandwidth bound [Document A]. Reducing active weights to ~0.50 B/param cuts per-token global memory traffic roughly 4x—e.g. down to ~1.65 GB/token on a 3.1B-active MoE against 936 GB/s GDDR6X bandwidth [Document B]. Prompt prefill processes hundreds to thousands of tokens simultaneously, shifting execution toward compute and on-chip SRAM reuse on Tensor Cores [Document A].
)",
    R"([Document 1 — Thermal Chamber Qualification Report, Lot 884]
Continuous soak testing at 85 C ambient for 1,000 hours showed 0/64 solder-joint failures on SnAgCu alloy boards with 0.8 mm pitch BGAs. Mean junction temperature remained 11.4 C below the 125 C absolute maximum rating under 2.4 m/s forced airflow.

[Document 2 — Field RMA Summary Q3]
Three field returns from Lot 884 exhibited intermittent I2C clock-stretch faults after 140 days in unventilated ceiling enclosures where ambient temperature peaked at 68 C with 0 m/s airflow. Replacing the 4.7 kOhm pull-up resistors with 2.2 kOhm parts eliminated bus rise-time violations across all three boards.

Question: Were the Q3 field returns from Lot 884 caused by BGA solder fatigue?
Answer: No. Qualification testing confirmed zero BGA solder-joint failures even after 1,000 hours at 85 C [Document 1]. The three Q3 field returns were caused by I2C bus rise-time / clock-stretch violations in unventilated enclosures, which were resolved by changing the pull-up resistors from 4.7 kOhm to 2.2 kOhm [Document 2].
)",
};

static uint64_t xorshift64(uint64_t & state) {
    state ^= state >> 12;
    state ^= state << 25;
    state ^= state >> 27;
    return state * 2685821657736338717ULL;
}

static const char * kTopics[] = {
    "memory allocator", "query planner", "distributed consensus", "kernel scheduler",
    "quantization pipeline", "graph compiler", "tensor storage", "network proxy",
    "cache eviction", "index compaction", "checkpoint recovery", "stream parser",
    "numerical solver", "telemetry aggregator", "packet router", "build orchestration",
    "kv page table", "attention kernel", "async replication", "schema migration",
    "trace collector", "storage tiering", "vector index", "shader compiler",
};

static const char * system_prompt_for_domain(const std::string & domain, bool is_deep) {
    if (domain == "agentic") {
        return is_deep
            ? "You are an autonomous systems debugging agent operating across multi-step tool sessions. Verify schemas, inspect raw outputs on errors, and recover cleanly."
            : "You are a careful coding and tool-use agent. Reason concisely, invoke structured tools with valid JSON arguments, recover from errors, and report verified facts.";
    }
    if (domain == "coding") {
        return "You are a senior systems engineer writing clean, thread-safe, boundary-checked C++, CUDA, Python, Rust, TypeScript, Go, and SQL code.";
    }
    if (domain == "knowledge") {
        return "You are a rigorous STEM and mathematical researcher providing clear derivations and quantitative explanations.";
    }
    return "You are a precise retrieval analyst. Synthesize answers strictly from the provided source documents with accurate citations.";
}

// Parse legacy multi-turn "User: ...\nAgent: ..." or "<tool_call>...</tool_call>\n<tool_result>..." strings into alternating turns.
static std::vector<AmpChatTurn> split_agentic_seed_to_turns(const char * raw_seed) {
    std::vector<AmpChatTurn> out;
    const std::string s(raw_seed);
    std::string cur_role;
    std::string cur_body;
    auto flush_turn = [&]() {
        while (!cur_body.empty() && (cur_body.back() == '\n' || cur_body.back() == '\r')) cur_body.pop_back();
        if (!cur_role.empty() && !cur_body.empty()) {
            if (!out.empty() && out.back().role == cur_role) {
                out.back().content += "\n" + cur_body;
            } else {
                out.push_back({ cur_role, cur_body });
            }
        }
        cur_body.clear();
    };
    size_t pos = 0;
    while (pos < s.size()) {
        size_t nl = s.find('\n', pos);
        const std::string line = (nl == std::string::npos) ? s.substr(pos) : s.substr(pos, nl - pos);
        if (line.rfind("User: ", 0) == 0) {
            flush_turn();
            cur_role = "user";
            cur_body = line.substr(6);
        } else if (line.rfind("Agent: ", 0) == 0) {
            flush_turn();
            cur_role = "assistant";
            cur_body = line.substr(7);
        } else if (line.rfind("<tool_result>", 0) == 0) {
            flush_turn();
            out.push_back({ "user", line });
            cur_role = "assistant";
        } else {
            if (!cur_body.empty()) cur_body += "\n";
            cur_body += line;
        }
        pos = (nl == std::string::npos) ? s.size() : (nl + 1);
    }
    flush_turn();
    return out;
}

static void populate_domain_segment(
        const std::string & domain,
        size_t min_bytes,
        bool is_deep,
        uint64_t & rng,
        size_t & section_id,
        AmpCalibSegment & seg_out,
        const std::string & deep_header = "") {
    constexpr size_t n_code   = sizeof(kCodeSeeds) / sizeof(kCodeSeeds[0]);
    constexpr size_t n_agent  = sizeof(kAgenticSeeds) / sizeof(kAgenticSeeds[0]);
    constexpr size_t n_mt     = sizeof(kAgenticMultiTurnTraces) / sizeof(kAgenticMultiTurnTraces[0]);
    constexpr size_t n_know   = sizeof(kKnowledgeSeeds) / sizeof(kKnowledgeSeeds[0]);
    constexpr size_t n_rag    = sizeof(kRagSeeds) / sizeof(kRagSeeds[0]);
    constexpr size_t n_topics = sizeof(kTopics) / sizeof(kTopics[0]);

    seg_out.domain     = domain;
    seg_out.is_deep    = is_deep;
    seg_out.text.clear();
    seg_out.text.reserve(min_bytes + 4096u);
    if (!deep_header.empty()) seg_out.text += deep_header;
    seg_out.chat_turns.clear();
    seg_out.chat_turns.push_back({ "system", system_prompt_for_domain(domain, is_deep) });

    size_t agent_turn_cursor = 0;
    while (seg_out.text.size() < min_bytes) {
        const size_t t_idx = (section_id + (size_t) (xorshift64(rng) % n_topics)) % n_topics;
        const uint32_t id  = (uint32_t) (1000u + (xorshift64(rng) % 9000u));
        const uint32_t ver = (uint32_t) (1u + (section_id % 37u));
        const std::string topic_hdr =
            "Section " + std::to_string(section_id + 1) + " [" + domain + "] — " +
            kTopics[t_idx] + " (rev " + std::to_string(ver) + ", ref #" + std::to_string(id) + ")";

        if (domain == "agentic") {
            // Interleave long multi-turn tool-recovery traces (turns 5-20) and classic tool seeds cleanly!
            const bool pick_mt = ((agent_turn_cursor & 1u) == 0u);
            ++agent_turn_cursor;
            if (pick_mt) {
                const auto & tr = kAgenticMultiTurnTraces[(section_id + (size_t) (xorshift64(rng) % n_mt)) % n_mt];
                seg_out.text += "\n### " + topic_hdr + "\n\n";
                bool hdr_done = false;
                for (size_t ti = 0; ti < tr.n_turns; ++ti) {
                    std::string body = tr.turns[ti].content;
                    if (std::string(tr.turns[ti].role) == "system") {
                        // A trace's own system turn (its tool schema) joins the segment's leading system prompt:
                        // a system message in the middle of the conversation breaks user/assistant alternation
                        // and is rejected by many chat templates.
                        seg_out.chat_turns.front().content += "\n\n" + body;
                        seg_out.text += body + "\n";
                        continue;
                    }
                    if (!hdr_done && std::string(tr.turns[ti].role) == "user") {
                        body = "[" + topic_hdr + "]\n" + body;
                        hdr_done = true;
                    }
                    // Strictly alternate user / assistant turns
                    if (!seg_out.chat_turns.empty() && seg_out.chat_turns.back().role == tr.turns[ti].role) {
                        seg_out.chat_turns.back().content += "\n" + body;
                    } else {
                        seg_out.chat_turns.push_back({ tr.turns[ti].role, body });
                    }
                    seg_out.text += std::string(tr.turns[ti].role == std::string("user") ? "User: " : "Agent: ") + body + "\n";
                }
            } else {
                const char * raw = kAgenticSeeds[(section_id + (size_t) (xorshift64(rng) % n_agent)) % n_agent];
                seg_out.text += "\n### " + topic_hdr + "\n\n" + std::string(raw) + "\n";
                auto parsed = split_agentic_seed_to_turns(raw);
                for (size_t ti = 0; ti < parsed.size(); ++ti) {
                    if (ti == 0 && parsed[ti].role == "user") {
                        parsed[ti].content = "[" + topic_hdr + "]\n" + parsed[ti].content;
                    }
                    if (!seg_out.chat_turns.empty() && seg_out.chat_turns.back().role == parsed[ti].role) {
                        seg_out.chat_turns.back().content += "\n" + parsed[ti].content;
                    } else {
                        seg_out.chat_turns.push_back(std::move(parsed[ti]));
                    }
                }
            }
        } else if (domain == "coding") {
            const char * raw = kCodeSeeds[(section_id + (size_t) (xorshift64(rng) % n_code)) % n_code];
            seg_out.text += "\n### " + topic_hdr + "\n\n" + std::string(raw) + "\n";
            const std::string up = "Write a production-ready implementation and brief notes for: " + topic_hdr + ".";
            const std::string ap = std::string(raw);
            if (!seg_out.chat_turns.empty() && seg_out.chat_turns.back().role == "user") {
                seg_out.chat_turns.back().content += "\n" + up;
            } else {
                seg_out.chat_turns.push_back({ "user", up });
            }
            seg_out.chat_turns.push_back({ "assistant", ap });
        } else if (domain == "knowledge") {
            const char * raw = kKnowledgeSeeds[(section_id + (size_t) (xorshift64(rng) % n_know)) % n_know];
            seg_out.text += "\n### " + topic_hdr + "\n\n" + std::string(raw) + "\n";
            const std::string up = "Explain clearly (" + topic_hdr + ") with exact definitions, equations, and quantitative summary.";
            if (!seg_out.chat_turns.empty() && seg_out.chat_turns.back().role == "user") {
                seg_out.chat_turns.back().content += "\n" + up;
            } else {
                seg_out.chat_turns.push_back({ "user", up });
            }
            seg_out.chat_turns.push_back({ "assistant", std::string(raw) });
        } else {
            const char * raw = kRagSeeds[(section_id + (size_t) (xorshift64(rng) % n_rag)) % n_rag];
            seg_out.text += "\n### " + topic_hdr + "\n\n" + std::string(raw) + "\n";
            const std::string rs(raw);
            const size_t qpos = rs.find("\nQuestion:");
            const size_t apos = rs.find("\nAnswer:");
            if (qpos != std::string::npos && apos != std::string::npos && apos > qpos) {
                const std::string umsg = rs.substr(0, apos);
                const std::string amsg = rs.substr(apos + 1);
                if (!seg_out.chat_turns.empty() && seg_out.chat_turns.back().role == "user") {
                    seg_out.chat_turns.back().content += "\n" + umsg;
                } else {
                    seg_out.chat_turns.push_back({ "user", umsg });
                }
                seg_out.chat_turns.push_back({ "assistant", amsg });
            } else {
                const std::string umsg = "Summarize and answer grounded strictly in [" + topic_hdr + "].";
                if (!seg_out.chat_turns.empty() && seg_out.chat_turns.back().role == "user") {
                    seg_out.chat_turns.back().content += "\n" + umsg;
                } else {
                    seg_out.chat_turns.push_back({ "user", umsg });
                }
                seg_out.chat_turns.push_back({ "assistant", rs });
            }
        }
        ++section_id;
    }
    // Ensure conversation ends on an assistant turn for clean multi-turn closure
    if (!seg_out.chat_turns.empty() && seg_out.chat_turns.back().role == "user") {
        seg_out.chat_turns.push_back({ "assistant", "Done. All checks and grounded constraints verified." });
    }
}

} // namespace

std::vector<std::string> amp_polish_default_docs(bool validation) {
    const char * const * domains[] = { kCodeSeeds, kAgenticSeeds, kKnowledgeSeeds, kRagSeeds };
    const size_t counts[] = { std::size(kCodeSeeds), std::size(kAgenticSeeds), std::size(kKnowledgeSeeds), std::size(kRagSeeds) };
    const size_t held_out[] = { 2, 1, 1, 1 };
    std::vector<std::string> out;
    for (size_t i = 0; i < *std::max_element(std::begin(counts), std::end(counts)); ++i) {
        for (size_t d = 0; d < std::size(domains); ++d) {
            if (i < counts[d] && (i < held_out[d]) == validation) {
                out.emplace_back(domains[d][i]);
            }
        }
    }
    return out;
}

std::vector<std::string> amp_polish_plain_docs(const std::string & text, bool truncated) {
    // Session boundaries take precedence over embedded end-of-turn markers and blank lines.
    std::string sep;
    for (const char * marker : { "<|amp_doc|>", "<|end_of_text|>", "<|endoftext|>" }) {
        if (text.find(marker) != std::string::npos) {
            sep = marker;
            break;
        }
    }
    const bool explicit_sep = !sep.empty();
    if (!explicit_sep) {
        // A single markdown rule or stray blank run must not override the separator the corpus actually uses.
        size_t best = 0;
        sep = "\n\n\n";
        for (const char * marker : { "\n\n---\n\n", "\r\n\r\n\r\n", "\n\n\n" }) {
            const size_t len = std::char_traits<char>::length(marker);
            size_t count = 0;
            for (size_t pos = text.find(marker); pos != std::string::npos; pos = text.find(marker, pos + len)) ++count;
            if (count > best) {
                best = count;
                sep = marker;
            }
        }
    }
    std::vector<std::string> out;
    std::set<std::string_view> seen;
    for (size_t start = 0; start < text.size();) {
        const size_t end = text.find(sep, start);
        if (end == std::string::npos && truncated) break;
        const std::string_view piece = std::string_view(text).substr(start, end - start);
        const size_t first = piece.find_first_not_of(" \r\n\t");
        if (first != std::string_view::npos && seen.insert(piece.substr(first, piece.find_last_not_of(" \r\n\t") + 1 - first)).second) {
            out.emplace_back(piece);
            if (end != std::string::npos && (sep == "<|endoftext|>" || sep == "<|end_of_text|>")) out.back() += sep;
        }
        if (end == std::string::npos) break;
        start = end + sep.size();
    }
    if (explicit_sep || out.size() < 2) return out;

    // Blank-line pieces of one source file are not independent. Keep runs of neighbours together, aiming for at
    // least 16 groups and at most 16 KiB per group.
    size_t total = 0;
    for (const auto & piece : out) total += piece.size();
    const size_t target = std::min<size_t>(16384, total / 16);
    std::vector<std::string> grouped;
    for (auto & piece : out) {
        if (!grouped.empty() && grouped.back().size() < target) {
            grouped.back() += sep;
            grouped.back() += piece;
        } else {
            grouped.push_back(std::move(piece));
        }
    }
    return grouped;
}

static uint64_t amp_token_span_hash(const int32_t * toks, size_t n) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= (uint32_t) toks[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

void amp_polish_add_token_spans(const std::vector<int32_t> & toks, size_t n, std::unordered_set<uint64_t> & spans) {
    if (n == 0 || toks.size() < n) return;
    for (size_t i = 0; i + n <= toks.size(); ++i) spans.insert(amp_token_span_hash(toks.data() + i, n));
}

double amp_polish_token_span_overlap(const std::vector<int32_t> & toks, size_t n, const std::unordered_set<uint64_t> & spans) {
    if (n == 0 || toks.size() < n || spans.empty()) return 0.0;
    size_t hits = 0;
    for (size_t i = 0; i + n <= toks.size(); ++i) hits += spans.count(amp_token_span_hash(toks.data() + i, n));
    return (double) hits / (double) (toks.size() - n + 1);
}

bool amp_polish_partition_docs(
        const std::vector<std::vector<int32_t>> & docs,
        const std::vector<uint8_t> & deep_eligible,
        std::vector<size_t> & train,
        std::vector<size_t> & val) {
    train.clear();
    val.clear();
    if (!deep_eligible.empty() && deep_eligible.size() != docs.size()) return false;

    // Compare the actual token sequences, ignoring target flags and avoiding a second copy of the corpus.
    auto less = [&](size_t a, size_t b) { return docs[a] < docs[b]; };
    std::set<size_t, decltype(less)> seen(less);
    std::vector<size_t> eligible, other;
    for (size_t i = 0; i < docs.size(); ++i) {
        if (docs[i].empty() || !seen.insert(i).second) continue;
        (deep_eligible.empty() || deep_eligible[i] ? eligible : other).push_back(i);
    }
    if (eligible.size() < 2) return false;

    // Shuffle before reserving one eighth to avoid aliasing a periodic domain schedule.
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (auto * group : { &eligible, &other }) {
        for (size_t i = group->size(); i > 1; --i) {
            std::swap((*group)[i - 1], (*group)[xorshift64(rng) % i]);
        }
        const size_t n_val = std::max<size_t>(group == &eligible ? 1 : 0, group->size() / 8);
        val.insert(val.end(), group->begin(), group->begin() + n_val);
        train.insert(train.end(), group->begin() + n_val, group->end());
    }
    return true;
}

std::string build_default_calibration_corpus(size_t min_bytes) {
    // Deterministic 40% Coding / 25% Agentic / 20% Knowledge / 15% RAG interleaved stream.
    // Every 20-slot cycle emits: 8 Coding, 5 Agentic, 4 Knowledge, 3 RAG (exact 40/25/20/15 ratio!).
    constexpr size_t n_code   = sizeof(kCodeSeeds) / sizeof(kCodeSeeds[0]);
    constexpr size_t n_agent  = sizeof(kAgenticSeeds) / sizeof(kAgenticSeeds[0]);
    constexpr size_t n_know   = sizeof(kKnowledgeSeeds) / sizeof(kKnowledgeSeeds[0]);
    constexpr size_t n_rag    = sizeof(kRagSeeds) / sizeof(kRagSeeds[0]);
    constexpr size_t n_topics = sizeof(kTopics) / sizeof(kTopics[0]);

    static const int kSchedule[20] = {
        0, 1, 0, 2, 0, 3, 0, 1, 2, 0,
        1, 0, 3, 2, 0, 1, 0, 2, 1, 3
    }; // count: 0(code)=8 (40%), 1(agentic)=5 (25%), 2(knowledge)=4 (20%), 3(rag)=3 (15%)

    std::string out;
    out.reserve(min_bytes + 8192u);

    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    size_t round = 0;

    // Seed slot 0..3 once cleanly so short buffers (< 8 KB) always include all four core regimes.
    const int kWarmup[4] = { 0, 1, 2, 3 };
    for (int i = 0; i < 4 && out.size() < min_bytes; ++i) {
        const size_t t_idx = (round + (size_t) (xorshift64(rng) % n_topics)) % n_topics;
        const uint32_t id  = (uint32_t) (1000u + (xorshift64(rng) % 9000u));
        out += "\n### Section " + std::to_string(round + 1) + " — " + kTopics[t_idx] +
               " (rev 1, ref #" + std::to_string(id) + ")\n\n";
        if (kWarmup[i] == 0) out += kCodeSeeds[0];
        else if (kWarmup[i] == 1) out += kAgenticSeeds[0];
        else if (kWarmup[i] == 2) out += kKnowledgeSeeds[0];
        else out += kRagSeeds[0];
        out += "\n";
        ++round;
    }

    size_t slot = 0;
    while (out.size() < min_bytes) {
        const int dom = kSchedule[slot % 20u];
        const size_t t_idx = (round + (size_t) (xorshift64(rng) % n_topics)) % n_topics;
        const uint32_t id  = (uint32_t) (1000u + (xorshift64(rng) % 9000u));
        const uint32_t ver = (uint32_t) (1u + (round % 29u));
        out += "\n### Section " + std::to_string(round + 1) + " — " + kTopics[t_idx] +
               " (rev " + std::to_string(ver) + ", ref #" + std::to_string(id) + ")\n\n";
        if (dom == 0)      out += kCodeSeeds[(round + (size_t) (xorshift64(rng) % n_code)) % n_code];
        else if (dom == 1) out += kAgenticSeeds[(round + (size_t) (xorshift64(rng) % n_agent)) % n_agent];
        else if (dom == 2) out += kKnowledgeSeeds[(round + (size_t) (xorshift64(rng) % n_know)) % n_know];
        else               out += kRagSeeds[(round + (size_t) (xorshift64(rng) % n_rag)) % n_rag];
        out += "\n";
        ++round;
        ++slot;
    }

    return out;
}

std::string build_default_guard_text(size_t min_bytes) {
    constexpr size_t n_know = sizeof(kKnowledgeSeeds) / sizeof(kKnowledgeSeeds[0]);
    constexpr size_t n_rag  = sizeof(kRagSeeds) / sizeof(kRagSeeds[0]);
    std::string out;
    for (size_t round = 0; out.size() < min_bytes && round < 64; ++round) {
        for (size_t i = 0; i < n_know; ++i) { out += kKnowledgeSeeds[i]; out += "\n\n"; }
        for (size_t i = 0; i < n_rag;  ++i) { out += kRagSeeds[i];       out += "\n\n"; }
    }
    return out;
}

std::vector<AmpCalibSegment> build_calibration_segments(
        size_t total_min_bytes,
        const AmpCalibMixRecipe & recipe) {
    std::vector<AmpCalibSegment> segs;
    if (total_min_bytes == 0) return segs;

    uint64_t rng = 0x20261208A5A55A5AULL;
    size_t section_id = 0;

    double f_code  = recipe.legacy_uniform ? 0.25 : std::max(0.0, recipe.frac_coding);
    double f_agent = recipe.legacy_uniform ? 0.25 : std::max(0.0, recipe.frac_agentic);
    double f_know  = recipe.legacy_uniform ? 0.25 : std::max(0.0, recipe.frac_knowledge);
    double f_rag   = recipe.legacy_uniform ? 0.25 : std::max(0.0, recipe.frac_rag);
    const double f_sum = f_code + f_agent + f_know + f_rag;
    if (f_sum > 1e-9) {
        f_code  /= f_sum;
        f_agent /= f_sum;
        f_know  /= f_sum;
        f_rag   /= f_sum;
    } else {
        f_code = 0.40; f_agent = 0.25; f_know = 0.20; f_rag = 0.15;
    }

    const double deep_frac = recipe.legacy_uniform ? 0.0 : std::clamp(recipe.frac_deep_100k, 0.0, 0.50);
    const size_t deep_bytes_total = (deep_frac > 0.0 && recipe.deep_ctx_len >= 8192)
        ? (size_t) ((double) total_min_bytes * deep_frac)
        : 0u;
    const size_t short_bytes_total = (total_min_bytes > deep_bytes_total) ? (total_min_bytes - deep_bytes_total) : total_min_bytes;

    // 1. Short & medium documents (8 KB - 32 KB ~ 2K - 8K tokens each) across all 4 domains.
    const size_t target_short[4] = {
        (size_t) ((double) short_bytes_total * f_code),
        (size_t) ((double) short_bytes_total * f_agent),
        (size_t) ((double) short_bytes_total * f_know),
        (size_t) ((double) short_bytes_total * f_rag),
    };
    static const char * kDomNames[4] = { "coding", "agentic", "knowledge", "rag" };
    constexpr size_t kSegBytes = 16384u; // ~4K tokens per short/medium doc

    size_t built[4] = { 0, 0, 0, 0 };
    bool any_left = true;
    while (any_left) {
        any_left = false;
        for (int d = 0; d < 4; ++d) {
            if (built[d] >= target_short[d]) continue;
            any_left = true;
            const size_t want = std::min(kSegBytes, target_short[d] - built[d]);
            AmpCalibSegment seg;
            populate_domain_segment(kDomNames[d], std::max<size_t>(2048u, want), false, rng, section_id, seg);
            built[d] += seg.text.size();
            segs.push_back(std::move(seg));
        }
    }

    // 2. Genuine 100K-depth continuous sequences (split 50/50 across Coding and Agentic).
    if (deep_bytes_total >= 32768u) {
        const size_t half = deep_bytes_total / 2u;
        {
            AmpCalibSegment seg;
            populate_domain_segment("coding", half, true, rng, section_id, seg,
                                    "# Long-Context Repository Audit & Multi-File Refactoring Session\n");
            segs.push_back(std::move(seg));
        }
        {
            AmpCalibSegment seg;
            populate_domain_segment("agentic", deep_bytes_total - half, true, rng, section_id, seg,
                                    "# Long-Context Autonomous Agentic Debugging & Verification Trace\n");
            segs.push_back(std::move(seg));
        }
    }

    return segs;
}

std::vector<AmpSelfGenPrompt> get_self_gen_seed_prompts() {
    return {
        { "coding", "You are an expert systems programmer.",
          "Implement a thread-safe LRU cache in C++17 with O(1) get/put and explain the locking strategy." },
        { "coding", "You are a CUDA performance engineer.",
          "Write a fused CUDA softmax kernel for rows of length 4096 using warp shuffles and explain memory coalescing." },
        { "coding", "You are a Python backend engineer.",
          "Write an async rate limiter using the token-bucket algorithm with unit tests and edge-case handling." },
        { "coding", "You are a Rust systems developer.",
          "Implement a zero-copy ring buffer parser for length-prefixed binary frames in safe Rust." },
        { "coding", "You are a database engineer.",
          "Write a PostgreSQL query using window functions to detect session gaps over 30 minutes and compute conversion funnels." },
        { "coding", "You are a compiler engineer.",
          "Explain SSA phi-node placement using dominance frontiers and provide pseudocode for dead code elimination." },
        { "agentic", "You are an autonomous coding agent. Think step by step and emit structured tool calls.",
          "A CI build fails with undefined reference to cublasSgemm in libfoo.so. Plan your diagnostic commands and minimal CMake fix." },
        { "agentic", "You are a site reliability agent.",
          "Latency p99 spiked from 35 ms to 1.8 s right after enabling HTTP/2 multiplexing. Outline a hypothesis-driven investigation." },
        { "agentic", "You are a debugging assistant.",
          "A multi-threaded ring buffer drops 1 in 100,000 messages only on ARM64, never on x86_64. Diagnose the memory ordering bug and fix it." },
        { "agentic", "You are a DevOps automation agent.",
          "Design a zero-downtime blue/green schema migration plan for splitting a 200M-row orders table into monthly partitions." },
        { "knowledge", "You are a careful mathematics tutor.",
          "Prove that every symmetric positive definite matrix has a unique Cholesky factorization L L^T with positive diagonal entries." },
        { "knowledge", "You are a physics instructor.",
          "Derive the group velocity and phase velocity of electromagnetic waves in a rectangular metallic waveguide." },
        { "knowledge", "You are a molecular biology professor.",
          "Compare transcription initiation in prokaryotes versus eukaryotes, focusing on promoter recognition and regulatory complexes." },
        { "knowledge", "You are an economics researcher.",
          "Explain the difference between adverse selection and moral hazard in insurance markets with concrete quantitative examples." },
        { "rag", "You are a precise technical analyst. Ground every claim in the provided excerpts.",
          "Compare GDDR6X bandwidth limits versus HBM3 bandwidth limits for batch-1 LLM decoding versus batch-64 prefill, citing numerical ratios." },
        { "rag", "You are a meticulous legal and compliance reviewer.",
          "Summarize the key differences between MIT, Apache-2.0, and GPL-3.0 licenses regarding patent grants and derivative static linking." },
    };
}

static size_t amp_count_substr(const std::string & hay, const std::string & needle, size_t stop_at) {
    if (needle.empty() || hay.size() < needle.size()) return 0u;
    size_t count = 0u, pos = 0u;
    while (count < stop_at) {
        pos = hay.find(needle, pos);
        if (pos == std::string::npos) break;
        ++count;
        pos += needle.size();
    }
    return count;
}

std::string amp_detect_chat_template_text(
        const std::string & text,
        const char * chat_template,
        double min_hits_per_100kb) {
    if (text.empty()) return {};
    std::vector<std::string> markers = {
        "<|im_start|>",
        "<|start_header_id|>",
        "[INST]",
        "<|user|>",
        "<|message_user|>",
        "<|start|>",
        "\"role\": \"user\"",
        "\"role\":\"user\"",
    };
    auto add_unique = [&](const std::string & mk) {
        if (mk.size() < 4u || mk.size() > 64u) return;
        for (const auto & e : markers) {
            if (e == mk) return;
        }
        markers.push_back(mk);
    };
    if (chat_template && chat_template[0]) {
        const std::string tmpl(chat_template);
        size_t pos = 0u;
        while ((pos = tmpl.find("<|", pos)) != std::string::npos) {
            const size_t end = tmpl.find("|>", pos + 2u);
            if (end == std::string::npos) break;
            const size_t len = (end + 2u) - pos;
            if (len >= 5u && len <= 40u) {
                const std::string tag = tmpl.substr(pos, len);
                if (tag.find("user") != std::string::npos ||
                    tag.find("assistant") != std::string::npos ||
                    tag.find("message") != std::string::npos ||
                    tag.find("header") != std::string::npos ||
                    tag.find("turn") != std::string::npos ||
                    tag.find("start") != std::string::npos) {
                    add_unique(tag);
                }
            }
            pos = end + 2u;
        }
    }
    // Scale minimum hit count: tiny smoke corpora (<16 KB) only need 2 hits; larger corpora need 4+ hits
    // AND >= min_hits_per_100kb density so sparse JSON examples in retrieval docs don't trigger false skips.
    const size_t abs_min = (text.size() < 16384u) ? 2u : 4u;
    const size_t density_min = (size_t) std::ceil(min_hits_per_100kb * (double) text.size() / 100000.0);
    const size_t req_hits = std::max(abs_min, density_min);
    for (const auto & mk : markers) {
        if (amp_count_substr(text, mk, req_hits) >= req_hits) {
            return mk;
        }
    }
    return {};
}

} // namespace amp
