#pragma once

#include <map>

#include "server-context.h"

#include <atomic>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

// MCARD083 TSPAUTO1 (LLAMA_TSPLIT_AUTO1): eligibility pieces of the 1-slot auto -sm tensor choice, exposed for unit tests
struct server_tsplit_auto1_gpu {
    std::string desc;
    size_t      total = 0;
    bool        local = true;  // false for RPC (remote) devices: AUTO1 never splits over the network
};
bool server_tsplit_auto1_env_enabled(); // default ON; LLAMA_TSPLIT_AUTO1=0/off/false/no (any case) disables
bool server_tsplit_auto1_params_ok(const common_params & p);
bool server_tsplit_auto1_gpus_matched(const std::vector<server_tsplit_auto1_gpu> & gpus);
bool server_tsplit_auto1_model_ok(const std::string & path, std::string & arch_out, bool * looped_out = nullptr); // looped_out: set when the file is a looped-core file running > 1 pass (checked before the width rule); dense, arch qwen35/qwen4exp with -sm tensor support, embedding_length >= 5120, not Hadamard-folded, not a looped-core file running > 1 pass
// TSP35 ONEGPU (LLAMA_ONEGPU_AUTO, default ON): 1-slot qwen4exp MoE file that fits one GPU runs on one GPU, not the layer split
bool server_onegpu_auto_env_enabled();
bool server_onegpu_ngl_ok(int32_t n_gpu_layers, uint32_t n_layer); // all layers on GPU: ngl < 0 or > block count
std::map<std::string, std::string> server_onegpu_env_snapshot();                 // whole-process environment
void server_onegpu_env_restore(const std::map<std::string, std::string> & before); // back to a snapshot exactly
void server_onegpu_env_reapply_delta(const std::map<std::string, std::string> & from,
                                     const std::map<std::string, std::string> & to); // what changed from -> to, onto now
bool server_onegpu_params_ok(const common_params & p);
bool server_onegpu_moe_model_ok(const std::string & path, std::string & arch_out, uint32_t * n_layer_out = nullptr); // qwen4exp with expert_count > 0; n_layer_out = block_count
// Exposed for unit testing of replica projector placement, auto-replica eligibility, and slot partitioning
bool server_replica_auto_params_ok(const common_params & base_params);
bool server_replica_auto_mmproj_allowed(const common_params & base_params, ggml_backend_dev_t first_gpu);
std::vector<int> server_replica_partition_slots(
        const std::vector<int32_t> & slot_ctx,
        int32_t total_n_ctx,
        int total_slots,
        int n_replicas);
common_params server_replica_make_params_for_test(
        const common_params & base,
        ggml_backend_dev_t dev,
        int replica_idx,
        int slot_offset,
        int n_replicas,
        int replica_slots,
        int total_slots);

// TSP-DPENGINE RAM guard (explicit -sm replica / --replicas N only; LLAMA_REPLICA_RAM_CHECK=0 skips it). Every replica loads
// its own copy of the weights that stay in host RAM (--cpu-moe, --n-cpu-moe, -ot ...=CPU, -ngl below the block count): Nano's
// host experts sit in a private anonymous buffer per load (src/llama-ink-host.cpp), so N replicas cost N copies.
struct server_replica_ram_tensor {
    std::string name;
    uint64_t    bytes = 0;
};
struct server_replica_ram_override {
    std::string pattern;
    bool        host = false; // the override's buffer type is host memory
};
// Bytes of host-placed weights for ONE replica. First matching override wins (as the loader); on nemochonk an _exps_hot.
// tensor matches by its _exps_cold. name; a host override skips the kept-on-GPU MTP blocks (last n_mtp) unless it names
// them ("nextn" or "blk.<id>"); overrides win over the layer placement; ngl >= 0 puts blocks [0, n_layer + 1 - ngl) and,
// at ngl 0, the output layer on the host (the loader's i_gpu_start).
uint64_t server_replica_host_bytes(const std::vector<server_replica_ram_tensor> & tensors,
                                   const std::vector<server_replica_ram_override> & overrides,
                                   const std::string & arch, uint32_t n_layer, uint32_t n_mtp, int32_t n_gpu_layers,
                                   int * n_host_tensors = nullptr);
// "" when n_replicas x (per_replica + overhead) fits avail - margin (avail == 0: unknown, no check); else the refusal text
std::string server_replica_ram_verdict(uint64_t per_replica, int n_replicas, uint64_t overhead, uint64_t avail,
                                       uint64_t margin);
uint64_t server_replica_available_ram(); // MemAvailable within the memory limit of the process (Linux) / ullAvailPhys (Windows); 0 = unknown
// whole check from params (GGUF header only): "" = fits / not applicable / LLAMA_REPLICA_RAM_CHECK=0; else the refusal.
// Env: LLAMA_REPLICA_RAM_OVERHEAD_MIB (per replica, default 4096), LLAMA_REPLICA_RAM_MARGIN_MIB (default 8192).
std::string server_replica_ram_check(const common_params & p, int n_replicas);
bool     server_replica_ram_check_enabled();                                  // LLAMA_REPLICA_RAM_CHECK, any case
uint64_t server_replica_ram_env_bytes(const char * name, uint64_t def_mib);  // env MiB -> bytes; unset/invalid -> def_mib MiB
// all tensors of the model, every shard of a split GGUF; false if the file or a shard cannot be read
bool server_replica_model_tensors(const std::string & path, std::string & arch, uint32_t & n_layer, uint32_t & n_mtp,
                                  std::vector<server_replica_ram_tensor> & tensors);

struct server_replica_plan {
    bool ok          = true;
    bool use_replica = false;
    bool explicit_replica = false;
    std::string error_msg;
    std::string reason;

    common_params global_params;
    std::vector<ggml_backend_dev_t> devices;
    std::vector<common_params> replica_params;
    std::vector<int> slot_offsets;
    int total_slots = 0;

    // Inspect params and available GPU devices; decides whether multi-replica mode activates
    // and prepares per-replica params (including per-replica speculative defaults when active).
    static server_replica_plan build(const common_params & base_params);
};

// Pure state snapshot + helper used for replica selection (exposed for clean unit testing as well).
struct server_replica_slot_snapshot {
    bool         busy        = false;
    int64_t      t_last_used = -1;
    llama_tokens tokens;
    int32_t      n_ctx       = 0;
};

struct server_replica_route_view {
    int cap               = 1;
    int http_in_flight    = 0;
    int32_t max_slot_n_ctx = 0;
    std::vector<server_replica_slot_snapshot> slots;
    std::deque<llama_tokens>                  ram_prompts;
};

int server_replica_select_best(
        const std::vector<server_replica_route_view> & views,
        const llama_tokens & prompt_tokens,
        size_t rr_cursor,
        int required_slots = 1);

struct server_replica_pool : server_replica_router {
    explicit server_replica_pool(server_replica_plan plan);
    ~server_replica_pool() override;

    const common_params & global_params() const { return plan_.global_params; }
    server_context & primary() { return *replicas_.at(0); }

    bool load_all();
    void start_loops();
    void terminate();
    std::vector<int32_t> all_slot_contexts() const;

    // server_replica_router
    int size() const override { return (int) replicas_.size(); }
    int total_slots() const override { return plan_.total_slots; }

    std::unique_ptr<server_replica_lease> acquire_for_prompt(
            const llama_tokens & prompt_tokens,
            int global_id_slot,
            int required_slots,
            const std::string & cmpl_id,
            int & out_replica_id,
            int & out_local_id_slot) override;

    std::unique_ptr<server_replica_lease> acquire_least_loaded(int & out_replica_id) override;

    bool resolve_global_slot(int global_id_slot, int & out_replica_id, int & out_local_id_slot) const override;

    int lookup_cmpl_replica(const std::string & cmpl_id) const override;
    void forget_cmpl(const std::string & cmpl_id) override;

    server_context & replica(int replica_id) override;

    json collect_slots(const std::function<bool()> & should_stop, int & out_n_idle) override;
    server_task_result_metrics collect_metrics(const std::function<bool()> & should_stop, bool & out_ok) override;
    json set_lora_all(const std::map<int, float> & lora, const std::function<bool()> & should_stop, json & out_error) override;
    void post_warm_task(int global_id_slot, server_task && task) override;

private:
    struct lease_impl;
    friend struct lease_impl;

    void on_slot_state(
            int replica_id,
            int local_id_slot,
            bool is_processing,
            const llama_tokens * prompt_tokens,
            int64_t t_last_used);
    void on_slot_contexts(int replica_id, const std::vector<int32_t> & slot_ctxs);
    void on_ram_cache_saved(int replica_id, const llama_tokens & tokens);
    void release_flight(int replica_id, int slots_held);

    server_replica_plan plan_;
    std::vector<std::unique_ptr<server_context>> replicas_;

    mutable std::mutex router_mtx_;
    std::vector<server_replica_route_view> views_;
    std::unordered_map<std::string, int> cmpl_to_replica_;
    size_t rr_cursor_ = 0;

    std::mutex lora_mtx_;
    std::map<int, float> active_lora_;

    std::atomic<bool> terminated_{false};
};

// Detect unique GPU devices honoring params.devices when specified.
std::vector<ggml_backend_dev_t> server_replica_detect_gpu_devices(const common_params & params);
