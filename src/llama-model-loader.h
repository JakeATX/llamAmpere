#pragma once

#include "llama.h"

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-mmap.h"
#include "llama-model-source.h"
#include "llama-moe-arena.h"
#include "llama-d1.h"

#include "ggml-cpp.h"

#include <cstddef>
#include <cstring>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// lists of buffer types used for each layer
using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * llama_file_version_name(llama_fver version);

// [FP8-GUARD] Refuses tensor types and file types whose IDs collide with upstream llama.cpp. Throws std::runtime_error when
//  - a tensor has GGML_TYPE_TURBO2_0 (= upstream's F8_E4M3 ID), or another KV-cache-only type (TURBO3_0, TURBO4_0)
//  - file_type is LLAMA_FTYPE_MOSTLY_Q8_CR (= upstream's MOSTLY_F8_E4M3 ID) and no tensor is GGML_TYPE_Q8_CR
// tensors: (name, type) of every tensor considered; file_type: general.file_type, or -1 to skip the file type check.
// The loader runs it on each GGUF right after gguf_init_from_file (file_type -1), and on the whole model with
// general.file_type once every file is indexed.
void llama_model_loader_check_type_ids(const std::vector<std::pair<std::string, ggml_type>> & tensors, int32_t file_type);

struct llama_model_loader {
    // Holds information on a model weight
    struct llama_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file

        ggml_tensor * tensor;

        llama_tensor_weight(const llama_file * file, uint16_t idx, size_t offset, ggml_tensor * tensor) :
            idx(idx), offs(offset), tensor(tensor) {
            if (offs > file->size() || ggml_nbytes(tensor) > file->size() - offs) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds", tensor->name));
            }
        }

        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }
    };

    // custom comparator to sort weights more nicely by layer
    struct weight_name_comparer {
        bool operator()(const std::string & a, const std::string & b) const {
            int a_layer = -1;
            int b_layer = -1;
            sscanf(a.c_str(), "blk.%d.", &a_layer);
            sscanf(b.c_str(), "blk.%d.", &b_layer);
            if (a_layer != b_layer) {
                return a_layer < b_layer;
            }
            return a < b;
        }
    };

    static const int TENSOR_NOT_REQUIRED    = 1 << 0;
    static const int TENSOR_DUPLICATED      = 1 << 1;
    static const int TENSOR_SKIP            = 1 << 2;
    static const int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static const int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static const int TENSOR_READ_LAZY       = 1 << 5; // read rows on demand instead of loading whole tensor; requires mmap for now
    static const int TENSOR_NO_SCALE        = 1 << 6; // this weight takes no dequantization scale
    static const int TENSOR_HILO            = 1 << 7; // [HILO] a row-split tier: host layout on the CPU (no repack), never in a lazy arena

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;
    bool use_direct_io = false;
    bool check_tensors;
    bool no_alloc;
    bool load_mtp;
    uint8_t compact_draft_moe_mode = 0; // 0 = off, 1 = built-in MTP routed experts to host RAM, 2 = all routed experts to host RAM (-md drafter)
    bool use_moe_arena = false;
    uint32_t moe_arena_layers = 0;
    std::set<int> moe_gpu_layers;            // layers whose experts stay on the GPU while the arena takes the others
    bool use_mmap_before_arena = false;      // the caller's choice, the arena needs the mapping
    // Decide before the first tensor is created: experts that -ngl and the overrides put on the GPU stay there when all
    // weights meant for the GPUs fit in their free memory (one entry per GPU, tensor_split as in llama_model_params).
    // Otherwise, and with LLAMA_MOE_ARENA set or LLAMA_MOEPLACE=0, the arena takes every expert.
    void keep_experts_on_gpu(int n_layer_all, int n_gpu_layers, const std::vector<size_t> & gpu_free, const float * tensor_split);
    // Also before the first tensor is created, and for a size estimate (no_alloc) too, for a caller that decides the placement
    // itself: with merged gate and up the arena takes only the layers that -ngl and the overrides put in host memory, when
    // there are layers of both kinds. Files with separate gate and up are left as they are. Not with LLAMA_MOE_ARENA set.
    void keep_placed_merged_experts(int n_layer_all, int n_gpu_layers);
    // the bytes of all experts an arena can hold, 0 when it cannot; sets moe_arena_layers
    size_t scan_experts(bool with_draft_layers);
    // sorts the layers by the place that -ngl and the overrides give their experts; returns the bytes of all weights meant for the GPU
    size_t expert_places(int n_layer_all, int n_gpu_layers, std::set<int> & on_gpu, std::set<int> & on_host,
            std::map<int, size_t> & layer_bytes) const;
    // Also before the first tensor is created, for a caller that has placed the experts itself and switched the arena off:
    // the arena takes the layers whose experts the overrides or -ngl put in host memory, the others stay on the GPU.
    // Without RAM for it (ARENA_HOST_RESERVE) nothing changes, one line says so.
    // When the RAM goes away during the load (ARENA_HOST_FLOOR), load_moe_arena() gives the arena back and the load goes on.
    void lock_host_experts(int n_layer_all, int n_gpu_layers);
    static constexpr size_t ARENA_HOST_RESERVE = 4ull << 30; // must stay available after locking
    static constexpr size_t ARENA_HOST_FLOOR   = 2ull << 30; // below this while loading, the arena is given back
    // what load_moe_arena() asks of the system; tests put in their own
    struct arena_system {
        size_t (*available)() = llama_moe_arena::available_memory;
        bool (*can_pin)(bool host_only) = [](bool host_only) {
            return host_only ? llama_moe_arena::host_pin_available() : llama_moe_arena::pin_supported();
        };
        void (*pin)(llama_moe_arena & arena) = [](llama_moe_arena & arena) { arena.pin(); };
    } arena_sys;
    bool moe_lock_host = false;              // lock_host_experts() switched the arena on
    // pure decision behind lock_host_experts(): available == 0 means unknown, commit_mib < 0 means no commit limit is known
    static bool host_lock_fits(size_t bytes, size_t available, int64_t commit_mib, size_t reserve);
    // true when the arena stores this tensor
    bool arena_takes(const char * name) const;
    uint32_t n_phys_trunk_layers = UINT32_MAX;
    // fork (FNFALLBACK): set when load_moe_arena refused to pin the experts (0 = pinned or no arena model)
    size_t moe_unpinned_bytes = 0;  // expert bytes left in model file pages
    size_t moe_unpinned_need  = 0;  // usable RAM the pin needed at load
    size_t moe_unpinned_avail = 0;  // usable RAM at load
    // fork: per-tensor answer to "is every F32 router value exactly BF16-representable" (low 16 bits zero)
    mutable std::unordered_map<std::string, bool> router_bf16_exact;
    bool router_bf16_exact_check(const char * name) const;
    // [HCCOMPACT] LLAMA_QWEN_HC_Q8=1 and t is a Flash-Next HC projection weight
    bool hc_q8_wanted(llm_tensor t) const;
    // [MTPQ4] LLAMA_MTP_Q4=1 (default off): weight matrices of the MTP block (layers >= n_phys_trunk_layers, draft only)
    // stored on CUDA as Q4_0, quantized from the file type at load; the GGUF and the trunk are unchanged
    bool mtp_q4_wanted(const LLM_TN_IMPL & tn, const ggml_tensor & t_meta) const;
    std::set<const ggml_tensor *> mtp_q4_tensors;
    // Compact partial MoE drafter: drafter routed-expert tensors re-quantized to Q2_K at load (in-VRAM or host-tiered).
    bool compact_draft_q2_wanted(const LLM_TN_IMPL & tn, const ggml_tensor & t_meta, bool is_mtp_layer) const;
    std::set<const ggml_tensor *> compact_draft_q2_tensors;
    std::set<const ggml_tensor *> arena_tensors;
    // fork (PINHOST): host expert tensors read into the model's one direct buffer, not into a mapping or a CPU buffer
    std::set<const ggml_tensor *> ink_host_tensors;
    std::unique_ptr<llama_moe_arena> load_moe_arena(llama_progress_callback callback, void * user_data, bool fit_ram = false,
            bool fit_ram_full_arena = false);

    // handle TENSOR_READ_LAZY
    // use case: keep PLE / engrams embd tensors on disk, read them on demand
    struct lazy_read {
        // set by the caller before the create_tensor() calls
        enum llama_lazy_mode mode = LLAMA_LAZY_MODE_OFF;

        // decide whether this tensor is read lazily
        // pass w to also record it, or nullptr to only ask
        bool add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w);

        bool any() const {
            return !ranges.empty();
        }

        bool has(const ggml_tensor * t) const {
            return tensors.count(ggml_get_name(t)) > 0;
        }

        const llama_mmap::ranges & for_file(uint32_t idx) const {
            static const llama_mmap::ranges none;

            const auto it = ranges.find(idx);
            return it == ranges.end() ? none : it->second;
        }

        // lazy tensors are gathered on the host, so no offload setting applies to them
        static ggml_backend_buffer_type_t buft();

    private:
        std::map<uint32_t, llama_mmap::ranges> ranges;
        std::set<std::string>                  tensors;
    } lazy;

    llama_files files;
    // nullopt denotes canonical bytes to be prepared after placement.
    std::map<ggml_tensor *, std::optional<llama_model_tensor_file_region>> source_regions;
    std::vector<std::string> d1_paths; // [D1] path of files[i] when opened by name (base file and splits)
    llama_d1_src d1_src;               // [D1] base output.weight fingerprint (LLAMA_D1_HEAD only)
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;
    size_t prefetch_remaining = SIZE_MAX;

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr metadata_ptr;
    struct gguf_context * metadata; // either metadata_ptr.get() or externally set
    llama_model_set_tensor_data_t set_tensor_data;
    void * set_tensor_data_ud;
    const llama_model_tensor_source * tensor_source = nullptr;
    int tensor_capacity = 0;
    std::vector<ggml_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;
    // [WINRELEASE] per file: the weight ranges that still back a HOST-resident tensor (the view must not be
    // released while any of them can be read)
    std::vector<std::vector<std::pair<size_t, size_t>>> mmap_live_host;
    bool mmaps_mlocked = false;
    int overlay_idx = -1; // LLAMA_MODEL_OVERLAY file index; its page cache is dropped once loaded

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    // lazy tensors and compact drafter host experts need dedicated contexts (avoiding mmap 4 KiB page overlap with trunk ONEGRAPH)
    struct ctx_key {
        ggml_backend_buffer_type_t buft;
        bool lazy;
        bool source_mapped = false;
        bool compact_draft_private = false;
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            if (lhs.compact_draft_private != rhs.compact_draft_private) {
                return lhs.compact_draft_private < rhs.compact_draft_private;
            }
            if (lhs.source_mapped != rhs.source_mapped) {
                return lhs.source_mapped < rhs.source_mapped;
            }
            if (lhs.lazy != rhs.lazy) {
                return lhs.lazy < rhs.lazy;
            }
            return strcmp(ggml_backend_buft_name(lhs.buft), ggml_backend_buft_name(rhs.buft)) < 0;
        }
    };

    std::map<ctx_key, ggml_context_ptr, ctx_key_comparator> ctx_map;

    // tensors the arch table declares for another op than a matmul (lookup tables, biases, scales): read as blocks
    std::unordered_set<const ggml_tensor *> non_matmul_tensors;

    // buffer types of the matmul weights, their scales are placed with them
    std::unordered_map<std::string, ggml_backend_buffer_type_t> matmul_weight_bufts;

    // track tensors that had to be moved for debugging:
    size_t n_tensors_moved = 0;
    size_t n_offload_repack_skipped = 0; // #201: CPU-overridden weights on GPU layers kept in host layout
    std::string first_tensor_moved_name;
    std::string first_tensor_moved_type_name;
    ggml_backend_buffer_type_t first_moved_from_buft = nullptr;
    ggml_backend_buffer_type_t first_moved_to_buft = nullptr;

    llama_model_loader(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const llama_model_tensor_source * tensor_source,
        const std::string & fname,
        std::vector<std::string> & splits, // optional, only need if the split does not follow naming scheme
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p,
        uint8_t compact_draft_moe_mode = 0);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true);

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true);

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true);

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    bool get_tensor_info(const char * name, ggml_type & type, std::array<int64_t, GGML_MAX_DIMS> & ne) const;

    bool has_tensor_exact(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const std::string & name) const;

    const struct ggml_tensor * check_tensor_dims(
            const std::string & name,
            const std::vector<int64_t> & ne,
            bool required,
            bool allow_reshape) const;

    // Tracks skipped tensor names so weight and sidecar passes never double-skip.
    std::unordered_set<std::string> skipped_tensors;

    bool skip_tensor_meta(const struct ggml_tensor * t_meta, const char * reason = "unused");

    void skip_weight_sidecars(const LLM_TN_IMPL & tn);

    bool is_tensor_skipped(const std::string & name) const {
        return skipped_tensors.count(name) > 0;
    }

    struct ggml_tensor * create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    // [HILO] creates file tensor `name` in the context (buffer type) of `anchor`, an already created tensor
    struct ggml_tensor * create_tensor_beside(const std::string & name, const struct ggml_tensor * anchor);

    bool try_borrow_tensor(const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, ggml_tensor * donor);

    void done_getting_tensors(bool partial = false) const;

    static ggml_backend_dev_t mmap_buffer_device(ggml_backend_buffer_type_t buft);

    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr, bool private_dense = false, bool fit_ram = false,
                       llama_progress_callback progress = nullptr, void * progress_data = nullptr, bool private_embd = false);

    // byte range within a mapped file
    struct mapping_range {
        size_t first; // inclusive
        size_t last;  // exclusive
    };

    // sorted, non-overlapping ranges of file 'idx' that back the tensors of 'ctx'
    // ranges owned by other contexts are excluded, so that a buffer wrapping them won't pin
    // data that this context never reads (lazy tensors, -cmoe tensors, ...)
    std::vector<mapping_range> get_mapping_ranges(uint32_t idx, ggml_context * ctx) const;

    // release a weight's mmap pages
    void unmap_weight(const llama_tensor_weight & w) const;

    // [EMBD_HOST] LLAMA_EMBD_HOST=1 / --embd-host (default on; disable with --embd-gpu / --no-embd-host / LLAMA_EMBD_HOST=0):
    // pin untied token_embd.weight in host RAM for zero-copy mapped CUDA GET_ROWS without moving tied LM heads off the GPU.
    static bool embd_host_enabled();
    bool token_embd_remapped_private = false;

    // read a byte range of a weight's data
    // with mmap, returns a pointer into the mapping, otherwise reads into buf and returns buf
    const void * load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const;

    // Returns false if cancelled by progress_callback
    bool load_all_data(
            struct ggml_context * ctx,
            std::vector<ggml_backend_buffer_t> & bufs,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;
};

// [NANOOG shared] see llama-model-loader.cpp
bool llama_ot_skipped_for_kept_mtp(const char * pat, ggml_backend_buffer_type_t buft, int bid);
bool llama_mtp_kept_on_gpu(bool load_mtp, bool is_mtp_layer, bool layer_has_gpu);
