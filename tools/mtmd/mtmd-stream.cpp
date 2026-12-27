#include "mtmd-stream.h"
#include "mtmd-impl.h"
#include "mtmd.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_set>

static bool is_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
           t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE;
}

// "v.blk.12.attn_q.weight" -> "v.blk.12", empty if the tensor is not part of a layer
static std::string get_layer_name(const char * name) {
    const char * p = std::strstr(name, "blk.");
    if (p == nullptr) {
        return "";
    }
    p += 4;
    const char * end = p;
    while (*end >= '0' && *end <= '9') {
        end++;
    }
    return end == p ? "" : std::string(name, end);
}

static size_t get_staged_size(ggml_backend_buffer_type_t buft, const ggml_tensor * t) {
    const size_t align = std::max<size_t>(1, ggml_backend_buft_get_alignment(buft));
    const size_t size  = std::max(ggml_nbytes(t), ggml_backend_buft_get_alloc_size(buft, t));
    return (size + align - 1) / align * align;
}

//
// mtmd_stream_plan
//

mtmd_stream_plan::mtmd_stream_plan(ggml_cgraph * gf, ggml_context * ctx_weights, ggml_backend_buffer_type_t buft, size_t min_chunk) {
    std::unordered_set<const ggml_tensor *> weights;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights); t != nullptr; t = ggml_get_next_tensor(ctx_weights, t)) {
        weights.insert(t);
    }

    // weights that are first used by the same node, never split
    struct unit {
        std::vector<ggml_tensor *> tensors;
        std::string layer;
        size_t size  = 0;
        int    chunk = -1;
    };
    std::vector<unit> units;
    std::unordered_map<const ggml_tensor *, size_t> unit_of;

    const int n_nodes = ggml_graph_n_nodes(gf);
    std::vector<std::vector<ggml_tensor *>> node_weights(n_nodes);
    std::vector<int> node_unit(n_nodes, -1);

    for (int i = 0; i < n_nodes; i++) {
        const ggml_tensor * node = ggml_graph_node(gf, i);
        if (is_view_op(node)) {
            continue; // the node that reads the view is the user
        }
        unit cur;
        for (ggml_tensor * src : node->src) {
            ggml_tensor * w = src != nullptr && src->view_src != nullptr ? src->view_src : src;
            if (w == nullptr || weights.count(w) == 0) {
                continue;
            }
            node_weights[i].push_back(w);
            if (unit_of.emplace(w, units.size()).second) {
                cur.tensors.push_back(w);
                cur.size += get_staged_size(buft, w);
            }
        }
        if (!cur.tensors.empty()) {
            cur.layer    = get_layer_name(cur.tensors[0]->name);
            node_unit[i] = (int) units.size();
            units.push_back(std::move(cur));
        }
    }

    // consecutive units of the same layer
    struct group {
        size_t first;
        size_t last; // exclusive
        size_t size;
    };
    std::vector<group> groups;
    max_slot_size = min_chunk;
    for (size_t i = 0; i < units.size();) {
        group g { i, i, 0 };
        while (g.last < units.size() && units[g.last].layer == units[i].layer) {
            g.size += units[g.last++].size;
        }
        if (!units[i].layer.empty()) {
            max_slot_size = std::max(max_slot_size, g.size);
        }
        groups.push_back(g);
        i = g.last;
    }

    // pack whole groups, only the weights outside of the layers can exceed a slot and be cut between two units
    auto add_units = [&](size_t first, size_t last, size_t size) {
        if (chunks.empty() || chunks.back().size + size > max_slot_size) {
            chunks.emplace_back();
        }
        chunks.back().size += size;
        for (size_t i = first; i < last; i++) {
            units[i].chunk = (int) chunks.size() - 1;
        }
    };
    for (const group & g : groups) {
        if (g.size <= max_slot_size) {
            add_units(g.first, g.last, g.size);
        } else {
            for (size_t i = g.first; i < g.last; i++) {
                add_units(i, i + 1, units[i].size);
            }
        }
    }

    // weights that are needed again after their chunk
    std::unordered_set<const ggml_tensor *> held_weights;
    int cur_chunk = -1;
    for (int i = 0; i < n_nodes; i++) {
        if (node_unit[i] >= 0) {
            cur_chunk = units[node_unit[i]].chunk;
        }
        for (const ggml_tensor * w : node_weights[i]) {
            if (units[unit_of.at(w)].chunk != cur_chunk) {
                held_weights.insert(w);
            }
        }
    }

    for (chunk & c : chunks) {
        c.size = 0;
    }
    for (const unit & u : units) {
        for (ggml_tensor * t : u.tensors) {
            chunk & c = held_weights.count(t) ? held : chunks[u.chunk];
            c.items.push_back({ t, t->data, c.size });
            c.size += get_staged_size(buft, t);
        }
    }

    for (int i = 0; i < n_nodes; i++) {
        for (const ggml_tensor * w : node_weights[i]) {
            if (held_weights.count(w) == 0) {
                node_chunk[ggml_graph_node(gf, i)] = units[unit_of.at(w)].chunk;
                break;
            }
        }
    }
}

bool mtmd_stream_plan::can_double_buffer() const {
    return std::count_if(chunks.begin(), chunks.end(), [&](const chunk & c) {
        return c.size > 0 && c.size <= max_slot_size;
    }) > 1;
}

size_t mtmd_stream_plan::place(bool double_buffer) {
    size_t slot    = 0;
    size_t largest = 0;
    for (const chunk & c : chunks) {
        largest = std::max(largest, c.size);
        if (c.size <= max_slot_size) {
            slot = std::max(slot, c.size);
        }
    }
    int i_slot = 0;
    for (chunk & c : chunks) {
        c.offset = held.size;
        if (double_buffer && c.size > 0 && c.size <= max_slot_size) {
            c.offset += i_slot * slot;
            i_slot = 1 - i_slot;
        }
    }
    return held.size + (double_buffer ? std::max(2 * slot, largest) : largest);
}

size_t mtmd_stream_staging_bytes(ggml_context * ctx_weights, ggml_backend_buffer_type_t buft, bool double_buffer) {
    std::unordered_map<std::string, size_t> layers;
    size_t slot    = MTMD_STREAM_MIN_CHUNK_BYTES;
    size_t largest = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(ctx_weights); t != nullptr; t = ggml_get_next_tensor(ctx_weights, t)) {
        const size_t      size  = get_staged_size(buft, t);
        const std::string layer = get_layer_name(t->name);
        largest = std::max(largest, size);
        if (!layer.empty()) {
            slot = std::max(slot, layers[layer] += size);
        }
    }
    return std::max(double_buffer ? 2 * slot : slot, largest);
}

bool mtmd_stream_force_single() {
    const char * env = std::getenv("LLAMA_MMPROJ_STREAM_SINGLE");
    return env != nullptr && std::atoi(env) != 0;
}

//
// mtmd_weight_stream
//

mtmd_weight_stream::mtmd_weight_stream(ggml_backend_t backend, ggml_backend_sched_t sched, ggml_context * ctx_weights,
                                       ggml_backend_sched_eval_callback cb_eval, void * cb_eval_user_data, size_t min_chunk) :
        backend(backend),
        sched(sched),
        ctx_weights(ctx_weights),
        min_chunk(min_chunk),
        cb_eval(cb_eval),
        cb_eval_user_data(cb_eval_user_data) {
}

mtmd_weight_stream::~mtmd_weight_stream() {
    release();
}

void mtmd_weight_stream::release() {
    // nothing may use the staging buffer or the host weights after this point
    if (copy_backend) {
        ggml_backend_synchronize(copy_backend.get());
    }
    if (staging) {
        ggml_backend_synchronize(backend);
    }
    if (cb_set) {
        ggml_backend_sched_set_eval_callback(sched, cb_eval, cb_eval_user_data);
        cb_set = false;
    }
    for (const saved_tensor & s : saved) {
        s.tensor->buffer = s.buffer;
        s.tensor->data   = s.data;
        s.tensor->extra  = s.extra;
    }
    saved.clear();
    segments.clear();
    chunk_event.clear();
    plan.reset();
    staging.reset();
    for (auto & ev : copy_events) {
        ev.reset();
    }
    copy_backend.reset();
}

bool mtmd_weight_stream::init_copy_backend() {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    if (!props.caps.async || !props.caps.events) {
        return false;
    }
    copy_backend.reset(ggml_backend_dev_init(dev, nullptr));
    for (auto & ev : copy_events) {
        ev.reset(ggml_backend_event_new(dev));
    }
    if (!copy_backend || !copy_events[0] || !copy_events[1]) {
        LOG_WRN("%s: no second stream on %s, using one staging slot\n", __func__, ggml_backend_dev_name(dev));
        for (auto & ev : copy_events) {
            ev.reset();
        }
        copy_backend.reset();
        return false;
    }
    return true;
}

bool mtmd_weight_stream::alloc_staging(size_t size) {
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    staging.reset(ggml_backend_buft_alloc_buffer(buft, size + ggml_backend_buft_get_alignment(buft)));
    if (!staging) {
        return false;
    }
    // not USAGE_WEIGHTS: the data changes while the graph runs, so backends must not cache anything derived from it
    // and have to clear the row padding of quantized tensors before each use, as for the weight copies of the scheduler
    ggml_backend_buffer_set_usage(staging.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
    stats.staging_bytes = size;
    return true;
}

bool mtmd_weight_stream::bind(const mtmd_stream_plan::chunk & chunk) {
    const uintptr_t align = std::max<uintptr_t>(1, ggml_backend_buffer_get_alignment(staging.get()));
    const uintptr_t base  = ((uintptr_t) ggml_backend_buffer_get_base(staging.get()) + align - 1) / align * align;
    for (const auto & item : chunk.items) {
        ggml_tensor * t = item.tensor;
        saved.push_back({ t, t->buffer, t->data, t->extra });
        t->buffer = nullptr;
        t->data   = nullptr;
        t->extra  = nullptr;
        if (ggml_backend_tensor_alloc(staging.get(), t, (void *) (base + chunk.offset + item.offset)) != GGML_STATUS_SUCCESS) {
            return false;
        }
    }
    return true;
}

static size_t get_compute_size(ggml_cgraph * gf, ggml_backend_buffer_type_t buft) {
    ggml_gallocr_ptr galloc(ggml_gallocr_new(buft));
    size_t size = 0;
    ggml_gallocr_reserve_n_size(galloc.get(), gf, nullptr, nullptr, &size);
    return size;
}

mtmd_weight_stream::status mtmd_weight_stream::begin(ggml_cgraph * gf, bool allow_double) {
    release();
    stats     = {};
    i_event   = 0;
    i_segment = 0;
    user_need = false;
    user_stop = false;

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);

    plan = std::make_unique<mtmd_stream_plan>(gf, ctx_weights, buft, min_chunk);
    if (plan->node_chunk.empty()) {
        return STATUS_UNSUPPORTED;
    }
    const auto is_host = [](const mtmd_stream_plan::chunk & chunk) {
        return std::all_of(chunk.items.begin(), chunk.items.end(), [](const mtmd_stream_plan::item & item) {
            return item.tensor->buffer != nullptr && ggml_backend_buffer_is_host(item.tensor->buffer);
        });
    };
    if (!is_host(plan->held) || !std::all_of(plan->chunks.begin(), plan->chunks.end(), is_host)) {
        return STATUS_UNSUPPORTED;
    }

    bool double_buffer = false;
    if (allow_double && plan->can_double_buffer()) {
        size_t free  = 0;
        size_t total = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(backend), &free, &total);
        free += ggml_backend_sched_get_buffer_size(sched, backend); // reused or replaced by this graph
        double_buffer = mtmd_stream_use_double_buffer(free, get_compute_size(gf, buft), plan->place(true), MTMD_STREAM_RESERVE_BYTES) &&
                        init_copy_backend();
    }
    if (double_buffer && !alloc_staging(plan->place(true))) {
        for (auto & ev : copy_events) {
            ev.reset();
        }
        copy_backend.reset();
        double_buffer = false;
    }
    if (!double_buffer && !alloc_staging(plan->place(false))) {
        return STATUS_FAILED;
    }

    // from here on, the weights point to the staging buffer
    bool ok = bind(plan->held);
    for (const auto & chunk : plan->chunks) {
        ok = ok && bind(chunk);
    }
    if (!ok) {
        release();
        return STATUS_FAILED;
    }

    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (is_view_op(node)) {
            continue;
        }
        if (!ggml_backend_supports_op(backend, node)) {
            LOG_WRN("%s: %s (%s) is not supported by %s\n", __func__, node->name, ggml_op_name(node->op), ggml_backend_name(backend));
            release();
            return STATUS_UNSUPPORTED;
        }
        ggml_backend_sched_set_tensor_backend(sched, node, backend);
    }

    ggml_backend_sched_set_eval_callback(sched, [](ggml_tensor * t, bool ask, void * user_data) {
        return static_cast<mtmd_weight_stream *>(user_data)->on_node(t, ask);
    }, this);
    cb_set = true;

    if (!ggml_backend_sched_alloc_graph(sched, gf)) {
        release();
        return double_buffer ? STATUS_RETRY_SINGLE : STATUS_FAILED;
    }
    if (ggml_backend_sched_get_n_splits(sched) != 1) {
        // the inputs of a split are copied before the callback can upload anything
        release();
        return STATUS_UNSUPPORTED;
    }

    init_segments(gf);

    chunk_event.assign(plan->chunks.size(), -1);
    stats.double_buffer = double_buffer;
    stats.n_chunks      = (int) plan->chunks.size();

    upload_items(plan->held);
    upload(segments[0].chunk);
    prefetch(1);

    return STATUS_OK;
}

// the scheduler lets the backend reorder the nodes, so this needs the allocated graph
void mtmd_weight_stream::init_segments(ggml_cgraph * gf) {
    const int n_nodes = ggml_graph_n_nodes(gf);
    int i_last = -1; // last node that reads the current chunk
    for (int i = 0; i < n_nodes; i++) {
        const auto it = plan->node_chunk.find(ggml_graph_node(gf, i));
        if (it == plan->node_chunk.end()) {
            continue;
        }
        if (segments.empty()) {
            segments.push_back({ it->second, ggml_graph_node(gf, 0), nullptr });
        } else if (segments.back().chunk != it->second) {
            // keep a normalization together with the scale and bias that follow it, backends can fuse them
            int i_first = i;
            while (i_first - 1 > i_last) {
                const ggml_tensor * prev = ggml_graph_node(gf, i_first - 1);
                if (!is_view_op(prev) && prev->op != GGML_OP_NORM && prev->op != GGML_OP_RMS_NORM && prev->op != GGML_OP_GROUP_NORM) {
                    break;
                }
                i_first--;
            }
            segments.back().last = ggml_graph_node(gf, i_first - 1);
            segments.push_back({ it->second, ggml_graph_node(gf, i_first), nullptr });
        }
        i_last = i;
    }
    GGML_ASSERT(!segments.empty());
    segments.back().last = ggml_graph_node(gf, n_nodes - 1);
}

void mtmd_weight_stream::upload_items(const mtmd_stream_plan::chunk & chunk) {
    ggml_backend_t dst = copy_backend ? copy_backend.get() : backend;
    for (const auto & item : chunk.items) {
        const size_t size = ggml_nbytes(item.tensor);
        ggml_backend_tensor_set_async(dst, item.tensor, item.host, 0, size);
        stats.uploaded_bytes += size;
    }
}

// the nodes that read the previous content of the destination must be computed
void mtmd_weight_stream::upload(int i_chunk) {
    const auto & chunk = plan->chunks[i_chunk];
    for (size_t i = 0; i < plan->chunks.size(); i++) {
        if (plan->chunks[i].overlaps(chunk)) {
            chunk_event[i] = -1;
        }
    }
    upload_items(chunk);
    if (copy_backend) {
        ggml_backend_event_record(copy_events[i_event].get(), copy_backend.get());
    }
    chunk_event[i_chunk] = i_event;
    i_event = 1 - i_event;
}

// upload the chunk of segment i_next if it does not overwrite the chunk of the segment before it
void mtmd_weight_stream::prefetch(size_t i_next) {
    if (!copy_backend || i_next >= segments.size()) {
        return;
    }
    const int cur  = segments[i_next - 1].chunk;
    const int next = segments[i_next].chunk;
    if (chunk_event[next] < 0 && !plan->chunks[next].overlaps(plan->chunks[cur])) {
        upload(next);
        stats.n_prefetched++;
    }
}

// the scheduler asks about every node in order, computes up to the first node that is needed, synchronizes the backend
// and then calls again with ask = false
bool mtmd_weight_stream::on_node(ggml_tensor * t, bool ask) {
    const bool in_segment = i_segment < segments.size();
    const bool is_last    = in_segment && t == segments[i_segment].last;

    if (ask) {
        if (in_segment && t == segments[i_segment].first) {
            const int i_chunk = segments[i_segment].chunk;
            if (chunk_event[i_chunk] < 0) {
                upload(i_chunk);
            }
            if (copy_backend) {
                ggml_backend_event_wait(backend, copy_events[chunk_event[i_chunk]].get());
            }
            prefetch(i_segment + 1);
        }
        user_need = cb_eval != nullptr && cb_eval(t, true, cb_eval_user_data);
        return is_last || user_need;
    }

    if (is_last) {
        i_segment++;
    }
    if (user_need && !cb_eval(t, false, cb_eval_user_data)) {
        user_stop = true;
        return false;
    }
    return true;
}

ggml_status mtmd_weight_stream::compute(ggml_cgraph * gf) {
    GGML_ASSERT(!segments.empty());
    ggml_status status = ggml_backend_sched_graph_compute(sched, gf);
    if (status == GGML_STATUS_SUCCESS && i_segment != segments.size() && !user_stop) {
        LOG_ERR("%s: only %zu of %zu segments were computed\n", __func__, i_segment, segments.size());
        status = GGML_STATUS_FAILED;
    }
    release();
    return status;
}
