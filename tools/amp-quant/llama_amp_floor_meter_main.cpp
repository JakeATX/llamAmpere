// llama-amp-floor-meter: rate-distortion floor meter for an existing GGUF or for a planned type map, in seconds
// (reads the GGUF header only). See amp_floor_meter.h for the error model.
//
//   llama-amp-floor-meter --model file.gguf [--plan plan.txt] [--swap from=to ...] [--swap-re REGEX=type ...]
//                         [--sens file | --cal file] [--measured-kld X] [--per-tensor] [--sketch]

#include "amp_floor_meter.h"
#include "amp_global_alloc.h"
#include "amp_hilo.h"
#include "amp_mckp_alloc.h"
#include "ai4_v3_encode.h"
#include "gguf.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static ggml_type parse_type(const std::string & s) {
    ggml_type t = ai4_v3_parse_type(s.c_str());
    if (t != GGML_TYPE_COUNT) return t;
    for (int i = 0; i < GGML_TYPE_COUNT; ++i) {
        const char * n = ggml_type_name((ggml_type) i);
        if (n && strcasecmp(n, s.c_str()) == 0) return (ggml_type) i;
    }
    return GGML_TYPE_COUNT;
}

static void usage(const char * p) {
    printf("usage: %s --model <gguf> [--plan <name type file>] [--swap <from>=<to>]... [--swap-re <regex>=<type>]...\n"
           "          [--sens <file> | --cal <file>] [--measured-kld <x>] [--per-tensor] [--sketch]\n"
           "  --model         GGUF to read names, shapes and (without --plan) the stored types from\n"
           "  --plan          llama-amp-quantize --dump-plan / --plan-file style '<tensor> <type>' lines, type or HiLo spec (overrides types)\n"
           "  --swap          hypothetical: replace every tensor of type <from> by <to> (e.g. ait4_u2_512=ait5_u)\n"
           "  --swap-re       hypothetical: tensors whose name matches <regex> get <to> (applied after --swap, in order)\n"
           "  --cal           use measured probes from a matching .ampcal, including below-floor status\n"
           "  --sens          per-weight sensitivity overrides ('<tensor-or-group> <s>' lines)\n"
           "  --measured-kld  measured KLD of the metered plan: prints absolute per-group projections\n"
           "  --per-tensor    per-tensor table\n"
           "  --sketch        also print the scalar-sketch type map and the projected sketch/trellis error ratio\n", p);
}

int main(int argc, char ** argv) {
    std::string model, plan, sens, cal;
    std::vector<std::pair<ggml_type, ggml_type>> swaps;
    std::vector<std::pair<std::string, ggml_type>> swaps_re;
    bool per_tensor = false, sketch = false;
    amp::AmpFloorOptions opts;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) { usage(argv[0]); exit(2); } return argv[++i]; };
        if (a == "--model") model = next();
        else if (a == "--plan") plan = next();
        else if (a == "--cal") cal = next();
        else if (a == "--sens") sens = next();
        else if (a == "--per-tensor") per_tensor = true;
        else if (a == "--sketch") sketch = true;
        else if (a == "--measured-kld") opts.measured_total = atof(next().c_str());
        else if (a == "--swap" || a == "--swap-re") {
            const std::string v = next();
            const size_t eq = v.rfind('=');
            if (eq == std::string::npos) { fprintf(stderr, "ERROR: %s expects <from>=<to>\n", a.c_str()); return 2; }
            const ggml_type to = parse_type(v.substr(eq + 1));
            if (to == GGML_TYPE_COUNT) { fprintf(stderr, "ERROR: unknown type in '%s'\n", v.c_str()); return 2; }
            if (a == "--swap") {
                const ggml_type from = parse_type(v.substr(0, eq));
                if (from == GGML_TYPE_COUNT) { fprintf(stderr, "ERROR: unknown type in '%s'\n", v.c_str()); return 2; }
                swaps.emplace_back(from, to);
            } else {
                swaps_re.emplace_back(v.substr(0, eq), to);
            }
        }
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { fprintf(stderr, "ERROR: unknown argument '%s'\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (model.empty() || (!sens.empty() && !cal.empty())) { usage(argv[0]); return 2; }
    if (!sens.empty()) {
        std::string err;
        if (!amp::amp_floor_load_sens(sens, opts.sens_override, &err)) { fprintf(stderr, "ERROR: --sens: %s\n", err.c_str()); return 2; }
    }

    struct ggml_context * meta = nullptr;
    gguf_init_params gp = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context * gf = gguf_init_from_file(model.c_str(), gp);
    if (!gf) { fprintf(stderr, "ERROR: cannot read '%s'\n", model.c_str()); return 2; }

    std::unordered_map<std::string, ggml_type> plan_types;
    std::unordered_map<std::string, amp::AmpHiloSpec> plan_hilo;
    if (!plan.empty()) {
        std::ifstream f(plan);
        if (!f) { fprintf(stderr, "ERROR: cannot open --plan '%s'\n", plan.c_str()); return 2; }
        std::string line;
        while (std::getline(f, line)) {
            const size_t h = line.find('#');
            if (h != std::string::npos) line.resize(h);
            std::istringstream ss(line);
            std::string n, t;
            if (!(ss >> n >> t)) continue;
            const ggml_type tt = parse_type(t);
            if (tt != GGML_TYPE_COUNT) { plan_types[n] = tt; continue; }
            amp::AmpHiloSpec hs;
            if (!amp::amp_hilo_parse_spec(t, hs)) { fprintf(stderr, "ERROR: --plan: unknown type '%s'\n", t.c_str()); return 2; }
            plan_hilo[n] = hs;
        }
    }

    std::vector<amp::AmpFloorTensor> ts, ts0;  // ts0 = the file's own types (calibration base for --measured-kld)
    std::vector<int64_t> Ks;
    const bool overrides = !plan.empty() || !swaps.empty() || !swaps_re.empty();
    const int64_t nt = gguf_get_n_tensors(gf);
    for (int64_t i = 0; i < nt; ++i) {
        const char * name = gguf_get_tensor_name(gf, i);
        const ggml_tensor * t = ggml_get_tensor(meta, name);
        if (!t || ggml_n_dims(t) < 2) continue;  // norms, biases: not metered
        amp::AmpFloorTensor ft;
        ft.name   = name;
        ft.params = (double) ggml_nelements(t);
        ft.type   = t->type;
        ft.bytes  = (double) gguf_get_tensor_size(gf, i);
        ts0.push_back(ft);
        if (overrides) ft.bytes = 0.0;
        auto pit = plan_types.find(ft.name);
        if (pit != plan_types.end()) ft.type = pit->second;
        for (const auto & sw : swaps) if (ft.type == sw.first) ft.type = sw.second;
        for (const auto & sr : swaps_re) if (std::regex_search(ft.name, std::regex(sr.first))) ft.type = sr.second;
        if (const auto hit = plan_hilo.find(ft.name); hit != plan_hilo.end()) {   // a HiLo row split from the plan
            const int64_t m_hi = amp::amp_hilo_spec_rows(hit->second, t->ne[1]);
            const uint64_t nb = m_hi > 0 ? amp::amp_hilo_exact_bytes(hit->second.type_hi, hit->second.type_lo, t->ne[0], t->ne[1], m_hi,
                                                                     t->ne[2] * t->ne[3], false) : 0u;
            if (nb == 0) { fprintf(stderr, "ERROR: --plan: HiLo split of '%s' does not fit its shape\n", name); return 2; }
            ft.type    = hit->second.type_hi;
            ft.type_lo = hit->second.type_lo;
            ft.hi_frac = (double) m_hi / (double) amp::amp_hilo_packed_rows(t->ne[1]);
            ft.bytes   = (double) nb;
        }
        if (ft.bytes <= 0.0) {
            const size_t nb = amp::amp_exact_tensor_nbytes(ft.type, t->ne[0], t->ne[1], t->ne[2] * t->ne[3]);
            ft.bytes = nb > 0 ? (double) nb : 0.0;
        }
        ts.push_back(ft);
        Ks.push_back(t->ne[0]);
    }
    if (!cal.empty()) {
        amp::AmpCalReader reader;
        std::string err;
        if (!reader.open(cal, &err)) { fprintf(stderr, "ERROR: --cal: %s\n", err.c_str()); return 2; }
        const auto & md = reader.meta();
        const int64_t arch = gguf_find_key(gf, "general.architecture");
        if (arch < 0 || gguf_get_kv_type(gf, arch) != GGUF_TYPE_STRING || md.arch != gguf_get_val_str(gf, arch)) {
            fprintf(stderr, "ERROR: --cal: architecture mismatch\n");
            return 2;
        }
        std::unordered_map<std::string, double> params;
        for (const auto & tr : md.topology.tensors) {
            const ggml_tensor * t = ggml_get_tensor(meta, tr.name.c_str());
            if (!t || !std::equal(tr.ne, tr.ne + 4, t->ne)) {
                fprintf(stderr, "ERROR: --cal: model is missing '%s' or its shape differs\n", tr.name.c_str());
                return 2;
            }
            params[tr.name] = (double) ggml_nelements(t);
        }
        std::vector<amp::AmpFloorProbe> probes;
        for (const auto & p : md.probes) if (p.is_measured_ok()) probes.push_back(amp::amp_floor_probe(p));
        std::vector<amp::AmpFloorProbeSens> measured;
        if (!amp::amp_floor_sens_from_probes(probes, params, measured, &err)) {
            fprintf(stderr, "ERROR: --cal: %s\n", err.c_str());
            return 2;
        }
        for (const auto & s : measured) opts.sens_override[s.name] = s.sens;
        printf("[floor-meter] %zu sensitivities from measured --cal probes\n", measured.size());
    }
    // --measured-kld is the KLD of the FILE as stored. With --plan/--swap the hypothetical plan is projected from that
    // measurement through the model's error ratio, not re-labelled with it.
    double proj_ratio = 1.0;
    if (overrides && opts.measured_total > 0.0) {
        amp::AmpFloorOptions o0 = opts;
        o0.measured_total = 0.0;
        proj_ratio = amp::amp_floor_plan_ratio(ts0, ts, o0);
        printf("[floor-meter] PROJECTED: file measured %.6f -> this plan %.6f (model error ratio %.3f)\n",
               opts.measured_total, opts.measured_total * proj_ratio, proj_ratio);
        opts.measured_total *= proj_ratio;
    }
    const amp::AmpFloorReport rep = amp::amp_floor_meter(ts, opts);
    amp::amp_floor_print(rep, stdout, per_tensor);

    if (sketch) {
        std::vector<amp::AmpFloorTensor> sk = ts;
        int n_sw = 0;
        for (size_t i = 0; i < sk.size(); ++i) {
            const ggml_type tw = amp::amp_scalar_sketch_twin(sk[i].type, Ks[i]);
            if (tw == GGML_TYPE_COUNT) continue;
            sk[i].type = tw;
            sk[i].bytes = 0.0;
            ++n_sw;
        }
        amp::AmpFloorOptions o2 = opts;
        o2.measured_total = 0.0;
        const double r = amp::amp_floor_plan_ratio(sk, ts, o2);
        printf("[floor-meter] SKETCH: %d tensors swapped to scalar twins; projected trellis/sketch error ratio = %.3f "
               "(Gaussian SQNR model, LDLQ gains not modeled: calibrate once per model with one trellis/sketch pair)\n",
               n_sw, r);
    }
    gguf_free(gf);
    ggml_free(meta);
    return 0;
}
