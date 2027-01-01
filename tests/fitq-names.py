#!/usr/bin/env python3
"""Offline check of the FITQ 2.0 importers against published manifests, without weights.

usage: fitq-names.py TEST_BINARY DIR
DIR holds, per model, X.config.json, X.fitq_manifest.json and X.model.safetensors.index.json.
A sparse stand-in folder is made for each (real names and shapes, no data), every
tensor the model asks for is described, and every weight record must be used (vision excepted).
Glimmer models are checked a second time with layer_intermediate_sizes, a different size in every layer.
"""
import collections
import glob
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

ITEM = {'BF16': 2, 'F16': 2, 'F32': 4, 'I64': 8, 'U8': 1, 'I8': 1, 'F8_E4M3': 1}


def resign(meta, manifest):
    """signature and weights digest of an edited manifest"""
    logical = {}
    for name, r in manifest['tensors'].items():
        r = {k: v for k, v in r.items() if k not in ('parts', 'shard')}
        if isinstance(r.get('unit'), (int, float)):
            r['unit'] = struct.pack('>f', r['unit']).hex()
        logical[name] = r
    pre = {'tensor_sha256': meta['tensor_sha256'], 'tensors': logical}
    meta['weights_sha256'] = hashlib.sha256(
        json.dumps(pre, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    meta['signature'] = '0' * 64
    text = json.dumps(manifest, separators=(',', ':'))
    return text.replace('"signature":"' + '0' * 64 + '"',
                        '"signature":"' + hashlib.sha256(text.encode()).hexdigest() + '"')


def narrow_layers(config, manifest):
    """a different feed-forward size in every layer, in the config and in the shapes of its records"""
    tc = config.get('text_config', config)
    full, n = tc['intermediate_size'], tc['num_hidden_layers']
    sizes = [full - 128 * (i + 1) for i in range(n)]  # whole rotation blocks
    tc['layer_intermediate_sizes'] = sizes
    for name, r in manifest['tensors'].items():
        i = r.get('layer', -1)
        if name.startswith(('model.visual.', 'model.vision', 'VISION.')) or not 0 <= i < n or 'mlp' not in name:
            continue
        r['shape'] = [sizes[i] if d == full else d for d in r['shape']]
        if r.get('n') == full:
            r['n'] = sizes[i]


def stand_in(base, out, narrow=False):
    config = json.load(open(base + '.config.json'))
    manifest = json.load(open(base + '.fitq_manifest.json'))
    if narrow:
        narrow_layers(config, manifest)
    index = json.load(open(base + '.model.safetensors.index.json'))
    meta = manifest['meta']
    json.dump(config, open(out + '/config.json', 'w'))
    json.dump(index, open(out + '/model.safetensors.index.json', 'w'))
    tc = config.get('text_config', config)
    json.dump({'eos_token_id': tc.get('eos_token_id'), 'bos_token_id': tc.get('bos_token_id')},
              open(out + '/generation_config.json', 'w'))
    json.dump({'model': {'type': 'BPE', 'vocab': {}, 'merges': []}, 'added_tokens': [{'id': 0, 'content': '<|vision_pad|>', 'special': True}]},
              open(out + '/tokenizer.json', 'w'))
    plain = {}
    for r in manifest['tensors'].values():
        if r['kind'] == 'exact' and 'block_float' not in r:
            plain[r['parts']['data']] = (r['dtype'], r['shape'])
    shards = collections.defaultdict(list)
    for part, shard in index['weight_map'].items():
        shards[shard].append(part)
    for s in meta['shards']:
        header, at = {}, 0
        for part in shards[s['file']]:
            dtype, shape = plain.get(part, ('U8', [1]))
            size = ITEM[dtype]
            for d in shape:
                size *= d
            header[part] = {'dtype': dtype, 'shape': shape, 'data_offsets': [at, at + size]}
            at += size
        h = json.dumps(header).encode()
        with open(out + '/' + s['file'], 'wb') as f:
            f.write(len(h).to_bytes(8, 'little') + h)
            s['bytes'] = 8 + len(h) + at
            f.truncate(s['bytes'])
    # exact records are verified when the folder is opened: their digests become those of the stand-in zeros
    for name, r in manifest['tensors'].items():
        if r['kind'] == 'exact' and 'block_float' not in r and name in meta['tensor_sha256']:
            size = ITEM[r['dtype']]
            for d in r['shape']:
                size *= d
            meta['tensor_sha256'][name] = hashlib.sha256(bytes(size)).hexdigest()
    # the manifest names the stand-in shard sizes and digests, so it is signed again
    meta.pop('source_files', None)
    open(out + '/fitq_manifest.json', 'w').write(resign(meta, manifest))
    return config, manifest


def flip_norm(model, manifest):
    """one bit of one exact record changed in its shard; returns the record name"""
    shards = [s['file'] for s in manifest['meta']['shards']]
    for name, r in manifest['tensors'].items():
        if r['kind'] == 'exact' and 'block_float' not in r and name in manifest['meta']['tensor_sha256']:
            with open(model + '/' + shards[r['shard']], 'r+b') as f:
                n = int.from_bytes(f.read(8), 'little')
                at = 8 + n + json.loads(f.read(n))[r['parts']['data']]['data_offsets'][0]
                f.seek(at)
                c = f.read(1)[0]
                f.seek(at)
                f.write(bytes([c ^ 1]))
            return name
    return None


def wanted_glimmer(tc):
    d, v, n = tc['hidden_size'], tc['vocab_size'], tc['num_hidden_layers']
    sizes = tc.get('layer_intermediate_sizes') or [tc['intermediate_size']] * n
    h = tc['head_dim']
    q, kv = h * tc['num_attention_heads'], h * tc['num_key_value_heads']
    w = [('token_embd', 'rows', d, v), ('output', 'fitq', d, v), ('output_norm', 'plain', d, 1)]
    for i in range(n):
        b, ff = 'blk.%d.' % i, sizes[i]
        for name in ('attn_norm', 'post_attention_norm', 'ffn_norm', 'post_ffw_norm'):
            w.append((b + name, 'plain', d, 1))
        w += [(b + 'attn_q', 'fitq', d, q), (b + 'attn_k', 'fitq', d, kv), (b + 'attn_v', 'fitq', d, kv),
              (b + 'attn_output', 'fitq', q, d), (b + 'attn_gate', 'fitq', d, q),
              (b + 'attn_q_norm', 'plain', h, 1), (b + 'attn_k_norm', 'plain', h, 1),
              (b + 'ffn_gate', 'fitq', d, ff), (b + 'ffn_up', 'fitq', d, ff), (b + 'ffn_down', 'fitq', ff, d)]
    return [(x[0] + '.weight', x[1], x[2], x[3], 1) for x in w] + \
        [('feed_forward_length', 'kv', i, ff, 0) for i, ff in enumerate(sizes)]


def wanted_qwen4(tc, tensors, prefix):
    d, v, n = tc['hidden_size'], tc['vocab_size'], tc['num_hidden_layers']
    mtp = tc.get('mtp_num_hidden_layers', 0)
    hc, lr = tc['hc_count'], tc['hc_lowrank']
    hd = d * hc
    ne, ff, sh = tc['num_experts'], tc['moe_intermediate_size'], tc['shared_expert_intermediate_size']
    head, nh, nkv = tc['head_dim'], tc['num_attention_heads'], tc['num_key_value_heads']
    kd = tc['linear_key_head_dim'] * tc['linear_num_key_heads']
    vd = tc['linear_value_head_dim'] * tc['linear_num_value_heads']
    ih, idim = tc['indexer_n_heads'], tc['indexer_head_dim']
    ple = tc.get('ple_layer_ids', [])
    w = []

    def add(name, kind, a, b=1, c=1):
        w.append((name, kind, a, b, c))

    def kind_of(record):
        k = tensors[record]['kind']
        return 'fitq' if k in ('packed', 'plain8') else 'rows' if k in ('int8row', 'packedrow') else 'plain'

    def mat(name, record, a, b):
        add(name, kind_of(record), a, b)

    mat('token_embd.weight', prefix + 'embed_tokens.weight', d, v)
    mat('output.weight', 'lm_head.weight', d, v)
    add('output_hc_norm.weight', 'plain', hd)
    mat('output_hc_down.weight', prefix + 'hyper_connection_mixer.input_mix_weight_down.weight', hd, lr)
    mat('output_hc_up.weight', prefix + 'hyper_connection_mixer.input_mix_weight_up.weight', lr, hd)
    for i in range(n + mtp):
        b, p = 'blk.%d.' % i, prefix + 'layers.%d.' % i if i < n else 'mtp.layers.%d.' % (i - n)
        for side, src in (('attn', 'attn_hyper_connection.'), ('ffn', 'mlp_hyper_connection.')):
            add(b + 'hc_%s_norm.weight' % side, 'plain', hd)
            mat(b + 'hc_%s_down.weight' % side, p + src + 'input_mix_weight_down.weight', hd, lr)
            mat(b + 'hc_%s_up.weight' % side, p + src + 'input_mix_weight_up.weight', lr, hd)
            add(b + 'hc_%s_inject.weight' % side, 'plain', hd, hc)
            add(b + 'hc_%s_down_inject.weight' % side, 'absent', 0)
        add(b + 'ffn_gate_inp.weight', 'plain', d, ne)
        add(b + 'ffn_gate_inp_shexp.weight', 'plain', d, 1)
        for g, a, c in (('gate', d, sh), ('up', d, sh), ('down', sh, d)):
            mat(b + 'ffn_%s_shexp.weight' % g, p + 'mlp.shared_expert.%s_proj.weight' % g, a, c)
        add(b + 'ffn_gate_up_exps.weight', 'fitq', d, 2 * ff, ne)
        add(b + 'ffn_down_exps.weight', 'fitq', ff, d, ne)
        if i >= n or tc['layer_types'][i] != 'linear_attention':
            a = p + 'self_attn.'
            mat(b + 'attn_q.weight', a + 'q_proj.weight', d, 2 * head * nh)
            mat(b + 'attn_k.weight', a + 'k_proj.weight', d, head * nkv)
            mat(b + 'attn_v.weight', a + 'v_proj.weight', d, head * nkv)
            mat(b + 'attn_output.weight', a + 'o_proj.weight', head * nh, d)
            add(b + 'attn_q_norm.weight', 'plain', head)
            add(b + 'attn_k_norm.weight', 'plain', head)
            mat(b + 'indexer.q_proj.weight', a + 'indexer.index_qk_proj.weight', d, ih * idim)
            mat(b + 'indexer.k_proj.weight', a + 'indexer.index_qk_proj.weight', d, idim)
            add(b + 'indexer.q_norm.weight', 'plain', idim)
            add(b + 'indexer.k_norm.weight', 'plain', idim)
        else:
            a = p + 'linear_attn.'
            add(b + 'attn_qkv_gate.weight', 'absent', 0)
            mat(b + 'attn_qkv.weight', a + 'in_proj_qkv.weight', d, 2 * kd + vd)
            mat(b + 'attn_gate.weight', a + 'in_proj_z.weight', d, vd)
            add(b + 'ssm_conv1d.weight', 'plain', tc.get('linear_conv_kernel_dim', 4), 2 * kd + vd)
            add(b + 'ssm_dt.bias', 'plain', tc['linear_num_value_heads'])
            add(b + 'ssm_a', 'plain', tc['linear_num_value_heads'])
            add(b + 'ssm_beta.weight', 'plain', d, tc['linear_num_value_heads'])
            add(b + 'ssm_alpha.weight', 'plain', d, tc['linear_num_value_heads'])
            add(b + 'ssm_norm.weight', 'plain', tc['linear_value_head_dim'])
            mat(b + 'ssm_out.weight', a + 'out_proj.weight', vd, d)
        if i < n and i + 1 in ple:
            a = p + 'ple.'
            mat(b + 'ple_key.weight', a + 'key_proj.weight', d, hd)
            mat(b + 'ple_value.weight', a + 'value_proj.weight', d, d)
            for g in ('norm_key', 'norm_query', 'norm_conv'):
                add(b + 'ple_%s.weight' % g, 'plain', hd)
            add(b + 'ple_conv1d.weight', 'plain', tc['ple_conv_kernel_size'], hd)
        if i >= n:
            add(b + 'nextn.eh_proj.weight', 'absent', 0)
            mat(b + 'nextn.eh_proj_embd.weight', 'mtp.fc_embedding.weight', d, d)
            mat(b + 'nextn.eh_proj_hidden.weight', 'mtp.fc_hidden.weight', d, d)
            add(b + 'nextn.enorm.weight', 'plain', d)
            add(b + 'nextn.hnorm.weight', 'plain', hd)
            add(b + 'nextn.hc_head_norm.weight', 'plain', hd)
            mat(b + 'nextn.hc_head_down.weight', 'mtp.hyper_connection_mixer.input_mix_weight_down.weight', hd, lr)
            mat(b + 'nextn.hc_head_up.weight', 'mtp.hyper_connection_mixer.input_mix_weight_up.weight', lr, hd)
    if ple:
        shards = [r for name, r in tensors.items() if 'ngram_embedding.shard_' in name]
        add('per_layer_token_embd.weight', 'plain', shards[0]['shape'][1], sum(r['shape'][0] for r in shards))
    return w


def main():
    binary, src = sys.argv[1], sys.argv[2]
    failed = 0
    found = sorted(glob.glob(src + '/*.fitq_manifest.json'))
    bases = [p[:-len('.fitq_manifest.json')] for p in found]
    runs = [(b, False) for b in bases] + \
        [(b, True) for b in bases if json.load(open(b + '.config.json'))['model_type'].startswith('muse_glimmer')]
    for base, narrow in runs:
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(tmp + '/model')
            config, manifest = stand_in(base, tmp + '/model', narrow)
            tensors, tc = manifest['tensors'], config.get('text_config', config)
            if config['model_type'].startswith('muse_glimmer'):
                wanted = wanted_glimmer(tc)
            else:
                wanted = wanted_qwen4(tc, tensors, 'model.language_model.')
            with open(tmp + '/wanted', 'w') as f:
                for line in wanted:
                    f.write('%s %s %d %d %d\n' % line)
            run = subprocess.run([binary, tmp + '/model', tmp + '/wanted'], capture_output=True, text=True)
            flipped = flip_norm(tmp + '/model', manifest)
            bad = subprocess.run([binary, tmp + '/model', tmp + '/wanted'], capture_output=True, text=True)
        caught = flipped is not None and bad.returncode != 0 and 'digest' in bad.stdout + bad.stderr
        lines = run.stdout.splitlines()
        used = {x[5:] for x in lines if x.startswith('used ')}
        left = [n for n, r in tensors.items()
                if r['kind'] != 'signs' and n not in used
                and not n.startswith(('model.visual.', 'model.vision'))]
        nbytes = sum(int(x.split()[2]) for x in lines if x.startswith('bytes '))
        print(os.path.basename(base) + (' (one feed-forward size per layer)' if narrow else ''))
        print('  records %d, unused %d (vision not counted), FITQ tensor bytes %d' % (len(tensors), len(left), nbytes))
        for x in [x for x in lines if x.startswith(('bad ', 'checked '))][-12:] + ['unused ' + n for n in left[:12]]:
            print('  ' + x)
        print('  control: flipped bit in %s %s' % (flipped, 'refused' if caught else 'ACCEPTED'))
        if run.returncode or left or not caught:
            print('  FAILED ' + run.stderr.strip()[-600:])
            failed += 1
    print('%d runs of %d models, %d failed' % (len(runs), len(found), failed))
    return 1 if failed or not found else 0


if __name__ == '__main__':
    sys.exit(main())
