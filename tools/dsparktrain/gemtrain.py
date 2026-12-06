#!/usr/bin/env python3
"""GEMDRAFT trainer: high-efficiency QAT at ship size (453,522,464 B Q8_0 + F16 fold) with:
  - Exact Q8_0 fake-quant + FP16 fold STE from step 1
  - Optional full-rank residual fold training (--free-fold): fold = fp16_ste(lm_truth @ bf16_ste(H) + delta_fold)
    and fold_bias = lm_truth @ b + delta_fold_b, regularized back to lm_truth @ H for rare/unseen tokens
  - Variance-reduced Rao-Blackwellized expected accepted length objective (eliminates 1/p(t) gradient spikes)
  - Union-support smooth acceptance + slot-weighted target KL + top-64 dark-knowledge KL
  - Optional KL(mb||p)-guarded mode-bias acceptance term (never mode-collapses temp=1 sampling)
  - Multi-scale dataset mixing (short/medium chat + 16K-100K long-context sequences via fast_dspark)
  - Per-group AdamW learning rates + EMA master weights + full eval with exact KL(mb||p) audit
"""
import argparse, json, math, os, random, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dspark as D  # noqa: E402
import fast_dspark as FD  # noqa: E402


def sync(dev):
    if dev == 'cuda':
        torch.cuda.synchronize()


def parse_dsets(spec):
    """Comma-separated list of PREFIX:SEQ.bin[:WEIGHT]. Returns list of (DumpSet, weight)."""
    if not spec:
        return []
    out = []
    for part in spec.split(','):
        part = part.strip()
        if not part:
            continue
        toks = part.split(':')
        p, s = toks[0], toks[1]
        w = float(toks[2]) if len(toks) > 2 else 1.0
        out.append((D.DumpSet(p, s), w))
    return out


def load_seq_host(ds, i):
    """Load sequence tensors with feat kept on CPU (pinned/sliced on demand for 100K sequences!)."""
    s, fo, L, npr, to = ds.rows[i]
    f = np.asarray(ds.feat[fo:fo + L])
    if ds.dtype == 'bf16':
        feat = torch.from_numpy(f.view(np.int16).copy()).view(torch.bfloat16)
    else:
        feat = torch.from_numpy(f.copy())
    nt = L - max(0, npr - 1)
    t = np.asarray(ds.top[to:to + nt])
    ids = torch.from_numpy(t[:, :ds.K].copy()).long()
    vals = torch.from_numpy(t[:, ds.K:].copy().view(np.float32))
    return dict(
        toks=torch.from_numpy(ds.toks[i].astype(np.int64)),
        n_prompt=npr, len=L, feat=feat,
        top_ids=ids, top_vals=vals, row0=max(0, npr - 1),
        eog=torch.tensor(ds.eog, dtype=torch.long),
    )


def build_W_ste(P, fr, free_fold=False, fold_fixed=None):
    W = {}
    for n, v in P.items():
        if n in (D.H_NAME, 'delta_fold', 'delta_fold_b'):
            continue
        if n in D.GLOBAL_MATS or n.endswith(tuple(f'{m}.weight' for m in D.LAYER_MATS)):
            W[n] = v + (D.q8_0_fq(v) - v).detach()
        else:
            W[n] = v
    if fold_fixed is not None:
        W['fold'], W['fold_b'] = fold_fixed
        return W
    H, b = P[D.H_NAME], P['dspark_hidden_out.bias']
    Hb = H + (H.detach().to(torch.bfloat16).float() - H.detach())
    lm = fr.lm[:D.V_UNPAD]
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    fold = lm.float() @ Hb
    fold_b = lm.float() @ b
    torch.backends.cuda.matmul.allow_tf32 = prev
    if free_fold and 'delta_fold' in P:
        fold = fold + P['delta_fold']
        fold_b = fold_b + P['delta_fold_b']
    W['fold'] = fold + (fold.detach().half().float() - fold.detach())
    W['fold_b'] = fold_b
    return W


@torch.no_grad()
def build_W_eval(P, fr, free_fold=False, fold_fixed=None):
    W = {}
    for n, v in P.items():
        if n in (D.H_NAME, 'delta_fold', 'delta_fold_b'):
            continue
        if n in D.GLOBAL_MATS or n.endswith(tuple(f'{m}.weight' for m in D.LAYER_MATS)):
            W[n] = D.q8_0_fq(v.detach())
        else:
            W[n] = v.detach()
    if fold_fixed is not None:
        W['fold'], W['fold_b'] = fold_fixed
        return W
    H = P[D.H_NAME].detach()
    b = P['dspark_hidden_out.bias'].detach()
    if free_fold and 'delta_fold' in P:
        # Compute exact f32 lm_truth @ bf16(H) + delta_fold, then round to fp16 (matches gemexport.py)
        Hb = H.to(torch.bfloat16).float()
        prev = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        Pfull = torch.empty(D.V_PAD, D.RANK, device=H.device, dtype=torch.float32)
        cfull = torch.empty(D.V_PAD, device=H.device, dtype=torch.float32)
        df = P['delta_fold'].detach().float()
        db = P['delta_fold_b'].detach().float()
        try:
            for i in range(0, D.V_PAD, 65536):
                j = min(D.V_PAD, i + 65536)
                L = fr.lm[i:j].float()
                blk = L @ Hb
                cb = L @ b.float()
                if i < D.V_UNPAD:
                    u = min(j, D.V_UNPAD) - i
                    blk[:u] = blk[:u] + df[i:i + u]
                    cb[:u] = cb[:u] + db[i:i + u]
                Pfull[i:j] = blk.half().float()
                cfull[i:j] = cb
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev
        W['fold'], W['fold_b'] = Pfull, cfull
    else:
        W['fold'], W['fold_b'] = fr.fold(H, b)
    return W


@torch.no_grad()
def evaluate(P, fr, ds, walk, stride=1, max_seq=0, free_fold=False, fold_fixed=None,
             roundsim=True, tag='', chunk=64, max_len_filter=0, min_len_filter=0):
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    dev = fr.lm.device
    W = build_W_eval(P, fr, free_fold=free_fold, fold_fixed=fold_fixed)
    acc = dict(
        n=0, sumA=np.zeros(walk), sumR=np.zeros(walk), sumAmb=np.zeros(walk), sumRmb=np.zeros(walk),
        E=np.zeros(walk), Emb=np.zeros(walk), rs=[0.0, 0.0], rsmb=[0.0, 0.0],
        kl_mb_p=0.0, kl_p_mb=0.0, target_H=0.0, kl_cnt=0, pt0=0, n_seq=0,
    )
    idx = list(range(len(ds)))
    if max_seq:
        idx = idx[:max_seq]
    for i in idx:
        S = load_seq_host(ds, i)
        if min_len_filter and S['len'] < min_len_filter:
            continue
        if max_len_filter and S['len'] > max_len_filter:
            continue
        toks_g = S['toks'].to(dev)
        top_ids_g = S['top_ids'].to(dev)
        top_vals_g = S['top_vals'].to(dev)
        eog_g = S['eog'].to(dev)
        lo, hi = S['n_prompt'], S['len'] - 1 - walk
        if hi < lo:
            continue
        an = torch.arange(lo, hi + 1, stride, device=dev)
        a_min, a_max = int(an.min()), int(an.max())
        ctx_info = FD.build_ctx_kv_chunked(W, S['feat'], a_min, a_max, dtype=torch.float32)
        f_an = S['feat'][(an - 1).cpu()].to(dev)
        f_rnn_an = FD.ctx_f_rnn(W, f_an, dtype=torch.float32)

        cs, cms = [], []
        offs = torch.arange(1, walk + 1, device=dev)
        for ci in range(0, an.shape[0], chunk):
            a = an[ci:ci + chunk]
            cur = FD.block_forward_fast(W, fr, ctx_info['kv'], ctx_info['k0'], a, toks_g[a], dtype=torch.float32)
            tdat = toks_g[a[:, None] + offs[None, :]]
            prevs = torch.cat([toks_g[a][:, None], tdat[:, :-1]], 1)
            rows = a[:, None] + offs[None, :] - 1 - S['row0']
            logits = [l for _, l in D.walk_teacher(W, fr, cur, f_rnn_an[ci:ci + chunk], prevs, walk, False)]
            A, C, Am, Cm, Cmc = [], [], [], [], []
            for s_idx, l in enumerate(logits):
                p = D.target_p(top_vals_g[rows[:, s_idx]])
                pid = top_ids_g[rows[:, s_idx]][:, :p.shape[1]]
                q, qid, _ = D.draft_q(l)
                r = D.accept_terms(p, pid, q, qid, tdat[:, s_idx], eog=eog_g, want_mb=True)
                A.append(r['A']); C.append(r['c']); Am.append(r['Amb']); Cm.append(r['cmb_is']); Cmc.append(r['cmb'])
                acc['pt0'] += int(r['pt0'].sum())
                if s_idx == 0:
                    mk = FD.mb_mode_law_kl(p, pid, q, qid, eog=eog_g)
                    acc['kl_mb_p'] += float(mk['kl_mb_p'].sum())
                    acc['kl_p_mb'] += float(mk['kl_p_mb'].sum())
                    acc['target_H'] += float(mk['target_H'].sum())
                    acc['kl_cnt'] += p.shape[0]
            A, C, Am, Cm, Cmc = (torch.stack(x, 1).double() for x in (A, C, Am, Cm, Cmc))
            E, reach = D.chain_E(A, C)
            Em, reachm = D.chain_E(Am, Cm)
            acc['n'] += A.shape[0]
            acc['sumA'] += (reach * A).sum(0).cpu().numpy(); acc['sumR'] += reach.sum(0).cpu().numpy()
            acc['sumAmb'] += (reachm * Am).sum(0).cpu().numpy(); acc['sumRmb'] += reachm.sum(0).cpu().numpy()
            acc['E'] += E.sum(0).cpu().numpy(); acc['Emb'] += Em.sum(0).cpu().numpy()
            cs.append(C); cms.append(Cmc)
        acc['n_seq'] += 1
        if roundsim and stride == 1:
            c = torch.cat(cs); cm = torch.cat(cms)
            v = np.ones(c.shape[0], bool)
            for key, cc in (('rs', c), ('rsmb', cm)):
                S_, T_ = D.round_sim(cc, v)
                acc[key][0] += S_; acc[key][1] += T_
        del ctx_info, f_rnn_an
    torch.backends.cuda.matmul.allow_tf32 = prev
    n = max(acc['n'], 1)
    kc = max(acc['kl_cnt'], 1)
    out = dict(
        tag=tag, n_anchors=acc['n'], n_seq=acc['n_seq'], stride=stride,
        alpha=(acc['sumA'] / np.maximum(acc['sumR'], 1e-30)).round(4).tolist(),
        alpha_mb=(acc['sumAmb'] / np.maximum(acc['sumRmb'], 1e-30)).round(4).tolist(),
        E=(acc['E'] / n).round(4).tolist(), E_mb=(acc['Emb'] / n).round(4).tolist(),
        tok_round_sim=round(acc['rs'][1] / acc['rs'][0], 4) if acc['rs'][0] else None,
        tok_round_sim_mb=round(acc['rsmb'][1] / acc['rsmb'][0], 4) if acc['rsmb'][0] else None,
        kl_mb_p=round(acc['kl_mb_p'] / kc, 5),
        kl_p_mb=round(acc['kl_p_mb'] / kc, 5),
        target_H=round(acc['target_H'] / kc, 4),
        p_t_zero_rows=acc['pt0'], secs=round(time.time() - t0, 2),
    )
    out['anchors_per_s'] = round(acc['n'] / max(out['secs'], 1e-9), 1)
    return out


def make_param_groups(P, a):
    """Group parameters by architectural role for clean QAT dynamics."""
    g_backbone, g_norms, g_fuse, g_markov_w1, g_head, g_fold = [], [], [], [], [], []
    for n, p in P.items():
        if n == 'dspark_fuse.weight':
            g_fuse.append(p)
        elif n == 'markov_w1.weight':
            g_markov_w1.append(p)
        elif n in ('delta_fold', 'delta_fold_b'):
            g_fold.append(p)
        elif n in (D.H_NAME, 'dspark_hidden_out.bias', 'joint_proj.weight', 'joint_proj.bias'):
            g_head.append(p)
        elif n.endswith(tuple(f'{m}.weight' for m in D.LAYER_MATS)):
            g_backbone.append(p)
        else:
            g_norms.append(p)
    groups = [
        dict(name='backbone', params=g_backbone, lr=a.lr, weight_decay=a.wd),
        dict(name='norms', params=g_norms, lr=a.lr * a.lr_norm_mult, weight_decay=0.0),
        dict(name='fuse', params=g_fuse, lr=a.lr * a.lr_fuse_mult, weight_decay=0.0),
        dict(name='markov_w1', params=g_markov_w1, lr=a.lr * a.lr_w1_mult, weight_decay=a.wd_w1),
        dict(name='head', params=g_head, lr=a.lr * a.lr_head_mult, weight_decay=a.wd),
    ]
    if g_fold:
        groups.append(dict(name='delta_fold', params=g_fold, lr=a.lr * a.lr_fold_mult, weight_decay=a.wd_fold))
    return [g for g in groups if g['params']]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--w0', required=True); ap.add_argument('--drafter', required=True); ap.add_argument('--bf16', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--train', help='comma-separated PREFIX:SEQ[:WEIGHT]')
    ap.add_argument('--sel', help='comma-separated PREFIX:SEQ[:TAG_WEIGHT]')
    ap.add_argument('--sel-long', help='optional long-context selection PREFIX:SEQ')
    ap.add_argument('--rep', help='PREFIX:SEQ')
    ap.add_argument('--rep-long', help='optional long-context report PREFIX:SEQ')
    ap.add_argument('--init'); ap.add_argument('--eval-only', action='store_true')
    ap.add_argument('--shipped-fold', action='store_true')
    ap.add_argument('--walk', type=int, default=4)
    ap.add_argument('--steps', type=int, default=1200)
    ap.add_argument('--lr', type=float, default=3e-5)
    ap.add_argument('--lr-norm-mult', type=float, default=2.0)
    ap.add_argument('--lr-fuse-mult', type=float, default=10.0)
    ap.add_argument('--lr-w1-mult', type=float, default=1.0)
    ap.add_argument('--lr-head-mult', type=float, default=1.5)
    ap.add_argument('--lr-fold-mult', type=float, default=1.0)
    ap.add_argument('--warmup', type=int, default=30)
    ap.add_argument('--min-lr-ratio', type=float, default=0.05)
    ap.add_argument('--wd', type=float, default=0.0)
    ap.add_argument('--wd-w1', type=float, default=1e-3)
    ap.add_argument('--wd-fold', type=float, default=2e-2)
    ap.add_argument('--free-fold', action='store_true', help='train delta_fold [V,256] and delta_fold_b [V] residuals')
    ap.add_argument('--loss-mode', default='rb', choices=['rb', 'exact_raw', 'mb_raw'],
                    help='rb=Rao-Blackwellized variance-reduced (default); exact_raw/mb_raw=Claude baseline')
    ap.add_argument('--mb-weight', type=float, default=0.25, help='blend weight on mb acceptance in rb mode')
    ap.add_argument('--union-weight', type=float, default=0.5, help='blend of union-support vs top20 exact acceptance')
    ap.add_argument('--kl', type=float, default=0.25, help='slot-weighted target verifier p KL weight')
    ap.add_argument('--dk-kl', type=float, default=0.05, help='slot-weighted top-64 dark-knowledge KL weight')
    ap.add_argument('--mbkl-hinge', type=float, default=0.022, help='hinge threshold for KL(mb||p) penalty')
    ap.add_argument('--mbkl-weight', type=float, default=1.0, help='penalty weight above mbkl-hinge')
    ap.add_argument('--seqs-per-step', type=int, default=4)
    ap.add_argument('--anchors-per-seq', type=int, default=512)
    ap.add_argument('--long-anchors-per-seq', type=int, default=256)
    ap.add_argument('--chunk', type=int, default=64)
    ap.add_argument('--bf16-base', action='store_true')
    ap.add_argument('--ema', type=float, default=0.99, help='EMA decay on fp32 masters (0 = off)')
    ap.add_argument('--eval-every', type=int, default=100)
    ap.add_argument('--eval-stride', type=int, default=4)
    ap.add_argument('--eval-long-stride', type=int, default=2)
    ap.add_argument('--select', default='E_mb', choices=['E_mb', 'E', 'combo'])
    ap.add_argument('--long-sel-weight', type=float, default=0.5, help='weight of sel_long in selection score')
    ap.add_argument('--max-eval-seq', type=int, default=0)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--no-act-q', action='store_true')
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    dev = a.device
    D.ACT_Q = not a.no_act_q
    fr = D.Frozen(a.w0, dev)

    P = {k: v.to(dev) for k, v in D.load_drafter_masters(a.drafter, a.bf16).items()}
    if a.free_fold:
        P['delta_fold'] = torch.zeros(D.V_UNPAD, D.RANK, device=dev, dtype=torch.float32)
        P['delta_fold_b'] = torch.zeros(D.V_UNPAD, device=dev, dtype=torch.float32)

    if a.init:
        sd = torch.load(a.init, map_location=dev, weights_only=True)
        for k in list(P.keys()):
            if k in sd:
                P[k] = sd[k].to(dev).float()
        if 'delta_fold' in sd and not a.free_fold:
            a.free_fold = True
            P['delta_fold'] = sd['delta_fold'].to(dev).float()
            P['delta_fold_b'] = sd['delta_fold_b'].to(dev).float()

    log = open(os.path.join(a.out, 'log.jsonl'), 'a')

    def emit(d):
        print(json.dumps(d), flush=True); log.write(json.dumps(d) + '\n'); log.flush()

    fold_fixed = None
    if a.shipped_fold:
        t = D.load_gguf_tensors(a.drafter)
        fold_fixed = (torch.from_numpy(D.gguf_f32(t['dspark_hidden_out.fold'])).to(dev),
                      torch.from_numpy(D.gguf_f32(t['dspark_hidden_out.fold_bias'])).to(dev))

    if a.eval_only:
        for attr, name in (('sel', 'sel'), ('sel_long', 'sel_long'), ('rep', 'rep'), ('rep_long', 'rep_long')):
            spec = getattr(a, attr)
            if not spec:
                continue
            for ds, _ in parse_dsets(spec):
                emit(dict(eval=name, **evaluate(P, fr, ds, a.walk, 1, a.max_eval_seq,
                                                free_fold=a.free_fold, fold_fixed=fold_fixed, tag=name, chunk=a.chunk)))
        return 0

    train_sets = parse_dsets(a.train)
    assert train_sets, '--train required'
    sel_sets = parse_dsets(a.sel) if a.sel else []
    sel_ds = sel_sets[0][0] if sel_sets else None
    sel_long_ds = parse_dsets(a.sel_long)[0][0] if a.sel_long else None

    for n in list(P.keys()):
        P[n] = torch.nn.Parameter(P[n])
    params = list(P.values())
    names = list(P.keys())
    groups = make_param_groups(P, a)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.99), eps=1e-8)

    def lr_lambda(s):
        if s < a.warmup:
            return (s + 1) / max(1, a.warmup)
        prog = min(1.0, (s - a.warmup) / max(1, a.steps - a.warmup))
        return a.min_lr_ratio + (1.0 - a.min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    ema_P = {k: v.detach().clone() for k, v in P.items()} if a.ema > 0 else None

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    def score_eval(r_short, r_long):
        def _val(r):
            if a.select == 'E':
                return r['E'][-1]
            if a.select == 'combo':
                return 0.5 * r['E'][-1] + 0.5 * r['E_mb'][-1]
            return r['E_mb'][-1]
        if r_short is not None and r_long is not None:
            return (1.0 - a.long_sel_weight) * _val(r_short) + a.long_sel_weight * _val(r_long)
        return _val(r_short if r_short is not None else r_long)

    def run_eval(cur_P, step_num, prefix=''):
        rs = evaluate(cur_P, fr, sel_ds, a.walk, a.eval_stride, a.max_eval_seq,
                      free_fold=a.free_fold, tag=prefix + 'sel', chunk=a.chunk) if sel_ds is not None else None
        rl = evaluate(cur_P, fr, sel_long_ds, a.walk, a.eval_long_stride, a.max_eval_seq,
                      free_fold=a.free_fold, tag=prefix + 'sel_long', chunk=min(a.chunk, 32)) if sel_long_ds is not None else None
        if rs is not None:
            emit(dict(step=step_num, eval=prefix + 'sel', **rs))
        if rl is not None:
            emit(dict(step=step_num, eval=prefix + 'sel_long', **rl))
        return score_eval(rs, rl)

    best = None
    if sel_ds is not None or sel_long_ds is not None:
        best = run_eval(P, 0)
        torch.save({k: v.detach().cpu() for k, v in P.items()}, os.path.join(a.out, 'best.pt'))

    # Sampling state per train dataset
    ds_weights = np.array([w for _, w in train_sets], dtype=np.float64)
    ds_weights /= ds_weights.sum()
    ds_orders = []
    for ds, _ in train_sets:
        od = list(range(len(ds)))
        random.shuffle(od)
        ds_orders.append([od, 0])

    def next_seq(d_idx):
        od, oi = ds_orders[d_idx]
        idx = od[oi % len(od)]
        oi += 1
        if oi % len(od) == 0:
            random.shuffle(od)
        ds_orders[d_idx][1] = oi
        return load_seq_host(train_sets[d_idx][0], idx)

    offs = torch.arange(1, a.walk + 1, device=dev)
    for step in range(1, a.steps + 1):
        sync(dev); t0 = time.time()
        opt.zero_grad(set_to_none=True)
        W = build_W_ste(P, fr, free_fold=a.free_fold)

        # Sample sequences according to dataset weights
        batches = []
        for _ in range(a.seqs_per_step):
            d_idx = int(np.random.choice(len(train_sets), p=ds_weights))
            S = next_seq(d_idx)
            lo, hi = S['n_prompt'], S['len'] - 1 - a.walk
            if hi < lo:
                continue
            an = torch.arange(lo, hi + 1, device=dev)
            cap = a.long_anchors_per_seq if S['len'] > 12000 else a.anchors_per_seq
            if an.shape[0] > cap:
                an = an[torch.randperm(an.shape[0], device=dev)[:cap]].sort().values
            batches.append((S, an))
        if not batches:
            continue
        n_all = sum(an.shape[0] for _, an in batches)
        Wl = {k: v.detach().requires_grad_(v.requires_grad) for k, v in W.items()}

        n_tot, lsum, esum, embsum, klsum, mbklsum = 0, 0.0, 0.0, 0.0, 0.0, 0.0
        for S, an in batches:
            toks_g = S['toks'].to(dev)
            top_ids_g = S['top_ids'].to(dev)
            top_vals_g = S['top_vals'].to(dev)
            eog_g = S['eog'].to(dev)

            a_min, a_max = int(an.min()), int(an.max())
            ctx_info = FD.build_ctx_kv_chunked(Wl, S['feat'], a_min, a_max, dtype=torch.float32)
            ctx_leaves = [(k.detach().requires_grad_(True), v.detach().requires_grad_(True)) for k, v in ctx_info['kv']]

            f_an_feat = S['feat'][(an - 1).cpu()].to(dev)
            f_rnn_out = FD.ctx_f_rnn(Wl, f_an_feat, dtype=torch.float32)
            f_rnn_leaf = f_rnn_out.detach().requires_grad_(True)

            seq_chunk = min(a.chunk, 32) if S['len'] > 12000 else a.chunk
            for ci in range(0, an.shape[0], seq_chunk):
                sub = an[ci:ci + seq_chunk]
                cur = FD.block_forward_fast(Wl, fr, ctx_leaves, ctx_info['k0'], sub, toks_g[sub],
                                            dtype=torch.float32, use_ckpt=(S['len'] > 12000))
                tdat = toks_g[sub[:, None] + offs[None, :]]
                prevs = torch.cat([toks_g[sub][:, None], tdat[:, :-1]], 1)
                rows = sub[:, None] + offs[None, :] - 1 - S['row0']
                logits = [l for _, l in D.walk_teacher(Wl, fr, cur, f_rnn_leaf[ci:ci + seq_chunk], prevs, a.walk, a.bf16_base)]

                A_list, Au_list, C_list, Amb_list, Cmb_list = [], [], [], [], []
                KL_list, DK_list, MBKL_list = [], [], []
                for s_idx, l in enumerate(logits):
                    tv = top_vals_g[rows[:, s_idx]]
                    ti = top_ids_g[rows[:, s_idx]]
                    p = D.target_p(tv)
                    pid = ti[:, :p.shape[1]]
                    q, qid, _ = D.draft_q(l)
                    want_mb = (a.loss_mode == 'mb_raw') or (a.loss_mode == 'rb' and a.mb_weight > 0)
                    r = D.accept_terms(p, pid, q, qid, tdat[:, s_idx], eog=eog_g, want_mb=want_mb)
                    A_list.append(r['A']); C_list.append(r['c'])
                    if want_mb:
                        Amb_list.append(r['Amb']); Cmb_list.append(r['cmb_is'])
                    if a.loss_mode == 'rb' and a.union_weight > 0:
                        Au_list.append(FD.union_accept(p, pid, l))
                    if a.kl > 0 or a.dk_kl > 0:
                        lsm = torch.log_softmax(l, -1)
                        if a.kl > 0:
                            ls = lsm.gather(1, pid)
                            KL_list.append((p * (torch.log(p.clamp_min(1e-30)) - ls)).sum(-1))
                        if a.dk_kl > 0:
                            p64 = torch.softmax(tv.float(), -1)
                            ls64 = lsm.gather(1, ti)
                            DK_list.append((p64 * (torch.log(p64.clamp_min(1e-30)) - ls64)).sum(-1))
                    if a.loss_mode == 'rb' and a.mb_weight > 0 and a.mbkl_weight > 0:
                        mk = FD.mb_mode_law_kl(p, pid, q, qid, eog=eog_g)
                        MBKL_list.append(mk['kl_mb_p'])

                A_t = torch.stack(A_list, 1)
                C_t = torch.stack(C_list, 1)
                E_ex, reach_ex = D.chain_E(A_t, C_t)
                if Amb_list:
                    Amb_t = torch.stack(Amb_list, 1)
                    Cmb_t = torch.stack(Cmb_list, 1)
                    E_mb, reach_mb = D.chain_E(Amb_t, Cmb_t)
                else:
                    E_mb = E_ex

                if a.loss_mode == 'exact_raw':
                    loss_vec = -E_ex[:, -1]
                    if KL_list:
                        loss_vec = loss_vec + a.kl * torch.stack(KL_list, 1).sum(1)
                elif a.loss_mode == 'mb_raw':
                    loss_vec = -E_mb[:, -1]
                    if KL_list:
                        loss_vec = loss_vec + a.kl * torch.stack(KL_list, 1).sum(1)
                else:
                    # Rao-Blackwellized variance-reduced expected accepted length:
                    # slot s marginal value = reach_s * (1 + future_E_s), completely detached from 1/p(t)!
                    with torch.no_grad():
                        # future_E[s] = expected accepted drafts strictly after slot s given slot s accepted
                        # E_ex[:, -1] - E_ex[:, s] = reach_s * c_s * future_E[s], so compute backwards cleanly:
                        A_d = A_t.detach()
                        C_d = C_t.detach()
                        fut = torch.zeros_like(A_d)
                        for s_idx in range(a.walk - 2, -1, -1):
                            fut[:, s_idx] = A_d[:, s_idx + 1] + C_d[:, s_idx + 1] * fut[:, s_idx + 1]
                        w_ex = reach_ex.detach() * (1.0 + fut)  # [n, walk]
                        w_norm = w_ex / w_ex.mean(dim=1, keepdim=True).clamp_min(1e-6)
                        if Amb_list:
                            Am_d = Amb_t.detach(); Cm_d = Cmb_t.detach()
                            futm = torch.zeros_like(Am_d)
                            for s_idx in range(a.walk - 2, -1, -1):
                                futm[:, s_idx] = Am_d[:, s_idx + 1] + Cm_d[:, s_idx + 1] * futm[:, s_idx + 1]
                            w_mb = reach_mb.detach() * (1.0 + futm)

                    A_blend = (1.0 - a.union_weight) * A_t + a.union_weight * torch.stack(Au_list, 1) if Au_list else A_t
                    acc_obj = (1.0 - a.mb_weight) * (w_ex * A_blend).sum(1)
                    if a.mb_weight > 0:
                        acc_obj = acc_obj + a.mb_weight * (w_mb * Amb_t).sum(1)
                    loss_vec = -acc_obj
                    if KL_list:
                        loss_vec = loss_vec + a.kl * (w_norm * torch.stack(KL_list, 1)).sum(1)
                    if DK_list:
                        loss_vec = loss_vec + a.dk_kl * (w_norm * torch.stack(DK_list, 1)).sum(1)
                    if MBKL_list:
                        mbkl_t = torch.stack(MBKL_list, 1)
                        pen = torch.relu(mbkl_t - a.mbkl_hinge)
                        loss_vec = loss_vec + a.mbkl_weight * (w_norm * pen).sum(1)
                        mbklsum += float(mbkl_t[:, 0].detach().sum())

                loss = loss_vec.sum() / n_all
                loss.backward()
                lsum += float(loss.detach()) * n_all
                esum += float(E_ex[:, -1].detach().sum())
                embsum += float(E_mb[:, -1].detach().sum())
                if KL_list:
                    klsum += float(torch.stack(KL_list, 1).detach().sum())
                n_tot += sub.shape[0]

            # Backprop into f_rnn and all context layers (chunked for 100K memory safety)
            if f_rnn_leaf.grad is not None:
                torch.autograd.backward([f_rnn_out], [f_rnn_leaf.grad])
            FD.backward_ctx_kv_chunked(Wl, S['feat'], ctx_leaves, ctx_info['k0'], ctx_info['a_max'], dtype=torch.float32)
            del ctx_info, ctx_leaves, f_rnn_out, f_rnn_leaf

        g = [(W[k], Wl[k].grad) for k in W if Wl[k].grad is not None and W[k].requires_grad]
        torch.autograd.backward([o for o, _ in g], [gg for _, gg in g])
        if step == 1:
            emit(dict(step=1, params_without_grad=[n for n, p in zip(names, params) if p.grad is None or not bool(p.grad.abs().sum() > 0)]))
        gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
        opt.step(); sched.step()
        if ema_P is not None:
            decay = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for k, v in P.items():
                    ema_P[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)

        sync(dev); dt = time.time() - t0
        if step % 10 == 0 or step == 1:
            emit(dict(
                step=step, loss=round(lsum / max(n_tot, 1), 4),
                E_tr=round(esum / max(n_tot, 1), 4), Emb_tr=round(embsum / max(n_tot, 1), 4),
                kl=round(klsum / max(n_tot, 1), 4), mbkl=round(mbklsum / max(n_tot, 1), 5),
                anchors=n_tot, max_seq_len=max(S['len'] for S, _ in batches),
                secs=round(dt, 3), anchors_per_s=round(n_tot / max(dt, 1e-6), 1),
                lr=round(sched.get_last_lr()[0], 8), grad_norm=round(gn, 4),
                mem_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == 'cuda' else None,
            ))

        if (sel_ds is not None or sel_long_ds is not None) and (step % a.eval_every == 0 or step == a.steps):
            sc = run_eval(P, step, prefix='')
            cand_P, cand_sc, cand_tag = P, sc, 'raw'
            if ema_P is not None and step >= 50:
                sc_ema = run_eval(ema_P, step, prefix='ema_')
                if sc_ema > cand_sc:
                    cand_P, cand_sc, cand_tag = ema_P, sc_ema, 'ema'
            if best is None or cand_sc > best:
                best = cand_sc
                torch.save({k: v.detach().cpu() for k, v in cand_P.items()}, os.path.join(a.out, 'best.pt.tmp'))
                os.replace(os.path.join(a.out, 'best.pt.tmp'), os.path.join(a.out, 'best.pt'))
                emit(dict(step=step, saved='best.pt', src=cand_tag, best=round(best, 5)))

    torch.save({k: v.detach().cpu() for k, v in P.items()}, os.path.join(a.out, 'last.pt'))
    if ema_P is not None:
        torch.save({k: v.detach().cpu() for k, v in ema_P.items()}, os.path.join(a.out, 'ema_last.pt'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
