"""How aligned are a student's hidden representations with a teacher's, epoch by epoch?

Post hoc on saved checkpoints: every model is run in eval mode on the same fixed jets, and three depths are
compared (masked mean of the last particle block, class token after the final norm, logits).

    python scripts/alignment.py cache --data-dir DIR --out jets.pt          # weaver preprocessing, once
    python scripts/alignment.py run --jets jets.pt --ckpt-root DIR --out rows.json

`--ckpt-root` holds `models/ParT_{kin,kinpid,full}.pt` and `runs/<run id>/net_epoch-<N>_state.pt`.

Metrics, student S against teacher T on n jets (rows of X and Y, centred):
  cka, cka_res     linear CKA (Kornblith et al. 2019); `_res` after subtracting class means, because the 10-class
                   structure alone makes any two taggers look alike
  proc, proc_res   orthogonal Procrustes distance of the unit-norm matrices, 0 = same up to rotation, max 2
                   (the measure Ding, Denain and Steinhardt 2021 found most reliable)
  knn, knn_class   mean fraction of shared 10 nearest neighbours (cosine); `_class` among jets of the same class
  r2_s2t, r2_t2s   held-out variance of T explained by a ridge fit on S, and the reverse
  kin_unexp_share  held-out error of a ridge fit of T on the kin teacher, as a share of T's variance (can exceed
                   1). What is left holds the extra inputs' contribution, but also non-linear functions of the
                   kinematics and the difference between two independently trained networks, so it is not a
                   measure of the extra inputs alone
  r2_s2t_unexp     r2_s2t for that left-over part of T (residuals are out of sample for every jet)
  agree, kl        top-1 agreement and mean KL(T || S) of the outputs
  grad_cos_*       cosine between the gradients of the label loss and of the KD loss on the student's weights
  probe_*          held-out R2 of a ridge probe from the class token to jet-level summaries of the inputs the
                   student does not see (particle ID counts; track displacement as the network gets it,
                   tanh(d0) and tanh(dz), not in physical units)
None of these is "higher is better" by itself; read them against the controls in `run` (two baseline seeds,
the no-KD baseline against each teacher, teacher against teacher)."""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, 'networks'))
sys.path.insert(0, REPO)

KIN, KINPID = [0, 1, 2, 3, 4, 15, 16], list(range(11)) + [15, 16]       # positions in JetClass_full.yaml
TEACHERS = {'kin': ('ParT_kin.pt', KIN), 'kinpid': ('ParT_kinpid.pt', KINPID), 'full': ('ParT_full.pt', None)}
ARMS = {'base': 'kd1m-dw0-t1-s%d-a100', 'kd_kin': 'kd1m-tkin-dw0.9-t1-s%d', 'kd_kinpid': 'kd1m-tkinpid-dw0.9-t1-s%d',
        'kd_full': 'kd1m-tfullpub-dw0.9-t1-s%d'}
DEPTHS = ('particles', 'cls', 'logits')
PRIV = ('n_lepton', 'n_charged_hadron', 'n_neutral_hadron', 'n_photon', 'mean_abs_tanh_d0', 'max_abs_tanh_d0',
        'mean_abs_tanh_dz', 'frac_abs_tanh_d0_above_0.1')


# ---------------------------------------------------------------------------------------------------------------
# metrics (pure functions of feature matrices; tested in tests/test_alignment.py)
# ---------------------------------------------------------------------------------------------------------------
def centre(x, labels=None):
    """Subtract the mean; with labels, the mean of each class."""
    x = x.double()
    if labels is None:
        return x - x.mean(0)
    out = x.clone()
    for c in labels.unique():
        out[labels == c] -= x[labels == c].mean(0)
    return out


def cka(x, y):
    x, y = centre(x), centre(y)
    return ((y.T @ x).norm() ** 2 / ((x.T @ x).norm() * (y.T @ y).norm())).item()


def procrustes(x, y):
    x, y = centre(x), centre(y)
    x, y = x / x.norm(), y / y.norm()
    return max(0.0, 2 - 2 * torch.linalg.svdvals(x.T @ y).sum().item())


def mutual_knn(x, y, k=10, groups=None):
    """Mean fraction of the k nearest neighbours (cosine, after centring) that a jet has in both spaces. With
    `groups`, neighbours are searched among jets of the same group only."""
    def neighbours(z):
        z = torch.nn.functional.normalize(centre(z).float(), dim=1)
        sim = z @ z.T
        sim.fill_diagonal_(-2)
        return sim.topk(k, dim=1).indices

    if groups is None:
        nx, ny = neighbours(x), neighbours(y)
        return (nx.unsqueeze(2) == ny.unsqueeze(1)).any(2).float().mean().item()
    parts = [(mutual_knn(x[groups == g], y[groups == g], k), int((groups == g).sum())) for g in groups.unique()]
    return sum(v * n for v, n in parts) / sum(n for _, n in parts)


def ridge_r2(x, y, half, rel_lambda=1e-3):
    """Variance of y explained on the jets after `half` by a ridge fit of y on x from the jets before it. Also
    returns the held-out prediction and residual, both centred with the training means."""
    x, y = x.double(), y.double()
    w, mx, my = ridge_fit(x[:half], y[:half], rel_lambda)
    yb = y[half:] - my
    res = yb - (x[half:] - mx) @ w
    return 1 - (res ** 2).sum().item() / (yb ** 2).sum().item(), w, (mx, my)


def ridge_fit(x, y, rel_lambda=1e-3):
    mx, my = x.mean(0), y.mean(0)
    xa, ya = x - mx, y - my
    gram = xa.T @ xa
    lam = rel_lambda * gram.diagonal().mean()
    return torch.linalg.solve(gram + lam * torch.eye(x.shape[1], dtype=x.dtype, device=x.device), xa.T @ ya), mx, my


def unexplained(x, y, half):
    """(y centred, the part of it a ridge fit on x does not predict), out of sample for every jet: the jets
    before `half` in two folds, each predicted from the other, and the jets after it from all jets before it.
    An in-sample residual before `half` would be smaller than the held-out one after it."""
    x, y = x.double(), y.double()
    q, n = half // 2, len(x)
    yc, res = torch.empty_like(y), torch.empty_like(y)
    for fit, out in ((slice(q, half), slice(0, q)), (slice(0, q), slice(q, half)), (slice(0, half), slice(half, n))):
        w, mx, my = ridge_fit(x[fit], y[fit])
        yc[out] = y[out] - my
        res[out] = yc[out] - (x[out] - mx) @ w
    return yc, res


def compare(s, t, labels, sub, half, kin_t=None):
    """All representation metrics of S against T at one depth. `sub` indexes the jets used for neighbours."""
    out = {'cka': cka(s, t), 'cka_res': cka(centre(s, labels), centre(t, labels)),
           'proc': procrustes(s, t), 'proc_res': procrustes(centre(s, labels), centre(t, labels)),
           'knn': mutual_knn(s[sub], t[sub]), 'knn_class': mutual_knn(s[sub], t[sub], groups=labels[sub]),
           'r2_s2t': ridge_r2(s, t, half)[0], 'r2_t2s': ridge_r2(t, s, half)[0]}
    if kin_t is not None:           # the part of T a ridge fit on the kin teacher does not predict
        tc, rest = unexplained(kin_t, t, half)
        out['kin_unexp_share'] = (rest[half:] ** 2).sum().item() / (tc[half:] ** 2).sum().item()
        out['r2_s2t_unexp'] = ridge_r2(s, rest, half)[0]
    return out


def output_fidelity(s_logits, t_logits, labels):
    ls, lt = s_logits.double().log_softmax(1), t_logits.double().log_softmax(1)
    return {'agree': (ls.argmax(1) == lt.argmax(1)).double().mean().item(),
            'kl': (lt.exp() * (lt - ls)).sum(1).mean().item(),
            'acc': (ls.argmax(1) == labels).double().mean().item()}


def privileged_targets(features, mask):
    """Jet-level summaries of the per-particle inputs a kinematics-only model does not get. features: (n, 17, P)
    in the order of JetClass_full.yaml, mask: (n, 1, P)."""
    m = mask[:, 0] > 0
    f = lambda i: features[:, i] * m                                    # noqa: E731
    charged = (features[:, 5] != 0) & m
    n_ch = charged.sum(1).clamp(min=1)
    d0, dz = features[:, 11].abs() * charged, features[:, 13].abs() * charged
    cols = [f(9).sum(1) + f(10).sum(1), f(6).sum(1), f(7).sum(1), f(8).sum(1), d0.sum(1) / n_ch, d0.max(1).values,
            dz.sum(1) / n_ch, ((d0 > 0.1) & charged).sum(1) / n_ch]
    return torch.stack(cols, 1).double()


# ---------------------------------------------------------------------------------------------------------------
# models and features
# ---------------------------------------------------------------------------------------------------------------
def load_model(path, feature_idx, device):
    import kd_part
    model, _ = kd_part._build('part', 17 if feature_idx is None else len(feature_idx), 10, feature_idx)
    model.load_state_dict(torch.load(path, map_location='cpu'), strict=True)
    return model.eval().to(device)


def forward_depths(model, features, vectors, mask):
    """(particles, cls, logits) of a Wrapper around ParticleTransformer; the same computation as its forward."""
    part = model.mod
    if model.feature_idx is not None:
        features = features[:, model.feature_idx]
    x, padding = part._forward_encoder(features, v=vectors, mask=mask)
    keep = (~padding).unsqueeze(-1)
    pooled = (x * keep).sum(1) / keep.sum(1).clamp(min=1)
    cls = part._forward_aggregator(x, padding)
    return pooled, cls, part.fc(cls)


@torch.no_grad()
def features_of(model, jets, device, batch=1000):
    outs = [[], [], []]
    for i in range(0, len(jets['labels']), batch):
        args = [jets[k][i:i + batch].to(device) for k in ('features', 'vectors', 'mask')]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device != 'cpu'):   # as in training
            for o, v in zip(outs, forward_depths(model, args[0], args[1], args[2].bool())):
                o.append(v.float())
    return dict(zip(DEPTHS, (torch.cat(o) for o in outs)))


def grad_cosines(student, teacher_logits, jets, device, n_batches=8, batch=512):
    """Cosine between the summed gradients of CE(labels) and of KL(teacher || student) on the student's weights,
    over all parameters and by group. Eval mode, full precision."""
    groups = {'embed': ('mod.embed', 'mod.pair_embed'), 'blocks': ('mod.blocks',), 'cls_blocks': ('mod.cls_blocks', 'mod.cls_token'),
              'head': ('mod.norm', 'mod.fc')}
    params = [(n, p) for n, p in student.named_parameters() if p.requires_grad]
    sums = {name: [torch.zeros_like(p) for _, p in params] for name in ['ce'] + list(teacher_logits)}
    for b in range(n_batches):
        sl = slice(b * batch, (b + 1) * batch)
        args = [jets[k][sl].to(device) for k in ('features', 'vectors', 'mask')]
        logits = forward_depths(student, args[0], args[1], args[2].bool())[2].double()
        logp = logits.log_softmax(1)
        losses = {'ce': torch.nn.functional.nll_loss(logp, jets['labels'][sl].to(device))}
        for name, tl in teacher_logits.items():
            pt = tl[sl].to(device).double().softmax(1)
            losses[name] = (pt * (pt.clamp_min(1e-30).log() - logp)).sum(1).mean()
        for name, loss in losses.items():
            grads = torch.autograd.grad(loss, [p for _, p in params], retain_graph=True, allow_unused=True)
            for acc, g in zip(sums[name], grads):
                if g is not None:
                    acc += g
    out = {}
    for name in teacher_logits:
        for gname, prefixes in list(groups.items()) + [('all', ('',))]:
            idx = [i for i, (n, _) in enumerate(params) if n.startswith(prefixes)]
            a = torch.cat([sums['ce'][i].flatten() for i in idx]).double()
            b = torch.cat([sums[name][i].flatten() for i in idx]).double()
            out['grad_cos_%s_%s' % (gname, name)] = (a @ b / (a.norm() * b.norm()).clamp_min(1e-30)).item()
    return out


# ---------------------------------------------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------------------------------------------
def cache(args):
    """Preprocess the first `--fraction` of every file in --data-dir with weaver, shuffle once, save tensors."""
    import glob
    from weaver.utils.dataset import SimpleIterDataset
    files = sorted(glob.glob(os.path.join(args.data_dir, '*.root')))
    data = SimpleIterDataset({'_': files}, os.path.join(REPO, 'configs/data/JetClass_full.yaml'), for_training=False,
                             load_range_and_fraction=((0, args.fraction), 1, 1), fetch_by_files=True, fetch_step=1,
                             name='alignment')
    cols = {'features': [], 'vectors': [], 'mask': [], 'labels': []}
    for x, y, _ in torch.utils.data.DataLoader(data, batch_size=2000, num_workers=0):
        cols['features'].append(x['pf_features'].float())
        cols['vectors'].append(x['pf_vectors'].float())
        cols['mask'].append(x['pf_mask'].float())
        cols['labels'].append(y['_label_'].long())
    jets = {k: torch.cat(v) for k, v in cols.items()}
    order = torch.randperm(len(jets['labels']), generator=torch.Generator().manual_seed(0))
    jets = {k: v[order] for k, v in jets.items()}
    torch.save(jets, args.out)
    print('saved %d jets, per class %s' % (len(order), torch.bincount(jets['labels']).tolist()))


def run(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    jets = torch.load(args.jets)
    n = len(jets['labels'])
    labels, half, sub = jets['labels'].to(device), n // 2, torch.arange(min(args.knn_jets, n), device=device)
    rows = []

    def add(kind, **kw):
        rows.append(dict(kind=kind, **kw))
        with open(args.out, 'w') as f:
            json.dump({'n_jets': n, 'knn_jets': len(sub), 'rows': rows}, f, indent=1)

    teachers = {name: features_of(load_model(os.path.join(args.ckpt_root, 'models', file), idx, device), jets, device)
                for name, (file, idx) in TEACHERS.items()}
    priv = privileged_targets(jets['features'], jets['mask']).to(device)

    def probes(cls):
        return {'probe_' + name: ridge_r2(cls, priv[:, i:i + 1], half)[0] for i, name in enumerate(PRIV)}

    def against(feats, target, kin_ref=None):
        out = {}
        for depth in DEPTHS:
            kin_t = None if kin_ref is None else kin_ref[depth]
            out.update({'%s_%s' % (depth, k): v for k, v in compare(feats[depth], target[depth], labels, sub, half, kin_t).items()})
        out.update(output_fidelity(feats['logits'], target['logits'], labels))
        return out

    for name, feats in teachers.items():                       # teachers: accuracy, probes, teacher against teacher
        add('teacher', model=name, **output_fidelity(feats['logits'], feats['logits'], labels), **probes(feats['cls']))
        for other, ofeats in teachers.items():
            if other != name:
                add('teacher_vs_teacher', model=name, teacher=other, **against(feats, ofeats))
    print('teachers done', flush=True)

    final = {}
    for arm, pattern in ARMS.items():
        for seed in args.seeds:
            for epoch in args.epochs:
                path = os.path.join(args.ckpt_root, 'runs', pattern % seed, 'net_epoch-%d_state.pt' % epoch)
                student = load_model(path, KIN, device)
                feats = features_of(student, jets, device)
                grads = grad_cosines(student, {k: v['logits'] for k, v in teachers.items()}, jets, device)
                add('student', arm=arm, seed=seed, epoch=epoch, acc=output_fidelity(feats['logits'], feats['logits'], labels)['acc'],
                    **probes(feats['cls']), **grads)
                for tname, tfeats in teachers.items():
                    add('student_vs_teacher', arm=arm, seed=seed, epoch=epoch, teacher=tname,
                        **against(feats, tfeats, None if tname == 'kin' else teachers['kin']))
                final[arm, seed, epoch] = {k: v.cpu() for k, v in feats.items()}
                print(arm, seed, epoch, 'acc %.4f' % rows[-4]['acc'], flush=True)

    to = lambda f: {k: v.to(device) for k, v in f.items()}      # noqa: E731
    seeds = args.seeds
    for epoch in args.epochs:                                  # controls: seed against seed, arm against arm
        for arm in ARMS:
            for i, a in enumerate(seeds):
                for b in seeds[i + 1:]:
                    add('seed_vs_seed', arm=arm, seed=a, other_seed=b, epoch=epoch,
                        **against(to(final[arm, a, epoch]), to(final[arm, b, epoch])))
        for i, arm in enumerate(ARMS):
            for other in list(ARMS)[i + 1:]:
                add('arm_vs_arm', arm=arm, other_arm=other, seed=seeds[0], epoch=epoch,
                    **against(to(final[arm, seeds[0], epoch]), to(final[other, seeds[0], epoch])))
    print('wrote %d rows to %s' % (len(rows), args.out))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='action', required=True)
    p = sub.add_parser('cache')
    p.add_argument('--data-dir', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--fraction', type=float, default=0.06, help='leading fraction of every file (default: 6k jets per class)')
    p = sub.add_parser('run')
    p.add_argument('--jets', required=True)
    p.add_argument('--ckpt-root', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2])
    p.add_argument('--epochs', type=int, nargs='+', default=[0, 1, 2, 4, 7, 11, 15, 20, 25, 29])
    p.add_argument('--knn-jets', type=int, default=10000)
    args = ap.parse_args(argv)
    {'cache': cache, 'run': run}[args.action](args)


if __name__ == '__main__':
    main()
