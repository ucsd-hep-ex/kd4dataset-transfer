"""CPU pilot: does a full-feature teacher help a kinematics-only student when training data is small?

The teacher's logits are computed once and cached, so many small students can be trained on CPU.
Preprocessing is weaver's (configs/data/JetClass_full.yaml); models and the loss come from networks/kd_part.py.
A pilot only: PFN student, at most a few 100k jets. Decision rules: results/prereg/2026-12-23-pilot-cpu.md.

    python scripts/pilot_cached_kd.py cache --files 'DIR/train/*_000.root' --frac 0.2 --teacher CKPT --out train.pt
    python scripts/pilot_cached_kd.py cache --files 'DIR/train/*_001.root' --frac 0.02 --out val.pt
    python scripts/pilot_cached_kd.py cache --files 'DIR/val10k/*.root' --out test.pt
    python scripts/pilot_cached_kd.py train --train train.pt --val val.pt --test test.pt --n 20000 \
        --dw 0.9 --temp 1 --seed 1 --epochs 120 --batch 128 --out results/pilot_cpu/runs.jsonl
    python scripts/pilot_cached_kd.py report results/pilot_cpu/runs.jsonl
"""
import argparse
import glob
import importlib.util
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
FULL_YAML = os.path.join(REPO, 'configs/data/JetClass_full.yaml')


def kd_module():
    spec = importlib.util.spec_from_file_location('kd_part', os.path.join(REPO, 'networks/kd_part.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------------------------------------------------
def cache(args):
    from torch.utils.data import DataLoader
    from weaver.utils.dataset import SimpleIterDataset
    kd = kd_module()
    files = sorted(glob.glob(args.files))
    assert files, 'no files match %s' % args.files
    data = SimpleIterDataset({'_': files}, FULL_YAML, for_training=False, load_range_and_fraction=((0, args.frac), 1, 1),
                             fetch_by_files=True, fetch_step=1, name='cache')
    cfg = data.config
    names = list(cfg.input_dicts['pf_features'])
    kin = kd.feature_index(names, 'kin')
    teacher = None
    if args.teacher:
        teacher = kd.load_teacher('part', len(names), len(cfg.label_value), args.teacher)
    feats, masks, labels, logits = [], [], [], []
    t0, n = time.time(), 0
    for X, y, _ in DataLoader(data, batch_size=500, num_workers=0):
        inputs = [X[k] for k in cfg.input_names]
        if teacher is not None:
            with torch.no_grad():
                logits.append(teacher(*inputs).float())
        feats.append(inputs[1][:, kin].float())
        masks.append(inputs[3][:, 0].bool())
        labels.append(y[cfg.label_names[0]].long())
        n += len(labels[-1])
        if len(labels) % 20 == 0:
            print('%d jets, %.0f jets/s' % (n, n / (time.time() - t0)), flush=True)
    out = {'features': torch.cat(feats), 'mask': torch.cat(masks), 'label': torch.cat(labels), 'files': files,
           'frac': args.frac, 'feature_names': [names[i] for i in kin]}
    if logits:
        out['teacher_logits'] = torch.cat(logits)
        out['teacher_ckpt'] = args.teacher
        acc = (out['teacher_logits'].argmax(1) == out['label']).float().mean().item()
        print('teacher accuracy on these %d jets: %.4f' % (n, acc))
    torch.save(out, args.out)
    print('wrote %s: %d jets, class counts %s' % (args.out, n, torch.bincount(out['label']).tolist()))


# ----------------------------------------------------------------------------------------------------------------
def subset_per_class(label, n_total, num_classes=10):
    """First n_total/num_classes jets of each class, in file order (so smaller sets are nested in larger ones)."""
    per = n_total // num_classes
    idx = []
    for c in range(num_classes):
        where = (label == c).nonzero()[:, 0]
        assert len(where) >= per, 'class %d has only %d jets' % (c, len(where))
        idx.append(where[:per])
    return torch.cat(idx)


def forward(model, feats, mask):
    keep = int(mask.sum(1).max())  # padding beyond the longest jet of the batch changes nothing for a PFN
    m = mask[:, None, :keep].float()
    return model(None, feats[:, :, :keep].float() * m, None, m)


@torch.no_grad()
def predict(model, data, batch=2000):
    model.eval()
    out = [forward(model, data['features'][i:i + batch], data['mask'][i:i + batch])
           for i in range(0, len(data['label']), batch)]
    return torch.cat(out)


def train(args):
    from weaver.utils.nn.optimizer.ranger import Ranger
    from kd4dataset_transfer import metrics
    kd = kd_module()
    if args.threads:
        torch.set_num_threads(args.threads)
    tr, va, te = torch.load(args.train), torch.load(args.val), torch.load(args.test)
    idx = subset_per_class(tr['label'], args.n)
    x, m, y, t = tr['features'][idx], tr['mask'][idx], tr['label'][idx], tr['teacher_logits'][idx]

    torch.manual_seed(args.seed)                      # same initial weights in every arm of a seed
    model, _ = kd._build('pfn', x.shape[1], 10)
    order = torch.Generator().manual_seed(args.seed)  # same batches in every arm of a seed
    opt = Ranger(model.parameters(), lr=args.lr)
    decay = max(1, int(args.epochs * 0.3))            # weaver's default 'flat+decay' schedule
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, list(range(args.epochs - decay, args.epochs)), 0.01 ** (1. / decay))

    best = {'val_acc': -1}
    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(len(y), generator=order)
        tot = {'loss': 0.0, 'ce': 0.0, 'kd': 0.0, 'n': 0}
        for i in range(0, len(perm) - args.batch + 1, args.batch):
            b = perm[i:i + args.batch]
            logits = forward(model, x[b], m[b])
            ce, kdl = kd.kd_terms(logits, t[b], y[b], args.temp)
            loss = ce if args.dw == 0 else (1 - args.dw) * ce + args.dw * kdl
            opt.zero_grad()
            loss.backward()
            opt.step()
            for k, v in (('loss', loss), ('ce', ce), ('kd', kdl)):
                tot[k] += v.item()
            tot['n'] += 1
        sched.step()
        if not np.isfinite(tot['loss']):
            raise RuntimeError('loss is not finite in epoch %d' % epoch)
        if (epoch + 1) % args.val_every and epoch + 1 < args.epochs:
            continue
        val_acc = (predict(model, va).argmax(1) == va['label']).float().mean().item()
        if val_acc > best['val_acc']:
            best = {'val_acc': val_acc, 'epoch': epoch, 'state': {k: v.clone() for k, v in model.state_dict().items()}}
        print('n=%d dw=%g T=%g seed=%d epoch %d: loss=%.4f CE=%.4f KD=%.4f val_acc=%.4f (%.0fs)' % (
            args.n, args.dw, args.temp, args.seed, epoch, tot['loss'] / tot['n'], tot['ce'] / tot['n'],
            tot['kd'] / tot['n'], val_acc, time.time() - t0), flush=True)

    model.load_state_dict(best['state'])
    scores = torch.softmax(predict(model, te), 1).numpy()
    res = metrics.compute(te['label'].numpy(), scores)
    res['n_test'] = res.pop('n')
    row = {'n': args.n, 'dw': args.dw, 'temp': args.temp, 'seed': args.seed, 'epochs': args.epochs, 'batch': args.batch,
           'lr': args.lr, 'val_every': args.val_every, 'best_epoch': best['epoch'], 'val_acc': round(best['val_acc'], 5),
           'final_train_ce': round(tot['ce'] / tot['n'], 5), 'seconds': round(time.time() - t0), **res}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'a') as f:
        f.write(json.dumps(row) + '\n')
    print('RESULT ' + json.dumps(row), flush=True)


# ----------------------------------------------------------------------------------------------------------------
def report(args):
    rows = [json.loads(line) for line in open(args.jsonl)]
    for n in sorted({r['n'] for r in rows}):
        base = {r['seed']: r for r in rows if r['n'] == n and r['dw'] == 0}
        print('\nn = %d training jets' % n)
        accs = [base[s]['accuracy'] for s in sorted(base)]
        print('  baseline (dw=0):       acc %.4f +- %.4f over seeds %s' % (np.mean(accs), np.std(accs), sorted(base)))
        for dw, temp in sorted({(r['dw'], r['temp']) for r in rows if r['n'] == n and r['dw'] > 0}):
            arm = {r['seed']: r for r in rows if r['n'] == n and r['dw'] == dw and r['temp'] == temp}
            seeds = sorted(set(arm) & set(base))
            if not seeds:
                continue
            for key in ('accuracy', 'auc'):
                d = np.array([arm[s][key] - base[s][key] for s in seeds])
                print('  dw=%g T=%g  %-8s %.4f, paired diff %+.4f (per seed %s, %d/%d positive)' % (
                    dw, temp, key, np.mean([arm[s][key] for s in seeds]), d.mean(),
                    ' '.join('%+.4f' % v for v in d), int((d > 0).sum()), len(d)))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='action', required=True)
    p = sub.add_parser('cache')
    p.add_argument('--files', required=True); p.add_argument('--frac', type=float, default=1.0)
    p.add_argument('--teacher', default=''); p.add_argument('--out', required=True)
    p = sub.add_parser('train')
    for name in ('train', 'val', 'test', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--n', type=int, required=True); p.add_argument('--dw', type=float, required=True)
    p.add_argument('--temp', type=float, default=1.0); p.add_argument('--seed', type=int, required=True)
    p.add_argument('--epochs', type=int, required=True); p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=5e-3); p.add_argument('--val-every', type=int, default=1)
    p.add_argument('--threads', type=int, default=0)
    p = sub.add_parser('report'); p.add_argument('jsonl')
    args = ap.parse_args()
    {'cache': cache, 'train': train, 'report': report}[args.action](args)
