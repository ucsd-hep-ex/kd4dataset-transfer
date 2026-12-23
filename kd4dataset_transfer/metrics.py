"""JetClass metrics from a weaver prediction file (`--predict-output pred.root`).

Accuracy, macro one-vs-one AUC (what weaver logs as roc_auc_score) and the background rejections of the
ParT paper: for each signal class, 1/FPR against QCD at a fixed signal efficiency, using the two-class
discriminant p_sig / (p_sig + p_QCD).

    uv run python -m kd4dataset_transfer.metrics pred.root [more.root ...] [--json out.json]
"""
import argparse
import json

import numpy as np

CLASSES = ['QCD', 'Hbb', 'Hcc', 'Hgg', 'H4q', 'Hqql', 'Zqq', 'Wqq', 'Tbqq', 'Tbl']
# signal efficiency at which each rejection is quoted (ParT paper, Table 1)
SIG_EFF = {'Hbb': 0.5, 'Hcc': 0.5, 'Hgg': 0.5, 'H4q': 0.5, 'Hqql': 0.99, 'Zqq': 0.5, 'Wqq': 0.5, 'Tbqq': 0.5, 'Tbl': 0.995}


def load_predictions(paths, classes=CLASSES):
    import uproot
    labels, scores = [], []
    for path in paths:
        with uproot.open(path) as f:
            tree = f[f.keys()[0]]
            arr = tree.arrays(['label_%s' % c for c in classes] + ['score_label_%s' % c for c in classes], library='np')
        labels.append(np.stack([arr['label_%s' % c] for c in classes], 1).argmax(1))
        scores.append(np.stack([arr['score_label_%s' % c] for c in classes], 1).astype(np.float64))
    return np.concatenate(labels), np.concatenate(scores)


def rejection(sig_score, bkg_score, sig_eff):
    """1/FPR at the threshold that keeps a fraction `sig_eff` of the signal."""
    thr = np.quantile(sig_score, 1.0 - sig_eff)
    fpr = np.mean(bkg_score >= thr)
    return float('inf') if fpr == 0 else 1.0 / fpr


def compute(labels, scores, classes=CLASSES, sig_eff=SIG_EFF, bkg='QCD'):
    from sklearn.metrics import roc_auc_score
    out = {'n': int(len(labels)), 'accuracy': float(np.mean(scores.argmax(1) == labels))}
    present = np.unique(labels)
    if len(present) == len(classes):
        out['auc'] = float(roc_auc_score(labels, scores / scores.sum(1, keepdims=True), average='macro', multi_class='ovo'))
    b = classes.index(bkg)
    for name, eff in sig_eff.items():
        s = classes.index(name)
        if s not in present or b not in present:
            continue
        disc = scores[:, s] / np.clip(scores[:, s] + scores[:, b], 1e-12, None)
        out['rej_%s_%g' % (name, 100 * eff)] = rejection(disc[labels == s], disc[labels == b], eff)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--json', default=None)
    args = ap.parse_args()
    res = compute(*load_predictions(args.paths))
    for k, v in res.items():
        print('%-16s %s' % (k, ('%.5f' % v) if isinstance(v, float) and v < 10 else ('%.0f' % v if isinstance(v, float) else v)))
    if args.json:
        with open(args.json, 'w') as f:
            json.dump(res, f, indent=1)


if __name__ == '__main__':
    main()
