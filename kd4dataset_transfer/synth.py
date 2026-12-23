"""Synthetic JetClass-like ROOT files for pipeline checks (not physics).

The class is only weakly visible in the kinematics and clearly visible in the particle-ID flags,
so a full-feature teacher beats a kinematics-only student, as on real JetClass.

    uv run python -m kd4dataset_transfer.synth OUTDIR [--jets-per-file 2000] [--files-per-class 2]
"""
import argparse
import os

import numpy as np

from kd4dataset_transfer.metrics import CLASSES

FILE_NAMES = {'QCD': 'ZJetsToNuNu', 'Hbb': 'HToBB', 'Hcc': 'HToCC', 'Hgg': 'HToGG', 'H4q': 'HToWW4Q', 'Hqql': 'HToWW2Q1L',
              'Zqq': 'ZToQQ', 'Wqq': 'WToQQ', 'Tbqq': 'TTBar', 'Tbl': 'TTBarLep'}


def make_file(path, class_idx, n_jets, rng):
    import awkward as ak
    import uproot
    nper = rng.integers(8, 40, size=n_jets)
    total = int(nper.sum())
    jet_of = np.repeat(np.arange(n_jets), nper)
    width = 0.15 + 0.01 * class_idx  # weak kinematic handle
    deta = rng.normal(0, width, total)
    dphi = rng.normal(0, width, total)
    pt = rng.exponential(10.0, total) + 0.5
    jet_eta = rng.normal(0, 1.0, n_jets)
    eta = jet_eta[jet_of] + deta
    px, py, pz = pt * np.cos(dphi), pt * np.sin(dphi), pt * np.sinh(eta)
    energy = np.sqrt(px ** 2 + py ** 2 + pz ** 2) * 1.001
    jet_px, jet_py = np.bincount(jet_of, px, n_jets), np.bincount(jet_of, py, n_jets)
    jet_pt, jet_energy = np.hypot(jet_px, jet_py), np.bincount(jet_of, energy, n_jets)
    # strong handle in the privileged features: class-dependent particle-type mix and displacement
    p = np.full(5, 0.1)
    p[class_idx % 5] += 0.5
    kind = rng.choice(5, size=total, p=p / p.sum())
    d0 = rng.normal(0, 0.02 * (1 + class_idx // 5), total)

    def jag(x):
        return ak.unflatten(x.astype(np.float32), nper)

    data = {
        'part_px': jag(px), 'part_py': jag(py), 'part_pz': jag(pz), 'part_energy': jag(energy),
        'part_deta': jag(deta), 'part_dphi': jag(dphi),
        'part_d0val': jag(d0), 'part_d0err': jag(np.abs(rng.normal(0, 0.01, total))),
        'part_dzval': jag(rng.normal(0, 0.02, total)), 'part_dzerr': jag(np.abs(rng.normal(0, 0.01, total))),
        'part_charge': jag(np.where(kind == 1, 0, rng.choice([-1, 1], total))),
        'part_isChargedHadron': jag(kind == 0), 'part_isNeutralHadron': jag(kind == 1), 'part_isPhoton': jag(kind == 2),
        'part_isElectron': jag(kind == 3), 'part_isMuon': jag(kind == 4),
        'jet_pt': jet_pt.astype(np.float32), 'jet_eta': jet_eta.astype(np.float32),
        'jet_phi': np.zeros(n_jets, np.float32), 'jet_energy': jet_energy.astype(np.float32),
        'jet_nparticles': nper.astype(np.float32), 'jet_sdmass': rng.exponential(50, n_jets).astype(np.float32),
    }
    for i in range(1, 5):
        data['jet_tau%d' % i] = rng.uniform(0, 1, n_jets).astype(np.float32)
    for i, c in enumerate(CLASSES):
        data['label_%s' % c] = np.full(n_jets, i == class_idx, dtype=bool)
    with uproot.recreate(path) as f:
        # mktree forces a TTree (what JetClass uses); plain assignment writes an RNTuple in recent uproot
        f.mktree('tree', {k: ak.type(v).content if isinstance(v, ak.Array) else v.dtype for k, v in data.items()})
        f['tree'].extend(data)


def make_dataset(outdir, jets_per_file=2000, files_per_class=2, seed=0, splits=('train_100M', 'val_5M', 'test_20M')):
    rng = np.random.default_rng(seed)
    for split in splits:
        os.makedirs(os.path.join(outdir, 'Pythia', split), exist_ok=True)
        n_files = files_per_class if split.startswith('train') else 1
        for i, c in enumerate(CLASSES):
            for j in range(n_files):
                make_file(os.path.join(outdir, 'Pythia', split, '%s_%03d.root' % (FILE_NAMES[c], j)), i, jets_per_file, rng)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('--jets-per-file', type=int, default=2000)
    ap.add_argument('--files-per-class', type=int, default=2)
    a = ap.parse_args()
    make_dataset(a.outdir, a.jets_per_file, a.files_per_class)
