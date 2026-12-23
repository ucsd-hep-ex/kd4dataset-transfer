"""One-off diagnostic (2026-12-23): how does the strictly loaded teacher respond to the inputs the 2025 code fed it?

    python results/diagnostics/teacher_inputs.py 'VAL10K_DIR/*.root' TEACHER_CKPT

Three inputs for the same jets: (1) all 17 features; (2) the 2025 TeacherAdapter layout, the 7 kinematic
features copied into slots 0-6 and zeros elsewhere; (3) kinematic features in their correct slots, others zero.
"""
import glob
import importlib.util
import os
import sys

import torch
from torch.utils.data import DataLoader
from weaver.utils.dataset import SimpleIterDataset

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
spec = importlib.util.spec_from_file_location('kd_part', os.path.join(REPO, 'networks/kd_part.py'))
kd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(kd)

files, ckpt = sorted(glob.glob(sys.argv[1])), sys.argv[2]
data = SimpleIterDataset({'_': files}, os.path.join(REPO, 'configs/data/JetClass_full.yaml'), for_training=False,
                         load_range_and_fraction=((0, 0.2), 1, 1), fetch_by_files=True, fetch_step=1, name='diag')
cfg = data.config
names = list(cfg.input_dicts['pf_features'])
kin = kd.feature_index(names, 'kin')
teacher = kd.load_teacher('part', len(names), len(cfg.label_value), ckpt)
hits, n = {'all features': 0, '2025 adapter layout': 0, 'kinematics in place, rest zero': 0}, 0
with torch.no_grad():
    for X, y, _ in DataLoader(data, batch_size=500, num_workers=0):
        pts, feats, vec, mask = [X[k] for k in cfg.input_names]
        label = y[cfg.label_names[0]].long()
        adapter = torch.zeros_like(feats)
        adapter[:, :len(kin)] = feats[:, kin]
        aligned = torch.zeros_like(feats)
        aligned[:, kin] = feats[:, kin]
        for key, f in zip(hits, (feats, adapter, aligned)):
            hits[key] += (teacher(pts, f, vec, mask).argmax(1) == label).sum().item()
        n += len(label)
for key, h in hits.items():
    print('teacher accuracy, %-32s %.4f  (%d jets)' % (key + ':', h / n, n))
