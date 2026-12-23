"""Five-minute check: the real weaver command line on synthetic data, on CPU.
teacher (PFN, all features) -> paired students (PFN, kinematics only) with distill_weight 0 and 0.5."""
import dataclasses
import json
import os
import re
import shutil
import subprocess
import sys

import pytest
import torch

from kd4dataset_transfer import runs, synth

pytestmark = pytest.mark.e2e
REPO = runs.REPO
TINY = dict(batch_size=256, start_lr=5e-3, num_epochs=2, samples_per_epoch=8192, samples_per_epoch_val=2048, use_amp=False)


def launch(run, site):
    os.makedirs(run.out_dir(site), exist_ok=True)
    cmd = runs.weaver_command(run, site)
    cmd[0] = os.path.join(os.path.dirname(sys.executable), 'weaver')
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=run.out_dir(site))
    log = proc.stdout + proc.stderr
    assert proc.returncode == 0, log[-3000:]
    return log


def train_losses(log):
    return re.findall(r'Train AvgLoss: ([\d.]+)', log)


@pytest.fixture(scope='module')
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp('kd4dt')
    synth.make_dataset(str(root / 'data'), jets_per_file=1500, files_per_class=2)
    code = root / 'code'
    code.mkdir()
    for p in runs.CODE_FILES:
        shutil.copy(os.path.join(REPO, p), code)
    return runs.Site(data_dir=str(root / 'data' / 'Pythia'), out_root=str(root / 'runs'), code_dir=str(code), gpus='',
                     num_workers=1)


def test_teacher_then_paired_students(site):
    pfn = (('student_arch', 'pfn'), ('teacher_arch', 'pfn'))
    teacher = runs.Run('teacher', 'e2e', options=pfn[:1] + (('student_features', 'full'), ('seed', 1)), **TINY)
    launch(teacher, site)
    ckpt = teacher.out_dir(site) + '/net_best_epoch_state.pt'
    assert os.path.exists(ckpt)
    site = dataclasses.replace(site, teacher_ckpt=ckpt)

    def student(name, dw, seed=3):
        opts = pfn + (('distill_weight', dw), ('temp', 2), ('seed', seed), ('kd_log_every', 10), ('teacher_min_acc', 0.0))
        return runs.Run(name, 'e2e', options=opts, needs_teacher=dw > 0, **TINY)

    base, again, kd = student('dw0', 0), student('dw0-again', 0), student('kd', 0.5)
    log_base, log_again, log_kd = launch(base, site), launch(again, site), launch(kd, site)

    # same seed -> same initialisation and data order: the baseline is reproducible on CPU
    assert train_losses(log_base) and train_losses(log_base) == train_losses(log_again)
    # the KD arm ran a loaded teacher and logged the separate loss terms
    assert 'tensors loaded strictly from' in log_kd
    kd_lines = re.findall(r'KD step \d+: CE=([\d.]+) KD=([\d.]+) teacher_acc=([\d.]+)', log_kd)
    assert kd_lines and all(float(k) >= 0 for _, k, _ in kd_lines)
    assert 'teacher' not in ''.join(torch.load(kd.out_dir(site) + '/net_best_epoch_state.pt', map_location='cpu'))
    # the student checkpoint is a plain kinematics-only PFN
    state = torch.load(kd.out_dir(site) + '/net_best_epoch_state.pt', map_location='cpu')
    assert state['phi.0.0.weight'].shape[1] == 7

    # rescoring from the prediction file gives the accuracy weaver reported for the test set
    from kd4dataset_transfer import metrics
    pred = [os.path.join(kd.out_dir(site), f) for f in os.listdir(kd.out_dir(site)) if f.startswith('pred') and f.endswith('.root')]
    assert pred, os.listdir(kd.out_dir(site))
    res = metrics.compute(*metrics.load_predictions(pred))
    reported = re.findall(r'Test metric ([\d.]+)', log_kd)
    assert res['n'] == 15000 and reported and abs(float(reported[-1]) - res['accuracy']) < 1e-4
    json.dumps(res)


def test_job_script(site):
    """The script a Kubernetes job runs, executed here with bash on the synthetic data."""
    run = runs.Run('jobscript', 'e2e', options=(('student_arch', 'pfn'), ('seed', 1)), **TINY)
    script = runs.job_script(run, site, code_src=site.code_dir, setup='true')
    env = dict(os.environ, PATH=os.path.dirname(sys.executable) + os.pathsep + os.environ['PATH'])
    out = run.out_dir(site)

    first = subprocess.run(['bash', '-c', script], capture_output=True, text=True, env=env)
    assert first.returncode == 0, (first.stdout + first.stderr)[-3000:]
    meta = json.load(open(out + '/run_meta.json'))
    assert meta['id'] == 'jobscript' and meta['command'][0] == 'weaver'
    result = json.load(open(out + '/metrics.json'))
    assert result['n'] == 15000 and 0 <= result['accuracy'] <= 1
    assert 'Test metric' in open(out + '/train.log').read()
    assert set(os.listdir(out + '/code')) - {'__pycache__'} == {os.path.basename(p) for p in runs.CODE_FILES}

    again = subprocess.run(['bash', '-c', script], capture_output=True, text=True, env=env)
    assert again.returncode == 0 and 'already finished' in again.stdout

    os.remove(out + '/metrics.json')  # looks like an interrupted run: it is set aside and started from scratch
    failing = script.replace('weaver --data-train', 'false --data-train')
    third = subprocess.run(['bash', '-c', failing], capture_output=True, text=True, env=env)
    assert third.returncode != 0 and not os.path.exists(out + '/metrics.json')
    assert [d for d in os.listdir(site.out_root) if d.startswith('jobscript.interrupted-')]
