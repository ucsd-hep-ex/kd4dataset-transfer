import json
import os

import numpy as np
import pytest

from kd4dataset_transfer import metrics, registry, runs  # noqa: F401

SNAPSHOT = os.path.join(os.path.dirname(__file__), 'snapshots', 'commands.json')


def test_rejection_is_inverse_false_positive_rate():
    sig, bkg = np.linspace(0.5, 1.0, 1000), np.linspace(0.0, 1.0, 1000)
    # threshold at the signal median (0.75) keeps 25% of the background
    assert metrics.rejection(sig, bkg, 0.5) == pytest.approx(4.0, rel=0.02)
    assert metrics.rejection(sig, np.zeros(10), 0.5) == float('inf')


def test_compute_on_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(10), 200)
    perfect = np.eye(10)[labels] * 0.9 + 0.01
    res = metrics.compute(labels, perfect)
    assert res['accuracy'] == 1.0 and res['auc'] == pytest.approx(1.0)
    rand = metrics.compute(labels, rng.dirichlet(np.ones(10), size=len(labels)))
    assert 0.05 < rand['accuracy'] < 0.15 and 0.45 < rand['auc'] < 0.55
    assert 1.5 < rand['rej_Hbb_50'] < 2.6


def test_registry_is_consistent():
    assert runs.RUNS, 'registry is empty'
    for r in runs.RUNS.values():
        cmd = runs.weaver_command(r, runs.NRP)
        assert cmd[0] == 'weaver' and r.out_dir(runs.NRP).endswith('/' + r.id)
        assert ('teacher_ckpt' in cmd) == r.needs_teacher
        if r.needs_teacher:
            assert r.data_config == 'JetClass_full.yaml', 'the teacher needs all features'


def test_manifest_carries_the_code_and_follows_the_naming_rule():
    run = next(iter(runs.RUNS.values()))
    configmap, job = runs.manifest(run, gpu='a100')
    assert job['metadata']['name'].startswith('zz-kd4dt-')
    assert set(configmap['data']) == {os.path.basename(p) for p in runs.CODE_FILES}
    container = job['spec']['template']['spec']['containers'][0]
    assert container['resources']['limits']['nvidia.com/a100'] == 1
    assert run.out_dir(runs.NRP) in container['args'][0] and 'metrics.json' in container['args'][0]
    assert 'affinity' not in job['spec']['template']['spec']
    generic = runs.manifest(run, gpu='gpu')[1]['spec']['template']['spec']
    assert generic['containers'][0]['resources']['limits']['nvidia.com/gpu'] == 1
    terms = generic['affinity']['nodeAffinity']['requiredDuringSchedulingIgnoredDuringExecution']['nodeSelectorTerms']
    assert terms[0]['matchExpressions'][0]['values'] == runs.GENERIC_GPU_PRODUCTS


def test_commands_of_registered_runs_never_change():
    """A launched run must stay reproducible. New runs: add them, then `python tests/update_snapshot.py`."""
    current = {r.id: runs.weaver_command(r, runs.NRP) for r in runs.RUNS.values()}
    frozen = json.load(open(SNAPSHOT))
    changed = [k for k in frozen if k in current and frozen[k] != current[k]]
    removed = [k for k in frozen if k not in current]
    missing = [k for k in current if k not in frozen]
    assert not changed, 'command changed for %s' % changed
    assert not removed, 'runs removed from the registry: %s' % removed
    assert not missing, 'new runs not in the snapshot (run tests/update_snapshot.py): %s' % missing
