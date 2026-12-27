"""networks/finetune_part.py, the TopLandscape command and the TopLandscape metrics."""
import os
import types

import numpy as np
import pytest
import torch

from kd4dataset_transfer import metrics, registry, runs  # noqa: F401
from test_kd_part import SMALL, feature_names, load_module


def config(names, n_labels):
    return types.SimpleNamespace(
        input_dicts={'pf_features': names}, label_value=list(range(n_labels)),
        input_names=['pf_points', 'pf_features', 'pf_vectors', 'pf_mask'],
        input_shapes={'pf_points': (-1, 2, 128), 'pf_features': (-1, len(names), 128), 'pf_vectors': (-1, 4, 128),
                      'pf_mask': (-1, 1, 128)})


@pytest.fixture()
def ft():
    return load_module('networks/finetune_part.py', 'finetune_part_under_test')


@pytest.fixture()
def kin_ckpt(tmp_path):
    """A JetClass kinematics-only student as kd_part.py saves it (same layout as ParT_kin.pt)."""
    kd = load_module('networks/kd_part.py', 'kd_part_for_finetune')
    torch.manual_seed(11)
    model, _ = kd.get_model(config(feature_names('JetClass_full.yaml'), 10), distill_weight=0, **SMALL)
    path = str(tmp_path / 'student.pt')
    torch.save(model.state_dict(), path)
    return path, model


def test_top_and_jetclass_kin_configs_feed_the_same_features():
    assert feature_names('top_kin.yaml') == feature_names('JetClass_kin.yaml')
    read = lambda n: open(os.path.join(os.path.dirname(__file__), '..', 'configs/data', n)).read()  # noqa: E731
    block = lambda t: [l.strip() for l in t[t.index('pf_features:'):t.index('pf_vectors:')].splitlines()  # noqa: E731
                       if l.strip().startswith('- [')]
    # same standardisation of each feature, so a JetClass backbone sees inputs on the scale it was trained on
    assert block(read('top_kin.yaml')) == block(read('JetClass_kin.yaml'))


def test_backbone_is_loaded_strictly_and_the_head_is_new(ft, kin_ckpt):
    path, student = kin_ckpt
    top = config(feature_names('top_kin.yaml'), 2)
    model, _ = ft.get_model(top, pretrained=path, seed=1, **SMALL)
    own, src = model.state_dict(), student.state_dict()
    body = [k for k in src if not k.startswith('mod.fc.')]
    assert len(body) == len(src) - 2 and all(torch.equal(own[k], src[k]) for k in body)
    assert own['fc.0.weight'].shape == (2, SMALL['embed_dims'][-1]) and set(own) == set(body) | {'fc.0.weight', 'fc.0.bias'}
    # the same model and weights as the upstream network with weaver's --load-model-weights
    up = load_module('networks/example_ParticleTransformer_finetune.py', 'upstream_ft')
    ref, _ = up.get_model(top, **SMALL)
    ref.load_state_dict(torch.load(path), strict=False)
    ref.fc.load_state_dict(model.fc.state_dict())
    x = (torch.randn(4, 2, 12), torch.randn(4, 7, 12), torch.randn(4, 4, 12).abs() + 0.1, torch.ones(4, 1, 12))
    with torch.no_grad():
        assert torch.equal(model.eval()(*x), ref.eval()(*x))
    # a checkpoint with the attention key names of older torch versions (as the public ParT_kin.pt has) is
    # accepted, and its backbone comes out as kd_part.load_teacher's strict load of the same file gives it (the
    # path whose result is checked on real jets by teacher_acc). torch converts such checkpoints while loading,
    # so the tensors are compared with that load, not with the renamed file.
    src_state = torch.load(path)
    native = [k for k in src_state if 'attn.in_proj' in k]
    swap = (lambda k: k.replace('in_proj.', 'in_proj_')) if any('in_proj.' in k for k in native) else \
        (lambda k: k.replace('in_proj_', 'in_proj.'))
    other = str(path) + '.other'
    torch.save({swap(k): v for k, v in src_state.items()}, other)
    assert native and set(torch.load(other)) != set(src_state)
    old, _ = ft.get_model(top, pretrained=other, seed=1, **SMALL)
    kd = load_module('networks/kd_part.py', 'kd_part_teacher_for_finetune')
    strict = kd.load_teacher('part', 7, 10, other, **SMALL).state_dict()
    assert all(torch.equal(old.state_dict()[k], strict[k]) for k in body)
    assert torch.equal(old.state_dict()['fc.0.weight'], own['fc.0.weight'])
    # same seed, same new head; without `pretrained` the backbone is not the student's
    again, _ = ft.get_model(top, pretrained=path, seed=1, **SMALL)
    assert torch.equal(again.state_dict()['fc.0.weight'], own['fc.0.weight'])
    scratch, _ = ft.get_model(top, seed=1, **SMALL)
    assert not all(torch.equal(scratch.state_dict()[k], src[k]) for k in body)


def test_wrong_pretrained_checkpoints_are_errors(ft, kin_ckpt, tmp_path):
    path, student = kin_ckpt
    top = config(feature_names('top_kin.yaml'), 2)
    state = student.state_dict()
    bad = {
        'prefixed': {'teacher_model.' + k: v for k, v in state.items()},              # the 2025 silent failure
        'partial': {k: v for k, v in state.items() if 'cls_blocks' not in k},
        'no_head': {k: v for k, v in state.items() if not k.startswith('mod.fc.')},   # not a JetClass classifier
        'extra': {**state, 'mod.extra.weight': torch.zeros(1)},
        'no_counters': {k: v for k, v in state.items() if not k.endswith('num_batches_tracked')},
    }
    attn = next(k for k in state if '.attn.in_proj' in k)
    alias = attn.replace('.in_proj.', '.in_proj_') if '.in_proj.' in attn else attn.replace('.in_proj_', '.in_proj.')
    bad['both_names'] = {**state, alias: torch.zeros_like(state[attn])}
    assert len(bad['no_counters']) < len(state) and alias not in state
    for name, s in bad.items():
        p = str(tmp_path / (name + '.pt'))
        torch.save(s, p)
        with pytest.raises(RuntimeError):
            ft.get_model(top, pretrained=p, **SMALL)
    # a 17-feature backbone has the same keys but another input shape
    kd = load_module('networks/kd_part.py', 'kd_part_full_for_finetune')
    full, _ = kd.get_model(config(feature_names('JetClass_full.yaml'), 10), distill_weight=0, student_features='full', **SMALL)
    p = str(tmp_path / 'full.pt')
    torch.save(full.state_dict(), p)
    with pytest.raises(RuntimeError):
        ft.get_model(top, pretrained=p, **SMALL)


def test_top_command_is_the_upstream_finetune_recipe():
    cmd = runs.weaver_command(runs.RUNS['smoke-top-ft-kin-s1'], runs.NRP)
    s = ' '.join(cmd)
    d = runs.NRP.top_dir
    assert '--data-train %s/train_file.parquet --data-val %s/val_file.parquet --data-test %s/test_file.parquet' % (d, d, d) in s
    assert '--data-config /code/top_kin.yaml --network-config /code/finetune_part.py' in s
    assert '--num-workers 1 --fetch-step 1 --in-memory --batch-size 512 --start-lr 0.0001 --optimizer ranger' in s
    assert s.endswith('--use-amp --optimizer-option weight_decay 0.01 --optimizer-option lr_mult ("fc.*",50) --lr-scheduler none')
    assert cmd[cmd.index('pretrained') + 1] == "'%s'" % registry.KIN_CKPT and '--load-model-weights' not in cmd
    full = registry.TOP_FINETUNE
    assert (full['num_epochs'], full['samples_per_epoch'], full['samples_per_epoch_val']) == (20, 2400 * 512, 800 * 512)
    script = runs.job_script(runs.RUNS['smoke-top-ft-kin-s1'])
    assert 'pred*.root --task top --json' in script
    assert 'pred*.root --json' in runs.job_script(runs.RUNS['kd1m-dw0-t1-s3'])     # JetClass runs are unchanged
    files, _ = runs.code_bundle()
    assert {'finetune_part.py', 'example_ParticleTransformer_finetune.py', 'top_kin.yaml'} <= set(files)


def test_top_metrics():
    rng = np.random.default_rng(0)
    labels = np.repeat([0, 1], 5000)
    p_top = np.clip(0.5 + 0.3 * (labels - 0.5) + rng.normal(0, 0.15, labels.size), 1e-6, 1 - 1e-6)
    out = metrics.compute_top(labels, np.stack([1 - p_top, p_top], 1))
    assert out['n'] == 10000 and out['accuracy'] == pytest.approx(np.mean((p_top > 0.5) == labels))
    assert 0.8 < out['auc'] < 1 and out['rej_30'] > out['rej_50'] > 1
    perfect = metrics.compute_top(labels, np.stack([1 - labels, labels], 1).astype(float))
    assert perfect['accuracy'] == 1 and perfect['auc'] == 1 and perfect['rej_50'] == float('inf')
    tie = metrics.compute_top(np.array([1, 1, 0]), np.array([[0.5, 0.5]] * 3))
    assert tie['accuracy'] == pytest.approx(2 / 3)      # a tie is called top
    # columns are (QCD, top): swapping them inverts the classifier
    assert metrics.compute_top(labels, np.stack([p_top, 1 - p_top], 1))['auc'] == pytest.approx(1 - out['auc'])
