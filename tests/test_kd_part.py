import importlib.util
import os
import re
import types

import pytest
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SMALL = dict(num_layers=1, num_cls_layers=1, embed_dims=[16, 16], pair_embed_dims=[8, 8], num_heads=2)


def load_module(rel, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(REPO, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def feature_names(yaml_name):
    txt = open(os.path.join(REPO, 'configs/data', yaml_name)).read()
    block = txt[txt.index('pf_features:'):txt.index('pf_vectors:')]
    return re.findall(r'^\s*-\s*\[(\w+),', block, flags=re.M)


def data_config(names):
    return types.SimpleNamespace(
        input_dicts={'pf_features': names}, label_value=list(range(10)),
        input_names=['pf_points', 'pf_features', 'pf_vectors', 'pf_mask'],
        input_shapes={'pf_points': (-1, 2, 128), 'pf_features': (-1, len(names), 128), 'pf_vectors': (-1, 4, 128),
                      'pf_mask': (-1, 1, 128)})


@pytest.fixture()
def kd():
    return load_module('networks/kd_part.py', 'kd_part_under_test')


@pytest.fixture()
def full():
    return data_config(feature_names('JetClass_full.yaml'))


@pytest.fixture()
def batch():
    torch.manual_seed(0)
    B, P = 6, 20
    return (torch.randn(B, 2, P), torch.randn(B, 17, P), torch.randn(B, 4, P).abs() + 0.1, torch.ones(B, 1, P)), \
        torch.randint(0, 10, (B,))


@pytest.fixture()
def teacher_ckpt(tmp_path, full):
    """A checkpoint written by the upstream full-feature ParT network, standing in for the trained teacher."""
    up = load_module('networks/example_ParticleTransformer.py', 'upstream_part')
    torch.manual_seed(123)
    model, _ = up.get_model(full)
    path = str(tmp_path / 'teacher.pt')
    torch.save(model.state_dict(), path)
    return path, model.eval()


def test_feature_index_matches_data_configs(kd):
    names = feature_names('JetClass_full.yaml')
    assert kd.feature_index(names, 'kin') == [0, 1, 2, 3, 4, 15, 16]
    assert [names[i] for i in kd.feature_index(names, 'kin')] == feature_names('JetClass_kin.yaml')
    assert kd.feature_index(names, 'full') is None
    with pytest.raises(ValueError):
        kd.feature_index(feature_names('JetClass_kin.yaml'), 'kinpid')


def test_student_is_standard_part_on_kin_features(kd, full, batch):
    up = load_module('networks/example_ParticleTransformer.py', 'upstream_part')
    kin_names = feature_names('JetClass_kin.yaml')
    ref, _ = up.get_model(data_config(kin_names))
    student, _ = kd.get_model(full)
    assert set(student.state_dict()) == set(ref.state_dict())
    student.load_state_dict(ref.state_dict(), strict=True)
    (pts, feats, vec, mask), _ = batch
    kin_input = torch.stack([feats[:, full.input_dicts['pf_features'].index(n)] for n in kin_names], 1)
    ref.eval(), student.eval()
    with torch.no_grad():
        assert torch.equal(student(pts, feats, vec, mask), ref(pts, kin_input, vec, mask))


def test_distill_weight_zero_is_plain_cross_entropy_without_teacher(kd, full, batch):
    model, _ = kd.get_model(full, distill_weight=0, **SMALL)
    assert model.__dict__['_teacher'] is None
    loss = kd.get_loss(full, distill_weight=0)
    (inputs, label) = batch
    logits = model.train()(*inputs)
    assert torch.equal(loss(logits, label), F.cross_entropy(logits, label))


def test_teacher_loads_strictly_and_reproduces_the_original(kd, full, batch, teacher_ckpt):
    path, original = teacher_ckpt
    model, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, **SMALL)
    teacher = model.__dict__['_teacher']
    (inputs, _) = batch
    with torch.no_grad():
        assert torch.equal(teacher(*inputs), original(*inputs))
    assert not teacher.training and not any(p.requires_grad for p in teacher.parameters())


def test_wrong_teacher_checkpoint_is_an_error(kd, full, teacher_ckpt, tmp_path):
    path, original = teacher_ckpt
    # the two silent failures found in the 2025 runs: an extra key prefix, and a fine-tune style head
    prefixed = {'teacher_model.' + k: v for k, v in original.state_dict().items()}
    renamed = {k.replace('mod.fc.', 'fc.'): v for k, v in original.state_dict().items()}
    for i, state in enumerate((prefixed, renamed)):
        bad = str(tmp_path / ('bad%d.pt' % i))
        torch.save(state, bad)
        with pytest.raises(RuntimeError):
            kd.get_model(full, distill_weight=0.5, teacher_ckpt=bad, **SMALL)
    with pytest.raises(ValueError):
        kd.get_model(full, distill_weight=0.5, **SMALL)


def test_kd_loss_value_and_gradient(kd, full, batch, teacher_ckpt):
    path, original = teacher_ckpt
    dw, temp = 0.7, 3.0
    model, _ = kd.get_model(full, distill_weight=dw, temp=temp, teacher_ckpt=path, **SMALL)
    loss = kd.get_loss(full, distill_weight=dw, temp=temp)
    (inputs, label) = batch
    logits = model.train()(*inputs)
    with torch.no_grad():
        t = original(*inputs)
    expected_kd = (F.softmax(t / temp, 1) * (F.log_softmax(t / temp, 1) - F.log_softmax(logits / temp, 1))).sum(1).mean()
    expected = (1 - dw) * F.cross_entropy(logits, label) + dw * temp * temp * expected_kd
    value = loss(logits, label)
    assert torch.allclose(value, expected, atol=1e-5)
    assert value.item() >= 0
    value.backward()
    assert all(p.grad is None for p in model.__dict__['_teacher'].parameters())
    # teacher logits are consumed once: a second call without a forward must fail loudly
    with pytest.raises(RuntimeError):
        loss(logits.detach(), label)


def test_kd_term_is_zero_when_student_equals_teacher(kd, full, batch, teacher_ckpt):
    path, original = teacher_ckpt
    model, _ = kd.get_model(full, distill_weight=1.0, teacher_ckpt=path, student_features='full')
    model.load_state_dict(original.state_dict(), strict=True)
    loss = kd.get_loss(full, distill_weight=1.0)
    (inputs, label) = batch
    model.train()     # the wrapper is in training mode, so the teacher runs ...
    model.mod.eval()  # ... while dropout, trimming and batch-norm updates are off, so both forwards agree
    assert abs(loss(model(*inputs), label).item()) < 1e-5


def test_teacher_is_frozen_unsaved_and_stays_in_eval(kd, full, batch, teacher_ckpt):
    path, original = teacher_ckpt
    model, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, **SMALL)
    teacher = model.__dict__['_teacher']
    assert not any('teacher' in k for k in model.state_dict())
    assert all(p is not q for p in model.parameters() for q in teacher.parameters())
    before = [p.clone() for p in teacher.parameters()]
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss = kd.get_loss(full, distill_weight=0.5)
    (inputs, label) = batch
    model.train()
    loss(model(*inputs), label).backward()
    opt.step()
    assert not teacher.training
    assert all(torch.equal(a, b) for a, b in zip(before, teacher.parameters()))


def test_eval_mode_runs_no_teacher_and_uses_cross_entropy(kd, full, batch, teacher_ckpt):
    path, _ = teacher_ckpt
    model, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, **SMALL)
    loss = kd.get_loss(full, distill_weight=0.5)
    (inputs, label) = batch
    with torch.no_grad():
        logits = model.eval()(*inputs)
    assert model.__dict__['_teacher_logits'] is None
    assert torch.equal(loss(logits, label), F.cross_entropy(logits, label))


def test_same_seed_pairs_the_arms(kd, full, teacher_ckpt):
    path, _ = teacher_ckpt
    base, _ = kd.get_model(full, distill_weight=0, seed=7, **SMALL)
    state_after_base = torch.get_rng_state()
    arm, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, seed=7, **SMALL)
    assert torch.equal(torch.get_rng_state(), state_after_base)
    assert all(torch.equal(a, b) for a, b in zip(base.state_dict().values(), arm.state_dict().values()))
    other, _ = kd.get_model(full, distill_weight=0, seed=8, **SMALL)
    assert not all(torch.equal(a, b) for a, b in zip(base.state_dict().values(), other.state_dict().values()))


def test_unloaded_teacher_aborts_the_run(kd, full, batch, teacher_ckpt):
    path, _ = teacher_ckpt  # random weights: accuracy near chance, as with the 2025 teacher that never loaded
    model, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, **SMALL)
    loss = kd.get_loss(full, distill_weight=0.5, teacher_check_steps=3, teacher_min_acc=0.5)
    (inputs, _) = batch
    model.train()
    with pytest.raises(RuntimeError, match='teacher accuracy'):
        for _ in range(3):
            with torch.no_grad():
                wrong = model.__dict__['_teacher'](*inputs).argmin(1)
            loss(model(*inputs), wrong)


def test_pfn_student_and_teacher(kd, full, batch, tmp_path):
    torch.manual_seed(0)
    teacher, _ = kd.get_model(full, student_arch='pfn', student_features='full')
    path = str(tmp_path / 'pfn_teacher.pt')
    torch.save(teacher.state_dict(), path)
    assert all(k.startswith(('phi.', 'fc.')) for k in teacher.state_dict())
    student, _ = kd.get_model(full, student_arch='pfn', teacher_arch='pfn', distill_weight=0.5, teacher_ckpt=path)
    assert student.phi[0][0].in_channels == 7
    loss = kd.get_loss(full, distill_weight=0.5)
    (inputs, label) = batch
    assert loss(student.train()(*inputs), label).item() > 0
