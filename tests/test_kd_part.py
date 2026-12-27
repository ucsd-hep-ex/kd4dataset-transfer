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


def test_kin_teacher_reads_its_features_by_name_in_the_kin_config_order(kd, full, batch, tmp_path):
    """A checkpoint of the upstream network on JetClass_kin.yaml, loaded as teacher_features='kin' under the full
    data config, gives the logits the upstream network gives on the 7 features in the kin config's order."""
    kin_names = feature_names('JetClass_kin.yaml')
    assert kin_names == kd.KIN
    up = load_module('networks/example_ParticleTransformer.py', 'upstream_part_kin')
    torch.manual_seed(321)
    original, _ = up.get_model(data_config(kin_names))
    original.eval()
    path = str(tmp_path / 'kin.pt')
    torch.save(original.state_dict(), path)
    model, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, teacher_features='kin', **SMALL)
    # a 7-feature checkpoint is not a full-feature teacher: without the option the strict load fails
    with pytest.raises(RuntimeError):
        kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, **SMALL)
    teacher = model.__dict__['_teacher']
    (points, features, vectors, mask), _ = batch
    names = feature_names('JetClass_full.yaml')
    by_name = torch.stack([features[:, names.index(n)] for n in kin_names], dim=1)
    with torch.no_grad():
        want = original(points, by_name, vectors, mask)
        assert torch.equal(teacher(points, features, vectors, mask), want)
        # the 2025 failure: deta and dphi read from the wrong slots
        assert not torch.allclose(original(points, features[:, :7], vectors, mask), want)
        # in training the loss receives exactly these logits
        model.train()(points, features, vectors, mask)
        assert torch.equal(model.__dict__['_teacher_logits'], want.float())


def test_teacher_features_default_leaves_the_student_and_teacher_unchanged(kd, full, batch, teacher_ckpt):
    path, original = teacher_ckpt
    a, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, seed=3, **SMALL)
    after_a = torch.rand(4)
    b, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, seed=3, teacher_features='full', **SMALL)
    after_b = torch.rand(4)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    # the student's init and the RNG state after construction do not depend on the teacher at all:
    # same as the no-teacher arm, which this change does not touch
    c, _ = kd.get_model(full, distill_weight=0, seed=3, **SMALL)
    after_c = torch.rand(4)
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), c.state_dict().values()))
    assert torch.equal(after_a, after_b) and torch.equal(after_a, after_c)
    (inputs, _) = batch
    with torch.no_grad():
        assert torch.equal(b.__dict__['_teacher'](*inputs), original(*inputs))


def test_label_smoothing_changes_only_the_training_loss_of_the_no_teacher_arm(kd, full, batch):
    plain, _ = kd.get_model(full, distill_weight=0, seed=5, **SMALL)
    model, _ = kd.get_model(full, distill_weight=0, seed=5, label_smoothing=0.1, **SMALL)
    # same student, no teacher, and the option does not reach the architecture
    assert model.__dict__['_teacher'] is None
    assert all(torch.equal(x, y) for x, y in zip(plain.state_dict().values(), model.state_dict().values()))
    loss = kd.get_loss(full, distill_weight=0, label_smoothing=0.1)
    (inputs, label) = batch
    logits = model.train()(*inputs)
    logp = F.log_softmax(logits, 1)
    expected = (0.9 * F.nll_loss(logp, label) + 0.1 * (-logp.mean(1)).mean())
    assert torch.allclose(loss(logits, label), expected, atol=1e-6)
    assert not torch.allclose(loss(logits, label), F.cross_entropy(logits, label))
    # validation loss stays plain cross-entropy
    logits = model.eval()(*inputs)
    assert torch.equal(loss(logits, label), F.cross_entropy(logits, label))
    # label_smoothing = 0 is the old path
    zero = kd.get_loss(full, distill_weight=0, label_smoothing=0)
    logits = model.train()(*inputs)
    assert torch.equal(zero(logits, label), F.cross_entropy(logits, label))


def test_label_smoothing_with_a_teacher_is_an_error(kd, full, teacher_ckpt):
    path, _ = teacher_ckpt
    with pytest.raises(ValueError):
        kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, label_smoothing=0.1, **SMALL)
    with pytest.raises(ValueError):
        kd.get_loss(full, distill_weight=0.5, label_smoothing=0.1)


def test_kinpid_teacher_reads_its_features_by_name(kd, full, batch, tmp_path):
    """Upstream JetClass_kinpid.yaml is JetClass_full.yaml without the four track-displacement features, in the
    same order; a checkpoint of the upstream network on those 13 names is the teacher_features='kinpid' teacher."""
    names = feature_names('JetClass_full.yaml')
    kinpid = [n for n in names if n not in ('part_d0', 'part_d0err', 'part_dz', 'part_dzerr')]
    assert kd.FEATURE_SETS['kinpid'] == kinpid == feature_names('JetClass_kinpid.yaml')    # the upstream file
    assert kd.feature_index(names, 'kinpid') == [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16]
    up = load_module('networks/example_ParticleTransformer.py', 'upstream_part_kinpid')
    torch.manual_seed(77)
    original, _ = up.get_model(data_config(kinpid))
    original.eval()
    path = str(tmp_path / 'kinpid.pt')
    torch.save(original.state_dict(), path)
    model, _ = kd.get_model(full, distill_weight=0.5, teacher_ckpt=path, teacher_features='kinpid', **SMALL)
    (points, features, vectors, mask), _ = batch
    by_name = torch.stack([features[:, names.index(n)] for n in kinpid], dim=1)
    with torch.no_grad():
        want = original(points, by_name, vectors, mask)
        assert torch.equal(model.__dict__['_teacher'](points, features, vectors, mask), want)
        assert not torch.allclose(original(points, features[:, :13], vectors, mask), want)
