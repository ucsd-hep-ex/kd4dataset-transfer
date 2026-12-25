"""networks/kd_part.py against independent references: a float64 numpy loss written from the definition,
the upstream ParT network file, and a hand-written distillation step."""
import types

import numpy as np
import pytest
import torch

from test_kd_part import SMALL, data_config, feature_names, load_module
from test_kd_part import full, kd, teacher_ckpt  # noqa: F401  (fixtures)

TEMPS = (0.5, 1.0, 2.0, 4.0, 10.0)
WEIGHTS = (0.1, 0.5, 0.9, 1.0)


def np_log_softmax(z):
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def np_terms(s, t, y, temp):
    """CE and T^2 * KL(teacher || student) as batch means, in float64."""
    s, t = s.double().numpy(), t.double().numpy()
    ce = -np_log_softmax(s)[np.arange(len(y)), y.numpy()].mean()
    log_p, log_q = np_log_softmax(t / temp), np_log_softmax(s / temp)
    kd = temp * temp * (np.exp(log_p) * (log_p - log_q)).sum(1).mean()
    return ce, kd


def np_grad(s, t, y, temp, dw):
    """d[(1-dw)*CE + dw*T^2*KL]/d(student logits)."""
    s, t = s.double().numpy(), t.double().numpy()
    onehot = np.eye(s.shape[1])[y.numpy()]
    n = len(s)
    return (dw * temp * (np.exp(np_log_softmax(s / temp)) - np.exp(np_log_softmax(t / temp))) / n
            + (1 - dw) * (np.exp(np_log_softmax(s)) - onehot) / n)


def random_logits(seed, n, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    return scale * torch.randn(n, 10, generator=g), scale * torch.randn(n, 10, generator=g), \
        torch.randint(0, 10, (n,), generator=g)


def padded_batch(names, n=6, p=20):
    """Jets with 8 to 20 particles, padding at the end, so that train-mode trimming has something to trim."""
    torch.manual_seed(0)
    mask = (torch.arange(p)[None, None, :] < torch.randint(8, p + 1, (n, 1, 1))).float()
    return (torch.randn(n, 2, p), torch.randn(n, len(names), p) * mask, (torch.randn(n, 4, p).abs() + 0.1) * mask, mask), \
        torch.randint(0, 10, (n,))


def kin_input(feats, names):
    return torch.stack([feats[:, names.index(f)] for f in feature_names('JetClass_kin.yaml')], 1)


# Tolerances. kd_terms works in float32 (relative rounding ~1e-7 per operation). The KL sum cancels terms of order
# one and is then multiplied by T^2, so its absolute error grows like 1e-7 * T^2: atol = 1e-6 * (1 + T^2), which is
# 1e-4 at T=10 on values of order 1 to 10. Gradients carry a factor T instead of T^2: atol = 1e-6 * max(1, T).
@pytest.mark.parametrize('temp', TEMPS)
def test_loss_terms_and_full_loss_match_float64_reference(kd, full, temp):
    atol = 1e-6 * (1 + temp * temp)
    for dw in WEIGHTS:
        loss = kd.get_loss(full, distill_weight=dw, temp=temp, teacher_min_acc=0)  # one loss per cell: it keeps stats
        stub = types.SimpleNamespace(training=True, _teacher_logits=None)  # what the loss reads from the model
        kd._STATE['model'] = stub
        for seed in range(3):
            for n in (1, 2, 7, 64):
                s, t, y = random_logits(1000 * seed + n, n)
                ref_ce, ref_kd = np_terms(s, t, y, temp)
                ce, kl = kd.kd_terms(s, t, y, temp)
                assert ce.item() == pytest.approx(ref_ce, rel=1e-5, abs=1e-6)
                assert kl.item() == pytest.approx(ref_kd, rel=1e-5, abs=atol)
                stub._teacher_logits = t
                value = loss(s, y)
                assert value.item() == pytest.approx((1 - dw) * ref_ce + dw * ref_kd, rel=1e-5, abs=atol)


@pytest.mark.parametrize('temp', TEMPS)
def test_gradient_wrt_student_logits_matches_analytic_formula(kd, full, temp):
    for dw in WEIGHTS:
        loss = kd.get_loss(full, distill_weight=dw, temp=temp, teacher_min_acc=0)
        stub = types.SimpleNamespace(training=True, _teacher_logits=None)
        kd._STATE['model'] = stub
        for seed in range(3):
            for n in (1, 2, 7, 64):
                s, t, y = random_logits(1000 * seed + n, n)
                s.requires_grad_(True)
                stub._teacher_logits = t
                loss(s, y).backward()
                ref = np_grad(s.detach(), t, y, temp, dw)
                assert np.abs(ref).max() > 1e-3
                np.testing.assert_allclose(s.grad.double().numpy(), ref, rtol=1e-4, atol=1e-6 * max(1.0, temp))


def test_student_matches_upstream_part_in_train_mode_logits_and_gradients(kd, full):
    """Same weights, same jets, same torch seed: dropout and trimming draw the same numbers, so logits and
    parameter gradients agree with networks/example_ParticleTransformer.py on the kin data config."""
    up = load_module('networks/example_ParticleTransformer.py', 'upstream_part')
    names = full.input_dicts['pf_features']
    ref, _ = up.get_model(data_config(feature_names('JetClass_kin.yaml')), **SMALL)
    student, _ = kd.get_model(full, student_features='kin', **SMALL)
    student.load_state_dict(ref.state_dict(), strict=True)
    (pts, feats, vec, mask), label = padded_batch(names)
    kin = kin_input(feats, names)
    with torch.no_grad():  # on both models: the trimmer counts every forward, and the counts must stay equal
        eval_logits = ref.eval()(pts, kin, vec, mask)
        student.eval()(pts, feats, vec, mask)
    ref.train(), student.train()
    for step in range(7):  # the trimmer warms up for 5 forwards; the last three trim and permute at random
        torch.manual_seed(step)
        a = student(pts, feats, vec, mask)
        torch.manual_seed(step)
        b = ref(pts, kin, vec, mask)
        assert torch.allclose(a, b, rtol=1e-5, atol=1e-6), step
        assert not torch.allclose(b, eval_logits, atol=1e-3)  # the train-mode randomness is really on
    ce = torch.nn.CrossEntropyLoss()
    ce(a, label).backward()
    ce(b, label).backward()
    grads = dict(ref.named_parameters())
    assert max(p.grad.abs().max().item() for p in grads.values()) > 1e-3
    for name, p in student.named_parameters():
        assert torch.allclose(p.grad, grads[name].grad, rtol=1e-4, atol=1e-7), name


def test_one_sgd_step_matches_hand_written_distillation_step(kd, full, teacher_ckpt):
    path, original = teacher_ckpt
    dw, temp, lr = 0.9, 2.0, 0.1
    up = load_module('networks/example_ParticleTransformer.py', 'upstream_part')
    names = full.input_dicts['pf_features']
    (pts, feats, vec, mask), label = padded_batch(names)

    model, _ = kd.get_model(full, distill_weight=dw, temp=temp, teacher_ckpt=path, seed=3, **SMALL)
    loss = kd.get_loss(full, distill_weight=dw, temp=temp)
    ref, _ = up.get_model(data_config(feature_names('JetClass_kin.yaml')), **SMALL)
    ref.load_state_dict(model.state_dict(), strict=True)
    before = {k: v.clone() for k, v in model.named_parameters()}

    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    torch.manual_seed(11)
    loss(model(pts, feats, vec, mask), label).backward()
    opt.step()

    ref.train()
    ref_opt = torch.optim.SGD(ref.parameters(), lr=lr)
    torch.manual_seed(11)
    with torch.no_grad():
        t = original(pts, feats, vec, mask)  # frozen full-feature teacher, in eval mode
    s = ref(pts, kin_input(feats, names), vec, mask)
    log_q = s / temp - torch.logsumexp(s / temp, 1, keepdim=True)
    log_p = t / temp - torch.logsumexp(t / temp, 1, keepdim=True)
    kl = (log_p.exp() * (log_p - log_q)).sum(1).mean()
    ce = (torch.logsumexp(s, 1) - s[torch.arange(len(label)), label]).mean()
    ((1 - dw) * ce + dw * temp * temp * kl).backward()
    ref_opt.step()

    after, ref_after = dict(model.named_parameters()), dict(ref.named_parameters())
    assert max((after[k] - before[k]).abs().max().item() for k in before) > 1e-4
    for k in before:
        assert torch.allclose(after[k] - before[k], ref_after[k] - before[k], rtol=1e-3, atol=1e-7), k


@pytest.mark.parametrize('temp', TEMPS)
def test_kd_term_properties(kd, temp):
    zero = 1e-6 * (1 + temp * temp)  # float32 rounding of a KL that is exactly 0
    for seed in range(5):
        s, t, y = random_logits(seed, 16)
        g = torch.Generator().manual_seed(100 + seed)
        shift, other = 5 * torch.randn(16, 1, generator=g), 5 * torch.randn(16, 1, generator=g)
        base = kd.kd_terms(s, t, y, temp)[1].item()
        assert base > 0.01  # non-negative, and far from 0 for unrelated logits

        # zero when the student equals the teacher up to a per-row constant ...
        assert abs(kd.kd_terms(t.clone(), t, y, temp)[1].item()) <= zero
        assert abs(kd.kd_terms(t + shift, t, y, temp)[1].item()) <= zero
        # ... and only then: a difference that is not constant within a row costs something
        bump = 0.5 * temp * torch.randn(16, 10, generator=g)  # half a unit per logit after the temperature
        tilted = kd.kd_terms(t + shift + bump, t, y, temp)[1].item()
        assert tilted > 100 * zero
        assert tilted == pytest.approx(np_terms(t + shift + bump, t, y, temp)[1], rel=1e-4, abs=zero)

        # invariant to a per-row constant added to either side (logits near 20 round at ~2e-6, times a slope <= T)
        for a, b in ((s + shift, t), (s, t + other), (s + shift, t + other)):
            assert kd.kd_terms(a, b, y, temp)[1].item() == pytest.approx(base, rel=1e-5, abs=1e-5 * max(1.0, temp))
