"""scripts/alignment.py: each metric on cases with a known answer, and the feature extraction against forward()."""
import importlib.util
import os

import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location('alignment', os.path.join(REPO, 'scripts', 'alignment.py'))
al = importlib.util.module_from_spec(spec)
spec.loader.exec_module(al)


def data(n=2000, d=16, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=g) * torch.linspace(0.5, 3, d)
    rot = torch.linalg.qr(torch.randn(d, d, generator=g)).Q
    return x, rot, torch.randn(n, d, generator=g)


def test_cka_and_procrustes_ignore_rotation_and_scale_and_tell_unrelated_apart():
    x, rot, other = data()
    assert al.cka(x, 3.0 * x @ rot + 5.0) == pytest.approx(1, abs=1e-9)
    assert al.procrustes(x, 3.0 * x @ rot + 5.0) == pytest.approx(0, abs=1e-6)
    assert al.cka(x, other) < 0.05 and al.procrustes(x, other) > 1.0
    squeeze = x * torch.linspace(1, 0.01, x.shape[1])              # not a rotation: both measures notice
    assert al.cka(x, squeeze) < 0.99 and al.procrustes(x, squeeze) > 0.01


def test_class_residual_removes_what_only_the_class_explains():
    g = torch.Generator().manual_seed(1)
    labels = torch.arange(3000) % 3
    means_a, means_b = torch.randn(3, 8, generator=g) * 10, torch.randn(3, 8, generator=g) * 10
    a = means_a[labels] + torch.randn(3000, 8, generator=g)
    b = means_b[labels] + torch.randn(3000, 8, generator=g)
    assert al.cka(a, b) > 0.5                                      # alike only through the class
    assert al.cka(al.centre(a, labels), al.centre(b, labels)) < 0.05
    assert al.centre(a, labels)[labels == 1].mean(0).abs().max() < 1e-9


def test_mutual_knn():
    x, rot, other = data(n=600)
    assert al.mutual_knn(x, 2.0 * x @ rot) == pytest.approx(1, abs=1e-6)
    assert al.mutual_knn(x, other) < 0.1                           # chance is k / n = 0.017
    groups = torch.arange(600) % 2
    assert al.mutual_knn(x, 2.0 * x @ rot, groups=groups) == pytest.approx(1, abs=1e-6)


def test_ridge_r2_is_directional():
    x, rot, other = data()
    y = x[:, :4] @ torch.randn(4, 4, generator=torch.Generator().manual_seed(2))   # y is a part of x
    assert al.ridge_r2(x, y, 1000)[0] > 0.99                      # x explains y
    assert al.ridge_r2(y, x, 1000)[0] < 0.9                       # y does not explain all of x
    assert abs(al.ridge_r2(x, other, 1000)[0]) < 0.05


def test_compare_separates_the_part_of_the_teacher_the_kin_teacher_cannot_explain():
    g = torch.Generator().manual_seed(3)
    shared, private = torch.randn(4000, 6, generator=g), torch.randn(4000, 6, generator=g)
    labels, sub = torch.arange(4000) % 4, torch.arange(500)
    teacher = torch.cat([shared, private], 1)                      # half of the teacher needs private inputs
    blind = compare = al.compare(shared @ torch.randn(6, 6, generator=g), teacher, labels, sub, 2000, kin_t=shared)
    assert blind['kin_unexp_share'] == pytest.approx(0.5, abs=0.05) and blind['r2_s2t'] == pytest.approx(0.5, abs=0.05)
    assert abs(blind['r2_s2t_unexp']) < 0.02                        # a student of the shared part reaches none of it
    seer = al.compare(torch.cat([shared, private[:, :3]], 1), teacher, labels, sub, 2000, kin_t=shared)
    assert seer['r2_s2t_unexp'] == pytest.approx(0.5, abs=0.05)     # half of the private part
    assert set(compare) >= {'cka', 'cka_res', 'proc', 'proc_res', 'knn', 'knn_class', 'r2_s2t', 'r2_t2s'}


def test_output_fidelity():
    logits = torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 1.0]])
    same = al.output_fidelity(logits, logits, torch.tensor([0, 1, 1]))
    assert same['agree'] == 1 and same['kl'] == pytest.approx(0, abs=1e-12) and same['acc'] == pytest.approx(2 / 3)
    other = al.output_fidelity(logits.roll(1, 1), logits, torch.tensor([0, 1, 1]))
    assert other['agree'] == 0 and other['kl'] > 0.5


def test_unexplained_part_is_out_of_sample_for_every_jet():
    g = torch.Generator().manual_seed(4)
    x, y = torch.randn(2000, 100, generator=g), torch.randn(2000, 5, generator=g)   # x says nothing about y
    yc, rest = al.unexplained(x, y, 1000)
    var = lambda z: (z ** 2).mean().item()                                          # noqa: E731
    assert var(rest[:1000]) >= var(yc[:1000])       # an in-sample residual would be about 10% smaller than y
    assert var(rest[1000:]) >= var(yc[1000:])
    assert al.unexplained(x, x[:, :5] * 2 + 1, 1000)[1].abs().max() < 0.05          # all of it explained


def test_privileged_targets():
    f = torch.zeros(1, 17, 4)
    mask = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]])
    f[0, 5] = torch.tensor([1.0, -1.0, 0.0, 1.0])                   # charge; the 4th particle is padding
    f[0, 6] = torch.tensor([1.0, 0.0, 0.0, 1.0])                    # charged hadron
    f[0, 9] = torch.tensor([0.0, 1.0, 0.0, 1.0])                    # electron
    f[0, 8] = torch.tensor([0.0, 0.0, 1.0, 0.0])                    # photon
    f[0, 11] = torch.tensor([0.4, -0.05, 0.9, 0.9])                 # d0: the neutral and the padded one do not count
    f[0, 13] = torch.tensor([0.2, 0.0, 0.0, 0.7])
    got = dict(zip(al.PRIV, al.privileged_targets(f, mask)[0].tolist()))
    assert got == pytest.approx({'n_lepton': 1, 'n_charged_hadron': 1, 'n_neutral_hadron': 0, 'n_photon': 1,
                                 'mean_abs_tanh_d0': 0.225, 'max_abs_tanh_d0': 0.4, 'mean_abs_tanh_dz': 0.1,
                                 'frac_abs_tanh_d0_above_0.1': 0.5})


def test_forward_depths_gives_the_logits_of_forward_and_grad_cosines_are_bounded():
    import kd_part
    torch.manual_seed(0)
    model, _ = kd_part._build('part', 7, 10, al.KIN, num_layers=2, num_cls_layers=1)
    model.eval()
    n, p = 24, 12
    feats, vec = torch.randn(n, 17, p), torch.randn(n, 4, p).abs() + 0.1
    vec[:, 3] += vec[:, :3].norm(dim=1)                             # energy above momentum
    mask = (torch.arange(p)[None, None] < torch.randint(3, p + 1, (n, 1, 1))).float()
    pooled, cls, logits = al.forward_depths(model, feats, vec, mask.bool())
    assert torch.allclose(logits, model(None, feats, vec, mask.bool()), atol=1e-5)
    assert pooled.shape == cls.shape == (n, 128) and logits.shape == (n, 10)
    tokens, padding = model.mod._forward_encoder(feats[:, al.KIN], v=vec, mask=mask.bool())
    assert tokens.shape[:2] == (n, p) and padding.any()             # batch first, and some jets are padded
    by_hand = torch.stack([tokens[i, :int(mask[i].sum())].mean(0) for i in range(n)])
    assert torch.allclose(pooled, by_hand, atol=1e-5)               # mean over the real particles only
    assert not torch.allclose(pooled, tokens.mean(1), atol=1e-3)
    jets = {'features': feats, 'vectors': vec, 'mask': mask, 'labels': torch.randint(0, 10, (n,))}
    onehot = torch.nn.functional.one_hot(jets['labels'], 10).float() * 20
    cos = al.grad_cosines(model, {'labels': onehot, 'anti': -onehot}, jets, 'cpu', n_batches=2, batch=12)
    assert cos['grad_cos_all_labels'] > 0.99                        # a teacher that is the label pulls the same way
    assert cos['grad_cos_all_anti'] < 0.9 and all(-1 - 1e-9 <= v <= 1 + 1e-9 for v in cos.values())
    assert set(k.split('_')[2] for k in cos) == {'embed', 'blocks', 'cls', 'head', 'all'}
