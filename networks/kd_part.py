"""Weaver network config for cross-feature knowledge distillation on JetClass.

A teacher that sees all particle features is distilled into a student that sees a subset
(by default the 7 kinematic ones). Runs on unmodified upstream weaver (`pip install weaver-core`):
the baseline arm and the KD arm go through the same training loop and differ only in
`--network-option distill_weight`.

Always run with a data config that provides the teacher's features (configs/data/JetClass_full.yaml);
the student selects its own features by name.

Network options (pass as `--network-option <name> <value>`):
  distill_weight    0 = plain cross-entropy, no teacher is built (default 0)
  temp              distillation temperature (default 2)
  teacher_ckpt      checkpoint of the teacher; required when distill_weight > 0
  teacher_arch      'part' (default) or 'pfn'
  student_arch      'part' (default) or 'pfn'
  student_features  'kin' (default), 'kinpid' or 'full'
  teacher_features  'full' (default), 'kin' or 'kinpid': the features the teacher was trained on, in the
                    order of FEATURE_SETS (the order of configs/data/JetClass_kin.yaml for 'kin')
  label_smoothing   smoothing of the training cross-entropy when distill_weight = 0 (default 0 = none);
                    a no-teacher control, not allowed together with distill_weight > 0
  seed              seeds init and data order so that arms of a comparison are paired
  kd_log_every      steps between log lines with CE, KD and teacher accuracy (default 500)
  teacher_min_acc   abort if the teacher's accuracy on training batches is below this after
                    teacher_check_steps steps (defaults 0.5 and 200); catches an unloaded teacher
Any other option is forwarded to the student architecture (e.g. num_layers, embed_dims).

How the teacher reaches the loss: weaver calls `loss_func(logits, label)`, so in training mode the
student's forward also runs the frozen teacher and leaves its logits on the module; the loss picks
them up. This needs one model replica per process (single GPU or DDP, not nn.DataParallel).
"""
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from weaver.nn.model.ParticleTransformer import ParticleTransformer
from weaver.utils.logger import _logger

KIN = ['part_pt_log', 'part_e_log', 'part_logptrel', 'part_logerel', 'part_deltaR', 'part_deta', 'part_dphi']
PID = ['part_charge', 'part_isChargedHadron', 'part_isNeutralHadron', 'part_isPhoton', 'part_isElectron', 'part_isMuon']
FEATURE_SETS = {'kin': KIN, 'kinpid': KIN[:5] + PID + KIN[5:], 'full': None}

OWN_OPTIONS = {
    'distill_weight': 0.0, 'temp': 2.0, 'teacher_ckpt': None, 'teacher_arch': 'part', 'student_arch': 'part',
    'student_features': 'kin', 'teacher_features': 'full', 'label_smoothing': 0.0, 'seed': None, 'kd_log_every': 500, 'teacher_min_acc': 0.5, 'teacher_check_steps': 200,
}
_STATE = {}


def _split_options(kwargs):
    own = {k: kwargs.get(k, v) for k, v in OWN_OPTIONS.items()}
    rest = {k: v for k, v in kwargs.items() if k not in OWN_OPTIONS}
    return own, rest


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


class ParticleFlowNetwork(nn.Module):
    """Same as networks/example_PFN.py in the ParT repository."""

    def __init__(self, input_dims, num_classes, Phi_sizes=(128, 128, 128), F_sizes=(128, 128, 128), use_bn=False,
                 **kwargs):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(input_dims) if use_bn else nn.Identity()
        phi_layers = []
        for i in range(len(Phi_sizes)):
            phi_layers.append(nn.Sequential(
                nn.Conv1d(input_dims if i == 0 else Phi_sizes[i - 1], Phi_sizes[i], kernel_size=1),
                nn.BatchNorm1d(Phi_sizes[i]) if use_bn else nn.Identity(),
                nn.ReLU()))
        self.phi = nn.Sequential(*phi_layers)
        f_layers = []
        for i in range(len(F_sizes)):
            f_layers.append(nn.Sequential(nn.Linear(Phi_sizes[-1] if i == 0 else F_sizes[i - 1], F_sizes[i]), nn.ReLU()))
        f_layers.append(nn.Linear(F_sizes[-1], num_classes))
        self.fc = nn.Sequential(*f_layers)

    def forward(self, features, v=None, mask=None):
        x = self.phi(self.input_bn(features))
        if mask is not None:
            x = x * mask.bool().float()
        return self.fc(x.sum(-1))


class Wrapper(nn.Module):
    """State-dict layout of the standard wrappers ('mod.*' for ParT), so checkpoints are interchangeable
    with example_ParticleTransformer.py and ParT_kin.pt. Optionally selects input features by index and
    carries a frozen teacher that is neither registered as a submodule nor saved."""

    def __init__(self, backbone, feature_idx=None, flat=False):
        super().__init__()
        if flat:  # PFN checkpoints have no 'mod.' prefix
            for name, child in backbone.named_children():
                self.add_module(name, child)
            self.__dict__['_backbone'] = backbone
        else:
            self.mod = backbone
            self.__dict__['_backbone'] = backbone
        self.feature_idx = feature_idx
        self.__dict__['_teacher'] = None
        self.__dict__['_teacher_logits'] = None

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'mod.cls_token', }

    def attach_teacher(self, teacher):
        self.__dict__['_teacher'] = teacher

    def forward(self, points, features, lorentz_vectors, mask):
        teacher = self.__dict__['_teacher']
        if teacher is not None and self.training:
            if next(teacher.parameters()).device != features.device:
                teacher.to(features.device)
            with torch.no_grad():
                self.__dict__['_teacher_logits'] = teacher(points, features, lorentz_vectors, mask).float()
        if self.feature_idx is not None:
            features = features[:, self.feature_idx]
        return self.__dict__['_backbone'](features, v=lorentz_vectors, mask=mask)


def _part_cfg(input_dim, num_classes, **kwargs):
    cfg = dict(
        input_dim=input_dim,
        num_classes=num_classes,
        pair_input_dim=4,
        use_pre_activation_pair=False,
        embed_dims=[128, 512, 128],
        pair_embed_dims=[64, 64, 64],
        num_heads=8,
        num_layers=8,
        num_cls_layers=2,
        block_params=None,
        cls_block_params={'dropout': 0, 'attn_dropout': 0, 'activation_dropout': 0},
        fc_params=[],
        activation='gelu',
        trim=True,
        for_inference=False,
    )
    cfg.update(kwargs)
    return cfg


def _build(arch, input_dim, num_classes, feature_idx=None, **kwargs):
    if arch == 'part':
        cfg = _part_cfg(input_dim, num_classes, **kwargs)
        return Wrapper(ParticleTransformer(**cfg), feature_idx), cfg
    if arch == 'pfn':
        cfg = {k: kwargs[k] for k in ('Phi_sizes', 'F_sizes', 'use_bn') if k in kwargs}
        return Wrapper(ParticleFlowNetwork(input_dim, num_classes, **cfg), feature_idx, flat=True), cfg
    raise ValueError("unknown architecture '%s' (use 'part' or 'pfn')" % arch)


def _model_info(data_config):
    return {
        'input_names': list(data_config.input_names),
        'input_shapes': {k: ((1,) + s[1:]) for k, s in data_config.input_shapes.items()},
        'output_names': ['softmax'],
        'dynamic_axes': {**{k: {0: 'N', 2: 'n_' + k.split('_')[0]} for k in data_config.input_names},
                         **{'softmax': {0: 'N'}}},
    }


def feature_index(names, feature_set):
    """Positions of the student's features inside the data config's pf_features (None = all)."""
    wanted = FEATURE_SETS[feature_set]
    if wanted is None:
        return None
    missing = [f for f in wanted if f not in names]
    if missing:
        raise ValueError('data config lacks %s; run with configs/data/JetClass_full.yaml' % missing)
    return [names.index(f) for f in wanted]


def load_teacher(arch, input_dim, num_classes, ckpt, feature_idx=None, **kwargs):
    """Build the teacher and load its checkpoint strictly: a wrong or partial checkpoint is an error.
    `feature_idx` selects the teacher's input features from the data config's (None = all)."""
    teacher, _ = _build(arch, input_dim, num_classes, feature_idx, **kwargs)
    state = torch.load(ckpt, map_location='cpu')
    teacher.load_state_dict(state, strict=True)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


def get_model(data_config, **kwargs):
    own, rest = _split_options(kwargs)
    names = list(data_config.input_dicts['pf_features'])
    num_classes = len(data_config.label_value)
    idx = feature_index(names, own['student_features'])

    if own['seed'] is not None:
        _seed_all(int(own['seed']))
    model, cfg = _build(own['student_arch'], len(names) if idx is None else len(idx), num_classes, idx, **rest)
    _logger.info('Student: arch=%s features=%s idx=%s config=%s' % (own['student_arch'], own['student_features'], idx, cfg))

    if float(own['distill_weight']) > 0:
        if not own['teacher_ckpt']:
            raise ValueError('distill_weight > 0 needs --network-option teacher_ckpt <path>')
        if float(own['label_smoothing']) > 0:
            raise ValueError('label_smoothing is a no-teacher control; use it with distill_weight = 0')
        teacher_opts = {'use_amp': rest['use_amp']} if 'use_amp' in rest and own['teacher_arch'] == 'part' else {}
        t_idx = feature_index(names, own['teacher_features'])
        teacher = load_teacher(own['teacher_arch'], len(names) if t_idx is None else len(t_idx), num_classes,
                               own['teacher_ckpt'], t_idx, **teacher_opts)
        model.attach_teacher(teacher)
        _logger.info('Teacher: arch=%s, %d tensors loaded strictly from %s'
                     % (own['teacher_arch'], len(teacher.state_dict()), own['teacher_ckpt']))
        if t_idx is not None:
            _logger.info('Teacher features: %s idx=%s' % (own['teacher_features'], t_idx))

    if own['seed'] is not None:
        # same RNG state after construction in every arm, whether or not a teacher was built
        _seed_all(int(own['seed']) + 1)
    _STATE['model'] = model
    return model, _model_info(data_config)


def kd_terms(logits, teacher_logits, label, temp):
    """Cross-entropy on the labels and T^2 * KL(teacher || student) at temperature `temp`, both batch means."""
    ce = F.cross_entropy(logits, label)
    kd = F.kl_div(F.log_softmax(logits.float() / temp, dim=1), F.softmax(teacher_logits.float() / temp, dim=1),
                  reduction='batchmean') * (temp * temp)
    return ce, kd


def get_loss(data_config, **kwargs):
    own, _ = _split_options(kwargs)
    dw, temp, smooth = float(own['distill_weight']), float(own['temp']), float(own['label_smoothing'])
    if dw > 0 and smooth > 0:
        raise ValueError('label_smoothing is a no-teacher control; use it with distill_weight = 0')
    log_every, min_acc, check_steps = int(own['kd_log_every']), float(own['teacher_min_acc']), int(own['teacher_check_steps'])
    stats = {'n': 0, 'ce': 0.0, 'kd': 0.0, 'teacher_acc': 0.0, 'agree': 0.0, 'seen': 0}

    def kd_loss_fn(logits, label):
        model = _STATE.get('model')
        if smooth > 0 and model is not None and model.training:
            return F.cross_entropy(logits, label, label_smoothing=smooth)
        if dw == 0 or model is None or not model.training:
            return F.cross_entropy(logits, label)
        t = model.__dict__['_teacher_logits']
        model.__dict__['_teacher_logits'] = None
        if t is None or t.shape != logits.shape:
            raise RuntimeError('no teacher logits for this batch; kd_part.py needs one model replica per process '
                               '(single GPU or DDP, not nn.DataParallel or --compile)')
        ce, kd = kd_terms(logits, t, label, temp)

        with torch.no_grad():
            stats['n'] += 1
            stats['ce'] += ce.item()
            stats['kd'] += kd.item()
            stats['teacher_acc'] += (t.argmax(1) == label).float().mean().item()
            stats['agree'] += (t.argmax(1) == logits.argmax(1)).float().mean().item()
        stats['seen'] += 1
        if stats['seen'] == check_steps and stats['teacher_acc'] / stats['n'] < min_acc:
            raise RuntimeError('teacher accuracy on training batches is %.3f (< %.2f): wrong checkpoint, wrong data '
                               'config or wrong feature order' % (stats['teacher_acc'] / stats['n'], min_acc))
        if stats['n'] >= log_every:
            n = stats['n']
            _logger.info('KD step %d: CE=%.4f KD=%.4f teacher_acc=%.4f student_teacher_agreement=%.4f'
                         % (stats['seen'], stats['ce'] / n, stats['kd'] / n, stats['teacher_acc'] / n, stats['agree'] / n))
            stats.update(n=0, ce=0.0, kd=0.0, teacher_acc=0.0, agree=0.0)
        return (1 - dw) * ce + dw * kd

    return kd_loss_fn
