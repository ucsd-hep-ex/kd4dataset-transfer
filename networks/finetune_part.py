"""Weaver network config for fine-tuning a kinematics-only ParT on another dataset (TopLandscape).

The model is the one of networks/example_ParticleTransformer_finetune.py (upstream, unchanged): a ParT backbone
without its classification head under `mod.*` and a new linear head under `fc.*`. The difference is how the
pretrained weights get in. Upstream uses weaver's `--load-model-weights`, which loads with strict=False and only
logs what did not match. Here the backbone is loaded by this file and any mismatch other than the old head
(`mod.fc.*` in the checkpoint) and the new head (`fc.*` in the model) is an error.

Network options (pass as `--network-option <name> <value>`):
  pretrained   checkpoint of a JetClass ParT with the same input features (ParT_kin.pt, or net_best_epoch_state.pt
               of a kd_part.py run); empty (default) = train from scratch
  seed         seeds the new head and the data order
Any other option is forwarded to the architecture.
"""
import importlib.util
import os
import random

import numpy as np
import torch

from weaver.utils.logger import _logger

OWN_OPTIONS = {'pretrained': '', 'seed': None}


def _upstream():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'example_ParticleTransformer_finetune.py')
    spec = importlib.util.spec_from_file_location('upstream_part_finetune', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _seed_all(seed):
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)


def load_backbone(model, ckpt):
    """Copy every tensor of the checkpoint except its classification head into the model's backbone.
    Returns the number of tensors loaded. After the load, nothing but the new head may be missing and nothing
    may be left over. (The comparison is made on what load_state_dict reports, because torch renames the
    attention keys of checkpoints saved by older versions, such as the public ParT_kin.pt, while loading.)"""
    state = torch.load(ckpt, map_location='cpu')
    old_head = [k for k in state if k.startswith('mod.fc.')]
    body = {k: v for k, v in state.items() if not k.startswith('mod.fc.')}
    new_head = {k for k in model.state_dict() if k.startswith('fc.')}
    # two things load_state_dict would not report: the same attention tensor under its old and its new name (one
    # silently overwrites the other), and absent BatchNorm counters (torch fills them in)
    canon = [k.replace('.in_proj_', '.in_proj.') for k in body]
    counters = {k for k in model.state_dict() if k.endswith('num_batches_tracked')}
    if len(set(canon)) != len(canon) or not counters <= set(body):
        raise RuntimeError('%s: duplicate attention keys or missing BatchNorm counters %s'
                           % (ckpt, sorted(counters - set(body))[:3]))
    missing, unexpected = model.load_state_dict(body, strict=False)   # shape mismatches raise here
    if not old_head or set(missing) != new_head or unexpected:
        raise RuntimeError('%s is not a JetClass ParT checkpoint for this backbone: %d head tensors, missing %s, '
                           'unexpected %s' % (ckpt, len(old_head), sorted(set(missing) - new_head)[:3],
                                              list(unexpected)[:3]))
    return len(body)


def get_model(data_config, **kwargs):
    own = {k: kwargs.get(k, v) for k, v in OWN_OPTIONS.items()}
    rest = {k: v for k, v in kwargs.items() if k not in OWN_OPTIONS}
    if own['seed'] is not None:
        _seed_all(int(own['seed']))
    model, info = _upstream().get_model(data_config, **rest)
    if own['pretrained']:
        n = load_backbone(model, own['pretrained'])
        _logger.info('Pretrained: %d backbone tensors loaded strictly from %s; new head fc.* left at its initialisation'
                     % (n, own['pretrained']))
    else:
        _logger.info('Pretrained: none, training from scratch')
    if own['seed'] is not None:
        _seed_all(int(own['seed']) + 1)
    return model, info


def get_loss(data_config, **kwargs):
    return torch.nn.CrossEntropyLoss()
