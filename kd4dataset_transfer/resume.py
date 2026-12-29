"""Find the epoch an interrupted weaver run can resume after, and repair that epoch's saved learning rate.

    python resume.py <model-prefix> <num-epochs>     prints the epoch number, or nothing if there is none

weaver 0.5.5 saves `<prefix>_epoch-N_state.pt` and `_optimizer.pt` after the scheduler has stepped, so the saved
learning rate is already the one of epoch N+1; `--load-epoch N` then builds the scheduler with last_epoch=N, which
steps once more. In the decay phase of the default `flat+decay` schedule that applies the decay factor twice.
This sets the saved rate back to the rate of epoch N, so that weaver's extra step gives the rate of epoch N+1.
Only for the default schedule (`flat+decay`, one learning rate for all parameters); writing the rate as an
absolute value makes a repeated call harmless."""
import os
import sys

import torch


def lr_factor(epoch, num_epochs):
    """Learning rate of `epoch` over the start rate, as weaver's flat+decay sets it (MultiStepLR)."""
    num_decay = max(1, int(num_epochs * 0.3))
    first, gamma = num_epochs - num_decay, 0.01 ** (1.0 / num_decay)
    return gamma ** max(0, epoch - first + 1)


def last_complete_epoch(prefix, num_epochs):
    for n in range(num_epochs - 1, -1, -1):
        files = ['%s_epoch-%d_%s.pt' % (prefix, n, kind) for kind in ('state', 'optimizer')]
        if not all(os.path.exists(f) for f in files):
            continue
        try:                                     # a file cut off by the interruption does not load
            _, opt = [torch.load(f, map_location='cpu') for f in files]
        except Exception:
            continue
        return n, files[1], opt
    return None


def main(prefix, num_epochs):
    found = last_complete_epoch(prefix, num_epochs)
    if found is None:
        return
    n, path, opt = found
    for group in opt['param_groups']:
        group['lr'] = group['initial_lr'] * lr_factor(n, num_epochs)
    torch.save(opt, path + '.tmp')
    os.replace(path + '.tmp', path)
    print(n)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]))
