"""Find the epoch an interrupted weaver run can resume after, and repair that epoch's saved learning rate.

    python resume.py <model-prefix> <num-epochs> <train.log>
        prints the epoch number; prints nothing if the run has to start over (nothing saved yet, or only an
        unvalidated first epoch); exits with an error if epochs were saved but none can be resumed from

An epoch counts as complete when its model and optimizer files load and the log has its validation line after the
last time that epoch's training started (an epoch can be trained again by a later attempt): weaver 0.5.5 saves the
files before validating and copies the best model before writing that line, and `--load-epoch N` skips epoch N
entirely, validation included.

weaver saves `<prefix>_epoch-N_optimizer.pt` after the scheduler has stepped, so the saved learning rate is already
the one of epoch N+1; `--load-epoch N` then builds the scheduler with last_epoch=N, which steps once more. In the
decay phase of the default `flat+decay` schedule that applies the decay factor twice. This sets the saved rate back
to the rate of epoch N, so that weaver's extra step gives the rate of epoch N+1. Only for the default schedule
(`flat+decay`, one learning rate for all parameters); the rate is written as an absolute value, so a repeated call
is harmless.

Not restored by a resume (weaver does not save them): the Lookahead slow weights and step counter of the ranger
optimizer (they restart from the loaded weights), the random state (data order, dropout) and the best validation
metric so far."""
import glob
import os
import re
import sys

import torch


def lr_factor(epoch, num_epochs):
    """Learning rate of `epoch` over the start rate, as weaver's flat+decay sets it (MultiStepLR)."""
    num_decay = max(1, int(num_epochs * 0.3))
    first, gamma = num_epochs - num_decay, 0.01 ** (1.0 / num_decay)
    return gamma ** max(0, epoch - first + 1)


def last_complete_epoch(prefix, num_epochs, log):
    """(epoch, optimizer file, optimizer state) of the last complete epoch, or None to start over."""
    saved = sorted({int(m.group(1)) for f in glob.glob(glob.escape(prefix) + '_epoch-*.pt')
                    for m in [re.search(r'_epoch-(\d+)_(state|optimizer)\.pt$', f)] if m})
    if not saved:
        return None
    text = open(log, errors='replace').read() if os.path.exists(log) else ''

    def validated(n):       # the validation line of epoch n, after the last start of its training
        return 'Epoch #%d: Current validation metric' % n in text[text.rfind('Epoch #%d training' % n) + 1:]

    problems = []
    for n in reversed(saved):
        files = ['%s_epoch-%d_%s.pt' % (prefix, n, kind) for kind in ('state', 'optimizer')]
        if n >= num_epochs or not validated(n) or not all(os.path.exists(f) for f in files):
            problems.append('epoch %d: not validated or a file is missing' % n)
            continue
        try:                                     # a file cut off by the interruption does not load
            _, opt = [torch.load(f, map_location='cpu') for f in files]
        except Exception as e:
            problems.append('epoch %d: %s: %s' % (n, type(e).__name__, e))
            continue
        return n, files[1], opt
    if saved == [0] and not validated(0):        # only a first epoch that was not validated: nothing to lose
        return None
    raise SystemExit('resume.py: epochs %s are saved under %s but none can be resumed from:\n  %s'
                     % (saved, prefix, '\n  '.join(problems)))


def main(prefix, num_epochs, log):
    found = last_complete_epoch(prefix, num_epochs, log)
    if found is None:
        return
    n, path, opt = found
    for group in opt['param_groups']:
        group['lr'] = group['initial_lr'] * lr_factor(n, num_epochs)
    torch.save(opt, path + '.tmp')
    os.replace(path + '.tmp', path)
    print(n)


if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
