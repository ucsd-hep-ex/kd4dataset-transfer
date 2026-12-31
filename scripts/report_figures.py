"""Result tables and figures from the finished runs, for the daily report and for a paper.

    uv run python scripts/report_figures.py --out results/figures      # reads metrics.json of every run from the volume

Writes `gain_by_teacher.{svg,pdf,png}`, `accuracy_vs_training_size.{svg,pdf,png}`, `gains.csv`, `comparisons.csv`
and `gains.tex` (booktabs). `scripts/daily_report.py` embeds the same tables and figures.

Reading discipline (results/prereg/2026-12-23-gpu-plan.md):
- A cell (group, distill_weight, temp) shows numbers only when every registered seed of it and of its paired
  baselines has metrics. Before that it shows "k of n finished".
- Groups in HOLD are read together: none of them shows numbers until all of them are complete (amendments 12, 13).
- Verdicts use the written form of the rules: all seeds of one sign and a mean of at least 0.2 pp in absolute value.
  With fewer than 3 registered seeds no rule exists and none is applied.
Accuracy is in percent, differences in percentage points (pp), AUC as a decimal.
"""
import argparse
import csv
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kd4dataset_transfer import registry, runs as R  # noqa: E402,F401

THRESHOLD = 0.002           # 0.2 pp, as a fraction
ONE_SEED = 0.001            # amendment 12: below 0.1 pp "no difference visible with one seed"
EPS = 1e-9                  # accuracies are multiples of 2e-7 (5M test jets); absorbs float error at a threshold
TWO_SEED_RULE = ('kd10m-confirm',)   # amendment 7: both of 2 pairs positive and mean at least +0.2 pp (a resource gate)
ONE_SEED_GROUPS = ('kd100m-tkin', 'kd100m-tkinpid', 'kd100m-tfullpub')     # amendment 12: no rule for a one-seed cell
SKIP_GROUPS = ('smoke',)
# groups that are read only together (prereg amendment): no numbers for any of them until all are complete
HOLD = (
    (('kd10m-tkin', 'kd10m-tkinpid'), 'amendment 11: read when all six runs have metrics'),
    (('kd100m-tkin', 'kd100m-tkinpid', 'kd100m-tfullpub'), 'amendments 12 and 14: read when all twelve 100M runs have metrics'),
    (('kd1m-tkin-hp', 'kd1m-tfullpub-hp'), 'amendment 13: read when all 18 screen runs have metrics'),
)
PREREG = {'kd1m': 'main text', 'kd1m-t1m': '5 (exploratory control)', 'kd10m': '5 to 7 (screen)', 'kd10m-confirm': '7',
          'kd1m-tkin': '8', 'ls1m': '8', 'kd1m-tk1m': '9', 'kd1m-tkinpid': '9', 'kd1m-tfullpub': '9',
          'kd10m-tfullpub': '10', 'kd10m-tkin': '11', 'kd10m-tkinpid': '11', 'kd100m-tkin': '12, 14',
          'kd100m-tkinpid': '12, 14', 'kd100m-tfullpub': '12, 14', 'kd1m-tkin-hp': '13', 'kd1m-tfullpub-hp': '13'}
# teacher against teacher: (name, group with more teacher features, group with fewer, settings, amendment)
BASE_SETTING = ((0.9, 1),)
SCREEN_SETTINGS = ((0.9, 2), (0.9, 4), (0.5, 1))
COMPARISONS = (
    ('E', 'kd1m-t1m', 'kd1m-tk1m', BASE_SETTING, '9'),
    ('G', 'kd1m-tkinpid', 'kd1m-tkin', BASE_SETTING, '9'),
    ('H', 'kd1m-tfullpub', 'kd1m-tkin', BASE_SETTING, '9'),
    ('G10', 'kd10m-tkinpid', 'kd10m-tkin', BASE_SETTING, '11'),
    ('H10', 'kd10m-tfullpub', 'kd10m-tkin', BASE_SETTING, '11'),
    ('G100', 'kd100m-tkinpid', 'kd100m-tkin', BASE_SETTING, '12, 14'),
    ('H100', 'kd100m-tfullpub', 'kd100m-tkin', BASE_SETTING, '12, 14'),
    ('H_c', 'kd1m-tfullpub-hp', 'kd1m-tkin-hp', SCREEN_SETTINGS, '13'),
)
# the headline figure: public teachers at dw=0.9, T=1, by training-set size
FIG_ARMS = (('kin', 'ParT_kin.pt', '7-feature teacher'), ('kinpid', 'ParT_kinpid.pt', '13-feature teacher'),
            ('full', 'ParT_full.pt', '17-feature teacher'))
FIG_GROUPS = {'1M': ('kd1m-tkin', 'kd1m-tkinpid', 'kd1m-tfullpub'), '10M': ('kd10m-tkin', 'kd10m-tkinpid', 'kd10m-tfullpub'),
              '100M': ('kd100m-tkin', 'kd100m-tkinpid', 'kd100m-tfullpub')}
KIN_TEACHER_ACC = 0.7454748     # public ParT_kin.pt on the 5M test jets (results/partkin_test5m.json)


def train_size(run):
    return '1M' if run.train_dir else '100M' if run.train_glob == '*.root' else '10M'


def teacher(run):
    """What made the training targets of `run`: (label, public checkpoint or not, input features of the teacher)."""
    ckpt = R.option(run, 'teacher_ckpt', '')
    if R.option(run, 'label_smoothing', 0):
        return 'none (label smoothing %g)' % R.option(run, 'label_smoothing'), False, 99
    if run.needs_teacher:
        return 'retired project teacher (17 features)', False, 17
    for name, n in (('ParT_kin.pt', 7), ('ParT_kinpid.pt', 13), ('ParT_full.pt', 17)):
        if ckpt.endswith('/' + name):
            return 'public %s (%d features)' % (name, n), True, n
    feats = {'kin': 7, 'kinpid': 13}.get(R.option(run, 'teacher_features', 'full'), 17)
    return '%d-feature model trained on the student\'s 1M jets' % feats, False, feats


def cells(metrics, registry=None):
    """One entry per (group, distill_weight, temp) of the runs that have a paired baseline. `metrics` maps a run id
    to its metrics.json content (missing or None = not finished). Copies are folded in through R.chosen."""
    reg = registry or R.RUNS
    out = {}
    for r in reg.values():
        if r.copy_of or r.group in SKIP_GROUPS:
            continue
        if not (R.option(r, 'distill_weight', 0) or R.option(r, 'label_smoothing', 0)):
            continue
        base = R.baseline_of(r, reg)
        if base is None:
            continue
        key = (r.group, R.option(r, 'distill_weight', 0), R.option(r, 'temp'))
        label, public, feats = teacher(r)
        c = out.setdefault(key, {'group': r.group, 'dw': key[1], 'temp': key[2], 'size': train_size(r), 'teacher': label,
                                 'public': public, 'features': feats, 'prereg': PREREG.get(r.group, ''), 'seeds': {}})
        cid, bid = R.chosen(r.id, reg), R.chosen(base.id, reg)
        m, bm = metrics.get(cid) if cid else None, metrics.get(bid) if bid else None
        c['seeds'][R.option(r, 'seed')] = {'id': cid or r.id, 'baseline': bid or base.id,
                                           'acc': m['accuracy'] if m else None, 'auc': m['auc'] if m else None,
                                           'base_acc': bm['accuracy'] if bm else None, 'base_auc': bm['auc'] if bm else None}
    for c in out.values():
        c['n'] = len(c['seeds'])
        c['finished'] = sum(1 for s in c['seeds'].values() if s['acc'] is not None and s['base_acc'] is not None)
        c['complete'] = c['finished'] == c['n']
    held = {}
    for groups, why in HOLD:
        members = [c for c in out.values() if c['group'] in groups]
        if members and not all(c['complete'] for c in members):
            done, total = sum(c['finished'] for c in members), sum(c['n'] for c in members)
            for g in groups:
                held[g] = '%d of %d KD runs finished (%s)' % (done, total, why)
    for c in out.values():
        c['held'] = held.get(c['group'], '')
        c['readable'] = c['complete'] and not c['held']
    return out


def held_run_ids(cs):
    """Run ids (KD runs and their baselines) whose test numbers must not be shown yet: members of a HOLD set that
    is not complete. Only a baseline that a readable cell also uses is exempt."""
    held, free = set(), set()
    for c in cs.values():
        for s in c['seeds'].values():
            (held if c['held'] else free).update((s['id'], s['baseline']))
    return held - {s['baseline'] for c in cs.values() if c['readable'] for s in c['seeds'].values()}


def mean(xs):
    return sum(xs) / len(xs)


def sign_rule(diffs, n_registered, pos, neg, neither, min_seeds=3):
    """The written rule: all of one sign and |mean| >= 0.2 pp. No rule with fewer than `min_seeds` registered seeds."""
    if n_registered < min_seeds:
        return 'no rule (%d seed%s)' % (n_registered, 's' * (n_registered != 1))
    m = mean(diffs)
    if all(d > 0 for d in diffs) and m >= THRESHOLD - EPS:
        return pos
    if all(d < 0 for d in diffs) and m <= -THRESHOLD + EPS:
        return neg
    return neither


def one_seed_reading(d, up, down):
    """Amendment 12: one pair cannot meet a rule. Below 0.1 pp nothing is visible; from 0.1 pp a direction only."""
    if abs(d) < ONE_SEED - EPS:
        return 'no difference visible with one seed'
    return 'direction only (one seed): %s' % (up if d > 0 else down)


def gain_rows(cs):
    """One table row per cell: gain over the paired baseline."""
    rows = []
    def order(k):       # by training-set size, public teachers first, then by the teacher's number of features
        c = cs[k]
        return (['1M', '10M', '100M'].index(c['size']), not c['public'], c['features'], k)
    for key in sorted(cs, key=order):
        c = cs[key]
        row = {'group': c['group'], 'size': c['size'], 'teacher': c['teacher'], 'public': c['public'], 'dw': c['dw'],
               'temp': c['temp'], 'n': c['n'], 'finished': c['finished'], 'prereg': c['prereg'], 'readable': c['readable']}
        if c['readable']:
            ss = [c['seeds'][s] for s in sorted(c['seeds'])]
            gains = [s['acc'] - s['base_acc'] for s in ss]
            row.update(acc=mean([s['acc'] for s in ss]), base_acc=mean([s['base_acc'] for s in ss]), gains=gains,
                       gain=mean(gains), positive=sum(g > 0 for g in gains),
                       auc_gain=mean([s['auc'] - s['base_auc'] for s in ss]),
                       verdict=one_seed_reading(gains[0], 'gain', 'loss') if c['group'] in ONE_SEED_GROUPS and c['n'] == 1
                       else sign_rule(gains, c['n'], 'helps', 'hurts', 'not established',
                                      min_seeds=2 if c['group'] in TWO_SEED_RULE else 3))
        else:
            row['verdict'] = c['held'] or '%d of %d finished' % (c['finished'], c['n'])
        rows.append(row)
    return rows


def comparison_rows(cs):
    """Teacher against teacher at the same setting and seed: accuracy with the richer teacher minus the other."""
    rows = []
    for name, more, fewer, settings, amendment in COMPARISONS:
        for dw, temp in settings:
            a, b = cs.get((more, dw, temp)), cs.get((fewer, dw, temp))
            if a is None or b is None:
                continue
            row = {'name': name, 'more': more, 'fewer': fewer, 'dw': dw, 'temp': temp, 'size': a['size'], 'prereg': amendment,
                   'readable': a['readable'] and b['readable'], 'n': min(a['n'], b['n'])}
            if row['readable']:
                seeds = sorted(set(a['seeds']) & set(b['seeds']))
                d = [a['seeds'][s]['acc'] - b['seeds'][s]['acc'] for s in seeds]
                row.update(diffs=d, diff=mean(d), auc_diff=mean([a['seeds'][s]['auc'] - b['seeds'][s]['auc'] for s in seeds]))
                if len(seeds) == 1:     # amendment 12: one seed, no rule
                    row['verdict'] = one_seed_reading(d[0], 'richer teacher better', 'richer teacher worse')
                else:
                    row['verdict'] = sign_rule(d, len(seeds), 'richer teacher better', 'richer teacher worse', 'no difference shown')
            else:
                row['verdict'] = (a['held'] or b['held'] or
                                  '%d of %d finished' % (a['finished'] + b['finished'], a['n'] + b['n']))
            rows.append(row)
    return rows


def figure_data(cs):
    """Per training-set size with a readable set of the three public-teacher arms at dw=0.9, T=1: per-seed baseline
    and arm accuracies. A size appears only when all three arms are readable."""
    out = []
    for size, groups in FIG_GROUPS.items():
        arms = [cs.get((g, 0.9, 1)) for g in groups]
        if not all(a is not None and a['readable'] for a in arms):
            continue
        seeds = sorted(set.intersection(*(set(a['seeds']) for a in arms)))
        out.append({'size': size, 'seeds': seeds, 'base': [arms[0]['seeds'][s]['base_acc'] for s in seeds],
                    'arms': {k: [a['seeds'][s]['acc'] for s in seeds] for (k, _, _), a in zip(FIG_ARMS, arms)}})
    return out


# ---- figures (matplotlib, imported only here) ------------------------------------------------------------------
THEMES = {
    'light': dict(ink='#191919', mute='#666666', grid='#e6e6e6', base='#7a7a7a', kin='#257de0', kinpid='#f47230', full='#00b894'),
    'dark': dict(ink='#e6eef7', mute='#9fb2c7', grid='#22364d', base='#9c9c9c', kin='#338ced', kinpid='#e76624', full='#00a888'),
}
MARKERS = {'base': 's', 'kin': 'o', 'kinpid': '^', 'full': 'D'}


def _plt(theme, salt):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    t = THEMES[theme]
    plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.edgecolor': t['mute'], 'axes.labelcolor': t['ink'], 'text.color': t['ink'],
                         'xtick.color': t['mute'], 'ytick.color': t['mute'], 'grid.color': t['grid'],
                         'axes.titlesize': 9.5, 'axes.titleweight': 'bold', 'svg.hashsalt': salt, 'svg.fonttype': 'path',
                         'pdf.fonttype': 42, 'axes.facecolor': 'none'})
    return plt, t


def fig_gain(data, theme='light'):
    """Gain over the paired baseline for each public teacher, one panel per training-set size (own y scale each:
    gains shrink about four times from 1M to 10M). Dots are seeds, the bar is the mean."""
    plt, t = _plt(theme, 'gain-' + theme)
    fig, axes = plt.subplots(1, len(data), figsize=(3.3 * len(data) + 0.5, 3.4), squeeze=False)
    for ax, d in zip(axes[0], data):
        for i, (k, _, label) in enumerate(FIG_ARMS):
            g = [100 * (a - b) for a, b in zip(d['arms'][k], d['base'])]
            n = len(g)
            xs = [i + (j - (n - 1) / 2) * 0.09 for j in range(n)]
            ax.plot(xs, g, ls='none', marker=MARKERS[k], ms=5.5, color=t[k], markeredgecolor='none', alpha=0.9)
            m = mean(g)
            ax.plot([i - 0.32, i + 0.32], [m, m], color=t[k], lw=2.2, solid_capstyle='round')
            ax.annotate('%+.2f pp' % m, (i, max(g)), xytext=(0, 7), textcoords='offset points', ha='center', color=t['ink'])
        ax.axhline(0, color=t['mute'], lw=0.8)
        ax.set_xticks(range(len(FIG_ARMS)))
        ax.set_xticklabels([lab.replace(' teacher', '\nteacher') for _, _, lab in FIG_ARMS], color=t['ink'])
        ax.set_xlim(-0.6, len(FIG_ARMS) - 0.4)
        allg = [100 * (a - b) for k in d['arms'] for a, b in zip(d['arms'][k], d['base'])]
        span = max(max(allg), 0) - min(min(allg), 0)        # zero is always in view; losses are drawn below it
        ax.set_ylim(min(min(allg), 0) - (0.06 * span if min(allg) < 0 else 0), max(max(allg), 0) + 0.16 * span)
        ax.grid(axis='y', lw=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_title('%s training jets (%d seeds)' % (d['size'], len(d['seeds'])) if len(d['seeds']) > 1
                     else '%s training jets (1 seed)' % d['size'], loc='left')
    axes[0][0].set_ylabel('test accuracy gain over the baseline (pp)')
    fig.tight_layout()
    return fig


def fig_accuracy(data, theme='light'):
    """Test accuracy of the kinematics-only student against training-set size: baseline and one line per teacher.
    Markers are seed means, bars the range over seeds."""
    plt, t = _plt(theme, 'acc-' + theme)
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    x = list(range(len(data)))
    series = [(k, 'student of the ' + lab) for k, _, lab in FIG_ARMS] + [('base', 'no teacher (baseline)')]
    for k, label in series:
        vals = [[100 * v for v in (d['base'] if k == 'base' else d['arms'][k])] for d in data]
        ms = [mean(v) for v in vals]
        ax.plot(x, ms, color=t[k], lw=2, marker=MARKERS[k], ms=6, label=label, markeredgecolor='none',
                ls='--' if k == 'base' else '-')
        for xi, v in zip(x, vals):
            ax.plot([xi, xi], [min(v), max(v)], color=t[k], lw=1.2)
    ax.axhline(100 * KIN_TEACHER_ACC, color=t['mute'], lw=0.9, ls=':')
    ax.annotate('public 7-feature teacher itself, %.2f%%' % (100 * KIN_TEACHER_ACC), (x[0] - 0.25, 100 * KIN_TEACHER_ACC),
                xytext=(0, 3), textcoords='offset points', color=t['mute'], fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([d['size'] for d in data], color=t['ink'])
    ax.set_xlim(-0.3, len(data) - 0.7)
    ax.set_xlabel('training jets')
    ax.set_ylabel('test accuracy (%)')
    ax.grid(axis='y', lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc='lower right', fontsize=8)
    fig.tight_layout()
    return fig


FIGURES = (('gain_by_teacher', fig_gain), ('accuracy_vs_training_size', fig_accuracy))


def svg(fig):
    """The figure as an inline SVG string with a transparent background."""
    import matplotlib.pyplot as plt
    buf = io.StringIO()
    fig.savefig(buf, format='svg', transparent=True, metadata={'Date': None})
    plt.close(fig)
    s = buf.getvalue()
    return s[s.index('<svg'):]


# ---- files -----------------------------------------------------------------------------------------------------
def pp(x, digits=3):
    return '%+.*f' % (digits, 100 * x)


def write_files(cs, out):
    import matplotlib.pyplot as plt
    os.makedirs(out, exist_ok=True)
    written = []
    data = figure_data(cs)
    if data:
        for name, fn in FIGURES:
            for ext in ('svg', 'pdf', 'png'):
                fig = fn(data, 'light')
                path = os.path.join(out, '%s.%s' % (name, ext))
                fig.savefig(path, facecolor='white', dpi=200, metadata=None if ext == 'png' else {'CreationDate': None} if ext == 'pdf' else {'Date': None})
                plt.close(fig)
                written.append(path)
    gains, comps = gain_rows(cs), comparison_rows(cs)
    with open(os.path.join(out, 'gains.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['training_jets', 'group', 'teacher', 'distill_weight', 'temp', 'prereg_amendment', 'seeds', 'baseline_acc_pct',
                    'acc_pct', 'gain_pp', 'gain_per_seed_pp', 'seeds_positive', 'auc_gain', 'verdict'])
        for r in gains:
            w.writerow([r['size'], r['group'], r['teacher'], r['dw'], r['temp'], r['prereg'], r['n']] + (
                ['%.3f' % (100 * r['base_acc']), '%.3f' % (100 * r['acc']), pp(r['gain']), ' '.join(pp(g) for g in r['gains']),
                 r['positive'], '%+.5f' % r['auc_gain']] if r['readable'] else [''] * 6) + [r['verdict']])
    with open(os.path.join(out, 'comparisons.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'training_jets', 'richer_teacher_group', 'other_group', 'distill_weight', 'temp', 'prereg_amendment',
                    'diff_pp', 'diff_per_seed_pp', 'auc_diff', 'verdict'])
        for r in comps:
            w.writerow([r['name'], r['size'], r['more'], r['fewer'], r['dw'], r['temp'], r['prereg']] + (
                [pp(r['diff']), ' '.join(pp(d) for d in r['diffs']), '%+.5f' % r['auc_diff']] if r['readable'] else [''] * 3)
                + [r['verdict']])
    with open(os.path.join(out, 'gains.tex'), 'w') as f:
        f.write('% public teachers, dw=0.9, T=1; written by scripts/report_figures.py\n'
                '\\begin{tabular}{llrrrr}\n\\toprule\nTraining jets & Teacher & Seeds & Baseline (\\%) & Student (\\%) & Gain (pp) \\\\\n\\midrule\n')
        for r in gains:
            if r['readable'] and r['public'] and (r['dw'], r['temp']) == (0.9, 1):
                f.write('%s & %s & %d & %.2f & %.2f & $%s$ \\\\\n' % (
                    r['size'], r['teacher'].replace('public ', '').replace('_', '\\_'), r['n'], 100 * r['base_acc'],
                    100 * r['acc'], pp(r['gain'], 2)))
        f.write('\\bottomrule\n\\end{tabular}\n')
    return written + [os.path.join(out, n) for n in ('gains.csv', 'comparisons.csv', 'gains.tex')]


def volume_metrics(root=None):
    """metrics.json of every registered run from the volume (or a directory); missing ones are left out."""
    out = {}
    for r in R.RUNS.values():
        m = R.read_metrics(root or R.RESULTS_URL, r.id)
        if m:
            out[r.id] = m
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=os.path.join(R.REPO, 'results', 'figures'))
    ap.add_argument('--root', help='directory or URL with one folder per run (default: the volume)')
    args = ap.parse_args(argv)
    for p in write_files(cells(volume_metrics(args.root)), args.out):
        print('wrote', p)
    return 0


if __name__ == '__main__':
    sys.exit(main())
