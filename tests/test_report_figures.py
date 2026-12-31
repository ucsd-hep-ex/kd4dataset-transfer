"""scripts/report_figures.py: the result tables of the daily report reproduce the recorded numbers and never show
a comparison that the prereg does not yet allow to be read."""
import datetime as dt
import glob
import importlib.util
import json
import os

import pytest

from kd4dataset_transfer import registry, runs as R  # noqa: F401

HERE = os.path.dirname(__file__)


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, '..', 'scripts', name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = load('report_figures')


SCREEN = ('kd1m-tkin-hp', 'kd1m-tfullpub-hp')


def recorded(without=()):
    """Metrics by run id from the result files in results/ (a baseline's accuracy from the stored difference).
    `without`: groups to leave out, to rebuild the state before their set was read."""
    out = {}
    for path in sorted(glob.glob(os.path.join(HERE, '..', 'results', '*.json'))):
        rows = json.load(open(path))
        if not (isinstance(rows, list) and rows and isinstance(rows[0], dict) and 'group' in rows[0]):
            continue
        for row in rows:
            m = row.get('metrics')
            if not m or row['group'] in without:
                continue
            out[row['id']] = m
            if 'diff_accuracy' in row:
                out.setdefault(row['baseline'], {'accuracy': m['accuracy'] - row['diff_accuracy'],
                                                 'auc': m['auc'] - row['diff_auc']})
    return out


def fake(acc, auc=0.96):
    return {'accuracy': acc, 'auc': auc}


def test_recorded_gains_and_verdicts():
    cs = F.cells(recorded())
    gains = {(r['group'], r['dw'], r['temp']): r for r in F.gain_rows(cs)}
    for group, pp, positive in (('kd1m-tkin', 2.423, 5), ('kd1m-tkinpid', 1.268, 5), ('kd1m-tfullpub', 0.586, 5),
                                ('kd10m-tkin', 0.567, 3), ('kd10m-tkinpid', 0.371, 3), ('kd10m-tfullpub', 0.219, 3)):
        r = gains[group, 0.9, 1]
        assert r['readable'] and round(100 * r['gain'], 3) == pytest.approx(pp, abs=0.0011), group
        assert r['positive'] == positive and r['verdict'] == 'helps'
    assert gains['ls1m', 0, 1]['verdict'] == 'not established'
    comps = {r['name']: r for r in F.comparison_rows(cs) if (r['dw'], r['temp']) == (0.9, 1)}
    assert round(100 * comps['H10']['diff'], 3) == pytest.approx(-0.348, abs=0.0011)
    assert comps['H10']['verdict'] == 'richer teacher worse'
    # the near miss: negative at 3 of 3 seeds, mean -0.196 pp, short of the 0.2 pp threshold
    assert round(100 * comps['G10']['diff'], 3) == pytest.approx(-0.196, abs=0.0011)
    assert all(d < 0 for d in comps['G10']['diffs']) and comps['G10']['verdict'] == 'no difference shown'
    assert comps['G']['verdict'] == comps['H']['verdict'] == comps['E']['verdict'] == 'richer teacher worse'


def test_figure_uses_only_complete_public_arms():
    m = recorded()
    data = F.figure_data(F.cells(m))
    assert [d['size'] for d in data] == ['1M', '10M']
    assert len(data[0]['seeds']) == 5 and len(data[1]['seeds']) == 3
    m.pop(R.chosen('kd10m-tkin-dw0.9-t1-s2'))
    assert [d['size'] for d in F.figure_data(F.cells(m))] == ['1M']


def test_incomplete_cell_shows_no_numbers():
    m = recorded()
    m.pop(R.chosen('kd1m-tkinpid-dw0.9-t1-s4'))
    cs = F.cells(m)
    row = next(r for r in F.gain_rows(cs) if r['group'] == 'kd1m-tkinpid')
    assert not row['readable'] and 'gain' not in row and row['verdict'] == '4 of 5 finished'
    g = next(r for r in F.comparison_rows(cs) if r['name'] == 'G')
    assert not g['readable'] and 'diff' not in g


def test_screen_and_100m_are_held_until_all_runs_are_in():
    m = recorded(without=SCREEN + ('kd100m-tkin', 'kd100m-tkinpid', 'kd100m-tfullpub'))
    hp = [r for r in R.RUNS.values() if r.group in ('kd1m-tkin-hp', 'kd1m-tfullpub-hp')]
    assert len(hp) == 18
    for r in hp[:-1]:           # 17 of 18, among them complete (dw, T) cells
        m[r.id] = fake(0.73)
    rows = [r for r in F.gain_rows(F.cells(m)) if r['group'].endswith('-hp')]
    assert len(rows) == 6 and not any(r['readable'] or 'gain' in r for r in rows)
    assert all('17 of 18' in r['verdict'] and 'amendment 13' in r['verdict'] for r in rows)
    assert not any(c['readable'] for c in F.comparison_rows(F.cells(m)) if c['name'] == 'H_c')
    m[hp[-1].id] = fake(0.73)
    cs = F.cells(m)
    rows = [r for r in F.gain_rows(cs) if r['group'].endswith('-hp')]
    assert all(r['readable'] and r['n'] == 3 for r in rows)     # settings are never pooled: 6 cells of 3 seeds
    assert len([c for c in F.comparison_rows(cs) if c['name'] == 'H_c' and c['readable']]) == 3

    one_seed = {k: v for k, v in R.RUNS.items() if not k.startswith(('base100m', 'kd100m')) or k.endswith('-s1')}
    m['kd100m-tkin-dw0.9-t1-s1'] = fake(0.745)
    m['kd100m-tkinpid-dw0.9-t1-s1'] = fake(0.7455)
    m['base100m-dw0-s1'] = fake(0.744)
    cs = F.cells(m, one_seed)   # the full-feature arm is missing: nothing of 100M is shown
    assert not any(r['readable'] for r in F.gain_rows(cs) if r['size'] == '100M')
    assert [d['size'] for d in F.figure_data(cs)] == ['1M', '10M']
    m['kd100m-tfullpub-dw0.9-t1-s1'] = fake(0.743)
    cs = F.cells(m, one_seed)   # amendment 12 as it was read: a registry with seed 1 only
    g100 = {r['group']: r for r in F.gain_rows(cs) if r['size'] == '100M'}
    assert len(g100) == 3 and all(r['readable'] for r in g100.values())
    assert g100['kd100m-tkin']['verdict'] == 'direction only (one seed): gain'              # +0.10 pp
    assert g100['kd100m-tfullpub']['verdict'] == 'direction only (one seed): loss'          # -0.10 pp
    assert g100['kd100m-tkinpid']['verdict'] == 'direction only (one seed): gain'
    comps = {c['name']: c for c in F.comparison_rows(cs)}
    assert comps['G100']['verdict'] == 'no difference visible with one seed'          # +0.05 pp
    assert comps['H100']['verdict'] == 'direction only (one seed): richer teacher worse'
    assert [d['size'] for d in F.figure_data(cs)] == ['1M', '10M', '100M']

    # amendment 14: with seeds 2 and 3 registered, the 100M numbers are held again until all twelve runs are in
    cs = F.cells(m)
    rows = [r for r in F.gain_rows(cs) if r['size'] == '100M']
    assert len(rows) == 3 and not any(r['readable'] for r in rows)
    assert all('3 of 9' in r['verdict'] and 'amendments 12 and 14' in r['verdict'] for r in rows)
    assert {'base100m-dw0-s1', 'kd100m-tkin-dw0.9-t1-s1'} <= F.held_run_ids(cs)
    for s in (2, 3):
        m['base100m-dw0-s%d' % s] = fake(0.744)
        for g, a in (('kd100m-tkin', 0.745), ('kd100m-tkinpid', 0.7455), ('kd100m-tfullpub', 0.748)):
            m['%s-dw0.9-t1-s%d' % (g, s)] = fake(a)
    cs = F.cells(m)
    g100 = {r['group']: r for r in F.gain_rows(cs) if r['size'] == '100M'}
    assert all(r['readable'] and r['n'] == 3 for r in g100.values())
    assert g100['kd100m-tkinpid']['verdict'] == 'not established'      # +0.15 pp at 3 of 3: below the threshold
    assert g100['kd100m-tfullpub']['verdict'] == 'not established'     # -0.1, +0.4, +0.4 pp: mixed signs
    comps = {c['name']: c for c in F.comparison_rows(cs)}
    assert comps['G100']['verdict'] == 'no difference shown' and len(comps['H100']['diffs']) == 3


def test_retired_teacher_is_labelled_and_kept_out_of_the_figure():
    rows = {r['group']: r for r in F.gain_rows(F.cells(recorded()))}
    assert rows['kd1m']['teacher'].startswith('retired project teacher') and not rows['kd1m']['public']
    assert all(g.startswith(('kd1m-t', 'kd10m-t', 'kd100m-t')) for gs in F.FIG_GROUPS.values() for g in gs)


def test_daily_report_page_has_results_and_hides_held_numbers(monkeypatch):
    D = load('daily_report')
    m = recorded(without=SCREEN)
    m['kd1m-tkin-dw0.9-t2-s1'] = fake(0.123456)
    rows = [{'run': r, 'state': 'done', 'job': None, 'log': {}, 'log_mod': None, 'metrics': m[r.id], 'interrupted': []}
            for r in R.RUNS.values() if r.id in m]
    monkeypatch.setattr(D, 'gates', lambda: [])
    monkeypatch.setattr(D, 'commits', lambda hours: [])
    page = D.build(rows, {}, '', dt.datetime.now(dt.timezone.utc), 24, '- a note')
    assert '<h2>Results</h2>' in page and 'Teacher against teacher' in page
    assert '+2.423 pp' in page and '-0.196 pp' in page and 'no difference shown' in page
    results = page[page.index('<h2>Results</h2>'):page.index('<h2>Runs in progress</h2>')]
    assert 'amendment 13' in results
    assert '12.35%' not in page and '12.346' not in page       # the finished screen run is read nowhere on the page
    assert 'held until its set is complete' in page
    assert page.count('<svg') == 4 and 'Figures not drawn' not in page


def test_amendment_11_set_is_read_only_whole():
    m = recorded()
    m.pop(R.chosen('kd10m-tkinpid-dw0.9-t1-s1'))
    cs = F.cells(m)
    rows = {r['group']: r for r in F.gain_rows(cs) if r['size'] == '10M' and r['public']}
    assert not rows['kd10m-tkin']['readable'] and 'amendment 11' in rows['kd10m-tkin']['verdict']
    assert rows['kd10m-tfullpub']['readable']                    # read on its own under amendment 10
    assert not any(c['readable'] for c in F.comparison_rows(cs) if c['name'] in ('G10', 'H10'))
    held = F.held_run_ids(cs)
    assert 'kd10m-tkin-dw0.9-t1-s2' in held and 'kd10m-tfullpub-dw0.9-t1-s2' not in held
    assert R.chosen('base10m-dw0-s2') not in held                # shared with the readable kd10m-tfullpub cell


def test_hold_by_a_missing_baseline_and_held_ids():
    m = recorded()
    for s in (1, 2, 3):
        m['base100m-dw0-s%d' % s] = fake(0.744)
        for g in ('kd100m-tkin', 'kd100m-tkinpid', 'kd100m-tfullpub'):
            m['%s-dw0.9-t1-s%d' % (g, s)] = fake(0.745)
    assert all(r['readable'] for r in F.gain_rows(F.cells(m)) if r['size'] == '100M')
    base = m.pop('base100m-dw0-s2')
    cs = F.cells(m)                                              # all nine KD runs are in, one baseline is not
    assert not any(r['readable'] for r in F.gain_rows(cs) if r['size'] == '100M')
    assert not any(c['readable'] for c in F.comparison_rows(cs) if c['name'] in ('G100', 'H100'))
    m['base100m-dw0-s2'] = base
    assert all(r['readable'] for r in F.gain_rows(F.cells(m)) if r['size'] == '100M')
    m.pop('kd100m-tkin-dw0.9-t1-s1')
    held = F.held_run_ids(F.cells(m))
    assert {'base100m-dw0-s1', 'kd100m-tfullpub-dw0.9-t1-s1'} <= held


def test_thresholds_at_the_boundary():
    assert 0.688 - 0.686 < 0.002                                 # the float error the tolerance is for
    assert F.sign_rule([0.688 - 0.686] * 3, 3, 'pos', 'neg', 'none') == 'pos'
    assert F.sign_rule([0.686 - 0.688] * 3, 3, 'pos', 'neg', 'none') == 'neg'
    assert F.sign_rule([0.0019998] * 3, 3, 'pos', 'neg', 'none') == 'none'      # one test jet in 5M short
    assert F.sign_rule([0.003, 0.003, -0.0000002], 3, 'pos', 'neg', 'none') == 'none'
    assert F.sign_rule([0.003, 0.003], 2, 'pos', 'neg', 'none') == 'no rule (2 seeds)'
    assert F.one_seed_reading(0.688 - 0.687, 'up', 'down') == 'direction only (one seed): up'
    assert F.one_seed_reading(-0.0009998, 'up', 'down') == 'no difference visible with one seed'


def test_two_seed_gate_of_kd10m_confirm():
    row = next(r for r in F.gain_rows(F.cells(recorded())) if r['group'] == 'kd10m-confirm')
    assert row['n'] == 2 and row['positive'] == 2 and round(100 * row['gain'], 3) == pytest.approx(0.194, abs=0.0011)
    assert row['verdict'] == 'not established'


def test_losses_stay_inside_the_gain_figure():
    data = [{'size': '1M', 'seeds': [1, 2], 'base': [0.70, 0.70],
             'arms': {'kin': [0.71, 0.712], 'kinpid': [0.69, 0.688], 'full': [0.701, 0.699]}}]
    ax = F.fig_gain(data).axes[0]
    lo, hi = ax.get_ylim()
    assert lo < -1.2 and hi > 1.2
    allneg = [{'size': '1M', 'seeds': [1], 'base': [0.70], 'arms': {'kin': [0.69], 'kinpid': [0.68], 'full': [0.695]}}]
    lo, hi = F.fig_gain(allneg).axes[0].get_ylim()
    assert lo < -2.0 and hi >= 0 and lo < hi


def test_report_survives_a_figure_failure(monkeypatch):
    D = load('daily_report')
    m = recorded()
    rows = [{'run': r, 'state': 'done', 'job': None, 'log': {}, 'log_mod': None, 'metrics': m[r.id], 'interrupted': []}
            for r in R.RUNS.values() if r.id in m]
    monkeypatch.setattr(D, 'gates', lambda: [])
    monkeypatch.setattr(D, 'commits', lambda hours: [])
    import sys
    sys.path.insert(0, os.path.join(HERE, '..', 'scripts'))
    import report_figures
    monkeypatch.setattr(report_figures, 'FIGURES', (('gain_by_teacher', lambda data, theme: 1 / 0),))
    page = D.build(rows, {}, '', dt.datetime.now(dt.timezone.utc), 24)
    assert 'Figures not drawn' in page and '+2.423 pp' in page and '<h2>Finished and stopped runs</h2>' in page


def test_a_baseline_is_exempt_from_a_hold_only_through_a_readable_cell():
    m = {R.chosen('base10m-dw0-s2'): fake(0.736)}                # nothing else has finished
    assert R.chosen('base10m-dw0-s2') in F.held_run_ids(F.cells(m))


def test_run_tables_keep_readable_numbers_when_the_results_section_fails(monkeypatch):
    D = load('daily_report')
    m = recorded(without=SCREEN)
    m['kd1m-tkin-dw0.9-t2-s1'] = fake(0.123456)
    rows = [{'run': r, 'state': 'done', 'job': None, 'log': {}, 'log_mod': None, 'metrics': m[r.id], 'interrupted': []}
            for r in R.RUNS.values() if r.id in m]
    monkeypatch.setattr(D, 'gates', lambda: [])
    monkeypatch.setattr(D, 'commits', lambda hours: [])
    monkeypatch.setattr(D, 'results_html', lambda rows: 1 / 0)
    page = D.build(rows, {}, '', dt.datetime.now(dt.timezone.utc), 24)
    assert 'Not built' in page and '12.35%' not in page
    assert '%.2f%% / ' % (100 * m['kd10m-tkin-dw0.9-t1-s2']['accuracy']) in page
