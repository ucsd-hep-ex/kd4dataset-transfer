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


def recorded():
    """Metrics by run id from the result files in results/ (a baseline's accuracy from the stored difference)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(HERE, '..', 'results', '*.json'))):
        rows = json.load(open(path))
        if not (isinstance(rows, list) and rows and isinstance(rows[0], dict) and 'group' in rows[0]):
            continue
        for row in rows:
            m = row.get('metrics')
            if not m:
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
    m = recorded()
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

    m['kd100m-tkin-dw0.9-t1-s1'] = fake(0.745)
    m['kd100m-tkinpid-dw0.9-t1-s1'] = fake(0.7455)
    m['base100m-dw0-s1'] = fake(0.744)
    cs = F.cells(m)             # the full-feature arm is missing: nothing of 100M is shown
    assert not any(r['readable'] for r in F.gain_rows(cs) if r['size'] == '100M')
    assert [d['size'] for d in F.figure_data(cs)] == ['1M', '10M']
    m['kd100m-tfullpub-dw0.9-t1-s1'] = fake(0.743)
    cs = F.cells(m)
    assert all(r['readable'] and r['verdict'] == 'no rule (1 seed)' for r in F.gain_rows(cs) if r['size'] == '100M')
    comps = {c['name']: c for c in F.comparison_rows(cs)}
    assert comps['G100']['verdict'] == 'no difference visible with one seed'          # +0.05 pp
    assert comps['H100']['verdict'] == 'direction only (one seed): richer teacher worse'
    assert [d['size'] for d in F.figure_data(cs)] == ['1M', '10M', '100M']


def test_retired_teacher_is_labelled_and_kept_out_of_the_figure():
    rows = {r['group']: r for r in F.gain_rows(F.cells(recorded()))}
    assert rows['kd1m']['teacher'].startswith('retired project teacher') and not rows['kd1m']['public']
    assert all(g.startswith(('kd1m-t', 'kd10m-t', 'kd100m-t')) for gs in F.FIG_GROUPS.values() for g in gs)


def test_daily_report_page_has_results_and_hides_held_numbers(monkeypatch):
    D = load('daily_report')
    m = recorded()
    m['kd1m-tkin-dw0.9-t2-s1'] = fake(0.123456)
    rows = [{'run': r, 'state': 'done', 'job': None, 'log': {}, 'log_mod': None, 'metrics': m[r.id], 'interrupted': []}
            for r in R.RUNS.values() if r.id in m]
    monkeypatch.setattr(D, 'gates', lambda: [])
    monkeypatch.setattr(D, 'commits', lambda hours: [])
    page = D.build(rows, {}, '', dt.datetime.now(dt.timezone.utc), 24, '- a note')
    assert '<h2>Results</h2>' in page and 'Teacher against teacher' in page
    assert '+2.423 pp' in page and '-0.196 pp' in page and 'no difference shown' in page
    results = page[page.index('<h2>Results</h2>'):page.index('<h2>Runs in progress</h2>')]
    assert '12.35%' not in results and '12.346' not in results and 'amendment 13' in results     # the finished screen run is not read early
    assert page.count('<svg') == 4 and 'Figures not drawn' not in page
