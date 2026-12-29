import dataclasses
import functools
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
import pytest

from kd4dataset_transfer import metrics, registry, runs  # noqa: F401

SNAPSHOT = os.path.join(os.path.dirname(__file__), 'snapshots', 'commands.json')


def test_rejection_is_inverse_false_positive_rate():
    sig, bkg = np.linspace(0.5, 1.0, 1000), np.linspace(0.0, 1.0, 1000)
    # threshold at the signal median (0.75) keeps 25% of the background
    assert metrics.rejection(sig, bkg, 0.5) == pytest.approx(4.0, rel=0.02)
    assert metrics.rejection(sig, np.zeros(10), 0.5) == float('inf')


def test_compute_on_perfect_and_random_scores():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(10), 200)
    perfect = np.eye(10)[labels] * 0.9 + 0.01
    res = metrics.compute(labels, perfect)
    assert res['accuracy'] == 1.0 and res['auc'] == pytest.approx(1.0)
    rand = metrics.compute(labels, rng.dirichlet(np.ones(10), size=len(labels)))
    assert 0.05 < rand['accuracy'] < 0.15 and 0.45 < rand['auc'] < 0.55
    assert 1.5 < rand['rej_Hbb_50'] < 2.6


def test_registry_is_consistent():
    assert runs.RUNS, 'registry is empty'
    for r in runs.RUNS.values():
        cmd = runs.weaver_command(r, runs.NRP)
        assert cmd[0] == 'weaver' and r.out_dir(runs.NRP).endswith('/' + r.id)
        explicit = any(k == 'teacher_ckpt' for k, _ in r.options)
        assert not (explicit and r.needs_teacher), 'teacher given twice for %s' % r.id
        assert ('teacher_ckpt' in cmd) == (r.needs_teacher or explicit)
        assert ('teacher_ckpt' in cmd) == bool(runs.option(r, 'distill_weight', 0)), r.id
        if 'teacher_ckpt' in cmd:
            assert r.data_config == 'JetClass_full.yaml', 'the teacher needs all features'


def test_manifest_carries_the_code_and_follows_the_naming_rule():
    run = next(iter(runs.RUNS.values()))
    configmap, job = runs.manifest(run, gpu='a100')
    assert job['metadata']['name'].startswith('zz-kd4dt-')
    assert set(configmap['data']) == {os.path.basename(p) for p in runs.CODE_FILES}
    container = job['spec']['template']['spec']['containers'][0]
    assert container['resources']['limits']['nvidia.com/a100'] == 1
    assert run.out_dir(runs.NRP) in container['args'][0] and 'metrics.json' in container['args'][0]
    assert 'affinity' not in job['spec']['template']['spec']
    generic = runs.manifest(run, gpu='gpu')[1]['spec']['template']['spec']
    assert generic['containers'][0]['resources']['limits']['nvidia.com/gpu'] == 1
    terms = generic['affinity']['nodeAffinity']['requiredDuringSchedulingIgnoredDuringExecution']['nodeSelectorTerms']
    assert terms[0]['matchExpressions'][0]['values'] == runs.GENERIC_GPU_PRODUCTS
    l40 = runs.manifest(run, gpu='l40')[1]['spec']['template']['spec']
    assert l40['containers'][0]['resources']['limits']['nvidia.com/gpu'] == 1
    terms = l40['affinity']['nodeAffinity']['requiredDuringSchedulingIgnoredDuringExecution']['nodeSelectorTerms']
    assert terms[0]['matchExpressions'][0]['values'] == ['NVIDIA-L40', 'NVIDIA-L40S']
    assert 'a40' not in runs.GPU_RESOURCES      # no Nautilus node offers nvidia.com/a40


def test_commands_of_registered_runs_never_change():
    """A launched run must stay reproducible. New runs: add them, then `python tests/update_snapshot.py`."""
    current = {r.id: runs.weaver_command(r, runs.NRP) for r in runs.RUNS.values()}
    frozen = json.load(open(SNAPSHOT))
    changed = [k for k in frozen if k in current and frozen[k] != current[k]]
    removed = [k for k in frozen if k not in current]
    missing = [k for k in current if k not in frozen]
    assert not changed, 'command changed for %s' % changed
    assert not removed, 'runs removed from the registry: %s' % removed
    assert not missing, 'new runs not in the snapshot (run tests/update_snapshot.py): %s' % missing


def test_command_line(tmp_path):
    def cli(*args):
        out = subprocess.run([sys.executable, '-m', 'kd4dataset_transfer.runs', *args], capture_output=True, text=True,
                             cwd=runs.REPO)
        assert out.returncode == 0, out.stderr[-2000:]
        return out.stdout
    listed = [line.split()[0] for line in cli('list').splitlines()]
    assert listed == list(runs.RUNS)
    assert cli('cmd', 'smoke-kd-s1').startswith('weaver --data-train')
    import yaml
    paths = cli('manifest', 'smoke-kd-s1', '--out', str(tmp_path), '--gpu', 'gpu').split()
    assert [os.path.basename(p) for p in paths] == ['zz-kd4dt-smoke-kd-s1.yaml']
    configmap, job = list(yaml.safe_load_all(open(paths[0])))
    assert configmap['kind'] == 'ConfigMap' and job['kind'] == 'Job'
    script = job['spec']['template']['spec']['containers'][0]['args'][0]
    assert "teacher_ckpt" in script and runs.NRP.teacher_ckpt in script
    assert job['spec']['template']['spec']['volumes'][1]['configMap']['name'] == configmap['metadata']['name']
    assert job['spec']['template']['spec']['containers'][0]['image'] == runs.IMAGE
    assert job['spec']['podFailurePolicy']['rules'][0] == {'action': 'Ignore', 'onPodConditions': [{'type': 'DisruptionTarget'}]}
    other = cli('manifest', 'smoke-kd-s1', '--out', str(tmp_path / 'o'), '--image', 'example/img:1').split()
    assert list(yaml.safe_load_all(open(other[0])))[1]['spec']['template']['spec']['containers'][0]['image'] == 'example/img:1'


def test_every_kd_run_has_exactly_one_paired_baseline():
    for r in runs.RUNS.values():
        if runs.option(r, 'distill_weight', 0) and r.group != 'smoke':
            base = runs.baseline_of(r)
            assert base is not None, 'no unique baseline for %s' % r.id
            assert runs.option(base, 'seed') == runs.option(r, 'seed') and base.train_glob == r.train_glob
    assert runs.baseline_of(runs.RUNS['kd10m-dw0.9-t1-s1']).id == 'sanity-dw0-s1'
    assert runs.baseline_of(runs.RUNS['kd1m-dw0.9-t1-s3']).id == 'kd1m-dw0-t1-s3'


def test_results_pairs_by_seed(tmp_path, capsys):
    def write(run_id, acc):
        os.makedirs(tmp_path / run_id)
        json.dump({'n': 10, 'accuracy': acc, 'auc': 0.9}, open(tmp_path / run_id / 'metrics.json', 'w'))
    # seeds 3 and 4 have no copies (seeds 1, 2 and 5 do; see the copy test below)
    write('kd1m-dw0-t1-s3', 0.60), write('kd1m-dw0.9-t1-s3', 0.62)
    write('kd1m-dw0-t1-s4', 0.61), write('kd1m-dw0.9-t1-s4', 0.60)
    rows = {r['id']: r for r in runs.results(runs.select(['kd1m']), str(tmp_path))}
    assert rows['kd1m-dw0.9-t1-s3']['diff_accuracy'] == pytest.approx(0.02)
    assert rows['kd1m-dw0.9-t1-s4']['diff_accuracy'] == pytest.approx(-0.01)
    assert rows['kd1m-dw0.9-t1-s2']['metrics'] is None and 'diff_accuracy' not in rows['kd1m-dw0.9-t1-s2']
    assert 'diff_accuracy' not in rows['kd1m-dw0-t1-s3']
    runs.print_results(list(rows.values()))
    assert 'mean +0.00500 over 2 seed(s), 1 positive' in capsys.readouterr().out



def test_results_use_the_recorded_copy_and_never_guess(tmp_path, monkeypatch):
    def write(run_id, acc):
        os.makedirs(tmp_path / run_id, exist_ok=True)
        json.dump({'n': 10, 'accuracy': acc, 'auc': 0.9}, open(tmp_path / run_id / 'metrics.json', 'w'))
    # recorded choice: the A100 copy of the seed-1 baseline counts, even when the original also has a result
    write('kd1m-dw0.9-t1-s1', 0.62), write('kd1m-dw0-t1-s1-a100', 0.60), write('kd1m-dw0-t1-s1', 0.61)
    rows = {r['id']: r for r in runs.results(runs.select(['kd1m']), str(tmp_path))}
    assert rows['kd1m-dw0.9-t1-s1']['baseline'] == 'kd1m-dw0-t1-s1-a100'
    assert rows['kd1m-dw0.9-t1-s1']['diff_accuracy'] == pytest.approx(0.02)
    assert 'kd1m-dw0-t1-s1' not in rows and 'kd1m-dw0-t1-s1-a100' in rows    # one row per run
    # a KD copy that counts stands in for its original
    write('kd1m-dw0-t1-s5', 0.60), write('kd1m-dw0.9-t1-s5-a100', 0.63), write('kd1m-dw0.9-t1-s5', 0.70)
    rows = {r['id']: r for r in runs.results(runs.select(['kd1m']), str(tmp_path))}
    assert 'kd1m-dw0.9-t1-s5' not in rows and rows['kd1m-dw0.9-t1-s5-a100']['diff_accuracy'] == pytest.approx(0.03)
    # no recorded choice: nothing is substituted, the pair is unresolved
    monkeypatch.delitem(runs.CHOSEN, 'kd1m-dw0-t1-s1')
    rows = {r['id']: r for r in runs.results(runs.select(['kd1m']), str(tmp_path))}
    assert rows['kd1m-dw0.9-t1-s1'].get('baseline_unresolved') and 'diff_accuracy' not in rows['kd1m-dw0.9-t1-s1']
    assert rows['kd1m-dw0-t1-s1']['unresolved'] and rows['kd1m-dw0-t1-s1']['metrics'] is None



def test_split_root_keeps_every_jet_in_order(tmp_path):
    import importlib.util
    import uproot
    from kd4dataset_transfer import synth
    synth.make_dataset(str(tmp_path / 'data'), jets_per_file=1003, files_per_class=1)
    src = sorted((tmp_path / 'data').rglob('*.root'))[0]
    spec = importlib.util.spec_from_file_location('split_root', os.path.join(runs.REPO, 'scripts', 'split_root.py'))
    split_root = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(split_root)
    pieces = split_root.split(str(src), str(tmp_path / 'out'), 12)
    assert [os.path.basename(p) for p in pieces] == ['%s_p%02d.root' % (src.stem, i) for i in range(12)]
    whole = uproot.open(src)['tree'].arrays()
    parts = [uproot.open(p)['tree'].arrays() for p in pieces]
    assert sorted({len(a) for a in parts}) == [83, 84] and sum(len(a) for a in parts) == len(whole)
    # uproot adds a counter branch n<name> per jagged branch; every original branch is kept
    assert set(parts[0].fields) - set(whole.fields) <= {'n' + f for f in whole.fields}
    assert set(whole.fields) <= set(parts[0].fields)
    import awkward as ak
    joined = ak.concatenate(parts)
    for name in whole.fields:
        assert ak.to_list(joined[name]) == ak.to_list(whole[name]), name

def test_results_do_not_depend_on_selection_order(tmp_path, monkeypatch):
    def write(run_id, acc):
        os.makedirs(tmp_path / run_id, exist_ok=True)
        json.dump({'n': 10, 'accuracy': acc, 'auc': 0.9}, open(tmp_path / run_id / 'metrics.json', 'w'))
    write('kd1m-dw0.9-t1-s5-a100', 0.63), write('kd1m-dw0-t1-s5', 0.60)
    # a copy registered in another group must still report its original's group
    monkeypatch.setitem(runs.RUNS, 'kd1m-dw0.9-t1-s5-a100',
                        dataclasses.replace(runs.RUNS['kd1m-dw0.9-t1-s5-a100'], group='copies'))
    orig, copy = runs.RUNS['kd1m-dw0.9-t1-s5'], runs.RUNS['kd1m-dw0.9-t1-s5-a100']
    for sel in ([orig, copy], [copy, orig], [copy]):
        rows = runs.results(sel, str(tmp_path))
        assert len(rows) == 1 and rows[0]['id'] == 'kd1m-dw0.9-t1-s5-a100' and rows[0]['group'] == 'kd1m'
        assert rows[0]['diff_accuracy'] == pytest.approx(0.03)


def test_unresolved_baseline_is_printed(tmp_path, monkeypatch, capsys):
    monkeypatch.delitem(runs.CHOSEN, 'kd1m-dw0-t1-s1')
    runs.print_results(runs.results([runs.RUNS['kd1m-dw0.9-t1-s1']], str(tmp_path)))
    assert 'baseline kd1m-dw0-t1-s1: copy choice not recorded' in capsys.readouterr().out


def test_daily_report_sanity_gate_follows_the_recorded_copy(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        'daily_report', os.path.join(os.path.dirname(__file__), '..', 'scripts', 'daily_report.py'))
    dr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dr)
    for run_id, acc in (('sanity-ref-kin-s1-gpu', 0.736), ('sanity-ref-kin-s1', 0.5), ('sanity-dw0-s1', 0.737)):
        os.makedirs(tmp_path / run_id, exist_ok=True)
        json.dump({'n': 10, 'accuracy': acc, 'auc': 0.9}, open(tmp_path / run_id / 'metrics.json', 'w'))
    monkeypatch.setattr(dr.R, 'results', functools.partial(runs.results, root=str(tmp_path)))
    monkeypatch.setitem(runs.CHOSEN, 'sanity-ref-kin-s1', 'sanity-ref-kin-s1-gpu')
    g = {x[0]: x for x in dr.gates()}
    assert g['sanity'][3] == 'pass' and 'reference 73.60%' in g['sanity'][2] and '+0.10 points' in g['sanity'][2]


def test_every_original_with_copies_has_a_recorded_choice_once_launched():
    assert not registry.RACING & set(runs.CHOSEN), 'a run is both racing and chosen'
    for orig in {r.copy_of for r in runs.RUNS.values() if r.copy_of}:
        assert (orig in runs.CHOSEN) != (orig in registry.RACING), orig
        if orig in registry.RACING:
            continue
        assert runs.CHOSEN[orig] == orig or runs.RUNS[runs.CHOSEN[orig]].copy_of == orig


def test_kd10m_confirmation_pairs_with_fresh_baselines_and_matches_the_screen_run():
    for s in (2, 3):
        r = runs.RUNS['kd10m-dw0.9-t1-s%d' % s]
        assert runs.baseline_of(r).id == 'base10m-dw0-s%d' % s
        screen = runs.weaver_command(runs.RUNS['kd10m-dw0.9-t1-s1'], runs.NRP)
        cmd = runs.weaver_command(r, runs.NRP)
        diff = [(a, b) for a, b in zip(screen, cmd) if a != b]
        assert len(cmd) == len(screen) and len(diff) == 4      # the seed and the three output paths
        assert ('1', str(s)) in diff and all(a.replace('-s1/', '-s%d/' % s) == b for a, b in diff if a != '1')


def test_matched_data_control_pairs_with_the_kd1m_baselines():
    for s in (1, 2, 3, 4, 5):
        r = runs.RUNS['kd1m-t1m-dw0.9-t1-s%d' % s]
        assert runs.baseline_of(r).id == 'kd1m-dw0-t1-s%d' % s
        cmd = runs.weaver_command(r, runs.NRP)
        assert cmd.count('teacher_ckpt') == 1 and "'%s'" % registry.T1M_CKPT in cmd


def test_split_training_files_give_every_worker_every_class():
    run = runs.RUNS['kd1m-dw0.9-t1-s1']
    assert runs.weaver_command(run, runs.NRP)[2] == '/kd4dt-vol/zz-kd4dt/data/train_1M_split12/*_000_p*.root'
    assert runs.baseline_of(run).train_dir == run.train_dir
    # weaver sorts the files and gives worker w the files w, w+W, ...
    files = sorted('%s_000_p%02d.root' % (c, i) for c in 'ABCDEFGHIJ' for i in range(12))
    for workers in (1, 2, 3, 4, 6, 12):
        for w in range(workers):
            mine = files[w::workers]
            assert {f[0] for f in mine} == set('ABCDEFGHIJ') and len(mine) == 120 // workers
    # the old layout (one file per class) did not
    assert len({f[0] for f in sorted('%s_000.root' % c for c in 'ABCDEFGHIJ')[0::6]}) == 2


def test_attribution_runs_pair_with_the_kd1m_baselines_and_leave_old_pairings_alone(tmp_path):
    for s in (1, 2, 3, 4, 5):
        base = 'kd1m-dw0-t1-s%d' % s
        tkin, ls = runs.RUNS['kd1m-tkin-dw0.9-t1-s%d' % s], runs.RUNS['ls1m-e0.1-s%d' % s]
        assert runs.baseline_of(tkin).id == base and runs.baseline_of(ls).id == base
        # a label-smoothing run is dw=0 but is never taken as a baseline: the old pairings still resolve
        assert runs.baseline_of(runs.RUNS['kd1m-dw0.9-t1-s%d' % s]).id == base
        assert runs.baseline_of(runs.RUNS['kd1m-t1m-dw0.9-t1-s%d' % s]).id == base
        # the kin teacher is named explicitly; the site's full-feature teacher is not appended
        cmd = runs.weaver_command(tkin, runs.NRP)
        assert cmd.count('teacher_ckpt') == 1 and "'%s'" % registry.KIN_CKPT in cmd and "'%s'" % runs.NRP.teacher_ckpt not in cmd
        assert cmd[cmd.index('teacher_features') + 1] == "'kin'"
        # apart from the teacher, the command is that of the kd1m KD run
        kd_cmd = runs.weaver_command(runs.RUNS['kd1m-dw0.9-t1-s%d' % s], runs.NRP)
        cut = lambda c: [x.replace(tkin.id, 'ID').replace('kd1m-dw0.9-t1-s%d' % s, 'ID') for x in c  # noqa: E731
                         if x not in ('--network-option', 'teacher_ckpt', 'teacher_features', "'kin'",
                                      "'%s'" % registry.KIN_CKPT, "'%s'" % runs.NRP.teacher_ckpt)]
        assert cut(cmd) == cut(kd_cmd)
        ls_cmd = runs.weaver_command(ls, runs.NRP)
        assert ls_cmd[ls_cmd.index('label_smoothing') + 1] == '0.1' and 'teacher_ckpt' not in ls_cmd

    def write(run_id, acc):
        os.makedirs(tmp_path / run_id)
        json.dump({'n': 10, 'accuracy': acc, 'auc': 0.9}, open(tmp_path / run_id / 'metrics.json', 'w'))
    # seed 1's baseline counts through its recorded A100 copy
    write('kd1m-dw0-t1-s1-a100', 0.60), write('kd1m-dw0-t1-s1', 0.10)
    write('kd1m-tkin-dw0.9-t1-s1', 0.63), write('ls1m-e0.1-s1', 0.61)
    rows = {r['id']: r for r in runs.results(runs.select(['kd1m-tkin', 'ls1m']), str(tmp_path))}
    assert rows['kd1m-tkin-dw0.9-t1-s1']['baseline'] == 'kd1m-dw0-t1-s1-a100'
    assert rows['kd1m-tkin-dw0.9-t1-s1']['diff_accuracy'] == pytest.approx(0.03)
    assert rows['ls1m-e0.1-s1']['diff_accuracy'] == pytest.approx(0.01)
    assert rows['ls1m-e0.1-s1']['label_smoothing'] == 0.1 and rows['ls1m-e0.1-s1']['distill_weight'] == 0


def test_daily_report_expects_the_kin_teachers_accuracy(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        'daily_report', os.path.join(os.path.dirname(__file__), '..', 'scripts', 'daily_report.py'))
    dr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dr)

    def flagged(run_id, acc):
        row = {'run': runs.RUNS[run_id], 'job': {}, 'log': {'teacher_acc': acc}, 'state': 'done', 'log_mod': None}
        return [p for p in dr.problems([row], {}, None, None) if 'teacher_acc' in p]
    assert not flagged('kd1m-tkin-dw0.9-t1-s1', 0.745) and flagged('kd1m-tkin-dw0.9-t1-s1', 0.69)
    assert flagged('kd1m-dw0.9-t1-s3', 0.745) and not flagged('kd1m-dw0.9-t1-s3', 0.86)
    assert not flagged('kd1m-tkinpid-dw0.9-t1-s1', 0.791) and flagged('kd1m-tkinpid-dw0.9-t1-s1', 0.745)
    assert flagged('kd1m-tfullpub-dw0.9-t1-s1', 0.791) and not flagged('kd1m-tk1m-dw0.9-t1-s1', 0.76)


def test_teacher_grid_runs_differ_from_the_kd1m_kd_run_only_in_the_teacher():
    assert len(registry.TEACHER_GRID) == 3
    for group, (ckpt, feat, _) in registry.TEACHER_GRID.items():
        for s in (1, 2, 3, 4, 5):
            r = runs.RUNS['%s-dw0.9-t1-s%d' % (group, s)]
            ref = runs.RUNS['kd1m-dw0.9-t1-s%d' % s]
            assert runs.baseline_of(r).id == 'kd1m-dw0-t1-s%d' % s
            cmd, ref_cmd = runs.weaver_command(r, runs.NRP), runs.weaver_command(ref, runs.NRP)
            assert cmd.count('teacher_ckpt') == 1 and cmd[cmd.index('teacher_ckpt') + 1] == "'%s'" % ckpt
            assert cmd[cmd.index('teacher_features') + 1] == "'%s'" % feat
            drop = ('--network-option', 'teacher_ckpt', 'teacher_features', "'%s'" % feat, "'%s'" % ckpt,
                    "'%s'" % runs.NRP.teacher_ckpt)
            cut = lambda c, i: [x.replace(i, 'ID') for x in c if x not in drop]  # noqa: E731
            assert cut(cmd, r.id) == cut(ref_cmd, ref.id)
    # the born-again teacher is the counting copy of the seed-1 baseline
    assert registry.TEACHER_GRID['kd1m-tk1m'][0] == '%s/%s/net_best_epoch_state.pt' % (
        runs.NRP.out_root, runs.chosen('kd1m-dw0-t1-s1'))


CKPT_KEYS = ('teacher_ckpt', 'pretrained', '--load-model-weights')
EXTRA_FLAGS = {'--lr-scheduler', '--optimizer-option'}   # the only weaver flags a run may add through `extra`


def _extra_is_plain(run):
    """`extra` may hold only the flags above, so no checkpoint can come in as `--key=value` or an abbreviation."""
    return all(a in EXTRA_FLAGS for a in run.extra if a.startswith('-'))


def _checkpoints(cmd):
    """Every checkpoint a rendered command names: the value after each checkpoint-bearing key, whatever its suffix,
    plus anything that looks like a weights file. Also returns how often `teacher_ckpt` is given."""
    after = [cmd[i + 1].strip("'\"") for i, a in enumerate(cmd[:-1]) if a in CKPT_KEYS]
    loose = [a.strip("'\"") for a in cmd if a.endswith(('.pt', ".pt'", '.pth', '.ckpt'))]
    return set(after) | set(loose), cmd.count('teacher_ckpt')


def test_no_new_run_uses_the_retired_project_teacher():
    """Owner, 2026-12-27: public checkpoints only. The runs below were registered with the project's 2025 teacher
    before that (some copies were never started); nothing may be added to them. A project-trained teacher is
    allowed only where no public one exists (one trained on the student's own 1M jets)."""
    legacy = ({'kd10m-dw%s-t%d-s1' % (dw, t) for dw in ('0.5', '0.9') for t in (1, 2, 4)}
              | {'kd10m-dw%s-t%d-s1-l40' % (dw, t) for dw, t in (('0.5', 1), ('0.5', 2), ('0.5', 4), ('0.9', 1), ('0.9', 2))}
              | {'kd10m-dw0.9-t1-s2', 'kd10m-dw0.9-t1-s3', 'kd1m-dw0.9-t1-s5-a100', 'smoke-kd-s1', 'smoke-kd-s1-a100',
                 'smoke-split-kd-s1-a100'} | {'kd1m-dw0.9-t1-s%d' % s for s in (1, 2, 3, 4, 5)})
    assert {r.id for r in runs.RUNS.values() if r.needs_teacher} == legacy
    public = {registry.MODELS + '/' + f for f in ('ParT_full.pt', 'ParT_kinpid.pt', 'ParT_kin.pt')}
    own_1m = {registry.T1M_CKPT, registry.TEACHER_GRID['kd1m-tk1m'][0]}
    assert registry.KIN_CKPT in public and runs.NRP.teacher_ckpt not in public | own_1m
    for r in runs.RUNS.values():
        # every checkpoint the rendered command names, wherever it comes from (options, the site, `extra`)
        named, n_teacher = _checkpoints(runs.weaver_command(r, runs.NRP))
        allowed = public | own_1m | ({runs.NRP.teacher_ckpt} if r.id in legacy else set())
        assert named <= allowed and n_teacher <= 1, (r.id, named - allowed, n_teacher)
        assert (runs.NRP.teacher_ckpt in named) == (r.id in legacy)
        assert bool(named) == bool(runs.option(r, 'distill_weight') or r.dataset == 'top'), (r.id, named)
        assert _extra_is_plain(r), (r.id, r.extra)
    # the guard itself: each of these would be a new run with a non-public checkpoint
    kd, base = runs.RUNS['kd1m-tkin-dw0.9-t1-s1'], runs.RUNS['kd1m-dw0-t1-s3']
    with_teacher = lambda path: (('distill_weight', 0.9), ('teacher_ckpt', path))  # noqa: E731
    for bad in (dataclasses.replace(kd, id='x', options=with_teacher(registry.MODELS + '/private.pt')),
                dataclasses.replace(kd, id='x', options=with_teacher(registry.MODELS + '/../private.pt')),
                dataclasses.replace(kd, id='x', options=with_teacher('/private/teacher.ckpt')),
                dataclasses.replace(kd, id='x', options=with_teacher('/private/teacher')),
                dataclasses.replace(base, id='y', extra=('--load-model-weights', '/somewhere/else.pt')),
                dataclasses.replace(base, id='y', extra=('--load-model-weights', '/somewhere/else')),
                dataclasses.replace(kd, id='x', extra=('--network-option', 'teacher_ckpt', "'/private/teacher'")),
                dataclasses.replace(kd, id='x', extra=('--network-option', 'teacher_ckpt', "'%s'" % registry.KIN_CKPT))):
        named, n_teacher = _checkpoints(runs.weaver_command(bad, runs.NRP))
        assert not named <= public | own_1m or n_teacher > 1, bad
    for extra in (('--load-model-weights=/private/backbone',), ('--load-model=/private/backbone',), ('-m', '/private/x')):
        assert not _extra_is_plain(dataclasses.replace(base, id='y', extra=extra))


def test_kd10m_with_the_public_teacher_differs_from_kd10m_confirm_only_in_the_teacher():
    base = {1: 'sanity-dw0-s1', 2: 'base10m-dw0-s2', 3: 'base10m-dw0-s3'}
    ref_id = {1: 'kd10m-dw0.9-t1-s1', 2: 'kd10m-dw0.9-t1-s2', 3: 'kd10m-dw0.9-t1-s3'}
    ckpt = registry.MODELS + '/ParT_full.pt'
    for s in (1, 2, 3):
        r = runs.RUNS['kd10m-tfullpub-dw0.9-t1-s%d' % s]
        assert runs.baseline_of(r).id == base[s] and not r.needs_teacher
        cmd, ref = runs.weaver_command(r, runs.NRP), runs.weaver_command(runs.RUNS[ref_id[s]], runs.NRP)
        assert cmd[cmd.index('teacher_ckpt') + 1] == "'%s'" % ckpt and cmd.count('teacher_ckpt') == 1
        drop = ('--network-option', 'teacher_ckpt', 'teacher_features', "'full'", "'%s'" % ckpt, "'%s'" % runs.NRP.teacher_ckpt)
        cut = lambda c, i: [x.replace(i, 'ID') for x in c if x not in drop]  # noqa: E731
        assert cut(cmd, r.id) == cut(ref, ref_id[s])


def test_kd10m_teacher_grid_differs_from_kd10m_tfullpub_only_in_the_teacher():
    base = {1: 'sanity-dw0-s1', 2: 'base10m-dw0-s2', 3: 'base10m-dw0-s3'}
    for group, file, feat in (('kd10m-tkin', 'ParT_kin.pt', 'kin'), ('kd10m-tkinpid', 'ParT_kinpid.pt', 'kinpid')):
        ckpt = "'%s/%s'" % (registry.MODELS, file)
        for s in (1, 2, 3):
            r, ref = runs.RUNS['%s-dw0.9-t1-s%d' % (group, s)], runs.RUNS['kd10m-tfullpub-dw0.9-t1-s%d' % s]
            assert runs.baseline_of(r).id == base[s] and not r.needs_teacher
            cmd, ref_cmd = runs.weaver_command(r, runs.NRP), runs.weaver_command(ref, runs.NRP)
            assert len(cmd) == len(ref_cmd)
            diff = [(a, b) for a, b in zip(cmd, ref_cmd) if a.replace(r.id, 'ID') != b.replace(ref.id, 'ID')]
            assert diff == [(ckpt, "'%s/ParT_full.pt'" % registry.MODELS), ("'%s'" % feat, "'full'")]


def test_resume_restores_the_learning_rate_of_an_uninterrupted_run(tmp_path):
    """resume.py followed by weaver's scheduler construction (MultiStepLR with last_epoch = the loaded epoch) gives
    the same rate as never stopping, at every epoch; without the repair the decay phase is one step too low."""
    import torch
    from kd4dataset_transfer import resume
    n_epochs, start = 50, 1e-3
    num_decay = max(1, int(n_epochs * 0.3))
    milestones, gamma = list(range(n_epochs - num_decay, n_epochs)), 0.01 ** (1.0 / num_decay)

    def setup(last_epoch=-1, state=None):
        opt = torch.optim.RAdam([torch.nn.Parameter(torch.zeros(1))], lr=start)
        if state:
            opt.load_state_dict(state)
        return opt, torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=gamma, last_epoch=last_epoch)

    opt, sched = setup()
    ref, prefix, log = [], str(tmp_path / 'net'), str(tmp_path / 'train.log')
    for epoch in range(n_epochs):
        ref.append(opt.param_groups[0]['lr'])
        assert ref[-1] == pytest.approx(start * resume.lr_factor(epoch, n_epochs), rel=1e-9)
        opt.step(); sched.step()
        with open(log, 'a') as f:
            f.write('INFO: Epoch #%d: Current validation metric: 0.5 (best: 0.5)\n' % epoch)
        torch.save({}, '%s_epoch-%d_state.pt' % (prefix, epoch))
        torch.save(opt.state_dict(), '%s_epoch-%d_optimizer.pt' % (prefix, epoch))
    assert ref[-1] == pytest.approx(start * 0.01, rel=1e-9) and ref[34] == start > ref[35]

    for n in range(n_epochs - 1, -1, -1):          # from the last epoch back, removing the later files
        if n < n_epochs - 1:
            os.remove('%s_epoch-%d_state.pt' % (prefix, n + 1))
        for _ in range(2):                         # a second call (second interruption at the same epoch) is harmless
            found = resume.last_complete_epoch(prefix, n_epochs, log)
            assert found[0] == n
            resume.main(prefix, n_epochs, log)
        opt, _ = setup(n, torch.load('%s_epoch-%d_optimizer.pt' % (prefix, n)))
        if n + 1 < n_epochs:
            assert opt.param_groups[0]['lr'] == pytest.approx(ref[n + 1], rel=1e-9), n
    # an epoch saved but not validated is trained again
    lines = open(log).read().splitlines()
    for n in (1, 2):
        torch.save({}, '%s_epoch-%d_state.pt' % (prefix, n))
    open(log, 'w').write('\n'.join(lines[:2]) + '\n')
    assert resume.last_complete_epoch(prefix, n_epochs, log)[0] == 1
    # a cut-off file falls back to the epoch before; saved epochs of which none is usable are an error, not a restart
    open('%s_epoch-1_state.pt' % prefix, 'wb').write(b'partial')
    assert resume.last_complete_epoch(prefix, n_epochs, log)[0] == 0
    open('%s_epoch-0_state.pt' % prefix, 'wb').write(b'partial')
    with pytest.raises(SystemExit, match='none can be resumed'):
        resume.last_complete_epoch(prefix, n_epochs, log)
    # a validation line from before an epoch was trained again does not count for the new files
    for n in (0, 1):
        torch.save({}, '%s_epoch-%d_state.pt' % (prefix, n))
    open(log, 'w').write('\n'.join(lines[:2] + ['INFO: Epoch #1 training']) + '\n')
    assert resume.last_complete_epoch(prefix, n_epochs, log)[0] == 0
    # a validated first epoch that cannot be read is an error too
    for f in os.listdir(tmp_path):
        if '_epoch-' in f and '_epoch-0_' not in f:
            os.remove(tmp_path / f)
    open('%s_epoch-0_state.pt' % prefix, 'wb').write(b'partial')
    with pytest.raises(SystemExit, match='none can be resumed'):
        resume.last_complete_epoch(prefix, n_epochs, log)
    # nothing saved, or only a first epoch without validation: start over
    for f in os.listdir(tmp_path):
        if '_epoch-' in f and '_epoch-0_' not in f:
            os.remove(tmp_path / f)
    torch.save({}, '%s_epoch-0_state.pt' % prefix)
    open(log, 'w').write('')
    assert resume.last_complete_epoch(prefix, n_epochs, log) is None
    assert resume.last_complete_epoch(str(tmp_path / 'other'), n_epochs, log) is None


def test_100m_runs_are_one_command_with_four_targets():
    base = runs.RUNS['base100m-dw0-s1']
    ref = runs.weaver_command(base, runs.NRP)
    assert "train_100M/*.root" in ' '.join(ref) and '--num-epochs 50' in ' '.join(ref)
    assert base.samples_per_epoch * base.num_epochs == 10 * 2_560_000 * 20 == 512_000_000   # upstream train_JetClass.sh
    for group, file in (('kd100m-tkin', 'ParT_kin.pt'), ('kd100m-tkinpid', 'ParT_kinpid.pt'), ('kd100m-tfullpub', 'ParT_full.pt')):
        r = runs.RUNS[group + '-dw0.9-t1-s1']
        assert runs.baseline_of(r).id == base.id and r.resume and not r.needs_teacher and not r.extra
        cmd = runs.weaver_command(r, runs.NRP)
        assert cmd[cmd.index('teacher_ckpt') + 1] == "'%s/%s'" % (registry.MODELS, file)
        tail = lambda c, i: [x.replace(i, 'ID') for x in c[c.index('--model-prefix'):]]  # noqa: E731
        assert tail(cmd, r.id) == tail(ref, base.id)
        job = runs.manifest(r)[1]['spec']['template']['spec']['containers'][0]
        assert job['resources']['requests']['memory'] == '80Gi' and '--load-epoch' in job['args'][0]
    old = runs.manifest(runs.RUNS['kd10m-tkin-dw0.9-t1-s1'])[1]['spec']['template']['spec']['containers'][0]
    assert old['resources']['requests']['memory'] == '32Gi' and 'load-epoch' not in old['args'][0]
