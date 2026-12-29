"""The status page: states from Jobs and run folders, paired gains through the copy that counts, nothing private."""
import datetime as dt
import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location('status_page', Path(__file__).parent.parent / 'scripts' / 'status_page.py')
sp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sp)
NOW = dt.datetime(2026, 12, 29, 12, 0, tzinfo=dt.timezone.utc)


def run(rid, group, baseline=None, copy_of='', counts='same', seed=1):
    return {'id': rid, 'group': group, 'note': 'note of ' + group, 'epochs': 20, 'seed': seed, 'copy_of': copy_of,
            'counts': rid if counts == 'same' else counts, 'job': 'zz-kd4dt-' + rid, 'baseline': baseline}


def folder(vol, rid, acc=None, epochs=0, age_min=0):
    d = vol / 'zz-kd4dt' / 'runs' / rid
    d.mkdir(parents=True)
    if acc is not None:
        (d / 'metrics.json').write_text(json.dumps({'n': 5000000, 'accuracy': acc, 'auc': 0.96}))
    lines = ''.join('INFO: Epoch #%d training\nINFO: \x1b[1mEpoch #%d: Current validation metric: 0.7%d (best: 0.75)\x1b[0m\n'
                    % (i, i, i) for i in range(epochs))
    (d / 'weaver.log').write_text(lines)
    (d / 'train.log').write_text('x')
    import os
    t = dt.datetime.now().timestamp() - 60 * age_min
    os.utime(d / 'train.log', (t, t))


def job(name, phase=None, failed=False, secret='/kd4dt-vol/secret-path node-17.example.org'):
    st = {'conditions': [{'type': 'Failed', 'status': 'True', 'reason': 'BackoffLimitExceeded'}]} if failed else {}
    pods = []
    if phase:
        pod = {'metadata': {'name': name + '-x', 'labels': {'job-name': name, 'app': 'zz-kd4dt'},
                            'creationTimestamp': '2026-12-28T20:00:00Z'},
               'spec': {'containers': [{'args': [secret], 'resources': {'requests': {sp.A100: '1'}}}]},
               'status': {'phase': phase, 'startTime': '2026-12-29T10:00:00Z'}}
        if phase == 'Pending':
            pod['status']['conditions'] = [{'type': 'PodScheduled', 'status': 'False',
                                            'message': '0/5 nodes: 3 Insufficient nvidia.com/a100 on ' + secret}]
        pods.append(pod)
    return {'metadata': {'name': name}, 'status': st}, pods


def build(tmp_path):
    runs = [run('base-s1', 'base', counts='base-s1-a100'), run('base-s1-a100', 'base', copy_of='base-s1', counts='base-s1-a100'),
            run('kd-s1', 'kd', baseline='base-s1'), run('kd-s2', 'kd', baseline='base-s2', seed=2), run('base-s2', 'base', seed=2),
            run('kd-s3', 'kd', baseline='base-s3', seed=3), run('never', 'kd'), run('dead', 'kd'), run('stuck', 'kd')]
    folder(tmp_path, 'base-s1', epochs=3)                 # interrupted original, its copy counts
    folder(tmp_path, 'base-s1-a100', acc=0.71)
    folder(tmp_path, 'kd-s1', acc=0.7325)
    folder(tmp_path, 'base-s2', acc=0.72)
    folder(tmp_path, 'kd-s2', epochs=5)
    folder(tmp_path, 'stuck', epochs=1, age_min=90)
    jobs, pods = zip(job('zz-kd4dt-kd-s2', 'Running'), job('zz-kd4dt-kd-s3', 'Pending'), job('zz-kd4dt-dead', failed=True),
                     job('zz-kd4dt-stuck', 'Running'))
    cluster = {'jobs': list(jobs), 'pods': [p for ps in pods for p in ps]}
    return runs, cluster, sp.collect(runs, cluster, tmp_path)


def test_states_and_paired_gain_through_the_copy_that_counts(tmp_path):
    runs, cluster, rows = build(tmp_path)
    by = {r['id']: r for r in rows}
    assert by['never']['state'] == 'not launched'                      # no Job and no folder
    assert {k: by[k]['state'] for k in ('kd-s1', 'kd-s2', 'kd-s3', 'dead', 'base-s1')} == \
        {'kd-s1': 'finished', 'kd-s2': 'running', 'kd-s3': 'pending', 'dead': 'failed', 'base-s1': 'stopped'}
    assert abs(by['kd-s1']['gain'] - 2.25) < 1e-9                       # 73.25% minus the copy's 71%
    assert by['base-s1']['superseded'] and by['kd-s2']['gain'] is None
    assert by['kd-s2']['epoch'] == 4 and by['kd-s2']['val'] == 0.74
    g = {x['group']: x for x in sp.groups(rows)}
    assert (g['kd']['n_done'], g['kd']['n'], g['kd']['positive']) == (1, 6, 1)   # registered runs without results count
    assert (g['base']['n_done'], g['base']['n']) == (2, 2)              # the copy is not a second run


def test_copy_counts_when_the_original_was_never_launched_and_bad_files_do_not_stop_the_page(tmp_path):
    runs = [run('b', 'base', counts='b-a100'), run('b-a100', 'base', copy_of='b', counts='b-a100'), run('k', 'kd', baseline='b'),
            run('k2', 'kd', baseline='b', seed=2), run('k3', 'kd', baseline='b', seed=3)]
    folder(tmp_path, 'b-a100', acc=0.70)
    folder(tmp_path, 'k', acc=0.71)
    for rid, bad in (('k2', '[]'), ('k3', '{"accuracy": 1e999}')):
        folder(tmp_path, rid)
        (tmp_path / 'zz-kd4dt' / 'runs' / rid / 'metrics.json').write_text(bad)
    rows = sp.collect(runs, {'jobs': [], 'pods': []}, tmp_path)
    by = {r['id']: r for r in rows}
    assert abs(by['k']['gain'] - 1.0) < 1e-9 and by['k2']['accuracy'] is None and by['k3']['accuracy'] is None
    g = {x['group']: x for x in sp.groups(rows)}
    assert (g['kd']['n_done'], g['kd']['n']) == (1, 3)
    text = sp.render(rows, None, NOW)
    assert 'not a result yet' in text and 'Still without a result: k2 (stopped), k3 (stopped).' in text
    assert '<b>0</b><span>registered, not launched' in text             # `b` itself never ran, its copy counts


def test_only_reason_codes_reach_the_page():
    pod = {'status': {'containerStatuses': [{'state': {'waiting': {'reason': 'pull failed for registry.example/secret'}}}]}}
    assert sp.pod_reason(pod) == 'waiting'
    pod['status']['containerStatuses'][0]['state']['waiting']['reason'] = 'PrivateHostname'
    assert sp.pod_reason(pod) == 'waiting'
    pod['status']['containerStatuses'][0]['state']['waiting']['reason'] = 'ImagePullBackOff'
    assert sp.pod_reason(pod) == 'ImagePullBackOff'


def test_page_flags_problems_and_shows_nothing_private(tmp_path):
    runs, cluster, rows = build(tmp_path)
    text = sp.render(rows, sp.a100_summary([{'status': {'hard': {'requests.' + sp.A100: '26'},
                                                         'used': {'requests.' + sp.A100: '3'}}}],
                                           cluster['pods'] + [{'metadata': {'name': 'other-job-1'}, 'status': {'phase': 'Running'},
                                                               'spec': {'containers': [{'resources': {'requests': {sp.A100: 2}}}]}}]),
                     NOW)
    attn = text[text.index('Needs attention'):text.index('Runs in progress')]
    assert 'dead' in attn and 'stuck' in attn and 'has not changed for 90 min' in attn
    assert 'kd-s3' in attn and 'no free A100' in text                   # pending since 20:00 the day before
    assert 'secret-path' not in text and 'example.org' not in text
    assert 'not a result yet' in text and '+2.250 pp' in text and '73.250%' in text
    assert 'other-*' in text and 'kd4dt (this page)' in text and '3 / 26' in text
    assert '>base-s1<' not in text.split('Results')[0]                  # the superseded copy has no line


def test_export_lists_every_registered_run_with_its_job_name():
    out = {r['id']: r for r in sp.export()}
    assert out['kd10m-tkin-dw0.9-t1-s1']['job'] == 'zz-kd4dt-kd10m-tkin-dw0p9-t1-s1'
    assert out['kd10m-tkin-dw0.9-t1-s1']['baseline'] == 'sanity-dw0-s1'
    assert out['kd10m-tkin-dw0.9-t1-s2']['baseline'] == 'base10m-dw0-s2' and out['base10m-dw0-s2']['baseline'] is None
