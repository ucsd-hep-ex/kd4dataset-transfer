#!/usr/bin/env python3
"""Status page for the kd4dt runs on NRP: one self-contained HTML file, rewritten every few minutes.

    # once, and after every change of the registry: the list of runs the page knows about
    uv run python scripts/status_page.py export --out /tmp/runs.json
    # in the cluster (kube/status.yaml: CronJob every 5 minutes, read-only service account)
    python status_page.py render --source incluster --volume /kd4dt-vol --runs /app/runs.json
    # locally, for a preview (needs kubectl; run columns stay empty without the volume)
    uv run python scripts/status_page.py render --source kubectl --volume /nonexistent --runs /tmp/runs.json --out /tmp/s.html

The page is written to <volume>/zz-kd4dt/status/index.html and served at
https://kd4dt-vol.nrp-nautilus.io/zz-kd4dt/status/ . `render` uses the standard library only. The page is public:
it shows run ids, states, counts, scheduling reasons and metrics, never commands, environment or node names. Pods of
other projects appear only as a number of A100s per name prefix (or display name, see --names).

A run's state comes from its Job while Kubernetes still has it (Jobs are deleted a day after they finish) and from
its folder on the volume otherwise. Results are test accuracy from metrics.json; a gain is a run minus
`runs.baseline_of(run)`, as everywhere else in this repository. A group whose runs have not all finished is marked
as such: its mean is not a result (see results/prereg/ for the rules).
"""
import argparse
import datetime as dt
import html
import json
import os
import re
import ssl
import subprocess
import sys
import urllib.request
from pathlib import Path

SELECTOR = 'app=zz-kd4dt'
A100 = 'nvidia.com/a100'
SA_DIR = Path('/var/run/secrets/kubernetes.io/serviceaccount')
STALL_MIN = 60              # a running pod whose train.log has not moved for this long needs attention
PENDING_H = 12              # waiting for a GPU is normal here; mention it only after this long
VAL_LINE = re.compile(r'Epoch #(\d+): Current validation metric: ([0-9.]+) \(best: ([0-9.]+)\)')
TRAIN_LINE = re.compile(r'Epoch #(\d+) training')


# ---------------------------------------------------------------------------------------------------------------
# export (local, imports the registry)
# ---------------------------------------------------------------------------------------------------------------
def export():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from kd4dataset_transfer import registry, runs  # noqa: F401  (registry fills runs.RUNS)
    out = []
    for run in runs.RUNS.values():
        base = None if run.dataset != 'jetclass' else runs.baseline_of(run)
        out.append({'id': run.id, 'group': run.group, 'note': run.note, 'epochs': run.num_epochs,
                    'seed': runs.option(run, 'seed'), 'copy_of': run.copy_of,
                    # the id whose metrics count for this run or its copies (runs.CHOSEN); None = not decided
                    'counts': runs.chosen(run.id),
                    'job': 'zz-kd4dt-%s' % run.id.lower().replace('_', '-').replace('.', 'p'),
                    'baseline': base.id if base is not None and base.id != (run.copy_of or run.id) else None})
    return out


# ---------------------------------------------------------------------------------------------------------------
# cluster
# ---------------------------------------------------------------------------------------------------------------
def fetch(source, namespace):
    """Jobs and pods of this project, plus (if the role allows) the quota and all pods for the A100 table."""
    def optional(fn, *args):
        try:
            return fn(*args)
        except Exception as ex:  # noqa: BLE001  (the rest of the page must still render)
            print('could not read %s: %s' % (args[0], ex))
            return None

    if source == 'kubectl':
        def get(kind, selector=SELECTOR):
            cmd = ['kubectl', 'get', kind, '-o', 'json'] + (['-l', selector] if selector else []) + \
                  (['-n', namespace] if namespace else [])
            return json.loads(subprocess.check_output(cmd, timeout=120))['items']
        return {'jobs': get('jobs'), 'pods': get('pods'),
                'quotas': optional(get, 'resourcequotas', None), 'all_pods': optional(get, 'pods', None)}
    ns = namespace or (SA_DIR / 'namespace').read_text().strip()
    host = 'https://%s:%s' % (os.environ['KUBERNETES_SERVICE_HOST'], os.environ.get('KUBERNETES_SERVICE_PORT', '443'))
    ctx = ssl.create_default_context(cafile=str(SA_DIR / 'ca.crt'))
    token = (SA_DIR / 'token').read_text().strip()

    def get(path, selector=SELECTOR):
        req = urllib.request.Request(host + path + ('?labelSelector=' + selector if selector else ''),
                                     headers={'Authorization': 'Bearer ' + token})
        with urllib.request.urlopen(req, context=ctx, timeout=60) as r:
            return json.load(r)['items']
    return {'jobs': get('/apis/batch/v1/namespaces/%s/jobs' % ns), 'pods': get('/api/v1/namespaces/%s/pods' % ns),
            'quotas': optional(get, '/api/v1/namespaces/%s/resourcequotas' % ns, None),
            'all_pods': optional(get, '/api/v1/namespaces/%s/pods' % ns, None)}


def _ts(s):
    return dt.datetime.fromisoformat(s.replace('Z', '+00:00')) if s else None


REASONS = {'ImagePullBackOff', 'ErrImagePull', 'CrashLoopBackOff', 'CreateContainerConfigError', 'CreateContainerError',
           'InvalidImageName', 'OOMKilled', 'Error', 'Evicted', 'ContainerCannotRun', 'DeadlineExceeded',
           'BackoffLimitExceeded', 'PodFailurePolicy', 'StartError', 'Completed'}


def _code(s):
    """A Kubernetes reason code (one CamelCase word such as ImagePullBackOff) or ''. Free text from the cluster
    never reaches the page."""
    return s if s in REASONS else ''


def pod_reason(pod):
    """Why a pod is not running happily, in a few words, without node names."""
    st = pod.get('status', {})
    for c in st.get('containerStatuses', []) or []:
        w = (c.get('state') or {}).get('waiting')
        if w and w.get('reason') not in (None, 'ContainerCreating', 'PodInitializing'):
            return _code(w['reason']) or 'waiting'
        t = (c.get('state') or {}).get('terminated')
        if t and t.get('exitCode', 0) != 0:
            return '%s (exit %d)' % (_code(t.get('reason')) or 'Error', int(t.get('exitCode')))
    if st.get('phase') == 'Pending':
        for cond in st.get('conditions', []) or []:
            if cond.get('type') == 'PodScheduled' and cond.get('status') == 'False':
                msg = cond.get('message', '')
                for res, text in ((A100, 'no free A100'), ('nvidia.com/', 'no free GPU of the requested type'),
                                  ('quota', 'namespace quota reached')):
                    if res in msg:
                        return text
                return 'unschedulable'
    return None


def job_state(job, pods):
    """{'state', 'reason', 'failed_pods', 'pending_since', 'start', 'end'} of one Job."""
    md, st = job['metadata'], job.get('status', {})
    mine = [p for p in pods if (p['metadata'].get('labels') or {}).get('job-name') == md['name']]
    phases = [p.get('status', {}).get('phase') for p in mine]
    conds = {c['type']: c for c in st.get('conditions', []) or [] if c.get('status') == 'True'}
    if 'Failed' in conds:
        state = 'failed'
    elif 'Complete' in conds or 'SuccessCriteriaMet' in conds:
        state = 'finished'
    elif 'Running' in phases:
        state = 'running'
    else:
        state = 'pending'
    reasons = sorted({r for r in (pod_reason(p) for p in mine) if r})
    if 'Failed' in conds:
        reasons.insert(0, _code(conds['Failed'].get('reason')))
    pending = [p['metadata']['creationTimestamp'] for p in mine if p.get('status', {}).get('phase') == 'Pending']
    running = [p.get('status', {}).get('startTime') for p in mine if p.get('status', {}).get('phase') == 'Running']
    return {'state': state, 'reason': '; '.join([r for r in reasons if r][:2]), 'failed_pods': st.get('failed', 0) or 0,
            'pending_since': min(pending) if pending else None,
            'start': min(filter(None, running), default=None) or st.get('startTime'), 'end': st.get('completionTime')}


def a100_summary(quotas, all_pods, names=None):
    """Namespace A100 quota and the A100s requested per group of pods (waiting pods count against the quota too).
    Groups: this project's pods as 'kd4dt'; every other pod by the longest matching prefix in `names`
    ({name prefix: display name}), else by the first part of its name. Only counts leave this function."""
    if quotas is None or all_pods is None:
        return None
    hard = used = None
    for q in quotas:
        st = q.get('status') or {}
        if 'requests.' + A100 in (st.get('hard') or {}):
            hard, used = int(st['hard']['requests.' + A100]), int((st.get('used') or {}).get('requests.' + A100, 0))
    names, groups = names or {}, {}
    for p in all_pods:
        phase = (p.get('status') or {}).get('phase')
        n = sum(int(((c.get('resources') or {}).get('requests') or {}).get(A100, 0) or 0)
                for c in p['spec'].get('containers', []))
        if phase not in ('Running', 'Pending') or not n:
            continue
        md = p['metadata']
        if (md.get('labels') or {}).get('app') == 'zz-kd4dt':
            who = 'kd4dt (this page)'
        else:
            match = max((k for k in names if md['name'].startswith(k)), key=len, default=None)
            who = names[match] if match else md['name'].split('-')[0] + '-*'
        g = groups.setdefault(who, {'running': 0, 'pending': 0})
        g['running' if phase == 'Running' else 'pending'] += n
    rows = [dict(who=w, **g) for w, g in sorted(groups.items(), key=lambda t: -(t[1]['running'] + t[1]['pending']))]
    return {'hard': hard, 'used': used, 'groups': rows}


# ---------------------------------------------------------------------------------------------------------------
# volume
# ---------------------------------------------------------------------------------------------------------------
def _num(x):
    ok = isinstance(x, (int, float)) and not isinstance(x, bool) and x == x and abs(x) != float('inf')
    return float(x) if ok else None


def _tail(path, n=2_000_000):
    with open(path, 'rb') as f:
        f.seek(0, 2)
        f.seek(max(0, f.tell() - n))
        return f.read().decode('utf-8', 'replace')


def read_run(folder):
    """What a run's folder says: {'exists', 'accuracy', 'auc', 'n', 'finished_at', 'epoch', 'val', 'best_val',
    'log_age_min', 'attempts'}; missing pieces are None. Never raises on a half-written folder."""
    out = {'exists': folder.is_dir(), 'accuracy': None, 'auc': None, 'n': None, 'finished_at': None, 'epoch': None,
           'val': None, 'best_val': None, 'log_age_min': None, 'attempts': None}
    if not out['exists']:
        return out
    try:
        m = json.loads(_tail(folder / 'metrics.json', 100_000))
        if isinstance(m, dict) and _num(m.get('accuracy')) is not None and 0 <= m['accuracy'] <= 1:
            out.update(accuracy=_num(m['accuracy']), auc=_num(m.get('auc')), n=_num(m.get('n')),
                       finished_at=(folder / 'metrics.json').stat().st_mtime)
    except (OSError, ValueError):
        pass
    try:
        text = _tail(folder / 'weaver.log')
        vals, starts = VAL_LINE.findall(text), TRAIN_LINE.findall(text)
        if vals:
            out.update(val=float(vals[-1][1]), best_val=float(vals[-1][2]))
        if starts:
            out['epoch'] = int(starts[-1])
        elif vals:
            out['epoch'] = int(vals[-1][0])
    except OSError:
        pass
    try:
        out['log_age_min'] = (dt.datetime.now().timestamp() - (folder / 'train.log').stat().st_mtime) / 60
    except OSError:
        pass
    try:
        out['attempts'] = sum(1 for line in _tail(folder / 'resumes.log', 100_000).splitlines() if line.strip())
    except OSError:
        pass
    return out


# ---------------------------------------------------------------------------------------------------------------
# putting it together
# ---------------------------------------------------------------------------------------------------------------
def collect(runs, cluster, volume):
    """One row per registered run; a run without a Job and without a folder has state 'not launched'."""
    jobs = {j['metadata']['name']: j for j in cluster['jobs']}
    rows = []
    for run in runs:
        try:
            disk = read_run(Path(volume) / 'zz-kd4dt' / 'runs' / run['id'])
        except Exception as ex:  # noqa: BLE001  (one unreadable folder must not stop the page)
            print('could not read %s: %s' % (run['id'], ex))
            disk = dict(read_run(Path('/nonexistent')), exists=True)      # shown as stopped or by its Job
        job = job_state(jobs[run['job']], cluster['pods']) if run['job'] in jobs else None
        if job is None and not disk['exists']:
            state = 'not launched'
        elif disk['accuracy'] is not None:
            state = 'finished'
        elif job is not None:
            state = job['state'] if job['state'] != 'finished' else 'no metrics'
        else:
            state = 'stopped'               # a folder without metrics and without a Job
        rows.append(dict(run, **disk, state=state, job_info=job))
    by_id = {r['id']: r for r in rows}

    def counted(run_id):
        """The row whose metrics count for `run_id`: itself, or the recorded choice among its copies."""
        r = by_id.get(run_id)
        return by_id.get(r['counts']) if r is not None and r['counts'] else None

    for r in rows:
        src, base = counted(r['id']), counted(r['baseline']) if r['baseline'] else None
        r['res'] = src if src is not None and src['accuracy'] is not None else None
        r['base_acc'] = base['accuracy'] if base else None
        r['gain'] = (r['res']['accuracy'] - base['accuracy']) * 100 \
            if r['res'] and base and base['accuracy'] is not None else None
        # an interrupted copy is not worth a line once the copy that counts has its metrics
        r['superseded'] = r['state'] == 'stopped' and r['res'] is not None
    return rows


def attention(rows, now):
    out = []
    for r in rows:
        j = r['job_info'] or {}
        if r['state'] == 'failed':
            out.append('<b>%s</b>: failed. %s' % (html.escape(r['id']), html.escape(j.get('reason', ''))))
        elif r['state'] == 'no metrics':
            out.append('<b>%s</b>: the Job finished but wrote no metrics.json.' % html.escape(r['id']))
        elif r['state'] == 'running' and r['log_age_min'] is not None and r['log_age_min'] > STALL_MIN:
            out.append('<b>%s</b>: running, but train.log has not changed for %d min.'
                       % (html.escape(r['id']), r['log_age_min']))
        elif r['state'] == 'pending' and j.get('pending_since') and \
                (now - _ts(j['pending_since'])).total_seconds() > PENDING_H * 3600:
            out.append('<b>%s</b>: waiting for %s. %s' % (html.escape(r['id']), _dur(j['pending_since'], None, now),
                                                         html.escape(j.get('reason', ''))))
        elif r['state'] != 'failed' and j.get('failed_pods'):
            out.append('<b>%s</b>: %d failed attempt(s) so far.' % (html.escape(r['id']), j['failed_pods']))
    return out


def groups(rows):
    """Per group, in order of the latest result: its runs with metrics and the paired summary."""
    out = {}
    for r in rows:
        if r['copy_of'] or r['group'] == 'smoke':
            continue
        g = out.setdefault(r['group'], {'group': r['group'], 'runs': [], 'latest': 0})
        g['runs'].append(r)
        g['latest'] = max(g['latest'], (r['res'] or {}).get('finished_at') or 0)
    res = []
    for g in out.values():
        done = [r for r in g['runs'] if r['res']]
        if not done:
            continue
        gains = [r['gain'] for r in done if r['gain'] is not None]
        paired = [r for r in done if r['baseline']] or done       # a group may hold its own baselines
        g.update(n_done=len(done), n=len(g['runs']), gains=gains, n_paired=len(paired),
                 mean_acc=100 * sum(r['res']['accuracy'] for r in paired) / len(paired),
                 mean_gain=sum(gains) / len(gains) if gains else None, positive=sum(1 for x in gains if x > 0))
        res.append(g)
    return sorted(res, key=lambda g: -g['latest'])


# ---------------------------------------------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------------------------------------------
CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1b;--mute:#6b6b66;--line:#e4e3df;--card:#fff;
--ok:#1f7a4d;--okb:#e3f3ea;--run:#1d5fa8;--runb:#e4eefa;--pend:#8a6100;--pendb:#fbf0d6;
--bad:#b3261e;--badb:#fbe4e2;--gone:#6b6b66;--goneb:#efeeeb}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe7;--mute:#9b9a94;--line:#2e2d2a;--card:#1e1e1c;
--okb:#173726;--ok:#7fd3a4;--runb:#172a40;--run:#8ab8ee;--pendb:#3a2e10;--pend:#e8c16a;--badb:#41201d;--bad:#f0a39c;
--goneb:#2a2a27;--gone:#9b9a94}}
*{box-sizing:border-box}body{margin:0;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;background:var(--bg);color:var(--fg)}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}h1{font-size:22px;margin:0 0 2px}
h2{font-size:16px;margin:30px 0 10px}h3{font-size:14px;margin:22px 0 6px}.sub{color:var(--mute);margin:0 0 18px}
.strip{display:flex;gap:10px;flex-wrap:wrap}.stat{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:110px}
.stat b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.stat span{color:var(--mute);font-size:12px}
.wrap{overflow-x:auto}table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}
th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:12px;color:var(--mute);font-weight:600}tr:last-child td{border-bottom:0}
td.num,th.num{font-variant-numeric:tabular-nums;white-space:nowrap;text-align:right}.mono{font-family:ui-monospace,Menlo,monospace;font-size:12px}
.chip{display:inline-block;padding:1px 8px;border-radius:99px;font-size:12px;font-weight:600;white-space:nowrap}
.finished{background:var(--okb);color:var(--ok)}.running{background:var(--runb);color:var(--run)}
.pending{background:var(--pendb);color:var(--pend)}.failed,.no{background:var(--badb);color:var(--bad)}
.stopped,.partial{background:var(--goneb);color:var(--gone)}
.bar{height:6px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:4px;min-width:90px}
.bar i{display:block;height:100%;background:var(--run)}.reason{color:var(--mute);font-size:12px;margin-top:3px}
.attn{background:var(--card);border:1px solid var(--line);border-left:4px solid var(--bad);border-radius:8px;padding:10px 14px;margin:6px 0}
a{color:var(--run)}details summary{cursor:pointer;color:var(--mute);margin:8px 0}footer{color:var(--mute);font-size:12px;margin-top:30px}
"""


def _dur(a, b, now):
    ta, tb = _ts(a), _ts(b) or now
    if not ta:
        return ''
    s = int((tb - ta).total_seconds())
    return '%d min' % (s // 60) if s < 3600 else '%.1f h' % (s / 3600)


def _pct(x, digits=3):
    return '' if x is None else '%.*f%%' % (digits, 100 * x)


def _pp(x):
    return '' if x is None else '%+.3f pp' % x


def render(rows, a100, now):
    e = html.escape
    live = [r for r in rows if r['state'] in ('running', 'pending', 'failed', 'no metrics', 'stopped')
            and not r['superseded']]
    order = {'failed': 0, 'no metrics': 1, 'running': 2, 'pending': 3, 'stopped': 4}
    live.sort(key=lambda r: (order[r['state']], r['id']))
    counts = {s: sum(1 for r in rows if r['state'] == s) for s in ('running', 'pending', 'failed', 'finished')}
    unlaunched = sum(1 for r in rows if r['state'] == 'not launched' and not r['copy_of'] and not r['res'])

    def link(r):
        return "<a class='mono' href='../runs/%s/'>%s</a>" % (e(r['id']), e(r['id']))

    def live_row(r):
        j = r['job_info'] or {}
        prog = ''
        if r['epoch'] is not None:
            done = min(r['epoch'] + (1 if r['state'] != 'running' else 0), r['epochs'])
            prog = 'epoch %d of %d' % (min(r['epoch'] + 1, r['epochs']), r['epochs'])
            if r['val'] is not None:
                prog += "<div class='reason'>validation %s (best %s)</div>" % (_pct(r['val'], 2), _pct(r['best_val'], 2))
            prog += "<div class='bar'><i style='width:%d%%'></i></div>" % (100 * done / max(r['epochs'], 1))
        when = _dur(j.get('pending_since'), None, now) if r['state'] == 'pending' else _dur(j.get('start'), j.get('end'), now)
        extra = []
        if r['attempts'] and r['attempts'] > 1:
            extra.append('%d attempts' % r['attempts'])
        if j.get('failed_pods'):
            extra.append('%d failed pods' % j['failed_pods'])
        if r['state'] == 'stopped':
            extra.append('no Job in the cluster and no metrics')
        reason = ' · '.join(filter(None, [j.get('reason', '')] + extra))
        chip = r['state'].split()[0]
        return ("<tr><td><span class='chip %s'>%s</span></td><td>%s<div class='reason'>%s</div></td><td>%s</td>"
                "<td>%s</td><td class='num'>%s</td></tr>"
                % (chip, e(r['state']), link(r), e(reason), e(r['group']), prog, e(when)))

    def group_block(g):
        if g['n_done'] < g['n']:
            status = "<span class='chip partial'>%d of %d runs finished: not a result yet</span>" % (g['n_done'], g['n'])
        else:
            status = "<span class='chip finished'>all %d runs finished</span>" % g['n']
        summary = 'mean test accuracy %.3f%% (%d runs%s)' % (
            g['mean_acc'], g['n_paired'], ' with a teacher or other target change' if g['gains'] else '')
        if g['gains']:
            summary += ' · mean gain over the paired baseline %s · %d of %d positive' % (
                _pp(g['mean_gain']), g['positive'], len(g['gains']))
        body = ''.join(
            "<tr><td>%s</td><td class='num'>%s</td><td class='num'>%s</td><td class='num'>%s</td><td class='num'>%s</td>"
            "<td class='num'>%s</td></tr>" % (link(r['res']), e(str(r['seed'] if r['seed'] is not None else '')),
                                             _pct(r['res']['accuracy']), _pct(r['base_acc']), _pp(r['gain']),
                                             '' if r['res']['auc'] is None else '%.4f' % r['res']['auc'])
            for r in sorted(g['runs'], key=lambda r: r['id']) if r['res'])
        note = next((r['note'] for r in g['runs'] if r['note']), '')
        missing = ['%s (%s)' % (r['id'], r['state']) for r in sorted(g['runs'], key=lambda r: r['id']) if not r['res']]
        if missing:
            note += ' Still without a result: ' + ', '.join(missing) + '.'
        return ("<h3 class='mono' id='g-%s'>%s</h3><p class='sub' style='margin:0 0 8px'>%s %s<br>%s</p><div class='wrap'><table>"
                "<tr><th>Run</th><th class='num'>Seed</th><th class='num'>Test accuracy</th>"
                "<th class='num'>Paired baseline</th><th class='num'>Gain</th><th class='num'>AUC</th></tr>%s</table></div>"
                % (e(g['group']), e(g['group']), status, e(summary), e(note), body))

    a100_html = ''
    if a100:
        tot_r, tot_p = sum(g['running'] for g in a100['groups']), sum(g['pending'] for g in a100['groups'])
        tiles = ''
        if a100.get('hard') is not None:
            tiles = ("<div class='strip'><div class='stat'><b>%d / %d</b><span>A100s requested of the namespace quota"
                     "</span></div><div class='stat'><b>%d</b><span>left to request</span></div><div class='stat'>"
                     "<b>%d</b><span>running</span></div><div class='stat'><b>%d</b><span>waiting for a free A100</span>"
                     "</div></div>" % (a100['used'], a100['hard'], a100['hard'] - a100['used'], tot_r, tot_p))
        body = ''.join("<tr><td>%s</td><td class='num'>%d</td><td class='num'>%d</td><td class='num'>%d</td></tr>"
                       % (e(g['who']), g['running'], g['pending'], g['running'] + g['pending']) for g in a100['groups'])
        a100_html = ("<h2>A100 quota</h2>%s<p class='sub' style='margin:10px 0 8px'>The quota counts waiting pods as well "
                     "as running ones. All projects in the namespace are included.</p><div class='wrap'>"
                     "<table style='max-width:620px'><tr><th>Who</th><th class='num'>Running</th><th class='num'>Waiting"
                     "</th><th class='num'>Total</th></tr>%s</table></div>"
                     % (tiles, body or '<tr><td colspan=4>No A100 requests.</td></tr>'))
    attn = attention(rows, now)
    gs = groups(rows)
    overview = ''.join(
        "<tr><td><a class='mono' href='#g-%s'>%s</a><div class='reason'>%s</div></td><td class='num'>%d of %d</td>"
        "<td class='num'>%.3f%%</td><td class='num'>%s</td><td class='num'>%s</td><td>%s</td></tr>"
        % (e(g['group']), e(g['group']), e(next((r['note'] for r in g['runs'] if r['note']), '')), g['n_done'], g['n'],
           g['mean_acc'], _pp(g['mean_gain']), '%d of %d' % (g['positive'], len(g['gains'])) if g['gains'] else '',
           "<span class='chip finished'>complete</span>" if g['n_done'] == g['n']
           else "<span class='chip partial'>not a result yet</span>") for g in gs)
    live_head = ("<tr><th>State</th><th>Run</th><th>Group</th><th>Progress</th><th class='num'>Running or waiting for"
                 "</th></tr>")
    return """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><meta http-equiv="refresh" content="120">
<title>kd4dt runs</title><style>%s</style></head><body><main>
<h1>kd4dt runs on NRP</h1><p class="sub">Knowledge distillation into a kinematics-only ParT on JetClass · namespace
cms-ml · updated %s · refreshes every 2 minutes · <a href="../runs/">run folders</a></p>
<div class="strip"><div class="stat"><b>%d</b><span>running</span></div>
<div class="stat"><b>%d</b><span>waiting for a GPU</span></div>
<div class="stat"><b>%d</b><span>failed</span></div>
<div class="stat"><b>%d</b><span>finished with metrics</span></div>
<div class="stat"><b>%d</b><span>registered, not launched</span></div></div>
<h2>Needs attention</h2>%s
<h2>Runs in progress</h2><div class="wrap"><table>%s%s</table></div>
%s
<h2>Results</h2><p class="sub">Test accuracy on 5M JetClass test jets unless the group says otherwise. A gain is the
run minus its paired baseline (same seed, data and training budget, no teacher). Newest groups first.</p>
<div class="wrap"><table><tr><th>Group</th><th class="num">Runs finished</th><th class="num">Mean test accuracy</th>
<th class="num">Mean gain</th><th class="num">Seeds with a gain</th><th>Status</th></tr>%s</table></div>
<h2>Results by run</h2>%s
<footer>Generated by scripts/status_page.py from the Jobs labelled app=zz-kd4dt and the run folders on the volume.
Accuracies come from each run's metrics.json. Decision rules and findings are in the repository
(results/prereg/, results/findings.md).</footer>
</main></body></html>""" % (
        CSS, now.strftime('%Y-%m-%d %H:%M UTC'), counts['running'], counts['pending'], counts['failed'],
        counts['finished'], unlaunched,
        ''.join("<div class='attn'>%s</div>" % a for a in attn) or "<p class='sub'>Nothing.</p>",
        live_head, ''.join(live_row(r) for r in live) or '<tr><td colspan=5>No runs in progress.</td></tr>',
        a100_html, overview or '<tr><td colspan=6>No results yet.</td></tr>', ''.join(group_block(g) for g in gs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    ex = sub.add_parser('export')
    ex.add_argument('--out', required=True)
    rd = sub.add_parser('render')
    rd.add_argument('--source', choices=['incluster', 'kubectl'], default='incluster')
    rd.add_argument('--namespace', default=None)
    rd.add_argument('--volume', default='/kd4dt-vol')
    rd.add_argument('--runs', required=True, help='JSON written by `export`')
    rd.add_argument('--out', default=None, help='default: <volume>/zz-kd4dt/status/index.html')
    rd.add_argument('--names', default='/names/names.json',
                    help='optional JSON {pod name prefix: display name} for the A100 table (kept out of the repository)')
    a = ap.parse_args(argv)
    if a.cmd == 'export':
        Path(a.out).write_text(json.dumps(export(), indent=1))
        return
    runs = json.loads(Path(a.runs).read_text())
    cluster = fetch(a.source, a.namespace)
    names = json.loads(Path(a.names).read_text()) if a.names and Path(a.names).is_file() else {}
    now = dt.datetime.now(dt.timezone.utc)
    rows = collect(runs, cluster, a.volume)
    page = render(rows, a100_summary(cluster.get('quotas'), cluster.get('all_pods'), names), now)
    out = Path(a.out) if a.out else Path(a.volume) / 'zz-kd4dt' / 'status' / 'index.html'
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name('.%s.tmp' % out.name)
    tmp.write_text(page)
    os.replace(tmp, out)
    print('wrote %s: %d runs, %d groups with results' % (out, len(rows), len(groups(rows))))


if __name__ == '__main__':
    main()
