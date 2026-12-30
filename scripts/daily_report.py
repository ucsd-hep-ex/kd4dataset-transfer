"""Daily report: state of every launched run, live progress, finished numbers, gates, GPU use, commits.

    uv run python scripts/daily_report.py --out report.html [--notes notes.md] [--hours 24]
    uv run python scripts/daily_report.py --check           # problems only, one per line; exit 1 if any

The page opens with the results (figures and tables from `scripts/report_figures.py`, which also writes them as
files for a paper), then the runs in progress, the gates, the finished runs and the commits.

Sources (read-only): `kubectl get jobs,pods -l app=zz-kd4dt` in the current context, `train.log` and
`metrics.json` of each run from the volume's web endpoint, the run registry, and `git log` of the
current branch. --notes adds a short hand-written section at the top (blank lines separate paragraphs,
lines starting with "- " become a list). Writes one self-contained HTML page.
"""
import argparse
import datetime as dt
import email.utils
import html
import json
import os
import re
import subprocess
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kd4dataset_transfer import registry, runs as R  # noqa: E402,F401

E = html.escape
A100_CAP = 24              # ceiling on THIS project's A100 pods only. It is not the real limit: the owner's rule
                           # (2026-12-27) is the cms-ml quota of 26, shared with other projects, which this script
                           # does not read. Check `kubectl get resourcequota` before submitting and keep 2 free.
                           # Was 7 from 2026-12-24, 2 before that.
PENDING_ALERT_H = 3        # a pod pending longer than this is reported by --check
STALE_LOG_MIN = 30         # a running pod whose train.log has not changed for this long is reported
LOG_TAIL_BYTES = 3_000_000  # a 10M-jet train.log is about 20 MB (1 MB per epoch) and takes a minute to download whole


def fetch(url, head=False, tail=None):
    """The file at `url` as text (its last `tail` bytes if given), or its headers; None if it cannot be read."""
    try:
        req = urllib.request.Request(url, method='HEAD' if head else 'GET')
        if tail:
            req.add_header('Range', 'bytes=-%d' % tail)
        with urllib.request.urlopen(req, timeout=30) as r:
            return (r.headers if head else r.read().decode('utf-8', 'replace'))
    except Exception:  # noqa: BLE001: a missing file is a normal state here
        return None


def kube():
    """Jobs and pods of the project, or an error string."""
    try:
        out = subprocess.run(['kubectl', 'get', 'jobs,pods', '-l', 'app=zz-kd4dt', '-o', 'json'],
                             capture_output=True, text=True, timeout=60)
        if out.returncode:
            return None, out.stderr.strip()[-300:]
        return json.loads(out.stdout)['items'], ''
    except Exception as ex:  # noqa: BLE001
        return None, str(ex)


def ts(s):
    return dt.datetime.fromisoformat(s.replace('Z', '+00:00')) if s else None


def job_states(items, now):
    """run id -> state dict, from Kubernetes objects (finished jobs disappear after a day)."""
    by_job = {}
    for it in items or []:
        if it['kind'] == 'Job':
            st = it['status']
            state = ('done' if st.get('succeeded') else 'failed' if any(
                c['type'] == 'Failed' and c['status'] == 'True' for c in st.get('conditions', [])) else 'active')
            by_job[it['metadata']['name']] = {'state': state, 'failed_attempts': st.get('failed', 0), 'pods': []}
    for it in items or []:
        if it['kind'] == 'Pod':
            job = it['metadata'].get('labels', {}).get('job-name')
            if job in by_job:
                res = it['spec']['containers'][0].get('resources', {}).get('requests', {})
                gpu = 'A100' if 'nvidia.com/a100' in res else 'GPU' if 'nvidia.com/gpu' in res else 'CPU'
                cond = {c['type']: c for c in it['status'].get('conditions', [])}
                by_job[job]['pods'].append({
                    'phase': it['status']['phase'], 'gpu': gpu, 'node': it['spec'].get('nodeName', ''),
                    'created': ts(it['metadata']['creationTimestamp']),
                    'why': cond.get('PodScheduled', {}).get('message', '') if it['status']['phase'] == 'Pending' else ''})
    out = {}
    for r in R.RUNS.values():
        name = 'zz-kd4dt-%s' % r.id.lower().replace('_', '-').replace('.', 'p')
        if name in by_job:
            j = by_job[name]
            pod = max(j['pods'], key=lambda p: p['created']) if j['pods'] else None
            if j['state'] == 'active' and pod:
                j['state'] = 'queued' if pod['phase'] == 'Pending' else 'running'
            j['pod'] = pod
            out[r.id] = j
    return out


def parse_log(text, run):
    """Progress, speed and the last validation metric from a train.log, or from its last part: everything here
    is read from the latest lines (the epoch count from the epoch number, not from the number of lines)."""
    t = re.sub(r'\x1b\[[0-9;]*m', '', text).replace('\r', '\n')
    lines = t.split('\n')
    train_speed = [float(m.group(1)) for i, l in enumerate(lines) if (m := re.search(r'avg\. speed ([\d.]+) entries/s', l))
                   and i + 1 < len(lines) and 'Train AvgLoss' in lines[i + 1]]
    vals = re.findall(r'Epoch #(\d+): Current validation metric: ([\d.]+) \(best: ([\d.]+)\)', t)
    kd = re.findall(r'KD step \d+: CE=[\d.]+ KD=([\d.]+) teacher_acc=([\d.]+)', t)
    test = re.findall(r'Test metric ([\d.]+)', t)
    return {
        'epochs_done': int(vals[-1][0]) + 1 if vals else 0, 'epochs': run.num_epochs, 'speed': train_speed[-1] if train_speed else None,
        'val': float(vals[-1][1]) if vals else None, 'best_val': float(vals[-1][2]) if vals else None,
        'teacher_acc': float(kd[-1][1]) if kd else None, 'kd': float(kd[-1][0]) if kd else None,
        'test': float(test[-1]) if test else None, 'nan': bool(re.search(r'\bnan\b', t, re.I)),
        'error': next((l.strip()[:200] for l in lines if re.match(r'\w*(Error|Exception):', l.strip())), ''),
    }


def collect(now):
    items, kerr = kube()
    jobs = job_states(items, now)
    listing = fetch(R.RESULTS_URL + '/') or ''
    on_volume = set(re.findall(r'href="([^"/?][^"]*)/"', listing))
    rows = []
    for r in R.RUNS.values():
        if r.id not in on_volume and r.id not in jobs:
            continue
        log = fetch('%s/%s/train.log' % (R.RESULTS_URL, r.id), tail=LOG_TAIL_BYTES)
        if log is None:      # a server that refuses the range (for example 416 on a short file): read the whole file
            log = fetch('%s/%s/train.log' % (R.RESULTS_URL, r.id))
        hdr = fetch('%s/%s/train.log' % (R.RESULTS_URL, r.id), head=True)
        mod = email.utils.parsedate_to_datetime(hdr['Last-Modified']) if hdr and hdr.get('Last-Modified') else None
        info = parse_log(log, r) if log else {}
        m = R.read_metrics(R.RESULTS_URL, r.id)
        j = jobs.get(r.id)
        state = 'done' if m else (j['state'] if j else 'stopped')
        if state == 'stopped' and any(c.copy_of == r.id and (c.id in jobs or c.id in on_volume) for c in R.RUNS.values()):
            state = 'replaced'      # a copy on another GPU type started first and counts (prereg amendments 2 to 4)
        rows.append({'run': r, 'state': state, 'job': j, 'log': info, 'log_mod': mod, 'metrics': m,
                     'interrupted': sorted(d for d in on_volume if d.startswith(r.id + '.interrupted-'))})
    return rows, jobs, kerr


def eta_h(row):
    lg, r = row['log'], row['run']
    if row['state'] != 'running' or not lg.get('speed'):
        return None
    left = (lg['epochs'] - lg['epochs_done']) * r.samples_per_epoch
    return left / lg['speed'] / 3600


def gates():
    """Each preregistered gate whose runs have any result, as (name, rule, status text, verdict)."""
    out = []
    res = {x['id']: x for x in R.results(R.select(['sanity']))}
    # the reference run has a copy (prereg amendment 2); R.chosen says which one counts (amendment 5)
    a = res.get(R.chosen('sanity-ref-kin-s1') or '', {}).get('metrics')
    b = res.get(R.chosen('sanity-dw0-s1') or '', {}).get('metrics')
    if a and b:
        d = b['accuracy'] - a['accuracy']
        out.append(('sanity', 'test accuracies differ by at most 0.5 points',
                    'dw0 %.2f%% vs reference %.2f%%: difference %+.2f points' % (100 * b['accuracy'], 100 * a['accuracy'], 100 * d),
                    'pass' if abs(d) <= 0.005 else 'fail'))
    else:
        out.append(('sanity', 'test accuracies differ by at most 0.5 points',
                    '%d of 2 runs finished' % (bool(a) + bool(b)), 'waiting'))
    rows = [x for x in R.results(R.select(['kd1m'])) if x['distill_weight']]
    diffs = [x['diff_accuracy'] for x in rows if 'diff_accuracy' in x]
    if len(diffs) == 5:
        mean = sum(diffs) / 5
        verdict = ('KD helps' if all(x > 0 for x in diffs) and mean >= 0.002 else
                   'KD hurts' if all(x < 0 for x in diffs) else 'no evidence')
        out.append(('kd1m', 'all 5 paired differences positive and mean at least +0.2 points',
                    'differences %s points, mean %+.2f' % (' '.join('%+.2f' % (100 * x) for x in diffs), 100 * mean), verdict))
    else:
        out.append(('kd1m', 'all 5 paired differences positive and mean at least +0.2 points',
                    '%d of 5 pairs finished' % len(diffs), 'waiting'))
    return out


def problems(rows, jobs, kerr, now):
    p = []
    if kerr:
        p.append('kubectl failed: %s' % kerr)
    a100 = sum(1 for j in jobs.values() if j.get('pod') and j['pod']['gpu'] == 'A100' and j['state'] in ('queued', 'running'))
    if a100 > A100_CAP:
        p.append('%d A100 pods of this project running or pending, ceiling is %d' % (a100, A100_CAP))
    for row in rows:
        rid, j, lg = row['run'].id, row['job'], row['log']
        if row['state'] == 'failed':
            p.append('%s failed (%d attempts)%s' % (rid, j['failed_attempts'], ': ' + lg['error'] if lg.get('error') else ''))
        if row['state'] == 'queued' and (now - j['pod']['created']).total_seconds() > PENDING_ALERT_H * 3600:
            p.append('%s pending for %.0f h' % (rid, (now - j['pod']['created']).total_seconds() / 3600))
        if row['state'] == 'running' and row['log_mod'] and (now - row['log_mod']).total_seconds() > STALE_LOG_MIN * 60:
            p.append('%s running but train.log unchanged for %.0f min' % (rid, (now - row['log_mod']).total_seconds() / 60))
        if lg.get('nan'):
            p.append('%s: nan in train.log' % rid)
        # test accuracy of the public teachers: kin 0.745, kinpid 0.791, full 0.86; the floor sits about 0.04 below
        floor = {'kin': 0.70, 'kinpid': 0.75}.get(R.option(row['run'], 'teacher_features'), 0.80)
        if lg.get('teacher_acc') is not None and lg['teacher_acc'] < floor:
            p.append('%s: teacher_acc %.1f%% below %.0f%%' % (rid, 100 * lg['teacher_acc'], 100 * floor))
    return p


def commits(hours):
    out = subprocess.run(['git', 'log', '--since=%d hours ago' % hours, '--format=%h%x09%ad%x09%s', '--date=format:%b %d %H:%M'],
                         capture_output=True, text=True, cwd=R.REPO)
    return [l.split('\t', 2) for l in out.stdout.splitlines() if l.strip()]


def pct(x, digits=2):
    return '%.*f%%' % (digits, 100 * x)


def cells_of(rows):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import report_figures as F
    return F.cells({row['run'].id: row['metrics'] for row in rows if row['metrics']})


def results_html(rows):
    """Figures and result tables from the metrics already collected. Numbers appear only for comparisons that the
    prereg allows to be read (report_figures.cells); a failure to draw a figure does not stop the report."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import report_figures as F
    cs = cells_of(rows)
    gains, comps, data = F.gain_rows(cs), F.comparison_rows(cs), F.figure_data(cs)
    figs = ''
    if data:
        try:
            caps = {'gain_by_teacher': 'Gain of the kinematics-only student over its paired baseline, by teacher. Dots are '
                                       'seeds, the bar is their mean. Each panel has its own scale.',
                    'accuracy_vs_training_size': 'Test accuracy of the kinematics-only student. Markers are seed means, '
                                                 'vertical bars the range over seeds.'}
            figs = '<div class="figs">%s</div>' % ''.join(
                '<figure class="fig"><div class="light">%s</div><div class="dark">%s</div><figcaption>%s</figcaption></figure>' % (
                    F.svg(fn(data, 'light')), F.svg(fn(data, 'dark')), E(caps[name])) for name, fn in F.FIGURES)
        except Exception as e:      # noqa: BLE001  (matplotlib missing or failing must not cost the report)
            figs = '<p class="mute">Figures not drawn: %s</p>' % E(str(e)[:200])

    def gain_tr(r):
        setting = 'dw=%g, T=%g' % (r['dw'], r['temp']) if r['dw'] else 'no KD'
        if not r['readable']:
            return ('<tr><td class="n">%s</td><td>%s<div class="mute"><code>%s</code> · %s</div></td><td class="n">%d</td>'
                    '<td colspan="5" class="mute">%s</td><td class="n">%s</td></tr>' % (
                        r['size'], E(r['teacher']), E(r['group']), setting, r['n'], E(r['verdict']), E(r['prereg'])))
        return ('<tr><td class="n">%s</td><td>%s<div class="mute"><code>%s</code> · %s</div></td><td class="n">%d</td>'
                '<td class="n">%s</td><td class="n">%s</td><td class="n"><b>%s pp</b><div class="mute">%s</div></td>'
                '<td class="n">%d of %d</td><td class="st v-%s">%s</td><td class="n">%s</td></tr>' % (
                    r['size'], E(r['teacher']), E(r['group']), setting, r['n'], pct(r['base_acc']), pct(r['acc']),
                    F.pp(r['gain']), ' '.join(F.pp(g, 2) for g in r['gains']), r['positive'], r['n'],
                    r['verdict'].split()[0], E(r['verdict']), E(r['prereg'])))

    head = ('<thead><tr><th>Training jets</th><th>Teacher</th><th>Seeds</th><th>Baseline</th><th>Student</th>'
            '<th>Gain (mean, per seed)</th><th>Seeds positive</th><th>Verdict</th><th>Prereg</th></tr></thead>')
    main_rows = [r for r in gains if r['public'] or r['group'] in ('kd1m-t1m', 'kd1m-tk1m', 'ls1m')]
    old_rows = [r for r in gains if r not in main_rows]
    comp_trs = ''.join(
        '<tr><td><code>%s</code></td><td class="n">%s</td><td><code>%s</code> minus <code>%s</code><div class="mute">dw=%g, T=%g</div></td>%s'
        '<td class="st v-%s">%s</td><td class="n">%s</td></tr>' % (
            E(r['name']), r['size'], E(r['more']), E(r['fewer']), r['dw'], r['temp'],
            '<td class="n"><b>%s pp</b></td><td class="n">%s</td>' % (F.pp(r['diff']), ' '.join(F.pp(d) for d in r['diffs']))
            if r['readable'] else '<td colspan="2"></td>',
            r['verdict'].split()[-1] if r['readable'] else 'wait', E(r['verdict']), E(r['prereg'])) for r in comps)
    return """<h2>Results</h2>%s
<h3>Gain over the paired baseline</h3><div class="scroll"><table>%s<tbody>%s</tbody></table></div>
<p class="mute">Test accuracy on the same 5M test jets, mean over seeds; the baseline is the paired run without a teacher. Rule: "helps" if every seed is positive and the mean is at least +0.2 pp. A comparison is shown only when all its runs have finished.</p>
<h3>Teacher against teacher</h3><div class="scroll"><table><thead><tr><th>Quantity</th><th>Training jets</th><th>Difference</th><th>Mean</th><th>Per seed (pp)</th><th>Verdict</th><th>Prereg</th></tr></thead><tbody>%s</tbody></table></div>
<p class="mute">Student accuracy with the teacher that sees more features minus student accuracy with the teacher that sees fewer, same seed. Two-sided rule: every seed of one sign and a mean of at least 0.2 pp in absolute value.</p>
<h3>Earlier runs with the retired project teacher</h3><div class="scroll"><table>%s<tbody>%s</tbody></table></div>
<p class="mute">Kept for the record; new comparisons are not built on them.</p>""" % (
        figs, head, ''.join(gain_tr(r) for r in main_rows), comp_trs, head, ''.join(gain_tr(r) for r in old_rows))


def notes_html(text):
    out, items = [], []
    for block in re.split(r'\n\s*\n', text.strip()):
        lines = block.strip().splitlines()
        if all(l.startswith('- ') for l in lines):
            out.append('<ul>%s</ul>' % ''.join('<li>%s</li>' % E(l[2:]) for l in lines))
        else:
            out.append('<p>%s</p>' % E(' '.join(lines)))
    return ''.join(out)


CSS = """
:root{color-scheme:light dark;--bg:light-dark(#fff,#0b1726);--ink:light-dark(#10223a,#e6eef7);--sky:light-dark(#4fb3e8,#1d4f73);
--band-ink:light-dark(#0b1726,#f2f8fd);--mute:light-dark(#4d5f75,#9fb2c7);--line:light-dark(#d9e3ec,#22364d);--hot:#ff7a1a;
--ok:light-dark(#0f7a4a,#5fd39a);--bad:light-dark(#c2410c,#ff9b5c)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
.w{max-width:1240px;margin:0 auto;padding:0 20px}
header{background:var(--sky);color:var(--band-ink);padding:28px 0 30px}
h1,h2{font-family:Outfit,Inter,sans-serif;font-weight:600;line-height:1.05;margin:0}
h1{font-size:clamp(30px,5vw,46px);max-width:24ch}h2{font-size:24px;margin:36px 0 12px}
h3{font:600 17px/1.2 Outfit,Inter,sans-serif;margin:26px 0 8px}
.figs{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:20px;align-items:start}
.fig{margin:0;border:1px solid var(--line);border-radius:8px;padding:12px}.fig svg{display:block;width:100%;height:auto}
.fig figcaption{font-size:14px;color:var(--mute);margin-top:6px}.fig .dark{display:none}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]) .fig .dark{display:block}:root:not([data-theme=light]) .fig .light{display:none}}
:root[data-theme=dark] .fig .dark{display:block}:root[data-theme=dark] .fig .light{display:none}
.notes ul{margin:0;padding-left:18px}.notes li{margin:4px 0;max-width:95ch}
.sub{margin:10px 0 22px;font-size:15px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}
.kpi{background:light-dark(rgba(255,255,255,.55),rgba(0,0,0,.25));padding:12px 14px;border-radius:8px}
.kpi b{display:block;font:600 34px/1.1 Outfit,Inter,sans-serif}.kpi span{font-size:14px}
.kpi.hot b{color:var(--hot)}
.notes{border-left:4px solid var(--hot);padding:2px 0 2px 16px;margin-top:24px}
table{width:100%;border-collapse:collapse;font-size:15px}th,td{text-align:left;padding:8px 10px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-weight:600;color:var(--mute);font-size:13px}td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden;margin-top:4px;min-width:80px}.bar i{display:block;height:100%;background:var(--sky)}
.st{font-weight:600}.st.failed,.v-fail,.v-hurts{color:var(--bad)}.st.done,.v-pass,.v-helps,.v-better{color:var(--ok)}.v-worse{color:var(--bad)}.st.running{color:var(--hot)}
.prob li{color:var(--bad)}.mute{color:var(--mute);font-size:14px}
pre,.scroll{overflow-x:auto}code{overflow-wrap:anywhere}footer{margin:40px 0 30px}
@media(max-width:600px){table{font-size:13px}.scroll .name{position:sticky;inset-inline-start:0;width:36vw;background:var(--bg)}}
"""


def build(rows, jobs, kerr, now, hours, notes=''):
    probs = problems(rows, jobs, kerr, now)
    gs = gates()
    count = {s: sum(1 for r in rows if r['state'] == s) for s in ('running', 'queued', 'done', 'failed')}
    a100 = sum(1 for j in jobs.values() if j.get('pod') and j['pod']['gpu'] == 'A100' and j['state'] in ('queued', 'running'))
    open_gate = next((g for g in gs if g[3] == 'waiting'), None)
    if probs:
        title = '%d problem%s need%s a look' % (len(probs), 's' * (len(probs) > 1), '' if len(probs) > 1 else 's')
    elif count['running']:
        title = '%d run%s training, no problems' % (count['running'], 's' * (count['running'] > 1))
    else:
        title = 'Nothing training right now'
    local = now.astimezone()
    kpis = [(count['running'], 'training'), (count['queued'], 'waiting for a GPU'), (count['done'], 'finished'),
            (count['failed'], 'failed'), ('%d' % a100, 'A100s requested by this project')]
    try:
        cs = cells_of(rows)
        import report_figures as F
        held = F.held_run_ids(cs)       # test numbers of comparisons that may not be read yet
    except Exception:           # noqa: BLE001  (unknown what may be read: hide every test number)
        held = {row['run'].id for row in rows}
    try:
        res_html = results_html(rows)
    except Exception as e:      # noqa: BLE001  (the run tables must come out even if the results section cannot)
        res_html = '<h2>Results</h2><p class="mute">Not built: %s</p>' % E(str(e)[:200])
    trs, done_trs = [], []
    for row in sorted(rows, key=lambda x: (['failed', 'running', 'queued', 'done', 'replaced', 'stopped'].index(x['state']), x['run'].id)):
        r, lg, m, j = row['run'], row['log'], row['metrics'], row['job']
        pct = 100 * lg.get('epochs_done', 0) / max(lg.get('epochs', 1), 1)
        eta = eta_h(row)
        where = (j['pod']['gpu'] + (' ' + j['pod']['node'].split('.')[0] if j['pod']['node'] else '')) if j and j.get('pod') else ''
        prog = ('%d/%d epochs<div class="bar"><i style="width:%.0f%%"></i></div>' % (lg['epochs_done'], lg['epochs'], pct)
                if lg else '')
        (trs if row['state'] in ('failed', 'running', 'queued') else done_trs).append('<tr><td class="name"><code>%s</code><div class="mute">%s</div></td><td class="st %s">%s</td><td>%s</td>'
                   '<td class="n">%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td><td class="n">%s</td></tr>' % (
                       E(r.id), E(r.group), row['state'], row['state'], E(where), prog,
                       '%.0f' % lg['speed'] if lg.get('speed') else '',
                       '%.2f%%' % (100 * lg['best_val']) if lg.get('best_val') is not None else '',
                       '<span class="mute">held until its set is complete</span>' if m and r.id in held
                       else '%.2f%% / %.3f' % (100 * m['accuracy'], m['auc']) if m else '',
                       '%.1f h' % eta if eta is not None else ''))
    g_html = ''.join('<tr><td><code>%s</code></td><td>%s</td><td>%s</td><td class="st v-%s">%s</td></tr>' % (
        E(g[0]), E(g[1]), E(g[2]), g[3].split()[-1], E(g[3])) for g in gs)
    cm = commits(hours)
    run_head = ('<thead><tr><th>Run</th><th>State</th><th>Where</th><th>Progress</th><th>Jets/s</th><th>Best val.</th>'
                '<th>Test acc. / AUC</th><th>Left</th></tr></thead>')
    return """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>kd4dt daily report</title>
<meta name="claude:search" content="Daily status report for a knowledge-distillation experiment on a GPU cluster. It opens with result figures and tables (accuracy gain by teacher and training-set size), then lists each training run with its state, progress bar, speed and accuracy, checks preregistered decision gates, and shows GPU use and recent commits. A plain run tracker or experiment dashboard.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Outfit:wght@600&display=swap" rel="stylesheet">
<style>%s</style></head><body>
<header><div class="w"><h1>%s</h1><p class="sub">kd4dataset-transfer · %s · next gate: %s</p>
<div class="kpis">%s</div>%s</div></header>
<main class="w">
%s
%s
<h2>Runs in progress</h2><div class="scroll"><table>%s<tbody>%s</tbody></table></div>
<p class="mute">Jets/s is the last training epoch's <code>avg. speed</code>; "left" assumes that speed for the remaining epochs, without the test pass. Test numbers are rescored from <code>pred.root</code> (<code>metrics.json</code>); those of a comparison that the prereg reads only as a whole stay hidden until its last run has finished.</p>
<h2>Gates (results/prereg/2026-12-23-gpu-plan.md)</h2><div class="scroll"><table><thead><tr><th>Step</th><th>Rule</th><th>Now</th><th>Verdict</th></tr></thead><tbody>%s</tbody></table></div>
<h2>Finished and stopped runs</h2><div class="scroll"><table>%s<tbody>%s</tbody></table></div>
<h2>Commits in the last %d hours</h2>%s
</main><footer class="w mute">Generated %s from kubectl (context namespace), the volume at %s and the run registry.%s</footer></body></html>""" % (
        CSS, E(title), local.strftime('%a %b %d, %H:%M %Z'),
        E('%s (%s)' % (open_gate[0], open_gate[2])) if open_gate else 'none open',
        ''.join('<div class="kpi%s"><b>%s</b><span>%s</span></div>' % (' hot' if (lab == 'failed' and v) else '', v, lab)
                for v, lab in kpis),
        '<div class="notes">%s</div>' % notes_html(notes) if notes.strip() else '',
        '<h2>Problems</h2><ul class="prob">%s</ul>' % ''.join('<li>%s</li>' % E(x) for x in probs) if probs else '',
        res_html, run_head, ''.join(trs) or '<tr><td colspan="8">Nothing is training or waiting.</td></tr>', g_html,
        run_head, ''.join(done_trs) or '<tr><td colspan="8">None yet.</td></tr>', hours,
        '<ul>%s</ul>' % ''.join('<li><code>%s</code> %s · %s</li>' % (E(h), E(d), E(s)) for h, d, s in cm) if cm
        else '<p class="mute">None.</p>',
        local.strftime('%Y-%m-%d %H:%M %Z'), E(R.RESULTS_URL),
        ' kubectl error: %s' % E(kerr) if kerr else '')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out')
    ap.add_argument('--notes')
    ap.add_argument('--hours', type=int, default=24)
    ap.add_argument('--check', action='store_true')
    args = ap.parse_args(argv)
    now = dt.datetime.now(dt.timezone.utc)
    rows, jobs, kerr = collect(now)
    if args.check:
        p = problems(rows, jobs, kerr, now)
        print('\n'.join(p) if p else 'OK')
        return 1 if p else 0
    notes = open(args.notes).read() if args.notes else ''
    page = build(rows, jobs, kerr, now, args.hours, notes)
    with open(args.out, 'w') as f:
        f.write(page)
    states = {}
    for r in rows:
        states[r['state']] = states.get(r['state'], 0) + 1
    print('wrote %s: %s' % (args.out, ', '.join('%d %s' % (v, k) for k, v in sorted(states.items()))))
    return 0


if __name__ == '__main__':
    sys.exit(main())
