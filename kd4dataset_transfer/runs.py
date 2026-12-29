"""Run registry: every run of the project, the exact weaver command it executes and its Kubernetes manifest.

    uv run python -m kd4dataset_transfer.runs list [GROUP]
    uv run python -m kd4dataset_transfer.runs cmd RUN_ID
    uv run python -m kd4dataset_transfer.runs manifest GROUP_OR_RUN_ID... --out queue/ [--gpu a100]
    uv run python -m kd4dataset_transfer.runs results GROUP_OR_RUN_ID... [--root DIR_OR_URL] [--save results/x.json]

A run is identified by its id; its outputs live in <out_root>/<id>/ on the volume. Never edit a run that has
been launched: add a new one. tests/test_runs.py fails if the command of a registered run changes.
"""
import argparse
import dataclasses
import hashlib
import json
import os
import shlex
from dataclasses import dataclass, field

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_FILES = ['networks/kd_part.py', 'networks/example_ParticleTransformer.py', 'configs/data/JetClass_full.yaml', 'configs/data/JetClass_kin.yaml',
              'kd4dataset_transfer/metrics.py', 'networks/finetune_part.py', 'networks/example_ParticleTransformer_finetune.py',
              'configs/data/top_kin.yaml', 'kd4dataset_transfer/resume.py']


@dataclass(frozen=True)
class Site:
    """Where things are on the machine that runs the job."""
    data_dir: str            # contains train_100M/, val_5M/, test_20M/
    out_root: str            # one sub-directory per run
    code_dir: str            # holds the flat copies of CODE_FILES
    teacher_ckpt: str = ''   # the project's 2025 full-feature teacher; retired 2026-12-27 (owner): kept only so that
                             # the commands of launched runs do not change. New runs name a public checkpoint
                             # in `options` and leave `needs_teacher` False.
    gpus: str = '0'
    num_workers: int = 6
    derived_dir: str = ''    # data made by this project from data_dir (e.g. split training files)
    top_dir: str = ''        # TopLandscape: train_file.parquet, val_file.parquet, test_file.parquet


NRP = Site(
    data_dir='/kd4dt-vol/JetClass/Pythia',
    out_root='/kd4dt-vol/zz-kd4dt/runs',
    code_dir='/code',
    derived_dir='/kd4dt-vol/zz-kd4dt/data',
    top_dir='/kd4dt-vol/AlexTestScripts/data/TopLandscape/TopLandscape',
    teacher_ckpt=('/kd4dt-vol/AlexTestScripts/particle_transformer/training/JetClass/Pythia/full/ParT/'
                  '20250217-025221_example_ParticleTransformer_ranger_lr0.001_batch512/net_best_epoch_state.pt'),
)


@dataclass(frozen=True)
class Run:
    id: str
    group: str
    note: str = ''
    network: str = 'kd_part.py'
    data_config: str = 'JetClass_full.yaml'
    options: tuple = ()                 # ((name, value), ...) network options, in order
    needs_teacher: bool = False         # adds the site's retired teacher; launched runs only, not for new runs
    train_glob: str = '*.root'          # which files of train_100M; '*_00[0-9].root' = 10 files per class = 10M jets
    batch_size: int = 512
    start_lr: float = 1e-3
    num_epochs: int = 20
    samples_per_epoch: int = 2_560_000
    samples_per_epoch_val: int = 640_000
    test_glob: str = '*.root'
    use_amp: bool = True
    extra: tuple = ()                   # extra weaver arguments
    train_dir: str = ''                 # '' = data_dir/train_100M; otherwise a directory under site.derived_dir
    copy_of: str = ''                   # same run under another id (other GPU type); the first copy to start counts
    resume: bool = False                # an interrupted job continues after its last saved epoch (runs of days)
    memory_gi: int = 32                 # 32Gi is sized for up to 10M jets
    dataset: str = 'jetclass'           # 'top' = TopLandscape fine-tuning, loaded as in upstream train_TopLandscape.sh

    def out_dir(self, site):
        return '%s/%s' % (site.out_root, self.id)


def weaver_command(run, site):
    """The exact argv of the run. Everything that defines the run is in here."""
    opts = list(run.options)
    if run.needs_teacher:
        opts.append(('teacher_ckpt', site.teacher_ckpt))
    out = run.out_dir(site)
    if run.dataset == 'top':
        return top_command(run, site, opts)
    cmd = [
        'weaver',
        '--data-train', '%s/%s' % ('%s/%s' % (site.derived_dir, run.train_dir) if run.train_dir
                                   else '%s/train_100M' % site.data_dir, run.train_glob),
        '--data-val', '%s/val_5M/*.root' % site.data_dir,
        '--data-test', '%s/test_20M/%s' % (site.data_dir, run.test_glob),
        '--data-config', '%s/%s' % (site.code_dir, run.data_config),
        '--network-config', '%s/%s' % (site.code_dir, run.network),
    ]
    for k, v in opts:
        cmd += ['--network-option', str(k), repr(v) if isinstance(v, str) else str(v)]
    cmd += [
        '--model-prefix', '%s/net' % out,
        '--num-workers', str(site.num_workers), '--fetch-step', '0.01',
        '--batch-size', str(run.batch_size), '--start-lr', '%g' % run.start_lr, '--optimizer', 'ranger',
        '--samples-per-epoch', str(run.samples_per_epoch), '--samples-per-epoch-val', str(run.samples_per_epoch_val),
        '--num-epochs', str(run.num_epochs), '--gpus', site.gpus,
        '--log', '%s/weaver.log' % out, '--predict-output', '%s/pred.root' % out,
    ]
    if run.use_amp:
        cmd.append('--use-amp')
    return cmd + list(run.extra)


def top_command(run, site, opts):
    """TopLandscape: the data arguments of upstream train_TopLandscape.sh (three parquet files, read into memory by
    one worker). Optimizer options of the fine-tuning recipe go in `run.extra`."""
    out = run.out_dir(site)
    cmd = ['weaver']
    for split in ('train', 'val', 'test'):
        cmd += ['--data-%s' % split, '%s/%s_file.parquet' % (site.top_dir, split)]
    cmd += ['--data-config', '%s/%s' % (site.code_dir, run.data_config),
            '--network-config', '%s/%s' % (site.code_dir, run.network)]
    for k, v in opts:
        cmd += ['--network-option', str(k), repr(v) if isinstance(v, str) else str(v)]
    cmd += ['--model-prefix', '%s/net' % out, '--num-workers', '1', '--fetch-step', '1', '--in-memory',
            '--batch-size', str(run.batch_size), '--start-lr', '%g' % run.start_lr, '--optimizer', 'ranger',
            '--samples-per-epoch', str(run.samples_per_epoch), '--samples-per-epoch-val', str(run.samples_per_epoch_val),
            '--num-epochs', str(run.num_epochs), '--gpus', site.gpus,
            '--log', '%s/weaver.log' % out, '--predict-output', '%s/pred.root' % out]
    if run.use_amp:
        cmd.append('--use-amp')
    return cmd + list(run.extra)


# --------------------------------------------------------------------------------------------------------------
# Registry. Add runs below; do not change a run after it has been launched.
# --------------------------------------------------------------------------------------------------------------
RUNS = {}


def register(*runs):
    for r in runs:
        assert r.id not in RUNS, 'duplicate run id %s' % r.id
        RUNS[r.id] = r


def select(names):
    out = []
    for n in names:
        hits = [r for r in RUNS.values() if r.id == n or r.group == n]
        if not hits:
            raise SystemExit("no run or group named '%s'" % n)
        out += [r for r in hits if r not in out]
    return out


# --------------------------------------------------------------------------------------------------------------
# Kubernetes manifests
# --------------------------------------------------------------------------------------------------------------
JOB_SCRIPT = r'''set -euo pipefail
OUT={out}
if [ -f "$OUT/metrics.json" ]; then echo "run {id} already finished"; exit 0; fi
# an interrupted run restarts from scratch, never from a partial state
if [ -d "$OUT" ]; then mv "$OUT" "$OUT.interrupted-$(date +%s)"; fi
mkdir -p "$OUT/code"
for f in {code_src}/*; do if [ -f "$f" ]; then cp -L "$f" "$OUT/code/"; fi; done
{setup}
python -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee "$OUT/train.log"
cat > "$OUT/run_meta.json" <<'EOF'
{meta}
EOF
{cmd} 2>&1 | tee -a "$OUT/train.log"
python "$OUT/code/metrics.py" "$OUT"/pred*.root{metrics_args} --json "$OUT/metrics.json" | tee -a "$OUT/train.log"
'''

# for runs with `resume`: continue after the last complete (validated) epoch instead of starting over (see
# resume.py for what a resume does not restore). If saved epochs exist and none is usable the job fails instead of
# starting over. A resumed attempt keeps the code copy it started with. Every attempt that gets as far as training
# adds a line to resumes.log. After a resume weaver's "best epoch" is the best of the epochs trained since, so
# compare it with the validation metrics in train.log before using the run. metrics.json appears only complete.
JOB_SCRIPT_RESUME = r'''set -euo pipefail
OUT={out}
if [ -f "$OUT/metrics.json" ]; then echo "run {id} already finished"; exit 0; fi
LOAD=""
if [ -f "$OUT/code/resume.py" ]; then
  N=$(python "$OUT/code/resume.py" "$OUT/net" {num_epochs} "$OUT/train.log")
  if [ -n "$N" ]; then LOAD="--load-epoch $N"; fi
fi
if [ -z "$LOAD" ]; then
  if [ -d "$OUT" ]; then mv "$OUT" "$OUT.interrupted-$(date +%s)"; fi
  mkdir -p "$OUT/code"
  for f in {code_src}/*; do if [ -f "$f" ]; then cp -L "$f" "$OUT/code/"; fi; done
fi
{setup}
echo "$(date -u +%FT%TZ) attempt on $(hostname): ${{LOAD:-from scratch}}" | tee -a "$OUT/resumes.log" "$OUT/train.log"
python -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee -a "$OUT/train.log"
cat > "$OUT/run_meta.json" <<'EOF'
{meta}
EOF
{cmd} $LOAD 2>&1 | tee -a "$OUT/train.log"
python "$OUT/code/metrics.py" "$OUT"/pred*.root{metrics_args} --json "$OUT/metrics.json.tmp" | tee -a "$OUT/train.log"
mv "$OUT/metrics.json.tmp" "$OUT/metrics.json"
'''

# 'a40' was dropped 2026-12-25: no Nautilus node offers `nvidia.com/a40` (A40 nodes expose only `nvidia.com/pgpu`)
GPU_RESOURCES = {'a100': 'nvidia.com/a100', 'rtxa6000': 'nvidia.com/rtxa6000', 'gpu': 'nvidia.com/gpu',
                 'l40': 'nvidia.com/gpu'}
# `nvidia.com/gpu` is any card; each option that uses it is pinned to card types by node affinity.
# 'gpu': the types kube/kd-pod.yml allowed, so throughput is comparable across runs. 'l40': 48 GB cards (owner 2026-12-25).
GPU_PRODUCTS = {'gpu': ['NVIDIA-GeForce-RTX-3090', 'NVIDIA-A10', 'NVIDIA-GeForce-RTX-4090'],
                'l40': ['NVIDIA-L40', 'NVIDIA-L40S']}
GENERIC_GPU_PRODUCTS = GPU_PRODUCTS['gpu']


def code_bundle():
    files = {os.path.basename(p): open(os.path.join(REPO, p)).read() for p in CODE_FILES}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:10]
    return files, digest


# the image's python is marked externally managed (PEP 668); a job container is disposable, so install into it
SETUP = "PIP_BREAK_SYSTEM_PACKAGES=1 pip install -q 'weaver-core==0.5.5' 2>&1 | tail -1"
# torch 2.16.0+cu132 is the build scripts/check.sh passes with; weaver-core 0.5.5 needs numpy>=2.1 and torch._dynamo,
# which the 2024 image (torch 2.0.0, numpy 1.x ABI) lacks. CUDA 13.2 is the oldest runtime on the allowed GPU nodes.
IMAGE = 'pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime'


def job_script(run, site=NRP, code_src='/code-ro', setup=SETUP):
    """The bash script a job runs: copy the code next to the outputs, train, predict, rescore."""
    _, digest = code_bundle()
    job_site = dataclasses.replace(site, code_dir=run.out_dir(site) + '/code')
    argv = weaver_command(run, job_site)
    meta = json.dumps({'id': run.id, 'group': run.group, 'code': digest, 'command': argv}, indent=1)
    fields = dict(out=run.out_dir(site), id=run.id, meta=meta, cmd=shlex.join(argv), code_src=code_src, setup=setup,
                  metrics_args=' --task top' if run.dataset == 'top' else '')
    if run.resume:
        return JOB_SCRIPT_RESUME.format(num_epochs=run.num_epochs, **fields)
    return JOB_SCRIPT.format(**fields)


def manifest(run, site=NRP, gpu='a100', image=IMAGE,
             pvc='kd4dt-vol', cpus=8):
    """ConfigMap with the code plus the Job that runs it, as a list of Kubernetes objects."""
    files, digest = code_bundle()
    script = job_script(run, site)
    res = {'cpu': str(cpus), 'memory': '%dGi' % run.memory_gi, 'ephemeral-storage': '20Gi', GPU_RESOURCES[gpu]: 1}
    cm_name = 'zz-kd4dt-code-%s' % digest
    job_name = 'zz-kd4dt-%s' % run.id.lower().replace('_', '-').replace('.', 'p')
    configmap = {'apiVersion': 'v1', 'kind': 'ConfigMap', 'metadata': {'name': cm_name, 'labels': {'app': 'zz-kd4dt'}},
                 'data': files}
    job = {
        'apiVersion': 'batch/v1', 'kind': 'Job',
        'metadata': {'name': job_name, 'labels': {'app': 'zz-kd4dt', 'kd4dt-group': run.group}},
        'spec': {
            'backoffLimit': 2, 'ttlSecondsAfterFinished': 86400,
            # a node going NotReady evicts the pod; such disruptions must not use up the 3 attempts
            'podFailurePolicy': {'rules': [{'action': 'Ignore', 'onPodConditions': [{'type': 'DisruptionTarget'}]}]},
            'template': {'metadata': {'labels': {'app': 'zz-kd4dt'}}, 'spec': {
                'restartPolicy': 'Never',
                'containers': [{
                    'name': 'train', 'image': image, 'imagePullPolicy': 'IfNotPresent',
                    'command': ['/bin/bash', '-c'], 'args': [script],
                    'resources': {'limits': dict(res), 'requests': dict(res)},
                    'volumeMounts': [{'mountPath': '/kd4dt-vol', 'name': 'vol'}, {'mountPath': '/code-ro', 'name': 'code'},
                                     {'mountPath': '/dev/shm', 'name': 'dshm'}],
                }],
                'volumes': [{'name': 'vol', 'persistentVolumeClaim': {'claimName': pvc}},
                            {'name': 'code', 'configMap': {'name': cm_name}},
                            {'name': 'dshm', 'emptyDir': {'medium': 'Memory', 'sizeLimit': '16Gi'}}],
            }},
        },
    }
    if gpu in GPU_PRODUCTS:
        job['spec']['template']['spec']['affinity'] = {'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
            'nodeSelectorTerms': [{'matchExpressions': [
                {'key': 'nvidia.com/gpu.product', 'operator': 'In', 'values': list(GPU_PRODUCTS[gpu])}]}]}}}
    return [configmap, job]


# --------------------------------------------------------------------------------------------------------------
# Results: read metrics.json of finished runs and pair KD arms with their baseline
# --------------------------------------------------------------------------------------------------------------
RESULTS_URL = 'https://kd4dt-vol.nrp-nautilus.io/zz-kd4dt/runs'


TARGET_OPTIONS = ('distill_weight', 'temp', 'teacher_ckpt', 'teacher_features', 'label_smoothing')


def option(run, name, default=None):
    return dict(run.options).get(name, default)


def baseline_of(run, registry=None):
    """The plain run (distill_weight=0, no label smoothing) that differs from `run` only in how its training
    targets are made: distill_weight, temp, teacher and label smoothing (same seed, data, budget)."""
    def key(r):
        return (r.network, r.data_config, option(r, 'seed'), r.train_dir, r.train_glob, r.test_glob, r.batch_size, r.start_lr,
                r.num_epochs, r.samples_per_epoch, r.samples_per_epoch_val, r.use_amp, r.extra,
                tuple(kv for kv in r.options if kv[0] not in TARGET_OPTIONS))
    hits = [b for b in (registry or RUNS).values()
            if option(b, 'distill_weight', 0) == 0 and not option(b, 'label_smoothing', 0) and not b.copy_of
            and key(b) == key(run)]
    return hits[0] if len(hits) == 1 else None


def read_metrics(root, run_id):
    """metrics.json of a run from a directory or from the volume's web endpoint; None if it is not there (yet)."""
    path = '%s/%s/metrics.json' % (root.rstrip('/'), run_id)
    try:
        if path.startswith('http'):
            import urllib.request
            with urllib.request.urlopen(path, timeout=60) as f:
                return json.load(f)
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


CHOSEN = {}   # original id -> the id (original or copy) that counts; filled in registry.py (prereg amendment 5)


def chosen(run_id, registry=None):
    """The run that counts for `run_id` or its copies: itself if it has no copies, else the recorded choice
    (None if none is recorded; then nothing is substituted)."""
    reg = registry or RUNS
    orig = reg[run_id].copy_of or run_id
    if not any(c.copy_of == orig for c in reg.values()):
        return orig
    return CHOSEN.get(orig)


def results(selected, root=RESULTS_URL, registry=None):
    """One row per run (copies folded into their original): its metrics and, for a KD run, the paired difference
    to its baseline. Which copy counts comes from CHOSEN; a run with copies and no recorded choice is unresolved."""
    reg = registry or RUNS
    rows, seen = [], set()
    for r in selected:
        orig = r.copy_of or r.id
        if orig in seen:
            continue
        seen.add(orig)
        cid = chosen(r.id, reg)
        o = reg[orig]       # metadata from the original, whatever order `selected` has
        row = {'id': cid or orig, 'group': o.group, 'distill_weight': option(o, 'distill_weight', 0),
               'temp': option(o, 'temp'), 'seed': option(o, 'seed'), 'metrics': read_metrics(root, cid) if cid else None}
        if cid is None:
            row['unresolved'] = True
        if option(o, 'label_smoothing', 0):
            row['label_smoothing'] = option(o, 'label_smoothing')
        base = baseline_of(o, reg) if row['distill_weight'] or row.get('label_smoothing') else None
        if base is not None:
            bid = chosen(base.id, reg)
            row['baseline'] = bid or base.id
            bm = read_metrics(root, bid) if bid else None
            if bid is None:
                row['baseline_unresolved'] = True
            if row['metrics'] and bm:
                row['diff_accuracy'] = row['metrics']['accuracy'] - bm['accuracy']
                row['diff_auc'] = row['metrics']['auc'] - bm['auc']
        rows.append(row)
    return rows


def print_results(rows):
    for row in rows:
        m = row['metrics']
        print('%-22s %s%s' % (row['id'], 'acc %.5f  auc %.5f' % (m['accuracy'], m['auc']) if m else
                              'copy choice not recorded in CHOSEN' if row.get('unresolved') else 'no metrics.json yet',
                              '  vs %s: acc %+.5f' % (row['baseline'], row['diff_accuracy']) if 'diff_accuracy' in row else
                              '  baseline %s: copy choice not recorded in CHOSEN' % row['baseline']
                              if row.get('baseline_unresolved') else ''))
    arms = {}
    for row in rows:
        if 'diff_accuracy' in row:
            arms.setdefault((row['group'], row['distill_weight'], row['temp']), []).append(row['diff_accuracy'])
    for (group, dw, temp), d in sorted(arms.items(), key=str):
        print('%s dw=%s T=%s: paired accuracy difference mean %+.5f over %d seed(s), %d positive'
              % (group, dw, temp, sum(d) / len(d), len(d), sum(x > 0 for x in d)))


def main(argv=None):
    # run as `python -m`, this file is `__main__`; the registry fills the importable copy of the module
    from kd4dataset_transfer import registry, runs as R  # noqa: F401
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='action', required=True)
    p = sub.add_parser('list'); p.add_argument('names', nargs='*')
    p = sub.add_parser('cmd'); p.add_argument('names', nargs='+')
    p = sub.add_parser('manifest'); p.add_argument('names', nargs='+'); p.add_argument('--out', required=True)
    p.add_argument('--gpu', default='a100', choices=sorted(GPU_RESOURCES))
    p.add_argument('--image', help='container image (default: runs.IMAGE)')
    p = sub.add_parser('results'); p.add_argument('names', nargs='+'); p.add_argument('--root', default=RESULTS_URL)
    p.add_argument('--save', help='also write the rows to this JSON file (under results/)')
    args = ap.parse_args(argv)
    selected = R.select(args.names) if args.names else list(R.RUNS.values())
    if args.action == 'list':
        for r in selected:
            print('%-22s %-9s %s' % (r.id, r.group, r.note))
    elif args.action == 'cmd':
        for r in selected:
            print(shlex.join(R.weaver_command(r, R.NRP)))
    elif args.action == 'results':
        rows = R.results(selected, args.root)
        R.print_results(rows)
        if args.save:
            with open(args.save, 'w') as f:
                json.dump(rows, f, indent=1)
    elif args.action == 'manifest':
        import yaml
        os.makedirs(args.out, exist_ok=True)
        for r in selected:
            objects = R.manifest(r, gpu=args.gpu, image=args.image or R.IMAGE)
            path = os.path.join(args.out, '%s.yaml' % objects[1]['metadata']['name'])
            with open(path, 'w') as f:
                yaml.safe_dump_all(objects, f, sort_keys=False, width=1000)
            print(path)


if __name__ == '__main__':
    main()
