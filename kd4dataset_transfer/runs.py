"""Run registry: every run of the project, the exact weaver command it executes and its Kubernetes manifest.

    uv run python -m kd4dataset_transfer.runs list [GROUP]
    uv run python -m kd4dataset_transfer.runs cmd RUN_ID
    uv run python -m kd4dataset_transfer.runs manifest GROUP_OR_RUN_ID... --out queue/ [--gpu a100]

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
              'kd4dataset_transfer/metrics.py']


@dataclass(frozen=True)
class Site:
    """Where things are on the machine that runs the job."""
    data_dir: str            # contains train_100M/, val_5M/, test_20M/
    out_root: str            # one sub-directory per run
    code_dir: str            # holds the flat copies of CODE_FILES
    teacher_ckpt: str = ''   # full-feature teacher
    gpus: str = '0'
    num_workers: int = 6


NRP = Site(
    data_dir='/kd4dt-vol/JetClass/Pythia',
    out_root='/kd4dt-vol/zz-kd4dt/runs',
    code_dir='/code',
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
    needs_teacher: bool = False         # adds `teacher_ckpt` from the site
    train_glob: str = '*.root'          # which files of train_100M; '*_00[0-9].root' = 10 files per class = 10M jets
    batch_size: int = 512
    start_lr: float = 1e-3
    num_epochs: int = 20
    samples_per_epoch: int = 2_560_000
    samples_per_epoch_val: int = 640_000
    test_glob: str = '*.root'
    use_amp: bool = True
    extra: tuple = ()                   # extra weaver arguments

    def out_dir(self, site):
        return '%s/%s' % (site.out_root, self.id)


def weaver_command(run, site):
    """The exact argv of the run. Everything that defines the run is in here."""
    opts = list(run.options)
    if run.needs_teacher:
        opts.append(('teacher_ckpt', site.teacher_ckpt))
    out = run.out_dir(site)
    cmd = [
        'weaver',
        '--data-train', '%s/train_100M/%s' % (site.data_dir, run.train_glob),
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
mkdir -p "$OUT/code" && cp /code-ro/* "$OUT/code/"
pip install -q 'weaver-core>=0.5' 2>&1 | tail -1
python -c "import torch, sys; print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.cuda.is_available())" | tee "$OUT/train.log"
cat > "$OUT/run_meta.json" <<'EOF'
{meta}
EOF
{cmd} 2>&1 | tee -a "$OUT/train.log"
python "$OUT/code/metrics.py" "$OUT"/pred*.root --json "$OUT/metrics.json" | tee -a "$OUT/train.log"
'''

GPU_RESOURCES = {'a100': 'nvidia.com/a100', 'a40': 'nvidia.com/a40', 'rtxa6000': 'nvidia.com/rtxa6000', 'gpu': 'nvidia.com/gpu'}
# `nvidia.com/gpu` is any card; keep to the types kube/kd-pod.yml allowed, so throughput is comparable across runs
GENERIC_GPU_PRODUCTS = ['NVIDIA-GeForce-RTX-3090', 'NVIDIA-A10', 'NVIDIA-GeForce-RTX-4090']


def code_bundle():
    files = {os.path.basename(p): open(os.path.join(REPO, p)).read() for p in CODE_FILES}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()[:10]
    return files, digest


def manifest(run, site=NRP, gpu='a100', image='gitlab-registry.nrp-nautilus.io/jmduarte/hbb_interaction_network:latest',
             pvc='kd4dt-vol', cpus=8, memory_gi=32):
    """ConfigMap with the code plus the Job that runs it, as a list of Kubernetes objects."""
    files, digest = code_bundle()
    job_site = dataclasses.replace(site, code_dir=run.out_dir(site) + '/code')
    argv = weaver_command(run, job_site)
    meta = json.dumps({'id': run.id, 'group': run.group, 'code': digest, 'command': argv}, indent=1)
    script = JOB_SCRIPT.format(out=run.out_dir(site), id=run.id, meta=meta, cmd=shlex.join(argv))
    res = {'cpu': str(cpus), 'memory': '%dGi' % memory_gi, 'ephemeral-storage': '20Gi', GPU_RESOURCES[gpu]: 1}
    cm_name = 'zz-kd4dt-code-%s' % digest
    job_name = 'zz-kd4dt-%s' % run.id.lower().replace('_', '-').replace('.', 'p')
    configmap = {'apiVersion': 'v1', 'kind': 'ConfigMap', 'metadata': {'name': cm_name, 'labels': {'app': 'zz-kd4dt'}},
                 'data': files}
    job = {
        'apiVersion': 'batch/v1', 'kind': 'Job',
        'metadata': {'name': job_name, 'labels': {'app': 'zz-kd4dt', 'kd4dt-group': run.group}},
        'spec': {
            'backoffLimit': 2, 'ttlSecondsAfterFinished': 86400,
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
    if gpu == 'gpu':
        job['spec']['template']['spec']['affinity'] = {'nodeAffinity': {'requiredDuringSchedulingIgnoredDuringExecution': {
            'nodeSelectorTerms': [{'matchExpressions': [
                {'key': 'nvidia.com/gpu.product', 'operator': 'In', 'values': list(GENERIC_GPU_PRODUCTS)}]}]}}}
    return [configmap, job]


def main(argv=None):
    import kd4dataset_transfer.registry  # noqa: F401  (fills RUNS)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='action', required=True)
    p = sub.add_parser('list'); p.add_argument('names', nargs='*')
    p = sub.add_parser('cmd'); p.add_argument('names', nargs='+')
    p = sub.add_parser('manifest'); p.add_argument('names', nargs='+'); p.add_argument('--out', required=True)
    p.add_argument('--gpu', default='a100', choices=sorted(GPU_RESOURCES))
    args = ap.parse_args(argv)
    runs = select(args.names) if args.names else list(RUNS.values())
    if args.action == 'list':
        for r in runs:
            print('%-28s %-12s %s' % (r.id, r.group, r.note))
    elif args.action == 'cmd':
        for r in runs:
            print(shlex.join(weaver_command(r, NRP)))
    elif args.action == 'manifest':
        import yaml
        os.makedirs(args.out, exist_ok=True)
        for i, r in enumerate(runs):
            path = os.path.join(args.out, '%s.yaml' % manifest(r, gpu=args.gpu)[1]['metadata']['name'])
            with open(path, 'w') as f:
                yaml.safe_dump_all(manifest(r, gpu=args.gpu), f, sort_keys=False, width=1000)
            print(path)


if __name__ == '__main__':
    main()
