# Handoff: take over with kubectl access

Written 2026-12-23 by a cloud session that had no kubectl, no GPU and no push access. Everything below
that needs the cluster is untested there and marked as such. Read `CLAUDE.md` first for layout and rules,
then follow the steps here in order.

If you are a Claude Code session: start in the repository root, read this file, `CLAUDE.md`,
`results/findings.md` and `results/prereg/2026-12-23-gpu-plan.md`, then begin at Step 0.

## Where things stand

Done and verified:

- The 2025 KD results are explained (teacher never loaded, loss was not a divergence, student was not the
  reference model). Evidence with log names: `results/findings.md`.
- The teacher checkpoint is good: 0.8588 accuracy on 100k real validation jets when loaded strictly.
- The new student path reproduces the public kinematics-only ParT on every score of 100k real jets.
- The kit (`networks/kd_part.py`, run registry, manifests, metrics) passes its unit tests, an end-to-end
  weaver run on synthetic data, and a bash run of the exact job script on synthetic data.
- CPU pilot on real jets with a small PFN student: see "Pilot result" at the end of this file.

Not done:

- No GPU run of the new kit. No manifest has been applied to the cluster, not even as a dry run.
- `scripts/check.sh` as a whole has not been run under `uv` (the end-to-end part ran in a separate conda
  environment with torch 2.15; under `uv`, torch 2.16, only the unit tests ran). Step 0 closes this.
- Nothing is pushed. The branch exists only in the bundle (Step 0).
- The Notion page was not updated. No wandb logging is wired in; logs and metrics go to the volume.

## Step 0: get the code and check it locally (10 minutes)

The branch `claude/kd-infra` is not on GitHub, because the cloud session was not allowed to push. It
comes as `kd-infra.bundle` (base commit `2bac2dd`, the head of `main`).

```bash
git clone https://github.com/ucsd-hep-ex/kd4dataset-transfer.git
```

```bash
cd kd4dataset-transfer && git fetch /path/to/kd-infra.bundle claude/kd-infra:claude/kd-infra && git checkout claude/kd-infra
```

```bash
git push -u origin claude/kd-infra
```

```bash
uv sync --extra dev
```

```bash
scripts/check.sh
```

`scripts/check.sh` must end with `CHECK OK` (about 7 minutes on a laptop CPU). If it fails, fix that
before touching the cluster. Do not open a pull request unless asked.

## Step 1: cluster preflight (5 minutes, nothing is launched)

```bash
kubectl config view --minify -o jsonpath='{..namespace}'
```

```bash
kubectl get pvc kd4dt-vol
```

```bash
kubectl get jobs,pods,configmaps -l app=zz-kd4dt
```

```bash
uv run python -m kd4dataset_transfer.runs manifest smoke --out queue/ --gpu gpu
```

```bash
kubectl apply --dry-run=server -f queue/zz-kd4dt-smoke-kd-s1.yaml
```

Things the cloud session could not check and you should:

- The namespace. The manifests carry none and use the current context, like the 2024 files in `kube/`.
- The GPU resource. `--gpu gpu` asks for `nvidia.com/gpu` restricted to RTX 3090, A10 and RTX 4090 (what
  `kube/kd-pod.yml` allowed). `--gpu a100` asks for `nvidia.com/a100`. Ask the owner which to use and
  what the cap on concurrent GPUs is; until told, keep to 4 at a time, pending pods included.
- Memory. Jobs request 32Gi with 8 CPUs and 6 data workers. That is sized for runs on up to 10M jets.
  A run on all 100M jets loads about ten times more per fetch; the 2025 jobs asked for 80Gi.

## Step 2: smoke run (one GPU, minutes)

```bash
kubectl apply -f queue/zz-kd4dt-smoke-kd-s1.yaml
```

```bash
kubectl logs -f job/zz-kd4dt-smoke-kd-s1
```

It trains a ParT student with KD for 400 steps on 1M jets and tests on 1M jets. Outputs go to
`/kd4dt-vol/zz-kd4dt/runs/smoke-kd-s1/`, readable at
https://kd4dt-vol.nrp-nautilus.io/zz-kd4dt/runs/smoke-kd-s1/. Pass criteria (also in the prereg file):

- `Teacher: arch=part, 235 tensors loaded strictly from ...`
- `KD step ...: CE=... KD=... teacher_acc=...` with `teacher_acc` at 0.80 or higher, `KD` positive
- no `nan` in `Train AvgLoss`; `metrics.json` exists at the end

Write down the two `avg. speed` values (training and testing). They decide how long everything else takes:
hours = samples / speed / 3600, with 51.2M training samples for a `sanity`, `kd10m` or `base10m` run
and 30.7M for a `kd1m` run, each followed by a test pass over 5M jets. The 2025 runs did 1,400 to 1,600
jets/s with one data worker; whether six workers lift that is not known.

Failures you may meet, most likely first:

| Symptom | Likely cause | What to do |
|---|---|---|
| `pip` finds no `weaver-core>=0.5` | the image's Python may be too old for it | run `python --version` and `pip index versions weaver-core` in the image; use a newer image, or rerun `scripts/check.sh` locally against the weaver version that does install before trusting it |
| import error inside weaver or torch | `pip` upgraded numpy or another package under the image's torch | pin the offending package in `SETUP` in `kd4dataset_transfer/runs.py` |
| `teacher accuracy on training batches is ...` and abort | teacher path or data config wrong | check the paths in `NRP` in `runs.py` against the volume; never lower the guard |
| pod `OOMKilled` | data workers hold too much | lower `num_workers` in `NRP` or raise `memory_gi` in `manifest()` |
| CUDA out of memory | 24 GB card with student and teacher at batch 512 | not expected, since ParT trained at batch 512 in 2025 and the teacher runs without gradients; if it happens, use a larger card, do not change the batch size of one arm only |

A failed attempt leaves `<run id>.interrupted-<timestamp>` on the volume and the job retries from scratch
(up to 3 attempts). To rerun a run that finished, move its directory away first; the job script skips a
run whose `metrics.json` exists. Changing `SETUP`, `NRP` or resources does not change a run's identity;
changing anything in its registry entry does, and the snapshot test will refuse it.

## Step 3: sanity (two GPUs)

```bash
uv run python -m kd4dataset_transfer.runs manifest sanity --out queue/ --gpu gpu
```

```bash
kubectl apply -f queue/zz-kd4dt-sanity-ref-kin-s1.yaml -f queue/zz-kd4dt-sanity-dw0-s1.yaml
```

```bash
uv run python -m kd4dataset_transfer.runs results sanity --save results/sanity.json
```

Gate: the two test accuracies differ by at most 0.005. This is the experiment the project page asked for
("setting DW=0 doesn't recover the performance of purely supervised learning"), now with the reference
student. If the gate fails, stop and find out why before any KD run.

## Step 4: kd1m (ten runs, the first real test of the idea)

```bash
uv run python -m kd4dataset_transfer.runs manifest kd1m --out queue/ --gpu gpu
```

Apply the ten manifests within the GPU cap, both arms of a seed together. Then:

```bash
uv run python -m kd4dataset_transfer.runs results kd1m --save results/kd1m.json
```

The command prints every run's accuracy and AUC, each KD run's difference to its paired baseline, and
the mean over seeds. Apply the decision rule in `results/prereg/2026-12-23-gpu-plan.md` as written:
KD helps if all 5 paired differences are positive and their mean is at least +0.002.

## Step 5: kd10m and base10m (eight runs), only if Step 4 says KD helps

```bash
uv run python -m kd4dataset_transfer.runs manifest kd10m base10m --out queue/ --gpu gpu
```

`kd10m` is a one-seed screen over weight and temperature. Choose by validation accuracy
(`Epoch #..: Current validation metric` in `train.log`), register the chosen setting at seeds 2 and 3 as
new runs, run `uv run python tests/update_snapshot.py`, and compare as the prereg file says.

## After each step

- Append the numbers to `results/findings.md` with the run ids, commit the saved JSON, update the
  "State" section of `CLAUDE.md`, and push.
- Delete finished jobs and their ConfigMaps: `kubectl delete job,configmap -l app=zz-kd4dt` (only when no
  job of the project is still running; ConfigMaps are shared by jobs rendered from the same code).
- Tell the owner the result against the decision rule, in plain words, before starting the next step.

## Monitoring

- `kubectl logs -f job/<name>`, or without kubectl:
  `https://kd4dt-vol.nrp-nautilus.io/zz-kd4dt/runs/<run id>/train.log`.
- Lines worth watching: `avg. speed`, `KD step`, `Train AvgLoss`, `Epoch #..: Current validation metric`,
  `Test metric`.
- Finished jobs disappear from the cluster after a day; everything needed is on the volume.

## Queue runner

The owner has a queue script from another project that applies manifests from a `queue/` directory in
name order under a GPU cap. Files here are named after their job (`zz-kd4dt-<run id>.yaml`), one ConfigMap
and one Job per file. The cloud session never saw that script, so check two things before using it: which
GPU resource name it counts, and whether it expects a job-name prefix other than `zz-kd4dt-`.

## Open decisions for the owner

1. GPU type and the cap on concurrent GPUs for this project.
2. wandb: not wired in. If wanted, the key must come from a cluster secret, never from a manifest.
3. Whether to update the Notion page with the diagnosis (its status callout still says the `DW=0`
   question is open; it is answered in `results/findings.md`).
4. Whether the aim is a paper claim. That needs 5 seeds per comparison and the transfer test on
   TopLandscape, which is not registered yet.

## Pilot result (CPU, small PFN student, real jets)

PILOT_RESULT_PLACEHOLDER
