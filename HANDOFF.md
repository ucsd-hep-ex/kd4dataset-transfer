# Handoff: take over with kubectl access

> Status 2026-12-25: Steps 0 to 4 are done (smoke, sanity gate passed, `kd1m` met its rule: KD helps at 1M jets).
> Step 5 (`kd10m`, `base10m`) is queued. The "Where things stand" section below describes 2026-12-23 and is
> kept for history; current state is in the State section of `CLAUDE.md` and in `results/findings.md`.

Written 2026-12-23 by a cloud session that had no kubectl, no GPU and no push access. Everything below
that needs the cluster is untested there and marked as such. Read `CLAUDE.md` first for layout and rules,
then follow the steps here in order.

If you are a Claude Code session: start in the repository root, read this file, `CLAUDE.md`,
`results/findings.md` and `results/prereg/2026-12-23-gpu-plan.md`, then begin at Step 0.

## Where things stand

Done and verified:

- The 2025 KD results are explained (teacher never loaded, loss was not a divergence, student was not the
  reference model). Evidence with log names: `results/findings.md`.
- The teacher checkpoint is good: 85.88% accuracy on 100k real validation jets when loaded strictly.
- The new student path reproduces the public kinematics-only ParT on every score of 100k real jets.
- The kit (`networks/kd_part.py`, run registry, manifests, metrics) passes `scripts/check.sh` on the final
  commit under `uv` (torch 2.16, weaver-core 0.5.5, CPU): unit tests, an end-to-end weaver run with a
  teacher and paired students on synthetic data, and a bash run of the exact job script on synthetic data.
- CPU pilot on real jets with a small PFN student: KD beats the paired baseline at 10,000 training jets
  (+0.77 pp accuracy, 5 of 5 seeds). Details in "Pilot result" at the end of this file.

Not done:

- No GPU run of the new kit. No manifest has been applied to the cluster, not even as a dry run.
- Nothing has run on a GPU, so AMP, the teacher under autocast and multi-worker data loading are covered
  by reading the code only. The smoke run in Step 2 is the first real test of them.
- Nothing is pushed. The branch exists only in the bundle (Step 0).
- The Notion page was not updated, and the owner wants it left as it is.
- No wandb logging is wired in; logs and metrics go to the volume.

## Step 0: get the code and check it locally (10 minutes)

The branch `claude/kd-infra` is not on GitHub, because the cloud session was not allowed to push (the
Claude GitHub App has no access to the `ucsd-hep-ex` organization). It comes as `kd-infra.bundle` (base
commit `2bac2dd`, the head of `main`). If the branch is on GitHub by the time you read this, check it out
and skip the bundle.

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

`scripts/check.sh` must end with `CHECK OK` (4 minutes on 4 CPU cores in the cloud session). If it fails
on your machine, fix that before touching the cluster. Do not open a pull request unless asked.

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
- The GPU resource names. `--gpu gpu` asks for `nvidia.com/gpu` restricted to RTX 3090, A10 and RTX 4090
  (what `kube/kd-pod.yml` allowed; the list is `GENERIC_GPU_PRODUCTS` in `runs.py`). `--gpu a100` asks for
  `nvidia.com/a100`. Check that both names still exist on the cluster.
- Memory. Jobs request 32Gi with 8 CPUs and 6 data workers. That is sized for runs on up to 10M jets.
  A run on all 100M jets loads about ten times more per fetch; the 2025 jobs asked for 80Gi.

GPU limit, set by the owner on 2026-12-23: at most 2 A100s at a time, and no limit on other GPU types.
Count pending A100 pods toward the 2, as in the owner's other project. Suggested use: render with
`--gpu gpu` by default, so every run of a paired comparison lands on the same card types, and spend the
two A100s on a whole pair at a time (for example the two `sanity` runs).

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
- `KD step ...: CE=... KD=... teacher_acc=...` with `teacher_acc` at 80% or higher, `KD` positive
- no `nan` in `Train AvgLoss`; `metrics.json` exists at the end

Write down the two `avg. speed` values (training and testing). They decide how long everything else takes:
hours = samples / speed / 3600, with 51.2M training samples for a `sanity`, `kd10m` or `base10m` run
and 30.7M for a `kd1m` run, each followed by a test pass over 5M jets. The 2025 runs did 1,400 to 1,600
jets/s with one data worker; whether six workers lift that is not known.

Failures you may meet, most likely first:

| Symptom | Likely cause | What to do |
|---|---|---|
| `pip` finds no `weaver-core>=0.5` | the image's Python may be too old for it | run `python --version` and `pip index versions weaver-core` in the image; use a newer image, or rerun `scripts/check.sh` locally against the weaver version that does install before trusting it |
| import error inside weaver or torch | `pip` upgraded numpy or another package under the image's torch | happened on 2026-12-23 with the 2024 image (torch 2.0.0); fixed by switching `runs.IMAGE` to `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime`. Pinning numpy cannot work: weaver-core 0.5.5 needs numpy>=2.1 |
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

Gate: the two test accuracies differ by at most 0.5 pp. This is the experiment the project page asked for
("setting DW=0 doesn't recover the performance of purely supervised learning"), now with the reference
student. If the gate fails, stop and find out why before any KD run.

## Step 4: kd1m (ten runs, the first real test of the idea)

Note (2026-12-24): `kd1m` trains on `/kd4dt-vol/zz-kd4dt/data/train_1M_split12/`, not on `train_100M/*_000.root`.
With one file per class, weaver's per-worker file split gave each of the 6 data workers only 1 or 2 classes
(prereg amendment 1). `smoke-split-kd-s1-a100` checks the split files before `kd1m`.

```bash
uv run python -m kd4dataset_transfer.runs manifest kd1m --out queue/ --gpu gpu
```

Apply the ten manifests, both arms of a seed together. Generic GPUs have no limit; if you render with
`--gpu a100`, run one pair at a time. Then:

```bash
uv run python -m kd4dataset_transfer.runs results kd1m --save results/kd1m.json
```

The command prints every run's accuracy and AUC, each KD run's difference to its paired baseline, and
the mean over seeds. Apply the decision rule in `results/prereg/2026-12-23-gpu-plan.md` as written:
KD helps if all 5 paired differences are positive and their mean is at least +0.2 pp.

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

## Decisions made by the owner (2026-12-23)

- GPUs: at most 2 A100s at a time; no limit on other GPU types.
- Notion: leave the project page as it is. Do not edit it.
- 2026-12-27, teachers: "Let's discard that and ONLY use publicly available checkpoints from now on. Only train
  new teachers when no public checkpoints exist". "That" is the project's full-feature teacher trained on
  2025-02-17 (`.../full/ParT/20250217-025221_.../net_best_epoch_state.pt`), used by `kd1m`, `kd10m` and
  `kd10m-confirm`. Their results stay in the record, labelled as made with the retired teacher. The full-feature
  arm from now on is the public `ParT_full.pt` (`kd1m-tfullpub`; at 10M `kd10m-tfullpub`, owner's yes the same day).
  Claude's reading, put to the owner and not explicitly confirmed: teachers trained on the student's own 1M jets
  (`teacher1m-full-s1`, the `kd1m-tk1m` teacher) have no public counterpart and stay.
  The sections "Step 2: smoke run", "Step 4: kd1m" and "Step 5: kd10m and base10m" above describe launches made
  with the retired teacher; they are history, not instructions.

## Decisions made while the owner was away (from 2026-12-27; owner: "Proceed without me and record the decisions made. Discuss with codex before making decisions.")

1. 2026-12-27, next experiments after the attribution result. Codex was asked to rank six options and to look
   for an artifact behind "kin teacher much better than full teacher".
   - Codex's view: the result is probably real for these checkpoints and this recipe (same student, teacher built
     after the student with an RNG reset, features selected by name, strict loading, correct KL); it is not
     evidence that privileged features are useless in general. It flagged that the full teacher's provenance was
     unverified, that pairing is nominal and that 5 student seeds do not vary the teacher.
   - Decided (prereg amendment 9): run `kd1m-tk1m` (kin teacher trained on the student's 1M jets), `kd1m-tkinpid`
     (public 13-feature teacher) and `kd1m-tfullpub` (public full teacher), 5 seeds each, two-sided rules.
     `kd1m-tfullpub` was added by Claude after hashing showed the `kd1m` teacher is not the public `ParT_full.pt`.
   - Decided not to start without the owner: two-teacher KD, a temperature/weight screen, kin-teacher KD at 10M,
     the 100M run, the TopLandscape comparison. Building and smoke-testing the TopLandscape fine-tuning path is
     allowed.
   - Checks done instead of new runs: test predictions are made in eval mode without a teacher and the five
     `kd1m-tkin` accuracies differ (73.894% to 73.918%), so the gain is not a teacher leaking into inference.
     Final KD term and student-teacher agreement on training batches (seed 3 logs): full teacher 0.301 and 82.3%,
     1M full teacher 0.269 and 82.6%, kin teacher 0.024 and 93.9%. Under this recipe the trained students match
     the kin teacher far more closely than the full-feature teachers. That the full-feature targets cannot be
     predicted from kinematics is a hypothesis consistent with this, not something these numbers establish.
   - Codex could not verify: the checkpoints on the volume and their provenance, train/test event overlap, the
     deployed code of each run, the kinpid checkpoint, the TopLandscape data and recipe. It read tests but did not
     run them.
   - GPU policy while away: A100s only, at most 7 pods, each run submitted once, pending pods wait, no copies.
     Superseded by the owner on 2026-12-27: `kd1m-tfullpub` on generic GPUs, and A100s up to the namespace quota
     (notes at the end of the prereg). Each run is still submitted once, with no copies.

2. 2026-12-27, TopLandscape fine-tuning path (allowed by "What follows" and amendment 9; Codex agreed it may be
   built without the owner, the comparison itself may not be run).
   - Built: `networks/finetune_part.py` (the upstream fine-tune model; the pretrained backbone is loaded by the
     network file and anything but the old and new heads failing to match is an error, where upstream's
     `--load-model-weights` only logs it), `configs/data/top_kin.yaml` (the volume's copy, same features and
     standardisation as `JetClass_kin.yaml`), `Run.dataset='top'` (data arguments of upstream
     `train_TopLandscape.sh`), `metrics.py --task top` (accuracy, AUC, rejection at 50% and 30%).
   - Smoke run `smoke-top-ft-kin-s1` (public `ParT_kin.pt`, 2 short epochs) on an L40/L40S card. Not a result.
   - Found while testing: the public checkpoints use the attention key names of an older torch; torch converts
     them while loading. A first version of the loader compared key names itself and would have rejected
     `ParT_kin.pt`; it now judges by what `load_state_dict` reports. On the real `ParT_kin.pt` and on a real
     `kd_part.py` student the loaded backbone equals `kd_part.load_teacher`'s strict load, tensor by tensor.
   - Not done: no end-to-end test on synthetic TopLandscape data in `scripts/check.sh`; the cluster smoke run is
     the end-to-end check. The comparison protocol (which students, seeds, rule) is left for the owner.

3. 2026-12-27, launch gate for the 13-feature teacher. Amendment 9 required `ParT_kinpid.pt` to score above
   80%; that number was Claude's guess. It scores 79.11%. Codex was asked whether to correct the gate or hold the
   group: correct it, for kinpid only, as an adaptive launch-check correction made before any outcome of the group
   exists; keep the public full teacher's gate (near 86%). Recorded in the prereg note on amendment 9, with the
   evidence that the 13-feature path is fed correctly. `kd1m-tkinpid` goes ahead; `kd1m-tfullpub` waits for its
   own score.

## Open decisions for the owner

1. wandb: not wired in. If wanted, the key must come from a cluster secret, never from a manifest.
2. Whether the aim is a paper claim. That needs 5 seeds per comparison and the transfer test on
   TopLandscape, which is not registered yet.

## Pilot result (CPU, small PFN student, real jets)

Preregistered in `results/prereg/2026-12-23-pilot-cpu.md` (with one amendment, made before any KD run
existed). Student: PFN, 84,874 parameters, 7 kinematic features. Teacher: the project's full-feature ParT,
logits cached. Test: 100,000 real validation jets. Paired by seed. Source: `results/pilot_cpu/runs.jsonl`,
summary in `results/pilot_cpu/report.txt`.

| Training jets | Seeds | Baseline accuracy | KD accuracy (`dw=0.9, T=1`) | Paired difference | Per seed |
|---|---|---|---|---|---|
| 10,000 | 5 | 54.33% (seed spread 0.16 pp) | 55.10% | +0.77 pp | +0.70 pp +0.81 pp +0.77 pp +0.91 pp +0.66 pp |
| 100,000 | 3 | 58.53% (seed spread 0.04 pp) | 58.64% | +0.11 pp | +0.08 pp +0.16 pp +0.08 pp |

- 10,000 jets: the rule is met (all 5 differences positive, mean at least +0.2 pp). KD helps a
  kinematics-only student when data is scarce. AUC moves the same way, +0.0029, 5 of 5 positive.
- 100,000 jets: descriptive only, by the amendment. The difference is about the size of the sampling
  error of a paired difference on 100,000 test jets (roughly 0.1 pp, an estimate, not measured), so it is
  not distinguishable from zero. Both arms had their best epoch at or next to the last one, so this size
  was limited by the 15-epoch budget, not by data. It neither confirms nor rules out that the gain shrinks
  with data.
- What this does not show: anything about a ParT student, about 1M jets or more, or about transfer to
  another dataset. The baseline was calibrated (batch size and epochs) on the baseline arm only; the KD
  arm got no tuning.

Consequence for the plan: the first gate of the GPU plan is met, so `kd1m` is worth its GPU hours after
`smoke` and `sanity`.

## 2026-12-29: decisions made under "Go ahead. Don't wait on me for decisions"

- Built `scripts/alignment.py` and ran it locally on the 1M runs (4 arms, seeds 1 and 2, 10 epochs, 60,000 test
  jets). Codex reviewed it twice; its four findings were fixed before the final run.
- Reported the alignment analysis as exploratory: it mostly tracks student accuracy; the probes and the gradient
  cosine are not used.
- Softened three sentences in `results/findings.md` that Codex flagged as causal.
- Mechanism analysis tables are in `results/investigation/mechanism_results/`; its scripts were not reviewed by
  Codex and are kept outside the repository, in the owner's outputs folder.
- Not launched: mixed targets and hard-argmax targets. They need new loss code, a prereg amendment and a Codex
  read first.
- 2026-12-29 20:35Z, prereg amendment 13: a KD setting screen at 1M jets (T=2 and T=4 at `dw=0.9`; `dw=0.5` at
  T=1; seeds 1 to 3), matched for the public kin and full teachers, 18 runs on generic GPUs (groups
  `kd1m-tkin-hp`, `kd1m-tfullpub-hp`). This overrides amendment 9, which left a temperature/weight screen to the
  owner; the screen is matched for both teachers instead of the full teacher only, as amendment 9 required.
  Codex read it before launch: no code defect; the rule wording was tightened on its advice (an inconclusive
  cell is "not established", a separate rule for a change of the gap, and the screen is stated not to separate
  the "noise" from the "too sharp" reading).
  All 18 submitted at 20:55Z after `scripts/check.sh` passed. Their code ConfigMap is `b583ea94fa`; the
  reference cells ran with `00b2eb18e0`. `kd_part.py` is byte-identical in both (sha256 6b69845f..., checked
  against the copies in the reference runs' `code/` folders); the hash differs through files these runs do not
  execute differently (fine-tuning and resume code added since).
  Read at 01:10Z on 2026-12-31 with all 18 runs in (`results/findings.md`, section of 2026-12-30): the kin
  teacher is better at all three settings, so the ordering holds across the screened settings.
- 2026-12-31 15:30Z: all four 100M runs finished and were read together (amendment 12; `results/findings.md`,
  section of 2026-12-31). No KD gain and no teacher difference is visible with one seed.
- 2026-12-31 17:10Z: the owner asked for two more 100M seeds. Prereg amendment 14 and 8 registry entries
  (`base100m-dw0-s2/s3`, seeds 2 and 3 of the three `kd100m-*` groups), Codex read before the push (no registry
  or gating defect; wording and one test tightened on its advice). Not yet submitted: the namespace quota was at
  25 of 26 A100s. Each run is submitted once with `runs manifest <id> --out queue/ --gpu a100` when that leaves
  at least 2 A100s of the quota free; the status page's run list is already re-exported for these ids.
  First submission: `base100m-dw0-s2` at 2027-01-01 01:30Z (namespace at 23 of 26 before it); the other 7 wait.
  `kd100m-tkin-dw0.9-t1-s2` was submitted about 02:30Z, landed on `ren-gp-argo-01.madren.org` and stalled as its
  seed-1 copy did: `train.log` unchanged from 02:55Z (start-up lines only, no epoch), volume reads at 86 kB/s, GPU
  at 0%. Under the standing approval its Job was deleted and re-created at 03:56Z, unchanged except for a
  nodeAffinity excluding that node. No training had happened, so nothing is lost; the run restarts from scratch
  and its folder's first attempt is kept as `.interrupted-*`. Later submissions carry the same nodeAffinity.
- 2026-12-29 12:40Z: `kd100m-tkin-dw0.9-t1-s1` made no progress for 85 minutes after starting on
  `ren-gp-argo-01.madren.org` (volume reads under 1 MB/s from that node, 62 MB/s from a healthy one). With the
  owner's OK its Job was deleted and re-created with the same command plus a nodeAffinity that excludes this
  node; nothing had been saved. Owner also approved handling later stalls of this kind the same way without
  asking. The other pending A100 jobs do not have the exclusion.
- 2026-12-29 16:40Z: `kd100m-tkinpid-dw0.9-t1-s1` started on the same slow node (`ren-gp-argo-01.madren.org`) at
  15:34Z and stalled the same way (no step in 63 minutes, a 100 MB read did not finish in 90 s). Handled under
  the owner's standing approval: Job deleted and re-created with the same command plus the node exclusion.
  The two pending seed-1 10M jobs still lack the exclusion.
