# kd4dataset-transfer

Distill a Particle Transformer that sees all 17 particle features (kinematics, particle ID, track
displacement) into a student that sees only the 7 kinematic ones, on JetClass, so the student transfers to
datasets without the extra features (TopLandscape, QuarkGluon). Project page: Notion, "Knowledge
Distillation for Dataset Transfer".

## State (update this section when it changes)

- 2026-12-23: kit rebuilt from scratch on upstream weaver; `scripts/check.sh` passes under `uv` on CPU.
- The 2025 KD results (student stuck at 70% for every temperature and weight) are explained and must not be
  cited as evidence about KD. See "What went wrong in 2025".
- CPU pilot (PFN student, real jets): KD beats the paired baseline at 10,000 training jets, +0.77 pp accuracy,
  5 of 5 seeds; at 100,000 jets the difference (+0.11 pp, 3 seeds) is within noise. Not a result for a paper.
- 2026-12-24: `smoke-kd-s1-a100` passed on an A100 (teacher loaded strictly, teacher_acc 87%, KD loss
  positive and falling, no nan, metrics.json written; 5,215 training jets/s). Image switched to
  `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime`. `kd1m` now trains on split files (prereg amendment 1).
- 2026-12-24: `sanity` gate passed (reference 73.629%, `dw=0` path 73.662% test accuracy on 5M jets).
  `kd1m` (10 runs) queued on 3090/A10/4090 cards since 2026-12-24 04:20Z; evicted jobs are resubmitted unchanged.
- 2026-12-25: `kd1m` meets the preregistered rule: KD (`dw=0.9, T=1`) beats the paired baseline at all 5 seeds,
  mean +0.54 pp test accuracy (72.02% vs 71.48%). Next step by the plan: `kd10m` with `base10m`.
  `HANDOFF.md` has the commands;
  `results/prereg/2026-12-23-gpu-plan.md` has the gates.
- 2026-12-26: `kd10m` screen picked `dw=0.9, T=1` (prereg amendment 7). Confirmation at seeds 2 and 3: both
  positive, mean +0.194 pp, just under the +0.2 pp rule, so "not established at 10M" (3 of 3 seeds positive,
  about +0.2 pp). Control `kd1m-t1m` (teacher trained on the student's 1M jets): +0.27 pp, about half of the
  `kd1m` gain. Open confounders (baseline overfitting, attribution to the extra features) are in
  `results/findings.md`. Whether to go on to 100M jets is the owner's decision.
- 2026-12-27: owner chose attribution at 1M before any more scaling (prereg amendment 8): `kd1m-tkin` (KD from
  the public `ParT_kin.pt`) and `ls1m` (label smoothing 0.1, no teacher), 5 seeds each, on 3090/A10/4090 cards.
  Result (`results/attribution1m.json`): kin-teacher KD 73.90% (+2.42 pp over baseline, 5 of 5), full-teacher KD
  72.02% (+0.54 pp), label smoothing +0.04 pp. The extra features are not shown to add anything; the
  kinematics-only teacher is the better teacher at every seed. Next step is the owner's decision.
- 2026-12-27, owner away about two days ("Proceed without me and record the decisions made. Discuss with codex
  before making decisions."). Decisions are logged in `HANDOFF.md`, "Decisions made while the owner was away".
  Prereg amendment 9 (teacher grid at 1M): `kd1m-tk1m` (5 runs) and `kd1m-tkinpid` seeds 1, 2 submitted on A100s
  on 2026-12-27. Plan at that time, now superseded (never more than 7 A100 pods, each run once, no copies): the rest of `kd1m-tkinpid`, then `kd1m-tfullpub` seeds 1 to 5 (its gate passed: `ParT_full.pt` scores
  86.046%), then `kd10m-tfullpub` seeds 1 to 3 (prereg amendment 10, owner's yes on 2026-12-27). Later the same day the owner
  asked for the attribution rerun with the public teacher and lifted the A100 cap to the namespace quota: all of
  these are now submitted (`kd1m-tfullpub` on generic GPUs, the rest on A100s). The order and the
  cap are in `/tmp/claude-1000/s/656786337853/scratchpad/topup.py`, run at each hourly check. Do not use AskUserQuestion
  while the owner is away. TopLandscape fine-tuning path built; only `smoke-top-ft-kin-s1` is launched, and the
  transfer comparison is the owner's to design.
- 2026-12-28: `kd10m-tfullpub` (public `ParT_full.pt`, 10M jets, seeds 1 to 3): 3 of 3 positive, mean +0.219 pp,
  rule of amendment 10 met by 0.019 pp. Public teachers at 1M, gain over baseline (5 of 5 each): kin +2.42 pp,
  13-feature +1.27 pp, full +0.59 pp; fewer-feature teacher better by both two-sided rules (G -1.16 pp, H -1.84 pp).
  The public and retired full teachers behave alike (+0.05 pp). Teachers matched at 1M jets (`kd1m-tk1m` against
  `kd1m-t1m`): kin teacher better at 5 of 5, E mean -0.24 pp.
- 2026-12-29 (owner: "Run the 10M version of this, then 100M"): `kd10m-tkin` and `kd10m-tkinpid`, seeds 1 to 3,
  submitted on A100s (amendment 11; the full arm is the finished `kd10m-tfullpub`). 100M, one seed first
  (amendment 12): `base100m-dw0-s1` and `kd100m-{tkin,tkinpid,tfullpub}-dw0.9-t1-s1`, about 2 days each, 80Gi,
  jobs resume after their last validated epoch (`kd4dataset_transfer/resume.py`). Submit them only after
  `smoke-100m-s1` has passed, as A100s free up; report the number of resumes with each result.
- 2026-12-29: exploratory investigation of why teachers with more input features give smaller gains
  (`results/findings.md`, last section; `scripts/alignment.py`, `results/alignment_1m.json`,
  `results/investigation/`). Best-supported explanation: the part of a richer teacher's output that kinematics
  cannot predict acts as noise on the targets. Student-teacher alignment mostly tracks student accuracy. Proposed
  tests with mixed or hard-argmax targets are not launched and need new loss code and a prereg amendment.
- 2026-12-29 20:55Z: prereg amendment 13, decided under "Don't wait on me for decisions": a KD setting screen at
  1M jets matched for the public kin and full teachers (T=2, T=4 at `dw=0.9`; `dw=0.5` at T=1; seeds 1 to 3;
  groups `kd1m-tkin-hp`, `kd1m-tfullpub-hp`). All 18 runs submitted on generic GPUs. Read them only when all 18
  have metrics, per setting, with the rules of amendment 13 (not from the status page's pooled group line).
- 2026-12-29 23:40Z: 10M teacher comparison read (amendment 11, `results/teachers10m.json`): gains kin +0.567 pp,
  13-feature +0.371 pp, full +0.219 pp, each 3 of 3. Full minus kin -0.348 pp (more-feature teacher worse by the
  rule); 13-feature minus kin -0.196 pp (3 of 3 negative, misses the -0.2 pp threshold: no difference shown).
  Same order as at 1M at every seed.
- 2026-12-31 01:10Z: KD setting screen read (amendment 13, `results/kd1m_hp_screen.json`): full minus kin is
  -1.979 pp at `T=2`, -2.081 pp at `T=4`, -0.923 pp at `dw=0.5` (reference -1.840 pp), each 3 of 3: the ordering
  holds across the screened settings. Gap larger at `T=4`, smaller at `dw=0.5` (the kin arm loses 1.05 pp there;
  the full arm shows no change at any setting). The "noise" reading fits, the "too sharp" reading does not.
- 2026-12-31 15:30Z: 100M teacher comparison read (amendment 12, one seed, `results/teachers100m.json`): baseline
  74.544%; gains kin -0.064 pp, 13-feature -0.009 pp, full +0.014 pp; full minus kin +0.078 pp. Every difference
  is below 0.1 pp: no difference visible with one seed.
- 2026-12-31 17:10Z (owner: "yes" to two more 100M seeds): prereg amendment 14, seeds 2 and 3 of the four 100M
  runs registered (8 runs). `base100m-dw0-s2` was submitted 2027-01-01 01:30Z; the other 7 wait for quota. Submit seed 2 first, then
  seed 3, keeping 2 A100s of the quota free. Read only when all 8 have metrics, with the three-seed rule.
- 2026-12-30 03:05Z (owner: "submit on other gpu types"): `smoke-top-ft-kin-s1` waited 51 h for an L40, so copies
  `-gpu` (3090/A10/4090) and `-a6000` were submitted. The A6000 copy ran and counts (`CHOSEN`); the two unstarted jobs
  were deleted. Smoke passed: 233 backbone tensors loaded strictly, 2 short epochs, `metrics.json` written (86.89%
  test accuracy after 102,400 training jets; not a result). The fine-tuning path now works end to end on the cluster.
- Findings so far are in `results/findings.md` (numbers there come from logs, with the log named).

## Layout

- `networks/kd_part.py`: the only network file for KD and its baseline. Options are documented at its top.
- `networks/example_ParticleTransformer.py`: upstream ParT network, unchanged, for reference runs.
- `configs/data/JetClass_{full,kin}.yaml`: upstream data configs, unchanged. KD runs always use `full`;
  the student picks its features by name.
- `kd4dataset_transfer/registry.py`: every run. `runs.py`: command builder and Kubernetes manifests.
  `metrics.py`: accuracy, AUC, rejections from prediction files. `synth.py`: synthetic JetClass-like files.
- `networks/finetune_part.py` with `configs/data/top_kin.yaml`: TopLandscape fine-tuning of a JetClass kin backbone
  (upstream `ParT-FineTune` recipe, backbone loaded strictly). `networks/example_ParticleTransformer_finetune.py`
  is the upstream file, unchanged. Runs use `Run.dataset='top'`; metrics with `metrics.py --task top`.
- `scripts/check.sh`: unit tests, an end-to-end weaver run and a bash run of the job script, all on
  synthetic data (about 4 minutes on 4 CPU cores).
- `scripts/daily_report.py`: the daily page and the hourly `--check`. `scripts/report_figures.py`: its result tables
  and figures, also written to `results/figures/` (svg, pdf, png, csv, tex) for a paper. Numbers of a comparison
  appear only when the prereg allows it to be read (`HOLD` in that file); add new whole-set comparisons there.
- `scripts/pilot_cached_kd.py`, `scripts/trim_root.py`: CPU pilot with cached teacher logits.
- `results/prereg/`: decision rules written before runs. `results/`: findings and small result tables.
- `kube/`: the 2024 pod and volume manifests (kept for reference).

## Commands

```bash
uv sync --extra dev
scripts/check.sh                                              # before every launch and after every change
uv run python -m kd4dataset_transfer.runs list
uv run python -m kd4dataset_transfer.runs cmd sanity-dw0-s1
uv run python -m kd4dataset_transfer.runs manifest sanity --out queue/ --gpu gpu
uv run python -m kd4dataset_transfer.runs results kd1m --save results/kd1m.json   # reads metrics.json from the volume
uv run python tests/update_snapshot.py                        # after adding runs to the registry
```

## Rules

- A run is its registry entry. Never edit a launched run; add a new id. `tests/test_metrics_and_runs.py`
  fails if a registered command changes.
- Every comparison is paired: same `seed`, same data config, same loop; arms differ only in
  `distill_weight` and `temp` (and, for the 1M attribution runs, the teacher or `label_smoothing`). The
  baseline of a KD run is the `distill_weight=0` run through `kd_part.py` without label smoothing.
- Teachers (owner, 2026-12-27): only publicly available checkpoints (`ParT_full.pt`, `ParT_kinpid.pt`, `ParT_kin.pt`
  under `/kd4dt-vol/AlexTestScripts/particle_transformer/models/`). Train a teacher only where no public one
  exists (so far: teachers trained on the student's own 1M jets). The project's 2025 full-feature teacher is
  retired: `kd1m`, `kd10m` and `kd10m-confirm` used it, so report those as "retired project teacher" and do not
  build new comparisons on them. New runs name their checkpoint in `options`; never set `needs_teacher`.
- Write the decision rule in `results/prereg/` before launching. Report exploratory arms as exploratory.
- Numbers come from `metrics.json` (rescored from `pred.root`, collected with the `results` command) or
  from a named log line, never from memory. A KD run is compared with `runs.baseline_of(run)` only.
- Every option of `kd_part.py` has a test. Add the test with the option.
- A KD run must log `Teacher: ... tensors loaded strictly` and `KD step ...: teacher_acc=` near 86%
  (near 74.5% with the kinematics-only teacher, `teacher_features=kin`).
  The run aborts by itself if teacher accuracy is below 50% after 200 steps; do not lower that guard on
  real data.
- Kubernetes objects are named `zz-kd4dt-*`. Logs and outputs go to the volume, because finished jobs
  disappear after a day.
- No keys or tokens in the repository, in manifests or in chat.
- GPU limit (owner, 2026-12-23): at most 2 A100s at a time, pending pods included; no limit on other GPU
  types. Render with `--gpu gpu` unless a whole pair fits on the two A100s.
  Temporary (owner, 2026-12-24): 5 more A100s, 7 in all, until the owner says stop.
  Owner, 2026-12-27: "U can use more a100s. Just keep the total under the namespace quota". The quota is 26 A100s
  for all of `cms-ml`, waiting pods included (`kubectl get resourcequota`; table by user at
  https://collide2v-data.nrp-nautilus.io/status/). Check it before every A100 submission and leave 2 free for
  other users (Claude's choice).
- Do not edit the Notion project page (owner, 2026-12-23). Results go to `results/findings.md`.

## Compute (NRP Nautilus)

- Volume `kd4dt-vol`, mounted at `/kd4dt-vol`; readable from outside at https://kd4dt-vol.nrp-nautilus.io/
  (directory listings and files, read-only). This is how to read logs without kubectl.
- Image `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime` (`runs.IMAGE`, override with `manifest --image`); the job
  script installs `weaver-core==0.5.5` from PyPI. The 2024 image `jmduarte/hbb_interaction_network` has torch 2.0.0
  and fails with weaver-core 0.5.5 (numpy 2 ABI, `torch._dynamo`); smoke-kd-s1 died on it on 2026-12-23.
  The 2024 pod manifest (`kube/kd-pod.yml`) allowed single RTX 3090, 4090 or A10 cards.
- Data: `/kd4dt-vol/JetClass/Pythia/{train_100M,val_5M,test_20M}` (100k jets per file, one class per file).
  weaver gives each data worker a disjoint slice of the sorted file list, so a training set with few files
  per class starves workers of classes. `kd1m` uses `/kd4dt-vol/zz-kd4dt/data/train_1M_split12/` (the 10
  `*_000.root` files cut in 12 pieces each by `scripts/split_root.py`; `Run.train_dir`, `Site.derived_dir`).
- Retired teacher (not for new runs; see Rules): `/kd4dt-vol/AlexTestScripts/particle_transformer/training/JetClass/Pythia/full/ParT/20250217-025221_example_ParticleTransformer_ranger_lr0.001_batch512/net_best_epoch_state.pt`
  (85.88% accuracy on 100k validation jets when loaded strictly; 86.031% on the 5M test jets `test_20M/*_10[0-4].root`,
  `results/teacher100m_test5m.json`). Public teachers on the same 5M test jets: `ParT_full.pt` 86.046%,
  `ParT_kinpid.pt` 79.110%, `ParT_kin.pt` 74.547% (`results/partfull_public_test5m.json`, `partkinpid_test5m.json`,
  `partkin_test5m.json`).
- New outputs: `/kd4dt-vol/zz-kd4dt/runs/<run id>/` with `train.log`, `weaver.log`, `pred.root`,
  `metrics.json`, `run_meta.json` and a copy of the code that ran.
- Status page: https://kd4dt-vol.nrp-nautilus.io/zz-kd4dt/status/ (runs in progress, A100 quota, paired results per
  group), rewritten every 5 minutes by the CronJob `zz-kd4dt-status` (`scripts/status_page.py`, `kube/status.yaml`).
  The page is public. After adding runs to the registry, re-run the two deploy lines at the top of
  `kube/status.yaml`, or the new runs will not appear.
- A manifest is a ConfigMap with the code plus a Job, so a launch does not depend on the repository being
  pushed. `--gpu` picks the resource: `a100`, `rtxa6000`, `gpu` (generic, restricted to those three card
  types) or `l40` (L40 and L40S, 48 GB). No node offers `nvidia.com/a40`, so there is no `a40` option.
- 2025 throughput: 1,400 to 1,600 jets/s for the small KD student with one data worker and one CPU. New
  manifests ask for 8 CPUs and 6 workers; check the `avg. speed` log line in the first minutes of a run.
- Launch from a machine with kubectl: `kubectl apply -f queue/<file>.yaml`. Files in `queue/` are named
  after their job, so a queue runner that applies manifests in name order works unchanged.

## What went wrong in 2025 (all confirmed in the logs on the volume)

1. The teacher never loaded. Its weights were loaded with `strict=False` under a wrapper that prefixed every
   key with `teacher_model.`; the log of every KD run lists 229 missing keys. Logged teacher validation
   accuracy: 10%, AUC 0.511.
2. The loss was not a KL divergence: `KLDivLoss` was called with probabilities where it expects
   log-probabilities and with the arguments swapped, which gives the negative training losses in the logs
   (about -21.47 at T=10).
3. The student was not the reference model: 3 layers, 1 class-attention layer, no pair embedding
   (0.93M parameters against 2.14M). That alone explains 70% against 74.55%, including at
   `distill_weight=0`, which was plain cross-entropy on the small student.
4. The adapter that fed the teacher from kinematics-only input put `part_deta` and `part_dphi` in the
   `part_charge` and `part_isChargedHadron` slots.
5. PFN through the KD path: a PFN checkpoint was given as the weights of a ParT teacher (229 missing keys),
   the student saw all 17 features, and the run used lr 2e-2 where the PFN baseline used 5e-3; the loss
   went to NaN during epoch 11.

`kd_part.py` closes each of these: strict loading, a tested loss, the reference student, features selected
by name, and a teacher-accuracy guard.
