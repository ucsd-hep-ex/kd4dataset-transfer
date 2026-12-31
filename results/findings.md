# Findings

Units (owner's request, 2026-12-27): accuracies are written as percentages and accuracy differences in percentage
points (pp); AUC, losses and learning rates stay as decimals. Text written before that date was converted
mechanically from decimals (0.002 became 0.2 pp); no value changed. The decimal originals are in git history
before the commit that added this note, and the code and JSON files keep decimals.

Every number names its source. "Volume" is https://kd4dt-vol.nrp-nautilus.io/, and old logs are under
`AlexTestScripts/particle_transformer/logs/` there.

## 2026-12-23: the 2025 KD runs did not test distillation

Read from the logs of the 2025 runs, not inferred:

| What | Evidence | Log |
|---|---|---|
| Teacher weights never loaded | `Missing:` lists 229 keys, all prefixed `teacher_model.`; `Unexpected:` lists the 235 keys of the checkpoint | every `JetClass_KDParT*` log, e.g. `JetClass_KDParTDW0_20250520-153050_...log` lines 377-379 |
| Teacher was at chance | `evaluate teacher` block: `roc_auc_score` 0.511; confusion matrix puts 86 to 93% of every class into class 7 | same log, after line 454 |
| Student was not the reference ParT | `Model config` of the student: `num_layers 3`, `num_cls_layers 1`, `pair_embed_dims None` | same log, line 222 |
| `DW=0` was plain cross-entropy on that student | train loss 1.015 to 0.847, test accuracy 70.151% | same log |
| The KD loss was not a divergence | train loss between -21.47 and -21.48 for all 50 epochs; -0.704 to -0.715 in the T=2 run | `JetClass_KDParT_20250419-010113_...log`, `JetClass_KDParTTemp2_...log` |
| PFN through the KD path | teacher: 229 missing keys (a PFN checkpoint given to a ParT teacher); student on all 17 features; lr 0.02 against 0.005 for the baseline; loss NaN during epoch 11; best validation accuracy 73.10% against 76.56% for the baseline | `JetClass_KDPFN_20250629-160517_...log`, `JetClass_PFN_20250622-153825_...log` |

So the plateau at 70% for every temperature and weight is the accuracy of the small student trained with
(a distorted form of) cross-entropy and a random teacher. It says nothing about whether distillation works.
The network files on the volume (`networks/kd_ParticleTransformer*.py`) are byte-identical to the one
attached to the Notion page apart from the default temperature and weight.

## 2026-12-23: checks on real data (CPU, 100,000 validation jets, 10,000 per class from `val_5M/*_120.root`)

Rescored with `kd4dataset_transfer.metrics`; JSON files in `results/diagnostics/`.

| Model and path | Accuracy | AUC | File |
|---|---|---|---|
| Project teacher checkpoint, upstream network, full data config | 85.88% | 0.9876 | `a_teacher_upstream_full.json` |
| Public `ParT_kin.pt`, upstream network, kin data config | 74.46% | 0.9653 | `c_partkin_upstream_kin.json` |
| Public `ParT_kin.pt`, `kd_part.py` student, full data config | 74.46% | 0.9653 | `d_partkin_kdpart_full.json` |

- The teacher checkpoint is good; only its loading was broken.
- The last two rows agree on every score of every jet (maximum absolute difference 0.0), so the new
  student path, which takes the full data config and selects the kinematic features by name, is the
  reference kinematics-only model.
- Rejections at this sample size are coarse (at most 10,000 background jets per class); use the full
  `test_20M` for those.

Teacher response to the inputs the 2025 code would have fed it (20,000 jets, `results/diagnostics/teacher_inputs.txt`):

| Input to the strictly loaded teacher | Accuracy |
|---|---|
| all 17 features | 85.79% |
| 2025 adapter layout (kinematics copied into slots 0 to 6, zeros elsewhere) | 7.67% |
| kinematics in their correct slots, other features zero | 6.83% |

A full-feature teacher is unusable on kinematics-only input, in either layout. Distillation therefore has
to read the full data config so that the teacher sees real particle ID and displacement, which is what
`kd_part.py` does.

## 2026-12-23: CPU pilot, KD helps a small kinematics-only student at 10,000 training jets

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

Checks required by the preregistration: teacher accuracy on the cached training jets 86.24% (above 80%);
no run had a non-finite loss.

## 2026-12-24: first GPU runs (smoke) and two problems they found

Sources: `train.log` and `metrics.json` in `/kd4dt-vol/zz-kd4dt/runs/<run id>/`; the split in
`/kd4dt-vol/zz-kd4dt/data/train_1M_split12.log`.

1. The 2024 image (`jmduarte/hbb_interaction_network`, python 3.11.5, torch 2.0.0+cu117) cannot run
   weaver-core 0.5.5: pip installs numpy 2.4.6 under a torch built for numpy 1.x (`Failed to initialize
   NumPy: _ARRAY_API not found`), and weaver's ParticleTransformer fails on `torch._dynamo` (`smoke-kd-s1`,
   3 attempts, first log line of each `python 3.11.5 torch 2.0.0+cu117`). Image now
   `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime` (python 3.12.3, torch 2.16.0+cu132, numpy 2.5.5).
2. With one training file per class (`train_100M/*_000.root`) and 6 data workers, weaver's per-worker file
   split gives each worker 1 or 2 classes, so batches are nearly single-class. Fixed for `kd1m` by cutting
   the 10 files into 12 pieces each (1,000,000 jets in 120 files; every original branch checked equal,
   value by value). Prereg amendment 1. The 10M and 100M sets were not affected.

Smoke runs on A100s (`dw=0.5, T=1`, 400 steps on 1M jets, test on 1M jets of `test_20M/*_100.root`):

| Run | Training files | Test accuracy | Test AUC | teacher_acc (steps 50 to 400) | Training jets/s, epoch 0 / 1 | Test jets/s |
|---|---|---|---|---|---|---|
| `smoke-kd-s1-a100` | `*_000.root` (10) | 34.32% | 0.786 | 86.7% to 87.4% | 4,033 / 5,215 | 18,105 |
| `smoke-split-kd-s1-a100` | `train_1M_split12` (120) | 55.15% | 0.901 | 86.0% to 86.2% | 2,514 / 4,933 | 18,025 |

- Both pass the smoke criteria: teacher `235 tensors loaded strictly`, teacher_acc above 80%, KD term
  positive and falling, no `nan`, `metrics.json` written. AMP, the teacher under autocast and 6 data
  workers work on GPU.
- The accuracies are 400 steps of training and say nothing about KD. The 34.32% is the single-class
  batch problem; the gap to 55.15% is the size of the effect of the fix.
- The `KD step` lines are printed inside tqdm's carriage-return progress lines; split the log on `\r`
  to find them.
- Time estimates at the epoch-1 speed on an A100: about 3.0 h for a `sanity`, `kd10m` or `base10m` run
  (51.2M samples plus a 5M test), about 1.8 h for a `kd1m` run (30.7M). No number yet for RTX 3090, A10
  or 4090 cards (`smoke-kd-s1` still waiting for one).

## 2026-12-24: sanity gate passed, the new code path reproduces the reference student

Both runs: 10M training jets (`train_100M/*_00[0-9].root`), 20 epochs, test on 5M jets (`test_20M/*_10[0-4].root`),
one A100 each, image `pytorch/pytorch:2.16.0-cuda13.2-cudnn9-runtime`. Numbers from `metrics.json`, saved in
`results/sanity.json`.

| Run | Path | Test accuracy | Test AUC |
|---|---|---|---|
| `sanity-ref-kin-s1` | upstream `example_ParticleTransformer.py`, `JetClass_kin.yaml` | 73.629% | 0.96312 |
| `sanity-dw0-s1` | `kd_part.py` with `distill_weight=0`, `JetClass_full.yaml`, kinematic features selected by name | 73.662% | 0.96318 |

- Difference +0.033 pp accuracy (gate: at most 0.5 pp in either direction). Passed. The `distill_weight=0` path is
  a faithful baseline, which is the experiment the project page asked for ("setting DW=0 doesn't recover the
  performance of purely supervised learning"): with the 2025 bugs fixed, it does.
- No `nan` in either log. `sanity-dw0-s1` is also the seed-1 baseline for `kd10m`.
- Under prereg amendment 2 the A100 copy started first (05:48Z); the 3090/A10/4090 copy was deleted unstarted.

Cluster note: NRP nodes went `NotReady` repeatedly on the night of 2026-12-23/24 and evicted `kd1m` pods
(8 evictions in about 2 hours). Evictions restart a run from scratch (same seed and command); whether a restart, or a different GPU model,
reproduces the same trajectory with 6 data workers is not tested, so this adds unmeasured run-to-run variation. Manifests now
carry a `podFailurePolicy` that ignores such disruptions, and jobs that ran out of attempts through evictions
only are resubmitted unchanged (owner's OK, 2026-12-24).

## 2026-12-24: reference line, public kinematics-only ParT on the same 5M test jets

Public `ParT_kin.pt` (sha256 `a123c697...`, trained on 100M jets), upstream network, `JetClass_kin.yaml`, scored on
`test_20M/*_10[0-4].root` (5,000,000 jets, the test set of `sanity` and `kd1m`). Job `zz-kd4dt-eval-partkin-test5m-a100`,
outputs in `/kd4dt-vol/zz-kd4dt/eval/partkin-test5m-a100/`, numbers in `results/partkin_test5m.json`.

| Model | Training jets | Test accuracy | Test AUC |
|---|---|---|---|
| Public `ParT_kin.pt` | 100M | 74.547% | 0.96553 |
| `sanity-dw0-s1` | 10M | 73.662% | 0.96318 |
| `kd1m` baselines (seeds 3, 4, 5) | 1M | 71.426% to 71.519% | 0.95701 to 0.95720 |

- Agrees with the 74.46% measured on 100k validation jets. The baselines fall short of it by the amount expected
  from 10 and 100 times less training data, not from a defect (the `sanity` gate matched the upstream network at
  equal data).
- Added 2026-12-25 (prereg amendment 5): the project teacher (full features, 100M jets, sha256 `e18a6eb3...`),
  upstream network, `JetClass_full.yaml`, on the same 5M jets: accuracy 86.031%, AUC 0.98773. Job
  `zz-kd4dt-eval-teacher100m-test5m`, outputs in `/kd4dt-vol/zz-kd4dt/eval/teacher100m-test5m/`, numbers in
  `results/teacher100m_test5m.json`. Agrees with 85.88% on 100k validation jets. On identical jets the
  feature gap at 100M training jets is 86.031% - 74.547% = 11.48 pp accuracy.

## 2026-12-25: kd1m, KD helps the reference ParT student at 1M training jets (preregistered rule met)

Student: reference ParT, 7 kinematic features. Teacher: the project's full-feature ParT (teacher_acc 86% on
training batches in every KD run). 1M training jets (`train_1M_split12`), 30 epochs of 1,024,000 samples, test on
5M jets (`test_20M/*_10[0-4].root`). KD arm `distill_weight=0.9, T=1`; baseline `distill_weight=0`. Paired by seed.
Numbers from `metrics.json`, saved in `results/kd1m.json`.

| Seed | Baseline run | Baseline acc. | KD run | KD acc. | Difference (acc.) | Difference (AUC) |
|---|---|---|---|---|---|---|
| 1 | `kd1m-dw0-t1-s1-a100` | 71.548% | `kd1m-dw0.9-t1-s1` | 72.077% | +0.528 pp | +0.00172 |
| 2 | `kd1m-dw0-t1-s2-a100` | 71.456% | `kd1m-dw0.9-t1-s2` | 71.929% | +0.473 pp | +0.00156 |
| 3 | `kd1m-dw0-t1-s3` | 71.426% | `kd1m-dw0.9-t1-s3` | 72.055% | +0.629 pp | +0.00191 |
| 4 | `kd1m-dw0-t1-s4` | 71.519% | `kd1m-dw0.9-t1-s4` | 71.932% | +0.413 pp | +0.00085 |
| 5 | `kd1m-dw0-t1-s5` | 71.455% | `kd1m-dw0.9-t1-s5-a100` | 72.109% | +0.655 pp | +0.00197 |

- Decision rule (prereg `2026-12-23-gpu-plan.md`): all 5 differences positive and mean at least +0.2 pp.
  Met: 5 of 5 positive, mean +0.540 pp (standard deviation over seeds 0.102 pp; smallest +0.413 pp). One-sided
  sign test p = 0.031. AUC moves the same way, mean +0.00160, 5 of 5 positive.
- Seed spread of the baseline: 0.051 pp (standard deviation of the 5 accuracies), so the gain is about 10 times
  the seed noise.
- Descriptive, not part of the rule: the baseline at 10M jets (`sanity-dw0-s1`) is 73.662% and the public
  100M-jet model 74.547%, so KD at 1M closes about a quarter of the gap between 1M and 10M jets. KD means 72.021% against 71.481%.
- The teacher was trained on all 100M jets, including the student's 1M: legitimate distillation (no test
  leakage), but the KD arm uses a resource the baseline does not have, and the gain cannot yet be attributed to
  the privileged features alone (that needs a matched-data or kinematics-only teacher control).
- Three runs ran as A100 copies under prereg amendments 3 and 4 (marked above); each seed contributes one pair.
- What this does not show: anything at 10M jets or more (`kd10m`, `base10m`), any other weight or temperature,
  or transfer to another dataset. Five seeds at one setting is the planned evidence for this step, not a paper
  claim on its own.

## 2026-12-25: corrections after an audit (full report: `kd_audit_2026-12-25.md` in the owner's outputs)

- "About 10 times the seed noise" (kd1m section) overstates it. The standard deviation of a difference of two
  runs is about 0.07 pp, and of the 5 paired differences 0.10 pp, so the mean gain is about 5 times that. Pairing
  is nominal: the same seed and command gave epoch-0 validation accuracy 63.835% (`kd1m-dw0-t1-s1`, partial)
  and 65.107% (`kd1m-dw0-t1-s1-a100`). The result also holds unpaired: lowest KD run 71.929%, highest baseline
  71.548%.
- The sanity gate shows that the two code paths agree within 0.03 pp at this project's 10M budget (51M
  samples, one run each, reference unseeded). It does not show that either reproduces the upstream recipe
  (500M samples).
- Which copy counted for seeds 1, 2 and 5 deviated from the letter of amendment 3; see the note at the end of
  `results/prereg/2026-12-23-gpu-plan.md`.
- The `kd1m` baselines overfit: validation accuracy peaks near 71.5% around epoch 11 and ends near 70.8%, while
  KD ends near 71.8% (`weaver.log` of `kd1m-dw0-t1-s3`, `kd1m-dw0.9-t1-s3`). The tested checkpoint is the
  best-validation one, so the +0.54 pp is not inflated by the late decline, but part of the gain may be
  regularisation rather than information from the extra features. No regularised baseline has been run.
- Implementation audit: no defect found in the loss, its gradient or the feature selection
  (`tests/test_kd_reference.py`). KD costs about 1.3 times the step time and 6 MiB more peak GPU memory at
  batch 512 on an RTX 3080 (synthetic jets); 1.37 to 1.44 times on the cluster including data loading.

## 2026-12-25: exploratory, a full-feature ParT trained on the student's 1M jets (`teacher1m-full-s1`)

Same recipe as the `kd1m` baseline (same 1M split jets, seed 1, 30 epochs, best-validation checkpoint, same 5M
test jets), but with all 17 features. One run, no decision rule. Numbers in `results/teacher1m_full_s1.json`.

| Model | Features | Training jets | Test accuracy | Test AUC |
|---|---|---|---|---|
| Project teacher | 17 | 100M | 86.031% | 0.98773 |
| `teacher1m-full-s1` | 17 | 1M | 82.388% | 0.98156 |
| KD student, `kd1m` (mean of 5) | 7 | 1M | 72.021% | |
| Baseline, `kd1m` (mean of 5) | 7 | 1M | 71.481% | |

- At 1M jets the 10 extra features are worth about 10.9 pp accuracy (82.39% against 71.48%), close to the 11.5 pp at
  100M jets. The KD student recovers 0.54 pp of that.
- An earlier attempt of this run was evicted and restarted from scratch (`teacher1m-full-s1.interrupted-1798211344`).

## 2026-12-25: kd10m screen, `dw=0.9, T=1` is carried to seeds 2 and 3 (one seed per setting, no claim)

Six KD settings at 10M training jets, seed 1, each against `sanity-dw0-s1`. Selection by prereg amendment 7:
best checkpoints rescored on the fixed subset `val_5M/*_124.root` (1M jets; job `zz-kd4dt-eval-kd10m-val124`,
outputs in `/kd4dt-vol/zz-kd4dt/eval/kd10m-val124/`, numbers in `results/kd10m_val124.json`). Test numbers from
`metrics.json` (`results/kd10m_screen.json`), opened only after the pick.

| Setting | Val. accuracy (fixed 1M) | Val. AUC | AUC guard | Test accuracy | Test AUC | Test difference to baseline |
|---|---|---|---|---|---|---|
| baseline `sanity-dw0-s1` | 73.805% | 0.96333 | | 73.662% | 0.96318 | |
| `dw=0.5, T=1` | 73.914% | 0.96374 | pass | 73.794% | 0.96359 | +0.132 pp |
| `dw=0.5, T=2` | 73.909% | 0.96277 | fail | 73.789% | 0.96262 | +0.127 pp |
| `dw=0.5, T=4` | 73.819% | 0.95990 | fail | 73.651% | 0.95966 | -0.011 pp |
| `dw=0.9, T=1` | 73.953% | 0.96386 | pass | 73.815% | 0.96372 | +0.153 pp |
| `dw=0.9, T=2` | 73.881% | 0.96203 | fail | 73.745% | 0.96189 | +0.083 pp |
| `dw=0.9, T=4` | 73.683% | 0.95778 | fail | 73.527% | 0.95757 | -0.135 pp |

- Pick: `dw=0.9, T=1`, the highest accuracy among the two settings that pass the AUC guard. It is the setting
  used at 1M jets. The old rule's input (weaver's per-epoch validation accuracy) was not consulted.
- Higher temperature lowers AUC at both weights (T=4 loses 0.003 to 0.006) while accuracy moves much less.
- Size, descriptive: the test differences of the T=1 settings (+0.13 pp, +0.15 pp) are about a quarter of the
  +0.54 pp at 1M jets and about 2 to 3 times the spread of the three 10M baselines (73.595%, 73.619%, 73.662%;
  standard deviation 0.03 pp). One seed each: this is a screen, not evidence that KD helps at 10M.
- Caveat from amendment 7: the rule was changed after the screen had finished, with the T=4 test result known.
  The pick does not depend on that: `dw=0.9, T=1` also has the highest fixed-subset accuracy without the guard.
- Next (amendment 5): `dw=0.9, T=1` at seeds 2 and 3 against `base10m-dw0-s2` and `base10m-dw0-s3`.

## 2026-12-26: kd10m confirmation, both seeds positive but the preregistered threshold is narrowly missed

`dw=0.9, T=1` at 10M training jets, fresh seeds 2 and 3, against `base10m-dw0-s2` and `base10m-dw0-s3`; test on
the 5M jets. Numbers from `metrics.json`, saved in `results/kd10m_confirm.json`.

| Seed | Baseline | KD | Difference (acc.) | Counts for the rule |
|---|---|---|---|---|
| 1 (screen run, selected) | 73.662% | 73.815% | +0.153 pp | no |
| 2 | 73.595% | 73.811% | +0.216 pp | yes |
| 3 | 73.619% | 73.791% | +0.172 pp | yes |

- Rule (amendment 5): both paired differences positive and their mean at least +0.2 pp. Result: both positive,
  mean +0.194 pp. Not met, by 0.006 pp. The rule is applied as written.
- Descriptive: with seed 1 the mean is +0.180 pp, 3 of 3 positive, and every KD run is above every baseline
  (lowest KD 73.791%, highest baseline 73.662%; baseline standard deviation 0.03 pp). The gain at 10M is about a
  third of the +0.54 pp at 1M. Two pairs cannot support a claim either way (amendment 5).
- By the plan's wording this is "helps at 1M, not established at 10M", not "the gain shrinks with data"; the
  difference between the 1M and 10M gains has not been tested.

## 2026-12-26: exploratory control `kd1m-t1m`, KD from a teacher trained on the student's own 1M jets

Same as the `kd1m` KD arm (`dw=0.9, T=1`, seeds 1 to 5, same baselines) except the teacher:
`teacher1m-full-s1` (17 features, trained on the same 1M jets, test accuracy 82.39%; `teacher_acc` on training
batches 83.6% to 84.6%) in place of the 100M-jet teacher (86.03%). No decision rule. `results/kd1m_t1m.json`.

| Seed | Baseline | KD, 1M-jet teacher | Difference | KD, 100M-jet teacher | Difference |
|---|---|---|---|---|---|
| 1 | 71.548% | 71.820% | +0.272 pp | 72.077% | +0.528 pp |
| 2 | 71.456% | 71.660% | +0.203 pp | 71.929% | +0.473 pp |
| 3 | 71.426% | 71.740% | +0.314 pp | 72.055% | +0.629 pp |
| 4 | 71.519% | 71.814% | +0.296 pp | 71.932% | +0.413 pp |
| 5 | 71.455% | 71.727% | +0.273 pp | 72.109% | +0.655 pp |

- KD from the 1M-jet teacher: 5 of 5 positive, mean +0.272 pp (standard deviation 0.04 pp). KD from the 100M-jet
  teacher gains a further +0.268 pp on average (5 of 5 seeds higher).
- So about half of the `kd1m` gain survives when the teacher has seen no jets beyond the student's 1M, and
  about half goes with the teacher's 100 times larger training set (or its higher accuracy; the two are not
  separated).
- What this does not show: that the surviving half comes from the extra features. A teacher with the same
  7 features, or a label-smoothing baseline, would give the regularisation-only number; neither has been run.
  The 1M-jet teacher is one training run (seed 1).

## Not yet known

- Whether the KD gain holds at 10M training jets (`kd10m` screen, then `base10m` comparison).
- Whether a distilled student transfers better to TopLandscape (not registered yet).
- Why the 2025 `kin_mean` evaluation gave 44.20% (suspected train/evaluation fill mismatch; not checked).

## 2026-12-27: attribution at 1M jets (prereg amendment 8)

All 20 rows of `results/attribution1m.json` (`runs results kd1m kd1m-tkin ls1m`), test accuracy and AUC on the 5M
test jets, seeds 1 to 5. Every `kd1m-tkin` run logged `Teacher features: kin idx=[0, 1, 2, 3, 4, 15, 16]`, a strict
load of `ParT_kin.pt` (235 tensors) and `teacher_acc` 74.7% on training batches (`weaver.log` of seeds 1 and 5 read).

| Arm (1M training jets, kinematics-only student) | Accuracy, seeds 1 to 5 | Mean | Mean AUC | Mean gain over baseline |
|---|---|---|---|---|
| Baseline (`kd1m-dw0`) | 71.548%, 71.456%, 71.426%, 71.519%, 71.455% | 71.481% | 0.95715 | |
| Label smoothing 0.1 (`ls1m`) | 71.615%, 71.570%, 71.474%, 71.415%, 71.528% | 71.520% | 0.95673 | +0.040 pp (4 of 5 positive) |
| KD, full-feature teacher (`kd1m`) | 72.077%, 71.929%, 72.055%, 71.932%, 72.109% | 72.021% | 0.95875 | +0.540 pp (5 of 5) |
| KD, kinematics-only teacher (`kd1m-tkin`) | 73.899%, 73.910%, 73.896%, 73.894%, 73.918% | 73.903% | 0.96394 | +2.423 pp (5 of 5) |

Preregistered quantities:
- F(s), full-teacher KD minus kin-teacher KD: -1.822 pp, -1.981 pp, -1.840 pp, -1.962 pp, -1.809 pp; mean -1.883 pp,
  0 of 5 positive. Rule not met: **not shown that the extra features add to the gain.**
- S(s), full-teacher KD minus label smoothing: +0.461 pp, +0.359 pp, +0.582 pp, +0.518 pp, +0.582 pp; mean +0.500 pp,
  5 of 5 positive. Rule met: **the gain is more than label smoothing at 0.1.**

Beyond the rules (descriptive; the rule for F tested one direction only and set no rule for the reverse):
- F is negative at every seed, by about 1.9 pp. With the same loss, weight, temperature, data and budget, the
  kinematics-only teacher gives about 4.5 times the gain of the full-feature teacher, although it is the weaker
  model (74.547% against 86.031% on these test jets).
- The 1M-jet student taught by `ParT_kin.pt` (73.903%) is above the 10M-jet baselines trained from labels
  (73.595% to 73.662%) and 0.64 pp below its teacher.
- Label smoothing at 0.1 gives no gain here (and lower AUC), so generic target softening at that value does not
  explain either KD gain.

What this does and does not show:
- It does not support the project's premise at 1M jets: nothing here shows that the teacher's extra features
  help a kinematics-only student. A teacher that sees what the student sees is the better teacher. One reading
  (not tested): the full-feature teacher's outputs depend on inputs the student lacks, so part of its soft target
  is unpredictable from kinematics and acts as noise.
- Both teachers were trained on 100M jets that include the student's 1M. So `kd1m-tkin` measures how well soft
  labels carry a 100M-jet kinematics-only model into a student that sees 1M jets; it is not a claim about
  features. With a full teacher trained on the student's own 1M jets (`kd1m-t1m`, one teacher checkpoint) the gain was about
  half as large; that comparison changes the teacher's data and its checkpoint together.
- Not tested: other temperatures or weights for either teacher at 1M (the full teacher's best setting may
  differ), more student data (at 10M the kin teacher's own ceiling, 74.55%, is close to the baseline), and
  transfer to other datasets, which is the project's actual target.
- Pairing by seed is nominal (see the audit note), and the kd1m KD numbers were known before these runs.

## 2026-12-27: which teacher each result used (owner: public checkpoints only from now on)

| Result | Teacher | Public file |
|---|---|---|
| `kd1m` (+0.540 pp), `kd10m` screen, `kd10m-confirm` (+0.194 pp), the three KD smoke runs | project full-feature ParT of 2025-02-17, 86.031% | no, retired |
| `kd1m-t1m` (+0.272 pp) | `teacher1m-full-s1`, trained here on the student's 1M jets, 82.388% | no public counterpart |
| `kd1m-tkin` (+2.423 pp) | `ParT_kin.pt`, 74.547% | yes |
| `kd1m-tkinpid`, `kd1m-tfullpub` (amendment 9, not finished) | `ParT_kinpid.pt` 79.110%, `ParT_full.pt` 86.046% | yes |
| `kd1m-tk1m` (amendment 9, not finished) | the 1M-jet kin baseline `kd1m-dw0-t1-s1-a100` | no public counterpart |

In the sections on `kd1m`, `kd10m` and the attribution runs above, "the full-feature teacher" and "the 100M-jet
teacher" mean the retired project teacher (the 1M-jet teacher `teacher1m-full-s1` is always named). It
scores about 0.015 pp below the public `ParT_full.pt` on the 5M test jets, and its directory name gives the upstream
recipe (ranger, lr 0.001, batch 512); its training log was not read. Whether KD from the two behaves alike is
what `kd1m-tfullpub` will show.

## 2026-12-28: KD at 10M jets with the public full-feature teacher (prereg amendment 10)

`kd10m-tfullpub`: `dw=0.9, T=1`, 10M jets, teacher `ParT_full.pt`, seeds 1 to 3 on A100s, each submitted once.
Numbers from `results/kd10m_tfullpub.json` (5M test jets). Each run logged `235 tensors loaded strictly` and
`teacher_acc` 86.0% to 86.2% in its first 1,500 steps.

| Seed | Baseline | KD, public full teacher | Difference | AUC difference | KD, retired teacher (earlier) |
|---|---|---|---|---|---|
| 1 | 73.662% | 73.863% | +0.201 pp | +0.00060 | 73.815% (+0.153 pp) |
| 2 | 73.595% | 73.826% | +0.231 pp | +0.00068 | 73.811% (+0.216 pp) |
| 3 | 73.619% | 73.844% | +0.225 pp | +0.00060 | 73.791% (+0.172 pp) |

- Rule (all 3 differences positive and mean at least +0.2 pp): 3 of 3 positive, mean +0.219 pp. Met:
  **KD from the public full-feature teacher helps at 10M**, by the resource gate of amendment 10.
- The margin over the threshold is 0.019 pp, and seed 1 alone is +0.201 pp. The retired teacher missed the
  same threshold by 0.006 pp on two seeds. The two outcomes differ in verdict, not in size: about +0.2 pp
  either way.
- Seeds 2 and 3 only (seed 1 is not an independent confirmation, see amendment 10): +0.231 pp and +0.225 pp,
  mean +0.228 pp.
- Descriptive: the public teacher gives a higher student than the retired one at all 3 seeds (+0.048 pp,
  +0.015 pp, +0.053 pp). One training run per cell, so this is not a tested difference.
- Limits: three seeds, one setting chosen with the retired teacher, a resource gate and not a claim for a
  paper (5 fresh seeds needed). The gain is 0.2 pp where the 1M kinematics-only teacher gave 2.4 pp, so whether
  the full-feature teacher is the right teacher at all is the open question, not this gate.

## 2026-12-28: KD at 1M jets from the public 13-feature teacher (prereg amendment 9, quantity G)

`kd1m-tkinpid`: the `kd1m` KD command with `ParT_kinpid.pt` (kinematics plus particle ID, 79.110% on the 5M test
jets) as teacher, 5 seeds on A100s, each submitted once. Numbers from `results/kd1m_tkinpid.json` and
`results/attribution1m.json`. Each run logged a strict load, `Teacher features: kinpid
idx=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16]` and `teacher_acc` 79.2% to 79.3% (seed 1 checked at launch,
seeds 2 to 5 at step 500).

| Seed | Baseline | KD, 13-feature teacher | Gain over baseline | KD, kin teacher | G = 13-feature minus kin |
|---|---|---|---|---|---|
| 1 | 71.548% | 72.737% | +1.189 pp | 73.899% | -1.161 pp |
| 2 | 71.456% | 72.680% | +1.223 pp | 73.910% | -1.231 pp |
| 3 | 71.426% | 72.775% | +1.349 pp | 73.896% | -1.120 pp |
| 4 | 71.519% | 72.730% | +1.211 pp | 73.894% | -1.165 pp |
| 5 | 71.455% | 72.821% | +1.367 pp | 73.918% | -1.097 pp |

- Rule for G (two-sided, amendment 9): all 5 negative, mean -1.155 pp, beyond -0.2 pp.
  **The teacher with fewer features is the better teacher** (public kin against public 13-feature).
- Gain over the baseline: 5 of 5 positive, mean +1.268 pp. AUC 0.96020 to 0.96039, against 0.95715 for the
  baseline mean and 0.96391 to 0.96398 with the kin teacher.
- Descriptive, across teachers at 1M: the student's gain falls as the teacher sees more that the student
  cannot: kin (7 features, 74.5% teacher) +2.42 pp, 13 features (79.1%) +1.27 pp, full (17 features, 86.0%,
  retired project teacher) +0.54 pp. The public full-feature point is `kd1m-tfullpub`, not complete yet.
- Limits: one checkpoint per teacher type, all three public teachers trained on 100M jets while the student
  has 1M, one KD setting (`dw=0.9, T=1`) chosen without tuning per teacher. A more accurate teacher might do
  better at another weight or temperature; that is not tested.

## 2026-12-28: attribution at 1M jets with public teachers only (prereg amendment 9 and its notes)

`kd1m-tfullpub`: the `kd1m` KD command with the public `ParT_full.pt` (86.046% on the 5M test jets) as teacher,
5 seeds on 3090/A10/4090 cards, each submitted once. This replaces the retired-teacher arm of the 2026-12-27
attribution. Numbers from `results/kd1m_tfullpub.json` and `results/attribution1m.json`. Each run logged a
strict load of 235 tensors and `teacher_acc` 86.1% to 86.2% at step 500.

| Seed | Baseline | Label smoothing | KD, public full | KD, public kin | Gain over baseline | H = full minus kin | S' = full minus label smoothing |
|---|---|---|---|---|---|---|---|
| 1 | 71.548% | 71.615% | 72.141% | 73.899% | +0.593 pp | -1.757 pp | +0.526 pp |
| 2 | 71.456% | 71.570% | 71.940% | 73.910% | +0.484 pp | -1.970 pp | +0.370 pp |
| 3 | 71.426% | 71.474% | 72.104% | 73.896% | +0.678 pp | -1.791 pp | +0.630 pp |
| 4 | 71.519% | 71.415% | 72.065% | 73.894% | +0.546 pp | -1.829 pp | +0.650 pp |
| 5 | 71.455% | 71.528% | 72.085% | 73.918% | +0.630 pp | -1.834 pp | +0.557 pp |

- Gain over the baseline (main-text `kd1m` rule): 5 of 5 positive, mean +0.586 pp. Met: KD from the public
  full-feature teacher helps at 1M. AUC differences +0.00107 to +0.00194.
- H (two-sided rule of amendment 9): all 5 negative, mean -1.836 pp. **The kinematics-only teacher is the better
  teacher**, now with both teachers public. This replaces F (-1.883 pp with the retired full teacher).
- S' (amendment 8's rule for S): 5 of 5 positive, mean +0.547 pp. Met: the gain is more than label smoothing
  at 0.1.
- Descriptive, public against retired full teacher at the same seeds: +0.065, +0.011, +0.049, +0.133, -0.025 pp,
  mean +0.046 pp (4 of 5 positive). The two full-feature teachers gave gains within 0.05 pp of each other on average here; no equivalence rule was
  set.
- Public teachers at 1M, gain over the baseline: kin (7 features) +2.423 pp, 13 features +1.268 pp, full (17
  features) +0.586 pp. The order is the reverse of the teachers' own accuracy (74.5%, 79.1%, 86.0%).
- Limits as before: one checkpoint per teacher type, 100M-jet teachers against a 1M-jet student, one untuned
  KD setting for all teachers, and GPU type differs between arms (`kd1m-tkinpid` on A100s, the others on
  3090/A10/4090 cards). `kd1m-tk1m` (quantity E, teachers matched in training data) is not complete.

## 2026-12-28: teachers matched in training data at 1M jets (prereg amendment 9, quantity E)

`kd1m-tk1m`: the `kd1m` KD command with a kinematics-only teacher trained on the student's own 1M jets (the
baseline run `kd1m-dw0-t1-s1-a100`, 71.548% on the 5M test jets), 5 seeds on A100s, each submitted once. It is
compared with `kd1m-t1m`, whose full-feature teacher `teacher1m-full-s1` (82.388%) was trained on the same 1M
jets. Numbers from `results/kd1m_tk1m.json` and `results/kd1m_t1m.json`. Each run logged a strict load of 235
tensors, `Teacher features: kin idx=[0, 1, 2, 3, 4, 15, 16]` and `teacher_acc` 73.6% on training batches at step
500 (the teacher was trained on these jets, so this is above its test accuracy).

| Seed | Baseline | KD, 1M kin teacher | Gain | KD, 1M full teacher | Gain | E = full minus kin |
|---|---|---|---|---|---|---|
| 1 | 71.548% | 71.899% | +0.351 pp | 71.820% | +0.272 pp | -0.079 pp |
| 2 | 71.456% | 71.973% | +0.517 pp | 71.660% | +0.203 pp | -0.313 pp |
| 3 | 71.426% | 72.044% | +0.618 pp | 71.740% | +0.314 pp | -0.304 pp |
| 4 | 71.519% | 71.990% | +0.471 pp | 71.814% | +0.296 pp | -0.175 pp |
| 5 | 71.455% | 72.050% | +0.595 pp | 71.727% | +0.273 pp | -0.323 pp |

- Rule for E (two-sided, amendment 9): all 5 negative, mean -0.239 pp, beyond -0.2 pp.
  **The teacher with fewer features is the better teacher** also when both teachers saw only the student's 1M
  jets. The margin over the threshold is 0.039 pp.
- Sensitivity, seeds 2 to 5 (at seed 1 the teacher is the student's own baseline run): all 4 negative, mean
  -0.279 pp. Same verdict.
- KD from the 1M kin teacher against the baseline: 5 of 5 positive, mean +0.510 pp. This teacher is a model of
  the student's own architecture, inputs and data, 10.8 pp less accurate than the 1M full-feature teacher, and
  it still gives the larger gain (+0.510 pp against +0.272 pp).
- Read with the public-teacher results: at matched teacher data (E) and with public 100M-jet teachers (G, H),
  the teachers with more input features gave the smaller gain under this recipe (`dw=0.9, T=1`, one checkpoint per
  teacher type). The difference was -0.24 pp with teachers trained on 1M jets and -1.84 pp with teachers trained
  on 100M; these runs do not separate the features from other differences between the checkpoints.
- Limits: one teacher checkpoint per type; the kin teacher is seed 1 of the baseline, the full teacher a
  separate seed-1 run; one untuned KD setting; `kd1m-t1m` ran on 3090/A10/4090 cards and `kd1m-tk1m` on A100s.

Correction to progress notes given in chat on 2026-12-28: the 1M runs train for 30 epochs, not 50.

## 2026-12-29: why do teachers with more input features give smaller gains? (exploratory, no preregistered rule)

Four lines of evidence: a code and design review by Codex, a literature search, an analysis of the saved
predictions (`results/investigation/mechanism_results/`), and a representation analysis over training
(`scripts/alignment.py`, `results/alignment_1m.json`, figure `results/alignment_1m.png`). Nothing here was
preregistered, and none of it is an intervention: it narrows the explanations, it does not prove one.

Most likely explanation: to a student that sees only kinematics, the part of a richer teacher's output that
depends on particle ID and track displacement is unpredictable. It acts like label noise on the soft targets,
and at 1M jets the student cannot average it out.

- No implementation defect found (Codex): feature selection, standardisation, masks, strict loading, eval-mode
  teacher and loss direction check out. Left as confounds: the teacher runs under bf16 autocast, GPU type
  differs between arms, and the best epoch is chosen on a validation slice that changes per epoch.
- The teachers are equally well calibrated on the 5M test jets (expected calibration error 0.57%, 0.60%, 0.57%
  for kin, 13-feature, full), so miscalibration does not explain the ordering.
- Unpredictable part of each target given the kin teacher's scores (cross-fitted, k-means bins): 0 nats for the
  kin teacher by construction, 0.146 for the 13-feature teacher, 0.345 for the full teacher, 0.72 for hard labels.
  The bin averages of the full and kin teachers agree to about 1% total variation. So the richer targets are
  right on average and noisier jet by jet, in the order of the observed gains (kin > 13-feature > full > labels).
  The kin teacher is a proxy for "what kinematics can tell", so these are upper bounds.
- Overfitting follows the same order. Train minus validation accuracy at the end of training (seed 1): baseline
  6.4 pp, full-teacher student 4.7 pp, 13-feature 2.8 pp, kin 0.7 pp.
- The student distilled from the kin teacher ends closer to the full teacher than the student distilled from the
  full teacher itself: KL(full teacher || student) 0.361 against 0.413 on the 5M test jets (seed 1).
- Literature: the same pattern is reported outside jet physics when the teacher has privileged inputs (Xue et
  al., ICLR 2023, arXiv:2206.06487; Yang et al., NeurIPS 2022, arXiv:2209.08754; Ortiz-Jimenez et al., ICML 2023,
  arXiv:2303.01806), and Menon et al. (arXiv:2005.10419) describe distillation as variance reduction of the
  targets. Jet-tagging KD papers that report gains use teachers with the student's inputs; the search found no
  jet-tagging paper with a teacher that sees more features (a null search, some sources read as abstracts only).
- Against other explanations: a student capacity limit (the kin-taught student reaches 73.9%, so the student can
  do better than it does under the full teacher); temperature alone (matching the full teacher's entropy to the
  kin teacher's needs T=1.68, removes about 25% of the unpredictable part and biases the targets, calibration
  error 9.6%). A per-class trade-off could not be separated: the full-taught student has the higher loss in every
  class, most in Hcc, Hqql and Hbb.

Representation analysis (4 arms, seeds 1 and 2, epochs 0 to 29, 60,000 test jets from `test_20M/*_110.root`,
all models in eval mode on the same jets; accuracies on these jets differ slightly from the 5M numbers):

- Alignment mostly tracks accuracy (`results/investigation/alignment_vs_accuracy.txt`). Over all arm, seed and
  epoch points, a quadratic in the student's accuracy fits five measures against each teacher with R2 0.993 to
  0.997 for top-1 agreement, 0.976 to 0.980 for output KL, and 0.918 to 0.949 for the class-token class-residual
  CKA, ridge R2 and shared neighbours. A student distilled from the full teacher is no closer to the full
  teacher than its accuracy predicts (mean departure from the curve -0.001 CKA from epoch 15 on). The kin-taught
  student is slightly closer to the kin teacher than its accuracy predicts (+0.015 CKA, +0.034 shared
  neighbours).
- What accuracy does not explain is the same against all three teachers and looks like overfitting, not
  alignment with a particular teacher. From epoch 15 on, KL to the full teacher departs from the accuracy curve
  by +0.017 (baseline), +0.008 (full-taught), +0.001 (13-feature-taught), -0.007 (kin-taught), the order of the
  train minus validation gaps above (6.4, 4.7, 2.8, 0.7 pp).
- Hence, from epoch 2 on, the kin-taught student is the closest of the four to every teacher, the full teacher
  included, by output KL and by class-token class-residual CKA. Class-token class-residual CKA against the full teacher, epoch 11 / epoch 29: baseline 0.403 /
  0.363, full-taught 0.413 / 0.399, 13-feature-taught 0.413 / 0.426, kin-taught 0.443 / 0.456. KL(full teacher ||
  student): 0.434 / 0.480, 0.419 / 0.443, 0.402 / 0.409, 0.383 / 0.364.
- The order of the arms is set by epoch 2 and the spread about doubles after epoch 11 (class-residual CKA against
  the kin teacher, best minus worst arm: 0.088 at epoch 11, 0.190 at epoch 29): the baseline and the full-taught
  student drift away from every teacher while the kin-taught student keeps converging. Note that reported
  accuracies use weaver's best epoch, not epoch 29.
- Two seeds of the same arm (one pair per arm): kin-taught students end almost identical (class-residual CKA
  0.951, KL between them 0.015), 13-feature 0.872, full-taught 0.815, baseline 0.743 (KL 0.150). Seed-to-seed
  variation is in the order expected if richer targets are noisier.
- The part of the full teacher's class token that a linear map from the kin teacher does not predict (27% of its
  variance; this also contains non-linear functions of kinematics and differences between two trainings) is
  barely predictable from any student: R2 0.059 baseline, 0.066 full-taught, 0.075 13-feature-taught, 0.090
  kin-taught at epoch 29. Distilling from the full teacher does not move the student towards that part.
- Not usable: the linear probes for particle-ID counts and displacement (the full teacher, which sees those
  inputs, scores lower on several than the kinematics-only students, so the probes do not measure access to
  them), and the cosine between label and KD gradients (0.7 to 0.99 for every arm and teacher, moving by 0.1 to
  0.25 between neighbouring epochs with the few batches used).

What would test the explanation (not run; needs a prereg amendment first): the full teacher at T=2 and T=4 and
at `dw=0.5`; a 50:50 mixture of kin and full teacher targets; hard-argmax targets from the full teacher; and a
kinematics-only "assistant" trained on the full teacher's soft labels at 100M jets and then used as the teacher.
The 10M and 100M teacher comparisons (amendments 11 and 12) test the prediction that the gap between teachers
shrinks as the student gets more data.

Two no-training checks, run on the same 60,000 jets (`results/investigation/no_training_checks.json`):

- Precision: bf16 autocast changes a teacher's output by a mean KL of about 0.0001 nats (top-1 agreement 99.4% to
  99.7%, accuracy within 0.03 pp), the same for all three teachers.
- View: in training the teacher gets the stored jet (`networks/kd_part.py`, the call `teacher(points, features,
  lorentz_vectors, mask)`) while the student's backbone permutes and trims particles. Permutation changes a
  teacher's output by under 0.00001 nats; a training-style trim (emulated outside weaver, one draw, 4.3% of jets
  lose particles) by 0.002 to 0.003 nats, nearly equal for the three teachers.
- Both are at least ten times smaller than the 0.02 to 0.1 nats that separate the arms and do not differ by
  teacher, so neither explains the ordering.

## 2026-12-29: the teacher comparison at 10M jets (prereg amendment 11)

Source: `results/teachers10m.json` (`runs results kd10m-tkin kd10m-tkinpid kd10m-tfullpub`, read at 23:40Z when
all six new runs had metrics). KD at `dw=0.9, T=1`, 10M training jets, 20 epochs, A100s, test accuracy on the 5M
test jets. Baselines: `sanity-dw0-s1` 73.662%, `base10m-dw0-s2` 73.595%, `base10m-dw0-s3` 73.619%. Every run
logged its teacher as loaded strictly; none of the six was interrupted (no `.interrupted-*` folder).

| teacher (public) | seed 1 | seed 2 | seed 3 | gain over baseline, seeds 1 / 2 / 3 | mean gain | mean AUC gain |
|---|---|---|---|---|---|---|
| `ParT_kin.pt` (7 features) | 74.192% | 74.179% | 74.206% | +0.530 / +0.583 / +0.587 pp | +0.567 pp | +0.0016 |
| `ParT_kinpid.pt` (13 features) | 74.000% | 73.983% | 74.007% | +0.338 / +0.387 / +0.387 pp | +0.371 pp | +0.0011 |
| `ParT_full.pt` (17 features) | 73.863% | 73.826% | 73.844% | +0.201 / +0.231 / +0.225 pp | +0.219 pp | +0.0006 |

Verdicts by the rules of amendment 11:
- Gain of the kin arm: helps (3 of 3 positive, mean +0.567 pp). Gain of the 13-feature arm: helps (3 of 3, mean
  +0.371 pp). The full arm was already read under amendment 10 (+0.219 pp, helps by 0.019 pp).
- H10 (full minus kin): -0.329 / -0.353 / -0.362 pp, mean -0.348 pp: the teacher with more features is worse.
- G10 (13-feature minus kin): -0.192 / -0.196 / -0.199 pp, mean -0.196 pp. All three negative, but the mean
  misses the -0.2 pp threshold by 0.004 pp: no difference shown by the rule.
- Descriptive: the order kin > 13-feature > full of the 1M result holds at every seed. Seeds 2 and 3 alone (seed
  1 is not independent of the `kd10m` screen): gains +0.585, +0.387, +0.228 pp.

Reading, with the limits written in the amendment:
- The ordering found at 1M repeats at 10M, with all gains about four times smaller (1M: +2.42, +1.27, +0.59 pp).
  The spread between seeds is small next to the differences between teachers (at most 0.06 pp within an arm).
- The kin-taught student reaches 74.19%, 0.35 pp below its teacher (74.547%); the baseline is 0.92 pp below it.
- One checkpoint per teacher, one KD setting not retuned per teacher, three seeds. The kin and 13-feature
  teachers saw all 100M training jets, so their gain mixes "more data behind the targets" with "soft targets".

## 2026-12-30: KD setting screen at 1M jets, matched for two teachers (prereg amendment 13)

Source: `results/kd1m_hp_screen.json` (`runs results kd1m-tkin-hp kd1m-tfullpub-hp`, read at 01:10Z on
2026-12-31 when all 18 runs had metrics). 1M training jets, 30 epochs, generic GPUs, test accuracy on the 5M
test jets. Baselines: `kd1m-dw0-t1-s1-a100` 71.548%, `kd1m-dw0-t1-s2-a100` 71.456%, `kd1m-dw0-t1-s3` 71.426%.
The reference setting c0 = (`dw=0.9, T=1`) is seeds 1 to 3 of the finished `kd1m-tkin` and `kd1m-tfullpub`.
Every log names the intended public checkpoint and shows one start; no run has an `.interrupted-*` folder
(`kd1m-tkin-dw0.9-t2-s2` was evicted once and started again from scratch).

Mean test accuracy and mean gain over the paired baseline, seeds 1 to 3:

| setting | `ParT_kin.pt` student | gain | `ParT_full.pt` student | gain | H_c per seed (full minus kin) | mean H_c |
|---|---|---|---|---|---|---|
| `dw=0.9, T=1` (c0) | 73.902% | +2.425 pp | 72.062% | +0.585 pp | -1.757 / -1.970 / -1.791 pp | -1.840 pp |
| `dw=0.9, T=2` | 74.038% | +2.561 pp | 72.060% | +0.583 pp | -1.885 / -2.058 / -1.992 pp | -1.979 pp |
| `dw=0.9, T=4` | 74.085% | +2.608 pp | 72.004% | +0.527 pp | -2.045 / -2.115 / -2.082 pp | -2.081 pp |
| `dw=0.5, T=1` | 72.847% | +1.370 pp | 71.925% | +0.448 pp | -0.841 / -0.945 / -0.981 pp | -0.923 pp |

Verdicts by the rules of amendment 13:
- H_c: "fewer-feature teacher better" at all three screened settings (3 of 3 seeds negative, means -1.979,
  -2.081 and -0.923 pp). Overall statement: the ordering holds across the screened settings.
- D_c = H_c minus H_c0, same seed. `T=2`: -0.128 / -0.088 / -0.201 pp, mean -0.139 pp: no change of the gap
  shown. `T=4`: -0.288 / -0.144 / -0.291 pp, mean -0.241 pp: the gap is larger. `dw=0.5`: +0.916 / +1.025 /
  +0.810 pp, mean +0.917 pp: the gap is smaller.
- Each arm against c0, same seed. Kin arm: `T=2` +0.137 pp and `T=4` +0.183 pp, positive at all seeds but below
  0.2 pp: no change shown; `dw=0.5` -1.054 pp: gains less. Full arm: `T=2` -0.002 pp, `T=4` -0.058 pp, `dw=0.5`
  -0.137 pp: no change shown at any setting.

The two readings (recorded as "fits" or "does not fit", not as a test between them):
- "The part of the targets that kinematics cannot predict acts as noise": fits. H_c stays "fewer-feature teacher
  better" at all three settings, and the full arm does not gain more at `dw=0.5`.
- "The full teacher is too sharp at T=1 and softening repairs it": does not fit. The gap shows no change at
  `T=2` and is larger at `T=4`, and the full arm shows no change at either temperature.

Descriptive, no rule:
- The gap is smaller at `dw=0.5` because the kin arm loses 1.05 pp with less weight on its teacher, not because
  the full arm improves (it moves by -0.14 pp).
- The full arm's AUC falls as the temperature rises (means 0.95871, 0.95683, 0.94950 at `T=1, 2, 4`) while its
  accuracy stays within 0.06 pp; the kin arm's AUC rises slightly (0.96393, 0.96434, 0.96444).
- Limits: one checkpoint per teacher, three seeds, three settings chosen after seeing the c0 result, 1M jets
  only. The screen does not separate the readings from each other (see the amendment).

## 2026-12-31: the teacher comparison at 100M jets (prereg amendment 12, one seed)

Source: `results/teachers100m.json` (`runs results base100m kd100m-tkin kd100m-tkinpid kd100m-tfullpub`, read at
15:30Z on 2026-12-31 when all four runs had metrics). All 1,000 training files, 50 epochs of 10.24M jets, seed 1,
A100s, KD at `dw=0.9, T=1`, test accuracy on the 5M test jets.

| run | test accuracy | AUC | against `base100m-dw0-s1` |
|---|---|---|---|
| `base100m-dw0-s1` (labels only) | 74.544% | 0.96551 | |
| `kd100m-tkin` (`ParT_kin.pt`, 7 features) | 74.480% | 0.96544 | -0.064 pp |
| `kd100m-tkinpid` (`ParT_kinpid.pt`, 13 features) | 74.535% | 0.96554 | -0.009 pp |
| `kd100m-tfullpub` (`ParT_full.pt`, 17 features) | 74.558% | 0.96556 | +0.014 pp |

Reading by amendment 12 (one seed, no rule; below 0.1 pp is "no difference visible with one seed"):
- All three gains are below 0.1 pp in absolute value: no difference visible with one seed. KD from any of the
  three public teachers shows no gain at 100M jets.
- G100 (13-feature minus kin) = +0.055 pp, H100 (full minus kin) = +0.078 pp (AUC +0.00010, +0.00013): no
  difference visible with one seed. The sign is the reverse of 1M and 10M (the kin arm is the lowest of the
  four), but every difference is of the size of the baseline's seed-to-seed spread at 10M (0.067 pp), so no
  direction is reported.
- Sanity reference: the baseline is 0.003 pp below the public `ParT_kin.pt` (74.547%) on the same jets, well
  inside the 0.5 pp allowed, so nothing had to be looked for.
- Resumes (`resumes.log`): the baseline, kin and 13-feature runs each have one attempt, from scratch. The full
  run has one resume, at 22:37Z on 2026-12-30 from epoch 40, after its pod was lost. Its kept epoch is 45
  (validation 74.692%), trained after the resume; no epoch before the resume beats it (best 74.579% at epoch
  38), so no rescoring was needed. Both attempts logged the teacher as loaded strictly.

What it adds, with the limits of one seed and one checkpoint per teacher:
- Full minus kin was -1.836 pp at 1M and -0.348 pp at 10M; at 100M it is +0.078 pp, not distinguishable from
  zero. The gap between teachers closes as the student gets more data, as the "noise on the targets" reading
  predicts. Whether it turns positive cannot be said from one seed.
- The kin arm at 100M is self-distillation (same architecture, inputs and data as its teacher), and it gives
  nothing: with all the data the student already reaches its teacher's accuracy from labels alone.
- Establishing a sign for H100 needs more seeds, at about 1.5 to 2 A100-days per run. That is the owner's
  decision.
