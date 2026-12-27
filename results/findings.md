# Findings

Every number names its source. "Volume" is https://kd4dt-vol.nrp-nautilus.io/, and old logs are under
`AlexTestScripts/particle_transformer/logs/` there.

## 2026-12-23: the 2025 KD runs did not test distillation

Read from the logs of the 2025 runs, not inferred:

| What | Evidence | Log |
|---|---|---|
| Teacher weights never loaded | `Missing:` lists 229 keys, all prefixed `teacher_model.`; `Unexpected:` lists the 235 keys of the checkpoint | every `JetClass_KDParT*` log, e.g. `JetClass_KDParTDW0_20250520-153050_...log` lines 377-379 |
| Teacher was at chance | `evaluate teacher` block: `roc_auc_score` 0.511; confusion matrix puts 86 to 93% of every class into class 7 | same log, after line 454 |
| Student was not the reference ParT | `Model config` of the student: `num_layers 3`, `num_cls_layers 1`, `pair_embed_dims None` | same log, line 222 |
| `DW=0` was plain cross-entropy on that student | train loss 1.015 to 0.847, test accuracy 0.70151 | same log |
| The KD loss was not a divergence | train loss between -21.47 and -21.48 for all 50 epochs; -0.704 to -0.715 in the T=2 run | `JetClass_KDParT_20250419-010113_...log`, `JetClass_KDParTTemp2_...log` |
| PFN through the KD path | teacher: 229 missing keys (a PFN checkpoint given to a ParT teacher); student on all 17 features; lr 0.02 against 0.005 for the baseline; loss NaN during epoch 11; best validation accuracy 0.7310 against 0.7656 for the baseline | `JetClass_KDPFN_20250629-160517_...log`, `JetClass_PFN_20250622-153825_...log` |

So the plateau at 0.70 for every temperature and weight is the accuracy of the small student trained with
(a distorted form of) cross-entropy and a random teacher. It says nothing about whether distillation works.
The network files on the volume (`networks/kd_ParticleTransformer*.py`) are byte-identical to the one
attached to the Notion page apart from the default temperature and weight.

## 2026-12-23: checks on real data (CPU, 100,000 validation jets, 10,000 per class from `val_5M/*_120.root`)

Rescored with `kd4dataset_transfer.metrics`; JSON files in `results/diagnostics/`.

| Model and path | Accuracy | AUC | File |
|---|---|---|---|
| Project teacher checkpoint, upstream network, full data config | 0.8588 | 0.9876 | `a_teacher_upstream_full.json` |
| Public `ParT_kin.pt`, upstream network, kin data config | 0.7446 | 0.9653 | `c_partkin_upstream_kin.json` |
| Public `ParT_kin.pt`, `kd_part.py` student, full data config | 0.7446 | 0.9653 | `d_partkin_kdpart_full.json` |

- The teacher checkpoint is good; only its loading was broken.
- The last two rows agree on every score of every jet (maximum absolute difference 0.0), so the new
  student path, which takes the full data config and selects the kinematic features by name, is the
  reference kinematics-only model.
- Rejections at this sample size are coarse (at most 10,000 background jets per class); use the full
  `test_20M` for those.

Teacher response to the inputs the 2025 code would have fed it (20,000 jets, `results/diagnostics/teacher_inputs.txt`):

| Input to the strictly loaded teacher | Accuracy |
|---|---|
| all 17 features | 0.8579 |
| 2025 adapter layout (kinematics copied into slots 0 to 6, zeros elsewhere) | 0.0767 |
| kinematics in their correct slots, other features zero | 0.0683 |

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
| 10,000 | 5 | 0.5433 (seed spread 0.0016) | 0.5510 | +0.0077 | +0.0070 +0.0081 +0.0077 +0.0091 +0.0066 |
| 100,000 | 3 | 0.5853 (seed spread 0.0004) | 0.5864 | +0.0011 | +0.0008 +0.0016 +0.0008 |

- 10,000 jets: the rule is met (all 5 differences positive, mean at least +0.002). KD helps a
  kinematics-only student when data is scarce. AUC moves the same way, +0.0029, 5 of 5 positive.
- 100,000 jets: descriptive only, by the amendment. The difference is about the size of the sampling
  error of a paired difference on 100,000 test jets (roughly 0.001, an estimate, not measured), so it is
  not distinguishable from zero. Both arms had their best epoch at or next to the last one, so this size
  was limited by the 15-epoch budget, not by data. It neither confirms nor rules out that the gain shrinks
  with data.
- What this does not show: anything about a ParT student, about 1M jets or more, or about transfer to
  another dataset. The baseline was calibrated (batch size and epochs) on the baseline arm only; the KD
  arm got no tuning.

Checks required by the preregistration: teacher accuracy on the cached training jets 0.8624 (above 0.80);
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
| `smoke-kd-s1-a100` | `*_000.root` (10) | 0.3432 | 0.786 | 0.867 to 0.874 | 4,033 / 5,215 | 18,105 |
| `smoke-split-kd-s1-a100` | `train_1M_split12` (120) | 0.5515 | 0.901 | 0.860 to 0.862 | 2,514 / 4,933 | 18,025 |

- Both pass the smoke criteria: teacher `235 tensors loaded strictly`, teacher_acc above 0.80, KD term
  positive and falling, no `nan`, `metrics.json` written. AMP, the teacher under autocast and 6 data
  workers work on GPU.
- The accuracies are 400 steps of training and say nothing about KD. The 0.3432 is the single-class
  batch problem; the gap to 0.5515 is the size of the effect of the fix.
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
| `sanity-ref-kin-s1` | upstream `example_ParticleTransformer.py`, `JetClass_kin.yaml` | 0.73629 | 0.96312 |
| `sanity-dw0-s1` | `kd_part.py` with `distill_weight=0`, `JetClass_full.yaml`, kinematic features selected by name | 0.73662 | 0.96318 |

- Difference +0.00033 accuracy (gate: at most 0.005 in either direction). Passed. The `distill_weight=0` path is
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
| Public `ParT_kin.pt` | 100M | 0.74547 | 0.96553 |
| `sanity-dw0-s1` | 10M | 0.73662 | 0.96318 |
| `kd1m` baselines (seeds 3, 4, 5) | 1M | 0.71426 to 0.71519 | 0.95701 to 0.95720 |

- Agrees with the 0.7446 measured on 100k validation jets. The baselines fall short of it by the amount expected
  from 10 and 100 times less training data, not from a defect (the `sanity` gate matched the upstream network at
  equal data).
- Added 2026-12-25 (prereg amendment 5): the project teacher (full features, 100M jets, sha256 `e18a6eb3...`),
  upstream network, `JetClass_full.yaml`, on the same 5M jets: accuracy 0.86031, AUC 0.98773. Job
  `zz-kd4dt-eval-teacher100m-test5m`, outputs in `/kd4dt-vol/zz-kd4dt/eval/teacher100m-test5m/`, numbers in
  `results/teacher100m_test5m.json`. Agrees with 0.8588 on 100k validation jets. On identical jets the
  feature gap at 100M training jets is 0.86031 - 0.74547 = 0.1148 accuracy.

## 2026-12-25: kd1m, KD helps the reference ParT student at 1M training jets (preregistered rule met)

Student: reference ParT, 7 kinematic features. Teacher: the project's full-feature ParT (teacher_acc 0.86 on
training batches in every KD run). 1M training jets (`train_1M_split12`), 30 epochs of 1,024,000 samples, test on
5M jets (`test_20M/*_10[0-4].root`). KD arm `distill_weight=0.9, T=1`; baseline `distill_weight=0`. Paired by seed.
Numbers from `metrics.json`, saved in `results/kd1m.json`.

| Seed | Baseline run | Baseline acc. | KD run | KD acc. | Difference (acc.) | Difference (AUC) |
|---|---|---|---|---|---|---|
| 1 | `kd1m-dw0-t1-s1-a100` | 0.71548 | `kd1m-dw0.9-t1-s1` | 0.72077 | +0.00528 | +0.00172 |
| 2 | `kd1m-dw0-t1-s2-a100` | 0.71456 | `kd1m-dw0.9-t1-s2` | 0.71929 | +0.00473 | +0.00156 |
| 3 | `kd1m-dw0-t1-s3` | 0.71426 | `kd1m-dw0.9-t1-s3` | 0.72055 | +0.00629 | +0.00191 |
| 4 | `kd1m-dw0-t1-s4` | 0.71519 | `kd1m-dw0.9-t1-s4` | 0.71932 | +0.00413 | +0.00085 |
| 5 | `kd1m-dw0-t1-s5` | 0.71455 | `kd1m-dw0.9-t1-s5-a100` | 0.72109 | +0.00655 | +0.00197 |

- Decision rule (prereg `2026-12-23-gpu-plan.md`): all 5 differences positive and mean at least +0.002.
  Met: 5 of 5 positive, mean +0.00540 (standard deviation over seeds 0.00102; smallest +0.00413). One-sided
  sign test p = 0.031. AUC moves the same way, mean +0.00160, 5 of 5 positive.
- Seed spread of the baseline: 0.00051 (standard deviation of the 5 accuracies), so the gain is about 10 times
  the seed noise.
- Descriptive, not part of the rule: the baseline at 10M jets (`sanity-dw0-s1`) is 0.73662 and the public
  100M-jet model 0.74547, so KD at 1M closes about a quarter of the gap between 1M and 10M jets. KD means 0.72021 against 0.71481.
- The teacher was trained on all 100M jets, including the student's 1M: legitimate distillation (no test
  leakage), but the KD arm uses a resource the baseline does not have, and the gain cannot yet be attributed to
  the privileged features alone (that needs a matched-data or kinematics-only teacher control).
- Three runs ran as A100 copies under prereg amendments 3 and 4 (marked above); each seed contributes one pair.
- What this does not show: anything at 10M jets or more (`kd10m`, `base10m`), any other weight or temperature,
  or transfer to another dataset. Five seeds at one setting is the planned evidence for this step, not a paper
  claim on its own.

## 2026-12-25: corrections after an audit (full report: `kd_audit_2026-12-25.md` in the owner's outputs)

- "About 10 times the seed noise" (kd1m section) overstates it. The standard deviation of a difference of two
  runs is about 0.0007, and of the 5 paired differences 0.0010, so the mean gain is about 5 times that. Pairing
  is nominal: the same seed and command gave epoch-0 validation accuracy 0.63835 (`kd1m-dw0-t1-s1`, partial)
  and 0.65107 (`kd1m-dw0-t1-s1-a100`). The result also holds unpaired: lowest KD run 0.71929, highest baseline
  0.71548.
- The sanity gate shows that the two code paths agree within 0.0003 at this project's 10M budget (51M
  samples, one run each, reference unseeded). It does not show that either reproduces the upstream recipe
  (500M samples).
- Which copy counted for seeds 1, 2 and 5 deviated from the letter of amendment 3; see the note at the end of
  `results/prereg/2026-12-23-gpu-plan.md`.
- The `kd1m` baselines overfit: validation accuracy peaks near 0.715 around epoch 11 and ends near 0.708, while
  KD ends near 0.718 (`weaver.log` of `kd1m-dw0-t1-s3`, `kd1m-dw0.9-t1-s3`). The tested checkpoint is the
  best-validation one, so the +0.0054 is not inflated by the late decline, but part of the gain may be
  regularisation rather than information from the extra features. No regularised baseline has been run.
- Implementation audit: no defect found in the loss, its gradient or the feature selection
  (`tests/test_kd_reference.py`). KD costs about 1.3 times the step time and 6 MiB more peak GPU memory at
  batch 512 on an RTX 3080 (synthetic jets); 1.37 to 1.44 times on the cluster including data loading.

## 2026-12-25: exploratory, a full-feature ParT trained on the student's 1M jets (`teacher1m-full-s1`)

Same recipe as the `kd1m` baseline (same 1M split jets, seed 1, 30 epochs, best-validation checkpoint, same 5M
test jets), but with all 17 features. One run, no decision rule. Numbers in `results/teacher1m_full_s1.json`.

| Model | Features | Training jets | Test accuracy | Test AUC |
|---|---|---|---|---|
| Project teacher | 17 | 100M | 0.86031 | 0.98773 |
| `teacher1m-full-s1` | 17 | 1M | 0.82388 | 0.98156 |
| KD student, `kd1m` (mean of 5) | 7 | 1M | 0.72021 | |
| Baseline, `kd1m` (mean of 5) | 7 | 1M | 0.71481 | |

- At 1M jets the 10 extra features are worth about 0.109 accuracy (0.8239 against 0.7148), close to the 0.115 at
  100M jets. The KD student recovers 0.0054 of that.
- An earlier attempt of this run was evicted and restarted from scratch (`teacher1m-full-s1.interrupted-1798211344`).

## 2026-12-25: kd10m screen, `dw=0.9, T=1` is carried to seeds 2 and 3 (one seed per setting, no claim)

Six KD settings at 10M training jets, seed 1, each against `sanity-dw0-s1`. Selection by prereg amendment 7:
best checkpoints rescored on the fixed subset `val_5M/*_124.root` (1M jets; job `zz-kd4dt-eval-kd10m-val124`,
outputs in `/kd4dt-vol/zz-kd4dt/eval/kd10m-val124/`, numbers in `results/kd10m_val124.json`). Test numbers from
`metrics.json` (`results/kd10m_screen.json`), opened only after the pick.

| Setting | Val. accuracy (fixed 1M) | Val. AUC | AUC guard | Test accuracy | Test AUC | Test difference to baseline |
|---|---|---|---|---|---|---|
| baseline `sanity-dw0-s1` | 0.73805 | 0.96333 | | 0.73662 | 0.96318 | |
| `dw=0.5, T=1` | 0.73914 | 0.96374 | pass | 0.73794 | 0.96359 | +0.00132 |
| `dw=0.5, T=2` | 0.73909 | 0.96277 | fail | 0.73789 | 0.96262 | +0.00127 |
| `dw=0.5, T=4` | 0.73819 | 0.95990 | fail | 0.73651 | 0.95966 | -0.00011 |
| `dw=0.9, T=1` | 0.73953 | 0.96386 | pass | 0.73815 | 0.96372 | +0.00153 |
| `dw=0.9, T=2` | 0.73881 | 0.96203 | fail | 0.73745 | 0.96189 | +0.00083 |
| `dw=0.9, T=4` | 0.73683 | 0.95778 | fail | 0.73527 | 0.95757 | -0.00135 |

- Pick: `dw=0.9, T=1`, the highest accuracy among the two settings that pass the AUC guard. It is the setting
  used at 1M jets. The old rule's input (weaver's per-epoch validation accuracy) was not consulted.
- Higher temperature lowers AUC at both weights (T=4 loses 0.003 to 0.006) while accuracy moves much less.
- Size, descriptive: the test differences of the T=1 settings (+0.0013, +0.0015) are about a quarter of the
  +0.0054 at 1M jets and about 2 to 3 times the spread of the three 10M baselines (0.73595, 0.73619, 0.73662;
  standard deviation 0.0003). One seed each: this is a screen, not evidence that KD helps at 10M.
- Caveat from amendment 7: the rule was changed after the screen had finished, with the T=4 test result known.
  The pick does not depend on that: `dw=0.9, T=1` also has the highest fixed-subset accuracy without the guard.
- Next (amendment 5): `dw=0.9, T=1` at seeds 2 and 3 against `base10m-dw0-s2` and `base10m-dw0-s3`.

## 2026-12-26: kd10m confirmation, both seeds positive but the preregistered threshold is narrowly missed

`dw=0.9, T=1` at 10M training jets, fresh seeds 2 and 3, against `base10m-dw0-s2` and `base10m-dw0-s3`; test on
the 5M jets. Numbers from `metrics.json`, saved in `results/kd10m_confirm.json`.

| Seed | Baseline | KD | Difference (acc.) | Counts for the rule |
|---|---|---|---|---|
| 1 (screen run, selected) | 0.73662 | 0.73815 | +0.00153 | no |
| 2 | 0.73595 | 0.73811 | +0.00216 | yes |
| 3 | 0.73619 | 0.73791 | +0.00172 | yes |

- Rule (amendment 5): both paired differences positive and their mean at least +0.002. Result: both positive,
  mean +0.00194. Not met, by 0.00006. The rule is applied as written.
- Descriptive: with seed 1 the mean is +0.00180, 3 of 3 positive, and every KD run is above every baseline
  (lowest KD 0.73791, highest baseline 0.73662; baseline standard deviation 0.0003). The gain at 10M is about a
  third of the +0.0054 at 1M. Two pairs cannot support a claim either way (amendment 5).
- By the plan's wording this is "helps at 1M, not established at 10M", not "the gain shrinks with data"; the
  difference between the 1M and 10M gains has not been tested.

## 2026-12-26: exploratory control `kd1m-t1m`, KD from a teacher trained on the student's own 1M jets

Same as the `kd1m` KD arm (`dw=0.9, T=1`, seeds 1 to 5, same baselines) except the teacher:
`teacher1m-full-s1` (17 features, trained on the same 1M jets, test accuracy 0.8239; `teacher_acc` on training
batches 0.836 to 0.846) in place of the 100M-jet teacher (0.8603). No decision rule. `results/kd1m_t1m.json`.

| Seed | Baseline | KD, 1M-jet teacher | Difference | KD, 100M-jet teacher | Difference |
|---|---|---|---|---|---|
| 1 | 0.71548 | 0.71820 | +0.00272 | 0.72077 | +0.00528 |
| 2 | 0.71456 | 0.71660 | +0.00203 | 0.71929 | +0.00473 |
| 3 | 0.71426 | 0.71740 | +0.00314 | 0.72055 | +0.00629 |
| 4 | 0.71519 | 0.71814 | +0.00296 | 0.71932 | +0.00413 |
| 5 | 0.71455 | 0.71727 | +0.00273 | 0.72109 | +0.00655 |

- KD from the 1M-jet teacher: 5 of 5 positive, mean +0.00272 (standard deviation 0.0004). KD from the 100M-jet
  teacher gains a further +0.00268 on average (5 of 5 seeds higher).
- So about half of the `kd1m` gain survives when the teacher has seen no jets beyond the student's 1M, and
  about half goes with the teacher's 100 times larger training set (or its higher accuracy; the two are not
  separated).
- What this does not show: that the surviving half comes from the extra features. A teacher with the same
  7 features, or a label-smoothing baseline, would give the regularisation-only number; neither has been run.
  The 1M-jet teacher is one training run (seed 1).

## Not yet known

- Whether the KD gain holds at 10M training jets (`kd10m` screen, then `base10m` comparison).
- Whether a distilled student transfers better to TopLandscape (not registered yet).
- Why the 2025 `kin_mean` evaluation gave 0.4420 (suspected train/evaluation fill mismatch; not checked).

## 2026-12-27: attribution at 1M jets (prereg amendment 8)

All 20 rows of `results/attribution1m.json` (`runs results kd1m kd1m-tkin ls1m`), test accuracy and AUC on the 5M
test jets, seeds 1 to 5. Every `kd1m-tkin` run logged `Teacher features: kin idx=[0, 1, 2, 3, 4, 15, 16]`, a strict
load of `ParT_kin.pt` (235 tensors) and `teacher_acc` 0.747 on training batches (`weaver.log` of seeds 1 and 5 read).

| Arm (1M training jets, kinematics-only student) | Accuracy, seeds 1 to 5 | Mean | Mean AUC | Mean gain over baseline |
|---|---|---|---|---|
| Baseline (`kd1m-dw0`) | 0.71548, 0.71456, 0.71426, 0.71519, 0.71455 | 0.71481 | 0.95715 | |
| Label smoothing 0.1 (`ls1m`) | 0.71615, 0.71570, 0.71474, 0.71415, 0.71528 | 0.71520 | 0.95673 | +0.00040 (4 of 5 positive) |
| KD, full-feature teacher (`kd1m`) | 0.72077, 0.71929, 0.72055, 0.71932, 0.72109 | 0.72021 | 0.95875 | +0.00540 (5 of 5) |
| KD, kinematics-only teacher (`kd1m-tkin`) | 0.73899, 0.73910, 0.73896, 0.73894, 0.73918 | 0.73903 | 0.96394 | +0.02423 (5 of 5) |

Preregistered quantities:
- F(s), full-teacher KD minus kin-teacher KD: -0.01822, -0.01981, -0.01840, -0.01962, -0.01809; mean -0.01883,
  0 of 5 positive. Rule not met: **not shown that the extra features add to the gain.**
- S(s), full-teacher KD minus label smoothing: +0.00461, +0.00359, +0.00582, +0.00518, +0.00582; mean +0.00500,
  5 of 5 positive. Rule met: **the gain is more than label smoothing at 0.1.**

Beyond the rules (descriptive; the rule for F tested one direction only and set no rule for the reverse):
- F is negative at every seed, by about 0.019. With the same loss, weight, temperature, data and budget, the
  kinematics-only teacher gives about 4.5 times the gain of the full-feature teacher, although it is the weaker
  model (0.74547 against 0.86031 on these test jets).
- The 1M-jet student taught by `ParT_kin.pt` (0.73903) is above the 10M-jet baselines trained from labels
  (0.73595 to 0.73662) and 0.0064 below its teacher.
- Label smoothing at 0.1 gives no gain here (and lower AUC), so generic target softening at that value does not
  explain either KD gain.

What this does and does not show:
- It does not support the project's premise at 1M jets: nothing here shows that the teacher's extra features
  help a kinematics-only student. A teacher that sees what the student sees is the better teacher. One reading
  (not tested): the full-feature teacher's outputs depend on inputs the student lacks, so part of its soft target
  is unpredictable from kinematics and acts as noise.
- Both teachers were trained on 100M jets that include the student's 1M. So `kd1m-tkin` measures how well soft
  labels carry a 100M-jet kinematics-only model into a student that sees 1M jets; it is not a claim about
  features. `kd1m-t1m` showed that about half of the full-teacher gain needs the teacher's larger training set.
- Not tested: other temperatures or weights for either teacher at 1M (the full teacher's best setting may
  differ), more student data (at 10M the kin teacher's own ceiling, 0.7455, is close to the baseline), and
  transfer to other datasets, which is the project's actual target.
- Pairing by seed is nominal (see the audit note), and the kd1m KD numbers were known before these runs.
