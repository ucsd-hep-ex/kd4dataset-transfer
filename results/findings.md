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

## Not yet known

- Whether `distill_weight=0` through `kd_part.py`, trained from scratch, reaches the reference accuracy at
  matched budget (`sanity` group; needs a GPU).
- Whether KD improves the reference ParT student, and up to which training size (`kd1m`, then `kd10m`).
- Whether a distilled student transfers better to TopLandscape (not registered yet).
- Why the 2025 `kin_mean` evaluation gave 0.4420 (suspected train/evaluation fill mismatch; not checked).
