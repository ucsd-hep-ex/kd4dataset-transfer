# kd4dataset-transfer

Knowledge distillation across input feature sets: a Particle Transformer trained on all JetClass particle
features (kinematics, particle ID, track displacement) teaches a student that sees only the kinematic ones,
so that the student transfers to datasets that lack the extra features.

## Quick start

```bash
uv sync --extra dev
scripts/check.sh          # unit tests, then weaver end to end on synthetic data (about 4 minutes on 4 CPU cores)
```

A run is an entry in `kd4dataset_transfer/registry.py`:

```bash
uv run python -m kd4dataset_transfer.runs list                              # all runs
uv run python -m kd4dataset_transfer.runs cmd sanity-dw0-s1                 # the exact weaver command
uv run python -m kd4dataset_transfer.runs manifest sanity --out queue/      # Kubernetes manifests
kubectl apply -f queue/zz-kd4dt-sanity-dw0-s1.yaml
```

Outputs of a run land in `/kd4dt-vol/zz-kd4dt/runs/<run id>/` on the project volume and are readable at
https://kd4dt-vol.nrp-nautilus.io/zz-kd4dt/runs/.

## How the distillation works

`networks/kd_part.py` runs on unmodified `weaver-core`. The baseline and the KD arm use the same training
loop and the same data config (`configs/data/JetClass_full.yaml`); they differ only in
`--network-option distill_weight`. The student selects its 7 features by name, so its checkpoints are
interchangeable with the reference kinematics-only ParT. The teacher is loaded strictly, frozen, and its
accuracy on training batches is logged and checked.

## Where things are

`CLAUDE.md` has the layout, the rules for runs and the compute setup. `results/findings.md` has what is
known so far, including why the 2025 KD runs did not test distillation. `results/prereg/` has the decision
rules for runs, written before they start.
