"""All runs of the project. Add runs; never change one that has been launched (tests/test_runs.py enforces it)."""
from kd4dataset_transfer.runs import Run, register

TRAIN_10M = '*_00[0-9].root'   # 10 files per class
TRAIN_2M = '*_00[0-1].root'    # 2 files per class


def kd(dw, temp, seed, **kw):
    opts = (('distill_weight', dw), ('temp', temp), ('seed', seed))
    return dict(options=opts, needs_teacher=dw > 0, **kw)


# --- sanity: does distill_weight=0 through kd_part.py reproduce the standard kinematics-only ParT? -------------
register(
    Run('sanity-ref-kin-s1', 'sanity', 'upstream ParT network on the kin data config, 10M jets',
        network='example_ParticleTransformer.py', data_config='JetClass_kin.yaml', train_glob=TRAIN_10M),
    Run('sanity-dw0-s1', 'sanity', 'kd_part.py, distill_weight=0, 10M jets (also the KD baseline, seed 1)',
        train_glob=TRAIN_10M, **kd(0, 2, 1)),
)

# --- kd10m: first real KD runs, 10M jets, paired with sanity-dw0-s1 by seed -----------------------------------
for _dw in (0.5, 0.9):
    for _t in (1, 2, 4):
        register(Run('kd10m-dw%g-t%g-s1' % (_dw, _t), 'kd10m', 'KD, 10M jets', train_glob=TRAIN_10M, **kd(_dw, _t, 1)))
