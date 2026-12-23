"""All runs of the project. Add runs; never change one that has been launched (tests/test_runs.py enforces it)."""
from kd4dataset_transfer.runs import Run, register

TRAIN_10M = '*_00[0-9].root'   # 10 files per class
TRAIN_1M = '*_000.root'        # 1 file per class
TEST_5M = '*_10[0-4].root'     # 5 of the 20 test files per class: 5M jets, 0.02% statistical error on accuracy


def kd(dw, temp, seed, **kw):
    opts = (('distill_weight', dw), ('temp', temp), ('seed', seed))
    return dict(options=opts, needs_teacher=dw > 0, **kw)


# --- sanity: does distill_weight=0 through kd_part.py reproduce the standard kinematics-only ParT? -------------
register(
    Run('sanity-ref-kin-s1', 'sanity', 'upstream ParT network on the kin data config, 10M jets',
        network='example_ParticleTransformer.py', data_config='JetClass_kin.yaml', train_glob=TRAIN_10M,
        test_glob=TEST_5M),
    Run('sanity-dw0-s1', 'sanity', 'kd_part.py, distill_weight=0, 10M jets (also the KD baseline, seed 1)',
        train_glob=TRAIN_10M, test_glob=TEST_5M, **kd(0, 2, 1)),
)

# --- kd10m: first real KD runs, 10M jets, paired with sanity-dw0-s1 by seed -----------------------------------
for _dw in (0.5, 0.9):
    for _t in (1, 2, 4):
        register(Run('kd10m-dw%g-t%g-s1' % (_dw, _t), 'kd10m', 'KD, 10M jets', train_glob=TRAIN_10M, test_glob=TEST_5M,
                     **kd(_dw, _t, 1)))

# --- smoke: a few minutes on one GPU; checks image, paths, teacher loading, the guard and output writing ------
register(Run('smoke-kd-s1', 'smoke', 'KD on 1M jets for 400 steps, test on 1M jets',
             options=(('distill_weight', 0.5), ('temp', 1), ('seed', 1), ('kd_log_every', 50)), needs_teacher=True,
             train_glob=TRAIN_1M, test_glob='*_100.root', num_epochs=2, samples_per_epoch=102_400,
             samples_per_epoch_val=51_200))

# --- kd1m: the small-data test with the reference ParT student, 1M jets (one file per class), 5 paired seeds ---
for _s in (1, 2, 3, 4, 5):
    for _dw in (0, 0.9):
        register(Run('kd1m-dw%g-t1-s%d' % (_dw, _s), 'kd1m', 'ParT student on 1M jets, %s' % ('KD' if _dw else 'baseline'),
                     train_glob=TRAIN_1M, test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000,
                     **kd(_dw, 1, _s)))

# --- base10m: two more baseline seeds at 10M jets, to measure seed noise next to sanity-dw0-s1 -----------------
for _s in (2, 3):
    register(Run('base10m-dw0-s%d' % _s, 'base10m', 'kd_part.py, distill_weight=0, 10M jets', train_glob=TRAIN_10M,
                 test_glob=TEST_5M, **kd(0, 2, _s)))
