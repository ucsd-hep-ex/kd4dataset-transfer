"""All runs of the project. Add runs; never change one that has been launched (tests/test_runs.py enforces it)."""
import dataclasses

from kd4dataset_transfer.runs import CHOSEN, RUNS, Run, register

TRAIN_10M = '*_00[0-9].root'   # 10 files per class
TRAIN_1M = '*_000.root'        # 1 file per class
# the same 1M jets, each file cut in 12 pieces (scripts/split_root.py) so that each of the 6 data workers gets
# every class; with TRAIN_1M a worker reads only 1 or 2 classes and batches are nearly single-class
TRAIN_1M_SPLIT = dict(train_dir='train_1M_split12', train_glob='*_000_p*.root')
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
# the same reference run under its own id, queued on a 3090/A10/4090 while sanity-ref-kin-s1 waits for an A100;
# the copy that starts first counts and the other is deleted (prereg amendment 2)
register(Run('sanity-ref-kin-s1-gpu', 'sanity', 'same as sanity-ref-kin-s1, rendered with --gpu gpu',
             network='example_ParticleTransformer.py', data_config='JetClass_kin.yaml', train_glob=TRAIN_10M,
             test_glob=TEST_5M, copy_of='sanity-ref-kin-s1'))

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
# same run under its own id (own output directory), launched on an A100 next to smoke-kd-s1 on a 3090/A10/4090
register(Run('smoke-kd-s1-a100', 'smoke', 'same as smoke-kd-s1, rendered with --gpu a100',
             options=(('distill_weight', 0.5), ('temp', 1), ('seed', 1), ('kd_log_every', 50)), needs_teacher=True,
             train_glob=TRAIN_1M, test_glob='*_100.root', num_epochs=2, samples_per_epoch=102_400,
             samples_per_epoch_val=51_200))
# smoke-kd-s1-a100 on the split training files: checks the fix of prereg amendment 1 before kd1m
register(Run('smoke-split-kd-s1-a100', 'smoke', 'smoke-kd-s1-a100 on train_1M_split12',
             options=(('distill_weight', 0.5), ('temp', 1), ('seed', 1), ('kd_log_every', 50)), needs_teacher=True,
             test_glob='*_100.root', num_epochs=2, samples_per_epoch=102_400, samples_per_epoch_val=51_200,
             **TRAIN_1M_SPLIT))

# --- kd1m: the small-data test with the reference ParT student, 1M jets (12 pieces per class), 5 paired seeds
for _s in (1, 2, 3, 4, 5):
    for _dw in (0, 0.9):
        register(Run('kd1m-dw%g-t1-s%d' % (_dw, _s), 'kd1m', 'ParT student on 1M jets, %s' % ('KD' if _dw else 'baseline'),
                     test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000, **TRAIN_1M_SPLIT,
                     **kd(_dw, 1, _s)))

# A100 copies of two kd1m baselines that waited 8 to 10 h for a 3090/A10/4090; the first copy to start counts and
# the other is deleted while pending (prereg amendment 3)
for _s in (1, 2):
    _base = RUNS['kd1m-dw0-t1-s%d' % _s]
    register(dataclasses.replace(_base, id=_base.id + '-a100', note=_base.note + ', A100 copy', copy_of=_base.id))
# A100 copy of the seed-5 KD run, queued again for 4 h after an eviction (prereg amendment 4)
_kd = RUNS['kd1m-dw0.9-t1-s5']
register(dataclasses.replace(_kd, id=_kd.id + '-a100', note=_kd.note + ', A100 copy', copy_of=_kd.id))

# --- teacher1m (exploratory): a full-feature ParT trained on the same 1M jets and budget as the kd1m baseline -----
register(Run('teacher1m-full-s1', 'teacher1m', 'kd_part.py, all 17 features, distill_weight=0, 1M jets',
             test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000, **TRAIN_1M_SPLIT,
             options=(('distill_weight', 0), ('temp', 1), ('seed', 1), ('student_features', 'full'))))

# --- kd1m-t1m (exploratory control, prereg amendment 5): KD from the 1M-jet full-feature teacher -------------
# if the L40 copy of teacher1m-full-s1 is chosen, point this at its directory before kd1m-t1m is launched
T1M_CKPT = '/kd4dt-vol/zz-kd4dt/runs/teacher1m-full-s1/net_best_epoch_state.pt'
for _s in (1, 2, 3, 4, 5):
    register(Run('kd1m-t1m-dw0.9-t1-s%d' % _s, 'kd1m-t1m', 'ParT student on 1M jets, KD from teacher1m-full-s1',
                 test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000, **TRAIN_1M_SPLIT,
                 options=(('distill_weight', 0.9), ('temp', 1), ('seed', _s), ('teacher_ckpt', T1M_CKPT))))

# --- base10m: two more baseline seeds at 10M jets, to measure seed noise next to sanity-dw0-s1 -----------------
for _s in (2, 3):
    register(Run('base10m-dw0-s%d' % _s, 'base10m', 'kd_part.py, distill_weight=0, 10M jets', train_glob=TRAIN_10M,
                 test_glob=TEST_5M, **kd(0, 2, _s)))

# --- kd10m confirmation (prereg amendments 5 and 7): the screen's pick, dw=0.9 T=1, at fresh seeds 2 and 3,
# paired with base10m-dw0-s2 and base10m-dw0-s3
for _s in (2, 3):
    register(Run('kd10m-dw0.9-t1-s%d' % _s, 'kd10m-confirm', 'KD, 10M jets, confirmation of the screen pick',
                 train_glob=TRAIN_10M, test_glob=TEST_5M, **kd(0.9, 1, _s)))

# L40/L40S copies (prereg amendment 6): runs pending about 4 h with no free A100 or 3090/A10/4090 card
for _id in ('kd10m-dw0.5-t1-s1', 'kd10m-dw0.5-t2-s1', 'kd10m-dw0.5-t4-s1', 'kd10m-dw0.9-t1-s1', 'kd10m-dw0.9-t2-s1',
            'base10m-dw0-s2', 'teacher1m-full-s1'):
    register(dataclasses.replace(RUNS[_id], id=_id + '-l40', note=RUNS[_id].note + ', L40/L40S copy', copy_of=_id))

# --- attribution at 1M jets (prereg amendment 8): is the kd1m gain from the teacher's extra features? ----------
# kd1m-tkin: the kd1m KD setting with the public kinematics-only ParT (100M jets) as the teacher
KIN_CKPT = '/kd4dt-vol/AlexTestScripts/particle_transformer/models/ParT_kin.pt'
# ls1m: the kd1m baseline with label smoothing 0.1 and no teacher
for _s in (1, 2, 3, 4, 5):
    register(Run('kd1m-tkin-dw0.9-t1-s%d' % _s, 'kd1m-tkin', 'ParT student on 1M jets, KD from the public ParT_kin.pt',
                 test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000, **TRAIN_1M_SPLIT,
                 options=(('distill_weight', 0.9), ('temp', 1), ('seed', _s), ('teacher_ckpt', KIN_CKPT),
                          ('teacher_features', 'kin'))))
    register(Run('ls1m-e0.1-s%d' % _s, 'ls1m', 'ParT student on 1M jets, label smoothing 0.1, no teacher',
                 test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000, **TRAIN_1M_SPLIT,
                 options=(('distill_weight', 0), ('temp', 1), ('seed', _s), ('label_smoothing', 0.1))))

# Teachers (owner, 2026-12-27): only publicly available checkpoints from now on (MODELS below and KIN_CKPT). A
# teacher is trained by the project only where no public one exists (a teacher trained on the student's own 1M
# jets: T1M_CKPT, kd1m-tk1m). Runs with `needs_teacher=True` used the project's 2025 full-feature teacher, which
# is retired; tests/test_metrics_and_runs.py freezes that list.
# --- teacher grid at 1M jets (prereg amendment 9): which teacher helps the kinematics-only student? -----------
# all with the kd1m KD setting (dw=0.9, T=1), seeds 1 to 5, paired with the kd1m baselines
MODELS = '/kd4dt-vol/AlexTestScripts/particle_transformer/models'
TEACHER_GRID = {
    # kin-only teacher trained on the student's own 1M jets: the counting seed-1 kd1m baseline (born-again control,
    # the kin counterpart of kd1m-t1m)
    'kd1m-tk1m': ('/kd4dt-vol/zz-kd4dt/runs/kd1m-dw0-t1-s1-a100/net_best_epoch_state.pt', 'kin',
                  'KD from the 1M-jet kin baseline kd1m-dw0-t1-s1-a100'),
    # public 13-feature teacher (kinematics + particle ID, 100M jets)
    'kd1m-tkinpid': (MODELS + '/ParT_kinpid.pt', 'kinpid', 'KD from the public ParT_kinpid.pt'),
    # public full-feature teacher: same provenance as ParT_kin.pt (the kd1m teacher is a 2025 retraining)
    'kd1m-tfullpub': (MODELS + '/ParT_full.pt', 'full', 'KD from the public ParT_full.pt'),
}
for _g, (_ckpt, _feat, _note) in TEACHER_GRID.items():
    for _s in (1, 2, 3, 4, 5):
        register(Run('%s-dw0.9-t1-s%d' % (_g, _s), _g, 'ParT student on 1M jets, ' + _note,
                     test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000, **TRAIN_1M_SPLIT,
                     options=(('distill_weight', 0.9), ('temp', 1), ('seed', _s), ('teacher_ckpt', _ckpt),
                              ('teacher_features', _feat))))

# --- KD setting screen at 1M jets, matched for two teachers (prereg amendment 13, 2026-12-29) -----------------
# does the teacher ordering of amendment 9 (kin better than full at dw=0.9, T=1) hold at other KD settings?
# the kd1m-tkin and kd1m-tfullpub commands at three more settings, seeds 1 to 3, paired with the kd1m baselines
for _g, _file, _feat in (('kd1m-tkin-hp', 'ParT_kin.pt', 'kin'), ('kd1m-tfullpub-hp', 'ParT_full.pt', 'full')):
    for _dw, _t in ((0.9, 2), (0.9, 4), (0.5, 1)):
        for _s in (1, 2, 3):
            register(Run('%s-dw%g-t%d-s%d' % (_g[:-3], _dw, _t, _s), _g,
                         'ParT student on 1M jets, KD from the public %s, setting screen' % _file,
                         test_glob=TEST_5M, num_epochs=30, samples_per_epoch=1_024_000, **TRAIN_1M_SPLIT,
                         options=(('distill_weight', _dw), ('temp', _t), ('seed', _s),
                                  ('teacher_ckpt', MODELS + '/' + _file), ('teacher_features', _feat))))

# --- kd10m-tfullpub (prereg amendment 10, owner 2026-12-27): the kd10m comparison with the public full teacher ---
# same setting as kd10m-confirm (dw=0.9, T=1), seeds 1 to 3, paired with sanity-dw0-s1, base10m-dw0-s2 and -s3
for _s in (1, 2, 3):
    register(Run('kd10m-tfullpub-dw0.9-t1-s%d' % _s, 'kd10m-tfullpub', 'KD, 10M jets, public ParT_full.pt as teacher',
                 train_glob=TRAIN_10M, test_glob=TEST_5M,
                 options=(('distill_weight', 0.9), ('temp', 1), ('seed', _s), ('teacher_ckpt', MODELS + '/ParT_full.pt'),
                          ('teacher_features', 'full'))))

# --- teacher grid at 10M jets (prereg amendment 11, owner 2026-12-28): the 1M teacher comparison at 10M ---------
# the kd10m-tfullpub command with the public kin or 13-feature teacher; kd10m-tfullpub is the full-feature arm
for _g, _file, _feat in (('kd10m-tkin', 'ParT_kin.pt', 'kin'), ('kd10m-tkinpid', 'ParT_kinpid.pt', 'kinpid')):
    for _s in (1, 2, 3):
        register(Run('%s-dw0.9-t1-s%d' % (_g, _s), _g, 'KD, 10M jets, public %s as teacher' % _file,
                     train_glob=TRAIN_10M, test_glob=TEST_5M,
                     options=(('distill_weight', 0.9), ('temp', 1), ('seed', _s), ('teacher_ckpt', MODELS + '/' + _file),
                              ('teacher_features', _feat))))

# --- 100M jets (prereg amendment 12, owner 2026-12-28): the teacher comparison on the full training set --------
# all 1,000 training files with the schedule of upstream train_JetClass.sh (50 epochs of 10.24M jets, validation on
# 1.28M), which is 10 times the samples of the 10M runs; one seed first. A run lasts about 2 days, so an
# interrupted job resumes after its last saved epoch.
FULL_100M = dict(train_glob='*.root', test_glob=TEST_5M, num_epochs=50, samples_per_epoch=10_240_000,
                 samples_per_epoch_val=1_280_000, resume=True, memory_gi=80)
# seeds 2 and 3 (prereg amendment 14, owner 2026-12-31): seed 1 showed no difference above 0.1 pp
for _s in (1, 2, 3):
    register(Run('base100m-dw0-s%d' % _s, 'base100m', 'kd_part.py, distill_weight=0, 100M jets',
                 options=(('distill_weight', 0), ('temp', 2), ('seed', _s)), **FULL_100M))
    for _g, _file, _feat in (('kd100m-tkin', 'ParT_kin.pt', 'kin'), ('kd100m-tkinpid', 'ParT_kinpid.pt', 'kinpid'),
                             ('kd100m-tfullpub', 'ParT_full.pt', 'full')):
        register(Run('%s-dw0.9-t1-s%d' % (_g, _s), _g, 'KD, 100M jets, public %s as teacher' % _file,
                     options=(('distill_weight', 0.9), ('temp', 1), ('seed', _s), ('teacher_ckpt', MODELS + '/' + _file),
                              ('teacher_features', _feat)), **FULL_100M))
# smoke-100m: the 100M data path, memory request and resume, 3 short epochs
register(Run('smoke-100m-s1', 'smoke', '100M data path, 80Gi and resume: 3 short epochs',
             options=(('distill_weight', 0.9), ('temp', 1), ('seed', 1), ('teacher_ckpt', MODELS + '/ParT_kin.pt'),
                      ('teacher_features', 'kin')),
             **{**FULL_100M, 'test_glob': '*_100.root', 'num_epochs': 3, 'samples_per_epoch': 200 * 512,
                'samples_per_epoch_val': 100 * 512}))

# --- TopLandscape fine-tuning path (prereg amendment 9: path and smoke test only, no comparison yet) ------------
# the ParT-FineTune recipe of upstream train_TopLandscape.sh; the pretrained backbone is loaded strictly by
# networks/finetune_part.py instead of weaver's --load-model-weights
TOP_FINETUNE = dict(network='finetune_part.py', data_config='top_kin.yaml', dataset='top', start_lr=1e-4, num_epochs=20,
                    samples_per_epoch=2400 * 512, samples_per_epoch_val=800 * 512,
                    extra=('--optimizer-option', 'weight_decay', '0.01', '--optimizer-option', 'lr_mult', '("fc.*",50)',
                           '--lr-scheduler', 'none'))
register(Run('smoke-top-ft-kin-s1', 'smoke', 'TopLandscape fine-tuning of the public ParT_kin.pt, 2 short epochs',
             options=(('pretrained', KIN_CKPT), ('seed', 1)),
             **{**TOP_FINETUNE, 'num_epochs': 2, 'samples_per_epoch': 100 * 512, 'samples_per_epoch_val': 50 * 512}))
# the original waited 51 h for an L40/L40S; owner 2026-12-29: "submit on other gpu types". Same run under new ids
# for the generic cards (3090, A10, 4090) and the RTX A6000; the first to start counts (record it in CHOSEN)
for _suffix, _what in (('-gpu', '3090/A10/4090 copy'), ('-a6000', 'RTX A6000 copy')):
    register(dataclasses.replace(RUNS['smoke-top-ft-kin-s1'], id='smoke-top-ft-kin-s1' + _suffix,
                                 note=RUNS['smoke-top-ft-kin-s1'].note + ', ' + _what, copy_of='smoke-top-ft-kin-s1'))

# which copy counts, from the watcher logs (prereg amendments 2 to 6). For the three kd1m entries the original had
# run 5 to 7 epochs and been evicted before its copy started: see the note on amendments 3 and 4 in the prereg.
CHOSEN.update({
    'sanity-ref-kin-s1': 'sanity-ref-kin-s1',          # started 2026-12-24 05:48Z; the -gpu copy deleted unstarted
    'kd1m-dw0-t1-s1': 'kd1m-dw0-t1-s1-a100',           # copy started 19:55Z; original evicted at epoch 6, deleted while re-queued
    'kd1m-dw0-t1-s2': 'kd1m-dw0-t1-s2-a100',           # copy started 18:22Z; original evicted at epoch 5, deleted while re-queued
    'kd1m-dw0.9-t1-s5': 'kd1m-dw0.9-t1-s5-a100',       # copy started 22:41Z; original evicted at epoch 5, deleted while re-queued
    # prereg amendment 6 (2026-12-25): the originals started first; the pending -l40 copies were deleted
    'kd10m-dw0.5-t1-s1': 'kd10m-dw0.5-t1-s1',          # original started by 05:59Z
    'kd10m-dw0.5-t2-s1': 'kd10m-dw0.5-t2-s1',          # original started by 06:37Z
    'kd10m-dw0.5-t4-s1': 'kd10m-dw0.5-t4-s1',          # original started by 06:37Z
    'kd10m-dw0.9-t2-s1': 'kd10m-dw0.9-t2-s1',          # original started by 06:37Z
    'kd10m-dw0.9-t1-s1': 'kd10m-dw0.9-t1-s1',          # original started by 07:06Z
    'base10m-dw0-s2': 'base10m-dw0-s2',                # original started by 07:15Z
    'teacher1m-full-s1': 'teacher1m-full-s1',          # original started by 14:24Z
    'smoke-top-ft-kin-s1': 'smoke-top-ft-kin-s1-a6000',   # copy started 2026-12-30 03:34Z; original and -gpu copy deleted unstarted
})

# originals whose copies are still racing (none started yet); move each to CHOSEN when one starts
RACING = set()
