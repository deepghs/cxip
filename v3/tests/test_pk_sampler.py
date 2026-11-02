import numpy as np
import pytest

from v3.data.pk_sampler import (PKBatchSampler, build_crossed_index, crossed_batches, encode_ids,
                                single_value_ids)


def _labels(n_classes=200, seed=0, min_n=1, max_n=60):
    rng = np.random.default_rng(seed)
    counts = rng.integers(min_n, max_n, size=n_classes)
    labels = np.repeat(np.arange(n_classes), counts)
    return rng.permutation(labels)


def test_global_batch_invariants():
    labels = _labels()
    s = PKBatchSampler(labels, P=32, K=4, seed=1)
    counts = np.bincount(labels)
    for b in range(20):
        gb = s.global_batch(b)
        assert len(gb) == 32
        cls = [int(labels[g[0]]) for g in gb]
        assert len(set(cls)) == 32, 'classes must be distinct'
        for c, g in zip(cls, gb):
            assert len(g) == 4
            assert all(labels[i] == c for i in g)
            if counts[c] >= 4:
                assert len(set(g)) == 4, 'samples distinct when class is big enough'
            else:
                assert len(set(g)) == counts[c], 'small class: all samples used, then repeats'


def test_rank_split_partitions_global_batch():
    labels = _labels()
    P, K, W = 32, 4, 4
    full = PKBatchSampler(labels, P=P, K=K, seed=3)
    ranks = [PKBatchSampler(labels, P=P, K=K, seed=3, rank=r, world_size=W) for r in range(W)]
    for epoch in range(2):
        full.set_epoch(epoch)
        for r in ranks:
            r.set_epoch(epoch)
        its = [iter(r) for r in ranks]
        for b, fb in enumerate(full):
            parts = [next(it) for it in its]
            assert all(len(p) == P * K // W for p in parts)
            assert sum(parts, []) == fb
            # classes whole within a rank
            cls_sets = [set(labels[p].tolist()) for p in parts]
            for i in range(W):
                for j in range(i + 1, W):
                    assert not cls_sets[i] & cls_sets[j]
            if b > 5:
                break


def test_deterministic_and_epoch_dependent():
    labels = _labels()
    a = PKBatchSampler(labels, P=16, K=4, seed=7, num_batches=5)
    b = PKBatchSampler(labels, P=16, K=4, seed=7, num_batches=5)
    assert list(a) == list(b)
    a.set_epoch(1)
    assert list(a) != list(b)
    c = PKBatchSampler(labels, P=16, K=4, seed=8, num_batches=5)
    assert list(c) != list(b)


def test_resume_start_batch():
    labels = _labels()
    a = PKBatchSampler(labels, P=16, K=4, seed=7, num_batches=10)
    a.set_epoch(3)
    full = list(a)
    a.set_epoch(3, start_batch=6)
    assert len(a) == 4
    assert list(a) == full[6:]


def test_alpha_controls_class_frequency():
    # two populations: 10 big classes (500 imgs), 190 small (5 imgs)
    labels = np.concatenate([np.repeat(np.arange(10), 500), np.repeat(np.arange(10, 200), 5)])

    def big_frac(alpha):
        s = PKBatchSampler(labels, P=20, K=2, alpha=alpha, seed=0, num_batches=300)
        cls = np.concatenate([labels[np.asarray(b)] for b in s])
        return np.isin(cls, np.arange(10)).mean()

    f0, f05, f1 = big_frac(0.0), big_frac(0.5), big_frac(1.0)
    assert abs(f0 - 10 / 200) < 0.02          # class-balanced
    assert f0 < f05 < f1
    assert f1 > 0.4                           # instance-balanced favours big classes (capped by P)


def test_group_sampling_creates_same_group_classes():
    labels = _labels(n_classes=400, min_n=4)
    n_classes = labels.max() + 1
    group_of_class = np.arange(n_classes) // 8  # 50 groups of 8 classes
    s_g = PKBatchSampler(labels, P=32, K=2, group_ids=group_of_class, group_frac=0.5, seed=0, num_batches=50)
    s_0 = PKBatchSampler(labels, P=32, K=2, group_ids=None, seed=0, num_batches=50)

    def same_group_pairs(s):
        tot = 0
        for b in range(s.num_batches):
            cls, _ = s.global_batch_classes(b)
            g = group_of_class[cls]
            _, cnt = np.unique(g, return_counts=True)
            tot += (cnt * (cnt - 1) // 2).sum()
        return tot / s.num_batches

    assert same_group_pairs(s_g) > 3 * same_group_pairs(s_0)
    # per-sample group ids give the same class grouping
    s_ps = PKBatchSampler(labels, P=32, K=2, group_ids=group_of_class[labels], group_frac=0.5, seed=0,
                          num_batches=50)
    assert [list(x) for x in [s_ps.global_batch_classes(0)[0]]] == [list(s_g.global_batch_classes(0)[0])]


def test_avoid_same_prefers_distinct_values():
    # each class: 40 samples, 4 distinct "characters" with 10 samples each
    labels = np.repeat(np.arange(50), 40)
    avoid = np.tile(np.repeat(np.arange(4), 10), 50) + 100 * labels
    s = PKBatchSampler(labels, P=16, K=4, avoid_same=avoid, seed=0, num_batches=20)
    for b in range(20):
        for g in s.global_batch(b):
            assert len(set(avoid[g].tolist())) == 4
    # without avoid_same collisions happen
    s2 = PKBatchSampler(labels, P=16, K=4, seed=0, num_batches=20)
    coll = sum(len(set(avoid[g].tolist())) < 4 for b in range(20) for g in s2.global_batch(b))
    assert coll > 0


def test_crossed_groups():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(100), 30)
    chars = rng.integers(0, 40, size=len(labels))
    chars[rng.random(len(labels)) < 0.3] = -1
    idx = build_crossed_index(chars, labels)
    for classes, samples in idx[:20]:
        assert len(set(classes.tolist())) == len(classes) >= 2
        v = chars[samples[0][0]]
        for c, smp in zip(classes, samples):
            assert (labels[smp] == c).all() and (chars[smp] == v).all()
    groups = crossed_batches(chars, labels, n_groups=50, group_size=4, seed=0)
    for g in groups:
        assert len(set(chars[g].tolist())) == 1
        assert len(set(labels[g].tolist())) == len(g) >= 2
    s = PKBatchSampler(labels, P=32, K=4, cross_ids=chars, cross_frac=0.5, cross_size=4, seed=0, num_batches=10)
    for b in range(10):
        cls, fixed = s.global_batch_classes(b)
        assert len(fixed) >= 8
        gb = s.global_batch(b)
        for pos, forced in fixed.items():
            assert gb[pos][0] == forced and labels[forced] == cls[pos]
        # forced samples come in groups sharing the content value
        vals = [chars[f] for f in fixed.values()]
        _, cnt = np.unique(vals, return_counts=True)
        assert (cnt >= 2).all()


def test_errors_and_helpers():
    with pytest.raises(ValueError):
        PKBatchSampler(np.arange(10), P=16, K=2)
    with pytest.raises(ValueError):
        PKBatchSampler(_labels(), P=30, K=2, world_size=4)
    assert encode_ids(['a', None, 'b', 'a', '']).tolist() == [0, -1, 1, 0, -1]
    assert single_value_ids([['x'], [], ['x', 'y'], ['y'], None]).tolist() == [0, -1, -1, 1, -1]


def test_min_count_excludes_small_classes():
    labels = np.concatenate([np.repeat(np.arange(50), 1), np.repeat(np.arange(50, 100), 6)])
    s = PKBatchSampler(labels, P=20, K=4, min_count=2, seed=0, num_batches=30)
    seen = set(np.concatenate([labels[np.asarray(b)] for b in s]).tolist())
    assert seen <= set(range(50, 100))


def test_spread_covers_quantile_strata():
    # each class: 40 samples with years 2000..2019 (2 each); K=4 -> one per 5-year stratum
    labels = np.repeat(np.arange(50), 40)
    year = np.tile(np.repeat(np.arange(2000, 2020), 2), 50)
    s = PKBatchSampler(labels, P=16, K=4, spread=year, seed=0, num_batches=10)
    for b in range(10):
        for g in s.global_batch(b):
            ys = sorted(year[g].tolist())
            assert [(y - 2000) // 5 for y in ys] == [0, 1, 2, 3]
    # avoid_same still preferred inside strata; unknown (-1) spread values are never picked first
    avoid = np.tile(np.arange(40) % 2, 50) + 10 * labels
    year2 = year.copy()
    year2[::7] = -1
    s2 = PKBatchSampler(labels, P=16, K=4, spread=year2, avoid_same=avoid, seed=1, num_batches=10)
    for b in range(10):
        for g in s2.global_batch(b):
            assert (year2[g] >= 0).all() and len(g) == 4


# ---------------------------------------------------------------------------------------
# time-anchored modes
from pathlib import Path

_NONE_FIXTURE = Path(__file__).parent / 'data' / 'pk_none_fixture.npy'


def _none_fixture_sampler(**extra):
    """The configuration whose time=None output was frozen into pk_none_fixture.npy (made with the
    sampler as it was before the time modes existed): avoid + crossed + group paths all active."""
    rng = np.random.default_rng(0)
    counts = rng.integers(8, 60, size=40)
    labels = np.repeat(np.arange(40), counts)
    n = len(labels)
    avoid = rng.integers(0, 4, size=n)
    cross = np.where(rng.random(n) < 0.5, rng.integers(0, 10, size=n), -1)
    return PKBatchSampler(labels, P=8, K=4, seed=0, num_batches=5, avoid_same=avoid, cross_ids=cross,
                          cross_frac=0.5, group_ids=np.arange(40) // 4, **extra)


def _time_data(n_classes=30, per=40, seed=0, span=3650.0):
    """Every class: ``per`` samples evenly spread over ``span`` days (shuffled order)."""
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(n_classes), per)
    time = np.concatenate([rng.permutation(np.linspace(0.0, span, per)) for _ in range(n_classes)])
    return labels, time


def test_time_none_unchanged():
    want = np.load(_NONE_FIXTURE)
    assert want.shape == (5, 32)
    assert np.array_equal(np.asarray(list(_none_fixture_sampler()), dtype=np.int64), want)
    # time given but no mode: still the legacy behaviour
    t = np.random.default_rng(1).uniform(0, 3650, size=len(_none_fixture_sampler().labels))
    assert np.array_equal(np.asarray(list(_none_fixture_sampler(time=t)), dtype=np.int64), want)


def test_time_near_all_within():
    labels, time = _time_data()
    s = PKBatchSampler(labels, P=16, K=4, seed=2, time=time, time_mode='near', near_days=365.0)
    for b in range(10):
        for g in s.global_batch(b):
            assert len(g) == 4 and len(set(g)) == 4
            assert np.all(np.abs(time[g] - time[g[0]]) <= 365.0)


def test_time_spread_split():
    labels, time = _time_data()
    s = PKBatchSampler(labels, P=16, K=4, seed=2, time=time, time_mode='spread', near_days=365.0)
    for b in range(10):
        for g in s.global_batch(b):
            assert len(set(g)) == 4
            d = np.abs(time[g[1:]] - time[g[0]])
            assert int((d <= 365.0).sum()) == 1 and int((d > 365.0).sum()) == 2


def test_time_fallback_pools():
    # class 0: all within 100 days; class 1: every pair > 2 years apart
    labels = np.repeat([0, 1], 10)
    time = np.concatenate([np.linspace(0, 100, 10), np.arange(10) * 800.0])
    for mode in ('near', 'spread'):
        s = PKBatchSampler(labels, P=2, K=4, seed=0, time=time, time_mode=mode, num_batches=20)
        for b in range(20):
            for g in s.global_batch(b):
                assert len(g) == 4 and len(set(g)) == 4, (mode, g)
    # a class smaller than K still uses all its samples, then repeats
    labels = np.concatenate([np.repeat(0, 3), np.repeat(1, 10)])
    time = np.concatenate([[0.0, 1.0, 2.0], np.arange(10) * 800.0])
    s = PKBatchSampler(labels, P=2, K=4, seed=0, time=time, time_mode='spread')
    for g in s.global_batch(0):
        assert len(g) == 4
        assert len(set(g)) == (3 if labels[g[0]] == 0 else 4)


def test_time_forced_is_anchor():
    labels, time = _time_data(n_classes=20)
    cross = np.tile(np.arange(40) % 8, 20)
    s = PKBatchSampler(labels, P=8, K=4, seed=5, time=time, time_mode='spread', near_days=365.0,
                       cross_ids=cross, cross_frac=1.0)
    n_forced = 0
    for b in range(10):
        _, fixed = s.global_batch_classes(b)
        gb = s.global_batch(b)
        for j, g in enumerate(gb):
            d = np.abs(time[g[1:]] - time[g[0]])
            assert int((d <= 365.0).sum()) == 1 and int((d > 365.0).sum()) == 2
            if j in fixed:
                n_forced += 1
                assert g[0] == fixed[j]
    assert n_forced > 0


def test_time_rank_split_and_resume():
    labels, time = _time_data(n_classes=40)
    kw = dict(P=16, K=4, seed=3, time=time, time_mode='spread', num_batches=8)
    full = PKBatchSampler(labels, **kw)
    ranks = [PKBatchSampler(labels, rank=r, world_size=4, **kw) for r in range(4)]
    for epoch in range(2):
        full.set_epoch(epoch)
        for r in ranks:
            r.set_epoch(epoch)
        its = [iter(r) for r in ranks]
        for fb in full:
            assert sum([next(it) for it in its], []) == fb
    full.set_epoch(1)
    want = list(full)
    full.set_epoch(1, start_batch=5)
    assert list(full) == want[5:]
    ranks[2].set_epoch(1, start_batch=5)
    assert list(ranks[2]) == [b[2 * 16:3 * 16] for b in want[5:]]


def test_time_errors():
    labels, time = _time_data(n_classes=4)
    with pytest.raises(ValueError):
        PKBatchSampler(labels, P=2, K=4, time=time, time_mode='near', spread=np.arange(len(labels)))
    with pytest.raises(ValueError):
        PKBatchSampler(labels, P=2, K=4, time_mode='near')
    with pytest.raises(ValueError):
        PKBatchSampler(labels, P=2, K=4, time=time, time_mode='bogus')
    with pytest.raises(ValueError):
        PKBatchSampler(labels, P=2, K=4, time=time[:-1], time_mode='near')
