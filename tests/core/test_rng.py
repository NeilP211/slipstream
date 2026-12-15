"""Counter-based uniforms: range, uniformity, determinism and stream separation."""

import subprocess
import sys

import numpy as np
import pytest
from scipy import stats

from slipstream.core import rng


def test_values_lie_in_unit_interval():
    vals = [rng.uniform(s, p, st) for s in range(20) for p in range(50) for st in range(4)]
    assert min(vals) >= 0.0
    assert max(vals) < 1.0


def test_extreme_inputs_stay_in_range():
    top = 2**64 - 1
    for args in [(0, 0, 0), (top, top, top), (top, 0, 3), (0, top, 1)]:
        u = rng.uniform(*args)
        assert 0.0 <= u < 1.0


def test_values_are_multiples_of_2_to_the_minus_53():
    for p in range(100):
        u = rng.uniform(7, p, 0)
        assert (u * 2.0**53).is_integer()


def test_100k_draws_pass_a_20_bin_chi_square(report):
    u = rng.uniforms(12345, np.arange(100_000), rng.STREAM_TOKEN)
    counts, _ = np.histogram(u, bins=20, range=(0.0, 1.0))
    res = stats.chisquare(counts)
    report(f"rng 20-bin chi-square on 100,000 draws: stat {res.statistic:.2f}, p {res.pvalue:.4f}")
    assert counts.sum() == 100_000
    assert res.pvalue > 0.001


def test_draws_across_seeds_and_streams_are_uniform():
    # seeds vary fastest here, so a weak dependence on seed would show up
    u = np.array([rng.uniform(s, 3, st) for s in range(25_000) for st in range(4)])
    counts, _ = np.histogram(u, bins=20, range=(0.0, 1.0))
    assert stats.chisquare(counts).pvalue > 0.001


def test_value_depends_only_on_the_triple():
    triples = [(s, p, st) for s in (0, 1, 99) for p in (0, 1, 17, 4096) for st in range(4)]
    first = {t: rng.uniform(*t) for t in triples}
    # a different call order, interleaved with unrelated draws, gives the same values
    for t in reversed(triples):
        rng.uniform(t[0] + 1000, t[1] + 5, t[2])
        assert rng.uniform(*t) == first[t]
    batch = rng.uniforms(99, np.array([4096, 0, 17, 1]), 2)
    assert list(batch) == [first[(99, 4096, 2)], first[(99, 0, 2)], first[(99, 17, 2)],
                           first[(99, 1, 2)]]


def test_value_is_the_same_in_a_fresh_process():
    code = "from slipstream.core import rng; print(repr(rng.uniform(42, 1000, 3)))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert float(out.stdout.strip()) == rng.uniform(42, 1000, 3)


def test_pinned_value_matches_the_documented_construction():
    import hashlib
    import struct

    d = hashlib.blake2b(struct.pack("<QQQ", 5, 6, 1), digest_size=8).digest()
    expect = (int.from_bytes(d, "big") >> 11) * 2.0**-53
    assert rng.uniform(5, 6, 1) == expect


def test_streams_differ():
    for s in range(50):
        for p in range(50):
            vals = {rng.uniform(s, p, st) for st in range(4)}
            assert len(vals) == 4


def test_streams_are_uncorrelated():
    pos = np.arange(20_000)
    rows = np.stack([rng.uniforms(3, pos, st) for st in range(4)])
    corr = np.corrcoef(rows)
    off = corr[~np.eye(4, dtype=bool)]
    # sd of a sample correlation at n = 20,000 is about 0.007
    assert np.abs(off).max() < 0.04


def test_neighbouring_seeds_and_positions_differ():
    assert rng.uniform(0, 0, 0) != rng.uniform(1, 0, 0)
    assert rng.uniform(0, 0, 0) != rng.uniform(0, 1, 0)
    lag = rng.uniforms(8, np.arange(20_001), 0)
    assert abs(np.corrcoef(lag[:-1], lag[1:])[0, 1]) < 0.04


def test_stream_constants():
    assert (rng.STREAM_TOKEN, rng.STREAM_DRAFT, rng.STREAM_ACCEPT, rng.STREAM_RESIDUAL) == (
        0, 1, 2, 3)


@pytest.mark.parametrize("bad", [(-1, 0, 0), (0, -1, 0), (0, 0, -1), (2**64, 0, 0), (0, 2**64, 0)])
def test_out_of_range_inputs_raise(bad):
    with pytest.raises(ValueError):
        rng.uniform(*bad)


def test_non_integer_inputs_raise():
    with pytest.raises(TypeError):
        rng.uniform(1.5, 0, 0)
    with pytest.raises(TypeError):
        rng.uniform(1, True, 0)


def test_numpy_integers_are_accepted():
    assert rng.uniform(np.int64(3), np.uint32(4), np.int8(2)) == rng.uniform(3, 4, 2)
