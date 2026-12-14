"""Unit tests of the loris package (no external data).

Run: ``python -m pytest tests/test_loris.py -q`` from the repo root.
"""

from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
import polars as pl
import pytest

import loris
from loris.shuffle import _IS_STOP


def _random_exon(n: int, seed: int) -> str:
    return "".join(np.random.default_rng(seed).choice(list("ACGT"), n))


@pytest.mark.parametrize("k", range(1, 10))
@pytest.mark.parametrize("replicate", range(10))
def test_shuffle_exon_keeps_composition_ends_and_block_size(k: int, replicate: int) -> None:
    seq = _random_exon(151, 7)
    out = loris.shuffle_exon(seq, k, replicate)
    assert len(out) == len(seq) and Counter(out) == Counter(seq)
    assert out[:3] == seq[:3] and out[-3:] == seq[-3:]          # 3 nt margin never moves
    region = loris.plain_region(len(seq), 3)
    a, b = loris.anchor_split_span(region.region_start, region.region_end, k, replicate)
    assert (b - a) % k == 0                                     # every moved block is k nt
    assert out[:a] == seq[:a] and out[b:] == seq[b:]            # the leftover stays in place
    # the multiset of k-nt blocks is preserved
    blocks = lambda s: Counter(s[i:i + k] for i in range(a, b, k))  # noqa: E731
    assert blocks(out) == blocks(seq)


def test_shuffle_exon_codes_and_string_agree() -> None:
    seq = _random_exon(99, 3)
    as_str = loris.shuffle_exon(seq, 5, 2, exon_index=4)
    as_codes = loris.shuffle_exon(loris.encode(seq), 5, 2, exon_index=4)
    assert loris.decode(as_codes) == as_str


def test_periodicity_preserving_k_keeps_codon_positions() -> None:
    seq = _random_exon(120, 11)
    region = loris.plain_region(len(seq), 3)
    for k in (3, 6, 9):
        for r in range(10):
            out = loris.shuffle_exon(seq, k, r)
            for frame in range(3):
                pos = range(region.region_start + frame, region.region_end, 3)
                assert Counter(out[i] for i in pos) == Counter(seq[i] for i in pos)


def test_stopfree_shuffle_adds_no_inframe_stop() -> None:
    rng = np.random.default_rng(0)
    # a stop-free coding exon: random codons without TAA / TAG / TGA, grid starts at base 1
    codons = [c for c in map("".join, itertools.product("ACGT", repeat=3))
              if c not in ("TAA", "TAG", "TGA")]
    seq = "G" + "".join(rng.choice(codons, 60)) + "AG"
    codes = loris.encode(seq)
    assert loris.inframe_stops(codes, 1, 0, len(codes)) == 0
    for k in (1, 2, 4, 5, 7, 8):
        for r in range(10):
            out = loris.shuffle_exon(codes, k, r, cds_grid0=1)
            t = out[1:1 + 3 * ((len(out) - 1) // 3)].reshape(-1, 3)
            assert not _IS_STOP[25 * t[:, 0] + 5 * t[:, 1] + t[:, 2]].any()


def test_s3nt_expected_is_the_permutation_mean() -> None:
    seq = "AACGTTGCA"                                    # L = 9: average over all orderings
    perms = set(itertools.permutations(seq))
    mean = np.mean([loris.s3nt_raw("".join(p)) for p in perms])
    assert loris.s3nt_expected(seq) == pytest.approx(mean, rel=1e-12)
    seq = "ACGTTGCAAC"                                   # L = 10: unequal group sizes
    perms = set(itertools.permutations(seq))
    mean = np.mean([loris.s3nt_raw("".join(p)) for p in perms])
    assert loris.s3nt_expected(seq) == pytest.approx(mean, rel=1e-12)


def test_s3nt_corr_values() -> None:
    assert loris.s3nt_corr("ACG" * 20) > 0.5            # perfectly periodic
    assert loris.s3nt_corr("ACGU") == loris.s3nt_corr("ACGT")
    with pytest.raises(ValueError):
        loris.s3nt_corr("ACGNACGT")


def test_rpdpp_synthetic() -> None:
    rows = []
    for e in range(20):
        for site in ("donor", "acceptor"):
            for k in range(1, 10):
                m = 2.0 if k in loris.PD_K else 1.0
                for r in range(10):
                    rows.append((f"e{e}", site, k, r, m * (-1) ** r))
    deltas = pl.DataFrame(rows, schema=["exon_id", "site", "k", "replicate", "delta"],
                          orient="row")
    out = loris.rpdpp(deltas)
    assert out["site"].to_list() == ["both", "donor", "acceptor"]
    assert np.allclose(out["R"].to_numpy(), 2.0) and np.allclose(out["log2R"].to_numpy(), 1.0)
    assert out["n_exon"].to_list() == [20] * 3


def test_shuffle_deltas_from_scorer_rows() -> None:
    scores = pl.DataFrame({
        "exon_id": ["e"] * 3, "mode": ["original", "k3", "k4"], "replicate": [-1, 0, 0],
        "donor_score": [0.9, 0.8, 0.5], "acceptor_score": [0.7, 0.7, 0.6],
        "orig_donor_score": [0.9] * 3, "orig_acceptor_score": [0.7] * 3,
    })
    d = loris.shuffle_deltas(scores).sort("site", "k")
    assert d["k"].to_list() == [3, 4, 3, 4]
    assert np.allclose(d["delta"].to_numpy(), [0.0, -0.1, -0.1, -0.4])
