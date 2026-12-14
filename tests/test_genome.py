"""Encoding, reverse complement, one-hot and N-padded genome access."""

from __future__ import annotations

import numpy as np

from conftest import CHROM, GENOME
from loris.genome import Genome, decode, encode, one_hot, revcomp, revcomp_codes


def test_encode_decode() -> None:
    assert encode("ACGTNacgtnURYU").tolist() == [1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 4, 0, 0, 4]
    assert decode(encode("ACGTN")) == "ACGTN"


def test_revcomp() -> None:
    assert revcomp("AACGTN") == "NACGTT"
    codes = np.array([[1, 2, 3], [4, 0, 1]])
    assert revcomp_codes(codes).tolist() == [[2, 3, 4], [4, 0, 1]]


def test_one_hot_n_is_zero() -> None:
    oh = one_hot(encode("ACGTN"))
    assert oh.shape == (4, 5) and oh.dtype == np.float32
    assert np.array_equal(oh[:, :4], np.eye(4)) and not oh[:, 4].any()
    assert one_hot(np.zeros((2, 7), dtype=np.int64)).shape == (2, 4, 7)


def test_genome_fetch_pads_with_n(genome: Genome) -> None:
    n = GENOME.size
    assert np.array_equal(genome.fetch(CHROM, 100, 160), GENOME[100:160])
    left = genome.fetch(CHROM, -5, 5)
    assert left[:5].tolist() == [0] * 5 and np.array_equal(left[5:], GENOME[:5])
    right = genome.fetch(CHROM, n - 3, n + 4)
    assert np.array_equal(right[:3], GENOME[-3:]) and right[3:].tolist() == [0] * 4
    assert genome.fetch(CHROM, n + 10, n + 12).tolist() == [0, 0]
    assert genome.sequence("T", 0, 4) == decode(GENOME[:4])       # 'chr' prefix added
    assert genome.length(CHROM) == n
