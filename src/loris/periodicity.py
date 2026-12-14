"""Normalized 3-nt periodicity score S_3nt^corr (manuscript Methods, "Nucleotide composition and
3-nt periodicity").

The positions of a sequence (transcript sense, length L) fall into three groups r = i mod 3,
counted from the 5' end, of sizes m_r (differing by at most one). With p_{b,r} the frequency of
base b in group r and pi_b its frequency over the whole sequence:

    raw      = sum_b sum_r (p_{b,r} - pi_b)^2
    expected = (L sum_r 1/m_r - 3) / (L - 1) * sum_b pi_b (1 - pi_b)
    S_3nt^corr = raw - expected

``expected`` is the exact mean of ``raw`` over all permutations of the sequence (same length and
composition), so S_3nt^corr is 0 on average for a shuffled sequence at any length; larger values
mean stronger 3-nt periodicity. No reading frame annotation is needed. For Fig. 2g the score of
the ALT exon (with the deletion) minus that of the REF exon gives the deletion's ΔS_3nt^corr.

Same numbers as the figure code: ``fig1_pwm/compute_periodicity_exon.py --whole``
(``s3nt_whole`` / ``shuffle_expectation_whole``, columns ``score`` / ``expected`` /
``excess``).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import numpy as np

_LUT = np.full(256, -1, dtype=np.int8)
for _i, _b in enumerate("ACGT"):
    _LUT[ord(_b)] = _LUT[ord(_b.lower())] = _i
_LUT[ord("U")] = _LUT[ord("u")] = 3


def _codes(seq: str | np.ndarray) -> np.ndarray:
    """A/C/G/T(U) string, or int codes 0..3, -> int codes 0..3; raises on any other base."""
    if isinstance(seq, str):
        codes = _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]
    else:
        codes = np.asarray(seq, dtype=np.int8)
    if codes.ndim != 1 or len(codes) < 3:
        raise ValueError("need a 1-D sequence of at least 3 nt")
    if ((codes < 0) | (codes > 3)).any():
        raise ValueError("sequence holds a base other than A/C/G/T(U); the score excludes them")
    return codes


def s3nt_raw(seq: str | np.ndarray) -> float:
    """Raw 3-nt periodicity score ``sum_b sum_r (p_{b,r} - pi_b)^2``.

    Parameters
    ----------
    seq : str or numpy.ndarray
        Sequence in transcript sense (A/C/G/T or U), or int codes A/C/G/T = 0..3.

    Returns
    -------
    float
        The raw score (decreases with length for random sequence).
    """
    onehot = _codes(seq)[:, None] == np.arange(4)
    pi = onehot.mean(0)
    return float(sum(((onehot[r::3].mean(0) - pi) ** 2).sum() for r in range(3)))


def s3nt_expected(seq: str | np.ndarray) -> float:
    """Exact mean of :func:`s3nt_raw` over permutations of ``seq`` (same length + composition).

    Parameters
    ----------
    seq : str or numpy.ndarray
        As :func:`s3nt_raw`.

    Returns
    -------
    float
        ``(L sum_r 1/m_r - 3) / (L - 1) * sum_b pi_b (1 - pi_b)``.
    """
    codes = _codes(seq)
    n = len(codes)
    m = np.array([len(range(r, n, 3)) for r in range(3)])
    pi = np.bincount(codes, minlength=4) / n
    return float((n * (1 / m).sum() - 3) / (n - 1) * (pi * (1 - pi)).sum())


def s3nt_corr(seq: str | np.ndarray) -> float:
    """Normalized 3-nt periodicity score ``S_3nt^corr = raw - expected``.

    Parameters
    ----------
    seq : str or numpy.ndarray
        Complete exon (or any) sequence in transcript sense, A/C/G/T(U) only, length >= 3.

    Returns
    -------
    float
        ``s3nt_raw(seq) - s3nt_expected(seq)``.
    """
    return s3nt_raw(seq) - s3nt_expected(seq)
