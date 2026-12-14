"""Sequence encoding and genome access.

Int codes ``N/A/C/G/T = 0..4`` (any other character, e.g. IUPAC codes, reads as N; ``U`` as
``T``; case-insensitive). One-hot rows are A/C/G/T, and N is an all-zero column.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import os

import numpy as np

_LUT = np.zeros(256, dtype=np.int64)
for _code, _bases in enumerate(("", "Aa", "Cc", "Gg", "TtUu")):
    for _b in _bases:
        _LUT[ord(_b)] = _code
_DECODE = np.array(list("NACGT"))
#: reverse complement on int codes (A<->T, C<->G, N stays N)
RC = np.array([0, 4, 3, 2, 1], dtype=np.int64)
#: int code -> one-hot row (row 0 = N = all zero), columns A/C/G/T
ONEHOT = np.concatenate([np.zeros((1, 4), np.float32), np.eye(4, dtype=np.float32)])


def encode(seq: str) -> np.ndarray:
    """DNA / RNA string -> int64 codes ``N/A/C/G/T = 0..4``."""
    return _LUT[np.frombuffer(seq.encode("ascii"), dtype=np.uint8)]


def decode(codes: np.ndarray) -> str:
    """Int codes -> DNA string."""
    return "".join(_DECODE[np.asarray(codes)])


def revcomp_codes(codes: np.ndarray) -> np.ndarray:
    """Reverse complement of int codes (last axis)."""
    return RC[np.asarray(codes)[..., ::-1]]


def revcomp(seq: str) -> str:
    """Reverse complement of a DNA string (non-ACGT -> N)."""
    return decode(revcomp_codes(encode(seq)))


def one_hot(codes: np.ndarray) -> np.ndarray:
    """Int codes ``(..., L)`` -> float32 one-hot ``(..., 4, L)`` (N = all zero)."""
    return np.ascontiguousarray(np.moveaxis(ONEHOT[np.asarray(codes)], -1, -2))


class Genome:
    """Random access to a FASTA file (pyfaidx) as int codes, N-padded beyond the ends.

    Parameters
    ----------
    fasta : str
        Path to an uncompressed or bgzip-compressed FASTA (a ``.fai`` index is created by
        pyfaidx if missing).
    """

    def __init__(self, fasta: str):
        from pyfaidx import Fasta

        self.path = os.path.expanduser(fasta)
        self.fasta = Fasta(self.path, as_raw=True, sequence_always_upper=True)

    def chrom(self, name: str) -> str:
        """FASTA name of a chromosome, adding or removing a ``chr`` prefix if needed."""
        if name in self.fasta:
            return name
        alt = name[3:] if name.startswith("chr") else f"chr{name}"
        if alt in self.fasta:
            return alt
        raise KeyError(f"chromosome {name!r} not in {self.path}")

    def length(self, chrom: str) -> int:
        """Chromosome length."""
        return len(self.fasta[self.chrom(chrom)])

    def fetch(self, chrom: str, start: int, end: int) -> np.ndarray:
        """Forward-strand int codes of ``[start, end)`` (0-based), N (0) outside the chromosome.

        Parameters
        ----------
        chrom : str
            Chromosome.
        start, end : int
            0-based half-open interval; may extend beyond either chromosome end.

        Returns
        -------
        numpy.ndarray
            ``(end - start,)`` int64 codes.
        """
        name = self.chrom(chrom)
        out = np.zeros(end - start, dtype=np.int64)
        lo, hi = max(start, 0), min(end, len(self.fasta[name]))
        if hi > lo:
            out[lo - start:hi - start] = encode(self.fasta[name][lo:hi])
        return out

    def sequence(self, chrom: str, start: int, end: int) -> str:
        """Forward-strand string of ``[start, end)`` (0-based), N outside the chromosome."""
        return decode(self.fetch(chrom, start, end))
