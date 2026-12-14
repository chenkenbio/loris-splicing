"""Per-base splice-site probabilities over a sequence or a genomic region.

A region (or sequence) is tiled into consecutive output windows of the model (5,000 nt for
SpliceAI- / Pangolin-LORIS, 300 nt for SpliceBERT-LORIS); each tile is predicted from its own
input window (tile + ``flank`` nt of context per side, read from the genome, N beyond the
chromosome or sequence ends). On the ``-`` strand every input window is reverse-complemented and
the predictions mapped back, so the output is always in forward coordinate order.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import polars as pl

from .genome import Genome, encode, revcomp_codes
from .models import LorisModel

LOGGER = logging.getLogger(__name__)
#: tiles predicted per call of :meth:`LorisModel.predict` (bounds memory on long regions)
TILES_PER_CHUNK = 256


@dataclass
class Record:
    """One sequence or region to predict.

    Attributes
    ----------
    name : str
        Output name.
    chrom : str
        Chromosome (the record name for a plain sequence).
    start, end : int
        0-based half-open interval (``0, len(seq)`` for a plain sequence).
    strand : str
        ``+`` or ``-``.
    fetch : callable
        ``fetch(start, end)`` -> forward int codes, N-padded off the ends.
    """

    name: str
    chrom: str
    start: int
    end: int
    strand: str
    fetch: Callable[[int, int], np.ndarray]


def predict_interval(model: LorisModel, fetch: Callable[[int, int], np.ndarray], start: int,
                     end: int, strand: str = "+") -> np.ndarray:
    """P(donor), P(acceptor) at every position of ``[start, end)``.

    Parameters
    ----------
    model : LorisModel
        Loaded model.
    fetch : callable
        ``fetch(a, b)`` -> forward-strand int codes of ``[a, b)``, N-padded off the ends.
    start, end : int
        0-based half-open interval.
    strand : str, default "+"
        Transcript strand to predict for.

    Returns
    -------
    numpy.ndarray
        ``(end - start, 2)`` float32 (donor, acceptor), forward coordinate order.
    """
    if strand not in ("+", "-"):
        raise ValueError(f"strand must be + or -, got {strand!r}")
    w, f = model.window, model.flank
    tiles = list(range(start, end, w))
    out = []
    for i in range(0, len(tiles), TILES_PER_CHUNK):
        chunk = tiles[i:i + TILES_PER_CHUNK]
        codes = np.stack([fetch(t - f, t + w + f) for t in chunk])
        if strand == "-":
            codes = revcomp_codes(codes)
        probs = model.predict(codes)
        out.append(probs[:, ::-1] if strand == "-" else probs)
    return np.concatenate(out).reshape(-1, 2)[:end - start]


def predict_sequence(model: LorisModel, seq: str) -> np.ndarray:
    """P(donor), P(acceptor) at every base of a sequence (sense orientation, N-padded ends).

    Returns
    -------
    numpy.ndarray
        ``(len(seq), 2)`` float32 (donor, acceptor).
    """
    return predict_interval(model, _sequence_fetch(encode(seq)), 0, len(seq), "+")


def _sequence_fetch(codes: np.ndarray) -> Callable[[int, int], np.ndarray]:
    """``fetch(a, b)`` over an in-memory sequence, N outside it."""
    def fetch(a: int, b: int) -> np.ndarray:
        out = np.zeros(b - a, dtype=np.int64)
        lo, hi = max(a, 0), min(b, codes.shape[0])
        if hi > lo:
            out[lo - a:hi - a] = codes[lo:hi]
        return out
    return fetch


def parse_region(text: str) -> tuple[str, int, int, str]:
    """``chrom:start-end[:strand]`` (1-based inclusive, commas allowed) -> 0-based half-open.

    Returns
    -------
    tuple
        ``(chrom, start0, end, strand)``.
    """
    m = re.fullmatch(r"(.+):([\d,]+)-([\d,]+)(?::([+-]))?", text.strip())
    if not m:
        raise ValueError(f"bad region {text!r} (want chrom:start-end[:strand])")
    start, end = int(m.group(2).replace(",", "")), int(m.group(3).replace(",", ""))
    if not 1 <= start <= end:
        raise ValueError(f"bad region {text!r}: need 1 <= start <= end")
    return m.group(1), start - 1, end, m.group(4) or "+"


def read_fasta(path: str) -> Iterator[tuple[str, str]]:
    """``(name, sequence)`` of every record of a (optionally gzipped) FASTA file."""
    import gzip

    opener = gzip.open if path.endswith(".gz") else open
    name, parts = None, []
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(parts)
                name, parts = line[1:].split()[0], []
            elif line:
                parts.append(line)
    if name is not None:
        yield name, "".join(parts)


def sequence_records(items: list[tuple[str, str]]) -> list[Record]:
    """Records of plain sequences (``(name, seq)``)."""
    return [Record(n, n, 0, len(s), "+", _sequence_fetch(encode(s))) for n, s in items]


def region_records(regions: list[str], genome: Genome) -> list[Record]:
    """Records of ``chrom:start-end[:strand]`` regions."""
    out = []
    for text in regions:
        chrom, start, end, strand = parse_region(text)
        out.append(Record(f"{chrom}:{start + 1}-{end}:{strand}", chrom, start, end, strand,
                          lambda a, b, c=chrom: genome.fetch(c, a, b)))
    return out


def bed_records(path: str, genome: Genome) -> list[Record]:
    """Records of a BED file (columns 1-3 required; name = column 4, strand = column 6)."""
    out = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.rstrip("\n").split("\t")
            chrom, start, end = f[0], int(f[1]), int(f[2])
            strand = f[5] if len(f) > 5 and f[5] in ("+", "-") else "+"
            name = f[3] if len(f) > 3 else f"{chrom}:{start + 1}-{end}:{strand}"
            out.append(Record(name, chrom, start, end, strand,
                              lambda a, b, c=chrom: genome.fetch(c, a, b)))
    return out


def predict_records(model: LorisModel, records: list[Record]) -> list[np.ndarray]:
    """Predict every record; returns one ``(end - start, 2)`` array per record."""
    out = []
    for r in records:
        out.append(predict_interval(model, r.fetch, r.start, r.end, r.strand))
        LOGGER.info("%s: %d positions", r.name, r.end - r.start)
    return out


def write_predictions(records: list[Record], probs: list[np.ndarray], path: str) -> None:
    """Write predictions as TSV (``.tsv`` / ``.tsv.gz``) or NumPy ``.npz``.

    TSV columns: ``name, chrom, pos`` (1-based; sequence-local for plain sequences),
    ``strand, donor, acceptor``. NPZ: ``name, chrom, start`` (0-based), ``strand`` arrays and
    ``prob_<i>`` = ``(length, 2)`` float32 (donor, acceptor) of record ``i``, forward order.
    """
    if path.endswith(".npz"):
        arrays = {f"prob_{i}": p for i, p in enumerate(probs)}
        np.savez_compressed(path, name=np.array([r.name for r in records]),
                            chrom=np.array([r.chrom for r in records]),
                            start=np.array([r.start for r in records]),
                            strand=np.array([r.strand for r in records]), **arrays)
        return
    frames = [pl.DataFrame({"name": r.name, "chrom": r.chrom,
                            "pos": np.arange(r.start + 1, r.end + 1),
                            "strand": r.strand, "donor": p[:, 0], "acceptor": p[:, 1]})
              for r, p in zip(records, probs)]
    table = pl.concat(frames)
    if path.endswith(".gz"):
        import gzip
        with gzip.open(path, "wb") as fh:
            table.write_csv(fh, separator="\t")
    else:
        table.write_csv(path, separator="\t")
