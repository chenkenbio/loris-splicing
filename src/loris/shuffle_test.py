"""Block-shuffle test of reading-frame bias (manuscript Methods, "Reading frame bias analysis").

For every exon: keep 3 nt at each end, cut the span between them (trimmed to a multiple of 3)
into k-nt blocks (k = 1-9; the ``span mod k`` leftover held in place, at the 3' end for
replicates 0-4 and the 5' end for 5-9), permute the blocks (10 replicates per k) and read the
model's P at the annotated acceptor (first exon base) and donor (last exon base), each from a
window of the model's geometry centred on the site. R_PD/PP (:func:`loris.rpdpp`) summarizes the
loss of P under periodicity-disrupting (k = 4, 5, 7, 8) vs -preserving (k = 3, 6) blocks.

Block orders:

* default: any order, from ``numpy.random.default_rng(derive_seed(seed, exon_index, k, r))``
  (the manuscript's lncRNA cohort);
* ``perms``: replay saved orders (``data/shuffle/perms.tsv.gz`` of the manuscript: the
  stop-free orders of the mRNA cohort);
* ``stop_free``: sample stop-free orders (no new in-frame stop on the exon's CDS grid, BED
  column 7 = ``cds_grid0``), which reproduces ``perms.tsv.gz`` (slow on long exons).

``exon_index`` = the row of the exon in the BED file (0-based), as in the manuscript cohorts.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import gzip
import logging
import time
from collections.abc import Sequence

import numpy as np
import polars as pl

from .bias import rpdpp, shuffle_deltas
from .genome import Genome, revcomp_codes
from .models import LorisModel
from .shuffle import (DEFAULT_MARGIN, N_SHUFFLES, block_shuffle, derive_seed, plain_region,
                      shuffle_exon)

LOGGER = logging.getLogger(__name__)
BLOCK_SIZES: tuple[int, ...] = tuple(range(1, 10))


def read_exon_bed(path: str) -> pl.DataFrame:
    """Exons of a BED file, in file order.

    Columns 1-3 and 6 (strand) are required; ``exon_id`` = column 4 (default
    ``chrom:start-end(strand)``); optional column 7 = ``cds_grid0`` (exon-local CDS codon-start
    residue, for stop-free orders).

    Returns
    -------
    polars.DataFrame
        ``exon_index, exon_id, chrom, start, end, strand, cds_grid0`` (0-based half-open).
    """
    rows = []
    with open(path) as fh:
        for line in fh:
            if not line.strip() or line.startswith(("#", "track", "browser")):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 6 or f[5] not in ("+", "-"):
                raise ValueError(f"{path}: need BED6 with a +/- strand: {line!r}")
            chrom, start, end = f[0], int(f[1]), int(f[2])
            rows.append({"exon_index": len(rows),
                         "exon_id": f[3] if f[3] not in ("", ".") else f"{chrom}:{start}-{end}({f[5]})",
                         "chrom": chrom, "start": start, "end": end, "strand": f[5],
                         "cds_grid0": int(f[6]) if len(f) > 6 else None})
    return pl.DataFrame(rows, schema_overrides={"cds_grid0": pl.Int64})


def load_perm_table(path: str) -> dict[tuple[str, int, int], tuple[int, int, np.ndarray, int]]:
    """Saved block orders: ``{(exon_id, k, replicate): (span_start, span_end, order, seed)}``.

    Reads the columns ``exon_id, k, replicate, seed, span_start, span_end, chunk_order`` (the
    manuscript's ``perms.tsv.gz``; spans exon-local, sense strand).
    """
    src = gzip.open(path).read() if path.endswith(".gz") else path
    tab = pl.read_csv(src, separator="\t", columns=["exon_id", "k", "replicate", "seed",
                                                    "span_start", "span_end", "chunk_order"])
    return {(e, k, r): (a, b, np.array(o.split(","), dtype=np.int64), s)
            for e, k, r, s, a, b, o in tab.iter_rows()}


def shuffled_exons(codes: np.ndarray, exon_index: int, exon_id: str, *,
                   block_sizes: Sequence[int] = BLOCK_SIZES, n_shuffles: int = N_SHUFFLES,
                   seed: int = 0, margin: int = DEFAULT_MARGIN,
                   perms: dict | None = None, cds_grid0: int | None = None
                   ) -> list[tuple[int, int, int, np.ndarray]]:
    """Every block shuffle of one exon.

    Parameters
    ----------
    codes : numpy.ndarray
        Exon int codes, sense strand.
    exon_index : int
        Row of the exon in its cohort (part of the seed).
    exon_id : str
        Key of the exon in ``perms``.
    block_sizes, n_shuffles, seed, margin
        Shuffle grid (default k = 1-9, 10 replicates, seed 0, 3-nt margin).
    perms : dict, optional
        Saved orders (:func:`load_perm_table`).
    cds_grid0 : int, optional
        Sample stop-free orders on this CDS grid (ignored with ``perms``).

    Returns
    -------
    list of tuple
        ``(k, replicate, seed, shuffled codes)``.
    """
    region = plain_region(len(codes), margin)
    if region.status != "kept":
        raise ValueError(f"{exon_id}: {len(codes)} nt is too short for a {margin}-nt margin")
    out = []
    for k in block_sizes:
        for r in range(n_shuffles):
            if perms is not None:
                key = (exon_id, k, r)
                if key not in perms:
                    raise KeyError(f"perm table lacks (exon_id, k, replicate) = {key}")
                a, b, order, s = perms[key]
                if not (region.region_start <= a < b <= region.region_end and (b - a) % k == 0):
                    raise ValueError(f"{key}: span [{a}, {b}) outside the {margin}-nt plain span")
                out.append((k, r, s, block_shuffle(codes, a, b, k, None, perm=order)))
            else:
                out.append((k, r, derive_seed(seed, exon_index, k, r),
                            shuffle_exon(codes, k, r, exon_index=exon_index, seed=seed,
                                         n_shuffles=n_shuffles, margin=margin,
                                         cds_grid0=cds_grid0)))
    return out


def score_exon(model: LorisModel, genome: Genome, exon: dict, variants: list[np.ndarray]
               ) -> tuple[np.ndarray, np.ndarray]:
    """P(donor) at the last and P(acceptor) at the first exon base of each exon variant.

    Parameters
    ----------
    model : LorisModel
        Loaded model.
    genome : Genome
        Genome of the exon coordinates.
    exon : dict
        ``chrom, start, end, strand`` (0-based half-open).
    variants : list of numpy.ndarray
        Exon sequences (sense int codes, the exon's length).

    Returns
    -------
    tuple of numpy.ndarray
        ``(donor, acceptor)``, one value per variant.
    """
    ctx, n = model.input_len, exon["end"] - exon["start"]
    sense = genome.fetch(exon["chrom"], exon["start"] - ctx, exon["end"] + ctx)
    if exon["strand"] == "-":
        sense = revcomp_codes(sense)
    centre = model.flank + model.window // 2
    seqs = np.repeat(sense[None], len(variants), axis=0)
    seqs[:, ctx:ctx + n] = np.stack(variants)
    acc0, don0 = ctx - centre, ctx + n - 1 - centre
    windows = np.concatenate([seqs[:, acc0:acc0 + model.input_len],
                              seqs[:, don0:don0 + model.input_len]])
    p = model.predict(windows)[:, model.window // 2]
    return p[len(variants):, 0], p[:len(variants), 1]


def run_shuffle_test(model: LorisModel, genome: Genome, exons: pl.DataFrame, *,
                     block_sizes: Sequence[int] = BLOCK_SIZES, n_shuffles: int = N_SHUFFLES,
                     seed: int = 0, margin: int = DEFAULT_MARGIN, perms: dict | None = None,
                     stop_free: bool = False) -> pl.DataFrame:
    """Shuffle-test scores of every exon (one row per exon x k x replicate).

    Parameters
    ----------
    model : LorisModel
        Loaded model (all members are averaged; load one member for a single-weight run).
    genome : Genome
        Genome of the exon coordinates.
    exons : polars.DataFrame
        :func:`read_exon_bed` output.
    block_sizes, n_shuffles, seed, margin
        Shuffle grid.
    perms : dict, optional
        Saved block orders (:func:`load_perm_table`).
    stop_free : bool, default False
        Sample stop-free orders (needs ``cds_grid0``).

    Returns
    -------
    polars.DataFrame
        ``exon_id, exon_index, model, member, k, replicate, seed, orig_donor_score,
        orig_acceptor_score, donor_score, acceptor_score``.
    """
    if stop_free and perms is None and exons["cds_grid0"].null_count():
        raise ValueError("stop-free orders need BED column 7 (cds_grid0) on every exon")
    member = model.member_names[0] if len(model.member_names) == 1 else "ensemble"
    rows, t0 = [], time.time()
    for i, ex in enumerate(exons.iter_rows(named=True)):
        codes = genome.fetch(ex["chrom"], ex["start"], ex["end"])
        if ex["strand"] == "-":
            codes = revcomp_codes(codes)
        shuf = shuffled_exons(codes, ex["exon_index"], ex["exon_id"], block_sizes=block_sizes,
                              n_shuffles=n_shuffles, seed=seed, margin=margin, perms=perms,
                              cds_grid0=ex["cds_grid0"] if stop_free else None)
        donor, acceptor = score_exon(model, genome, ex, [codes] + [s[3] for s in shuf])
        for j, (k, r, s, _) in enumerate(shuf, start=1):
            rows.append((ex["exon_id"], ex["exon_index"], k, r, s, float(donor[0]),
                         float(acceptor[0]), float(donor[j]), float(acceptor[j])))
        if (i + 1) % 50 == 0 or i + 1 == exons.height:
            LOGGER.info("%d / %d exons (%.1f exons/s)", i + 1, exons.height,
                        (i + 1) / (time.time() - t0))
    cols = ["exon_id", "exon_index", "k", "replicate", "seed", "orig_donor_score",
            "orig_acceptor_score", "donor_score", "acceptor_score"]
    return (pl.DataFrame(rows, schema=cols, orient="row")
            .with_columns(pl.lit(model.name).alias("model"), pl.lit(member).alias("member"))
            .select(*cols[:2], "model", "member", *cols[2:]))


def rpdpp_table(scores: pl.DataFrame) -> pl.DataFrame:
    """R_PD/PP (both sites, donor, acceptor) of one model's shuffle-test scores."""
    model = scores["model"][0] if "model" in scores.columns else ""
    return rpdpp(shuffle_deltas(scores)).select(pl.lit(model).alias("model"), pl.all())
