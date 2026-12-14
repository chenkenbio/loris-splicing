"""Shuffle test with the toy model: site reads, seeds, perm-table replay, R table, paired R."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

import loris
from conftest import CHROM, GENOME, toy_model, toy_value
from loris.genome import Genome, revcomp_codes
from loris.shuffle_test import (load_perm_table, read_exon_bed, rpdpp_table, run_shuffle_test,
                                shuffled_exons)

EXONS = [(3000, 3120, "+"), (5000, 5077, "-"), (9000, 9200, "+")]


@pytest.fixture()
def bed(tmp_path) -> str:
    path = tmp_path / "exons.bed"
    path.write_text("".join(f"{CHROM}\t{s}\t{e}\t{CHROM}:{s}-{e}({st})\t0\t{st}\n"
                            for s, e, st in EXONS))
    return str(path)


def sense(start: int, end: int, strand: str) -> np.ndarray:
    codes = GENOME[start:end]
    return revcomp_codes(codes) if strand == "-" else codes


@pytest.mark.parametrize("arch", ["spliceai", "splicebert"])
def test_scores_are_site_reads_of_the_shuffled_exon(genome: Genome, bed: str, arch: str) -> None:
    model = toy_model(arch, input_len=61, flank=15)
    exons = read_exon_bed(bed)
    out = run_shuffle_test(model, genome, exons, block_sizes=(2, 3, 4), n_shuffles=4)
    assert out.height == len(EXONS) * 3 * 4 and set(out["member"]) == {"ensemble"}
    for ex in exons.iter_rows(named=True):
        rows = out.filter(pl.col("exon_id") == ex["exon_id"])
        orig = sense(ex["start"], ex["end"], ex["strand"])
        shuf = shuffled_exons(orig, ex["exon_index"], ex["exon_id"], block_sizes=(2, 3, 4),
                              n_shuffles=4)
        for (k, r, seed, codes), row in zip(shuf, rows.iter_rows(named=True)):
            assert (row["k"], row["replicate"], row["seed"]) == (k, r, loris.derive_seed(
                0, ex["exon_index"], k, r))
            # rebuild the forward genome with the shuffled exon and read both sites directly
            g = GENOME.copy()
            g[ex["start"]:ex["end"]] = revcomp_codes(codes) if ex["strand"] == "-" else codes
            acc, don = ((ex["start"], ex["end"] - 1) if ex["strand"] == "+"
                        else (ex["end"] - 1, ex["start"]))
            assert row["acceptor_score"] == pytest.approx(
                toy_value(g, acc, ex["strand"], 0.75)[1], abs=1e-6)
            assert row["donor_score"] == pytest.approx(
                toy_value(g, don, ex["strand"], 0.75)[0], abs=1e-6)
            assert row["orig_donor_score"] == pytest.approx(
                toy_value(GENOME, don, ex["strand"], 0.75)[0], abs=1e-6)


def test_perm_table_replay(genome: Genome, bed: str, tmp_path) -> None:
    exons = read_exon_bed(bed)
    rows = []
    for ex in exons.iter_rows(named=True):
        orig = sense(ex["start"], ex["end"], ex["strand"])
        region = loris.plain_region(len(orig), 3)
        for k in (3, 4):
            for r in range(2):
                a, b = loris.anchor_split_span(region.region_start, region.region_end, k, r, 2)
                n = (b - a) // k
                order = np.arange(n)[::-1] if r else np.arange(n)            # reversed / identity
                rows.append({"exon_id": ex["exon_id"], "k": k, "replicate": r, "seed": 7,
                             "span_start": a, "span_end": b,
                             "chunk_order": ",".join(map(str, order))})
    pl.DataFrame(rows).write_csv(tmp_path / "perms.tsv", separator="\t")
    perms = load_perm_table(str(tmp_path / "perms.tsv"))
    out = run_shuffle_test(toy_model(), genome, exons, block_sizes=(3, 4), n_shuffles=2,
                           perms=perms)
    ident = out.filter(pl.col("replicate") == 0)
    assert (ident["donor_score"] - ident["orig_donor_score"]).abs().max() < 1e-7
    assert set(out["seed"]) == {7}
    orig = sense(*EXONS[0])
    (k, r, _, codes), = [s for s in shuffled_exons(orig, 0, exons["exon_id"][0], block_sizes=(4,),
                                                   n_shuffles=2, perms=perms) if s[1] == 1]
    region = loris.plain_region(len(orig), 3)
    a, b = loris.anchor_split_span(region.region_start, region.region_end, 4, 1, 2)
    blocks = [orig[i:i + 4] for i in range(a, b, 4)][::-1]
    assert np.array_equal(codes[a:b], np.concatenate(blocks))


def test_stop_free_needs_cds_grid(genome: Genome, bed: str) -> None:
    with pytest.raises(ValueError, match="cds_grid0"):
        run_shuffle_test(toy_model(), genome, read_exon_bed(bed), stop_free=True)


def test_rpdpp_table_and_paired() -> None:
    rows = []
    for e in range(30):
        for k in range(1, 10):
            for r in range(10):
                m = 2.0 if k in loris.PD_K else 1.0
                rows.append((f"e{e}", e, k, r, 0, 1.0, 1.0, 1.0 - 0.1 * m, 1.0 - 0.05 * m))
    cols = ["exon_id", "exon_index", "k", "replicate", "seed", "orig_donor_score",
            "orig_acceptor_score", "donor_score", "acceptor_score"]
    base = pl.DataFrame(rows, schema=cols, orient="row").with_columns(pl.lit("toy").alias("model"))
    tab = rpdpp_table(base)
    assert tab["model"].to_list() == ["toy"] * 3 and np.allclose(tab["R"].to_numpy(), 2.0)
    # a fine-tune that removes the PD excess: R 2 -> 1, every draw lower
    ft = base.with_columns(pl.when(pl.col("k").is_in(loris.PD_K)).then(1.0 - 0.1)
                           .otherwise(pl.col("donor_score")).alias("donor_score"),
                           pl.when(pl.col("k").is_in(loris.PD_K)).then(1.0 - 0.05)
                           .otherwise(pl.col("acceptor_score")).alias("acceptor_score"))
    paired = loris.rpdpp_paired(loris.shuffle_deltas(base), loris.shuffle_deltas(ft))
    both = paired.row(0, named=True)
    assert both["R_base"] == pytest.approx(2.0) and both["R_ft"] == pytest.approx(1.0)
    assert both["dR"] == pytest.approx(-1.0) and both["p_boot"] == pytest.approx(1 / 2000)
    same = loris.rpdpp_paired(loris.shuffle_deltas(base), loris.shuffle_deltas(base))
    assert same["dR"].to_list() == [0.0] * 3 and same["p_boot"].to_list() == [1.0] * 3
    with pytest.raises(ValueError, match="different exons"):
        loris.rpdpp_paired(loris.shuffle_deltas(base),
                           loris.shuffle_deltas(base.filter(pl.col("exon_id") != "e0")))
