"""Tiling of long regions and sequences, strand handling, region parsing, writers."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from conftest import CHROM, GENOME, toy_model, toy_value
from loris.genome import Genome, decode
from loris.predict import (parse_region, predict_interval, predict_sequence, region_records,
                           write_predictions)


@pytest.mark.parametrize("arch", ["spliceai", "splicebert"])
@pytest.mark.parametrize("strand", ["+", "-"])
def test_predict_interval_matches_direct(genome: Genome, arch: str, strand: str) -> None:
    model = toy_model(arch)
    n = GENOME.size
    for start, end in [(0, 95), (500, 501), (n - 70, n), (1234, 1234 + 3 * model.window + 5)]:
        got = predict_interval(model, lambda a, b: genome.fetch(CHROM, a, b), start, end, strand)
        want = np.stack([toy_value(GENOME, s, strand, 0.75) for s in range(start, end)])
        assert got.shape == (end - start, 2)
        np.testing.assert_allclose(got, want, atol=1e-6)


def test_predict_sequence_pads_with_n() -> None:
    model = toy_model()
    seq = decode(GENOME[:100])
    want = np.stack([toy_value(GENOME[:100], s, "+", 0.75) for s in range(100)])
    np.testing.assert_allclose(predict_sequence(model, seq), want, atol=1e-6)


def test_parse_region() -> None:
    assert parse_region("chr1:1,001-2,000") == ("chr1", 1000, 2000, "+")
    assert parse_region("chrX:5-5:-") == ("chrX", 4, 5, "-")
    for bad in ("chr1:0-5", "chr1:9-5", "chr1-5", "chr1:1-5:x"):
        with pytest.raises(ValueError):
            parse_region(bad)


def test_write_tsv_and_npz(genome: Genome, tmp_path) -> None:
    model = toy_model()
    recs = region_records([f"{CHROM}:11-20:-", f"{CHROM}:101-103"], genome)
    probs = [predict_interval(model, r.fetch, r.start, r.end, r.strand) for r in recs]
    write_predictions(recs, probs, str(tmp_path / "p.tsv.gz"))
    tab = pl.read_csv(tmp_path / "p.tsv.gz", separator="\t")
    assert tab.columns == ["name", "chrom", "pos", "strand", "donor", "acceptor"]
    assert tab["pos"].to_list() == [*range(11, 21), 101, 102, 103]
    assert tab["strand"].to_list() == ["-"] * 10 + ["+"] * 3
    np.testing.assert_allclose(tab["donor"].to_numpy(), np.concatenate(probs)[:, 0], rtol=1e-6)
    write_predictions(recs, probs, str(tmp_path / "p.npz"))
    z = np.load(tmp_path / "p.npz")
    assert z["name"].tolist() == [r.name for r in recs] and z["start"].tolist() == [10, 100]
    np.testing.assert_array_equal(z["prob_1"], probs[1])


def test_model_needs_members() -> None:
    model = toy_model()
    with pytest.raises(ValueError, match="no members"):
        type(model)(model.spec, [], [])
