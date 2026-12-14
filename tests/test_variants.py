"""Variant model, window plans, exon / delta scoring with the toy model, GTF and VCF I/O.

The variant-model cases are those of the manuscript's ``tests/test_score_variants.py`` (the rule
of the scorer that made the manuscript's scores).
"""

from __future__ import annotations

import gzip

import numpy as np
import pytest

from conftest import CHROM, GENOME, toy_model, toy_value
from loris import variants as lv
from loris.genome import Genome, decode, encode

DECODE = np.array(list("NACGT"))


def fetch(a: int, b: int) -> np.ndarray:
    out = np.zeros(b - a, np.int64)
    lo, hi = max(a, 0), min(b, GENOME.size)
    if hi > lo:
        out[lo - a:hi - a] = GENOME[lo:hi]
    return out


def bases(start: int, n: int) -> str:
    return decode(GENOME[start:start + n])


def random_variant(rng: np.random.Generator, kind: str, lo: int = 2000, hi: int = 18000
                   ) -> tuple[int, str, str]:
    """A VCF-style variant (1-based pos, ref, alt) on the test genome."""
    p0 = int(rng.integers(lo, hi))
    if kind == "snv":
        ref = bases(p0, 1)
        return p0 + 1, ref, str(rng.choice([b for b in "ACGT" if b != ref]))
    if kind == "mnv":
        ref = bases(p0, 2)
        alt = "".join(str(rng.choice([b for b in "ACGT" if b != r])) for r in ref)
        return p0 + 1, ref, alt
    if kind == "deletion":
        return p0 + 1, bases(p0, 1 + int(rng.choice([1, 3, 6, 21]))), bases(p0, 1)
    k = int(rng.integers(1, 6))
    return p0 + 1, bases(p0, 1), bases(p0, 1) + "".join(rng.choice(list("ACGT"), k))


def alt_genome(pos: int, ref: str, alt: str) -> np.ndarray:
    return np.concatenate([GENOME[:pos - 1], encode(alt), GENOME[pos - 1 + len(ref):]])


# --------------------------------------------------------------------------- variant model

def test_normalize() -> None:
    assert lv.normalize(101, "C", "G") == lv.Change(100, "C", "G")
    assert lv.normalize(101, "CT", "GT") == lv.Change(100, "C", "G")          # padded MNV
    assert lv.normalize(101, "TC", "TG") == lv.Change(101, "C", "G")
    assert lv.normalize(101, "AXYZ", "A") == lv.Change(101, "XYZ", "")         # anchored deletion
    assert lv.normalize(101, "AAA", "A") == lv.Change(101, "AA", "")           # repeat deletion
    assert lv.normalize(101, "A", "AXY") == lv.Change(101, "", "XY")           # insertion
    assert lv.normalize(101, "ACG", "TT") == lv.Change(100, "ACG", "TT")       # delins
    with pytest.raises(ValueError):
        lv.normalize(101, "A", "A")
    assert [lv.variant_class(lv.normalize(101, r, a)) for r, a in
            [("C", "G"), ("CA", "GT"), ("CA", "C"), ("C", "CA"), ("CAT", "G")]] == \
        ["snv", "mnv", "deletion", "insertion", "delins"]


def test_alt_coord() -> None:
    dele = lv.normalize(101, "AXYZ", "A")             # removes 101..103 (0-based)
    assert [lv.alt_coord(s, dele) for s in (99, 100, 101, 103, 104, 110)] == \
        [99, 100, None, None, 101, 107]
    ins = lv.normalize(101, "A", "AXY")               # 2 bases after 100
    assert [lv.alt_coord(s, ins) for s in (99, 100, 101, 105)] == [99, 100, 103, 107]
    snv = lv.normalize(101, "C", "G")
    assert [lv.alt_coord(s, snv) for s in (99, 100, 101)] == [99, 100, 101]


def test_haplotype_matches_string_edit() -> None:
    rng = np.random.default_rng(1)
    for kind in ("snv", "mnv", "deletion", "insertion"):
        for _ in range(50):
            pos, ref, alt = random_variant(rng, kind)
            hap = alt_genome(pos, ref, alt)
            start = pos - 1 - int(rng.integers(0, 300))
            got = lv.haplotype(fetch, start, 600, lv.normalize(pos, ref, alt))
            assert np.array_equal(got, hap[start:start + 600]), (pos, ref, alt)


# --------------------------------------------------------------------------- window plans

def test_out_of_window_site_is_recentred() -> None:
    model = toy_model("spliceai", input_len=61, flank=15)          # output window 31
    pos = 10_001
    for strand in ("+", "-"):
        far = pos - 1 + 200 if strand == "+" else pos - 1 - 200
        near = pos - 1 - 5 if strand == "+" else pos - 1 + 5
        c = lv.normalize(pos, bases(pos - 1, 1), "A" if bases(pos - 1, 1) != "A" else "C")
        jobs = lv.plan_exon(model, CHROM, pos, strand, {"acceptor": near, "donor": far}, c)
        assert [set(r) for _, r in jobs] == [{"acceptor"}, {"donor"}]
        win, reads = jobs[1]
        assert reads["donor"] == (model.window // 2, model.window // 2)


def test_site_geometry_centres_each_site() -> None:
    model = toy_model("splicebert", input_len=61, flank=15)
    pos = 10_001
    c = lv.normalize(pos, bases(pos - 1, 4), bases(pos - 1, 1))      # deletes pos .. pos + 2
    sites = {"acceptor": pos - 30, "donor": pos + 1}                  # donor deleted
    jobs = lv.plan_exon(model, CHROM, pos, "+", sites, c)
    assert len(jobs) == 2
    (w_acc, r_acc), (w_don, r_don) = jobs
    centre = model.flank + model.window // 2
    assert w_acc.start == sites["acceptor"] - centre and r_acc["acceptor"] == (15, 15)
    assert r_don["donor"] == (15, -1)


# --------------------------------------------------------------------------- scoring

def _random_pairs(rng: np.random.Generator, n: int, span: int) -> list[dict]:
    pairs = []
    for i in range(n):
        pos, ref, alt = random_variant(rng, ["snv", "mnv", "deletion", "insertion"][i % 4])
        strand = str(rng.choice(["+", "-"]))
        a, b = sorted(int(x) for x in rng.integers(pos - 1 - span, pos - 1 + span, 2))
        b += a == b
        if i % 10 == 0:                                   # a site on the first changed base
            a = lv.normalize(pos, ref, alt).p
            b = a + 40
        acc, don = (a, b) if strand == "+" else (b, a)
        pairs.append({"chrom": CHROM, "pos": pos, "ref": ref, "alt": alt, "strand": strand,
                      "acceptor_pos": acc + 1, "donor_pos": don + 1 if i % 7 else None})
    return pairs


@pytest.mark.parametrize("arch", ["spliceai", "splicebert"])
def test_exon_pairs_match_direct(genome: Genome, arch: str) -> None:
    model = toy_model(arch, input_len=61, flank=15)
    pairs = _random_pairs(np.random.default_rng(11), 120, 40)       # some sites out of window
    for q, o in zip(pairs, lv.score_exon_pairs(model, genome, pairs)):
        c = lv.normalize(q["pos"], q["ref"], q["alt"])
        hap = alt_genome(q["pos"], q["ref"], q["alt"])
        total = 0.0
        for k, col in (("donor", 0), ("acceptor", 1)):
            if q[f"{k}_pos"] is None:
                assert np.isnan(o[f"{k}_ref"]) and np.isnan(o[f"delta_{k}"])
                continue
            s = q[f"{k}_pos"] - 1
            sa = lv.alt_coord(s, c)
            ref = toy_value(GENOME, s, q["strand"], 0.75)[col]
            alt = 0.0 if sa is None else toy_value(hap, sa, q["strand"], 0.75)[col]
            assert o[f"{k}_ref"] == pytest.approx(ref, abs=1e-6), (q, k)
            assert o[f"{k}_alt"] == pytest.approx(alt, abs=1e-6), (q, k)
            total += alt - ref
        assert o["delta"] == pytest.approx(total, abs=1e-6)


@pytest.mark.parametrize("arch", ["spliceai", "splicebert"])
def test_delta_matches_direct(genome: Genome, arch: str) -> None:
    model = toy_model(arch, input_len=81, flank=20)                  # output window 41
    d = 8
    rng = np.random.default_rng(5)
    queries = []
    for i in range(80):
        pos, ref, alt = random_variant(rng, ["snv", "mnv", "deletion", "insertion"][i % 4])
        queries.append({"chrom": CHROM, "pos": pos, "ref": ref, "alt": alt,
                        "strand": str(rng.choice(["+", "-"]))})
    res = lv.score_delta(model, genome, queries, distance=d)
    n_scored = 0
    for q, r in zip(queries, res):
        c = lv.normalize(q["pos"], q["ref"], q["alt"])
        assert r is not None
        n_scored += 1
        hap = alt_genome(q["pos"], q["ref"], q["alt"])
        xs = range(q["pos"] - 1 - d, q["pos"] + d)
        ref = np.stack([toy_value(GENOME, x, q["strand"], 0.75) for x in xs])
        alt = []
        for x in xs:
            ac = lv.alt_coord(x, c)
            alt.append(np.zeros(2) if ac is None else toy_value(hap, ac, q["strand"], 0.75))
        alt = np.stack(alt)
        if len(c.alt) > len(c.ref):                                # inserted bases -> max
            qx = c.p + len(c.ref) - 1
            alt[qx - xs[0]] = np.max([toy_value(hap, y, q["strand"], 0.75)
                                      for y in range(qx, c.p + len(c.alt))], axis=0)
        np.testing.assert_allclose(r["ref"], ref, atol=1e-6)
        np.testing.assert_allclose(r["alt"], alt, atol=1e-6)
        diff = alt - ref
        assert r["DS_AG"] == pytest.approx(diff[:, 1].max(), abs=1e-6)
        assert r["DS_DL"] == pytest.approx((-diff[:, 0]).max(), abs=1e-6)
        assert -diff[r["DP_AL"] + d, 1] == pytest.approx(r["DS_AL"], abs=1e-6)
        assert diff[r["DP_DG"] + d, 0] == pytest.approx(r["DS_DG"], abs=1e-6)
    assert n_scored == len(queries)
    long_ins = {"chrom": CHROM, "pos": 9001, "ref": bases(9000, 1), "alt": bases(9000, 1) + "A" * 13}
    assert lv.score_delta(model, genome, [{**long_ins, "strand": "+"}], distance=d) == [None]


def test_deletion_zeroes_deleted_bases(genome: Genome) -> None:
    model = toy_model("spliceai", input_len=81, flank=20)
    pos = 10_001
    (r,) = lv.score_delta(model, genome, [{"chrom": CHROM, "pos": pos, "ref": bases(pos - 1, 4),
                                           "alt": bases(pos - 1, 1), "strand": "+"}], distance=5)
    assert (r["alt"][6:9] == 0).all() and (r["alt"][:6] > 0).all()   # POS +1..+3 deleted


# --------------------------------------------------------------------------- GTF / VCF

GTF = """\
#!comment
chrT\tt\tgene\t1000\t5000\t.\t+\t.\tgene_id "G1"; gene_name "GENE1";
chrT\tt\texon\t1000\t1100\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_name "GENE1";
chrT\tt\texon\t2000\t2100\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_name "GENE1";
chrT\tt\texon\t4900\t5000\t.\t+\t.\tgene_id "G1"; transcript_id "T1"; gene_name "GENE1";
chrT\tt\texon\t1000\t1100\t.\t+\t.\tgene_id "G1"; transcript_id "T2"; gene_name "GENE1";
chrT\tt\texon\t4900\t5000\t.\t+\t.\tgene_id "G1"; transcript_id "T2"; gene_name "GENE1";
chrT\tt\texon\t8000\t8200\t.\t-\t.\tgene_id "G2"; transcript_id "T3";
chrT\tt\texon\t7000\t7100\t.\t-\t.\tgene_id "G2"; transcript_id "T3";
chrT\tt\texon\t12000\t12500\t.\t+\t.\tgene_id "G3"; transcript_id "T4";
"""


@pytest.fixture()
def gtf_path(tmp_path) -> str:
    path = tmp_path / "a.gtf.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(GTF)
    return str(path)


def test_read_gtf(gtf_path: str) -> None:
    ann = lv.read_gtf(gtf_path)
    ex = {(r["start"], r["end"]): (r["acceptor"], r["donor"], r["gene"])
          for r in ann.exons.iter_rows(named=True)}
    assert ex == {(1000, 1100): (False, True, "GENE1"), (2000, 2100): (True, True, "GENE1"),
                  (4900, 5000): (True, False, "GENE1"), (8000, 8200): (False, True, "G2"),
                  (7000, 7100): (True, False, "G2")}            # single-exon G3 dropped
    genes = {r["gene_id"]: (r["start"], r["end"], r["strand"]) for r in ann.genes.iter_rows(named=True)}
    assert genes == {"G1": (1000, 5000, "+"), "G2": (7000, 8200, "-"), "G3": (12000, 12500, "+")}
    assert [g["gene"] for g in ann.genes_at("T", 2050)] == ["GENE1"]      # chr prefix tolerated
    assert [(e["start"], e["end"]) for e in ann.exons_near(CHROM, 2140, 2140, 50)] == [(2000, 2100)]
    assert ann.exons_near(CHROM, 2160, 2160, 50) == []


def _vcf_lines() -> list[str]:
    def rec(pos: int, ref: str, alt: str, info: str = ".") -> str:
        return f"{CHROM}\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t{info}"
    return [
        "##fileformat=VCFv4.2",
        "##INFO=<ID=X,Number=1,Type=String,Description=\"x\">",
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO",
        rec(2050, bases(2049, 1), "A" if bases(2049, 1) != "A" else "C", "X=1"),   # exonic SNV
        rec(2098, bases(2097, 4), bases(2097, 1)),                  # deletes the donor (2100)
        rec(1995, bases(1994, 1), f"{bases(1994, 1)}GG,<DEL>"),     # insertion + symbolic ALT
        rec(7050, "N" if bases(7049, 1) != "N" else "A", "C"),      # REF mismatch
        rec(15000, bases(14999, 1), "T" if bases(14999, 1) != "T" else "G"),   # intergenic
    ]


@pytest.mark.parametrize("mode", ["exon", "delta"])
def test_score_vcf(genome: Genome, gtf_path: str, tmp_path, mode: str) -> None:
    model = toy_model("spliceai", input_len=81, flank=20)
    vin, vout = tmp_path / "in.vcf", tmp_path / "out.vcf.gz"
    vin.write_text("\n".join(_vcf_lines()) + "\n")
    stats = lv.score_vcf(model, genome, lv.read_gtf(gtf_path), str(vin), str(vout), mode=mode,
                         distance=10, chunk_size=2)
    with gzip.open(vout, "rt") as fh:
        lines = fh.read().splitlines()
    header = [x for x in lines if x.startswith("#")]
    recs = [x.split("\t") for x in lines if not x.startswith("#")]
    assert header[-2].startswith("##INFO=<ID=LORIS,") and header[-1].startswith("#CHROM")
    assert len(recs) == 5 and stats["ref_mismatch"] == 1 and stats["alt_not_acgt"] == 1
    assert recs[3][7] == "." and recs[4][7] == "."                 # mismatch, intergenic
    assert recs[0][7].startswith("X=1;LORIS=")
    entries = {}
    for i, r in enumerate(recs[:3]):
        fields = [e.split("|") for e in r[7].split("LORIS=")[1].split(",")]
        entries[i] = {f[0]: f[1:] for f in fields}
    if mode == "exon":
        snv = entries[0][recs[0][4]]
        assert snv[:2] == ["GENE1", "2000-2100"]
        (want,) = lv.score_exon_pairs(model, genome, [{
            "chrom": CHROM, "pos": 2050, "ref": recs[0][3], "alt": recs[0][4], "strand": "+",
            "acceptor_pos": 2000, "donor_pos": 2100}])
        assert float(snv[2]) == pytest.approx(want["delta"], abs=1e-4)
        dele = entries[1][recs[1][4]]
        assert float(dele[4]) == pytest.approx(-float(model.predict(  # donor deleted: -P_ref
            np.stack([genome.fetch(CHROM, 2099 - 40, 2099 + 41)]))[0, 20, 0]), abs=1e-4)
        assert list(entries[2]) == [f"{bases(1994, 1)}GG"]       # exon 2000-2100 within 10 nt
    else:
        snv = entries[0][recs[0][4]]
        (want,) = lv.score_delta(model, genome, [{"chrom": CHROM, "pos": 2050,
                                                  "ref": recs[0][3], "alt": recs[0][4],
                                                  "strand": "+"}], distance=10)
        assert snv[0] == "GENE1"
        assert [float(v) for v in snv[1:5]] == pytest.approx(
            [want[k] for k in ("DS_AG", "DS_AL", "DS_DG", "DS_DL")], abs=1e-4)
        assert [int(v) for v in snv[5:]] == [want[k] for k in ("DP_AG", "DP_AL", "DP_DG", "DP_DL")]
