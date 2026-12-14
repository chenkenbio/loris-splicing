r"""Variant scoring: VCF in, VCF out (exact-site exon mode or SpliceAI-style delta mode).

Variant model (every class: SNV, MNV, deletion, insertion, delins; one ALT at a time). The
alleles are trimmed of their shared prefix, then their shared suffix, leaving the change
``ref' -> alt'`` at ``p'`` (0-based). ALT haplotype = genome[:p'] + alt' + genome[p' + len(ref'):].
A reference coordinate keeps its value before the change and on a substituted base, is deleted
inside the removed part of ``ref'``, and shifts by ``len(alt') - len(ref')`` past the change.
(The rule of the manuscript scorer ``variant_effect/score_variants.py``.)

Modes
-----
``exon``: for every annotated exon whose span +/- ``distance`` nt overlaps the variant, the
exact-site score of the manuscript (Methods, "Variant-impact prediction")::

    DELTA = (P_don^ALT - P_don^REF) + (P_acc^ALT - P_acc^REF)

with each P read at the exon's annotated site base (acceptor = first exon base, donor = last
exon base, transcript sense) on the REF and on the ALT haplotype (the site at its ALT
coordinate; a deleted site has P^ALT = 0). An exon end that is a transcript start / end in
every transcript of the GTF is not a splice site and is not scored. Windows are each model's own
geometry, as the manuscript's scores were made: SpliceAI / Pangolin read both sites from one
15,000-nt window centred on the variant (a site outside its 5,000-nt output window gets a window
centred on the site); SpliceBERT reads each site from a 900-nt window centred on that site.

``delta`` (default): SpliceAI-style scores per overlapping gene. For every reference position
``x`` within +/- ``distance`` of the variant (VCF POS), REF P(x) is compared with ALT P at the
ALT coordinate of ``x`` (0 for a deleted base; the inserted bases are collapsed by maximum into
the last reference base before them, as SpliceAI does). DS_AG / DS_DG = max(ALT - REF) of the
acceptor / donor channel, DS_AL / DS_DL = max(REF - ALT); DP_* = the position of that maximum
relative to POS (forward strand). One window per variant, centred on POS, transcript-oriented
by the gene strand.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import gzip
import logging
import re
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from .genome import RC, Genome, encode
from .models import LorisModel

LOGGER = logging.getLogger(__name__)

SITES = ("donor", "acceptor")
COL = {"donor": 0, "acceptor": 1}               # columns of LorisModel.predict
DEFAULT_DISTANCE = 50
_ACGT = re.compile(r"^[ACGTacgt]+$")
DELTA_FIELDS = "ALT|GENE|DS_AG|DS_AL|DS_DG|DS_DL|DP_AG|DP_AL|DP_DG|DP_DL"
EXON_FIELDS = "ALT|GENE|EXON|DELTA|DELTA_ACCEPTOR|DELTA_DONOR"


# --------------------------------------------------------------------------- variant model

@dataclass(frozen=True)
class Change:
    """A variant reduced to its changed bases.

    Attributes
    ----------
    p : int
        0-based forward coordinate of the first changed base (insertion: the base after the
        insertion point).
    ref, alt : str
        Changed bases (either may be empty, not both).
    """

    p: int
    ref: str
    alt: str


def normalize(pos: int, ref: str, alt: str) -> Change:
    """Trim the shared prefix, then the shared suffix, of a VCF-style variant (1-based ``pos``)."""
    ref, alt = ref.upper(), alt.upper()
    k = 0
    while k < min(len(ref), len(alt)) and ref[k] == alt[k]:
        k += 1
    r, a = ref[k:], alt[k:]
    while r and a and r[-1] == a[-1]:
        r, a = r[:-1], a[:-1]
    if not r and not a:
        raise ValueError(f"no change: {pos} {ref}>{alt}")
    return Change(pos - 1 + k, r, a)


def variant_class(c: Change) -> str:
    """``snv`` / ``mnv`` / ``deletion`` / ``insertion`` / ``delins`` of a trimmed change."""
    lr, la = len(c.ref), len(c.alt)
    if lr == la:
        return "snv" if lr == 1 else "mnv"
    if la == 0:
        return "deletion"
    return "insertion" if lr == 0 else "delins"


def alt_coord(site: int, c: Change) -> int | None:
    """ALT-haplotype coordinate of a 0-based reference coordinate (``None`` = deleted)."""
    lr, la = len(c.ref), len(c.alt)
    if site < c.p + min(lr, la):
        return site
    if site < c.p + lr:
        return None
    return site + la - lr


def haplotype(fetch: Callable[[int, int], np.ndarray], start: int, length: int,
              c: Change) -> np.ndarray:
    """Forward int codes of the ALT haplotype at ALT coordinates ``[start, start + length)``.

    Parameters
    ----------
    fetch : callable
        ``fetch(a, b)`` -> forward reference codes of ``[a, b)`` (N-padded off the ends).
    start, length : int
        Window in ALT coordinates.
    c : Change
        The trimmed variant.
    """
    la, lr = len(c.alt), len(c.ref)
    xs = np.arange(start, start + length)
    src = np.where(xs < c.p + la, xs, xs - la + lr)          # reference coordinate of each base
    lo = int(src.min())
    out = fetch(lo, int(src.max()) + 1)[src - lo].copy()
    in_alt = (xs >= c.p) & (xs < c.p + la)
    if in_alt.any():
        out[in_alt] = encode(c.alt)[xs[in_alt] - c.p]
    return out


# --------------------------------------------------------------------------- windows

@dataclass(frozen=True)
class Window:
    """A REF / ALT input-window pair (forward starts; transcript orientation = ``strand``)."""

    chrom: str
    strand: str
    start: int
    start_alt: int
    change: Change


def out_index(model: LorisModel, start: int, coord: np.ndarray | int, strand: str):
    """Output-window index of forward coordinate(s) ``coord`` in a window starting at ``start``."""
    plus = np.asarray(coord) - start
    oriented = plus if strand == "+" else model.input_len - 1 - plus
    return oriented - model.flank


@dataclass
class _Reads:
    """Output indices to read on the REF and ALT predictions of one window (ALT -1 = 0)."""

    window: Window
    ref_idx: np.ndarray
    alt_idx: np.ndarray


def _predict_reads(model: LorisModel, genome: Genome, reads: list[_Reads],
                   chunk: int = 256) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict every distinct window once and gather the requested positions.

    Returns
    -------
    list of tuple
        Per read request ``(ref, alt)`` arrays of shape ``(n, 2)`` (donor, acceptor).
    """
    keys = list(dict.fromkeys(r.window for r in reads))
    slot = {w: i for i, w in enumerate(keys)}
    probs: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(keys)
    for lo in range(0, len(keys), chunk):
        part = keys[lo:lo + chunk]
        ref = np.stack([genome.fetch(w.chrom, w.start, w.start + model.input_len) for w in part])
        alt = np.stack([haplotype(lambda a, b, c=w.chrom: genome.fetch(c, a, b), w.start_alt,
                                  model.input_len, w.change) for w in part])
        minus = np.array([w.strand == "-" for w in part])
        ref[minus], alt[minus] = RC[ref[minus, ::-1]], RC[alt[minus, ::-1]]
        p = model.predict(np.concatenate([ref, alt]))
        for i in range(len(part)):
            probs[lo + i] = (p[i], p[len(part) + i])
    out = []
    for r in reads:
        p_ref, p_alt = probs[slot[r.window]]
        alt = p_alt[np.clip(r.alt_idx, 0, None)]
        alt[r.alt_idx < 0] = 0.0
        out.append((p_ref[r.ref_idx], alt))
    return out


# --------------------------------------------------------------------------- exon mode

def plan_exon(model: LorisModel, chrom: str, pos: int, strand: str, sites: dict[str, int],
              c: Change) -> list[tuple[Window, dict[str, tuple[int, int]]]]:
    """Windows and read indices of one (variant, exon) pair.

    Parameters
    ----------
    model : LorisModel
        Gives the geometry (SpliceBERT: site-centred windows; SpliceAI / Pangolin: one
        variant-centred window, site-centred fall-back for a site outside its output window).
    chrom : str
        Chromosome.
    pos : int
        1-based VCF position (the variant window is centred on it).
    strand : str
        Exon strand.
    sites : dict
        site name -> 0-based forward coordinate (only the splice-site ends).
    c : Change
        The trimmed variant.

    Returns
    -------
    list of tuple
        ``(window, {site: (REF index, ALT index or -1 when deleted)})`` in output frames.
    """
    length, w = model.input_len, model.window
    centre = model.flank + w // 2
    alt_sites = {k: alt_coord(s, c) for k, s in sites.items()}

    def window_reads(start: int, start_alt: int, k: str) -> tuple[int, int] | None:
        ref_i = int(out_index(model, start, sites[k], strand))
        sa = alt_sites[k]
        alt_i = -1 if sa is None else int(out_index(model, start_alt, sa, strand))
        inside = 0 <= ref_i < w and (alt_i == -1 or 0 <= alt_i < w)
        return (ref_i, alt_i) if inside else None

    jobs: list[tuple[Window, dict[str, tuple[int, int]]]] = []
    left = centre if strand == "+" else length - 1 - centre
    if model.spec.arch == "splicebert":
        for k, s in sites.items():
            sa = alt_sites[k]
            win = Window(chrom, strand, s - left, (s if sa is None else sa) - left, c)
            jobs.append((win, {k: (w // 2, -1 if sa is None else w // 2)}))
        return jobs
    start = (pos - 1) - centre
    main: dict[str, tuple[int, int]] = {}
    fallback = []
    for k in sites:
        r = window_reads(start, start, k)
        if r is None:
            fallback.append(k)
        else:
            main[k] = r
    if main:
        jobs.append((Window(chrom, strand, start, start, c), main))
    for k in fallback:
        s, sa = sites[k], alt_sites[k]
        st, sta = s - centre, (s if sa is None else sa) - centre
        r = window_reads(st, sta, k)
        assert r is not None, (chrom, pos, k)
        jobs.append((Window(chrom, strand, st, sta, c), {k: r}))
    return jobs


def score_exon_pairs(model: LorisModel, genome: Genome, pairs: list[dict]) -> list[dict]:
    """Exact-site scores of (variant, exon) pairs.

    Parameters
    ----------
    model : LorisModel
        Loaded model.
    genome : Genome
        Reference genome of the coordinates.
    pairs : list of dict
        Keys ``chrom, pos, ref, alt`` (1-based VCF), ``strand``, ``acceptor_pos``,
        ``donor_pos`` (1-based annotated sites; ``None`` = not a splice site).

    Returns
    -------
    list of dict
        Per pair ``{site}_ref``, ``{site}_alt``, ``delta_{site}`` (NaN for an absent site) and
        ``delta`` = the sum over the present sites.
    """
    reads, owner = [], []
    for i, q in enumerate(pairs):
        c = normalize(q["pos"], q["ref"], q["alt"])
        sites = {k: q[f"{k}_pos"] - 1 for k in SITES if q.get(f"{k}_pos") is not None}
        for win, rd in plan_exon(model, q["chrom"], q["pos"], q["strand"], sites, c):
            ks = list(rd)
            reads.append(_Reads(win, np.array([rd[k][0] for k in ks]),
                                np.array([rd[k][1] for k in ks])))
            owner.append((i, ks))
    out = [{f"{k}_{x}": np.nan for k in SITES for x in ("ref", "alt")} for _ in pairs]
    for (i, ks), (p_ref, p_alt) in zip(owner, _predict_reads(model, genome, reads)):
        for j, k in enumerate(ks):
            out[i][f"{k}_ref"] = float(p_ref[j, COL[k]])
            out[i][f"{k}_alt"] = float(p_alt[j, COL[k]])
    for o in out:
        for k in SITES:
            o[f"delta_{k}"] = o[f"{k}_alt"] - o[f"{k}_ref"]
        o["delta"] = float(np.nansum([o["delta_donor"], o["delta_acceptor"]]))
    return out


# --------------------------------------------------------------------------- delta mode

def _align_alt(alt_vals: np.ndarray, a_lo: int, xs: np.ndarray, c: Change) -> np.ndarray:
    """ALT values (at ALT coordinates ``a_lo ...``) placed on the reference coordinates ``xs``."""
    lr, la = len(c.ref), len(c.alt)
    ac = np.where(xs < c.p + min(lr, la), xs, np.where(xs < c.p + lr, -1, xs + la - lr))
    out = np.where((ac >= 0)[:, None], alt_vals[np.clip(ac - a_lo, 0, None)], 0.0)
    if la > lr:                                   # inserted bases -> max into the base before
        q = c.p + lr - 1
        if xs[0] <= q <= xs[-1]:
            out[q - xs[0]] = alt_vals[q - a_lo:c.p + la - a_lo].max(axis=0)
    return out


def score_delta(model: LorisModel, genome: Genome, queries: list[dict],
                distance: int = DEFAULT_DISTANCE) -> list[dict | None]:
    """SpliceAI-style delta scores within +/- ``distance`` of each variant.

    Parameters
    ----------
    model : LorisModel
        Loaded model.
    genome : Genome
        Reference genome.
    queries : list of dict
        Keys ``chrom, pos, ref, alt`` (1-based VCF) and ``strand`` (the gene's).
    distance : int, default 50
        Half-width of the scored span around POS.

    Returns
    -------
    list of dict or None
        ``DS_AG, DS_AL, DS_DG, DS_DL`` (float), ``DP_AG, DP_AL, DP_DG, DP_DL`` (int, relative to
        POS) and the aligned tracks ``ref``, ``alt`` (``(2 * distance + 1, 2)``, donor /
        acceptor, forward order from POS - distance); ``None`` when the variant does not fit the
        model's output window.
    """
    centre = model.flank + model.window // 2
    reads, plan = [], []
    for q in queries:
        c = normalize(q["pos"], q["ref"], q["alt"])
        p0 = q["pos"] - 1
        xs = np.arange(p0 - distance, p0 + distance + 1)
        a_hi = max(xs[-1] + max(0, len(c.alt) - len(c.ref)), c.p + len(c.alt) - 1)
        start = p0 - centre
        ref_idx = out_index(model, start, xs, q["strand"])
        alt_idx = out_index(model, start, np.arange(xs[0], a_hi + 1), q["strand"])
        ok = all(0 <= i.min() and i.max() < model.window for i in (ref_idx, alt_idx))
        plan.append((c, xs) if ok else None)
        if ok:
            reads.append(_Reads(Window(q["chrom"], q["strand"], start, start, c), ref_idx, alt_idx))
    got = iter(_predict_reads(model, genome, reads))
    out: list[dict | None] = []
    for item in plan:
        if item is None:
            out.append(None)
            continue
        c, xs = item
        p_ref, p_alt = next(got)
        alt = _align_alt(p_alt, xs[0], xs, c)
        diff = alt - p_ref
        res: dict = {"ref": p_ref, "alt": alt}
        for tag, col in (("A", COL["acceptor"]), ("D", COL["donor"])):
            gain, loss = int(diff[:, col].argmax()), int((-diff[:, col]).argmax())
            res[f"DS_{tag}G"], res[f"DP_{tag}G"] = float(diff[gain, col]), gain - distance
            res[f"DS_{tag}L"], res[f"DP_{tag}L"] = float(-diff[loss, col]), loss - distance
        out.append(res)
    return out


# --------------------------------------------------------------------------- annotation

@dataclass
class _Index:
    """Per-chromosome interval index over 1-based closed ``[start, end]`` rows."""

    starts: dict[str, np.ndarray] = field(default_factory=dict)
    ends: dict[str, np.ndarray] = field(default_factory=dict)
    rows: dict[str, np.ndarray] = field(default_factory=dict)
    max_len: dict[str, int] = field(default_factory=dict)

    @classmethod
    def build(cls, df: pl.DataFrame) -> _Index:
        idx = cls()
        df = df.with_row_index("_row").sort("chrom", "start")
        for (chrom,), part in df.group_by("chrom"):
            idx.starts[chrom] = part["start"].to_numpy()
            idx.ends[chrom] = part["end"].to_numpy()
            idx.rows[chrom] = part["_row"].to_numpy()
            idx.max_len[chrom] = int((part["end"] - part["start"]).max()) + 1
        return idx

    def query(self, chrom: str, lo: int, hi: int) -> list[int]:
        """Rows overlapping ``[lo, hi]`` (1-based closed); tolerates a ``chr`` prefix mismatch."""
        if chrom not in self.starts:
            chrom = chrom[3:] if chrom.startswith("chr") else f"chr{chrom}"
            if chrom not in self.starts:
                return []
        s = self.starts[chrom]
        a = np.searchsorted(s, lo - self.max_len[chrom], "left")
        b = np.searchsorted(s, hi, "right")
        keep = self.ends[chrom][a:b] >= lo
        return sorted(self.rows[chrom][a:b][keep].tolist())


@dataclass
class Annotation:
    """Genes and splice-site exons of a GTF (1-based closed coordinates).

    Attributes
    ----------
    genes : polars.DataFrame
        ``gene_id, chrom, strand, start, end, gene`` (span of the gene's exons; ``gene`` =
        ``gene_name`` or ``gene_id``).
    exons : polars.DataFrame
        Distinct exons ``chrom, start, end, strand, gene_id, gene, acceptor, donor``;
        ``acceptor`` / ``donor`` = the exon end is a splice site in at least one transcript.
        Exons with neither (single-exon transcripts only) are dropped.
    """

    genes: pl.DataFrame
    exons: pl.DataFrame

    def __post_init__(self) -> None:
        self._genes = _Index.build(self.genes)
        self._exons = _Index.build(self.exons)

    def genes_at(self, chrom: str, pos: int) -> list[dict]:
        """Genes whose span contains ``pos``."""
        return [self.genes.row(i, named=True) for i in self._genes.query(chrom, pos, pos)]

    def exons_near(self, chrom: str, lo: int, hi: int, distance: int) -> list[dict]:
        """Exons whose span +/- ``distance`` overlaps ``[lo, hi]``."""
        return [self.exons.row(i, named=True)
                for i in self._exons.query(chrom, lo - distance, hi + distance)]


def read_gtf(path: str) -> Annotation:
    """Read the exons of a GTF (optionally gzipped) into an :class:`Annotation`."""
    cols = ["chrom", "source", "feature", "start", "end", "score", "strand", "frame", "attr"]
    df = pl.read_csv(path, separator="\t", has_header=False, comment_prefix="#",
                     new_columns=cols, quote_char=None, infer_schema=False)
    ex = (df.filter(pl.col("feature") == "exon")
          .select("chrom", pl.col("start", "end").cast(pl.Int64), "strand",
                  pl.col("attr").str.extract(r'gene_id "([^"]+)"').alias("gene_id"),
                  pl.col("attr").str.extract(r'gene_name "([^"]+)"').alias("gene_name"),
                  pl.col("attr").str.extract(r'transcript_id "([^"]+)"').alias("transcript_id")))
    if ex.height == 0:
        raise ValueError(f"{path}: no exon lines")
    if ex["gene_id"].null_count() or ex["transcript_id"].null_count():
        raise ValueError(f"{path}: exon lines without gene_id / transcript_id")
    ex = ex.with_columns(pl.coalesce("gene_name", "gene_id").alias("gene"),
                         pl.col("start").min().over("transcript_id").alias("tx_lo"),
                         pl.col("end").max().over("transcript_id").alias("tx_hi"))
    plus = pl.col("strand") == "+"
    is_first = pl.when(plus).then(pl.col("start") == pl.col("tx_lo")).otherwise(
        pl.col("end") == pl.col("tx_hi"))
    is_last = pl.when(plus).then(pl.col("end") == pl.col("tx_hi")).otherwise(
        pl.col("start") == pl.col("tx_lo"))
    exons = (ex.with_columns(acceptor=~is_first, donor=~is_last)
             .group_by("chrom", "start", "end", "strand", "gene_id", maintain_order=True)
             .agg(pl.col("gene").first(), pl.col("acceptor").any(), pl.col("donor").any())
             .filter(pl.col("acceptor") | pl.col("donor")))
    genes = (ex.group_by("gene_id", "chrom", maintain_order=True)
             .agg(pl.col("strand").first(), pl.col("start").min(), pl.col("end").max(),
                  pl.col("gene").first()))
    LOGGER.info("%s: %d genes, %d splice-site exons", path, genes.height, exons.height)
    return Annotation(genes, exons)


# --------------------------------------------------------------------------- VCF

def _open(path: str, mode: str):
    return gzip.open(path, mode) if path.endswith(".gz") else open(path, mode)


def read_vcf(path: str) -> tuple[list[str], Iterator[list[str]]]:
    """Header lines (with ``\\n``) and an iterator over the tab-split records of a VCF."""
    fh = _open(path, "rt")
    header = []
    for line in fh:
        header.append(line)
        if line.startswith("#CHROM"):
            break
    else:
        fh.close()
        raise ValueError(f"{path}: no #CHROM header line")

    def records() -> Iterator[list[str]]:
        with fh:
            for line in fh:
                if line.strip():
                    yield line.rstrip("\n").split("\t")
    return header, records()


def info_header(model: LorisModel, mode: str, distance: int) -> str:
    """The ``##INFO=<ID=LORIS,...>`` header line of a run."""
    if mode == "delta":
        desc = (f"LORIS {model.name} delta scores within {distance} nt of POS (DP relative to "
                f"POS, forward strand). Format: {DELTA_FIELDS}")
    else:
        desc = (f"LORIS {model.name} exact-site exon scores, DELTA = DELTA_ACCEPTOR + "
                f"DELTA_DONOR (ALT - REF probability at the annotated acceptor / donor; '.' = "
                f"not a splice site) for exons within {distance} nt; EXON = start-end, 1-based. "
                f"Format: {EXON_FIELDS}")
    return f'##INFO=<ID=LORIS,Number=.,Type=String,Description="{desc}">\n'


def _fmt(v: float) -> str:
    return "." if np.isnan(v) else f"{v:.4f}"


def score_vcf(model: LorisModel, genome: Genome, annotation: Annotation, vcf_in: str,
              vcf_out: str, mode: str = "delta", distance: int = DEFAULT_DISTANCE,
              chunk_size: int = 1000) -> Counter:
    """Annotate a VCF with LORIS scores (INFO ``LORIS``; one entry per ALT x gene / exon).

    Records whose REF does not match the genome, or whose chromosome is not in it, are written
    unchanged (warning). ALTs that are symbolic, ``*`` or non-ACGT, and variants longer than
    half the model's output window, are not scored.

    Parameters
    ----------
    model : LorisModel
        Loaded model.
    genome : Genome
        Reference genome of the VCF.
    annotation : Annotation
        Genes / exons (:func:`read_gtf`).
    vcf_in, vcf_out : str
        Input / output VCF (``.gz`` = gzip).
    mode : {"delta", "exon"}
        Scoring mode (module docstring).
    distance : int, default 50
        delta: half-width around POS; exon: exons within this many nt of the variant.
    chunk_size : int, default 1000
        Records scored per batch.

    Returns
    -------
    collections.Counter
        Record / entry counts and skip reasons.
    """
    if mode not in ("delta", "exon"):
        raise ValueError(f"mode must be delta or exon, got {mode!r}")
    header, records = read_vcf(vcf_in)
    stats: Counter = Counter()
    with _open(vcf_out, "wt") as out:
        out.writelines(h for h in header[:-1] if not h.startswith("##INFO=<ID=LORIS,"))
        out.write(info_header(model, mode, distance))
        out.write(header[-1])
        chunk: list[list[str]] = []
        for rec in records:
            chunk.append(rec)
            if len(chunk) == chunk_size:
                _score_chunk(model, genome, annotation, chunk, out, mode, distance, stats)
                chunk = []
        if chunk:
            _score_chunk(model, genome, annotation, chunk, out, mode, distance, stats)
    LOGGER.info("score-vcf: %s", dict(stats))
    return stats


def _skip(stats: Counter, reason: str, rec: list[str]) -> None:
    stats[reason] += 1
    if stats[reason] <= 10:
        LOGGER.warning("%s: %s:%s %s>%s", reason, rec[0], rec[1], rec[3], rec[4])


def _score_chunk(model: LorisModel, genome: Genome, annotation: Annotation,
                 chunk: list[list[str]], out, mode: str, distance: int, stats: Counter) -> None:
    """Score and write one chunk of VCF records."""
    tasks = []                                  # (record index, ALT, gene / exon row)
    for ri, rec in enumerate(chunk):
        stats["records"] += 1
        chrom, pos, ref = rec[0], int(rec[1]), rec[3].upper()
        try:
            ref_ok = genome.sequence(chrom, pos - 1, pos - 1 + len(ref)) == ref
        except KeyError:
            _skip(stats, "chrom_not_in_genome", rec)
            continue
        if not ref_ok:
            _skip(stats, "ref_mismatch", rec)
            continue
        if not _ACGT.match(ref):
            _skip(stats, "ref_not_acgt", rec)
            continue
        for alt in rec[4].split(","):
            if not _ACGT.match(alt):
                _skip(stats, "alt_not_acgt", rec)
                continue
            if alt.upper() == ref:
                continue
            if max(len(ref), len(alt)) > model.window // 2:
                _skip(stats, "too_long", rec)
                continue
            if mode == "delta":
                hits = annotation.genes_at(chrom, pos)
            else:
                hits = annotation.exons_near(chrom, pos, pos + len(ref) - 1, distance)
            tasks += [(ri, alt.upper(), h) for h in hits]
    base = [{"chrom": chunk[ri][0], "pos": int(chunk[ri][1]), "ref": chunk[ri][3].upper(),
             "alt": alt} for ri, alt, _ in tasks]
    entries: dict[int, list[str]] = {}
    if mode == "delta":
        res = score_delta(model, genome, [{**b, "strand": h["strand"]}
                                          for b, (_, _, h) in zip(base, tasks)], distance)
        for (ri, alt, h), r in zip(tasks, res):
            if r is None:
                _skip(stats, "outside_window", chunk[ri])
                continue
            vals = [f"{r[k]:.4f}" for k in ("DS_AG", "DS_AL", "DS_DG", "DS_DL")]
            vals += [str(r[k]) for k in ("DP_AG", "DP_AL", "DP_DG", "DP_DL")]
            entries.setdefault(ri, []).append("|".join([alt, h["gene"], *vals]))
    else:
        pairs = []
        for b, (_, _, h) in zip(base, tasks):
            acc, don = (h["start"], h["end"]) if h["strand"] == "+" else (h["end"], h["start"])
            pairs.append({**b, "strand": h["strand"], "acceptor_pos": acc if h["acceptor"] else None,
                          "donor_pos": don if h["donor"] else None})
        for (ri, alt, h), r in zip(tasks, score_exon_pairs(model, genome, pairs)):
            entries.setdefault(ri, []).append("|".join([
                alt, h["gene"], f"{h['start']}-{h['end']}", _fmt(r["delta"]),
                _fmt(r["delta_acceptor"]), _fmt(r["delta_donor"])]))
    for ri, rec in enumerate(chunk):
        if ri in entries:
            stats["annotated"] += 1
            stats["entries"] += len(entries[ri])
            tag = "LORIS=" + ",".join(entries[ri])
            rec = rec[:7] + [tag if rec[7] in (".", "") else f"{rec[7]};{tag}"] + rec[8:]
        out.write("\t".join(rec) + "\n")
