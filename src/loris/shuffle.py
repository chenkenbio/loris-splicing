#!/usr/bin/env python3
r"""Pure codon-aware block-shuffle core for the exon-body shuffle probe.

The novel core of the probe: hold the splice-site consensus
fixed and permute only the exon *body* at three block granularities. Everything
here is **pure numpy** -- no model, no genome/ORF I/O -- so it is importable by any
environment and fully unit-testable.

Sequences and phases are handled in **sense (5'->3') orientation** throughout; the
caller (``run_shuffle_test.py`` / ``build_exon_set.py``) fetches sense-oriented
arrays via ``GenomeH5.fetch(reverse=strand=='-')`` and ``fetch_phase(...)``.

Geometry (exon bases indexed ``0..L-1``, ``L = exon_len``; acceptor junction before
base ``0``, donor junction after base ``L-1``):

1. **Codon boundaries** from ``phase`` (in ``{0, 1, 2}``, ``-1`` = non-coding /
   ambiguous / stop): a codon occupies ``[c, c+3)`` for each ``c`` with
   ``phase[c] == 0`` (and ``c + 3 <= L``). Bases before the first ``phase == 0`` are
   the tail of a codon straddling in from the previous exon -> protected.
2. **Shuffleable codons** = codons ``[c, c+3)`` with ``c >= margin`` and
   ``L - (c + 3) >= margin`` -- protecting the ``margin`` bp of exonic splice
   consensus at both junctions.
3. **Shuffleable region** = ``[first_shuffleable_codon_start,
   last_shuffleable_codon_end)`` (length a multiple of 3 by construction).
4. The region is **rejected** if its phase is not a clean single frame
   (``0,1,2,0,1,2,...`` with no ``-1``), or it holds fewer than
   ``min_shuffle_codons`` codons.
5. **Block shuffle** the region for each block size ``k`` (default ``1..9``): chunk from
   the region start into ``k``-mers, permute chunk order (seeded RNG), rejoin. Chunks
   reuse the identical span for every ``k``, so composition is held fixed across sizes.

**Reading-frame periodicity (the ``k`` sweep).** Because the region starts on a
``phase == 0`` base and its length is a multiple of 3, a block size that is a **multiple
of 3** (``k in {3, 6, 9}``) is a whole number of codons: permuting such blocks keeps
every base at its original codon register (``position % 3``), so the reading frame is
**preserved**. Any ``k`` not divisible by 3 (``1, 2, 4, 5, 7, 8``) shifts bases into new
registers and **breaks** the frame. Larger ``k`` also keeps more local context intact (a
smooth "bigger block hurts less" trend), so a model that reads reading-frame periodicity
shows a **sawtooth**: dips in impact at ``k = 3, 6, 9`` on top of that monotonic trend.
:func:`is_frame_preserving` encodes the ``k % 3 == 0`` rule.

**Codon-disrupting off-frame variant (±1 length-matched translation).** The aligned
``k in {3, 6, 9}`` shuffle preserves *two* things at once: each base's frame **register**
(``pos % 3``) *and* the in-frame **codon identity** (the trinucleotide multiset). To
dissociate them, :func:`frame_offset_region` **translates** an aligned span ``[a, b)`` by
``δ in {+1, -1}`` nt -> ``[a + δ, b + δ)`` (same length ``m``, same number of chunks -- only
the block grid's *phase* moves) and :func:`block_shuffle` is called on that translated span.
For ``k ≡ 0 (mod 3)`` every chunk (incl. the trailing remainder, since ``m`` is a multiple of
3) is a multiple of 3, so by the mod-3 argument each base keeps its absolute ``pos % 3`` --
**register is still preserved**. But the chunks now start ``δ`` nt off the codon grid, so each
straddles two real codons and reordering them **destroys codon identity**. Because the
disrupted span is the *same length* as the aligned one, the block-size / length trend is
**fully matched** between them. Only meaningful for multiples of 3 (for other ``k`` the
aligned shuffle already breaks the frame, so there is no added contrast).

**Codon-test span (every exon gets δ = 0, +1 and −1).** ``+1`` replaces codon position 1
while ``−1`` replaces only the wobble base, so the two shifts differ in size and must never
be dropped one-sided. :func:`codon_test_span` trims the region ``[r0, r1)`` by whole codons to
``[a, b)`` so both translations ``[a ± 1, b ± 1)`` still leave ``>= margin`` nt un-shuffled
at both junctions; ``δ = 0`` then sits midway between them. All ``k`` (the ``1..9`` ladder and
the ``δ = 0, ±1`` contrast) use ``[a, b)``, and each replicate draws **one** permutation shared
by all three ``δ`` (seed independent of ``δ``), so only the grid phase differs between them.
The codon score is ``C = ΔP(δ=0) − ½[ΔP(+1) + ΔP(−1)]``; report ``C(+1)`` and ``C(−1)`` too.

**Stop-codon-free variant (csh013, opt-in).** A shuffle can create in-frame stop codons
(``TAA``/``TAG``/``TGA`` on the CDS grid), which a model might read instead of codon
structure. :func:`stopfree_chunk_order` samples a chunk order that adds **no** in-frame stop
to any ``δ`` span (constrained block-swap MCMC from the identity order), and
:func:`block_shuffle` applies it via ``perm=``. :func:`inframe_stops` counts the stops.

Everything outside the region (flanks + protected near-junction codons) is left
byte-identical across the original and every shuffle -> a clean controlled
comparison where only exon-body block structure changes.

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

#: Default exonic margin (bp) protected at each junction (the demo "skip the codon
#: within 3 nt of the junction, start from the next codon").
DEFAULT_MARGIN = 3
#: Default minimum number of shuffleable codons for an exon to be usable.
DEFAULT_MIN_SHUFFLE_CODONS = 2
#: Default block sizes swept (1..9): probes reading-frame periodicity -- multiples of 3
#: (3, 6, 9) preserve every base's codon register, the rest break it.
DEFAULT_BLOCK_SIZES = tuple(range(1, 10))
#: Backwards-compatible alias (the CLI demo / tests iterate it).
SHUFFLE_KS = DEFAULT_BLOCK_SIZES


def is_frame_preserving(k: int) -> bool:
    """Return True if a block size ``k`` preserves reading-frame register (``k % 3 == 0``).

    On a codon-aligned region (start at ``phase == 0``, length a multiple of 3), block
    shuffling with a multiple-of-3 ``k`` moves whole codons, so every base keeps its
    ``position % 3`` register and the frame is preserved; any other ``k`` breaks it.
    """
    return k % 3 == 0

#: int codes N/A/C/G/T = 0/1/2/3/4 (matches GenomeH5); used only by the CLI demo.
_CODE2BASE = np.array(list("NACGT"))
_BASE2CODE = {b: i for i, b in enumerate("NACGT")}
#: stop-codon lookup over the trinucleotide code ``25 * c0 + 5 * c1 + c2`` (TAA, TAG, TGA).
_IS_STOP = np.zeros(125, dtype=bool)
_IS_STOP[[25 * 4 + 5 * 1 + 1, 25 * 4 + 5 * 1 + 3, 25 * 4 + 5 * 3 + 1]] = True


@dataclass(frozen=True)
class ShuffleRegion:
    """Codon/region geometry for one exon (all indices exon-local, sense-oriented).

    Attributes
    ----------
    exon_len : int
        Exon length ``L`` in bp.
    first_codon_start : int
        Exon-local start of the first in-frame codon (``phase == 0``); ``-1`` if the
        exon carries no in-frame codon at all.
    region_start, region_end : int
        Half-open span ``[region_start, region_end)`` that gets shuffled; both ``0``
        (empty) when ``status != "kept"``. ``region_end - region_start`` is a
        multiple of 3.
    n_shuffle_codons : int
        Number of codons inside the region (``(region_end - region_start) // 3``).
    status : str
        ``"kept"`` if usable, else a reject reason
        (``"no_codon"`` / ``"no_shuffleable_codon"`` / ``"frame_break"`` /
        ``"too_few_codons"`` from :func:`shuffleable_region`; ``"too_short"`` from the
        frame-free :func:`plain_region`).
    """

    exon_len: int
    first_codon_start: int
    region_start: int
    region_end: int
    n_shuffle_codons: int
    status: str

    @property
    def region_len(self) -> int:
        """Length of the shuffleable region in bp (``0`` when not kept)."""
        return self.region_end - self.region_start


def codon_starts(phase: np.ndarray) -> list[int]:
    """Return exon-local start indices of in-frame codons.

    A codon starts at every ``c`` with ``phase[c] == 0`` and ``c + 3 <= len(phase)``.
    Whether the codon is *clean* (``phase[c+1] == 1``, ``phase[c+2] == 2``) is left to
    :func:`shuffleable_region`'s frame-break check on the assembled region.

    Parameters
    ----------
    phase : numpy.ndarray
        Sense-oriented per-base codon phase in ``{0, 1, 2}`` (``-1`` elsewhere).

    Returns
    -------
    list of int
        Ascending codon start indices.
    """
    phase = np.asarray(phase)
    length = phase.shape[0]
    return [int(c) for c in np.flatnonzero(phase == 0) if c + 3 <= length]


def shuffleable_region(
    phase: np.ndarray,
    margin: int = DEFAULT_MARGIN,
    min_shuffle_codons: int = DEFAULT_MIN_SHUFFLE_CODONS,
) -> ShuffleRegion:
    """Compute the shuffleable exon-body region from a sense-oriented phase array.

    Parameters
    ----------
    phase : numpy.ndarray
        Sense-oriented per-base codon phase (``{0, 1, 2}``; ``-1`` = non-coding /
        ambiguous / stop), length ``L = exon_len``.
    margin : int, default 3
        Exonic bp protected at each junction. A codon ``[c, c+3)`` is shuffleable
        only if ``c >= margin`` and ``L - (c + 3) >= margin``.
    min_shuffle_codons : int, default 2
        Minimum number of codons the region must contain to be ``"kept"``.

    Returns
    -------
    ShuffleRegion
        Region geometry and a ``status`` (``"kept"`` or a reject reason). On any
        reject reason the span is empty (``region_start == region_end == 0``).
    """
    phase = np.asarray(phase)
    length = int(phase.shape[0])
    starts = codon_starts(phase)
    first = starts[0] if starts else -1

    def reject(reason: str) -> ShuffleRegion:
        return ShuffleRegion(length, first, 0, 0, 0, reason)

    if not starts:
        return reject("no_codon")

    shuffleable = [c for c in starts if c >= margin and length - (c + 3) >= margin]
    if not shuffleable:
        return reject("no_shuffleable_codon")

    region_start = shuffleable[0]
    region_end = shuffleable[-1] + 3
    span = phase[region_start:region_end]
    # Clean single-frame check: the region must tile exactly as 0,1,2,0,1,2,...
    # (catches any interior phase == -1 or frame break between the bracketing codons).
    if span.shape[0] % 3 != 0 or not np.array_equal(
        span.reshape(-1, 3), np.tile(np.array([0, 1, 2], dtype=span.dtype), (span.shape[0] // 3, 1))
    ):
        return reject("frame_break")

    n_codons = span.shape[0] // 3
    if n_codons < min_shuffle_codons:
        return reject("too_few_codons")

    return ShuffleRegion(length, first, region_start, region_end, n_codons, "kept")


def plain_region(
    exon_len: int,
    margin: int = DEFAULT_MARGIN,
    min_len: int = 3 * DEFAULT_MIN_SHUFFLE_CODONS,
) -> ShuffleRegion:
    """Frame-free shuffleable region for a non-coding exon (no ORF/phase needed).

    The frame-free sibling of :func:`shuffleable_region` for exons that carry **no
    reading frame** (e.g. lncRNA). The period-3 sawtooth test needs *only* that the
    shuffleable region **length is a multiple of 3** -- then a multiple-of-3 block size
    ``k`` keeps every base at its ``position % 3`` register regardless of where the region
    starts (see the module docstring). So this simply protects ``margin`` bp of exonic
    sequence at each junction and trims the interior to a whole multiple of 3; it never
    inspects a codon phase, so ``first_codon_start`` is ``-1`` and ``n_shuffle_codons``
    counts **period-3 blocks**, not biological codons.

    Parameters
    ----------
    exon_len : int
        Exon length ``L`` in bp.
    margin : int, default 3
        Exonic bp protected at each junction (``region = [margin, margin + region_len)``).
    min_len : int, default ``3 * DEFAULT_MIN_SHUFFLE_CODONS`` (6)
        Minimum region length in bp; the exon is rejected (``"too_short"``) below it.

    Returns
    -------
    ShuffleRegion
        ``status == "kept"`` with ``region_len`` a multiple of 3, or ``"too_short"``
        (empty span) when the trimmed interior is under ``min_len``.
    """
    interior = exon_len - 2 * margin

    def reject() -> ShuffleRegion:
        return ShuffleRegion(exon_len, -1, 0, 0, 0, "too_short")

    if interior < min_len:
        return reject()
    region_len = interior - (interior % 3)          # trim to a whole multiple of 3
    if region_len < min_len:
        return reject()
    return ShuffleRegion(
        exon_len=exon_len,
        first_codon_start=-1,                       # no codon / reading frame
        region_start=margin,
        region_end=margin + region_len,
        n_shuffle_codons=region_len // 3,           # period-3 blocks, not biological codons
        status="kept",
    )


def block_shuffle(
    codes: np.ndarray,
    region_start: int,
    region_end: int,
    k: int,
    rng: np.random.Generator | None,
    perm: Sequence[int] | np.ndarray | None = None,
) -> np.ndarray:
    """Return a copy of ``codes`` with ``[region_start, region_end)`` block-shuffled.

    The region is chunked into consecutive ``k``-mers from ``region_start`` (a final
    partial chunk of ``< k`` bases is kept when the span is not a multiple of ``k``),
    the chunk order is permuted with ``rng`` (or set by ``perm``), and the chunks are
    rejoined in place.
    Because a permutation only reorders bases, the mononucleotide multiset of the
    region -- and hence of the whole sequence -- is preserved for every ``k``. For
    ``k == 3`` on a codon-aligned region the chunks are exactly codons, so the codon
    multiset is preserved too.

    Parameters
    ----------
    codes : numpy.ndarray
        1-D sequence array (e.g. int codes); not modified in place.
    region_start, region_end : int
        Half-open span to shuffle.
    k : int
        Block size (``3`` = codon, ``2`` = dinucleotide, ``1`` = mononucleotide).
    rng : numpy.random.Generator or None
        Seeded RNG driving the chunk-order permutation (unused when ``perm`` is given).
    perm : sequence of int, optional
        Fixed chunk order (slot ``j`` gets source chunk ``perm[j]``), e.g. from
        :func:`stopfree_chunk_order`; must be a permutation of ``range(n_chunks)``.

    Returns
    -------
    numpy.ndarray
        A shuffled copy of ``codes`` (same dtype, same length).
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    out = np.asarray(codes).copy()
    region = out[region_start:region_end]
    n = region.shape[0]
    # chunk boundaries [0, k, 2k, ...] with a trailing partial chunk if n % k != 0
    bounds = list(range(0, n, k)) + [n]
    chunks = [region[bounds[i]:bounds[i + 1]] for i in range(len(bounds) - 1)]
    if perm is None:
        perm = rng.permutation(len(chunks))
    elif sorted(perm) != list(range(len(chunks))):
        raise ValueError(f"perm is not a permutation of the {len(chunks)} chunks")
    out[region_start:region_end] = np.concatenate([chunks[p] for p in perm]) if chunks else region
    return out


def frame_offset_region(
    region_start: int,
    region_end: int,
    codon_offset: int,
    exon_len: int,
    keep: int = DEFAULT_MARGIN,
) -> tuple[int, int] | None:
    """Return the ``±1`` length-matched off-frame span (a pure translation of the region).

    **Translates** the whole aligned region ``[region_start, region_end)`` by
    ``codon_offset`` (``δ``, ``+1`` or ``-1``) nt -> ``[region_start + δ, region_end + δ)``:
    the span keeps its **exact length** ``region_end - region_start`` (a multiple of 3) and
    hence its number of chunks -- only the block grid's *phase* moves. Feeding the returned
    span to :func:`block_shuffle` at a multiple-of-3 ``k`` **preserves each base's register**
    (every chunk, incl. the trailing remainder, is a multiple of 3, so each base keeps its
    absolute ``pos % 3``) while **destroying codon identity** (chunks start ``δ`` off the
    codon grid, so each straddles two real codons). Same length as the aligned run ->
    the block-size / length trend is matched (no "one-fewer-block" residual).

    The shift eats one base of junction margin on the shift side, so it is **rejected**
    (returns ``None``) unless the translated span still leaves ``keep`` un-shuffled exonic
    bases at **both** junctions.

    Parameters
    ----------
    region_start, region_end : int
        Half-open aligned shuffleable region, **exon-local** (``region_end - region_start``
        a multiple of 3). Exon-local so the junction check below is meaningful.
    codon_offset : int
        Grid translation ``δ`` (``+1`` or ``-1``) in nt.
    exon_len : int
        Exon length ``L`` in bp (for the ``L - end >= keep`` donor-junction check).
    keep : int, default ``DEFAULT_MARGIN`` (3)
        Minimum un-shuffled exonic bases required at **each** junction after the shift.

    Returns
    -------
    tuple of int or None
        ``(start, end) = (region_start + δ, region_end + δ)`` when the shift leaves
        ``>= keep`` nt at both junctions (``start >= keep`` and ``exon_len - end >= keep``);
        ``None`` otherwise (never for a :func:`codon_test_span` span, which is trimmed so
        both shifts fit).
    """
    start = region_start + codon_offset
    end = region_end + codon_offset
    if start < keep or exon_len - end < keep:
        return None
    return start, end


def codon_test_span(
    region_start: int,
    region_end: int,
    exon_len: int,
    margin: int = DEFAULT_MARGIN,
) -> tuple[int, int]:
    """Return the codon-test span ``[a, b)``: the region trimmed so both ``±1`` shifts fit.

    Trims ``[region_start, region_end)`` by whole codons (from either end, only as far as
    needed) until ``a - 1 >= margin`` and ``exon_len - (b + 1) >= margin``. Both translations
    ``[a - 1, b - 1)`` and ``[a + 1, b + 1)`` then leave ``>= margin`` un-shuffled exonic bases
    at both junctions, so :func:`frame_offset_region` never rejects them. Same maths as csh006
    ``inner_span(keep=margin)``. Because the region already honours ``margin``, each end loses
    at most one codon (0, 3 or 6 nt in total).

    Parameters
    ----------
    region_start, region_end : int
        Exon-local shuffleable region from :func:`shuffleable_region` (``region_end -
        region_start`` a multiple of 3).
    exon_len : int
        Exon length ``L`` in bp.
    margin : int, default ``DEFAULT_MARGIN`` (3)
        Un-shuffled exonic bases required at each junction for ``δ = 0`` and ``±1``.

    Returns
    -------
    tuple of int
        ``(a, b)`` with ``a ≡ b ≡ region_start (mod 3)``, ``region_start <= a`` and
        ``b <= region_end``; the widest such span. ``b <= a`` means no usable span.
    """
    lo, hi = margin + 1, exon_len - margin - 1
    a = region_start + 3 * max(0, -(-(lo - region_start) // 3))     # ceil division
    b = region_end - 3 * max(0, -(-(region_end - hi) // 3))
    return a, b


def derive_seed(base_seed: int, exon_index: int, k: int, replicate: int, codon_offset: int = 0) -> int:
    """Derive a reproducible 32-bit seed for one ``(exon, k, replicate[, offset])`` shuffle.

    Uses :class:`numpy.random.SeedSequence` so the returned integer is a stable
    function of the run-level ``base_seed`` and the shuffle identity -- recorded in
    the output ``seed`` column and sufficient to reproduce the exact permutation.

    Parameters
    ----------
    base_seed : int
        Run-level seed (``--seed``).
    exon_index : int
        Stable per-exon index (e.g. row order in the manifest).
    k : int
        Block size.
    replicate : int
        Replicate index (``0 .. n_shuffles - 1``).
    codon_offset : int, default 0
        Off-frame translation ``δ`` (``+1`` / ``-1``) for the codon-disrupting variant.
        Appended to the ``SeedSequence`` entropy **only when non-zero**, so aligned
        (``δ = 0``) seeds stay byte-identical to the 4-argument call (backward-compatible)
        while each signed offset draws an independent stream. Folded to ``uint32``
        (``& 0xFFFFFFFF``) because ``SeedSequence`` rejects negative entropy: ``+1`` is
        unchanged, ``-1`` maps to a distinct non-negative value.

    Returns
    -------
    int
        A 32-bit seed; ``numpy.random.default_rng(seed)`` reproduces the shuffle.
    """
    entropy = [int(base_seed), int(exon_index), int(k), int(replicate)]
    if codon_offset:
        entropy.append(int(codon_offset) & 0xFFFFFFFF)   # signed δ -> non-negative uint32
    ss = np.random.SeedSequence(entropy)
    return int(ss.generate_state(1, dtype=np.uint32)[0])


def inframe_stops(codes: np.ndarray, grid0: int, lo: int, hi: int) -> int:
    """Count stop codons (``TAA``/``TAG``/``TGA``) on one codon grid that overlap ``[lo, hi)``.

    Codons are ``[c, c + 3)`` with ``c ≡ grid0 (mod 3)``; every whole codon that touches the
    half-open span is counted (clipped to the array). ``grid0 = a % 3`` for a codon-test span
    ``[a, b)`` gives the CDS reading frame; ``grid0 + 1`` / ``+ 2`` give the two off frames.

    Parameters
    ----------
    codes : numpy.ndarray
        1-D int codes (N/A/C/G/T = 0..4), sense-oriented.
    grid0 : int
        Codon-start residue mod 3.
    lo, hi : int
        Half-open span whose overlapping codons are checked.

    Returns
    -------
    int
        Number of stop codons on the grid touching ``[lo, hi)``.
    """
    codes = np.asarray(codes)
    start = lo - (lo - grid0) % 3            # last grid point <= lo
    end = hi + (grid0 - hi) % 3              # first grid point >= hi
    if start < 0:
        start += 3 * -(start // 3)
    if end > codes.shape[0]:
        end -= 3 * -(-(end - codes.shape[0]) // 3)
    if end <= start:
        return 0
    t = codes[start:end].reshape(-1, 3)
    return int(_IS_STOP[25 * t[:, 0] + 5 * t[:, 1] + t[:, 2]].sum())


def stopfree_chunk_order(
    codes: np.ndarray,
    spans: Sequence[tuple[int, int]],
    k: int,
    grid0: int,
    rng: np.random.Generator,
    factor: float = 5.0,
) -> tuple[np.ndarray, dict]:
    """Sample one chunk order that adds no in-frame stop to any span (constrained MCMC).

    All ``spans`` (the ``δ = 0, ±1`` translations of one codon-test span, same length ``m``)
    are cut into the same ``k``-nt chunks and share one order, as in :func:`block_shuffle`.
    Starting from the identity order (the original sequence, which must be stop-free), each
    step draws two slots independently (``i == j`` is a no-op, which keeps the chain aperiodic:
    without it a run that accepts every swap, e.g. ``k = 9``, ends on a fixed permutation
    parity), applies their transposition to every span and accepts it only if no span gains an
    in-frame stop (grid ``grid0``). Symmetric proposals plus rejection leave the uniform
    distribution over the stop-free orders (reachable from the identity) stationary. Only
    codons touching the two swapped chunks are re-checked; when
    the short tail chunk (``m % k != 0``) moves, every later chunk shifts, so the whole span
    is re-checked. Runs ``max(100, ceil(factor · n · ln n))`` proposals for ``n`` chunks.

    Parameters
    ----------
    codes : numpy.ndarray
        1-D sense-oriented int codes holding every span.
    spans : sequence of (int, int)
        Half-open spans to shuffle with the shared order (equal lengths).
    k : int
        Block size.
    grid0 : int
        CDS codon-start residue mod 3 (``a % 3`` of the aligned span).
    rng : numpy.random.Generator
        Seeded RNG driving the proposals.
    factor : float, default 5.0
        Proposal budget multiplier.

    Returns
    -------
    tuple
        ``(order, diag)``: ``order[j]`` is the source chunk placed in slot ``j`` (pass as
        ``block_shuffle(..., perm=order)``); ``diag`` has ``n_chunks``, ``n_proposals``,
        ``accept_rate`` (accepted swaps / proposals, no-ops count as not accepted) and
        ``n_fixed`` (chunks left in their original slot).

    Raises
    ------
    ValueError
        If the spans differ in length or one already holds an in-frame stop.
    """
    m = spans[0][1] - spans[0][0]
    if any(e - s != m for s, e in spans):
        raise ValueError(f"spans differ in length: {list(spans)}")
    if any(inframe_stops(codes, grid0, s, e) for s, e in spans):
        raise ValueError("a span already holds an in-frame stop")
    bounds = np.array(list(range(0, m, k)) + [m])
    lens = np.diff(bounds)
    n = lens.shape[0]
    tail = n - 1 if lens[-1] != k else -1        # the short trailing chunk, if any
    src = [np.asarray(codes)[s:e].copy() for s, e in spans]
    bufs = [np.asarray(codes).copy() for _ in spans]     # current shuffled sequence per span
    order = np.arange(n)
    starts = bounds[:-1].copy()                  # slot offsets; change only when the tail moves
    n_prop = max(100, int(np.ceil(factor * n * np.log(n)))) if n > 1 else 0
    # two slots drawn independently: i == j is a no-op step (a lazy chain), so an
    # all-accepting run (e.g. k = 9) is not locked to one permutation parity
    pi = rng.integers(0, n, size=n_prop)
    pj = rng.integers(0, n, size=n_prop)

    def swap(b: np.ndarray, x: int, y: int) -> None:
        """Swap the equal-length k-nt segments of ``b`` at ``x`` and ``y`` in place."""
        b[x:x + k], b[y:y + k] = b[y:y + k].copy(), b[x:x + k].copy()

    accepted = 0
    for i, j in zip(pi, pj):
        if i == j:
            continue
        if tail in (order[i], order[j]):
            # the short chunk moves: rebuild every span and re-check it whole
            new = order.copy()
            new[i], new[j] = new[j], new[i]
            segs = [np.concatenate([x[bounds[p]:bounds[p + 1]] for p in new]) for x in src]
            trial = [b.copy() for b in bufs]
            for t, seg, (s, e) in zip(trial, segs, spans):
                t[s:e] = seg
            if all(inframe_stops(t, grid0, s, e) == 0 for t, (s, e) in zip(trial, spans)):
                order, bufs = new, trial
                starts = np.concatenate([[0], np.cumsum(lens[order])[:-1]])
                accepted += 1
            continue
        # two full k-nt chunks swap in place; only their codons can change
        si, sj = int(starts[i]), int(starts[j])
        for b, (s, _) in zip(bufs, spans):
            swap(b, s + si, s + sj)
        if all(inframe_stops(b, grid0, s + x, s + x + k) == 0
               for b, (s, _) in zip(bufs, spans) for x in (si, sj)):
            order[i], order[j] = order[j], order[i]
            accepted += 1
        else:                                    # reject: swap back
            for b, (s, _) in zip(bufs, spans):
                swap(b, s + si, s + sj)
    diag = {"n_chunks": int(n), "n_proposals": n_prop,
            "accept_rate": accepted / n_prop if n_prop else float("nan"),
            "n_fixed": int((order == np.arange(n)).sum())}
    return order, diag




# --------------------------------------------------------------------------- #
# LORIS recipe (manuscript Methods, "Reading frame bias analysis")
# --------------------------------------------------------------------------- #
#: replicate shuffles per (exon, k) in the manuscript
N_SHUFFLES = 10


def encode(seq: str) -> np.ndarray:
    """DNA / RNA string -> int codes ``N/A/C/G/T = 0..4`` (``U`` read as ``T``, any case)."""
    return np.array([_BASE2CODE.get(b, 0) for b in seq.upper().replace("U", "T")], dtype=np.int64)


def decode(codes: np.ndarray) -> str:
    """Int codes ``N/A/C/G/T = 0..4`` -> DNA string."""
    return "".join(_CODE2BASE[np.asarray(codes)])


def anchor_split_span(
    region_start: int,
    region_end: int,
    k: int,
    replicate: int,
    n_shuffles: int = N_SHUFFLES,
) -> tuple[int, int]:
    """Sub-span shuffled by one replicate, with the ``(span mod k)`` leftover held in place.

    Replicates ``r < n_shuffles // 2`` shuffle ``[s, e - rem)`` (leftover fixed at the 3' end),
    the others ``[s + rem, e)`` (leftover fixed at the 5' end), ``rem = (e - s) % k``, so every
    moved block is exactly ``k`` nt (csh017 / csh018 ``--anchor-split``).

    Parameters
    ----------
    region_start, region_end : int
        Half-open exon-local shuffle span (e.g. from :func:`plain_region`).
    k : int
        Block size.
    replicate : int
        Replicate index ``0 .. n_shuffles - 1``.
    n_shuffles : int, default 10
        Replicates per ``(exon, k)``.

    Returns
    -------
    tuple of int
        ``(a, b)``, the shuffled sub-span; ``b - a`` is a multiple of ``k``.
    """
    rem = (region_end - region_start) % k
    if replicate >= n_shuffles // 2:
        return region_start + rem, region_end
    return region_start, region_end - rem


def shuffle_exon(
    seq: str | np.ndarray,
    k: int,
    replicate: int,
    *,
    exon_index: int = 0,
    seed: int = 0,
    n_shuffles: int = N_SHUFFLES,
    margin: int = DEFAULT_MARGIN,
    cds_grid0: int | None = None,
) -> str | np.ndarray:
    """One block shuffle of an exon, as in the manuscript's shuffle test.

    The span is ``[margin, margin + 3 * floor((L - 2 * margin) / 3))`` (:func:`plain_region`;
    ``margin`` nt at each exon end are never moved), cut into ``k``-nt blocks with the leftover
    held in place (:func:`anchor_split_span`), and the block order is drawn from the RNG seeded
    by ``derive_seed(seed, exon_index, k, replicate)``. With ``cds_grid0`` (coding exons) the
    order is a stop-codon-free one (:func:`stopfree_chunk_order`): no new in-frame stop on the
    exon's CDS grid; without it (lncRNA exons) any order is allowed.

    Parameters
    ----------
    seq : str or numpy.ndarray
        Exon sequence in transcript sense (no flanks), as a string or int codes ``N/A/C/G/T =
        0..4``.
    k : int
        Block size (1-9 in the manuscript; PD = 4, 5, 7, 8 and PP = 3, 6 enter ``R_PD/PP``).
    replicate : int
        Replicate index ``0 .. n_shuffles - 1``.
    exon_index : int, default 0
        Row of the exon in its cohort table (part of the seed; the manuscript cohorts are
        indexed in manifest order).
    seed : int, default 0
        Run-level seed.
    n_shuffles : int, default 10
        Replicates per ``(exon, k)`` (sets which replicates anchor left / right).
    margin : int, default 3
        Protected exonic bases at each exon end.
    cds_grid0 : int, optional
        Exon-local CDS codon-start residue mod 3 (coding exons): enables the stop-free order.

    Returns
    -------
    str or numpy.ndarray
        The shuffled exon, same type and length as ``seq``.

    Raises
    ------
    ValueError
        If the exon is too short for a span of at least 6 nt.
    """
    as_str = isinstance(seq, str)
    codes = encode(seq) if as_str else np.asarray(seq)
    region = plain_region(len(codes), margin)
    if region.status != "kept":
        raise ValueError(f"exon of {len(codes)} nt is too short for a {margin} nt margin")
    a, b = anchor_split_span(region.region_start, region.region_end, k, replicate, n_shuffles)
    rng = np.random.default_rng(derive_seed(seed, exon_index, k, replicate))
    if cds_grid0 is None:
        out = block_shuffle(codes, a, b, k, rng)
    else:
        grid0 = cds_grid0 % 3
        order, _ = stopfree_chunk_order(codes, [(a, b)], k, grid0, rng)
        out = block_shuffle(codes, a, b, k, None, perm=order)
        assert inframe_stops(out, grid0, region.region_start, region.region_end) == 0
    return decode(out) if as_str else out
