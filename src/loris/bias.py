"""Shuffle-based reading frame bias score R_PD/PP (manuscript Methods, "Reading frame bias analysis").

For one model, the shuffle test gives per exon, splice site (donor / acceptor), block size k and
replicate the shuffled-minus-reference probability change ΔP at the annotated site. Then

    m(e, s, k) = mean over replicates of |ΔP|
    R_PD/PP    = mean_{e, s} mean_{k in PD} m(e, s, k) / mean_{e, s} mean_{k in PP} m(e, s, k)

with periodicity-disrupting PD = k 4, 5, 7, 8 and periodicity-preserving PP = k 3, 6; every exon,
site and k has equal weight. Reading frame bias = log2 R_PD/PP. The 95 % CI is an exon-cluster
bootstrap (2,000 draws, seed 0, over the sorted exon ids; both sites of an exon move together),
so models scored on the same exons share their draws and their differences are paired.

Same numbers as the analysis code: ``analyze_shuffle.rf_ratio`` (shuffle skill) and the figures'
``fig2_shuffle_bias/compute_shuffle_bias.py`` (score ``RF_ge4``, stat ``mean``).

Base vs fine-tuned model (:func:`rpdpp_paired`): ΔR = R_ft − R_base, with the 95 % CI of the
draw-wise difference over the same exon draws applied to both arms and the two-sided bootstrap
p = 2 min(P(d <= 0), P(d >= 0)), floored at 1 / n_boot (the figures'
``fig2_shuffle_bias/summarize_shuffle_bias.py``, ``pairs.tsv``).

Author: Ken Chen (chenkenbio@gmail.com)
"""

from __future__ import annotations

import numpy as np
import polars as pl

#: periodicity-disrupting / -preserving block sizes of R_PD/PP
PD_K: tuple[int, ...] = (4, 5, 7, 8)
PP_K: tuple[int, ...] = (3, 6)
N_BOOT = 2000
BOOT_SEED = 0
SITES = ("donor", "acceptor")


def shuffle_deltas(scores: pl.DataFrame) -> pl.DataFrame:
    """Shuffle-test scores (one model) -> long table of ΔP per exon, site, k and replicate.

    Parameters
    ----------
    scores : polars.DataFrame
        Output rows of the shuffle scorer for one model (one handle; one member or the
        ensemble mean): ``exon_id``, ``mode`` (``"original"`` or ``"k<k>"``) or an integer
        ``k`` (``loris shuffle-test`` output), ``replicate``, ``donor_score``,
        ``acceptor_score``, ``orig_donor_score``, ``orig_acceptor_score``.

    Returns
    -------
    polars.DataFrame
        ``exon_id, site, k, replicate, delta`` (``delta`` = shuffled - reference P).
    """
    if "k" in scores.columns:
        shuf = scores
    else:
        shuf = scores.filter(pl.col("mode") != "original").with_columns(
            pl.col("mode").str.strip_prefix("k").cast(pl.Int64).alias("k"))
    return pl.concat([
        shuf.select("exon_id", pl.lit(site).alias("site"), "k", "replicate",
                    (pl.col(f"{site}_score") - pl.col(f"orig_{site}_score")).alias("delta"))
        for site in SITES
    ])


def shuffle_magnitudes(deltas: pl.DataFrame) -> pl.DataFrame:
    """Per exon, site and k: ``m`` = mean |ΔP| over the replicates.

    Parameters
    ----------
    deltas : polars.DataFrame
        ``exon_id, site, k, delta`` (e.g. from :func:`shuffle_deltas`).

    Returns
    -------
    polars.DataFrame
        ``exon_id, site, k, m``, sorted.
    """
    return (deltas.group_by("exon_id", "site", "k")
            .agg(pl.col("delta").abs().mean().alias("m"))
            .sort("exon_id", "site", "k"))


def _class_means(deltas: pl.DataFrame, pd_k: tuple[int, ...], pp_k: tuple[int, ...]
                 ) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Sorted exon ids and the per exon x site PD / PP mean magnitudes, each ``(n, 2)``."""
    m = shuffle_magnitudes(deltas.filter(pl.col("k").is_in(pd_k + pp_k)))
    wide = (m.with_columns(pl.format("{}_{}", "k", "site").alias("key"))
            .pivot(on="key", index="exon_id", values="m").sort("exon_id"))
    cols = {k: [f"{k}_{s}" for s in SITES] for k in pd_k + pp_k}
    missing = [c for cc in cols.values() for c in cc if c not in wide.columns]
    if missing or wide.select(sum(cols.values(), [])).null_count().sum_horizontal().item():
        raise ValueError(f"every exon needs every k at both sites (missing {missing or 'values'})")
    m_pd = np.mean([wide.select(cols[k]).to_numpy() for k in pd_k], axis=0)
    m_pp = np.mean([wide.select(cols[k]).to_numpy() for k in pp_k], axis=0)
    return wide["exon_id"].to_list(), m_pd, m_pp


def rpdpp(
    deltas: pl.DataFrame,
    pd_k: tuple[int, ...] = PD_K,
    pp_k: tuple[int, ...] = PP_K,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> pl.DataFrame:
    """Reading frame bias score R_PD/PP of one model, with a 95 % exon-bootstrap CI.

    Parameters
    ----------
    deltas : polars.DataFrame
        ``exon_id, site, k, delta`` for one model (:func:`shuffle_deltas`); every exon must have
        every k of ``pd_k + pp_k`` at both sites.
    pd_k, pp_k : tuple of int
        Periodicity-disrupting / -preserving block sizes (default 4, 5, 7, 8 / 3, 6).
    n_boot : int, default 2000
        Bootstrap draws.
    seed : int, default 0
        Bootstrap seed (``numpy.random.default_rng(seed).integers(0, n, (n_boot, n))``).

    Returns
    -------
    polars.DataFrame
        Three rows, ``site`` = ``both`` (donor and acceptor pooled, the manuscript's score),
        ``donor``, ``acceptor``; columns ``site, R, R_lo, R_hi, log2R, log2R_lo, log2R_hi,
        m_pd, m_pp, n_exon, n_obs, n_boot``.
    """
    _, m_pd, m_pp = _class_means(deltas, tuple(pd_k), tuple(pp_k))
    n = m_pd.shape[0]
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    rows = []
    for site, sl in (("both", slice(None)), ("donor", slice(0, 1)), ("acceptor", slice(1, 2))):
        a, b = m_pd[:, sl], m_pp[:, sl]
        boot = a[idx].reshape(n_boot, -1).mean(axis=1) / b[idx].reshape(n_boot, -1).mean(axis=1)
        r = float(a.mean() / b.mean())
        lo, hi = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
        rows.append({"site": site, "R": r, "R_lo": lo, "R_hi": hi, "log2R": float(np.log2(r)),
                     "log2R_lo": float(np.log2(lo)), "log2R_hi": float(np.log2(hi)),
                     "m_pd": float(a.mean()), "m_pp": float(b.mean()), "n_exon": n,
                     "n_obs": int(a.size), "n_boot": n_boot})
    return pl.DataFrame(rows)


def _boot_ratios(m_pd: np.ndarray, m_pp: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """R over exon resamples ``idx`` (``n_boot x n``); both sites of an exon move together."""
    n_boot = idx.shape[0]
    return m_pd[idx].reshape(n_boot, -1).mean(axis=1) / m_pp[idx].reshape(n_boot, -1).mean(axis=1)


def rpdpp_paired(
    base: pl.DataFrame,
    ft: pl.DataFrame,
    pd_k: tuple[int, ...] = PD_K,
    pp_k: tuple[int, ...] = PP_K,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> pl.DataFrame:
    """Paired R_PD/PP change of a fine-tuned model over its base, with a paired exon bootstrap.

    Parameters
    ----------
    base, ft : polars.DataFrame
        ``exon_id, site, k, delta`` of the base and the fine-tuned model
        (:func:`shuffle_deltas`), on the same exons.
    pd_k, pp_k : tuple of int
        Periodicity-disrupting / -preserving block sizes.
    n_boot : int, default 2000
        Bootstrap draws (the same exon draws for both arms).
    seed : int, default 0
        Bootstrap seed (the draws of :func:`rpdpp`).

    Returns
    -------
    polars.DataFrame
        Rows ``site`` = ``both``, ``donor``, ``acceptor``; columns ``site, R_base, R_ft, dR,
        dR_lo, dR_hi, p_boot, n_exon, n_boot`` (``dR = R_ft - R_base``).
    """
    exons_b, pd_b, pp_b = _class_means(base, tuple(pd_k), tuple(pp_k))
    exons_f, pd_f, pp_f = _class_means(ft, tuple(pd_k), tuple(pp_k))
    if exons_b != exons_f:
        raise ValueError("base and fine-tuned scores cover different exons")
    n = len(exons_b)
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    rows = []
    for site, sl in (("both", slice(None)), ("donor", slice(0, 1)), ("acceptor", slice(1, 2))):
        r_b = float(pd_b[:, sl].mean() / pp_b[:, sl].mean())
        r_f = float(pd_f[:, sl].mean() / pp_f[:, sl].mean())
        d = _boot_ratios(pd_f[:, sl], pp_f[:, sl], idx) - _boot_ratios(pd_b[:, sl], pp_b[:, sl], idx)
        lo, hi = (float(v) for v in np.percentile(d, [2.5, 97.5]))
        p = max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / n_boot)
        rows.append({"site": site, "R_base": r_b, "R_ft": r_f, "dR": r_f - r_b, "dR_lo": lo,
                     "dR_hi": hi, "p_boot": float(p), "n_exon": n, "n_boot": n_boot})
    return pl.DataFrame(rows)
