"""Matrix-load covariate for scoring candidate matrix ions, built from the slide's bare-matrix square only.

REPORTED COLUMN ONLY (2026-10-25). The matrix-load axis no longer decides QC_06 membership; the family
test in matrix_family_test.py does. The calibration of 2026-10-23 showed why: its Spearman correlations
are bounded by the candidates' detection rates (absent from most tissue pixels), its MIN_POSITIVE of 0.10
was read off one slide, and its references were the lowest-m/z tied candidates. The scores are still
written to qc_matrix_specificity.csv and qc_matrix_family.csv for inspection.

WHY THIS REPLACES NAA
The matrix surveys used to ask whether a candidate ion "tracks NAA" at constant distance from the
section edge, taking NAA as a proxy for tissue state. NAA is itself biology: it changes with genotype
and with lesions, which are exactly the samples these slides carry, so any
NAA-based check is confounded by the effect under study. It was ruled out on 2026-10-22: NAA is never used,
because a matrix background is collected for this purpose.

WHAT IT DOES INSTEAD
The reference is the matrix itself. The ions most enriched in the slide's own bare-matrix square
(ranked by the survey's blank-versus-tissue score) define a matrix-load score per pixel: the mean of
their within-section rank percentiles. A genuine matrix ion follows the local matrix load in every
section once distance from the edge is held constant; an ion that reports tissue state (lesion,
genotype) decouples from it, or follows it with opposite signs in different sections. No tissue ion
enters the test, so it cannot inherit a biological difference between sections.

Leave-one-out: when the candidate is itself a reference ion, its own column is dropped from the score,
so no ion is scored against itself.
"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

N_REF = 5            # reference ions in the matrix-load score
MIN_POSITIVE = 0.10  # a matrix ion must follow the matrix load at least this strongly in EVERY section


def reference_columns(score, n_ref=N_REF):
    """The n_ref + 1 candidate columns most enriched in the blank (one spare for leave-one-out).

    score: pd.Series indexed by pixel-table column name, higher = more blank-specific (inf allowed).
    """
    s = score.replace(np.inf, np.finfo(float).max).sort_values(ascending=False, kind="stable")
    return list(s.index[: n_ref + 1])


def section_ranks(tissue, ref_cols):
    """Within-section rank percentile of each reference column (ties averaged)."""
    return tissue.groupby("region")[ref_cols].rank(pct=True)


def matrix_load(ranks, ref_cols, exclude, n_ref=N_REF):
    """Mean rank percentile over n_ref reference ions, never including `exclude`."""
    use = [c for c in ref_cols if c != exclude][:n_ref]
    return ranks[use].mean(axis=1).to_numpy()


def stratified_spearman(x, y, strata, min_n=200):
    """Mean Spearman(x, y) within strata, weighted by stratum size; nan if no stratum qualifies."""
    tot_w, tot = 0.0, 0.0
    for s in np.unique(strata):
        m = strata == s
        if m.sum() < min_n:
            continue
        xs, ys = x[m], y[m]
        if np.all(xs == xs[0]) or np.all(ys == ys[0]):
            continue
        r, _ = spearmanr(xs, ys)
        if np.isnan(r):
            continue
        tot += r * m.sum()
        tot_w += m.sum()
    return tot / tot_w if tot_w else np.nan


def score_matrix_load(tissue, cand_cols, score, sections):
    """Per-section stratified Spearman of every candidate with the leave-one-out matrix load.

    tissue: pixel table with columns region, dist_bin and the candidate columns (tissue regions only).
    Returns a DataFrame indexed by candidate column with rho_mload_<section>, rho_mload_min,
    rho_mload_sign_flip and mload_pass, plus the reference columns used.
    """
    ref_cols = reference_columns(score)
    ranks = section_ranks(tissue, ref_cols)
    rows = {}
    for c in cand_cols:
        load = matrix_load(ranks, ref_cols, exclude=c)
        rec = {}
        for sec in sections:
            m = (tissue.region == sec).to_numpy()
            rec[f"rho_mload_{sec}"] = round(float(stratified_spearman(
                tissue[c].to_numpy()[m], load[m], tissue.dist_bin.to_numpy()[m])), 3)
        rows[c] = rec
    df = pd.DataFrame.from_dict(rows, orient="index")
    sec_cols = [f"rho_mload_{s}" for s in sections]
    df["rho_mload_min"] = df[sec_cols].min(axis=1).round(3)
    df["rho_mload_sign_flip"] = (df[sec_cols].min(axis=1) < -MIN_POSITIVE) & (df[sec_cols].max(axis=1) > MIN_POSITIVE)
    df["mload_pass"] = (df.rho_mload_min >= MIN_POSITIVE) & ~df.rho_mload_sign_flip
    return df, ref_cols
