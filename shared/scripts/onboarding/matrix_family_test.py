"""QC_06 matrix-family test and matrix mask (revised rule, adopted 2026-10-25).

WHAT THIS DECIDES
The family is the set of ions, taken from the slide's own bare-matrix square, whose votes build the
matrix mask. Membership asks whether an ion belongs to the bare-substrate module: its detections in
the sections fall where the other bare-substrate ions are detected, at the same distance from the
raster edge, more strongly than tissue ions do. Purity (no tissue signal) is NOT tested by that
statistic; the barriers against tissue are the specificity gate and the vote threshold k, which is
set from a fixed deep-tissue flag target T. The specification (2026-10-23), the decisions of 2026-10-25 and the
reference implementation that this module reproduces (variant V1) are internal records of the group.

THE RULE, IN ORDER
  ions        blank candidates (the n most blank-specific 5-ppm bins, 50-ppm de-duplicated, plus m/z
              254.78), 10 'mixed' bins (square/deep 2-20) and 80 'tissue' bins (square/deep < 0.5, no
              inorganic/salt/NEDC assignment): select_ions(). Every number below comes from the +-10 ppm
              pixel table, never from the 5-ppm bins.
  groups      isotope groups: Cl/Br/34S/In/Sn spacings +-1.5 mDa, 13C only between ions with mass
              defect > -0.05; then any matrix_spectrum_annotate.library() envelope overrides (its
              matched members are joined): isotope_groups(), library_override().
  detection   an ion is detected in a pixel of section s above that section's deep-interior (>1000 um)
              99th percentile; square pixels against the deep p99 pooled over the sections acquired in
              the square's own run.
  core        cls blank, spec_px > 20 (min over sections of mean(square)/mean(deep)), sq_det >= 0.5.
  partners    core ions with sq_det >= 0.95.
  controls    cls tissue, in no isotope group holding a blank ion, present in >= 90 % of deep pixels of
              every section, sq_det <= 0.05, window ratio < 0.5, not on config/qc06_control_exclusions.yaml.
  B           per section: Mantel-Haenszel odds ratio of co-detection with each partner outside the
              ion's own group, strata = 100-um raster-edge bands (>= 900 um pooled); median within each
              partner group, then across groups (one vote per group). Fewer than 100 detections in a
              section = untestable there.
  family      core ions testable in every section with B > max(q90 of the testable controls' B, 1.0)
              in every section.
  mask        a family GROUP fires in a pixel when any member is detected; k = the smallest vote count
              whose raw flag rate in deep-interior pixels is <= T in every section (T = 0.5 %); then
              the edge rule (a flagged component is kept only if it reaches within 40 um of the raster
              edge). No isolated-pixel pruning.

PROVISIONAL CONSTANTS (2026-10-25): fixed before a slide is run, never tuned to make a slide
pass, revisited only between slides; every report carries sensitivity rows. matrix load (matrix_load.py)
and the old coherence axis remain reported columns only.
"""
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

PROJECT = Path(__file__).resolve().parents[3]
EXCLUSIONS_YAML = PROJECT / "config" / "qc06_control_exclusions.yaml"

DEEP_UM = 1000.0
STRATUM_UM = 100.0
STRATA_CAP = 9            # bands 0-8 of 100 um, everything >= 900 um pooled into band 9
EDGE_UM = 40.0            # edge rule: component must reach within 2 px of the raster edge
REF_MZ = 254.78           # carried as a control candidate by the survey since 2026-07

# Provisional constants (decision of 2026-10-25; see module docstring).
PROVISIONAL = {
    "spec_px_min": 20.0,          # core: min over sections of mean(square)/mean(deep) must exceed this
    "sq_det_min": 0.5,            # core: detected in at least half of the square's pixels
    "partner_sq_det_min": 0.95,
    "ctrl_sq_det_max": 0.05,
    "ctrl_win_ratio_max": 0.5,
    "ctrl_deep_presence_min": 0.9,
    "min_det": 100,               # detections needed in a section for an ion to be testable there
    "null_quantile": 0.9,
    "b_floor": 1.0,               # independence; not a tuned constant
    "deep_target": 0.005,         # T
    "flag_min_k": 3,
    "flag_min_groups": 8,
    "organic_defect_min": 0.05,   # positive mass defect above this with no envelope: review
}

ISO_SPACINGS = [1.99705, 2 * 1.99705, 3 * 1.99705, 4 * 1.99705,  # 37Cl/35Cl and multiples
                1.99795,                                         # 81Br/79Br
                1.99580,                                         # 34S/32S
                1.99982,                                         # 115In/113In, Sn 118/116
                2.00059]                                         # Sn 120/118
ISO_TOL = 0.0015
C13 = (1.003355, 2.00671)
C13_TOL = 0.001
C13_MIN_DEFECT = -0.05


# --------------------------------------------------------------------------- ion selection
def dedup(mzs, n, ppm=50.0):
    out = []
    for mz in mzs:
        if all(abs(mz - m) / m * 1e6 > ppm for m in out):
            out.append(float(mz))
        if len(out) >= n:
            break
    return out


def select_ions(sq_mean, tis_mean, centres, n_blank=60, n_mixed=10, n_tissue=80, library_mz=None):
    """Blank, mixed and tissue candidates from the per-frame square and deep-interior spectra.

    Identical to the extraction used for the calibration of 2026-10-23,
    so the production pixel table holds the same ions as the calibration table.
    """
    live = sq_mean > 1e-4 * sq_mean.sum()
    eps = np.nanmax(tis_mean[live]) * 1e-6
    ratio = sq_mean / np.maximum(tis_mean, eps)
    order = np.argsort(-ratio[live], kind="stable")
    blank = dedup(np.round(centres[live], 4)[order], n_blank)
    if all(abs(REF_MZ - m) / m * 1e6 > 50.0 for m in blank):
        blank.append(REF_MZ)
    mix = live & (ratio >= 2) & (ratio < 20)
    o = np.argsort(-sq_mean[mix], kind="stable")
    mixed = [m for m in dedup(np.round(centres[mix], 4)[o], 40)
             if all(abs(m - b) / b * 1e6 > 50.0 for b in blank)][:n_mixed]
    tl = (tis_mean > 1e-4 * tis_mean.sum()) & (sq_mean / np.maximum(tis_mean, eps) < 0.5)
    o = np.argsort(-tis_mean[tl], kind="stable")
    inorganic = np.asarray(library_mz if library_mz is not None else [], float)
    tissue = [m for m in dedup(np.round(centres[tl], 4)[o], 200)
              if not len(inorganic) or np.min(np.abs(inorganic - m) / m * 1e6) > 10.0][:n_tissue]
    ions = pd.DataFrame({"mz": blank + mixed + tissue,
                         "cls": ["blank"] * len(blank) + ["mixed"] * len(mixed) + ["tissue"] * len(tissue)})
    return ions.drop_duplicates("mz").sort_values("mz").reset_index(drop=True)


# --------------------------------------------------------------------------- isotope groups
def isotope_groups(mz):
    """Connected components of isotope links (element spacings; 13C only above defect -0.05)."""
    mz = np.asarray(mz, float)
    n = len(mz)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    dfc = mz - np.round(mz)
    for i in range(n):
        for j in range(i + 1, n):
            d = abs(mz[j] - mz[i])
            link = any(abs(d - s) < ISO_TOL for s in ISO_SPACINGS)
            if not link and dfc[i] > C13_MIN_DEFECT and dfc[j] > C13_MIN_DEFECT:
                link = abs(d - C13[0]) < C13_TOL or abs(d - C13[1]) < C13_TOL
            if link:
                parent[find(i)] = find(j)
    return np.array([find(i) for i in range(n)])


def library_override(mz, grp, library, ppm=10.0):
    """Library envelopes whose matched ions the spacing rule put in different groups.

    Returns (groups, conflicts); conflicts lists the envelopes whose matched ions sat in more than one
    spacing group (a disagreement is reported and the library envelope overrides).
    """
    mz = np.asarray(mz, float)
    grp = np.asarray(grp).copy()
    conflicts = []
    for name, pattern in library.items():
        hits = [i for i, m in enumerate(mz)
                if any(abs(m - p) / p * 1e6 < ppm for p, _ in pattern)]
        gs = sorted(set(grp[hits]))
        if len(gs) > 1:
            conflicts.append({"envelope": name, "mz": [round(float(mz[i]), 4) for i in hits],
                              "spacing_groups": [int(g) for g in gs]})
            grp[np.isin(grp, gs)] = gs[0]
    return grp, conflicts


def renumber(grp):
    """Groups numbered 0.. in order of their smallest m/z member (stable across runs)."""
    _, inv = np.unique(grp, return_inverse=True)
    first = {}
    for i, g in enumerate(inv):
        first.setdefault(g, i)
    order = {g: r for r, g in enumerate(sorted(first, key=first.get))}
    return np.array([order[g] for g in inv])


# --------------------------------------------------------------------------- exclusions
def load_exclusions(path=EXCLUSIONS_YAML):
    doc = yaml.safe_load(Path(path).read_text())
    if doc.get("schema_version") != 1:
        raise ValueError(f"{path}: unsupported schema_version")
    vals = [float(v) + float(d) for v in doc["ions"].values() for d in doc["isotopologue_offsets"]]
    return np.array(vals), float(doc["match_ppm"])


def excluded(mz, exclusions):
    vals, ppm = exclusions
    return np.array([bool(np.any(np.abs(m - vals) / vals * 1e6 < ppm)) for m in np.asarray(mz, float)])


# --------------------------------------------------------------------------- statistics
def mh_sums(x, y, strata):
    """Mantel-Haenszel sums R, S for detection x (pixels x p) against detection y (pixels x q)."""
    p, q = x.shape[1], y.shape[1]
    R, S = np.zeros((p, q)), np.zeros((p, q))
    for b in np.unique(strata):
        m = strata == b
        xb, yb = x[m].astype(np.float64), y[m].astype(np.float64)
        n = len(xb)
        a = xb.T @ yb
        nx, ny = xb.sum(0)[:, None], yb.sum(0)[None, :]
        bb, c = nx - a, ny - a
        d = n - nx - ny + a
        R += a * d / n
        S += bb * c / n
    return R, S


def odds_keep_zeros(R, S):
    """R/S with zero cells kept: R = 0 gives 0, S = 0 with R > 0 gives +inf, R = S = 0 is NaN."""
    o = np.full(R.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ok = S > 0
        o[ok] = R[ok] / S[ok]
    o[(S == 0) & (R > 0)] = np.inf
    return o


def b_statistic(X, partners, grp, strata):
    """B (one vote per partner group) and Biso (per isotopologue), per ion, for one section."""
    o = odds_keep_zeros(*mh_sums(X, X[:, partners], strata))
    pg = grp[partners]
    groups = {g: np.flatnonzero(pg == g) for g in np.unique(pg)}
    n = X.shape[1]
    b, biso = np.full(n, np.nan), np.full(n, np.nan)
    for j in range(n):
        gm = []
        for g, idx in groups.items():
            if g == grp[j]:
                continue
            v = o[j, idx]
            if (~np.isnan(v)).any():
                gm.append(np.nanmedian(v))
        if gm:
            b[j] = np.median(gm)
        v = o[j, pg != grp[j]]
        v = v[~np.isnan(v)]
        if len(v):
            biso[j] = np.median(v)
    return b, biso


def neighbour_share(rows, cols, det, deep):
    """Share of an ion's deep detections that have a detected 8-neighbour (report-only screen)."""
    R, Cc = rows - rows.min(), cols - cols.min()
    img = np.zeros((R.max() + 1, Cc.max() + 1), bool)
    img[R[det], Cc[det]] = True
    nb = ndimage.convolve(img.astype(np.int8), np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.int8),
                          mode="constant")
    sel = det & deep
    return float((nb[R[sel], Cc[sel]] > 0).mean()) if sel.any() else np.nan


# --------------------------------------------------------------------------- the family test
class PixelTable:
    """The +-10 ppm pixel table with the derived arrays every step shares."""

    def __init__(self, px, mz):
        self.px = px.reset_index(drop=True)
        self.mz = np.asarray(mz, float)
        self.cols = [f"mz_{m:.4f}" for m in self.mz]
        missing = [c for c in self.cols if c not in self.px.columns]
        if missing:
            raise ValueError(f"pixel table lacks {len(missing)} ion columns, e.g. {missing[:3]}")
        self.V = self.px[self.cols].to_numpy(np.float32)
        self.reg = self.px.region.astype(str).to_numpy()
        self.dist = self.px.dist_um.to_numpy()
        self.sq = self.reg == "matrix"
        if not self.sq.any():
            raise ValueError("pixel table has no 'matrix' (bare-square) pixels; QC_06 needs a blank")
        self.secs = [s for s in dict.fromkeys(self.reg) if s != "matrix"]
        self.deep = (~self.sq) & (self.dist > DEEP_UM)
        sq_run = self.px.run[self.sq].iloc[0]
        self.sq_secs = [s for s in self.secs if (self.px.run[self.reg == s] == sq_run).all()]
        if not self.sq_secs:
            raise ValueError("no tissue section was acquired in the square's run")
        self.thr = {s: np.percentile(self.V[(self.reg == s) & self.deep], 99, axis=0) for s in self.secs}
        self.sq_thr = np.percentile(self.V[self.deep & np.isin(self.reg, self.sq_secs)], 99, axis=0)

    def detections(self, j=None):
        """Boolean detection matrix (pixels x ions, or one column) under the per-section rule."""
        V = self.V if j is None else self.V[:, [j]]
        det = np.zeros(V.shape, bool)
        for s in self.secs:
            m = self.reg == s
            t = self.thr[s] if j is None else self.thr[s][[j]]
            det[m] = V[m] > t
        t = self.sq_thr if j is None else self.sq_thr[[j]]
        det[self.sq] = V[self.sq] > t
        return det


def score_family(pt, ions, library=None, exclusions=None, const=PROVISIONAL, strata_cap=STRATA_CAP,
                 null_quantile=None, spec_min=None, with_screens=True, library_join=False):
    """Score every ion and decide the family. Returns (ions table, summary dict).

    library: matrix_spectrum_annotate.library(); its envelopes are checked against the spacing groups and
    every disagreement is reported. They are NOT joined by default (library_join=False): the library
    matches envelope members by mass alone, so minor tin isotopologues (115Sn, 0.34 %) put [SnCl3]- on
    the [InCl3]- peaks and a join would merge the two envelopes that the spacing rule separates on
    purpose (checked on two slides).
    """
    q = const["null_quantile"] if null_quantile is None else null_quantile
    spec_min = const["spec_px_min"] if spec_min is None else spec_min
    exclusions = exclusions if exclusions is not None else load_exclusions()
    V, reg, deep, sq, secs, mz = pt.V, pt.reg, pt.deep, pt.sq, pt.secs, pt.mz
    out = ions[["mz", "cls"] + [c for c in ("square_per_frame", "deep_per_frame", "ratio")
                                 if c in ions.columns]].copy().reset_index(drop=True)
    if not np.allclose(out.mz.to_numpy(), mz):
        raise ValueError("ions table and pixel table disagree on the ion list")
    grp = isotope_groups(mz)
    conflicts = []
    if library is not None:
        joined, conflicts = library_override(mz, grp, library)
        if library_join:
            grp = joined
    grp = renumber(grp)
    out["grp"] = grp
    out["defect"] = (mz - np.round(mz)).round(4)

    det = pt.detections()
    sq_mean = V[sq].mean(0)
    out["sq_det"] = det[sq].mean(0).round(4)
    specs, dpres = [], {}
    for s in secs:
        m = reg == s
        dm = m & deep
        dmean = V[dm].mean(0)
        with np.errstate(divide="ignore", invalid="ignore"):
            specs.append(np.where(dmean > 0, sq_mean / dmean, np.inf))
        dpres[s] = (V[dm] > 0).mean(0)
        out[f"n_det_{s}"] = det[m].sum(0)
        out[f"deep_p99_{s}"] = pt.thr[s].round(1)
        out[f"deep_fdr_{s}"] = det[dm].mean(0).round(4)
    out["square_p99_threshold"] = pt.sq_thr.round(1)
    p99 = np.array([pt.thr[s] for s in secs])
    with np.errstate(divide="ignore", invalid="ignore"):
        out["deep_p99_spread"] = np.where(p99.min(0) > 0, p99.max(0) / p99.min(0), np.nan).round(3)
        out["win_ratio"] = (sq_mean / V[deep].mean(0)).round(3)
    out["spec_px"] = np.min(specs, axis=0).round(2)

    blank_grps = set(grp[out.cls.to_numpy() == "blank"])
    excl = excluded(mz, exclusions)
    core = ((out.cls == "blank") & (out.spec_px > spec_min) & (out.sq_det >= const["sq_det_min"])).to_numpy()
    partners = np.flatnonzero(core & (out.sq_det >= const["partner_sq_det_min"]).to_numpy())
    if len(partners) == 0:
        raise ValueError("no partner ions (core ions detected in >= 95 % of the square)")
    ctrl = ((out.cls == "tissue").to_numpy() & ~np.isin(grp, list(blank_grps)) & ~excl
            & (out.sq_det <= const["ctrl_sq_det_max"]).to_numpy()
            & (out.win_ratio < const["ctrl_win_ratio_max"]).to_numpy()
            & np.all([dpres[s] >= const["ctrl_deep_presence_min"] for s in secs], axis=0))
    out["core"], out["control"], out["excluded_control_list"] = core, ctrl, excl
    out["partner"] = False
    out.loc[partners, "partner"] = True

    for s in secs:
        m = reg == s
        strata = np.minimum((pt.dist[m] // STRATUM_UM).astype(int), strata_cap)
        b, biso = b_statistic(det[m], partners, grp, strata)
        lowdet = det[m].sum(0) < const["min_det"]
        b[lowdet], biso[lowdet] = np.nan, np.nan
        out[f"B_{s}"] = np.round(b, 3)
        out[f"Biso_{s}"] = np.round(biso, 3)
        if with_screens:
            g = pt.px[m]
            dv = pt.dist[m] > DEEP_UM
            out[f"nb_{s}"] = np.round([neighbour_share(g.row.to_numpy(), g.col.to_numpy(), det[m][:, j], dv)
                                       for j in range(len(mz))], 3)
            r = det[m & deep].mean(0)
            out[f"nbexp_{s}"] = np.round(1 - (1 - r) ** 8, 3)

    testable = np.all([out[f"n_det_{s}"].to_numpy() >= const["min_det"] for s in secs], axis=0)
    out["testable"] = testable
    summary = {"sections": secs, "square_run_sections": pt.sq_secs, "n_ions": int(len(mz)),
               "n_core": int(core.sum()), "n_partners": int(len(partners)),
               "n_partner_groups": int(len(set(grp[partners]))), "n_controls": int(ctrl.sum()),
               "library_group_conflicts": conflicts, "null_quantile": q, "spec_px_min": spec_min}
    if ctrl.sum() == 0:
        raise ValueError("no eligible negative controls; the null cannot be set")
    nulls, setter, floor_bound = {}, {}, {}
    fam = core & testable
    for s in secs:
        cv = out.loc[ctrl, f"B_{s}"]
        cv = cv[np.isfinite(cv) & (out.loc[ctrl, f"n_det_{s}"] >= const["min_det"])]
        if not len(cv):
            raise ValueError(f"section {s}: no testable control")
        nulls[s] = float(np.quantile(cv, q))
        setter[s] = float(out.mz[cv.idxmax()])
        floor_bound[s] = nulls[s] < const["b_floor"]
        cut = max(nulls[s], const["b_floor"])
        out[f"null_{s}"] = round(nulls[s], 3)
        with np.errstate(invalid="ignore"):
            out[f"margin_{s}"] = (out[f"B_{s}"] / cut).round(3)
        fam &= (out[f"B_{s}"] > cut).to_numpy()
    out["family"] = fam
    out["matrix_specific"] = fam          # alias kept for the readers of qc_matrix_specificity.csv
    out["organic_defect_flag"] = (fam & (out.defect.to_numpy() > const["organic_defect_min"])
                                  & (pd.Series(grp).map(pd.Series(grp).value_counts()).to_numpy() == 1))
    summary.update({"family_n": int(fam.sum()), "family_groups": int(len(set(grp[fam]))),
                    "nulls": {k: round(v, 3) for k, v in nulls.items()}, "top_control": setter,
                    "b_floor_bound": floor_bound})
    # false-inclusion probe: mixed and non-control tissue ions scored without the specificity gate
    probe = ((out.cls != "blank") & ~out.control).to_numpy() & testable
    for s in secs:
        probe &= (out[f"B_{s}"] > max(nulls[s], const["b_floor"])).to_numpy()
    out["probe_would_pass"] = probe
    summary["probe_n_pass"] = int(probe.sum())
    return out, summary


def leave_one_control_out(out, secs, const=PROVISIONAL):
    """Family size range when each control in turn is dropped from the null (criterion A6)."""
    ctrl = np.flatnonzero(out.control.to_numpy())
    sizes = []
    for c in ctrl:
        ok = out.core.to_numpy() & out.testable.to_numpy()
        for s in secs:
            cv = out.loc[out.control, f"B_{s}"].drop(index=c)
            cv = cv[np.isfinite(cv) & (out.loc[cv.index, f"n_det_{s}"] >= const["min_det"])]
            ok &= (out[f"B_{s}"] > max(np.quantile(cv, const["null_quantile"]), const["b_floor"])).to_numpy()
        sizes.append(int(ok.sum()))
    return (min(sizes), max(sizes)) if sizes else (None, None)


# --------------------------------------------------------------------------- the mask
def edge_rule(px, flag, edge_um=EDGE_UM):
    """Keep a flagged tissue pixel only if its 8-connected flagged component reaches the raster edge."""
    kept = flag.copy()
    reg = px.region.astype(str).to_numpy()
    for r in dict.fromkeys(reg):
        if r == "matrix":
            continue
        idx = np.flatnonzero(reg == r)
        g = px.iloc[idx]
        R = g.row.to_numpy() - g.row.min()
        C = g.col.to_numpy() - g.col.min()
        img = np.zeros((R.max() + 1, C.max() + 1), bool)
        img[R[flag[idx]], C[flag[idx]]] = True
        lab, _ = ndimage.label(img, structure=np.ones((3, 3), int))
        near = flag[idx] & (g.dist_um.to_numpy() <= edge_um)
        el = np.unique(lab[R[near], C[near]])
        kept[idx] = flag[idx] & np.isin(lab[R, C], el[el > 0])
    return kept


def vote_counts(pt, members, grp, votes="group"):
    """Per-pixel number of firing groups (or isotopologues) among the members."""
    det = pt.detections()[:, members]
    if votes == "isotopologue":
        return det.sum(1).astype(np.int16), len(members)
    g = np.asarray(grp)[members]
    G = sorted(set(g))
    cnt = np.zeros(len(pt.px), np.int16)
    for x in G:
        cnt += det[:, g == x].any(1)
    return cnt, len(G)


def k_from_target(pt, cnt, n_votes, target):
    """Smallest k whose raw deep-interior flag rate is <= target in every section."""
    for k in range(1, n_votes + 1):
        worst = max(((cnt >= k) & pt.deep & (pt.reg == s)).sum() / max((pt.deep & (pt.reg == s)).sum(), 1)
                    for s in pt.secs)
        if worst <= target:
            return k
    return None


def build_mask(pt, fam_table, deep_target=PROVISIONAL["deep_target"], votes="group", k=None,
               exclude_mz=None):
    """Matrix mask from the family table. Returns a dict with flag, raw flag, counts and the rule."""
    fam = fam_table.family.to_numpy().copy()
    drop = set(round(float(m), 4) for m in (exclude_mz or []))
    if drop:
        fam &= ~fam_table.mz.round(4).isin(drop).to_numpy()
    members = np.flatnonzero(fam)
    if not len(members):
        raise ValueError("empty family: no mask can be built")
    cnt, n_votes = vote_counts(pt, members, fam_table.grp.to_numpy(), votes)
    k_given = k is not None
    if k is None:
        k = k_from_target(pt, cnt, n_votes, deep_target)
        if k is None:
            raise ValueError(f"no k meets the deep target {deep_target}")
    raw = cnt >= k
    flag = edge_rule(pt.px, raw)
    rates = {s: float((raw & pt.deep & (pt.reg == s)).sum() / max((pt.deep & (pt.reg == s)).sum(), 1))
             for s in pt.secs}
    return {"flag": flag, "raw": raw, "counts": cnt, "k": int(k), "k_given": k_given,
            "n_votes": int(n_votes), "votes": votes, "members": members,
            "raw_deep_rate": rates, "excluded_mz": sorted(drop)}


# --------------------------------------------------------------------------- reporting
def tissue_score(pt, ctrl):
    """Median over all eligible controls of intensity / that control's deep median (multi-ion proxy)."""
    V = pt.V[:, ctrl]
    ts = np.full(len(pt.px), np.nan)
    for s in pt.secs:
        m = pt.reg == s
        med = np.median(V[m & pt.deep], axis=0)
        ts[m] = np.median(V[m] / np.maximum(med, 1e-9), axis=1)
    med = np.median(V[pt.deep], axis=0)
    ts[pt.sq] = np.median(V[pt.sq] / np.maximum(med, 1e-9), axis=1)
    return ts


def mask_metrics(pt, mask, ts, lesion=None):
    """Per-section rows of the mask metrics for one mask."""
    flag, raw, d, reg = mask["flag"], mask["raw"], pt.dist, pt.reg
    rows = []
    for s in pt.secs + ["matrix"]:
        m = reg == s
        r = {"section": s, "frac_flag": round(float(flag[m].mean()), 4)}
        if s != "matrix":
            tl = m & (ts >= 0.5)
            r.update(band40=round(float(flag[m & (d <= 40)].mean()), 4),
                     raw_deep=round(float(raw[m & pt.deep].mean()), 5),
                     final_deep_px=int((flag & m & pt.deep).sum()),
                     max_depth_um=float(d[m & flag].max()) if (m & flag).any() else 0.0,
                     tislike_flag_gt200_pct=round(100 * float((flag & tl & (d > 200)).sum()) / max(int(tl.sum()), 1), 3),
                     substrate_sens=(round(float(flag[m & (ts < 0.1)].mean()), 4)
                                     if (m & (ts < 0.1)).any() else np.nan))
            for half, sel in (("left", pt.px.col.to_numpy() <= np.median(pt.px.col.to_numpy()[m])),
                              ("right", pt.px.col.to_numpy() > np.median(pt.px.col.to_numpy()[m]))):
                hm = m & sel & flag
                r[f"max_depth_um_{half}"] = float(d[hm].max()) if hm.any() else 0.0
            if lesion is not None and (lesion & m).sum() >= 1000:
                a = m & lesion & (d > 200)
                b = m & ~lesion & (d > 200) & (ts >= 0.5)
                r.update(lesion_px=int(a.sum()), lesion_flag=round(float(flag[a].mean()), 4),
                         nonlesion_flag=round(float(flag[b].mean()), 4))
        rows.append(r)
    return pd.DataFrame(rows)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def code_version():
    try:
        head = subprocess.run(["git", "-C", str(PROJECT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        head = None
    return {"git_head": head, "matrix_family_test_sha256": sha256_file(__file__)}


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
