"""Short-range, depth-dependent edge correction for MALDI tissue sections.

WHY THIS EXISTS. On stroke slide SLIDE_A a band of ~16 px (320 um) at the tissue
margin carries a chemical shift — free fatty acids up, NAA normal — that is not
anatomy: it sits a median 260 um inside the true edge yet tracks whatever
boundary currently exists, so it followed the 2026-08-14 wipe's artificial
frontier inward. Left alone it forms its own Leiden clusters; deleted, it takes
map quality and vetted lesion pixels with it (2026-08-19 erosion sweep:
neighbour agreement 67.4% -> 54.7%, 9.7% of the prespec core lost).

WHY NOT JUST REGRESS ON DEPTH. Depth IS anatomy in a coronal section — surface
is cortex, deep is thalamus and white matter. Measured on lesion-free C+D at
depth>=11, 140 of 377 features correlate with depth at |rho|>0.2, up to +0.77.
An unconstrained depth regression would delete the cortical-to-subcortical axis.

THE CONSTRAINT THAT MAKES IT SAFE. The basis is a constant plus DECAYING
exponentials, with time constants of a few pixels. It is arithmetically
incapable of representing a gradient that runs the ~150 px depth of the tissue,
so long-range anatomy passes through untouched; only structure confined to the
first few tens of micrometres can be absorbed and removed. The intercept is
kept — we remove the depth-VARYING part, never the feature's level.
"""
import numpy as np
from scipy.ndimage import distance_transform_cdt


def tissue_depth(coords):
    """City-block (4-neighbour) depth into a point set; 1 = boundary pixel.

    coords : (n, 2) int array of (row, col), the convention used by the
    feature-matrix HDF5 files. Must be the FULL acquired footprint — measuring
    depth after pixels have been dropped returns the distance to the hole left
    behind, not the distance to the tissue edge.
    """
    r = coords[:, 0].astype(np.int64)
    c = coords[:, 1].astype(np.int64)
    r0, c0 = r.min(), c.min()
    ir, ic = r - r0, c - c0
    occ = np.zeros((ir.max() + 3, ic.max() + 3), np.uint8)
    occ[ir + 1, ic + 1] = 1
    d = distance_transform_cdt(occ, metric="taxicab")
    return d[ir + 1, ic + 1].astype(np.int32)


def edge_detrend(X, depth, fit_mask=None, taus=(3.0, 8.0)):
    """Subtract the short-range depth-dependent component of every feature.

    X        : (n_px, n_features) — detrended residuals.
    depth    : (n_px,) city-block depth from tissue_depth().
    fit_mask : bool (n_px,) rows used to FIT. Pass a mask that excludes lesion
               pixels, so lesion chemistry cannot be absorbed into the edge
               model and subtracted away. None = fit on everything.
    taus     : decay constants in pixels. Their span should cover the measured
               band; anything much longer starts competing with anatomy.

    Returns corrected X and the fitted coefficients (n_taus, n_features).
    """
    d = np.asarray(depth, dtype=np.float64)
    decay = np.column_stack([np.exp(-d / t) for t in taus])
    # Long-range terms are in the FIT but are never subtracted. Without them the
    # exponentials soak up part of the anatomical depth gradient and it gets
    # removed with the artefact (verified: edge residual only fell 63%, and the
    # anatomy slope was biased). With them, the decay terms are left to explain
    # only what the smooth trend cannot.
    dn = d / max(d.max(), 1.0)
    B = np.column_stack([np.ones(len(d)), dn, dn ** 2, decay])
    m = np.ones(len(d), bool) if fit_mask is None else np.asarray(fit_mask, bool)
    if m.sum() < 10 * B.shape[1]:
        raise ValueError(f"edge_detrend: only {m.sum()} fit rows for "
                         f"{B.shape[1]} terms — mask is too restrictive")
    coef, *_ = np.linalg.lstsq(B[m], np.asarray(X, np.float64)[m], rcond=None)
    # remove ONLY the decaying terms; coef[0] (the level) is deliberately kept
    return (X - decay @ coef[3:]).astype(X.dtype), coef[3:]
