"""Shared per-zone ion-image statistics for NEDC matrix-contamination analysis.

Extracted (2026-06-15) from two byte-divergent but functionally identical copies in
earlier classification scripts, so the two cannot silently drift. Output is identical
to both prior copies (verified by an equivalence test at extraction time).
"""
import numpy as np


def compute_zone_stats(images, tissue_mask, border_mask, matrix_mask):
    """Compute per-zone statistics for a batch of ion images.

    Parameters
    ----------
    images : np.ndarray, shape (n_targets, height, width)
    tissue_mask, border_mask, matrix_mask : np.ndarray, shape (height, width), bool

    Returns
    -------
    list of dicts with zone stats for each target
    """
    results = []
    for i in range(images.shape[0]):
        img = images[i]

        stats = {}
        for zone_name, mask in [('tissue', tissue_mask),
                                 ('border', border_mask),
                                 ('matrix_sq', matrix_mask)]:
            vals = img[mask]
            acquired = ~np.isnan(vals)
            has_signal = acquired & (vals > 0)

            n_acquired = int(acquired.sum())
            n_signal = int(has_signal.sum())

            stats[f'{zone_name}_n_pixels'] = n_acquired
            stats[f'{zone_name}_n_signal'] = n_signal
            stats[f'{zone_name}_prevalence'] = n_signal / n_acquired if n_acquired > 0 else 0.0
            stats[f'{zone_name}_mean'] = float(np.mean(vals[has_signal])) if n_signal > 0 else 0.0
            stats[f'{zone_name}_median'] = float(np.median(vals[has_signal])) if n_signal > 0 else 0.0
            stats[f'{zone_name}_max'] = float(np.max(vals[has_signal])) if n_signal > 0 else 0.0

        # Enrichment ratios (scale-invariant)
        if stats['tissue_mean'] > 0:
            stats['border_tissue_ratio'] = stats['border_mean'] / stats['tissue_mean']
            stats['matrix_sq_tissue_ratio'] = stats['matrix_sq_mean'] / stats['tissue_mean']
        else:
            stats['border_tissue_ratio'] = np.inf if stats['border_mean'] > 0 else 0.0
            stats['matrix_sq_tissue_ratio'] = np.inf if stats['matrix_sq_mean'] > 0 else 0.0

        results.append(stats)

    return results
