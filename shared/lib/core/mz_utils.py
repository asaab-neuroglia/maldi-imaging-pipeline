"""
Pure m/z math functions for MALDI imaging extraction.

All constants and formulas match isoScope (Mzpk.m, ms2sig.m, formula2mass.m).
No I/O, no config loading, no side effects.
"""

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pandas as pd

# ---------------------------------------------------------------------------
# Physical constants — match isoScope source exactly
# ---------------------------------------------------------------------------

# Isotope mass shifts (Mzpk.m line 10)
MASS_13C_SHIFT = 1.00335    # 13C - 12C
MASS_15N_SHIFT = 0.997      # 15N - 14N (future use)
MASS_2H_SHIFT = 1.00628     # 2H - 1H (future use)

# Ionic masses for adduct calculation (extractCuratedMetabolites.m lines 151-163)
# These are ionic masses (proton = no electron, Cl- = atom + electron).
# NOT the same as atomic masses used in formula mass calculation.
PROTON_MASS = 1.007276      # H+ (used for [M-H]- adduct)
CL_ADDUCT_MASS = 34.969402  # Cl- (used for [M+Cl]- adduct)

# Adduct mass shifts (net change to neutral monoisotopic mass)
ADDUCT_SHIFTS = {
    '[M-H]-': -PROTON_MASS,       # -1.007276
    '[M+Cl]-': CL_ADDUCT_MASS,    # +34.969402
}


# ---------------------------------------------------------------------------
# PPM functions
# ---------------------------------------------------------------------------

def ppm_window(mz, tolerance_ppm):
    """Compute symmetric m/z search window from PPM tolerance.

    Matches isoScope Mzpk.range_ (Mzpk.m lines 99-101):
        range_ = mz * [1 - ppm*1e-6, 1 + ppm*1e-6]

    Parameters
    ----------
    mz : float
        Target m/z value.
    tolerance_ppm : float
        Tolerance in parts per million.

    Returns
    -------
    tuple[float, float]
        (mz_low, mz_high) defining the search window.
    """
    delta = mz * tolerance_ppm * 1e-6
    return (mz - delta, mz + delta)


def ppm_error(mz_observed, mz_theoretical):
    """Compute mass error in PPM between observed and theoretical m/z.

    Matches isoScope ms2sig.m line 15:
        ppm = (mass_array(index) - mean(mz_range)) / mean(mz_range) * 1e6

    Parameters
    ----------
    mz_observed : float
        Observed m/z from spectrum.
    mz_theoretical : float
        Theoretical target m/z.

    Returns
    -------
    float
        Error in parts per million. Positive = observed is heavier.
    """
    return (mz_observed - mz_theoretical) / mz_theoretical * 1e6


# ---------------------------------------------------------------------------
# Adduct m/z calculation
# ---------------------------------------------------------------------------

def neutral_to_adduct_mz(neutral_mass, adduct_shift):
    """Compute observed m/z from neutral monoisotopic mass and adduct shift.

    Matches isoScope Mzpk.mz_ for singly-charged ions (|z|=1):
        mz_ = neutral_mass + adduct_diff

    The metabolite lists (listSS.xlsx etc.) store neutral monoisotopic masses.
    isoScope applies the adduct shift at extraction time, not in the list.

    Parameters
    ----------
    neutral_mass : float
        Neutral monoisotopic mass (from metabolite list "m/z" column).
    adduct_shift : float
        Mass shift for the adduct. Use ADDUCT_SHIFTS['[M-H]-'] or
        ADDUCT_SHIFTS['[M+Cl]-'], or pass a custom value.

    Returns
    -------
    float
        Observed m/z for the adducted ion.
    """
    return neutral_mass + adduct_shift


# ---------------------------------------------------------------------------
# Isotopologue m/z calculation
# ---------------------------------------------------------------------------

def isotopologue_mzs(base_mz, n_carbons, max_label=None,
                     iso_shift=MASS_13C_SHIFT):
    """Compute m/z values for isotopologue series M+0, M+1, ..., M+n.

    Matches isoScope Mzpk.mz_ with M=0..maxM (Mzpk.m lines 54-64):
        mz_isotopologue = mz_M0 + isoMass * M

    Parameters
    ----------
    base_mz : float
        M+0 observed m/z (already adduct-shifted).
    n_carbons : int
        Number of carbon atoms in the molecule (from formula parsing).
        Caps the maximum isotopologue number.
    max_label : int or None
        Maximum number of labeled atoms to include. If None, uses n_carbons.
        Capped at n_carbons regardless.
    iso_shift : float
        Mass shift per labeled atom. Default: MASS_13C_SHIFT (1.00335).

    Returns
    -------
    list[float]
        m/z values for M+0 through M+max_label.
    """
    if max_label is None:
        max_label = n_carbons
    max_label = min(max_label, n_carbons)
    return [base_mz + i * iso_shift for i in range(max_label + 1)]


# ---------------------------------------------------------------------------
# Molecular formula parsing
# ---------------------------------------------------------------------------

# Regex: uppercase letter optionally followed by lowercase, then optional digits
_ELEMENT_PATTERN = re.compile(r'([A-Z][a-z]?)(\d*)')


def parse_molecular_formula(formula):
    """Parse a molecular formula string into element counts.

    Handles standard Hill notation: C6H12O6, C3H4O3, C21H29N7O14P2, etc.
    Multi-digit subscripts and two-letter element symbols (Cl, Na, etc.)
    are supported. Parenthesized sub-formulas are NOT supported (none
    appear in the metabolite lists).

    Parameters
    ----------
    formula : str
        Molecular formula, e.g. "C6H12O6".

    Returns
    -------
    dict[str, int]
        Element symbol -> count. E.g. {"C": 6, "H": 12, "O": 6}.
    """
    counts = {}
    for match in _ELEMENT_PATTERN.finditer(formula):
        element = match.group(1)
        if not element:
            continue
        count = int(match.group(2)) if match.group(2) else 1
        counts[element] = counts.get(element, 0) + count
    return counts


# ---------------------------------------------------------------------------
# Target list construction
# ---------------------------------------------------------------------------

def build_target_list(metabolite_df: "pd.DataFrame") -> list[dict]:
    """Build sorted list of extraction targets from metabolite DataFrame.

    Returns list of dicts sorted by deprotonated m/z (ascending).
    Each entry has: name, formula, neutral_mass, deprot_mz, chlor_mz, and
    (when present in the list) optional provenance: source, ms_fdr, ms_msm, n_isobars.
    """
    targets = []
    for _, row in metabolite_df.iterrows():
        neutral = float(row['neutral_mass'])
        targets.append({
            'name': str(row['Name']),
            'formula': str(row.get('Formula', '')),
            'neutral_mass': neutral,
            'deprot_mz': neutral_to_adduct_mz(neutral, ADDUCT_SHIFTS['[M-H]-']),
            'chlor_mz': neutral_to_adduct_mz(neutral, ADDUCT_SHIFTS['[M+Cl]-']),
            # Optional provenance/confidence (e.g. METASPACE additions); absent for
            # curated rows -> None, filtered out when the manifest entry is built.
            'source': row.get('Source'),
            'ms_fdr': row.get('ms_fdr'),
            'ms_msm': row.get('ms_msm'),
            'n_isobars': row.get('n_isobars'),
        })
    targets.sort(key=lambda t: t['deprot_mz'])
    return targets
