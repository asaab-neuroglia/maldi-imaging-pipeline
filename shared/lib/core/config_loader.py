"""
Configuration loading and validation for the MALDI extraction pipeline.

Loads extraction_config.yaml and metabolite lists (Excel/CSV).
Validates required keys, path existence, and data consistency.
"""

from pathlib import Path

import yaml
import pandas as pd


# ---------------------------------------------------------------------------
# Project root detection
# ---------------------------------------------------------------------------

def _find_project_root():
    """Walk up from this file to find the project root (contains config/)."""
    path = Path(__file__).resolve()
    for parent in [path] + list(path.parents):
        if (parent / 'config').is_dir() and (parent / 'shared' / 'lib').is_dir():
            return parent
    raise FileNotFoundError(
        "Cannot find project root (directory containing config/ and shared/lib/)"
    )


PROJECT_ROOT = _find_project_root()


# ---------------------------------------------------------------------------
# Extraction config loading
# ---------------------------------------------------------------------------

_REQUIRED_TOP_KEYS = [
    'datasets', 'experiments', 'section_mapping',
    'rotation_angles', 'extraction_defaults', 'adducts',
]

_REQUIRED_DATASET_KEYS = ['experiment', 'section', 'landmark', 'imzml_path']
_REQUIRED_EXTRACTION_KEYS = ['tolerance_ppm', 'signal_method', 'polarity']
_VALID_AGES = {'P5', 'P10', 'P10+13C', 'P21', 'P60', 'matrix'}


def load_extraction_config(config_path=None):
    """Load and validate extraction_config.yaml.

    Parameters
    ----------
    config_path : str or Path or None
        Path to the YAML config file. If None, uses
        PROJECT_ROOT / 'config' / 'extraction_config.yaml'.

    Returns
    -------
    dict
        Validated configuration dictionary.

    Raises
    ------
    FileNotFoundError
        If the config file doesn't exist.
    ValueError
        If required keys are missing or values are invalid.
    """
    if config_path is None:
        config_path = PROJECT_ROOT / 'config' / 'extraction_config.yaml'
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path) as f:
        config = yaml.safe_load(f)

    _validate_extraction_config(config)
    return config


def _validate_extraction_config(config):
    """Check required keys, structure, and cross-references."""
    # Top-level keys
    for key in _REQUIRED_TOP_KEYS:
        if key not in config:
            raise ValueError(f"Missing required top-level key: '{key}'")

    # Datasets
    for name, ds in config['datasets'].items():
        for key in _REQUIRED_DATASET_KEYS:
            if key not in ds:
                raise ValueError(
                    f"Dataset '{name}' missing required key: '{key}'"
                )
        # Check imzML path exists
        imzml = PROJECT_ROOT / ds['imzml_path']
        if not imzml.exists():
            raise FileNotFoundError(
                f"Dataset '{name}': imzML not found at {imzml}"
            )
        # Check companion .ibd file exists
        ibd = imzml.with_suffix('.ibd')
        if not ibd.exists():
            raise FileNotFoundError(
                f"Dataset '{name}': Companion .ibd file not found at {ibd}\n"
                f"imzML files require a binary .ibd companion file with the same name."
            )

    # Extraction defaults
    for key in _REQUIRED_EXTRACTION_KEYS:
        if key not in config['extraction_defaults']:
            raise ValueError(
                f"extraction_defaults missing required key: '{key}'"
            )

    # Section mapping.
    #
    # The "exactly 6 entries, all of them ages" rule is a DEVELOPMENTAL-SERIES rule:
    # those slides carry P5/P10/P10+13C/P21/P60 plus one bare-matrix square. It was
    # applied to every dataset, which made it impossible to register any acquisition
    # with a different layout -- other slides have 1, 4 and 5 sections named by the
    # instrument (A, B_2, ...), not by age. Enforce the age rules where they apply and
    # a structural check everywhere else, rather than blocking the dataset entirely.
    dataset_names = set(config['datasets'].keys())
    for name, mapping in config['section_mapping'].items():
        if name not in dataset_names:
            raise ValueError(
                f"section_mapping references unknown dataset: '{name}'"
            )
        if not mapping:
            raise ValueError(f"section_mapping['{name}'] is empty")
        if len(set(mapping)) != len(mapping):
            raise ValueError(
                f"section_mapping['{name}'] has duplicate section names: {mapping}. "
                f"Names index connected components left-to-right and must be unique."
            )
        if any(not isinstance(s, str) or not s.strip() for s in mapping):
            raise ValueError(
                f"section_mapping['{name}'] contains a blank or non-string entry: {mapping}"
            )
        # A full developmental-series mapping has all 5 ages + matrix.
        # Partial series (e.g. 3 of 5 ages, no matrix) are valid for
        # high-resolution or pilot slides that only acquired a subset.
        if all(s in _VALID_AGES for s in mapping):
            unknown = set(mapping) - _VALID_AGES
            if unknown:
                raise ValueError(
                    f"section_mapping['{name}'] has unknown age labels: {unknown}"
                )

    # Rotation angles: each dataset must have entries for all brain ages
    brain_ages = _VALID_AGES - {'matrix'}
    for name, angles in config['rotation_angles'].items():
        if name not in dataset_names:
            raise ValueError(
                f"rotation_angles references unknown dataset: '{name}'"
            )
        for age in brain_ages:
            if age not in angles:
                raise ValueError(
                    f"rotation_angles['{name}'] missing angle for: '{age}'"
                )

    # Experiments: each must reference a valid dataset
    for exp_name, exp in config['experiments'].items():
        if exp.get('dataset') not in dataset_names:
            raise ValueError(
                f"Experiment '{exp_name}' references unknown dataset: "
                f"'{exp.get('dataset')}'"
            )


# ---------------------------------------------------------------------------
# Config access helpers
# ---------------------------------------------------------------------------

def get_dataset_imzml_path(config, dataset_name):
    """Return the absolute imzML path for a dataset.

    Parameters
    ----------
    config : dict
        Loaded extraction config.
    dataset_name : str
        Dataset key (e.g., 'dataset_a', 'dataset_b').

    Returns
    -------
    Path
        Absolute path to the imzML file.
    """
    return PROJECT_ROOT / config['datasets'][dataset_name]['imzml_path']


def get_section_mapping(config, dataset_name):
    """Return {component_index: age_label} for a dataset.

    Components are 0-indexed (matching scipy.ndimage.label output where
    labels start at 1, so component i has label i+1).

    Parameters
    ----------
    config : dict
        Loaded extraction config.
    dataset_name : str
        Dataset key.

    Returns
    -------
    dict[int, str]
        Maps component index (0-based) to age label string.
    """
    mapping = config['section_mapping'][dataset_name]
    return {i: age for i, age in enumerate(mapping)}


def get_rotation_angles(config, dataset_name):
    """Return {age_label: angle_degrees} for a dataset.

    Parameters
    ----------
    config : dict
        Loaded extraction config.
    dataset_name : str
        Dataset key.

    Returns
    -------
    dict[str, float]
        Maps age label to clockwise rotation in degrees.
    """
    return dict(config['rotation_angles'][dataset_name])


def get_extraction_defaults(config):
    """Return extraction parameters as a dict.

    Returns
    -------
    dict
        Keys: 'tolerance_ppm', 'signal_method', 'polarity'.
    """
    return dict(config['extraction_defaults'])


def get_adduct_shift(config, adduct_name):
    """Return the mass shift for a named adduct.

    Parameters
    ----------
    config : dict
        Loaded extraction config.
    adduct_name : str
        Adduct key in config, e.g. 'deprotonated' or 'chloride'.

    Returns
    -------
    float
        Mass shift to add to neutral monoisotopic mass.
    """
    return config['adducts'][adduct_name]['mass_shift']


# ---------------------------------------------------------------------------
# Metabolite list loading
# ---------------------------------------------------------------------------

def load_metabolite_list(path):
    """Load a metabolite list from Excel (.xlsx) or CSV.

    Expects isoScope-standard format: columns Name, Formula, m/z.
    The m/z column contains neutral monoisotopic masses (not adduct-shifted).
    Additional columns (e.g., RT, Base_Metabolite, Pathway) are preserved
    but not required.

    Parameters
    ----------
    path : str or Path
        Path to the .xlsx or .csv file.

    Returns
    -------
    pd.DataFrame
        DataFrame with at least columns: 'Name', 'Formula', 'neutral_mass'.
        The 'm/z' column is renamed to 'neutral_mass' for clarity.

    Raises
    ------
    FileNotFoundError
        If the file doesn't exist.
    ValueError
        If required columns are missing.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Metabolite list not found: {path}")

    if path.suffix == '.csv':
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path)

    # Normalize column names — handle various m/z column naming conventions:
    # "m/z" (isoScope original), "m_z" (MATLAB readtable), "mz" (pipeline list)
    col_map = {}
    for col in df.columns:
        normalized = col.lower().replace('/', '_').replace(' ', '_')
        if normalized in ('m_z', 'mz', 'neutral_mass'):
            col_map[col] = 'neutral_mass'
    if col_map:
        df = df.rename(columns=col_map)

    # Validate required columns
    required = {'Name', 'Formula', 'neutral_mass'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Metabolite list missing required columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    return df
