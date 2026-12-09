"""
pyimzML wrapper with coordinate caching, acquisition mask, and section detection.

Loads an imzML file once and provides:
- Coordinate arrays and acquisition mask (boolean 2D)
- Connected component detection → section identification via config mapping
- Bounding boxes and masks per section
- Metadata (pixel size, grid dimensions)
- Parser access for spectrum retrieval

All downstream modules (ion_image, image_utils, pipeline) use this as
their entry point for imzML data.
"""

import warnings

import numpy as np
from scipy import ndimage

# Suppress pyimzml ontology warning about "pixel size x" vs "pixel size (x)"
# — cosmetic accession mismatch, auto-corrected by pyimzml. (Corrected 2026-07-31:
# this said "in SCiLS-exported imzML files"; our files are written by pyimzml itself.)
with warnings.catch_warnings():
    warnings.filterwarnings("ignore", message="Accession IMS:100004[67]")
    from pyimzml.ImzMLParser import ImzMLParser


class ImzMLDataset:
    """Wrapper around a single imzML dataset with section detection.

    Parameters
    ----------
    imzml_path : str or Path
        Path to the .imzML file.
    section_mapping : list[str]
        Age labels for each connected component, ordered left-to-right
        by centroid x-coordinate. Must have exactly as many entries as
        there are connected components in the acquisition mask.
        Example: ['P5', 'P10', 'P10+13C', 'P21', 'matrix', 'P60']

    Attributes
    ----------
    parser : ImzMLParser
        The underlying pyimzML parser (use for getspectrum calls).
    coordinates : list[tuple]
        Raw coordinate list from pyimzML.
    n_pixels : int
        Number of acquired pixels (spectra).
    width : int
        Grid width (max x coordinate).
    height : int
        Grid height (max y coordinate).
    xs : np.ndarray
        X coordinates of all acquired pixels (1-based).
    ys : np.ndarray
        Y coordinates of all acquired pixels (1-based).
    pixel_size_um : float
        Pixel size in micrometers (from imzML metadata).
    acquisition_mask : np.ndarray
        Boolean array (height × width). True where a spectrum was acquired.
    label_map : np.ndarray
        Integer array (height × width). Each connected component has a
        unique label (1-based). 0 = not acquired.
    n_components : int
        Number of connected components found.
    component_order : list[int]
        Component labels (1-based) sorted left-to-right by centroid x.
    sections : dict[str, dict]
        Keyed by age label. Each value has:
        - 'component_label': int (1-based label in label_map)
        - 'mask': np.ndarray (boolean, height × width)
        - 'bbox': tuple (row_min, row_max, col_min, col_max) — inclusive
        - 'centroid': tuple (row, col)
        - 'pixel_count': int
    """

    def __init__(self, imzml_path, section_mapping):
        self.parser = ImzMLParser(str(imzml_path))
        self.coordinates = self.parser.coordinates
        self.n_pixels = len(self.coordinates)

        # Extract coordinate arrays (1-based from imzML)
        self.xs = np.array([c[0] for c in self.coordinates])
        self.ys = np.array([c[1] for c in self.coordinates])
        self.width = int(self.xs.max())
        self.height = int(self.ys.max())

        # Pixel size from metadata
        self.pixel_size_um = self.parser.imzmldict.get('pixel size x', 20.0)

        # Build acquisition mask
        self.acquisition_mask = np.zeros(
            (self.height, self.width), dtype=bool
        )
        self.acquisition_mask[self.ys - 1, self.xs - 1] = True

        # Connected components
        self.label_map, self.n_components = ndimage.label(
            self.acquisition_mask
        )

        # Sort components left-to-right by centroid x
        centroids = ndimage.center_of_mass(
            self.acquisition_mask,
            self.label_map,
            range(1, self.n_components + 1),
        )
        # centroids[i] = (row, col) for component label i+1
        self.component_order = sorted(
            range(1, self.n_components + 1),
            key=lambda lbl: centroids[lbl - 1][1],
        )

        # Validate section mapping count
        if len(section_mapping) != self.n_components:
            raise ValueError(
                f"section_mapping has {len(section_mapping)} entries but "
                f"acquisition mask has {self.n_components} connected "
                f"components"
            )

        # Build sections dict
        self.sections = {}
        for i, label in enumerate(self.component_order):
            age = section_mapping[i]
            mask = self.label_map == label
            rows, cols = np.where(mask)
            self.sections[age] = {
                'component_label': label,
                'mask': mask,
                'bbox': (
                    int(rows.min()),
                    int(rows.max()),
                    int(cols.min()),
                    int(cols.max()),
                ),
                'centroid': (
                    float(centroids[label - 1][0]),
                    float(centroids[label - 1][1]),
                ),
                'pixel_count': int(mask.sum()),
            }

    def get_section_mask(self, age):
        """Return the boolean mask for a section by age label.

        Parameters
        ----------
        age : str
            Age label, e.g. 'P5', 'P10', 'P10+13C', 'P21', 'P60', 'matrix'.

        Returns
        -------
        np.ndarray
            Boolean array (height × width). True for pixels in that section.

        Raises
        ------
        KeyError
            If age label not found.
        """
        return self.sections[age]['mask']

    def get_section_bbox(self, age):
        """Return bounding box for a section.

        Parameters
        ----------
        age : str
            Age label.

        Returns
        -------
        tuple
            (row_min, row_max, col_min, col_max) — inclusive on both ends.
        """
        return self.sections[age]['bbox']

    def crop_to_section(self, image, age):
        """Crop a full-grid image to a section's bounding box.

        Non-section pixels within the bounding box are set to NaN.

        Parameters
        ----------
        image : np.ndarray
            Full-grid array (height × width), float type with NaN for
            non-acquired pixels.
        age : str
            Age label.

        Returns
        -------
        np.ndarray
            Cropped array with non-section pixels set to NaN.
        """
        r_min, r_max, c_min, c_max = self.sections[age]['bbox']
        mask = self.sections[age]['mask']

        cropped = image[r_min:r_max + 1, c_min:c_max + 1].copy()
        mask_cropped = mask[r_min:r_max + 1, c_min:c_max + 1]
        cropped[~mask_cropped] = np.nan
        return cropped

    def brain_ages(self):
        """Return list of brain section age labels (excludes 'matrix').

        Returns
        -------
        list[str]
            Age labels in left-to-right order, excluding 'matrix'.
        """
        return [
            age for age in self._ordered_ages() if age != 'matrix'
        ]

    def _ordered_ages(self):
        """Return all age labels in left-to-right component order."""
        mapping_by_label = {
            v['component_label']: age
            for age, v in self.sections.items()
        }
        return [mapping_by_label[lbl] for lbl in self.component_order]

    def summary(self):
        """Return a human-readable summary string."""
        lines = [
            f"ImzMLDataset: {self.n_pixels:,} pixels, "
            f"{self.width}×{self.height} grid, "
            f"{self.pixel_size_um} µm/pixel",
            f"Components: {self.n_components} "
            f"(left→right: {self._ordered_ages()})",
        ]
        for age in self._ordered_ages():
            s = self.sections[age]
            r_min, r_max, c_min, c_max = s['bbox']
            lines.append(
                f"  {age:10s}: {s['pixel_count']:,} pixels, "
                f"bbox=({c_min},{r_min})→({c_max},{r_max}), "
                f"centroid=({s['centroid'][1]:.0f},{s['centroid'][0]:.0f})"
            )
        return '\n'.join(lines)
