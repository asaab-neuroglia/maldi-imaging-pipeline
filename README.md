# MALDI imaging pipeline

Code of the Saab group (Institute of Pharmacology and Toxicology, University of Zurich) for MALDI
imaging mass spectrometry of mouse tissue on Bruker timsTOF fleX instruments, mostly with NEDC
matrix in negative mode. It converts raw acquisitions to imzML, measures the quality of each slide
against thresholds fixed in advance, extracts ion images, clusters pixels, and trains
self-supervised models on pooled spectra and on public METASPACE ion images.

The repository holds code, two metabolite lists and synthetic example configuration. It holds no
imaging data and no trained model.

## Contents

| Path | What it holds |
|---|---|
| `shared/lib/core` | Reading of imzML files, ion images, m/z utilities, and the check that refuses a feature matrix built from a superseded metabolite list. |
| `shared/lib/spatial` | Feature matrices, conversion to AnnData, normalization (total ion current and log2, as in the SAMI package), Leiden clustering, marker analysis, spatial correction. |
| `shared/lib/pipeline` | Pipeline runner with resume. |
| `shared/scripts/onboarding` | Conversion of timsTOF `.d` runs to normalized imzML (`tsf_to_imzml_norm.py`), the quality control stack (`run_qc_stack.py` and the `qc_*.py` stages), extraction of ion panels, Leiden clustering of single sections, and the R scripts that plot their results. |
| `shared/scripts/clustering` | Spatially detrended Leiden clustering. |
| `shared/scripts/contamination` | Comparison of tissue ions with the bare-matrix region of the slide. |
| `shared/scripts/visualization`, `shared/R` | R plotting scripts and their shared ggplot2 helpers. |
| `ml/corpus` | Libraries of ion images and of pixel spectra built from public METASPACE datasets and from own acquisitions; self-supervised encoders of ion images (SimCLR) and of pixels; evaluation of the ion-image encoder on laboratories excluded from training; a synthetic pool for testing. |
| `ml/celltransformer` | Training of CellTransformer on MALDI pixels. CellTransformer itself is not included (see Third-party code). |
| `docs/MALDI_QC_METRICS_PREREGISTERED.md` | The quality control measures, their thresholds and the reference values behind them. |
| `config` | Synthetic examples of the slide and acquisition registries, two metabolite lists, and the manifest that pins the lists. |
| `tests` | Tests of the library, of the pipeline resume and of the matrix-family test. |

## Metabolite lists

- `config/metabolite_list_pipeline.xlsx`: 698 metabolites with formula and m/z. The code reads this
  list by default.
- `config/metabolite_list_lcms_brain.xlsx`: 5,611 ions observed by LC-MS in mouse brain extracts,
  each with its level of evidence (lipid accepted, lipid with undecided MS2, polar confirmed by
  standard, by MS/MS, or by mass only).

`config/preservation_manifest.json` holds the SHA-256 of both lists. A feature matrix records the
list it was built from and is accepted only while that list matches its pin.

## Installation

Python 3.12 was used.

```
python -m venv venv
venv/bin/pip install -r requirements.txt
```

The conversion reads Bruker files through pyTDFSDK, which needs the vendor's TDF-SDK library. The
scripts in `ml/` need the packages of `requirements-ml.txt`, which are not pinned. The R scripts
need ggplot2, dplyr, forcats, scales, ggrepel, patchwork, stringr, data.table, gridExtra and png;
ggrastr and ragg are used when installed.

## First check

Run from the repository root:

```
venv/bin/python -m pytest -q
venv/bin/python shared/scripts/onboarding/run_qc_stack.py --list
```

On 9 December 2026 the tests gave 148 passed and 1 skipped. The second command prints the quality
control stages planned for the example slide `SLIDE_A` of `config/slides.yaml`.

## Use on own data

1. Replace the entries of `config/slides.yaml` and `config/acquisition_regions.yaml` with your
   slides and acquisitions; the files explain each field.
2. Convert the runs of one slide in one call, so that they share one normalization:
   `python shared/scripts/onboarding/tsf_to_imzml_norm.py --input <run.d> --output <prefix> --norm both --mode centroid`
3. Run the quality control of the slide: `python shared/scripts/onboarding/run_qc_stack.py --slide <slide>`
4. Build feature matrices: `python -m shared.lib.spatial.build_feature_matrix --dataset <name>`
   (the datasets are defined in `config/extraction_config.yaml`, for which no example is included).
5. Cluster: `python shared/scripts/clustering/run_detrended_leiden.py --datasets <name>`

## State of the code

- The included tests cover the library, not the scripts. The conversion and the quality control
  stages are used on the group's acquisitions; in this repository only the planning of the stack
  has been run, because it holds no data.
- The quality control stage for gray and white matter (section G of the metrics document) is not
  included, because it depends on reference ranges that are not yet released.
- `ml/corpus`: the training scripts take a catalogue of datasets and a pool manifest as input.
  `make_synthetic_pool_test.py` writes a synthetic pool as test input for
  `one_pool_every_pixel_v2.py`; this run has not been repeated from this repository. The
  evaluation of the pixel encoder is not included.
- `ml/celltransformer`: the Hydra configuration that the training script reads is not included.
- Analyses of individual studies are not part of this repository.

## Third-party code

- CellTransformer (https://github.com/abbasilab/celltransformer) is required by `ml/celltransformer`
  and is not copied here.
- `shared/lib/spatial/sami_norm.py` implements the normalization of the SAMI package
  (https://github.com/XinBiostats/SAMI).
- pyTDFSDK (https://github.com/gtluu/pyTDFSDK) reads the Bruker files.

## Provenance and license

The files were extracted from the group's internal repository; `PROVENANCE.md` lists each file and
the kind of edit it received (paths, identifiers, internal references). No edit changes a
calculation. The code is released under the MIT license (`LICENSE`).
