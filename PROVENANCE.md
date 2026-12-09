# Provenance

Extracted from the group's internal repository at commit d64808f on 2026-12-09.

Kinds of edit: **paths** (an absolute or internal path replaced by a relative path, a command-line default or an
environment variable; the module search path of a script set to `shared/lib`), **names** (a person's name removed
from a comment or docstring), **identifiers** (a slide, run, dataset, animal or genotype identifier replaced by a
neutral placeholder in a comment, docstring, default, help string or printed text), **internal references** (a
pointer to an internal file, record, review or decision removed or reworded, in comments, docstrings, help strings
and in the text that a script prints or writes into its report), **moved** (the file has a new path, with the path
constants that depend on its depth adjusted), **stage list** (see below), **required-package note** (a comment at
the top naming an external package).

No edit changes a calculation. Three edits change what a script does besides its wording:
`shared/scripts/onboarding/run_qc_stack.py` no longer plans stage QC_10 (gray and white matter), whose script is not
included, and no longer lists three exemptions for scripts that are not included;
`shared/scripts/onboarding/build_matrix_mask.py` gives one key of the rule file it writes the name `review_flags`;
four scripts (`extract_ion_panel_single.py`, `extract_ion_panel_slide.py`, `leiden_single_section.py`,
`matrix_qc_vs_square.py`) add `shared/lib` to the module search path themselves.

118 files from the source: 28 unchanged, 87 edited, 26 moved (of which 4 moved without any other edit).

| File | Source path | Edit |
|---|---|---|
| `conftest.py` | `conftest.py` | unchanged |
| `docs/MALDI_QC_METRICS_PREREGISTERED.md` | `docs/MALDI_QC_METRICS_PREREGISTERED.md` | paths, names, identifiers, internal references |
| `ml/celltransformer/celltransformer_quick_test.py` | `studies/segmentation/scripts/celltransformer/celltransformer_quick_test.py` | moved, paths, identifiers, required-package note |
| `ml/celltransformer/export_celltransformer_embeddings.py` | `studies/segmentation/scripts/celltransformer/export_celltransformer_embeddings.py` | moved, paths, internal references, required-package note |
| `ml/celltransformer/plot_celltransformer_epochs.R` | `studies/segmentation/scripts/celltransformer/plot_celltransformer_epochs.R` | moved, paths, identifiers |
| `ml/celltransformer/plot_celltransformer_quick_test.R` | `studies/segmentation/scripts/celltransformer/plot_celltransformer_quick_test.R` | moved, paths, identifiers |
| `ml/celltransformer/prepare_celltransformer_data.py` | `studies/segmentation/scripts/celltransformer/prepare_celltransformer_data.py` | moved, paths, identifiers, required-package note |
| `ml/celltransformer/train_celltransformer_maldi.py` | `studies/segmentation/scripts/celltransformer/train_celltransformer_maldi.py` | moved, paths, identifiers, required-package note |
| `ml/corpus/build_image_library.py` | `studies/metaspace/scripts/ml_corpus/build_image_library.py` | moved |
| `ml/corpus/build_ion_table.py` | `studies/metaspace/scripts/ml_corpus/build_ion_table.py` | moved, internal references |
| `ml/corpus/build_own_peak_cubes.py` | `studies/metaspace/scripts/ml_corpus/build_own_peak_cubes.py` | moved, identifiers, internal references |
| `ml/corpus/build_own_peak_cubes_v3.py` | `studies/metaspace/scripts/ml_corpus/build_own_peak_cubes_v3.py` | moved, identifiers, internal references |
| `ml/corpus/build_patch_library.py` | `studies/metaspace/scripts/ml_corpus/build_patch_library.py` | moved, internal references |
| `ml/corpus/build_pixel_pool_v2.py` | `studies/metaspace/scripts/ml_corpus/build_pixel_pool_v2.py` | moved, identifiers, internal references |
| `ml/corpus/build_public_raw_cubes.py` | `studies/metaspace/scripts/ml_corpus/build_public_raw_cubes.py` | moved, internal references |
| `ml/corpus/embed_random_encoder.py` | `studies/metaspace/scripts/ml_corpus/embed_random_encoder.py` | moved, internal references |
| `ml/corpus/eval_ion_encoder_v2.py` | `studies/metaspace/scripts/ml_corpus/eval_ion_encoder_v2.py` | moved, internal references |
| `ml/corpus/harvest_catalogue.py` | `studies/metaspace/scripts/ml_corpus/harvest_catalogue.py` | moved, paths |
| `ml/corpus/harvest_ion_images.py` | `studies/metaspace/scripts/ml_corpus/harvest_ion_images.py` | moved, internal references |
| `ml/corpus/make_synthetic_pool_test.py` | `studies/metaspace/scripts/ml_corpus/make_synthetic_pool_test.py` | moved |
| `ml/corpus/one_pool_every_pixel_v2.py` | `studies/metaspace/scripts/ml_corpus/one_pool_every_pixel_v2.py` | moved, names, internal references |
| `ml/corpus/standardize_catalogue.py` | `studies/metaspace/scripts/ml_corpus/standardize_catalogue.py` | moved, identifiers |
| `ml/corpus/train_ion_encoder.py` | `studies/metaspace/scripts/ml_corpus/train_ion_encoder.py` | moved |
| `ml/corpus/train_ion_encoder_xlab.py` | `studies/metaspace/scripts/ml_corpus/train_ion_encoder_xlab.py` | moved, internal references |
| `ml/corpus/train_pixel_pool_encoder_v4.py` | `studies/metaspace/scripts/ml_corpus/train_pixel_pool_encoder_v4.py` | moved, identifiers, internal references |
| `pytest.ini` | `pytest.ini` | unchanged |
| `requirements.txt` | `requirements.txt` | two packages added that the code imports: pyarrow and pyTDFSDK |
| `shared/lib/__init__.py` | `shared/lib/__init__.py` | unchanged |
| `shared/lib/core/__init__.py` | `shared/lib/core/__init__.py` | unchanged |
| `shared/lib/core/config_loader.py` | `shared/lib/core/config_loader.py` | identifiers |
| `shared/lib/core/feature_matrix_guard.py` | `shared/lib/core/feature_matrix_guard.py` | names, identifiers, internal references |
| `shared/lib/core/image_utils.py` | `shared/lib/core/image_utils.py` | unchanged |
| `shared/lib/core/imzml_reader.py` | `shared/lib/core/imzml_reader.py` | unchanged |
| `shared/lib/core/ion_image.py` | `shared/lib/core/ion_image.py` | identifiers, internal references |
| `shared/lib/core/mz_utils.py` | `shared/lib/core/mz_utils.py` | unchanged |
| `shared/lib/pipeline/__init__.py` | `shared/lib/pipeline/__init__.py` | unchanged |
| `shared/lib/pipeline/resume.py` | `shared/lib/pipeline/resume.py` | unchanged |
| `shared/lib/pipeline/run_pipeline.py` | `shared/lib/pipeline/run_pipeline.py` | identifiers |
| `shared/lib/spatial/__init__.py` | `shared/lib/spatial/__init__.py` | unchanged |
| `shared/lib/spatial/adata_converter.py` | `shared/lib/spatial/adata_converter.py` | identifiers |
| `shared/lib/spatial/analysis_runner.py` | `shared/lib/spatial/analysis_runner.py` | paths, identifiers |
| `shared/lib/spatial/build_feature_matrix.py` | `shared/lib/spatial/build_feature_matrix.py` | identifiers |
| `shared/lib/spatial/edge_correction.py` | `shared/lib/spatial/edge_correction.py` | identifiers |
| `shared/lib/spatial/gpu_analysis.py` | `shared/lib/spatial/gpu_analysis.py` | paths, identifiers, internal references |
| `shared/lib/spatial/gpu_extraction.py` | `shared/lib/spatial/gpu_extraction.py` | unchanged |
| `shared/lib/spatial/leiden_pipeline.py` | `shared/lib/spatial/leiden_pipeline.py` | paths, identifiers |
| `shared/lib/spatial/marker_analysis.py` | `shared/lib/spatial/marker_analysis.py` | paths, identifiers |
| `shared/lib/spatial/sami_norm.py` | `shared/lib/spatial/sami_norm.py` | paths, internal references |
| `shared/lib/spatial/sami_runner.py` | `shared/lib/spatial/sami_runner.py` | paths, identifiers |
| `shared/lib/spatial/spatial_correction.py` | `shared/lib/spatial/spatial_correction.py` | unchanged |
| `shared/lib/spatial/visualization.py` | `shared/lib/spatial/visualization.py` | unchanged |
| `shared/lib/spatial/zone_stats.py` | `shared/lib/spatial/zone_stats.py` | internal references |
| `shared/scripts/clustering/run_detrended_leiden.py` | `shared/scripts/clustering/run_detrended_leiden.py` | paths, identifiers |
| `shared/scripts/contamination/matrix_qc_vs_square.py` | `shared/scripts/contamination/matrix_qc_vs_square.py` | paths, identifiers, internal references |
| `shared/scripts/contamination/matrix_rim_ions.py` | `shared/scripts/contamination/matrix_rim_ions.py` | paths, identifiers, internal references |
| `shared/scripts/contamination/plot_matrix_rim.R` | `shared/scripts/contamination/plot_matrix_rim.R` | paths, identifiers |
| `shared/scripts/onboarding/build_matrix_mask.py` | `studies/acquisition_methods/scripts/onboarding/build_matrix_mask.py` | moved, paths, identifiers, internal references |
| `shared/scripts/onboarding/diagnose_mass_accuracy.py` | `shared/scripts/onboarding/diagnose_mass_accuracy.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/extract_ion_panel_single.py` | `shared/scripts/onboarding/extract_ion_panel_single.py` | paths, identifiers |
| `shared/scripts/onboarding/extract_ion_panel_slide.py` | `shared/scripts/onboarding/extract_ion_panel_slide.py` | paths, identifiers |
| `shared/scripts/onboarding/leiden_single_section.py` | `shared/scripts/onboarding/leiden_single_section.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/matrix_family_test.py` | `shared/scripts/onboarding/matrix_family_test.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/matrix_load.py` | `shared/scripts/onboarding/matrix_load.py` | identifiers, internal references |
| `shared/scripts/onboarding/matrix_spectrum_annotate.py` | `studies/acquisition_methods/scripts/onboarding/matrix_spectrum_annotate.py` | moved |
| `shared/scripts/onboarding/plot_ion_panel_single.R` | `shared/scripts/onboarding/plot_ion_panel_single.R` | paths, internal references |
| `shared/scripts/onboarding/plot_matrix_family_grid.R` | `shared/scripts/onboarding/plot_matrix_family_grid.R` | paths |
| `shared/scripts/onboarding/plot_matrix_proposed_mask.R` | `shared/scripts/onboarding/plot_matrix_proposed_mask.R` | paths, identifiers, internal references |
| `shared/scripts/onboarding/plot_matrix_signal_survey.R` | `shared/scripts/onboarding/plot_matrix_signal_survey.R` | paths, internal references |
| `shared/scripts/onboarding/plot_matrix_spectra.R` | `shared/scripts/onboarding/plot_matrix_spectra.R` | paths |
| `shared/scripts/onboarding/plot_matrix_texture_compare.R` | `shared/scripts/onboarding/plot_matrix_texture_compare.R` | paths |
| `shared/scripts/onboarding/plot_matrix_threshold_series.R` | `shared/scripts/onboarding/plot_matrix_threshold_series.R` | paths |
| `shared/scripts/onboarding/plot_offtissue_matrix.R` | `shared/scripts/onboarding/plot_offtissue_matrix.R` | paths |
| `shared/scripts/onboarding/plot_one_ion.R` | `shared/scripts/onboarding/plot_one_ion.R` | paths |
| `shared/scripts/onboarding/plot_section_map.R` | `shared/scripts/onboarding/plot_section_map.R` | paths |
| `shared/scripts/onboarding/preflight_qc.py` | `shared/scripts/onboarding/preflight_qc.py` | identifiers, internal references |
| `shared/scripts/onboarding/qc01_slide.py` | `shared/scripts/onboarding/qc01_slide.py` | paths, identifiers |
| `shared/scripts/onboarding/qc_acquisition_comparability.py` | `shared/scripts/onboarding/qc_acquisition_comparability.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_acquisition_drift.py` | `shared/scripts/onboarding/qc_acquisition_drift.py` | paths, identifiers |
| `shared/scripts/onboarding/qc_acquisition_integrity.py` | `shared/scripts/onboarding/qc_acquisition_integrity.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_calibration_commonmode.py` | `shared/scripts/onboarding/qc_calibration_commonmode.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_coverage_annotation.py` | `shared/scripts/onboarding/qc_coverage_annotation.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_data_availability.py` | `shared/scripts/onboarding/qc_data_availability.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_feature_contamination.py` | `shared/scripts/onboarding/qc_feature_contamination_abcd.py` | moved, paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_margin_delocalisation.py` | `shared/scripts/onboarding/qc_margin_delocalisation.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_matrix_contribution.py` | `shared/scripts/onboarding/qc_matrix_contribution.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_matrix_discrete_vs_noise.py` | `shared/scripts/onboarding/qc_matrix_discrete_vs_noise.py` | paths, internal references |
| `shared/scripts/onboarding/qc_matrix_noise_floor.py` | `shared/scripts/onboarding/qc_matrix_noise_floor.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_matrix_pixel_bleed.py` | `shared/scripts/onboarding/qc_matrix_pixel_bleed.py` | paths, identifiers |
| `shared/scripts/onboarding/qc_matrix_signal_survey.py` | `shared/scripts/onboarding/qc_matrix_signal_survey.py` | identifiers, internal references |
| `shared/scripts/onboarding/qc_matrix_specificity_survey.py` | `shared/scripts/onboarding/qc_matrix_specificity_survey.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_matrix_texture_compare.py` | `shared/scripts/onboarding/qc_matrix_texture_compare.py` | unchanged |
| `shared/scripts/onboarding/qc_matrix_threshold_sweep.py` | `shared/scripts/onboarding/qc_matrix_threshold_sweep.py` | paths |
| `shared/scripts/onboarding/qc_normalisation.py` | `shared/scripts/onboarding/qc_normalisation.py` | identifiers, internal references |
| `shared/scripts/onboarding/qc_offtissue_matrix.py` | `shared/scripts/onboarding/qc_offtissue_matrix.py` | unchanged |
| `shared/scripts/onboarding/qc_on_tissue_water.py` | `shared/scripts/onboarding/qc_on_tissue_water.py` | internal references |
| `shared/scripts/onboarding/qc_optical_registration.py` | `shared/scripts/onboarding/qc_optical_registration.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_perframe_report.py` | `shared/scripts/onboarding/qc_perframe_report.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_profile_perframe.py` | `shared/scripts/onboarding/qc_profile_perframe.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_profile_spectra.py` | `shared/scripts/onboarding/qc_profile_spectra.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/qc_salt_halo_profile.py` | `shared/scripts/onboarding/qc_salt_halo_profile.py` | internal references |
| `shared/scripts/onboarding/qc_spatial_quality.py` | `shared/scripts/onboarding/qc_spatial_quality.py` | paths, identifiers, internal references |
| `shared/scripts/onboarding/run_qc_stack.py` | `shared/scripts/onboarding/run_qc_stack.py` | paths, identifiers, internal references, stage list |
| `shared/scripts/onboarding/segment_regions_by_recorded_id.py` | `shared/scripts/onboarding/segment_regions_by_recorded_id.py` | identifiers, internal references |
| `shared/scripts/onboarding/slide.py` | `shared/scripts/onboarding/slide.py` | identifiers, internal references |
| `shared/scripts/onboarding/tsf_to_imzml_norm.py` | `shared/scripts/onboarding/tsf_to_imzml_norm.py` | internal references |
| `shared/scripts/visualization/generate_cluster_plots.R` | `shared/scripts/visualization/generate_cluster_plots.R` | unchanged |
| `shared/scripts/visualization/generate_combined_mask_volcano.R` | `shared/scripts/visualization/generate_combined_mask_volcano.R` | unchanged |
| `shared/scripts/visualization/generate_labeled_spatial.R` | `shared/scripts/visualization/generate_labeled_spatial.R` | unchanged |
| `shared/scripts/visualization/generate_volcano_plots.R` | `shared/scripts/visualization/generate_volcano_plots.R` | unchanged |
| `shared/scripts/visualization/volcano_plot_lib.R` | `shared/scripts/visualization/volcano_plot_lib.R` | identifiers |
| `tests/__init__.py` | `tests/__init__.py` | unchanged |
| `tests/spatial/__init__.py` | `tests/spatial/__init__.py` | unchanged |
| `tests/test_matrix_family_test.py` | `tests/test_matrix_family_test.py` | paths, identifiers (builder path, calibration folder, one test renamed); no assertion changed |
| `tests/spatial/test_adata_converter.py` | `tests/spatial/test_adata_converter.py` | fixture setup: the mock feature matrix now carries a metabolite-list stamp pinned in a temporary manifest, as the stale-matrix check requires; no assertion changed |
| `tests/spatial/test_leiden_pipeline.py` | `tests/spatial/test_leiden_pipeline.py` | unchanged |
| `tests/spatial/test_marker_analysis.py` | `tests/spatial/test_marker_analysis.py` | unchanged |
| `tests/spatial/test_sami_norm.py` | `tests/spatial/test_sami_norm.py` | unchanged |
| `tests/test_pipeline_resume.py` | `tests/test_pipeline_resume.py` | unchanged |
| `tests/test_setup_smoke.py` | `tests/test_setup_smoke.py` | unchanged |

Files written for this repository, not taken from the source:

| File | Content |
|---|---|
| `.gitignore` | ignore rules |
| `PROVENANCE.md` | this file |
| `config/metabolite_list_pipeline.xlsx` | the group's extraction list (698 metabolites: name, formula, m/z), byte-identical to the internal file at commit d64808f |
| `config/metabolite_list_lcms_brain.xlsx` | the group's LC-MS-derived brain list (5,611 ions with their evidence level), byte-identical to the internal file at commit d64808f |
| `config/preservation_manifest.json` | pins (SHA-256) of the two lists, written for this repository |
| `config/slides.yaml` | synthetic example of the slide registry |
| `config/acquisition_regions.yaml` | synthetic example of the acquisition registry |
| `requirements-ml.txt` | packages needed by `ml/` and by the GPU code path, beyond `requirements.txt` |
| `shared/R/ggplot_helpers.R` | plot helpers sourced by eleven R scripts: themes, colour scale, label and save wrappers, taken from the group's shared plotting helper |
