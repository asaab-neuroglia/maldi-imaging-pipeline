# Pre-registered QC metrics for incoming MALDI slides

Fixed 2026-08-26, before the 2 h post-stroke series is acquired. A review after the SLIDE_A work found
that several proxy metrics had been "a number that correlates with the thing, treated as the thing";
this sheet names the metric, the script that measures it, the threshold, and what happens on
failure — so the verdict on a new slide is read off, not argued. Thresholds are per m/z window;
references are the project's own runs (dates = acquisition).

Legend — **GATE**: fail blocks the next step. **FLAG**: proceed, but the finding travels into every
downstream note. **REPORT**: recorded, no threshold (the measurement is not yet validated).

## A. Pre-flight (raw `.d`; `preflight_qc.py`) — before conversion

| Metric | Threshold | References | On fail |
|---|---|---|---|
| Mean peaks/frame (dead-run gate) | **GATE** ≥ 300 | dead sham 3.5; 07-01 whole slide 200 | do not convert; operator |
| Mean peaks/frame vs same-window band | **FLAG** below 70–600: 1,000 · 50–900: 3,500 | 70–600: SLIDE_A 1,904/1,752, FGCZ 1,819, run_0 1,076 · 50–900: SLIDE_B 4,459 | check PowerUV, calibration age, slide type before proceeding |
| Empty frames | **GATE** ≤ 5 % | 0.00–0.06 % on every healthy run | operator |
| Top-decile mean (for ROI comparisons) | REPORT | run_0 1,808 (ROI), 2 h pilot 1,095 | — |
| Window + polarity | **GATE** = the series' declared window; negative | SLIDE_A 70–600, SLIDE_B 50–900 | the slide forks into its own series |
| `MzCalibration` entries | **GATE** exactly 1 per run (≥ 1 per region on runs > 8 h, checklist §11) | all healthy runs 1 | investigate before conversion |
| Calibration freshness / spread | **FLAG** RedP done same day, `MzStandardDeviationPPM` ≤ 0.25 | SLIDE_B 0.21, FGCZ 0.06; July reuse 0.385 → −11 ppm | expect a mass-dependent offset; step B1 decides |
| As-run laser | **FLAG** `PowerUV` 44.98 ± 0.5, shots = frozen set, MALDI-2 off, 10 kHz | SLIDE_B 44.98/300; 2 h pilot 40.06/350 | record; signal band is not comparable |
| Geometry | REPORT bbox fill, frames = operator's section count | SLIDE_A 442,977; SLIDE_B 446,661 | — |

## B. After conversion (`tsf_to_imzml_norm.py`, `diagnose_mass_accuracy.py`)

| Metric | Threshold | References | On fail |
|---|---|---|---|
| B1 median m/z offset on own anchors | **GATE** \|median\| ≤ 2 ppm | SLIDE_B +0.16; run_0 −8.9 (old cal) | extraction tolerance widened and recorded; report as calibration fault |
| B2 offset structure | **FLAG** \|corr(offset, m/z)\| ≤ 0.3 and below-lowest-anchor bin within ±3 ppm | SLIDE_B −0.12 / +0.00; July +0.89 / −16 | per-mass correction documented, not silent |
| B3 empty spectra after conversion | **GATE** 0 | all runs 0 | converter/SDK fault |
| B4 pooled RMS constant | REPORT, one per slide, in `convert_<slide>.log` | SLIDE_A 6927.267, SLIDE_B 2079.250 | — |
| B5 frame count = pinned region table | **GATE** equal (`slide.expected_frames`) | — | fix the region map before any QC |

## C. Within-run stability (`qc_acquisition_drift.py`, `qc_profile_perframe.py`)

| Metric | Threshold | References | On fail |
|---|---|---|---|
| C1 targeted-ion m/z shift over the run | **FLAG** < 0.5 ppm end-to-start | SLIDE_B < 0.5 ppm over 10.4 h (max 0.18) | per-region calibration next time |
| C2 peaks/frame trend, last vs first decile | **FLAG** within ±25 % | run_0 +16 %; DHB test −37 % (Superfrost) | sections acquired late are down-weighted in notes |
| C3 QC_02 per-frame gate pass fraction | REPORT n/14 | SLIDE_A 9/14, SLIDE_B 8/14 | — |

## D. Blank and matrix (`qc_matrix_*`, `qc_acquisition_comparability.py`)

| Metric | Threshold | References | On fail |
|---|---|---|---|
| D1 bare-matrix square present on the slide | **GATE** ≥ 200 px, declared in `acquisition_regions.yaml` | SLIDE_A 726, SLIDE_B 208 | a borrowed blank must be declared in `slides.yaml` |
| D2 in-window blank interferences on the panel | **FLAG** list per slide | SLIDE_A/SLIDE_B: taurine (SNR 0.57), citrate, AMP | ion carried with the flag, never dropped silently |
| D3 cross-run panel agreement (multi-`.d` slides) | **FLAG** max Δ ≤ 2 % | SLIDE_A 1.04 % | runs are not one slide |
| D4 wet-section indicator: off-tissue [KCl₂]⁻ / HSO₄⁻ (`matrix_spectrum_annotate.py`; `qc_salt_halo_profile.py` shows the decay from the edge and the K/Na ratio) | **FLAG** > 20 ‰ | SLIDE_A A 5.4 ‰; 2 h slide 1 90 ‰ (frozen slide thawed inside the vacuum chamber) | section handling reviewed; result flagged as salt-suppressed |
| D5 coating quality on bare ITO (`qc_offtissue_matrix.py`): peaks/px, TIC CV, [InCl₄]⁻ lag-1 | **FLAG** peaks/px < 2,500, TIC CV > 0.12, matrix-ion lag-1 < 0.9 | SLIDE_A A 3,184 / 0.08 / 0.97; 2 h slide 1 2,050 / 0.16 / 0.84 | sprayer check (nozzle, flow, passes) before the next slide |
| D6 ITO present: [InCl₄]⁻ envelope in off-tissue pixels at the normal share of HSO₄⁻ | REPORT (both slides ≈ 0.95–0.98) | — | absent → not an ITO surface |

### D7. Matrix family and matrix mask (QC_06, revised rule adopted 2026-10-25)

Rule: `shared/scripts/onboarding/matrix_family_test.py` (family) and `build_matrix_mask.py`
(mask; default form). The specification (2026-10-23) and the decisions of 2026-10-25 are internal records. The constants (specificity gate 20,
square-detection floor 0.5, T = 0.5 %, the k/group FLAG) are **provisional**: fixed before a slide is run,
never tuned to make a slide pass, revisited only between slides. The rule was validated on the six calibration
slides (2026-10-25).

| Metric | Threshold | References (2026-10-25 validation) | On fail |
|---|---|---|---|
| D7-A1 production code reproduces the calibration statistic (B, family, mask) | **GATE** max \|ΔB\| ≤ 0.002, no NaN mismatch | six slides: ΔB 0, families 54/44/50/25/27/44 | code is not used until it reproduces |
| D7-A2 bare-square pixels flagged | **GATE** ≥ 0.98 | not listed here | the group decides (larger T, reviewed exclusion, or no mask) |
| D7-A3 raw deep-interior flag rate, every section | **GATE** ≤ T | holds by construction (k is chosen from it) | — |
| D7-A4 lesion neutrality (lesion core > 200 µm vs non-lesion tissue-like) | **REPORT** (2026-10-25: both lesion labels are NAA-derived; a requirement once a histology label exists) | SLIDE_A A 0.17 vs 0.44 % | — |
| D7-A5 flagged tissue-like pixels deeper than 200 µm, share of the section's tissue-like pixels | **GATE** ≤ 1 % | max 0.47 % | the group decides; nothing is re-tuned |
| D7-A6 leave-one-control-out family size | **GATE** change ≤ 10 % of the family | ≤ 1 ion | the group decides |
| D7-A7 k and number of family isotope groups | **FLAG** k ≥ 3 and ≥ 8 groups | k 3–8; 15–28 groups | review by the group |
| D7-A8 genotype or run contrast of A5 and band40 | REPORT | — | — |
| D7-A9 substrate proxy, band40, maximum flag depth per section and per raster half | REPORT | `qc_matrix_mask_report.csv` | — |
| D7-A10 per-ion screens (deep clustering, mass-defect flag, false-inclusion probe) | REPORT; organic positive-defect members go to the group for review | `qc_matrix_family.csv` | — |
| D7-A11 sensitivity rows (spec 10/50, max null, uncapped strata, isotopologue votes, T 0.1 % / 1 %) | REPORT | `qc_matrix_family_summary.json`, `qc_matrix_mask_report.csv` | — |

An existing mask is never overwritten: the survey and the mask builder refuse to replace a mask built
from another family or an earlier rule. A re-run goes to a new dated results directory.

## E. Spatial (`qc_spatial_quality.py`, `qc_optical_registration.py`, `qc_margin_delocalisation.py`)

| Metric | Threshold | References | On fail |
|---|---|---|---|
| E1 rim asymmetry per section | **FLAG** any section with one-sided rim excess | SLIDE_A A: NAA 2.8×, 416 hot px; SLIDE_B clean | the section's rim is masked and the mask recorded |
| E2 optical-boundary mismatch | **FLAG** ≤ 5 % | SLIDE_A 4.3 % (after the wrong-image fix) | check the pinned optical image first (two same-named files exist) |
| E3 beyond-edge signal (delocalisation) | REPORT — distances not validated | SLIDE_A/SLIDE_B real but small | — |

## F. Identity (no script — evidence in `acquisition_regions.yaml`)

| Metric | Threshold |
|---|---|
| F1 section names | **GATE** two agreeing methods (.mis order + operator, or .mis + geometry) |
| F2 slide unit | **GATE** all `.d` of a slide converted in one call and QC'd together (never split) |
| F3 optical image | **GATE** path + sha256 pinned; polygon-on-tissue fraction checked when two candidates exist |

## G. Gray and white matter (brain; added 2026-11-26)

Added after a check run of 25 Nov, whose white matter was low in every ion; that slide prompted
these measures, so its own values below are not a pre-registered test. Measured by a stage QC_10 whose script is not part of
this repository, because it depends on the reference sections of the group; the tract
cluster is named once per slide. Regions: callosum against dorsal cortex by the rule of
an earlier regional-contrast analysis (k-means of all ions of the feature matrix, named tract cluster, roi3,
seed 0); raw scale from the run's `.d`.
Reference values: QC_10 on the seven reference sections of slides marked as worked (seven sections of six slides). The first ranges of the same day
(regions from curated tables) are superseded: QC_10 clusters the
feature matrices, and two sections fell outside ranges built the other way. The set spans two coat families (manual coat
SLIDE_A: white matter lower in most ions; HTX coats: higher), so the ranges are wide. Sections of a second genotype
are measured but are not references. Earlier slides and the lipid runs (50 to 900) are not declared.
Whether a slide worked stays the experimenter's judgment; a FLAG goes to the experimenter with the images.

| Metric | Threshold | References (min to max of the seven) | Check, 25 Nov |
|---|---|---|---|
| G1 median over ions of callosum/cortex ratio of means, raw scale (normalized x pixel raw RMS / G); share of ions > 1 | **FLAG** outside the reference range | 0.73 to 2.52; 0.21 to 0.96 | 0.50; 0.12 |
| G1n the same on the RMS-normalized scale | REPORT | 0.83 to 1.48; 0.28 to 0.82 | 0.42; 0.08 |
| G2 glutamate and NAA callosum/cortex, raw scale | **FLAG** outside the reference range | glutamate 0.64 to 2.58; NAA 0.67 to 3.13 | 0.47; 0.49 |
| G3 white-matter lipids FA 20:1 and LysoPE 20:1 callosum/cortex, raw scale (positive control: white matter present and ionized) | **FLAG** outside the reference range | 3.74 to 7.60; 3.75 to 6.25 (five sections; on the two others FA 20:1 is detected in under 30 % of cortex pixels, so no ratio) | 2.41; 2.36 |
| G4 within-pixel glutamate/taurine and NAA/taurine, median in callosum over median in cortex (normalization-free) | **FLAG** outside the reference range | 0.71 to 1.37; 0.59 to 1.37 | 0.69; 0.70 |
| G5 within-pixel bisulfate (HSO4-, m/z 96.9601)/taurine, median in callosum and in cortex | **FLAG** above the reference maximum | callosum 0.15 to 1.31; cortex 0.21 to 1.07 | 3.16; 1.38 |
| G6 share of the acquired section raster with taurine below 2 % of the section median (gaps, tears and the glass margin of the drawn region) | REPORT: depends on how much glass the region includes | 0.000 to 0.009 | 0.022 |

QC_10 results on 2026-11-26: the seven reference sections pass by construction; two sections of a second genotype one FLAG each (G4 NAA;
G1 share of ions > 1); the check slide nine FLAGs (G1, G2, G3, G4 glutamate on the strong side,
G5).

## What this sheet does not claim
Thresholds in A–E are the project's own experience on nine acquisitions of one regime (NEDC,
negative, 20 µm, timsTOF fleX). Positive-mode or DHB runs (the 2026-08-25 lipid test) are outside
it: the 300-peaks gate does not apply there. A metric is promoted from FLAG/REPORT to GATE only
after it has been shown to predict an analysis failure, and that promotion is dated here.
