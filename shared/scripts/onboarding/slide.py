#!/usr/bin/env python3
"""The canonical definition of what a SLIDE is, and its joint frame table.

A slide is ONE analysis unit. Its sections are never analysed separately unless
that is explicitly asked for. This module exists because
that rule kept being broken the same way: every QC script defaulted
`--d-path` to a single acquisition, so `run_1` (section A) silently dropped
out of anything built on `run_2`. Putting the slide definition in one place
makes the joint read the path of least resistance.

**SLIDE_A is two `.d` files and one experiment.** They were converted in a single
pooled call and share one RMS constant (6927.2671, verified on both imzML), so
they already sit on a common intensity scale -- splitting them discards exactly
the comparability the conversion was built to provide.

    from shared.scripts.onboarding.slide import SLIDES, acquisitions, frame_table
    df = frame_table("SLIDE_A")        # 442,977 frames, `run` + `name` columns

⚠️ REGION NUMBERS COLLIDE ACROSS RUNS. RegionNumber 0 is section A in
`run_1` and section B in `run_2`. Group by `name`, or by
`(run, region)` -- never by `region` alone. `frame_table` resolves names through
each acquisition's OWN map in config/acquisition_regions.yaml and raises on an
unmapped region rather than emitting a placeholder.

⚠️ `time` IS PER-RUN. The two acquisitions have independent time origins ~45 min
apart, so `time` is only ordered WITHIN a run. There is no global timeline and
this module does not invent one; use `time` inside a `run` group only.
"""
import os
from pathlib import Path

import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parents[3]
REGIONS_YAML = PROJECT / "config" / "acquisition_regions.yaml"
SLIDES_YAML = PROJECT / "config" / "slides.yaml"

# The slide registry lives in config/slides.yaml (2026-08-26). This module still
# exposes SLIDES / FEATURE_DATASETS / RESULTS_DIR / SECTION_ORDER as plain dicts so
# no QC stage had to change; a new slide is one YAML entry, not four dict edits.
_REG = yaml.safe_load(SLIDES_YAML.read_text())
if _REG.get("schema_version") != 1:
    raise ValueError(f"{SLIDES_YAML}: unsupported schema_version {_REG.get('schema_version')!r}")

# The only place a slide's membership is defined. Add a slide in config/slides.yaml.
SLIDES = {name: list(v["acquisitions"]) for name, v in _REG["slides"].items()}

# Which config/extraction_config.yaml dataset holds each acquisition's feature
# matrix. This is slide-membership information, so it lives with the slide rather
# than being re-declared as a section->file dict in each consumer (where it rots).
FEATURE_DATASETS = dict(_REG["feature_datasets"])

# Region subsets (2026-11-06). One acquisition may hold more than one slide unit: the
# 4 Nov water test is ONE .d with two glass slides, each a section plus its own bare-matrix
# square, and two slide keys were chosen over that run. Such a key DECLARES, per
# acquisition, the RegionNumbers it uses (`regions`), the one of those read as its blank
# (`blank_region`, reported under the name "Matrix"), and its own extraction dataset
# (`feature_datasets`, because the acquisition-keyed map above can name only one).
# Nothing is inferred from names or area types. A slide without these fields uses every
# region of its acquisitions under its pinned names, exactly as before.
REGION_SUBSET = {name: {k: [int(r) for r in v] for k, v in (s.get("regions") or {}).items()}
                 for name, s in _REG["slides"].items()}
BLANK_REGION = {name: {k: int(v) for k, v in (s.get("blank_region") or {}).items()}
                for name, s in _REG["slides"].items()}
SLIDE_FEATURE_DATASETS = {name: dict(s.get("feature_datasets") or {})
                          for name, s in _REG["slides"].items()}
for _sl, _keys in SLIDES.items():
    for _field, _m in (("regions", REGION_SUBSET), ("blank_region", BLANK_REGION),
                       ("feature_datasets", SLIDE_FEATURE_DATASETS)):
        _stray = sorted(set(_m[_sl]) - set(_keys))
        if _stray:
            raise KeyError(f"{SLIDES_YAML}: slide {_sl!r} {_field} names {_stray}, which are not its acquisitions")
    for _k in _keys:
        if _k in BLANK_REGION[_sl] and _k not in REGION_SUBSET[_sl]:
            raise KeyError(f"{SLIDES_YAML}: slide {_sl!r} declares a blank_region for {_k!r} without a regions subset")
        if _k not in FEATURE_DATASETS and _k not in SLIDE_FEATURE_DATASETS[_sl]:
            raise KeyError(f"{SLIDES_YAML}: acquisition {_k!r} of slide {_sl!r} has no feature_datasets entry")


def feature_dataset(slide, key):
    """The extraction dataset of acquisition `key` within `slide` (a per-slide entry wins)."""
    per_slide = SLIDE_FEATURE_DATASETS.get(slide, {})
    return per_slide[key] if key in per_slide else FEATURE_DATASETS[key]

# Declared blank borrowing (acquisition -> donor acquisition on the SAME slide).
BLANK_BORROW = {name: dict(v.get("blank_borrow") or {}) for name, v in _REG["slides"].items()}


def blank_borrow_args(slide):
    """`--blank-from ACQ=DONOR ...` for QC_09, from the registry; [] when none declared."""
    pairs = BLANK_BORROW.get(slide, {})
    return ["--blank-from", *[f"{a}={d}" for a, d in pairs.items()]] if pairs else []


def section_datasets(slide):
    """section name -> feature-matrix dataset key, derived from the slide."""
    return {name: a["dataset"]
            for a in acquisitions(slide)
            for name in a["regions"].values() if name != "Matrix"}


def datasets(slide):
    """Every feature-matrix dataset key of the slide, in acquisition order.

    Replaces the `DATASETS = ("dataset_a1", "dataset_a2")` module constant that
    several QC stages carried. That constant is why running them with
    `--slide SLIDE_B` measured the SLIDE_A slide and reported the answer under SLIDE_B's
    name -- it never failed, it just answered the wrong question.
    """
    return [a["dataset"] for a in acquisitions(slide)]


def blank_dataset(slide, blank="Matrix"):
    """The one feature-matrix dataset holding the slide's bare-matrix blank.

    Derived, because it is NOT a fixed property of the code: on SLIDE_A the blank
    lives in `run_2` (dataset_a2) while section A has none, and on SLIDE_B it
    is in the single acquisition alongside all four sections. Hardcoding
    `dataset_a2` made every other slide read SLIDE_A's blank.
    """
    holders = [a["dataset"] for a in acquisitions(slide)
               if blank in a["regions"].values()]
    if not holders:
        raise ValueError(f"slide {slide} has no {blank!r} region -- there is no "
                         f"blank on this slide and one cannot be borrowed from "
                         f"another run (different matrix, laser and tuning)")
    if len(holders) > 1:
        raise ValueError(f"slide {slide} has {blank!r} in {holders}; ambiguous")
    return holders[0]


def blank_pixels(slide, blank="Matrix"):
    """Pinned frame count of the blank. Report it: it bounds what the blank can say."""
    for a in acquisitions(slide):
        if blank in a["n_pixels"]:
            return a["n_pixels"][blank]
    raise ValueError(f"slide {slide} has no {blank!r} region")


def mz_range(slide):
    """(lower, upper) acquisition m/z window for the slide.

    Read from each acquisition's pinned `mz_range`, which is transcribed from the
    .tsf's own MzAcqRangeLower/Upper. Raises if the acquisitions disagree, because
    a slide whose members were acquired over different windows is not one
    comparable unit -- that is exactly why SLIDE_A (70-600) and SLIDE_B (50-900) are
    two slides and must never be pooled.
    """
    doc = _doc()
    seen = {}
    for key in SLIDES[slide]:
        r = doc[key].get("mz_range")
        if r is None:
            raise KeyError(f"{key!r} has no pinned mz_range in {REGIONS_YAML}; "
                           f"refusing to assume a window")
        seen[key] = (float(r[0]), float(r[1]))
    uniq = set(seen.values())
    if len(uniq) > 1:
        raise ValueError(f"slide {slide} spans multiple m/z windows {seen} -- "
                         f"these are not one analysis unit")
    return uniq.pop()


# Where each slide's results live. Scripts must NOT default an output directory to
# a specific slide: on 2026-08-07 an SLIDE_B run wrote into the SLIDE_A tree and
# overwrote SLIDE_A's QC_01, QC_02 and QC_04 notes, because 17 scripts hardcoded
# OUTDIR = .../<slide results dir>.
RESULTS_DIR = {name: PROJECT / v["results_dir"] for name, v in _REG["slides"].items()}

# Per-process override (2026-11-05). When MALDI_QC_RESULTS_DIR is set, results_dir(slide)
# returns that folder instead of the registered one, in this process and in every child it
# starts (children inherit the environment). It lets run_qc_stack.py rerun a slide's QC into a
# NEW folder without touching the registered results_dir, whose data/ later analyses read
# (matrix masks, pruned Leiden runs). It also redirects require_matrix_pruning() and
# check_mask_current(), so set it only on the command line of one stack run and never export it
# in a shell where analyses run. A relative value is resolved against the project root, as the
# paths in config/slides.yaml are. It is read at call time, not at import time.
RESULTS_DIR_ENV = "MALDI_QC_RESULTS_DIR"


def results_dir_override():
    """The override folder from MALDI_QC_RESULTS_DIR, or None when the variable is unset.

    Refuses a value that is a registered results_dir, contains one, or lies inside a
    registered results_dir's data/: each of those would write over records that other
    analyses read.
    """
    raw = os.environ.get(RESULTS_DIR_ENV, "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = PROJECT / p
    p = p.resolve()
    for name, reg in RESULTS_DIR.items():
        reg = reg.resolve()
        if p == reg or reg.is_relative_to(p) or p.is_relative_to(reg / "data"):
            raise ValueError(f"{RESULTS_DIR_ENV}={raw!r} resolves to {p}, which is, contains, or "
                             f"lies inside the data/ of the registered results dir of slide {name!r} "
                             f"({reg}); give a new folder")
    return p


def results_dir(slide):
    if slide not in RESULTS_DIR:
        raise KeyError(f"no results dir for slide {slide!r}")
    override = results_dir_override()
    return override if override is not None else RESULTS_DIR[slide]


def require_matrix_pruning(slide):
    """Refuse analysis that has not removed matrix first. Call at the top of every clustering,
    region, comparison or registration preparation.

    The project removes matrix before any such analysis (developmental Stage 2, runbook step 8):
    matrix PIXELS from the slide's own bare-matrix square (QC stack -> qc_matrix_proposed_mask.csv)
    and matrix-contaminated FEATURES (QC_06 -> qc_feature_contamination.csv). A single-ion tissue
    mask (NAA or any other ion) is never a substitute (2026-10-22): one ion can change with
    genotype or lesion and does not carry structure. A slide without a bare-matrix square cannot
    pass this check; that is a decision for the group, not something to work around.
    Returns the two table paths.
    """
    data = results_dir(slide) / "data"
    need = (data / "qc_matrix_proposed_mask.csv", data / "qc_feature_contamination.csv")
    missing = [str(p) for p in need if not p.exists()]
    if missing:
        raise SystemExit(f"slide {slide}: matrix has not been removed. Run "
                         f"`shared/scripts/onboarding/run_qc_stack.py --slide {slide}` first; missing: "
                         + ", ".join(missing))
    check_mask_current(data)
    return need


def check_mask_current(data):
    """The mask must have been built from the family table now on disk (revised QC_06, 2026-10-25).

    A mask whose rule.json carries `family_table_sha256` is checked against qc_matrix_family.csv
    and refused on a mismatch. A mask from an earlier rule (no hash; every slide before 2026-10-25)
    passes with a printed notice: those masks stay in use until the group approves a switch.
    """
    import hashlib
    import json
    rule = data / "qc_matrix_proposed_mask.rule.json"
    rj = json.loads(rule.read_text()) if rule.exists() else {}
    want = rj.get("family_table_sha256")
    if want is None:
        print(f"note: {data / 'qc_matrix_proposed_mask.csv'} was built by an earlier QC_06 rule "
              f"(no family hash); it stays in use until the group approves a re-run")
        return "legacy"
    fam = data / "qc_matrix_family.csv"
    have = hashlib.sha256(fam.read_bytes()).hexdigest() if fam.exists() else None
    if have != want:
        raise SystemExit(f"{data}: the matrix mask was built from family table {want[:12]}, but "
                         f"qc_matrix_family.csv is now {str(have)[:12]}; rebuild the mask in a new dated "
                         f"results directory before any analysis")
    return "current"


def slide_of(acquisition):
    """Which slide an acquisition belongs to.

    Raises when the acquisition holds more than one slide unit (declared region subsets,
    e.g. the 4 Nov water test): the answer is then not one slide, and returning the first
    match would put one key's output in the other key's folder.
    """
    owners = [sl for sl, keys in SLIDES.items() if acquisition in keys]
    if len(owners) > 1:
        raise KeyError(f"{acquisition!r} holds several slide units {owners}; name the slide "
                       f"(or pass --outdir) instead of deriving it from the acquisition")
    if owners:
        return owners[0]
    raise KeyError(f"{acquisition!r} belongs to no slide")


# Left-to-right plate order, for stable reporting. Matrix is a blank, not a section.
SECTION_ORDER = {name: list(v["section_order"]) for name, v in _REG["slides"].items()}

TSF_QUERY = ("SELECT f.Id, f.Time, f.NumPeaks, f.SummedIntensities, f.MaxIntensity,"
             " m.XIndexPos, m.YIndexPos, m.RegionNumber "
             "FROM Frames f JOIN MaldiFrameInfo m ON m.Frame = f.Id ORDER BY f.Id;")
TSF_COLUMNS = ["frame", "time", "npeaks", "tic", "maxint", "x", "y", "region"]


def _doc():
    return yaml.safe_load(REGIONS_YAML.read_text())["acquisitions"]


def acquisitions(slide):
    """Every acquisition making up `slide`, with its OWN region->name map."""
    if slide not in SLIDES:
        raise KeyError(f"unknown slide {slide!r}; known: {sorted(SLIDES)}")
    doc = _doc()
    out = []
    for key in SLIDES[slide]:
        if key not in doc:
            raise KeyError(f"{key!r} is not in {REGIONS_YAML}")
        a = doc[key]
        pinned = {int(r["region_number"]): r["name"] for r in a["regions"]}
        npx = {int(r["region_number"]): int(r["n_pixels"]) for r in a["regions"]}
        subset = REGION_SUBSET[slide].get(key)
        blank_rn = BLANK_REGION[slide].get(key)
        if subset is None:
            keep = list(pinned)                      # pinned (yaml) order, as before
        else:
            unknown = sorted(set(subset) - set(pinned))
            if unknown or len(set(subset)) != len(subset) or not subset:
                raise KeyError(f"slide {slide}: regions {subset} for {key!r} are empty, repeated or "
                               f"not pinned in {REGIONS_YAML} (pinned: {sorted(pinned)})")
            keep = [rn for rn in pinned if rn in subset]
        if blank_rn is not None and blank_rn not in keep:
            raise KeyError(f"slide {slide}: blank_region {blank_rn} of {key!r} is not in its regions {keep}")
        names = {rn: ("Matrix" if rn == blank_rn else pinned[rn]) for rn in keep}
        if blank_rn is not None and list(names.values()).count("Matrix") != 1:
            raise ValueError(f"slide {slide}: {key!r} would hold two regions named 'Matrix'")
        rec = {
            "key": key,
            "d_path": Path(a["d_path"]),
            "regions": names,
            "n_pixels": {names[rn]: npx[rn] for rn in keep},
        }
        # Extra fields (2026-11-06). `excluded`: RegionNumbers of this .d that belong to
        # another slide unit; every stage drops their frames and reads nothing from them.
        # Empty for every slide that declares no subset, so those slides behave as before.
        rec["subset"] = subset is not None
        rec["excluded"] = sorted(set(pinned) - set(keep))
        rec["pinned_names"] = {rn: pinned[rn] for rn in keep}
        rec["dataset"] = feature_dataset(slide, key)
        out.append(rec)
    return out


def keep_slide_regions(region_numbers, acq, what="frames"):
    """Boolean keep-mask over RegionNumbers read from `acq`'s .d.

    Drops the regions the slide declared as belonging to another slide unit
    (`acq["excluded"]`) and keeps the rest; a RegionNumber that is neither kept nor
    excluded is not pinned at all and raises, as frame_table always has.
    """
    import numpy as np
    rn = np.asarray(region_numbers).astype(int)
    unmapped = sorted(set(rn.tolist()) - set(acq["regions"]) - set(acq["excluded"]))
    if unmapped:
        raise ValueError(f"{acq['key']}: RegionNumber(s) {unmapped} in the {what} are not in "
                         f"{REGIONS_YAML}; refusing to guess a section name")
    return ~np.isin(rn, acq["excluded"])


def region_frame_ids(rows, acq):
    """RegionNumber -> frame ids for this slide's regions of `acq`, from (Frame, RegionNumber) rows.

    The sibling slide unit's regions are dropped before anything is read, so a stage that
    loops over the result never touches them. For a slide without a declared subset this
    returns every region, as the stages built it themselves before 2026-11-06.
    """
    reg = {}
    for fr, rn in rows:
        if int(rn) in acq["excluded"]:
            continue
        reg.setdefault(int(rn), []).append(int(fr))
    return reg


def reference_frame(reg):
    """The frame whose calibration sets the m/z index windows: the first frame of the
    lowest RegionNumber present (region 0 on every slide that declares no subset)."""
    return int(reg[min(reg)][0])


def region_map_arg(acq):
    """`--region-map 0=S1,2=Matrix` for a stage that reads the region map itself, given only
    when the slide declares a subset of this acquisition; [] otherwise, so the argv of
    every other slide is unchanged."""
    if not acq["subset"]:
        return []
    return ["--region-map", ",".join(f"{rn}={nm}" for rn, nm in acq["regions"].items())]


def parse_region_map(text, pinned):
    """Parse `--region-map` against the acquisition's pinned map (RegionNumber -> name).

    Returns (kept, excluded): kept RegionNumber -> name for this slide unit, excluded the
    pinned RegionNumbers that belong to another unit. Raises on a RegionNumber that is not
    pinned, so a typo cannot silently drop a section.
    """
    kept = {}
    for part in text.split(","):
        rn, _, nm = part.partition("=")
        rn = int(rn)
        if rn not in pinned or not nm:
            raise ValueError(f"--region-map {text!r}: RegionNumber {rn} is not pinned ({sorted(pinned)})")
        kept[rn] = nm
    return kept, sorted(set(pinned) - set(kept))


def expected_frames(slide):
    """Frame count the slide MUST have, summed from the pinned region table."""
    return sum(n for a in acquisitions(slide) for n in a["n_pixels"].values())


def _read_tsf(d_path):
    import subprocess
    tsf = Path(d_path) / "analysis.tsf"
    if not tsf.exists():
        raise FileNotFoundError(tsf)
    r = subprocess.run(["sqlite3", "-readonly", "-separator", "|", str(tsf), TSF_QUERY],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf8", "replace"))
    txt = r.stdout.decode("utf8", "replace")
    rows = [ln.split("|") for ln in txt.strip().splitlines() if ln]
    return pd.DataFrame(rows, columns=TSF_COLUMNS).astype(float)


def frame_table(slide):
    """Joint per-frame table for the whole slide: every acquisition, concatenated.

    Adds `run` (the acquisition key) and `name` (the section). Raises if any
    RegionNumber is absent from that acquisition's pinned map -- a silent
    placeholder is how a mis-scoped run stays invisible.
    """
    frames = []
    for a in acquisitions(slide):
        df = _read_tsf(a["d_path"])
        unmapped = sorted(set(df.region.astype(int)) - set(a["regions"]) - set(a["excluded"]))
        if unmapped:
            raise ValueError(f"{a['key']}: RegionNumber(s) {unmapped} not in "
                             f"{REGIONS_YAML}; refusing to guess a section name")
        if a["excluded"]:
            # frames of the sibling slide unit on this .d (declared subset): not this slide
            df = df[keep_slide_regions(df.region, a)].reset_index(drop=True)
        df["run"] = a["key"]
        df["name"] = df.region.astype(int).map(a["regions"])
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    # frame ids restart per acquisition, so they are only unique WITH the run
    out["uid"] = out["run"] + ":" + out["frame"].astype(int).astype(str)
    order = SECTION_ORDER.get(slide)
    if order:
        out["name"] = pd.Categorical(out["name"], order, ordered=True)
    return out


def tissue_sections(slide, blank="Matrix"):
    """Every section of the slide except the blank.

    Hardcoding this as ["B", "C", "D"] -- run_2's sections -- is what silently
    excluded section A from QC_02's report, QC_03 and QC_06 even after the frame
    tables were made joint. The tissue estimand is the SLIDE.
    """
    return [s for s in SECTION_ORDER[slide] if s != blank]


def check_coverage(df, slide, what="table"):
    """Raise unless `df` covers the whole slide. Call this before reporting."""
    want = expected_frames(slide)
    if len(df) != want:
        raise ValueError(f"{what}: {len(df):,} rows but slide {slide} has "
                         f"{want:,} frames -- this analysis is NOT joint")
    missing = set(s for s in SECTION_ORDER[slide]) - set(map(str, df["name"].unique()))
    if missing:
        raise ValueError(f"{what}: sections {sorted(missing)} absent from slide {slide}")
    return True
