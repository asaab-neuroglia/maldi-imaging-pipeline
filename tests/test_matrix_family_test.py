"""The revised QC_06 matrix-family test and mask (decision of 2026-10-25).

Unit checks of the pieces whose failure would change a mask silently: isotope grouping (the [InCl3]-
and [SnCl3]- envelopes must stay apart), k chosen from the deep-interior target, the edge rule, and
the refusals that keep an existing mask from being overwritten. One regression test reproduces the
calibration family and k on a real slide where the calibration table is on disk (outputs/ is
gitignored, so it skips elsewhere).
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding import matrix_family_test as MF  # noqa: E402
from shared.scripts.onboarding import slide as SL  # noqa: E402

BUILDER = PROJECT / "shared/scripts/onboarding/build_matrix_mask.py"
CAL = PROJECT / "outputs/matrix_family_calibration"


# ------------------------------------------------------------------ isotope groups
def test_incl3_and_sncl3_envelopes_stay_apart():
    incl3 = [219.8103, 221.8075, 223.8049, 225.8057]          # [InCl3]-
    sncl3 = [220.8083, 222.8068, 224.8065, 226.8048, 228.8026]  # [SnCl3]-
    g = MF.isotope_groups(incl3 + sncl3)
    assert len(set(g[:4])) == 1 and len(set(g[4:])) == 1
    assert g[0] != g[4], "[InCl3]- and [SnCl3]- differ by 1.0015 Da and must not be joined by a 13C link"


def test_incl4_envelope_is_one_group():
    incl4 = [252.7802, 254.7797, 256.7769, 258.7740, 260.7711]
    assert len(set(MF.isotope_groups(incl4))) == 1


def test_13c_link_only_above_defect_floor():
    organic = MF.isotope_groups([300.1000, 301.103355])
    halide = MF.isotope_groups([300.7000, 301.703355])   # defect -0.30: no 13C link
    assert organic[0] == organic[1]
    assert halide[0] != halide[1]


def test_library_conflicts_are_reported_not_joined():
    mz = np.array([219.8103, 221.8075, 220.8083, 222.8068])
    g = MF.isotope_groups(mz)
    lib = {"[SnCl3]-": [(219.8103, 0.01), (220.8083, 0.5), (222.8068, 1.0)]}
    joined, conflicts = MF.library_override(mz, g, lib)
    assert conflicts and conflicts[0]["envelope"] == "[SnCl3]-"
    assert len(set(joined[[0, 2]])) == 1          # what a join would do ...
    assert g[0] != g[2]                            # ... and the spacing groups it does not touch


# ------------------------------------------------------------------ synthetic pixel table
def synthetic(n_side=120, seed=0):
    """One square section with a 3-px matrix rim and an interior blob, plus a bare square."""
    rng = np.random.default_rng(seed)
    rows, cols = np.mgrid[0:n_side, 0:n_side]
    rows, cols = rows.ravel(), cols.ravel()
    edge = np.minimum.reduce([rows, cols, n_side - 1 - rows, n_side - 1 - cols])
    dist = edge * 20.0 + 20.0
    rim = edge < 3
    blob = ((rows - 60) ** 2 + (cols - 60) ** 2) < 9
    px = pd.DataFrame({"run": "r", "region": "S", "col": cols, "row": rows, "dist_um": dist})
    sq = pd.DataFrame({"run": "r", "region": "matrix", "col": np.arange(100) + 500, "row": 0,
                       "dist_um": 20.0})
    px = pd.concat([px, sq], ignore_index=True)
    on = np.r_[rim | blob, np.ones(100, bool)]
    mz = [184.8421, 186.8392, 330.8413, 236.8139]          # two groups: InCl2 envelope, and two singles
    for m in mz:
        px[f"mz_{m:.4f}"] = (rng.random(len(px)) * 10 + on * 1000).astype(np.float32)
    return px, np.array(mz)


def test_edge_rule_keeps_rim_and_returns_interior_blob():
    px, _ = synthetic()
    reg = px.region.to_numpy()
    rows, cols = px.row.to_numpy(), px.col.to_numpy()
    edge = np.minimum.reduce([rows, cols, 119 - rows, 119 - cols])
    rim = (reg == "S") & (edge < 3)
    blob = (reg == "S") & (((rows - 60) ** 2 + (cols - 60) ** 2) < 9)
    flag = rim | blob | (reg == "matrix")
    kept = MF.edge_rule(px, flag)
    assert kept[rim].all()
    assert not kept[blob].any(), "an interior component not reaching the raster edge must return to tissue"
    assert kept[reg == "matrix"].all(), "the bare square is never subject to the edge rule"


def test_k_from_target_is_the_smallest_meeting_t():
    px, mz = synthetic()
    pt = MF.PixelTable(px, mz)
    cnt = np.zeros(len(px), np.int16)
    deep_idx = np.flatnonzero(pt.deep)
    cnt[deep_idx[:20]] = 1      # 20 deep pixels with one vote
    cnt[deep_idx[:2]] = 2       # 2 of them with two votes
    n_deep = len(deep_idx)
    assert MF.k_from_target(pt, cnt, 4, target=21 / n_deep) == 1
    assert MF.k_from_target(pt, cnt, 4, target=5 / n_deep) == 2
    assert MF.k_from_target(pt, cnt, 4, target=0.0) == 3


def test_group_votes_count_groups_not_isotopologues():
    px, mz = synthetic()
    pt = MF.PixelTable(px, mz)
    grp = MF.renumber(MF.isotope_groups(mz))
    members = np.arange(len(mz))
    g_cnt, n_g = MF.vote_counts(pt, members, grp, "group")
    i_cnt, n_i = MF.vote_counts(pt, members, grp, "isotopologue")
    assert n_g == 3 and n_i == 4
    assert g_cnt.max() <= 3 < i_cnt.max() + 1


# ------------------------------------------------------------------ refusals
def _family_dir(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "qc_matrix_family.csv").write_text("mz,family\n1.0,True\n")
    (data / "qc_matrix_family_pixels.parquet").write_bytes(b"placeholder")
    return data


def _run_builder(root):
    return subprocess.run([sys.executable, str(BUILDER), "--root", str(root), "--out", "qc_matrix_proposed_mask.csv"],
                          cwd=str(PROJECT), capture_output=True, text=True)


def test_builder_refuses_to_overwrite_a_legacy_mask(tmp_path):
    data = _family_dir(tmp_path)
    (data / "qc_matrix_proposed_mask.csv").write_text("region,col,row,matrix_flag\n")
    (data / "qc_matrix_proposed_mask.rule.json").write_text(json.dumps({"form": "per_ion_deep_p99"}))
    r = _run_builder(tmp_path)
    assert r.returncode != 0 and "REFUSING" in (r.stderr + r.stdout)


def test_builder_refuses_on_family_hash_mismatch(tmp_path):
    data = _family_dir(tmp_path)
    (data / "qc_matrix_proposed_mask.csv").write_text("region,col,row,matrix_flag\n")
    (data / "qc_matrix_proposed_mask.rule.json").write_text(json.dumps(
        {"form": "family_group_vote", "family_table_sha256": "0" * 64,
         "settings": {"deep_target": 0.005, "votes": "group", "k_override": None, "excluded_mz": []}}))
    r = _run_builder(tmp_path)
    assert r.returncode != 0 and "REFUSING" in (r.stderr + r.stdout)


def test_builder_is_a_noop_when_the_mask_is_current(tmp_path):
    data = _family_dir(tmp_path)
    sha = hashlib.sha256((data / "qc_matrix_family.csv").read_bytes()).hexdigest()
    (data / "qc_matrix_proposed_mask.csv").write_text("region,col,row,matrix_flag\n")
    (data / "qc_matrix_proposed_mask.rule.json").write_text(json.dumps(
        {"form": "family_group_vote", "family_table_sha256": sha,
         "settings": {"deep_target": 0.005, "votes": "group", "k_override": None, "excluded_mz": []}}))
    r = _run_builder(tmp_path)
    assert r.returncode == 0 and "is current" in r.stdout


def test_pruning_check_follows_the_family_hash(tmp_path):
    data = tmp_path
    (data / "qc_matrix_family.csv").write_text("mz,family\n1.0,True\n")
    assert SL.check_mask_current(data) == "legacy"
    sha = hashlib.sha256((data / "qc_matrix_family.csv").read_bytes()).hexdigest()
    (data / "qc_matrix_proposed_mask.rule.json").write_text(json.dumps({"family_table_sha256": sha}))
    assert SL.check_mask_current(data) == "current"
    (data / "qc_matrix_family.csv").write_text("mz,family\n2.0,True\n")
    with pytest.raises(SystemExit):
        SL.check_mask_current(data)


# ------------------------------------------------------------------ regression on a real slide
@pytest.mark.skipif(not (CAL / "reference_slide" / "pixels.parquet").exists(),
                    reason="calibration pixel table not on disk")
def test_reproduces_calibration_family_and_k_on_reference_slide():
    px = pd.read_parquet(CAL / "reference_slide" / "pixels.parquet")
    ions = pd.read_csv(CAL / "reference_slide" / "ions.csv")
    pt = MF.PixelTable(px, ions.mz)
    fam, summ = MF.score_family(pt, ions, with_screens=False)
    assert summ["family_n"] == 44 and summ["family_groups"] == 20
    assert MF.build_mask(pt, fam)["k"] == 8


def test_survey_refuses_a_directory_with_earlier_rule_outputs(tmp_path):
    from shared.scripts.onboarding.qc_matrix_specificity_survey import refuse_existing_outputs
    refuse_existing_outputs(tmp_path)                                   # empty: allowed
    (tmp_path / "qc_matrix_specificity.csv").write_text("mz,matrix_specific\n")
    with pytest.raises(SystemExit):                                     # earlier rule, no family table
        refuse_existing_outputs(tmp_path)
    (tmp_path / "qc_matrix_family.csv").write_text("mz,family\n1.0,True\n")
    sha = hashlib.sha256((tmp_path / "qc_matrix_family.csv").read_bytes()).hexdigest()
    refuse_existing_outputs(tmp_path, sha)                              # same family: allowed
    with pytest.raises(SystemExit):
        refuse_existing_outputs(tmp_path, "0" * 64)                     # different family
