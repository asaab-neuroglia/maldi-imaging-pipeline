"""Refuse feature matrices built from a superseded metabolite list.

The 2026-10-26 list revision renamed or retired identities that cannot form the ions they were
annotated as (odd-chain "PC" read as [M-H]-, choline lipids), but every matrix built before it kept the old names,
and nothing stopped analyses from reading them. From 2026-10-29 the builder stamps each matrix with the list it used; this module checks that stamp
against the lists pinned in config/preservation_manifest.json.

    from shared.lib.core.feature_matrix_guard import check_feature_matrix
    check_feature_matrix(h5_path)          # raises StaleFeatureMatrixError

    venv/bin/python -m shared.lib.core.feature_matrix_guard <h5> [<h5> ...]   # report, exit 1 on any stale
"""
import hashlib
import json
import sys
from pathlib import Path

import h5py

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = PROJECT_ROOT / "config/preservation_manifest.json"
# lists that may define extraction identities; the HMDB workbook is an unrevised reference list and is not one of them
EXTRACTION_LISTS = ("config/metabolite_list_pipeline.xlsx", "config/metabolite_list_viewer_metaspace.xlsx",
                    "config/metabolite_list_curated.xlsx",
                    # LC-MS brain target lists, adopted 2026-12-05, revised with each LC-MS batch
                    "config/metabolite_list_lcms_brain.xlsx", "config/metabolite_list_lcms_brain_dhb_positive.csv",
                    # DHB lipid list of the Fusar-Bassini atlas, corrected and pinned 2026-12-05
                    "config/lipid_list_positive_dhb_all_adducts.csv")


class StaleFeatureMatrixError(RuntimeError):
    pass


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def list_provenance(list_path):
    """Attributes the builder writes: the list path relative to the project and its sha256."""
    p = Path(list_path).resolve()
    rel = str(p.relative_to(PROJECT_ROOT)) if p.is_relative_to(PROJECT_ROOT) else str(p)
    return {"metabolite_list_path": rel, "metabolite_list_sha256": file_sha256(p)}


def pinned_list_hashes():
    """sha256 of each extraction list as pinned in the preservation manifest; the file on disk must match its pin."""
    entries = {e["path"]: e["sha256"] for e in json.loads(MANIFEST.read_text())["entries"]
               if e["path"] in EXTRACTION_LISTS}
    for rel, sha in entries.items():
        if file_sha256(PROJECT_ROOT / rel) != sha:
            raise StaleFeatureMatrixError(f"{rel} differs from its pin in {MANIFEST.name}; re-pin or restore it first")
    return entries


def check_feature_matrix(h5_path):
    """Raise unless the matrix carries a list stamp equal to the current pin of that list."""
    with h5py.File(h5_path, "r") as f:
        rel = f.attrs.get("metabolite_list_path")
        sha = f.attrs.get("metabolite_list_sha256")
    if rel is None or sha is None:
        raise StaleFeatureMatrixError(
            f"{h5_path}: no metabolite-list stamp, so it predates 2026-10-29 and was built from a list that may carry "
            "superseded identities; rebuild it with shared/lib/spatial/build_feature_matrix.py")
    pins = pinned_list_hashes()
    if rel not in pins:
        raise StaleFeatureMatrixError(f"{h5_path}: built from {rel}, which is not a pinned extraction list")
    if sha != pins[rel]:
        raise StaleFeatureMatrixError(f"{h5_path}: built from an earlier version of {rel} (sha256 {sha[:12]}, "
                                      f"current {pins[rel][:12]}); rebuild it")
    return rel, sha


def main(paths):
    bad = 0
    for p in paths:
        try:
            rel, sha = check_feature_matrix(p)
            print(f"OK     {p}  ({rel} {sha[:12]})")
        except StaleFeatureMatrixError as e:
            bad += 1
            print(f"STALE  {e}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
