"""Catalogue of every public METASPACE dataset with full metadata (v1 and v2), geometry and raw size.

Anonymous, read-only GraphQL; nothing is uploaded. Writes a dated directory:
  catalogue_raw.json.gz   every record as returned
  catalogue.csv           one flat row per dataset (pixels, raw GB, matrix, instrument, tissue, ...)

Run: venv/bin/python ml/corpus/harvest_catalogue.py [outdir]
"""
import csv, gzip, json, sys, time, urllib.request
from pathlib import Path

URL = "https://metaspace2020.org/graphql"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else
           "outputs/ml_corpus/catalogue")
Q = """query($o:Int,$l:Int){allDatasets(filter:{}, offset:$o, limit:$l, orderBy:ORDER_BY_DATE, sortingOrder:ASCENDING){
 id name uploadDT polarity ionisationSource analyzer{type resolvingPower(mz:200)} organism organismPart condition
 growthConditions maldiMatrix metadataType isPublic status submitter{name} group{shortName name}
 principalInvestigator{name} projects{name publicationStatus} metadataJson metadataV2Json acquisitionGeometry
 sizeHash databases{name version} annotationCounts{dbName counts{level n}}}}"""


def gql(q, v, tries=5):
    for i in range(tries):
        try:
            r = urllib.request.Request(URL, data=json.dumps({"query": q, "variables": v}).encode(),
                                       headers={"Content-Type": "application/json",
                                                "User-Agent": "msi-survey-client"})
            d = json.load(urllib.request.urlopen(r, timeout=300))
            if "errors" in d:
                raise RuntimeError(d["errors"])
            return d["data"]
        except Exception as e:  # network hiccups: back off and retry
            print(f"retry {i+1}: {e}", file=sys.stderr)
            time.sleep(10 * (i + 1))
    raise SystemExit("query failed")


def v2(m, *path):
    for p in path:
        if not isinstance(m, dict):
            return None
        m = m.get(p)
    if isinstance(m, dict):
        return m.get("value_label") or m.get("value_free_text")
    return m


def flat(x):
    m1 = (json.loads(x["metadataJson"] or "null") or {})
    m2 = (json.loads(x["metadataV2Json"] or "null") or {})
    doc = m2.get("document") or {}
    sp, ms = m1.get("Sample_Preparation") or {}, m1.get("MS_Analysis") or {}
    sd = m1.get("Sample_Information") or {}
    geo = (json.loads(x["acquisitionGeometry"] or "null") or {})
    size = (json.loads(x["sizeHash"] or "null") or {})
    px = (ms.get("Pixel_Size") or {})
    ann = {}
    for a in x["annotationCounts"] or []:
        for c in a["counts"]:
            if c["level"] == 10:
                ann[a["dbName"]] = c["n"]
    return {
        "dataset_id": x["id"], "name": x["name"], "upload": x["uploadDT"],
        "polarity": x["polarity"], "source": x["ionisationSource"],
        "analyzer": (x["analyzer"] or {}).get("type"),
        "rp200": (x["analyzer"] or {}).get("resolvingPower"),
        "organism": x["organism"], "organism_part": x["organismPart"], "condition": x["condition"],
        "matrix": x["maldiMatrix"], "matrix_application": sp.get("MALDI_Matrix_Application"),
        "solvent": sp.get("Solvent"), "stabilisation": sp.get("Sample_Stabilisation"),
        "tissue_modification": sp.get("Tissue_Modification"),
        "sex": sd.get("Sex"), "v2_organism": v2(doc, "sample", "organism"),
        "v2_site": v2(doc, "sample", "anatomical_site_coarse"),
        "v2_site_fine": v2(doc, "sample", "anatomical_site"),
        "v2_disease": v2(doc, "sample", "disease"), "v2_sample_type": v2(doc, "sample", "sample_type"),
        "v2_instrument": v2(doc, "acquisition", "instrument_model", "user_value"),
        "v2_matrix": v2(doc, "acquisition", "maldi_matrix"),
        "pixel_um_x": px.get("Xaxis"), "pixel_um_y": px.get("Yaxis"),
        "pixel_count": geo.get("pixel_count"),
        "grid_x": (geo.get("acquisition_grid") or {}).get("count_x"),
        "grid_y": (geo.get("acquisition_grid") or {}).get("count_y"),
        "raw_gb": round(((size.get("imzml_size") or 0) + (size.get("ibd_size") or 0)) / 1e9, 3) if size else None,
        "group": (x["group"] or {}).get("shortName"), "submitter": (x["submitter"] or {}).get("name"),
        "pi": (x["principalInvestigator"] or {}).get("name"),
        "projects": " | ".join(p["name"] for p in x["projects"] or []),
        "published": " | ".join(sorted({p["publicationStatus"] for p in x["projects"] or []})),
        "databases": " | ".join(f'{d["name"]}-{d["version"]}' for d in x["databases"] or []),
        "n_fdr10_by_db": json.dumps(ann, sort_keys=True), "n_fdr10_max": max(ann.values(), default=0),
        "has_v2": bool(doc),
    }


def main():
    if (OUT / "catalogue_raw.json.gz").exists() and not (OUT / "catalogue.csv").exists():
        recs = json.load(gzip.open(OUT / "catalogue_raw.json.gz", "rt"))  # flatten a saved snapshot
        return write(recs, None)
    OUT.mkdir(parents=True, exist_ok=False)
    total = gql("{countDatasets(filter:{})}", {})["countDatasets"]
    recs, o, page = [], 0, 250
    while o < total + page:
        d = gql(Q, {"o": o, "l": page})["allDatasets"]
        if not d:
            break
        recs += d
        o += page
        print(f"{len(recs)}/{total}", file=sys.stderr)
    with gzip.open(OUT / "catalogue_raw.json.gz", "wt") as f:
        json.dump(recs, f)
    write(recs, total)


def write(recs, total):
    rows = [flat(x) for x in recs]
    seen = set(); rows = [r for r in rows if not (r["dataset_id"] in seen or seen.add(r["dataset_id"]))]
    with open(OUT / "catalogue.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"count reported {total}, records {len(recs)}, unique {len(rows)}")


if __name__ == "__main__":
    main()
