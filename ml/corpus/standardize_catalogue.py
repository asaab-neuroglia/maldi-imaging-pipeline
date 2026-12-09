"""Standardize the free-text metadata of the METASPACE brain catalogue (and our own uploads) for the level-1 model.

Input:  <catalogue>/brain_annotated.csv (public) and a catalogue of own datasets with the same columns
        plus, when given, extra own rows with the same columns.
Output: <outdir>/catalogue_std.csv   one row per dataset, the raw columns plus the standardized ones below
        <outdir>/audit_<field>.csv   every distinct raw value with its standardized value and its count, for checking

Standardized columns
  matrix_std        DHB, DAN, CHCA, DHAP, 9AA, NEDC, norharmane, BPYN, THAP, FMP10, none, ice, metal, other, unknown
  application_std   robotic_spray, vibrational_spray (ImagePrep), sublimation, manual_spray, none, other, unknown
  sprayer_std       HTX, SunCollect, SMALDIPrep, ImagePrep, iMatrixSpray, other_robot, unknown (spray rows only)
  source_std        MALDI, AP_MALDI, MALDI2, IR_MALDESI, DESI, other
  analyzer_std      Orbitrap, FTICR, timsTOF, TOF, other
  organism_std      mouse, rat, human, other
  stabilisation_std fresh_frozen, embedded_frozen, fixed, FFPE, other, unknown
  solvent_organic   main organic solvents joined by '+', in order of share (MeOH, ACN, EtOH, acetone, CHCl3, DMF, ...)
  water_pct         water share of the solvent in percent; water_inferred = 1 when it was taken as 100 minus the
                    stated organic share ("70% ACN" -> 30)
  acid              TFA, FA, HCl, acetic, ammonium, none (none stated)
  lab               METASPACE group, else submitter
  year, log_pixels, log_rp200, pixel_um, n_hmdb (FDR 10 %, HMDB), n_max (FDR 10 %, best database)
Standard library and pandas only.
Run: python standardize_catalogue.py <brain_annotated.csv> <own_catalogue.csv>[,<more.csv>] <outdir>
"""
import json, math, os, re, sys
import numpy as np
import pandas as pd


def has(s, *pats):
    return any(re.search(p, s, re.I) for p in pats)


def matrix_std(v):
    s = str(v) if pd.notna(v) else ""
    if not s: return "unknown"
    if has(s, r"^none$", r"^no matrix", r"^n/?a$", r"matrix.?free"): return "none"
    if has(s, r"NEDC", r"naphthyl\)?ethylenediamine"): return "NEDC"
    if has(s, r"\bDHB\b", r"2,5-dihydroxybenzoic"): return "DHB"
    if has(s, r"\bDAN\b", r"diaminonaphthalene"): return "DAN"
    if has(s, r"CHCA", r"HCCA", r"cyano-4-hydroxycinnamic"): return "CHCA"
    if has(s, r"DHAP?\b", r"dihydroxyacetophenone"): return "DHAP"
    if has(s, r"9-?\s?AA\b", r"9-aminoacridine"): return "9AA"
    if has(s, r"norharmane"): return "norharmane"
    if has(s, r"BPYN"): return "BPYN"
    if has(s, r"THAP", r"trihydroxyacetophenone"): return "THAP"
    if has(s, r"FMP-?10"): return "FMP10"
    if has(s, r"^ice"): return "ice"
    if has(s, r"gold", r"silver", r"\bAu\b", r"\bAg\b"): return "metal"
    return "other"


def application_std(v, source):
    s = str(v) if pd.notna(v) else ""
    if has(str(source), r"DESI", r"DEFFI", r"LAESI", r"SIMS", r"REIMS"): return "none"
    if not s: return "unknown"
    if has(s, r"sublim", r"SubliMATE", r"iMLayer"): return "sublimation"
    if has(s, r"ImagePrep"): return "vibrational_spray"
    if has(s, r"HTX", r"TM.?sprayer", r"robot", r"SunCollect", r"SunChrom", r"SMALDI.?Prep", r"iMatrixSpray",
           r"automat", r"homebuilt", r"M5", r"M3"): return "robotic_spray"
    if has(s, r"airbrush", r"manual", r"hand"): return "manual_spray"
    if has(s, r"^none$", r"^no\b", r"DESI"): return "none"
    if has(s, r"spray"): return "robotic_spray" if has(s, r"sprayer") else "other"
    return "other"


def sprayer_std(v):
    s = str(v) if pd.notna(v) else ""
    if has(s, r"HTX", r"TM.?sprayer", r"\bM5\b", r"\bM3"): return "HTX"
    if has(s, r"SunCollect", r"SunChrom"): return "SunCollect"
    if has(s, r"SMALDI.?Prep"): return "SMALDIPrep"
    if has(s, r"ImagePrep"): return "ImagePrep"
    if has(s, r"iMatrixSpray"): return "iMatrixSpray"
    if has(s, r"robot", r"automat", r"homebuilt", r"sprayer"): return "other_robot"
    return "unknown"


def source_std(v):
    s = str(v) if pd.notna(v) else ""
    if has(s, r"MALDI.?2"): return "MALDI2"
    if has(s, r"MALDESI"): return "IR_MALDESI"
    if has(s, r"DESI", r"DEFFI"): return "DESI"
    if has(s, r"AP.?S?MALDI", r"APMALDI"): return "AP_MALDI"
    if has(s, r"MALDI"): return "MALDI"
    return "other"


def analyzer_std(v):
    s = str(v) if pd.notna(v) else ""
    if has(s, r"MALDI.?2"): return "timsTOF"
    if has(s, r"timsTOF"): return "timsTOF"
    if has(s, r"Orbitrap", r"Exploris", r"Q.?Exactive", r"Lumos"): return "Orbitrap"
    if has(s, r"FT.?ICR", r"\d+\s?T\b", r"FTMS", r"solariX", r"scimaX"): return "FTICR"
    if has(s, r"TOF", r"Synapt", r"MRT"): return "TOF"
    return "other"


def organism_std(v):
    s = str(v) if pd.notna(v) else ""
    if has(s, r"\|"): return "other"
    if has(s, r"mus musculus", r"\bmouse\b", r"\bmice\b"): return "mouse"
    if has(s, r"rattus", r"\brat\b"): return "rat"
    if has(s, r"homo sapiens", r"\bhuman\b"): return "human"
    return "other"


def stabilisation_std(v):
    s = str(v) if pd.notna(v) else ""
    if not s or has(s, r"^none$"): return "unknown"
    if has(s, r"FFPE", r"paraffin"): return "FFPE"
    if has(s, r"PFA", r"formalin", r"fixed", r"paraformaldehyde"): return "fixed"
    if has(s, r"CMC", r"OCT", r"gelatin", r"HPMC", r"embedded", r"sucrose"): return "embedded_frozen"
    if has(s, r"frozen", r"freez", r"\bFF\b", r"snap"): return "fresh_frozen"
    return "other"


ORG = [("MeOH", r"MeOH|methanol"), ("ACN", r"ACN|acetonitril\w*"), ("EtOH", r"EtOH|(?<![mM])ethanol"),
       ("acetone", r"aceton(?!itril)\w*"), ("CHCl3", r"CHCl3|chloroform"), ("DMF", r"DMF"), ("IPA", r"IPA|isopropanol"),
       ("THF", r"THF"), ("water", r"H2O|H20|water")]
ACIDS = [("TFA", r"TFA|trifluoroacetic"), ("FA", r"formic|\bFA\b"), ("HCl", r"(?-i:(?<![A-Za-z])HCl)"), ("acetic", r"acetic"),
         ("ammonium", r"ammonium|NH4")]
NUM = r"(\d+(?:\.\d+)?)"


def solvent_std(v):
    """Returns (organic, water_pct, water_inferred, acid, parse_note)."""
    s = str(v) if pd.notna(v) else ""
    s = s.replace("：", ":").replace("*", "").strip()
    if not s or has(s, r"^none$", r"^standard$", r"^n/?a$"):
        return "", np.nan, 0, "", "no solvent stated"
    acid = "+".join(n for n, p in ACIDS if re.search(p, s, re.I)) or "none"
    # drop additive phrases so that their numbers are not read as solvent shares
    t = re.sub(NUM + r"\s*(%|mM|mmol\w*|M)?\s*(v/v)?\s*(" + "|".join(p for _, p in ACIDS) + r")", " ", s, flags=re.I)
    t = re.sub(r"(" + "|".join(p for _, p in ACIDS) + r")\s*" + NUM + r"?\s*%?", " ", t, flags=re.I)
    t = re.sub(r"\(\s*v/v\s*\)|v/v", " ", t, flags=re.I)
    # every solvent name with its position
    names = []
    for n, p in ORG:
        for m in re.finditer(p, t, re.I):
            names.append((m.start(), m.end(), n))
    names.sort()
    if not names:
        return "", np.nan, 0, acid, "no solvent name"
    share = {}
    # form 1: "70% ACN" or "ACN 70%"
    for a, b, n in names:
        before = re.search(NUM + r"\s*%\s*$", t[:a])
        after = re.match(r"^\s*" + NUM + r"\s*%", t[b:])
        if before: share[n] = share.get(n, 0) + float(before.group(1))
        elif after and n not in share: share[n] = float(after.group(1))
    if not share:
        # form 2: ratios "MeOH:ACN:H2O 70:25:5", "70/25/5 MeOH/ACN/water", "Ethanol/Water (70:30)", "9:1 MeOH:H2O"
        bare = t
        for a, b, _ in names:
            bare = bare[:a] + " " * (b - a) + bare[b:]
        nums = [float(x) for x in re.findall(r"(?<![\d.])" + NUM + r"(?![\d.]*\s*%)", bare)]
        order = [n for _, _, n in names]
        if len(nums) == len(order) and len(nums) > 1 and sum(nums) > 0:
            share = {n: 100 * x / sum(nums) for n, x in zip(order, nums)}
    inferred = 0
    orgs = [n for _, _, n in names if n != "water"]
    if share:
        if "water" not in share:
            tot = sum(share.values())
            if tot < 100 and len([n for n in share if n != "water"]) >= 1 and len(set(orgs)) == len(share):
                share["water"] = 100 - tot; inferred = 1
            elif tot >= 99.5:
                share["water"] = 0.0
        water = share.get("water", np.nan)
        org = "+".join(sorted((n for n in share if n != "water"), key=lambda n: -share[n]))
        return org, round(water, 1) if pd.notna(water) else np.nan, inferred, acid, "parsed"
    org = "+".join(dict.fromkeys(orgs))
    if len(names) == 1 and orgs:      # a single organic with no number, e.g. "acetone"
        return org, np.nan, 0, acid, "single solvent, no share"
    return org, np.nan, 0, acid, "names without shares"


def hmdb(js, key="HMDB"):
    try:
        d = json.loads(js)
    except Exception:
        return np.nan
    return d.get(key, np.nan)


def main(public_csv, own_csvs, outdir):
    os.makedirs(outdir, exist_ok=True)
    pub = pd.read_csv(public_csv); pub["corpus"] = "public"
    own = pd.concat([pd.read_csv(p) for p in own_csvs.split(",")], ignore_index=True); own["corpus"] = "own"
    c = pd.concat([pub, own], ignore_index=True)
    c["matrix_std"] = c["matrix"].map(matrix_std)
    c["application_std"] = [application_std(a, s) for a, s in zip(c["matrix_application"], c["source"])]
    c["sprayer_std"] = np.where(c["application_std"].str.contains("spray"), c["matrix_application"].map(sprayer_std), "")
    c["source_std"] = c["source"].map(source_std)
    c["analyzer_std"] = [("timsTOF" if source_std(s) == "MALDI2" and has(str(a), "tims") else analyzer_std(a))
                         for a, s in zip(c["analyzer"], c["source"])]
    c["organism_std"] = c["organism"].map(organism_std)
    c["stabilisation_std"] = c["stabilisation"].map(stabilisation_std)
    sol = c["solvent"].map(solvent_std)
    c["solvent_organic"] = [x[0] for x in sol]; c["water_pct"] = [x[1] for x in sol]
    c["water_inferred"] = [x[2] for x in sol]; c["acid"] = [x[3] for x in sol]; c["solvent_note"] = [x[4] for x in sol]
    c.loc[c["matrix_std"].isin(["none", "ice", "metal"]), ["solvent_organic", "water_pct", "acid"]] = ["", np.nan, ""]
    c["lab"] = c["group"].where(c["group"].notna() & (c["group"].astype(str).str.strip() != ""), c["submitter"])
    c["lab"] = c["lab"].fillna("unknown").astype(str)
    c["year"] = pd.to_datetime(c["upload"], errors="coerce", utc=True).dt.year
    c.loc[c["corpus"] == "own", "year"] = 2026
    c["pixel_um"] = c["pixel_um_x"]
    c["log_pixels"] = np.log10(c["pixel_count"].astype(float))
    c["log_rp200"] = np.log10(c["rp200"].astype(float))
    c["n_hmdb"] = c["n_fdr10_by_db"].map(hmdb) if "n_fdr10_by_db" in c else np.nan
    c["n_max"] = c["n_fdr10_max"]
    c.to_csv(os.path.join(outdir, "catalogue_std.csv"), index=False)
    for raw, std in [("matrix", "matrix_std"), ("matrix_application", "application_std"), ("source", "source_std"),
                     ("analyzer", "analyzer_std"), ("organism", "organism_std"), ("stabilisation", "stabilisation_std")]:
        (c.groupby([raw, std], dropna=False).size().rename("n").reset_index()
         .sort_values("n", ascending=False).to_csv(os.path.join(outdir, f"audit_{std}.csv"), index=False))
    (c.groupby(["solvent", "solvent_organic", "water_pct", "water_inferred", "acid", "solvent_note"], dropna=False)
     .size().rename("n").reset_index().sort_values("n", ascending=False)
     .to_csv(os.path.join(outdir, "audit_solvent.csv"), index=False))
    print(len(c), "datasets;", (c.corpus == "own").sum(), "own")
    for col in ["matrix_std", "application_std", "sprayer_std", "source_std", "analyzer_std", "organism_std",
                "stabilisation_std", "acid", "solvent_note"]:
        print(col, c[col].value_counts().to_dict())
    print("water_pct known", int(c["water_pct"].notna().sum()), "inferred", int(c["water_inferred"].sum()),
          "| n_hmdb known", int(c["n_hmdb"].notna().sum()), "| labs", c["lab"].nunique())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
