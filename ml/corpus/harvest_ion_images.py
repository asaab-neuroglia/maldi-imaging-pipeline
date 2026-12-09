"""Harvest per-pixel ion images of public METASPACE datasets (annotations at FDR <= 10 %, all databases).

One compressed .npz per dataset, written atomically, skipped if present (resumable):
  ions      (n,) structured: formula, adduct, neutral_loss, chem_mod, mz, best_fdr, best_msm, databases
  images    (n, h, w) float32 first-isotope intensity in the original scale (exact 16-bit PNG decode;
            pixels outside the acquisition mask are 0)
  tic       (h, w) float32 total ion current per pixel (METASPACE diagnostic), NaN if absent
  mask      (h, w) bool pixels with a spectrum
Read-only, anonymous; standard library + numpy only.

Run: python harvest_ion_images.py <ids.txt> <outdir> [task_index n_tasks]
"""
import io, json, os, struct, sys, time, urllib.request, zlib
import numpy as np

GQL = "https://metaspace2020.org/graphql"
BASE = "https://metaspace2020.org"
HDR = {"Content-Type": "application/json", "User-Agent": "msi-survey-client"}
ANN_Q = """query($id:String!,$o:Int,$l:Int){allAnnotations(datasetFilter:{ids:$id},filter:{fdrLevel:0.1},
 offset:$o, limit:$l){sumFormula adduct neutralLoss chemMod mz fdrLevel msmScore database
 isotopeImages{url minIntensity maxIntensity}}}"""
DIAG_Q = """query($id:String!){dataset(id:$id){diagnostics{type images{key url format}}}}"""


def fetch(url, data=None, tries=6):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=HDR if data else {"User-Agent": HDR["User-Agent"]})
            return urllib.request.urlopen(req, timeout=180).read()
        except Exception as e:
            code = getattr(e, "code", None)
            if i == tries - 1 or (code is not None and 400 <= code < 500 and code != 429):
                raise
            print(f"  retry {i+1} {url[:80]}: {e}", file=sys.stderr)
            time.sleep(5 * 2 ** i)


def gql(q, v):
    d = json.loads(fetch(GQL, json.dumps({"query": q, "variables": v}).encode()))
    if "errors" in d:
        raise RuntimeError(d["errors"])
    return d["data"]


def _unfilter(z, h, stride, bpp):
    out = np.empty((h, stride), np.uint8)
    prev = np.zeros(stride, np.int32)
    for r in range(h):
        f, x = z[r, 0], z[r, 1:].astype(np.int32)
        if f == 0:
            cur = x
        elif f == 2:
            cur = (x + prev) & 255
        else:  # sub, average, paeth: sequential in the row
            cur = x.copy()
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                if f == 1:
                    p = a
                elif f == 3:
                    p = (a + b) >> 1
                else:
                    c = prev[i - bpp] if i >= bpp else 0
                    pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                    p = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (x[i] + p) & 255
        out[r] = cur
        prev = cur
    return out


def decode_png(raw):
    """Exact decode of METASPACE ion PNGs (grey or grey+alpha, 8 or 16 bit). Returns value in [0,1], alpha>0."""
    p, idat = 8, []
    while p < len(raw):
        n, = struct.unpack(">I", raw[p:p + 4]); t = raw[p + 4:p + 8]; d = raw[p + 8:p + 8 + n]; p += 12 + n
        if t == b"IHDR":
            w, h, bd, ct, _, _, il = struct.unpack(">IIBBBBB", d)
            if il:
                raise ValueError("interlaced PNG")
        elif t == b"IDAT":
            idat.append(d)
    ch = {0: 1, 4: 2, 2: 3, 6: 4}[ct]
    bpp = ch * bd // 8
    z = np.frombuffer(zlib.decompress(b"".join(idat)), np.uint8).reshape(h, w * bpp + 1)
    rows = z[:, 1:] if not z[:, 0].any() else _unfilter(z, h, w * bpp, bpp)
    v = np.ascontiguousarray(rows).view(">u2" if bd == 16 else np.uint8).reshape(h, w, ch).astype(np.float32)
    v /= (65535.0 if bd == 16 else 255.0)
    val = v[..., 0]
    alpha = v[..., -1] > 0 if ch in (2, 4) else np.ones((h, w), bool)
    return val, alpha


def harvest(ds_id, outdir):
    out = os.path.join(outdir, f"{ds_id}.npz")
    if os.path.exists(out):
        return "skip"
    anns, o = [], 0
    while True:
        page = gql(ANN_Q, {"id": ds_id, "o": o, "l": 1000})["allAnnotations"]
        anns += page
        o += 1000
        if len(page) < 1000:
            break
    best = {}
    for a in anns:
        if a["fdrLevel"] is None or a["fdrLevel"] > 0.1 or not a["isotopeImages"] or not a["isotopeImages"][0]["url"]:
            continue
        k = (a["sumFormula"], a["adduct"], a["neutralLoss"] or "", a["chemMod"] or "")
        b = best.get(k)
        if b is None:
            best[k] = dict(a, dbs={a["database"]})
        else:
            b["dbs"].add(a["database"])
            if (a["fdrLevel"], -a["msmScore"]) < (b["fdrLevel"], -b["msmScore"]):
                b.update({x: a[x] for x in ("fdrLevel", "msmScore", "isotopeImages")})
    keys = sorted(best)
    imgs, mask = [], None
    for k in keys:
        im = best[k]["isotopeImages"][0]
        url = im["url"] if im["url"].startswith("http") else BASE + im["url"]
        val, alpha = decode_png(fetch(url))
        lo, hi = float(im["minIntensity"]), float(im["maxIntensity"])
        x = (lo + val * (hi - lo)).astype(np.float32)
        x[~alpha] = 0
        imgs.append(x)
        mask = alpha if mask is None else (mask | alpha)
    tic = None
    try:
        for dg in gql(DIAG_Q, {"id": ds_id})["dataset"]["diagnostics"] or []:
            for im in dg["images"] or []:
                if im["key"] == "TIC" and im["format"] == "NPY":
                    tic = np.load(io.BytesIO(fetch(im["url"])), allow_pickle=False).astype(np.float32)
                elif im["key"] == "MASK" and im["format"] == "NPY":
                    mask = np.load(io.BytesIO(fetch(im["url"])), allow_pickle=False).astype(bool)
    except Exception as e:
        print(f"  {ds_id}: diagnostics unavailable: {e}", file=sys.stderr)
    shape = imgs[0].shape if imgs else (tic.shape if tic is not None else (0, 0))
    ions = np.array([(k[0], k[1], k[2], k[3], best[k]["mz"], best[k]["fdrLevel"], best[k]["msmScore"],
                      "|".join(sorted(best[k]["dbs"]))) for k in keys],
                    dtype=[("formula", "U64"), ("adduct", "U16"), ("neutral_loss", "U16"), ("chem_mod", "U32"),
                           ("mz", "f8"), ("best_fdr", "f4"), ("best_msm", "f4"), ("databases", "U200")])
    stack = np.stack(imgs) if imgs else np.zeros((0,) + shape, np.float32)
    if tic is None or tic.shape != shape:
        tic = np.full(shape, np.nan, np.float32)
    if mask is None or mask.shape != shape:
        mask = np.ones(shape, bool)
    tmp = out + ".part.npz"
    np.savez_compressed(tmp, ions=ions, images=stack, tic=tic, mask=mask)
    os.replace(tmp, out)
    return f"{len(keys)} ions {shape}"


def main():
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    outdir = sys.argv[2]
    ti, nt = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 1)
    os.makedirs(outdir, exist_ok=True)
    mine = ids[ti::nt]
    failed = []
    for i, d in enumerate(mine):
        t = time.time()
        try:
            r = harvest(d, outdir)
        except Exception as e:
            r = f"FAILED {e}"
            failed.append(d)
        print(f"[{ti}] {i+1}/{len(mine)} {d} {r} {time.time()-t:.1f}s", flush=True)
    if failed:
        with open(os.path.join(outdir, f"failed_task{ti}.txt"), "a") as f:
            f.write("\n".join(failed) + "\n")


if __name__ == "__main__":
    main()
