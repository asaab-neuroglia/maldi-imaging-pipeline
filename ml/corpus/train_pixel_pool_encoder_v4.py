"""Pixel encoder, version 4, on the one pool of brain pixels with surroundings (build_pixel_pool_v2.py), agnostic to
runs: the network sees a pixel as a set of signals (m/z token, value in the pixel, mean value in the window of
half-width 100 um around the pixel) and nothing else; no run, slide, lab, dataset, organism or polarity label enters it
(decision of 2026-11-28). Self-supervised: no anatomical label of any kind.

Why a fourth version (results of version 3, not part of this repository, observed 2026-11-29): its regions follow
datasets least of all representations and hold our slides together with the public data, but they match the annotated
structures of one annotated slide less well than a plain decomposition of the same values (within-slide regions 0.44 to
0.46 against 0.50 to 0.55). Its training task was nearly solved (the other half of a pixel's signals was found among
the 32 pixels of its block 86 % of the time), so the task did not demand fine anatomy; and the 250 signals that the
annotated slide shares with the public data do carry its anatomy (hippocampal formation 0.86 on the slide alone),
so the signals are not the limit. Two variants, each one change against version 3 with
same-block negatives:
  negatives  a harder task of the same kind: 128 pixels per block instead of 32 (batch 1,024 from 8 blocks) and
             temperature 0.1, so a pixel must be told apart from many more pixels of its own section;
  context    the two halves of a pixel's signals are shown differently: one half with the pixel's own values only, the
             other half with the values of the surroundings only. The vector computed from the pixel alone must
             identify the vector of its surroundings among the 32 pixels of the block, and the surroundings' value of
             every signal is predicted from the pixel alone (plus the pixel's value of hidden signals). What a single
             pixel shares with the tissue around it is its place in the tissue, not its noise.
Everything else as in version 3: vocabulary (a signal enters the network when its token occurs in >= 5 labs and >= 10
blocks; lab identity enters this rule and the choice of negatives, never the network), Vq rank quantiles, up to 192
signals per pixel dealt into two disjoint halves, hidden-value loss with weight 10, 4 layers of width 192.
Vectors written for 1,000 pixels of every public block and all pooled pixels of our slides (mean over 8 random draws):
E the summary vector, Ez its projection, E0 the summary vector of an untrained copy (control). In the context variant
E and Ez are the means of the vectors computed from the pixel alone and from the surroundings alone, and Ep, Ezp are
those of the pixel alone.
Output in <out>: model.pt, vocab.npz, block_tokens.npz, train_log.csv, embeddings.npz, blocks.csv
Run on a GPU node: python -I train_pixel_pool_encoder_v4.py <pool_dir> <ions.csv.gz> <out> <negatives|context> [steps]
"""
import glob, math, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

POOL, IONS, OUT, VARIANT = sys.argv[1:5]
assert VARIANT in ("negatives", "context")
NEG, VAR = "block", "q"
STEPS = int(sys.argv[5]) if len(sys.argv) > 5 else (40000 if VARIANT == "negatives" else 60000)
os.makedirs(OUT, exist_ok=False)
T, D, BS, PER_BLOCK, DZ, TAU, W_MASK = 96, 192, 512, 32, 64, 0.2, 10.0
if VARIANT == "negatives":
    BS, PER_BLOCK, TAU = 1024, 128, 0.1
MA, MB = ("pixel", "surround") if VARIANT == "context" else (None, None)
rng = np.random.default_rng(0)
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} device {dev} variant {VARIANT} steps {STEPS} batch {BS} per block {PER_BLOCK} "
      f"temperature {TAU}", flush=True)


def greedy(mz, ppm):
    """Centres of greedy clusters of sorted masses: a new cluster starts when a mass is > ppm above the cluster start."""
    mz = np.sort(np.asarray(mz, float)); cen, start, acc = [], None, []
    for v in mz:
        if start is None or v - start > start * ppm * 1e-6:
            if acc:
                cen.append(np.mean(acc))
            start, acc = v, [v]
        else:
            acc.append(v)
    if acc:
        cen.append(np.mean(acc))
    return np.array(cen)


def nearest(cen, mz, ppm):
    if len(cen) == 0:
        return np.full(len(mz), -1)
    j = np.clip(np.searchsorted(cen, mz), 1, max(len(cen) - 1, 1))
    j = np.where(np.abs(mz - cen[j - 1]) < np.abs(mz - cen[np.minimum(j, len(cen) - 1)]), j - 1, np.minimum(j, len(cen) - 1))
    return np.where(np.abs(cen[j] - mz) <= mz * ppm * 1e-6, j, -1)


io = pd.read_csv(IONS)
io = io[io.neutral_loss.isna() & io.chem_mod.isna()]
CEN = greedy(io.mz.to_numpy(), 3.0); NC = len(CEN)
meta = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(POOL, "blocks_*.csv"))) if os.path.getsize(f) > 5],
                 ignore_index=True)
B = []                                  # blocks: dict(id, tok (F,), V (n, F))
pairs = []                              # (token, lab) of every signal, to count the labs of a token
own_unmatched = []
raw = {}
for f in sorted(glob.glob(os.path.join(POOL, "blocks_*.npz"))):
    z = np.load(f, allow_pickle=False)
    for k in [k[:-4] for k in z.files if k.endswith("__mz")]:
        raw[k] = (z[f"{k}__mz"], z[f"{k}__Vq"], z[f"{k}__Vn"])
meta = meta[meta.id.isin(raw)].reset_index(drop=True)
pol = dict(zip(meta.id, (meta.polarity == "POSITIVE").astype(int)))
lab_ix = {l: i for i, l in enumerate(sorted(set(meta.lab.astype(str))))}
lab_of = dict(zip(meta.id, [lab_ix[l] for l in meta.lab.astype(str)]))
kind = dict(zip(meta.id, meta.kind))
for k in meta.id:
    mz = raw[k][0]; j = nearest(CEN, mz, 5.0)
    if kind[k] == "own":
        own_unmatched.append(mz[j < 0])
OWNC = greedy(np.concatenate(own_unmatched), 5.0) if own_unmatched else np.zeros(0)
NV = 2 * NC + len(OWNC)
count = np.zeros(NV, np.int64)
for k in meta.id:
    mz = raw[k][0]
    j = nearest(CEN, mz, 5.0)
    tok = np.where(j >= 0, j + pol[k] * NC, -1)
    if kind[k] == "own":
        jo = nearest(OWNC, mz, 5.0)
        tok = np.where((j < 0) & (jo >= 0), 2 * NC + jo, tok)
    ok = tok >= 0
    _, first = np.unique(tok[ok], return_index=True)          # one signal per token within a block
    cols = np.where(ok)[0][np.sort(first)]
    B.append(dict(id=k, tok=tok[cols], cols=cols))
    count[tok[cols]] += 1
    pairs.append(tok[cols].astype(np.int64) * len(lab_ix) + lab_of[k])
nlabs = np.bincount(np.unique(np.concatenate(pairs)) // len(lab_ix), minlength=NV)
keep_tok = count >= 3
remap = np.full(NV, -1, np.int64); remap[keep_tok] = np.arange(keep_tok.sum())
VOC = int(keep_tok.sum())
tok_mz = np.concatenate([CEN, CEN, OWNC])[keep_tok]
tok_pol = np.concatenate([np.zeros(NC), np.ones(NC), np.zeros(len(OWNC))])[keep_tok]
tok_own = np.concatenate([np.zeros(2 * NC), np.ones(len(OWNC))])[keep_tok].astype(bool)
for b in B:
    t = remap[b["tok"]]; ok = t >= 0
    b["cols"] = b["cols"][ok]
    V = raw[b["id"]][1][:, b["cols"]]; b["N"] = raw[b["id"]][2][:, b["cols"]]
    b["tok"] = torch.from_numpy(t[ok]); b["V"] = V                          # uint8, kept compact in RAM
    b["n"] = len(V)
del raw
B = [b for b in B if len(b["tok"]) >= 8 and b["n"] >= 50]
bt = {}
for b in B:                                                                 # token and pool column of every signal kept
    bt[f"{b['id']}__tok"] = b["tok"].numpy().astype(np.int32); bt[f"{b['id']}__cols"] = b["cols"].astype(np.int32)
np.savez_compressed(os.path.join(OUT, "block_tokens.npz"), **bt)
del bt
tok_in = (nlabs[keep_tok] >= 5) & (count[keep_tok] >= 10)                   # signals that enter the network
for b in B:
    m = tok_in[b["tok"].numpy()]
    b["tok"] = b["tok"][torch.from_numpy(m)]; b["V"] = np.ascontiguousarray(b["V"][:, m]); b["N"] = np.ascontiguousarray(b["N"][:, m])
n_before = len(B)
B = [b for b in B if len(b["tok"]) >= 8]
print(f"signals entering the network: {int(tok_in.sum())} of {VOC} tokens; {n_before - len(B)} blocks with < 8 of them "
      f"left out", flush=True)
meta = meta.set_index("id").loc[[b["id"] for b in B]].reset_index()
meta.to_csv(os.path.join(OUT, "blocks.csv"), index=False)
np.savez_compressed(os.path.join(OUT, "vocab.npz"), mz=tok_mz, positive=tok_pol.astype(bool), own_only=tok_own,
                    blocks=count[keep_tok], labs=nlabs[keep_tok], input=tok_in)
npx = np.array([b["n"] for b in B], float)
print(f"pool: {len(B)} blocks ({int((meta.kind == 'own').sum())} of ours), {int(npx.sum()):,} pixels; vocabulary {VOC} "
      f"tokens ({int(tok_own.sum())} from our unannotated peaks)", flush=True)
for i_ in np.where(meta.kind == "own")[0]:
    print(f"  {meta.id[i_]}: {len(B[i_]['tok'])} signals enter the network", flush=True)
pblock = npx / npx.sum()


def to_float(V):
    V = torch.from_numpy(np.ascontiguousarray(V)).float()
    return V / 255.0 if VAR == "q" else V


def views(block_ix, rows_list, n_views):
    """Up to n_views * T signals are drawn per pixel without replacement and dealt into n_views disjoint sets."""
    N = sum(len(r) for r in rows_list)
    tok = torch.full((n_views, N, T), VOC, dtype=torch.long)                # VOC = padding token
    val = torch.zeros(tok.shape + (2,)); pad = torch.ones(tok.shape, dtype=torch.bool)   # value: pixel, surroundings
    o = 0
    for bi, rows in zip(block_ix, rows_list):
        b = B[bi]; F = len(b["tok"]); m = len(rows)
        w = min(F, n_views * T)
        sel = torch.from_numpy(np.argsort(rng.random((m, F)), 1)[:, :w])
        v = to_float(b["V"][rows]); vn = to_float(b["N"][rows])
        for k in range(n_views):
            s = sel[:, k::n_views]; ws = s.shape[1]
            tok[k, o:o + m, :ws] = b["tok"][s]; pad[k, o:o + m, :ws] = False
            val[k, o:o + m, :ws, 0] = torch.gather(v, 1, s); val[k, o:o + m, :ws, 1] = torch.gather(vn, 1, s)
        o += m
    return tok, val, pad


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(VOC + 1, D, padding_idx=VOC)
        self.val = nn.Sequential(nn.Linear(34, D), nn.GELU(), nn.Linear(D, D))
        self.hidden = nn.Parameter(torch.zeros(D)); self.cls = nn.Parameter(torch.zeros(1, 1, D))
        layer = nn.TransformerEncoderLayer(D, 4, 2 * D, dropout=0.0, batch_first=True, norm_first=True, activation="gelu")
        self.tr = nn.TransformerEncoder(layer, 4)
        self.norm = nn.LayerNorm(D); self.head = nn.Linear(D, 2)
        self.proj = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, DZ))
        nn.init.normal_(self.hidden, std=0.02); nn.init.normal_(self.cls, std=0.02)
        self.register_buffer("freq", 2.0 ** torch.arange(8).float())

    def vfeat(self, v):
        x = v.unsqueeze(-1)
        return torch.cat([x, torch.sin(x * self.freq), torch.cos(x * self.freq)], -1).flatten(-2)

    def forward(self, tok, val, pad, hide=None, mode=None):
        f = self.vfeat(val)                                                # 17 features of the pixel, 17 of the surroundings
        if mode == "pixel":
            f = torch.cat([f[..., :17], torch.zeros_like(f[..., 17:])], -1)
        elif mode == "surround":
            f = torch.cat([torch.zeros_like(f[..., :17]), f[..., 17:]], -1)
        e = self.val(f)
        if hide is not None:
            e = torch.where(hide.unsqueeze(-1), self.hidden.expand_as(e), e)
        h = self.tok(tok) + e
        h = torch.cat([self.cls.expand(len(h), 1, D), h], 1)
        kp = torch.cat([torch.zeros(len(pad), 1, dtype=torch.bool, device=pad.device), pad], 1)
        h = self.norm(self.tr(h, src_key_padding_mask=kp))
        return h[:, 0], self.head(h[:, 1:])


enc = Enc().to(dev)
opt = torch.optim.AdamW(enc.parameters(), lr=3e-4, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=STEPS, pct_start=0.05)
scaler = torch.amp.GradScaler(enabled=dev == "cuda")
log, t0, run = [], time.time(), np.zeros(4)
enc.train()
for step in range(STEPS):
    bix = rng.choice(len(B), BS // PER_BLOCK, p=pblock)
    rows = [np.sort(rng.choice(B[i]["n"], PER_BLOCK, replace=B[i]["n"] < PER_BLOCK)) for i in bix]
    tok, val, pad = views(bix, rows, 2)
    hide = (torch.rand(tok[0].shape) < 0.3) & ~pad[0]
    bid = torch.from_numpy(np.repeat(bix, PER_BLOCK)); rid = torch.from_numpy(np.concatenate(rows))
    same_block = (bid[:, None] == bid[None, :]).to(dev)
    same_pixel = (same_block.cpu() & (rid[:, None] == rid[None, :])).to(dev)
    eye = torch.eye(len(bid), dtype=torch.bool, device=dev)
    tok, val, pad, hide = tok.to(dev), val.to(dev), pad.to(dev), hide.to(dev)
    with torch.autocast(device_type=dev, enabled=dev == "cuda"):
        ca, pred = enc(tok[0], val[0], pad[0], hide, mode=MA)
        cb, _ = enc(tok[1], val[1], pad[1], mode=MB)
        za = nn.functional.normalize(enc.proj(ca).float(), dim=1); zb = nn.functional.normalize(enc.proj(cb).float(), dim=1)
        if VARIANT == "context":                                           # surroundings of every signal, pixel value of hidden ones
            keep = ~pad[0]
            l_mask = (nn.functional.smooth_l1_loss(pred[..., 0][hide].float(), val[0][..., 0][hide])
                      + nn.functional.smooth_l1_loss(pred[..., 1][keep].float(), val[0][..., 1][keep]))
        else:
            l_mask = nn.functional.smooth_l1_loss(pred[hide].float(), val[0][hide])
    logits = za @ zb.T / TAU
    drop = same_pixel & ~eye                                               # the same pixel drawn twice is not a negative
    if NEG == "block":
        drop = drop | ~same_block
    lg = logits.masked_fill(drop, float("-inf"))
    target = torch.arange(len(bid), device=dev)
    l_con = (nn.functional.cross_entropy(lg, target) + nn.functional.cross_entropy(lg.T, target)) / 2
    loss = l_con + W_MASK * l_mask
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sched.step()
    with torch.no_grad():                                                  # the same two readouts for both variants
        within = logits.masked_fill(~same_block | (same_pixel & ~eye), float("-inf"))
        acc_block = (within.argmax(1) == target).float().mean().item()
        acc_all = (logits.masked_fill(same_pixel & ~eye, float("-inf")).argmax(1) == target).float().mean().item()
    run += np.array([l_con.item(), l_mask.item(), acc_block, acc_all])
    if (step + 1) % 500 == 0:
        r = run / 500
        log.append(dict(step=step + 1, contrastive=r[0], hidden_value=r[1], found_among_same_block=r[2],
                        found_among_batch=r[3], minutes=(time.time() - t0) / 60))
        print(f"step {step + 1}: contrastive {r[0]:.3f}, hidden-value {r[1]:.4f}; other half found among the "
              f"{PER_BLOCK} pixels of its block {100 * r[2]:.1f} % (chance {100 / PER_BLOCK:.1f} %), among the batch "
              f"{100 * r[3]:.1f} % (chance {100 / BS:.1f} %); {(time.time() - t0) / 60:.1f} min", flush=True)
        run[:] = 0
        pd.DataFrame(log).to_csv(os.path.join(OUT, "train_log.csv"), index=False)
    if (step + 1) % 5000 == 0 or step + 1 == STEPS:
        torch.save({"enc": enc.state_dict(), "step": step + 1}, os.path.join(OUT, "model.pt"))


@torch.no_grad()
def embed(model, draws=8):
    model.eval(); out, outz, outp, outzp, bi, ri = [], [], [], [], [], []
    for i, b in enumerate(B):
        n = b["n"]
        rows = np.arange(n) if meta.kind[i] == "own" else np.sort(rng.choice(n, min(n, 1000), replace=False))
        acc = np.zeros((len(rows), D), np.float32); accz = np.zeros((len(rows), DZ), np.float32)
        accp = np.zeros((len(rows), D), np.float32); acczp = np.zeros((len(rows), DZ), np.float32)
        for s0 in range(0, len(rows), 2048):
            r = rows[s0:s0 + 2048]
            for _ in range(draws):
                tok, val, pad = views([i], [r], 1)
                tk, vl, pd_ = tok[0].to(dev), val[0].to(dev), pad[0].to(dev)
                with torch.autocast(device_type=dev, enabled=dev == "cuda"):
                    if VARIANT == "context":
                        cp, _ = model(tk, vl, pd_, mode="pixel"); cs, _ = model(tk, vl, pd_, mode="surround")
                        zp = nn.functional.normalize(model.proj(cp).float(), dim=1)
                        zs = nn.functional.normalize(model.proj(cs).float(), dim=1)
                        c, zz = (cp.float() + cs.float()) / 2, (zp + zs) / 2
                        accp[s0:s0 + 2048] += cp.float().cpu().numpy() / draws; acczp[s0:s0 + 2048] += zp.cpu().numpy() / draws
                    else:
                        c, _ = model(tk, vl, pd_)
                        zz = nn.functional.normalize(model.proj(c).float(), dim=1)
                acc[s0:s0 + 2048] += c.float().cpu().numpy() / draws; accz[s0:s0 + 2048] += zz.cpu().numpy() / draws
        out.append(acc.astype(np.float16)); outz.append(accz.astype(np.float16))
        outp.append(accp.astype(np.float16)); outzp.append(acczp.astype(np.float16))
        bi.append(np.full(len(rows), i, np.int32)); ri.append(rows.astype(np.int32))
    return (np.concatenate(out), np.concatenate(outz), np.concatenate(bi), np.concatenate(ri),
            np.concatenate(outp), np.concatenate(outzp))


rng = np.random.default_rng(1)
E, Ez, bi, ri, Ep, Ezp = embed(enc)
torch.manual_seed(1)
rng = np.random.default_rng(1)
E0 = embed(Enc().to(dev))[0]
extra = dict(Ep=Ep, Ezp=Ezp) if VARIANT == "context" else {}
np.savez_compressed(os.path.join(OUT, "embeddings.npz"), E=E, Ez=Ez, E0=E0, block=bi, row=ri, **extra)
print(f"embedded {len(E):,} pixels; done", flush=True)
