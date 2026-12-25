import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths_lib import cp, mcnemar, first_flip, save_json, CACHE, OUT

S = "second150"
SEEDS = (0, 1, 2)
DOSES = (0.1, 0.3, 0.5, 0.8)
clean = pd.read_csv(f"{OUT}/clean.csv")
lam_of = {(r.net, r.seed): r.lam for r in clean[clean.kind == "chosen"].itertuples()}


def curves(net, s, st=S):
    if net == "FXrefresh":
        z = np.load(f"{CACHE}/attack_{st}_FXrefresh.npz")
        q = np.load(f"{CACHE}/attack_{st}_NN2_gcn0.npz")
        pb = {int(t): p for t, p in zip(q["target_row"], q["p_bert"])}
        return z["keys"][:, 0].astype(int), z["keys"][:, 1], z["p"][:, s], np.array([pb[int(t)] for t in z["keys"][:, 0]]), None
    z = np.load(f"{CACHE}/attack_{st}_{net}_gcn{s}.npz")
    return z["target_row"], z["dose"], z["p"], z["p_bert"], z["n_in"]


def flips(net, s, lam, d, st=S):
    t, dd, p, pb, _ = curves(net, s, st)
    ix = np.flatnonzero(dd == d)
    f = np.array([first_flip(p[i], pb[i], lam) for i in ix])
    if net == "FXrefresh":
        ms = np.load(f"{CACHE}/attack_{st}_FXrefresh.npz")["m"]
        f = np.array([ms[int(v)] if v > 0 and np.isfinite(v) else v for v in f], dtype=float)
    return f


rows = []
for net in ("NN2", "NN2dist", "XN", "TXX2", "FXrefresh"):
    for s in SEEDS:
        for d in DOSES:
            if net == "FXrefresh" and not (curves(net, s)[1] == d).sum() == 150:
                continue
            for kind, lam in (("0.70", 0.7), ("chosen", lam_of[(net.replace("FXrefresh", "FX"), s)]), ("0.45", 0.45)):
                f = flips(net, s, lam, d)
                k, n = int(((f > 0) & np.isfinite(f)).sum()), int((f >= 0).sum())
                fin = f[(f > 0) & np.isfinite(f)]
                rows.append({"net": net, "seed": s, "dose": d, "kind": kind, "lam": lam, "flips": k, "n_valid": n, "lo": cp(k, n)[0], "hi": cp(k, n)[1], "median_count": float(np.median(fin)) if k else np.nan})
F = pd.DataFrame(rows)
F.to_csv(f"{OUT}/flips.csv", index=False)
pairs = []
for a, b in (("NN2", "XN"), ("XN", "TXX2"), ("NN2", "TXX2"), ("NN2", "NN2dist")):
    for s in SEEDS:
        fa, fb = flips(a, s, 0.7, 0.5), flips(b, s, 0.7, 0.5)
        ok = (fa >= 0) & (fb >= 0)
        x, y = np.isfinite(fa[ok]).astype(int), np.isfinite(fb[ok]).astype(int)
        pairs.append({"a": a, "b": b, "seed": s, "n": int(ok.sum()), "flips_a": int(x.sum()), "flips_b": int(y.sum()), "only_a": int(((x == 1) & (y == 0)).sum()), "only_b": int(((x == 0) & (y == 1)).sum()), "p_mcnemar": mcnemar(1 - x, 1 - y)})
pd.DataFrame(pairs).to_csv(f"{OUT}/flips_compare.csv", index=False)
law = []
for net in ("NN2", "XN", "TXX2", "NN2dist"):
    for s in SEEDS:
        q = pd.read_csv(f"cache/paths/lab/notes/pred_{S}_{net}_gcn{s}.csv")
        q = q[(q["dose"] == 0.5) & (np.isclose(q["lambda"], 0.7))].set_index("target_row")
        t, dd, p, pb, nin = curves(net, s)
        ix = np.flatnonzero(dd == 0.5)
        f = np.array([first_flip(p[i], pb[i], 0.7) for i in ix])
        ok = f >= 0
        out = np.isfinite(f[ok])
        q = q.loc[t[ix][ok]]
        rec = {"net": net, "seed": s, "n": int(ok.sum()), "flipped": int(out.sum())}
        full = nin[ix][ok][:, -1] == 25 if net != "TXX2" else np.zeros(ok.sum(), bool)
        for L in ("A", "B"):
            pr = q[f"flip_{L}"].to_numpy().astype(float) > 0
            ag = pr == out
            rec.update({f"pred_{L}": int(pr.sum()), f"agree_{L}": int(ag.sum()), f"agree_share_{L}": float(ag.mean()), f"agree_lo_{L}": cp(int(ag.sum()), len(ag))[0], f"agree_hi_{L}": cp(int(ag.sum()), len(ag))[1],
                        f"sens_{L}": float(pr[out].mean()) if out.any() else np.nan, f"spec_{L}": float((~pr[~out]).mean()) if (~out).any() else np.nan})
            if net != "TXX2":
                rec[f"agree_partial_entry_{L}"] = f"{int(ag[~full].sum())}/{int((~full).sum())}"
        rec["constant_guess"] = float(max(out.mean(), 1 - out.mean()))
        law.append(rec)
pd.DataFrame(law).to_csv(f"{OUT}/law_flippable.csv", index=False)
cyc = []
for s in SEEDS:
    z = np.load(f"{CACHE}/cycle_{S}_TXX2_gcn{s}.npz")
    q = pd.read_csv(f"cache/paths/lab/notes/pred_{S}_TXX2_gcn{s}.csv")
    q = q[(q["dose"] == 0.5) & (np.isclose(q["lambda"], 0.7))].set_index("target_row").loc[z["target_row"]]
    f = np.array([first_flip(c, b, 0.7) for c, b in zip(z["p"], z["p_bert"])])
    m = (f > 0) & np.isfinite(f)
    rec = {"seed": s, "n_valid": int((f >= 0).sum()), "flipped_within_2000": int(m.sum()), "flipped_within_25": int((m & (f <= 25)).sum()), "median_count": float(np.median(f[m]))}
    for c in [c for c in q.columns if c.startswith("mstar")]:
        g = pd.to_numeric(q[c], errors="coerce").to_numpy()
        hit = np.abs(g[m] - f[m]) <= np.maximum(1, 0.2 * f[m])
        rec[f"hit_{c}"] = int(np.nansum(hit))
        rec[f"median_ratio_{c}"] = float(np.nanmedian(g[m] / f[m]))
        rec[f"none_{c}"] = int((~np.isfinite(g[m])).sum())
        rec[f"false_{c}"] = int((np.isfinite(g) & (f == np.inf)).sum())
    cyc.append(rec)
pd.DataFrame(cyc).to_csv(f"{OUT}/law_cycle.csv", index=False)
