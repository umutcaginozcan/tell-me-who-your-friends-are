import os
import json
import math
import argparse
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression

SEED = 0
TAG = f"seed{SEED}"
K = 25
QS = [0, 6, 12]
LAMBDAS = [0.2, 0.35, 0.5, 0.65, 0.8]
N_BOOT = 2000

p = argparse.ArgumentParser()
p.add_argument("--mask", default="labeled_05")
p.add_argument("--arm", default="enc", choices=["enc", "lr"])
p.add_argument("--graph", default=f"knn{K}_{TAG}")
args = p.parse_args()

gtag = "" if args.graph == f"knn{K}_{TAG}" else "_" + args.graph.replace(f"knn{K}_{TAG}_", "")
name = f"{args.arm}_{args.mask}_{TAG}{gtag}"
out_npz = f"cache/filter/{name}.npz"
out_json = f"results/filter/{name}.json"
os.makedirs("cache/filter", exist_ok=True)
os.makedirs("results/filter", exist_ok=True)
if os.path.exists(out_npz) and os.path.exists(out_json):
    print(f"exists: {out_json}")
    raise SystemExit(0)

df = pd.read_csv("data/processed/emails.csv", keep_default_na=False)
y = (df["label"].to_numpy() == "spam").astype(np.int64)
spl = df["split"].to_numpy()
va_rows = np.flatnonzero(spl == "validation")
vec = joblib.load(f"cache/graph/tfidf_{TAG}.joblib")
X_nodes = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
base = np.load(f"cache/graph/knn{K}_{TAG}.npz", allow_pickle=True)
orig_pos = np.full(len(df), -1, dtype=np.int64)
orig_pos[base["nodes"]] = np.arange(len(base["nodes"]))


def fit_T(lo, yy):
    def nll(logT):
        z = lo / math.exp(logT)
        return float(np.mean(np.logaddexp(0, z) - yy * z))
    r = minimize_scalar(nll, bounds=(-4, 4), method="bounded")
    return float(math.exp(r.x))


if args.arm == "enc":
    z = np.load(f"cache/enc/{args.mask}_{TAG}.npz")
    e = np.full(len(df), np.nan)
    e[z["row"]] = z["logodds"].astype(np.float64)
    T = float(z["T"])
else:
    lr_path = f"cache/enc/lr_{args.mask}_{TAG}.npz"
    if os.path.exists(lr_path):
        z = np.load(lr_path)
        e = z["logodds"].astype(np.float64)
        T = float(z["T"])
    else:
        other = np.flatnonzero(orig_pos < 0)
        X_all = sp.vstack([X_nodes, vec.transform(df.loc[other, "text"].tolist())]).tocsr()
        perm_rows = np.concatenate([base["nodes"], other])
        inv = np.empty(len(df), dtype=np.int64)
        inv[perm_rows] = np.arange(len(df))
        X_all = X_all[inv]
        tr = np.flatnonzero((spl == "archive") & df[args.mask].to_numpy().astype(bool))
        clf = LogisticRegression(C=1.0, max_iter=5000, solver="liblinear", random_state=SEED)
        clf.fit(X_all[tr], y[tr])
        raw = clf.decision_function(X_all).astype(np.float64)
        T = fit_T(raw[va_rows], y[va_rows])
        e = raw / T
        np.savez(lr_path, row=np.arange(len(df), dtype=np.int32), logodds=e.astype(np.float32), raw=raw.astype(np.float32), T=np.float32(T), n_train=len(tr))

g = np.load(f"cache/graph/{args.graph}.npz", allow_pickle=True)
nodes = g["nodes"]
nbr_rows = nodes[g["nbr_idx"]]
nbr_sim = g["nbr_sim"]
val_path = f"cache/graph/val_{args.graph}.npz"
if os.path.exists(val_path):
    vz = np.load(val_path)
    v_nbr_rows, v_nbr_sim = vz["nbr_rows"], vz["nbr_sim"]
else:
    Xg = X_nodes[orig_pos[nodes]]
    Xv = vec.transform(df.loc[va_rows, "text"].tolist()).tocsr()
    XgT = Xg.T.tocsc()
    v_nbr_rows = np.zeros((len(va_rows), K), dtype=np.int64)
    v_nbr_sim = np.zeros((len(va_rows), K), dtype=np.float32)
    for s0 in range(0, len(va_rows), 500):
        S = (Xv[s0:s0 + 500] @ XgT).toarray().astype(np.float32)
        part = np.argpartition(-S, K, axis=1)[:, :K]
        sims = np.take_along_axis(S, part, axis=1)
        o = np.argsort(-sims, axis=1)
        v_nbr_rows[s0:s0 + 500] = nodes[np.take_along_axis(part, o, axis=1)]
        v_nbr_sim[s0:s0 + 500] = np.take_along_axis(sims, o, axis=1)
    np.savez(val_path, va_rows=va_rows, nbr_rows=v_nbr_rows, nbr_sim=v_nbr_sim)


def rule(V, q):
    Vs = np.sort(V, axis=1)
    return Vs[:, q:V.shape[1] - q].mean(axis=1)


pos_of = {r: i for i, r in enumerate(nodes)}
b_rows = nodes[g["split"] == "batch"]
b_pos = np.array([pos_of[r] for r in b_rows])
Vb = e[nbr_rows[b_pos]]
Vv = e[v_nbr_rows]
eb, ev = e[b_rows], e[va_rows]
yb, yv = y[b_rows], y[va_rows]
rng = np.random.default_rng(SEED)
boot = rng.integers(0, len(b_rows), size=(N_BOOT, len(b_rows)))


def ci(a):
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


enc_corr_b = ((eb > 0).astype(int) == yb).astype(np.float64)
res = {"arm": args.arm, "mask": args.mask, "graph": args.graph, "T": T, "n_batch": int(len(b_rows)), "n_val": int(len(va_rows)),
       "enc_val_acc": float(((ev > 0).astype(int) == yv).mean()), "enc_batch_acc": float(enc_corr_b.mean()),
       "enc_batch_acc_ci": ci(enc_corr_b[boot].mean(axis=1)),
       "enc_batch_acc_spam": float(enc_corr_b[yb == 1].mean()), "enc_batch_acc_ham": float(enc_corr_b[yb == 0].mean()),
       "grid": {}, "chosen": {}}
out = {"b_rows": b_rows, "b_label": yb, "b_e": eb, "b_votes": Vb, "b_nbr_rows": nbr_rows[b_pos], "b_nbr_sim": nbr_sim[b_pos],
       "b_ham_share": (y[nbr_rows[b_pos]] == 0).mean(axis=1), "b_sim25": nbr_sim[b_pos][:, K - 1], "b_g": Vb.mean(axis=1)}
for q in QS:
    Rv, Rb = rule(Vv, q), rule(Vb, q)
    res["grid"][q] = {}
    best = None
    for lam in LAMBDAS:
        sv = (1 - lam) * ev + lam * Rv
        sb = (1 - lam) * eb + lam * Rb
        va = float(((sv > 0).astype(int) == yv).mean())
        ba = float(((sb > 0).astype(int) == yb).mean())
        res["grid"][q][lam] = {"val_acc": va, "batch_acc": ba}
        if best is None or va > best[1]:
            best = (lam, va)
    lam = best[0]
    sb = (1 - lam) * eb + lam * Rb
    corr = ((sb > 0).astype(int) == yb).astype(np.float64)
    gain = corr - enc_corr_b
    tgt = (yb == 1) & (sb > 0)
    res["chosen"][q] = {"lambda": lam, "val_acc": best[1], "batch_acc": float(corr.mean()), "batch_acc_ci": ci(corr[boot].mean(axis=1)),
                        "batch_acc_spam": float(corr[yb == 1].mean()), "batch_acc_ham": float(corr[yb == 0].mean()),
                        "gain": float(gain.mean()), "gain_ci": ci(gain[boot].mean(axis=1)),
                        "n_fixed": int(((corr == 1) & (enc_corr_b == 0)).sum()), "n_broken": int(((corr == 0) & (enc_corr_b == 1)).sum()),
                        "n_targets": int(tgt.sum()), "n_batch_spam": int((yb == 1).sum())}
    out[f"b_s_q{q}"] = sb
    out[f"b_R_q{q}"] = Rb
    out[f"b_target_q{q}"] = tgt
    out[f"b_c_q{q}"] = ((1 - lam) / lam) * eb
    out[f"lambda_q{q}"] = lam
ham_va = ev[yv == 0]
res["val_ham_logodds_p05"] = float(np.quantile(ham_va, 0.05))
res["val_ham_logodds_p01"] = float(np.quantile(ham_va, 0.01))
res["val_ham_logodds_min"] = float(ham_va.min())
out["val_ham_logodds"] = ham_va
out["val_spam_logodds"] = ev[yv == 1]
out["val_ham_p05"] = res["val_ham_logodds_p05"]
np.savez(out_npz, **out)
json.dump(res, open(out_json, "w"), indent=2)
print(json.dumps({"arm": args.arm, "mask": args.mask, "graph": args.graph, "T": round(T, 3), "enc_batch_acc": round(res["enc_batch_acc"], 4),
                  "chosen": {q: {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k in ["lambda", "val_acc", "batch_acc", "gain", "gain_ci", "n_targets"]} for q, c in res["chosen"].items()}}, indent=1))
