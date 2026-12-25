import os
import sys
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths_lib import Base, sig, mix, choose_lam, mcnemar, ci, save_json, CACHE, OUT, TAG, N_BOOT, LAMS

B = Base()
y, pb = B.yall, sig(B.eall)
tr, va, ba = B.train_idx, B.val_idx, B.batch_idx
X = sp.vstack([sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz"), sp.load_npz(f"{CACHE}/Xval_{TAG}.npz")]).tocsr()
boot = np.random.default_rng(0).integers(0, len(ba), size=(N_BOOT, len(ba)))
ref = ((pb[ba] >= 0.5).astype(int) == y[ba]).astype(np.float64)


def ce(p, yy):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(-(yy * np.log(p) + (1 - yy) * np.log(1 - p)).mean())


def tune(models):
    out = []
    for s, m in models:
        m.fit(X[tr], y[tr])
        p = m.predict_proba(X)[:, 1]
        out.append((-float(((p[va] >= 0.5) == y[va]).mean()), ce(p[va], y[va]), s, p))
    out.sort(key=lambda r: r[:2])
    return out[0][3], {"chosen": out[0][2], "grid": [{"setting": r[2], "val_acc": -r[0], "val_loss": r[1]} for r in out]}


P = {}
P[("NB", 0)], nb = tune([(a, MultinomialNB(alpha=a)) for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)])
P[("LR", 0)], lr = tune([(c, LogisticRegression(C=c, max_iter=5000)) for c in (0.1, 1.0, 10.0, 30.0, 100.0, 1000.0)])
save_json({"NB_alpha": nb, "LR_C": lr}, f"{CACHE}/json/tune_controls.json")
np.savez(f"{CACHE}/controls.npz", NB=P[("NB", 0)], LR=P[("LR", 0)])
for net in ["NN2", "XN", "TXX2", "FX", "TXX1", "NN1", "IX", "NN2dist"]:
    for s in (0, 1, 2):
        f = f"{CACHE}/{net}_gcn{s}.npz"
        if os.path.exists(f):
            P[(net, s)] = np.load(f, allow_pickle=True)["p"]
rows, corr = [], {}
rows.append({"net": "RoBERTa", "seed": 0, "kind": "alone", "lam": 0.0, "val_acc": float(((pb[va] >= 0.5) == y[va]).mean()), "batch_acc": ref.mean(), "n_correct": int(ref.sum())})
for (net, s), p in P.items():
    lam, grid = choose_lam(p[va], pb[va], y[va])
    for kind, l in [("alone", 1.0), ("0.70", 0.7), ("chosen", lam), ("0.45", 0.45)]:
        c = ((mix(p[ba], pb[ba], l) >= 0.5).astype(int) == y[ba]).astype(np.float64)
        corr[(net, s, kind)] = c
        d = c - ref
        lo, hi = ci(d[boot].mean(axis=1))
        rows.append({"net": net, "seed": s, "kind": kind, "lam": l, "val_acc": float(((mix(p[va], pb[va], l) >= 0.5) == y[va]).mean()), "batch_acc": c.mean(), "n_correct": int(c.sum()),
                     "gain": 100 * d.mean(), "gain_lo": 100 * lo, "gain_hi": 100 * hi, "fixed": int((d > 0).sum()), "broken": int((d < 0).sum()), "p_mcnemar": mcnemar(ref, c)})
pd.DataFrame(rows).to_csv(f"{OUT}/clean.csv", index=False)
cmp = []
nets = sorted(set(k[0] for k in P))
for kind in ("0.70", "chosen", "0.45", "alone"):
    def avg(n):
        return np.mean([corr[(n, s, kind)] for s in range(3) if (n, s, kind) in corr], axis=0)
    for a in ("FX", "NN2", "XN", "TXX2", "IX"):
        for b in ("NB", "LR", "IX", "NN2", "XN", "TXX2", "FX", "TXX1", "NN1", "NN2dist"):
            if a == b or a not in nets or b not in nets:
                continue
            d = avg(a) - avg(b)
            lo, hi = ci(d[boot].mean(axis=1))
            ps = [mcnemar(corr[(b, s if (b, s, kind) in corr else 0, kind)], corr[(a, s, kind)]) for s in range(3)]
            cmp.append({"kind": kind, "a": a, "b": b, "diff_points": 100 * d.mean(), "lo": 100 * lo, "hi": 100 * hi, "per_seed": " ".join(f"{100 * (corr[(a, s, kind)] - corr[(b, s if (b, s, kind) in corr else 0, kind)]).mean():+.2f}" for s in range(3)),
                        "p_mcnemar_per_seed": " ".join(f"{q:.3g}" for q in ps)})
pd.DataFrame(cmp).to_csv(f"{OUT}/clean_compare.csv", index=False)
