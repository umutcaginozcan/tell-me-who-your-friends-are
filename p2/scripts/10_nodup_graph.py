import os
import json
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp

SEED = 0
K = 25
CHUNK = 500
TAG = f"seed{SEED}"
THR = 0.95
out = f"cache/graph/knn{K}_{TAG}_nodup95.npz"
if os.path.exists(out):
    print(f"exists: {out}")
    raise SystemExit(0)

df = pd.read_csv("data/processed/emails.csv", keep_default_na=False)
g = np.load(f"cache/graph/knn{K}_{TAG}.npz", allow_pickle=True)
X = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
keep = g["nbr_sim"][:, 0] < THR
nodes = g["nodes"][keep]
Xk = X[np.flatnonzero(keep)]
XT = Xk.T.tocsc()
N = Xk.shape[0]
idx_all = np.zeros((N, K), dtype=np.int32)
sim_all = np.zeros((N, K), dtype=np.float32)
t0 = time.time()
for s0 in range(0, N, CHUNK):
    e = min(s0 + CHUNK, N)
    S = (Xk[s0:e] @ XT).toarray().astype(np.float32)
    S[np.arange(e - s0), np.arange(s0, e)] = -1.0
    part = np.argpartition(-S, K, axis=1)[:, :K]
    sims = np.take_along_axis(S, part, axis=1)
    o = np.argsort(-sims, axis=1)
    idx_all[s0:e] = np.take_along_axis(part, o, axis=1)
    sim_all[s0:e] = np.take_along_axis(sims, o, axis=1)
    if (s0 // CHUNK) % 10 == 0:
        print(f"{e}/{N} {time.time()-t0:.0f}s", flush=True)
spl = df.loc[nodes, "split"].to_numpy()
lab = df.loc[nodes, "label"].to_numpy()
np.savez(out, nodes=nodes.astype(np.int32), nbr_idx=idx_all, nbr_sim=sim_all, split=spl, label=lab)
removed = ~keep
gs = g["split"]
gl = g["label"]
summary = {"threshold": THR, "n_nodes_before": int(len(keep)), "n_nodes_after": int(N), "n_removed": int(removed.sum()),
           "removed_by_split_label": {f"{s}/{l}": int((removed & (gs == s) & (gl == l)).sum()) for s in ["archive", "batch"] for l in ["ham", "spam"]},
           "removed_labeled_05": int((removed & df.loc[g["nodes"], "labeled_05"].to_numpy().astype(bool)).sum()),
           "sim_1st_median_after": float(np.median(sim_all[:, 0])), "sim_25th_median_after": float(np.median(sim_all[:, K - 1])),
           "near_dup_rate_after": float((sim_all[:, 0] >= THR).mean()),
           "batch_spam_ham_share_mean_after": float((lab[idx_all] == "ham").mean(axis=1)[(spl == "batch") & (lab == "spam")].mean())}
json.dump(summary, open(f"results/graph_audit_{TAG}_nodup95.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
