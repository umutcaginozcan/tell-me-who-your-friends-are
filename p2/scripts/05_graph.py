import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer

SEED = 0
K = 25
CHUNK = 500
TAG = f"seed{SEED}"

df = pd.read_csv("data/processed/emails.csv", keep_default_na=False)
nodes = df.index[df.split.isin(["archive", "batch"])].to_numpy()
texts = df.loc[nodes, "text"].tolist()

vec_path = f"cache/graph/tfidf_{TAG}.joblib"
X_path = f"cache/graph/tfidf_X_{TAG}.npz"
if os.path.exists(vec_path) and os.path.exists(X_path):
    vec = joblib.load(vec_path)
    X = sp.load_npz(X_path).tocsr()
else:
    vec = TfidfVectorizer(min_df=2, max_df=0.95, sublinear_tf=True, dtype=np.float32)
    vec.fit(df.loc[df.split == "archive", "text"].tolist())
    X = vec.transform(texts).tocsr()
    joblib.dump(vec, vec_path)
    sp.save_npz(X_path, X)
print(f"nodes={len(nodes)} vocab={len(vec.vocabulary_)} nnz/doc={X.nnz/X.shape[0]:.1f}")

XT = X.T.tocsc()
N = X.shape[0]
tmp_dir = f"cache/graph/tmp_{TAG}"
os.makedirs(tmp_dir, exist_ok=True)
t0 = time.time()
for start in range(0, N, CHUNK):
    f = f"{tmp_dir}/{start:06d}.npz"
    if os.path.exists(f):
        continue
    end = min(start + CHUNK, N)
    S = (X[start:end] @ XT).toarray().astype(np.float32)
    S[np.arange(end - start), np.arange(start, end)] = -1.0
    part = np.argpartition(-S, K, axis=1)[:, :K]
    sims = np.take_along_axis(S, part, axis=1)
    o = np.argsort(-sims, axis=1)
    np.savez(f, idx=np.take_along_axis(part, o, axis=1).astype(np.int32), sim=np.take_along_axis(sims, o, axis=1))
    print(f"{end}/{N} {time.time()-t0:.0f}s", flush=True)

parts = [np.load(f"{tmp_dir}/{s:06d}.npz") for s in range(0, N, CHUNK)]
nbr_idx = np.vstack([p["idx"] for p in parts])
nbr_sim = np.vstack([p["sim"] for p in parts])
np.savez(f"cache/graph/knn{K}_{TAG}.npz", nodes=nodes.astype(np.int32), nbr_idx=nbr_idx, nbr_sim=nbr_sim,
         split=df.loc[nodes, "split"].to_numpy(), label=df.loc[nodes, "label"].to_numpy())

lab = df.loc[nodes, "label"].to_numpy()
spl = df.loc[nodes, "split"].to_numpy()
s1, sk = nbr_sim[:, 0], nbr_sim[:, K - 1]
nbr_is_ham = (lab[nbr_idx] == "ham")
batch_spam = (spl == "batch") & (lab == "spam")
ham_share = nbr_is_ham.mean(axis=1)
q = lambda a, p: float(np.quantile(a, p))
audit = {
    "nodes": int(N), "k": K, "vocab": len(vec.vocabulary_),
    "sim_1st": {"p10": q(s1, .1), "median": q(s1, .5), "p90": q(s1, .9)},
    "sim_25th": {"p10": q(sk, .1), "median": q(sk, .5), "p90": q(sk, .9)},
    "near_dup_rate": {"sim1>=0.95": float((s1 >= 0.95).mean()), "sim1>=0.99": float((s1 >= 0.99).mean()), "sim1>=0.90": float((s1 >= 0.90).mean())},
    "ham_share_in_25_nbrs": {
        "all_spam_nodes": float(ham_share[lab == "spam"].mean()),
        "all_ham_nodes": float(ham_share[lab == "ham"].mean()),
        "batch_spam_mean": float(ham_share[batch_spam].mean()),
        "batch_spam_median": q(ham_share[batch_spam], .5),
        "batch_spam_frac_with_ge1_ham": float((ham_share[batch_spam] > 0).mean()),
        "batch_spam_frac_with_ge13_ham": float((ham_share[batch_spam] >= 13 / 25).mean()),
    },
    "sim_25th_hist": {f"{b/10:.1f}-{(b+1)/10:.1f}": int(((sk >= b / 10) & (sk < (b + 1) / 10)).sum()) for b in range(10)},
}
json.dump(audit, open(f"results/graph_audit_{TAG}.json", "w"), indent=2)
print(json.dumps(audit, indent=2))
