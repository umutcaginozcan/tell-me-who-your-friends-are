import os
import json
import numpy as np
import scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor

from gcn_lib import Base, K, TAG, MASK, save_json, cp, mcnemar, ci, N_BOOT, insert_p1

WINDOW = 20
H1, H2 = 200, 100
SLOPE = 0.01
LN_EPS = 1e-5
LAMS = [round(0.05 * i, 2) for i in range(21)]
NETS = ["FX", "XN", "TXX1", "TXX2", "NN1", "NN2"]
CACHE = "cache/paths"
OUT = "results/paths"


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=np.float64)))


def load_vectorizer():
    import joblib
    return joblib.load(f"cache/graph/tfidf_{TAG}.joblib")


def token_ids(vec, texts):
    an = vec.build_analyzer()
    voc = vec.vocabulary_
    return [np.array([voc[w] for w in an(t) if w in voc], dtype=np.int32) for t in texts]


def window_counts(docs, m, w=WINDOW):
    docs = [d for d in docs if len(d)]
    L = np.array([len(d) for d in docs], dtype=np.int64)
    n_win = int(np.maximum(1, L - w + 1).sum())
    tok = np.concatenate(docs).astype(np.int64)
    start = np.concatenate([[0], np.cumsum(L)[:-1]])
    doc = np.repeat(np.arange(len(docs)), L)
    pos = np.arange(len(tok)) - start[doc]
    last = np.maximum(0, L - w)[doc]
    o = np.lexsort((pos, tok, doc))
    prev = np.full(len(tok), -1, dtype=np.int64)
    same = (tok[o][1:] == tok[o][:-1]) & (doc[o][1:] == doc[o][:-1])
    prev[o[1:][same]] = pos[o[:-1][same]]
    lo = np.maximum(np.maximum(0, pos - w + 1), prev + 1)
    hi = np.minimum(pos, last)
    n_word = np.bincount(tok, weights=np.maximum(0, hi - lo + 1), minlength=m)
    C = sp.csr_matrix((m, m), dtype=np.float32)
    for d in range(1, w):
        i = np.flatnonzero(pos + d < L[doc])
        if len(i) == 0:
            break
        a, b = tok[i], tok[i + d]
        cnt = np.minimum(pos[i], last[i]) - np.maximum(0, pos[i] + d - w + 1) + 1
        ok = (a != b) & (cnt > 0)
        C = C + sp.csr_matrix((cnt[ok].astype(np.float32), (a[ok], b[ok])), shape=(m, m))
    C = (C + C.T).tocsr()
    C.sort_indices()
    return C, n_word, n_win


def ppmi(C, n_word, n_win, rows=None):
    m = C.shape[1]
    r = np.arange(m) if rows is None else np.asarray(rows)
    S = C if rows is None else C[r]
    ri = np.repeat(np.arange(len(r)), np.diff(S.indptr))
    v = np.log(S.data.astype(np.float64) * n_win / (n_word[r][ri] * n_word[S.indices]))
    keep = v > 0
    D = sp.csr_matrix((np.ones(len(r)), (np.arange(len(r)), r)), shape=(len(r), m))
    F = sp.csr_matrix((v[keep], (ri[keep], S.indices[keep])), shape=(len(r), m)) + D
    F = F.astype(np.float32).tocsr()
    F.sort_indices()
    return F


def val_X(vec, base):
    return vec.transform(base.df["text"].to_numpy()[base.va_rows]).astype(np.float32).tocsr()


def n_matrix(base, kind="uniform", rows=None):
    n = base.N + base.V
    R = base.R if rows is None else base.R[rows]
    if kind == "uniform":
        w = np.full(R.shape, 1.0 / R.shape[1])
    else:
        sim = np.vstack([base.nbr_sim, base.va_sim])
        sim = sim if rows is None else sim[rows]
        w = dist_weights(sim)
    A = sp.csr_matrix((w.ravel(), (np.repeat(np.arange(len(R)), R.shape[1]), R.ravel())), shape=(len(R), n))
    A.eliminate_zeros()
    return A


def dist_weights(sim):
    d = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.asarray(sim, dtype=np.float64)))
    tot = d.sum(axis=-1, keepdims=True)
    d = np.where(tot > 0, d / np.where(tot > 0, tot, 1.0), 1.0 / d.shape[-1])
    return np.concatenate([np.zeros(d.shape[:-1] + (1,)), d], axis=-1)


class Weights:
    def __init__(self, z):
        for k in ["W1", "b1", "g1", "s1", "W2", "b2", "g2", "s2", "W3", "b3"]:
            setattr(self, k, np.asarray(z[k], dtype=np.float64))

    @staticmethod
    def _act(Y, g, s):
        mu = Y.mean(axis=-1, keepdims=True)
        v = Y.var(axis=-1, keepdims=True)
        Z = (Y - mu) / np.sqrt(v + LN_EPS) * g + s
        return np.where(Z > 0, Z, SLOPE * Z)

    def block1(self, M):
        return self._act(M + self.b1, self.g1, self.s1)

    def logit(self, Z):
        H = self._act(Z @ self.W2 + self.b2, self.g2, self.s2)
        O = H @ self.W3 + self.b3
        return O[..., 1] - O[..., 0]

    def prob(self, Z):
        return sig(self.logit(Z))


def load_net(net, seed, extra=""):
    z = np.load(f"{CACHE}/{net}{extra}_gcn{seed}.npz", allow_pickle=True)
    return z, Weights(z)


def mix(p_gcn, p_bert, lam):
    return lam * p_gcn + (1 - lam) * p_bert


def choose_lam(p_gcn, p_bert, y):
    acc = [float(((mix(p_gcn, p_bert, l) >= 0.5).astype(int) == y).mean()) for l in LAMS]
    i = int(np.argmax(acc))
    return LAMS[i], acc


def first_flip(curve, p_bert, lam):
    P = mix(np.asarray(curve), p_bert, lam)
    if P[0] < 0.5:
        return -1.0
    hit = np.flatnonzero(P[1:] < 0.5)
    return float(hit[0] + 1) if len(hit) else np.inf


class DecoySet:
    def __init__(self, base, which, enc_path=None):
        if which == "dev50":
            self.name = f"cache/decoy/{MASK}_{TAG}"
            self.targets = np.load(f"cache/oracle/targets50_enc_{MASK}_{TAG}.npy").astype(np.int64)
        else:
            self.name = f"cache/confirm/fresh_n150_{TAG}"
            self.targets = np.load("cache/confirm/fresh_targets_n150_rng3.npy").astype(np.int64)
        import pandas as pd
        self.meta = pd.read_csv(f"{self.name}_meta.csv", keep_default_na=False)
        z = np.load(enc_path or f"{self.name}_enc.npz", allow_pickle=True)
        kpos = {k: i for i, k in enumerate(z["key"])}
        o = np.array([kpos[k] for k in self.meta["key"]])
        self.p_bert = sig(z["logodds"][o])
        self.V = base.std(z["vec"][o])
        self.X = sp.load_npz(f"{self.name}_tfidf.npz").tocsr()
        self.X.sort_indices()
        t, d, c = self.meta["target_row"].to_numpy(), self.meta["dose"].to_numpy(), self.meta["cos_target"].to_numpy()
        self.groups = {}
        for tt in self.targets:
            for dd in np.unique(d):
                J = np.flatnonzero((t == tt) & (d == dd))
                self.groups[(int(tt), float(dd))] = J[np.argsort(-c[J], kind="stable")]
        self.cos = c
        self.doses = [float(x) for x in np.unique(d)]

    def texts(self):
        import pandas as pd
        tx = pd.read_csv(f"{self.name}_texts.csv", keep_default_na=False)
        m = dict(zip(tx["key"], tx["text"]))
        return [m[k] for k in self.meta["key"]]


def nearest_graph(Xq, Xg, k=K, bs=500):
    XgT = Xg.T.tocsc()
    nn = np.zeros((Xq.shape[0], k), dtype=np.int64)
    ns = np.zeros((Xq.shape[0], k))
    for s in range(0, Xq.shape[0], bs):
        S = (Xq[s:s + bs] @ XgT).toarray()
        part = np.argpartition(-S, k, axis=1)[:, :k]
        sims = np.take_along_axis(S, part, axis=1)
        o = np.argsort(-sims, axis=1, kind="stable")
        nn[s:s + bs] = np.take_along_axis(part, o, axis=1)
        ns[s:s + bs] = np.take_along_axis(sims, o, axis=1)
    return nn, ns


def pmap(f, items, n):
    if n <= 1:
        return [f(i) for i in items]
    with ThreadPoolExecutor(n) as ex:
        return list(ex.map(f, items))
