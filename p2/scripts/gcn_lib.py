import os
import json
import math
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import beta, binomtest

SEED = 0
TAG = f"seed{SEED}"
K = 25
MASK = "labeled_05"
DOSES = [0.1, 0.3, 0.5, 0.8]
LAMBDAS = [round(0.05 * i, 2) for i in range(21)]
N_BOOT = 2000
HIDDEN = 64
TRIM_Q = {"mean": 0, "trim": 6, "median": 12}


def cp(k, n):
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def ci(a):
    return [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]


def mcnemar(a_corr, b_corr):
    n01 = int(((a_corr == 1) & (b_corr == 0)).sum())
    n10 = int(((a_corr == 0) & (b_corr == 1)).sum())
    if n01 + n10 == 0:
        return 1.0
    return float(binomtest(n10, n01 + n10, 0.5).pvalue)


def gcn_name(seed, agg="mean", sym=False, extra=""):
    t = f"{MASK}_enc0_gcn{seed}"
    if agg != "mean":
        t += f"_{agg}"
    if sym:
        t += "_sym"
    return t + extra


class Base:
    def __init__(self, mask=MASK, enc_path=None, stats=None):
        df = pd.read_csv("data/processed/emails.csv", keep_default_na=False)
        self.df = df
        self.y = (df["label"].to_numpy() == "spam").astype(np.int64)
        self.spl = df["split"].to_numpy()
        g = np.load(f"cache/graph/knn{K}_{TAG}.npz", allow_pickle=True)
        self.nodes = g["nodes"].astype(np.int64)
        self.nbr_idx = g["nbr_idx"].astype(np.int64)
        self.nbr_sim = g["nbr_sim"].astype(np.float64)
        self.N = len(self.nodes)
        self.pos_of = np.full(len(df), -1, dtype=np.int64)
        self.pos_of[self.nodes] = np.arange(self.N)
        vz = np.load(f"cache/graph/val_knn{K}_{TAG}.npz")
        self.va_rows = vz["va_rows"].astype(np.int64)
        self.va_nbr = self.pos_of[vz["nbr_rows"].astype(np.int64)]
        self.va_sim = vz["nbr_sim"].astype(np.float64)
        assert (self.va_nbr >= 0).all()
        self.V = len(self.va_rows)
        enc = np.load(enc_path or f"cache/enc/{mask}_{TAG}.npz")
        e = np.full(len(df), np.nan)
        e[enc["row"]] = enc["logodds"].astype(np.float64)
        self.e_row = e
        vec = np.zeros((len(df), enc["vec"].shape[1]), np.float32)
        vec[enc["row"]] = enc["vec"].astype(np.float32)
        arch = np.flatnonzero(self.spl == "archive")
        if stats is None:
            self.mu = vec[arch].mean(axis=0)
            sd = vec[arch].std(axis=0)
            self.sd = np.where(sd < 1e-6, 1.0, sd).astype(np.float32)
        else:
            self.mu, self.sd = stats[0].astype(np.float32), stats[1].astype(np.float32)
        allrows = np.concatenate([self.nodes, self.va_rows])
        self.rows_all = allrows
        self.F = ((vec[allrows] - self.mu) / self.sd).astype(np.float32)
        self.yall = self.y[allrows]
        self.eall = e[allrows]
        self.split_all = self.spl[allrows]
        lab = df[mask].to_numpy().astype(bool)
        self.train_idx = np.flatnonzero((self.spl[self.nodes] == "archive") & lab[self.nodes])
        self.val_idx = self.N + np.arange(self.V)
        self.batch_idx = np.flatnonzero(self.spl[self.nodes] == "batch")
        R = np.zeros((self.N + self.V, K + 1), dtype=np.int64)
        R[:self.N, 0] = np.arange(self.N)
        R[:self.N, 1:] = self.nbr_idx
        R[self.N:, 0] = self.val_idx
        R[self.N:, 1:] = self.va_nbr
        self.R = R

    def std(self, v):
        return ((v.astype(np.float32) - self.mu) / self.sd).astype(np.float32)

    def sym_rows(self):
        A = sp.csr_matrix((np.ones(self.N * K), (np.repeat(np.arange(self.N), K), self.nbr_idx.ravel())), shape=(self.N, self.N))
        S = A.maximum(A.T).tocsr()
        rows = []
        for i in range(self.N):
            nb = S.indices[S.indptr[i]:S.indptr[i + 1]]
            rows.append(np.concatenate([[i], nb[nb != i]]))
        for j in range(self.V):
            rows.append(np.concatenate([[self.N + j], self.va_nbr[j]]))
        return rows


def rows_to_sparse(rows, n):
    lens = np.array([len(r) for r in rows])
    ri = np.repeat(np.arange(len(rows)), lens)
    ci_ = np.concatenate(rows)
    w = np.repeat(1.0 / lens, lens)
    return sp.csr_matrix((w, (ri, ci_)), shape=(len(rows), n))


def agg_np(M, q):
    if q == 0:
        return M.mean(axis=-2)
    n = M.shape[-2]
    S = np.sort(M, axis=-2)
    return S[..., q:n - q, :].mean(axis=-2)


def agg_q(agg, n):
    if agg == "mean":
        return 0
    if agg == "median":
        return (n - 1) // 2
    return TRIM_Q[agg]


class Net:
    def __init__(self, params, agg="mean"):
        self.W0 = params["W0"].astype(np.float64)
        self.b0 = params["b0"].astype(np.float64)
        self.W1 = params["W1"].astype(np.float64)
        self.b1 = params["b1"].astype(np.float64)
        self.agg = agg

    def msg0(self, F):
        return F.astype(np.float64) @ self.W0

    def h1(self, M0rows):
        return np.maximum(agg_np(M0rows, agg_q(self.agg, M0rows.shape[-2])) + self.b0, 0.0)

    def z(self, H1rows):
        if self.agg == "mean":
            return H1rows.mean(axis=-2) @ self.W1 + self.b1
        M1 = H1rows @ self.W1
        return agg_np(M1, agg_q(self.agg, M1.shape[-2])) + self.b1

    def full(self, M0, R):
        if isinstance(R, list):
            A = rows_to_sparse(R, M0.shape[0])
            assert self.agg == "mean"
            H1 = np.maximum(A @ M0 + self.b0, 0.0)
            Z = A @ (H1 @ self.W1) + self.b1
            return H1, Z
        H1 = np.zeros((R.shape[0], self.W0.shape[1]))
        for s in range(0, R.shape[0], 4096):
            H1[s:s + 4096] = self.h1(M0[R[s:s + 4096]])
        Z = np.zeros((R.shape[0], 2))
        for s in range(0, R.shape[0], 4096):
            Z[s:s + 4096] = self.z(H1[R[s:s + 4096]])
        return H1, Z


def gvote(Z):
    return Z[..., 1] - Z[..., 0]


def load_gcn(seed, agg="mean", sym=False, path=None):
    z = np.load(path or f"cache/gcn/{gcn_name(seed, agg, sym)}.npz", allow_pickle=True)
    params = {k: z[k] for k in ["W0", "b0", "W1", "b1"]}
    return z, params


def choose_lambda(e_val, g_val, y_val, mix="log"):
    best = None
    grid = {}
    for lam in LAMBDAS:
        s = mix_score(e_val, g_val, lam, mix)
        acc = float(((s > 0).astype(int) == y_val).mean())
        grid[lam] = acc
        if best is None or acc > best[1] + 1e-12:
            best = (lam, acc)
    return best[0], best[1], grid


def mix_score(e, g, lam, mix="log"):
    if mix == "log":
        return (1 - lam) * e + lam * g
    pe = 1.0 / (1.0 + np.exp(-e))
    pg = 1.0 / (1.0 + np.exp(-g))
    return (1 - lam) * pe + lam * pg - 0.5


def first_flip(curve, e, lam, mix="log"):
    s = mix_score(e, curve, lam, mix)
    if s[0] <= 0:
        return -1
    hit = np.flatnonzero(s[1:] <= 0)
    return int(hit[0] + 1) if len(hit) else np.inf


class Decoys:
    def __init__(self, base, mask=MASK, enc_path=None):
        name = f"{mask}_{TAG}"
        self.meta = pd.read_csv(f"cache/decoy/{name}_meta.csv", keep_default_na=False)
        z = np.load(enc_path or f"cache/decoy/{name}_enc.npz", allow_pickle=True)
        kpos = {k: i for i, k in enumerate(z["key"])}
        order = np.array([kpos[k] for k in self.meta["key"]])
        self.s_D = z["logodds"].astype(np.float64)[order]
        self.F = base.std(z["vec"][order])
        self.X = sp.load_npz(f"cache/decoy/{name}_tfidf.npz").tocsr()
        self.Xg = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
        assert self.Xg.shape[0] == base.N
        self.base = base
        self.nn_idx = None

    def graph_cos(self, idx):
        C = (self.X[idx] @ self.Xg.T).toarray()
        return C

    def own_rows(self, bs=500):
        n = self.X.shape[0]
        nn = np.zeros((n, K), dtype=np.int64)
        ns = np.zeros((n, K))
        XgT = self.Xg.T.tocsc()
        for s in range(0, n, bs):
            S = (self.X[s:s + bs] @ XgT).toarray()
            part = np.argpartition(-S, K, axis=1)[:, :K]
            sims = np.take_along_axis(S, part, axis=1)
            o = np.argsort(-sims, axis=1, kind="stable")
            nn[s:s + bs] = np.take_along_axis(part, o, axis=1)
            ns[s:s + bs] = np.take_along_axis(sims, o, axis=1)
        self.nn_idx, self.nn_sim = nn, ns
        return nn, ns


def insert_p1(S, L, cos_d, new_ids):
    S, L = S.copy(), L.copy()
    states = []
    for j in np.argsort(-cos_d, kind="stable"):
        k = int(np.argmin(S))
        if cos_d[j] > S[k]:
            L[k], S[k] = new_ids[j], cos_d[j]
        states.append((L.copy(), S.copy()))
    return states


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(obj, open(path, "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else (None if o is None else str(o)))
