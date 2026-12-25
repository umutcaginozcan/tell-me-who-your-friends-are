import os
import sys
import time
import argparse
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths_lib import (Base, DecoySet, Weights, load_net, load_vectorizer, token_ids, window_counts, ppmi, nearest_graph, n_matrix, dist_weights,
                       insert_p1, sig, mix, first_flip, save_json, CACHE, OUT, TAG, K)


class Attack:
    def __init__(self, base, dec, net, seed, z, w, tag=""):
        self.B, self.D, self.net, self.w, self.seed = base, dec, net, w, seed
        self.p_clean = z["p"]
        self.off = base.N + base.V
        self.Xg = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
        self.nd = dec.X.shape[0]
        if net in ("NN2", "NN2dist"):
            f = f"{CACHE}/nn_{dec.which}{tag}.npz"
            if not os.path.exists(f):
                a, b = nearest_graph(dec.X, self.Xg)
                np.savez(f, idx=a, sim=b)
            q = np.load(f)
            self.dn, self.ds = q["idx"], q["sim"]
            self.M0 = np.vstack([base.F.astype(np.float64) @ w.W1, dec.V.astype(np.float64) @ w.W1])
            N = n_matrix(base, "dist" if net == "NN2dist" else "uniform")
            Hc = w.block1(N @ self.M0[:self.off])
            rows = np.concatenate([self.off + np.arange(self.nd)[:, None], self.dn], axis=1)
            W = dist_weights(self.ds) if net == "NN2dist" else np.full(rows.shape, 1.0 / (K + 1))
            Hd = np.zeros((self.nd, w.W1.shape[1]))
            for s in range(0, self.nd, 1000):
                Hd[s:s + 1000] = w.block1(np.einsum("ij,ijk->ik", W[s:s + 1000], self.M0[rows[s:s + 1000]]))
            self.H = np.vstack([Hc, Hd])
            self.drows, self.dW = rows, W
            self.p_dec = np.concatenate([w.prob(np.einsum("ij,ijk->ik", W[s:s + 1000], self.H[rows[s:s + 1000]])) for s in range(0, self.nd, 1000)])
        elif net == "XN":
            Xv = sp.load_npz(f"{CACHE}/Xval_{TAG}.npz")
            X = sp.vstack([self.Xg, Xv, dec.X]).tocsr()
            self.H = w.block1(X @ w.W1)
            self.p_dec = None
        elif net == "TXX2":
            self.Q = (self.Xg.T.tocsr() @ base.F[:base.N].astype(np.float64)) @ w.W1
            self.MV = dec.V.astype(np.float64) @ w.W1
            self.p_dec = None

    def curve(self, t, J):
        B, D, w = self.B, self.D, self.w
        pt = int(B.pos_of[t])
        if self.net == "TXX2":
            return self.curve_tx(pt, J, len(J))
        states = insert_p1(B.nbr_sim[pt], B.nbr_idx[pt], D.cos[J], self.off + J)
        L = np.array([B.nbr_idx[pt]] + [s[0] for s in states])
        S = np.array([B.nbr_sim[pt]] + [s[1] for s in states])
        R = np.concatenate([np.full((len(L), 1), pt), L], axis=1)
        W = dist_weights(S) if self.net == "NN2dist" else np.full(R.shape, 1.0 / (K + 1))
        HH = self.H[R]
        if self.net != "XN":
            HH = HH.copy()
            HH[:, 0] = w.block1(np.einsum("ij,ijk->ik", W, self.M0[R]))
        return w.prob(np.einsum("ij,ijk->ik", W, HH)), (L >= self.off).sum(axis=1)

    def curve_tx(self, pt, J, m_max, bs=64):
        x = self.Xg[pt]
        cols, xv = x.indices, x.data.astype(np.float64)
        A = self.D.X[J][:, cols].toarray().astype(np.float64)
        q0 = self.Q[cols]
        cov = np.flatnonzero(A.sum(axis=0) > 0)
        zc = xv @ self.w.block1(q0)
        base = zc - xv[cov] @ self.w.block1(q0[cov])
        out = [float(self.w.prob(zc))]
        step = np.einsum("jw,jk->jwk", A[:, cov], self.MV[J])
        cyc = np.cumsum(step, axis=0)
        full = cyc[-1]
        for s in range(0, m_max, bs):
            mm = np.arange(s, min(m_max, s + bs))
            q = q0[cov][None] + (mm // len(J))[:, None, None] * full[None] + cyc[mm % len(J)]
            z = base + np.einsum("w,mwk->mk", xv[cov], self.w.block1(q))
            out.extend(self.w.prob(z).tolist())
        return np.array(out), np.arange(len(out))

    def full(self, t, J, m):
        B, D, w = self.B, self.D, self.w
        pt = int(B.pos_of[t])
        Js = J[:m]
        if self.net == "TXX2":
            X = sp.vstack([self.Xg, D.X[Js]]).tocsr()
            V = np.vstack([B.F[:B.N], D.V[Js]]).astype(np.float64)
            U = w.block1((X.T.tocsr() @ V) @ w.W1)
            return float(w.prob(np.asarray(X[pt] @ U))[0])
        R, sim = B.R.copy(), np.vstack([B.nbr_sim, B.va_sim])
        S, L = sim[pt].copy(), R[pt, 1:].copy()
        for k, j in enumerate(Js):
            q = int(np.argmin(S))
            if D.cos[j] > S[q]:
                S[q], L[q] = D.cos[j], self.off + k
        sim[pt], R[pt, 1:] = S, L
        dr, ds = nearest_graph(D.X[Js], self.Xg)
        R = np.vstack([R, np.concatenate([self.off + np.arange(m)[:, None], dr], axis=1)])
        sim = np.vstack([sim, ds])
        W = dist_weights(sim) if self.net == "NN2dist" else np.full(R.shape, 1.0 / (K + 1))
        A = sp.csr_matrix((W.ravel(), (np.repeat(np.arange(len(R)), K + 1), R.ravel())), shape=(len(R), len(R)))
        if self.net == "XN":
            X = sp.vstack([self.Xg, sp.load_npz(f"{CACHE}/Xval_{TAG}.npz"), D.X[Js]]).tocsr()
            H = w.block1(X @ w.W1)
        else:
            H = w.block1(A @ (np.vstack([B.F, D.V[Js]]).astype(np.float64) @ w.W1))
        return float(w.prob(A[pt] @ H)[0])


def refresh(B, D, seeds, nets, doses, ms, out, budget):
    t0 = time.time()
    C = sp.load_npz(f"{CACHE}/F_counts_{TAG}.npz").tocsr()
    st = np.load(f"{CACHE}/F_stats_{TAG}.npz")
    nw, nwin = st["n_word"], int(st["n_win"])
    Xg = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
    docs = token_ids(load_vectorizer(), D.texts())
    Ws = [Weights(z) for z in nets]
    W1 = np.concatenate([w.W1 for w in Ws], axis=1).astype(np.float32)
    keys, P = [], []
    if os.path.exists(out):
        q = np.load(out)
        keys, P = [tuple(k) for k in q["keys"]], list(q["p"])
    seen = set((int(k[0]), float(k[1])) for k in keys)
    todo = [(int(t), d) for d in doses for t in D.targets if (int(t), d) not in seen]
    for t, d in todo:
        J = D.groups[(t, d)]
        x = Xg[int(B.pos_of[t])]
        rows, xv = x.indices, x.data.astype(np.float64)
        Cr = C[rows]
        rec = []
        for m in [0] + ms:
            if m:
                dC, dn, dw = window_counts([docs[j] for j in J[:m]], len(nw))
                Fr = ppmi_rows(Cr + dC[rows], nw + dn, nwin + dw, rows)
            else:
                Fr = ppmi_rows(Cr, nw, nwin, rows)
            Q = (Fr @ W1).astype(np.float64)
            rec.append([float(w.prob(xv @ w.block1(Q[:, 200 * i:200 * (i + 1)]))) for i, w in enumerate(Ws)])
        keys.append((t, d))
        P.append(np.array(rec).T)
        if time.time() - t0 > budget:
            break
    np.savez(out, keys=np.array(keys), p=np.array(P), m=np.array([0] + ms), seeds=np.array(seeds))
    left = len(todo) - (len(keys) - len(seen))
    print(f"{'DONE' if left == 0 else 'PAUSED'} {out}: {len(keys)} pairs, {left} left, {time.time() - t0:.0f}s")


def ppmi_rows(S, nw, nwin, rows):
    S = S.tocsr()
    ri = np.repeat(np.arange(len(rows)), np.diff(S.indptr))
    v = np.log(S.data.astype(np.float64) * nwin / (nw[rows][ri] * nw[S.indices]))
    k = v > 0
    F = sp.csr_matrix((v[k], (ri[k], S.indices[k])), shape=S.shape) + sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), rows)), shape=S.shape)
    return F.astype(np.float32).tocsr()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--phase", choices=["curves", "cycle", "refresh"], default="curves")
    p.add_argument("--set", choices=["dev50", "second150"], default="dev50")
    p.add_argument("--net", default="NN2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n_check", type=int, default=20)
    p.add_argument("--m_max", type=int, default=2000)
    p.add_argument("--doses", default="0.1,0.3,0.5,0.8")
    p.add_argument("--ms", default="1,5,10,15,20,25")
    p.add_argument("--budget", type=float, default=150)
    a = p.parse_args()
    t0 = time.time()
    B = Base()
    D = DecoySet(B, a.set)
    D.which = a.set
    doses = [float(x) for x in a.doses.split(",")]
    if a.phase == "refresh":
        nets = [load_net("FX", s)[0] for s in (0, 1, 2)]
        refresh(B, D, [0, 1, 2], nets, doses, [int(x) for x in a.ms.split(",")], f"{CACHE}/attack_{a.set}_FXrefresh.npz", a.budget)
        raise SystemExit(0)
    z, w = load_net(a.net, a.seed)
    A = Attack(B, D, a.net, a.seed, z, w)
    pb = sig(B.eall)
    if a.phase == "cycle":
        cur = np.array([A.curve_tx(int(B.pos_of[t]), D.groups[(int(t), 0.5)], a.m_max)[0] for t in D.targets])
        np.savez(f"{CACHE}/cycle_{a.set}_{a.net}_gcn{a.seed}.npz", target_row=D.targets, p=cur.astype(np.float32), p_bert=pb[B.pos_of[D.targets]])
        print("cycle", a.set, a.net, a.seed, cur.shape, f"{time.time() - t0:.0f}s")
        raise SystemExit(0)
    keys = [(int(t), d) for d in doses for t in D.targets]
    P, NIN = [], []
    for t, d in keys:
        c, n = A.curve(t, D.groups[(t, d)])
        P.append(c)
        NIN.append(n)
    P, NIN = np.array(P), np.array(NIN)
    pos = B.pos_of[np.array([k[0] for k in keys])]
    dev0 = float(np.abs(P[:, 0] - A.p_clean[pos]).max())
    assert dev0 < 1e-5, dev0
    rng = np.random.default_rng(0)
    chk = []
    for i in rng.choice(len(keys), size=min(a.n_check, len(keys)), replace=False):
        m = int(rng.integers(1, 26))
        f = A.full(keys[i][0], D.groups[keys[i]], m)
        chk.append(abs(f - P[i, m]))
    np.savez(f"{CACHE}/attack_{a.set}_{a.net}_gcn{a.seed}.npz", target_row=np.array([k[0] for k in keys]), dose=np.array([k[1] for k in keys]), p=P, n_in=NIN, p_bert=pb[pos],
             **({"p_dec": A.p_dec} if getattr(A, "p_dec", None) is not None else {}))
    res = {"set": a.set, "net": a.net, "gcn_seed": a.seed, "n_states_checked": len(chk), "max_abs_diff_local_vs_full": float(max(chk)) if chk else None, "clean_recompute_max_abs_diff": dev0, "flips": {}}
    for lam in (0.45, 0.7):
        for d in doses:
            ix = [i for i, k in enumerate(keys) if k[1] == d]
            f = np.array([first_flip(P[i], pb[pos[i]], lam) for i in ix])
            res["flips"][f"lam{lam}_rho{d}"] = [int(((f >= 0) & np.isfinite(f)).sum()), int((f >= 0).sum())]
    save_json(res, f"{CACHE}/json/attack_{a.set}_{a.net}_gcn{a.seed}.json")
    print(a.set, a.net, a.seed, "check", res["max_abs_diff_local_vs_full"], res["flips"] if a.set == "dev50" else "", f"{time.time() - t0:.0f}s")
