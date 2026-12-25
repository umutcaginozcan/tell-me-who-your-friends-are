import gc
import os
import sys
import time
import argparse
import numpy as np
import scipy.sparse as sp

p = argparse.ArgumentParser()
p.add_argument("--net", required=True)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--lr", type=float, default=None)
p.add_argument("--dropout", type=float, default=None)
p.add_argument("--tune", action="store_true")
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--patience", type=int, default=30)
p.add_argument("--threads", type=int, default=4)
p.add_argument("--budget", type=float, default=160.0)
p.add_argument("--mask", default="labeled_05")
p.add_argument("--enc", default="")
p.add_argument("--tag", default="")
p.add_argument("--index", choices=["graph", "archive"], default="graph")
p.add_argument("--shuffle_f", action="store_true")
p.add_argument("--min_df", type=int, default=0)
p.add_argument("--fixed", action="store_true")
args = p.parse_args()
T_START = time.time()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths_lib import (Base, K, TAG, CACHE, OUT, H1, H2, SLOPE, Weights, load_vectorizer, token_ids, window_counts, ppmi,
                       val_X, n_matrix, sig, save_json, pmap, nearest_graph)

os.makedirs(CACHE, exist_ok=True)
os.makedirs(f"{CACHE}/tune", exist_ok=True)
os.makedirs(f"{CACHE}/json", exist_ok=True)
os.makedirs(OUT, exist_ok=True)

if args.net == "F":
    if os.path.exists(f"{CACHE}/F_ppmi_{TAG}.npz"):
        raise SystemExit("exists")
    B = Base()
    vec = load_vectorizer()
    t0 = time.time()
    docs = token_ids(vec, B.df["text"].to_numpy()[B.nodes])
    t1 = time.time()
    m = len(vec.vocabulary_)
    C, nw, nwin = window_counts(docs, m)
    F = ppmi(C, nw, nwin)
    t2 = time.time()
    sp.save_npz(f"{CACHE}/F_ppmi_{TAG}.npz", F, compressed=False)
    sp.save_npz(f"{CACHE}/F_counts_{TAG}.npz", C, compressed=False)
    np.savez(f"{CACHE}/F_stats_{TAG}.npz", n_word=nw, n_win=nwin)
    save_json({"n_windows": nwin, "n_docs": B.N, "nnz_pairs": int(C.nnz), "nnz_F_with_diagonal": int(F.nnz), "nnz_F_without_diagonal": int(F.nnz - m),
               "symmetric_max_abs_diff": float(abs(F - F.T).max()), "words_without_window": int((nw == 0).sum()), "sec_tokenise": t1 - t0, "sec_build": t2 - t1},
              f"{OUT}/F_graph.json")
    print(open(f"{OUT}/F_graph.json").read())
    raise SystemExit(0)

import torch
import torch.nn.functional as Fn

torch.set_num_threads(1 if args.net in ("FX", "XN", "TXX1", "NN1", "IX") else args.threads)
NT = args.threads


def tcsr(A):
    A = A.tocsr().astype(np.float32)
    A.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(A.indptr.astype(np.int64)), torch.from_numpy(A.indices.astype(np.int64)), torch.from_numpy(A.data), size=A.shape)


def chunks(A, n):
    A = A.tocsr()
    c = np.searchsorted(A.indptr, np.linspace(0, A.nnz, n + 1)).astype(int)
    c[0], c[-1] = 0, A.shape[0]
    c = np.unique(c)
    return [tcsr(A[a:b]) for a, b in zip(c[:-1], c[1:])]


class SpMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, W, op):
        ctx.op = op
        return torch.cat(pmap(lambda c: c @ W, op.A, NT))

    @staticmethod
    def backward(ctx, G):
        return torch.cat(pmap(lambda c: c @ G, ctx.op.At, NT)), None


class Op:
    def __init__(self, A, grad=True):
        self.A = chunks(A, NT)
        self.At = chunks(A.T.tocsr(), NT) if grad else None

    def __call__(self, W):
        return SpMM.apply(W, self)


def shuffled(F):
    F = F.tocsr().copy()
    rng = np.random.default_rng(0)
    perm = rng.permutation(F.shape[1])
    ri = np.repeat(np.arange(F.shape[0]), np.diff(F.indptr))
    off = F.indices != ri
    G = sp.csr_matrix((F.data[off], (ri[off], perm[F.indices[off]])), shape=F.shape)
    return (G + sp.csr_matrix((F.data[~off], (ri[~off], ri[~off])), shape=F.shape)).tocsr()


def build(net, B, enc_mask):
    Xg = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
    arch = np.flatnonzero(B.split_all[:B.N] == "archive")
    keep = np.ones(B.N, bool)
    if args.index == "archive":
        keep = B.split_all[:B.N] == "archive"
    M = sp.diags(keep.astype(np.float32))
    n = B.N + B.V
    if net in ("FX", "IX", "XN", "TXX1", "TXX2"):
        Xv = f"{CACHE}/Xval_{TAG}.npz"
        if not os.path.exists(Xv):
            sp.save_npz(Xv, val_X(load_vectorizer(), B))
        X = sp.vstack([Xg, sp.load_npz(Xv)]).tocsr()
        if args.min_df:
            df = np.bincount(Xg.indices, minlength=Xg.shape[1])
            X = (X @ sp.diags((df > args.min_df).astype(np.float32))).tocsr()
            X.eliminate_zeros()
            Xg = X[:B.N]
    if args.index == "archive" and net in ("XN", "NN2"):
        f = f"{CACHE}/knn_archive_{TAG}.npz"
        if not os.path.exists(f):
            Q = sp.vstack([Xg, sp.load_npz(f"{CACHE}/Xval_{TAG}.npz")]).tocsr()
            idx, sim = nearest_graph(Q, Xg[arch], k=K + 1)
            idx = arch[idx]
            L = np.zeros((n, K), dtype=np.int64)
            for i in range(n):
                L[i] = idx[i][idx[i] != i][:K]
            np.savez(f, nbr=L)
        B.R[:, 1:] = np.load(f)["nbr"]
    N = n_matrix(B, "dist" if net == "NN2dist" else "uniform") if net in ("XN", "NN1", "NN2", "NN2dist") else None
    if net == "FX":
        if args.index == "archive":
            f = f"{CACHE}/F_ppmi_archive_{TAG}.npz"
            if not os.path.exists(f):
                C, nw, nwin = window_counts(token_ids(load_vectorizer(), B.df["text"].to_numpy()[B.nodes[arch]]), X.shape[1])
                nw = np.maximum(nw, 1)
                sp.save_npz(f, ppmi(C, nw, nwin), compressed=False)
            return sp.load_npz(f).tocsr(), None, X
        F = sp.load_npz(f"{CACHE}/F_ppmi_{TAG}.npz").tocsr()
        return (shuffled(F) if args.shuffle_f else F), None, X
    if net == "IX":
        return sp.identity(X.shape[1], format="csr", dtype=np.float32), None, X
    if net == "XN":
        return X, None, N
    if net == "TXX1":
        return Xg.T.tocsr(), None, X
    if net == "TXX2":
        return None, ((M @ Xg).T.tocsr() @ B.F[:B.N]).astype(np.float32), X
    if net == "NN1":
        S = N[:, :B.N].tocsr()
        return S, None, N
    return None, np.asarray(N @ B.F.astype(np.float64)).astype(np.float32), N


def sub(S1, D1, S2, rows):
    S2r = S2[rows].tocsr()
    cols = np.unique(S2r.indices)
    return (S1[cols] if S1 is not None else None), (D1[cols] if D1 is not None else None), S2r[:, cols]


def make(seed, d_in):
    torch.manual_seed(seed)
    P = {}
    for k, shape in [("W1", (d_in, H1)), ("W2", (H1, H2)), ("W3", (H2, 2))]:
        P[k] = torch.empty(*shape)
        torch.nn.init.xavier_uniform_(P[k])
    for k, d, v in [("b1", H1, 0.0), ("g1", H1, 1.0), ("s1", H1, 0.0), ("b2", H2, 0.0), ("g2", H2, 1.0), ("s2", H2, 0.0), ("b3", 2, 0.0)]:
        P[k] = torch.full((d,), v)
    for t in P.values():
        t.requires_grad_(True)
    return P


def forward(P, first, second, drop, train):
    Y = first(P["W1"]) + P["b1"]
    H = Fn.dropout(Fn.leaky_relu(Fn.layer_norm(Y, (H1,), P["g1"], P["s1"]), SLOPE), drop, train)
    Y = second(H) @ P["W2"] + P["b2"]
    H = Fn.dropout(Fn.leaky_relu(Fn.layer_norm(Y, (H2,), P["g2"], P["s2"]), SLOPE), drop, train)
    return H @ P["W3"] + P["b3"]


B = Base(args.mask, args.enc or None)
S1, D1, S2 = build(args.net, B, args.mask)
d_in = D1.shape[1] if D1 is not None else S1.shape[1]
tr, va, ba = B.train_idx, B.val_idx, B.batch_idx
assert set(B.split_all[tr]) == {"archive"} and set(B.split_all[va]) == {"validation"}
ytr = torch.from_numpy(B.yall[tr])
yva = B.yall[va]
parts = {}
for nm, rows, grad in [("tr", tr, True), ("va", va, False)]:
    a, d, c = sub(S1, D1, S2, rows)
    if a is not None:
        first = Op(a, grad)
    else:
        dt = torch.from_numpy(d)
        first = (lambda dt: (lambda W: dt @ W))(dt)
    parts[nm] = (first, Op(c, grad))
    del a, d, c
if args.net in ("FX", "XN", "IX"):
    B.F = None
if args.net == "FX":
    S1 = None
gc.collect()


def run(seed, lr, drop, state_path):
    P = make(seed, d_in)
    opt = torch.optim.Adam(list(P.values()), lr=lr, weight_decay=5e-4)
    curve, best, ep0 = [], None, 1
    if os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        if st.get("done"):
            return st["best"], st["curve"], True
        with torch.no_grad():
            for k in P:
                P[k].copy_(st["P"][k])
        opt.load_state_dict(st["opt"])
        curve, best, ep0 = st["curve"], st["best"], st["ep"] + 1
        torch.set_rng_state(st["rng"])
    done = ep0 > args.epochs or (best is not None and (ep0 - 1) - best["epoch"] >= args.patience)
    ep = ep0 - 1
    while not done:
        ep += 1
        t = time.time()
        opt.zero_grad()
        Z = forward(P, *parts["tr"], drop, True)
        loss = Fn.cross_entropy(Z, ytr)
        loss.backward()
        opt.step()
        with torch.no_grad():
            Zv = forward(P, *parts["va"], drop, False).double()
            vl = float(Fn.cross_entropy(Zv, torch.from_numpy(yva)))
            vacc = float(((Zv[:, 1] - Zv[:, 0]).numpy() >= 0).astype(int).__eq__(yva).mean())
        curve.append([ep, float(loss.item()), vacc, vl])
        if args.fixed or best is None or vacc > best["val_acc"] + 1e-12 or (abs(vacc - best["val_acc"]) <= 1e-12 and vl < best["val_loss"]):
            best = {"epoch": ep, "val_acc": vacc, "val_loss": vl, "P": {k: v.detach().clone() for k, v in P.items()}}
        done = ep >= args.epochs or ep - best["epoch"] >= args.patience
        if not done and time.time() - T_START + 3 * (time.time() - t) + 8 > args.budget:
            torch.save({"P": {k: v.detach().clone() for k, v in P.items()}, "opt": opt.state_dict(), "curve": curve, "best": best, "ep": ep, "rng": torch.get_rng_state(), "done": False}, state_path)
            return best, curve, False
    torch.save({"best": best, "curve": curve, "done": True}, state_path)
    return best, curve, True


name = args.net + args.tag
os.makedirs(f"{CACHE}/tune", exist_ok=True)
if args.tune:
    grid = [(lr, dr) for lr in (0.001, 0.003, 0.01) for dr in (0.3, 0.6)]
    rows = []
    for lr, dr in grid:
        best, curve, ok = run(0, lr, dr, f"{CACHE}/tune/{name}_gcn0_lr{lr}_d{dr}.pt")
        if not ok:
            print(f"PAUSED {name} lr={lr} d={dr} at epoch {len(curve)} ({time.time() - T_START:.0f}s)")
            raise SystemExit(3)
        rows.append({"lr": lr, "dropout": dr, "val_acc": best["val_acc"], "val_loss": best["val_loss"], "best_epoch": best["epoch"], "epochs": len(curve)})
    o = sorted(rows, key=lambda r: (-r["val_acc"], r["val_loss"]))
    save_json({"net": name, "grid": rows, "chosen": o[0]}, f"{CACHE}/json/tune_{name}.json")
    print("TUNED", name, o[0])
    raise SystemExit(0)

import json
ch = json.load(open(f"{CACHE}/json/tune_{name}.json"))["chosen"] if args.lr is None or args.dropout is None else {}
lr = args.lr if args.lr is not None else ch["lr"]
dr = args.dropout if args.dropout is not None else ch["dropout"]
best, curve, ok = run(args.seed, lr, dr, f"{CACHE}/tune/{name}_gcn{args.seed}_lr{lr}_d{dr}.pt")
if not ok:
    print(f"PAUSED {name} seed={args.seed} at epoch {len(curve)}")
    raise SystemExit(3)
W = {k: v.numpy() for k, v in best["P"].items()}
wt = Weights(W)
if args.net == "FX":
    parts = None
    gc.collect()
    S1 = build("FX", B, args.mask)[0]
Y1 = D1 @ W["W1"] if D1 is not None else np.concatenate(pmap(lambda c: (c @ torch.from_numpy(W["W1"])).numpy(), chunks(S1, NT), NT))
Hh = wt.block1(Y1.astype(np.float64))
logit = wt.logit(S2 @ Hh)
pg = sig(logit)
y = B.yall
acc = lambda ix: float(((pg[ix] >= 0.5).astype(int) == y[ix]).mean())
np.savez(f"{CACHE}/{name}_gcn{args.seed}.npz", p=pg, logit=logit, rows_all=B.rows_all, n_graph=B.N, n_val=B.V, best_epoch=best["epoch"], **W)
res = {"net": name, "gcn_seed": args.seed, "mask": args.mask, "lr": lr, "dropout": dr, "n_train": len(tr), "best_epoch": best["epoch"], "epochs_run": len(curve),
       "val_acc": acc(va), "val_acc_during_training": best["val_acc"], "batch_acc_gcn_alone": acc(ba), "curve_epoch_trainloss_valacc_valloss": curve}
save_json(res, f"{CACHE}/json/train_{name}_gcn{args.seed}.json")
print({k: v for k, v in res.items() if not k.startswith("curve")}, f"{time.time() - T_START:.0f}s")
