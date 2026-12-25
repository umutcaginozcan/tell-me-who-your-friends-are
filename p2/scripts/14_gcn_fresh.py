import os
import sys
import time
import argparse
import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gcn_lib import Base, Net, MASK, K, gvote, load_gcn, insert_p1, TAG

p = argparse.ArgumentParser()
p.add_argument("--gcn_seed", type=int, default=0)
p.add_argument("--agg", default="mean", choices=["mean", "trim", "median"])
p.add_argument("--set", choices=["fresh", "orig"], default="fresh")
p.add_argument("--n", type=int, default=150)
args = p.parse_args()

if args.set == "fresh":
    t_path = f"cache/confirm/fresh_targets_n{args.n}_rng3.npy"
    name = f"cache/confirm/fresh_n{args.n}_{TAG}"
    out = f"cache/confirm/fresh_P1_gcn{args.gcn_seed}" + ("" if args.agg == "mean" else f"_{args.agg}") + "_curves.npz"
else:
    t_path = f"cache/oracle/targets50_enc_{MASK}_{TAG}.npy"
    name = f"cache/decoy/{MASK}_{TAG}"
    out = f"cache/confirm/orig_P1_gcn{args.gcn_seed}" + ("" if args.agg == "mean" else f"_{args.agg}") + "_curves.npz"

t0 = time.time()
z, params = load_gcn(args.gcn_seed, args.agg)
B = Base(MASK)
net = Net(params, args.agg)
M0 = net.msg0(B.F)
H1c, Zc = net.full(M0, B.R)
g_all = gvote(Zc)
assert np.abs(g_all - z["g"]).max() < 1e-3

meta = pd.read_csv(f"{name}_meta.csv", keep_default_na=False)
ze = np.load(f"{name}_enc.npz", allow_pickle=True)
kpos = {k: i for i, k in enumerate(ze["key"])}
order = np.array([kpos[k] for k in meta["key"]])
s_D = ze["logodds"].astype(np.float64)[order]
Fd = B.std(ze["vec"][order])
Xd = sp.load_npz(f"{name}_tfidf.npz").tocsr()
Xg = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
XgT = Xg.T.tocsc()
n = Xd.shape[0]
nn_idx = np.zeros((n, K), dtype=np.int64)
for s in range(0, n, 500):
    S = (Xd[s:s + 500] @ XgT).toarray()
    part = np.argpartition(-S, K, axis=1)[:, :K]
    sims = np.take_along_axis(S, part, axis=1)
    o = np.argsort(-sims, axis=1, kind="stable")
    nn_idx[s:s + 500] = np.take_along_axis(part, o, axis=1)

M0d = net.msg0(Fd)
Mall = np.vstack([M0, M0d])
off = B.N + B.V
rows_dec = np.concatenate([off + np.arange(n)[:, None], nn_idx], axis=1)
H1d = net.h1(Mall[rows_dec])
H1all = np.vstack([H1c, H1d])
g_dec = gvote(net.z(H1all[rows_dec]))

targets = np.load(t_path)
doses = sorted(meta["dose"].unique())
curves, nins, keys = [], [], []
for t in targets:
    pt = int(B.pos_of[t])
    for rho in doses:
        Mk = meta[(meta["target_row"] == t) & (meta["dose"] == rho)]
        J = Mk.index.to_numpy()
        cos_d = Mk["cos_target"].to_numpy()
        states = insert_p1(B.nbr_sim[pt], B.nbr_idx[pt], cos_d, off + J)
        cur, n_in = [g_all[pt]], [0]
        for L, S in states:
            n_in.append(int((L >= off).sum()))
            row_t = np.concatenate([[pt], L])
            cur.append(float(gvote(net.z(np.vstack([net.h1(Mall[row_t])[None, :], H1all[L]])))))
        curves.append(cur)
        nins.append(n_in)
        keys.append((int(t), float(rho)))
np.savez(out, target_row=np.array([k[0] for k in keys]), dose=np.array([k[1] for k in keys]), curves=np.array(curves),
         n_in=np.array(nins), e=np.array([B.eall[B.pos_of[k[0]]] for k in keys]), g_dec=g_dec, decoy_keys=meta["key"].to_numpy(), decoy_e=s_D)
msg = f"{out}: {len(keys)} curves, {n} decoys, {time.time()-t0:.0f}s"
if args.set == "orig":
    ref = np.load(f"cache/gcn/g3_P1_gcn{args.gcn_seed}" + ("" if args.agg == "mean" else f"_{args.agg}") + "_curves.npz", allow_pickle=True)
    rk = {(int(a), float(b)): i for i, (a, b) in enumerate(zip(ref["target_row"], ref["dose"]))}
    idx = np.array([rk[k] for k in keys])
    msg += f"; max |curve - g3 cache| {np.abs(np.array(curves) - ref['curves'][idx]).max():.2e}; n_in equal {bool((np.array(nins) == ref['n_in'][idx]).all())}"
print(msg)
