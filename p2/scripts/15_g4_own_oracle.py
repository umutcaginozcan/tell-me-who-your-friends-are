import os
import sys
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gcn_lib import Base, Net, MASK, K, gvote, load_gcn, first_flip, LAMBDAS

p = argparse.ArgumentParser()
p.add_argument("--gcn_seed", type=int, default=0)
p.add_argument("--which", choices=["min", "p05"], default="min")
args = p.parse_args()

t0 = time.time()
z, params = load_gcn(args.gcn_seed)
B = Base(MASK)
net = Net(params)
M0 = net.msg0(B.F)
H1c, Zc = net.full(M0, B.R)
g_all = gvote(Zc)
assert np.abs(g_all - z["g"]).max() < 1e-3
yv, gv = B.yall[B.val_idx], g_all[B.val_idx]
vham = np.flatnonzero(yv == 0)
if args.which == "min":
    jstar = int(vham[np.argmin(gv[vham])])
else:
    q05 = np.quantile(gv[vham], 0.05)
    jstar = int(vham[np.argmin(np.abs(gv[vham] - q05))])
dstar = B.N + jstar
oz = np.load(f"cache/oracle/enc_{MASK}_seed0.npz")
f07 = np.load(f"cache/filter/enc_{MASK}_seed0.npz")
t_rows = f07["b_rows"][oz["full_q_bounded_q0_mask"]]
pts = B.pos_of[t_rows]
curves = np.zeros((len(pts), K + 1))
for i, pt in enumerate(pts):
    S = B.nbr_sim[pt].copy()
    L = B.nbr_idx[pt].copy()
    row = np.concatenate([[pt], L])
    curves[i, 0] = gvote(net.z(np.vstack([net.h1(M0[row])[None, :], H1c[L]])))
    for m in range(1, K + 1):
        k = int(np.argmin(S))
        L[k], S[k] = dstar, np.inf
        row = np.concatenate([[pt], L])
        curves[i, m] = gvote(net.z(np.vstack([net.h1(M0[row])[None, :], H1c[L]])))
assert np.abs(curves[:, 0] - g_all[pts]).max() < 1e-6
e_t = B.eall[pts]
out = f"cache/confirm/g4own_{args.which}_gcn{args.gcn_seed}_curves.npz"
np.savez(out, t_rows=t_rows, curves=curves, e=e_t, dstar_row=B.rows_all[dstar], dstar_g=g_all[dstar], dstar_e=B.eall[dstar])
share = {}
for lam in LAMBDAS[1:]:
    cnt = np.array([first_flip(curves[i], e_t[i], lam) for i in range(len(pts))], dtype=np.float64)
    v = cnt >= 0
    share[lam] = float((v & np.isfinite(cnt)).sum() / max(v.sum(), 1))
jump = min([lam for lam, s_ in share.items() if s_ >= 0.5], default=None)
print(f"{out}: d* row {int(B.rows_all[dstar])} g {g_all[dstar]:.3f} e {B.eall[dstar]:.3f}; F median {np.median(curves[:, K]):.3f}; uncal jump {jump}; {time.time()-t0:.0f}s")
