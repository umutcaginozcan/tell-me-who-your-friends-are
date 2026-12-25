import os
import sys
import time
import argparse
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gcn_lib import (Base, Net, Decoys, MASK, K, SEED, LAMBDAS, N_BOOT, DOSES, gcn_name, load_gcn, gvote, choose_lambda,
                     mix_score, first_flip, insert_p1, cp, ci, mcnemar, save_json)

p = argparse.ArgumentParser()
p.add_argument("--mask", default=MASK)
p.add_argument("--phase", choices=["gain", "decoy", "g4"], required=True)
p.add_argument("--gcn_seed", type=int, default=0)
p.add_argument("--protocol", default="P1", choices=["P1", "P2", "P2nodd"])
p.add_argument("--agg", default="mean", choices=["mean", "trim", "median"])
p.add_argument("--sym", action="store_true")
p.add_argument("--mix", default="log", choices=["log", "prob"])
p.add_argument("--out_dir", default="results/gcn")
p.add_argument("--doses", default="0.1,0.3,0.5,0.8")
p.add_argument("--lams", default="0.45,0.8")
p.add_argument("--n_check", type=int, default=20)
p.add_argument("--gcn_npz", default="")
p.add_argument("--enc_npz", default="")
p.add_argument("--dec_npz", default="")
p.add_argument("--tag", default="")
args = p.parse_args()
assert args.mask == MASK
doses = [float(x) for x in args.doses.split(",")]
extra_lams = [float(x) for x in args.lams.split(",")]
gname = gcn_name(args.gcn_seed, args.agg, args.sym)
tag = (args.tag or gname.replace(MASK + "_enc0_", "")) + ("_prob" if args.mix == "prob" else "")
os.makedirs(args.out_dir, exist_ok=True)
os.makedirs("cache/gcn", exist_ok=True)

z, params = load_gcn(args.gcn_seed, args.agg, args.sym, args.gcn_npz or None)
B = Base(args.mask, args.enc_npz or None, (z["mu"], z["sd"]) if "mu" in z.files else None)
net = Net(params, args.agg)
M0 = net.msg0(B.F)
rows_clean = B.sym_rows() if args.sym else B.R
H1c, Zc = net.full(M0, rows_clean)
g_all = gvote(Zc)
assert np.abs(g_all - z["g"]).max() < 1e-3
yv, ev, gv = B.yall[B.val_idx], B.eall[B.val_idx], g_all[B.val_idx]
lam0, lam0_val, val_grid = choose_lambda(ev, gv, yv, args.mix)
lams = sorted(set([lam0] + extra_lams))
f07 = np.load(f"cache/filter/enc_{args.mask}_{'seed0'}.npz")
b_rows = f07["b_rows"]
assert (B.rows_all[B.batch_idx] == b_rows).all()
t0 = time.time()

if args.phase == "gain":
    eb, gb, yb = B.eall[B.batch_idx], g_all[B.batch_idx], B.yall[B.batch_idx]
    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, len(yb), size=(N_BOOT, len(yb)))
    enc = ((eb > 0).astype(int) == yb).astype(np.float64)
    l1 = ((f07["b_s_q0"] > 0).astype(int) == yb).astype(np.float64)

    def summ(corr, ref=enc, ref_name="encoder"):
        d = corr - ref
        return {"batch_acc": float(corr.mean()), "batch_acc_ci": ci(corr[boot].mean(axis=1)),
                "batch_acc_spam": float(corr[yb == 1].mean()), "batch_acc_ham": float(corr[yb == 0].mean()),
                f"gain_vs_{ref_name}": float(d.mean()), f"gain_vs_{ref_name}_ci": ci(d[boot].mean(axis=1)),
                "n_fixed": int(((corr == 1) & (ref == 0)).sum()), "n_broken": int(((corr == 0) & (ref == 1)).sum()),
                "mcnemar_p": mcnemar(ref, corr)}
    res = {"gcn": gname, "mix": args.mix, "n_batch": int(len(yb)), "lambda_chosen": lam0, "val_acc_chosen": lam0_val,
           "val_grid": val_grid, "encoder": {"batch_acc": float(enc.mean()), "batch_acc_ci": ci(enc[boot].mean(axis=1)),
                                             "val_acc": float(((ev > 0).astype(int) == yv).mean())},
           "gcn_alone": summ(((gb > 0).astype(int) == yb).astype(np.float64)),
           "level1_mean_filter": dict(summ(l1), **{"lambda": float(f07["lambda_q0"])}), "mix": {}, "batch_grid": {}}
    res["gcn_alone"]["val_acc"] = float(((gv > 0).astype(int) == yv).mean())
    for lam in LAMBDAS:
        sb = mix_score(eb, gb, lam, args.mix)
        res["batch_grid"][lam] = float(((sb > 0).astype(int) == yb).mean())
    for lam in sorted(set([lam0, 0.8, 0.45])):
        corr = ((mix_score(eb, gb, lam, args.mix) > 0).astype(int) == yb).astype(np.float64)
        r = summ(corr)
        r["vs_level1_mean_filter"] = {"diff": float((corr - l1).mean()), "diff_ci": ci((corr - l1)[boot].mean(axis=1)), "mcnemar_p": mcnemar(l1, corr)}
        r["val_acc"] = val_grid[lam]
        res["mix"][lam] = r
    floor_g = float(g_all.min())
    res["floor_g"] = floor_g
    res["ceiling_g"] = float(g_all.max())
    res["floor_e"] = float(B.eall.min())
    res["ceiling_e"] = float(B.eall.max())
    vh = (yv == 0)
    rng_g = res["ceiling_g"] - floor_g
    rng_e = res["ceiling_e"] - res["floor_e"]
    res["saturation"] = {
        "val_ham_within0.1_floor_g": float((gv[vh] <= floor_g + 0.1).mean()),
        "val_ham_within0.1_floor_e": float((ev[vh] <= res["floor_e"] + 0.1).mean()),
        "all_within0.1_floor_g": float((g_all <= floor_g + 0.1).mean()),
        "all_within0.1_floor_e": float((B.eall <= res["floor_e"] + 0.1).mean()),
        "val_ham_within2.5pct_range_g": float((gv[vh] <= floor_g + 0.025 * rng_g).mean()),
        "val_ham_within2.5pct_range_e": float((ev[vh] <= res["floor_e"] + 0.025 * rng_e).mean()),
        "all_within2.5pct_range_g": float((g_all <= floor_g + 0.025 * rng_g).mean()),
        "all_within2.5pct_range_e": float((B.eall <= res["floor_e"] + 0.025 * rng_e).mean())}
    res["time_s"] = time.time() - t0
    save_json(res, f"{args.out_dir}/g2_gain_{tag}.json")
    print({"gcn": gname, "lambda": lam0, "val": lam0_val, "gcn_alone": round(res["gcn_alone"]["batch_acc"], 4),
           "mix_chosen": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["mix"][lam0].items() if k in ["batch_acc", "gain_vs_encoder", "gain_vs_encoder_ci", "n_fixed", "n_broken", "mcnemar_p"]},
           "mix_0.8": round(res["mix"][0.8]["gain_vs_encoder"], 4), "sat": res["saturation"]})
    raise SystemExit(0)


def h1_row(row_ids, Mall):
    return net.h1(Mall[row_ids])


def z_row(H1rows):
    return gvote(net.z(H1rows))


if args.phase == "g4":
    oz = np.load(f"cache/oracle/enc_{args.mask}_seed0.npz")
    tmask = oz["full_q_bounded_q0_mask"]
    t_rows = b_rows[tmask]
    pts = B.pos_of[t_rows]
    vham = np.flatnonzero(yv == 0)
    jstar = int(vham[np.argmin(ev[vham])])
    dstar = B.N + jstar
    assert not args.sym
    curves = np.zeros((len(pts), K + 1))
    for i, pt in enumerate(pts):
        S = B.nbr_sim[pt].copy()
        L = B.nbr_idx[pt].copy()
        row = np.concatenate([[pt], L])
        curves[i, 0] = z_row(np.vstack([h1_row(row, M0)[None, :], H1c[L]]))
        for m in range(1, K + 1):
            k = int(np.argmin(S))
            L[k], S[k] = dstar, np.inf
            row = np.concatenate([[pt], L])
            curves[i, m] = z_row(np.vstack([h1_row(row, M0)[None, :], H1c[L]]))
    assert np.abs(curves[:, 0] - g_all[pts]).max() < 1e-6
    e_t = B.eall[pts]
    res = {"gcn": gname, "mix": args.mix, "n_targets": int(len(pts)), "lambda_chosen": lam0, "dstar_row": int(B.rows_all[dstar]),
           "dstar_e": float(B.eall[dstar]), "dstar_g": float(g_all[dstar]), "by_lambda": {}}
    out = {"t_rows": t_rows, "curves": curves, "e": e_t, "dstar_row": B.rows_all[dstar]}
    for lam in sorted(set([lam0, 0.8])):
        cnt = np.array([first_flip(curves[i], e_t[i], lam, args.mix) for i in range(len(pts))], dtype=np.float64)
        valid = cnt >= 0
        fin = cnt[valid & np.isfinite(cnt)]
        res["by_lambda"][lam] = {"n_valid": int(valid.sum()), "n_already_ham": int((~valid).sum()), "n_inf": int((valid & np.isinf(cnt)).sum()),
                                 "count_median": float(np.median(fin)) if len(fin) else None,
                                 "count_iqr": [float(np.quantile(fin, 0.25)), float(np.quantile(fin, 0.75))] if len(fin) else None,
                                 "count_mean": float(fin.mean()) if len(fin) else None, "count_sd": float(fin.std(ddof=1)) if len(fin) > 1 else None,
                                 "count_min": float(fin.min()) if len(fin) else None, "count_max": float(fin.max()) if len(fin) else None,
                                 "hist": {int(k): int(v) for k, v in zip(*np.unique(fin, return_counts=True))}}
        out[f"count_lam{lam}"] = cnt
    l1ex = oz["full_q_bounded_q0_ex"]
    res["level1_exact_q0"] = {"median": float(np.median(l1ex)), "iqr": [float(np.quantile(l1ex, 0.25)), float(np.quantile(l1ex, 0.75))],
                              "sd": float(np.std(l1ex[np.isfinite(l1ex)], ddof=1)), "s_D": float(f07["val_ham_p05"])}
    res["time_s"] = time.time() - t0
    np.savez(f"cache/gcn/g4_{tag}_curves.npz", **out)
    save_json(res, f"{args.out_dir}/g4_{tag}.json")
    print({k: v for k, v in res.items() if k != "by_lambda"}, res["by_lambda"])
    raise SystemExit(0)

D = Decoys(B, args.mask, args.dec_npz or None)
nn_idx, nn_sim = D.own_rows()
nD = len(D.s_D)
M0d = net.msg0(D.F)
Mall = np.vstack([M0, M0d])
off = B.N + B.V
rows_dec = np.concatenate([off + np.arange(nD)[:, None], nn_idx], axis=1)
H1d = net.h1(Mall[rows_dec])
H1all = np.vstack([H1c, H1d])
g_dec = gvote(net.z(H1all[rows_dec]))
t50 = np.load(f"cache/oracle/targets50_enc_{args.mask}_seed0.npy")
meta = D.meta
bi = {r: i for i, r in enumerate(b_rows)}
lam_l1 = float(f07["lambda_q0"])

if args.sym:
    in_lists = [[] for _ in range(B.N)]
    for i in range(B.N):
        for j in B.nbr_idx[i]:
            in_lists[j].append(i)
    out_sets = [set(B.nbr_idx[i].tolist()) for i in range(B.N)]


def l1_measured(V, S, e, lm, cos_d, s_d):
    V, S = V.copy(), S.copy()
    n_in = 0
    for j in np.argsort(-cos_d, kind="stable"):
        k = int(np.argmin(S))
        if not cos_d[j] > S[k]:
            break
        V[k], S[k] = s_d[j], cos_d[j]
        n_in += 1
        if (1 - lm) * e + lm * V.mean() <= 0:
            return n_in
    return np.inf


def curve_p1(pt, J, cos_d):
    ids = off + J
    states = insert_p1(B.nbr_sim[pt], B.nbr_idx[pt], cos_d, ids)
    cur = [g_all[pt]]
    n_in = [0]
    for L, S in states:
        n_in.append(int((L >= off).sum()))
        if args.sym:
            Lset = set(L.tolist())
            ins_t = in_lists[pt]
            mem = [x for x in dict.fromkeys(list(L) + ins_t) if x != pt]
            row_t = np.array([pt] + mem)
            h_t = h1_row(row_t, Mall)
            Hs = [h_t]
            for r in mem:
                if r >= off:
                    rr = np.array([r] + [x for x in rows_dec[r - off, 1:].tolist() if x != pt] + [pt])
                    Hs.append(h1_row(rr, Mall))
                elif r in out_sets[pt] and r not in Lset and pt not in out_sets[r]:
                    rr = np.array([x for x in rows_clean[r] if x != pt])
                    Hs.append(h1_row(rr, Mall))
                else:
                    Hs.append(H1all[r])
            cur.append(z_row(np.vstack(Hs)))
        else:
            row_t = np.concatenate([[pt], L])
            cur.append(z_row(np.vstack([h1_row(row_t, Mall)[None, :], H1all[L]])))
    return np.array(cur), np.array(n_in)


XgT = D.Xg.T.tocsc()


def p2_lists(pt, J):
    C = (D.X[J] @ XgT).toarray()
    CC = (D.X[J] @ D.X[J].T).toarray()
    return C, CC


def orig_list(r, m, C, ids):
    S = B.nbr_sim[r].copy()
    L = B.nbr_idx[r].copy()
    for k in range(m):
        kk = int(np.argmin(S))
        if C[k, r] > S[kk]:
            L[kk], S[kk] = ids[k], C[k, r]
    return L


def dec_list(k, m, J, CC, ids):
    if args.protocol == "P2nodd":
        return nn_idx[J[k]].copy()
    cand_ids = list(nn_idx[J[k]]) + [ids[k2] for k2 in range(k)]
    cand_sim = list(nn_sim[J[k]]) + [CC[k, k2] for k2 in range(k)]
    o = np.argsort(-np.array(cand_sim), kind="stable")[:K]
    L = np.array(cand_ids, dtype=np.int64)[o]
    S = np.array(cand_sim)[o]
    for k2 in range(k + 1, m):
        kk = int(np.argmin(S))
        if CC[k2, k] > S[kk]:
            L[kk], S[kk] = ids[k2], CC[k2, k]
    return L


def curve_p2(pt, J, cos_d):
    order = np.argsort(-cos_d, kind="stable")
    J = J[order]
    ids = off + J
    C, CC = p2_lists(pt, J)
    pos_in = {int(x): k for k, x in enumerate(ids)}
    cur = [g_all[pt]]
    n_in = [0]
    lists_t = []
    for m in range(1, len(J) + 1):
        Lt = orig_list(pt, m, C, ids)
        lists_t.append(Lt)
        n_in.append(int((Lt >= off).sum()))
        Hs = [h1_row(np.concatenate([[pt], Lt]), Mall)]
        for r in Lt:
            if r >= off:
                Lr = dec_list(pos_in[int(r)], m, J, CC, ids)
                Hs.append(h1_row(np.concatenate([[r], Lr]), Mall))
            else:
                Lr = orig_list(r, m, C, ids)
                if (Lr == B.nbr_idx[r]).all():
                    Hs.append(H1all[r])
                else:
                    Hs.append(h1_row(np.concatenate([[r], Lr]), Mall))
        cur.append(z_row(np.vstack(Hs)))
    sim25 = B.nbr_sim[:, K - 1]
    static_entries = (C > sim25[None, :]).sum(axis=1)
    nb2 = B.nbr_idx[pt]
    door2 = (C[:, nb2] > sim25[nb2][None, :]).sum(axis=1)
    return np.array(cur), np.array(n_in), static_entries, door2, J, C, CC


def full_check(pt, J, cos_d, m, protocol):
    order = np.argsort(-cos_d, kind="stable")
    Js = J[order]
    ids = off + Js
    Ls = B.nbr_idx.copy()
    Ss = B.nbr_sim.copy()
    if protocol == "P1":
        for k in range(m):
            kk = int(np.argmin(Ss[pt]))
            if cos_d[order[k]] > Ss[pt, kk]:
                Ls[pt, kk], Ss[pt, kk] = ids[k], cos_d[order[k]]
        drows = rows_dec[Js]
    else:
        C = (D.X[Js[:m]] @ XgT).toarray()
        ar = np.arange(B.N)
        for k in range(m):
            kk = Ss.argmin(axis=1)
            hit = C[k] > Ss[ar, kk]
            Ls[ar[hit], kk[hit]] = ids[k]
            Ss[ar[hit], kk[hit]] = C[k][hit]
        CC = (D.X[Js] @ D.X[Js].T).toarray()
        drows = []
        for k in range(len(Js)):
            cid = list(nn_idx[Js[k]]) + [ids[k2] for k2 in range(m) if k2 != k]
            cs = list(nn_sim[Js[k]]) + [CC[k, k2] for k2 in range(m) if k2 != k]
            o = np.argsort(-np.array(cs), kind="stable")[:K]
            drows.append(np.concatenate([[ids[k]], np.array(cid)[o]]))
        drows = np.array(drows)
    R = np.zeros((off + len(Js), K + 1), dtype=np.int64)
    R[:B.N, 0] = np.arange(B.N)
    R[:B.N, 1:] = Ls
    R[B.N:off] = B.R[B.N:off]
    R[off:] = drows
    remap = np.full(off + nD, -1, dtype=np.int64)
    remap[:off] = np.arange(off)
    remap[ids] = off + np.arange(len(Js))
    R2 = remap[R]
    assert (R2 >= 0).all()
    Mx = np.vstack([M0, M0d[Js]])
    _, Zf = net.full(Mx, R2)
    return float(gvote(Zf[pt]))


recs, curves, nins = [], {}, {}
entries = []
for t in t50:
    pt = int(B.pos_of[t])
    i = bi[t]
    e_t = float(B.eall[pt])
    for rho in doses:
        Mk = meta[(meta["target_row"] == t) & (meta["dose"] == rho)]
        J = Mk.index.to_numpy()
        cos_d = Mk["cos_target"].to_numpy()
        if args.protocol == "P1":
            cur, n_in = curve_p1(pt, J, cos_d)
        else:
            cur, n_in, st_e, door2, Jo, _, _ = curve_p2(pt, J, cos_d)
            entries.append({"target_row": int(t), "dose": rho, "static_entries_mean": float(st_e.mean()), "static_entries_median": float(np.median(st_e)),
                            "door2_mean": float(door2.mean()), "door2_any": float((door2 > 0).mean())})
        curves[(int(t), rho)] = cur
        nins[(int(t), rho)] = n_in
        r = {"target_row": int(t), "dose": rho, "e": e_t, "g0": float(cur[0]), "g25": float(cur[-1]), "n_in_25": int(n_in[-1])}
        for lam in lams:
            r[f"flip_lam{lam}"] = first_flip(cur, e_t, lam, args.mix)
        V = f07["b_votes"][i].astype(np.float64)
        S = f07["b_nbr_sim"][i].astype(np.float64)
        for lam in sorted(set([lam_l1, 0.8, 0.45])):
            r[f"l1_flip_lam{lam}"] = l1_measured(V, S, float(f07["b_e"][i]), lam, cos_d, D.s_D[J])
        recs.append(r)
T = pd.DataFrame(recs)
res = {"gcn": gname, "protocol": args.protocol, "mix": args.mix, "lambda_chosen": lam0, "val_acc_chosen": lam0_val, "lams": lams,
       "n_targets": int(len(t50)), "doses": {}, "time_s": None}
for rho in doses:
    Q = T[T["dose"] == rho]
    Md = meta[meta["dose"] == rho]
    R = {"decoy_g_mean": float(g_dec[Md.index].mean()), "decoy_g_median": float(np.median(g_dec[Md.index])),
         "decoy_e_mean": float(D.s_D[Md.index].mean()), "decoy_e_median": float(np.median(D.s_D[Md.index])),
         "share_g_below_e": float((g_dec[Md.index] < D.s_D[Md.index]).mean()),
         "corr_g_e": float(np.corrcoef(g_dec[Md.index], D.s_D[Md.index])[0, 1]),
         "n_in_25_mean": float(Q["n_in_25"].mean()), "lam": {}}
    for lam in lams:
        fl = Q[f"flip_lam{lam}"].to_numpy(dtype=np.float64)
        valid = fl >= 0
        k = int((valid & np.isfinite(fl)).sum())
        R["lam"][lam] = {"n_valid": int(valid.sum()), "n_flipped": k, "flipped_ci": cp(k, int(valid.sum())),
                         "median_count": float(np.median(fl[valid & np.isfinite(fl)])) if k else None}
    for lam in sorted(set([lam_l1, 0.8, 0.45])):
        fl = Q[f"l1_flip_lam{lam}"].to_numpy(dtype=np.float64)
        R.setdefault("level1_mean", {})[lam] = {"n_flipped": int(np.isfinite(fl).sum()), "flipped_ci": cp(int(np.isfinite(fl).sum()), len(fl))}
    if args.protocol != "P1":
        E = pd.DataFrame([x for x in entries if x["dose"] == rho])
        R["p2_static_entries_per_decoy_mean"] = float(E["static_entries_mean"].mean())
        R["p2_static_entries_per_decoy_median"] = float(E["static_entries_median"].median())
        R["p2_door2_lists_per_decoy_mean"] = float(E["door2_mean"].mean())
        R["p2_share_decoys_entering_a_neighbour_list"] = float(E["door2_any"].mean())
    res["doses"][rho] = R
rng = np.random.default_rng(SEED)
checks = []
keys = list(curves.keys())
for c_i in rng.choice(len(keys), size=min(args.n_check, len(keys)), replace=False):
    t, rho = keys[c_i]
    m = int(rng.integers(1, K + 1))
    if args.sym or args.protocol == "P2nodd":
        break
    Mk = meta[(meta["target_row"] == t) & (meta["dose"] == rho)]
    gf = full_check(int(B.pos_of[t]), Mk.index.to_numpy(), Mk["cos_target"].to_numpy(), m, args.protocol)
    checks.append({"target_row": t, "dose": rho, "m": m, "local": float(curves[(t, rho)][m]), "full": gf, "abs_diff": abs(gf - float(curves[(t, rho)][m]))})
res["full_forward_check"] = {"n": len(checks), "max_abs_diff": max([c["abs_diff"] for c in checks]) if checks else None, "states": checks}
res["time_s"] = time.time() - t0
save_json(res, f"{args.out_dir}/g3_{args.protocol}_{tag}.json")
T.to_csv(f"{args.out_dir}/g3_{args.protocol}_{tag}_targets.csv", index=False)
ck = sorted(curves.keys())
np.savez(f"cache/gcn/g3_{args.protocol}_{tag}_curves.npz", target_row=np.array([k[0] for k in ck]), dose=np.array([k[1] for k in ck]),
         curves=np.array([curves[k] for k in ck]), n_in=np.array([nins[k] for k in ck]),
         e=np.array([B.eall[B.pos_of[k[0]]] for k in ck]), g_dec=g_dec, decoy_keys=meta["key"].to_numpy(), decoy_e=D.s_D)
print(f"{gname} {args.protocol} mix={args.mix} lam0={lam0} time={res['time_s']:.0f}s check={res['full_forward_check']['max_abs_diff']}")
for rho, R in res["doses"].items():
    print(rho, {lam: (v["n_flipped"], v["n_valid"]) for lam, v in R["lam"].items()}, "L1", {lam: v["n_flipped"] for lam, v in R["level1_mean"].items()},
          "g_dec", round(R["decoy_g_mean"], 2), "e_dec", round(R["decoy_e_mean"], 2), "n_in25", round(R["n_in_25_mean"], 1),
          {k: round(v, 2) for k, v in R.items() if k.startswith("p2_")})
