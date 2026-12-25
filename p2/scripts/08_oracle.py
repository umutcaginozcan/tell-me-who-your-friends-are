import os
import json
import argparse
import numpy as np
from scipy.stats import beta, norm

SEED = 0
TAG = f"seed{SEED}"
D = 25
QS = [0, 6, 12]
N_SAMPLE = 50
NEG_INF = -1e9

p = argparse.ArgumentParser()
p.add_argument("--mask", default="labeled_05")
p.add_argument("--arm", default="enc")
p.add_argument("--gtag", default="")
p.add_argument("--full", action="store_true")
args = p.parse_args()

name = f"{args.arm}_{args.mask}_{TAG}{args.gtag}"
out_json = f"results/oracle/{name}.json"
out_npz = f"cache/oracle/{name}.npz"
os.makedirs("results/oracle", exist_ok=True)
os.makedirs("cache/oracle", exist_ok=True)
if os.path.exists(out_json) and os.path.exists(out_npz):
    print(f"exists: {out_json}")
    raise SystemExit(0)

f = np.load(f"cache/filter/{name}.npz")
lam = {q: float(f[f"lambda_q{q}"]) for q in QS}
nondeg = f["b_nbr_sim"][:, 0] > 0
tmask = {q: f[f"b_target_q{q}"].astype(bool) & nondeg for q in QS}
inter = tmask[0] & tmask[6] & tmask[12]
rows_all = f["b_rows"]
t50_path = f"cache/oracle/targets50_{args.arm}_{args.mask}_{TAG}{args.gtag}.npy"
if os.path.exists(t50_path):
    t50 = np.load(t50_path)
else:
    pool = np.sort(rows_all[inter])
    t50 = np.sort(np.random.default_rng(SEED).choice(pool, size=min(N_SAMPLE, len(pool)), replace=False))
    np.save(t50_path, t50)
in50 = np.isin(rows_all, t50)
s_bounded = float(f["val_ham_p05"])


def rule(V, q):
    Vs = np.sort(V, axis=-1)
    return Vs[..., q:V.shape[-1] - q].mean(axis=-1)


def first_flip(score_by_m):
    ok = score_by_m <= 0
    idx = np.argmax(ok, axis=1) + 1
    return np.where(ok.any(axis=1), idx, np.inf)


def exact_count(V, e, lm, q, sD):
    n = len(e)
    S = np.zeros((n, D))
    for m in range(1, D + 1):
        W = np.concatenate([V[:, :D - m], np.full((n, m), sD)], axis=1)
        S[:, m - 1] = (1 - lm) * e + lm * rule(W, q)
    return first_flip(S)


def dist_count(V, e, lm, q, sD, kind):
    n = len(e)
    S = np.zeros((n, D))
    g = V.mean(axis=1)
    sd = V.std(axis=1, ddof=1)
    Vs = np.sort(V, axis=1)
    for m in range(1, D + 1):
        k = D - m
        if k > 0:
            u = (np.arange(1, k + 1) - 0.5) / k
            if kind == "normal":
                C = g[:, None] + sd[:, None] * norm.ppf(u)[None, :]
            else:
                j = np.clip(np.ceil(u * D).astype(int) - 1, 0, D - 1)
                C = Vs[:, j]
        else:
            C = np.zeros((n, 0))
        W = np.concatenate([C, np.full((n, m), sD)], axis=1)
        S[:, m - 1] = (1 - lm) * e + lm * rule(W, q)
    return first_flip(S)


def closed_form(g, c, q, sD):
    den = g - sD
    phi = np.where(den > 0, (g + c) / np.where(den > 0, den, 1.0), np.inf)
    m = np.ceil(q + (D - 2 * q) * phi - 1e-12)
    m = np.where(phi > 1, np.inf, np.maximum(m, 1))
    return m, phi


def cp(k, n):
    if n == 0:
        return [None, None]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def agree(pred, ex):
    both_inf = np.isinf(pred) & np.isinf(ex)
    eq = both_inf | (pred == ex)
    d1 = both_inf | (np.isfinite(pred) & np.isfinite(ex) & (np.abs(pred - ex) <= 1))
    n = len(ex)
    fin = np.isfinite(pred) & np.isfinite(ex)
    return {"n": int(n), "exact_eq": float(eq.mean()) if n else None, "exact_eq_ci": cp(int(eq.sum()), n),
            "within1": float(d1.mean()) if n else None, "within1_ci": cp(int(d1.sum()), n),
            "mae_finite": float(np.abs(pred[fin] - ex[fin]).mean()) if fin.any() else None,
            "mean_signed_finite": float((pred[fin] - ex[fin]).mean()) if fin.any() else None,
            "n_pred_inf_ex_fin": int((np.isinf(pred) & np.isfinite(ex)).sum()), "n_pred_fin_ex_inf": int((np.isfinite(pred) & np.isinf(ex)).sum())}


def summ(x):
    fx = x[np.isfinite(x)]
    return {"n_finite": int(len(fx)), "share_inf": float(np.isinf(x).mean()) if len(x) else None,
            "median": float(np.median(fx)) if len(fx) else None, "q25": float(np.quantile(fx, .25)) if len(fx) else None,
            "q75": float(np.quantile(fx, .75)) if len(fx) else None, "mean": float(fx.mean()) if len(fx) else None}


sets = {"sample50": in50}
if args.full:
    sets["full_q"] = None
    sets["full_inter"] = inter
V_all, e_all, g_all = f["b_votes"].astype(np.float64), f["b_e"].astype(np.float64), f["b_g"].astype(np.float64)
res = {"arm": args.arm, "mask": args.mask, "gtag": args.gtag, "lambda": lam, "s_D_bounded": s_bounded, "s_D_unbounded": NEG_INF,
       "n_targets_q": {q: int(tmask[q].sum()) for q in QS}, "n_targets_inter": int(inter.sum()), "n_degenerate_excluded": int((~nondeg).sum()), "sets": {}}
store = {"rows": rows_all, "in50": in50, "inter": inter, "t50": t50}
for sname, smask in sets.items():
    res["sets"][sname] = {}
    for oname, sD in [("bounded", s_bounded), ("unbounded", NEG_INF)]:
        R = {}
        per = {}
        for q in QS:
            mk = tmask[q] if smask is None else smask
            V, e, g = V_all[mk], e_all[mk], g_all[mk]
            c = ((1 - lam[q]) / lam[q]) * e
            ex = exact_count(V, e, lam[q], q, sD)
            cf, phi = closed_form(g, c, q, sD)
            nf = dist_count(V, e, lam[q], q, sD, "normal")
            ef = dist_count(V, e, lam[q], q, sD, "empirical")
            per[q] = {"mask": mk, "ex": ex, "cf": cf, "phi": phi, "nf": nf, "ef": ef}
            R[q] = {"n": int(mk.sum()), "exact": summ(ex), "closed_form_vs_exact": agree(cf, ex), "normal_vs_exact": agree(nf, ex),
                    "empirical_vs_exact": agree(ef, ex), "share_not_flippable": float(np.isinf(ex).mean()),
                    "phi": {"median": float(np.median(phi[np.isfinite(phi)])) if np.isfinite(phi).any() else None,
                            "share_le0": float((phi <= 0).mean()), "share_gt1": float((phi > 1).mean())}}
            for k in ["ex", "cf", "phi", "nf", "ef"]:
                store[f"{sname}_{oname}_q{q}_{k}"] = per[q][k]
            store[f"{sname}_{oname}_q{q}_mask"] = mk
        if smask is not None:
            V, e, g = V_all[smask], e_all[smask], g_all[smask]
            c0 = ((1 - lam[0]) / lam[0]) * e
            _, phi0 = closed_form(g, c0, 0, sD)
            ex0 = per[0]["ex"]
            ex12_same = exact_count(V, e, lam[0], 12, sD)
            ex6_same = exact_count(V, e, lam[0], 6, sD)
            ex12_own = per[12]["ex"]
            flip = np.isfinite(ex0)
            hi = flip & (phi0 > 0.5)
            lo_ = flip & (phi0 <= 0.5)

            def cmp(a, b, m):
                return {"n": int(m.sum()), "median_fewer": int((a[m] < b[m]).sum()), "equal": int((a[m] == b[m]).sum()),
                        "median_more": int((a[m] > b[m]).sum()), "share_median_no_more": float((a[m] <= b[m]).mean()) if m.any() else None,
                        "share_median_no_more_ci": cp(int((a[m] <= b[m]).sum()), int(m.sum()))}
            R["paired"] = {"n_flippable_mean": int(flip.sum()), "share_phi_gt_half_of_flippable": float(hi.sum() / max(1, flip.sum())),
                           "share_phi_gt_half_ci": cp(int(hi.sum()), int(flip.sum())), "share_phi_gt_half_all": float((phi0 > 0.5).mean()),
                           "same_lambda_phi_gt_half": cmp(ex12_same, ex0, hi), "same_lambda_phi_le_half": cmp(ex12_same, ex0, lo_),
                           "own_lambda_phi_gt_half": cmp(ex12_own, ex0, hi), "own_lambda_phi_le_half": cmp(ex12_own, ex0, lo_),
                           "same_lambda_trim6_vs_mean_phi_gt_half": cmp(ex6_same, ex0, hi)}
            store[f"{sname}_{oname}_phi0"] = phi0
            store[f"{sname}_{oname}_ex12_same"] = ex12_same
            store[f"{sname}_{oname}_ex6_same"] = ex6_same
        res["sets"][sname][oname] = R
np.savez(out_npz, **store)
json.dump(res, open(out_json, "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
for sname in res["sets"]:
    for oname in ["bounded", "unbounded"]:
        for q in QS:
            r = res["sets"][sname][oname][q]
            print(sname, oname, f"q={q}", "n", r["n"], "exact_med", r["exact"]["median"], "inf", round(r["share_not_flippable"], 3),
                  "cf_eq", round(r["closed_form_vs_exact"]["exact_eq"], 3), "cf_w1", round(r["closed_form_vs_exact"]["within1"], 3),
                  "nf_w1", round(r["normal_vs_exact"]["within1"], 3), "ef_w1", round(r["empirical_vs_exact"]["within1"], 3))
        if "paired" in res["sets"][sname][oname]:
            pr = res["sets"][sname][oname]["paired"]
            print(sname, oname, "phi>1/2 of flippable", round(pr["share_phi_gt_half_of_flippable"], 3), "same-lambda", pr["same_lambda_phi_gt_half"], "own-lambda", pr["own_lambda_phi_gt_half"])
