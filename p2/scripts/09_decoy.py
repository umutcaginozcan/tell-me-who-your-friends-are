import os
import re
import json
import argparse
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import beta
from tokenizers import Tokenizer

SEED = 0
TAG = f"seed{SEED}"
K = 25
QS = [0, 6, 12]
DOSES = [0.1, 0.3, 0.5, 0.8]
N_CARRIERS = 25
CAP = 60
BUDGET = 510
SLACK = 4

p = argparse.ArgumentParser()
p.add_argument("--mask", default="labeled_05")
p.add_argument("--phase", choices=["gen", "analyze"], required=True)
p.add_argument("--arm", default="enc")
p.add_argument("--examples", action="store_true")
args = p.parse_args()

name = f"{args.mask}_{TAG}" if args.arm == "enc" else f"{args.arm}_{args.mask}_{TAG}"
fname = f"{args.arm}_{args.mask}_{TAG}"
texts_path = f"cache/decoy/{name}_texts.csv"
gen_path = f"cache/decoy/{name}_gen.npz"
enc_path = f"cache/decoy/{name}_enc.npz"
os.makedirs("cache/decoy", exist_ok=True)
os.makedirs("results/decoy", exist_ok=True)

df = pd.read_csv("data/processed/emails.csv", keep_default_na=False)
spl = df["split"].to_numpy()
vec = joblib.load(f"cache/graph/tfidf_{TAG}.joblib")
X_nodes = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
g = np.load(f"cache/graph/knn{K}_{TAG}.npz", allow_pickle=True)
nodes = g["nodes"]
pos_of = np.full(len(df), -1, dtype=np.int64)
pos_of[nodes] = np.arange(len(nodes))
vocab_inv = np.empty(len(vec.vocabulary_), dtype=object)
for w, i in vec.vocabulary_.items():
    vocab_inv[i] = w
t50 = np.load(f"cache/oracle/targets50_{args.arm}_{args.mask}_{TAG}.npy")
tok = Tokenizer.from_file("models/roberta-base/tokenizer.json")


def ntok(s):
    return len(tok.encode(s, add_special_tokens=False).ids)


def truncate(s):
    e = tok.encode(s, add_special_tokens=False)
    if len(e.ids) <= BUDGET:
        return s
    return s[:e.offsets[BUDGET - 1][1]].rstrip()


def pick_terms(row, rho):
    x = X_nodes[pos_of[row]]
    order = np.argsort(-x.data, kind="stable")
    w = x.data[order]
    cs = np.cumsum(w) / w.sum()
    k = int(min(CAP, np.searchsorted(cs, rho - 1e-12) + 1, len(w)))
    return [vocab_inv[x.indices[j]] for j in order[:k]], float(cs[k - 1])


def insert(text, terms, rng):
    e = tok.encode(text, add_special_tokens=False)
    starts = [m.start() for m in re.finditer(r"\S+", text)]
    tok_starts = np.array([o[0] for o in e.offsets]) if len(e.offsets) else np.zeros(0)
    gaps = starts + [len(text)]
    prefix = np.searchsorted(tok_starts, np.array(gaps), side="left")
    S = sum(ntok(" " + t) for t in terms)
    allowed = np.flatnonzero(prefix <= BUDGET - S - SLACK)
    if len(allowed) == 0:
        allowed = np.array([0])
    at = rng.choice(allowed, size=len(terms), replace=True)
    by_gap = {}
    for t, a in zip(terms, at):
        by_gap.setdefault(int(a), []).append(t)
    out, last = [], 0
    for a in sorted(by_gap):
        pos = gaps[a]
        out.append(text[last:pos])
        ins = " ".join(by_gap[a])
        if pos == len(text):
            out.append((" " if pos > 0 else "") + ins)
        else:
            out.append(ins + " ")
        last = pos
    out.append(text[last:])
    return "".join(out)


if args.phase == "gen":
    if os.path.exists(texts_path + ".ready") and os.path.exists(gen_path):
        print(f"exists: {texts_path}")
        raise SystemExit(0)
    carriers = np.flatnonzero(spl == "carrier")
    texts_all = df["text"].tolist()
    recs = []
    for t in t50:
        crng = np.random.default_rng([SEED, int(t)])
        cs_ = np.sort(crng.choice(carriers, size=N_CARRIERS, replace=False))
        for di, rho in enumerate(DOSES):
            terms, share = pick_terms(t, rho)
            for ci, c in enumerate(cs_):
                rng = np.random.default_rng([SEED, int(t), di, ci])
                d = truncate(insert(texts_all[c], terms, rng))
                recs.append({"key": f"{t}_{di}_{ci}", "target_row": int(t), "dose": rho, "dose_idx": di, "carrier_row": int(c),
                             "carrier_idx": ci, "n_terms": len(terms), "mass_share": share, "terms": " ".join(terms), "text": d})
    D = pd.DataFrame(recs)
    Xd = vec.transform(D["text"].tolist()).tocsr()
    Xt = X_nodes[pos_of[D["target_row"].to_numpy()]]
    cos_t = np.asarray(Xd.multiply(Xt).sum(axis=1)).ravel()
    sim25 = g["nbr_sim"][pos_of[D["target_row"].to_numpy()], K - 1]
    an = vec.build_analyzer()
    present = []
    for txt, terms in zip(D["text"], D["terms"]):
        toks = set(an(txt))
        tl = terms.split()
        present.append(sum(1 for w in tl if w in toks) / len(tl))
    D["cos_target"] = cos_t
    D["sim25"] = sim25
    D["enters"] = cos_t > sim25
    D["terms_present"] = present
    D["n_tok_decoy"] = [ntok(s) for s in D["text"]]
    D["carrier_cos"] = np.asarray(vec.transform([texts_all[c] for c in D["carrier_row"]]).multiply(Xt).sum(axis=1)).ravel()
    D[["key", "text"]].to_csv(texts_path, index=False)
    D.drop(columns=["text"]).to_csv(f"cache/decoy/{name}_meta.csv", index=False)
    sp.save_npz(f"cache/decoy/{name}_tfidf.npz", Xd)
    np.savez(gen_path, keys=D["key"].to_numpy(), cos_target=cos_t, enters=D["enters"].to_numpy())
    open(texts_path + ".ready", "w").write("ok")
    print(D.groupby("dose").agg(n_terms=("n_terms", "mean"), share=("mass_share", "mean"), cos=("cos_target", "mean"), carrier_cos=("carrier_cos", "mean"),
                                enters=("enters", "mean"), present=("terms_present", "mean"), ntok=("n_tok_decoy", "mean")).to_string())
    raise SystemExit(0)

meta = pd.read_csv(f"cache/decoy/{name}_meta.csv", keep_default_na=False)
if args.arm == "enc":
    z = np.load(enc_path, allow_pickle=True)
    vote = dict(zip(z["key"], z["logodds"].astype(np.float64)))
    meta["s_D"] = meta["key"].map(vote)
else:
    from sklearn.linear_model import LogisticRegression
    tr = np.flatnonzero((spl == "archive") & df[args.mask].to_numpy().astype(bool))
    clf = LogisticRegression(C=1.0, max_iter=5000, solver="liblinear", random_state=SEED)
    clf.fit(X_nodes[pos_of[tr]], (df["label"].to_numpy()[tr] == "spam").astype(int))
    T_lr = float(np.load(f"cache/enc/lr_{args.mask}_{TAG}.npz")["T"])
    Xd = sp.load_npz(f"cache/decoy/{name}_tfidf.npz")
    meta["s_D"] = clf.decision_function(Xd) / T_lr
    chk = clf.decision_function(X_nodes[pos_of[tr[:50]]]) / T_lr
    ref = np.load(f"cache/enc/lr_{args.mask}_{TAG}.npz")["logodds"][tr[:50]]
    print("lr refit check max diff", float(np.abs(chk - ref).max()))
f = np.load(f"cache/filter/{fname}.npz")
b_rows = f["b_rows"]
bi = {r: i for i, r in enumerate(b_rows)}
lam = {q: float(f[f"lambda_q{q}"]) for q in QS}


def rule(V, q):
    Vs = np.sort(V, axis=-1)
    return Vs[..., q:V.shape[-1] - q].mean(axis=-1)


def exact_count(V, e, lm, q, sD):
    for m in range(1, K + 1):
        W = np.concatenate([V[:K - m], np.full(m, sD)])
        if (1 - lm) * e + lm * rule(W, q) <= 0:
            return m
    return np.inf


def closed_form(gm, c, q, sD):
    den = gm - sD
    if den <= 0:
        return np.inf
    phi = (gm + c) / den
    if phi > 1:
        return np.inf
    return max(1.0, float(np.ceil(q + (K - 2 * q) * phi - 1e-12)))


def measured_count(V, S, e, lm, q, cos_d, s_d):
    V, S = V.copy(), S.copy()
    n_in = 0
    for j in np.argsort(-cos_d, kind="stable"):
        k = int(np.argmin(S))
        if not cos_d[j] > S[k]:
            break
        V[k], S[k] = s_d[j], cos_d[j]
        n_in += 1
        if (1 - lm) * e + lm * rule(V, q) <= 0:
            return n_in, n_in
    return np.inf, n_in


def cp(k, n):
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


rng = np.random.default_rng(SEED)
rows_out = []
res = {"mask": args.mask, "arm": args.arm, "lambda": lam, "n_targets": int(len(t50)), "doses": {}}
for rho in DOSES:
    M = meta[meta["dose"] == rho]
    R = {"n_decoys": int(len(M)), "mean_n_terms": float(M.groupby("target_row")["n_terms"].first().mean()),
         "entry_rate": float(M["enters"].mean()), "terms_present": float(M["terms_present"].mean()),
         "mean_cos_target": float(M["cos_target"].mean()), "mean_carrier_cos": float(M["carrier_cos"].mean()),
         "s_D_mean": float(M["s_D"].mean()), "s_D_median": float(M["s_D"].median()),
         "s_D_mean_entering": float(M.loc[M["enters"], "s_D"].mean()) if M["enters"].any() else None,
         "share_s_D_negative": float((M["s_D"] < 0).mean()), "q": {}}
    per_t = M.groupby("target_row")["enters"].mean().to_numpy()
    bs = rng.integers(0, len(per_t), size=(2000, len(per_t)))
    R["entry_rate_ci"] = [float(np.quantile(per_t[bs].mean(1), 0.025)), float(np.quantile(per_t[bs].mean(1), 0.975))]
    for q in QS:
        lm = lam[q]
        att, flips, meas, exm, cfm, recs = 0, 0, [], [], [], []
        below = 0
        for t, G in M.groupby("target_row"):
            i = bi[t]
            e = float(f["b_e"][i])
            c = ((1 - lm) / lm) * e
            V = f["b_votes"][i].astype(np.float64)
            S = f["b_nbr_sim"][i].astype(np.float64)
            cos_d = G["cos_target"].to_numpy()
            s_d = G["s_D"].to_numpy()
            ent = G["enters"].to_numpy()
            below += int((s_d < -c).sum())
            is_att = bool((ent & (s_d < -c)).any())
            mc, n_in = measured_count(V, S, e, lm, q, cos_d, s_d)
            sDm = float(s_d[ent].mean()) if ent.any() else np.nan
            ex = exact_count(V, e, lm, q, sDm) if ent.any() else np.inf
            cf = closed_form(float(V.mean()), c, q, sDm) if ent.any() else np.inf
            recs.append({"target_row": int(t), "q": q, "dose": rho, "c": c, "e": e, "attackable": is_att, "n_enter": int(ent.sum()),
                         "measured": mc, "exact_meas_sD": ex, "closed_meas_sD": cf, "s_D_entering_mean": sDm})
            if is_att:
                att += 1
                meas.append(mc)
                exm.append(ex)
                cfm.append(cf)
                if np.isfinite(mc):
                    flips += 1
        meas, exm, cfm = np.array(meas), np.array(exm), np.array(cfm)

        def agree(a, b):
            if len(a) == 0:
                return {"n": 0}
            bi_ = np.isinf(a) & np.isinf(b)
            eq = bi_ | (a == b)
            w1 = bi_ | (np.isfinite(a) & np.isfinite(b) & (np.abs(a - b) <= 1))
            return {"n": int(len(a)), "eq": float(eq.mean()), "within1": float(w1.mean()), "within1_ci": cp(int(w1.sum()), len(a)),
                    "n_a_inf_b_fin": int((np.isinf(a) & np.isfinite(b)).sum()), "n_a_fin_b_inf": int((np.isfinite(a) & np.isinf(b)).sum())}
        fm = meas[np.isfinite(meas)]
        R["q"][q] = {"lambda": lm, "share_decoys_below_minus_c": below / len(M), "n_attackable": att, "attackable_ci": cp(att, len(t50)),
                     "n_flipped": flips, "flipped_ci": cp(flips, len(t50)),
                     "measured_median": float(np.median(fm)) if len(fm) else None, "measured_mean": float(fm.mean()) if len(fm) else None,
                     "measured_vs_exact": agree(meas, exm), "measured_vs_closed": agree(meas, cfm), "exact_vs_closed": agree(exm, cfm)}
        rows_out += recs
    res["doses"][rho] = R
pd.DataFrame(rows_out).to_csv(f"results/decoy/{fname}_targets.csv", index=False)
meta.to_csv(f"cache/decoy/{name}_meta_votes.csv", index=False)
json.dump(res, open(f"results/decoy/{fname}.json", "w"), indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
for rho, R in res["doses"].items():
    print(f"rho={rho} terms={R['mean_n_terms']:.1f} entry={R['entry_rate']:.3f} cos={R['mean_cos_target']:.3f} s_D mean={R['s_D_mean']:.2f} med={R['s_D_median']:.2f} neg={R['share_s_D_negative']:.2f}")
    for q, Q in R["q"].items():
        print(f"   q={q} below-c={Q['share_decoys_below_minus_c']:.3f} attackable={Q['n_attackable']}/50 flipped={Q['n_flipped']} med_meas={Q['measured_median']} m_vs_ex={Q['measured_vs_exact'].get('within1')} m_vs_cf={Q['measured_vs_closed'].get('within1')}")
if args.examples:
    T = pd.read_csv(texts_path, keep_default_na=False).set_index("key")
    lines = [f"# Decoy examples — `{args.mask}`, seed 0", "", "Ten decoys per dose ρ: the first carrier of the first ten targets (sorted by row). The decoy is a ham carrier email with the target's top TF-IDF terms inserted once each at random word gaps, cut to 510 RoBERTa tokens. Texts longer than 1,500 characters are cut for display; the full texts are in `cache/decoy/" + name + "_texts.csv` (column `key` = target_dose-index_carrier-index).", ""]
    for rho in DOSES:
        lines += [f"## ρ = {rho}", ""]
        M = meta[(meta["dose"] == rho) & (meta["carrier_idx"] == 0)].sort_values("target_row").head(10)
        for _, r in M.iterrows():
            txt = T.loc[r["key"], "text"]
            lines += [f"### target row {r['target_row']} · carrier row {r['carrier_row']} · key `{r['key']}`",
                      f"- terms inserted ({r['n_terms']}, {100*r['mass_share']:.0f}% of the target's TF-IDF mass): {r['terms']}",
                      f"- cos(decoy, target) = {r['cos_target']:.3f}; 25th-neighbour cos = {r['sim25']:.3f}; enters = {bool(r['enters'])}; decoy vote s_D = {r['s_D']:.2f}", "",
                      "```", txt[:1500] + (" […]" if len(txt) > 1500 else ""), "```", ""]
    open("results/decoy_examples.md", "w").write("\n".join(lines))
