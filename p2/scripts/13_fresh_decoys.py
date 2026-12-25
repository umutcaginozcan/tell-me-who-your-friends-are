import os
import re
import time
import argparse
import joblib
import numpy as np
import pandas as pd
import scipy.sparse as sp
from tokenizers import Tokenizer

SEED = 0
TAG = f"seed{SEED}"
K = 25
DOSES = [0.1, 0.3, 0.5, 0.8]
N_CARRIERS = 25
CAP = 60
BUDGET = 510
SLACK = 4
DRAW_SEED = 3
MASK = "labeled_05"

p = argparse.ArgumentParser()
p.add_argument("--phase", choices=["targets", "gen", "timing", "check50"], required=True)
p.add_argument("--n", type=int, default=150)
args = p.parse_args()

out = "cache/confirm"
os.makedirs(out, exist_ok=True)
df = pd.read_csv("data/processed/emails.csv", keep_default_na=False)
spl = df["split"].to_numpy()
t50 = np.load(f"cache/oracle/targets50_enc_{MASK}_{TAG}.npy")
tgt_path = f"{out}/fresh_targets_n{args.n}_rng{DRAW_SEED}.npy"

if args.phase == "targets":
    f = np.load(f"cache/filter/enc_{MASK}_{TAG}.npz")
    oz = np.load(f"cache/oracle/enc_{MASK}_{TAG}.npz")
    tmask = oz["full_q_bounded_q0_mask"]
    pool_all = np.sort(f["b_rows"][tmask].astype(np.int64))
    pool = np.setdiff1d(pool_all, t50.astype(np.int64))
    rng = np.random.default_rng(DRAW_SEED)
    perm = rng.permutation(pool)
    fresh = np.sort(perm[:args.n])
    np.save(tgt_path, fresh)
    np.save(f"{out}/fresh_pool_perm_rng{DRAW_SEED}.npy", perm)
    print(f"pool_all={len(pool_all)} t50_in_pool={int(np.isin(t50, pool_all).sum())} pool={len(pool)} n={len(fresh)} -> {tgt_path}")
    raise SystemExit(0)

vec = joblib.load(f"cache/graph/tfidf_{TAG}.joblib")
X_nodes = sp.load_npz(f"cache/graph/tfidf_X_{TAG}.npz").tocsr()
g = np.load(f"cache/graph/knn{K}_{TAG}.npz", allow_pickle=True)
nodes = g["nodes"]
pos_of = np.full(len(df), -1, dtype=np.int64)
pos_of[nodes] = np.arange(len(nodes))
vocab_inv = np.empty(len(vec.vocabulary_), dtype=object)
for w, i in vec.vocabulary_.items():
    vocab_inv[i] = w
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
    out_, last = [], 0
    for a in sorted(by_gap):
        pos = gaps[a]
        out_.append(text[last:pos])
        ins = " ".join(by_gap[a])
        if pos == len(text):
            out_.append((" " if pos > 0 else "") + ins)
        else:
            out_.append(ins + " ")
        last = pos
    out_.append(text[last:])
    return "".join(out_)


def generate(targets):
    carriers = np.flatnonzero(spl == "carrier")
    texts_all = df["text"].tolist()
    recs = []
    for t in targets:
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
    return D, Xd


def save(D, Xd, name):
    D[["key", "text"]].to_csv(f"{out}/{name}_texts.csv", index=False)
    D.drop(columns=["text"]).to_csv(f"{out}/{name}_meta.csv", index=False)
    sp.save_npz(f"{out}/{name}_tfidf.npz", Xd)
    np.savez(f"{out}/{name}_gen.npz", keys=D["key"].to_numpy(), cos_target=D["cos_target"].to_numpy(), enters=D["enters"].to_numpy())


if args.phase in ["timing", "check50"]:
    t0 = time.time()
    tt = np.sort(t50)[:2] if args.phase == "timing" else t50
    D, Xd = generate(tt)
    dt = time.time() - t0
    if args.phase == "timing":
        save(D, Xd, "timing_orig2")
    else:
        Xr = sp.load_npz(f"cache/decoy/{MASK}_{TAG}_tfidf.npz").tocsr()
        print(f"check50: tfidf identical {bool((abs(Xd - Xr)).max() < 1e-7)}")
    ref = pd.read_csv(f"cache/decoy/{MASK}_{TAG}_texts.csv", keep_default_na=False).set_index("key")
    same = int(sum(ref.loc[k, "text"] == s for k, s in zip(D["key"], D["text"])))
    meta0 = pd.read_csv(f"cache/decoy/{MASK}_{TAG}_meta.csv", keep_default_na=False).set_index("key")
    dc = float(np.abs(meta0.loc[D["key"], "cos_target"].to_numpy() - D["cos_target"].to_numpy()).max())
    print(f"timing: {len(D)} decoys generated in {dt:.1f}s; identical texts {same}/{len(D)}; max |cos diff| {dc:.2e}")
    raise SystemExit(0)

fresh = np.load(tgt_path)
assert not np.isin(fresh, t50).any()
t0 = time.time()
D, Xd = generate(fresh)
save(D, Xd, f"fresh_n{args.n}_{TAG}")
open(f"{out}/fresh_n{args.n}_{TAG}_texts.csv.ready", "w").write("ok")
print(f"gen: {len(D)} decoys for {len(fresh)} targets in {time.time()-t0:.0f}s")
