"""E0-E7 on cached artifacts: clean accuracy, attack, countermeasures, law, our rule, architectures, ablations.
Writes long-format CSVs to results/. Light on the GPU (seconds to a few minutes per dataset)."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnspam import ROOT, certify, data, graph, law, models
from gnnspam import aggregators as ag
from gnnspam.evalstats import clf_metrics
from gnnspam.utils import DEVICE, art_dir, load_cfg, timed

RES = ROOT / "results"
N_GRID = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48]
LAMS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def tt(a, dt=torch.float32):
    return torch.as_tensor(np.asarray(a), dtype=dt, device=DEVICE)


class Seed:
    """All cached arrays of one (dataset, seed, rate) plus the vote graph."""

    def __init__(self, name, seed, rate, cfg, source="tfidf", enc_tag=""):
        d, g = art_dir(name, seed, rate, enc_tag), art_dir(name, seed)
        e = np.load(d / "enc.npz")
        self.p, self.emb, self.y, self.split = e["p"], e["emb"], e["y"], e["split"]
        self.train = np.where(self.split == data.TRAIN)[0]
        self.val = np.where(self.split == data.VAL)[0]
        self.test = np.where(self.split == data.TEST)[0]
        self.cfg, self.seed, self.rate, self.source = cfg, seed, rate, source
        Ka = min(40, len(self.train))
        if source == "tfidf":
            z = np.load(g / "graph.npz")
            self.nbr_idx, self.nbr_sim = z["nbr_idx"], z["nbr_sim"]
            X = sp.load_npz(g / "tfidf.npz")
            li, _ = graph.knn_sparse(X, X[self.train], Ka)
        else:
            self.nbr_idx, self.nbr_sim = graph.knn_dense(self.emb, self.emb, cfg["knn_K"], exclude_self=True)
            li, _ = graph.knn_dense(self.emb, self.emb[self.train], Ka)
        self.lab_idx = self.train[li]
        self.vg = ag.VoteGraph(self.p, self.y, self.split == data.TRAIN, self.nbr_idx, self.nbr_sim,
                               self.lab_idx, cfg["tau"])
        self.gt = np.load(d / "gt.npz")["p"] if (d / "gt.npz").exists() else None
        self.atk = None
        if (d / "attack.npz").exists():
            a = dict(np.load(d / "attack.npz"))
            if source != "tfidf":      # same mails, similarity measured in embedding space
                t = models.feats(self.emb[a["targets"]])
                sim = (models.feats(a["inj_emb"]) * t[:, None]).sum(-1).cpu().numpy()
                sim = np.where(a["inj_valid"], sim, -9.0).astype(np.float32)
                order = np.argsort(-sim, 1)
                for key in ("inj_p", "inj_valid", "inj_emb"):
                    a[key] = np.take_along_axis(a[key], order.reshape(order.shape + (1,) * (a[key].ndim - 2)), 1)
                a["inj_sim"] = np.take_along_axis(sim, order, 1)
            self.atk = a
            self.targets = a["targets"]
            self.inj_sim, self.inj_vote = tt(a["inj_sim"]), tt(a["inj_p"])


def clean_row(S, rule, lam, k, **kw):
    return clf_metrics(S.vg.predict(S.test, rule, lam, k, **kw), S.y[S.test])


def trivial_cert(S, s0, nodes, lam):
    """Certificate any vote rule has for free: g stays in [0,1]."""
    p = S.vg.p[tt(nodes, torch.long)]
    return torch.where(s0 >= S.cfg["tau"], (1 - lam) * p >= S.cfg["tau"], (1 - lam) * p + lam < S.cfg["tau"])


def cert_mask(S, nodes, rule, lam, k, **kw):
    P = {**ag.DEFAULTS, **kw}
    s0 = S.vg.score(nodes, rule, lam, k, **kw)[:, 0]
    if rule == "labeled":
        return torch.ones_like(s0, dtype=torch.bool), s0
    if rule != "ours":
        return trivial_cert(S, s0, nodes, lam), s0
    ref = certify.ours_ref(S.vg, nodes, k, **P)
    c = 0.0 if P["variant"] == "anchors_only" or (P["variant"] != "cap_only" and k - min(P["a"], k) == 0) else P["c"]
    return certify.certified(s0, S.vg.p[tt(nodes, torch.long)], ref, lam, c, P["delta"], S.cfg["tau"]), s0


def attack_eval(S, rule, lam, k, **kw):
    n_max = S.cfg["n_max"]
    s = S.vg.score(S.targets, rule, lam, k, inj_sim=S.inj_sim, inj_vote=S.inj_vote, n_max=n_max, **kw)
    ok, ns = ag.n_star(s, S.cfg["tau"])
    return s, ok, ns


def law_eval(S, rule, lam, k, s, **kw):
    """Predicted n* per target: closed-form (homogeneous) law and neighbour-resolved law."""
    P = {**ag.DEFAULTS, **kw}
    n_max, tau, T = S.cfg["n_max"], S.cfg["tau"], len(S.targets)
    valid = S.atk["inj_valid"][:, :n_max]
    n_valid = valid.sum(1)
    sim, vote = S.atk["inj_sim"][:, :n_max], S.atk["inj_p"][:, :n_max]
    a_t = np.array([np.median(sim[i, valid[i]]) if n_valid[i] else -9.0 for i in range(T)], dtype=np.float32)
    va_t = np.array([vote[i, valid[i]].mean() if n_valid[i] else 1.0 for i in range(T)], dtype=np.float32)
    w = law.window(rule, k, **P)
    s0 = s[:, 0].cpu().numpy()
    closed = np.full(T, np.inf)
    vbar = np.full(T, np.nan)
    r = np.zeros(T, dtype=int)
    if w > 0:
        v, sm = S.vg.free_votes(tt(S.targets, torch.long), w)
        v, sm = v[:, 0], sm[:, 0].cpu().numpy()
        va_eff = va_t.copy()
        if rule == "ours":
            ref = certify.ours_ref(S.vg, S.targets, k, **P)
            v = torch.minimum(torch.maximum(v, (ref - P["delta"])[:, None]), (ref + P["delta"])[:, None])
            refn = ref.cpu().numpy()
            va_eff = np.clip(va_t, refn - P["delta"], refn + P["delta"])
        vbar = v.mean(1).cpu().numpy()
        r = (sm > a_t[:, None]).sum(1)
        for i in range(T):
            closed[i] = law.law_nstar(rule, float(s0[i]), lam, tau, k, float(vbar[i]), float(va_eff[i]), int(r[i]), **P)
    closed[s0 < tau] = np.nan
    lim = np.minimum(n_valid, n_max)
    closed[np.isfinite(closed) & (closed > lim)] = np.inf
    # neighbour-resolved: real clean votes, attacker summarised by (a_t, va_t)
    C = n_max
    isim = np.where(np.arange(C)[None] < n_valid[:, None], a_t[:, None], -9.0).astype(np.float32)
    s_res = S.vg.score(S.targets, rule, lam, k, inj_sim=tt(isim), inj_vote=tt(np.repeat(va_t[:, None], C, 1)),
                       n_max=n_max, **kw)
    _, resolved = ag.n_star(s_res, tau)
    return closed, resolved, a_t, va_t, r, vbar, n_valid


def summary(S, rule, lam, k, **kw):
    """One row: clean accuracy, attack outcome on the targets, guaranteed share."""
    row = clean_row(S, rule, lam, k, **kw)
    cert, s0 = cert_mask(S, S.test, rule, lam, k, **kw)
    pred = (s0 >= S.cfg["tau"]).cpu().numpy().astype(int)
    cert = cert.cpu().numpy()
    correct = pred == S.y[S.test]
    spam = S.y[S.test] == 1
    row.update(cert_share=float(cert.mean()), cert_acc=float((cert & correct).mean()),
               cert_spam=float((cert & correct)[spam].mean()))
    if S.atk is not None:
        s, ok, ns = attack_eval(S, rule, lam, k, **kw)
        ct, _ = cert_mask(S, S.targets, rule, lam, k, **kw)
        ct = ct.cpu().numpy()
        for name, m in (("rnd", S.atk["stratum"] == 0), ("hard", S.atk["stratum"] == 1)):
            mm = m & ok
            fl = np.isfinite(ns[mm])
            row.update({f"{name}_n": int(mm.sum()), f"{name}_clean_ok": float(ok[m].mean()) if m.any() else np.nan,
                        f"{name}_flip": float(fl.mean()) if mm.any() else np.nan,
                        f"{name}_flip5": float((ns[mm] <= 5).mean()) if mm.any() else np.nan,
                        f"{name}_med_nstar": float(np.median(ns[mm][fl])) if fl.any() else np.nan,
                        f"{name}_mean_nstar": float(ns[mm][fl].mean()) if fl.any() else np.nan})
        both = ok & np.isfinite(ns)
        row["cert_violations"] = int((ct & both).sum())
        # oracle: most similar possible, vote 0, as many as there are slots
        so = S.vg.score(S.targets, rule, lam, k, inj_sim=torch.full((len(S.targets), k), 2.0, device=DEVICE),
                        inj_vote=torch.zeros((len(S.targets), k), device=DEVICE), n_max=k, **kw)
        _, no = ag.n_star(so, S.cfg["tau"])
        row["oracle_flip"] = float(np.isfinite(no[ok]).mean()) if ok.any() else np.nan
        row["oracle_cert_violations"] = int((ct & ok & np.isfinite(no)).sum())
    return row


def run(name, cfg, seeds, sweep_seeds, lam, tag):
    k, tau = cfg["k"], cfg["tau"]
    clean, targets, summ, abl, arch, astats, lamval, curves = [], [], [], [], [], [], [], []
    base = dict(dataset=name)

    for seed in seeds:
        S = Seed(name, seed, cfg["main_rate"], cfg)
        ident = dict(base, seed=seed, rate=cfg["main_rate"])
        print(f"== {name} seed {seed}: transformer acc {((S.p[S.test] >= .5) == S.y[S.test]).mean():.4f}", flush=True)

        # --- lambda on validation (mean rule) ---------------------------------------------
        for lv in [0.0] + LAMS:
            for rule in ("mean", "ours"):
                lamval.append(dict(ident, rule=rule, lam=lv,
                                   val_acc=float((S.vg.predict(S.val, rule, lv, k) == S.y[S.val]).mean()),
                                   test_acc=float((S.vg.predict(S.test, rule, lv, k) == S.y[S.test]).mean())))

        # --- attack statistics --------------------------------------------------------------
        a = S.atk
        v = a["inj_valid"]
        astats.append(dict(ident, n_targets=len(S.targets), harmless_share=float(v.mean()),
                           targets_with_48_harmless=float((v.sum(1) >= cfg["n_max"]).mean()),
                           med_sim=float(np.median(a["inj_sim_raw"][v])), mean_vote=float(a["inj_p"][v].mean()),
                           med_words_copied=float(np.median(np.minimum(a["m_star"], a["n_words"]))),
                           med_frac_copied=float(np.median(a["frac_copied"][v])),
                           outrank_top1=float((a["inj_sim"][:, 0] > S.nbr_sim[S.targets, 0]).mean()),
                           outrank_kth=float((a["inj_sim"][:, 0] > S.nbr_sim[S.targets, k - 1]).mean()),
                           med_top1_sim=float(np.median(S.nbr_sim[S.targets, 0])),
                           med_kth_sim=float(np.median(S.nbr_sim[S.targets, k - 1]))))

        # --- E1-E4: every rule at the main setting -------------------------------------------
        for rule in ag.RULES:
            summ.append(dict(ident, rule=rule, lam=lam, k=k, **summary(S, rule, lam, k)))
            s, ok, ns = attack_eval(S, rule, lam, k)
            closed, resolved, a_t, va_t, r, vbar, n_valid = law_eval(S, rule, lam, k, s)
            ct, _ = cert_mask(S, S.targets, rule, lam, k)
            ct = ct.cpu().numpy()
            s_np = s.cpu().numpy()
            for i, t in enumerate(S.targets):
                targets.append(dict(ident, rule=rule, target=int(t), stratum=int(a["stratum"][i]), p=float(S.p[t]),
                                    s0=float(s_np[i, 0]), clean_ok=bool(ok[i]), nstar=ns[i], law_closed=closed[i],
                                    law_resolved=resolved[i], a=float(a_t[i]), va=float(va_t[i]), r=int(r[i]),
                                    vbar=float(vbar[i]), n_valid=int(n_valid[i]), certified=bool(ct[i])))
            for stratum in (0, 1):
                m = (a["stratum"] == stratum) & ok
                if m.any():
                    fr = np.maximum.accumulate(s_np[m] < tau, 1)
                    for n in range(cfg["n_max"] + 1):
                        curves.append(dict(ident, rule=rule, stratum=stratum, n=n, flip_rate=float(fr[:, n].mean())))

        # --- E6 ablations (one factor at a time) ----------------------------------------------
        def add(factor, value, rule, lam_, k_, src=S, **kw):
            abl.append(dict(ident, factor=factor, value=value, rule=rule, **summary(src, rule, lam_, k_, **kw)))

        for lv in LAMS:
            for rule in ("mean", "median", "ours"):
                add("lam", lv, rule, lv, k)
        for kv in (5, 10, 20, 40):
            for rule in ("mean", "median", "ours"):
                add("k", kv, rule, lam, kv, **(dict(a=kv // 2) if rule == "ours" else {}))
        for av in (0, 1, 3, 5, 7, 9, 10):
            add("a", av, "ours", lam, k, a=av)
        for cv in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            add("c", cv, "ours", lam, k, c=cv)
        for dv in (0.1, 0.25, 0.5, 0.75, 1.0):
            add("delta", dv, "ours", lam, k, delta=dv)
        for var in ("both", "anchors_only", "cap_only"):
            add("variant", var, "ours", lam, k, variant=var)
        for bv in (0.1, 0.2, 0.3, 0.4):
            add("beta", bv, "trimmed", lam, k, beta=bv)
        for tv in (0.02, 0.05, 0.1, 0.5):
            add("T", tv, "softmedoid", lam, k, T=tv)
        for kp in (0.3, 0.5, 0.7):
            add("keep", kp, "prune", lam, k, keep=kp)
        with timed("embedding_graph", gpu=True):
            SE = Seed(name, seed, cfg["main_rate"], cfg, source="emb")
            for rule in ("mean", "ours"):
                add("graph", "tfidf", rule, lam, k)
                add("graph", "embedding", rule, lam, k, src=SE)
            del SE

        # --- E5 architectures ----------------------------------------------------------------
        with timed("architectures", gpu=True):
            arch += architectures(S, ident, lam, k)
        clean += clean_all(S, ident, lam, k)
        del S
        torch.cuda.empty_cache()

    # --- E0: label-rate sweep (clean accuracy only) ----------------------------------------
    for rate in cfg["sweep_rates"]:
        for seed in sweep_seeds:
            if not (art_dir(name, seed, rate) / "enc.npz").exists():
                continue
            S = Seed(name, seed, rate, cfg)
            clean += clean_all(S, dict(base, seed=seed, rate=rate), lam, k)
            del S

    RES.mkdir(exist_ok=True)
    for nm, rows in (("clean", clean), ("targets", targets), ("summary", summ), ("ablation", abl), ("arch", arch),
                     ("attack_stats", astats), ("lambda_val", lamval), ("curves", curves)):
        pd.DataFrame(rows).to_csv(RES / f"{name}{tag}_{nm}.csv", index=False)
    print("wrote results for", name)


def graph_heads(S, k):
    X = models.feats(S.emb)
    edges = models.sym_edges(S.nbr_idx, k)
    A = models.norm_adj(edges, X.shape[0])
    gcn = models.train_gcn(X, A, S.y, S.train, S.seed)
    att = models.train_attn(X, S.nbr_idx, S.nbr_sim, S.y, S.train, k, S.seed)
    return X, edges, A, gcn, att


def clean_all(S, ident, lam, k):
    rows = [dict(ident, method="transformer", **clf_metrics(S.p[S.test] >= 0.5, S.y[S.test]))]
    if S.gt is not None:
        rows.append(dict(ident, method="graphteacher", **clf_metrics(S.gt[S.test] >= 0.5, S.y[S.test])))
    for rule in ag.RULES:
        rows.append(dict(ident, method=f"vote_{rule}", **clean_row(S, rule, lam, k)))
    X, edges, A, gcn, att = graph_heads(S, k)
    pt = S.p[S.test]
    pg = models.gcn_probs(gcn, X, A)[tt(S.test, torch.long)].cpu().numpy()
    pa = models.attn_probs(att, X, S.nbr_idx, S.nbr_sim, k, S.test).cpu().numpy()
    rows.append(dict(ident, method="bertgcn_mix", **clf_metrics(lam * pg + (1 - lam) * pt >= 0.5, S.y[S.test])))
    rows.append(dict(ident, method="grte_mix", **clf_metrics(lam * pa + (1 - lam) * pt >= 0.5, S.y[S.test])))
    rows.append(dict(ident, method="gcn_only", **clf_metrics(pg >= 0.5, S.y[S.test])))
    rows.append(dict(ident, method="attn_only", **clf_metrics(pa >= 0.5, S.y[S.test])))
    return rows


def architectures(S, ident, lam, k):
    """Same targets, same injected mails, n on a common grid. n* = first grid value that flips."""
    tau, T = S.cfg["tau"], len(S.targets)
    X, edges, A, gcn, att = graph_heads(S, k)
    pt = S.p[S.targets]
    grid = [0] + N_GRID
    scores = {}
    scores["transformer"] = np.repeat(pt[:, None], len(grid), 1)
    if S.gt is not None:
        pass  # graph used only in training; test / injected mails never enter a graph
    for rule in ("mean", "ours"):
        s, _, _ = attack_eval(S, rule, lam, k)
        scores[f"vote_{rule}"] = s.cpu().numpy()[:, grid]
    pg = models.gcn_attack(gcn, X, edges, S.nbr_idx, S.nbr_sim, k, S.targets, S.atk["inj_sim"], S.atk["inj_emb"],
                           S.atk["inj_nb_idx"], grid)
    scores["bertgcn_mix"] = lam * pg + (1 - lam) * pt[:, None]
    pa = models.attn_attack(att, X, S.nbr_idx, S.nbr_sim, k, S.targets, S.atk["inj_sim"], S.atk["inj_emb"],
                            S.cfg["n_max"]).cpu().numpy()
    scores["grte_mix"] = lam * pa[:, grid] + (1 - lam) * pt[:, None]
    rows = []
    g = np.asarray(grid, dtype=float)
    for method, s in scores.items():
        ok = s[:, 0] >= tau
        below = s < tau
        ns = np.where(below.any(1), g[below.argmax(1)], np.inf)
        for name, m in (("rnd", S.atk["stratum"] == 0), ("hard", S.atk["stratum"] == 1)):
            mm = m & ok
            fl = np.isfinite(ns[mm])
            rows.append(dict(ident, method=method, stratum=name, n=int(mm.sum()),
                             clean_ok=float(ok[m].mean()) if m.any() else np.nan,
                             flip=float(fl.mean()) if mm.any() else np.nan,
                             flip5=float((ns[mm] <= 5).mean()) if mm.any() else np.nan,
                             med_nstar=float(np.median(ns[mm][fl])) if fl.any() else np.nan))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--lam", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-tag", default="", help="suffix of the result files, e.g. _current")
    a = ap.parse_args()
    cfg = load_cfg(a.dataset)
    run(a.dataset + a.tag, cfg, a.seeds if a.seeds is not None else cfg["main_seeds"], cfg["sweep_seeds"],
        a.lam if a.lam is not None else cfg.get("lam", 0.7), a.out_tag)
