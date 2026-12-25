"""Scores HYPOTHESES.md on results/gen_*_{targets,summary,select}.csv -> results/gen_verdicts.md + .csv files.
Success criteria are the ones written down before the runs; nothing here is tuned."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gnnspam.evalstats import mean_ci  # noqa: E402

RES = ROOT / "results"
DEV = ("enron", "spamassassin")          # corpora the law and the rule were developed on, not a test of them
RUNS = [("enron", ""), ("spamassassin", ""), ("ceas08", ""), ("ephishllm", ""), ("ceas08", "roberta-base"), ("ephishllm", "roberta-base")]
LAW_RULES = ["mean", "trimmed", "median"]
OUT = []


def md(df, title):
    OUT.append(f"\n## {title}\n")
    OUT.append("| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns))
    OUT.extend("| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False))


def pct(x, d=1):
    return "–" if x is None or np.isnan(x) else f"{100 * x:.{d}f}"


def best_const(n):
    c = np.arange(1, 49)
    m = (np.asarray(n)[:, None] == c).mean(0)
    return m.max(), int(c[m.argmax()])


def holm(p):
    p = np.asarray(p, float)
    o, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(o):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def law_table(t):
    rows = []
    for (ds, enc, dr, k, rule), d in t[t.rule.isin(LAW_RULES)].groupby(["dataset", "encoder", "direction", "k", "rule"]):
        ok = d[d.clean_ok]
        f = ok[np.isfinite(ok.nstar)]
        if len(f) == 0:
            continue
        w1, ex, rx = (f.eq1 - f.nstar).abs() <= 1, f.eq1 == f.nstar, f.law_resolved == f.nstar
        cw = max(((f.nstar - c).abs() <= 1).mean() for c in range(1, 49))
        u = f[f.s0 < 0.9]
        bc = best_const(u.nstar)[0] if len(u) else np.nan
        ue, ur = (u.eq1 == u.nstar), (u.law_resolved == u.nstar)
        b, c = int((ue & ~ur).sum()), int((ur & ~ue).sum())
        rows.append(dict(dataset=ds, encoder=enc, direction=dr, k=k, rule=rule, caught=len(ok), flipped=len(f),
                         flip_share=len(f) / len(ok), med_n=f.nstar.median(), eq1_w1=w1.mean(), const_w1=cw,
                         eq1_exact=ex.mean(), res_exact=rx.mean(), res_exact_h=mean_ci(rx.groupby(f.seed).mean())[1],
                         res_w1=((f.law_resolved - f.nstar).abs() <= 1).mean(),
                         flip_agree=(np.isfinite(ok.law_resolved) == np.isfinite(ok.nstar)).mean(),
                         unc_n=len(u), unc_const=bc, unc_eq1=ue.mean(), unc_res=ur.mean(),
                         p_res_vs_eq1=binomtest(b, b + c).pvalue if b + c else 1.0))
    return pd.DataFrame(rows)


def order_table(t):
    rows = []
    for (ds, enc, dr, k), d in t.groupby(["dataset", "encoder", "direction", "k"]):
        p = d[d.rule.isin(["mean", "median"])].pivot(index=["seed", "target"], columns="rule", values=["clean_ok", "nstar"])
        p = p[p["clean_ok"]["mean"].astype(bool) & p["clean_ok"]["median"].astype(bool)]
        fm, fd = (np.isfinite(p["nstar"][r].astype(float)) for r in ("mean", "median"))
        b, c = int((fm & ~fd).sum()), int((fd & ~fm).sum())
        both = p[fm & fd]["nstar"].astype(float)
        rows.append(dict(dataset=ds, encoder=enc, direction=dr, k=k, pairs=len(p), only_mean=b, only_median=c,
                         p=binomtest(b, b + c).pvalue if b + c else 1.0,
                         median_needs_fewer=(both["median"] < both["mean"]).mean(),
                         mean_needs_fewer=(both["median"] > both["mean"]).mean()))
    r = pd.DataFrame(rows)
    r["p_holm"] = r.groupby([r.dataset.isin(DEV), "encoder", "direction"])["p"].transform(lambda x: holm(x))
    return r


def bound_table(s):
    rows = []
    for (ds, enc, dr, k), d in s.groupby(["dataset", "encoder", "direction", "k"]):
        g = {r: x.set_index("seed").sort_index() for r, x in d.groupby("rule")}
        m, h = mean_ci((g["ours"].acc - g["mean"].acc) * 100)
        o = g["ours"]
        rows.append(dict(dataset=ds, encoder=enc, direction=dr, k=k, acc_mean=g["mean"].acc.mean(), acc_ours=o.acc.mean(),
                         acc_labeled=g["labeled"].acc.mean(), diff=m, diff_h=h, cert=o.cert_spam.mean(),
                         cert_h=mean_ci(o.cert_spam)[1], flip_mean=g["mean"].rnd_flip.mean(), flip_ours=o.rnd_flip.mean(),
                         flip_labeled=g["labeled"].rnd_flip.mean(), hard_mean=g["mean"].hard_flip.mean(),
                         hard_ours=o.hard_flip.mean(), hard_n=int(o.hard_n.sum()),
                         violations=int(o.cert_violations.sum() + o.oracle_cert_violations.sum())))
    return pd.DataFrame(rows)


def select_table(c, s):
    rows = []
    fx = s[(s.direction == "spam_to_ham")]
    for (ds, enc, k), d in c.groupby(["dataset", "encoder", "k"]):
        sel = d[d.choice == "selected"].set_index("seed").sort_index()
        f = fx[(fx.dataset == ds) & (fx.encoder == enc) & (fx.k == k)]
        mean, ours = (f[f.rule == r].set_index("seed").sort_index() for r in ("mean", "ours"))
        m, h = mean_ci((sel.acc - mean.acc) * 100)
        dc, dch = mean_ci((sel.cert_spam - ours.cert_spam) * 100)
        rows.append(dict(dataset=ds, encoder=enc, k=k, acc_sel=sel.acc.mean(), diff=m, diff_h=h, cert_sel=sel.cert_spam.mean(),
                         cert_fixed=ours.cert_spam.mean(), dcert=dc, dcert_h=dch, flip=sel.rnd_flip.mean(), hard=sel.hard_flip.mean(),
                         violations=int(sel.cert_violations.sum() + sel.oracle_cert_violations.sum()),
                         picks="; ".join(f"{r.rule} λ={r.lam:g}" + ("" if r.rule == "labeled" else f" a={r.a:g} c={r.c:g} δ={r.delta:g}")
                                         for r in sel.itertuples())))
    return pd.DataFrame(rows)


def main():
    T, S, C = [], [], []
    for ds, enc in RUNS:
        base = RES / (f"gen_{ds}" + (f"_{enc}" if enc else ""))
        if Path(f"{base}_targets.csv").exists():
            for L, n in ((T, "targets"), (S, "summary"), (C, "select")):
                L.append(pd.read_csv(f"{base}_{n}.csv"))
    T, S, C = pd.concat(T), pd.concat(S), pd.concat(C)
    law, order, bound, sel = law_table(T), order_table(T), bound_table(S), select_table(C, S)
    for n, d in (("law", law), ("order", order), ("bound", bound), ("select", sel)):
        d.to_csv(RES / f"gen_verdict_{n}.csv", index=False)

    main_ = law[law.direction == "spam_to_ham"]
    yes = lambda x: np.where(x, "yes", "NO")
    md(pd.DataFrame({"corpus": main_.dataset, "encoder": main_.encoder, "k": main_.k, "rule": main_.rule, "flipped/caught":
        main_.flipped.astype(str) + "/" + main_.caught.astype(str), "median n*": main_.med_n,
        "Eq.1 ±1": main_.eq1_w1.map(pct), "constant ±1": main_.const_w1.map(pct), "Eq.1 exact": main_.eq1_exact.map(pct),
        "resolved exact": [f"{pct(a)} ± {pct(b)}" for a, b in zip(main_.res_exact, main_.res_exact_h)],
        "H1a": yes(main_.eq1_w1 >= .8), "H4a": yes(main_.res_exact >= .8)}), "Count law, all flipped targets (H1a, H4)")
    md(pd.DataFrame({"corpus": main_.dataset, "encoder": main_.encoder, "k": main_.k, "rule": main_.rule, "uncertain": main_.unc_n,
        "best constant": main_.unc_const.map(pct), "Eq.1": main_.unc_eq1.map(pct), "resolved": main_.unc_res.map(pct),
        "p resolved vs Eq.1": main_.p_res_vs_eq1.map("{:.1g}".format), "H1b": yes(main_.unc_eq1 > main_.unc_const),
        "H4b": yes((main_.unc_res > main_.unc_const) & (main_.unc_res > main_.unc_eq1)),
        "flippable or not, agreement": main_.flip_agree.map(pct)}), "Count law, exact count on uncertain targets (H1b, H4)")
    o = order
    md(pd.DataFrame({"corpus": o.dataset, "encoder": o.encoder, "direction": o.direction, "k": o.k, "pairs": o.pairs,
        "only mean": o.only_mean, "only median": o.only_median, "p (Holm)": o.p_holm.map("{:.2g}".format),
        "median needs fewer %": o.median_needs_fewer.map(pct), "mean needs fewer %": o.mean_needs_fewer.map(pct),
        "H2": yes(o.only_mean <= o.only_median)}), "Order (H2)")
    b = bound
    md(pd.DataFrame({"corpus": b.dataset, "encoder": b.encoder, "direction": b.direction, "k": b.k, "acc mean": b.acc_mean.map(lambda x: pct(x, 2)),
        "acc ours": b.acc_ours.map(lambda x: pct(x, 2)), "acc labeled": b.acc_labeled.map(lambda x: pct(x, 2)),
        "ours − mean": [f"{x:+.2f} ± {h:.2f}" for x, h in zip(b["diff"], b.diff_h)],
        "certified %": [f"{pct(x)} ± {pct(h)}" for x, h in zip(b.cert, b.cert_h)],
        "flipped mean/ours/labeled %": [f"{pct(x)} / {pct(y)} / {pct(z)}" for x, y, z in zip(b.flip_mean, b.flip_ours, b.flip_labeled)],
        "uncertain flipped mean/ours % (n)": [f"{pct(x)} / {pct(y)} ({n})" for x, y, n in zip(b.hard_mean, b.hard_ours, b.hard_n)],
        "violations": b.violations, "acc ok": yes(((b["diff"] - b.diff_h) >= -.3) & ((b["diff"] + b.diff_h) <= .3)),
        "cert ok": yes(b.cert >= .8), "none broken": yes(b.violations == 0)}), "Bound (H3)")
    c = sel
    md(pd.DataFrame({"corpus": c.dataset, "encoder": c.encoder, "k": c.k, "acc": c.acc_sel.map(lambda x: pct(x, 2)),
        "− mean rule": [f"{x:+.2f} ± {h:.2f}" for x, h in zip(c["diff"], c.diff_h)], "certified selected / fixed %":
        [f"{pct(x)} / {pct(y)}" for x, y in zip(c.cert_sel, c.cert_fixed)], "flipped %": c.flip.map(pct), "uncertain flipped %": c.hard.map(pct),
        "violations": c.violations, "within 0.3": yes(((c["diff"] - c.diff_h) >= -.3) & ((c["diff"] + c.diff_h) <= .3)), "certified ≥ fixed": yes(c.dcert >= 0),
        "picks per seed": c.picks}), "Rule chosen on validation data (H5)")
    (RES / "gen_verdicts.md").write_text("# Verdicts on HYPOTHESES.md\n" + "\n".join(OUT) + "\n", encoding="utf-8")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
