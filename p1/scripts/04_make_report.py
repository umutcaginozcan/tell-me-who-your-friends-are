"""Figures (figures/*.png) and tables from results/*.csv; fills report/report_template.md -> report/report.md."""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnspam import ROOT, law
from gnnspam.evalstats import boot_ci, fmt_ci, mean_ci
from gnnspam.plots import COLOR, INK2, LABEL, line, plt, save

RES, FIG, REP = ROOT / "results", ROOT / "figures", ROOT / "report"
RULES = ["mean", "trimmed", "median", "softmedoid", "prune", "labeled", "ours"]
ARCH = ["transformer", "graphteacher", "vote_mean", "bertgcn_mix", "grte_mix", "vote_ours"]
TABLES: dict[str, str] = {}


def rd(ds, name):
    f = RES / f"{ds}_{name}.csv"
    return pd.read_csv(f) if f.exists() else None


def md(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ci(df, col, scale=100.0, digits=1):
    return fmt_ci(df.groupby("seed")[col].mean().to_numpy(), scale, digits)


def t_clean(ds):
    df = rd(ds, "clean")
    rates = sorted(df.rate.unique())
    methods = ["transformer", "graphteacher"] + [f"vote_{r}" for r in RULES] + ["bertgcn_mix", "grte_mix"]
    names = {**LABEL, **{f"vote_{r}": "Vote filter: " + LABEL[r] for r in RULES}}
    rows = []
    for m in methods:
        d = df[df.method == m]
        if d.empty:
            continue
        rows.append([names[m]] + [fmt_ci(d[d.rate == r].acc.to_numpy(), 100, 2) if (d.rate == r).any() else "–"
                                  for r in rates])
    n = {r: df[df.rate == r].seed.nunique() for r in rates}
    TABLES[f"{ds}_clean"] = md(rows, ["Method"] + [f"{r:.0%} labels (n={n[r]} seeds)" for r in rates])
    main = df[df.rate == rd(ds, "summary").rate.iloc[0]]
    rows = [[names[m], fmt_ci(d.acc.to_numpy(), 100, 2), fmt_ci(d.f1.to_numpy(), 100, 2),
             fmt_ci(d.spam_recall.to_numpy(), 100, 2), fmt_ci(d.ham_fpr.to_numpy(), 100, 2)]
            for m in methods if not (d := main[main.method == m]).empty]
    TABLES[f"{ds}_clean_main"] = md(rows, ["Method", "Accuracy %", "F1 %", "Spam recall %", "Ham false-positive %"])


def t_attack(ds):
    a = rd(ds, "attack_stats")
    cols = [("harmless_share", "Injected mails the transformer alone calls ham (%)", 100, 1),
            ("mean_vote", "Mean vote (spam probability) of an injected mail", 1, 3),
            ("med_sim", "Median similarity injected mail -> target", 1, 3),
            ("med_top1_sim", "Median similarity of a target's nearest clean neighbour", 1, 3),
            ("med_kth_sim", "Median similarity of a target's 10th clean neighbour", 1, 3),
            ("outrank_kth", "Targets where the best injected mail enters the top-10 (%)", 100, 1),
            ("outrank_top1", "Targets where it outranks every clean neighbour (%)", 100, 1),
            ("med_words_copied", "Median number of distinct words copied", 1, 1),
            ("med_frac_copied", "Median share of the injected mail that is copied words (%)", 100, 1),
            ("targets_with_48_harmless", "Targets with at least 48 harmless injected mails (%)", 100, 1)]
    TABLES[f"{ds}_attack"] = md([[lab, fmt_ci(a[c].to_numpy(), sc, dg)] for c, lab, sc, dg in cols],
                                ["Quantity", "Mean ± 95% CI over seeds"])


def t_rules(ds):
    s, t = rd(ds, "summary"), rd(ds, "targets")
    rows = []
    for r in RULES:
        d = s[s.rule == r]
        tt = t[(t.rule == r) & (t.stratum == 0) & t.clean_ok]
        fin = tt.nstar[np.isfinite(tt.nstar)]
        med = "–" if len(fin) == 0 else "{:.0f} [{:.0f}, {:.0f}]".format(*boot_ci(fin.to_numpy()))
        rows.append([LABEL[r], fmt_ci(d.acc.to_numpy(), 100, 2), fmt_ci(d.rnd_flip.to_numpy(), 100, 1),
                     fmt_ci(d.rnd_flip5.to_numpy(), 100, 1), med, fmt_ci(d.hard_flip.to_numpy(), 100, 1),
                     fmt_ci(d.oracle_flip.to_numpy(), 100, 1), fmt_ci(d.cert_spam.to_numpy(), 100, 1),
                     fmt_ci(d.cert_acc.to_numpy(), 100, 1), int(d.oracle_cert_violations.sum() + d.cert_violations.sum())])
    TABLES[f"{ds}_rules"] = md(rows, ["Rule", "Clean acc. %", "Flipped, random targets %", "Flipped with ≤5 mails %",
                                      "Median n* of flipped [95% CI]", "Flipped, hard targets %",
                                      "Flipped by oracle attack %", "Spam guaranteed %", "Guaranteed & correct, all test %",
                                      "Guarantee violations"])


def t_law(ds):
    t = rd(ds, "targets")
    rows = []
    for r in RULES:
        d = t[(t.rule == r) & t.clean_ok]
        if d.empty:
            continue
        cells = [LABEL[r], len(d), f"{np.isfinite(d.nstar).mean() * 100:.1f}"]
        for col in ("law_closed", "law_resolved"):
            c = law.compare(d[col].to_numpy(float), d.nstar.to_numpy(float))
            cells += [f"{c['flippable_agree'] * 100:.1f}",
                      f"{c['exact'] * 100:.1f}" if "exact" in c else "–",
                      f"{c['within1'] * 100:.1f}" if "within1" in c else "–",
                      f"{c['mae']:.2f}" if "mae" in c else "–"]
        rows.append(cells)
    TABLES[f"{ds}_law"] = md(rows, ["Rule", "Targets", "Observed flippable %",
                                    "Closed form: flippable agreement %", "exact n* %", "within ±1 %", "MAE",
                                    "Neighbour-resolved: flippable agreement %", "exact n* %", "within ±1 %", "MAE"])


def t_arch(ds):
    a, c = rd(ds, "arch"), rd(ds, "clean")
    main = c[c.rate == rd(ds, "summary").rate.iloc[0]]
    rows = []
    for m in ARCH:
        acc = fmt_ci(main[main.method == m].acc.to_numpy(), 100, 2)
        if m == "graphteacher":
            rows.append([LABEL[m], acc, "0 (by construction)", "0 (by construction)", "–", "0 (by construction)"])
            continue
        d = a[a.method == m]
        r_, h_ = d[d.stratum == "rnd"], d[d.stratum == "hard"]
        rows.append([LABEL[m], acc, fmt_ci(r_.flip.to_numpy(), 100, 1), fmt_ci(r_.flip5.to_numpy(), 100, 1),
                     fmt_ci(r_.med_nstar.to_numpy(), 1, 1), fmt_ci(h_.flip.to_numpy(), 100, 1)])
    TABLES[f"{ds}_arch"] = md(rows, ["Architecture", "Clean acc. %", "Flipped, random targets %",
                                     "Flipped with ≤5 mails %", "Median n* (mean over seeds)", "Flipped, hard targets %"])


def t_ablation(ds, factor, rules, fmtv=str, extra=()):
    ab = rd(ds, "ablation")
    d = ab[ab.factor == factor]
    if factor == "a":
        d = d[d.value.astype(float) > 0]      # a = 0 has no anchor vote; that case is the cap-only variant
    rows = []
    for r in rules:
        for v in d[d.rule == r].value.unique():
            x = d[(d.rule == r) & (d.value == v)]
            rows.append([LABEL[r], fmtv(v), fmt_ci(x.acc.to_numpy(), 100, 2), fmt_ci(x.rnd_flip.to_numpy(), 100, 1),
                         fmt_ci(x.rnd_med_nstar.to_numpy(), 1, 1), fmt_ci(x.hard_flip.to_numpy(), 100, 1), fmt_ci(x.cert_spam.to_numpy(), 100, 1),
                         fmt_ci(x.cert_acc.to_numpy(), 100, 1)])
    TABLES[f"{ds}_abl_{factor}"] = md(rows, ["Rule", factor, "Clean acc. %", "Flipped, random %", "Median n*", "Flipped, hard %",
                                             "Spam guaranteed %", "Guaranteed & correct %"])


# ------------------------------------------------------------------ figures
def band(df, x, y):
    g = df.groupby(x)[y].apply(lambda v: mean_ci(v.to_numpy()))
    xs = np.array(g.index, dtype=float)
    m = np.array([a for a, _ in g])
    h = np.nan_to_num(np.array([b for _, b in g]))
    return xs, m, m - h, m + h


def f_gain(ds):
    df = rd(ds, "clean")
    if df.rate.nunique() < 2:
        return
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for m in ["transformer", "graphteacher", "vote_mean", "bertgcn_mix", "grte_mix", "vote_ours"]:
        d = df[df.method == m]
        if d.empty:
            continue
        x, y, lo, hi = band(d, "rate", "acc")
        line(ax, x * 100, y * 100, m)          # intervals are in the table; six bands overlap too much
    ax.set_xscale("log")
    ax.set_xticks([1, 5, 20], ["1%", "5%", "20%"])
    ax.minorticks_off()
    ax.set_xlabel("Share of mails with a label")
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Accuracy without attack, by label rate")
    ax.legend(loc="lower right")
    save(fig, FIG / f"{ds}_gain.png")


def f_curves(ds):
    c = rd(ds, "curves")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    for ax, st, title in zip(axes, (0, 1), ("Random spam targets", "Hard spam targets (transformer p < 0.9)")):
        for r in RULES:
            d = c[(c.rule == r) & (c.stratum == st)]
            if d.empty:
                continue
            x, y, lo, hi = band(d, "n", "flip_rate")
            ax.plot(x, y * 100, color=COLOR[r], label=LABEL[r])
            ax.fill_between(x, lo * 100, hi * 100, color=COLOR[r], alpha=0.13, linewidth=0)
        ax.set_title(title)
        ax.set_xlabel("Injected mails per target (n)")
    axes[0].set_ylabel("Targets flipped to ham (%)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    save(fig, FIG / f"{ds}_flip_curves.png")


def f_law(ds):
    t = rd(ds, "targets")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    rng = np.random.default_rng(0)
    for ax, r in zip(axes, ("mean", "trimmed", "median")):
        d = t[(t.rule == r) & t.clean_ok & np.isfinite(t.nstar) & np.isfinite(t.law_closed)]
        jx, jy = rng.uniform(-.18, .18, len(d)), rng.uniform(-.18, .18, len(d))
        ax.scatter(d.law_closed + jx, d.nstar + jy, s=14, color=COLOR[r], alpha=0.45, edgecolor="none")
        hi = max(d.nstar.max(), d.law_closed.max(), 2) + 1 if len(d) else 3
        ax.plot([0, hi], [0, hi], color=INK2, linewidth=1, linestyle="--")
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_title(LABEL[r])
        ax.set_xlabel("n* predicted by the law")
    axes[0].set_ylabel("n* observed in the experiment")
    save(fig, FIG / f"{ds}_law.png")


def f_factor(ds, factor, rules, xlabel, fname, log=False):
    ab = rd(ds, "ablation")
    d0 = ab[ab.factor == factor].copy()
    d0["value"] = d0["value"].astype(float)
    if factor == "a":
        d0 = d0[d0.value > 0]
    panels = [("acc", "Accuracy without attack (%)"), ("rnd_flip", "Random targets flipped (%)"),
              ("hard_flip", "Hard targets flipped (%)"), ("cert_spam", "Spam with a guarantee (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, (col, title) in zip(axes, panels):
        for r in rules:
            d = d0[d0.rule == r]
            if d.empty:
                continue
            x, y, lo, hi = band(d, "value", col)
            line(ax, x, y * 100, r, lo * 100, hi * 100)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        if log:
            ax.set_xscale("log")
            ax.set_xticks(sorted(d0.value.unique()), [f"{v:g}" for v in sorted(d0.value.unique())])
            ax.minorticks_off()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(rules),
               bbox_to_anchor=(0.5, -0.12))
    save(fig, FIG / fname)


def main():
    for ds in ("enron", "spamassassin"):
        if rd(ds, "summary") is None:
            continue
        t_clean(ds), t_attack(ds), t_rules(ds), t_law(ds), t_arch(ds)
        t_ablation(ds, "lam", ["mean", "median", "ours"])
        t_ablation(ds, "k", ["mean", "median", "ours"])
        for f in ("a", "c", "delta", "variant"):
            t_ablation(ds, f, ["ours"])
        t_ablation(ds, "graph", ["mean", "ours"])
        t_ablation(ds, "beta", ["trimmed"]), t_ablation(ds, "T", ["softmedoid"]), t_ablation(ds, "keep", ["prune"])
        f_gain(ds), f_curves(ds), f_law(ds)
        f_factor(ds, "lam", ["mean", "median", "ours"], "Graph weight λ", f"{ds}_abl_lambda.png")
        f_factor(ds, "k", ["mean", "median", "ours"], "Neighbours k", f"{ds}_abl_k.png", log=True)
        f_factor(ds, "c", ["ours"], "Cap c on free neighbours", f"{ds}_abl_c.png")
        f_factor(ds, "a", ["ours"], "Anchors a (of k = 10)", f"{ds}_abl_a.png")
    (RES / "tables.md").write_text("\n\n".join(f"### {k}\n\n{v}" for k, v in TABLES.items()), encoding="utf-8")
    tpl = REP / "report_template.md"
    if tpl.exists():
        txt = tpl.read_text(encoding="utf-8")
        missing = [k for k in re.findall(r"\{\{(\w+)\}\}", txt) if k not in TABLES]
        if missing:
            print("missing tables:", missing)
        txt = re.sub(r"\{\{(\w+)\}\}", lambda m: TABLES.get(m.group(1), f"(missing {m.group(1)})"), txt)
        (REP / "report.md").write_text(txt, encoding="utf-8")
    print("tables:", len(TABLES), "written")


if __name__ == "__main__":
    main()
