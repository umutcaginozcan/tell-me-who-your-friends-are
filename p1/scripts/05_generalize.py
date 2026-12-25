"""Law, order and bound on corpora that were not used to develop them (see HYPOTHESES.md).

Reads the cached artifacts of 02_run_seed.py and writes results/gen_<corpus>[_<encoder>]_*.csv:
  targets   one row per (seed, direction, k, rule, target): measured n*, Eq. 1, neighbour-resolved law
  summary   one row per (seed, direction, k, rule): accuracy, flips, certified share, oracle check
  select    the rule chosen on validation data, evaluated on test data
  clean     accuracy without attack for every available label rate
"""
import argparse
import copy
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from gnnspam import aggregators as ag  # noqa: E402
from gnnspam import law  # noqa: E402
from gnnspam.utils import art_dir, load_cfg, timed  # noqa: E402

spec = importlib.util.spec_from_file_location("exp03", HERE / "03_experiments.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

KS = (10, 25)
FIXED_LAM = 0.7
GRID = dict(lam=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), c=(0.1, 0.2, 0.3, 0.5), delta=(0.25, 0.5, 1.0))
MARGIN = 0.003          # validation accuracy may be this far below the best mean rule


def rule_kw(rule, k):
    return dict(a=k // 2) if rule == "ours" else {}


def mirrored(S, name, seed, rate, enc_tag):
    """The reverse attack is the same problem with spam and ham exchanged."""
    f = art_dir(name, seed, rate, enc_tag) / "attack_rev.npz"
    if not f.exists():
        return None
    M = copy.copy(S)
    M.p, M.y = 1 - S.p, 1 - S.y
    M.vg = ag.VoteGraph(M.p, M.y, S.split == ex.data.TRAIN, S.nbr_idx, S.nbr_sim, S.lab_idx, S.cfg["tau"])
    M.atk = dict(np.load(f))
    M.targets = M.atk["targets"]
    M.inj_sim, M.inj_vote = ex.tt(M.atk["inj_sim"]), ex.tt(M.atk["inj_p"])
    return M


def eval_rules(S, ident, targets, summary):
    for k in KS:
        for rule in ag.RULES:
            kw = rule_kw(rule, k)
            idk = dict(ident, k=k, rule=rule, lam=FIXED_LAM)
            summary.append(dict(idk, **ex.summary(S, rule, FIXED_LAM, k, **kw)))
            if rule == "labeled":
                continue
            s, ok, ns = ex.attack_eval(S, rule, FIXED_LAM, k, **kw)
            closed, resolved, a_t, va_t, r, vbar, n_valid = ex.law_eval(S, rule, FIXED_LAM, k, s, **kw)
            s0 = s[:, 0].cpu().numpy()
            eq1 = law.eq1(rule, s0, FIXED_LAM, S.cfg["tau"], k, vbar, va_t)
            cert, _ = ex.cert_mask(S, S.targets, rule, FIXED_LAM, k, **kw)
            targets.append(pd.DataFrame(dict(
                idk, target=S.targets, stratum=S.atk["stratum"], p=S.p[S.targets], s0=s0, clean_ok=ok, nstar=ns,
                eq1=eq1, law_closed=closed, law_resolved=resolved, a=a_t, va=va_t, r=r, vbar=vbar,
                n_valid=n_valid, certified=cert.cpu().numpy())))


def val_stats(S, rule, lam, k, **kw):
    cert, s0 = ex.cert_mask(S, S.val, rule, lam, k, **kw)
    good = (s0 >= S.cfg["tau"]).cpu().numpy() == (S.y[S.val] == 1)
    return float(good.mean()), float((good & cert.cpu().numpy()).mean())


def select(S, ident, rows):
    for k in KS:
        best_mean = max((val_stats(S, "mean", lam, k)[0], -abs(lam - FIXED_LAM), lam) for lam in GRID["lam"])
        cands = []
        for lam in GRID["lam"]:
            for a, c, d in itertools.product((k // 5, k // 2, (4 * k) // 5), GRID["c"], GRID["delta"]):
                cands.append(("ours", lam, dict(a=a, c=c, delta=d)))
            cands.append(("labeled", lam, {}))
        scored = [(val_stats(S, r, lam, k, **kw), r, lam, kw) for r, lam, kw in cands]
        ok = [x for x in scored if x[0][0] >= best_mean[0] - MARGIN - 1e-9] or [max(scored, key=lambda x: x[0][0])]
        (va, vc), rule, lam, kw = max(ok, key=lambda x: (x[0][1], x[0][0]))
        rows.append(dict(ident, k=k, choice="selected", rule=rule, lam=lam, val_acc=va, val_cert=vc,
                         **{**dict(a=k, c=0.0, delta=0.0), **kw}, **ex.summary(S, rule, lam, k, **kw)))
        rows.append(dict(ident, k=k, choice="mean_best", rule="mean", lam=best_mean[2], val_acc=best_mean[0],
                         **ex.summary(S, "mean", best_mean[2], k)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--encoder", default="")
    ap.add_argument("--tag", default="")
    ap.add_argument("--seeds", type=int, nargs="*")
    a = ap.parse_args()
    cfg = load_cfg(a.dataset)
    enc = a.encoder.replace("/", "_") if a.encoder != cfg["encoder"] else ""
    name = a.dataset + a.tag
    targets, summary, chosen, clean = [], [], [], []
    for seed in (a.seeds if a.seeds is not None else cfg["main_seeds"]):
        for rate in sorted({cfg["main_rate"], *cfg["sweep_rates"], 0.01, 0.025, 0.1, 0.2}):
            d = art_dir(name, seed, rate, enc)
            if not (d / "done.json").exists():
                continue
            with timed(f"analyse seed {seed} rate {rate:g}"):
                S = ex.Seed(name, seed, rate, cfg, enc_tag=enc)
                ident = dict(dataset=name, encoder=enc or cfg["encoder"], seed=seed, rate=rate)
                for k in KS:
                    clean.append(dict(ident, k=k, method="transformer", n_lab=len(S.train),
                                      **ex.clf_metrics(S.p[S.test] >= 0.5, S.y[S.test])))
                    for rule in ("mean", "median", "labeled", "ours"):
                        clean.append(dict(ident, k=k, method=rule, n_lab=len(S.train),
                                          **ex.clean_row(S, rule, FIXED_LAM, k, **rule_kw(rule, k))))
                if S.atk is not None:
                    eval_rules(S, dict(ident, direction="spam_to_ham"), targets, summary)
                    select(S, ident, chosen)
                    M = mirrored(S, name, seed, rate, enc)
                    if M is not None:
                        eval_rules(M, dict(ident, direction="ham_to_spam"), targets, summary)
    out = f"gen_{name}" + (f"_{enc}" if enc else "")
    ex.RES.mkdir(exist_ok=True)
    pd.DataFrame(clean).to_csv(ex.RES / f"{out}_clean.csv", index=False)
    if targets:
        pd.concat(targets).to_csv(ex.RES / f"{out}_targets.csv", index=False)
        pd.DataFrame(summary).to_csv(ex.RES / f"{out}_summary.csv", index=False)
        pd.DataFrame(chosen).to_csv(ex.RES / f"{out}_select.csv", index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
