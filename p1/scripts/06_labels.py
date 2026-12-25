"""Exploratory question E1: when is a vote of labeled mails only as good as a vote of all neighbours?

Needs no encoder. For each corpus and number of labels it compares, on test mails, the k nearest
LABELED mails (anchors) with the k nearest mails of any kind: how similar they are and how often
their true label equals the mail's own. Writes results/gen_labels.csv."""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnspam import ROOT, data, graph  # noqa: E402
from gnnspam.utils import load_cfg  # noqa: E402

COUNTS = [66, 133, 266, 532, 1063, 2126]
K = 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="*", default=["enron", "spamassassin", "ceas08", "ephishllm"])
    ap.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    a = ap.parse_args()
    rows = []
    for name in a.datasets:
        cfg, df = load_cfg(name), data.load(name)
        y_all = df["label"].to_numpy()
        for seed in a.seeds:
            sp = data.make_split(y_all, seed, cfg["main_rate"], cfg["n_carriers"], cfg["test_frac"],
                                 cfg["val_frac"], n_spam_carriers=cfg.get("n_spam_carriers", 0))
            g = np.where(sp >= data.TEST)[0]
            y, sp = y_all[g], sp[g]
            _, X = graph.build_tfidf(df["text"].to_numpy()[g].tolist(), cfg["tfidf_max_features"])
            test = np.where(sp == data.TEST)[0]
            pool = np.random.default_rng(100 + seed).permutation(np.where((sp == data.TRAIN) | (sp == data.UNLAB))[0])
            ni, ns = graph.knn_sparse(X, X, K, exclude_self=True)
            ni, ns = ni[test], ns[test]
            yt = y[test]
            free = (y[ni] == yt[:, None]).mean(1)
            for n in COUNTS:
                if n > 0.5 * len(pool):
                    continue
                lab = pool[:n]                              # nested label sets
                li, ls = graph.knn_sparse(X[test], X[lab], K)
                hit = (y[lab][li] == yt[:, None]).mean(1)
                rows.append(dict(dataset=name, seed=seed, n_lab=n, n_graph=len(g), spam_share=float(yt.mean()),
                                 free_agree=free.mean(), free_agree_spam=free[yt == 1].mean(),
                                 free_agree_ham=free[yt == 0].mean(), anchor_agree=hit.mean(),
                                 anchor_agree_spam=hit[yt == 1].mean(), anchor_agree_ham=hit[yt == 0].mean(),
                                 free_sim=ns.mean(), anchor_sim=ls.mean(), free_vote_acc=(free > .5).mean(),
                                 anchor_vote_acc=(hit > .5).mean()))
        print(name, "done", flush=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "gen_labels.csv", index=False)


if __name__ == "__main__":
    main()
