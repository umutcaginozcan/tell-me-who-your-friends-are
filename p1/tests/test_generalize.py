"""Tests for the additions of the generalization study."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnspam import aggregators as ag
from gnnspam import data, law
from gnnspam.utils import DEVICE


def test_split_unchanged_without_spam_carriers_and_disjoint_with():
    y = (np.random.default_rng(0).random(5000) < 0.5).astype(int)
    a = data.make_split(y, 3, 0.05, 500, 0.2, 0.02)
    b = data.make_split(y, 3, 0.05, 500, 0.2, 0.02, None, 0)
    assert (a == b).all()
    c = data.make_split(y, 3, 0.05, 500, 0.2, 0.02, n_spam_carriers=300)
    assert (c == data.SPAM_CARRIER).sum() == 300 and y[c == data.SPAM_CARRIER].all()
    assert (c == data.CARRIER).sum() == 500 and not y[c == data.CARRIER].any()
    assert ((c == a)[a == data.CARRIER]).all()
    assert (c >= data.TEST).sum() == 4200


def test_placeholders_and_near_duplicates():
    assert data._SLOT.sub(" ", "click <<link>> now [Your Name]").split() == ["click", "now"]
    k = data.near_key(pd.Series(["Buy NOW at http://a.b/1 for $99!", "buy now at http://zz.y/7 for $12"]))
    assert k[0] == k[1]


def test_eq1_matches_simulation_on_equal_votes():
    rng = np.random.default_rng(5)
    for k in (10, 25):
        for rule in ("mean", "trimmed", "median"):
            n = 200
            p, vbar, va, lam = rng.uniform(0.2, 0.95, n).astype(np.float32), 0.9, 0.1, 0.7
            nbr = np.tile(np.arange(40), (n, 1))
            vg = ag.VoteGraph(p, np.ones(n), np.zeros(n, bool), nbr, np.full((n, 40), 0.3, np.float32), nbr[:, :10])
            vg.votes = torch.full((n,), vbar, device=DEVICE)
            s = vg.score(np.arange(n), rule, lam, k, inj_sim=torch.full((n, 40), 0.9, device=DEVICE),
                         inj_vote=torch.full((n, 40), va, device=DEVICE), n_max=40)
            ok, obs = ag.n_star(s, 0.5)
            pred = law.eq1(rule, s[:, 0].cpu().numpy(), lam, 0.5, k, np.full(n, vbar), np.full(n, va))
            assert np.isfinite(obs[ok]).all() and np.abs(pred[ok] - obs[ok]).max() <= 1      # ties: one mail
            assert (pred[ok] == obs[ok]).mean() > 0.95


def test_mirrored_filter_is_the_same_filter():
    rng = np.random.default_rng(1)
    n, K = 300, 20
    p, y = rng.random(n).astype(np.float32), (rng.random(n) < 0.5).astype(np.float32)
    lab = rng.random(n) < 0.2
    nbr = np.stack([rng.choice(n, K, replace=False) for _ in range(n)])
    sim = -np.sort(-rng.random((n, K)).astype(np.float32), 1)
    li = np.stack([rng.choice(np.where(lab)[0], 10, replace=False) for _ in range(n)])
    A, B = ag.VoteGraph(p, y, lab, nbr, sim, li), ag.VoteGraph(1 - p, 1 - y, lab, nbr, sim, li)
    for rule in ag.RULES:
        a, b = (g.score(np.arange(n), rule, 0.7, 10)[:, 0] for g in (A, B))
        assert torch.allclose(a, 1 - b, atol=1e-5), rule
