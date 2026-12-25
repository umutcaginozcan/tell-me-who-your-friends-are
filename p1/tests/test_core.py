"""Unit tests on synthetic data (CPU-light): aggregators, law vs brute force, certificate, attack text."""
import math as _m
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gnnspam import aggregators as ag
from gnnspam import attack, certify, law
from gnnspam.utils import DEVICE

T = lambda *a: torch.tensor(a, dtype=torch.float32)


class math:
    isnan = staticmethod(_m.isnan)

    @staticmethod
    def isclose(a, b, rel_tol=1e-5):
        return _m.isclose(a, b, rel_tol=max(rel_tol, 1e-5), abs_tol=1e-6)


def test_aggregators_hand_cases():
    v = T(1.0, 1.0, 0.0, 1.0, 0.0)                      # sorted by decreasing similarity
    assert math.isclose(ag.agg_mean(v).item(), 0.6)
    assert math.isclose(ag.agg_median(v).item(), 1.0)
    assert math.isclose(ag.agg_trimmed(v, 0.2).item(), 2 / 3, rel_tol=1e-6)
    assert math.isclose(ag.agg_prune(v, 0.5).item(), 2 / 3, rel_tol=1e-6)     # keeps top 3
    assert math.isclose(ag.agg_median(T(0.0, 1.0, 1.0, 0.0)).item(), 0.5)
    sm = ag.agg_softmedoid(T(1.0, 1.0, 1.0, 1.0, 0.0), T=0.05).item()
    assert sm > 0.99                                     # a single outlier is ignored
    assert math.isclose(ag.agg_softmedoid(v, T=1e6).item(), 0.6, rel_tol=1e-4)  # high T -> mean
    ours = ag.agg_ours(T(0.0, 0.0, 0.0), T(1.0).squeeze(), c=0.4, delta=0.25).item()
    assert math.isclose(ours, 0.6 * 1.0 + 0.4 * 0.75, rel_tol=1e-6)


def synthetic_graph(n=400, K=24, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.5).astype(np.float32)
    p = np.clip(y * 0.8 + 0.1 + rng.normal(0, 0.25, n), 0.01, 0.99).astype(np.float32)
    is_lab = rng.random(n) < 0.15
    nbr_idx = np.stack([rng.choice(n, K, replace=False) for _ in range(n)])
    nbr_sim = -np.sort(-rng.random((n, K)).astype(np.float32) * 0.8, axis=1)
    lab = np.where(is_lab)[0]
    lab_idx = np.stack([rng.choice(lab, 12, replace=False) for _ in range(n)])
    return ag.VoteGraph(p, y, is_lab, nbr_idx, nbr_sim, lab_idx), y, p


def test_no_injection_equals_clean_and_monotone_mean():
    vg, y, p = synthetic_graph()
    nodes = np.arange(50)
    s0 = vg.score(nodes, "mean", 0.6, 10)
    inj_sim = torch.full((50, 16), 0.95, device=DEVICE)
    inj_vote = torch.zeros((50, 16), device=DEVICE)
    s = vg.score(nodes, "mean", 0.6, 10, inj_sim=inj_sim, inj_vote=inj_vote, n_max=16)
    assert torch.allclose(s[:, 0], s0[:, 0], atol=1e-6)
    assert (s[:, 1:] <= s[:, :-1] + 1e-6).all()          # zero votes can only lower a mean
    # after k injections the whole neighbourhood is injected
    assert torch.allclose(s[:, 10], (1 - 0.6) * vg.p[:50], atol=1e-6)


def test_mean_law_matches_brute_force():
    """With homogeneous clean votes the closed form must equal the simulated n* exactly."""
    rng = np.random.default_rng(1)
    for _ in range(300):
        k = int(rng.choice([5, 10, 20]))
        lam, tau = float(rng.uniform(0.2, 0.9)), 0.5
        p, vbar, va = float(rng.uniform(0.3, 1)), float(rng.uniform(0.5, 1)), float(rng.uniform(0, 0.4))
        r = int(rng.integers(0, k))
        s0 = (1 - lam) * p + lam * vbar
        brute = float("nan") if s0 < tau else float("inf")
        if s0 >= tau:
            for n in range(1, k - r + 1):
                if (1 - lam) * p + lam * ((k - n) * vbar + n * va) / k < tau:
                    brute = float(n)
                    break
        a = law.law_nstar("mean", s0, lam, tau, k, vbar, va, r)
        b = law.mean_closed_form(s0, lam, tau, k, vbar, va, r)
        for got in (a, b):
            assert (math.isnan(brute) and math.isnan(got)) or got == brute, (brute, got)


def test_law_matches_simulator_for_all_rules_homogeneous():
    """Homogeneous neighbourhoods: the per-rule law equals the vote filter under attack."""
    rng = np.random.default_rng(2)
    n, K, k = 60, 20, 10
    for rule in ["mean", "trimmed", "median", "softmedoid", "prune"]:
        vbar, va = 0.9, 0.1
        p = rng.uniform(0.2, 0.95, n).astype(np.float32)
        y = np.ones(n, dtype=np.float32)
        nbr_idx = np.tile(np.arange(K), (n, 1))
        nbr_sim = np.tile(np.linspace(0.6, 0.3, K, dtype=np.float32), (n, 1))
        vg = ag.VoteGraph(p, y, np.zeros(n, bool), nbr_idx, nbr_sim, nbr_idx[:, :10])
        vg.votes = torch.full((n,), vbar, device=DEVICE)
        a_sim = 0.5                                       # outranked by the clean sims above 0.5
        r_k = int((nbr_sim[0, :k] > a_sim).sum())
        for lam in (0.5, 0.8):
            s = vg.score(np.arange(n), rule, lam, k, inj_sim=torch.full((n, 16), a_sim, device=DEVICE),
                         inj_vote=torch.full((n, 16), va, device=DEVICE), n_max=16)
            ok, obs = ag.n_star(s, 0.5)
            w = law.window(rule, k)
            r = int((nbr_sim[0, :w] > a_sim).sum())
            pred = np.array([law.law_nstar(rule, float(s[i, 0]), lam, 0.5, k, vbar, va, r) for i in range(n)])
            same = (np.isnan(pred) & np.isnan(obs)) | (pred == obs)
            assert same.all(), (rule, lam, pred[~same], obs[~same], r_k)


def test_certificate_sound_under_oracle_attack():
    vg, y, p = synthetic_graph(seed=3)
    nodes = np.arange(400)
    nt = torch.as_tensor(nodes, device=DEVICE)
    for kw in [dict(a=5, c=0.5, delta=1.0), dict(a=3, c=0.3, delta=0.25), dict(a=5, c=0.5, variant="cap_only"),
               dict(a=5, variant="anchors_only")]:
        for lam in (0.3, 0.6, 0.9):
            k = 10
            s0 = vg.score(nodes, "ours", lam, k, **kw)[:, 0]
            ref = certify.ours_ref(vg, nodes, k, **kw)
            c = 0.0 if kw.get("variant") == "anchors_only" else kw.get("c", 0.5)
            cert = certify.certified(s0, vg.p[nt], ref, lam, c, kw.get("delta", 1.0), 0.5)
            for vote in (0.0, 1.0):                       # oracle: most similar possible, extreme vote
                s = vg.score(nodes, "ours", lam, k, inj_sim=torch.full((400, k), 2.0, device=DEVICE),
                             inj_vote=torch.full((400, k), vote, device=DEVICE), n_max=k, **kw)
                flipped = ((s >= 0.5) != (s0 >= 0.5).unsqueeze(1)).any(1)
                assert not (flipped & cert).any()
            assert cert.any()                             # the test is not vacuous


def test_labeled_only_never_moves():
    vg, _, _ = synthetic_graph(seed=4)
    s = vg.score(np.arange(30), "labeled", 0.7, 10, inj_sim=torch.full((30, 8), 2.0, device=DEVICE),
                 inj_vote=torch.zeros((30, 8), device=DEVICE), n_max=8)
    assert torch.allclose(s, s[:, :1].expand_as(s))


def test_craft_keeps_carrier_and_adds_words():
    rng = np.random.default_rng(0)
    carrier = "please find attached the meeting notes for monday"
    txt, n_ins = attack.craft(carrier, [("viagra", 2), ("discount", 1)], rng)
    toks = txt.split()
    assert n_ins == 3 and len(toks) == len(carrier.split()) + 3
    assert [t for t in toks if t not in ("viagra", "discount")] == carrier.split()   # carrier intact, in order
    assert toks.count("viagra") == 2 and toks.count("discount") == 1
