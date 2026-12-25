"""Vote aggregation rules and the GRTE-style vote filter.

Score of mail i:   s_i = (1 - lam) * p_i + lam * g_i ,   spam iff s_i >= tau
where p_i is the mail's own transformer spam probability and g_i combines the votes of its
k most similar mails. A vote is the true label for a labeled mail, else that mail's p.
"""
import math

import numpy as np
import torch

from .utils import DEVICE

RULES = ["mean", "trimmed", "median", "softmedoid", "prune", "labeled", "ours"]
DEFAULTS = dict(beta=0.2, T=0.1, keep=0.5, a=5, c=0.5, delta=1.0, variant="both")


def trim_count(k: int, beta: float) -> int:
    return min(int(math.floor(beta * k)), (k - 1) // 2)


def agg_mean(v):
    return v.mean(-1)


def agg_trimmed(v, beta=0.2):
    k = v.shape[-1]
    t = trim_count(k, beta)
    return v.sort(-1).values[..., t:k - t].mean(-1)


def agg_median(v):
    k = v.shape[-1]
    s = v.sort(-1).values
    return s[..., k // 2] if k % 2 else 0.5 * (s[..., k // 2 - 1] + s[..., k // 2])


def agg_softmedoid(v, T=0.1):
    """Soft Medoid (Geisler et al. 2020) for scalar votes: softmax(-mean distance / T) weights."""
    d = (v.unsqueeze(-1) - v.unsqueeze(-2)).abs().mean(-1)
    return (torch.softmax(-d / T, -1) * v).sum(-1)


def agg_prune(v, keep=0.5):
    """Similarity pruning: votes arrive sorted by decreasing similarity; keep the most similar."""
    q = max(1, math.ceil(keep * v.shape[-1]))
    return v[..., :q].mean(-1)


def agg_ours(v_free, ref, c=0.5, delta=1.0):
    """Anchored + capped: `ref` is the anchor vote (mean label of the nearest labeled mails).
    Free neighbours get total weight c and each free vote is clipped to ref +- delta."""
    ref_ = ref.unsqueeze(-1)
    vf = torch.minimum(torch.maximum(v_free, ref_ - delta), ref_ + delta)
    return (1 - c) * ref + c * vf.mean(-1)


class VoteGraph:
    """The vote filter on a fixed graph, with support for injected unlabeled mails."""

    def __init__(self, p, y, is_lab, nbr_idx, nbr_sim, lab_idx, tau=0.5):
        t = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device=DEVICE)
        self.p = t(p, torch.float32)
        self.y = t(y, torch.float32)
        self.is_lab = t(is_lab, torch.bool)
        self.votes = torch.where(self.is_lab, self.y, self.p)
        self.nbr_idx = t(nbr_idx, torch.long)       # [N, K] general neighbours, by decreasing sim
        self.nbr_sim = t(nbr_sim, torch.float32)
        self.lab_idx = t(lab_idx, torch.long)       # [N, Ka] nearest *labeled* mails (graph ids)
        self.tau = tau

    def free_votes(self, nodes, k, inj_sim=None, inj_vote=None, n_max=0):
        """Votes of the top-k neighbours after adding the first n injected mails, n = 0..n_max.
        -> votes [M, n_max+1, k] sorted by decreasing similarity, sims likewise."""
        S0, V0 = self.nbr_sim[nodes], self.votes[self.nbr_idx[nodes]]          # [M, K]
        M, N1 = len(nodes), n_max + 1
        S0 = S0.unsqueeze(1).expand(M, N1, -1)
        V0 = V0.unsqueeze(1).expand(M, N1, -1)
        if n_max > 0:
            C = inj_sim.shape[1]
            on = torch.arange(C, device=DEVICE)[None, None, :] < torch.arange(N1, device=DEVICE)[None, :, None]
            Si = torch.where(on, inj_sim.unsqueeze(1).expand(M, N1, C), torch.full((), -9.0, device=DEVICE))
            S = torch.cat([Si, S0], -1)   # injected first: they win ties against clean mails
            V = torch.cat([inj_vote.unsqueeze(1).expand(M, N1, C), V0], -1)
        else:
            S, V = S0, V0
        s, i = S.topk(k, dim=-1)
        return V.gather(-1, i), s

    def g(self, nodes, rule, k, inj_sim=None, inj_vote=None, n_max=0, **kw):
        P = {**DEFAULTS, **kw}
        nodes = torch.as_tensor(nodes, dtype=torch.long, device=DEVICE)
        N1 = n_max + 1
        if rule == "labeled":
            return self.y[self.lab_idx[nodes, :k]].mean(-1, keepdim=True).expand(-1, N1)
        if rule == "ours":
            variant = P["variant"]
            if variant == "cap_only":                   # no anchors: own score is the reference
                ref, kf = self.p[nodes], k
            else:
                a = min(P["a"], k)
                ref, kf = self.y[self.lab_idx[nodes, :a]].mean(-1), k - a
            c = 0.0 if (variant == "anchors_only" or kf == 0) else P["c"]
            ref = ref.unsqueeze(1).expand(-1, N1)
            if c == 0.0:
                return ref
            v, _ = self.free_votes(nodes, kf, inj_sim, inj_vote, n_max)
            return agg_ours(v, ref, c, P["delta"])
        v, _ = self.free_votes(nodes, k, inj_sim, inj_vote, n_max)
        if rule == "mean":
            return agg_mean(v)
        if rule == "trimmed":
            return agg_trimmed(v, P["beta"])
        if rule == "median":
            return agg_median(v)
        if rule == "softmedoid":
            return agg_softmedoid(v, P["T"])
        if rule == "prune":
            return agg_prune(v, P["keep"])
        raise ValueError(rule)

    def score(self, nodes, rule, lam, k, **kw):
        """-> s [M, n_max+1]; column n is the score after n injected mails."""
        nodes = torch.as_tensor(nodes, dtype=torch.long, device=DEVICE)
        g = self.g(nodes, rule, k, **kw)
        return (1 - lam) * self.p[nodes].unsqueeze(1) + lam * g

    def predict(self, nodes, rule, lam, k, **kw):
        return (self.score(nodes, rule, lam, k, **kw)[:, 0] >= self.tau).cpu().numpy().astype(int)


def n_star(s: torch.Tensor, tau: float):
    """s [M, n_max+1] spam scores of spam targets. -> (clean_ok [M] bool, nstar [M] float;
    inf = not flipped within n_max, nan = already misclassified without attack)."""
    s = s.detach().cpu().numpy()
    clean_ok = s[:, 0] >= tau
    below = s < tau
    first = np.where(below.any(1), below.argmax(1), np.inf).astype(float)
    first[~clean_ok] = np.nan
    return clean_ok, first
