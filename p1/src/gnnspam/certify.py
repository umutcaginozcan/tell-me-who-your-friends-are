"""Certificate of the anchored + capped rule.

g = (1 - c) * ref + c * mean(clip(v_free, ref - delta, ref + delta)),   v in [0, 1]

Injected unlabeled mails can only change the free votes. Whatever their number and content,
every clipped free vote stays in [max(0, ref - delta), min(1, ref + delta)], hence

    s_min = (1 - lam) p + lam [ (1 - c) ref + c max(0, ref - delta) ]
    s_max = (1 - lam) p + lam [ (1 - c) ref + c min(1, ref + delta) ]

A mail predicted spam with s_min >= tau, or predicted ham with s_max < tau, cannot be flipped.
`ref` (labels of the nearest labeled mails) and p (the mail's own text) are outside the
attacker's control in this threat model.
"""
import torch


def bounds(p, ref, lam, c, delta):
    lo = (1 - lam) * p + lam * ((1 - c) * ref + c * torch.clamp(ref - delta, min=0.0))
    hi = (1 - lam) * p + lam * ((1 - c) * ref + c * torch.clamp(ref + delta, max=1.0))
    return lo, hi


def certified(s_clean, p, ref, lam, c, delta, tau):
    """-> bool tensor: prediction is guaranteed against any number of injected mails."""
    lo, hi = bounds(p, ref, lam, c, delta)
    return torch.where(s_clean >= tau, lo >= tau, hi < tau)


def ours_ref(vg, nodes, k, a=5, variant="both", **_):
    """Reference vote and effective cap used by VoteGraph for the 'ours' rule."""
    nodes = torch.as_tensor(nodes, dtype=torch.long, device=vg.p.device)
    if variant == "cap_only":
        return vg.p[nodes]
    return vg.y[vg.lab_idx[nodes, :min(a, k)]].mean(-1)
