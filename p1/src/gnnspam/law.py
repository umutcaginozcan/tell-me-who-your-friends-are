"""The injection law: how many injected mails flip a decision.

Model. A spam target has clean score s0 under some rule. Its window of w voting neighbours has
mean vote vbar. The attacker's mails reach similarity `a` to the target and carry vote `va`
(their own transformer probability). r = number of clean window neighbours that are MORE similar
than `a` ("protected" neighbours). Each injected mail then displaces the least similar remaining
neighbour, so at most w - r slots can be taken, and

    s(n) = s0 - lam * drop_rule(n_eff),   n_eff = min(n, w - r),   d = vbar - va

    mean        drop = n_eff * d / k
    prune(q)    drop = n_eff * d / q                      (window = the q kept neighbours)
    trimmed(t)  drop = clamp(n_eff - t, 0, k - 2t) * d / (k - 2t)
    median      drop = 0 below k/2, d above k/2 (d/2 exactly at k/2 for even k)
    softmedoid  two-cluster closed form, see `_softmedoid_drop`
    ours        drop = c * n_eff * (vbar_F - clip(va)) / (k - a)
    labeled     drop = 0

n* = the smallest n with s(n) < tau, or infinity if s(w - r) >= tau.
For the mean rule this inverts to   n* = ceil( k (s0 - tau) / (lam d) )   if that is <= k - r.
"""
import math

import numpy as np

from .aggregators import DEFAULTS, trim_count


def _softmedoid_drop(n, k, vbar, va, T):
    if n <= 0:
        return 0.0
    if n >= k:
        return vbar - va
    d = abs(vbar - va)
    la, lo = -(k - n) * d / (k * T), -n * d / (k * T)       # log-weights of an injected / clean vote
    m = max(la, lo)
    wa, wo = n * math.exp(la - m), (k - n) * math.exp(lo - m)
    return vbar - (wa * va + wo * vbar) / (wa + wo)


def window(rule, k, **kw):
    P = {**DEFAULTS, **kw}
    if rule == "prune":
        return max(1, math.ceil(P["keep"] * k))
    if rule == "ours":
        return k if P["variant"] == "cap_only" else k - min(P["a"], k)
    if rule == "labeled":
        return 0
    return k


def drop(rule, n_eff, k, vbar, va, **kw):
    """Homogeneous-neighbourhood drop of the graph score after n_eff effective injections."""
    P = {**DEFAULTS, **kw}
    d = vbar - va
    if rule == "mean":
        return n_eff * d / k
    if rule == "prune":
        return n_eff * d / window(rule, k, **P)
    if rule == "trimmed":
        t = trim_count(k, P["beta"])
        return min(max(n_eff - t, 0), k - 2 * t) * d / (k - 2 * t)
    if rule == "median":
        if 2 * n_eff > k:
            return d
        return d / 2 if 2 * n_eff == k else 0.0
    if rule == "softmedoid":
        return _softmedoid_drop(n_eff, k, vbar, va, P["T"])
    if rule == "ours":
        w = window(rule, k, **P)
        if w == 0 or P["variant"] == "anchors_only":
            return 0.0
        return P["c"] * n_eff * d / w          # caller passes clipped vbar / va
    if rule == "labeled":
        return 0.0
    raise ValueError(rule)


def law_nstar(rule, s0, lam, tau, k, vbar, va, r, **kw):
    """Predicted n* for one target (inf = cannot be flipped by any number of injected mails)."""
    if s0 < tau:
        return float("nan")
    w = window(rule, k, **kw)
    reach = max(w - r, 0)
    if reach == 0 or vbar <= va:
        return float("inf")
    for n in range(1, reach + 1):
        if s0 - lam * drop(rule, n, k, vbar, va, **kw) < tau:
            return float(n)
    return float("inf")


def mean_closed_form(s0, lam, tau, k, vbar, va, r):
    """n* = ceil(k (s0 - tau) / (lam (vbar - va))) if within reach k - r."""
    if s0 < tau:
        return float("nan")
    if vbar <= va:
        return float("inf")
    n = math.floor(k * (s0 - tau) / (lam * (vbar - va))) + 1     # strict s(n) < tau
    return float(n) if n <= k - r else float("inf")


def compare(pred: np.ndarray, obs: np.ndarray) -> dict:
    """Agreement between predicted and observed n* (both may contain inf; nan rows dropped)."""
    ok = ~np.isnan(pred) & ~np.isnan(obs)
    pred, obs = pred[ok], obs[ok]
    fp, fo = np.isfinite(pred), np.isfinite(obs)
    both = fp & fo
    out = dict(n=int(ok.sum()), flippable_obs=float(fo.mean()) if ok.any() else np.nan,
               flippable_agree=float((fp == fo).mean()) if ok.any() else np.nan,
               n_both=int(both.sum()))
    if both.sum() > 0:
        e = pred[both] - obs[both]
        out.update(exact=float((e == 0).mean()), within1=float((np.abs(e) <= 1).mean()),
                   mae=float(np.abs(e).mean()), bias=float(e.mean()))
        if both.sum() > 2 and np.std(pred[both]) > 0 and np.std(obs[both]) > 0:
            from scipy.stats import spearmanr
            out["spearman"] = float(spearmanr(pred[both], obs[both]).statistic)
    return out


def eq1(rule, s0, lam, tau, k, vbar, va):
    """Count law exactly as in the progress report, Eq. 1: n(q) = q + ceil((k - 2q) kappa),
    kappa = (s0 - tau) / (lam (vbar - va)); q = 0 mean, t trimmed, (k - 1) // 2 median.
    No reach limit. nan for rules outside the family; inf where the clean votes are not above va."""
    q = {"mean": 0, "trimmed": trim_count(k, DEFAULTS["beta"]), "median": (k - 1) // 2}.get(rule)
    s0, vbar, va = (np.asarray(x, dtype=float) for x in (s0, vbar, va))
    if q is None:
        return np.full(s0.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        kappa = (s0 - tau) / (lam * (vbar - va))
    n = q + np.ceil((k - 2 * q) * kappa)
    n = np.where(vbar > va, n, np.inf)
    return np.where(s0 < tau, np.nan, n)
