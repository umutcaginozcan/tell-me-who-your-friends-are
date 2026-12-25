"""Confidence intervals and classification metrics."""
import numpy as np
from scipy import stats


def mean_ci(x, level=0.95):
    """Mean and half-width of the t-interval over seeds."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan
    if len(x) == 1:
        return float(x[0]), np.nan
    h = stats.t.ppf(0.5 + level / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(h)


def fmt_ci(x, scale=100.0, digits=2):
    m, h = mean_ci(x)
    if np.isnan(m):
        return "n/a"
    return f"{m * scale:.{digits}f}" + ("" if np.isnan(h) else f" ± {h * scale:.{digits}f}")


def boot_ci(x, fn=np.median, n=2000, seed=0, level=0.95):
    """Percentile bootstrap interval of a statistic over targets."""
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    b = np.array([fn(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return float(fn(x)), float(np.quantile(b, (1 - level) / 2)), float(np.quantile(b, 0.5 + level / 2))


def clf_metrics(pred, y):
    pred, y = np.asarray(pred).astype(int), np.asarray(y).astype(int)
    tp, fp = ((pred == 1) & (y == 1)).sum(), ((pred == 1) & (y == 0)).sum()
    fn, tn = ((pred == 0) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(acc=float((pred == y).mean()), f1=float(2 * prec * rec / max(prec + rec, 1e-12)),
                spam_recall=float(rec), ham_fpr=float(fp / max(fp + tn, 1)))
