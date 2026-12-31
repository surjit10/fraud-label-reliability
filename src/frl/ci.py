"""Step 7: 95% paired bootstrap confidence intervals on the test set.

Paired = every model is scored on the SAME resampled test rows, so the difference between two
models reflects the models, not luck in which rows were drawn. Seeded runs (missing labels,
released payments) are averaged over seeds inside each resample.

Speed trick: a bootstrap resample is just a count per test row (0, 1, 2, ...). Each model's scores
are sorted once, and every resample is scored from those counts with cumulative sums, which gives
the same PR-AUC and top-1% value as scikit-learn on the expanded resample, in a fraction of the time.
"""
import numpy as np
import pandas as pd

from frl.config import RESULTS, SEED, TOP_FRAC

B, CHUNK = 1000, 100
PRED = RESULTS / "predictions"


def weighted_metrics(scores, y, amount, w, frac=TOP_FRAC):
    """PR-AUC and share of fraud value caught in the top `frac`, for row counts w (shape: resamples x rows)."""
    order = np.argsort(-scores, kind="stable")                  # same tie order as metrics.top_mask
    s, y, amt, w = scores[order], y[order], amount[order], w[:, order]
    last = np.r_[np.diff(s) != 0, True]                           # one threshold per distinct score
    tp, fp = np.cumsum(w * y, 1)[:, last], np.cumsum(w * (1 - y), 1)[:, last]
    recall = tp / tp[:, -1:]
    precision = tp / np.maximum(tp + fp, 1e-12)
    ap = (np.diff(recall, axis=1, prepend=0) * precision).sum(1)
    # Alert budget: the first k resampled rows in risk order (a row drawn twice counts twice).
    k = np.ceil(frac * w.sum(1, keepdims=True))
    flagged = np.clip(k - (np.cumsum(w, 1) - w), 0, w)
    fraud_usd = amt * y
    value = (flagged * fraud_usd).sum(1) / (w * fraud_usd).sum(1)
    return {"pr_auc": ap, "value_top1": value, "value_top1_usd": (flagged * fraud_usd).sum(1)}


def bootstrap(preds, columns, b=B, seed=SEED, counts=None):
    """{column: {metric: array of b resampled values}}, every column scored on the same resamples.
    `counts` overrides the resamples (all ones = the real test set)."""
    y, amt = preds.isFraud.to_numpy(float), preds.TransactionAmt.to_numpy(float)
    rng, n = np.random.default_rng(seed), len(preds)
    counts = [counts] if counts is not None else [
        rng.multinomial(n, np.full(n, 1 / n), size=min(CHUNK, b - i)).astype(np.float32) for i in range(0, b, CHUNK)]
    out = {}
    for c in columns:
        parts = [weighted_metrics(preds[c].to_numpy(), y, amt, w) for w in counts]
        out[c] = {m: np.concatenate([p[m] for p in parts]) for m in parts[0]}
    return out


def interval(diff, observed=None):
    """Observed difference on the real test set (the bootstrap mean if not given) with its 95% percentile interval."""
    lo, hi = np.percentile(diff, [2.5, 97.5])
    delta = diff.mean() if observed is None else observed
    return {"delta": delta, "ci_low": lo, "ci_high": hi, "clear": bool(lo > 0 or hi < 0)}


def comparisons(dmg, fx):
    """(comparison, problem, level, fix, columns A, columns B): delta = mean(A) - mean(B) per resample."""
    clean = ["clean|-|0"]
    damaged, fixed = {}, {}
    for c in dmg.columns.drop(["TransactionID", "isFraud", "TransactionAmt", *clean]):
        damaged.setdefault(tuple(c.split("|")[:2]), []).append(c)
    for c in fx.columns.drop("TransactionID"):
        fixed.setdefault(tuple(c.split("|")[1:3]), []).append(c)
    for key, cols in damaged.items():
        yield "damage vs clean", *key, "-", cols, clean
    for key, cols in fixed.items():
        yield "fix vs damaged", *key, "", cols, damaged[key]
        yield "fix vs clean", *key, "", cols, clean


def main(b=B):
    dmg, fx = pd.read_parquet(PRED / "label_damage.parquet"), pd.read_parquet(PRED / "fixes.parquet")
    assert dmg.TransactionID.equals(fx.TransactionID), "damage and fix runs scored different test rows"
    preds = dmg.join(fx.drop(columns="TransactionID"))
    cols = [c for c in preds.columns if "|" in c]
    boot = bootstrap(preds, cols, b)
    obs = bootstrap(preds, cols, 1, counts=np.ones((1, len(preds)), np.float32))   # the real test set, unresampled
    fix_names = pd.read_csv(RESULTS / "fixes.csv").drop_duplicates(["scenario", "level"]).set_index(["scenario", "level"]).fix
    rows = []
    for comp, problem, level, fix, a, base in comparisons(dmg, fx):
        for m in ("pr_auc", "value_top1", "value_top1_usd"):
            delta = lambda r: np.mean([r[c][m] for c in a], 0) - np.mean([r[c][m] for c in base], 0)
            diff, observed = delta(boot), delta(obs)[0]
            rows.append({"comparison": comp, "problem": problem, "level": level,
                         "fix": fix or fix_names.get((problem, level), "-"), "metric": m, "n_runs": len(a), **interval(diff, observed)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "bootstrap_ci.csv", index=False)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
