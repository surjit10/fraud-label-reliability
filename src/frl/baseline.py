"""Step 4: logistic regression vs gradient boosting on the time split. Settings are chosen on
validation (period 5) only; test (period 6) is scored once, for the chosen settings."""
import argparse
import json
import time
from itertools import product

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from frl.config import RESULTS
from frl.data import inputs, load, split
from frl.metrics import evaluate
from frl.models import make_model

GRID = {
    "logreg": [dict(alpha=a, class_weight=w) for a, w in product([10.0, 1.0, 0.1], [None, "balanced"])],  # alpha = 1/C
    "hgb": [dict(learning_rate=lr, max_leaf_nodes=leaves, max_iter=trees, min_samples_leaf=50, l2_regularization=1.0)
            for lr, leaves, trees in product([0.05, 0.1], [31, 127], [250, 500, 1000])],
}


def fit(name, params, train, cols):
    return make_model(name, *cols, **params).fit(train[sum(cols, [])], train.isFraud)


def score(model, d, cols):
    return evaluate(d.isFraud, model.predict_proba(d[sum(cols, [])])[:, 1], d.TransactionAmt)


def single_feature_check(val, num):
    """Leakage smoke test: how well does each numeric input rank fraud ON ITS OWN (either direction)?
    One feature scoring near-perfectly would point to a leak."""
    y = val.isFraud
    ap = {c: max(average_precision_score(y, x), average_precision_score(y, -x))
          for c in num for x in [val[c].fillna(val[c].median()).to_numpy()]}
    return pd.Series(ap, name="pr_auc_alone").sort_values(ascending=False).rename_axis("feature").reset_index()


def main(frac=None):
    df = load(frac)
    cols = list(inputs(df))
    train, val, test = split(df)
    print(f"train {len(train):,} · validation {len(val):,} · test {len(test):,} rows")

    grid, best = [], {}
    for name, configs in GRID.items():
        for params in configs:
            t0 = time.time()
            model = fit(name, params, train, cols)
            v = score(model, val, cols)
            grid.append({"model": name, "params": json.dumps(params), **v, "fit_seconds": round(time.time() - t0, 1)})
            print(f"{name:6} {json.dumps(params):110} val PR-AUC {v['pr_auc']:.4f}")
            if name not in best or v["pr_auc"] > best[name][1]:
                best[name] = (params, v["pr_auc"], model)

    # Only the chosen settings of each model ever see the test period.
    rows = [{"model": name, "params": json.dumps(params), "split": s, "n": len(d), "fraud": int(d.isFraud.sum()),
             **score(model, d, cols)}
            for name, (params, _, model) in best.items() for s, d in [("train", train), ("validation", val), ("test", test)]]
    baseline = pd.DataFrame(rows)
    winner = max(best, key=lambda k: best[k][1])
    leak = single_feature_check(val, cols[1])
    print(baseline.round(4).to_string(index=False), f"\nchosen on validation PR-AUC: {winner}")
    print("strongest single features on validation:\n", leak.head(5).round(4).to_string(index=False))

    if frac:
        print(f"(sample run, frac={frac}: nothing written)")
        return
    pd.DataFrame(grid).to_csv(RESULTS / "baseline_grid.csv", index=False)
    baseline.to_csv(RESULTS / "baseline.csv", index=False)
    leak.to_csv(RESULTS / "leakage_check.csv", index=False)
    (RESULTS / "best_model.json").write_text(json.dumps(
        {"model": winner, "params": best[winner][0], "chosen_by": "validation PR-AUC (period 5)",
         "validation_pr_auc": best[winner][1]}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=float, help="random share of rows for a quick dry run (writes nothing)")
    main(ap.parse_args().sample)
