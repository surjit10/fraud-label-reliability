"""Apply each fix to its damaged training set, score on the TRUE test labels, and compare
with the damaged model (frl.label_damage) and the clean baseline. Failed fixes are reported too.

    python -m frl.run_fixes --part a --only late          # parts run in parallel on Kaggle
    python -m frl.run_fixes --merge                       # parts + label_damage.csv -> results/fixes.csv
"""
import argparse

import numpy as np
import pandas as pd

from frl import damage, fixes
from frl.config import BLOCK_FRACS, LATE_DAYS, MISSING_FRACS, RESULTS, SEEDS
from frl.data import inputs, load, split
from frl.label_damage import METRICS, PARTS, PRED, run, sort_key
from frl.metrics import evaluate
from frl.models import best_model, fit, predict

PROBLEMS = ("late", "missing", "blocked")


def fixed_sets(train, cols, model, only=PROBLEMS, seeds=SEEDS):
    """(problem, level, seed, fix, labels, kept rows, weights) for every fix."""
    if "late" in only:
        for d in LATE_DAYS:
            yield "late", f"{d} days", 0, f"drop newest {d} days", *fixes.drop_recent(train, d)
    if "missing" in only:
        for f in MISSING_FRACS:
            for s in seeds:
                y, keep = damage.missing(train, f, s)
                yield "missing", f"{f:.0%}", s, "reweight classes", y, keep, fixes.reweight(y)
    if "blocked" in only:
        first = predict(fit(*model, train[train.period == 1], cols), train, cols)
        for f in BLOCK_FRACS:
            for s in seeds:
                yield "blocked", f"top {f:.0%}", s, "release 5%, weight 20", *fixes.release(train, first, f, s)


def main(part, only=PROBLEMS, seeds=SEEDS):
    df = load()
    cols = list(inputs(df))
    train, _, test = split(df)
    model = best_model()
    rows, preds = [], {"TransactionID": test.TransactionID.to_numpy()}
    for problem, level, seed, fix, y, keep, w in fixed_sets(train, cols, model, only, seeds):
        info, scores = run(train, test, cols, model, y, keep, w)
        r = {"scenario": problem, "level": level, "seed": seed, "fix": fix, **info,
             **evaluate(test.isFraud, scores, test.TransactionAmt)}
        rows.append(r)
        preds[f"fix|{problem}|{level}|{seed}"] = scores.astype(np.float32)
        print(f"{problem:8} {level:8} seed {seed} {fix:24} PR-AUC {r['pr_auc']:.4f}  value caught {r['value_top1']:.3f}", flush=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"fixes_full_{part}.csv", index=False)
    pd.DataFrame(preds).to_parquet(PARTS / f"fixes_full_{part}.parquet")


def merge():
    """Each fix next to its damaged run (same problem, level and seed) and the clean baseline.
    recovered_* = share of the damage the fix won back (1 = fully back to clean, < 0 = made it worse;
    blank when the damaged model was not worse than clean)."""
    fx = pd.concat(pd.read_csv(f) for f in sorted(PARTS.glob("fixes_full_*.csv")))
    dmg = pd.read_csv(RESULTS / "label_damage.csv")
    clean = dmg.loc[dmg.scenario == "clean", METRICS].iloc[0]
    # Blocking has no randomness, so its single damaged run is the comparison for every release seed.
    damaged = dmg[dmg.scenario != "clean"].set_index(["scenario", "level", "seed"])[METRICS]
    fx = fx.sort_values(["scenario", "level", "seed"], key=sort_key, ignore_index=True)
    base = damaged.loc[pd.MultiIndex.from_frame(fx[["scenario", "level"]].assign(
        seed=np.where(fx.scenario == "blocked", 0, fx.seed)))].reset_index(drop=True)
    out = fx.join(base.add_prefix("damaged_"))
    for m in METRICS:
        out[f"d_vs_damaged_{m}"] = out[m] - out[f"damaged_{m}"]
        out[f"d_vs_clean_{m}"] = out[m] - clean[m]
    for m in ("pr_auc", "value_top1"):
        loss = clean[m] - out[f"damaged_{m}"]
        # Only meaningful when the damage actually lost something; otherwise there is nothing to win back.
        out[f"recovered_{m}"] = (out[f"d_vs_damaged_{m}"] / loss).where(loss > 0)
    out.to_csv(RESULTS / "fixes.csv", index=False)
    preds = [pd.read_parquet(f) for f in sorted(PARTS.glob("fixes_full_*.parquet"))]
    assert all(p.TransactionID.equals(preds[0].TransactionID) for p in preds), "parts scored different test rows"
    PRED.mkdir(exist_ok=True)
    preds[0].join([p.drop(columns="TransactionID") for p in preds[1:]]).to_parquet(PRED / "fixes.parquet")
    print(out.groupby(["scenario", "level", "fix"], sort=False)[
        ["damaged_pr_auc", "pr_auc", "recovered_pr_auc", "damaged_value_top1", "value_top1", "recovered_value_top1"]].mean().round(3))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all")
    ap.add_argument("--only", nargs="+", choices=PROBLEMS, default=PROBLEMS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--merge", action="store_true", help="combine finished parts with label_damage.csv")
    a = ap.parse_args()
    merge() if a.merge else main(a.part, a.only, a.seeds)
