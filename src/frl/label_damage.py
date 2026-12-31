"""Train the chosen baseline model on damaged training labels and score it on the TRUE test labels.

Runs can be split into parts (run in parallel on Kaggle), then merged:
    python -m frl.label_damage --part all --sample 0.1                    # quick check on a 10% sample
    python -m frl.label_damage --part a --only clean late                 # all data, a subset of scenarios
    python -m frl.label_damage --part b --only missing --seeds 0 1
    python -m frl.label_damage --merge     # parts -> results/label_damage.csv (+ _sample10.csv)
"""
import argparse

import numpy as np
import pandas as pd

from frl import damage
from frl.config import BLOCK_FRACS, LATE_DAYS, MISSING_FRACS, RESULTS, SEEDS
from frl.data import inputs, load, split
from frl.metrics import evaluate
from frl.models import best_model, fit, predict

PARTS, PRED = RESULTS / "parts", RESULTS / "predictions"
SCENARIOS = ("clean", "late", "missing", "blocked")

METRICS = ["pr_auc", "recall_top1", "value_top1", "value_top1_usd"]


def run(train, test, cols, model, y, keep, weight=None):
    """Fit on the kept rows with the given labels (and weights); return what it learned from, and test scores."""
    m = fit(*model, train[keep], cols, y=y[keep], weight=None if weight is None else weight[keep])
    info = {"n_train": int(keep.sum()), "train_fraud_labels": int(y[keep].sum()),
            "labels_hidden": int((train.isFraud[keep] != y[keep]).sum()), "rows_removed": int((~keep).sum())}
    return info, predict(m, test, cols)


def scenarios(train, cols, model, only=SCENARIOS, seeds=SEEDS):
    """Damaged training sets: (scenario, level, seed, labels, kept rows)."""
    if "clean" in only:
        yield "clean", "-", 0, *(train.isFraud.copy(), np.ones(len(train), bool))
    if "late" in only:
        for d in LATE_DAYS:
            yield "late", f"{d} days", 0, *damage.late(train, d)
    if "missing" in only:
        for f in MISSING_FRACS:
            for s in seeds:
                yield "missing", f"{f:.0%}", s, *damage.missing(train, f, s)
    if "blocked" in only:
        # The blocking model only knows period 1, like an old model in production.
        first = predict(fit(*model, train[train.period == 1], cols), train, cols)
        for f in BLOCK_FRACS:
            yield "blocked", f"top {f:.0%}", 0, *damage.blocked(train, first, f)


def main(part, frac=None, only=SCENARIOS, seeds=SEEDS):
    df = load(frac)
    cols = list(inputs(df))
    train, _, test = split(df)
    model = best_model()
    print(f"model {model[0]} {model[1]} · train {len(train):,} · test {len(test):,}")

    rows, preds = [], {"TransactionID": test.TransactionID.to_numpy(), "isFraud": test.isFraud.to_numpy(),
                       "TransactionAmt": test.TransactionAmt.to_numpy()}
    for scenario, level, seed, y, keep in scenarios(train, cols, model, only, seeds):
        info, scores = run(train, test, cols, model, y, keep)
        r = {"scenario": scenario, "level": level, "seed": seed, **info,
             **evaluate(test.isFraud, scores, test.TransactionAmt)}
        rows.append(r)
        preds[f"{scenario}|{level}|{seed}"] = scores.astype(np.float32)
        print(f"{scenario:8} {level:8} seed {seed}  PR-AUC {r['pr_auc']:.4f}  value caught {r['value_top1']:.3f}", flush=True)

    tag = f"_{'sample' + str(round(frac * 100)) if frac else 'full'}_{part}"
    PARTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).assign(sample_frac=frac or 1.0).to_csv(PARTS / f"label_damage{tag}.csv", index=False)
    pd.DataFrame(preds).to_parquet(PARTS / f"label_damage{tag}.parquet")


def suffix(frac):
    return f"_sample{round(frac * 100)}" if frac and frac < 1 else ""


def sort_key(col):
    """Scenarios in story order, levels by their number (5% before 15%)."""
    if col.name == "scenario":
        return col.map({s: i for i, s in enumerate(SCENARIOS)})
    return col.astype(str).str.extract(r"([\d.]+)")[0].astype(float).fillna(-1) if col.name == "level" else col


def merge():
    """Combine parts into one table per sample size, with each run's change vs the clean model."""
    parts = pd.concat(pd.read_csv(f) for f in sorted(PARTS.glob("label_damage*.csv")))
    PRED.mkdir(exist_ok=True)
    for frac, out in parts.groupby("sample_frac"):
        tag, part_tag = suffix(frac), suffix(frac) or "_full"
        clean = out.loc[out.scenario == "clean", METRICS].iloc[0]
        out = out.sort_values(["scenario", "level", "seed"], key=sort_key, ignore_index=True)
        out = out.join(out[METRICS].sub(clean).add_prefix("d_"))     # change vs the clean model
        out.to_csv(RESULTS / f"label_damage{tag}.csv", index=False)
        preds = [pd.read_parquet(f) for f in sorted(PARTS.glob(f"label_damage{part_tag}_*.parquet"))]
        assert all(p.TransactionID.equals(preds[0].TransactionID) for p in preds), "parts scored different test rows"
        merged = preds[0].join([p.drop(columns=["TransactionID", "isFraud", "TransactionAmt"]) for p in preds[1:]])
        merged.to_parquet(PRED / f"label_damage{tag}.parquet")
        print(f"sample_frac={frac}: {len(out)} runs")
        print(out.groupby(["scenario", "level"], sort=False)[["pr_auc", "d_pr_auc", "value_top1", "d_value_top1"]].mean().round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default="all", help="name of this part (used in the output file name)")
    ap.add_argument("--sample", type=float, help="random share of rows for a quick check")
    ap.add_argument("--only", nargs="+", choices=SCENARIOS, default=SCENARIOS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS, help="seeds for the missing-label runs")
    ap.add_argument("--merge", action="store_true", help="combine finished parts instead of training")
    a = ap.parse_args()
    merge() if a.merge else main(a.part, a.sample, a.only, a.seeds)
