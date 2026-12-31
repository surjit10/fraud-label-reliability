"""Step 8: every figure quoted in the README and report, derived from results/ in one place.
Writes results/key_numbers.json; the Step 9 check confirms each number in the docs is found here."""
import json

import pandas as pd

from frl.config import RESULTS, TOP_FRAC


def main():
    base = pd.read_csv(RESULTS / "baseline.csv")
    dmg = pd.read_csv(RESULTS / "label_damage.csv")
    fx = pd.read_csv(RESULTS / "fixes.csv")
    ci = pd.read_csv(RESULTS / "bootstrap_ci.csv")
    feat = pd.read_csv(RESULTS / "feature_summary.csv").iloc[0]
    k = {}

    # Data and split
    k["payments"] = int(base[base.model == "hgb"].n.sum())
    k["fraud_rate"] = base[base.model == "hgb"].fraud.sum() / k["payments"]
    k["approx_cards"] = int(feat.approx_cards)
    k["share_first_payment_of_card"] = feat.share_first_payment_of_card
    for s in ("train", "validation", "test"):
        k[f"rows_{s}"] = int(base[(base.model == "hgb") & (base.split == s)].n.iloc[0])

    # Baseline (test period unless noted)
    for m in ("hgb", "logreg"):
        r = base[(base.model == m) & (base.split == "test")].iloc[0]
        k |= {f"{m}_test_{c}": r[c] for c in ("pr_auc", "recall_top1", "recall_ceiling", "value_top1", "value_top1_usd")}
    k["hgb_validation_pr_auc"] = base[(base.model == "hgb") & (base.split == "validation")].pr_auc.iloc[0]
    clean = dmg[dmg.scenario == "clean"].iloc[0]
    k["alerts_top1"] = int(-(-k["rows_test"] * TOP_FRAC // 1))
    k["test_fraud_usd_total"] = clean.value_top1_usd / clean.value_top1

    # Damage and fixes: seed means, with share of the clean value lost and share of the loss won back
    key = lambda p, l: f"{p}_{l.replace(' ', '').replace('%', 'pct')}"
    for (p, l), g in dmg[dmg.scenario != "clean"].groupby(["scenario", "level"]):
        n = key(p, l)
        k |= {f"damage_{n}_{c}": g[c].mean() for c in ("pr_auc", "d_pr_auc", "value_top1", "value_top1_usd", "d_value_top1_usd")}
        k[f"damage_{n}_usd_loss_share"] = -g.d_value_top1_usd.mean() / clean.value_top1_usd
    for (p, l), g in fx.groupby(["scenario", "level"]):
        n, d = key(p, l), dmg[(dmg.scenario == p) & (dmg.level == l)]
        k |= {f"fix_{n}_{c}": g[c].mean() for c in ("pr_auc", "value_top1_usd", "d_vs_damaged_pr_auc", "d_vs_damaged_value_top1_usd")}
        k[f"fix_{n}_pr_auc_recovered"] = g.d_vs_damaged_pr_auc.mean() / -d.d_pr_auc.mean()
        if d.d_value_top1_usd.mean() < 0:
            k[f"fix_{n}_usd_recovered"] = g.d_vs_damaged_value_top1_usd.mean() / -d.d_value_top1_usd.mean()

    # Confidence intervals
    for r in ci.itertuples():
        n = f"ci_{r.comparison.replace(' ', '_')}_{key(r.problem, r.level)}_{r.metric}"
        k |= {f"{n}_delta": r.delta, f"{n}_low": r.ci_low, f"{n}_high": r.ci_high, f"{n}_clear": bool(r.clear)}

    k = {name: (v.item() if hasattr(v, "item") else v) for name, v in k.items()}
    (RESULTS / "key_numbers.json").write_text(json.dumps(k, indent=1))
    print(f"{len(k)} key numbers -> results/key_numbers.json")
    return k


if __name__ == "__main__":
    main()
