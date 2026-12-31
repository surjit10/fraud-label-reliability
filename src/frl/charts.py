"""Step 7 charts, drawn from results/bootstrap_ci.csv only.
Bars are the mean change; whiskers are the 95% paired-bootstrap interval. Hatched, pale bars are
differences that are not statistically clear (the interval crosses zero)."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import Patch

from frl.config import FIGURES, RESULTS
from frl.plots import MUTED, PALETTE, style

COLOR = {"late": PALETTE[0], "missing": PALETTE[1], "blocked": PALETTE[2]}   # fixed order, never by rank
ORDER = ["late", "missing", "blocked"]


def bars(ax, d, scale=1.0, unit=""):
    d = d.iloc[::-1].reset_index(drop=True)                 # first row at the top
    for i, r in d.iterrows():
        ax.barh(i, r.delta * scale, color=COLOR[r.problem], height=0.65, alpha=1 if r.clear else 0.35,
                hatch=None if r.clear else "///", edgecolor="white", linewidth=0)
        ax.errorbar(r.delta * scale, i, xerr=[[(r.delta - r.ci_low) * scale], [(r.ci_high - r.delta) * scale]],
                    color=MUTED, capsize=2, lw=1)
    ax.set_yticks(range(len(d)), [f"{p.capitalize()} · {lvl}" for p, lvl in zip(d.problem, d.level)])
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+,.0f}{unit}" if unit else f"{v:+.2f}")


def legend(fig):
    fig.legend(handles=[Patch(color=PALETTE[0], label="Clear (95% CI excludes 0)"),
                        Patch(facecolor=PALETTE[0], alpha=0.35, hatch="///", edgecolor="white", label="Not clear")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))


def ordered(ci, comparison, metric):
    d = ci[(ci.comparison == comparison) & (ci.metric == metric)].copy()
    d["k"] = d.problem.map(ORDER.index)
    d["n"] = d.level.str.extract(r"([\d.]+)")[0].astype(float)
    return d.sort_values(["k", "n"])


def main(ci=None):
    ci = pd.read_csv(RESULTS / "bootstrap_ci.csv") if ci is None else ci
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    bars(a1, ordered(ci, "damage vs clean", "pr_auc"))
    a1.set_title("Change in PR-AUC vs clean labels")
    bars(a2, ordered(ci, "damage vs clean", "value_top1"), 100, " pp")
    a2.set_title("Change in fraud value caught, top 1% (pp)")
    fig.suptitle("Damage by label problem (test period, training labels damaged)", x=0.01, ha="left", fontsize=12)
    legend(fig)
    fig.tight_layout()
    fig.savefig(FIGURES / "damage_by_problem.png")

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    d = ordered(ci, "fix vs damaged", "value_top1_usd")
    bars(ax, d.assign(level=d.level + " → " + d.fix), unit="")
    ax.xaxis.set_major_formatter(lambda v, _: f"{'+' if v > 0 else '-' if v < 0 else ''}${abs(v) / 1000:,.0f}k")
    ax.set_title("Fraud $ caught in top 1%: fix minus damaged model (test period)")
    legend(fig)
    fig.tight_layout()
    fig.savefig(FIGURES / "value_recovered_by_fix.png")
    print("saved", *sorted(p.name for p in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()
