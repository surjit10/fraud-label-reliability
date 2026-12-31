# Fraud model: what imperfect fraud labels cost us, and what to fix first

**For:** Risk manager · **Scope:** card-payment fraud model, review budget of 1% of payments · **Data:** IEEE-CIS (590,540 payments)

## Bottom line

1. **Late fraud labels are the expensive problem.** If chargebacks take 60 days to arrive, the model catches **$18,504 less fraud per month (−26.9%)** with the same review team (95% CI: −$26,716 to −$12,209).
2. **One free fix recovers a large part of the loss:** train only on payments whose labels have settled (drop the newest 60 days). It wins back **75% of the lost model quality** and **$8,305 per month** (95% CI: +$3,044 to +$14,235).
3. **Missing labels and blocked payments did not cost us money** at this budget. Do not spend on them first. Class reweighting, the usual fix for missing labels, **made the model worse**.

## What we measured

We retrained the current model on damaged training labels and scored it on one month of **true** outcomes (the test month: 87,370 payments, $465,587 of fraud, 874 alerts at the 1% budget). The clean model catches **$68,804** of that fraud (14.8%), with PR-AUC **0.510**.

| Label problem (simulated) | PR-AUC (clean 0.510) | Fraud $ caught per month (clean $68,804) | Clear? |
|---|---|---|---|
| Late: 15 / 30 / 60 days | 0.384 / 0.365 / 0.271 | −$9,832 / −$13,306 / −$18,504 | $: no / yes / yes |
| Missing: 5% / 15% / 30% of fraud | 0.496 / 0.481 / 0.460 | +$4,932 / +$5,901 / +$3,717 | no $ loss |
| Blocked: riskiest 1% / 2% | 0.497 / 0.493 | +$10,307 / +$8,283 | no $ loss |

*Clear = the 95% interval excludes zero. PR-AUC drops are clear for every problem.*

| Fix | Result vs the damaged model |
|---|---|
| **Late → drop the newest N days** | **Works.** PR-AUC +0.109 / +0.105 / +0.180; fraud $ +$4,786 / +$4,802 / +$8,305 (clear at 30 and 60 days) |
| Missing → reweight classes | **Fails.** PR-AUC −0.012 / −0.006 / −0.010 (clear), no clear $ change |
| Blocked → let 5% through, weight 20 | **No money gain.** PR-AUC +0.006 / +0.004; fraud $ −$6,268 / −$5,873 |

## Recommendation

1. **Set the training window to end where labels settle.** Measure our chargeback lag, then exclude that many recent days when retraining. This costs nothing but a config change.
2. **Track label lag as a model-health metric.** The loss grows with the delay (−$9,832 at 15 days, −$18,504 at 60 days), so an increase in lag is an early warning.
3. **Do not adopt class reweighting** for unreported fraud. Revisit missing and blocked labels only with a larger study (more months, repeated retraining).

## Limits

- **Simulated:** the dataset's labels are complete, so late, missing and blocked labels were simulated. The figures show size and direction, not our exact losses.
- **Approximate card ID** (card fields plus billing address) is used for the card-history features.
- **One test month** and one model setting. Dollar results at a 1% budget swing with a few large frauds. Intervals cover test-sample noise, not retraining noise, which is why the dollar *gains* from missing and blocked labels should not be read as a benefit.
