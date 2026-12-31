-- Step 3 sanity summary of the card-history features (saved to results/feature_summary.csv).
-- card_id parts are digits, so 'NA' can only come from a missing part.
SELECT COUNT(*)                                     AS payments,
       COUNT(DISTINCT card_id)                      AS approx_cards,
       AVG((past_txn_count = 0)::INT)               AS share_first_payment_of_card,
       AVG((card_id LIKE '%NA%')::INT)              AS share_card_id_with_missing_part,
       MEDIAN(past_txn_count)                       AS median_past_txn_count,
       MEDIAN(secs_since_last_txn) / 3600           AS median_hours_since_last_txn,
       MEDIAN(amt_to_past_avg)                      AS median_amt_to_past_avg
FROM features;
