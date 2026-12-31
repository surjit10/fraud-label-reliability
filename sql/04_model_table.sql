-- Step 4: one row per payment with the model inputs, the label and its time period.
-- Six equal-width periods of TransactionDT: 1-4 train, 5 validation, 6 test.
-- Left out: TransactionDT as an input (time index), V1-V339 (339 anonymous, highly redundant columns).
WITH bounds AS (SELECT MIN(TransactionDT) AS lo, MAX(TransactionDT) AS hi FROM txn)
SELECT TransactionID, TransactionDT, isFraud,
       LEAST({{n_periods}}, 1 + FLOOR({{n_periods}} * (TransactionDT - lo) / (hi - lo)))::INT AS period,
       TransactionAmt, ProductCD,
       COLUMNS('^(card[1-6]|addr[12]|dist[12])$'),
       P_emaildomain, R_emaildomain,
       COLUMNS('^[CDM][0-9]+$'),
       COLUMNS('^id_[0-9]+$'),
       DeviceType, DeviceInfo, has_identity::INT AS has_identity,
       past_txn_count, secs_since_last_txn, amt_to_past_avg
FROM txn JOIN features USING (TransactionID), bounds
ORDER BY TransactionDT, TransactionID;
