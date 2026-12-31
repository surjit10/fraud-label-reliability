-- Step 2 data-quality checks. Each "-- name:" block is one check, run by the notebook.

-- name: overview
SELECT COUNT(*)                                          AS payments,
       SUM(isFraud)::BIGINT                              AS fraud_payments,
       AVG(isFraud)                                      AS fraud_rate,
       SUM(TransactionAmt * isFraud)                     AS fraud_value_usd,
       SUM(TransactionAmt * isFraud) / SUM(TransactionAmt) AS fraud_value_share,
       (MAX(TransactionDT) - MIN(TransactionDT)) / 86400 AS days_covered
FROM txn;

-- name: row_counts
-- The join must keep exactly one row per payment, and every identity row should match a payment.
SELECT 'transactions' AS check_name, COUNT(*) AS n FROM transactions
UNION ALL SELECT 'identity',                     COUNT(*) FROM identity
UNION ALL SELECT 'txn (left join)',              COUNT(*) FROM txn
UNION ALL SELECT 'payments with identity',       COUNT(*) FROM txn WHERE has_identity
UNION ALL SELECT 'identity rows with no payment', COUNT(*) FROM identity ANTI JOIN transactions USING (TransactionID);

-- name: duplicates
-- Duplicate IDs would double-count payments; exact duplicate rows (ignoring the ID) hint at replays.
SELECT 'transactions' AS table_name, COUNT(*) - COUNT(DISTINCT TransactionID) AS duplicate_ids,
       COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT * EXCLUDE (TransactionID) FROM transactions)) AS duplicate_rows_ignoring_id
FROM transactions
UNION ALL
SELECT 'identity', COUNT(*) - COUNT(DISTINCT TransactionID),
       COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT * EXCLUDE (TransactionID) FROM identity))
FROM identity;

-- name: missing_values
-- Share of missing values per column, worst first.
SELECT column_name, 1 - non_null / (SELECT COUNT(*) FROM txn) AS missing_share
FROM (UNPIVOT (SELECT COUNT(COLUMNS(*)) FROM txn) ON COLUMNS(*) INTO NAME column_name VALUE non_null)
ORDER BY missing_share DESC, column_name;

-- name: missing_by_group
-- Columns come in families (C1..C14, V1..V339, id_01..id_38); the trailing number is stripped to group them.
SELECT regexp_replace(column_name, '\d+$', '') AS column_group,
       COUNT(*) AS columns, MIN(missing_share) AS min_missing,
       AVG(missing_share) AS avg_missing, MAX(missing_share) AS max_missing
FROM (SELECT column_name, 1 - non_null / (SELECT COUNT(*) FROM txn) AS missing_share
      FROM (UNPIVOT (SELECT COUNT(COLUMNS(*)) FROM txn) ON COLUMNS(*) INTO NAME column_name VALUE non_null))
GROUP BY ALL
ORDER BY avg_missing DESC, column_group;   -- tiebreak keeps the order identical across runs

-- name: fraud_by_week
-- Weeks counted from the first payment; the last week may be partial (see n).
SELECT (TransactionDT - (SELECT MIN(TransactionDT) FROM txn)) // 604800 AS week,
       COUNT(*) AS n, SUM(isFraud)::BIGINT AS fraud, AVG(isFraud) AS fraud_rate
FROM txn GROUP BY week ORDER BY week;

-- name: fraud_by_amount_band
WITH bands(lo, hi, amount_band) AS (VALUES
    (0, 25, '0-25'), (25, 50, '25-50'), (50, 100, '50-100'), (100, 250, '100-250'),
    (250, 500, '250-500'), (500, 1000, '500-1000'), (1000, 'infinity'::DOUBLE, '1000+'))
SELECT amount_band, COUNT(*) AS n, SUM(isFraud)::BIGINT AS fraud, AVG(isFraud) AS fraud_rate,
       SUM(TransactionAmt * isFraud) AS fraud_value_usd
FROM txn JOIN bands ON TransactionAmt >= lo AND TransactionAmt < hi
GROUP BY amount_band, lo ORDER BY lo;

-- name: fraud_by_card_type
-- card4 is the card network, card6 is debit or credit.
SELECT COALESCE(card4, 'missing') AS card_network, COALESCE(card6, 'missing') AS card_type,
       COUNT(*) AS n, SUM(isFraud)::BIGINT AS fraud, AVG(isFraud) AS fraud_rate
FROM txn GROUP BY ALL ORDER BY n DESC, card_network, card_type;

-- name: fraud_by_device
SELECT CASE WHEN NOT has_identity THEN 'no identity row' ELSE COALESCE(DeviceType, 'unknown') END AS device,
       COUNT(*) AS n, SUM(isFraud)::BIGINT AS fraud, AVG(isFraud) AS fraud_rate
FROM txn GROUP BY ALL ORDER BY n DESC, device;
