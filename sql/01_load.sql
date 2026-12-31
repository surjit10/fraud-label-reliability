-- Step 2: raw tables straight from the CSVs, then one row per payment with identity attached.
-- sample_size = -1 scans the whole file to infer types, so sparse columns are not mistyped.
CREATE OR REPLACE TABLE transactions AS
SELECT * FROM read_csv('{{data}}/train_transaction.csv', header = true, sample_size = -1);

CREATE OR REPLACE TABLE identity AS
SELECT * FROM read_csv('{{data}}/train_identity.csv', header = true, sample_size = -1);

-- LEFT JOIN: only some payments have identity data, and no payment may be dropped.
-- has_identity keeps "no identity row" apart from "identity row with a blank field".
CREATE OR REPLACE TABLE txn AS
SELECT t.*, i.* EXCLUDE (TransactionID), i.TransactionID IS NOT NULL AS has_identity
FROM transactions t
LEFT JOIN identity i USING (TransactionID);
