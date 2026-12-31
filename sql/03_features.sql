-- Step 3: card-history features built only from STRICTLY EARLIER payments of the same card.
-- The fraud label is never used, so these are exactly what a live system knows at decision time.
--
-- card_id is APPROXIMATE: card1|card2|card3|card5|addr1. Two real cards can share it, and one
-- card that changes billing address splits into two IDs. Missing parts become 'NA'.
CREATE OR REPLACE TABLE features AS
WITH cards AS (
    SELECT TransactionID, TransactionDT, TransactionAmt,
           concat_ws('|', COALESCE(card1::BIGINT::VARCHAR, 'NA'), COALESCE(card2::BIGINT::VARCHAR, 'NA'),
                          COALESCE(card3::BIGINT::VARCHAR, 'NA'), COALESCE(card5::BIGINT::VARCHAR, 'NA'),
                          COALESCE(addr1::BIGINT::VARCHAR, 'NA')) AS card_id
    FROM txn
)
SELECT TransactionID, card_id,
       COUNT(*) OVER past                                   AS past_txn_count,       -- 0 for a card's first payment
       TransactionDT - MAX(TransactionDT) OVER past         AS secs_since_last_txn,  -- NULL when there is no past
       TransactionAmt / AVG(TransactionAmt) OVER past       AS amt_to_past_avg       -- NULL when there is no past
FROM cards
-- RANGE ... 1 PRECEDING on integer seconds = only payments at least one second earlier.
-- Payments in the same second are excluded whatever their row order (ROWS would leak them).
WINDOW past AS (PARTITION BY card_id ORDER BY TransactionDT
                RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING);
