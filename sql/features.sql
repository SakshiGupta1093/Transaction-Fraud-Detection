-- Phase 3: model feature table, built from the `transactions` table (Phase 1).
-- Run through `python -m src.features`, which also verifies the result.
--
-- Rules, each traced to a Phase 2 finding (reports/eda_findings.md):
--
--  1. Receiver history is computed over ALL transaction types, and only then
--     is the output restricted to TRANSFER and CASH_OUT, the only types that
--     contain fraud (section 2).
--  2. History uses strictly earlier STEPS (step < current step). Rows from the
--     same step are never used, whatever their position in the file, because
--     within-step file order is a simulator artifact (section 9).
--  3. No labels of past transactions are used (in a real system fraud labels
--     arrive days or weeks later).
--  4. Not features: the four balance columns (section 6), isFlaggedFraud
--     (section 7), hour of day (section 4), anything based on row order across
--     accounts (section 9), and per-step volume (section 3).
--     The balance columns and hour_of_day are carried in this table ONLY so
--     ablation experiments can add them back; src/features.py defines
--     which columns each feature set may use.
--  5. Receiver recency (steps since last received, count in the previous 24
--     steps) is also ablation-only: on low-volume days these shift sharply
--     for legit transactions too (reports/feature_profile.md, section 6), so
--     they partly encode "quiet period" rather than the receiver.
--
-- Sender history is deliberately absent: only ~0.15% of TRANSFER/CASH_OUT
-- rows have a sender seen before, at the same rate for fraud and legit
-- (section 8), so it would be a near-constant column.

CREATE OR REPLACE TABLE features AS
WITH dest_step AS (
    -- One row per (receiver, step): what that receiver got during that step.
    SELECT nameDest,
           step,
           count(*)    AS n,
           sum(amount) AS amount_sum,
           max(amount) AS amount_max
    FROM transactions
    GROUP BY nameDest, step
),
dest_history AS (
    -- RANGE frames over the integer `step`: "1 PRECEDING" ends the frame at
    -- step - 1, so every row of the current step is excluded (rule 2).
    SELECT nameDest,
           step,
           coalesce(sum(n) OVER all_earlier, 0)::BIGINT   AS dest_prior_txn_count,
           coalesce(sum(n) OVER prev_24_steps, 0)::BIGINT AS dest_txn_count_prev_24_steps,
           sum(amount_sum) OVER all_earlier       AS dest_prior_amount_sum,
           max(amount_max) OVER all_earlier       AS dest_prior_amount_max,
           max(step)       OVER all_earlier       AS dest_last_step
    FROM dest_step
    WINDOW all_earlier   AS (PARTITION BY nameDest ORDER BY step
                             RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
           prev_24_steps AS (PARTITION BY nameDest ORDER BY step
                             RANGE BETWEEN 24 PRECEDING AND 1 PRECEDING)
),
joined AS (
    SELECT t.*,
           h.dest_prior_txn_count,
           h.dest_txn_count_prev_24_steps,
           h.dest_prior_amount_sum / NULLIF(h.dest_prior_txn_count, 0) AS dest_prior_amount_mean,
           h.dest_prior_amount_max,
           h.dest_last_step
    FROM transactions AS t
    JOIN dest_history AS h USING (nameDest, step)
    WHERE t.type IN ('TRANSFER', 'CASH_OUT')   -- rule 1: filter AFTER history
)
SELECT
    -- Keys, label and split columns (never model inputs)
    txn_id,
    step,
    (step - 1) // 24 + 1                        AS day,
    type,
    isFraud,

    -- Feature set A
    (type = 'TRANSFER')::INTEGER                AS is_transfer,
    amount,
    ln(1 + amount)                              AS log_amount,
    (dest_prior_txn_count > 0)::INTEGER         AS dest_seen_before,
    dest_prior_txn_count,
    dest_prior_amount_mean,                                                 -- NULL: no history
    dest_prior_amount_max,                                                  -- NULL: no history
    amount / NULLIF(dest_prior_amount_mean, 0)  AS amount_to_dest_prior_mean, -- NULL: no history

    -- Ablation-only columns (NOT in feature set A)
    -- recency (rule 5)
    dest_txn_count_prev_24_steps,
    step - dest_last_step                       AS dest_steps_since_last,   -- NULL: no history
    -- hour of day and balances (rule 4)
    (step - 1) % 24                             AS hour_of_day,
    oldbalanceOrg,
    newbalanceOrig,
    oldbalanceDest,
    newbalanceDest
FROM joined
ORDER BY txn_id;
