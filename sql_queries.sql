-- PhonePe Fraud Detection — SQL Practice Queries
-- Load phonepe_transactions.csv into a table named `transactions`

-- 1. Fraud rate by transaction type
SELECT
    txn_type,
    COUNT(*) AS total_txns,
    SUM(is_fraud) AS fraud_txns,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY txn_type
ORDER BY fraud_rate_pct DESC;

-- 2. Fraud rate by hour of day (spot unusual-hour risk)
SELECT
    hour,
    COUNT(*) AS total_txns,
    SUM(is_fraud) AS fraud_txns,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY hour
ORDER BY hour;

-- 3. New device + new beneficiary combo risk (compounding risk factors)
SELECT
    is_new_device,
    is_new_beneficiary,
    COUNT(*) AS total_txns,
    SUM(is_fraud) AS fraud_txns,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY is_new_device, is_new_beneficiary
ORDER BY fraud_rate_pct DESC;

-- 4. How much fraud does the naive amount-threshold rule actually catch?
SELECT
    SUM(is_fraud) AS total_fraud,
    SUM(CASE WHEN is_flagged_by_rule = 1 THEN is_fraud ELSE 0 END) AS fraud_caught_by_rule,
    ROUND(100.0 * SUM(CASE WHEN is_flagged_by_rule = 1 THEN is_fraud ELSE 0 END) / SUM(is_fraud), 2) AS pct_fraud_caught
FROM transactions;

-- 5. KYC status vs fraud rate
SELECT
    kyc_verified,
    COUNT(*) AS total_txns,
    ROUND(100.0 * SUM(is_fraud) / COUNT(*), 4) AS fraud_rate_pct
FROM transactions
GROUP BY kyc_verified;

-- 6. Average transaction amount: fraud vs legit, by type
SELECT
    txn_type,
    is_fraud,
    ROUND(AVG(amount), 2) AS avg_amount,
    COUNT(*) AS n
FROM transactions
GROUP BY txn_type, is_fraud
ORDER BY txn_type, is_fraud;
