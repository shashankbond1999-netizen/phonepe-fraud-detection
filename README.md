# PhonePe Fraud Detection

**Project type:** Imbalanced binary classification (fraud detection)
**Tools:** Python (pandas, scikit-learn, matplotlib), SQL
**Skills demonstrated:** handling class imbalance, precision-recall optimization, threshold selection, business-rule benchmarking, SQL

## 1. Business Problem

UPI/mobile-payment fraud is rare (well under 1% of transactions) but costly,
and typically follows an account-takeover pattern: a fraudster gains access,
transfers most or all of the balance to an unfamiliar beneficiary, then
cashes out quickly through a mule account. This project builds a model that
flags high-risk transactions in real time, and — just as importantly —
**quantifies how much better that model is than the simple amount-threshold
rule** many fraud teams start with.

Key questions:
- Can a model catch meaningfully more fraud than a naive "flag if amount >
  Rs. X" rule, at a workable false-positive rate?
- What actually drives fraud risk — is it transaction size, or something else?
- What's the right operating threshold given the classic fraud-ops tradeoff
  (missed fraud is a direct loss; false positives annoy legitimate customers)?

## 2. Dataset

`phonepe_transactions.csv` — 120,000 synthetic UPI transactions across 5
types (P2P Transfer, P2M Payment, Bill Payment, Recharge, Cash Out), with a
realistic **0.65% fraud rate**.

**Synthetic by design, modeled on the structure of PaySim** (the widely-used
mobile-money fraud research dataset). Fraud is injected via a causal risk
model — new device + new beneficiary + odd hour + large fraction of balance
drained + unverified KYC — mirroring how real account-takeover fraud
actually presents, rather than being random noise.

**Real-data alternative:** the original ["PaySim" dataset](https://www.kaggle.com/datasets/ealaxi/paysim1)
on Kaggle (6M+ real-structure mobile-money transactions) or
["Credit Card Fraud Detection"](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
for a card-not-present angle instead of UPI.

Columns: `transaction_id, txn_type, hour, amount, sender_old_balance,
sender_new_balance, kyc_verified, is_new_device, is_new_beneficiary,
sender_txn_count_24h, is_flagged_by_rule, is_fraud`

## 3. Methodology

1. **Feature engineering** — added `balance_drain_pct` (fraction of the
   sender's balance moved out), the single most powerful fraud signal in
   real mobile-money fraud research.
2. **Model** — Random Forest Classifier with `class_weight="balanced_subsample"`
   to handle the severe class imbalance (0.65% positive rate).
3. **Threshold selection from the Precision-Recall curve** — rather than the
   default 0.5 cutoff (which is meaningless for imbalanced problems), the
   threshold is chosen to hit ≥80% recall at the best available precision —
   the tradeoff a real fraud team would actually choose.
4. **Business-rule benchmark** — compared directly against a naive rule
   ("flag P2P transfers over Rs. 150,000"), the kind of simple heuristic
   fraud teams often deploy before investing in ML.

## 4. Results

- **ROC-AUC: 0.991, PR-AUC (Average Precision): 0.378**
- **At an 80%+ recall operating point: the model catches 157 of 195 fraud
  transactions in the test set (81% recall) at 24% precision.**
- **The naive amount-threshold rule catches 0 of 195** — because fraud in
  this dataset (and in reality) doesn't correlate with absolute transaction
  size, it correlates with *what fraction of the balance was drained*. This
  is the single most important business finding: **a rule based on amount
  alone is not just weak, it's blind to this fraud pattern entirely.**
- **Dominant feature: `balance_drain_pct` (49% of importance)**, followed by
  `sender_new_balance` and `amount` — confirming the drain-percentage signal
  matters far more than the raw transaction size.
- KYC-unverified accounts and new-device + new-beneficiary combinations show
  materially higher fraud rates (see `sql_queries.sql` #3 and #5) — both
  actionable, explainable risk factors for a real fraud policy.

## 5. Files

| File | Purpose |
|---|---|
| `generate_data.py` | Synthetic transaction data generator (PaySim-inspired) |
| `phonepe_transactions.csv` | Raw transaction data |
| `model.py` | Trains classifier, picks threshold from PR curve, benchmarks vs. naive rule (run this) |
| `phonepe_scored_transactions.csv` | Test-set transactions with fraud probability — **import into Power BI** |
| `feature_importance.csv` | Feature importance ranking |
| `pr_curve_data.csv` | Precision/recall/threshold data for the PR curve |
| `charts.py` | Generates the 4 PNG charts |
| `chart_precision_recall_curve.png` | Precision-recall curve |
| `chart_feature_importance.png` | Top model features |
| `chart_model_vs_rule.png` | Fraud caught: ML model vs. naive rule |
| `chart_balance_drain_distribution.png` | Balance drain % — fraud vs. legit |
| `sql_queries.sql` | 6 SQL practice queries (fraud rate by type/hour, rule effectiveness) |

## 6. How to build the Power BI dashboard

1. Import `phonepe_scored_transactions.csv`.
2. Suggested visuals:
   - KPI cards: Total Fraud Flagged, Fraud Caught vs. Rule Baseline, Recall %
   - Bar: Fraud rate by `txn_type`
   - Table: Top `fraud_probability` transactions still needing review
   - Scatter: `balance_drain_pct` vs `fraud_probability`, colored by `is_fraud`
3. Suggested DAX measures:
   ```
   Total Fraud Caught = CALCULATE(COUNTROWS(phonepe_scored_transactions), phonepe_scored_transactions[predicted_fraud] = 1, phonepe_scored_transactions[is_fraud] = 1)
   Recall % = DIVIDE([Total Fraud Caught], CALCULATE(COUNTROWS(phonepe_scored_transactions), phonepe_scored_transactions[is_fraud] = 1))
   ```

## 7. How to run

```bash
pip install pandas numpy scikit-learn matplotlib
python3 generate_data.py   # creates phonepe_transactions.csv
python3 model.py           # trains model, creates phonepe_scored_transactions.csv
python3 charts.py          # creates 4 PNG charts
```
