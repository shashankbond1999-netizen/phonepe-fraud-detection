"""
PhonePe Fraud Detection - Synthetic Transaction Data Generator
-------------------------------------------------------------------
Generates a UPI/mobile-payment transaction dataset in the style of PhonePe,
inspired by the structure of the well-known PaySim mobile-money fraud
dataset, with realistic class imbalance (~0.6% fraud) and causal fraud
patterns: account-takeover transfers that drain most of the sender's
balance to a new/unusual beneficiary, often from a new device, followed by
rapid cash-out (mule pattern).

Why synthetic? PhonePe doesn't publish real transaction data (and never
would, for obvious privacy/security reasons). This mirrors PaySim's proven
design (github/Kaggle: "Synthetic Financial Datasets For Fraud Detection",
ntnu-testimon/paysim1) adapted to UPI-style transaction types, so the fraud
signal is realistic and explainable rather than arbitrary.

Real-data alternative: the actual PaySim dataset on Kaggle
(ntnu-testimon/paysim1) if you want the original mobile-money version, or
"Credit Card Fraud Detection" (mlg-ulb/creditcardfraud) for a card-not-present
fraud angle instead of UPI.
"""
import numpy as np
import pandas as pd

np.random.seed(99)

N = 120_000
TXN_TYPES = ["P2P_TRANSFER", "P2M_PAYMENT", "BILL_PAYMENT", "RECHARGE", "CASH_OUT"]
TXN_WEIGHTS = [0.35, 0.30, 0.15, 0.12, 0.08]

records = []
for i in range(N):
    txn_type = np.random.choice(TXN_TYPES, p=TXN_WEIGHTS)
    hourly_weights = np.array([
        0.5,0.3,0.2,0.15,0.15,0.2,0.5,1.0,2.0,3.0,3.5,4.0,
        4.5,4.0,3.5,3.5,4.0,4.5,5.0,5.5,5.0,4.0,2.5,1.5
    ])
    hour = int(np.random.choice(range(24), p=hourly_weights / hourly_weights.sum()))

    kyc_verified = np.random.choice([1, 0], p=[0.93, 0.07])
    is_new_device = np.random.choice([1, 0], p=[0.06, 0.94])
    is_new_beneficiary = np.random.choice([1, 0], p=[0.20, 0.80]) if txn_type in ("P2P_TRANSFER", "P2M_PAYMENT") else 0
    sender_txn_count_24h = np.random.poisson(3)

    # Typical amount by type
    if txn_type == "P2P_TRANSFER":
        amount = np.random.lognormal(mean=6.5, sigma=1.2)
    elif txn_type == "P2M_PAYMENT":
        amount = np.random.lognormal(mean=5.8, sigma=1.0)
    elif txn_type == "BILL_PAYMENT":
        amount = np.random.lognormal(mean=6.0, sigma=0.6)
    elif txn_type == "RECHARGE":
        amount = np.random.lognormal(mean=4.5, sigma=0.5)
    else:  # CASH_OUT
        amount = np.random.lognormal(mean=7.0, sigma=1.0)
    amount = round(min(amount, 200000), 2)

    sender_old_balance = round(max(amount, np.random.lognormal(mean=8.0, sigma=1.3)), 2)
    # Normal txn: balance decreases by amount (with slight noise/fees)
    sender_new_balance = round(max(0, sender_old_balance - amount), 2)

    # --- Fraud injection: account-takeover pattern ---
    # Fraud far more likely when: new device + new beneficiary + odd hour + large
    # fraction of balance drained + low txn history (fresh/compromised account)
    fraud_risk_score = (
        0.35 * is_new_device
        + 0.25 * is_new_beneficiary
        + 0.15 * (1 if hour in (0, 1, 2, 3, 4) else 0)
        + 0.15 * (1 if amount > 0.8 * sender_old_balance else 0)
        + 0.10 * (1 if kyc_verified == 0 else 0)
    )
    # Only P2P_TRANSFER and CASH_OUT are realistic fraud vectors (draining funds)
    is_fraud_eligible = txn_type in ("P2P_TRANSFER", "CASH_OUT")
    base_fraud_prob = 0.0008  # background rate
    fraud_prob = base_fraud_prob + (0.12 * fraud_risk_score if is_fraud_eligible else 0)
    is_fraud = 1 if np.random.rand() < fraud_prob else 0

    if is_fraud:
        # Fraudulent transfers drain most/all of the balance
        amount = round(sender_old_balance * np.random.uniform(0.75, 1.0), 2)
        sender_new_balance = round(max(0, sender_old_balance - amount), 2)

    # Business-rule flag (like PaySim's isFlaggedFraud): naive rule flags only very large transfers
    is_flagged_by_rule = 1 if (txn_type == "P2P_TRANSFER" and amount > 150000) else 0

    records.append({
        "transaction_id": f"TXN{i+1:07d}",
        "txn_type": txn_type,
        "hour": hour,
        "amount": amount,
        "sender_old_balance": sender_old_balance,
        "sender_new_balance": sender_new_balance,
        "kyc_verified": kyc_verified,
        "is_new_device": is_new_device,
        "is_new_beneficiary": is_new_beneficiary,
        "sender_txn_count_24h": sender_txn_count_24h,
        "is_flagged_by_rule": is_flagged_by_rule,
        "is_fraud": is_fraud,
    })

df = pd.DataFrame(records)
out_path = "/sessions/bold-upbeat-cray/mnt/outputs/phonepe-fraud-detection/phonepe_transactions.csv"
df.to_csv(out_path, index=False)
print(f"Generated {len(df):,} transactions -> {out_path}")
print(f"\nFraud rate: {df['is_fraud'].mean()*100:.3f}% ({df['is_fraud'].sum()} fraudulent txns)")
print(f"Rule-based flag rate: {df['is_flagged_by_rule'].mean()*100:.3f}%")
print(df.head())
