"""
PhonePe Fraud Detection - Model
-----------------------------------
Trains an imbalanced-classification model to detect fraudulent UPI
transactions, and compares it against a naive large-amount business rule
(the kind of simple threshold rule real fraud teams often start with).

Run: python3 model.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, roc_auc_score, average_precision_score,
                              precision_recall_curve, confusion_matrix)

DATA_PATH = "/sessions/bold-upbeat-cray/mnt/outputs/phonepe-fraud-detection/phonepe_transactions.csv"
OUT_DIR = "/sessions/bold-upbeat-cray/mnt/outputs/phonepe-fraud-detection/"

df = pd.read_csv(DATA_PATH)

FEATURES_NUM = ["hour", "amount", "sender_old_balance", "sender_new_balance",
                "kyc_verified", "is_new_device", "is_new_beneficiary", "sender_txn_count_24h"]
FEATURES_CAT = ["txn_type"]
TARGET = "is_fraud"

# Engineered feature: fraction of balance drained (strong fraud signal, mirrors real fraud analytics)
df["balance_drain_pct"] = np.where(
    df["sender_old_balance"] > 0,
    (df["sender_old_balance"] - df["sender_new_balance"]) / df["sender_old_balance"],
    0
).round(3)
FEATURES_NUM.append("balance_drain_pct")

X = df[FEATURES_NUM + FEATURES_CAT]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

preprocess = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_CAT),
], remainder="passthrough")

clf = Pipeline([
    ("prep", preprocess),
    ("model", RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42,
                                      class_weight="balanced_subsample", n_jobs=-1)),
])
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)[:, 1]

# Business-driven threshold: fraud detection typically optimizes for high recall
# at a workable precision, not the default 0.5 cutoff. Pick threshold from PR curve.
precisions, recalls, thresholds = precision_recall_curve(y_test, proba)
# Choose the threshold achieving >= 80% recall with best precision at that recall
target_recall = 0.80
valid = recalls[:-1] >= target_recall
if valid.any():
    best_idx = np.where(valid)[0][np.argmax(precisions[:-1][valid])]
    chosen_threshold = thresholds[best_idx]
else:
    chosen_threshold = 0.5

y_pred = (proba >= chosen_threshold).astype(int)

print("=" * 70)
print(f"PHONEPE FRAUD DETECTION - MODEL EVALUATION (threshold={chosen_threshold:.3f})")
print("=" * 70)
print(f"Fraud rate in test set: {y_test.mean()*100:.3f}%")
print(classification_report(y_test, y_pred, target_names=["Legit", "Fraud"]))
print(f"ROC-AUC: {roc_auc_score(y_test, proba):.3f}")
print(f"Average Precision (PR-AUC): {average_precision_score(y_test, proba):.3f}")
print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

# --- Compare against naive business rule (is_flagged_by_rule) ---
rule_pred = df.loc[X_test.index, "is_flagged_by_rule"]
print("\n--- Naive business rule baseline (amount > Rs.150,000 on P2P transfers) ---")
print(classification_report(y_test, rule_pred, target_names=["Legit", "Fraud"], zero_division=0))

# Feature importance
ohe_cols = clf.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(FEATURES_CAT)
all_cols = list(ohe_cols) + FEATURES_NUM
importances = clf.named_steps["model"].feature_importances_
fi = pd.DataFrame({"feature": all_cols, "importance": importances}).sort_values("importance", ascending=False)
print("\nTop 10 feature importances:")
print(fi.head(10).to_string(index=False))
fi.to_csv(OUT_DIR + "feature_importance.csv", index=False)

# Export scored test set for Power BI
scored = df.loc[X_test.index].copy()
scored["fraud_probability"] = proba.round(4)
scored["predicted_fraud"] = y_pred
scored.to_csv(OUT_DIR + "phonepe_scored_transactions.csv", index=False)
print(f"\nScored transactions exported to: {OUT_DIR}phonepe_scored_transactions.csv")

# Save PR curve data for charting
pr_df = pd.DataFrame({"precision": precisions[:-1], "recall": recalls[:-1], "threshold": thresholds})
pr_df.to_csv(OUT_DIR + "pr_curve_data.csv", index=False)
