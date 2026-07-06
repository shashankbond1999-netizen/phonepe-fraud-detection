import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = "/sessions/bold-upbeat-cray/mnt/outputs/phonepe-fraud-detection/"
scored = pd.read_csv(OUT_DIR + "phonepe_scored_transactions.csv")
fi = pd.read_csv(OUT_DIR + "feature_importance.csv")
pr = pd.read_csv(OUT_DIR + "pr_curve_data.csv")

plt.style.use("seaborn-v0_8-darkgrid")

# 1. Precision-Recall curve
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(pr["recall"], pr["precision"], color="#C73E1D", linewidth=2)
ax.axvline(0.80, color="gray", linestyle="--", linewidth=1, label="80% recall target")
ax.set_xlabel("Recall")
ax.set_ylabel("Precision")
ax.set_title("Precision-Recall Curve - Fraud Detection Model")
ax.legend()
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_precision_recall_curve.png", dpi=120)
plt.close()

# 2. Feature importance
fig, ax = plt.subplots(figsize=(7, 5))
top = fi.head(8).sort_values("importance")
ax.barh(top["feature"], top["importance"], color="#2E86AB")
ax.set_title("Top Feature Importances - Fraud Model")
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_feature_importance.png", dpi=120)
plt.close()

# 3. Model vs naive rule: fraud caught
fig, ax = plt.subplots(figsize=(6, 4.5))
total_fraud = scored["is_fraud"].sum()
model_caught = ((scored["predicted_fraud"] == 1) & (scored["is_fraud"] == 1)).sum()
rule_caught = ((scored["is_flagged_by_rule"] == 1) & (scored["is_fraud"] == 1)).sum()
ax.bar(["Naive Amount-Threshold Rule", "ML Model"], [rule_caught, model_caught], color=["#C73E1D", "#5B8C5A"])
ax.set_ylabel(f"Fraud transactions caught (of {total_fraud} total)")
ax.set_title("Fraud Caught: Naive Rule vs. ML Model")
for i, v in enumerate([rule_caught, model_caught]):
    ax.text(i, v + 2, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_model_vs_rule.png", dpi=120)
plt.close()

# 4. Balance drain % distribution: fraud vs legit
fig, ax = plt.subplots(figsize=(7, 4.5))
legit = scored[scored["is_fraud"] == 0]["balance_drain_pct"]
fraud = scored[scored["is_fraud"] == 1]["balance_drain_pct"]
ax.hist(legit, bins=30, alpha=0.6, label="Legit", color="#5B8C5A", density=True)
ax.hist(fraud, bins=30, alpha=0.6, label="Fraud", color="#C73E1D", density=True)
ax.set_xlabel("Balance Drain % (fraction of balance moved out)")
ax.set_ylabel("Density")
ax.set_title("Balance Drain % - Fraud vs Legit Transactions")
ax.legend()
plt.tight_layout()
plt.savefig(OUT_DIR + "chart_balance_drain_distribution.png", dpi=120)
plt.close()

print("Charts saved: chart_precision_recall_curve.png, chart_feature_importance.png, chart_model_vs_rule.png, chart_balance_drain_distribution.png")
