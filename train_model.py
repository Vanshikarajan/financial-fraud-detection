import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score,
)
import matplotlib.pyplot as plt
df = pd.read_csv("../data/paysim_filtered.csv")

# --- Drop columns that shouldn't be used as features ---
# nameOrig / nameDest: unique IDs, not predictive, and would leak
#   identity rather than generalizable patterns
# isFlaggedFraud: this is the SIMULATOR's own rule-based flag, not a real
#   feature you'd have at prediction time in the real world - leaving it
#   in would be leakage
df = df.drop(columns=["nameOrig", "nameDest", "isFlaggedFraud"])

# --- Engineer balance-based features (from what we found in EDA) ---
df["balance_diff_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
df["balance_diff_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]
df["orig_drained"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype(int)

# --- Encode transaction type (categorical -> numeric) ---
df = pd.get_dummies(df, columns=["type"], drop_first=True)

print("Final feature columns:")
print(df.columns.tolist())
print("\nShape:", df.shape)
df.head()
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, roc_auc_score,
)

# Sort by time
df = df.sort_values("step").reset_index(drop=True)

step_max = df["step"].max()
train_cut = step_max * 0.30
val_cut = step_max * 0.40

train_df = df[df["step"] < train_cut]
val_df = df[(df["step"] >= train_cut) & (df["step"] < val_cut)]
prod_df = df[df["step"] >= val_cut].reset_index(drop=True)

feature_cols = [c for c in df.columns if c != "isFraud"]

X_train, y_train = train_df[feature_cols], train_df["isFraud"]
X_val, y_val = val_df[feature_cols], val_df["isFraud"]

print("Train shape:", X_train.shape, "| Fraud cases:", y_train.sum())
print("Validation shape:", X_val.shape, "| Fraud cases:", y_val.sum())
print("Production shape:", prod_df.shape, "| Fraud cases:", prod_df['isFraud'].sum())
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=2,
    class_weight="balanced",   # handles the imbalance without needing SMOTE
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train, y_train)

print("Model trained.")
val_proba = model.predict_proba(X_val)[:, 1]

TARGET_RECALL = 0.80
val_fraud_proba = val_proba[y_val.values == 1]
threshold = float(np.quantile(val_fraud_proba, 1 - TARGET_RECALL))

print(f"Decision threshold (targeting {TARGET_RECALL:.0%} recall on validation): {threshold:.3f}")

val_preds = (val_proba >= threshold).astype(int)
print("\n=== Validation performance ===")
print(f"Precision: {precision_score(y_val, val_preds, zero_division=0):.3f}")
print(f"Recall:    {recall_score(y_val, val_preds, zero_division=0):.3f}")
print(f"F1:        {f1_score(y_val, val_preds, zero_division=0):.3f}")
print(f"PR-AUC:    {average_precision_score(y_val, val_proba):.3f}")
N_BATCHES = 6
prod_df["batch"] = pd.qcut(prod_df.index, N_BATCHES, labels=False)

monitoring_rows = []
for batch_id in range(N_BATCHES):
    batch = prod_df[prod_df["batch"] == batch_id]
    X_batch, y_batch = batch[feature_cols], batch["isFraud"]

    proba = model.predict_proba(X_batch)[:, 1]
    preds = (proba >= threshold).astype(int)

    row = {
        "batch": batch_id,
        "n_transactions": len(batch),
        "n_fraud_actual": int(y_batch.sum()),
        "precision": precision_score(y_batch, preds, zero_division=0),
        "recall": recall_score(y_batch, preds, zero_division=0),
        "f1": f1_score(y_batch, preds, zero_division=0),
        "pr_auc": average_precision_score(y_batch, proba) if y_batch.sum() > 0 else np.nan,
        "roc_auc": roc_auc_score(y_batch, proba) if 0 < y_batch.sum() < len(y_batch) else np.nan,
        "mean_amount": batch["amount"].mean(),
    }
    monitoring_rows.append(row)

monitoring_log = pd.DataFrame(monitoring_rows)
print(monitoring_log.round(3).to_string())
# Investigate the fraud spike in the last batch
last_batch = prod_df[prod_df["batch"] == 5]
print("Step range in batch 5:", last_batch["step"].min(), "-", last_batch["step"].max())
print("\nFraud by type in batch 5:")
print(last_batch[last_batch["isFraud"] == 1]["type_TRANSFER"].value_counts())
print("\nAmount stats for fraud in batch 5:")
print(last_batch[last_batch["isFraud"] == 1]["amount"].describe())
fraud_by_step = df.groupby("step")["isFraud"].agg(["sum", "count"])
fraud_by_step["fraud_rate"] = fraud_by_step["sum"] / fraud_by_step["count"]

fig, ax = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
fraud_by_step["sum"].plot(ax=ax[0], color="crimson")
ax[0].set_title("Fraud Count by Simulation Step")
ax[0].set_ylabel("Fraud Count")

fraud_by_step["fraud_rate"].plot(ax=ax[1], color="darkorange")
ax[1].set_title("Fraud Rate by Simulation Step")
ax[1].set_ylabel("Fraud Rate")
ax[1].set_xlabel("Step (hour of simulation)")

plt.tight_layout()
plt.show()
fig, ax = plt.subplots(figsize=(12, 4))
fraud_by_step["fraud_rate"].rolling(window=24, min_periods=1).mean().plot(ax=ax, color="darkorange")
ax.set_title("Fraud Rate by Simulation Step (24-hour rolling average)")
ax.set_xlabel("Step (hour of simulation)")
ax.set_ylabel("Fraud Rate (smoothed)")
plt.show()
transactions_per_step = df.groupby("step").size()
print("Transactions per step - min:", transactions_per_step.min(), 
      "max:", transactions_per_step.max(), 
      "mean:", transactions_per_step.mean())
print("\nSteps with fewer than 50 total transactions:", (transactions_per_step < 50).sum(), "out of", len(transactions_per_step))
import joblib
import os

os.makedirs("../app", exist_ok=True)

joblib.dump(model, "../app/fraud_model.pkl")
joblib.dump({"threshold": threshold, "feature_cols": feature_cols}, "../app/model_config.pkl")
monitoring_log.to_csv("../app/monitoring_log.csv", index=False)

print("\nSaved model, config, and monitoring log to ../app/")
