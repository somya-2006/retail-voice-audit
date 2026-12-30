import os
import json
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest

try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    from hdbscan import HDBSCAN

df = pd.read_csv("data_pipeline/output/pos_transactions_benchmark.csv")

df["price_gap"] = np.abs(np.log(df["price_ratio_to_baseline"].clip(lower=0.001)))
features = [
    "price_gap", "discount_pct", "discount_zscore", "quantity",
    "is_void_or_override", "cashier_void_count_10m",
]
X = df[features].fillna(0)

# 1. train the detector and get a 0-1 score
model = IsolationForest(n_estimators=300, contamination=0.02, random_state=42)
model.fit(X)
raw = -model.score_samples(X)
df["ml_anomaly_score"] = (raw - raw.min()) / (raw.max() - raw.min())

# 2. check the drift report and warn if flagged, without capping anomalies below 1.75%
with open("data_pipeline/output/psi_drift_report.json") as f:
    drift_report = json.load(f)
drift_val = drift_report.get("status", drift_report) if isinstance(drift_report, dict) else drift_report
drift = "SEASONAL_DRIFT_DETECTED" in json.dumps(drift_val)
cutoff = np.percentile(df["ml_anomaly_score"], 98.0)
print("Seasonal drift detected:", drift, "| cutoff score:", round(cutoff, 3))
if drift:
    print("Warning: seasonal drift detected - keeping 98.0th percentile cutoff so recall is not capped.")
df["predicted_anomaly"] = (df["ml_anomaly_score"] >= cutoff).astype(int)

flagged = df[df["predicted_anomaly"] == 1].copy()

# 3. SHAP: top 3 reasons for each flagged receipt
explainer = shap.TreeExplainer(model)
sv = explainer.shap_values(flagged[features].fillna(0))
reasons = []
for i in range(len(flagged)):
    top = np.argsort(-np.abs(sv[i]))[:3]
    reasons.append("; ".join(
        f"{features[j]}={flagged.iloc[i][features[j]]:.2f}" for j in top
    ))
flagged["top_shap_features"] = reasons

# 4. HDBSCAN: group strictly by (terminal_id, sku_id), then cluster bursts by time only
flagged["ts"] = pd.to_datetime(flagged["timestamp"])
flagged["hdbscan_cluster_id"] = -1
next_cluster = 0
max_gap_sec = 600      # 10-minute max gap between consecutive alerts in the same burst
min_burst_size = 3     # smallest group that counts as a burst

for _, grp in flagged.groupby(["terminal_id", "sku_id"]):
    if len(grp) < min_burst_size:
        continue
    ordered = grp.sort_values("ts")
    secs = (ordered["ts"] - ordered["ts"].iloc[0]).dt.total_seconds().to_numpy()
    split_points = np.where(np.diff(secs) > max_gap_sec)[0] + 1
    for chunk in np.split(np.arange(len(ordered)), split_points):
        if len(chunk) < min_burst_size:
            continue
        sub = secs[chunk].reshape(-1, 1)
        try:
            labels = HDBSCAN(
                min_cluster_size=min_burst_size,
                allow_single_cluster=True,
                cluster_selection_epsilon=float(max_gap_sec),
            ).fit_predict(sub)
        except TypeError:
            labels = np.zeros(len(chunk), dtype=int)
        for lbl in sorted(set(labels) - {-1}):
            flagged.loc[ordered.index[chunk[labels == lbl]], "hdbscan_cluster_id"] = next_cluster
            next_cluster += 1

# 5. put results back on all rows and save
df["top_shap_features"] = ""
df["hdbscan_cluster_id"] = -1
df.loc[flagged.index, "top_shap_features"] = flagged["top_shap_features"]
df.loc[flagged.index, "hdbscan_cluster_id"] = flagged["hdbscan_cluster_id"]

out = df[["transaction_id", "ml_anomaly_score", "predicted_anomaly",
          "hdbscan_cluster_id", "top_shap_features"]]
os.makedirs("ml_engine/output", exist_ok=True)
out.to_csv("ml_engine/output/ml_anomaly_predictions.csv", index=False)
print("Saved", len(out), "rows")

# checking yourself (answer columns used only here)
print(pd.crosstab(df["archetype_id"], df["predicted_anomaly"]))
print("Flagged in total:", df["predicted_anomaly"].sum())
print("Clusters found:", sorted(set(flagged["hdbscan_cluster_id"]) - {-1}))
print(pd.crosstab(flagged["archetype_id"], flagged["hdbscan_cluster_id"]))

# verify no cluster mixes terminals, SKUs, or far-apart days
clustered = flagged[flagged["hdbscan_cluster_id"] >= 0]
if len(clustered) > 0:
    check = clustered.groupby("hdbscan_cluster_id").agg(
        rows=("transaction_id", "count"),
        n_terminals=("terminal_id", "nunique"),
        n_skus=("sku_id", "nunique"),
        span_mins=("ts", lambda s: round((s.max() - s.min()).total_seconds() / 60, 1)),
    )
    print("\nCluster sanity check:\n", check)