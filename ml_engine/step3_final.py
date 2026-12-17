import json
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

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

# 2. holiday check: raise the bar slightly if the drift report says so
with open("data_pipeline/output/psi_drift_report.json") as f:
    drift_text = json.dumps(json.load(f))
drift = "SEASONAL_DRIFT_DETECTED" in drift_text
percentile = 98.5 if drift else 98.0
cutoff = np.percentile(df["ml_anomaly_score"], percentile)
print("Seasonal drift detected:", drift, "| cutoff score:", round(cutoff, 3))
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

# 4. HDBSCAN: group flagged receipts that happen together (same till, same item, same seconds)
t = pd.to_datetime(flagged["timestamp"]).astype("int64") / 1e9
cluster_data = pd.DataFrame({
    "time": t.values,
    "terminal": pd.factorize(flagged["terminal_id"])[0],
    "sku": pd.factorize(flagged["sku_id"])[0],
})
scaled = StandardScaler().fit_transform(cluster_data)
flagged["hdbscan_cluster_id"] = HDBSCAN(min_cluster_size=5).fit_predict(scaled)

# 5. put results back on all rows and save
df["top_shap_features"] = ""
df["hdbscan_cluster_id"] = -1
df.loc[flagged.index, "top_shap_features"] = flagged["top_shap_features"]
df.loc[flagged.index, "hdbscan_cluster_id"] = flagged["hdbscan_cluster_id"]

out = df[["transaction_id", "ml_anomaly_score", "predicted_anomaly",
          "hdbscan_cluster_id", "top_shap_features"]]
out.to_csv("ml_engine/output/ml_anomaly_predictions.csv", index=False)
print("Saved", len(out), "rows")

# checking yourself (answer columns used only here)
print(pd.crosstab(df["archetype_id"], df["predicted_anomaly"]))
print("Clusters found:", sorted(set(flagged["hdbscan_cluster_id"]) - {-1}))
print(pd.crosstab(flagged["archetype_id"], flagged["hdbscan_cluster_id"]))
print(out[out["predicted_anomaly"] == 1].head())