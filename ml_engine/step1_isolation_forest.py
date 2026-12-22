import pandas as pd
from sklearn.ensemble import IsolationForest

df = pd.read_csv("data_pipeline/output/pos_transactions_benchmark.csv")

# columns the model is allowed to look at
features = [
    "unit_price", "baseline_price", "quantity", "discount_pct",
    "line_total", "price_ratio_to_baseline", "discount_zscore",
    "is_void_or_override", "cashier_void_count_10m",
]

X_all = df[features].fillna(0)
X_normal = df.loc[df["is_anomaly"] == 0, features].fillna(0)  # train on normal rows only

model = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
model.fit(X_normal)

# higher score = more suspicious, scaled to 0-1
raw = -model.score_samples(X_all)
df["ml_anomaly_score"] = (raw - raw.min()) / (raw.max() - raw.min())
df["predicted_anomaly"] = (model.predict(X_all) == -1).astype(int)

# checking the answers AFTER training (this is only for scoring yourself)
print(pd.crosstab(df["archetype_id"], df["predicted_anomaly"]))
print("Flagged in total:", df["predicted_anomaly"].sum())