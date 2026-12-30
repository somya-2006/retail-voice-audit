import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

df = pd.read_csv("data_pipeline/output/pos_transactions_benchmark.csv")

# new helper column: how far the price is from normal (0 = exactly normal)
df["price_gap"] = np.abs(np.log(df["price_ratio_to_baseline"].clip(lower=0.001)))

features = [
    "price_gap", "discount_pct", "discount_zscore", "quantity",
    "is_void_or_override", "cashier_void_count_10m",
]

# quick look at how normal receipts behave (answer columns used only for checking)
print(df.loc[df["is_anomaly"] == 0, features].describe().round(3))

X = df[features].fillna(0)
model = IsolationForest(n_estimators=300, contamination=0.02, random_state=42)
model.fit(X)

raw = -model.score_samples(X)
df["ml_anomaly_score"] = (raw - raw.min()) / (raw.max() - raw.min())
df["predicted_anomaly"] = (model.predict(X) == -1).astype(int)

print(pd.crosstab(df["archetype_id"], df["predicted_anomaly"]))
print("Flagged in total:", df["predicted_anomaly"].sum())