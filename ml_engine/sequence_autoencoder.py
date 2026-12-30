import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data_pipeline/output/pos_transactions_benchmark.csv")
df["price_gap"] = np.abs(np.log(df["price_ratio_to_baseline"].clip(lower=0.001)))
df["ts"] = pd.to_datetime(df["timestamp"])
features = [
    "price_gap", "discount_pct", "discount_zscore",
    "quantity", "is_void_or_override", "cashier_void_count_10m",
]

# scale the features
scaler = StandardScaler()
df_sorted = df.sort_values(["cashier_id", "ts"]).copy()
X_scaled = scaler.fit_transform(df_sorted[features].fillna(0))
df_sorted["scaled_idx"] = np.arange(len(df_sorted))

# sliding windows of 5 receipts, one cashier at a time
WINDOW_SIZE = 5
windows = []
target_rows = []
for _, grp in df_sorted.groupby("cashier_id"):
    idxs = grp["scaled_idx"].to_numpy()
    orig_idxs = grp.index.to_numpy()
    if len(idxs) < WINDOW_SIZE:
        continue
    for i in range(len(idxs) - WINDOW_SIZE + 1):
        windows.append(X_scaled[idxs[i : i + WINDOW_SIZE]])
        target_rows.append(orig_idxs[i + WINDOW_SIZE - 1])

X_seq = np.array(windows, dtype=np.float32)
print("Total sequences built:", X_seq.shape)

class SequenceAutoencoder(nn.Module):
    def __init__(self, n_features=6, hidden_dim=16):
        super().__init__()
        self.encoder = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.decoder = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        _, (hidden, _) = self.encoder(x)
        repeated = hidden.squeeze(0).unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder(repeated)
        return self.output_layer(decoded)

torch.manual_seed(42)
model = SequenceAutoencoder(n_features=len(features), hidden_dim=16)
optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
criterion = nn.MSELoss()
loader = DataLoader(TensorDataset(torch.tensor(X_seq)), batch_size=64, shuffle=True)

model.train()
for epoch in range(20):
    total_loss = 0.0
    for (batch,) in loader:
        optimizer.zero_grad()
        loss = criterion(model(batch), batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if (epoch + 1) % 5 == 0:
        print(f"Epoch {epoch+1}/20 | Loss: {total_loss / len(loader):.4f}")

# reconstruction error per window, mapped back to the receipt
model.eval()
with torch.no_grad():
    preds = model(torch.tensor(X_seq)).numpy()
mse = np.mean((X_seq - preds) ** 2, axis=(1, 2))

df["ae_raw_error"] = 0.0
df.loc[target_rows, "ae_raw_error"] = mse
df["ae_anomaly_score"] = (df["ae_raw_error"] - df["ae_raw_error"].min()) / (
    df["ae_raw_error"].max() - df["ae_raw_error"].min() + 1e-9
)

cutoff = np.percentile(df["ae_anomaly_score"], 98.0)
df["ae_flag"] = (df["ae_anomaly_score"] >= cutoff).astype(int)

# save the scores
os.makedirs("ml_engine/output", exist_ok=True)
df[["transaction_id", "ae_anomaly_score", "ae_flag"]].to_csv(
    "ml_engine/output/sequence_autoencoder_scores.csv", index=False
)
print("Saved ml_engine/output/sequence_autoencoder_scores.csv")

# checking yourself (answer column used only here)
print("\nAverage autoencoder score per archetype:")
print(df.groupby("archetype_id")["ae_anomaly_score"].mean().round(4))
print("\nFlagged by autoencoder alone (top 2%):")
print(pd.crosstab(df["archetype_id"], df["ae_flag"]))