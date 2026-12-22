import os
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

try:
    from sklearn.cluster import HDBSCAN
except ImportError:
    from hdbscan import HDBSCAN

# ------------------------------------------------------------------------------
# 1. Load benchmark data & build the exact same 6 features used in step3_final.py
# ------------------------------------------------------------------------------
INPUT_CSV = "data_pipeline/output/pos_transactions_benchmark.csv"
OUTPUT_CSV = "ml_engine/output/model_comparison_summary.csv"

df = pd.read_csv(INPUT_CSV)
df["price_gap"] = np.abs(np.log(df["price_ratio_to_baseline"].clip(lower=0.001)))

features = [
    "price_gap",
    "discount_pct",
    "discount_zscore",
    "quantity",
    "is_void_or_override",
    "cashier_void_count_10m",
]
X = df[features].fillna(0)
y = df["is_anomaly"].astype(int).to_numpy()


def run_hdbscan_bursts(flagged_df, max_gap_sec=600, min_burst_size=3):
    """Group strictly by (terminal_id, sku_id), then cluster bursts by time."""
    f = flagged_df.copy()
    f["ts"] = pd.to_datetime(f["timestamp"])
    f["cluster_id"] = -1
    next_cluster = 0

    for _, grp in f.groupby(["terminal_id", "sku_id"]):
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
                f.loc[ordered.index[chunk[labels == lbl]], "cluster_id"] = next_cluster
                next_cluster += 1

    n_flagged = len(f)
    n_clusters = next_cluster
    n_clustered = int((f["cluster_id"] >= 0).sum())
    n_isolated = int((f["cluster_id"] == -1).sum())
    total_alerts = n_clusters + n_isolated
    reduction_pct = (1.0 - total_alerts / n_flagged) * 100.0 if n_flagged else 0.0

    clustered = f[f["cluster_id"] >= 0]
    if len(clustered) > 0:
        pure_clusters = int((clustered.groupby("cluster_id")["archetype_id"].nunique() == 1).sum())
    else:
        pure_clusters = 0

    return {
        "n_flagged": n_flagged,
        "n_clusters": n_clusters,
        "pure_clusters": pure_clusters,
        "n_clustered_rows": n_clustered,
        "total_alerts_after_hdbscan": total_alerts,
        "alert_reduction_pct": round(reduction_pct, 2),
    }


def compute_metrics(y_true, y_pred, y_score):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "Precision (%)": round(precision_score(y_true, y_pred, zero_division=0) * 100, 2),
        "Recall (%)": round(recall_score(y_true, y_pred, zero_division=0) * 100, 2),
        "F1 (%)": round(f1_score(y_true, y_pred, zero_division=0) * 100, 2),
        "FPR (%)": round(fpr * 100, 2),
        "ROC-AUC": round(roc_auc_score(y_true, y_score), 4),
        "PR-AUC": round(average_precision_score(y_true, y_score), 4),
    }


def extract_rf_shap_class1(sv):
    """Handle both older SHAP (list of 2 arrays) and newer SHAP (3D array)."""
    if isinstance(sv, list):
        return np.asarray(sv[1])
    arr = np.asarray(sv)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


# ==============================================================================
# MODEL 1: Isolation Forest (Unsupervised) + SHAP + HDBSCAN
# ==============================================================================
if_model = IsolationForest(n_estimators=300, contamination=0.02, random_state=42)
if_model.fit(X)
raw_if = -if_model.score_samples(X)
if_score = (raw_if - raw_if.min()) / (raw_if.max() - raw_if.min())
if_cutoff = np.percentile(if_score, 98.0)
if_pred = (if_score >= if_cutoff).astype(int)

if_metrics = compute_metrics(y, if_pred, if_score)
if_flagged = df[if_pred == 1].copy()
if_hdb = run_hdbscan_bursts(if_flagged)

if_explainer = shap.TreeExplainer(if_model)
if_sv = np.asarray(if_explainer.shap_values(if_flagged[features].fillna(0)))
if_shap_mean = pd.Series(np.abs(if_sv).mean(axis=0), index=features).sort_values(ascending=False)

# ==============================================================================
# MODEL 2: Random Forest (Supervised, 5-Fold Stratified CV) + SHAP + HDBSCAN
# ==============================================================================
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rf_score = np.zeros(len(df), dtype=float)
rf_pred = np.zeros(len(df), dtype=int)

for train_idx, test_idx in skf.split(X, y):
    rf_fold = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    rf_fold.fit(X.iloc[train_idx], y[train_idx])
    probs = rf_fold.predict_proba(X.iloc[test_idx])[:, 1]
    rf_score[test_idx] = probs
    rf_pred[test_idx] = (probs >= 0.5).astype(int)

rf_metrics = compute_metrics(y, rf_pred, rf_score)
rf_flagged = df[rf_pred == 1].copy()
rf_hdb = run_hdbscan_bursts(rf_flagged)

# Fit one RF on full data purely to inspect global SHAP feature importance
rf_full = RandomForestClassifier(
    n_estimators=300,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)
rf_full.fit(X, y)
rf_explainer = shap.TreeExplainer(rf_full)
rf_sv = extract_rf_shap_class1(rf_explainer.shap_values(rf_flagged[features].fillna(0)))
rf_shap_mean = pd.Series(np.abs(rf_sv).mean(axis=0), index=features).sort_values(ascending=False)

# ==============================================================================
# BUILD COMPARISON & ABLATION TABLE
# ==============================================================================
rows = [
    {
        "Pipeline": "IF + SHAP (no HDBSCAN)",
        "Supervision": "Unsupervised",
        **if_metrics,
        "Clusters": 0,
        "Alerts to Manager": if_hdb["n_flagged"],
        "Alert Reduction (%)": 0.0,
    },
    {
        "Pipeline": "IF + SHAP + HDBSCAN (Ours)",
        "Supervision": "Unsupervised",
        **if_metrics,
        "Clusters": if_hdb["n_clusters"],
        "Alerts to Manager": if_hdb["total_alerts_after_hdbscan"],
        "Alert Reduction (%)": if_hdb["alert_reduction_pct"],
    },
    {
        "Pipeline": "RF + SHAP (5-fold CV, no HDBSCAN)",
        "Supervision": "Supervised",
        **rf_metrics,
        "Clusters": 0,
        "Alerts to Manager": rf_hdb["n_flagged"],
        "Alert Reduction (%)": 0.0,
    },
    {
        "Pipeline": "RF + SHAP + HDBSCAN (5-fold CV)",
        "Supervision": "Supervised",
        **rf_metrics,
        "Clusters": rf_hdb["n_clusters"],
        "Alerts to Manager": rf_hdb["total_alerts_after_hdbscan"],
        "Alert Reduction (%)": rf_hdb["alert_reduction_pct"],
    },
]

os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
summary_df = pd.DataFrame(rows)
summary_df.to_csv(OUTPUT_CSV, index=False)

print("\n=== MODEL COMPARISON & ABLATION SUMMARY ===")
print(summary_df.to_string(index=False))

print("\n=== HDBSCAN CLUSTER PURITY CHECK ===")
print(
    f"IF + HDBSCAN: {if_hdb['n_clusters']} clusters ({if_hdb['pure_clusters']} pure), "
    f"{if_hdb['n_clustered_rows']} burst rows -> {if_hdb['total_alerts_after_hdbscan']} alerts "
    f"({if_hdb['alert_reduction_pct']}% reduction)"
)
print(
    f"RF + HDBSCAN: {rf_hdb['n_clusters']} clusters ({rf_hdb['pure_clusters']} pure), "
    f"{rf_hdb['n_clustered_rows']} burst rows -> {rf_hdb['total_alerts_after_hdbscan']} alerts "
    f"({rf_hdb['alert_reduction_pct']}% reduction)"
)

print("\n=== TOP SHAP FEATURE IMPORTANCE (Mean |SHAP| on Flagged Rows) ===")
shap_cmp = pd.DataFrame({
    "IF_mean_abs_SHAP": if_shap_mean.round(4),
    "RF_mean_abs_SHAP": rf_shap_mean.round(4),
})
print(shap_cmp.to_string())

print("\n=== PER-ARCHETYPE DETECTION COMPARISON ===")
df["if_pred"] = if_pred
df["rf_pred"] = rf_pred
arch_cmp = pd.DataFrame({
    "Total": df.groupby("archetype_id").size(),
    "IF_caught": df.groupby("archetype_id")["if_pred"].sum(),
    "RF_caught": df.groupby("archetype_id")["rf_pred"].sum(),
})
print(arch_cmp.to_string())
print(f"\nSaved {OUTPUT_CSV}")
