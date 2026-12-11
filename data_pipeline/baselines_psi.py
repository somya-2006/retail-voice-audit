import numpy as np
import pandas as pd


def assign_shift_bucket(hour: int) -> str:
    if 8 <= hour < 12:
        return "MORNING"
    elif 12 <= hour < 17:
        return "AFTERNOON"
    return "EVENING"


def compute_segmented_baselines(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes normal operating baselines per (store_id, sku_id, shift_bucket)
    and engineers contextual deviation features for ML models.
    """
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["shift_bucket"] = df["timestamp"].dt.hour.apply(assign_shift_bucket)

    sales_only = df[df["action_type"] == "SALE"]
    seg_stats = (
        sales_only.groupby(["store_id", "sku_id", "shift_bucket"])
        .agg(
            seg_price_median=("unit_price", "median"),
            seg_disc_mean=("discount_pct", "mean"),
            seg_disc_std=("discount_pct", "std"),
            seg_qty_mean=("quantity", "mean"),
        )
        .reset_index()
    )
    seg_stats["seg_disc_std"] = seg_stats["seg_disc_std"].fillna(1.0).clip(lower=1.0)

    df = df.merge(seg_stats, on=["store_id", "sku_id", "shift_bucket"], how="left")
    df["seg_price_median"] = df["seg_price_median"].fillna(df["baseline_price"])
    df["seg_disc_mean"] = df["seg_disc_mean"].fillna(0.0)
    df["seg_disc_std"] = df["seg_disc_std"].fillna(1.0)

    df["price_ratio_to_baseline"] = (df["unit_price"] / df["seg_price_median"]).round(4)
    df["discount_zscore"] = (
        (df["discount_pct"] - df["seg_disc_mean"]) / df["seg_disc_std"]
    ).round(4)
    df["is_void_or_override"] = df["action_type"].isin(["VOID", "PRICE_OVERRIDE", "REFUND"]).astype(int)

    df = df.sort_values(["cashier_id", "timestamp"]).reset_index(drop=True)
    rolling_counts = (
        df.set_index("timestamp")
        .groupby("cashier_id")["is_void_or_override"]
        .rolling("10min")
        .sum()
        .reset_index(drop=True)
    )
    df["cashier_void_count_10m"] = rolling_counts.astype(int)

    return df.sort_values("timestamp").reset_index(drop=True)


def calculate_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> dict:
    """
    Calculates Population Stability Index (PSI) between a reference baseline distribution
    and a new incoming batch (e.g., weekend or festive sale traffic).
    """
    eps = 1e-6
    quantiles = np.linspace(0, 100, bins + 1)
    bin_edges = np.percentile(expected, quantiles)
    bin_edges = np.unique(bin_edges)
    if len(bin_edges) < 3:
        bin_edges = np.linspace(min(expected.min(), actual.min()), max(expected.max(), actual.max()) + eps, bins + 1)

    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    expected_pct = np.clip(expected_counts / max(len(expected), 1), eps, 1.0)
    actual_pct = np.clip(actual_counts / max(len(actual), 1), eps, 1.0)

    psi_value = float(np.sum((actual_pct - expected_pct) * np.log(actual_pct / expected_pct)))

    if psi_value < 0.10:
        status = "STABLE"
        action = "Keep current segmented baselines."
    elif psi_value < 0.25:
        status = "MODERATE_DRIFT"
        action = "Monitor discount & volume variance; flag soft warning."
    else:
        status = "SEASONAL_DRIFT_DETECTED"
        action = "Recalibrate segmented baselines to prevent seasonal false-positive flood."

    return {
        "psi_score": round(psi_value, 4),
        "status": status,
        "recommended_action": action,
    }