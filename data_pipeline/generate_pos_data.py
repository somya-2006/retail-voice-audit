import uuid
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


STORES = ["STORE_01", "STORE_02"]
TERMINALS = ["POS_01", "POS_02", "POS_03", "POS_04"]
CASHIERS = [f"CASH_{i}" for i in range(101, 109)]
PAYMENT_METHODS = ["UPI", "CARD", "CASH"]

# Realistic Indian retail SKU catalog (prices in INR)
SKU_CATALOG = [
    {"sku_id": f"SKU_{i:03d}", "category": cat, "base_price": price}
    for i, (cat, price) in enumerate(
        [
            ("Dairy", 65.0), ("Dairy", 120.0), ("Dairy", 280.0), ("Dairy", 55.0),
            ("Grocery", 145.0), ("Grocery", 490.0), ("Grocery", 85.0), ("Grocery", 210.0),
            ("Grocery", 340.0), ("Grocery", 60.0), ("Personal_Care", 199.0), ("Personal_Care", 350.0),
            ("Personal_Care", 125.0), ("Personal_Care", 480.0), ("Apparel", 799.0), ("Apparel", 1299.0),
            ("Apparel", 1899.0), ("Apparel", 599.0), ("Electronics", 1499.0), ("Electronics", 2999.0),
            ("Electronics", 4499.0), ("Electronics", 899.0), ("Grocery", 110.0), ("Dairy", 95.0),
        ],
        start=1,
    )
]


def _sample_rush_hour_timestamp(rng: np.random.Generator, start_date: datetime, num_days: int) -> datetime:
    """Samples timestamps weighted toward retail lunch (12-14h) and evening (18-21h) peaks."""
    hour_weights = np.array([
        0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00,  # 00-07: store closed
        0.02, 0.04, 0.06, 0.08, 0.11, 0.10, 0.06, 0.05,  # 08-15: morning + lunch peak
        0.06, 0.08, 0.11, 0.12, 0.08, 0.03, 0.00, 0.00,  # 16-23: evening rush
    ])
    hour_weights /= hour_weights.sum()

    day_offset = int(rng.integers(0, num_days))
    hour = int(rng.choice(np.arange(24), p=hour_weights))
    minute = int(rng.integers(0, 60))
    second = int(rng.integers(0, 60))
    return start_date + timedelta(days=day_offset, hours=hour, minutes=minute, seconds=second)


def generate_clean_transactions(num_receipts: int = 4000, seed: int = 42) -> pd.DataFrame:
    """Generates clean baseline POS line-item transactions (~10,000+ rows)."""
    rng = np.random.default_rng(seed)
    start_date = datetime(2026, 11, 1, 0, 0, 0)
    rows = []

    for r_idx in range(1, num_receipts + 1):
        receipt_id = f"RCP_{r_idx:05d}"
        store_id = str(rng.choice(STORES))
        terminal_id = str(rng.choice(TERMINALS))
        cashier_id = str(rng.choice(CASHIERS))
        payment_method = str(rng.choice(PAYMENT_METHODS, p=[0.55, 0.30, 0.15]))
        ts = _sample_rush_hour_timestamp(rng, start_date, num_days=14)

        items_in_receipt = int(rng.integers(1, 5))
        chosen_skus = rng.choice(SKU_CATALOG, size=items_in_receipt, replace=False)

        for item_offset, sku in enumerate(chosen_skus):
            qty = int(rng.choice([1, 2, 3, 4], p=[0.65, 0.22, 0.09, 0.04]))
            discount_pct = float(rng.choice([0.0, 5.0, 10.0], p=[0.75, 0.15, 0.10]))
            unit_price = sku["base_price"]
            line_total = round(unit_price * qty * (1.0 - discount_pct / 100.0), 2)

            rows.append({
                "transaction_id": f"TXN_{uuid.uuid4().hex[:10].upper()}",
                "receipt_id": receipt_id,
                "store_id": store_id,
                "terminal_id": terminal_id,
                "cashier_id": cashier_id,
                "sku_id": sku["sku_id"],
                "category": sku["category"],
                "timestamp": ts + timedelta(seconds=item_offset * 3),
                "unit_price": unit_price,
                "baseline_price": sku["base_price"],
                "quantity": qty,
                "discount_pct": discount_pct,
                "line_total": line_total,
                "action_type": "SALE",
                "payment_method": payment_method,
                "is_anomaly": 0,
                "archetype_id": 0,
                "archetype_name": "CLEAN",
            })

    return pd.DataFrame(rows)


def inject_five_archetypes(df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Injects the 5 synthetic anomaly archetypes into clean POS data and creates
    corresponding cashier voice notes for Archetype 5 evaluation.
    """
    rng = np.random.default_rng(seed + 99)
    df = df.copy()
    injected_rows = []
    voice_notes = []

    # ARCHETYPE 1: Decimal Pricing Entry Error (Point Outlier)
    a1_indices = rng.choice(df.index, size=45, replace=False)
    for idx in a1_indices:
        factor = float(rng.choice([0.1, 10.0]))
        df.loc[idx, "unit_price"] = round(df.loc[idx, "baseline_price"] * factor, 2)
        df.loc[idx, "line_total"] = round(df.loc[idx, "unit_price"] * df.loc[idx, "quantity"], 2)
        df.loc[idx, "action_type"] = "PRICE_OVERRIDE"
        df.loc[idx, "is_anomaly"] = 1
        df.loc[idx, "archetype_id"] = 1
        df.loc[idx, "archetype_name"] = "DECIMAL_PRICING_ERROR"

    # ARCHETYPE 2: Sweetheart Discounting (Rogue Cashier Outlier)
    high_val_mask = (df["is_anomaly"] == 0) & (df["category"].isin(["Electronics", "Apparel"]))
    a2_indices = rng.choice(df[high_val_mask].index, size=40, replace=False)
    for idx in a2_indices:
        disc = float(np.round(rng.uniform(50.0, 75.0), 1))
        df.loc[idx, "cashier_id"] = "CASH_107"
        df.loc[idx, "discount_pct"] = disc
        df.loc[idx, "line_total"] = round(
            df.loc[idx, "unit_price"] * df.loc[idx, "quantity"] * (1.0 - disc / 100.0), 2
        )
        df.loc[idx, "is_anomaly"] = 1
        df.loc[idx, "archetype_id"] = 2
        df.loc[idx, "archetype_name"] = "SWEETHEART_DISCOUNT"

    # ARCHETYPE 3: Rapid Void-Rescan & Split-Bill Loops (Sequential)
    for burst_id in range(15):
        base_ts = datetime(2026, 11, 3 + (burst_id % 10), 15, 10 + burst_id, 0)
        sku = SKU_CATALOG[19]
        for step in range(4):
            action = "VOID" if step < 3 else "SALE"
            disc = 0.0 if step < 3 else 25.0
            injected_rows.append({
                "transaction_id": f"TXN_A3_{burst_id:02d}_{step}",
                "receipt_id": f"RCP_A3_{burst_id:02d}_{step}",
                "store_id": "STORE_01",
                "terminal_id": "POS_02",
                "cashier_id": "CASH_104",
                "sku_id": sku["sku_id"],
                "category": sku["category"],
                "timestamp": base_ts + timedelta(seconds=step * 18),
                "unit_price": sku["base_price"],
                "baseline_price": sku["base_price"],
                "quantity": 1,
                "discount_pct": disc,
                "line_total": round(sku["base_price"] * (1.0 - disc / 100.0), 2),
                "action_type": action,
                "payment_method": "CASH",
                "is_anomaly": 1,
                "archetype_id": 3,
                "archetype_name": "VOID_RESCAN_LOOP",
            })

    # ARCHETYPE 4: Bulk Scanner / Promo Glitch (HDBSCAN Cluster Test)
    glitch_start = datetime(2026, 11, 8, 18, 5, 0)
    glitch_sku = SKU_CATALOG[10]
    for g_idx in range(35):
        injected_rows.append({
            "transaction_id": f"TXN_A4_{g_idx:03d}",
            "receipt_id": f"RCP_A4_{g_idx:03d}",
            "store_id": "STORE_02",
            "terminal_id": "POS_03",
            "cashier_id": str(rng.choice(["CASH_102", "CASH_103"])),
            "sku_id": glitch_sku["sku_id"],
            "category": glitch_sku["category"],
            "timestamp": glitch_start + timedelta(seconds=g_idx * 25),
            "unit_price": 19.90,
            "baseline_price": glitch_sku["base_price"],
            "quantity": 1,
            "discount_pct": 0.0,
            "line_total": 19.90,
            "action_type": "PRICE_OVERRIDE",
            "payment_method": "UPI",
            "is_anomaly": 1,
            "archetype_id": 4,
            "archetype_name": "BULK_SCANNER_GLITCH",
        })

    # ARCHETYPE 5: Voice-Verified vs. Unverified Exceptions
    v_ts = datetime(2026, 11, 10, 13, 20, 0)
    verified_sku = SKU_CATALOG[1]
    for k in range(3):
        injected_rows.append({
            "transaction_id": f"TXN_A5_VER_{k}",
            "receipt_id": f"RCP_A5_VER_{k}",
            "store_id": "STORE_01",
            "terminal_id": "POS_01",
            "cashier_id": "CASH_101",
            "sku_id": verified_sku["sku_id"],
            "category": verified_sku["category"],
            "timestamp": v_ts + timedelta(seconds=k * 12),
            "unit_price": verified_sku["base_price"],
            "baseline_price": verified_sku["base_price"],
            "quantity": 1,
            "discount_pct": 0.0,
            "line_total": verified_sku["base_price"],
            "action_type": "VOID",
            "payment_method": "UPI",
            "is_anomaly": 1,
            "archetype_id": 5,
            "archetype_name": "VOICE_VERIFIED_EXCEPTION",
        })

    voice_notes.append({
        "voice_note_id": "VN_001",
        "store_id": "STORE_01",
        "terminal_id": "POS_01",
        "cashier_id": "CASH_101",
        "timestamp": v_ts + timedelta(minutes=2),
        "transcript": (
            "Counter 1 barcode scanner double-beeped on SKU_002 dairy packs during lunch rush, "
            "so I voided the duplicate scans immediately."
        ),
        "expected_match_status": "VERIFIED",
    })

    u_ts = datetime(2026, 11, 11, 20, 40, 0)
    unverified_sku = SKU_CATALOG[20]
    injected_rows.append({
        "transaction_id": "TXN_A5_UNVER_0",
        "receipt_id": "RCP_A5_UNVER_0",
        "store_id": "STORE_02",
        "terminal_id": "POS_04",
        "cashier_id": "CASH_108",
        "sku_id": unverified_sku["sku_id"],
        "category": unverified_sku["category"],
        "timestamp": u_ts,
        "unit_price": 499.0,
        "baseline_price": unverified_sku["base_price"],
        "quantity": 1,
        "discount_pct": 0.0,
        "line_total": 499.0,
        "action_type": "PRICE_OVERRIDE",
        "payment_method": "CASH",
        "is_anomaly": 1,
        "archetype_id": 5,
        "archetype_name": "VOICE_UNVERIFIED_EXCEPTION",
    })

    voice_notes.append({
        "voice_note_id": "VN_002",
        "store_id": "STORE_02",
        "terminal_id": "POS_01",
        "cashier_id": "CASH_105",
        "timestamp": u_ts - timedelta(hours=3),
        "transcript": "Customer returned a damaged bread loaf at counter 1, processed exchange.",
        "expected_match_status": "UNMATCHED_DISTRACTOR",
    })

    full_df = pd.concat([df, pd.DataFrame(injected_rows)], ignore_index=True)
    full_df["timestamp"] = pd.to_datetime(full_df["timestamp"])
    full_df = full_df.sort_values("timestamp").reset_index(drop=True)

    voice_df = pd.DataFrame(voice_notes)
    return full_df, voice_df