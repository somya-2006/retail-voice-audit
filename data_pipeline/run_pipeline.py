import json
from pathlib import Path
import numpy as np
from generate_pos_data import generate_clean_transactions, inject_five_archetypes
from baselines_psi import compute_segmented_baselines, calculate_psi


def main():
    output_dir = Path(__file__).parent / "output"
    output_dir.mkdir(parents=True, exist_ok=True)

    print("1. Generating clean baseline POS transactions...")
    clean_df = generate_clean_transactions(num_receipts=4200, seed=42)

    print("2. Injecting 5 synthetic anomaly archetypes & voice notes...")
    full_df, voice_df = inject_five_archetypes(clean_df, seed=42)

    print("3. Computing segmented baselines & rolling cashier features...")
    enriched_df = compute_segmented_baselines(full_df)

    pos_csv_path = output_dir / "pos_transactions_benchmark.csv"
    voice_csv_path = output_dir / "synthetic_voice_notes.csv"
    enriched_df.to_csv(pos_csv_path, index=False)
    voice_df.to_csv(voice_csv_path, index=False)

    print("\n--- Dataset Summary ---")
    print(f"Total POS line items : {len(enriched_df)}")
    print(f"Total clean rows     : {(enriched_df['is_anomaly'] == 0).sum()}")
    print(f"Total anomaly rows   : {(enriched_df['is_anomaly'] == 1).sum()}")
    print("\nBreakdown by Archetype:")
    print(enriched_df.groupby(["archetype_id", "archetype_name"]).size().to_string())

    rng = np.random.default_rng(7)
    baseline_discounts = enriched_df.loc[enriched_df["is_anomaly"] == 0, "discount_pct"].to_numpy()
    normal_week_discounts = rng.choice([0.0, 5.0, 10.0], size=2000, p=[0.74, 0.16, 0.10])
    festive_sale_discounts = rng.choice([0.0, 10.0, 20.0, 30.0], size=2000, p=[0.20, 0.30, 0.35, 0.15])

    psi_normal = calculate_psi(baseline_discounts, normal_week_discounts)
    psi_festive = calculate_psi(baseline_discounts, festive_sale_discounts)

    psi_report = {
        "normal_week_check": psi_normal,
        "festive_sale_check": psi_festive,
    }
    psi_path = output_dir / "psi_drift_report.json"
    psi_path.write_text(json.dumps(psi_report, indent=2))

    print("\n--- PSI Drift Check ---")
    print("Normal Week :", psi_normal)
    print("Festive Sale:", psi_festive)
    print(f"\nSaved files to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()