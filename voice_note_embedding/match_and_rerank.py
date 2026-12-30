import os
import pandas as pd
import json
import numpy as np

from pathlib import Path
from google import genai
from google.genai import types
# --------------------------------
# 1. DEFINE FILE PATHS
# --------------------------------

# Project root
project_root = Path(__file__).resolve().parent.parent

# Input files
ml_path = project_root / "CSV files" / "ml_anomaly_predictions.csv"

pos_path = project_root / "CSV files" / "pos_transactions_benchmark.csv"

embeddings_path = (
    project_root
    / "voice_note_embedding"
    / "output"
    / "voice_note_embeddings.json"
)
# --------------------------------
# 2. LOAD DATA
# --------------------------------

ml_df = pd.read_csv(ml_path)
pos_df = pd.read_csv(pos_path)

with open(embeddings_path, "r", encoding="utf-8") as file:
    voice_notes = json.load(file)

# --------------------------------
# 3. FILTER FLAGGED TRANSACTIONS
# --------------------------------

flagged_df = ml_df[ml_df["predicted_anomaly"] == 1].copy()

# --------------------------------
# 4. DISPLAY BASIC INFORMATION
# --------------------------------

print("\n========== INPUT DATA SUMMARY ==========")

print("\nML Predictions:")
print("Total records:", len(ml_df))
print("Flagged anomalies:", len(flagged_df))

print("\nPOS Transactions:")
print("Total records:", len(pos_df))
print("Columns:", list(pos_df.columns))

print("\nVoice Notes:")
print("Total voice notes:", len(voice_notes))

candidate_matches = {}
for note in voice_notes:
    print(
        note["voice_note_id"],
        "| Store:", note["store_id"],
        "| Terminal:", note["terminal_id"],
        "| Cashier:", note["cashier_id"]
    )

print("\nAll three input files loaded successfully!")

# --------------------------------
# 5. METADATA-BASED MATCHING
# --------------------------------

# Convert timestamps into datetime format
pos_df["timestamp"] = pd.to_datetime(pos_df["timestamp"])

# Join flagged ML predictions with POS transaction details
candidate_df = flagged_df.merge(
    pos_df,
    on="transaction_id",
    how="inner"
)

print("\n========== METADATA MATCHING ==========")

for note in voice_notes:

    voice_time = pd.to_datetime(note["timestamp"])

    # Apply metadata conditions
    possible_matches = candidate_df[
        (candidate_df["store_id"] == note["store_id"]) &
        (candidate_df["terminal_id"] == note["terminal_id"]) &
        (candidate_df["cashier_id"] == note["cashier_id"])
    ].copy()

    # Calculate time difference in minutes
    possible_matches["time_difference"] = (
        possible_matches["timestamp"] - voice_time
    ).dt.total_seconds() / 60

    # Keep transactions within ±30 minutes
    possible_matches = possible_matches[
        possible_matches["time_difference"].abs() <= 30
    ]
    candidate_matches[note["voice_note_id"]] = possible_matches.copy()

    print("\nVoice Note:", note["voice_note_id"])
    print("Possible candidates:", len(possible_matches))

    if len(possible_matches) > 0:

        print("\nCandidate Transactions:")

        print(
            possible_matches[
                [
                    "transaction_id",
                    "timestamp",
                    "time_difference",
                    "action_type",
                    "sku_id",
                    "category",
                    "quantity",
                    "line_total"
                ]
            ].to_string(index=False)
        )

    else:
        print("No matching transactions found.")

# --------------------------------
# 6. GEMINI SEMANTIC SIMILARITY
# --------------------------------

print("\n========== SEMANTIC SIMILARITY ==========")

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError(
        "GEMINI_API_KEY not found. Set it in PowerShell first."
    )

client = genai.Client(api_key=api_key)

similarity_results = []

# Process each voice note
for note in voice_notes:

    voice_id = note["voice_note_id"]

    voice_embedding = np.array(
        note["embedding"],
        dtype=float
    )

    candidates = candidate_matches[voice_id]

    print("\nVoice Note:", voice_id)

    if candidates.empty:
        print("No candidates available for semantic comparison.")
        continue

    # Compare each candidate transaction
    for _, transaction in candidates.iterrows():

        # Create a natural-language transaction description
        transaction_text = (
            f"A POS transaction recorded an action of "
            f"{transaction['action_type']} involving "
            f"{transaction['quantity']} unit(s) of "
            f"{transaction['category']} product "
            f"{transaction['sku_id']}. "
            f"The unit price was {transaction['unit_price']}, "
            f"the discount was {transaction['discount_pct']} percent, "
            f"and the total transaction amount was "
            f"{transaction['line_total']}."
        )

        # Generate transaction embedding
        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents=transaction_text,
            config=types.EmbedContentConfig(
                output_dimensionality=768,
                task_type="SEMANTIC_SIMILARITY"
            )
        )

        transaction_embedding = np.array(
            result.embeddings[0].values,
            dtype=float
        )

        # Calculate cosine similarity
        similarity = np.dot(
            voice_embedding,
            transaction_embedding
        ) / (
            np.linalg.norm(voice_embedding)
            * np.linalg.norm(transaction_embedding)
        )

        similarity_results.append({
            "voice_note_id": voice_id,
            "transaction_id": transaction["transaction_id"],
            "similarity_score": float(similarity)
        })

        print(
            transaction["transaction_id"],
            "| Similarity:",
            round(float(similarity), 4)
        )

print("\nSemantic comparison completed!")

# 7. Select the best transaction for each voice note
# Minimum similarity required for a valid match
SIMILARITY_THRESHOLD = 0.65
print("\n========== BEST MATCH SELECTION ==========")

# Collect metadata for all candidate transactions
candidate_details = []

for voice_id, candidates in candidate_matches.items():
    for _, transaction in candidates.iterrows():
        candidate_details.append({
            "voice_note_id": voice_id,
            "transaction_id": transaction["transaction_id"],
            "time_difference": transaction["time_difference"],
            "ml_anomaly_score": transaction["ml_anomaly_score"]
        })

candidate_details_df = pd.DataFrame(candidate_details)

# Combine metadata with semantic similarity scores
similarity_df = pd.DataFrame(similarity_results)

combined_df = similarity_df.merge(
    candidate_details_df,
    on=["voice_note_id", "transaction_id"],
    how="inner"
)

# Sort by:
# 1. Highest similarity
# 2. Smallest time difference
# 3. Highest ML anomaly score
combined_df["absolute_time_difference"] = (
    combined_df["time_difference"].abs()
)

combined_df = combined_df.sort_values(
    by=[
        "similarity_score",
        "absolute_time_difference",
        "ml_anomaly_score"
    ],
    ascending=[False, True, False]
)

# Ensure one-to-one matching
selected_matches = []
used_voice_notes = set()
used_transactions = set()

for _, row in combined_df.iterrows():

    voice_id = row["voice_note_id"]
    transaction_id = row["transaction_id"]

    # Reject weak semantic matches
    if row["similarity_score"] < SIMILARITY_THRESHOLD:
        continue

    if (voice_id not in used_voice_notes and
            transaction_id not in used_transactions):

        selected_matches.append({
            "voice_note_id": voice_id,
            "transaction_id": transaction_id,
            "similarity_score": row["similarity_score"]
        })

        used_voice_notes.add(voice_id)
        used_transactions.add(transaction_id)

# Display selected matches
if selected_matches:
    for match in selected_matches:
        print(
            match["voice_note_id"],
            "->",
            match["transaction_id"],
            "| Similarity:",
            round(match["similarity_score"], 4)
        )
else:
    print("No valid matches selected.")

print("\nBest-match selection completed!")

# 8. Create and rerank all flagged alerts
print("\n========== ALERT RERANKING ==========")

# Start with all 211 flagged transactions
alerts_df = flagged_df[
    ["transaction_id", "ml_anomaly_score"]
].copy()

# Create lookup dictionaries from selected matches
voice_match_map = {
    match["transaction_id"]: match["voice_note_id"]
    for match in selected_matches
}

similarity_map = {
    match["transaction_id"]: match["similarity_score"]
    for match in selected_matches
}

# Attach voice matching information
alerts_df["matched_voice_note_id"] = (
    alerts_df["transaction_id"].map(voice_match_map)
)

alerts_df["similarity_score"] = (
    alerts_df["transaction_id"].map(similarity_map)
)

# Determine verification status
alerts_df["verification_status"] = (
    alerts_df["matched_voice_note_id"]
    .notna()
    .map({True: "VERIFIED", False: "UNVERIFIED"})
)

# Unverified alerts receive priority
alerts_df["priority_group"] = (
    alerts_df["verification_status"]
    .map({"UNVERIFIED": 0, "VERIFIED": 1})
)

# Sort alerts
alerts_df = alerts_df.sort_values(
    by=["priority_group", "ml_anomaly_score"],
    ascending=[True, False]
).reset_index(drop=True)

# Assign final ranks
alerts_df["final_rank"] = range(1, len(alerts_df) + 1)

# Keep required output columns
final_df = alerts_df[
    [
        "transaction_id",
        "final_rank",
        "matched_voice_note_id",
        "similarity_score",
        "verification_status"
    ]
]

# Create output directory
output_dir = (
    project_root
    / "voice_note_embedding"
    / "output"
)
output_dir.mkdir(parents=True, exist_ok=True)

# Save final CSV
output_path = output_dir / "voice_reranked_alerts.csv"

final_df.to_csv(output_path, index=False)

# Display summary
print("\nTotal alerts:", len(final_df))
print(
    "Unverified alerts:",
    (final_df["verification_status"] == "UNVERIFIED").sum()
)
print(
    "Verified alerts:",
    (final_df["verification_status"] == "VERIFIED").sum()
)

print("\nTop 10 reranked alerts:")
print(final_df.head(10).to_string(index=False))

print("\nFinal output saved to:", output_path)