import json
import pandas as pd
from pathlib import Path

# Project paths
project_root = Path(__file__).resolve().parent.parent

embeddings_path = (
    project_root
    / "voice_note_embedding"
    / "output"
    / "voice_note_embeddings.json"
)

output_path = (
    project_root
    / "voice_note_embedding"
    / "output"
    / "voice_reranked_alerts.csv"
)
# Load voice notes
with open(embeddings_path, "r", encoding="utf-8") as file:
    voice_notes = json.load(file)

# Load final alerts
alerts_df = pd.read_csv(output_path)

print("\n========== VOICE MATCHING EVALUATION ==========")

correct = 0
incorrect = 0

for note in voice_notes:

    voice_id = note["voice_note_id"]
    expected_status = note["expected_match_status"]

    actual_match = alerts_df[
        alerts_df["matched_voice_note_id"] == voice_id
    ]

    if expected_status == "VERIFIED":
        if len(actual_match) == 1:
            correct += 1
            print(voice_id, "| Expected:", expected_status,
                  "| Actual: MATCHED | CORRECT")
        else:
            incorrect += 1
            print(voice_id, "| Expected:", expected_status,
                  "| Actual: NOT MATCHED | INCORRECT")

    elif expected_status == "UNMATCHED_DISTRACTOR":
        if len(actual_match) == 0:
            correct += 1
            print(voice_id, "| Expected:", expected_status,
                  "| Actual: UNMATCHED | CORRECT")
        else:
            incorrect += 1
            print(voice_id, "| Expected:", expected_status,
                  "| Actual: MATCHED | INCORRECT")

print("\n========== EVALUATION SUMMARY ==========")
print("Total voice notes:", len(voice_notes))
print("Correct outcomes:", correct)
print("Incorrect outcomes:", incorrect)

accuracy = (correct / len(voice_notes)) * 100

print("Evaluation accuracy:", round(accuracy, 2), "%")