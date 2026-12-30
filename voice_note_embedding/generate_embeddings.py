
import os
import json
import pandas as pd

from pathlib import Path
from google import genai
from google.genai import types

# 1. Check API key
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API key not found! Set it in your terminal first.")
    raise SystemExit

# 2. Connect to Gemini
client = genai.Client(api_key=api_key)

# 3. Read CSV file
project_root = Path(__file__).resolve().parent.parent

csv_path = project_root / "CSV files" / "synthetic_voice_notes.csv"
df = pd.read_csv(csv_path)

print("Total Voice Notes:", len(df))
print("\nGenerating embeddings...\n")

# 4. Store the results
embedding_results = []

for index, row in df.iterrows():

    voice_note_id = row["voice_note_id"]
    transcript = str(row["transcript"])

    print("Processing:", voice_note_id)

    # Use the same similarity task format for all notes
    text_to_embed = (
        f"task: sentence similarity | query: {transcript}"
    )

    # 5. Generate embedding
    result = client.models.embed_content(
    model="gemini-embedding-2",
    contents=transcript,
    config=types.EmbedContentConfig(
        output_dimensionality=768,
        task_type="SEMANTIC_SIMILARITY"
    )
)

    embedding = result.embeddings[0].values

    # 6. Save the result and its metadata
    embedding_results.append({
    "voice_note_id": voice_note_id,
    "store_id": row["store_id"],
    "terminal_id": row["terminal_id"],
    "cashier_id": row["cashier_id"],
    "timestamp": str(row["timestamp"]),
    "transcript": transcript,
    "expected_match_status": row["expected_match_status"],
    "embedding": embedding
})

    print("Embedding generated!")
    print("Dimensions:", len(embedding))
    print("-------------------------")

# 7. Save embeddings in a JSON file
output_path = (
    project_root
    / "voice_note_embedding"
    / "output"
    / "voice_note_embeddings.json"
)

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(embedding_results, file, indent=4)

print("\nAll embeddings generated successfully!")
print("Total embeddings:", len(embedding_results))
print("Saved to:", output_path)