import json
from pathlib import Path

# Open the saved JSON file
file_path = Path(__file__).resolve().parent / "output" / "voice_note_embeddings.json"

with open(file_path, "r", encoding="utf-8") as file:
    data = json.load(file)

print("Total records:", len(data))

for note in data:

    print("\n-------------------------")
    print("Voice Note ID:", note["voice_note_id"])
    print("Store ID:", note["store_id"])
    print("Expected Status:", note["expected_match_status"])

    embedding = note["embedding"]

    print("Embedding dimensions:", len(embedding))
    print("First 5 embedding values:", embedding[:5])

print("\nJSON verification completed!")
