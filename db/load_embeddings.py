
import json
from pathlib import Path
import psycopg

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
EMBEDDINGS_FILE = (
    PROJECT_ROOT
    / "voice_ai"
    / "output"
    / "voice_note_embeddings.json"
)

# Load Gemini embeddings
with open(EMBEDDINGS_FILE, "r", encoding="utf-8") as file:
    embeddings = json.load(file)

# Connect to PostgreSQL
with psycopg.connect(
    "postgresql://postgres:postgres@127.0.0.1:5433/audit"
) as con:
    with con.cursor() as cur:

        for item in embeddings:
            voice_note_id = item["voice_note_id"]
            vector = item["embedding"]

            if len(vector) != 768:
                raise ValueError(
                    f"{voice_note_id} has {len(vector)} dimensions"
                )

            cur.execute(
                """
                INSERT INTO voice_embeddings (voice_note_id, embedding)
                VALUES (%s, %s)
                ON CONFLICT (voice_note_id)
                DO UPDATE SET embedding = EXCLUDED.embedding
                """,
                (voice_note_id, vector)
            )

            print(f"Inserted embedding: {voice_note_id}")

print("All embeddings loaded successfully!")
