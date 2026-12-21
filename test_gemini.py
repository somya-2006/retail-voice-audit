
import os
from google import genai

print("Checking API key...")

api_key = os.getenv("GEMINI_API_KEY")

if api_key is None or api_key.strip() == "":
    print("API key not found!")
else:
    print("API key detected!")

    try:
        client = genai.Client(api_key=api_key)

        print("Connecting to Gemini...")

        result = client.models.embed_content(
            model="gemini-embedding-2",
            contents="Testing Gemini API connection."
        )

        embedding = result.embeddings[0].values

        print("Gemini connection successful!")
        print("Embedding generated successfully!")
        print("Embedding dimensions:", len(embedding))
        print("First 5 values:", embedding[:5])

    except Exception as e:
        print("Gemini error:", e)
