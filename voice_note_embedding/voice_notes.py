
import pandas as pd

# Read the CSV file
df = pd.read_csv(r"C:\Users\Shrijoni\OneDrive\Desktop\Intelligent_Transaction_Project\synthetic_voice_notes.csv")

print("Total Voice Notes:", len(df))

print("\nAvailable Columns:")
print(df.columns.tolist())

print("\nVOICE NOTE DETAILS")

for index, row in df.iterrows():

    print("\n-------------------------")

    print("Voice Note ID:", row["voice_note_id"])
    print("Store ID:", row["store_id"])
    print("Cashier ID:", row["cashier_id"])
    print("Transcript:", row["transcript"])
    print("Expected Status:", row["expected_match_status"])

    print("-------------------------")
