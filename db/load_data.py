"""Copies the team's CSV files into the database. Safe to run again."""
import csv
from pathlib import Path
import psycopg

DATA = Path(__file__).resolve().parent.parent / "data_pipeline" / "output"

def load(cur, table, file):
    cur.execute(f"SELECT * FROM {table} LIMIT 0")
    cols = [c.name for c in cur.description]
    with open(DATA / file, newline="", encoding="utf-8") as f:
        rows = [[r[c] for c in cols] for r in csv.DictReader(f)]
    marks = ",".join(["%s"] * len(cols))
    cur.executemany(f"INSERT INTO {table} ({','.join(cols)}) VALUES ({marks}) ON CONFLICT DO NOTHING", rows)
    print(f"{table}: {len(rows)} rows")

with psycopg.connect("postgresql://postgres:postgres@127.0.0.1:5433/audit") as con:
    with con.cursor() as cur:
        load(cur, "pos_transactions", "pos_transactions_benchmark.csv")
        load(cur, "voice_notes", "synthetic_voice_notes.csv")
