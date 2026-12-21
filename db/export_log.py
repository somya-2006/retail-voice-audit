"""Saves the audit log as a CSV to send to Somyasundar."""
import csv
from pathlib import Path
import psycopg

with psycopg.connect("postgresql://postgres:postgres@127.0.0.1:5433/audit") as con:
    cur = con.execute("SELECT * FROM immutable_audit_log ORDER BY id")
    with open(Path(__file__).parent / "audit_log_export.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([c.name for c in cur.description])
        w.writerows(cur)
print("Saved db/audit_log_export.csv")
