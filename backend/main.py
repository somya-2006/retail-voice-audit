import csv, json, os
from pathlib import Path
from typing import Literal
import psycopg
from psycopg.rows import dict_row
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
DB = os.getenv("DB_URL", "postgresql://auditor_app:auditor@127.0.0.1:5433/audit")
app = FastAPI()

def read_csv(path):
    path = ROOT / path
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["transaction_id"]: r for r in csv.DictReader(f)}

def query(sql, args=()):
    with psycopg.connect(DB, row_factory=dict_row) as con:
        return con.execute(sql, args).fetchall()

def scores():
    ml = read_csv("ml_engine/output/ml_anomaly_predictions.csv")     # Inika
    voice = read_csv("voice_ai/output/voice_reranked_alerts.csv")    # Shrijoni
    return ml, voice

@app.get("/")
def home():
    return FileResponse(ROOT / "frontend" / "index.html")

@app.get("/status")
def status():
    f = ROOT / "data_pipeline/output/psi_drift_report.json"
    drift = json.loads(f.read_text()) if f.exists() else {}
    return {"drift": drift, "voice_ready": bool(scores()[1])}

@app.get("/alerts")
def alerts():
    ml, voice = scores()
    flagged = [i for i, r in ml.items() if r["predicted_anomaly"] == "1"]

    def priority(i):  # Shrijoni's ranking if available, else Inika's score
        if i in voice and voice[i].get("final_rank"):
            return (0, int(voice[i]["final_rank"]))
        return (1, -float(ml[i]["ml_anomaly_score"]))

    info = {r["transaction_id"]: r for r in query(
        "SELECT * FROM pos_transactions WHERE transaction_id = ANY(%s)", (flagged,))}
    done = {r["transaction_id"]: r["decision"] for r in query(
        "SELECT transaction_id, decision FROM immutable_audit_log ORDER BY id")}
    out, groups = [], {}
    for i in sorted(flagged, key=priority):
        if i not in info:  # not loaded into the database yet
            continue
        cluster = ml[i]["hdbscan_cluster_id"]
        if cluster != "-1" and cluster in groups:   # same glitch: one card
            groups[cluster]["ids"].append(i)
            continue
        card = {**info[i], "score": float(ml[i]["ml_anomaly_score"]),
                "ids": [i], "decision": done.get(i)}
        out.append(card)
        if cluster != "-1":
            groups[cluster] = card
    return out

@app.get("/alerts/{tid}/shap")
def explain(tid: str):
    ml, voice = scores()
    note_id = voice.get(tid, {}).get("matched_voice_note_id")
    note = query("SELECT transcript FROM voice_notes WHERE voice_note_id = %s", (note_id,))
    return {"reasons": ml.get(tid, {}).get("top_shap_features", ""),
            "voice_note": note[0]["transcript"] if note else None}

class Decision(BaseModel):
    decision: Literal["TRUE_POSITIVE", "FALSE_POSITIVE"]
    auditor: str = Field(min_length=1)
    confirmed: Literal[True]

@app.post("/alerts/{tid}/confirm")
def confirm(tid: str, d: Decision):
    auditor = d.auditor.strip()
    if not auditor:
        raise HTTPException(400, "Auditor name required")
    if tid not in scores()[0]:
        raise HTTPException(404, "Unknown transaction")
    try:
        query("INSERT INTO immutable_audit_log (transaction_id, decision, auditor) "
              "VALUES (%s, %s, %s) RETURNING id", (tid, d.decision, auditor))
    except psycopg.errors.UniqueViolation:
        raise HTTPException(409, "Already audited")
    return {"saved": True}
