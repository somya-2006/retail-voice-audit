CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE pos_transactions (
  transaction_id TEXT PRIMARY KEY, receipt_id TEXT, store_id TEXT, terminal_id TEXT,
  cashier_id TEXT, sku_id TEXT, category TEXT, timestamp TIMESTAMP,
  unit_price NUMERIC, quantity INT, discount_pct NUMERIC, line_total NUMERIC, action_type TEXT
);
CREATE TABLE voice_notes (
  voice_note_id TEXT PRIMARY KEY, cashier_id TEXT, timestamp TIMESTAMP, transcript TEXT
);
-- Shrijoni's Gemini vectors go here
CREATE TABLE voice_embeddings (
  voice_note_id TEXT PRIMARY KEY REFERENCES voice_notes, embedding vector(768)
);
CREATE TABLE immutable_audit_log (
  id SERIAL PRIMARY KEY,
  transaction_id TEXT NOT NULL UNIQUE REFERENCES pos_transactions,
  decision TEXT NOT NULL CHECK (decision IN ('TRUE_POSITIVE','FALSE_POSITIVE')),
  auditor TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Nobody can edit or delete receipts or past decisions
CREATE FUNCTION block_change() RETURNS trigger LANGUAGE plpgsql AS
$$ BEGIN RAISE EXCEPTION '% is locked', TG_TABLE_NAME; END $$;
CREATE TRIGGER lock_pos BEFORE UPDATE OR DELETE OR TRUNCATE ON pos_transactions
  FOR EACH STATEMENT EXECUTE FUNCTION block_change();
CREATE TRIGGER lock_log BEFORE UPDATE OR DELETE OR TRUNCATE ON immutable_audit_log
  FOR EACH STATEMENT EXECUTE FUNCTION block_change();

-- The website logs in as this limited user
CREATE USER auditor_app WITH PASSWORD 'auditor';
GRANT SELECT ON pos_transactions, voice_notes, voice_embeddings TO auditor_app;
GRANT SELECT, INSERT ON immutable_audit_log TO auditor_app;
GRANT USAGE ON SEQUENCE immutable_audit_log_id_seq TO auditor_app;
