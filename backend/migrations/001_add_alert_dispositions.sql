-- Add structured disposition, review notes, and reviewer attribution fields to alerts.
ALTER TABLE alerts
    ADD COLUMN IF NOT EXISTS disposition TEXT,
    ADD COLUMN IF NOT EXISTS review_notes TEXT,
    ADD COLUMN IF NOT EXISTS reviewed_by TEXT,
    ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ;

CREATE INDEX IF NOT EXISTS idx_alerts_disposition ON alerts (disposition);
