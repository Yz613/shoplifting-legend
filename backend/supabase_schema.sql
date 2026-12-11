-- Supabase schema extensions for operator alert dispositions,
-- per-camera threshold overrides, and missed concealment event reports.

-- 1. Extend existing alerts table with operator disposition metadata
ALTER TABLE IF EXISTS alerts
    ADD COLUMN IF NOT EXISTS disposition TEXT NOT NULL DEFAULT 'pending',
    ADD COLUMN IF NOT EXISTS reviewed_by TEXT,
    ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ,
    ADD COLUMN IF NOT EXISTS review_note TEXT;

-- 2. Per-camera runtime threshold and scoring mode overrides
CREATE TABLE IF NOT EXISTS camera_configs (
    camera_id TEXT PRIMARY KEY,
    kinematic_threshold DOUBLE PRECISION,
    scoring_mode TEXT,
    updated_by TEXT,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 3. Operator-reported missed concealment events from saved recordings
CREATE TABLE IF NOT EXISTS missed_events (
    id UUID PRIMARY KEY,
    type TEXT NOT NULL DEFAULT 'missed_event',
    recording_filename TEXT NOT NULL,
    camera_id TEXT NOT NULL,
    timestamp_start DOUBLE PRECISION NOT NULL,
    timestamp_end DOUBLE PRECISION NOT NULL,
    note TEXT,
    reported_by TEXT NOT NULL,
    reported_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
