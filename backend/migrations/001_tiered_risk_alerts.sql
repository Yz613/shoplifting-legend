-- Add tiered risk telemetry and operator intervention columns to Supabase alerts table.
-- Safe defaults ensure existing history rows continue to load without migration errors.

ALTER TABLE alerts
    ADD COLUMN IF NOT EXISTS severity TEXT NOT NULL DEFAULT 'critical',
    ADD COLUMN IF NOT EXISTS risk_trend TEXT NOT NULL DEFAULT 'stable',
    ADD COLUMN IF NOT EXISTS intervention_status TEXT NOT NULL DEFAULT 'none';
