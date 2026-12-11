-- Migration: Add store_id scoping to Supabase alerts table
-- Run this in the Supabase SQL Editor before deploying multi-store RBAC.

ALTER TABLE public.alerts
    ADD COLUMN IF NOT EXISTS store_id TEXT NOT NULL DEFAULT 'default';

CREATE INDEX IF NOT EXISTS idx_alerts_store_status_timestamp
    ON public.alerts (store_id, status, timestamp DESC);
