-- MRAFT Scalable Storage Schema for Supabase (Postgres)
-- Paste into Supabase Dashboard -> SQL Editor -> Run

-- 1. Latest precomputed / cached predictions (one row per ticker)
create table if not exists public.cached_predictions (
    ticker text primary key,
    date text not null,
    signal text not null,
    confidence double precision not null,
    predicted_return double precision not null,
    fusion_weights jsonb not null default '{}'::jsonb,
    ensemble_agreement double precision not null default 0.0,
    kelly_fraction double precision not null default 0.0,
    current_price double precision,
    predicted_price_1d double precision,
    predicted_price_7d double precision,
    regime text,
    source text not null default 'mraft',
    updated_at timestamptz not null default now()
);

create index if not exists idx_cached_predictions_updated_at
    on public.cached_predictions (updated_at desc);

-- 2. Append-only prediction history
create table if not exists public.predictions_history (
    id bigserial primary key,
    timestamp timestamptz not null default now(),
    ticker text not null,
    signal text not null,
    confidence double precision not null,
    predicted_return double precision not null
);

create index if not exists idx_predictions_history_timestamp
    on public.predictions_history (timestamp desc);

-- 3. Multi-user portfolio state (defaults to 'default' user for single-demo mode)
create table if not exists public.portfolios (
    user_id text primary key default 'default',
    cash double precision not null default 100000.0,
    initial_capital double precision not null default 100000.0,
    positions jsonb not null default '{}'::jsonb,
    trade_history jsonb not null default '[]'::jsonb,
    updated_at timestamptz not null default now()
);

-- 4. Social sentiment history
create table if not exists public.social_history (
    id bigserial primary key,
    timestamp timestamptz not null default now(),
    ticker text not null,
    overall_sentiment text not null,
    sentiment_score double precision not null,
    posts_analyzed integer not null default 0
);

create index if not exists idx_social_history_timestamp
    on public.social_history (timestamp desc);

-- Enable Row Level Security (RLS)
alter table public.cached_predictions enable row level security;
alter table public.predictions_history enable row level security;
alter table public.portfolios enable row level security;
alter table public.social_history enable row level security;

-- Public read-only access for precomputed predictions (safe for frontend anon key)
drop policy if exists "Public can read cached predictions" on public.cached_predictions;
create policy "Public can read cached predictions"
    on public.cached_predictions for select
    using (true);

-- Note: service_role key bypasses RLS automatically, so backend & GitHub Actions
-- cron jobs can insert/update/delete all tables securely without exposing write access.
