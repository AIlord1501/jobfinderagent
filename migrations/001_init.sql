-- Milestone 1: initial schema. Idempotent.
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS raw_opportunities (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source TEXT NOT NULL,
    external_id TEXT NOT NULL,
    raw_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    url TEXT,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_raw_source_external UNIQUE (source, external_id)
);

CREATE TABLE IF NOT EXISTS jobs (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    raw_id UUID NOT NULL REFERENCES raw_opportunities(id) ON DELETE CASCADE,
    company_norm TEXT NOT NULL,
    title_norm TEXT NOT NULL,
    location TEXT,
    work_mode TEXT,
    apply_type TEXT,
    contact_target TEXT,
    jd_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    embedding vector(768),
    fit_score INTEGER,
    rubric_json JSONB,
    status TEXT NOT NULL DEFAULT 'new',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_jobs_content_hash ON jobs (content_hash);
CREATE INDEX IF NOT EXISTS ix_jobs_company_title ON jobs (company_norm, title_norm);
CREATE INDEX IF NOT EXISTS ix_jobs_embedding_hnsw ON jobs USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS applications (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    job_id UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    resume_path TEXT,
    cover_note TEXT,
    status TEXT NOT NULL DEFAULT 'draft',
    screenshot_path TEXT,
    gmail_thread_id TEXT,
    submitted_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_applications_job_id ON applications (job_id);

CREATE TABLE IF NOT EXISTS qa_memory (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    question_text TEXT NOT NULL,
    question_embedding vector(768),
    verified_answer TEXT NOT NULL,
    approved_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS ix_qa_embedding_hnsw ON qa_memory USING hnsw (question_embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS email_events (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    gmail_msg_id TEXT NOT NULL UNIQUE,
    thread_id TEXT,
    application_id UUID REFERENCES applications(id) ON DELETE SET NULL,
    category TEXT,
    proposed_slots_json JSONB,
    gmail_draft_id TEXT,
    processed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
