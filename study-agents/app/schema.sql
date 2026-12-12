-- ============================================================================
-- Agentic Study Material & Quiz Generator - SQLite schema
-- ============================================================================
CREATE TABLE IF NOT EXISTS jobs (
    id           TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    status       TEXT NOT NULL,   -- uploaded|running|awaiting_teacher|finalized|rejected|failed|delivered|closed
    options_json TEXT NOT NULL DEFAULT '{}',
    error        TEXT,
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL REFERENCES jobs(id),
    filename    TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    pages       INTEGER,
    n_chunks    INTEGER,
    role        TEXT NOT NULL DEFAULT 'notes',   -- notes | syllabus (syllabus is read by the Planning Agent, not indexed as evidence)
    uploaded_at TEXT NOT NULL
);

-- Every indexed chunk, with the metadata needed for citations.
CREATE TABLE IF NOT EXISTS chunks (
    job_id  TEXT NOT NULL REFERENCES jobs(id),
    sid     TEXT NOT NULL,        -- stable source id, e.g. S12 (what agents cite)
    doc     TEXT NOT NULL,
    page    INTEGER,              -- NULL for formats without pages (txt/md/docx)
    section TEXT,
    text    TEXT NOT NULL,
    PRIMARY KEY (job_id, sid)
);

CREATE TABLE IF NOT EXISTS content_versions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id       TEXT NOT NULL REFERENCES jobs(id),
    version      INTEGER NOT NULL,
    notes_json   TEXT NOT NULL,
    quiz_json    TEXT NOT NULL,
    plan_json    TEXT NOT NULL DEFAULT '{}',   -- topics, study plan, limitations (part of the approved package + hash)
    created_by   TEXT NOT NULL,   -- quiz_creator|revision|teacher_modification|teacher_removal|...
    note         TEXT,
    content_hash TEXT NOT NULL,   -- sha256 of notes+quiz; approvals are bound to this
    created_at   TEXT NOT NULL,
    UNIQUE (job_id, version)
);

CREATE TABLE IF NOT EXISTS review_findings (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id     TEXT NOT NULL REFERENCES jobs(id),
    version    INTEGER NOT NULL,
    round      INTEGER NOT NULL,
    item_id    TEXT NOT NULL,
    source     TEXT NOT NULL,     -- programmatic|reviewer|specialist|resolution
    verdict    TEXT NOT NULL,     -- supported|unsupported|incorrect_answer|contradiction|ambiguous
    severity   TEXT NOT NULL DEFAULT 'info',   -- info|warning|error
    detail     TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS conflicts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id      TEXT NOT NULL REFERENCES jobs(id),
    version     INTEGER NOT NULL,
    kind        TEXT NOT NULL,    -- agent_disagreement|source_conflict|specialist_unavailable
    detail_json TEXT NOT NULL,
    status      TEXT NOT NULL,    -- resolved|unresolved
    resolution  TEXT,
    created_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS a2a_calls (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id        TEXT NOT NULL REFERENCES jobs(id),
    agent_url     TEXT NOT NULL,
    task_id       TEXT,
    request_json  TEXT,
    response_json TEXT,
    status        TEXT NOT NULL,  -- completed|failed
    latency_ms    INTEGER,
    specialist_pid INTEGER,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS revisions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id     TEXT NOT NULL REFERENCES jobs(id),
    round      INTEGER NOT NULL,
    kind       TEXT NOT NULL,     -- auto_revision|teacher_modification
    summary    TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id          TEXT NOT NULL REFERENCES jobs(id),
    status          TEXT NOT NULL CHECK (status IN ('approved','rejected','modifications_requested')),
    reviewer        TEXT,
    comments        TEXT,
    content_version INTEGER NOT NULL,
    content_hash    TEXT NOT NULL,
    remove_flagged  INTEGER NOT NULL DEFAULT 0,
    decided_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS final_outputs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id          TEXT NOT NULL UNIQUE REFERENCES jobs(id),
    content_version INTEGER NOT NULL,
    content_hash    TEXT NOT NULL,
    notes_json      TEXT NOT NULL,
    quiz_json       TEXT NOT NULL,
    plan_json       TEXT NOT NULL DEFAULT '{}',
    finalized_at    TEXT NOT NULL,
    stored_path     TEXT,         -- filled by n8n through /store-result
    stored_at       TEXT
);

-- Programmatic enforcement: a final output can only exist if the LATEST approval
-- for the job is 'approved' AND was granted on byte-identical content.
CREATE TRIGGER IF NOT EXISTS trg_final_requires_approval
BEFORE INSERT ON final_outputs
WHEN NOT EXISTS (
    SELECT 1 FROM approvals a
     WHERE a.job_id = NEW.job_id
       AND a.status = 'approved'
       AND a.content_hash = NEW.content_hash
       AND a.id = (SELECT MAX(id) FROM approvals WHERE job_id = NEW.job_id)
)
BEGIN
    SELECT RAISE(ABORT, 'finalization requires the latest approval of identical content');
END;

CREATE TABLE IF NOT EXISTS deliveries (
    id                   INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id               TEXT NOT NULL REFERENCES jobs(id),
    recipient            TEXT NOT NULL,
    token                TEXT NOT NULL UNIQUE,   -- unique marker in subject/body used to find the mail
    n8n_status           TEXT,                   -- what n8n REPORTED (not trusted as proof)
    n8n_execution_id     TEXT,
    triggered_at         TEXT NOT NULL,
    verified             INTEGER NOT NULL DEFAULT 0,   -- set only by the independent mailbox check
    verified_at          TEXT,
    mailbox_message_id   TEXT,
    verification_detail  TEXT
);

CREATE TABLE IF NOT EXISTS job_events (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    job_id    TEXT NOT NULL,
    ts        TEXT NOT NULL,
    node      TEXT,
    level     TEXT NOT NULL DEFAULT 'info',
    message   TEXT NOT NULL,
    data_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_job ON job_events(job_id, id);
CREATE INDEX IF NOT EXISTS idx_findings_job ON review_findings(job_id, version);
