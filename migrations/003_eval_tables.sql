-- Eval runs (task 8.4): one row per run of the golden set, one row per question.
-- Kept forever, so any two runs can be compared later (e.g. before/after a change).

CREATE TABLE eval_runs (
    id            SERIAL PRIMARY KEY,
    started_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at   TIMESTAMPTZ,
    mode          TEXT        NOT NULL CHECK (mode IN ('retrieval', 'full')),
    label         TEXT,                   -- short name, e.g. 'baseline' or 'glm-5.3-flash'
    config        JSONB       NOT NULL,   -- every setting that affects results, incl. overrides
    golden_file   TEXT        NOT NULL,
    n_questions   INTEGER     NOT NULL,
    totals        JSONB,                  -- the summary metrics (recall@10, mrr, faithfulness...)
    cost_usd      NUMERIC(10, 4)
);

CREATE TABLE eval_results (
    run_id             INTEGER NOT NULL REFERENCES eval_runs (id) ON DELETE CASCADE,
    question_id        TEXT    NOT NULL,       -- e.g. 'q042'
    question           TEXT    NOT NULL,
    subreddit          TEXT    NOT NULL,
    expected_thread    TEXT    NOT NULL,
    -- Retrieval
    rank               INTEGER,                -- expected thread's position; NULL = not found
    in_context         BOOLEAN NOT NULL,
    retrieved_threads  TEXT[]  NOT NULL,       -- top 10 threads, for looking at misses later
    -- Answer (NULL in retrieval-only runs)
    answer             TEXT,
    refused            BOOLEAN,
    cited              INTEGER[],
    invalid_citations  INTEGER[],
    faithfulness       REAL,                   -- NULL for refusals
    citation_accuracy  REAL,
    relevance          REAL,                   -- 0-1
    claims             JSONB,                  -- judge's per-claim verdicts
    cost_usd           NUMERIC(10, 5),
    seconds            REAL,                   -- answer + judging time
    error              TEXT,                   -- set if this question failed; the run goes on
    PRIMARY KEY (run_id, question_id)
);
