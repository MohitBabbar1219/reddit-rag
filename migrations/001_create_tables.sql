-- Core tables: Reddit threads, their comments, and the chunks we search over.
--
-- IDs are Reddit's own IDs without the type prefix: a post "t3_1abc23" is stored as "1abc23".
-- Usernames are not stored: we don't need them, so we don't keep them.

-- One row per Reddit post (the start of a thread).
CREATE TABLE threads (
    id            TEXT PRIMARY KEY,
    subreddit     TEXT        NOT NULL,          -- lower case, e.g. 'cscareerquestionsin'
    title         TEXT        NOT NULL,
    body          TEXT        NOT NULL DEFAULT '', -- empty for link-only posts
    flair         TEXT,                          -- NULL if the post has no flair
    score         INTEGER     NOT NULL,
    num_comments  INTEGER     NOT NULL,          -- as reported by Reddit, before our filters
    created_utc   TIMESTAMPTZ NOT NULL,
    permalink     TEXT        NOT NULL           -- e.g. '/r/cscareerquestionsIN/comments/1abc23/...'
);

-- One row per comment we kept after cleaning.
CREATE TABLE comments (
    id                 TEXT PRIMARY KEY,
    thread_id          TEXT        NOT NULL REFERENCES threads (id) ON DELETE CASCADE,
    -- The comment this one replies to. NULL = it replies to the post directly.
    -- No foreign key on purpose: the parent may have been filtered out during cleaning.
    parent_comment_id  TEXT,
    body               TEXT        NOT NULL,
    score              INTEGER     NOT NULL,
    created_utc        TIMESTAMPTZ NOT NULL,
    permalink          TEXT        NOT NULL
);

CREATE INDEX comments_thread_id_idx ON comments (thread_id);

-- The units we search over. Each chunk is either a post or a comment (with context added).
-- The same id is used for the matching point in Qdrant.
CREATE TABLE chunks (
    id           UUID PRIMARY KEY,
    thread_id    TEXT        NOT NULL REFERENCES threads (id) ON DELETE CASCADE,
    comment_id   TEXT                 REFERENCES comments (id) ON DELETE CASCADE,
    chunk_type   TEXT        NOT NULL CHECK (chunk_type IN ('post', 'comment')),
    part         SMALLINT    NOT NULL DEFAULT 0,  -- 0, 1, 2... when long text is split
    text         TEXT        NOT NULL,
    -- Copied from the thread so search filters don't need a join:
    subreddit    TEXT        NOT NULL,
    created_utc  TIMESTAMPTZ NOT NULL,

    -- A post chunk has no comment; a comment chunk must have one.
    CHECK ((chunk_type = 'post') = (comment_id IS NULL))
);

CREATE INDEX chunks_thread_id_idx ON chunks (thread_id);
