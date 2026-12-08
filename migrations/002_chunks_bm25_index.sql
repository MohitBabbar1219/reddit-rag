-- BM25 (keyword) search index on chunks, using ParadeDB's pg_search extension.
--
-- Fields in the index:
--   id           the row each search result points back to
--   text         split into words, lower-cased, and stemmed for English
--                ("buyouts" -> "buyout", "refused" -> "refus") so word forms match
--   subreddit    stored as one exact value (not split into words), for filtering
--   created_utc  for date filters
--
-- Filters on subreddit/created_utc run inside the index, together with the search.
--
-- Example query:
--   SELECT id, pdb.score(id) AS bm25
--   FROM chunks
--   WHERE text ||| 'notice period buyout'          -- match ANY of these words
--     AND subreddit === 'cscareerquestionsin'      -- exact match
--   ORDER BY bm25 DESC
--   LIMIT 50;

CREATE EXTENSION IF NOT EXISTS pg_search;

CREATE INDEX chunks_bm25_idx ON chunks
USING bm25 (
    id,
    (text::pdb.simple('stemmer=english')),
    (subreddit::pdb.literal),
    created_utc
);
