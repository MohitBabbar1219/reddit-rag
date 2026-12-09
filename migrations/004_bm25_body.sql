-- Task 8.7: BM25 over the chunk's own words, without the comment header.
--
-- Comment chunks start with a header (see ingest/chunk.py, comment_chunks):
--     Thread: <post title>
--     Replying to: <parent comment snippet>
--     <blank line>
--     <the comment itself>
-- The header helps semantic search (context), but for keyword search it lets one
-- thread's title match every comment in it (found in 7.1). `body` is the text with
-- that header removed; post chunks keep their title, which is the post's own words.
-- Computed by Postgres, so ingest needs no change.

ALTER TABLE chunks ADD COLUMN body TEXT GENERATED ALWAYS AS (
    CASE WHEN chunk_type = 'comment'
         THEN regexp_replace(text, E'^(Thread: [^\\n]*\\n)?(Replying to: [^\\n]*\\n)?\\n', '')
         ELSE text
    END
) STORED;

-- One BM25 index per table, so rebuild it with both fields.
-- Which one search uses is the BM25_FIELD setting (text = with header, body = without).
DROP INDEX chunks_bm25_idx;
CREATE INDEX chunks_bm25_idx ON chunks
USING bm25 (
    id,
    (text::pdb.simple('stemmer=english')),
    (body::pdb.simple('stemmer=english')),
    (subreddit::pdb.literal),
    created_utc
);
