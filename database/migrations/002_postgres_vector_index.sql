-- HNSW can be created before or after vectors are loaded. For a large initial
-- load, applying this migration after embedding can make ingestion faster.
CREATE INDEX IF NOT EXISTS legal_chunks_embedding_hnsw_idx
ON legal_chunks USING hnsw (embedding vector_cosine_ops)
WHERE embedding IS NOT NULL;
