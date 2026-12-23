create index if not exists job_chunks_embedding_hnsw
  on job_chunks using hnsw (embedding vector_cosine_ops)
  with (m = 16, ef_construction = 64);
 
analyze job_chunks;