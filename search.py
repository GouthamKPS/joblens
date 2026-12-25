from psycopg.rows import dict_row

from embeddings import embed_query

MODES = ("vector", "keyword")

def vector_search(conn, vector, no_of_chunks=40):
    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "select set_config('hnsw.ef_search', %s, true)",
            (str(max(no_of_chunks, 40)),),
        )
        cur.execute(
            """
            select c.id as chunk_id,
                   c.job_id,
                   j.title,
                   j.company_name,
                   j.location,
                   c.content,
                   1 - (c.embedding <=> %s) as similarity
            from job_chunks c
            join jobs j on j.id = c.job_id
            order by c.embedding <=> %s
            limit %s
            """,
            (vector, vector, no_of_chunks),
        )
        return cur.fetchall()

def keyword_search(conn, keywords, no_of_chunks=50):
    cleaned = (k.replace('"', " ").strip().lower() for k in keywords)
    keywords = list(dict.fromkeys(k for k in cleaned if k))

    if not keywords:
        return []

    # quoted terms: a multi-word skill becomes a phrase match; terms are OR-ed together
    query_text = " OR ".join(f'"{k}"' for k in keywords)

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            """
            select c.id as chunk_id,
                   c.job_id,
                   j.title,
                   j.company_name,
                   j.location,
                   c.content,
                   ts_rank(c.tsv, q.query) as rank
            from job_chunks c
            join jobs j on j.id = c.job_id
            cross join websearch_to_tsquery('english', %s) as q(query)
            where c.tsv @@ q.query
            order by rank desc, c.id
            limit %s
            """,
            (query_text, no_of_chunks),
        )
        return cur.fetchall()

def collapse_chunks(chunks):
    """Keep only the best (first) chunk per job. Input must already be ranked best-first."""
    seen = set()
    jobs = []
    for chunk in chunks:
        if chunk["job_id"] in seen:
            continue
        seen.add(chunk["job_id"])
        jobs.append(chunk)
    return jobs

if __name__ == "__main__":
    from database import get_connection

    query_text = "Backend developer internship with Python, FastAPI and PostgreSQL"
    keywords = ["python", "fastapi", "postgresql", "sql"]

    with get_connection() as conn:
        for mode in MODES:
            print(f"\n=== {mode} ===")
            if mode == "vector":
                chunks = vector_search(conn, embed_query(query_text))
            else:
                chunks = keyword_search(conn, keywords)
            for i, job in enumerate(collapse_chunks(chunks)[:5], 1):
                print(f"{i}. {job['title']} | {job['company_name']}")
