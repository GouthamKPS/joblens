from psycopg.rows import dict_row

from embeddings import embed_query

MODES = ("vector", "keyword", "hybrid")

TEXT_FILTERS = {
    "experience_level": "j.experience_level",
    "work_type": "j.work_type",
    "location": "j.location",
    "company_name": "j.company_name",
}


def build_filters(filters=None):
    """Turns a filters dict into SQL conditions + params. Only whitelisted fields are allowed."""
    conditions = []
    params = []

    if not filters:
        return conditions, params

    for field, value in filters.items():
        if field not in TEXT_FILTERS and field not in ("remote_allowed", "job_ids"):
            raise ValueError(f"Unsupported filter: {field}")

        if value is None:
            continue

        if field == "job_ids":
            conditions.append("j.id = ANY(%s::bigint[])")
            params.append(list(value))
        elif field == "remote_allowed":
            conditions.append("j.remote_allowed = %s")
            params.append(value)
        else:
            conditions.append(f"lower({TEXT_FILTERS[field]}) = lower(%s)")
            params.append(str(value).strip())

    return conditions, params


def vector_search(conn, vector, no_of_chunks=40, filters=None):
    conditions, filter_params = build_filters(filters)
    where_clause = "where " + " AND ".join(conditions) if conditions else ""

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            "select set_config('hnsw.ef_search', %s, true)",
            (str(max(no_of_chunks, 40)),),
        )
        cur.execute(
            f"""
            select c.id as chunk_id,
                   c.job_id,
                   j.title,
                   j.company_name,
                   j.location,
                   c.content,
                   1 - (c.embedding <=> %s) as similarity
            from job_chunks c
            join jobs j on j.id = c.job_id
            {where_clause}
            order by c.embedding <=> %s
            limit %s
            """,
            (vector, *filter_params, vector, no_of_chunks),
        )
        return cur.fetchall()


def keyword_search(conn, keywords, no_of_chunks=50, filters=None):
    cleaned = (k.replace('"', " ").strip().lower() for k in keywords)
    keywords = list(dict.fromkeys(k for k in cleaned if k))

    if not keywords:
        return []

    query_text = " OR ".join(f'"{k}"' for k in keywords)

    conditions, filter_params = build_filters(filters)
    conditions.insert(0, "c.tsv @@ q.query")
    where_clause = " AND ".join(conditions)

    with conn.cursor(row_factory=dict_row) as cur:
        cur.execute(
            f"""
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
            where {where_clause}
            order by rank desc, c.id
            limit %s
            """,
            (query_text, *filter_params, no_of_chunks),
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


def reciprocal_rank_fusion(named_lists, k=60):
    """Fuses ranked job lists using rrf."""
    fused = {}

    for source, ranked_list in named_lists.items():
        for rank, job in enumerate(ranked_list, start=1):
            entry = fused.setdefault(job["job_id"], {
                "job_id": job["job_id"],
                "title": job["title"],
                "company_name": job["company_name"],
                "location": job["location"],
                "rrf_score": 0.0,
                "ranks": {},       
                "scores": {},       # raw rank score
                "evidence": {},
            })
            entry["rrf_score"] += 1 / (k + rank)
            entry["ranks"][source] = rank
            entry["scores"][source] = job.get("similarity", job.get("rank"))
            entry["evidence"][job["chunk_id"]] = {
                "chunk_id": job["chunk_id"],
                "content": job["content"],
            }

    results = list(fused.values())
    for job in results:
        job["evidence"] = list(job["evidence"].values())

    return sorted(results, key=lambda job: (-job["rrf_score"], job["job_id"]))


def hybrid_search(conn, query_text, keywords, mode="hybrid", top_k=10,
                  no_of_chunks=50, rrf_k=60, filters=None):
    """Retrieve jobs. mode is 'vector', 'keyword' or 'hybrid'."""
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode!r} (expected one of {MODES})")

    named_lists = {}

    if mode in ("vector", "hybrid"):
        vector = embed_query(query_text)
        chunks = vector_search(conn, vector, no_of_chunks, filters=filters)
        named_lists["vector"] = collapse_chunks(chunks)

    if mode in ("keyword", "hybrid"):
        chunks = keyword_search(conn, keywords, no_of_chunks, filters=filters)
        named_lists["keyword"] = collapse_chunks(chunks)

    return reciprocal_rank_fusion(named_lists, k=rrf_k)[:top_k]


if __name__ == "__main__":
    from database import get_connection

    query_text = "Backend developer internship with Python, FastAPI and PostgreSQL"
    keywords = ["python", "fastapi", "postgresql", "sql"]

    with get_connection() as conn:
        for mode in MODES:
            print(f"\n=== {mode} ===")
            for i, job in enumerate(hybrid_search(conn, query_text, keywords, mode=mode, top_k=5), 1):
                print(f"{i}. {job['title']} | {job['company_name']} | ranks={job['ranks']}")
