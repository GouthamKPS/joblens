from psycopg.rows import dict_row

def keyword_search(conn, keywords, no_of_chunks=50):
    cleaned = (k.replace('"', " ").strip().lower() for k in keywords)
    keywords = list(dict.fromkeys(k for k in cleaned if k))

    if not keywords:
        return []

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

    keywords = ["python", "fastapi", "postgresql", "sql"]

    with get_connection() as conn:
        jobs = collapse_chunks(keyword_search(conn, keywords))[:5]
        for i, job in enumerate(jobs, 1):
            print(f"{i}. {job['title']} | {job['company_name']} | rank={job['rank']}")
