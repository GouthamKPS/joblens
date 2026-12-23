import pandas as pd

from chunking import build_chunk_texts
from database import get_connection, replace_chunks, upsert_job
from embeddings import embed_texts

JOB_COLUMNS = [
    "source", "external_id", "title", "company_name", "location", "remote_allowed",
    "experience_level", "work_type", "salary_min", "salary_max", "pay_period", "url",
    "description", "listed_at", "expires_at", "content_hash",
]

def load_jobs(path):
    df = pd.read_csv(path, dtype={"external_id":str})
    df = df[JOB_COLUMNS].astype(object)
    df = df.where(pd.notna(df),None)
    return df.to_dict("records")

def ingest_batch(conn,jobs):
    pending = []
    skipped = 0

    with conn.cursor() as cur:
        for job in jobs:
            job_id = upsert_job(cur,job)
            if job_id is None:
                skipped += 1
                continue
            pending.append((job_id, build_chunk_texts(job["title"],job["description"])))

        all_texts = [t for _, texts in pending for t in texts]
        all_vectors = embed_texts(all_texts) if all_texts else []

        pos = 0
        for job_id, texts in pending:
            replace_chunks(cur, job_id, texts, all_vectors[pos: pos + len(texts)])
            pos += len(texts)

    conn.commit()
    return len(pending), skipped, len(all_texts)

def main():
    jobs = load_jobs("jobs.csv")

    with get_connection() as conn:
        written, skipped, chunks = ingest_batch(conn,jobs)

    print(f"Written {written}, skipped {skipped}, chunks {chunks}")

if __name__ == "__main__":
    main()