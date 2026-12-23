import argparse
import time

import pandas as pd

from chunking import build_chunk_texts
from database import get_connection, replace_chunks, upsert_job
from embeddings import embed_texts

JOB_COLUMNS = [
    "source", "external_id", "title", "company_name", "location", "remote_allowed",
    "experience_level", "work_type", "salary_min", "salary_max", "pay_period", "url",
    "description", "listed_at", "expires_at", "content_hash",
]

def load_jobs(path,limit=None):
    df = pd.read_csv(path, dtype={"external_id":str})
    if limit:
        df = df.head(limit)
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv",default="jobs.csv")
    parser.add_argument("--limit",type=int,default=None)
    parser.add_argument("--batch-size",type=int,default=50)
    args = parser.parse_args()

    jobs = load_jobs(args.csv, args.limit)
    print(f"Loaded {len(jobs):,} jobs from {args.csv}")

    written = skipped = chunks = 0
    start = time.time()
    with get_connection() as conn:
        for i in range(0,len(jobs),args.batch_size):
            w,s,c = ingest_batch(conn,jobs[i:i+args.batch_size])
            written, skipped, chunks = written + w, skipped + s, chunks + c
            done = min(i + args.batch_size, len(jobs))
            print(f"{done:>6,}/{len(jobs):,} jobs | written {written:,} | skipped {skipped:,} | "
                  f"chunks {chunks:,} | {time.time() - start:,.0f}s")
        print("Done")

if __name__ == "__main__":
    main()