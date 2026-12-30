"""Builds the labelling file for the retrieval eval."""
import csv
import json
import random
import re
import time

from database import get_connection
from search import MODES, hybrid_search

QUERY_FILE = "eval_queries.json"
POOL_CSV = "label_pool.csv"
PROVENANCE_JSON = "pool_provenance.json"

POOL_DEPTH = 10        
NO_OF_CHUNKS = 80      
SEED = 7


def with_connection(fn, label, retries=3):
    for attempt in range(1, retries + 1):
        try:
            with get_connection() as conn:
                return fn(conn)
        except Exception as e:
            print(f"\n   [{label}] attempt {attempt}/{retries} failed: {type(e).__name__}: {e}", flush=True)
            if attempt == retries:
                raise
            time.sleep(2)


def squash(text, limit):
    return re.sub(r"\s+", " ", text or "").strip()[:limit]


def build_pool(results_by_mode):
    """{mode: [job, ...]} -> {job_id: {"job": job, "found_by": {mode: rank}}}"""
    pool = {}
    for mode, jobs in results_by_mode.items():
        for rank, job in enumerate(jobs, start=1):
            entry = pool.setdefault(job["job_id"], {"job": job, "found_by": {}})
            entry["found_by"][mode] = rank
    return pool


def matched_text(job):
    """Best evidence chunk"""
    content = job["evidence"][0]["content"]
    return squash(content.split("\n", 1)[-1], 350)


def main():
    queries = json.load(open(QUERY_FILE, encoding="utf-8"))
    rows = []
    provenance = {}

    for q in queries:
        results = {}
        for mode in MODES:
            print(f"{q['id']} {mode:<8}...", end=" ", flush=True)
            start = time.perf_counter()
            results[mode] = with_connection(
                lambda conn: hybrid_search(conn, q["query_text"], q["keywords"], mode=mode,
                                           top_k=POOL_DEPTH, no_of_chunks=NO_OF_CHUNKS),
                label=f"{q['id']} {mode}",
            )
            print(f"{time.perf_counter() - start:.1f}s", flush=True)
        pool = build_pool(results)

        def fetch_descriptions(conn):
            with conn.cursor() as cur:
                cur.execute("select id, description from jobs where id = any(%s::bigint[])",
                            (list(pool),))
                return dict(cur.fetchall())

        descriptions = with_connection(fetch_descriptions, label=f"{q['id']} descriptions")

        job_ids = sorted(pool)
        random.Random(f"{SEED}-{q['id']}").shuffle(job_ids)   # hides the ranking order

        for job_id in job_ids:
            job = pool[job_id]["job"]
            rows.append({
                "query_id": q["id"],
                "query_text": q["query_text"],
                "job_id": job_id,
                "title": job["title"],
                "company": job["company_name"],
                "location": job["location"],
                "matched_text": matched_text(job),
                "description_start": squash(descriptions.get(job_id), 600),
                "relevant": "",
            })
        provenance[q["id"]] = {str(j): pool[j]["found_by"] for j in pool}

        sizes = {m: len(r) for m, r in results.items()}
        print(f"{q['id']} [{q['type']:<8}] pool={len(pool):>3}  per-mode={sizes}\n", flush=True)

    with open(POOL_CSV, "w", newline="", encoding="utf-8-sig") as f:  
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    with open(PROVENANCE_JSON, "w", encoding="utf-8") as f:
        json.dump(provenance, f, indent=1)

    print(f"\nWrote {len(rows)} rows to {POOL_CSV}. Fill the 'relevant' column with 1 or 0.")


if __name__ == "__main__":
    main()