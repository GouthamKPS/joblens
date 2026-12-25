"""Resume PDF -> profile -> search requests -> ranked jobs.

Usage:  python run_pipeline.py my_resume.pdf
"""
import sys

from database import get_connection
from matching import search_for_profile
from parse_resume import parse_resume


def main(pdf_path):
    profile = parse_resume(pdf_path)
    print("PROFILE\n" + profile.model_dump_json(indent=2))

    with get_connection() as conn:
        queries, jobs = search_for_profile(conn, profile)

    print("\nSEARCH REQUESTS")
    for i, q in enumerate(queries):
        print(f"[q{i}] role={q['role']}\n     text: {q['query_text']}\n     keywords: {q['keywords']}")

    print(f"\nTOP {len(jobs)} JOBS")
    for rank, job in enumerate(jobs, start=1):
        print(f"\n{rank}. {job['title']} | {job['company_name']} | {job['location']}  (rrf {job['rrf_score']:.4f})")
        print(f"   found by: {job['by_query']}")
        snippet = job["evidence"][0]["content"].split("\n", 1)[-1][:200].replace("\n", " ")
        print(f"   evidence: {snippet}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample_resume.pdf")