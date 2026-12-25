"""End to end: resume PDF -> profile -> search requests -> ranked jobs.

Usage:  python run_pipeline.py my_resume.pdf [--no-level]
"""
import sys

from database import get_connection
from matching import search_for_profile
from parse_resume import parse_resume


def main(pdf_path, level_aware=True):
    profile = parse_resume(pdf_path)
    print("PROFILE\n" + profile.model_dump_json(indent=2))

    with get_connection() as conn:
        queries, jobs = search_for_profile(conn, profile, level_aware=level_aware)

    print("\nSEARCH REQUESTS")
    for i, q in enumerate(queries):
        print(f"[q{i}] role={q['role']}\n     text: {q['query_text']}")
    print(f"keywords (shared): {queries[0]['keywords']}")

    print(f"\nTOP {len(jobs)} JOBS (level adjustment {'on' if level_aware else 'off'})")
    for rank, job in enumerate(jobs, start=1):
        note = f"  [{', '.join(job['level_note'])}]" if job["level_note"] else ""
        print(f"\n{rank}. {job['title']} | {job['company_name']} | {job['location']}")
        print(f"   score {job['score']:.4f} (rrf {job['rrf_score']:.4f}){note}")
        print(f"   ranks: {job['ranks']}")
        snippet = job["evidence"][0]["content"].split("\n", 1)[-1][:200].replace("\n", " ")
        print(f"   evidence: {snippet}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    main(args[0] if args else "sample_resume.pdf", level_aware="--no-level" not in sys.argv)