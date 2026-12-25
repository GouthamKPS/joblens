"""Turn a ResumeProfile into search requests, run retrieval, adjust for seniority, and rank.

build_queries is a pure function (no database, no model), so it is easy to test.
"""
import re

from collections import OrderedDict

from levels import adjust

MAX_KEYWORDS = 12        # skills sent to the keyword search
MAX_QUERY_SKILLS = 10    # skills written into the text that gets embedded
CANDIDATE_POOL = 100      # jobs kept after fusion, before the seniority adjustment

LEVEL_PHRASES = {
    "internship": "Internship or entry-level",
    "entry-level": "Entry-level",
    "mid-level": "",
    "senior": "Senior",
    "unknown": "",
}

def posting_key(job):
    norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()
    return (norm(job["title"]), norm(job["company_name"]), norm(job["location"]))

def merge_duplicates(jobs):
    """jobs must be sorted best-first; keeps the best copy of each posting and records the others."""
    kept, by_key = [], {}
    for job in jobs:
        key = posting_key(job)
        if key in by_key:
            by_key[key]["duplicate_job_ids"].append(job["job_id"])
            continue
        job["duplicate_job_ids"] = []
        by_key[key] = job
        kept.append(job)
    return kept

def build_queries(profile):
    """One search request per target role: {"role", "query_text", "keywords"}."""
    if not (profile.skills or profile.target_roles or profile.domains):
        raise ValueError("The profile has no skills, roles or domains to search with")

    keywords = list(OrderedDict.fromkeys(s.lower() for s in profile.skills))[:MAX_KEYWORDS]
    level = LEVEL_PHRASES[profile.experience_level]

    queries = []
    for role in profile.target_roles or [""]:       # no roles: a single generic query
        head = " ".join(part for part in (level, role) if part) or "Software role"
        parts = [f"{head}."]
        if profile.skills:
            parts.append(f"Skills: {', '.join(profile.skills[:MAX_QUERY_SKILLS])}.")
        if profile.domains:
            parts.append(f"Interested in: {', '.join(profile.domains)}.")
        queries.append({"role": role or None, "query_text": " ".join(parts), "keywords": keywords})
    return queries


def apply_level_adjustment(conn, jobs, candidate_level):
    """Multiply each job's score by a seniority factor from its title and full description."""
    if not jobs or candidate_level == "unknown":
        for job in jobs:
            job["score"], job["level_note"] = job["rrf_score"], []
        return jobs

    with conn.cursor() as cur:
        cur.execute("select id, description from jobs where id = any(%s::bigint[])",
                    ([j["job_id"] for j in jobs],))
        descriptions = dict(cur.fetchall())

    for job in jobs:
        mult, reasons = adjust(candidate_level, job["title"], descriptions.get(job["job_id"], ""))
        job["score"] = job["rrf_score"] * mult
        job["level_note"] = reasons
    return sorted(jobs, key=lambda j: (-j["score"], j["job_id"]))


def search_for_profile(conn, profile, top_k=10, no_of_chunks=200, level_aware=True):
    """Retrieve and rank jobs for a profile. Returns (queries, jobs).

    One vector search per target role (the roles only change the embedded text), ONE keyword search
    (the keywords are the same for every role), all fused with RRF, then adjusted for seniority.
    """
    from embeddings import embed_query
    from search import collapse_chunks, keyword_search, reciprocal_rank_fusion, vector_search

    queries = build_queries(profile)

    named_lists = {}
    for i, q in enumerate(queries):
        chunks = vector_search(conn, embed_query(q["query_text"]), no_of_chunks)
        named_lists[f"vector_q{i}"] = collapse_chunks(chunks)
    named_lists["keyword"] = collapse_chunks(keyword_search(conn, queries[0]["keywords"], no_of_chunks))

    jobs = merge_duplicates(reciprocal_rank_fusion(named_lists))[:CANDIDATE_POOL]
    if level_aware:
        jobs = apply_level_adjustment(conn, jobs, profile.experience_level)
    else:
        for job in jobs:
            job["score"], job["level_note"] = job["rrf_score"], []
    return queries, jobs[:top_k]