"""Turn a ResumeProfile into search requests, run retrieval, and fuse the results."""
from collections import OrderedDict

MAX_KEYWORDS = 12     
MAX_QUERY_SKILLS = 10   

LEVEL_PHRASES = {
    "internship": "Internship or entry-level",
    "entry-level": "Entry-level",
    "mid-level": "",
    "senior": "Senior",
    "unknown": "",
}


def build_queries(profile):
    """One search request per target role: {"role", "query_text", "keywords"}."""
    if not (profile.skills or profile.target_roles or profile.domains):
        raise ValueError("The profile has no skills, roles or domains to search with")

    keywords = list(OrderedDict.fromkeys(s.lower() for s in profile.skills))[:MAX_KEYWORDS]
    level = LEVEL_PHRASES[profile.experience_level]

    queries = []
    for role in profile.target_roles or [""]:      
        head = " ".join(part for part in (level, role) if part) or "Software role"
        parts = [f"{head}."]
        if profile.skills:
            parts.append(f"Skills: {', '.join(profile.skills[:MAX_QUERY_SKILLS])}.")
        if profile.domains:
            parts.append(f"Interested in: {', '.join(profile.domains)}.")
        queries.append({"role": role or None, "query_text": " ".join(parts), "keywords": keywords})
    return queries


def fuse_job_lists(named_lists, k=60):
    """Reciprocal Rank Fusion over lists of jobs (one list per search request).

    Each job needs job_id, title, company_name, location and evidence (a list of chunk dicts).
    """
    fused = {}
    for name, jobs in named_lists.items():
        for rank, job in enumerate(jobs, start=1):
            entry = fused.setdefault(job["job_id"], {
                "job_id": job["job_id"],
                "title": job["title"],
                "company_name": job["company_name"],
                "location": job["location"],
                "rrf_score": 0.0,
                "by_query": {},     
                "evidence": {},
            })
            entry["rrf_score"] += 1 / (k + rank)
            entry["by_query"][name] = {"rank": rank, "retriever_ranks": job.get("ranks", {})}
            for chunk in job["evidence"]:
                entry["evidence"][chunk["chunk_id"]] = chunk

    results = list(fused.values())
    for job in results:
        job["evidence"] = list(job["evidence"].values())
    return sorted(results, key=lambda j: (-j["rrf_score"], j["job_id"]))


def search_for_profile(conn, profile, top_k=10, per_query_k=20, no_of_chunks=80):
    """Run hybrid search for every query built from the profile and fuse the lists. Returns (queries, jobs)."""
    from search import hybrid_search      

    queries = build_queries(profile)
    named_lists = {}
    for i, q in enumerate(queries):
        named_lists[f"q{i}"] = hybrid_search(conn, q["query_text"], q["keywords"], mode="hybrid",
                                             top_k=per_query_k, no_of_chunks=no_of_chunks)
    return queries, fuse_job_lists(named_lists)[:top_k]