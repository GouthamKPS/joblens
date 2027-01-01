"""Evaluates retrieval modes (vector / keyword / hybrid) against the labelled pool.

Metrics at k=10:
  hit@10    1 if at least one relevant job is in the top 10
  MRR       1 / rank of the first relevant job (0 if none)
  P@10      relevant jobs in the top 10 / 10
  nDCG@10   graded (0/1/2) ranking quality

"""
import argparse
import csv
import json
import math
import statistics
from collections import Counter, defaultdict

LABELS_CSV = "label_pool_labeled.csv"
QUERIES_JSON = "eval_queries.json"
PROVENANCE_JSON = "pool_provenance.json"
RESULTS_JSON = "eval_results.json"

MODES = ("vector", "keyword", "hybrid")
K = 10
SATURATED_AT = 0.90      


# ---------------------------------------------------------------- loading
def load_labels(path):
    """{query_id: {job_id: grade}} and {query_id: share of pooled jobs that are relevant}"""
    grades = defaultdict(dict)
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            grades[row["query_id"]][int(row["job_id"])] = int(row["grade"])
    pool_relevant = {q: sum(g >= 1 for g in d.values()) / len(d) for q, d in grades.items()}
    return dict(grades), pool_relevant


def rankings_from_provenance(path):
    """{query_id: {mode: [job_id, ...] best first}} rebuilt from the ranks saved by make_pool.py"""
    prov = json.load(open(path, encoding="utf-8"))
    out = {}
    for qid, jobs in prov.items():
        out[qid] = {}
        for mode in MODES:
            ranked = sorted((found[mode], int(job_id)) for job_id, found in jobs.items() if mode in found)
            out[qid][mode] = [job_id for _, job_id in ranked]
    return out


def rankings_live(queries):
    """Run retrieval now. Needs the database and the embedding model."""
    import time
    from make_pool import NO_OF_CHUNKS, with_connection
    from search import hybrid_search

    out, elapsed = {}, defaultdict(list)
    for q in queries:
        out[q["id"]] = {}
        for mode in MODES:
            start = time.perf_counter()
            jobs = with_connection(
                lambda conn: hybrid_search(conn, q["query_text"], q["keywords"], mode=mode,
                                           top_k=K, no_of_chunks=NO_OF_CHUNKS),
                label=f"{q['id']} {mode}",
            )
            elapsed[mode].append(time.perf_counter() - start)
            out[q["id"]][mode] = [j["job_id"] for j in jobs]
        print(f"retrieved {q['id']}", flush=True)
    print("avg seconds per search (includes network):",
          {m: round(statistics.mean(v), 2) for m, v in elapsed.items()})
    return out


# ---------------------------------------------------------------- metrics
def query_metrics(ranked, grades, k=K):
    """Metrics for one query and one mode. `grades` maps job_id -> 0/1/2 for the labelled pool."""
    top = ranked[:k]
    g = [grades.get(job_id, 0) for job_id in top]      

    def binary(threshold):
        rel = [x >= threshold for x in g]
        first = next((i for i, r in enumerate(rel, start=1) if r), None)
        return {
            "hit": float(any(rel)),
            "mrr": 1 / first if first else 0.0,
            "p": sum(rel) / k,
        }

    lenient, strict = binary(1), binary(2)
    dcg = sum(x / math.log2(i + 2) for i, x in enumerate(g))
    ideal = sum(x / math.log2(i + 2) for i, x in enumerate(sorted(grades.values(), reverse=True)[:k]))
    return {
        "hit": lenient["hit"], "mrr": lenient["mrr"], "p": lenient["p"],
        "strict_mrr": strict["mrr"], "strict_p": strict["p"],
        "ndcg": dcg / ideal if ideal else 0.0,
    }


def mean_metrics(per_query, qids):
    keys = ["hit", "mrr", "p", "ndcg", "strict_mrr", "strict_p"]
    return {key: statistics.mean(per_query[q][key] for q in qids) for key in keys} if qids else None


# ---------------------------------------------------------------- reporting
def md_table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def overall_table(results, qids):
    rows = []
    for mode in MODES:
        m = mean_metrics(results[mode], qids)
        rows.append([mode, f"{m['hit']:.2f}", f"{m['mrr']:.2f}", f"{m['p']:.2f}", f"{m['ndcg']:.2f}",
                     f"{m['strict_mrr']:.2f}", f"{m['strict_p']:.2f}"])
    return md_table(["mode", "hit@10", "MRR", "P@10", "nDCG@10", "strict MRR", "strict P@10"], rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="re-run retrieval against the database")
    parser.add_argument("--verbose", action="store_true", help="print the per-query table")
    parser.add_argument("--include-vague", action="store_true", help="include 'vague' queries in the averages")
    args = parser.parse_args()

    queries = json.load(open(QUERIES_JSON, encoding="utf-8"))
    qtype = {q["id"]: q["type"] for q in queries}
    grades, pool_relevant = load_labels(LABELS_CSV)
    rankings = rankings_live(queries) if args.live else rankings_from_provenance(PROVENANCE_JSON)

 
    results = {m: {} for m in MODES}
    unlabelled = Counter()
    for q in queries:
        qid = q["id"]
        for mode in MODES:
            ranked = rankings[qid][mode]
            unlabelled[mode] += sum(1 for j in ranked[:K] if j not in grades[qid])
            results[mode][qid] = query_metrics(ranked, grades[qid])

    included = [q["id"] for q in queries if args.include_vague or q["type"] != "vague"]
    saturated = [q for q in included if pool_relevant[q] >= SATURATED_AT]
    discriminating = [q for q in included if q not in saturated]

    print(f"\nSource of rankings: {'live retrieval' if args.live else PROVENANCE_JSON}")
    print(f"Queries: {len(included)} used ({'incl.' if args.include_vague else 'excl.'} vague) of {len(queries)}")
    if any(unlabelled.values()):
        print(f"WARNING: retrieved jobs with no label (counted as not relevant): {dict(unlabelled)}")

    print(f"\n### Overall ({len(included)} queries)\n")
    print(overall_table(results, included))

    print(f"\n### Discriminating queries only ({len(discriminating)} queries where the pool is < {SATURATED_AT:.0%} relevant)\n")
    print(overall_table(results, discriminating))
    print(f"\nSaturated, excluded above: {', '.join(saturated) or 'none'}")

    print("\n### By query type (nDCG@10 / MRR)\n")
    rows = []
    for t in sorted({qtype[q] for q in included}):
        qids = [q for q in included if qtype[q] == t]
        cells = []
        for mode in MODES:
            m = mean_metrics(results[mode], qids)
            cells.append(f"{m['ndcg']:.2f} / {m['mrr']:.2f}")
        rows.append([t, len(qids), *cells])
    print(md_table(["type", "n", *MODES], rows))

    print("\n### Head-to-head on nDCG@10 (queries where the first mode scores higher / equal / lower)\n")
    rows = []
    for a, b in (("hybrid", "vector"), ("hybrid", "keyword"), ("vector", "keyword")):
        diffs = [results[a][q]["ndcg"] - results[b][q]["ndcg"] for q in included]
        win = sum(d > 1e-9 for d in diffs); loss = sum(d < -1e-9 for d in diffs)
        rows.append([f"{a} vs {b}", win, len(diffs) - win - loss, loss])
    print(md_table(["comparison", "wins", "ties", "losses"], rows))

    if args.verbose:
        print("\n### Per query (nDCG@10: vector / keyword / hybrid)\n")
        rows = [[q, qtype[q], f"{pool_relevant[q]:.0%}",
                 *(f"{results[m][q]['ndcg']:.2f}" for m in MODES)] for q in [x["id"] for x in queries]]
        print(md_table(["query", "type", "pool relevant", *MODES], rows))

    json.dump({"source": "live" if args.live else "provenance", "k": K, "per_query": results},
              open(RESULTS_JSON, "w", encoding="utf-8"), indent=1)
    print(f"\nSaved {RESULTS_JSON}")

if __name__ == "__main__":
    main()