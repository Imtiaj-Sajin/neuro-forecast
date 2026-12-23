"""
Control contexts for the scoring runs, written in the format of retrieval.py (time-restricted only).

  random  documents drawn uniformly from those published before the month of the test article;
          Q1, Q2 and Q3 are three independent draws
  cited   the cited references of the test article that are in the corpus, ordered by BM25 score for Q2.
          It simulates a retriever that returns only cited papers. An item may have fewer than five, or none.

Usage: python controls.py
"""
import json

import numpy as np

from retrieval import BM25, build_queries, read_jsonl

SEED, DEPTH = 13, 10

if __name__ == "__main__":
    cfg = json.load(open("config.json", encoding="utf-8"))
    data, rcfg = cfg["paths"]["processed"], cfg["retrieval"]
    docs = read_jsonl(f"{data}/corpus.jsonl")
    items = read_jsonl(f"{data}/test.jsonl")
    labels = json.load(open(f"{data}/relevance.json", encoding="utf-8"))
    pmids, dates = np.array([d["pmid"] for d in docs]), np.array([d["date"] for d in docs])
    pos = {p: i for i, p in enumerate(pmids)}
    bm25 = BM25([d["title"] + " " + d["abstract"] for d in docs], **rcfg["bm25"])
    rng = np.random.default_rng(SEED)
    rows = {"random": [], "cited": []}
    for it in items:
        earlier = dates < dates[pos[labels[it["id"]]["pmid"]]]
        for q in ("Q1", "Q2", "Q3"):
            pick = rng.choice(np.flatnonzero(earlier), DEPTH, replace=False)
            rows["random"].append({"id": it["id"], "query": q, "condition": "restricted", "pmids": pmids[pick].tolist()})
        scores = bm25.scores(build_queries(it, bm25, rcfg["tfidf_terms"])["Q2"])
        refs = [pos[p] for p in set(labels[it["id"]]["refs_in_corpus"]) if earlier[pos[p]]]
        refs.sort(key=lambda i: (-scores[i], pmids[i]))
        rows["cited"].append({"id": it["id"], "query": "Q2", "condition": "restricted", "pmids": pmids[refs[:DEPTH]].tolist()})
    for name, r in rows.items():
        with open(f"{data}/rankings_{name}.jsonl", "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x) + "\n" for x in r)
    n = np.array([len(r["pmids"][:5]) for r in rows["cited"]])
    print(f"cited: {(n > 0).sum()} items with at least one, {(n == 5).sum()} with five, mean {n.mean():.2f}")
