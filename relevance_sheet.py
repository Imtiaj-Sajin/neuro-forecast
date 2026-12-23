"""
Sheet for the hand-judged relevance of the top-5 documents of 50 queries.

Queries: all test and dev items without a cited reference in the corpus, filled up to 50 with a
random sample of the other test items. Documents: top 5 of one retriever, time-restricted, query Q2,
in random order so that the rank is hidden from the judge.

Usage: python relevance_sheet.py            writes data/processed/relevance_sheet.csv
Scale: 2 = same specific question or finding, useful for predicting the result
       1 = same general topic, but not informative about the result
       0 = not relevant
"""
import csv
import json
import os
import random

from retrieval import read_jsonl

DATA, N, K, SEED, RETRIEVER = "data/processed", 50, 5, 13, "medcpt"

if __name__ == "__main__":
    out = f"{DATA}/relevance_sheet.csv"
    if os.path.exists(out):
        raise SystemExit(f"{out} exists already; it may contain judgements, so it is not overwritten")
    labels = json.load(open(f"{DATA}/relevance.json", encoding="utf-8"))
    items = {r["id"]: r for s in ("test", "dev") for r in read_jsonl(f"{DATA}/{s}.jsonl")}
    corpus = {d["pmid"]: d for d in read_jsonl(f"{DATA}/corpus.jsonl")}
    ranks = {r["id"]: r["pmids"][:K] for r in read_jsonl(f"{DATA}/rankings_{RETRIEVER}.jsonl")
             if r["query"] == "Q2" and r["condition"] == "restricted"}
    rng = random.Random(SEED)
    chosen = [i for i in items if not labels[i]["refs_in_corpus"]]
    rest = [i for i in items if i.startswith("test") and labels[i]["refs_in_corpus"]]
    print(f"{len(chosen)} items without cited references in the corpus, {N - len(chosen)} sampled from the others")
    chosen += rng.sample(rest, N - len(chosen))
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "pmid", "relevance_0_1_2", "study_background", "retrieved_title", "retrieved_abstract"])
        for i in chosen:
            pmids = list(ranks[i])
            rng.shuffle(pmids)
            for p in pmids:
                w.writerow([i, p, "", items[i]["context"], corpus[p]["title"], corpus[p]["abstract"]])
    print(f"wrote {out}")
