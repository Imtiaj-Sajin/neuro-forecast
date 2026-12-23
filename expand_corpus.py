"""
Wider document sets for the time-restricted condition.

  refs      abstracts of all papers that the test articles cite, from any journal
            -> data/processed/docs_cited_any.jsonl and rankings_cited_any.jsonl (ordered by BM25 for Q2)
  journals  abstracts of 19 more journals, 2010-2023, added to the Journal of Neuroscience corpus
            -> data/processed/docs_multi.jsonl
  rank      BM25 and MedCPT rankings over docs_multi.jsonl
            -> data/processed/rankings_bm25_multi.jsonl and rankings_medcpt_multi.jsonl

Usage: python expand_corpus.py refs | journals | rank
"""
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from prepare_data import EUTILS, parse_articles
from retrieval import BM25, build_queries, medcpt_scores, rank, read_jsonl

DATA = "data/processed"
JOURNALS = ["Neuron", "Nat Neurosci", "Cereb Cortex", "Neuroimage", "J Neurophysiol", "Eur J Neurosci", "J Cogn Neurosci", "Neuroscience", "eNeuro",
            "Hum Brain Mapp", "Brain", "J Physiol", "Glia", "Neuropsychopharmacology"]
# only papers indexed with neurons or brain
GENERAL = ["Elife", "Curr Biol", "Proc Natl Acad Sci U S A", "Nat Commun", "Cell Rep"]
LOCK, LAST = threading.Lock(), [0.0]


def call(endpoint, **params):
    """E-utilities request; all threads together stay below three requests per second."""
    import requests
    for attempt in range(6):
        with LOCK:
            time.sleep(max(0, LAST[0] + 0.36 - time.time()))
            LAST[0] = time.time()
        try:
            r = requests.post(EUTILS + endpoint, data=params, timeout=90)
            if r.status_code == 200 and "<ERROR>" not in r.text[:2000]:
                return r.text
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{endpoint} failed: {params.get('retstart', '')}")


def fetch(jobs):
    """Parsed records of all efetch jobs, without duplicates and records that have no date."""
    docs = {}
    with ThreadPoolExecutor(6) as pool:
        for n, xml in enumerate(pool.map(lambda p: call("efetch.fcgi", db="pubmed", retmode="xml", **p), jobs), 1):
            docs.update({d["pmid"]: d for d in parse_articles(xml) if d["date"]})
            if n % 100 == 0:
                print(f"{n}/{len(jobs)} requests, {len(docs)} documents", flush=True)
    return docs


def write(path, rows):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    os.replace(path + ".tmp", path)


def load():
    cfg = json.load(open("config.json", encoding="utf-8"))["retrieval"]
    labels = json.load(open(f"{DATA}/relevance.json", encoding="utf-8"))
    own = read_jsonl(f"{DATA}/corpus.jsonl")
    return cfg, labels, own, {d["pmid"]: d["date"] for d in own}, read_jsonl(f"{DATA}/test.jsonl")


def refs():
    cfg, labels, own, month, items = load()
    ids = sorted({p for it in items for p in labels[it["id"]]["refs"]})
    docs = fetch([{"id": ",".join(ids[i:i + 200])} for i in range(0, len(ids), 200)])
    known = {d["pmid"] for d in own}
    everything = own + [d for d in docs.values() if d["pmid"] not in known]
    bm25, pos = BM25([d["title"] + " " + d["abstract"] for d in everything], **cfg["bm25"]), {d["pmid"]: i for i, d in enumerate(everything)}
    rows, used = [], set()
    for it in items:
        me = labels[it["id"]]["pmid"]
        s = bm25.scores(build_queries(it, bm25, cfg["tfidf_terms"])["Q2"])
        c = [p for p in set(labels[it["id"]]["refs"]) if p in pos and p != me and everything[pos[p]]["date"] < month[me]]
        c.sort(key=lambda p: (-s[pos[p]], p))
        used.update(c[:10])
        rows.append({"id": it["id"], "query": "Q2", "condition": "restricted", "pmids": c[:10]})
    write(f"{DATA}/docs_cited_any.jsonl", [everything[pos[p]] for p in sorted(used)])
    write(f"{DATA}/rankings_cited_any.jsonl", rows)
    n = np.array([len(r["pmids"][:5]) for r in rows])
    print(f"cited_any: {len(ids)} cited papers, {len(docs)} with abstract; {(n > 0).sum()} items with at least one, {(n == 5).sum()} with five, mean {n.mean():.2f}")


def journals():
    own = load()[2]
    names = " OR ".join(f'"{j}"[ta]' for j in JOURNALS)
    general = " OR ".join(f'"{j}"[ta]' for j in GENERAL)
    jobs = []
    for year in range(2010, 2024):
        # two halves of a year keep every search below the limit of 10,000 records
        for a, b in (("01/01", "06/30"), ("07/01", "12/31")):
            term = f"(({names}) OR (({general}) AND (neurons[mh] OR brain[mh]))) AND hasabstract AND {year}/{a}:{year}/{b}[dp]"
            r = json.loads(call("esearch.fcgi", db="pubmed", term=term, retmode="json", usehistory="y", retmax=0))["esearchresult"]
            assert int(r["count"]) < 10000, (year, r["count"])
            jobs += [{"query_key": r["querykey"], "WebEnv": r["webenv"], "retstart": i, "retmax": 200} for i in range(0, int(r["count"]), 200)]
    print(f"{len(jobs)} requests", flush=True)
    docs, known = fetch(jobs), {d["pmid"] for d in own}
    new = [d for d in docs.values() if d["pmid"] not in known]
    write(f"{DATA}/docs_multi.jsonl", own + new)
    print(f"docs_multi: {len(own)} + {len(new)} documents")


def rankings():
    cfg, labels, own, month, items = load()
    docs = read_jsonl(f"{DATA}/docs_multi.jsonl")
    pmids, dates = np.array([d["pmid"] for d in docs]), np.array([d["date"] for d in docs])
    bm25 = BM25([d["title"] + " " + d["abstract"] for d in docs], **cfg["bm25"])
    q = [(it["id"], name, text) for it in items for name, text in build_queries(it, bm25, cfg["tfidf_terms"]).items()]
    dense = medcpt_scores(docs, [x[2] for x in q], cfg["medcpt"], f"{DATA}/medcpt_multi.npz")
    for name in ("bm25", "medcpt"):
        rows = []
        for n, (item, query, text) in enumerate(q):
            s = bm25.scores(text) if name == "bm25" else dense[n]
            top = rank(s, dates < month[labels[item]["pmid"]], cfg["depth"])
            rows.append({"id": item, "query": query, "condition": "restricted", "pmids": pmids[top].tolist()})
        write(f"{DATA}/rankings_{name}_multi.jsonl", rows)
        print(f"{name}_multi: {len(rows)} rankings", flush=True)


if __name__ == "__main__":
    {"refs": refs, "journals": journals, "rank": rankings}[sys.argv[1]]()
