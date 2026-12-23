"""
Date-filtered retrieval with BM25 and MedCPT.

For every test/dev item, retriever, query variant and filter condition, the top documents are
written to data/processed/rankings_<retriever>.jsonl.

Query variants (built only from sentences that are identical in both versions)
  Q1  sentences before the first result sentence (Q2 if there are none)
  Q2  all identical sentences
  Q3  the 15 terms of Q2 with the highest TF-IDF weight
Conditions
  restricted  documents published before the month of the test article
  no_self     all documents except the test article
  all         all documents

Usage
  python retrieval.py bm25
  python retrieval.py medcpt
"""
import argparse
import json
import os
import re
from collections import Counter

import numpy as np

CONDITIONS = ("restricted", "no_self", "all")
TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOPWORDS = set(
    "a an and are as at be been but by can could did do does for from had has have how if in into is it its "
    "may more most no not of on or our such than that the their then there these they this those through to "
    "was we were what when where whether which while who will with within would between both during also".split())


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def tokenize(text):
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, texts, k1=1.2, b=0.75):
        from scipy.sparse import csc_matrix
        self.vocab = {}
        rows, cols, tfs, lengths = [], [], [], []
        for i, text in enumerate(texts):
            counts = Counter(tokenize(text))
            lengths.append(sum(counts.values()))
            for term, tf in counts.items():
                rows.append(i)
                cols.append(self.vocab.setdefault(term, len(self.vocab)))
                tfs.append(tf)
        n, rows, cols = len(texts), np.array(rows), np.array(cols)
        tfs, lengths = np.array(tfs, dtype=float), np.array(lengths, dtype=float)
        df = np.bincount(cols, minlength=len(self.vocab))
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        weight = self.idf[cols] * tfs * (k1 + 1) / (tfs + k1 * (1 - b + b * lengths[rows] / lengths.mean()))
        self.matrix = csc_matrix((weight, (rows, cols)), shape=(n, len(self.vocab)))

    def scores(self, query):
        counts = Counter(t for t in tokenize(query) if t in self.vocab)
        q = np.zeros(len(self.vocab))
        for term, tf in counts.items():
            q[self.vocab[term]] = tf
        return self.matrix @ q

    def top_terms(self, text, n):
        counts = Counter(t for t in tokenize(text) if t in self.vocab)
        return sorted(counts, key=lambda t: (-counts[t] * self.idf[self.vocab[t]], t))[:n]


def build_queries(item, bm25, n_terms):
    q2 = item["context"]
    return {"Q1": item["background"] or q2, "Q2": q2, "Q3": " ".join(bm25.top_terms(q2, n_terms))}


def allowed(condition, dates, pmids, test_pmid, test_month):
    """Boolean mask of the documents that may be retrieved. Dates are YYYY-MM strings."""
    if condition == "restricted":
        return dates < test_month
    if condition == "no_self":
        return pmids != test_pmid
    return np.ones(len(pmids), dtype=bool)


def rank(scores, mask, depth):
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(-scores[idx], kind="stable")][:depth]
    return order


def medcpt_scores(docs, queries, cfg, cache):
    """Dot product of MedCPT [CLS] embeddings (Jin et al., 2023)."""
    import torch
    from transformers import AutoModel, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"

    def encode(name, inputs):
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModel.from_pretrained(name, torch_dtype=torch.float16 if device == "cuda" else None)
        model = model.to(device).eval()
        order = sorted(range(len(inputs)), key=lambda i: len(str(inputs[i])))
        out = [None] * len(inputs)
        for i in range(0, len(order), cfg["batch_size"]):
            part = order[i:i + cfg["batch_size"]]
            enc = tok([inputs[j] for j in part], truncation=True, padding=True,
                      max_length=cfg["max_length"], return_tensors="pt").to(device)
            with torch.no_grad():
                emb = model(**enc).last_hidden_state[:, 0].float().cpu().numpy()
            for j, e in zip(part, emb):
                out[j] = e
        return np.stack(out)

    pmids = np.array([d["pmid"] for d in docs])
    doc_emb = None
    if os.path.exists(cache):
        saved = np.load(cache)
        if np.array_equal(saved["pmids"], pmids):
            doc_emb = saved["emb"]
    if doc_emb is None:
        doc_emb = encode(cfg["article_encoder"], [[d["title"], d["abstract"]] for d in docs])
        np.savez(cache, emb=doc_emb, pmids=pmids)
    return encode(cfg["query_encoder"], queries) @ doc_emb.T


def main(retriever, config):
    cfg = json.load(open(config, encoding="utf-8"))
    data, rcfg = cfg["paths"]["processed"], cfg["retrieval"]
    docs = read_jsonl(f"{data}/corpus.jsonl")
    items = read_jsonl(f"{data}/test.jsonl") + read_jsonl(f"{data}/dev.jsonl")
    labels = json.load(open(f"{data}/relevance.json", encoding="utf-8"))
    pmids = np.array([d["pmid"] for d in docs])
    dates = np.array([d["date"] for d in docs])
    month = dict(zip(pmids, dates))
    bm25 = BM25([d["title"] + " " + d["abstract"] for d in docs], **rcfg["bm25"])

    keys, queries = [], []
    for item in items:
        for name, q in build_queries(item, bm25, rcfg["tfidf_terms"]).items():
            keys.append((item["id"], name))
            queries.append(q)
    dense = medcpt_scores(docs, queries, rcfg["medcpt"], f"{data}/medcpt.npz") if retriever == "medcpt" else None

    with open(f"{data}/rankings_{retriever}.jsonl", "w", encoding="utf-8") as f:
        for n, ((item_id, name), query) in enumerate(zip(keys, queries)):
            scores = bm25.scores(query) if dense is None else dense[n]
            pmid = labels[item_id]["pmid"]
            if pmid not in month:
                raise ValueError(f"{item_id}: test article is not in the corpus, so it has no date")
            for condition in CONDITIONS:
                top = rank(scores, allowed(condition, dates, pmids, pmid, month[pmid]), rcfg["depth"])
                f.write(json.dumps({"id": item_id, "query": name, "condition": condition,
                                    "pmids": pmids[top].tolist(),
                                    "scores": [round(float(s), 4) for s in scores[top]]}) + "\n")
    print(f"{retriever}: {len(keys) * len(CONDITIONS)} rankings written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("retriever", choices=["bm25", "medcpt"])
    ap.add_argument("--config", default="config.json")
    a = ap.parse_args()
    main(a.retriever, a.config)
