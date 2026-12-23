"""
Reranking step: the MedCPT cross-encoder rescores the 100 best time-restricted MedCPT documents.

Usage: python rerank.py
Writes data/processed/rankings_rerank.jsonl, in the same format as retrieval.py.
"""
import argparse
import json

from retrieval import BM25, build_queries, read_jsonl


def main(config):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    cfg = json.load(open(config, encoding="utf-8"))
    data, rcfg = cfg["paths"]["processed"], cfg["retrieval"]
    docs = read_jsonl(f"{data}/corpus.jsonl")
    text = {d["pmid"]: d["title"] + " " + d["abstract"] for d in docs}
    bm25 = BM25(list(text.values()), **rcfg["bm25"])
    queries = {i["id"]: build_queries(i, bm25, rcfg["tfidf_terms"])
               for s in ("test", "dev") for i in read_jsonl(f"{data}/{s}.jsonl")}
    first = [r for r in read_jsonl(f"{data}/rankings_medcpt.jsonl") if r["condition"] == "restricted"]

    name, device = rcfg["medcpt"]["cross_encoder"], "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSequenceClassification.from_pretrained(
        name, torch_dtype=torch.float16 if device == "cuda" else None).to(device).eval()
    rows = []
    for r in first:
        pairs = [[queries[r["id"]][r["query"]], text[p]] for p in r["pmids"]]
        scores = []
        for i in range(0, len(pairs), rcfg["medcpt"]["batch_size"]):
            enc = tok(pairs[i:i + rcfg["medcpt"]["batch_size"]], truncation=True, padding=True,
                      max_length=rcfg["medcpt"]["max_length"], return_tensors="pt").to(device)
            with torch.no_grad():
                scores += model(**enc).logits[:, 0].float().tolist()
        order = sorted(range(len(pairs)), key=lambda i: -scores[i])
        rows.append({"id": r["id"], "query": r["query"], "condition": "restricted",
                     "pmids": [r["pmids"][i] for i in order], "scores": [round(scores[i], 4) for i in order]})
    with open(f"{data}/rankings_rerank.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"rerank: {len(rows)} rankings written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.json")
    main(ap.parse_args().config)
