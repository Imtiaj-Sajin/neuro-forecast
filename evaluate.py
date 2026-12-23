"""
Compute all result tables from the saved runs. No model is needed.

Usage: python evaluate.py --split test
Writes outputs/<split>_scores.csv     one row per run and scoring span
       outputs/<split>_summary.csv    mean and standard deviation over the query variants
       outputs/<split>_retrieval.csv  Recall@k, MRR and self-retrieval rate
       outputs/<split>_bm25_support.csv  non-LLM baseline
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from retrieval import BM25, read_jsonl

BOOT, SEED = 10000, 13


def ci(values):
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(SEED).integers(0, len(v), (BOOT, len(v)))
    return np.percentile(v[idx].mean(axis=1), [2.5, 97.5])


def mcnemar(x, y):
    """Exact two-sided McNemar test on paired correctness."""
    from scipy.stats import binomtest
    b, c = int(np.sum(x & ~y)), int(np.sum(~x & y))
    return binomtest(b, b + c, 0.5).pvalue if b + c else 1.0


def auroc(correct, confidence):
    from scipy.stats import rankdata
    n1, n0 = int(correct.sum()), int((~correct).sum())
    if not n1 or not n0:
        return float("nan")
    return (rankdata(confidence)[correct].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def quintiles(correct, confidence):
    return [round(100 * float(correct[p].mean()), 1) for p in np.array_split(np.argsort(confidence, kind="stable"), 5)]


def margins(rows, span):
    out = {}
    for r in rows:
        a, b = r["original"], r["altered"]
        # a pure insertion or deletion leaves one version without differing tokens
        s = "result" if a[span] is None or b[span] is None else span
        out[r["id"]] = a[s] - b[s]
    return out


def scores_table(cfg, split, n_items):
    table = []
    for folder in sorted(glob.glob(os.path.join(cfg["paths"]["runs"], "*", split))):
        model = os.path.basename(os.path.dirname(folder))
        runs = {os.path.basename(p)[:-6]: read_jsonl(p) for p in glob.glob(os.path.join(folder, "*.jsonl"))}
        for name, rows in sorted(runs.items()):
            if len(rows) != n_items:
                print(f"skipped, incomplete ({len(rows)}/{n_items}): {model} {name}")
                continue
            if name.startswith("prompted"):
                correct = np.array([r["correct"] for r in rows])
                lo, hi = ci(correct)
                table.append({"model": model, "run": name, "span": "", "accuracy": 100 * correct.mean(),
                              "ci_low": 100 * lo, "ci_high": 100 * hi,
                              "unparseable": sum(r["choice"] is None for r in rows)})
                continue
            for span in ("result", "diff", "whole"):
                m = margins(rows, span)
                ids = sorted(m)
                d = np.array([m[i] for i in ids])
                correct, conf = d > 0, np.abs(d)
                lo, hi = ci(correct)
                row = {"model": model, "run": name, "span": span, "accuracy": 100 * correct.mean(),
                       "ci_low": 100 * lo, "ci_high": 100 * hi, "errors": int((~correct).sum()),
                       "auroc": auroc(correct, conf), "quintile_accuracy": quintiles(correct, conf),
                       "truncated": sum(r["truncated"] for r in rows)}
                if name != "k0" and len(runs.get("k0", [])) == n_items:
                    base = margins(runs["k0"], span)
                    b = np.array([base[i] > 0 for i in ids])
                    g = correct.astype(float) - b
                    glo, ghi = ci(g)
                    row.update(gain=100 * g.mean(), gain_low=100 * glo, gain_high=100 * ghi, p_mcnemar=mcnemar(correct, b))
                table.append(row)
    return pd.DataFrame(table)


def summary_table(scores):
    s = scores.copy()
    parts = s["run"].str.extract(r"^(?P<retriever>bm25|medcpt|rerank)_(?P<query>Q\d)_(?P<condition>\w+?)_k(?P<k>\d+)$")
    s = pd.concat([s, parts], axis=1).dropna(subset=["retriever"])
    if s.empty:
        return s
    g = s.groupby(["model", "span", "retriever", "condition", "k"])
    return g.agg(variants=("query", "nunique"), accuracy_mean=("accuracy", "mean"), accuracy_std=("accuracy", "std"),
                 auroc_mean=("auroc", "mean")).reset_index()


def retrieval_table(cfg, split):
    data, table = cfg["paths"]["processed"], []
    labels = json.load(open(f"{data}/relevance.json", encoding="utf-8"))
    for retriever in ("bm25", "medcpt", "rerank"):
        path = f"{data}/rankings_{retriever}.jsonl"
        if not os.path.exists(path):
            continue
        df = pd.DataFrame([r for r in read_jsonl(path) if r["id"].startswith(split)])
        for (cond, query), part in df.groupby(["condition", "query"]):
            row = {"retriever": retriever, "condition": cond, "query": query}
            pairs = [(set(labels[i]["refs_in_corpus"]), p) for i, p in zip(part["id"], part["pmids"])]
            pairs = [(g, p) for g, p in pairs if g]
            row["items_with_refs"] = len(pairs)
            for k in (1, 3, 5, 10):
                row[f"recall@{k}"] = np.mean([len(g & set(p[:k])) / len(g) for g, p in pairs])
            row["mrr@100"] = np.mean([next((1 / (i + 1) for i, x in enumerate(p) if x in g), 0) for g, p in pairs])
            for k in (1, 5):
                row[f"self_in_top{k}"] = np.mean([labels[i]["pmid"] in p[:k] for i, p in zip(part["id"], part["pmids"])])
            table.append(row)
    return pd.DataFrame(table)


def bm25_support(cfg, split, k=5):
    """Choose the version whose result sentences have the higher BM25 score against the retrieved abstracts."""
    data = cfg["paths"]["processed"]
    docs = read_jsonl(f"{data}/corpus.jsonl")
    pos = {d["pmid"]: i for i, d in enumerate(docs)}
    bm25 = BM25([d["title"] + " " + d["abstract"] for d in docs], **cfg["retrieval"]["bm25"])
    items = {r["id"]: r for r in read_jsonl(f"{data}/{split}.jsonl")}
    full = {i: [bm25.scores(" ".join(it[f"{v}_sents"][j] for j in it[f"result_idx_{v}"]))
                for v in ("original", "altered")] for i, it in items.items()}
    table = []
    for retriever in ("bm25", "medcpt", "rerank"):
        path = f"{data}/rankings_{retriever}.jsonl"
        if not os.path.exists(path):
            continue
        df = pd.DataFrame([r for r in read_jsonl(path) if r["id"] in items])
        for (cond, query), part in df.groupby(["condition", "query"]):
            d = np.array([np.subtract(*[s[[pos[p] for p in pm[:k]]].sum() for s in full[i]])
                          for i, pm in zip(part["id"], part["pmids"])])
            tie = np.abs(d) < 1e-9
            credit = np.where(tie, 0.5, d > 0)  # a tie is a coin flip
            lo, hi = ci(credit)
            table.append({"retriever": retriever, "condition": cond, "query": query, "k": k,
                          "accuracy": 100 * credit.mean(), "ci_low": 100 * lo, "ci_high": 100 * hi, "ties": int(tie.sum())})
    return pd.DataFrame(table)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--config", default="config.json")
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    n = len(read_jsonl(f'{cfg["paths"]["processed"]}/{a.split}.jsonl'))
    scores = scores_table(cfg, a.split, n)
    tables = {"retrieval": retrieval_table(cfg, a.split), "bm25_support": bm25_support(cfg, a.split)}
    if not scores.empty:
        tables.update(scores=scores, summary=summary_table(scores))
    for name, t in tables.items():
        t.round(4).to_csv(f"outputs/{a.split}_{name}.csv", index=False)
        print(f"\n{name}\n{t.round(3).to_string(index=False)}")
