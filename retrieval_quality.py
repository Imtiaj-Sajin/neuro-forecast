"""
Relate retrieval quality to scoring accuracy (time-restricted runs, result span). No model is needed.

For items with at least one cited reference in the corpus, every item counts once per query variant:
  1. gain over the no-retrieval run, for items with and without a cited reference in the top k
  2. logistic regression of correctness on Recall@k
Intervals come from a bootstrap over items, which keeps the query variants of an item together.

Usage: python retrieval_quality.py --split test --k 5
Writes outputs/<split>_retrieval_quality.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

from evaluate import margins
from retrieval import read_jsonl

BOOT, SEED = 2000, 13


def logistic_slope(x, y, steps=50):
    """Maximum-likelihood slope of P(y=1) = sigmoid(a + b x), by Newton's method."""
    X, w = np.column_stack([np.ones_like(x), x]), np.zeros(2)
    if x.std() == 0 or y.std() == 0:
        return np.nan
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30)))
        step = np.linalg.solve((X * (p * (1 - p))[:, None]).T @ X + 1e-9 * np.eye(2), X.T @ (y - p))
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w[1]


def analyse(recall, correct, base):
    """Arrays of shape items x variants; returns the statistics of one sample."""
    hit, gain = recall > 0, correct.astype(float) - base
    with_ref = 100 * gain[hit].mean() if hit.any() else np.nan
    without = 100 * gain[~hit].mean() if (~hit).any() else np.nan
    return with_ref, without, with_ref - without, logistic_slope(recall.ravel(), correct.ravel().astype(float))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="test")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--config", default="config.json")
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    data = cfg["paths"]["processed"]
    labels = json.load(open(f"{data}/relevance.json", encoding="utf-8"))
    ids = [r["id"] for r in read_jsonl(f"{data}/{a.split}.jsonl") if labels[r["id"]]["refs_in_corpus"]]
    table = []
    for folder in sorted(glob.glob(os.path.join(cfg["paths"]["runs"], "*", a.split))):
        for retriever in ("bm25", "medcpt", "rerank"):
            paths = [os.path.join(folder, f"{retriever}_{q}_restricted_k{a.k}.jsonl") for q in ("Q1", "Q2", "Q3")]
            if not all(map(os.path.exists, paths)):
                continue
            ranks = {(r["id"], r["query"]): r["pmids"][:a.k] for r in read_jsonl(f"{data}/rankings_{retriever}.jsonl")
                     if r["condition"] == "restricted"}
            recall = np.array([[len(set(ranks[i, q]) & set(labels[i]["refs_in_corpus"])) / len(set(labels[i]["refs_in_corpus"]))
                                for q in ("Q1", "Q2", "Q3")] for i in ids])
            ms = [margins(read_jsonl(p), "result") for p in paths]
            base = margins(read_jsonl(os.path.join(folder, "k0.jsonl")), "result")
            correct = np.array([[m[i] > 0 for m in ms] for i in ids])
            b = np.array([[base[i] > 0] * 3 for i in ids]).astype(float)
            point = analyse(recall, correct, b)
            rng = np.random.default_rng(SEED)
            boot = np.array([analyse(recall[s], correct[s], b[s])
                             for s in rng.integers(0, len(ids), (BOOT, len(ids)))])
            lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
            row = {"model": os.path.basename(os.path.dirname(folder)), "retriever": retriever, "k": a.k,
                   "items": len(ids), "share_with_ref": (recall > 0).mean()}
            for j, name in enumerate(("gain_with_ref", "gain_without_ref", "gain_difference", "recall_log_odds")):
                row.update({name: point[j], f"{name}_low": lo[j], f"{name}_high": hi[j]})
            table.append(row)
    t = pd.DataFrame(table).round(4)
    t.to_csv(f"outputs/{a.split}_retrieval_quality.csv", index=False)
    print(t.T.to_string())
