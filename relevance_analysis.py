"""
Summary of the relevance judgements for the top-5 MedCPT documents (Q2, time-restricted).

outputs/relevance_llm.csv holds labels made by a language model. outputs/relevance_human.csv holds the
author's scores for a sample of the pairs: the first score, made without seeing the model's label, and
the score after a second look, made with the label known. The practice pair is left out.
Development and test items can come from the same article; the per-study rows keep one item per article.

Usage: python relevance_analysis.py      writes outputs/relevance_summary.csv
"""
import json

import numpy as np
import pandas as pd


def kappa(a, b, weighted=True):
    """Cohen's kappa for labels 0/1/2, with quadratic weights by default."""
    o = np.zeros((3, 3))
    for x, y in zip(a, b):
        o[int(x), int(y)] += 1
    o /= o.sum()
    e = np.outer(o.sum(1), o.sum(0))
    i, j = np.indices((3, 3))
    w = (i - j) ** 2 if weighted else (i != j).astype(float)
    return 1 - (w * o).sum() / (w * e).sum()


def summarise(d):
    q = d.groupby("item")["relevance"]
    return {"queries": q.ngroups, "documents": len(d), **{f"share_{v}": (d["relevance"] == v).mean() for v in (0, 1, 2)},
            "precision@5_topical": (d["relevance"] >= 1).mean(), "precision@5_specific": (d["relevance"] == 2).mean(),
            "queries_with_specific": (q.max() == 2).mean(), "queries_with_none": (q.max() == 0).mean()}


if __name__ == "__main__":
    labels = json.load(open("data/processed/relevance.json", encoding="utf-8"))
    d = pd.read_csv("outputs/relevance_llm.csv", dtype={"pmid": str})
    d["study"] = [labels[i]["pmid"] for i in d["item"]]
    d["has_refs"] = [bool(labels[i]["refs_in_corpus"]) for i in d["item"]]
    first = d.sort_values("item", key=lambda s: ~s.str.startswith("test"), kind="stable").groupby("study")["item"].first()
    one = d[d["item"].isin(first)]
    rows = {"all": d, "per study": one, "per study, no cited reference in corpus": one[~one["has_refs"]],
            "per study, with cited reference": one[one["has_refs"]]}
    t = pd.DataFrame([{"subset": k, **summarise(v)} for k, v in rows.items()]).round(3)
    t.to_csv("outputs/relevance_summary.csv", index=False)
    print(t.T.to_string())
    dup = d.groupby(["study", "pmid"]).filter(lambda g: len(g) > 1).groupby(["study", "pmid"])
    cross = [(g[g.judge == "a"].relevance.iloc[0], g[g.judge == "b"].relevance.iloc[0]) for _, g in dup if g.judge.nunique() > 1]
    print(f"{dup.ngroups} study-document pairs judged twice, {len(cross)} of them by different judges")
    if cross:
        print(f"  same label {np.mean([a == b for a, b in cross]):.2f}, weighted kappa {kappa(*zip(*cross)):.2f}")
    h = pd.read_csv("outputs/relevance_human.csv", dtype={"pmid": str})
    m = h[h["practice"] == 0].merge(d, on=["item", "pmid"], suffixes=("_human", ""))
    for name, col in (("first scores", "relevance_human"), ("after second look", "relevance_second_look")):
        diff = (m[col] - m["relevance"]).abs()
        print(f"human {name}: {(diff == 0).sum()} of {len(m)} the same, largest difference {diff.max()}, "
              f"weighted kappa {kappa(m[col], m['relevance']):.2f}, "
              f"scored 2: human {(m[col] == 2).sum()}, model {(m['relevance'] == 2).sum()}")
