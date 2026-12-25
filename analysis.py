"""
All detailed test-set numbers from the saved runs. No model is needed.

Usage: python analysis.py      (after evaluate.py and retrieval_quality.py with --split test)
Writes outputs/analysis.json
  accuracy/     accuracy, gain over no retrieval with 95% bootstrap interval, AUROC of confidence
  span/         the same for the three scoring spans
  k/            accuracy by number of retrieved abstracts
  retrieval/    Recall@k and MRR of the cited references
  support/      BM25 support baseline
  prompted/     prompted baseline
  mcnemar/      exact McNemar tests of restricted retrieval against no retrieval
  errors/       errors by type of change
  margin/       items whose choice changes with retrieval
  quintiles/    accuracy per confidence quintile
  token/        change of the token log-probability around the first changed token
"""
import gzip
import json

import numpy as np
import pandas as pd

from evaluate import SEED, auroc, bm25_support, ci, margins, mcnemar, quintiles, retrieval_table
from retrieval import read_jsonl

CFG = json.load(open("config.json", encoding="utf-8"))
MODELS, ALL_MODELS = ("galactica", "pythia"), ("galactica", "pythia", "mistral")
RETRIEVERS, QUERIES, SPANS = ("bm25", "medcpt", "rerank"), ("Q1", "Q2", "Q3"), ("result", "diff", "whole")
ONE_RUN = ("cited", "cited_any")
CONTEXTS = [("random", "restricted"), *((r, "restricted") for r in ("bm25", "medcpt", "rerank", "cited", "bm25_multi", "medcpt_multi", "cited_any")),
            *((r, c) for c in ("no_self", "all") for r in ("bm25", "medcpt"))]
WIN = 12  # tokens before and after the first changed token
LABELS = json.load(open("data/processed/relevance.json", encoding="utf-8"))
DEV = {v["pmid"] for i, v in LABELS.items() if i.startswith("dev")}
IDS = [r["id"] for r in read_jsonl("data/processed/test.jsonl")]
OUTSIDE = np.array([LABELS[i]["pmid"] not in DEV for i in IDS])
numbers = {}


def load(model, retriever=None, condition="restricted", k=5, span="result"):
    """Margins, items x query variants (one column without retrieval)."""
    names = ["k0"] if retriever is None else [f"{retriever}_{q}_{condition}_k{k}" for q in (("Q2",) if retriever in ONE_RUN else QUERIES)]
    cols = []
    for n in names:
        m = margins(read_jsonl(f"outputs/runs/{model}/test/{n}.jsonl"), span)
        cols.append([m[i] for i in IDS])  # fails if a run is incomplete
    return np.array(cols).T


def stats(m, base, keep=None):
    keep = np.ones(len(m), bool) if keep is None else keep
    c, b = m[keep] > 0, base[keep] > 0
    acc = 100 * c.mean(axis=0)
    gain = 100 * (c.mean(axis=1) - b[:, 0])
    lo, hi = ci(gain)
    return {"mean": acc.mean(), "sd": acc.std(ddof=1) if c.shape[1] > 1 else None, "gain": gain.mean(), "low": lo, "high": hi,
            "auroc": np.mean([auroc(c[:, j], np.abs(m[keep][:, j])) for j in range(c.shape[1])]),
            "runs": [round(float(a), 1) for a in acc]}


def accuracy():
    for m in ALL_MODELS:
        base = load(m)
        for r, c in [(None, None), *CONTEXTS]:
            x = load(m, r, c) if r else base
            for keep, name in ((None, "all_items"), (OUTSIDE, "outside_dev")):
                numbers[f"accuracy/{m}/{r or 'none'}/{c or 'none'}/{name}"] = stats(x, base, keep)
        for span in SPANS:
            base = load(m, span=span)
            for r, c in ((None, None), *(((r, c) for r in ("bm25", "medcpt") for c in ("restricted", "all")) if m in MODELS else ())):
                numbers[f"span/{span}/{m}/{r or 'none'}/{c or 'none'}"] = stats(load(m, r, c, span=span) if r else base, base)
    for m in MODELS:
        for r in ("bm25", "medcpt"):
            for k in (1, 3, 5):
                numbers[f"k/{m}/{r}/{k}"] = stats(load(m, r, k=k), load(m))


def baselines():
    t = retrieval_table(CFG, "test")
    for r in RETRIEVERS:
        p = t[(t.retriever == r) & (t.condition == "restricted")]
        numbers[f"retrieval/{r}"] = {c: [round(float(x), 3) for x in p[c]] for c in ("recall@1", "recall@3", "recall@5", "mrr@100")}
    for (r, c), p in bm25_support(CFG, "test").groupby(["retriever", "condition"]):
        numbers[f"support/{r}/{c}"] = {"mean": p.accuracy.mean(), "sd": p.accuracy.std(), "ties": p.ties.tolist()}
    for m in ALL_MODELS:
        for v in ("v1", "v2", "v3"):
            rows = read_jsonl(f"outputs/runs/{m}/test/prompted_{v}.jsonl")
            numbers[f"prompted/{m}/{v}"] = {"accuracy": 100 * np.mean([r["correct"] for r in rows]),
                                            "answers": pd.Series([str(r["choice"]) for r in rows]).value_counts().to_dict()}
    p = []
    for m in MODELS:
        base = load(m)[:, 0] > 0
        for r in RETRIEVERS:
            for k in ((1, 3, 5) if r != "rerank" else (5,)):
                x = load(m, r, k=k) > 0
                p += [mcnemar(x[:, j], base) for j in range(len(QUERIES))]
    numbers["mcnemar/restricted"] = {"tests": len(p), "below_0.05": sum(x < .05 for x in p), "smallest_holm": min(1, min(p) * len(p))}


def errors():
    """Errors of MedCPT (Q2, k=5, restricted) and of no retrieval by type of change (language-model labels)."""
    from scipy.stats import fisher_exact
    kind = pd.read_csv("outputs/change_types_llm.csv").set_index("item")["change_type"].reindex(IDS).to_numpy()
    wrong = {(m, r): (load(m, r)[:, 1] if r else load(m)[:, 0]) <= 0 for m in MODELS for r in (None, "medcpt")}
    for t in ("direction", "region", "cell_molecule", "time", "other", "all"):
        sel = kind == t if t != "all" else np.ones(len(IDS), bool)
        numbers[f"errors/{t}"] = {"items": sel.sum(), **{f"{m}/{r or 'none'}": w[sel].sum() for (m, r), w in wrong.items()}}
    g, p = wrong["galactica", "medcpt"], wrong["pythia", "medcpt"]
    numbers["errors/overlap"] = {"both": (g & p).sum(), "galactica_only": (g & ~p).sum(), "pythia_only": (p & ~g).sum()}
    for m in MODELS:
        a, b, d = wrong[m, None], wrong[m, "medcpt"], kind == "direction"
        numbers[f"errors/changed/{m}"] = {"fixed": (a & ~b).sum(), "broken": (~a & b).sum(), "kept": (a & b).sum()}
        numbers[f"errors/direction_vs_rest/{m}"] = {"fisher_p": fisher_exact([[b[d].sum(), (~b[d]).sum()], [b[~d].sum(), (~b[~d]).sum()]])[1]}


def confidence():
    for m in MODELS:
        u = load(m)[:, 0]
        for c in ("restricted", "all"):
            v = load(m, "medcpt", c)[:, 1]
            f = (u > 0) != (v > 0)
            numbers[f"margin/{m}/{c}"] = {"changed": f.sum(), "fixed": (f & (v > 0)).sum(), "r": np.corrcoef(u, v)[0, 1]}
        for c in (None, "restricted", "all"):
            x = load(m, "medcpt", c) if c else load(m)
            q = np.array([quintiles(x[:, i] > 0, np.abs(x[:, i])) for i in range(x.shape[1])])
            numbers[f"quintiles/{m}/{c or 'none'}"] = [round(float(v), 1) for v in q.mean(axis=0)]


def aligned(tokens, context, version):
    """log p with the context minus log p without, aligned to the first differing token; items x positions."""
    out = np.full((len(IDS), 2 * WIN + 1), np.nan)
    for i, item in enumerate(IDS):
        a, b = tokens[item, context, version], tokens[item, "none", version]
        if 1 not in a["differs"]:
            continue
        k = a["differs"].index(1)
        for d in range(-WIN, WIN + 1):
            # only tokens of the same unbroken stretch of result text
            if 0 <= k + d < len(a["logp"]) and a["position"][k + d] - a["position"][k] == d:
                out[i, d + WIN] = a["logp"][k + d] - b["logp"][k + d]
    return out


def band(x, n=2000):
    rng = np.random.default_rng(SEED)
    boot = np.array([np.nanmean(x[rng.integers(0, len(x), len(x))], axis=0) for _ in range(n)])
    return np.nanpercentile(boot, [2.5, 97.5], axis=0)


def tokens():
    for model in MODELS:
        with gzip.open(f"outputs/tokens/{model}.jsonl.gz", "rt", encoding="utf-8") as f:
            t = {(r["id"], r["context"], r["version"]): r for r in map(json.loads, f)}
        for c in ("restricted", "all"):
            for v in ("original", "altered"):
                d = aligned(t, c, v)
                lo, hi = band(d)
                numbers[f"token/{model}/{c}/{v}"] = {"at_change": np.nanmean(d[:, WIN]), "low": lo[WIN], "high": hi[WIN], "before": np.nanmean(d[:, :WIN]),
                                                     "after": np.nanmean(d[:, WIN + 1:]), "items": np.isfinite(d[:, WIN]).sum()}


if __name__ == "__main__":
    accuracy()
    baselines()
    errors()
    confidence()
    tokens()
    with open("outputs/analysis.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(numbers, f, indent=1, default=float)
    print(f"wrote outputs/analysis.json: {len(numbers)} entries")
