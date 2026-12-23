"""
Sheet for the hand categorisation of errors.

Errors of the main method (MedCPT, query Q2, time-restricted, k=5, result span), pooled over the
test and development sets and all models that are not marked as contaminated.

Usage: python error_sheet.py           writes outputs/error_sheet.csv
Columns to fill in
  change_type  direction, brain region, cell or molecule type, time scale, other
  evidence     none (no relevant paper), supporting, conflicting
"""
import csv
import json
import os

from evaluate import margins
from retrieval import read_jsonl

RUN, K = "medcpt_Q2_restricted_k5", 5

if __name__ == "__main__":
    out = "outputs/error_sheet.csv"
    if os.path.exists(out):
        raise SystemExit(f"{out} exists already; it may contain categories, so it is not overwritten")
    cfg = json.load(open("config.json", encoding="utf-8"))
    data = cfg["paths"]["processed"]
    corpus = {d["pmid"]: d for d in read_jsonl(f"{data}/corpus.jsonl")}
    ranks = {r["id"]: r["pmids"][:K] for r in read_jsonl(f"{data}/rankings_medcpt.jsonl")
             if r["query"] == "Q2" and r["condition"] == "restricted"}
    wrong = {}
    for model, m in cfg["models"].items():
        for split in ("test", "dev"):
            path = f'{cfg["paths"]["runs"]}/{model}/{split}/{RUN}.jsonl'
            if m["contaminated"] or not os.path.exists(path):
                continue
            for i, d in margins(read_jsonl(path), "result").items():
                if d <= 0:
                    wrong.setdefault(i, {})[model] = d
    items = [r for s in ("test", "dev") for r in read_jsonl(f"{data}/{s}.jsonl") if r["id"] in wrong]
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["item", "source", "wrong_models", "change_type", "evidence", "notes", "background",
                    "published_result", "altered_result", "margins"] + [f"retrieved_{n + 1}" for n in range(K)])
        for it in items:
            res = [" ".join(it[f"{v}_sents"][j] for j in it[f"result_idx_{v}"]) for v in ("original", "altered")]
            docs = [corpus[p]["title"] + "\n" + corpus[p]["abstract"] for p in ranks[it["id"]]]
            w.writerow([it["id"], it["id"].split("-")[0], ", ".join(wrong[it["id"]]), "", "", "", it["background"], *res,
                        "; ".join(f"{m} {d:.4f}" for m, d in wrong[it["id"]].items()), *docs])
    print(f"wrote {out}: {sum(map(len, wrong.values()))} errors on {len(items)} different items")
