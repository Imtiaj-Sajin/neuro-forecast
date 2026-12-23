"""
Blinded batches for labelling errors with a language model.

The versions of an item are shown as A and B in random order, without the published one being marked,
and errors are mixed with test items that every model got right (main method, see error_sheet.py).

Usage: python error_batches.py <folder>     writes evidence_*.txt, change_*.txt and key.json
"""
import json
import random
import sys

import pandas as pd

from retrieval import read_jsonl

SEED, CONTROLS, SHARED, JUDGES = 13, 40, 10, 3

if __name__ == "__main__":
    folder, rng = sys.argv[1], random.Random(SEED)
    items = {r["id"]: r for r in read_jsonl("data/processed/test.jsonl")}
    corpus = {d["pmid"]: d for d in read_jsonl("data/processed/corpus.jsonl")}
    ranks = {r["id"]: r["pmids"][:5] for r in read_jsonl("data/processed/rankings_medcpt.jsonl")
             if r["query"] == "Q2" and r["condition"] == "restricted"}
    wrong = list(pd.read_csv("outputs/error_sheet.csv", encoding="utf-8-sig")["item"])
    controls = rng.sample([i for i in items if i not in set(wrong)], CONTROLS)
    a_is_published = {i: rng.random() < 0.5 for i in items}

    def versions(i):
        it = items[i]
        text = [" ".join(it[f"{v}_sents"][j] for j in it[f"result_idx_{v}"]) for v in ("original", "altered")]
        a, b = text if a_is_published[i] else text[::-1]
        return f"##### ITEM {i}\nVERSION A: {a}\nVERSION B: {b}\n"

    chosen = wrong + controls
    rng.shuffle(chosen)
    shared, rest = chosen[:SHARED], chosen[SHARED:]
    for j in range(JUDGES):
        part = shared + rest[j::JUDGES]
        rng.shuffle(part)
        for n in range(0, len(part), 8):
            with open(f"{folder}/evidence_{j}_{n // 8}.txt", "w", encoding="utf-8") as f:
                for i in part[n:n + 8]:
                    docs = "".join(f"--- PAPER {p}: {corpus[p]['title']}\n{corpus[p]['abstract']}\n" for p in ranks[i])
                    f.write(f"{versions(i)}BACKGROUND: {items[i]['background']}\n{docs}\n")
        print(f"judge {j}: {len(part)} items")
    order = list(items)
    rng.shuffle(order)
    for n in range(0, len(order), 50):
        with open(f"{folder}/change_{n // 50}.txt", "w", encoding="utf-8") as f:
            f.writelines(versions(i) + "\n" for i in order[n:n + 50])
    json.dump({"a_is_published": a_is_published, "shared": shared, "errors": wrong, "controls": controls},
              open(f"{folder}/key.json", "w"))
