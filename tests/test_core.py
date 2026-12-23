"""Checks of the parts where a silent error would change the results. Run: python tests/test_core.py"""
import math
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from prepare_data import result_span
from retrieval import BM25, allowed, build_queries, rank, tokenize
from scoring import differing, join_sentences


def test_bm25_matches_formula():
    texts = ["Dopamine release in the striatum increases", "Striatum neurons fire; striatum lesions",
             "Visual cortex responses to motion", "Dopamine and motion in cortex"]
    k1, b = 1.2, 0.75
    toks = [tokenize(t) for t in texts]
    avg = sum(map(len, toks)) / len(toks)
    query = "dopamine striatum striatum unseenword"
    expected = []
    for t in toks:
        c, s = Counter(t), 0
        for q in tokenize(query):
            df = sum(q in x for x in toks)
            if df:
                idf = math.log(1 + (len(toks) - df + .5) / (df + .5))
                s += idf * c[q] * (k1 + 1) / (c[q] + k1 * (1 - b + b * len(t) / avg))
        expected.append(s)
    assert np.allclose(BM25(texts, k1, b).scores(query), expected)


def test_date_filter():
    dates = np.array(["2022-12", "2023-03", "2023-04", "2024-01"])
    pmids = np.array(["1", "2", "3", "4"])
    assert allowed("restricted", dates, pmids, "3", "2023-04").tolist() == [True, True, False, False]
    assert allowed("no_self", dates, pmids, "3", "2023-04").tolist() == [True, True, False, True]
    assert allowed("all", dates, pmids, "3", "2023-04").all()
    top = rank(np.array([1., 2., 9., 8.]), allowed("restricted", dates, pmids, "3", "2023-04"), 5)
    assert top.tolist() == [1, 0]


def test_spans_and_queries():
    orig = "We studied rats. Dopamine increased firing. This matters."
    alt = "We studied rats. Dopamine decreased firing. This matters."
    so, sa, co, ca = result_span(orig, alt)
    assert co == ca == [1]
    text, spans = join_sentences(so, {1})
    assert text == orig and [text[s:e] for s, e in spans] == ["Dopamine increased firing."]
    item = {"background": so[0], "context": so[0] + " " + so[2]}
    queries = build_queries(item, BM25([orig, alt]), 15)
    assert all("increased" not in q and "dopamine" not in q.lower() for q in queries.values())


def test_differing_tokens():
    assert differing([1, 2, 3], [1, 9, 3]) == ([False, True, False], [False, True, False])
    assert differing([1, 2], [1, 2, 3]) == ([False, False], [False, False, True])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
