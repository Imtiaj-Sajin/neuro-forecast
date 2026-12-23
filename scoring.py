"""
Score both versions of every item with a causal language model.

The input is the retrieved abstracts followed by one version of the abstract. Only abstract tokens
are scored; one forward pass gives three mean log-likelihoods per version:
  result   tokens of the result sentences (main score)
  diff     result tokens that differ between the two versions
  whole    all abstract tokens (the original BrainBench rule)

Usage
  python scoring.py --model galactica --split dev --k 0
  python scoring.py --model galactica --split dev --k 5 --retriever bm25 --query Q2 --condition restricted
Results are appended to outputs/runs/<model>/<split>/<run>.jsonl, and an interrupted run continues.
"""
import argparse
import difflib
import json
import os

from retrieval import CONDITIONS, read_jsonl

# document files of the retrievers from expand_corpus.py
DOCS = {"cited_any": "docs_cited_any.jsonl", "bm25_multi": "docs_multi.jsonl", "medcpt_multi": "docs_multi.jsonl"}


def join_sentences(sents, result_idx):
    """Abstract text and the character spans of its result sentences."""
    text, spans = "", []
    for i, s in enumerate(sents):
        if text:
            text += " "
        if i in result_idx:
            spans.append((len(text), len(text) + len(s)))
        text += s
    return text, spans


def encode_version(tok, sents, result_idx):
    text, spans = join_sentences(sents, set(result_idx))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    in_result = [any(s < e2 and e > s2 for s2, e2 in spans) for s, e in enc["offset_mapping"]]
    return enc["input_ids"], in_result


def differing(a, b):
    """Flags for the tokens of a and b that are not shared in a token-level alignment."""
    fa, fb = [False] * len(a), [False] * len(b)
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != "equal":
            fa[i1:i2] = [True] * (i2 - i1)
            fb[j1:j2] = [True] * (j2 - j1)
    return fa, fb


def context_ids(tok, docs, doc_tokens):
    ids = []
    for d in docs:
        ids += tok(d["title"] + " " + d["abstract"], add_special_tokens=False)["input_ids"][:doc_tokens]
        ids += tok("\n\n", add_special_tokens=False)["input_ids"]
    return ids


def load_model(name):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(name)
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float16)
    # a checkpoint that was saved in 4-bit carries its own quantisation settings
    cfg_file = os.path.join(name, "config.json")
    saved = os.path.exists(cfg_file) and "quantization_config" in json.load(open(cfg_file))
    extra = {} if saved else {"quantization_config": quant}
    model = AutoModelForCausalLM.from_pretrained(name, device_map={"": 0}, torch_dtype=torch.float16,
                                                 low_cpu_mem_usage=True, **extra)
    return tok, model.eval()


def token_logprobs(model, prefix, ids):
    """log p of every token in ids given prefix and the preceding tokens."""
    import torch
    x = torch.tensor([prefix + ids], device=model.device)
    with torch.no_grad():
        hidden = model.base_model(input_ids=x, use_cache=False)[0]
        # logits only for the scored positions, which keeps memory low
        logits = model.get_output_embeddings()(hidden[0, len(prefix) - 1:-1]).float()
        lp = torch.log_softmax(logits, dim=-1)
        return lp.gather(1, x[0, len(prefix):, None])[:, 0].tolist()


def mean(values, flags):
    kept = [v for v, f in zip(values, flags) if f]
    return sum(kept) / len(kept) if kept else None


def score_item(tok, model, item, docs, scfg):
    a, ra = encode_version(tok, item["original_sents"], item["result_idx_original"])
    b, rb = encode_version(tok, item["altered_sents"], item["result_idx_altered"])
    fa, fb = differing(a, b)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("</s>")
    prefix = [start] + context_ids(tok, docs, scfg["doc_tokens"])
    room = scfg["max_length"] - max(len(a), len(b))
    truncated = len(prefix) > room
    prefix = prefix[:room]
    out = {"id": item["id"], "prefix_tokens": len(prefix), "truncated": truncated}
    for version, ids, res, dif in (("original", a, ra, fa), ("altered", b, rb, fb)):
        lp = token_logprobs(model, prefix, ids)
        d = mean(lp, [x and y for x, y in zip(res, dif)])
        out[version] = {"result": mean(lp, res), "diff": d, "whole": mean(lp, [True] * len(lp)),
                        "n_result": sum(res), "n_tokens": len(ids)}
    return out


def run_name(k, retriever, query, condition):
    return "k0" if k == 0 else f"{retriever}_{query}_{condition}_k{k}"


def run(tok, model, model_key, split, k, retriever, query, condition, cfg, limit=None):
    data = cfg["paths"]["processed"]
    items = read_jsonl(f"{data}/{split}.jsonl")[:limit]
    source = DOCS.get(retriever, "corpus.jsonl")
    corpus = {d["pmid"]: d for d in read_jsonl(f"{data}/{source}")} if k else {}
    ranks = {r["id"]: r["pmids"] for r in read_jsonl(f"{data}/rankings_{retriever}.jsonl")
             if r["query"] == query and r["condition"] == condition} if k else {}
    folder = os.path.join(cfg["paths"]["runs"], model_key, split)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, run_name(k, retriever, query, condition) + ".jsonl")
    done = {r["id"] for r in read_jsonl(path)} if os.path.exists(path) else set()
    with open(path, "a", encoding="utf-8") as f:
        for item in items:
            if item["id"] in done:
                continue
            docs = [corpus[p] for p in ranks[item["id"]][:k]] if k else []
            f.write(json.dumps(score_item(tok, model, item, docs, cfg["scoring"])) + "\n")
            f.flush()
    rows = read_jsonl(path)
    acc = sum(r["original"]["result"] > r["altered"]["result"] for r in rows) / len(rows)
    print(f"{path}: {len(rows)} items, result-token accuracy {100 * acc:.1f}%", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="key in config.json")
    ap.add_argument("--model_path", help="local folder to load instead of the Hugging Face id")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--k", type=int, nargs="+", default=[0])
    ap.add_argument("--retriever", nargs="+", default=["bm25"], choices=["bm25", "medcpt", "rerank", "random", "cited", *DOCS])
    ap.add_argument("--query", nargs="+", default=["Q2"], choices=["Q1", "Q2", "Q3"])
    ap.add_argument("--condition", nargs="+", default=["restricted"], choices=CONDITIONS)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--config", default="config.json")
    a = ap.parse_args()
    cfg = json.load(open(a.config, encoding="utf-8"))
    tok, model = load_model(a.model_path or cfg["models"][a.model]["id"])
    runs = [(k, r, q, c) for k in a.k if k for r in a.retriever for q in a.query for c in a.condition]
    if 0 in a.k:
        runs.insert(0, (0, None, None, None))
    for r in runs:
        run(tok, model, a.model, a.split, *r, cfg, a.limit)
