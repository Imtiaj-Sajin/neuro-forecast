"""
Token-level log-likelihoods for the figures: MedCPT, Q2, k = 5, with no, time-restricted and all documents.

Usage: python token_scores.py --model galactica --model_path <folder>
Writes outputs/tokens/<model>.jsonl.gz, one row per item, version and context, for the result tokens only.
"""
import argparse
import gzip
import json
import os

from retrieval import read_jsonl
from scoring import context_ids, differing, encode_version, load_model, token_logprobs

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_path", required=True)
    a = ap.parse_args()
    cfg = json.load(open("config.json", encoding="utf-8"))
    data, scfg = cfg["paths"]["processed"], cfg["scoring"]
    corpus = {d["pmid"]: d for d in read_jsonl(f"{data}/corpus.jsonl")}
    ranks = {(r["id"], r["condition"]): r["pmids"][:5] for r in read_jsonl(f"{data}/rankings_medcpt.jsonl") if r["query"] == "Q2"}
    tok, model = load_model(a.model_path)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("</s>")
    os.makedirs("outputs/tokens", exist_ok=True)
    out = f"outputs/tokens/{a.model}.jsonl.gz"
    with gzip.open(out + ".tmp", "wt", encoding="utf-8") as f:
        for item in read_jsonl(f"{data}/test.jsonl"):
            x, rx = encode_version(tok, item["original_sents"], item["result_idx_original"])
            y, ry = encode_version(tok, item["altered_sents"], item["result_idx_altered"])
            fx, fy = differing(x, y)
            for context in ("none", "restricted", "all"):
                docs = [] if context == "none" else [corpus[p] for p in ranks[item["id"], context]]
                prefix = [start] + context_ids(tok, docs, scfg["doc_tokens"])
                assert len(prefix) + max(len(x), len(y)) <= scfg["max_length"]
                for version, ids, res, dif in (("original", x, rx, fx), ("altered", y, ry, fy)):
                    lp = token_logprobs(model, prefix, ids)
                    keep = [i for i, r in enumerate(res) if r]
                    f.write(json.dumps({"id": item["id"], "context": context, "version": version,
                                        "tokens": [tok.decode([ids[i]]) for i in keep], "position": keep,
                                        "differs": [int(dif[i]) for i in keep], "logp": [round(lp[i], 4) for i in keep]}) + "\n")
    os.replace(out + ".tmp", out)
    print(f"wrote {out}")
