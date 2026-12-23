"""
Prompted zero-shot baseline: the model is asked which version is real (three wordings in prompts/).
Greedy decoding, at most 5 new tokens. An answer without a clear A or B is counted as wrong.

Usage: python prompted.py --model galactica --split test
"""
import argparse
import json
import os
import random
import re

from retrieval import read_jsonl
from scoring import load_model

MAX_NEW_TOKENS = 5
SEED = 13


def parse(answer):
    m = re.search(r"\b([AB])\b", answer)
    return m.group(1) if m else None


def main(a):
    import torch
    cfg = json.load(open(a.config, encoding="utf-8"))
    tok, model = load_model(a.model_path or cfg["models"][a.model]["id"])
    items = read_jsonl(f'{cfg["paths"]["processed"]}/{a.split}.jsonl')[:a.limit]
    folder = os.path.join(cfg["paths"]["runs"], a.model, a.split)
    os.makedirs(folder, exist_ok=True)
    start = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("</s>")
    # the same balanced random order for every prompt and model
    order = [i % 2 == 0 for i in range(len(items))]
    random.Random(SEED).shuffle(order)
    for v in ("v1", "v2", "v3"):
        template = open(f"prompts/choice_{v}.txt", encoding="utf-8").read().rstrip()
        rows = []
        for item, original_first in zip(items, order):
            pair = [" ".join(item["original_sents"]), " ".join(item["altered_sents"])]
            first, second = pair if original_first else pair[::-1]
            ids = [start] + tok(template.format(a=first, b=second), add_special_tokens=False)["input_ids"]
            x = torch.tensor([ids], device=model.device)
            with torch.no_grad():
                y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False,
                                   max_new_tokens=MAX_NEW_TOKENS, pad_token_id=start)
            answer = tok.decode(y[0, len(ids):])
            choice = parse(answer)
            rows.append({"id": item["id"], "gold": "A" if original_first else "B", "answer": answer,
                         "choice": choice, "correct": choice == ("A" if original_first else "B")})
        with open(os.path.join(folder, f"prompted_{v}.jsonl"), "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
        print(f"{a.model} {a.split} prompt {v}: accuracy {100 * sum(r['correct'] for r in rows) / len(rows):.1f}%, "
              f"unparseable {sum(r['choice'] is None for r in rows)}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--model_path")
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--config", default="config.json")
    main(ap.parse_args())
