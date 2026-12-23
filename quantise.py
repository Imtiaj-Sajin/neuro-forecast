"""
Save a 4-bit copy of a model, which needs about a quarter of the disk space and loads faster.
Usage: python quantise.py --source <id or folder> --target <folder>
"""
import argparse

from scoring import load_model

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--target", required=True)
    a = ap.parse_args()
    tok, model = load_model(a.source)
    model.save_pretrained(a.target)
    tok.save_pretrained(a.target)
    print(f"saved {a.target}, {model.get_memory_footprint() / 1e9:.2f} GB")
