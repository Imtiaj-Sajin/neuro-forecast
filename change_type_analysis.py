"""
Agreement between the author and the language model on the type of change.

outputs/change_types_human.csv holds the author's labels for a random sample of 100 test items, made on
the same A/B texts and with the same definitions as the model's labels, without seeing those labels.

Usage: python change_type_analysis.py
"""
import numpy as np
import pandas as pd

TYPES = ["direction", "region", "cell_molecule", "time", "other"]


def kappa(a, b):
    """Unweighted Cohen's kappa."""
    a, b = np.asarray(a), np.asarray(b)
    e = sum((a == t).mean() * (b == t).mean() for t in TYPES)
    return ((a == b).mean() - e) / (1 - e)


if __name__ == "__main__":
    m = pd.read_csv("outputs/change_types_human.csv").merge(pd.read_csv("outputs/change_types_llm.csv"), on="item",
                                                          suffixes=("_human", "_llm"))
    h, l = m["change_type_human"], m["change_type_llm"]
    rng = np.random.default_rng(13)
    boot = [kappa(h.to_numpy()[i], l.to_numpy()[i]) for i in rng.integers(0, len(m), (2000, len(m)))]
    print(f"{(h == l).sum()} of {len(m)} the same, kappa {kappa(h, l):.2f} "
          f"[{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}]")
    listed = [x == y or x in str(z).split() for x, y, z in zip(h, l, m["also"])]
    print(f"{sum(listed)} of {len(m)} if the model's secondary types also count")
    print(pd.crosstab(h, l).reindex(index=TYPES, columns=TYPES, fill_value=0))
