"""Score identification predictions with precision, recall, and F1 over word positions.

Usage:
    python score.py results/preds_0shot.jsonl results/preds_1shot.jsonl ...

Scores are micro averaged: true positives, false positives, and false negatives
are summed over all sentences before computing precision and recall.
Exact match is the share of sentences where the predicted set equals the gold set.
"""
import json
import sys


def score(path):
    tp = fp = fn = exact = n = 0
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        pred, gold = set(r["pred"]), set(r["gold"])
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
        exact += pred == gold
        n += 1
    p = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * rec / (p + rec) if p + rec else 0.0
    return {"n": n, "precision": p, "recall": rec, "f1": f1, "exact": exact / n}


def main():
    rows = {path: score(path) for path in sys.argv[1:]}
    print(f"{'file':35} {'n':>4} {'P':>6} {'R':>6} {'F1':>6} {'exact':>6}")
    for path, s in rows.items():
        print(f"{path:35} {s['n']:4d} {s['precision']:6.3f} {s['recall']:6.3f} "
              f"{s['f1']:6.3f} {s['exact']:6.3f}")
    with open("results/scores.json", "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
