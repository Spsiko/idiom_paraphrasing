"""
Ask Claude to identify the idiom in each Japanese sentence.

Usage:
    export ANTHROPIC_API_KEY=...
    python identify.py --shots 0     # zero shot
    python identify.py --shots 1     # one shot
    python identify.py --shots 5     # few shot

Writes results/preds_<shots>shot.jsonl (one line per sentence).
"""
import argparse
import json
import os
import random
import re

import anthropic

from data_utils import load

SYSTEM = (
    "You identify idioms in Japanese sentences. Each sentence contains exactly one "
    "idiom (a verbal, nominal, or adjectival multiword expression whose meaning is "
    "not fully literal). The sentence is given as numbered words. The idiom's words "
    "are not always next to each other. Answer with only a JSON object of the form "
    '{"idiom": [word numbers]}, for example {"idiom": [3, 4]}.'
)


def numbered(tokens):
    return " ".join(f"{i}:{t}" for i, t in enumerate(tokens))


def build_messages(item, examples):
    msgs = []
    for ex in examples:
        msgs.append({"role": "user", "content": numbered(ex["tokens"])})
        msgs.append({"role": "assistant",
                     "content": json.dumps({"idiom": sorted(ex["gold"])})})
    msgs.append({"role": "user", "content": numbered(item["tokens"])})
    return msgs


def parse_answer(text, n_tokens):
    """Pull the word numbers out of the model's reply. Returns a sorted list."""
    match = re.search(r"\{.*\}", text, re.S)
    try:
        nums = json.loads(match.group(0))["idiom"]
    except Exception:
        nums = re.findall(r"\d+", text)
    return sorted({int(n) for n in nums if 0 <= int(n) < n_tokens})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shots", type=int, default=0)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--data", default="data/JA_train.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data = load(args.data)
    client = anthropic.Anthropic()
    os.makedirs("results", exist_ok=True)
    out_path = f"results/preds_{args.shots}shot.jsonl"

    with open(out_path, "w", encoding="utf-8") as out:
        for i, item in enumerate(data):
            # Examples come from the other sentences, never the one being tested.
            rng = random.Random(args.seed * 100000 + item["id"])
            others = [d for d in data if d["id"] != item["id"]]
            examples = rng.sample(others, args.shots)

            resp = client.messages.create(
                model=args.model,
                max_tokens=100,
                system=SYSTEM,
                messages=build_messages(item, examples),
                thinking={"type": "disabled"},
            )
            reply = "".join(b.text for b in resp.content if b.type == "text")
            
            pred = parse_answer(reply, len(item["tokens"]))
            out.write(json.dumps({
                "id": item["id"],
                "pred": pred,
                "gold": sorted(item["gold"]),
                "reply": reply,
                "examples": [ex["id"] for ex in examples],
                "model": args.model,
            }, ensure_ascii=False) + "\n")
            print(f"{i + 1}/{len(data)} id={item['id']} pred={pred} "
                  f"gold={sorted(item['gold'])}")

    print("wrote", out_path)


if __name__ == "__main__":
    main()
