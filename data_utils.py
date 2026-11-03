"""Load the Par-PARSEME Japanese training data and pull out gold idiom positions."""
import json


def parse_marked(text):
    """Split a bracketed sentence into tokens and the set of idiom positions.

    Example: '署長 の [[顔 が]] , 突然 [[ほころん]] だ 。'
    returns (['署長', 'の', '顔', 'が', ',', '突然', 'ほころん', 'だ', '。'], {2, 3, 6})
    """
    tokens, gold = [], set()
    inside = False
    for tok in text.split():
        if tok.startswith("[["):
            inside = True
            tok = tok[2:]
        closes = tok.endswith("]]")
        if closes:
            tok = tok[:-2]
        if inside:
            gold.add(len(tokens))
        tokens.append(tok)
        if closes:
            inside = False
    return tokens, gold


def load(path="data/JA_train.json"):
    """Return a list of dicts with id, tokens, gold (set of positions), raw_text, type."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for e in data:
        tokens, gold = parse_marked(e["text"])
        out.append({
            "id": e["id"],
            "tokens": tokens,
            "gold": gold,
            "raw_text": e["raw_text"],
            "type": e["MWE_type"],
        })
    return out
