# NOTE: written by an LLM. Rebuilds the paper's results from the files in this repository (Table 2's Haiku rows come from score.py).
"""Recompute all paraphrasing and identification results from the saved files.

Run from the repository root:  python analysis/analyze.py
Needs: numpy, scipy, spacy with ja_core_news_sm (for the idiom check, same tokenizer as the official scorer).
Writes analysis/out/*.csv and analysis/out/tables.md.
"""
import csv
import difflib
import glob
import json
import math
import os
import re
from collections import Counter

import numpy as np
import spacy
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "analysis", "out")
os.makedirs(OUT, exist_ok=True)
nlp = spacy.load("ja_core_news_sm")

# Official masked BERTScore per run. Runs with a *_score.txt are read from it; the five Qwen3 8B Colab runs
# have no score file, so their scores are copied from the scorer output in paraphrasing/colab_qwen8b.ipynb.
COLAB_SCORES = {"qwen_nobrackets": 36.60, "qwen_gold": 32.33, "qwen_gold_v2": 60.71,
                 "qwen_pred_v2": 49.01, "qwen_pred_v3": 66.86}
RUN_INFO = {  # run: (model, marks, prompt, self check, one change control)
    "qwen_nobrackets": ("Qwen3 8B", "none", "organizers' one step", "no", "(organizers' 120B baseline)"),
    "qwen_gold": ("Qwen3 8B", "gold", "v1: remove the idiom", "no", "qwen_nobrackets (marks + v1 line)"),
    "qwen_gold_v2": ("Qwen3 8B", "gold", "v2: replace, don't copy", "no", "qwen_gold"),
    "qwen_pred_v2": ("Qwen3 8B", "predicted", "v2", "no", "qwen_gold_v2"),
    "qwen_pred_v3": ("Qwen3 8B", "predicted", "v2", "yes", "qwen_pred_v2"),
    "qwen_nomark_v2": ("Qwen3 8B", "none", "v2 without bracket sentences", "no", "qwen_gold_v2"),
    "qwen_ja_gold_v2": ("Qwen3 8B", "gold", "v2 in Japanese", "no", "qwen_gold_v2"),
    "qwen_hedge_pred": ("Qwen3 8B", "predicted", "v2 + hedge sentence", "no", "qwen_pred_v2"),
    "qwen14_control": ("Qwen3 14B", "none", "organizers' one step", "no", "qwen_nobrackets"),
    "qwen14_gold_v2": ("Qwen3 14B", "gold", "v2", "no", "qwen_gold_v2"),
    "qwen14_nomark_v2": ("Qwen3 14B", "none", "v2 without bracket sentences", "no", "qwen14_gold_v2"),
    "qwen14_pred_v2": ("Qwen3 14B", "predicted", "v2", "no", "qwen14_gold_v2"),
    "qwen14_pred_v3": ("Qwen3 14B", "predicted", "v2", "yes", "qwen14_pred_v2"),
    "qwen14_hedge_pred": ("Qwen3 14B", "predicted", "v2 + hedge sentence", "no", "qwen14_pred_v2"),
    "swallow8_gold_v2": ("Swallow 8B", "gold", "v2", "no", "qwen_gold_v2"),
    "swallow8_pred_v2": ("Swallow 8B", "predicted", "v2", "no", "swallow8_gold_v2"),
    "swallow8_pred_v3": ("Swallow 8B", "predicted", "v2", "yes", "swallow8_pred_v2"),
    "swallow8_nomark_v2": ("Swallow 8B", "none", "v2 without bracket sentences", "no", "swallow8_gold_v2"),
    "swallow8_ja_gold_v2": ("Swallow 8B", "gold", "v2 in Japanese", "no", "swallow8_gold_v2"),
}
# (A, B, label): every planned one change comparison, in the order reported.
COMPARISONS = [
    ("qwen_gold", "qwen_gold_v2", "8B: + 'replace, don't copy'"),
    ("qwen_nobrackets", "qwen_nomark_v2", "8B: one step -> v2 prompt, no marks"),
    ("qwen_nomark_v2", "qwen_gold_v2", "8B: no marks -> gold marks"),
    ("qwen14_nomark_v2", "qwen14_gold_v2", "14B: no marks -> gold marks"),
    ("swallow8_nomark_v2", "swallow8_gold_v2", "Swallow: no marks -> gold marks"),
    ("qwen_nomark_v2", "qwen_pred_v2", "8B: no marks -> predicted marks"),
    ("qwen14_nomark_v2", "qwen14_pred_v2", "14B: no marks -> predicted marks"),
    ("swallow8_nomark_v2", "swallow8_pred_v2", "Swallow: no marks -> predicted marks"),
    ("qwen_pred_v2", "qwen_gold_v2", "8B: predicted -> gold marks"),
    ("qwen_pred_v2", "qwen_pred_v3", "8B: + self check"),
    ("qwen14_pred_v2", "qwen14_pred_v3", "14B: + self check"),
    ("swallow8_pred_v2", "swallow8_pred_v3", "Swallow: + self check"),
    ("qwen_pred_v2", "qwen_hedge_pred", "8B: + hedge"),
    ("qwen14_pred_v2", "qwen14_hedge_pred", "14B: + hedge"),
    ("qwen_gold_v2", "qwen_ja_gold_v2", "8B: English -> Japanese prompt"),
    ("swallow8_gold_v2", "swallow8_ja_gold_v2", "Swallow: English -> Japanese prompt"),
    ("qwen_gold_v2", "qwen14_gold_v2", "gold marks: 8B -> 14B"),
    ("qwen_gold_v2", "swallow8_gold_v2", "gold marks: Qwen 8B -> Swallow"),
    ("qwen_pred_v3", "swallow8_pred_v3", "self check: Qwen 8B -> Swallow"),
    ("qwen_nobrackets", "qwen14_control", "one step: 8B -> 14B"),
]


def load_jsonl(path: str) -> list:
    """Read a JSON lines file."""
    return [json.loads(line) for line in open(path, encoding="utf-8")]


def official_pass(item: dict, pred: str) -> bool:
    """The official scorer's idiom check (evaluate.py): some deleted or replaced token's surface text equals an idiom token."""
    mwe = []
    for m in re.findall(r"\[\[(.*?)\]\]", item["text"]):
        for el in m.strip().split():
            mwe += [str(t) for t in nlp(el)]
    o = [str(t) for t in nlp(item["raw_text"])]
    p = [str(t) for t in nlp(pred)]
    removed = []
    for tag, i1, i2, _, _ in difflib.SequenceMatcher(None, o, p).get_opcodes():
        if tag in {"delete", "replace"}:
            removed += [re.sub(r"[^\w'’`\-]+", "", tok) for tok in o[i1:i2]]
    return any(tok in mwe for tok in removed)


def lemma_pass(item: dict, pred: str) -> bool:
    """Alternative check: some idiom token's lemma is absent from the prediction's lemmas (what the task paper describes)."""
    idiom = [t.lemma_ for m in re.findall(r"\[\[(.*?)\]\]", item["text"]) for t in nlp(m.replace(" ", ""))]
    have = {t.lemma_ for t in nlp(pred)}
    return any(lem not in have for lem in idiom)


def mcnemar(a: np.ndarray, b: np.ndarray) -> tuple:
    """Exact two sided McNemar test on paired booleans. Returns (A only, B only, p)."""
    ao, bo = int((a & ~b).sum()), int((b & ~a).sum())
    n, k = ao + bo, min(ao, bo)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return ao, bo, p


def wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """Wilcoxon signed rank p value on paired scores (1.0 if identical)."""
    return 1.0 if np.all(a == b) else float(stats.wilcoxon(a, b).pvalue)


def holm(pvals: list) -> list:
    """Holm adjusted p values, same order as the input."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's kappa for two boolean arrays."""
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return (po - pe) / (1 - pe)


def write_csv(name: str, header: list, rows: list) -> None:
    """Write rows to analysis/out/<name>.csv."""
    with open(os.path.join(OUT, name + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


md = []
gold = {g["source_sent_id"]: g for g in json.load(open(os.path.join(ROOT, "data", "JA_train.json"), encoding="utf-8"))}
sids = sorted(gold)
id2sid = {g["id"]: g["source_sent_id"] for g in gold.values()}

# ---------- Identification (encoder) ----------
preds = load_jsonl(os.path.join(ROOT, "encoder_outputs", "preds128.jsonl"))
quality = {}
for r in preds:
    quality[id2sid[r["id"]]] = "exact" if r["exact"] else ("partial" if set(r["gold"]) & set(r["pred"]) else "wrong")
n_gold = sum(len(r["gold"]) for r in preds)
n_pred = sum(len(r["pred"]) for r in preds)
tp = sum(sum((Counter(r["gold"]) & Counter(r["pred"])).values()) for r in preds)
md.append("## Identification (retrained XLM-R, preds128.jsonl, fallback on)\n")
md.append(f"P {tp / n_pred:.3f}, R {tp / n_gold:.3f}, F1 {2 * tp / (n_pred + n_gold):.3f}, "
          f"exact {sum(r['exact'] for r in preds) / len(preds):.3f}  "
          f"({n_pred} predicted words, {tp} correct, {n_gold} gold words)")
md.append(f"\nMark quality over 128 sentences: {dict(Counter(quality.values()))}")
md.append("\nFallback off (encoder_grid.ipynb cell 19, same model): P 0.869, R 0.369, F1 0.518, exact 0.336, "
          "74 sentences with no word above 0.5. Check: removing the 74 one word fallback marks leaves "
          f"{n_pred - 74} predicted words; R 0.369 x {n_gold} = {round(0.369 * n_gold)} correct; "
          f"P = {round(0.369 * n_gold) / (n_pred - 74):.3f}.")

# ---------- Paraphrasing runs ----------
runs, official, lemma, score_file = {}, {}, {}, {}
for path in sorted(glob.glob(os.path.join(ROOT, "runs", "*_raw.jsonl"))):
    name = os.path.basename(path)[:-len("_raw.jsonl")]
    rows = {r["source_sent_id"]: r["prediction"] for r in load_jsonl(path)}
    runs[name] = rows
    official[name] = np.array([bool(rows[s]) and official_pass(gold[s], rows[s]) for s in sids])
    lemma[name] = np.array([bool(rows[s]) and lemma_pass(gold[s], rows[s]) for s in sids])
    sf = os.path.join(ROOT, "runs", name + "_score.txt")
    if os.path.exists(sf):
        score_file[name] = float(re.search(r"Average f-bertscore.*?: ([\d.]+)", open(sf).read()).group(1))
off_score = {n: score_file.get(n, COLAB_SCORES.get(n)) for n in runs}


def judged(fname: str) -> dict:
    """Load judge results keyed by (run, source_sent_id)."""
    return {(r["run"], r["source_sent_id"]): r for r in load_jsonl(os.path.join(ROOT, "judge", fname)) if "error" not in r}


SON, HAI, REP = judged("judge_sonnet.jsonl"), judged("judge_haiku.jsonl"), judged("judge_haiku_repeat.jsonl")


def jscore(j: dict, run: str, sub: str = None) -> np.ndarray:
    """Judge scores for a run, optionally only sentences of one mark quality."""
    return np.array([j[(run, s)]["score"] for s in sids if sub is None or quality[s] == sub])


def jrem(j: dict, run: str, sub: str = None) -> np.ndarray:
    """Judge removal decisions for a run, optionally one mark quality."""
    return np.array([bool(j[(run, s)]["removed"]) for s in sids if sub is None or quality[s] == sub])


order = list(RUN_INFO)
rows = []
for n in order:
    m, mk, pr, sc, ctl = RUN_INFO[n]
    unchanged = sum(runs[n][s] == gold[s]["raw_text"] for s in sids)
    rows.append([n, m, mk, pr, sc, ctl, f"{off_score[n]:.2f}", int(official[n].sum()), unchanged,
                 int(jrem(SON, n).sum()), f"{jscore(SON, n).mean():.2f}", int(jrem(HAI, n).sum()),
                 f"{jscore(HAI, n).mean():.2f}", int((official[n] & ~jrem(SON, n)).sum())])
hdr = ["run", "model", "marks", "prompt", "self check", "control", "official score", "official passes (of 128)",
       "unchanged outputs", "Sonnet removed", "Sonnet score", "Haiku removed", "Haiku score", "official pass, Sonnet not removed"]
write_csv("runs", hdr, rows)
md.append("\n## Runs\n\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
md += ["| " + " | ".join(map(str, r)) + " |" for r in rows]

# ---------- Comparisons ----------
crow, pw_list = [], []
for a, b, label in COMPARISONS:
    sa, sb = jscore(SON, a), jscore(SON, b)
    pw = wilcoxon(sa, sb)
    pw_list.append(pw)
    oa, ob, po = mcnemar(official[a], official[b])
    ra, rb, pr_ = mcnemar(jrem(SON, a), jrem(SON, b))
    crow.append([label, a, b, f"{sa.mean():.1f}", f"{sb.mean():.1f}", f"{pw:.4f}",
                 f"{jrem(SON, a).sum()}->{jrem(SON, b).sum()}", f"{pr_:.4f}",
                 f"{official[a].sum()}->{official[b].sum()}", f"{po:.4f}",
                 f"{jscore(HAI, a).mean():.1f}->{jscore(HAI, b).mean():.1f}", f"{wilcoxon(jscore(HAI, a), jscore(HAI, b)):.4f}"])
for r, adj in zip(crow, holm(pw_list)):
    r.insert(6, f"{adj:.4f}")
hdr = ["comparison", "A", "B", "Sonnet score A", "Sonnet score B", "Wilcoxon p", "Holm p (20 tests)",
       "Sonnet removed A->B", "McNemar p (Sonnet removed)", "official passes A->B", "McNemar p (official)",
       "Haiku score A->B", "Wilcoxon p (Haiku)"]
write_csv("comparisons", hdr, crow)
md.append("\n## One change comparisons (paired, same 128 sentences)\n\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
md += ["| " + " | ".join(r) + " |" for r in crow]

# ---------- By mark quality ----------
mq = []
pairs = [("qwen_nomark_v2", "qwen_pred_v2"), ("qwen14_nomark_v2", "qwen14_pred_v2"), ("swallow8_nomark_v2", "swallow8_pred_v2"),
         ("qwen_pred_v2", "qwen_pred_v3"), ("qwen14_pred_v2", "qwen14_pred_v3"), ("swallow8_pred_v2", "swallow8_pred_v3"),
         ("qwen_pred_v2", "qwen_hedge_pred"), ("qwen14_pred_v2", "qwen14_hedge_pred")]
for sub in ("exact", "partial", "wrong"):
    for a, b in pairs:
        sa, sb = jscore(SON, a, sub), jscore(SON, b, sub)
        lo, ga, pm = mcnemar(jrem(SON, a, sub), jrem(SON, b, sub))
        mq.append([sub, len(sa), a, b, f"{sa.mean():.1f}", f"{sb.mean():.1f}", f"{wilcoxon(sa, sb):.4f}",
                   int(jrem(SON, a, sub).sum()), int(jrem(SON, b, sub).sum()), lo, ga, f"{pm:.4f}"])
hdr = ["mark quality", "n", "A", "B", "Sonnet score A", "Sonnet score B", "Wilcoxon p", "removed A", "removed B",
       "lost", "gained", "McNemar p"]
write_csv("mark_quality", hdr, mq)
md.append("\n## Split by encoder mark quality (Sonnet judge)\n\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
md += ["| " + " | ".join(map(str, r)) + " |" for r in mq]

# ---------- Does the model follow the marks? (wrong mark sentences) ----------
pmarks = {p["source_sent_id"]: re.findall(r"\[\[(.*?)\]\]", p["marked"])
          for p in json.load(open(os.path.join(ROOT, "encoder_outputs", "JA_pred_marked.json"), encoding="utf-8"))}
wrong = [s for s in sids if quality[s] == "wrong"]
fm = []
for n in ["qwen_nomark_v2", "qwen_pred_v2", "qwen14_nomark_v2", "qwen14_pred_v2", "swallow8_nomark_v2",
          "swallow8_pred_v2", "swallow8_pred_v3"]:
    changed = sum(any(p not in runs[n][s] for p in pmarks[s]) for s in wrong)
    fm.append([n, len(wrong), changed, sum(bool(SON[(n, s)]["removed"]) for s in wrong)])
write_csv("follows_marks", ["run", "wrong mark sentences", "wrongly marked word changed", "real idiom removed (Sonnet)"], fm)
md.append("\n## Wrong mark sentences: is the marked word changed, and is the real idiom removed?\n")
md += [f"- {r[0]}: marked word changed {r[2]}/{r[1]}, real idiom removed {r[3]}/{r[1]}" for r in fm]
md.append("- Without marks, Sonnet says the idiom was removed in: " + ", ".join(
    f"{n} {int(jrem(SON, n).sum())}/128" for n in ["qwen_nomark_v2", "qwen14_nomark_v2", "swallow8_nomark_v2"]))

# ---------- Judge reliability and metric validity ----------
keys = list(SON)
hs, ss = np.array([HAI[k]["score"] for k in keys]), np.array([SON[k]["score"] for k in keys])
hr, sr = np.array([bool(HAI[k]["removed"]) for k in keys]), np.array([bool(SON[k]["removed"]) for k in keys])
rk = list(REP)
ra_, rb_ = np.array([bool(REP[k]["removed"]) for k in rk]), np.array([bool(HAI[k]["removed"]) for k in rk])
sa_, sb_ = np.array([REP[k]["score"] for k in rk]), np.array([HAI[k]["score"] for k in rk])
off_all = np.array([official[k[0]][sids.index(k[1])] for k in keys])
lem_all = np.array([lemma[k[0]][sids.index(k[1])] for k in keys])
o = np.array([off_score[n] for n in order])
js, jh = np.array([jscore(SON, n).mean() for n in order]), np.array([jscore(HAI, n).mean() for n in order])
md.append("\n## Judges and the official metric\n")
md.append(f"- Haiku vs Sonnet, {len(keys)} judgments: removed agreement {100 * (hr == sr).mean():.1f}%, kappa {kappa(hr, sr):.2f}; "
          f"score Spearman {stats.spearmanr(hs, ss)[0]:.2f}, Pearson {stats.pearsonr(hs, ss)[0]:.2f}, mean abs difference {np.abs(hs - ss).mean():.1f}")
md.append(f"- Haiku repeat ({len(rk)} judgments): removed agreement {100 * (ra_ == rb_).mean():.1f}%, kappa {kappa(ra_, rb_):.2f}, "
          f"identical score {100 * (sa_ == sb_).mean():.1f}%, mean abs difference {np.abs(sa_ - sb_).mean():.1f}")
md.append(f"- System level over 19 runs: official vs Sonnet Pearson {stats.pearsonr(o, js)[0]:.2f}, Spearman {stats.spearmanr(o, js)[0]:.2f}; "
          f"official vs Haiku Pearson {stats.pearsonr(o, jh)[0]:.2f}, Spearman {stats.spearmanr(o, jh)[0]:.2f}")
md.append(f"- Official check vs Sonnet removal: agreement {100 * (off_all == sr).mean():.1f}%, kappa {kappa(off_all, sr):.2f}; "
          f"official passes {off_all.sum()}, of which Sonnet says not removed {(off_all & ~sr).sum()} "
          f"(Haiku agrees on {int((off_all & ~sr & ~hr).sum())}); Sonnet removed but official failed {(~off_all & sr).sum()}")
md.append(f"- Lemma version of the check: passes {lem_all.sum()}, false passes {(lem_all & ~sr).sum()}, "
          f"missed removals {(~lem_all & sr).sum()}; catches {(off_all & ~sr & ~lem_all).sum()} of the official false passes")

# ---------- Categories of official false passes ----------
cats, fp_rows = Counter(), []
for k in keys:
    i = sids.index(k[1])
    if not (official[k[0]][i] and not SON[k]["removed"]):
        continue
    g, pred, why = gold[k[1]], SON[k]["prediction"], SON[k].get("reason", "").lower()
    parts = [p.replace(" ", "") for p in re.findall(r"\[\[(.*?)\]\]", g["text"])]
    if all(p in pred for p in parts):
        c = "idiom still there word for word"
    elif re.search(r"kanji|kana|hiragana|katakana|spelling|orthograph|script|variant|notation|written", why):
        c = "spelling or script variant"
    elif re.search(r"inflect|conjugat|tense|form of|verb form|grammatical form|dictionary form|same verb|same word|same expression|lemma", why):
        c = "inflection or other form of the same words"
    else:
        c = "other"
    cats[c] += 1
    fp_rows.append([c, k[0], g["text"].replace(" ", ""), pred, SON[k].get("reason", "")])
write_csv("false_passes", ["category (keywords in Sonnet's reason; approximate)", "run", "original", "prediction", "Sonnet reason"], fp_rows)
md.append("\n## Official passes the judge rejects, by category (approximate)\n")
md += [f"- {c}: {n}" for c, n in cats.most_common()]

open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
print("\n".join(md))
