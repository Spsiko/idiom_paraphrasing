# Japanese idiom paraphrasing (SemEval 2027 Task 4)

Course project for CS 593-03 (NLP), PFW. The project targets SemEval 2027 Task 4
(Par-PARSEME, paraphrasing of idioms) for Japanese, as a two stage pipeline:

1. **Identification.** A fine tuned XLM-RoBERTa encoder marks the idiom's words with `[[ ]]`.
2. **Paraphrasing.** A small open LLM (Qwen3 8B, Qwen3 14B, or Llama 3.1 Swallow 8B) rewrites the
   sentence without the idiom. If the answer still contains a marked word, the model is asked to try
   again, up to two times (the self check).

Outputs are scored with the official masked BERTScore and with an LLM judge using the organizers'
manual rubric.

## Layout

| Path | What it is |
|---|---|
| `identify.py`, `score.py`, `data_utils.py`, `Makefile` | Identification baseline: Claude Haiku, zero, one, and five shot |
| `results/` | Haiku identification predictions and scores |
| `encoder_grid.ipynb` | Encoder training: 36 run grid search, retrain, predictions on the 128 sentences, fallback ablation |
| `grid_results.csv` | Grid search results on the development set |
| `encoder_outputs/` | Encoder predictions (`preds128.jsonl`) and the 128 sentences with predicted marks (`JA_pred_marked.json`) |
| `paraphrasing/` | Paraphrasing notebooks: `colab_qwen8b.ipynb` (the five Qwen3 8B runs, Colab), `kaggle_round1.ipynb` and `kaggle_round2.ipynb` (Kaggle) |
| `runs/` | Every paraphrasing run: raw outputs (`_raw.jsonl`), scorer input (`.system.json`), official score (`_score.txt`) |
| `judge/` | Judge notebook and the Claude Sonnet and Haiku judgments for every run |
| `analysis/` | `analyze.py` rebuilds the paper's results (except Table 2's Haiku rows) into `analysis/out/` |
| `scorer/evaluate.py` | The organizers' official scorer (see Credits) |

## Data

The input data is not included in this repository. Download it from the organizers and put it in `data/`:

* `data/JA_train.json`: the 128 Japanese Par-PARSEME sentences, from https://gitlab.com/parseme/sharedtask-data (`par-parseme`).
* `data/ja/`: the PARSEME 2.0 Japanese corpus (`train.cupt`, `dev.cupt`, `test.cupt`), used to train the encoder.

## Running

* **Identification baseline:** `pip install anthropic`, set `ANTHROPIC_API_KEY`, then `make`.
* **Encoder:** run `encoder_grid.ipynb` on a T4 GPU (Colab), with `train.cupt`, `dev.cupt` and `JA_train.json` uploaded.
* **Paraphrasing:** run `colab_qwen8b.ipynb` (Colab), then `kaggle_round1.ipynb` and `kaggle_round2.ipynb` (Kaggle) on a T4
  GPU, with `JA_train.json`, `scorer/evaluate.py` and `encoder_outputs/JA_pred_marked.json` uploaded.
* **Judge:** run `judge/judge_kaggle.ipynb` on Kaggle, with `JA_train.json` and the `runs/*_raw.jsonl` files as input and
  `ANTHROPIC_API_KEY` set as a Kaggle secret.
* **Analysis:** `pip install numpy scipy spacy`, `python -m spacy download ja_core_news_sm`, then
  `python analysis/analyze.py`.

## Credits

* `scorer/evaluate.py` is the official scorer from the PARSEME 2.0 shared task organizers,
  included unchanged apart from a header comment.
* The data and the baseline prompt are from the PARSEME 2.0 and Par-PARSEME organizers.
