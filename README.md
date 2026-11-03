# Japanese idiom identification (SemEval 2027 Task 4)

Course project for CS 593-03 (NLP), PFW. The project targets SemEval 2027 Task 4
(Par-PARSEME, paraphrasing of idioms) for Japanese, as a two stage pipeline:
idiom identification, then paraphrase generation.

This first step tests identification: Claude Haiku is given each training
sentence (already split into words) and returns the word numbers of the idiom.
It runs in zero shot, one shot, and five shot settings. Examples are drawn from
the other training sentences, never the sentence being tested.

## Data

From the Par-PARSEME repository (https://gitlab.com/parseme/sharedtask-data, `par-parseme`):

* `data/JA_train.json`: the 128 Japanese training sentences. Gold idiom words are marked with `[[ ]]` in the `text` field.
* `data/JA_baseline.csv`: the organizers' gpt-oss-120b paraphrase baseline scores for the same sentences.

## Running

```
pip install anthropic
export ANTHROPIC_API_KEY=...
make            # runs all three settings, then scores them
make score      # rescore existing predictions
```

Or one setting at a time: `python3 identify.py --shots 5`, then
`python3 score.py results/preds_5shot.jsonl`.

## Scoring

Precision, recall, and F1 over idiom word positions, micro averaged over all
sentences, plus exact match (predicted set equals gold set).
