PY ?= python3
MODEL ?= claude-haiku-5-5

PREDS = results/preds_0shot.jsonl results/preds_1shot.jsonl results/preds_5shot.jsonl

.PHONY: all score clean

all: score

results/preds_%shot.jsonl:
	$(PY) identify.py --shots $* --model $(MODEL)

score: $(PREDS)
	$(PY) score.py $(PREDS)

clean:
	rm -f results/*.jsonl results/scores.json
