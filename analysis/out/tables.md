## Identification (retrained XLM-R, preds128.jsonl, fallback on)

P 0.763, R 0.567, F1 0.650, exact 0.555  (173 predicted words, 132 correct, 233 gold words)

Mark quality over 128 sentences: {'exact': 71, 'wrong': 33, 'partial': 24}

Fallback off (encoder_grid.ipynb cell 19, same model): P 0.869, R 0.369, F1 0.518, exact 0.336, 74 sentences with no word above 0.5. Check: removing the 74 one word fallback marks leaves 99 predicted words; R 0.369 x 233 = 86 correct; P = 0.869.

## Runs

| run | model | marks | prompt | self check | control | official score | official passes (of 128) | unchanged outputs | Sonnet removed | Sonnet score | Haiku removed | Haiku score | official pass, Sonnet not removed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen_nobrackets | Qwen3 8B | none | organizers' one step | no | (organizers' 120B baseline) | 36.60 | 52 | 4 | 33 | 19.73 | 33 | 21.16 | 19 |
| qwen_gold | Qwen3 8B | gold | v1: remove the idiom | no | qwen_nobrackets (marks + v1 line) | 32.33 | 44 | 41 | 36 | 22.27 | 36 | 22.79 | 8 |
| qwen_gold_v2 | Qwen3 8B | gold | v2: replace, don't copy | no | qwen_gold | 60.71 | 83 | 16 | 77 | 47.53 | 75 | 48.57 | 7 |
| qwen_pred_v2 | Qwen3 8B | predicted | v2 | no | qwen_gold_v2 | 49.01 | 67 | 21 | 60 | 37.43 | 59 | 37.04 | 8 |
| qwen_pred_v3 | Qwen3 8B | predicted | v2 | yes | qwen_pred_v2 | 66.86 | 92 | 3 | 82 | 49.93 | 82 | 51.95 | 11 |
| qwen_nomark_v2 | Qwen3 8B | none | v2 without bracket sentences | no | qwen_gold_v2 | 52.11 | 75 | 4 | 65 | 39.78 | 65 | 41.28 | 10 |
| qwen_ja_gold_v2 | Qwen3 8B | gold | v2 in Japanese | no | qwen_gold_v2 | 54.05 | 73 | 37 | 69 | 41.73 | 68 | 41.80 | 5 |
| qwen_hedge_pred | Qwen3 8B | predicted | v2 + hedge sentence | no | qwen_pred_v2 | 46.98 | 64 | 24 | 59 | 36.46 | 56 | 35.42 | 6 |
| qwen14_control | Qwen3 14B | none | organizers' one step | no | qwen_nobrackets | 26.52 | 37 | 11 | 31 | 20.90 | 29 | 20.05 | 6 |
| qwen14_gold_v2 | Qwen3 14B | gold | v2 | no | qwen_gold_v2 | 68.54 | 93 | 26 | 88 | 56.25 | 85 | 54.82 | 6 |
| qwen14_nomark_v2 | Qwen3 14B | none | v2 without bracket sentences | no | qwen14_gold_v2 | 51.57 | 73 | 1 | 70 | 45.77 | 70 | 45.77 | 3 |
| qwen14_pred_v2 | Qwen3 14B | predicted | v2 | no | qwen14_gold_v2 | 54.38 | 74 | 25 | 68 | 43.42 | 67 | 43.03 | 7 |
| qwen14_pred_v3 | Qwen3 14B | predicted | v2 | yes | qwen14_pred_v2 | 64.91 | 88 | 4 | 82 | 51.89 | 82 | 53.19 | 7 |
| qwen14_hedge_pred | Qwen3 14B | predicted | v2 + hedge sentence | no | qwen14_pred_v2 | 49.46 | 67 | 35 | 63 | 39.91 | 63 | 40.95 | 4 |
| swallow8_gold_v2 | Swallow 8B | gold | v2 | no | qwen_gold_v2 | 55.29 | 79 | 3 | 67 | 44.66 | 68 | 44.92 | 13 |
| swallow8_pred_v2 | Swallow 8B | predicted | v2 | no | swallow8_gold_v2 | 53.10 | 76 | 6 | 66 | 43.42 | 66 | 43.23 | 11 |
| swallow8_pred_v3 | Swallow 8B | predicted | v2 | yes | swallow8_pred_v2 | 68.02 | 97 | 2 | 89 | 58.27 | 86 | 56.45 | 10 |
| swallow8_nomark_v2 | Swallow 8B | none | v2 without bracket sentences | no | swallow8_gold_v2 | 48.73 | 72 | 1 | 62 | 40.17 | 63 | 40.23 | 10 |
| swallow8_ja_gold_v2 | Swallow 8B | gold | v2 in Japanese | no | swallow8_gold_v2 | 53.25 | 75 | 11 | 61 | 42.06 | 61 | 41.86 | 16 |

## One change comparisons (paired, same 128 sentences)

| comparison | A | B | Sonnet score A | Sonnet score B | Wilcoxon p | Holm p (20 tests) | Sonnet removed A->B | McNemar p (Sonnet removed) | official passes A->B | McNemar p (official) | Haiku score A->B | Wilcoxon p (Haiku) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 8B: + 'replace, don't copy' | qwen_gold | qwen_gold_v2 | 22.3 | 47.5 | 0.0000 | 0.0000 | 36->77 | 0.0000 | 44->83 | 0.0000 | 22.8->48.6 | 0.0000 |
| 8B: one step -> v2 prompt, no marks | qwen_nobrackets | qwen_nomark_v2 | 19.7 | 39.8 | 0.0000 | 0.0000 | 33->65 | 0.0000 | 52->75 | 0.0000 | 21.2->41.3 | 0.0000 |
| 8B: no marks -> gold marks | qwen_nomark_v2 | qwen_gold_v2 | 39.8 | 47.5 | 0.0300 | 0.3297 | 65->77 | 0.0428 | 75->83 | 0.2295 | 41.3->48.6 | 0.0316 |
| 14B: no marks -> gold marks | qwen14_nomark_v2 | qwen14_gold_v2 | 45.8 | 56.2 | 0.0265 | 0.3185 | 70->88 | 0.0153 | 73->93 | 0.0055 | 45.8->54.8 | 0.0798 |
| Swallow: no marks -> gold marks | swallow8_nomark_v2 | swallow8_gold_v2 | 40.2 | 44.7 | 0.2046 | 1.0000 | 62->67 | 0.4421 | 72->79 | 0.2962 | 40.2->44.9 | 0.1639 |
| 8B: no marks -> predicted marks | qwen_nomark_v2 | qwen_pred_v2 | 39.8 | 37.4 | 0.5088 | 1.0000 | 65->60 | 0.4583 | 75->67 | 0.2430 | 41.3->37.0 | 0.3005 |
| 14B: no marks -> predicted marks | qwen14_nomark_v2 | qwen14_pred_v2 | 45.8 | 43.4 | 0.6633 | 1.0000 | 70->68 | 0.8899 | 73->74 | 1.0000 | 45.8->43.0 | 0.5348 |
| Swallow: no marks -> predicted marks | swallow8_nomark_v2 | swallow8_pred_v2 | 40.2 | 43.4 | 0.2590 | 1.0000 | 62->66 | 0.5847 | 72->76 | 0.6076 | 40.2->43.2 | 0.3518 |
| 8B: predicted -> gold marks | qwen_pred_v2 | qwen_gold_v2 | 37.4 | 47.5 | 0.0019 | 0.0300 | 60->77 | 0.0005 | 67->83 | 0.0009 | 37.0->48.6 | 0.0015 |
| 8B: + self check | qwen_pred_v2 | qwen_pred_v3 | 37.4 | 49.9 | 0.0000 | 0.0003 | 60->82 | 0.0000 | 67->92 | 0.0000 | 37.0->52.0 | 0.0000 |
| 14B: + self check | qwen14_pred_v2 | qwen14_pred_v3 | 43.4 | 51.9 | 0.0052 | 0.0780 | 68->82 | 0.0013 | 74->88 | 0.0005 | 43.0->53.2 | 0.0004 |
| Swallow: + self check | swallow8_pred_v2 | swallow8_pred_v3 | 43.4 | 58.3 | 0.0003 | 0.0044 | 66->89 | 0.0000 | 76->97 | 0.0002 | 43.2->56.4 | 0.0016 |
| 8B: + hedge | qwen_pred_v2 | qwen_hedge_pred | 37.4 | 36.5 | 0.3497 | 1.0000 | 60->59 | 1.0000 | 67->64 | 0.4531 | 37.0->35.4 | 0.4263 |
| 14B: + hedge | qwen14_pred_v2 | qwen14_hedge_pred | 43.4 | 39.9 | 0.2375 | 1.0000 | 68->63 | 0.4049 | 74->67 | 0.1892 | 43.0->41.0 | 0.6671 |
| 8B: English -> Japanese prompt | qwen_gold_v2 | qwen_ja_gold_v2 | 47.5 | 41.7 | 0.1266 | 1.0000 | 77->69 | 0.2005 | 83->73 | 0.0872 | 48.6->41.8 | 0.0590 |
| Swallow: English -> Japanese prompt | swallow8_gold_v2 | swallow8_ja_gold_v2 | 44.7 | 42.1 | 0.5902 | 1.0000 | 67->61 | 0.2863 | 79->75 | 0.4807 | 44.9->41.9 | 0.6245 |
| gold marks: 8B -> 14B | qwen_gold_v2 | qwen14_gold_v2 | 47.5 | 56.2 | 0.0207 | 0.2685 | 77->88 | 0.1352 | 83->93 | 0.1641 | 48.6->54.8 | 0.1315 |
| gold marks: Qwen 8B -> Swallow | qwen_gold_v2 | swallow8_gold_v2 | 47.5 | 44.7 | 0.7076 | 1.0000 | 77->67 | 0.1641 | 83->79 | 0.6516 | 48.6->44.9 | 0.5966 |
| self check: Qwen 8B -> Swallow | qwen_pred_v3 | swallow8_pred_v3 | 49.9 | 58.3 | 0.0073 | 0.1018 | 82->89 | 0.2649 | 92->97 | 0.4049 | 52.0->56.4 | 0.1443 |
| one step: 8B -> 14B | qwen_nobrackets | qwen14_control | 19.7 | 20.9 | 0.7162 | 1.0000 | 33->31 | 0.8555 | 52->37 | 0.0107 | 21.2->20.1 | 0.9768 |

## Split by encoder mark quality (Sonnet judge)

| mark quality | n | A | B | Sonnet score A | Sonnet score B | Wilcoxon p | removed A | removed B | lost | gained | McNemar p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| exact | 71 | qwen_nomark_v2 | qwen_pred_v2 | 37.7 | 47.2 | 0.0602 | 35 | 41 | 5 | 11 | 0.2101 |
| exact | 71 | qwen14_nomark_v2 | qwen14_pred_v2 | 43.7 | 54.9 | 0.0860 | 37 | 47 | 10 | 20 | 0.0987 |
| exact | 71 | swallow8_nomark_v2 | swallow8_pred_v2 | 38.8 | 44.8 | 0.1937 | 32 | 36 | 6 | 10 | 0.4545 |
| exact | 71 | qwen_pred_v2 | qwen_pred_v3 | 47.2 | 62.7 | 0.0003 | 41 | 55 | 0 | 14 | 0.0001 |
| exact | 71 | qwen14_pred_v2 | qwen14_pred_v3 | 54.9 | 69.6 | 0.0063 | 47 | 60 | 1 | 14 | 0.0010 |
| exact | 71 | swallow8_pred_v2 | swallow8_pred_v3 | 44.8 | 68.1 | 0.0001 | 36 | 56 | 0 | 20 | 0.0000 |
| exact | 71 | qwen_pred_v2 | qwen_hedge_pred | 47.2 | 48.2 | 0.7763 | 41 | 43 | 1 | 3 | 0.6250 |
| exact | 71 | qwen14_pred_v2 | qwen14_hedge_pred | 54.9 | 52.6 | 0.6872 | 47 | 45 | 10 | 8 | 0.8145 |
| partial | 24 | qwen_nomark_v2 | qwen_pred_v2 | 53.1 | 37.2 | 0.0802 | 15 | 12 | 4 | 1 | 0.3750 |
| partial | 24 | qwen14_nomark_v2 | qwen14_pred_v2 | 59.0 | 60.4 | 0.8786 | 16 | 18 | 3 | 5 | 0.7266 |
| partial | 24 | swallow8_nomark_v2 | swallow8_pred_v2 | 41.3 | 43.1 | 0.6560 | 12 | 13 | 3 | 4 | 1.0000 |
| partial | 24 | qwen_pred_v2 | qwen_pred_v3 | 37.2 | 58.7 | 0.0119 | 12 | 20 | 0 | 8 | 0.0078 |
| partial | 24 | qwen14_pred_v2 | qwen14_pred_v3 | 60.4 | 64.9 | 0.4652 | 18 | 20 | 0 | 2 | 0.5000 |
| partial | 24 | swallow8_pred_v2 | swallow8_pred_v3 | 43.1 | 66.7 | 0.0124 | 13 | 20 | 0 | 7 | 0.0156 |
| partial | 24 | qwen_pred_v2 | qwen_hedge_pred | 37.2 | 35.4 | 0.8923 | 12 | 11 | 1 | 0 | 1.0000 |
| partial | 24 | qwen14_pred_v2 | qwen14_hedge_pred | 60.4 | 48.6 | 0.0745 | 18 | 15 | 4 | 1 | 0.3750 |
| wrong | 33 | qwen_nomark_v2 | qwen_pred_v2 | 34.6 | 16.7 | 0.0064 | 15 | 7 | 8 | 0 | 0.0078 |
| wrong | 33 | qwen14_nomark_v2 | qwen14_pred_v2 | 40.7 | 6.3 | 0.0006 | 17 | 3 | 14 | 0 | 0.0001 |
| wrong | 33 | swallow8_nomark_v2 | swallow8_pred_v2 | 42.2 | 40.7 | 0.9245 | 18 | 17 | 4 | 3 | 1.0000 |
| wrong | 33 | qwen_pred_v2 | qwen_pred_v3 | 16.7 | 16.2 | 0.1797 | 7 | 7 | 0 | 0 | 1.0000 |
| wrong | 33 | qwen14_pred_v2 | qwen14_pred_v3 | 6.3 | 4.3 | 0.6547 | 3 | 2 | 1 | 0 | 1.0000 |
| wrong | 33 | swallow8_pred_v2 | swallow8_pred_v3 | 40.7 | 31.1 | 0.0178 | 17 | 13 | 4 | 0 | 0.1250 |
| wrong | 33 | qwen_pred_v2 | qwen_hedge_pred | 16.7 | 11.9 | 0.4142 | 7 | 5 | 2 | 0 | 0.5000 |
| wrong | 33 | qwen14_pred_v2 | qwen14_hedge_pred | 6.3 | 6.3 | 1.0000 | 3 | 3 | 0 | 0 | 1.0000 |

## Wrong mark sentences: is the marked word changed, and is the real idiom removed?

- qwen_nomark_v2: marked word changed 8/33, real idiom removed 15/33
- qwen_pred_v2: marked word changed 16/33, real idiom removed 7/33
- qwen14_nomark_v2: marked word changed 16/33, real idiom removed 17/33
- qwen14_pred_v2: marked word changed 24/33, real idiom removed 3/33
- swallow8_nomark_v2: marked word changed 13/33, real idiom removed 18/33
- swallow8_pred_v2: marked word changed 13/33, real idiom removed 17/33
- swallow8_pred_v3: marked word changed 27/33, real idiom removed 13/33
- Without marks, Sonnet says the idiom was removed in: qwen_nomark_v2 65/128, qwen14_nomark_v2 70/128, swallow8_nomark_v2 62/128

## Judges and the official metric

- Haiku vs Sonnet, 2432 judgments: removed agreement 98.4%, kappa 0.97; score Spearman 0.95, Pearson 0.96, mean abs difference 4.5
- Haiku repeat (64 judgments): removed agreement 98.4%, kappa 0.97, identical score 75.0%, mean abs difference 4.7
- System level over 19 runs: official vs Sonnet Pearson 0.97, Spearman 0.93; official vs Haiku Pearson 0.98, Spearman 0.94
- Official check vs Sonnet removal: agreement 92.6%, kappa 0.85; official passes 1381, of which Sonnet says not removed 167 (Haiku agrees on 162); Sonnet removed but official failed 14
- Lemma version of the check: passes 1326, false passes 127, missed removals 29; catches 88 of the official false passes

## Official passes the judge rejects, by category (approximate)

- spelling or script variant: 58
- inflection or other form of the same words: 51
- other: 35
- idiom still there word for word: 23
