# Run Results (real, reproducible)

All numbers from actual runs on the real Google XQuAD Arabic validation split
(1,190 QA pairs, 240 unique Wikipedia passages). Hardware: CPU-only.

## Retrieval (multilingual-e5-small + FAISS), full 1,190-question eval
- hit-rate@1: 87.5% (1,041/1,190)
- hit-rate@5: 97.3% (1,158/1,190)
- MRR@5: 0.9175

## Answer quality (AraELECTRA reader, SQuADv2-Arabic finetuned), 60-question sample
End-to-end (retrieve top-3, then read), SQuAD-style Arabic normalization
(diacritics/tatweel stripped, alef/ya/ta-marbuta normalized):
- exact match: 33.3% (46.9% token-F1)
- abstains when retrieval is weak or the SQuADv2 no-answer head wins (3/60 abstained)
- EM when it does answer: 35.1%
Reader on gold context (decomposes retrieval vs reader errors):
- exact match: 41.7%, token-F1: 61.7%

Honest context: the reader scores come from a 60-question sample (about +/-12 points of noise),
and retrieval runs over only 240 passages, which is an easy setting. We report the real numbers
and did not tune on the eval set. The reader abstains instead of
guessing when evidence is weak (see NO_ANSWER behavior).

Reproduce:
    python -m src.data          # download XQuAD Arabic parquet
    python -m src.evaluate      # retrieval + reader eval (caches retrieval)
Artifacts: results/eval.json, results/sample_answers.json
