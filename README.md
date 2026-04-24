# Lexical-Alignment

Small experiments for testing English-Latin lexical alignment.

## SimAlign Probe

The pytest suite includes a smoke test for whether SimAlign's multilingual
embedding model prefers plausible English-Latin word translations over unrelated
Latin distractors.

Install the dependencies:

```bash
python -m pip install -e ".[test]"
```

Download the mBERT model into this repo for local loading:

```bash
python scripts/download_simalign_model.py
```

Download XLM-R for comparison:

```bash
python scripts/download_simalign_model.py xlmr
```

Run the test:

```bash
pytest
```

Print an inspection table with scores and per-tuple wins:

```bash
python scripts/report_simalign_scores.py
```

Compare a different SimAlign model:

```bash
SIMALIGN_MODEL=xlmr python scripts/report_simalign_scores.py
SIMALIGN_MODEL=bert python scripts/report_simalign_scores.py
```

Compare mBERT and XLM-R side by side:

```bash
python scripts/compare_simalign_models.py
```

Evaluate sentence embedding models that are trained for cross-lingual similarity:

```bash
python scripts/report_sentence_embedding_scores.py --model labse
python scripts/report_sentence_embedding_scores.py --model e5
```

Run LaBSE on the larger CSV probe set:

```bash
python scripts/report_sentence_embedding_scores.py --model labse --dataset data/english_latin_large_probe.csv
python scripts/report_sentence_embedding_scores.py --model labse --dataset data/english_latin_large_probe.csv --losses-only
```

Run all-vs-all ranking on the Seneca sentence word glosses:

```bash
python scripts/report_sentence_word_ranking.py --model labse
python scripts/report_sentence_word_ranking.py --model labse --losses-only
```

Compare the sentence embedding models side by side:

```bash
python scripts/compare_sentence_embedding_models.py
```

PyTorch MPS may be unavailable inside restricted/sandboxed shells even when it
works in a normal local shell. Force CPU when needed:

```bash
SIMALIGN_DEVICE=cpu python scripts/report_sentence_embedding_scores.py --model labse
```

If `models/bert-base-multilingual-cased` exists, the test loads that local copy.
Otherwise, SimAlign falls back to the normal Hugging Face cache.

The test uses `mps` automatically when PyTorch reports Apple GPU support is
available. To force a device:

```bash
SIMALIGN_DEVICE=cpu pytest
SIMALIGN_DEVICE=mps pytest
```
