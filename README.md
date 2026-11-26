<p align="center"><img src="assets/logo.png" width="128" alt="arabic-rag-chatbot logo"></p>

# arabic-rag-chatbot

Arabic retrieval-augmented chatbot: multilingual-e5-small embeddings + FAISS over real
Arabic Wikipedia passages (XQuAD Arabic split), a FastAPI chat API with an Arabic RTL web
UI and a Postgres chat log. Dockerized and deploy-ready.

Built with AI pair-programming (Claude). All numbers below are real outputs of the
commands shown, not targets.

## Screenshot
![arabic-rag-chatbot UI](results/ui.png)

Real capture of the app running locally: an Arabic question answered with cited passages.

## Dataset
XQuAD Arabic split (Google): 1,190 real Arabic reading-comprehension questions over 240
Wikipedia passages. Parquet in `data/` (source: huggingface.co/datasets/google/xquad).

## Real results (full 1,190-question evaluation, CPU)
- retrieval hit@1: 87.5%  |  hit@5: 97.3%  |  MRR@5: 0.9175 (240-passage corpus)
- reader (AraELECTRA, 60-question sample only, so about +/-12 points of noise): end-to-end exact match 33.3%, token-F1 46.9%; on the gold passage EM 41.7%, F1 61.7%
- full output: results/eval.json, results/sample_answers.json

## Run locally (no Docker)
    pip install -r requirements.txt
    python -m src.evaluate         # builds index, evaluates, writes results/
    pytest -q                      # 3 tests
    uvicorn src.api:app --port 8000
    # open http://localhost:8000/ for the Arabic chat UI

## Run with Docker (Postgres included)
    docker compose up --build     # api on :8000, postgres 16 with migrations applied

Without Docker the API logs chats to SQLite (`data/app.db`); with compose it uses
PostgreSQL (`DATABASE_URL`).

## API
    POST /chat     Arabic question -> grounded answer + top-3 source passages (logged)
    GET  /history  latest logged chats
    GET  /health

## Honest limits
- Reader scores (EM 33.3%, F1 46.9%) come from a 60-question sample, not all 1,190 questions,
  so they are rough. The reader is an extractive span model; swapping in a generative model
  (e.g. a hosted LLM) is a documented next step.
- Corpus is 240 Wikipedia passages (all of XQuAD-Arabic), not the full Arabic Wikipedia. Retrieval over a corpus this small is an easy setting, so hit@5 97.3% will be lower on a real, larger corpus.

## Stack
Python, sentence-transformers (multilingual-e5-small), FAISS, FastAPI, Arabic RTL web UI,
PostgreSQL (Docker) / SQLite, pytest, GitHub Actions CI.


## Evaluation (real numbers, XQuAD-Arabic validation: 1,190 questions / 240 passages)

Retrieval (multilingual-e5-small + FAISS): hit@1 87.5%, hit@5 97.3%, MRR@5 0.9175.
Reader (AraELECTRA, SQuADv2-Arabic): end-to-end EM 33.3% / F1 46.9%; on gold
context EM 41.7% / F1 61.7% (60-question sample, standard Arabic normalization).
The reader abstains ("no reliable answer") instead of guessing when retrieval is
weak or the no-answer head wins. Full details: RUN-RESULTS.md.

## Files not in this repo
`results/retrieval_cache.json` (26 MB) is rebuilt on first run.

