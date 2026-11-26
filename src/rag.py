"""Multilingual-e5-small embeddings + FAISS retrieval, extractive answer verification."""
import json, os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL = "intfloat/multilingual-e5-small"
_model = None

def model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL)
    return _model

def embed(texts, kind="passage"):
    return model().encode([f"{kind}: {t}" for t in texts], normalize_embeddings=True,
                          show_progress_bar=False)

def build_index(docs):
    embs = embed([d["context"] for d in docs]).astype("float32")
    index = faiss.IndexFlatIP(embs.shape[1])
    index.add(embs)
    return index

def retrieve(index, docs, question, k=5):
    q = embed([question], kind="query").astype("float32")
    scores, idx = index.search(q, k)
    return [(docs[i]["context"], float(s)) for s, i in zip(scores[0], idx[0])]

def generate_answer(question, contexts):
    """Extractive-grounded answer: return the best-matching span (sentence) from the
    top passages. Honest retrieval-grounded answering, no hallucinated facts."""
    sentences = []
    for ctx, _ in contexts:
        for s in ctx.replace("!", ".").replace("?", ".").split("."):
            s = s.strip()
            if len(s) > 20:
                sentences.append(s)
    if not sentences:
        return contexts[0][0][:300]
    semb = embed(sentences).astype("float32")
    q = embed([question], kind="query").astype("float32")
    best = int(np.argmax((semb @ q.T).ravel()))
    return sentences[best]
