"""Arabic RAG chatbot API: retrieve real Wikipedia passages, answer with citation."""
import os
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from . import db, rag
from .data import load_qa, corpus

app = FastAPI(title="arabic-rag-chatbot", version="1.0.0")
_state = {}

def state():
    if not _state:
        rows = load_qa()
        docs = corpus(rows)
        _state["docs"] = docs
        _state["index"] = rag.build_index(docs)
    return _state

class Question(BaseModel):
    question: str

@app.on_event("startup")
def startup():
    db.run_migrations()
    state()

@app.get("/health")
def health():
    return {"status": "ok", "passages": len(state()["docs"])}

@app.post("/chat")
def chat(q: Question):
    st = state()
    top = rag.retrieve(st["index"], st["docs"], q.question, k=3)
    from .reader import answer as reader_answer
    answer, conf = reader_answer(q.question, top)
    sources = [{"passage": c[:220], "score": round(s, 4)} for c, s in top]
    db.log_chat(q.question, answer, sources)
    return {"answer": answer, "confidence": round(conf, 4), "sources": sources}

@app.get("/history")
def get_history(limit: int = 50):
    return {"chats": db.history(limit)}

@app.get("/", response_class=HTMLResponse)
def index():
    with open("static/index.html") as f:
        return f.read()
