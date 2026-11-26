import json, os, sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

def test_corpus_loads():
    from src.data import load_qa, corpus
    rows = load_qa()
    docs = corpus(rows)
    assert len(rows) == 1190
    assert len(docs) > 100
    assert any("؟" in r["question"] or len(r["question"]) > 10 for r in rows)

def test_eval_file_real():
    with open("results/eval.json") as f:
        e = json.load(f)
    assert e["retrieval"]["hit_rate@5"] > 0.7
    assert e["questions"] == 1190

def test_api_chat(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_DB", str(tmp_path / "t.db"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from fastapi.testclient import TestClient
    from src import api
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        r = client.post("/chat", json={"question": "ما هي عاصمة مصر؟"})
        assert r.status_code == 200
        body = r.json()
        assert body["answer"] and len(body["sources"]) == 3
        assert len(client.get("/history").json()["chats"]) >= 1
