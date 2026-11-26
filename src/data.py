"""XQuAD Arabic split: real Arabic QA pairs over Wikipedia passages."""
import pandas as pd

def load_qa(path="data/xquad_ar.parquet"):
    df = pd.read_parquet(path)
    rows = []
    for _, r in df.iterrows():
        ctx = r["context"] if isinstance(r["context"], str) else r["context"].decode()
        ans = r["answers"]
        rows.append({
            "id": str(r["id"]),
            "question": r["question"],
            "context": ctx,
            "answer": ans["text"][0] if isinstance(ans, dict) else ans[0]["text"] if isinstance(ans[0], dict) else str(ans[0]),
        })
    return rows

def corpus(rows):
    seen, docs = set(), []
    for r in rows:
        if r["context"] not in seen:
            seen.add(r["context"])
            docs.append({"context": r["context"]})
    return docs
