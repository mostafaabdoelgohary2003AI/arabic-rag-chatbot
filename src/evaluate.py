"""Retrieval + answer evaluation on real XQuAD Arabic QA pairs."""
import json, os, random, re
import unicodedata
_AR_DIAC = re.compile(r"[\u064B-\u0652\u0670\u0640]")
def normalize(t):
    t = _AR_DIAC.sub("", t)
    t = re.sub(r"[\u0623\u0625\u0622]", "\u0627", t)
    t = t.replace("\u0649", "\u064A").replace("\u0629", "\u0647")
    t = re.sub(r"[^\w\s]", " ", t, flags=re.UNICODE)
    return " ".join(t.split())

from .data import load_qa, corpus
from .rag import build_index, retrieve
from .reader import answer as reader_answer

def main(n_gen=60):
    rows = load_qa()
    docs = corpus(rows)
    if os.path.exists("results/retrieval_cache.json"):
        cached = json.load(open("results/retrieval_cache.json"))
        results = cached["results"]
        hits1, hits5, rr = cached["hits1"], cached["hits5"], cached["rr"]
    else:
        index = build_index(docs)
        hits1 = hits5 = rr = 0
        results = []
        for r in rows:
            top = retrieve(index, docs, r["question"], k=5)
            ctxs = [c for c, _ in top]
            if r["context"] == ctxs[0]:
                hits1 += 1
            if r["context"] in ctxs:
                hits5 += 1
                rr += 1.0 / (ctxs.index(r["context"]) + 1)
            results.append((r, top))
        json.dump({"results": results, "hits1": hits1, "hits5": hits5, "rr": rr},
                  open("results/retrieval_cache.json", "w"))
    n = len(rows)
    out = {"corpus_passages": len(docs), "questions": n,
           "retrieval": {"hit_rate@1": round(hits1 / n, 4), "hit_rate@5": round(hits5 / n, 4),
                          "mrr@5": round(rr / n, 4)}}
    random.seed(42)
    sample = random.sample(results, min(n_gen, len(results)))
    part_path = "results/reader_partial.json"
    if os.path.exists(part_path):
        part = json.load(open(part_path))
        gen_rows, done_ids = part["gen_rows"], set(part["done_ids"])
    else:
        gen_rows, done_ids = [], set()
    for r, top in sample:
        if r["id"] in done_ids:
            continue
        ans, score = reader_answer(r["question"], top)
        gold = r["answer"]
        gen_rows.append({"id": r["id"], "question": r["question"], "gold": gold,
                          "generated": ans, "reader_score": round(score, 4)})
        done_ids.add(r["id"])
        if len(gen_rows) % 10 == 0:
            json.dump({"gen_rows": gen_rows, "done_ids": sorted(done_ids)}, open(part_path, "w"))
    json.dump({"gen_rows": gen_rows, "done_ids": sorted(done_ids)}, open(part_path, "w"))
    exact = sum(float(normalize(g["generated"]) == normalize(g["gold"])) for g in gen_rows)
    def f1(pred, gold):
        pt, gt = normalize(pred).split(), normalize(gold).split()
        if not pt or not gt:
            return 0.0
        common = set(pt) & set(gt)
        if not common:
            return 0.0
        p, r2 = len(common) / len(pt), len(common) / len(gt)
        return 2 * p * r2 / (p + r2)
    f1s = sum(f1(g["generated"], g["gold"]) for g in gen_rows)
    abstained = sum(1 for g in gen_rows if g["generated"].startswith("لم أجد"))
    n_answered = len(gen_rows) - abstained
    answered_correct_when_answered = sum(float(normalize(g["generated"]) == normalize(g["gold"]))
                                          for g in gen_rows if not g["generated"].startswith("لم أجد"))
    out["reader_eval"] = {"n": len(gen_rows), "exact_match": round(exact / max(len(gen_rows), 1), 4),
                          "token_f1": round(f1s / max(len(gen_rows), 1), 4),
                          "abstained": int(abstained),
                          "em_when_answered": round(answered_correct_when_answered / max(n_answered, 1), 4)}
    gpart_path = "results/gold_reader_partial.json"
    if os.path.exists(gpart_path):
        gpart = json.load(open(gpart_path)); gold_rows, gdone = gpart["rows"], set(gpart["done_ids"])
    else:
        gold_rows, gdone = [], set()
    for r, top in sample:
        if r["id"] in gdone:
            continue
        ans, _ = reader_answer(r["question"], [(r["context"], 1.0)], retriever_threshold=0.0)
        gold_rows.append({"id": r["id"], "gold": r["answer"], "generated": ans})
        gdone.add(r["id"])
        if len(gold_rows) % 10 == 0:
            json.dump({"rows": gold_rows, "done_ids": sorted(gdone)}, open(gpart_path, "w"))
    json.dump({"rows": gold_rows, "done_ids": sorted(gdone)}, open(gpart_path, "w"))
    g_em = sum(float(normalize(g["generated"]) == normalize(g["gold"])) for g in gold_rows)
    g_f1 = sum(f1(g["generated"], g["gold"]) for g in gold_rows)
    out["reader_on_gold_context"] = {"n": len(gold_rows), "exact_match": round(g_em / max(len(gold_rows), 1), 4),
                                      "token_f1": round(g_f1 / max(len(gold_rows), 1), 4)}
    json.dump(out, open("results/eval.json", "w"), indent=2, ensure_ascii=False)
    json.dump(gen_rows[:8], open("results/sample_answers.json", "w"), indent=2, ensure_ascii=False)
    if len(gen_rows) < len(sample):
        print("PARTIAL", len(gen_rows), "/", len(sample)); return
    print(json.dumps(out, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
