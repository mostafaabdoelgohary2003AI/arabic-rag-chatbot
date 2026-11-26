"""AraELECTRA extractive QA reader (Arabic SQuADv2-finetuned) with honest abstention."""
import torch
from transformers import AutoModelForQuestionAnswering, AutoTokenizer

MODEL = "ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA"
_tok = _mdl = None
NO_ANSWER = "لم أجد إجابة موثوقة في المصادر المتاحة."

def _load():
    global _tok, _mdl
    if _mdl is None:
        _tok = AutoTokenizer.from_pretrained(MODEL)
        _mdl = AutoModelForQuestionAnswering.from_pretrained(MODEL)
        _mdl.eval()
    return _tok, _mdl

def answer(question, contexts, retriever_threshold=0.80):
    """Return (answer_text, confidence). Abstains when retrieval is weak or the
    SQuADv2 no-answer head beats every span - never fabricates."""
    if not contexts or contexts[0][1] < retriever_threshold:
        return NO_ANSWER, 0.0
    tok, mdl = _load()
    best_text, best_score = "", -1e18
    best_null = 0.0
    for ctx, _ in contexts[:3]:
        inp = tok(question, ctx, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            out = mdl(**inp)
        sl, el = out.start_logits[0], out.end_logits[0]
        n = sl.shape[0]
        null = float(sl[0] + el[0])
        best_null = max(best_null, null)
        bi, bj, bv = 1, 1, -1e18
        for i in range(1, n):
            jm = min(n, i + 20)
            j = el[i:jm].argmax().item() + i
            v = float(sl[i] + el[j])
            if v > bv:
                bi, bj, bv = i, j, v
        if bv > best_score:
            span = tok.decode(inp["input_ids"][0][bi:bj + 1], skip_special_tokens=True)
            best_text, best_score = span, bv
    if best_score < best_null or not best_text.strip():
        return NO_ANSWER, 0.0
    return best_text.strip(), round(float(best_score), 4)
