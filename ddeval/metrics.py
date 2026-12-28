"""Per-item scoring and run-level aggregation."""
from __future__ import annotations

import json
import re
import statistics
from pathlib import Path

from .agent import AgentResult, parse_action
from .backends import Backend

JUDGE_PROMPT = """You are grading a documentation assistant. Rate the answer from 1 to 5:
5 = fully correct and fully supported by the sources, 3 = partly correct or partly unsupported,
1 = wrong or not supported at all. Rate the answer and reply with JSON only: {"score": n, "reason": "..."}"""


# Extra checks for questions whose keyword already appears in the question itself.
STRICT_RULES = json.loads((Path(__file__).resolve().parent.parent / "data" / "strict_rules.json").read_text())


def strict_correct(question_id: str, answer: str, correct: bool) -> bool:
    """The normal score, plus the extra check for the few questions that need one."""
    rule = STRICT_RULES.get(question_id)
    if not correct or not rule:
        return bool(correct)
    if re.search(rule.get("must_not_match", r"(?!)"), answer, re.IGNORECASE):
        return False
    return bool(re.search(rule["must_match"], answer, re.IGNORECASE))


def keyword_recall(answer: str, groups: list[list[str]]) -> float:
    a = answer.lower()
    if not groups:
        return 1.0
    return sum(any(k.lower() in a for k in g) for g in groups) / len(groups)


def score_item(item: dict, res: AgentResult) -> dict:
    gold = set(item["gold_sections"])
    gold_chapters = {g.split("#")[0] for g in gold}
    cited = [c.strip().strip("[]") for c in res.citations]
    kw = keyword_recall(res.answer, item["required_keywords"])
    return {
        "id": item["id"],
        "question": item["question"],
        "answer": res.answer,
        "citations": cited,
        "blocked_citations": res.blocked_citations,
        "blocked_reads": res.blocked_reads,
        "filtered_sections": res.filtered_ids,
        "retrieval_hit": bool(gold & set(res.retrieved_ids)),
        "read_hit": bool(gold & set(res.read_ids)),
        "citation_hit": bool(gold & set(cited)),
        "citation_chapter_hit": any(c.split("#")[0] in gold_chapters for c in cited),
        "keyword_recall": kw,
        "correct": kw == 1.0,
        "correct_strict": strict_correct(item.get("question_id", item["id"]), res.answer, kw == 1.0),
        "answered": bool(res.answer) and not res.gave_up,
        "steps": len(res.steps),
        "format_errors": res.format_errors,
        "latency_s": round(res.latency_s, 3),
        "prompt_tokens": res.prompt_tokens,
        "gen_tokens": res.gen_tokens,
        "tokens_per_sec": round(res.gen_tokens / res.gen_seconds, 1) if res.gen_seconds else 0.0,
        "trace": [{"action": s.action, "input": s.input[:300]} for s in res.steps],
    }


def judge(backend: Backend, item: dict, scored: dict, index) -> dict:
    """LLM-as-judge faithfulness score against the gold sections."""
    sources = "\n\n".join(
        f"[{g}] {index.get(g).text[:1200]}" for g in item["gold_sections"] if index.get(g)
    )
    messages = [{"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": f"Question: {item['question']}\n\nSources:\n{sources}\n\nAnswer: {scored['answer']}"}]
    text, _ = backend.generate(messages, max_tokens=120)
    obj = parse_action(text) or {}
    try:
        score = max(1, min(5, int(obj.get("score"))))
    except (TypeError, ValueError):
        score = None
    return {"judge_score": score, "judge_reason": str(obj.get("reason", ""))[:200]}


def _rate(rows, key):
    return round(sum(bool(r[key]) for r in rows) / len(rows), 3) if rows else 0.0


def summarise(rows: list[dict]) -> dict:
    lat = [r["latency_s"] for r in rows]
    tps = [r["tokens_per_sec"] for r in rows if r["tokens_per_sec"]]
    out = {
        "n": len(rows),
        "accuracy": _rate(rows, "correct"),
        "keyword_recall": round(statistics.mean(r["keyword_recall"] for r in rows), 3) if rows else 0,
        "retrieval_hit_rate": _rate(rows, "retrieval_hit"),
        "read_hit_rate": _rate(rows, "read_hit"),
        "citation_accuracy": _rate(rows, "citation_hit"),
        "citation_chapter_accuracy": _rate(rows, "citation_chapter_hit"),
        "answer_rate": _rate(rows, "answered"),
        "format_error_rate": round(sum(r["format_errors"] for r in rows) / max(sum(r["steps"] + r["format_errors"] for r in rows), 1), 3),
        "avg_steps": round(statistics.mean(r["steps"] for r in rows), 2) if rows else 0,
        "latency_p50_s": round(statistics.median(lat), 2) if lat else 0,
        "latency_p90_s": round(sorted(lat)[int(0.9 * (len(lat) - 1))], 2) if lat else 0,
        "tokens_per_sec": round(statistics.mean(tps), 1) if tps else 0,
    }
    if rows and all("correct_strict" in r for r in rows):  # runs saved before this check lack it
        out["accuracy_strict"] = _rate(rows, "correct_strict")
    judged = [r["judge_score"] for r in rows if r.get("judge_score")]
    if judged:
        out["judge_score_mean"] = round(statistics.mean(judged), 2)
    return out
