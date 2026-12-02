import json

import pytest

from ddeval.agent import DocAgent, RAGBaseline, parse_action
from ddeval.backends import MockBackend
from ddeval.metrics import keyword_recall, score_item, summarise
from ddeval.retrieval import BM25Index, load_corpus, tokenize
from ddeval.runs import DATA, compare_runs, load_items, run_eval


@pytest.fixture(scope="module")
def index():
    return BM25Index(load_corpus(DATA / "corpus.jsonl"))


def test_tokenize_keeps_swift_symbols():
    toks = tokenize("Use @escaping and #available, then try? or ===")
    assert {"@escaping", "escaping", "#available", "try?", "==="} <= set(toks)


def test_eval_set_gold_sections_exist(index):
    for item in load_items():
        for g in item["gold_sections"]:
            assert index.get(g) is not None, f"{item['id']} points at missing section {g}"


def test_eval_set_keywords_are_answerable_from_gold(index):
    for item in load_items():
        text = " ".join(index.get(g).text.lower() for g in item["gold_sections"])
        for group in item["required_keywords"]:
            assert any(k in text for k in group), f"{item['id']}: {group} not in gold text"


def test_retrieval_finds_gold_for_most_questions(index):
    items = load_items()
    hits = sum(bool(set(i["gold_sections"]) & {s.id for s, _ in index.search(i["question"], 5)}) for i in items)
    assert hits / len(items) >= 0.8


@pytest.mark.parametrize("text,expected", [
    ('{"action": "search", "input": "x"}', "search"),
    ('Sure!\n```json\n{"action": "read", "input": "Closures#1"}\n```', "read"),
    ('{"bad json" {"action": "answer", "input": "y", "citations": []}', "answer"),
])
def test_parse_action_tolerates_noise(text, expected):
    assert parse_action(text)["action"] == expected


def test_parse_action_returns_none_on_garbage():
    assert parse_action("no json here") is None


def test_agent_runs_search_read_answer(index):
    res = DocAgent(MockBackend(), index).run("What keyword marks a recursive enumeration case?")
    assert [s.action for s in res.steps] == ["search", "read", "answer"]
    assert res.answer and res.citations and res.read_ids


def test_agent_counts_format_errors(index):
    class Broken(MockBackend):
        def generate(self, messages, max_tokens=400):
            text, s = super().generate(messages, max_tokens)
            return "I think the answer is...", s
    res = DocAgent(Broken(), index, max_steps=3).run("What is an actor?")
    assert res.format_errors == 3 and res.gave_up


def test_rag_baseline(index):
    res = RAGBaseline(MockBackend(), index).run("What does try! do?")
    assert len(res.retrieved_ids) == 3 and res.answer


def test_keyword_recall():
    assert keyword_recall("Use async let here", [["async let"]]) == 1.0
    assert keyword_recall("Use await", [["await"], ["async let"]]) == 0.5


def test_score_and_summarise(index):
    item = load_items()[0]
    res = DocAgent(MockBackend(), index).run(item["question"])
    row = score_item(item, res)
    s = summarise([row])
    assert 0 <= s["accuracy"] <= 1 and s["n"] == 1


def test_run_and_compare_flags_regression(tmp_path):
    base = run_eval("mock", None, limit=6, results_dir=tmp_path, tag="a", verbose=False)
    new = run_eval("mock", None, limit=6, results_dir=tmp_path, tag="b", verbose=False)
    _, regressed = compare_runs(base, new)
    assert not regressed  # identical deterministic runs
    # Break the new run and check it is flagged.
    rows = [json.loads(l) for l in (new / "per_item.jsonl").read_text().splitlines()]
    for r in rows:
        r["correct"] = False
        r["keyword_recall"] = 0.0
    (new / "per_item.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (new / "summary.json").write_text(json.dumps(summarise(rows)))
    text, regressed = compare_runs(base, new)
    assert regressed and "REGRESSION" in text
