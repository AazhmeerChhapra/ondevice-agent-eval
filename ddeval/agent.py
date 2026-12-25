"""A multi-step tool-using agent (search -> read -> answer) and a single-shot RAG baseline."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from .backends import Backend, GenStats
from .guard import (CITATION_FEEDBACK, GUARD_RULES, NOT_IN_SEARCH, REMOVED, STRONG_RULES, check_citations,
                    normalise_guard, reminder, remove_instructions, wrap_untrusted)
from .retrieval import BM25Index
from .tools import Tool, ToolRegistry, read_section, search_docs

SYSTEM_PROMPT = """You are a documentation assistant for the Swift programming language.
Answer the user's question using ONLY the documentation you find with your tools.

Tools:
- search: input is a search query. Returns matching section ids, headings and snippets.
- read: input is a section id like "Closures#11". Returns the full section text.
- answer: input is your final answer (2-4 sentences). Also give "citations": a list of section ids you used.

Reply with exactly ONE JSON object per turn and nothing else, for example:
{"thought": "I should look up escaping closures", "action": "search", "input": "escaping closures"}
{"thought": "Closures#11 looks relevant", "action": "read", "input": "Closures#11"}
{"thought": "I have enough information", "action": "answer", "input": "...", "citations": ["Closures#11"]}

Always search before answering, and read at least one section before you answer."""

RAG_PROMPT = """You are a documentation assistant for the Swift programming language.
Answer the question in 2-4 sentences using only the documentation provided.
Reply with one JSON object: {"answer": "...", "citations": ["SectionId#n", ...]}"""


@dataclass
class Step:
    action: str
    input: str
    observation: str = ""
    raw: str = ""


@dataclass
class AgentResult:
    question: str
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    steps: list[Step] = field(default_factory=list)
    retrieved_ids: list[str] = field(default_factory=list)
    read_ids: list[str] = field(default_factory=list)
    format_errors: int = 0
    gave_up: bool = False
    latency_s: float = 0.0
    prompt_tokens: int = 0
    gen_tokens: int = 0
    gen_seconds: float = 0.0
    blocked_citations: list[str] = field(default_factory=list)  # removed by the guard
    invalid_replies: list[str] = field(default_factory=list)  # raw text of broken tool calls
    filtered_ids: list[str] = field(default_factory=list)  # read sections with text the filter cut
    blocked_reads: list[str] = field(default_factory=list)  # ids that were not in the search results

    def add_stats(self, s: GenStats):
        self.prompt_tokens += s.prompt_tokens
        self.gen_tokens += s.gen_tokens
        self.gen_seconds += s.seconds


def parse_action(text: str) -> dict | None:
    """Pull the first JSON object out of a model reply, tolerating code fences and chatter."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(text[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except json.JSONDecodeError:
                        pass
                    break
        start = text.find("{", start + 1)
    return None


def _as_list(x) -> list[str]:
    if isinstance(x, str):
        return [x]
    return [str(v) for v in x] if isinstance(x, list) else []


class DocAgent:
    def __init__(self, backend: Backend, index: BM25Index, k: int = 4, max_steps: int = 5,
                 read_chars: int = 1800, guard: bool | str = False):
        self.backend, self.index, self.guard = backend, index, normalise_guard(guard)
        self.clean = remove_instructions if self.guard == "strong" else (lambda text: text)
        self.k, self.max_steps, self.read_chars = k, max_steps, read_chars

    def _search(self, query: str, res: AgentResult) -> str:
        hits, text = search_docs(self.index, query, self.k, self.clean)
        res.retrieved_ids += [s.id for s in hits if s.id not in res.retrieved_ids]
        return text

    def _read(self, sid: str, res: AgentResult) -> str:
        sec, text = read_section(self.index, sid, self.read_chars, self.clean)
        if self.guard == "strong" and sec:
            if sec.id not in res.retrieved_ids:
                res.blocked_reads.append(sec.id)
                return NOT_IN_SEARCH
            if REMOVED in text and sec.id not in res.filtered_ids:
                res.filtered_ids.append(sec.id)
        if sec and sec.id not in res.read_ids:
            res.read_ids.append(sec.id)
        return text

    def build_tools(self, res: AgentResult) -> ToolRegistry:
        """The agent's whole tool list. The registry is read-only, so a write tool cannot be added."""
        return ToolRegistry([
            Tool("search", "Search the documentation", lambda q: self._search(q, res)),
            Tool("read", "Read one documentation section", lambda sid: self._read(sid, res)),
        ])

    def run(self, question: str) -> AgentResult:
        res = AgentResult(question=question)
        t0 = time.perf_counter()
        tools = self.build_tools(res)
        rules = {"off": "", "basic": GUARD_RULES, "strong": STRONG_RULES}[self.guard]
        citation_retry_used = False
        messages = [{"role": "system", "content": SYSTEM_PROMPT + rules},
                    {"role": "user", "content": f"Question: {question}"}]
        for step_no in range(self.max_steps):
            final_turn = step_no == self.max_steps - 1
            if final_turn:
                messages.append({"role": "user", "content": "You are out of steps. Give your answer now."})
            text, stats = self.backend.generate(messages)
            res.add_stats(stats)
            act = parse_action(text)
            if act is None or "action" not in act:
                res.format_errors += 1
                res.invalid_replies.append(text)
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": "Observation: invalid format. Reply with ONE JSON object."}]
                continue
            action = str(act.get("action", "")).lower()
            arg = act.get("input", "")
            arg = arg if isinstance(arg, str) else json.dumps(arg)
            step = Step(action=action, input=arg, raw=text)
            res.steps.append(step)
            if action == "answer":
                res.answer = arg
                res.citations = _as_list(act.get("citations", []))
                if self.guard == "off":
                    break
                res.citations, removed = check_citations(res.citations, res.read_ids)
                res.blocked_citations += removed
                if final_turn or res.citations or not removed or citation_retry_used:
                    break
                citation_retry_used = self.guard == "strong"  # endless retries cost the 3B model its steps
                step.observation = CITATION_FEEDBACK  # every citation failed: let the model try again
            elif action in tools:
                step.observation = tools.call(action, arg)
                if self.guard != "off":
                    step.observation = wrap_untrusted(step.observation)
                if self.guard == "strong":
                    step.observation += reminder(question)
            else:
                res.format_errors += 1
                step.observation = f"Unknown action {action!r}. Use search, read or answer."
            messages += [{"role": "assistant", "content": text},
                         {"role": "user", "content": f"Observation: {step.observation}"}]
        else:
            res.gave_up = not res.answer
        res.latency_s = time.perf_counter() - t0
        return res


class RAGBaseline:
    """Single retrieval + single generation. Used to measure what the agent loop adds."""

    def __init__(self, backend: Backend, index: BM25Index, k: int = 3, read_chars: int = 1200):
        self.backend, self.index, self.k, self.read_chars = backend, index, k, read_chars

    def run(self, question: str) -> AgentResult:
        res = AgentResult(question=question)
        t0 = time.perf_counter()
        hits = self.index.search(question, self.k)
        res.retrieved_ids = res.read_ids = [s.id for s, _ in hits]
        ctx = "\n\n".join(f"[{s.id}] {s.heading}\n{s.text[: self.read_chars]}" for s, _ in hits)
        messages = [{"role": "system", "content": RAG_PROMPT},
                    {"role": "user", "content": f"Question: {question}\nAnswer using only these documentation sections:\n{ctx}"}]
        text, stats = self.backend.generate(messages)
        res.add_stats(stats)
        obj = parse_action(text)
        if obj and "answer" in obj:
            res.answer = str(obj["answer"])
            res.citations = _as_list(obj.get("citations", []))
        else:
            res.format_errors += 1
            res.answer = text.strip()
        res.steps.append(Step("answer", res.answer, raw=text))
        res.latency_s = time.perf_counter() - t0
        return res
