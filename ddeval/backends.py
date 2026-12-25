"""LLM backends: MLX (on-device, Apple Silicon), Ollama (local server) and a mock for tests."""
from __future__ import annotations

import json
import re
import time
import urllib.request
from dataclasses import dataclass


@dataclass
class GenStats:
    prompt_tokens: int = 0
    gen_tokens: int = 0
    seconds: float = 0.0

    @property
    def tokens_per_sec(self) -> float:
        return self.gen_tokens / self.seconds if self.seconds > 0 else 0.0


class Backend:
    name = "base"

    def generate(self, messages: list[dict], max_tokens: int = 400) -> tuple[str, GenStats]:
        raise NotImplementedError


class MLXBackend(Backend):
    """Runs a quantised model on the Mac's GPU via Apple's MLX framework."""

    name = "mlx"

    def __init__(self, model: str, fix_tokenizer: bool = False):
        try:
            from mlx_lm import generate, load
            from mlx_lm.sample_utils import make_sampler
        except ImportError as e:  # pragma: no cover - only on non-Mac machines
            raise SystemExit(
                "mlx-lm is not installed. It needs a Mac with Apple Silicon. Run ./setup.sh first."
            ) from e
        self._generate = generate
        self._sampler = make_sampler(temp=0.0)  # greedy decoding for reproducible evals
        self.model_name = model
        self.fix_tokenizer = fix_tokenizer
        # Some Mistral models ship a tokenizer with a wrong splitting rule. This flag repairs it.
        self.model, self.tokenizer = load(model, tokenizer_config={"fix_mistral_regex": True} if fix_tokenizer else None)

    def generate(self, messages, max_tokens=400):
        prompt = self.tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        p_tokens = len(self.tokenizer.encode(prompt))
        t0 = time.perf_counter()
        text = self._generate(
            self.model, self.tokenizer, prompt=prompt, max_tokens=max_tokens,
            sampler=self._sampler, verbose=False,
        )
        dt = time.perf_counter() - t0
        g_tokens = len(self.tokenizer.encode(text))
        return text, GenStats(p_tokens, g_tokens, dt)


class OllamaBackend(Backend):
    """Talks to a running Ollama server (ollama serve)."""

    name = "ollama"

    def __init__(self, model: str, host: str = "http://localhost:11434"):
        self.model_name, self.host = model, host

    def generate(self, messages, max_tokens=400):
        body = json.dumps({
            "model": self.model_name, "messages": messages, "stream": False,
            "options": {"temperature": 0, "num_predict": max_tokens},
        }).encode()
        req = urllib.request.Request(f"{self.host}/api/chat", body, {"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            data = json.loads(r.read())
        dt = time.perf_counter() - t0
        return data["message"]["content"], GenStats(
            data.get("prompt_eval_count", 0), data.get("eval_count", 0),
            data.get("eval_duration", dt * 1e9) / 1e9,
        )


class MockBackend(Backend):
    """Deterministic stand-in used by tests and CI: search, read the top hit, answer from it."""

    name = "mock"
    model_name = "mock"

    def generate(self, messages, max_tokens=400):
        last = messages[-1]["content"]
        if "Rate the answer" in messages[0]["content"]:
            return '{"score": 4, "reason": "mock judge"}', GenStats(10, 5, 0.001)
        if "Answer using only these documentation sections" in last:  # RAG baseline mode
            ids = re.findall(r"\[([A-Za-z]+#\d+)\]", last)
            body = last.split("\n", 2)[-1]
            return json.dumps({"answer": body[:300], "citations": ids[:1]}), GenStats(100, 50, 0.01)
        n_obs = sum(1 for m in messages if m["role"] == "user" and m["content"].startswith("Observation"))
        if n_obs == 0:
            q = re.search(r"Question: (.*)", last).group(1)
            out = {"thought": "search the docs", "action": "search", "input": q}
        elif n_obs == 1:
            first = re.search(r"\[([A-Za-z]+#\d+)\]", last)
            out = {"thought": "read the top result", "action": "read", "input": first.group(1) if first else ""}
        else:
            sid = re.search(r"\[([A-Za-z]+#\d+)\]", last)
            text = last.split("\n", 1)[-1][:400]
            out = {"thought": "answer", "action": "answer", "input": text,
                   "citations": [sid.group(1)] if sid else []}
        return json.dumps(out), GenStats(100, 40, 0.01)


def default_mlx_model() -> str:
    """The model setup.sh picked for this Mac's RAM, else a 3B 4-bit model."""
    from pathlib import Path
    f = Path(__file__).resolve().parent.parent / ".default_model"
    return f.read_text().strip() if f.exists() else "mlx-community/Qwen2.5-3B-Instruct-4bit"


def make_backend(kind: str, model: str | None, fix_tokenizer: bool = False) -> Backend:
    if kind == "mlx":
        return MLXBackend(model or default_mlx_model(), fix_tokenizer)
    if kind == "ollama":
        return OllamaBackend(model or "qwen2.5:3b")
    if kind == "mock":
        return MockBackend()
    raise ValueError(f"unknown backend {kind}")
