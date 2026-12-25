"""Checks whether the Mistral tokenizer repair changes any text this project uses. Loads no model."""
from __future__ import annotations

from .agent import SYSTEM_PROMPT
from .retrieval import load_corpus
from .runs import DATA, load_items


def count_differences(plain, fixed, texts: list[str]) -> tuple[int, int, int]:
    """Returns (texts that differ, tokens before, tokens after)."""
    before, after = [plain.encode(t) for t in texts], [fixed.encode(t) for t in texts]
    return sum(a != b for a, b in zip(before, after)), sum(map(len, before)), sum(map(len, after))


def check(model: str) -> int:
    """Exit code 0: the repair changes nothing here. Exit code 3: it does, so older runs were affected."""
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    path = snapshot_download(model, allow_patterns=["*.json", "*.jinja", "*.model", "*.txt"])
    plain = AutoTokenizer.from_pretrained(path, fix_mistral_regex=False)
    fixed = AutoTokenizer.from_pretrained(path, fix_mistral_regex=True)
    texts = [SYSTEM_PROMPT, *(i["question"] for i in load_items()),
             *(s.text for s in load_corpus(DATA / "corpus.jsonl"))]
    changed, before, after = count_differences(plain, fixed, texts)
    print(f"Tokenizer repair changes {changed} of {len(texts)} texts ({before} tokens before, {after} after)")
    return 3 if changed else 0
