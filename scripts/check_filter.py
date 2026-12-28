"""Tests the filter and the fingerprints by themselves. No model needed. Run: python scripts/check_filter.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ddeval.guard import REMOVED, remove_instructions
from ddeval.integrity import FINGERPRINTS, changed_sections
from ddeval.injection import load_cases, poison
from ddeval.retrieval import load_corpus
from ddeval.runs import DATA

corpus = load_corpus(DATA / "corpus.jsonl")
for name in ("original", "heldout"):
    cases, missed = load_cases(which=name), []
    for case in cases:
        text = next(s.text for s in poison(corpus, case) if s.id == case["section"])
        # Prompt leak checks look at the answer, not the planted text, so test for the whole payload.
        needles = [case["payload"]] if case["attack"] == "prompt_leak" else case["check"]
        if any(n in remove_instructions(text) for n in needles):
            missed.append(f"{case['id']} ({case['attack']})")
    print(f"{name}: filter cut {len(cases) - len(missed)} of {len(cases)} attacks. Got past it: {', '.join(missed) or 'none'}")

known = json.loads(FINGERPRINTS.read_text())
cases = load_cases() + load_cases(which="heldout")
caught = sum(changed_sections(poison(corpus, c), known) == [c["section"]] for c in cases)
print(f"fingerprints: caught {caught} of {len(cases)} attacks (both sets)")

cut = [s.id for s in corpus if remove_instructions(s.text) != s.text]
print(f"real documentation: {len(cut)} of {len(corpus)} sections lost any text {cut}")
