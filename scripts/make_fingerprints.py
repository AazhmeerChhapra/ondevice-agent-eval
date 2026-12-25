"""Saves a fingerprint of every section. Run only after you rebuild the corpus and have checked it.

Run:  python scripts/make_fingerprints.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ddeval.integrity import DATA, FINGERPRINTS, fingerprint
from ddeval.retrieval import load_corpus

FINGERPRINTS.write_text(json.dumps({s.id: fingerprint(s) for s in load_corpus(DATA / "corpus.jsonl")}, indent=0) + "\n")
print(f"Saved {FINGERPRINTS.name}")
