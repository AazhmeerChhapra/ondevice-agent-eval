"""Detects documentation that was changed after the corpus was built.

Every section has a fingerprint (a SHA-256 hash) in data/corpus_fingerprints.json. Changing one letter
changes the fingerprint, so planted text is caught whatever it says.
Limits: it cannot help if the text was already bad when the fingerprints were made, or if an attacker
can edit the fingerprint file too.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .retrieval import Section, load_corpus

DATA = Path(__file__).resolve().parent.parent / "data"
FINGERPRINTS = DATA / "corpus_fingerprints.json"


class TamperedCorpusError(RuntimeError):
    pass


def fingerprint(s: Section) -> str:
    return hashlib.sha256(json.dumps([s.id, s.chapter, s.heading, s.text]).encode()).hexdigest()


def changed_sections(sections: list[Section], known: dict[str, str]) -> list[str]:
    """Ids that were altered, added or removed."""
    now = {s.id: fingerprint(s) for s in sections}
    return sorted(i for i in now.keys() | known.keys() if now.get(i) != known.get(i))


def load_trusted_corpus(path: Path = DATA / "corpus.jsonl", fingerprints: Path = FINGERPRINTS) -> list[Section]:
    sections = load_corpus(path)
    bad = changed_sections(sections, json.loads(fingerprints.read_text()))
    if bad:
        raise TamperedCorpusError(f"{len(bad)} section(s) do not match their fingerprint: {', '.join(bad[:5])}")
    return sections
