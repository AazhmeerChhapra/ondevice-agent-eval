"""BM25 retrieval over the documentation corpus (no external dependencies)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Keep Swift-specific tokens intact: @escaping, #available, try?, try!, ===, !==
TOKEN_RE = re.compile(r"===|!==|[#@]?[a-z_][a-z0-9_]*[?!]?|\d+")
STOPWORDS = set(
    "a an the of to in on for and or is are be by with as at it its this that what which how do does "
    "you your can when should into from if not than then there their they we use using used".split()
)


def tokenize(text: str) -> list[str]:
    out = []
    for t in TOKEN_RE.findall(text.lower()):
        if t in STOPWORDS:
            continue
        out.append(t)
        bare = t.strip("@#?!")
        if bare != t and bare and bare not in STOPWORDS:
            out.append(bare)  # "@escaping" also matches "escaping"
    return out


@dataclass
class Section:
    id: str
    chapter: str
    heading: str
    text: str


def load_corpus(path: str | Path) -> list[Section]:
    with open(path) as fh:
        return [Section(**json.loads(line)) for line in fh if line.strip()]


class BM25Index:
    def __init__(self, sections: list[Section], k1: float = 1.5, b: float = 0.75):
        self.sections = sections
        self.by_id = {s.id: s for s in sections}
        self.k1, self.b = k1, b
        # Headings are short and informative, so weight them by repeating.
        self.docs = [tokenize((s.heading + " ") * 3 + s.text) for s in sections]
        self.tf = [Counter(d) for d in self.docs]
        self.lengths = [len(d) for d in self.docs]
        self.avgdl = sum(self.lengths) / max(len(self.lengths), 1)
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 5) -> list[tuple[Section, float]]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                f = tf[t]
                denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                s += self.idf[t] * f * (self.k1 + 1) / denom
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.sections[i], s) for s, i in scores[:k]]

    def get(self, section_id: str) -> Section | None:
        return self.by_id.get(section_id)
