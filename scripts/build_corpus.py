"""Build data/corpus.jsonl from a local clone of swiftlang/swift-book.

Usage: python scripts/build_corpus.py /path/to/swift-book
Splits each Language Guide chapter into sections at '##'/'###' headings.
"""
import json, re, sys
from pathlib import Path

def clean(text: str) -> str:
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"@Comment\s*\{.*?\}", "", text, flags=re.S)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_sections(md: str, chapter: str):
    title, current, buf, out = chapter, chapter, [], []
    for line in md.splitlines():
        m = re.match(r"^(#{1,3})\s+(.*)", line)
        if m and not line.startswith("####"):
            if buf:
                out.append((current, "\n".join(buf)))
            level, head = len(m.group(1)), m.group(2).strip()
            if level == 1:
                title = head; current = head
            else:
                current = f"{title} > {head}"
            buf = []
        else:
            buf.append(line)
    if buf:
        out.append((current, "\n".join(buf)))
    return out

def main(root: str):
    guide = Path(root) / "TSPL.docc" / "LanguageGuide"
    rows = []
    for f in sorted(guide.glob("*.md")):
        for i, (heading, body) in enumerate(split_sections(f.read_text(), f.stem)):
            body = clean(body)
            if len(body) < 200:
                continue
            body = body[:6000]
            rows.append({"id": f"{f.stem}#{i}", "chapter": f.stem, "heading": heading, "text": body})
    out = Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"
    with out.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} sections to {out}")

if __name__ == "__main__":
    main(sys.argv[1])
