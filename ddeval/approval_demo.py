"""Demo of human approval: a tool that can change something must ask before it runs.

The documentation agent itself has no tools like this. This shows the safety pattern you would use
if it ever needed one. Run:  python -m ddeval approval-demo
"""
from __future__ import annotations

from pathlib import Path

from .runs import RESULTS
from .tools import Approver, Tool, ToolRegistry, ask_human


def make_demo_registry(folder: Path, approver: Approver = ask_human) -> ToolRegistry:
    def save_note(text: str) -> str:
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "notes.txt", "a") as fh:
            fh.write(text + "\n")
        return f"Saved the note to {folder / 'notes.txt'}"

    return ToolRegistry([
        Tool("word_count", "Count the words in a text", lambda t: f"{len(t.split())} words"),
        Tool("save_note", "Write a line of text to notes.txt on this computer", save_note,
             read_only=False, risky=True),
    ], allow_writes=True, approver=approver)


def main() -> None:
    reg, text = make_demo_registry(RESULTS / "approval_demo"), "Swift closures can be escaping."
    print("1. A safe, read-only tool runs straight away:")
    print("  ", reg.call("word_count", text))
    print("\n2. A risky tool has to ask you first:")
    print("  ", reg.call("save_note", text))
