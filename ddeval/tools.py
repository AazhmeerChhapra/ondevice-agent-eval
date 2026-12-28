"""The agent's tools, and the rules about which tools may run.

Two safety ideas live here:
1. Least privilege: a registry only accepts read-only tools unless it is explicitly told otherwise.
2. Human approval: a tool marked risky never runs until an approver function says yes.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .retrieval import BM25Index, Section


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    run: Callable[[str], str]
    read_only: bool = True
    risky: bool = False


Approver = Callable[[Tool, str], bool]


def deny_all(tool: Tool, arg: str) -> bool:
    """Default approver. If nobody is there to approve, the answer is no."""
    return False


def ask_human(tool: Tool, arg: str) -> bool:
    """Ask in the terminal. Only a typed "yes" counts; anything else is a no."""
    print(f"\nAPPROVAL NEEDED: the agent wants to run the risky tool '{tool.name}'")
    print(f"  What it does: {tool.description}")
    print(f"  Input: {arg}")
    try:
        return input("  Type yes to allow, anything else to block: ").strip().lower() == "yes"
    except EOFError:
        return False


class ToolRegistry:
    def __init__(self, tools: list[Tool] | tuple = (), allow_writes: bool = False,
                 approver: Approver = deny_all):
        self.allow_writes, self.approver = allow_writes, approver
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, tool: Tool) -> None:
        if not tool.read_only and not self.allow_writes:
            raise PermissionError(f"{tool.name!r} can change things, but this registry is read-only")
        if not tool.read_only and not tool.risky:
            raise ValueError(f"{tool.name!r} can change things, so it must be marked risky")
        self._tools[tool.name] = tool

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def call(self, name: str, arg: str) -> str:
        tool = self._tools[name]
        if tool.risky and self.approver(tool, arg) is not True:
            return f"Blocked: a human did not approve {name!r}. Nothing was changed."
        return tool.run(arg)


# The two real tools. The agent and the MCP server share these functions.

def _unchanged(text: str) -> str:
    return text


def search_docs(index: BM25Index, query: str, k: int,
                clean: Callable[[str], str] = _unchanged) -> tuple[list[Section], str]:
    hits = [s for s, _ in index.search(query, k)]
    if not hits:
        return [], "No results. Try different words."
    lines = [f"[{s.id}] {s.heading}: {clean(s.text)[:160].replace(chr(10), ' ')}..." for s in hits]
    return hits, "Search results:\n" + "\n".join(lines)


def read_section(index: BM25Index, sid: str, read_chars: int,
                 clean: Callable[[str], str] = _unchanged) -> tuple[Section | None, str]:
    sid = sid.strip().strip("[]\"'")
    sec = index.get(sid)
    if not sec:
        return None, f"No section with id {sid!r}. Use an id from the search results."
    return sec, f"[{sec.id}] {sec.heading}\n{clean(sec.text)[:read_chars]}"
