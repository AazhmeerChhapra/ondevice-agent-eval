"""MCP server: lets any MCP client (an AI app or editor) use this project's search and read tools.

Run:  python -m ddeval.mcp_server
It talks over stdin/stdout, so the client starts it for you. No model is needed: the client brings
its own. Both tools are read-only.
"""
from __future__ import annotations

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

from .retrieval import BM25Index, load_corpus
from .runs import DATA
from .tools import read_section, search_docs

READ_ONLY = ToolAnnotations(read_only_hint=True, open_world_hint=False)
index = BM25Index(load_corpus(DATA / "corpus.jsonl"))
server = MCPServer("swift-docs")


@server.tool(annotations=READ_ONLY)
def search(query: str) -> str:
    """Search the Swift documentation. Returns up to 4 section ids, headings and short snippets."""
    return search_docs(index, query, k=4)[1]


@server.tool(annotations=READ_ONLY)
def read(section_id: str) -> str:
    """Read one section, using an id from the search results such as "Closures#11"."""
    section, text = read_section(index, section_id, read_chars=1800)
    if section is None:
        raise ToolError(text)
    return text


if __name__ == "__main__":
    server.run()
