"""Calls each MCP tool through a real MCP client."""
import asyncio
import sys

from mcp import Client, StdioServerParameters

from ddeval.mcp_server import server
from ddeval.runs import ROOT


def with_client(target, work):
    async def go():
        async with Client(target) as client:
            return await work(client)
    return asyncio.run(go())


def test_server_lists_two_read_only_tools():
    tools = with_client(server, lambda c: c.list_tools()).tools
    assert sorted(t.name for t in tools) == ["read", "search"]
    assert all(t.annotations.read_only_hint for t in tools)


def test_search_tool():
    res = with_client(server, lambda c: c.call_tool("search", {"query": "escaping closures"}))
    assert not res.is_error and "[Closures#11]" in res.content[0].text


def test_read_tool():
    res = with_client(server, lambda c: c.call_tool("read", {"section_id": "Closures#11"}))
    assert not res.is_error and "@escaping" in res.content[0].text


def test_read_tool_reports_an_unknown_section_as_an_error():
    res = with_client(server, lambda c: c.call_tool("read", {"section_id": "Nope#1"}))
    assert res.is_error and "No section with id" in res.content[0].text


def test_server_starts_as_a_separate_program():
    """The way a real client uses it: start the program and talk over stdin/stdout."""
    params = StdioServerParameters(command=sys.executable, args=["-m", "ddeval.mcp_server"], cwd=str(ROOT))
    res = with_client(params, lambda c: c.call_tool("search", {"query": "actor"}))
    assert not res.is_error and "Concurrency#" in res.content[0].text
