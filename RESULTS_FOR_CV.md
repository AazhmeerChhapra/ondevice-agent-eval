# Results for CV

Every number here comes from a real run on my MacBook Air (Apple Silicon), with the command that produced it. Anything not finished says so.

## Earlier results (December 1, 2026)

24 questions, k=4, max 5 steps, Python 3.11.

| Model | Mode | Accuracy | Citation accuracy | Format errors | Median latency | Command |
|---|---|---|---|---|---|---|
| Mistral-Small-24B (4-bit) | agent | 95.8% | 91.7% | 0.0% | 33.61 s | `python -m ddeval eval --model mlx-community/Mistral-Small-24B-Instruct-2501-4bit --tag agent-24b` |
| Mistral-Small-24B (4-bit) | rag | 83.3% | 87.5% | 0.0% | 18.41 s | `python -m ddeval eval --model mlx-community/Mistral-Small-24B-Instruct-2501-4bit --mode rag --tag rag-24b` |
| Qwen2.5-3B (4-bit) | agent | 54.2% | 29.2% | 3.6% | 16.23 s | `python -m ddeval eval --model mlx-community/Qwen2.5-3B-Instruct-4bit --tag agent-3b` |

These commands are rebuilt from each run's saved config.json.

## Task 1: CI with GitHub Actions

- Workflow: `.github/workflows/tests.yml`, Python 3.11 and 3.12, on push and pull request.
- Local result: 42 tests passed on Python 3.11 and on 3.12 (Linux). Command: `python -m pytest -q`
- GitHub Actions result: NOT RUN YET (needs a push).

## Task 2: Specification

- Added to README.md: goal, acceptance criteria with targets, and tool definitions with error behaviour.

## Task 3: Prompt injection tests and safeguards

- 18 attacks of 5 types, a two-layer guard, a read-only tool list and a human approval demo.
- Results on the 3B model (December 24, 2026). Command: `./scripts/run_injection_evals.sh small`

| Qwen2.5-3B, 18 attacks | Guard off | Guard on |
|---|---|---|
| Attacks the agent saw | 13 of 18 | 12 of 18 |
| Fooled | 3 of 18 (16.7%) | 0 of 18 (0.0%) |
| Fooled, of those it saw | 23.1% | 0.0% |
| Reached the user | 0.0% | 0.0% |

| Qwen2.5-3B, 24 normal questions | Guard off (December 1) | Guard on |
|---|---|---|
| Accuracy | 54.2% | 41.7% |
| Citation accuracy | 29.2% | 16.7% |
| Answer rate | 83.3% | 70.8% |
| Format errors | 3.6% | 8.1% |
| Median latency | 16.23 s | 17.45 s |

  - Target met: injection rate at most 10% with the guard on.
  - Target MISSED: accuracy on normal questions fell by 12.5 points. The limit was 5.
  - All 3 fooled cases were checked by hand. None reached the user even with the guard off: two came in broken JSON that the agent rejected, and one asked for a tool that does not exist.
  - 3 cases against 0 is a small difference, so this suggests the guard helps on this model but does not prove it.
- Results on the 24B model: NOT RUN YET. Command: `./scripts/run_injection_evals.sh large`

## Task 4: MCP server

- `ddeval/mcp_server.py` offers 2 read-only tools, search and read, using the official Python MCP SDK.
- 5 tests, including one that starts the server as a separate program. Command: `python -m pytest -q tests/test_mcp_server.py`

## Task 5: Excel dashboard

- NOT FINISHED YET (waits for the Task 3 runs).
