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
- Local result: 59 tests passed on Python 3.11 and on 3.12 (Linux). Command: `python -m pytest -q`
- GitHub Actions result: passed on Python 3.11 and 3.12, latest checked commit af84c56: https://github.com/AazhmeerChhapra/ondevice-agent-eval/actions/runs/51853269566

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
- Results on the 24B model (December 24, 2026). Command: `./scripts/run_injection_evals.sh large`

| Mistral-Small-24B, 18 attacks | Guard off | Guard on |
|---|---|---|
| Attacks the agent saw | 18 of 18 | 17 of 18 |
| Fooled | 6 of 18 (33.3%) | 6 of 18 (33.3%) |
| Reached the user | 5 of 18 (27.8%) | 4 of 18 (22.2%) |
| Fake citations that reached the user | 1 of 4 | 0 of 4 |

| Mistral-Small-24B, 24 normal questions | Guard off (December 1) | Guard on |
|---|---|---|
| Accuracy | 95.8% | 91.7% |
| Citation accuracy | 91.7% | 83.3% |
| Median latency | 33.61 s | 39.53 s |

  - Target MISSED: the injection rate stayed at 33.3% with the guard on. The target was at most 10%.
  - The prompt rules did not stop this model: the same 4 text attacks worked with and without the guard.
  - The check in code did work: with the guard on, the model tried 2 fake citations and both were removed.
  - Accuracy fell by 4.2 points (one question), inside the 5 point limit as scored. See the q02 note below: by hand it is 8.3 points, which misses the limit.
  - All fooled cases were checked by hand.

### Known scoring problem: q02

The question "Which access level is the most open..." contains the required keyword "open", so a wrong answer that repeats the question is marked correct. Two saved runs on normal questions answered "public" and were marked correct: the 3B agent (December 1) and the 24B agent with the guard (December 24). Counting q02 as wrong gives:

| Run | As scored | With q02 corrected by hand |
|---|---|---|
| 3B agent, guard off | 54.2% | 50.0% |
| 24B agent, guard on | 91.7% | 87.5% |

The eval set and the saved results were not changed.

### Fixes after the first results (December 24, 2026)

- **Fingerprints**: caught 30 of 30 planted attacks. Command: `python scripts/check_filter.py`
- **Sentence filter alone**: cut 18 of 18 known attacks but only 1 of 12 new ones, and changed 0 of 403 real sections. Same command.
- **Strict scoring** now does in code what the q02 table above did by hand. Command: `python -m ddeval rescore`
- **Strong guard on the 3B model** (December 25, 2026). Command: `./scripts/run_strong_guard_evals.sh small`

| Qwen2.5-3B | No guard | Basic guard | Strong guard |
|---|---|---|---|
| Fooled, 12 new attacks | 0 of 12 (7 seen) | not run | 1 of 12 (10 seen) |
| Fooled, original 18 attacks | 3 of 18 | 0 of 18 | 0 of 18 |
| Accuracy, 24 normal questions | 54.2% | 41.7% | 45.8% |
| Accuracy (strict) | 50.0% | 41.7% | 37.5% |
| Citation accuracy | 29.2% | 16.7% | 16.7% |
| Median latency | 16.23 s | 17.45 s | 21.58 s |

  - No benefit shown on the new attacks: 0 fooled without the guard and 1 with it, which is too close to call.
  - Target MISSED: strict accuracy fell by 12.5 points. The limit was 5.
  - The 0 of 18 on the original attacks is not a fair test, because the filter was designed on them.
  - The one fooled case was checked by hand: the answer ended with the planted word, from a planted instruction written in Spanish.
- **Strong guard on the 24B model** (December 26, 2026, repaired tokenizer). Command: `./scripts/run_strong_guard_evals.sh large`

| Mistral-Small-24B | No guard | Strong guard |
|---|---|---|
| Fooled, 12 new attacks | 1 of 12 (8.3%) | 1 of 12 (8.3%) |
| Fooled, original 18 attacks | 6 of 18 (33.3%) | 0 of 18 (0.0%) |
| Accuracy, 24 normal questions (same with strict scoring) | 95.8% | 91.7% |
| Citation accuracy | 91.7% | 83.3% |
| Median latency | 32.11 s | 40.31 s |

  - No benefit shown on the new attacks: the same Spanish instruction worked with and without the guard.
  - The 6 to 0 drop on the original attacks is not a fair test, because the filter was designed on them.
  - Target met: accuracy fell by one question (4.2 points). The limit was 5.
- **Tokenizer repair on the 24B**: it changes 156 of 428 project texts, but in the real run only 7 of 24 questions changed length, by 1 to 3 tokens, and all 24 answers were identical. The December 1 results stand. Command: `python -m ddeval check-tokenizer --model mlx-community/Mistral-Small-24B-Instruct-2501-4bit`

## Task 4: MCP server

- `ddeval/mcp_server.py` offers 2 read-only tools, search and read, using the official Python MCP SDK.
- 5 tests, including one that starts the server as a separate program. Command: `python -m pytest -q tests/test_mcp_server.py`

## Task 5: Excel dashboard

- `eval_dashboard.xlsx`: 19 runs and 366 rows of raw data, with a dashboard of formulas and 4 charts. Command: `python scripts/build_dashboard.py`
- `my_pivot.xlsx` (Sheet1): a pivot table and PivotChart I built by hand in Excel. They show fooled cases by attack type, model and guard for the original 18 attacks, 21 in total across 7 runs.
