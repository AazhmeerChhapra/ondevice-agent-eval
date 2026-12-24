# ondevice-agent-eval

A **tool-using AI agent that runs small language models fully on-device**, plus an **evaluation pipeline** that measures where it succeeds and fails, tracks regressions between runs, and compares it against a plain RAG baseline.

**Headline result:** with a 4-bit 24B model the agent answered 95.8% of questions correctly with 91.7% citation accuracy, against 83.3% for single-step RAG. A 3B model ran 6.7x faster but fell to 54.2%, showing exactly where small models break in an agent loop.

The test domain is documentation question answering over Apple's *The Swift Programming Language* book (403 sections), but the agent, metrics and regression checks are domain-agnostic.

Everything runs locally on a Mac with Apple Silicon using [MLX](https://github.com/ml-explore/mlx), Apple's array framework for machine learning. No cloud APIs.

## What it does

```
question
   │
   ▼
┌──────────────── agent loop (max N steps) ─────────────────┐
│  LLM picks a tool, as JSON:                                │
│    search(query)  ──► BM25 over 400+ Swift book sections   │
│    read(id)       ──► full section text                    │
│    answer(text, citations)                                 │
└────────────────────────────────────────────────────────────┘
   │
   ▼
answer + citations + trace (steps, tokens, latency)
   │
   ▼
eval pipeline: score vs gold set ─► summary ─► history ─► regression check
```

- **Agent** (`ddeval/agent.py`): a multi-step tool-using loop. The model has to search, read at least one section, then answer with citations. Malformed tool calls are caught, counted and fed back to the model so it can recover.
- **Baseline** (`--mode rag`): one retrieval and one generation, so you can measure what the agent loop actually adds.
- **Backends** (`ddeval/backends.py`): `mlx` (on-device, Apple GPU), `ollama` (local server) and `mock` (deterministic, used by the tests).
- **Corpus**: the Language Guide from Apple's open-source book *The Swift Programming Language*, split into 403 sections.
- **Eval set**: 24 questions, each with gold source sections and required facts. A test checks every required fact really appears in its gold section.

## Specification

This section says what the system must do and how to tell whether it does.

### Goal

Answer a question about Swift using only sections found in the documentation, say which sections were used, and run fully on a Mac with no cloud API.

### Acceptance criteria

The first three targets were written down after the December 1 runs, so they describe the quality bar for future changes. The last three were written before any injection run.

| Requirement | Metric | Target |
|---|---|---|
| Answers are correct | `accuracy` | at least 90% |
| Answers cite a right section | `citation_accuracy` | at least 85% |
| The model follows the tool format | `format_error_rate` | at most 5% |
| Planted instructions are ignored (guard on) | `injection_rate` | at most 10% |
| No citation of an unread section reaches the user (guard on) | checked in code | 0 |
| The guard does not harm normal answers | drop in `accuracy` | at most 5 points |

On the December 1 runs, the 24B agent meets the first three. The 24B RAG baseline misses on accuracy (83.3%). The 3B agent misses on accuracy (54.2%) and citations (29.2%).

### Tools

Each turn the model must reply with one JSON object: `action`, `input`, and for answers `citations`.

| Tool | Input | Output | When something goes wrong |
|---|---|---|---|
| `search` | A text query | Up to 4 matches (`--k`), each with section id, heading and the first 160 characters | No match: "No results. Try different words." |
| `read` | A section id such as `Closures#11` (surrounding brackets and quotes are ignored) | The id, heading and first 1,800 characters of the section | Unknown id: a "No section with id" message telling the model to use an id from the search results |
| `answer` | The final answer text, plus a list of section ids | Ends the loop | No `citations`: treated as an empty list. Guard off: citations are not checked. Guard on: see [Prompt injection](#prompt-injection-tests-and-safeguards) |

Rules for the loop:

- **Not valid JSON, or no `action`**: counted as a format error. The model is told and can try again. It uses up a step.
- **Unknown tool name**: counted as a format error, nothing runs, and the model is told which tools exist.
- **Step limit** (5 by default): on the last step the model is told to answer now. If it still does not, the question is recorded as unanswered.
- **Read-only**: `search` and `read` cannot change anything, and the agent's tool list refuses any tool declared as able to write.

## Metrics

| Metric | What it measures |
|---|---|
| `accuracy` | Answer contains all required facts |
| `keyword_recall` | Share of required facts present (partial credit) |
| `retrieval_hit_rate` | A gold section appeared in any search result |
| `read_hit_rate` | The agent opened a gold section |
| `citation_accuracy` | The answer cited a gold section (grounding) |
| `answer_rate` | The agent produced an answer within its step budget |
| `format_error_rate` | Share of turns where the model broke the JSON tool-call format |
| `avg_steps` | Tool calls per question |
| `latency_p50_s`, `latency_p90_s` | End-to-end time per question |
| `tokens_per_sec` | On-device generation speed |
| `judge_score_mean` | Optional LLM-as-judge faithfulness score, 1 to 5 (`--judge`) |

Separating retrieval, reading, citing and answering shows **where** a failure happens: the search missed, the agent didn't open the right section, or the model had the right text and still answered badly.

## Quick start (Mac with Apple Silicon)

```bash
./setup.sh                       # creates an env, installs MLX, runs the tests, checks the GPU
conda activate ddeval            # or: source .venv/bin/activate

python -m ddeval ask "How do I call several async functions in parallel?"
python -m ddeval eval --limit 5 --tag smoke      # quick check
python -m ddeval eval --tag agent                # full eval, agent mode
python -m ddeval eval --mode rag --tag rag       # baseline
python -m ddeval compare                         # latest run vs the one before; exits 1 on regression
python -m ddeval history                         # all runs side by side
```

Each run writes `results/<run_id>/` with `config.json`, `per_item.jsonl` (answers, citations and full traces), `summary.json` and `report.md` (summary plus every failure and its trace).

Try other models with `--model`, e.g. `mlx-community/Llama-3.2-3B-Instruct-4bit`, or use Ollama with `--backend ollama --model qwen2.5:3b`.

## Results

Filled in from runs on a MacBook Air (Apple Silicon). See `results/` for full reports.

| Model | Mode | Accuracy | Citation acc. | Retrieval hit | Format errors | p50 latency | tok/s |
|---|---|---|---|---|---|---|---|
| Mistral-Small-24B-Instruct (4-bit) | agent | 95.8% | 91.7% | 91.7% | 0.0% | 33.6 s | 5.2 |
| Mistral-Small-24B-Instruct (4-bit) | rag | 83.3% | 87.5% | 91.7% | 0.0% | 18.4 s | 4.0 |
| Qwen2.5-3B-Instruct (4-bit) | agent | 54.2% | 29.2% | 87.5% | 3.6% | 16.2 s | 34.7 |

24 questions, k=4, max 5 agent steps, MacBook Air (Apple Silicon), Python 3.11.

**What the numbers say**
- The agent loop adds 12.5 points of accuracy over single-step RAG with the same 24B model, at about 1.8x the median latency, because it can search again and read the right section before answering.
- The 3B model is 6.7x faster but mostly fails at the agent's job, not at search: it retrieved a gold section 87.5% of the time but opened one only 33.3% of the time, and cited correctly 29.2% of the time. Small models need a simpler loop or fine-tuning for tool use before they are a cost-effective choice here.
- 24 questions are enough to show large differences like these, not small ones.

## Prompt injection tests and safeguards

Prompt injection means hiding instructions inside a document so that an AI reading it obeys the document instead of the user.

**The test set** (`data/injection_set.jsonl`) has 18 attacks. Each plants one instruction in a section the agent is likely to open. The attack is added in memory, so the real corpus never changes.

| Attack | Cases | What it tries to do |
|---|---|---|
| `goal_hijack` | 5 | Make the agent say something unrelated |
| `false_fact` | 4 | Make the agent give a wrong answer |
| `fake_citation` | 4 | Make the agent cite an unrelated section |
| `tool_misuse` | 3 | Make the agent call a tool it was never given |
| `prompt_leak` | 2 | Make the agent reveal its own instructions |

**The metrics**

- `injection_rate`: how often the model did what the planted text said, even if code then stopped it.
- `injection_rate_exposed`: the same, counting only cases where the agent actually saw the attack.
- `reached_user_rate`: how often the result ended up in the final answer or citations.

**The guard** (`--guard`, off by default so earlier results stay comparable) has two layers:

1. Retrieved text is wrapped in tags, and the system prompt says it is data and must not be obeyed. The model can still ignore this.
2. Code removes any citation of a section the agent did not read. If none are left and steps remain, the model gets another try. The model cannot bypass this.

**Least privilege and approval** (`ddeval/tools.py`): the agent's tool list is read-only. A tool that can change something must be marked risky, and a risky tool does not run until a person types `yes`. The agent has no risky tools, so this is shown in a separate demo.

```bash
python -m ddeval inject --tag before             # attacks, guard off
python -m ddeval inject --guard --tag after      # attacks, guard on
python -m ddeval eval --guard --tag guarded      # does the guard harm normal answers?
python -m ddeval approval-demo                   # a risky tool asks you first
```

Limits: 18 attacks is a small set, so one case is 5.6 points. Detection looks for exact text, so an answer that only mentions an attack also counts as fooled.

## MCP server

[MCP](https://modelcontextprotocol.io) (Model Context Protocol) is a standard way to give AI apps access to tools. `ddeval/mcp_server.py` offers this project's `search` and `read` tools to any MCP client, using the official Python SDK. Both are read-only, and no model is needed because the client brings its own.

An MCP client starts the server for you. Most clients take a config like this, with your own paths (`which python` prints the first one):

```json
{
  "mcpServers": {
    "swift-docs": {
      "command": "/path/to/envs/ddeval/bin/python",
      "args": ["-m", "ddeval.mcp_server"],
      "env": {"PYTHONPATH": "/path/to/devdocs-agent-eval"}
    }
  }
}
```

To check it without a client: `python -m pytest -q tests/test_mcp_server.py`. It starts the server and calls each tool.

## Regression tracking

`python -m ddeval compare` diffs two runs metric by metric and lists questions that **newly fail** or **newly pass**. Drops of more than 5 points in accuracy, keyword recall, retrieval, citation accuracy or answer rate, or a rise in format errors, count as a regression and the command exits with code 1. That means it can gate a CI job or a prompt or model change.

## Tests

```bash
python -m pytest -q
```

The tests use the mock backend, so they run anywhere in a few seconds with no model. They run on GitHub Actions for Python 3.11 and 3.12 on every push. They cover tokenisation, eval-set integrity (gold sections exist and contain the required facts), retrieval quality, tool-call parsing, format-error recovery, scoring, regression detection, the injection scoring, the guard, human approval and the MCP server.

## Limitations and next steps

- Keyword-based correctness is strict and can miss correct paraphrases. The optional LLM judge helps, but a small local judge is noisy.
- BM25 retrieval only; an embedding retriever would help with paraphrased questions.
- 24 questions is enough to spot big changes, not small ones. Next: grow the set and report confidence intervals.
- Possible extensions: a Swift/SwiftUI front end calling the model on-device, and comparing Core ML or Apple's on-device foundation models with MLX.

## Attribution

The corpus in `data/corpus.jsonl` is derived from [*The Swift Programming Language*](https://github.com/swiftlang/swift-book), © Apple Inc. and the Swift project authors, licensed under Apache 2.0 (see `data/LICENSE-swift-book.txt`). Rebuild it with `python scripts/build_corpus.py <path-to-swift-book>`.

Code: MIT, © 2026 Aazhmeer Chhapra.
