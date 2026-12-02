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

## Regression tracking

`python -m ddeval compare` diffs two runs metric by metric and lists questions that **newly fail** or **newly pass**. Drops of more than 5 points in accuracy, keyword recall, retrieval, citation accuracy or answer rate, or a rise in format errors, count as a regression and the command exits with code 1. That means it can gate a CI job or a prompt or model change.

## Tests

```bash
python -m pytest -q
```

The tests use the mock backend, so they run anywhere in under a second. They cover tokenisation, eval-set integrity (gold sections exist and contain the required facts), retrieval quality, tool-call parsing, format-error recovery, scoring and regression detection.

## Limitations and next steps

- Keyword-based correctness is strict and can miss correct paraphrases. The optional LLM judge helps, but a small local judge is noisy.
- BM25 retrieval only; an embedding retriever would help with paraphrased questions.
- 24 questions is enough to spot big changes, not small ones. Next: grow the set and report confidence intervals.
- Possible extensions: a Swift/SwiftUI front end calling the model on-device, and comparing Core ML or Apple's on-device foundation models with MLX.

## Attribution

The corpus in `data/corpus.jsonl` is derived from [*The Swift Programming Language*](https://github.com/swiftlang/swift-book), © Apple Inc. and the Swift project authors, licensed under Apache 2.0 (see `data/LICENSE-swift-book.txt`). Rebuild it with `python scripts/build_corpus.py <path-to-swift-book>`.

Code: MIT, © 2026 Aazhmeer Chhapra.
