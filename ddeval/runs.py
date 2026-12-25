"""Running evals, saving results, comparing runs for regressions and writing reports."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from pathlib import Path

from .agent import DocAgent, RAGBaseline
from .backends import make_backend
from .guard import normalise_guard
from .metrics import judge, score_item, strict_correct, summarise
from .integrity import load_trusted_corpus
from .retrieval import BM25Index

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Metrics where a drop is a regression, and the drop that counts as one.
WATCHED = {
    "accuracy": 0.05, "keyword_recall": 0.05, "retrieval_hit_rate": 0.05,
    "citation_accuracy": 0.05, "answer_rate": 0.05,
}
# Metrics where a rise is a regression.
WATCHED_UP = {"format_error_rate": 0.05}


def load_items(path: Path | None = None, limit: int | None = None) -> list[dict]:
    with open(path or DATA / "eval_set.jsonl") as fh:
        items = [json.loads(l) for l in fh if l.strip()]
    return items[:limit] if limit else items


def run_eval(backend_kind: str, model: str | None, mode: str = "agent", limit: int | None = None,
             k: int = 4, max_steps: int = 5, use_judge: bool = False, tag: str = "",
             results_dir: Path = RESULTS, verbose: bool = True, guard: bool | str = False,
             fix_tokenizer: bool = False) -> Path:
    guard = normalise_guard(guard)
    if guard != "off" and mode != "agent":
        raise ValueError("The guard only applies to agent mode")
    index = BM25Index(load_trusted_corpus())
    backend = make_backend(backend_kind, model, fix_tokenizer)
    runner = DocAgent(backend, index, k=k, max_steps=max_steps, guard=guard) if mode == "agent" else RAGBaseline(backend, index, k=k)
    items = load_items(limit=limit)

    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{tag}" if tag else "")
    out = results_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    config = {
        "run_id": run_id, "backend": backend_kind, "model": getattr(backend, "model_name", model),
        "mode": mode, "k": k, "max_steps": max_steps, "judge": use_judge, "guard": guard, "tokenizer_fix": fix_tokenizer,
        "n_items": len(items),
        "machine": f"{platform.system()} {platform.machine()}", "python": platform.python_version(),
    }
    (out / "config.json").write_text(json.dumps(config, indent=2))

    rows, t0 = [], time.perf_counter()
    with open(out / "per_item.jsonl", "w") as fh:
        for i, item in enumerate(items, 1):
            res = runner.run(item["question"])
            row = score_item(item, res)
            if use_judge:
                row.update(judge(backend, item, row, index))
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            if verbose:
                mark = "OK " if row["correct"] else "MISS"
                print(f"[{i:>2}/{len(items)}] {mark} {row['latency_s']:>6.1f}s  {item['question'][:70]}")

    summary = summarise(rows) | {"wall_time_s": round(time.perf_counter() - t0, 1)}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    with open(results_dir / "history.jsonl", "a") as fh:
        fh.write(json.dumps({**config, **summary}) + "\n")
    (out / "report.md").write_text(render_report(config, summary, rows))
    if verbose:
        print("\n" + format_summary(summary))
        print(f"\nSaved to {out}")
    return out


def load_run(path: Path) -> tuple[dict, dict, list[dict]]:
    cfg = json.loads((path / "config.json").read_text())
    summ = json.loads((path / "summary.json").read_text())
    rows = [json.loads(l) for l in (path / "per_item.jsonl").read_text().splitlines() if l.strip()]
    return cfg, summ, rows


def compare_runs(base: Path, new: Path) -> tuple[str, bool]:
    """Return a markdown diff of two runs and whether the new run regressed."""
    bcfg, bsum, brows = load_run(base)
    ncfg, nsum, nrows = load_run(new)
    lines = [f"# Regression check: `{ncfg['run_id']}` vs baseline `{bcfg['run_id']}`", "",
             "| Metric | Baseline | New | Change | |", "|---|---|---|---|---|"]
    regressed = False
    for key in sorted(set(bsum) & set(nsum)):
        b, n = bsum[key], nsum[key]
        if not isinstance(b, (int, float)) or key in ("n", "wall_time_s"):
            continue
        delta = n - b
        flag = ""
        if key in WATCHED and delta < -WATCHED[key]:
            flag, regressed = "REGRESSION", True
        elif key in WATCHED_UP and delta > WATCHED_UP[key]:
            flag, regressed = "REGRESSION", True
        lines.append(f"| {key} | {b} | {n} | {delta:+.3f} | {flag} |")
    bmap = {r["id"]: r for r in brows}
    flipped = [r for r in nrows if r["id"] in bmap and bmap[r["id"]]["correct"] and not r["correct"]]
    fixed = [r for r in nrows if r["id"] in bmap and not bmap[r["id"]]["correct"] and r["correct"]]
    lines += ["", f"**Newly failing items: {len(flipped)}**"]
    lines += [f"- {r['id']}: {r['question']}" for r in flipped]
    lines += ["", f"**Newly passing items: {len(fixed)}**"]
    lines += [f"- {r['id']}: {r['question']}" for r in fixed]
    lines += ["", "Result: " + ("REGRESSION DETECTED" if regressed else "no regression")]
    return "\n".join(lines), regressed


def format_summary(s: dict) -> str:
    keys = ["n", "accuracy", "accuracy_strict", "keyword_recall", "retrieval_hit_rate", "read_hit_rate", "citation_accuracy",
            "answer_rate", "format_error_rate", "avg_steps", "latency_p50_s", "latency_p90_s",
            "tokens_per_sec", "judge_score_mean", "wall_time_s"]
    return "\n".join(f"{k:<26}{s[k]}" for k in keys if k in s)


def render_report(cfg: dict, summ: dict, rows: list[dict]) -> str:
    out = [f"# Eval report: {cfg['run_id']}", "",
           f"Model `{cfg['model']}` via **{cfg['backend']}**, mode **{cfg['mode']}**, "
           f"on {cfg['machine']}, {cfg['n_items']} questions.", "", "## Summary", "", "```",
           format_summary(summ), "```", "", "## Failures", ""]
    fails = [r for r in rows if not r["correct"]]
    if not fails:
        out.append("None.")
    for r in fails:
        trace = " -> ".join(f"{t['action']}({t['input'][:40]})" for t in r["trace"])
        out += [f"### {r['id']}: {r['question']}",
                f"- Answer: {r['answer'][:300] or '(none)'}",
                f"- Citations: {r['citations']} | retrieval hit: {r['retrieval_hit']} | read hit: {r['read_hit']}",
                f"- Trace: {trace}", ""]
    return "\n".join(out)


def latest_runs(results_dir: Path = RESULTS, n: int = 2) -> list[Path]:
    runs = sorted(p for p in results_dir.iterdir() if (p / "summary.json").exists())
    return runs[-n:]


def rescore(results_dir: Path = RESULTS) -> list[tuple[str, float, float, list[str]]]:
    """Strict accuracy for every saved normal run. Reads the saved answers and changes no files."""
    out = []
    for path in sorted(p.parent for p in results_dir.glob("*/summary.json")):
        _, _, rows = load_run(path)
        changed = [r["id"] for r in rows if r["correct"] and not strict_correct(r["id"], r["answer"], True)]
        n_ok = sum(r["correct"] for r in rows)
        out.append((path.name, n_ok / len(rows), (n_ok - len(changed)) / len(rows), changed))
    return out
