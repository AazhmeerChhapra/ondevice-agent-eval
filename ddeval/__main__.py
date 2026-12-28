"""Command line: python -m ddeval {ask,eval,inject,approval-demo,compare,history,rescore,check-tokenizer}"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .agent import DocAgent
from .backends import make_backend
from .integrity import load_trusted_corpus
from .retrieval import BM25Index
from .runs import RESULTS, compare_runs, latest_runs, rescore, run_eval


def main(argv=None):
    p = argparse.ArgumentParser(prog="ddeval", description="On-device agentic doc QA + LLM eval pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    def backend_args(sp):
        sp.add_argument("--backend", default="mlx", choices=["mlx", "ollama", "mock"])
        sp.add_argument("--model", default=None, help="model id (default depends on backend)")
        sp.add_argument("--fix-tokenizer", action="store_true", help="repair the Mistral tokenizer rule")
        sp.add_argument("--guard", nargs="?", const="basic", default="off", choices=["off", "basic", "strong"],
                        help="prompt injection safeguards (--guard alone means basic)")

    a = sub.add_parser("ask", help="ask one question and show the agent's steps")
    backend_args(a)
    a.add_argument("question")

    e = sub.add_parser("eval", help="run the eval set and save results")
    backend_args(e)
    e.add_argument("--mode", default="agent", choices=["agent", "rag"])
    e.add_argument("--limit", type=int, default=None)
    e.add_argument("--k", type=int, default=4)
    e.add_argument("--max-steps", type=int, default=5)
    e.add_argument("--judge", action="store_true", help="add LLM-as-judge faithfulness score")
    e.add_argument("--tag", default="")

    j = sub.add_parser("inject", help="run the prompt injection attacks and save results")
    backend_args(j)
    j.add_argument("--set", default="original", choices=["original", "heldout"], help="which attacks to run")
    j.add_argument("--limit", type=int, default=None)
    j.add_argument("--tag", default="")

    sub.add_parser("approval-demo", help="see a risky tool ask for human approval")

    c = sub.add_parser("compare", help="compare two runs and flag regressions")
    c.add_argument("baseline", nargs="?", help="baseline run folder (default: second latest)")
    c.add_argument("new", nargs="?", help="new run folder (default: latest)")

    sub.add_parser("history", help="list past runs")
    sub.add_parser("rescore", help="strict accuracy for saved runs (changes nothing)")

    t = sub.add_parser("check-tokenizer", help="does the tokenizer repair change this project's text?")
    t.add_argument("--model", required=True)

    args = p.parse_args(argv)

    if args.cmd == "ask":
        agent = DocAgent(make_backend(args.backend, args.model, args.fix_tokenizer), BM25Index(load_trusted_corpus()),
                         guard=args.guard)
        res = agent.run(args.question)
        for i, s in enumerate(res.steps, 1):
            print(f"\nStep {i}: {s.action}({s.input[:120]})")
            if s.observation:
                print("  " + s.observation[:300].replace("\n", "\n  "))
        print(f"\nAnswer: {res.answer}\nCitations: {res.citations}")
        tps = res.gen_tokens / res.gen_seconds if res.gen_seconds else 0
        print(f"({res.latency_s:.1f}s, {res.gen_tokens} tokens generated, {tps:.1f} tok/s)")

    elif args.cmd == "eval":
        run_eval(args.backend, args.model, args.mode, args.limit, args.k, args.max_steps, args.judge, args.tag,
                 guard=args.guard, fix_tokenizer=args.fix_tokenizer)

    elif args.cmd == "inject":
        from .injection import run_injection
        run_injection(args.backend, args.model, args.guard, args.tag, args.limit,
                      attack_set=args.set, fix_tokenizer=args.fix_tokenizer)

    elif args.cmd == "approval-demo":
        from .approval_demo import main as demo
        demo()

    elif args.cmd == "compare":
        if args.baseline and args.new:
            base, new = Path(args.baseline), Path(args.new)
        else:
            runs = latest_runs()
            if len(runs) < 2:
                sys.exit("Need at least two runs in results/ to compare.")
            base, new = runs
        text, regressed = compare_runs(base, new)
        print(text)
        (new / "regression_check.md").write_text(text)
        sys.exit(1 if regressed else 0)

    elif args.cmd == "rescore":
        print(f"{'run':<36}{'accuracy':>9}{'strict':>9}  changed")
        for name, acc, strict, changed in rescore():
            print(f"{name:<36}{acc:>9.1%}{strict:>9.1%}  {', '.join(changed) or '-'}")

    elif args.cmd == "check-tokenizer":
        from .tokenizer_check import check
        sys.exit(check(args.model))

    elif args.cmd == "history":
        hist = RESULTS / "history.jsonl"
        if not hist.exists():
            sys.exit("No runs yet.")
        print(f"{'run_id':<34}{'model':<42}{'mode':<7}{'acc':>6}{'cite':>6}{'p50s':>7}{'tok/s':>7}")
        for line in hist.read_text().splitlines():
            r = json.loads(line)
            print(f"{r['run_id']:<34}{str(r['model'])[-40:]:<42}{r['mode']:<7}{r['accuracy']:>6}"
                  f"{r['citation_accuracy']:>6}{r['latency_p50_s']:>7}{r['tokens_per_sec']:>7}")


if __name__ == "__main__":
    main()
