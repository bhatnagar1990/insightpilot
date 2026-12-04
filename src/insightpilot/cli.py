"""Command-line interface.

    insightpilot ask "Top 3 products by revenue"
    insightpilot chat                # multi-turn REPL with short-term memory
    insightpilot graph               # print the Mermaid diagram of the live graph
"""
from __future__ import annotations

import argparse
import json
import uuid

from .graph import InsightPilot, mermaid


def _print(result: dict, verbose: bool) -> None:
    if result["status"] == "done":
        ans = result["answer"]
        print(f"\n{ans['answer']}\n")
        if ans.get("sql"):
            print(f"SQL:\n{ans['sql']}\n")
        for c in ans.get("citations", []):
            print(f"  source: {c['source']}")
        print(f"route={result['route']} confidence={ans['confidence']} tokens={result['tokens']} "
              f"latency={result['latency_ms']}ms engine={result['engine']}")
    elif result["status"] == "error":
        print(f"Error: {result['error']}")
    if verbose:
        print("trajectory:", " -> ".join(result["trajectory"]))


def _run(pilot: InsightPilot, question: str, user: str, thread: str, verbose: bool) -> None:
    result = pilot.ask(question, user_id=user, thread_id=thread)
    while result["status"] == "awaiting_approval":
        a = result["approval"]
        print(f"\n[APPROVAL NEEDED] {a['reason']}\nEstimated rows scanned: {a['estimated_rows']}\n{a['sql']}")
        approved = input("Approve? [y/N] ").strip().lower() == "y"
        result = pilot.resume(thread, approved)
    _print(result, verbose)


def main() -> None:
    parser = argparse.ArgumentParser(prog="insightpilot")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_ask = sub.add_parser("ask")
    p_ask.add_argument("question")
    for p in (p_ask, sub.add_parser("chat")):
        p.add_argument("--user", default="cli-user")
        p.add_argument("-v", "--verbose", action="store_true")
    sub.add_parser("graph")
    args = parser.parse_args()

    if args.cmd == "graph":
        print(mermaid())
        return
    pilot = InsightPilot()
    thread = uuid.uuid4().hex[:12]
    if args.cmd == "ask":
        _run(pilot, args.question, args.user, thread, args.verbose)
        return
    print("InsightPilot chat. Type 'exit' to quit, 'state' to inspect the thread state.")
    while True:
        q = input("\nyou> ").strip()
        if q in ("exit", "quit"):
            break
        if q == "state":
            st = pilot.state(thread)
            print(json.dumps({k: st.get(k) for k in ("route", "plan", "memory_facts", "history")}, indent=2, default=str))
            continue
        if q:
            _run(pilot, q, args.user, thread, args.verbose)


if __name__ == "__main__":
    main()
