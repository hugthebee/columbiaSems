"""
COMS 4701 Coding 5: OPTIONAL. Watch your agent work with a real model.

Nothing here is graded, and you do not need it to finish the assignment.
It uses your own Anthropic API key and costs real money: about 1 cent per
ReAct run and a fraction of a cent per greedy run.

Set up (once):

    pip install anthropic
    echo "ANTHROPIC_API_KEY=your-own-key" > .env

Run:

    python run_live.py                        # task dev_01, ReAct
    python run_live.py --task dev_31          # any task from tasks/dev_tasks.json
    python run_live.py --policy greedy
    python run_live.py --fault-rate 0.3       # make some tool calls fail
    python run_live.py --task dev_31 --trials 5   # the same task 5 times
    python run_live.py --list                 # show the task names
    python run_live.py --all                  # all 35 tasks, with a summary
    python run_live.py --all --kind complete  # one kind: complete, ask or multi

    # several trials, saved in the same format as data/runs.json:
    python run_live.py --all --policy greedy --trials 3 --save results/mine.json
    python -m tests.compare results/base.json results/mine.json

A full --all run costs about 10 cents with greedy and 40 cents with ReAct,
for each trial.

Never commit or submit your .env file.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRICE_IN, PRICE_OUT = 1.0, 5.0  # dollars per million tokens, Claude Haiku 4.5


def load_dotenv() -> None:
    path = HERE / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def run_one(
    task: dict, policy: str, fault_rate: float, verbose: bool, trial: int = 0, record: list | None = None
) -> tuple[bool, float, list[str]]:
    """Run one task. Returns (passed, cost in dollars, problems)."""
    import anthropic

    from agent import loop
    from harness.faults import FaultInjector
    from harness.retail_env import RetailEnv
    from harness.trace_schema import TraceError, validate_trace

    env = RetailEnv()
    injector = FaultInjector(rate=fault_rate, seed=trial, task_id=task["task_id"])
    result = loop.run(task, policy=policy, env=env, client=anthropic.Anthropic(), injector=injector)

    if verbose:
        for step in result["trace"]:
            if step["action"] == "tool_call":
                print(f"[{step['step']:2d}] thought: {step['thought']}")
                print(f"     tool:    {step['tool']}({json.dumps(step['args'])})")
                print(f"     result:  {step['result_summary'][:400]}")
            elif step["action"] == "user_message":
                if step["thought"]:
                    print(f"[{step['step']:2d}] agent:    {step['thought']}")
                    print(f"     customer: {step['result_summary']}")
                else:
                    print(f"[{step['step']:2d}] customer: {step['result_summary']}")
            else:
                print(f"[{step['step']:2d}] answer:   {step['result_summary']}")
        if fault_rate:
            print("\nEvery try of every tool, in order. A fault is something run_live.py did")
            print("on purpose (--fault-rate). It is not a bug in your tools.")
            for entry in injector.log:
                line = f"    {entry['tool']}"
                if entry["outcome"] == "timeout":
                    line += "   <-- FAULT timeout: the tool did not run"
                elif entry["outcome"] == "empty":
                    line += "   <-- FAULT empty: the tool ran, but an empty value came back"
                elif entry["outcome"] == "stale":
                    changed = "; ".join(entry.get("changed") or ["(nothing could be altered)"])
                    line += f"   <-- FAULT stale: a wrong value came back: {changed}"
                print(line)

    problems = env.goal_diff(task["goal"])
    if record is not None:
        counts = injector.summary()
        record.append(
            {
                "task_id": task["task_id"],
                "kind": task["kind"],
                "policy": policy,
                "fault_rate": fault_rate,
                "prompt": "mine",
                "trial": trial,
                "passed": not problems,
                "faults": {mode: counts[mode] for mode in ("timeout", "empty", "stale")},
                "trace": result["trace"],
            }
        )
    try:
        validate_trace(result)
    except TraceError as exc:
        problems.append(f"the trace is not valid: {exc}")
    trace = result["trace"]
    tokens_in = sum(s["input_tokens"] + s["cache_write_tokens"] * 1.25 + s["cache_read_tokens"] * 0.1 for s in trace)
    tokens_out = sum(s["output_tokens"] for s in trace)
    return not problems, (tokens_in * PRICE_IN + tokens_out * PRICE_OUT) / 1e6, problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Run your agent with a real model (optional).")
    parser.add_argument("--task", default="dev_01", help="start of a task id, for example dev_31")
    parser.add_argument("--policy", choices=("greedy", "react"), default="react")
    parser.add_argument("--fault-rate", type=float, default=0.0)
    parser.add_argument("--all", action="store_true", help="run every task and print a summary")
    parser.add_argument("--kind", choices=("complete", "ask", "multi"), help="with --all: only this kind")
    parser.add_argument("--trials", type=int, default=1, help="runs per task (with --task: repeat that task)")
    parser.add_argument("--save", help="with --all: save the runs to this file, for tests.compare")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    tasks = json.loads((HERE / "tasks" / "dev_tasks.json").read_text(encoding="utf-8"))
    if args.list:
        for task in tasks:
            print(f"{task['task_id']:44s} {task['kind']:9s} {task['note']}")
        return 0
    if args.all:
        chosen = [t for t in tasks if args.kind in (None, t["kind"])]
    else:
        chosen = [t for t in tasks if t["task_id"].startswith(args.task)][:1]
        if not chosen:
            print(f"No task starts with {args.task!r}. Try --list.", file=sys.stderr)
            return 2

    load_dotenv()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("No API key found. Put ANTHROPIC_API_KEY=... in a file named .env in this folder.", file=sys.stderr)
        return 2
    try:
        import anthropic  # noqa: F401
    except ImportError:
        print("The anthropic package is missing. Run: pip install anthropic", file=sys.stderr)
        return 2

    if not args.all and args.trials == 1:
        task = chosen[0]
        print(f"Task: {task['task_id']}  ({args.policy})")
        print(f"      {task['note']}\n")
        passed, cost, problems = run_one(task, args.policy, args.fault_rate, verbose=True)
        print(f"\n{'PASS' if passed else 'FAIL'}: the store {'matches' if passed else 'does not match'} the goal.")
        for problem in problems:
            print(f"  - {problem}")
        print(f"Cost of this run: about ${cost:.4f}")
        return 0

    print(f"{len(chosen)} tasks x {args.trials} trial(s), policy {args.policy}, fault rate {args.fault_rate}\n")
    score: dict[str, list[int]] = {}
    total_cost = 0.0
    saved: list[dict] = []
    for trial in range(args.trials):
        for task in chosen:
            try:
                passed, cost, problems = run_one(task, args.policy, args.fault_rate, False, trial, saved)
            except Exception as exc:  # noqa: BLE001 - keep going, report at the end
                passed, cost, problems = False, 0.0, [f"the run raised {type(exc).__name__}: {exc}"]
            total_cost += cost
            score.setdefault(task["kind"], []).append(int(passed))
            label = f"{task['task_id']}" + (f" (trial {trial})" if args.trials > 1 else "")
            print(f"{'PASS' if passed else 'FAIL'}  {label}" + (f"   {problems[0]}" if problems else ""), flush=True)
    if args.save:
        path = Path(args.save)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(saved, indent=0) + "\n", encoding="utf-8")
        print(f"\nSaved {len(saved)} runs to {path}")
    print()
    for kind in ("complete", "ask", "multi"):
        if kind in score:
            print(f"{kind:9s} {sum(score[kind]):2d} / {len(score[kind])}")
    everything = [x for xs in score.values() for x in xs]
    print(f"{'all':9s} {sum(everything):2d} / {len(everything)}")
    print(f"Cost: about ${total_cost:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
