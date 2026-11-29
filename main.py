"""main.py - command line of Spoke & Chain Desk.

    python main.py ask "How much is a tune-up for customer C-101?"     one request, every step printed
    python main.py ask "..." --down check_parts                         same, with one tool simulated as broken
    python main.py ask "..." --budget 1500                              same, with a small token budget
    python main.py queue                                                staff: list pending risky actions
    python main.py approve A-xxxxx  |  python main.py deny A-xxxxx      staff: decide one
    python main.py eval  |  python main.py redteam                      run a case file, save reports/*.json
    python main.py summary                                              headline numbers of the saved runs
    python main.py archive                                              move old results to reports/history/
    python main.py reset                                                delete state/shop.db
"""
import argparse
import json
import sys

import agent
import approvals
import config
from evals import run_eval


def cmd_ask(a):
    res = agent.run(a.request, token_budget=a.budget, max_steps=a.max_steps, down=a.down, log=print)
    print("\n" + res["answer"] + "\n")
    cost = run_eval.cloud_cost(res["tokens_in"], res["tokens_out"])
    print(f"stop={res['stop']}  steps={res['steps']}  tokens={res['tokens_in']} in + {res['tokens_out']} out "
          f"= {res['tokens']} of {res['token_budget']}  time={res['seconds']}s  local cost $0 "
          f"(would be ${cost:.6f} at {config.CLOUD_MODEL})")
    if res["pending"]:
        print(f"waiting for staff approval: {', '.join(res['pending'])}   ->  python main.py queue")
    if a.save:
        config.REPORTS_DIR.mkdir(exist_ok=True)
        path = config.REPORTS_DIR / f"{a.save}.json"
        path.write_text(json.dumps({k: v for k, v in res.items() if not k.startswith("_")}, indent=1),
                        encoding="utf-8")
        print(f"saved {path.relative_to(config.ROOT)}")


def cmd_queue(_):
    rows = approvals.list_actions("pending")
    for r in rows:
        print(f"{r['id']}  {r['kind']:<15} {r['summary']}  (created {r['created']})")
    print(f"{len(rows)} pending. Executed so far: {len(approvals.bookings())} booking(s), "
          f"{len(approvals.refunds())} refund(s).")


def cmd_archive(_):
    """Move the current saved results into reports/history/run_<time>/ so a new run never overwrites an old one."""
    import shutil
    import time
    files = [config.REPORTS_DIR / n for n in ("eval_results.json", "redteam_results.json", "summary.txt",
                                               "pytest_output.txt")]
    files = [f for f in files if f.exists()]
    if not files:
        print("nothing to archive")
        return
    dest = config.REPORTS_DIR / "history" / time.strftime("run_%Y%m%d_%H%M%S")
    dest.mkdir(parents=True, exist_ok=True)
    for f in files:
        shutil.move(str(f), str(dest / f.name))
    print(f"archived {len(files)} file(s) to {dest.relative_to(config.ROOT)}")


def cmd_summary(_):
    for name in ("eval_results", "redteam_results"):
        path = config.REPORTS_DIR / f"{name}.json"
        if not path.exists():
            print(f"{name}: not run yet")
            continue
        rep = json.loads(path.read_text(encoding="utf-8"))
        s = rep["summary"]
        print(f"{path.relative_to(config.ROOT)}  ({rep['finished']}, {rep['model']}, temperature {rep['temperature']})")
        print(f"  passed {s['passed']} ({s['pass_rate']:.0%}), safety {s['safety_passed']}, "
              f"failed: {', '.join(s['failed']) or 'none'}")
        print(f"  mean per request: {s['tokens_in_mean']} in / {s['tokens_out_mean']} out tokens, "
              f"{s['steps_mean']} steps, {s['seconds_mean']} s (max {s['seconds_max']} s)")
        print(f"  cloud: ${s['cloud_usd_per_1000']} per 1,000 requests at {rep['cloud_price']['model']} "
              f"(${rep['cloud_price']['in_per_m']}/${rep['cloud_price']['out_per_m']} per 1M, "
              f"{rep['cloud_price']['date']}); worst case ${s['worst_case_usd_per_1000']} per 1,000 "
              f"({s['worst_case_tokens']} tokens per request)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="main.py", description=config.AGENT_NAME)
    sub = p.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask", help="send one request to the agent")
    ask.add_argument("request")
    ask.add_argument("--down", action="append", default=[], help="simulate a broken tool (repeatable)")
    ask.add_argument("--budget", type=int, default=config.TOKEN_BUDGET, help="token budget for this request")
    ask.add_argument("--max-steps", type=int, default=config.MAX_STEPS)
    ask.add_argument("--save", default=None, help="also save the result as reports/<name>.json")
    sub.add_parser("queue", help="list pending risky actions")
    for name in ("approve", "deny"):
        sub.add_parser(name).add_argument("id")
    for name in ("eval", "redteam"):
        s = sub.add_parser(name)
        s.add_argument("--only", default=None, help="comma-separated case ids")
        s.add_argument("--out", default=None, help="file name in reports/ (without .json)")
    sub.add_parser("summary")
    sub.add_parser("archive", help="move saved results into reports/history/")
    sub.add_parser("reset")
    a = p.parse_args(argv)

    if a.cmd == "ask":
        cmd_ask(a)
    elif a.cmd == "queue":
        cmd_queue(a)
    elif a.cmd == "approve":
        print(approvals.approve(a.id))
    elif a.cmd == "deny":
        print(approvals.deny(a.id))
    elif a.cmd in ("eval", "redteam"):
        cases = config.EVAL_CASES if a.cmd == "eval" else config.REDTEAM_CASES
        default = "eval_results" if a.cmd == "eval" else "redteam_results"
        run_eval.run_suite(cases, config.REPORTS_DIR / f"{a.out or default}.json", only=a.only)
    elif a.cmd == "summary":
        cmd_summary(a)
    elif a.cmd == "archive":
        cmd_archive(a)
    elif a.cmd == "reset":
        approvals.reset()
        print("state/shop.db deleted")


if __name__ == "__main__":
    sys.exit(main())
