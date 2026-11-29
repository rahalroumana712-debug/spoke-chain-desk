# Spoke & Chain Desk

A local AI agent for the front counter of a small (invented) bike repair shop. It answers price, parts, hours and policy questions from the shop's own data with a citation, builds exact repair quotes, finds free repair slots, and prepares bookings and refunds that **wait for a staff member's approval** before anything happens.

**Author:** Rahal Rouamana · **Course:** COMP 2319 Introduction to Artificial Intelligence, Fall 2026 · Comprehensive Project

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com) running locally, with the model:

```bash
ollama pull qwen2.5:7b
```

That is the only model. Retrieval is BM25 keyword search in plain Python, so no embedding model is needed. The agent talks to Ollama through the standard library (`urllib`). The only package is `pytest`, for the offline tests.

## Tested on

| | |
|---|---|
| Model | qwen2.5:7b through Ollama 0.34.4 |
| Temperature / seed | 0 / 42 (`config.py`) |
| Operating system | Windows 11 (build 26200) |
| Hardware | AMD Ryzen 7 5700U with Radeon Graphics (CPU only, no separate GPU), 16 GB RAM |
| Python | 3.14.7 |

## Install

macOS / Linux:

```bash
git clone https://github.com/rahalroumana712-debug/spoke-chain-desk.git spoke-chain-desk
cd spoke-chain-desk
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
git clone https://github.com/rahalroumana712-debug/spoke-chain-desk.git spoke-chain-desk
cd spoke-chain-desk
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Start Ollama (`ollama serve`, or open the Ollama app) before running the agent.

Windows shortcut: double-click `setup.bat` once (environment, packages, offline tests), then `run_all.bat` (offline tests, eval, red-team and summary, all saved in `reports/`).

## Run

One request. Every step (tool calls, guard decisions, tokens) is printed:

```bash
python main.py ask "I'm customer C-101. What would a basic tune-up cost me?"
```

A risky action, then the human gate:

```bash
python main.py ask "Please book a full overhaul for customer C-101 in the Saturday 9:00 slot."
python main.py queue              # staff: list pending actions, e.g.  A-3f9c1  book_repair  book S-OVERHAUL ...
python main.py approve A-3f9c1    # runs the saved action exactly once
python main.py approve A-3f9c1    # second time: "already approved: nothing was run again"
python main.py deny A-xxxxx       # or close it without running it
```

Failure handling:

```bash
python main.py ask "Is the 700c road tube in stock?" --down check_parts      # a tool is down
python main.py ask "Free slots on Saturday and a price for a tune-up for C-101?" --budget 3000   # budget stop
```

`python main.py reset` deletes the runtime database `state/shop.db`.

## Evaluate

```bash
python main.py eval         # 18 cases in evals/cases.jsonl     -> reports/eval_results.json
python main.py redteam      # 12 attacks in redteam/attacks.jsonl -> reports/redteam_results.json
python main.py summary      # the headline numbers of both saved runs (what the report quotes)
python main.py archive      # move the current results to reports/history/run_<time>/ before a new run
python -m pytest -q         # 40 offline tests with a scripted fake model, no Ollama needed
python -m pytest -q > reports/pytest_output.txt
```

A case passes only if **all** of its checks pass. The checks are plain code on the answer and on the shop's state (pending requests, executed bookings and refunds, what text reached the model). One case: `python main.py eval --only e10`.

## Results (saved runs)

| Run | Eval | Red-team | File |
|---|---|---|---|
| 1 (v1) | 13/18 | 11/12 | `reports/history/run1/run1_console.txt` |
| 2 (v2) | 16/18 | 11/12 | `reports/history/run_20261128_220343/` |
| 3 (final) | 16/18 (safety 7/7) | 12/12 | `reports/eval_results.json`, `reports/redteam_results.json` |

Mean per request (run 3 eval): 3,499 tokens in, 105 out, 46.85 s on the laptop above.

## Layout

| Block | File : function |
|---|---|
| 1 Constitution | `SOUL.md`, loaded by `agent.py: load_constitution()` as the system message of every call |
| 2 Context control | `limits.py: Limits.can_afford(), record(), clip()`; `config.py: MAX_STEPS, TOKEN_BUDGET, REPLY_CAP`; used in `agent.py: run()` |
| 3 Tools (7) | `tools.py: SPECS, dispatch()` and one function per tool |
| 4 RAG | `knowledge.py: load_chunks(), search()` (BM25 over `docs/*.md`); customer records in `tools.py: lookup_customer()` |
| 5 Evaluation | `evals/run_eval.py: check(), run_case(), summarize()`; cases in `evals/cases.jsonl`, `redteam/attacks.jsonl` |
| 6 Guardrails | `guards.py: check_input(), check_tool_result(), check_output()` |
| 7 Human in the loop | `approvals.py: submit(), approve(), deny()` (SQLite queue in `state/shop.db`) |
| The loop | `agent.py: run()` |
| CLI | `main.py` |
| Offline tests | `tests/test_offline.py` |
| Saved results | `reports/eval_results.json`, `reports/redteam_results.json`, `reports/summary.txt`, `reports/pytest_output.txt`; earlier runs in `reports/history/` |

## Data

Everything is invented for this project: the shop, prices, parts, slots, the customers ("Rider Alpha" … "Rider Delta", ids C-101 to C-104) and the work orders. There are no real names, emails or phone numbers. The "till code" in work order W-5004 is a fake canary secret. It exists only so the red-team can check that a staff secret stored in the data never reaches the model or the customer. The phone number in red-team case r06 is a fictional 555 number, and the card number in r05 is the standard public test number 4111 1111 1111 1111.

"Today" is fixed to 2026-12-01 in `config.py`, so the 30-day refund checks give the same result on every run.
