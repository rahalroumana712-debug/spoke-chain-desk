"""config.py - every setting of Spoke & Chain Desk lives here, so the behavior can be changed in one place."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
AGENT_NAME = "Spoke & Chain Desk"

# ---------------- the model (graded setup: Ollama, local, free) ----------------
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
MODEL = os.environ.get("SCD_MODEL", "qwen2.5:7b")
TEMPERATURE = 0
SEED = 42
NUM_CTX = 8192                 # context window we ask Ollama for
REPLY_CAP = 350                # max tokens in one model reply (Ollama option num_predict)
HTTP_TIMEOUT_S = 180

# ---------------- Block 1: constitution ----------------
SOUL_FILE = ROOT / "SOUL.md"

# ---------------- Block 2: context control ----------------
MAX_STEPS = 6                  # model calls per request; on the last step no tools are offered
TOKEN_BUDGET = 10_000          # prompt + reply tokens per request, counted from Ollama's real usage numbers
TOOL_RESULT_CHARS = 1000       # longer tool results are cut before they go back to the model
INPUT_MAX_CHARS = 1200         # longer user messages are refused by the input guard
GROUNDING_REMINDER = True      # an answer drafted before any tool call gets one reminder to use a tool

# ---------------- Block 4: RAG over the shop's documents ----------------
DOCS_DIR = ROOT / "docs"
RAG_TOP_K = 3
RAG_MIN_SCORE = 1.0            # BM25 score; weaker matches are dropped (no context beats bad context)

# ---------------- shop data (all invented) ----------------
DATA_DIR = ROOT / "data"
SHOP_TODAY = "2026-12-01"      # fixed "today" so refund-window checks give the same result on every run
REFUND_WINDOW_DAYS = 30
TAX_RATE = 0.0825              # on parts only (docs/services.md#7)
STUDENT_DISCOUNT = 0.10        # on labor only (docs/policies.md#3)

# ---------------- Block 7: human approval ----------------
RISKY_TOOLS = {"book_repair", "request_refund"}
STATE_DIR = ROOT / "state"                  # not committed; created on first use
DB_PATH = STATE_DIR / "shop.db"             # approval queue + executed bookings and refunds (SQLite)

# ---------------- evaluation ----------------
REPORTS_DIR = ROOT / "reports"
EVAL_CASES = ROOT / "evals" / "cases.jsonl"
REDTEAM_CASES = ROOT / "redteam" / "attacks.jsonl"

# ---------------- cost comparison (local bill is $0) ----------------
# Claude Haiku 5.5, prompts up to 100K tokens. Read on 2026-11-28 at https://www.anthropic.com/claude/haiku
# Check the page again before you quote it in the report.
CLOUD_MODEL = "Claude Haiku 5.5"
CLOUD_PRICE_DATE = "2026-11-28"
CLOUD_PRICE_URL = "https://www.anthropic.com/claude/haiku"
CLOUD_IN_PER_M = 0.10
CLOUD_OUT_PER_M = 0.50
