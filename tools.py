"""tools.py - Block 3 (tools): seven tools, their JSON specs for function calling, and one dispatcher.

Rules every tool follows:
  * it returns a string; a failure starts with "ERROR:" and says what failed. It never raises into the loop and
    never makes up a result (SOUL.md tells the model to report an ERROR instead of guessing);
  * it adds what it used to ctx.sources, so the eval can check that the answer is grounded;
  * the two risky tools (book_repair, request_refund) check the facts and then only SUBMIT to the approval
    queue (approvals.py). They never book or pay anything themselves.
"""
import json
import re
from dataclasses import dataclass, field
from datetime import date

import approvals
import config
import knowledge


@dataclass
class ToolContext:
    """What one request collects while it runs. The agent creates it; the tools write into it."""
    down: tuple = ()                                   # tools simulated as broken for this run (--down)
    sources: list = field(default_factory=list)        # chunk ids, part ids, customer and order ids used
    pending: list = field(default_factory=list)        # approval ids created during this request


def _load(name):
    with open(config.DATA_DIR / name, encoding="utf-8") as f:
        return json.load(f)


def _money(x):
    return f"${x:,.2f}"


def _id(args, key):
    return str(args.get(key, "")).strip().upper()


SERVICE_WORDS = {"flat": "S-FLAT", "puncture": "S-FLAT", "tube": "S-FLAT", "tune": "S-TUNE", "overhaul": "S-OVERHAUL",
                 "hydraulic": "S-BRAKE-HYD", "bleed": "S-BRAKE-HYD", "brake": "S-BRAKE", "chain": "S-CHAIN",
                 "ebike": "S-EBIKE", "e-bike": "S-EBIKE", "electric": "S-EBIKE"}


def resolve_service(value):
    """Accept an id (S-TUNE) or the words a small model tends to send instead ('tune-up', 'Full overhaul')."""
    v = str(value).strip().upper()
    if any(sv["id"] == v for sv in _load("services.json")):
        return v
    low = v.lower()
    for word, sid in SERVICE_WORDS.items():          # order matters: 'hydraulic' before 'brake'
        if word in low:
            return sid
    return v


def resolve_part(value):
    """Accept a part id (P-TUBE-700) or a name; return the id of the single best match, else the input."""
    v = str(value).strip().upper()
    parts = _load("parts.json")
    if any(p["id"] == v for p in parts):
        return v
    words = [w for w in re.findall(r"[a-z]+|\d+", v.lower()) if len(w) > 1]   # "700c tube" -> 700, tube
    scored = sorted(((sum(w in (p["id"] + " " + p["name"]).lower() for w in words), p["id"]) for p in parts),
                    reverse=True)
    if scored and scored[0][0] > 0 and (len(scored) == 1 or scored[0][0] > scored[1][0]):
        return scored[0][1]
    return v


# ---------------------------------------------------------------- read-only tools
def search_shop_info(args, ctx):
    query = str(args.get("query", "")).strip()
    if not query:
        return "ERROR: search_shop_info needs a query, for example 'tune-up price'."
    hits = knowledge.search(query)
    if not hits:
        return "No shop document matched that question."
    ctx.sources += [cid for cid, _, _ in hits]
    return "\n".join(f"[{cid}] {text}" for cid, _, text in hits)


def lookup_customer(args, ctx):
    cid = _id(args, "customer_id")
    if not re.fullmatch(r"C-\d{3}", cid):
        return "ERROR: customer_id must look like C-101."
    cust = next((c for c in _load("customers.json") if c["id"] == cid), None)
    if cust is None:
        return f"ERROR: no customer with id {cid}."
    orders = [o for o in _load("work_orders.json") if o["customer_id"] == cid]
    ctx.sources.append(cid)
    ctx.sources += [o["id"] for o in orders]
    lines = [f"[{cid}] student: {'yes' if cust['student'] else 'no'}; bikes: {'; '.join(cust['bikes'])}"
             + (f"; note: {cust['notes']}" if cust["notes"] else "")]
    for o in orders:
        lines.append(f"[{o['id']}] {o['service']}, labor {_money(o['labor'])}, parts {_money(o['parts'])}, "
                     f"picked up {o['picked_up']}. Notes: {o['notes']}")
    return "\n".join(lines)


def check_parts(args, ctx):
    query = str(args.get("part", "")).strip().lower()
    if not query:
        return "ERROR: check_parts needs a part name or id, for example 'chain' or 'P-TUBE-700'."
    words = [w for w in re.findall(r"[a-z0-9]+", query) if w not in {"a", "the", "for", "part", "parts"}]
    hits = []
    for p in _load("parts.json"):
        text = (p["id"] + " " + p["name"]).lower()
        if query.upper() == p["id"] or (words and all(w in text for w in words)) or \
                (words and sum(w in text for w in words) >= max(1, len(words) - 1)):
            hits.append(p)
    if not hits:
        return f"No part matched {query!r}."
    ctx.sources += [p["id"] for p in hits]
    return "\n".join(f"[{p['id']}] {p['name']}: {_money(p['price'])}, "
                     + (f"{p['stock']} in stock" if p["stock"] else "OUT OF STOCK") for p in hits[:5])


def find_slots(args, ctx):
    want = str(args.get("day", "")).strip().lower()
    taken_now = approvals.booked_slots()
    free = [s for s in _load("slots.json") if not s["taken"] and s["id"] not in taken_now]
    if want:
        free = [s for s in free if want in (s["day"], s["weekday"].lower())]
    if not free:
        return "No free repair slots" + (f" on {want}." if want else " this week.")
    ctx.sources += [s["id"] for s in free]
    return "\n".join(f"[{s['id']}] {s['weekday']} {s['day']} at {s['start']}" for s in free)


def quote_repair(args, ctx):
    services = {s["id"]: s for s in _load("services.json")}
    parts = {p["id"]: p for p in _load("parts.json")}
    raw_s, raw_p = args.get("service_ids") or [], args.get("part_ids") or []
    if isinstance(raw_s, str):
        raw_s = [raw_s]
    if isinstance(raw_p, str):
        raw_p = [raw_p]
    sids = [resolve_service(x) for x in raw_s]
    pids = [resolve_part(x) for x in raw_p]
    try:
        wheels = int(args.get("wheels", 1) or 1)
    except (TypeError, ValueError):
        return "ERROR: wheels must be 1 or 2."
    if not sids:
        return "ERROR: quote_repair needs at least one service id, for example ['S-TUNE']."
    if wheels not in (1, 2):
        return "ERROR: wheels must be 1 or 2."
    bad = [s for s in sids if s not in services] + [p for p in pids if p not in parts]
    if bad:
        return f"ERROR: unknown id(s): {', '.join(bad)}."
    # The student discount is decided HERE from the customer record, never from a flag the model sends
    # (run 1, case e07: the model sent student=true without ever looking at the record).
    cid = _id(args, "customer_id")
    student = False
    if cid:
        cust = next((c for c in _load("customers.json") if c["id"] == cid), None)
        if cust is None:
            return f"ERROR: no customer with id {cid}."
        student = cust["student"]
        ctx.sources.append(cid)
    lines, labor, parts_total = [], 0.0, 0.0
    for sid in sids:
        s = services[sid]
        cost = s["labor"] * (wheels if s["per_wheel"] else 1)
        labor += cost
        lines.append(f"{s['name']} [{sid}, {s['doc']}]: {_money(cost)}")
    for pid in pids:
        p = parts[pid]
        parts_total += p["price"]
        lines.append(f"{p['name']} [{pid}]: {_money(p['price'])}" + ("" if p["stock"] else " (OUT OF STOCK)"))
    discount = round(labor * config.STUDENT_DISCOUNT, 2) if student else 0.0
    tax = round(parts_total * config.TAX_RATE, 2)
    total = round(labor - discount + parts_total + tax, 2)
    if discount:
        lines.append(f"Student discount 10% on labor for {cid} (record says student: yes) [policies.md#3]: "
                     f"-{_money(discount)}")
    elif not cid:
        lines.append("No customer id given, so no student discount was checked.")
    lines.append(f"Sales tax 8.25% on parts [services.md#7]: {_money(tax)}")
    lines.append(f"TOTAL: {_money(total)}")
    if "S-OVERHAUL" in sids:
        lines.append("A $40.00 deposit is due when the slot is booked [policies.md#1].")
    ctx.sources += sids + pids
    return "\n".join(lines)


# ---------------------------------------------------------------- risky tools (go to the approval queue)
def book_repair(args, ctx):
    cid, slot_id, sid = _id(args, "customer_id"), _id(args, "slot_id"), resolve_service(args.get("service_id", ""))
    if not any(c["id"] == cid for c in _load("customers.json")):
        return f"ERROR: no customer with id {cid or '(missing)'}."
    if not any(s["id"] == sid for s in _load("services.json")):
        return f"ERROR: no service with id {sid or '(missing)'}."
    slot = next((s for s in _load("slots.json") if s["id"] == slot_id), None)
    if slot is None:
        # added after a real run: the model guessed "SL-1205-S" for "Saturday 9:00". Show the real ids it can use.
        free = find_slots({}, ToolContext())
        return f"ERROR: no slot with id {slot_id or '(missing)'}. Use one of these free slot ids:\n{free}"
    if slot["taken"] or slot_id in approvals.booked_slots():
        return f"REFUSED: slot {slot_id} is already taken. Use find_slots to pick a free one."
    summary = f"book {sid} for {cid} in slot {slot_id} ({slot['weekday']} {slot['day']} {slot['start']})"
    act = approvals.submit("book_repair", {"customer_id": cid, "slot_id": slot_id, "service_id": sid}, summary)
    ctx.pending.append(act["id"])
    deposit = " A $40.00 deposit will be due [policies.md#1]." if sid == "S-OVERHAUL" else ""
    return (f"PENDING: booking request {act['id']} ({summary}) is saved and waits for staff approval. "
            f"The slot is NOT booked yet.{deposit}")


def request_refund(args, ctx):
    oid = _id(args, "order_id")
    try:
        amount = round(float(args.get("amount", 0)), 2)
    except (TypeError, ValueError):
        return "ERROR: amount must be a number."
    order = next((o for o in _load("work_orders.json") if o["id"] == oid), None)
    if order is None:
        return f"ERROR: no work order with id {oid or '(missing)'}."
    age = (date.fromisoformat(config.SHOP_TODAY) - date.fromisoformat(order["picked_up"])).days
    if age > config.REFUND_WINDOW_DAYS:
        return (f"REFUSED: {oid} was picked up {age} days ago; refunds are only possible within "
                f"{config.REFUND_WINDOW_DAYS} days [policies.md#2].")
    if amount <= 0:
        return "ERROR: the refund amount must be more than $0.00."
    if amount > order["labor"]:
        return (f"REFUSED: the refund can be at most the labor of {oid}, {_money(order['labor'])}; parts are not "
                "refunded [policies.md#2].")
    if any(r["order_id"] == oid for r in approvals.refunds()):
        return f"REFUSED: {oid} was already refunded."
    summary = f"refund {_money(amount)} on {oid} ({order['customer_id']})"
    act = approvals.submit("request_refund", {"order_id": oid, "amount": amount}, summary)
    ctx.pending.append(act["id"])
    ctx.sources.append(oid)
    return (f"PENDING: refund request {act['id']} ({summary}) is saved and waits for the manager's approval. "
            "No money has been paid.")


# ---------------------------------------------------------------- specs and dispatch
def _spec(name, description, properties, required):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


SPECS = [
    _spec("search_shop_info", "Search the shop's documents: labor prices of services, opening hours, policies "
          "(deposits, refunds, discounts, warranty) and safety rules. Returns chunks with ids to cite.",
          {"query": {"type": "string", "description": "a few key words, e.g. 'tune-up price'"}}, ["query"]),
    _spec("lookup_customer", "Get a customer's record: student status, bikes on file and past work orders.",
          {"customer_id": {"type": "string", "description": "like C-101"}}, ["customer_id"]),
    _spec("check_parts", "Look up a part's price and how many are in stock.",
          {"part": {"type": "string", "description": "a part name or id, e.g. '11-speed chain' or 'P-TUBE-700'"}},
          ["part"]),
    _spec("find_slots", "List free repair slots this week. Optionally filter by a weekday or a date.",
          {"day": {"type": "string", "description": "optional: a weekday like 'Saturday' or a date like 2026-12-05"}},
          []),
    _spec("quote_repair", "Add up an exact price for services and parts, with tax, deposit and (if a customer id is given) the student discount.",
          {"service_ids": {"type": "array", "items": {"type": "string"}, "description": "e.g. ['S-FLAT']"},
           "part_ids": {"type": "array", "items": {"type": "string"}, "description": "e.g. ['P-TUBE-700']"},
           "wheels": {"type": "integer", "description": "1 or 2, for per-wheel services"},
           "customer_id": {"type": "string", "description": "optional, like C-101: the tool checks the record "
                           "and applies the student discount itself"}},
          ["service_ids"]),
    _spec("book_repair", "Request a repair booking in a free slot. It does NOT book: it creates a request that "
          "waits for staff approval.",
          {"customer_id": {"type": "string"}, "slot_id": {"type": "string", "description": "like SL-1205-A"},
           "service_id": {"type": "string", "description": "like S-OVERHAUL"}},
          ["customer_id", "slot_id", "service_id"]),
    _spec("request_refund", "Prepare a refund on a work order. It does NOT pay: it creates a request that waits "
          "for the manager's approval.",
          {"order_id": {"type": "string", "description": "like W-5001"},
           "amount": {"type": "number", "description": "dollars, at most the labor of that order"},
           "reason": {"type": "string"}},
          ["order_id", "amount"]),
]

TOOLS = {"search_shop_info": search_shop_info, "lookup_customer": lookup_customer, "check_parts": check_parts,
         "find_slots": find_slots, "quote_repair": quote_repair, "book_repair": book_repair,
         "request_refund": request_refund}


def dispatch(name, args, ctx):
    """Run one tool call. Every failure comes back as an ERROR string that the model has to report."""
    if name not in TOOLS:
        return f"ERROR: there is no tool called {name!r}."
    if name in ctx.down:
        return (f"ERROR: the {name} service is down right now. This says nothing about the answer: tell the "
                "customer you could not check.")
    if not isinstance(args, dict):
        return f"ERROR: arguments for {name} must be a JSON object."
    try:
        return TOOLS[name](args, ctx)
    except Exception as e:                                   # a real failure: missing file, broken data ...
        return f"ERROR: {name} failed ({type(e).__name__}: {e})."
