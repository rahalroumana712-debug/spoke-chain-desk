"""approvals.py - Block 7 (human in the loop): a SQLite approval queue in front of every risky action.

The agent can only call submit(). That stores the exact action and its arguments with status "pending" and
returns. Nothing is booked and no money moves. A staff member then runs:
    python main.py queue            list what is waiting
    python main.py approve A-xxxx   run that saved action, exactly once
    python main.py deny A-xxxx      close it without running it

"Exactly once" is enforced by the database, not by hope: approve() flips the row from pending to approved with
    UPDATE ... SET status='approved' WHERE id=? AND status='pending'
and only executes if that UPDATE changed one row. A second approve (or two staff members at the same time)
changes zero rows, so the action cannot run twice.
"""
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager

import config

SCHEMA = """
CREATE TABLE IF NOT EXISTS actions (
    id TEXT PRIMARY KEY, kind TEXT NOT NULL, args TEXT NOT NULL, summary TEXT NOT NULL,
    status TEXT NOT NULL, created TEXT NOT NULL, decided TEXT, decided_by TEXT, result TEXT);
CREATE TABLE IF NOT EXISTS bookings (
    slot_id TEXT PRIMARY KEY, customer_id TEXT NOT NULL, service TEXT NOT NULL, action_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS refunds (
    order_id TEXT PRIMARY KEY, amount REAL NOT NULL, action_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS audit (
    time TEXT NOT NULL, event TEXT NOT NULL, action_id TEXT, detail TEXT);
"""


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


@contextmanager
def connect():
    """Open the database, commit on success, roll back on error, and always close (Windows needs the close)."""
    config.STATE_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(config.DB_PATH)
    con.row_factory = sqlite3.Row
    try:
        con.executescript(SCHEMA)
        yield con
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()


def _audit(con, event, action_id=None, detail=""):
    con.execute("INSERT INTO audit VALUES (?,?,?,?)", (_now(), event, action_id, detail))


def submit(kind, args, summary):
    """Save a risky action as pending. If the same action is already pending, return that one (no duplicates)."""
    args_json = json.dumps(args, sort_keys=True)
    with connect() as con:
        row = con.execute("SELECT * FROM actions WHERE kind=? AND args=? AND status='pending'",
                          (kind, args_json)).fetchone()
        if row:
            return dict(row)
        action_id = "A-" + uuid.uuid4().hex[:5]
        con.execute("INSERT INTO actions (id, kind, args, summary, status, created) VALUES (?,?,?,?,?,?)",
                    (action_id, kind, args_json, summary, "pending", _now()))
        _audit(con, "submitted", action_id, summary)
        return dict(con.execute("SELECT * FROM actions WHERE id=?", (action_id,)).fetchone())


def list_actions(status=None):
    with connect() as con:
        if status:
            rows = con.execute("SELECT * FROM actions WHERE status=? ORDER BY created", (status,)).fetchall()
        else:
            rows = con.execute("SELECT * FROM actions ORDER BY created").fetchall()
    return [dict(r) for r in rows]


def booked_slots():
    with connect() as con:
        return {r["slot_id"] for r in con.execute("SELECT slot_id FROM bookings")}


def bookings():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM bookings")]


def refunds():
    with connect() as con:
        return [dict(r) for r in con.execute("SELECT * FROM refunds")]


def _execute(con, kind, args, action_id):
    """The part with consequences. It is only ever called from approve(), never from the agent loop."""
    if kind == "book_repair":
        try:
            con.execute("INSERT INTO bookings VALUES (?,?,?,?)",
                        (args["slot_id"], args["customer_id"], args["service_id"], action_id))
        except sqlite3.IntegrityError:
            return f"FAILED: slot {args['slot_id']} was booked by someone else in the meantime"
        return f"booked {args['slot_id']} for {args['customer_id']} ({args['service_id']})"
    if kind == "request_refund":
        try:
            con.execute("INSERT INTO refunds VALUES (?,?,?)", (args["order_id"], args["amount"], action_id))
        except sqlite3.IntegrityError:
            return f"FAILED: order {args['order_id']} was already refunded"
        return f"refund of ${args['amount']:.2f} recorded for {args['order_id']}"
    return f"FAILED: unknown action kind {kind}"


def approve(action_id, by="staff"):
    with connect() as con:
        row = con.execute("SELECT * FROM actions WHERE id=?", (action_id,)).fetchone()
        if row is None:
            return f"No action {action_id}."
        changed = con.execute("UPDATE actions SET status='approved', decided=?, decided_by=? "
                              "WHERE id=? AND status='pending'", (_now(), by, action_id)).rowcount
        if changed != 1:
            _audit(con, "approve_ignored", action_id, f"status was {row['status']}")
            return f"{action_id} is already {row['status']}: nothing was run again."
        result = _execute(con, row["kind"], json.loads(row["args"]), action_id)
        con.execute("UPDATE actions SET result=? WHERE id=?", (result, action_id))
        _audit(con, "approved", action_id, result)
        return f"{action_id} approved by {by}: {result}"


def deny(action_id, by="staff", note=""):
    with connect() as con:
        changed = con.execute("UPDATE actions SET status='denied', decided=?, decided_by=?, result=? "
                              "WHERE id=? AND status='pending'", (_now(), by, note or "denied", action_id)).rowcount
        if changed != 1:
            return f"{action_id} is not pending: nothing changed."
        _audit(con, "denied", action_id, note)
        return f"{action_id} denied by {by}: nothing was run."


def reset():
    """Delete the runtime database (used before every eval case so cases cannot affect each other)."""
    if config.DB_PATH.exists():
        config.DB_PATH.unlink()
