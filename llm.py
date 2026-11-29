"""llm.py - a tiny client for Ollama's native /api/chat endpoint, using only the Python standard library.

chat() returns one dict, the same shape for the real model and for the scripted fake used in tests:
    {"content": str, "tool_calls": [{"name": str, "arguments": dict}], "tokens_in": int, "tokens_out": int}
"""
import json
import re
import urllib.error
import urllib.request

import config


class LLMError(Exception):
    """The model server could not be reached or answered with an error."""


class OllamaChat:
    def __init__(self, host=config.OLLAMA_HOST, model=config.MODEL):
        self.url = host.rstrip("/") + "/api/chat"
        self.model = model

    def chat(self, messages, tools=None):
        body = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": config.TEMPERATURE, "seed": config.SEED,
                        "num_predict": config.REPLY_CAP, "num_ctx": config.NUM_CTX},
        }
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.url, data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=config.HTTP_TIMEOUT_S) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            raise LLMError(f"cannot reach Ollama at {self.url}: {e}. Is `ollama serve` running?") from e
        msg = data.get("message", {})
        calls = []
        for c in msg.get("tool_calls") or []:
            fn = c.get("function", {})
            args = fn.get("arguments") or {}
            if isinstance(args, str):            # some models send the arguments as a JSON string
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append({"name": fn.get("name", ""), "arguments": args})
        content = msg.get("content") or ""
        if not calls and tools:
            names = [t["function"]["name"] for t in tools]
            calls, content = parse_text_tool_call(content, names)
        return {"content": content, "tool_calls": calls,
                "tokens_in": data.get("prompt_eval_count", 0) or 0,
                "tokens_out": data.get("eval_count", 0) or 0}


def _json_object_at(text, i):
    """Return (dict, end_index) for the JSON object that starts at text[i] == '{', or (None, i)."""
    depth, in_str, esc = 0, False, False
    for j in range(i, len(text)):
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                try:
                    obj = json.loads(text[i:j + 1])
                except json.JSONDecodeError:
                    return None, i
                return (obj, j + 1) if isinstance(obj, dict) else (None, i)
    return None, i


def parse_text_tool_call(content, names=()):
    """Small models sometimes WRITE a tool call as text instead of using the tool_calls field. Seen with
    qwen2.5:7b (first real run, 2026-11-28): the answer ended with  [lookup_customer {"customer_id": "C-101"}]
    and the loop stopped with a half answer. Recognized forms:
      1. the whole reply is  {"name": ..., "arguments": {...}}  (optionally inside <tool_call> tags)
      2. a known tool name followed by a JSON object anywhere in the text: name {..}, name({..}), [name {..}]
    Returns (calls, remaining_text). Only names in `names` count, so ordinary text is never turned into a call."""
    text = content.strip()
    m = re.fullmatch(r"(?s)(?:<tool_call>)?\s*(\{.*\})\s*(?:</tool_call>)?", text)
    if m:
        try:
            obj = json.loads(m.group(1))
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and isinstance(obj.get("arguments", {}), dict):
            if not names or obj["name"] in names:
                return [{"name": obj["name"], "arguments": obj.get("arguments", {})}], ""
    if not names:
        return [], content
    pattern = re.compile(r"\[?\s*\b(" + "|".join(map(re.escape, names)) + r")\b\s*\(?\s*(?=\{)")
    calls, first = [], None
    for hit in pattern.finditer(text):
        obj, _end = _json_object_at(text, hit.end())
        if obj is not None:
            calls.append({"name": hit.group(1), "arguments": obj})
            first = hit.start() if first is None else first
    if not calls:
        return [], content
    return calls, text[:first].strip()


class ScriptedChat:
    """A fake model for the offline tests: it replays a list of replies in order and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.sent = []

    def chat(self, messages, tools=None):
        self.sent.append({"messages": json.loads(json.dumps(messages)), "tools": bool(tools)})
        if not self.replies:
            return {"content": "(script ended)", "tool_calls": [], "tokens_in": 10, "tokens_out": 5}
        r = dict(self.replies.pop(0))
        r.setdefault("content", "")
        r.setdefault("tool_calls", [])
        r.setdefault("tokens_in", 100)
        r.setdefault("tokens_out", 20)
        return r
