"""limits.py - Block 2 (context control): one token budget and one step limit per request.

Before each model call the agent asks can_afford(): the prompt we are about to send (estimated at 1 token per
3.5 characters, which over-counts a little on purpose) plus the full reply cap must fit in what is left.
If it does not fit, the call is never sent and the agent stops with stop reason "budget".
After each call, record() adds the REAL token counts that Ollama reported.
"""
import json

import config


def estimate_prompt_tokens(messages, tools=None):
    chars = len(json.dumps(messages, ensure_ascii=False))
    if tools:
        chars += len(json.dumps(tools))
    return int(chars / 3.5) + 1


class Limits:
    def __init__(self, token_budget=None, max_steps=None):
        self.token_budget = token_budget or config.TOKEN_BUDGET
        self.max_steps = max_steps or config.MAX_STEPS
        self.tokens_in = 0
        self.tokens_out = 0
        self.steps = 0

    @property
    def used(self):
        return self.tokens_in + self.tokens_out

    @property
    def left(self):
        return self.token_budget - self.used

    def can_afford(self, messages, tools=None):
        """Return (ok, needed). needed = estimated prompt + the reply cap."""
        needed = estimate_prompt_tokens(messages, tools) + config.REPLY_CAP
        return needed <= self.left, needed

    def record(self, tokens_in, tokens_out):
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.steps += 1

    def is_last_step(self, step):
        return step >= self.max_steps


def clip(text, limit=config.TOOL_RESULT_CHARS):
    """Cut a long tool result so one big record cannot fill the context window."""
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit] + f" ...[cut {len(text) - limit} characters]"
