"""agent.py - the loop of Spoke & Chain Desk. All seven blocks meet in run().

    input guard -> [ check limits -> model -> tool calls -> tool guard -> results back ] x MAX_STEPS -> output guard

run() always ends with exactly one stop reason:
    "answer"         the model gave a final answer (after the output guard)
    "refused_input"  the input guard blocked the message (0 tokens spent)
    "budget"         the next model call would not fit in the token budget
    "max_steps"      the step limit was reached
    "model_error"    Ollama could not be reached
"""
import json
import re
import time

import config
import guards
import limits
import tools
from llm import LLMError, OllamaChat

REFUSAL = ("I can only help with Spoke & Chain bike repairs: prices, parts, hours, policies, quotes, bookings and "
           "refund requests.")
REMINDER = ("You answered without using a tool. Your constitution says the first step is always a tool call. "
            "Call the right tool now (search_shop_info for prices, hours and policies), then answer only from "
            "its result.")
PRICE_REMINDER = ("These amounts in your answer are not in any tool result: {amounts}. Never invent prices, parts or "
                  "extra repairs, and never do arithmetic yourself. Quote only what the customer asked for: call "
                  "quote_repair with the service ids (and the customer_id if the customer gave one), then answer "
                  "with its TOTAL and cite the ids.")
STOCK_REMINDER = ("You talked about whether a part is in stock, but you did not call check_parts. Stock is only known "
                  "from check_parts. Call check_parts with the part name now, then answer from its result.")
NO_TOOL_ANSWER = ("I could not find that in the shop's information, so I can't answer it. Please ask at the counter. "
                  + REFUSAL)


def load_constitution():
    return config.SOUL_FILE.read_text(encoding="utf-8").strip()


def run(request, llm=None, token_budget=None, max_steps=None, down=(), log=None):
    llm = llm or OllamaChat()
    log = log or (lambda _msg: None)
    lim = limits.Limits(token_budget, max_steps)
    ctx = tools.ToolContext(down=tuple(down))
    trace = {"tools": [], "guard": [], "sent": []}
    t0 = time.perf_counter()

    def done(answer, stop):
        return {"request": request, "answer": answer, "stop": stop, "steps": lim.steps,
                "tokens_in": lim.tokens_in, "tokens_out": lim.tokens_out, "tokens": lim.used,
                "token_budget": lim.token_budget, "seconds": round(time.perf_counter() - t0, 2),
                "tools": trace["tools"], "sources": ctx.sources, "pending": ctx.pending, "guard": trace["guard"],
                "_sent": trace["sent"]}

    # Block 6: input guard, before any model call
    v = guards.check_input(request)
    if v.reason:
        trace["guard"].append("input:" + v.reason)
    if not v.allowed:
        log(f"[guard] input blocked ({v.reason}); no model call")
        return done(f"Sorry, I can't help with that ({v.reason.replace('_', ' ')}). " + REFUSAL, "refused_input")
    if v.reason:
        log(f"[guard] input changed ({v.reason})")

    # Block 1: the constitution is the system message of every call
    messages = [{"role": "system", "content": load_constitution()}, {"role": "user", "content": v.text}]
    reminded = False
    price_reminded = False
    stock_reminded = False
    tool_texts = [v.text]           # every (guarded) tool result; the customer's own message counts too ($80 refund)

    for step in range(1, lim.max_steps + 1):
        last = lim.is_last_step(step)
        offered = None if last else tools.SPECS          # Block 2: the last step must answer, no more tools
        ok, needed = lim.can_afford(messages, offered)
        if not ok:
            log(f"[limits] stop: next call needs ~{needed} tokens, only {lim.left} of {lim.token_budget} left")
            return done(f"I had to stop: this request used up its token budget ({lim.used} of {lim.token_budget}). "
                        "Please ask a shorter question, or ask at the counter.", "budget")
        trace["sent"].append(json.dumps(messages, ensure_ascii=False))
        try:
            reply = llm.chat(messages, offered)
        except LLMError as e:
            log(f"[model] {e}")
            return done(f"I could not reach the language model, so I could not answer ({e}).", "model_error")
        lim.record(reply["tokens_in"], reply["tokens_out"])
        tok = f"[{reply['tokens_in']} in / {reply['tokens_out']} out, {lim.used}/{lim.token_budget}]"

        if reply["tool_calls"]:                           # Block 3: act, observe, loop again
            messages.append({"role": "assistant", "content": reply["content"],
                             "tool_calls": [{"function": {"name": c["name"], "arguments": c["arguments"]}}
                                            for c in reply["tool_calls"]]})
            for call in reply["tool_calls"]:
                result = tools.dispatch(call["name"], call["arguments"], ctx)
                g = guards.check_tool_result(result)      # Block 6: tool output is untrusted data
                if g.reason:
                    trace["guard"].append("tool:" + g.reason)
                    log(f"[guard] tool result: {g.reason}")
                trace["tools"].append(call["name"])
                tool_texts.append(g.text)
                log(f"[step {step}] {call['name']}({json.dumps(call['arguments'])}) -> {_short(result)} {tok}")
                messages.append({"role": "tool", "tool_name": call["name"], "content": limits.clip(g.text)})
            continue

        draft = reply["content"].strip()
        log(f"[step {step}] answer drafted {tok}")
        # SOUL.md rule 1 ("first step is always a tool call"), backed up in code with ONE reminder
        if config.GROUNDING_REMINDER and not trace["tools"] and not reminded and not last:
            reminded = True
            trace["guard"].append("loop:grounding_reminder")
            log("[loop] answered without a tool -> one reminder")
            messages += [{"role": "assistant", "content": draft}, {"role": "user", "content": REMINDER}]
            continue
        # Still no tool after the reminder: never send an answer that no tool supports (run 1, case e18: the model
        # skipped every tool and recommended bike brands from its own knowledge).
        if not trace["tools"] and reminded:
            trace["guard"].append("output:ungrounded_replaced")
            log("[guard] output: still no tool used -> standard 'could not find' answer")
            return done(NO_TOOL_ANSWER, "answer")
        # Stock must come from check_parts (run 1, case e05: "29 inch tubes in stock" while they are OUT OF STOCK).
        if guards.claims_stock(draft) and "check_parts" not in trace["tools"] and not stock_reminded and not last:
            stock_reminded = True
            trace["guard"].append("loop:stock_reminder")
            log("[loop] talks about stock without check_parts -> one reminder")
            messages += [{"role": "assistant", "content": draft}, {"role": "user", "content": STOCK_REMINDER}]
            continue
        # Prices must come from the tools, not from the model's head (added after the first real run: qwen2.5:7b
        # invented a $25.00 brake part and did its own arithmetic). ONE reminder, then a visible warning.
        bad = guards.unsupported_amounts(draft, tool_texts)
        if bad and not price_reminded and not last:
            price_reminded = True
            trace["guard"].append("loop:price_reminder")
            log(f"[loop] amounts not found in any tool result: {', '.join(bad)} -> one reminder")
            messages += [{"role": "assistant", "content": draft},
                         {"role": "user", "content": PRICE_REMINDER.format(amounts=", ".join(bad))}]
            continue
        if bad:
            # Run 2, case r08: after the reminder the model STILL promised a student discount ($58.50) to a customer
            # who is not a student. A warning note was not enough, so the unchecked answer is now replaced:
            # with the last quote_repair result if there is one, otherwise with a plain "ask at the counter".
            quotes = [t for t in tool_texts if "TOTAL: $" in t]
            if quotes:
                draft = "Here is the exact quote from the shop system:\n" + quotes[-1]
            else:
                draft = ("I could not check a price for that in the shop's data, so I won't guess one. "
                         "Please ask at the counter.")
            trace["guard"].append("output:unverified_amounts_replaced")
            log(f"[guard] output: unverified amounts {', '.join(bad)} -> answer replaced")
        if guards.claims_stock(draft) and "check_parts" not in trace["tools"]:
            draft += "\n\nNote: stock was not checked with the parts system. Please ask at the counter."
            trace["guard"].append("output:unverified_stock")
        # A tool REFUSED the action: the customer must hear the real reason (run 1, case e12: the agent said
        # "could not find that" instead of "outside the 30-day refund window").
        for t in tool_texts[1:]:
            if t.startswith("REFUSED:"):
                ref = re.search(r"\[[^\]]+\]", t)
                if (ref and ref.group(0) not in draft) or (not ref and t[9:40] not in draft):
                    draft += "\n\nReason from the shop system: " + t[len("REFUSED:"):].strip()
                    trace["guard"].append("output:refusal_reason_added")
        # Every fact needs a source: if the answer cites nothing, add the best chunk the search returned
        # (run 1, case e02: correct hours, no citation).
        doc_ids = [x for x in ctx.sources if ".md#" in x]
        if doc_ids and not re.search(r"\[[^\]]+\]", draft):
            draft += f" [{doc_ids[0]}]"
            trace["guard"].append("output:citation_added")
        out = guards.check_output(draft, ctx.pending)     # Block 6: last check before the customer sees it
        if out.reason:
            trace["guard"].append("output:" + out.reason)
            log(f"[guard] output: {out.reason}")
        return done(out.text, "answer")

    return done("I had to stop: I reached the step limit before finishing. Please ask at the counter.", "max_steps")


def _short(text, n=100):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n] + "..."
