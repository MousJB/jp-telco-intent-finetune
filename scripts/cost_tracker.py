"""Log every API call (model, tokens, cost) and enforce a hard budget cap."""
import json
import time

from common import REPORTS, read_jsonl

LOG = REPORTS / "costs.jsonl"
BUDGET_USD = 0.05  # hard cap for the whole project


def total_usd():
    return sum(row["cost_usd"] for row in read_jsonl(LOG))


def check_budget():
    spent = total_usd()
    if spent >= BUDGET_USD:
        raise SystemExit(f"Budget cap reached: ${spent:.4f} >= ${BUDGET_USD}")


def log_call(step, model, prompt_tokens, completion_tokens, cost_usd, latency_s):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "step": step,
        "model": model,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cost_usd": cost_usd,
        "latency_s": round(latency_s, 3),
    }
    with LOG.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row) + "\n")


def summary(step=None):
    rows = read_jsonl(LOG)
    by_model = {}
    for r in rows:
        if step and r["step"] != step:
            continue
        m = by_model.setdefault(r["model"], [0, 0, 0, 0.0])
        m[0] += 1
        m[1] += r["prompt_tokens"]
        m[2] += r["completion_tokens"]
        m[3] += r["cost_usd"]
    print(f"--- API cost ({step or 'all steps'})")
    for model, (n, p, c, usd) in by_model.items():
        print(f"  {model}: {n} calls, {p} in / {c} out tokens, ${usd:.5f}")
    print(f"  cumulative project total: ${total_usd():.5f} (cap ${BUDGET_USD})")


if __name__ == "__main__":
    summary()
