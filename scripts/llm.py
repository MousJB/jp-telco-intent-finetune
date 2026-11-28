"""Minimal OpenRouter chat client: rate-limit retry and cost logging."""
import os
import time

import requests
from dotenv import load_dotenv

import cost_tracker
from common import ROOT

load_dotenv(ROOT / ".env")
load_dotenv(ROOT.parent / ".env")  # optional shared file one level up

URL = "https://openrouter.ai/api/v1/chat/completions"
RETRY_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    pass


def chat(model, messages, step, max_tokens, temperature=0.0, retries=6):
    """Return (text, latency_s). Latency covers the successful attempt only."""
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is missing (see .env.example)")
    cost_tracker.check_budget()
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "reasoning": {"enabled": False},
        "usage": {"include": True},
    }
    last = "no attempt"
    for attempt in range(retries):
        start = time.perf_counter()
        try:
            r = requests.post(URL, json=payload, timeout=180,
                              headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException as exc:
            last = type(exc).__name__
        else:
            latency = time.perf_counter() - start
            if r.status_code == 200:
                body = r.json()
                if "choices" in body:
                    usage = body.get("usage") or {}
                    cost_tracker.log_call(
                        step, model,
                        usage.get("prompt_tokens", 0),
                        usage.get("completion_tokens", 0),
                        float(usage.get("cost") or 0.0),
                        latency,
                    )
                    return body["choices"][0]["message"].get("content") or "", latency
                last = str(body.get("error"))[:200]
            else:
                last = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code not in RETRY_STATUS:
                    raise LLMError(last)
        wait = min(5 * 2 ** attempt, 60)
        print(f"  retry in {wait}s ({last[:120]})", flush=True)
        time.sleep(wait)
    raise LLMError(f"{model}: giving up ({last})")
