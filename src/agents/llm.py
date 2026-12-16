import os
import time

import requests
from dotenv import load_dotenv

from logs import log_rows

load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# Try the first model, then the second one if it fails
MODELS = ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]


def ask_llm(agent, prompt, fallback_text, max_tokens=1200):
    # Returns (text, source). source is "llm:<model>" or "template".
    key = os.getenv("GROQ_API_KEY")
    for model in MODELS:
        start = time.time()
        try:
            if not key:
                raise RuntimeError("GROQ_API_KEY is missing")
            r = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {key}"},
                json={"model": model, "max_tokens": max_tokens, "temperature": 0.3,
                      "reasoning_effort": "low",
                      "messages": [{"role": "user", "content": prompt}]},
                timeout=60,
            )
            if not r.ok:
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            text = (r.json()["choices"][0]["message"].get("content") or "").strip()
            if not text:
                raise RuntimeError("empty response from the model")
            log_rows("agent_calls", {"agent": agent, "model": model, "prompt": prompt,
                                     "response": text, "latency_s": round(time.time() - start, 2),
                                     "status": "ok"})
            return text, f"llm:{model}"
        except Exception as e:
            # Failed calls are saved too, this is the failure log
            log_rows("agent_calls", {"agent": agent, "model": model, "prompt": prompt,
                                     "response": str(e)[:300],
                                     "latency_s": round(time.time() - start, 2),
                                     "status": "failed"})
    return fallback_text, "template"