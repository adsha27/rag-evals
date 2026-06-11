"""
LLM abstraction: Ollama (local) or Groq (cloud).
Set GROQ_API_KEY env var to use Groq instead of Ollama.
"""

import os
import httpx

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")


def complete(prompt: str, max_tokens: int = 512) -> str:
    if GROQ_API_KEY:
        return _groq(prompt, max_tokens)
    return _ollama(prompt, max_tokens)


def _ollama(prompt: str, max_tokens: int) -> str:
    with httpx.Client(timeout=120.0) as client:
        resp = client.post(
            f"{OLLAMA_URL}/api/generate",
            json={"model": OLLAMA_MODEL, "prompt": prompt, "stream": False,
                  "options": {"num_predict": max_tokens}},
        )
        resp.raise_for_status()
        return resp.json().get("response", "").strip()


def _groq(prompt: str, max_tokens: int) -> str:
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
            json={
                "model": GROQ_MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()
