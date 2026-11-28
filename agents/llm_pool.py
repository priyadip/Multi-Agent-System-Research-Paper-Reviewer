"""
LLMPool - rotate LLM calls across multiple OpenAI-compatible providers.

Purpose: spread requests across several free-tier providers (Groq, Gemini,
Cerebras, OpenRouter) so no single provider's rate limit is hit. Every call goes
to the next provider in round-robin; on a rate-limit/error it fails over to the
next provider automatically.

All four providers expose an OpenAI-compatible Chat Completions API, so a single
`openai` client (with a per-provider base_url) works for all of them.
"""

import re
import time
from typing import List, Tuple, Dict, Optional


# Per-provider endpoint + a sensible default model.
# NOTE: model IDs change over time. Groq retired the Llama 3.x models and NVIDIA
# retired deepseek-v4-pro/flash (EOL 2026-08-07); a retired model returns
# 404 "model_not_found" (Groq) or 410 "Gone" (NVIDIA). The UI therefore reads the
# live Groq model list with the user's key (see list_groq_models) instead of
# trusting a hard-coded ID.
GROQ_DEFAULT_MODEL = "openai/gpt-oss-120b"
NVIDIA_UNDERSTANDING_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"   # strongest
NVIDIA_VERIFY_MODEL = "minimaxai/minimax-m3.1-flash"               # fast, different family

# Groq chat models the app recommends, best first, with UI labels. Only the ones
# the user's key can actually reach are shown (see list_groq_models).
GROQ_RECOMMENDED: Dict[str, str] = {
    "openai/gpt-oss-120b": "GPT-OSS 120B — best quality (default)",
    "openai/gpt-oss-20b": "GPT-OSS 20B — fastest",
    "qwen/qwen3.8-27b": "Qwen 3.8 27B — fast, no reasoning overhead",
}

PROVIDERS: Dict[str, Dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": GROQ_DEFAULT_MODEL,
        "keys_url": "https://console.groq.com/keys",
    },
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "model": NVIDIA_VERIFY_MODEL,
        "keys_url": "https://build.nvidia.com",
    },
}

# Model ids on Groq's /models list that are not chat LLMs (speech, TTS, safety
# classifiers). Hidden from the model picker.
_GROQ_NON_CHAT = ("whisper", "orpheus", "tts", "guard", "safeguard")


def extra_body_for(provider: str, model: str) -> Optional[dict]:
    """Per-model request extras that keep reasoning models fast and stop their
    hidden reasoning from eating the max_tokens budget."""
    if provider == "groq" and model.startswith("openai/gpt-oss"):
        return {"reasoning_effort": "low"}
    if provider == "nvidia":
        # Nemotron / MiniMax templates read `enable_thinking`; older ones read
        # `thinking`. Unknown template kwargs are ignored, so send both.
        return {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    return None


def is_permanent_error(msg: str) -> bool:
    """True for errors that retrying can never fix: bad key, no credit, or a
    model that does not exist / was retired. NVIDIA's plain 404 (model briefly
    unavailable), 503 (workers busy), 429 and timeouts stay transient."""
    low = msg.lower()
    if any(code in msg for code in ("Error code: 401", "Error code: 402",
                                    "Error code: 403", "Error code: 410")):
        return True
    return any(s in low for s in ("model_not_found", "does not exist",
                                  "end of life", "decommissioned",
                                  "invalid api key", "invalid_api_key"))


def explain_error(msg: str) -> str:
    """Short, user-facing explanation of a provider error string."""
    low = msg.lower()
    if "Error code: 401" in msg or "invalid api key" in low or "invalid_api_key" in low:
        return "the API key was rejected (check it was pasted fully, no spaces)"
    if "model_not_found" in low or "does not exist" in low:
        return "this model is no longer offered by the provider; pick another model"
    if "Error code: 410" in msg or "end of life" in low:
        return "this model has been retired by the provider"
    if "Error code: 429" in msg or "rate limit" in low:
        return "rate limit reached; wait a minute and retry"
    return msg[:160]


def _retry_after_seconds(msg: str) -> Optional[float]:
    """Parse Groq's rate-limit hint ("try again in 7.5s" / "in 1m2.3s")."""
    m = re.search(r"try again in (?:(\d+)m)?([\d.]+)s", msg)
    if not m:
        return None
    return int(m.group(1) or 0) * 60 + float(m.group(2))


def list_groq_models(api_key: str) -> Tuple[Optional[List[str]], Optional[str]]:
    """Check a Groq key and list the chat models it can use.

    Returns (models, None) on success, ordered recommended-first, or
    (None, reason) when the key is rejected or Groq is unreachable."""
    from openai import OpenAI
    try:
        client = OpenAI(api_key=api_key.strip(), base_url=PROVIDERS["groq"]["base_url"],
                        max_retries=0, timeout=15.0)
        ids = [m.id for m in client.models.list().data]
    except Exception as e:
        return None, explain_error(str(e))
    chat = [i for i in ids if not any(t in i.lower() for t in _GROQ_NON_CHAT)]
    preferred = [m for m in GROQ_RECOMMENDED if m in chat]
    # If none of the recommended models survive a future retirement, fall back to
    # whatever chat models the key can reach rather than a dead hard-coded list.
    return (preferred or sorted(chat)), None


class LLMPool:
    """Round-robin pool of OpenAI-compatible providers with failover."""

    def __init__(self, provider_keys: List[Tuple[str, str]],
                 model_overrides: Dict[str, str] = None, rotate: bool = True,
                 attempts_per_provider: int = 1):
        """
        Args:
            provider_keys: list of (provider_name, api_key) to include in the pool.
            model_overrides: optional {provider_name: model_id} to override defaults.
            rotate: True = round-robin across providers (spread load). False = always
                    try the FIRST provider (primary), only fall through to the next on
                    failure (primary + fallback).
            attempts_per_provider: how many times to retry each provider (with
                    exponential backoff) on TRANSIENT errors (503/429/404/timeout/empty)
                    before moving to the next provider. Higher = accuracy-first (keep
                    trying the strong model until it responds).
        """
        self.rotate = rotate
        self.attempts_per_provider = max(1, attempts_per_provider)
        from openai import OpenAI
        model_overrides = model_overrides or {}
        self.entries = []  # list of (name, client, model)
        for name, key in provider_keys:
            if not key or name not in PROVIDERS:
                continue
            cfg = PROVIDERS[name]
            # max_retries=0: fail fast so the pool's own failover moves to the next
            # provider immediately instead of the SDK sleeping on 429 backoff.
            # Timeout tuned so a slow/hung provider fails fast enough to fall back
            # to the fallback provider without a long stall.
            # .strip(): a pasted key often carries a trailing space/newline, which
            # Groq/NVIDIA reject as 401 "Invalid API Key".
            client = OpenAI(api_key=key.strip(), base_url=cfg["base_url"],
                            max_retries=0, timeout=60.0)
            model = model_overrides.get(name, cfg["model"])
            self.entries.append((name, client, model, extra_body_for(name, model)))
        self._i = 0
        self.down = {}  # circuit breaker: provider index -> why it was disabled

    def __bool__(self):
        return len(self.entries) > 0

    @property
    def provider_names(self) -> List[str]:
        return [entry[0] for entry in self.entries]

    def chat(self, messages, temperature: float = 0.7, max_tokens: int = 2048) -> str:
        """Send a chat request. Providers are tried in order (primary first when
        rotate=False). Each provider is retried up to `attempts_per_provider` times on
        TRANSIENT errors (503/429/404/timeout/empty) with exponential backoff before
        falling through to the next provider. PERMANENT errors (bad key, no credit,
        retired/unknown model; see is_permanent_error) disable a provider via the
        circuit breaker. Calls are strictly sequential."""
        if not self.entries:
            return "Error: no API providers configured. Paste at least one key."

        n = len(self.entries)
        errors = []
        start = (self._i % n) if self.rotate else 0

        for step in range(n):
            idx = (start + step) % n
            if idx in self.down:
                errors.append(self.down[idx])  # keep the real reason in the message
                continue
            name, client, model, extra_body = self.entries[idx]
            print(f"[LLMPool] calling {name} ({model})...", flush=True)

            # Retry THIS provider up to attempts_per_provider times on transient errors.
            for attempt in range(self.attempts_per_provider):
                try:
                    kwargs = dict(model=model, messages=messages,
                                  temperature=temperature, max_tokens=max_tokens)
                    if extra_body:
                        kwargs["extra_body"] = extra_body
                    resp = client.chat.completions.create(**kwargs)
                    m = resp.choices[0].message
                    # Reasoning models (e.g. DeepSeek) may return the answer in
                    # reasoning_content when content is empty.
                    content = m.content or getattr(m, "reasoning_content", None) \
                        or getattr(m, "reasoning", None)
                    if content:
                        if self.rotate:
                            self._i = idx + 1  # next round-robin call moves on
                        return content
                    errors.append(f"{name}: empty response")  # transient
                except Exception as e:
                    msg = str(e)
                    print(f"[LLMPool] {name} ({model}) error: {msg[:200]}", flush=True)
                    # Bad key / no credit / retired or unknown model can never
                    # succeed on retry: disable this provider and fall through now.
                    # NVIDIA's plain 404 (model briefly unavailable), 503, 429 and
                    # timeouts stay transient and are retried below.
                    if is_permanent_error(msg):
                        reason = f"{name} ({model}): {explain_error(msg)}"
                        errors.append(reason)
                        self.down[idx] = reason
                        break  # don't retry a permanently-failed provider
                    errors.append(f"{name}: {msg[:70]}")
                    hinted = _retry_after_seconds(msg)
                else:
                    hinted = None
                # Transient failure: back off, then retry the same provider.
                if attempt < self.attempts_per_provider - 1:
                    wait = min(25.0, 2.0 * (1.6 ** attempt))  # 2, 3.2, 5.1, ... cap 25s
                    if hinted:  # Groq 429s say "try again in 7.5s": honour it
                        wait = min(30.0, max(wait, hinted + 0.5))
                    print(f"[LLMPool] {name} transient failure; retry "
                          f"{attempt + 2}/{self.attempts_per_provider} in {wait:.0f}s")
                    time.sleep(wait)
            # Exhausted this provider's attempts (or it was disabled) -> next provider.

        return "Error: all providers failed — " + " | ".join(errors[-5:])
