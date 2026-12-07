"""API teachers: one call per step, screenshot + reason prompt in, reasoning + label out.

Plain HTTP (httpx) against each provider's current endpoint:
- OpenAI Responses API (`/v1/responses`), reasoning effort set per call.
- Gemini Interactions API (`/v1beta/interactions`), which Gemini 4 models use.
- OpenRouter chat completions, for open-weight models; it reports each call's cost.
Keys come from OPENAI_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY.
"""

from __future__ import annotations

import base64
import os
import time
from dataclasses import dataclass

import httpx

# USD per 1M tokens (input, output); output includes reasoning/thought tokens.
PRICES = {
    "gpt-6.2-sol": (2.0, 10.0),
    "gemini-4-neon": (3.0, 15.0),
}
TIMEOUT_S = 300.0
RETRIES = 3


@dataclass
class TeacherReply:
    text: str
    input_tokens: int
    output_tokens: int  # visible + reasoning
    reasoning_tokens: int
    latency_s: float
    reported_cost_usd: float | None = None  # set when the provider returns the cost

    def cost_usd(self, model: str) -> float:
        if self.reported_cost_usd is not None:
            return self.reported_cost_usd
        price_in, price_out = PRICES[model]
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1e6


def _post(url: str, headers: dict, body: dict) -> dict:
    """POST with retries on rate limits, server errors, timeouts and dropped connections."""
    for attempt in range(RETRIES + 1):
        try:
            response = httpx.post(url, headers=headers, json=body, timeout=TIMEOUT_S)
            if response.status_code not in (429, 500, 502, 503, 504):
                response.raise_for_status()
                return response.json()
            error = f"HTTP {response.status_code}: {response.text[:300]}"
        except httpx.TransportError as exc:  # timeouts, refused or unreachable network
            error = f"{type(exc).__name__}: {exc}"
        if attempt == RETRIES:
            raise RuntimeError(f"{url} failed after {RETRIES + 1} attempts ({error})")
        time.sleep(5 * 2**attempt)
    raise AssertionError("unreachable")


class OpenAITeacher:
    def __init__(self, model: str = "gpt-6.2-sol", effort: str = "high"):
        self.model, self.effort = model, effort
        self.name = f"{model}-{effort}"
        self._key = os.environ["OPENAI_API_KEY"]

    def ask(self, prompt: str, png: bytes) -> TeacherReply:
        image = "data:image/png;base64," + base64.b64encode(png).decode()
        body = {
            "model": self.model,
            "reasoning": {"effort": self.effort},
            "input": [{
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {"type": "input_image", "image_url": image},
                ],
            }],
        }
        start = time.perf_counter()
        data = _post("https://api.openai.com/v1/responses",
                     {"Authorization": f"Bearer {self._key}"}, body)
        text = "".join(
            part["text"]
            for item in data["output"] if item["type"] == "message"
            for part in item["content"] if part["type"] == "output_text"
        )
        usage = data["usage"]
        return TeacherReply(
            text=text,
            input_tokens=usage["input_tokens"],
            output_tokens=usage["output_tokens"],
            reasoning_tokens=usage.get("output_tokens_details", {}).get("reasoning_tokens", 0),
            latency_s=time.perf_counter() - start,
        )


class GeminiTeacher:
    def __init__(self, model: str = "gemini-4-neon", effort: str = "high"):
        self.model, self.thinking_level = model, effort  # Gemini calls it thinking_level
        self.name = f"{model}-{effort}"
        self._key = os.environ["GEMINI_API_KEY"]

    def ask(self, prompt: str, png: bytes) -> TeacherReply:
        body = {
            "model": self.model,
            "input": [
                {"type": "text", "text": prompt},
                {"type": "image", "data": base64.b64encode(png).decode(), "mime_type": "image/png"},
            ],
            "generation_config": {"thinking_level": self.thinking_level},
        }
        headers = {"x-goog-api-key": self._key, "Api-Revision": "2026-05-20"}
        start = time.perf_counter()
        data = _post("https://generativelanguage.googleapis.com/v1beta/interactions", headers, body)
        text = "".join(
            part["text"]
            for step in data.get("steps", []) if step["type"] == "model_output"
            for part in step.get("content", []) if part["type"] == "text"
        )
        usage = data["usage"]
        thoughts = usage.get("total_thought_tokens", 0)
        return TeacherReply(
            text=text,
            input_tokens=usage["total_input_tokens"],
            output_tokens=usage["total_output_tokens"] + thoughts,
            reasoning_tokens=thoughts,
            latency_s=time.perf_counter() - start,
        )


class OpenRouterTeacher:
    def __init__(self, model: str = "qwen/qwen3.8-27b", effort: str = "high"):
        self.model, self.effort = model, effort
        self.name = f"{model.split('/')[-1]}-{effort}"
        self._key = os.environ["OPENROUTER_API_KEY"]

    def ask(self, prompt: str, png: bytes | None) -> TeacherReply:
        """`png=None` sends a text-only prompt."""
        content = [{"type": "text", "text": prompt}]
        if png is not None:
            image = "data:image/png;base64," + base64.b64encode(png).decode()
            content.append({"type": "image_url", "image_url": {"url": image}})
        body = {
            "model": self.model,
            "reasoning": {"effort": self.effort},
            "usage": {"include": True},
            "messages": [{"role": "user", "content": content}],
        }
        start = time.perf_counter()
        data = _post("https://openrouter.ai/api/v1/chat/completions",
                     {"Authorization": f"Bearer {self._key}"}, body)
        usage = data["usage"]
        return TeacherReply(
            text=data["choices"][0]["message"].get("content") or "",
            input_tokens=usage["prompt_tokens"],
            output_tokens=usage["completion_tokens"],
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
            latency_s=time.perf_counter() - start,
            reported_cost_usd=usage.get("cost"),
        )


TEACHERS = {"sol": OpenAITeacher, "neon": GeminiTeacher, "openrouter": OpenRouterTeacher}
