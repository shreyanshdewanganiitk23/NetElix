"""
ai_layer/gateway.py — Provider-agnostic LLM gateway.
====================================================
One interface over any OpenAI-compatible provider (Groq / Ollama / DeepSeek /
OpenAI). The model is treated as untrusted: we ask for JSON, parse it against a
Pydantic schema, and retry on failure. If every attempt fails the caller falls
back to a deterministic template (fallback.py) — the system never returns
malformed or ungrounded output.

No provider-native structured-output feature is required; JSON validity is
guaranteed by our own validate-and-retry loop, so a small free model works.
"""
from __future__ import annotations

import json
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from . import config

T = TypeVar("T", bound=BaseModel)


class GatewayError(RuntimeError):
    """Raised when generation fails after all retries (caller should fall back)."""


def _client():
    # Imported lazily so the rest of the layer imports without the openai package.
    from openai import OpenAI

    spec = config.active_provider()
    return OpenAI(
        base_url=spec.base_url,
        api_key=config.api_key(),
        timeout=config.REQUEST_TIMEOUT_S,
    )


def provider_tag() -> str:
    return f"{config.active_provider().name}:{config.active_model()}"


def _extract_json(text: str) -> dict:
    """Tolerant JSON extraction — light models sometimes wrap JSON in prose/fences."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object found in model output")
    return json.loads(text[start : end + 1])


def generate_structured(system_prompt: str, user_prompt: str, schema: Type[T]) -> T:
    """
    Call the active provider and return a validated instance of `schema`.
    Retries with the validation error appended to the prompt so the model can
    self-correct. Raises GatewayError after config.MAX_JSON_RETRIES failures.
    """
    spec = config.active_provider()
    client = _client()
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    kwargs = dict(model=config.active_model(), temperature=config.TEMPERATURE,
                  max_tokens=config.MAX_TOKENS)
    if spec.supports_json_mode:
        kwargs["response_format"] = {"type": "json_object"}

    last_err = None
    for attempt in range(config.MAX_JSON_RETRIES + 1):
        try:
            resp = client.chat.completions.create(messages=messages, **kwargs)
            raw = resp.choices[0].message.content or ""
            obj = _extract_json(raw)
            return schema.model_validate(obj)
        except (ValidationError, ValueError, json.JSONDecodeError) as e:
            last_err = e
            # Feed the failure back so the model repairs its output.
            messages.append({"role": "assistant", "content": raw if "raw" in dir() else ""})
            messages.append({
                "role": "user",
                "content": (
                    "Your previous response was not valid against the required schema. "
                    f"Error: {str(e)[:600]}. Return ONLY a corrected JSON object."
                ),
            })
        except Exception as e:  # network / auth / provider errors — do not retry blindly
            raise GatewayError(f"{provider_tag()} request failed: {e}") from e

    raise GatewayError(
        f"{provider_tag()} produced invalid JSON after "
        f"{config.MAX_JSON_RETRIES + 1} attempts: {last_err}"
    )


def health_check() -> dict:
    """Cheap connectivity probe. Returns {ok, provider, model, detail}."""
    try:
        client = _client()
        resp = client.chat.completions.create(
            model=config.active_model(),
            messages=[{"role": "user", "content": "reply with the single word: ok"}],
            max_tokens=5,
            temperature=0.0,
        )
        return {"ok": True, "provider": provider_tag(),
                "detail": (resp.choices[0].message.content or "").strip()}
    except Exception as e:
        return {"ok": False, "provider": provider_tag(), "detail": str(e)}
