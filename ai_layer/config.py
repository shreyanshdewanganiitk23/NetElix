"""
ai_layer/config.py — Provider-agnostic LLM configuration.
=========================================================
The AI Decision-Intelligence layer runs on *free / light* models by default and
is provider-swappable through a single OpenAI-compatible interface. Only three
things change between providers: base_url, model id, and the API key env var —
everything downstream (gateway, guardrails, orchestrator) is identical.

Select the provider with the PROVIDER env var (default: "groq"). Put secrets in
ai_layer/.env (see .env.example). Nothing here calls a network.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

# Load ai_layer/.env if python-dotenv is available (optional dependency).
try:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except Exception:
    pass


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    base_url: str
    default_model: str
    api_key_env: str
    # Whether the provider reliably honours response_format={"type":"json_object"}.
    # When False the gateway relies on prompt-instructed JSON + validate-and-retry.
    supports_json_mode: bool


# All providers speak the OpenAI-compatible Chat Completions API. Free-first.
PROVIDERS: dict[str, ProviderSpec] = {
    # Groq — free tier, very fast, hosted Llama/DeepSeek/Qwen. Default.
    "groq": ProviderSpec(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        default_model="llama-3.3-70b-versatile",
        api_key_env="GROQ_API_KEY",
        supports_json_mode=True,
    ),
    # Ollama — fully local, zero-cost, offline. No real key needed.
    "ollama": ProviderSpec(
        name="ollama",
        base_url="http://localhost:11434/v1",
        default_model="llama3.2",
        api_key_env="OLLAMA_API_KEY",  # any non-empty string works
        supports_json_mode=True,
    ),
    # DeepSeek — very cheap hosted, OpenAI-compatible.
    "deepseek": ProviderSpec(
        name="deepseek",
        base_url="https://api.deepseek.com",
        default_model="deepseek-chat",
        api_key_env="DEEPSEEK_API_KEY",
        supports_json_mode=True,
    ),
    # OpenAI — paid fallback.
    "openai": ProviderSpec(
        name="openai",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        api_key_env="OPENAI_API_KEY",
        supports_json_mode=True,
    ),
}


def active_provider() -> ProviderSpec:
    key = os.environ.get("PROVIDER", "groq").strip().lower()
    if key not in PROVIDERS:
        raise ValueError(
            f"Unknown PROVIDER={key!r}. Choose one of: {sorted(PROVIDERS)}"
        )
    return PROVIDERS[key]


def active_model() -> str:
    """MODEL env var overrides the provider default (e.g. a smaller Groq model)."""
    return os.environ.get("MODEL", "").strip() or active_provider().default_model


def api_key() -> str:
    spec = active_provider()
    key = os.environ.get(spec.api_key_env, "").strip()
    if not key:
        # Ollama accepts any string; hosted providers need a real key.
        if spec.name == "ollama":
            return "ollama"
        raise RuntimeError(
            f"Missing API key: set {spec.api_key_env} in ai_layer/.env "
            f"(provider={spec.name})."
        )
    return key


# Generation defaults — light models: low temperature for grounded, terse output.
TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.1"))
MAX_TOKENS = int(os.environ.get("LLM_MAX_TOKENS", "2000"))
REQUEST_TIMEOUT_S = int(os.environ.get("LLM_TIMEOUT_S", "60"))
MAX_JSON_RETRIES = int(os.environ.get("LLM_JSON_RETRIES", "2"))
