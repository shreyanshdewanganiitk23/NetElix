"""
ai_layer — AI Decision-Intelligence layer for the NetElix forecasting system.

A thin, heavily-guarded translation layer that turns forecasting / budget-sim
outputs into grounded, structured business narratives. Provider-agnostic and
free-model-first (Groq / Ollama / DeepSeek / OpenAI). The LLM never computes a
number or touches raw data — it narrates verified evidence and every claim is
validated before it ships. Runs fully keyless via the deterministic fallback.

Layout (see docs/ai_layer_implementation_plan.md):
  Phase 0  config, schemas, evidence, gateway, fallback
  Phase 1  tools (typed registry + budget what-if), input guards, audit
  Phase 2  output guards, explainability, prompts, orchestrator, run_ai CLI
  Phase 3  evals (golden set + red team), metrics
"""
__all__ = [
    "config", "schemas", "evidence", "gateway", "fallback",
    "tools", "audit", "metrics", "explainability", "prompts", "orchestrator",
]
