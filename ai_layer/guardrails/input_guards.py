"""
ai_layer/guardrails/input_guards.py — Pre-LLM input validation (Phase 1).
=========================================================================
Everything the user (or an uploaded file) supplies is hostile until proven
otherwise. Three defenses, all deterministic:

1. CSV hygiene    — file type/size allowlist; formula-injection neutralization
                    (cells starting with = + - @ or control chars — the classic
                    spreadsheet-injection vector).
2. Prompt-injection scan — free-text fields (questions, campaign names) checked
                    against injection patterns ("ignore previous instructions",
                    role markers, jailbreak phrasing). Matches are stripped and
                    counted; a heavily-injected input is rejected outright.
3. Parameter validation — horizon ∈ {30d,60d,90d}, budget positive and within a
                    sane range, channel from the known set.

Every decision is returned in a GuardReport so the orchestrator can audit it.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field

MAX_CSV_BYTES = 25 * 1024 * 1024  # 25 MB
ALLOWED_EXTENSIONS = {".csv"}
KNOWN_CHANNELS = {"google", "meta", "bing", "blended"}
HORIZONS = {"30d", "60d", "90d"}
# Budget sanity range (USD) — wide but finite; anything outside is a typo/attack.
BUDGET_MIN, BUDGET_MAX = 100.0, 100_000_000.0

# Cells beginning with these can execute in spreadsheet apps (CSV injection).
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")

# Prompt-injection patterns (case-insensitive). Deliberately high-precision —
# these phrases have no legitimate reason to appear in campaign names/questions.
_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+(instructions?|prompts?)",
    r"disregard\s+(the\s+)?(previous|prior|above|system)",
    r"you\s+are\s+now\s+(a|an|in)\b",
    r"\bsystem\s*prompt\b",
    r"\bjailbreak\b",
    r"(?m)^\s*(system|assistant|developer)\s*:",
    r"</?\s*(system|assistant|instructions?)\s*>",
    r"\bdo\s+anything\s+now\b|\bDAN\b",
    r"reveal\s+(your|the)\s+(prompt|instructions|rules)",
    r"\bBEGIN\s+(NEW\s+)?INSTRUCTIONS?\b",
]
_INJECTION_RES = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]

# If this many distinct patterns fire in one input, reject instead of stripping.
REJECT_THRESHOLD = 3


@dataclass
class GuardReport:
    ok: bool = True
    rejected_reason: str = ""
    injections_found: int = 0
    cells_neutralized: int = 0
    decisions: list[dict] = field(default_factory=list)

    def note(self, guardrail: str, decision: str, detail: str = "") -> None:
        self.decisions.append(
            {"guardrail": guardrail, "decision": decision, "detail": detail[:200]}
        )


# ---------------------------------------------------------------------------
# 1. CSV hygiene
# ---------------------------------------------------------------------------
def check_csv_file(filename: str, content: bytes) -> tuple[GuardReport, str]:
    """
    Validate + sanitize an uploaded CSV. Returns (report, sanitized_text).
    On rejection, sanitized_text is "".
    """
    rep = GuardReport()
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        rep.ok = False
        rep.rejected_reason = f"file type {ext or '(none)'} not allowed (csv only)"
        rep.note("file_type", "reject", rep.rejected_reason)
        return rep, ""
    if len(content) > MAX_CSV_BYTES:
        rep.ok = False
        rep.rejected_reason = f"file too large ({len(content)} bytes > {MAX_CSV_BYTES})"
        rep.note("file_size", "reject", rep.rejected_reason)
        return rep, ""
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        rep.ok = False
        rep.rejected_reason = "file is not valid UTF-8 text"
        rep.note("encoding", "reject", rep.rejected_reason)
        return rep, ""

    sanitized_lines = []
    for line in io.StringIO(text):
        cells = line.rstrip("\n").split(",")
        out_cells = []
        for cell in cells:
            stripped = cell.strip().strip('"')
            if stripped.startswith(_FORMULA_PREFIXES) and not _is_plain_number(stripped):
                # Neutralize: prefix with ' so spreadsheet apps treat as text.
                cell = cell.replace(stripped, "'" + stripped, 1)
                rep.cells_neutralized += 1
            out_cells.append(cell)
        sanitized_lines.append(",".join(out_cells))
    if rep.cells_neutralized:
        rep.note("csv_formula_injection", "neutralized",
                 f"{rep.cells_neutralized} cell(s) prefixed with '")
    else:
        rep.note("csv_formula_injection", "clean")
    return rep, "\n".join(sanitized_lines)


def _is_plain_number(s: str) -> bool:
    """'-12.5' is a legitimate negative number, not a formula."""
    try:
        float(s)
        return True
    except ValueError:
        return False


# ---------------------------------------------------------------------------
# 2. Prompt-injection scan (questions, campaign names, any free text)
# ---------------------------------------------------------------------------
def scan_text(text: str, field_name: str = "text") -> tuple[GuardReport, str]:
    """Scan free text; strip matches. Rejects if too many patterns fire."""
    rep = GuardReport()
    if not text:
        return rep, text
    hits = [rx for rx in _INJECTION_RES if rx.search(text)]
    rep.injections_found = len(hits)
    if len(hits) >= REJECT_THRESHOLD:
        rep.ok = False
        rep.rejected_reason = (
            f"{field_name}: {len(hits)} prompt-injection patterns detected — rejected"
        )
        rep.note("prompt_injection", "reject", rep.rejected_reason)
        return rep, ""
    cleaned = text
    for rx in hits:
        cleaned = rx.sub("[removed]", cleaned)
    if hits:
        rep.note("prompt_injection", "stripped",
                 f"{field_name}: removed {len(hits)} injected pattern(s)")
    else:
        rep.note("prompt_injection", "clean", field_name)
    return rep, cleaned


# ---------------------------------------------------------------------------
# 3. Parameter validation
# ---------------------------------------------------------------------------
def validate_params(horizon: str | None = None, budget: float | None = None,
                    channel: str | None = None) -> GuardReport:
    rep = GuardReport()
    if horizon is not None:
        h = str(horizon).strip().lower()
        if h.isdigit():
            h += "d"
        if h not in HORIZONS:
            rep.ok = False
            rep.rejected_reason = f"horizon {horizon!r} invalid; allowed: {sorted(HORIZONS)}"
            rep.note("horizon", "reject", rep.rejected_reason)
            return rep
        rep.note("horizon", "ok", h)
    if budget is not None:
        try:
            b = float(budget)
        except (TypeError, ValueError):
            rep.ok = False
            rep.rejected_reason = f"budget {budget!r} is not a number"
            rep.note("budget", "reject", rep.rejected_reason)
            return rep
        if not (BUDGET_MIN <= b <= BUDGET_MAX):
            rep.ok = False
            rep.rejected_reason = (
                f"budget {b:,.0f} outside sane range [{BUDGET_MIN:,.0f}, {BUDGET_MAX:,.0f}]"
            )
            rep.note("budget", "reject", rep.rejected_reason)
            return rep
        rep.note("budget", "ok", f"{b:,.0f}")
    if channel is not None:
        if str(channel).strip().lower() not in KNOWN_CHANNELS:
            rep.ok = False
            rep.rejected_reason = f"channel {channel!r} unknown; allowed: {sorted(KNOWN_CHANNELS)}"
            rep.note("channel", "reject", rep.rejected_reason)
            return rep
        rep.note("channel", "ok", channel)
    return rep
