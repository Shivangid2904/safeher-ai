"""
SafeHer AI — Milestone 9
backend/core/extraction.py

Structured incident extraction from free-text report descriptions.

Design principles
-----------------
  • The ORIGINAL description is always preserved on the report row —
    extraction output is derived metadata only.
  • Extraction NEVER invents coordinates, dates, severity or verification
    state.  Anything not explicitly stated is NULL or listed under
    missing_information.
  • Two engines share one Pydantic contract:
      - RuleBasedExtractor  — deterministic keyword/regex extraction,
        always available, no external dependency.
      - LLMExtractor        — protocol for a future LLM provider; every
        response is validated through the same Pydantic schema and
        malformed output / provider failure raises ExtractionError
        instead of producing partial garbage.
  • No LLM provider is wired in yet: selecting one introduces an API key
    and recurring cost, which requires explicit approval (see
    research/milestone_9_implementation_report.md).

Public API
----------
extract_incident(description, engine=None) -> ExtractedIncident
class ExtractionError(Exception)
"""

from __future__ import annotations

import logging
import re
from typing import Literal, Protocol

from pydantic import BaseModel, Field, field_validator

logger = logging.getLogger(__name__)

# Canonical categories — MUST stay in sync with api/reports.py VALID_CATEGORIES.
INCIDENT_CATEGORIES = (
    "harassment",
    "stalking",
    "poor_lighting",
    "road_hazard",
    "unsafe_area",
    "suspicious_activity",
)


# ---------------------------------------------------------------------------
# Pydantic schema
# ---------------------------------------------------------------------------

class ExtractedIncident(BaseModel):
    """
    Structured extraction result.  Every field is either explicitly
    evidenced or NULL/empty — nothing is inferred beyond keyword evidence.
    """

    category: Literal[
        "harassment", "stalking", "poor_lighting", "road_hazard",
        "unsafe_area", "suspicious_activity",
    ] | None = Field(
        default=None,
        description="Normalised incident category, or NULL when unclear.",
    )

    summary: str | None = Field(
        default=None,
        description="Short restatement of the incident (max ~200 chars).",
    )

    severity_estimate: int | None = Field(
        default=None,
        ge=1, le=5,
        description="1-5 ONLY when the text explicitly supports a severity; else NULL.",
    )

    occurrence_time_text: str | None = Field(
        default=None,
        description="Verbatim time expression found in the text, or NULL.",
    )

    environmental_conditions: list[str] = Field(
        default_factory=list,
        description="Explicitly mentioned conditions (weather, darkness, crowd).",
    )

    infrastructure_problems: list[str] = Field(
        default_factory=list,
        description="Explicitly mentioned infrastructure issues (lights, footpath, road).",
    )

    safety_concerns: list[str] = Field(
        default_factory=list,
        description="Explicitly stated safety worries in the reporter's words.",
    )

    confidence: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="Extractor-reported confidence in the structured fields.",
    )

    missing_information: list[str] = Field(
        default_factory=list,
        description="Fields the extractor could not determine — kept explicit.",
    )

    evidence: dict[str, str] = Field(
        default_factory=dict,
        description="field_name -> verbatim supporting text span.",
    )

    model_config = {"extra": "forbid"}

    @field_validator("summary")
    @classmethod
    def _truncate_summary(cls, v):
        if v is not None and len(v) > 200:
            return v[:197] + "..."
        return v


class ExtractionError(Exception):
    """Raised when an extractor returns malformed output or fails."""


# ---------------------------------------------------------------------------
# Engine protocol
# ---------------------------------------------------------------------------

class ExtractionEngine(Protocol):
    name: str

    def extract(self, description: str) -> dict:
        """Return a dict that MUST validate as ExtractedIncident."""
        ...


# ---------------------------------------------------------------------------
# Rule-based extractor (default, deterministic, no external deps)
# ---------------------------------------------------------------------------

# Keyword -> canonical category.  First matching group wins; ordering puts
# the most specific signals first.
_CATEGORY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("harassment", (
        "harass", "catcall", "eve-teas", "eve teas", "molest", "grop",
        "passing remarks", "inappropriate comment", "whistle",
    )),
    ("stalking", (
        "follow", "following", "tailing", "watching", "loitering near",
        "shadowing", "camping",
    )),
    ("poor_lighting", (
        "streetlight", "street light", "lighting", "light", "dark",
        "dim ", "pitch black", "lamp", "floodlight", "lantern",
    )),
    ("road_hazard", (
        "pothole", "pot hole", "broken road", "cracked", "debris",
        "obstruction", "footpath broken", "sidewalk", "manhole",
        "construction", "digging", "uneven",
    )),
    ("unsafe_area", (
        "unsafe", "dangerous", "isolated", "abandoned", "no people",
        "empty stretch", "high crime", "risky",
    )),
    ("suspicious_activity", (
        "suspicious", "sketchy", "strange", "unknown person", "unidentified",
        "weird", "intoxicated", "drunk", "argument", "fight", "vehicle",
        "loitering",
    )),
]

_ENV_KEYWORDS = (
    "night", "evening", "dark", "rain", "storm", "fog", "summer", "winter",
    "crowded", "empty", "isolated", "alone",
)

_INFRA_KEYWORDS = (
    "streetlight", "street light", "light", "lamp", "footpath", "sidewalk",
    "pothole", "road", "bridge", "underpass", "alley", "lane", "signage",
    "camera", "gate", "fence", "rail",
)

_TIME_PATTERN = re.compile(
    r"\b(?:around|about|at|since|during|in)\s+"
    r"(?:\d{1,2}(?::\d{2})?\s*(?:am|pm)|noon|midnight|morning|afternoon|"
    r"evening|night|\d{1,2}\s*o'?clock)\b"
    r"|\b(?:last|yesterday|today|tonight|early|late)\s+"
    r"(?:night|morning|evening|afternoon)\b"
    r"|\b\d{1,2}:\d{2}\s*(?:am|pm)?\b",
    re.IGNORECASE,
)

_SEVERITY_STRONG = re.compile(r"\b(?:very|extremely|seriously|gravely)\b", re.I)
_SEVERITY_WORDS = {
    "minor": 1, "small": 1, "little": 1,
    "moderate": 3,
    "serious": 4, "severe": 4, "major": 4,
    "critical": 5, "extreme": 5, "terrifying": 5, "horrific": 5,
}


def _first_match(text_lower: str, keywords: tuple[str, ...]) -> str | None:
    for kw in keywords:
        idx = text_lower.find(kw)
        if idx != -1:
            return text_lower[max(0, idx - 20): idx + len(kw) + 20].strip()
    return None


def _all_matches(text_lower: str, keywords: tuple[str, ...]) -> list[str]:
    found = []
    for kw in keywords:
        if kw in text_lower:
            found.append(kw.strip())
    return found


class RuleBasedExtractor:
    """Deterministic keyword/regex extractor — the always-available engine."""

    name = "rules-v1"

    def extract(self, description: str) -> dict:
        text = (description or "").strip()
        if not text:
            raise ExtractionError("description is empty")

        lowered = " " + text.lower() + " "
        evidence: dict[str, str] = {}
        missing: list[str] = []

        # ── category ──────────────────────────────────────────────────
        category = None
        for cat, kws in _CATEGORY_KEYWORDS:
            span = _first_match(lowered, kws)
            if span:
                category = cat
                evidence["category"] = span
                break
        if category is None:
            missing.append("category")

        # ── summary: first sentence, truncated ────────────────────────
        first_sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
        summary = first_sentence.strip() or None
        if summary:
            evidence["summary"] = summary[:120]

        # ── severity: explicit words only ─────────────────────────────
        severity = None
        for word, val in _SEVERITY_WORDS.items():
            if re.search(rf"\b{word}\b", lowered):
                severity = val
                evidence["severity_estimate"] = word
                break
        else:
            # intensifier without a severity word → still ambiguous, skip
            pass
        if severity is None:
            missing.append("severity_estimate")

        # ── occurrence time: verbatim mention only ────────────────────
        time_match = _TIME_PATTERN.search(text)
        occurrence_time_text = time_match.group(0).strip() if time_match else None
        if occurrence_time_text:
            evidence["occurrence_time_text"] = occurrence_time_text
        else:
            missing.append("occurrence_time_text")

        # ── conditions / infrastructure / concerns ────────────────────
        env = _all_matches(lowered, _ENV_KEYWORDS)
        infra = _all_matches(lowered, _INFRA_KEYWORDS)
        concerns = _all_matches(lowered, (
            "unsafe", "scared", "afraid", "worried", "dangerous",
            "unsafe for", "not safe", "risky",
        ))
        if env:
            evidence["environmental_conditions"] = ", ".join(env[:5])
        if infra:
            evidence["infrastructure_problems"] = ", ".join(infra[:5])
        if concerns:
            evidence["safety_concerns"] = ", ".join(concerns[:5])
        if not env:
            missing.append("environmental_conditions")
        if not infra:
            missing.append("infrastructure_problems")
        if not concerns:
            missing.append("safety_concerns")

        # ── confidence: heuristic — more evidence → higher ────────────
        evidence_count = sum(1 for k in (
            "category", "summary", "severity_estimate",
            "occurrence_time_text", "environmental_conditions",
            "infrastructure_problems", "safety_concerns",
        ) if k in evidence)
        confidence = round(min(0.95, 0.3 + 0.09 * evidence_count), 2)

        return {
            "category": category,
            "summary": summary,
            "severity_estimate": severity,
            "occurrence_time_text": occurrence_time_text,
            "environmental_conditions": env,
            "infrastructure_problems": infra,
            "safety_concerns": concerns,
            "confidence": confidence,
            "missing_information": missing,
            "evidence": evidence,
        }


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def extract_incident(description: str, engine: ExtractionEngine | None = None) -> ExtractedIncident:
    """
    Extract structured incident fields from a description.

    `engine` may be any object implementing ExtractionEngine.extract().
    Its raw dict output is ALWAYS validated through ExtractedIncident —
    malformed responses raise ExtractionError rather than propagating.
    """
    engine = engine or RuleBasedExtractor()

    try:
        raw = engine.extract(description)
    except ExtractionError:
        raise
    except Exception as exc:
        logger.error("Extraction engine '%s' failed: %s", engine.name, exc)
        raise ExtractionError(f"Extraction engine failed: {exc}") from exc

    if not isinstance(raw, dict):
        raise ExtractionError(
            f"Engine '{engine.name}' returned {type(raw).__name__}, expected dict."
        )

    try:
        return ExtractedIncident.model_validate(raw)
    except Exception as exc:
        logger.error("Engine '%s' output failed schema validation: %s", engine.name, exc)
        raise ExtractionError(f"Malformed extraction output: {exc}") from exc
