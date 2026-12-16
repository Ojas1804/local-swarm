"""Structured output schemas for agent results (Milestone 7).

Agents primarily return free-form text, but machine-to-machine handoffs
are more predictable when outputs carry a validated structured form:
a summary, discrete findings (claims with evidence), conclusions, and
uncertainties. This module defines those schemas plus helpers to parse
JSON (raw, fenced, or embedded in prose) out of agent text output and
validate it with Pydantic.
"""

from __future__ import annotations

import json
import re
from typing import Optional

from pydantic import BaseModel, Field, ValidationError


class ResultParseError(ValueError):
    """Raised when text cannot be parsed/validated as a StructuredOutput."""


class Evidence(BaseModel):
    """A piece of supporting evidence for a finding."""

    source: str = Field(default="", description="Where the evidence came from.")
    reference: str = Field(default="", description="Pointer to the source (URL, file, section...).")
    quote: str = Field(default="", description="The supporting excerpt or statement.")


class Finding(BaseModel):
    """A single claim made by an agent, with confidence and evidence."""

    claim: str = Field(..., description="The claim being made.")
    confidence: float = Field(
        default=1.0, ge=0.0, le=1.0, description="Confidence in the claim, 0.0-1.0."
    )
    evidence: list[Evidence] = Field(
        default_factory=list, description="Supporting evidence for the claim."
    )
    contradicts: list[str] = Field(
        default_factory=list,
        description="Claims (by text) this finding contradicts.",
    )


class StructuredOutput(BaseModel):
    """The validated structured form of an agent's output."""

    summary: str = Field(default="", description="Short summary of the output.")
    findings: list[Finding] = Field(
        default_factory=list, description="Discrete claims with evidence."
    )
    conclusions: list[str] = Field(
        default_factory=list, description="Conclusions drawn by the agent."
    )
    uncertainties: list[str] = Field(
        default_factory=list, description="Known unknowns or caveats."
    )


def normalize_claim(claim: str) -> str:
    """Normalize a claim for duplicate/contradiction comparison.

    Lowercases, collapses whitespace, and strips trailing punctuation so
    that superficially different phrasings of the same claim compare equal.
    """
    normalized = re.sub(r"\s+", " ", claim.strip().lower())
    return normalized.rstrip(".!").strip()


def _extract_json_candidate(text: str) -> Optional[str]:
    """Extract the most likely JSON object substring from text.

    Prefers a ```json fenced block; otherwise spans from the first '{'
    to the last '}'. Returns None when no candidate exists.
    """
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return fence.group(1)

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return text[start : end + 1]
    return None


def parse_structured_output(text: str) -> StructuredOutput:
    """Parse and validate structured output from agent text.

    Args:
        text: Raw agent output, possibly containing a JSON object.

    Returns:
        The validated StructuredOutput.

    Raises:
        ResultParseError: If no JSON object is found, JSON is malformed,
            or the payload fails schema validation.
    """
    if not text or not text.strip():
        raise ResultParseError("Empty output cannot be parsed as structured output")

    candidate = _extract_json_candidate(text)
    if candidate is None:
        raise ResultParseError("No JSON object found in output")

    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ResultParseError(f"Malformed JSON in output: {exc}") from exc

    if not isinstance(data, dict):
        raise ResultParseError(
            f"Structured output must be a JSON object, got {type(data).__name__}"
        )

    try:
        return StructuredOutput.model_validate(data)
    except ValidationError as exc:
        raise ResultParseError(f"Structured output failed validation: {exc}") from exc


def try_parse_structured_output(text: str) -> Optional[StructuredOutput]:
    """Best-effort parse: return the StructuredOutput or None if unparseable."""
    try:
        return parse_structured_output(text)
    except ResultParseError:
        return None
