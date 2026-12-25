"""Deterministic request classifier.

Classifies user requests into categories using transparent rules
(keywords and patterns) without invoking an LLM. Returns a confidence
score so the router can decide whether to use deterministic routing
or fall back to LLM-based classification.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional


@dataclass
class ClassificationResult:
    """Result of classifying a request."""

    category: str
    confidence: float  # 0.0 to 1.0
    required_capabilities: set[str]
    is_multi_step: bool
    reasoning: str


class Classifier:
    """Deterministic classifier for user requests.

    Uses keyword and pattern matching to categorize requests into
    predefined categories. Each category maps to required agent
    capabilities and a flag indicating whether the request likely
    needs multiple steps.
    """

    # Category definitions: (keywords, capabilities, is_multi_step, weight)
    _CATEGORIES = [
        (
            "coding",
            ["code", "program", "function", "script", "debug", "implement",
             "write code", "refactor", "python", "javascript", "typescript"],
            {"coding", "code_generation", "debugging"},
            False,
            1.0,
        ),
        (
            "research",
            ["research", "find", "search", "gather", "information", "lookup",
             "investigate", "source", "evidence", "fact"],
            {"research", "information_gathering", "summarization"},
            False,
            0.9,
        ),
        (
            "analysis",
            ["analyze", "comparison", "compare", "evaluate", "assess",
             "reasoning", "conclusion", "trade-off", "implication"],
            {"analysis", "reasoning"},
            True,
            0.9,
        ),
        (
            "validation",
            ["validate", "test", "check", "verify", "error", "bug", "issue",
             "correctness", "review"],
            {"validation", "testing", "error_detection"},
            False,
            0.85,
        ),
        (
            "planning",
            ["plan", "steps", "break down", "decompose", "workflow", "pipeline",
             "multi-step", "stages"],
            {"planning", "reasoning"},
            True,
            0.8,
        ),
    ]

    # Multi-step indicators: requests that likely need multiple tasks
    _MULTI_STEP_PATTERNS = [
        r"\b(and|then|after|followed by|next)\b",
        r"\b(first|second|finally|lastly)\b",
        r"\b(multiple|several|various|different)\b",
        r"\b(compare|contrast|evaluate|assess)\b.*\b(with|against|versus|vs)\b",
    ]

    # General fallback: requests that don't match any category well
    _GENERAL_KEYWORDS = ["help", "explain", "what", "how", "why", "can you"]

    def classify(self, request: str) -> ClassificationResult:
        """Classify a user request.

        Args:
            request: The user's request text.

        Returns:
            A ClassificationResult with category, confidence, required
            capabilities, multi-step flag, and reasoning.
        """
        request_lower = request.lower()
        request_words = set(re.findall(r"\w+", request_lower))

        best_category = "general"
        best_confidence = 0.0
        best_capabilities: set[str] = set()
        best_multi_step = False
        best_reasoning = "No specific category matched; using general fallback."

        for category, keywords, capabilities, is_multi_step, weight in self._CATEGORIES:
            matches = sum(
                1 for kw in keywords if kw.lower() in request_lower
            )
            if matches == 0:
                continue

            # Confidence: base for first match, boost per additional match,
            # capped at 1.0, weighted by category reliability
            confidence = min(0.5 + 0.15 * (matches - 1), 1.0) * weight

            if confidence > best_confidence:
                best_category = category
                best_confidence = confidence
                best_capabilities = set(capabilities)
                best_multi_step = is_multi_step
                best_reasoning = (
                    f"Matched {matches} keyword(s) for '{category}' category"
                )

        # Check for multi-step indicators even if not flagged by category.
        # General fallback requests are never treated as multi-step based
        # on keyword patterns alone — they go through the tool-enabled
        # fallback path instead.
        if not best_multi_step and best_category != "general":
            for pattern in self._MULTI_STEP_PATTERNS:
                if re.search(pattern, request_lower):
                    best_multi_step = True
                    best_reasoning += "; multi-step indicators detected"
                    break

        # General fallback boost
        if best_confidence < 0.3:
            general_matches = sum(
                1 for kw in self._GENERAL_KEYWORDS if kw in request_lower
            )
            if general_matches > 0:
                best_category = "general"
                best_confidence = min(general_matches / len(self._GENERAL_KEYWORDS) + 0.2, 0.5)
                best_capabilities = {"reasoning"}
                best_reasoning = "General request matched fallback keywords."

        return ClassificationResult(
            category=best_category,
            confidence=round(best_confidence, 2),
            required_capabilities=best_capabilities,
            is_multi_step=best_multi_step,
            reasoning=best_reasoning,
        )