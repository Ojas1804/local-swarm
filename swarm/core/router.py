"""Deterministic router for user requests.

Routes straightforward requests to appropriate agents without invoking
an LLM. Uses the deterministic classifier to categorize requests and
match required capabilities to registered agents. Falls back to
LLM-based classification when confidence is insufficient. Delegates
multi-step requests to the planner.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Optional

from swarm.agents.base import Agent, Task, TaskStatus
from swarm.agents.registry import AgentRegistry
from swarm.core.classifier import ClassificationResult, Classifier
from swarm.core.planner import Plan, Planner
from swarm.observability.metrics import MetricsRegistry, get_metrics

logger = logging.getLogger(__name__)


@dataclass
class RoutingDecision:
    """The result of routing a request."""

    classification: ClassificationResult
    agent: Optional[Agent]
    task: Optional[Task]
    plan: Optional[Plan]
    is_routed: bool  # True if matched to an agent/task; False if fallback needed
    needs_planning: bool  # True if multi-step planning is required
    reasoning: str


class Router:
    """Deterministic router that classifies requests and matches them to agents.

    Responsibilities:
    - Identify simple request categories using deterministic rules
    - Match required capabilities to registered agents
    - Detect when a request needs multiple steps (delegates to planner)
    - Use a fallback path when classification confidence is insufficient
    """

    def __init__(
        self,
        registry: AgentRegistry,
        *,
        confidence_threshold: float = 0.25,
        planner: Optional[Planner] = None,
        metrics: Optional[MetricsRegistry] = None,
    ) -> None:
        self.registry = registry
        self.classifier = Classifier()
        self.planner = planner or Planner()
        self.confidence_threshold = confidence_threshold
        # Milestone 11: observability (defaults to process-wide registry).
        self.metrics = metrics if metrics is not None else get_metrics()

    def route(self, request: str) -> RoutingDecision:
        """Route a user request to an appropriate agent or plan.

        Args:
            request: The user's request text.

        Returns:
            A RoutingDecision with the classification, matched agent (if any),
            a Task (if routed to single agent), a Plan (if multi-step),
            and reasoning.
        """
        # Milestone 11: classification latency + routing outcome counters.
        started_at = time.perf_counter()
        classification = self.classifier.classify(request)
        elapsed = time.perf_counter() - started_at
        self.metrics.observe(
            "classification_latency_seconds", elapsed,
            {"category": classification.category})
        self.metrics.inc("classifications_total",
                         {"category": classification.category})
        logger.info("request classified", extra={
            "category": classification.category,
            "confidence": classification.confidence,
            "is_multi_step": classification.is_multi_step,
            "duration_seconds": round(elapsed, 6),
        })

        # If confidence is below threshold, fall back (LLM classification later)
        if classification.confidence < self.confidence_threshold:
            return RoutingDecision(
                classification=classification,
                agent=None,
                task=None,
                plan=None,
                is_routed=False,
                needs_planning=False,
                reasoning=(
                    f"Confidence {classification.confidence} below threshold "
                    f"{self.confidence_threshold}; fallback needed."
                ),
            )

        # Check if this needs multi-step planning
        if classification.is_multi_step:
            plan = self.planner.plan(request)
            return RoutingDecision(
                classification=classification,
                agent=None,
                task=None,
                plan=plan,
                is_routed=True,
                needs_planning=True,
                reasoning=(
                    f"Multi-step '{classification.category}' request planned into "
                    f"{plan.total_tasks} tasks across {len(plan.independent_branches)} "
                    f"independent branches."
                ),
            )

        # Match required capabilities to a registered agent
        agent = self._select_agent(classification.required_capabilities)

        if agent is None:
            return RoutingDecision(
                classification=classification,
                agent=None,
                task=None,
                plan=None,
                is_routed=False,
                needs_planning=False,
                reasoning=(
                    f"No registered agent provides capabilities: "
                    f"{classification.required_capabilities}"
                ),
            )

        # Create a task for the agent
        task = Task(
            description=request,
            required_capabilities=classification.required_capabilities,
        )

        return RoutingDecision(
            classification=classification,
            agent=agent,
            task=task,
            plan=None,
            is_routed=True,
            needs_planning=False,
            reasoning=(
                f"Routed '{classification.category}' request to agent "
                f"'{agent.id}' (confidence {classification.confidence})."
            ),
        )

    def needs_planning(self, request: str) -> bool:
        """Determine whether a request needs multi-step planning.

        Args:
            request: The user's request text.

        Returns:
            True if the request likely needs multiple steps.
        """
        classification = self.classifier.classify(request)
        return classification.is_multi_step

    def _select_agent(
        self, required_capabilities: set[str]
    ) -> Optional[Agent]:
        """Select an agent that provides all required capabilities.

        Args:
            required_capabilities: Capabilities needed for the task.

        Returns:
            An Agent instance, or None if no agent matches.
        """
        if not required_capabilities:
            return None

        # Prefer an agent that provides ALL required capabilities
        for agent in self.registry.list_agents():
            if required_capabilities.issubset(agent.capabilities):
                return agent

        # Fall back: pick the agent with the highest capability coverage
        best_agent = None
        best_coverage = 0
        for agent in self.registry.list_agents():
            coverage = len(required_capabilities & agent.capabilities)
            if coverage > best_coverage:
                best_coverage = coverage
                best_agent = agent

        return best_agent