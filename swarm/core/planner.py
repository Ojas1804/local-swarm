"""Basic planner for decomposing multi-step requests into task DAGs.

Turns complex requests into tasks with explicit dependencies,
identifies which tasks can run independently, assigns required
capabilities (not hard-coded agent names), and sets task budgets
and deadlines.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Optional

from swarm.agents.base import Task, TaskStatus
from swarm.core.classifier import ClassificationResult, Classifier
from swarm.core.task_decomposer import TaskDecomposer
from swarm.core.task_graph import TaskGraph
from swarm.observability.metrics import MetricsRegistry, get_metrics

logger = logging.getLogger(__name__)


@dataclass
class Plan:
    """A task plan for a multi-step request.

    Attributes:
        request: The original user request text.
        graph: TaskGraph containing all tasks and dependencies.
        classification: The classifier's categorization result.
        created_at: Timestamp when the plan was created.
        total_tasks: Total number of tasks in the plan.
        independent_branches: Groups of task IDs that can run concurrently.
    """

    request: str
    graph: TaskGraph
    classification: ClassificationResult
    created_at: datetime
    total_tasks: int
    independent_branches: list[list[str]] = field(default_factory=list)

    def summary(self) -> str:
        """Return a human-readable summary of the plan."""
        lines = [
            f"Plan for: {self.request}",
            f"Category: {self.classification.category} "
            f"(confidence {self.classification.confidence})",
            f"Total tasks: {self.total_tasks}",
            f"Independent branches: {len(self.independent_branches)}",
        ]
        for i, branch in enumerate(self.independent_branches, 1):
            lines.append(f"  Branch {i}: {', '.join(branch)}")
        return "\n".join(lines)


@dataclass
class TaskBudget:
    """Resource budget for a single task.

    Attributes:
        max_tokens: Maximum tokens for inference output.
        timeout_seconds: Maximum execution time in seconds.
        max_retries: Maximum number of retry attempts on failure.
        deadline: Optional absolute deadline for task completion.
    """

    max_tokens: int = 2048
    timeout_seconds: float = 120.0
    max_retries: int = 2
    deadline: Optional[datetime] = None


class Planner:
    """Basic planner that decomposes requests into executable task plans.

    Responsibilities:
    - Classify the request to determine category and capabilities
    - Decompose multi-step requests into individual tasks
    - Assign budgets, deadlines, and capabilities per task
    - Identify independent branches for concurrent execution
    """

    def __init__(
        self,
        *,
        default_max_tokens: int = 2048,
        default_timeout_seconds: float = 120.0,
        default_max_retries: int = 2,
        metrics: Optional[MetricsRegistry] = None,
    ) -> None:
        self.classifier = Classifier()
        self.decomposer = TaskDecomposer()
        self.default_max_tokens = default_max_tokens
        self.default_timeout_seconds = default_timeout_seconds
        self.default_max_retries = default_max_retries
        # Milestone 11: observability (defaults to process-wide registry).
        self.metrics = metrics if metrics is not None else get_metrics()

    def plan(self, request: str) -> Plan:
        """Create a task plan for the given request.

        Args:
            request: The user's request text.

        Returns:
            A Plan containing the task graph and metadata.
        """
        # Milestone 11: planning latency + plan-size metrics.
        started_at = time.perf_counter()
        classification = self.classifier.classify(request)
        graph = self.decomposer.decompose(request, classification)

        # Assign budgets and deadlines to all tasks
        deadline = datetime.now(UTC) + timedelta(
            seconds=self.default_timeout_seconds
        )
        for task in graph.tasks.values():
            task.context.update(
                {
                    "budget": TaskBudget(
                        max_tokens=self.default_max_tokens,
                        timeout_seconds=self.default_timeout_seconds,
                        max_retries=self.default_max_retries,
                        deadline=deadline,
                    ),
                    # Handoffs between tasks carry structured output so
                    # aggregation can validate/dedupe (Milestone 7).
                    "expects_structured_output": True,
                }
            )

        independent_branches = graph.get_independent_branches()

        elapsed = time.perf_counter() - started_at
        labels = {"category": classification.category}
        self.metrics.observe("planning_latency_seconds", elapsed, labels)
        self.metrics.inc("plans_total", labels)
        self.metrics.add_summary("plan_tasks_total", labels=labels,
                                 total=len(graph.tasks))
        logger.info("plan created", extra={
            "category": classification.category,
            "total_tasks": len(graph.tasks),
            "independent_branches": len(independent_branches),
            "duration_seconds": round(elapsed, 6),
        })

        return Plan(
            request=request,
            graph=graph,
            classification=classification,
            created_at=datetime.now(UTC),
            total_tasks=len(graph.tasks),
            independent_branches=independent_branches,
        )

    def is_multi_step(self, request: str) -> bool:
        """Return True if the request should be decomposed into multiple tasks."""
        classification = self.classifier.classify(request)
        return classification.is_multi_step

    def get_ready_tasks(self, plan: Plan) -> list[Task]:
        """Return all tasks ready to execute in the given plan."""
        return plan.graph.get_ready_tasks()

    def mark_task_completed(self, plan: Plan, task_id: str) -> None:
        """Mark a task as completed in the plan."""
        plan.graph.mark_completed(task_id)

    def mark_task_failed(self, plan: Plan, task_id: str, error: str) -> None:
        """Mark a task as failed in the plan."""
        plan.graph.mark_failed(task_id, error)

    def plan_is_complete(self, plan: Plan) -> bool:
        """Return True if all tasks in the plan are completed or failed."""
        return plan.graph.all_completed()