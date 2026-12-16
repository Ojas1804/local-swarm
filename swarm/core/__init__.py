"""Core package for the swarm runtime.

Contains the router, classifier, planner, task decomposer, task graph,
scheduler, executor, and related types.
"""

from swarm.core.aggregator import (
    AggregatedFinding,
    AggregatedResult,
    Contradiction,
    ResultAggregator,
    TaskOutcome,
    TaskOutcomeKind,
)
from swarm.core.classifier import ClassificationResult, Classifier
from swarm.core.executor import TaskExecutionError, TaskExecutor
from swarm.core.planner import Plan, Planner, TaskBudget
from swarm.core.router import RoutingDecision, Router
from swarm.core.scheduler import TaskScheduler
from swarm.core.task_decomposer import TaskDecomposer
from swarm.core.task_graph import TaskGraph
from swarm.core.validation import (
    TaskValidator,
    ValidationCheck,
    ValidationResult,
    is_retryable_error,
)

__all__ = [
    "AggregatedFinding",
    "AggregatedResult",
    "ClassificationResult",
    "Classifier",
    "Contradiction",
    "Plan",
    "Planner",
    "ResultAggregator",
    "RoutingDecision",
    "Router",
    "TaskBudget",
    "TaskDecomposer",
    "TaskExecutionError",
    "TaskExecutor",
    "TaskGraph",
    "TaskOutcome",
    "TaskOutcomeKind",
    "TaskScheduler",
    "TaskValidator",
    "ValidationCheck",
    "ValidationResult",
    "is_retryable_error",
]