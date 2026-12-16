"""Task scheduler: executes a task DAG with bounded concurrency, timeouts, and cancellation."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import UTC, datetime
from typing import Optional

from swarm.agents.base import Task, TaskStatus
from swarm.core.planner import TaskBudget
from swarm.core.task_graph import TaskGraph
from swarm.core.validation import TaskValidator, is_retryable_error, max_retries_for
from swarm.observability.metrics import MetricsRegistry, get_metrics

logger = logging.getLogger(__name__)


class TaskScheduler:
    """Schedules and executes tasks from a DAG, respecting dependencies and resource limits.

    Responsibilities:
    - Track task states: PENDING, RUNNING, COMPLETED, FAILED, BLOCKED.
    - Release ready tasks when dependencies complete.
    - Enforce concurrency limits per model (semaphore).
    - Apply per-task timeouts (from TaskBudget or default).
    - Support task cancellation.
    - Propagate failures: dependents of failed/blocked tasks become BLOCKED.
    """

    def __init__(
        self,
        executor,
        *,
        max_concurrent_requests_per_model: int = 1,
        default_timeout_seconds: float = 120.0,
        graph: Optional[TaskGraph] = None,
        validator: Optional[TaskValidator] = None,
        validate_results: bool = True,
        store=None,
        request_id: Optional[str] = None,
        metrics: Optional[MetricsRegistry] = None,
    ) -> None:
        self.executor = executor
        self.max_concurrent_requests_per_model = max_concurrent_requests_per_model
        self.default_timeout_seconds = default_timeout_seconds
        # Milestone 9: deterministic validation + bounded retries.
        self.validator = validator or TaskValidator()
        self.validate_results = validate_results
        self._attempts: dict[str, int] = {}
        self._validation_history: dict[str, list[dict]] = {}
        # Milestone 10: optional SQLite persistence (history only;
        # active state remains in memory).
        self.store = store
        self.request_id = request_id
        # Milestone 11: observability (defaults to process-wide registry).
        self.metrics = metrics if metrics is not None else get_metrics()
        self._queued_at: dict[str, float] = {}
        self._run_started_at: Optional[float] = None

        # A shared graph lets tests/plan consumers hold references to the
        # same Task objects the scheduler mutates.
        self.graph = graph if graph is not None else TaskGraph()
        self.tasks: dict[str, Task] = {}
        # Share task objects when a graph is injected (same mutable refs).
        if graph is not None:
            self.tasks.update(graph.tasks)
        self._model_semaphore: Optional[asyncio.Semaphore] = None
        self._exec_tasks: dict[str, asyncio.Task] = {}
        self._cancelled: set[str] = set()

    def add_task(self, task: Task) -> Task:
        """Add a task to the scheduler's DAG."""
        if task.id in self.tasks:
            raise ValueError(f"Task {task.id} already exists")
        self.tasks[task.id] = task
        self.graph.add_task(task)
        # Queue-wait baseline (Milestone 11).
        self._queued_at[task.id] = time.perf_counter()
        return task

    def get_task(self, task_id: str) -> Optional[Task]:
        """Retrieve a task by ID."""
        return self.tasks.get(task_id)

    def get_ready_tasks(self) -> list[Task]:
        """Return all pending tasks whose dependencies are complete."""
        return self.graph.get_ready_tasks()

    def get_running_tasks(self) -> list[Task]:
        """Return tasks currently in RUNNING state."""
        return [t for t in self.tasks.values() if t.status == TaskStatus.RUNNING]

    def get_blocked_tasks(self) -> list[Task]:
        """Return tasks in BLOCKED state."""
        return [t for t in self.tasks.values() if t.status == TaskStatus.BLOCKED]

    def get_tasks_by_status(self, status: TaskStatus) -> list[Task]:
        """Return all tasks with the given status."""
        return [t for t in self.tasks.values() if t.status == status]

    def all_tasks_terminal(self) -> bool:
        """Return True if all tasks are COMPLETED, FAILED, or BLOCKED."""
        return all(
            t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.BLOCKED)
            for t in self.tasks.values()
        )

    def _propagate_blocked(self) -> None:
        """Mark tasks BLOCKED if any dependency is FAILED or BLOCKED."""
        changed = True
        while changed:
            changed = False
            for task in self.tasks.values():
                if task.status != TaskStatus.PENDING:
                    continue
                for dep_id in task.dependencies:
                    dep = self.tasks.get(dep_id)
                    if dep is None or dep.status in (TaskStatus.FAILED, TaskStatus.BLOCKED):
                        task.status = TaskStatus.BLOCKED
                        task.error = f"Blocked by dependency '{dep_id}'"
                        changed = True
                        break

    def cancel_task(self, task_id: str) -> bool:
        """Cancel a running task. Returns True if cancellation was initiated."""
        task = self.tasks.get(task_id)
        if task is None or task.status != TaskStatus.RUNNING:
            return False
        task.status = TaskStatus.FAILED
        task.error = "Task cancelled by user"
        self._cancelled.add(task_id)
        fut = self._exec_tasks.get(task_id)
        if fut is not None:
            fut.cancel()
        return True

    async def run(self) -> None:
        """Execute all tasks until terminal states are reached."""
        if self._model_semaphore is None:
            self._model_semaphore = asyncio.Semaphore(self.max_concurrent_requests_per_model)

        # Milestone 11: total request duration for this scheduler run.
        self._run_started_at = time.perf_counter()
        self._propagate_blocked()

        while not self.all_tasks_terminal():
            self._propagate_blocked()

            ready = self.get_ready_tasks()
            running = self.get_running_tasks()
            available = max(0, self.max_concurrent_requests_per_model - len(running))

            for task in ready[:available]:
                if task.status != TaskStatus.PENDING:
                    continue
                self._start_task(task)

            if not self.get_running_tasks() and not self.get_ready_tasks():
                break

            await self._wait_for_any_completion()

        if self._run_started_at is not None:
            duration = time.perf_counter() - self._run_started_at
            self.metrics.observe("scheduler_run_duration_seconds", duration)
            logger.info("scheduler run finished", extra={
                "request_id": self.request_id,
                "duration_seconds": round(duration, 4),
                "tasks": len(self.tasks),
            })
            self._run_started_at = None

    def _start_task(self, task: Task) -> None:
        """Transition a task to RUNNING and launch its execution coroutine."""
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now(UTC)
        self._persist_task(task)
        # Queue wait = time from enqueue to actually starting (M11).
        queued_at = self._queued_at.pop(task.id, None)
        if queued_at is not None:
            self.metrics.observe(
                "task_queue_wait_seconds", time.perf_counter() - queued_at)
        fut = asyncio.create_task(self._execute_task(task), name=f"swarm-task-{task.id}")
        self._exec_tasks[task.id] = fut
        fut.add_done_callback(lambda f, tid=task.id: self._exec_tasks.pop(tid, None))

    def attempts_for(self, task_id: str) -> int:
        """Number of execution attempts made for a task."""
        return self._attempts.get(task_id, 0)

    def validation_history(self, task_id: str) -> list[dict]:
        """Validation outcomes recorded for a task (audit trail)."""
        return list(self._validation_history.get(task_id, []))

    def _persist_task(self, task: Task) -> None:
        """Write-through task state to the store when configured."""
        if self.store is None:
            return
        try:
            self.store.upsert_task(
                task,
                request_id=self.request_id,
                attempts=self._attempts.get(task.id, 0),
            )
        except Exception:  # noqa: BLE001 - persistence must never break runs
            pass

    def _record_validation(self, task: Task, outcome, attempt: int) -> None:
        entry = {
            "attempt": attempt,
            "passed": outcome.passed,
            "checks": [
                {"name": c.name, "passed": c.passed, "detail": c.detail}
                for c in outcome.checks
            ],
            "feedback": outcome.feedback,
            "timestamp": datetime.now(UTC).isoformat(),
        }
        self._validation_history.setdefault(task.id, []).append(entry)
        task.context["last_validation"] = entry

    def _retry_or_fail(self, task: Task, error: str, *, attempt: int) -> bool:
        """Reset a failed task for a bounded retry, if allowed.

        Returns True when the task was reset to PENDING for another
        attempt (concise error feedback is injected into its context).
        """
        if attempt > max_retries_for(task) or not is_retryable_error(error):
            task.status = TaskStatus.FAILED
            task.error = error
            self._persist_task(task)
            self.metrics.inc("task_failures_total")
            logger.warning("task failed (no retry)", extra={
                "task_id": task.id,
                "attempt": attempt,
                "error": str(error)[:200],
            })
            return False
        task.status = TaskStatus.PENDING
        task.error = None
        task.started_at = None
        task.completed_at = None
        task.result = None
        # Retry count (Milestone 11) + re-queue timestamp for wait-time.
        self.metrics.inc("task_retries_total")
        self._queued_at[task.id] = time.perf_counter()
        task.context["retry_feedback"] = (
            f"Attempt {attempt} failed: {error}. Correct the problem and retry."
        )
        return True

    async def _execute_task(self, task: Task) -> None:
        """Execute a single task with timeout, validation, bounded retries."""
        timeout = self._task_timeout(task)
        attempt = self._attempts.get(task.id, 0) + 1
        self._attempts[task.id] = attempt
        # Per-attempt execution duration (Milestone 11).
        attempt_started = time.perf_counter()
        try:
            async with self._model_semaphore:
                result = await asyncio.wait_for(
                    self.executor.execute(task, task.context),
                    timeout=timeout,
                )
            self.metrics.observe(
                "task_execution_seconds",
                time.perf_counter() - attempt_started,
                {"agent_id": task.agent_id or "unknown"},
            )
        except asyncio.TimeoutError:
            error = f"Task timed out after {timeout}s"
            if self._retry_or_fail(task, error, attempt=attempt):
                return
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            if self._retry_or_fail(task, str(exc), attempt=attempt):
                return
            return

        if task.id in self._cancelled:
            return

        # Milestone 9: deterministic validation of the produced result.
        if self.validate_results:
            outcome = await self.validator.validate(task, result)
            self._record_validation(task, outcome, attempt)
            if not outcome.passed:
                if self._retry_or_fail(task, outcome.feedback, attempt=attempt):
                    return
                task.result = result  # keep failed output visible for aggregation
                return

        task.status = TaskStatus.COMPLETED
        task.completed_at = datetime.now(UTC)
        task.result = result
        self._persist_task(task)
        self.metrics.inc("task_completions_total",
                         {"agent_id": task.agent_id or "unknown"})
        logger.info("task completed", extra={
            "task_id": task.id,
            "agent_id": task.agent_id,
            "attempt": attempt,
        })

    def _task_timeout(self, task: Task) -> float:
        """Determine the timeout for a task from its budget or default."""
        budget = task.context.get("budget") if isinstance(task.context, dict) else None
        if isinstance(budget, TaskBudget):
            return float(budget.timeout_seconds)
        return float(self.default_timeout_seconds)

    async def _wait_for_any_completion(self) -> None:
        """Wait until at least one running task completes."""
        running_ids = [t.id for t in self.tasks.values() if t.status == TaskStatus.RUNNING]
        fs = [self._exec_tasks[tid] for tid in running_ids if tid in self._exec_tasks]
        if not fs:
            return
        done, _ = await asyncio.wait(fs, return_when=asyncio.FIRST_COMPLETED)
        for fut in done:
            # Cancelled tasks (from cancel_task) have status already set to FAILED;
            # don't re-raise their CancelledError.
            if not fut.cancelled():
                fut.result()
