"""Task scheduler: executes a task DAG with bounded concurrency, timeouts, and cancellation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Optional

from swarm.agents.base import Task, TaskStatus
from swarm.core.planner import TaskBudget
from swarm.core.task_graph import TaskGraph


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
    ) -> None:
        self.executor = executor
        self.max_concurrent_requests_per_model = max_concurrent_requests_per_model
        self.default_timeout_seconds = default_timeout_seconds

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

    def _start_task(self, task: Task) -> None:
        """Transition a task to RUNNING and launch its execution coroutine."""
        task.status = TaskStatus.RUNNING
        task.started_at = datetime.now(UTC)
        fut = asyncio.create_task(self._execute_task(task), name=f"swarm-task-{task.id}")
        self._exec_tasks[task.id] = fut
        fut.add_done_callback(lambda f, tid=task.id: self._exec_tasks.pop(tid, None))

    async def _execute_task(self, task: Task) -> None:
        """Execute a single task with timeout and cancellation handling."""
        timeout = self._task_timeout(task)
        try:
            async with self._model_semaphore:
                result = await asyncio.wait_for(
                    self.executor.execute(task, task.context),
                    timeout=timeout,
                )
        except asyncio.TimeoutError:
            task.status = TaskStatus.FAILED
            task.error = f"Task timed out after {timeout}s"
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            task.status = TaskStatus.FAILED
            task.error = str(exc)
            return

        if task.id in self._cancelled:
            return

        task.status = TaskStatus.COMPLETED
        task.completed_at = datetime.now(UTC)
        task.result = result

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
