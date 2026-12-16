"""Task graph: DAG representation for dependent tasks.

Represents tasks and their dependencies as a directed acyclic graph,
with helpers to determine execution order and identify independent
branches that can run concurrently.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
from typing import Optional

from swarm.agents.base import Task, TaskStatus


class TaskGraph:
    """A directed acyclic graph of tasks with dependency tracking.

    Attributes:
        tasks: Mapping of task ID to Task instance.
        dependents: Mapping of task ID to set of task IDs that depend on it.
        dependencies: Mapping of task ID to set of task IDs it depends on.
    """

    def __init__(self) -> None:
        self.tasks: dict[str, Task] = {}
        self.dependencies: dict[str, set[str]] = defaultdict(set)
        self.dependents: dict[str, set[str]] = defaultdict(set)

    def add_task(self, task: Task) -> None:
        """Add a task to the graph.

        Args:
            task: The Task to add.
        """
        self.tasks[task.id] = task
        for dep_id in task.dependencies:
            self.dependencies[task.id].add(dep_id)
            self.dependents[dep_id].add(task.id)

    def get_task(self, task_id: str) -> Optional[Task]:
        """Retrieve a task by its ID."""
        return self.tasks.get(task_id)

    def get_ready_tasks(self) -> list[Task]:
        """Return all pending tasks whose dependencies are complete.

        A task is ready when:
        - Its status is PENDING
        - All its dependency tasks have status COMPLETED
        """
        ready: list[Task] = []
        for task in self.tasks.values():
            if task.status != TaskStatus.PENDING:
                continue
            deps = self.dependencies.get(task.id, set())
            if all(
                self.tasks[dep_id].status == TaskStatus.COMPLETED
                for dep_id in deps
            ):
                ready.append(task)
        return ready

    def get_independent_branches(self) -> list[list[str]]:
        """Identify independent branches of tasks.

        Returns groups of task IDs where tasks within a group are
        independent of each other (no dependency path between them),
        but tasks in different groups may have dependencies.

        This is a simple topological-level grouping: tasks at the same
        depth with no shared ancestors are placed in the same branch.
        """
        ancestors: dict[str, set[str]] = {}

        def _compute_ancestors(task_id: str) -> set[str]:
            if task_id in ancestors:
                return ancestors[task_id]
            result: set[str] = set()
            for dep_id in self.dependencies.get(task_id, set()):
                result.add(dep_id)
                result.update(_compute_ancestors(dep_id))
            ancestors[task_id] = result
            return result

        for task_id in self.tasks:
            _compute_ancestors(task_id)

        branches: list[list[str]] = []
        assigned: set[str] = set()

        for task_id in self.tasks:
            if task_id in assigned:
                continue
            branch = [task_id]
            assigned.add(task_id)
            task_ancestors = ancestors.get(task_id, set())

            for other_id in self.tasks:
                if other_id in assigned or other_id == task_id:
                    continue
                other_ancestors = ancestors.get(other_id, set())
                if (
                    task_id not in other_ancestors
                    and other_id not in task_ancestors
                    and task_ancestors.isdisjoint(other_ancestors)
                ):
                    branch.append(other_id)
                    assigned.add(other_id)

            branches.append(branch)

        return branches

    def mark_completed(self, task_id: str, result=None) -> None:
        """Mark a task as completed and optionally store its result."""
        task = self.tasks.get(task_id)
        if task is None:
            return
        task.status = TaskStatus.COMPLETED
        task.completed_at = datetime.now(UTC)
        if result is not None:
            task.result = result

    def mark_failed(self, task_id: str, error: str) -> None:
        """Mark a task as failed with an error message."""
        task = self.tasks.get(task_id)
        if task is None:
            return
        task.status = TaskStatus.FAILED
        task.error = error

    def all_completed(self) -> bool:
        """Return True if all tasks are completed or failed."""
        return all(
            t.status in (TaskStatus.COMPLETED, TaskStatus.FAILED)
            for t in self.tasks.values()
        )

    def any_failed(self) -> bool:
        """Return True if any task has failed."""
        return any(t.status == TaskStatus.FAILED for t in self.tasks.values())