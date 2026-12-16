"""Unit tests for the TaskGraph."""

import asyncio
from unittest.mock import MagicMock, patch

from swarm.agents.base import Task
from swarm.core.task_graph import TaskGraph


def test_task_graph_add_task():
    """Adding a task should store it in the graph."""
    graph = TaskGraph()
    task = Task(description="Test task")

    graph.add_task(task)
    assert task.id in graph.tasks
    assert graph.get_task(task.id) == task


def test_task_graph_get_task_nonexistent():
    """Getting a nonexistent task should return None."""
    graph = TaskGraph()
    assert graph.get_task("nonexistent") is None


def test_task_graph_ready_tasks_no_deps():
    """Tasks with no dependencies should be ready immediately."""
    graph = TaskGraph()
    task1 = Task(description="Task 1")
    task2 = Task(description="Task 2")

    graph.add_task(task1)
    graph.add_task(task2)

    ready = graph.get_ready_tasks()
    assert len(ready) == 2
    assert task1 in ready
    assert task2 in ready


def test_task_graph_ready_tasks_with_deps():
    """Tasks with unmet dependencies should not be ready."""
    graph = TaskGraph()
    task1 = Task(description="Task 1")
    task2 = Task(description="Task 2", dependencies=[task1.id])

    graph.add_task(task1)
    graph.add_task(task2)

    ready = graph.get_ready_tasks()
    assert len(ready) == 1
    assert task1 in ready
    assert task2 not in ready


def test_task_graph_mark_completed():
    """Marking a task completed should update its status."""
    graph = TaskGraph()
    task = Task(description="Task")
    graph.add_task(task)

    graph.mark_completed(task.id)
    assert task.status.value == "completed"


def test_task_graph_mark_failed():
    """Marking a task failed should update status and error."""
    graph = TaskGraph()
    task = Task(description="Task")
    graph.add_task(task)

    graph.mark_failed(task.id, "Something went wrong")
    assert task.status.value == "failed"
    assert task.error == "Something went wrong"


def test_task_graph_all_completed():
    """all_completed returns True when all tasks are done."""
    graph = TaskGraph()
    task1 = Task(description="Task 1")
    task2 = Task(description="Task 2")

    graph.add_task(task1)
    graph.add_task(task2)

    assert graph.all_completed() is False

    graph.mark_completed(task1.id)
    assert graph.all_completed() is False

    graph.mark_completed(task2.id)
    assert graph.all_completed() is True


def test_task_graph_any_failed():
    """any_failed returns True when any task has failed."""
    graph = TaskGraph()
    task = Task(description="Task")
    graph.add_task(task)

    assert graph.any_failed() is False

    graph.mark_failed(task.id, "error")
    assert graph.any_failed() is True


def test_task_graph_dependencies_tracked():
    """Dependencies should be tracked in the graph."""
    graph = TaskGraph()
    task1 = Task(description="Task 1")
    task2 = Task(description="Task 2", dependencies=[task1.id])

    graph.add_task(task1)
    graph.add_task(task2)

    assert task1.id in graph.dependencies[task2.id]
    assert task2.id in graph.dependents[task1.id]


def test_task_graph_independent_branches():
    """Independent tasks should be in the same branch."""
    graph = TaskGraph()
    task1 = Task(description="Task 1")
    task2 = Task(description="Task 2")
    task3 = Task(description="Task 3", dependencies=[task1.id, task2.id])

    graph.add_task(task1)
    graph.add_task(task2)
    graph.add_task(task3)

    branches = graph.get_independent_branches()
    # task1 and task2 are independent - should be in the same branch
    branch_ids = [set(b) for b in branches]
    for branch in branch_ids:
        if task1.id in branch:
            assert task2.id in branch
        if task3.id in branch:
            assert task1.id not in branch or task2.id not in branch