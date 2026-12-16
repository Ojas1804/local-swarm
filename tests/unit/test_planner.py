"""Unit tests for the Planner and TaskDecomposer."""

from swarm.core.planner import Plan, Planner, TaskBudget
from swarm.core.task_decomposer import TaskDecomposer


def test_planner_creates_plan_for_simple_request():
    planner = Planner()
    plan = planner.plan("Write code to implement a sort function")
    assert isinstance(plan, Plan)
    assert plan.request == "Write code to implement a sort function"
    assert plan.total_tasks > 0
    assert plan.graph is not None


def test_planner_multi_step_has_dependencies():
    planner = Planner()
    plan = planner.plan(
        "Analyze the trade-offs between relational and NoSQL databases"
    )
    assert plan.total_tasks >= 2
    has_deps = any(
        len(task.dependencies) > 0 for task in plan.graph.tasks.values()
    )
    assert has_deps is True


def test_planner_assigns_budgets():
    planner = Planner(
        default_max_tokens=1024,
        default_timeout_seconds=60.0,
        default_max_retries=3,
    )
    plan = planner.plan("Research quantum computing")

    for task in plan.graph.tasks.values():
        budget = task.context.get("budget")
        assert budget is not None
        assert isinstance(budget, TaskBudget)
        assert budget.max_tokens == 1024
        assert budget.timeout_seconds == 60.0
        assert budget.max_retries == 3


def test_planner_budgets_have_deadlines():
    planner = Planner(default_timeout_seconds=120.0)
    plan = planner.plan("Research quantum computing")

    for task in plan.graph.tasks.values():
        budget = task.context.get("budget")
        assert budget.deadline is not None


def test_planner_is_multi_step():
    planner = Planner()
    assert planner.is_multi_step("Compare A and B and then decide") is True
    assert planner.is_multi_step("Write a function") is False


def test_planner_get_ready_tasks():
    planner = Planner()
    plan = planner.plan("Analyze the trade-offs between options")
    ready = planner.get_ready_tasks(plan)
    assert len(ready) > 0

    for task in ready:
        for dep_id in task.dependencies:
            dep_task = plan.graph.get_task(dep_id)
            assert dep_task is not None


def test_planner_mark_task_completed():
    planner = Planner()
    plan = planner.plan("Research quantum computing")
    first_task = next(iter(plan.graph.tasks.values()))
    planner.mark_task_completed(plan, first_task.id)
    assert first_task.status.value == "completed"


def test_planner_mark_task_failed():
    planner = Planner()
    plan = planner.plan("Research quantum computing")
    first_task = next(iter(plan.graph.tasks.values()))
    planner.mark_task_failed(plan, first_task.id, "Test error")
    assert first_task.status.value == "failed"
    assert first_task.error == "Test error"


def test_planner_plan_is_complete():
    planner = Planner()
    plan = planner.plan("Research quantum computing")
    assert planner.plan_is_complete(plan) is False
    for task_id in list(plan.graph.tasks.keys()):
        planner.mark_task_completed(plan, task_id)
    assert planner.plan_is_complete(plan) is True


def test_plan_summary():
    planner = Planner()
    plan = planner.plan("Analyze the trade-offs between options")
    summary = plan.summary()
    assert "Plan for:" in summary
    assert "Category:" in summary
    assert "Total tasks:" in summary
    assert "Independent branches:" in summary


def test_decomposer_analysis_template():
    decomposer = TaskDecomposer()
    planner = Planner()
    classification = planner.classifier.classify(
        "Analyze the trade-offs between databases"
    )
    graph = decomposer.decompose(
        "Analyze the trade-offs between databases", classification
    )
    assert len(graph.tasks) == 3

    tasks = list(graph.tasks.values())
    dependent_tasks = [t for t in tasks if len(t.dependencies) > 0]
    assert len(dependent_tasks) == 2


def test_decomposer_no_template_single_task():
    from swarm.core.classifier import ClassificationResult
    decomposer = TaskDecomposer()
    classification = ClassificationResult(
        category="general",
        confidence=0.5,
        required_capabilities={"reasoning"},
        is_multi_step=False,
        reasoning="general",
    )
    graph = decomposer.decompose("Do something generic", classification)
    assert len(graph.tasks) == 1


def test_decomposer_register_template():
    decomposer = TaskDecomposer()
    decomposer.register_template(
        "custom",
        [
            {"name": "step1", "description": "First step for {topic}", "capabilities": {"coding"}, "depends_on": []},
            {"name": "step2", "description": "Second step for {topic}", "capabilities": {"testing"}, "depends_on": ["step1"]},
        ],
    )
    from swarm.core.classifier import ClassificationResult
    classification = ClassificationResult(
        category="custom",
        confidence=0.8,
        required_capabilities={"coding"},
        is_multi_step=True,
        reasoning="custom test",
    )
    graph = decomposer.decompose("Build something", classification)
    assert len(graph.tasks) == 2