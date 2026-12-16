"""Unit tests for structured output parsing/validation and result aggregation (Milestone 7)."""

import pytest

from swarm.agents.base import AgentResult, Task, TaskStatus
from swarm.agents.result import (
    Evidence,
    Finding,
    ResultParseError,
    StructuredOutput,
    normalize_claim,
    parse_structured_output,
    try_parse_structured_output,
)
from swarm.core.aggregator import (
    ResultAggregator,
    TaskOutcomeKind,
)
from swarm.core.executor import TaskExecutor, TaskExecutionError
from swarm.agents.registry import AgentRegistry
from swarm.agents.base import Agent


def structured_result(task, agent_id="a1", summary="S", findings=None,
                        uncertainties=None, output=None):
    so = StructuredOutput(
        summary=summary,
        findings=findings or [],
        uncertainties=uncertainties or [],
    )
    return AgentResult(
        task_id=task.id,
        agent_id=agent_id,
        status=TaskStatus.COMPLETED,
        output=output if output is not None else so.model_dump_json(),
        structured_output=so,
    )


def completed_task(desc="t", structured=True, ctx=None):
    t = Task(description=desc, context=ctx or {})
    t.status = TaskStatus.COMPLETED
    return t


# --- parsing ---

def test_parse_raw_json():
    text = '{"summary": "hi", "findings": [{"claim": "c"}]}'
    so = parse_structured_output(text)
    assert so.summary == "hi"
    assert so.findings[0].claim == "c"


def test_parse_fenced_json_in_prose():
    text = 'Here is data:\n```json\n{"summary": "s"}\n```\ndone'
    so = parse_structured_output(text)
    assert so.summary == "s"


def test_parse_embedded_json_in_prose():
    text = 'Result: {"summary": "embedded"} end'
    so = parse_structured_output(text)
    assert so.summary == "embedded"


def test_parse_no_json_raises():
    with pytest.raises(ResultParseError):
        parse_structured_output("just plain text, no json")


def test_parse_malformed_json_raises():
    with pytest.raises(ResultParseError):
        parse_structured_output("{not valid json}")


def test_parse_schema_violation_raises():
    with pytest.raises(ResultParseError):
        parse_structured_output('{"findings": [{"confidence": 0.5}]}')  # missing claim


def test_try_parse_returns_none_on_failure():
    assert try_parse_structured_output("nope") is None
    assert try_parse_structured_output("") is None


def test_normalize_claim():
    assert normalize_claim("  PostgreSQL  is ACID. ") == "postgresql is acid"
    assert normalize_claim("A B!") == "a b"


# --- aggregator ---

def test_aggregator_complete_structured():
    agg = ResultAggregator()
    t1 = completed_task("t1")
    t2 = completed_task("t2")
    r1 = structured_result(t1, findings=[Finding(claim="Postgres is ACID")])
    r2 = structured_result(t2, findings=[Finding(claim="Mongo is flexible")])
    out = agg.aggregate([t1, t2], {t1.id: r1, t2.id: r2})
    assert out.is_complete is True
    assert len(out.findings) == 2
    assert out.problems == []
    assert "Verified results" in out.render()


def test_aggregator_dedupes_findings_preserving_evidence():
    agg = ResultAggregator()
    t1 = completed_task("t1")
    t2 = completed_task("t2")
    f1 = Finding(
        claim="PostgreSQL is ACID",
        confidence=0.8,
        evidence=[Evidence(source="docs", reference="pg91", quote="ACID")],
    )
    f2 = Finding(
        claim="postgresql is acid.",
        confidence=0.6,
        evidence=[Evidence(source="wiki", quote="ACID compliant")],
    )
    r1 = structured_result(t1, findings=[f1])
    r2 = structured_result(t2, findings=[f2])
    out = agg.aggregate([t1, t2], {t1.id: r1, t2.id: r2})
    assert len(out.findings) == 1
    agg_f = out.findings[0]
    assert agg_f.confidence == pytest.approx(0.7)
    assert len(agg_f.evidence) == 2
    assert set(agg_f.sources) == {t1.id, t2.id}  # provenance preserved


def test_aggregator_missing_result_not_silent():
    agg = ResultAggregator()
    t1 = completed_task("t1")  # completed but no result recorded
    out = agg.aggregate([t1], {})
    assert out.outcomes[0].kind == TaskOutcomeKind.MISSING
    assert out.problems  # surfaced, not silent
    assert out.is_complete is False


def test_aggregator_malformed_when_expected():
    agg = ResultAggregator()
    t1 = completed_task("t1", ctx={"expects_structured_output": True})
    r1 = AgentResult(
        task_id=t1.id, agent_id="a1", status=TaskStatus.COMPLETED,
        output="not json at all", structured_output=None,
    )
    out = agg.aggregate([t1], {t1.id: r1})
    assert out.outcomes[0].kind == TaskOutcomeKind.MALFORMED
    assert any("malformed" in p for p in out.problems)


def test_aggregator_text_only_completion():
    agg = ResultAggregator()
    t1 = completed_task("t1")
    r1 = AgentResult(
        task_id=t1.id, agent_id="a1", status=TaskStatus.COMPLETED,
        output="plain text answer", structured_output=None,
    )
    out = agg.aggregate([t1], {t1.id: r1})
    assert out.outcomes[0].kind == TaskOutcomeKind.COMPLETED_TEXT
    assert out.is_complete is False


def test_aggregator_partial_result_with_failure():
    agg = ResultAggregator()
    t_good = completed_task("good")
    t_bad = Task(description="bad")
    t_bad.status = TaskStatus.FAILED
    t_bad.error = "boom"
    t_blocked = Task(description="blocked", dependencies=[t_bad.id])
    t_blocked.status = TaskStatus.BLOCKED
    t_blocked.error = f"Blocked by dependency '{t_bad.id}'"

    r_good = structured_result(t_good, findings=[Finding(claim="ok claim")])
    out = agg.aggregate(
        [t_good, t_bad, t_blocked],
        {t_good.id: r_good, t_bad.id: None, t_blocked.id: None},
    )
    assert out.has_partial is True
    assert len(out.findings) == 1  # useful partial result
    kinds = {o.task_id: o.kind for o in out.outcomes}
    assert kinds[t_bad.id] == TaskOutcomeKind.FAILED
    assert kinds[t_blocked.id] == TaskOutcomeKind.BLOCKED
    rendered = out.render()
    assert "Problems" in rendered  # failures distinguished, not hidden


def test_aggregator_detects_contradictions():
    agg = ResultAggregator()
    t1 = completed_task("t1")
    t2 = completed_task("t2")
    f1 = Finding(claim="Postgres scales vertically")
    f2 = Finding(
        claim="Postgres scales horizontally easily",
        contradicts=["Postgres scales vertically"],
    )
    r1 = structured_result(t1, findings=[f1])
    r2 = structured_result(t2, findings=[f2])
    out = agg.aggregate([t1, t2], {t1.id: r1, t2.id: r2})
    assert len(out.contradictions) == 1
    assert "Contradictions" in out.render()


def test_aggregator_preserves_uncertainties_and_provenance():
    agg = ResultAggregator()
    t1 = completed_task("t1")
    r1 = structured_result(
        t1,
        findings=[Finding(claim="c1", evidence=[Evidence(source="s", quote="q")])],
        uncertainties=["benchmarks may be stale"],
    )
    out = agg.aggregate([t1], {t1.id: r1})
    assert out.uncertainties == ["benchmarks may be stale"]
    assert out.findings[0].sources == [t1.id]
    assert out.findings[0].evidence[0].quote == "q"


# --- executor boundary validation ---

class _StubAgent(Agent):
    _impl = None

    def __init__(self, impl):
        super().__init__(
            id="stub", name="stub", capabilities={"coding"},
            system_prompt="t", permissions=set(),
        )
        self._impl = impl

    async def execute(self, task, context):
        return await self._impl(task, context)


@pytest.mark.asyncio
async def test_executor_attaches_structured_output_best_effort():
    async def impl(task, context):
        return AgentResult(
            task_id=task.id, agent_id="stub", status=TaskStatus.COMPLETED,
            output='prefix {"summary": "parsed"} suffix',
        )

    reg = AgentRegistry()
    reg.register(_StubAgent(impl))
    ex = TaskExecutor(reg)
    task = Task(description="x", required_capabilities={"coding"}, context={})
    result = await ex.execute(task, {})
    assert result.structured_output is not None
    assert result.structured_output.summary == "parsed"


@pytest.mark.asyncio
async def test_executor_rejects_malformed_when_structured_expected():
    async def impl(task, context):
        return AgentResult(
            task_id=task.id, agent_id="stub", status=TaskStatus.COMPLETED,
            output="definitely not json",
        )

    reg = AgentRegistry()
    reg.register(_StubAgent(impl))
    ex = TaskExecutor(reg)
    task = Task(
        description="x", required_capabilities={"coding"},
        context={"expects_structured_output": True},
    )
    with pytest.raises(TaskExecutionError):
        await ex.execute(task, {})