"""Result aggregation: combine task results into a coherent final answer.

Receives the results of completed tasks (with their dependency results
already available via the scheduler DAG), detects missing/malformed
results, deduplicates findings while preserving evidence and provenance,
detects contradictory claims, and returns a useful partial result when
some independent tasks fail. The final response distinguishes verified
results from failures and uncertainty.

Aggregation here is deterministic (no LLM call): verified findings are
presented as-is, failures/blocked tasks are listed explicitly, and
contradictions are flagged for the user (structured LLM synthesis is a
later enhancement).
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from swarm.agents.base import AgentResult, Task, TaskStatus, normalize_claim
from swarm.agents.result import Evidence, Finding


class TaskOutcomeKind(str, Enum):
    """How a task ended up from the aggregator's perspective."""

    COMPLETED_STRUCTURED = "completed_structured"
    COMPLETED_TEXT = "completed_text"
    MALFORMED = "malformed"
    FAILED = "failed"
    BLOCKED = "blocked"
    MISSING = "missing"


class TaskOutcome(BaseModel):
    """Per-task outcome with provenance."""

    task_id: str
    description: str = ""
    agent_id: Optional[str] = None
    kind: TaskOutcomeKind
    output: str = ""
    error: Optional[str] = None


class AggregatedFinding(BaseModel):
    """A deduplicated finding with merged evidence and provenance."""

    claim: str
    confidence: float = 1.0
    evidence: list[Evidence] = Field(default_factory=list)
    sources: list[str] = Field(
        default_factory=list,
        description="Task IDs that asserted this claim (provenance).",
    )


class Contradiction(BaseModel):
    """Two findings that contradict each other."""

    claim_a: str
    claim_b: str
    source_a: str = ""
    source_b: str = ""


class AggregatedResult(BaseModel):
    """The combined result of a plan/scheduler run."""

    outcomes: list[TaskOutcome] = Field(default_factory=list)
    findings: list[AggregatedFinding] = Field(default_factory=list)
    verified_summaries: list[str] = Field(
        default_factory=list,
        description="Summaries from verified (structured) results.",
    )
    problems: list[str] = Field(
        default_factory=list,
        description="Human-readable failure/malformed/missing issues.",
    )
    contradictions: list[Contradiction] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        """True if every task completed with structured output."""
        return bool(self.outcomes) and all(
            o.kind == TaskOutcomeKind.COMPLETED_STRUCTURED for o in self.outcomes
        )

    @property
    def has_partial(self) -> bool:
        """True if some tasks completed but others did not fully succeed."""
        return any(
            o.kind
            in (
                TaskOutcomeKind.COMPLETED_STRUCTURED,
                TaskOutcomeKind.COMPLETED_TEXT,
            )
            for o in self.outcomes
        ) and not self.is_complete

    def render(self) -> str:
        """Render a user-facing final response distinguishing verified
        results from failures/uncertainty."""
        lines: list[str] = []

        if self.verified_summaries:
            lines.append("Verified results:")
            for s in self.verified_summaries:
                lines.append(f"  - {s}")

        if self.findings:
            lines.append("\nFindings:")
            for f in self.findings:
                conf = f"{f.confidence:.2f}"
                lines.append(f"  - {f.claim} (confidence {conf})")
                for ev in f.evidence:
                    parts = [p for p in (ev.source, ev.reference, ev.quote) if p]
                    if parts:
                        lines.append(f"      evidence: {' | '.join(parts)}")
                if f.sources:
                    lines.append(f"      from tasks: {', '.join(f.sources)}")

        if self.contradictions:
            lines.append("\nContradictions detected:")
            for c in self.contradictions:
                lines.append(f"  - '{c.claim_a}' contradicts '{c.claim_b}'")

        if self.uncertainties:
            lines.append("\nUncertainties:")
            for u in self.uncertainties:
                lines.append(f"  - {u}")

        if self.problems:
            lines.append("\nProblems:")
            for p in self.problems:
                lines.append(f"  - {p}")

        if not lines:
            lines.append("No results were produced.")
        return "\n".join(lines)


class ResultAggregator:
    """Aggregates AgentResults into an AggregatedResult."""

    def aggregate(
        self,
        tasks: list[Task],
        results: dict[str, Optional[AgentResult]],
    ) -> AggregatedResult:
        """Aggregate results for the given tasks.

        Args:
            tasks: All tasks in the plan (including failed/blocked).
            results: Mapping of task ID to its AgentResult (or None if
                the task never produced one). Tasks absent from the
                mapping are treated as MISSING.

        Returns:
            An AggregatedResult. Completed dependency results are
            included; missing/malformed results are never silently
            treated as successful.
        """
        outcomes: list[TaskOutcome] = []
        problems: list[str] = []
        findings_by_key: dict[str, AggregatedFinding] = {}
        contradictions: list[Contradiction] = []
        uncertainties: list[str] = []
        verified_summaries: list[str] = []

        for task in tasks:
            result = results.get(task.id)

            if task.status == TaskStatus.FAILED:
                outcomes.append(
                    TaskOutcome(
                        task_id=task.id,
                        description=task.description,
                        agent_id=task.agent_id or (result.agent_id if result else None),
                        kind=TaskOutcomeKind.FAILED,
                        output=result.output if result else "",
                        error=task.error or (result.error if result else None),
                    )
                )
                problems.append(
                    f"Task '{task.description}' failed: "
                    f"{task.error or (result.error if result and result.error else 'unknown error')}"
                )
                continue

            if task.status == TaskStatus.BLOCKED:
                outcomes.append(
                    TaskOutcome(
                        task_id=task.id,
                        description=task.description,
                        agent_id=task.agent_id,
                        kind=TaskOutcomeKind.BLOCKED,
                        error=task.error,
                    )
                )
                problems.append(
                    f"Task '{task.description}' was blocked: {task.error or 'dependency failure'}"
                )
                continue

            if task.status == TaskStatus.COMPLETED:
                if result is None:
                    outcomes.append(
                        TaskOutcome(
                            task_id=task.id,
                            description=task.description,
                            agent_id=task.agent_id,
                            kind=TaskOutcomeKind.MISSING,
                            error="Task marked completed but no result was recorded",
                        )
                    )
                    problems.append(
                        f"Task '{task.description}' completed without a recorded result (missing)"
                    )
                    continue

                structured = result.structured_output
                expects = bool(
                    isinstance(task.context, dict)
                    and task.context.get("expects_structured_output")
                )
                if structured is None and expects:
                    outcomes.append(
                        TaskOutcome(
                            task_id=task.id,
                            description=task.description,
                            agent_id=result.agent_id,
                            kind=TaskOutcomeKind.MALFORMED,
                            output=result.output,
                            error="Output was not valid structured output",
                        )
                    )
                    problems.append(
                        f"Task '{task.description}' returned malformed structured output"
                    )
                    continue

                if structured is not None:
                    kind = TaskOutcomeKind.COMPLETED_STRUCTURED
                    if structured.summary:
                        verified_summaries.append(structured.summary)
                    for finding in structured.findings:
                        self._merge_finding(
                            findings_by_key, finding, task_id=task.id
                        )
                    uncertainties.extend(structured.uncertainties)
                else:
                    kind = TaskOutcomeKind.COMPLETED_TEXT

                outcomes.append(
                    TaskOutcome(
                        task_id=task.id,
                        description=task.description,
                        agent_id=result.agent_id,
                        kind=kind,
                        output=result.output,
                    )
                )
                continue

            # PENDING/RUNNING tasks that never ran: missing results.
            outcomes.append(
                TaskOutcome(
                    task_id=task.id,
                    description=task.description,
                    agent_id=task.agent_id or (result.agent_id if result else None),
                    kind=TaskOutcomeKind.MISSING,
                    output=result.output if result else "",
                    error=task.error or f"Task never finished (status={task.status.value})",
                )
            )
            problems.append(
                f"Task '{task.description}' has no result (status={task.status.value})"
            )

        findings = list(findings_by_key.values())

        # Contradiction detection: explicit `contradicts` edges between
        # findings (normalized), resolved against deduplicated claims.
        claim_sources: dict[str, str] = {}
        for finding in findings:
            key = normalize_claim(finding.claim)
            if finding.sources:
                claim_sources.setdefault(key, finding.sources[0])

        for task in tasks:
            result = results.get(task.id)
            if result is None or result.structured_output is None:
                continue
            for finding in result.structured_output.findings:
                for contradicted in finding.contradicts:
                    key_b = normalize_claim(contradicted)
                    if key_b in claim_sources:
                        contradictions.append(
                            Contradiction(
                                claim_a=finding.claim,
                                claim_b=contradicted,
                                source_a=task.id,
                                source_b=claim_sources[key_b],
                            )
                        )

        return AggregatedResult(
            outcomes=outcomes,
            findings=findings,
            verified_summaries=verified_summaries,
            problems=problems,
            contradictions=contradictions,
            uncertainties=uncertainties,
        )

    @staticmethod
    def _merge_finding(
        by_key: dict[str, AggregatedFinding], finding: Finding, *, task_id: str
    ) -> None:
        key = normalize_claim(finding.claim)
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = AggregatedFinding(
                claim=finding.claim,
                confidence=finding.confidence,
                evidence=list(finding.evidence),
                sources=[task_id],
            )
            return
        # Duplicate claim: merge evidence, average confidence, record provenance.
        existing.confidence = (
            existing.confidence + finding.confidence
        ) / 2.0
        seen_evidence = {
            (e.source, e.reference, e.quote) for e in existing.evidence
        }
        for ev in finding.evidence:
            sig = (ev.source, ev.reference, ev.quote)
            if sig not in seen_evidence:
                existing.evidence.append(ev)
                seen_evidence.add(sig)
        if task_id not in existing.sources:
            existing.sources.append(task_id)