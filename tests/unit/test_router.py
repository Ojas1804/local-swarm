"""Unit tests for the Router."""

from unittest.mock import MagicMock

from swarm.agents.base import Agent
from swarm.agents.registry import AgentRegistry
from swarm.core.router import Router, RoutingDecision


def make_agent(
    id: str,
    name: str,
    capabilities: set[str],
) -> Agent:
    return Agent(
        id=id,
        name=name,
        capabilities=capabilities,
        system_prompt="Test prompt",
        permissions=set(),
    )


def test_router_routes_to_matching_agent():
    """Router should route to agent with matching capabilities."""
    registry = AgentRegistry()
    coder = make_agent("coder-1", "Coder", {"coding", "code_generation"})
    registry.register(coder)

    router = Router(registry)
    decision = router.route("Write a Python function to sort a list")

    assert decision.is_routed is True
    assert decision.agent is not None
    assert decision.agent.id == "coder-1"
    assert decision.task is not None
    assert decision.needs_planning is False


def test_router_needs_planning_for_multi_step():
    """Router should return a plan for multi-step requests."""
    registry = AgentRegistry()
    researcher = make_agent(
        "researcher-1", "Researcher", {"research", "information_gathering"}
    )
    registry.register(researcher)

    router = Router(registry)
    decision = router.route("Analyze the trade-offs between A and B")

    assert decision.is_routed is True
    assert decision.needs_planning is True
    assert decision.plan is not None
    assert decision.plan.total_tasks >= 2


def test_router_fallback_on_low_confidence():
    """Router should not route when confidence is below threshold."""
    registry = AgentRegistry()
    coder = make_agent("coder-1", "Coder", {"coding"})
    registry.register(coder)

    router = Router(registry, confidence_threshold=0.9)
    decision = router.route("Maybe do something with code?")

    assert decision.is_routed is False
    assert decision.agent is None
    assert "below threshold" in decision.reasoning.lower()


def test_router_fallback_on_no_matching_agent():
    """Router should not route when no agent has required capabilities."""
    registry = AgentRegistry()
    coder = make_agent("coder-1", "Coder", {"coding"})
    registry.register(coder)

    router = Router(registry)
    decision = router.route("Research quantum computing")

    assert decision.is_routed is False
    assert decision.agent is None
    assert "no registered agent" in decision.reasoning.lower()


def test_router_selects_agent_with_all_capabilities():
    """Router should prefer agent with more capability coverage."""
    registry = AgentRegistry()
    specialist = make_agent("specialist", "Specialist", {"coding", "debugging"})
    generalist = make_agent("generalist", "Generalist", {"coding"})
    registry.register(specialist)
    registry.register(generalist)

    router = Router(registry)
    # "Write code to debug this function" has no "and"/multi-step indicators
    decision = router.route("Write code to debug this function")

    assert decision.agent.id == "specialist"
    assert decision.is_routed is True
    assert decision.needs_planning is False


def test_router_fallback_to_partial_match():
    """Router should fall back to partial capability match."""
    registry = AgentRegistry()
    researcher = make_agent("researcher", "Researcher", {"research"})
    coder = make_agent("coder", "Coder", {"coding"})
    registry.register(researcher)
    registry.register(coder)

    router = Router(registry)
    # "Write a program" matches one coding keyword -> confidence >= threshold
    decision = router.route("Write a program")

    assert decision.agent is not None
    assert decision.agent.id == "coder"


def test_router_needs_planning_method():
    """Router.needs_planning should detect multi-step requests."""
    registry = AgentRegistry()
    router = Router(registry)

    assert router.needs_planning("Analyze the pros and cons") is True
    assert router.needs_planning("Write a function") is False


def test_routing_decision_structure():
    """RoutingDecision should contain all expected fields."""
    registry = AgentRegistry()
    coder = make_agent("coder-1", "Coder", {"coding"})
    registry.register(coder)

    router = Router(registry)
    decision = router.route("Write code")

    assert isinstance(decision, RoutingDecision)
    assert decision.classification is not None
    assert decision.agent is not None
    assert decision.task is not None
    assert decision.is_routed is True
    assert decision.reasoning != ""