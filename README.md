# local-swarm

A lightweight, local-first multi-agent orchestration runtime for Apple Silicon, using Python and MLX-LM for local model inference.

## Project structure

Per the implementation plan (`local_multi_agent_swarm_router_plan.md`, topic 3):

```
local-swarm/
├── swarm/
│   ├── __init__.py
│   ├── main.py          # Typer CLI entry point
│   ├── app.py           # Application / request manager
│   ├── core/            # router, classifier, planner, scheduler, executor, task_graph
│   ├── agents/          # base, registry, context, result, implementations/
│   ├── inference/       # manager, process, client, health
│   ├── tools/           # base, registry, implementations
│   ├── memory/          # store (SQLite history, M10)
│   ├── observability/   # metrics registry + structured JSON logging (M11)
│   └── config/          # loader
├── prompts/             # agent system prompts
├── configs/             # swarm.yaml
├── tests/               # unit, integration
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

## Getting started

```bash
# Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify the CLI runs
swarm --help
swarm status
swarm start
```

## Milestones

See `local_multi_agent_swarm_router_plan.md` for the full incremental implementation plan.

- Milestone 0: Environment and project setup
- Milestone 1: Configuration and CLI foundation
- Milestone 2: MLX-LM lifecycle manager
- Milestone 3: Inference client
- Milestone 4: Agent foundation
- Milestone 5: Deterministic router and basic planner
- Milestone 6: Scheduler and DAG executor (complete)
- Milestone 7: Structured outputs and result aggregation (complete)
- Milestone 8: Tool system (complete)
- Milestone 9: Validation and bounded retries (complete)
- Milestone 10: Persistence and memory (complete)
- Milestone 11: Observability and performance optimization (complete)

## Commands

```bash
swarm start     # start the managed MLX-LM inference server
swarm status    # show runtime/inference status
swarm ask "..." # route/plan a request and execute it through the agents
swarm history   # show persisted request/task history (SQLite, M10)
swarm metrics   # show collected metrics: latencies, tokens, retries (M11)
```

## Tests

```bash
.venv/bin/python -m pytest -q   # 187 unit tests (mocked inference; no model needed)
```