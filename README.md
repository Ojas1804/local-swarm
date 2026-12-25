# local-swarm

A lightweight, local-first multi-agent orchestration runtime for Apple Silicon, using Python and MLX-LM for local model inference.

Agents can use tools to read files, run shell commands, search the web, and run tests — so answers are based on live data, not just training knowledge.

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
# 1. Create and activate the virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install the package
pip install -e .   # or: pip install -r requirements.txt

# 3. Verify the CLI shows help
swarm --help

# 4. Start the MLX-LM inference server (managed mode)
#    This spawns mlx_lm.server and waits for it to be ready (30-60 seconds).
swarm start

#    Expected output:
#    Swarm started.
#      Runtime mode: managed
#      Inference provider: mlx-lm
#      Model: mlx-community/Qwen3-4B-4bit
#      Inference running: True
#      Inference ready: True
#      Inference PID: 25778

# 5. Verify the server is running
swarm status
#    Note: swarm status creates a new SwarmApp instance. If you ran
#    `swarm start` in this same shell, status will show:
#      Started: True
#      Inference running: True
#      Inference ready: True
#    If Started: False, re-run swarm start in the current shell.

# 6. Send a request to the swarm
swarm ask "Your prompt here"

#    Example: swarm ask "What is the date today?"
#    Example: swarm ask "Write a Python function to sort a list"

# 7. View collected metrics
swarm metrics

# 8. View request history
swarm history

# 9. Stop the server when done
swarm stop          # or press Ctrl-C while the app is running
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
swarm metrics   # show collected observability metrics (Milestone 11)
```

### ⚠️ Why `swarm status` may show `Started: False` after `swarm start`

The `swarm status` command creates a **new** `SwarmApp` instance each time it runs.
If you ran `swarm start` from a **different shell** or the previous session ended, the new `SwarmApp` won't "see" the already‑running inference server.

**How to fix it:**

1. **Make sure you ran `swarm start` in the **current** shell** (with the virtual environment activated).
2. After `swarm start` finishes, re‑run `swarm status` – it should now show:
   ```
   Started: True
   Inference running: True
   Inference ready: True
   ```
3. If `swarm status` still shows `Started: False`, you can explicitly restart the server:
   ```bash
   swarm stop    # (may fail if nothing is running – that's OK)
   swarm start
   ```

> **Alternative**: If you prefer to manage the inference server manually, you can start it outside the CLI and then just use `swarm ask` / `swarm status` / `swarm metrics`. The observability metrics and history are stored on disk (`data/swarm.db`, `data/metrics.json`) and persist across restarts.

### Sample prompts you can try

```bash
# System info (uses shell_executor with `date`)
swarm ask "What is the date today?"

# File reading (uses shell_executor with `cat`)
swarm ask "Read the README.md file and tell me what the project is about."

# Coding task (uses file_writer + test_runner)
swarm ask "Write a Python function that reads a CSV file and returns the first 5 rows."

# Web search (uses web_search — enabled by default)
swarm ask "What are the newest features in Python 3.13?"

# Shell command (allowed executables only: date, ls, cat, pwd, echo, grep, find, pytest, python, python3)
swarm ask "Show free memory using vm_stat."

# Multi-step research (planner decomposes into multiple agent tasks)
swarm ask "Research eco-friendly housing, write a summary, and list 3 actionable tips."
```

### Tool capabilities

| Tool | Permission | What it does |
|------|-----------|-------------|
| `file_reader` | `read_files` | Read text files from the workspace |
| `file_writer` | `write_files` | Create or modify files (overwrite requires approval) |
| `shell_executor` | `run_shell` | Run allowlisted commands (`date`, `ls`, `cat`, `pwd`, `echo`, `grep`, `find`, `pytest`, `python`, `python3`) |
| `test_runner` | `run_tests` | Run pytest test suites |
| `web_search` | `web_search` | Search the web for current information (enabled by default) |

Agents are granted least-privilege permissions:
- **Researcher**: `read_files`, `web_search`
- **Reasoner**: `run_shell` (for date/time, system info)
- **Coder**: `read_files`, `write_files`, `run_tests`, `run_shell`
- **Validator**: `read_files`, `run_tests`

The model requests tool calls as JSON (`{"tool_calls": [{"tool": "...", "inputs": {}}]}`), and the runtime executes them with permission checks, input validation, timeouts, and call logging.

## Tests

```bash
.venv/bin/python -m pytest -q   # 188 unit tests (mocked inference; no model needed)
```