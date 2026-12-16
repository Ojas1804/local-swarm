# Local Multi-Agent Swarm Router

## Followable Implementation Plan

**Project goal:** Build a lightweight, local-first multi-agent
orchestration runtime for Apple Silicon, using Python for the
application and MLX-LM for local model inference.

The project should prioritize: - Low disk and memory usage. - Fast
startup and low orchestration overhead. - A small, understandable
codebase. - Reliable task routing and execution. - Extensibility without
adopting a heavyweight agent framework.

This plan is intentionally incremental. Complete and test each milestone
before moving to the next.

------------------------------------------------------------------------

## 1. Product and architecture decisions

These decisions are the current project baseline.

  -----------------------------------------------------------------------
  Area                                Decision
  ----------------------------------- -----------------------------------
  Application language                Python

  Target inference platform           Apple Silicon

  Model serving                       MLX-LM

  Initial serving mode                Managed `mlx_lm.server` subprocess

  Inference communication             Localhost HTTP using an async
                                      client

  Orchestration                       Custom implementation

  Agent model                         Logical agents sharing model
                                      weights

  Async execution                     `asyncio`

  Task coordination                   Central runtime and typed task
                                      results

  Workflow representation             DAG for dependent tasks

  Scheduling                          Bounded concurrency; initially one
                                      active generation per model

  Configuration                       YAML

  Data validation                     Pydantic

  CLI                                 Typer

  Persistence                         SQLite later; optional in the first
                                      milestone

  Testing                             pytest

  API                                 FastAPI later, only if needed
  -----------------------------------------------------------------------

### Guiding principles

1.  The router itself should not need an LLM for every request. Use
    deterministic routing first and invoke an LLM when classification or
    planning is genuinely ambiguous.
2.  Agents are logical workers, not separate model processes.
3.  Keep one model loaded initially. Agents share its weights but have
    separate instructions, permissions, and task contexts.
4.  Do not introduce Redis, Kafka, Kubernetes, a vector database, or a
    distributed runtime in the initial version.
5.  Do not add a framework merely to implement basic routing, task
    execution, or agent registration.
6.  Measure before optimizing. Track latency, token usage, memory, and
    model startup time from early milestones.
7.  Make model downloads explicit. Never silently download a large model
    without user awareness and approval.

------------------------------------------------------------------------

## 2. High-level architecture

``` text
User
 |
 v
CLI (Typer)
 |
 v
Application / Request Manager
 |
 v
Router
 |-- deterministic classification
 |-- LLM classification fallback (later)
 |
 v
Planner
 |-- task decomposition
 |-- dependency graph (DAG)
 |
 v
Scheduler
 |-- ready queue
 |-- priority and concurrency limits
 |-- timeouts and cancellation
 |
 v
Agent Runtime
 |-- Agent Registry
 |-- Agent Context
 |-- Tool Registry
 |-- Result Aggregator
 |-- Validation / Retry Policy
 |
 v
Inference Client (HTTPX)
 |
 v
Managed MLX-LM Server subprocess
 |
 v
Local model
```

Supporting components: - Configuration loader - Model lifecycle
manager - Logging and metrics - Optional SQLite task history - Prompt
files and agent definitions

The orchestration application and MLX-LM server are both Python-based,
but MLX-LM initially runs as a separate subprocess. This provides
process isolation and lets the runtime manage startup, health checks,
crashes, and shutdown.

------------------------------------------------------------------------

## 3. Repository structure

Create only the files needed for the current milestone. The following is
the intended structure as the project matures.

``` text
local-swarm/
├── swarm/
│   ├── __init__.py
│   ├── main.py
│   ├── app.py
│   ├── core/
│   │   ├── router.py
│   │   ├── classifier.py
│   │   ├── planner.py
│   │   ├── scheduler.py
│   │   ├── executor.py
│   │   └── task_graph.py
│   ├── agents/
│   │   ├── base.py
│   │   ├── registry.py
│   │   ├── context.py
│   │   ├── result.py
│   │   └── implementations/
│   │       ├── researcher.py
│   │       ├── reasoner.py
│   │       ├── coder.py
│   │       └── validator.py
│   ├── inference/
│   │   ├── manager.py
│   │   ├── process.py
│   │   ├── client.py
│   │   └── health.py
│   ├── tools/
│   │   ├── base.py
│   │   └── registry.py
│   ├── memory/
│   │   └── store.py
│   └── config/
│       └── loader.py
├── prompts/
│   ├── researcher.txt
│   ├── reasoner.txt
│   ├── coder.txt
│   └── validator.txt
├── configs/
│   └── swarm.yaml
├── tests/
│   ├── unit/
│   └── integration/
├── requirements.txt
├── pyproject.toml
├── .gitignore
└── README.md
```

------------------------------------------------------------------------

# 4. Milestone 0 --- Environment and project setup

### Objective

Create a reproducible Python project environment and verify that the
target machine can run MLX-LM.

### Tasks

-   [ ] Confirm the target machine is an Apple Silicon Mac.
-   [ ] Record macOS version, chip generation, and available unified
    memory.
-   [ ] Choose a supported Python version compatible with the selected
    MLX-LM release.
-   [ ] Create the repository and virtual environment.
-   [ ] Add `.gitignore` entries for virtual environments, model files,
    caches, logs, and local secrets.
-   [ ] Install only the initial dependencies.
-   [ ] Verify that MLX and MLX-LM import successfully.
-   [ ] Record the exact Python and package versions.

Suggested initial dependencies:

``` text
mlx-lm
httpx
pydantic
PyYAML
typer
pytest
pytest-asyncio
```

Keep dependencies pinned or constrained in a reproducible way after
verifying compatibility on the target Mac. Do not install FastAPI or
database packages until their milestones require them; SQLite is
included in Python's standard library.

### Acceptance criteria

-   The virtual environment can be recreated.
-   MLX-LM imports successfully.
-   A small test script can invoke the installed MLX-LM tooling.
-   The repository does not contain downloaded model weights or
    virtual-environment files.

------------------------------------------------------------------------

# 5. Milestone 1 --- Configuration and CLI foundation

### Objective

Create a minimal application entry point that loads configuration and
exposes basic commands.

### Tasks

-   [ ] Create the Python package structure.
-   [ ] Add a Typer CLI entry point.
-   [ ] Implement YAML configuration loading.
-   [ ] Validate configuration with Pydantic.
-   [ ] Add clear configuration errors and defaults.
-   [ ] Add structured logging.
-   [ ] Add commands such as `swarm start`, `swarm status`, and
    `swarm ask`.
-   [ ] Keep `swarm ask` as a placeholder until inference works.

Example initial configuration:

``` yaml
runtime:
  mode: managed
  shutdown_grace_seconds: 10

inference:
  provider: mlx-lm
  python_path: .venv/bin/python
  host: 127.0.0.1
  port: 8080
  startup_timeout_seconds: 180

model:
  id: mlx-community/Qwen3-4B-4bit
  max_tokens: 2048

scheduler:
  max_concurrent_requests_per_model: 1
  request_timeout_seconds: 120
```

The model identifier is an example, not a final model recommendation.
Select a model based on available memory, quality needs, license, and
measured performance.

### Acceptance criteria

-   `swarm --help` works.
-   The application loads valid YAML.
-   Invalid or missing configuration produces actionable errors.
-   Defaults are documented and tested.

------------------------------------------------------------------------

# 6. Milestone 2 --- MLX-LM lifecycle manager

### Objective

Make the application responsible for starting, monitoring, and stopping
its inference server.

### Responsibilities

The lifecycle manager must:

1.  Validate the Python executable and MLX-LM installation.
2.  Check whether the selected model is already cached.
3.  Inform the user and obtain approval before a required model
    download.
4.  Check the configured endpoint and port.
5.  Start `mlx_lm.server` as a subprocess when in managed mode.
6.  Capture stdout and stderr without blocking the application.
7.  Poll health/readiness endpoints until the server is ready or startup
    times out.
8.  Verify the expected model is available.
9.  Detect unexpected subprocess termination.
10. Shut down only a process that this application owns.

### Important ownership rule

Never terminate a process merely because it is listening on the
configured port.

Track whether the application created the process. In external-server
mode, the application may connect to a configured server but must not
terminate it.

### Suggested interface

``` python
class InferenceManager:
    async def start(self) -> None:
        ...

    async def stop(self) -> None:
        ...

    async def health(self) -> bool:
        ...

    @property
    def is_running(self) -> bool:
        ...
```

### Startup sequence

``` text
swarm start
    |
    v
Load and validate configuration
    |
    v
Validate Python and MLX-LM
    |
    v
Check model cache
    |
    v
Check endpoint and port
    |
    v
Spawn MLX-LM subprocess
    |
    v
Poll readiness
    |
    v
Verify expected model
    |
    v
Mark inference available
```

### Shutdown sequence

``` text
Receive Ctrl+C / shutdown request
    |
    v
Stop accepting new requests
    |
    v
Cancel or drain active work within grace period
    |
    v
Close inference client
    |
    v
Terminate owned MLX-LM subprocess
    |
    v
Wait for process exit
    |
    v
Force-kill only if graceful termination fails
```

Use `asyncio.create_subprocess_exec`, not a shell command string. Handle
signals and subprocess cleanup carefully.

### Acceptance criteria

-   Starting the application launches MLX-LM.
-   The application does not accept inference work before readiness.
-   Startup timeout and subprocess failure are reported clearly.
-   Ctrl+C shuts down an owned process.
-   An external process is never terminated.
-   Logs from the child process can be inspected.
-   Repeated start/stop cycles do not leave orphaned processes.

------------------------------------------------------------------------

# 7. Milestone 3 --- Inference client

### Objective

Create a small asynchronous client for the MLX-LM OpenAI-compatible API.

### Tasks

-   [ ] Implement an HTTPX async client.
-   [ ] Add chat completion requests.
-   [ ] Add streaming response support.
-   [ ] Add configurable generation parameters.
-   [ ] Add request timeouts and cancellation.
-   [ ] Handle HTTP errors and malformed responses.
-   [ ] Verify that the expected model identifier is used.
-   [ ] Record prompt tokens and completion tokens when available.
-   [ ] Keep provider-specific details behind a small interface.

Suggested interface:

``` python
class ModelProvider:
    async def generate(self, messages, **options):
        ...

    async def stream(self, messages, **options):
        ...

    async def health(self):
        ...
```

### Acceptance criteria

-   A prompt can be sent to the local model.
-   The model response is returned to the CLI.
-   Streaming displays generated text incrementally.
-   Timeouts and cancellation work.
-   No agent framework is required for inference.

------------------------------------------------------------------------

# 8. Milestone 4 --- Agent foundation

### Objective

Define agents as lightweight logical workers that share the same
inference provider.

### Initial agents

  Agent        Primary capability
  ------------ -------------------------------------------------------
  Researcher   Gather and organize information using available tools
  Reasoner     Analyze, compare, and draw conclusions
  Coder        Generate and modify code using permitted tools
  Validator    Check outputs, run tests, and identify errors

### Tasks

-   [ ] Define a common Agent interface.
-   [ ] Define typed Task and AgentResult models.
-   [ ] Implement an Agent Registry.
-   [ ] Load agent definitions and prompts.
-   [ ] Give each agent a separate system prompt and permissions.
-   [ ] Pass task-specific context to each execution.
-   [ ] Keep model configuration separate from agent configuration.
-   [ ] Add unit tests for registration and execution.

Example conceptual interface:

``` python
class Agent:
    @property
    def id(self) -> str:
        ...

    @property
    def capabilities(self) -> set[str]:
        ...

    async def execute(self, task, context):
        ...
```

Agents must not directly invoke other agents. They return results to the
runtime, which decides what executes next.

### Acceptance criteria

-   At least two agents can use the same loaded model.
-   Their prompts and contexts remain independent.
-   The registry can select an agent by capability.
-   Agent failures are returned as structured results.

------------------------------------------------------------------------

# 9. Milestone 5 --- Deterministic router and basic planner

### Objective

Route straightforward requests without an LLM call and create task plans
for multi-step requests.

### Router responsibilities

-   Identify simple request categories.
-   Match required capabilities to registered agents.
-   Detect when a request needs multiple steps.
-   Use a fallback path when classification confidence is insufficient.

Start with transparent rules. Do not build a large keyword engine that
becomes difficult to maintain.

### Planner responsibilities

-   Turn a complex request into tasks.
-   Declare task dependencies.
-   Identify which tasks can run independently.
-   Assign required capabilities, not hard-coded agent names.
-   Set task budgets and deadlines.

Example plan:

``` text
Main request: Evaluate databases for a chat system

Task A: Analyze PostgreSQL
Task B: Analyze CockroachDB
Task C: Analyze MongoDB

Task D: Compare findings
    Depends on A, B, C

Task E: Produce recommendation
    Depends on D
```

### Acceptance criteria

-   Simple requests can be routed directly.
-   A multi-step request produces a valid task plan.
-   Dependencies are represented explicitly.
-   The planner does not schedule a dependent task prematurely.

------------------------------------------------------------------------

# 10. Milestone 6 --- Scheduler and DAG executor

### Objective

Execute independent tasks concurrently while respecting dependencies and
inference resource limits.

### Responsibilities

-   Maintain pending, ready, running, completed, failed, and blocked
    task states.
-   Release tasks when dependencies complete.
-   Enforce priority and concurrency limits.
-   Use bounded queues.
-   Support cancellation and timeouts.
-   Propagate failures to dependent tasks.
-   Keep independent branches running when another branch fails.

### Initial execution policy

-   One active generation request per model.
-   Multiple logical agents may be active.
-   Non-inference operations can run concurrently.
-   Independent inference tasks wait in a bounded queue.
-   Concurrency is configurable and benchmark-driven.

Do not assume that `asyncio.gather()` makes model inference parallel. It
only schedules coroutines; the model server and hardware determine
actual inference concurrency.

### Acceptance criteria

-   Independent tasks are eligible to run without waiting for unrelated
    tasks.
-   Dependent tasks wait for prerequisites.
-   Concurrency limits are respected.
-   Cancellation stops associated work.
-   A failed task does not crash the whole application.
-   No task remains indefinitely stuck in a running state.

------------------------------------------------------------------------

# 11. Milestone 7 --- Structured outputs and result aggregation

### Objective

Make agent handoffs predictable and produce a coherent final answer.

### Tasks

-   [x] Define structured result schemas.
-   [x] Validate outputs at agent boundaries.
-   [x] Preserve task IDs and provenance.
-   [x] Aggregate completed task results.
-   [x] Remove duplicate findings where appropriate.
-   [x] Preserve useful evidence and tool references.
-   [x] Detect missing or contradictory outputs.
-   [x] Return a useful partial result when some independent tasks fail.

Prefer structured JSON outputs for machine-to-machine handoffs. Use
free-form text for user-facing responses when appropriate.

### Acceptance criteria

-   Aggregation receives all completed dependency results.
-   Malformed results are detected.
-   Missing results are not silently treated as successful.
-   The final response distinguishes verified results from failures or
    uncertainty.

------------------------------------------------------------------------

# 12. Milestone 8 --- Tool system

### Objective

Allow agents to perform useful operations beyond text generation.

Start with a small tool interface and a strict permission model.

Potential initial tools:

  Tool             Purpose
  ---------------- ----------------------------------------------
  File reader      Read permitted local files
  File writer      Create or modify files in approved locations
  Shell executor   Run approved commands
  Test runner      Execute project tests
  Web search       Gather external information, if enabled

### Tasks

-   [x] Define a common Tool interface.
-   [x] Implement a Tool Registry.
-   [x] Declare tool permissions per agent.
-   [x] Validate tool inputs.
-   [x] Add execution timeouts.
-   [x] Restrict filesystem access.
-   [x] Require approval for destructive or high-impact operations.
-   [x] Log tool calls and results.

The model may request a tool call, but the runtime validates and
executes it. Never allow model-generated text to become unrestricted
shell execution.

### Acceptance criteria

-   Agents can only access registered, permitted tools.
-   Invalid tool inputs are rejected.
-   Tool timeouts and errors are handled.
-   Destructive operations require explicit safeguards.

------------------------------------------------------------------------

# 13. Milestone 9 --- Validation and bounded retries

### Objective

Improve reliability without creating endless agent loops.

### Tasks

-   [x] Define validation policies by task type.
-   [x] Validate structured output.
-   [x] Run actual tests for coding tasks.
-   [x] Compare outputs against task requirements.
-   [x] Allow bounded retries.
-   [x] Pass concise error details to the responsible agent.
-   [x] Record why a task passed, failed, or was retried.

Start with one retry for ordinary recoverable failures. Do not retry
deterministic errors such as missing dependencies indefinitely.

A validation agent is optional. Prefer deterministic checks where
possible, such as schema validation, tests, and static analysis.

### Acceptance criteria

-   Retries are bounded.
-   A retry has a reason and a changed input or corrective instruction.
-   Failed validation is visible in the final result.
-   Successful tests are reported with their actual outcomes.

------------------------------------------------------------------------

# 14. Milestone 10 --- Persistence and memory

### Objective

Add persistence only when the runtime's execution model is stable.

Use SQLite for: - Request metadata - Task status and timestamps -
Execution history - Agent result metadata - Optional user preferences

Keep active task state in memory initially. Persist large artifacts as
files and store their paths and metadata rather than putting large blobs
in SQLite.

Do not add a vector database until semantic retrieval is an actual
requirement.

### Acceptance criteria

-   Completed request history can be inspected.
-   Persistence can be disabled if not needed.
-   The application can recover or clearly mark interrupted work.
-   Sensitive data is not logged or persisted unnecessarily.

------------------------------------------------------------------------

# 15. Milestone 11 --- Observability and performance optimization

### Objective

Measure the system and optimize based on real bottlenecks.

Track:

  Metric                     Why it matters
  -------------------------- --------------------------------
  Application startup time   Runtime overhead
  Model load time            Time to readiness
  Classification latency     Router overhead
  Planning latency           Planning cost
  Queue wait time            Scheduler bottlenecks
  Time to first token        Perceived responsiveness
  Tokens per second          Inference performance
  Input/output tokens        Context and generation cost
  Total request duration     End-to-end performance
  Peak memory usage          Resource footprint
  Model disk footprint       Storage footprint
  Retry count                Reliability and prompt quality

Potential optimizations, in order of evidence:

1.  Avoid unnecessary LLM calls.
2.  Reduce repeated and irrelevant context.
3.  Reuse the loaded model.
4.  Bound task and inference concurrency.
5.  Stream responses.
6.  Cache deterministic results where safe.
7.  Evaluate MLX-LM generation and KV-cache options.
8.  Consider multiple model profiles only if benchmarks justify the
    memory cost.

Do not optimize by introducing complicated caching, batching, or model
management before collecting baseline measurements.

### Status (implemented)

-   [x] Metrics registry (`swarm.observability`): counters, gauges,
    histograms, summaries; JSON-file persistence across CLI processes.
-   [x] Structured JSON logging via stdlib `logging` (configurable level,
    optional log file).
-   [x] Instrumentation: app startup, model load, classification and
    planning latency, queue wait, TTFT, tokens/sec, token totals, request
    duration, peak memory, model disk footprint, retry count, tool latency.
-   [x] `swarm metrics` CLI; `observability:` config section.
-   [x] Unit tests (`tests/unit/test_observability.py`).

Deliberately not yet implemented (measure first):
caching of deterministic results, batching, multiple model profiles.

------------------------------------------------------------------------

# 16. Testing strategy

Test each layer independently before testing the whole swarm.

  -----------------------------------------------------------------------
  Layer                               Tests
  ----------------------------------- -----------------------------------
  Configuration                       Valid, missing, and invalid
                                      configuration

  Inference manager                   Start, readiness, crash, shutdown,
                                      ownership

  Inference client                    Success, timeout, cancellation,
                                      malformed response

  Agent registry                      Registration, lookup, missing
                                      capability

  Agent execution                     Prompt, context, structured result,
                                      failure

  Router                              Deterministic classifications and
                                      fallback

  Planner                             Task decomposition and dependency
                                      validation

  Scheduler                           Queue limits, dependencies,
                                      cancellation

  Aggregator                          Missing, duplicate, and failed
                                      results

  Tools                               Permission, validation, timeout,
                                      failure

  End-to-end                          User request through final response
  -----------------------------------------------------------------------

Use mocked inference providers for most unit tests. Reserve real MLX-LM
integration tests for a smaller suite that runs on the target Mac.

------------------------------------------------------------------------

# 17. Definition of the first usable version

The first usable release does not need every planned feature.

It is complete when all of the following work:

-   [x] `swarm start` validates the environment.
-   [x] It starts a managed MLX-LM server.
-   [x] It waits for model readiness.
-   [x] `swarm ask` sends a request and streams a response.
-   [x] The application can stop the server it started.
-   [x] The application does not kill an external server.
-   [x] At least two logical agents can use the same model.
-   [x] A request can be routed to an appropriate agent.
-   [x] A multi-step task can be planned and executed.
-   [x] Independent tasks respect the configured concurrency limit.
-   [x] Failures and timeouts are reported clearly.

------------------------------------------------------------------------

# 18. Suggested development order and checkpoints

Follow this sequence rather than implementing all modules
simultaneously.

  Checkpoint   Deliverable                       Must pass before continuing
  ------------ --------------------------------- ---------------------------------------
  C0           Reproducible Python environment   MLX-LM imports
  C1           CLI and configuration             CLI and config tests pass
  C2           Managed model lifecycle           Start, health check, shutdown work
  C3           Inference client                  Local prompt succeeds and streams
  C4           Agent foundation                  Two agents share one provider
  C5           Router and planner                Simple routing and valid task plan
  C6           Scheduler and executor            DAG and bounded execution work
  C7           Aggregator                        Multi-agent result is coherent
  C8           Tool system                       Permission-controlled tool call works
  C9           Validation                        Bounded correction loop works
  C10          Persistence and observability     History and metrics work

For each checkpoint: 1. Implement the smallest useful component. 2.
Write unit tests. 3. Run integration tests where applicable. 4. Record
any architectural decisions. 5. Update this plan and mark completed
items. 6. Move to the next checkpoint only after acceptance criteria
pass.

------------------------------------------------------------------------

## 19. Explicitly out of scope for the initial version

Avoid these until a concrete use case justifies them:

-   Multiple models loaded simultaneously.
-   Agents running in separate operating-system processes.
-   Distributed agent execution across machines.
-   Kubernetes or container orchestration.
-   Redis or Kafka.
-   Vector databases and full RAG infrastructure.
-   Autonomous unlimited agent creation.
-   Unrestricted agent-to-agent messaging.
-   Unbounded recursive planning.
-   Automatic model downloads without approval.
-   A complex web UI.

These are possible future extensions, not prerequisites for a useful
local swarm.

------------------------------------------------------------------------

## 20. First implementation session

Start with the following exact tasks:

1.  Create the `local-swarm` repository.
2.  Create and activate the Python virtual environment.
3.  Verify the target Python version and MLX-LM compatibility.
4.  Install MLX-LM and the minimal project dependencies.
5.  Create `pyproject.toml`, `requirements.txt`, and `.gitignore`.
6.  Create the `swarm` package and CLI entry point.
7.  Implement configuration loading and validation.
8.  Add a basic `swarm --help` and `swarm status` command.
9.  Add tests for configuration loading.
10. Commit the working foundation.

**First-session completion condition:** The project environment is
reproducible, the CLI runs, configuration loads correctly, and MLX-LM is
available. Do not start implementing the scheduler or agent swarm yet.

------------------------------------------------------------------------

## Final architectural principle

Build a reliable local execution engine first, then add intelligence to
it.

The value of this project is not the number of agents or the complexity
of their prompts. It is the ability to route work efficiently, execute
tasks safely, manage a shared local model, and produce reliable results
with minimal resource consumption.
