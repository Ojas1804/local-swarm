"""Task decomposition: break multi-step requests into individual tasks.

Decomposes complex user requests into atomic tasks with explicit
dependencies and required capabilities, using deterministic rules.
"""

from __future__ import annotations

from typing import Optional

from swarm.agents.base import Task
from swarm.core.classifier import ClassificationResult
from swarm.core.task_graph import TaskGraph


class TaskDecomposer:
    """Decomposes multi-step requests into task DAGs.

    Uses category-specific decomposition templates to create tasks
    with appropriate capabilities and dependencies.
    """

    # Decomposition templates per category
    _TEMPLATES: dict[str, dict] = {
        "analysis": {
            "subtasks": [
                {
                    "name": "research",
                    "description": "Gather information about {topic}",
                    "capabilities": {"research", "information_gathering"},
                    "depends_on": [],
                },
                {
                    "name": "compare",
                    "description": "Compare and contrast aspects of {topic}",
                    "capabilities": {"analysis", "reasoning"},
                    "depends_on": ["research"],
                },
                {
                    "name": "conclude",
                    "description": "Draw conclusions from the analysis of {topic}",
                    "capabilities": {"reasoning", "summarization"},
                    "depends_on": ["compare"],
                },
            ],
        },
        "planning": {
            "subtasks": [
                {
                    "name": "decompose",
                    "description": "Break down {topic} into actionable steps",
                    "capabilities": {"planning", "reasoning"},
                    "depends_on": [],
                },
                {
                    "name": "detail",
                    "description": "Create detailed specifications for each step of {topic}",
                    "capabilities": {"planning", "reasoning"},
                    "depends_on": ["decompose"],
                },
            ],
        },
        "research": {
            "subtasks": [
                {
                    "name": "gather",
                    "description": "Gather comprehensive information on {topic}",
                    "capabilities": {"research", "information_gathering"},
                    "depends_on": [],
                },
                {
                    "name": "synthesize",
                    "description": "Synthesize findings on {topic} into a coherent summary",
                    "capabilities": {"summarization", "reasoning"},
                    "depends_on": ["gather"],
                },
            ],
        },
        "coding": {
            "subtasks": [
                {
                    "name": "design",
                    "description": "Design the solution for {topic}",
                    "capabilities": {"planning", "reasoning"},
                    "depends_on": [],
                },
                {
                    "name": "implement",
                    "description": "Write code for {topic}",
                    "capabilities": {"coding", "code_generation"},
                    "depends_on": ["design"],
                },
                {
                    "name": "test",
                    "description": "Test and validate the implementation of {topic}",
                    "capabilities": {"testing", "validation", "debugging"},
                    "depends_on": ["implement"],
                },
            ],
        },
        "validation": {
            "subtasks": [
                {
                    "name": "analyze",
                    "description": "Analyze {topic} for potential issues",
                    "capabilities": {"analysis", "error_detection"},
                    "depends_on": [],
                },
                {
                    "name": "test",
                    "description": "Run validation tests on {topic}",
                    "capabilities": {"testing", "validation"},
                    "depends_on": ["analyze"],
                },
                {
                    "name": "report",
                    "description": "Report validation results for {topic}",
                    "capabilities": {"summarization", "reasoning"},
                    "depends_on": ["test"],
                },
            ],
        }
    }

    def decompose(
        self,
        request: str,
        classification: ClassificationResult,
    ) -> TaskGraph:
        """Decompose a request into a task graph.

        Args:
            request: The user's original request.
            classification: The classification result from the classifier.

        Returns:
            A TaskGraph with tasks, dependencies, and capabilities.
        """
        graph = TaskGraph()
        category = classification.category

        # If no template matches, create a single task
        if category not in self._TEMPLATES:
            task = Task(
                description=request,
                required_capabilities=classification.required_capabilities,
            )
            graph.add_task(task)
            return graph

        template = self._TEMPLATES[category]
        task_ids: dict[str, str] = {}

        # Create tasks from template
        for subtask in template["subtasks"]:
            task = Task(
                description=subtask["description"].format(topic=request),
                required_capabilities=subtask["capabilities"],
            )
            task_ids[subtask["name"]] = task.id
            graph.add_task(task)

        # Add dependencies
        for subtask in template["subtasks"]:
            task_id = task_ids[subtask["name"]]
            for dep_name in subtask["depends_on"]:
                dep_id = task_ids[dep_name]
                graph.tasks[task_id].dependencies.append(dep_id)

        return graph

    def register_template(
        self,
        category: str,
        subtasks: list[dict],
        description: Optional[str] = None,
    ) -> None:
        """Register a custom decomposition template.

        Args:
            category: The request category this template applies to.
            subtasks: List of subtask definitions with keys:
                name, description, capabilities (set), depends_on (list).
            description: Optional description template for the overall task.
        """
        self._TEMPLATES[category] = {
            "description": description or f"{category} {{topic}}",
            "subtasks": subtasks,
        }