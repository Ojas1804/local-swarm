"""Inference package for the swarm runtime.

Manages the MLX-LM server lifecycle and provides an async client for
local model inference.
"""

from swarm.inference.client import ModelProvider
from swarm.inference.health import MLXLMHealth
from swarm.inference.manager import (
    InferenceManager,
    InferenceManagerError,
    ModelDownloadRefused,
)
from swarm.inference.process import MLXLMProcess, SubprocessError
from swarm.inference.types import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    InferenceError,
    Message,
    StreamingChunk,
    Usage,
)

__all__ = [
    "ModelProvider",
    "MLXLMHealth",
    "MLXLMProcess",
    "InferenceManager",
    "InferenceManagerError",
    "ModelDownloadRefused",
    "SubprocessError",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "InferenceError",
    "Message",
    "StreamingChunk",
    "Usage",
]