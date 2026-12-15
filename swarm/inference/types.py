"""Typed models for the MLX-LM OpenAI-compatible chat completion API.

These models describe the request/response shapes for the local MLX-LM
server, which exposes an OpenAI-compatible ``/v1/chat/completions``
endpoint.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field


class Message(BaseModel):
    """A single chat message."""

    role: Literal["system", "user", "assistant", "tool"] = Field(
        ..., description="The role of the message author."
    )
    content: str = Field(..., description="The message content.")


class ChatCompletionRequest(BaseModel):
    """Request body for POST /v1/chat/completions."""

    model: str = Field(..., description="The model identifier to use.")
    messages: list[Message] = Field(..., description="The conversation messages.")
    temperature: Optional[float] = Field(
        default=0.7, ge=0.0, le=2.0, description="Sampling temperature."
    )
    max_tokens: Optional[int] = Field(
        default=None, ge=1, description="Maximum tokens to generate."
    )
    stream: bool = Field(
        default=False, description="Whether to stream the response."
    )
    top_p: Optional[float] = Field(
        default=None, ge=0.0, le=1.0, description="Nucleus sampling probability."
    )
    stop: Optional[list[str]] = Field(
        default=None, description="Sequences at which to stop generation."
    )


class ChatCompletionChoice(BaseModel):
    """A single choice in a chat completion response."""

    index: int = Field(0, description="The choice index.")
    message: Message = Field(..., description="The generated message.")
    finish_reason: Optional[str] = Field(
        default=None, description="The reason generation stopped."
    )


class Usage(BaseModel):
    """Token usage statistics."""

    prompt_tokens: int = Field(0, description="Number of prompt tokens.")
    completion_tokens: int = Field(0, description="Number of completion tokens.")
    total_tokens: int = Field(0, description="Total token count.")


class ChatCompletionResponse(BaseModel):
    """Response body for POST /v1/chat/completions."""

    id: str = Field(..., description="The completion ID.")
    object: str = Field("chat.completion", description="The object type.")
    created: int = Field(..., description="Unix timestamp of creation.")
    model: str = Field(..., description="The model used.")
    choices: list[ChatCompletionChoice] = Field(..., description="The choices.")
    usage: Optional[Usage] = Field(
        default=None, description="Token usage statistics."
    )


class StreamingChunk(BaseModel):
    """A single SSE streaming chunk."""

    id: str = Field(..., description="The completion ID.")
    object: str = Field("chat.completion.chunk", description="The object type.")
    created: int = Field(..., description="Unix timestamp of creation.")
    model: str = Field(..., description="The model used.")
    choices: list[dict] = Field(..., description="The delta choices.")


class InferenceError(Exception):
    """Raised when inference fails."""

    def __init__(
        self, message: str, status_code: Optional[int] = None, body: Optional[str] = None
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body