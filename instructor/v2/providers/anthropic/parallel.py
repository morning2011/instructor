"""Anthropic-specific parallel response helpers."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from typing import Any, TypeVar, cast, overload

from pydantic import BaseModel

from instructor.v2.core.function_calls import ResponseSchema, openai_schema
from instructor.v2.core.mode import Mode
from instructor.v2.dsl.parallel import (
    ParallelBase,
    get_types_array,
    validate_parallel_calls,
)

T = TypeVar("T", bound=BaseModel)


def handle_parallel_model(typehint: object) -> list[dict[str, Any]]:
    """Build Anthropic tool schemas for a parallel model."""
    return [
        cast(type[ResponseSchema], openai_schema(model)).anthropic_schema
        for model in AnthropicParallelModel(typehint).models
    ]


class AnthropicParallelBase(ParallelBase[T]):
    def from_response(
        self,
        response: Any,
        mode: Mode,
        validation_context: Any | None = None,
        strict: bool | None = None,
    ) -> Generator[T, None, None]:
        if not response or not hasattr(response, "content"):
            return (result for result in ())

        tool_uses = [
            content
            for content in response.content
            if getattr(content, "type", None) == "tool_use"
        ]
        outcomes = validate_parallel_calls(
            registry=self.registry,
            calls=tool_uses,
            extract=lambda content: (
                getattr(content, "id", None),
                content.name,
                content.input,
            ),
            mode=mode,
            raw_response=response,
            validation_context=validation_context,
            strict=strict,
        )
        return (cast(T, outcome.result) for outcome in outcomes)


@overload
def AnthropicParallelModel(typehint: type[Iterable[T]]) -> AnthropicParallelBase[T]: ...


@overload
def AnthropicParallelModel(typehint: object) -> AnthropicParallelBase[Any]: ...


def AnthropicParallelModel(typehint: object) -> AnthropicParallelBase[Any]:
    return AnthropicParallelBase(*get_types_array(typehint))
