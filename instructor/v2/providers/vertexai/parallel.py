"""VertexAI-specific parallel response helpers."""

from __future__ import annotations

from collections.abc import Generator, Iterable
from typing import Any, TypeVar, cast

from pydantic import BaseModel

from instructor.v2.core.mode import Mode
from instructor.v2.dsl.parallel import (
    ParallelBase,
    get_types_array,
    validate_parallel_calls,
)

T = TypeVar("T", bound=BaseModel)


class VertexAIParallelBase(ParallelBase[T]):
    def _get_model_name(self, model: type[T]) -> str:
        # VertexAI function declarations use the Python class name.
        return model.__name__

    def from_response(
        self,
        response: Any,
        mode: Mode,
        validation_context: Any | None = None,
        strict: bool | None = None,
    ) -> Generator[T, None, None]:
        if not response or not response.candidates:
            return (result for result in ())

        function_parts: list[Any] = []
        for candidate in response.candidates:
            if not candidate.content or not candidate.content.parts:
                continue
            for part in candidate.content.parts:
                if hasattr(part, "function_call") and part.function_call is not None:
                    function_parts.append(part)

        outcomes = validate_parallel_calls(
            registry=self.registry,
            calls=function_parts,
            extract=lambda part: (
                None,
                part.function_call.name,
                part.function_call.args,
            ),
            mode=mode,
            raw_response=response,
            validation_context=validation_context,
            strict=strict,
        )
        return (cast(T, outcome.result) for outcome in outcomes)


def VertexAIParallelModel(typehint: type[Iterable[T]]) -> VertexAIParallelBase[T]:
    return VertexAIParallelBase(*get_types_array(typehint))
