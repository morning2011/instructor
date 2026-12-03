import json
from typing import (
    Any,
    Generic,
    Optional,
    TypeVar,
    cast,
    overload,
    get_args,
    get_origin,
)
from collections.abc import Callable, Generator, Iterable
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from instructor.v2.core.errors import (
    ParallelResponseParsingError,
    ResponseParsingError,
    ToolCallOutcome,
    build_parallel_validation_error,
)
from instructor.v2.core.mode import Mode

from instructor.v2.core.utils import UNION_ORIGINS

T = TypeVar("T", bound=BaseModel)


class ParallelBase(Generic[T]):
    def __init__(self, *models: type[T]):
        # Note that for everything else we've created a class, but for parallel base it is an instance
        assert len(models) > 0, "At least one model is required"
        self.models = models
        self.registry: dict[str, type[T]] = {}
        for model in models:
            name = self._get_model_name(model)
            if name in self.registry:
                raise ValueError(
                    f"Parallel response models must have unique tool names: {name!r} "
                    "is used by more than one model. Rename the models or their schema titles."
                )
            self.registry[name] = model

    def _get_model_name(self, model: type[T]) -> str:
        # OpenAI and Anthropic tool declarations use the JSON schema title.
        return model.model_json_schema()["title"]

    def from_response(
        self,
        response: Any,
        mode: Mode,
        validation_context: Optional[Any] = None,
        strict: Optional[bool] = None,
    ) -> Generator[T, None, None]:
        # Validate the complete non-streaming response before it leaves retry.
        choices = getattr(response, "choices", None)
        if not choices:
            raise ResponseParsingError(
                "No choices in OpenAI response",
                mode=str(mode.value),
                raw_response=response,
            )

        message = choices[0].message
        tool_calls = getattr(message, "tool_calls", None) or []
        if not tool_calls:
            raise ResponseParsingError(
                "No tool calls in response",
                mode=str(mode.value),
                raw_response=response,
            )

        outcomes = validate_parallel_calls(
            registry=self.registry,
            calls=tool_calls,
            extract=lambda tool_call: (
                getattr(tool_call, "id", None),
                tool_call.function.name,
                tool_call.function.arguments,
            ),
            mode=mode,
            raw_response=response,
            validation_context=validation_context,
            strict=strict,
        )
        return (cast(T, outcome.result) for outcome in outcomes)


def validate_parallel_calls(
    *,
    registry: dict[str, type[T]],
    calls: Iterable[Any],
    extract: Callable[[Any], tuple[Any, Any, Any]],
    mode: Any,
    raw_response: Any,
    validation_context: Optional[Any] = None,
    strict: Optional[bool] = None,
) -> list[ToolCallOutcome]:
    """Validate every parallel tool call, attributing errors per call.

    Each call is validated independently so that one bad call no longer
    discards the results of the others. Returns one
    :class:`~instructor.v2.core.errors.ToolCallOutcome` per call in response
    order and raises :class:`~instructor.v2.core.errors.ParallelValidationError`
    if any call was rejected. Reask handlers inspect the raised exception's
    ``outcomes`` to build a per-call retry message.

    Args:
        registry: Mapping of declared tool names to their Pydantic models.
        calls: The provider's raw tool-call objects, in response order.
        extract: Callback returning ``(tool_call_id, name, arguments)`` for a
            raw call. ``arguments`` may be a JSON string or a JSON-compatible
            object (dict/list), matching OpenAI- and Google-style payloads.
        mode: Mode used for unknown-tool error messages.
        raw_response: Full provider response, attached to any raised error.
        validation_context: Optional Pydantic validation context.
        strict: Optional Pydantic strict mode flag.
    """
    mode_value = getattr(mode, "value", mode)
    outcomes: list[ToolCallOutcome] = []
    for index, call in enumerate(calls):
        tool_call_id, name, arguments = extract(call)
        tool_call_id = None if tool_call_id is None else str(tool_call_id)
        name = None if name is None else str(name)
        try:
            model_class = model_for_tool_name(
                registry,
                name or "",
                mode=mode,
                raw_response=raw_response,
            )
            if isinstance(arguments, str):
                json_str = arguments
            else:
                json_str = json.dumps(arguments)
            result = model_class.model_validate_json(
                json_str,
                context=validation_context,
                strict=strict,
            )
        except Exception as exc:  # noqa: BLE001 - re-raised as an attributed outcome
            outcomes.append(
                ToolCallOutcome(
                    tool_call_id=tool_call_id,
                    name=name,
                    index=index,
                    accepted=False,
                    error=exc,
                )
            )
            continue
        outcomes.append(
            ToolCallOutcome(
                tool_call_id=tool_call_id,
                name=name,
                index=index,
                accepted=True,
                result=result,
            )
        )

    rejected_outcomes = [outcome for outcome in outcomes if outcome.rejected]
    if rejected_outcomes:
        # Preserve the historical exception contract: structural failures
        # (unknown tool names, unparseable payloads) remain ResponseParsingError
        # instances with raw_response attached; pure Pydantic field failures
        # remain Pydantic ValidationError instances. Both carry per-call
        # outcomes so reask handlers can attribute feedback individually.
        only_field_errors = all(
            isinstance(outcome.error, PydanticValidationError)
            for outcome in rejected_outcomes
        )
        if only_field_errors:
            raise build_parallel_validation_error(
                outcomes,
                mode=None if mode_value is None else str(mode_value),
                raw_response=raw_response,
            )
        raise ParallelResponseParsingError(
            outcomes,
            mode=None if mode_value is None else str(mode_value),
            raw_response=raw_response,
        )
    return outcomes


def parallel_retry_instruction(outcome: ToolCallOutcome) -> str:
    """Retry feedback describing one tool call's own validation result."""
    identity = outcome.name or "unnamed tool call"
    if outcome.accepted:
        return (
            f"Tool call {identity} was accepted. Keep this result unchanged and "
            "only re-issue the calls that failed validation."
        )
    return (
        f"Validation Error found for tool call {identity}:\n"
        f"{outcome.error}\n"
        "Recall the function correctly, fix the errors"
    )


def get_parallel_outcomes(
    exception: BaseException,
) -> list[ToolCallOutcome] | None:
    """Return per-call outcomes if ``exception`` is a parallel aggregate error."""
    outcomes = getattr(exception, "outcomes", None)
    if isinstance(outcomes, list) and outcomes:
        return outcomes
    return None


def openai_parallel_reask_messages(
    tool_calls: Iterable[Any],
    exception: Exception,
    outcomes: list[ToolCallOutcome] | None = None,
) -> list[dict[str, Any]]:
    """Build one OpenAI ``tool``-role message per call with its own result.

    Accepted calls receive a success payload (no ``is_error`` flag, matching
    OpenAI's tool-message contract); rejected calls receive their own
    validation error instead of a copy of someone else's.
    """
    if outcomes is None:
        resolved = get_parallel_outcomes(exception)
        if resolved is None:
            raise ValueError(
                "openai_parallel_reask_messages requires parallel outcomes"
            )
        outcomes = resolved
    by_id = {
        outcome.tool_call_id: outcome
        for outcome in outcomes
        if outcome.tool_call_id is not None
    }
    by_index = {outcome.index: outcome for outcome in outcomes}
    messages: list[dict[str, Any]] = []
    for position, tool_call in enumerate(tool_calls):
        outcome = by_id.get(getattr(tool_call, "id", None)) or by_index.get(position)
        if outcome is None:
            # The exception should always cover every call; keep a defensive
            # fallback so a malformed outcome set cannot crash the retry.
            content = (
                "Validation Error found:\n"
                f"{exception}\n"
                "Recall the function correctly, fix the errors"
            )
        else:
            content = parallel_retry_instruction(outcome)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": tool_call.function.name,
                "content": content,
            }
        )
    return messages


def anthropic_parallel_reask_content(
    exception: Exception,
    outcomes: list[ToolCallOutcome] | None = None,
) -> list[dict[str, Any]]:
    """Build one Anthropic ``tool_result`` block per tool_use with its own result.

    Anthropic requires a tool_result for every tool_use id of the previous
    turn. Accepted calls are reported with ``is_error=False`` so the model
    knows those values were kept; rejected calls carry their specific error
    with ``is_error=True``.
    """
    if outcomes is None:
        resolved = get_parallel_outcomes(exception)
        if resolved is None:
            raise ValueError(
                "anthropic_parallel_reask_content requires parallel outcomes"
            )
        outcomes = resolved
    blocks: list[dict[str, Any]] = []
    for outcome in outcomes:
        blocks.append(
            {
                "type": "tool_result",
                "tool_use_id": outcome.tool_call_id,
                "content": parallel_retry_instruction(outcome),
                "is_error": outcome.rejected,
            }
        )
    return blocks


def vertexai_parallel_reask_parts(
    exception: Exception,
    outcomes: list[ToolCallOutcome] | None = None,
) -> list[Any]:
    """Build one VertexAI function-response part per function call."""
    if outcomes is None:
        resolved = get_parallel_outcomes(exception)
        if resolved is None:
            raise ValueError("vertexai_parallel_reask_parts requires parallel outcomes")
        outcomes = resolved
    gm = _vertexai_generative_models()
    parts: list[Any] = []
    for outcome in outcomes:
        parts.append(
            gm.Part.from_function_response(
                name=outcome.name,
                response={"content": parallel_retry_instruction(outcome)},
            )
        )
    return parts


def _vertexai_generative_models() -> Any:
    try:
        import vertexai.generative_models as gm  # type: ignore[import-not-found]
    except ImportError as err:  # pragma: no cover - vertexai is an optional dep
        raise ImportError(
            "vertexai is required for VertexAI parallel reask handling. "
            "Install it with: pip install google-cloud-aiplatform"
        ) from err
    return gm


def is_union_type(typehint: object) -> bool:
    return get_origin(get_args(typehint)[0]) in UNION_ORIGINS


def model_for_tool_name(
    registry: dict[str, type[T]],
    name: str,
    *,
    mode: Any = None,
    raw_response: Any = None,
) -> type[T]:
    """Return the model for a tool name, or raise if the name was not registered."""
    model = registry.get(name)
    if model is not None:
        return model
    expected = ", ".join(sorted(registry))
    mode_value = getattr(mode, "value", mode)
    raise ResponseParsingError(
        f"Unknown tool call {name!r}. Expected one of: {expected}.",
        mode=None if mode_value is None else str(mode_value),
        raw_response=raw_response,
    )


def get_types_array(typehint: object) -> tuple[type[Any], ...]:
    should_be_iterable = get_origin(typehint)

    if should_be_iterable is not Iterable:
        raise TypeError(f"Model should be with Iterable instead of {typehint}")

    if is_union_type(typehint):
        # works for Iterable[Union[int, str]], Iterable[int | str]
        return get_args(get_args(typehint)[0])

    # works for Iterable[int]
    return get_args(typehint)


def handle_parallel_model(typehint: object) -> list[dict[str, Any]]:
    # Import at runtime to avoid circular import
    from instructor.v2.core.function_calls import ResponseSchema, openai_schema

    return [
        {
            "type": "function",
            "function": cast(type[ResponseSchema], openai_schema(model)).openai_schema,
        }
        for model in ParallelModel(typehint).models
    ]


def handle_anthropic_parallel_model(
    typehint: object,
) -> list[dict[str, Any]]:
    """Compatibility shim for Anthropic-owned parallel schema generation."""
    from instructor.v2.providers.anthropic.parallel import handle_parallel_model

    return handle_parallel_model(typehint)


@overload
def ParallelModel(typehint: type[Iterable[T]]) -> ParallelBase[T]: ...


@overload
def ParallelModel(typehint: object) -> ParallelBase[Any]: ...


def ParallelModel(typehint: object) -> ParallelBase[Any]:
    return ParallelBase(*get_types_array(typehint))


def VertexAIParallelModel(typehint: type[Iterable[T]]) -> ParallelBase[T]:
    """Compatibility shim for the VertexAI-owned parallel model."""
    from instructor.v2.providers.vertexai.parallel import (
        VertexAIParallelModel as factory,
    )

    return factory(typehint)


def AnthropicParallelModel(typehint: type[Iterable[T]]) -> ParallelBase[T]:
    """Compatibility shim for the Anthropic-owned parallel model."""
    from instructor.v2.providers.anthropic.parallel import (
        AnthropicParallelModel as factory,
    )

    return factory(typehint)
