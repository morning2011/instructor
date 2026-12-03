"""Per-call error attribution for parallel tool-call retries.

When only some parallel tool calls fail validation, the retry message must
give every call its own result:

* accepted calls keep an accepted (non-error) result and their id/name,
* rejected calls carry their specific validation error,
* calls to unknown tools retain their original identity,

instead of copying one aggregate error onto every tool call.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import pytest
from pydantic import BaseModel, ConfigDict, ValidationError

from instructor import Mode
from instructor.v2.core.errors import (
    ParallelResponseParsingError,
    ParallelValidationError,
    ToolCallOutcome,
)
from instructor.v2.core.providers import Provider
from instructor.v2.core.registry import mode_registry
from instructor.v2.dsl.parallel import (
    ParallelModel,
    get_parallel_outcomes,
    validate_parallel_calls,
)
from tests.coverage._openai import chat_completion, tool_call


class User(BaseModel):
    model_config = ConfigDict(title="extract_user")
    name: str
    age: int


class Search(BaseModel):
    model_config = ConfigDict(title="run_search")
    query: str


PARALLEL_MODEL = cast(Any, Iterable[User | Search])


def _mixed_openai_response() -> Any:
    return chat_completion(
        tool_calls=[
            tool_call("extract_user", {"name": "Ada", "age": 36}, "call_ok"),
            tool_call("extract_user", {"name": "Bob", "age": "not-an-int"}, "call_bad"),
            tool_call("mystery_tool", {"weird": 1}, "call_unknown"),
        ]
    )


def test_validate_parallel_calls_collects_every_outcome_before_raising() -> None:
    response = _mixed_openai_response()
    registry = ParallelModel(PARALLEL_MODEL).registry

    with pytest.raises(ParallelResponseParsingError) as error:
        validate_parallel_calls(
            registry=registry,
            calls=response.choices[0].message.tool_calls,
            extract=lambda call: (
                call.id,
                call.function.name,
                call.function.arguments,
            ),
            mode=Mode.PARALLEL_TOOLS,
            raw_response=response,
            strict=True,
        )

    outcomes = error.value.outcomes
    assert [outcome.index for outcome in outcomes] == [0, 1, 2]
    assert [outcome.tool_call_id for outcome in outcomes] == [
        "call_ok",
        "call_bad",
        "call_unknown",
    ]
    assert [outcome.name for outcome in outcomes] == [
        "extract_user",
        "extract_user",
        "mystery_tool",
    ]

    accepted = outcomes[0]
    assert accepted.accepted
    assert isinstance(accepted.result, User)
    assert accepted.result.name == "Ada"

    field_failure = outcomes[1]
    assert field_failure.rejected
    assert isinstance(field_failure.error, ValidationError)
    assert "age" in str(field_failure.error)

    unknown_failure = outcomes[2]
    assert unknown_failure.rejected
    assert "mystery_tool" in str(unknown_failure.error)

    # Structural failures keep the historical ResponseParsingError contract.
    assert isinstance(error.value, ParallelResponseParsingError)
    assert error.value.raw_response is response
    assert "mystery_tool" in str(error.value)


def test_pure_field_failures_remain_pydantic_validation_errors() -> None:
    response = chat_completion(
        tool_calls=[
            tool_call("extract_user", {"name": "Ada", "age": 36}, "call_ok"),
            tool_call("extract_user", {"name": "Bob", "age": "x"}, "call_bad"),
        ]
    )
    handler = mode_registry.get_handlers(Provider.OPENAI, Mode.PARALLEL_TOOLS)

    with pytest.raises(ValidationError) as error:
        handler.response_parser(
            response=response,
            response_model=cast(Any, Iterable[User]),
            validation_context=None,
            strict=True,
            stream=False,
            is_async=False,
        )
    assert isinstance(error.value, ParallelValidationError)
    outcomes = get_parallel_outcomes(error.value)
    assert outcomes is not None
    assert outcomes[0].accepted and outcomes[1].rejected


def test_openai_reask_attributes_one_tool_message_per_call() -> None:
    response = _mixed_openai_response()
    handler = mode_registry.get_handlers(Provider.OPENAI, Mode.PARALLEL_TOOLS)

    with pytest.raises(ParallelResponseParsingError) as error:
        handler.response_parser(
            response=response,
            response_model=PARALLEL_MODEL,
            validation_context=None,
            strict=True,
            stream=False,
            is_async=False,
        )

    reask = handler.reask_handler(
        kwargs={"messages": [{"role": "user", "content": "extract"}]},
        response=response,
        exception=error.value,
    )

    tool_messages = {
        message["tool_call_id"]: message
        for message in reask["messages"]
        if message["role"] == "tool"
    }
    assert set(tool_messages) == {"call_ok", "call_bad", "call_unknown"}

    accepted_message = tool_messages["call_ok"]
    assert accepted_message["name"] == "extract_user"
    assert "accepted" in accepted_message["content"]

    failed_message = tool_messages["call_bad"]
    assert failed_message["name"] == "extract_user"
    assert "not-an-int" in failed_message["content"]
    assert "Validation Error" in failed_message["content"]

    unknown_message = tool_messages["call_unknown"]
    assert unknown_message["name"] == "mystery_tool"
    assert "mystery_tool" in unknown_message["content"]

    # Every call receives distinct feedback rather than one copied error.
    contents = {message["content"] for message in tool_messages.values()}
    assert len(contents) == 3


def test_mistral_reask_uses_the_same_per_call_contract() -> None:
    response = _mixed_openai_response()
    handler = mode_registry.get_handlers(Provider.MISTRAL, Mode.TOOLS)

    with pytest.raises(ParallelResponseParsingError) as error:
        handler.response_parser(
            response=response,
            response_model=PARALLEL_MODEL,
            validation_context=None,
            strict=True,
            stream=False,
            is_async=False,
        )

    reask = handler.reask_handler(
        kwargs={"messages": []}, response=response, exception=error.value
    )
    tool_messages = [m for m in reask["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_messages] == [
        "call_ok",
        "call_bad",
        "call_unknown",
    ]
    assert "accepted" in tool_messages[0]["content"]
    assert "not-an-int" in tool_messages[1]["content"]
    assert "mystery_tool" in tool_messages[2]["content"]


def _anthropic_response() -> Any:
    anthropic = pytest.importorskip("anthropic.types")
    return anthropic.Message.model_validate(
        {
            "id": "msg_parallel",
            "type": "message",
            "role": "assistant",
            "model": "local-model",
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "content": [
                {
                    "type": "tool_use",
                    "id": "tu_ok",
                    "name": "extract_user",
                    "input": {"name": "Ada", "age": 36},
                },
                {
                    "type": "tool_use",
                    "id": "tu_bad",
                    "name": "extract_user",
                    "input": {"name": "Bob", "age": "nope"},
                },
                {
                    "type": "tool_use",
                    "id": "tu_unknown",
                    "name": "mystery_tool",
                    "input": {},
                },
            ],
        }
    )


def test_anthropic_reask_marks_accepted_and_rejected_tool_results() -> None:
    response = _anthropic_response()
    handler = mode_registry.get_handlers(Provider.ANTHROPIC, Mode.PARALLEL_TOOLS)

    with pytest.raises(ParallelResponseParsingError) as error:
        handler.response_parser(
            response=response,
            response_model=PARALLEL_MODEL,
            validation_context=None,
            strict=True,
            stream=False,
            is_async=False,
        )

    reask = handler.reask_handler(
        kwargs={"messages": []}, response=response, exception=error.value
    )

    # Every tool_use id must get a tool_result (Anthropic 400 contract).
    correction = reask["messages"][-1]
    blocks = {block["tool_use_id"]: block for block in correction["content"]}
    assert set(blocks) == {"tu_ok", "tu_bad", "tu_unknown"}
    assert all(block["type"] == "tool_result" for block in blocks.values())

    assert blocks["tu_ok"]["is_error"] is False
    assert "accepted" in blocks["tu_ok"]["content"]
    assert blocks["tu_bad"]["is_error"] is True
    assert "nope" in blocks["tu_bad"]["content"]
    assert blocks["tu_unknown"]["is_error"] is True
    assert "mystery_tool" in blocks["tu_unknown"]["content"]


def test_vertexai_reask_emits_one_function_response_per_call() -> None:
    pytest.importorskip("vertexai.generative_models")
    gm = pytest.importorskip("vertexai.generative_models")

    response = gm.GenerationResponse.from_dict(
        {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "function_call": {
                                    "name": "VertexUser",
                                    "args": {"name": "Ada", "age": 36},
                                }
                            },
                            {
                                "function_call": {
                                    "name": "Mystery",
                                    "args": {},
                                }
                            },
                        ],
                    }
                }
            ]
        }
    )

    class VertexUser(BaseModel):
        name: str
        age: int

    from instructor.v2.providers.vertexai.parallel import VertexAIParallelModel

    parallel_model = VertexAIParallelModel(cast(Any, Iterable[VertexUser]))
    handler = mode_registry.get_handlers(Provider.VERTEXAI, Mode.PARALLEL_TOOLS)

    with pytest.raises(ParallelResponseParsingError) as error:
        parallel_model.from_response(
            response,
            mode=Mode.VERTEXAI_PARALLEL_TOOLS,
            strict=True,
        )

    reask = handler.reask_handler(
        kwargs={"contents": []}, response=response, exception=error.value
    )
    correction = reask["contents"][-1]
    function_responses = [
        part.function_response
        for part in correction.parts
        if getattr(part, "function_response", None) is not None
    ]
    assert [part.name for part in function_responses] == [
        "VertexUser",
        "Mystery",
    ]
    assert "accepted" in function_responses[0].response["content"]
    assert "Mystery" in function_responses[1].response["content"]


def test_parallel_validation_errors_survive_pickle() -> None:
    import pickle

    response = _mixed_openai_response()
    handler = mode_registry.get_handlers(Provider.OPENAI, Mode.PARALLEL_TOOLS)
    with pytest.raises(ParallelResponseParsingError) as error:
        handler.response_parser(
            response=response,
            response_model=PARALLEL_MODEL,
            validation_context=None,
            strict=True,
            stream=False,
            is_async=False,
        )

    restored = pickle.loads(pickle.dumps(error.value))
    assert isinstance(restored, ParallelResponseParsingError)
    assert [outcome.tool_call_id for outcome in restored.outcomes] == [
        "call_ok",
        "call_bad",
        "call_unknown",
    ]

    field_response = chat_completion(
        tool_calls=[
            tool_call("extract_user", {"name": "Ada", "age": 36}, "call_ok"),
            tool_call("extract_user", {"name": "Bob", "age": "x"}, "call_bad"),
        ]
    )
    with pytest.raises(ParallelValidationError) as field_error:
        handler.response_parser(
            response=field_response,
            response_model=cast(Any, Iterable[User]),
            validation_context=None,
            strict=True,
            stream=False,
            is_async=False,
        )
    restored_field_error = pickle.loads(pickle.dumps(field_error.value))
    assert isinstance(restored_field_error, ValidationError)
    assert len(restored_field_error.outcomes) == 2
    assert restored_field_error.outcomes[0].accepted


def test_successful_response_has_no_outcome_metadata() -> None:
    response = chat_completion(
        tool_calls=[
            tool_call("extract_user", {"name": "Ada", "age": 36}, "call_1"),
            tool_call("run_search", {"query": "kittens"}, "call_2"),
        ]
    )
    handler = mode_registry.get_handlers(Provider.OPENAI, Mode.PARALLEL_TOOLS)
    results = list(
        handler.response_parser(
            response=response,
            response_model=PARALLEL_MODEL,
            validation_context=None,
            strict=True,
            stream=False,
            is_async=False,
        )
    )
    assert [type(item).__name__ for item in results] == ["User", "Search"]


def test_outcome_dataclass_helpers() -> None:
    accepted = ToolCallOutcome("c1", "A", 0, True, result=object())
    rejected = ToolCallOutcome("c2", "B", 1, False, error=ValueError("bad"))
    assert accepted.rejected is False
    assert rejected.rejected is True
    assert get_parallel_outcomes(ValueError("no metadata")) is None
    assert get_parallel_outcomes(rejected) is None
