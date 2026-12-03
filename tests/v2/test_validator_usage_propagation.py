"""Regression tests for usage accounting of model calls nested in validators.

When a Pydantic validator (e.g. ``llm_validator``) calls the model again
while the outer attempt is parsing, the nested retry loop's token usage
must be folded into the outer attempt's cumulative total -- for both the
sync and async retry paths, for successful and failed nested calls, and
with a nested call's own retries counted exactly once. Validation error
propagation is unchanged.

All transports are scripted in-process SDK-shaped payloads; no network or
mocking of instructor internals is used.
"""

from __future__ import annotations

import json
from typing import Annotated, Any, cast

import pytest
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, BeforeValidator, ValidationError

from instructor.v2.core.client import AsyncInstructor, Instructor
from instructor.v2.core.errors import InstructorRetryException, TokenBudgetExceeded
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.mode import Mode
from instructor.v2.core.patch import patch_v2
from instructor.v2.core.providers import Provider
from instructor.v2.core.retry import _initialize_usage
from instructor.v2.core.usage_context import (
    get_nested_usage_collector,
    nested_validation_usage,
    report_nested_usage,
)
from instructor.v2.validation.llm_validators import llm_validator


def tool_completion(
    arguments: dict[str, Any] | str, total_tokens: int
) -> ChatCompletion:
    """Build a non-streaming OpenAI tool-call completion with explicit usage."""
    args = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return ChatCompletion.model_validate(
        {
            "id": "nested-usage-audit",
            "created": 0,
            "model": "audit-model",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call-audit",
                                "type": "function",
                                "function": {
                                    "name": "AuditModel",
                                    "arguments": args,
                                },
                            }
                        ],
                    },
                }
            ],
            "usage": {
                "prompt_tokens": max(total_tokens - 10, 0),
                "completion_tokens": min(total_tokens, 10),
                "total_tokens": total_tokens,
            },
        }
    )


class ScriptedSyncTransport:
    """Scripted synchronous raw create with a call counter."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def create(self, **_kwargs: Any) -> Any:
        response = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return response


class ScriptedAsyncTransport:
    """Scripted asynchronous raw create with a call counter."""

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls = 0

    async def create(self, **_kwargs: Any) -> Any:
        response = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return response


def make_sync_instructor(transport: ScriptedSyncTransport) -> Instructor:
    patched = patch_v2(
        func=transport.create,
        provider=Provider.OPENAI,
        mode=Mode.TOOLS,
    )
    return Instructor(
        client=None,
        create=patched,
        provider=Provider.OPENAI,
        mode=Mode.TOOLS,
    )


def make_async_instructor(transport: ScriptedAsyncTransport) -> AsyncInstructor:
    patched = patch_v2(
        func=transport.create,
        provider=Provider.OPENAI,
        mode=Mode.TOOLS,
    )
    return AsyncInstructor(
        client=None,
        create=patched,
        provider=Provider.OPENAI,
        mode=Mode.TOOLS,
    )


def usage_recorder() -> tuple[Hooks, list[tuple[int, int]]]:
    hooks = Hooks()
    events: list[tuple[int, int]] = []

    def record(usage: Any, *, attempt_number: int) -> None:
        events.append((usage.total_tokens, attempt_number))

    hooks.on("completion:usage", record)
    return hooks, events


def outer_model_with_validator(nested_client: Instructor) -> type[BaseModel]:
    class OuterWithLLMValidator(BaseModel):
        name: Annotated[
            str,
            BeforeValidator(llm_validator("must be lowercase", client=nested_client)),
        ]

    return OuterWithLLMValidator


def test_sync_nested_validator_usage_folds_into_outer_total_and_events() -> None:
    inner_transport = ScriptedSyncTransport([tool_completion({"is_valid": True}, 30)])
    nested_client = make_sync_instructor(inner_transport)

    outer_transport = ScriptedSyncTransport([tool_completion({"name": "jason"}, 120)])
    outer_client = make_sync_instructor(outer_transport)
    hooks, events = usage_recorder()
    model = outer_model_with_validator(nested_client)

    result = outer_client.create(
        response_model=model,
        messages=[{"role": "user", "content": "validate me"}],
        max_retries=0,
        hooks=hooks,
    )

    assert cast(Any, result).name == "jason"
    assert inner_transport.calls == 1
    assert outer_transport.calls == 1
    # Outer direct usage (120) plus the nested validator call (30).
    assert cast(Any, result)._total_usage.total_tokens == 150
    # The pre-parse event carries outer-only usage; the post-validation event
    # carries the fully accounted attempt, both tagged with outer attempt 1.
    assert events == [(120, 1), (150, 1)]


def test_sync_nested_inner_retries_are_counted_once() -> None:
    # First nested attempt fails structured parsing (missing required field)
    # and costs 10; the retried nested attempt succeeds and costs 40. The
    # nested aggregate is 50 and must be merged into the outer total once.
    inner_transport = ScriptedSyncTransport(
        [
            tool_completion({"reason": "missing required is_valid"}, 10),
            tool_completion({"is_valid": True}, 40),
        ]
    )
    nested_client = make_sync_instructor(inner_transport)

    outer_transport = ScriptedSyncTransport([tool_completion({"name": "jason"}, 120)])
    outer_client = make_sync_instructor(outer_transport)
    hooks, events = usage_recorder()
    model = outer_model_with_validator(nested_client)

    result = outer_client.create(
        response_model=model,
        messages=[{"role": "user", "content": "validate me"}],
        max_retries=0,
        hooks=hooks,
    )

    assert cast(Any, result).name == "jason"
    assert inner_transport.calls == 2
    assert cast(Any, result)._total_usage.total_tokens == 170
    assert events == [(120, 1), (170, 1)]


def test_sync_multiple_nested_validator_calls_are_each_counted() -> None:
    inner_transport = ScriptedSyncTransport(
        [
            tool_completion({"is_valid": True}, 30),
            tool_completion({"is_valid": True}, 30),
        ]
    )
    nested_client = make_sync_instructor(inner_transport)

    class TwoFields(BaseModel):
        first: Annotated[
            str,
            BeforeValidator(llm_validator("rule one", client=nested_client)),
        ]
        second: Annotated[
            str,
            BeforeValidator(llm_validator("rule two", client=nested_client)),
        ]

    outer_transport = ScriptedSyncTransport(
        [tool_completion({"first": "a", "second": "b"}, 120)]
    )
    outer_client = make_sync_instructor(outer_transport)
    hooks, events = usage_recorder()

    result = outer_client.create(
        response_model=TwoFields,
        messages=[{"role": "user", "content": "validate both"}],
        max_retries=0,
        hooks=hooks,
    )

    assert (result.first, result.second) == ("a", "b")
    assert inner_transport.calls == 2
    assert cast(Any, result)._total_usage.total_tokens == 180
    assert events == [(120, 1), (180, 1)]


def test_sync_validator_rejection_propagates_with_nested_usage() -> None:
    inner_transport = ScriptedSyncTransport(
        [tool_completion({"is_valid": False, "reason": "Name is not lowercase"}, 30)]
    )
    nested_client = make_sync_instructor(inner_transport)

    outer_transport = ScriptedSyncTransport(
        [tool_completion({"name": "Jason Liu"}, 120)]
    )
    outer_client = make_sync_instructor(outer_transport)
    hooks, events = usage_recorder()
    model = outer_model_with_validator(nested_client)

    with pytest.raises(InstructorRetryException) as exc_info:
        outer_client.create(
            response_model=model,
            messages=[{"role": "user", "content": "validate me"}],
            max_retries=0,
            hooks=hooks,
        )

    error = exc_info.value
    assert error.total_usage.total_tokens == 150
    assert error.failed_attempts is not None
    assert len(error.failed_attempts) == 1
    underlying = error.failed_attempts[0].exception
    assert isinstance(underlying, ValidationError)
    assert "Name is not lowercase" in str(underlying)
    assert isinstance(error.__cause__, ValidationError)
    # The merged usage event is emitted even though validation failed.
    assert events == [(120, 1), (150, 1)]
    assert outer_transport.calls == 1


def test_sync_token_budget_includes_nested_validator_usage() -> None:
    inner_transport = ScriptedSyncTransport(
        [tool_completion({"is_valid": False, "reason": "Name is not lowercase"}, 30)]
    )
    nested_client = make_sync_instructor(inner_transport)

    outer_transport = ScriptedSyncTransport(
        [tool_completion({"name": "Jason Liu"}, 120)]
    )
    outer_client = make_sync_instructor(outer_transport)
    hooks, events = usage_recorder()
    model = outer_model_with_validator(nested_client)

    with pytest.raises(TokenBudgetExceeded) as exc_info:
        outer_client.create(
            response_model=model,
            messages=[{"role": "user", "content": "validate me"}],
            max_retries=3,
            hooks=hooks,
            token_budget=140,
        )

    error = exc_info.value
    assert error.budget == 140
    assert error.total_usage.total_tokens == 150
    assert "150" in str(error)
    # Budget stops before a reask: only one outer and one nested call.
    assert outer_transport.calls == 1
    assert inner_transport.calls == 1
    assert events == [(120, 1), (150, 1)]


@pytest.mark.asyncio
async def test_async_retry_path_folds_sync_validator_nested_usage() -> None:
    # The async outer runtime parses synchronously via Pydantic, so a sync
    # llm_validator backed by a sync nested client runs inside the async
    # validation phase; the ContextVar scope must bridge the two paths.
    inner_transport = ScriptedSyncTransport([tool_completion({"is_valid": True}, 30)])
    nested_client = make_sync_instructor(inner_transport)

    outer_transport = ScriptedAsyncTransport([tool_completion({"name": "jason"}, 120)])
    outer_client = make_async_instructor(outer_transport)
    hooks, events = usage_recorder()
    model = outer_model_with_validator(nested_client)

    result = await outer_client.create(
        response_model=model,
        messages=[{"role": "user", "content": "validate me"}],
        max_retries=0,
        hooks=hooks,
    )

    assert cast(Any, result).name == "jason"
    assert inner_transport.calls == 1
    assert outer_transport.calls == 1
    assert cast(Any, result)._total_usage.total_tokens == 150
    assert events == [(120, 1), (150, 1)]


@pytest.mark.asyncio
async def test_async_validator_rejection_propagates_with_nested_usage() -> None:
    inner_transport = ScriptedSyncTransport(
        [tool_completion({"is_valid": False, "reason": "Async validator rejected"}, 25)]
    )
    nested_client = make_sync_instructor(inner_transport)

    outer_transport = ScriptedAsyncTransport(
        [tool_completion({"name": "Bad Name"}, 100)]
    )
    outer_client = make_async_instructor(outer_transport)
    hooks, events = usage_recorder()
    model = outer_model_with_validator(nested_client)

    with pytest.raises(InstructorRetryException) as exc_info:
        await outer_client.create(
            response_model=model,
            messages=[{"role": "user", "content": "validate me"}],
            max_retries=0,
            hooks=hooks,
        )

    error = exc_info.value
    # 100 outer + 25 nested.
    assert error.total_usage.total_tokens == 125
    assert error.failed_attempts is not None
    underlying = error.failed_attempts[0].exception
    assert isinstance(underlying, ValidationError)
    assert "Async validator rejected" in str(underlying)
    assert events == [(100, 1), (125, 1)]


def test_usage_scope_folds_reported_totals_once_and_resets_context() -> None:
    total = _initialize_usage(Provider.OPENAI)
    first = tool_completion({"is_valid": True}, 15).usage
    second = tool_completion({"is_valid": True}, 27).usage
    emitted: list[int] = []

    assert get_nested_usage_collector() is None
    with nested_validation_usage(
        total, emit_usage=lambda snapshot: emitted.append(snapshot.total_tokens)
    ):
        report_nested_usage(first)
        report_nested_usage(second)
        assert get_nested_usage_collector() is not None

    # Each reported aggregate is merged once: 0 + 15 + 27 = 42.
    assert total.total_tokens == 42
    assert emitted == [42]
    assert get_nested_usage_collector() is None


def test_usage_scope_still_folds_when_validation_raises() -> None:
    total = _initialize_usage(Provider.OPENAI)
    nested_usage = tool_completion({"is_valid": False}, 15).usage

    with pytest.raises(RuntimeError, match="validation blew up"):
        with nested_validation_usage(total):
            report_nested_usage(nested_usage)
            raise RuntimeError("validation blew up")

    assert total.total_tokens == 15
    assert get_nested_usage_collector() is None
