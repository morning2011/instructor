"""Regression tests for streaming retries before the first delivered object.

The contract under test spans the sync and async retry paths in
``instructor.v2.core.retry``:

* A parse/validation failure while producing the *first* streamed object
  happens before anything is delivered to the caller, so it enters the normal
  retry loop and records ``FailedAttempt`` entries and ``parse:error`` hooks.
* Sync and async callers observe identical lifecycle semantics.
* The primed first object is replayed to the caller exactly once; objects
  already delivered are never replayed, and a failure after delivery
  propagates to the caller without another provider request.
* The underlying stream is always closed on success, early close, exhaustion
  and mid-stream failure.

The tests use scripted streams and an in-process httpx transport; no network
calls are made.
"""

from __future__ import annotations

import json
import inspect
from collections.abc import AsyncGenerator, Generator
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import AsyncOpenAI
from pydantic import BaseModel, ValidationError, field_validator

import instructor
from instructor.v2.core.errors import InstructorRetryException
from instructor.v2.core.hooks import Hooks
from instructor.v2.core.providers import Provider
from instructor.v2.core.retry import retry_async_v2, retry_sync_v2
from instructor.v2.dsl.partial import Partial


class Result(BaseModel):
    value: int


class StrictName(BaseModel):
    value: str

    @field_validator("value")
    @classmethod
    def must_contain_space(cls, value: str) -> str:
        if " " not in value:
            raise ValueError("must contain a space")
        return value


RETRY_KWARGS: dict[str, Any] = {
    "stream": True,
    "messages": [{"role": "user", "content": "test"}],
}


def _text_chunk(content: str) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content))]
    )


# ---------------------------------------------------------------------------
# Async lifecycle parity with the sync parametrized test in
# tests/test_streaming_reask_bug.py::test_sync_partial_retry_stream_lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["empty", "close", "complete", "invalid-final"])
async def test_async_partial_retry_stream_lifecycle(outcome: str) -> None:
    closed = False
    calls = 0

    async def stream() -> AsyncGenerator[SimpleNamespace, None]:
        nonlocal closed
        try:
            if outcome == "empty":
                return
            for content in (
                '{"value":',
                '"wrong"}' if outcome == "invalid-final" else "7}",
            ):
                yield _text_chunk(content)
        finally:
            closed = True

    async def create(**_kwargs: Any) -> AsyncGenerator[SimpleNamespace, None]:
        nonlocal calls
        calls += 1
        return stream()

    result = await retry_async_v2(
        create,
        Partial[Result],
        Provider.OPENAI,
        instructor.Mode.JSON_SCHEMA,
        None,
        2,
        (),
        dict(RETRY_KWARGS),
        True,
    )

    assert inspect.isasyncgen(result)

    if outcome == "close":
        await result.aclose()
    elif outcome == "invalid-final":
        first = await result.__anext__()
        assert first.value is None
        with pytest.raises(ValidationError):
            await result.__anext__()
        await result.aclose()
    else:
        items = [item async for item in result]
        expected = (
            []
            if outcome == "empty"
            else [Result.model_construct(value=None), Result(value=7)]
        )
        assert items == expected

    # No retry may happen once the first snapshot was delivered, and the
    # source stream must always be released.
    assert closed is True
    assert calls == 1


@pytest.mark.parametrize("outcome", ["empty", "close", "complete", "invalid-final"])
def test_sync_partial_retry_stream_lifecycle_matches_async(outcome: str) -> None:
    """Same contract on the sync path, kept here as the parity anchor."""
    closed = False
    calls = 0

    def stream() -> Generator[SimpleNamespace, None, None]:
        nonlocal closed
        try:
            if outcome == "empty":
                return
            for content in (
                '{"value":',
                '"wrong"}' if outcome == "invalid-final" else "7}",
            ):
                yield _text_chunk(content)
        finally:
            closed = True

    def create(**_kwargs: Any) -> Generator[SimpleNamespace, None, None]:
        nonlocal calls
        calls += 1
        return stream()

    result = retry_sync_v2(
        create,
        Partial[Result],
        Provider.OPENAI,
        instructor.Mode.JSON_SCHEMA,
        None,
        2,
        (),
        dict(RETRY_KWARGS),
        True,
    )

    assert inspect.isgenerator(result)

    if outcome == "close":
        result.close()
    elif outcome == "invalid-final":
        assert next(result).value is None
        with pytest.raises(ValidationError):
            next(result)
        result.close()
    else:
        items = list(result)
        expected = (
            []
            if outcome == "empty"
            else [Result.model_construct(value=None), Result(value=7)]
        )
        assert items == expected

    assert closed is True
    assert calls == 1


# ---------------------------------------------------------------------------
# Failure before the first object is delivered -> normal retry + recorded
# attempts, for Partial and Iterable on both sync and async paths.
# ---------------------------------------------------------------------------


def _partial_stream(
    invalid: bool, closed_count: list[int]
) -> Generator[SimpleNamespace, None, None]:
    payload = '{"value": "Jane"}' if invalid else '{"value": "Jane Doe"}'
    try:
        yield _text_chunk(payload)
    finally:
        closed_count[0] += 1


def test_sync_partial_first_object_failure_enters_retry() -> None:
    closed_count = [0]
    calls = 0

    def create(**_kwargs: Any) -> Generator[SimpleNamespace, None, None]:
        nonlocal calls
        calls += 1
        return _partial_stream(calls == 1, closed_count)

    hooks = Hooks()
    parse_errors: list[tuple[Exception, dict[str, Any]]] = []
    hooks.on("parse:error", lambda error, **meta: parse_errors.append((error, meta)))

    result = retry_sync_v2(
        create,
        Partial[StrictName],
        Provider.OPENAI,
        instructor.Mode.JSON_SCHEMA,
        None,
        2,
        (),
        dict(RETRY_KWARGS),
        True,
        hooks=hooks,
    )

    assert inspect.isgenerator(result)
    items = list(result)
    assert calls == 2
    assert [item.value for item in items] == ["Jane Doe"]
    assert closed_count[0] == 2
    assert len(parse_errors) == 1
    assert isinstance(parse_errors[0][0], ValidationError)
    assert "must contain a space" in str(parse_errors[0][0])
    assert parse_errors[0][1]["attempt_number"] == 1


@pytest.mark.asyncio
async def test_async_partial_first_object_failure_enters_retry() -> None:
    closed_count = 0
    calls = 0

    async def stream(invalid: bool) -> AsyncGenerator[SimpleNamespace, None]:
        nonlocal closed_count
        try:
            payload = '{"value": "Jane"}' if invalid else '{"value": "Jane Doe"}'
            yield _text_chunk(payload)
        finally:
            closed_count += 1

    async def create(**_kwargs: Any) -> AsyncGenerator[SimpleNamespace, None]:
        nonlocal calls
        calls += 1
        return stream(calls == 1)

    hooks = Hooks()
    parse_errors: list[tuple[Exception, dict[str, Any]]] = []
    hooks.on("parse:error", lambda error, **meta: parse_errors.append((error, meta)))

    result = await retry_async_v2(
        create,
        Partial[StrictName],
        Provider.OPENAI,
        instructor.Mode.JSON_SCHEMA,
        None,
        2,
        (),
        dict(RETRY_KWARGS),
        True,
        hooks=hooks,
    )

    assert inspect.isasyncgen(result)
    items = [item async for item in result]
    assert calls == 2
    assert [item.value for item in items] == ["Jane Doe"]
    assert closed_count == 2
    assert len(parse_errors) == 1
    assert isinstance(parse_errors[0][0], ValidationError)
    assert parse_errors[0][1]["attempt_number"] == 1


@pytest.mark.asyncio
async def test_async_stream_exhaustion_records_every_failed_attempt_and_closes() -> (
    None
):
    closed_count = 0
    calls = 0

    async def stream() -> AsyncGenerator[SimpleNamespace, None]:
        nonlocal closed_count
        try:
            # A complete object that fails the model validator on every attempt.
            yield _text_chunk('{"value": "Jane"}')
        finally:
            closed_count += 1

    async def create(**_kwargs: Any) -> AsyncGenerator[SimpleNamespace, None]:
        nonlocal calls
        calls += 1
        return stream()

    with pytest.raises(InstructorRetryException) as exc_info:
        await retry_async_v2(
            create,
            Partial[StrictName],
            Provider.OPENAI,
            instructor.Mode.JSON_SCHEMA,
            None,
            2,
            (),
            dict(RETRY_KWARGS),
            True,
        )

    error = exc_info.value
    assert error.n_attempts == 3
    assert error.failed_attempts is not None
    assert [attempt.attempt_number for attempt in error.failed_attempts] == [1, 2, 3]
    assert all(
        isinstance(attempt.exception, ValidationError)
        and "must contain a space" in str(attempt.exception)
        for attempt in error.failed_attempts
    )
    assert isinstance(error.__cause__, ValidationError)
    assert calls == 3
    # Each failed attempt's stream must be closed before the next request.
    assert closed_count == 3


# ---------------------------------------------------------------------------
# End-to-end through the public async OpenAI client with an in-process
# SSE transport (no network). Mirrors the sync exhaustion test in
# tests/test_streaming_reask_bug.py.
# ---------------------------------------------------------------------------


class _AlwaysInvalidModel(BaseModel):
    value: str

    @field_validator("value")
    @classmethod
    def always_fail(cls, _value: str) -> str:
        raise ValueError("controlled invalid value")


@pytest.mark.asyncio
async def test_async_e2e_partial_retry_exhaustion_over_sse() -> None:
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {
                "name": body["tools"][0]["function"]["name"],
                "arguments": '{"value":"test"}',
            },
        }
        chunk = {
            "id": "chatcmpl-local",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "local",
            "choices": [{"index": 0, "delta": {"tool_calls": [call]}}],
        }
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    transport = httpx.MockTransport(respond)
    async with AsyncOpenAI(
        api_key="local",
        http_client=httpx.AsyncClient(transport=transport),
    ) as sdk:
        client = instructor.from_openai(sdk)
        stream = client.chat.completions.create_partial(
            model="local",
            max_retries=2,
            messages=[{"role": "user", "content": "test"}],
            response_model=_AlwaysInvalidModel,
        )
        with pytest.raises(InstructorRetryException) as caught:
            async for _item in stream:
                pass
        await stream.aclose()

    assert len(requests) == caught.value.n_attempts == 3
    assert isinstance(caught.value.__cause__, ValidationError)
    assert "controlled invalid value" in str(caught.value.__cause__)
    assert len(caught.value.failed_attempts or []) == 3


@pytest.mark.asyncio
async def test_async_e2e_partial_retry_recovers_without_replaying_failed_attempt() -> (
    None
):
    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        valid = len(requests) >= 2
        arguments = '{"value":"Jane Doe"}' if valid else '{"value":"Jane"}'
        call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {
                "name": body["tools"][0]["function"]["name"],
                "arguments": arguments,
            },
        }
        chunk = {
            "id": "chatcmpl-local",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "local",
            "choices": [{"index": 0, "delta": {"tool_calls": [call]}}],
        }
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n",
        )

    transport = httpx.MockTransport(respond)
    async with AsyncOpenAI(
        api_key="local",
        http_client=httpx.AsyncClient(transport=transport),
    ) as sdk:
        client = instructor.from_openai(sdk)
        stream = client.chat.completions.create_partial(
            model="local",
            max_retries=2,
            messages=[{"role": "user", "content": "test"}],
            response_model=StrictName,
        )
        items = [item async for item in stream]

    assert len(requests) == 2
    assert [item.value for item in items] == ["Jane Doe"]
    # The retried request carries the validation correction to the model.
    retry_messages = requests[1]["messages"]
    correction = retry_messages[-1]
    assert correction["role"] == "user"
    assert "Validation Error found" in str(correction["content"])
    assert "must contain a space" in str(correction["content"])
