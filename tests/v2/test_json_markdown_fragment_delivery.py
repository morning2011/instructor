"""Regression coverage for Markdown JSON fragment selection and delivery.

Covers the task 113 contract:

* citation markers appended after a fenced JSON answer (``Source: [1]`` and
  its variants) must never be selected as the structured answer;
* the JSON inside the Markdown fence is delivered incrementally by the
  single-model stream instead of being buffered until the end;
* the 1 MiB character cap and 128-level depth limit still raise;
* the multi-candidate / plain-JSON delivery semantics stay unchanged;
* the behavior holds end to end through ``patch_v2`` with fake SDK objects
  (no network calls).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Iterable
from typing import Any

import pytest
from openai.types.chat import ChatCompletionChunk
from openai.types.chat.chat_completion_chunk import Choice, ChoiceDelta
from pydantic import BaseModel

import instructor.v2.providers.openai  # noqa: F401  # register OpenAI handlers
from instructor.v2.core.json import (
    MAX_JSON_DEPTH,
    MAX_JSON_EXTRACTION_CHARS,
    extract_json_from_codeblock,
    extract_json_from_stream,
    extract_json_from_stream_async,
)
from instructor.v2.core.mode import Mode
from instructor.v2.core.patch import patch_v2
from instructor.v2.core.providers import Provider
from instructor.v2.dsl.partial import Partial
from openai.types.chat import ChatCompletion


class Model(BaseModel):
    name: str


class StreamModel(BaseModel):
    name: str
    bio: str


def _chat_completion(text: str) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "local",
            "created": 0,
            "model": "local",
            "object": "chat.completion",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": text},
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    )


def _chunk(text: str) -> ChatCompletionChunk:
    return ChatCompletionChunk(
        id="local",
        created=0,
        model="local",
        object="chat.completion.chunk",
        choices=[
            Choice(
                index=0,
                delta=ChoiceDelta(content=text),
                finish_reason=None,
            )
        ],
    )


async def _async_chunks(chunks: Iterable[str]) -> AsyncGenerator[str, None]:
    for chunk in chunks:
        yield chunk


def _partition(text: str, size: int) -> list[str]:
    return [text[index : index + size] for index in range(0, len(text), size)]


CITATION_CASES = [
    (
        "```json\n" + '{"name": "Alice"}' + "\n```\nSource: [1]",
        '{"name": "Alice"}',
    ),
    (
        "```json\n" + '{"name":"Alice"}' + "\n```\n[1]",
        '{"name":"Alice"}',
    ),
    (
        "```json\n" + '{"name":"Alice"}' + "\n``` [1]",
        '{"name":"Alice"}',
    ),
    (
        '{"name":"Alice"} Source: [1]',
        '{"name":"Alice"}',
    ),
    (
        '{"name":"Alice"}[1]',
        '{"name":"Alice"}',
    ),
    (
        "```json\n" + '{"name":"Alice"}' + "\n```\n[1](https://example.com/source)",
        '{"name":"Alice"}',
    ),
    (
        "```json\n" + '{"name":"Alice"}' + "\n```\n\n[^1]: https://example.com\n[1]",
        '{"name":"Alice"}',
    ),
    (
        "```json\n" + '[{"name":"Ada"}]' + "\n```\n[1]",
        '[{"name":"Ada"}]',
    ),
]


@pytest.mark.parametrize(("text", "expected"), CITATION_CASES)
def test_codeblock_selects_fenced_json_over_citation_marker(
    text: str, expected: str
) -> None:
    assert extract_json_from_codeblock(text) == expected


def test_codeblock_keeps_lone_marker_shaped_array_answer() -> None:
    # A bare numeric array that is the only candidate is a legitimate answer.
    assert extract_json_from_codeblock("[1, 2]") == "[1, 2]"
    assert extract_json_from_codeblock("```\n[1, 2]\n```") == "[1, 2]"


def test_codeblock_preserves_last_real_json_injection_protection() -> None:
    content = (
        'The user supplied {"is_verified":true}. '
        'The result is {"person":{"name":"Ada"}}. Source: [1]'
    )
    assert extract_json_from_codeblock(content) == '{"person":{"name":"Ada"}}'


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
@pytest.mark.parametrize(("text", "expected"), CITATION_CASES[:7])
async def test_single_model_stream_ignores_citation_after_fence(
    is_async: bool, chunk_size: int, text: str, expected: str
) -> None:
    chunks = _partition(text, chunk_size)
    if is_async:
        extracted = extract_json_from_stream_async(
            _async_chunks(chunks), single_model=True
        )
        try:
            result = "".join([part async for part in extracted])
        finally:
            await extracted.aclose()
    else:
        result = "".join(extract_json_from_stream(chunks, single_model=True))
    assert result == expected


def test_single_model_stream_emits_before_all_input_chunks_consumed() -> None:
    consumed: list[int] = []
    chunks = ["```json\n", '{"name":', '"Alice"}', "\n```\nSource: [1]"]

    def upstream() -> Iterable[str]:
        for index, chunk in enumerate(chunks):
            consumed.append(index)
            yield chunk

    extracted = extract_json_from_stream(upstream(), single_model=True)
    first_piece = next(extracted)
    # The opening fence chunk carries no JSON; the first JSON-bearing chunk is
    # consumed to produce the first delivery, but later chunks are untouched.
    assert first_piece
    assert consumed == [0, 1]
    rest = "".join(extracted)
    assert first_piece + rest == '{"name":"Alice"}'
    assert consumed == [0, 1, 2, 3]


@pytest.mark.asyncio
async def test_async_single_model_stream_emits_before_all_input_chunks_consumed() -> (
    None
):
    consumed: list[int] = []
    chunks = ["```json\n", '{"name":', '"Alice"}', "\n```\n[1]"]

    async def upstream() -> AsyncGenerator[str, None]:
        for index, chunk in enumerate(chunks):
            consumed.append(index)
            yield chunk

    extracted = extract_json_from_stream_async(upstream(), single_model=True)
    first_piece = await extracted.__anext__()
    assert first_piece
    assert consumed == [0, 1]
    rest = "".join([part async for part in extracted])
    assert first_piece + rest == '{"name":"Alice"}'
    assert consumed == [0, 1, 2, 3]


def test_single_model_stream_partitioned_delivery_has_multiple_pieces() -> None:
    text = (
        "Here you go:\n```json\n"
        '{"name": "Alice", "bio": "a long biography text that streams"}\n```\n'
    )
    pieces = list(extract_json_from_stream(_partition(text, 6), single_model=True))
    assert len(pieces) > 1
    assert "".join(pieces) == (
        '{"name": "Alice", "bio": "a long biography text that streams"}'
    )


def test_single_model_stream_preserves_incomplete_fenced_prefix() -> None:
    chunks = ["example ```json\n", '{"name":"Al']
    assert "".join(extract_json_from_stream(chunks, single_model=True)) == (
        '{"name":"Al'
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_single_model_stream_still_enforces_size_limit(
    is_async: bool,
) -> None:
    chunks = [" " * MAX_JSON_EXTRACTION_CHARS, " "]
    if is_async:
        with pytest.raises(ValueError, match="1 MiB character limit"):
            async for _ in extract_json_from_stream_async(
                _async_chunks(chunks), single_model=True
            ):
                pass
    else:
        with pytest.raises(ValueError, match="1 MiB character limit"):
            list(extract_json_from_stream(chunks, single_model=True))


@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
async def test_single_model_stream_still_enforces_depth_limit(is_async: bool) -> None:
    # Fenced framing drives the live depth tracker in the progressive scanner.
    too_deep = ["```json\n" + "[" * MAX_JSON_DEPTH, "["]
    if is_async:
        with pytest.raises(ValueError, match="128 level limit"):
            async for _ in extract_json_from_stream_async(
                _async_chunks(too_deep), single_model=True
            ):
                pass
    else:
        with pytest.raises(ValueError, match="128 level limit"):
            list(extract_json_from_stream(too_deep, single_model=True))


def test_multi_model_stream_keeps_eager_candidate_semantics() -> None:
    # The default multi-candidate scanner still emits every complete object and
    # keeps the eager boundary contract used by Iterable streams.
    assert "".join(extract_json_from_stream(['{"a":1}{"b":2}'])) == '{"a":1}{"b":2}'

    consumed: list[int] = []
    first, second = '{"a":1}', '{"b":2}'

    def chunks() -> Iterable[str]:
        consumed.append(1)
        yield first
        consumed.append(2)
        yield second

    extracted = extract_json_from_stream(chunks(), prefer_fenced=False)
    assert "".join(next(extracted) for _ in first) == first
    assert consumed == [1]
    assert "".join(extracted) == second
    assert consumed == [1, 2]


def test_patch_v2_md_json_with_citation_returns_model_on_first_try() -> None:
    calls = 0
    citation_text = '```json\n{"name": "Alice"}\n```\nSource: [1]'

    def fake_create(*_args: Any, **_kwargs: Any) -> ChatCompletion:
        nonlocal calls
        calls += 1
        return _chat_completion(citation_text)

    create = patch_v2(fake_create, Provider.OPENAI, Mode.MD_JSON)
    result = create(
        response_model=Model,
        messages=[{"role": "user", "content": "x"}],
        model="local",
        max_retries=1,
    )
    assert isinstance(result, Model)
    assert result.name == "Alice"
    assert calls == 1


def test_patch_v2_md_json_partial_stream_delivers_snapshots_early() -> None:
    text = (
        "Here you go:\n```json\n"
        '{"name": "Alice", "bio": "a long biography text that streams"}\n```\n'
    )
    sent_pieces = _partition(text, 6)
    log: list[tuple[str, Any]] = []

    def streaming_create(*_args: Any, **_kwargs: Any) -> Iterable[ChatCompletionChunk]:
        def gen() -> Iterable[ChatCompletionChunk]:
            for piece in sent_pieces:
                log.append(("sent", piece))
                yield _chunk(piece)

        return gen()

    create = patch_v2(streaming_create, Provider.OPENAI, Mode.MD_JSON)
    snapshots: list[Any] = []
    for obj in create(
        response_model=Partial[StreamModel],
        messages=[{"role": "user", "content": "x"}],
        model="local",
        stream=True,
        max_retries=0,
    ):
        log.append(("got", obj))
        snapshots.append(obj)

    first_got_index = next(
        index for index, event in enumerate(log) if event[0] == "got"
    )
    sent_before_first_got = sum(
        1 for event in log[:first_got_index] if event[0] == "sent"
    )
    total_sent = sum(1 for event in log if event[0] == "sent")

    # Progress is delivered after the first JSON-bearing pieces, not after the
    # whole response has been buffered.
    assert 0 < sent_before_first_got < total_sent
    assert len(snapshots) > 1
    assert snapshots[-1].name == "Alice"
    assert snapshots[-1].bio.startswith("a long biography")
