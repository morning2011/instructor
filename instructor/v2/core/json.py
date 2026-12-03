"""JSON extraction helpers owned by the v2 runtime.

The module offers two selection/delivery layers:

* :func:`extract_json_from_codeblock` selects the authoritative JSON span from a
  complete Markdown response. It keeps the established "last valid JSON wins"
  injection protection while refusing to mistake trailing bracket reference
  markers (``[1]``, ``Source: [1]``, ``[1]: https://...``) for the answer.
* :func:`extract_json_from_stream` incrementally extracts JSON from streamed
  text deltas. The ``single_model=True`` path delivers the JSON inside the
  Markdown fence chunk-by-chunk as it arrives, skipping prose before the fence
  and citation markers after its closing fence. The ``single_model=False``
  scanner keeps the eager multi-candidate semantics used by Iterable streams.

Both layers enforce the same 1 MiB character cap, the 128 nesting limit and
linear-ish decode work budgets.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncGenerator, Generator, Iterable
from typing import Any


MAX_JSON_EXTRACTION_CHARS = 1024 * 1024
MAX_JSON_DEPTH = 128
_JSON_START = re.compile(r"[\[{]")

# A bracket reference marker is a flat array of short scalar labels such as
# ``[1]``, ``[12]``, ``["ref"]`` or ``[1, 2]``. Nested containers mean the span
# is a real structured JSON answer (e.g. ``[{"name": "Ada"}]``).
_REFERENCE_ARRAY_MAX_ITEMS = 4
_REFERENCE_LABEL_MAX_CHARS = 32
_REFERENCE_LABEL_MAX_NUMBER = 10_000_000
_CITATION_CONTEXT_WINDOW = 80
_CITATION_CUE_RE = re.compile(
    r"(?<![A-Za-z])(?:sources?|references?|citations?|cited|cites?|footnotes?)"
    r"(?![A-Za-z])"
    r"|来源|引用|参考文献|参考资料|文献|出处|资料来源",
    re.IGNORECASE,
)


def extract_json_from_codeblock(content: str) -> str:
    """Extract the authoritative JSON span from a text block.

    The last genuine JSON object/array span wins. The LLM's own structured
    output is the authoritative JSON and appears last; JSON that appeared
    earlier may have originated from user input embedded in the prompt and was
    referenced in the model's reasoning. Returning the first object allowed
    prompt-injection to hijack the parsed output.

    Markdown citation markers appended after the answer (for example a
    ``json`` fence containing ``{"name": "Ada"}`` followed by prose such as
    ``Source: [1]``) are reference labels, not JSON answers, and are skipped
    during selection. When no container span exists the original content is
    returned so downstream validation reports the original parse error.
    """
    return select_json_answer(content) or content


def select_json_answer(content: str) -> str | None:
    """Return the selected answer span, or ``None`` when no container decoded.

    Selection is the last decodable JSON span that is not a trailing citation
    marker. Citation-shaped spans that are the only candidate are still
    returned (as the last span) so bare numeric/string-array responses keep
    working.
    """
    spans = _json_spans(content)
    if not spans:
        return None

    marker_flags = [_is_reference_label_array(value) for _start, _end, value in spans]
    for index in range(len(spans) - 1, -1, -1):
        start, end, _value = spans[index]
        if marker_flags[index] and _looks_like_citation(
            content, start, end, tiny=len(spans[index][2]) <= 2
        ):
            continue
        return content[start:end]

    # Every candidate looked like a citation marker; preserve the old
    # last-span behavior instead of dropping the response entirely.
    start, end, _value = spans[-1]
    return content[start:end]


def _json_spans(content: str) -> list[tuple[int, int, Any]]:
    """Decode every successful container span in ``content`` in order.

    A failed decode may inspect the entire remaining suffix (including an
    unterminated string). Charge that upper bound, not the error position.
    Successful spans are disjoint. This bounds total decoding work linearly
    while retaining recovery after malformed brackets or quoted prose.
    """
    size = len(content)
    if size > MAX_JSON_EXTRACTION_CHARS:
        raise ValueError("JSON extraction input exceeds the 1 MiB character limit")
    decoder = json.JSONDecoder()
    spans: list[tuple[int, int, Any]] = []
    position = 0
    remaining_work = 16 * size
    while match := _JSON_START.search(content, position):
        index = match.start()
        if remaining_work < size - index:
            raise ValueError("JSON extraction malformed-input work limit exceeded")
        try:
            value, end = decoder.raw_decode(content, index)
        except json.JSONDecodeError:
            remaining_work -= size - index
            position = index + 1
            continue
        except RecursionError as exc:
            raise ValueError("JSON extraction nesting limit exceeded") from exc
        _enforce_json_depth(value)
        remaining_work -= end - index
        spans.append((index, end, value))
        position = end
    return spans


def _last_json_span(content: str) -> str | None:
    """Return the raw last decodable span (selection without citation rules)."""
    spans = _json_spans(content)
    if not spans:
        return None
    start, end, _value = spans[-1]
    return content[start:end]


def _enforce_json_depth(value: Any) -> None:
    """Reject decoded containers deeper than :data:`MAX_JSON_DEPTH`."""
    # The opener guarantees a container root. Scalars cannot add depth.
    pending: list[tuple[Any, int]] = [(value, 1)]
    while pending:
        node, depth = pending.pop()
        if depth > MAX_JSON_DEPTH:
            raise ValueError("JSON extraction nesting exceeds the 128 level limit")
        children = node.values() if isinstance(node, dict) else node
        for child in children:
            if type(child) is dict or type(child) is list:
                pending.append((child, depth + 1))


def _is_reference_label_array(value: Any) -> bool:
    """Whether ``value`` has the shape of a Markdown citation reference list."""
    if not isinstance(value, list) or not value:
        return False
    if len(value) > _REFERENCE_ARRAY_MAX_ITEMS:
        return False
    for item in value:
        if isinstance(item, bool) or item is None:
            return False
        if isinstance(item, int):
            if item < 0 or item > _REFERENCE_LABEL_MAX_NUMBER:
                return False
        elif isinstance(item, str):
            label = item.strip()
            if (
                not label
                or len(label) > _REFERENCE_LABEL_MAX_CHARS
                or any(char.isspace() for char in label)
            ):
                return False
        else:
            # Nested object/array elements belong to a real JSON payload.
            return False
    return True


def _looks_like_citation(content: str, start: int, end: int, *, tiny: bool) -> bool:
    """Heuristic for a bracket span that is a citation rather than the answer.

    Explicit Markdown citation context (a ``Source``/``Reference`` cue nearby,
    a ``[1](url)`` link or ``[1]: url`` definition) marks any label array.
    A one- or two-label bracket with no other context is the common trailing
    ``[1]`` reference; the selector's reverse scan only reaches it after the
    genuine answer span has already been considered.
    """
    window_start = max(0, start - _CITATION_CONTEXT_WINDOW)
    if _CITATION_CUE_RE.search(content[window_start:start]):
        return True
    tail = content[end : end + _CITATION_CONTEXT_WINDOW].lstrip()
    if tail[:1] in {"(", ":"}:
        return True
    return tiny


class _SingleModelStream:
    """Incremental selector for one structured response.

    Delivery semantics are intentionally distinct from the multi-candidate
    scanner:

    * Once a Markdown fence opens, the JSON payload inside that fence is
      emitted as one delta per input chunk carrying JSON characters. The
      consumer accumulates the deltas, so Partial models update while the
      response is still streaming. Prose before the fence (including JSON
      echoed from prompt context) and text after the closing fence (citation
      markers, source lists, footnotes) are never delivered.
    * If the stream never contains a fence, no speculative bytes are emitted:
      the complete bounded input is selected at finish with the citation-aware
      last-valid-answer rule, preserving the injection-resistant behavior.
    * ``group_candidates`` opts into the legacy buffered whole-candidate
      delivery used by the private grouping hook; it never streams deltas.
    """

    def __init__(self, *, group_candidates: bool = False) -> None:
        self.group_candidates = group_candidates
        self.size = 0
        self.chunks: list[str] = []
        self.saw_fence = False
        self.in_fence = False
        self.ticks = 0
        self.quoted = False
        self.escaped = False
        self.stack: list[str] = []

    def feed(self, chunk: str) -> Generator[str, None, None]:
        """Consume one upstream text chunk and yield new target JSON deltas."""
        self.size += len(chunk)
        if self.size > MAX_JSON_EXTRACTION_CHARS:
            raise ValueError("JSON extraction input exceeds the 1 MiB character limit")
        if not chunk:
            return
        self.chunks.append(chunk)
        if self.group_candidates:
            return

        piece: list[str] = []
        for char in chunk:
            self._scan_char(char, piece)
        if piece:
            yield "".join(piece)

    def finish(self) -> Generator[str, None, None]:
        """Flush buffered selection for fence-less or grouped delivery."""
        if not self.group_candidates and self.saw_fence:
            # Fenced deltas were already emitted live; the growing prefix is
            # the complete (possibly truncated) fenced JSON value.
            return

        content = "".join(self.chunks)
        answer = select_json_answer(content)
        if answer is None:
            # Retain incomplete input so a truncated stream can produce a
            # partial model via the character scanner.
            yield from extract_json_from_stream(self.chunks)
        elif answer == content.strip():
            # Preserve partial snapshots at the original chunk boundaries.
            yield from self.chunks
        else:
            yield answer

    def _scan_char(self, char: str, piece: list[str]) -> None:
        if not self.quoted and char == "`":
            self.ticks += 1
            if self.ticks == 3:
                self.ticks = 0
                if self.in_fence:
                    # Closing fence: the fenced answer region ends.
                    self.in_fence = False
                else:
                    # Opening fence: commit to the fenced target.
                    self.in_fence = True
                    self.saw_fence = True
                self.stack.clear()
                self.quoted = False
                self.escaped = False
            return

        self.ticks = 0
        if not self.saw_fence or not self.in_fence:
            # Pre-fence prose, or text after the fence closed (citations and
            # source lists): never part of the structured answer.
            return

        # Inside the fence. Before the root opener only whitespace and the
        # fence info string (e.g. ``json``) can appear; drop those.
        if not self.stack and char not in "{[":
            return

        piece.append(char)
        if self.escaped:
            self.escaped = False
        elif char == "\\" and self.quoted:
            self.escaped = True
        elif char == '"':
            self.quoted = not self.quoted
        elif not self.quoted:
            if char in "{[":
                self.stack.append("}" if char == "{" else "]")
                if len(self.stack) > MAX_JSON_DEPTH:
                    raise ValueError(
                        "JSON extraction nesting exceeds the 128 level limit"
                    )
            elif self.stack and char == self.stack[-1]:
                self.stack.pop()


class _MultiModelStream:
    """Separate fenced output from prose while scanning each input character once."""

    def __init__(self, prefer_fenced: bool, *, group_candidates: bool = False) -> None:
        self.group_candidates = group_candidates
        self.prefer_fenced = prefer_fenced
        self.in_fence = False
        self.saw_fence = False
        self.ticks = 0
        self.quoted = False
        self.escaped = False
        self.stack: list[str] = []
        self.buffer: list[str] = []
        self.deferred: list[str] = []
        self.last_invalid: str | None = None
        self.has_valid = False
        self.size = 0

    def _parts(self, candidate: str) -> Iterable[str]:
        # The Iterable scanner can consume a whole candidate. Preserve the
        # character-sized chunks returned by public extraction by default.
        return (candidate,) if self.group_candidates else candidate

    def feed(self, chunk: str) -> Generator[str, None, None]:
        self.size += len(chunk)
        if self.size > MAX_JSON_EXTRACTION_CHARS:
            raise ValueError("JSON extraction input exceeds the 1 MiB character limit")
        for char in chunk:
            if not self.quoted and char == "`":
                self.ticks += 1
                if self.ticks == 3:
                    self.ticks = 0
                    if self.in_fence and self.buffer:
                        yield from self.buffer
                    if not self.in_fence and not self.saw_fence and self.prefer_fenced:
                        self.deferred.clear()
                        self.last_invalid = None
                        self.has_valid = False
                    self.in_fence = not self.in_fence
                    self.saw_fence = True
                    self.stack.clear()
                    self.buffer.clear()
                continue
            self.ticks = 0
            if self.prefer_fenced and self.saw_fence and not self.in_fence:
                continue
            if not self.stack and char not in "{[":
                continue

            self.buffer.append(char)
            if self.escaped:
                self.escaped = False
            elif char == "\\" and self.quoted:
                self.escaped = True
            elif char == '"':
                self.quoted = not self.quoted
            elif not self.quoted:
                if char in "{[":
                    self.stack.append("}" if char == "{" else "]")
                    if len(self.stack) > MAX_JSON_DEPTH:
                        raise ValueError(
                            "JSON extraction nesting exceeds the 128 level limit"
                        )
                elif char == self.stack[-1]:
                    self.stack.pop()
                    if not self.stack:
                        candidate = "".join(self.buffer)
                        self.buffer.clear()
                        try:
                            json.loads(candidate)
                        except ValueError:
                            self.last_invalid = candidate
                            continue
                        self.has_valid = True
                        self.last_invalid = None
                        if self.in_fence or not self.prefer_fenced:
                            yield from self._parts(candidate)
                        else:
                            self.deferred.append(candidate)

    def finish(self) -> Generator[str, None, None]:
        for candidate in self.deferred:
            yield from self._parts(candidate)
        if self.buffer:
            yield from self.buffer
        elif not self.has_valid and self.last_invalid is not None:
            yield from self.last_invalid


def extract_json_from_stream(
    chunks: Iterable[str],
    *,
    single_model: bool = False,
    prefer_fenced: bool = True,
    _group_candidates: bool = False,
) -> Generator[str, None, None]:
    """Prefer fenced Markdown output; set prefer_fenced=False for eager bare JSON.

    ``single_model=True`` delivers the fenced target incrementally and applies
    citation-aware final selection for fence-less input. The default
    multi-candidate scanner streams every complete JSON span (Iterable mode).
    """
    if single_model:
        selection = _SingleModelStream(group_candidates=_group_candidates)
        for chunk in chunks:
            yield from selection.feed(chunk)
        yield from selection.finish()
        return
    selection_multi = _MultiModelStream(
        prefer_fenced, group_candidates=_group_candidates
    )
    for chunk in chunks:
        yield from selection_multi.feed(chunk)
    yield from selection_multi.finish()


async def extract_json_from_stream_async(
    chunks: AsyncGenerator[str, None],
    *,
    single_model: bool = False,
    prefer_fenced: bool = True,
    _group_candidates: bool = False,
) -> AsyncGenerator[str, None]:
    """Asynchronous counterpart of :func:`extract_json_from_stream`."""
    if single_model:
        selection = _SingleModelStream(group_candidates=_group_candidates)
        async for chunk in chunks:
            for part in selection.feed(chunk):
                yield part
        for part in selection.finish():
            yield part
        return
    selection_multi = _MultiModelStream(
        prefer_fenced, group_candidates=_group_candidates
    )
    async for chunk in chunks:
        for part in selection_multi.feed(chunk):
            yield part
    for part in selection_multi.finish():
        yield part
