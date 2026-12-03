"""Ambient collection of usage from model calls nested inside validation.

A response model may carry validators that call the model again -- most
notably :func:`instructor.v2.validation.llm_validators.llm_validator`.  Each
such nested call runs its own retry loop with a private cumulative usage
total, so without a link back to the enclosing attempt its tokens are
missing from the outer budget, usage events and final statistics.

This module provides a context-local collector.  An outer retry attempt
activates a :func:`nested_validation_usage` scope around response parsing;
every nested retry loop reports its settled total through
:func:`report_nested_usage` exactly once when it exits.  The scope folds
those aggregates into the outer total when the validation phase settles, so
successful and failed nested calls are both counted and a nested call that
retried internally contributes its full aggregate a single time.

The mechanism is ContextVar based, so it works identically for the sync
and async retry paths and across ``await`` boundaries in one task.
"""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from instructor.v2.core.usage import _usage_snapshot, merge_usage_total


class NestedUsageCollector:
    """Collects settled usage totals reported by nested retry loops."""

    __slots__ = ("_totals",)

    def __init__(self) -> None:
        self._totals: list[Any] = []

    def add(self, total_usage: Any) -> None:
        """Store a deep snapshot of a nested call's final cumulative usage."""
        self._totals.append(_usage_snapshot(total_usage))

    @property
    def totals(self) -> list[Any]:
        """Snapshot totals from every nested invocation in this scope."""
        return self._totals


_collector_var: ContextVar[NestedUsageCollector | None] = ContextVar(
    "instructor_nested_usage_collector",
    default=None,
)


def get_nested_usage_collector() -> NestedUsageCollector | None:
    """Return the collector active for the current validation phase, if any."""
    return _collector_var.get()


def report_nested_usage(total_usage: Any) -> None:
    """Report a retry loop's settled total to the ambient collector.

    Called by every retry loop on exit.  Top-level calls have no ambient
    collector and the call is a no-op.  The reported value is snapshotted so
    later mutations of the nested loop's total cannot affect the outer fold.
    """
    collector = _collector_var.get()
    if collector is not None and total_usage is not None:
        collector.add(total_usage)


@contextmanager
def nested_validation_usage(
    total_usage: Any,
    *,
    emit_usage: Callable[[Any], None] | None = None,
) -> Generator[None, None, None]:
    """Collect nested-call usage while parsing and fold it into ``total_usage``.

    The collector is active only for the duration of the block.  When the
    block exits -- with a parsed result or with a validation/parse error --
    each reported nested aggregate is merged once into ``total_usage``.  If
    the fold changed the cumulative token count and ``emit_usage`` is
    provided, it is invoked with a fresh snapshot of ``total_usage`` so the
    outer event stream can report the fully accounted attempt.

    Exceptions raised inside the block are never suppressed; accounting runs
    in the ``finally`` before the error propagates to the retry handler.
    """
    collector = NestedUsageCollector()
    token = _collector_var.set(collector)
    changed = False
    try:
        yield
    finally:
        _collector_var.reset(token)
        for nested_total in collector.totals:
            if merge_usage_total(nested_total, total_usage):
                changed = True
        if changed and emit_usage is not None:
            emit_usage(_usage_snapshot(total_usage))
