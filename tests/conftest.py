"""Shared pytest fixtures and Hypothesis profile registration."""

from __future__ import annotations

import decimal
import os
from collections.abc import Iterator

import pytest
from hypothesis import HealthCheck, settings

_CI_MAX_EXAMPLES = int(os.environ.get("HYPOTHESIS_MAX_EXAMPLES", "150"))

settings.register_profile(
    "ci",
    max_examples=_CI_MAX_EXAMPLES,
    derandomize=True,
    deadline=None,
    database=None,
    suppress_health_check=[HealthCheck.too_slow],
)
settings.register_profile(
    "deep",
    max_examples=2000,
    derandomize=True,
    deadline=None,
    database=None,
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "ci"))


@pytest.fixture(autouse=True)
def _restore_decimal_context() -> Iterator[None]:
    """Assert that global Decimal context is never mutated by tests."""
    before = decimal.getcontext().copy()
    yield
    after = decimal.getcontext()
    assert after.prec == before.prec
    assert after.rounding == before.rounding
    assert after.traps == before.traps
