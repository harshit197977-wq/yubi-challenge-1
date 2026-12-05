"""Typed exception taxonomy for yubi_bond."""

from __future__ import annotations

from collections.abc import Mapping


class YubiPricingError(Exception):
    """Base exception for all domain, contract, numerical, and parity errors."""

    def __init__(
        self,
        message: str,
        *,
        isin: str | None = None,
        context: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.isin = isin
        self.context: dict[str, str] = (
            {str(k): str(v) for k, v in sorted(context.items())} if context is not None else {}
        )


class DataContractError(YubiPricingError):
    """Raised when input schemas, types, or domain constraints fail validation."""


class ScheduleError(YubiPricingError):
    """Raised on invalid coupon schedules, stubs, calendars, or settlement dates."""


class DayCountError(YubiPricingError):
    """Raised on unsupported day-count conventions or invalid date intervals."""


class SolverError(YubiPricingError):
    """Raised when YTM/clearing root-finding fails, is unbracketed, or leaves domain."""


class PrecisionError(YubiPricingError):
    """Raised when Decimal precision bounds or magnitude ceilings are breached."""


class ParityError(YubiPricingError):
    """Raised when fast-path float64 outputs breach parity against the Decimal reference."""


class ElasticityError(YubiPricingError):
    """Raised on invalid demand curve parameters, shocks, or clearing failures."""
