"""Enumerations for yubi_bond contracts, conventions, and statuses."""

from __future__ import annotations

from enum import StrEnum


class CouponType(StrEnum):
    FIXED = "FIXED"
    ZERO = "ZERO"
    STEP = "STEP"


class DayCount(StrEnum):
    ACT_ACT_ICMA = "ACT/ACT ICMA"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_365F = "ACT/365F"
    ACT_360 = "ACT/360"
    THIRTY_360_BOND = "30/360 BOND"
    THIRTY_E_360 = "30E/360"
    THIRTY_360_US = "30/360 US"


class BDC(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"


class StubType(StrEnum):
    NONE = "NONE"
    SHORT_FIRST = "SHORT_FIRST"
    LONG_FIRST = "LONG_FIRST"
    SHORT_LAST = "SHORT_LAST"
    LONG_LAST = "LONG_LAST"


class Interpolation(StrEnum):
    LOG_LINEAR_DF = "LOG_LINEAR_DF"
    LINEAR_ZERO = "LINEAR_ZERO"


class QuoteBasis(StrEnum):
    CLEAN = "CLEAN"
    DIRTY = "DIRTY"
    YIELD = "YIELD"
    Z_SPREAD = "Z_SPREAD"


class DemandModel(StrEnum):
    LOG_LINEAR = "LOG_LINEAR"
    LOGISTIC = "LOGISTIC"
    CONST_ELAST = "CONST_ELAST"


class ElasticityRegime(StrEnum):
    PERFECTLY_INELASTIC = "PERFECTLY_INELASTIC"
    INELASTIC = "INELASTIC"
    UNIT = "UNIT"
    ELASTIC = "ELASTIC"
    SATURATED = "SATURATED"
    NO_CLEARING = "NO_CLEARING"


class SolverStatus(StrEnum):
    CONVERGED_NEWTON = "CONVERGED_NEWTON"
    CONVERGED_BRENT = "CONVERGED_BRENT"
    QUOTED = "QUOTED"
    YIELD_UNDEFINED = "YIELD_UNDEFINED"
    MATURED = "MATURED"
    FAILED = "FAILED"


class PricingPath(StrEnum):
    REFERENCE = "REFERENCE"
    FAST = "FAST"
