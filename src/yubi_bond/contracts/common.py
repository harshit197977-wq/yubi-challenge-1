"""Shared Pydantic base model and strict Decimal/int validators."""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, ValidationError

from yubi_bond.exceptions import DataContractError


def reject_float(value: Any) -> Any:
    """Reject Python/JSON floats, bools, and non-finite Decimals."""
    if isinstance(value, bool):
        raise ValueError("bool is not valid for Decimal field")
    if isinstance(value, float):
        raise ValueError("float is rejected in Decimal fields; pass Decimal, str, or int")
    if isinstance(value, Decimal) and not value.is_finite():
        raise ValueError("non-finite Decimal (NaN/Inf) is rejected")
    if isinstance(value, str):
        low = value.strip().lower()
        if low in {"nan", "snan", "inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"}:
            raise ValueError("non-finite Decimal string (NaN/Inf) is rejected")
    return value


def reject_non_int(value: Any) -> Any:
    """Reject booleans and floats in integer fields."""
    if isinstance(value, bool):
        raise ValueError("bool is not valid for integer field")
    if isinstance(value, float):
        raise ValueError("float is rejected in integer fields")
    return value


Dec = Annotated[Decimal, BeforeValidator(reject_float), Field(allow_inf_nan=False)]
PosDec = Annotated[Dec, Field(gt=0)]
NonNegDec = Annotated[Dec, Field(ge=0)]
StrictInt = Annotated[int, BeforeValidator(reject_non_int)]


def _extract_isin(data: Any) -> str | None:
    if isinstance(data, Mapping):
        raw = data.get("isin")
        if isinstance(raw, str) and raw:
            return raw
    return None


def _format_loc(loc: tuple[int | str, ...]) -> str:
    if not loc:
        return "__root__"
    return ".".join(str(part) for part in loc)


def wrap_validation_error(exc: ValidationError, *, isin: str | None = None) -> DataContractError:
    """Convert Pydantic ValidationError deterministically into DataContractError."""
    errors = sorted(
        exc.errors(),
        key=lambda err: (_format_loc(err.get("loc", ())), str(err.get("type", "")), str(err.get("msg", ""))),
    )
    first = errors[0] if errors else {}
    field_path = _format_loc(first.get("loc", ()))
    err_type = str(first.get("type", "validation_error"))
    msg = str(first.get("msg", "Data contract validation failed"))
    return DataContractError(
        f"{field_path}: {msg}",
        isin=isin,
        context={"field": field_path, "error_type": err_type},
    )


class ContractModel(BaseModel):
    """Immutable strict Pydantic v2 base contract wrapping ValidationError into DataContractError."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            raise wrap_validation_error(exc, isin=_extract_isin(data)) from None

    def __setattr__(self, name: str, value: Any) -> None:
        try:
            super().__setattr__(name, value)
        except ValidationError as exc:
            isin = getattr(self, "isin", None)
            raise wrap_validation_error(exc, isin=isin if isinstance(isin, str) else None) from None

    @classmethod
    def model_validate(
        cls,
        obj: Any,
        *,
        strict: bool | None = None,
        from_attributes: bool | None = None,
        context: Any | None = None,
    ) -> Any:
        try:
            return super().model_validate(
                obj,
                strict=strict,
                from_attributes=from_attributes,
                context=context,
            )
        except ValidationError as exc:
            raise wrap_validation_error(exc, isin=_extract_isin(obj)) from None

    @classmethod
    def model_validate_json(
        cls,
        json_data: str | bytes | bytearray,
        *,
        strict: bool | None = None,
        context: Any | None = None,
    ) -> Any:
        try:
            return super().model_validate_json(json_data, strict=strict, context=context)
        except ValidationError as exc:
            raise wrap_validation_error(exc, isin=None) from None
