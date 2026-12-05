"""Strict JSON loading, canonical serialization, atomic writes, and hashing."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from yubi_bond.contracts.common import wrap_validation_error
from yubi_bond.contracts.market import MarketSnapshot
from yubi_bond.contracts.termsheet import BondTermSheet
from yubi_bond.exceptions import DataContractError


def _reject_json_float(token: str) -> Any:
    raise DataContractError(
        f"JSON float literal rejected: {token!r}; encode numeric values as strings or integers",
        context={"token": token},
    )


def _loads_strict(text: str) -> Any:
    try:
        return json.loads(
            text,
            parse_float=_reject_json_float,
            parse_constant=_reject_json_float,
        )
    except DataContractError:
        raise
    except json.JSONDecodeError as exc:
        raise DataContractError(
            f"Invalid JSON payload: {exc.msg}",
            context={"pos": str(exc.pos)},
        ) from None


def parse_term_sheet(raw: Mapping[str, Any] | str) -> BondTermSheet:
    """Strictly parse and validate a BondTermSheet from a mapping or JSON string."""
    data = _loads_strict(raw) if isinstance(raw, str) else raw
    if not isinstance(data, Mapping):
        raise DataContractError("BondTermSheet payload must be a JSON object")
    try:
        return BondTermSheet.model_validate(data)
    except ValidationError as exc:
        isin = data.get("isin") if isinstance(data.get("isin"), str) else None
        raise wrap_validation_error(exc, isin=isin) from None


def parse_market_snapshot(raw: Mapping[str, Any] | str) -> MarketSnapshot:
    """Strictly parse and validate a MarketSnapshot from a mapping or JSON string."""
    data = _loads_strict(raw) if isinstance(raw, str) else raw
    if not isinstance(data, Mapping):
        raise DataContractError("MarketSnapshot payload must be a JSON object")
    try:
        return MarketSnapshot.model_validate(data)
    except ValidationError as exc:
        raise wrap_validation_error(exc) from None


def load_inputs(directory: Path) -> tuple[tuple[BondTermSheet, ...], MarketSnapshot]:
    """Load term_sheets.json and market_snapshot.json from directory."""
    ts_path = directory / "term_sheets.json"
    mkt_path = directory / "market_snapshot.json"
    if not ts_path.exists() or not mkt_path.exists():
        raise DataContractError(
            "Missing term_sheets.json or market_snapshot.json",
            context={"directory": str(directory)},
        )
    raw_ts = _loads_strict(ts_path.read_text(encoding="utf-8"))
    if not isinstance(raw_ts, list):
        raise DataContractError("term_sheets.json must contain a JSON array")
    terms = tuple(parse_term_sheet(item) for item in raw_ts)
    snapshot = parse_market_snapshot(mkt_path.read_text(encoding="utf-8"))
    return terms, snapshot


def _json_default(obj: Any) -> Any:
    if isinstance(obj, BaseModel):
        return obj.model_dump(mode="python")
    if isinstance(obj, Decimal):
        return str(obj)
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    if hasattr(obj, "__dataclass_fields__"):
        return {k: getattr(obj, k) for k in obj.__dataclass_fields__}
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def canonical_json(obj: object) -> str:
    """Serialize obj deterministically with sorted keys and Decimals as strings."""
    return json.dumps(
        obj,
        default=_json_default,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def sha256_of(obj: object) -> str:
    """Return lowercase hex SHA-256 of canonical_json(obj)."""
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def write_json_atomic(path: Path, obj: object) -> None:
    """Atomically write canonical JSON to path using a temp file and os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(obj)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
