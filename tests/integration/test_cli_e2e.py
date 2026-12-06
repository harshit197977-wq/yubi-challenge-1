"""End-to-end CLI, atomic write crash safety, and report determinism integration tests."""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest

from yubi_bond import cli
from yubi_bond.io import canonical_json, sha256_of, write_json_atomic
from yubi_bond.report import render_table


def test_cli_e2e_and_deterministic_report_section(tmp_path: Path) -> None:
    """Full CLI run twice produces byte-identical deterministic JSON section and valid table."""
    out1 = tmp_path / "run1" / "report.json"
    out2 = tmp_path / "run2" / "report.json"

    env = dict(os.environ)
    env["PYTHONPATH"] = "src"
    env["PYTHONHASHSEED"] = "0"
    env["NUMBA_CPU_NAME"] = "generic"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "yubi_bond",
            "run",
            "--seed",
            "20261205",
            "--batch-size",
            "1000",
            "--repeats",
            "3",
            "--out",
            str(out1),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "RESULT: PASS" in proc.stdout

    rc2 = cli.main(
        [
            "run",
            "--seed",
            "20261205",
            "--batch-size",
            "1000",
            "--repeats",
            "3",
            "--out",
            str(out2),
        ]
    )
    assert rc2 == 0

    r1 = json.loads(out1.read_text(encoding="utf-8"))
    r2 = json.loads(out2.read_text(encoding="utf-8"))

    assert r1["status"] == "PASS"
    assert r2["status"] == "PASS"
    assert canonical_json(r1["deterministic"]) == canonical_json(r2["deterministic"])
    assert sha256_of(r1["deterministic"]) == sha256_of(r2["deterministic"])

    table = render_table(r1)
    assert "YUBI BOND  seed=20261205" in table
    assert "1 clean+accrued=dirty" in table
    assert "6 parity" in table
    assert "RESULT: PASS" in table


def test_write_json_atomic_crash_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A crash during os.replace leaves existing target untouched and cleans up temp file."""
    target = tmp_path / "report.json"
    original = {"status": "ORIGINAL"}
    write_json_atomic(target, original)
    before_bytes = target.read_bytes()

    def _boom(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        _ = (src, dst)
        raise OSError("Simulated crash mid-replace")

    monkeypatch.setattr(os, "replace", _boom)
    with pytest.raises(OSError, match="Simulated crash"):
        write_json_atomic(target, {"status": "CORRUPT_NEW"})

    assert target.read_bytes() == before_bytes
    leftover_tmps = list(tmp_path.glob(".tmp_*.json"))
    assert leftover_tmps == []


def test_write_json_atomic_sets_0644_permissions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """write_json_atomic applies 0o644 permissions before os.replace so bind-mounted host users can read."""
    events: list[tuple[str, str, int | None]] = []
    real_chmod = os.chmod
    real_replace = os.replace

    def _spy_chmod(p: str | os.PathLike[str], mode: int) -> None:
        events.append(("chmod", str(p), mode))
        real_chmod(p, mode)

    def _spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        events.append(("replace", str(src), None))
        real_replace(src, dst)

    monkeypatch.setattr(os, "chmod", _spy_chmod)
    monkeypatch.setattr(os, "replace", _spy_replace)

    target = tmp_path / "report.json"
    write_json_atomic(target, {"status": "PASS"})

    assert len(events) == 2
    assert events[0][0] == "chmod" and events[0][2] == 0o644
    assert events[1][0] == "replace" and events[1][1] == events[0][1]
    if os.name == "posix":
        assert stat.S_IMODE(target.stat().st_mode) == 0o644
