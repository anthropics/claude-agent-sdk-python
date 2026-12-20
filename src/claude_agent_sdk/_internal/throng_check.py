"""Host-side checks for completed turns. Never forward the transcript or test logs."""

import json
import math
import subprocess
from pathlib import Path

import anyio

from ..types import ResultMessage, ThrongCheck, ThrongCheckResult


def _evidence(code: int, output: bytes) -> ThrongCheckResult:
    report = json.loads(output)
    invalid = ThrongCheckResult("invalid")
    if not isinstance(report, dict):
        return invalid
    if (
        code == 3
        and report.get("outcome") == "unchecked"
        and report.get("ran") is False
    ):
        return ThrongCheckResult("unchecked")
    if code == 2 and report.get("unavailable"):
        return ThrongCheckResult("unavailable")
    if code not in (0, 2) or report.get("ok") is not (code == 0):
        return invalid
    units = report.get("units")
    gates = report.get("gates")
    if not isinstance(units, list) or not units or not isinstance(gates, list):
        return invalid
    if code == 0 and (
        report.get("outcome")
        not in ("ran", "hit", "partial", "coalesced", "remote hit")
        or report.get("ran") is False
        or any(
            not isinstance(g, dict)
            or g.get("ok") is not True
            or g.get("installed") is not True
            for g in gates
        )
    ):
        return invalid

    cached = passed = failed = 0
    for unit in units:
        if not isinstance(unit, dict) or not isinstance(unit.get("cached"), bool):
            return invalid
        for count in (unit.get("passed"), unit.get("failed")):
            if type(count) is not int or count < 0:
                return invalid
        if unit.get("timed_out"):
            return ThrongCheckResult("timeout")
        if code == 0 and (
            unit.get("ok") is not True or unit.get("exit_code") != 0 or unit["failed"]
        ):
            return invalid
        cached += unit["cached"]
        passed += unit["passed"]
        failed += unit["failed"]
    return ThrongCheckResult(
        "passed" if code == 0 else "failed", len(units), cached, passed, failed
    )


async def _run(cwd: str | Path | None, config: ThrongCheck) -> ThrongCheckResult:
    if not cwd or not Path(cwd).is_absolute() or not config.executable.is_absolute():
        return ThrongCheckResult("invalid")
    if not math.isfinite(config.timeout_seconds) or config.timeout_seconds <= 0:
        return ThrongCheckResult("invalid")
    try:
        repo = Path(cwd).resolve(strict=True)
        executable = config.executable.resolve(strict=True)
        if not repo.is_dir() or executable.is_relative_to(repo):
            return ThrongCheckResult("invalid")
        with anyio.fail_after(config.timeout_seconds):
            version = await anyio.run_process(
                [str(executable), "--version"], check=False, stderr=subprocess.DEVNULL
            )
            if version.returncode or version.stdout.strip() != b"throng 0.6.0":
                return ThrongCheckResult("unavailable")
            check = await anyio.run_process(
                [str(executable), "check", "--repo", str(repo), "--json"],
                check=False,
                stderr=subprocess.DEVNULL,
            )
        return _evidence(check.returncode, check.stdout)
    except TimeoutError:
        return ThrongCheckResult("timeout")
    except OSError:
        return ThrongCheckResult("unavailable")
    except (ValueError, RecursionError):
        return ThrongCheckResult("invalid")


async def check_result(
    message: ResultMessage, cwd: str | Path | None, config: ThrongCheck
) -> None:
    check = await _run(cwd, config)
    message.throng_check = check
    if check.status != "passed":
        message.is_error = True
        diagnostic = f"Throng repository check: {check.status}."
        if check.status == "unchecked":
            diagnostic += " Configure [check.test] in throng.toml."
        elif check.status == "unavailable":
            diagnostic += " Check the Throng 0.6.0 executable and project test runner."
        message.errors = [*(message.errors or []), diagnostic]
