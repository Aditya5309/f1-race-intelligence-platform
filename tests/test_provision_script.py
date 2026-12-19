"""
The Render build must never fail on a data problem, but it must not call a
refused ingest a success either. The scripts run for real, with `python`,
`pip` and `curl` replaced by stubs, in a throwaway working directory.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(_BASH is None, reason="needs bash")

_REQUIRED = ("races", "drivers", "constructors", "circuits", "driver_standings",
             "constructor_standings", "status", "qualifying", "results")


def _stub(path: Path, body: str) -> None:
    path.write_text("#!/usr/bin/env bash\n" + body, encoding="utf-8", newline="\n")
    path.chmod(0o755)


@pytest.fixture()
def build(tmp_path):
    """A working directory shaped like the checkout, plus stubs on PATH."""
    work = tmp_path / "work"
    (work / "scripts").mkdir(parents=True)
    for name in ("render_build.sh", "provision_upcoming_race_data.sh"):
        shutil.copy(_PROJECT_ROOT / "scripts" / name, work / "scripts" / name)
    (work / "data" / "interim").mkdir(parents=True)
    for name in _REQUIRED:
        (work / "data" / f"{name}.csv").write_text("x\n")
    (work / "data" / "interim" / "race_weather.csv").write_text("x\n")

    stubs = tmp_path / "stubs"
    stubs.mkdir()
    real = Path(sys.executable).as_posix()
    # `python -` (the report reader) runs for real; ingest and the rebuilds are stubs.
    _stub(stubs / "python", f'''
case "$*" in
  *ingest_jolpica*) exit "${{STUB_INGEST_EXIT:-0}}" ;;
  *build_interim*) exit "${{STUB_INTERIM_EXIT:-0}}" ;;
  -) exec "{real}" "$@" ;;
esac
exit 0
''')
    _stub(stubs / "pip", "exit 0\n")

    def run(script: str, *, ingest_exit: int = 0, interim_exit: int = 0,
            problems: list[str] | None = None):
        if problems is not None:
            (work / "ingest_report").mkdir(exist_ok=True)
            (work / "ingest_report" / "summary.json").write_text(
                json.dumps({"problems": problems}))
        env = {**os.environ, "PATH": f"{stubs}{os.pathsep}{os.environ['PATH']}",
               "STUB_INGEST_EXIT": str(ingest_exit),
               "STUB_INTERIM_EXIT": str(interim_exit)}
        return subprocess.run([_BASH, f"scripts/{script}"], cwd=work, env=env,
                              capture_output=True, text=True, timeout=120)

    run.work = work
    return run


def test_a_refreshed_snapshot_is_reported_as_provisioned(build):
    result = build("render_build.sh")

    assert result.returncode == 0
    assert "provisioned successfully" in result.stdout
    assert "STALE DATA" not in result.stdout + result.stderr


def test_a_refused_ingest_is_loud_in_the_build_log_but_does_not_fail_the_build(build):
    result = build("render_build.sh", ingest_exit=1,
                   problems=["2026 round 4 (raceId 1172) results: 2 differences"])

    assert result.returncode == 0  # the last good snapshot still gets served
    log = result.stdout + result.stderr
    assert "STALE DATA" in result.stderr
    assert "provisioned successfully" not in log
    assert "2026 round 4 (raceId 1172) results: 2 differences" in log
    assert "Rebuilding data/processed/master_dataset.parquet" in log  # still rebuilt


def test_the_provisioning_script_says_stale_with_its_own_exit_code(build):
    result = build("provision_upcoming_race_data.sh", ingest_exit=1)

    assert result.returncode == 2
    assert "LAST GOOD SNAPSHOT" in result.stderr


def test_missing_data_is_still_a_plain_failure(build):
    (build.work / "data" / "results.csv").unlink()

    result = build("provision_upcoming_race_data.sh", ingest_exit=1)

    assert result.returncode == 1
    assert "STALE DATA" not in result.stdout + result.stderr
    build_result = build("render_build.sh", ingest_exit=1)
    assert build_result.returncode == 0
    assert "provisioning failed or was incomplete" in build_result.stderr


@pytest.mark.parametrize("ingest_exit", [0, 1])
def test_a_failed_interim_build_is_a_plain_failure(build, ingest_exit):
    result = build("provision_upcoming_race_data.sh", ingest_exit=ingest_exit, interim_exit=1)

    assert result.returncode == 1
    assert "build_interim failed" in result.stderr
    build_result = build("render_build.sh", ingest_exit=ingest_exit, interim_exit=1)
    assert build_result.returncode == 0
    assert "provisioning failed or was incomplete" in build_result.stderr
    assert "provisioned successfully" not in build_result.stdout
