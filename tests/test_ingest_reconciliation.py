"""
End-to-end tests for scripts/ingest_jolpica.py's calendar reconciliation and
guards, replaying the 2026 round offset: the source added a round (16) that
the local 22-race calendar did not have.

Source responses are fictional, hand-made JSON (tests/_fixtures/jolpica/); the
client is a fake that fails on any unexpected request, so no test can reach the
network. The local data/ tree is built in tmp_path from the pre-fix calendar.
Raceids mirror the real case: 1191 is the added race, 1184 the one after it and
1190 the season's last.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from src.data import calendar_sync as sync
from src.data.cleaner import clean_results
from src.data.validator import ALLOWED_RESULT_STATUSES
from src.features.driver_form import add_driver_form_features

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_FIXTURES = _PROJECT_ROOT / "tests" / "_fixtures" / "jolpica"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "ingest_jolpica_reconciliation", _PROJECT_ROOT / "scripts" / "ingest_jolpica.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ingest = _load_module()

#: After round 17 (11 Oct), before the next race.
NOW = datetime(2026, 10, 12, 6, 0, tzinfo=UTC)
SEPANG_ID, SINGAPORE_ID, ABU_DHABI_ID = 1191, 1184, 1190
_RACE_COLUMNS = (
    "raceId,year,round,circuitId,name,date,time,url,fp1_date,fp1_time,fp2_date,fp2_time,"
    "fp3_date,fp3_time,quali_date,quali_time,sprint_date,sprint_time"
).split(",")


def _fixture(name: str) -> dict:
    return json.loads((_FIXTURES / f"{name}.json").read_text(encoding="utf-8"))


def _synthetic_field() -> tuple[list[str], list[str], dict[int, list[str]]]:
    """(driver refs, constructor refs, {round: finishing order}) of rounds
    1-15. Round r is won by the r-th driver after the first, as in the fixtures."""
    entries = _fixture("results_2026_16")["RaceTable"]["Races"][0]["Results"]
    refs = sorted(e["Driver"]["driverId"] for e in entries)
    teams = sorted({e["Constructor"]["constructorId"] for e in entries})
    orders = {r: refs[r:] + refs[:r] for r in range(1, 16)}
    return refs, teams, orders


def _season(key: str, rounds: dict[int, list]) -> dict:
    return {"RaceTable": {"Races": [{"round": str(r), key: e} for r, e in rounds.items()]}}


def _standings(round_: int, key: str, entity: str, id_key: str, refs: list[str]) -> dict:
    rows = [{entity: {id_key: ref}, "points": "0", "position": str(i),
             "positionText": str(i), "wins": "0"} for i, ref in enumerate(refs, start=1)]
    return {"StandingsTable": {"StandingsLists": [
        {"season": "2026", "round": str(round_), key: rows}]}}


def _source() -> dict[str, dict]:
    """path -> MRData, as of NOW. The two season paths hold every row; the fake
    client pages them as jolpica does."""
    _, teams, orders = _synthetic_field()
    results = {r: [{"Driver": {"driverId": d}, "position": str(i), "positionText": str(i),
                    "points": "0", "laps": "50", "status": "Finished"}
                   for i, d in enumerate(order, start=1)]
               for r, order in orders.items()}
    quali = {r: [{"Driver": {"driverId": d}, "position": str(i)}
                 for i, d in enumerate(order, start=1)] for r, order in orders.items()}
    responses = {
        "2026/": _fixture("calendar_2026"),
        "2027/": {"total": "0", "RaceTable": {"Races": []}},
    }
    for round_, order in orders.items():
        responses[f"2026/{round_}/driverStandings/"] = _standings(
            round_, "DriverStandings", "Driver", "driverId", order)
        responses[f"2026/{round_}/constructorStandings/"] = _standings(
            round_, "ConstructorStandings", "Constructor", "constructorId", teams)
    for round_ in (16, 17):
        for endpoint, name in (
            ("results", "results"), ("qualifying", "qualifying"),
            ("driverStandings", "driver_standings"),
            ("constructorStandings", "constructor_standings"),
        ):
            responses[f"2026/{round_}/{endpoint}/"] = _fixture(f"{name}_2026_{round_}")
        results[round_] = _fixture(f"results_2026_{round_}")["RaceTable"]["Races"][0]["Results"]
        quali[round_] = _fixture(
            f"qualifying_2026_{round_}")["RaceTable"]["Races"][0]["QualifyingResults"]
    responses["2026/results/"] = _season("Results", copy.deepcopy(results))
    responses["2026/qualifying/"] = _season("QualifyingResults", copy.deepcopy(quali))
    return responses


_SEASON_PATHS = {"2026/results/": "Results", "2026/qualifying/": "QualifyingResults"}


def _page(payload: dict, key: str, offset: int, limit: int) -> dict:
    rows = [(race, entry) for race in payload["RaceTable"]["Races"] for entry in race[key]]
    races: dict[str, dict] = {}
    for race, entry in rows[offset:offset + limit]:
        races.setdefault(race["round"], {**race, key: []})[key].append(entry)
    return {"total": str(len(rows)), "limit": str(limit), "offset": str(offset),
            "RaceTable": {"Races": list(races.values())}}


class _Response:
    status_code = 200
    reason_phrase = "Server Error"
    request = None

    def __init__(self, payload):
        self._payload = payload
        if payload is None:  # a source outage for this path
            self.status_code = 500

    def json(self):
        return {"MRData": copy.deepcopy(self._payload)}


class _FakeClient:
    def __init__(self, responses: dict[str, dict]):
        self.responses = responses
        self.requested: list[str] = []
        self.offsets: list[tuple[str, int]] = []

    def get(self, url: str) -> _Response:
        path, query = url.split("/ergast/f1/", 1)[1].split("?", 1)
        self.requested.append(path)
        if path not in self.responses:
            raise AssertionError(f"unexpected request: {path}")
        if path not in _SEASON_PATHS or self.responses[path] is None:
            return _Response(self.responses[path])
        params = dict(part.split("=") for part in query.split("&"))
        offset, limit = int(params.get("offset", 0)), int(params["limit"])
        self.offsets.append((path, offset))
        return _Response(_page(self.responses[path], _SEASON_PATHS[path], offset, limit))


@pytest.fixture(autouse=True)
def _no_delay(monkeypatch):
    monkeypatch.setattr(ingest, "REQUEST_DELAY_SECONDS", 0)
    monkeypatch.setattr(ingest, "RETRY_BACKOFF_SECONDS", 0)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)  # set on CI runners


# ---------------------------------------------------------------------------
# The pre-fix local data/ tree
# ---------------------------------------------------------------------------

def _quoted(value: str | None) -> str:
    return "\\N" if value is None else f'"{value}"'


def _write(path: Path, header: list[str], rows: list[list]) -> None:
    lines = [",".join(header)] + [",".join(str(v) for v in row) for row in rows]
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


@pytest.fixture()
def data_dir(tmp_path) -> Path:
    """22-race calendar without Sepang, rounds 1-15 ingested."""
    data = tmp_path / "data"
    data.mkdir()
    calendar = _fixture("calendar_2026")["RaceTable"]["Races"]
    circuit_ids = {r["Circuit"]["circuitId"]: i for i, r in enumerate(calendar, start=1)}
    _write(data / "circuits.csv", ["circuitId", "circuitRef", "name"],
           [[i, ref, ref] for ref, i in circuit_ids.items()])

    old = [r for r in calendar if r["Circuit"]["circuitId"] != "added_ring"]
    rows = []
    for round_, race in enumerate(old, start=1):
        def session(key, part, race=race):
            return (race.get(key) or {}).get(part, "\\N").rstrip("Z")

        rows.append([
            1168 + round_, 2026, round_, circuit_ids[race["Circuit"]["circuitId"]],
            _quoted(race["raceName"]), _quoted(race["date"]),
            _quoted(race["time"].rstrip("Z")), _quoted(race["url"]),
            *[session(key, part)
              for key in ("FirstPractice", "SecondPractice", "ThirdPractice",
                          "Qualifying", "Sprint")
              for part in ("date", "time")],
        ])
    _write(data / "races.csv", _RACE_COLUMNS, rows)

    refs, teams, orders = _synthetic_field()
    driver_id = {ref: i for i, ref in enumerate(refs, start=1)}
    _write(data / "drivers.csv",
           ["driverId", "driverRef", "number", "code", "forename", "surname", "dob",
            "nationality", "url"],
           [[i, ref, "\\N", "\\N", ref, ref, "\\N", "\\N", "\\N"]
            for ref, i in driver_id.items()])
    _write(data / "constructors.csv",
           ["constructorId", "constructorRef", "name", "nationality", "url"],
           [[i, ref, ref, "\\N", "\\N"] for i, ref in enumerate(teams, start=1)])

    results, quali, drv, con = [], [], [], []
    for round_ in range(1, 16):
        race_id = 1168 + round_
        for pos, ref in enumerate(orders[round_], start=1):
            results.append([len(results) + 1, race_id, driver_id[ref], 1, 1, pos, pos, pos, pos,
                            0, 50, "\\N", "\\N", "\\N", "\\N", "\\N", "\\N", 1])
            quali.append([len(quali) + 1, race_id, driver_id[ref], 1, 1, pos,
                          "1:30.000", "\\N", "\\N"])
            drv.append([len(drv) + 1, race_id, driver_id[ref], 0, pos, pos, 0])
        for pos in range(1, 12):
            con.append([len(con) + 1, race_id, pos, 0, pos, pos, 0])
    _write(data / "results.csv",
           ["resultId", "raceId", "driverId", "constructorId", "number", "grid", "position",
            "positionText", "positionOrder", "points", "laps", "time", "milliseconds",
            "fastestLap", "rank", "fastestLapTime", "fastestLapSpeed", "statusId"], results)
    _write(data / "qualifying.csv",
           ["qualifyId", "raceId", "driverId", "constructorId", "number", "position",
            "q1", "q2", "q3"], quali)
    _write(data / "driver_standings.csv",
           ["driverStandingsId", "raceId", "driverId", "points", "position",
            "positionText", "wins"], drv)
    _write(data / "constructor_standings.csv",
           ["constructorStandingsId", "raceId", "constructorId", "points", "position",
            "positionText", "wins"], con)
    return data


def _run(data_dir: Path, responses=None, *args: str, now: datetime = NOW):
    client = _FakeClient(responses or _source())
    code = ingest.main(["--data-dir", str(data_dir), *args], client=client, now=now)
    return code, client


def _snapshot(data_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(data_dir.iterdir())}


def _csv(data_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"{name}.csv", na_values=["\\N"])


def _winner(data_dir: Path, race_id: int) -> str:
    results = _csv(data_dir, "results")
    row = results[(results["raceId"] == race_id) & (results["positionOrder"] == 1)]
    drivers = _csv(data_dir, "drivers").set_index("driverId")["driverRef"]
    return drivers[row["driverId"].iloc[0]]


def _report(data_dir: Path) -> dict:
    return json.loads((data_dir.parent / "ingest_report" / "summary.json").read_text())


def _assert_fails(data_dir: Path, capsys, message: str, responses=None, *args, now=NOW):
    before = _snapshot(data_dir)
    code, client = _run(data_dir, responses, *args, now=now)
    assert code == 1
    assert message in capsys.readouterr().err
    assert _snapshot(data_dir) == before, "a failed run must not change data"
    assert any(message in p for p in _report(data_dir)["problems"])
    return client


# ---------------------------------------------------------------------------
# The offset itself
# ---------------------------------------------------------------------------

def test_inserted_round_is_added_and_results_land_on_the_right_races(data_dir):
    untouched = (data_dir / "races.csv").read_bytes().splitlines()[:16]  # header + 15 races

    code, client = _run(data_dir)

    assert code == 0
    races = _csv(data_dir, "races").set_index("raceId")
    assert len(races) == 23
    assert races.loc[SEPANG_ID, "round"] == 16
    assert races.loc[SEPANG_ID, "date"] == "2026-10-04"
    assert races.loc[SINGAPORE_ID, "round"] == 17
    assert races.loc[ABU_DHABI_ID, "round"] == 23
    assert _winner(data_dir, SEPANG_ID) == "driver_17"
    assert _winner(data_dir, SINGAPORE_ID) == "driver_18"
    assert _report(data_dir)["season_warnings"] == []
    results = _csv(data_dir, "results")
    assert (results["raceId"] == SEPANG_ID).sum() == 22
    assert (results["raceId"] == SINGAPORE_ID).sum() == 22
    assert results["raceId"].isin(range(1185, 1191)).sum() == 0
    assert (data_dir / "races.csv").read_bytes().splitlines()[:16] == untouched
    assert "2026/18/results/" not in client.requested  # not run yet


def test_second_run_changes_no_bytes(data_dir):
    assert _run(data_dir)[0] == 0
    before = _snapshot(data_dir)

    code, _ = _run(data_dir)

    assert code == 0
    assert _snapshot(data_dir) == before


def test_mixed_line_endings_are_preserved(data_dir):
    """The real files mix LF (original dump) and CRLF (rows appended on Windows)."""
    path = data_dir / "results.csv"
    lines = path.read_bytes().splitlines()
    mixed = [line + (b"\r\n" if i > 300 else b"\n") for i, line in enumerate(lines)]
    path.write_bytes(b"".join(mixed))

    assert _run(data_dir)[0] == 0

    assert path.read_bytes().startswith(b"".join(mixed))
    assert (_csv(data_dir, "results")["raceId"] == SEPANG_ID).sum() == 22
    assert _run(data_dir, None, "--refetch", str(SEPANG_ID))[0] == 0
    assert path.read_bytes().startswith(b"".join(mixed))


def test_dry_run_writes_nothing(data_dir):
    before = _snapshot(data_dir)

    code, _ = _run(data_dir, None, "--dry-run")

    assert code == 0
    assert _snapshot(data_dir) == before
    assert _report(data_dir)["totals"]["races_ingested"] == 2
    assert any("insert raceId 1191" in c for c in _report(data_dir)["calendar_changes"])


def test_already_shifted_data_is_not_silently_accepted(data_dir, capsys):
    """The real corrupted state: Sepang's results stored under Singapore."""
    stale = pd.read_csv(data_dir / "results.csv", dtype=str, keep_default_na=False)
    shifted = stale[stale["raceId"] == "1183"].assign(raceId=str(SINGAPORE_ID))
    pd.concat([stale, shifted]).to_csv(data_dir / "results.csv", index=False)

    _assert_fails(data_dir, capsys, "new race precedes races that already have results")


# ---------------------------------------------------------------------------
# Stored data against the source's full classification
# ---------------------------------------------------------------------------

def _source_results(responses: dict, round_: int) -> list[dict]:
    races = responses["2026/results/"]["RaceTable"]["Races"]
    return next(r for r in races if r["round"] == str(round_))["Results"]


def _swap_second_and_third(responses: dict) -> None:
    """Same winner, different classification: what a winner-only check misses."""
    entries = _source_results(responses, 17)
    entries[1]["Driver"], entries[2]["Driver"] = entries[2]["Driver"], entries[1]["Driver"]


def _change_points(responses: dict) -> None:
    _source_results(responses, 17)[3]["points"] = "99"


def _change_status(responses: dict) -> None:
    _source_results(responses, 17)[5]["positionText"] = "D"


def _change_qualifying(responses: dict) -> None:
    race = responses["2026/qualifying/"]["RaceTable"]["Races"][0]
    race["QualifyingResults"][0]["position"] = "2"


def _change_driver_standings(responses: dict) -> None:
    standings = responses["2026/3/driverStandings/"]["StandingsTable"]["StandingsLists"][0]
    standings["DriverStandings"][4]["points"] = "7"


def _change_constructor_standings(responses: dict) -> None:
    standings = responses["2026/1/constructorStandings/"]["StandingsTable"]["StandingsLists"][0]
    standings["ConstructorStandings"][10]["position"] = "10"


def _change_laps(responses: dict) -> None:
    _source_results(responses, 17)[2]["laps"] = "48"


def _change_driver_wins(responses: dict) -> None:
    standings = responses["2026/3/driverStandings/"]["StandingsTable"]["StandingsLists"][0]
    standings["DriverStandings"][4]["wins"] = "5"


def _change_driver_position(responses: dict) -> None:
    standings = responses["2026/3/driverStandings/"]["StandingsTable"]["StandingsLists"][0]
    standings["DriverStandings"][4]["position"] = "9"


def _change_constructor_points(responses: dict) -> None:
    standings = responses["2026/1/constructorStandings/"]["StandingsTable"]["StandingsLists"][0]
    standings["ConstructorStandings"][10]["points"] = "9"


def _change_constructor_wins(responses: dict) -> None:
    standings = responses["2026/1/constructorStandings/"]["StandingsTable"]["StandingsLists"][0]
    standings["ConstructorStandings"][10]["wins"] = "3"


@pytest.mark.parametrize("change, race_id, table", [
    (_change_laps, SINGAPORE_ID, "results"),
    (_swap_second_and_third, SINGAPORE_ID, "results"),
    (_change_points, SINGAPORE_ID, "results"),
    (_change_status, SINGAPORE_ID, "results"),
    (_change_qualifying, 1169, "qualifying"),
    (_change_driver_standings, 1171, "driver_standings"),
    (_change_constructor_standings, 1169, "constructor_standings"),
    (_change_driver_wins, 1171, "driver_standings"),
    (_change_driver_position, 1171, "driver_standings"),
    (_change_constructor_points, 1169, "constructor_standings"),
    (_change_constructor_wins, 1169, "constructor_standings"),
])
def test_any_classification_difference_fails_and_names_the_refetch(
        data_dir, capsys, change, race_id, table):
    assert _run(data_dir)[0] == 0
    responses = _source()
    change(responses)
    before = _snapshot(data_dir)

    code, _ = _run(data_dir, responses)

    err = capsys.readouterr().err
    assert code == 1
    assert f"(raceId {race_id}) {table}:" in err
    assert f"--refetch {race_id}" in err
    assert _snapshot(data_dir) == before


def test_status_wording_alone_is_not_a_difference(data_dir):
    assert _run(data_dir)[0] == 0
    responses = _source()
    _source_results(responses, 17)[0]["status"] = "Lapped"

    assert _run(data_dir, responses)[0] == 0


def test_season_endpoints_are_paged_and_requests_are_reported(data_dir):
    code, client = _run(data_dir)

    assert code == 0
    # 17 rounds of 22 rows: four pages, with races split across page ends.
    assert [o for p, o in client.offsets if p == "2026/results/"] == [0, 100, 200, 300]
    assert [o for p, o in client.offsets if p == "2026/qualifying/"] == [0, 100, 200, 300]
    assert _report(data_dir)["requests"] == len(client.requested)
    assert len(client.requested) == len(set(client.requested)) + 6  # only the extra pages


def test_truncated_season_pages_are_rejected(data_dir):
    class _Short(_FakeClient):
        def get(self, url):
            response = super().get(url)
            if "2026/results/?" in url:
                response._payload["total"] = "999"
            return response

    before = _snapshot(data_dir)

    assert ingest.main(["--data-dir", str(data_dir)], client=_Short(_source()), now=NOW) == 1

    assert _snapshot(data_dir) == before
    assert any("of 999 rows" in p for p in _report(data_dir)["problems"])


# ---------------------------------------------------------------------------
# Future dates and identity
# ---------------------------------------------------------------------------

def test_results_for_a_race_that_has_not_started_are_rejected(data_dir, capsys):
    """Clock between Sepang and Singapore, source already claiming round 17."""
    client = _assert_fails(
        data_dir, capsys, "source has results for a race that has not started",
        now=datetime(2026, 10, 5, tzinfo=UTC))
    assert "2026/17/results/" not in client.requested


def test_explicit_future_round_is_rejected(data_dir, capsys):
    _assert_fails(data_dir, capsys, "has not started yet", None,
                  "--year", "2026", "--round", "23")


def test_results_response_for_another_circuit_is_rejected(data_dir, capsys):
    responses = _source()
    race = responses["2026/16/results/"]["RaceTable"]["Races"][0]
    race["Circuit"] = {"circuitId": "circuit_16"}

    _assert_fails(data_dir, capsys, "source describes", responses)


def test_calendar_circuit_change_on_the_same_date_is_rejected(data_dir, capsys):
    responses = _source()
    responses["2026/"]["RaceTable"]["Races"][-1]["Circuit"] = {"circuitId": "circuit_21"}

    _assert_fails(data_dir, capsys, "circuit disagrees", responses)


def test_reschedule_needs_an_explicit_flag(data_dir, capsys):
    responses = _source()
    responses["2026/"]["RaceTable"]["Races"][-1]["date"] = "2026-12-13"

    _assert_fails(data_dir, capsys, "--accept-reschedule 1190", responses)
    code, _ = _run(data_dir, responses, "--accept-reschedule", "1190")

    assert code == 0
    assert _csv(data_dir, "races").set_index("raceId").loc[ABU_DHABI_ID, "date"] == "2026-12-13"


def test_race_missing_from_source_needs_retire(data_dir, capsys):
    responses = _source()
    calendar = responses["2026/"]
    calendar["RaceTable"]["Races"] = calendar["RaceTable"]["Races"][:-1]
    calendar["total"] = "22"

    _assert_fails(data_dir, capsys, "--retire 1190", responses)
    code, _ = _run(data_dir, responses, "--retire", "1190")

    assert code == 0
    assert ABU_DHABI_ID not in set(_csv(data_dir, "races")["raceId"])


def test_override_flag_that_does_not_apply_fails(data_dir, capsys):
    _assert_fails(data_dir, capsys, "does not call for it", None, "--retire", "1190")


# ---------------------------------------------------------------------------
# Late and implausible data
# ---------------------------------------------------------------------------

def _without(responses: dict, path: str) -> dict:
    key = "StandingsLists" if "Standings" in path else "Races"
    table = "StandingsTable" if "Standings" in path else "RaceTable"
    responses[path] = {table: {key: []}}
    return responses


def test_race_missing_standings_is_skipped_whole_within_grace(data_dir):
    responses = _without(_source(), "2026/17/driverStandings/")

    code, _ = _run(data_dir, responses)

    assert code == 0
    assert _winner(data_dir, SEPANG_ID) == "driver_17"
    for table in ("results", "qualifying", "driver_standings", "constructor_standings"):
        assert SINGAPORE_ID not in set(_csv(data_dir, table)["raceId"])
    assert _report(data_dir)["pending_races"][0]["missing"] == ["driver standings"]


def test_race_still_missing_after_grace_fails(data_dir, capsys):
    responses = _without(_source(), "2026/17/results/")
    late = datetime(2026, 10, 11, 23, tzinfo=UTC) + sync.GRACE_PERIOD + timedelta(hours=1)

    _assert_fails(data_dir, capsys, "source has no results", responses, now=late)


def test_truncated_results_are_rejected(data_dir, capsys):
    responses = _source()
    del responses["2026/16/results/"]["RaceTable"]["Races"][0]["Results"][17:]

    _assert_fails(data_dir, capsys, "17 rows, expected at least 18", responses)


def test_results_with_two_winners_are_rejected(data_dir, capsys):
    responses = _source()
    entries = responses["2026/16/results/"]["RaceTable"]["Races"][0]["Results"]
    entries[1]["position"] = "1"

    _assert_fails(data_dir, capsys, "results do not have exactly one winner", responses)


def test_results_with_no_winner_are_rejected(data_dir, capsys):
    responses = _source()
    responses["2026/16/results/"]["RaceTable"]["Races"][0]["Results"][0]["position"] = "2"

    _assert_fails(data_dir, capsys, "results do not have exactly one winner", responses)


def test_count_guards_are_minimums_not_exact_counts():
    def entry(i):
        return {"Driver": {"driverId": f"d{i}"}, "position": str(i)}

    assert sync.check_results([entry(i) for i in range(1, 19)], "x") == []
    assert sync.check_results([entry(i) for i in range(1, 31)], "x") == []
    assert sync.check_minimum(25, sync.MIN_DRIVER_STANDINGS_ROWS, "x") == []
    assert sync.check_minimum(12, sync.MIN_CONSTRUCTOR_STANDINGS_ROWS, "x") == []
    assert sync.check_minimum(9, sync.MIN_CONSTRUCTOR_STANDINGS_ROWS, "x")


# ---------------------------------------------------------------------------
# --refetch
# ---------------------------------------------------------------------------

def _swap_winner(data_dir: Path, race_id: int) -> None:
    frame = pd.read_csv(data_dir / "results.csv", dtype=str, keep_default_na=False)
    rows = frame.index[frame["raceId"] == str(race_id)]
    first, second = rows[0], rows[1]
    frame.loc[[first, second], "positionOrder"] = ["2", "1"]
    frame.to_csv(data_dir / "results.csv", index=False, lineterminator="\n")


def test_refetch_replaces_one_races_rows_and_reruns_guards(data_dir, capsys):
    assert _run(data_dir)[0] == 0
    _swap_winner(data_dir, SEPANG_ID)
    _assert_fails(data_dir, capsys, f"(raceId {SEPANG_ID}) results:")
    others = _csv(data_dir, "results").query("raceId != @SEPANG_ID").reset_index(drop=True)

    code, client = _run(data_dir, None, "--refetch", str(SEPANG_ID))

    assert code == 0
    assert _winner(data_dir, SEPANG_ID) == "driver_17"
    results = _csv(data_dir, "results")
    assert (results["raceId"] == SEPANG_ID).sum() == 22
    pd.testing.assert_frame_equal(
        results.query("raceId != @SEPANG_ID").reset_index(drop=True), others)
    for table in ("qualifying", "driver_standings", "constructor_standings"):
        frame = _csv(data_dir, table)
        key = "constructorId" if table.startswith("constructor") else "driverId"
        assert not frame.duplicated(["raceId", key]).any()
    assert "2026/17/results/" not in client.requested


def test_unranked_standings_entry_is_stored_as_null(data_dir):
    """The source omits "position" for an entry it has not ranked."""
    responses = _source()
    for path, key in (("2026/16/driverStandings/", "DriverStandings"),
                      ("2026/16/constructorStandings/", "ConstructorStandings")):
        last = responses[path]["StandingsTable"]["StandingsLists"][0][key][-1]
        del last["position"]
        last["positionText"] = "-"

    assert _run(data_dir, responses)[0] == 0

    for table in ("driver_standings", "constructor_standings"):
        rows = _csv(data_dir, table).query("raceId == @SEPANG_ID")
        assert rows["position"].isna().sum() == 1
    assert _run(data_dir, responses)[0] == 0


def test_refetch_never_deletes_when_the_source_has_nothing(data_dir, capsys):
    assert _run(data_dir)[0] == 0
    responses = _without(_source(), "2026/17/qualifying/")

    _assert_fails(data_dir, capsys, "source has no qualifying", responses,
                  "--refetch", str(SINGAPORE_ID))


def test_refetch_of_a_race_without_results_fails(data_dir, capsys):
    _assert_fails(data_dir, capsys, "no stored results", None, "--refetch", "1190")


def test_explicit_round_with_results_points_to_refetch(data_dir, capsys):
    assert _run(data_dir)[0] == 0
    _assert_fails(data_dir, capsys, "use --refetch", None, "--year", "2026", "--round", "16")


# ---------------------------------------------------------------------------
# A repeated --refetch id
# ---------------------------------------------------------------------------

def _counts(data_dir: Path, race_id: int) -> list[int]:
    return [int((_csv(data_dir, t)["raceId"] == race_id).sum())
            for t in ("results", "qualifying", "driver_standings", "constructor_standings")]


def test_repeated_refetch_id_writes_the_race_once(data_dir):
    assert _run(data_dir)[0] == 0

    code, client = _run(data_dir, None, "--refetch", str(SEPANG_ID),
                        "--refetch", str(SEPANG_ID))

    assert code == 0
    assert _counts(data_dir, SEPANG_ID) == [22, 22, 22, 11]
    assert client.requested.count("2026/16/results/") == 1


def test_fetching_a_race_twice_in_one_run_queues_its_rows_once(data_dir):
    run = ingest._Run(data_dir, NOW)
    client = _FakeClient(_source())
    run.refresh_calendar(client, set(), set(), set())

    run.ingest_race(client, run._race(SEPANG_ID))
    run.ingest_race(client, run._race(SEPANG_ID), refetch=True)

    assert [len(run.new_rows[t]) for t in ingest._TABLES] == [22, 22, 22, 11]


# ---------------------------------------------------------------------------
# All files or none, and an honest report
# ---------------------------------------------------------------------------

def _fail_replacing(monkeypatch, *names: str, error: type[BaseException] = PermissionError):
    """os.replace fails for these destinations (the nth name, on the nth failure)."""
    real, pending = ingest.os.replace, list(names)

    def replace(src, dst):
        if pending and Path(dst).name == pending[0]:
            pending.pop(0)
            raise error("injected failure")
        real(src, dst)

    monkeypatch.setattr(ingest.os, "replace", replace)


@pytest.mark.parametrize("failing", ["races.csv", "results.csv", "constructor_standings.csv"])
def test_failure_mid_write_restores_every_file(data_dir, monkeypatch, failing):
    before = _snapshot(data_dir)
    _fail_replacing(monkeypatch, failing)

    code, _ = _run(data_dir)

    assert code == 1
    assert _snapshot(data_dir) == before  # also: no .tmp or .bak left behind
    report = _report(data_dir)
    assert report["committed"] is False
    assert report["reason"] == "write failed; no data file was changed"
    assert any("injected failure" in p for p in report["problems"])


def test_interrupt_mid_write_restores_every_file_and_still_reports(data_dir, monkeypatch):
    before = _snapshot(data_dir)
    _fail_replacing(monkeypatch, "results.csv", error=KeyboardInterrupt)

    with pytest.raises(KeyboardInterrupt):
        _run(data_dir)

    assert _snapshot(data_dir) == before
    report = _report(data_dir)
    assert report["committed"] is False
    assert report["reason"] == "write failed; no data file was changed"


def test_interrupt_before_the_write_still_reports(data_dir, monkeypatch):
    before = _snapshot(data_dir)

    def interrupted(*_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(ingest, "fetch_season", interrupted)

    with pytest.raises(KeyboardInterrupt):
        _run(data_dir)

    assert _snapshot(data_dir) == before
    report = _report(data_dir)
    assert report["committed"] is False and report["reason"].startswith("not written")


def test_incomplete_rollback_keeps_the_original_and_says_so(data_dir, monkeypatch, capsys):
    before = _snapshot(data_dir)
    # results.csv fails during the write, then races.csv fails to be restored.
    real, calls = ingest.os.replace, []

    def replace(src, dst):
        name = Path(dst).name
        calls.append(name)
        if name == "results.csv" or calls.count("races.csv") == 2:
            raise PermissionError("injected failure")
        real(src, dst)

    monkeypatch.setattr(ingest.os, "replace", replace)

    code, _ = _run(data_dir)

    assert code == 1
    assert _report(data_dir)["reason"] == "write failed and the rollback was incomplete"
    backups = list(data_dir.glob("races.csv.*.bak"))
    assert len(backups) == 1 and backups[0].read_bytes() == before["races.csv"]
    assert "Could not restore races.csv" in capsys.readouterr().err
    assert not list(data_dir.glob("*.tmp"))


@pytest.mark.parametrize("second_failure", [KeyboardInterrupt, MemoryError])
def test_second_failure_during_restore_keeps_every_original(
        data_dir, monkeypatch, capsys, second_failure):
    """The last swap fails, then the 2nd restore fails with an error that is
    not an OSError. Nothing may be deleted and nothing may be called unchanged."""
    before = _snapshot(data_dir)
    real, state = ingest.os.replace, {"restores": 0}

    def replace(src, dst):
        if str(src).endswith(".bak"):
            state["restores"] += 1
            if state["restores"] == 2:
                raise second_failure("injected second failure")
        elif Path(dst).name == "constructor_standings.csv":
            raise PermissionError("injected failure")
        real(src, dst)

    monkeypatch.setattr(ingest.os, "replace", replace)

    if second_failure is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            _run(data_dir)
    else:
        assert _run(data_dir)[0] == 1

    report = _report(data_dir)
    assert report["committed"] is False
    assert report["reason"] == "write failed and the rollback was incomplete"
    assert not any("no data file was changed" in p for p in report["problems"])
    assert "Could not restore results.csv" in capsys.readouterr().err
    after = _snapshot(data_dir)
    assert not [n for n in after if n.endswith(".tmp")]
    backups = {n.split(".csv")[0] + ".csv": b for n, b in after.items() if n.endswith(".bak")}
    for name, original in before.items():
        # every original is either back in place or kept, byte for byte, as a .bak
        assert after[name] == original or backups.get(name) == original, name
    assert backups["results.csv"] == before["results.csv"]
    assert after["results.csv"] != before["results.csv"]  # the one that could not be restored


def test_report_says_whether_anything_was_written(data_dir):
    def outcome():
        report = _report(data_dir)
        return report["committed"], report["reason"]

    assert _run(data_dir, None, "--dry-run")[0] == 0
    assert outcome() == (False, "not written: --dry-run")

    responses = _source()
    _change_points(responses)
    assert _run(data_dir, responses)[0] == 1
    assert outcome() == (False, "not written: 2 problem(s)")
    assert _report(data_dir)["totals"]["races_ingested"] == 2  # fetched, not written

    assert _run(data_dir)[0] == 0
    committed, reason = outcome()
    assert committed and reason.startswith("wrote ") and "results.csv" in reason

    assert _run(data_dir)[0] == 0
    assert outcome() == (False, "nothing to change")


@pytest.mark.parametrize("path, payload, message", [
    ("2026/", {"total": "40", "RaceTable": {"Races": []}}, "calendar response truncated"),
    ("2026/", None, "request failed"),
    ("2026/16/results/", None, "request failed"),
    ("2026/3/driverStandings/", None, "request failed"),
])
def test_source_errors_still_produce_a_report(data_dir, capsys, path, payload, message):
    responses = _source()
    responses[path] = payload

    _assert_fails(data_dir, capsys, message, responses)

    assert _report(data_dir)["committed"] is False


# ---------------------------------------------------------------------------
# Next season never blocks the current one
# ---------------------------------------------------------------------------

def _next_calendar(circuit: str = "circuit_01") -> dict:
    return {"total": "1", "RaceTable": {"Races": [{
        "season": "2027", "round": "1", "raceName": "Next", "date": "2027-03-07",
        "Circuit": {"circuitId": circuit}}]}}


@pytest.mark.parametrize("payload, message", [
    (None, "request failed"),
    ({"total": "5", "RaceTable": {"Races": []}}, "truncated"),
    (_next_calendar("nowhere"), "unknown circuitRef"),
])
def test_next_season_failure_warns_but_current_season_is_written(
        data_dir, capsys, monkeypatch, tmp_path, payload, message):
    summary = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    responses = _source()
    responses["2027/"] = payload

    code, _ = _run(data_dir, responses)

    assert code == 0
    assert _winner(data_dir, SEPANG_ID) == "driver_17"
    report = _report(data_dir)
    assert report["committed"] is True and report["problems"] == []
    assert any(message in w for w in report["season_warnings"])
    assert all(w.startswith("calendar sync failed: ") for w in report["season_warnings"])
    assert "::warning title=Next season problem::calendar sync failed: " in capsys.readouterr().out
    assert message in summary.read_text(encoding="utf-8")
    assert 2027 not in set(_csv(data_dir, "races")["year"])


def test_next_season_outage_during_the_stored_data_check_only_warns(data_dir, capsys):
    responses = _source()
    responses["2027/"] = _next_calendar()
    responses["2027/results/"] = {"total": "0", "RaceTable": {"Races": []}}
    assert _run(data_dir, responses)[0] == 0
    assert 2027 in set(_csv(data_dir, "races")["year"])
    assert _report(data_dir)["season_warnings"] == []

    responses["2027/results/"] = None
    capsys.readouterr()

    assert _run(data_dir, responses)[0] == 0
    warnings = _report(data_dir)["season_warnings"]
    assert len(warnings) == 1
    assert warnings[0].startswith("stored-data check failed: 2027: ")
    assert "request failed" in warnings[0]
    assert "calendar sync failed" not in capsys.readouterr().out


def test_current_season_still_blocks_when_next_season_also_fails(data_dir, capsys):
    responses = _source()
    responses["2027/"] = None
    del responses["2026/16/results/"]["RaceTable"]["Races"][0]["Results"][17:]

    _assert_fails(data_dir, capsys, "17 rows, expected at least 18", responses)

    assert _report(data_dir)["season_warnings"]


@pytest.mark.parametrize("payload", [
    {"total": "1", "RaceTable": {"Races": [{"season": "2027"}]}},  # fields missing
    {"total": "1"},                                                # no race table
])
def test_next_season_unreadable_calendar_only_warns(data_dir, payload):
    responses = _source()
    responses["2027/"] = payload

    assert _run(data_dir, responses)[0] == 0
    assert any("2027 calendar" in w for w in _report(data_dir)["season_warnings"])


@pytest.mark.parametrize("step", ["reconcile", "check"])
def test_a_bug_while_handling_next_season_fails_the_run(data_dir, capsys, monkeypatch, step):
    """Only source and reconciliation errors are downgraded."""
    if step == "reconcile":
        real = ingest.sync.reconcile_season

        def broken(races, circuits, source, season, **kwargs):
            if season == 2027:
                raise KeyError("our bug")
            return real(races, circuits, source, season, **kwargs)

        monkeypatch.setattr(ingest.sync, "reconcile_season", broken)
        responses = _source()
    else:
        responses = _source()
        responses["2027/"] = _next_calendar()
        responses["2027/results/"] = {"total": "0", "RaceTable": {"Races": []}}
        real_check = ingest._Run._check_season

        def broken_check(self, client, season):
            if season == 2027:
                raise KeyError("our bug")
            return real_check(self, client, season)

        monkeypatch.setattr(ingest._Run, "_check_season", broken_check)

    _assert_fails(data_dir, capsys, "KeyError: 'our bug'", responses)

    assert _report(data_dir)["season_warnings"] == []


# ---------------------------------------------------------------------------
# --refetch in a season that is not otherwise synced
# ---------------------------------------------------------------------------

OLD_FIRST, OLD_SECOND = 1001, 1002


def _add_complete_2025(data_dir: Path) -> dict:
    """Two finished 2025 races, stored as copies of 2026 rounds 1-2, and the
    source responses that agree with them (plus the 2026 ones)."""
    refs, teams, orders = _synthetic_field()
    path = data_dir / "races.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    for race_id, round_, circuit_id, date in ((OLD_FIRST, 1, 1, "2025-03-02"),
                                              (OLD_SECOND, 2, 2, "2025-03-16")):
        values = {"raceId": race_id, "year": 2025, "round": round_, "circuitId": circuit_id,
                  "name": '"Old"', "date": f'"{date}"'}
        lines.append(",".join(str(values.get(c, "\\N")) for c in _RACE_COLUMNS))
    path.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    for name in ("results", "qualifying", "driver_standings", "constructor_standings"):
        frame = pd.read_csv(data_dir / f"{name}.csv", dtype=str, keep_default_na=False)
        copies = []
        for old_id, new_id in (("1169", OLD_FIRST), ("1170", OLD_SECOND)):
            rows = frame[frame["raceId"] == old_id].assign(raceId=str(new_id))
            rows.iloc[:, 0] = (rows.iloc[:, 0].astype(int) + 100000 + new_id).astype(str)
            copies.append(rows)
        pd.concat([frame, *copies]).to_csv(
            data_dir / f"{name}.csv", index=False, lineterminator="\n")

    def driver(ref):
        return {"driverId": ref, "givenName": ref, "familyName": ref}

    team = {"constructorId": teams[0], "name": teams[0]}
    responses = _source()
    calendar, season_results, season_quali = [], [], []
    for round_, date in ((1, "2025-03-02"), (2, "2025-03-16")):
        head = {"season": "2025", "round": str(round_), "raceName": "Old", "date": date,
                "Circuit": {"circuitId": f"circuit_{round_:02d}"}}
        results = [{"Driver": driver(d), "Constructor": team, "position": str(i),
                    "positionText": str(i), "points": "0", "laps": "50", "status": "Finished"}
                   for i, d in enumerate(orders[round_], start=1)]
        quali = [{"Driver": driver(d), "Constructor": team, "position": str(i)}
                 for i, d in enumerate(orders[round_], start=1)]
        calendar.append(head)
        season_results.append({**head, "Results": results})
        season_quali.append({**head, "QualifyingResults": quali})
        responses[f"2025/{round_}/results/"] = {"RaceTable": {"Races": [
            {**head, "Results": copy.deepcopy(results)}]}}
        responses[f"2025/{round_}/qualifying/"] = {"RaceTable": {"Races": [
            {**head, "QualifyingResults": quali}]}}
        for endpoint, key, entity, id_key, ids in (
            ("driverStandings", "DriverStandings", "Driver", "driverId", orders[round_]),
            ("constructorStandings", "ConstructorStandings", "Constructor", "constructorId",
             teams),
        ):
            payload = _standings(round_, key, entity, id_key, ids)
            payload["StandingsTable"]["StandingsLists"][0]["season"] = "2025"
            for row in payload["StandingsTable"]["StandingsLists"][0][key]:
                ref = row[entity][id_key]
                row[entity] = driver(ref) if entity == "Driver" else {id_key: ref, "name": ref}
            responses[f"2025/{round_}/{endpoint}/"] = payload
    responses["2025/"] = {"total": "2", "RaceTable": {"Races": calendar}}
    responses["2025/results/"] = {"RaceTable": {"Races": season_results}}
    responses["2025/qualifying/"] = {"RaceTable": {"Races": season_quali}}
    return responses


def test_refetch_in_a_complete_season_checks_only_that_race(data_dir):
    responses = _add_complete_2025(data_dir)
    # the other 2025 race now differs from the source
    responses["2025/results/"]["RaceTable"]["Races"][1]["Results"][3]["points"] = "9"
    assert _run(data_dir, responses)[0] == 0  # 2025 is not synced by a normal run

    code, client = _run(data_dir, responses, "--refetch", str(OLD_FIRST))

    assert code == 0
    assert "2025/2/driverStandings/" not in client.requested
    assert _counts(data_dir, OLD_FIRST) == [22, 22, 22, 11]


def test_refetched_race_in_a_complete_season_is_still_checked(data_dir, capsys):
    responses = _add_complete_2025(data_dir)
    assert _run(data_dir, responses)[0] == 0
    responses["2025/results/"]["RaceTable"]["Races"][0]["Results"][3]["points"] = "9"

    _assert_fails(data_dir, capsys, f"(raceId {OLD_FIRST}) results:", responses,
                  "--refetch", str(OLD_FIRST))


def test_refetch_in_a_synced_season_still_checks_the_whole_season(data_dir, capsys):
    assert _run(data_dir)[0] == 0
    responses = _source()
    _change_points(responses)  # Singapore differs; Sepang is the one refetched

    _assert_fails(data_dir, capsys, f"(raceId {SINGAPORE_ID}) results:", responses,
                  "--refetch", str(SEPANG_ID))


# ---------------------------------------------------------------------------
# The report directory and leftover copies
# ---------------------------------------------------------------------------

def test_previous_report_files_are_removed_and_others_kept(data_dir):
    assert _run(data_dir)[0] == 0
    report = data_dir.parent / "ingest_report"
    assert (report / "new_results.csv").exists()
    (report / "notes.txt").write_text("mine")

    assert _run(data_dir)[0] == 0  # nothing new this time

    assert sorted(p.name for p in report.iterdir()) == ["notes.txt", "summary.json"]


def test_a_run_that_dies_leaves_no_earlier_report(data_dir):
    assert _run(data_dir)[0] == 0
    (data_dir / "results.csv").unlink()

    with pytest.raises(FileNotFoundError):
        _run(data_dir)

    assert not (data_dir.parent / "ingest_report" / "summary.json").exists()


@pytest.mark.parametrize("args, state", [
    ((), "data/ WAS changed (wrote "),
    (("--dry-run",), "not written: --dry-run"),
])
def test_unwritable_report_fails_the_run_and_says_what_happened(
        data_dir, capsys, monkeypatch, args, state):
    def refuse(*_args, **_kwargs):
        raise PermissionError("report folder is locked")

    monkeypatch.setattr(ingest, "write_ingest_report", refuse)
    before = _snapshot(data_dir)

    code, _ = _run(data_dir, None, *args)

    assert code == 1
    err = capsys.readouterr().err
    assert "could not write the ingest report: PermissionError" in err
    assert state in err
    assert (_snapshot(data_dir) != before) is (not args)


@pytest.mark.parametrize("name", ["results.csv.x1.bak", "races.csv.x2.tmp", "interim/a.tmp"])
def test_leftover_copies_are_warned_about(data_dir, capsys, name):
    (data_dir / name).parent.mkdir(exist_ok=True)
    (data_dir / name).write_text("left by a killed run")

    assert _run(data_dir)[0] == 0

    err = capsys.readouterr().err
    assert "WARNING: leftover file(s)" in err and Path(name).name in err
    assert (data_dir / name).exists()  # reported, never deleted


def test_no_leftover_warning_on_a_clean_tree(data_dir, capsys):
    assert _run(data_dir)[0] == 0
    assert "leftover" not in capsys.readouterr().err


# ---------------------------------------------------------------------------
# Which statuses a refetch keeps
# ---------------------------------------------------------------------------

_ENTRY = {"position": "17", "positionText": "R", "laps": "43"}


@pytest.mark.parametrize("stored, entry, kept", [
    ((17, "R", 43), _ENTRY, True),
    ((None, "R", 43), _ENTRY, True),      # blank position, unclassified
    ((18, "R", 43), _ENTRY, False),       # position differs
    ((17, "W", 43), _ENTRY, False),       # positionText differs
    ((17, "R", 42), _ENTRY, False),       # laps differ
    ((6, "6", 57), {"position": "6", "positionText": "6", "laps": "57"}, True),
    ((None, "6", 57), {"position": "6", "positionText": "6", "laps": "57"}, False),
])
def test_status_is_kept_only_when_position_text_and_laps_match(stored, entry, kept):
    position, text, laps = stored
    frame = pd.DataFrame([{"driverId": 7, "position": position, "positionText": text,
                           "laps": laps, "statusId": 44}])

    out = sync.kept_statuses(frame, [{"driverId": 7}], [entry])

    assert out == ({7: 44} if kept else {})


def test_refetch_keeps_matching_statuses_logs_them_and_is_repeatable(data_dir, capsys):
    (data_dir / "status.csv").write_text("statusId,status\n1,Finished\n44,Detail\n")
    assert _run(data_dir)[0] == 0
    path = data_dir / "results.csv"
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    rows = frame.index[frame["raceId"] == str(SEPANG_ID)]
    frame.loc[rows, "statusId"] = "44"
    changed, unclassified = rows[2], rows[20]  # a finisher and the retirement
    frame.loc[changed, "laps"] = "11"
    frame.loc[unclassified, "position"] = "21"
    frame.to_csv(path, index=False, lineterminator="\n")

    def statuses() -> list[int]:
        results = _csv(data_dir, "results")
        race = results[results["raceId"] == SEPANG_ID].sort_values("positionOrder")
        return race["statusId"].tolist()

    expected = [44] * 22
    expected[2] = 1  # laps differed: the source's value
    capsys.readouterr()

    assert _run(data_dir, None, "--refetch", str(SEPANG_ID))[0] == 0

    assert statuses() == expected
    kept = _report(data_dir)["status_kept"]
    assert len(kept) == 21 and {k["status"] for k in kept} == {"Detail"}
    assert capsys.readouterr().out.count("Kept status: raceId 1191") == 21

    # The refetch blanked the retirement's position; a second one keeps it all.
    assert _run(data_dir, None, "--refetch", str(SEPANG_ID))[0] == 0
    assert statuses() == expected


# ---------------------------------------------------------------------------
# How fresh status values are classified (must match the training encoding)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("position_text, source_status, result_status, finished", [
    ("3", "Finished", "Finished", True),
    ("14", "Lapped", "Finished", True),
    ("16", "Retired", "Finished", True),   # classified retirement
    ("R", "Retired", "Retired", False),
    ("W", "Did not start", "Withdrawn", False),
])
def test_fresh_status_values_classify_like_training_data(
        position_text, source_status, result_status, finished):
    position, text, status_id = ingest.normalize_finish(position_text)
    frame = pd.DataFrame([{
        "raceId": race, "driverId": 1, "constructorId": 1, "points": 0.0, "laps": 50,
        "position": None if position == ingest.NA_TOKEN else int(position),
        "positionText": text, "statusId": status_id,
    } for race in (1, 2)])

    cleaned = clean_results(frame)
    form = add_driver_form_features(cleaned.assign(
        year=2026, round=[1, 2], winner=0, positionOrder=16))

    assert set(cleaned["result_status"]) == {result_status} <= ALLOWED_RESULT_STATUSES
    assert set(cleaned["finished"]) == {finished}
    assert form.sort_values("round")["driver_dnf_rate_last_5"].iloc[1] == float(not finished)


def test_historical_classified_retirement_is_not_a_dnf():
    """2010-2021 rows with a number and a failure status (e.g. Engine, id 5)."""
    cleaned = clean_results(pd.DataFrame([{
        "raceId": 1, "driverId": 1, "constructorId": 1, "points": 0.0, "laps": 50,
        "position": 16, "positionText": "16", "statusId": 5}]))

    assert cleaned["finished"].tolist() == [True]


# ---------------------------------------------------------------------------
# Upcoming-race qualifying
# ---------------------------------------------------------------------------

def _singapore_qualifying_time() -> datetime:
    calendar = _fixture("calendar_2026")["RaceTable"]["Races"]
    session = next(r for r in calendar if r["round"] == "17")["Qualifying"]
    return sync.start_time(session["date"], session.get("time"))


def _before_singapore() -> dict:
    responses = _source()
    for path in _SEASON_PATHS:
        responses[path]["RaceTable"]["Races"].pop()
    return responses


def test_upcoming_qualifying_is_not_requested_before_it_starts(data_dir):
    code, client = _run(data_dir, _before_singapore(),
                        now=_singapore_qualifying_time() - timedelta(hours=1))

    assert code == 0
    assert "2026/17/qualifying/" not in client.requested


def test_upcoming_qualifying_is_replaced_not_duplicated_after_the_race(data_dir):
    code, _ = _run(data_dir, _before_singapore(),
                   now=_singapore_qualifying_time() + timedelta(hours=2))
    assert code == 0
    quali = _csv(data_dir, "qualifying")
    assert (quali["raceId"] == SINGAPORE_ID).sum() == 22

    assert _run(data_dir)[0] == 0

    quali = _csv(data_dir, "qualifying")
    assert (quali["raceId"] == SINGAPORE_ID).sum() == 22
    assert not quali["qualifyId"].duplicated().any()


# ---------------------------------------------------------------------------
# Calendar unit cases
# ---------------------------------------------------------------------------

def test_unknown_start_time_counts_as_end_of_day():
    assert sync.start_time("2026-10-04", None) == datetime(2026, 10, 4, 23, 59, 59, tzinfo=UTC)
    assert sync.start_time("2026-10-04", float("nan")).hour == 23


def test_truncated_calendar_response_raises():
    calendar = _fixture("calendar_2026")
    calendar["total"] = "40"
    with pytest.raises(ValueError, match="truncated"):
        sync.parse_calendar(calendar)


def test_synced_seasons_include_an_unfinished_earlier_year():
    races = pd.DataFrame({
        "raceId": [1, 2], "year": [2025, 2026], "date": ["2025-12-01", "2026-03-01"],
        "time": ["12:00:00", "12:00:00"],
    })
    now = datetime(2027, 1, 5, tzinfo=UTC)
    assert sync.synced_seasons(races, pd.DataFrame({"raceId": [1]}), now) == [2026, 2027, 2028]


def _reconcile(local: list[tuple], source: list[tuple], **kwargs):
    """local: (raceId, round, circuitId, date); source: (round, circuitRef, date)."""
    races = pd.DataFrame(
        [{"raceId": i, "year": 2026, "round": r, "circuitId": c, "name": "gp", "date": d}
         for i, r, c, d in local])
    circuits = pd.DataFrame({"circuitId": [1, 2], "circuitRef": ["a", "b"]})
    calendar = [sync.SourceRace(2026, r, c, d, "gp") for r, c, d in source]
    kwargs.setdefault("referenced_race_ids", set())
    kwargs.setdefault("result_race_ids", set())
    return sync.reconcile_season(races, circuits, calendar, 2026, **kwargs)


def test_two_races_at_one_circuit_match_on_date():
    plan = _reconcile([(1, 1, 1, "2026-03-01"), (2, 2, 1, "2026-03-08")],
                      [(1, "a", "2026-03-01"), (2, "a", "2026-03-08")])
    assert not plan.problems and not plan.changed


def test_ambiguous_reschedule_at_one_circuit_fails():
    plan = _reconcile([(1, 1, 1, "2026-03-01"), (2, 2, 1, "2026-03-08")],
                      [(1, "a", "2026-04-01"), (2, "a", "2026-04-08")])
    assert any("ambiguous" in p for p in plan.problems)


@pytest.mark.parametrize("kwargs, message", [
    ({"referenced_race_ids": {1}, "retire": {1}}, "cannot retire"),
    ({}, "--retire 1"),
])
def test_retire_rules(kwargs, message):
    plan = _reconcile([(1, 1, 1, "2026-03-01")], [], **kwargs)
    assert any(message in p for p in plan.problems)


def test_race_with_results_cannot_be_rescheduled():
    plan = _reconcile([(1, 1, 1, "2026-03-01")], [(1, "a", "2026-04-01")],
                      accept_reschedule={1}, result_race_ids={1})
    assert any("cannot reschedule" in p for p in plan.problems)


def test_unknown_circuit_fails():
    plan = _reconcile([(1, 1, 1, "2026-03-01")],
                      [(1, "a", "2026-03-01"), (2, "nowhere", "2026-03-08")])
    assert any("unknown circuitRef" in p for p in plan.problems)


def test_round_order_must_follow_date_order():
    plan = _reconcile([(1, 1, 1, "2026-03-01"), (2, 2, 2, "2026-03-08")],
                      [(2, "a", "2026-03-01"), (1, "b", "2026-03-08")])
    assert any("does not follow date order" in p for p in plan.problems)


# ===========================================================================
# Second adversarial review: fixes, and guards that no test used to cover
# ===========================================================================

BOM = b"\xef\xbb\xbf"
_AFTER_SINGAPORE_QUALIFYING = timedelta(hours=2)


def _race(responses: dict, round_: int, endpoint: str = "results") -> dict:
    return responses[f"2026/{round_}/{endpoint}/"]["RaceTable"]["Races"][0]


def _standings_list(responses: dict, round_: int, endpoint: str) -> dict:
    return responses[f"2026/{round_}/{endpoint}/"]["StandingsTable"]["StandingsLists"][0]


# -- (a) a byte-order mark -----------------------------------------------------

def _without_bom(data_dir: Path) -> dict[str, bytes]:
    return {name: raw.removeprefix(BOM) for name, raw in _snapshot(data_dir).items()}


@pytest.mark.parametrize("table", [
    "races", "results", "qualifying", "driver_standings", "constructor_standings",
    "drivers", "constructors",
])
def test_a_bom_in_any_table_behaves_like_no_bom(data_dir, tmp_path, table):
    clean = tmp_path / "clean" / "data"
    shutil.copytree(data_dir, clean)
    path = data_dir / f"{table}.csv"
    path.write_bytes(BOM + path.read_bytes())

    assert _run(clean)[0] == 0
    assert _run(data_dir)[0] == 0

    assert _without_bom(data_dir) == _without_bom(clean)
    races = _csv(data_dir, "races")
    assert races["raceId"].notna().all()
    assert SEPANG_ID in set(races["raceId"])
    for name in ("races", "results", "qualifying", "driver_standings",
                 "constructor_standings"):
        assert not (data_dir / f"{name}.csv").read_bytes().startswith(BOM), name
    before = _snapshot(data_dir)
    assert _run(data_dir)[0] == 0
    assert _snapshot(data_dir) == before


# -- (b) upcoming-race qualifying gets the same checks as any other -----------------

def _upcoming_now() -> datetime:
    return _singapore_qualifying_time() + _AFTER_SINGAPORE_QUALIFYING


def _upcoming_entries(responses: dict) -> list[dict]:
    return _race(responses, 17, "qualifying")["QualifyingResults"]


def _driver_twice(entries: list[dict]) -> None:
    entries[1]["Driver"] = entries[0]["Driver"]


def _bad_position(entries: list[dict]) -> None:
    entries[2]["position"] = "pole"


@pytest.mark.parametrize("damage, message", [
    (_driver_twice, "a driver appears twice"),
    (_bad_position, "position value(s) invalid (not a number)"),
])
def test_upcoming_qualifying_is_checked_before_it_is_written(
        data_dir, capsys, damage, message):
    responses = _before_singapore()
    damage(_upcoming_entries(responses))

    _assert_fails(data_dir, capsys, message, responses, now=_upcoming_now())


@pytest.mark.parametrize("field, value", [
    ("date", "2026-10-12"), ("season", "2025"), ("round", "16"),
    ("Circuit", {"circuitId": "circuit_01"}),
])
def test_upcoming_qualifying_for_another_race_is_rejected(data_dir, capsys, field, value):
    responses = _before_singapore()
    _race(responses, 17, "qualifying")[field] = value

    _assert_fails(data_dir, capsys, "source describes", responses, now=_upcoming_now())


# -- (c) is in tests/test_provision_script.py ----------------------------------------

# -- (d) a partial payload inside the grace period is pending ------------------------

@pytest.mark.parametrize("keep", [0, 10])
def test_partial_or_empty_results_inside_grace_are_pending(data_dir, keep):
    responses = _source()
    del _race(responses, 17)["Results"][keep:]

    code, _ = _run(data_dir, responses)

    assert code == 0
    assert _report(data_dir)["pending_races"][0]["missing"] == [f"results ({keep} rows)"]
    assert _winner(data_dir, SEPANG_ID) == "driver_17"
    for table in ("results", "qualifying", "driver_standings", "constructor_standings"):
        assert SINGAPORE_ID not in set(_csv(data_dir, table)["raceId"])


def test_partial_qualifying_inside_grace_is_pending(data_dir):
    responses = _source()
    del _race(responses, 17, "qualifying")["QualifyingResults"][10:]

    code, _ = _run(data_dir, responses)

    assert code == 0
    assert _report(data_dir)["pending_races"][0]["missing"] == ["qualifying (10 rows)"]
    assert SINGAPORE_ID not in set(_csv(data_dir, "qualifying")["raceId"])


def test_partial_results_after_grace_still_fail(data_dir, capsys):
    responses = _source()
    del _race(responses, 17)["Results"][10:]
    late = datetime(2026, 10, 11, 23, tzinfo=UTC) + sync.GRACE_PERIOD + timedelta(hours=1)

    _assert_fails(data_dir, capsys, "10 rows, expected at least 18", responses, now=late)


def test_partial_results_are_never_pending_for_a_refetch(data_dir, capsys):
    assert _run(data_dir)[0] == 0
    responses = _source()
    del _race(responses, 17)["Results"][10:]

    _assert_fails(data_dir, capsys, "10 rows, expected at least 18", responses,
                  "--refetch", str(SINGAPORE_ID))


# -- (e) numeric fields --------------------------------------------------------------

def _set(getter, index, field, value):
    def apply(responses: dict) -> None:
        getter(responses)[index][field] = value
    return apply


def _results16(responses):
    return _race(responses, 16)["Results"]


def _qualifying16(responses):
    return _race(responses, 16, "qualifying")["QualifyingResults"]


def _driver_standings16(responses):
    return _standings_list(responses, 16, "driverStandings")["DriverStandings"]


def _constructor_standings16(responses):
    return _standings_list(responses, 16, "constructorStandings")["ConstructorStandings"]


@pytest.mark.parametrize("damage, message", [
    (_set(_results16, 3, "points", "-5"), "points value(s) invalid (below 0)"),
    (_set(_results16, 3, "points", "lots"), "points value(s) invalid (not a number)"),
    (_set(_results16, 3, "laps", "banana"), "laps value(s) invalid (not a number)"),
    (_set(_results16, 3, "laps", "50.5"), "laps value(s) invalid (not a whole number)"),
    (_set(_results16, 3, "grid", "abc"), "grid value(s) invalid (not a number)"),
    (_set(_results16, 3, "grid", "-1"), "grid value(s) invalid (below 0)"),
    (_set(_qualifying16, 3, "position", "0"), "position value(s) invalid (below 1)"),
    (_set(_driver_standings16, 3, "points", "-1"), "points value(s) invalid (below 0)"),
    (_set(_driver_standings16, 3, "wins", "x"), "wins value(s) invalid (not a number)"),
    (_set(_constructor_standings16, 3, "points", "nan"),
     "points value(s) invalid (not a finite number)"),
])
def test_invalid_numbers_are_rejected_before_writing(data_dir, capsys, damage, message):
    responses = _source()
    damage(responses)

    _assert_fails(data_dir, capsys, message, responses)


def test_unclassified_and_pit_lane_values_are_valid_numbers():
    entries = [{"Driver": {"driverId": "a"}, "points": "0.5", "laps": "0", "grid": "0",
                "position": "20"}]
    assert sync.check_numeric_fields(entries, "results", "x") == []
    assert sync.check_numeric_fields([{"Driver": {"driverId": "a"}}], "results", "x") == []


# -- (f) workflow commands -----------------------------------------------------------

def test_workflow_command_characters_are_escaped_on_every_printed_line(
        capsys, tmp_path, monkeypatch):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    ingest.announce_season_warnings(
        ["2027: bad\n::error title=pwned::boom", "100% sure\r::warning::x"])

    out = capsys.readouterr().out
    commands = [line for line in out.splitlines() if line.startswith("::")]
    assert len(commands) == 2
    assert all(line.startswith("::warning title=Next season problem::") for line in commands)
    assert "pwned" in out  # still reported, as text
    assert len(summary.read_text().splitlines()) == 1
    written = summary.read_text()
    assert "100%25 sure%0D::warning::x" in written  # same encoding as the log line
    assert "bad%0A::error" in written


# -- guards that survived mutation until now -------------------------------------------

def _truncate(responses: dict, round_: int, endpoint: str, key: str, keep: int) -> None:
    holder = (_standings_list(responses, round_, endpoint)
              if key.endswith("Standings") else _race(responses, round_, endpoint))
    del holder[key][keep:]


@pytest.mark.parametrize("endpoint, key, minimum, message", [
    ("qualifying", "QualifyingResults", sync.MIN_QUALIFYING_ROWS, "qualifying"),
    ("driverStandings", "DriverStandings", sync.MIN_DRIVER_STANDINGS_ROWS,
     "driver standings"),
    ("constructorStandings", "ConstructorStandings", sync.MIN_CONSTRUCTOR_STANDINGS_ROWS,
     "constructor standings"),
])
def test_each_table_has_its_own_row_minimum(data_dir, capsys, endpoint, key, minimum, message):
    responses = _source()
    _truncate(responses, 16, endpoint, key, minimum - 1)

    _assert_fails(data_dir, capsys, f"{message}: {minimum - 1} rows, expected at least "
                  f"{minimum}", responses)


@pytest.mark.parametrize("what, make", [
    ("results", lambda e: sync.check_results(e, "x")),
    ("qualifying", lambda e: sync.check_qualifying(e, "x")),
    ("driver", lambda e: sync.check_standings(e, "driver_standings", "x")),
    ("constructor", lambda e: sync.check_standings(e, "constructor_standings", "x")),
])
def test_row_minimums_are_exact_boundaries(what, make):
    kind = "Constructor" if what == "constructor" else "Driver"
    key = "constructorId" if what == "constructor" else "driverId"
    minimum = {"results": sync.MIN_RESULT_ROWS, "qualifying": sync.MIN_QUALIFYING_ROWS,
               "driver": sync.MIN_DRIVER_STANDINGS_ROWS,
               "constructor": sync.MIN_CONSTRUCTOR_STANDINGS_ROWS}[what]

    def entries(n):
        return [{kind: {key: f"e{i}"}, "position": str(i)} for i in range(1, n + 1)]

    assert make(entries(minimum)) == []
    assert any("expected at least" in p for p in make(entries(minimum - 1)))


@pytest.mark.parametrize("endpoint, key, parent, message", [
    ("results", "Results", _race, "a driver appears twice in the results"),
    ("qualifying", "QualifyingResults", _race, "a driver appears twice"),
    ("driverStandings", "DriverStandings", _standings_list, "an entry appears twice"),
    ("constructorStandings", "ConstructorStandings", _standings_list,
     "an entry appears twice"),
])
def test_a_driver_or_team_listed_twice_is_rejected(
        data_dir, capsys, endpoint, key, parent, message):
    responses = _source()
    entries = parent(responses, 16, endpoint)[key]
    kind = "Constructor" if endpoint.startswith("constructor") else "Driver"
    entries[1][kind] = entries[0][kind]

    _assert_fails(data_dir, capsys, message, responses)


def test_duplicate_driver_guard_is_independent_of_the_winner_check():
    def entry(i, driver):
        return {"Driver": {"driverId": driver}, "position": str(i)}

    entries = [entry(i, f"d{i}") for i in range(1, 21)]
    entries[5] = entry(6, "d1")  # one winner, 20 rows, one driver twice

    assert sync.check_results(entries, "x") == ["x: a driver appears twice in the results"]


@pytest.mark.parametrize("endpoint", ["results", "qualifying"])
@pytest.mark.parametrize("field, value", [
    ("date", "2026-10-05"), ("season", "2025"), ("round", "15"),
])
def test_response_for_another_date_season_or_round_is_rejected(
        data_dir, capsys, endpoint, field, value):
    responses = _source()
    _race(responses, 16, endpoint)[field] = value

    _assert_fails(data_dir, capsys, "source describes", responses)


@pytest.mark.parametrize("field, value", [("date", "2026-10-05"), ("season", "2025"),
                                          ("round", "15"), ("circuit", "elsewhere")])
def test_identity_checks_each_field_alone(field, value):
    race = {"season": "2026", "round": "16", "date": "2026-10-04",
            "Circuit": {"circuitId": "circuit_16"}}
    assert sync.check_response_identity(race, 2026, 16, "2026-10-04", "circuit_16", "x") == []

    if field == "circuit":
        race["Circuit"] = {"circuitId": value}
    else:
        race[field] = value
    assert sync.check_response_identity(race, 2026, 16, "2026-10-04", "circuit_16", "x")


@pytest.mark.parametrize("endpoint, field, value", [
    ("driverStandings", "round", "15"), ("driverStandings", "season", "2025"),
    ("constructorStandings", "round", "15"), ("constructorStandings", "season", "2025"),
])
def test_standings_for_another_season_or_round_are_rejected(
        data_dir, capsys, endpoint, field, value):
    responses = _source()
    _standings_list(responses, 16, endpoint)[field] = value

    _assert_fails(data_dir, capsys, f"source returned {value if field == 'season' else '2026'}",
                  responses)


def _stored_race(counts: dict[str, int] | None = None, *, stored_twice: str | None = None):
    """One 20-driver, 10-team race in memory, stored and published identically.
    `counts` shortens a table on BOTH sides, so only the minimum can object."""
    counts = {"results": 20, "qualifying": 20, "driver_standings": 20,
              "constructor_standings": 10} | (counts or {})
    drivers = pd.DataFrame({"driverId": range(1, 21),
                            "driverRef": [f"d{i}" for i in range(1, 21)]})
    teams = pd.DataFrame({"constructorId": range(1, 11),
                          "constructorRef": [f"c{i}" for i in range(1, 11)]})
    races = pd.DataFrame({"raceId": [1], "year": [2026], "round": [1]})

    def driver(i):
        return {"Driver": {"driverId": f"d{i}"}}

    stored = {
        "results": [{"raceId": 1, "driverId": i, "positionText": str(i), "positionOrder": i,
                     "points": 0, "laps": 50} for i in range(1, counts["results"] + 1)],
        "qualifying": [{"raceId": 1, "driverId": i, "position": i}
                       for i in range(1, counts["qualifying"] + 1)],
        "driver_standings": [{"raceId": 1, "driverId": i, "position": i, "points": 0, "wins": 0}
                             for i in range(1, counts["driver_standings"] + 1)],
        "constructor_standings": [
            {"raceId": 1, "constructorId": i, "position": i, "points": 0, "wins": 0}
            for i in range(1, counts["constructor_standings"] + 1)],
    }
    source = {
        "results": [{**driver(i), "positionText": str(i), "position": str(i), "points": "0",
                     "laps": "50"} for i in range(1, counts["results"] + 1)],
        "qualifying": [{**driver(i), "position": str(i)}
                       for i in range(1, counts["qualifying"] + 1)],
        "driver_standings": [{**driver(i), "position": str(i), "points": "0", "wins": "0"}
                             for i in range(1, counts["driver_standings"] + 1)],
        "constructor_standings": [
            {"Constructor": {"constructorId": f"c{i}"}, "position": str(i), "points": "0",
             "wins": "0"} for i in range(1, counts["constructor_standings"] + 1)],
    }
    if stored_twice:  # the same driver's row stored a second time
        stored[stored_twice].append(dict(stored[stored_twice][0]))
    tables = {name: pd.DataFrame(rows) for name, rows in stored.items()}
    return races, drivers, teams, tables, {(2026, 1): source}


def _check(**kwargs) -> list[str]:
    races, drivers, teams, tables, source = _stored_race(**kwargs)
    return sync.check_stored_races(races, drivers, teams, tables, source, [2026])


def test_a_consistent_stored_race_has_no_problems():
    assert _check() == []


@pytest.mark.parametrize("table, minimum", [
    ("results", sync.MIN_RESULT_ROWS),
    ("qualifying", sync.MIN_QUALIFYING_ROWS),
    ("driver_standings", sync.MIN_DRIVER_STANDINGS_ROWS),
    ("constructor_standings", sync.MIN_CONSTRUCTOR_STANDINGS_ROWS),
])
def test_stored_races_must_have_a_plausible_row_count_even_if_they_match_the_source(
        table, minimum):
    problems = _check(counts={table: minimum - 1})

    assert problems == [
        f"2026 round 1 (raceId 1) {table}: {minimum - 1} rows, expected at least {minimum}"]
    assert _check(counts={table: minimum}) == []


@pytest.mark.parametrize("table", ["results", "qualifying", "driver_standings"])
def test_a_driver_stored_twice_is_reported(table):
    problems = _check(stored_twice=table)

    assert any(f"{table}: 1 difference(s) from the source: an entry is stored twice" in p
               for p in problems)


@pytest.mark.parametrize("table, field, value", [
    ("results", "points", -1), ("results", "laps", "banana"),
    ("qualifying", "position", 0), ("driver_standings", "points", -1),
    ("constructor_standings", "wins", "x"),
])
def test_the_stored_data_check_rejects_a_bad_number_even_when_both_sides_agree(
        table, field, value):
    races, drivers, teams, tables, source = _stored_race()
    tables[table][field] = tables[table][field].astype(object)
    tables[table].loc[0, field] = value
    source[(2026, 1)][table][0][field] = str(value)

    problems = sync.check_stored_races(races, drivers, teams, tables, source, [2026])

    assert any(f"{table}: 1 {field} value(s) invalid" in p for p in problems), problems


# -- guards with no test until the 2026-12-07 re-review --------------------------------

def test_two_races_sharing_a_round_number_are_rejected():
    races = pd.DataFrame({"year": [2026, 2026], "round": [1, 1],
                          "date": ["2026-03-01", "2026-03-08"]})

    assert sync.check_calendar_order(races, 2026) == ["2026: two races share a round number"]


def test_two_local_races_sharing_date_and_circuit_are_rejected():
    plan = _reconcile([(1, 1, "a", "2026-03-01"), (2, 2, "a", "2026-03-01")],
                      [(1, "a", "2026-03-01")])

    assert any("two local races share date and circuit" in p for p in plan.problems)
    assert not plan.changed


def test_a_source_calendar_repeating_date_and_circuit_is_rejected():
    plan = _reconcile([(1, 1, "a", "2026-03-01")],
                      [(1, "a", "2026-03-01"), (2, "a", "2026-03-01")])

    assert any("source calendar repeats a (date, circuit)" in p for p in plan.problems)
    assert not plan.changed


@pytest.mark.parametrize("table", [
    "results", "qualifying", "driver_standings", "constructor_standings"])
def test_a_stored_race_the_source_has_no_table_for_is_reported(table):
    races, drivers, teams, tables, source = _stored_race()
    del source[(2026, 1)][table]

    problems = sync.check_stored_races(races, drivers, teams, tables, source, [2026])

    assert problems == [
        f"2026 round 1 (raceId 1): has stored results but the source has no {table}"]


# -- control characters and workflow commands in source text ---------------------------

EVIL = "x\n::error title=pwn::INJECTED"


def _evil_race_name(responses):
    responses["2026/"]["RaceTable"]["Races"][15]["raceName"] = EVIL


def _evil_circuit(responses):
    responses["2026/"]["RaceTable"]["Races"][-1]["Circuit"] = {"circuitId": EVIL}


def _evil_driver(field, value=EVIL):
    def apply(responses):
        _results16(responses)[0]["Driver"][field] = value
    return apply


@pytest.mark.parametrize("damage", [
    _evil_race_name, _evil_circuit, _evil_driver("driverId"), _evil_driver("givenName"),
    _evil_driver("familyName"), _evil_driver("familyName", "a\u2028b"),
    _evil_driver("familyName", "a\tb"),
])
def test_control_characters_in_source_text_are_rejected(data_dir, capsys, damage):
    responses = _source()
    damage(responses)

    _assert_fails(data_dir, capsys, "control character in a value", responses)


def test_control_characters_next_season_only_warn_and_never_reach_races_csv(data_dir):
    responses = _source()
    responses["2027/"] = _next_calendar()
    responses["2027/"]["RaceTable"]["Races"][0]["raceName"] = EVIL

    assert _run(data_dir, responses)[0] == 0
    assert b"INJECTED" not in (data_dir / "races.csv").read_bytes()
    assert any("control character" in w for w in _report(data_dir)["season_warnings"])


def _assert_no_injected_command(capsys) -> None:
    out, err = capsys.readouterr()
    assert "INJECTED" in out + err  # still reported, as text
    assert [line for line in (out + err).splitlines()
            if line.lstrip().startswith("::error")] == []


@pytest.fixture()
def unguarded(monkeypatch):
    """Escaping is the second line of defence: test it with the first one off."""
    monkeypatch.setattr(ingest, "_control_character", lambda node: None)


def _evil_name(responses: dict, round_: int) -> dict:
    responses["2026/"]["RaceTable"]["Races"][round_ - 1]["raceName"] = EVIL
    return responses


@pytest.mark.parametrize("round_, drop_results", [(16, False), (17, True)],
                         ids=["calendar-and-fetched-lines", "pending-line"])
def test_ingest_lines_are_escaped(data_dir, capsys, unguarded, round_, drop_results):
    responses = _evil_name(_source(), round_)
    if drop_results:
        del _race(responses, 17)["Results"][:]

    assert _run(data_dir, responses)[0] == 0
    _assert_no_injected_command(capsys)


@pytest.mark.parametrize("keep", [None, 0, "absent"],
                         ids=["stored", "short-list-warning", "not-posted"])
def test_upcoming_qualifying_lines_are_escaped(data_dir, capsys, unguarded, keep):
    responses = _evil_name(_before_singapore(), 17)
    if keep == "absent":
        _without(responses, "2026/17/qualifying/")
    elif keep is not None:
        del _upcoming_entries(responses)[keep:]

    assert _run(data_dir, responses, now=_upcoming_now())[0] == 0
    _assert_no_injected_command(capsys)


def test_kept_status_line_is_escaped(data_dir, capsys, unguarded):
    assert _run(data_dir)[0] == 0
    capsys.readouterr()
    responses = _source()
    _results16(responses)[0]["status"] = EVIL

    assert _run(data_dir, responses, "--refetch", str(SEPANG_ID))[0] == 0
    _assert_no_injected_command(capsys)


def test_problem_lines_are_escaped(data_dir, capsys, unguarded):
    responses = _source()
    _evil_circuit(responses)

    assert _run(data_dir, responses)[0] == 1
    _assert_no_injected_command(capsys)


def test_traceback_lines_are_escaped(data_dir, capsys, monkeypatch):
    def broken(*_args):
        raise ValueError(EVIL)

    monkeypatch.setattr(ingest, "fetch_season", broken)

    assert _run(data_dir)[0] == 1
    _assert_no_injected_command(capsys)


def test_lines_printed_when_the_report_cannot_be_written_are_escaped(
        data_dir, capsys, monkeypatch, unguarded):
    def broken(*_args, **_kwargs):
        raise OSError(EVIL)

    monkeypatch.setattr(ingest, "write_ingest_report", broken)
    responses = _source()
    _evil_circuit(responses)

    assert _run(data_dir, responses)[0] == 1
    _assert_no_injected_command(capsys)


# -- a short upcoming qualifying list is pending, not a failure ------------------------

@pytest.mark.parametrize("keep", [0, sync.MIN_QUALIFYING_ROWS - 1])
def test_short_upcoming_qualifying_is_skipped_and_retried(data_dir, capsys, keep):
    responses = _before_singapore()
    del _upcoming_entries(responses)[keep:]

    code, _ = _run(data_dir, responses, now=_upcoming_now())

    assert code == 0
    assert "::warning title=Upcoming qualifying not ready::" in capsys.readouterr().out
    report = _report(data_dir)
    assert report["committed"] is True and report["upcoming_qualifying"] is None
    assert [p["missing"] for p in report["pending_races"]] == [[f"qualifying ({keep} rows)"]]
    assert _winner(data_dir, SEPANG_ID) == "driver_17"  # backfill kept
    assert SEPANG_ID in set(_csv(data_dir, "races")["raceId"])  # calendar kept
    assert SINGAPORE_ID not in set(_csv(data_dir, "qualifying")["raceId"])

    assert _run(data_dir, _before_singapore(), now=_upcoming_now())[0] == 0
    assert (_csv(data_dir, "qualifying")["raceId"] == SINGAPORE_ID).sum() == 22


# -- positionText, qualifying positions, laps and grid ---------------------------------

@pytest.mark.parametrize("getter, value", [
    (_results16, "banana"), (_results16, ""), (_results16, "0"), (_results16, "4.0"),
    (_driver_standings16, "R"), (_constructor_standings16, "?"),
])
def test_unknown_position_text_is_rejected(data_dir, capsys, getter, value):
    responses = _source()
    getter(responses)[3]["positionText"] = value

    _assert_fails(data_dir, capsys, "unknown positionText", responses)


@pytest.mark.parametrize("table, codes", [
    ("results", ["1", "22", "R", "D", "E", "W", "F", "N"]),
    ("driver_standings", ["1", "-", "D", "E"]),
    ("constructor_standings", ["1", "-", "D", "E"]),
])
def test_known_position_text_codes_are_accepted(table, codes):
    entries = [{"positionText": code} for code in codes]

    assert sync.check_position_text(entries, table, "x") == []


def _all_pole(entries):
    for entry in entries:
        entry["position"] = "1"


def _past_the_end(entries):
    entries[-1]["position"] = "99"


@pytest.mark.parametrize("damage, message", [
    (_all_pole, "qualifying positions repeat"),
    (_past_the_end, "position 99 in a list of 22 rows"),
])
@pytest.mark.parametrize("upcoming", [False, True], ids=["completed", "upcoming"])
def test_implausible_qualifying_positions_are_rejected(
        data_dir, capsys, damage, message, upcoming):
    responses = _before_singapore() if upcoming else _source()
    damage(_upcoming_entries(responses) if upcoming else _qualifying16(responses))

    _assert_fails(data_dir, capsys, message, responses,
                  now=_upcoming_now() if upcoming else NOW)


@pytest.mark.parametrize("field", ["laps", "grid"])
@pytest.mark.parametrize("value", ["5_0", "50.0", " 5", "+5", "5e1"])
def test_laps_and_grid_must_be_plain_digits(data_dir, capsys, field, value):
    responses = _source()
    _results16(responses)[3][field] = value

    _assert_fails(data_dir, capsys, f"{field} value(s) invalid (not plain digits)", responses)


# -- races.csv is never written with a bad raceId --------------------------------------

@pytest.mark.parametrize("damage", [
    lambda raw: BOM + BOM + raw,
    lambda raw: raw.replace(b"raceId,", b'"raceId",', 1),
], ids=["double-bom", "quoted-raceId-header"])
def test_a_calendar_write_that_would_lose_a_race_id_is_refused(data_dir, capsys, damage):
    path = data_dir / "races.csv"
    path.write_bytes(damage(path.read_bytes()))

    _assert_fails(data_dir, capsys, "refusing to write races.csv: non-numeric raceId")


@pytest.mark.parametrize("race_id, message", [
    ("1169", "appear twice"), ("abc", "non-numeric raceId"), ("", "non-numeric raceId"),
])
def test_race_id_check_before_writing(race_id, message):
    with pytest.raises(ValueError, match=message):
        ingest._check_race_ids(f"raceId,year\n1169,2026\n{race_id},2026\n")


def test_editing_a_calendar_with_a_repeated_race_id_is_refused(data_dir):
    path = data_dir / "races.csv"
    path.write_bytes(path.read_bytes() + path.read_bytes().splitlines(keepends=True)[1])

    with pytest.raises(ValueError, match="appear twice"):
        ingest.edit_races_csv(path, [])


# ===========================================================================
# Pre-commit audit: blank source values, the grace length, url, failed seasons
# ===========================================================================

# -- a blank source value is stored as NULL, never as an empty field -----------------

def test_blank_source_values_are_written_as_null(data_dir):
    responses = _source()
    _qualifying16(responses)[0].update({"number": "", "Q1": "", "Q2": "", "Q3": "  "})
    _results16(responses)[0].update({
        "number": "", "Time": {"time": "", "millis": ""},
        "FastestLap": {"rank": "", "lap": "", "Time": {"time": ""}},
    })

    assert _run(data_dir, responses)[0] == 0

    for table, columns in (
        ("qualifying", ["number", "q1", "q2", "q3"]),
        ("results", ["number", "time", "milliseconds", "rank", "fastestLap", "fastestLapTime"]),
    ):
        frame = pd.read_csv(data_dir / f"{table}.csv", dtype=str, keep_default_na=False)
        first = frame[frame["raceId"] == str(SEPANG_ID)].iloc[0]
        assert first[columns].tolist() == [ingest.NA_TOKEN] * len(columns), table
        assert not (frame == "").any().any(), table


def test_every_row_builder_writes_blanks_as_null():
    drivers = ingest.IdReconciler(
        pd.DataFrame({"driverId": [1], "driverRef": ["a"]}), "driverId", "driverRef")
    teams = ingest.IdReconciler(
        pd.DataFrame({"constructorId": [1], "constructorRef": ["t"]}),
        "constructorId", "constructorRef")
    driver = {"driverId": "new", "givenName": "N", "familyName": "N", "code": "", "url": ""}
    team = {"constructorId": "new_team", "name": "T", "nationality": ""}
    standing = {"points": "", "position": "", "positionText": "", "wins": ""}

    rows = [
        *ingest.build_results_rows(
            [{"Driver": driver, "Constructor": team, "positionText": "R", "grid": "",
              "laps": "", "points": ""}], 1, 1, drivers, teams),
        *ingest.build_qualifying_rows(
            [{"Driver": driver, "Constructor": team, "position": ""}], 1, 1, drivers, teams),
        *ingest.build_driver_standings_rows([{"Driver": driver, **standing}], 1, 1, drivers),
        *ingest.build_constructor_standings_rows(
            [{"Constructor": team, **standing}], 1, 1, teams),
        *drivers.new_rows,
        *teams.new_rows,
    ]

    assert len(rows) == 6
    assert [(row, key) for row in rows for key, value in row.items() if value == ""] == []


# -- the grace period is 72 hours ----------------------------------------------------

def _singapore_start() -> datetime:
    calendar = _fixture("calendar_2026")["RaceTable"]["Races"]
    race = next(r for r in calendar if r["round"] == "17")
    return sync.start_time(race["date"], race["time"])


def test_missing_results_are_still_pending_72_hours_after_the_start(data_dir):
    """Literal hours on purpose: a shorter grace period must fail here."""
    responses = _without(_source(), "2026/17/results/")

    code, _ = _run(data_dir, responses, now=_singapore_start() + timedelta(hours=72))

    assert code == 0
    assert [p["raceId"] for p in _report(data_dir)["pending_races"]] == [SINGAPORE_ID]


def test_missing_results_fail_just_after_72_hours(data_dir, capsys):
    """And a longer one must fail here."""
    responses = _without(_source(), "2026/17/results/")

    _assert_fails(data_dir, capsys, "source has no results", responses,
                  now=_singapore_start() + timedelta(hours=72, seconds=1))


# -- the calendar sync never overwrites a stored url ----------------------------------

def test_a_changed_source_url_never_overwrites_the_stored_one(data_dir):
    stored = _csv(data_dir, "races").set_index("raceId").loc[1169, "url"]
    responses = _source()
    responses["2026/"]["RaceTable"]["Races"][0]["url"] = "https://example.invalid/moved"

    assert _run(data_dir, responses)[0] == 0

    assert _csv(data_dir, "races").set_index("raceId").loc[1169, "url"] == stored
    assert not any("url" in change for change in _report(data_dir)["calendar_changes"])


# -- a season whose calendar sync failed is not checked as well ------------------------

def test_a_season_that_failed_calendar_sync_is_not_checked_again(data_dir):
    responses = _source()
    responses["2027/"] = _next_calendar()
    responses["2027/results/"] = {"total": "0", "RaceTable": {"Races": []}}
    assert _run(data_dir, responses)[0] == 0  # a 2027 race is now stored
    responses["2027/"] = None

    code, client = _run(data_dir, responses)

    assert code == 0
    assert "2027/results/" not in client.requested
    warnings = _report(data_dir)["season_warnings"]
    assert len(warnings) == 1 and warnings[0].startswith("calendar sync failed: ")
