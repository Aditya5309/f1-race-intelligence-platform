"""
scripts/ingest_jolpica.py

Backfills recently-completed race weekends from jolpica-f1
(api.jolpi.ca/ergast/f1/) — the actively-maintained, Ergast-schema-compatible
successor to the deprecated Ergast API — into this project's
existing training-side data/ tree: results.csv, qualifying.csv,
driver_standings.csv, constructor_standings.csv, plus drivers.csv/
constructors.csv for any genuinely new entities (rookies, new teams).

Every run first reconciles races.csv with jolpica's calendar, then ingests
races whose scheduled start has passed and that have no results. A race is
identified by (season, date, circuitRef), never by (year, round) alone: a
race added mid-season shifts every later round number. See
src/data/calendar_sync.py for the matching rules and guards.

    python scripts/ingest_jolpica.py                       # all missing completed races
    python scripts/ingest_jolpica.py --dry-run              # fetch + check + report, no write
    python scripts/ingest_jolpica.py --year 2026 --round 7  # one race only
    python scripts/ingest_jolpica.py --refetch 1179         # replace one race's rows
    python scripts/ingest_jolpica.py --accept-reschedule 1190
    python scripts/ingest_jolpica.py --retire 1190          # cancelled race

STORED-DATA CHECK: every run compares each completed race of the synced
seasons with the source: finishing order (positionOrder), positionText, points and laps per
driver, qualifying positions, and both standings. Status text is not compared.
Results and qualifying come from the season-wide endpoints; standings need one
request per round, so a full 2026 season costs about 60 requests (limit: 500
per hour), plus 4 for each race ingested.

FAILURE POLICY: every guard exits non-zero and writes no data file. A past
race whose results, qualifying or standings are not all published is skipped
whole for 72 hours after its start, then fails the run. Errors from the source
(request failures, truncated responses) are reported the same way. Data files
are replaced all together: each is backed up first, and any error while
replacing them restores every original. The previous run's report files are
removed at the start of each run. Once data/ has been read, a new report is
written, with "committed" saying whether data/ changed and "reason" why; if the
report itself cannot be written, the run fails and says so on stderr. Leftover
*.bak or *.tmp files in data/ (a run killed mid-write) are warned about.

NEXT SEASON: each season is synced and checked on its own. For the season after
the current year, a source error or a calendar/data disagreement does not block
or fail the run: it is printed as a GitHub Actions warning naming the step that
failed, added to the job summary, and listed under "season_warnings" in the
report. Any other error fails the run.

--refetch replaces that race's results, qualifying and both standings from
the source and reruns every guard: the recovery path for a disqualification
or a source correction. A points change also alters LATER races' standings,
so repeat the flag for each affected race. In a season that would not
otherwise be synced (an earlier, complete one), only the refetched races are
checked. A stored status is kept only when
position, positionText and laps all match the source (each kept value is
printed and listed under "status_kept"); otherwise the source's coarser status
replaces it.

UPCOMING-RACE QUALIFYING EXTENSION (see `docs/pre_race_materialization.md`
for the full design of the pipeline this feeds): in the default (no
--year/--round) mode, this script ALSO attempts to ingest `qualifying.csv`
rows for the single upcoming race with no result yet, once its qualifying
session has started (resolved via
`src.features.upcoming.next_race`, reused rather than re-implemented
here). A list shorter than the minimum, or empty, is not an error: nothing is
stored for it, the run goes on, a warning is printed, the race is listed under
"pending_races" and the next run looks again. This lands the "grid-penalty proxy" groundwork the pre-race
materialization pipeline relies on: qualifying position is the only
pre-race starting-grid signal this project has ANY sanctioned source for
— jolpica/Ergast's schema exposes `grid` only inside the results
endpoint, which does not exist before the race is run, and jolpica is
this project's sole authoritative live data source, so no second,
independently-sourced grid-penalty feed exists to draw on either. This
extension does not invent one; it only lands the qualifying-position
proxy that gap already requires. **Never fetches or writes results/standings for this
race** — those endpoints have nothing to return before the race is run,
and this project's build_master_dataset.py anchors its entire join on
results.csv, so a qualifying-only row for an as-yet-unrun race is
structurally inert to the historical pipeline (verified: the qualifying
join is LEFT-FROM-results, keyed on (raceId, driverId) — a race with no
results row can never be pulled in). Idempotent: skipped once that race's
qualifying already has rows on file, or once it's been fully ingested as
a completed race (checked against `ingested` from the SAME run, to avoid
double-fetching a race that turns out to have just finished).

OPERATIONAL POLICY for the upcoming-race qualifying extension
(documentation only — no behavior described here is new; this section
makes explicit what was previously only implicit in the idempotency logic
above):

  Expected cadence: this script (via `scripts/refresh_and_freeze.py`,
  which invokes it with no --year/--round, i.e. default mode) runs on
  `.github/workflows/retrain.yml`'s existing weekly schedule — the
  upcoming-qualifying step rides that SAME cadence with zero new
  scheduling. A lighter-weight, more frequent cadence dedicated to just
  this extension was considered and not built — the weekly schedule was
  judged sufficient at this project's current scale. Separately, this
  script is a plain CLI entry point, not gated to CI: `python
  scripts/ingest_jolpica.py` (or the workflow's `workflow_dispatch`
  trigger) can be run manually at any time — "cadence" describes the
  AUTOMATED trigger frequency, not a restriction on when the script may
  run.

  `data_as_of`: NOT implemented by this script — that is the responsibility
  of `POST /predict`'s own provenance block (see
  `app/upcoming_prediction_service.py`), deliberately out of scope here.
  What this script produces that a future `data_as_of` computation can
  draw on: `ingest_report/summary.json`'s `generated_at`
  (UTC, ISO-8601, the moment THIS RUN executed) and the `upcoming_qualifying`
  block recording whether that race's qualifying was fetched THIS run.
  Neither `qualifying.csv` nor any other data/ CSV carries a per-row
  ingestion timestamp — today, "as of" for the upcoming race's qualifying
  can only be approximated as "as of the most recent successful run,"
  never pinned to an individual row. Whether a per-row timestamp is worth
  adding is an open question, not decided here.

  Stale data handling: once a qualifying row exists for the upcoming race,
  this step does not re-validate it. A grid penalty changes the starting
  grid, not the qualifying classification stored here. Once the race has
  been run, its qualifying is replaced along with its results, and later
  runs compare it with the source (see STORED-DATA CHECK).

  Manual refresh policy: --refetch applies only to races with results, so
  there is no flag to re-fetch the upcoming race's qualifying. Running the
  script again does not replace rows already on file before the race.

ID reconciliation: this project's raceId/driverId/
constructorId/circuitId are CSV-dump surrogate keys, NOT what jolpica's
live API returns (it uses string refs like "max_verstappen", matching
Ergast's own driverRef/constructorRef/circuitRef convention). Existing
drivers.csv/constructors.csv already carry these *Ref columns — jolpica
rows reconcile onto them directly. A genuinely new entity (no existing
*Ref match) gets a new numeric ID minted off the current max in that CSV.
raceId has no natural ref at all. The calendar refresh mints one (max + 1)
for a race jolpica adds to a season, so raceId order is NOT chronological
order. An unknown circuitRef fails the run instead of being created.

KNOWN, PERMANENT LIMITATION — read before treating 2025+ ingested rows as
equivalent in detail to older rows: jolpica consolidates
granular DNF reasons ("Engine", "Collision", "Gearbox", etc. — 141 distinct
values in this project's historical status.csv) into a generic "Retired"
bucket from 2025 onward, and it also does not preserve Ergast's historical
"N" (Did Not Start) vs "R" (Retired) positionText distinction — non-
classified rows just use "R". This is NOT a bug in this script and NOT
something the normalization below can recover: the detail is gone at the
source. Ingested rows get positionText/status taken at face value from
jolpica (already Ergast-compatible single-letter codes) and, for
non-classified rows, statusId=31 ("Retired", a generic bucket that already
exists in this project's status.csv — not invented here). This does not
affect `finished`/`result_status` classification (src/data/cleaner.py's
numeric-positionText-first rule already handles classified-but-lapped rows
correctly regardless of jolpica's coarser `status` field) — only the
specific DNF *reason* loses granularity for 2025+ races.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import unicodedata
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from src.data import calendar_sync as sync
from src.features.upcoming import UpcomingRace, next_race

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = _PROJECT_ROOT / "data"
#: Weekly-run inspection artifact (Part 2, retrain visibility gap): a
#: structured summary + the exact new rows this run fetched, written
#: regardless of --dry-run and regardless of whether the calling workflow
#: goes on to promote anything — this is "what did ingestion actually do",
#: entirely separate from any later step's outcome. NOT under artifacts/
#: (that tree is the committed-runtime-artifact convention) —
#: this is an ephemeral, gitignored, per-run diagnostic meant to be
#: `actions/upload-artifact`-ed from CI, not committed.
DEFAULT_REPORT_DIRNAME = "ingest_report"

JOLPICA_BASE_URL = "https://api.jolpi.ca/ergast/f1"
USER_AGENT = "f1-race-winner-prediction/1.0 (weekly retrain ingestion; github.com)"
REQUEST_DELAY_SECONDS = 2.0
PAGE_SIZE = 100  # jolpica's maximum
REQUEST_TIMEOUT_SECONDS = 30
MAX_RETRIES = 4
RETRY_BACKOFF_SECONDS = 5.0

#: jolpica's generic non-classified-finish bucket. Already exists in this
#: project's status.csv (statusId=31, "Retired") — not invented here. See
#: the module docstring's "KNOWN, PERMANENT LIMITATION" section.
GENERIC_RETIRED_STATUS_ID = 31
#: statusId used for every classified (numeric positionText) row. Loses the
#: historical "+N Laps" granularity Ergast's own statusId sometimes carried
#: for lapped-but-classified cars — inert for src/data/cleaner.py's own
#: classification (numeric positionText already wins there, unconditionally
#: on statusId), so this is a display-only simplification, not a modeling one.
GENERIC_FINISHED_STATUS_ID = 1

NA_TOKEN = "\\N"  # this project's CSVs use the Ergast MySQL-dump NULL convention


# ---------------------------------------------------------------------------
# Output: anything that can carry source text goes through _one_line()
# ---------------------------------------------------------------------------

def _one_line(text: str) -> str:
    """`text` as one log line that a runner cannot read as a workflow command:
    the encoding GitHub Actions itself uses for a command's data."""
    return text.replace("%", "%25").replace("\r", "%0D").replace("\n", "%0A")


def _say(text: str, *, error: bool = False) -> None:
    print(_one_line(text), file=sys.stderr if error else sys.stdout)


def _say_traceback() -> None:
    """The current traceback, indented behind a marker so that no line of an
    exception message can start a command."""
    for line in traceback.format_exc().splitlines():
        _say(f"  | {line}", error=True)


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------

class SourceError(RuntimeError):
    """The source could not be read: request failure, or a truncated or
    unreadable response."""


#: What reading an unexpected response shape raises.
_UNREADABLE = (ValueError, KeyError, TypeError)

def _get_with_retry(client: httpx.Client, url: str) -> dict:
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.get(url)
            if response.status_code == 200:
                return response.json()
            last_exc = httpx.HTTPStatusError(
                f"{response.status_code} {response.reason_phrase}",
                request=response.request, response=response,
            )
        except httpx.HTTPError as exc:
            last_exc = exc
        time.sleep(RETRY_BACKOFF_SECONDS * (attempt + 1))
    raise SourceError(f"jolpica-f1 request failed after {MAX_RETRIES} attempts: {url}") from last_exc


def _control_character(node: object) -> str | None:
    """The first string anywhere in a response that holds a control character
    or line separator, or None. Such a value could split a CSV row or forge a
    log line, and no name or ref legitimately contains one."""
    if isinstance(node, str):
        return node if any(unicodedata.category(c) in ("Cc", "Zl", "Zp") for c in node) else None
    children = node.values() if isinstance(node, dict) else node if isinstance(node, list) else ()
    return next((bad for child in children
                 if (bad := _control_character(child)) is not None), None)


def _fetch(client: httpx.Client, path: str, offset: int = 0) -> dict:
    url = f"{JOLPICA_BASE_URL}/{path}?format=json&limit={PAGE_SIZE}"
    try:
        mrdata = _get_with_retry(client, f"{url}&offset={offset}" if offset else url)["MRData"]
    except _UNREADABLE as exc:
        raise SourceError(f"unreadable response from {url}: {type(exc).__name__}: {exc}") from exc
    if (bad := _control_character(mrdata)) is not None:
        raise SourceError(f"control character in a value from {url}: {bad!r}")
    time.sleep(REQUEST_DELAY_SECONDS)  # unauthenticated: 4 req/s, 500 req/hour
    return mrdata


class _CountingClient:
    """Counts every request sent, retries included, against the hourly limit."""

    def __init__(self, client):
        self._client = client
        self.requests = 0

    def get(self, url: str):
        self.requests += 1
        return self._client.get(url)


def fetch_calendar(client: httpx.Client, year: int) -> list[sync.SourceRace]:
    mrdata = _fetch(client, f"{year}/")
    try:
        return sync.parse_calendar(mrdata)
    except _UNREADABLE as exc:
        raise SourceError(f"{year} calendar: {type(exc).__name__}: {exc}") from exc


def fetch_season(client: httpx.Client, year: int, endpoint: str, key: str) -> dict[int, list]:
    """{round: entries} from a season-wide endpoint, all pages. A page can end
    mid-race, so a round's entries are joined across pages."""
    rounds: dict[int, list] = {}
    offset = 0
    try:
        while True:
            mrdata = _fetch(client, f"{year}/{endpoint}/", offset)
            page = 0
            for race in mrdata["RaceTable"]["Races"]:
                rounds.setdefault(int(race["round"]), []).extend(race[key])
                page += len(race[key])
            offset += PAGE_SIZE
            if offset >= int(mrdata.get("total", page)):
                break
        received = sum(len(entries) for entries in rounds.values())
        expected = int(mrdata.get("total", received))
    except _UNREADABLE as exc:
        raise SourceError(f"{year} {endpoint}: {type(exc).__name__}: {exc}") from exc
    if received != expected:
        raise SourceError(f"{year} {endpoint}: received {received} of {expected} rows")
    return rounds


def fetch_results(client: httpx.Client, year: int, round_: int) -> dict | None:
    """The source's race object (with its own date, circuit and "Results")."""
    races = _fetch(client, f"{year}/{round_}/results/")["RaceTable"]["Races"]
    return races[0] if races else None


def fetch_qualifying(client: httpx.Client, year: int, round_: int) -> dict | None:
    """The source's race object (with its own date, circuit and "QualifyingResults")."""
    races = _fetch(client, f"{year}/{round_}/qualifying/")["RaceTable"]["Races"]
    return races[0] if races else None


def fetch_driver_standings(client: httpx.Client, year: int, round_: int) -> dict | None:
    """The source's standings list (with its own season/round)."""
    lists = _fetch(client, f"{year}/{round_}/driverStandings/")["StandingsTable"]["StandingsLists"]
    return lists[0] if lists else None


def fetch_constructor_standings(client: httpx.Client, year: int, round_: int) -> dict | None:
    lists = _fetch(
        client, f"{year}/{round_}/constructorStandings/"
    )["StandingsTable"]["StandingsLists"]
    return lists[0] if lists else None


# ---------------------------------------------------------------------------
# ID reconciliation (see module docstring)
# ---------------------------------------------------------------------------

class IdReconciler:
    """Resolves a jolpica *Ref slug to this project's numeric surrogate key,
    minting a new one (max existing + 1) for a genuinely new entity."""

    def __init__(self, df: pd.DataFrame, id_col: str, ref_col: str):
        self.df = df
        self.id_col = id_col
        self.ref_col = ref_col
        self._ref_to_id: dict[str, int] = dict(zip(df[ref_col], df[id_col], strict=True))
        self._next_id = int(df[id_col].max()) + 1
        self.new_rows: list[dict] = []

    def resolve(self, ref: str, new_row_fields: dict) -> int:
        if ref in self._ref_to_id:
            return self._ref_to_id[ref]
        new_id = self._next_id
        self._next_id += 1
        self._ref_to_id[ref] = new_id
        self.new_rows.append(_nulls({self.id_col: new_id, self.ref_col: ref, **new_row_fields}))
        return new_id


def _nulls(row: dict) -> dict:
    """`row` with every blank string replaced by NA_TOKEN: the source sends ""
    for a value it does not have (a Q2 time, say) as well as omitting the key."""
    return {k: NA_TOKEN if isinstance(v, str) and not v.strip() else v for k, v in row.items()}


def _driver_new_row(d: dict) -> dict:
    return {
        "number": d.get("permanentNumber", NA_TOKEN),
        "code": d.get("code", NA_TOKEN),
        "forename": d["givenName"],
        "surname": d["familyName"],
        "dob": d.get("dateOfBirth", NA_TOKEN),
        "nationality": d.get("nationality", NA_TOKEN),
        "url": d.get("url", NA_TOKEN),
    }


def _constructor_new_row(c: dict) -> dict:
    return {
        "name": c["name"],
        "nationality": c.get("nationality", NA_TOKEN),
        "url": c.get("url", NA_TOKEN),
    }


# ---------------------------------------------------------------------------
# positionText/status normalization (see the module docstring's KNOWN LIMITATION note)
# ---------------------------------------------------------------------------

def normalize_finish(position_text: str) -> tuple[str | float, str, int]:
    """(position, positionText, statusId) for one jolpica result row.

    jolpica already uses Ergast-compatible single-letter non-finish codes
    (verified directly against the live API: "R" for every non-classified
    row) — no code TRANSLATION happens here, only picking a representative
    statusId, since jolpica's own `status` field ("Finished"/"Lapped"/
    "Retired"/...) is coarser than this project's historical statusId
    taxonomy and must not be blindly re-mapped onto it (see the module
    docstring's permanent-limitation note).
    """
    if position_text.isdigit():
        return position_text, position_text, GENERIC_FINISHED_STATUS_ID
    return NA_TOKEN, position_text, GENERIC_RETIRED_STATUS_ID


# ---------------------------------------------------------------------------
# Per-race ingestion
# ---------------------------------------------------------------------------

def missing_completed_races(races: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """races.csv rows with zero results.csv rows — races that have happened
    since the last ingestion (or simply haven't been backfilled yet)."""
    has_results = set(results["raceId"].unique())
    return races[~races["raceId"].isin(has_results)].sort_values(["year", "round"])


def resolve_upcoming_qualifying_target(
    races: pd.DataFrame,
    results: pd.DataFrame,
    qualifying: pd.DataFrame,
    *,
    already_ingested_race_ids: set[int] | None = None,
) -> UpcomingRace | None:
    """The single upcoming race (materialization horizon=1 — only the
    earliest unplayed race — via `src.features.upcoming.next_race`) whose
    qualifying is worth attempting
    to fetch this run — or `None` if there is nothing to do.

    `None` cases, all equally "nothing new to fetch":
      - there is no upcoming race at all (every scheduled race has results);
      - that race's qualifying is already on file (idempotent — a prior run
        already landed it);
      - that race was ALSO just fully ingested as a completed race earlier
        in THIS SAME run (`already_ingested_race_ids`, populated from this
        run's own `ingested` list) — its qualifying was already fetched
        there; re-fetching here would duplicate rows.
    """
    race = next_race(races, results)
    if race is None:
        return None
    if already_ingested_race_ids and race.race_id in already_ingested_race_ids:
        return None
    if race.race_id in set(qualifying["raceId"].unique()):
        return None
    return race


def build_results_rows(
    raw_results: list[dict], race_id: int, next_result_id: int,
    drivers: IdReconciler, constructors: IdReconciler,
) -> list[dict]:
    rows = []
    for order, r in enumerate(raw_results, start=1):  # jolpica returns finish order already
        driver_id = drivers.resolve(r["Driver"]["driverId"], _driver_new_row(r["Driver"]))
        constructor_id = constructors.resolve(
            r["Constructor"]["constructorId"], _constructor_new_row(r["Constructor"])
        )
        position, position_text, status_id = normalize_finish(r["positionText"])
        time_block = r.get("Time", {})
        fastest = r.get("FastestLap", {})
        fastest_time = fastest.get("Time", {})
        rows.append(_nulls({
            "resultId": next_result_id + len(rows),
            "raceId": race_id,
            "driverId": driver_id,
            "constructorId": constructor_id,
            "number": r.get("number", NA_TOKEN),
            "grid": r.get("grid", NA_TOKEN),
            "position": position,
            "positionText": position_text,
            "positionOrder": order,
            "points": r.get("points", "0"),
            "laps": r.get("laps", NA_TOKEN),
            "time": time_block.get("time", NA_TOKEN),
            "milliseconds": time_block.get("millis", NA_TOKEN),
            "fastestLap": fastest.get("lap", NA_TOKEN),
            "rank": fastest.get("rank", NA_TOKEN),
            "fastestLapTime": fastest_time.get("time", NA_TOKEN),
            "fastestLapSpeed": NA_TOKEN,  # jolpica does not provide AverageSpeed
            "statusId": status_id,
        }))
    return rows


def build_qualifying_rows(
    raw_qualifying: list[dict], race_id: int, next_qualify_id: int,
    drivers: IdReconciler, constructors: IdReconciler,
) -> list[dict]:
    rows = []
    for q in raw_qualifying:
        driver_id = drivers.resolve(q["Driver"]["driverId"], _driver_new_row(q["Driver"]))
        constructor_id = constructors.resolve(
            q["Constructor"]["constructorId"], _constructor_new_row(q["Constructor"])
        )
        rows.append(_nulls({
            "qualifyId": next_qualify_id + len(rows),
            "raceId": race_id,
            "driverId": driver_id,
            "constructorId": constructor_id,
            "number": q.get("number", NA_TOKEN),
            "position": q["position"],
            "q1": q.get("Q1", NA_TOKEN),
            "q2": q.get("Q2", NA_TOKEN),
            "q3": q.get("Q3", NA_TOKEN),
        }))
    return rows


def build_driver_standings_rows(
    raw_standings: list[dict], race_id: int, next_id: int, drivers: IdReconciler,
) -> list[dict]:
    rows = []
    for s in raw_standings:
        driver_id = drivers.resolve(s["Driver"]["driverId"], _driver_new_row(s["Driver"]))
        rows.append(_nulls({
            "driverStandingsId": next_id + len(rows),
            "raceId": race_id,
            "driverId": driver_id,
            "points": s["points"],
            # An unranked entry has positionText "-" and no position.
            "position": s.get("position", NA_TOKEN),
            "positionText": s["positionText"],
            "wins": s["wins"],
        }))
    return rows


def build_constructor_standings_rows(
    raw_standings: list[dict], race_id: int, next_id: int, constructors: IdReconciler,
) -> list[dict]:
    rows = []
    for s in raw_standings:
        constructor_id = constructors.resolve(
            s["Constructor"]["constructorId"], _constructor_new_row(s["Constructor"])
        )
        rows.append(_nulls({
            "constructorStandingsId": next_id + len(rows),
            "raceId": race_id,
            "constructorId": constructor_id,
            "points": s["points"],
            # An unranked entry has positionText "-" and no position.
            "position": s.get("position", NA_TOKEN),
            "positionText": s["positionText"],
            "wins": s["wins"],
        }))
    return rows


# ---------------------------------------------------------------------------
# CSV editing: untouched lines stay byte for byte
# ---------------------------------------------------------------------------

_CSV_TOKEN = re.compile(r'"(?:[^"]|"")*"|[^,]*')
#: races.csv columns the Ergast dump writes quoted.
_QUOTED_RACE_COLUMNS = {"name", "date", "time", "url"}
_TABLES = ("results", "qualifying", "driver_standings", "constructor_standings")


def _tokens(line: str) -> list[str]:
    """Split one CSV line into raw tokens, keeping their quoting."""
    out, pos = [], 0
    while True:
        match = _CSV_TOKEN.match(line, pos)
        out.append(match.group())
        pos = match.end()
        if pos >= len(line):
            return out
        pos += 1  # the comma


def _read_lines(path: Path) -> list[str]:
    """Lines WITH their own endings: these files mix LF (the original dump) and
    CRLF (rows appended by earlier runs on Windows). A UTF-8 byte-order mark
    (a hand edit in Notepad or Excel adds one) is dropped, so it can neither
    become part of the first column's name nor survive into the rewritten
    file: every reader of these CSVs then sees the same header."""
    return path.read_bytes().decode("utf-8-sig").splitlines(keepends=True)


def _split_ending(line: str) -> tuple[str, str]:
    body = line.rstrip("\r\n")
    return body, line[len(body):]


def _append_ending(lines: list[str]) -> str:
    """The header's line ending, used for new rows. Terminates the last line."""
    eol = _split_ending(lines[0])[1] or "\n"
    if not _split_ending(lines[-1])[1]:
        lines[-1] += eol
    return eol


def _format_race_value(column: str, value: object) -> str:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return NA_TOKEN
    if column in _QUOTED_RACE_COLUMNS:
        return '"' + str(value).replace('"', '""') + '"'
    return str(value)


def edit_races_csv(path: Path, plans: list[sync.CalendarPlan]) -> str:
    """races.csv text with every plan's updates, inserts and removals applied."""
    lines = _read_lines(path)
    eol = _append_ending(lines)
    columns = _split_ending(lines[0])[0].split(",")
    updates = {k: v for plan in plans for k, v in plan.updates.items()}
    retired = {i for plan in plans for i in plan.retired}
    out = [lines[0]]
    for line in lines[1:]:
        body, ending = _split_ending(line)
        race_id = int(body.split(",", 1)[0])
        if race_id in retired:
            continue
        if race_id in updates:
            tokens = _tokens(body)
            for column, value in updates[race_id].items():
                tokens[columns.index(column)] = _format_race_value(column, value)
            line = ",".join(tokens) + ending
        out.append(line)
    for plan in plans:
        for row in plan.inserts:
            out.append(",".join(_format_race_value(c, row.get(c)) for c in columns) + eol)
    text = "".join(out)
    _check_race_ids(text)
    return text


def _check_race_ids(text: str) -> None:
    """Raise unless the races.csv about to be written, parsed as its readers
    parse it, has a whole-number raceId on every row and none twice."""
    ids = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)["raceId"]
    bad = ids[~ids.str.fullmatch("[0-9]+")]
    if not bad.empty:
        raise ValueError(f"refusing to write races.csv: non-numeric raceId {bad.iloc[0]!r}")
    if ids.astype(int).duplicated().any():
        repeated = sorted(set(ids[ids.astype(int).duplicated()]))
        raise ValueError(f"refusing to write races.csv: raceId(s) {repeated} appear twice")


def edit_table_csv(path: Path, new_rows: list[dict], drop_race_ids: set[int]) -> str:
    """The file's text without `drop_race_ids`' rows, with `new_rows` appended."""
    lines = _read_lines(path)
    eol = _append_ending(lines)
    columns = _split_ending(lines[0])[0].split(",")
    if drop_race_ids:
        at = columns.index("raceId")
        lines = lines[:1] + [
            line for line in lines[1:]
            if int(_tokens(_split_ending(line)[0])[at]) not in drop_race_ids
        ]
    text = "".join(lines)
    if new_rows:
        text += pd.DataFrame(new_rows)[columns].to_csv(
            header=False, index=False, na_rep=NA_TOKEN, lineterminator=eol)
    return text


class RollbackError(RuntimeError):
    """A write failed and at least one original could not be restored.
    `original` is the error to re-raise: an interrupt if one arrived during
    the write or the restore, otherwise the write error."""

    def __init__(self, message: str, original: BaseException):
        super().__init__(message)
        self.original = original


def _sibling(path: Path, suffix: str, data: bytes, created: list[Path]) -> Path:
    """A new, uniquely named file next to `path`, with `path`'s permissions."""
    handle, name = tempfile.mkstemp(prefix=f"{path.name}.", suffix=suffix, dir=path.parent)
    copy = Path(name)
    created.append(copy)
    with os.fdopen(handle, "wb") as out:
        out.write(data)
    shutil.copymode(path, copy)
    return copy


def _restore(backups: dict[Path, Path]) -> tuple[list[Path], list[BaseException]]:
    """Put back every file that differs from its backup. Every file is
    attempted whatever goes wrong (an interrupt included, which is recorded and
    returned, not raised). Returns (files not restored, interrupts)."""
    failed: list[Path] = []
    interrupts: list[BaseException] = []
    for path, backup in backups.items():
        try:
            if path.read_bytes() != backup.read_bytes():
                os.replace(backup, path)
        except BaseException as exc:  # noqa: BLE001 - nothing may stop the other restores
            failed.append(path)
            if not isinstance(exc, Exception):
                interrupts.append(exc)
    return failed, interrupts


def write_files(contents: dict[Path, str]) -> None:
    """Replace all the (existing) files or none: back each up, stage the new
    text, then swap. Any error restores the originals and is re-raised. If any
    original cannot be restored, every backup is kept and RollbackError is
    raised."""
    created: list[Path] = []
    backups: dict[Path, Path] = {}
    staged: dict[Path, Path] = {}
    keep: set[Path] = set()
    try:
        for path, text in contents.items():
            backups[path] = _sibling(path, ".bak", path.read_bytes(), created)
            staged[path] = _sibling(path, ".tmp", text.encode("utf-8"), created)
        try:
            for path, tmp in staged.items():
                os.replace(tmp, path)
        except BaseException as exc:
            failed, interrupts = _restore(backups)
            if failed:
                keep = set(backups.values())
                raise RollbackError(
                    f"{exc!r}. Could not restore {', '.join(p.name for p in failed)}; the "
                    f"originals are in {', '.join(str(backups[p]) for p in failed)}",
                    interrupts[0] if interrupts else exc) from exc
            if interrupts:
                raise interrupts[0] from exc
            raise
    finally:
        for leftover in created:
            if leftover not in keep:
                try:
                    leftover.unlink(missing_ok=True)
                except OSError as exc:
                    print(f"Could not delete {leftover}: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# Ingestion run
# ---------------------------------------------------------------------------

class _Run:
    """One run's in-memory state. Nothing touches data/ until every guard has passed."""

    def __init__(self, data_dir: Path, now: datetime):
        self.data_dir = data_dir
        self.now = now

        def read(name: str) -> pd.DataFrame:
            return pd.read_csv(data_dir / f"{name}.csv", na_values=[NA_TOKEN],
                               encoding="utf-8-sig")

        self.races = read("races")
        self.circuits = read("circuits")
        self.tables = {name: read(name) for name in _TABLES}
        self.drivers = IdReconciler(read("drivers"), "driverId", "driverRef")
        self.constructors = IdReconciler(read("constructors"), "constructorId", "constructorRef")
        id_columns = ("resultId", "qualifyId", "driverStandingsId", "constructorStandingsId")
        self.next_id = {
            name: int(self.tables[name][col].max()) + 1
            for name, col in zip(_TABLES, id_columns)
        }
        self.new_rows: dict[str, list[dict]] = {name: [] for name in _TABLES}
        self.dropped: dict[str, set[int]] = {name: set() for name in _TABLES}
        self.plans: list[sync.CalendarPlan] = []
        self.calendar_changes: list[str] = []
        self.problems: list[str] = []
        self.ingested: list[dict] = []
        self.skipped: list[dict] = []
        self.pending: list[dict] = []
        self.upcoming: dict | None = None
        self.seasons: list[int] = []
        #: next-season problems: reported, never blocking
        self.season_warnings: list[str] = []
        self.failed_seasons: set[int] = set()
        #: seasons checked in full; others (added by --refetch) are not
        self.synced: set[int] = set()
        self.refetched: set[int] = set()
        self.status_kept: list[dict] = []
        status_csv = data_dir / "status.csv"
        self.status_names: dict[int, str] = {}
        if status_csv.exists():
            statuses = pd.read_csv(status_csv, encoding="utf-8-sig")
            self.status_names = dict(zip(statuses["statusId"], statuses["status"]))
        #: standings already fetched this run, reused by check_seasons()
        self.standings: dict[tuple[str, int, int], dict] = {}

    # -- calendar ----------------------------------------------------------

    def refresh_calendar(self, client, extra_seasons: set[int],
                         accept_reschedule: set[int], retire: set[int]) -> None:
        results = self.tables["results"]
        self.synced = set(sync.synced_seasons(self.races, results, self.now))
        self.seasons = sorted(self.synced | extra_seasons)
        referenced = {int(i) for t in self.tables.values() for i in t["raceId"].unique()}
        with_results = {int(i) for i in results["raceId"].unique()}
        for season in self.seasons:
            try:
                source = fetch_calendar(client, season)
                plan = sync.reconcile_season(
                    self.races, self.circuits, source, season,
                    referenced_race_ids=referenced, result_race_ids=with_results,
                    accept_reschedule=accept_reschedule, retire=retire,
                )
            except SourceError as exc:
                if not self._is_next(season):
                    raise
                self._season_failed(season, "calendar sync", [f"{season}: {exc}"])
                continue
            if plan.problems:
                if self._is_next(season):
                    self._season_failed(season, "calendar sync", plan.problems)
                else:
                    self.problems += plan.problems
                continue
            if not plan.changed:
                continue
            self.races = plan.races
            self.plans.append(plan)
            self.calendar_changes += [
                f"insert raceId {r['raceId']}: {r['year']} round {r['round']} {r['name']} "
                f"({r['date']})" for r in plan.inserts]
            self.calendar_changes += [
                f"update raceId {i}: {changes}" for i, changes in plan.updates.items()]
            self.calendar_changes += [f"retire raceId {i}" for i in sorted(plan.retired)]
        unused = (accept_reschedule - {i for p in self.plans for i in p.updates}) | (
            retire - {i for p in self.plans for i in p.retired})
        # A flag aimed at a season that failed is covered by its warnings.
        unused -= set(self.races.loc[self.races["year"].isin(self.failed_seasons), "raceId"])
        if unused and not self.problems:
            self.problems.append(
                f"--accept-reschedule/--retire given for raceId(s) {sorted(unused)} "
                "but the calendar does not call for it")

    def _is_next(self, season: int) -> bool:
        return season > self.now.year

    def _season_failed(self, season: int, step: str, messages: list[str]) -> None:
        self.failed_seasons.add(season)
        self.season_warnings += [f"{step} failed: {message}" for message in messages]

    # -- one race ------------------------------------------------------------

    def _race(self, race_id: int):
        match = self.races[self.races["raceId"] == race_id]
        return None if match.empty else next(match.itertuples())

    def _start(self, race) -> datetime:
        return sync.start_time(race.date, getattr(race, "time", None))

    def _circuit_ref(self, circuit_id: int) -> str:
        refs = dict(zip(self.circuits["circuitId"], self.circuits["circuitRef"]))
        return refs[circuit_id]

    def _add(self, table: str, rows: list[dict]) -> None:
        self.new_rows[table] += rows
        self.next_id[table] += len(rows)
        if rows:
            self.tables[table] = pd.concat(
                [self.tables[table], pd.DataFrame(rows)], ignore_index=True)

    def _drop(self, table: str, race_id: int) -> None:
        self.new_rows[table] = [r for r in self.new_rows[table] if r["raceId"] != race_id]
        frame = self.tables[table]
        if (frame["raceId"] == race_id).any():
            self.dropped[table].add(race_id)
            self.tables[table] = frame[frame["raceId"] != race_id]

    def ingest_race(self, client, race, *, refetch: bool = False) -> None:
        """Fetch, check and stage one completed race. All four endpoints or nothing."""
        year, round_, race_id = int(race.year), int(race.round), int(race.raceId)
        what = f"{year} round {round_} ({race.name})"
        entry = {"year": year, "round": round_, "name": race.name, "raceId": race_id}
        results = fetch_results(client, year, round_)
        quali = fetch_qualifying(client, year, round_) if results else None
        drivers_list = fetch_driver_standings(client, year, round_) if results else None
        teams_list = fetch_constructor_standings(client, year, round_) if results else None
        payloads = (
            ("results", results, "Results", sync.MIN_RESULT_ROWS),
            ("qualifying", quali, "QualifyingResults", sync.MIN_QUALIFYING_ROWS),
            ("driver standings", drivers_list, "DriverStandings",
             sync.MIN_DRIVER_STANDINGS_ROWS),
            ("constructor standings", teams_list, "ConstructorStandings",
             sync.MIN_CONSTRUCTOR_STANDINGS_ROWS),
        )
        missing = [name for name, payload, _, _ in payloads if not payload]
        # A payload that is there but short (results still being published, or
        # an empty list) is just as unfinished as an absent one.
        partial = [f"{name} ({len(payload[key])} rows)"
                   for name, payload, key, minimum in payloads
                   if payload and len(payload[key]) < minimum]
        in_grace = not refetch and self.now - self._start(race) <= sync.GRACE_PERIOD
        if missing or (partial and in_grace):
            if in_grace:
                self.pending.append({**entry, "missing": missing + partial})
                self.skipped.append(entry)
            else:
                self.problems.append(f"{what}: source has no {', '.join(missing)}")
            return

        ref = self._circuit_ref(race.circuitId)
        problems = []
        for label, payload in (("results", results), ("qualifying", quali)):
            problems += sync.check_response_identity(
                payload, year, round_, race.date, ref, f"{what} {label}")
        for label, payload in (("driver", drivers_list), ("constructor", teams_list)):
            if (int(payload["season"]), int(payload["round"])) != (year, round_):
                problems.append(
                    f"{what} {label} standings: source returned "
                    f"{payload['season']} round {payload['round']}")
        problems += sync.check_results(results["Results"], what)
        problems += sync.check_qualifying(quali["QualifyingResults"], f"{what} qualifying")
        problems += sync.check_standings(
            drivers_list["DriverStandings"], "driver_standings", f"{what} driver standings")
        problems += sync.check_standings(
            teams_list["ConstructorStandings"], "constructor_standings",
            f"{what} constructor standings")
        if problems:
            self.problems += problems
            return

        self.standings[("driver_standings", year, round_)] = drivers_list
        self.standings[("constructor_standings", year, round_)] = teams_list

        stored = self.tables["results"]
        stored = stored[stored["raceId"] == race_id]

        # Replace, never append: qualifying may already be on file from the
        # upcoming-race step, and --refetch replaces all four tables.
        for table in _TABLES:
            self._drop(table, race_id)
        result_rows = build_results_rows(
            results["Results"], race_id, self.next_id["results"],
            self.drivers, self.constructors)
        self._keep_statuses(stored, result_rows, results["Results"], race_id)
        quali_rows = build_qualifying_rows(
            quali["QualifyingResults"], race_id, self.next_id["qualifying"],
            self.drivers, self.constructors)
        ds_rows = build_driver_standings_rows(
            drivers_list["DriverStandings"], race_id, self.next_id["driver_standings"],
            self.drivers)
        cs_rows = build_constructor_standings_rows(
            teams_list["ConstructorStandings"], race_id,
            self.next_id["constructor_standings"], self.constructors)
        self._add("results", result_rows)
        self._add("qualifying", quali_rows)
        self._add("driver_standings", ds_rows)
        self._add("constructor_standings", cs_rows)
        self.ingested.append({
            **entry, "refetch": refetch,
            "n_results": len(result_rows), "n_qualifying": len(quali_rows),
            "n_driver_standings": len(ds_rows), "n_constructor_standings": len(cs_rows),
        })
        _say(f"Fetched {what}: {len(result_rows)} results, {len(quali_rows)} qualifying, "
             f"{len(ds_rows)} driver standings, {len(cs_rows)} constructor standings")

    def _keep_statuses(self, stored: pd.DataFrame, rows: list[dict],
                       entries: list[dict], race_id: int) -> None:
        """Apply the refetch status rule to freshly built results rows and log it."""
        if stored.empty:
            return
        kept = sync.kept_statuses(stored, rows, entries)
        for row, entry in zip(rows, entries, strict=True):
            status_id = kept.get(row["driverId"])
            if status_id is None:
                continue
            row["statusId"] = status_id
            record = {
                "raceId": race_id, "driver": entry["Driver"]["driverId"],
                "statusId": status_id, "status": self.status_names.get(status_id),
                "source_status": entry.get("status"),
            }
            self.status_kept.append(record)
            _say(f"Kept status: raceId {race_id} {record['driver']}: statusId {status_id} "
                 f"({record['status']}); source says {record['source_status']}")
        print(f"raceId {race_id}: kept {len(kept)} stored status value(s), "
              f"{len(rows) - len(kept)} taken from the source")

    # -- upcoming race ---------------------------------------------------------

    def ingest_upcoming_qualifying(self, client) -> None:
        """Qualifying only, for the next race, once its qualifying has started."""
        target = resolve_upcoming_qualifying_target(
            self.races, self.tables["results"], self.tables["qualifying"],
            already_ingested_race_ids={r["raceId"] for r in self.ingested},
        )
        if target is None:
            return
        race = self._race(target.race_id)
        if self._start(race) <= self.now:
            return  # already run: ingested whole or not at all
        quali_date = getattr(race, "quali_date", None)
        if isinstance(quali_date, str):
            quali_start = sync.start_time(quali_date, getattr(race, "quali_time", None))
        else:
            quali_start = self._start(race) - timedelta(days=1)
        if quali_start > self.now:
            return
        what = f"{target.year} round {target.round} ({target.name}) qualifying"
        payload = fetch_qualifying(client, target.year, target.round)
        if not payload:
            _say(f"Upcoming race ({what}) not posted yet — nothing to ingest.")
            return
        problems = sync.check_response_identity(
            payload, target.year, target.round, target.date,
            self._circuit_ref(target.circuit_id), what)
        entries = payload["QualifyingResults"]
        if not problems and len(entries) < sync.MIN_QUALIFYING_ROWS:
            # Still being published. The race has not started, so the grace
            # period is still open: store nothing and look again next run.
            entry = {"year": target.year, "round": target.round, "name": target.name,
                     "raceId": target.race_id}
            self.pending.append({**entry, "missing": [f"qualifying ({len(entries)} rows)"]})
            self.skipped.append(entry)
            print("::warning title=Upcoming qualifying not ready::" + _one_line(
                f"{what}: {len(entries)} rows, expected at least {sync.MIN_QUALIFYING_ROWS}; "
                "nothing stored for it, will retry next run"))
            return
        problems += sync.check_qualifying(entries, what)
        if problems:
            self.problems += problems
            return
        rows = build_qualifying_rows(
            entries, target.race_id, self.next_id["qualifying"],
            self.drivers, self.constructors)
        self._add("qualifying", rows)
        self.upcoming = {
            "year": target.year, "round": target.round, "name": target.name,
            "raceId": target.race_id, "n_qualifying_rows": len(rows),
        }
        _say(f"Upcoming race {what}: {len(rows)} rows")

    # -- whole-season check, then write ------------------------------------

    def check_seasons(self, client) -> None:
        """Compare stored races with the source, one season at a time: all of a
        synced season, only the refetched races of any other."""
        for season in self.seasons:
            if season in self.failed_seasons or not (self.races["year"] == season).any():
                continue
            try:
                problems = self._check_season(client, season)
            except SourceError as exc:
                if not self._is_next(season):
                    raise
                problems = [f"{season}: {exc}"]
            if self._is_next(season):
                if problems:
                    self._season_failed(season, "stored-data check", problems)
            else:
                self.problems += problems

    def _check_season(self, client, season: int) -> list[str]:
        problems = []
        calendar = self.races[self.races["year"] == season]
        if season not in self.synced:
            calendar = calendar[calendar["raceId"].isin(self.refetched)]
        results = fetch_season(client, season, "results", "Results")
        for round_ in results:
            match = calendar[calendar["round"] == round_]
            if not match.empty and self._start(next(match.itertuples())) > self.now:
                problems.append(
                    f"{season} round {round_}: source has results for a race that has not "
                    "started")
        stored = set(self.tables["results"]["raceId"])
        done = sorted(int(r) for r in calendar.loc[calendar["raceId"].isin(stored), "round"])
        if not done:
            return problems
        quali = fetch_season(client, season, "qualifying", "QualifyingResults")
        source = {
            (season, round_): {
                "results": results.get(round_, []),
                "qualifying": quali.get(round_, []),
                "driver_standings": self._standings(
                    client, "driver_standings", fetch_driver_standings,
                    "DriverStandings", season, round_),
                "constructor_standings": self._standings(
                    client, "constructor_standings", fetch_constructor_standings,
                    "ConstructorStandings", season, round_),
            }
            for round_ in done
        }

        def everyone(entities: IdReconciler) -> pd.DataFrame:
            return pd.concat([entities.df, pd.DataFrame(entities.new_rows)], ignore_index=True)

        return problems + sync.check_stored_races(
            calendar, everyone(self.drivers), everyone(self.constructors),
            self.tables, source, [season])

    def _standings(self, client, table, fetch, key, year: int, round_: int) -> list[dict]:
        """One round's standings entries (jolpica has no all-rounds endpoint)."""
        listed = self.standings.get((table, year, round_)) or fetch(client, year, round_)
        return listed[key] if listed else []

    def contents(self) -> dict[Path, str]:
        out: dict[Path, str] = {}
        if self.plans:
            path = self.data_dir / "races.csv"
            out[path] = edit_races_csv(path, self.plans)
        for name, rows in (("drivers", self.drivers.new_rows),
                           ("constructors", self.constructors.new_rows)):
            if rows:
                path = self.data_dir / f"{name}.csv"
                out[path] = edit_table_csv(path, rows, set())
        for name in _TABLES:
            if self.new_rows[name] or self.dropped[name]:
                path = self.data_dir / f"{name}.csv"
                out[path] = edit_table_csv(path, self.new_rows[name], self.dropped[name])
        return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

#: new-rows files write_ingest_report() may write, beside summary.json
_REPORT_CSVS = ("new_results.csv", "new_qualifying.csv", "new_driver_standings.csv",
                "new_constructor_standings.csv", "new_drivers.csv", "new_constructors.csv")


def clear_report(report_dir: Path) -> None:
    """Remove an earlier run's report files, so none can be read as this run's.
    Other files in the directory are left alone."""
    for name in ("summary.json", *_REPORT_CSVS):
        path = report_dir / name
        if path.is_file():
            path.unlink()


def warn_leftovers(data_dir: Path) -> None:
    """Warn about the temporary copies a run killed mid-write leaves behind."""
    leftovers = sorted(
        str(p.relative_to(data_dir)) for pattern in ("*.bak", "*.tmp")
        for p in data_dir.rglob(pattern))
    if leftovers:
        print(f"WARNING: leftover file(s) in {data_dir}, probably from an interrupted write: "
              f"{', '.join(leftovers)}. Compare any .bak with its data file, then delete them.",
              file=sys.stderr)


def write_ingest_report(
    report_dir: Path,
    *,
    dry_run: bool,
    ingested: list[dict],
    skipped: list[dict],
    new_drivers: list[dict],
    new_constructors: list[dict],
    new_results_rows: list[dict],
    new_qualifying_rows: list[dict],
    new_driver_standings_rows: list[dict],
    new_constructor_standings_rows: list[dict],
    upcoming_qualifying: dict | None = None,
    calendar_changes: list[str] | None = None,
    pending: list[dict] | None = None,
    problems: list[str] | None = None,
    requests: int = 0,
    committed: bool = False,
    reason: str = "",
    season_warnings: list[str] | None = None,
    status_kept: list[dict] | None = None,
) -> Path:
    """Write summary.json + one CSV per endpoint of EXACTLY this run's new
    rows (never the accumulated data/ tree) to report_dir, creating it if
    needed. Always called — dry-run or not, whatever a later pipeline step
    does — so this answers "what did ingestion actually fetch this run",
    inspectable on its own via `gh run download` (no trust-the-log-line
    required). A CSV is omitted (not written empty) when its list has zero
    rows; summary.json's counts already say so.

    `upcoming_qualifying` (the upcoming-race qualifying extension): optional
    `{"year", "round", "name", "raceId", "n_qualifying_rows"}` describing
    the single upcoming race this run attempted qualifying-only ingestion
    for, or `None` when nothing was attempted (explicit --year/--round
    mode, no upcoming race, or its qualifying was already on file). `None`
    by default so existing callers/tests are unaffected.

    `committed` says whether data/ was changed and `reason` why or why not;
    the rows and counts describe what was FETCHED, written or not.

    Returns report_dir.
    """
    report_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dry_run": dry_run,
        "committed": committed,
        "reason": reason,
        "ingested_races": ingested,
        "skipped_races": skipped,
        "upcoming_qualifying": upcoming_qualifying,
        "calendar_changes": calendar_changes or [],
        "pending_races": pending or [],
        "problems": problems or [],
        "season_warnings": season_warnings or [],
        "status_kept": status_kept or [],
        "requests": requests,
        "totals": {
            "races_ingested": len(ingested),
            "races_skipped": len(skipped),
            "results_rows": len(new_results_rows),
            "qualifying_rows": len(new_qualifying_rows),
            "driver_standings_rows": len(new_driver_standings_rows),
            "constructor_standings_rows": len(new_constructor_standings_rows),
            "new_drivers": len(new_drivers),
            "new_constructors": len(new_constructors),
        },
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    for filename, rows in zip(_REPORT_CSVS, (
        new_results_rows, new_qualifying_rows, new_driver_standings_rows,
        new_constructor_standings_rows, new_drivers, new_constructors,
    ), strict=True):
        if rows:
            pd.DataFrame(rows).to_csv(report_dir / filename, index=False, na_rep=NA_TOKEN)

    return report_dir


def announce_season_warnings(warnings: list[str]) -> None:
    """Make next-season problems visible without failing the run: a GitHub
    Actions annotation per problem, and a line in the job summary."""
    if not warnings:
        return
    for warning in warnings:
        print(f"::warning title=Next season problem::{_one_line(warning)}")
    line = (f"Next season: {len(warnings)} problem(s), not blocking the run: "
            f"{'; '.join(warnings)}")
    _say(line)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        try:
            with open(summary, "a", encoding="utf-8") as out:
                out.write(f":warning: {_one_line(line)}\n")
        except OSError as exc:
            print(f"Could not write the job summary: {exc}", file=sys.stderr)


def main(
    argv: list[str] | None = None,
    *,
    client: httpx.Client | None = None,
    now: datetime | None = None,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--year", type=int, default=None,
                        help="Ingest one specific race only (requires --round).")
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--refetch", type=int, action="append", default=[], metavar="RACEID",
                        help="Replace this race's results, qualifying and standings "
                             "from the source (repeatable).")
    parser.add_argument("--accept-reschedule", type=int, action="append", default=[],
                        metavar="RACEID",
                        help="Apply a new date to a race with no results (repeatable).")
    parser.add_argument("--retire", type=int, action="append", default=[], metavar="RACEID",
                        help="Remove a cancelled race no data refers to (repeatable).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fetch, check and report; write nothing to data/.")
    parser.add_argument("--report-dir", type=Path, default=None,
                        help="Where to write this run's inspection report "
                             "(summary.json + new-rows CSVs) — see "
                             "write_ingest_report(). Default: "
                             f"<--data-dir's parent>/{DEFAULT_REPORT_DIRNAME} "
                             "(so hermetic runs with a tmp --data-dir get a "
                             "hermetic report location for free). Always "
                             "written, --dry-run or not.")
    args = parser.parse_args(argv)
    if (args.year is None) != (args.round is None):
        parser.error("--year and --round must be given together.")
    if args.refetch and args.year is not None:
        parser.error("--refetch cannot be combined with --year/--round.")
    args.refetch = list(dict.fromkeys(args.refetch))  # a repeated id counts once

    data_dir = args.data_dir
    report_dir = args.report_dir or (data_dir.parent / DEFAULT_REPORT_DIRNAME)
    clear_report(report_dir)
    warn_leftovers(data_dir)
    run = _Run(data_dir, now or datetime.now(UTC))

    own_client = client is None
    if own_client:
        client = httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_SECONDS)
    counted = _CountingClient(client)
    interrupt: BaseException | None = None
    try:
        _execute(run, counted, args)
    except BaseException as exc:  # source errors and interrupts must still produce a report
        _say_traceback()
        run.problems.append(f"run stopped by an error: {type(exc).__name__}: {exc}")
        if not isinstance(exc, Exception):
            interrupt = exc
    finally:
        if own_client:
            client.close()
    announce_season_warnings(run.season_warnings)

    committed, files = False, []
    if run.problems:
        reason = f"not written: {len(run.problems)} problem(s)"
    elif args.dry_run:
        reason = "not written: --dry-run"
    else:
        try:
            contents = run.contents()
            write_files(contents)
        except BaseException as exc:
            _say_traceback()
            if isinstance(exc, RollbackError):
                reason = "write failed and the rollback was incomplete"
                if not isinstance(exc.original, Exception):
                    interrupt = exc.original
            else:
                reason = "write failed; no data file was changed"
                if not isinstance(exc, Exception):
                    interrupt = exc
            run.problems.append(f"write failed: {type(exc).__name__}: {exc}")
        else:
            files = sorted(p.name for p in contents)
            committed = bool(files)
            reason = f"wrote {', '.join(files)}" if files else "nothing to change"

    print(f"\n{len(run.ingested)} race(s) fetched, {len(run.skipped)} skipped "
          "(not fully published yet):")
    for s in run.pending:
        _say(f"  PENDING {s['year']} round {s['round']} ({s['name']}) — "
             f"no {', '.join(s['missing'])}")
    print(f"New drivers: {len(run.drivers.new_rows)}, "
          f"new constructors: {len(run.constructors.new_rows)}")

    try:
        write_ingest_report(
            report_dir, dry_run=args.dry_run, ingested=run.ingested, skipped=run.skipped,
            new_drivers=run.drivers.new_rows, new_constructors=run.constructors.new_rows,
            new_results_rows=run.new_rows["results"],
            new_qualifying_rows=run.new_rows["qualifying"],
            new_driver_standings_rows=run.new_rows["driver_standings"],
            new_constructor_standings_rows=run.new_rows["constructor_standings"],
            upcoming_qualifying=run.upcoming, calendar_changes=run.calendar_changes,
            pending=run.pending, problems=run.problems, requests=counted.requests,
            committed=committed, reason=reason, season_warnings=run.season_warnings,
            status_kept=run.status_kept,
        )
    except Exception as exc:
        _say_traceback()
        state = f"data/ WAS changed ({reason})" if committed else reason
        print(file=sys.stderr)
        _say(f"FAILED — could not write the ingest report: {type(exc).__name__}: {exc}. "
             f"{state}.", error=True)
        for problem in run.problems:
            _say(f"  - {problem}", error=True)
        if interrupt is not None:
            raise interrupt from None
        return 1
    print(f"Requests to jolpica: {counted.requests} (limit 500/hour)")
    print(f"Ingestion report: {report_dir}")

    if run.problems:
        print(file=sys.stderr)
        _say(f"FAILED — {len(run.problems)} problem(s); {reason}:", error=True)
        for problem in run.problems:
            _say(f"  - {problem}", error=True)
        if interrupt is not None:
            raise interrupt
        return 1
    if args.dry_run:
        print("\n--dry-run: nothing written to data/.")
    elif committed:
        print(f"\nWrote {len(files)} file(s) in {data_dir}: {', '.join(files)}")
    else:
        print(f"\nNothing to change in {data_dir}.")
    return 0


def _execute(run: _Run, client: httpx.Client, args: argparse.Namespace) -> None:
    """Calendar, then races, then the whole-season check. Stops at the first
    stage that reports a problem."""
    refetch_races = []
    for race_id in args.refetch:
        race = run._race(race_id)
        if race is None or not (run.tables["results"]["raceId"] == race_id).any():
            run.problems.append(f"--refetch {race_id}: no stored results for that raceId")
        else:
            refetch_races.append(race)
    if run.problems:
        return

    run.refetched = {int(r.raceId) for r in refetch_races}
    run.refresh_calendar(
        client, {int(r.year) for r in refetch_races},
        set(args.accept_reschedule), set(args.retire))
    for change in run.calendar_changes:
        _say(f"Calendar: {change}")
    if run.problems:
        return

    if args.refetch:
        for race_id in args.refetch:
            run.ingest_race(client, run._race(race_id), refetch=True)
    elif args.year is not None:
        match = run.races[(run.races["year"] == args.year) & (run.races["round"] == args.round)]
        if match.empty:
            run.problems.append(f"{args.year} round {args.round} is not on the calendar")
            return
        race = next(match.itertuples())
        if run._start(race) > run.now:
            run.problems.append(f"{args.year} round {args.round} has not started yet")
        elif (run.tables["results"]["raceId"] == race.raceId).any():
            run.problems.append(
                f"{args.year} round {args.round} already has results; use --refetch {race.raceId}")
        else:
            run.ingest_race(client, race)
    else:
        missing = missing_completed_races(run.races, run.tables["results"])
        due = [r for r in missing.itertuples() if run._start(r) <= run.now]
        if not due:
            print("Nothing to backfill — every completed race already has results.")
        for race in due:
            run.ingest_race(client, race)
        run.ingest_upcoming_qualifying(client)

    if not run.problems:
        run.check_seasons(client)


if __name__ == "__main__":
    raise SystemExit(main())
