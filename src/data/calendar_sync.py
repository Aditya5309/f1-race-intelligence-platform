"""
src/data/calendar_sync.py

Calendar reconciliation and ingestion guards for results pulled from
jolpica-f1. Pure functions over DataFrames and already-fetched JSON: no
network, no file I/O, and the clock is always passed in.

A race's identity is (season, date, circuitRef). `raceId` is an opaque
surrogate key (a race added mid-season gets a higher id than later races) and
`round` is a mutable attribute: ordering everywhere is by (year, round), which
`reconcile_season()` keeps equal to date order.

Every function that detects a problem returns it as a message; the caller
fails the run on any of them. Nothing here only warns.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta

import pandas as pd

#: How long after a race's scheduled start missing results, qualifying or
#: standings are treated as "not published yet" rather than as a failure.
GRACE_PERIOD = timedelta(hours=72)

# Minimum plausible row counts for one race. Minimums only, never exact
# counts: grid sizes and team counts change between seasons.
MIN_RESULT_ROWS = 18
MIN_QUALIFYING_ROWS = 15
MIN_DRIVER_STANDINGS_ROWS = 18
MIN_CONSTRUCTOR_STANDINGS_ROWS = 10

#: jolpica calendar block -> races.csv column prefix.
_SESSION_COLUMNS = {
    "FirstPractice": "fp1",
    "SecondPractice": "fp2",
    "ThirdPractice": "fp3",
    "Qualifying": "quali",
    "Sprint": "sprint",
}


@dataclass(frozen=True)
class SourceRace:
    """One race as the source calendar describes it."""

    season: int
    round: int
    circuit_ref: str
    date: str
    name: str
    #: races.csv-shaped extra columns (time, url, session dates/times).
    fields: dict[str, str] = field(default_factory=dict)


@dataclass
class CalendarPlan:
    """Result of reconciling one season. `races` is the full updated calendar."""

    races: pd.DataFrame
    updates: dict[int, dict[str, object]] = field(default_factory=dict)
    inserts: list[dict[str, object]] = field(default_factory=list)
    retired: set[int] = field(default_factory=set)
    problems: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.updates or self.inserts or self.retired)


def _is_blank(value: object) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value)) or value in ("", "\\N")


def start_time(date: object, time: object = None) -> datetime:
    """UTC start of a session. An unknown time counts as the END of the day,
    so an undated-time race is never treated as started early."""
    clock = "23:59:59" if _is_blank(time) else str(time).rstrip("Z")
    return datetime.fromisoformat(f"{date}T{clock}").replace(tzinfo=UTC)


def parse_calendar(mrdata: dict) -> list[SourceRace]:
    """jolpica's `MRData` for `/{season}/` -> SourceRace list.

    Raises ValueError if the response was truncated by pagination."""
    races = mrdata["RaceTable"]["Races"]
    total = int(mrdata.get("total", len(races)))
    if total > len(races):
        raise ValueError(f"calendar response truncated: {len(races)} of {total} races")
    parsed = []
    for race in races:
        extra: dict[str, str] = {}
        if race.get("time"):
            extra["time"] = race["time"].rstrip("Z")
        if race.get("url"):
            extra["url"] = race["url"]
        for block, prefix in _SESSION_COLUMNS.items():
            session = race.get(block) or {}
            if session.get("date"):
                extra[f"{prefix}_date"] = session["date"]
            if session.get("time"):
                extra[f"{prefix}_time"] = session["time"].rstrip("Z")
        parsed.append(SourceRace(
            season=int(race["season"]), round=int(race["round"]),
            circuit_ref=race["Circuit"]["circuitId"], date=race["date"],
            name=race["raceName"], fields=extra,
        ))
    return parsed


def synced_seasons(races: pd.DataFrame, results: pd.DataFrame, now: datetime) -> list[int]:
    """Seasons to reconcile: the current year, the next one, and any earlier
    year that has a past race with no results."""
    with_results = set(results["raceId"])
    stale = {
        int(r.year) for r in races[~races["raceId"].isin(with_results)].itertuples()
        if r.year < now.year and start_time(r.date, getattr(r, "time", None)) <= now
    }
    return sorted(stale | {now.year, now.year + 1})


def reconcile_season(
    races: pd.DataFrame,
    circuits: pd.DataFrame,
    source: list[SourceRace],
    season: int,
    *,
    referenced_race_ids: set[int],
    result_race_ids: set[int],
    accept_reschedule: set[int] = frozenset(),
    retire: set[int] = frozenset(),
) -> CalendarPlan:
    """Match one season of `races` to the source calendar.

    `referenced_race_ids` are raceIds any data table points at (they can never
    be retired); `result_race_ids` are those with results (they can never be
    rescheduled, and nothing may be inserted before them).
    """
    plan = CalendarPlan(races=races.copy())
    ref_by_id = dict(zip(circuits["circuitId"], circuits["circuitRef"]))
    id_by_ref = {ref: cid for cid, ref in ref_by_id.items()}
    local = {int(r["raceId"]): r for r in races[races["year"] == season].to_dict("records")}

    def local_key(row: dict) -> tuple[str, str]:
        return str(row["date"]), ref_by_id.get(row["circuitId"], "?")

    by_key: dict[tuple[str, str], int] = {}
    for race_id, row in local.items():
        if local_key(row) in by_key:
            plan.problems.append(f"{season}: two local races share date and circuit {local_key(row)}")
        by_key[local_key(row)] = race_id
    source_keys = [(s.date, s.circuit_ref) for s in source]
    if len(set(source_keys)) != len(source_keys):
        plan.problems.append(f"{season}: source calendar repeats a (date, circuit)")
    if plan.problems:
        return plan

    matched: dict[int, SourceRace] = {}
    unmatched: list[SourceRace] = []
    for src in source:
        race_id = by_key.get((src.date, src.circuit_ref))
        if race_id is None:
            unmatched.append(src)
        else:
            matched[race_id] = src

    new_races: list[SourceRace] = []
    claimed: set[int] = set()
    for src in unmatched:
        label = f"{season} round {src.round} {src.circuit_ref} {src.date}"
        free = [i for i in local if i not in matched and i not in claimed]
        same_circuit = [i for i in free if local_key(local[i])[1] == src.circuit_ref]
        same_date = [i for i in free if str(local[i]["date"]) == src.date]
        if same_circuit:
            rivals = [s for s in unmatched if s.circuit_ref == src.circuit_ref]
            if len(same_circuit) > 1 or len(rivals) > 1:
                plan.problems.append(f"{label}: ambiguous match at this circuit")
                claimed.update(same_circuit)
                continue
            race_id = same_circuit[0]
            claimed.add(race_id)
            was = local[race_id]["date"]
            if race_id not in accept_reschedule:
                plan.problems.append(
                    f"{label}: date differs from raceId {race_id} ({was}). If the race was "
                    f"rescheduled, rerun with --accept-reschedule {race_id}")
            elif race_id in result_race_ids:
                plan.problems.append(f"{label}: raceId {race_id} has results; cannot reschedule it")
            else:
                matched[race_id] = src
        elif same_date:
            claimed.update(same_date)
            plan.problems.append(
                f"{label}: circuit disagrees with raceId {same_date[0]} "
                f"({local_key(local[same_date[0]])[1]}) on the same date")
        elif src.circuit_ref not in id_by_ref:
            plan.problems.append(f"{label}: unknown circuitRef; add it to circuits.csv first")
        else:
            new_races.append(src)

    for race_id in sorted(set(local) - set(matched) - claimed):
        what = f"{season} raceId {race_id} ({local[race_id]['name']}, {local[race_id]['date']})"
        if race_id not in retire:
            plan.problems.append(
                f"{what}: missing from the source calendar. If cancelled, rerun with "
                f"--retire {race_id}")
        elif race_id in referenced_race_ids:
            plan.problems.append(f"{what}: data still refers to it; cannot retire")
        else:
            plan.retired.add(race_id)

    dated_results = [str(local[i]["date"]) for i in local if i in result_race_ids]
    for src in new_races:
        if any(d > src.date for d in dated_results):
            plan.problems.append(
                f"{season} {src.circuit_ref} {src.date}: new race precedes races that already "
                "have results, so their standings are stale; repair by hand")
    if plan.problems:
        return plan

    columns = list(races.columns)
    for race_id, src in matched.items():
        wanted = {"round": src.round, "name": src.name, "date": src.date, **src.fields}
        # A source that omits a value never blanks a stored one; url is left alone.
        changes = {
            col: value for col, value in wanted.items()
            if col in columns and col != "url" and str(local[race_id][col]) != str(value)
        }
        if changes:
            plan.updates[race_id] = changes

    next_id = int(races["raceId"].max()) + 1
    for src in sorted(new_races, key=lambda s: s.date):
        values = {
            "raceId": next_id, "year": season, "round": src.round,
            "circuitId": int(id_by_ref[src.circuit_ref]), "name": src.name,
            "date": src.date, **src.fields,
        }
        plan.inserts.append({col: values.get(col) for col in columns})
        next_id += 1

    updated = plan.races[~plan.races["raceId"].isin(plan.retired)].copy()
    for race_id, changes in plan.updates.items():
        for col, value in changes.items():
            updated.loc[updated["raceId"] == race_id, col] = value
    if plan.inserts:
        updated = pd.concat([updated, pd.DataFrame(plan.inserts, columns=columns)],
                            ignore_index=True)
    plan.races = updated.reset_index(drop=True)
    plan.problems += check_calendar_order(plan.races, season)
    return plan


def check_calendar_order(races: pd.DataFrame, season: int) -> list[str]:
    """(year, round) must be unique and round order must equal date order."""
    rows = races[races["year"] == season].sort_values("round")
    problems = []
    if rows["round"].duplicated().any():
        problems.append(f"{season}: two races share a round number")
    dates = rows["date"].astype(str).tolist()
    if dates != sorted(dates):
        problems.append(f"{season}: round order does not follow date order")
    return problems


# ---------------------------------------------------------------------------
# Guards on fetched and stored data
# ---------------------------------------------------------------------------

def check_response_identity(race: dict, season: int, round_: int, date: str,
                            circuit_ref: str, what: str) -> list[str]:
    """A results/qualifying response must describe the calendar's own race."""
    got = (int(race["season"]), int(race["round"]), race["date"], race["Circuit"]["circuitId"])
    want = (season, round_, str(date), circuit_ref)
    if got == want:
        return []
    return [f"{what}: source describes (season, round, date, circuit) {got}, calendar has {want}"]


def check_minimum(count: int, minimum: int, what: str) -> list[str]:
    return [] if count >= minimum else [f"{what}: {count} rows, expected at least {minimum}"]


#: Numeric source fields per table: field -> (whole number?, smallest allowed
#: value). A field the source omits is not checked (the row builders write
#: it as NULL, except results "points", written as "0"); one that is present
#: must parse.
NUMERIC_FIELDS = {
    "results": {"points": (False, 0), "laps": (True, 0), "grid": (True, 0),
                "position": (True, 1)},
    "qualifying": {"position": (True, 1)},
    "driver_standings": {"points": (False, 0), "wins": (True, 0), "position": (True, 1)},
    "constructor_standings": {"points": (False, 0), "wins": (True, 0), "position": (True, 1)},
}


def _number_problem(value: object, whole: bool, smallest: int) -> str | None:
    """Why `value` is not an acceptable number, or None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "not a number"
    if not math.isfinite(number):
        return "not a finite number"
    if whole and number != int(number):
        return "not a whole number"
    if number < smallest:
        return f"below {smallest}"
    return None


#: Counts the source writes as bare digits: no sign, decimal point or "_".
_DIGIT_FIELDS = {"laps", "grid"}
_DIGITS = re.compile(r"[0-9]+")
_RANK = re.compile(r"[1-9][0-9]*")
#: table -> positionText codes accepted besides a rank (the Ergast set).
POSITION_TEXT_CODES = {
    "results": {"R", "D", "E", "W", "F", "N"},
    "driver_standings": {"-", "D", "E"},
    "constructor_standings": {"-", "D", "E"},
}


def _field_problem(name: str, value: object, whole: bool, smallest: int) -> str | None:
    why = _number_problem(value, whole, smallest)
    if why is None and name in _DIGIT_FIELDS and not _DIGITS.fullmatch(str(value)):
        return "not plain digits"
    return why


def check_numeric_fields(entries: list[dict], table: str, what: str) -> list[str]:
    """One problem per field of `table` that has an unparseable, non-whole or
    out-of-range value in `entries`, quoting the first offender."""
    problems = []
    for name, (whole, smallest) in NUMERIC_FIELDS[table].items():
        bad = [(entry, why) for entry in entries
               if name in entry and (why := _field_problem(name, entry[name], whole, smallest))]
        if bad:
            entry, why = bad[0]
            who = (entry.get("Driver") or entry.get("Constructor") or {})
            who = who.get("driverId") or who.get("constructorId") or "?"
            problems.append(
                f"{what}: {len(bad)} {name} value(s) invalid ({why}), "
                f"e.g. {who} {entry[name]!r}")
    return problems


def check_position_text(entries: list[dict], table: str, what: str) -> list[str]:
    """positionText must be a rank or one of `table`'s known codes."""
    codes = POSITION_TEXT_CODES.get(table)
    if codes is None:
        return []
    bad = [e["positionText"] for e in entries
           if "positionText" in e and str(e["positionText"]) not in codes
           and not _RANK.fullmatch(str(e["positionText"]))]
    return [f"{what}: {len(bad)} unknown positionText value(s), e.g. {bad[0]!r}"] if bad else []


def check_qualifying_positions(entries: list[dict], what: str) -> list[str]:
    """No two drivers share a position, and none is past the end of the list.
    Unparseable values are left to check_numeric_fields()."""
    positions = [int(float(e["position"])) for e in entries
                 if "position" in e and not _number_problem(e["position"], True, 1)]
    problems = []
    if len(set(positions)) != len(positions):
        problems.append(f"{what}: qualifying positions repeat")
    if positions and max(positions) > len(entries):
        problems.append(f"{what}: position {max(positions)} in a list of {len(entries)} rows")
    return problems


def check_values(entries: list[dict], table: str, what: str) -> list[str]:
    """Every per-value rule for one race's raw source entries of `table`."""
    problems = check_numeric_fields(entries, table, what)
    problems += check_position_text(entries, table, what)
    if table == "qualifying":
        problems += check_qualifying_positions(entries, what)
    return problems


def _duplicates(entries: list[dict], kind: str, key: str) -> bool:
    refs = [e[kind][key] for e in entries]
    return len(set(refs)) != len(refs)


def check_results(results: list[dict], what: str) -> list[str]:
    """Plausibility of one race's raw source results."""
    problems = check_minimum(len(results), MIN_RESULT_ROWS, f"{what} results")
    if _duplicates(results, "Driver", "driverId"):
        problems.append(f"{what}: a driver appears twice in the results")
    if sum(str(r.get("position")) == "1" for r in results) != 1:
        problems.append(f"{what}: results do not have exactly one winner")
    return problems + check_values(results, "results", f"{what} results")


def check_qualifying(entries: list[dict], what: str) -> list[str]:
    """Plausibility of one race's raw source qualifying: enough rows, nobody
    twice, unique and plausible positions. `what` already names the table."""
    problems = check_minimum(len(entries), MIN_QUALIFYING_ROWS, what)
    if _duplicates(entries, "Driver", "driverId"):
        problems.append(f"{what}: a driver appears twice")
    return problems + check_values(entries, "qualifying", what)


def check_standings(entries: list[dict], table: str, what: str) -> list[str]:
    """Plausibility of one round's raw source standings (`table` is
    driver_standings or constructor_standings)."""
    kind, key, minimum = (
        ("Driver", "driverId", MIN_DRIVER_STANDINGS_ROWS) if table == "driver_standings"
        else ("Constructor", "constructorId", MIN_CONSTRUCTOR_STANDINGS_ROWS))
    problems = check_minimum(len(entries), minimum, what)
    if _duplicates(entries, kind, key):
        problems.append(f"{what}: an entry appears twice")
    return problems + check_values(entries, table, what)


#: table -> (entity column, fields compared with the source). A results row's
#: outcome is its positionText (a number, or R/D/E/W/N/F) and laps: stored
#: status ids cannot be compared with the source's status words, which are
#: coarser than the historical taxonomy.
CLASSIFICATION = {
    "results": ("driverId", ("positionText", "positionOrder", "points", "laps")),
    "qualifying": ("driverId", ("position",)),
    "driver_standings": ("driverId", ("position", "points", "wins")),
    "constructor_standings": ("constructorId", ("position", "points", "wins")),
}
_MINIMUMS = {
    "results": MIN_RESULT_ROWS,
    "qualifying": MIN_QUALIFYING_ROWS,
    "driver_standings": MIN_DRIVER_STANDINGS_ROWS,
    "constructor_standings": MIN_CONSTRUCTOR_STANDINGS_ROWS,
}
#: Differences quoted per race and table before the rest are only counted.
_MAX_EXAMPLES = 3


def _value(value: object) -> object:
    """Comparable form of a stored or source value: "15.0", "15" and 15 agree."""
    if _is_blank(value):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return str(value)


def kept_statuses(stored: pd.DataFrame, new_rows: list[dict],
                  entries: list[dict]) -> dict[int, int]:
    """{driverId: stored statusId} for the results rows of a refetched race
    whose stored status is kept: position, positionText and laps all match the
    source. A stored blank position also matches when positionText is not a
    number (the Ergast convention for an unclassified driver, and what a
    refetch itself writes). Every other row takes the source's status.

    `new_rows` are the rows built from `entries`, in the same order."""
    old = {int(row["driverId"]): row for row in stored.to_dict("records")}
    kept = {}
    for row, entry in zip(new_rows, entries, strict=True):
        was = old.get(int(row["driverId"]))
        if was is None or _is_blank(was["statusId"]):
            continue
        text = str(entry["positionText"])
        same_position = _value(was["position"]) == _value(entry.get("position")) or (
            _is_blank(was["position"]) and not text.isdigit())
        if (same_position and _value(was["positionText"]) == _value(text)
                and _value(was["laps"]) == _value(entry.get("laps"))):
            kept[int(row["driverId"])] = int(was["statusId"])
    return kept


def _source_rows(table: str, entries: list[dict]) -> dict[str, dict]:
    """Raw source entries for one race -> {driverRef or constructorRef: fields}."""
    kind, key = (("Constructor", "constructorId") if table == "constructor_standings"
                 else ("Driver", "driverId"))
    rows = {}
    for order, entry in enumerate(entries, start=1):  # results arrive in finish order
        rows[entry[kind][key]] = {**entry, "positionOrder": order}
    return rows


def _differences(table: str, stored: pd.DataFrame, refs: dict, entries: list[dict]) -> list[str]:
    id_column, fields = CLASSIFICATION[table]
    mine = {refs.get(row[id_column], f"id {row[id_column]}"): row
            for row in stored.to_dict("records")}
    theirs = _source_rows(table, entries)
    found = []
    if len(mine) != len(stored):
        found.append("an entry is stored twice")
    for ref in sorted(set(mine) | set(theirs)):
        if ref not in theirs:
            found.append(f"{ref} stored but not in the source")
        elif ref not in mine:
            found.append(f"{ref} in the source but not stored")
        else:
            found += [
                f"{ref} {name} stored {mine[ref][name]} source {theirs[ref].get(name)}"
                for name in fields
                if _value(mine[ref][name]) != _value(theirs[ref].get(name))
            ]
    return found


def check_stored_races(
    races: pd.DataFrame,
    drivers: pd.DataFrame,
    constructors: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    source: dict[tuple[int, int], dict[str, list[dict]]],
    seasons: list[int],
) -> list[str]:
    """Every race with results in `seasons`: plausible row counts, and the full
    classification (results, qualifying, both standings) equal to the source's
    for the same (season, round). `source` holds raw entries per table."""
    refs = {
        "driverId": dict(zip(drivers["driverId"], drivers["driverRef"])),
        "constructorId": dict(zip(constructors["constructorId"], constructors["constructorRef"])),
    }
    by_race = {
        name: dict(tuple(tables[name].groupby("raceId", sort=False))) for name in CLASSIFICATION
    }
    problems, differing = [], []
    scope = races[races["year"].isin(seasons)
                  & races["raceId"].isin(set(tables["results"]["raceId"]))]
    for race in scope.sort_values(["year", "round"]).itertuples():
        what = f"{race.year} round {race.round} (raceId {race.raceId})"
        published = source.get((int(race.year), int(race.round)), {})
        for name, (id_column, _) in CLASSIFICATION.items():
            stored = by_race[name].get(race.raceId, tables[name].iloc[:0])
            problems += check_minimum(len(stored), _MINIMUMS[name], f"{what} {name}")
            entries = published.get(name)
            if not entries:
                problems.append(f"{what}: has stored results but the source has no {name}")
                continue
            # A bad value the source and data/ share would show no difference.
            problems += check_values(entries, name, f"{what} source {name}")
            found = _differences(name, stored, refs[id_column], entries)
            if found:
                examples = "; ".join(found[:_MAX_EXAMPLES])
                problems.append(
                    f"{what} {name}: {len(found)} difference(s) from the source: {examples}")
                differing.append(int(race.raceId))
    if differing:
        flags = " ".join(f"--refetch {i}" for i in dict.fromkeys(differing))
        problems.append(f"If the source is right, replace these races: {flags}")
    return problems
