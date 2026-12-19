"""
raceId order is not chronological: a race added mid-season (2026 Sepang) gets
a higher raceId than races held after it. Everything that orders races must
use (year, round).
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.driver_form import add_driver_form_features
from src.features.standings import build_prev_race_map
from src.features.upcoming import next_race

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
# (raceId, round): the inserted race (1191) is held before 1184 and 1185.
_CALENDAR = [(1183, 15), (1191, 16), (1184, 17), (1185, 18)]


def _races() -> pd.DataFrame:
    return pd.DataFrame({
        "raceId": [i for i, _ in _CALENDAR], "year": 2026,
        "round": [r for _, r in _CALENDAR], "circuitId": 1, "name": "gp", "date": "2026-10-01",
    })


def test_previous_race_follows_round_not_race_id():
    prev = build_prev_race_map(_races()).set_index("raceId")["prev_raceId"]
    assert prev[1184] == 1191
    assert prev[1191] == 1183


def test_next_race_is_the_inserted_race_despite_its_higher_id():
    race = next_race(_races(), pd.DataFrame({"raceId": [1183]}))
    assert (race.race_id, race.round) == (1191, 16)


def test_rolling_form_counts_the_inserted_race_as_earlier():
    frame = pd.DataFrame({
        "raceId": [i for i, _ in _CALENDAR], "year": 2026,
        "round": [r for _, r in _CALENDAR], "driverId": 1,
        "positionOrder": [2, 1, 2, 2], "points": [18, 25, 18, 18],
        "finished": True, "result_status": "Finished", "winner": [0, 1, 0, 0],
    })
    out = add_driver_form_features(frame.sample(frac=1, random_state=0))
    wins = out.set_index("raceId")["driver_wins_last_3"]
    assert wins[1184] == 1  # the inserted race's win is in 1184's past
    assert wins[1191] == 0  # and not in its own


def test_promotion_smoke_check_samples_the_latest_races_by_round(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "promote_model_ordering", _PROJECT_ROOT / "scripts" / "promote_model.py")
    promote_model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(promote_model)
    seen: list[int] = []

    def fake_predict(model, race_df):
        seen.append(int(race_df["raceId"].iloc[0]))
        return pd.DataFrame({"win_probability": np.array([0.9, 0.1])})

    monkeypatch.setattr(promote_model, "predict_race", fake_predict)
    monkeypatch.setattr(promote_model, "SMOKE_RACE_SAMPLE", 2)
    features = _races().loc[lambda d: d.index.repeat(2)]

    promote_model.check_schema_and_predictions(object(), features)

    assert seen == [1184, 1185]  # sorting by raceId would have picked 1185, 1191


# ---------------------------------------------------------------------------
# Every other module that orders races: the inserted race (raceId 1191, round
# 16) must sit between 1183 (round 15) and 1184 (round 17). Rows are shuffled
# so only an explicit (year, round) sort can put them right.
# ---------------------------------------------------------------------------

from src.features.circuit_history import add_circuit_history_features  # noqa: E402
from src.features.constructor_form import add_constructor_form_features  # noqa: E402
from src.features.pipeline import build_features  # noqa: E402
from src.features.teammate_form import add_teammate_form_features  # noqa: E402
from src.features.wet_form import add_wet_form_features  # noqa: E402
from tests.test_features import (  # noqa: E402
    _constructor_standing,
    _driver_standing,
    _empty_weather,
    _entry,
)

_ROUND = dict(_CALENDAR)


def _shuffled(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows).sample(frac=1, random_state=3).reset_index(drop=True)


def _entries(per_race: dict[int, dict], **common) -> list[dict]:
    """One entry per (race, override): `per_race` maps raceId -> field overrides."""
    return [
        _entry(raceId=race_id, round=_ROUND[race_id], year=2026, **common, **overrides)
        for race_id, overrides in per_race.items()
    ]


def test_constructor_form_counts_the_inserted_race_as_earlier():
    frame = _shuffled(_entries({
        1183: dict(winner=0, positionOrder=5, finished=True),
        1191: dict(winner=1, positionOrder=1, finished=True),
        1184: dict(winner=0, positionOrder=5, finished=True),
        1185: dict(winner=0, positionOrder=5, finished=True),
    }))

    out = add_constructor_form_features(frame).set_index("raceId")

    assert out.loc[1184, "constructor_wins_last_3"] == 1  # 1191 happened first
    assert out.loc[1191, "constructor_wins_last_3"] == 0  # and not before itself
    assert out.loc[1185, "constructor_wins_last_3"] == 1


def test_teammate_form_counts_the_inserted_race_as_earlier():
    rows = []
    for race_id, gap in ((1183, 0), (1191, 9), (1184, 0), (1185, 0)):
        rows += _entries({race_id: dict(driverId=1, qualifying_position=1 + gap)})
        rows += _entries({race_id: dict(driverId=2, qualifying_position=1 + 2 * gap)})
    out = add_teammate_form_features(_shuffled(rows))

    driver_1 = out[out["driverId"] == 1].set_index("raceId")["qualifying_gap_to_teammate"]
    # driver 2 qualified 9 places behind in 1191 only: that race is in 1184's past
    assert driver_1[1184] == pytest.approx(4.5)  # mean of 1183 (0) and 1191 (9)
    assert driver_1[1191] == pytest.approx(0.0)


def test_circuit_history_counts_the_inserted_race_as_earlier():
    frame = _shuffled(_entries({
        1183: dict(winner=0, positionOrder=4),
        1191: dict(winner=1, positionOrder=1),
        1184: dict(winner=0, positionOrder=4),
        1185: dict(winner=0, positionOrder=4),
    }))

    out = add_circuit_history_features(frame).set_index("raceId")

    assert out.loc[1184, "driver_circuit_starts"] == 2
    assert out.loc[1184, "driver_circuit_wins"] == 1
    assert out.loc[1184, "constructor_circuit_wins"] == 1
    assert out.loc[1191, "driver_circuit_starts"] == 1
    assert out.loc[1191, "driver_circuit_wins"] == 0


def test_wet_form_counts_the_inserted_race_as_earlier():
    frame = _shuffled(_entries({
        1183: dict(positionOrder=2, race_precip_mm=0.0),   # dry
        1191: dict(positionOrder=8, race_precip_mm=5.0),   # wet, held before 1184
        1184: dict(positionOrder=5, race_precip_mm=0.0),
        1185: dict(positionOrder=5, race_precip_mm=0.0),
    }))

    out = add_wet_form_features(frame).set_index("raceId")

    # by 1184 the driver has one wet finish (8) and one dry finish (2)
    assert out.loc[1184, "driver_wet_dry_delta"] == pytest.approx(6.0)
    assert out.loc[1184, "constructor_wet_dry_delta"] == pytest.approx(6.0)


def test_built_features_are_in_round_order_whatever_the_race_ids():
    master = _shuffled(_entries({
        1183: dict(winner=0, positionOrder=2),
        1191: dict(winner=1, positionOrder=1),
        1184: dict(winner=0, positionOrder=2),
        1185: dict(winner=0, positionOrder=2),
    }))
    drivers = pd.DataFrame([
        _driver_standing(race_id, 1, 25, 1, 1) for race_id, _ in _CALENDAR])
    constructors = pd.DataFrame([
        _constructor_standing(race_id, 1, 25, 1, 1) for race_id, _ in _CALENDAR])

    features = build_features(master, drivers, constructors, _empty_weather())

    assert features["raceId"].tolist() == [1183, 1191, 1184, 1185]
