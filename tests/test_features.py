"""Todos os dados aqui sao FICTICIOS."""

from datetime import datetime, timedelta, timezone

import pytest

from vpredict.domain.models import Event, MapResult, Match, PlayerStats, Team
from vpredict.features.roster import latest_lineup
from vpredict.features.weights import (
    WeightConfig, effective_sample_size, recency_weight, roster_weight, team_sample,
)

NOW = datetime(2000, 12, 1, tzinfo=timezone.utc)
ROSTER = frozenset({"1", "2", "3", "4", "5"})


def make_match(days_ago, *lineups, number="m"):
    """Cada lineup e o quinteto da equipe A em um mapa."""
    maps = tuple(
        MapResult(i + 1, f"Mapa {i + 1}", 13, 7,
                  players=tuple(PlayerStats(p, p, "A") for p in players))
        for i, players in enumerate(lineups)
    )
    start = NOW - timedelta(days=days_ago)
    return Match(
        source="ficticio", source_id=f"{number}{days_ago}", started_at=start,
        ended_at=start + timedelta(hours=2), collected_at=start, best_of=3,
        team_a=Team("A", "Time A"), team_b=Team("B", "Time B"),
        event=Event("E", "Evento Ficticio"), maps=maps,
    )


@pytest.mark.parametrize("common, weight", [
    (5, 1.0), (4, 0.6), (3, 0.0), (2, 0.0), (0, 0.0),
])
def test_roster_rule(common, weight):
    assert roster_weight(common, WeightConfig()) == weight


def test_recency_halves_at_half_life():
    config = WeightConfig(half_life_days=30)
    assert recency_weight(0, config) == 1
    assert recency_weight(30, config) == pytest.approx(0.5)
    assert recency_weight(60, config) == pytest.approx(0.25)
    with pytest.raises(ValueError):
        recency_weight(-1, config)


def test_each_map_is_judged_by_its_own_lineup():
    match = make_match(10, "12345", "12346", "12367", "1234")
    sample = team_sample([match], "ficticio", "A", ROSTER, NOW)
    assert [item.roster_weight for item in sample.maps] == [1.0, 0.6]
    assert sample.ignored_other_roster == 1
    assert sample.ignored_missing_lineup == 1


def test_future_matches_are_ignored():
    matches = [make_match(10, "12345"), make_match(-5, "12345")]
    assert len(team_sample(matches, "ficticio", "A", ROSTER, NOW).maps) == 1
    assert latest_lineup(matches, "ficticio", "A", NOW) == ROSTER


def test_latest_lineup_follows_the_date():
    matches = [make_match(100, "12345"), make_match(10, "12345", "12349")]
    assert latest_lineup(matches, "ficticio", "A", NOW) == frozenset("12349")
    earlier = NOW - timedelta(days=50)
    assert latest_lineup(matches, "ficticio", "A", earlier) == ROSTER
    assert latest_lineup(matches, "ficticio", "Z", NOW) is None


def test_effective_sample_size():
    assert effective_sample_size([1, 1, 1, 1]) == pytest.approx(4)
    assert effective_sample_size([1, 0.01, 0.01]) < 1.1
    assert effective_sample_size([]) == 0


@pytest.mark.parametrize("kwargs", [{"four_players": 1.5}, {"half_life_days": 0}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        WeightConfig(**kwargs)
