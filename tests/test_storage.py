"""Todos os dados aqui sao FICTICIOS."""

from contextlib import closing
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from vpredict.cli import main
from vpredict.domain.models import (
    Event, MapResult, Match, PlayerStats, Team, VetoAction,
)
from vpredict.domain.validation import InvalidMatch, is_valid_score, validate_match
from vpredict.storage.database import connect, migrate, schema_version
from vpredict.storage.repository import count_rows, matches_known_before, save_match

START = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)


def fake_match() -> Match:
    players = tuple(
        PlayerStats(f"{team}{n}", f"Jogador {team}{n}", team)
        for team in ("A", "B") for n in range(1, 6)
    )
    return Match(
        source="ficticio",
        source_id="1",
        started_at=START,
        ended_at=START + timedelta(hours=2),
        collected_at=START + timedelta(days=1),
        best_of=3,
        team_a=Team("A", "Time A"),
        team_b=Team("B", "Time B"),
        event=Event("E", "Evento Ficticio"),
        maps=(
            MapResult(1, "Mapa 1", 13, 9, "A", 8, 5, 4, 5, players),
            MapResult(2, "Mapa 2", 14, 12, "B", players=players),
        ),
        vetoes=(
            VetoAction(1, "ban", "Mapa 3", "A"),
            VetoAction(2, "decider", "Mapa 4"),
        ),
    )


@pytest.fixture
def db(tmp_path):
    with closing(connect(tmp_path / "teste.db")) as connection:
        migrate(connection)
        yield connection


def test_migration_runs_once(db):
    assert schema_version(db) == 1
    assert migrate(db) == 0


def test_saved_match_is_read_back_identical(db):
    save_match(db, fake_match())
    loaded = matches_known_before(db, START + timedelta(days=2))
    assert loaded == [fake_match()]
    assert loaded[0].maps[0].players[0].rating is None  # ausente nao vira zero


def test_saving_twice_does_not_duplicate(db):
    save_match(db, fake_match())
    save_match(db, fake_match())
    totals = count_rows(db)
    assert (totals["matches"], totals["maps"], totals["players"]) == (1, 2, 10)


def test_result_is_hidden_until_match_ends(db):
    save_match(db, fake_match())
    assert matches_known_before(db, START + timedelta(hours=1)) == []
    assert len(matches_known_before(db, START + timedelta(hours=2))) == 1


def test_unknown_end_uses_safety_margin(db):
    save_match(db, replace(fake_match(), ended_at=None))
    assert matches_known_before(db, START + timedelta(hours=11)) == []
    assert len(matches_known_before(db, START + timedelta(hours=12))) == 1


def test_invalid_match_writes_nothing(db):
    with pytest.raises(InvalidMatch):
        save_match(db, replace(fake_match(), best_of=5))
    assert count_rows(db)["teams"] == 0


@pytest.mark.parametrize("score, valid", [
    ((13, 0), True), ((13, 11), True), ((14, 12), True), ((15, 17), True),
    ((13, 12), False), ((14, 11), False), ((12, 10), False),
])
def test_score_rules(score, valid):
    assert is_valid_score(*score) is valid


def test_date_without_timezone_is_rejected():
    with pytest.raises(InvalidMatch, match="fuso"):
        validate_match(replace(fake_match(), started_at=datetime(2000, 1, 1)))


def test_db_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    assert main(["db", "status"]) == 1
    assert main(["db", "init"]) == 0
    assert main(["db", "status"]) == 0
    assert "matches: 0" in capsys.readouterr().out
