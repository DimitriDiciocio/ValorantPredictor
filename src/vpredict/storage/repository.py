"""Grava e le series no formato interno."""

import sqlite3
from dataclasses import asdict
from datetime import datetime, timezone

from vpredict.domain.models import (
    Event, MapResult, Match, PlayerStats, Team, VetoAction,
)
from vpredict.domain.validation import validate_match

MAP_FIELDS = (
    "number", "map_name", "score_a", "score_b", "picked_by",
    "attack_a", "defense_a", "attack_b", "defense_b",
)
STAT_FIELDS = (
    "player_id", "team_id", "agent", "rating", "acs", "adr", "kast", "kills",
    "deaths", "assists", "first_kills", "first_deaths", "headshot_pct",
)
COUNTED_TABLES = ("events", "teams", "players", "matches", "maps", "vetoes")


def _utc(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).isoformat(timespec="seconds")


def _insert(connection: sqlite3.Connection, table: str, values: dict) -> int:
    columns = ", ".join(values)
    marks = ", ".join("?" for _ in values)
    cursor = connection.execute(
        f"INSERT INTO {table} ({columns}) VALUES ({marks})", tuple(values.values())
    )
    return cursor.lastrowid


def _upsert_name(connection, table: str, source: str, source_id: str, name: str):
    connection.execute(
        f"INSERT INTO {table} (source, source_id, name) VALUES (?, ?, ?) "
        "ON CONFLICT (source, source_id) DO UPDATE SET name = excluded.name",
        (source, source_id, name),
    )


def save_match(connection: sqlite3.Connection, match: Match) -> None:
    """Valida e grava. Gravar a mesma serie de novo substitui a anterior."""
    validate_match(match)
    source = match.source
    with connection:  # tudo ou nada
        _upsert_name(connection, "events", source,
                     match.event.source_id, match.event.name)
        for team in (match.team_a, match.team_b):
            _upsert_name(connection, "teams", source, team.source_id, team.name)
        connection.execute(
            "DELETE FROM matches WHERE source = ? AND source_id = ?",
            (source, match.source_id),
        )
        match_id = _insert(connection, "matches", {
            "source": source,
            "source_id": match.source_id,
            "event_id": match.event.source_id,
            "team_a_id": match.team_a.source_id,
            "team_b_id": match.team_b.source_id,
            "best_of": match.best_of,
            "started_at": _utc(match.started_at),
            "ended_at": _utc(match.ended_at) if match.ended_at else None,
            "available_at": _utc(match.available_at),
            "collected_at": _utc(match.collected_at),
            "stage": match.stage,
            "patch": match.patch,
        })
        for result in match.maps:
            values = {name: getattr(result, name) for name in MAP_FIELDS}
            map_id = _insert(connection, "maps", {"match_id": match_id, **values})
            for player in result.players:
                _upsert_name(connection, "players", source,
                             player.player_id, player.player_name)
                stats = {name: getattr(player, name) for name in STAT_FIELDS}
                _insert(connection, "player_map_stats",
                        {"map_id": map_id, "source": source, **stats})
        for veto in match.vetoes:
            values = asdict(veto)
            values["position"] = values.pop("order")
            _insert(connection, "vetoes", {"match_id": match_id, **values})


def _load_players(connection, map_id: int) -> tuple[PlayerStats, ...]:
    rows = connection.execute(
        "SELECT s.*, p.name AS player_name FROM player_map_stats s "
        "JOIN players p ON p.source = s.source AND p.source_id = s.player_id "
        "WHERE s.map_id = ? ORDER BY s.rowid",
        (map_id,),
    )
    return tuple(
        PlayerStats(player_name=row["player_name"],
                    **{name: row[name] for name in STAT_FIELDS})
        for row in rows
    )


def _load_match(connection, row: sqlite3.Row) -> Match:
    source = row["source"]

    def name_of(table: str, source_id: str) -> str:
        return connection.execute(
            f"SELECT name FROM {table} WHERE source = ? AND source_id = ?",
            (source, source_id),
        ).fetchone()["name"]

    maps = tuple(
        MapResult(players=_load_players(connection, item["id"]),
                  **{name: item[name] for name in MAP_FIELDS})
        for item in connection.execute(
            "SELECT * FROM maps WHERE match_id = ? ORDER BY number", (row["id"],)
        ).fetchall()
    )
    vetoes = tuple(
        VetoAction(order=item["position"], action=item["action"],
                   map_name=item["map_name"], team_id=item["team_id"])
        for item in connection.execute(
            "SELECT * FROM vetoes WHERE match_id = ? ORDER BY position", (row["id"],)
        )
    )
    return Match(
        source=source,
        source_id=row["source_id"],
        started_at=datetime.fromisoformat(row["started_at"]),
        ended_at=(datetime.fromisoformat(row["ended_at"])
                  if row["ended_at"] else None),
        collected_at=datetime.fromisoformat(row["collected_at"]),
        best_of=row["best_of"],
        team_a=Team(row["team_a_id"], name_of("teams", row["team_a_id"])),
        team_b=Team(row["team_b_id"], name_of("teams", row["team_b_id"])),
        event=Event(row["event_id"], name_of("events", row["event_id"])),
        stage=row["stage"],
        patch=row["patch"],
        maps=maps,
        vetoes=vetoes,
    )


def matches_known_before(
    connection: sqlite3.Connection, as_of: datetime
) -> list[Match]:
    """Unica leitura de historico: nada do que ainda nao se sabia em as_of."""
    if as_of.utcoffset() is None:
        raise ValueError("as_of precisa ter fuso horario")
    rows = connection.execute(
        "SELECT * FROM matches WHERE available_at <= ? ORDER BY started_at, id",
        (_utc(as_of),),
    ).fetchall()
    return [_load_match(connection, row) for row in rows]


def count_rows(connection: sqlite3.Connection) -> dict[str, int]:
    return {
        table: connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        for table in COUNTED_TABLES
    }
