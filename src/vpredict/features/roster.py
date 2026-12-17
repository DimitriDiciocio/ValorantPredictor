"""Quinteto de um mapa e quanto ele se parece com o elenco analisado."""

from collections.abc import Iterable
from datetime import datetime

from vpredict.domain.models import MapResult, Match

ROSTER_SIZE = 5


def lineup(result: MapResult, team_id: str) -> frozenset[str] | None:
    """Os 5 jogadores da equipe no mapa, ou None se o dado estiver incompleto."""
    players = frozenset(p.player_id for p in result.players if p.team_id == team_id)
    return players if len(players) == ROSTER_SIZE else None


def latest_lineup(
    matches: Iterable[Match], source: str, team_id: str, as_of: datetime
) -> frozenset[str] | None:
    """Ultimo quinteto conhecido em as_of. None se nao houver."""
    known = [
        match for match in matches
        if match.source == source and match.available_at <= as_of
        and team_id in (match.team_a.source_id, match.team_b.source_id)
    ]
    for match in sorted(known, key=lambda m: m.started_at, reverse=True):
        for result in reversed(match.maps):
            players = lineup(result, team_id)
            if players is not None:
                return players
    return None
