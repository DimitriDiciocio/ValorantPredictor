"""Historico de vetos de uma equipe, contando a oportunidade real de cada mapa."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime

from vpredict.domain.models import Match
from vpredict.features.weights import WeightConfig, recency_weight


@dataclass
class MapCounts:
    """Contagens ponderadas por recencia, por mapa."""

    available: float = 0.0  # series em que o mapa estava na mesa
    banned: float = 0.0  # a equipe baniu
    picked: float = 0.0  # a equipe escolheu
    banned_against: float = 0.0  # adversarios baniram ao enfrentar a equipe
    picked_against: float = 0.0


@dataclass(frozen=True)
class TeamVetoHistory:
    counts: dict[str, MapCounts] = field(default_factory=dict)  # chave: nome em minusculas
    series: int = 0


def veto_history(
    matches: Iterable[Match], source: str, team_id: str, as_of: datetime,
    config: WeightConfig = WeightConfig(),
) -> TeamVetoHistory:
    counts: dict[str, MapCounts] = {}
    series = 0
    for match in matches:
        teams = (match.team_a.source_id, match.team_b.source_id)
        if (match.source != source or team_id not in teams
                or match.available_at > as_of or not match.vetoes):
            continue
        weight = recency_weight(
            (as_of - match.started_at).total_seconds() / 86400, config)
        series += 1
        for veto in match.vetoes:
            entry = counts.setdefault(veto.map_name.casefold(), MapCounts())
            entry.available += weight
            if veto.action == "decider":
                continue
            mine = veto.team_id == team_id
            if veto.action == "ban":
                if mine:
                    entry.banned += weight
                else:
                    entry.banned_against += weight
            elif mine:
                entry.picked += weight
            else:
                entry.picked_against += weight
    return TeamVetoHistory(counts, series)
