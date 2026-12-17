"""Peso de cada mapa do historico: elenco x recencia.

Patch, torneio e adversario entram em etapas posteriores.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from vpredict.domain.models import MapResult, Match
from vpredict.features.roster import ROSTER_SIZE, lineup


@dataclass(frozen=True)
class WeightConfig:
    four_players: float = 0.6  # valor inicial, ainda nao calibrado
    half_life_days: float = 90.0  # idem

    def __post_init__(self) -> None:
        if not 0 <= self.four_players <= 1:
            raise ValueError("four_players precisa estar entre 0 e 1")
        if self.half_life_days <= 0:
            raise ValueError("half_life_days precisa ser positivo")


@dataclass(frozen=True)
class WeightedMap:
    match: Match
    result: MapResult
    is_team_a: bool  # a equipe analisada e a "A" nesse registro
    roster_weight: float
    recency_weight: float

    @property
    def weight(self) -> float:
        return self.roster_weight * self.recency_weight


@dataclass(frozen=True)
class Sample:
    maps: tuple[WeightedMap, ...]  # somente mapas com peso maior que zero
    ignored_other_roster: int  # 3 ou menos jogadores em comum
    ignored_missing_lineup: int  # dado incompleto

    @property
    def total_weight(self) -> float:
        return sum(item.weight for item in self.maps)

    @property
    def effective_size(self) -> float:
        return effective_sample_size([item.weight for item in self.maps])


def roster_weight(common_players: int, config: WeightConfig) -> float:
    if common_players == ROSTER_SIZE:
        return 1.0
    if common_players == ROSTER_SIZE - 1:
        return config.four_players
    return 0.0


def recency_weight(age_days: float, config: WeightConfig) -> float:
    if age_days < 0:
        raise ValueError("partida no futuro em relacao a as_of")
    return 0.5 ** (age_days / config.half_life_days)


def effective_sample_size(weights: Sequence[float]) -> float:
    """Formula de Kish: cai quando poucos mapas concentram o peso."""
    squares = sum(w * w for w in weights)
    return sum(weights) ** 2 / squares if squares else 0.0


def team_sample(
    matches: Iterable[Match],
    source: str,
    team_id: str,
    roster: frozenset[str],
    as_of: datetime,
    config: WeightConfig = WeightConfig(),
) -> Sample:
    """Mapas da equipe conhecidos em as_of, avaliados um a um."""
    if len(roster) != ROSTER_SIZE:
        raise ValueError("o elenco analisado precisa ter 5 jogadores")
    used, other_roster, missing = [], 0, 0
    for match in sorted(matches, key=lambda m: (m.started_at, m.source_id)):
        teams = (match.team_a.source_id, match.team_b.source_id)
        if match.source != source or team_id not in teams:
            continue
        if match.available_at > as_of:
            continue
        age_days = (as_of - match.started_at).total_seconds() / 86400
        for result in match.maps:
            players = lineup(result, team_id)
            if players is None:
                missing += 1
                continue
            similarity = roster_weight(len(players & roster), config)
            if similarity == 0:
                other_roster += 1
                continue
            used.append(WeightedMap(
                match, result, team_id == teams[0],
                similarity, recency_weight(age_days, config),
            ))
    return Sample(tuple(used), other_roster, missing)
