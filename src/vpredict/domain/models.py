"""Tipos puros, sem banco e sem rede. None significa dado indisponivel."""

from dataclasses import dataclass
from datetime import datetime, timedelta

# Sem horario de termino, o resultado so conta como conhecido apos esta margem.
UNKNOWN_END_MARGIN = timedelta(hours=12)


@dataclass(frozen=True)
class Team:
    source_id: str
    name: str


@dataclass(frozen=True)
class Event:
    source_id: str
    name: str


@dataclass(frozen=True)
class VetoAction:
    order: int
    action: str  # "ban", "pick" ou "decider"
    map_name: str
    team_id: str | None = None  # o decider nao tem equipe


@dataclass(frozen=True)
class PlayerStats:
    player_id: str
    player_name: str
    team_id: str
    agent: str | None = None
    rating: float | None = None
    acs: float | None = None
    adr: float | None = None
    kast: float | None = None  # porcentagem, 0 a 100
    kills: int | None = None
    deaths: int | None = None
    assists: int | None = None
    first_kills: int | None = None
    first_deaths: int | None = None
    headshot_pct: float | None = None  # porcentagem, 0 a 100


@dataclass(frozen=True)
class MapResult:
    number: int
    map_name: str
    score_a: int
    score_b: int
    picked_by: str | None = None
    attack_a: int | None = None  # rounds vencidos no ataque
    defense_a: int | None = None
    attack_b: int | None = None
    defense_b: int | None = None
    players: tuple[PlayerStats, ...] = ()


@dataclass(frozen=True)
class Match:
    source: str
    source_id: str
    started_at: datetime
    best_of: int
    team_a: Team
    team_b: Team
    event: Event
    collected_at: datetime
    maps: tuple[MapResult, ...]
    vetoes: tuple[VetoAction, ...] = ()
    ended_at: datetime | None = None
    stage: str | None = None
    patch: str | None = None

    @property
    def available_at(self) -> datetime:
        """Momento a partir do qual o resultado pode ser usado."""
        return self.ended_at or self.started_at + UNKNOWN_END_MARGIN

    @property
    def team_a_won(self) -> bool:
        wins_a = sum(result.score_a > result.score_b for result in self.maps)
        return wins_a > len(self.maps) - wins_a
