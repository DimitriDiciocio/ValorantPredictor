"""Taxas de round por mapa e lado, com encolhimento para a media.

Ainda nao ajusta pela forca do adversario nem pelo patch.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from vpredict.domain.models import MapResult, Match
from vpredict.features.teams import TeamKey
from vpredict.features.weights import Sample, WeightConfig, recency_weight

# Rounds "imaginarios" na media. Valor inicial, ainda nao calibrado.
PRIOR_ROUNDS = 100.0


def logit(p: float) -> float:
    return math.log(p / (1 - p))


def logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def side_rounds(result: MapResult, is_team_a: bool):
    """((vencidos, jogados) no ataque, na defesa), ou None se faltar dado."""
    values = (result.attack_a, result.defense_a, result.attack_b, result.defense_b)
    if any(value is None for value in values):
        return None
    attack_a, defense_a, attack_b, defense_b = values
    if is_team_a:
        return (attack_a, attack_a + defense_b), (defense_a, defense_a + attack_b)
    return (attack_b, attack_b + defense_a), (defense_b, defense_b + attack_a)


def map_attack_rates(
    matches: Iterable[Match], as_of: datetime, config: WeightConfig = WeightConfig()
) -> dict[str, float]:
    """Vantagem media de quem ataca em cada mapa, considerando todas as equipes."""
    totals: dict[str, list[float]] = {}
    for match in matches:
        if match.available_at > as_of:
            continue
        age = (as_of - match.started_at).total_seconds() / 86400
        weight = recency_weight(age, config)
        for result in match.maps:
            for is_team_a in (True, False):
                sides = side_rounds(result, is_team_a)
                if sides is None:
                    continue
                won, played = sides[0]
                total = totals.setdefault(result.map_name.casefold(), [0.0, 0.0])
                total[0] += weight * won
                total[1] += weight * played
    return {
        name: (won + PRIOR_ROUNDS / 2) / (played + PRIOR_ROUNDS)
        for name, (won, played) in totals.items()
    }


def raw_strengths(
    matches: Iterable[Match], as_of: datetime,
    attack_rates: dict[str, float], config: WeightConfig = WeightConfig(),
) -> dict[TeamKey, tuple[float, float]]:
    """(ataque, defesa) de cada equipe em log-odds, SEM ajustar por adversario.

    Este e o unico nivel de analise de adversarios: a forca bruta de quem foi
    enfrentado, sem percorrer o historico dos adversarios dele.
    """
    acc: dict[TeamKey, list[list[float]]] = {}
    for match in matches:
        if match.available_at > as_of:
            continue
        age = (as_of - match.started_at).total_seconds() / 86400
        weight = recency_weight(age, config)
        for result in match.maps:
            rate = attack_rates.get(result.map_name.casefold(), 0.5)
            for team, is_team_a in ((match.team_a, True), (match.team_b, False)):
                sides = side_rounds(result, is_team_a)
                if sides is None:
                    continue
                entry = acc.setdefault(
                    (match.source, team.source_id), [[0.0] * 3, [0.0] * 3])
                for side in (0, 1):
                    wins, rounds = sides[side]
                    base = rate if side == 0 else 1 - rate
                    entry[side][0] += weight * wins
                    entry[side][1] += weight * rounds * base
                    entry[side][2] += weight * rounds
    half = PRIOR_ROUNDS / 2
    return {
        key: tuple(
            logit((won + half) / (played + PRIOR_ROUNDS))
            - logit((expected + half) / (played + PRIOR_ROUNDS))
            for won, expected, played in sides
        )
        for key, sides in acc.items()
    }


@dataclass(frozen=True)
class SideStrength:
    """Quanto a equipe esta acima (+) ou abaixo (-) da media, em log-odds."""

    attack: float
    defense: float
    maps_on_this_map: int
    maps_total: int
    maps_without_sides: int


def team_strength(
    sample: Sample, map_name: str, attack_rates: dict[str, float],
    opponents: dict[TeamKey, tuple[float, float]] | None = None,
) -> SideStrength:
    """Dois niveis: geral da equipe e, a partir dele, o mapa pedido.

    Com `opponents`, o round esperado de cada mapa antigo considera a forca
    bruta do adversario daquele mapa.
    """
    wanted = map_name.casefold()
    usable = [
        (item, sides) for item in sample.maps
        if (sides := side_rounds(item.result, item.is_team_a)) is not None
    ]
    half = PRIOR_ROUNDS / 2
    deltas = []
    for side in (0, 1):  # 0 = ataque, 1 = defesa
        def baseline(name: str) -> float:
            rate = attack_rates.get(name, 0.5)
            return rate if side == 0 else 1 - rate

        rows = []
        won = expected = played = 0.0
        for item, sides in usable:
            name = item.result.map_name.casefold()
            wins, rounds = sides[side]
            chance = baseline(name)
            if opponents is not None:
                match = item.match
                other = match.team_b if item.is_team_a else match.team_a
                strength = opponents.get((match.source, other.source_id))
                if strength is not None:  # defesa dele vs meu ataque, e vice-versa
                    chance = logistic(logit(chance) - strength[1 - side])
            won += item.weight * wins
            expected += item.weight * rounds * chance
            played += item.weight * rounds
            rows.append((item.weight, name, wins, rounds, chance))

        general = (logit((won + half) / (played + PRIOR_ROUNDS))
                   - logit((expected + half) / (played + PRIOR_ROUNDS)))
        map_won = map_played = map_expected = 0.0
        for weight, name, wins, rounds, chance in rows:
            if name == wanted:
                map_won += weight * wins
                map_played += weight * rounds
                map_expected += weight * rounds * logistic(logit(chance) + general)
        prior = (map_expected / map_played if map_played
                 else logistic(logit(baseline(wanted)) + general))
        rate = (map_won + PRIOR_ROUNDS * prior) / (map_played + PRIOR_ROUNDS)
        deltas.append(general + logit(rate) - logit(prior))
    return SideStrength(
        attack=deltas[0],
        defense=deltas[1],
        maps_on_this_map=sum(
            item.result.map_name.casefold() == wanted for item, _ in usable
        ),
        maps_total=len(usable),
        maps_without_sides=len(sample.maps) - len(usable),
    )
