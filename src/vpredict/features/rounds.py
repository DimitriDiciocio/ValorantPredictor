"""Taxas de round por mapa e lado, com encolhimento para a media.

Ainda nao ajusta pela forca do adversario nem pelo patch.
"""

import math
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

from vpredict.domain.models import MapResult, Match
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


@dataclass(frozen=True)
class SideStrength:
    """Quanto a equipe esta acima (+) ou abaixo (-) da media, em log-odds."""

    attack: float
    defense: float
    maps_on_this_map: int
    maps_total: int
    maps_without_sides: int


def team_strength(
    sample: Sample, map_name: str, attack_rates: dict[str, float]
) -> SideStrength:
    """Dois niveis: geral da equipe e, a partir dele, o mapa pedido."""
    wanted = map_name.casefold()
    deltas = []
    usable = [
        (item, sides) for item in sample.maps
        if (sides := side_rounds(item.result, item.is_team_a)) is not None
    ]
    for side in (0, 1):  # 0 = ataque, 1 = defesa
        def baseline(name: str) -> float:
            rate = attack_rates.get(name, 0.5)
            return rate if side == 0 else 1 - rate

        won = expected = played = 0.0
        map_won = map_played = 0.0
        for item, sides in usable:
            name = item.result.map_name.casefold()
            wins, rounds = sides[side]
            won += item.weight * wins
            expected += item.weight * rounds * baseline(name)
            played += item.weight * rounds
            if name == wanted:
                map_won += item.weight * wins
                map_played += item.weight * rounds

        half = PRIOR_ROUNDS / 2
        general = (logit((won + half) / (played + PRIOR_ROUNDS))
                   - logit((expected + half) / (played + PRIOR_ROUNDS)))
        base = baseline(wanted)
        prior = logistic(logit(base) + general)
        rate = (map_won + PRIOR_ROUNDS * prior) / (map_played + PRIOR_ROUNDS)
        deltas.append(logit(rate) - logit(base))
    return SideStrength(
        attack=deltas[0],
        defense=deltas[1],
        maps_on_this_map=sum(
            item.result.map_name.casefold() == wanted for item, _ in usable
        ),
        maps_total=len(usable),
        maps_without_sides=len(sample.maps) - len(usable),
    )
