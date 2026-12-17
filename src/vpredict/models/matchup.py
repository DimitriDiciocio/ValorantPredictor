"""Junta a forca das duas equipes em chances por round e placares."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from vpredict.domain.models import Match
from vpredict.features.rounds import (
    SideStrength, logistic, logit, map_attack_rates, raw_strengths, team_strength,
)
from vpredict.features.roster import latest_lineup
from vpredict.features.teams import TeamKey
from vpredict.features.weights import Sample, WeightConfig, team_sample
from vpredict.models.map_score import MapOdds, map_odds


@dataclass(frozen=True)
class MapPrediction:
    map_name: str
    attack_a: float  # chance de A vencer um round atacando
    defense_a: float
    odds: MapOdds
    strength_a: SideStrength
    strength_b: SideStrength
    sample_a: Sample
    sample_b: Sample


def predict_map(
    matches: Sequence[Match], team_a: TeamKey, team_b: TeamKey,
    map_name: str, as_of: datetime, config: WeightConfig = WeightConfig(),
    adjust_opponents: bool = False,
) -> MapPrediction:
    if team_a[0] != team_b[0]:
        raise ValueError("as equipes vem de fontes diferentes")
    if team_a == team_b:
        raise ValueError("escolha duas equipes diferentes")
    samples = []
    for source, team_id in (team_a, team_b):
        roster = latest_lineup(matches, source, team_id, as_of)
        if roster is None:
            raise ValueError(f"sem quinteto conhecido para a equipe {team_id}")
        samples.append(team_sample(
            matches, source, team_id, roster, as_of, config))

    rates = map_attack_rates(matches, as_of, config)
    opponents = (raw_strengths(matches, as_of, rates, config)
                 if adjust_opponents else None)
    a = team_strength(samples[0], map_name, rates, opponents)
    b = team_strength(samples[1], map_name, rates, opponents)
    base = rates.get(map_name.casefold(), 0.5)
    attack = logistic(logit(base) + a.attack - b.defense)
    defense = logistic(logit(1 - base) + a.defense - b.attack)
    return MapPrediction(map_name, attack, defense, map_odds(attack, defense),
                         a, b, samples[0], samples[1])
