"""Walk-forward do veto: cada serie e avaliada so com o que se sabia antes.

Compara o modelo com (1) so a frequencia propria da equipe e (2) sorteio
uniforme. Em cada passo o historico real da serie e usado ("teacher forcing"),
e a pool e a da propria serie: isola o preditor de veto do inferidor de pool.
"""

import math
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from vpredict.domain.models import Match
from vpredict.features.vetohistory import veto_history
from vpredict.models.veto import action_distribution
from vpredict.models.veto_rules import FORMATS, conforms

MIN_SERIES = 10  # series previas de cada equipe para avaliar um veto; nao calibrado
METHODS = ("model", "frequency", "uniform")


@dataclass(frozen=True)
class VetoEvaluation:
    match_id: str
    action: str  # "ban" ou "pick"
    model: float  # probabilidade dada a escolha que realmente aconteceu
    frequency: float
    uniform: float
    model_top1: bool
    frequency_top1: bool
    uniform_top1: float  # chance esperada de acertar sorteando: 1 / mapas restantes


def _top1(distribution: dict[str, float], chosen: str) -> bool:
    return max(sorted(distribution), key=lambda m: distribution[m]) == chosen


def replay_vetoes(
    matches: Iterable[Match], min_series: int = MIN_SERIES
) -> tuple[list[VetoEvaluation], int]:
    """Retorna as avaliacoes e quantos passos ficaram de fora."""
    ordered = sorted((m for m in matches if m.vetoes),
                     key=lambda m: (m.started_at, m.source_id))
    evaluations, skipped = [], 0
    for match in ordered:
        fmt = FORMATS.get(match.best_of)
        actions = sum(v.action != "decider" for v in match.vetoes)
        if fmt is None or not conforms(match, fmt):
            skipped += actions
            continue
        first = match.vetoes[0].team_id
        other = next(t.source_id for t in (match.team_a, match.team_b)
                     if t.source_id != first)
        histories = tuple(
            veto_history(ordered, match.source, team, match.started_at)
            for team in (first, other))
        if min(h.series for h in histories) < min_series:
            skipped += actions
            continue
        remaining = [v.map_name for v in match.vetoes]
        for step, veto in zip(fmt.steps, match.vetoes):
            if step.action == "decider":
                continue
            args = (step.action, histories[step.actor],
                    histories[1 - step.actor], remaining, fmt)
            model = action_distribution(*args)
            frequency = action_distribution(*args, blend=0.0)
            chosen = veto.map_name
            evaluations.append(VetoEvaluation(
                match.source_id, step.action, model[chosen], frequency[chosen],
                1 / len(remaining), _top1(model, chosen),
                _top1(frequency, chosen), 1 / len(remaining)))
            remaining.remove(chosen)
    return evaluations, skipped


def log_loss_difference(
    evaluations: Sequence[VetoEvaluation], first: str, second: str,
    samples: int = 2000, seed: int = 42,
) -> tuple[float, float, float]:
    """(log loss de `first` - de `second`, inferior, superior) de 95%, por passo.

    Reamostra series inteiras. Negativo significa que `first` foi melhor.
    """
    if not evaluations:
        raise ValueError("nenhuma previsao para avaliar")
    series: dict[str, list[float]] = {}
    for item in evaluations:
        entry = series.setdefault(item.match_id, [0.0, 0])
        entry[0] += math.log(getattr(item, second)) - math.log(getattr(item, first))
        entry[1] += 1
    groups = list(series.values())
    observed = sum(g[0] for g in groups) / sum(g[1] for g in groups)
    rng = random.Random(seed)
    means = sorted(
        sum(g[0] for g in drawn) / sum(g[1] for g in drawn)
        for drawn in (rng.choices(groups, k=len(groups)) for _ in range(samples)))
    return observed, means[int(samples * 0.025)], means[int(samples * 0.975) - 1]
