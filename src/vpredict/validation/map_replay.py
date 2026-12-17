"""Walk-forward por mapa: modelo de rounds contra um Elo por mapa.

Os dois preveem exatamente os mesmos mapas, so com o que se sabia antes.
"""

import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from vpredict.domain.models import Match
from vpredict.models.elo import Elo
from vpredict.models.map_score import MapOdds
from vpredict.models.matchup import predict_map


@dataclass(frozen=True)
class MapEvaluation:
    match_id: str
    map_name: str
    model: float  # chance de A vencer, segundo o modelo de rounds
    model_adjusted: float  # idem, com ajuste pela forca do adversario
    elo: float
    team_a_won: bool
    expected_margin: float  # rounds de A menos rounds de B (modelo sem ajuste)
    expected_margin_adjusted: float
    actual_margin: int


def expected_margin(odds: MapOdds) -> float:
    regulation = sum((a - b) * p for (a, b), p in odds.regulation.items())
    return regulation + 2 * (odds.overtime_a - odds.overtime_b)


def replay_maps(matches: Iterable[Match]) -> tuple[list[MapEvaluation], int]:
    """Retorna as avaliacoes e quantos mapas ficaram sem previsao."""
    matches = list(matches)
    known = sorted(matches, key=lambda m: (m.available_at, m.source_id))
    elo = Elo()
    learned = 0
    evaluations, skipped = [], 0
    for match in sorted(matches, key=lambda m: (m.started_at, m.source_id)):
        while learned < len(known) and known[learned].available_at <= match.started_at:
            done = known[learned]
            for result in done.maps:
                elo.update_result(
                    done.source, done.team_a.source_id, done.team_b.source_id,
                    result.score_a > result.score_b)
            learned += 1
        a = (match.source, match.team_a.source_id)
        b = (match.source, match.team_b.source_id)
        for result in match.maps:
            try:
                prediction = predict_map(
                    known[:learned], a, b, result.map_name, match.started_at)
            except ValueError:  # equipe ainda sem quinteto conhecido
                skipped += 1
                continue
            adjusted = predict_map(
                known[:learned], a, b, result.map_name, match.started_at,
                adjust_opponents=True)
            evaluations.append(MapEvaluation(
                match_id=match.source_id,
                map_name=result.map_name,
                model=prediction.odds.win_a,
                model_adjusted=adjusted.odds.win_a,
                elo=elo.predict(match.source, a[1], b[1]),
                team_a_won=result.score_a > result.score_b,
                expected_margin=expected_margin(prediction.odds),
                expected_margin_adjusted=expected_margin(adjusted.odds),
                actual_margin=result.score_a - result.score_b,
            ))
    return evaluations, skipped


def brier_difference_interval(
    evaluations: Sequence[MapEvaluation], samples: int = 2000, seed: int = 42,
    first: str = "model", second: str = "elo",
) -> tuple[float, float, float]:
    """(Brier de `first` - Brier de `second`, limite inferior, superior) de 95%.

    Reamostra series inteiras, pois mapas da mesma serie nao sao independentes.
    Negativo significa que `first` foi melhor.
    """
    if not evaluations:
        raise ValueError("nenhuma previsao para avaliar")
    series: dict[str, list[float]] = {}
    for item in evaluations:
        total = series.setdefault(item.match_id, [0.0, 0])
        total[0] += ((getattr(item, first) - item.team_a_won) ** 2
                     - (getattr(item, second) - item.team_a_won) ** 2)
        total[1] += 1
    groups = list(series.values())
    observed = sum(g[0] for g in groups) / sum(g[1] for g in groups)
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        drawn = rng.choices(groups, k=len(groups))
        means.append(sum(g[0] for g in drawn) / sum(g[1] for g in drawn))
    means.sort()
    return observed, means[int(samples * 0.025)], means[int(samples * 0.975) - 1]
