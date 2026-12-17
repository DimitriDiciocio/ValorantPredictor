"""Walk-forward por mapa: modelo de rounds contra um Elo por mapa."""

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from vpredict.domain.models import Match
from vpredict.features.roster import latest_lineup
from vpredict.models.elo import DEFAULT_K, Elo
from vpredict.models.matchup import predict_map


@dataclass(frozen=True)
class MapComparison:
    match_id: str
    map_number: int
    rounds_model: float  # chance de A vencer o mapa
    elo: float
    a_won: bool


def replay_maps(
    matches: Iterable[Match], k: float = DEFAULT_K
) -> tuple[list[MapComparison], int]:
    """Retorna as previsoes e quantos mapas nao puderam ser previstos.

    Os dois modelos sao avaliados exatamente nos mesmos mapas.
    """
    matches = sorted(matches, key=lambda m: (m.started_at, m.source_id))
    known = sorted(matches, key=lambda m: (m.available_at, m.source_id))
    elo = Elo(k)
    learned = skipped = 0
    predictions = []
    for match in matches:
        while (learned < len(known)
               and known[learned].available_at <= match.started_at):
            past = known[learned]
            for result in past.maps:
                elo.update_result(
                    past.source, past.team_a.source_id, past.team_b.source_id,
                    result.score_a > result.score_b)
            learned += 1
        history = known[:learned]
        a = (match.source, match.team_a.source_id)
        b = (match.source, match.team_b.source_id)
        if any(latest_lineup(history, *team, match.started_at) is None
               for team in (a, b)):
            skipped += len(match.maps)
            continue
        for result in match.maps:
            model = predict_map(history, a, b, result.map_name, match.started_at)
            predictions.append(MapComparison(
                match.source_id, result.number, model.odds.win_a,
                elo.predict(match.source, a[1], b[1]),
                result.score_a > result.score_b,
            ))
    return predictions, skipped


def clustered_difference(
    predictions: Sequence[MapComparison],
) -> tuple[float, float]:
    """Diferenca media de Brier (rounds - Elo) e margem de 95%.

    Mapas da mesma serie nao sao independentes, entao a margem agrupa por serie.
    Margem infinita quando ha menos de duas series.
    """
    if not predictions:
        raise ValueError("nenhuma previsao para comparar")
    differences: dict[str, list[float]] = {}
    for p in predictions:
        value = (p.rounds_model - p.a_won) ** 2 - (p.elo - p.a_won) ** 2
        differences.setdefault(p.match_id, []).append(value)
    total = len(predictions)
    mean = sum(map(sum, differences.values())) / total
    groups = len(differences)
    if groups < 2:
        return mean, math.inf
    spread = sum((sum(v) - mean * len(v)) ** 2 for v in differences.values())
    error = math.sqrt(spread * groups / (groups - 1)) / total
    return mean, 1.96 * error
