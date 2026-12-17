"""Walk-forward: cada serie e prevista so com o que ja se sabia quando comecou."""

from collections.abc import Iterable
from dataclasses import dataclass

from vpredict.domain.models import Match
from vpredict.models.elo import Elo


@dataclass(frozen=True)
class Prediction:
    match_id: str
    probability_a: float
    team_a_won: bool
    both_had_history: bool


def replay(matches: Iterable[Match], model: Elo) -> list[Prediction]:
    """O modelo precisa chegar vazio; ele aprende durante o replay."""
    matches = list(matches)
    known = sorted(matches, key=lambda m: (m.available_at, m.source_id))
    learned = 0
    predictions = []
    for match in sorted(matches, key=lambda m: (m.started_at, m.source_id)):
        while learned < len(known) and known[learned].available_at <= match.started_at:
            model.update(known[learned])
            learned += 1
        a, b = match.team_a.source_id, match.team_b.source_id
        predictions.append(Prediction(
            match_id=match.source_id,
            probability_a=model.predict(match.source, a, b),
            team_a_won=match.team_a_won,
            both_had_history=(model.has_history(match.source, a)
                              and model.has_history(match.source, b)),
        ))
    return predictions
