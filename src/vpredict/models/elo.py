"""Elo por serie: a referencia minima que os proximos modelos devem superar.

Ignora de proposito mapas, placares e elencos.
"""

from vpredict.domain.models import Match

INITIAL_RATING = 1500.0
DEFAULT_K = 32.0  # valor inicial, ainda nao calibrado


class Elo:
    def __init__(self, k: float = DEFAULT_K) -> None:
        if k <= 0:
            raise ValueError("k precisa ser positivo")
        self.k = k
        self._ratings: dict[tuple[str, str], float] = {}

    def rating(self, source: str, team_id: str) -> float:
        return self._ratings.get((source, team_id), INITIAL_RATING)

    def has_history(self, source: str, team_id: str) -> bool:
        return (source, team_id) in self._ratings

    def predict(self, source: str, team_a_id: str, team_b_id: str) -> float:
        """Probabilidade de a equipe A vencer a serie."""
        difference = self.rating(source, team_b_id) - self.rating(source, team_a_id)
        return 1.0 / (1.0 + 10.0 ** (difference / 400.0))

    def update(self, match: Match) -> None:
        self.update_result(match.source, match.team_a.source_id,
                           match.team_b.source_id, match.team_a_won)

    def update_result(
        self, source: str, team_a_id: str, team_b_id: str, a_won: bool
    ) -> None:
        change = self.k * (a_won - self.predict(source, team_a_id, team_b_id))
        new_a = self.rating(source, team_a_id) + change
        new_b = self.rating(source, team_b_id) - change
        self._ratings[(source, team_a_id)] = new_a
        self._ratings[(source, team_b_id)] = new_b
