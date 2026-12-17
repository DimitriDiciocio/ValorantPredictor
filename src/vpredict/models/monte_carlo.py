"""Simulacao de series. As distribuicoes sao calculadas antes das iteracoes."""

import math
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

from vpredict.models.map_score import MapOdds
from vpredict.models.series import SeriesScore, check_format

OVERTIME_A = "OT A"
OVERTIME_B = "OT B"


class RandomManager:
    """Unica origem de numeros aleatorios: mesma seed, mesmo resultado."""

    def __init__(self, seed: int) -> None:
        self.seed = seed
        self._random = random.Random(seed)

    def choose(self, options: list, cumulative: list[float]):
        return self._random.choices(options, cum_weights=cumulative)[0]


@dataclass(frozen=True)
class SimulationResult:
    iterations: int
    scores: dict[SeriesScore, float]
    map_played: list[float]  # fracao das series em que o mapa foi jogado
    map_results: list[dict]  # resultados do mapa, quando jogado

    @property
    def win_a(self) -> float:
        return sum(p for (a, b), p in self.scores.items() if a > b)

    @property
    def margin(self) -> float:
        """Meia largura do intervalo de 95%.

        Mede so o ruido da simulacao, nao a incerteza das chances por round.
        """
        p = self.win_a
        return 1.96 * math.sqrt(p * (1 - p) / self.iterations)


def _table(odds: MapOdds) -> tuple[list, list[float]]:
    outcomes = sorted(odds.regulation.items())
    outcomes += [(OVERTIME_A, odds.overtime_a), (OVERTIME_B, odds.overtime_b)]
    return [o for o, _ in outcomes], list(accumulate(p for _, p in outcomes))


def _a_won(outcome) -> bool:
    if isinstance(outcome, str):
        return outcome == OVERTIME_A
    return outcome[0] > outcome[1]


def simulate_series(
    maps: Sequence[MapOdds], iterations: int = 100_000, seed: int = 42
) -> SimulationResult:
    needed = check_format(len(maps))
    if iterations < 1:
        raise ValueError("iterations precisa ser pelo menos 1")
    manager = RandomManager(seed)
    tables = [_table(odds) for odds in maps]
    scores: Counter = Counter()
    results = [Counter() for _ in maps]
    for _ in range(iterations):
        a = b = 0
        for index, (outcomes, cumulative) in enumerate(tables):
            outcome = manager.choose(outcomes, cumulative)
            results[index][outcome] += 1
            if _a_won(outcome):
                a += 1
            else:
                b += 1
            if needed in (a, b):
                break
        scores[(a, b)] += 1

    played = [sum(counter.values()) for counter in results]
    return SimulationResult(
        iterations=iterations,
        scores={s: n / iterations for s, n in scores.items()},
        map_played=[n / iterations for n in played],
        map_results=[
            {o: n / total for o, n in counter.items()} if total else {}
            for counter, total in zip(results, played)
        ],
    )
