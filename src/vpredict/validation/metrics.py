"""Metricas sobre pares (probabilidade prevista, aconteceu)."""

import math
from collections.abc import Sequence

Pairs = Sequence[tuple[float, bool]]
EPSILON = 1e-15  # evita log(0)


def _require(pairs: Pairs) -> None:
    if not pairs:
        raise ValueError("nenhuma previsao para avaliar")


def accuracy(pairs: Pairs) -> float:
    """Acerto do favorito. Uma previsao de 50% vale meio acerto."""
    _require(pairs)
    total = 0.0
    for probability, happened in pairs:
        if probability == 0.5:
            total += 0.5
        else:
            total += (probability > 0.5) == happened
    return total / len(pairs)


def brier_score(pairs: Pairs) -> float:
    """Menor e melhor. Sempre dizer 50% resulta em 0,25."""
    _require(pairs)
    return sum((p - happened) ** 2 for p, happened in pairs) / len(pairs)


def log_loss(pairs: Pairs) -> float:
    """Menor e melhor. Sempre dizer 50% resulta em 0,693."""
    _require(pairs)
    total = 0.0
    for probability, happened in pairs:
        chance = probability if happened else 1.0 - probability
        total -= math.log(max(chance, EPSILON))
    return total / len(pairs)
