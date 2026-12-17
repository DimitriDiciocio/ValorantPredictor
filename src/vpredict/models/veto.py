"""Previsao de picks e bans pelo comportamento historico.

HEURISTICA NAO VALIDADA. Combina o habito da equipe com o sinal de forca dado
pelos bans dos adversarios; ainda nao usa desempenho no mapa nem o lado.
Mapa sem historico tem peso neutro, nunca zero.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import accumulate

from vpredict.features.mappool import MapPool
from vpredict.features.vetohistory import MapCounts, TeamVetoHistory
from vpredict.models.monte_carlo import RandomManager
from vpredict.models.veto_rules import VetoFormat

PRIOR_SERIES = 3.0  # series "imaginarias" com a taxa esperada; nao calibrado
BLEND = 0.5  # peso do sinal de forca contra o habito; nao calibrado
EMPTY = MapCounts()


@dataclass(frozen=True)
class VetoPrediction:
    position: int
    action: str
    actor: int | None  # 0 = abre o veto, 1 = a outra, None = decider
    map_name: str
    probability: float  # chance desta escolha NESTE passo
    alternatives: tuple[tuple[str, float], ...]


def _base_rates(fmt: VetoFormat) -> tuple[float, float]:
    """Taxa esperada de ban e de pick de uma equipe por mapa."""
    own = [s for s in fmt.steps if s.actor == 0]
    return (sum(s.action == "ban" for s in own) / fmt.pool_size,
            sum(s.action == "pick" for s in own) / fmt.pool_size)


def _ratio(count: float, available: float, base: float) -> float:
    """Taxa suavizada dividida pela esperada; 1,0 e neutro."""
    return ((count + PRIOR_SERIES * base) / (available + PRIOR_SERIES)) / base


def action_distribution(
    action: str, actor: TeamVetoHistory, other: TeamVetoHistory,
    remaining: Sequence[str], fmt: VetoFormat, blend: float = BLEND,
) -> dict[str, float]:
    base_ban, base_pick = _base_rates(fmt)
    scores = {}
    for name in remaining:
        mine = actor.counts.get(name.casefold(), EMPTY)
        theirs = other.counts.get(name.casefold(), EMPTY)
        if action == "ban":  # evito o que nao gosto e o que o rival domina
            habit = _ratio(mine.banned, mine.available, base_ban)
            signal = _ratio(theirs.banned_against, theirs.available, base_ban)
        else:  # escolho o que gosto e o que os rivais costumam banir contra mim
            habit = _ratio(mine.picked, mine.available, base_pick)
            signal = _ratio(mine.banned_against, mine.available, base_ban)
        scores[name] = (1 - blend) * habit + blend * signal
    total = sum(scores.values())
    return {name: score / total for name, score in scores.items()}


def _walk(
    fmt: VetoFormat, pool: MapPool,
    histories: tuple[TeamVetoHistory, TeamVetoHistory],
    choose: Callable[[dict[str, float]], str],
) -> list[VetoPrediction]:
    if len(pool.maps) != fmt.pool_size:
        raise ValueError(
            f"{fmt.name} precisa de {fmt.pool_size} mapas na pool, "
            f"mas ha {len(pool.maps)}")
    remaining = list(pool.maps)
    result = []
    for position, step in enumerate(fmt.steps, 1):
        if step.action == "decider":
            result.append(VetoPrediction(
                position, "decider", None, remaining.pop(), 1.0, ()))
            continue
        distribution = action_distribution(
            step.action, histories[step.actor], histories[1 - step.actor],
            remaining, fmt)
        chosen = choose(distribution)
        remaining.remove(chosen)
        others = sorted(((m, p) for m, p in distribution.items() if m != chosen),
                        key=lambda item: (-item[1], item[0]))[:3]
        result.append(VetoPrediction(
            position, step.action, step.actor, chosen,
            distribution[chosen], tuple(others)))
    return result


def predict_veto(fmt, pool, histories) -> list[VetoPrediction]:
    """Escolha mais provavel em cada passo (empates: ordem alfabetica)."""
    return _walk(fmt, pool, histories,
                 lambda dist: max(sorted(dist), key=lambda m: dist[m]))


def sample_veto(
    manager: RandomManager, fmt, pool, histories
) -> list[VetoPrediction]:
    """Uma sequencia legal sorteada; usada pelas simulacoes de serie."""
    def choose(distribution: dict[str, float]) -> str:
        options = sorted(distribution)
        return manager.choose(
            options, list(accumulate(distribution[m] for m in options)))
    return _walk(fmt, pool, histories, choose)
