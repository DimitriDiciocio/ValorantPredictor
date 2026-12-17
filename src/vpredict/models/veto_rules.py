"""Regras de veto configuraveis. Os padroes abaixo sao SUPOSICOES comuns do
circuito, ainda nao verificadas na fonte real: use `conformity` para conferir.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from vpredict.domain.models import Match


@dataclass(frozen=True)
class VetoStep:
    actor: int | None  # 0 = equipe que abre o veto, 1 = a outra, None = decider
    action: str  # "ban", "pick" ou "decider"


@dataclass(frozen=True)
class VetoFormat:
    name: str
    best_of: int
    steps: tuple[VetoStep, ...]

    @property
    def pool_size(self) -> int:
        return len(self.steps)


def _format(name: str, best_of: int, spec: str) -> VetoFormat:
    codes = {"b": "ban", "p": "pick"}
    steps = tuple(
        VetoStep(None, "decider") if token == "d"
        else VetoStep(int(token[0]), codes[token[1]])
        for token in spec.split()
    )
    return VetoFormat(name, best_of, steps)


BO3 = _format("BO3", 3, "0b 1b 0p 1p 0b 1b d")
BO5 = _format("BO5", 5, "0b 1b 0p 1p 0p 1p d")
FORMATS = {3: BO3, 5: BO5}


def conforms(match: Match, fmt: VetoFormat) -> bool:
    vetoes = match.vetoes
    teams = {match.team_a.source_id, match.team_b.source_id}
    if len(vetoes) != len(fmt.steps) or vetoes[0].team_id not in teams:
        return False
    first = vetoes[0].team_id
    other = (teams - {first}).pop()
    for veto, step in zip(vetoes, fmt.steps):
        if veto.action != step.action:
            return False
        expected = None if step.actor is None else (first if step.actor == 0 else other)
        if veto.team_id != expected:
            return False
    return True


def conformity(matches: Iterable[Match], fmt: VetoFormat) -> tuple[int, int]:
    """(series que seguem o formato, series com vetos registrados) do mesmo BO."""
    relevant = [m for m in matches if m.vetoes and m.best_of == fmt.best_of]
    return sum(conforms(m, fmt) for m in relevant), len(relevant)
