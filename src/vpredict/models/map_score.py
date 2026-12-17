"""Distribuicao exata do placar de um mapa a partir das chances por round.

Regras: troca de lado apos 12 rounds, vitoria com 13; em 12x12, overtime em
pares (um round em cada lado) ate alguem abrir 2 de vantagem.
Simplificacao: rounds independentes (a economia nao e modelada).
"""

from dataclasses import dataclass

HALF = 12
TARGET = 13


@dataclass(frozen=True)
class MapOdds:
    """Todos os placares sao do ponto de vista (equipe A, equipe B)."""

    regulation: dict[tuple[int, int], float]  # 13x0..13x11 e 0x13..11x13
    overtime_a: float  # A vence no overtime
    overtime_b: float

    @property
    def win_a(self) -> float:
        return self.overtime_a + sum(
            p for (a, b), p in self.regulation.items() if a > b
        )

    @property
    def overtime(self) -> float:
        return self.overtime_a + self.overtime_b


def _from_side(attack: float, defense: float, a_starts_attacking: bool) -> MapOdds:
    states = {(0, 0): 1.0}
    regulation: dict[tuple[int, int], float] = {}
    tie = 0.0
    for played in range(2 * HALF):
        attacking = (played < HALF) == a_starts_attacking
        chance = attack if attacking else defense
        following: dict[tuple[int, int], float] = {}
        for (a, b), probability in states.items():
            for score, step in (((a + 1, b), chance), ((a, b + 1), 1 - chance)):
                value = probability * step
                if TARGET in score:
                    regulation[score] = regulation.get(score, 0.0) + value
                elif score == (HALF, HALF):
                    tie += value
                else:
                    following[score] = following.get(score, 0.0) + value
        states = following

    wins_pair = attack * defense
    loses_pair = (1 - attack) * (1 - defense)
    share = wins_pair / (wins_pair + loses_pair)
    return MapOdds(regulation, tie * share, tie * (1 - share))


def map_odds(
    attack: float, defense: float, a_starts_attacking: bool | None = None
) -> MapOdds:
    """attack/defense: chance de A vencer um round atacando/defendendo.

    Sem o lado inicial (None), faz a media dos dois casos.
    """
    if not (0 < attack < 1 and 0 < defense < 1):
        raise ValueError("as chances precisam estar entre 0 e 1, sem os extremos")
    if a_starts_attacking is not None:
        return _from_side(attack, defense, a_starts_attacking)
    first = _from_side(attack, defense, True)
    second = _from_side(attack, defense, False)
    scores = first.regulation.keys() | second.regulation.keys()
    return MapOdds(
        {s: (first.regulation.get(s, 0) + second.regulation.get(s, 0)) / 2
         for s in scores},
        (first.overtime_a + second.overtime_a) / 2,
        (first.overtime_b + second.overtime_b) / 2,
    )
