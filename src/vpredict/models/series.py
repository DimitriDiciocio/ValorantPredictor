"""Calculo exato de uma serie com mapas independentes, em ordem fixa."""

from collections.abc import Sequence

SeriesScore = tuple[int, int]  # mapas vencidos por (A, B)


def check_format(total_maps: int) -> int:
    """Retorna quantas vitorias fecham a serie."""
    if total_maps not in (1, 3, 5):
        raise ValueError("informe 1, 3 ou 5 mapas (BO1, BO3 ou BO5)")
    return total_maps // 2 + 1


def exact_series(win_chances: Sequence[float]) -> dict[SeriesScore, float]:
    """win_chances[i] e a chance de A vencer o mapa i."""
    needed = check_format(len(win_chances))
    states: dict[SeriesScore, float] = {(0, 0): 1.0}
    final: dict[SeriesScore, float] = {}
    for chance in win_chances:
        following: dict[SeriesScore, float] = {}
        for (a, b), probability in states.items():
            for score, step in (((a + 1, b), chance), ((a, b + 1), 1 - chance)):
                target = final if needed in score else following
                target[score] = target.get(score, 0.0) + probability * step
        states = following
    return final


def series_win_a(scores: dict[SeriesScore, float]) -> float:
    return sum(p for (a, b), p in scores.items() if a > b)
