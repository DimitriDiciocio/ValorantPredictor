"""As chances usadas aqui sao inventadas."""

import pytest

from vpredict.cli import main
from vpredict.models.map_score import map_odds
from vpredict.models.monte_carlo import simulate_series
from vpredict.models.series import exact_series, series_win_a

MAPS = [map_odds(0.50, 0.55), map_odds(0.45, 0.52), map_odds(0.55, 0.53)]


def test_exact_bo3_matches_hand_calculation():
    scores = exact_series([0.6, 0.5, 0.7])
    assert scores[(2, 0)] == pytest.approx(0.6 * 0.5)
    assert scores[(0, 2)] == pytest.approx(0.4 * 0.5)
    assert sum(scores.values()) == pytest.approx(1)
    assert set(scores) == {(2, 0), (2, 1), (1, 2), (0, 2)}


def test_bo5_has_six_possible_scores():
    scores = exact_series([0.5] * 5)
    assert len(scores) == 6
    assert series_win_a(scores) == pytest.approx(0.5)


@pytest.mark.parametrize("total", [0, 2, 4, 7])
def test_invalid_formats_are_rejected(total):
    with pytest.raises(ValueError):
        exact_series([0.5] * total)


def test_simulation_agrees_with_exact_calculation():
    exact = exact_series([odds.win_a for odds in MAPS])
    result = simulate_series(MAPS, iterations=50_000, seed=7)
    for score, probability in exact.items():
        assert result.scores[score] == pytest.approx(probability, abs=0.01)
    assert result.map_played[:2] == [1.0, 1.0]
    assert result.map_played[2] == pytest.approx(
        exact[(2, 1)] + exact[(1, 2)], abs=0.01)


def test_same_seed_gives_same_result():
    first = simulate_series(MAPS, iterations=2_000, seed=1)
    assert first == simulate_series(MAPS, iterations=2_000, seed=1)
    assert first != simulate_series(MAPS, iterations=2_000, seed=2)


def test_command(capsys):
    args = ["series", "--iterations", "1000"]
    for spec in ("Um:0.5:0.55", "Dois:0.45:0.52", "Tres:0.55:0.53"):
        args += ["--map", spec]
    assert main(args) == 0
    assert "BO3" in capsys.readouterr().out
    assert main(["series", "--map", "Um:0.5"]) == 1
    assert main(["series", "--map", "Um:0.5:0.5", "--map", "um:0.5:0.5",
                 "--map", "Tres:0.5:0.5"]) == 1
