"""As chances usadas aqui sao inventadas."""

import random

import pytest

from vpredict.cli import main
from vpredict.domain.validation import is_valid_score
from vpredict.models.map_score import map_odds


def test_probabilities_add_up_to_one():
    odds = map_odds(0.47, 0.58)
    assert sum(odds.regulation.values()) + odds.overtime == pytest.approx(1)


def test_every_regulation_score_is_legal():
    scores = map_odds(0.5, 0.5).regulation
    assert len(scores) == 24
    assert all(is_valid_score(*score) for score in scores)


def test_equal_teams_are_fifty_fifty():
    assert map_odds(0.5, 0.5).win_a == pytest.approx(0.5)


def test_swapping_teams_mirrors_the_result():
    a = map_odds(0.55, 0.60, a_starts_attacking=True)
    b = map_odds(1 - 0.60, 1 - 0.55, a_starts_attacking=False)
    assert a.win_a == pytest.approx(1 - b.win_a)
    assert a.regulation[(13, 7)] == pytest.approx(b.regulation[(7, 13)])


def test_shutout_matches_hand_calculation():
    odds = map_odds(0.6, 0.7, a_starts_attacking=True)
    assert odds.regulation[(13, 0)] == pytest.approx(0.6**12 * 0.7)


def test_matches_round_by_round_simulation():
    attack, defense = 0.46, 0.60
    rng = random.Random(1)
    wins = overtimes = 0
    total = 40_000
    for _ in range(total):
        a = b = played = 0
        while not (max(a, b) >= 13 and abs(a - b) >= 2):
            if played < 24:
                attacking = played < 12
            else:
                attacking = played % 2 == 0
            if rng.random() < (attack if attacking else defense):
                a += 1
            else:
                b += 1
            played += 1
        wins += a > b
        overtimes += played > 24
    odds = map_odds(attack, defense, a_starts_attacking=True)
    assert wins / total == pytest.approx(odds.win_a, abs=0.01)
    assert overtimes / total == pytest.approx(odds.overtime, abs=0.01)


@pytest.mark.parametrize("attack, defense", [(0, 0.5), (0.5, 1), (55, 50)])
def test_invalid_chances_are_rejected(attack, defense):
    with pytest.raises(ValueError):
        map_odds(attack, defense)


def test_command(capsys):
    assert main(["map-odds", "--attack", "0.5", "--defense", "0.55"]) == 0
    assert "Vitoria A" in capsys.readouterr().out
    assert main(["map-odds", "--attack", "55", "--defense", "0.5"]) == 1
