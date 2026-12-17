"""Todos os dados aqui sao FICTICIOS."""

import math
from dataclasses import replace
from datetime import timedelta

import pytest

from vpredict.cli import main
from vpredict.demo import fictional_matches
from vpredict.domain.validation import validate_match
from vpredict.models.elo import Elo
from vpredict.validation.metrics import accuracy, brier_score, log_loss
from vpredict.validation.replay import replay


def test_metrics_on_known_values():
    pairs = [(0.8, True), (0.4, True)]
    assert accuracy(pairs) == 0.5
    assert brier_score(pairs) == pytest.approx((0.04 + 0.36) / 2)
    assert log_loss(pairs) == pytest.approx(-(math.log(0.8) + math.log(0.4)) / 2)
    assert accuracy([(0.5, True)]) == 0.5


def test_metrics_refuse_empty_input():
    with pytest.raises(ValueError):
        brier_score([])


def test_elo_update_is_symmetric():
    match = fictional_matches(1)[0]
    elo = Elo(k=32)
    elo.update(match)
    a = elo.rating("ficticio", match.team_a.source_id)
    b = elo.rating("ficticio", match.team_b.source_id)
    assert abs(a - 1500) == pytest.approx(16)
    assert a + b == pytest.approx(3000)
    assert (a > b) is match.team_a_won


def test_first_prediction_is_a_coin_flip():
    first = replay(fictional_matches(5), Elo())[0]
    assert first.probability_a == 0.5
    assert not first.both_had_history


def test_future_results_never_change_past_predictions():
    matches = fictional_matches(40)
    full = replay(matches, Elo())
    truncated = replay(matches[:20], Elo())
    assert full[:20] == truncated


def test_unfinished_match_is_not_used():
    first = fictional_matches(1)[0]
    overlapping = replace(
        first, source_id="0001",
        started_at=first.started_at + timedelta(hours=1),
        ended_at=first.started_at + timedelta(hours=3),
    )
    assert replay([first, overlapping], Elo())[1].probability_a == 0.5


def test_input_order_does_not_matter():
    matches = fictional_matches(30)
    assert replay(matches, Elo()) == replay(list(reversed(matches)), Elo())


def test_demo_matches_are_valid_and_reproducible():
    matches = fictional_matches()
    for match in matches:
        validate_match(match)
    assert matches == fictional_matches()


def test_validate_commands(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    assert main(["validate", "elo"]) == 1
    assert main(["validate", "demo"]) == 0
    assert "FICTICIOS" in capsys.readouterr().out
    assert main(["validate", "demo", "--k", "0"]) == 1
    assert not (tmp_path / "vpredict.db").exists()
