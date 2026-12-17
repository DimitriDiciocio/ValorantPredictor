"""Todos os dados aqui sao FICTICIOS."""

import pytest

from vpredict.cli import main
from vpredict.demo import fictional_detailed_matches
from vpredict.models.map_score import map_odds
from vpredict.validation.map_replay import (
    brier_difference_interval, expected_margin, replay_maps,
)

MATCHES = fictional_detailed_matches(60)


def test_every_map_is_evaluated_or_counted():
    evaluations, skipped = replay_maps(MATCHES)
    assert len(evaluations) + skipped == sum(len(m.maps) for m in MATCHES)
    assert skipped > 0  # no inicio nao ha historico


def test_future_results_never_change_past_evaluations():
    full, _ = replay_maps(MATCHES)
    truncated, _ = replay_maps(MATCHES[:30])
    assert full[:len(truncated)] == truncated


def test_first_match_of_the_history_is_not_predicted():
    evaluations, skipped = replay_maps(MATCHES[:1])
    assert evaluations == []
    assert skipped == len(MATCHES[0].maps)


def test_expected_margin_sign():
    assert expected_margin(map_odds(0.5, 0.5)) == pytest.approx(0)
    assert expected_margin(map_odds(0.6, 0.6)) > 0


def test_interval_contains_observed_and_is_reproducible():
    evaluations, _ = replay_maps(MATCHES)
    difference, low, high = brier_difference_interval(evaluations)
    assert low <= difference <= high
    assert brier_difference_interval(evaluations) == (difference, low, high)
    with pytest.raises(ValueError):
        brier_difference_interval([])


def test_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    assert main(["validate", "maps"]) == 1
    assert main(["validate", "maps", "--demo"]) == 0
    assert "Rounds + adversario - Rounds" in capsys.readouterr().out
