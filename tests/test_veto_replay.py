"""Todos os dados aqui sao FICTICIOS."""

import pytest

from vpredict.cli import main
from vpredict.demo import fictional_veto_matches
from vpredict.validation.veto_replay import log_loss_difference, replay_vetoes

MATCHES = fictional_veto_matches()


def test_steps_are_evaluated_or_counted():
    evaluations, skipped = replay_vetoes(MATCHES)
    assert len(evaluations) + skipped == 300 * 6
    assert skipped > 0  # nas primeiras series ainda nao ha historico
    assert all(0 < i.model < 1 and 0 < i.frequency < 1 for i in evaluations)


def test_future_series_never_change_past_evaluations():
    full, _ = replay_vetoes(MATCHES)
    truncated, _ = replay_vetoes(MATCHES[:150])
    assert full[:len(truncated)] == truncated


def test_wrong_format_is_skipped_not_evaluated():
    odd = [m.__class__(**{**m.__dict__, "best_of": 5}) for m in MATCHES[:20]]
    evaluations, skipped = replay_vetoes(odd)
    assert evaluations == [] and skipped == 20 * 6


def test_interval_is_reproducible_and_ordered():
    evaluations, _ = replay_vetoes(MATCHES)
    result = log_loss_difference(evaluations, "model", "uniform")
    assert result == log_loss_difference(evaluations, "model", "uniform")
    assert result[1] <= result[0] <= result[2]
    with pytest.raises(ValueError):
        log_loss_difference([], "model", "uniform")


def test_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    assert main(["validate", "veto"]) == 1
    assert main(["validate", "veto", "--demo"]) == 0
    assert "So frequencia" in capsys.readouterr().out
