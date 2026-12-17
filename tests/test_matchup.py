"""Todos os dados aqui sao FICTICIOS."""

from dataclasses import replace

import pytest

from vpredict.cli import main
from vpredict.demo import MAP_ATTACK, fictional_detailed_matches
from vpredict.domain.validation import validate_match
from vpredict.features.rounds import map_attack_rates, side_rounds
from vpredict.features.teams import resolve_team
from vpredict.models.matchup import predict_map

MATCHES = fictional_detailed_matches()
NOW = max(match.available_at for match in MATCHES)
A, H = ("ficticio", "A"), ("ficticio", "H")


def test_demo_data_is_valid():
    for match in MATCHES:
        validate_match(match)


def test_side_rounds_cover_the_whole_map():
    result = MATCHES[0].maps[0]
    attack, defense = side_rounds(result, True)
    assert attack[0] + defense[0] == result.score_a
    assert attack[1] + defense[1] == result.score_a + result.score_b
    assert side_rounds(replace(result, attack_a=None), True) is None


def test_map_side_bias_is_recovered():
    rates = map_attack_rates(MATCHES, NOW)
    for name, true_rate in MAP_ATTACK.items():
        assert rates[name.casefold()] == pytest.approx(true_rate, abs=0.05)


def test_stronger_team_is_favourite():
    assert predict_map(MATCHES, A, H, "Mapa 2", NOW).odds.win_a > 0.6


def test_swapping_teams_mirrors_prediction():
    first = predict_map(MATCHES, A, H, "Mapa 1", NOW)
    second = predict_map(MATCHES, H, A, "Mapa 1", NOW)
    assert first.odds.win_a == pytest.approx(1 - second.odds.win_a)


def test_future_matches_do_not_change_prediction():
    cut = MATCHES[199].available_at
    with_future = predict_map(MATCHES, A, H, "Mapa 1", cut)
    without = predict_map(MATCHES[:200], A, H, "Mapa 1", cut)
    assert with_future == without


def test_unknown_map_is_flagged_not_zero():
    prediction = predict_map(MATCHES, A, H, "Mapa Novo", NOW)
    assert prediction.strength_a.maps_on_this_map == 0
    assert prediction.odds.win_a > 0.5  # usa a forca geral


def test_team_names():
    assert resolve_team(MATCHES, "time a") == A
    with pytest.raises(ValueError, match="Candidatas"):
        resolve_team(MATCHES, "Time")


def test_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    args = ["predict-map", "--team-a", "Time A", "--team-b", "Time H",
            "--map", "Mapa 1"]
    assert main(args) == 1
    assert main(args + ["--demo"]) == 0
    assert "FICTICIOS" in capsys.readouterr().out
