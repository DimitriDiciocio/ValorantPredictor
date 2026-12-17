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


def test_opponent_strengths_are_ordered():
    from vpredict.features.rounds import raw_strengths
    strengths = raw_strengths(MATCHES, NOW, map_attack_rates(MATCHES, NOW))
    total = {team[1]: sum(values) for team, values in strengths.items()}
    assert total["A"] > total["H"]


def test_strong_opponents_earn_more_credit_and_zero_shift_changes_nothing():
    from vpredict.features.roster import latest_lineup
    from vpredict.features.rounds import team_strength
    from vpredict.features.weights import team_sample
    rates = map_attack_rates(MATCHES, NOW)
    roster = latest_lineup(MATCHES, "ficticio", "A", NOW)
    sample = team_sample(MATCHES, "ficticio", "A", roster, NOW)
    teams = {(m.source, t.source_id) for m in MATCHES for t in (m.team_a, m.team_b)}
    plain = team_strength(sample, "Mapa 1", rates)
    neutral = team_strength(sample, "Mapa 1", rates, {t: (0.0, 0.0) for t in teams})
    tough = team_strength(sample, "Mapa 1", rates, {t: (0.5, 0.5) for t in teams})
    assert neutral.attack == pytest.approx(plain.attack)
    assert neutral.defense == pytest.approx(plain.defense)
    assert tough.attack > plain.attack and tough.defense > plain.defense


def test_adjusted_prediction_ignores_the_future():
    cut = MATCHES[199].available_at
    full = predict_map(MATCHES, A, H, "Mapa 1", cut, adjust_opponents=True)
    assert full == predict_map(MATCHES[:200], A, H, "Mapa 1", cut,
                               adjust_opponents=True)
    assert full.odds.win_a != predict_map(MATCHES, A, H, "Mapa 1", cut).odds.win_a
