"""Todos os dados aqui sao FICTICIOS."""

from dataclasses import replace
from datetime import timedelta

import pytest

from vpredict.cli import main
from vpredict.demo import (
    START, VETO_MAPS, fictional_veto_matches, veto_preferences,
)
from vpredict.domain.validation import validate_match
from vpredict.features.mappool import explicit_pool, infer_pool
from vpredict.features.vetohistory import TeamVetoHistory, veto_history
from vpredict.models.monte_carlo import RandomManager
from vpredict.models.veto import action_distribution, predict_veto, sample_veto
from vpredict.models.veto_rules import BO3, BO5, conformity

MATCHES = fictional_veto_matches()
NOW = max(match.available_at for match in MATCHES)
POOL = explicit_pool(VETO_MAPS)
EMPTY = (TeamVetoHistory(), TeamVetoHistory())


def test_demo_vetoes_are_valid_and_follow_bo3():
    for match in MATCHES:
        validate_match(match)
    assert conformity(MATCHES, BO3) == (300, 300)
    assert conformity(MATCHES, BO5) == (0, 0)


def test_wrong_order_does_not_conform():
    broken = replace(MATCHES[0], vetoes=MATCHES[0].vetoes[1:])
    assert conformity([broken], BO3) == (0, 1)


def test_pool_from_vetoes_includes_maps_never_played():
    one = MATCHES[:1]
    played = {result.map_name for result in one[0].maps}
    pool = infer_pool(one, "ficticio", "demo", NOW, 7)
    assert len(pool.maps) == 7 and len(played) < 7
    assert pool.source == "vetos_do_evento" and not pool.confirmed


def test_pool_without_vetoes_is_low_confidence():
    bare = [replace(m, vetoes=()) for m in MATCHES[:3]]
    pool = infer_pool(bare, "ficticio", "demo", NOW, 7)
    assert pool.source == "mapas_jogados_do_evento"
    assert pool.confidence == 0.3 and not pool.confirmed


def test_pool_needs_known_matches():
    with pytest.raises(ValueError, match="--pool"):
        infer_pool(MATCHES, "ficticio", "demo", START - timedelta(days=1), 7)
    with pytest.raises(ValueError):
        explicit_pool(["Um", "um"])


def test_unseen_maps_are_neutral_not_zero():
    dist = action_distribution("ban", *EMPTY, POOL.maps, BO3)
    assert sum(dist.values()) == pytest.approx(1)
    assert all(p == pytest.approx(1 / 7) for p in dist.values())


def test_prediction_is_a_legal_veto():
    history = tuple(veto_history(MATCHES, "ficticio", t, NOW) for t in ("A", "B"))
    result = predict_veto(BO3, POOL, history)
    assert [(s.action, s.actor) for s in result] == [
        (step.action, step.actor) for step in BO3.steps]
    assert sorted(s.map_name for s in result) == sorted(POOL.maps)
    assert result[-1].probability == 1.0


def test_pool_size_must_match_format():
    with pytest.raises(ValueError, match="mapas na pool"):
        predict_veto(BO3, explicit_pool(["A", "B", "C"]), EMPTY)
    assert len(predict_veto(BO5, POOL, EMPTY)) == 7


def test_future_series_do_not_change_history():
    cut = MATCHES[199].available_at
    assert (veto_history(MATCHES, "ficticio", "A", cut)
            == veto_history(MATCHES[:200], "ficticio", "A", cut))


def test_hidden_map_preferences_are_recovered():
    likes = veto_preferences()
    hits = 0
    for team, preferences in likes.items():
        counts = veto_history(MATCHES, "ficticio", team, NOW).counts
        favourite = max(counts, key=lambda k: counts[k].picked / counts[k].available)
        top3 = sorted(preferences, key=preferences.get, reverse=True)[:3]
        hits += favourite in {name.casefold() for name in top3}
    assert hits >= 6  # criterio fixado antes de rodar


def test_sampling_is_reproducible_and_follows_the_distribution():
    history = tuple(veto_history(MATCHES, "ficticio", t, NOW) for t in ("A", "B"))
    assert (sample_veto(RandomManager(1), BO3, POOL, history)
            == sample_veto(RandomManager(1), BO3, POOL, history))
    expected = action_distribution("ban", *history, POOL.maps, BO3)
    manager = RandomManager(5)
    total = 4000
    seen = {name: 0 for name in POOL.maps}
    for _ in range(total):
        seen[sample_veto(manager, BO3, POOL, history)[0].map_name] += 1
    for name, probability in expected.items():
        assert seen[name] / total == pytest.approx(probability, abs=0.03)


def test_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    args = ["predict-veto", "--team-a", "Time A", "--team-b", "Time D"]
    assert main(args) == 1
    assert main(args + ["--demo", "--debug"]) == 0
    out = capsys.readouterr().out
    assert "INFERIDA" in out and "Decider" in out
    assert main(args + ["--demo", "--pool", "A,B,C"]) == 1
