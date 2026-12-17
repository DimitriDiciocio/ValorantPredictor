"""Todos os dados aqui sao FICTICIOS."""

import math

import pytest

from vpredict.cli import main
from vpredict.demo import fictional_detailed_matches
from vpredict.validation.map_replay import (
    MapComparison, clustered_difference, replay_maps,
)

MATCHES = fictional_detailed_matches(60)


def test_every_map_is_predicted_or_counted():
    predictions, skipped = replay_maps(MATCHES)
    assert len(predictions) + skipped == sum(len(m.maps) for m in MATCHES)
    assert skipped > 0  # as primeiras series nao tem historico


def test_future_never_changes_the_past():
    full, _ = replay_maps(MATCHES)
    partial, _ = replay_maps(MATCHES[:30])
    assert full[:len(partial)] == partial


def test_clustered_difference():
    same = [MapComparison("s1", 1, 0.6, 0.6, True),
            MapComparison("s2", 1, 0.4, 0.4, True)]
    assert clustered_difference(same) == (0, 0)
    mean, margin = clustered_difference(
        [MapComparison("s1", 1, 0.8, 0.5, True)])
    assert mean == pytest.approx(0.04 - 0.25)
    assert margin == math.inf
    with pytest.raises(ValueError):
        clustered_difference([])


def test_command(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    assert main(["validate", "maps"]) == 1
    assert main(["validate", "maps-demo"]) == 0
    assert "Conclusao" in capsys.readouterr().out
