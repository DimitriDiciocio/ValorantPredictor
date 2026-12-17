"""Sem rede: transporte e clientes sao falsos. A chave abaixo e inventada."""

import json
from datetime import datetime, timezone

import pytest

from vpredict.cli import main
from vpredict.sources.grid_client import GridClient, GridError, load_api_key
from vpredict.sources.grid_probe import run_probe

KEY = "chave-falsa-123"


def make_client(responses, sleeps=None):
    calls = []

    def transport(url, headers, body, timeout):
        calls.append(headers)
        return responses.pop(0)

    sleeps = [] if sleeps is None else sleeps
    client = GridClient(KEY, "http://x", retries=2, transport=transport,
                        sleep=sleeps.append)
    return client, calls, sleeps


def test_key_comes_from_environment_or_env_file(tmp_path):
    assert load_api_key({"GRID_API_KEY": " abc "}) == "abc"
    env_file = tmp_path / ".env"
    env_file.write_text("# comentario\nGRID_API_KEY='xyz'\n", encoding="utf-8")
    assert load_api_key({}, env_file) == "xyz"
    with pytest.raises(GridError, match=".env"):
        load_api_key({}, tmp_path / "nao_existe")


def test_query_sends_the_key_header_and_returns_data():
    client, calls, _ = make_client([(200, {}, '{"data": {"ok": 1}}')])
    assert client.query("{ ok }")["data"] == {"ok": 1}
    assert calls[0]["x-api-key"] == KEY


def test_retries_with_retry_after_then_succeeds():
    client, calls, sleeps = make_client([
        (429, {"Retry-After": "7"}, "slow down"), (200, {}, '{"data": {}}')])
    client.query("{ ok }")
    assert len(calls) == 2 and 7.0 in sleeps


def test_gives_up_after_retries_and_never_leaks_the_key():
    client, _, _ = make_client([(503, {}, f"falha {KEY}")] * 3)
    with pytest.raises(GridError) as error:
        client.query("{ ok }")
    assert KEY not in str(error.value) and "503" in str(error.value)


def test_graphql_errors_and_network_errors_are_reported():
    client, _, _ = make_client([(200, {}, '{"errors": [{"message": "negado"}]}')])
    with pytest.raises(GridError, match="negado"):
        client.query("{ ok }")

    def broken(url, headers, body, timeout):
        raise OSError("sem rede")

    offline = GridClient(KEY, "http://x", retries=1, transport=broken,
                         sleep=lambda s: None)
    with pytest.raises(GridError, match="sem conexao"):
        offline.query("{ ok }")


SCHEMA = {"data": {"__schema": {"queryType": {"name": "Query"}, "types": [
    {"kind": "OBJECT", "name": "Query", "inputFields": None, "enumValues": None,
     "fields": [
         {"name": "titles", "args": [], "type": {"kind": "LIST", "name": None,
                                                 "ofType": {"kind": "OBJECT", "name": "Title"}}},
         {"name": "allSeries", "type": {"kind": "OBJECT", "name": "SeriesConnection"},
          "args": [{"name": "first", "type": {"kind": "SCALAR", "name": "Int"}},
                   {"name": "filter", "type": {"kind": "INPUT_OBJECT", "name": "SeriesFilter"}}]}]},
    {"kind": "OBJECT", "name": "SeriesConnection", "inputFields": None,
     "enumValues": None, "fields": [{"name": "edges", "args": [],
                                     "type": {"kind": "SCALAR", "name": "X"}}]},
    {"kind": "INPUT_OBJECT", "name": "SeriesFilter", "fields": None, "enumValues": None,
     "inputFields": [{"name": "titleId", "type": {"kind": "SCALAR", "name": "ID"}},
                     {"name": "startTimeScheduled", "type": {"kind": "SCALAR", "name": "X"}}]},
]}}}


class Fake:
    def __init__(self, rules):
        self.rules, self.sent = rules, []

    def query(self, query, variables=None):
        self.sent.append((query, variables))
        for needle, reply in self.rules:
            if needle in query:
                if isinstance(reply, Exception):
                    raise reply
                return reply
        raise GridError("sem resposta")


NOW = datetime(2026, 12, 17, tzinfo=timezone.utc)


def test_probe_writes_report_and_schema_files(tmp_path):
    central = Fake([
        ("__schema", SCHEMA),
        ("titles", {"data": {"titles": [{"id": "6", "name": "VALORANT"}]}}),
        ("allSeries", {"data": {"allSeries": {"edges": [
            {"node": {"id": "99", "startTimeScheduled": "2026-11-01T00:00:00Z"}}]}}}),
    ])
    state = Fake([("__schema", SCHEMA),
                  ("seriesState", {"data": {"seriesState": {"finished": True}}})])
    report = run_probe(central, state, tmp_path, NOW)
    assert report["id_titulo_valorant"] == "6" and report["ids_de_series"] == ["99"]
    query, variables = central.sent[-1]
    assert variables == {"filter": {"titleId": "6",
                                    "startTimeScheduled": {"gte": "2026-06-20T00:00:00Z"}}}
    assert 'seriesState(id: "99")' in state.sent[-1][0]
    for name in ("schema_central_data.json", "schema_series_state.json",
                 "grid_probe_report.json"):
        assert (tmp_path / name).exists()
    assert "titleId" in json.dumps(report)


def test_probe_records_errors_instead_of_crashing(tmp_path):
    broken = Fake([("__schema", GridError("introspeccao desligada")),
                   ("titles", GridError("nao autorizado"))])
    report = run_probe(broken, broken, tmp_path, NOW)
    assert "introspeccao" in report["central_data_esquema"]["erro"]
    assert report["id_titulo_valorant"] is None
    assert (tmp_path / "grid_probe_report.json").exists()


def test_command_without_key(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("GRID_API_KEY", raising=False)
    monkeypatch.setenv("VPREDICT_ENV_FILE", str(tmp_path / "nao_existe"))
    monkeypatch.setenv("VPREDICT_DATA_DIR", str(tmp_path))
    assert main(["grid", "probe"]) == 1
    assert ".env" in capsys.readouterr().out
