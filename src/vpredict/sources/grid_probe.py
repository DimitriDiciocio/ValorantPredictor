"""Sondagem do acesso GRID: baixa a descricao dos dados e testa consultas simples.

Nada aqui grava a chave. O relatorio resultante pode ser compartilhado.
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from vpredict.sources.grid_client import GridError

INTROSPECTION = """
query Introspection { __schema { queryType { name } types {
  kind name
  fields { name args { name type { ...Ref } } type { ...Ref } }
  inputFields { name type { ...Ref } }
  enumValues { name }
} } }
fragment Ref on __Type { kind name ofType { kind name ofType { kind name
  ofType { kind name ofType { kind name } } } } }
"""


def type_text(ref: dict) -> str:
    kind, name, inner = ref.get("kind"), ref.get("name"), ref.get("ofType")
    if kind == "NON_NULL":
        return f"{type_text(inner)}!"
    if kind == "LIST":
        return f"[{type_text(inner)}]"
    return name or "?"


def named(ref: dict) -> str | None:
    while ref and not ref.get("name"):
        ref = ref.get("ofType")
    return ref.get("name") if ref else None


def index_schema(payload: dict) -> tuple[dict[str, dict], str]:
    schema = payload["data"]["__schema"]
    return {t["name"]: t for t in schema["types"]}, schema["queryType"]["name"]


def root_fields(types: dict[str, dict], root: str) -> dict[str, dict[str, str]]:
    return {
        field["name"]: {a["name"]: type_text(a["type"]) for a in field["args"]}
        for field in types[root]["fields"] or []
    }


def _series_query(types, root, title_id, since):
    """Monta a consulta de series a partir do que o esquema declara, ou None."""
    field = next((f for f in types[root]["fields"] if f["name"] == "allSeries"), None)
    if field is None:
        return None
    args = {a["name"]: a for a in field["args"]}
    filters = {}
    filter_type = None
    if "filter" in args:
        filter_type = type_text(args["filter"]["type"])
        input_type = types.get(named(args["filter"]["type"]), {})
        names = {f["name"] for f in input_type.get("inputFields") or []}
        if "titleId" in names:
            filters["titleId"] = title_id
        elif "titleIds" in names:
            filters["titleIds"] = [title_id]
        if "startTimeScheduled" in names:
            filters["startTimeScheduled"] = {"gte": since}
    node = ("id startTimeScheduled tournament { name } title { nameShortened } "
            "teams { baseInfo { name } }")
    result_type = types.get(named(field["type"]), {})
    result_fields = {f["name"] for f in result_type.get("fields") or []}
    body = f"edges {{ node {{ {node} }} }}" if "edges" in result_fields else node
    paging = "first: 20, " if "first" in args else ""
    variable = f"($filter: {filter_type})" if filter_type else ""
    use = "filter: $filter" if filter_type else ""
    text = f"query Series{variable} {{ allSeries({paging}{use}) {{ {body} }} }}"
    return text, ({"filter": filters} if filter_type else {})


def _series_ids(data) -> list[str]:
    found = []
    if isinstance(data, dict):
        if "id" in data and "startTimeScheduled" in data:
            found.append(str(data["id"]))
        for value in data.values():
            found += _series_ids(value)
    elif isinstance(data, list):
        for value in data:
            found += _series_ids(value)
    return found


def _try(report: dict, key: str, action):
    try:
        report[key] = action()
    except (GridError, KeyError, TypeError, ValueError) as error:
        report[key] = {"erro": str(error)}


def run_probe(central, state, out_dir: Path, now: datetime) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"gerado_em": now.isoformat(timespec="seconds")}
    types, root = {}, ""

    def introspect(client, filename):
        payload = client.query(INTROSPECTION)
        (out_dir / filename).write_text(
            json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return payload

    def central_schema():
        nonlocal types, root
        payload = introspect(central, "schema_central_data.json")
        types, root = index_schema(payload)
        return {"campos": root_fields(types, root), "tipos": len(types)}

    _try(report, "central_data_esquema", central_schema)
    _try(report, "titulos", lambda: central.query("{ titles { id name } }")["data"])

    title_id = None
    titles = report["titulos"]
    if isinstance(titles, dict) and isinstance(titles.get("titles"), list):
        title_id = next((str(t["id"]) for t in titles["titles"]
                         if "valorant" in str(t.get("name", "")).casefold()), None)
    report["id_titulo_valorant"] = title_id

    ids: list[str] = []

    def series():
        if not (title_id and types):
            raise ValueError("sem titulo VALORANT ou sem esquema da Central Data")
        built = _series_query(types, root, title_id,
                              (now - timedelta(days=180)).strftime("%Y-%m-%dT00:00:00Z"))
        if built is None:
            raise ValueError("a Central Data nao tem allSeries")
        text, variables = built
        data = central.query(text, variables)["data"]
        ids.extend(_series_ids(data))
        return {"consulta": text, "variaveis": variables, "resposta": data}

    _try(report, "series_valorant_ultimos_180_dias", series)
    report["ids_de_series"] = ids[:5]

    def state_schema():
        payload = introspect(state, "schema_series_state.json")
        state_types, state_root = index_schema(payload)
        return {"campos": root_fields(state_types, state_root),
                "tipos": len(state_types)}

    _try(report, "series_state_esquema", state_schema)
    if ids:
        query = (f'{{ seriesState(id: "{ids[0]}") '
                 "{ id startedAt started finished } }")
        _try(report, "series_state_exemplo", lambda: {
            "consulta": query, "resposta": state.query(query)["data"]})
    (out_dir / "grid_probe_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
