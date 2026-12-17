"""Map pool de um evento. Nunca assume que mapa nao jogado esta fora da pool."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime

from vpredict.domain.models import Match


@dataclass(frozen=True)
class MapPool:
    maps: tuple[str, ...]
    source: str  # "informado", "vetos_do_evento" ou "mapas_jogados_do_evento"
    confidence: float  # heuristica simples, ver infer_pool
    confirmed: bool
    reference_date: datetime | None = None


def explicit_pool(names: Sequence[str]) -> MapPool:
    cleaned = [name.strip() for name in names if name.strip()]
    if len({name.casefold() for name in cleaned}) != len(cleaned):
        raise ValueError("mapa repetido na pool")
    return MapPool(tuple(sorted(cleaned)), "informado", 1.0, True)


def infer_pool(
    matches: Iterable[Match], source: str, event_id: str,
    as_of: datetime, expected_size: int,
) -> MapPool:
    """Reconstroi a pool a partir do que ja se sabia do evento em as_of.

    Vetos mostram tambem os mapas banidos em todas as series; mapas jogados nao.
    Confianca: 0,9 se os vetos fecham o tamanho esperado, 0,5 se nao fecham,
    0,3 se so ha mapas jogados. Sempre inferida (confirmed=False).
    """
    known = [
        m for m in matches
        if m.source == source and m.event.source_id == event_id
        and m.available_at <= as_of
    ]
    names: dict[str, str] = {}
    for match in known:
        for veto in match.vetoes:
            names.setdefault(veto.map_name.casefold(), veto.map_name)
    origin, confidence = "vetos_do_evento", 0.5
    if names:
        confidence = 0.9 if len(names) == expected_size else 0.5
    else:
        origin, confidence = "mapas_jogados_do_evento", 0.3
        for match in known:
            for result in match.maps:
                names.setdefault(result.map_name.casefold(), result.map_name)
    if not names:
        raise ValueError(
            "nenhuma partida conhecida deste evento; informe a pool com --pool")
    return MapPool(
        tuple(sorted(names.values())), origin, confidence, False,
        max(m.started_at for m in known),
    )
