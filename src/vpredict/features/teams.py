"""Localiza equipes pelo nome, sem escolher em silencio entre homonimas."""

from collections.abc import Iterable

from vpredict.domain.models import Match

TeamKey = tuple[str, str]  # (fonte, id na fonte)


def resolve_team(matches: Iterable[Match], name: str) -> TeamKey:
    found: dict[TeamKey, str] = {}
    for match in matches:
        for team in (match.team_a, match.team_b):
            found[(match.source, team.source_id)] = team.name
    wanted = name.strip().casefold()
    exact = [key for key, value in found.items() if value.casefold() == wanted]
    if len(exact) == 1:
        return exact[0]
    similar = sorted(
        f"{value} [{source}:{team_id}]"
        for (source, team_id), value in found.items()
        if wanted and wanted in value.casefold()
    )
    problem = "nome ambiguo" if len(exact) > 1 else "equipe nao encontrada"
    hint = f". Candidatas: {', '.join(similar)}" if similar else ""
    raise ValueError(f"{problem}: '{name}'{hint}")
