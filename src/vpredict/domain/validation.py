"""Regras que uma serie precisa cumprir antes de entrar no banco."""

from vpredict.domain.models import MapResult, Match


class InvalidMatch(ValueError):
    pass


def is_valid_score(score_a: int, score_b: int) -> bool:
    """13 rounds com ate 11 do perdedor, ou overtime vencido por 2."""
    high, low = max(score_a, score_b), min(score_a, score_b)
    if low < 0:
        return False
    if high == 13:
        return low <= 11
    return high > 13 and high - low == 2


def _check_map(result: MapResult, team_ids: set[str]) -> list[str]:
    label = f"mapa {result.number} ({result.map_name})"
    errors = []
    if not is_valid_score(result.score_a, result.score_b):
        errors.append(f"{label}: placar {result.score_a}x{result.score_b} impossivel")
    for side, attack, defense, total in (
        ("A", result.attack_a, result.defense_a, result.score_a),
        ("B", result.attack_b, result.defense_b, result.score_b),
    ):
        if attack is not None and defense is not None and attack + defense != total:
            errors.append(f"{label}: lados da equipe {side} nao somam {total}")
    if result.picked_by is not None and result.picked_by not in team_ids:
        errors.append(f"{label}: pick de equipe que nao esta na serie")
    player_ids = [player.player_id for player in result.players]
    if len(player_ids) != len(set(player_ids)):
        errors.append(f"{label}: jogador repetido")
    if any(player.team_id not in team_ids for player in result.players):
        errors.append(f"{label}: jogador de equipe que nao esta na serie")
    for team_id in team_ids:
        if sum(player.team_id == team_id for player in result.players) > 5:
            errors.append(f"{label}: mais de 5 jogadores em uma equipe")
    return errors


def validate_match(match: Match) -> None:
    """Levanta InvalidMatch listando todos os problemas encontrados."""
    errors = []
    team_ids = {match.team_a.source_id, match.team_b.source_id}
    if len(team_ids) != 2:
        errors.append("as duas equipes precisam ser diferentes")
    if match.best_of not in (1, 3, 5):
        errors.append(f"formato BO{match.best_of} nao suportado")
    for moment in (match.started_at, match.ended_at, match.collected_at):
        if moment is not None and moment.utcoffset() is None:
            errors.append("datas precisam ter fuso horario")
            break

    numbers = [result.number for result in match.maps]
    if numbers != list(range(1, len(numbers) + 1)):
        errors.append("mapas precisam estar numerados 1, 2, 3...")
    names = [result.map_name for result in match.maps]
    if len(names) != len(set(names)):
        errors.append("mapa repetido na serie")
    for result in match.maps:
        errors.extend(_check_map(result, team_ids))

    wins_a = sum(result.score_a > result.score_b for result in match.maps)
    wins_b = len(match.maps) - wins_a
    if max(wins_a, wins_b) != match.best_of // 2 + 1 or len(match.maps) > match.best_of:
        errors.append(f"resultado {wins_a}x{wins_b} nao fecha um BO{match.best_of}")

    orders = [veto.order for veto in match.vetoes]
    if orders != list(range(1, len(orders) + 1)):
        errors.append("vetos precisam estar numerados 1, 2, 3...")
    veto_maps = [veto.map_name for veto in match.vetoes]
    if len(veto_maps) != len(set(veto_maps)):
        errors.append("mapa repetido nos vetos")
    for veto in match.vetoes:
        if veto.action not in ("ban", "pick", "decider"):
            errors.append(f"acao de veto desconhecida: {veto.action}")
        elif veto.action != "decider" and veto.team_id not in team_ids:
            errors.append(f"veto {veto.order}: equipe ausente ou fora da serie")

    if errors:
        raise InvalidMatch("; ".join(errors))
