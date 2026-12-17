"""Partidas FICTICIAS para demonstrar e testar. Nunca vao para o banco."""

import random
from datetime import datetime, timedelta, timezone

from vpredict.domain.models import (
    Event, MapResult, Match, PlayerStats, Team, VetoAction,
)

START = datetime(2000, 1, 1, 12, tzinfo=timezone.utc)
# Forca escondida de cada equipe inventada; o modelo nao a enxerga.
STRENGTHS = {"A": 0.60, "B": 0.56, "C": 0.53, "D": 0.50,
             "E": 0.50, "F": 0.47, "G": 0.44, "H": 0.40}


def _play_map(rng: random.Random, round_chance: float) -> tuple[int, int]:
    a = b = 0
    while not ((a >= 13 or b >= 13) and abs(a - b) >= 2):
        if rng.random() < round_chance:
            a += 1
        else:
            b += 1
    return a, b


def fictional_matches(total: int = 300, seed: int = 42) -> list[Match]:
    rng = random.Random(seed)
    matches = []
    for number in range(total):
        first, second = rng.sample(sorted(STRENGTHS), 2)
        chance = 0.5 + (STRENGTHS[first] - STRENGTHS[second]) / 2
        maps, wins_a, wins_b = [], 0, 0
        while max(wins_a, wins_b) < 2:
            score_a, score_b = _play_map(rng, chance)
            wins_a += score_a > score_b
            wins_b += score_b > score_a
            maps.append(MapResult(len(maps) + 1, f"Mapa {len(maps) + 1}",
                                  score_a, score_b))
        start = START + timedelta(days=number)
        matches.append(Match(
            source="ficticio", source_id=f"{number:04d}", started_at=start,
            ended_at=start + timedelta(hours=2), collected_at=start,
            best_of=3, team_a=Team(first, f"Time {first}"),
            team_b=Team(second, f"Time {second}"),
            event=Event("demo", "Evento Ficticio"), maps=tuple(maps),
        ))
    return matches


# Para cada equipe inventada: (vantagem no ataque, vantagem na defesa).
SIDE_SKILL = {"A": (0.06, 0.04), "B": (0.02, 0.05), "C": (0.04, -0.01),
              "D": (-0.02, 0.02), "E": (0.01, -0.01), "F": (-0.03, 0.00),
              "G": (-0.03, -0.03), "H": (-0.05, -0.05)}
# Chance media de o ataque vencer um round em cada mapa inventado.
MAP_ATTACK = {"Mapa 1": 0.46, "Mapa 2": 0.50, "Mapa 3": 0.54}


def fictional_detailed_matches(total: int = 300, seed: int = 7) -> list[Match]:
    """Como fictional_matches, mas com quintetos e rounds por lado."""
    rng = random.Random(seed)
    matches = []
    for number in range(total):
        first, second = rng.sample(sorted(SIDE_SKILL), 2)
        players = tuple(
            PlayerStats(f"{team}{n}", f"Jogador {team}{n}", team)
            for team in (first, second) for n in range(1, 6)
        )
        maps, wins = [], [0, 0]
        for map_name in rng.sample(sorted(MAP_ATTACK), 3):
            attack = [0, 0]
            defense = [0, 0]
            score = [0, 0]
            played = 0
            attacker_at_start = rng.randrange(2)
            while not (max(score) >= 13 and abs(score[0] - score[1]) >= 2):
                if played < 24:
                    attacker = attacker_at_start ^ (played >= 12)
                else:
                    attacker = attacker_at_start ^ (played % 2)
                defender = 1 - attacker
                names = (first, second)
                chance = (MAP_ATTACK[map_name]
                          + SIDE_SKILL[names[attacker]][0]
                          - SIDE_SKILL[names[defender]][1])
                if rng.random() < chance:
                    attack[attacker] += 1
                    score[attacker] += 1
                else:
                    defense[defender] += 1
                    score[defender] += 1
                played += 1
            wins[score[1] > score[0]] += 1
            maps.append(MapResult(
                len(maps) + 1, map_name, score[0], score[1], None,
                attack[0], defense[0], attack[1], defense[1], players,
            ))
            if max(wins) == 2:
                break
        start = START + timedelta(days=number)
        matches.append(Match(
            source="ficticio", source_id=f"d{number:04d}", started_at=start,
            ended_at=start + timedelta(hours=2), collected_at=start,
            best_of=3, team_a=Team(first, f"Time {first}"),
            team_b=Team(second, f"Time {second}"),
            event=Event("demo", "Evento Ficticio"), maps=tuple(maps),
        ))
    return matches


VETO_MAPS = [f"Mapa {n}" for n in range(1, 8)]


def veto_preferences(seed: int = 11) -> dict[str, dict[str, float]]:
    """Gosto escondido de cada equipe inventada por cada mapa (0,2 a 1,0)."""
    rng = random.Random(seed)
    return {team: {name: rng.uniform(0.2, 1.0) for name in VETO_MAPS}
            for team in sorted(STRENGTHS)}


def fictional_veto_matches(total: int = 300, seed: int = 11) -> list[Match]:
    """Series BO3 com vetos. Quem pica gosta do mapa; quem bane evita o que
    desgosta e o que o adversario gosta."""
    likes = veto_preferences(seed)
    rng = random.Random(seed + 1)
    matches = []
    for number in range(total):
        teams = tuple(rng.sample(sorted(STRENGTHS), 2))
        remaining = list(VETO_MAPS)
        vetoes, picked = [], {}
        order = [(0, "ban"), (1, "ban"), (0, "pick"), (1, "pick"),
                 (0, "ban"), (1, "ban")]
        for position, (actor, action) in enumerate(order, 1):
            me, other = teams[actor], teams[1 - actor]
            if action == "pick":
                weights = [likes[me][m] ** 3 for m in remaining]
            else:
                weights = [(likes[other][m] / likes[me][m]) ** 2 for m in remaining]
            chosen = rng.choices(remaining, weights=weights)[0]
            remaining.remove(chosen)
            vetoes.append(VetoAction(position, action, chosen, teams[actor]))
            if action == "pick":
                picked[actor] = chosen
        vetoes.append(VetoAction(7, "decider", remaining[0]))
        sequence = [(picked[0], teams[0]), (picked[1], teams[1]),
                    (remaining[0], None)]
        maps, wins = [], [0, 0]
        for map_name, picker in sequence:
            score_a, score_b = _play_map(rng, 0.5)
            wins[score_b > score_a] += 1
            maps.append(MapResult(len(maps) + 1, map_name, score_a, score_b, picker))
            if max(wins) == 2:
                break
        start = START + timedelta(days=number)
        matches.append(Match(
            source="ficticio", source_id=f"v{number:04d}", started_at=start,
            ended_at=start + timedelta(hours=2), collected_at=start, best_of=3,
            team_a=Team(teams[0], f"Time {teams[0]}"),
            team_b=Team(teams[1], f"Time {teams[1]}"),
            event=Event("demo", "Evento Ficticio"), maps=tuple(maps),
            vetoes=tuple(vetoes),
        ))
    return matches
