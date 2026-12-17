"""Interface de linha de comando."""

import argparse
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import datetime, timezone

from vpredict import __version__
from vpredict.config import Settings, load_settings
from vpredict.demo import fictional_detailed_matches, fictional_matches
from vpredict.features.teams import resolve_team
from vpredict.models.elo import DEFAULT_K, Elo
from vpredict.models.map_score import MapOdds, map_odds
from vpredict.models.matchup import MapPrediction, predict_map
from vpredict.models.monte_carlo import simulate_series
from vpredict.models.series import exact_series, series_win_a
from vpredict.storage.database import connect, migrate, schema_version
from vpredict.storage.repository import count_rows, matches_known_before
from vpredict.validation.metrics import accuracy, brier_score, log_loss
from vpredict.validation.map_replay import clustered_difference, replay_maps
from vpredict.validation.replay import replay

MIN_PYTHON = (3, 13)


def check_environment(settings: Settings) -> list[tuple[str, bool, str]]:
    """Retorna (nome, passou, detalhe) para cada verificacao."""
    version = ".".join(str(part) for part in sys.version_info[:3])
    results = [("Python", sys.version_info[:2] >= MIN_PYTHON, version)]
    results.append(
        ("Ambiente virtual", sys.prefix != sys.base_prefix, sys.prefix)
    )
    results.append(("SQLite", True, sqlite3.sqlite_version))
    try:
        settings.data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=settings.data_dir):
            pass
        results.append(("Pasta de dados", True, str(settings.data_dir)))
    except OSError as error:
        results.append(("Pasta de dados", False, str(error)))
    return results


def run_doctor() -> int:
    results = check_environment(load_settings())
    for name, passed, detail in results:
        status = "OK   " if passed else "FALHA"
        print(f"[{status}] {name}: {detail}")
    return 0 if all(passed for _, passed, _ in results) else 1


def run_db(action: str) -> int:
    path = load_settings().database_path
    if action == "status" and not path.exists():
        print("Banco ainda nao existe. Rode: python -m vpredict db init")
        return 1
    with closing(connect(path)) as connection:
        if action == "init":
            applied = migrate(connection)
            print(f"Banco pronto em {path} (migracoes aplicadas: {applied})")
        else:
            print(f"Versao do banco: {schema_version(connection)}")
            for table, total in count_rows(connection).items():
                print(f"  {table}: {total}")
    return 0


def run_validate(target: str, k: float) -> int:
    if k <= 0:
        print("--k precisa ser maior que zero")
        return 1
    if target == "demo":
        print("*** DADOS FICTICIOS: os numeros abaixo nao dizem nada "
              "sobre partidas reais ***")
        matches = fictional_matches()
    else:
        path = load_settings().database_path
        matches = []
        if path.exists():
            with closing(connect(path)) as connection:
                migrate(connection)
                matches = matches_known_before(connection, datetime.now(timezone.utc))
        if not matches:
            print("Nao ha partidas no banco. Para testar: "
                  "python -m vpredict validate demo")
            return 1

    predictions = replay(matches, Elo(k))
    groups = [
        ("Todas as series", predictions),
        ("Ambas com historico", [p for p in predictions if p.both_had_history]),
    ]
    print(f"Modelo: Elo (k={k:g})")
    for title, group in groups:
        print(f"{title}: {len(group)}")
        if group:
            pairs = [(p.probability_a, p.team_a_won) for p in group]
            print(f"  Acerto do favorito: {accuracy(pairs):.1%}")
            print(f"  Brier score: {brier_score(pairs):.4f} (chute 50%: 0.2500)")
            print(f"  Log loss:    {log_loss(pairs):.4f} (chute 50%: 0.6931)")
    return 0


def _print_scores(title: str, scores: list[tuple[str, float]]) -> None:
    print(title)
    for label, probability in scores:
        print(f"  {label:>5}: {probability:6.1%}")


def run_map_odds(attack: float, defense: float, start: str | None) -> int:
    side = None if start is None else start == "attack"
    try:
        odds: MapOdds = map_odds(attack, defense, side)
    except ValueError as error:
        print(error)
        return 1
    print("Calculo a partir de chances INFORMADAS por voce "
          "(nao sao dados de equipes)")
    print(f"Vitoria A: {odds.win_a:.1%} | Vitoria B: {1 - odds.win_a:.1%}")
    _print_scores("Equipe A vence:", [
        (f"13x{low}", odds.regulation.get((13, low), 0.0)) for low in range(12)
    ] + [("OT", odds.overtime_a)])
    _print_scores("Equipe B vence:", [
        (f"13x{low}", odds.regulation.get((low, 13), 0.0)) for low in range(12)
    ] + [("OT", odds.overtime_b)])
    return 0


def _parse_map(text: str) -> tuple[str, MapOdds]:
    """Formato NOME:ATAQUE:DEFESA, por exemplo Breeze:0.50:0.55."""
    parts = text.split(":")
    if len(parts) != 3 or not parts[0].strip():
        raise ValueError(f"mapa invalido '{text}'. Use NOME:ATAQUE:DEFESA")
    return parts[0].strip(), map_odds(float(parts[1]), float(parts[2]))


def _most_likely_score(results: dict) -> str:
    regulation = {s: p for s, p in results.items() if not isinstance(s, str)}
    if not regulation:
        return "-"
    (a, b), probability = max(regulation.items(), key=lambda item: item[1])
    return f"{a}x{b} ({probability:.1%})"


def run_series(specs: list[str], iterations: int, seed: int) -> int:
    try:
        maps = [_parse_map(spec) for spec in specs]
        names = [name for name, _ in maps]
        if len({name.lower() for name in names}) != len(names):
            raise ValueError("mapa repetido")
        exact = exact_series([odds.win_a for _, odds in maps])
        result = simulate_series([odds for _, odds in maps], iterations, seed)
    except ValueError as error:
        print(error)
        return 1

    print("Calculo a partir de chances INFORMADAS por voce "
          "(nao sao dados de equipes)")
    print(f"BO{len(maps)} | {iterations} simulacoes | seed {seed}")
    print(f"Vitoria A: {result.win_a:.1%} (+/- {result.margin:.1%} da simulacao)"
          f" | exato: {series_win_a(exact):.1%}")
    print("Placar da serie (simulado | exato):")
    for score in sorted(exact, key=lambda s: (s[1] - s[0], s[1])):
        print(f"  {score[0]}-{score[1]}: {result.scores.get(score, 0):6.1%}"
              f" | {exact[score]:6.1%}")
    print("Mapas:")
    for index, (name, odds) in enumerate(maps):
        print(f"  {index + 1}. {name}: A vence {odds.win_a:.1%}"
              f" | jogado em {result.map_played[index]:.1%}"
              f" | overtime {odds.overtime:.1%}"
              f" | placar mais comum "
              f"{_most_likely_score(result.map_results[index])}")
    return 0


def _known_matches() -> list:
    path = load_settings().database_path
    if not path.exists():
        return []
    with closing(connect(path)) as connection:
        migrate(connection)
        return matches_known_before(connection, datetime.now(timezone.utc))


def _print_prediction(p: MapPrediction, name_a: str, name_b: str) -> None:
    print(f"\n{p.map_name}")
    print(f"  Vitoria: {name_a} {p.odds.win_a:.1%} | "
          f"{name_b} {1 - p.odds.win_a:.1%}")
    print(f"  Round de {name_a}: ataque {p.attack_a:.1%} | "
          f"defesa {p.defense_a:.1%}")
    scores = [(f"{a}x{b}", chance) for (a, b), chance in p.odds.regulation.items()]
    scores += [("OT " + name_a, p.odds.overtime_a),
               ("OT " + name_b, p.odds.overtime_b)]
    top = sorted(scores, key=lambda item: -item[1])[:5]
    print("  Placares mais provaveis: "
          + ", ".join(f"{label} {chance:.1%}" for label, chance in top))
    for name, strength, sample in (
        (name_a, p.strength_a, p.sample_a), (name_b, p.strength_b, p.sample_b)
    ):
        print(f"  Base de {name}: {strength.maps_on_this_map} mapas neste mapa, "
              f"{strength.maps_total} no total "
              f"(amostra efetiva geral: {sample.effective_size:.0f})")
        if strength.maps_on_this_map == 0:
            print(f"  AVISO: {name} sem dados neste mapa; previsao fraca")


def run_predict_map(team_a: str, team_b: str, maps: list[str], demo: bool) -> int:
    if demo:
        print("*** DADOS FICTICIOS: nao dizem nada sobre partidas reais ***")
        matches = fictional_detailed_matches()
        as_of = max(match.available_at for match in matches)
    else:
        matches = _known_matches()
        as_of = datetime.now(timezone.utc)
        if not matches:
            print("Nao ha partidas no banco. Para testar, acrescente --demo")
            return 1
    try:
        first = resolve_team(matches, team_a)
        second = resolve_team(matches, team_b)
        predictions = [
            predict_map(matches, first, second, name, as_of) for name in maps
        ]
    except ValueError as error:
        print(error)
        return 1
    for prediction in predictions:
        _print_prediction(prediction, team_a, team_b)
    print("\nModelo ainda sem ajuste por adversario e patch, e nao validado.")
    return 0


def run_validate_maps(demo: bool, k: float) -> int:
    if k <= 0:
        print("--k precisa ser maior que zero")
        return 1
    if demo:
        print("*** DADOS FICTICIOS, gerados com as mesmas premissas do modelo "
              "de rounds: o teste o favorece ***")
        matches = fictional_detailed_matches()
    else:
        matches = _known_matches()
        if not matches:
            print("Nao ha partidas no banco. Para testar: "
                  "python -m vpredict validate maps-demo")
            return 1
    predictions, skipped = replay_maps(matches, k)
    print(f"Mapas avaliados: {len(predictions)} | sem quinteto conhecido: {skipped}")
    if not predictions:
        return 1
    for title, pairs in (
        ("Modelo de rounds", [(p.rounds_model, p.a_won) for p in predictions]),
        (f"Elo por mapa (k={k:g})", [(p.elo, p.a_won) for p in predictions]),
        ("Chute 50%", [(0.5, p.a_won) for p in predictions]),
    ):
        print(f"{title}: acerto {accuracy(pairs):.1%} | "
              f"Brier {brier_score(pairs):.4f} | log loss {log_loss(pairs):.4f}")
    mean, margin = clustered_difference(predictions)
    print(f"Brier do modelo menos o do Elo: {mean:+.4f} (+/- {margin:.4f})")
    if mean + margin < 0:
        print("Conclusao: modelo de rounds melhor que o Elo nesta amostra")
    elif mean - margin > 0:
        print("Conclusao: modelo de rounds pior que o Elo nesta amostra")
    else:
        print("Conclusao: a diferenca pode ser acaso")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="vpredict", description="Analise de partidas de VALORANT."
    )
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("doctor", help="verifica se o ambiente esta pronto")

    db = commands.add_parser("db", help="cria ou consulta o banco local")
    db.add_argument("action", choices=["init", "status"])

    validate = commands.add_parser("validate", help="mede o modelo no historico")
    validate.add_argument("target", choices=["elo", "demo", "maps", "maps-demo"])
    validate.add_argument("--k", type=float, default=DEFAULT_K)

    odds = commands.add_parser(
        "map-odds", help="placares de um mapa a partir das chances por round"
    )
    odds.add_argument("--attack", type=float, required=True,
                      help="chance de A vencer um round no ataque (0 a 1)")
    odds.add_argument("--defense", type=float, required=True,
                      help="chance de A vencer um round na defesa (0 a 1)")
    odds.add_argument("--start", choices=["attack", "defense"],
                      help="lado inicial de A; sem isso, usa a media")

    series = commands.add_parser("series", help="simula uma serie BO1, BO3 ou BO5")
    series.add_argument("--map", action="append", required=True, dest="maps",
                        help="NOME:ATAQUE:DEFESA, na ordem em que serao jogados")
    series.add_argument("--iterations", type=int, default=100_000)
    series.add_argument("--seed", type=int, default=42)

    predict = commands.add_parser("predict-map", help="preve mapas pelo historico")
    predict.add_argument("--team-a", required=True)
    predict.add_argument("--team-b", required=True)
    predict.add_argument("--map", action="append", required=True, dest="maps")
    predict.add_argument("--demo", action="store_true",
                         help="usa dados ficticios")

    args = parser.parse_args(argv)
    if args.command == "doctor":
        return run_doctor()
    if args.command == "db":
        return run_db(args.action)
    if args.command == "validate":
        if args.target.startswith("maps"):
            return run_validate_maps(args.target == "maps-demo", args.k)
        return run_validate(args.target, args.k)
    if args.command == "map-odds":
        return run_map_odds(args.attack, args.defense, args.start)
    if args.command == "series":
        return run_series(args.maps, args.iterations, args.seed)
    if args.command == "predict-map":
        return run_predict_map(args.team_a, args.team_b, args.maps, args.demo)
    parser.print_help()
    return 0
