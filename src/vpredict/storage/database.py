"""Conexao e migracoes. A versao do banco fica em PRAGMA user_version."""

import sqlite3
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).parent / "migrations"


def connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def schema_version(connection: sqlite3.Connection) -> int:
    return connection.execute("PRAGMA user_version").fetchone()[0]


def migrate(connection: sqlite3.Connection) -> int:
    """Aplica as migracoes pendentes, em ordem. Retorna quantas aplicou."""
    applied = 0
    for script in sorted(MIGRATIONS_DIR.glob("*.sql")):
        number = int(script.name.split("_")[0])
        if number <= schema_version(connection):
            continue
        sql = script.read_text(encoding="utf-8")
        try:
            connection.executescript(
                f"BEGIN;\n{sql}\nPRAGMA user_version = {number};\nCOMMIT;"
            )
        except sqlite3.Error:
            connection.rollback()
            raise
        applied += 1
    return applied
