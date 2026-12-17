"""Configuracao central. Nenhum outro modulo define caminhos."""

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    env_file: Path

    @property
    def database_path(self) -> Path:
        return self.data_dir / "vpredict.db"


def load_settings() -> Settings:
    """A variavel VPREDICT_DATA_DIR permite mudar a pasta de dados."""
    custom = os.environ.get("VPREDICT_DATA_DIR")
    data_dir = Path(custom) if custom else PROJECT_ROOT / "data"
    env_file = Path(os.environ.get("VPREDICT_ENV_FILE", PROJECT_ROOT / ".env"))
    return Settings(data_dir=data_dir.resolve(), env_file=env_file)
