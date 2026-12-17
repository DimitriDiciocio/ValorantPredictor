"""Cliente GraphQL minimo da GRID (Open Access), so com a biblioteca padrao."""

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path

CENTRAL_URL = "https://api-op.grid.gg/central-data/graphql"
SERIES_STATE_URL = "https://api-op.grid.gg/live-data-feed/series-state/graphql"
RETRY_STATUS = (429, 500, 502, 503, 504)
USER_AGENT = "vpredict/0.1 (projeto pessoal, sem fins comerciais)"

Transport = Callable[[str, dict, bytes, float], tuple[int, Mapping, str]]


class GridError(Exception):
    pass


def load_api_key(
    env: Mapping[str, str] | None = None, env_file: Path | None = None
) -> str:
    """GRID_API_KEY do ambiente ou de uma linha CHAVE=valor no arquivo .env."""
    env = os.environ if env is None else env
    key = env.get("GRID_API_KEY", "").strip()
    if not key and env_file is not None and env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "GRID_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        raise GridError(
            "Chave da GRID nao encontrada. Crie o arquivo .env na pasta do "
            "projeto com a linha GRID_API_KEY=sua_chave")
    return key


def _urllib_transport(url: str, headers: dict, body: bytes, timeout: float):
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.headers, response.read().decode("utf-8")
    except urllib.error.HTTPError as error:
        return error.code, error.headers, error.read().decode("utf-8", "replace")


class GridClient:
    def __init__(
        self, api_key: str, url: str, *, timeout: float = 30.0, retries: int = 3,
        pause: float = 1.0, transport: Transport = _urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._key = api_key
        self.url = url
        self.timeout, self.retries, self.pause = timeout, retries, pause
        self._transport, self._sleep = transport, sleep

    def _clean(self, text: str) -> str:
        return text.replace(self._key, "***")[:400]

    def query(self, query: str, variables: dict | None = None) -> dict:
        """Retorna o JSON completo. Levanta GridError se nao houver dados."""
        body = json.dumps({"query": query, "variables": variables or {}}).encode()
        headers = {"Content-Type": "application/json", "x-api-key": self._key,
                   "User-Agent": USER_AGENT}
        for attempt in range(self.retries + 1):
            self._sleep(self.pause)  # ritmo gentil entre requisicoes
            try:
                status, response_headers, text = self._transport(
                    self.url, headers, body, self.timeout)
            except OSError as error:
                if attempt < self.retries:
                    self._sleep(2 ** attempt)
                    continue
                raise GridError(f"sem conexao com a GRID: {self._clean(str(error))}")
            if status in RETRY_STATUS and attempt < self.retries:
                try:
                    wait = float(response_headers.get("Retry-After", ""))
                except ValueError:
                    wait = 2 ** attempt
                self._sleep(wait)
                continue
            if status != 200:
                raise GridError(f"HTTP {status}: {self._clean(text)}")
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                raise GridError(f"resposta que nao e JSON: {self._clean(text)}")
            if payload.get("errors") and not payload.get("data"):
                messages = "; ".join(
                    str(e.get("message", e)) for e in payload["errors"])
                raise GridError(f"erro GraphQL: {self._clean(messages)}")
            return payload
        raise GridError("tentativas esgotadas")
