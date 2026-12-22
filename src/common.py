"""Общие помощники для скриптов сбора данных ITAD.

Ключ API читается из .env и никогда не выводится в консоль или файлы.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ITAD_BASE = "https://api.isthereanydeal.com"
STEAM_SHOP_ID = 61
COUNTRY = "US"


class RateLimiter:
    """Не даёт отправлять запросы чаще, чем раз в min_interval секунд."""

    def __init__(self, min_interval: float = 0.34):
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        delta = self.min_interval - (now - self._last)
        if delta > 0:
            time.sleep(delta)
        self._last = time.monotonic()


def make_itad_session() -> requests.Session:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("ITAD_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("В файле .env нет переменной ITAD_API_KEY")
    session = requests.Session()
    session.headers.update(
        {
            "ITAD-API-Key": api_key,
            "User-Agent": "SteamDiscountStudentProject/0.1 (learning project)",
            "Accept": "application/json",
        }
    )
    return session


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _retry_after_seconds(response: requests.Response) -> float:
    value = response.headers.get("Retry-After")
    if value:
        try:
            return max(1.0, float(value))
        except ValueError:
            pass
    return 10.0


def itad_request(
    session: requests.Session,
    limiter: RateLimiter,
    method: str,
    path: str,
    params: dict | None = None,
    body=None,
    max_retries: int = 7,
):
    """Запрос к ITAD с паузами, повторами при 429/5xx и сетевых ошибках."""
    url = f"{ITAD_BASE}{path}"
    for attempt in range(max_retries):
        limiter.wait()
        try:
            if method == "GET":
                response = session.get(url, params=params, timeout=30)
            else:
                response = session.post(url, params=params, json=body, timeout=30)
        except requests.RequestException as exc:
            wait = min(60.0, 2.0**attempt)
            print(f"  [net] {method} {path}: {type(exc).__name__}, повтор через {wait:.0f} с")
            time.sleep(wait)
            continue

        if response.status_code == 200:
            return response.json()

        if response.status_code == 429:
            wait = _retry_after_seconds(response)
            print(f"  [429] {method} {path}: лимит, ждём {wait:.0f} с")
            time.sleep(wait)
            continue

        if response.status_code >= 500:
            wait = min(60.0, 2.0**attempt)
            print(f"  [{response.status_code}] {method} {path}: повтор через {wait:.0f} с")
            time.sleep(wait)
            continue

        # Остальные ошибки (400/401/403/404 и т.п.) — не повторяем
        raise RuntimeError(
            f"{method} {path} -> HTTP {response.status_code}: {response.text[:300]}"
        )

    raise RuntimeError(
        f"{method} {path}: не удалось выполнить запрос после {max_retries} попыток"
    )


def as_int(value, default: int = 0) -> int:
    """Аккуратно превращает значение из SteamSpy ('1,000', '', 'Free') в int."""
    try:
        text = str(value).replace(",", "").strip()
        if text == "" or text.lower() in {"free", "none", "nan"}:
            return default
        return int(float(text))
    except (TypeError, ValueError):
        return default
