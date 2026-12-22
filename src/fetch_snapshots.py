"""Ежедневный снимок текущих цен Steam через ITAD (пакетно по 200 игр).

Запуск:
    .venv\\Scripts\\python.exe src\\fetch_snapshots.py

Что делает:
  * берёт itad_id всех игр из data/processed/games.csv;
  * отправляет POST /games/prices/v3 (country=US, shops=61 — Steam) пачками;
  * если ITAD не вернул игру или цену — добирает текущую цену из Steam Store API (US);
  * сохраняет сырые ответы в data/raw/snapshots/<snapshot_id>/;
  * дописывает в data/processed/snapshots.csv НОВЫЙ снимок
    (одна строка = игра + запуск; несколько запусков в день хранятся отдельно).
snapshot_id = момент запуска в UTC, например 2026-12-18_16-05-12Z.
"""

from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone

import requests

from common import (
    COUNTRY,
    PROCESSED_DIR,
    RAW_DIR,
    STEAM_SHOP_ID,
    RateLimiter,
    itad_request,
    make_itad_session,
    write_json,
)

BATCH_SIZE = 200
SNAPSHOT_CSV = PROCESSED_DIR / "snapshots.csv"
FIELDS = [
    "snapshot_id",
    "snapshot_date",
    "fetched_at_utc",
    "appid",
    "itad_id",
    "name",
    "price_usd",
    "regular_usd",
    "cut",
    "currency",
    "expiry_ts",
    "deal_timestamp",
]


def snapshot_id_from_iso(value: str) -> str:
    """Превращает fetched_at_utc старого формата в snapshot_id."""
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%d_%H-%M-%SZ")
    except ValueError:
        return str(value).replace(":", "-") or "unknown"


def fetch_steam_price(session: requests.Session, appid: str) -> dict | None:
    """Fallback: текущая цена Steam Store API (US), если ITAD не вернул сделку."""
    try:
        response = session.get(
            "https://store.steampowered.com/api/appdetails",
            params={"appids": int(appid), "cc": "us", "filters": "price_overview"},
            timeout=15,
        )
        response.raise_for_status()
        payload = response.json() or {}
        data = (payload.get(str(int(appid))) or {}).get("data") or {}
        price = data.get("price_overview")
        if not price:
            return None
        return {
            "price_usd": round(float(price["final"]) / 100.0, 2),
            "regular_usd": round(float(price["initial"]) / 100.0, 2),
            "cut": int(price.get("discount_percent", 0)),
            "currency": str(price.get("currency", "USD")),
        }
    except Exception as exc:  # noqa: BLE001
        print(f"    Steam API: не удалось получить цену для appid={appid}: {exc}")
        return None
    finally:
        time.sleep(0.3)


def main() -> int:
    games_path = PROCESSED_DIR / "games.csv"
    if not games_path.exists():
        print("Нет data/processed/games.csv — сначала запусти src/fetch_games.py")
        return 1

    with games_path.open(encoding="utf-8-sig", newline="") as f:
        games = list(csv.DictReader(f))

    now = datetime.now(timezone.utc)
    snapshot_date = now.date().isoformat()
    fetched_at = now.replace(microsecond=0).isoformat().replace("+00:00", "Z")
    snapshot_id = now.strftime("%Y-%m-%d_%H-%M-%SZ")
    raw_dir = RAW_DIR / "snapshots" / snapshot_id
    raw_dir.mkdir(parents=True, exist_ok=True)

    by_itad_id = {g["itad_id"]: g for g in games}
    itad_ids = [g["itad_id"] for g in games]
    session = make_itad_session()
    limiter = RateLimiter(min_interval=0.5)
    steam_session = requests.Session()
    steam_session.headers.update({"User-Agent": "SteamDiscountStudentProject/0.1 (learning project)"})

    rows: list[dict] = []
    total_batches = (len(itad_ids) + BATCH_SIZE - 1) // BATCH_SIZE
    for batch_index in range(total_batches):
        batch = itad_ids[batch_index * BATCH_SIZE:(batch_index + 1) * BATCH_SIZE]
        response = itad_request(
            session,
            limiter,
            "POST",
            "/games/prices/v3",
            {"country": COUNTRY, "shops": STEAM_SHOP_ID},
            batch,
        )
        write_json(raw_dir / f"prices_batch_{batch_index:02d}.json", response)

        for item in response:
            game = by_itad_id.get(item.get("id"))
            if game is None:
                continue
            deals = item.get("deals") or []
            steam_deal = next(
                (d for d in deals if (d.get("shop") or {}).get("id") == STEAM_SHOP_ID),
                deals[0] if deals else None,
            )
            if steam_deal is None:
                row = {
                    "snapshot_id": snapshot_id,
                    "snapshot_date": snapshot_date,
                    "fetched_at_utc": fetched_at,
                    "appid": game["appid"],
                    "itad_id": game["itad_id"],
                    "name": game["name"],
                    "price_usd": "",
                    "regular_usd": "",
                    "cut": "",
                    "currency": "",
                    "expiry_ts": "",
                    "deal_timestamp": "",
                }
                fallback = fetch_steam_price(steam_session, game["appid"])
                if fallback:
                    row.update(fallback)
                rows.append(row)
                continue
            price = steam_deal.get("price") or {}
            regular = steam_deal.get("regular") or {}
            rows.append(
                {
                    "snapshot_id": snapshot_id,
                    "snapshot_date": snapshot_date,
                    "fetched_at_utc": fetched_at,
                    "appid": game["appid"],
                    "itad_id": game["itad_id"],
                    "name": game["name"],
                    "price_usd": price.get("amount", ""),
                    "regular_usd": regular.get("amount", ""),
                    "cut": steam_deal.get("cut", ""),
                    "currency": price.get("currency", ""),
                    "expiry_ts": steam_deal.get("expiry") or "",
                    "deal_timestamp": steam_deal.get("timestamp") or "",
                }
            )
        print(f"  пачка {batch_index + 1}/{total_batches}: получено {len(response)} игр")

    # Если ITAD вообще не вернул игру в ответе — добираем цену из Steam Store API
    seen_appids = {str(r["appid"]) for r in rows}
    fallback_count = 0
    for game in games:
        if str(game["appid"]) in seen_appids:
            continue
        row = {
            "snapshot_id": snapshot_id,
            "snapshot_date": snapshot_date,
            "fetched_at_utc": fetched_at,
            "appid": game["appid"],
            "itad_id": game["itad_id"],
            "name": game["name"],
            "price_usd": "",
            "regular_usd": "",
            "cut": "",
            "currency": "",
            "expiry_ts": "",
            "deal_timestamp": "",
        }
        fallback = fetch_steam_price(steam_session, game["appid"])
        if fallback:
            row.update(fallback)
            fallback_count += 1
        rows.append(row)
    if fallback_count:
        print(f"  Steam Store API fallback: добавлено цен для {fallback_count} игр, которых не было в ответе ITAD")

    # Перечитываем существующий CSV и ДОБАВЛЯЕМ новый снимок (старые запуски
    # сохраняются). Если CSV старого формата без snapshot_id — выводим его из
    # fetched_at_utc. Повторный запуск с тем же snapshot_id заменяет только его.
    old_rows: list[dict] = []
    if SNAPSHOT_CSV.exists():
        with SNAPSHOT_CSV.open(encoding="utf-8-sig", newline="") as f:
            old_rows = list(csv.DictReader(f))
    for r in old_rows:
        if not r.get("snapshot_id"):
            r["snapshot_id"] = snapshot_id_from_iso(r.get("fetched_at_utc", ""))
    old_rows = [r for r in old_rows if r.get("snapshot_id") != snapshot_id]
    merged = old_rows + rows
    merged.sort(key=lambda r: (r.get("snapshot_id", ""), int(r["appid"])))

    with SNAPSHOT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)

    missing = sum(1 for r in rows if r["cut"] == "")
    on_sale = sum(1 for r in rows if str(r["cut"]).isdigit() and int(r["cut"]) > 0)
    write_json(
        raw_dir / "meta.json",
        {
            "snapshot_id": snapshot_id,
            "snapshot_date": snapshot_date,
            "fetched_at_utc": fetched_at,
            "games_in_list": len(games),
            "rows_saved": len(rows),
            "on_sale_count": on_sale,
            "missing_price_count": missing,
        },
    )
    print(f"Снимок {snapshot_id} (дата {snapshot_date}): строк {len(rows)}, на скидке {on_sale}, без цены {missing}")
    print(f"CSV: {SNAPSHOT_CSV}")
    print(f"Сырые данные: {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
