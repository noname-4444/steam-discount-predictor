"""Построение признаков для моделей из дневной панели.

Признаки делятся на:
  * динамические (уже посчитаны в panel.parquet): история скидок игры на дату t
    и рыночная доля игр на скидке;
  * статические (из games.csv + жанры Steam из кэша): цена, отзывы, возраст и т.п.;
  * календарные: месяц, день года (sin/cos), день недели;
  * мульти-хот: топ-жанры Steam и топ-теги ITAD.

Никакой информации из будущего (после дня t) в признаках нет.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from common import PROCESSED_DIR, RAW_DIR

GENRES_DIR = RAW_DIR / "steam" / "genres"
TOP_GENRES_N = 15
TOP_TAGS_N = 25
DAYS_SINCE_FILL = 999.0  # заполнение для «никогда не было скидки»


def _load_genres_for_appid(appid: int) -> list[str]:
    path = GENRES_DIR / f"{int(appid)}.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not data.get("success"):
        return []
    return [g["description"] for g in data.get("genres", []) if g.get("description")]


def load_games_enriched() -> pd.DataFrame:
    """games.csv + список жанров Steam + числовые статические поля."""
    games = pd.read_csv(PROCESSED_DIR / "games.csv")
    games["appid"] = games["appid"].astype(int)
    games["genres_list"] = games["appid"].apply(_load_genres_for_appid)
    games["genre_names"] = games["genres_list"].apply(lambda g: "; ".join(g))
    games["tags_list"] = games["tags"].fillna("").apply(
        lambda s: [t.strip() for t in str(s).split(";") if t.strip()]
    )
    games["review_score_num"] = pd.to_numeric(games["steam_review_score"], errors="coerce")
    games["review_count_num"] = pd.to_numeric(games["steam_review_count"], errors="coerce")
    games["metascore_num"] = pd.to_numeric(games["metascore"], errors="coerce")
    games["base_price_usd"] = pd.to_numeric(games["initial_price_usd"], errors="coerce")
    games["players_peak_num"] = pd.to_numeric(games["players_peak"], errors="coerce")
    games["early_access_int"] = (
        games["early_access"].astype(str).str.lower().isin(["true", "1", "yes"]).astype(int)
    )
    owners_first = (
        games["owners"].astype(str).str.extract(r"([\d,]+)")[0].str.replace(",", "", regex=False)
    )
    games["owners_min"] = pd.to_numeric(owners_first, errors="coerce")
    return games


def make_feature_spec(games: pd.DataFrame) -> dict:
    """Фиксирует списки топ-жанров/тегов и медианы для заполнения пропусков."""
    genre_counter = Counter(g for gl in games["genres_list"] for g in gl)
    tag_counter = Counter(t for tl in games["tags_list"] for t in tl)
    top_genres = [g for g, _ in genre_counter.most_common(TOP_GENRES_N)]
    top_tags = [t for t, _ in tag_counter.most_common(TOP_TAGS_N)]

    def med(column: str) -> float:
        value = games[column].median()
        return float(value) if pd.notna(value) else 0.0

    return {
        "top_genres": top_genres,
        "top_tags": top_tags,
        "medians": {
            "review_score_num": med("review_score_num"),
            "metascore_num": med("metascore_num"),
            "owners_min": med("owners_min"),
            "players_peak_num": med("players_peak_num"),
            "base_price_usd": med("base_price_usd"),
        },
        "feature_names": None,  # заполняется при первом построении
    }


def build_design(df: pd.DataFrame, games: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Строит матрицу признаков X (pandas DataFrame, float32)."""
    base = df.merge(
        games[
            [
                "appid",
                "base_price_usd",
                "review_score_num",
                "review_count_num",
                "metascore_num",
                "owners_min",
                "players_peak_num",
                "early_access_int",
                "genres_list",
                "tags_list",
            ]
        ],
        on="appid",
        how="left",
    )

    med = spec["medians"]
    n = len(base)
    cols: dict[str, np.ndarray] = {}

    # --- Числовые динамические признаки ---
    has_prev = base["has_prev_sale"].to_numpy(dtype=np.float32)
    cols["has_prev_sale"] = has_prev
    cols["days_since_last_sale_end"] = np.clip(
        np.where(base["days_since_last_sale_end"].to_numpy() < 0, DAYS_SINCE_FILL,
                 base["days_since_last_sale_end"].to_numpy()),
        0, DAYS_SINCE_FILL,
    ).astype(np.float32)
    cols["last_sale_start_days_ago"] = np.clip(
        np.where(base["last_sale_start_days_ago"].to_numpy() < 0, DAYS_SINCE_FILL,
                 base["last_sale_start_days_ago"].to_numpy()),
        0, DAYS_SINCE_FILL,
    ).astype(np.float32)
    cols["last_sale_duration_days"] = base["last_sale_duration_days"].fillna(0).to_numpy(dtype=np.float32)
    cols["last_sale_discount"] = base["last_sale_discount"].fillna(0).to_numpy(dtype=np.float32)
    for col in ["sales_count_30", "sales_count_90", "sales_count_365"]:
        cols[col] = base[col].to_numpy(dtype=np.float32)
    for col in ["days_on_sale_90", "days_on_sale_365"]:
        cols[col] = base[col].to_numpy(dtype=np.float32)
    cols["avg_discount_365"] = base["avg_discount_365"].fillna(0).to_numpy(dtype=np.float32)
    cols["max_discount_365"] = base["max_discount_365"].fillna(0).to_numpy(dtype=np.float32)
    cols["days_since_release"] = np.clip(
        base["days_since_release"].to_numpy(dtype=np.float32), 0, 365 * 25
    )
    cols["market_on_sale_share"] = base["market_on_sale_share"].to_numpy(dtype=np.float32)
    cols["market_on_sale_share_7d"] = base["market_on_sale_share_7d"].to_numpy(dtype=np.float32)

    # --- Статические признаки игры ---
    cols["base_price_usd"] = base["base_price_usd"].fillna(med["base_price_usd"]).to_numpy(dtype=np.float32)
    cols["review_score"] = base["review_score_num"].fillna(med["review_score_num"]).to_numpy(dtype=np.float32)
    cols["review_count_log"] = np.log1p(
        base["review_count_num"].fillna(0).to_numpy(dtype=np.float32)
    )
    cols["metascore"] = base["metascore_num"].fillna(med["metascore_num"]).to_numpy(dtype=np.float32)
    cols["owners_log"] = np.log1p(
        base["owners_min"].fillna(med["owners_min"]).clip(lower=0).to_numpy(dtype=np.float32)
    )
    cols["players_peak_log"] = np.log1p(
        base["players_peak_num"].fillna(med["players_peak_num"]).clip(lower=0).to_numpy(dtype=np.float32)
    )
    cols["early_access"] = base["early_access_int"].to_numpy(dtype=np.float32)

    # --- Календарь ---
    dates = pd.to_datetime(base["date"])
    month = dates.dt.month.to_numpy()
    day_of_year = dates.dt.day_of_year.to_numpy()
    day_of_week = dates.dt.dayofweek.to_numpy()
    cols["month_sin"] = np.sin(2 * np.pi * (month - 1) / 12).astype(np.float32)
    cols["month_cos"] = np.cos(2 * np.pi * (month - 1) / 12).astype(np.float32)
    cols["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25).astype(np.float32)
    cols["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25).astype(np.float32)
    for m in range(2, 13):  # январь — базовая категория
        cols[f"month_{m}"] = (month == m).astype(np.float32)
    for d in range(1, 7):  # понедельник — базовая категория
        cols[f"dow_{d}"] = (day_of_week == d).astype(np.float32)

    # --- Жанры и теги (мульти-хот) ---
    genres_sets = base["genres_list"].apply(set).tolist()
    tags_sets = base["tags_list"].apply(set).tolist()
    for g in spec["top_genres"]:
        cols[f"genre:{g}"] = np.fromiter((g in s for s in genres_sets), dtype=np.float32, count=n)
    for t in spec["top_tags"]:
        cols[f"tag:{t}"] = np.fromiter((t in s for s in tags_sets), dtype=np.float32, count=n)

    X = pd.DataFrame(cols, index=base.index)
    if spec.get("feature_names") is None:
        spec["feature_names"] = list(X.columns)
    else:
        X = X[spec["feature_names"]]
    return X


def build_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Выделяет целевые переменные в отдельную таблицу."""
    return pd.DataFrame(
        {
            "y14": df["y14"].to_numpy(dtype=np.int32),
            "class": df["class"].astype(str).to_numpy(),
            "days_until_next": df["days_until_next"].to_numpy(dtype=np.float32),
        },
        index=df.index,
    )
