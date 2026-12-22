"""Прогноз на сегодня (дату последнего снимка цен) для всех игр.

Строит признаки на текущий день по истории интервалов ITAD и свежему снимку
цен, применяет обученные модели и сохраняет таблицу для сайта:
    data/processed/predictions_today.parquet

Запуск:
    .venv\\Scripts\\python.exe src\\predict_today.py
"""

from __future__ import annotations

import json
from bisect import bisect_left, bisect_right
from datetime import date, datetime, timedelta, timezone

import joblib
import numpy as np
import pandas as pd

from common import PROCESSED_DIR, ROOT
from features import build_design, load_games_enriched

MODELS_DIR = ROOT / "models"
SAMPLE_HOUR_UTC = 19


def parse_ts(value: str) -> datetime:
    return datetime.fromisoformat(value).astimezone(timezone.utc)


def first_sample_date(start_dt: datetime) -> date:
    d = start_dt.date()
    moment = datetime(d.year, d.month, d.day, SAMPLE_HOUR_UTC, tzinfo=timezone.utc)
    if moment < start_dt:
        d += timedelta(days=1)
    return d


def last_sample_date(end_dt: datetime) -> date:
    d = end_dt.date()
    moment = datetime(d.year, d.month, d.day, SAMPLE_HOUR_UTC, tzinfo=timezone.utc)
    if moment >= end_dt:
        d -= timedelta(days=1)
    return d


def main() -> int:
    games = load_games_enriched()
    games["appid"] = games["appid"].astype(int)
    intervals_df = pd.read_csv(PROCESSED_DIR / "discount_intervals.csv")
    intervals_df["appid"] = intervals_df["appid"].astype(int)
    snapshots = pd.read_csv(PROCESSED_DIR / "snapshots.csv")
    if "snapshot_id" not in snapshots.columns:
        # Старый формат CSV (без snapshot_id) — выводим id из fetched_at_utc
        snapshots["snapshot_id"] = (
            pd.to_datetime(snapshots["fetched_at_utc"], utc=True, errors="coerce")
            .dt.strftime("%Y-%m-%d_%H-%M-%SZ")
            .fillna(snapshots["snapshot_date"].astype(str))
        )
    snapshots["snapshot_id"] = snapshots["snapshot_id"].astype(str)
    snapshots = snapshots.sort_values("snapshot_id")

    latest_snapshot_id = str(snapshots["snapshot_id"].iloc[-1])
    latest_rows = snapshots[snapshots["snapshot_id"] == latest_snapshot_id]
    snapshot_date = str(latest_rows["snapshot_date"].iloc[0])
    latest_fetched = str(latest_rows["fetched_at_utc"].iloc[0])
    as_of = date.fromisoformat(snapshot_date)
    i_ord = as_of.toordinal()
    print(f"Дата прогноза: {snapshot_date} (последний снимок {latest_snapshot_id}, "
          f"загружен {latest_fetched})")

    # --- Рыночная доля игр на скидке по снимкам ---
    # Учитываем каждый запуск отдельно; для «среднего за 7 дней» берём
    # последний снимок каждого дня (как и при обучении — состояние на конец дня).
    snaps = snapshots.copy()
    snaps["cut_num"] = pd.to_numeric(snaps["cut"], errors="coerce")
    snaps["on_sale"] = snaps["cut_num"].fillna(0) > 0

    run_stats = snaps.groupby(["snapshot_date", "snapshot_id"], as_index=False)["on_sale"].sum()
    run_stats["share"] = run_stats["on_sale"] / len(games)
    run_stats = run_stats.sort_values(["snapshot_date", "snapshot_id"])
    daily_share = run_stats.groupby("snapshot_date")["share"].last().sort_index()
    market_share_today = float(
        run_stats.loc[run_stats["snapshot_id"] == latest_snapshot_id, "share"].iloc[-1]
    )
    recent = daily_share.tail(7)
    market_share_7d = float(recent.mean())
    print(f"Доля игр на скидке в последнем снимке: {market_share_today * 100:.1f}%; "
          f"среднее по дням за 7 дн.: {market_share_7d * 100:.1f}%")

    snap_today = latest_rows.drop_duplicates("appid").set_index("appid")

    intervals_by_appid: dict[int, list[dict]] = {}
    for row in intervals_df.itertuples(index=False):
        intervals_by_appid.setdefault(int(row.appid), []).append(
            {
                "start_ts": row.start_ts,
                "end_ts": row.end_ts,
                "discount_percent": float(row.discount_percent),
                "duration_days": row.duration_days,
            }
        )

    arr_start_ord = i_ord - 365
    n_arr = i_ord - arr_start_ord + 1

    feature_rows: list[dict] = []
    for game in games.itertuples(index=False):
        appid = int(game.appid)
        prepared: list[dict] = []
        for iv in intervals_by_appid.get(appid, []):
            start_dt = parse_ts(iv["start_ts"])
            end_dt = parse_ts(iv["end_ts"]) if isinstance(iv["end_ts"], str) and iv["end_ts"] else None
            s_date = first_sample_date(start_dt)
            e_date = last_sample_date(end_dt) if end_dt is not None else as_of
            s_ord = s_date.toordinal()
            e_ord = e_date.toordinal()
            if end_dt is not None and e_ord < s_ord:
                continue
            if s_ord > i_ord:
                continue
            prepared.append(
                {
                    "s": s_ord,
                    "e": min(e_ord, i_ord),
                    "discount": iv["discount_percent"],
                    "duration": iv["duration_days"],
                }
            )
        prepared.sort(key=lambda x: x["s"])
        s_arr = np.array([iv["s"] for iv in prepared], dtype=np.int64)
        e_arr = np.array([iv["e"] for iv in prepared], dtype=np.int64)
        disc_arr = np.array([iv["discount"] for iv in prepared], dtype=np.float64)
        dur_arr = np.array([iv["duration"] for iv in prepared], dtype=np.float64)

        # Дни на скидке за последние 90/365 дней (по интервалам)
        on_sale = np.zeros(n_arr, dtype=bool)
        for iv in prepared:
            i0 = max(iv["s"], arr_start_ord) - arr_start_ord
            i1 = min(iv["e"], i_ord) - arr_start_ord
            if i1 >= i0:
                on_sale[i0:i1 + 1] = True
        cum = np.concatenate(([0], np.cumsum(on_sale.astype(np.int64))))
        idx = i_ord - arr_start_ord
        days_on_sale_90 = int(cum[idx + 1] - cum[max(0, idx - 89)])
        days_on_sale_365 = int(cum[idx + 1] - cum[max(0, idx - 364)])

        p = int(np.searchsorted(e_arr, i_ord, side="left"))  # число интервалов с e < i
        # searchsorted left на e_arr даёт первый e >= i, значит завершённых p
        idx_end = bisect_right(s_arr, i_ord - 1)
        lo30 = bisect_left(s_arr, i_ord - 30)
        lo90 = bisect_left(s_arr, i_ord - 90)
        lo365 = bisect_left(s_arr, i_ord - 365)
        count_365 = idx_end - lo365
        if count_365 > 0:
            avg_disc_365 = float(np.mean(disc_arr[lo365:idx_end]))
            max_disc_365 = float(np.max(disc_arr[lo365:idx_end]))
        else:
            avg_disc_365 = np.nan
            max_disc_365 = np.nan

        if p > 0:
            last = prepared[p - 1]
            has_prev = 1
            days_since_end = i_ord - last["e"]
            last_duration = last["duration"]
            last_discount = last["discount"]
            last_start_days_ago = i_ord - last["s"]
        else:
            has_prev = 0
            days_since_end = -1
            last_duration = np.nan
            last_discount = np.nan
            last_start_days_ago = -1

        release_date = None
        if isinstance(game.release_date, str) and game.release_date.strip():
            try:
                release_date = date.fromisoformat(game.release_date.strip()[:10])
            except ValueError:
                release_date = None
        days_since_release = (i_ord - release_date.toordinal()) if release_date else -1

        feature_rows.append(
            {
                "appid": appid,
                "date": snapshot_date,
                "has_prev_sale": has_prev,
                "days_since_last_sale_end": days_since_end,
                "last_sale_duration_days": last_duration,
                "last_sale_discount": last_discount,
                "last_sale_start_days_ago": last_start_days_ago,
                "sales_count_30": idx_end - lo30,
                "sales_count_90": idx_end - lo90,
                "sales_count_365": count_365,
                "days_on_sale_90": days_on_sale_90,
                "days_on_sale_365": days_on_sale_365,
                "avg_discount_365": avg_disc_365,
                "max_discount_365": max_disc_365,
                "days_since_release": days_since_release,
                "market_on_sale_share": market_share_today,
                "market_on_sale_share_7d": market_share_7d,
            }
        )

    features_df = pd.DataFrame(feature_rows)
    spec = json.loads((MODELS_DIR / "feature_spec.json").read_text(encoding="utf-8"))
    X_all = build_design(features_df, games, spec)

    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))

    # Модели из финального проекта:
    #   lab_final_hgb.joblib  — бинарная HGB (train+valid, 100 итераций), порог 0.455 из metrics.json
    #   hgb_multiclass.joblib — многоклассовая HGB (4 класса)
    binary_pipe = joblib.load(MODELS_DIR / "lab_final_hgb.joblib")
    multiclass_pipe = joblib.load(MODELS_DIR / "hgb_multiclass.joblib")
    threshold = float(metrics["models"]["hgb_binary"].get("tuned_threshold_from_valid", 0.5))
    classes = list(multiclass_pipe.named_steps["model"].classes_)

    proba_14 = binary_pipe.predict_proba(X_all)[:, 1]
    proba_mc = multiclass_pipe.predict_proba(X_all)

    out = pd.DataFrame(
        {
            "appid": features_df["appid"].to_numpy(),
            "name": games.set_index("appid").loc[features_df["appid"], "name"].to_numpy(),
            "date": snapshot_date,
            "snapshot_id": latest_snapshot_id,
            "proba_14": proba_14,
            "pred_14": (proba_14 >= threshold).astype(int),
            "pred_class": [classes[i] for i in np.argmax(proba_mc, axis=1)],
        }
    )
    for k, cls in enumerate(classes):
        out[f"proba_class_{cls}"] = proba_mc[:, k]

    # Добавляем текущие цены и статус скидки из снимка
    snap_cols = pd.DataFrame(
        {
            "appid": snap_today.index.astype(int),
            "price_usd": pd.to_numeric(snap_today["price_usd"], errors="coerce").to_numpy(),
            "regular_usd": pd.to_numeric(snap_today["regular_usd"], errors="coerce").to_numpy(),
            "cut": pd.to_numeric(snap_today["cut"], errors="coerce").fillna(0).astype(int).to_numpy(),
            "expiry_ts": snap_today["expiry_ts"].fillna("").to_numpy(),
        }
    )
    out = out.merge(snap_cols, on="appid", how="left")
    out["on_sale"] = out["cut"].fillna(0) > 0
    out["has_price"] = out["price_usd"].notna()
    out["cut"] = out["cut"].fillna(0).astype(int)
    hide_cols = ["proba_14", "pred_14", "pred_class"] + [f"proba_class_{c}" for c in classes]
    out.loc[out["on_sale"], hide_cols] = np.nan

    out = out.sort_values("proba_14", ascending=False, na_position="last")
    out_path = PROCESSED_DIR / "predictions_today.parquet"
    out.to_parquet(out_path, index=False)
    out.to_csv(PROCESSED_DIR / "predictions_today.csv", index=False, encoding="utf-8-sig")

    non_sale = out[~out["on_sale"]]
    print(f"Игр всего: {len(out)}; на скидке сейчас: {int(out['on_sale'].sum())}; без цены: {int((~out['has_price']).sum())}")
    print(f"Предсказано «скидка в 14 дней» (порог {threshold:.3f}): {int(non_sale['pred_14'].sum())} из {len(non_sale)}")
    print("\nТоп-15 игр (не на скидке) с наибольшей вероятностью скидки в 14 дней:")
    cols = ["name", "proba_14", "pred_class", "price_usd"]
    print(non_sale.head(15)[cols].to_string(index=False))
    print(f"\nСохранено: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
