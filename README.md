# Steam Discount Predictor — финальный проект

Репозиторий: https://github.com/noname-4444/steam-discount-predictor

Учебный проект (лабораторная №18): прогноз вероятности скидки в Steam, распределение
сроков до следующей скидки и рекомендации похожих игр. Включает ноутбук, обученные
модели, данные и сайт Streamlit. Отчёт и презентация лежат в папке `reports/`.

## Что внутри

```
final_project/
├── notebooks/
│   └── lab18.ipynb            # лабораторная №18
├── web/
│   ├── app.py                 # сайт Streamlit
│   └── assets/                # 4 SVG-фона для Custom-темы
├── .streamlit/config.toml     # настройки Streamlit (toolbarMode, тема)
├── scripts/
│   ├── start_web.bat          # запуск сайта
│   └── run_daily.bat          # обновление снимка цен и прогноза
├── src/
│   ├── common.py              # пути, ключ ITAD из .env, запросы
│   ├── features.py            # построение 82 признаков
│   ├── fetch_snapshots.py     # снимок текущих цен Steam через ITAD (+ Steam API fallback)
│   └── predict_today.py       # прогноз на последний снимок
├── models/
│   ├── lab_final_hgb.joblib   # бинарная HGB (train+valid, 100 итераций), порог 0.455
│   ├── hgb_multiclass.joblib  # многоклассовая HGB (4 класса)
│   ├── feature_spec.json      # состав и порядок 82 признаков
│   └── metrics.json           # метрики и порог из valid
├── data/
│   ├── processed/
│   │   ├── predictions_today.parquet/.csv  # прогноз на последний снимок
│   │   ├── similar_games.csv  # топ-10 похожих игр (рекомендации)
│   │   ├── games.csv          # справочник 1000 игр
│   │   ├── panel.parquet      # дневная панель для ноутбука (879 789 строк)
│   │   ├── panel_meta.json    # метаданные панели
│   │   ├── discount_intervals.csv  # история скидок (для признаков)
│   │   └── snapshots.csv      # снимки текущих цен
│   └── raw/steam/
│       ├── genres/            # жанры Steam (JSON на игру)
│       └── artwork/           # картинки Steam (JSON на игру)
├── reports/
│   ├── LR18_Отчёт_Тимербаев_Т_И_16_502.docx
│   └── LR18_Презентация_Тимербаев_Т_И_16_502.pptx
├── .env.example               # шаблон для ключа ITAD_API_KEY
├── .gitignore                 # исключает .venv, .env, логи и кэши
└── requirements.txt
```

## Запуск сайта

Установить зависимости (один раз):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Запустить сайт:

```powershell
scripts\start_web.bat
```

или вручную:

```powershell
.venv\Scripts\python.exe -m streamlit run web\app.py
```

Сайт откроется на http://localhost:8501. Для работы сайта интернет не нужен
(кроме загрузки обложек игр с CDN Steam).

## Обновление прогноза

```powershell
scripts\run_daily.bat
```

Скрипт делает два шага:

1. `src\fetch_snapshots.py` — запрашивает у ITAD текущие цены Steam и дописывает новый
   снимок в `data\processed\snapshots.csv`. Если ITAD не вернул игру или цену
   (например, 14 игр EA/2K/Bandai), цена добирается из Steam Store API (US).
2. `src\predict_today.py` — берёт последний снимок, строит 82 признака, применяет модели
   `lab_final_hgb.joblib`, `hgb_multiclass.joblib` и перезаписывает
   `predictions_today.parquet/.csv`.

Для обновления нужен ключ `ITAD_API_KEY` в файле `.env` (шаблон — `.env.example`,
ключ можно получить на https://isthereanydeal.com/). Без ключа сайт работает на
последнем сохранённом снимке. Вручную шаги можно запустить так:

```powershell
.venv\Scripts\python.exe src\fetch_snapshots.py
.venv\Scripts\python.exe src\predict_today.py
```

## Модели

| Модель | Файл | Что делает |
|---|---|---|
| HGB бинарная (train+valid, 100 итераций) | `lab_final_hgb.joblib` | вероятность скидки в ближайшие 14 дней (`proba_14`), порог 0.455 из `metrics.json` |
| HGB многоклассовая | `hgb_multiclass.joblib` | срок до скидки: `0-14`, `15-30`, `31-60`, `60+` (на сайте сворачивается в 3 группы) |
| Рекомендации | `similar_games.csv` | топ-10 похожих игр (TF-IDF по жанрам, тегам и разработчику) |

## Ноутбук lab18

`notebooks/lab18.ipynb` читает `data/processed/panel.parquet`, `games.csv`,
`discount_intervals.csv`, `predictions_today.parquet`, жанры из `data/raw/steam/genres`
и сохраняет графики в `reports/figures/`, а модели — в `models/`. Для запуска в VS Code
выбери интерпретатор `.venv\Scripts\python.exe`.

## Источник данных

История цен и скидок — ITAD API (Steam, US), жанры и картинки — Steam Store API,
популярность — SteamSpy. Проект учебный; при использовании данных указывайте ITAD
и не выдавайте сайт за официальный сервис Steam.
