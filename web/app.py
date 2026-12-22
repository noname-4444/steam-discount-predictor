"""Веб-приложение (MVP): прогноз скидки и похожие игры.

Запуск:
    .venv\\Scripts\\python.exe -m streamlit run web\\app.py
    или scripts\\start_web.bat

Данные берутся из data/processed/ (predictions_today.parquet, similar_games.csv,
games.csv). predictions_today обновляется скриптом src/predict_today.py;
similar_games.csv уже готов и лежит в data/processed/.
"""

from __future__ import annotations

import base64
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

DATA = ROOT / "data" / "processed"
CLASSES = ["0-14", "15-30", "31-60", "60+"]

st.set_page_config(page_title="Скидки Steam", page_icon="🎮", layout="wide")

CSS = """
<style>
.stApp {
  --ui-card: light-dark(#ffffff, #1f1e1c);
  --ui-soft: light-dark(#f8fafc, #282725);
  --ui-chip: light-dark(#f1f5f9, #2e2d2a);
  --ui-border: light-dark(#e2e8f0, #3a3936);
  --ui-border-strong: light-dark(#cbd5e1, #4b4a46);
  --ui-text: light-dark(#0f172a, #f5f5f4);
  --ui-text-soft: light-dark(#334155, #ddd6d0);
  --ui-text-muted: light-dark(#64748b, #a8a29e);
  --ui-text-faint: light-dark(#94a3b8, #8a817c);
  --ui-accent: light-dark(#1d4ed8, #93c5fd);
  --ui-accent-bg: light-dark(#eff6ff, #1e3a5f);
  --ui-shadow: light-dark(rgba(15,23,42,.04), rgba(0,0,0,.35));
  --ui-shadow-pop: light-dark(rgba(15,23,42,.14), rgba(0,0,0,.55));
  --ui-track: light-dark(#e2e8f0, #3a3936);
  --ui-divider: light-dark(#f1f5f9, #2e2d2a);
}
.block-container { padding-top: 4.2rem; padding-bottom: 2rem; max-width: 1080px; }
.hero-title { font-size: 2.0rem; font-weight: 750; line-height: 1.15; margin-bottom: .5rem; color: var(--ui-text); }
.chip { display:inline-block; background:var(--ui-chip); color:var(--ui-text-soft); border-radius:999px;
        padding:2px 10px; font-size:.8rem; margin:0 6px 6px 0; }
.game-head { display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap; margin-bottom:16px; }
.game-cover { width:160px; height:75px; object-fit:cover; border-radius:12px;
              border:1px solid var(--ui-border); flex:0 0 auto; }
.game-info { flex:1 1 160px; min-width:150px; }
.price-card { border-radius:16px; padding:12px 14px; text-align:right; background:var(--ui-soft);
              border:1px solid var(--ui-border); flex:0 0 auto; min-width:125px; }
.price-card.sale { background:light-dark(#ecfdf5, #123326); border-color:light-dark(#a7f3d0, #1f6b4a); }
.price-big { font-size:1.9rem; font-weight:750; color:var(--ui-text); line-height:1.15; }
.price-old { font-size:.88rem; color:var(--ui-text-muted); text-decoration:line-through; }
.disc-badge { display:inline-block; background:#16a34a; color:#fff; font-weight:700;
              border-radius:8px; padding:2px 8px; font-size:.88rem; margin-bottom:4px; }
.price-cap { font-size:.78rem; color:var(--ui-text-muted); margin-top:2px; }
details.more { margin-top:12px; }
details.more > summary { list-style:none; cursor:pointer; display:inline-flex; align-items:center; gap:6px;
  padding:5px 12px; border-radius:999px; border:1px solid var(--ui-border); background:var(--ui-chip);
  color:var(--ui-text-soft); font-size:.86rem; font-weight:600; user-select:none; }
details.more > summary::-webkit-details-marker { display:none; }
details.more > summary::after { content:"▾"; font-size:.78rem; transition:transform .15s ease; }
details.more[open] > summary::after { transform:rotate(180deg); }
details.more > summary:hover { border-color:var(--ui-accent); color:var(--ui-accent); }
.more-body { margin-top:12px; }
.more-sep { height:1px; background:var(--ui-divider); margin:14px 0 12px 0; }
.card { background:var(--ui-card); border:1px solid var(--ui-border); border-radius:16px;
        padding:18px 20px; box-shadow:0 1px 2px var(--ui-shadow); margin-bottom:14px; }
.card.sale-banner { background:light-dark(#ecfdf5, #123326); border-color:light-dark(#a7f3d0, #1f6b4a);
        color:light-dark(#166534, #86efac); font-weight:600; }
.card-title { font-size:.86rem; color:var(--ui-text-muted); margin-bottom:6px; }
.prob-row { display:flex; align-items:baseline; gap:12px; }
.prob-value { font-size:2.7rem; font-weight:800; color:var(--ui-text); line-height:1; }
.pill { border-radius:999px; padding:3px 10px; font-size:.8rem; font-weight:600; }
.pill.yes { background:light-dark(#dcfce7, #14532d); color:light-dark(#166534, #86efac); }
.pill.no { background:var(--ui-chip); color:var(--ui-text-soft); }
.bar-bg { height:10px; background:var(--ui-track); border-radius:999px; overflow:hidden; margin-top:12px; }
.bar-fill { height:10px; border-radius:999px; }
.stacked { display:flex; height:16px; border-radius:999px; overflow:hidden;
           background:var(--ui-track); margin:10px 0 12px 0; }
.seg-near { background:#3b82f6; } .seg-mid { background:#f59e0b; } .seg-far { background:#94a3b8; }
.legend { display:flex; flex-wrap:wrap; gap:14px; font-size:.85rem; color:var(--ui-text-soft); }
.dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
.rec-item { display:flex; justify-content:space-between; align-items:center; gap:12px;
            flex-wrap:wrap; padding:10px 0; border-bottom:1px solid var(--ui-divider); }
.rec-item:last-child { border-bottom:none; }
.rec-left { display:flex; align-items:center; gap:12px; min-width:0; }
.rec-thumb { width:96px; height:36px; object-fit:cover; border-radius:6px;
             border:1px solid var(--ui-border); flex:0 0 auto; }
/* Выпадающий список подсказок как в поиске браузера */
.st-key-suggestions_panel { background:var(--ui-card); border:1px solid var(--ui-border-strong);
  border-radius:12px; box-shadow:0 10px 24px var(--ui-shadow-pop);
  padding:4px 0; margin-top:-8px; overflow:hidden; }
.st-key-suggestions_panel [data-testid="stVerticalBlock"] { gap:0 !important; }
.st-key-suggestions_panel [data-testid="stElementContainer"] { margin:0 !important; padding:0 !important; }
.st-key-suggestions_panel [data-testid="stButton"] { width:100%; }
.st-key-suggestions_panel button { width:100%; justify-content:flex-start; text-align:left;
  border:none !important; border-radius:0 !important; background:transparent !important;
  padding:8px 14px !important; min-height:0 !important; height:auto !important;
  box-shadow:none !important; color:var(--ui-text) !important; font-weight:500 !important; }
.st-key-suggestions_panel button:hover, .st-key-suggestions_panel button:focus-visible {
  background:var(--ui-accent-bg) !important; color:var(--ui-accent) !important; }
.st-key-suggestions_panel button > div { justify-content:flex-start !important; width:100%; }
.st-key-suggestions_panel button p { font-size:.9rem; line-height:1.3; text-align:left; }
.st-key-suggestions_panel button strong { color:var(--ui-accent); font-weight:700; }
.st-key-suggestions_panel [data-testid="stElementContainer"] + [data-testid="stElementContainer"] {
  border-top:1px solid var(--ui-divider); }
.rec-name { font-weight:600; color:var(--ui-text); font-size:1rem; }
.rec-sub { color:var(--ui-text-muted); font-size:.82rem; margin-top:2px; }
.rec-right { display:flex; align-items:center; gap:10px; }
.sim { background:light-dark(#eef2ff, #272a5c); color:light-dark(#4338ca, #c7d2fe); border-radius:999px;
       padding:2px 9px; font-size:.78rem; font-weight:600; }
.price-tag { font-weight:600; color:var(--ui-text-soft); font-size:.9rem; }
.price-tag.sale { color:light-dark(#15803d, #4ade80); }
.footer { color:var(--ui-text-faint); font-size:.78rem; text-align:center; margin-top:22px; }
/* Навигация в сайдбаре */
.st-key-nav_menu { gap:6px !important; margin-bottom:4px; }
.st-key-nav_menu button { justify-content:flex-start; padding:6px 12px !important; min-height:2.2rem !important; }
/* Кнопки-ссылки на игры (похожие игры и таблица всех игр) */
[class*="st-key-open_sim_"], [class*="st-key-open_all_"] { margin:0 !important; padding:0 !important; }
[class*="st-key-open_sim_"] button, [class*="st-key-open_all_"] button {
  background:transparent !important; border:none !important; box-shadow:none !important;
  padding:0 !important; min-height:0 !important; height:auto !important;
  justify-content:flex-start !important; text-align:left !important; width:100% !important;
  color:var(--ui-accent) !important; font-weight:600 !important; }
[class*="st-key-open_sim_"] button > div, [class*="st-key-open_all_"] button > div {
  justify-content:flex-start !important; width:100%; }
[class*="st-key-open_sim_"] button p, [class*="st-key-open_all_"] button p {
  font-size:1rem; font-weight:600; text-align:left; line-height:1.25; color:var(--ui-accent); }
[class*="st-key-open_all_"] button p { font-size:.95rem; }
[class*="st-key-open_sim_"] button:hover p, [class*="st-key-open_all_"] button:hover p {
  text-decoration:underline; }
/* Карточка списка похожих игр и таблица всех игр */
.st-key-rec_list_card { background:var(--ui-card); border:1px solid var(--ui-border); border-radius:16px;
  padding:6px 20px; box-shadow:0 1px 2px var(--ui-shadow); margin-bottom:14px; }
.st-key-all_list_card { background:var(--ui-card); border:1px solid var(--ui-border);
  border-radius:16px; padding:4px 18px; box-shadow:0 1px 2px var(--ui-shadow); margin-bottom:10px; }
.st-key-all_head_row { padding:0 18px; margin-bottom:2px; }
[class*="st-key-rec_row_"], [class*="st-key-all_row_"] {
  border-bottom:1px solid var(--ui-divider); padding:7px 0; }
[class*="st-key-rec_row_"]:last-child, [class*="st-key-all_row_"]:last-child { border-bottom:none; }
/* Верхняя строка поиска */
.st-key-top_search { position:fixed !important; top:10px !important; left:50% !important;
  transform:translateX(-50%) !important; width:clamp(240px, 32vw, 480px) !important;
  z-index:1000002 !important; }
.st-key-top_search [data-testid="stVerticalBlock"] { gap:4px !important; }
.st-key-top_search [data-testid="stTextInputRootElement"] { min-height:2.5rem; border-radius:12px !important;
  background:var(--ui-card) !important; border:1px solid var(--ui-border) !important;
  box-shadow:0 1px 2px var(--ui-shadow); backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  padding-left:36px !important; position:relative; }
.st-key-top_search [data-testid="stTextInputRootElement"]::before { content:""; position:absolute; left:13px;
  top:50%; transform:translateY(-50%); width:15px; height:15px; background-color:var(--ui-text-muted);
  -webkit-mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M9.5 3a6.5 6.5 0 1 0 4.03 11.6l4.43 4.43 1.42-1.42-4.43-4.43A6.5 6.5 0 0 0 9.5 3zm0 2a4.5 4.5 0 1 1 0 9 4.5 4.5 0 0 1 0-9z'/%3E%3C/svg%3E") center/contain no-repeat;
  mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M9.5 3a6.5 6.5 0 1 0 4.03 11.6l4.43 4.43 1.42-1.42-4.43-4.43A6.5 6.5 0 0 0 9.5 3zm0 2a4.5 4.5 0 1 1 0 9 4.5 4.5 0 0 1 0-9z'/%3E%3C/svg%3E") center/contain no-repeat; }
.st-key-top_search input[data-testid="stTextInputField"] { font-size:.95rem !important; padding-left:0 !important; }
.st-key-top_search .st-key-suggestions_panel { width:100% !important; margin-top:2px !important; }
.search-empty { background:var(--ui-card); border:1px solid var(--ui-border); border-radius:12px;
  box-shadow:0 10px 24px var(--ui-shadow-pop); padding:10px 14px; color:var(--ui-text-muted);
  font-size:.9rem; backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px); }
.col-head { font-size:.8rem; color:var(--ui-text-muted); font-weight:600; line-height:1.25; }
.chance { font-weight:700; color:var(--ui-text); font-size:.95rem; }
/* Кнопка открытия свёрнутого сайдбара: аккуратная кнопка «Поиск» с иконкой */
[data-testid="stExpandSidebarButton"] span { display:none !important; }
[data-testid="stExpandSidebarButton"] { display:inline-flex !important; align-items:center; gap:7px;
  width:auto !important; height:auto !important; padding:6px 12px !important; min-height:2.25rem;
  border-radius:10px !important; background:var(--ui-card) !important;
  border:1px solid var(--ui-border) !important; color:var(--ui-text) !important;
  box-shadow:0 1px 2px var(--ui-shadow); }
[data-testid="stExpandSidebarButton"]:hover { border-color:var(--ui-accent) !important;
  color:var(--ui-accent) !important; background:var(--ui-card) !important; }
[data-testid="stExpandSidebarButton"]::before { content:""; width:16px; height:16px; flex:0 0 auto;
  background-color:currentColor;
  -webkit-mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M3 6h18v2H3V6zm0 5h18v2H3v-2zm0 5h18v2H3v-2z'/%3E%3C/svg%3E") center/contain no-repeat;
  mask:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E%3Cpath d='M3 6h18v2H3V6zm0 5h18v2H3v-2zm0 5h18v2H3v-2z'/%3E%3C/svg%3E") center/contain no-repeat; }
[data-testid="stExpandSidebarButton"]::after { content:"Меню"; font-size:.95rem;
  font-weight:600; white-space:nowrap; }
/* Кнопка Custom в шапке рядом с меню Streamlit */
.st-key-custom_theme_btn { position:fixed !important; top:12px !important; right:52px !important;
  z-index:1000000 !important; width:auto !important; }
.st-key-custom_theme_btn button { width:auto !important; min-height:2.25rem !important;
  height:auto !important; padding:6px 12px !important; border-radius:10px !important;
  background:var(--ui-card) !important; border:1px solid var(--ui-border) !important;
  color:var(--ui-text) !important; font-size:.9rem !important; font-weight:600 !important;
  box-shadow:0 1px 2px var(--ui-shadow); }
.st-key-custom_theme_btn button > div { justify-content:center !important; }
.st-key-custom_theme_btn button:hover { border-color:var(--ui-accent) !important;
  color:var(--ui-accent) !important; }
.st-key-custom_theme_btn button p { font-size:.9rem; font-weight:600; }
/* Поле поиска в сайдбаре — чуть крупнее */
section[data-testid="stSidebar"] input[data-testid="stTextInputField"] { font-size:1rem; }
section[data-testid="stSidebar"] [data-testid="stTextInputRootElement"] { min-height:2.6rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)
FOOTER_HTML = (
    "<div class='footer'>Данные: IsThereAnyDeal API · Steam Store API · учебный проект</div>"
)

# Оригинальные фоны (нарисованы нами в SVG, без сторонних картинок и авторских прав)
CUSTOM_BG_FILES = ["bg_neon.svg", "bg_fantasy.svg", "bg_space.svg", "bg_aurora.svg"]
CUSTOM_BG_DIR = ROOT / "web" / "assets"


def inject_custom_theme(bg_index: int) -> None:
    """Тёмная «кинематографичная» тема с оригинальным фоном на всю страницу."""
    bg_path = CUSTOM_BG_DIR / CUSTOM_BG_FILES[bg_index % len(CUSTOM_BG_FILES)]
    try:
        bg_b64 = base64.b64encode(bg_path.read_bytes()).decode("ascii")
    except OSError:
        return
    custom_css = f"""<style>
    .stApp {{
      --ui-card: rgba(15, 20, 36, 0.62);
      --ui-soft: rgba(15, 20, 36, 0.55);
      --ui-chip: rgba(255, 255, 255, 0.12);
      --ui-border: rgba(255, 255, 255, 0.16);
      --ui-border-strong: rgba(255, 255, 255, 0.26);
      --ui-text: #f8fafc;
      --ui-text-soft: #e2e8f0;
      --ui-text-muted: #b8c4d9;
      --ui-text-faint: #94a3b8;
      --ui-accent: #93c5fd;
      --ui-accent-bg: rgba(59, 130, 246, 0.28);
      --ui-shadow: rgba(0, 0, 0, 0.25);
      --ui-shadow-pop: rgba(0, 0, 0, 0.55);
      --ui-track: rgba(255, 255, 255, 0.16);
      --ui-divider: rgba(255, 255, 255, 0.12);
      background: linear-gradient(180deg, rgba(5, 8, 18, 0.58), rgba(5, 8, 18, 0.82)),
                  url("data:image/svg+xml;base64,{bg_b64}") center / cover fixed no-repeat !important;
      background-attachment: fixed !important;
      color: var(--ui-text);
    }}
    header[data-testid="stHeader"] {{ background: transparent !important; }}
    [data-testid="stMainMenuButton"] {{ color: #f1f5f9 !important; }}
    section[data-testid="stSidebar"] {{
      background: rgba(9, 13, 27, 0.58) !important;
      backdrop-filter: blur(18px); -webkit-backdrop-filter: blur(18px);
      border-right: 1px solid rgba(255, 255, 255, 0.08);
    }}
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] label {{
      color: var(--ui-text) !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"] p {{ color: var(--ui-text-muted) !important; }}
    [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] {{ color: var(--ui-text-soft) !important; }}
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button span,
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {{
      color: #e2e8f0 !important;
    }}
    .card, .st-key-rec_list_card, .st-key-all_list_card, .price-card,
    .st-key-suggestions_panel, [data-testid="stExpandSidebarButton"] {{
      backdrop-filter: blur(14px); -webkit-backdrop-filter: blur(14px);
    }}
    /* акценты для тёмного фона */
    .price-card.sale {{ background: rgba(22, 101, 52, 0.38) !important; border-color: rgba(74, 222, 128, 0.45) !important; }}
    .price-card.sale .price-big {{ color: #bbf7d0 !important; }}
    .card.sale-banner {{ background: rgba(22, 101, 52, 0.38) !important;
      border-color: rgba(74, 222, 128, 0.45) !important; color: #86efac !important; }}
    .pill.yes {{ background: rgba(22, 101, 52, 0.5) !important; color: #86efac !important; }}
    .pill.no {{ background: rgba(255, 255, 255, 0.12) !important; color: #e2e8f0 !important; }}
    .sim {{ background: rgba(99, 102, 241, 0.28) !important; color: #c7d2fe !important; }}
    .price-tag.sale {{ color: #4ade80 !important; }}
    section[data-testid="stSidebar"] div[class*="st-key-nav_"] button {{ color: var(--ui-text) !important; }}
    /* нативные поля, списки и кнопки */
    [data-testid="stTextInputRootElement"] {{
      background: rgba(255, 255, 255, 0.08) !important;
      border-color: rgba(255, 255, 255, 0.2) !important;
    }}
    input[data-testid="stTextInputField"] {{ color: var(--ui-text) !important; }}
    input[data-testid="stTextInputField"]::placeholder {{ color: rgba(226, 232, 240, 0.55) !important; }}
    [data-testid="stSelectbox"] [role="group"] {{
      background: rgba(255, 255, 255, 0.08) !important;
      border-color: rgba(255, 255, 255, 0.2) !important;
      color: var(--ui-text) !important;
    }}
    [data-testid="stSelectbox"] input {{ color: var(--ui-text) !important; }}
    [data-testid="stSelectbox"] svg {{ color: var(--ui-text-soft) !important; }}
    [role="listbox"] {{ background: rgba(15, 20, 36, 0.97) !important; }}
    [role="option"], [role="option"] * {{ color: #f1f5f9 !important; }}
    [role="option"][data-focused="true"], [role="option"]:hover, [role="option"][aria-selected="true"] {{
      background: rgba(59, 130, 246, 0.38) !important;
    }}
    section[data-testid="stSidebar"] button[kind="secondary"] {{
      background: rgba(255, 255, 255, 0.08) !important;
      color: var(--ui-text) !important;
      border: 1px solid rgba(255, 255, 255, 0.2) !important;
    }}
    section[data-testid="stSidebar"] button[kind="secondary"]:hover {{
      border-color: var(--ui-accent) !important; color: var(--ui-accent) !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label > div:first-of-type {{
      box-shadow: none !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {{
      background: #3b82f6 !important;
    }}
    section[data-testid="stSidebar"] [data-testid="stCheckbox"] label[data-selected="false"] > div:first-of-type {{
      background: rgba(255, 255, 255, 0.22) !important;
    }}
    .st-key-custom_theme_btn button {{
      background: rgba(59, 130, 246, 0.32) !important;
      border-color: rgba(147, 197, 253, 0.75) !important;
      color: #dbeafe !important;
    }}
    </style>"""
    st.markdown(custom_css, unsafe_allow_html=True)


def _data_stamp() -> int:
    """Метка времени файлов данных: меняется после predict_today/recommend,
    автоматически сбрасывая кэш Streamlit (чтобы сайт не показывал старую дату)."""
    paths = [
        DATA / "predictions_today.parquet",
        DATA / "similar_games.csv",
        DATA / "games.csv",
        ROOT / "models" / "metrics.json",
    ]
    stamps = []
    for path in paths:
        try:
            stamps.append(path.stat().st_mtime_ns)
        except OSError:
            stamps.append(0)
    return max(stamps)


@st.cache_data
def load_data(data_stamp: int):
    preds = pd.read_parquet(DATA / "predictions_today.parquet")
    games = pd.read_csv(DATA / "games.csv")
    similar = pd.read_csv(DATA / "similar_games.csv")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text(encoding="utf-8"))

    genre_map: dict[int, str] = {}
    genres_dir = ROOT / "data" / "raw" / "steam" / "genres"
    if genres_dir.exists():
        for path in genres_dir.glob("*.json"):
            try:
                gdata = json.loads(path.read_text(encoding="utf-8"))
                if gdata.get("success"):
                    genre_map[int(path.stem)] = ", ".join(
                        g["description"] for g in gdata.get("genres", []) if g.get("description")
                    )
            except (OSError, ValueError):
                continue
    games["genres"] = games["appid"].map(lambda a: genre_map.get(int(a), ""))
    info_cols = [
        "appid", "genres", "tags", "developers", "publishers", "release_date",
        "steam_review_score", "steam_review_count", "initial_price_usd",
        "boxart_url", "owners",
    ]
    preds = preds.merge(games[info_cols], on="appid", how="left")
    return preds, similar, metrics


@st.cache_data
def similar_with_prices(similar: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    prices = preds[["appid", "on_sale", "cut", "price_usd", "regular_usd", "has_price"]].rename(
        columns={"appid": "similar_appid"}
    )
    merged = similar.merge(prices, on="similar_appid", how="left")
    return merged[merged["similar_appid"] != merged["appid"]]


def esc(value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return html.escape(str(value))


def fmt_price(value) -> str:
    return "—" if pd.isna(value) else f"${float(value):.2f}"


def fmt_pct(value) -> str:
    return "—" if pd.isna(value) else f"{float(value) * 100:.0f}%"


def _escape_md(text: str) -> str:
    for ch in "\\*_[]`~":
        text = text.replace(ch, "\\" + ch)
    return text


def highlight_match(name: str, query: str) -> str:
    """Выделяет совпавшую часть названия жирным (для подсказок поиска)."""
    pos = name.lower().find(query.lower())
    if pos < 0:
        return _escape_md(name)
    before = _escape_md(name[:pos])
    matched = _escape_md(name[pos:pos + len(query)])
    after = _escape_md(name[pos + len(query):])
    return f"{before}**{matched}**{after}"


ARTWORK_DIR = ROOT / "data" / "raw" / "steam" / "artwork"
STEAM_APPDETAILS_URL = "https://store.steampowered.com/api/appdetails"


def get_artwork(appid: int) -> dict:
    """Актуальные ссылки на картинки игры из Steam (кэш + ленивая загрузка)."""
    appid = int(appid)
    path = ARTWORK_DIR / f"{appid}.json"
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
    # Если кэша ещё нет — запрашиваем актуальные URL у Steam и сохраняем
    try:
        response = requests.get(
            STEAM_APPDETAILS_URL,
            params={"appids": appid, "cc": "us", "l": "en", "filters": "basic"},
            timeout=8,
            headers={"User-Agent": "SteamDiscountStudentProject/0.1"},
        )
        if response.status_code == 200:
            entry = (response.json() or {}).get(str(appid)) or {}
            if entry.get("success"):
                data = entry.get("data") or {}
                artwork = {
                    "success": True,
                    "name": data.get("name", ""),
                    "header_image": data.get("header_image", ""),
                    "capsule_image": data.get("capsule_image", ""),
                    "capsule_imagev5": data.get("capsule_imagev5", ""),
                }
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(artwork, ensure_ascii=False, indent=2), encoding="utf-8")
                return artwork
    except (requests.RequestException, ValueError, OSError):
        pass
    return {}


def steam_image(appid: int, kind: str = "header") -> str:
    """Актуальная картинка игры: header (460x215) или capsule (231x87)."""
    artwork = get_artwork(appid)
    if kind == "capsule":
        if artwork.get("capsule_image"):
            return artwork["capsule_image"]
        return f"https://cdn.cloudflare.steamstatic.com/steam/apps/{int(appid)}/capsule_231x87.jpg"
    if artwork.get("header_image"):
        return artwork["header_image"]
    return f"https://shared.akamai.steamstatic.com/store_item_assets/steam/apps/{int(appid)}/header.jpg"


def pick_multiclass(metrics: dict) -> str:
    models = metrics["models"]
    if "hgb_binary" in models and "hgb_multiclass" in models:
        return "hgb"
    if "ordinal_logreg" in models and "multiclass_logreg" in models:
        if models["ordinal_logreg"]["test"]["f1_macro"] >= models["multiclass_logreg"]["test"]["f1_macro"]:
            return "ordinal"
    return "multinomial"


preds, similar, metrics = load_data(_data_stamp())
similar = similar_with_prices(similar, preds)
mc_kind = pick_multiclass(metrics)
prob_cols = [f"proba_ord_{c}" if mc_kind == "ordinal" else f"proba_class_{c}" for c in CLASSES]
if mc_kind == "hgb":
    threshold = float(metrics["models"]["hgb_binary"].get("tuned_threshold_from_valid", 0.5))
else:
    threshold = float(metrics["models"]["binary_logreg"].get("tuned_threshold_from_valid", 0.5))
snapshot_date = str(preds["date"].iloc[0]) if len(preds) else "—"

all_names = sorted(preds["name"].dropna().astype(str).unique().tolist())
default_game = "Hades" if "Hades" in all_names else all_names[0]
if st.session_state.get("selected_game") not in all_names:
    st.session_state["selected_game"] = default_game
if st.session_state.get("game_picker") not in all_names:
    st.session_state["game_picker"] = st.session_state["selected_game"]
if st.session_state.get("page") not in ("game", "all"):
    st.session_state["page"] = "game"
if "custom_theme" not in st.session_state:
    st.session_state["custom_theme"] = True


def _open_game(name: str) -> None:
    """Открыть страницу игры (вызывается кнопками-названиями и подсказками)."""
    st.session_state["selected_game"] = name
    st.session_state["game_picker"] = name
    st.session_state["page"] = "game"
    st.session_state["search_query"] = ""


def _pick_suggestion(name: str) -> None:
    _open_game(name)


def _select_from_dropdown() -> None:
    """Выбор игры в выпадающем списке всегда открывает её страницу."""
    picked = st.session_state.get("game_picker")
    if picked in all_names:
        st.session_state["selected_game"] = picked
    st.session_state["page"] = "game"
    st.session_state["search_query"] = ""


def _go_search() -> None:
    st.session_state["page"] = "game"
    st.session_state["search_query"] = ""


def _go_all() -> None:
    st.session_state["page"] = "all"
    st.session_state["search_query"] = ""


def _toggle_custom_theme() -> None:
    st.session_state["custom_theme"] = not st.session_state.get("custom_theme", True)


# Кнопка Custom в шапке (рядом с меню Streamlit); CSS выносит её в правый верхний угол
st.button("Custom", key="custom_theme_btn", on_click=_toggle_custom_theme)

# ------------------------------------------------------------------ Верхний поиск
with st.container(key="top_search"):
    query = st.text_input(
        "Поиск игры",
        key="search_query",
        placeholder="Поиск игры…",
        live="300ms",
        label_visibility="collapsed",
    )
    query_clean = (query or "").strip()
    matches: list[str] = []
    if query_clean:
        q = query_clean.lower()
        # Сначала ищем совпадение с началом названия или любого слова в нём
        # (чтобы «had» находил Hades, а не Shadow of Mordor).
        word_prefix = [
            n for n in all_names
            if n.lower().startswith(q)
            or any(word.startswith(q) for word in re.findall(r"\w+", n.lower()))
        ]
        if word_prefix:
            word_prefix.sort(key=lambda n: (not n.lower().startswith(q), n.lower()))
            matches = word_prefix
        else:
            matches = sorted((n for n in all_names if q in n.lower()), key=str.lower)

        if matches:
            with st.container(key="suggestions_panel"):
                for i, name in enumerate(matches[:8]):
                    st.button(
                        highlight_match(name, query_clean),
                        key=f"suggestion_{i}",
                        on_click=_pick_suggestion,
                        args=(name,),
                        width="stretch",
                    )
        else:
            st.markdown("<div class='search-empty'>Такой игры нет</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ Sidebar
st.sidebar.markdown("## 🎮 Скидки Steam")
st.sidebar.caption(f"Прогноз на {snapshot_date} · цены в USD")

effective_page = "game" if query_clean else st.session_state["page"]
with st.sidebar.container(key="nav_menu"):
    st.button("📅 Будущие скидки", key="nav_future", on_click=_go_all, width="stretch")

_active_nav = "nav_future" if effective_page == "all" else None
if _active_nav:
    st.markdown(
        f"<style>section[data-testid='stSidebar'] div.st-key-{_active_nav} button[kind='secondary'] "
        "{ border-color: var(--ui-accent) !important; color: var(--ui-accent) !important; "
        "background: var(--ui-accent-bg) !important; }</style>",
        unsafe_allow_html=True,
    )

if query_clean and not matches:
    # Тему нужно применить до st.stop(): иначе кастомный фон не успевает добавиться
    # и страница «Такой игры нет» остаётся на светлой теме.
    if st.session_state.get("custom_theme"):
        inject_custom_theme(0)
    st.markdown(
        "<div class='card' style='text-align:center;padding:34px 20px;'>"
        "<div class='hero-title' style='font-size:1.5rem;margin-bottom:8px;'>Такой игры нет</div>"
        f"<div class='price-cap' style='font-size:.9rem;'>В списке топ-1000 нет игры по запросу "
        f"«{esc(query_clean)}». Проверь название или попробуй другой запрос.</div>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.markdown(FOOTER_HTML, unsafe_allow_html=True)
    st.stop()

if query_clean:
    selected_name = matches[0]  # предпросмотр первой подходящей игры, пока идёт ввод
    render_page = "game"
else:
    selected_name = st.sidebar.selectbox(
        "Игра", all_names, key="game_picker", on_change=_select_from_dropdown
    )
    render_page = st.session_state["page"]

if st.session_state.get("custom_theme"):
    if render_page == "game":
        _match = preds.loc[preds["name"] == selected_name, "appid"]
        _bg_index = int(_match.iloc[0]) % len(CUSTOM_BG_FILES) if len(_match) else 0
    else:
        _bg_index = 0
    inject_custom_theme(_bg_index)

# ------------------------------------------------------------------ Страница «Будущие скидки»
if render_page == "all":
    st.markdown(
        "<div class='hero-title' style='font-size:1.8rem;margin-bottom:8px;'>"
        "Будущие скидки</div>",
        unsafe_allow_html=True,
    )

    non_sale = preds[~preds["on_sale"].fillna(False)].copy()
    non_sale["_sort"] = non_sale["proba_14"].fillna(-1)
    genre_options = sorted(
        {g.strip() for gs in preds["genres"].dropna() for g in str(gs).split(",") if g.strip()}
    )
    fc1, fc2, fc3 = st.columns([1.6, 1.1, 1.3], gap="small")
    with fc1:
        chosen_genre = st.selectbox("Жанр", ["Все жанры"] + genre_options, key="all_genre_filter")
    with fc2:
        limit_choice = st.selectbox("Показать", [30, 60, 100, "Все"], index=1, key="all_limit")
    with fc3:
        sort_choice = st.selectbox(
            "Сортировка",
            ["Сначала высокие шансы", "Сначала низкие шансы"],
            key="all_sort",
        )
    if chosen_genre != "Все жанры":
        non_sale = non_sale[
            non_sale["genres"].fillna("").apply(
                lambda s: chosen_genre in [g.strip() for g in str(s).split(",")]
            )
        ]
    non_sale = non_sale.sort_values(
        "_sort", ascending=(sort_choice == "Сначала низкие шансы")
    )

    total = len(non_sale)
    show_n = total if limit_choice == "Все" else min(int(limit_choice), total)
    shown = non_sale.head(show_n)

    with st.container(key="all_head_row"):
        hc = st.columns([2.6, 2.2, 2.0, 0.8], gap="small")
        hc[0].markdown("<div class='col-head'>Игра</div>", unsafe_allow_html=True)
        hc[1].markdown(
            "<div class='col-head'>Шанс, что скидка начнётся<br>в ближайшие 2 недели</div>",
            unsafe_allow_html=True,
        )
        hc[2].markdown("<div class='col-head'>Жанры</div>", unsafe_allow_html=True)
        hc[3].markdown("<div class='col-head'>Цена</div>", unsafe_allow_html=True)

    if shown.empty:
        st.info("По выбранному жанру игр не найдено.")
    else:
        with st.container(key="all_list_card"):
            for game in shown.itertuples(index=False):
                with st.container(key=f"all_row_{int(game.appid)}"):
                    rc = st.columns([2.6, 2.2, 2.0, 0.8], vertical_alignment="center", gap="small")
                    with rc[0]:
                        st.button(
                            _escape_md(str(game.name)),
                            key=f"open_all_{int(game.appid)}",
                            on_click=_open_game,
                            args=(str(game.name),),
                        )
                    with rc[1]:
                        st.markdown(
                            f"<div class='chance'>{fmt_pct(game.proba_14)}</div>",
                            unsafe_allow_html=True,
                        )
                    with rc[2]:
                        genres_list = [g.strip() for g in str(game.genres or "").split(",") if g.strip()]
                        genres_txt = esc(" · ".join(genres_list[:2]))
                        st.markdown(f"<div class='rec-sub'>{genres_txt}</div>", unsafe_allow_html=True)
                    with rc[3]:
                        st.markdown(
                            f"<div class='price-tag'>{fmt_price(game.price_usd)}</div>",
                            unsafe_allow_html=True,
                        )
    if show_n < total:
        st.caption(f"Показаны {show_n} из {total}")
    st.markdown(FOOTER_HTML, unsafe_allow_html=True)
    st.stop()

row = preds[preds["name"] == selected_name].iloc[0]

# ------------------------------------------------------------------ Шапка игры
genres_list = [g.strip() for g in str(row.get("genres") or "").split(",") if g.strip()][:4]
chips = [f"<span class='chip'>{esc(g)}</span>" for g in genres_list]
if pd.notna(row.get("developers")) and str(row.get("developers")).strip():
    chips.append(f"<span class='chip'>{esc(row['developers'])}</span>")
if pd.notna(row.get("release_date")) and str(row.get("release_date")).strip():
    chips.append(f"<span class='chip'>{esc(str(row['release_date'])[:4])}</span>")
appid_int = int(row["appid"])
fallback_img = esc(row.get("boxart_url") or "")
onerror = (
    f"this.onerror=null;this.src='{fallback_img}';" if fallback_img else "this.style.display='none';"
)
cover_html = (
    f"<img class='game-cover' src='{steam_image(appid_int, 'header')}' alt='' "
    f"onerror=\"{onerror}\">"
)

if bool(row.get("on_sale")):
    price_html = (
        "<div class='price-card sale'>"
        f"<div class='disc-badge'>−{int(row['cut'])}%</div>"
        f"<div class='price-big'>{fmt_price(row['price_usd'])}</div>"
        f"<div class='price-old'>{fmt_price(row['regular_usd'])}</div>"
        "</div>"
    )
elif bool(row.get("has_price")):
    price_html = (
        "<div class='price-card'>"
        f"<div class='price-big'>{fmt_price(row['price_usd'])}</div>"
        "<div class='price-cap'>обычная цена</div>"
        "</div>"
    )
else:
    price_html = (
        "<div class='price-card'><div class='price-big'>—</div>"
        "<div class='price-cap'>цены нет</div></div>"
    )

st.markdown(
    "<div class='game-head'>"
    f"{cover_html}"
    "<div class='game-info'>"
    f"<div class='hero-title'>{esc(row['name'])}</div><div>{''.join(chips)}</div>"
    "</div>"
    f"{price_html}"
    "</div>",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------ Прогноз
if bool(row.get("on_sale")):
    st.markdown(
        "<div class='card sale-banner'>🔥 Сейчас на скидке — ждать следующую не нужно</div>",
        unsafe_allow_html=True,
    )
else:
    proba14 = float(row["proba_14"]) if pd.notna(row["proba_14"]) else float("nan")
    if pd.isna(proba14):
        st.info("Прогноз для этой игры недоступен.")
    else:
        pct = max(0.0, min(1.0, proba14))
        is_yes = proba14 >= threshold
        verdict = "скорее будет" if is_yes else "скорее не будет"
        pill_cls = "yes" if is_yes else "no"

        # Интерпретация 4 классов в 3 понятные группы сроков (внутри «Подробнее»)
        probs = [max(float(row[c]), 0.0) if pd.notna(row[c]) else 0.0 for c in prob_cols]
        total = sum(probs) or 1.0
        probs = [p / total for p in probs]
        near = probs[0]                  # 0-14 дней
        mid = probs[1] + probs[2]        # 15-30 и 31-60 дней
        far = probs[3]                   # 60+
        groups = [
            ("ближайшие 2 недели", near, "seg-near", "#3b82f6"),
            ("через 2 недели – 2 месяца", mid, "seg-mid", "#f59e0b"),
            ("не раньше чем через 2 месяца", far, "seg-far", "#cbd5e1"),
        ]
        dominant = max(groups, key=lambda g: g[1])[0]
        segments = "".join(
            f"<div class='{cls}' style='width:{value * 100:.1f}%;'></div>"
            for _, value, cls, _ in groups
            if value > 0
        )
        legend = "".join(
            f"<span><span class='dot' style='background:{color};'></span>{label} — <b>{value * 100:.0f}%</b></span>"
            for label, value, _, color in groups
        )

        st.markdown(
            "<div class='card'>"
            "<div class='card-title'>Шанс, что скидка начнётся в ближайшие 2 недели</div>"
            f"<div class='prob-row'><div class='prob-value'>{pct * 100:.0f}%</div>"
            f"<span class='pill {pill_cls}'>{verdict}</span></div>"
            "<details class='more'><summary>Подробнее</summary><div class='more-body'>"
            "<div class='card-title'>Когда ждать скидку</div>"
            f"<div class='stacked'>{segments}</div>"
            f"<div class='legend'>{legend}</div>"
            f"<div class='price-cap' style='margin-top:10px;'>Чаще всего ожидается: {dominant}</div>"
            "</div></details></div>",
            unsafe_allow_html=True,
        )

# ------------------------------------------------------------------ Похожие игры
st.markdown("### Похожие игры")
sim_rows = similar[similar["appid"] == int(row["appid"])].sort_values("similar_rank").head(6)
if sim_rows.empty:
    st.info("Для этой игры пока нет рекомендаций.")
else:
    with st.container(key="rec_list_card"):
        for rank_no, (_, sim) in enumerate(sim_rows.iterrows(), start=1):
            with st.container(key=f"rec_row_{rank_no}"):
                c_thumb, c_name, c_sim, c_price = st.columns(
                    [0.65, 2.85, 1.05, 1.05], vertical_alignment="center", gap="small"
                )
                with c_thumb:
                    thumb = steam_image(int(sim["similar_appid"]), "capsule")
                    st.markdown(
                        f"<img class='rec-thumb' src='{thumb}' alt='' loading='lazy' "
                        "onerror=\"this.style.display='none'\">",
                        unsafe_allow_html=True,
                    )
                with c_name:
                    st.button(
                        _escape_md(str(sim["similar_name"])),
                        key=f"open_sim_{rank_no}_{int(sim['similar_appid'])}",
                        on_click=_open_game,
                        args=(str(sim["similar_name"]),),
                    )
                    genres_txt = esc(
                        str(sim.get("similar_genres") or "").replace("; ", " · ").replace(";", " · ")
                    )
                    st.markdown(f"<div class='rec-sub'>{genres_txt}</div>", unsafe_allow_html=True)
                with c_sim:
                    st.markdown(
                        f"<span class='sim'>схожесть {float(sim['similarity']) * 100:.0f}%</span>",
                        unsafe_allow_html=True,
                    )
                with c_price:
                    if bool(sim.get("on_sale")):
                        price_html = (
                            f"<span class='price-tag sale'>−{int(sim['cut'])}% · "
                            f"{fmt_price(sim['price_usd'])}</span>"
                        )
                    elif pd.notna(sim.get("price_usd")):
                        price_html = f"<span class='price-tag'>{fmt_price(sim['price_usd'])}</span>"
                    else:
                        price_html = "<span class='price-tag'>—</span>"
                    st.markdown(price_html, unsafe_allow_html=True)

st.markdown(FOOTER_HTML, unsafe_allow_html=True)
