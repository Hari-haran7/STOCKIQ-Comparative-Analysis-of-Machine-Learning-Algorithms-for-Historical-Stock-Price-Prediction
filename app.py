import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from ml_model import (
    train_models, get_current_price, backtest_single_date,
    INDIAN_TICKERS, FEATURE_COLS
)

# ─────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────
st.set_page_config(
    page_title="StockIQ",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────
# CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    box-sizing: border-box;
}

/* hide streamlit sidebar toggle & default header */
[data-testid="collapsedControl"] { display: none; }
header[data-testid="stHeader"]   { display: none; }
[data-testid="stSidebar"]        { display: none; }
.block-container { padding-top: 0 !important; max-width: 100% !important; }

/* ── Base ── */
.stApp { background: #0d0d0d; color: #e0e0e0; }

/* ── NAVBAR ── */
.navbar {
    position: sticky; top: 0; z-index: 999;
    background: #111111;
    border-bottom: 1px solid #222;
    padding: 0 36px;
    display: flex; align-items: center; gap: 0;
    height: 64px;
}
.navbar .nav-brand {
    font-size: 19px; font-weight: 700; color: #fff;
    letter-spacing: -0.3px; margin-right: 40px; white-space: nowrap;
}
.navbar .nav-brand span { color: #3b82f6; }
.nav-tab {
    height: 64px; padding: 0 20px;
    display: inline-flex; align-items: center;
    font-size: 14px; font-weight: 500; color: #888;
    border-bottom: 2px solid transparent;
    cursor: pointer; white-space: nowrap;
    text-decoration: none !important;
    transition: color 0.15s;
    -webkit-text-decoration: none !important;
}
.nav-tab:hover { color: #ccc; text-decoration: none !important; }
.nav-tab.active { color: #fff !important; border-bottom-color: #3b82f6; }
.nav-spacer { flex: 1; }
.nav-tag {
    font-size: 12px; font-weight: 500; color: #3b82f6;
    background: rgba(59,130,246,0.1); border: 1px solid rgba(59,130,246,0.25);
    border-radius: 4px; padding: 3px 9px;
}

/* ── CONTROLS BAR ── */
.ctrl-bar {
    background: #111; border-bottom: 1px solid #1e1e1e;
    padding: 14px 32px; display: flex; align-items: flex-end;
    gap: 20px; flex-wrap: wrap;
}
.ctrl-group { display: flex; flex-direction: column; gap: 5px; }
.ctrl-label {
    font-size: 10px; font-weight: 600; color: #555;
    letter-spacing: 0.8px; text-transform: uppercase;
}

/* ── Streamlit widget overrides inside control bar ── */
.stSelectbox > div > div,
.stDateInput > div > div input {
    background: #1a1a1a !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 6px !important;
    color: #e0e0e0 !important;
    font-size: 13px !important;
    min-height: 36px !important;
}
.stSelectbox > div > div:focus-within,
.stDateInput > div > div input:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.15) !important;
}
.stSelectbox label, .stDateInput label, .stCheckbox label {
    font-size: 10px !important; font-weight: 600 !important;
    color: #555 !important; letter-spacing: 0.8px;
    text-transform: uppercase !important;
}

/* ── Run button ── */
.stButton > button {
    background: #3b82f6 !important; color: #fff !important;
    border: none !important; border-radius: 6px !important;
    font-size: 13px !important; font-weight: 600 !important;
    padding: 0 22px !important; height: 36px !important;
    cursor: pointer; letter-spacing: 0.2px;
    white-space: nowrap;
}
.stButton > button:hover { background: #2563eb !important; }

/* ── QUOTE STRIP ── */
.quote-strip {
    display: flex; gap: 0;
    border-bottom: 1px solid #1a1a1a;
    background: #0d0d0d; padding: 0 32px;
}
.qs-item {
    padding: 12px 24px 12px 0; margin-right: 24px;
    border-right: 1px solid #1a1a1a;
}
.qs-item:last-child { border-right: none; }
.qs-label { font-size: 10px; font-weight: 500; color: #444;
    letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 3px; }
.qs-value { font-size: 18px; font-weight: 600; color: #f0f0f0; }
.qs-delta-up   { font-size: 12px; color: #22c55e; font-weight: 500; }
.qs-delta-down { font-size: 12px; color: #ef4444; font-weight: 500; }

/* ── CONTENT AREA ── */
.content { padding: 28px 32px; }

/* ── Section header ── */
.sh {
    font-size: 11px; font-weight: 600; color: #444;
    letter-spacing: 1.2px; text-transform: uppercase;
    margin: 32px 0 14px 0;
    padding-bottom: 8px; border-bottom: 1px solid #1e1e1e;
}

/* ── Stat cards ── */
.stat-card {
    background: #111; border: 1px solid #1e1e1e;
    border-radius: 8px; padding: 16px 18px;
}
.stat-card .sc-label { font-size: 10px; font-weight: 600; color: #444;
    letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 6px; }
.stat-card .sc-value { font-size: 22px; font-weight: 700; color: #f0f0f0; }
.stat-card .sc-sub   { font-size: 12px; color: #555; margin-top: 3px; }
.stat-card.sc-up   { border-left: 3px solid #22c55e; }
.stat-card.sc-down { border-left: 3px solid #ef4444; }
.stat-card.sc-neu  { border-left: 3px solid #3b82f6; }

/* ── Forecast cards ── */
.fc {
    background: #111; border: 1px solid #1e1e1e;
    border-radius: 8px; padding: 20px; text-align: center;
    position: relative;
}
.fc.fc-best { border-color: #3b82f6; }
.fc .fc-label { font-size: 10px; font-weight: 600; color: #444;
    letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 10px; }
.fc .fc-price { font-size: 28px; font-weight: 700; color: #f0f0f0; }
.fc .fc-delta  { font-size: 12px; margin-top: 6px; }
.fc .fc-badge  {
    position: absolute; top: -1px; right: -1px;
    background: #3b82f6; color: #fff;
    font-size: 9px; font-weight: 600; letter-spacing: 0.5px;
    padding: 3px 10px; border-radius: 0 8px 0 6px;
}

/* ── Accuracy cards ── */
.acrd {
    background: #111; border: 1px solid #1e1e1e;
    border-radius: 8px; padding: 20px 18px;
}
.acrd .acrd-name { font-size: 10px; font-weight: 600; color: #444;
    letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 10px; }
.acrd .acrd-num  { font-size: 40px; font-weight: 700; line-height: 1; }
.acrd .acrd-sub  { font-size: 10px; color: #444; margin-top: 4px;
    letter-spacing: 0.5px; }
.acrd .acrd-row  { display: flex; gap: 0; margin-top: 14px;
    padding-top: 12px; border-top: 1px solid #1e1e1e; }
.acrd .acrd-item { flex: 1; text-align: center; }
.acrd .acrd-iv   { font-size: 14px; font-weight: 600; color: #ccc; }
.acrd .acrd-il   { font-size: 9px; color: #444; text-transform: uppercase;
    letter-spacing: 0.8px; margin-top: 2px; }

/* ── Metrics table ── */
.mt { width: 100%; border-collapse: collapse; font-size: 12px; }
.mt th {
    font-size: 10px; font-weight: 600; color: #444; letter-spacing: 0.8px;
    text-transform: uppercase; padding: 9px 14px; text-align: right;
    border-bottom: 1px solid #222; background: transparent;
}
.mt th:first-child { text-align: left; }
.mt td { padding: 10px 14px; border-bottom: 1px solid #191919;
    color: #ccc; text-align: right; }
.mt td:first-child { text-align: left; font-weight: 600; color: #e0e0e0; }
.mt tr.mt-best td { background: #0f1a2e; }
.mt tr:hover td   { background: #141414; }
.mt .mt-hi { color: #22c55e; font-weight: 600; }

/* ── Ribbon ── */
.ribbon {
    background: #111; border: 1px solid #1e1e1e; border-left: 3px solid #3b82f6;
    border-radius: 6px; padding: 12px 18px;
    font-size: 13px; color: #aaa; margin: 16px 0;
}
.ribbon strong { color: #3b82f6; }
.ribbon b      { color: #e0e0e0; }

/* ── Backtest reveal ── */
.bt-reveal {
    background: #111; border: 1px solid #1e1e1e; border-radius: 8px;
    padding: 28px; text-align: center; margin-bottom: 20px;
}
.bt-reveal .btr-label { font-size: 10px; font-weight: 600; color: #444;
    letter-spacing: 1px; text-transform: uppercase; margin-bottom: 8px; }
.bt-reveal .btr-price { font-size: 52px; font-weight: 700; color: #f0f0f0; line-height: 1; }
.bt-reveal .btr-sub   { font-size: 11px; color: #444; margin-top: 8px; }

/* ── Backtest model cards ── */
.btc {
    background: #111; border: 1px solid #1e1e1e; border-radius: 8px;
    padding: 20px; text-align: center;
}
.btc.btc-win { border-top: 2px solid #22c55e; }
.btc.btc-los { border-top: 2px solid #333; }
.btc .btc-name  { font-size: 10px; font-weight: 600; color: #444;
    letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 10px; }
.btc .btc-pred  { font-size: 28px; font-weight: 700; }
.btc .btc-err   { font-size: 12px; margin-top: 6px; }
.btc .btc-acc   { font-size: 32px; font-weight: 700; margin-top: 12px;
    padding-top: 12px; border-top: 1px solid #1e1e1e; }
.btc .btc-albl  { font-size: 10px; color: #444; letter-spacing: 0.5px;
    text-transform: uppercase; }
.btc .pip {
    display: inline-block; font-size: 10px; font-weight: 500;
    padding: 2px 10px; border-radius: 4px; margin-top: 8px;
}
.pip-g { background: rgba(34,197,94,0.1);  color: #22c55e; border: 1px solid rgba(34,197,94,0.3); }
.pip-a { background: rgba(234,179,8,0.1);  color: #eab308; border: 1px solid rgba(234,179,8,0.3); }
.pip-r { background: rgba(239,68,68,0.1);  color: #ef4444; border: 1px solid rgba(239,68,68,0.3); }

/* ── Landing ── */
.landing { padding: 80px 32px; text-align: center; }
.landing h2 { font-size: 28px; font-weight: 700; color: #e0e0e0; margin-bottom: 10px; }
.landing p  { font-size: 14px; color: #555; line-height: 1.8; max-width: 520px; margin: 0 auto; }

/* ── Padding / alignment fixes ── */
section.main > div.block-container { padding: 0 !important; }
/* quote strip and content get their own padding via inline styles */
/* remove gap between navbar and first widget row */
div[data-testid="stVerticalBlock"] { gap: 0 !important; }
/* remove default top margin on all direct stMarkdown after navbar */
div[data-testid="stMarkdownContainer"] p { margin: 0; }
/* columns in controls bar — consistent vertical alignment */
div[data-testid="stHorizontalBlock"] { align-items: flex-end !important; gap: 16px !important; }
/* quote strip columns */
div[data-testid="column"] { padding: 0 8px !important; }
div[data-testid="column"]:first-child { padding-left: 0 !important; }

/* ── Misc overrides ── */
.stTabs [data-baseweb="tab-list"] { background: transparent !important;
    border-bottom: 1px solid #1e1e1e !important; }
.stTabs [data-baseweb="tab"] {
    font-size: 12px !important; font-weight: 500 !important;
    color: #555 !important; text-transform: uppercase;
    letter-spacing: 0.5px;
}
.stTabs [aria-selected="true"] { color: #e0e0e0 !important;
    border-bottom: 2px solid #3b82f6 !important; }
[data-testid="stMetricValue"] { color: #f0f0f0 !important; font-weight: 600 !important; }
[data-testid="stMetricLabel"] { color: #555 !important; font-size: 10px !important;
    text-transform: uppercase; letter-spacing: 0.8px; }
[data-testid="stMetricDelta"] svg { display: none; }
.stDataFrame { border: 1px solid #1e1e1e !important; border-radius: 6px !important; }
div[data-testid="stDataFrameResizable"] th {
    background: #111 !important; color: #555 !important;
    font-size: 10px !important; text-transform: uppercase !important;
}
div[data-testid="stDataFrameResizable"] td { color: #ccc !important; font-size: 12px !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# MATPLOTLIB DARK THEME
# ─────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#111111",
    "axes.facecolor":    "#111111",
    "axes.edgecolor":    "#222222",
    "axes.labelcolor":   "#666666",
    "xtick.color":       "#444444",
    "ytick.color":       "#444444",
    "text.color":        "#cccccc",
    "grid.color":        "#1e1e1e",
    "grid.linestyle":    "--",
    "grid.alpha":        1.0,
    "lines.linewidth":   1.8,
    "font.family":       "sans-serif",
    "legend.facecolor":  "#111111",
    "legend.edgecolor":  "#222222",
    "legend.fontsize":   9,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "axes.titlecolor":   "#e0e0e0",
    "axes.titlesize":    12,
    "axes.titleweight":  "600",
})

MODEL_COLORS = {
    "Random Forest":     "#3b82f6",
    "Linear Regression": "#f59e0b",
    "XGBoost":           "#10b981",
    "LSTM":              "#a78bfa",
}

METRIC_BETTER = {
    "MAE": "lower", "RMSE": "lower", "MAPE (%)": "lower",
    "R²": "higher", "Directional Acc": "higher", "Within 1% Acc": "higher",
}

# ─────────────────────────────────────────
# STATE — navbar mode via query params
# ─────────────────────────────────────────
params = st.query_params
if "mode" in params:
    st.session_state["mode"] = params["mode"]
if "mode" not in st.session_state:
    st.session_state["mode"] = "live"
mode = st.session_state["mode"]

# ─────────────────────────────────────────
# NAVBAR  — tabs use ?mode= query param links
# so clicking them triggers a real page navigation
# that sets the query param → reruns → updates state
# ─────────────────────────────────────────
live_cls = "nav-tab active" if mode == "live"     else "nav-tab"
bt_cls   = "nav-tab active" if mode == "backtest" else "nav-tab"

st.markdown(f"""
<div class="navbar">
    <div class="nav-brand">Stock <span>Prediction</span></div>
    <a class="{live_cls}"    href="?mode=live"     target="_self">Live Analysis</a>
    <a class="{bt_cls}"      href="?mode=backtest" target="_self">Historical Backtest</a>
    <div class="nav-spacer"></div>
    <div class="nav-tag"></div>
</div>
""", unsafe_allow_html=True)
st.markdown("<div style='height:64px'></div>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# CONTROLS BAR
# ─────────────────────────────────────────
st.markdown(
    "<div style='height:1px;background:#1e1e1e;margin:0'></div>",
    unsafe_allow_html=True
)

if mode == "live":
    cc1, cc2, cc3, cc4, _pad = st.columns([2.2, 1.4, 1.1, 1.0, 4.3])
    with cc1:
        ticker_name = st.selectbox("Stock", list(INDIAN_TICKERS.keys()), key="tk_live")
    with cc2:
        period = st.selectbox("History", ["1y", "2y", "3y", "5y"], index=1, key="per_live")
    with cc3:
        st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
        run_cv = st.checkbox("Cross-Val", value=False, key="cv_live")
    with cc4:
        st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
        run_btn = st.button("Run Analysis", key="run_live")
    bt_btn  = False
    bt_date = None
else:
    cc1, cc2, cc3, _pad = st.columns([2.2, 1.8, 1.0, 5.0])
    with cc1:
        ticker_name = st.selectbox("Stock", list(INDIAN_TICKERS.keys()), key="tk_bt")
    with cc2:
        bt_date = st.date_input(
            "Target Date",
            value=pd.Timestamp.today() - pd.Timedelta(days=30),
            min_value=pd.Timestamp("2020-01-01"),
            max_value=pd.Timestamp.today() - pd.Timedelta(days=2),
            key="bt_date_input"
        )
    with cc3:
        st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
        bt_btn = st.button("Run Backtest", key="run_bt")
    run_btn = False
    period  = "5y"
    run_cv  = False

# ─────────────────────────────────────────
# LIVE QUOTE STRIP
# ─────────────────────────────────────────
with st.spinner(""):
    quote = get_current_price(ticker_name)

if quote:
    chg     = quote["current_price"] - quote["prev_close"]
    chg_pct = (chg / quote["prev_close"]) * 100
    up      = chg >= 0
    qs_cols = st.columns(5)
    strip   = [
        ("Price",      f"₹{quote['current_price']:,.2f}", f"{chg:+.2f}  ({chg_pct:+.2f}%)", up),
        ("Prev Close", f"₹{quote['prev_close']:,.2f}",    None, None),
        ("Day High",   f"₹{quote['day_high']:,.2f}",      None, None),
        ("Day Low",    f"₹{quote['day_low']:,.2f}",       None, None),
        ("Volume",     f"{quote['volume']:,}",              None, None),
    ]
    for col, (lbl, val, d, up_flag) in zip(qs_cols, strip):
        with col:
            d_html = ""
            if d:
                cls    = "qs-delta-up" if up_flag else "qs-delta-down"
                d_html = f"<div class='{cls}'>{d}</div>"
            st.markdown(
                f"<div class='stat-card sc-neu' style='border-left:none;border-radius:0;border-top:none;border-left:none;border-right:none;margin:0'>"
                f"<div class='sc-label'>{lbl}</div>"
                f"<div class='sc-value'>{val}</div>"
                f"{d_html}</div>",
                unsafe_allow_html=True
            )

st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# LIVE ANALYSIS
# ═══════════════════════════════════════════
if run_btn:
    with st.spinner("Training models on live data…"):
        try:
            output = train_models(ticker_name, run_cv=run_cv)
        except Exception as e:
            st.error(str(e)); st.stop()

    results     = output["results"]
    metrics     = output["metrics"]
    model_names = output["model_names"]
    best_model  = output["best_model"]

    st.markdown("<div style='padding:0 32px'>", unsafe_allow_html=True)

    # ── Next-day forecast ──
    st.markdown("<div class='sh'>Next Trading Day Forecast</div>", unsafe_allow_html=True)
    fc_cols = st.columns(len(model_names))
    for col, name in zip(fc_cols, model_names):
        pred    = output["next_day_preds"][name]
        is_best = name == best_model
        if quote:
            diff     = pred - quote["current_price"]
            diff_pct = (diff / quote["current_price"]) * 100
            arrow    = "▲" if diff >= 0 else "▼"
            clr      = "#22c55e" if diff >= 0 else "#ef4444"
            d_html   = f"<div class='fc-delta' style='color:{clr}'>{arrow} ₹{abs(diff):.2f} ({diff_pct:+.2f}%)</div>"
        else:
            d_html = ""
        badge = "<div class='fc-badge'>Best</div>" if is_best else ""
        with col:
            st.markdown(
                f"<div class='fc {'fc-best' if is_best else ''}'>"
                f"{badge}"
                f"<div class='fc-label'>{name}</div>"
                f"<div class='fc-price'>₹{pred:,.2f}</div>"
                f"{d_html}</div>",
                unsafe_allow_html=True
            )

    # ── Winner ribbon ──
    bm = metrics[best_model]
    st.markdown(
        f"<div class='ribbon'>"
        f"Best model: <strong>{best_model}</strong>"
        f" &nbsp;·&nbsp; RMSE <b>₹{bm['RMSE']}</b>"
        f" &nbsp;·&nbsp; R² <b>{bm['R²']}</b>"
        f" &nbsp;·&nbsp; Direction <b>{bm['Directional Acc']}%</b>"
        f" &nbsp;·&nbsp; Within 1% <b>{bm['Within 1% Acc']}%</b>"
        f"</div>",
        unsafe_allow_html=True
    )

    # ── Accuracy cards ──
    st.markdown("<div class='sh'>Model Accuracy</div>", unsafe_allow_html=True)
    ac_cols = st.columns(len(model_names))
    for col, name in zip(ac_cols, model_names):
        m     = metrics[name]
        w1    = m["Within 1% Acc"]
        dacc  = m["Directional Acc"]
        mape  = m["MAPE (%)"]
        r2    = m["R²"]
        color = "#22c55e" if w1 >= 70 else "#f59e0b" if w1 >= 45 else "#ef4444"
        with col:
            st.markdown(
                f"<div class='acrd'>"
                f"<div class='acrd-name'>{'★ ' if name==best_model else ''}{name}</div>"
                f"<div class='acrd-num' style='color:{color}'>{w1:.1f}%</div>"
                f"<div class='acrd-sub'>within 1% of actual price</div>"
                f"<div class='acrd-row'>"
                f"<div class='acrd-item'><div class='acrd-iv'>{dacc:.1f}%</div>"
                f"<div class='acrd-il'>Direction</div></div>"
                f"<div class='acrd-item'><div class='acrd-iv'>{mape:.2f}%</div>"
                f"<div class='acrd-il'>MAPE</div></div>"
                f"<div class='acrd-item'><div class='acrd-iv'>{r2:.3f}</div>"
                f"<div class='acrd-il'>R²</div></div>"
                f"</div></div>",
                unsafe_allow_html=True
            )

    # ── Full metrics table ──
    st.markdown("<div class='sh'>All Metrics</div>", unsafe_allow_html=True)
    metric_keys = list(METRIC_BETTER.keys())
    best_per = {}
    for mk in metric_keys:
        vals = {n: metrics[n][mk] for n in model_names if n in metrics}
        best_per[mk] = min(vals, key=vals.get) if METRIC_BETTER[mk]=="lower" else max(vals, key=vals.get)

    hdr  = "<th>Model</th>" + "".join(f"<th>{k}</th>" for k in metric_keys)
    rows = ""
    for name in model_names:
        if name not in metrics: continue
        m  = metrics[name]
        rc = "mt-best" if name == best_model else ""
        cells = f"<td>{'★ ' if name==best_model else ''}{name}</td>"
        for mk in metric_keys:
            v   = m[mk]
            cls = ' class="mt-hi"' if best_per[mk]==name else ""
            sfx = "%" if ("Acc" in mk or "%" in mk) else ""
            cells += f"<td{cls}>{v}{sfx}</td>"
        rows += f"<tr class='{rc}'>{cells}</tr>"
    st.markdown(
        f"<table class='mt'><thead><tr>{hdr}</tr></thead><tbody>{rows}</tbody></table>",
        unsafe_allow_html=True
    )
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)

    # ── Chart tabs ──
    tab1, tab2, tab3 = st.tabs(["Predicted vs Actual", "Error Analysis", "Feature Importance"])

    with tab1:
        plot_df = results.tail(60).copy()
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7),
                                        gridspec_kw={"height_ratios": [3, 1]})
        ax1.plot(plot_df["Date"], plot_df["Actual_Close"],
                 color="#e0e0e0", linewidth=2, label="Actual", zorder=5)
        for nm, ck in [("Random Forest","Random_Forest_Pred"),
                        ("Linear Regression","Linear_Regression_Pred"),
                        ("XGBoost", "XGBoost_Pred"),
                        ("LSTM","LSTM_Pred")]:
            if ck in plot_df.columns:
                ax1.plot(plot_df["Date"], plot_df[ck],
                         color=MODEL_COLORS[nm], linewidth=1.3,
                         linestyle="--", alpha=0.9, label=nm)
        ax1.set_ylabel("Price (₹)"); ax1.set_title(f"{ticker_name} — Last 60 Days")
        ax1.legend(); ax1.grid(True)

        bec = best_model.replace(" ","_") + "_Error"
        if bec in plot_df.columns:
            med = plot_df[bec].median()
            bc  = ["#22c55e" if e <= med else "#ef4444" for e in plot_df[bec]]
            ax2.bar(plot_df["Date"], plot_df[bec], color=bc, alpha=0.7, width=0.8)
            ax2.axhline(med, color="#f59e0b", linestyle="--", linewidth=1,
                        label=f"Median ₹{med:.2f}")
            ax2.set_ylabel(f"Error ₹  ({best_model})"); ax2.legend(); ax2.grid(True)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with tab2:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7))
        nms  = [n for n in model_names if n in metrics]
        clrs = [MODEL_COLORS[n] for n in nms]

        def _bar(ax, vals, title, ylabel, sfx="", baseline=None):
            bars = ax.bar(nms, vals, color=clrs, alpha=0.85, width=0.5)
            ax.set_title(title, fontsize=10)
            ax.set_ylabel(ylabel); ax.tick_params(axis="x", rotation=12)
            if baseline:
                ax.axhline(baseline, color="#f59e0b", linestyle="--",
                           linewidth=1, label=f"Baseline {baseline}"); ax.legend(fontsize=7)
            for b, v in zip(bars, vals):
                ax.text(b.get_x()+b.get_width()/2, b.get_height()+max(vals)*0.01,
                        f"{v:.2f}{sfx}", ha="center", fontsize=8)
            ax.grid(True, axis="y")

        _bar(axes[0,0], [metrics[n]["RMSE"]            for n in nms], "RMSE ↓",          "₹")
        _bar(axes[0,1], [metrics[n]["MAE"]             for n in nms], "MAE ↓",           "₹")
        _bar(axes[0,2], [metrics[n]["MAPE (%)"]        for n in nms], "MAPE ↓",          "%", "%")
        _bar(axes[1,0], [metrics[n]["R²"]              for n in nms], "R² ↑",            "R²")
        _bar(axes[1,1], [metrics[n]["Directional Acc"] for n in nms], "Direction Acc ↑", "%", "%", 50)
        _bar(axes[1,2], [metrics[n]["Within 1% Acc"]   for n in nms], "Within 1% ↑",    "%", "%")
        plt.tight_layout(pad=2); st.pyplot(fig); plt.close()

        bec2 = best_model.replace(" ","_") + "_Error"
        if bec2 in results.columns:
            errs = results[bec2].dropna()
            fig2, ax = plt.subplots(figsize=(11, 3))
            ax.hist(errs, bins=35, color=MODEL_COLORS.get(best_model,"#3b82f6"),
                    alpha=0.8, edgecolor="#111")
            ax.axvline(errs.mean(),   color="#f59e0b", linestyle="--", linewidth=1.5,
                       label=f"Mean ₹{errs.mean():.2f}")
            ax.axvline(errs.median(), color="#22c55e", linestyle="--", linewidth=1.5,
                       label=f"Median ₹{errs.median():.2f}")
            ax.set_xlabel("Absolute Error (₹)"); ax.set_ylabel("Days")
            ax.set_title(f"Error Distribution — {best_model}")
            ax.legend(); ax.grid(True, axis="y")
            plt.tight_layout(); st.pyplot(fig2); plt.close()

    with tab3:
        fi  = output["feature_importance"].head(20)
        fig, ax = plt.subplots(figsize=(10, 6))
        pal = plt.cm.Blues(np.linspace(0.35, 0.85, len(fi)))
        ax.barh(fi.index[::-1], fi.values[::-1], color=pal[::-1], alpha=0.9)
        ax.set_title("Random Forest — Feature Importances")
        ax.set_xlabel("Importance"); ax.grid(True, axis="x")
        for i, v in enumerate(fi.values[::-1]):
            ax.text(v+0.0003, i, f"{v:.4f}", va="center", fontsize=8)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    if run_cv and output.get("cv_results"):
        st.markdown("<div class='sh'>Cross-Validation RMSE</div>", unsafe_allow_html=True)
        cv   = output["cv_results"]
        cvnm = [n for n in model_names if n in cv]
        fig, ax = plt.subplots(figsize=(8, 3))
        for i, name in enumerate(cvnm):
            mean = cv[name].get("RMSE",{}).get("mean",0)
            std  = cv[name].get("RMSE",{}).get("std",0)
            ax.bar(i, mean, width=0.45, color=MODEL_COLORS.get(name,"#888"),
                   alpha=0.85, yerr=std, capsize=5)
            ax.text(i, mean+std+0.1, f"₹{mean:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(len(cvnm))); ax.set_xticklabels(cvnm, rotation=12)
        ax.set_ylabel("RMSE (₹)"); ax.set_title("Walk-Forward CV"); ax.grid(True, axis="y")
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown("<div class='sh'>Prediction Log — Last 30 Days</div>", unsafe_allow_html=True)
    dcols = ["Date","Actual_Close",
             "Random_Forest_Pred","Random_Forest_Error",
             "Linear_Regression_Pred","Linear_Regression_Error",
             "XGBoost_Pred","XGBoost_Error",
             "LSTM_Pred","LSTM_Error"]
    ddf = results[[c for c in dcols if c in results.columns]].tail(30).copy()
    ddf["Date"] = ddf["Date"].dt.strftime("%d %b %Y")
    for c in ddf.columns[1:]:
        ddf[c] = ddf[c].apply(lambda x: f"₹{x:,.2f}" if pd.notna(x) else "—")
    st.dataframe(ddf, use_container_width=True, hide_index=True)

    st.markdown("</div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# HISTORICAL BACKTEST
# ═══════════════════════════════════════════
elif bt_btn and bt_date:
    target_date_str = str(bt_date)

    with st.spinner(f"Training on data before {target_date_str}… LSTM ~30s"):
        try:
            bt = backtest_single_date(ticker_name, target_date_str)
        except ValueError as e:
            st.error(str(e)); st.stop()
        except Exception as e:
            st.error(f"Error: {e}"); st.stop()

    model_names_bt = list(bt["predictions"].keys())

    st.markdown("<div style='padding:0 32px'>", unsafe_allow_html=True)
    st.markdown(
        f"<div class='sh'>Historical Backtest · {ticker_name} · {target_date_str} "
        f"<span style='color:#555;font-weight:400'>— trained on {bt['train_size']} days before this date</span></div>",
        unsafe_allow_html=True
    )

    # ── Reveal ──
    st.markdown(
        f"<div class='bt-reveal'>"
        f"<div class='btr-label'>Actual Closing Price on {target_date_str}</div>"
        f"<div class='btr-price'>₹{bt['actual_price']:,.2f}</div>"
        f"<div class='btr-sub'>{ticker_name} · NSE · sourced from yfinance</div>"
        f"</div>",
        unsafe_allow_html=True
    )

    # ── Model cards ──
    bt_c = st.columns(len(model_names_bt))
    prev_close = bt.get("prev_close", bt["actual_price"])
    actual_move = bt["actual_price"] - prev_close

    for col, name in zip(bt_c, model_names_bt):
        pred    = bt["predictions"][name]
        err     = bt["errors"][name]
        is_win  = name == bt["winner"]
        color   = MODEL_COLORS.get(name, "#888")
        
        err_clr = "#22c55e" if err["pct_error"] < 1 else "#f59e0b" if err["pct_error"] < 2 else "#ef4444"
        if err["pct_error"] < 1.0:
            pip_c, pip_t = "pip-g", "Within 1%"
        elif err["pct_error"] < 2.0:
            pip_c, pip_t = "pip-a", "Within 2%"
        else:
            pip_c, pip_t = "pip-r", "Outside 2%"
        with col:
            st.markdown(
                f"<div class='btc {'btc-win' if is_win else 'btc-los'}'>"
                f"<div class='btc-name'>{'★ ' if is_win else ''}{name}</div>"
                f"<div class='btc-pred' style='color:{color}'>₹{pred:,.2f}</div>"
                f"<div class='btc-err' style='color:{err_clr}'>"
                f"Error ₹{err['abs_error']:,.2f} · {err['pct_error']:.3f}%</div>"

                f"<span class='pip {pip_c}'>{pip_t}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

    # ── Ribbon ──
    w_err = bt["errors"][bt["winner"]]
    w_pred = bt["predictions"][bt["winner"]]
    st.markdown(
        f"<div class='ribbon'>"
        f"Most accurate: <strong>{bt['winner']}</strong>"
        f" &nbsp;·&nbsp; Error ₹{w_err['abs_error']:,.2f} ({w_err['pct_error']:.3f}%)"
        f" &nbsp;·&nbsp; {'✓ Within 1% of actual' if w_err['within_1pct'] else '✗ Outside 1% band'}"
        f"</div>",
        unsafe_allow_html=True
    )

    # ── Context chart ──
    st.markdown("<div class='sh'>Price Context Around Selected Date</div>", unsafe_allow_html=True)
    ctx       = bt["context_df"].copy()
    ctx["Date"] = pd.to_datetime(ctx["Date"])
    target_ts = pd.Timestamp(target_date_str)

    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(ctx["Date"], ctx["Close"], color="#e0e0e0", linewidth=1.8,
            label="Actual Close", zorder=3)
    if not ctx[ctx["Date"].dt.normalize() == target_ts.normalize()].empty:
        ax.axvline(target_ts, color="#666", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.scatter([target_ts], [bt["actual_price"]], color="#fff", s=80,
                   zorder=6, label=f"Actual ₹{bt['actual_price']:,.2f}")
    for name in model_names_bt:
        pred  = bt["predictions"][name]
        color = MODEL_COLORS.get(name, "#888")
        ax.scatter([target_ts], [pred], color=color, s=65, marker="D", zorder=5)
        ax.annotate(f"{name}\n₹{pred:,.2f}", xy=(target_ts, pred),
                    xytext=(14, 0), textcoords="offset points",
                    color=color, fontsize=8,
                    arrowprops=dict(arrowstyle="-", color=color, alpha=0.4))
    if not ctx.empty:
        train_end = ctx[ctx["Date"] < target_ts]["Date"].max()
        if pd.notna(train_end):
            ax.axvspan(ctx["Date"].min(), train_end, alpha=0.05,
                       color="#3b82f6", label="Training window")
    ax.set_title(f"{ticker_name} — Training window → Target date")
    ax.set_ylabel("Close (₹)"); ax.legend(fontsize=8); ax.grid(True)
    plt.tight_layout(); st.pyplot(fig); plt.close()

    # ── Error table ──
    st.markdown("<div class='sh'>Error Breakdown</div>", unsafe_allow_html=True)
    trows = []
    for name in model_names_bt:
        p   = bt["predictions"][name]
        err = bt["errors"][name]
        trows.append({
            "Model":     ("★ " if name==bt["winner"] else "") + name,
            "Predicted": f"₹{p:,.2f}",
            "Actual":    f"₹{bt['actual_price']:,.2f}",
            "Abs Error": f"₹{err['abs_error']:,.2f}",
            "% Error":   f"{err['pct_error']:.4f}%",
            "Within 1%": "✅" if err["within_1pct"] else "❌",
        })
    st.dataframe(pd.DataFrame(trows), use_container_width=True, hide_index=True)
    st.markdown("</div>", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# LANDING
# ═══════════════════════════════════════════
else:
    st.markdown(
        "<div class='landing'>"
        "<h2>Select a stock and run an analysis</h2>"
        "</div>",
        unsafe_allow_html=True
    )