
"""
DailyCater - meal demand forecasting dashboard
==============================================
Run:      streamlit run dashboard.py      (from the project folder)
Install:  pip install streamlit plotly pandas

Pipeline order (creates the files this dashboard reads):
  generate_daily_meal_demand.py -> train_xgboost_meal_demand.py -> analyze_errors.py -> forecast_next.py

Layout of this file
  1. Configuration      4. Small UI helpers
  2. Theme (CSS)        5. One function per page
  3. Data loading       6. Main
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# ============================================================== 1. CONFIGURATION
OUT = Path("model_outputs")
ANALYSIS = OUT / "analysis"
RAW = Path("data/daily_meal_demand.csv")

SERVICES = ["breakfast", "lunch", "dinner"]
COLOR = {"breakfast": "#F2A93B", "lunch": "#4FB58E", "dinner": "#8A7BE0"}   # accent per service
ICON = {"breakfast": "🥐", "lunch": "🍲", "dinner": "🌙"}
INK, MUTED, ROSE = "#3F3750", "#7D7389", "#FF8FA3"
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

st.set_page_config(page_title="DailyCater", page_icon="🍽️", layout="wide")

# ============================================================== 2. THEME (CSS)
# Rule: every text is DARK, every input/menu is LIGHT, in any Streamlit theme.
THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Quicksand:wght@500;600;700&display=swap');
:root {color-scheme: light;}
html, body, [class*="css"] {font-family:'Quicksand',sans-serif;}
.stApp {background:
  radial-gradient(650px 400px at 5% -5%, #FFE1E8 0%, transparent 60%),
  radial-gradient(650px 450px at 100% 0%, #D9F4E8 0%, transparent 60%),
  radial-gradient(600px 450px at 60% 110%, #E8E1FF 0%, transparent 60%), #FFF8F6;}
header, footer, #MainMenu {visibility:hidden;}
.block-container {padding-top:1.4rem; max-width:1220px;}

/* ---------- readable text everywhere ---------- */
.stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp [data-testid="stMarkdownContainer"] *, .stApp [data-testid="stWidgetLabel"] *,
.stApp [data-testid="stCaptionContainer"] *, .stApp [data-testid="stSidebar"] *,
.stApp [data-testid="stAlert"] *, .stApp [role="radiogroup"] *, .stApp [data-testid="stSlider"] *,
.stApp [data-testid="stTickBar"] *, .stApp [data-baseweb="select"] *, .stApp [data-baseweb="input"] *
  {color:#3F3750 !important; font-family:'Quicksand',sans-serif;}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {font-weight:700 !important;}
.stApp [data-baseweb="select"] > div, .stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"]
  {background:#fff !important; border-color:#F0DDE3 !important; border-radius:16px !important;}
[data-baseweb="popover"], [data-baseweb="popover"] ul, [data-baseweb="calendar"], [data-baseweb="menu"]
  {background:#fff !important;}
[data-baseweb="popover"] * {color:#3F3750 !important;}
section[data-testid="stSidebar"] {background:#FFF3F6; border-right:2px solid #FFE1E8;}
.stApp [data-testid="stAlert"] {background:#FFF6D8 !important; border:2px solid #FFE9A6; border-radius:20px;}

/* ---------- hero ---------- */
.hero {padding:2.2rem 2.6rem; border-radius:36px; position:relative; overflow:hidden; margin-bottom:1.4rem;
  background:linear-gradient(120deg,#FFD9E3 0%,#FFF1BF 50%,#CDF1E3 100%); border:4px solid #fff;
  box-shadow:0 24px 50px -28px rgba(255,143,163,.7);}
.stApp .hero .eyebrow {font-size:.78rem; letter-spacing:.18em; font-weight:700; text-transform:uppercase; color:#C2415F !important;}
.stApp .hero h1 {font-size:3.6rem; line-height:1; margin:.3rem 0 .5rem;}
.stApp .hero p {color:#6B6178 !important; font-size:1.05rem; max-width:540px; margin:0 0 1rem; font-weight:500;}
.blob {position:absolute; border-radius:50%; display:flex; align-items:center; justify-content:center; border:4px solid #fff;
  box-shadow:0 14px 28px -14px rgba(63,55,80,.35); animation:bob 6s ease-in-out infinite;}
.blob.a {right:220px; top:20px; width:92px; height:92px; font-size:2.6rem; background:#FFE9A8;}
.blob.b {right:64px; top:80px; width:130px; height:130px; font-size:3.7rem; background:#BDEBD6; animation-delay:-2s;}
.blob.c {right:240px; top:125px; width:78px; height:78px; font-size:2.1rem; background:#DCD3FF; animation-delay:-4s;}
@keyframes bob {50% {transform:translateY(-12px) rotate(5deg);}}

/* ---------- badges ---------- */
.stApp .badge {display:inline-block; padding:.28rem .85rem; border-radius:99px; font-size:.76rem; font-weight:700;
  background:#fff; color:#A85A12 !important; border:2px solid #FFE2BF; margin:0 .4rem .3rem 0;}
.stApp .badge.g {color:#2F8F6B !important; border-color:#C9EBDC;}
.stApp .badge.r {color:#B5304F !important; border-color:#FFC9D6; background:#FFF0F4;}

/* ---------- cards ---------- */
.card {padding:1.3rem 1.5rem; border-radius:28px; height:100%; position:relative; overflow:hidden;
  background:color-mix(in srgb, var(--c) 17%, white); border:3px solid #fff;
  box-shadow:0 18px 34px -22px var(--c); transition:.3s cubic-bezier(.2,.8,.2,1);}
.card:after {content:""; position:absolute; right:-36px; top:-36px; width:110px; height:110px; border-radius:50%;
  background:var(--c); opacity:.18;}
.card:hover {transform:translateY(-6px); box-shadow:0 26px 42px -20px var(--c);}
.stApp .card .t {color:#7D7389 !important; font-size:.78rem; font-weight:700; text-transform:uppercase; letter-spacing:.12em;}
.stApp .card .n {font-size:3.4rem; font-weight:700; line-height:1.05; margin-top:.3rem;}
.stApp .card .s {color:#7D7389 !important; font-size:.9rem; font-weight:500;}
.stApp .card b {font-weight:700;}
.bar {height:10px; border-radius:9px; background:rgba(255,255,255,.85); margin:.9rem 0 .7rem; position:relative;}
.bar u {position:absolute; left:0; width:100%; height:100%; border-radius:9px; background:var(--c); opacity:.45;}
.bar i {position:absolute; top:-5px; height:20px; width:20px; border-radius:50%; background:var(--c);
  border:4px solid #fff; box-shadow:0 4px 10px rgba(63,55,80,.3); transform:translateX(-50%);}

/* ---------- tabs and chart panels (dark text on pastel, never white) ---------- */
.stTabs [data-baseweb="tab-list"] {gap:.3rem; background:#fff; padding:.35rem; border-radius:99px; width:fit-content;
  box-shadow:0 10px 26px -16px rgba(255,143,163,.8);}
.stApp .stTabs [data-baseweb="tab"] {border-radius:99px; padding:.45rem 1.3rem; background:transparent;}
.stApp .stTabs [data-baseweb="tab"] * {color:#8C849A !important; font-weight:700;}
.stApp .stTabs [aria-selected="true"] {background:linear-gradient(90deg,#FFB3C6,#FFC98F);}
.stApp .stTabs [aria-selected="true"] * {color:#3F3750 !important;}
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display:none;}
[data-testid="stPlotlyChart"] svg text {fill:#3F3750 !important;}
[data-testid="stPlotlyChart"] {background:#fff; border-radius:28px; padding:.6rem; border:3px solid #fff;
  box-shadow:0 18px 34px -26px rgba(255,143,163,.8);}
/* ---------- layout safety: nothing may overflow its box ---------- */
.card, .hero {box-sizing:border-box; max-width:100%;}
.card {min-height:205px; overflow-wrap:anywhere; word-break:break-word;}
.stApp .card .t {display:block; letter-spacing:.08em; line-height:1.3; min-height:2.1em;}
.stApp .card .n {font-size:clamp(2.2rem, 3.2vw, 3.2rem); white-space:nowrap;}
.stApp .card .s {line-height:1.55;}
.chips {display:flex; flex-wrap:wrap; gap:.4rem; margin:.2rem 0 1.1rem;}
.stApp .chips .badge {margin:0; white-space:normal; max-width:100%; line-height:1.3;}
.hero-text {max-width:58%;}
@media (max-width:1000px) {.blob {display:none;} .hero-text {max-width:100%;}}
</style>
"""

# ============================================================== 3. DATA LOADING
@st.cache_data(show_spinner=False)
def load_data() -> dict:
    """Read every file the dashboard needs. Raises FileNotFoundError if the pipeline was not run."""
    raw = pd.read_csv(RAW, parse_dates=["date"])
    context = raw.groupby("date").agg(
        holiday=("is_public_holiday", "max"), event=("is_special_event", "max"),
        ramadan=("is_ramadan", "max"), weather=("weather", "first"),
        temp=("temperature_c", "first"), dow=("day_of_week", "first"))
    return {
        "raw": raw,
        "context": context,
        "cities": raw.drop_duplicates("center_id").set_index("center_id")["city"].to_dict(),
        "svc": pd.read_csv(OUT / "test_predictions_service_level.csv", parse_dates=["date"]),
        "items": pd.read_csv(OUT / "test_predictions_item_level.csv", parse_dates=["date"]),
        "metrics": json.loads((OUT / "metrics.json").read_text())["metrics"],
        "comparison": pd.read_csv(ANALYSIS / "model_comparison.csv"),
        "conditions": pd.read_csv(ANALYSIS / "errors_by_condition.csv"),
        "policy": pd.read_csv(ANALYSIS / "underestimation_report.csv"),
    }


def load_next_forecast():
    """Forecast of the coming days (created by forecast_next.py); None if not created yet."""
    f_svc, f_items = OUT / "forecast_next_service.csv", OUT / "forecast_next_items.csv"
    if not (f_svc.exists() and f_items.exists()):
        return None
    return pd.read_csv(f_svc, parse_dates=["date"]), pd.read_csv(f_items, parse_dates=["date"])


# ============================================================== 4. UI HELPERS
def badge(text: str, kind: str = "") -> str:
    return f'<span class="badge {kind}">{text}</span>'


def card(color: str, label: str, value: str, caption: str, marker: float | None = None) -> str:
    """Pastel card. `marker` (0-100) draws a dot on the range bar."""
    bar = ""
    if marker is not None:
        bar = f'<div class="bar"><u></u><i style="left:{min(max(marker, 0), 100):.0f}%"></i></div>'
    return (f'<div class="card" style="--c:{color}"><div class="t">{label}</div>'
            f'<div class="n">{value}</div>{bar}<div class="s">{caption}</div></div>')


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    """White panel + dark text on EVERY chart element (title, axes, ticks, legend, hover, colorbar)."""
    fig.update_layout(
        template="plotly_white", height=height, paper_bgcolor="#fff", plot_bgcolor="#fff",
        margin=dict(l=10, r=15, t=95, b=10),
        title=dict(x=0.01, y=0.97, xanchor="left", yanchor="top"),
        font=dict(family="Quicksand", color=INK, size=13),
        title_font=dict(family="Quicksand", color=INK, size=16),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=INK), title_font=dict(color=INK)),
        hoverlabel=dict(bgcolor="#fff", font=dict(color=INK), bordercolor="#E7E2EE"),
        coloraxis_colorbar=dict(tickfont=dict(color=INK), title_font=dict(color=INK)))
    axis = dict(gridcolor="rgba(63,55,80,.08)", linecolor="rgba(63,55,80,.25)", zerolinecolor="rgba(63,55,80,.15)",
                tickfont=dict(color=INK), title_font=dict(color=INK), automargin=True)
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show_chart_in(container, fig: go.Figure) -> None:
    show_chart(fig, container)


def show_chart(fig: go.Figure, container=st) -> None:
    """theme=None stops Streamlit from restyling the chart (it would turn the text white in dark mode)."""
    container.plotly_chart(fig, theme=None)


def band_chart(w: pd.DataFrame, service: str, title: str, actual: bool = False, day=None) -> go.Figure:
    """Forecast line with its 80% interval band (optionally actual points and a marker on `day`)."""
    f = go.Figure()
    f.add_trace(go.Scatter(x=w.date, y=w.pred_upper, line=dict(width=0), showlegend=False, hoverinfo="skip"))
    f.add_trace(go.Scatter(x=w.date, y=w.pred_lower, fill="tonexty", line=dict(width=0), name="80% interval",
                           fillcolor="rgba(138,123,224,.15)"))
    f.add_trace(go.Scatter(x=w.date, y=w.pred, name="Forecast", mode="lines+markers",
                           line=dict(color=COLOR[service], width=3),
                           marker=dict(size=7, line=dict(color="#fff", width=1.5))))
    if actual:
        f.add_trace(go.Scatter(x=w.date, y=w.actual, name="Actual", mode="markers",
                               marker=dict(color=ROSE, size=8, line=dict(color="#fff", width=1))))
    if day is not None:
        f.add_shape(type="line", x0=day, x1=day, y0=0, y1=1, yref="paper", line=dict(color="#64748B", dash="dot"))
    f.update_layout(title=title)
    return style_fig(f)


def prepare_qty(row, safety: int) -> float:
    """Meals to prepare: from the point forecast (0%) up to the interval's upper bound (100%)."""
    return row.pred + safety / 100 * (row.pred_upper - row.pred)


def context_badges(c, day: pd.Timestamp) -> str:
    html = badge(WEEKDAYS[int(c.dow)], "g") + badge(f"{c.weather} · {c.temp:.0f}°C", "g")
    if c.ramadan:
        html += badge("🌙 Ramadan")
    if c.holiday:
        html += badge("⚠️ Public holiday: forecast less reliable, add a margin", "r")
    if c.event:
        html += badge("⚠️ Special event: demand may be under-forecast", "r")
    return html


# ============================================================== 5. PAGES
def render_header() -> None:
    st.markdown("""<div class="hero"><div class="hero-text"><div class="eyebrow">✨ smart cafeteria planning</div>
<h1>DailyCater</h1>
<p>AI forecasts of daily meal demand, with honest uncertainty. Cook the right amount, waste less, avoid shortages.</p>
<span class="badge">🧪 Synthetic data</span><span class="badge g">🌳 XGBoost · 80% interval</span></div>
<div class="blob a">🥐</div><div class="blob b">🍲</div><div class="blob c">🌙</div></div>""",
                unsafe_allow_html=True)


def render_sidebar(D: dict) -> tuple[str, pd.Timestamp, int]:
    svc = D["svc"]
    with st.sidebar:
        st.markdown("### 🍡 Controls")
        center = st.selectbox("Cafeteria", sorted(D["cities"]), format_func=lambda c: f"{c} · {D['cities'][c]}")
        lo, hi = svc.date.min(), svc.date.max()
        default = min(max(hi - pd.Timedelta(days=30), lo), hi)          # always inside the available range
        day = st.date_input("Back-test date", value=default.date(), min_value=lo.date(), max_value=hi.date())
        safety = st.slider("Safety level", 0, 100, 50,
                           help="0% = prepare the point forecast, 100% = prepare the upper bound.")
        st.caption("Higher safety → fewer shortages, more leftover food.")
    return center, pd.Timestamp(day), safety


def render_next_service(D: dict, center: str, safety: int) -> None:
    """Real future forecast (no known demand) created by forecast_next.py."""
    data = load_next_forecast()
    if data is None:
        st.info("Run `python forecast_next.py` first: it creates the forecast of the coming days.")
        return
    nx, ni = data
    opts = [d.strftime("%Y-%m-%d") for d in sorted(nx.date.unique())]
    if pd.Timestamp(opts[0]) < pd.Timestamp.today().normalize():
        st.warning("This forecast starts before today. Run `python forecast_next.py` again to refresh it.")
    nd = pd.Timestamp(st.select_slider("Forecast day", options=opts, value=opts[0],
                                       format_func=lambda x: pd.Timestamp(x).strftime("%a %d %b %Y")))
    day_rows = nx[(nx.center_id == center) & (nx.date == nd)].set_index("service")
    since = int(day_rows.days_since_last_record.iloc[0])
    first = day_rows.iloc[0]

    chips = badge(f"{nd:%A}", "g")
    if first.is_public_holiday:
        chips += badge(f"⚠️ Public holiday ({first.holiday_name}): add a margin", "r")
    if first.is_ramadan:
        chips += badge("🌙 Ramadan")
    if first.is_exam_period:
        chips += badge("📚 Exam period")
    chips += (badge("✅ Day after the last real record (calibrated interval)", "g") if since == 1 else
              badge(f"⚠️ {since} days after the last real record: built on forecasted history, less reliable", "r"))
    st.markdown(f"#### {D['cities'][center]} · {nd:%A %d %B %Y}")
    st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
    st.write("")

    for col, s in zip(st.columns(3, gap="large"), SERVICES):
        r = day_rows.loc[s]
        pos = (r.pred - r.pred_lower) / max(r.pred_upper - r.pred_lower, 1) * 100
        col.markdown(card(COLOR[s], f"{ICON[s]} {s}", f"{prepare_qty(r, safety):.0f}",
                          f"Likely range <b>{r.pred_lower:.0f} – {r.pred_upper:.0f}</b> · forecast <b>{r.pred:.0f}</b>",
                          marker=pos), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        s = st.radio("Service", SERVICES, horizontal=True, key="next_service_radio", label_visibility="collapsed")
        w = nx[(nx.center_id == center) & (nx.service == s)]
        show_chart(band_chart(w, s, f"{s.title()} · outlook for the coming days"))
    with right:
        it = ni[(ni.center_id == center) & (ni.date == nd)]
        show_chart(style_fig(px.bar(it, x="menu_item", y="pred", color="service", color_discrete_map=COLOR,
                                         title="Forecast per menu item")))
    st.caption("Assumptions for future days: seasonal-average weather, no promotion or special event, usual prices "
               "(add planned ones in data/planned_inputs.csv). Data is synthetic. The 80% interval is calibrated "
               "for the day after the last real record; later days are less reliable.")


def render_backtest(D: dict, center: str, day: pd.Timestamp, safety: int) -> None:
    """Past dates where the real demand is known: shows how the model would have performed."""
    day_rows = D["svc"][(D["svc"].center_id == center) & (D["svc"].date == day)].set_index("service")
    if day_rows.empty:
        st.info("No back-test data for this date.")
        return
    st.markdown(f"#### {D['cities'][center]} · {day:%A %d %B %Y}")
    st.markdown(f'<div class="chips">{context_badges(D["context"].loc[day], day)}</div>', unsafe_allow_html=True)
    for col, s in zip(st.columns(3, gap="large"), SERVICES):
        r = day_rows.loc[s]
        pos = (r.actual - r.pred_lower) / max(r.pred_upper - r.pred_lower, 1) * 100
        col.markdown(card(COLOR[s], f"{ICON[s]} {s}", f"{prepare_qty(r, safety):.0f}",
                          f"Range <b>{r.pred_lower:.0f} – {r.pred_upper:.0f}</b> · forecast <b>{r.pred:.0f}</b><br>"
                          f"Actual demand: <b>{r.actual:.0f}</b>", marker=pos), unsafe_allow_html=True)
    st.write("")

    left, right = st.columns([1.7, 1], gap="large")
    with left:
        s = st.radio("Service", SERVICES, horizontal=True, key="backtest_service_radio", label_visibility="collapsed")
        w = D["svc"][(D["svc"].center_id == center) & (D["svc"].service == s) &
                     D["svc"].date.between(day - pd.Timedelta(days=21), day + pd.Timedelta(days=9))]
        show_chart(band_chart(w, s, f"{s.title()} · forecast vs actual around the selected date",
                                   actual=True, day=day))
    with right:
        it = D["items"][(D["items"].center_id == center) & (D["items"].date == day)]
        g = go.Figure()
        g.add_bar(x=it.menu_item, y=it.pred, name="Forecast", marker_color=COLOR["lunch"])
        g.add_bar(x=it.menu_item, y=it.actual, name="Actual", marker_color=ROSE)
        g.update_layout(barmode="group", title="Menu-item breakdown")
        show_chart(style_fig(g))


def render_history(D: dict, center: str) -> None:
    h = D["raw"][D["raw"].center_id == center]
    daily = h.groupby(["date", "service"]).demand_meals.sum().reset_index()
    monthly = (daily.assign(month=daily.date.dt.to_period("M").dt.to_timestamp())
                    .groupby(["month", "service"]).demand_meals.mean().reset_index())
    show_chart(style_fig(px.area(monthly, x="month", y="demand_meals", color="service",
                                      color_discrete_map=COLOR,
                                      title=f"Average daily demand per month · {D['cities'][center]}"), 400))

    c1, c2 = st.columns(2, gap="large")
    total = h.groupby("date").demand_meals.sum().reset_index()
    heat = total.assign(dow=total.date.dt.dayofweek, month=total.date.dt.month)\
                .pivot_table(index="dow", columns="month", values="demand_meals", aggfunc="mean")
    heat.index = [d[:3] for d in WEEKDAYS]
    show_chart_in(c1, style_fig(px.imshow(heat, aspect="auto", title="Demand rhythm: weekday × month",
                                        color_continuous_scale=["#FFF6F0", "#FFD6E0", "#F59DB4"]), 360))
    by_day = daily.assign(dow=daily.date.dt.dayofweek).groupby(["dow", "service"]).demand_meals.mean().reset_index()
    by_day["day"] = by_day.dow.map(lambda i: WEEKDAYS[i][:3])
    show_chart_in(c2, style_fig(px.bar(by_day, x="day", y="demand_meals", color="service", barmode="group",
                                     color_discrete_map=COLOR, title="Average demand by weekday"), 360))
    st.caption("Friday and Saturday are the weekend in this dataset.")


def render_performance(D: dict) -> None:
    sm, iv = D["metrics"]["service_level"], D["metrics"]["intervals"]
    comp = D["comparison"].query("level == 'service'").sort_values("MAE", ascending=False)
    base = comp[comp.method.str.startswith("Historical")]["MAE"].iloc[0]

    kpis = [("Service MAE", f"{sm['MAE']:.1f}", "meals per service", COLOR["lunch"]),
            ("Service WMAPE", f"{sm['WMAPE_%']:.1f}%", "weighted % error", COLOR["dinner"]),
            ("vs historical avg", f"−{100 * (base - sm['MAE']) / base:.0f}%", "lower error", COLOR["breakfast"]),
            ("Interval coverage", f"{100 * iv['service_coverage_after']:.0f}%", "target 80%", COLOR["lunch"])]
    for col, (label, value, caption, color) in zip(st.columns(4, gap="medium"), kpis):
        col.markdown(card(color, label, value, caption), unsafe_allow_html=True)
    st.write("")

    c1, c2 = st.columns(2, gap="large")
    short = {"Historical average (weekday)": "Historical average", "Naive: same day last week": "Same day last week",
             "Mean of last 28 days": "28-day mean"}
    comp = comp.assign(method=comp.method.replace(short))
    bars = px.bar(comp, x="MAE", y="method", orientation="h",
                  title="Method comparison · MAE per service")
    bars.update_traces(marker_color=[COLOR["lunch"] if m == "XGBoost" else "#DDE1E6" for m in comp.method])
    show_chart_in(c1, style_fig(bars, 340))

    cond = D["conditions"].assign(value=lambda d: d.value.astype(str))
    cond = cond[cond.value.isin(["1", "rainy", "light_rain"])].copy()
    cond["label"] = cond.condition.where(cond.condition != "weather", "weather: " + cond.value).str.replace("_", " ")
    cond = cond.sort_values("WMAPE_%")
    err = px.bar(cond, x="WMAPE_%", y="label", orientation="h",
                 title="Error when the condition is active (WMAPE %)")
    err.update_traces(marker_color=[ROSE if v > 20 else "#B7A9F0" for v in cond["WMAPE_%"]])
    show_chart_in(c2, style_fig(err, 340))

    st.markdown("#### 🛡️ What should the manager prepare?")
    pol = D["policy"]
    for col, (_, r), color in zip(st.columns(len(pol), gap="large"), pol.iterrows(),
                                  [ROSE, COLOR["breakfast"], COLOR["lunch"]]):
        col.markdown(card(color, r.prepare, f"{r['shortage_days_%']:.0f}%",
                          f"days with a shortage<br>Leftover food: <b>{r['waste_%_of_demand']:.1f}%</b> of demand · "
                          f"Meals missing: <b>{r['meals_short_%_of_demand']:.1f}%</b>"), unsafe_allow_html=True)
    st.write("")
    st.info("**Known limits:** forecasts and intervals are least reliable on public holidays and special events "
            "(few training examples) and for sudden demand shocks. The data is synthetic, so real-world "
            "performance is unknown. Use it as decision support, with a safety margin.")


# ============================================================== 6. MAIN
def main() -> None:
    st.markdown(THEME_CSS, unsafe_allow_html=True)
    try:
        D = load_data()
    except FileNotFoundError as e:
        st.error(f"Missing file: {e.filename}. Run generate_daily_meal_demand.py, train_xgboost_meal_demand.py, "
                 "analyze_errors.py and forecast_next.py first, then start Streamlit from the project folder.")
        st.stop()

    center, day, safety = render_sidebar(D)
    render_header()
    if D["svc"].date.max() < D["raw"].date.max() - pd.Timedelta(days=60):
        st.warning(f"model_outputs looks outdated: predictions end on {D['svc'].date.max():%Y-%m-%d} but the data "
                   f"goes to {D['raw'].date.max():%Y-%m-%d}. Rerun the pipeline and start Streamlit from the project folder.")

    tab_next, tab_back, tab_hist, tab_perf = st.tabs(
        ["🍽️ Next service", "🔮 Back-test", "📈 History", "🎯 Performance"])
    with tab_next:
        render_next_service(D, center, safety)
    with tab_back:
        render_backtest(D, center, day, safety)
    with tab_hist:
        render_history(D, center)
    with tab_perf:
        render_performance(D)


main()