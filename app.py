"""
Stage 3: End-to-End Hosted Web Application
Project: Biomass Steam Gasification Syngas Composition & LHV Predictor
Department of Chemical Engineering, UET Lahore
Group: Muhammad Zain (2023-CH-268) & Hamna Mazher (2023-CH-240)
Submitted to: Dr. Zohaib Atiq
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# PAGE CONFIG & CLEAN ENGINEERING DASHBOARD CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Biomass Gasification Syngas Predictor | UET Lahore",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Clean Light-Slate Canvas & White Sidebar */
    .stApp {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] * {
        color: #0F172A;
    }
    header[data-testid="stHeader"] {
        background: rgba(241, 245, 249, 0.85) !important;
        backdrop-filter: blur(8px);
    }
    .block-container {
        padding-top: 1.35rem;
        padding-bottom: 2.2rem;
        max-width: 1440px;
    }

    /* Sidebar Section Headers */
    .sb-header {
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: #475569 !important;
        border-bottom: 1px solid #E2E8F0;
        padding-bottom: 0.35rem;
        margin: 0.9rem 0 0.6rem 0;
    }
    .sb-pill {
        font-size: 0.76rem;
        padding: 0.42rem 0.65rem;
        border-radius: 8px;
        margin: 0.15rem 0 0.65rem 0;
        font-weight: 600;
    }
    .sb-ok {
        background: #ECFDF5;
        border: 1px solid #A7F3D0;
        color: #065F46 !important;
    }
    .sb-warn {
        background: #FFFBEB;
        border: 1px solid #FDE68A;
        color: #92400E !important;
    }

    /* Executive Dark-Navy Hero Banner */
    .hero-banner {
        background: linear-gradient(125deg, #0F172A 0%, #1E293B 62%, #064E3B 100%);
        border-radius: 16px;
        padding: 1.3rem 1.6rem;
        margin-bottom: 1.05rem;
        box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
        color: #F8FAFC;
    }
    .hero-kicker {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.11em;
        text-transform: uppercase;
        color: #34D399;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 1.62rem;
        font-weight: 800;
        color: #FFFFFF;
        letter-spacing: -0.02em;
        margin: 0 0 0.32rem 0;
        line-height: 1.2;
    }
    .hero-meta {
        font-size: 0.84rem;
        color: #CBD5E1;
        margin-bottom: 0.78rem;
    }
    .hero-meta strong {
        color: #FFFFFF;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .meta-pill {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.16);
        color: #E2E8F0;
        border-radius: 999px;
        padding: 0.22rem 0.7rem;
        font-size: 0.74rem;
        font-weight: 500;
    }
    .meta-pill.ok {
        background: rgba(16, 185, 129, 0.18);
        border-color: rgba(52, 211, 153, 0.45);
        color: #6EE7B7;
        font-weight: 600;
    }
    .meta-pill.warn {
        background: rgba(245, 158, 11, 0.20);
        border-color: rgba(251, 191, 36, 0.50);
        color: #FDE68A;
        font-weight: 600;
    }

    /* 6-Column Telemetry KPI Strip */
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(6, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.05rem;
    }
    @media (max-width: 1120px) {
        .kpi-grid { grid-template-columns: repeat(3, 1fr); }
    }
    @media (max-width: 640px) {
        .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 4px solid var(--accent, #059669);
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 18px rgba(15, 23, 42, 0.08);
    }
    .kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.35rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .kpi-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--accent, #059669);
    }
    .kpi-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.62rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.1;
    }
    .kpi-unit {
        font-family: 'Inter', sans-serif;
        font-size: 0.76rem;
        font-weight: 600;
        color: #64748B;
        margin-left: 0.22rem;
    }
    .kpi-sub {
        font-size: 0.72rem;
        color: #64748B;
        margin-top: 0.38rem;
    }

    /* Elevated White Cards for Streamlit Bordered Containers */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #E2E8F0 !important;
        border-radius: 14px !important;
        padding: 0.55rem 0.75rem !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }

    /* Card Headings */
    .card-title {
        font-size: 1.0rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.15rem 0;
    }
    .card-sub {
        font-size: 0.78rem;
        color: #64748B;
        margin: 0 0 0.6rem 0;
    }

    /* Summary Strip under Bar Chart */
    .strip-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.6rem;
        margin-top: 0.45rem;
    }
    .strip-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.55rem 0.75rem;
    }
    .strip-lbl {
        font-size: 0.68rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .strip-val {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.05rem;
        font-weight: 700;
        margin-top: 0.12rem;
    }

    /* Downstream Application Matrix Rows */
    .app-row {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.52rem 0.75rem;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        margin-bottom: 0.45rem;
    }
    .app-name {
        font-size: 0.82rem;
        font-weight: 700;
        color: #0F172A;
    }
    .app-req {
        font-size: 0.72rem;
        color: #64748B;
    }
    .status-badge {
        font-size: 0.70rem;
        font-weight: 700;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        letter-spacing: 0.03em;
        white-space: nowrap;
    }
    .st-ready {
        background: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .st-mod {
        background: #FFFBEB;
        color: #B45309;
        border: 1px solid #FDE68A;
    }
    .st-low {
        background: #F1F5F9;
        color: #475569;
        border: 1px solid #CBD5E1;
    }

    /* Clean Segmented Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: #FFFFFF;
        padding: 0.35rem;
        border-radius: 12px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        padding: 0.48rem 1.05rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: #475569;
    }
    .stTabs [aria-selected="true"] {
        background: #0F172A !important;
        color: #FFFFFF !important;
    }

    /* Peak Finder Info Panel */
    .peak-panel {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #059669;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        margin-bottom: 0.75rem;
    }
    .peak-title {
        font-size: 0.88rem;
        font-weight: 800;
        color: #0F172A;
        margin-bottom: 0.55rem;
    }
    .peak-big {
        font-family: 'JetBrains Mono', monospace;
        font-size: 1.55rem;
        font-weight: 700;
        color: #059669;
        margin: 0.15rem 0 0.65rem 0;
    }
    .peak-row {
        font-size: 0.82rem;
        color: #334155;
        margin-bottom: 0.28rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# CONSTANTS, PRESETS & HIGH-CONTRAST SCIENTIFIC PALETTE
# ---------------------------------------------------------------------------
NUMERIC_FEATURES = [
    "Ultimate analysis (wt.%, dry basis) | C",
    "Ultimate analysis (wt.%, dry basis) | H",
    "Ultimate analysis (wt.%, dry basis) | N",
    "Ultimate analysis (wt.%, dry basis) | S",
    "Ultimate analysis (wt.%, dry basis) | O",
    "Ultimate analysis (wt.%, dry basis) | Ash",
    "Proximate analysis (wt. %) | Moisture",
    "Proximate analysis (wt. %) | Volatile matter",
    "Proximate analysis (wt. %) | Fixed carbon",
    "Gasifier conditions | Temperature (°C)",
    "Gasifier conditions | S/B",
]
CATEGORICAL_FEATURES = ["Gasifier conditions | Gasifier type"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PRESETS = {
    "Wood Sawdust (Fluidized Bed, 800 °C)": {
        "C": 48.9, "H": 5.4, "N": 0.25, "S": 0.10, "O": 39.7, "Ash": 5.65,
        "Moisture": 8.0, "VM": 79.9, "FC": 14.45,
        "Temp": 800, "SB": 1.16, "Type": "fluid",
    },
    "Pine Pellets (High-Temp Steam, 850 °C)": {
        "C": 50.8, "H": 6.1, "N": 0.15, "S": 0.05, "O": 41.9, "Ash": 1.0,
        "Moisture": 6.5, "VM": 82.0, "FC": 17.0,
        "Temp": 850, "SB": 1.50, "Type": "fluid",
    },
    "Rice Husk (Fixed Bed, 750 °C)": {
        "C": 38.5, "H": 5.2, "N": 0.55, "S": 0.12, "O": 37.6, "Ash": 18.0,
        "Moisture": 9.5, "VM": 65.2, "FC": 16.8,
        "Temp": 750, "SB": 1.00, "Type": "fix",
    },
    "Custom Feedstock": None,
}

COLORS = {
    "H2": "#059669",     # Emerald
    "CO": "#D97706",     # Amber
    "CO2": "#64748B",    # Slate
    "CH4": "#7C3AED",    # Violet
    "LHV": "#E11D48",    # Crimson
    "H2_CO": "#0284C7",  # Ocean Blue
}

PLOT_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    font=dict(family="Inter, sans-serif", color="#334155", size=12),
)


# ---------------------------------------------------------------------------
# MODEL LOADING & FAST BATCH INFERENCE
# ---------------------------------------------------------------------------
def find_file(filename: str) -> Path | None:
    for candidate in [Path(filename), Path("stage2_outputs") / filename]:
        if candidate.exists():
            return candidate
    return None


def _build_preprocessor() -> ColumnTransformer:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def _train_from_dataset(data_path: Path) -> dict:
    raw_df = None
    if data_path.suffix.lower() == ".csv":
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
            try:
                raw_df = pd.read_csv(data_path, header=[0, 1], encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if raw_df is None:
            raw_df = pd.read_csv(data_path, header=[0, 1], encoding="latin1", encoding_errors="replace")
    else:
        raw_df = pd.read_excel(data_path, header=[0, 1])

    flat_cols = []
    last_c0 = ""
    for c0, c1 in raw_df.columns:
        c0_str = str(c0).strip()
        c1_str = str(c1).strip()
        if c0_str and "Unnamed" not in c0_str:
            last_c0 = c0_str
        col_name = f"{last_c0} | {c1_str}" if (c1_str and "Unnamed" not in c1_str) else last_c0
        col_name = col_name.replace("Â°C", "°C").replace("\ufffdC", "°C").replace("(C)", "(°C)")
        flat_cols.append(col_name)
    raw_df.columns = flat_cols

    missing = [c for c in FEATURE_COLS if c not in raw_df.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}. Available: {list(raw_df.columns)}")

    best_params = dict(learning_rate=0.1, max_depth=2, n_estimators=100, subsample=1.0, random_state=42)
    bundle = {}

    h2_col = "Syngas composition (mole %) | H2"
    df_h2 = raw_df.dropna(subset=[h2_col]).copy()
    X_tr, _, y_tr, _ = train_test_split(df_h2[FEATURE_COLS], df_h2[h2_col], test_size=0.20, random_state=42)
    h2_pipe = Pipeline([("preprocessor", _build_preprocessor()), ("model", GradientBoostingRegressor(**best_params))])
    h2_pipe.fit(X_tr, y_tr)
    bundle["H2"] = h2_pipe

    for gas in ["CO", "CO2", "CH4"]:
        col = f"Syngas composition (mole %) | {gas}"
        sub = raw_df.dropna(subset=[col]).copy()
        pipe = Pipeline([("preprocessor", _build_preprocessor()), ("model", GradientBoostingRegressor(**best_params))])
        pipe.fit(sub[FEATURE_COLS], sub[col])
        bundle[gas] = pipe
    return bundle


@st.cache_resource
def load_models():
    bundle_path = find_file("syngas_models_bundle.joblib")
    if bundle_path is not None:
        try:
            return joblib.load(bundle_path)
        except Exception:
            pass
    for fname in ["Training dataset (1).xlsx", "Training dataset (1).csv"]:
        data_path = find_file(fname)
        if data_path is not None:
            return _train_from_dataset(data_path)
    return None


def vals_to_row(vals: dict) -> dict:
    return {
        "Ultimate analysis (wt.%, dry basis) | C": vals["C"],
        "Ultimate analysis (wt.%, dry basis) | H": vals["H"],
        "Ultimate analysis (wt.%, dry basis) | N": vals["N"],
        "Ultimate analysis (wt.%, dry basis) | S": vals["S"],
        "Ultimate analysis (wt.%, dry basis) | O": vals["O"],
        "Ultimate analysis (wt.%, dry basis) | Ash": vals["Ash"],
        "Proximate analysis (wt. %) | Moisture": vals["Moisture"],
        "Proximate analysis (wt. %) | Volatile matter": vals["VM"],
        "Proximate analysis (wt. %) | Fixed carbon": vals["FC"],
        "Gasifier conditions | Temperature (°C)": vals["Temp"],
        "Gasifier conditions | S/B": vals["SB"],
        "Gasifier conditions | Gasifier type": vals["Type"],
    }


def predict_batch(bundle: dict, rows: list[dict]) -> pd.DataFrame:
    df_in = pd.DataFrame(rows)[FEATURE_COLS]
    out = pd.DataFrame(index=df_in.index)
    for gas in ["H2", "CO", "CO2", "CH4"]:
        if gas in bundle:
            out[gas] = np.clip(bundle[gas].predict(df_in), 0.0, None)
        else:
            out[gas] = 0.0
    out["LHV"] = 0.1078 * out["H2"] + 0.1263 * out["CO"] + 0.3581 * out["CH4"]
    out["H2_CO"] = out["H2"] / np.maximum(out["CO"], 1e-6)
    out["Combustible"] = out["H2"] + out["CO"] + out["CH4"]
    return out


# ---------------------------------------------------------------------------
# SESSION STATE & CALLBACKS
# ---------------------------------------------------------------------------
DEFAULT_PRESET = "Wood Sawdust (Fluidized Bed, 800 °C)"
if "initialized" not in st.session_state:
    st.session_state.preset_selector = DEFAULT_PRESET
    for k, v in PRESETS[DEFAULT_PRESET].items():
        st.session_state[f"in_{k}"] = v
    st.session_state.initialized = True


def _apply_preset():
    vals = PRESETS.get(st.session_state.preset_selector)
    if vals is not None:
        for k, v in vals.items():
            st.session_state[f"in_{k}"] = v


def _set_operating_point(new_temp: int, new_sb: float):
    st.session_state["in_Temp"] = new_temp
    st.session_state["in_SB"] = new_sb


# ---------------------------------------------------------------------------
# LOAD MODEL BUNDLE
# ---------------------------------------------------------------------------
bundle = load_models()
if bundle is None:
    st.error(
        "Model weights could not be loaded. Ensure `Training dataset (1).xlsx` or `Training dataset (1).csv` is in the repository root."
    )
    st.stop()


# ---------------------------------------------------------------------------
# SIDEBAR: PROCESS & FEEDSTOCK CONTROL PANEL
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🎛️ Process Controls")
st.sidebar.selectbox(
    "Feedstock Preset",
    list(PRESETS.keys()),
    key="preset_selector",
    on_change=_apply_preset,
)

st.sidebar.markdown('<div class="sb-header">1. Gasifier Operating Conditions</div>', unsafe_allow_html=True)
temp_c = st.sidebar.slider("Temperature (°C)", 600, 920, step=10, key="in_Temp")
sb_ratio = st.sidebar.slider("Steam-to-Biomass, S/B (kg/kg)", 0.30, 3.10, step=0.05, key="in_SB")
gasifier_type = st.sidebar.radio(
    "Reactor Configuration",
    ["fluid", "fix"],
    horizontal=True,
    key="in_Type",
    format_func=lambda x: "Fluidized Bed" if x == "fluid" else "Fixed Bed",
)

st.sidebar.markdown('<div class="sb-header">2. Ultimate Analysis (wt.%, dry)</div>', unsafe_allow_html=True)
u1, u2 = st.sidebar.columns(2)
with u1:
    c_wt = st.number_input("C (wt.%)", 30.0, 60.0, step=0.5, key="in_C")
    o_wt = st.number_input("O (wt.%)", 25.0, 55.0, step=0.5, key="in_O")
    s_wt = st.number_input("S (wt.%)", 0.0, 1.0, step=0.02, key="in_S")
with u2:
    h_wt = st.number_input("H (wt.%)", 3.0, 8.0, step=0.1, key="in_H")
    n_wt = st.number_input("N (wt.%)", 0.0, 10.0, step=0.05, key="in_N")
    ash_wt = st.number_input("Ash (wt.%)", 0.0, 20.0, step=0.2, key="in_Ash")

ult_sum = c_wt + h_wt + o_wt + n_wt + s_wt + ash_wt
ult_ok = 98.0 <= ult_sum <= 102.0
st.sidebar.markdown(
    f'<div class="sb-pill {"sb-ok" if ult_ok else "sb-warn"}">'
    f'Ultimate Balance: {ult_sum:.2f} wt.% {"✓" if ult_ok else "(Target ~100%)"}</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown('<div class="sb-header">3. Proximate Analysis (wt.%)</div>', unsafe_allow_html=True)
p1, p2 = st.sidebar.columns(2)
with p1:
    moist_wt = st.number_input("Moisture", 0.0, 15.0, step=0.5, key="in_Moisture")
    fc_wt = st.number_input("Fixed Carbon", 5.0, 30.0, step=0.5, key="in_FC")
with p2:
    vm_wt = st.number_input("Volatile Matter", 50.0, 90.0, step=0.5, key="in_VM")

prox_sum = vm_wt + fc_wt + ash_wt
prox_ok = 97.0 <= prox_sum <= 103.0
st.sidebar.markdown(
    f'<div class="sb-pill {"sb-ok" if prox_ok else "sb-warn"}">'
    f'Dry Proximate (VM+FC+Ash): {prox_sum:.1f}% {"✓" if prox_ok else ""}</div>',
    unsafe_allow_html=True,
)

in_domain = (600 <= temp_c <= 920) and (0.3 <= sb_ratio <= 3.1) and (0.2 <= ash_wt <= 15.3)
if not in_domain:
    st.sidebar.warning(
        f"Ash ({ash_wt:.1f} wt.%) exceeds the validated 0.2–15.3 wt.% training boundary."
    )

user_vals = {
    "C": c_wt, "H": h_wt, "N": n_wt, "S": s_wt, "O": o_wt, "Ash": ash_wt,
    "Moisture": moist_wt, "VM": vm_wt, "FC": fc_wt,
    "Temp": temp_c, "SB": sb_ratio, "Type": gasifier_type,
}

# Live Prediction
res = predict_batch(bundle, [vals_to_row(user_vals)]).iloc[0]

# ---------------------------------------------------------------------------
# 1. EXECUTIVE HERO BANNER
# ---------------------------------------------------------------------------
domain_pill = (
    '<span class="meta-pill ok">● Within Validated Domain</span>'
    if in_domain
    else '<span class="meta-pill warn">▲ Extrapolation Regime (High Ash)</span>'
)

st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-kicker">Department of Chemical Engineering • UET Lahore</div>
        <div class="hero-title">⚗️ Biomass Steam Gasification Syngas &amp; LHV Simulator</div>
        <div class="hero-meta">
            <strong>Group:</strong> Muhammad Zain (2023-CH-268) &amp; Hamna Mazher (2023-CH-240)
            &nbsp;|&nbsp; <strong>Submitted to:</strong> Dr. Zohaib Atiq
        </div>
        <div class="pill-row">
            {domain_pill}
            <span class="meta-pill">Model: Tuned GBR (N = 103)</span>
            <span class="meta-pill">Reactor: {"Fluidized Bed" if gasifier_type == "fluid" else "Fixed Bed"}</span>
            <span class="meta-pill">Active Set Point: {temp_c} °C • S/B {sb_ratio:.2f}</span>
            <span class="meta-pill">Bounds: 600–920 °C | S/B 0.3–3.1 | Ash 0.2–15.3%</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 2. TELEMETRY KPI STRIP
# ---------------------------------------------------------------------------
h2_co_tag = "Synthesis Grade" if res["H2_CO"] >= 2.0 else ("Balanced Fuel" if res["H2_CO"] >= 1.0 else "CO-Rich Gas")
lhv_tag = "High Calorific" if res["LHV"] >= 11.5 else ("Medium Calorific" if res["LHV"] >= 9.0 else "Lean Syngas")

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card" style="--accent: {COLORS['H2']};">
            <div class="kpi-label">Hydrogen (H₂) <span class="kpi-dot"></span></div>
            <div class="kpi-val">{res['H2']:.2f}<span class="kpi-unit">mol%</span></div>
            <div class="kpi-sub">Clean energy carrier</div>
        </div>
        <div class="kpi-card" style="--accent: {COLORS['CO']};">
            <div class="kpi-label">Carbon Monoxide <span class="kpi-dot"></span></div>
            <div class="kpi-val">{res['CO']:.2f}<span class="kpi-unit">mol%</span></div>
            <div class="kpi-sub">Combustible • WGS feed</div>
        </div>
        <div class="kpi-card" style="--accent: {COLORS['CO2']};">
            <div class="kpi-label">Carbon Dioxide <span class="kpi-dot"></span></div>
            <div class="kpi-val">{res['CO2']:.2f}<span class="kpi-unit">mol%</span></div>
            <div class="kpi-sub">Inert diluent fraction</div>
        </div>
        <div class="kpi-card" style="--accent: {COLORS['CH4']};">
            <div class="kpi-label">Methane (CH₄) <span class="kpi-dot"></span></div>
            <div class="kpi-val">{res['CH4']:.2f}<span class="kpi-unit">mol%</span></div>
            <div class="kpi-sub">High-LHV hydrocarbon</div>
        </div>
        <div class="kpi-card" style="--accent: {COLORS['LHV']};">
            <div class="kpi-label">Syngas LHV <span class="kpi-dot"></span></div>
            <div class="kpi-val">{res['LHV']:.2f}<span class="kpi-unit">MJ/Nm³</span></div>
            <div class="kpi-sub">{lhv_tag} (STP)</div>
        </div>
        <div class="kpi-card" style="--accent: {COLORS['H2_CO']};">
            <div class="kpi-label">H₂ / CO Ratio <span class="kpi-dot"></span></div>
            <div class="kpi-val">{res['H2_CO']:.2f}<span class="kpi-unit">mol/mol</span></div>
            <div class="kpi-sub">{h2_co_tag}</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# 3. PRIMARY VISUALS: COMPOSITION BAR + LHV GAUGE & DOWNSTREAM MATRIX
# ---------------------------------------------------------------------------
left_col, right_col = st.columns([1.32, 1.0], gap="medium")

with left_col:
    with st.container(border=True):
        hdr_l, hdr_r = st.columns([2.5, 1])
        with hdr_l:
            st.markdown('<div class="card-title">📊 Dry Syngas Molar Composition</div>', unsafe_allow_html=True)
            st.markdown(
                f'<div class="card-sub">Predicted dry basis distribution at {temp_c} °C and S/B = {sb_ratio:.2f}</div>',
                unsafe_allow_html=True,
            )
        with hdr_r:
            export_df = pd.DataFrame([{
                "Preset": st.session_state.preset_selector,
                "Reactor_Type": gasifier_type,
                "Temperature_C": temp_c,
                "SB_Ratio": sb_ratio,
                "H2_mol_pct": round(res["H2"], 3),
                "CO_mol_pct": round(res["CO"], 3),
                "CO2_mol_pct": round(res["CO2"], 3),
                "CH4_mol_pct": round(res["CH4"], 3),
                "LHV_MJ_Nm3": round(res["LHV"], 3),
                "H2_CO_Ratio": round(res["H2_CO"], 3),
            }])
            st.download_button(
                "⬇ Export CSV",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="syngas_prediction_report.csv",
                mime="text/csv",
                use_container_width=True,
            )

        species_names = ["Hydrogen (H₂)", "Carbon Monoxide (CO)", "Carbon Dioxide (CO₂)", "Methane (CH₄)"]
        species_vals = [res["H2"], res["CO"], res["CO2"], res["CH4"]]
        species_colors = [COLORS["H2"], COLORS["CO"], COLORS["CO2"], COLORS["CH4"]]

        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=["H₂", "CO", "CO₂", "CH₄"],
                    y=species_vals,
                    customdata=species_names,
                    text=[f"<b>{v:.1f}%</b>" for v in species_vals],
                    textposition="outside",
                    textfont=dict(size=13, color="#0F172A"),
                    cliponaxis=False,
                    marker=dict(color=species_colors, line=dict(width=0)),
                    width=0.48,
                    hovertemplate="<b>%{customdata}</b><br>Concentration: %{y:.2f} mole %<extra></extra>",
                )
            ]
        )
        fig_bar.update_layout(
            **PLOT_BASE_LAYOUT,
            yaxis=dict(
                title="Concentration (mole %)",
                range=[0, max(species_vals) * 1.24 + 3],
                gridcolor="#E2E8F0",
                zerolinecolor="#CBD5E1",
            ),
            xaxis=dict(title=None, tickfont=dict(size=13, color="#0F172A")),
            height=345,
            margin=dict(l=12, r=12, t=18, b=8),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        comb_pct = res["Combustible"]
        inert_pct = res["CO2"]
        h2_share = (res["H2"] / max(comb_pct, 1e-6)) * 100.0
        st.markdown(
            f"""
            <div class="strip-grid">
                <div class="strip-box">
                    <div class="strip-lbl">Combustible Gas</div>
                    <div class="strip-val" style="color:#059669;">{comb_pct:.1f}%</div>
                </div>
                <div class="strip-box">
                    <div class="strip-lbl">CO₂ Diluent</div>
                    <div class="strip-val" style="color:#475569;">{inert_pct:.1f}%</div>
                </div>
                <div class="strip-box">
                    <div class="strip-lbl">H₂ Share of Fuel</div>
                    <div class="strip-val" style="color:#0284C7;">{h2_share:.1f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with right_col:
    with st.container(border=True):
        st.markdown('<div class="card-title">🔥 Energy Quality &amp; Downstream Readiness</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="card-sub">STP Lower Heating Value &amp; industrial synthesis compatibility</div>',
            unsafe_allow_html=True,
        )

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=res["LHV"],
                number=dict(
                    suffix=" MJ/Nm³",
                    font=dict(family="JetBrains Mono, monospace", size=24, color="#0F172A"),
                    valueformat=".2f",
                ),
                gauge=dict(
                    axis=dict(range=[0, 16], tickwidth=1, tickcolor="#94A3B8", tickfont=dict(size=10, color="#475569")),
                    bar=dict(color=COLORS["LHV"], thickness=0.28),
                    bgcolor="#F8FAFC",
                    borderwidth=1,
                    bordercolor="#E2E8F0",
                    steps=[
                        dict(range=[0, 8], color="#F1F5F9"),
                        dict(range=[8, 12], color="#FEF3C7"),
                        dict(range=[12, 16], color="#D1FAE5"),
                    ],
                    threshold=dict(line=dict(color="#0284C7", width=3), thickness=0.75, value=10.0),
                ),
            )
        )
        fig_gauge.update_layout(
            **PLOT_BASE_LAYOUT,
            height=185,
            margin=dict(l=20, r=20, t=15, b=5),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

        def _badge(ok: bool, near: bool) -> tuple[str, str]:
            if ok:
                return "st-ready", "OPTIMAL"
            if near:
                return "st-mod", "ADJUSTABLE"
            return "st-low", "SUB-OPTIMAL"

        routes = [
            ("Methanol / FT Liquid Synthesis", "Target: H₂/CO ≥ 1.8", *_badge(res["H2_CO"] >= 1.8, res["H2_CO"] >= 1.3)),
            ("PSA Hydrogen Recovery", "Target: H₂ ≥ 40 mole %", *_badge(res["H2"] >= 40.0, res["H2"] >= 32.0)),
            ("IGCC / Gas Turbine Power", "Target: LHV ≥ 10.0 MJ/Nm³", *_badge(res["LHV"] >= 10.0, res["LHV"] >= 8.5)),
            ("Direct Industrial Heating", "Target: Combustible ≥ 65%", *_badge(res["Combustible"] >= 65.0, res["Combustible"] >= 55.0)),
        ]
        st.markdown(
            "".join(
                f"""
                <div class="app-row">
                    <div>
                        <div class="app-name">{name}</div>
                        <div class="app-req">{req}</div>
                    </div>
                    <span class="status-badge {cls}">{lbl}</span>
                </div>
                """
                for name, req, cls, lbl in routes
            ),
            unsafe_allow_html=True,
        )

st.markdown("")

# ---------------------------------------------------------------------------
# 4. DEEP ENGINEERING ANALYTICS TABS
# ---------------------------------------------------------------------------
tab_map, tab_sens, tab_diag, tab_chem = st.tabs([
    "🗺️ 2D Operating Envelope",
    "📈 1D Sensitivity Sweeps",
    "🎯 Stage 2 Diagnostics",
    "⚗️ Reaction Engineering Basis",
])

# --- TAB 1: 2D OPERATING ENVELOPE ---
with tab_map:
    with st.container(border=True):
        ctrl_l, ctrl_r = st.columns([1.2, 2.8])
        with ctrl_l:
            z_metric = st.selectbox(
                "Response Surface Target",
                ["H2", "LHV", "H2_CO", "CO"],
                format_func=lambda k: {
                    "H2": "Hydrogen Yield, H₂ (mole %)",
                    "LHV": "Syngas LHV (MJ/Nm³)",
                    "H2_CO": "H₂ / CO Molar Ratio",
                    "CO": "Carbon Monoxide, CO (mole %)",
                }[k],
            )
        with ctrl_r:
            st.markdown(
                '<div class="card-sub" style="margin-top:1.75rem;">'
                '2D GBR response surface across Temperature (600–920 °C) × S/B Ratio (0.30–3.10) for the active feedstock.'
                '</div>',
                unsafe_allow_html=True,
            )

        # Exact slider-aligned grid so optimal point applies cleanly
        t_grid = np.arange(600, 921, 20)
        sb_grid = np.round(np.arange(0.30, 3.11, 0.15), 2)
        grid_rows = [
            vals_to_row({**user_vals, "Temp": float(t), "SB": float(sb)})
            for sb in sb_grid
            for t in t_grid
        ]
        grid_preds = predict_batch(bundle, grid_rows)
        z_vals = grid_preds[z_metric].values.reshape(len(sb_grid), len(t_grid))

        opt_idx = int(np.argmax(grid_preds[z_metric].values))
        opt_sb = float(sb_grid[opt_idx // len(t_grid)])
        opt_t = int(t_grid[opt_idx % len(t_grid)])
        opt_val = float(grid_preds[z_metric].iloc[opt_idx])

        z_unit = {"H2": "mol%", "LHV": "MJ/Nm³", "H2_CO": "mol/mol", "CO": "mol%"}[z_metric]
        cscale = {"H2": "YlGnBu", "LHV": "OrRd", "H2_CO": "PuBuGn", "CO": "YlOrBr"}[z_metric]

        # Smart label placement so markers never clip near edges
        cur_pos = "bottom center" if sb_ratio > 2.6 else "top center"
        opt_pos = "top center" if opt_sb < 0.8 else "bottom center"

        col_hm, col_opt = st.columns([2.55, 1.0], gap="medium")
        with col_hm:
            fig_hm = go.Figure()
            fig_hm.add_trace(
                go.Contour(
                    x=t_grid,
                    y=sb_grid,
                    z=z_vals,
                    colorscale=cscale,
                    contours=dict(
                        coloring="heatmap",
                        showlabels=True,
                        labelfont=dict(size=10, color="#0F172A"),
                    ),
                    colorbar=dict(
                        title=dict(text=z_unit, font=dict(color="#334155")),
                        tickfont=dict(color="#334155"),
                    ),
                    hovertemplate="Temp: %{x:.0f} °C<br>S/B: %{y:.2f}<br>Predicted: %{z:.2f} " + z_unit + "<extra></extra>",
                )
            )
            fig_hm.add_trace(
                go.Scatter(
                    x=[temp_c],
                    y=[sb_ratio],
                    mode="markers+text",
                    name="Current Set Point",
                    text=["<b>Current</b>"],
                    textposition=cur_pos,
                    textfont=dict(color="#0F172A", size=11),
                    marker=dict(symbol="star", size=16, color="#E11D48", line=dict(color="#FFFFFF", width=2)),
                )
            )
            fig_hm.add_trace(
                go.Scatter(
                    x=[opt_t],
                    y=[opt_sb],
                    mode="markers+text",
                    name="Predicted Peak",
                    text=["<b>Peak</b>"],
                    textposition=opt_pos,
                    textfont=dict(color="#064E3B", size=11),
                    marker=dict(symbol="diamond", size=13, color="#10B981", line=dict(color="#FFFFFF", width=2)),
                )
            )
            fig_hm.update_layout(
                **PLOT_BASE_LAYOUT,
                xaxis=dict(title="Gasifier Temperature (°C)", range=[590, 930], gridcolor="#E2E8F0"),
                yaxis=dict(title="Steam-to-Biomass Ratio, S/B (kg/kg)", range=[0.18, 3.22], gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=410,
                margin=dict(l=12, r=12, t=38, b=12),
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        with col_opt:
            delta_val = max(0.0, opt_val - float(res[z_metric]))
            st.markdown(
                f"""
                <div class="peak-panel">
                    <div class="peak-title">🎯 Envelope Peak Finder</div>
                    <div class="peak-row">Max predicted <strong>{z_metric}</strong>:</div>
                    <div class="peak-big">{opt_val:.2f} <span style="font-size:0.85rem;color:#64748B;">{z_unit}</span></div>
                    <div class="peak-row">🌡️ Optimal Temp: <strong>{opt_t} °C</strong></div>
                    <div class="peak-row">💧 Optimal S/B: <strong>{opt_sb:.2f} kg/kg</strong></div>
                    <div class="peak-row">🏭 Reactor: <strong>{"Fluidized Bed" if gasifier_type=="fluid" else "Fixed Bed"}</strong></div>
                    <hr style="border:none;border-top:1px solid #E2E8F0;margin:0.65rem 0;">
                    <div class="peak-row">
                        Gain over current set point:<br>
                        <strong style="color:#0284C7;font-family:'JetBrains Mono',monospace;">+{delta_val:.2f} {z_unit}</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.button(
                "⚡ Apply Optimal Set Point",
                on_click=_set_operating_point,
                args=(opt_t, opt_sb),
                type="primary",
                use_container_width=True,
            )

# --- TAB 2: 1D SENSITIVITY SWEEPS ---
with tab_sens:
    c_t, c_sb = st.columns(2, gap="medium")

    with c_t:
        with st.container(border=True):
            st.markdown('<div class="card-title">🌡️ Temperature Sweep (Constant S/B)</div>', unsafe_allow_html=True)
            temps = np.linspace(600, 920, 33)
            df_t = predict_batch(bundle, [vals_to_row({**user_vals, "Temp": float(t)}) for t in temps])

            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(
                x=temps, y=df_t["H2"], mode="lines+markers", name="H₂ (mol%)",
                line=dict(color=COLORS["H2"], width=2.8), marker=dict(size=4),
            ))
            fig_t.add_trace(go.Scatter(
                x=temps, y=df_t["CO"], mode="lines", name="CO (mol%)",
                line=dict(color=COLORS["CO"], width=2.2),
            ))
            fig_t.add_trace(go.Scatter(
                x=temps, y=df_t["LHV"], mode="lines", name="LHV (MJ/Nm³)", yaxis="y2",
                line=dict(color=COLORS["LHV"], width=2.4, dash="dot"),
            ))
            fig_t.add_vline(
                x=temp_c, line_dash="dash", line_color="#0284C7",
                annotation_text=f" {temp_c} °C", annotation_position="top left",
                annotation_font_color="#0284C7",
            )
            fig_t.update_layout(
                **PLOT_BASE_LAYOUT,
                xaxis=dict(title="Temperature (°C)", gridcolor="#E2E8F0"),
                yaxis=dict(title="Gas Concentration (mole %)", gridcolor="#E2E8F0"),
                yaxis2=dict(
                    title=dict(text="LHV (MJ/Nm³)", font=dict(color=COLORS["LHV"])),
                    overlaying="y", side="right", showgrid=False,
                    tickfont=dict(color=COLORS["LHV"]),
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                height=370,
                margin=dict(l=12, r=12, t=42, b=12),
            )
            st.plotly_chart(fig_t, use_container_width=True)

    with c_sb:
        with st.container(border=True):
            st.markdown('<div class="card-title">💧 Steam-to-Biomass (S/B) Sweep (WGS Shift)</div>', unsafe_allow_html=True)
            sbs = np.linspace(0.3, 3.1, 29)
            df_sb = predict_batch(bundle, [vals_to_row({**user_vals, "SB": float(sb)}) for sb in sbs])

            fig_s = go.Figure()
            fig_s.add_trace(go.Scatter(
                x=sbs, y=df_sb["H2"], mode="lines+markers", name="H₂ (mol%)",
                line=dict(color=COLORS["H2"], width=2.8), marker=dict(size=4),
            ))
            fig_s.add_trace(go.Scatter(
                x=sbs, y=df_sb["CO"], mode="lines+markers", name="CO (mol%)",
                line=dict(color=COLORS["CO"], width=2.2), marker=dict(size=4, symbol="square"),
            ))
            fig_s.add_trace(go.Scatter(
                x=sbs, y=df_sb["CO2"], mode="lines", name="CO₂ (mol%)",
                line=dict(color=COLORS["CO2"], width=2.0, dash="dash"),
            ))
            fig_s.add_vline(
                x=sb_ratio, line_dash="dash", line_color="#0284C7",
                annotation_text=f" S/B = {sb_ratio:.2f}", annotation_position="top left",
                annotation_font_color="#0284C7",
            )
            fig_s.update_layout(
                **PLOT_BASE_LAYOUT,
                xaxis=dict(title="Steam-to-Biomass Ratio, S/B (kg/kg)", gridcolor="#E2E8F0"),
                yaxis=dict(title="Dry Gas Concentration (mole %)", gridcolor="#E2E8F0"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                height=370,
                margin=dict(l=12, r=12, t=42, b=12),
            )
            st.plotly_chart(fig_s, use_container_width=True)

# --- TAB 3: STAGE 2 DIAGNOSTICS ---
with tab_diag:
    comp_path = find_file("model_comparison.csv")
    if comp_path:
        with st.container(border=True):
            st.markdown('<div class="card-title">📋 Stage 2 Held-Out Test Performance (H₂ Model)</div>', unsafe_allow_html=True)
            st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2, gap="medium")
    parity_img = find_file("parity_and_residual_plots.png")
    perm_img = find_file("permutation_importance.png")
    with d1:
        if parity_img:
            with st.container(border=True):
                st.image(str(parity_img), caption="Parity & Residual Plots (Optimized GBR)", use_container_width=True)
    with d2:
        if perm_img:
            with st.container(border=True):
                st.image(str(perm_img), caption="Permutation Feature Importance (Held-Out Test Set)", use_container_width=True)

    if not comp_path and not parity_img and not perm_img:
        st.info("Place `model_comparison.csv`, `parity_and_residual_plots.png`, and `permutation_importance.png` in the repo root or `stage2_outputs/`.")

# --- TAB 4: REACTION ENGINEERING INTERPRETATION ---
with tab_chem:
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        with st.container(border=True):
            st.markdown(r"##### 1. Temperature Dominance (+3.30 mol% RMSE Driver)")
            st.markdown(
                r"""
                Higher reactor temperatures favor **endothermic** $\text{H}_2$-generating reactions, driving strong $\text{H}_2$ gains above $750\,^\circ\text{C}$:
                - **Char-Steam Gasification:** $\text{C} + \text{H}_2\text{O} \rightarrow \text{CO} + \text{H}_2 \quad (\Delta H^\circ = +131\text{ kJ/mol})$
                - **Methane Steam Reforming:** $\text{CH}_4 + \text{H}_2\text{O} \rightarrow \text{CO} + 3\text{H}_2 \quad (\Delta H^\circ = +206\text{ kJ/mol})$
                - **Thermal Tar Cracking:** Heavy aromatics crack into light $\text{H}_2$, $\text{CO}$, and $\text{CH}_4$.
                """
            )
    with r2:
        with st.container(border=True):
            st.markdown(r"##### 2. Steam-to-Biomass ($S/B$) & Water-Gas Shift")
            st.markdown(
                r"""
                Increasing $S/B$ raises steam partial pressure, shifting the moderately exothermic **Water-Gas Shift (WGS)** equilibrium forward:
                - **WGS Reaction:** $\text{CO} + \text{H}_2\text{O} \rightleftharpoons \text{CO}_2 + \text{H}_2 \quad (\Delta H^\circ = -41\text{ kJ/mol})$
                - Converts $\text{CO}$ into additional $\text{H}_2$ and $\text{CO}_2$, boosting the $\text{H}_2/\text{CO}$ ratio.
                - Above $S/B \approx 1.8\text{–}2.0$, excess sensible heat load cools the bed and flattens marginal gains.
                """
            )

    r3, r4 = st.columns(2, gap="medium")
    with r3:
        with st.container(border=True):
            st.markdown(r"##### 3. Feedstock Carbon & Volatile Matter")
            st.markdown(
                r"""
                - **Ultimate Carbon ($\text{C}$):** Sets the stoichiometric carbon pool for steam reforming and Boudouard ($\text{C} + \text{CO}_2 \rightleftharpoons 2\text{CO}$) pathways.
                - **Volatile Matter (VM):** Promotes rapid devolatilization into light hydrocarbons that reform into $\text{H}_2$ and $\text{CO}$.
                - **STP LHV Formula:** $\text{LHV} = 0.1078\,y_{\text{H}_2} + 0.1263\,y_{\text{CO}} + 0.3581\,y_{\text{CH}_4}\;\text{MJ/Nm}^3$
                """
            )
    with r4:
        with st.container(border=True):
            st.markdown(r"##### 4. Why Tuned GBR Outperforms Linear Regression")
            st.markdown(
                r"""
                - Coupled equilibrium shifts, tar cracking kinetics, and **fluidized-bed vs. fixed-bed** heat/mass transfer regimes create strong nonlinear interactions.
                - Ordinary Least Squares (OLS) cannot capture these boundaries, explaining why tuned **Gradient Boosting Regression** achieves a **9.55% RMSE** and **19.82% MAE** reduction ($R^2 = 0.7059$).
                """
            )
