"""
Stage 3: End-to-End Hosted Web Application
Project: Biomass Steam Gasification Syngas Composition & LHV Predictor
Department of Chemical Engineering, UET Lahore
Group: Muhammad Zain (2023-CH-268) & Hamna Mazher (2023-CH-240)
Submitted to: Dr. Zohaib Atiq
"""

from __future__ import annotations

import inspect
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
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Biomass Gasification Syngas Predictor | UET Lahore",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# SMALL UI HELPERS (version-safe)
# ---------------------------------------------------------------------------
def html(markup: str) -> None:
    """Render raw HTML. Leading whitespace is stripped so Markdown never
    mistakes indented HTML for a code block."""
    flat = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(flat, unsafe_allow_html=True)


def _supports_stretch(fn) -> bool:
    """True when `width` accepts 'stretch' (new Streamlit). Older versions use an int."""
    param = inspect.signature(fn).parameters.get("width")
    return param is not None and ("Width" in str(param.annotation) or "stretch" in str(param.annotation))


def stretch(fn, *args, **kwargs):
    """Call a Streamlit widget so that it fills its container, on both new
    (width='stretch') and older (use_container_width=True) Streamlit versions."""
    if _supports_stretch(fn):
        kwargs["width"] = "stretch"
    elif "use_container_width" in inspect.signature(fn).parameters:
        kwargs["use_container_width"] = True
    return fn(*args, **kwargs)


def show_image(path: str, caption: str) -> None:
    params = inspect.signature(st.image).parameters
    if _supports_stretch(st.image):
        st.image(path, caption=caption, width="stretch")
    elif "use_container_width" in params:
        st.image(path, caption=caption, use_container_width=True)
    elif "use_column_width" in params:
        st.image(path, caption=caption, use_column_width=True)
    else:
        st.image(path, caption=caption)


_card_counter = 0


def card():
    """Bordered container that can be styled as a white card."""
    global _card_counter
    _card_counter += 1
    try:
        return st.container(border=True, key=f"card_{_card_counter}")
    except TypeError:  # older Streamlit without `key` on containers
        return st.container(border=True)


def card_head(title: str, sub: str = "") -> None:
    html(
        f'<div class="card-title">{title}</div>'
        + (f'<div class="card-sub">{sub}</div>' if sub else "")
    )


# ---------------------------------------------------------------------------
# STYLE SHEET
# Palette: mineral canvas, furnace ink, one colour per gas species.
# Type: Bricolage Grotesque (headings, big numerals) + IBM Plex Sans (UI).
# ---------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700&family=IBM+Plex+Sans:wght@400;500;600&display=swap');

:root {
    --canvas: #EDF1EF;
    --surface: #FFFFFF;
    --ink: #12231F;
    --ink-soft: #2F423D;
    --muted: #5B6B66;
    --line: #D3DCD8;
    --teal: #0E8F7E;
    --ember: #D9822B;
    --ash: #7B8A94;
    --violet: #6D4FC2;
    --flame: #D6452B;
    --blue: #2B6CB0;
    --ok-bg: #E4F4EF;
    --ok-fg: #0B6B5E;
    --warn-bg: #FBF0DC;
    --warn-fg: #8A5300;
    --low-bg: #E9EEEC;
    --low-fg: #475651;
}

.stApp { background: var(--canvas) !important; color: var(--ink); }
.stApp, .stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
.stApp button, .stApp td, .stApp th {
    font-family: 'IBM Plex Sans', system-ui, -apple-system, 'Segoe UI', sans-serif;
}
h1, h2, h3, h4, h5 {
    font-family: 'Bricolage Grotesque', 'IBM Plex Sans', sans-serif !important;
    color: var(--ink) !important;
    letter-spacing: -0.01em;
}
header[data-testid="stHeader"] { background: transparent !important; }
#MainMenu, footer { visibility: hidden; }
.block-container { padding-top: 2.6rem; padding-bottom: 2.5rem; max-width: 1400px; }

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background: var(--surface) !important;
    border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"][aria-expanded="true"] { min-width: 21rem; }
section[data-testid="stSidebar"] label p { color: var(--ink-soft); font-size: 0.86rem; font-weight: 500; }
.sb-title {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.35rem; font-weight: 700; color: var(--ink); letter-spacing: -0.02em;
}
.sb-sub { font-size: 0.82rem; color: var(--muted); margin: 0.1rem 0 0.8rem 0; line-height: 1.4; }
.sb-sec {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 0.98rem; font-weight: 600; color: var(--ink);
    border-top: 1px solid var(--line);
    padding-top: 0.8rem; margin: 1.1rem 0 0.4rem 0;
}
.sb-hint { font-size: 0.78rem; color: var(--muted); margin: -0.1rem 0 0.5rem 0; }
.check {
    display: flex; align-items: center; gap: 0.5rem;
    font-size: 0.8rem; font-weight: 500;
    padding: 0.4rem 0.6rem; border-radius: 8px; margin: 0.2rem 0 0.5rem 0;
}
.check .check-i {
    width: 18px; height: 18px; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: 0.7rem; font-weight: 700; flex: none;
}
.check.ok { background: var(--ok-bg); color: var(--ok-fg); }
.check.ok .check-i { background: var(--ok-fg); color: #fff; }
.check.warn { background: var(--warn-bg); color: var(--warn-fg); }
.check.warn .check-i { background: var(--warn-fg); color: #fff; }

/* ---------- Page header ---------- */
.page-title {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 2rem; font-weight: 700; letter-spacing: -0.03em;
    color: var(--ink); line-height: 1.15;
}
.page-sub { font-size: 0.95rem; color: var(--muted); margin: 0.35rem 0 0.8rem 0; max-width: 60ch; }
.chips { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 1.1rem; }
.chip {
    font-size: 0.78rem; font-weight: 500; color: var(--ink-soft);
    background: var(--surface); border: 1px solid var(--line);
    border-radius: 999px; padding: 0.22rem 0.75rem;
}
.chip.ok { background: var(--ok-bg); border-color: #B7DFD5; color: var(--ok-fg); font-weight: 600; }
.chip.warn { background: var(--warn-bg); border-color: #EBCF9B; color: var(--warn-fg); font-weight: 600; }

/* ---------- Hero: heating value + composition ribbon ---------- */
.hero {
    display: grid; grid-template-columns: 270px 1fr;
    background: var(--surface); border: 1px solid var(--line);
    border-radius: 14px; overflow: hidden; margin-bottom: 1.2rem;
}
.hero-lhv { background: var(--ink); color: #EEF5F2; padding: 1.3rem 1.5rem; }
.hero-lhv .lbl { font-size: 0.85rem; color: #9DB6AE; }
.hero-lhv .num {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 3.6rem; font-weight: 700; line-height: 1.02;
    letter-spacing: -0.04em; font-variant-numeric: tabular-nums; margin-top: 0.2rem;
}
.hero-lhv .unit { font-size: 0.88rem; color: #9DB6AE; }
.hero-lhv .tag {
    display: inline-block; margin-top: 0.7rem; padding: 0.18rem 0.65rem;
    border-radius: 999px; font-size: 0.76rem; font-weight: 600;
    background: rgba(255, 255, 255, 0.13); color: #fff;
}
.hero-lhv .ratio {
    margin-top: 1.1rem; padding-top: 0.9rem;
    border-top: 1px solid rgba(255, 255, 255, 0.16);
    display: flex; align-items: baseline; justify-content: space-between;
}
.hero-lhv .ratio b {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.5rem; font-variant-numeric: tabular-nums;
}
.hero-lhv .ratio span { font-size: 0.8rem; color: #9DB6AE; }
.hero-comp { padding: 1.2rem 1.5rem 1.1rem 1.5rem; }
.hero-comp .ttl { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.05rem; font-weight: 600; color: var(--ink); }
.hero-comp .sub { font-size: 0.8rem; color: var(--muted); margin: 0.1rem 0 0.8rem 0; }
.ribbon {
    display: flex; height: 52px; border-radius: 9px; overflow: hidden;
    border: 1px solid var(--line);
}
.seg {
    display: flex; align-items: center; justify-content: center;
    color: #fff; font-size: 0.82rem; font-weight: 600;
    white-space: nowrap; overflow: hidden; min-width: 0;
}
.seg.other {
    color: var(--muted);
    background: repeating-linear-gradient(135deg, #EEF2F0 0 6px, #E2E8E5 6px 12px);
}
.legend { display: grid; grid-template-columns: repeat(5, 1fr); gap: 0.7rem; margin-top: 1rem; }
.lg-name { display: flex; align-items: center; gap: 0.45rem; font-size: 0.8rem; color: var(--muted); }
.lg-dot { width: 10px; height: 10px; border-radius: 3px; flex: none; }
.lg-val {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.45rem; font-weight: 700; color: var(--ink);
    font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
}
.lg-val small { font-family: 'IBM Plex Sans', sans-serif; font-size: 0.74rem; font-weight: 500; color: var(--muted); margin-left: 0.2rem; }
.hero-note { font-size: 0.76rem; color: var(--muted); margin-top: 0.8rem; }
@media (max-width: 960px) {
    .hero { grid-template-columns: 1fr; }
    .legend { grid-template-columns: repeat(3, 1fr); }
}

/* ---------- Cards ---------- */
[class*="st-key-card_"] {
    background: var(--surface) !important;
    border: 1px solid var(--line) !important;
    border-radius: 12px !important;
    padding: 0.9rem 1rem !important;
}
.card-title {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.08rem; font-weight: 600; color: var(--ink); margin: 0;
}
.card-sub { font-size: 0.82rem; color: var(--muted); margin: 0.15rem 0 0.7rem 0; }

/* ---------- Ratio strip ---------- */
.strip { display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.6rem; margin-top: 0.6rem; }
.strip div { background: #F5F8F7; border: 1px solid var(--line); border-radius: 9px; padding: 0.55rem 0.8rem; }
.strip .k { font-size: 0.78rem; color: var(--muted); }
.strip .v {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 1.25rem; font-weight: 700; margin-top: 0.1rem; font-variant-numeric: tabular-nums;
}

/* ---------- Downstream readiness ---------- */
.route { padding: 0.7rem 0; border-bottom: 1px solid var(--line); }
.route:last-child { border-bottom: none; }
.route-top { display: flex; justify-content: space-between; align-items: center; gap: 0.6rem; }
.route-name { font-size: 0.9rem; font-weight: 600; color: var(--ink); }
.badge { font-size: 0.74rem; font-weight: 600; padding: 0.15rem 0.6rem; border-radius: 999px; white-space: nowrap; }
.badge.ready { background: var(--ok-bg); color: var(--ok-fg); }
.badge.near { background: var(--warn-bg); color: var(--warn-fg); }
.badge.low { background: var(--low-bg); color: var(--low-fg); }
.route-bar { height: 6px; background: #E6ECE9; border-radius: 999px; margin: 0.5rem 0 0.35rem 0; overflow: hidden; }
.route-bar i { display: block; height: 100%; border-radius: 999px; }
.route-bar.ready i { background: var(--teal); }
.route-bar.near i { background: var(--ember); }
.route-bar.low i { background: var(--ash); }
.route-req { font-size: 0.78rem; color: var(--muted); }

/* ---------- Tabs ---------- */
.stTabs [data-baseweb="tab-list"] { gap: 1.4rem; border-bottom: 1px solid var(--line); }
.stTabs [data-baseweb="tab"] { padding: 0.5rem 0.1rem; font-weight: 600; color: var(--muted); }
.stTabs [aria-selected="true"] { color: var(--ink) !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: var(--teal) !important; }

/* ---------- Peak finder ---------- */
.peak {
    background: #F5F8F7; border: 1px solid var(--line); border-left: 4px solid var(--teal);
    border-radius: 10px; padding: 0.95rem 1.05rem; margin-bottom: 0.7rem;
}
.peak-title { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1rem; font-weight: 600; color: var(--ink); margin-bottom: 0.4rem; }
.peak-big {
    font-family: 'Bricolage Grotesque', sans-serif;
    font-size: 2rem; font-weight: 700; color: var(--teal);
    letter-spacing: -0.03em; margin: 0.1rem 0 0.6rem 0; font-variant-numeric: tabular-nums;
}
.peak-big small { font-family: 'IBM Plex Sans', sans-serif; font-size: 0.82rem; font-weight: 500; color: var(--muted); }
.peak-row { font-size: 0.84rem; color: var(--ink-soft); margin-bottom: 0.25rem; }
.peak-gain { border-top: 1px solid var(--line); margin-top: 0.6rem; padding-top: 0.6rem; font-size: 0.84rem; color: var(--ink-soft); }
.peak-gain b { font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.15rem; color: var(--blue); }

/* ---------- Model stats ---------- */
.stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.7rem; margin-bottom: 0.9rem; }
.stat { background: var(--surface); border: 1px solid var(--line); border-radius: 10px; padding: 0.7rem 0.9rem; }
.stat .k { font-size: 0.78rem; color: var(--muted); }
.stat .v {
    font-family: 'Bricolage Grotesque', sans-serif; font-size: 1.5rem; font-weight: 700;
    color: var(--ink); font-variant-numeric: tabular-nums; letter-spacing: -0.02em;
}
@media (max-width: 760px) { .stats { grid-template-columns: repeat(2, 1fr); } }

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 8px; font-weight: 600; border: 1px solid var(--line);
}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {
    background: var(--teal); border-color: var(--teal); color: #fff;
}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {
    background: #0B7568; border-color: #0B7568; color: #fff;
}
.foot { font-size: 0.78rem; color: var(--muted); margin-top: 1.6rem; text-align: center; }
"""
html("<style>" + CSS + "</style>")


# ---------------------------------------------------------------------------
# CONSTANTS & PRESETS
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
DEFAULT_PRESET = "Wood Sawdust (Fluidized Bed, 800 °C)"

# (min, max, step) for the numeric text inputs
INPUT_RANGES = {
    "C": (30.0, 60.0, 0.5), "H": (3.0, 8.0, 0.1), "O": (25.0, 55.0, 0.5),
    "N": (0.0, 10.0, 0.05), "S": (0.0, 1.0, 0.02), "Ash": (0.0, 20.0, 0.2),
    "Moisture": (0.0, 15.0, 0.5), "VM": (50.0, 90.0, 0.5), "FC": (5.0, 30.0, 0.5),
}
ULT_KEYS = ["C", "H", "O", "N", "S", "Ash"]

# Validated training envelope
TEMP_RANGE = (600, 920)
SB_RANGE = (0.3, 3.1)
ASH_RANGE = (0.2, 15.3)

COLORS = {
    "H2": "#0E8F7E",
    "CO": "#D9822B",
    "CO2": "#7B8A94",
    "CH4": "#6D4FC2",
    "LHV": "#D6452B",
    "H2_CO": "#2B6CB0",
}
SCENARIO_COLORS = ["#0E8F7E", "#D9822B", "#6D4FC2", "#2B6CB0", "#D6452B", "#7B8A94"]
GRID_LINE = "#E2E9E6"

PLOT_BASE_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#FFFFFF",
    font=dict(family="IBM Plex Sans, sans-serif", color="#2F423D", size=12),
)


# ---------------------------------------------------------------------------
# MODEL LOADING & BATCH INFERENCE (unchanged logic)
# ---------------------------------------------------------------------------
def find_file(filename: str) -> Path | None:
    here = Path(__file__).resolve().parent
    for candidate in [
        Path(filename),
        Path("stage2_outputs") / filename,
        here / filename,
        here / "stage2_outputs" / filename,
    ]:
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


@st.cache_data(show_spinner=False)
def predict_grid(_bundle, base: tuple, temps: tuple, sbs: tuple) -> pd.DataFrame:
    """Predict over every (S/B, Temp) combination for a fixed feedstock.
    Cached, so moving to another tab or re-rendering never re-runs the models."""
    base_vals = dict(base)
    rows, meta = [], []
    for sb in sbs:
        for t in temps:
            rows.append(vals_to_row({**base_vals, "Temp": float(t), "SB": float(sb)}))
            meta.append((float(t), float(sb)))
    out = predict_batch(_bundle, rows)
    out["Temp"] = [m[0] for m in meta]
    out["SB"] = [m[1] for m in meta]
    return out


# ---------------------------------------------------------------------------
# SESSION STATE & CALLBACKS
# ---------------------------------------------------------------------------
if "initialized" not in st.session_state:
    st.session_state.preset_selector = DEFAULT_PRESET
    for k, v in PRESETS[DEFAULT_PRESET].items():
        st.session_state[f"in_{k}"] = v
    st.session_state.pinned = []
    st.session_state.pin_counter = 0
    st.session_state.initialized = True


def _apply_preset():
    vals = PRESETS.get(st.session_state.preset_selector)
    if vals is not None:
        for k, v in vals.items():
            st.session_state[f"in_{k}"] = v


def _reset_inputs():
    vals = PRESETS.get(st.session_state.preset_selector) or PRESETS[DEFAULT_PRESET]
    for k, v in vals.items():
        st.session_state[f"in_{k}"] = v


def _set_operating_point(new_temp: int, new_sb: float):
    st.session_state["in_Temp"] = int(new_temp)
    st.session_state["in_SB"] = float(new_sb)


def _normalize_ultimate():
    total = sum(st.session_state[f"in_{k}"] for k in ULT_KEYS)
    if total <= 0:
        return
    for k in ULT_KEYS:
        lo, hi, _ = INPUT_RANGES[k]
        scaled = round(st.session_state[f"in_{k}"] * 100.0 / total, 2)
        st.session_state[f"in_{k}"] = float(min(max(scaled, lo), hi))


def _fill_fixed_carbon():
    lo, hi, _ = INPUT_RANGES["FC"]
    fc = round(100.0 - st.session_state["in_VM"] - st.session_state["in_Ash"], 2)
    st.session_state["in_FC"] = float(min(max(fc, lo), hi))


def _clear_pins():
    st.session_state.pinned = []


# ---------------------------------------------------------------------------
# LOAD MODELS
# ---------------------------------------------------------------------------
bundle = load_models()
if bundle is None:
    st.error(
        "Model weights could not be loaded. Put `syngas_models_bundle.joblib`, "
        "`Training dataset (1).xlsx` or `Training dataset (1).csv` in the repository root."
    )
    st.stop()


# ---------------------------------------------------------------------------
# SIDEBAR: PROCESS INPUTS
# ---------------------------------------------------------------------------
def check(ok: bool, ok_text: str, warn_text: str) -> str:
    cls, icon = ("ok", "✓") if ok else ("warn", "!")
    return f'<div class="check {cls}"><span class="check-i">{icon}</span>{ok_text if ok else warn_text}</div>'


with st.sidebar:
    html(
        '<div class="sb-title">Process inputs</div>'
        '<div class="sb-sub">Start from a feedstock preset, then adjust the conditions. '
        'Results update as you type.</div>'
    )
    st.selectbox("Feedstock preset", list(PRESETS.keys()), key="preset_selector", on_change=_apply_preset)
    stretch(st.button, "Reset inputs to preset", on_click=_reset_inputs, key="btn_reset")

    html('<div class="sb-sec">Gasifier conditions</div>')
    temp_c = st.slider(
        "Temperature (°C)", TEMP_RANGE[0], TEMP_RANGE[1], step=10, key="in_Temp",
        help="Validated training range: 600 to 920 °C.",
    )
    sb_ratio = st.slider(
        "Steam-to-biomass ratio, S/B (kg/kg)", SB_RANGE[0], SB_RANGE[1], step=0.05, key="in_SB",
        format="%.2f", help="Validated training range: 0.3 to 3.1 kg/kg.",
    )
    gasifier_type = st.radio(
        "Reactor type", ["fluid", "fix"], horizontal=True, key="in_Type",
        format_func=lambda x: "Fluidized bed" if x == "fluid" else "Fixed bed",
    )

    html('<div class="sb-sec">Ultimate analysis (wt.%, dry)</div>')
    u1, u2 = st.columns(2)
    with u1:
        c_wt = st.number_input("Carbon (C)", *INPUT_RANGES["C"][:2], step=INPUT_RANGES["C"][2], key="in_C", format="%.2f")
        o_wt = st.number_input("Oxygen (O)", *INPUT_RANGES["O"][:2], step=INPUT_RANGES["O"][2], key="in_O", format="%.2f")
        s_wt = st.number_input("Sulfur (S)", *INPUT_RANGES["S"][:2], step=INPUT_RANGES["S"][2], key="in_S", format="%.2f")
    with u2:
        h_wt = st.number_input("Hydrogen (H)", *INPUT_RANGES["H"][:2], step=INPUT_RANGES["H"][2], key="in_H", format="%.2f")
        n_wt = st.number_input("Nitrogen (N)", *INPUT_RANGES["N"][:2], step=INPUT_RANGES["N"][2], key="in_N", format="%.2f")
        ash_wt = st.number_input("Ash", *INPUT_RANGES["Ash"][:2], step=INPUT_RANGES["Ash"][2], key="in_Ash", format="%.2f")

    ult_sum = c_wt + h_wt + o_wt + n_wt + s_wt + ash_wt
    ult_ok = 98.0 <= ult_sum <= 102.0
    html(check(ult_ok, f"C+H+O+N+S+Ash = {ult_sum:.2f} wt.%", f"C+H+O+N+S+Ash = {ult_sum:.2f} wt.%, should be close to 100"))
    if not ult_ok:
        stretch(st.button, "Scale to 100 wt.%", on_click=_normalize_ultimate, key="btn_norm")

    html('<div class="sb-sec">Proximate analysis (wt.%)</div>')
    p1, p2 = st.columns(2)
    with p1:
        moist_wt = st.number_input("Moisture", *INPUT_RANGES["Moisture"][:2], step=INPUT_RANGES["Moisture"][2], key="in_Moisture", format="%.2f")
        fc_wt = st.number_input("Fixed carbon", *INPUT_RANGES["FC"][:2], step=INPUT_RANGES["FC"][2], key="in_FC", format="%.2f")
    with p2:
        vm_wt = st.number_input("Volatile matter", *INPUT_RANGES["VM"][:2], step=INPUT_RANGES["VM"][2], key="in_VM", format="%.2f")

    prox_sum = vm_wt + fc_wt + ash_wt
    prox_ok = 97.0 <= prox_sum <= 103.0
    html(check(prox_ok, f"VM+FC+Ash = {prox_sum:.1f} wt.% (dry)", f"VM+FC+Ash = {prox_sum:.1f} wt.% (dry), should be close to 100"))
    if not prox_ok:
        stretch(st.button, "Set fixed carbon = 100 − VM − Ash", on_click=_fill_fixed_carbon, key="btn_fc")

    with st.expander("About the model"):
        st.markdown(
            "Four tuned gradient-boosting regressors (H₂, CO, CO₂, CH₄) trained on "
            "103 steam-gasification experiments. LHV is calculated from the predicted "
            "H₂, CO and CH₄ fractions. Use for screening, not final design."
        )

user_vals = {
    "C": c_wt, "H": h_wt, "N": n_wt, "S": s_wt, "O": o_wt, "Ash": ash_wt,
    "Moisture": moist_wt, "VM": vm_wt, "FC": fc_wt,
    "Temp": temp_c, "SB": sb_ratio, "Type": gasifier_type,
}

domain_issues = []
if not (TEMP_RANGE[0] <= temp_c <= TEMP_RANGE[1]):
    domain_issues.append("temperature")
if not (SB_RANGE[0] <= sb_ratio <= SB_RANGE[1]):
    domain_issues.append("S/B")
if not (ASH_RANGE[0] <= ash_wt <= ASH_RANGE[1]):
    domain_issues.append(f"ash ({ash_wt:.1f} wt.% vs {ASH_RANGE[0]} to {ASH_RANGE[1]})")
in_domain = not domain_issues
if not in_domain:
    st.sidebar.warning("Outside the validated training range: " + ", ".join(domain_issues) + ". Treat results as extrapolation.")

# Live prediction
res = predict_batch(bundle, [vals_to_row(user_vals)]).iloc[0]

# Baseline = the unmodified selected preset
base_vals_preset = PRESETS.get(st.session_state.preset_selector)
base_res = predict_batch(bundle, [vals_to_row(base_vals_preset)]).iloc[0] if base_vals_preset else None

reactor_label = "Fluidized bed" if gasifier_type == "fluid" else "Fixed bed"
preset_short = st.session_state.preset_selector.split(" (")[0]

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
head_l, head_r = st.columns([5, 1.3])
with head_l:
    domain_chip = (
        '<span class="chip ok">Within validated range</span>'
        if in_domain
        else '<span class="chip warn">Extrapolation: outside training range</span>'
    )
    html(
        f"""
        <div class="page-title">Biomass steam gasification: syngas and LHV simulator</div>
        <div class="page-sub">Predicts dry syngas composition and heating value from feedstock analysis and gasifier conditions.</div>
        <div class="chips">
            {domain_chip}
            <span class="chip">{preset_short}</span>
            <span class="chip">{reactor_label}</span>
            <span class="chip">{temp_c} °C, S/B {sb_ratio:.2f}</span>
            <span class="chip">Tuned gradient boosting, N = 103</span>
        </div>
        """
    )
with head_r:
    st.write("")
    pin_clicked = stretch(st.button, "Pin this scenario", key="btn_pin", type="primary")

if pin_clicked:
    st.session_state.pin_counter += 1
    n = st.session_state.pin_counter
    st.session_state.pinned.append({
        "Scenario": f"#{n}: {preset_short}, {temp_c} °C, S/B {sb_ratio:.2f}",
        "Reactor": reactor_label,
        "Temp (°C)": temp_c,
        "S/B": round(sb_ratio, 2),
        "H2 (mol%)": round(float(res["H2"]), 2),
        "CO (mol%)": round(float(res["CO"]), 2),
        "CO2 (mol%)": round(float(res["CO2"]), 2),
        "CH4 (mol%)": round(float(res["CH4"]), 2),
        "LHV (MJ/Nm3)": round(float(res["LHV"]), 2),
        "H2/CO": round(float(res["H2_CO"]), 2),
    })
    st.session_state.pinned = st.session_state.pinned[-6:]
    if hasattr(st, "toast"):
        st.toast("Scenario pinned. Open the Compare tab to see it.")

# ---------------------------------------------------------------------------
# HERO: heating value + composition ribbon
# ---------------------------------------------------------------------------
lhv_tag = "High calorific" if res["LHV"] >= 11.5 else ("Medium calorific" if res["LHV"] >= 9.0 else "Lean syngas")
h2_co_tag = "Synthesis grade" if res["H2_CO"] >= 2.0 else ("Balanced fuel" if res["H2_CO"] >= 1.0 else "CO-rich")

species = [
    ("H₂", float(res["H2"]), COLORS["H2"]),
    ("CO", float(res["CO"]), COLORS["CO"]),
    ("CO₂", float(res["CO2"]), COLORS["CO2"]),
    ("CH₄", float(res["CH4"]), COLORS["CH4"]),
]
total_pred = sum(v for _, v, _ in species)
other_pct = max(0.0, 100.0 - total_pred)
scale = max(total_pred + other_pct, 1e-6)

seg_html = ""
for name, v, color in species:
    w = v / scale * 100.0
    label = f"{name} {v:.1f}%" if w >= 11 else (name if w >= 5 else "")
    seg_html += f'<div class="seg" style="width:{w:.2f}%;background:{color};">{label}</div>'
if other_pct > 0:
    w_o = other_pct / scale * 100.0
    seg_html += f'<div class="seg other" style="width:{w_o:.2f}%;">{"Other" if w_o >= 8 else ""}</div>'

legend_html = ""
for name, v, color in species:
    legend_html += (
        f'<div><div class="lg-name"><span class="lg-dot" style="background:{color};"></span>{name}</div>'
        f'<div class="lg-val">{v:.2f}<small>mol%</small></div></div>'
    )
legend_html += (
    '<div><div class="lg-name"><span class="lg-dot" style="background:#C9D3CF;"></span>Other / not modelled</div>'
    f'<div class="lg-val">{other_pct:.2f}<small>mol%</small></div></div>'
)
if total_pred > 100.5:
    hero_note = (
        f"The four gas models are independent and sum to {total_pred:.1f} mol%, "
        "so the ribbon widths are normalised."
    )
else:
    hero_note = "The remainder is N₂, C₂+ and other species that the models do not predict."

html(
    f"""
    <div class="hero">
        <div class="hero-lhv">
            <div class="lbl">Lower heating value</div>
            <div class="num">{res['LHV']:.2f}</div>
            <div class="unit">MJ/Nm³ at STP</div>
            <div class="tag">{lhv_tag}</div>
            <div class="ratio"><span>H₂/CO ratio<br>{h2_co_tag}</span><b>{res['H2_CO']:.2f}</b></div>
        </div>
        <div class="hero-comp">
            <div class="ttl">Dry syngas composition</div>
            <div class="sub">Predicted at {temp_c} °C and S/B {sb_ratio:.2f} in a {reactor_label.lower()} gasifier</div>
            <div class="ribbon">{seg_html}</div>
            <div class="legend">{legend_html}</div>
            <div class="hero-note">{hero_note}</div>
        </div>
    </div>
    """
)

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab_over, tab_map, tab_sens, tab_cmp, tab_diag, tab_chem = st.tabs([
    "Overview",
    "Operating envelope",
    "Sensitivity",
    "Compare scenarios",
    "Model diagnostics",
    "Reaction basis",
])

# --- OVERVIEW ---------------------------------------------------------------
with tab_over:
    left_col, right_col = st.columns([1.3, 1.0], gap="medium")

    with left_col:
        with card():
            hdr_l, hdr_r = st.columns([2.6, 1])
            with hdr_l:
                sub = (
                    "Coloured bars are your current inputs. Grey bars are the unmodified preset."
                    if base_res is not None
                    else "Predicted gas fractions for your current inputs."
                )
                card_head("Composition against the preset", sub)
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
                stretch(
                    st.download_button, "Export CSV",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name="syngas_prediction_report.csv", mime="text/csv",
                )

            x_lbl = ["H₂", "CO", "CO₂", "CH₄"]
            cur_vals = [res["H2"], res["CO"], res["CO2"], res["CH4"]]
            cur_cols = [COLORS["H2"], COLORS["CO"], COLORS["CO2"], COLORS["CH4"]]
            fig_bar = go.Figure()
            if base_res is not None:
                base_vals_list = [base_res["H2"], base_res["CO"], base_res["CO2"], base_res["CH4"]]
                fig_bar.add_trace(go.Bar(
                    x=x_lbl, y=base_vals_list, name="Preset", marker=dict(color="#C5D0CC"),
                    hovertemplate="Preset %{x}: %{y:.2f} mol%<extra></extra>",
                ))
            fig_bar.add_trace(go.Bar(
                x=x_lbl, y=cur_vals, name="Current", marker=dict(color=cur_cols),
                text=[f"<b>{v:.1f}</b>" for v in cur_vals], textposition="outside", cliponaxis=False,
                textfont=dict(size=13, color="#12231F"),
                hovertemplate="Current %{x}: %{y:.2f} mol%<extra></extra>",
            ))
            y_top = max(cur_vals + (base_vals_list if base_res is not None else [0]))
            fig_bar.update_layout(
                **PLOT_BASE_LAYOUT,
                barmode="group", bargap=0.35, showlegend=False,
                yaxis=dict(title="Concentration (mol%)", range=[0, y_top * 1.2 + 2], gridcolor=GRID_LINE, zerolinecolor="#C9D3CF"),
                xaxis=dict(title=None, tickfont=dict(size=13, color="#12231F")),
                height=330, margin=dict(l=10, r=10, t=14, b=8),
            )
            stretch(st.plotly_chart, fig_bar)

            comb_pct = res["Combustible"]
            h2_share = (res["H2"] / max(comb_pct, 1e-6)) * 100.0
            html(
                f"""
                <div class="strip">
                    <div><div class="k">Combustible gas (H₂+CO+CH₄)</div><div class="v" style="color:var(--teal);">{comb_pct:.1f}%</div></div>
                    <div><div class="k">CO₂ diluent</div><div class="v" style="color:var(--muted);">{res['CO2']:.1f}%</div></div>
                    <div><div class="k">H₂ share of fuel gas</div><div class="v" style="color:var(--blue);">{h2_share:.1f}%</div></div>
                </div>
                """
            )

    with right_col:
        with card():
            card_head("Downstream readiness", "How the current gas compares with typical process targets")

            routes = [
                ("Methanol / Fischer-Tropsch synthesis", "H₂/CO", res["H2_CO"], 1.8, 1.3, "{:.2f}"),
                ("Hydrogen recovery (PSA)", "H₂ mol%", res["H2"], 40.0, 32.0, "{:.1f}"),
                ("Gas turbine / IGCC power", "LHV MJ/Nm³", res["LHV"], 10.0, 8.5, "{:.2f}"),
                ("Direct industrial heating", "Combustibles mol%", res["Combustible"], 65.0, 55.0, "{:.1f}"),
            ]
            route_html = ""
            for name, metric, val, target, near, fmt in routes:
                if val >= target:
                    cls, lbl = "ready", "Meets target"
                elif val >= near:
                    cls, lbl = "near", "Close"
                else:
                    cls, lbl = "low", "Below target"
                pct = min(val / target, 1.0) * 100.0
                route_html += (
                    f'<div class="route"><div class="route-top"><span class="route-name">{name}</span>'
                    f'<span class="badge {cls}">{lbl}</span></div>'
                    f'<div class="route-bar {cls}"><i style="width:{pct:.0f}%;"></i></div>'
                    f'<div class="route-req">{metric}: {fmt.format(val)} now, target ≥ {fmt.format(target)}</div></div>'
                )
            html(route_html)

# --- OPERATING ENVELOPE -----------------------------------------------------
with tab_map:
    with card():
        ctrl_a, ctrl_b, ctrl_c = st.columns([1.5, 1.0, 2.5])
        with ctrl_a:
            z_metric = st.selectbox(
                "Response surface",
                ["H2", "LHV", "H2_CO", "CO", "CO2"],
                format_func=lambda k: {
                    "H2": "Hydrogen, H₂ (mol%)",
                    "LHV": "Syngas LHV (MJ/Nm³)",
                    "H2_CO": "H₂/CO molar ratio",
                    "CO": "Carbon monoxide, CO (mol%)",
                    "CO2": "Carbon dioxide, CO₂ (mol%)",
                }[k],
            )
        with ctrl_b:
            goal = st.radio("Find the", ["Maximum", "Minimum"], horizontal=True)
        with ctrl_c:
            html(
                '<div class="card-sub" style="margin-top:1.8rem;">'
                "Model response across temperature (600 to 920 °C) and S/B (0.30 to 3.10) for the current feedstock and reactor."
                "</div>"
            )

        base_key = tuple(sorted((k, v) for k, v in user_vals.items() if k not in ("Temp", "SB")))
        t_grid = tuple(float(t) for t in np.arange(600, 921, 20))
        sb_grid = tuple(float(s) for s in np.round(np.arange(0.30, 3.11, 0.15), 2))
        grid_preds = predict_grid(bundle, base_key, t_grid, sb_grid)
        z_vals = grid_preds[z_metric].values.reshape(len(sb_grid), len(t_grid))

        z_series = grid_preds[z_metric].values
        opt_idx = int(np.argmax(z_series) if goal == "Maximum" else np.argmin(z_series))
        opt_sb = float(sb_grid[opt_idx // len(t_grid)])
        opt_t = int(t_grid[opt_idx % len(t_grid)])
        opt_val = float(z_series[opt_idx])
        cur_val = float(res[z_metric])
        improvement = (opt_val - cur_val) if goal == "Maximum" else (cur_val - opt_val)

        z_unit = {"H2": "mol%", "LHV": "MJ/Nm³", "H2_CO": "mol/mol", "CO": "mol%", "CO2": "mol%"}[z_metric]
        z_name = {"H2": "H₂", "LHV": "LHV", "H2_CO": "H₂/CO", "CO": "CO", "CO2": "CO₂"}[z_metric]
        cscale = {"H2": "Tealgrn", "LHV": "OrRd", "H2_CO": "Blues", "CO": "YlOrBr", "CO2": "Greys"}[z_metric]

        cur_pos = "bottom center" if sb_ratio > 2.6 else "top center"
        opt_pos = "top center" if opt_sb < 0.8 else "bottom center"

        col_hm, col_opt = st.columns([2.6, 1.0], gap="medium")
        with col_hm:
            fig_hm = go.Figure()
            fig_hm.add_trace(go.Contour(
                x=list(t_grid), y=list(sb_grid), z=z_vals,
                colorscale=cscale,
                contours=dict(coloring="heatmap", showlabels=True, labelfont=dict(size=10, color="#12231F")),
                colorbar=dict(title=dict(text=z_unit), thickness=14),
                hovertemplate="Temp: %{x:.0f} °C<br>S/B: %{y:.2f}<br>Predicted: %{z:.2f} " + z_unit + "<extra></extra>",
            ))
            fig_hm.add_trace(go.Scatter(
                x=[temp_c], y=[sb_ratio], mode="markers+text", name="Current",
                text=["<b>Current</b>"], textposition=cur_pos, textfont=dict(color="#12231F", size=11),
                marker=dict(symbol="star", size=16, color="#D6452B", line=dict(color="#FFFFFF", width=2)),
            ))
            fig_hm.add_trace(go.Scatter(
                x=[opt_t], y=[opt_sb], mode="markers+text", name=f"{goal} {z_name}",
                text=[f"<b>{goal[:3]}</b>"], textposition=opt_pos, textfont=dict(color="#0B4F45", size=11),
                marker=dict(symbol="diamond", size=13, color="#2EC4A9", line=dict(color="#FFFFFF", width=2)),
            ))
            fig_hm.update_layout(
                **PLOT_BASE_LAYOUT,
                xaxis=dict(title="Gasifier temperature (°C)", range=[590, 930], gridcolor=GRID_LINE),
                yaxis=dict(title="Steam-to-biomass ratio, S/B (kg/kg)", range=[0.18, 3.22], gridcolor=GRID_LINE),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                height=420, margin=dict(l=10, r=10, t=36, b=10),
            )
            stretch(st.plotly_chart, fig_hm)

        with col_opt:
            gain_sign = "+" if improvement >= 0 else "−"
            html(
                f"""
                <div class="peak">
                    <div class="peak-title">{goal} {z_name} on this grid</div>
                    <div class="peak-big">{opt_val:.2f} <small>{z_unit}</small></div>
                    <div class="peak-row">Temperature: <b>{opt_t} °C</b></div>
                    <div class="peak-row">S/B ratio: <b>{opt_sb:.2f} kg/kg</b></div>
                    <div class="peak-row">Reactor: <b>{reactor_label}</b></div>
                    <div class="peak-gain">Change from current set point<br>
                        <b>{gain_sign}{abs(improvement):.2f} {z_unit}</b></div>
                </div>
                """
            )
            stretch(
                st.button, "Apply this set point",
                on_click=_set_operating_point, args=(opt_t, opt_sb), type="primary", key="btn_apply_opt",
            )

# --- SENSITIVITY ------------------------------------------------------------
with tab_sens:
    c_t, c_sb = st.columns(2, gap="medium")

    with c_t:
        with card():
            card_head("Temperature sweep", f"S/B held at {sb_ratio:.2f}")
            temps = tuple(float(t) for t in np.linspace(600, 920, 33))
            df_t = predict_grid(bundle, base_key, temps, (float(sb_ratio),))

            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(
                x=df_t["Temp"], y=df_t["H2"], mode="lines+markers", name="H₂ (mol%)",
                line=dict(color=COLORS["H2"], width=2.8), marker=dict(size=4),
            ))
            fig_t.add_trace(go.Scatter(
                x=df_t["Temp"], y=df_t["CO"], mode="lines", name="CO (mol%)",
                line=dict(color=COLORS["CO"], width=2.2),
            ))
            fig_t.add_trace(go.Scatter(
                x=df_t["Temp"], y=df_t["LHV"], mode="lines", name="LHV (MJ/Nm³)", yaxis="y2",
                line=dict(color=COLORS["LHV"], width=2.4, dash="dot"),
            ))
            fig_t.add_vline(
                x=temp_c, line_dash="dash", line_color="#2B6CB0",
                annotation_text=f" {temp_c} °C", annotation_position="top left", annotation_font_color="#2B6CB0",
            )
            fig_t.update_layout(
                **PLOT_BASE_LAYOUT,
                xaxis=dict(title="Temperature (°C)", gridcolor=GRID_LINE),
                yaxis=dict(title="Gas concentration (mol%)", gridcolor=GRID_LINE),
                yaxis2=dict(
                    title=dict(text="LHV (MJ/Nm³)", font=dict(color=COLORS["LHV"])),
                    overlaying="y", side="right", showgrid=False, tickfont=dict(color=COLORS["LHV"]),
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified", height=380, margin=dict(l=10, r=10, t=40, b=10),
            )
            stretch(st.plotly_chart, fig_t)

    with c_sb:
        with card():
            card_head("Steam-to-biomass sweep", f"Temperature held at {temp_c} °C. Shows the water-gas shift effect.")
            sbs = tuple(float(s) for s in np.linspace(0.3, 3.1, 29))
            df_sb = predict_grid(bundle, base_key, (float(temp_c),), sbs)

            fig_s = go.Figure()
            fig_s.add_trace(go.Scatter(
                x=df_sb["SB"], y=df_sb["H2"], mode="lines+markers", name="H₂ (mol%)",
                line=dict(color=COLORS["H2"], width=2.8), marker=dict(size=4),
            ))
            fig_s.add_trace(go.Scatter(
                x=df_sb["SB"], y=df_sb["CO"], mode="lines+markers", name="CO (mol%)",
                line=dict(color=COLORS["CO"], width=2.2), marker=dict(size=4, symbol="square"),
            ))
            fig_s.add_trace(go.Scatter(
                x=df_sb["SB"], y=df_sb["CO2"], mode="lines", name="CO₂ (mol%)",
                line=dict(color=COLORS["CO2"], width=2.0, dash="dash"),
            ))
            fig_s.add_vline(
                x=sb_ratio, line_dash="dash", line_color="#2B6CB0",
                annotation_text=f" S/B {sb_ratio:.2f}", annotation_position="top left", annotation_font_color="#2B6CB0",
            )
            fig_s.update_layout(
                **PLOT_BASE_LAYOUT,
                xaxis=dict(title="Steam-to-biomass ratio, S/B (kg/kg)", gridcolor=GRID_LINE),
                yaxis=dict(title="Dry gas concentration (mol%)", gridcolor=GRID_LINE),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified", height=380, margin=dict(l=10, r=10, t=40, b=10),
            )
            stretch(st.plotly_chart, fig_s)

# --- COMPARE SCENARIOS ------------------------------------------------------
with tab_cmp:
    pinned = st.session_state.pinned
    if not pinned:
        with card():
            card_head(
                "No scenarios pinned yet",
                "Set the inputs you want to test, then press “Pin this scenario” at the top right. "
                "Pin up to six runs to compare them side by side.",
            )
    else:
        pin_df = pd.DataFrame(pinned)
        with card():
            top_l, top_r = st.columns([3, 1])
            with top_l:
                card_head(f"{len(pinned)} pinned scenario{'s' if len(pinned) != 1 else ''}", "Predicted gas composition for each pinned run")
            with top_r:
                stretch(st.button, "Clear all pins", on_click=_clear_pins, key="btn_clear")

            fig_cmp = go.Figure()
            for i, row in pin_df.iterrows():
                fig_cmp.add_trace(go.Bar(
                    x=["H₂", "CO", "CO₂", "CH₄"],
                    y=[row["H2 (mol%)"], row["CO (mol%)"], row["CO2 (mol%)"], row["CH4 (mol%)"]],
                    name=row["Scenario"],
                    marker=dict(color=SCENARIO_COLORS[i % len(SCENARIO_COLORS)]),
                    hovertemplate=row["Scenario"] + "<br>%{x}: %{y:.2f} mol%<extra></extra>",
                ))
            fig_cmp.update_layout(
                **PLOT_BASE_LAYOUT,
                barmode="group", bargap=0.25,
                yaxis=dict(title="Concentration (mol%)", gridcolor=GRID_LINE),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                height=360, margin=dict(l=10, r=10, t=50, b=10),
            )
            stretch(st.plotly_chart, fig_cmp)

        with card():
            card_head("Scenario table")
            stretch(st.dataframe, pin_df, hide_index=True)
            stretch(
                st.download_button, "Export scenarios as CSV",
                data=pin_df.to_csv(index=False).encode("utf-8"),
                file_name="syngas_scenarios.csv", mime="text/csv", key="dl_pins",
            )

# --- MODEL DIAGNOSTICS ------------------------------------------------------
with tab_diag:
    html(
        """
        <div class="stats">
            <div class="stat"><div class="k">Training experiments</div><div class="v">103</div></div>
            <div class="stat"><div class="k">H₂ test R²</div><div class="v">0.706</div></div>
            <div class="stat"><div class="k">RMSE reduction vs linear</div><div class="v">9.55%</div></div>
            <div class="stat"><div class="k">MAE reduction vs linear</div><div class="v">19.82%</div></div>
        </div>
        """
    )
    comp_path = find_file("model_comparison.csv")
    if comp_path:
        with card():
            card_head("Held-out test performance", "H₂ model, 20% test split")
            stretch(st.dataframe, pd.read_csv(comp_path), hide_index=True)

    d1, d2 = st.columns(2, gap="medium")
    parity_img = find_file("parity_and_residual_plots.png")
    perm_img = find_file("permutation_importance.png")
    with d1:
        if parity_img:
            with card():
                show_image(str(parity_img), "Parity and residual plots (optimized GBR)")
    with d2:
        if perm_img:
            with card():
                show_image(str(perm_img), "Permutation feature importance (held-out test set)")

    if not comp_path and not parity_img and not perm_img:
        st.info(
            "Place `model_comparison.csv`, `parity_and_residual_plots.png` and "
            "`permutation_importance.png` in the repo root or in `stage2_outputs/` to show the Stage 2 diagnostics here."
        )

# --- REACTION BASIS ---------------------------------------------------------
with tab_chem:
    r1, r2 = st.columns(2, gap="medium")
    with r1:
        with card():
            st.markdown(r"##### 1. Temperature dominance (+3.30 mol% RMSE driver)")
            st.markdown(
                r"""
                Higher reactor temperatures favor **endothermic** $\text{H}_2$-generating reactions, driving strong $\text{H}_2$ gains above $750\,^\circ\text{C}$:
                - **Char-steam gasification:** $\text{C} + \text{H}_2\text{O} \rightarrow \text{CO} + \text{H}_2 \quad (\Delta H^\circ = +131\text{ kJ/mol})$
                - **Methane steam reforming:** $\text{CH}_4 + \text{H}_2\text{O} \rightarrow \text{CO} + 3\text{H}_2 \quad (\Delta H^\circ = +206\text{ kJ/mol})$
                - **Thermal tar cracking:** heavy aromatics crack into light $\text{H}_2$, $\text{CO}$, and $\text{CH}_4$.
                """
            )
    with r2:
        with card():
            st.markdown(r"##### 2. Steam-to-biomass ($S/B$) and water-gas shift")
            st.markdown(
                r"""
                Increasing $S/B$ raises steam partial pressure, shifting the moderately exothermic **water-gas shift (WGS)** equilibrium forward:
                - **WGS reaction:** $\text{CO} + \text{H}_2\text{O} \rightleftharpoons \text{CO}_2 + \text{H}_2 \quad (\Delta H^\circ = -41\text{ kJ/mol})$
                - Converts $\text{CO}$ into additional $\text{H}_2$ and $\text{CO}_2$, boosting the $\text{H}_2/\text{CO}$ ratio.
                - Above $S/B \approx 1.8\text{–}2.0$, excess sensible heat load cools the bed and flattens marginal gains.
                """
            )

    r3, r4 = st.columns(2, gap="medium")
    with r3:
        with card():
            st.markdown(r"##### 3. Feedstock carbon and volatile matter")
            st.markdown(
                r"""
                - **Ultimate carbon ($\text{C}$):** sets the stoichiometric carbon pool for steam reforming and Boudouard ($\text{C} + \text{CO}_2 \rightleftharpoons 2\text{CO}$) pathways.
                - **Volatile matter (VM):** promotes rapid devolatilization into light hydrocarbons that reform into $\text{H}_2$ and $\text{CO}$.
                - **STP LHV formula:** $\text{LHV} = 0.1078\,y_{\text{H}_2} + 0.1263\,y_{\text{CO}} + 0.3581\,y_{\text{CH}_4}\;\text{MJ/Nm}^3$
                """
            )
    with r4:
        with card():
            st.markdown(r"##### 4. Why tuned GBR outperforms linear regression")
            st.markdown(
                r"""
                - Coupled equilibrium shifts, tar cracking kinetics, and **fluidized-bed vs. fixed-bed** heat and mass transfer regimes create strong nonlinear interactions.
                - Ordinary least squares (OLS) cannot capture these boundaries, which is why tuned **gradient boosting regression** achieves a **9.55% RMSE** and **19.82% MAE** reduction ($R^2 = 0.7059$).
                """
            )

html(
    '<div class="foot">Department of Chemical Engineering, UET Lahore. '
    "Muhammad Zain (2023-CH-268) and Hamna Mazher (2023-CH-240). Submitted to Dr. Zohaib Atiq.</div>"
)
