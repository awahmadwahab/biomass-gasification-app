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
# PAGE CONFIGURATION & CUSTOM STYLING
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
    /* Tighten top padding for a true dashboard feel */
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2rem;
    }

    /* Hero Banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(16, 185, 129, 0.14) 0%, rgba(14, 165, 233, 0.12) 100%);
        border: 1px solid rgba(16, 185, 129, 0.30);
        border-radius: 14px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.1rem;
    }
    .hero-uni {
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #10B981;
        margin-bottom: 0.25rem;
    }
    .hero-title {
        font-size: 1.75rem;
        font-weight: 800;
        line-height: 1.2;
        margin: 0 0 0.35rem 0;
    }
    .hero-sub {
        font-size: 0.88rem;
        opacity: 0.85;
        margin-bottom: 0.75rem;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }
    .sys-badge {
        background: rgba(255, 255, 255, 0.07);
        border: 1px solid rgba(255, 255, 255, 0.14);
        border-radius: 999px;
        padding: 0.2rem 0.65rem;
        font-size: 0.76rem;
        font-weight: 500;
    }

    /* KPI Metric Cards */
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.03);
        border: 1px solid rgba(255, 255, 255, 0.10);
        border-top: 3px solid #10B981;
        border-radius: 10px;
        padding: 0.75rem 0.9rem;
    }
    div[data-testid="stMetric"] label {
        font-size: 0.80rem !important;
        font-weight: 600 !important;
        opacity: 0.82;
    }
    div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
    }

    /* Sidebar compactness */
    section[data-testid="stSidebar"] .block-container {
        padding-top: 1.2rem;
    }
    .sum-pill {
        font-size: 0.78rem;
        padding: 0.3rem 0.6rem;
        border-radius: 6px;
        margin-top: 0.25rem;
        margin-bottom: 0.6rem;
    }
    .sum-ok {
        background: rgba(16, 185, 129, 0.14);
        border: 1px solid rgba(16, 185, 129, 0.35);
        color: #34D399;
    }
    .sum-warn {
        background: rgba(245, 158, 11, 0.14);
        border: 1px solid rgba(245, 158, 11, 0.35);
        color: #FBBF24;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# EXACT FEATURE NAMES EXPECTED BY STAGE 2 PIPELINE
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

# Colorblind-safe, high-contrast palette
COLORS = {
    "H2": "#10B981",   # Emerald
    "CO": "#F59E0B",   # Amber
    "CO2": "#94A3B8",  # Cool Slate
    "CH4": "#8B5CF6",  # Violet
    "LHV": "#F43F5E",  # Rose / Coral
}


# ---------------------------------------------------------------------------
# MODEL LOADING & INFERENCE HELPERS
# ---------------------------------------------------------------------------
def find_file(filename: str) -> Path | None:
    """Locate artifact either in root directory or stage2_outputs/."""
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
    """Train exact Stage 2 GBR bundle cleanly in the current sklearn runtime."""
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
        raise KeyError(f"Missing columns: {missing}. Available columns: {list(raw_df.columns)}")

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


def make_input_df(vals: dict) -> pd.DataFrame:
    row = {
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
    return pd.DataFrame([row])[FEATURE_COLS]


def predict_syngas(bundle: dict, df_in: pd.DataFrame) -> dict:
    preds = {gas: max(0.0, float(model.predict(df_in)[0])) for gas, model in bundle.items()}
    lhv = (
        0.1078 * preds.get("H2", 0.0)
        + 0.1263 * preds.get("CO", 0.0)
        + 0.3581 * preds.get("CH4", 0.0)
    )
    h2_co = preds.get("H2", 0.0) / max(preds.get("CO", 1e-6), 1e-6)
    comb_total = preds.get("H2", 0.0) + preds.get("CO", 0.0) + preds.get("CH4", 0.0)
    return {**preds, "LHV": lhv, "H2_CO": h2_co, "Combustible": comb_total}


# ---------------------------------------------------------------------------
# 1. HERO HEADER & SYSTEM BOUNDARIES
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-uni">Department of Chemical Engineering • UET Lahore</div>
        <div class="hero-title">⚗️ Biomass Steam Gasification Syngas &amp; LHV Predictor</div>
        <div class="hero-sub">
            <strong>Group:</strong> Muhammad Zain (2023-CH-268) &amp; Hamna Mazher (2023-CH-240) &nbsp;|&nbsp;
            <strong>Submitted to:</strong> Dr. Zohaib Atiq
        </div>
        <div class="badge-row">
            <span class="sys-badge">🤖 Tuned GBR (N = 103 Experiments)</span>
            <span class="sys-badge">🌡️ Temp: 600–920 °C</span>
            <span class="sys-badge">💧 S/B Ratio: 0.3–3.1 kg/kg</span>
            <span class="sys-badge">🪨 Ash: 0.2–15.3 wt.%</span>
            <span class="sys-badge">🏭 Fluidized &amp; Fixed Bed</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.expander("ℹ️ Model Scope, Thermodynamic Basis & System Boundaries", expanded=False):
    st.markdown(
        """
        - **Predictive Architecture:** Four independent **Gradient Boosting Regressors** (`max_depth=2`, `n_estimators=100`, `lr=0.1`) trained on 103 peer-reviewed biomass steam gasification experiments to predict dry syngas molar composition ($\text{H}_2$, $\text{CO}$, $\text{CO}_2$, $\text{CH}_4$).
        - **Thermodynamic LHV Calculation:** Lower Heating Value at STP ($\text{MJ/Nm}^3$) is computed directly from combustible gas fractions:
          $$\\text{LHV} = 0.1078\\,y_{\\text{H}_2} + 0.1263\\,y_{\\text{CO}} + 0.3581\\,y_{\\text{CH}_4}$$
        - **Validated Domain:** Biomass feedstocks within **600–920 °C**, **$S/B = 0.3\\text{–}3.1$**, **Ash = 0.2–15.3 wt.%**, operating in **Fluidized-Bed (`fluid`)** or **Fixed-Bed (`fix`)** steam gasifiers.
        """
    )

bundle = load_models()
if bundle is None:
    st.error(
        "Model weights could not be loaded. Ensure `Training dataset (1).xlsx` or `Training dataset (1).csv` is in the repository root."
    )
    st.stop()

# ---------------------------------------------------------------------------
# 2. COMPACT SIDEBAR INPUTS WITH STOICHIOMETRIC & BOUNDARY CHECKS
# ---------------------------------------------------------------------------
st.sidebar.markdown("## 🎛️ Process & Feedstock")
preset_choice = st.sidebar.selectbox("Feedstock Preset", list(PRESETS.keys()), index=0)
defaults = PRESETS[preset_choice] or PRESETS["Wood Sawdust (Fluidized Bed, 800 °C)"]

st.sidebar.markdown("### 1. Gasifier Operating Conditions")
temp_c = st.sidebar.slider("Reactor Temperature (°C)", 600, 920, int(defaults["Temp"]), step=10)
sb_ratio = st.sidebar.slider("Steam-to-Biomass, S/B (kg/kg)", 0.30, 3.10, float(defaults["SB"]), step=0.05)
gasifier_type = st.sidebar.radio(
    "Reactor Configuration",
    ["fluid", "fix"],
    index=0 if defaults["Type"] == "fluid" else 1,
    horizontal=True,
    format_func=lambda x: "Fluidized Bed (fluid)" if x == "fluid" else "Fixed Bed (fix)",
)

st.sidebar.markdown("### 2. Ultimate Analysis (wt.%, dry)")
u1, u2 = st.sidebar.columns(2)
with u1:
    c_wt = st.number_input("Carbon, C", 30.0, 60.0, float(defaults["C"]), step=0.5)
    o_wt = st.number_input("Oxygen, O", 25.0, 55.0, float(defaults["O"]), step=0.5)
    s_wt = st.number_input("Sulfur, S", 0.0, 1.0, float(defaults["S"]), step=0.02)
with u2:
    h_wt = st.number_input("Hydrogen, H", 3.0, 8.0, float(defaults["H"]), step=0.1)
    n_wt = st.number_input("Nitrogen, N", 0.0, 10.0, float(defaults["N"]), step=0.05)
    ash_wt = st.number_input("Ash", 0.0, 20.0, float(defaults["Ash"]), step=0.2)

ult_sum = c_wt + h_wt + o_wt + n_wt + s_wt + ash_wt
ult_cls = "sum-ok" if 98.0 <= ult_sum <= 102.0 else "sum-warn"
st.sidebar.markdown(
    f'<div class="sum-pill {ult_cls}">Ultimate Dry Sum: <strong>{ult_sum:.2f} wt.%</strong> '
    f'{"✓" if 98.0 <= ult_sum <= 102.0 else "(Target ≈ 100%)"}</div>',
    unsafe_allow_html=True,
)

st.sidebar.markdown("### 3. Proximate Analysis (wt.%)")
p1, p2 = st.sidebar.columns(2)
with p1:
    moist_wt = st.number_input("Moisture", 0.0, 15.0, float(defaults["Moisture"]), step=0.5)
    fc_wt = st.number_input("Fixed Carbon", 5.0, 30.0, float(defaults["FC"]), step=0.5)
with p2:
    vm_wt = st.number_input("Volatile Matter", 50.0, 90.0, float(defaults["VM"]), step=0.5)

dry_prox_sum = vm_wt + fc_wt + ash_wt
prox_cls = "sum-ok" if 97.0 <= dry_prox_sum <= 103.0 else "sum-warn"
st.sidebar.markdown(
    f'<div class="sum-pill {prox_cls}">Dry Proximate (VM+FC+Ash): <strong>{dry_prox_sum:.1f}%</strong></div>',
    unsafe_allow_html=True,
)

if ash_wt > 15.3:
    st.sidebar.warning(
        f"⚠️ Ash ({ash_wt:.1f} wt.%) exceeds the validated 0.2–15.3 wt.% training range; treat predictions as extrapolation."
    )

user_vals = {
    "C": c_wt, "H": h_wt, "N": n_wt, "S": s_wt, "O": o_wt, "Ash": ash_wt,
    "Moisture": moist_wt, "VM": vm_wt, "FC": fc_wt,
    "Temp": temp_c, "SB": sb_ratio, "Type": gasifier_type,
}

# ---------------------------------------------------------------------------
# 3. LIVE SYNGAS PREDICTIONS & KPI CARDS
# ---------------------------------------------------------------------------
head_l, head_r = st.columns([3, 1])
with head_l:
    st.subheader("📊 Live Syngas Predictions")
with head_r:
    input_df = make_input_df(user_vals)
    res = predict_syngas(bundle, input_df)
    export_df = pd.DataFrame([{
        "Preset": preset_choice,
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
        "⬇️ Export Run (CSV)",
        data=export_df.to_csv(index=False).encode("utf-8"),
        file_name="syngas_prediction_report.csv",
        mime="text/csv",
        use_container_width=True,
    )

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("H₂ (mole %)", f"{res['H2']:.2f}", help="Hydrogen dry molar concentration")
m2.metric("CO (mole %)", f"{res['CO']:.2f}", help="Carbon monoxide dry molar concentration")
m3.metric("CO₂ (mole %)", f"{res['CO2']:.2f}", help="Carbon dioxide dry molar concentration")
m4.metric("CH₄ (mole %)", f"{res['CH4']:.2f}", help="Methane dry molar concentration")
m5.metric("Syngas LHV", f"{res['LHV']:.2f} MJ/Nm³", help="Lower Heating Value at STP")
m6.metric("H₂ / CO Ratio", f"{res['H2_CO']:.2f}", help="Molar ratio governing downstream synthesis")

st.markdown("")

# ---------------------------------------------------------------------------
# 4. VISUAL COMPOSITION & PROCESS QUALITY ASSESSMENT
# ---------------------------------------------------------------------------
col_chart, col_note = st.columns([1.65, 1], gap="medium")

with col_chart:
    with st.container(border=True):
        gases = ["H2", "CO", "CO2", "CH4"]
        y_vals = [res[g] for g in gases]
        fig_bar = go.Figure(
            data=[
                go.Bar(
                    x=["H₂", "CO", "CO₂", "CH₄"],
                    y=y_vals,
                    text=[f"<b>{v:.1f}%</b>" for v in y_vals],
                    textposition="outside",
                    cliponaxis=False,
                    marker=dict(
                        color=[COLORS["H2"], COLORS["CO"], COLORS["CO2"], COLORS["CH4"]],
                        line=dict(width=0),
                    ),
                    width=0.52,
                )
            ]
        )
        fig_bar.update_layout(
            title=dict(text="Predicted Dry Syngas Composition (mole %)", font=dict(size=15)),
            yaxis=dict(
                title="Concentration (mole %)",
                range=[0, max(y_vals) * 1.22 + 2],
                gridcolor="rgba(255,255,255,0.08)",
                zerolinecolor="rgba(255,255,255,0.15)",
            ),
            xaxis=dict(title="Gas Species"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=330,
            margin=dict(l=15, r=15, t=48, b=15),
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with col_note:
    with st.container(border=True):
        st.markdown("#### 🧪 Process Quality Assessment")
        if res["H2_CO"] >= 2.0:
            st.success(
                f"**Synthesis-Ready Syngas ($\text{{H}}_2/\text{{CO}} = {res['H2_CO']:.2f}$):** "
                "Ideal stoichiometry for **methanol synthesis**, **Fischer–Tropsch liquids**, or **PSA $\text{H}_2$ recovery**."
            )
        elif res["H2_CO"] >= 1.0:
            st.info(
                f"**Balanced Syngas ($\text{{H}}_2/\text{{CO}} = {res['H2_CO']:.2f}$):** "
                "Well-suited for **IGCC gas turbines**, **SOFC fuel cells**, or **oxo-alcohol synthesis**."
            )
        else:
            st.warning(
                f"**CO-Rich Syngas ($\text{{H}}_2/\text{{CO}} = {res['H2_CO']:.2f}$):** "
                "Suitable for direct combustion/heating; raise **$S/B$** or **Temperature** to drive Water-Gas Shift toward $\text{H}_2$."
            )

        q1, q2 = st.columns(2)
        q1.metric("Combustible Gas", f"{res['Combustible']:.1f}%", help="H₂ + CO + CH₄ sum")
        q2.metric("Reactor Regime", "Fluidized" if gasifier_type == "fluid" else "Fixed Bed", help=f"At {temp_c} °C, S/B={sb_ratio:.2f}")

        st.caption(
            "**STP Heating Value Basis:** $\\text{LHV} = 0.1078\\,\\text{H}_2 + 0.1263\\,\\text{CO} + 0.3581\\,\\text{CH}_4\\;(\\text{MJ/Nm}^3)$"
        )

# ---------------------------------------------------------------------------
# 5. ENGINEERING ANALYSIS & INTERPRETATION (CLO-3)
# ---------------------------------------------------------------------------
st.markdown("### 🔬 Engineering Analysis & Chemical Interpretation")
tab_sens, tab_diag, tab_chem = st.tabs([
    "📈 Live Sensitivity Sweeps",
    "🎯 Stage 2 Model Diagnostics",
    "⚗️ Reaction Engineering Interpretation",
])

with tab_sens:
    c_t, c_sb = st.columns(2, gap="medium")

    with c_t:
        with st.container(border=True):
            temps = np.linspace(650, 920, 28)
            t_h2, t_lhv = [], []
            for t in temps:
                r = predict_syngas(bundle, make_input_df({**user_vals, "Temp": float(t)}))
                t_h2.append(r["H2"])
                t_lhv.append(r["LHV"])

            fig_t = go.Figure()
            fig_t.add_trace(
                go.Scatter(
                    x=temps,
                    y=t_h2,
                    mode="lines+markers",
                    name="H₂ (mole %)",
                    line=dict(color=COLORS["H2"], width=2.8),
                    marker=dict(size=5),
                )
            )
            fig_t.add_trace(
                go.Scatter(
                    x=temps,
                    y=t_lhv,
                    mode="lines+markers",
                    name="LHV (MJ/Nm³)",
                    yaxis="y2",
                    line=dict(color=COLORS["LHV"], width=2.5, dash="dot"),
                    marker=dict(size=5, symbol="diamond"),
                )
            )
            fig_t.add_vline(
                x=temp_c,
                line_dash="dash",
                line_color="#38BDF8",
                annotation_text=f" Current: {temp_c} °C",
                annotation_position="top left",
                annotation_font_color="#38BDF8",
            )
            fig_t.update_layout(
                title=dict(text="Effect of Gasifier Temperature", font=dict(size=15)),
                xaxis=dict(title="Temperature (°C)", gridcolor="rgba(255,255,255,0.08)"),
                yaxis=dict(
                    title=dict(text="H₂ (mole %)", font=dict(color=COLORS["H2"])),
                    gridcolor="rgba(255,255,255,0.08)",
                ),
                yaxis2=dict(
                    title=dict(text="LHV (MJ/Nm³)", font=dict(color=COLORS["LHV"])),
                    overlaying="y",
                    side="right",
                    showgrid=False,
                ),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=370,
                margin=dict(l=15, r=15, t=60, b=15),
            )
            st.plotly_chart(fig_t, use_container_width=True)

    with c_sb:
        with st.container(border=True):
            sbs = np.linspace(0.4, 2.8, 25)
            s_h2, s_co = [], []
            for sb in sbs:
                r = predict_syngas(bundle, make_input_df({**user_vals, "SB": float(sb)}))
                s_h2.append(r["H2"])
                s_co.append(r["CO"])

            fig_s = go.Figure()
            fig_s.add_trace(
                go.Scatter(
                    x=sbs,
                    y=s_h2,
                    mode="lines+markers",
                    name="H₂ (mole %)",
                    line=dict(color=COLORS["H2"], width=2.8),
                    marker=dict(size=5),
                )
            )
            fig_s.add_trace(
                go.Scatter(
                    x=sbs,
                    y=s_co,
                    mode="lines+markers",
                    name="CO (mole %)",
                    line=dict(color=COLORS["CO"], width=2.5),
                    marker=dict(size=5, symbol="square"),
                )
            )
            fig_s.add_vline(
                x=sb_ratio,
                line_dash="dash",
                line_color="#38BDF8",
                annotation_text=f" Current S/B: {sb_ratio:.2f}",
                annotation_position="top left",
                annotation_font_color="#38BDF8",
            )
            fig_s.update_layout(
                title=dict(text="Effect of Steam-to-Biomass Ratio (S/B)", font=dict(size=15)),
                xaxis=dict(title="Steam-to-Biomass Ratio, S/B (kg/kg)", gridcolor="rgba(255,255,255,0.08)"),
                yaxis=dict(title="Dry Gas Concentration (mole %)", gridcolor="rgba(255,255,255,0.08)"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                hovermode="x unified",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=370,
                margin=dict(l=15, r=15, t=60, b=15),
            )
            st.plotly_chart(fig_s, use_container_width=True)

with tab_diag:
    comp_path = find_file("model_comparison.csv")
    if comp_path:
        with st.container(border=True):
            st.markdown("#### Stage 2 Held-Out Test Set Benchmark ($\text{H}_2$ Model)")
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

with tab_chem:
    with st.container(border=True):
        st.markdown(
            """
            #### Connecting Machine Learning Behavior to Gasification Thermodynamics & Kinetics
            1. **Temperature Dominance (Top Permutation Driver, +3.30 mole % RMSE):**
               Higher reactor temperatures drive **endothermic** $\text{H}_2$-forming pathways—primary char-steam gasification
               ($\\text{C} + \\text{H}_2\\text{O} \\rightarrow \\text{CO} + \\text{H}_2,\\; \\Delta H^\\circ = +131\\text{ kJ/mol}$),
               methane steam reforming ($\\text{CH}_4 + \\text{H}_2\\text{O} \\rightarrow \\text{CO} + 3\\text{H}_2,\\; \\Delta H^\\circ = +206\\text{ kJ/mol}$),
               and thermal tar cracking—causing $\text{H}_2$ concentration to climb sharply above $750\\,^\\circ\\text{C}$.
            2. **Steam-to-Biomass Ratio ($S/B$) & Water-Gas Shift Equilibrium:**
               Raising $S/B$ increases steam partial pressure, pushing the moderately exothermic **Water-Gas Shift (WGS)** reaction
               ($\\text{CO} + \\text{H}_2\\text{O} \\rightleftharpoons \\text{CO}_2 + \\text{H}_2,\\; \\Delta H^\\circ = -41\\text{ kJ/mol}$)
               forward to convert $\text{CO}$ into additional $\text{H}_2$ and $\text{CO}_2$. Above $S/B \\approx 1.8\\text{–}2.0$, excess sensible heat load cools the bed and flattens marginal $\text{H}_2$ gains.
            3. **Feedstock Carbon & Volatile Matter:**
               Ultimate Carbon (`C`) governs the stoichiometric carbon pool for steam reforming and Boudouard
               ($\\text{C} + \\text{CO}_2 \\rightleftharpoons 2\\text{CO}$) pathways, whereas high Volatile Matter accelerates rapid devolatilization into light hydrocarbons that crack into $\text{H}_2$ and $\text{CO}$.
            4. **Why Nonlinear Gradient Boosting Outperforms Linear Regression:**
               Coupled equilibrium shifts and fixed-bed vs. fluidized-bed heat/mass transfer regimes create strong feature interactions that OLS cannot capture—explaining the **9.55% RMSE** and **19.82% MAE** error reductions achieved by the tuned GBR model ($R^2 = 0.7059$).
            """
        )
