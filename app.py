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

st.set_page_config(
    page_title="Biomass Gasification Syngas Predictor | UET Lahore",
    page_icon="⚗️",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Exact feature names expected by the Stage 2 ColumnTransformer pipeline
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
    "Custom Input": None,
    "Wood Sawdust (Fluidized Bed, 800 °C)": {
        "C": 48.9, "H": 5.4, "N": 0.25, "S": 0.10, "O": 39.7, "Ash": 5.65,
        "Moisture": 8.0, "VM": 79.9, "FC": 14.45,
        "Temp": 800, "SB": 1.16, "Type": "fluid",
    },
    "Rice Husk (Fixed Bed, 750 °C)": {
        "C": 38.5, "H": 5.2, "N": 0.55, "S": 0.12, "O": 37.6, "Ash": 18.0,
        "Moisture": 9.5, "VM": 65.2, "FC": 16.8,
        "Temp": 750, "SB": 1.00, "Type": "fix",
    },
    "Pine Pellets (High-Temp Steam, 850 °C)": {
        "C": 50.8, "H": 6.1, "N": 0.15, "S": 0.05, "O": 41.9, "Ash": 1.0,
        "Moisture": 6.5, "VM": 82.0, "FC": 17.0,
        "Temp": 850, "SB": 1.50, "Type": "fluid",
    },
}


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

    # Forward-fill merged top-level headers (fixes Unnamed: X_level_0 in CSV exports)
    flat_cols = []
    last_c0 = ""
    for c0, c1 in raw_df.columns:
        c0_str = str(c0).strip()
        c1_str = str(c1).strip()
        if c0_str and "Unnamed" not in c0_str:
            last_c0 = c0_str
        col_name = f"{last_c0} | {c1_str}" if (c1_str and "Unnamed" not in c1_str) else last_c0
        # Normalize common CSV encoding artifacts for °C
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
    return {**preds, "LHV": lhv, "H2_CO": h2_co}


# ---------------------------------------------------------------------------
# 1. APP INTRODUCTION & SYSTEM BOUNDARIES
# ---------------------------------------------------------------------------
st.title("Biomass Steam Gasification Syngas & LHV Predictor")
st.caption(
    "Department of Chemical Engineering, UET Lahore | "
    "Group: Muhammad Zain (2023-CH-268) & Hamna Mazher (2023-CH-240) | "
    "Submitted to: Dr. Zohaib Atiq"
)

with st.expander("App Introduction, Capabilities & System Boundaries", expanded=True):
    st.markdown(
        """
        This end-to-end machine learning tool predicts **dry syngas composition**
        ($\\text{H}_2$, $\\text{CO}$, $\\text{CO}_2$, $\\text{CH}_4$ in mole %) and
        **Lower Heating Value (LHV, MJ/Nm³)** for biomass steam gasification using
        tuned **Gradient Boosting Regressors** trained on **103 literature experiments**.

- **Key Capabilities:** Real-time syngas composition & LHV prediction, $\\text{H}_2/\\text{CO}$ ratio
          assessment, live temperature & steam-to-biomass ($S/B$) sensitivity sweeps, and diagnostic validation.
- **System Boundaries:** Validated for biomass feedstocks within **Temperature: 600–920 °C**,
          **Steam-to-Biomass ($S/B$): 0.3–3.1**, **Ash: 0.2–15.3 wt.%**, and **Fixed-Bed (`fix`)** or
          **Fluidized-Bed (`fluid`)** steam gasifiers.
        """
    )

bundle = load_models()
if bundle is None:
    st.error(
        "Model weights could not be loaded. Please ensure `Training dataset (1).xlsx` or `Training dataset (1).csv` is in the repository root."
    )
    st.stop()

# ---------------------------------------------------------------------------
# 2. INTERACTIVE UNIT-LABELED USER INPUTS (SIDEBAR)
# ---------------------------------------------------------------------------
st.sidebar.header("Process & Feedstock Inputs")
preset_choice = st.sidebar.selectbox("Load Feedstock Preset", list(PRESETS.keys()), index=1)
defaults = PRESETS[preset_choice] or PRESETS["Wood Sawdust (Fluidized Bed, 800 °C)"]

st.sidebar.subheader("Gasifier Operating Conditions")
temp_c = st.sidebar.slider("Temperature (°C)", 600, 920, int(defaults["Temp"]), step=10)
sb_ratio = st.sidebar.slider("Steam-to-Biomass Ratio, S/B (kg/kg)", 0.30, 3.10, float(defaults["SB"]), step=0.05)
gasifier_type = st.sidebar.selectbox(
    "Gasifier Type", ["fluid", "fix"],
    index=0 if defaults["Type"] == "fluid" else 1,
    format_func=lambda x: "Fluidized Bed (fluid)" if x == "fluid" else "Fixed Bed (fix)",
)

st.sidebar.subheader("Ultimate Analysis (wt.%, dry basis)")
c_wt = st.sidebar.number_input("Carbon, C (wt.%)", 30.0, 60.0, float(defaults["C"]), step=0.5)
h_wt = st.sidebar.number_input("Hydrogen, H (wt.%)", 3.0, 8.0, float(defaults["H"]), step=0.1)
o_wt = st.sidebar.number_input("Oxygen, O (wt.%)", 25.0, 55.0, float(defaults["O"]), step=0.5)
n_wt = st.sidebar.number_input("Nitrogen, N (wt.%)", 0.0, 10.0, float(defaults["N"]), step=0.05)
s_wt = st.sidebar.number_input("Sulfur, S (wt.%)", 0.0, 1.0, float(defaults["S"]), step=0.02)
ash_wt = st.sidebar.number_input("Ash (wt.%)", 0.0, 20.0, float(defaults["Ash"]), step=0.2)

st.sidebar.subheader("Proximate Analysis (wt.%)")
moist_wt = st.sidebar.number_input("Moisture (wt.%)", 0.0, 15.0, float(defaults["Moisture"]), step=0.5)
vm_wt = st.sidebar.number_input("Volatile Matter (wt.%)", 50.0, 90.0, float(defaults["VM"]), step=0.5)
fc_wt = st.sidebar.number_input("Fixed Carbon (wt.%)", 5.0, 30.0, float(defaults["FC"]), step=0.5)

user_vals = {
    "C": c_wt, "H": h_wt, "N": n_wt, "S": s_wt, "O": o_wt, "Ash": ash_wt,
    "Moisture": moist_wt, "VM": vm_wt, "FC": fc_wt,
    "Temp": temp_c, "SB": sb_ratio, "Type": gasifier_type,
}

# ---------------------------------------------------------------------------
# 3. LIVE MODEL PREDICTIONS
# ---------------------------------------------------------------------------
st.header("Live Syngas Predictions")
input_df = make_input_df(user_vals)
res = predict_syngas(bundle, input_df)

m1, m2, m3, m4, m5, m6 = st.columns(6)
m1.metric("H₂ (mole %)", f"{res['H2']:.2f}")
m2.metric("CO (mole %)", f"{res['CO']:.2f}")
m3.metric("CO₂ (mole %)", f"{res['CO2']:.2f}")
m4.metric("CH₄ (mole %)", f"{res['CH4']:.2f}")
m5.metric("Syngas LHV (MJ/Nm³)", f"{res['LHV']:.2f}")
m6.metric("H₂ / CO Molar Ratio", f"{res['H2_CO']:.2f}")

col_chart, col_note = st.columns([2, 1])
with col_chart:
    gases = ["H2", "CO", "CO2", "CH4"]
    fig_bar = go.Figure(
        data=[go.Bar(
            x=["H₂", "CO", "CO₂", "CH₄"],
            y=[res[g] for g in gases],
            text=[f"{res[g]:.1f}%" for g in gases],
            textposition="auto",
            marker_color=["#1f77b4", "#ff7f0e", "#7f7f7f", "#2ca02c"],
        )]
    )
    fig_bar.update_layout(
        title="Predicted Dry Syngas Composition (mole %)",
        yaxis_title="Concentration (mole %)",
        height=340,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with col_note:
    st.subheader("Process Quality Assessment")
    if res["H2_CO"] >= 2.0:
        st.success(f"High H₂/CO ({res['H2_CO']:.2f}) — suitable for methanol / Fischer–Tropsch synthesis or H₂ recovery.")
    elif res["H2_CO"] >= 1.0:
        st.info(f"Moderate H₂/CO ({res['H2_CO']:.2f}) — balanced syngas for power generation or fuel synthesis.")
    else:
        st.warning(f"Low H₂/CO ({res['H2_CO']:.2f}) — CO-rich syngas; increasing S/B or Temperature can boost H₂.")
    st.caption(
        "LHV is computed thermodynamically at STP from predicted combustible fractions: "
        "LHV = 0.1078·H₂ + 0.1263·CO + 0.3581·CH₄ (MJ/Nm³)."
    )

# ---------------------------------------------------------------------------
# 4. ENGINEERING ANALYSIS & INTERPRETATION (CLO-3)
# ---------------------------------------------------------------------------
st.header("Engineering Analysis & Chemical Interpretation")
tab_sens, tab_diag, tab_chem = st.tabs([
    "Live Sensitivity Trends",
    "Stage 2 Model Diagnostics",
    "Chemical Engineering Interpretation",
])

with tab_sens:
    c_t, c_sb = st.columns(2)
    with c_t:
        temps = np.linspace(650, 920, 28)
        t_h2, t_lhv = [], []
        for t in temps:
            v = {**user_vals, "Temp": float(t)}
            r = predict_syngas(bundle, make_input_df(v))
            t_h2.append(r["H2"])
            t_lhv.append(r["LHV"])
        fig_t = go.Figure()
        fig_t.add_trace(go.Scatter(x=temps, y=t_h2, mode="lines+markers", name="H₂ (mole %)"))
        fig_t.add_trace(go.Scatter(x=temps, y=t_lhv, mode="lines", name="LHV (MJ/Nm³)", yaxis="y2"))
        fig_t.add_vline(x=temp_c, line_dash="dash", line_color="red")
        fig_t.update_layout(
            title="Effect of Gasifier Temperature (Current Feedstock)",
            xaxis_title="Temperature (°C)",
            yaxis=dict(title="H₂ (mole %)"),
            yaxis2=dict(title="LHV (MJ/Nm³)", overlaying="y", side="right"),
            height=360,
        )
        st.plotly_chart(fig_t, use_container_width=True)

    with c_sb:
        sbs = np.linspace(0.4, 2.8, 25)
        s_h2, s_co = [], []
        for sb in sbs:
            v = {**user_vals, "SB": float(sb)}
            r = predict_syngas(bundle, make_input_df(v))
            s_h2.append(r["H2"])
            s_co.append(r["CO"])
        fig_s = go.Figure()
        fig_s.add_trace(go.Scatter(x=sbs, y=s_h2, mode="lines+markers", name="H₂ (mole %)"))
        fig_s.add_trace(go.Scatter(x=sbs, y=s_co, mode="lines", name="CO (mole %)"))
        fig_s.add_vline(x=sb_ratio, line_dash="dash", line_color="red")
        fig_s.update_layout(
            title="Effect of Steam-to-Biomass Ratio S/B (Current Feedstock)",
            xaxis_title="Steam-to-Biomass Ratio, S/B (kg/kg)",
            yaxis_title="Dry Gas Concentration (mole %)",
            height=360,
        )
        st.plotly_chart(fig_s, use_container_width=True)

with tab_diag:
    comp_path = find_file("model_comparison.csv")
    if comp_path:
        st.subheader("Stage 2 Held-Out Test Performance (H₂ Model)")
        st.dataframe(pd.read_csv(comp_path), use_container_width=True, hide_index=True)

    d1, d2 = st.columns(2)
    parity_img = find_file("parity_and_residual_plots.png")
    perm_img = find_file("permutation_importance.png")
    with d1:
        if parity_img:
            st.image(str(parity_img), caption="Parity & Residual Plots (Optimized GBR)", use_container_width=True)
    with d2:
        if perm_img:
            st.image(str(perm_img), caption="Permutation Feature Importance (Test Set)", use_container_width=True)

with tab_chem:
    st.markdown(
        """
        ### Connecting ML Behavior to Gasification Principles
1. **Temperature Dominance (Top Permutation Driver, +3.30 mole % RMSE):**
           Higher gasifier temperatures favor **endothermic** H₂-producing reactions—specifically primary char-steam
           gasification ($\\text{C} + \\text{H}_2\\text{O} \\rightarrow \\text{CO} + \\text{H}_2,\\; \\Delta H^\\circ = +131\\text{ kJ/mol}$),
           methane steam reforming ($\\text{CH}_4 + \\text{H}_2\\text{O} \\rightarrow \\text{CO} + 3\\text{H}_2,\\; \\Delta H^\\circ = +206\\text{ kJ/mol}$),
           and thermal tar cracking. Consequently, both $\\text{H}_2$ yield and gas quality rise strongly above 750 °C.
2. **Steam-to-Biomass Ratio ($S/B$) & Water-Gas Shift:**
           Increasing $S/B$ raises steam partial pressure, driving the **Water-Gas Shift (WGS)** equilibrium
           ($\\text{CO} + \\text{H}_2\\text{O} \\rightleftharpoons \\text{CO}_2 + \\text{H}_2,\\; \\Delta H^\\circ = -41\\text{ kJ/mol}$)
           to convert $\\text{CO}$ into additional $\\text{H}_2$ and $\\text{CO}_2$. Beyond $S/B \\approx 1.8\\text{–}2.0$,
           excess steam cools the reactor bed and yields diminishing marginal $\\text{H}_2$ gains.
3. **Feedstock Carbon & Volatile Matter:**
           Ultimate Carbon (`C`) sets the stoichiometric carbon pool available for reforming and Boudouard
           ($\\text{C} + \\text{CO}_2 \\rightleftharpoons 2\\text{CO}$) pathways, while high Volatile Matter promotes
           rapid devolatilization into light hydrocarbons that crack into $\\text{H}_2$ and $\\text{CO}$.
4. **Why Nonlinear Gradient Boosting Outperforms Linear Regression:**
           Coupled equilibrium shifts and fixed-bed vs. fluidized-bed heat/mass transfer regimes create
           nonlinear interactions that OLS cannot represent, explaining the **9.55% RMSE** and **19.82% MAE**
           reduction achieved by the optimized GBR model ($R^2 = 0.7059$).
        """
    )
