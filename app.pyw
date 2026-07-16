import streamlit as st
import pickle
import numpy as np
import os
import math
import datetime

# ----------------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------------
st.set_page_config(
    page_title="Fraud Guard",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# STYLING
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .app-header {
        padding: 1.75rem 2rem;
        border-radius: 14px;
        background: linear-gradient(135deg, #4338CA 0%, #6D28D9 55%, #9333EA 100%);
        color: white;
        margin-bottom: 1.5rem;
    }
    .app-header h1 { margin: 0; font-size: 1.9rem; font-weight: 700; }
    .app-header p { margin: .35rem 0 0 0; opacity: .9; font-size: .95rem; }

    .section-card {
        background: var(--background-color, #ffffff);
        border: 1px solid rgba(120,120,120,0.15);
        border-radius: 12px;
        padding: 1.25rem 1.4rem;
        margin-bottom: 1rem;
    }

    .result-fraud {
        background: linear-gradient(135deg, #FEE2E2 0%, #FECACA 100%);
        border: 1px solid #F87171;
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
    }
    .result-fraud h2 { color: #B91C1C; margin: 0; }

    .result-safe {
        background: linear-gradient(135deg, #DCFCE7 0%, #BBF7D0 100%);
        border: 1px solid #4ADE80;
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
    }
    .result-safe h2 { color: #15803D; margin: 0; }

    div.stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #4338CA 0%, #9333EA 100%);
        border: none;
        font-weight: 600;
        padding: .65rem 0;
    }

    .stTabs [data-baseweb="tab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------
# LOAD MODEL & SCALER
# ----------------------------------------------------------------------------
@st.cache_resource
def load_assets():
    model = pickle.load(open("model.pkl", "rb"))
    scaler = pickle.load(open("scaler.pkl", "rb"))
    return model, scaler

model, scaler = None, None
assets_ok = True
try:
    model, scaler = load_assets()
except FileNotFoundError:
    assets_ok = False

# ----------------------------------------------------------------------------
# SESSION STATE
# ----------------------------------------------------------------------------
if "v_values" not in st.session_state:
    st.session_state.v_values = {f"V{i}": 0.0 for i in range(1, 29)}
if "time_input" not in st.session_state:
    st.session_state.time_input = 0.0
if "amount_input" not in st.session_state:
    st.session_state.amount_input = 0.0
if "history" not in st.session_state:
    st.session_state.history = []

def load_sample(kind):
    """Fill inputs with an illustrative sample so users can try the demo quickly."""
    rng = np.random.default_rng(42 if kind == "normal" else 7)
    if kind == "normal":
        st.session_state.time_input = 40000.0
        st.session_state.amount_input = 65.50
        vals = rng.normal(0, 1, 28)
    else:
        st.session_state.time_input = 5000.0
        st.session_state.amount_input = 1.00
        vals = rng.normal(0, 6, 28)
    for i in range(1, 29):
        st.session_state.v_values[f"V{i}"] = float(vals[i - 1])

def reset_all():
    st.session_state.time_input = 0.0
    st.session_state.amount_input = 0.0
    for i in range(1, 29):
        st.session_state.v_values[f"V{i}"] = 0.0

def render_gauge_svg(probability):
    """Build a dependency-free half-circle risk gauge as inline SVG."""
    pct = max(0.0, min(1.0, probability))
    angle = math.pi * pct  # 0 (empty) .. pi (full), sweeping left-to-right
    cx, cy, r = 150, 150, 120

    # Needle endpoint (gauge sweeps from left=0% to right=100% along the top half)
    needle_x = cx - r * math.cos(angle)
    needle_y = cy - r * math.sin(angle)

    if pct < 0.3:
        color = "#16A34A"
        label = "Low risk"
    elif pct < 0.7:
        color = "#CA8A04"
        label = "Medium risk"
    else:
        color = "#DC2626"
        label = "High risk"

    return f"""
    <div style="text-align:center;">
        <svg viewBox="0 0 300 190" width="100%" style="max-width:340px;">
            <path d="M 30 150 A 120 120 0 0 1 90.9 44.3" fill="none" stroke="#DCFCE7" stroke-width="22" stroke-linecap="round"/>
            <path d="M 90.9 44.3 A 120 120 0 0 1 209.1 44.3" fill="none" stroke="#FEF9C3" stroke-width="22" stroke-linecap="round"/>
            <path d="M 209.1 44.3 A 120 120 0 0 1 270 150" fill="none" stroke="#FEE2E2" stroke-width="22" stroke-linecap="round"/>
            <line x1="{cx}" y1="{cy}" x2="{needle_x:.1f}" y2="{needle_y:.1f}" stroke="{color}" stroke-width="5" stroke-linecap="round"/>
            <circle cx="{cx}" cy="{cy}" r="9" fill="{color}"/>
            <text x="150" y="130" text-anchor="middle" font-size="34" font-weight="700" fill="{color}">{pct:.0%}</text>
            <text x="150" y="160" text-anchor="middle" font-size="14" fill="#6B7280">{label}</text>
        </svg>
        <div style="font-size:.85rem; color:#6B7280; margin-top:-.5rem;">Fraud Risk Score</div>
    </div>
    """

# ----------------------------------------------------------------------------
# SIDEBAR
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Transaction Details")
    st.caption("Core info that isn't part of the PCA features.")

    st.number_input(
        "Transaction Time (seconds)", min_value=0.0, key="time_input",
        help="Seconds elapsed since the first transaction in the dataset."
    )
    st.number_input(
        "Transaction Amount ($)", min_value=0.0, key="amount_input", format="%.2f"
    )

    st.divider()
    st.markdown("### 🎲 Quick Demo Data")
    st.caption("Not sure what to enter? Try a sample transaction.")
    c1, c2 = st.columns(2)
    c1.button("✅ Normal sample", on_click=load_sample, args=("normal",), use_container_width=True)
    c2.button("🚨 Risky sample", on_click=load_sample, args=("risky",), use_container_width=True)
    st.button("↺ Reset all fields", on_click=reset_all, use_container_width=True)

    st.divider()
    if st.session_state.history:
        st.markdown("### 🕓 Recent checks")
        for h in reversed(st.session_state.history[-5:]):
            icon = "🚨" if h["fraud"] else "✅"
            st.caption(f"{icon} {h['time']} — ${h['amount']:.2f} — {h['prob']:.1%}")

    st.divider()
    with st.expander("🛠 Debug info"):
        st.write("Current folder:", os.getcwd())
        st.write("Files:", os.listdir())

# ----------------------------------------------------------------------------
# HEADER
# ----------------------------------------------------------------------------
st.markdown("""
<div class="app-header">
    <h1>💳 Credit Card Fraud Detection</h1>
    <p>AI-powered analysis of transaction features to flag potential fraudulent activity in real time.</p>
</div>
""", unsafe_allow_html=True)

if not assets_ok:
    st.error("⚠️ Could not find `model.pkl` or `scaler.pkl`. Please make sure both files are in the app directory, then refresh the page.")
    st.stop()

# ----------------------------------------------------------------------------
# FEATURE INPUT
# ----------------------------------------------------------------------------
st.markdown("#### PCA-Transformed Features (V1–V28)")
st.caption("These come from a PCA transformation of the original transaction data and typically range roughly between -5 and 5.")

tab1, tab2, tab3, tab4 = st.tabs(["V1 – V7", "V8 – V14", "V15 – V21", "V22 – V28"])
ranges = [(1, 8), (8, 15), (15, 22), (22, 29)]

for tab, (lo, hi) in zip([tab1, tab2, tab3, tab4], ranges):
    with tab:
        cols = st.columns(4)
        for idx, i in enumerate(range(lo, hi)):
            key = f"V{i}"
            cols[idx % 4].number_input(
                f"Feature {key}", key=f"input_{key}",
                value=st.session_state.v_values[key],
                format="%.4f",
                on_change=lambda k=key: st.session_state.v_values.__setitem__(
                    k, st.session_state[f"input_{k}"]
                ),
            )

v_inputs = [st.session_state.v_values[f"V{i}"] for i in range(1, 29)]

# ----------------------------------------------------------------------------
# PREDICTION
# ----------------------------------------------------------------------------
st.markdown("---")
analyze_col, _ = st.columns([1, 2])
run = analyze_col.button("🔍 Analyze Transaction", use_container_width=True, type="primary")

if run:
    input_data = [st.session_state.time_input] + v_inputs + [st.session_state.amount_input]
    data_array = np.array([input_data])

    scaled_data = scaler.transform(data_array)
    prediction = model.predict(scaled_data)
    probability = model.predict_proba(scaled_data)[0][1]
    is_fraud = prediction[0] == 1

    st.session_state.history.append({
        "time": datetime.datetime.now().strftime("%H:%M:%S"),
        "amount": st.session_state.amount_input,
        "prob": probability,
        "fraud": is_fraud,
    })

    st.markdown("#### Analysis Result")
    res_col, gauge_col = st.columns([1, 1])

    with res_col:
        if is_fraud:
            st.markdown("""
            <div class="result-fraud">
                <h2>🚨 Potential Fraud Detected</h2>
                <p style="margin-top:.5rem; color:#7F1D1D;">
                    This transaction exceeds safety thresholds and should be flagged for manual review.
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="result-safe">
                <h2>✅ Transaction Appears Normal</h2>
                <p style="margin-top:.5rem; color:#14532D;">
                    No strong fraud indicators were found in this transaction.
                </p>
            </div>
            """, unsafe_allow_html=True)

        st.metric("Fraud Probability", f"{probability:.2%}")
        st.metric("Transaction Amount", f"${st.session_state.amount_input:,.2f}")

    with gauge_col:
        st.markdown(render_gauge_svg(probability), unsafe_allow_html=True)

    if is_fraud:
        st.warning("**Action required:** Recommend flagging this transaction for manual review before it is completed.")
    else:
        st.info("No action needed — transaction can proceed as normal.")
else:
    st.info("Fill in the transaction details and features, then click **Analyze Transaction** to see the result.")
