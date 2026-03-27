import streamlit as st
import pandas as pd
import numpy as np
import time

from dataset_generator import load_projectile_dataset
from model_training import train_and_evaluate_models
from visualization import (
    plot_trajectory, plot_angle_vs_range,
    plot_accuracy_gauge, plot_model_bar,
    calculate_trajectory
)

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Projectile Motion Predictor",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="collapsed"   # 3-col layout — sidebar not used
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS — matches reference video exactly
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&family=Outfit:wght@400;700;900&display=swap');

/* ── Base ─────────────────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: #0E1117;
    color: #E0E0FF;
}
.stApp {
    background:
        radial-gradient(ellipse at 15% 40%, rgba(0,255,136,0.04) 0%, transparent 55%),
        radial-gradient(ellipse at 85% 15%, rgba(123,47,255,0.05) 0%, transparent 50%),
        radial-gradient(ellipse at 55% 85%, rgba(0,200,255,0.03) 0%, transparent 50%),
        linear-gradient(180deg, #0E1117 0%, #090C12 100%);
}

/* ── Hide default Streamlit elements ──────────────────────────────────── */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1rem 1.5rem 2rem !important; max-width: 100% !important; }

/* ── Page Header title ────────────────────────────────────────────────── */
.page-title {
    font-family: 'Outfit', sans-serif;
    font-weight: 900;
    font-size: 2em;
    background: linear-gradient(90deg, #00FF88 0%, #7B2FFF 55%, #00C8FF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
    line-height: 1.1;
    margin-bottom: 2px;
}
.page-subtitle {
    color: #525580;
    font-size: 0.88em;
    letter-spacing: 0.04em;
    margin-bottom: 12px;
}

/* ── Glassmorphism panel / card ───────────────────────────────────────── */
.glass-panel {
    background: linear-gradient(135deg, rgba(18,21,30,0.95) 0%, rgba(14,17,23,0.9) 100%);
    border: 1px solid rgba(0,255,136,0.14);
    border-radius: 14px;
    padding: 16px;
    backdrop-filter: blur(14px);
    box-shadow: 0 0 25px rgba(0,255,136,0.05), inset 0 1px 0 rgba(255,255,255,0.04);
    margin-bottom: 12px;
}
.glass-panel-purple {
    background: linear-gradient(135deg, rgba(18,21,30,0.95) 0%, rgba(14,17,23,0.9) 100%);
    border: 1px solid rgba(123,47,255,0.2);
    border-radius: 14px;
    padding: 16px;
    backdrop-filter: blur(14px);
    box-shadow: 0 0 25px rgba(123,47,255,0.06), inset 0 1px 0 rgba(255,255,255,0.03);
    margin-bottom: 12px;
}

/* ── Section label ────────────────────────────────────────────────────── */
.sec-label {
    font-size: 0.7em;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #00FF88;
    border-left: 3px solid #00FF88;
    padding-left: 8px;
    margin-bottom: 10px;
}
.sec-label-purple {
    font-size: 0.7em;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #7B2FFF;
    border-left: 3px solid #7B2FFF;
    padding-left: 8px;
    margin-bottom: 10px;
}

/* ── Metric cards ─────────────────────────────────────────────────────── */
.metric-row {
    display: flex;
    gap: 8px;
    margin-bottom: 8px;
}
.m-card {
    flex: 1;
    background: rgba(18,21,30,0.9);
    border: 1px solid rgba(0,255,136,0.15);
    border-radius: 10px;
    padding: 10px 8px;
    text-align: center;
}
.m-card-purple {
    flex: 1;
    background: rgba(18,21,30,0.9);
    border: 1px solid rgba(123,47,255,0.2);
    border-radius: 10px;
    padding: 10px 8px;
    text-align: center;
}
.m-label {
    font-size: 0.65em;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #00FF88;
    margin-bottom: 4px;
}
.m-label-purple { color: #7B2FFF; font-size: 0.65em; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 4px; }
.m-label-cyan   { color: #00FFFF; font-size: 0.65em; font-weight: 600; text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 4px; }
.m-val {
    font-family: 'Outfit', sans-serif;
    font-size: 1.55em;
    font-weight: 900;
    color: #00FF88;
    line-height: 1;
}
.m-val-purple { font-family: 'Outfit', sans-serif; font-size: 1.55em; font-weight: 900; color: #BF5FFF; line-height: 1; }
.m-val-cyan   { font-family: 'Outfit', sans-serif; font-size: 1.55em; font-weight: 900; color: #00FFFF; line-height: 1; }
.m-val-orange { font-family: 'Outfit', sans-serif; font-size: 1.55em; font-weight: 900; color: #FF8C42; line-height: 1; }
.m-sub { font-size: 0.65em; color: #44446A; margin-top: 3px; }

/* ── Live telemetry bar ───────────────────────────────────────────────── */
.telem-bar {
    display: flex;
    gap: 6px;
    padding: 10px 14px;
    background: rgba(14,17,23,0.95);
    border: 1px solid rgba(0,200,255,0.12);
    border-radius: 10px;
    margin-bottom: 10px;
    align-items: center;
}
.telem-item { text-align: center; flex: 1; }
.telem-label { font-size: 0.6em; color: #00C8FF; text-transform: uppercase; letter-spacing: 0.1em; }
.telem-val   { font-family: 'Outfit', sans-serif; font-size: 1.15em; font-weight: 700; color: #FF8C42; }
.telem-divider { width: 1px; background: rgba(255,255,255,0.06); align-self: stretch; margin: 0 2px; }

/* ── Prediction result cards (right panel) ────────────────────────────── */
.pred-card {
    background: rgba(18,21,30,0.85);
    border-radius: 12px;
    padding: 14px 16px;
    margin-bottom: 10px;
    border-left: 4px solid #00FF88;
}
.pred-card-purple { background: rgba(18,21,30,0.85); border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; border-left: 4px solid #7B2FFF; }
.pred-card-cyan   { background: rgba(18,21,30,0.85); border-radius: 12px; padding: 14px 16px; margin-bottom: 10px; border-left: 4px solid #00FFFF; }
.pred-title { font-size: 0.72em; text-transform: uppercase; letter-spacing: 0.1em; color: #999ACC; margin-bottom: 6px; }
.pred-val   { font-family: 'Outfit', sans-serif; font-size: 1.9em; font-weight: 900; }
.pred-sub   { font-size: 0.7em; color: #55557A; margin-top: 3px; }

/* ── Insight box ─────────────────────────────────────────────────────── */
.insight-box {
    background: rgba(0,255,136,0.04);
    border: 1px solid rgba(0,255,136,0.12);
    border-radius: 10px;
    padding: 12px 14px;
    font-size: 0.82em;
    color: #9999CC;
    line-height: 1.6;
    margin-top: 8px;
}
.insight-box b { color: #00FF88; }

/* ── Buttons ─────────────────────────────────────────────────────────── */
div.stButton > button {
    width: 100%;
    font-weight: 800;
    font-size: 0.88em;
    letter-spacing: 0.05em;
    border: none;
    border-radius: 8px;
    padding: 11px;
    transition: all 0.15s;
}

/* ── Sliders ─────────────────────────────────────────────────────────── */
[data-testid="stSlider"] > div > div > div { background: #00FF88 !important; }
[data-testid="stSlider"] label { color: #666699 !important; font-size: 0.78em !important; text-transform: uppercase; letter-spacing: 0.07em; }
.stSelectbox label { color: #666699 !important; font-size: 0.78em !important; text-transform: uppercase; letter-spacing: 0.07em; }

/* ── Footer section ──────────────────────────────────────────────────── */
.footer-panel {
    background: rgba(14,17,23,0.8);
    border: 1px solid rgba(255,255,255,0.06);
    border-radius: 14px;
    padding: 18px 20px;
}
.footer-title {
    font-family: 'Outfit', sans-serif;
    font-size: 0.85em;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-bottom: 10px;
}
.footer-row {
    display: flex;
    gap: 6px;
    margin-bottom: 6px;
    font-size: 0.8em;
    color: #8888AA;
}
.footer-badge {
    background: rgba(0,255,136,0.1);
    border: 1px solid rgba(0,255,136,0.2);
    border-radius: 5px;
    padding: 2px 8px;
    color: #00FF88;
    font-size: 0.85em;
    font-weight: 600;
}
.footer-badge-purple {
    background: rgba(123,47,255,0.1);
    border: 1px solid rgba(123,47,255,0.25);
    border-radius: 5px;
    padding: 2px 8px;
    color: #BF5FFF;
    font-size: 0.85em;
    font-weight: 600;
}

/* ── Table styling ───────────────────────────────────────────────────── */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────────────────────────
for key, default in [("launched", False), ("sim_t", 1.0), ("playing", False)]:
    if key not in st.session_state:
        st.session_state[key] = default

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA & TRAIN MODELS (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="🔬 Training ML models on your dataset…")
def load_and_train():
    df = load_projectile_dataset()
    best_model, best_name, best_r2, info = train_and_evaluate_models(df)
    return df, best_model, best_name, best_r2, info

df, best_model, best_model_name, best_r2, models_info = load_and_train()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    "<div class='page-title'>🚀 AI-Based Real-Time Projectile Motion Range Predictor</div>",
    unsafe_allow_html=True
)
st.markdown(
    f"<div class='page-subtitle'>Physics · Machine Learning · Real-Time Simulation &nbsp;|&nbsp; "
    f"Best Model: <span style='color:#00FF88'>{best_model_name}</span> "
    f"<span style='color:#7B2FFF'>({best_r2*100:.2f}% R²)</span> &nbsp;|&nbsp; "
    f"<span style='color:#525580'>Dataset: {len(df):,} samples</span></div>",
    unsafe_allow_html=True
)
st.markdown("<hr style='border-color:rgba(255,255,255,0.06);margin:8px 0 14px;'>",
            unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# 3-COLUMN LAYOUT
# Col Left (controls) | Col Center (charts) | Col Right (AI predictions)
# ─────────────────────────────────────────────────────────────────────────────
col_left, col_center, col_right = st.columns([1.05, 2.2, 1.05])

# ══════════════════════════════════════════════════════════════════════════════
# LEFT COLUMN — Input Controls
# ══════════════════════════════════════════════════════════════════════════════
with col_left:
    st.markdown("<div class='sec-label'>⚙️ Launch Parameters</div>", unsafe_allow_html=True)

    velocity  = st.slider("Initial Velocity (m/s)", 5.0, 100.0, 50.0, 1.0)
    angle_deg = st.slider("Launch Angle (°)",        0.0,  90.0, 45.0, 1.0)
    mass      = st.slider("Mass (kg)",               0.1,  10.0,  5.0, 0.1,
                          help="No effect in ideal motion — included as ML feature")

    gravity_map = {
        "🌍 Earth  (9.81)": 9.81,
        "🌙 Moon   (1.62)": 1.62,
        "🔴 Mars   (3.71)": 3.71,
        "⚙️ Custom": None
    }
    g_choice = st.selectbox("Gravity (m/s²)", list(gravity_map.keys()))
    if g_choice == "⚙️ Custom":
        gravity = st.number_input("Enter custom g", 0.1, 100.0, 9.81, 0.1)
        st.warning("⚠️ Custom g not in training data", icon="⚠️")
    else:
        gravity = gravity_map[g_choice]

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Launch button ─────────────────────────────────────────────────────
    st.markdown(
        "<style>.launch-btn > div > button { background: linear-gradient(90deg,#00FF88,#00C8FF) !important; "
        "color:#080C12 !important; box-shadow: 0 0 20px rgba(0,255,136,0.3); }</style>",
        unsafe_allow_html=True
    )
    with st.container():
        st.markdown('<span class="launch-btn">', unsafe_allow_html=True)
        if st.button("🚀  Launch Projectile", use_container_width=True):
            st.session_state.launched = True
            st.session_state.sim_t   = 0.01
            st.session_state.playing = True
        st.markdown('</span>', unsafe_allow_html=True)

    # ── Reset button ──────────────────────────────────────────────────────
    st.markdown(
        "<style>.reset-btn > div > button { background: rgba(255,68,68,0.12) !important; "
        "color:#FF4444 !important; border: 1px solid rgba(255,68,68,0.35) !important; }</style>",
        unsafe_allow_html=True
    )
    with st.container():
        st.markdown('<span class="reset-btn">', unsafe_allow_html=True)
        if st.button("⏹  Reset Simulation", use_container_width=True):
            st.session_state.launched = True
            st.session_state.sim_t   = 1.0
            st.session_state.playing = False
            st.rerun()
        st.markdown('</span>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-label'>🎯 Optimal Angle Finder</div>", unsafe_allow_html=True)

    # ML optimal angle search
    s_angles = np.arange(0, 91, 1)
    s_df = pd.DataFrame({
        "velocity": np.full(91, velocity), "angle": s_angles,
        "gravity": np.full(91, gravity),  "mass": np.full(91, mass)
    })
    ml_preds    = best_model.predict(s_df)
    opt_idx     = int(np.argmax(ml_preds))
    opt_angle   = int(s_angles[opt_idx])
    opt_range   = float(ml_preds[opt_idx])

    st.markdown(f"""
    <div class='glass-panel' style='padding:12px;'>
        <div style='display:flex;justify-content:space-between;align-items:center;'>
            <div>
                <div style='font-size:0.68em;color:#7B2FFF;text-transform:uppercase;letter-spacing:.1em;'>ML Optimal Angle</div>
                <div style='font-family:Outfit;font-size:2.2em;font-weight:900;color:#BF5FFF;line-height:1;'>{opt_angle}°</div>
                <div style='font-size:0.7em;color:#44446A;'>max range at this angle</div>
            </div>
            <div style='text-align:right;'>
                <div style='font-size:0.68em;color:#00FF88;text-transform:uppercase;letter-spacing:.1em;'>Max Range</div>
                <div style='font-family:Outfit;font-size:1.6em;font-weight:900;color:#00FF88;line-height:1;'>{opt_range:.1f}m</div>
                <div style='font-size:0.7em;color:#44446A;'>predicted by ML</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Apply Optimal button
    st.markdown(
        "<style>.apply-btn > div > button { background: rgba(123,47,255,0.15) !important; "
        "color:#BF5FFF !important; border: 1px solid rgba(123,47,255,0.35) !important; }</style>",
        unsafe_allow_html=True
    )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-label'>📥 Data</div>", unsafe_allow_html=True)
    st.download_button(
        "⬇️ Export Dataset (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="projectile_dataset.csv",
        mime="text/csv",
        use_container_width=True
    )
    if st.button("🔄 Retrain Models", use_container_width=True):
        st.cache_data.clear()
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# CENTER COLUMN — Charts
# ══════════════════════════════════════════════════════════════════════════════
with col_center:
    # ── Calculations ──────────────────────────────────────────────────────
    range_formula = (velocity**2 * np.sin(np.radians(2 * angle_deg))) / gravity
    inp_df = pd.DataFrame({"velocity": [velocity], "angle": [angle_deg],
                            "gravity": [gravity], "mass": [mass]})
    ml_range  = float(best_model.predict(inp_df)[0])
    err_pct   = abs(range_formula - ml_range) / max(range_formula, 0.001) * 100

    # Live position
    sim_t = st.session_state.sim_t if st.session_state.launched else 1.0
    x_p, y_p, t_flight = calculate_trajectory(velocity, angle_deg, gravity, sim_t)
    cur_x = float(x_p[-1]) if len(x_p) > 0 else 0.0
    cur_y = float(y_p[-1]) if len(y_p) > 0 else 0.0
    cur_t = t_flight * sim_t
    ar    = np.radians(angle_deg) if angle_deg > 0 else 0.001
    vx    = velocity * np.cos(ar)
    vy    = velocity * np.sin(ar) - gravity * cur_t
    spd   = float(np.sqrt(vx**2 + vy**2))

    # ── Top metric row ────────────────────────────────────────────────────
    st.markdown("<div class='sec-label'>📊 Key Results</div>", unsafe_allow_html=True)
    mc1, mc2, mc3, mc4 = st.columns(4)
    with mc1:
        st.markdown(f"""<div class='m-card'>
            <div class='m-label'>Range Formula</div>
            <div class='m-val'>{range_formula:.1f}</div>
            <div class='m-sub'>metres</div>
        </div>""", unsafe_allow_html=True)
    with mc2:
        st.markdown(f"""<div class='m-card-purple'>
            <div class='m-label-purple'>AI Prediction</div>
            <div class='m-val-purple'>{ml_range:.1f}</div>
            <div class='m-sub'>metres</div>
        </div>""", unsafe_allow_html=True)
    with mc3:
        ec = "#00FF88" if err_pct < 5 else "#FF8C42" if err_pct < 15 else "#FF4444"
        st.markdown(f"""<div class='m-card'>
            <div class='m-label' style='color:{ec};'>Error</div>
            <div class='m-val' style='color:{ec};'>{err_pct:.1f}%</div>
            <div class='m-sub'>formula vs ML</div>
        </div>""", unsafe_allow_html=True)
    with mc4:
        st.markdown(f"""<div class='m-card-purple'>
            <div class='m-label-purple'>Flight Time</div>
            <div class='m-val-purple'>{t_flight:.2f}</div>
            <div class='m-sub'>seconds</div>
        </div>""", unsafe_allow_html=True)

    # ── Live telemetry bar ────────────────────────────────────────────────
    st.markdown(f"""
    <div class='telem-bar'>
        <div style='font-size:0.65em;color:#525580;text-transform:uppercase;letter-spacing:.08em;margin-right:8px;'>Live&nbsp;Telemetry</div>
        <div class='telem-divider'></div>
        <div class='telem-item'><div class='telem-label'>Time</div><div class='telem-val'>{cur_t:.2f}s</div></div>
        <div class='telem-divider'></div>
        <div class='telem-item'><div class='telem-label'>X Pos</div><div class='telem-val'>{cur_x:.1f}m</div></div>
        <div class='telem-divider'></div>
        <div class='telem-item'><div class='telem-label'>Y Height</div><div class='telem-val'>{cur_y:.1f}m</div></div>
        <div class='telem-divider'></div>
        <div class='telem-item'><div class='telem-label'>Speed</div><div class='telem-val'>{spd:.1f}m/s</div></div>
        <div class='telem-divider'></div>
        <div class='telem-item'><div class='telem-label'>Vx</div><div class='telem-val'>{vx:.1f}</div></div>
        <div class='telem-divider'></div>
        <div class='telem-item'><div class='telem-label'>Vy</div><div class='telem-val'>{vy:.1f}</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Simulation controls row ───────────────────────────────────────────
    sc1, sc2, sc3 = st.columns([1, 1, 2])
    with sc1:
        if st.session_state.playing:
            if st.button("⏸ Pause", use_container_width=True):
                st.session_state.playing = False
                st.rerun()
        else:
            if st.button("▶️ Resume", use_container_width=True):
                if st.session_state.sim_t >= 1.0:
                    st.session_state.sim_t = 0.01
                st.session_state.playing = True
                st.rerun()
    with sc2:
        spd_sel = st.selectbox("Sim Speed", ["1×", "2×", "4×", "0.5×"],
                               label_visibility="collapsed")
    with sc3:
        if not st.session_state.playing:
            manual_t = st.slider("Scrub", 0.01, 1.0, float(st.session_state.sim_t),
                                 0.01, label_visibility="collapsed")
            if manual_t != st.session_state.sim_t:
                st.session_state.sim_t = manual_t

    # ── Trajectory chart ──────────────────────────────────────────────────
    fig_traj = plot_trajectory(velocity, angle_deg, gravity, st.session_state.sim_t)
    st.plotly_chart(fig_traj, width="stretch")

    # ── Angle vs Range chart ──────────────────────────────────────────────
    fig_av = plot_angle_vs_range(velocity, gravity, current_angle=angle_deg)
    st.plotly_chart(fig_av, width="stretch")

    # ── Animation loop ────────────────────────────────────────────────────
    if st.session_state.playing:
        spd_map = {"0.5×": 0.008, "1×": 0.018, "2×": 0.036, "4×": 0.072}
        step = spd_map.get(spd_sel, 0.018)
        st.session_state.sim_t = min(st.session_state.sim_t + step, 1.0)
        if st.session_state.sim_t >= 1.0:
            st.session_state.playing = False
        time.sleep(0.04)
        st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN — AI Prediction Panel
# ══════════════════════════════════════════════════════════════════════════════
with col_right:
    st.markdown("<div class='sec-label'>🤖 AI Prediction Results</div>", unsafe_allow_html=True)

    # Range Formula card
    st.markdown(f"""
    <div class='pred-card'>
        <div class='pred-title'>📐 Range Formula  (v²·sin2θ/g)</div>
        <div class='pred-val' style='color:#00FF88;'>{range_formula:.2f} m</div>
        <div class='pred-sub'>Physics ground truth</div>
    </div>
    """, unsafe_allow_html=True)

    # Best ML model with circular gauge
    st.markdown(f"""
    <div class='pred-card-purple'>
        <div class='pred-title'>🌲 {best_model_name}</div>
        <div class='pred-val' style='color:#BF5FFF;'>{ml_range:.2f} m</div>
        <div class='pred-sub'>ML predicted range</div>
    </div>
    """, unsafe_allow_html=True)

    fig_gauge = plot_accuracy_gauge(best_r2 * 100, f"{best_model_name} R²", color="#7B2FFF")
    st.plotly_chart(fig_gauge, width="stretch")

    # Linear Regression separately
    lr_info = models_info.get("Linear Regression", {})
    lr_r2   = lr_info.get("r2", 0) * 100
    lr_pred = float(lr_info["model"].predict(inp_df)[0]) if "model" in lr_info else 0.0
    lr_rmse = lr_info.get("rmse", 0)

    st.markdown(f"""
    <div class='pred-card-cyan'>
        <div class='pred-title'>📈 Linear Regression</div>
        <div class='pred-val' style='color:#00FFFF;'>{lr_pred:.2f} m</div>
        <div class='pred-sub'>R² {lr_r2:.1f}%  |  RMSE {lr_rmse:.1f} m</div>
    </div>
    """, unsafe_allow_html=True)

    # AI Insight box
    if ml_range > 0 and range_formula > 0:
        diff = abs(range_formula - ml_range)
        better = "better" if best_r2 > lr_info.get("r2", 0) else "comparable"
        st.markdown(f"""
        <div class='insight-box'>
            💡 <b>AI Insight</b><br>
            <b>{best_model_name}</b> is {better} than Linear Regression for this task.
            The range formula involves <b>sin(2θ)</b> and <b>v²</b> — non-linear relationships
            that tree-based models capture naturally.<br><br>
            Formula vs ML error: <b style='color:#00FF88;'>{err_pct:.2f}%</b>
            ({diff:.2f} m difference).
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("<div class='sec-label-purple'>📊 Model Leaderboard</div>", unsafe_allow_html=True)
    fig_bar = plot_model_bar(models_info, best_model_name)
    st.plotly_chart(fig_bar, width="stretch")

    # Compact model table
    rows = [{"Model": n, "R²": f"{v['r2']*100:.1f}%", "RMSE": f"{v['rmse']:.0f}m",
             "🏆": "✅" if n == best_model_name else ""}
            for n, v in models_info.items()]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER — ML Workflow + Theory (3 columns, matches reference video)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<hr style='border-color:rgba(255,255,255,0.05);margin:20px 0 14px;'>",
            unsafe_allow_html=True)

fc1, fc2, fc3 = st.columns(3)

with fc1:
    st.markdown("""
    <div class='footer-panel'>
        <div class='footer-title' style='color:#00FF88;'>🔬 ML Workflow</div>
        <div class='footer-row'>Step 1 &nbsp;<span class='footer-badge'>Load CSV Dataset</span></div>
        <div class='footer-row'>Step 2 &nbsp;<span class='footer-badge'>Feature Engineering</span></div>
        <div class='footer-row'>Step 3 &nbsp;<span class='footer-badge'>Train / Test Split (80/20)</span></div>
        <div class='footer-row'>Step 4 &nbsp;<span class='footer-badge'>Train 4 Models</span></div>
        <div class='footer-row'>Step 5 &nbsp;<span class='footer-badge'>Auto-Select Best (R²)</span></div>
        <div class='footer-row'>Step 6 &nbsp;<span class='footer-badge'>Real-time Inference</span></div>
        <div class='footer-row'>Step 7 &nbsp;<span class='footer-badge'>Optimal Angle Search</span></div>
    </div>
    """, unsafe_allow_html=True)

with fc2:
    st.markdown(f"""
    <div class='footer-panel'>
        <div class='footer-title' style='color:#7B2FFF;'>📦 Dataset Info</div>
        <div class='footer-row'>Samples &nbsp;<span class='footer-badge'>{len(df):,}</span></div>
        <div class='footer-row'>Features &nbsp;
            <span class='footer-badge'>velocity</span>
            <span class='footer-badge'>angle</span>
        </div>
        <div class='footer-row'>&nbsp;
            <span class='footer-badge'>gravity</span>
            <span class='footer-badge'>mass</span>
        </div>
        <div class='footer-row'>Target &nbsp;<span class='footer-badge-purple'>range (m)</span></div>
        <div class='footer-row'>Models &nbsp;
            <span class='footer-badge-purple'>LR</span>
            <span class='footer-badge-purple'>DT</span>
            <span class='footer-badge-purple'>RF</span>
            <span class='footer-badge-purple'>SVR</span>
        </div>
        <div class='footer-row'>Best R² &nbsp;<span class='footer-badge'>{best_r2*100:.2f}%</span></div>
    </div>
    """, unsafe_allow_html=True)

with fc3:
    st.markdown("""
    <div class='footer-panel'>
        <div class='footer-title' style='color:#00C8FF;'>📚 Physics Theory</div>
        <div style='font-size:0.82em;color:#6677AA;line-height:1.8;'>
            <b style='color:#00FF88;'>Horizontal:</b> x = v·cos(θ)·t<br>
            <b style='color:#00FF88;'>Vertical:</b> y = v·sin(θ)·t − ½g·t²<br>
            <b style='color:#00FF88;'>Flight Time:</b> T = 2v·sin(θ)/g<br>
            <b style='color:#00FF88;'>Max Height:</b> H = v²·sin²(θ)/2g<br>
            <b style='color:#00FF88;'>Range:</b> R = v²·sin(2θ)/g<br><br>
            <span style='color:#525580;'>45° gives max range because sin(2×45°) = sin(90°) = 1 (maximum).
            Mass cancels in all equations — only v, θ, g matter.</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
