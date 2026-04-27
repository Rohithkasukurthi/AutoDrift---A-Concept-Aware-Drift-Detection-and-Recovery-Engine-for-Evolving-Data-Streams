"""
AutoDrift — Adaptive Concept Drift Monitor
============================================
Run:  streamlit run app.py

Three tabs:
  1. Live Monitor   — real-time streaming predictions + drift markers
  2. Detector View  — per-detector accuracy charts + DSS table
  3. Model Versions — checkpoint timeline with rollback indicators
"""

import sys, os, json, time
sys.path.insert(0, os.path.abspath("."))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from core.detectors import ADWINDetector, DDMDetector, OASWDetector
from core.retrainer import AdaptiveRetrainer
from core.versioner import Versioner
from core.metrics import drift_severity_score, detector_comparison_table

# ═══════════════════════════════════════════════════════════════════════════════
# Page config
# ═══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AutoDrift Monitor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════════════════════════
# Premium dark theme CSS
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(160deg, #0f0c29, #302b63, #24243e);
    color: #e0e0e0;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] .stText { color: #e0e0e0 !important; }
[data-testid="stSidebar"] .stSelectbox label,
[data-testid="stSidebar"] .stSlider label,
[data-testid="stSidebar"] .stCheckbox label { color: #b0bec5 !important; }

/* Main background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0a1a 0%, #0d1b2a 100%);
}

/* Buttons */
.stButton > button {
    background: rgba(96,239,255,0.08) !important;
    color: #60efff !important;
    border: 1px solid rgba(96,239,255,0.3) !important;
    transition: all 0.3s ease;
    width: 100%;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.5px;
}
.stButton > button:hover {
    background: rgba(96,239,255,0.2) !important;
    border-color: #60efff !important;
    box-shadow: 0 0 15px rgba(96,239,255,0.2);
}
.stButton > button:active { transform: scale(0.98); }

/* Metric cards */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 16px 20px;
    backdrop-filter: blur(8px);
}
[data-testid="stMetricValue"] { color: #60efff !important; font-weight: 700; }
[data-testid="stMetricLabel"] { color: #94a3b8 !important; font-size: 0.75rem; }

/* Tabs */
button[data-baseweb="tab"] {
    background: transparent !important;
    color: #94a3b8 !important;
    border-radius: 8px 8px 0 0;
    font-weight: 600;
}
button[data-baseweb="tab"][aria-selected="true"] {
    background: rgba(96,239,255,0.12) !important;
    color: #60efff !important;
    border-bottom: 2px solid #60efff !important;
}

/* Status badges */
.badge-attack {
    background: linear-gradient(90deg,#e63946,#ff6b6b);
    color: white; padding: 4px 14px; border-radius: 20px;
    font-weight: 700; display: inline-block;
}
.badge-normal {
    background: linear-gradient(90deg,#2a9d8f,#52e0c4);
    color: white; padding: 4px 14px; border-radius: 20px;
    font-weight: 700; display: inline-block;
}
.drift-alert {
    background: rgba(230,57,70,0.18);
    border: 1px solid rgba(230,57,70,0.5);
    border-radius: 8px; padding: 8px 14px; margin: 4px 0;
    color: #ff6b6b; font-size: 0.85rem;
}

h1, h2, h3 { color: #e2e8f0 !important; }
p, li { color: #94a3b8; }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════════════
# Constants
# ═══════════════════════════════════════════════════════════════════════════════
DETECTOR_COLORS = {
    "OASW":        "#e63946",
    "ADWIN":       "#f4a261",
    "KSWIN (DDM)": "#2a9d8f",
}

DOMAIN_CONFIG = {
    "Network Intrusion (CIC-IDS-2017)": {
        "stream_csv":   "processed_cic_stream.csv",
        "model_pkl":    "model_versions/best_model_cic.pkl",
        "label_map":    {0: "Normal", 1: "Attack"},
        "versions_dir": "model_versions/cic",
        "icon": "🛡️",
    },
    "Sensor Streams (INSECTS)": {
        "stream_csv":   "processed_insects_stream.csv",
        "model_pkl":    "model_versions/best_model_insects.pkl",
        "label_map":    {},   # dynamic — integer classes
        "versions_dir": "model_versions/insects",
        "icon": "🪲",
    },
}

# ═══════════════════════════════════════════════════════════════════════════════
# Session-state initialisation
# ═══════════════════════════════════════════════════════════════════════════════
_DEFAULTS = dict(
    running=False,
    i=0,
    correct=0,
    accuracy_log=[],
    drift_events={k: [] for k in DETECTOR_COLORS},
    warning_events={k: [] for k in DETECTOR_COLORS},
    retrain_events=[],
    rollback_events=[],
    drift_log=[],
    predictions=[],
    true_labels=[],
    last_domain=None,
)


def _init_state():
    for k, v in _DEFAULTS.items():
        if k not in st.session_state:
            # deep-copy mutable defaults
            if isinstance(v, (list, dict)):
                import copy
                st.session_state[k] = copy.deepcopy(v)
            else:
                st.session_state[k] = v


def _reset_state():
    import copy
    for k, v in _DEFAULTS.items():
        if isinstance(v, (list, dict)):
            st.session_state[k] = copy.deepcopy(v)
        else:
            st.session_state[k] = v
    # Clear domain-specific objects so they are rebuilt for the new domain
    for key in ["retrainer", "versioner"]:
        if key in st.session_state:
            del st.session_state[key]


_init_state()

# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🔬 AutoDrift")
    st.markdown("*Adaptive Concept Drift Monitor*")
    st.markdown("---")

    domain = st.selectbox("**Domain**", list(DOMAIN_CONFIG.keys()), key="domain_sel")
    cfg = DOMAIN_CONFIG[domain]

    # Reset on domain change
    if st.session_state.last_domain is not None and st.session_state.last_domain != domain:
        _reset_state()
        st.cache_resource.clear()  # Clear all cached models/detectors
        st.session_state.last_domain = domain
        st.rerun()
    st.session_state.last_domain = domain

    st.markdown("**Active Detectors**")
    det_sel = {}
    for name in DETECTOR_COLORS:
        det_sel[name] = st.checkbox(name, value=True, key=f"det_{name}")

    speed = st.slider("Stream Speed (ms/sample)", 1, 100, 10, key="speed")

    st.markdown("---")
    col_a, col_b = st.columns(2)
    start_btn = col_a.button("▶ Start", use_container_width=True)
    reset_btn = col_b.button("⟳ Reset", use_container_width=True)

    st.markdown("---")
    st.markdown("""
    **Legend**
    - 🔴 OASW drift
    - 🟠 ADWIN drift
    - 🟢 KSWIN (DDM) drift
    - ↩️ Rollback event
    """)

if start_btn:
    st.session_state.running = True
if reset_btn:
    _reset_state()
    st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# Resource loading
# ═══════════════════════════════════════════════════════════════════════════════


@st.cache_resource(show_spinner="Loading model & data …")
def load_resources(domain_key):
    c = DOMAIN_CONFIG[domain_key]
    stream_path = c["stream_csv"]
    model_path = c["model_pkl"]

    if os.path.exists(stream_path) and os.path.exists(model_path):
        df = pd.read_csv(stream_path)
        model = joblib.load(model_path)
        return df, model
    return None, None


@st.cache_resource(show_spinner="Initialising detectors …")
def load_detectors(_domain_key):
    return {
        "OASW":        OASWDetector(),
        "ADWIN":       ADWINDetector(),
        "KSWIN (DDM)": DDMDetector(),
    }


X_stream_df, model = load_resources(domain)
detectors_live = load_detectors(domain)

# ═══════════════════════════════════════════════════════════════════════════════
# Header
# ═══════════════════════════════════════════════════════════════════════════════
icon = cfg["icon"]
st.markdown(f"# {icon} AutoDrift: Adaptive Concept Drift Monitor")
st.markdown(f"**Domain:** {domain}")
st.markdown("---")

# ═══════════════════════════════════════════════════════════════════════════════
# Tabs
# ═══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "📡 Live Monitor",
    "📊 Detector Comparison",
    "🗂️ Model Versions",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Live Monitor
# ═══════════════════════════════════════════════════════════════════════════════
with tab1:
    if X_stream_df is None or model is None:
        st.error(f"""
        ### ⚠️ Data Not Ready for {domain}

        Required artifacts not found. Please generate them first:

        ```bash
        python rebuild_artifacts.py
        ```

        Or run the pipeline notebooks in order (1 → 5).

        *Expected: `{cfg['stream_csv']}` and `{cfg['model_pkl']}`*
        """)
    else:
        # ── Metric cards ──────────────────────────────────────────────────
        m_cols = st.columns(6)
        m_sample    = m_cols[0].empty()
        m_acc       = m_cols[1].empty()
        m_drift_tot = m_cols[2].empty()
        m_retrains  = m_cols[3].empty()
        m_rollbacks = m_cols[4].empty()
        m_progress  = m_cols[5].empty()

        # ── Prediction badge ──────────────────────────────────────────────
        pred_ph = st.empty()
        # ── Accuracy chart ────────────────────────────────────────────────
        chart_ph = st.empty()
        # ── Drift event log ───────────────────────────────────────────────
        st.markdown("#### 📋 Drift Event Log")
        log_ph = st.empty()

        # ── Streaming loop ────────────────────────────────────────────────
        if st.session_state.running:
            label_col = "Label" if "Label" in X_stream_df.columns else X_stream_df.columns[-1]
            feature_cols = [c for c in X_stream_df.columns if c != label_col]
            n = len(X_stream_df)

            # Set up retrainer / versioner if not already done
            if "retrainer" not in st.session_state:
                st.session_state.retrainer = AdaptiveRetrainer(model)
                st.session_state.versioner = Versioner(save_dir=cfg["versions_dir"])

            retrainer = st.session_state.retrainer
            versioner = st.session_state.versioner

            i = st.session_state.i
            correct = st.session_state.correct
            last_retrain_at = -200  # allow immediate retrain at start

            try:
                while i < n and st.session_state.running:
                    row = X_stream_df.iloc[i]
                    x = row[feature_cols].values.astype(np.float32).reshape(1, -1)
                    y_true = int(row[label_col])

                    y_pred = int(retrainer.model.predict(x)[0])
                    error = float(y_pred != y_true)

                    correct += 1 - int(error)
                    acc = correct / (i + 1)

                    st.session_state.accuracy_log.append(acc)
                    st.session_state.predictions.append(y_pred)
                    st.session_state.true_labels.append(y_true)

                    # Buffer sample for future retraining
                    retrainer.add_sample(row[feature_cols].values.astype(np.float32), y_true)

                    # ── Update all enabled detectors ──────────────────────
                    drift_fired = False
                    triggering_detector = None

                    for det_name, det_obj in detectors_live.items():
                        if not det_sel.get(det_name, False):
                            continue
                        det_obj.update(error)

                        if det_obj.is_warning():
                            st.session_state.warning_events[det_name].append(i)

                        if det_obj.is_drift():
                            st.session_state.drift_events[det_name].append(i)
                            st.session_state.drift_log.append({
                                "Sample": i,
                                "Detector": det_name,
                                "Accuracy": f"{acc:.4f}",
                            })
                            if not drift_fired:
                                drift_fired = True
                                triggering_detector = det_name

                    # ── Retrain if drift detected (with cooldown) ─────────
                    if drift_fired and (i - last_retrain_at) >= 200:
                        accepted, new_acc = retrainer.retrain(
                            versioner=versioner,
                            drift_point=i,
                            detector_name=triggering_detector,
                            domain=domain,
                        )
                        st.session_state.retrain_events.append({
                            "sample": i,
                            "detector": triggering_detector,
                            "accepted": accepted,
                            "accuracy": round(new_acc, 4),
                        })
                        if not accepted:
                            st.session_state.rollback_events.append(i)

                        # Reset all detectors after retrain
                        for det_obj in detectors_live.values():
                            det_obj.reset()
                        last_retrain_at = i

                    # ── Update display ────────────────────────────────────
                    label_map = cfg["label_map"]
                    label_str = label_map.get(y_pred, str(y_pred))
                    badge_cls = "badge-attack" if y_pred == 1 else "badge-normal"

                    if i % 10 == 0:
                        total_drifts = sum(
                            len(v) for v in st.session_state.drift_events.values()
                        )
                        m_sample.metric("Sample #", f"{i:,}")
                        m_acc.metric("Running Accuracy", f"{acc:.2%}")
                        m_drift_tot.metric("Total Drifts", total_drifts)
                        m_retrains.metric("Retrains", len(st.session_state.retrain_events))
                        m_rollbacks.metric("Rollbacks", len(st.session_state.rollback_events))
                        m_progress.metric("Progress", f"{100 * i // n}%")

                        pred_ph.markdown(
                            f"#### Prediction — Sample **{i:,}**:  "
                            f"<span class='{badge_cls}'>{label_str}</span>"
                            + (" &nbsp;&nbsp;🚨 **DRIFT DETECTED**" if drift_fired else ""),
                            unsafe_allow_html=True,
                        )

                    if i % 50 == 0:
                        fig, ax = plt.subplots(figsize=(12, 3.5))
                        fig.patch.set_facecolor("#0d1b2a")
                        ax.set_facecolor("#0d1b2a")
                        acc_arr = np.array(st.session_state.accuracy_log)
                        ax.plot(acc_arr, color="#60efff", lw=1.4, label="Running Accuracy")

                        for det_name, color in DETECTOR_COLORS.items():
                            if not det_sel.get(det_name, False):
                                continue
                            for dp in st.session_state.drift_events.get(det_name, []):
                                ax.axvline(dp, color=color, alpha=0.5, lw=0.9, ls="--")

                        ax.set_ylim(0.4, 1.05)
                        ax.set_xlabel("Sample", color="#94a3b8")
                        ax.set_ylabel("Accuracy", color="#94a3b8")
                        ax.tick_params(colors="#94a3b8")
                        for sp in ax.spines.values():
                            sp.set_color("#2d3748")
                        ax.legend(fontsize=9, facecolor="#1a202c", labelcolor="#e2e8f0")
                        chart_ph.pyplot(fig, use_container_width=True)
                        plt.close(fig)

                    if st.session_state.drift_log:
                        log_ph.dataframe(
                            pd.DataFrame(st.session_state.drift_log[-30:]).iloc[::-1],
                            use_container_width=True,
                            hide_index=True,
                        )

                    i += 1
                    st.session_state.i = i
                    st.session_state.correct = correct
                    time.sleep(speed / 1000.0)

                    if i >= n:
                        st.session_state.running = False
                        st.success(
                            f"✅ Stream complete. Final accuracy: "
                            f"{st.session_state.accuracy_log[-1]:.2%}"
                        )

            except Exception as e:
                st.error(f"⚠️ Streaming error: {e}")
                st.session_state.running = False

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Detector Comparison
# ═══════════════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown("### Detector Performance Comparison")

    if not st.session_state.accuracy_log:
        st.info("Run the Live Monitor stream first to populate comparison data.")
    else:
        acc_log = st.session_state.accuracy_log
        n_total = len(acc_log)

        # ── DSS Table ─────────────────────────────────────────────────────
        cmp_data = {}
        for det_name in DETECTOR_COLORS:
            if not det_sel.get(det_name, False):
                continue
            dps = st.session_state.drift_events.get(det_name, [])
            cmp_data[det_name] = {
                "drift_points":    dps,
                "final_accuracy":  acc_log[-1],
                "n_retrains":      len(st.session_state.retrain_events),
                "total_instances": n_total,
            }

        if cmp_data:
            cmp_df = detector_comparison_table(cmp_data)
            st.dataframe(
                cmp_df.style.format({"DSS": "{:.6f}", "Final Accuracy": "{:.4f}"}),
                use_container_width=True,
            )

        # ── Per-detector accuracy trajectories ────────────────────────────
        st.markdown("### Per-Detector Accuracy Trajectories")
        active_dets = [d for d in DETECTOR_COLORS if det_sel.get(d, False)]
        if active_dets:
            fig, axes = plt.subplots(
                len(active_dets), 1,
                figsize=(12, 3 * len(active_dets)),
                sharex=True,
            )
            if len(active_dets) == 1:
                axes = [axes]
            fig.patch.set_facecolor("#0d1b2a")

            for ax, det_name in zip(axes, active_dets):
                ax.set_facecolor("#0d1b2a")
                ax.plot(acc_log, color="#60efff", lw=1.2, alpha=0.7)
                color = DETECTOR_COLORS[det_name]
                for dp in st.session_state.drift_events.get(det_name, []):
                    ax.axvline(dp, color=color, lw=1.0, ls="--", alpha=0.7)
                ax.set_ylabel(det_name, color="#e2e8f0", fontsize=10)
                ax.tick_params(colors="#94a3b8")
                for sp in ax.spines.values():
                    sp.set_color("#2d3748")
                ax.set_ylim(0.4, 1.05)

            axes[-1].set_xlabel("Sample Index", color="#94a3b8")
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        # ── Drift event count bar chart ───────────────────────────────────
        st.markdown("### Drift Event Counts")
        counts = {
            d: len(st.session_state.drift_events.get(d, []))
            for d in active_dets
        }
        if any(v > 0 for v in counts.values()):
            fig2, ax2 = plt.subplots(figsize=(8, 3))
            fig2.patch.set_facecolor("#0d1b2a")
            ax2.set_facecolor("#0d1b2a")
            bars = ax2.bar(
                list(counts.keys()),
                list(counts.values()),
                color=[DETECTOR_COLORS[d] for d in counts],
                edgecolor="white",
                lw=0.5,
            )
            ax2.bar_label(bars, padding=3, color="#e2e8f0")
            ax2.tick_params(colors="#94a3b8")
            for sp in ax2.spines.values():
                sp.set_color("#2d3748")
            ax2.set_ylabel("# Drift Events", color="#94a3b8")
            plt.tight_layout()
            st.pyplot(fig2, use_container_width=True)
            plt.close(fig2)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Model Versions
# ═══════════════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Model Version Timeline")
    versions_dir = cfg.get("versions_dir", "model_versions")
    manifest_path = os.path.join(versions_dir, "versions.json")

    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            versions = json.load(f)

        if versions:
            vh_df = pd.DataFrame(versions)
            display_cols = [
                c for c in
                ["version", "timestamp", "accuracy", "drift_point", "detector", "domain", "rollback"]
                if c in vh_df.columns
            ]
            st.dataframe(
                vh_df[display_cols].style.apply(
                    lambda row: [
                        "background: rgba(230,57,70,0.2)" if row.get("rollback") else ""
                        for _ in row
                    ],
                    axis=1,
                ),
                use_container_width=True,
            )

            # ── Version accuracy bar chart ────────────────────────────────
            st.markdown("### Checkpoint Accuracy")
            fig3, ax3 = plt.subplots(figsize=(max(8, len(vh_df) * 0.8), 4))
            fig3.patch.set_facecolor("#0d1b2a")
            ax3.set_facecolor("#0d1b2a")
            rollback_flags = vh_df.get("rollback", pd.Series([False] * len(vh_df)))
            bar_colors = ["#e63946" if r else "#0d6efd" for r in rollback_flags]
            bars = ax3.bar(
                vh_df["version"], vh_df["accuracy"],
                color=bar_colors, edgecolor="white", lw=0.5,
            )
            ax3.bar_label(bars, fmt="%.3f", padding=3, color="#e2e8f0", fontsize=9)
            ax3.set_xlabel("Model Version", color="#94a3b8")
            ax3.set_ylabel("Accuracy at Save", color="#94a3b8")
            ax3.set_title(
                "Model Checkpoint Accuracy (Red = Rollback Triggered)",
                color="#e2e8f0", fontsize=11,
            )
            ax3.tick_params(colors="#94a3b8")
            for sp in ax3.spines.values():
                sp.set_color("#2d3748")
            ax3.set_ylim(0, 1.1)
            plt.tight_layout()
            st.pyplot(fig3, use_container_width=True)
            plt.close(fig3)

            # ── Drift point timeline ──────────────────────────────────────
            if "drift_point" in vh_df.columns:
                st.markdown("### Drift Events Along Stream")
                fig4, ax4 = plt.subplots(figsize=(12, 2))
                fig4.patch.set_facecolor("#0d1b2a")
                ax4.set_facecolor("#0d1b2a")
                for _, row in vh_df.iterrows():
                    color = "#e63946" if row.get("rollback") else "#0d6efd"
                    ax4.axvline(row["drift_point"], color=color, lw=1.5, alpha=0.8)
                    ax4.text(
                        row["drift_point"], 0.5, f'v{row["version"]}',
                        rotation=90, color=color, fontsize=7, va="center",
                    )
                ax4.set_yticks([])
                ax4.set_xlabel("Stream Sample Index", color="#94a3b8")
                ax4.tick_params(colors="#94a3b8")
                for sp in ax4.spines.values():
                    sp.set_color("#2d3748")
                plt.tight_layout()
                st.pyplot(fig4, use_container_width=True)
                plt.close(fig4)
        else:
            st.info("No model versions saved yet. Run the pipeline first.")
    else:
        st.info(
            f"No version manifest found at `{manifest_path}`. "
            f"Run the pipeline notebooks or start a live stream to generate checkpoints."
        )

    # ── Live session retrain log ──────────────────────────────────────────
    if st.session_state.retrain_events:
        st.markdown("### Live Session Retrain Log")
        st.dataframe(
            pd.DataFrame(st.session_state.retrain_events),
            use_container_width=True,
            hide_index=True,
        )
