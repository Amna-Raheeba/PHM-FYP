import streamlit as st
from utils.load_data import load_all_data
import pandas as pd
import plotly.graph_objects as go
# extra imports for image
import pathlib
import os                           # <-- add this line
SCRIPT_DIR = pathlib.Path(__file__).parent.absolute()
# enf here
data = load_all_data()
st.set_page_config(
    page_title="PHM Dashboard",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
    
)
st.markdown("""
<style>
            /* Hide Streamlit header & deploy button */
header[data-testid="stHeader"] {
    display: none;
}

/* Hide Streamlit footer */
footer[data-testid="stFooter"] {
    display: none;
}

/* Main Background */
.stApp {
    background-color: #0B1120;
    color: white;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #111827, #0F172A);
    border-right: 1px solid #1F2937;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: white !important;
}

/* Main Title */
.main-title {
    font-size: 42px;
    font-weight: 800;
    color: #F8FAFC;
    margin-bottom: 10px;
}

/* Subtitle */
.subtitle {
    font-size: 18px;
    color: #94A3B8;
    margin-bottom: 30px;
}

/* Cards */
.metric-card {
    background: rgba(30, 41, 59, 0.85);
    padding: 25px;
    border-radius: 20px;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0px 4px 20px rgba(0,0,0,0.25);
    text-align: center;
    transition: 0.3s;
}

.metric-card:hover {
    transform: translateY(-5px);
}

/* Card Title */
.metric-title {
    font-size: 18px;
    color: #CBD5E1;
}

/* Card Value */
.metric-value {
    font-size: 30px;
    font-weight: bold;
    color: #38BDF8;
}

/* Section Header */
.section-header {
    font-size: 28px;
    font-weight: 700;
    margin-top: 30px;
    margin-bottom: 20px;
    color: #F8FAFC;
}

/* Feature Box */
.feature-box {
    background: rgba(15, 23, 42, 0.9);
    padding: 20px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.06);
    margin-bottom: 15px;
}

/* Footer */
.footer {
    text-align: center;
    color: #64748B;
    margin-top: 40px;
    font-size: 14px;
}
# add background here start 
/* ---- Network / grid background (blueprint style) ---- */
.stApp {
    background-color: #0B1120;   /* fallback solid */
    background-image:
        linear-gradient(rgba(56,189,248,0.05) 1px, transparent 1px),
        linear-gradient(90deg, rgba(56,189,248,0.05) 1px, transparent 1px);
    background-size: 40px 40px;                /* spacing of grid lines */
    background-position: 0 0;
}

/* ---- Scattered drifting dots (smaller & bright) ---- */
.stApp::before {
    content: "";
    position: fixed;
    top: 0;
    left: 0;
    width: 100%;
    height: 100%;
    pointer-events: none;
    z-index: 1;
    opacity: 0.9;
    background-image:
        radial-gradient(circle at 12% 23%, rgba(56,189,248,0.7) 1.5px, transparent 1.5px),
        radial-gradient(circle at 78% 8%,  rgba(148,163,184,0.6) 2px, transparent 2px),
        radial-gradient(circle at 45% 82%, rgba(56,189,248,0.55) 1.5px, transparent 1.5px),
        radial-gradient(circle at 93% 45%, rgba(148,163,184,0.5) 1px, transparent 1px),
        radial-gradient(circle at 5%  70%, rgba(56,189,248,0.65) 2px, transparent 2px),
        radial-gradient(circle at 67% 33%, rgba(148,163,184,0.55) 1.5px, transparent 1.5px),
        radial-gradient(circle at 25% 50%, rgba(56,189,248,0.4) 1px, transparent 1px),
        radial-gradient(circle at 80% 85%, rgba(148,163,184,0.35) 1px, transparent 1px);
    background-size: 200px 200px;
    animation: driftDots 12s ease-in-out infinite;
}

@keyframes driftDots {
    0%   { transform: translate(0, 0) rotate(0deg); }
    25%  { transform: translate(-20px, 25px) rotate(2deg); }
    50%  { transform: translate(25px, -15px) rotate(-2deg); }
    75%  { transform: translate(-15px, -30px) rotate(1deg); }
    100% { transform: translate(0, 0) rotate(0deg); }
}
   # end here
</style>
""", unsafe_allow_html=True)

st.sidebar.title(" PHM Navigation")

page = st.sidebar.radio(
    "Select Dashboard Page",
    [
        " Home",
        " Real-time Monitoring",
        " Counterfactual Explanations",
        " Failure Imagination",
        " Model Comparison",
        " AI Assistant"
    ]
)

st.sidebar.markdown("---")
st.sidebar.info(
    "Predictive Health Management System\n\n"
    "turbofan engine prognostics"
)
if page == " Home":

    st.markdown(
        '<div class="main-title"> Predictive Health Management Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Data‑driven predictive maintenance using Random Forest, LSTM, and counterfactual explanations.'
        '</div>',
        unsafe_allow_html=True
    )
  
      
    st.markdown("""
    <div style="
        background: rgba(30, 41, 59, 0.7);
        padding: 18px 25px;
        border-radius: 16px;
        border: 1px solid rgba(255,255,255,0.06);
        margin-bottom: 30px;
        font-size: 16px;
        color: #CBD5E1;
        line-height: 1.6;
    ">
    <strong> Dataset & Methodology</strong><br>
    • Utilizes the NASA CMAPSS FD001 turbofan engine degradation dataset as a benchmark for predictive maintenance and infrastructure health monitoring.
    <br>
    • Integrates Random Forest and LSTM models with SMOTE-based class balancing and DiCE counterfactual explanations to enable accurate and explainable predictive maintenance analytics.
    </div>
    """, unsafe_allow_html=True)

        # Engine diagram banner
    engine_img_path = os.path.join(SCRIPT_DIR, "dashboard_images", "engine.png")
    if os.path.exists(engine_img_path):
        st.image(engine_img_path, use_column_width=True, caption="Turbofan Engine Diagnostic Overlay")
    else:
        st.info("Engine diagram image not found.")
   
    st.markdown(
        '<div class="section-header"> Dashboard Features</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("""
        <div class="feature-box">
        <h4> Real-time Monitoring</h4>
       Provide continuous monitoring of Remaining Useful Life (RUL), failure probability, and multivariate sensor degradation patterns through data-driven prognostic analytics.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-box">
        <h4> Counterfactual Explanations</h4>
        Employ counterfactual explainability techniques to generate interpretable maintenance recommendations and identify minimal feature-level changes required to improve system health predictions.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-box">
        <h4> Failure Imagination</h4>
        Assess failure classification performance using confusion matrix analysis, ROC characteristics, precision-recall evaluation, and SMOTE-based class imbalance mitigation.
        </div>
        """, unsafe_allow_html=True)

    with col2:

        st.markdown("""
        <div class="feature-box">
        <h4> Model Comparison</h4>
       Perform comparative evaluation of Random Forest and LSTM models using standard regression metrics including RMSE, MAE, and coefficient of determination (R²).
        </div>
        """, unsafe_allow_html=True)
        st.markdown("""
        <div class="feature-box">
        <h4> AI Assistant</h4>
        Integrate a Gemini-powered natural language assistant to support intelligent querying, predictive maintenance interpretation, and decision assistance.
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="feature-box">
        <h4> Predictive Maintenance</h4>
        Facilitate proactive maintenance strategies by detecting degradation trends and predicting potential system failures using explainable machine learning methodologies.
        </div>
        """, unsafe_allow_html=True)

    # ==========================================
    # FOOTER
    # ==========================================
    st.markdown("""
    <div class="footer">
        Developed for turbofan engine prognostics using machine learning and explainable AI.
    </div>
    """, unsafe_allow_html=True)

elif page == " Real-time Monitoring":

    

    from utils.load_data import load_all_data   # keep only if you need fresh load? Actually you already have data. Better to use the already loaded data.

    # Use the already loaded data (no need to reload)
    # data is already loaded at the top of app.py
    rf_rul = data["rf_rul"]
    rf_failure = data["rf_failure"]
    lstm_rul = data["lstm_rul"]
    lstm_failure = data["lstm_failure"]
    test_data = data["test_data"]

    # PAGE TITLE
    st.markdown(
        '<div class="main-title">Real-time Engine Monitoring</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Monitor Remaining Useful Life (RUL), failure probability, '
        'and engine sensor behaviour in real time.'
        '</div>',
        unsafe_allow_html=True
    )

 
    model_choice = st.radio(
        "Select Prediction Model",
        ["Random Forest", "LSTM"],
        horizontal=True
    )

    engine_ids = sorted(test_data["Unit_ID"].unique())
    selected_engine = st.selectbox("Select Engine ID", engine_ids)
    engine_data = test_data[test_data["Unit_ID"] == selected_engine].sort_values("Cycle")

    max_cycle = int(engine_data["Cycle"].max())
    selected_cycle = st.slider("Select Cycle", min_value=1, max_value=max_cycle, value=max_cycle)

    current_row = engine_data[engine_data["Cycle"] == selected_cycle]

    # LOAD MODEL DATA
    if model_choice == "Random Forest":
        rul_data = rf_rul[(rf_rul["Unit_ID"] == selected_engine) & (rf_rul["Cycle"] == selected_cycle)]
        failure_data = rf_failure[(rf_failure["Unit_ID"] == selected_engine) & (rf_failure["Cycle"] == selected_cycle)]
        rul_trend = rf_rul[rf_rul["Unit_ID"] == selected_engine].sort_values("Cycle")
        failure_trend = rf_failure[rf_failure["Unit_ID"] == selected_engine].sort_values("Cycle")
        predicted_rul = float(rul_data["RUL_predicted_RF"].values[0])
        failure_prob = float(failure_data["failure_prob_RF"].values[0])
    else:
        rul_data = lstm_rul[(lstm_rul["Unit_ID"] == selected_engine) & (lstm_rul["Cycle"] == selected_cycle)]
        failure_data = lstm_failure[(lstm_failure["Unit_ID"] == selected_engine) & (lstm_failure["Cycle"] == selected_cycle)]
        rul_trend = lstm_rul[lstm_rul["Unit_ID"] == selected_engine].sort_values("Cycle")
        failure_trend = lstm_failure[lstm_failure["Unit_ID"] == selected_engine].sort_values("Cycle")
        predicted_rul = float(rul_data["RUL_predicted_LSTM"].values[0])
        failure_prob = float(failure_data["failure_prob_LSTM"].values[0])

    # TRUE RUL
    true_rul = float(current_row["RUL"].values[0])

    # METRIC CARDS
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Predicted RUL</div>
            <div class="metric-value">{predicted_rul:.2f}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Failure Probability</div>
            <div class="metric-value">{failure_prob*100:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">True RUL</div>
            <div class="metric-value">{true_rul:.2f}</div>
        </div>
        """, unsafe_allow_html=True)

    # FAILURE PROGRESS BAR
    st.markdown("### Failure Risk Level")
    st.progress(min(float(failure_prob), 1.0))

    # SENSOR TREND CHART
    st.markdown("---")
    st.markdown('<div class="section-header">Sensor Trends</div>', unsafe_allow_html=True)
    sensor_data = engine_data.tail(50)
    fig_sensor = go.Figure()
    fig_sensor.add_trace(go.Scatter(x=sensor_data["Cycle"], y=sensor_data["S_3"], mode="lines", name="S_3"))
    fig_sensor.add_trace(go.Scatter(x=sensor_data["Cycle"], y=sensor_data["S_7"], mode="lines", name="S_7"))
    fig_sensor.add_trace(go.Scatter(x=sensor_data["Cycle"], y=sensor_data["S_11"], mode="lines", name="S_11"))
    fig_sensor.update_layout(template="plotly_dark", height=500, title="Key Sensor Behaviour (Last 50 Cycles)",
                             xaxis_title="Cycle", yaxis_title="Sensor Value", legend_title="Sensors")
    st.plotly_chart(fig_sensor, use_container_width=True)

    # RUL PREDICTION VS TRUE
    st.markdown("---")
    st.markdown('<div class="section-header">RUL Prediction vs True RUL</div>', unsafe_allow_html=True)
    fig_rul = go.Figure()
    fig_rul.add_trace(go.Scatter(x=engine_data["Cycle"], y=engine_data["RUL"], mode="lines", name="True RUL"))
    if model_choice == "Random Forest":
        fig_rul.add_trace(go.Scatter(x=rul_trend["Cycle"], y=rul_trend["RUL_predicted_RF"], mode="lines", name="RF Predicted RUL"))
    else:
        fig_rul.add_trace(go.Scatter(x=rul_trend["Cycle"], y=rul_trend["RUL_predicted_LSTM"], mode="lines", name="LSTM Predicted RUL"))
    fig_rul.update_layout(template="plotly_dark", height=500, title="Predicted vs True Remaining Useful Life",
                          xaxis_title="Cycle", yaxis_title="RUL")
    st.plotly_chart(fig_rul, use_container_width=True)

    # FAILURE PROBABILITY TREND
    st.markdown("---")
    st.markdown('<div class="section-header">Failure Probability Trend</div>', unsafe_allow_html=True)
    fig_failure = go.Figure()
    if model_choice == "Random Forest":
        fig_failure.add_trace(go.Scatter(x=failure_trend["Cycle"], y=failure_trend["failure_prob_RF"], mode="lines", name="Failure Probability"))
    else:
        fig_failure.add_trace(go.Scatter(x=failure_trend["Cycle"], y=failure_trend["failure_prob_LSTM"], mode="lines", name="Failure Probability"))
    fig_failure.update_layout(template="plotly_dark", height=450, title="Failure Probability Across Cycles",
                              xaxis_title="Cycle", yaxis_title="Failure Probability")
    st.plotly_chart(fig_failure, use_container_width=True)

# PAGE 2 — COUNTERFACTUAL EXPLANATIONS
elif page == " Counterfactual Explanations":

    from PIL import Image
    import os
    import pandas as pd
    import plotly.graph_objects as go
    import pathlib

    SCRIPT_DIR = pathlib.Path(__file__).parent.absolute()

    st.markdown('<div class="main-title">Counterfactual Explanations</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Explainable AI based repair recommendations and counterfactual analysis.</div>', unsafe_allow_html=True)

    # Model selection
    model_choice = st.radio("Select Model", ["Random Forest", "LSTM"], horizontal=True)

    # Load data
    if model_choice == "Random Forest":
        cf_data = data["cf_rf"].copy()
    else:
        cf_data = data["cf_lstm"].copy()

    # Engine selection
    available_engines = sorted(cf_data["engine_id"].unique())
    selected_engine = st.selectbox("Select Engine ID", available_engines)
    engine_cf = cf_data[cf_data["engine_id"] == selected_engine]

    # CF ID selection
    available_cf_ids = sorted(engine_cf["cf_id"].unique())
    selected_cf_id = st.selectbox("Select Counterfactual ID", available_cf_ids)
    selected_cf = engine_cf[engine_cf["cf_id"] == selected_cf_id].iloc[0]
    
    st.markdown("---")

    # Left column: repair action, right column: metrics
    left_col, right_col = st.columns([1, 1])

    with left_col:
        st.markdown('<div class="section-header">Repair Recommendation</div>', unsafe_allow_html=True)
        repair_action = selected_cf.get("repair_actions", "No repair action available")
        st.markdown(f"""
        <div class="feature-box">
        <h4>Suggested Maintenance Action</h4>
        <p style="font-size:18px; line-height:1.7;">{repair_action}</p>
        </div>
        """, unsafe_allow_html=True)
        if model_choice == "Random Forest":
            changed_features = selected_cf.get("changed_features", "N/A")
            st.markdown(f"""
            <div class="feature-box">
            <h4>Changed Features</h4>
            <p style="font-size:16px;">{changed_features}</p>
            </div>
            """, unsafe_allow_html=True)

        if model_choice == "LSTM":
            changed_features = selected_cf.get("changed_features", "N/A")
            st.markdown(f"""
            <div class="feature-box">
            <h4>Changed Features</h4>
            <p>{changed_features}</p>
            </div>
            """, unsafe_allow_html=True)

    with right_col:
        st.markdown('<div class="section-header">Counterfactual Metrics</div>', unsafe_allow_html=True)
        metric_col1, metric_col2, metric_col3 = st.columns(3)

        with metric_col1:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Validity</div>
                <div class="metric-value">{selected_cf['validity']}</div>
            </div>
            """, unsafe_allow_html=True)

        with metric_col2:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Proximity</div>
                <div class="metric-value">{round(selected_cf['proximity'], 3)}</div>
            </div>
            """, unsafe_allow_html=True)

        with metric_col3:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-title">Sparsity</div>
                <div class="metric-value">{selected_cf['sparsity']}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

        # Before vs After Analysis
    st.markdown('<div class="section-header">Before vs After Analysis</div>', unsafe_allow_html=True)

    

    if model_choice == "Random Forest":
        cf_raw = data.get("cf_raw", pd.DataFrame())
        test_data_full = data.get("test_data", pd.DataFrame())

        if (not cf_raw.empty and "original_index" in cf_raw.columns 
            and not test_data_full.empty):

            # Get the CF row using cf_id as the direct row index in cf_raw
            cf_idx = int(selected_cf["cf_id"])
            if cf_idx < len(cf_raw):
                cf_row = cf_raw.iloc[cf_idx]
            else:
                cf_row = None

            # Get the original row from test_data using original_index stored in cf_row
            if cf_row is not None:
                orig_idx = int(cf_row["original_index"])
                if orig_idx < len(test_data_full):
                    original_row = test_data_full.iloc[orig_idx]
                else:
                    original_row = None
            else:
                original_row = None

            if cf_row is not None and original_row is not None:
                sensors = [col for col in cf_row.index if col.startswith("S_")]
                before_vals = [original_row[s] for s in sensors]
                after_vals = [cf_row[s] for s in sensors]

                fig_ba = go.Figure()
                fig_ba.add_trace(go.Bar(x=sensors, y=before_vals, name="Before", marker_color="#94A3B8"))
                fig_ba.add_trace(go.Bar(x=sensors, y=after_vals, name="After", marker_color="#38BDF8"))
                fig_ba.update_layout(title="Sensor Values: Before vs After Counterfactual",
                                     barmode="group", template="plotly_dark", height=500,
                                     xaxis_title="Sensor", yaxis_title="Scaled Sensor Value")
                st.plotly_chart(fig_ba, use_container_width=True)
            else:
                # Fallback to static image
                image_path = os.path.join(SCRIPT_DIR, "dashboard_images", "before_after_3861_102.png")
                if os.path.exists(image_path):
                    st.image(Image.open(image_path), use_column_width=True)
                else:
                    st.warning("No before‑after data available for this counterfactual.")
        else:
            # Fallback to static image
            image_path = os.path.join(SCRIPT_DIR, "dashboard_images", "before_after_3861_102.png")
            if os.path.exists(image_path):
                st.image(Image.open(image_path), use_column_width=True)
            else:
                st.warning("No before‑after data available.")
    else:  # LSTM – full sensor-level before vs after
        lstm_cf_raw = data.get("lstm_cf_raw", pd.DataFrame())
        test_data_full = data.get("test_data", pd.DataFrame())

        if not lstm_cf_raw.empty and not test_data_full.empty:
            cf_id = int(selected_cf["cf_id"])
            engine_id = int(selected_cf["engine_id"])
            cycle = int(selected_cf["cycle"])            # we need the cycle of the selected CF

            # Get the original sensor values from the test set for that engine & cycle
            orig_row = test_data_full[
                (test_data_full["Unit_ID"] == engine_id) &
                (test_data_full["Cycle"] == cycle)
            ]
            if orig_row.empty:
                st.warning("Original test data row not found for this engine/cycle.")
            else:
                orig_row = orig_row.iloc[0]

                # Map engine_id -> engine_position (sequential index)
                sorted_engines = sorted(cf_data["engine_id"].unique())
                engine_position = sorted_engines.index(engine_id) + 1
                cf_number = cf_id + 1

                cf_raw_row = lstm_cf_raw[
                    (lstm_cf_raw["cf_number"] == cf_number) &
                    (lstm_cf_raw["engine_position"] == engine_position)
                ]

                # Full sensor list (all 17)
                all_sensors = [f"S_{i}" for i in range(1, 18)]

                # Build before vector from test data
                before_vals = [float(orig_row[s]) for s in all_sensors]

                # Start with same values for after, then overwrite where we have CF data
                after_vals = before_vals.copy()

                if not cf_raw_row.empty:
                    cf_raw_row = cf_raw_row.iloc[0]
                    for s in all_sensors:
                        sensor_num = s.replace("S_", "")
                        orig_col = f"orig_s_{sensor_num}"
                        cf_col = f"cf_s_{sensor_num}"
                        if orig_col in cf_raw_row.index and cf_col in cf_raw_row.index:
                            after_vals[all_sensors.index(s)] = float(cf_raw_row[cf_col])
                # else: raw row not found -> after stays same as before (unchanged)

                fig_ba = go.Figure()
                fig_ba.add_trace(go.Bar(
                    x=all_sensors, y=before_vals,
                    name="Before", marker_color="#94A3B8"
                ))
                fig_ba.add_trace(go.Bar(
                    x=all_sensors, y=after_vals,
                    name="After", marker_color="#38BDF8"
                ))
                fig_ba.update_layout(
                    title="Sensor Values: Before vs After Counterfactual (LSTM)",
                    barmode="group", template="plotly_dark", height=500,
                    xaxis_title="Sensor", yaxis_title="Scaled Sensor Value"
                )
                st.plotly_chart(fig_ba, use_container_width=True)
        else:
            st.warning("LSTM raw counterfactual data or test data not loaded.")
    # Feature Change Frequency (dynamic)
    st.markdown('<div class="section-header">Counterfactual Visualisations</div>', unsafe_allow_html=True)

    col_freq, col_scatter = st.columns(2)

    with col_freq:
            st.markdown("### Feature Change Frequency")
            if model_choice == "Random Forest":
                cf_raw = data.get("cf_raw", pd.DataFrame())
                if not cf_raw.empty and "original_index" in cf_raw.columns and "engine_id" in cf_raw.columns:
                    # For each sample (original_index, engine_id), identify changed sensors
                    changed_list = []
                    for (sample, eng), grp in cf_raw.groupby(["original_index", "engine_id"]):
                        if len(grp) > 1:
                            orig = grp.iloc[0]
                            for idx in range(1, len(grp)):
                                cf = grp.iloc[idx]
                                for col in [c for c in cf_raw.columns if c.startswith("S_")]:
                                    if abs(orig[col] - cf[col]) > 0.001:   # small tolerance
                                        changed_list.append(col)
                    if changed_list:
                        change_counts = pd.Series(changed_list).value_counts()
                        fig_freq = go.Figure()
                        fig_freq.add_trace(go.Bar(
                            x=change_counts.values,
                            y=change_counts.index,
                            orientation='h',
                            marker_color='#38BDF8'
                        ))
                        fig_freq.update_layout(
                            xaxis_title="Count",
                            yaxis_title="Sensor",
                            template="plotly_dark",
                            height=400,
                            title="Sensor Change Frequency Across All Counterfactuals"
                        )
                        st.plotly_chart(fig_freq, use_container_width=True)
                    else:
                        st.info("No sensor changes detected.")
                else:
                    st.info("cf_raw data not available.")
            else:  # LSTM (unchanged)
                if "changed_features" in cf_data.columns:
                    all_changes = []
                    for changes_str in cf_data["changed_features"].dropna():
                        changed = [c.strip() for c in str(changes_str).split(",")]
                        all_changes.extend(changed)
                    if all_changes:
                        change_counts = pd.Series(all_changes).value_counts()
                        fig_freq = go.Figure()
                        fig_freq.add_trace(go.Bar(x=change_counts.values, y=change_counts.index,
                                                  orientation='h', marker_color='#38BDF8'))
                        fig_freq.update_layout(xaxis_title="Count", yaxis_title="Feature",
                                               template="plotly_dark", height=400)
                        st.plotly_chart(fig_freq, use_container_width=True)
                    else:
                        st.info("No feature change data available.")
                else:
                    st.info("No changed features column in LSTM data.")
    with col_scatter:
        st.markdown("### Proximity vs Sparsity")
        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=cf_data["proximity"], y=cf_data["sparsity"],
            mode="markers", marker=dict(color="#38BDF8", size=10),
            text=cf_data["cf_id"],
            hovertemplate="CF ID: %{text}<br>Proximity: %{x:.3f}<br>Sparsity: %{y}"
        ))
        fig_scatter.update_layout(xaxis_title="Proximity", yaxis_title="Sparsity", template="plotly_dark", height=400)
        st.plotly_chart(fig_scatter, use_container_width=True)

    st.markdown("---")

    # Validity bar chart
    st.markdown('<div class="section-header">Counterfactual Validity</div>', unsafe_allow_html=True)
    validity_counts = cf_data["validity"].value_counts().sort_index()
    fig_valid = go.Figure()
    fig_valid.add_trace(go.Bar(x=validity_counts.index.astype(str), y=validity_counts.values, marker_color='#38BDF8'))
    fig_valid.update_layout(xaxis_title="Valid (1) / Invalid (0)", yaxis_title="Count", template="plotly_dark", height=400)
    st.plotly_chart(fig_valid, use_container_width=True)

# PAGE 3 — Failure Imagination

elif page == " Failure Imagination":

    import plotly.graph_objects as go
    from sklearn.metrics import (
        confusion_matrix,
        roc_curve,
        auc,
        precision_recall_curve,
        precision_score,
        recall_score,
        f1_score
    )

    # PAGE TITLE
    st.markdown(
        '<div class="main-title">Failure Imagination</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Evaluate failure classification performance using '
        'confusion matrix, ROC curve, and precision-recall analysis.'
        '</div>',
        unsafe_allow_html=True
    )

    # SMOTE Class Balancing Section
    st.markdown('<div class="section-header">Class Imbalance Handling (SMOTE)</div>',
                unsafe_allow_html=True)

    train_before = data.get("train_failure_labeled", pd.DataFrame())
    train_after  = data.get("train_smote_balanced", pd.DataFrame())

    if not train_before.empty and not train_after.empty and \
       "failure" in train_before.columns and "failure" in train_after.columns:

        before_counts = train_before["failure"].value_counts().sort_index()
        after_counts  = train_after["failure"].value_counts().sort_index()

        col_before, col_after = st.columns(2)

        with col_before:
            st.markdown("#### Before SMOTE")
            fig_before = go.Figure()
            fig_before.add_trace(go.Bar(
                x=["Normal (0)", "Failure (1)"],
                y=before_counts.values,
                marker_color="#94A3B8"
            ))
            fig_before.update_layout(
                template="plotly_dark", height=400,
                xaxis_title="Class", yaxis_title="Count"
            )
            st.plotly_chart(fig_before, use_container_width=True)

        with col_after:
            st.markdown("#### After SMOTE")
            fig_after = go.Figure()
            fig_after.add_trace(go.Bar(
                x=["Normal (0)", "Failure (1)"],
                y=after_counts.values,
                marker_color="#38BDF8"
            ))
            fig_after.update_layout(
                template="plotly_dark", height=400,
                xaxis_title="Class", yaxis_title="Count"
            )
            st.plotly_chart(fig_after, use_container_width=True)

        st.markdown("---")
    else:
        st.info("SMOTE training data not available. Please add train_failure_labeled.csv and train_smote_balanced.csv to the dashboard data folder.")

    # MODEL SELECTION
    model_choice = st.radio(
        "Select Failure Classifier",
        ["Random Forest", "LSTM"],
        horizontal=True
    )

    # LOAD DATA
    test_data = data["test_data"]

    if model_choice == "Random Forest":

        failure_data = data["rf_failure"].copy()
        metrics_data = data["rf_classifier_metrics"]

        prob_col = "failure_prob_RF"

    else:

        failure_data = data["lstm_failure"].copy()
        metrics_data = data["lstm_classifier_metrics"]

        prob_col = "failure_prob_LSTM"

    # MERGE TRUE LABELS
    merged = pd.merge(
        failure_data,
        test_data[["Unit_ID", "Cycle", "failure"]],
        on=["Unit_ID", "Cycle"],
        how="inner"
    )

    y_true = merged["failure"]
    y_prob = merged[prob_col]

    # Predicted labels using threshold 0.5
    y_pred = (y_prob >= 0.5).astype(int)

    # COMPUTE METRICS

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc_score = auc(fpr, tpr)

    precision_curve, recall_curve, _ = precision_recall_curve(
        y_true,
        y_prob
    )

  
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Precision</div>
            <div class="metric-value">{precision:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Recall</div>
            <div class="metric-value">{recall:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">F1 Score</div>
            <div class="metric-value">{f1:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">AUC</div>
            <div class="metric-value">{auc_score:.3f}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

   
    left_col, right_col = st.columns(2)

 
    with left_col:

        st.markdown(
            '<div class="section-header">Confusion Matrix</div>',
            unsafe_allow_html=True
        )

        cm = confusion_matrix(y_true, y_pred)

        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm,
                x=["Predicted 0", "Predicted 1"],
                y=["Actual 0", "Actual 1"],
                text=cm,
                texttemplate="%{text}",
                showscale=True
            )
        )

        fig_cm.update_layout(
            template="plotly_dark",
            height=450
        )

        st.plotly_chart(fig_cm, use_container_width=True)

    with right_col:

        st.markdown(
            '<div class="section-header">ROC Curve</div>',
            unsafe_allow_html=True
        )

        fig_roc = go.Figure()

        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines",
                name=f"AUC = {auc_score:.3f}"
            )
        )

        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash"),
                name="Random Classifier"
            )
        )

        fig_roc.update_layout(
            template="plotly_dark",
            height=450,
            xaxis_title="False Positive Rate",
            yaxis_title="True Positive Rate"
        )

        st.plotly_chart(fig_roc, use_container_width=True)

    st.markdown("---")

    st.markdown(
        '<div class="section-header">Precision-Recall Curve</div>',
        unsafe_allow_html=True
    )

    fig_pr = go.Figure()

    fig_pr.add_trace(
        go.Scatter(
            x=recall_curve,
            y=precision_curve,
            mode="lines",
            name="PR Curve"
        )
    )

    fig_pr.update_layout(
        template="plotly_dark",
        height=500,
        xaxis_title="Recall",
        yaxis_title="Precision"
    )

    st.plotly_chart(fig_pr, use_container_width=True)

    st.markdown("---")

  
    st.markdown(
        '<div class="section-header">Failure Class Distribution</div>',
        unsafe_allow_html=True
    )

    class_counts = y_true.value_counts().sort_index()

    fig_dist = go.Figure()

    fig_dist.add_trace(
        go.Bar(
            x=["Normal (0)", "Failure (1)"],
            y=class_counts.values
        )
    )

    fig_dist.update_layout(
        template="plotly_dark",
        height=450,
        xaxis_title="Class",
        yaxis_title="Count"
    )

    st.plotly_chart(fig_dist, use_container_width=True)


elif page == " Model Comparison":

    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    st.markdown(
        '<div class="main-title">Model Comparison</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Compare Random Forest and LSTM Remaining Useful Life prediction performance.'
        '</div>',
        unsafe_allow_html=True
    )


    rf_metrics = data["rf_rul_metrics"]
    lstm_metrics = data["lstm_regression_metrics"]

    rf_rul = data["rf_rul"]
    lstm_rul = data["lstm_rul"]
    test_data = data["test_data"]

    rf_rmse = float(rf_metrics["rmse"].iloc[0])
    rf_mae = float(rf_metrics["mae"].iloc[0])
    rf_r2 = float(rf_metrics["r2"].iloc[0])

    lstm_rmse = float(lstm_metrics["rmse"].iloc[0])
    lstm_mae = float(lstm_metrics["mae"].iloc[0])
    lstm_r2 = float(lstm_metrics["r2"].iloc[0])
    st.markdown(
        '<div class="section-header">Regression Metrics Comparison</div>',
        unsafe_allow_html=True
    )

    comparison_df = pd.DataFrame({
        "Model": ["Random Forest", "LSTM"],
        "RMSE": [round(rf_rmse, 3), round(lstm_rmse, 3)],
        "MAE": [round(rf_mae, 3), round(lstm_mae, 3)],
        "R²": [round(rf_r2, 3), round(lstm_r2, 3)]
    })

    st.dataframe(
        comparison_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-header">Performance Comparison</div>',
        unsafe_allow_html=True
    )

    fig_bar = go.Figure()

    fig_bar.add_trace(go.Bar(
        x=["RMSE", "MAE", "R²"],
        y=[rf_rmse, rf_mae, rf_r2],
        name="Random Forest"
    ))

    fig_bar.add_trace(go.Bar(
        x=["RMSE", "MAE", "R²"],
        y=[lstm_rmse, lstm_mae, lstm_r2],
        name="LSTM"
    ))

    fig_bar.update_layout(
        barmode="group",
        template="plotly_dark",
        height=500,
        xaxis_title="Metrics",
        yaxis_title="Score",
        title="Regression Performance Metrics"
    )

    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")


    last_cycles = (
        test_data.groupby("Unit_ID")["Cycle"]
        .max()
        .reset_index()
    )

    true_last = pd.merge(
        test_data,
        last_cycles,
        on=["Unit_ID", "Cycle"]
    )

    # RF last-cycle predictions
    rf_last = pd.merge(
        rf_rul,
        last_cycles,
        on=["Unit_ID", "Cycle"]
    )

    # LSTM last-cycle predictions
    lstm_last = pd.merge(
        lstm_rul,
        last_cycles,
        on=["Unit_ID", "Cycle"]
    )

    # SCATTER PLOTS
    st.markdown(
        '<div class="section-header">Predicted vs True RUL</div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    # RANDOM FOREST SCATTER
    with col1:

        fig_rf = go.Figure()

        fig_rf.add_trace(go.Scatter(
            x=true_last["RUL"],
            y=rf_last["RUL_predicted_RF"],
            mode="markers",
            name="RF Predictions"
        ))

        # Perfect prediction line
        max_rul_rf = max(true_last["RUL"].max(),
                         rf_last["RUL_predicted_RF"].max())

        fig_rf.add_trace(go.Scatter(
            x=[0, max_rul_rf],
            y=[0, max_rul_rf],
            mode="lines",
            line=dict(dash="dash"),
            name="Perfect Prediction"
        ))

        fig_rf.update_layout(
            template="plotly_dark",
            height=500,
            title="Random Forest",
            xaxis_title="True RUL",
            yaxis_title="Predicted RUL"
        )

        st.plotly_chart(fig_rf, use_container_width=True)

    # LSTM SCATTER
    with col2:

        fig_lstm = go.Figure()

        fig_lstm.add_trace(go.Scatter(
            x=true_last["RUL"],
            y=lstm_last["RUL_predicted_LSTM"],
            mode="markers",
            name="LSTM Predictions"
        ))

        max_rul_lstm = max(true_last["RUL"].max(),
                           lstm_last["RUL_predicted_LSTM"].max())

        fig_lstm.add_trace(go.Scatter(
            x=[0, max_rul_lstm],
            y=[0, max_rul_lstm],
            mode="lines",
            line=dict(dash="dash"),
            name="Perfect Prediction"
        ))

        fig_lstm.update_layout(
            template="plotly_dark",
            height=500,
            title="LSTM",
            xaxis_title="True RUL",
            yaxis_title="Predicted RUL"
        )

        st.plotly_chart(fig_lstm, use_container_width=True)


elif page == " AI Assistant":

    import os
    import google.generativeai as genai
    from dotenv import load_dotenv

   
    st.markdown(
        '<div class="main-title">AI Assistant</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Ask natural-language questions about engine health, '
        'failure risk, and predictive maintenance using AI.'
        '</div>',
        unsafe_allow_html=True
    )

  
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")

  
    if not api_key:

        st.warning(
            "Gemini API key not found.\n\n"
            "Create a .env file and add:\n"
            "GEMINI_API_KEY=your_api_key"
        )

    else:

        genai.configure(api_key=api_key)

        model = genai.GenerativeModel("gemini-2.5-flash")

        st.markdown(
            '<div class="section-header">Engine Context</div>',
            unsafe_allow_html=True
        )

        test_data = data["test_data"]
        rf_rul = data["rf_rul"]
        rf_failure = data["rf_failure"]

        engine_ids = sorted(test_data["Unit_ID"].unique())

        selected_engine = st.selectbox(
            "Select Engine ID (Optional)",
            options=["None"] + list(engine_ids)
        )

        engine_context = ""

        if selected_engine != "None":

            # Latest engine row
            engine_df = test_data[
                test_data["Unit_ID"] == selected_engine
            ].sort_values("Cycle")

            latest_cycle = int(engine_df["Cycle"].max())

            latest_row = engine_df[
                engine_df["Cycle"] == latest_cycle
            ]

            # RF prediction
            rul_row = rf_rul[
                (rf_rul["Unit_ID"] == selected_engine) &
                (rf_rul["Cycle"] == latest_cycle)
            ]

            failure_row = rf_failure[
                (rf_failure["Unit_ID"] == selected_engine) &
                (rf_failure["Cycle"] == latest_cycle)
            ]

            predicted_rul = float(
                rul_row["RUL_predicted_RF"].values[0]
            )

            failure_prob = float(
                failure_row["failure_prob_RF"].values[0]
            )

            true_rul = float(
                latest_row["RUL"].values[0]
            )

            # Metric cards
            col1, col2, col3 = st.columns(3)

            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Latest Cycle</div>
                    <div class="metric-value">{latest_cycle}</div>
                </div>
                """, unsafe_allow_html=True)

            with col2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Predicted RUL</div>
                    <div class="metric-value">{predicted_rul:.2f}</div>
                </div>
                """, unsafe_allow_html=True)

            with col3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-title">Failure Probability</div>
                    <div class="metric-value">{failure_prob*100:.2f}%</div>
                </div>
                """, unsafe_allow_html=True)

            # Context For AI Assistant
            engine_context = f"""
            Engine ID: {selected_engine}
            Current Cycle: {latest_cycle}
            Predicted Remaining Useful Life: {predicted_rul:.2f}
            Failure Probability: {failure_prob:.2%}
            True Remaining Useful Life: {true_rul:.2f}
            """

        st.markdown("---")

       
        st.markdown(
            '<div class="section-header">Ask a Question</div>',
            unsafe_allow_html=True
        )

        user_question = st.text_input(
            "Ask about engine health, maintenance, or failure prediction"
        )

        ask_button = st.button("Ask")

       
        if ask_button:

            if not user_question.strip():

                st.warning("Please enter a question.")

            else:

                with st.spinner("Generating response..."):

                    try:

                        prompt = f"""
                        You are an expert aircraft predictive maintenance assistant.

                        Use the following engine context if available:

                        {engine_context}

                        User Question:
                        {user_question}

                        Provide a clear, concise, and helpful response related to:
                        - Engine health
                        - Failure risk
                        - Remaining Useful Life (RUL)
                        - Predictive maintenance
                        - Sensor behaviour
                        - Maintenance recommendations
                        """

                        response = model.generate_content(prompt)

                        st.markdown("---")

                        st.markdown(
                            '<div class="section-header">AI Response</div>',
                            unsafe_allow_html=True
                        )

                        st.markdown(f"""
                        <div class="feature-box">
                        <p style="font-size:18px; line-height:1.8;">
                        {response.text}
                        </p>
                        </div>
                        """, unsafe_allow_html=True)

                    except Exception as e:

                        st.error(f"Error generating response: {e}")

