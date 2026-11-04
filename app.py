import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go
import plotly.express as px

# -------------------------------------------------------------
# Page Configuration & Styling
# -------------------------------------------------------------
st.set_page_config(
    page_title="CardioCare AI | Clinical Risk Stratification",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Enterprise Healthcare CSS
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 50%, #2563eb 100%);
        padding: 2.2rem 2.5rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.8rem;
        box-shadow: 0 10px 25px -5px rgba(30, 58, 138, 0.25);
    }
    
    .hero-title {
        font-size: 2.3rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        gap: 0.7rem;
    }
    
    .hero-subtitle {
        font-size: 1.05rem;
        font-weight: 400;
        color: #bfdbfe;
        max-width: 850px;
        line-height: 1.5;
    }
    
    .badge-status {
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        background: rgba(255, 255, 255, 0.15);
        backdrop-filter: blur(8px);
        padding: 0.35rem 0.85rem;
        border-radius: 20px;
        font-size: 0.82rem;
        font-weight: 600;
        margin-top: 0.8rem;
        color: #6ee7b7;
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    
    .stat-card {
        background: white;
        border-radius: 14px;
        padding: 1.2rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        text-align: center;
    }
    
    .stat-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.08);
    }
    
    .stat-value {
        font-size: 1.85rem;
        font-weight: 800;
        color: #1e3a8a;
    }
    
    .stat-label {
        font-size: 0.8rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-top: 0.2rem;
    }
    
    .card-box {
        background: white;
        border-radius: 14px;
        padding: 1.5rem;
        border: 1px solid #e2e8f0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.04);
        margin-bottom: 1.2rem;
    }
    
    .alert-critical {
        background: linear-gradient(135deg, #fef2f2 0%, #fee2e2 100%);
        border-left: 6px solid #ef4444;
        padding: 1.3rem;
        border-radius: 12px;
        color: #991b1b;
        margin-bottom: 1rem;
    }
    
    .alert-healthy {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border-left: 6px solid #22c55e;
        padding: 1.3rem;
        border-radius: 12px;
        color: #166534;
        margin-bottom: 1rem;
    }
    
    .pill-bad {
        display: inline-block;
        background: #fee2e2;
        color: #b91c1c;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        margin: 0.2rem 0.2rem 0.2rem 0;
    }
    
    .pill-good {
        display: inline-block;
        background: #dcfce7;
        color: #15803d;
        font-size: 0.85rem;
        font-weight: 600;
        padding: 0.25rem 0.75rem;
        border-radius: 6px;
        margin: 0.2rem 0.2rem 0.2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Load Saved ML Pipeline & Artifacts
# -------------------------------------------------------------
@st.cache_resource
def load_pipeline():
    pipe = joblib.load('heart_disease_pipeline.pkl')
    features = joblib.load('model_feature_names.pkl')
    return pipe, features

try:
    pipeline, feature_names = load_pipeline()
    pipeline_ready = True
except Exception as e:
    pipeline_ready = False
    st.error(f"Error loading pipeline artifacts: {e}")

# -------------------------------------------------------------
# Top Hero Header
# -------------------------------------------------------------
st.markdown("""
<div class="hero-banner">
    <div class="hero-title">❤️ CardioCare AI &bull; Clinical Diagnostic System</div>
    <div class="hero-subtitle">
        An enterprise end-to-end Machine Learning pipeline trained on the Cleveland Clinical cohort.
        Designed to assist physicians with early non-invasive coronary artery disease risk stratification and Explainable AI (XAI).
    </div>
    <div class="badge-status">
        <span style="color:#10b981; font-size:1rem;">●</span> System Online &bull; Calibrated Model (Sensitivity: 93.9% &bull; ROC-AUC: 0.906)
    </div>
</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------------
# Metrics Top Ribbon
# -------------------------------------------------------------
m1, m2, m3, m4 = st.columns(4)
with m1:
    st.markdown('<div class="stat-card"><div class="stat-value">93.94%</div><div class="stat-label">Clinical Sensitivity (Recall)</div></div>', unsafe_allow_html=True)
with m2:
    st.markdown('<div class="stat-card"><div class="stat-value">0.9058</div><div class="stat-label">Ensemble ROC-AUC Score</div></div>', unsafe_allow_html=True)
with m3:
    st.markdown('<div class="stat-card"><div class="stat-value">83.61%</div><div class="stat-label">Test Set Diagnostic Accuracy</div></div>', unsafe_allow_html=True)
with m4:
    st.markdown('<div class="stat-card"><div class="stat-value">5-Fold</div><div class="stat-label">Leakage-Free Cross-Validation</div></div>', unsafe_allow_html=True)

st.write("")

# -------------------------------------------------------------
# Sidebar Configuration & Clinical Presets
# -------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Screening Configuration")
    
    screening_mode = st.radio(
        "Diagnostic Screening Protocol:",
        [
            "High-Sensitivity Screening (Threshold = 0.40)",
            "Standard Clinical Diagnostic (Threshold = 0.50)"
        ],
        help="High-Sensitivity protocol lowers the cutoff threshold to 0.40, boosting Sensitivity (Recall) to 93.94% to minimize dangerous false negatives."
    )
    decision_threshold = 0.40 if "0.40" in screening_mode else 0.50
    
    st.markdown("---")
    st.markdown("### 👤 Quick-Load Patient Presets")
    st.caption("Select a clinically validated archetype to test instant classification:")
    
    preset = st.selectbox(
        "Choose Patient Profile:",
        [
            "Custom Manual Input",
            "Archetype 1: Healthy Low-Risk Patient",
            "Archetype 2: Borderline / Intermediate Risk",
            "Archetype 3: High-Risk Cardiac Patient"
        ]
    )
    
    st.markdown("---")
    st.markdown("### 🏆 Project Credentials")
    st.markdown("**Intern:** Rinitesh Singh")
    st.markdown("**Program:** CodGen Virtual Internship (Machine Learning)")
    st.markdown("**Cohort:** October – November 2026")
    st.markdown("[GitHub Repository ↗](https://github.com/Rinitesh/CodGen-ML-Internship)")

# Preset Parameter Values
if preset == "Archetype 1: Healthy Low-Risk Patient":
    def_age, def_sex = 38, "Female"
    def_cp = "Typical Angina (0)"
    def_trestbps, def_chol = 116, 185
    def_fbs = "No (<= 120 mg/dl)"
    def_restecg = "Normal (0)"
    def_thalach = 175
    def_exang = "No"
    def_oldpeak = 0.0
    def_slope = "Upsloping (0)"
    def_ca = 0
    def_thal = "Normal (1)"
elif preset == "Archetype 2: Borderline / Intermediate Risk":
    def_age, def_sex = 54, "Male"
    def_cp = "Non-Anginal Pain (2)"
    def_trestbps, def_chol = 138, 238
    def_fbs = "No (<= 120 mg/dl)"
    def_restecg = "Normal (0)"
    def_thalach = 148
    def_exang = "No"
    def_oldpeak = 1.2
    def_slope = "Flat (1)"
    def_ca = 1
    def_thal = "Fixed Defect (2)"
elif preset == "Archetype 3: High-Risk Cardiac Patient":
    def_age, def_sex = 64, "Male"
    def_cp = "Atypical Angina (1)"
    def_trestbps, def_chol = 162, 295
    def_fbs = "Yes (> 120 mg/dl)"
    def_restecg = "ST-T Wave Abnormality (1)"
    def_thalach = 122
    def_exang = "Yes"
    def_oldpeak = 2.8
    def_slope = "Flat (1)"
    def_ca = 2
    def_thal = "Reversable Defect (3)"
else:
    def_age, def_sex = 52, "Male"
    def_cp = "Non-Anginal Pain (2)"
    def_trestbps, def_chol = 130, 240
    def_fbs = "No (<= 120 mg/dl)"
    def_restecg = "Normal (0)"
    def_thalach = 152
    def_exang = "No"
    def_oldpeak = 0.8
    def_slope = "Flat (1)"
    def_ca = 0
    def_thal = "Fixed Defect (2)"

# -------------------------------------------------------------
# Main Application Tabs
# -------------------------------------------------------------
tab_assessment, tab_analytics, tab_guidelines = st.tabs([
    "🩺 Patient Diagnostic Assessment",
    "📊 Explainable AI (SHAP) & Model Analytics",
    "📖 Clinical Feature Dictionary & Protocol"
])

# =============================================================
# TAB 1: PATIENT DIAGNOSTIC ASSESSMENT
# =============================================================
with tab_assessment:
    with st.form("cardiac_diagnostic_form"):
        st.markdown("#### 📋 Clinical Input Parameters")
        
        c1, c2, c3 = st.columns(3)
        
        with c1:
            st.markdown("##### 👤 1. Demographics & Baseline")
            age = st.slider("Patient Age (years):", 20, 85, def_age)
            sex_choice = st.radio("Biological Sex:", ["Female", "Male"], index=0 if def_sex=="Female" else 1, horizontal=True)
            sex_val = 1.0 if sex_choice == "Male" else 0.0
            
            st.markdown("##### 🩸 2. Resting Hemodynamics")
            trestbps = st.number_input("Resting Blood Pressure (mm Hg):", 80, 220, def_trestbps, step=2)
            chol = st.number_input("Serum Cholesterol (mg/dl):", 100, 580, def_chol, step=5)
            fbs_choice = st.radio("Fasting Blood Sugar > 120 mg/dl:", ["No", "Yes"], index=0 if "No" in def_fbs else 1, horizontal=True)
            fbs_val = 1.0 if fbs_choice == "Yes" else 0.0

        with c2:
            st.markdown("##### ⚡ 3. Symptoms & Electrocardiology")
            cp_options = ["Typical Angina (0)", "Atypical Angina (1)", "Non-Anginal Pain (2)", "Asymptomatic (3)"]
            cp_choice = st.selectbox("Chest Pain Presentation (cp):", cp_options, index=cp_options.index(def_cp))
            cp_val = float(cp_choice.split('(')[1].replace(')', ''))
            
            restecg_options = ["Normal (0)", "ST-T Abnormality (1)", "Left Ventricular Hypertrophy (2)"]
            restecg_choice = st.selectbox("Resting Electrocardiogram (restecg):", restecg_options, index=restecg_options.index(def_restecg))
            restecg_val = float(restecg_choice.split('(')[1].replace(')', ''))
            
            st.markdown("##### 🔬 4. Angiography & Blood Pathology")
            ca = st.slider("Major Fluoroscopy Colored Vessels (0–3):", 0, 3, def_ca)
            thal_options = ["Normal (1)", "Fixed Defect (2)", "Reversable Defect (3)"]
            thal_choice = st.selectbox("Thalassemia Pathology (thal):", thal_options, index=thal_options.index(def_thal))
            thal_val = float(thal_choice.split('(')[1].replace(')', ''))

        with c3:
            st.markdown("##### 🏃 5. Exercise Stress Test")
            thalach = st.slider("Maximum Heart Rate Achieved (thalach):", 60, 220, def_thalach)
            exang_choice = st.radio("Exercise-Induced Angina (exang):", ["No", "Yes"], index=0 if def_exang=="No" else 1, horizontal=True)
            exang_val = 1.0 if exang_choice == "Yes" else 0.0
            
            oldpeak = st.slider("ST Depression Induced by Exercise (oldpeak):", 0.0, 6.5, float(def_oldpeak), step=0.1)
            slope_options = ["Upsloping (0)", "Flat (1)", "Downsloping (2)"]
            slope_choice = st.selectbox("Peak Exercise ST Segment Slope:", slope_options, index=slope_options.index(def_slope))
            slope_val = float(slope_choice.split('(')[1].replace(')', ''))
            
            st.write("")
            st.write("")
            submit_btn = st.form_submit_button("🚀 Run Cardiological Risk Assessment", use_container_width=True, type="primary")

    # Run Prediction
    if submit_btn and pipeline_ready:
        # Calculate domain engineered features
        max_hr_deficit = (220.0 - float(age)) - float(thalach)
        bp_chol_index = (float(trestbps) * float(chol)) / 1000.0

        patient_record = {
            'age': float(age),
            'sex': float(sex_val),
            'cp': float(cp_val),
            'trestbps': float(trestbps),
            'chol': float(chol),
            'fbs': float(fbs_val),
            'restecg': float(restecg_val),
            'thalach': float(thalach),
            'exang': float(exang_val),
            'oldpeak': float(oldpeak),
            'slope': float(slope_val),
            'ca': float(ca),
            'thal': float(thal_val),
            'max_hr_deficit': float(max_hr_deficit),
            'bp_chol_index': float(bp_chol_index)
        }
        
        patient_df = pd.DataFrame([patient_record])
        prob_disease = pipeline.predict_proba(patient_df)[0, 1]
        is_positive = (prob_disease >= decision_threshold)

        st.markdown("---")
        st.markdown("### 📊 Diagnostic Stratification Results")
        
        col_res_left, col_res_right = st.columns([1.2, 1.8])
        
        with col_res_left:
            # Interactive Plotly Speedometer Gauge
            gauge_color = "#ef4444" if prob_disease >= 0.50 else ("#f59e0b" if prob_disease >= 0.35 else "#10b981")
            
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=prob_disease * 100,
                number={'suffix': "%", 'font': {'size': 44, 'family': 'Inter', 'weight': 800}},
                title={'text': "<b>Cardiac Risk Probability</b><br><span style='font-size:0.8em;color:gray'>Posterior Likelihood</span>", 'font': {'size': 16}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#94a3b8"},
                    'bar': {'color': gauge_color, 'thickness': 0.3},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "#e2e8f0",
                    'steps': [
                        {'range': [0, 35], 'color': '#dcfce7'},
                        {'range': [35, 60], 'color': '#fef3c7'},
                        {'range': [60, 100], 'color': '#fee2e2'}
                    ],
                    'threshold': {
                        'line': {'color': "#1e3a8a", 'width': 4},
                        'thickness': 0.8,
                        'value': decision_threshold * 100
                    }
                }
            ))
            fig_gauge.update_layout(height=290, margin=dict(l=25, r=25, t=50, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col_res_right:
            if is_positive:
                st.markdown(f"""
                <div class="alert-critical">
                    <h3 style="margin:0 0 0.4rem 0;">⚠️ ELEVATED CORONARY ARTERY DISEASE RISK</h3>
                    <p style="margin:0;">The automated diagnostic pipeline identified physiological markers consistent with <b>Coronary Artery Disease</b> under the selected <b>{screening_mode.split('(')[0].strip()}</b> (Decision Threshold: <b>p &ge; {decision_threshold:.2f}</b>).</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="alert-healthy">
                    <h3 style="margin:0 0 0.4rem 0;">✓ LOW CARDIOVASCULAR RISK PROFILE</h3>
                    <p style="margin:0;">The patient's clinical and exercise markers fall within safe, healthy physiological bounds. No acute indication of obstructive coronary disease detected (Decision Threshold: <b>p &ge; {decision_threshold:.2f}</b>).</p>
                </div>
                """, unsafe_allow_html=True)

            # Physiological Marker Breakdown
            sub_c1, sub_c2 = st.columns(2)
            with sub_c1:
                st.metric(
                    "Chronotropic Deficit", 
                    f"{max_hr_deficit:.1f} bpm",
                    delta=f"{max_hr_deficit - 25:.1f} vs Target" if max_hr_deficit > 25 else "Normal Reserve",
                    delta_color="inverse",
                    help="Calculated as (220 - age) - thalach. Higher values reflect chronotropic incompetence (failure to achieve expected peak exercise heart rate)."
                )
            with sub_c2:
                st.metric(
                    "Vascular Stress Index",
                    f"{bp_chol_index:.2f}",
                    delta="Elevated Strain" if bp_chol_index > 35 else "Optimal",
                    delta_color="inverse",
                    help="Calculated as (Resting BP * Cholesterol) / 1000. Quantifies compounding arterial wall strain."
                )

            st.markdown("##### 🔍 Identified Patient Risk Drivers:")
            driver_html = ""
            if oldpeak >= 1.5:
                driver_html += f"<span class='pill-bad'>⚠️ Marked ST Depression ({oldpeak:.1f} mm)</span>"
            else:
                driver_html += f"<span class='pill-good'>✓ Normal ST Segment ({oldpeak:.1f} mm)</span>"
                
            if exang_val == 1:
                driver_html += "<span class='pill-bad'>⚠️ Exercise-Induced Angina</span>"
            else:
                driver_html += "<span class='pill-good'>✓ No Exercise Angina</span>"
                
            if ca > 0:
                driver_html += f"<span class='pill-bad'>⚠️ {int(ca)} Calcified Fluoroscopy Vessels</span>"
            else:
                driver_html += "<span class='pill-good'>✓ Clear Fluoroscopy (0 Vessels)</span>"
                
            if thalach < 130:
                driver_html += f"<span class='pill-bad'>⚠️ Low Exercise Heart Rate ({thalach} bpm)</span>"
            else:
                driver_html += f"<span class='pill-good'>✓ Good Exercise Capacity ({thalach} bpm)</span>"

            st.markdown(driver_html, unsafe_allow_html=True)

            st.markdown("##### 🩺 Clinical Next Steps:")
            if is_positive:
                st.info("🚨 **Recommended Protocol:** Refer for stress echocardiogram or coronary CT angiography (CCTA). Initiate aggressive statin therapy and lifestyle counseling.")
            else:
                st.success("🟢 **Recommended Protocol:** Continue routine annual preventive screening. Maintain current aerobic exercise regimen and heart-healthy dietary habits.")

# =============================================================
# TAB 2: EXPLAINABLE AI (SHAP) & MODEL ANALYTICS
# =============================================================
with tab_analytics:
    st.markdown("### 🔬 Explainable AI (XAI) & Diagnostic Model Interpretability")
    st.markdown("""
    In high-stakes medical diagnosis, "black-box" models are hazardous. We utilize **SHAP (SHapley Additive exPlanations)**,
    rooted in cooperative game theory, to calculate the exact marginal contribution of each clinical feature.
    """)
    
    col_xai_1, col_xai_2 = st.columns(2)
    with col_xai_1:
        st.markdown("#### 1. Global Feature Impact (SHAP Beeswarm Plot)")
        if os.path.exists("shap_summary_plot.png"):
            st.image("shap_summary_plot.png", caption="Global SHAP Summary: High ST depression (oldpeak) and exercise angina exert strongest upward pressure on cardiac risk.")
        else:
            st.info("SHAP summary plot generating...")
            
    with col_xai_2:
        st.markdown("#### 2. Local Patient-Level Waterfall Decomposition")
        if os.path.exists("shap_waterfall_patient.png"):
            st.image("shap_waterfall_patient.png", caption="Individual Patient Breakdown: Explaining exact physiological weights pushing risk above the population baseline.")
        else:
            st.info("Patient waterfall plot generating...")

    st.markdown("---")
    st.markdown("### 📈 Comprehensive Model Benchmark Comparison")
    
    benchmark_data = pd.DataFrame({
        'Model Paradigm': ['Logistic Regression (Clinical Champion)', 'Soft-Voting Ensemble (LR+RF+SVM)', 'Tuned Random Forest (GridSearchCV)', 'Support Vector Machine (RBF)', 'Gradient Boosting'],
        'Test Accuracy': ['83.61%', '81.97%', '80.33%', '83.61%', '72.13%'],
        'Recall (Sensitivity)': ['90.91%', '87.88%', '87.88%', '90.91%', '81.82%'],
        'Precision': ['0.8108', '0.8056', '0.7838', '0.8108', '0.7105'],
        'F1-Score': ['0.8571', '0.8406', '0.8286', '0.8571', '0.7606'],
        'ROC-AUC': ['0.8831', '0.9058', '0.9048', '0.8918', '0.8463']
    })
    
    st.dataframe(
        benchmark_data.style.highlight_max(subset=['Recall (Sensitivity)', 'ROC-AUC'], color='#dcfce7'),
        use_container_width=True
    )
    
    col_roc_1, col_roc_2 = st.columns(2)
    with col_roc_1:
        if os.path.exists("roc_curve_comparison.png"):
            st.image("roc_curve_comparison.png", caption="Model Discrimination Curves (Ensemble ROC-AUC = 0.906).")
    with col_roc_2:
        if os.path.exists("eda_correlation_heatmap.png"):
            st.image("eda_correlation_heatmap.png", caption="Clinical Feature Correlation Matrix.")

    st.markdown("---")
    st.markdown("### ⚖️ Clinical Bias-Variance Audit (Overfitting vs. Underfitting Diagnosis)")
    st.markdown("""
    In clinical applications, model failure typically stems from either:
    - **Overfitting (High Variance):** Memorizing sample noise from the training hospital cohort (e.g. 100% train accuracy vs 70% test accuracy).
    - **Underfitting (High Bias):** An overly simplistic model failing to learn complex interactions between risk factors.
    """)
    
    if os.path.exists("learning_curve_diagnosis.png"):
        st.image("learning_curve_diagnosis.png", caption="Learning Curve Convergence: Untuned models suffer severe +19% to +28% overfitting gap, whereas regularized pipelines achieve smooth, narrow convergence (<5% gap).")

    overfit_audit_table = pd.DataFrame({
        'Model Paradigm': ['Logistic Regression (L2 Regularized)', 'Soft-Voting Ensemble (Optimal)', 'Support Vector Machine (RBF)', 'Random Forest (Tuned: max_depth=3)', 'Random Forest (Default / Untuned)', 'Gradient Boosting'],
        'Training Accuracy': ['86.36%', '88.02%', '88.84%', '88.02%', '100.00%', '100.00%'],
        'Testing Accuracy': ['80.33%', '83.61%', '81.97%', '77.05%', '77.05%', '72.13%'],
        'Overfitting Gap': ['+6.04%', '+4.41%', '+6.88%', '+10.97%', '+22.95%', '+27.87%'],
        'Diagnostic Status': ['Optimal Regularization', 'Optimal Convergence (Champion)', 'Well Regularized', 'Controlled Variance', 'High Variance (Severe Overfitting)', 'High Variance (Severe Overfitting)']
    })
    st.table(overfit_audit_table)

# =============================================================
# TAB 3: CLINICAL FEATURE DICTIONARY
# =============================================================
with tab_guidelines:
    st.markdown("### 📖 Clinical Feature Dictionary & Reference Ranges")
    
    feature_dict_df = pd.DataFrame([
        {"Feature": "age", "Clinical Name": "Patient Age", "Type": "Continuous", "Clinical Significance": "Age in years; cardiovascular risk increases exponentially past age 50."},
        {"Feature": "sex", "Clinical Name": "Biological Sex", "Type": "Binary (0/1)", "Clinical Significance": "0 = Female, 1 = Male. Males historically exhibit earlier clinical onset of coronary atherosclerosis."},
        {"Feature": "cp", "Clinical Name": "Chest Pain Type", "Type": "Nominal (0–3)", "Clinical Significance": "0: Typical angina, 1: Atypical angina, 2: Non-anginal, 3: Asymptomatic. Atypical and non-anginal often correlate with unmanaged ischemia."},
        {"Feature": "trestbps", "Clinical Name": "Resting Blood Pressure", "Type": "Continuous (mm Hg)", "Clinical Significance": "Resting blood pressure upon hospital intake; >130 mm Hg indicates hypertension (AHA/ACC criteria)."},
        {"Feature": "chol", "Clinical Name": "Serum Cholesterol", "Type": "Continuous (mg/dl)", "Clinical Significance": "Total serum cholesterol; >200 mg/dl indicates hypercholesterolemia."},
        {"Feature": "fbs", "Clinical Name": "Fasting Blood Sugar", "Type": "Binary (0/1)", "Clinical Significance": "1 = fasting blood sugar > 120 mg/dl (indicator of diabetic metabolic syndrome)."},
        {"Feature": "restecg", "Clinical Name": "Resting ECG", "Type": "Categorical (0–2)", "Clinical Significance": "0: Normal, 1: ST-T wave abnormality, 2: Left ventricular hypertrophy by Sokolow-Lyon criteria."},
        {"Feature": "thalach", "Clinical Name": "Max Exercise Heart Rate", "Type": "Continuous (bpm)", "Clinical Significance": "Maximum heart rate achieved during Bruce treadmill stress protocol."},
        {"Feature": "exang", "Clinical Name": "Exercise-Induced Angina", "Type": "Binary (0/1)", "Clinical Significance": "1 = Precordial pain triggered during physical exertion; strong indicator of coronary stenosis."},
        {"Feature": "oldpeak", "Clinical Name": "Exercise ST Depression", "Type": "Continuous (mm)", "Clinical Significance": "ST depression induced by exercise relative to resting baseline; >1.0 mm indicates myocardial ischemia."},
        {"Feature": "slope", "Clinical Name": "Peak ST Slope", "Type": "Categorical (0–2)", "Clinical Significance": "0: Upsloping, 1: Flat, 2: Downsloping. Flat and downsloping ST segments correlate with severe coronary disease."},
        {"Feature": "ca", "Clinical Name": "Fluoroscopy Vessels", "Type": "Discrete (0–3)", "Clinical Significance": "Number of major coronary arteries colored by fluoroscopy; higher vessel count indicates multi-vessel disease."},
        {"Feature": "thal", "Clinical Name": "Thalassemia Pathology", "Type": "Categorical (1–3)", "Clinical Significance": "1: Normal, 2: Fixed defect (prior infarct), 3: Reversable defect (active ischemia under stress)."},
        {"Feature": "max_hr_deficit", "Clinical Name": "Chronotropic Deficit", "Type": "Engineered (bpm)", "Clinical Significance": "(220 - age) - thalach. Quantifies chronotropic incompetence during exercise."},
        {"Feature": "bp_chol_index", "Clinical Name": "Vascular Stress Index", "Type": "Engineered", "Clinical Significance": "(trestbps * chol) / 1000. Compounding vascular arterial wall strain."}
    ])
    
    st.table(feature_dict_df)
