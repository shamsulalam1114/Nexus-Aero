import os
import joblib
import pandas as pd
import streamlit as st
from fpdf import FPDF

# -----------------------------
# Feature Validation Data for Lung Cancer
# (Updated to include CHRONIC DISEASE as per model requirements)
# -----------------------------
VALIDATION_FEATURES_LUNG = {
    "ALLERGY": {
        "description": "Allergies, specifically respiratory ones, can be linked to immune system responses. Chronic inflammation associated with allergies may influence lung health.",
        "role": "Clinical History",
        "link": "https://www.lung.org/lung-health-diseases/lung-disease-lookup/asthma/asthma-symptoms-causes-risk-factors/asthma-risk-factors"
    },
    "WHEEZING": {
        "description": "Wheezing is a high-pitched whistling sound made while breathing. It's often associated with asthma or COPD but can also be a symptom of a tumor obstructing an airway.",
        "role": "Symptom",
        "link": "https://www.cancer.org/cancer/lung-cancer/detection-diagnosis-staging/signs-symptoms.html"
    },
    "ALCOHOL CONSUMING": {
        "description": "Heavy alcohol consumption can weaken the immune system and has been linked to an increased risk of various cancers.",
        "role": "Lifestyle",
        "link": "https://www.cancer.gov/about-cancer/causes-prevention/risk/alcohol"
    },
    "COUGHING": {
        "description": "A persistent cough that doesn't go away or changes in character is one of the most common symptoms of lung cancer.",
        "role": "Symptom",
        "link": "https://www.cancer.org/cancer/lung-cancer/detection-diagnosis-staging/signs-symptoms.html"
    },
    "SWALLOWING DIFFICULTY": {
        "description": "Dysphagia can happen if a lung tumor presses on the esophagus.",
        "role": "Symptom",
        "link": "https://www.cancerresearchuk.org/about-cancer/lung-cancer/symptoms"
    },
    "CHEST PAIN": {
        "description": "Pain in the chest, shoulders, or back that worsens with deep breathing or coughing.",
        "role": "Symptom",
        "link": "https://www.cancer.org/cancer/lung-cancer/detection-diagnosis-staging/signs-symptoms.html"
    },
    "PEER_PRESSURE": {
        "description": "Social influence often linked to smoking initiation.",
        "role": "Social Factor",
        "link": "https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3025154/"
    },
    "CHRONIC DISEASE": {
        "description": "Pre-existing chronic conditions can complicate lung health and are a known factor in clinical risk assessments.",
        "role": "Medical History",
        "link": "https://www.cdc.gov/chronicdisease/index.htm"
    },
    "YELLOW_FINGERS": {
        "description": "Yellow staining of the fingers is a classic physical sign of heavy, long-term tobacco smoking.",
        "role": "Physical Sign",
        "link": "https://www.cancer.net/blog/2019-11/does-smoking-cause-yellow-fingers"
    }
}


# -----------------------------
# Utilities
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_model(model_path: str):
    try:
        model = joblib.load(model_path)
        if not hasattr(model, 'predict'):
            raise AttributeError("Loaded object is not a valid model.")
        return model
    except FileNotFoundError:
        st.error(f"**Fatal Error:** Model file not found at '{model_path}'.")
        st.stop()
    except Exception as e:
        st.error(f"**Fatal Error:** Could not load model. Details: {e}")
        st.stop()


def risk_label_from_proba(p_high: float) -> str:
    if p_high < 0.30:
        return "Low Risk"
    elif p_high < 0.70:
        return "Moderate Risk"
    else:
        return "High Risk"


# -----------------------------
# Preprocessing (FIXED FOR FEATURE MISMATCH)
# -----------------------------
def preprocess_for_prediction(df_raw, model):
    """
    Prepares raw user inputs for the lung cancer model.
    FIXED: Feature list now matches the model's expected input exactly.
    """
    # Order matched EXACTLY to model's requirement from error message
    expected_features = [
        'ALLERGY ',
        'ALCOHOL CONSUMING',
        'COUGHING',
        'SWALLOWING DIFFICULTY',
        'WHEEZING',
        'YELLOW_FINGERS',
        'PEER_PRESSURE',
        'CHRONIC DISEASE',
        'AGE',
        'CHEST PAIN'
    ]

    processed_df = pd.DataFrame(index=df_raw.index)
    binary_map = {'Yes': 2, 'No': 1, 'Male': 1, 'Female': 0}

    for feature in expected_features:
        # Map the UI keys to the specific model keys (handling trailing spaces)
        ui_key = feature.strip()

        if ui_key in df_raw.columns:
            if ui_key == 'AGE':
                processed_df[feature] = df_raw[ui_key]
            else:
                processed_df[feature] = df_raw[ui_key].map(binary_map).fillna(1)
        else:
            st.error(f"Critical Error: Form input missing for '{ui_key}'.")
            return None

    return processed_df[expected_features]


# -----------------------------
# Explanations
# -----------------------------
def explain_risk_factors_lung(patient_data_text):
    risk_factors = [key for key, val in patient_data_text.items() if val == 'Yes']

    if not risk_factors:
        return None, None

    table_data = []
    major_symptoms = {"YELLOW_FINGERS", "COUGHING", "CHEST PAIN", "WHEEZING"}

    for feat_key in risk_factors:
        clean_key = feat_key.strip()
        info = VALIDATION_FEATURES_LUNG.get(clean_key, {})
        feat_display = clean_key.replace('_', ' ').title()
        risk_level = "High" if clean_key in major_symptoms else "Moderate"

        table_data.append({
            "Feature": feat_display,
            "Value": "Present",
            "Risk": risk_level,
            "Role": info.get("role", "Symptom"),
            "Interpretation": info.get("description", "")
        })

    df_table = pd.DataFrame(table_data)
    if not df_table.empty:
        df_table.drop_duplicates(subset=['Feature'], keep='first', inplace=True)

    table_html = df_table.to_html(index=False, escape=False)

    styled_html = f"""
    <div style='overflow-x:auto;'>
        <style>
            table {{ border-collapse: collapse; width: 100%; margin-top: 10px;}}
            th, td {{ border: 1px solid #ccc; padding: 8px; text-align: left !important; color: #000000 !important; }}
            th {{ background-color: #f2f2f2; font-weight: bold; }}
        </style>
        {table_html}
    </div>
    """
    return df_table, styled_html


# -----------------------------
# PDF Report
# -----------------------------
def generate_pdf_report(user_vals, risk_label, percent, df_table=None):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_left_margin(15);
    pdf.set_right_margin(15)

    pdf.set_font("Arial", "B", 16)
    pdf.cell(0, 10, "Nexus Aero - Lung Cancer Risk Report", ln=True, align="C")
    pdf.ln(5)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "1. Patient Clinical Profile", ln=True)
    pdf.set_font("Arial", "", 10)

    col_width = 90
    for key, val in user_vals.items():
        display_name = key.strip().replace('_', ' ').title()
        pdf.cell(col_width, 6, f"{display_name}: {val}", border=1)
        if list(user_vals.keys()).index(key) % 2 != 0:
            pdf.ln()
    pdf.ln(10)

    pdf.set_font("Arial", "B", 12)
    pdf.cell(0, 8, "2. Risk Assessment", ln=True)
    pdf.set_font("Arial", "B", 14)

    color = (220, 53, 69) if risk_label == "High Risk" else (255, 193, 7) if risk_label == "Moderate Risk" else (76,
                                                                                                                 175,
                                                                                                                 80)
    pdf.set_text_color(*color)
    pdf.cell(0, 8, f"Status: {risk_label} (Probability: {percent:.2f}%)", ln=True)
    pdf.set_text_color(0, 0, 0)
    pdf.ln(5)

    if df_table is not None and not df_table.empty:
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "3. Key Risk Factors identified", ln=True)
        pdf.set_font("Arial", "", 8)
        headers = ["Feature", "Role", "Interpretation"]
        widths = [40, 40, 100]
        for i, h in enumerate(headers):
            pdf.cell(widths[i], 6, h, border=1)
        pdf.ln()
        for _, row in df_table.iterrows():
            pdf.cell(widths[0], 6, str(row['Feature']), border=1)
            pdf.cell(widths[1], 6, str(row['Role']), border=1)
            pdf.cell(widths[2], 6, str(row['Interpretation'])[:65] + "...", border=1, ln=True)

    pdf.ln(10)
    pdf.set_font("Arial", "I", 8)
    pdf.cell(0, 8, "Generated by Nexus Aero - Research Prototype", ln=True, align="R")
    return bytes(pdf.output())


# -----------------------------
# Main UI
# -----------------------------
st.set_page_config(page_title="Nexus Aero", layout="wide")

st.markdown("""
    <style>
    .main, .stApp { background-color: #ffffff !important; color: #000000 !important; font-family: 'Arial'; }
    h1 { color: #2c3e50 !important; text-align: center; }
    h3 { color: #2c3e50 !important; }
    .stButton>button { background-color: #3498db; color: white; border-radius: 8px; }
    .risk-card-low { background-color: #2ecc71; color: white; padding: 20px; border-radius: 10px; text-align: center; }
    .risk-card-moderate { background-color: #f1c40f; color: black; padding: 20px; border-radius: 10px; text-align: center; }
    .risk-card-high { background-color: #e74c3c; color: white; padding: 20px; border-radius: 10px; text-align: center; }
    </style>
""", unsafe_allow_html=True)

st.title("Nexus Aero: Lung Cancer Risk Prediction")
st.markdown("<h4 style='text-align: center;'>Explainable Machine Learning Framework for Smart Healthcare</h4>",
            unsafe_allow_html=True)

model = load_model("best_xgb_model.pkl")

tabs = st.tabs(["Risk Assessment", "Feature Knowledge Base"])

with tabs[0]:
    st.subheader("Patient Clinical Data Entry")
    st.info("Please evaluate the patient for the following indicators identified by our Hybrid Feature Selection.")

    with st.form("lung_pred_form"):
        col1, col2, col3 = st.columns(3)
        inputs = {}

        with col1:
            st.markdown("**Demographics & Habits**")
            inputs['GENDER'] = st.selectbox("Gender", ["Male", "Female"], index=0)
            inputs['AGE'] = st.number_input("Age", min_value=1, max_value=100, value=60)
            inputs['YELLOW_FINGERS'] = st.selectbox("Yellow Fingers", ["No", "Yes"], index=0)
            inputs['ALCOHOL CONSUMING'] = st.selectbox("Alcohol Consuming", ["No", "Yes"], index=0)

        with col2:
            st.markdown("**Respiratory Symptoms**")
            inputs['COUGHING'] = st.selectbox("Chronic Coughing", ["No", "Yes"], index=0)
            inputs['PEER_PRESSURE'] = st.selectbox("Peer Pressure", ["No", "Yes"], index=0)
            inputs['WHEEZING'] = st.selectbox("Wheezing", ["No", "Yes"], index=0)
            inputs['SWALLOWING DIFFICULTY'] = st.selectbox("Swallowing Difficulty", ["No", "Yes"], index=0)

        with col3:
            st.markdown("**Medical History & Other**")
            inputs['CHEST PAIN'] = st.selectbox("Chest Pain", ["No", "Yes"], index=0)
            # FIXED: Replaced FATIGUE with CHRONIC DISEASE as per model requirement
            inputs['CHRONIC DISEASE'] = st.selectbox("Chronic Disease", ["No", "Yes"], index=0)
            inputs['ALLERGY'] = st.selectbox("Allergy History", ["No", "Yes"], index=0)

        submit = st.form_submit_button("Predict Risk", type="primary")

    if submit:
        raw_df = pd.DataFrame([inputs])
        X_processed = preprocess_for_prediction(raw_df, model)

        if X_processed is not None:
            try:
                probs = model.predict_proba(X_processed)[0]
                p_pos = probs[1]
                risk_lbl = risk_label_from_proba(p_pos)
                pct = p_pos * 100

                cls = "risk-card-low"
                if risk_lbl == "Moderate Risk":
                    cls = "risk-card-moderate"
                elif risk_lbl == "High Risk":
                    cls = "risk-card-high"

                st.markdown(f'<div class="{cls}"><h2>{risk_lbl}</h2><h1>{pct:.1f}%</h1></div>', unsafe_allow_html=True)

                st.subheader("Feature Contribution Analysis")
                df_exp, html_exp = explain_risk_factors_lung(inputs)
                if html_exp:
                    st.markdown(html_exp, unsafe_allow_html=True)
                else:
                    st.success("No significant risk factors flagged from the input list.")

                st.subheader("Report Generation")
                pdf_data = generate_pdf_report(inputs, risk_lbl, pct, df_exp)
                st.download_button("Download Clinical Report (PDF)", data=pdf_data, file_name="Nexus Aero_Report.pdf",
                                   mime="application/pdf")

            except Exception as e:
                st.error(f"Prediction Error: {str(e)}")

with tabs[1]:
    st.header("Clinical Reference: Lung Cancer Indicators")

    for feat, meta in VALIDATION_FEATURES_LUNG.items():
        with st.expander(f"{feat.replace('_', ' ').title()} ({meta['role']})"):
            st.write(meta['description'])
            if 'link' in meta:
                st.markdown(f"[Read More]({meta['link']})")