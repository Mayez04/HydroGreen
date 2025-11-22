import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

MODEL_PATH = Path('models') / 'svm_pipeline.joblib'
DATA_PATH = Path('water_potability.csv')

st.set_page_config(page_title='Water Compliance Predictor', layout='centered')

# --- Artistic green theme CSS ---
st.markdown(
    """
    <style>
    :root{--bg:#e8f5e9; --card:#ffffff; --accent:#2e7d32; --accent-2:#66bb6a;}
    html, body, [class*="css"]  {background: linear-gradient(180deg, #f1fbf3 0%, #ffffff 100%);}
    section[data-testid="stSidebar"] {background: linear-gradient(180deg, #e9f7ee 0%, #dff3e6 100%);}
    .stApp .block-container{background: transparent}
    .stButton>button{background:var(--accent); color: #fff; border:none; padding:8px 18px; border-radius:10px}
    .stButton>button:hover{background:var(--accent-2)}
    .stMetricValue{color:var(--accent)}
    .stTable thead th{background:#f0faf3}
    table{background:#f7fff8}
    .title-gradient{font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; font-size:34px; font-weight:700; background:linear-gradient(90deg,#1b5e20,#66bb6a); -webkit-background-clip:text; color:transparent}
    .card{background:var(--card); padding:16px; border-radius:12px; box-shadow:0 4px 20px rgba(34,60,80,0.08);}
    </style>
    """,
    unsafe_allow_html=True,
)

# Header
st.markdown('<div class="title-gradient">💧 Water Compliance Predictor</div>', unsafe_allow_html=True)
st.write('A simple SVM-based compliance classifier. Adjust inputs in the sidebar and press Predict.')

if not MODEL_PATH.exists():
    st.warning(f"Trained model not found at {MODEL_PATH}. Run `python src/train_svm.py` first.")
    st.stop()

model = joblib.load(MODEL_PATH)

# compute sensible defaults from dataset if available
defaults = {}
features = ['ph', 'Hardness', 'Solids', 'Chloramines', 'Sulfate', 'Conductivity', 'Organic_carbon', 'Trihalomethanes', 'Turbidity']
if DATA_PATH.exists():
    df = pd.read_csv(DATA_PATH)
    for col in features:
        defaults[col] = float(df[col].median()) if col in df.columns else 0.0
else:
    for col in features:
        defaults[col] = 0.0

st.sidebar.header('Input features')
input_data = {}
for col in features:
    label = col.replace('_', ' ').title()
    input_data[col] = st.sidebar.number_input(label, value=defaults[col], format="%.3f")

predict_clicked = st.sidebar.button('Predict')

if predict_clicked:
    X = pd.DataFrame([input_data])
    proba = model.predict_proba(X)[0, 1]
    pred = model.predict(X)[0]

    # result card
    with st.container():
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown(f"### Prediction: {'🟢 Usable' if pred==1 else '🔴 Not usable'}")
        st.markdown(f"**Usability probability:** <span style='color:#1b5e20; font-size:22px'>{proba:.3f}</span>", unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.write('---')
    st.subheader('Input values')
    st.table(X.T)

st.markdown('---')
st.write('Tip: change feature values in the sidebar and press Predict. Designed with a green Hydro theme 🌿')
