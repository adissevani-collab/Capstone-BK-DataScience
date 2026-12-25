import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title="Prediksi Retur E-Commerce", page_icon="📦", layout="wide")
MODEL_FILE = Path(__file__).parent / "best_return_pipeline.joblib"

@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_FILE)

bundle = load_bundle()
model = bundle["model"]
features = bundle["feature_columns"]
defaults = bundle["input_defaults"]
types = bundle["input_types"]

st.title("Prediksi Pengajuan Retur Pesanan E-Commerce")
st.write("Masukkan informasi pesanan untuk memperoleh estimasi pengajuan retur.")

with st.expander("Informasi model"):
    st.write("Model terpilih:", bundle["model_name"])
    st.write("Metrik evaluasi:", bundle["metrics"])
    st.caption("Prediksi merupakan estimasi model dan bukan keputusan final.")

with st.form("prediction_form"):
    values = {}
    columns = st.columns(2)
    for index, feature in enumerate(features):
        with columns[index % 2]:
            if types[feature] == "numeric":
                values[feature] = st.number_input(feature, value=float(defaults[feature]))
            else:
                values[feature] = st.text_input(feature, value=str(defaults[feature]))
    submitted = st.form_submit_button("Prediksi Retur", type="primary")

if submitted:
    input_data = pd.DataFrame([values], columns=features)
    for feature in features:
        if types[feature] == "numeric":
            input_data[feature] = pd.to_numeric(input_data[feature], errors="coerce")
    prediction = int(model.predict(input_data)[0])
    if prediction == 1:
        st.error("Prediksi: pesanan berpotensi diajukan retur.")
    else:
        st.success("Prediksi: pesanan diperkirakan tidak diajukan retur.")
    if hasattr(model, "predict_proba"):
        probability = float(model.predict_proba(input_data)[0][1])
        st.metric("Probabilitas retur", f"{probability:.1%}")
