# iris_frontend.py
import requests
import streamlit as st

st.set_page_config(page_title="Iris Classifier – FE/BE", layout="centered")

st.title("🌸 Iris Classifier – FastAPI + Streamlit")

BASE_URL = "http://127.0.0.1:8000"

with st.sidebar:
    st.subheader("Stato backend")
    if st.button("Ping API"):
        try:
            r = requests.get(BASE_URL)
            st.success(r.json())
        except Exception as e:
            st.error(f"Errore nel contattare il backend: {e}")

st.subheader("Inserisci le misure del fiore")

sepal_length = st.slider("Sepal length (cm)", 4.0, 8.0, 5.8, 0.1)
sepal_width  = st.slider("Sepal width (cm)", 2.0, 4.5, 3.0, 0.1)
petal_length = st.slider("Petal length (cm)", 1.0, 7.0, 4.3, 0.1)
petal_width  = st.slider("Petal width (cm)", 0.1, 2.5, 1.3, 0.1)

if st.button("Predici specie"):
    payload = {
        "sepal_length_cm": sepal_length,
        "sepal_width_cm": sepal_width,
        "petal_length_cm": petal_length,
        "petal_width_cm": petal_width,
    }
    try:
        r = requests.post(f"{BASE_URL}/predict", json=payload)
        data = r.json()
        st.success(f"Specie predetta: **{data['class_name']}**")
        st.write("Probabilità per ciascuna specie:", data["proba"])
    except Exception as e:
        st.error(f"Errore nella chiamata API: {e}")
