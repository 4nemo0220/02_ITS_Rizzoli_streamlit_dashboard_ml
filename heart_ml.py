# heart_ml_app.py
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Heart Disease – ML Demo", layout="wide")

DATA_PATH = Path("data/health/heart.csv")

# useremo solo colonne numeriche semplici per non complicare la lezione
FEATURE_COLS = ["age", "trestbps", "chol", "thalch", "oldpeak"]

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    # 1) creiamo la colonna target a partire da 'num'
    #    0 = no disease, 1-4 = disease
    df["target"] = (df["num"] > 0).astype(int)

    # 2) teniamo solo le colonne che ci servono
    cols = FEATURE_COLS + ["target"]
    df = df[cols]

    return df

@st.cache_resource
def train_model(df: pd.DataFrame):
    X = df[FEATURE_COLS]
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    return model, acc

# ---------------- APP ----------------

df = load_data()

st.title("❤️ Heart Disease – ML Demo")
st.caption("Demo didattica: modello binario (malattia sì/no) su 5 feature numeriche")

st.write("Dataset shape:", df.shape)
st.dataframe(df.head())

model, acc = train_model(df)

st.metric("Accuracy sul test set", f"{acc:.2%}")

st.subheader("Inserisci i dati del paziente")

cols = st.columns(3)
user_input = {}

for i, col_name in enumerate(FEATURE_COLS):
    col_data = df[col_name]
    min_val = float(col_data.min())
    max_val = float(col_data.max())
    default = float(col_data.median())

    with cols[i % 3]:
        user_input[col_name] = st.number_input(
            col_name,
            min_value=min_val,
            max_value=max_val,
            value=default,
        )

if st.button("Predici rischio"):
    import pandas as pd
    import numpy as np

    input_df = pd.DataFrame([user_input])
    proba = model.predict_proba(input_df)[0]
    pred = int(proba[1] > 0.5)

    col1, col2 = st.columns(2)
    label = "ALTO" if pred == 1 else "BASSO"
    col1.metric("Rischio stimato", label)
    col2.metric("Prob. di malattia", f"{proba[1]:.1%}")

    st.write("Input usato dal modello:")
    st.json(user_input)

    if pred == 1:
        st.error("⚠️ Il modello stima un rischio ALTO.\n\nOvviamente è solo un esempio didattico, non è un consiglio medico.")
    else:
        st.success("✅ Il modello stima un rischio BASSO (sempre esempio didattico).")
