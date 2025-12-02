# FastAPI backend per Iris

# backend/main.py
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_PATH = Path("data/iris/iris.csv")

app = FastAPI(title="Iris API")

class IrisInput(BaseModel):
    sepal_length_cm: float
    sepal_width_cm: float
    petal_length_cm: float
    petal_width_cm: float

# ---- carichiamo i dati e alleniamo il modello all'avvio ----
df = pd.read_csv(DATA_PATH)

FEATURE_COLS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]

X = df[FEATURE_COLS]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

@app.get("/")
def root():
    return {"message": "Iris API is running 🚀"}

@app.post("/predict")
def predict(iris: IrisInput):
    data = [[
        iris.sepal_length_cm,
        iris.sepal_width_cm,
        iris.petal_length_cm,
        iris.petal_width_cm,
    ]]

    pred = model.predict(data)[0]
    proba = model.predict_proba(data)[0].tolist()

    return {
        "class_index": int(pred),
        "class_name": ["setosa", "versicolor", "virginica"][pred],
        "proba": proba,
    }
