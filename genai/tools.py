"""Tools the agent can call: the trained ML model, the RAG search, and dataset statistics."""
import json
from functools import lru_cache

import joblib
import pandas as pd
from langchain_core.tools import tool

import config
import retriever

RAW_FEATURES = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
                "thalach", "exang", "oldpeak", "slope", "ca", "thal"]


@lru_cache(maxsize=1)
def _pipeline():
    return joblib.load(config.PIPELINE_PATH)


@lru_cache(maxsize=1)
def _data():
    return pd.read_csv(config.DATA_PATH)


def predict(patient: dict, threshold: float = 0.40) -> dict:
    """Plain Python version (used by the tool and by tests)."""
    missing = [f for f in RAW_FEATURES if f not in patient]
    if missing:
        return {"error": f"missing features: {missing}"}
    row = {f: float(patient[f]) for f in RAW_FEATURES}
    row["max_hr_deficit"] = (220.0 - row["age"]) - row["thalach"]      # same as app.py
    row["bp_chol_index"] = row["trestbps"] * row["chol"] / 1000.0
    prob = float(_pipeline().predict_proba(pd.DataFrame([row]))[0, 1])
    return {"probability_of_disease": round(prob, 3), "threshold": threshold,
            "flag": "high risk" if prob >= threshold else "low risk"}


@tool
def predict_risk(patient_json: str) -> str:
    """Predict heart disease risk with the trained model. Input: a JSON object with
    age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal."""
    try:
        return json.dumps(predict(json.loads(patient_json)))
    except json.JSONDecodeError:
        return json.dumps({"error": "input must be a JSON object"})


@tool
def search_knowledge(query: str) -> str:
    """Search the project's knowledge base (feature meanings, model card, heart health
    documents). Use it for any question about what a feature means, how the model works
    or medical background. Returns passages with their source file."""
    hits = retriever.search(query)
    return "\n\n".join(f"[{src}] {text}" for src, text, _ in hits)


@tool
def dataset_stats(column: str) -> str:
    """Summary statistics for one column of the training dataset, split by target
    (0 = no disease, 1 = disease). Use for questions like 'average cholesterol of patients'."""
    df = _data()
    if column not in df.columns:
        return f"unknown column; choose from {list(df.columns)}"
    return df.groupby("target")[column].describe().round(2).to_string()


ALL_TOOLS = [predict_risk, search_knowledge, dataset_stats]
