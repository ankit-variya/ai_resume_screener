from fastapi import FastAPI, HTTPException, Form
from pydantic import BaseModel
from custom_transformers import (
    TextFeatureExtractor,
    select_combined_text,
    select_numeric_cols,
)

import joblib
import numpy as np
from utils import prepare_feature_row

app = FastAPI(title="AI Resume Screener")

# load model + pipeline
obj = joblib.load("resume_screener_joblib.pkl")
pipeline = obj["full_pipeline"]
model = obj["model"]
label_map = obj["label_map"]
inv_label_map = {v: k for k, v in label_map.items()}


class PredictRequest(BaseModel):
    resume_text: str
    job_description: str


@app.post("/predict")
def predict(data: PredictRequest):
    # Build temporary dataframe-like object for pipeline.extract step
    import pandas as pd

    df = pd.DataFrame(
        [{"resume_text": data.resume_text, "job_description": data.job_description}]
    )
    try:
        X = pipeline.transform(df)
        probs = model.predict_proba(X)[0] if hasattr(model, "predict_proba") else None
        pred_num = model.predict(X)[0]
        pred_label = inv_label_map.get(pred_num, str(pred_num))

        # Simple explainability: show top contributing tokens if logistic regression
        explanation = {}
        try:
            if hasattr(model, "coef_"):
                tfidf_feat_names = (
                    pipeline.named_steps["features"]
                    .transformer_list[0][1]
                    .named_steps["tfidf"]
                    .get_feature_names_out()
                )
                numeric_names = [
                    "years_experience",
                    "education_level",
                    "skill_match_fraction",
                ]
                feature_names = list(tfidf_feat_names) + numeric_names
                coefs = model.coef_
                class_idx = pred_num
                # compute contribution = feature_value * coef
                # get feature vector (dense)
                x_dense = X.toarray() if hasattr(X, "toarray") else X
                contrib = x_dense[0] * coefs[class_idx]
                top_idx = np.argsort(contrib)[-10:][::-1]
                important = []
                for idx in top_idx:
                    if idx < len(tfidf_feat_names):
                        important.append(
                            ("token", feature_names[idx], float(contrib[idx]))
                        )
                    else:
                        important.append(
                            ("numeric", feature_names[idx], float(contrib[idx]))
                        )
                explanation["top_contributors"] = important
        except Exception as e:
            explanation["error"] = str(e)

        return {
            "prediction": pred_label,
            "prediction_num": int(pred_num),
            "probabilities": list(map(float, probs)) if probs is not None else None,
            "explanation": explanation,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def root():
    return {"status": "AI Resume Screener up"}
