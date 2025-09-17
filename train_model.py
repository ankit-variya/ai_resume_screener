import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.base import BaseEstimator, TransformerMixin
import joblib
from utils import prepare_feature_row
from custom_transformers import (
    TextFeatureExtractor,
    select_combined_text,
    select_numeric_cols,
)


# ------------- Custom transformer to create numeric features from dataframe -------------
# class TextFeatureExtractor(BaseEstimator, TransformerMixin):
#     """
#     Input: df with columns ['resume_text','job_description']
#     Output: dict of numeric features + combined_text
#     """

#     def fit(self, X, y=None):
#         return self

#     def transform(self, X):
#         # X is a DataFrame or numpy structured array
#         features = []
#         for i in range(len(X)):
#             resume = X.iloc[i]["resume_text"]
#             jd = X.iloc[i]["job_description"]
#             feat = prepare_feature_row(resume, jd)
#             features.append(feat)
#         # return DataFrame-like structure
#         df = pd.DataFrame(features)
#         return df


# ------------- Load data -------------
df = pd.read_csv("data/resumes_sample.csv")

# Keep only needed columns (ensure they exist)
df = df[["resume_text", "job_description", "label"]]

# Encode labels to numeric
label_map = {"Reject": 0, "Maybe": 1, "Hire": 2}
df["label_num"] = df["label"].map(label_map)

# ------------- Build pipeline -------------
text_extractor = TextFeatureExtractor()


# Transformer to select combined_text column
# def select_combined_text(X):
#     return X["combined_text"].values


# def select_numeric_cols(X):
#     return X[["years_experience", "education_level", "skill_match_fraction"]].values


tfidf = TfidfVectorizer(ngram_range=(1, 2), max_features=5000)

from sklearn.preprocessing import FunctionTransformer

combined_text_selector = FunctionTransformer(select_combined_text, validate=False)
numeric_selector = FunctionTransformer(select_numeric_cols, validate=False)


# combined_text_selector = FunctionTransformer(
#     lambda X: select_combined_text(X), validate=False
# )
# numeric_selector = FunctionTransformer(lambda X: select_numeric_cols(X), validate=False)

# Full pipeline: first extract features, then apply TF-IDF to combined_text and scale numeric features
from sklearn.pipeline import FeatureUnion

full_pipeline = Pipeline(
    [
        ("extract", text_extractor),
        (
            "features",
            FeatureUnion(
                transformer_list=[
                    (
                        "tfidf",
                        Pipeline(
                            [("select_text", combined_text_selector), ("tfidf", tfidf)]
                        ),
                    ),
                    (
                        "numeric",
                        Pipeline(
                            [
                                ("select_num", numeric_selector),
                                ("scale", StandardScaler()),
                            ]
                        ),
                    ),
                ]
            ),
        ),
    ]
)

# Transform dataset
X_full = full_pipeline.fit_transform(df)
y = df["label_num"].values

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_full, y, test_size=0.2, random_state=42
)
# stratify=y if len(np.unique(y)) > 1 else None,
# Choose model
model = LogisticRegression(max_iter=1000)  # interpretable, good baseline
# model = RandomForestClassifier(n_estimators=200, random_state=42)

# Fit
model.fit(X_train, y_train)

# Eval
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save pipeline + model
joblib.dump(
    {"full_pipeline": full_pipeline, "model": model, "label_map": label_map},
    "resume_screener_joblib.pkl",
)

print("Saved trained pipeline + model -> resume_screener_joblib.pkl")

# ------------- Optional: show top TF-IDF tokens for positive class (for logistic regression) -------------
try:
    if hasattr(model, "coef_"):
        inv_label_map = {v: k for k, v in label_map.items()}
        # feature names: tfidf features + numeric names
        tfidf_feat_names = (
            full_pipeline.named_steps["features"]
            .transformer_list[0][1]
            .named_steps["tfidf"]
            .get_feature_names_out()
        )
        numeric_names = ["years_experience", "education_level", "skill_match_fraction"]
        feature_names = list(tfidf_feat_names) + numeric_names
        coefs = model.coef_  # shape (n_classes, n_features)
        for i, class_name in inv_label_map.items():
            top_idx = np.argsort(coefs[i])[-10:][::-1]
            print(f"Top positive features for class {class_name}:")
            for idx in top_idx:
                if idx < len(tfidf_feat_names):
                    print("  TFIDF:", feature_names[idx])
                else:
                    print("  NUMERIC:", feature_names[idx])
except Exception as e:
    print("Explainability skip:", e)
