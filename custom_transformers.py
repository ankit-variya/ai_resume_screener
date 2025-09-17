from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd
from utils import prepare_feature_row


class TextFeatureExtractor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        features = []
        for i in range(len(X)):
            resume = X.iloc[i]["resume_text"]
            jd = X.iloc[i]["job_description"]
            feat = prepare_feature_row(resume, jd)
            features.append(feat)
        return pd.DataFrame(features)


# Safe functions (not lambdas)
def select_combined_text(X):
    return X["combined_text"].values


def select_numeric_cols(X):
    return X[["years_experience", "education_level", "skill_match_fraction"]].values
