"""Predict failures. Train on earlier units, test on later ones, as a factory would."""
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def time_split(df: pd.DataFrame, train_share: float = 0.7) -> tuple:
    cut = int(len(df) * train_share)
    return df.iloc[:cut], df.iloc[cut:]


def evaluate(df: pd.DataFrame, sensors: list) -> pd.DataFrame:
    train, test = time_split(df)
    k = min(40, len(sensors))
    models = {
        "logistic_regression": LogisticRegression(class_weight="balanced", C=0.1, max_iter=5000),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
            random_state=0, n_jobs=-1),
    }
    top = max(1, len(test) // 10)
    rows = []
    for name, clf in models.items():
        # every step is fitted on the training rows only, to avoid leakage
        pipe = make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(),
                             StandardScaler(), SelectKBest(f_classif, k=k), clf)
        pipe.fit(train[sensors], train["fail"])
        score = pipe.predict_proba(test[sensors])[:, 1]
        flagged = test["fail"].to_numpy()[score.argsort()[::-1][:top]]
        rows.append({
            "model": name,
            "test_units": len(test),
            "test_fails": int(test["fail"].sum()),
            "roc_auc": roc_auc_score(test["fail"], score),
            "pr_auc": average_precision_score(test["fail"], score),
            "pr_auc_random": test["fail"].mean(),
            "fails_caught_in_top_10pct": int(flagged.sum()),
        })
    return pd.DataFrame(rows)
