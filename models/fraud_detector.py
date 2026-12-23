"""Boosted-tree fraud model: train on the earliest period, score everything."""
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

import config
from models.features import CATEGORICAL, FEATURES


class FraudModel:
    def __init__(self, classifier, categories, background):
        self.classifier = classifier
        self.categories = categories      # merchant categories seen in training
        self.background = background      # encoded training rows, the baseline for explanations
        self.sklearn_version = sklearn.__version__

    def encode(self, features: pd.DataFrame) -> np.ndarray:
        x = features[FEATURES].copy()
        codes = {name: i for i, name in enumerate(self.categories)}
        for column in CATEGORICAL:
            x[column] = x[column].map(codes)  # unseen category becomes NaN, i.e. missing
        return x.to_numpy(dtype=float)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.classifier.predict_proba(self.encode(features))[:, 1]

    def log_odds(self, matrix: np.ndarray) -> np.ndarray:
        return self.classifier.decision_function(matrix)


def train(features: pd.DataFrame, labels, seed=0) -> FraudModel:
    """Fit on the rows given; the caller passes the training period only."""
    categories = sorted(features["merchant_category"].unique())
    classifier = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=40, l2_regularization=1.0,
        categorical_features=[f in CATEGORICAL for f in FEATURES],
        early_stopping=False, random_state=seed)
    model = FraudModel(classifier, categories, None)
    matrix = model.encode(features)
    classifier.fit(matrix, np.asarray(labels))
    rng = np.random.default_rng(seed)
    model.background = matrix[rng.choice(len(matrix), min(100, len(matrix)), replace=False)]
    return model


def save(model: FraudModel, path=None):
    joblib.dump(model, path or config.model_path())


def load() -> FraudModel:
    path = config.model_path()
    if not path.exists():
        raise FileNotFoundError(f"No model at {path}. Build it with: python run.py --rebuild")
    # Only ever a file this project wrote: joblib files can execute code when loaded.
    try:
        model = joblib.load(path)
    except Exception as error:
        raise RuntimeError(f"Could not load {path}. Rebuild with: python run.py --rebuild") from error
    if model.sklearn_version != sklearn.__version__:
        raise RuntimeError(f"Model was built with scikit-learn {model.sklearn_version}, "
                           f"installed is {sklearn.__version__}. Run: python run.py --rebuild")
    return model
