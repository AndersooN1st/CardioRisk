"""Candidates for a fixed ten-year cumulative incidence prediction."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lifelines import CoxPHFitter
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import DEMOGRAPHICS, EXAM, FEATURES, LABS, SEED


@dataclass(frozen=True)
class Candidate:
    name: str
    kind: str
    parameter: object = None
    cols: tuple = tuple(FEATURES)

    def fit(self, x, outcomes):
        features = x[list(self.cols)]
        if self.kind == "cox":
            return CompetingCox().fit(features, outcomes)
        if self.kind == "dummy":
            estimator = DummyClassifier(strategy="prior")
        elif self.kind == "lr":
            estimator = LogisticRegression(
                C=self.parameter, max_iter=1000, tol=1e-8, random_state=SEED
            )
        elif self.kind == "rf":
            estimator = RandomForestClassifier(
                n_estimators=250,
                max_depth=5,
                min_samples_leaf=30,
                n_jobs=1,
                random_state=SEED,
            )
        elif self.kind == "cat":
            estimator = CatBoostClassifier(
                iterations=100,
                depth=3,
                learning_rate=0.05,
                l2_leaf_reg=5,
                verbose=False,
                random_seed=SEED,
                thread_count=1,
                allow_writing_files=False,
            )
        elif self.kind == "mlp":
            estimator = MLPClassifier(
                hidden_layer_sizes=self.parameter,
                activation="relu",
                alpha=1,
                learning_rate_init=0.003,
                batch_size=128,
                max_iter=300,
                n_iter_no_change=12,
                random_state=SEED,
            )
        else:
            raise ValueError(self.kind)
        return make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), estimator
        ).fit(features, outcomes.status.eq(1).astype(int).to_numpy())


CANDIDATES = [
    Candidate("Prior", "dummy"),
    Candidate("AgeSex", "lr", 0.1, tuple(DEMOGRAPHICS)),
    Candidate("Exam", "lr", 0.1, tuple(EXAM)),
    Candidate("Chol", "lr", 0.1, tuple(EXAM + LABS[:1])),
    *(Candidate(f"LR-{c}", "lr", c) for c in (0.01, 0.1, 1)),
    Candidate("Forest", "rf"),
    Candidate("CatBoost", "cat"),
    Candidate("MLP-8", "mlp", (8,)),
    Candidate("MLP-16x8", "mlp", (16, 8)),
    Candidate("Cox-pair", "cox"),
]


class CompetingCox:
    """Pair of cause-specific hazards, integrated to cumulative incidence.

    Each time step uses a piecewise constant hazard increment. Survival decreases
    with both hazards; only the share due to the target contributes to its risk.
    """

    def fit(self, x, outcomes):
        self.pre = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
        frame = pd.DataFrame(self.pre.fit_transform(x))
        frame.columns = [f"x{i}" for i in range(frame.shape[1])]
        self.names = frame.columns.tolist()
        frame["days"] = outcomes.days.to_numpy()
        self.models = []
        for cause in (1, 2):
            frame["event"] = outcomes.status.eq(cause).to_numpy()
            cox = CoxPHFitter(penalizer=0.01).fit(
                frame, duration_col="days", event_col="event"
            )
            self.models.append(cox)
        return self

    def predict_proba(self, x):
        frame = pd.DataFrame(self.pre.transform(x), columns=self.names)
        inc = []
        for model in self.models:
            h0 = model.baseline_hazard_.iloc[:, 0].to_numpy()
            relative = model.predict_partial_hazard(frame).to_numpy()
            inc.append(relative[:, None] * h0)
        h = inc[0] + inc[1]
        share = np.divide(inc[0], h, out=np.zeros_like(h), where=h > 0)
        before = np.exp(-(np.cumsum(h, axis=1) - h))
        p = (before * (-np.expm1(-h)) * share).sum(axis=1)
        return np.column_stack([1 - p, p])
