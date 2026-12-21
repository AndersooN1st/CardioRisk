"""Small, regularized candidates, trained without over- or undersampling."""

from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES, SEED

REGULARIZATION = (0.001, 0.01, 0.1)
FULL = [f"LR-{c}" for c in REGULARIZATION]


def candidates():
    def logistic(c):
        return LogisticRegression(C=c, solver="lbfgs", tol=1e-8, max_iter=500)

    def pipeline(clf):
        return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), clf)

    yield "Prior", FEATURES[:2], DummyClassifier(strategy="prior")
    for name, count in (("AgeSex", 2), ("Exam", 6), ("Chol", 7)):
        yield name, FEATURES[:count], pipeline(logistic(0.01))
    for name, c in zip(FULL, REGULARIZATION):
        yield name, FEATURES, pipeline(logistic(c))
    yield (
        "Forest",
        FEATURES,
        pipeline(
            RandomForestClassifier(
                n_estimators=180,
                max_depth=3,
                min_samples_leaf=55,
                random_state=SEED,
            )
        ),
    )
    yield (
        "MLP",
        FEATURES,
        pipeline(
            MLPClassifier(
                hidden_layer_sizes=(4,),
                activation="tanh",
                solver="lbfgs",
                alpha=10,
                max_iter=1000,
                random_state=SEED,
            )
        ),
    )


def export(fit, name):
    imp, scale, reg = fit.steps
    return {
        "name": name,
        "medians": imp[1].statistics_.tolist(),
        "center": scale[1].mean_.tolist(),
        "coef": (reg[1].coef_[0] / scale[1].scale_).tolist(),
        "base": float(reg[1].intercept_[0]),
    }
