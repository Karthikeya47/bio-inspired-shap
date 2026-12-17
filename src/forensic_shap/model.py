"""Trains the one model that both explanation methods explain, and measures it on unseen years."""

from itertools import product
from threading import Lock

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from forensic_shap import codes
from forensic_shap.explain import Exact, Number, Setting
from forensic_shap.intervals import crash_bootstrap

SETTING = Setting(
    features=codes.FEATURES,
    tiers=[codes.BACKGROUND, codes.SUBSTANCES],
    scales={
        "age": Number(10),
        "sex": Exact(),
        "hour": Number(3, period=24),
        "vehicle_type": Exact(),
        "alcohol": Number(0.04),
        "cannabis": Exact(),
        "stimulants": Exact(),
        "opioids": Exact(),
        "sedatives": Exact(),
    },
)

FIXED = {
    "objective": "binary",
    "verbose": -1,
    "seed": 0,
    "deterministic": True,
    "force_col_wise": True,
}
GRID = {"num_leaves": [7, 15, 31], "min_data_in_leaf": [50, 200], "learning_rate": [0.03]}
MAX_TREES = 1500
STAGES = 3


class ErrorModel:
    """A fitted model of recorded driving errors, split into early, middle and late trees."""

    def __init__(self, booster: lgb.Booster, params: dict):
        self.booster = booster
        self.params = params
        # LightGBM stores the requested tree range on the booster, so threads must take turns.
        self.turn = Lock()
        self.cuts = np.linspace(0, booster.num_trees(), STAGES + 1).round().astype(int)

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        """Log-odds added by each boosting stage."""
        with self.turn:
            stages = [
                self.booster.predict(
                    rows, raw_score=True, start_iteration=int(a), num_iteration=int(b - a)
                )
                for a, b in zip(self.cuts[:-1], self.cuts[1:], strict=True)
            ]
        return np.column_stack([np.asarray(stage) for stage in stages])

    def log_odds(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict(rows, raw_score=True))

    def probability(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict(rows))


def encode(cohort: pd.DataFrame) -> np.ndarray:
    """The model's inputs, and nothing else: one column per feature in `codes.FEATURES`."""
    order = {name: i for i, name in enumerate(codes.VEHICLE_TYPES)}
    return (
        cohort[codes.FEATURES]
        .assign(vehicle_type=cohort["vehicle_type"].map(order))
        .to_numpy(dtype=float)
    )


def crash_ids(cohort: pd.DataFrame) -> np.ndarray:
    """Case numbers repeat between years, so a crash is a year and a case."""
    return (cohort["year"] * 10_000_000 + cohort["case"]).to_numpy()


def train(cohort: pd.DataFrame, label: str, params: dict | None = None) -> ErrorModel:
    """Fit on the given drivers. Settings are chosen with folds that keep each crash whole."""
    x, y = encode(cohort), cohort[label].to_numpy()
    if params is None:
        folds = list(GroupKFold(5).split(x, y, crash_ids(cohort)))
        tried = []
        for values in product(*GRID.values()):
            choice = FIXED | dict(zip(GRID, values, strict=True))
            history = lgb.cv(
                choice,
                lgb.Dataset(x, y, free_raw_data=False),
                MAX_TREES,
                folds=folds,
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            losses = history["valid binary_logloss-mean"]
            tried.append((min(losses), len(losses), choice))
        _, trees, choice = min(tried, key=lambda t: t[0])
        params = choice | {"num_trees": trees}
    trees = params["num_trees"]
    settings = {k: v for k, v in params.items() if k != "num_trees"}
    return ErrorModel(lgb.train(settings, lgb.Dataset(x, y), trees), params)


def measure(model: ErrorModel, cohort: pd.DataFrame, label: str) -> dict:
    """Accuracy on drivers the model never saw, with intervals from resampling whole crashes."""
    y, p = cohort[label].to_numpy(), model.probability(encode(cohort))
    crashes = crash_ids(cohort)
    bins = np.clip((p * 10).astype(int), 0, 9)
    return {
        "drivers": len(cohort),
        "error_rate": crash_bootstrap(lambda i: y[i].mean(), crashes),
        "auc": crash_bootstrap(lambda i: roc_auc_score(y[i], p[i]), crashes),
        "log_loss": crash_bootstrap(lambda i: log_loss(y[i], p[i], labels=[0, 1]), crashes),
        "log_loss_without_model": log_loss(y, np.full(len(y), y.mean()), labels=[0, 1]),
        "calibration": [
            {
                "predicted": float(p[bins == b].mean()),
                "observed": float(y[bins == b].mean()),
                "drivers": int((bins == b).sum()),
            }
            for b in np.unique(bins)
        ],
    }
