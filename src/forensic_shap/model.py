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
from forensic_shap.intervals import crash_bootstrap, crash_mean

SETTING = Setting(
    features=codes.FEATURES,
    tiers=[codes.BACKGROUND, codes.SUBSTANCES],
    scales={
        "age": Number(10),
        "sex": Exact(),
        "hour": Number(3, period=24),
        "vehicle_type": Exact(),
        "alcohol": Number(40),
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
    """A fitted model of recorded driving errors, split into early, middle and late trees.

    Explaining asks it millions of near-identical questions. Trees only see which side of each
    threshold a value falls on, so every distinct combination is computed once and remembered.
    """

    def __init__(self, booster: lgb.Booster, params: dict):
        self.booster = booster
        self.params = params
        self.cuts = np.linspace(0, booster.num_trees(), STAGES + 1).round().astype(int)
        # LightGBM stores the requested tree range on the booster, so threads must take turns.
        self.turn = Lock()
        splits = booster.trees_to_dataframe().dropna(subset=["split_feature"])
        self.thresholds = [
            np.unique(splits.loc[splits["split_feature"] == name, "threshold"].astype(float))
            for name in booster.feature_name()
        ]
        # One cell between each pair of thresholds, and one for a missing value.
        self.shape = tuple(len(t) + 2 for t in self.thresholds)
        cells = int(np.prod(self.shape, dtype=np.int64))
        self.known = np.zeros(cells, dtype=bool)
        self.answers = np.empty((cells, STAGES))

    def __call__(self, rows: np.ndarray) -> np.ndarray:
        """Log-odds added by each boosting stage."""
        cell = np.zeros(len(rows), dtype=np.int64)
        for column, thresholds in enumerate(self.thresholds):
            value = rows[:, column]
            position = np.searchsorted(thresholds, value, side="left")
            position[np.isnan(value)] = len(thresholds) + 1
            cell = cell * self.shape[column] + position
        with self.turn:
            new = np.flatnonzero(~self.known[cell])
            if len(new):
                wanted, first = np.unique(cell[new], return_index=True)
                self.answers[wanted] = self._ask_trees(rows[new[first]])
                self.known[wanted] = True
        return self.answers[cell]

    def _ask_trees(self, rows: np.ndarray) -> np.ndarray:
        # Waking every core for a handful of rows costs more than it saves.
        threads = 1 if len(rows) < 2000 else 0
        stages = [
            self.booster.predict(
                rows,
                raw_score=True,
                start_iteration=int(a),
                num_iteration=int(b - a),
                num_threads=threads,
            )
            for a, b in zip(self.cuts[:-1], self.cuts[1:], strict=True)
        ]
        return np.column_stack([np.asarray(stage) for stage in stages])

    def log_odds(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict(rows, raw_score=True))

    def probability(self, rows: np.ndarray) -> np.ndarray:
        return np.asarray(self.booster.predict(rows))


def encode(cohort: pd.DataFrame) -> np.ndarray:
    """The model's inputs, and nothing else: one column per feature in `codes.FEATURES`.

    Alcohol is in whole thousandths. With fractions such as 0.212, the SHAP library rounds tree
    thresholds differently from LightGBM and can send a driver down the wrong branch.
    """
    order = {name: i for i, name in enumerate(codes.VEHICLE_TYPES)}
    return (
        cohort[codes.FEATURES]
        .assign(
            vehicle_type=cohort["vehicle_type"].map(order),
            alcohol=(cohort["alcohol"] * 1000).round(),
        )
        .to_numpy(dtype=float)
    )


def crash_ids(cohort: pd.DataFrame) -> np.ndarray:
    """Case numbers repeat between years, so a crash is a year and a case."""
    return (cohort["year"] * 10_000_000 + cohort["case"]).to_numpy()


def train(x: np.ndarray, y: np.ndarray, crashes: np.ndarray, grid: dict = GRID) -> ErrorModel:
    """Fit on the given drivers. Settings are chosen with folds that keep each crash whole."""
    folds = list(GroupKFold(5).split(x, y, crashes))
    tried: list[tuple[float, int, dict]] = []
    for values in product(*grid.values()):
        settings = FIXED | dict(zip(grid, values, strict=True))
        history = lgb.cv(
            settings,
            lgb.Dataset(x, y, free_raw_data=False),
            MAX_TREES,
            folds=folds,
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        losses = np.asarray(history["valid binary_logloss-mean"])
        tried.append((float(losses.min()), len(losses), settings))
    _, trees, settings = min(tried, key=lambda t: t[0])
    return ErrorModel(lgb.train(settings, lgb.Dataset(x, y), trees), settings | {"trees": trees})


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.asarray(roc_auc_score(y, p)))


def measure(model: ErrorModel, cohort: pd.DataFrame, label: str) -> dict:
    """Accuracy on drivers the model never saw, with intervals from resampling whole crashes."""
    y, p = cohort[label].to_numpy(), model.probability(encode(cohort))
    crashes = crash_ids(cohort)
    bins = np.clip((p * 10).astype(int), 0, 9)
    return {
        "drivers": len(cohort),
        "error_rate": crash_bootstrap(lambda i: float(y[i].mean()), crashes),
        "auc": crash_bootstrap(lambda i: _auc(y[i], p[i]), crashes),
        "log_loss": crash_bootstrap(lambda i: float(log_loss(y[i], p[i], labels=[0, 1])), crashes),
        "log_loss_without_model": log_loss(y, np.full(len(y), y.mean()), labels=[0, 1]),
        "calibration": [
            {
                "predicted": float(p[bins == b].mean()),
                "observed": crash_mean(y[bins == b].astype(float), crashes[bins == b]),
                "drivers": int((bins == b).sum()),
            }
            for b in np.unique(bins)
        ],
    }
