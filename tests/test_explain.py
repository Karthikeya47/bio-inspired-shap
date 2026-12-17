"""Seam 2: a model and drivers in, contributions out.

Expected values come from a separate, slow calculation: walk through every allowed order of the
features and average what each one adds.
"""

from itertools import permutations, product

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from forensic_shap import codes
from forensic_shap.explain import Exact, Method, Number, Setting, explain, tree_shap
from forensic_shap.model import SETTING as MODEL_SETTING
from forensic_shap.model import ErrorModel, encode

# Two background factors, then two substances.
SETTING = Setting(
    features=["night", "age", "drug_a", "drug_b"],
    tiers=[["night", "age"], ["drug_a", "drug_b"]],
    scales={"night": Exact(), "age": Number(5), "drug_a": Exact(), "drug_b": Exact()},
)
ADDITIVE = [Method.CLASSICAL, Method.CAUSAL_ORDER, Method.REALISTIC, Method.BIO_INSPIRED]


def two_stage_model(x: np.ndarray) -> np.ndarray:
    night, age, a, b = x.T
    return np.column_stack([0.5 * night + a * b, 0.02 * age * a - 0.3 * b])


def people(n: int, seed: int = 0) -> np.ndarray:
    """Drug use is more common at night, and drug B mostly follows drug A."""
    rng = np.random.default_rng(seed)
    night = rng.random(n) < 0.4
    age = rng.choice([20.0, 50.0], n)
    a = rng.random(n) < np.where(night, 0.6, 0.2)
    b = rng.random(n) < np.where(a, 0.7, 0.1)
    return np.column_stack([night, age, a, b]).astype(float)


def by_walking_every_order(x, orders, expected_output) -> np.ndarray:
    credit = np.zeros(len(x))
    for order in orders:
        known: list[int] = []
        for feature in order:
            before = expected_output(x, known)
            known = [*known, feature]
            credit[feature] += expected_output(x, known) - before
    return credit / len(orders)


ALL_ORDERS = list(permutations(range(4)))
CAUSAL_ORDERS = [(*p, *q) for p, q in product(permutations([0, 1]), permutations([2, 3]))]


@pytest.mark.parametrize(
    "method,orders", [(Method.CLASSICAL, ALL_ORDERS), (Method.CAUSAL_ORDER, CAUSAL_ORDERS)]
)
def test_independent_sampling_matches_brute_force(method, orders):
    reference, drivers = people(60, seed=1), people(5, seed=2)

    def expected_output(x, known):
        mixed = reference.copy()
        mixed[:, known] = x[known]
        return two_stage_model(mixed).sum(axis=1).mean()

    result = explain(two_stage_model, drivers, reference, method, SETTING)
    for driver, contributions in zip(drivers, result.contributions, strict=True):
        brute = by_walking_every_order(driver, orders, expected_output)
        np.testing.assert_allclose(contributions, brute, atol=1e-9)


@pytest.mark.parametrize(
    "method,orders", [(Method.REALISTIC, ALL_ORDERS), (Method.BIO_INSPIRED, CAUSAL_ORDERS)]
)
def test_realistic_sampling_matches_brute_force_over_lookalikes(method, orders):
    reference = people(40_000, seed=1)
    drivers = np.array([[1, 20, 1, 1], [0, 50, 0, 1], [1, 50, 0, 0]], dtype=float)

    def expected_output(x, known):
        alike = reference[(reference[:, known] == x[known]).all(axis=1)]
        return two_stage_model(alike).sum(axis=1).mean()

    result = explain(two_stage_model, drivers, reference, method, SETTING, donors=1500)
    for driver, contributions in zip(drivers, result.contributions, strict=True):
        brute = by_walking_every_order(driver, orders, expected_output)
        np.testing.assert_allclose(contributions, brute, atol=0.05)


@pytest.mark.parametrize("method", ADDITIVE)
def test_contributions_add_up_exactly(method):
    drivers = people(20, seed=3)
    result = explain(two_stage_model, drivers, people(500), method, SETTING, donors=50)
    total = result.baseline + result.contributions.sum(axis=1)
    np.testing.assert_allclose(total, two_stage_model(drivers).sum(axis=1), atol=1e-9)


def test_the_original_rescaled_formula_does_not_add_up():
    drivers = people(20, seed=3)
    result = explain(
        two_stage_model, drivers, people(500), Method.ORIGINAL_FORMULA, SETTING, donors=50
    )
    total = result.baseline + result.contributions.sum(axis=1)
    assert np.abs(total - two_stage_model(drivers).sum(axis=1)).max() > 0.05


@pytest.mark.parametrize("method", ADDITIVE)
def test_stages_sum_to_the_whole_for_every_feature(method):
    drivers = people(10, seed=4)
    result = explain(two_stage_model, drivers, people(500), method, SETTING, donors=50)
    assert result.by_stage.shape == (10, 4, 2)
    np.testing.assert_allclose(result.by_stage.sum(axis=2), result.contributions, atol=1e-12)


def test_classical_matches_the_shap_library_on_a_real_tree_model():
    x = people(800, seed=5)
    y = np.random.default_rng(5).random(800) < 1 / (1 + np.exp(-two_stage_model(x).sum(axis=1)))
    booster = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(x, y), 20)
    reference, drivers = x[:300], x[300:320]
    ours = explain(ErrorModel(booster, {}), drivers, reference, Method.CLASSICAL, SETTING)
    np.testing.assert_allclose(
        ours.contributions, tree_shap(booster, drivers, reference), atol=1e-6
    )


def test_a_missing_value_is_explained_like_any_other():
    drivers = people(5, seed=6)
    drivers[0, 1] = np.nan
    reference = people(500)
    reference[:50, 1] = np.nan

    def model(x):
        return np.nan_to_num(x, nan=35.0).sum(axis=1, keepdims=True)

    result = explain(model, drivers, reference, Method.BIO_INSPIRED, SETTING, donors=50)
    assert np.isfinite(result.contributions).all()


def test_realistic_sampling_ignores_what_a_model_thinks_of_impossible_people():
    """Nobody takes both drugs here, so a model's opinion of doing so should not matter."""
    reference = people(20_000, seed=11)
    reference = reference[(reference[:, 2] == 0) | (reference[:, 3] == 0)]
    drivers = reference[:50]

    def plain(x):
        return (x[:, 2] + 0.5 * x[:, 3])[:, None]

    def odd(x):
        return plain(x) + 3 * (x[:, 2] * x[:, 3])[:, None]

    def change(method):
        one, two = (
            explain(m, drivers, reference, method, SETTING, donors=200) for m in (plain, odd)
        )
        return np.abs(one.contributions - two.contributions).max()

    assert change(Method.BIO_INSPIRED) < 1e-12
    assert change(Method.REALISTIC) < 1e-12
    assert change(Method.CLASSICAL) > 0.1


def test_a_staged_tree_model_gives_the_same_explanation_every_time():
    """LightGBM mixes up tree ranges when threads ask for different ones at the same moment."""
    x = people(2000, seed=7)
    y = np.random.default_rng(7).random(2000) < 1 / (1 + np.exp(-two_stage_model(x).sum(axis=1)))
    booster = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(x, y), 90)
    model = ErrorModel(booster, {})
    drivers = people(640, seed=8)
    first, second = (
        explain(model, drivers, x, Method.BIO_INSPIRED, SETTING, donors=100) for _ in range(2)
    )
    np.testing.assert_array_equal(first.by_stage, second.by_stage)
    total = first.baseline + first.contributions.sum(axis=1)
    np.testing.assert_allclose(total, model.log_odds(drivers), atol=1e-9)


def test_remembered_answers_equal_the_tree_library():
    x = people(3000, seed=9)
    x[:, 1] = np.random.default_rng(9).uniform(16, 90, 3000)
    x[::50, 1] = np.nan
    y = np.random.default_rng(9).random(3000) < 1 / (1 + np.exp(-0.03 * (np.nan_to_num(x[:, 1]))))
    booster = lgb.train({"objective": "binary", "verbose": -1}, lgb.Dataset(x, y), 60)
    model = ErrorModel(booster, {})
    unseen = people(3000, seed=10)
    unseen[:, 1] = np.random.default_rng(10).uniform(10, 100, 3000)
    unseen[::40, 1] = np.nan
    for rows in (x, unseen, x):  # the third pass is answered from memory
        np.testing.assert_allclose(model(rows).sum(axis=1), model.log_odds(rows), atol=1e-9)


def test_the_library_agrees_when_alcohol_falls_exactly_on_a_threshold():
    """Thresholds sit halfway between training levels, where the library used to misroute people."""

    def drivers_with(levels: np.ndarray) -> np.ndarray:
        cohort = pd.DataFrame({name: np.zeros(len(levels)) for name in codes.FEATURES})
        return encode(cohort.assign(vehicle_type="car", alcohol=levels))

    learned = np.tile(np.arange(0, 400, 2) / 1000, 5)
    x = drivers_with(learned)
    y = np.random.default_rng(0).random(len(x)) < learned * 2
    settings = {"objective": "binary", "verbose": -1, "min_data_in_leaf": 5}
    booster = lgb.train(settings, lgb.Dataset(x, y), 100)
    model, reference = ErrorModel(booster, {}), x[::7]
    halfway = drivers_with(np.arange(1, 399, 2) / 1000)
    credit = explain(model, halfway, reference, Method.CLASSICAL, MODEL_SETTING).contributions
    np.testing.assert_allclose(tree_shap(booster, halfway, reference), credit, atol=1e-6)
