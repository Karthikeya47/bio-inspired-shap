"""Splits a model's prediction into one contribution per feature, classical or bio-inspired.

Every method here asks the same question of many *coalitions*: what does the model expect when only
these features of the driver are known? The methods differ in two choices:

- which orders of learning the features count (any order, or causes before effects), and
- who fills in the unknown features (anyone, or drivers who resemble this one).

See ADR 0002 for why orders are restricted instead of weights being rescaled.
"""

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from math import factorial

import lightgbm as lgb
import numpy as np
import shap

# Rows in, one column of log-odds per boosting stage out. Columns sum to the prediction.
StagedModel = Callable[[np.ndarray], np.ndarray]


class Method(Enum):
    CLASSICAL = "classical"
    CAUSAL_ORDER = "causal_order"
    REALISTIC = "realistic"
    BIO_INSPIRED = "bio_inspired"
    ORIGINAL_FORMULA = "original_formula"


@dataclass(frozen=True)
class Exact:
    """Two people are alike only when the values are equal."""


@dataclass(frozen=True)
class Number:
    """Two people are alike when the values are close, compared with `scale`."""

    scale: float
    period: float | None = None


@dataclass(frozen=True)
class Setting:
    """The features, their causal order (causes first), and what makes two people alike."""

    features: list[str]
    tiers: list[list[str]]
    scales: dict[str, Exact | Number]


@dataclass(frozen=True)
class Explanation:
    baseline: float
    by_stage: np.ndarray  # driver, feature, stage

    @property
    def contributions(self) -> np.ndarray:
        return self.by_stage.sum(axis=2)


# Distance for a mismatch on an exact feature: far larger than any ordinary numeric gap.
MISMATCH = 1e4
# How strongly the original formula trusts coalition partners with no causal link to the feature.
UNLINKED_PLAUSIBILITY = 0.1


def explain(
    model: StagedModel,
    drivers: np.ndarray,
    reference: np.ndarray,
    method: Method,
    setting: Setting,
    donors: int = 300,
    seed: int = 0,
    threads: int | None = None,
) -> Explanation:
    """Explain each driver against a reference population.

    With realistic sampling, the `donors` most similar reference people fill in unknown features.
    Otherwise the whole reference does, whoever the driver is.
    """
    realistic = method in {Method.REALISTIC, Method.BIO_INSPIRED, Method.ORIGINAL_FORMULA}
    weights = _credit_weights(method, setting)
    coalitions = [int(c) for c in np.flatnonzero(np.any(weights != 0, axis=0))]
    reference = np.random.default_rng(seed).permutation(reference)
    baseline = model(reference).mean(axis=0)
    everything = (1 << len(setting.features)) - 1

    def explain_block(block: np.ndarray) -> np.ndarray:
        distances = _distances(block, reference, setting) if realistic else None
        credit = np.zeros((len(block), len(setting.features), len(baseline)))
        for coalition in coalitions:
            if coalition == 0:
                value = np.broadcast_to(baseline, (len(block), len(baseline)))
            elif coalition == everything:
                value = model(block)
            else:
                known = _members(coalition, len(setting.features))
                value = _expected_output(model, block, reference, known, distances, donors)
            credit += weights[:, coalition][None, :, None] * value[:, None, :]
        return credit

    blocks = np.array_split(drivers, max(1, len(drivers) // 64))
    with ThreadPoolExecutor(threads) as pool:
        by_stage = np.concatenate(list(pool.map(explain_block, blocks)))
    return Explanation(baseline=float(baseline.sum()), by_stage=by_stage)


def tree_shap(booster: lgb.Booster, drivers: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Classical SHAP from the standard library: the same values as Method.CLASSICAL, but fast."""
    # Without an explicit limit the library silently keeps only 100 reference people.
    everyone = shap.maskers.Independent(reference, max_samples=len(reference))
    explainer = shap.TreeExplainer(booster, everyone, feature_perturbation="interventional")
    return np.asarray(explainer.shap_values(drivers))


def tree_shap_by_path(booster: lgb.Booster, drivers: np.ndarray) -> np.ndarray:
    """The library's default shortcut, filling unknown features from the trees' own counts."""
    return np.asarray(booster.predict(drivers, pred_contrib=True))[:, :-1]


def _expected_output(
    model: StagedModel,
    drivers: np.ndarray,
    reference: np.ndarray,
    known: list[int],
    distances: np.ndarray | None,
    donors: int,
) -> np.ndarray:
    """What the model expects when only the `known` features of each driver are fixed."""
    if distances is None or donors >= len(reference):
        rows = np.broadcast_to(reference, (len(drivers), *reference.shape)).copy()
    else:
        # The reference is shuffled, so people who are equally alike are chosen at random.
        gap = distances[known].sum(axis=0)
        rows = reference[np.argpartition(gap, donors - 1, axis=1)[:, :donors]]
    rows[:, :, known] = drivers[:, None, known]
    out = model(rows.reshape(-1, rows.shape[-1]))
    return out.reshape(len(drivers), rows.shape[1], -1).mean(axis=1)


def _distances(drivers: np.ndarray, reference: np.ndarray, setting: Setting) -> np.ndarray:
    """How unlike each driver and reference person are, per feature: feature, driver, person."""
    out = np.empty((len(setting.features), len(drivers), len(reference)), dtype=np.float32)
    for i, name in enumerate(setting.features):
        mine, theirs = drivers[:, i, None], reference[None, :, i]
        scale = setting.scales[name]
        with np.errstate(invalid="ignore"):
            gap = np.abs(mine - theirs)
            if isinstance(scale, Exact):
                unlike = np.where(gap == 0, 0.0, MISMATCH)
            else:
                if scale.period is not None:
                    gap = np.minimum(gap, scale.period - gap)
                unlike = (gap / scale.scale) ** 2
        # Missing is alike to missing, and unlike any known value.
        one_missing = np.isnan(mine) != np.isnan(theirs)
        both_missing = np.isnan(mine) & np.isnan(theirs)
        out[i] = np.where(one_missing, MISMATCH, np.where(both_missing, 0.0, unlike))
    return out


def _credit_weights(method: Method, setting: Setting) -> np.ndarray:
    """The weight of every coalition's value in every feature's contribution: feature, coalition."""
    position = {name: i for i, name in enumerate(setting.features)}
    n = len(setting.features)
    weights = np.zeros((n, 1 << n))
    causal = method in {Method.CAUSAL_ORDER, Method.BIO_INSPIRED}
    tiers = setting.tiers if causal else [setting.features]
    earlier = 0
    for tier in tiers:
        players = [position[name] for name in tier]
        for player in players:
            others = [p for p in players if p != player]
            before = [
                sum(1 << o for k, o in enumerate(others) if s >> k & 1)
                for s in range(1 << len(others))
            ]
            share = np.array(
                [factorial(b.bit_count()) * factorial(len(others) - b.bit_count()) for b in before],
                dtype=float,
            )
            if method is Method.ORIGINAL_FORMULA:
                share *= [_plausibility(player, b, setting) for b in before]
            share /= share.sum()
            for b, w in zip(before, share, strict=True):
                weights[player, earlier | b | 1 << player] += w
                weights[player, earlier | b] -= w
        earlier |= sum(1 << p for p in players)
    return weights


def _plausibility(player: int, coalition: int, setting: Setting) -> float:
    """The original formula's causal weight: partners without a causal link count for little."""
    tier_of = {name: t for t, tier in enumerate(setting.tiers) for name in tier}
    mine = tier_of[setting.features[player]]
    partners = _members(coalition, len(setting.features))
    unlinked = sum(tier_of[setting.features[p]] == mine for p in partners)
    return UNLINKED_PLAUSIBILITY**unlinked


def _members(coalition: int, n: int) -> list[int]:
    return [i for i in range(n) if coalition >> i & 1]
