"""Explains real drivers with both methods and reports where they agree and disagree."""

import os
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from forensic_shap import codes
from forensic_shap.explain import Explanation, Method, explain, tree_shap, tree_shap_by_path
from forensic_shap.intervals import crash_bootstrap, crash_mean
from forensic_shap.model import SETTING, ErrorModel, crash_ids, encode

COLUMN = {name: i for i, name in enumerate(codes.FEATURES)}
CLASSICAL, OURS = "classical", "bio_inspired"
# Two contributions further apart than this would be read differently on a chart.
VISIBLE_DIFFERENCE = 0.1
REFERENCE = 10_000
# Causal ordering alone asks the model about every reference driver, which is slow.
CAUSAL_ORDER_REFERENCE = 2000
SEEDS = 5


def has_substance(cohort: pd.DataFrame, name: str) -> np.ndarray:
    if name == "alcohol":
        return ~(cohort["alcohol"] == 0).to_numpy()
    return (cohort[name] == 1).to_numpy()


def explain_year(
    model: ErrorModel, training: pd.DataFrame, cohort: pd.DataFrame, seed: int = 0
) -> tuple[dict[str, np.ndarray], Explanation]:
    """Both explanations of every driver, against reference drivers from the training years."""
    drivers = encode(cohort)
    reference = encode(training.sample(min(REFERENCE, len(training)), random_state=seed))
    ours = explain(model, drivers, reference, Method.BIO_INSPIRED, SETTING, seed=seed)
    parts = np.array_split(drivers, os.cpu_count() or 1)
    work = [delayed(tree_shap)(model.booster, part, reference) for part in parts if len(part)]
    classical = np.concatenate(list(Parallel(n_jobs=-1)(work)))  # type: ignore[arg-type]
    return {CLASSICAL: classical, OURS: ours.contributions}, ours


def compare(cohort: pd.DataFrame, credit: dict[str, np.ndarray]) -> dict:
    """The two explanations, by substance group and by crash type."""
    single = (cohort["crash_type"] == "single").to_numpy()
    groups = {"all": np.ones(len(cohort), dtype=bool), "single": single, "multi": ~single}
    return {
        group: {
            name: _among(cohort, credit, name, members & has_substance(cohort, name))
            for name in codes.SUBSTANCES
        }
        for group, members in groups.items()
    }


def _among(
    cohort: pd.DataFrame, credit: dict[str, np.ndarray], name: str, members: np.ndarray
) -> dict:
    """Contributions of one substance among drivers who had it."""
    j = COLUMN[name]
    return _compare_pair(
        credit[CLASSICAL][members, j], credit[OURS][members, j], crash_ids(cohort)[members]
    )


def _compare_pair(classical: np.ndarray, ours: np.ndarray, crashes: np.ndarray) -> dict:
    if not len(classical):
        return {"drivers": 0}
    apart = np.abs(ours - classical)
    return {
        "drivers": len(classical),
        CLASSICAL: crash_mean(classical, crashes),
        OURS: crash_mean(ours, crashes),
        "difference": crash_mean(ours - classical, crashes),
        "visibly_different": crash_mean((apart > VISIBLE_DIFFERENCE).astype(float), crashes),
    }


def combinations_table(cohort: pd.DataFrame, credit: dict[str, np.ndarray]) -> list[dict]:
    """Drivers with two substances, most surprising pairs first."""
    table = []
    for a, b in combinations(codes.SUBSTANCES, 2):
        has_a, has_b = has_substance(cohort, a), has_substance(cohort, b)
        both = has_a & has_b
        if both.sum() < 2:
            continue
        table.append(
            {
                "pair": [a, b],
                "times_chance": crash_bootstrap(
                    lambda i, a=has_a, b=has_b: float(
                        (a & b)[i].mean() / (a[i].mean() * b[i].mean())
                    ),
                    crash_ids(cohort),
                ),
                a: _among(cohort, credit, a, both),
                b: _among(cohort, credit, b, both),
            }
        )
    return sorted(table, key=lambda row: -row["times_chance"]["estimate"])


def strongest_substance_changes(cohort: pd.DataFrame, credit: dict[str, np.ndarray]) -> dict:
    """How often the methods name a different leading substance, among drivers with two or more."""
    present = np.column_stack([has_substance(cohort, s) for s in codes.SUBSTANCES])
    several = present.sum(axis=1) >= 2
    columns = [COLUMN[s] for s in codes.SUBSTANCES]
    top = {
        m: np.where(present, c[:, columns], -np.inf).argmax(axis=1)[several]
        for m, c in credit.items()
    }
    differs = (top[CLASSICAL] != top[OURS]).astype(float)
    return {"drivers": int(several.sum()), "share": crash_mean(differs, crash_ids(cohort)[several])}


def cannabis_by_thc(cohort: pd.DataFrame, credit: dict[str, np.ndarray]) -> dict:
    """The model only sees "cannabis", so equal credit means it cannot tell past use from recent."""
    kinds = {k: (cohort["thc"] == k).to_numpy() for k in ("active", "past_use_only")}
    result: dict = {k: _among(cohort, credit, "cannabis", who) for k, who in kinds.items()}
    if all(who.any() for who in kinds.values()):
        active, past = kinds.values()
        result["active_minus_past"] = {
            m: crash_bootstrap(
                lambda i, c=c[:, COLUMN["cannabis"]]: float(
                    c[i][active[i]].mean() - c[i][past[i]].mean()
                ),
                crash_ids(cohort),
            )
            for m, c in credit.items()
        }
    return result


def drinking_among_alike(cohort: pd.DataFrame) -> dict[str, float]:
    """Share who drank among people of similar age, sex, time and vehicle to each driver."""
    drank = pd.Series(has_substance(cohort, "alcohol"), index=cohort.index, dtype=float)
    ages = pd.cut(cohort["age"], [0, 25, 35, 45, 60, 130])
    alike = drank.groupby(
        [ages, cohort["sex"], cohort["hour"] // 4, cohort["vehicle_type"]], observed=True
    ).transform("mean")
    return {
        "to_drinkers": float(alike[drank == 1].mean()),
        "to_non_drinkers": float(alike[drank == 0].mean()),
    }


def checks(model: ErrorModel, training: pd.DataFrame, cohort: pd.DataFrame) -> dict:
    """Do totals add up, and do answers stay put when other reference drivers are drawn?"""
    sample = cohort.sample(min(500, len(cohort)), random_state=0)
    drivers, log_odds = encode(sample), model.log_odds(encode(sample))
    reference = encode(training.sample(min(REFERENCE, len(training)), random_state=0))
    off = {}
    parts = {}
    for method in (
        Method.CAUSAL_ORDER,
        Method.REALISTIC,
        Method.BIO_INSPIRED,
        Method.ORIGINAL_FORMULA,
    ):
        people = reference[:CAUSAL_ORDER_REFERENCE] if method is Method.CAUSAL_ORDER else reference
        result = explain(model, drivers, people, method, SETTING, donors=200)
        total = result.baseline + result.contributions.sum(axis=1)
        gap = np.abs(total - log_odds)
        off[method.value] = {"mean": float(gap.mean()), "largest": float(gap.max())}
        parts[method.value] = result.contributions
    parts[CLASSICAL] = tree_shap(model.booster, drivers, reference)
    parts["classical_by_path"] = tree_shap_by_path(model.booster, drivers)

    spread = {}
    repeats = [explain_year(model, training, sample, seed)[0] for seed in range(SEEDS)]
    for method in (CLASSICAL, OURS):
        values = np.stack([r[method] for r in repeats])
        spread[method] = dict(
            zip(codes.FEATURES, values.std(axis=0, ddof=1).mean(axis=0).tolist(), strict=True)
        )
    drank = has_substance(sample, "alcohol")
    gaps = [(r[OURS] - r[CLASSICAL])[drank, COLUMN["alcohol"]].mean() for r in repeats]
    return {
        "drivers": len(sample),
        "alcohol_gap_by_comparison_group": [float(g) for g in gaps],
        "additivity_error": off,
        "typical_change_between_seeds": spread,
        "mean_size_by_method": {
            m: dict(zip(codes.FEATURES, np.abs(c).mean(axis=0).tolist(), strict=True))
            for m, c in parts.items()
        },
    }


def overall_importance(credit: dict[str, np.ndarray], crashes: np.ndarray) -> dict:
    return {
        m: {name: crash_mean(np.abs(c[:, j]), crashes) for name, j in COLUMN.items()}
        for m, c in credit.items()
    }


def by_stage(ours: Explanation) -> dict[str, list[float]]:
    """Average size of each feature's contribution in the early, middle and late trees."""
    sizes = np.abs(ours.by_stage).mean(axis=0)
    return dict(zip(codes.FEATURES, sizes.tolist(), strict=True))


def example_drivers(
    model: ErrorModel, cohort: pd.DataFrame, credit: dict[str, np.ndarray], ours: Explanation
) -> list[dict]:
    """A varied set of drivers for the website, with nothing that points to a person or crash."""
    present = {s: has_substance(cohort, s) for s in codes.SUBSTANCES}
    count = np.sum(list(present.values()), axis=0)
    known = cohort[codes.FEATURES].notna().all(axis=1).to_numpy()
    wanted = [("No substance found", count == 0)]
    wanted += [(f"Only {s}", present[s] & (count == 1)) for s in codes.SUBSTANCES]
    wanted += [
        (f"{a.capitalize()} and {b}", present[a] & present[b] & (count == 2))
        for a, b in combinations(codes.SUBSTANCES, 2)
    ]
    wanted += [("Three or more substances", count >= 3)]
    rng = np.random.default_rng(0)
    probability = model.probability(encode(cohort))
    examples = []
    for title, members in wanted:
        pool = np.flatnonzero(members & known)
        for i in rng.choice(pool, min(2, len(pool)), replace=False):
            row = cohort.iloc[i]
            decade = int(row["age"] // 10 * 10)
            examples.append(
                {
                    "title": title,
                    "age": "under 20" if decade < 20 else f"{decade} to {decade + 9}",
                    "sex": "female" if row["sex"] == 1 else "male",
                    "time": _time_of_day(int(row["hour"])),
                    "vehicle": row["vehicle_type"],
                    "alcohol": float(row["alcohol"]),
                    "found": [s for s in codes.SUBSTANCES if present[s][i]],
                    "probability": float(probability[i]),
                    "driving_error": bool(row["driving_error"]),
                    CLASSICAL: credit[CLASSICAL][i].tolist(),
                    OURS: credit[OURS][i].tolist(),
                    "stages": ours.by_stage[i].tolist(),
                }
            )
    return examples


def _time_of_day(hour: int) -> str:
    return ["night", "morning", "afternoon", "evening"][hour // 6]
