"""The known-answer test: explain synthetic drivers whose true contributions we wrote ourselves.

Every scenario has one property that follows from its rule, whichever method is used. The property,
the expected outcome and the threshold for calling a winner were fixed before the first run.
"""

import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
from scipy.stats import wilcoxon

from forensic_shap import codes
from forensic_shap.explain import Method, explain, tree_shap, tree_shap_by_path
from forensic_shap.model import FIXED, SETTING, ErrorModel

COLUMN = {name: i for i, name in enumerate(codes.FEATURES)}
SUBSTANCE_COLUMNS = [COLUMN[name] for name in codes.SUBSTANCES]

CLASSICAL, BY_PATH = "classical", "classical_by_path"
METHODS = [
    CLASSICAL,
    BY_PATH,
    "causal_order",
    "realistic",
    "bio_inspired",
    "original_formula",
]
# A difference must be statistically clear and at least this large, in log-odds, to name a winner.
SMALLEST_MEANINGFUL_GAP = 0.02

Rule = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class Scenario:
    name: str
    title: str
    correct: str
    expected: str
    rule: Rule
    score: Callable[[np.ndarray, np.ndarray, Rule, np.ndarray], float]
    who: Callable[[np.ndarray], np.ndarray]
    population: Callable[[np.ndarray, np.random.Generator], np.ndarray] = lambda x, rng: x


def col(x: np.ndarray, name: str) -> np.ndarray:
    return x[:, COLUMN[name]]


def _background(x: np.ndarray) -> np.ndarray:
    night = (col(x, "hour") >= 21) | (col(x, "hour") <= 4)
    return 0.6 * (col(x, "age") < 30) + 0.5 * night


def _additive(x: np.ndarray) -> np.ndarray:
    return (
        _background(x)
        + 0.005 * col(x, "alcohol")
        + 0.4 * col(x, "cannabis")
        + 0.8 * col(x, "stimulants")
        + 0.6 * col(x, "opioids")
        + 1.0 * col(x, "sedatives")
        - 0.6
    )


def _harmless_companion(x: np.ndarray) -> np.ndarray:
    return _background(x) + 0.005 * col(x, "alcohol") + 1.5 * col(x, "opioids") - 0.6


def _shared_cause(x: np.ndarray) -> np.ndarray:
    return 2 * _background(x) - 0.8


def _only_together(x: np.ndarray) -> np.ndarray:
    return _background(x) + 2.5 * col(x, "opioids") * col(x, "sedatives") - 0.3


def _error_against_rule(credit, drivers, rule, reference) -> float:
    """In an additive world each contribution is the substance's effect, minus its average."""
    errors = []
    for j in SUBSTANCE_COLUMNS:
        without = drivers.copy()
        without[:, j] = 0
        typical = reference.copy()
        typical[:, j] = 0
        truth = (rule(drivers) - rule(without)) - (rule(reference) - rule(typical)).mean()
        errors.append(np.abs(credit[:, j] - truth))
    return float(np.mean(errors))


def _credit_to(name: str):
    return lambda credit, drivers, rule, reference: float(np.abs(credit[:, COLUMN[name]]).mean())


def _unequal_split(credit, drivers, rule, reference) -> float:
    return float(np.abs(credit[:, COLUMN["opioids"]] - credit[:, COLUMN["sedatives"]]).mean())


def _shuffle_columns(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.column_stack([rng.permutation(x[:, j]) for j in range(x.shape[1])])


def _never_both(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return x[(col(x, "cannabis") == 0) | (col(x, "stimulants") == 0)]


SCENARIOS = [
    Scenario(
        name="independent",
        title="Independent substances, simple rule",
        correct="Contributions match the rule",
        expected="All methods do well",
        rule=_additive,
        score=_error_against_rule,
        who=lambda x: np.ones(len(x), dtype=bool),
        population=_shuffle_columns,
    ),
    Scenario(
        name="harmless_companion",
        title="Harmless substance often taken with a harmful one",
        correct="The harmless substance (sedatives) gets no credit",
        expected="Classical wins: realistic sampling leaks credit to the companion",
        rule=_harmless_companion,
        score=_credit_to("sedatives"),
        who=lambda x: col(x, "sedatives") == 1,
    ),
    Scenario(
        name="shared_cause",
        title="Age and time of day drive both substance use and errors",
        correct="The harmless substance (cannabis) gets no credit",
        expected="Causal ordering repairs the leak from realistic sampling; classical does well",
        rule=_shared_cause,
        score=_credit_to("cannabis"),
        who=lambda x: col(x, "cannabis") == 1,
    ),
    Scenario(
        name="impossible_combination",
        title="Two models that differ only on a combination no driver has",
        correct="Both models get the same explanation",
        expected="Bio-inspired wins: realistic sampling never asks about impossible drivers",
        rule=_additive,
        score=lambda credit, drivers, rule, reference: float("nan"),  # compares two models instead
        who=lambda x: (col(x, "cannabis") == 1) | (col(x, "stimulants") == 1),
        population=_never_both,
    ),
    Scenario(
        name="only_together",
        title="Two substances that matter only together",
        correct="Opioids and sedatives get equal credit",
        expected="All methods do well",
        rule=_only_together,
        score=_unequal_split,
        who=lambda x: (col(x, "opioids") == 1) & (col(x, "sedatives") == 1),
    ),
]


def run(
    cohort: np.ndarray, datasets: int = 30, people: int = 20_000, explained: int = 60
) -> list[dict]:
    """Score every method on every scenario. `cohort` supplies realistic people to draw from."""
    complete = cohort[~np.isnan(cohort).any(axis=1)]
    jobs = [(which, seed) for which in range(len(SCENARIOS)) for seed in range(datasets)]
    # Each worker handles one dataset on one core, which is far faster than sharing the cores.
    workers = max(1, (os.cpu_count() or 2) // 2)
    before = os.environ.get("OMP_NUM_THREADS")
    os.environ["OMP_NUM_THREADS"] = "1"
    try:
        with ProcessPoolExecutor(
            workers, initializer=_start_worker, initargs=(complete, people, explained)
        ) as pool:
            runs = list(pool.map(_work, jobs))
    finally:
        del os.environ["OMP_NUM_THREADS"]
        if before is not None:
            os.environ["OMP_NUM_THREADS"] = before
    results = []
    for which, scenario in enumerate(SCENARIOS):
        mine = [run for run, (w, _) in zip(runs, jobs, strict=True) if w == which]
        results.append(_summarise(scenario, mine))
        print(f"  {scenario.name}: {results[-1]['winner']}", flush=True)
    return results


_shared: dict = {}


def _start_worker(cohort: np.ndarray, people: int, explained: int) -> None:
    _shared.update(cohort=cohort, people=people, explained=explained)


def _work(job: tuple[int, int]) -> dict:
    which, seed = job
    return _one_dataset(SCENARIOS[which], seed=seed, **_shared)


def _one_dataset(
    scenario: Scenario, cohort: np.ndarray, seed: int, people: int, explained: int
) -> dict:
    rng = np.random.default_rng(seed)
    everyone = scenario.population(cohort[rng.integers(0, len(cohort), 2 * people)], rng)
    training, unseen = everyone[:people], everyone[people:]
    drivers = unseen[scenario.who(unseen)][:explained]
    reference = training[: max(len(training) // 4, 50)]
    if scenario.name == "impossible_combination":
        return {"score": _disagreement(drivers, reference, seed)}

    chance = 1 / (1 + np.exp(-scenario.rule(training)))
    errors = (rng.random(len(training)) < chance).astype(int)
    settings = FIXED | {"num_leaves": 7, "min_data_in_leaf": 100, "learning_rate": 0.05}
    model = ErrorModel(lgb.train(settings, lgb.Dataset(training, errors), 150), settings)

    credit = {
        CLASSICAL: tree_shap(model.booster, drivers, reference[:500]),
        BY_PATH: tree_shap_by_path(model.booster, drivers),
    }
    for method in (
        Method.CAUSAL_ORDER,
        Method.REALISTIC,
        Method.BIO_INSPIRED,
        Method.ORIGINAL_FORMULA,
    ):
        people_to_ask = reference[:500] if method is Method.CAUSAL_ORDER else reference
        result = explain(
            model, drivers, people_to_ask, method, SETTING, donors=200, seed=seed, threads=1
        )
        credit[method.value] = result.contributions
        if method is Method.ORIGINAL_FORMULA:
            total = result.baseline + result.contributions.sum(axis=1)
            gap = float(np.abs(total - model.log_odds(drivers)).mean())

    # What each family of methods would say if it could see the rule itself.
    def rule(x: np.ndarray) -> np.ndarray:
        return scenario.rule(x)[:, None]

    target = {
        "average_driver": explain(
            rule, drivers, reference[:200], Method.CLASSICAL, SETTING, threads=1
        ),
        "similar_drivers": explain(
            rule, drivers, reference, Method.BIO_INSPIRED, SETTING, donors=200, threads=1
        ),
    }
    return {
        "score": {
            m: scenario.score(c, drivers, scenario.rule, reference) for m, c in credit.items()
        },
        "secondary": {
            name: {
                m: float(np.abs(c - t.contributions)[:, SUBSTANCE_COLUMNS].mean())
                for m, c in credit.items()
            }
            for name, t in target.items()
        },
        "original_formula_gap": gap,
    }


def _disagreement(drivers: np.ndarray, reference: np.ndarray, seed: int) -> dict[str, float]:
    """How much explanations change when only the model's view of impossible drivers changes."""

    def plain(x: np.ndarray) -> np.ndarray:
        return _additive(x)[:, None]

    def odd(x: np.ndarray) -> np.ndarray:
        return plain(x) + 3 * (col(x, "cannabis") * col(x, "stimulants"))[:, None]

    score = {}
    for method in Method:
        fixed = method in {Method.CLASSICAL, Method.CAUSAL_ORDER}
        people = reference[:500] if fixed else reference
        one, two = (
            explain(
                m, drivers, people, method, SETTING, donors=200, seed=seed, threads=1
            ).contributions
            for m in (plain, odd)
        )
        score[method.value] = float(np.abs(one - two)[:, SUBSTANCE_COLUMNS].mean())
    return score


def _summarise(scenario: Scenario, runs: list[dict]) -> dict:
    scores = {m: np.array([r["score"][m] for r in runs]) for m in METHODS if m in runs[0]["score"]}
    against_classical = {m: _paired(s, scores[CLASSICAL]) for m, s in scores.items()}
    del against_classical[CLASSICAL]
    comparison = against_classical["bio_inspired"]
    clear = comparison["p_value"] < 0.05 and abs(comparison["gap"]) >= SMALLEST_MEANINGFUL_GAP
    winner = "tie" if not clear else ("bio_inspired" if comparison["gap"] < 0 else CLASSICAL)
    summary = {
        "name": scenario.name,
        "title": scenario.title,
        "correct": scenario.correct,
        "expected": scenario.expected,
        "datasets": len(runs),
        "error": {m: _mean_with_interval(s) for m, s in scores.items()},
        "minus_classical": against_classical,
        "winner": winner,
    }
    if "secondary" in runs[0]:
        summary["secondary"] = {
            name: {
                m: _mean_with_interval(np.array([r["secondary"][name][m] for r in runs]))
                for m in METHODS
            }
            for name in ("average_driver", "similar_drivers")
        }
        summary["original_formula_gap"] = _mean_with_interval(
            np.array([r["original_formula_gap"] for r in runs])
        )
    return summary


def _paired(ours: np.ndarray, theirs: np.ndarray) -> dict[str, float]:
    gap = ours - theirs
    spread = gap.std(ddof=1) if len(gap) > 1 else 0.0
    same = np.allclose(gap, 0)
    return {
        "gap": float(gap.mean()),
        **{k: v for k, v in _mean_with_interval(gap).items() if k != "estimate"},
        "p_value": 1.0 if same else float(wilcoxon(ours, theirs).pvalue),  # type: ignore[union-attr]
        "effect_size": 0.0 if same or spread == 0 else float(gap.mean() / spread),
    }


def _mean_with_interval(values: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(0)
    draws = values[rng.integers(0, len(values), (2000, len(values)))].mean(axis=1)
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"estimate": float(values.mean()), "low": float(low), "high": float(high)}
