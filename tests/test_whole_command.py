"""Seam 1, from raw files to the results file, in a small world where alcohol causes errors."""

import json
import re
from pathlib import Path

import numpy as np
import pytest
from fars_files import BLOOD, Driver, write_year

from forensic_shap import codes
from forensic_shap.cli import main
from forensic_shap.website import build_page


def small_world(year: int, crashes: int, rng: np.random.Generator) -> list[Driver]:
    drivers = []
    for case in range(1, crashes + 1):
        for vehicle in range(1, rng.integers(1, 3) + 1):
            drunk, drug = rng.random() < 0.4, rng.random() < 0.3
            erred = rng.random() < (0.9 if drunk else 0.3)
            # Cannabis, stimulant, opioid, sedative. Some drivers take the last two together.
            by_group = [605, 417, 151, 300] if year < 2022 else [5060, 3053, 1059, 2005]
            findings = [1]
            if drug:
                findings = by_group[2:] if rng.random() < 0.3 else [int(rng.choice(by_group))]
            drivers.append(
                Driver(
                    case=case,
                    vehicle=int(vehicle),
                    age=int(rng.integers(18, 80)),
                    sex=int(rng.integers(1, 3)),
                    hour=int(rng.integers(0, 24)),
                    body=int(rng.choice([4, 14, 34, 66, 80])),
                    alcohol=int(rng.integers(80, 250)) if drunk else 0,
                    drugs=[(BLOOD, code) for code in findings],
                    factors=[38 if erred else 0],
                )
            )
    return drivers


@pytest.fixture(scope="module")
def outputs(tmp_path_factory) -> Path:
    data, out = tmp_path_factory.mktemp("data"), tmp_path_factory.mktemp("out")
    rng = np.random.default_rng(0)
    for year in (2021, 2022, 2023, 2024):
        write_year(data, year, small_world(year, 400, rng))
    common = ["--data", str(data), "--out", str(out), "--any-count"]
    years = ["--years", "2021", "2022", "2023", "2024"]
    main(["all", *common, *years, "--datasets", "2", "--people", "1500"])
    return out


@pytest.fixture(scope="module")
def results(outputs) -> dict:
    return json.loads((outputs / "results.json").read_text("utf-8"))


def test_the_website_holds_every_result_and_needs_no_internet(outputs, results):
    page = (outputs / "website.html").read_text("utf-8")
    inside = re.search(r'<script type="application/json" id="results">(.*?)</script>', page, re.S)
    assert inside and json.loads(inside.group(1)) == results
    assert not re.search(r"https?://|@import|<link|\ssrc=", page)


def test_the_website_never_says_a_drug_caused_a_crash():
    page = build_page({}).lower()
    assert not re.search(r"caused? the crash|caused? crashes|at fault|guilty|culpable", page)


def test_the_model_learns_the_rule_and_is_measured_on_years_it_never_saw(results):
    years = results["real_drivers"]["driving_error"]["years"]
    assert set(years) == {"2023", "2024"}
    auc = years["2023"]["accuracy"]["auc"]
    assert 0.7 < auc["low"] < auc["estimate"] < auc["high"] < 0.95


def test_both_explanations_credit_alcohol_in_a_world_where_alcohol_matters(results):
    table = results["real_drivers"]["driving_error"]["years"]["2023"]["substances"]["all"]
    for method in ("classical", "bio_inspired"):
        assert table["alcohol"][method]["low"] > 0.5
        assert abs(table["cannabis"][method]["estimate"]) < 0.3


def test_crash_types_split_every_driver_once(results):
    tables = results["real_drivers"]["driving_error"]["years"]["2023"]["substances"]
    for name in codes.SUBSTANCES:
        parts = tables["single"][name]["drivers"] + tables["multi"][name]["drivers"]
        assert parts == tables["all"][name]["drivers"]


def test_only_the_original_formula_misses_the_total(results):
    errors = results["real_drivers"]["driving_error"]["years"]["2023"]["checks"]["additivity_error"]
    assert errors.pop("original_formula")["largest"] > 0.01
    assert all(e["largest"] < 1e-6 for e in errors.values())


def test_examples_add_up_and_carry_nothing_that_identifies_a_person(results):
    assert results["examples"]
    for example in results["examples"]:
        assert not {"case", "vehicle_number", "year", "date", "state", "hour"} & set(example)
        assert isinstance(example["age"], str)
        assert len(example["classical"]) == len(example["bio_inspired"]) == len(codes.FEATURES)


def test_known_answer_reports_every_scenario_with_its_expectation(results):
    scenarios = {s["name"]: s for s in results["known_answer"]}
    assert len(scenarios) == 5
    assert all(s["expected"] and s["winner"] for s in scenarios.values())
    assert all("bio_inspired" in s["error"] for s in scenarios.values())


def test_inputs_hold_no_impairment_record_speeding_or_crash_type():
    assert codes.FEATURES == [
        "age",
        "sex",
        "hour",
        "vehicle_type",
        "alcohol",
        "cannabis",
        "stimulants",
        "opioids",
        "sedatives",
    ]
    assert not set(codes.DRIVING_ERRORS) & codes.IMPAIRMENT_FACTORS
