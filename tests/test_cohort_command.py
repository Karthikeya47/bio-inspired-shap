"""Seam 1: FARS files in, cohort out."""

from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from fars_files import BLOOD, URINE, Driver, write_year

from forensic_shap import codes
from forensic_shap.cli import main


def cohort_from(tmp_path: Path, year: int, drivers: list[Driver]) -> pd.DataFrame:
    data, out = tmp_path / "data", tmp_path / "out"
    write_year(data, year, drivers)
    main(["cohort", "--data", str(data), "--out", str(out), "--years", str(year), "--any-count"])
    return pd.read_csv(out / "cohort.csv").set_index("case")


def test_only_drivers_who_died_at_the_scene_with_known_blood_results_are_kept(tmp_path):
    cohort = cohort_from(
        tmp_path,
        2022,
        [
            Driver(case=1),
            Driver(case=2, injury=3),  # survived
            Driver(case=3, death_at_scene=0),  # died later
            Driver(case=4, drugs=[(BLOOD, 0)]),  # not tested
            Driver(case=5, drugs=[(BLOOD, 9997)]),  # tested, result unknown
            Driver(case=6, drugs=[(URINE, 5060)]),  # urine only
            Driver(case=7, alcohol=996),  # alcohol not tested
            Driver(case=8, alcohol=998),  # alcohol positive, amount unknown
        ],
    )
    assert list(cohort.index) == [1, 8]
    assert cohort["alcohol"].isna().to_dict() == {1: False, 8: True}


@pytest.mark.parametrize("year,untested", [(2019, 95), (2019, 997), (2019, 999), (2023, 9995)])
def test_untested_is_missing_in_both_code_schemes(tmp_path, year, untested):
    cohort = cohort_from(tmp_path, year, [Driver(case=1), Driver(case=2, drugs=[(1, untested)])])
    assert list(cohort.index) == [1]


@pytest.mark.parametrize(
    "year,code,group",
    [
        (2018, 605, "cannabis"),
        (2018, 417, "stimulants"),
        (2018, 151, "opioids"),
        (2018, 300, "sedatives"),
        (2024, 5062, "cannabis"),
        (2024, 3022, "stimulants"),
        (2024, 1136, "opioids"),
        (2024, 2001, "sedatives"),
    ],
)
def test_findings_map_to_the_same_group_before_and_after_2022(tmp_path, year, code, group):
    row = cohort_from(tmp_path, year, [Driver(case=1, drugs=[(BLOOD, code)])]).loc[1]
    flags = {g: row[g] for g in ["cannabis", "stimulants", "opioids", "sedatives"]}
    assert flags == {g: int(g == group) for g in flags}


@pytest.mark.parametrize(
    "year,code",
    [
        (2018, 348),
        (2022, 2132),
        (2022, 6001),
        (2022, 3026),
        (2022, 3034),
        (2022, 2131),
        (2022, 9998),
    ],
    ids=["midazolam-old", "midazolam", "ketamine", "caffeine", "cotinine", "heart-drug", "unknown"],
)
def test_medic_drugs_and_everyday_substances_belong_to_no_group(tmp_path, year, code):
    row = cohort_from(tmp_path, year, [Driver(case=1, drugs=[(BLOOD, code)])]).loc[1]
    assert [row[g] for g in ["cannabis", "stimulants", "opioids", "sedatives"]] == [0, 0, 0, 0]


def test_a_urine_finding_does_not_flag_a_driver_whose_blood_is_negative(tmp_path):
    row = cohort_from(tmp_path, 2022, [Driver(case=1, drugs=[(BLOOD, 1), (URINE, 5060)])]).loc[1]
    assert row.to_dict()["cannabis"] == 0


@pytest.mark.parametrize("year", [2018, 2019, 2020, 2024])
def test_recorded_driving_errors_are_found_wherever_the_year_stores_them(tmp_path, year):
    cohort = cohort_from(
        tmp_path,
        year,
        [
            Driver(case=1, factors=[0]),
            Driver(case=2, factors=[87, 38]),  # icy road, and failure to yield
            Driver(case=3, speeding=3),
            Driver(case=4, speeding=9),  # unknown if speeding
        ],
    )
    assert cohort["driving_error"].to_dict() == {1: 0, 2: 1, 3: 1, 4: 0}


@pytest.mark.parametrize("year", codes.YEARS)
@pytest.mark.parametrize("code", [4, 60, 87, 80, 16, 19])
def test_impairment_and_circumstance_codes_are_not_driving_errors(tmp_path, year, code):
    cohort = cohort_from(tmp_path, year, [Driver(case=1, factors=[code])])
    assert list(cohort["driving_error"]) == [0]


@pytest.mark.parametrize("year", codes.YEARS)
def test_records_of_suspected_impairment_never_change_the_cohort(tmp_path, year):
    sober = Driver(case=1, factors=[38])
    suspected = replace(
        sober,
        reported_drinking=1,
        reported_drugs=1,
        impairment=[9],
        violations=[1, 7, 9, 11, 19],
    )
    plain = cohort_from(tmp_path / "plain", year, [sober])
    reported = cohort_from(tmp_path / "reported", year, [suspected])
    pd.testing.assert_frame_equal(plain, reported)
    assert not set(plain.columns) & codes.IMPAIRMENT_FIELDS


def test_the_strict_label_ignores_careless_and_reckless(tmp_path):
    cohort = cohort_from(
        tmp_path, 2022, [Driver(case=1, factors=[6]), Driver(case=2, factors=[36, 38])]
    )
    assert list(cohort["driving_error"]) == [1, 1]
    assert list(cohort["driving_error_strict"]) == [0, 1]


@pytest.mark.parametrize("year", codes.YEARS)
def test_background_factors_and_alcohol_are_decoded(tmp_path, year):
    cohort = cohort_from(
        tmp_path,
        year,
        [
            Driver(case=1, age=33, sex=2, hour=23, body=80, alcohol=152),
            Driver(case=2, age=999, sex=9, hour=99, body=14),
            Driver(case=3, body=66),
            Driver(case=3, vehicle=2, body=34),
        ],
    )
    first = cohort.iloc[0]
    assert (first["age"], first["sex"], first["hour"]) == (33, 1, 23)
    assert first["alcohol"] == pytest.approx(0.152)
    assert list(cohort.iloc[1][["age", "sex", "hour"]].isna()) == [True, True, True]
    assert list(cohort["vehicle_type"]) == ["motorcycle", "suv", "heavy", "pickup_van"]
    assert list(cohort["crash_type"]) == ["single", "single", "multi", "multi"]


def test_wrong_driver_counts_stop_the_run(tmp_path):
    write_year(tmp_path / "data", 2022, [Driver(case=1)])
    with pytest.raises(SystemExit, match="2022"):
        main(
            ["cohort", "--data", str(tmp_path / "data"), "--out", str(tmp_path), "--years", "2022"]
        )
