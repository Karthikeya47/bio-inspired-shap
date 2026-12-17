"""Turns raw FARS archives into one row per deceased driver (see ADR 0001)."""

import re
import zipfile
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from forensic_shap import codes

# Counted separately from this code, straight from the published files.
EXPECTED_DRIVERS = {
    2018: 8832,
    2019: 8599,
    2020: 8689,
    2021: 9611,
    2022: 9625,
    2023: 9456,
    2024: 8072,
}

VEHICLE = ["ST_CASE", "VEH_NO"]
DRIVER = [*VEHICLE, "PER_NO"]


def build_cohort(data: Path, years: Iterable[int]) -> tuple[pd.DataFrame, dict]:
    """Return the cohort, and how many deceased drivers had a known drug result."""
    built = [_one_year(data / f"FARS{year}NationalCSV.zip", year) for year in years]
    coverage = {
        "deceased_drivers": sum(c["deceased_drivers"] for _, c in built),
        "with_known_drug_result": sum(c["with_known_drug_result"] for _, c in built),
    }
    return pd.concat([cohort for cohort, _ in built], ignore_index=True), coverage


def _one_year(archive: Path, year: int) -> tuple[pd.DataFrame, dict]:
    people = _read(archive, "person")
    vehicles = _read(archive, "vehicle")
    findings = _read(archive, "drugs")
    factors = _driver_factors(archive, vehicles, year)

    known = findings[~findings["DRUGRES"].isin(codes.drug_result_missing(year))]
    blood = known[known["DRUGSPEC"].isin(codes.BLOOD_SPECIMENS)]
    died = people[(people["PER_TYP"] == 1) & (people["INJ_SEV"] == 4)]
    coverage = {
        "deceased_drivers": len(died),
        "with_known_drug_result": int(_has_row(died, known, DRIVER).sum()),
    }

    drivers = died[
        (died["DOA"] == 7)
        & ~died["ALC_RES"].isin(codes.ALCOHOL_NOT_KNOWN)
        & _has_row(died, blood, DRIVER)
    ]
    drivers = drivers[[*DRIVER, "AGE", "SEX", "HOUR", "ALC_RES"]].merge(
        vehicles[[*VEHICLE, "BODY_TYP", "SPEEDREL"]], on=VEHICLE, how="left", validate="1:1"
    )

    amount = drivers["ALC_RES"].mask(drivers["ALC_RES"] == codes.ALCOHOL_POSITIVE_NO_AMOUNT)
    vehicles_in_crash = drivers["ST_CASE"].map(vehicles.groupby("ST_CASE").size())
    cohort = pd.DataFrame(
        {
            "year": year,
            "case": drivers["ST_CASE"],
            "vehicle": drivers["VEH_NO"],
            "crash_type": np.where(vehicles_in_crash > 1, "multi", "single"),
            "age": drivers["AGE"].mask(drivers["AGE"] > 120),
            "sex": drivers["SEX"].map({1: 0, 2: 1}),
            "hour": drivers["HOUR"].mask(drivers["HOUR"] > 23),
            "vehicle_type": drivers["BODY_TYP"].map(codes.vehicle_type),
            "alcohol": amount / 1000,
        }
    )
    for group, members in codes.drug_group_codes(year).items():
        cohort[group] = _has_finding(drivers, blood, members)
    active = _has_finding(drivers, blood, codes.ACTIVE_THC)
    inactive = _has_finding(drivers, blood, codes.INACTIVE_THC)
    cohort["thc"] = np.select([active == 1, inactive == 1], ["active", "past_use_only"], "none")

    speeding = drivers["SPEEDREL"].isin(codes.SPEEDING)
    for label, allowed in {
        "driving_error": set(codes.DRIVING_ERRORS),
        "driving_error_strict": set(codes.DRIVING_ERRORS) - codes.SUSPICION_PRONE,
    }.items():
        erred = _has_row(drivers, factors[factors["DRIVERRF"].isin(allowed)], VEHICLE)
        cohort[label] = (erred | speeding).astype(int)
    return cohort, coverage


def _has_finding(drivers: pd.DataFrame, findings: pd.DataFrame, members: set[int]) -> pd.Series:
    return _has_row(drivers, findings[findings["DRUGRES"].isin(members)], DRIVER).astype(int)


def _has_row(left: pd.DataFrame, right: pd.DataFrame, keys: list[str]) -> pd.Series:
    found = pd.MultiIndex.from_frame(left[keys]).isin(pd.MultiIndex.from_frame(right[keys]))
    return pd.Series(found, index=left.index)


def _driver_factors(archive: Path, vehicles: pd.DataFrame, year: int) -> pd.DataFrame:
    if year >= 2020:
        return _read(archive, "driverrf")
    slots = [c for c in vehicles if re.fullmatch(r"DR_SF\d", str(c))]
    long = vehicles.melt(VEHICLE, slots, value_name="DRIVERRF")
    return long[[*VEHICLE, "DRIVERRF"]]


def _read(archive: Path, table: str) -> pd.DataFrame:
    with zipfile.ZipFile(archive) as z:
        member = next(n for n in z.namelist() if n.lower().rsplit("/", 1)[-1] == f"{table}.csv")
        with z.open(member) as f:
            frame = pd.read_csv(f, encoding="latin-1", low_memory=False)
    # Some years start with a byte-order mark, which latin-1 reads as three characters.
    frame.columns = [c.removeprefix("ï»¿").strip('"').upper() for c in frame.columns]
    return frame
