"""What the FARS codes mean for this project. The one place to check or change a code."""

from functools import cache
from importlib.resources import files

import pandas as pd

YEARS = range(2018, 2025)
NEW_DRUG_CODES_FROM = 2022

SUBSTANCES = ["alcohol", "cannabis", "stimulants", "opioids", "sedatives"]
BACKGROUND = ["age", "sex", "hour", "vehicle_type"]
FEATURES = BACKGROUND + SUBSTANCES

# The allow-list: driver-factor codes that record an error in how the vehicle was driven.
# Every code missing from this list is not an error.
DRIVING_ERRORS = {
    6: "Careless or inattentive driving",
    8: "Aggressive driving or road rage (not coded in 2023 and 2024)",
    10: "Looked but did not see",
    18: "Travelling on a prohibited road",
    26: "Following improperly",
    27: "Improper or erratic lane changing",
    28: "Improper lane usage",
    29: "Intentional illegal driving off the roadway",
    30: "Improper entry to or exit from a road",
    31: "Starting or backing improperly",
    33: "Passing where prohibited",
    34: "Improper passing location",
    35: "Passing with insufficient distance or visibility",
    36: "Erratic, reckless or negligent driving",
    38: "Failure to yield right of way",
    39: "Failure to obey signs, signals or officers",
    40: "Passing through or around a barrier",
    41: "Failure to observe warnings on vehicles",
    42: "Failure to signal",
    45: "Driving below the posted minimum",
    47: "Turning from the wrong lane",
    48: "Other improper turn",
    50: "Wrong way on a one-way road",
    51: "Wrong side of a two-way road",
    58: "Overcorrecting",
}
# Police may record these because they already suspect impairment.
SUSPICION_PRONE = {6, 36}
SPEEDING = {2, 3, 4, 5}

# Never allowed in the label or the features: they record impairment itself.
IMPAIRMENT_FACTORS = {4, 60}
IMPAIRMENT_FIELDS = {"DRINKING", "DRUGS", "DR_DRINK", "DRIMPAIR", "VIOLATION"}

BLOOD_SPECIMENS = {1, 11, 12}
NO_DRUGS_FOUND = 1
ALCOHOL_NOT_KNOWN = {995, 996, 997, 999}
ALCOHOL_POSITIVE_NO_AMOUNT = 998

ACTIVE_THC = {5060, 5063}
INACTIVE_THC = {5062}

# Ordered roughly by size, so that a tree can split the types with few cuts.
VEHICLE_TYPES = ["motorcycle", "off_road_other", "car", "suv", "pickup_van", "heavy"]


def drug_result_missing(year: int) -> set[int]:
    """Codes that say the driver was not tested, or that the result is not known."""
    return {0, 9995, 9997, 9999} if year >= NEW_DRUG_CODES_FROM else {0, 95, 997, 999}


@cache
def substance_table() -> pd.DataFrame:
    return pd.read_csv(files("forensic_shap") / "substances.csv")  # type: ignore[arg-type]


def drug_group_codes(year: int) -> dict[str, set[int]]:
    """The finding codes that belong to each drug group in one year."""
    table = substance_table()
    scheme = "2022-2024" if year >= NEW_DRUG_CODES_FROM else "2018-2021"
    table = table[table["codes"] == scheme]
    return {group: set(rows["code"]) for group, rows in table.groupby("group")}  # type: ignore[misc]


def vehicle_type(body: int) -> str:
    if 80 <= body <= 89:
        return "motorcycle"
    if 1 <= body <= 13 or body == 17:  # 17 is a three-door coupe, inside the utility range
        return "car"
    if 14 <= body <= 19:
        return "suv"
    if 20 <= body <= 48:
        return "pickup_van"
    if 50 <= body <= 79:
        return "heavy"
    return "off_road_other"
