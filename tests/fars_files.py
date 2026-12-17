"""Small hand-made files in the FARS layout, for testing the command from the outside."""

import zipfile
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

BLOOD, URINE = 1, 2


@dataclass
class Driver:
    """One driver. The defaults describe someone who belongs in the cohort."""

    case: int
    vehicle: int = 1
    age: int = 40
    sex: int = 1
    hour: int = 12
    body: int = 4
    injury: int = 4
    death_at_scene: int = 7
    alcohol: int = 0
    drugs: list[tuple[int, int]] = field(default_factory=lambda: [(BLOOD, 1)])
    factors: list[int] = field(default_factory=lambda: [0])
    speeding: int = 0
    reported_drinking: int = 0
    reported_drugs: int = 0
    impairment: list[int] = field(default_factory=lambda: [0])
    violations: list[int] = field(default_factory=lambda: [0])


def write_year(folder: Path, year: int, drivers: Iterable[Driver]) -> None:
    drivers = list(drivers)
    people, vehicles, drugs, factors, impairments, violations = [], [], [], [], [], []
    for d in drivers:
        key = {"STATE": 1, "ST_CASE": d.case, "VEH_NO": d.vehicle}
        people.append(
            key
            | {"PER_NO": 1, "PER_TYP": 1, "AGE": d.age, "SEX": d.sex, "HOUR": d.hour}
            | {"INJ_SEV": d.injury, "DOA": d.death_at_scene, "ALC_RES": d.alcohol}
            | {"DRINKING": d.reported_drinking, "DRUGS": d.reported_drugs}
        )
        slots = (d.factors + [0, 0, 0, 0])[:4]
        old_slots = {f"DR_SF{i + 1}": code for i, code in enumerate(slots)} if year < 2020 else {}
        vehicles.append(
            key
            | {"BODY_TYP": d.body, "SPEEDREL": d.speeding, "DR_DRINK": d.reported_drinking}
            | old_slots
        )
        impairments += [key | {"DRIMPAIR": code} for code in d.impairment]
        violations += [key | {"VIOLATION": code} for code in d.violations]
        drugs += [key | {"PER_NO": 1, "DRUGSPEC": s, "DRUGRES": c} for s, c in d.drugs]
        factors += [key | {"DRIVERRF": code} for code in d.factors]
    # A passenger, who must never be mistaken for a driver.
    people.append(people[0] | {"PER_NO": 2, "PER_TYP": 2})
    tables = {"person": people, "vehicle": vehicles, "drugs": drugs}
    tables |= {"drimpair": impairments, "violatn": violations}
    if year >= 2020:
        tables["driverrf"] = factors
    folder.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(folder / f"FARS{year}NationalCSV.zip", "w") as z:
        for name, rows in tables.items():
            # The real archives change letter case and folder between years.
            inner = {2018: f"{name.capitalize()}.csv", 2019: f"{name.capitalize()}.CSV"}.get(
                year, f"FARS{year}NationalCSV/{name}.csv"
            )
            z.writestr(inner, pd.DataFrame(rows).to_csv(index=False).encode("latin-1"))
