# Bio-inspired SHAP for forensic toxicology

The language used to describe drivers in fatal crashes, the substances found in them, and the explanations of a model's predictions about them.

## Language

**Recorded driving error**:
An error in how the vehicle was driven that the crash investigators noted, including speeding. It is what the model predicts.
_Avoid_: Culpable, at fault, guilty, caused the crash

**Deceased driver**:
A driver who died from the crash. Every driver studied died at the scene.
_Avoid_: Victim, fatality

**Known drug result**:
A drug test that came back either negative or positive. An untested driver has no known result.
_Avoid_: Tested (some tests have unknown results), clean

**Substance group**:
One of the five groups we explain: alcohol, cannabis, stimulants, opioids, sedatives. Drugs given by medics and caffeine or nicotine belong to none.
_Avoid_: Drug type, drug class

**Background factor**:
Something true before any substance is considered: age, sex, time of day, vehicle type.
_Avoid_: Confounder, demographic

**Crash type**:
Whether the crash involved one vehicle or more. It splits the results and is never a background factor, because it can follow from drinking.

**Synthetic driver**:
A made-up driver generated from a rule we wrote, so the true contribution of every factor is known.
_Avoid_: Fake driver (fine in speech), simulated crash

**Known-answer test**:
A comparison of explanation methods on synthetic drivers, scored by how close each method gets to the true contributions. It is the project's positive control.
_Avoid_: Validation, accuracy test
