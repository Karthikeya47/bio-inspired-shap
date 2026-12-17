# Bio-inspired SHAP for forensic toxicology

Question: for a driver in a fatal crash, how much did each drug contribute to the model's prediction that the driver made a recorded driving error?

We train LightGBM on US fatal crash records (NHTSA FARS) and explain it twice: with classical TreeSHAP (the baseline) and with our bio-inspired variant. The comparison between the two is the result.

| Change to SHAP | Biological idea | What it fixes |
|---|---|---|
| Causal ordering of features | Dopamine credit assignment | Every feature group weighted as equally plausible |
| Per-tree attribution, then summed | Local computation in dendrites | No view of which boosting stage used a feature |
| Conditional sampling of absent features | Roles inside a real ecological community | Drug combinations that never occur |

## Workflow: all work goes through the mattpocock skills

Every change to code, data handling or docs runs inside a `mattpocock-skills:` skill. Use the namespaced name, because older standalone copies of some of these skills may also be installed. If the plugin is missing: `/plugin install mattpocock-skills@claude-plugins-official`.

**Skills you invoke yourself**, as soon as the situation matches:

| Situation | Skill |
|---|---|
| Building or changing behaviour | `mattpocock-skills:tdd` |
| Something is broken, flaky or gives a surprising number | `mattpocock-skills:diagnosing-bugs` |
| A question needs papers, the FARS manual or library docs | `mattpocock-skills:research` |
| A design question needs a throwaway experiment | `mattpocock-skills:prototype` |
| A term is fuzzy or a lasting decision is made | `mattpocock-skills:domain-modeling` |
| Designing a module's interface | `mattpocock-skills:codebase-design` |
| A diff is finished | `mattpocock-skills:code-review` |
| Opening a pull request | `mattpocock-skills:pr` |
| Editing this file or any agent doc | `mattpocock-skills:writing-for-agents` |

**Skills only the human can start.** When the work needs one of these, name the exact command, say why, and wait:

1. `/mattpocock-skills:grill-with-docs` - a new idea or feature, before any code
2. `/mattpocock-skills:to-spec`, then `/mattpocock-skills:to-tickets` - work too big for one session
3. `/mattpocock-skills:implement` - one ticket, in a fresh session
4. `/mattpocock-skills:retro` - after a build

`/mattpocock-skills:ask-matt` picks the route when it is unclear.

## Data: FARS

Source: `https://static.nhtsa.gov/nhtsa/downloads/FARS/<year>/National/FARS<year>NationalCSV.zip`, available for 2018 to 2024. Files go in `data/`, which is gitignored. The codes below were checked in all seven years. 2024 is NHTSA's preliminary Annual Report File; 2018 to 2023 are final.

**Joins.** `person.csv` (drivers are `PER_TYP == 1`) joins `drugs.csv` on `ST_CASE, VEH_NO, PER_NO`, and joins `driverrf.csv`, `violatn.csv` and `vehicle.csv` on `ST_CASE, VEH_NO`. `ST_CASE` is unique only within a year, so add the year to every key. `drugs.csv` has one row per finding, so one driver can have many. File names change case between years. 2018 and 2019 have no `driverrf.csv`: the same codes sit in `DR_SF1` to `DR_SF4` of `vehicle.csv`.

**Drug codes were rebuilt in 2022.** Match on `DRUGRES` codes, because the names also change between years.

| Meaning | 2018 to 2021 | 2022 to 2024 |
|---|---|---|
| Negative | 1 | 1 |
| Missing (untested or unknown) | 0, 95, 997, 999 | 0, 9995, 9997, 9999 |
| Positive, type unknown | 998 | 9998 |
| Narcotics | 100 to 295 | 1000 to 1997 |
| Depressants | 300 to 395 | 2000 to 2997, which also holds antidepressants and heart drugs |
| Stimulants | 400 to 495 | 3000 to 3997, which also holds caffeine, nicotine and cotinine |
| Cannabinoids | 600 to 695 | 5000 to 5997 |

Untested is missing, never negative. In `ALC_RES`, 995, 996, 997 and 999 are missing, 998 is positive with no value, and the rest are BAC times 1000.

**Presence, not dose.** Alcohol is the only substance with a measured amount in every year. Drug amounts exist only in 2023 and 2024 (`DRUGQTY`, `DRUGACTQTY`, `DRUGUOM`), in mixed units and for about half of findings; "Presumptive Positive" there is an unconfirmed screening result.

**Drug names are not effects.** Map each substance to a pharmacological class before modelling:
- Parent drug and metabolite are separate rows: cocaine and benzoylecgonine, fentanyl and norfentanyl, methamphetamine and amphetamine.
- Delta-9-THC is active. Carboxy-THC is inactive and can persist for weeks, so it shows past use. They can be told apart only from 2022 on; "any cannabis" is the group that stays comparable across all years.
- Medics give midazolam, ketamine and fentanyl after a crash. Midazolam or ketamine appears in 0.2% of drivers who died at the scene and 11.8% of those who died more than six hours later.

### Label leakage (guardrail)

The label is a recorded driving error, such as failure to yield, wrong side of road or running a signal, or speeding (`SPEEDREL` 2 to 5). Speeding is therefore part of the label and stays out of the features. An impairment code in the label makes the drug features predict it by construction and voids the whole comparison. Keep these out of both the label and the features:

| Source | Excluded |
|---|---|
| `VIOLATION` | 11 to 19 (impairment, alcohol and drug offences, refused test); 1 and 9 (homicide and "resulting in death", charges that can rest on intoxication); 7 and 8 (hit-and-run and failure to give aid, which happen after the crash) |
| `DRIVERRF` | 4 (drugs or medication), 60 (test refused) |
| `DRIMPAIR` | The whole field |
| `DRINKING`, `DRUGS`, `DR_DRINK` | Reported involvement; the measured test results are the features |

Build the label from an explicit allow-list of driving-error codes kept in one module. Every code off the list is not an error: both fields also hold weather, road surface, animals, police and EMS personnel, licence status and insurance. `DRIVERRF` 8 (aggressive driving) is absent in 2023 and 2024. A test must assert that no excluded code reaches the label or the feature table.

**Split by crash.** Drivers in the same crash are not independent, so group splits on year + `ST_CASE`.

**Cohort.** Drivers who died at the scene (`INJ_SEV == 4`, `DOA == 7`) with a known drug result from blood (`DRUGSPEC` 1, 11 or 12) and a known alcohol result: 62,884 drivers. Reasons in `docs/adr/0001-drivers-who-died-at-the-scene.md`.

**Year split.** Train on 2018 to 2022, test on 2023, and use 2024 as an extra check because it is preliminary.

**Selection bias.** Across all seven years, 103,467 of 175,384 deceased drivers (59%) had a known drug result. Report this next to every result.

## SHAP rules

- LightGBM is a sum of trees, so per-tree attributions add up. There is no chain of Jacobians between stages.
- Attributions must sum to the model output minus the baseline, in log-odds. Our variant uses causal ordering because rescaled weights do not guarantee this (`docs/adr/0002-additive-causal-ordering.md`). Test it for every variant, and revise or drop a variant that fails.
- TreeSHAP is already exact and fast. Compare speed with TreeSHAP, not with brute-force enumeration.
- Validate each variant on a small synthetic model whose exact answer is computed by enumeration.
- A SHAP value is a contribution to the model's prediction. Write "contributed to the prediction", and leave "caused the crash" to a toxicologist.

## Public repo

This repo is public. Slides, PDFs, team names, USNs and raw data stay out of commits, issues and pull requests.

## Agent skills

### Issue tracker

Tickets and specs are GitHub issues on this repo, managed with `gh`. See `docs/agents/issue-tracker.md`.

### Triage labels

The five default labels, each named after its role. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` and `docs/adr/` at the repo root, created when first needed. See `docs/agents/domain.md`.
