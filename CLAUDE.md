# Bio-inspired SHAP for forensic toxicology

Question: for a driver in a fatal crash, how much did each drug contribute to the model's prediction that the driver was culpable?

We train LightGBM on US fatal crash records (NHTSA FARS) and explain it twice: with classical TreeSHAP (the baseline) and with our bio-inspired variant. The comparison between the two is the result.

| Change to SHAP | Biological idea | What it fixes |
|---|---|---|
| Causal-graph coalition weights | Dopamine credit assignment | Every feature group weighted as equally plausible |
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

Source: `https://static.nhtsa.gov/nhtsa/downloads/FARS/<year>/National/FARS<year>NationalCSV.zip`, available for 2018 to 2024. Files go in `data/`, which is gitignored. Codes below were read from the 2022 files; recheck them for each year added.

**Joins.** `person.csv` (drivers are `PER_TYP == 1`) joins `drugs.csv` on `ST_CASE, VEH_NO, PER_NO`, and joins `driverrf.csv`, `violatn.csv` and `vehicle.csv` on `ST_CASE, VEH_NO`. `ST_CASE` is unique only within a year, so add the year to every key. `drugs.csv` has one row per finding, so one driver can have many.

**Untested is missing, never negative.** Only `DRUGRESNAME == "Tested, No Drugs Found/Negative"` is a negative. "Test Not Given", "Not Reported", "Reported as Unknown if Tested for Drugs" and "Tested for Drugs, Results Unknown" are missing. "Tested for Drugs, Drugs Found, Type Unknown/Positive" is a positive of unknown type. In `ALC_RES`, 995, 996, 997 and 999 are missing, 998 is positive with no value, and the rest are BAC times 1000.

**Presence, not dose.** Drug results carry no concentration. BAC is the only dose we have.

**Drug names are not effects.** Map each substance to a pharmacological class before modelling:
- Parent drug and metabolite are separate rows: cocaine and benzoylecgonine, fentanyl and norfentanyl, methamphetamine and amphetamine.
- Delta-9-THC is active. Carboxy-THC is inactive and can persist for weeks, so it shows past use.
- Caffeine, nicotine and cotinine appear as findings.

### Label leakage (guardrail)

The culpability label comes only from driving errors, such as failure to yield, wrong side of road or running a signal. An impairment code in the label makes the drug features predict it by construction and voids the whole comparison. Keep these out of both the label and the features:

| Source | Excluded |
|---|---|
| `VIOLATION` | 11 to 19 (impairment, alcohol and drug offences, refused test); 1 and 9 (homicide and "resulting in death", charges that can rest on intoxication); 7 and 8 (hit-and-run and failure to give aid, which happen after the crash) |
| `DRIVERRF` | 4 (drugs or medication), 60 (test refused) |
| `DRIMPAIR` | The whole field |
| `DRINKING`, `DRUGS`, `DR_DRINK` | Reported involvement; the measured test results are the features |

Build the label from an explicit allow-list of driving-error codes kept in one module. Every code off the list is not an error: both fields also hold weather, road surface, animals, police and EMS personnel, licence status and insurance. The allow-list is still to be decided, in `/mattpocock-skills:grill-with-docs`. A test must assert that no excluded code reaches the label or the feature table.

**Split by crash.** Drivers in the same crash are not independent, so group splits on year + `ST_CASE`.

**Selection bias.** In 2022, 20,603 of 60,308 drivers had a known drug result. 77% of those drivers died, against 45% of all drivers. Report this next to every result.

## SHAP rules

- LightGBM is a sum of trees, so per-tree attributions add up. There is no chain of Jacobians between stages.
- Attributions must sum to the model output minus the baseline, in log-odds. Renormalised causal weights do not guarantee this, so test it for every variant, and revise or drop a variant that fails.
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
