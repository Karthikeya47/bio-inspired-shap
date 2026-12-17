# Use causal ordering instead of rescaled coalition weights

The original formula multiplies causal weights into the SHAP coalition weights and rescales them, which does not guarantee that contributions add up to the prediction. We average marginal contributions only over feature orders that respect the causal order (asymmetric Shapley values), which always adds up. Background factors (age, sex, time of day, vehicle type) come before substances, and no order is assumed among substances. Crash type (single or multi-vehicle) is not a model input: drinking makes a single-vehicle crash more likely, so it is partly a result of alcohol and would take credit from it. It only splits the results. The original formula still runs as a comparison, and we report how far its totals miss.

## Consequences

Credit shared between a background factor and a substance goes to the background factor, so the assumed order shapes the results and must be stated with them.
