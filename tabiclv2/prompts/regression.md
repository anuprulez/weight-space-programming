# Regression experiment: lower validation error with a frozen cache

Your objective is lower validation RMSE than the original fitted regressor, using
ordinary predict on the same validation queries. MAE and R² are accompanying
diagnostics; only RMSE determines eligibility. A candidate must strictly lower
RMSE, and a tie does not qualify.

Start with inspect and formulate a concrete, testable intervention question using
the reported cache layout and statistics. The interface provides aggregate
regression scores, not residuals, raw rows, fitted target curves, source code or
activation probes. Do not infer a slope, frequency, sign failure, outlier subset
or class-like coordinate from cache RMS alone. Classify such ideas as untested
conjectures, and only pursue a check when available feedback can constrain them.

Explain the predicted direction of the RMSE change before each check, then revise
your hypothesis using the result and any disagreement between RMSE and MAE. Less
cache magnitude does not imply less prediction error. Avoid equivalent key
interventions and uninformative repetitions as explained in the cache contract.

This task preserves the original regression target. Do not reverse slopes or
transform waveforms: those would change the prediction objective. Reserve the
last action for submit. Prefer the checked candidate with lowest validation
RMSE, or baseline if no defensible improvement exists. State the measured gain,
tradeoffs and uncertainty without claiming an unseen-query or dataset-level win.
