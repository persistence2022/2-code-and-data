Additional source-held-out analyses (Tables S69–S71)

Scope
These retrospective analyses reuse the same experimental cohort.
They operate on the supplied observations and predictions. The GPR refits use the same
learning functions and per-source seeds as Expanded_database. The tree
models are a separate benchmark with their own search budget.

Execution
Place this directory alongside Expanded_database in Data and Code.
From this directory run, with Python assertions enabled:

    python run_validation.py
    python refit_gpr.py
    python check_gpr.py

Alternatively, pass --data followed by the path to Data and Code to each
command. All three scripts write CSVs beside the script. Copy the directory
before running if the archived outputs must be retained. The environment
variable GPR_REFIT_JOBS sets the parallel worker count (default 4). Workers
limit numerical libraries to one thread. A single worker is sufficient.

Metrics
All model inputs precede testing except the explicitly marked Xiong_1800
diagnostic. The reference capacity for raw coordinates is 1 kN. For membrane
coordinates it is 0.001 D^2 fc in kN. Models learn log(capacity/reference)
and reconstruct capacity by exponentiation and multiplication by reference.
The first observed thickness-level mean enters selection only. It never
enters an outer test prediction of uncalibrated capacity.

MAPE_pct averages absolute percentage error over individual specimens.
source_MAPE_pct first averages within each test programme, then gives
equal weight to each programme. gain_MAE_kN weights each adjacent gain
equally. Thickness groups require the same source, fibre family and all
eight original continuous inputs other than total jacket thickness.
This matching definition stays unchanged in no_Es runs. Replicates at
each thickness enter as a level mean. Selection uses the difference
between the observed and predicted first mean as a common additive shift.
The decision percentages integrate uniform demand from the first to
the highest measured mean, averaging groups within each source and then
sources equally. minimum_pct is the share assigned the thinnest adequate
tested jacket, a subset of met_pct. met_pct + insufficient_pct +
rejected_pct = 100. Cases outside that interval are excluded.

Tree benchmark
run_validation.py fits extremely randomized trees (ExtraTreesRegressor).
Each ensemble has 128 trees, no bootstrap, all features considered at
each split, squared-error splitting, unrestricted depth and seed 42.
The continuous inputs are logged and the two fibre indicators appended.
Columns constant in the training partition are removed. Inputs and the
log response do not require standardisation for these trees.
The fixed raw and mem models each allow leaves with a single observation.
Each no_Es variant removes log(Es) or log(Es/fc) before fitting. Masking
a programme excludes it only from evaluation. Omitting it removes that
programme from training and evaluation and refits all remaining folds.
The GPR rows in summary.csv reproduce statistics from frozen source-held-out
predictions stored in Expanded_database/Results/formal/predictions.csv.
The other tree rows derive from new fits.

For each outer test programme the two nested variants compare raw and
membrane representations, each with minimum leaf sizes of 1 and 3. Each
remaining programme is omitted in turn for inner validation. The first
criterion minimises specimen-weighted MAPE. The second maximises the
source-weighted minimum adequate share after additive calibration.
Programmes without a matched group supply training and capacity data
but no decisions. Ties follow the order raw 1, raw 3, membrane 1,
membrane 3. A fit is reused only for an identical training set,
representation, feature set, random seed and leaf size. Inner results are
in inner_scores.csv, with held-out specimen predictions in predictions.csv.

GPR sensitivity
refit_gpr.py uses Expanded_database/Config/formal_tasks.json for source
splits and seeds. It calls Expanded_database/Code/learning.py to re-estimate
all continuous parameters and hyperparameters for each training set.
Three inner folds separate complete series. Each search uses 32 proposals
and the fold seed equals the search seed plus 1111. The retained training
series are reassigned to folds after a source is removed. No hyperparameters
are borrowed from the undeleted data. A deletion contrasts complete fitted
procedures, including the resulting changes in the inner partitions.
Each comparison includes the resulting change in model selection.

Rows ending in _full and _no_Es use all 11 outer folds. The latter remove
log(Es) from raw inputs or log(Es/fc) from membrane inputs. The literal
suffixes _Mohammed2025 and _Xiong remove the named programme from all
training, tuning and testing. The corresponding _mask_ rows restrict
the complete refit outputs to the same test specimens without refitting.
Xiong_1800 replaces 3720 MPa by 1800 MPa in the four Xiong records for
both training and testing. This is a material-definition sensitivity check
only. Part I Table 4 reports the lower value as tensile strength. The
main fits use the nominal supplier strength of 3720 MPa.

gpr_summary.csv and gpr_predictions.csv contain the metrics and predictions.
gpr_models.csv records the chosen zero-based trial, training IDs and inner
folds, log-kernel parameters and warnings. gpr_search.csv contains all trial
scores and settings. The 106 searches consist of 22 each for full, no_Es
and Xiong_1800 and 20 each for the two complete source deletions. All
3392 candidate rows include the trial score and hyperparameters.

Numerical sensitivity
check_gpr.py checks source and series partitions and the selected trials.
For final fits with a line-search warning it continues L-BFGS-B from the
selected kernel parameters, using ftol=1e-12, gtol=1e-7, maxls=100 and
maxiter=2000. The resulting held-out prediction changes are recorded in
gpr_line_search.csv. Performance metrics use the original stopping rule.

Environment
The analyses used 64-bit CPython 3.12.16 on Windows, NumPy 2.5.3,
SciPy 1.18.1, pandas 3.0.6, scikit-learn 1.9.1, Optuna 5.0.0,
joblib 1.6.0 and threadpoolctl 3.7.0.
