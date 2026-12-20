Reproduction of the thickness comparisons (Tables 5–7, S67, S68, S72 and S73)

Run python audit_decisions.py with CPython 3.10 or later and assertions enabled.
The script uses the standard library only. The four CSV outputs in this folder
are regenerated. Keep the supplied directory structure. No model is refitted.

Inputs are the experimental database, source-omission predictions and group
membership file in Expanded_database, together with perturbation_predictions.csv
in Decision_study/Training. The script forms groups from the input descriptors
before comparing their membership with the stored membership file. A group's
thickness-level capacity is the mean of its replicates. Each interval between
consecutive measured or predicted breakpoints is classified at its midpoint.
The demand distribution is uniform within each attainable interval above the
first measured mean. Groups have equal weight within each source and sources
have equal weight. The grid instead uses 51 loads per group, covering demands
from 0.50 to 3.00 times nominal capacity in steps of 0.05.

policy_summary.csv contains one row per model, rule and stratum.
levels = 0 pools all groups. The values 2 and 3 restrict the number of levels.
For continuous demand, met includes minimum and thicker sufficient choices.
minimum, insufficient and rejected refer to the same interval. For the full
grid, best_or_reject denotes the thinnest sufficient selection or correct
rejection, excess denotes an unnecessarily thick selection, bad denotes an
insufficient selection and false_reject denotes refusal of an attainable load.
All fractions are percentages.

group_results.csv gives the same metrics by group. A model name on its own
denotes use of descriptors alone. +screen replaces the first prediction by
the first measured mean. +shift and +proportional use additive and proportional
calibration, respectively. ratio is the mean-ratio rule fitted outside each
source. always_next and always_thickest are unconditional second-level and
last-level controls, even at the extremes of the grid.

paired_levels.csv holds predictions and the demand interval fixed for the
groups observed at three levels. met_three uses all candidates and met_ends
omits the middle candidate. The change is the additive result minus screening
in percentage points. floor_shift is the sharp lower bound on the unmet
percentage for three levels under a common shift. ALL denotes source means
averaged with equal weight.

tuning_checks.csv reports the reference fit and 12 tuning perturbations for
membrane GPR. observed_2 and observed_3 are the original, disjoint strata.
ends_only removes the middle option from observed_3. Each change is additive
minus screening in percentage points. These are retrospective sensitivity
analyses on the same experimental records.

Demand distributions and programme weights

From this directory run

    python -B demand_sensitivity.py

This independent calculation uses CPython 3.10 or later, the standard library
and the same source-held-out predictions, experimental data and matching
records as audit_decisions.py. No model is retrained. It regenerates the
following four tables.

    demand_by_group.csv       Decisions within each group
    demand_by_source.csv      Equal group means within each programme
    demand_by_scenario.csv    Equal programme means and alternative weights
    demand_mixtures.csv       Crossover under linear mixtures of the densities

For each group, x = (demand - first mean) / (last mean - first mean).
The two means refer to measured capacities at the extreme thicknesses. The densities on
[0, 1] are 1 for uniform, 2(1 - x) for low and 2x for high. Integration uses
differences of the corresponding cumulative probabilities over intervals
between consecutive observed or predicted capacities. For a mixture with
high-demand weight w, the change in demand met is
(1 - w) delta_low + w delta_high. A sign change occurs at
w = delta_low / (delta_low - delta_high) if the two endpoint effects have
opposite signs. A blank high_weight_at_zero denotes no interior crossing.

Each delta is additive calibration minus screening for membrane GPR.
Percentages are shares within the attainable interval and differences
are in percentage points (pp). The all, two and three subsets use 32,
16 and 16 groups, respectively. The endpoints subset removes only the
intermediate choice in the three-thickness groups. The positive, zero and
negative columns count programmes, using a zero tolerance of 1e-9 pp.
The equal_group_delta_met_pp column weights each group equally across
all programmes. The min_omit_pp and max_omit_pp columns span the results
obtained by omitting one programme at a time from the score and averaging
the remaining programme means. Training sets and predictions stay fixed.

Model dependence, paired differences and disjoint first-level specimens

From this directory run the following command after audit_decisions.py.

    python -B selection_sensitivity.py

The calculation uses CPython 3.10 or later and the standard library. Inputs
are the experimental database, the formal source-held-out predictions in
Expanded_database, gpr_predictions.csv and gpr_summary.csv from
Extended_validation, and paired_levels.csv and policy_summary.csv from
this folder. The seven output files are listed below.

model_comparison.csv reports the change in the percentage of demand met
under additive calibration relative to screening for each model and the
three densities defined above. all_delta_pp uses all eligible groups,
three_delta_pp uses three-level groups and endpoints_delta_pp removes
the intermediate option in those same groups. paired_contrast_pp subtracts
the endpoint change from the three-level change. All changes and contrasts
are percentage points. Groups receive equal weight within programmes,
and programmes receive equal weight. The eligible counts depend on which
programme, if any, is omitted.

GPR and KRR rows use the four baseline predictors. Membrane6_N_full uses
the independently refitted membrane GPR. In the Xiong_1800 scenario the
FRP strength changes from 3720 to 1800 MPa for the four Xiong records
before fitting and prediction. The no_Es scenario omits the steel modulus.
A mask removes a source from scoring while retaining the original fits.
A source name alone after Membrane6_N excludes that source from training
and scoring. These rows use the corresponding archived predictions in
Extended_validation.

programme_contributions.csv records programme means for the baseline
membrane GPR under uniform attainable demand. For two-level groups the
endpoint change is identical to the full change, and the three-level
contrast is left blank. omit_two_from_scoring.csv reports all 36 ways
of omitting two of nine programmes from scoring with predictions fixed.

paired_uncertainty.csv uses 50000 hierarchical draws and Python random
seed 20261220. Each draw samples five programmes with replacement from
the five that contain three-level groups. Within each sampled programme,
the draw samples its original number of complete groups with replacement.
The same draw supplies both criteria and both candidate sets. The limits
are the 2.5th and 97.5th percentiles with linear interpolation at positions
p times (50000 minus 1) on the zero-based sorted sample. The last field
is the median of the nine baseline programme changes for all eligible groups.

replicate_folds.csv and replicate_comparison.csv use the two matched groups
with repeated observations at the first thickness. The membrane GPR
predictions exclude the entire test programme. For the pooled calculation,
the first mean supplies both the anchor and the scoring capacity. In each
split, one first-level test supplies the anchor and the remaining tests
supply the scoring mean. The first-level specimens rotate through the anchor
position. At thicker levels all replicate means remain fixed. The CSV fields
anchor_id and score_ids identify first-level specimens, with group_mean
denoting the pooled anchor. Mean percentages give equal weight to splits
within each group. Splits share observations. The labels screen and shift
denote screening and additive calibration, respectively.

The replicate demand grid is identical in every split within a group.
It spans 0.50 to 3.00 times nominal capacity in 51 equally spaced points.
The continuous calculation integrates the uniform density over the same
nominal limits, including loads outside the measured range. In both files,
correct combines a thinnest sufficient choice with correct rejection.
Insufficient, excess and false_reject denote the three other outcomes
defined for the full grid above. The four percentages sum to 100.

loss_thresholds.csv compares four rules on the full grid of 1632 demands.
The loss per 100 requests equals the excess percentage plus the false
rejection percentage plus the insufficient percentage times its penalty.
Each row gives a nonnegative penalty where two rules have equal loss.
A value of 1 in on_lower_envelope means no other rule among the four has
lower loss there. Only those crossings change the minimum-loss rule.
