Reproduction of the thickness comparisons (Tables 5–7, S67, S68 and S72–S79)

Run python audit_decisions.py with CPython 3.10 or later and assertions enabled.
The script uses the standard library only. It regenerates the four tables
described below. Keep the supplied directory structure. No model is refitted.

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

Absolute demand met, common performance benchmark and penalty thresholds

From this directory run

    python -B choice_tradeoffs.py

This script reads three input files directly.

    Expanded_database/Data/experimental_database.csv
    Expanded_database/Results/formal/predictions.csv
    Extended_validation/gpr_predictions.csv

Paths start in the parent directory. The script reconstructs the matched
groups and uses the stored predictions for programmes withheld from fitting.
Changing an input uses the corresponding predictions from the refitted
model in Extended_validation. The script regenerates five CSV files.
Fields ending in _pct are percentages and those ending in _pp are
differences or contributions in percentage points.

For the continuous comparisons, all groups have three observed thicknesses.
Demand is uniform between the measured first and last means. Each programme
receives equal weight and each group within a programme receives equal
weight. The same demands and endpoint predictions apply when the middle
option is removed. The screen rule substitutes the first measured mean for
the first prediction. The shift rule adds the first measured mean minus its
prediction to all predictions.

absolute_rates.csv gives the percentages of demand met after screening
and after additive calibration. The difference is shift minus screen.
The three and ends rows allow all three choices or just the endpoints.
Table S74 uses Membrane6_N_full and Membrane6_N_Xiong_1800. The former
uses 3720 MPa and the latter uses 1800 MPa for the Xiong records. Other
model names follow model_comparison.csv.

common_reference.csv gives the results by programme and the mean across
programmes (ALL) for each of the four kernel models in Table S75. Both
candidate sets use the same benchmark, the thinnest jacket among all
three tested thicknesses whose measured mean reaches demand. The rule
chooses the thinnest available jacket whose prediction reaches demand.
The outcome is minimum for a match with the benchmark, excess for a
thicker choice, insufficient for a choice whose measured mean falls short
and false_reject for a rejected attainable load. The four percentages
sum to 100. The met percentage combines minimum and excess. The common
benchmark counts the last jacket as excess whenever the middle jacket
would suffice, even when the choice is restricted to the endpoints.

contrast_by_programme.csv reports the calibration effect with all three
options minus the effect with the endpoints alone. For each model,
contribution_pp divides the programme contrast by five. The resulting
contributions sum to pooled_contrast_pp. The share_of_net_pct field
expresses the signed contribution as a percentage of the pooled contrast.
The last column averages the other four programme contrasts at fixed
predictions.

grid_losses.csv uses the full nominal grid of 51 equally weighted loads in
each of the 32 matched groups. The none rows include all nine programmes.
Each subsequent set omits one programme from scoring and weights the
other eight equally. Group weights are equal within each programme. The
programme omission leaves the predictions and ratio coefficients fixed.
The loads field counts grid requests before weighting.

The four rules in Table S68 are ratio (mean ratio), shift (additive
membrane GPR), proportional (proportional membrane GPR) and always_thickest.
The additional first_only rule selects the first jacket up to its measured
mean and rejects any higher demand. The same first mean defines both the
input and the scoring capacity. Correct decisions select the thinnest
sufficient jacket or reject demand above the last measured mean. Loss
per 100 requests is intercept_per_100 + u times slope_per_100. The intercept
adds the percentages of excess thickness and false rejection. The slope
is the percentage of insufficient choices. The relative penalty u is
nonnegative. The calculation excludes testing costs.

loss_regions.csv reports the intervals of u over which each rule minimises
loss (Table S76). The rules field counts the candidates, four for the
original comparison and five when first_only is also available. The script
uses exact fractions for grid proportions, weighted means and crossings.
Adjacent rules tie at their common boundary before rounding. A blank upper
penalty indicates an interval unbounded above.

Demand domains and repeated measurements (Tables S77-S79)

From this directory run

    python -B demand_and_replicates.py

Use CPython 3.10 or later with the standard library. The script imports
matching, scoring and interval functions from choice_tradeoffs.py. It
reads experimental_database.csv in Expanded_database/Data and
predictions.csv in Expanded_database/Results/formal. Each membrane GPR
prediction excludes the test programme from training. The script keeps
these predictions fixed and writes the five files below.

demand_outcomes.csv reports percentages for all groups (levels = 0)
and separately for groups with two or three tested thicknesses. The
original_51 grid has 51 equally weighted loads from 0.50 to 3.00 times
nominal capacity at intervals of 0.05. midpoint_50 takes the centre of
each interval. continuous_nominal integrates uniform demand over the
same nominal range. attainable integrates uniform demand above the first
measured mean and up to the last. The integral sums the lengths of
segments separated by measured and predicted capacities. Percentages
weight groups equally within programmes and programmes equally within
each stratum. Table S77 uses levels = 0. Correct combines minimum and
correct_reject, whereas met combines minimum and excess. The five
exclusive outcomes are minimum, excess, insufficient, false_reject and
correct_reject. Each refers to all tested thicknesses even if the rule
ignores a candidate. The descriptors rule uses unchanged predictions.
The skip_first rule ignores the first candidate without changing any
other prediction. The unit_slope rule adds the nominal confinement
increment to the first measured mean. Other rules follow the definitions
above.

upper_gain_bounds.csv reports the minimum unmet percentage under a
common shift of the upper predictions, the unmet percentage when the
first measured mean determines the shift and their difference in
percentage points. Each row represents a group with three thicknesses.
The at_bound indicator allows a difference of 1e-8 percentage points.
In group_ids a vertical bar separates levels in order of increasing
thickness, and commas separate specimen IDs within each level.

replicate_omissions.csv removes one specimen at a time at each repeated
thickness in the two matched groups with replicates. Rows with a blank
omitted_id use all observations. Each omission updates the affected
mean, the attainable demand interval and the additive shift using the
retained first mean. Table S78 reports ranges across omissions at each
level, numbered from 1 in order of increasing thickness. The final gain
is the difference between the two thickest levels. The three-level bound
is blank for the two-level group.

replicate_sequences.csv pairs one Ostrowski specimen at each thickness
in all 27 combinations. The increasing indicator marks strictly ordered
loads. Bound and unmet percentages apply only to increasing sequences.
All capacity and gain fields use kN. The combinations and omissions reuse
observations and describe sensitivity to the measured thresholds.

penalty_intervals.csv gives the loss-minimising rules for each nominal
demand domain in Table S79. The four-rule and five-rule sets follow
loss_regions.csv. The six-rule set adds unit_slope to the five. Each
row gives an interval of the relative penalty for insufficient thickness.
A blank upper bound denotes an unbounded interval. Adjacent rules tie at
their common boundary before rounding. Losses exclude test costs.
