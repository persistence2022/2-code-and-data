Reproduction of the thickness comparisons (Tables 5, 6, S67 and S68)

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
