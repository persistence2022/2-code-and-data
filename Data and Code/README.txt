From axial capacity to FRP jacket selection in circular concrete-filled steel tubular short columns

Repository address for this study
https://github.com/persistence2022/2-code-and-data.git
The files supplied with this submission can be used offline. Run analyses in a working copy to preserve the archived outputs. Only load serialised objects from a trusted source.

DATA AND RESULT INDEX

The paths below start in Data and Code. Publication_index.csv maps the 35 numbered figures and the graphical abstract to source tables, editable artwork and vector files. Table_index.csv maps Tables 1–7 and S1–S79 to data, calculated results and method definitions. Each row lists one or more files separated by a vertical bar.

Data/Original/Literature_source_catalog.csv contains 155 literature records, including the role of each publication, physical overlaps and the number of observations counted for each programme. Use IncludedSourceGroup and IncludedIndependentObservations to link each contributing programme to SourceGroup in Expanded_database/Data/experimental_database.csv. UniqueID identifies a specimen and SeriesGroup identifies related specimens. The catalogue counts each specimen once across related publications.

ADDITIONAL ANALYSES

Start in Data and Code. The following five commands require only the Python standard library (CPython 3.10 or later) and preserve both the experimental observations and the fitted predictions.

python -B Decision_audit/audit_decisions.py
python -B Decision_audit/demand_sensitivity.py
python -B Decision_audit/selection_sensitivity.py
python -B Decision_audit/choice_tradeoffs.py
python -B Decision_audit/demand_and_replicates.py

Decision_audit/paired_levels.csv and tuning_checks.csv give the paired choice-set comparisons for Tables 5 and S67. The full-grid proportions in Table S68 use policy_summary.csv and group_results.csv. For Table 6, demand_by_scenario.csv contains all four candidate sets, three demand distributions and ranges across nine or fewer single-source omissions from scoring. The corresponding programme and group records appear in demand_by_source.csv and demand_by_group.csv. The change of sign with mixture weight is computed in demand_mixtures.csv. For Table 7 and Table S72, model_comparison.csv records the changes in the share of demand met under different models, FRP strength inputs and load densities. Programme-specific effects, all pairs of omissions from scoring and the paired interval appear in programme_contributions.csv, omit_two_from_scoring.csv and paired_uncertainty.csv. Table S73 uses replicate_comparison.csv and replicate_folds.csv. For the four rules in Table S68, loss_thresholds.csv gives pairwise crossings and identifies those with the lowest loss.

The third command uses the source-held-out capacity predictions in Expanded_database and Extended_validation and the paired levels and policy summaries from the first command.

The fourth command reads the experimental records and the two sets of archived predictions directly. Decision_audit/absolute_rates.csv gives the screening and calibration results for each material input in Table S74. Table S75 uses common_reference.csv to compare both candidate sets against the same three tested thicknesses. The programme contributions to the paired contrast appear in contrast_by_programme.csv. Table S76 uses grid_losses.csv and loss_regions.csv for the four rules in Table S68 and a fifth rule that rejects any load above the first measured mean. Decision_audit/README.txt defines the units, weighting, resampling and specimen splits.

The fifth command uses the expanded database and stored predictions with each test programme withheld. Table S77 compares decision rules on the nominal grid and on the continuous attainable interval in demand_outcomes.csv. Table S78 uses replicate_omissions.csv. The corresponding three-level lower bounds and combinations of individual measurements appear in upper_gain_bounds.csv and replicate_sequences.csv. Table S79 uses penalty_intervals.csv to compare rules across nominal demand distributions and candidate sets. The group results in upper_gain_bounds.csv also give the membrane GPR bound for Table S66.

Extended_validation covers Tables S69–S71. The extremely randomised tree models use 128 trees and random seed 42, with no bootstrap sampling. The scientific packages are listed in requirements-lock.txt. The commands below require the full environment. Extended_validation/README.txt identifies the data partitions, fitting criteria, numerical settings and result columns.

python -B Extended_validation/run_validation.py
python -B Extended_validation/refit_gpr.py
python -B Extended_validation/check_gpr.py

Tables S69 and S71 use summary.csv in Extended_validation. Table S70 uses gpr_summary.csv in the same directory. Refitting both Gaussian process representations across all sensitivity scenarios requires 106 searches of 32 candidates each. Both Decision_audit and Extended_validation are independent of the MATLAB entry below.

STUDY MATERIAL

Data/Original contains specimen-level transcriptions, the literature catalogue, material definitions and records linking publications and specimens. The observations come from reported experiments. Comparison/Original_Records holds the earlier transcriptions. The module Data directories contain harmonised inputs and derived quantities. Results directories contain calculations, model predictions and statistics. Publication_index.csv maps figures to analysis tables. The artwork sits alongside Data and Code.

Data/experimental_dictionary.csv defines the fields in Expanded_database/Data/experimental_database.csv. The original cohort dictionary is in Comparison/Supplementary_Data/Engineering/complete_database_dictionary.csv. A blank or NaN represents an unavailable entry. Code/check_observations.py traces all 115 columns to source tables, checks the 79 original specimen links and recalculates the concrete strengths, paired thicknesses and loads obtained from gross stress. The nine Ostrowski columns enter the 36 additional observations after the frozen transfer assessment. The single Li (2018) column is a separate related-programme comparison.

Comparison uses 79 tests from six sources for the coordinate, response-reference and resampling comparisons. Baseline contains the predictor and interval studies. Results/formal contains 188 fits. The complete comparison has 1,314 fitted objects including nonnegative least-squares fits. In Comparison/Results/mechanism, reference_limits.csv contains the log-contrast bounds for both fixed kernels on each of 79 source-held-out columns. The guaranteed_sign column is 1 for a strictly positive interval, -1 for a strictly negative interval and 0 for an interval containing zero. Comparison/Theory/reference_bounds.py computes the limits by triangular solves.

Frozen_transfer uses four fixed full-cohort predictors. The nine Ostrowski specimens are a new source. Li2018 is a separate conditional case from the Liu/Lu programme. Its cube size is unspecified. The predictor inputs and the measured responses are separate.

Expanded_database adds 36 observations from five sources. The 115 columns form 11 source groups and 41 series. Results/formal contains 68 fits. Results/source_addition contains 768 fits for the 32 subsets of the five added sources on six original source-omission tasks. The original 79 tests and 37 adjacent jacket contrasts supply the fixed evaluation population for the source-addition comparisons. Results/analysis includes the paired source and group resamples and five alternative Lu input scenarios.

Classical_Benchmarks records 345 specimen–formula eligibility decisions for Ding, Hassanein and Tao. The published coefficients and native strength conventions define the comparisons. Engineering_Assessment uses the thicknesses observed in 32 matched groups. Information_Assessment compares predictors supplied with the same measured capacity at the smallest positive thickness. It includes nine mechanical fits, exact thresholds and observed replicate substitutions.

Continuous_demand integrates the choice outcomes over the full feasible interval above the measured first level and the interval restricted to the grid bounds. The grid, interval lengths and relative changes to the supplied capacity are deterministic scenarios. Group and source resampling keeps each complete response sequence intact. Solver_sensitivity reoptimises the selected Gaussian processes with tighter tolerances. Its Results/offset_groups.csv and Results/offset_summary.csv trace changes in the three-level bound, baseline correction and sufficient selections after screening and calibration.

Decision_study links adjacent-pair error cancellation, tuning sensitivity and transfer to the same specimen identities. It separates screening from calibration, fits a mean-ratio benchmark and computes attainable and above-range outcomes. Its README.txt lists the tables and conventions for the bounds and the 12 perturbations.

ENVIRONMENT

The entry point for the original workflow is run_study.m for MATLAB R2024b. The original calculations used 64-bit CPython 3.12.14. Additional source and demand analyses used CPython 3.12.16. Install into an isolated environment using that environment's python command.

python -m pip install -r requirements-lock.txt

Keep Python assertions enabled. Pass the Python executable to MATLAB as pythonExe or set FRP_ROUTE_PYTHON. Otherwise the entry looks for pyenv.Executable and then python on the system path. Use short local directory names on Windows or enable long paths for deep model directories. Keep the file hierarchy. Paths with spaces must be quoted. Turn off automatic line-ending conversion when transferring byte-indexed data.

THIRD_PARTY_NOTICES.txt lists package terms. MATLAB and Microsoft Office require separate licences. The supplied fitted estimators and Matplotlib objects are serialised Python objects. Load files from trusted sources only.

REPRODUCING THE ANALYSIS

Open Data and Code in MATLAB. With the Python environment activated and its interpreter on the path, run the following commands.

pythonExe = 'python'
run_study('expanded',pythonExe,'smoke')
run_study('continuous',pythonExe,'smoke')
run_study('decisions',pythonExe,'smoke')
run_study('all',pythonExe,'verify')

The first smoke test runs two candidates for each of four predictors. The second uses analytical demand cases and one complete control group. The third repeats eight reference searches for the Che source partitions. Verification reconstructs held-out predictions, checks partitions, candidate selection, calibration separation, cross-module inputs and matched decisions, and compares calculated summaries with the supplied values. MATLAB also evaluates the published formulas, mechanical coefficients and decision intervals independently.

To regenerate numerical summaries and figures, work on a copy of the directory containing Data and Code and Figures. The analyze action writes module outputs.

run_study('all',pythonExe,'analyze')

Individual stage names are comparison, frozen, expanded, source_composition, classical, engineering, information, continuous, decisions, sensitivity and figures. The frozen stage applies the stored comparison fits. The sensitivity stage reoptimises Gaussian processes with the selected kernel families and fixed training partitions. The figures stage exports artwork. The equivalent Python interface runs the Python analyses. The MATLAB entry adds the independent MATLAB calculations and native figure export.

python -B Code/run_study.py --stage all --mode verify
python -B Code/run_study.py --stage all --mode analyze

FULL REFITTING

Start in the supplied Data and Code directory. The destination must be separate from the supplied tree. This example uses four worker processes. Set the last argument to 1 for serial fitting.

outputFolder = fullfile(fileparts(pwd),'Independent','Data and Code')
run_study('all',pythonExe,'train',outputFolder,4)

The Python equivalent is the following command.

python -B Code/run_study.py --stage all --mode train --output "../Independent/Data and Code" --workers 4

The train action prepares a separate analysis tree, excludes the fitted estimators and per-fit search and prediction files, and reconstructs the registered tasks from the input tables. Config/model_registry.json specifies the partitions and seeds. The assembly step uses the supplied column names and row identifiers to order the new predictions. Each completed fit has a local input and file digest for resumption. Resume the same command with unchanged inputs and code. Use an empty destination for a different analysis. The fitting stages are comparison, expanded, source_composition and decisions. The last stage uses 18 training tasks with four predictors under 12 perturbations. Its Training files store the folds, candidate scores, selected parameters and predictions. The Results files are computed from them.

Copy Figures next to the newly fitted Data and Code for the artwork exports. In a new MATLAB session, change to the newly fitted Data and Code. Run analyze followed by verify with the commands above. The cross-module checks compare the new source-omission estimates against the registered benchmark inputs. To analyse a changed database, construct the corresponding matched groups, eligibility decisions and dependent input tables first.

The registered model families use 2,100 searches of 32 candidates and 50 nonnegative least-squares fits. The separate perturbation study uses 864 further searches of 32 candidates. The first eight draws in each search precede adaptive sampling. The comparison base seed is 202610104. The expansion base seed is 2026110700. The task seed s is in the registry. The Gaussian process sampler uses s and kernel ridge regression uses s + 41000. For the 184 interval fits, the first quarter of a permutation of the outer training indices with seed s + 701 supplies the calibration cases. The count rounds up. The remaining indices supply the fitting cases. Inner folds use s + 1111. The estimator seed is the sampler seed plus 10007 times the zero-based candidate index plus 97 times the zero-based fold index. The selected estimator uses the sampler seed plus 999983.

The 79-test comparison uses MATLAB twister seeds 20261012 and 20261013 for conditional group and hierarchical draws. The expanded paired resampling uses 2026110791 and 2026110792 for Gaussian process and kernel ridge estimates. The engineering, information and continuous-demand comparisons use 2026110715. Each sampled group retains all common endpoints, demands and paired outcomes.

CAPACITY AND JACKET CHOICE

The following commands apply a full-cohort model to a table of descriptors and to a set of jacket options. Run them from Data and Code. Choose unused output filenames.

python -B Code/predict_capacity.py --input Data/Examples/jacket_candidates.csv --output capacities.csv --model GPR_Raw_N
python -B Code/screen_jackets.py --input Data/Examples/jacket_candidates.csv --output choice.csv --model GPR_Membrane6_N --rule additive --demand-kN 1900 --first-kN 1749

Use --cohort expanded for the 115-test fits (default) or --cohort comparison for the 79-test fits. Models are GPR_Raw_N, GPR_Membrane6_N, KRR_Raw_N and KRR_Membrane6_N. The example uses Hu's 202 mm columns from the fitted cohort. The measured first capacity is 1749 kN. With the expanded additive membrane model, 0.51 mm is selected at 1900 kN. The same choice holds for supplied-capacity changes from -88.0146 kN inclusive to 151 kN exclusive. Performance statistics in the paper use held-out predictions.

Supply D, ts, L and Tf in mm for the outer steel diameter, wall thickness, length and total nominal jacket thickness. Supply fy, NativeFC, NativeF, Ef and Es in MPa for steel yield strength, the adopted concrete coordinate, FRP tensile strength and the two elastic moduli. NativeFC is reported cylinder strength or 0.4 times the numerical cube strength in MPa raised to the power 7/6. Enter one FRPType from CFRP, GFRP and BFRP. Use the same nominal area for jacket thickness, strength and modulus. The Xiong inputs use 0.167 mm per layer and 3720 MPa. Part I Table 4 reports a tensile strength of 1800 MPa. Extended_validation substitutes this value for 3720 MPa only in the Xiong_1800 sensitivity scenario. In Xiong_original_material_provenance.csv and Xiong_supplier_descriptors.csv the fields source_effective_ff_MPa and effective_ff_derivation identify that alternative value and its numerical comparison with modulus times fracture strain.

For screening, change only Tf across rows. Use --rule descriptor without a measured capacity. For --rule screen, --rule additive or --rule proportional, supply --first-kN from matched tests at the thinnest candidate. Screening substitutes only the supplied first capacity. Additive calibration shifts all predictions by the first-level discrepancy. Proportional calibration rescales all predictions by the measured-to-predicted first-level ratio. Selection takes the first predicted capacity at or above the request in ascending thickness order. A selected_level_index of -1 denotes rejection. Indices start at zero. The lower_closed and upper_closed flags define interval endpoints. The outside_marginal_ranges field lists descriptors beyond the fitting ranges. The nearest training identifier and root-mean-square standardised distance describe joint support. The output is a point-capacity comparison at positive tested thicknesses.

For a mechanical comparison, omit --model. Select --rule mean-ratio, --rule fitted-slope or --rule unit-slope. These rules add the chosen coefficient times the jacket-force increment in Eq. (25) to the supplied first capacity. Equation (S58) defines the two fitted coefficients. The comparison cohort supplies 37 increments from five sources. The expanded cohort supplies 48 increments from nine sources. Unit slope fixes the coefficient at one.

python -B Code/screen_jackets.py --input Data/Examples/jacket_candidates.csv --output ratio.csv --rule mean-ratio --demand-kN 1900 --first-kN 1749
python -B Code/screen_jackets.py --input Data/Examples/jacket_candidates.csv --output slope.csv --rule fitted-slope --demand-kN 1900 --first-kN 1749

On the example, the expanded mean-ratio coefficient of 0.6301 selects 0.51 mm at 1957.8519 kN. The fitted slope of 0.2813 selects 0.68 mm at 1935.5236 kN. These are conditioned predictions at the selected levels using all training sources. To reproduce source-held-out comparisons, use the decisions stage and the corresponding source exclusions in Decision_study/Results. The quantities outside_marginal_ranges, nearest_training_id and nearest_standardized_coordinate_RMS apply to kernel predictions.

FIGURES

Publication_index.csv covers 35 numbered figures and the graphical abstract. Artwork paths start at the parent of Data and Code. Numerical input paths start at Data and Code. Comparison/Figure_Data contains the comparison plot tables. The remaining coordinates come from the module Results tables. Input stresses use MPa, dimensions use mm and capacities use kN. Full precision is retained in calculations.

Use run_study('figures',pythonExe,'analyze') to generate the numerical plots and re-export the native comparison graphics. This writes derived copies under Data and Code. To edit or export the 25 Matplotlib and eight MATLAB sources directly, start in the directory containing Figures and run the corresponding commands in Python and MATLAB.

python -B "Data and Code/Code/export_editable_figures.py" --source Figures --output Artwork

addpath(fullfile(pwd,'Data and Code','Code'))
export_matlab_figures("Figures","Artwork",true)

Microsoft PowerPoint opens the source diagrams for Figs. 1 and 2 and the graphical abstract. The slide notes identify the inputs. Artwork uses Times New Roman and Office mathematics.
