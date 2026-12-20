CAPACITY INFORMATION AND THICKNESS STABILITY

This module compares ten rules supplied with the same measured mean peak capacity at the lowest positive jacket thickness. It also propagates a change in that input through the full discrete thickness-selection rule. The inputs comprise 115 physical specimens, 32 exact-control groups, 80 thickness levels, 48 adjacent increments and nine sources contributing control groups. The primary decision population contains 215 nontrivial feasible demands. A demand belongs to this population when the smallest observed thickness is insufficient and at least one candidate thickness is sufficient.

INPUTS AND MODEL FITTING

Data/experimental_database.csv preserves the parent experimental descriptors and observations. The four GPR/KRR input configurations use saved complete-source-omission predictions. Their fitted estimators, preprocessing and selected hyperparameters remain fixed. The only fitted parameters in this module are nine nonnegative mechanical increment coefficients, each excluding its evaluated source. The fitting loss uses adjacent gains divided by the nominal section capacity. Weights are equal across training sources, groups within sources and adjacent pairs within groups. Results/mechanical_fit_membership.csv supplies every training pair and weight.

The symbol N_b in the manuscript denotes the observed first-level mean capacity. CSV columns named N0_kN represent this quantity. The paper's N_0 is separately the fixed one-kilonewton dimensional reference. prediction_at_zero_kN denotes the prediction at the stated positive jacket thickness with zero perturbation of the supplied capacity. anchor_sensitivity is its dimensionless first derivative with respect to the supplied capacity.

The ten policies are additive and proportional calibration for each of four source-held-out kernel models, a source-calibrated mechanical increment and the unit-coefficient mechanical increment. Native Ding, Hassanein and Tao expressions receive the same two calibrations on their own complete eligible control-group domains. Every comparison within a domain uses identical demands and observations. Config/protocol.json defines the comparison conditions, primary metrics, contrasts, error scenarios and paired resampling.

ANALYSIS AND REPRODUCTION

MATLAB R2024b is the unified entry in the parent package.
run_study('information',pythonExe,'analyze')
run_study('information',pythonExe,'verify')
run_study('information',pythonExe,'smoke')
run_study('figures',pythonExe,'analyze')

The following Python commands run the module from its own directory.
python -B Code/run_information_assessment.py --stage analysis
python -B Code/run_information_assessment.py --stage verify
python -B Code/run_information_assessment.py --stage figures

Analysis fits the nine mechanical coefficients, recomputes all policies and conducts 50,000 paired source-then-group resamples in each of four domains. It then computes every capacity-error breakpoint, exact choice interval, sufficient-outcome component, nine explicit bias scenarios and 41-point aggregate bias curves. Symmetric error intervals are evaluated by their complete coverage, retaining all changes between endpoints. The seven genuine first-level repeat observations from two control groups are substituted individually as capacity inputs. Observed thickness-level means and nominal demands remain fixed.

Verify regenerates all numerical results in an isolated temporary directory and compares every saved field and resampling array. The MATLAB entry additionally executes verify_information_assessment, which independently reconstructs force increments, source exclusions, fitted coefficients, decisions and exact interval boundaries. Smoke runs analytical and membership checks without changing the supplied results. Numerical checks print their results to the calling process. Scientific result files contain full-precision values. Paper rounding occurs only in the document.

RESULTS AND FIGURES

policy_* and mechanical_* contain capacity predictions, demand decisions, training membership, coefficients and metric definitions. comparison_* contain paired intervals and resampling coordinates. anchor_* contain perturbation scenarios, exact intervals, symmetric stability and genuine-repeat substitutions. All-request, feasible, lowest-level-sufficient, nontrivial-feasible and infeasible strata are retained. Conditional excess thickness and conditional shortfall include their own support counts.

The figures stage writes plots to the module’s Figures directory. plot_information_summary.py generates Main Figure 11. plot_information_policies.py generates Supplementary Figure S18. plot_anchor_robustness.py generates Supplementary Figure S19. The numbered PDFs are in Figures/Main and Figures/Supplement alongside Data and Code. The matching EMF files are in Data and Code/Artwork/EMF.

The error scenarios describe a deterministic perturbation of the supplied capacity. Genuine-repeat scenarios represent observed specimen variation. The squared-error identity in the Supplementary Information separately defines a zero-mean random input error uncorrelated with the prediction contrast. These definitions identify the quantity evaluated by each analysis.

DEPENDENCIES

Use the Python environment and exact dependency specifications supplied in the parent package. The calculations use Python, NumPy and pandas. Figures use Matplotlib. Independent verification uses MATLAB R2024b. MATLAB and Microsoft Office are licensed separately. Source provenance and third-party terms are supplied in the parent Data and THIRD_PARTY_NOTICES.txt. Paths are relative to this module.
