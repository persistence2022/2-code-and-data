Engineering thickness assessment

Python entry
python Code/run_engineering_assessment.py --stage all

MATLAB R2024b entry
addpath('..')
run_study('engineering','python','analyze')
run_study('engineering','python','verify')

Stages: analysis, figures, verify, all. Run paths may contain spaces and non-ASCII characters. The Python executable must provide the dependencies in the parent requirements-lock.txt. The assessment uses saved source-held-out predictions. Model fitting is performed by the accompanying expanded-database study.

Data/experimental_database.csv contains the 115 physical observations and adopted model descriptors. Data/source_and_series_predictions.csv contains the previously fitted predictions. Only source-held-out records are used here. Data/source_training_membership.json identifies the training and test membership of the 44 source-held-out model fits. Data/matched_increment_predictions.csv supports agreement checks against the controlled-increment results.

Config/decision_config.json defines exact-control groups, the descriptor-only nominal demand grid and the conditional positive-increment demand grid. Config/scenario_config.json defines the same-demand first-level-conditioned analysis, grid refinement and paired hierarchical resampling. Config/resampling_dimensions.json maps the dimensions in the resampling array.

The candidate set contains the positive total jacket thicknesses actually observed within each exact-control group. Replicates are averaged at each thickness. The four selection outcomes are exact adequate selection, adequate selection with excess thickness, insufficient selection and rejection. Nominal demand uses exact concrete and steel areas and the adopted concrete-strength coordinate. First-level conditioning uses the mean measured capacity at the smallest positive tested thickness as an additional input.

Results/Primary contains the initial demand grids and candidate predictions. Results/Assessment contains the combined scenarios, all individual decisions, within-group and within-source summaries, equal-weight summaries, paired contrasts, threshold transitions and the error-cancellation identity. The primary comparison uses nontrivial feasible demands, where the smallest thickness is insufficient and at least one observed candidate is sufficient. Individual demand cases are deterministic assessment points. The 50,000 paired resamples retain complete demand vectors within sampled groups and sources.

The figures stage writes the plots for Fig. 10 and Fig. S17 to this module’s Figures directory. The main decision figure uses the same demand population before and after first-level conditioning. The supplementary figure presents demand coverage, source patterns, positive-increment decisions and grid-step sensitivity.

Results are point-capacity decisions at observed thicknesses. Stress inputs are in MPa, dimensions in mm and peak loads in kN. Adequate excess thickness is conditional on adequate selections and is also normalized separately by the candidate thickness range and by the observed minimum adequate thickness. Conditional values are missing when the outcome is absent.

Results/Classical evaluates each published formula and the four learning models on the same complete eligible control groups. The formula predictions and native-input eligibility records are in Data/classical_capacity_predictions.csv and Data/classical_formula_eligibility.csv. The published-formula computation is supplied by the separate Classical_Benchmarks module. The decision sets contain 11 groups for Ding2018, 28 for Hassanein2023 and 15 for Tao2007. Eligibility requires every physical specimen and thickness level in a control group to satisfy that formula's retained input contract. Each formula keeps its own comparison population.

The verify stage independently reconstructs every saved individual decision and aggregate from the raw observations and predictions. It also rebuilds the complete joint paired resampling array by an independently implemented group-weight matrix and compares all saved interval endpoints. It reads scientific Results without overwriting them.

Figure export uses Times New Roman, which must be available in the local font system. Scientific data and figure coordinates retain full numerical precision. The Matplotlib object files can be opened and edited using the recorded Python dependencies.
