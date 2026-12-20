# Classical formula benchmarks

This module evaluates three published expressions on the 115-specimen experimental database. Formula coefficients are unchanged. Every learned predictor is evaluated using the existing complete-source-held-out prediction for the same specimen. The module does not train a model.

## Run

Use the parent package's Python environment. From Classical_Benchmarks, run the following commands.

```text
python Code/test_classical_analysis.py
python Code/classical_analysis.py
```

MATLAB R2024b, with the Python executable supplied explicitly:

```matlab
addpath('..')
run_study('classical','python','verify')
```

MATLAB independently checks all formula predictions, native-input eligibility, matched strengthening increments and reported aggregate errors. It requires no additional toolbox. Neither commercial software nor third-party source articles is included.

From Classical_Benchmarks, generate the numerical plot with the following command.

```text
python Code/plot_classical_comparison.py
```

The figure requires the installed Times New Roman font. `Figures/Classical_Benchmarks.mpl.pkl` contains editable Matplotlib artists and is intended for this trusted local package. The Python plotting source is the portable reconstruction route. The numbered article artwork is Fig. 6.

## Data and conditions

- `Data/experimental_inputs.csv` contains the 115 physical observations, original geometry/material descriptors, reported concrete test basis, source locations and separately identified measured cube/cylinder strengths. Strength conversions for each formula are performed explicitly in code.
- `Data/formula_eligibility.csv` gives all 345 specimen–formula decisions, their input basis, published-source overlap and descriptive development-range flags. Eligibility follows the declared material, loading and input criteria.
- `Data/source_heldout_predictions.csv` and `Config/source_heldout_tasks.json` preserve the four predictors' complete-source-held-out estimates and memberships.
- `Data/reference_controlled_increments.csv` and `Data/reference_classical_capacities.csv` support independent reconstruction checks of the established controlled comparisons and published-formula arithmetic.
- `Config/input_manifest.json` binds the inputs. Regenerate the input manifest when changing any inputs.

All lengths are numerical millimetres, material stresses are numerical MPa and capacities are kN. Exact steel and FRP annuli are used. The native empirical concrete conversions and size factors are evaluated in the units in which their coefficients were published. Tao’s formula uses measured cylinder strengths. Material eligibility follows the fibre families in each expression.

## Outputs

`Results/capacity_predictions.csv` and `Results/controlled_gain_predictions.csv` preserve every matched comparison. `capacity_metrics.csv` and `gain_metrics.csv` give pooled and equal-source/group assessments, with formula-development source overlap separated. `paired_model_minus_formula.csv` uses the same eligible observations for each pair. A negative error difference favours the learned predictor. `formula_components.csv` retains areas, native concrete strength, pressure, size factor and capacity. The literal Hassanein Eq. (37) substitution is stored separately from the coherent Eqs. (30) and (33) calculation in `hassanein_notation_sensitivity.csv`.

At each FRP thickness, actual replicate observations are averaged. Adjacent positive-thickness levels with all other geometry and material inputs equal are contrasted. Shared levels retain their common control-group identity. A missing cell denotes an empty eligible set.

## Primary sources

Ding F-X, Lu D-R, Bai Y, Gong Y-Z, Yu Z-W, Ni M, Li W. Behaviour of CFRP-confined concrete-filled circular steel tube stub columns under axial loading. Thin-Walled Structures 2018, 125, 107–118. https://doi.org/10.1016/j.tws.2018.01.015

Hassanein MF, Hamed AY, Cashell KA, Shao Y-B. Confinement-based direct design method for fibre reinforced polymer confined CFST short columns. Thin-Walled Structures 2023, 192, 111207. https://doi.org/10.1016/j.tws.2023.111207

Tao Z, Han L-H, Zhuang J-P. Axial loading behavior of CFRP strengthened concrete-filled steel tubular stub columns. Advances in Structural Engineering 2007, 10(1), 37–46. https://doi.org/10.1260/136943307780150814

The equation implementation and retained source metadata are supplied for reproducibility. Original articles remain available through their publishers and are not redistributed in this package.
