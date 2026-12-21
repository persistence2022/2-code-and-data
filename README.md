# From axial capacity to FRP jacket selection in circular concrete-filled steel tubular short columns

This repository contains the data, analysis code and figure sources for the study of FRP jacket selection in circular concrete-filled steel tubular short columns.

- [Data and Code](Data%20and%20Code/README.txt) contains the experimental records, model predictions, methods and reproduction instructions.
- [Table index](Data%20and%20Code/Table_index.csv) links the seven article tables and 79 supplementary tables to the underlying records.
- [Figure index](Data%20and%20Code/Publication_index.csv) identifies the source data and editable artwork for every numbered figure and the graphical abstract.
- [Figures](Figures) and [graphical abstract](graphical_abstract_final) contain the editable sources and vector exports.

[Selection analyses](Data%20and%20Code/Decision_audit/README.txt) cover measured capacities, jacket choices and decision costs. The script `choice_tradeoffs.py` uses stored predictions to calculate absolute results for both strength inputs, compare options against all three tested thicknesses and find the penalties at which the preferred rule changes.

Run `python -B Decision_audit/demand_and_replicates.py` from `Data and Code` to compare decisions under discrete and continuous demand, calculate the bound on unmet demand for each three-thickness group and examine the influence of individual tests on the measured gains (Tables S66 and S77–S79).
