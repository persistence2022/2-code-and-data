from pathlib import Path
from collections import defaultdict
import csv
import json
import math

HERE=Path(__file__).resolve().parents[1]


def rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as handle:
        return list(csv.DictReader(handle))


def validate(cases,level_rows):
    lookup=defaultdict(list)
    for row in level_rows:
        lookup[(row['group'],row['model'])].append(row)
    for candidates in lookup.values():
        candidates.sort(key=lambda row:float(row['Tf_mm']))
    checked=0
    for row in cases:
        policy=row['policy']
        model='GPR_Raw_N' if policy in ['Always_lowest','Always_largest'] else policy
        candidates=lookup[(row['group'],model)]
        first=float(candidates[0]['observed_mean_kN'])
        pred_first=float(candidates[0]['predicted_mean_kN'])
        nominal=float(candidates[0]['nominal_capacity_kN'])
        demand=float(row['demand_ratio'])*nominal
        if row['scenario']=='known_first_level':
            demand+=first
        assert math.isclose(demand,float(row['demand_kN']),rel_tol=1e-12,abs_tol=1e-9)
        oracle=-1
        selection=-1
        for index,candidate in enumerate(candidates):
            observed=float(candidate['observed_mean_kN'])
            predicted=float(candidate['predicted_mean_kN'])
            if row['scenario'] in ['known_first_level','anchored_matched','anchored_matched_dense']:
                predicted=first+predicted-pred_first
            if oracle<0 and observed>=demand:
                oracle=index
            if selection<0 and predicted>=demand:
                selection=index
        if policy=='Always_lowest':
            selection=0
        elif policy=='Always_largest':
            selection=len(candidates)-1
        assert selection==int(row['selected_level_index'])
        assert oracle==int(row['oracle_level_index'])
        adequate=selection>=0 and float(candidates[selection]['observed_mean_kN'])>=demand
        exact=adequate and selection==oracle
        excess=adequate and selection!=oracle
        insufficient=selection>=0 and not adequate
        reject=selection<0
        for key,value in [('adequate_selection',adequate),('exact_adequate_selection',exact),('excess_adequate_selection',excess),('insufficient_selection',insufficient),('rejected',reject)]:
            assert (row[key]=='True')==value
        assert sum([exact,excess,insufficient,reject])==1
        domain='infeasible' if oracle<0 else 'lowest_level_sufficient' if first>=demand else 'nontrivial_feasible'
        assert row['truth_domain']==domain
        checked+=1
    return checked


extended=validate(rows(HERE/'Results/Assessment/all_scenarios_decisions.csv'),rows(HERE/'Results/Primary/candidate_level_predictions.csv'))
classical=0
for formula in ['Ding2018','Hassanein2023','Tao2007']:
    folder=HERE/'Results/Classical'/formula
    classical+=validate(rows(folder/'all_decisions.csv'),rows(folder/'candidate_level_predictions.csv'))
print(json.dumps({'additional_and_primary_decision_checks':extended,'classical_matched_decision_checks':classical,'status':'PASS'},indent=2))
