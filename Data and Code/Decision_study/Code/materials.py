from pathlib import Path
from collections import defaultdict, Counter
import sys,os,csv,json,math,statistics as stats
B=Path(__file__).resolve().parents[1]
C=B.parent
S=C/'Continuous_demand'/'Results'
D=Path(os.environ.get('JACKET_RESULTS',B/'Results'))
FITS=Path(os.environ.get('JACKET_FITS',B/'Training'))
D.mkdir(exist_ok=True,parents=True)

def rd(fn):
    with Path(fn).open('r',encoding='utf-8-sig',newline='')as f:
        return list(csv.DictReader(f))

def dump(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

def memberships():
    a=defaultdict(dict)
    for p in rd(FITS/'perturbation_predictions.csv'):
        co='transfer' if p['task']=='full79' else p['cohort']
        k=(p['arm'],int(p['rep']),co,p['model'])
        assert p['UniqueID'] not in a[k]
        a[k][p['UniqueID']]=float(p['predicted_kN'])
    assert len(a)==144
    return a

