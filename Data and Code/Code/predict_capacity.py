import argparse
import pandas as pd
from screen_jackets import capacity, MODELS, save


def main():
    ap=argparse.ArgumentParser(description='Full-cohort capacity prediction, with input-range and neighbour diagnostics.')
    ap.add_argument('--input',required=True)
    ap.add_argument('--output',required=True)
    ap.add_argument('--cohort',choices=['expanded','comparison'],default='expanded')
    ap.add_argument('--model',choices=MODELS,default='GPR_Raw_N')
    a=ap.parse_args()
    data=pd.read_csv(a.input,float_precision='round_trip')
    out=capacity(data,a.model,a.cohort)
    if 'UniqueID' in data:out.insert(0,'UniqueID',data.UniqueID)
    save(out,a.input,a.output)


if __name__=='__main__':
    main()
