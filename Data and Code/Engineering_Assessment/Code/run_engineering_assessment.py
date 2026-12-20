from pathlib import Path
import argparse
import subprocess
import sys

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--stage',choices=['analysis','figures','verify','all'],default='all')
args=parser.parse_args()
steps=[]
if args.stage in ['analysis','all']:
    steps.extend(['run_decisions.py','run_extensions.py','threshold_attribution.py','resample_all_scenarios.py','evaluate_classical_decisions.py'])
if args.stage in ['figures','all']:
    steps.append('plot_decisions.py')
if args.stage in ['verify','all']:
    steps.extend(['validate_decisions.py','validate_supplementary_decisions.py','verify_joint_resampling.py'])
for step in steps:
    subprocess.run([sys.executable,'-B','-X','utf8',str(root/'Code'/step)],cwd=root,check=True)
