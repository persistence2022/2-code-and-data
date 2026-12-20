from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def call(root, name, *args):
    subprocess.run([sys.executable, '-B', '-X', 'utf8', str(root/'Code'/name), *args],
                   cwd=str(root), check=True)


def inputs():
    parent = ROOT.parent
    engineering = parent/'Engineering_Assessment'
    mapping_file=ROOT/'Config/parent_inputs.json'
    if mapping_file.exists():
        mapping=json.loads(mapping_file.read_text(encoding='utf8'))
        for name,relative in mapping.items():
            target=ROOT/name
            origin=parent/relative
            if not target.exists():
                assert origin.exists(), 'Generate the parent engineering analysis first: '+str(origin)
                target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(origin,target)
            if origin.exists():
                assert target.read_bytes()==origin.read_bytes(),name
    if engineering.is_dir():
        mappings = {
            'experimental_database.csv':'Data/experimental_database.csv',
            'source_and_series_predictions.csv':'Data/source_and_series_predictions.csv',
            'source_training_membership.json':'Data/source_training_membership.json',
            'control_groups.csv':'Results/Primary/control_groups.csv',
            'candidate_level_predictions.csv':'Results/Primary/candidate_level_predictions.csv',
        }
        for copied, original in mappings.items():
            src = engineering/original
            assert src.exists(),str(src)
            assert (ROOT/'Data'/copied).read_bytes() == src.read_bytes(), copied
    catalog = ROOT/'Config/input_hashes.json'
    if catalog.exists():
        for name, expected in json.loads(catalog.read_text(encoding='utf8')).items():
            assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == expected, name


def analysis(root):
    call(root, 'compare_policies.py', '--stage', 'analysis')
    call(root, 'anchor_robustness.py')


def equal_csv(a, b):
    old = pd.read_csv(a, float_precision='round_trip')
    new = pd.read_csv(b, float_precision='round_trip')
    assert list(old.columns) == list(new.columns) and old.shape == new.shape, a.name
    for col in old:
        if pd.api.types.is_numeric_dtype(old[col]) and pd.api.types.is_numeric_dtype(new[col]):
            assert np.allclose(old[col], new[col], rtol=1e-12, atol=1e-9, equal_nan=True), (a.name,col)
        else:
            assert old[col].fillna('').astype(str).equals(new[col].fillna('').astype(str)), (a.name,col)
    return len(old)


def verify():
    files = rows = arrays = 0
    with tempfile.TemporaryDirectory(prefix='frp_information_') as temporary:
        root = Path(temporary)
        for name in ['Code','Config','Data']:
            shutil.copytree(ROOT/name, root/name, ignore=shutil.ignore_patterns('__pycache__'))
        analysis(root)
        old = sorted((ROOT/'Results').glob('*'))
        new = sorted((root/'Results').glob('*'))
        assert [p.name for p in old] == [p.name for p in new], 'Result file set differs'
        for a,b in zip(old,new):
            if a.suffix == '.csv':
                rows += equal_csv(a,b)
            elif a.suffix == '.npz':
                with np.load(a) as x, np.load(b) as y:
                    assert x.files == y.files, a.name
                    for key in x.files:
                        if x[key].dtype.kind in 'fiu':
                            assert np.allclose(x[key],y[key],rtol=1e-12,atol=1e-10,equal_nan=True),(a.name,key)
                        else:
                            assert np.array_equal(x[key],y[key]),(a.name,key)
                        arrays += 1
            elif a.suffix == '.json':
                assert json.loads(a.read_text()) == json.loads(b.read_text()),a.name
            else:
                assert a.read_bytes() == b.read_bytes(),a.name
            files += 1
    print(json.dumps(dict(scientific_files=files,scientific_csv_rows=rows,
                          resampling_arrays=arrays,kernel_model_refits=0)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['analysis','verify','figures','smoke'],default='verify')
    args = parser.parse_args()
    inputs()
    if args.stage == 'analysis':
        analysis(ROOT)
    elif args.stage == 'verify':
        verify()
    elif args.stage == 'smoke':
        with tempfile.TemporaryDirectory(prefix='frp_information_smoke_') as temporary:
            root=Path(temporary)
            for name in ['Code','Config','Data']:
                shutil.copytree(ROOT/name,root/name,ignore=shutil.ignore_patterns('__pycache__'))
            call(root,'compare_policies.py','--stage','levels')
            call(root,'anchor_robustness.py','--self-test')
    elif args.stage == 'figures':
        for script in ['plot_information_policies.py','plot_anchor_robustness.py','plot_information_summary.py']:
            call(ROOT,script)


if __name__ == '__main__':
    main()
