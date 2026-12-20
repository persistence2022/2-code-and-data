from pathlib import Path
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose, pi
from statistics import fmean
import csv

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'Comparison'
ORIGINAL = ROOT / 'Data' / 'Original'
NUMERIC = 'D ts L Tf fy NativeFC NativeF Ef Es NuTest'.split()
FIXED = 'SourceGroup FRPType D ts L fy NativeFC NativeF Ef Es'.split()


def rows(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def indexed(path, key='UniqueID'):
    source = rows(path)
    result = {r[key]: r for r in source}
    if len(source) != len(result) or '' in result:
        raise ValueError(f'Duplicate or empty key in {path.name}')
    return result


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(got, expected, field):
    require(isclose(float(got), float(expected), rel_tol=2e-13, abs_tol=1e-9),
            f'{field}: {got} differs from {expected}')


def compare(a, b):
    for k in NUMERIC:
        equal(a[k], b[k], a['UniqueID'] + ' ' + k)
    if b.get('FRPType'):
        require(a['FRPType'] == b['FRPType'], a['UniqueID'] + ' fibre')


def schema(data, path):
    d = rows(path)
    require(list(next(iter(data.values()))) == [x['field'] for x in d], path.name)
    for x in d:
        count = sum(r[x['field']].strip().lower() in ('', 'nan') for r in data.values())
        require(int(x['blank_count']) == count, x['field'])


def original_rows(base, expanded):
    links = indexed(BASE / 'Data_Provenance/specimen_source_index.csv')
    source = BASE / 'Original_Records/Project_Transcriptions'
    received = indexed(source / 'main79_as_received.csv')
    appendix = indexed(BASE / 'Supplementary_Data/Engineering/main79_source_records.csv')
    require(len(base) == 79 and links.keys() == base.keys() == received.keys() == appendix.keys(),
            'Original table links')
    files = {}
    digests = {}
    for key, r in base.items():
        for f, h in (('preserved_transcription', 'declared_input_sha256'),
                     ('analysis_input', 'analysis_input_sha256')):
            path = BASE / links[key][f]
            if path not in digests:
                digests[path] = sha256(path.read_bytes()).hexdigest()
            require(digests[path] == links[key][h], f'{key} {path.name}')
        path = BASE / links[key]['preserved_transcription']
        if path not in files:
            files[path] = indexed(path)
        for record in (files[path][key], received[key], appendix[key], expanded[key]):
            compare(r, record)
        equal(r['Tf'], float(r['nf']) * float(r['tf']), key + ' thickness')
        field = 'ReportedCube_MPa' if 'cube' in r['ConcreteInputContract'] else 'ReportedCylinder_MPa'
        equal(expanded[key]['ReportedConcrete_MPa'], r[field], key + ' concrete')
        for k in ('SpecimenID', 'SourceGroup', 'SeriesGroup', 'SourceDOI'):
            require(r[k] == expanded[key][k], key + ' ' + k)


def added_rows(base, expanded):
    added = indexed(ORIGINAL / 'additional_observations.csv')
    require(len(added) == 36 and not (base.keys() & added.keys()) and
            expanded.keys() == base.keys() | added.keys(), 'Cohort membership')
    raw = {group: indexed(ORIGINAL / name, 'specimen') for group, name in (
        ('DengLi', 'F07_LiHui2013_12_raw_wrapped.csv'),
        ('Zeng', 'Zeng2021_full_wrap.csv'),
        ('Hu', 'X01_Hu2011_9_raw_peak_independent_coupon.csv'),
        ('Xiong', 'Xiong_supplier_descriptors.csv'))}
    frozen = indexed(ORIGINAL / 'eligible_external_observations.csv')
    inputs = indexed(ORIGINAL / 'response_free_inputs.csv')
    require(len(frozen) == 10 and frozen.keys() == inputs.keys(), 'Transfer inputs')
    for k, x in inputs.items():
        require('NuTest' not in x and x['FRPType'] == frozen[k]['FRPType'], k)
        for name in NUMERIC[:-1]:
            equal(x[name], frozen[k][name], k + ' ' + name)
    require(frozen.keys() - expanded.keys() == {'Li2018:2C-3.5'}, 'Transfer overlap')
    for key, r in added.items():
        compare(r, expanded[key])
        g = r['SourceGroup']
        if g == 'Ostrowski2020':
            f = frozen[key]
            require(f['ExposureClass'] == 'unseen_source_frozen', key)
            compare(r, f)
            expected = float(f['OriginalPeakStress_MPa']) * pi * float(f['D'])**2 / 4000
            equal(r['NuTest'], expected, key + ' gross stress to load')
            equal(r['ReportedConcrete_MPa'], f['OriginalConcreteStrength_MPa'], key)
        else:
            q = raw[g][r['SpecimenID']]
            mapping = dict(D='D_mm', ts='ts_mm', L='L_mm', fy='fy_MPa', Es='Es_MPa',
                           Tf='tf_mm', NativeF='ff_MPa', Ef='Ef_MPa', NuTest='Nu_kN',
                           ReportedConcrete_MPa='fc_reported_MPa')
            fibre = 'fibre'
            if g == 'Xiong':
                mapping.update(Tf='Tf_mm', NativeF='NativeF_supplier_MPa',
                               Ef='Ef_supplier_MPa', ReportedConcrete_MPa='fcu_MPa')
                fibre = 'FRPType'
                equal(q['preload_kN'], 0, key + ' preload')
                equal(q['Tf_mm'], float(q['n']) * float(q['ply_mm']), key)
            for a, b in mapping.items():
                equal(r[a], q[b], key + ' ' + a)
            require(q[fibre] == r['FRPType'], key + ' fibre type')


def thickness_groups(data):
    groups = defaultdict(lambda: defaultdict(list))
    for r in data.values():
        key = tuple(float(r[k]) if k in NUMERIC else r[k] for k in FIXED)
        groups[key][float(r['Tf'])].append(float(r['NuTest']))
    paths = [u for u in groups.values() if len(u) > 1]
    levels = [[fmean(u[t]) for t in sorted(u)] for u in paths]
    increments = [b - a for path in levels for a, b in zip(path, path[1:])]
    return (len(paths), sum(len(x) for u in paths for x in u.values()),
            sum(map(len, paths)), len(increments), sum(h > 0 for h in increments))


def main():
    base = indexed(BASE / 'Data/main79.csv')
    expanded = indexed(ROOT / 'Expanded_database/Data/experimental_database.csv')
    schema(base, BASE / 'Supplementary_Data/Engineering/complete_database_dictionary.csv')
    schema(expanded, ROOT / 'Data/experimental_dictionary.csv')
    original_rows(base, expanded)
    added_rows(base, expanded)
    catalogue = rows(ORIGINAL / 'Literature_source_catalog.csv')
    totals = Counter()
    for z in catalogue:
        if z['IncludedSourceGroup']:
            totals[z['IncludedSourceGroup']] += int(z['IncludedIndependentObservations'])
    require(totals == Counter(x['SourceGroup'] for x in expanded.values()), 'Publication counts')
    require(len(totals) == 11 and len({r['SeriesGroup'] for r in expanded.values()}) == 41,
            'Source or series groups')
    cubes = 0
    for k, x in expanded.items():
        require(all(float(x[q]) > 0 for q in NUMERIC), k + ' nonpositive value')
        require(float(x['D']) > 2 * float(x['ts']), k + ' core diameter')
        c = float(x['ReportedConcrete_MPa'])
        if 'cube' in x['ConcreteTest'].lower():
            c = 0.4 * c**(7 / 6)
            cubes += 1
        else:
            require('cylinder' in x['ConcreteTest'].lower(), k + ' concrete type')
        equal(c, x['NativeFC'], k + ' concrete coordinate')
    require(cubes == 61, 'Cube count')
    for data, target in ((base, (26, 63, 63, 37, 37)), (expanded, (32, 92, 80, 48, 48))):
        counts = thickness_groups(data)
        require(counts == target, f'Thickness path totals {counts}')
        print(f'{len(data)} observations: {counts[0]} matched groups, {counts[1]} columns, '
              f'{counts[2]} thickness levels and {counts[3]} adjacent contrasts.')
    print(f'{len(totals)} sources, {cubes} cube conversions and {len(expanded) - cubes} cylinders.')


if __name__ == '__main__':
    main()
