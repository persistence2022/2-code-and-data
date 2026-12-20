from materials import *
import numpy as np
R = C / 'Expanded_database/Results'
adj = rd(C / 'Information_Assessment/Results/mechanical_training_increments.csv')
db = {r['UniqueID']: r for r in rd(C / 'Expanded_database/Data/experimental_database.csv')}
orig = set((k for k, r in db.items() if r['Cohort'].startswith('Original')))
pc = defaultdict(dict)
a = rd(C / 'Comparison/Results/formal/predictions.csv')
for case, rows in [('original79', a), ('expanded115', rd(R / 'formal/predictions.csv')), ('fixed79_new36', rd(D / 'fixed79_additional_predictions.csv')), ('addition', rd(R / 'source_addition/predictions.csv'))]:
    for r in rows:
        if r.get('scheme', 'source') not in ['source', 'source_addition']:
            continue
        key = case + '_' + r['mask'] if case == 'addition' else case
        pc[key, r['model']][r['UniqueID']] = float(r['predicted_kN'] if 'predicted_kN' in r else r['prediction_kN']) - float(db[r['UniqueID']]['NuTest'])
sums = []
av = stats.fmean
for (case, model), pred in pc.items():
    populations = ['original', 'expanded'] if case == 'expanded115' else ['additional'] if case == 'fixed79_new36' else ['original']
    for pop in populations:
        ps = []
        for r in adj:
            a, b = (r['lower_ids'].split('|'), r['upper_ids'].split('|'))
            if pop == 'original' and a[0] not in orig:
                continue
            if pop == 'additional' and a[0] in orig:
                continue
            ps.append((av((pred[i] for i in a)), av((pred[i] for i in b)), r['source'], r['group']))
        u, v, s, g = zip(*ps)
        u = np.array(u)
        v = np.array(v)
        level = np.mean((abs(u) + abs(v)) / 2)
        shared = np.mean(np.where(u * v > 0, np.minimum(abs(u), abs(v)), 0))
        gain = np.mean(abs(v - u))
        common = (u + v) / 2
        mse = np.mean((u * u + v * v) / 2)
        diff = np.mean((v - u) ** 2) / 4

        def proj(keys):
            return av((av((x for x, h in zip(common, keys) if h == k)) ** 2 for k in keys))
        sr = proj(s)
        gg = proj(g)
        cg = np.mean(common ** 2)
        assert abs(2 * (level - shared) - gain) < 1e-08 and abs(mse - cg - diff) < 1e-08
        sums.append(dict(fit=case, cohort=pop, model=model, pairs=len(ps), mean_endpoint_abs_kN=level, overlap_kN=shared, same_direction_pairs=sum(u * v > 0), mean_abs_gain_kN=gain, common_mse_pct=100 * cg / mse, source_mean_mse_pct=100 * sr / mse, group_within_source_mse_pct=100 * (gg - sr) / mse, pair_within_group_mse_pct=100 * (cg - gg) / mse, difference_mse_pct=100 * diff / mse))
dump('absolute_error_identity.csv', sums)
contrasts = []
for fit, pop in sorted(set(((x['fit'], x['cohort']) for x in sums))):
    for fam in ['GPR', 'KRR']:

        def at(name):
            return next((x for x in sums if x['model'] == fam + name and x['fit'] == fit and (x['cohort'] == pop)))
        m = at('_Membrane6_N')
        r = at('_Raw_N')
        de = m['mean_endpoint_abs_kN'] - r['mean_endpoint_abs_kN']
        dc = m['overlap_kN'] - r['overlap_kN']
        dg = m['mean_abs_gain_kN'] - r['mean_abs_gain_kN']
        assert abs(2 * (de - dc) - dg) < 1e-08
        contrasts.append(dict(fit=fit, cohort=pop, family=fam, membrane_minus_raw_E=de, membrane_minus_raw_C=dc, membrane_minus_raw_gain=dg, ranking_switch_paired=int(de * dg < 0)))
dump('identity_contrasts.csv', contrasts)
