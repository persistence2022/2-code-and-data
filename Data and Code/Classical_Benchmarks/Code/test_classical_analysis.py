import unittest, math
from classical_analysis import eligibility, formula_values, independent_value, FORMULAS

def specimen():
    return dict(UniqueID='analytical-case', SourceGroup='analytical', FRPType='CFRP',
        D='100', ts='5', Tf='.2', L='300', fy='250', NativeF='3000',
        MeasuredCube_MPa='40', MeasuredCylinder_MPa='30',
        ConcreteMeasurementBasis='Synthetic deterministic arithmetic test, not experimental data',
        LoadingContract='Concentric monotonic full-section compression', FRPPropertyDefinition='Analytical test',
        SourceLocator='Analytical test')

class FormulaTests(unittest.TestCase):
    def test_native_measurements_are_not_substituted(self):
        a=specimen();a['MeasuredCylinder_MPa']='';a['NativeFC']='999'
        self.assertFalse(eligibility(a,'Tao2007')['Eligible'])
        self.assertTrue(eligibility(a,'Ding2018')['Eligible'])
        a['MeasuredCube_MPa']='';a['MeasuredCylinder_MPa']='30'
        self.assertFalse(eligibility(a,'Ding2018')['Eligible'])
        self.assertTrue(eligibility(a,'Hassanein2023')['Eligible'])

    def test_material_and_loading_contracts(self):
        a=specimen();a['FRPType']='BFRP'
        self.assertFalse(any(eligibility(a,f)['Eligible'] for f in FORMULAS))
        a['FRPType']='GFRP'
        self.assertEqual([eligibility(a,f)['Eligible'] for f in FORMULAS],[False,True,False])
        a['FRPType']='CFRP';a['Tf']='0'
        self.assertFalse(any(eligibility(a,f)['Eligible'] for f in FORMULAS))
        a['Tf']='.2';a['L']='501'
        self.assertFalse(any(eligibility(a,f)['Eligible'] for f in FORMULAS))

    def test_actual_annular_areas(self):
        v=formula_values(specimen(),'Ding2018')
        self.assertAlmostEqual(v['Ac_mm2'],2025*math.pi,9)
        self.assertAlmostEqual(v['As_mm2'],475*math.pi,9)
        self.assertAlmostEqual(v['Af_mm2'],20.04*math.pi,9)
        expected=(2025*math.pi*.4*40**(7/6)+1.7*475*math.pi*250+1.7*20.04*math.pi*3000)/1000
        self.assertAlmostEqual(v['Predicted_kN'],expected,9)

    def test_factorizations_and_positive_thickness_response(self):
        a=specimen();b=dict(a,Tf='.4')
        for f in FORMULAS:
            va=formula_values(a,f);vb=formula_values(b,f)
            self.assertAlmostEqual(va['Predicted_kN'],independent_value(a,f),8)
            self.assertGreater(vb['Predicted_kN'],va['Predicted_kN'])
        for f,coefficient in [('Ding2018',1.7),('Tao2007',1.15)]:
            observed=formula_values(b,f)['Predicted_kN']-formula_values(a,f)['Predicted_kN']
            exact=coefficient*3000*math.pi*(.4*100.4-.2*100.2)/1000
            self.assertAlmostEqual(observed,exact,8)

    def test_hassanein_literal_is_separate(self):
        a=specimen();v=formula_values(a,'Hassanein2023')
        self.assertNotEqual(v['Predicted_kN'],v['LiteralEq37_kN'])
        fc=30;g=v['Gamma'];p=v['Pressure_MPa'];ac=v['Ac_mm2']
        self.assertAlmostEqual(v['LiteralEq37_kN']-v['Predicted_kN'],ac*((g*g-g)*fc+g*2.86*p)/1000,8)

if __name__=='__main__':
    unittest.main(verbosity=2)
