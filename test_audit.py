import json
import unittest
import numpy as np
from audit import DATA, vein, ratio, synthetic, audit


class OpticsTests(unittest.TestCase):
    def setUp(self):
        self.red,self.ir=synthetic()
        self.d=json.loads(DATA.read_text())

    def test_baseline(self):
        self.assertEqual(audit()['uniformity_gain_pct'],15.284)

    def test_swapped_peak(self):
        self.d['contrast']['best_wavelength_3mm']=800
        with self.assertRaises(ValueError):
            vein(self.d)

    def test_dpf_inversion(self):
        self.d['dpf']['dpf_4.0']['contrast_1mm']=.1
        with self.assertRaises(ValueError):
            vein(self.d)

    def test_duplicate_wavelength(self):
        self.d['contrast']['wavelengths_nm'][1]=600
        with self.assertRaises(ValueError):
            vein(self.d)

    def test_gain_is_relative(self):
        u=self.d['uniformity']
        u['uniformity_improvement_pct']=100*(u['uniformity_after']-u['uniformity_before'])
        with self.assertRaises(ValueError):
            vein(self.d)

    def test_channel_swap(self):
        self.assertAlmostEqual(ratio(self.red,self.ir)*ratio(self.ir,self.red),1)

    def test_dc_bias_changes_result(self):
        self.assertAlmostEqual(ratio(self.red+120,self.ir),.3)

    def test_missing_signal(self):
        for bad in (np.ones(400),np.zeros(400),-self.ir,self.ir[:-1],self.ir*np.nan):
            with self.assertRaises(ValueError):
                ratio(self.red,bad)
