import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools'))
import ls_city_ground as G  # noqa: E402


class CityGround(unittest.TestCase):
    def test_kinds(self):
        for n, k in (('bh1_43_hffur_003', 'grass'), ('im_grass10deepb', 'grass'), ('am_grass_lawn', 'grass'), ('rsn_os_beachhardwater', 'sand'), ('og_sandmoss', 'sand'),
                     ('rsn_tf_metalawning', None), ('rsnos_astroturftile_001', None), ('os_ml_ssroof_2', None), ('rsn_am_greenscreen1', None)):
            self.assertEqual(G.ground_kind(n), k, n)

    def test_tint_only_darkens(self):
        self.assertEqual(G.tint((255, 255, 255), (128, 116, 65)).tolist(), [1, 1, 1])
        t = G.tint((64, 116, 32), (128, 116, 65))
        self.assertTrue(t[0] < .3 and abs(t[1] - 1) < 1e-6 and t[2] < .3)


if __name__ == '__main__':
    unittest.main()
