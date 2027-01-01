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

    def test_earth_and_fairways(self):
        for n, k in (('cs_rsn_sl_canyongrassdirt_01', 'scrub'), ('cs_rsn_sl_lushgrassrock2', 'scrub'), ('im_grass11', None), ('im_grass11_lod', None), ('im_grass11b', 'grass')):
            self.assertEqual(G.ground_kind(n), k, n)

    def test_lawns_are_neither_black_nor_white(self):
        light = [G.tint(c, 'grass') * G.W.linear(G.NATIVE['grass'][1]) @ [.21, .72, .07] for c in ((22, 33, 20), (70, 100, 50), (160, 190, 155))]
        self.assertTrue(.02 < light[0] < light[1] <= light[2] + .01 and max(light) < .131, light)
        self.assertLessEqual(G.tint((255, 255, 255), 'grass').max(), 1)


if __name__ == '__main__':
    unittest.main()
