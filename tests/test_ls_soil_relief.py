import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import ls_soil_relief as S  # noqa: E402


class SoilRelief(unittest.TestCase):
    def test_every_soil_gets_a_relief_that_is_not_asphalt(self):
        for picture in S.SOILS:
            relief, shine = S.soil(picture, S.ASPHALT)
            self.assertNotEqual(relief[0], S.ASPHALT)
            self.assertNotEqual(shine[0], 0x0484AE37E87F206E)

    def test_roads_and_finished_soils_stay(self):
        self.assertIsNone(S.soil(0x816DBF5DE57113EF, S.ASPHALT))
        self.assertIsNone(S.soil(0x4DBD264EF25F1F6B, 0x984614F3CA6C6FD5))


if __name__ == '__main__':
    unittest.main()
