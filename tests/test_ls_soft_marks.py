import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tools'))
import ls_soft_marks as M


class SoftMarks(unittest.TestCase):
    def test_a_mark_takes_an_empty_blending_part(self):
        parts = [(0, 1, 0, 900, False), (1, 1, 3, 40, True), (2, 1, 3, 40, False), (3, 7, 2, 1, False), (4, 8, 2, 1, False)]
        self.assertEqual(M.swaps(parts, (8, 7)), [(1, 4)])

    def test_a_part_in_use_is_not_taken(self):
        self.assertEqual(M.swaps([(0, 1, 3, 40, True), (1, 7, 2, 12, False)], (7,)), [])

    def test_a_finished_model_stays_as_it_is(self):
        self.assertEqual(M.swaps([(3, 7, 2, 40, True), (0, 1, 3, 1, False), (4, 7, 2, 1, False)], (7,)), [])

    def test_only_marks_that_fade_out(self):
        for name, soft in (('a_im_roadmarkings05im_roadmarkings05_a', True), ('a_im_roadmarkings02im_roadmarkings02_a', False), ('a_prop_fnc_wiremeshprop_fnc_wiremesh_a', False)):
            self.assertEqual(bool(M.SOFT.search(name)), soft)


if __name__ == '__main__':
    unittest.main()
