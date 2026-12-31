import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
import ls_pictures as P


def file_of(models, dictionary):
    """a small model file: each model is a list of picture numbers, one material each"""
    s = bytearray(0x4000)
    put = lambda o, v: struct.pack_into('<Q', s, o, v)
    lead = lambda o, to: put(o, P.S0 + to)
    end = 0x100

    def room(n):
        nonlocal end
        end += n
        return end - n
    if dictionary:
        put(0x18, 1)
        rows = room(8 * len(models))
        lead(0x30, rows)
        struct.pack_into('<H', s, 0x38, len(models))
    for i, pictures in enumerate(models):
        at = room(0x40) if dictionary else 0
        if dictionary:
            lead(rows + 8 * i, at)
        group, mats = room(0x20), room(8 * len(pictures))
        lead(at + 0x10, group)
        lead(group + 0x10, mats)
        struct.pack_into('<H', s, group + 0x18, len(pictures))
        for k, v in enumerate(pictures):
            mat, ways, way, name = room(0x20), room(0x10), room(0x40), room(0x10)
            lead(mats + 8 * k, mat)
            lead(mat + 0x10, ways)
            lead(ways, way)
            put(ways + 8, 7)                    # the end of the row
            lead(way + 0x30, name)
            put(name + 8, v)
    return b'RSC8' + bytes(4) + struct.pack('<I', len(s)) + bytes(4) + bytes(s)


class Pictures(unittest.TestCase):
    def test_one_model(self):
        self.assertEqual(P.pictures(file_of([[11, 12, 11]], False)), [11, 12])

    def test_every_model_of_a_dictionary(self):
        self.assertEqual(P.pictures(file_of([[11, 12], [13], [12, 14]], True)), [11, 12, 13, 14])


if __name__ == '__main__':
    unittest.main()
