"""Checks on fixed common-depth reads of the same draws."""

import unittest

from length_control import crop


class Cropping(unittest.TestCase):
    def test_only_complete(self):
        row = {"text": "+a -B +skip UNLABELED -D", "truncated": True}
        self.assertEqual(crop(row, {"A", "B", "D"}, 2)["text"], "+a -B")
        with self.assertRaises(ValueError):
            crop(row, {"A", "B", "D"}, 3)
        row["text"] += " "
        self.assertEqual(crop(row, {"A", "B", "D"}, 3)["text"], "+a -B -D")

    def test_signed_and_repeated_order(self):
        row = {"text": "A +a +A -a -X", "truncated": False}
        self.assertEqual(crop(row, {"A"}, 3), {"text": "+a +A -a", "truncated": False})


if __name__ == "__main__":
    unittest.main()
