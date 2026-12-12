import sys
import pathlib
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import progress


class ProgressTest(unittest.TestCase):
    def setUp(self):
        progress._reset()

    def test_start_then_update(self):
        progress.start("d1", "short")
        progress.update("d1", "short", "summarising", 3, 7)
        p = progress.get("d1", "short")
        self.assertEqual(p["stage"], "summarising")
        self.assertEqual((p["done"], p["total"]), (3, 7))
        self.assertFalse(p["finished"])

    def test_update_without_start_is_ignored(self):
        progress.update("nope", "short", "chunking", 0, 4)
        self.assertIsNone(progress.get("nope", "short"))

    def test_jobs_are_isolated(self):
        progress.start("d1", "short"); progress.update("d1", "short", "chunking", 0, 4)
        progress.start("d1", "detailed"); progress.update("d1", "detailed", "finalising")
        progress.start("d2", "short")
        self.assertEqual(progress.get("d1", "short")["stage"], "chunking")
        self.assertEqual(progress.get("d1", "detailed")["stage"], "finalising")
        self.assertIsNone(progress.get("d2", "short")["stage"])

    def test_finish_keeps_stage_then_prunes(self):
        with mock.patch.object(progress, "_now", return_value=1000.0):
            progress.start("d1", "short")
            progress.update("d1", "short", "finalising")
            progress.finish("d1", "short")
            p = progress.get("d1", "short")
            self.assertTrue(p["finished"])
        with mock.patch.object(progress, "_now", return_value=1061.0):
            self.assertIsNone(progress.get("d1", "short"))

    def test_unfinished_jobs_are_not_pruned(self):
        with mock.patch.object(progress, "_now", return_value=1000.0):
            progress.start("d1", "short")
        with mock.patch.object(progress, "_now", return_value=9999.0):
            self.assertIsNotNone(progress.get("d1", "short"))


if __name__ == "__main__":
    unittest.main()
