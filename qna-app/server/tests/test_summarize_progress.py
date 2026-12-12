import sys
import pathlib
import time
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import llm
import summarize


def collect():
    events = []

    def cb(stage, done=None, total=None, detail=None):
        events.append((stage, done, total, detail))

    return events, cb


class SummarizeProgressTest(unittest.TestCase):
    def test_single_pass_stages(self):
        events, cb = collect()
        with mock.patch.object(llm, "generate", return_value="short summary"):
            summarize.summarize("word " * 100, "short", on_progress=cb)
        self.assertEqual(events, [("chunking", 0, 1, None), ("finalising", None, None, None)])

    def test_map_stages_count_1_to_n(self):
        events, cb = collect()

        def slow_generate(*a, **k):
            time.sleep(0.05)
            return "part"

        with mock.patch.object(llm, "generate", side_effect=slow_generate):
            out = summarize.summarize("word " * 400, "short", window=500, on_progress=cb)
        n = out["chunks"]
        self.assertGreater(n, 1)
        self.assertEqual(events[0], ("chunking", 0, n, None))
        self.assertEqual(events[-1], ("finalising", None, None, None))
        counts = sorted(d for s, d, _, _ in events if s == "summarising")
        self.assertEqual(counts, list(range(1, n + 1)))

    def test_merging_reports_round(self):
        events, cb = collect()
        with mock.patch.object(llm, "generate", return_value="x " * 150):
            summarize.summarize("word " * 3000, "short", window=1000, on_progress=cb)
        merges = [d for s, _, _, d in events if s == "merging"]
        self.assertEqual(merges, ["1"])

    def test_no_callback_still_works(self):
        with mock.patch.object(llm, "generate", return_value="ok"):
            out = summarize.summarize("word " * 100, "short")
        self.assertIn("summary", out)


if __name__ == "__main__":
    unittest.main()
