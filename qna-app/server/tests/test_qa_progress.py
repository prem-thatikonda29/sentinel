import sys
import pathlib
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import llm
import qa


def fake_embed(texts, task=""):
    return [[1.0, float(i % 7), 1.0] for i in range(len(texts))]


class QaProgressTest(unittest.TestCase):
    def test_indexing_batches(self):
        events = []
        with mock.patch.object(llm, "embed", side_effect=fake_embed):
            qa.DocIndex("word " * 26000,
                        on_progress=lambda s, d=None, t=None, x=None: events.append((s, d, t)))
        self.assertGreater(len(events), 1)
        self.assertTrue(all(s == "indexing" for s, _, _ in events))
        self.assertEqual(events[-1][1], events[-1][2])
        self.assertEqual([d for _, d, _ in events], sorted(d for _, d, _ in events))

    def test_answer_stages(self):
        events = []
        with mock.patch.object(llm, "embed", side_effect=fake_embed):
            idx = qa.DocIndex("word " * 300)
        with mock.patch.object(llm, "embed", side_effect=fake_embed), \
             mock.patch.object(llm, "generate_fast", return_value="Answer sentence [1]"):
            out = qa.answer(idx, "what?",
                            on_progress=lambda s, d=None, t=None, x=None: events.append((s, d, t)))
        self.assertEqual(events, [("embedding", None, None), ("answering", None, None)])
        self.assertTrue(out["grounded"])


if __name__ == "__main__":
    unittest.main()
