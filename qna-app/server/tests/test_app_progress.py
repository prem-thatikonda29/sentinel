import sys
import pathlib
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

import app as app_module
import progress


class AppProgressTest(unittest.TestCase):
    def setUp(self):
        progress._reset()
        app_module.DOCS.clear()
        app_module.DOCS["t1"] = {"name": "t.txt", "text": "word " * 50,
                                 "summaries": {}, "index": None}
        self.client = TestClient(app_module.app)

    def test_progress_404_before_start(self):
        r = self.client.get("/docs/t1/progress", params={"mode": "short"})
        self.assertEqual(r.status_code, 404)

    def test_progress_unknown_doc(self):
        r = self.client.get("/docs/zzz/progress", params={"mode": "short"})
        self.assertEqual(r.status_code, 404)

    def test_progress_invalid_mode(self):
        r = self.client.get("/docs/t1/progress", params={"mode": "bogus"})
        self.assertEqual(r.status_code, 400)

    def test_summarize_reports_and_finishes(self):
        def fake_summarize(text, mode, *, on_progress=None):
            on_progress("chunking", 0, 1)
            on_progress("finalising", None, None)
            return {"summary": "s", "chunks": 1, "levels": 1, "tokens": 10, "truncated": False}
        with mock.patch.object(app_module, "summarize", fake_summarize):
            r = self.client.post("/docs/t1/summarize", params={"mode": "short"})
        self.assertEqual(r.status_code, 200)
        p = progress.get("t1", "short")
        self.assertEqual(p["stage"], "finalising")
        self.assertTrue(p["finished"])

    def test_ask_reports_answering(self):
        def fake_answer(index, question, *, conversation=None, on_progress=None):
            on_progress("answering", None, None)
            return {"answer": "a", "grounded": True, "top_similarity": 0.9, "sources": []}
        with mock.patch.object(app_module, "DocIndex", return_value=object()), \
             mock.patch.object(app_module, "answer", fake_answer):
            r = self.client.post("/docs/t1/ask", json={"question": "q"})
        self.assertEqual(r.status_code, 200)
        p = progress.get("t1", "ask")
        self.assertEqual(p["stage"], "answering")
        self.assertTrue(p["finished"])

    def test_warm_index_builds_once_and_ask_reuses_it(self):
        built = []
        def fake_index(text, on_progress=None):
            built.append(1)
            return object()
        def fake_answer(index, question, *, conversation=None, on_progress=None):
            return {"answer": "a", "grounded": True, "top_similarity": 0.9, "sources": []}
        with mock.patch.object(app_module, "DocIndex", fake_index), \
             mock.patch.object(app_module, "answer", fake_answer):
            self.assertEqual(self.client.post("/docs/t1/index").status_code, 200)
            self.assertEqual(self.client.post("/docs/t1/index").status_code, 200)
            self.assertEqual(self.client.post("/docs/t1/ask", json={"question": "q"}).status_code, 200)
        self.assertEqual(len(built), 1)

    def test_ask_uses_one_persistent_conversation_per_doc_and_reset_clears_it(self):
        seen = []
        def fake_answer(index, question, *, conversation=None, on_progress=None):
            seen.append(conversation)
            conversation.add(question, "an answer [1]")
            return {"answer": "a", "grounded": True, "top_similarity": 0.9, "sources": []}
        with mock.patch.object(app_module, "DocIndex", return_value=object()), \
             mock.patch.object(app_module, "answer", fake_answer):
            self.client.post("/docs/t1/ask", json={"question": "one?"})
            self.client.post("/docs/t1/ask", json={"question": "two?"})
        self.assertIs(seen[0], seen[1])
        self.assertEqual([q for q, _ in seen[0].pairs()], ["one?", "two?"])
        self.assertEqual(self.client.post("/docs/t1/chat/reset").status_code, 200)
        self.assertEqual(seen[0].pairs(), [])
        self.assertEqual(self.client.post("/docs/zzz/chat/reset").status_code, 404)

    def test_warm_index_unknown_doc(self):
        self.assertEqual(self.client.post("/docs/zzz/index").status_code, 404)


if __name__ == "__main__":
    unittest.main()
