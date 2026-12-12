import sys
import pathlib
import unittest
from unittest import mock

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import conversation as conv_mod
import llm
import qa
from conversation import Conversation


def fake_embed(texts, task=""):
    return [[1.0, float(i % 7), 1.0] for i in range(len(texts))]


def make_index(words=1500):
    with mock.patch.object(llm, "embed", side_effect=fake_embed):
        return qa.DocIndex("word " * words)


def hits(n=8):
    return [(i, 1.0 - i / 100, "word " * 250) for i in range(n)]


class ConversationTest(unittest.TestCase):
    def test_stores_clean_untruncated_pairs(self):
        c = Conversation()
        c.add("What is BERT?", "BERT is a model [1, 2]. " + "detail " * 300)
        (q, a), = c.pairs()
        self.assertEqual(q, "What is BERT?")
        self.assertNotIn("[1, 2]", a)
        self.assertIn("detail", a)  # long answers are kept whole

    def test_overflow_evicts_oldest_pairs_into_topics(self):
        c = Conversation()
        for i in range(conv_mod.MAX_PAIRS + 3):
            c.add(f"question {i}?", f"answer {i}")
        self.assertEqual(len(c.pairs()), conv_mod.MAX_PAIRS)
        self.assertEqual(c.pairs()[0][0], "question 3?")
        self.assertEqual(c.topics(), ["question 0?", "question 1?", "question 2?"])

    def test_ignores_empty_and_reset_clears(self):
        c = Conversation()
        c.add("", "a"); c.add("q", "  ")
        self.assertEqual(c.pairs(), [])
        c.add("q", "a"); c.reset()
        self.assertEqual((c.pairs(), c.topics(), c.last_question()), ([], [], None))


class RetrievalQueryTest(unittest.TestCase):
    def test_follow_up_gets_previous_question(self):
        self.assertEqual(qa._retrieval_query("and its limitations?", "What is BERT?"),
                         "What is BERT? and its limitations?")

    def test_standalone_or_first_question_unchanged(self):
        self.assertEqual(qa._retrieval_query("What is the dataset size?", "What is BERT?"),
                         "What is the dataset size?")
        self.assertEqual(qa._retrieval_query("and its limitations?", None), "and its limitations?")


class MessagesTest(unittest.TestCase):
    def test_roles_alternate_and_passages_only_in_last_user_message(self):
        c = Conversation()
        c.add("What is BERT?", "A language model [1]")
        msgs, kept = qa._build_messages("and its size?", hits(4), 2, c)
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"], "What is BERT?")
        self.assertEqual(msgs[2]["content"], "A language model")
        self.assertIn("Passages:", msgs[3]["content"])
        self.assertIn("Question: and its size?", msgs[3]["content"])
        self.assertNotIn("Passages:", msgs[1]["content"] + msgs[2]["content"])
        self.assertIn("ONLY the numbered passages", msgs[0]["content"])
        self.assertEqual(len(kept), 4)

    def test_no_conversation_is_system_plus_one_user(self):
        msgs, _ = qa._build_messages("q?", hits(3), 2, None)
        self.assertEqual([m["role"] for m in msgs], ["system", "user"])



class AnswerTest(unittest.TestCase):
    def test_many_questions_record_only_grounded(self):
        idx = make_index()
        c = Conversation()
        def gen(prompt="", max_tokens=300, *, messages=None):
            return "A fine answer sentence [1]. " + "more " * 150
        with mock.patch.object(llm, "embed", side_effect=fake_embed), \
             mock.patch.object(llm, "generate_fast", side_effect=gen):
            for i in range(12):
                out = qa.answer(idx, f"question number {i}?", conversation=c)
                self.assertTrue(out["grounded"])
        self.assertEqual(len(c.pairs()), conv_mod.MAX_PAIRS)
        self.assertEqual(len(c.topics()), 12 - conv_mod.MAX_PAIRS)

    def test_declined_turn_is_not_remembered(self):
        idx = make_index()
        c = Conversation()
        with mock.patch.object(llm, "embed", side_effect=fake_embed), \
             mock.patch.object(llm, "generate_fast", return_value="NOT_IN_DOCUMENT"):
            out = qa.answer(idx, "capital of France?", conversation=c)
        self.assertFalse(out["grounded"])
        self.assertEqual(c.pairs(), [])

    def test_follow_up_embeds_combined_query_and_sends_history(self):
        idx = make_index()
        c = Conversation()
        c.add("What is BERT?", "a language model")
        queries, sent = [], {}
        def emb(texts, task=""):
            queries.append(texts[0])
            return fake_embed(texts, task)
        def gen(prompt="", max_tokens=300, *, messages=None):
            sent["m"] = messages
            return "ok sentence [1]"
        with mock.patch.object(llm, "embed", side_effect=emb), \
             mock.patch.object(llm, "generate_fast", side_effect=gen):
            qa.answer(idx, "and its limits?", conversation=c)
        self.assertEqual(queries, ["What is BERT? and its limits?"])
        self.assertEqual([m["role"] for m in sent["m"]], ["system", "user", "assistant", "user"])
        self.assertEqual([q for q, _ in c.pairs()], ["What is BERT?", "and its limits?"])


if __name__ == "__main__":
    unittest.main()
