"""Shape, uniqueness, and cold-position checks for fresh prose tasks."""

from pathlib import Path
import os
import re
import unittest

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

import p6_fresh_prose
import p6_quality


TOKENIZER_PATH = Path(
    os.environ.get("DORY2_TOKENIZER", "/opt/mldata_ssd/models/dory2/tokenizer.json")
)


class FreshProseTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if Tokenizer is None or not TOKENIZER_PATH.is_file():
            raise unittest.SkipTest("Native tokenizers package and DORY2 tokenizer.json are required")
        cls.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        cls.tasks = p6_fresh_prose.tasks(cls.tokenizer)

    def test_inventory_schema_and_unique_ordered_checks(self):
        self.assertEqual(len(self.tasks), 8)
        self.assertEqual({task["id"] for task in self.tasks}, set(p6_fresh_prose.CHECKS))
        self.assertEqual(len({task["id"] for task in self.tasks}), 8)
        self.assertEqual(len({task["prompt"] for task in self.tasks}), 8)
        self.assertEqual({task["language"] for task in self.tasks}, {"en", "ru"})
        self.assertEqual(sum(task["language"] == "en" for task in self.tasks), 4)
        self.assertEqual(sum(task["language"] == "ru" for task in self.tasks), 4)

        all_checks = []
        for task_id, checks in p6_fresh_prose.CHECKS.items():
            with self.subTest(task=task_id):
                self.assertEqual(len(checks), 4)
                self.assertEqual(len(set(checks)), 4)
                self.assertTrue(all(isinstance(check, str) and check.strip() for check in checks))
                all_checks.extend(checks)
        self.assertEqual(len(set(all_checks)), 32)

        expected_keys = {
            "id", "family", "language", "prompt", "kind", "expected", "evidence", "max_new"
        }
        for task in self.tasks:
            with self.subTest(task=task["id"]):
                self.assertEqual(set(task), expected_keys)
                self.assertEqual(task["family"], "prose")
                self.assertEqual(task["kind"], "rubric")
                self.assertEqual(task["max_new"], 192)
                self.assertRegex(task["id"], r"[a-z0-9]+(?:_[a-z0-9]+)*")
                self.assertTrue(task["expected"].strip())
                self.assertEqual(len(task["evidence"]), 4)

    def test_packet_markers_and_answer_categories(self):
        evidence_all = [fact for task in self.tasks for fact in task["evidence"]]
        self.assertEqual(len(set(evidence_all)), 32)

        for task in self.tasks:
            prompt = task["prompt"]
            question = prompt.rsplit("Task:\n", 1)[-1]
            with self.subTest(task=task["id"]):
                self.assertEqual(prompt.count("Decision record:\n"), 1)
                self.assertEqual(prompt.count("Task:\n"), 1)
                expected_block = "Decision record:\n" + "\n".join(task["evidence"]) + "\n\n"
                self.assertIn(expected_block, prompt)
                self.assertTrue(prompt.endswith("Task:\n" + question))
                self.assertNotIn("\n", question)
                if task["language"] == "en":
                    self.assertIn("all four", question.lower())
                else:
                    self.assertIn("все четыре", question.lower())
                # A prior draft repeated the expected times and thresholds
                # in the hot question. Only list numbering belongs here.
                self.assertEqual(re.findall(r"\d+", question), ["1", "2", "3", "4"])
                for check in p6_fresh_prose.CHECKS[task["id"]]:
                    self.assertNotIn(check, question)
                for fact in task["evidence"]:
                    self.assertEqual(prompt.count(fact), 1)

    def test_dory_lengths_and_evidence_before_final_1024_tokens(self):
        tails = []
        for task in self.tasks:
            prompt = task["prompt"]
            token_count = len(self.tokenizer.encode(prompt).ids)
            with self.subTest(task=task["id"], token_count=token_count):
                self.assertGreaterEqual(token_count, 1600)
                self.assertLessEqual(token_count, 2400)
                for fact in task["evidence"]:
                    start = prompt.index(fact)
                    end = start + len(fact)
                    end_token = len(self.tokenizer.encode(prompt[:end]).ids)
                    suffix_tokens = len(self.tokenizer.encode(prompt[end:]).ids)
                    self.assertGreater(len(self.tokenizer.encode(prompt[:start]).ids), 100)
                    self.assertGreaterEqual(suffix_tokens, 1024)
                    self.assertLessEqual(end_token, token_count - 1024)

            tail = p6_fresh_prose._archive_tail(self.tokenizer, task["id"], task["language"])
            tail_tokens = len(self.tokenizer.encode(tail).ids)
            self.assertGreaterEqual(tail_tokens, 1080)
            self.assertLessEqual(tail_tokens, 1150)
            chat = p6_quality.chat(prompt)
            ids = self.tokenizer.encode(chat, add_special_tokens=False).ids
            hot = self.tokenizer.decode(ids[-p6_quality.HOT:], skip_special_tokens=False)
            # The entire FP16 suffix must fall inside the unrelated archive
            # and question, including the chat template.
            self.assertTrue(chat[chat.index(tail):].endswith(hot))
            tails.append(tail)
        self.assertEqual(len(set(tails)), 8)


if __name__ == "__main__":
    unittest.main()
