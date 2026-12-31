"""Shape and cold-position checks for the Dory2 P6 prose tasks."""

from pathlib import Path
import os
import re
import unittest

import p6_prose


TOKENIZER_PATH = Path(
    os.environ.get("DORY2_TOKENIZER", "/opt/mldata_ssd/models/dory2/tokenizer.json")
)


class ProseTaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not TOKENIZER_PATH.is_file():
            raise unittest.SkipTest(f"Dory2 tokenizer is unavailable: {TOKENIZER_PATH}")
        try:
            from tokenizers import Tokenizer
        except ImportError as error:
            raise unittest.SkipTest("the tokenizers package is unavailable") from error
        cls.tokenizer = Tokenizer.from_file(str(TOKENIZER_PATH))
        cls.tasks = p6_prose.tasks(cls.tokenizer)

    def test_task_inventory_and_schema(self):
        self.assertEqual(len(self.tasks), 8)
        self.assertEqual(set(p6_prose.CHECKS), {task["id"] for task in self.tasks})
        for fields in p6_prose.CHECKS.values():
            self.assertEqual(len(set(fields)), 4)
            self.assertTrue(all(field.strip() for field in fields))
        self.assertEqual(len({task["id"] for task in self.tasks}), 8)
        self.assertTrue(all(re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)*", task["id"]) for task in self.tasks))
        self.assertEqual({task["language"] for task in self.tasks}, {"en", "ru"})
        self.assertEqual(sum(task["language"] == "en" for task in self.tasks), 4)
        self.assertEqual(sum(task["language"] == "ru" for task in self.tasks), 4)
        expected_keys = {"id", "family", "language", "prompt", "kind", "expected", "evidence", "max_new"}
        for task in self.tasks:
            with self.subTest(task=task["id"]):
                self.assertEqual(set(task), expected_keys)
                self.assertEqual(task["family"], "prose")
                self.assertEqual(task["kind"], "rubric")
                self.assertEqual(task["max_new"], 224)
                self.assertIn("Task:\n", task["prompt"])
                self.assertEqual(task["prompt"].count("Task:\n"), 1)
                self.assertTrue(task["expected"].strip())
                self.assertIsInstance(task["evidence"], list)
                self.assertGreaterEqual(len(task["evidence"]), 2)

    def test_context_lengths_and_evidence_cold_positions(self):
        for task in self.tasks:
            prompt = task["prompt"]
            tokens = self.tokenizer.encode(prompt).ids
            with self.subTest(task=task["id"], token_count=len(tokens)):
                self.assertGreaterEqual(len(tokens), 1500)
                self.assertLessEqual(len(tokens), 2300)
                for fact in task["evidence"]:
                    self.assertIsInstance(fact, str)
                    self.assertLessEqual(len(fact), 250)
                    self.assertEqual(prompt.count(fact), 1)
                    start = prompt.index(fact)
                    end = start + len(fact)
                    prefix_count = len(self.tokenizer.encode(prompt[:start]).ids)
                    suffix_count = len(self.tokenizer.encode(prompt[end:]).ids)
                    self.assertGreater(prefix_count, 100)
                    self.assertGreaterEqual(suffix_count, 1061)
                    # The exact evidence must finish before the final 1024 tokens.
                    self.assertGreaterEqual(suffix_count, 1024)


if __name__ == "__main__":
    unittest.main()
