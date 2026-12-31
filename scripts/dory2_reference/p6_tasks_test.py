"""Independent, deterministic checks for the Dory2 P6 chat task set."""

import re
import unittest
import os
from pathlib import Path

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

import p6_tasks


TOKENIZER_PATH = os.environ.get("DORY2_TOKENIZER", "/opt/mldata_ssd/models/dory2/tokenizer.json")


def token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def independent_answer(task):
    """Recover each answer from the prompt facts, not from task metadata."""
    family = task["family"]
    facts = task["evidence"]
    if family == "record_lookup":
        text = facts[0]
        if task["kind"] == "list":
            match = re.search(r"(?:queue|очередь)=\[(\d+), (\d+), (\d+)\]", text)
            return [int(value) for value in match.groups()]
        match = re.search(r"(?:rack|стойка)=([A-Z0-9-]+)", text)
        return match.group(1)
    if family == "two_hop_join":
        route = re.search(r"(?:manifest|манифест)=([A-Z0-9-]+)", facts[0]).group(1)
        manifest = re.search(r"(?:Manifest|Манифест) ([A-Z0-9-]+):", facts[1]).group(1)
        dock = re.search(r"(?:dock|рампа)=([A-Z0-9-]+)", facts[1]).group(1)
        if route != manifest:
            raise AssertionError("The joined manifest does not match the selected route")
        return dock
    if family == "retrieved_arithmetic":
        left, right = map(int, re.search(r"(?:left|левое)=(\d+); (?:right|правое)=(\d+)", facts[0]).groups())
        return left + 2 * right
    if family == "state_update":
        line = facts[0]
        value = int(re.search(r"(?:start|старт)=(\d+)", line).group(1))
        operations = re.search(r"(?:operations|операции)=([^.]*)", line).group(1)
        for operation in operations.split(", "):
            if operation.startswith("set "):
                value = int(operation[4:])
            elif operation.startswith("+"):
                value += int(operation[1:])
            elif operation.startswith("-"):
                value -= int(operation[1:])
            else:
                raise AssertionError(f"Unknown state operation: {operation}")
        return value
    if family == "code_tracing":
        code = facts[0]
        steps = [int(value) for value in re.search(r"for step in \(([^)]+)\)", code).group(1).split(", ")]
        value = int(re.search(r"print\(replay_\d+\((\d+)\)\)", code).group(1))
        for step in steps:
            value = value - step if step % 2 else value + step // 2
        return value
    if family == "structured_extraction":
        match = re.search(r"serial=([^;]+); bay=(\d+); tags=\[([^]]+)\]", facts[0])
        return {
            "serial": match.group(1),
            "bay": int(match.group(2)),
            "tags": match.group(3).split(", "),
        }
    raise AssertionError(f"Unexpected family: {family}")


class P6TaskTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if Tokenizer is None or not Path(TOKENIZER_PATH).is_file():
            raise unittest.SkipTest("Native tokenizers package and DORY2 tokenizer.json are required")
        cls.tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    def test_task_inventory_lengths_and_evidence_distance(self):
        rows = p6_tasks.tasks(self.tokenizer)
        self.assertEqual(len(rows), 30)
        self.assertEqual(len({row["id"] for row in rows}), 30)
        self.assertEqual(len({row["prompt"] for row in rows}), 30)
        self.assertEqual(set(row["family"] for row in rows), set(p6_tasks.FAMILIES))
        self.assertEqual({family: sum(row["family"] == family for row in rows) for family in p6_tasks.FAMILIES},
                         {family: 5 for family in p6_tasks.FAMILIES})
        self.assertEqual(sum(row["language"] == "en" for row in rows), 15)
        self.assertEqual(sum(row["language"] == "ru" for row in rows), 15)

        standard_starts = []
        for row in rows:
            with self.subTest(task=row["id"]):
                self.assertRegex(row["id"], r"^[a-z0-9_]+$")
                self.assertIn(row["kind"], {"integer", "literal", "json", "list"})
                self.assertGreaterEqual(row["max_new"], 24)
                self.assertLessEqual(row["max_new"], 80)
                count = token_count(self.tokenizer, row["prompt"])
                if row["id"].endswith("_05"):
                    self.assertGreaterEqual(count, 3400)
                    self.assertLessEqual(count, 4090)
                else:
                    self.assertGreaterEqual(count, 1650)
                    self.assertLessEqual(count, 2600)
                for evidence in row["evidence"]:
                    self.assertLessEqual(len(evidence), 250)
                    self.assertEqual(row["prompt"].count(evidence), 1)
                    start = row["prompt"].find(evidence)
                    end = start + len(evidence)
                    evidence_end_tokens = token_count(self.tokenizer, row["prompt"][:end])
                    self.assertGreaterEqual(count - evidence_end_tokens, 1120)
                    if not row["id"].endswith("_05"):
                        standard_starts.append(token_count(self.tokenizer, row["prompt"][:start]))
        self.assertLess(min(standard_starts), 400)
        self.assertGreater(max(standard_starts), 800)

    def test_expected_answers_are_recomputed_from_cold_facts(self):
        for row in p6_tasks.tasks(self.tokenizer):
            with self.subTest(task=row["id"]):
                self.assertEqual(independent_answer(row), row["expected"])
                if row["kind"] == "integer":
                    self.assertIs(type(row["expected"]), int)
                elif row["kind"] == "literal":
                    self.assertIsInstance(row["expected"], str)
                    self.assertEqual(row["prompt"].count(row["expected"]), 1)
                    self.assertTrue(any(row["expected"] in evidence for evidence in row["evidence"]))
                elif row["kind"] == "json":
                    self.assertEqual(set(row["expected"]), {"serial", "bay", "tags"})
                    self.assertEqual(row["max_new"], 80)
                elif row["kind"] == "list":
                    self.assertIsInstance(row["expected"], list)
                    self.assertEqual(len(row["expected"]), 3)

    def test_lookup_and_join_include_plausible_decoys(self):
        for row in p6_tasks.tasks(self.tokenizer):
            if row["family"] == "record_lookup":
                with self.subTest(task=row["id"]):
                    prefix = "Запись " if row["language"] == "ru" else "Entry "
                    self.assertEqual(row["prompt"].count(prefix), 3)
            elif row["family"] == "two_hop_join":
                with self.subTest(task=row["id"]):
                    route_prefix = "Маршрут " if row["language"] == "ru" else "Route "
                    manifest_prefix = "Манифест " if row["language"] == "ru" else "Manifest "
                    self.assertEqual(row["prompt"].count(route_prefix), 2)
                    self.assertEqual(row["prompt"].count(manifest_prefix), 2)

    def test_length_probe_only_adds_distractors_before_the_question(self):
        original = [r for r in p6_tasks.tasks(self.tokenizer) if r["id"].endswith("_05")]
        extended = p6_tasks.tasks(self.tokenizer, extended=True)
        self.assertEqual(len(extended), 6)
        for short, long in zip(original, extended):
            with self.subTest(task=short["id"]):
                self.assertEqual(dict(long, prompt=short["prompt"]), short)
                prefix, instruction, question = short["prompt"].rsplit("\n", 2)
                self.assertTrue(long["prompt"].startswith(prefix + "\n"))
                self.assertTrue(long["prompt"].endswith("\n" + instruction + "\n" + question))
                self.assertGreaterEqual(token_count(self.tokenizer, long["prompt"]), 8176)
                self.assertLess(token_count(self.tokenizer, long["prompt"]), 8280)

    def test_task_generation_is_repeatable(self):
        self.assertEqual(p6_tasks.tasks(self.tokenizer), p6_tasks.tasks(self.tokenizer))


if __name__ == "__main__":
    unittest.main()
