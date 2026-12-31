"""Independent checks for the fresh Dory2 P6 ground-truth task set."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import unittest

try:
    from tokenizers import Tokenizer
except ImportError:
    Tokenizer = None

import p6_fresh
import p6_quality


TOKENIZER_PATH = os.environ.get("DORY2_TOKENIZER", "/opt/mldata_ssd/models/dory2/tokenizer.json")


def answer_text(row):
    value = row["expected"]
    if row["kind"] == "json":
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return str(value)


def fields(record):
    """Parse only the explicit key/value facts in one source record."""
    body = record.split(":", 1)[1]
    result = {}
    for part in body.split(";"):
        if "=" not in part:
            continue
        key, value = part.strip().rstrip(".").split("=", 1)
        result[key.strip()] = value.strip()
    return result


def independent_answer(row):
    """Recompute the answer from marked packet records, ignoring metadata expected."""
    records = row["evidence"]
    question = row["prompt"].rsplit("\n", 1)[-1]

    if row["family"] == "booking_resolution":
        match = re.search(r"(?:booking|брони)\s+([A-Z0-9-]+)\s+(?:on|на)\s+(\d{4}-\d{2}-\d{2})", question)
        if not match:
            raise AssertionError(f"Could not parse booking question: {question}")
        booking, date = match.groups()
        base_record = next(line for line in records
                           if "approved base" in line or "утверждённая основа" in line)
        current = fields(base_record)
        if current["booking"] != booking or current["date"] != date:
            raise AssertionError("Question scope does not match the base booking")
        for record in records:
            values = fields(record)
            if values.get("booking") != booking or values.get("date") != date:
                continue
            if "accepted addendum" in record or "принятое дополнение" in record:
                current["room"] = values["replace_room"]
            if "signed date exception" in record or "подписанное исключение на дату" in record:
                current["setup"] = values["setup"]
        return {key: current[key] for key in ("room", "start", "setup")}

    if row["family"] == "release_exception":
        match = re.search(r"(?:For|Для)\s+([A-Za-z0-9-]+)\s+(?:on|на)\s+(.+?)\s+(?:on|на)\s+(\d{4}-\d{2}-\d{2})", question)
        if not match:
            raise AssertionError(f"Could not parse release question: {question}")
        package, platform, date = match.groups()
        releases = []
        exceptions = []
        previous = None
        for record in records:
            values = fields(record)
            if values.get("package") != package:
                continue
            if "-BASE:" in record:
                previous = values["previous"]
            elif "-RELEASE:" in record:
                releases.append(values)
            elif "-EX" in record and ("signed exception" in record or "подписанное исключение" in record):
                exceptions.append(values)
        matching = []
        for values in exceptions:
            if values.get("platform") != platform:
                continue
            if values.get("from", "0000-00-00") <= date <= values.get("through", "9999-99-99"):
                matching.append(values)
        if matching:
            return matching[-1]["version"]
        active = [value for value in releases if value["effective"] <= date]
        if active:
            return max(active, key=lambda value: value["effective"])["version"]
        return previous

    if row["family"] == "cue_revision":
        match = re.search(r"(?:For|Для)\s+([A-Z0-9-]+)\s+(?:on|на)\s+(\d{4}-\d{2}-\d{2})", question)
        if not match:
            raise AssertionError(f"Could not parse cue question: {question}")
        show, date = match.groups()
        base = next(fields(line) for line in records if "-BASE:" in line)
        if base["show"] != show or base["date"] != date:
            raise AssertionError("Question scope does not match the base cue sheet")
        cues = [int(value) for value in base["ordered_cues"].split(",")]
        for record in records:
            values = fields(record)
            if values.get("show") != show or values.get("date") != date:
                continue
            if "-A" in record and "replace" in values:
                old, new = map(int, values["replace"].split("->"))
                cues[cues.index(old)] = new
            if "-X" in record and "hold" in values:
                cues.remove(int(values["hold"]))
        return len(cues)

    if row["family"] == "field_kit_plan":
        match = re.search(r"(?:For|Для)\s+(KIT-[A-Z]+-\d+)\s+(?:on|на)\s+(\d{4}-\d{2}-\d{2})", question)
        if not match:
            raise AssertionError(f"Could not parse kit question: {question}")
        kit, event_date = match.groups()
        current = next(fields(line) for line in records if "-BASE:" in line)
        if current["kit"] != kit or current["event_date"] != event_date:
            raise AssertionError("Question scope does not match the base kit")
        for record in records:
            values = fields(record)
            if values.get("kit") != kit:
                continue
            for field in ("case", "adapter"):
                replacement = values.get(f"replace_{field}")
                if replacement:
                    current[field] = replacement
            if "-X" in record and values.get("event_date") == event_date:
                current["battery_count"] = values["battery_count"]
        return {"case": current["case"], "adapter": current["adapter"],
                "battery_count": int(current["battery_count"])}

    raise AssertionError(f"Unexpected family: {row['family']}")


class P6FreshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if Tokenizer is None or not Path(TOKENIZER_PATH).is_file():
            raise unittest.SkipTest("Native tokenizers package and DORY2 tokenizer.json are required")
        cls.tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

    def test_inventory_language_mix_and_prompt_length(self):
        rows = p6_fresh.tasks(self.tokenizer)
        self.assertEqual(len(rows), 16)
        self.assertEqual(len({row["id"] for row in rows}), 16)
        self.assertEqual(len({row["prompt"] for row in rows}), 16)
        self.assertEqual({family: sum(row["family"] == family for row in rows)
                          for family in p6_fresh.FAMILIES},
                         {family: 4 for family in p6_fresh.FAMILIES})
        for family in p6_fresh.FAMILIES:
            self.assertEqual(sum(row["family"] == family and row["language"] == "en" for row in rows), 2)
            self.assertEqual(sum(row["family"] == family and row["language"] == "ru" for row in rows), 2)

        for row in rows:
            with self.subTest(task=row["id"]):
                prompt_tokens = len(self.tokenizer.encode(row["prompt"], add_special_tokens=False).ids)
                self.assertGreaterEqual(prompt_tokens, 1600)
                self.assertLessEqual(prompt_tokens, 2400)
                self.assertIn(row["kind"], {"literal", "integer", "list", "json"})
                self.assertGreaterEqual(row["max_new"], 48)
                self.assertLessEqual(row["max_new"], 96)
                self.assertNotIn("<|", row["prompt"])

    def test_every_evidence_record_is_unambiguous_and_cold(self):
        for row in p6_fresh.tasks(self.tokenizer):
            with self.subTest(task=row["id"]):
                text = p6_quality.chat(row["prompt"])
                encoding = self.tokenizer.encode(text, add_special_tokens=False)
                boundary = encoding.offsets[len(encoding.ids) - p6_quality.HOT][0]
                self.assertGreater(len(encoding.ids), p6_quality.HOT)
                self.assertTrue(row["evidence"])
                for fact in row["evidence"]:
                    self.assertEqual(text.count(fact), 1)
                    self.assertLessEqual(text.index(fact) + len(fact), boundary)

    def test_expected_values_are_recomputed_from_source_facts(self):
        for row in p6_fresh.tasks(self.tokenizer):
            with self.subTest(task=row["id"]):
                self.assertEqual(row["expected"], independent_answer(row))
                self.assertTrue(p6_quality.answer(row["kind"], row["expected"], answer_text(row)))
                if row["kind"] == "integer":
                    wrong = str(row["expected"] + 1)
                elif row["kind"] == "literal":
                    wrong = row["expected"] + "x"
                else:
                    wrong = json.dumps({"wrong": True}, separators=(",", ":"))
                self.assertFalse(p6_quality.answer(row["kind"], row["expected"], wrong))


if __name__ == "__main__":
    unittest.main()
