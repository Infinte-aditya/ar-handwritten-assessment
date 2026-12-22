#!/usr/bin/env python3
"""Tests for the terminal marking prototype."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import marker  # noqa: E402

HERE = Path(__file__).resolve().parent


class CanonicalTests(unittest.TestCase):
    def test_normalises_case_labels_punctuation(self):
        self.assertEqual(marker.canonical("  Answer: The  Force. "), "the force")
        self.assertEqual(marker.canonical("H₂O"), "h2o")

    def test_parse_number(self):
        self.assertEqual(marker.parse_number("x = 3"), 3.0)
        self.assertEqual(marker.parse_number("50 km/h"), 50.0)
        self.assertEqual(marker.parse_number("-2.5"), -2.5)
        self.assertEqual(marker.parse_number("3/4"), 0.75)
        self.assertIsNone(marker.parse_number("no number here"))

    def test_mentions_whole_words_only(self):
        self.assertTrue(marker.mentions("uses sunlight to grow", "sunlight"))
        self.assertTrue(marker.mentions("carbon dioxide is used", "carbon dioxide"))
        self.assertFalse(marker.mentions("the forcefield", "force"))
        self.assertFalse(marker.mentions("solar powered", "sola"))


class GraderTests(unittest.TestCase):
    def grade(self, question, answer):
        return marker.grade_question(marker.validate_question(question, 0), answer)

    def test_exact(self):
        q = {"id": "Q1", "marks": 2, "scheme": "exact", "answer": "Newton", "accept": ["N"]}
        self.assertEqual(self.grade(q, " newton ")[0], 2.0)
        self.assertEqual(self.grade(q, "N")[0], 2.0)
        self.assertEqual(self.grade(q, "Joule")[0], 0.0)
        self.assertEqual(self.grade(q, "")[0], 0.0)

    def test_numeric_tolerance(self):
        q = {"id": "Q", "marks": 3, "scheme": "numeric", "answer": 50, "tolerance": 0.5}
        self.assertEqual(self.grade(q, "50 km/h")[0], 3.0)
        self.assertEqual(self.grade(q, "50.4")[0], 3.0)
        self.assertEqual(self.grade(q, "51")[0], 0.0)
        self.assertEqual(self.grade(q, "lots")[0], 0.0)

    def test_choice(self):
        q = {"id": "Q", "marks": 2, "scheme": "choice", "answer": "B", "accept": ["Mitochondria"]}
        for answer in ("B", "b", "Option B", "B) Mitochondria", "Mitochondria", "mitochondria"):
            self.assertEqual(self.grade(q, answer)[0], 2.0, answer)
        self.assertEqual(self.grade(q, "C) Ribosome")[0], 0.0)
        self.assertEqual(self.grade(q, "")[0], 0.0)
        # "Nucleus" must not match because it is not an accepted word.
        self.assertEqual(self.grade(q, "Nucleus")[0], 0.0)

    def test_keywords_partial_credit(self):
        q = {
            "id": "Q",
            "marks": 4,
            "scheme": "keywords",
            "key_points": [
                {"point": "light", "keywords": ["light", "sunlight"], "marks": 2},
                {"point": "oxygen", "keywords": ["oxygen", "o2"], "marks": 2},
            ],
        }
        awarded, feedback = self.grade(q, "Plants use sunlight and release oxygen")
        self.assertEqual(awarded, 4.0)
        awarded, feedback = self.grade(q, "Plants use sunlight")
        self.assertEqual(awarded, 2.0)
        self.assertEqual(len(feedback), 2)
        self.assertEqual(self.grade(q, "plants")[0], 0.0)
        self.assertEqual(self.grade(q, "")[0], 0.0)

    def test_keywords_capped_at_question_marks(self):
        q = {
            "id": "Q",
            "marks": 3,
            "scheme": "keywords",
            "key_points": [
                {"point": "a", "keywords": ["alpha"], "marks": 2},
                {"point": "b", "keywords": ["beta"], "marks": 2},
            ],
        }
        self.assertEqual(self.grade(q, "alpha beta")[0], 3.0)

    def test_validation_rejects_bad_keys(self):
        bad = [
            {"id": "", "marks": 1, "scheme": "exact", "answer": "x"},
            {"id": "Q", "marks": 0, "scheme": "exact", "answer": "x"},
            {"id": "Q", "marks": 1, "scheme": "magic", "answer": "x"},
            {"id": "Q", "marks": 1, "scheme": "keywords", "key_points": []},
            {"id": "Q", "marks": 1, "scheme": "numeric", "answer": "not a number"},
        ]
        for raw in bad:
            with self.assertRaises(ValueError):
                marker.validate_question(raw, 0)


class EndToEndTests(unittest.TestCase):
    def test_sample_files(self):
        title, questions = marker.load_key(HERE / "answer_key.json")
        raw_answers = marker.load_answers(HERE / "answers.json")
        answers, warnings = marker.answers_by_question(questions, raw_answers)
        report = marker.evaluate(title, questions, answers, warnings)
        self.assertEqual(report.total, 20.0)
        self.assertEqual(report.awarded, 18.0)
        self.assertEqual(report.warnings, [])
        scores = {r.id: r.awarded for r in report.results}
        self.assertEqual(scores, {"Q1": 2, "Q2": 2, "Q3": 3, "Q4": 5, "Q5": 0, "Q6": 3, "Q7": 3})

    def test_text_answers_and_case_insensitive_ids(self):
        title, questions = marker.load_key(HERE / "answer_key.json")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "answers.txt"
            path.write_text("# student\nq1: newton\nQ2 = option B\n\nQ3: 3\nQ4: sunlight only\nQ6: 50\n", encoding="utf-8")
            raw = marker.load_answers(path)
        answers, warnings = marker.answers_by_question(questions, raw)
        report = marker.evaluate(title, questions, answers, warnings)
        self.assertEqual(report.warnings, [])
        scores = {r.id: r.awarded for r in report.results}
        self.assertEqual(scores["Q1"], 2)
        self.assertEqual(scores["Q2"], 2)
        self.assertEqual(scores["Q3"], 3)
        self.assertEqual(scores["Q4"], 1)
        self.assertEqual(scores["Q5"], 0)
        self.assertEqual(scores["Q7"], 0)

    def test_unknown_answer_id_warns(self):
        title, questions = marker.load_key(HERE / "answer_key.json")
        answers, warnings = marker.answers_by_question(questions, {"Q1": "Newton", "Q99": "x"})
        self.assertEqual(len(warnings), 1)
        self.assertIn("Q99", warnings[0])

    def test_cli_json_and_stdin(self):
        with tempfile.TemporaryDirectory() as tmp:
            key_path = Path(tmp) / "key.json"
            key_path.write_text(
                json.dumps([{"id": "Q1", "marks": 1, "scheme": "exact", "answer": "yes"}]),
                encoding="utf-8",
            )
            proc = subprocess.run(
                [sys.executable, str(HERE / "marker.py"), "--key", str(key_path), "--json"],
                input="Q1: yes\n",
                capture_output=True,
                text=True,
                check=True,
            )
        data = json.loads(proc.stdout)
        self.assertEqual(data["awarded"], 1.0)
        self.assertEqual(data["percentage"], 100.0)
        self.assertEqual(data["grade"], "A+")
        self.assertEqual(data["results"][0]["status"], "full")


if __name__ == "__main__":
    unittest.main()
