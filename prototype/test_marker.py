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


class BatchGradingTests(unittest.TestCase):
    def setUp(self):
        self.title, self.questions = marker.load_key(HERE / "answer_key.json")

    def test_load_batch_from_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            # Student 1
            (tmp_path / "alice.json").write_text(
                json.dumps({"Q1": "Newton", "Q2": "Mitochondria", "Q3": "3", "Q4": "light water co2 glucose oxygen", "Q5": "2", "Q6": "50", "Q7": "H2O"}),
                encoding="utf-8"
            )
            # Student 2
            (tmp_path / "bob.txt").write_text(
                "Q1: N\nQ2: B\nQ3: 2\nQ4: photosynthesis only\nQ5: 1\nQ6: 50.5\nQ7: H2O\n",
                encoding="utf-8"
            )
            # Invalid file (should be skipped with warning)
            (tmp_path / "bad.pdf").write_text("not an answer file", encoding="utf-8")

            student_answers, warnings = marker.load_batch_answers(tmp_path, self.questions)
            self.assertEqual(set(student_answers.keys()), {"alice", "bob"})
            self.assertEqual(student_answers["alice"]["Q1"], "Newton")
            self.assertEqual(student_answers["bob"]["Q3"], "2")
            self.assertTrue(any("bad.pdf" in w for w in warnings))

    def test_load_batch_from_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "class.csv"
            csv_path.write_text(
                "student,Q1,Q2,Q3,Q4,Q5,Q6,Q7\n"
                'Alice,Newton,Mitochondria,3,"light water co2 glucose oxygen",2,50,H2O\n'
                "Bob,N,B,2,photosynthesis only,1,50.5,H2O\n",
                encoding="utf-8"
            )
            student_answers, warnings = marker.load_batch_answers(csv_path, self.questions)
            self.assertEqual(set(student_answers.keys()), {"Alice", "Bob"})
            self.assertEqual(student_answers["Alice"]["Q1"], "Newton")
            self.assertEqual(student_answers["Bob"]["Q5"], "1")

    def test_csv_missing_question_column_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "class.csv"
            csv_path.write_text("student,Q1,Q2\nAlice,Newton,Mitochondria\n", encoding="utf-8")
            student_answers, warnings = marker.load_batch_answers(csv_path, self.questions)
            self.assertTrue(any("missing columns" in w.lower() for w in warnings))

    def test_csv_unknown_question_column_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "class.csv"
            csv_path.write_text("student,Q1,Q99\nAlice,Newton,X\n", encoding="utf-8")
            with self.assertRaises(ValueError) as cm:
                marker.load_batch_answers(csv_path, self.questions)
            self.assertIn("Q99", str(cm.exception))

    def test_csv_duplicate_student_warns(self):
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "class.csv"
            csv_path.write_text(
                "student,Q1\nAlice,Newton\nAlice,N\n",
                encoding="utf-8"
            )
            student_answers, warnings = marker.load_batch_answers(csv_path, self.questions)
            self.assertEqual(len(student_answers), 1)
            self.assertTrue(any("duplicate" in w.lower() for w in warnings))

    def test_evaluate_batch_computes_statistics(self):
        student_answers = {
            "Alice": {"Q1": "Newton", "Q2": "Mitochondria", "Q3": "3", "Q4": "light water co2 glucose oxygen", "Q5": "2", "Q6": "50", "Q7": "H2O"},
            "Bob": {"Q1": "N", "Q2": "B", "Q3": "2", "Q4": "photosynthesis only", "Q5": "1", "Q6": "50.5", "Q7": "H2O"},
            "Charlie": {"Q1": "Newton", "Q2": "C", "Q3": "4", "Q4": "sunlight releases o2", "Q5": "1", "Q6": "48", "Q7": "Water"},
        }
        batch = marker.evaluate_batch(self.title, self.questions, student_answers)
        self.assertEqual(len(batch.students), 3)
        # Alice: 20/20 = 100%, Bob: 10/20 = 50%, Charlie: 4/20 = 20%
        self.assertAlmostEqual(batch.class_average, (100.0 + 50.0 + 20.0) / 3, places=1)
        self.assertEqual(batch.highest, 100.0)
        self.assertEqual(batch.lowest, 20.0)
        self.assertIn("Q1", batch.per_question_avg)
        self.assertEqual(batch.total_questions, 7)

    def test_batch_cli_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "alice.json").write_text(
                json.dumps({"Q1": "Newton", "Q2": "Mitochondria", "Q3": "3"}),
                encoding="utf-8"
            )
            key_path = HERE / "answer_key.json"
            proc = subprocess.run(
                [sys.executable, str(HERE / "marker.py"), "--key", str(key_path), "--batch", str(tmp_path), "--json"],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(len(data["students"]), 1)
            self.assertEqual(data["students"][0]["student"], "alice")
            # Only Q1, Q2, Q3 answered correctly out of 7 questions (20 marks total)
            self.assertEqual(data["class_average"], 35.0)

    def test_batch_cli_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "class.csv"
            csv_path.write_text("student,Q1,Q2\nAlice,Newton,Mitochondria\nBob,N,B\n", encoding="utf-8")
            key_path = HERE / "answer_key.json"
            proc = subprocess.run(
                [sys.executable, str(HERE / "marker.py"), "--key", str(key_path), "--batch", str(csv_path), "--json"],
                capture_output=True, text=True, check=True,
            )
            data = json.loads(proc.stdout)
            self.assertEqual(len(data["students"]), 2)
            self.assertEqual(data["students"][0]["student"], "Alice")

    def test_batch_cli_out_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            csv_path = tmp_path / "class.csv"
            csv_path.write_text("student,Q1\nAlice,Newton\nBob,N\n", encoding="utf-8")
            out_path = tmp_path / "out.csv"
            key_path = HERE / "answer_key.json"
            proc = subprocess.run(
                [sys.executable, str(HERE / "marker.py"), "--key", str(key_path), "--batch", str(csv_path), "--out", str(out_path)],
                capture_output=True, text=True, check=True,
            )
            self.assertTrue(out_path.exists())
            content = out_path.read_text(encoding="utf-8")
            self.assertIn("Alice", content)
            self.assertIn("Bob", content)
            self.assertIn("Q1", content)
            self.assertIn("total_awarded", content)

    def test_batch_out_requires_batch(self):
        key_path = HERE / "answer_key.json"
        proc = subprocess.run(
            [sys.executable, str(HERE / "marker.py"), "--key", str(key_path), "--out", "out.csv"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--out requires --batch", proc.stderr)


class VisionClientTests(unittest.TestCase):
    def test_create_provider_invalid_no_key(self):
        import vision_client
        with self.assertRaises(ValueError) as cm:
            vision_client.create_provider(provider_name="openrouter", api_key=None)
        self.assertIn("VISION_API_KEY", str(cm.exception))

    def test_create_provider_invalid_provider(self):
        import vision_client
        with self.assertRaises(ValueError) as cm:
            vision_client.create_provider(provider_name="unknown", api_key="test")
        self.assertIn("unknown", str(cm.exception).lower())

    def test_questions_to_specs(self):
        import vision_client
        questions = [{
            "id": "Q1", "prompt": "What is 2+2?", "marks": 2, "scheme": "exact",
            "answer": "4", "accept": ["four"]
        }, {
            "id": "Q2", "prompt": "Solve x+1=3", "marks": 3, "scheme": "numeric",
            "answer": 2, "tolerance": 0.5
        }, {
            "id": "Q3", "prompt": "Choose A or B", "marks": 2, "scheme": "choice",
            "answer": "A", "accept": ["Option A"]
        }, {
            "id": "Q4", "prompt": "Explain photosynthesis", "marks": 5, "scheme": "keywords",
            "key_points": [{"point": "light", "keywords": ["light", "sun"], "marks": 2}]
        }]
        specs = vision_client.questions_to_specs(questions)
        self.assertEqual(len(specs), 4)
        self.assertEqual(specs[0].id, "Q1")
        self.assertEqual(specs[0].scheme, "exact")
        self.assertEqual(specs[0].answer_key["answer"], "4")
        self.assertEqual(specs[1].scheme, "numeric")
        self.assertEqual(specs[1].answer_key["answer"], 2)
        self.assertEqual(specs[2].scheme, "choice")
        self.assertEqual(specs[3].scheme, "keywords")

    def test_vision_result_dataclass(self):
        from vision_client import VisionResult
        r = VisionResult(question_id="Q1", mark=2.0, max_mark=2.0, confidence=0.9, rationale="Correct")
        self.assertEqual(r.question_id, "Q1")
        self.assertEqual(r.mark, 2.0)

    def test_vision_response_dataclass(self):
        from vision_client import VisionResponse, VisionResult
        r = VisionResponse(
            results=[VisionResult("Q1", 2.0, 2.0, 0.9, "ok")],
            tokens_used=100, cost_usd=0.001, latency_ms=500, request_id="abc123"
        )
        self.assertEqual(r.tokens_used, 100)
        self.assertEqual(r.cost_usd, 0.001)

    def test_marker_vision_flag_requires_answers(self):
        import subprocess, sys
        key_path = HERE / "answer_key.json"
        proc = subprocess.run(
            [sys.executable, str(HERE / "marker.py"), "--key", str(key_path), "--vision"],
            capture_output=True, text=True,
        )
        self.assertEqual(proc.returncode, 2)
        # API key check happens before answers source check
        self.assertIn("VISION_API_KEY", proc.stderr)

    def test_marker_vision_with_stdin(self):
        import subprocess, sys
        key_path = HERE / "answer_key.json"
        proc = subprocess.run(
            [sys.executable, str(HERE / "marker.py"), "--key", str(key_path), "--vision"],
            input="Q1: Newton\nQ2: Mitochondria\nQ3: 3\nQ4: light\nQ5: 2\nQ6: 50\nQ7: H2O\n",
            capture_output=True, text=True,
        )
        # Should fail gracefully without API key (vision fallback)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("VISION_API_KEY", proc.stderr)


if __name__ == "__main__":
    unittest.main()
