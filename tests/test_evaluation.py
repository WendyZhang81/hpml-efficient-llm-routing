import json
from pathlib import Path
import tempfile
import unittest

from evaluation import build_prompt, evaluate_accuracy, load_predictions, parse_answer
from model_api import TEST_QUESTIONS, format_question


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.questions = [
            {**question, "subject": "smoke"}
            for question in TEST_QUESTIONS
        ]
        self.raw_answers = ["B", "C", "The answer is A"]
        self.baseline = [
            {"question_id": question["id"], "raw_answer": raw}
            for question, raw in zip(self.questions, self.raw_answers)
        ]

    def test_shared_prompt_and_parser(self):
        self.assertIs(build_prompt, format_question)
        self.assertEqual(parse_answer(" B "), "B")
        self.assertIsNone(parse_answer("The answer is A"))

    def test_baseline_and_routed_files_score_identically(self):
        routed = [
            {"question_id": row["question_id"], "raw_output": row["raw_answer"]}
            for row in self.baseline
        ]

        with tempfile.TemporaryDirectory() as directory:
            baseline_path = Path(directory) / "baseline.json"
            routed_path = Path(directory) / "requests.jsonl"

            baseline_path.write_text(
                json.dumps({"results": self.baseline}), encoding="utf-8"
            )
            routed_path.write_text(
                "".join(json.dumps(row) + "\n" for row in routed),
                encoding="utf-8",
            )

            baseline_report = evaluate_accuracy(
                self.questions, load_predictions(baseline_path)
            )
            routed_report = evaluate_accuracy(
                self.questions, load_predictions(routed_path)
            )

        self.assertEqual(baseline_report["records"], routed_report["records"])
        self.assertEqual(baseline_report["correct"], 1)
        self.assertEqual(baseline_report["total"], 3)
        self.assertEqual(baseline_report["parsed"], 2)

    def test_missing_and_duplicate_predictions_fail(self):
        with self.assertRaisesRegex(ValueError, "Missing 1 predictions"):
            evaluate_accuracy(self.questions, self.baseline[:-1])

        duplicated = self.baseline + [self.baseline[0]]
        with self.assertRaisesRegex(ValueError, "Duplicate prediction"):
            evaluate_accuracy(self.questions, duplicated)

    def test_invalid_reference_fails(self):
        mismatched = [dict(row) for row in self.baseline]
        mismatched[0]["correct_answer"] = "A"  # True reference is B.
        with self.assertRaisesRegex(ValueError, "Reference mismatch"):
            evaluate_accuracy(self.questions, mismatched)

        invalid_questions = [dict(row) for row in self.questions]
        invalid_questions[0]["correct_answer"] = "AB"
        with self.assertRaisesRegex(ValueError, "Invalid reference answer"):
            evaluate_accuracy(invalid_questions, self.baseline)


if __name__ == "__main__":
    unittest.main()