import unittest
from benchmark import measure, summarize, validate


class BenchmarkTests(unittest.TestCase):
    def test_sync_and_parser_are_inside_correct_boundaries(self):
        events = []
        times = iter([1., 1.025])
        def clock():
            events.append("clock")
            return next(times)
        def generate(item):
            events.append("generate")
            return {"raw_answer": "B", "input_tokens": 12, "output_tokens": 1}
        def parser(text):
            events.append("parse")
            return text
        record = measure({"id": "x", "correct_answer": "B"}, generate,
                         lambda: events.append("sync"), parser, clock)
        self.assertEqual(events, ["sync", "clock", "generate", "sync", "parse", "clock"])
        self.assertAlmostEqual(record["e2e_ms"], 25)
        self.assertTrue(record["correct"])

    def test_throughput_uses_total_time_not_mean_of_rates(self):
        rows = [{"e2e_ms": ms, "output_tokens": 2, "correct": correct,
                 "parsed_answer": answer} for ms, correct, answer in
                [(100, True, "A"), (900, False, None)]]
        result = summarize(rows)
        self.assertEqual(result["requests_per_second"], 2)
        self.assertEqual(result["output_tokens_per_second"], 4)
        self.assertEqual(result["provisional_accuracy"], .5)
        self.assertEqual(result["invalid_answers"], 1)
        self.assertEqual(result["latency_p95_ms"], 860)

    def test_reject_duplicate_ids_and_empty_data(self):
        item = {"id": "x", "question": "Q", "choices": ["a", "b", "c", "d"], "correct_answer": "A"}
        with self.assertRaises(ValueError):
            validate([item, item])
        with self.assertRaises(ValueError):
            validate([])


if __name__ == "__main__":
    unittest.main()
