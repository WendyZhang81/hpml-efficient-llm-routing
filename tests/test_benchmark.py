import unittest
from benchmark import measure, summarize, validate, routed_generate
from routing import RandomRouter


class BenchmarkTests(unittest.TestCase):
    def test_routed_request_calls_only_selected_model(self):
        calls = []
        def generator(key):
            def generate(item):
                calls.append(key)
                return {"raw_answer": "A", "input_tokens": 5, "output_tokens": 1}
            return generate
        item = {"id": "x", "question": "Q", "choices": ["a", "b", "c", "d"], "correct_answer": "A"}
        generators = {key: generator(key) for key in ("small", "large")}
        response = routed_generate(item, RandomRouter(1, 42), generators)
        self.assertEqual(calls, ["small"])
        self.assertEqual(response["selected_model"], "small")

    def test_random_pass_reset_preserves_route_sequence(self):
        sequences = []
        for repetition in range(3):
            router = RandomRouter(.5, 42)
            sequences.append([router.route("Q").selected_model for _ in range(20)])
        self.assertEqual(sequences[0], sequences[1])
        self.assertEqual(sequences[1], sequences[2])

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
