import ast
import json
import inspect
from pathlib import Path
import unittest
import tempfile
import types
from unittest.mock import patch
from unittest.mock import Mock

from routing import (RandomRouter, PromptLengthRouter, RoutedPipeline,
                     RouteDecision, parse_answer)
import model_api as baseline


class RandomTests(unittest.TestCase):
    def test_seed(self):
        a, b = RandomRouter(0.37, 123), RandomRouter(0.37, 123)
        self.assertEqual([a.route('x').selected_model for _ in range(100)],
                         [b.route('x').selected_model for _ in range(100)])

    def test_zero(self):
        router = RandomRouter(0)
        self.assertTrue(all(router.route('x').selected_model == 'large' for _ in range(30)))

    def test_one(self):
        router = RandomRouter(1)
        self.assertTrue(all(router.route('x').selected_model == 'small' for _ in range(30)))

    def test_invalid(self):
        for probability in (-0.1, 1.1, float('nan'), float('inf')):
            with self.subTest(probability=probability), self.assertRaises(ValueError):
                RandomRouter(probability)


class LengthTests(unittest.TestCase):
    def test_below(self):
        self.assertEqual(PromptLengthRouter(2).route('one').selected_model, 'small')

    def test_equal(self):
        self.assertEqual(PromptLengthRouter(2).route('one two').selected_model, 'small')

    def test_above(self):
        self.assertEqual(PromptLengthRouter(2).route('one two three').selected_model, 'large')

    def test_custom_length(self):
        decision = PromptLengthRouter(2, len, 'characters').route('abc')
        self.assertEqual(decision.metadata['prompt_length'], 3)
        self.assertEqual(decision.metadata['length_unit'], 'characters')
        self.assertEqual(decision.selected_model, 'large')

    def test_invalid_threshold(self):
        for threshold in (-1, float('nan'), float('inf')):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                PromptLengthRouter(threshold)


class PipelineTests(unittest.TestCase):
    def test_exactly_one_route_and_model(self):
        for selected in ('small', 'large'):
            with self.subTest(selected=selected):
                router = Mock()
                router.route.return_value = RouteDecision(selected, 0, 1)
                generators = {key: Mock(return_value={'raw_answer': ' B ',
                              'input_tokens': 10, 'output_tokens': 1})
                              for key in ('small', 'large')}
                synchronize = Mock()
                pipeline = RoutedPipeline(router, generators, baseline.format_question,
                                          synchronize=synchronize)
                record = pipeline.run(baseline.TEST_QUESTIONS[0])
                router.route.assert_called_once_with(record['prompt'])
                self.assertEqual(sum(g.call_count for g in generators.values()), 1)
                generators[selected].assert_called_once()
                generators['large' if selected == 'small' else 'small'].assert_not_called()
                self.assertEqual(synchronize.call_count, 2)
                self.assertEqual(record['selected_model'], selected)
                self.assertTrue(record['correct'])
                for key in ('router_latency_ms', 'generation_latency_ms',
                            'parsing_latency_ms', 'end_to_end_latency_ms'):
                    self.assertGreaterEqual(record[key], 0)
                self.assertGreaterEqual(record['end_to_end_latency_ms'],
                                        record['generation_latency_ms'] + record['parsing_latency_ms'])
                self.assertEqual(record['input_tokens'], 10)
                self.assertEqual(record['output_tokens'], 1)
                json.dumps(record)

    def test_parser(self):
        for raw in ('A', ' B ', 'C.', 'D\n'):
            self.assertIn(parse_answer(raw), 'ABCD')
        for raw in ('', 'A or B', 'Answer: B', 'AB', 'b'):
            self.assertIsNone(parse_answer(raw))

    def test_invalid_model(self):
        with self.assertRaises(ValueError):
            RouteDecision('other', 0, 0)

    def test_invalid_generators(self):
        with self.assertRaises(ValueError):
            RoutedPipeline(RandomRouter(), {}, str)

    def test_no_reference(self):
        item = dict(baseline.TEST_QUESTIONS[0])
        del item['correct_answer']
        pipeline = RoutedPipeline(RandomRouter(1),
                                  {k: lambda item: {'raw_answer': '?'} for k in ('small', 'large')},
                                  baseline.format_question)
        self.assertIsNone(pipeline.run(item)['correct'])

    def test_e2e_includes_router_and_parsing(self):
        clock = [0.0]
        router = Mock()
        def route(prompt):
            clock[0] += 0.003
            return RouteDecision('small', 3.0, 1)
        def generate(item):
            clock[0] += 0.005
            return {'raw_answer': 'B'}
        def parse(raw):
            clock[0] += 0.002
            return 'B'
        router.route.side_effect = route
        pipeline = RoutedPipeline(router, {'small': generate, 'large': generate},
                                  baseline.format_question, parser=parse)
        with patch('routing.perf_counter', side_effect=lambda: clock[0]):
            record = pipeline.run(baseline.TEST_QUESTIONS[0])
        self.assertAlmostEqual(record['end_to_end_latency_ms'], 10)
        self.assertAlmostEqual(record['generation_latency_ms'], 5)
        self.assertAlmostEqual(record['parsing_latency_ms'], 2)

    def test_runner_reuses_existing_generation(self):
        import run_routed
        fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=Mock()))
        pairs = {key: (object(), types.SimpleNamespace(device='cuda:0',
                 config=types.SimpleNamespace(_commit_hash='fake_revision')))
                 for key in ('small', 'large')}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'run'
            with patch.dict('sys.modules', {'torch': fake_torch}), \
                 patch('sys.argv', ['run_routed.py', '--router', 'random',
                       '--small-probability', '1', '--output', str(output)]), \
                 patch.object(run_routed, 'check_environment', return_value={'cuda_available': True}), \
                 patch.object(run_routed, 'load_model', side_effect=lambda key: pairs[key]) as load, \
                 patch.object(run_routed, 'generate_answer', return_value={'raw_answer': 'B'}) as generate:
                run_routed.main()
            self.assertEqual([call.args[0] for call in load.call_args_list], ['small', 'large'])
            self.assertEqual(generate.call_count, len(baseline.TEST_QUESTIONS))
            for call in generate.call_args_list:
                self.assertIs(call.args[1], pairs['small'][0])
                self.assertIs(call.args[2], pairs['small'][1])
            records = [json.loads(line) for line in (output / 'requests.jsonl').read_text().splitlines()]
            self.assertEqual(len(records), len(baseline.TEST_QUESTIONS))
            self.assertEqual(json.loads((output / 'run_manifest.json').read_text())['status'], 'completed')

    def test_original_definitions_unchanged(self):
        notebook = json.loads(baseline.NOTEBOOK_PATH.read_text())
        original = {}
        for cell in notebook['cells']:
            if cell['cell_type'] == 'code':
                for node in ast.parse(''.join(cell['source'])).body:
                    if isinstance(node, ast.FunctionDef):
                        original[node.name] = ast.dump(node)
        for name in baseline.FUNCTION_NAMES:
            loaded = ast.parse(inspect.getsource(getattr(baseline, name))).body[0]
            self.assertEqual(ast.dump(loaded), original[name])
            self.assertTrue(getattr(baseline, name).__code__.co_filename.startswith(str(baseline.NOTEBOOK_PATH)))


if __name__ == '__main__':
    unittest.main()
