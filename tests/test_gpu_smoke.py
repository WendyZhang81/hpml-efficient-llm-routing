"""CPU mocks verify smoke-runner control flow, NOT GPU feasibility or performance."""
import contextlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import gpu_smoke


def fake_torch(available=True):
    return types.SimpleNamespace(
        __version__='FAKE_NOT_REAL_GPU', float16='fp16',
        version=types.SimpleNamespace(cuda='FAKE'),
        cuda=types.SimpleNamespace(
            is_available=lambda: available, synchronize=Mock(), reset_peak_memory_stats=Mock(),
            get_device_name=lambda device: 'FAKE_GPU',
            get_device_properties=lambda device: types.SimpleNamespace(total_memory=16000),
            mem_get_info=lambda device: (8000, 16000),
            memory_allocated=lambda device: 1000,
            memory_reserved=lambda device: 2000,
            max_memory_allocated=lambda device: 3000,
            OutOfMemoryError=MemoryError))


def fake_pair(key):
    parameter = types.SimpleNamespace(device=types.SimpleNamespace(type='cuda', index=0), dtype='fp16')
    model = types.SimpleNamespace(parameters=lambda: [parameter], device='cuda:0',
                                  config=types.SimpleNamespace(_commit_hash='fake'))
    return object(), model


class SmokeRunnerTests(unittest.TestCase):
    def test_fixture_lengths(self):
        short, long = [gpu_smoke.word_count(gpu_smoke.format_question(item))
                       for item in gpu_smoke.SMOKE_QUESTIONS]
        self.assertLess(short, gpu_smoke.SMOKE_THRESHOLD)
        self.assertGreater(long, gpu_smoke.SMOKE_THRESHOLD)

    def run_case(self, torch, load=None, response=None):
        with tempfile.TemporaryDirectory() as folder, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict('sys.modules', {'torch': torch}))
            stack.enter_context(patch.object(gpu_smoke, 'validate_dependencies', return_value={}))
            loader = stack.enter_context(patch.object(gpu_smoke, 'load_model', side_effect=load or fake_pair))
            generator = stack.enter_context(patch.object(gpu_smoke, 'generate_answer',
                                                        return_value=response or {'raw_answer': 'B', 'input_tokens': 10, 'output_tokens': 1}))
            result = gpu_smoke.run_smoke(Path(folder) / 'run')
            saved = json.loads((Path(folder) / 'run/smoke_report.json').read_text())
            self.assertEqual(saved, result)
            return result, loader, generator

    def test_no_cuda_never_loads(self):
        result, load, generate = self.run_case(fake_torch(False))
        self.assertEqual(result['status'], 'blocked')
        self.assertEqual(result['requests'], [])
        load.assert_not_called()
        generate.assert_not_called()

    def test_mocked_success(self):
        torch = fake_torch()
        result, load, generate = self.run_case(torch)
        self.assertEqual(result['status'], 'passed')
        self.assertEqual([c.args[0] for c in load.call_args_list], ['small', 'large'])
        self.assertEqual(generate.call_count, 4)
        self.assertEqual(result['generation_counts'], {'small': 2, 'large': 2})
        self.assertEqual([r['selected_model'] for r in result['requests']], ['large', 'small', 'small', 'large'])
        self.assertTrue(all(r['route_calls'] == 1 and sum(r['generation_call_delta'].values()) == 1
                            for r in result['requests']))
        self.assertIn('both_resident', result['memory'])
        # Initial sync + 2 syncs per load + 2 syncs per request.
        self.assertEqual(torch.cuda.synchronize.call_count, 13)

    def test_oom_stops_before_requests(self):
        def load(key):
            if key == 'large':
                raise MemoryError('SIMULATED OOM')
            return fake_pair(key)
        result, loader, generate = self.run_case(fake_torch(), load=load)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(result['stage'], 'load_large')
        self.assertTrue(result['oom'])
        self.assertEqual(loader.call_count, 2)
        self.assertIn('after_small', result['memory'])
        self.assertNotIn('both_resident', result['memory'])
        generate.assert_not_called()

    def test_parse_failure_stops_and_preserves_output(self):
        result, load, generate = self.run_case(fake_torch(), response={'raw_answer': 'A or B'})
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(generate.call_count, 1)
        self.assertIsNone(result['requests'][0]['parsed_answer'])
        self.assertEqual(result['requests'][0]['raw_output'], 'A or B')


if __name__ == '__main__':
    unittest.main()
