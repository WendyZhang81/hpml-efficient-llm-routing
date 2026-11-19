"""No GPU or model downloads: guard the Colab package and original loader contract."""
from pathlib import Path
import types
import unittest
from unittest.mock import Mock, patch

import model_api as baseline
import gpu_smoke


class ColabContractTests(unittest.TestCase):
    def test_generation_settings_and_ids(self):
        self.assertEqual(baseline.MODEL_IDS, {
            'small': 'Qwen/Qwen2.5-1.5B-Instruct',
            'large': 'Qwen/Qwen2.5-3B-Instruct'})
        self.assertEqual(baseline.GENERATION_SETTINGS,
                         {'max_new_tokens': 8, 'do_sample': False, 'num_beams': 1})
        self.assertEqual(len(gpu_smoke.SMOKE_QUESTIONS), 2)

    def test_existing_loader_fp16_single_gpu_interface(self):
        for key in ('small', 'large'):
            for transformers_version, dtype_arg in [('4.57.6', 'dtype'), ('4.55.4', 'torch_dtype')]:
                with self.subTest(key=key, version=transformers_version):
                    torch = types.SimpleNamespace(float16='FP16', cuda=types.SimpleNamespace(is_available=lambda: True))
                    tokenizer_cls, model_cls = Mock(), Mock()
                    transformers = types.SimpleNamespace(AutoTokenizer=tokenizer_cls, AutoModelForCausalLM=model_cls)
                    with patch.dict('sys.modules', {'torch': torch, 'transformers': transformers}), \
                         patch('importlib.metadata.version', return_value=transformers_version):
                        tokenizer, model = baseline.load_model(key)
                    tokenizer_cls.from_pretrained.assert_called_once_with(baseline.MODEL_IDS[key])
                    model_cls.from_pretrained.assert_called_once_with(
                        baseline.MODEL_IDS[key], **{dtype_arg: 'FP16'}, device_map={'': 0})
                    model.eval.assert_called_once()
                    self.assertIs(tokenizer, tokenizer_cls.from_pretrained.return_value)

    def test_requirements_avoid_torch_replacement_flags(self):
        requirements = (Path(__file__).resolve().parents[1] / 'requirements.txt').read_text()
        entries = [line for line in requirements.splitlines() if line and not line.startswith('#')]
        self.assertIn('transformers==4.57.6', entries)
        self.assertIn('accelerate==1.12.0', entries)
        self.assertIn('torch>=2.2,<3', entries)
        self.assertFalse(any(line.startswith('--') for line in entries))


if __name__ == '__main__':
    unittest.main()
