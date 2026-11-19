"""Verify the bridge uses the tracked notebook, without running notebook cells."""
import json
from pathlib import Path
import tempfile
import unittest

import model_api
import gpu_smoke
import run_routed


class ModelAPITests(unittest.TestCase):
    def test_clients_use_official_functions(self):
        for client in (gpu_smoke, run_routed):
            self.assertIs(client.load_model, model_api.load_model)
            self.assertIs(client.generate_answer, model_api.generate_answer)
        self.assertEqual(model_api.NOTEBOOK_PATH.name, 'llm_routing_baselines.ipynb')
        self.assertNotIn('artifacts', str(model_api.NOTEBOOK_PATH))

    def test_top_level_side_effects_are_not_executed(self):
        notebook = json.loads(model_api.NOTEBOOK_PATH.read_text())
        notebook['cells'].insert(0, {'cell_type': 'code', 'source': ["raise RuntimeError('DO NOT RUN TOP LEVEL')"]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'official.ipynb'
            path.write_text(json.dumps(notebook))
            namespace = model_api._load_notebook_api(path)
        self.assertEqual(namespace['MODEL_IDS'], model_api.MODEL_IDS)
        self.assertEqual(namespace['format_question'](namespace['TEST_QUESTIONS'][0]),
                         model_api.format_question(model_api.TEST_QUESTIONS[0]))

    def test_missing_official_api_fails_without_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'official.ipynb'
            path.write_text(json.dumps({'cells': []}))
            with self.assertRaisesRegex(ValueError, 'missing'):
                model_api._load_notebook_api(path)
        with self.assertRaises(FileNotFoundError):
            model_api._load_notebook_api(path)

    def test_duplicate_api_fails_explicitly(self):
        notebook = json.loads(model_api.NOTEBOOK_PATH.read_text())
        notebook['cells'].append({'cell_type': 'code', 'source': ["MODEL_IDS = {}"]})
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'official.ipynb'
            path.write_text(json.dumps(notebook))
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                model_api._load_notebook_api(path)


if __name__ == '__main__':
    unittest.main()
