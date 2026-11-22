"""Synthetic TRAIN fixtures only: no Qwen downloads or real held-out scoring."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import model_api
import training_labels as labels
from learned_router import LearnedRouter
from routing import RouteDecision, RoutedPipeline


class LearnedRouterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.data = Path(self.tmp.name)
        self.questions = [
            {'id': f'train_{i}', 'subject': 'synthetic', 'question': question,
             'choices': ['option alpha', 'option beta', 'option gamma', 'option delta'], 'correct_answer': 'B'}
            for i, question in enumerate(['traincommon arithmetic', 'traincommon science',
                                          'traincommon history', 'traincommon geography'])]
        raw = (json.dumps(self.questions) + '\n').encode()
        (self.data / 'mmlu_train.json').write_bytes(raw)
        manifest = {'dataset': 'synthetic_only', 'revision': 'fixture', 'seed': 42,
                    'splits': {'train': {'file': 'mmlu_train.json', 'count': 4,
                                        'sha256': hashlib.sha256(raw).hexdigest()}}}
        (self.data / 'mmlu_manifest.json').write_text(json.dumps(manifest))
        for split, word in [('validation', 'validationsecrettoken'), ('test', 'testsecrettoken')]:
            (self.data / f'mmlu_{split}.json').write_text(json.dumps([
                {**self.questions[0], 'id': split + '_0', 'question': word}]))
        patcher = patch.object(labels, 'DATA_DIR', self.data)
        patcher.start();self.addCleanup(patcher.stop)
        outputs = {'train_0': ' B. ', 'train_1': 'A', 'train_2': 'Answer: B', 'train_3': 'B'}
        self.generate = Mock(side_effect=lambda item: {'raw_answer': outputs[item['id']], 'input_tokens': 10, 'output_tokens': 2})
        self.payload = labels.generate_training_labels(self.generate)

    def fit(self, **kwargs):
        return LearnedRouter.fit(self.payload, **kwargs)

    def test_correct_label_one(self):
        self.assertEqual(self.payload['records'][0]['small_correct'], 1)
        self.assertEqual(self.payload['records'][0]['small_prediction'], 'B')

    def test_wrong_label_zero(self):
        self.assertEqual(self.payload['records'][1]['small_correct'], 0)

    def test_invalid_label_zero(self):
        self.assertEqual(self.payload['records'][2]['small_correct'], 0)
        self.assertIsNone(self.payload['records'][2]['small_prediction'])

    def test_exactly_one_generation_per_train_question(self):
        self.assertEqual(self.generate.call_count, 4)
        self.assertEqual([c.args[0]['id'] for c in self.generate.call_args_list], [q['id'] for q in self.questions])
        for question, row in zip(self.questions, self.payload['records']):
            self.assertEqual(row['router_text'], model_api.format_question(question))
        self.assertEqual(labels.generate_training_labels(self.generate), self.payload)

    def test_json_and_jsonl_roundtrip(self):
        for suffix in ('json', 'jsonl'):
            path = self.data / ('train_labels.' + suffix)
            labels.save_labels(self.payload, path)
            self.assertEqual(labels.load_labels(path), self.payload)
            with self.assertRaises(FileExistsError):
                labels.save_labels(self.payload, path)

    def test_fit_only_train_texts_and_targets(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        tfidf_fit = TfidfVectorizer.fit_transform
        lr_fit = LogisticRegression.fit
        with patch.object(TfidfVectorizer, 'fit_transform', autospec=True, side_effect=tfidf_fit) as tf, \
             patch.object(LogisticRegression, 'fit', autospec=True, side_effect=lr_fit) as lr:
            router = self.fit()
        tf.assert_called_once();lr.assert_called_once()
        self.assertEqual(list(tf.call_args.args[1]), [r['router_text'] for r in self.payload['records']])
        self.assertEqual(lr.call_args.args[1].shape[0], len(self.questions))
        self.assertEqual(list(lr.call_args.args[2]), [1, 0, 0, 1])
        vocabulary = dict(router.pipeline.named_steps['tfidf'].vocabulary_)
        router.route('validationsecrettoken testsecrettoken')
        self.assertNotIn('validationsecrettoken', vocabulary)
        self.assertNotIn('testsecrettoken', vocabulary)
        self.assertEqual(router.pipeline.named_steps['tfidf'].vocabulary_, vocabulary)

    def test_no_validation_or_test_file_reads_during_fit(self):
        read_text, read_bytes = Path.read_text, Path.read_bytes
        def safe_text(path, *a, **kw):
            if path.name in {'mmlu_validation.json', 'mmlu_test.json'}:
                raise AssertionError('held-out data must not be opened')
            return read_text(path, *a, **kw)
        def safe_bytes(path, *a, **kw):
            if path.name in {'mmlu_validation.json', 'mmlu_test.json'}:
                raise AssertionError('held-out data must not be opened')
            return read_bytes(path, *a, **kw)
        with patch.object(Path, 'read_text', safe_text), patch.object(Path, 'read_bytes', safe_bytes):
            self.fit()

    def test_validation_records_rejected_before_fit(self):
        self.check_foreign_split('validation')

    def test_test_records_rejected_before_fit(self):
        self.check_foreign_split('test')

    def check_foreign_split(self, split):
        for kind in ('metadata', 'mixed_row'):
            payload = copy.deepcopy(self.payload)
            if kind == 'metadata':payload['metadata']['split'] = split
            else:payload['records'][0]['question_id'] = split + '_0'
            with self.subTest(kind=kind), patch('sklearn.pipeline.Pipeline.fit') as fit:
                with self.assertRaises(ValueError):LearnedRouter.fit(payload)
                fit.assert_not_called()

    def test_stale_hash_rejected(self):
        payload = copy.deepcopy(self.payload);payload['metadata']['split_sha256'] = 'wrong'
        with self.assertRaises(ValueError):LearnedRouter.fit(payload)
        with (self.data / 'mmlu_train.json').open('a') as out:out.write(' ')
        with self.assertRaisesRegex(ValueError, 'hash'):labels.load_train()

    def test_altered_features_reference_or_labels_rejected(self):
        for field,value in [('router_text', 'testsecrettoken'), ('reference_answer', 'A'),
                            ('small_correct', 0), ('small_prediction', 'D')]:
            payload = copy.deepcopy(self.payload);payload['records'][0][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                LearnedRouter.fit(payload)

    def test_missing_and_duplicate_rows_rejected(self):
        for rows in (self.payload['records'][:-1], self.payload['records'] + [self.payload['records'][0]]):
            payload = {**self.payload, 'records': rows}
            with self.assertRaises(ValueError):LearnedRouter.fit(payload)

    def test_probability_and_route_decision(self):
        decision = self.fit().route(self.payload['records'][0]['router_text'])
        self.assertIsInstance(decision, RouteDecision)
        self.assertGreaterEqual(decision.score, 0);self.assertLessEqual(decision.score, 1)
        self.assertGreaterEqual(decision.router_latency_ms, 0)
        self.assertEqual(decision.metadata['router_type'], 'tfidf_logistic')
        self.assertEqual(decision.metadata['small_correct_probability'], decision.score)
        self.assertEqual(decision.metadata['threshold'], 0.5)

    def test_threshold_below_equal_above_probability(self):
        import numpy as np
        pipeline = Mock();pipeline.classes_ = np.array([0, 1])
        pipeline.predict_proba.return_value = np.array([[0.3, 0.7]])
        for threshold, selected in [(0.69, 'small'), (0.7, 'small'), (0.71, 'large')]:
            self.assertEqual(LearnedRouter(pipeline, threshold, {}).route('prompt').selected_model, selected)

    def test_invalid_threshold_rejected(self):
        for threshold in (-0.1, 1.1, float('nan'), float('inf')):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):self.fit(threshold=threshold)

    def test_invalid_probability_rejected(self):
        import numpy as np
        pipeline = Mock();pipeline.classes_ = np.array([0, 1])
        pipeline.predict_proba.return_value = np.array([[0., float('nan')]])
        with self.assertRaises(ValueError):LearnedRouter(pipeline, 0.5, {}).route('prompt')

    def test_save_load_predictions_identical(self):
        router = self.fit();path = self.data / 'router.joblib'
        router.save(path);loaded = LearnedRouter.load(path)
        self.assertEqual(loaded.training_metadata, router.training_metadata)
        for row in self.payload['records']:
            a,b = router.route(row['router_text']),loaded.route(row['router_text'])
            self.assertEqual(a.score,b.score);self.assertEqual(a.selected_model,b.selected_model)
        with self.assertRaises(FileExistsError):router.save(path)

    def test_seed_reproducible(self):
        a,b = self.fit(seed=42),self.fit(seed=42)
        self.assertEqual(a.route('traincommon arithmetic').score,b.route('traincommon arithmetic').score)

    def test_one_class_fails_without_fallback(self):
        payload = labels.generate_training_labels(lambda item: {'raw_answer': 'B'})
        with self.assertRaisesRegex(ValueError, 'both label classes'):LearnedRouter.fit(payload)

    def test_existing_pipeline_calls_one_model(self):
        router = self.fit();router.route = Mock(wraps=router.route)
        generators = {k:Mock(return_value={'raw_answer':'B'}) for k in ('small','large')}
        pipeline = RoutedPipeline(router,generators,model_api.format_question)
        record = pipeline.run(self.questions[0])
        router.route.assert_called_once()
        self.assertEqual(sum(g.call_count for g in generators.values()),1)
        self.assertIn('end_to_end_latency_ms',record)

    def test_label_cli_no_cuda_never_loads(self):
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:False))
        output = self.data / 'no_cuda.json'
        with patch.dict('sys.modules', {'torch':torch}), \
             patch('sys.argv', ['training_labels.py','--output',str(output)]), \
             patch.object(model_api, 'load_model') as load:
            with self.assertRaisesRegex(RuntimeError, 'CUDA'):labels.main()
        load.assert_not_called()
        self.assertFalse(output.exists())

    def test_save_load_never_refits(self):
        router = self.fit();path = self.data / 'no_refit.joblib'
        router.save(path)
        with patch('sklearn.pipeline.Pipeline.fit') as fit:
            loaded = LearnedRouter.load(path)
            loaded.route('validationsecrettoken testsecrettoken')
            fit.assert_not_called()

    def test_label_cli_loads_small_once_and_never_large(self):
        parameterless = types.SimpleNamespace(dtype='torch.float16',config=types.SimpleNamespace(_commit_hash='fake'))
        torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:True,manual_seed_all=Mock()),manual_seed=Mock())
        path=self.data/'cli.json'
        with patch.dict('sys.modules',{'torch':torch}),patch('sys.argv',['training_labels.py','--output',str(path)]), \
             patch.object(model_api,'load_model',return_value=(object(),parameterless)) as load, \
             patch.object(model_api,'generate_answer',side_effect=lambda item,*pair:self.generate(item)) as generate:
            labels.main()
        load.assert_called_once_with('small');self.assertEqual(generate.call_count,4)
        self.assertEqual(labels.load_labels(path)['metadata']['small_model_revision'],'fake')

    def test_run_routed_loads_learned_artifact(self):
        import run_routed
        router=self.fit();path=self.data/'routed.joblib';router.save(path)
        torch=types.SimpleNamespace(cuda=types.SimpleNamespace(synchronize=Mock()))
        pair=(object(),types.SimpleNamespace(device='cuda:0',config=types.SimpleNamespace(_commit_hash='fake')))
        output=self.data/'routed'
        with patch.dict('sys.modules',{'torch':torch}), \
             patch('sys.argv',['run_routed.py','--router','learned','--router-artifact',str(path),'--output',str(output)]), \
             patch.object(run_routed,'check_environment',return_value={'cuda_available':True}), \
             patch.object(run_routed,'load_model',return_value=pair), \
             patch.object(run_routed,'generate_answer',return_value={'raw_answer':'B'}) as generate:
            run_routed.main()
        self.assertEqual(generate.call_count,len(model_api.TEST_QUESTIONS))
        self.assertEqual(json.loads((output/'run_manifest.json').read_text())['router'],'learned')


if __name__ == '__main__':
    unittest.main()
