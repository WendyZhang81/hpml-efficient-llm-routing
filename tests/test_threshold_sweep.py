"""No GPU, fitting or held-out inference: synthetic validation result fixtures."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import joblib

from learned_router import LearnedRouter
import threshold_sweep as sweep
from benchmark import summarize


class FrozenPipeline:
    classes_ = np.array([0,1])
    def predict_proba(self, prompts):return np.array([[0.4,0.6] for _ in prompts])
    def fit(self,*args,**kwargs):raise AssertionError('Never refit')


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.data=self.root/'data';self.data.mkdir()
        self.questions=[{'id':str(i),'question':'synthetic question','choices':['a','b','c','d'],
                         'correct_answer':'B','subject':'synthetic'} for i in range(2)]
        raw=json.dumps(self.questions).encode();(self.data/'mmlu_validation.json').write_bytes(raw)
        self.manifest={'splits':{'train':{'sha256':'fake_train'},'validation':{
            'file':'mmlu_validation.json','count':2,'sha256':hashlib.sha256(raw).hexdigest()}}}
        (self.data/'mmlu_manifest.json').write_text(json.dumps(self.manifest))
        p=patch.object(sweep,'DATA_DIR',self.data);p.start();self.addCleanup(p.stop)
        self.source=self.root/'source.joblib'
        LearnedRouter(FrozenPipeline(),0.5,{'split':'train','split_sha256':'fake_train',
            'threshold_status':'configured_only_not_validation_selected'}).save(self.source)
        self.output=self.root/'sweep'

    def test_prepare_only_creates_commands_and_threshold_copies(self):
        old=sweep.digest(self.source)
        with patch('subprocess.run') as run:
            plan=sweep.prepare(self.source,self.output)
            run.assert_not_called()
        self.assertEqual(len(plan['commands']),10)
        self.assertEqual(plan['commands'][0][3:5],['large','--questions'])
        for row in plan['candidates']:
            router=LearnedRouter.load(row['artifact'])
            self.assertEqual(router.threshold,row['threshold'])
            self.assertEqual(joblib.hash(router.pipeline),plan['pipeline_hash'])
        self.assertEqual(old,sweep.digest(self.source))
        self.assertFalse((self.output/'always_large').exists())

    def test_three_percentage_points_boundary(self):
        rows=[{'threshold':0.1,'accuracy':0.77,'mean_e2e_latency':10},
              {'threshold':0.2,'accuracy':0.76,'mean_e2e_latency':1}]
        self.assertEqual(sweep.choose_threshold(rows,0.8)['threshold'],0.1)

    def test_selects_fastest_feasible_not_best_accuracy(self):
        rows=[{'threshold':0.1,'accuracy':0.9,'mean_e2e_latency':20},
              {'threshold':0.2,'accuracy':0.88,'mean_e2e_latency':10}]
        self.assertEqual(sweep.choose_threshold(rows,0.9)['threshold'],0.2)

    def test_no_feasible_threshold(self):
        self.assertIsNone(sweep.choose_threshold([{'threshold':0.1,'accuracy':0.7,'mean_e2e_latency':1}],0.8))

    def test_validation_hash_mismatch(self):
        with (self.data/'mmlu_validation.json').open('a') as f:f.write(' ')
        with self.assertRaises(ValueError):sweep.prepare(self.source,self.output)

    def test_manifest_cannot_redirect_to_test(self):
        self.manifest['splits']['validation']['file']='mmlu_test.json'
        (self.data/'mmlu_manifest.json').write_text(json.dumps(self.manifest))
        with self.assertRaises(ValueError):sweep.validation_data()

    def fake_run(self, directory, plan, candidate=None, correct=True):
        directory=Path(directory);directory.mkdir()
        manifest={'status':'completed','residency':'both','dtype':'float16','batch_size':1,
                  'seed':42,'warmup_per_loaded_model':10,'repetitions':3,
                  'generation_settings':sweep.GENERATION_SETTINGS,'model_ids':sweep.MODEL_IDS,
                  'question_count':2,'dataset_sha256':plan['validation_dataset_sha256'],
                  'hardware':{'gpu':'FAKE'},'software':{'torch':'FAKE'},'model_revisions':{},
                  'protocol':'synthetic','notebook_sha256':'fake','timing_scope':'same',
                  'source_sha256':{k:'fake' for k in ('benchmark.py','model_api.py','routing.py','evaluation.py')},
                  'model':None if candidate else 'large','router':'learned' if candidate else None}
        if candidate:manifest.update(threshold=candidate['threshold'],router_artifact_sha256=candidate['artifact_sha256'])
        records=[{'question_id':q['id'],'raw_output':'B' if correct else 'A',
                  'reference_answer':'B','parsed_answer':'B' if correct else 'A','correct':correct,
                  'input_tokens':10,'output_tokens':1,'e2e_ms':10} for q in self.questions]
        if candidate:
            for r in records:r.update(selected_model='small' if 0.6>=candidate['threshold'] else 'large',
                 router_score=0.6,router_metadata={'threshold':candidate['threshold']},router_latency_ms=0.1)
        metrics=summarize(records)
        summary={'accuracy_mean':float(correct),'latency_mean_ms_mean':metrics['latency_mean_ms'],
                 'latency_p95_ms_mean':metrics['latency_p95_ms'],'requests_per_second_mean':metrics['requests_per_second'],
                 'peak_allocated_bytes_max':100}
        if candidate:summary.update(small_fraction_mean=float(0.6>=candidate['threshold']),router_latency_mean_ms_mean=0.1)
        for rep in (1,2,3):
            (directory/f'requests_rep{rep}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        (directory/'repetitions.json').write_text(json.dumps([{'peak_allocated_bytes':100}]*3))
        (directory/'manifest.json').write_text(json.dumps(manifest))
        (directory/'summary.json').write_text(json.dumps(summary))

    def complete_runs(self, correct=True):
        plan=sweep.prepare(self.source,self.output)
        self.fake_run(plan['always_large_run'],plan)
        for row in plan['candidates']:self.fake_run(row['run_dir'],plan,row,correct)
        return plan

    def test_freeze_without_fit_or_source_change(self):
        old=sweep.digest(self.source);plan=self.complete_runs()
        selection=sweep.select(self.output/'plan.json')
        router=LearnedRouter.load(self.output/'frozen_router.joblib')
        self.assertEqual(selection['status'],'validation_selected')
        self.assertEqual(router.threshold,0.1)
        self.assertEqual(router.training_metadata['threshold_status'],'validation_selected')
        self.assertEqual(joblib.hash(router.pipeline),plan['pipeline_hash'])
        self.assertEqual(old,sweep.digest(self.source))

    def test_target_not_achieved_does_not_freeze(self):
        self.complete_runs(correct=False)
        result=sweep.select(self.output/'plan.json')
        self.assertEqual(result['status'],'target_not_achieved')
        self.assertIsNone(result['selected_threshold'])
        self.assertFalse((self.output/'frozen_router.joblib').exists())

    def test_hardware_mismatch_rejected(self):
        plan=self.complete_runs();path=Path(plan['candidates'][0]['run_dir'])/'manifest.json'
        m=json.loads(path.read_text());m['hardware']['gpu']='OTHER';path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'hardware'):sweep.select(self.output/'plan.json')

    def test_baseline_must_use_validation(self):
        plan=self.complete_runs();path=Path(plan['always_large_run'])/'manifest.json'
        m=json.loads(path.read_text());m['dataset_sha256']='test';path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'dataset_sha256'):sweep.select(self.output/'plan.json')

    def test_summary_mismatch_rejected(self):
        plan=self.complete_runs();path=Path(plan['candidates'][0]['run_dir'])/'summary.json'
        m=json.loads(path.read_text());m['accuracy_mean']=0.;path.write_text(json.dumps(m))
        with self.assertRaisesRegex(ValueError,'Summary'):sweep.select(self.output/'plan.json')


if __name__=='__main__':unittest.main()
