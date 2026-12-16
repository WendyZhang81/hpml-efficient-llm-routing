"""Prepare VALIDATION-only benchmark commands; select/freeze from completed runs."""
import argparse
import copy
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
from . import PROJECT_ROOT
import shlex
import statistics
import sys

from benchmark import summarize
from evaluation import evaluate_accuracy, load_predictions
from learned_router import LearnedRouter
from model_api import GENERATION_SETTINGS, MODEL_IDS

DATA_DIR = PROJECT_ROOT / "data"
THRESHOLDS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)
RULE = 'accuracy_drop <= 0.03 absolute; minimize mean E2E latency; ties use lower threshold'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validation_data():
    manifest = json.loads((DATA_DIR / 'mmlu_manifest.json').read_text())
    entry = manifest['splits']['validation']
    if entry['file'] != 'mmlu_validation.json':
        raise ValueError('Only official validation is permitted')
    path = DATA_DIR / entry['file']
    if digest(path) != entry['sha256']:
        raise ValueError('Validation hash mismatch')
    questions = json.loads(path.read_text())
    if len(questions) != entry['count'] or len({q['id'] for q in questions}) != len(questions):
        raise ValueError('Validation count/ID mismatch')
    return questions, manifest


def write_json(path, payload):
    with Path(path).open('x', encoding='utf-8') as out:
        json.dump(payload, out, ensure_ascii=False, indent=2)


def prepare(artifact, output):
    """CPU-only: create threshold copies and commands. Never launches a benchmark."""
    import joblib
    questions, manifest = validation_data()
    artifact, output = Path(artifact).resolve(), Path(output).resolve()
    router = LearnedRouter.load(artifact)
    if (router.training_metadata.get('split') != 'train'
            or router.training_metadata.get('split_sha256') != manifest['splits']['train']['sha256']):
        raise ValueError('Router must originate from the official TRAIN split')
    output.mkdir(parents=True, exist_ok=False)
    candidates_dir = output / 'candidates';candidates_dir.mkdir()
    common = ['--questions', str(DATA_DIR.resolve() / 'mmlu_validation.json'),
              '--residency', 'both', '--warmup', '10', '--repetitions', '3',
              '--seed', '42', '--wandb-mode', 'disabled']
    baseline_dir = output / 'always_large'
    commands = [[sys.executable, 'benchmark.py', '--model', 'large', *common, '--output', str(baseline_dir)]]
    candidates = []
    pipeline_hash = joblib.hash(router.pipeline)
    for threshold in THRESHOLDS:
        path = candidates_dir / f'router_{threshold:.2f}.joblib'
        candidate = LearnedRouter(router.pipeline, threshold, copy.deepcopy(router.training_metadata))
        candidate.training_metadata['threshold_status'] = 'validation_candidate'
        candidate.save(path)
        if joblib.hash(candidate.pipeline) != pipeline_hash:
            raise ValueError('Fitted pipeline changed')
        run_dir = output / f'threshold_{threshold:.2f}'
        command = [sys.executable, 'benchmark.py', '--router', 'learned', '--router-artifact', str(path),
                   *common, '--output', str(run_dir)]
        candidates.append({'threshold': threshold, 'artifact': str(path), 'artifact_sha256': digest(path),
                           'run_dir': str(run_dir)})
        commands.append(command)
    plan = {'validation_split_sha256': manifest['splits']['validation']['sha256'],
            'validation_dataset_sha256': hashlib.sha256(json.dumps(questions, sort_keys=True).encode()).hexdigest(),
            'question_count': len(questions), 'candidate_thresholds': list(THRESHOLDS),
            'source_artifact': str(artifact), 'source_artifact_sha256': digest(artifact),
            'pipeline_hash': pipeline_hash, 'always_large_run': str(baseline_dir),
            'candidates': candidates, 'commands': commands, 'selection_rule': RULE}
    write_json(output / 'plan.json', plan)
    with (output / 'commands.sh').open('x') as out:
        out.write('# Run manually from the repository root on one unchanged GPU/runtime.\nset -eu\n')
        for command in commands:out.write(shlex.join(command) + '\n')
    return plan


def choose_threshold(rows, always_large_accuracy):
    eligible = []
    for row in rows:
        if (not 0 <= row['accuracy'] <= 1 or not math.isfinite(row['mean_e2e_latency'])
                or row['mean_e2e_latency'] <= 0):
            raise ValueError('Invalid measured candidate')
        drop = Decimal(str(always_large_accuracy)) - Decimal(str(row['accuracy']))
        if drop <= Decimal('0.03'):eligible.append(row)
    return min(eligible, key=lambda r: (r['mean_e2e_latency'], r['threshold'])) if eligible else None


def read_run(directory, questions, plan, candidate=None, baseline=None):
    """Audit saved outputs; reuse the canonical evaluator and profiling summarizer."""
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text())
    summary = json.loads((directory / 'summary.json').read_text())
    for key, expected in {'status':'completed', 'residency':'both', 'dtype':'float16', 'batch_size':1,
                          'seed':42, 'warmup_per_loaded_model':10, 'repetitions':3,
                          'generation_settings':GENERATION_SETTINGS, 'model_ids':MODEL_IDS,
                          'question_count':len(questions), 'dataset_sha256':plan['validation_dataset_sha256']}.items():
        if manifest.get(key) != expected:raise ValueError(f'Run mismatch: {key}')
    if baseline is not None:
        for key in ('hardware','software','model_revisions','protocol','notebook_sha256','timing_scope'):
            if manifest.get(key) != baseline.get(key):raise ValueError(f'Comparison mismatch: {key}')
        for key in ('benchmark.py','model_api.py','routing.py','evaluation.py'):
            if manifest['source_sha256'][key] != baseline['source_sha256'][key]:
                raise ValueError(f'Comparison source mismatch: {key}')
    if candidate is None:
        if manifest.get('model') != 'large' or manifest.get('router') is not None:
            raise ValueError('Always-large validation baseline required')
    elif (manifest.get('router') != 'learned' or manifest.get('threshold') != candidate['threshold']
          or manifest.get('router_artifact_sha256') != candidate['artifact_sha256']):
        raise ValueError('Candidate artifact/threshold mismatch')
    accuracies, measured, route_stats = [], [], []
    repetitions = json.loads((directory / 'repetitions.json').read_text())
    if len(repetitions) != 3:raise ValueError('Three measured repetitions required')
    for repetition in (1,2,3):
        records = load_predictions(directory / f'requests_rep{repetition}.jsonl')
        evaluation = evaluate_accuracy(questions, records)
        accuracies.append(evaluation['accuracy']);measured.append(summarize(records))
        if candidate is not None:
            route_stats.append({'small':sum(r['selected_model']=='small' for r in records)/len(records),
                                'router_ms':statistics.mean(r['router_latency_ms'] for r in records)})
            for record in records:
                if not 0 <= record['router_score'] <= 1 or record['router_latency_ms'] < 0:
                    raise ValueError('Invalid router probability/latency')
                selected = 'small' if record['router_score'] >= candidate['threshold'] else 'large'
                if record['selected_model'] != selected or record['router_metadata']['threshold'] != candidate['threshold']:
                    raise ValueError('Saved routing decisions do not match threshold')
    checks = {'accuracy_mean':statistics.mean(accuracies),
              'latency_mean_ms_mean':statistics.mean(r['latency_mean_ms'] for r in measured),
              'latency_p95_ms_mean':statistics.mean(r['latency_p95_ms'] for r in measured),
              'requests_per_second_mean':statistics.mean(r['requests_per_second'] for r in measured)}
    if candidate is not None:
        checks['small_fraction_mean'] = statistics.mean(r['small'] for r in route_stats)
        checks['router_latency_mean_ms_mean'] = statistics.mean(r['router_ms'] for r in route_stats)
    checks['peak_allocated_bytes_max'] = max(r['peak_allocated_bytes'] for r in repetitions)
    for key, value in checks.items():
        if not math.isclose(summary[key],value,rel_tol=1e-9,abs_tol=1e-9):raise ValueError(f'Summary mismatch: {key}')
    row = {'accuracy': summary['accuracy_mean'], 'mean_e2e_latency':summary['latency_mean_ms_mean'],
           'p95_e2e_latency':summary['latency_p95_ms_mean'], 'throughput':summary['requests_per_second_mean'],
           'peak_gpu_memory':summary['peak_allocated_bytes_max']}
    if candidate is not None:
        row.update(threshold=candidate['threshold'], router_overhead=summary['router_latency_mean_ms_mean'],
                   small_fraction=summary['small_fraction_mean'], large_fraction=1-summary['small_fraction_mean'])
    return row, manifest


def select(plan_path):
    """After GPU runs only: report all candidates, freeze if the target is achieved."""
    import joblib
    plan_path = Path(plan_path);plan = json.loads(plan_path.read_text())
    questions, manifest = validation_data()
    if (plan['validation_split_sha256'] != manifest['splits']['validation']['sha256']
            or plan['candidate_thresholds'] != list(THRESHOLDS)
            or [r['threshold'] for r in plan['candidates']] != list(THRESHOLDS)):
        raise ValueError('Plan must match official validation and declared candidates')
    if digest(plan['source_artifact']) != plan['source_artifact_sha256']:
        raise ValueError('Source artifact changed')
    baseline, baseline_manifest = read_run(plan['always_large_run'],questions,plan)
    rows = []
    for candidate in plan['candidates']:
        if digest(candidate['artifact']) != candidate['artifact_sha256']:raise ValueError('Candidate changed')
        row,_ = read_run(candidate['run_dir'],questions,plan,candidate,baseline_manifest)
        row['accuracy_drop'] = float(Decimal(str(baseline['accuracy']))-Decimal(str(row['accuracy'])))
        rows.append(row)
    selected = choose_threshold(rows,baseline['accuracy'])
    selection = {'status':'validation_selected' if selected else 'target_not_achieved',
                 'validation_split_sha256':plan['validation_split_sha256'],
                 'candidate_thresholds':plan['candidate_thresholds'], 'selection_rule':RULE,
                 'always_large_validation_accuracy':baseline['accuracy'], 'results':rows,
                 'selected_threshold':selected['threshold'] if selected else None,
                 'selected_routed_accuracy':selected['accuracy'] if selected else None,
                 'selected_latency':selected['mean_e2e_latency'] if selected else None,
                 'source_artifact_sha256':plan['source_artifact_sha256']}
    destination = plan_path.parent / 'selection.json'
    if destination.exists() or (plan_path.parent / 'frozen_router.joblib').exists():raise FileExistsError(destination)
    if selected:
        router = LearnedRouter.load(plan['source_artifact'])
        if joblib.hash(router.pipeline) != plan['pipeline_hash']:raise ValueError('Pipeline changed')
        router.threshold = selected['threshold']
        router.training_metadata['threshold_status'] = 'validation_selected'
        router.training_metadata['threshold_selection'] = selection
        router.save(plan_path.parent / 'frozen_router.joblib')
    write_json(destination,selection)
    return selection


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest='action',required=True)
    prep = sub.add_parser('prepare');prep.add_argument('--router-artifact',type=Path,required=True);prep.add_argument('--output',type=Path,required=True)
    selection = sub.add_parser('select');selection.add_argument('--plan',type=Path,required=True)
    args = cli.parse_args()
    result = prepare(args.router_artifact,args.output) if args.action=='prepare' else select(args.plan)
    print(json.dumps(result,indent=2))


if __name__ == '__main__':main()
