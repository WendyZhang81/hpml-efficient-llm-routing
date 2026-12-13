"""Offline audit and paired analysis. Never fits a model or runs an LLM.

Run with a compatible sklearn/joblib/numpy environment. Requires scipy.
Raw artifacts are supplied explicitly and may live outside Git.
"""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import random
import statistics as stats
import sys

import joblib
import numpy as np
from scipy.stats import binomtest

FROZEN_HASH = '857d36bdf7166a9d79ab4b93bcc1e23991eca15b82fa65732ddce3ea027b1864'
POLICIES = ['always_small', 'always_large', 'learned', 'random_seed_42', 'random_seed_43', 'random_seed_44']


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def normalize(value):
    return json.loads(json.dumps(value))


def check_equal(actual, expected, label):
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        assert math.isfinite(actual) and math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-9), (label, actual, expected)
    else:
        assert normalize(actual) == normalize(expected), label


def write_csv(path, rows):
    with Path(path).open('x', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def paired(first, second):
    n = len(first)
    wins = sum(a and not b for a, b in zip(first, second))
    losses = sum(b and not a for a, b in zip(first, second))
    both = sum(a and b for a, b in zip(first, second))
    neither = n - wins - losses - both
    pvalue = binomtest(wins, wins + losses, .5).pvalue if wins + losses else 1.0
    # Two 97.5% exact marginal intervals have simultaneous coverage >=95%
    # by Bonferroni, without assuming independence of win/loss categories.
    win_ci = binomtest(wins, n).proportion_ci(confidence_level=.975, method='exact')
    loss_ci = binomtest(losses, n).proportion_ci(confidence_level=.975, method='exact')
    return dict(n=n, first_only_correct=wins, second_only_correct=losses,
        both_correct=both, both_wrong=neither, accuracy_difference=(wins-losses)/n,
        exact_mcnemar_p=float(pvalue), ci95_low=win_ci.low-loss_ci.high,
        ci95_high=win_ci.high-loss_ci.low,
        ci_method='Conservative >=95% paired-difference interval: Bonferroni combination of two 97.5% Clopper-Pearson intervals')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['project', 'recovered', 'training', 'output']:
        p.add_argument('--'+name, type=Path, required=True)
    p.add_argument('--validation-csv', type=Path, default=Path(__file__).resolve().parents[1]/'data/validation_sweep_wandb_20261211.csv')
    args = p.parse_args()
    sys.path.insert(0, str(args.project))
    from evaluation import evaluate_accuracy, build_prompt
    from benchmark import summarize
    from learned_router import LearnedRouter
    from training_labels import load_labels, validate_training_labels
    assert paired([True, False], [False, True])['exact_mcnemar_p'] == 1
    assert paired([True], [True])['accuracy_difference'] == 0
    assert paired([True], [False])['ci95_low'] < 0
    args.output.mkdir(parents=True, exist_ok=False)
    rec = args.recovered
    handoff = rec/'dingwen_frozen_router_handoff'
    sweep_bundle = rec/'dingwen_validation_sweep_001'
    sweep = sweep_bundle/'runs/validation_sweep_001'
    hashes_checked = []
    for base, checksum in [(handoff, handoff/'SHA256SUMS.json'), (sweep_bundle, sweep_bundle/'runs/validation_sweep_sha256.json')]:
        for name, expected in read(checksum).items():
            path = base/name
            assert path.resolve().is_relative_to(base.resolve()), name
            assert sha(path) == expected, ('checksum', str(path))
            hashes_checked.append(str(path.relative_to(rec)))
    for path in [handoff/'frozen_router.joblib', sweep/'frozen_router.joblib']:
        assert sha(path) == FROZEN_HASH, ('frozen hash', str(path))
    handoff_prov = read(handoff/'HANDOFF_PROVENANCE.json')
    zip_hashes = {r['archive'].split('/')[-1]:r['sha256'] for r in read(rec.parent/'zip_integrity.json')}
    assert handoff_prov['source_validation_zip_sha256'] == zip_hashes['dingwen_validation_sweep_001.zip']
    result_text = (args.project/'results/final_test_002.md').read_text()
    for name in POLICIES:
        assert zip_hashes[f'final_test_002_{name}.zip'] in result_text, ('published archive hash', name)
    selection = read(sweep/'selection.json')
    assert selection['candidate_thresholds'] == [i/10 for i in range(1,10)]
    assert [r['threshold'] for r in selection['results']] == selection['candidate_thresholds']
    check_equal(read(handoff/'selection.json'), selection, 'handoff selection')
    check_equal(read(handoff/'validation_plan.json'), read(sweep/'plan.json'), 'handoff plan')
    frozen = LearnedRouter.load(handoff/'frozen_router.joblib')
    assert frozen.threshold == .70 and frozen.training_metadata['threshold_status'] == 'validation_selected'
    check_equal(frozen.training_metadata, read(handoff/'frozen_router_metadata.json'), 'handoff metadata')
    check_equal(frozen.training_metadata['threshold_selection'], selection, 'embedded selection')
    training_path = args.training/'learned_router/router.joblib'
    train = LearnedRouter.load(training_path)
    assert sha(training_path) == selection['source_artifact_sha256']
    for key in train.training_metadata:
        if key != 'threshold_status':
            check_equal(frozen.training_metadata[key], train.training_metadata[key], 'TRAIN lineage '+key)
    assert joblib.hash(frozen.pipeline) == joblib.hash(train.pipeline)
    labels = load_labels(args.training/'router_labels/train_labels.jsonl')
    validate_training_labels(labels)
    datasets = {s: read(args.project/f'data/mmlu_{s}.json') for s in ['validation','test']}
    official_manifest = read(args.project/'data/mmlu_manifest.json')
    for split, qs in datasets.items():
        assert sha(args.project/f'data/mmlu_{split}.json') == official_manifest['splits'][split]['sha256']
        assert len(qs) == {'validation':200,'test':500}[split]
    dataset_hash = {s:hashlib.sha256(json.dumps(q,sort_keys=True).encode()).hexdigest() for s,q in datasets.items()}
    audits, pass_rows = [], []
    common_keys = ['hardware','software','model_ids','model_revisions','notebook_sha256','protocol','formal_benchmark',
        'residency','dtype','batch_size','generation_settings','system_prompt','warmup_per_loaded_model','repetitions','timing_scope']

    def audit_run(directory, split, reference_manifest, policy, expected_seed, artifact=None, threshold=None):
        manifest = read(directory/'manifest.json')
        summary = read(directory/'summary.json')
        repetitions = read(directory/'repetitions.json')
        questions = datasets[split]
        assert manifest['status'] == 'completed'
        assert manifest['dataset_sha256'] == dataset_hash[split]
        assert manifest['question_count'] == len(questions)
        assert manifest['seed'] == expected_seed
        assert manifest['residency'] == 'both' and manifest['repetitions'] == len(repetitions) == 3
        assert manifest['warmup_per_loaded_model'] == 10
        for k in common_keys:
            check_equal(manifest[k], reference_manifest[k], policy+' '+k)
        for name,h in manifest['source_sha256'].items():
            assert hashlib.sha256((args.project/name).read_bytes().replace(b'\r\n',b'\n')).hexdigest() == h, (policy, name)
        assert sha(args.project/'llm_routing_baselines.ipynb') == manifest['notebook_sha256']
        if artifact:
            assert manifest['router_artifact_sha256'] == sha(artifact)
            assert manifest['threshold'] == threshold
        if policy.startswith('random'):
            assert manifest['router']=='random' and manifest['small_probability']==.075
        if policy in ['always_small','always_large']:
            assert manifest['router'] is None and manifest['model'] == policy.removeprefix('always_')
        all_records, computed = [], []
        for i in [1,2,3]:
            records = [json.loads(line) for line in (directory/f'requests_rep{i}.jsonl').read_text().splitlines() if line.strip()]
            assert [r['question_id'] for r in records] == [q['id'] for q in questions], (policy, 'ID order')
            evaluation = evaluate_accuracy(questions, records)
            check_equal(evaluation, read(directory/f'evaluation_rep{i}.json'), policy+' saved evaluation')
            for r, authoritative in zip(records, evaluation['records']):
                assert r['parsed_answer'] == authoritative['parsed_answer']
                assert r['correct'] == authoritative['correct']
                assert r['correct'] == (r['parsed_answer']==r['reference_answer'])
                assert math.isfinite(r['e2e_ms']) and r['e2e_ms']>0
            values = summarize(records)
            values.update(accuracy=evaluation['accuracy'], parse_rate=evaluation['parse_rate'])
            if manifest['router']:
                values['small_fraction'] = sum(r['selected_model']=='small' for r in records)/len(records)
                values['router_latency_mean_ms'] = stats.mean(r['router_latency_ms'] for r in records)
                if manifest['router']=='random':
                    rng = random.Random(expected_seed)
                    assert [r['selected_model'] for r in records] == ['small' if rng.random()<.075 else 'large' for _ in records]
                else:
                    assert all(r['selected_model']==('small' if r['router_score']>=threshold else 'large') for r in records)
                    assert all(r['router_metadata']['threshold']==threshold for r in records)
            for key,value in values.items():
                check_equal(value,repetitions[i-1][key],f'{policy} pass{i} {key}')
            for key in ['peak_allocated_bytes','peak_reserved_bytes']:
                assert repetitions[i-1][key] > 0
                values[key] = repetitions[i-1][key]
            pass_rows.append(dict(split=split,policy=policy,repetition=i,**values))
            all_records.append(records)
            computed.append(values)
        for key,saved in summary.items():
            if key.endswith('_mean'):
                field=key[:-5]
                check_equal(stats.mean(v[field] for v in computed),saved,policy+' summary '+key)
            elif key.endswith('_std'):
                field=key[:-4]
                check_equal(stats.stdev(v[field] for v in computed),saved,policy+' summary '+key)
            elif key.endswith('_max'):
                field=key[:-4]
                check_equal(max(v[field] for v in computed),saved,policy+' summary '+key)
        stable_fields = ['question_id','raw_output','parsed_answer','correct'] + (['selected_model','router_score','router_metadata'] if manifest['router'] else [])
        stable = all([[r[k] for k in stable_fields] for r in rows] == [[r[k] for k in stable_fields] for r in all_records[0]] for rows in all_records)
        assert stable, (policy,'nonidentical outcomes across passes; paired analysis paused')
        audits.append(dict(split=split,policy=policy,unique_questions=len(questions),passes=3,outcomes_identical_across_passes=stable,
            saved_evaluations_recomputed=True,summary_and_sd_recomputed=True,ids_and_order_verified=True,
            allocator_peaks='Summary checked against repetition records; not independently remeasured',
            git_commit=manifest.get('git_commit'),source_hashes_verified=True))
        return manifest,summary,all_records

    validation_baseline = read(sweep/'always_large/manifest.json')
    check_equal(read(handoff/'baseline_manifest.json'),validation_baseline,'handoff baseline manifest')
    check_equal(read(handoff/'selected_run_manifest.json'),read(sweep/'threshold_0.70/manifest.json'),'handoff selected manifest')
    _,baseline_summary,_ = audit_run(sweep/'always_large','validation',validation_baseline,'validation_always_large',42)
    previous = list(csv.DictReader(args.validation_csv.open()))
    compare_columns = {'threshold':'threshold','accuracy':'validation_accuracy','mean_e2e_latency':'mean_e2e_latency_ms',
        'p95_e2e_latency':'p95_e2e_latency_ms','throughput':'throughput_requests_per_second','router_overhead':'router_overhead_ms',
        'small_fraction':'small_model_routing_fraction','large_fraction':'large_model_routing_fraction','peak_gpu_memory':'peak_allocated_gpu_memory_bytes'}
    metric_map = {'accuracy':'accuracy_mean','mean_e2e_latency':'latency_mean_ms_mean','p95_e2e_latency':'latency_p95_ms_mean',
        'throughput':'requests_per_second_mean','router_overhead':'router_latency_mean_ms_mean','small_fraction':'small_fraction_mean',
        'peak_gpu_memory':'peak_allocated_bytes_max'}
    validation_rows=[]
    for idx,sel in enumerate(selection['results']):
        t=sel['threshold'];artifact=sweep/f'candidates/router_{t:.2f}.joblib'
        candidate=LearnedRouter.load(artifact)
        assert candidate.threshold==t and candidate.training_metadata['threshold_status']=='validation_candidate'
        assert joblib.hash(candidate.pipeline)==joblib.hash(train.pipeline)
        _,summary,records = audit_run(sweep/f'threshold_{t:.2f}','validation',validation_baseline,f'validation_{t:.2f}',42,artifact,t)
        for key,col in compare_columns.items():
            check_equal(sel[key],float(previous[idx][col]),'previous CSV '+col)
        for key,col in metric_map.items():
            check_equal(sel[key],summary[col],'selection '+key)
        check_equal(sel['large_fraction'],1-summary['small_fraction_mean'],'large fraction')
        scores=candidate.pipeline.predict_proba([build_prompt(q) for q in datasets['validation']])[:,list(candidate.pipeline.classes_).index(1)]
        assert np.allclose(scores,[r['router_score'] for r in records[0]],rtol=1e-10,atol=1e-10)
        validation_rows.append(dict(threshold=t,**summary))
    write_csv(args.output/'validation_sweep_with_sd.csv',validation_rows)
    (args.output/'validation_baseline.json').write_text(json.dumps(baseline_summary,indent=2))
    final_baseline = read(rec/'final_test_002_always_large/always_large/manifest.json')
    for key in common_keys:
        check_equal(final_baseline[key], validation_baseline[key], 'validation/test common protocol '+key)
    runs,final_summaries,final_rows={}, {}, []
    for name in POLICIES:
        directory=rec/('final_test_002_'+name)/name
        manifest,summary,records=audit_run(directory,'test',final_baseline,name,int(name[-2:]) if name.startswith('random') else 42,
            handoff/'frozen_router.joblib' if name=='learned' else None,.7 if name=='learned' else None)
        if name=='learned':check_equal(manifest['router_training_metadata'],frozen.training_metadata,'final learned metadata')
        runs[name]={r['question_id']:r for r in records[0]}
        final_summaries[name]=summary
        small=summary.get('small_fraction_mean',float(name=='always_small'))
        final_rows.append(dict(policy=name,small_fraction=small,large_fraction=1-small,**summary))
    scores=frozen.pipeline.predict_proba([build_prompt(q) for q in datasets['test']])[:,list(frozen.pipeline.classes_).index(1)]
    assert np.allclose(scores,[runs['learned'][q['id']]['router_score'] for q in datasets['test']],rtol=1e-10,atol=1e-10)
    # Validate selected-model counterfactual outputs in all three passes.
    for name in POLICIES[2:]:
        for i in [1,2,3]:
            rows=[json.loads(line) for line in (rec/('final_test_002_'+name)/name/f'requests_rep{i}.jsonl').read_text().splitlines()]
            assert all(r['raw_output']==runs['always_'+r['selected_model']][r['question_id']]['raw_output'] for r in rows), name
    published={line.split('|')[1].strip():line.split('|')[2:-1] for line in result_text.splitlines() if line.startswith('| ') and line.split('|')[1].strip() in POLICIES}
    for row in final_rows:
        cells=[x.strip() for x in published[row['policy']]]
        displays=[f"{row['accuracy_mean']*100:.2f}%",f"{row['latency_mean_ms_mean']:.3f}",f"{row['latency_mean_ms_std']:.3f}",f"{row['requests_per_second_mean']:.3f}",f"{row['peak_allocated_bytes_max']/2**30:.3f}",f"{row['small_fraction']*100:.1f}%"]
        assert cells==displays,('published table',row['policy'],cells,displays)
    # Union schemas: fixed baselines have no router-only metrics.
    fields=list(dict.fromkeys(k for row in final_rows for k in row))
    write_csv(args.output/'final_test_metrics.csv',[{k:r.get(k,'NA') for k in fields} for r in final_rows])
    pass_fields=list(dict.fromkeys(k for row in pass_rows for k in row))
    write_csv(args.output/'per_pass_metrics.csv',[{k:r.get(k,'NA') for k in pass_fields} for r in pass_rows])
    joined=[]
    for q in datasets['test']:
        qid=q['id'];l=runs['learned'][qid]
        row=dict(question_id=qid,subject=q['subject'],reference_answer=q['correct_answer'],
            small_correct=runs['always_small'][qid]['correct'],large_correct=runs['always_large'][qid]['correct'],
            learned_correct=l['correct'],learned_selected_model=l['selected_model'],router_score=l['router_score'])
        for name in POLICIES[3:]:
            row[name+'_correct']=runs[name][qid]['correct'];row[name+'_selected_model']=runs[name][qid]['selected_model']
        joined.append(row)
    # Question-level joins are local research data, outside the curated GitHub set.
    write_csv(args.output/'per_question_join.csv',joined)
    breakdown=[]
    for small,large,label in [(True,True,'Both correct'),(False,True,'Only large correct'),(True,False,'Only small correct'),(False,False,'Both wrong')]:
        subset=[r for r in joined if r['small_correct']==small and r['large_correct']==large]
        breakdown.append(dict(category=label,total=len(subset),learned_small=sum(r['learned_selected_model']=='small' for r in subset),learned_large=sum(r['learned_selected_model']=='large' for r in subset)))
    write_csv(args.output/'routing_breakdown.csv',breakdown)
    selected_small=[r for r in joined if r['learned_selected_model']=='small'];selected_large=[r for r in joined if r['learned_selected_model']=='large']
    routing=dict(small_count=len(selected_small),large_count=len(selected_large),small_selected_correct=sum(r['learned_correct'] for r in selected_small),
        small_selected_wrong=sum(not r['learned_correct'] for r in selected_small),avoidable_large_count=sum(r['small_correct'] for r in selected_large),
        avoidable_large_both_correct=sum(r['small_correct'] and r['large_correct'] for r in selected_large),
        only_large_correct_count=breakdown[1]['total'],only_large_correct_selected_large=breakdown[1]['learned_large'],
        only_small_correct_count=breakdown[2]['total'],only_small_correct_selected_small=breakdown[2]['learned_small'],
        only_small_correct_selected_large=breakdown[2]['learned_large'],small_precision=sum(r['small_correct'] for r in selected_small)/len(selected_small),
        small_correct_recall=sum(r['small_correct'] for r in selected_small)/sum(r['small_correct'] for r in joined))
    comparisons=[]
    for name in ['always_large']+POLICIES[3:]:
        comparisons.append(dict(first='learned',second=name,**paired([r['learned_correct'] for r in joined],[runs[name][r['question_id']]['correct'] for r in joined])))
    write_csv(args.output/'paired_accuracy_comparisons.csv',comparisons)
    random_rows=[]
    for name in POLICIES[3:]:
        chosen=[r for r in joined if runs[name][r['question_id']]['selected_model']=='small'];s=final_summaries[name]
        random_rows.append(dict(policy=name,seed=int(name[-2:]),correct=sum(runs[name][r['question_id']]['correct'] for r in joined),
            accuracy=s['accuracy_mean'],small_count=len(chosen),small_fraction=len(chosen)/500,
            small_selected_correct=sum(r['small_correct'] for r in chosen),small_selected_wrong=sum(not r['small_correct'] for r in chosen),
            mean_latency_ms=s['latency_mean_ms_mean'],latency_pass_sd_ms=s['latency_mean_ms_std']))
    write_csv(args.output/'matched_random_summary.csv',random_rows)
    seed_stats={k:{'mean':stats.mean(r[k] for r in random_rows),'sample_sd':stats.stdev(r[k] for r in random_rows)} for k in ['accuracy','small_fraction','mean_latency_ms']}
    subject_rows=[]
    for subject in sorted({r['subject'] for r in joined}):
        subset=[r for r in joined if r['subject']==subject]
        row=dict(subject=subject,n=len(subset),learned_small_count=sum(r['learned_selected_model']=='small' for r in subset),
            learned_small_fraction=sum(r['learned_selected_model']=='small' for r in subset)/len(subset),
            small_accuracy=stats.mean(r['small_correct'] for r in subset),large_accuracy=stats.mean(r['large_correct'] for r in subset),
            learned_accuracy=stats.mean(r['learned_correct'] for r in subset))
        for name in POLICIES[3:]:row[name+'_accuracy']=stats.mean(r[name+'_correct'] for r in subset)
        subject_rows.append(row)
    write_csv(args.output/'subject_metrics.csv',subject_rows)
    report=dict(integrity='PASS',checksums_verified=len(hashes_checked),frozen_sha256=FROZEN_HASH,threshold=.7,threshold_status='validation_selected',
        fitted_pipeline_unchanged=True,training_provenance_consistent=True,validation_csv_previous_all_values_match=True,
        original_validation_figures='Accurate; preserve unchanged. New SD data are supplemental, not corrections.',
        validation_baseline=baseline_summary,all_run_audits=audits,final_published_table_matches=True,
        learned_scores_reproduced_from_frozen_pipeline=True,selected_outputs_match_fixed_model_controls=True,
        routing=routing,paired_comparisons=comparisons,random_across_seed=seed_stats,
        statistical_scope='500 paired question outcomes, one outcome per question; passes measure timing; three random policies are not 1500 question samples',
        limitations=['Only three sequential timing passes per policy, no independent-session causal latency test',
            'CI uses conservative Bonferroni exact bounds; inference treats questions as exchangeable and is exploratory for this fixed subject-stratified subset',
            'Random test budgets differ; no test-driven tuning performed',
            'Allocator peaks verified against saved records, not independently remeasured',
            'git_commit is null in ZIP-run manifests; actual source hashes were checked'])
    (args.output/'analysis_results.json').write_text(json.dumps(report,indent=2))
    provenance=dict(project='repository supplied via --project',recovered_root='shared handoff/recovered',previous_analysis='committed historical validation CSV',
        measurement_source_note='Verified source hashes; original ZIP-run Git commits are null',input_archives=read(rec.parent/'zip_integrity.json'),
        official_dataset_hashes={s:sha(args.project/f'data/mmlu_{s}.json') for s in datasets},
        previous_csv_sha256=sha(args.validation_csv),
        python=sys.version,packages={k:importlib.metadata.version(k) for k in ['numpy','scipy','scikit-learn','joblib']})
    (args.output/'provenance.json').write_text(json.dumps(provenance,indent=2))
    print(json.dumps({'routing':routing,'paired_comparisons':comparisons,'random_across_seed':seed_stats,'audited_runs':len(audits)},indent=2))


if __name__=='__main__':
    main()
