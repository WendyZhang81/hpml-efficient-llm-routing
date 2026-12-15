"""Supplemental stage measurements. Run separately from benchmark.py."""
import json
import sys
from pathlib import Path
from time import perf_counter
from contextlib import nullcontext
import hashlib
import pandas as pd
import torch
import sklearn
import transformers
import accelerate
from transformers import GenerationConfig
from torch.profiler import profile, record_function, ProfilerActivity
import model_api as api
from learned_router import LearnedRouter
from routing import parse_answer

def request(item, policy, models, router, trace=False):
    times = {}
    def mark(name):
        return record_function(name) if trace else nullcontext()

    def finish(name):
        nonlocal last
        now = perf_counter()
        times[name] = (now - last) * 1000
        last = now

    torch.cuda.synchronize()
    last = perf_counter()
    key = policy
    if policy == 'learned':
        with mark('route'):
            key = router.route(api.format_question(item)).selected_model
        finish('route')
    else:
        times['route'] = 0.0
    tokenizer, model = models[key]

    # Keep the original prompt, tokenization and generation settings.
    with mark('prepare'):
        messages = [{'role':'system', 'content':api.SYSTEM_PROMPT},
                    {'role':'user', 'content':api.format_question(item)}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        pad = tokenizer.pad_token_id
        config = GenerationConfig(**api.GENERATION_SETTINGS,
            eos_token_id=model.generation_config.eos_token_id,
            pad_token_id=pad if pad is not None else tokenizer.eos_token_id)
    finish('prepare')
    with mark('tokenize'):
        inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
    finish('tokenize')
    with mark('transfer'):
        inputs = inputs.to(model.device)
        torch.cuda.synchronize()
    finish('transfer')
    with mark('generate'), torch.inference_mode():
        ids = model.generate(**inputs, generation_config=config)
        torch.cuda.synchronize()
    finish('generate')
    with mark('decode_parse'):
        tokens = ids[0, inputs['input_ids'].shape[1]:]
        answer = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        parse_answer(answer)
    finish('decode_parse')
    times['total'] = sum(times.values())
    times['selected'] = key
    return times, answer

def main():
    out = Path('runs/stage_results')
    out.mkdir(parents=True, exist_ok=False)
    versions = [torch.__version__, transformers.__version__, accelerate.__version__, sklearn.__version__]
    print(torch.cuda.get_device_name(0), versions)
    assert versions[1:] == ['4.57.6','1.12.0','1.7.2']
    artifact = Path(sys.argv[1])
    assert hashlib.sha256(artifact.read_bytes()).hexdigest() == '857d36bdf7166a9d79ab4b93bcc1e23991eca15b82fa65732ddce3ea027b1864'
    router = LearnedRouter.load(artifact)
    assert router.threshold == 0.70
    items = json.loads(Path('data/mmlu_test.json').read_text())
    digest = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    assert digest == '5f454b68f1c9614c59bd64a3f28ea8eea78772f032f368bd77e0ac2c8dab59f4'
    # Fixed first 100 for diagnostics, no threshold tuning.
    sample = items[:100]
    models = {}
    for key in ['small','large']:
        print('Loading', key)
        models[key] = api.load_model(key)
        for item in sample[:10]:
            expected = api.generate_answer(item, *models[key])['raw_answer']
            if item is sample[0]:
                assert request(item,key,models,router)[1] == expected
    for item in sample[:10]:
        router.route(api.format_question(item))
    print('Warmup and output checks passed')
    policies = ['large','learned','small']
    rows = []
    for rep in range(3):
        for policy in policies[rep:] + policies[:rep]:
            for item in sample:
                row, _ = request(item,policy,models,router)
                row.update(policy=policy, rep=rep+1, question_id=item['id'])
                rows.append(row)
            print('Finished', rep+1, policy)
    df = pd.DataFrame(rows)
    df.to_csv(out/'requests.csv', index=False)
    stages = ['route','prepare','tokenize','transfer','generate','decode_parse']
    means = df.groupby('policy')[stages+['total']].mean()
    means.to_csv(out/'means.csv')
    print(means.round(3).to_string())
    print(pd.crosstab(df.policy,df.selected))
    import matplotlib.pyplot as plt
    ax = means.loc[policies,stages].plot.barh(stacked=True, figsize=(9,3.5))
    ax.set_xlabel('Mean stage time (ms per request)')
    ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(0.5,1))
    plt.savefig(out/'breakdown.png',bbox_inches='tight',dpi=200)
    info = dict(versions=versions, gpu=torch.cuda.get_device_name(0), threshold=router.threshold,
                sample='first 100 test items', reps=3, warmups=10, notebook=api.NOTEBOOK_SHA256)
    (out/'setup.json').write_text(json.dumps(info,indent=2))
    # Traces are separate so profiler overhead stays out of the timing table.
    for policy in policies:
        with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA]) as prof:
            request(sample[0],policy,models,router,True)
        prof.export_chrome_trace(str(out/f'{policy}.json'))
        (out/f'{policy}.txt').write_text(prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=20))
        print('Trace saved:',policy)
    print('PROFILE COMPLETE')

if __name__ == '__main__':
    main()
