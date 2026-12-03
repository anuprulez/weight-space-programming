#!/usr/bin/env python3
"""Interactive validation-only TabICL cache programming agent."""
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from importlib.metadata import version
from kvprogram.cache import describe, edit
from kvprogram.config import load_env
from kvprogram.experiment import setup, evaluate, checkpoint_info, write_json
from kvprogram.session import Session
from run_experiment import parser

ROOT = Path(__file__).resolve().parent


def call_model(url, key, model, messages, timeout=180):
    body = json.dumps({'model': model, 'messages': messages, 'temperature': 0}).encode()
    headers = {'Content-Type': 'application/json'}
    if key:
        headers['Authorization'] = 'Bearer ' + key
    request = urllib.request.Request(url.rstrip('/') + '/chat/completions', data=body, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Model endpoint returned HTTP {e.code}') from e
    return data['choices'][0]['message']['content']


def main():
    # CLI options override process environment, which overrides .env.
    import sys
    import argparse
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--env-file', default=str(ROOT / '.env'))
    env_args, _ = pre.parse_known_args()
    load_env(env_args.env_file)
    p = parser()
    p.description = __doc__
    p.add_argument('--env-file', default=env_args.env_file)
    p.add_argument('--model', default=os.environ.get('OPENAI_MODEL'))
    p.add_argument('--base-url', default=os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1'))
    p.add_argument('--rounds', type=int, default=int(os.environ.get('AGENT_MAX_TURNS', '8')))
    p.add_argument('--timeout', type=float, default=float(os.environ.get('AGENT_TIMEOUT_SECONDS', '180')))
    args = p.parse_args()
    if not 1 <= args.rounds <= 50: p.error('--rounds must be between 1 and 50')
    if args.timeout <= 0: p.error('--timeout must be positive')
    if not args.model: p.error('Set OPENAI_MODEL in .env or pass --model')
    key = os.environ.get('OPENAI_API_KEY', '')
    if not key and args.base_url.rstrip('/') == 'https://api.openai.com/v1':
        p.error('Set OPENAI_API_KEY for the OpenAI endpoint')
    if args.specs: p.error('--specs is only supported by run_experiment.py')
    model, val, test, sizes = setup(args)
    baseline = model.model_kv_cache_
    base_val = evaluate(model, val, args.task, baseline)
    summary = describe(baseline)
    session = Session(model, val, args.task, summary, base_val)
    system = (ROOT / 'prompts' / 'agent_system.txt').read_text()
    rules = (ROOT / 'prompts' / 'rules_kv.md').read_text()
    task = (ROOT / 'prompts' / ('classification.md' if args.task == 'classification' else 'regression.md')).read_text()
    messages = [{'role': 'system', 'content': system + '\n\n' + rules + '\n\n' + task},
                {'role': 'user', 'content': json.dumps({'task': args.task, 'turn_budget': args.rounds,
                    'instruction': 'Begin with inspect, then reason, check, and submit. No hidden test information is available.'})}]
    transcript = []
    progress_path = str(Path(args.output).with_suffix('.progress.json'))
    for turn in range(1, args.rounds + 1):
        response = call_model(args.base_url, key, args.model, messages, args.timeout)
        messages.append({'role': 'assistant', 'content': response})
        try:
            result = session.action(json.loads(response))
        except (ValueError, TypeError, RuntimeError) as e:
            result = {'error': str(e)}
        feedback = {'turn': turn, 'turns_remaining': args.rounds - turn, 'result': result}
        transcript.append({'response': response, 'feedback': feedback})
        write_json(progress_path, {'status': 'submitted' if session.submitted else 'in_progress', 'transcript': transcript})
        print(json.dumps(feedback), flush=True)
        if session.submitted:
            break
        messages.append({'role': 'user', 'content': json.dumps(feedback)})
    # Without a submission, retain the baseline and do not silently select a candidate.
    best = session.selected
    original_test = evaluate(model, test, args.task, baseline)
    selected_test = evaluate(model, test, args.task, edit(baseline, best)) if best else original_test.copy()
    report = {'task': args.task, 'dataset': args.csv or ('sklearn breast_cancer' if args.task == 'classification' else 'sklearn diabetes'),
        'target': args.target, 'seed': args.seed, 'sizes': sizes, 'estimators': args.estimators,
        'tabicl_version': version('tabicl'), 'checkpoint': checkpoint_info(model), 'model': args.model,
        'cache_summary': summary, 'baseline_validation': base_val, 'trials': session.checks,
        'submission': 'candidate' if best else ('baseline' if session.submitted else 'none'),
        'selected_spec': best, 'transcript': transcript, 'baseline_test': original_test,
        'selected_test': selected_test, 'test_delta': {k: selected_test[k] - original_test[k] for k in original_test}}
    write_json(args.output, report)
    print(json.dumps({k: report[k] for k in ('submission', 'selected_spec', 'baseline_test', 'selected_test', 'test_delta')}, indent=2))

if __name__ == '__main__': main()
